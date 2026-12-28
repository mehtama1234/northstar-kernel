// Track 2 Benchmark & Verification: NorthStar-Kernel v10 Speculative Decode Verification Engine
// 4-layer Llama-3-3B-width Q4_0 Transformer stack (D=3072, FFN=8192, 24H/8KV/128D)
// Benchmarks on OMP_NUM_THREADS=4 at kv_len = 1024:
//   - Autoregressive M=1 decode
//   - Speculative gamma=4 causal verification pass (M=4, kv_len=1024+4)
//   - Speculative gamma=8 causal verification pass (M=8, kv_len=1024+8)
// Verifies:
//   1) Greedy (temp=0) exact token agreement with sequential M=1 target decode
//   2) Probabilistic Leviathan et al. (2023) rejection sampling (chi-square + TVD on 10,000 draws)
//   3) 4-layer causal batch M=4 vs 4x sequential M=1 numerical consistency (NRMSE)

#include "../kernels/v10_speculative_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::kernels::v10;

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup = 2, int iters = 7) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

double compute_nrmse(const std::vector<float>& cand, const std::vector<float>& ref) {
    double sq_err = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        sq_err += d * d;
        sq_ref += static_cast<double>(ref[i]) * ref[i];
    }
    return std::sqrt(sq_err / std::max(sq_ref, 1e-12));
}

// Deterministic prefix-dependent synthetic logit generator for exact rollout testing
static void synthetic_target_logits(const std::vector<int>& prefix, int vocab_size, float* out_logits) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(prefix.size());
    for (int tok : prefix) {
        h ^= static_cast<uint64_t>(tok + 0x517cc1b7) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    std::mt19937_64 g(h);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int v = 0; v < vocab_size; ++v) out_logits[v] = nd(g);
}

struct GreedyCheckResult {
    int num_tokens = 64;
    bool gamma4_exact = false;
    bool gamma8_exact = false;
    int gamma4_steps = 0;
    int gamma8_steps = 0;
};

static GreedyCheckResult run_greedy_exactness_check() {
    constexpr int VOCAB = 64;
    constexpr int NUM_TOKENS = 64;

    // 1) Sequential M=1 greedy target rollout
    std::vector<int> seq_tokens = {1, 7, 13}; // prompt prefix
    std::vector<float> logits(VOCAB);
    for (int t = 0; t < NUM_TOKENS; ++t) {
        synthetic_target_logits(seq_tokens, VOCAB, logits.data());
        seq_tokens.push_back(argmax_token(logits.data(), VOCAB));
    }

    auto verify_spec_greedy = [&](int gamma, int& steps_out) -> bool {
        std::vector<int> spec_tokens = {1, 7, 13};
        std::mt19937_64 rng(12345 + static_cast<uint64_t>(gamma));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_int_distribution<int> rand_tok(0, VOCAB - 1);
        steps_out = 0;

        while (static_cast<int>(spec_tokens.size()) < 3 + NUM_TOKENS) {
            steps_out++;
            // Draft model proposes gamma tokens (agrees ~70% of time with target, disagrees ~30%)
            std::vector<int> draft_prefix = spec_tokens;
            std::vector<int> draft_tokens(static_cast<size_t>(gamma));
            std::vector<float> draft_logits(static_cast<size_t>(gamma) * VOCAB, 0.0f);
            for (int i = 0; i < gamma; ++i) {
                std::vector<float> true_l(VOCAB);
                synthetic_target_logits(draft_prefix, VOCAB, true_l.data());
                int t_best = argmax_token(true_l.data(), VOCAB);
                // Force specific edge cases on first 4 steps: all accept, reject@0, reject@mid, reject@last
                int d_tok = t_best;
                if (steps_out == 2 && i == 0) d_tok = (t_best + 1) % VOCAB;
                else if (steps_out == 3 && i == gamma / 2) d_tok = (t_best + 2) % VOCAB;
                else if (steps_out == 4 && i == gamma - 1) d_tok = (t_best + 3) % VOCAB;
                else if (steps_out > 4 && u01(rng) > 0.70) d_tok = rand_tok(rng);
                draft_tokens[static_cast<size_t>(i)] = d_tok;
                draft_prefix.push_back(d_tok);
            }

            // Target evaluates all gamma + 1 positions in one causal batch
            std::vector<float> target_logits(static_cast<size_t>(gamma + 1) * VOCAB);
            std::vector<int> eval_prefix = spec_tokens;
            for (int i = 0; i <= gamma; ++i) {
                synthetic_target_logits(eval_prefix, VOCAB, target_logits.data() + static_cast<size_t>(i) * VOCAB);
                if (i < gamma) eval_prefix.push_back(draft_tokens[static_cast<size_t>(i)]);
            }

            auto res = speculative_verify_step(
                gamma, VOCAB, draft_tokens.data(), draft_logits.data(), target_logits.data(), 0.0f, rng
            );
            for (int tok : res.emitted_tokens) {
                if (static_cast<int>(spec_tokens.size()) < 3 + NUM_TOKENS) {
                    spec_tokens.push_back(tok);
                }
            }
        }
        return spec_tokens == seq_tokens;
    };

    GreedyCheckResult out;
    out.num_tokens = NUM_TOKENS;
    out.gamma4_exact = verify_spec_greedy(4, out.gamma4_steps);
    out.gamma8_exact = verify_spec_greedy(8, out.gamma8_steps);
    return out;
}

struct RejectionSamplingCheckResult {
    int num_draws = 10000;
    int vocab_size = 16;
    double draft_target_tvd = 0.0;
    double empirical_tvd = 0.0;
    double chi_square = 0.0;
    int df = 15;
    double chi2_crit_001 = 37.697; // p = 0.001 critical value for df = 15
    double theoretical_alpha = 0.0;
    double empirical_alpha = 0.0;
    bool passed = false;
};

static RejectionSamplingCheckResult run_rejection_sampling_distribution_check() {
    constexpr int V = 16;
    constexpr int N_DRAWS = 10000;
    constexpr int GAMMA = 4;

    // Deliberately mismatched target p and draft q logits (temperature = 1.0)
    // so rejection + residual sampling norm(max(0, p - q)) is heavily exercised.
    std::vector<float> target_logits_1(V), draft_logits_1(V);
    for (int v = 0; v < V; ++v) {
        target_logits_1[v] = 0.9f * std::sin(0.7f * v + 0.3f) - 0.08f * v;
        draft_logits_1[v]  = 0.9f * std::cos(0.6f * v - 0.5f) - 0.04f * (V - 1 - v);
    }

    std::vector<double> p(V), q(V);
    logits_to_probs(target_logits_1.data(), V, 1.0f, p.data());
    logits_to_probs(draft_logits_1.data(), V, 1.0f, q.data());

    double draft_target_tvd = 0.0;
    double theoretical_alpha = 0.0;
    for (int v = 0; v < V; ++v) {
        draft_target_tvd += 0.5 * std::abs(p[v] - q[v]);
        theoretical_alpha += std::min(p[v], q[v]);
    }

    // Tile logits across gamma positions
    std::vector<float> draft_logits(GAMMA * V);
    std::vector<float> target_logits((GAMMA + 1) * V);
    for (int i = 0; i < GAMMA; ++i) {
        std::copy(draft_logits_1.begin(), draft_logits_1.end(), draft_logits.begin() + i * V);
    }
    for (int i = 0; i <= GAMMA; ++i) {
        std::copy(target_logits_1.begin(), target_logits_1.end(), target_logits.begin() + i * V);
    }

    std::mt19937_64 rng(20261228ULL);
    std::vector<int> counts(V, 0);
    int first_pos_accepts = 0;
    std::vector<int> draft_tokens(GAMMA);

    for (int n = 0; n < N_DRAWS; ++n) {
        for (int i = 0; i < GAMMA; ++i) {
            draft_tokens[static_cast<size_t>(i)] = sample_categorical(q.data(), V, rng);
        }
        auto res = speculative_verify_step(
            GAMMA, V, draft_tokens.data(), draft_logits.data(), target_logits.data(), 1.0f, rng
        );
        counts[static_cast<size_t>(res.emitted_tokens[0])]++;
        if (res.first_rejected_pos != 0) first_pos_accepts++;
    }

    double emp_tvd = 0.0;
    double chi2 = 0.0;
    for (int v = 0; v < V; ++v) {
        double p_emp = static_cast<double>(counts[static_cast<size_t>(v)]) / N_DRAWS;
        emp_tvd += 0.5 * std::abs(p_emp - p[v]);
        double exp_cnt = p[v] * N_DRAWS;
        double diff = static_cast<double>(counts[static_cast<size_t>(v)]) - exp_cnt;
        chi2 += (diff * diff) / exp_cnt;
    }

    RejectionSamplingCheckResult out;
    out.num_draws = N_DRAWS;
    out.vocab_size = V;
    out.draft_target_tvd = draft_target_tvd;
    out.empirical_tvd = emp_tvd;
    out.chi_square = chi2;
    out.df = V - 1;
    out.theoretical_alpha = theoretical_alpha;
    out.empirical_alpha = static_cast<double>(first_pos_accepts) / N_DRAWS;
    out.passed = (chi2 < out.chi2_crit_001) && (emp_tvd < 0.025) &&
                 (std::abs(out.empirical_alpha - out.theoretical_alpha) < 0.02);
    return out;
}

int main() {
    Llama3Config cfg; // D=3072, FFN=8192, 24H/8KV/128D, 4 layers (projected to 28L)
    constexpr int KV_PREFIX = 1024;
    constexpr int MAX_GAMMA = 8;
    constexpr double DRAFT_OVERHEAD_FRAC = 0.10; // Explicit 10% draft-model overhead budget

    const int threads = omp_get_max_threads();
    std::cout << "=== NorthStar-Kernel v10 Speculative Decode Verification Engine ===\n";
    std::cout << "Config: 4-layer Llama-3-3B-width (D=" << cfg.hidden_dim
              << ", FFN=" << cfg.ffn_dim << ", " << cfg.num_heads << "H/"
              << cfg.num_kv_heads << "KV/" << cfg.head_dim << "D), Q4_0 weights, threads="
              << threads << ", kv_prefix=" << KV_PREFIX << "\n\n";

    // -------------------------------------------------------------------------
    // 1) Rejection Sampling Correctness Checks
    // -------------------------------------------------------------------------
    auto greedy_chk = run_greedy_exactness_check();
    auto prob_chk   = run_rejection_sampling_distribution_check();

    std::cout << "[Check 1] Greedy (temp=0) exact token agreement vs M=1 sequential ("
              << greedy_chk.num_tokens << " tokens):\n"
              << "  gamma=4: " << (greedy_chk.gamma4_exact ? "PASS (EXACT)" : "FAIL")
              << " (" << greedy_chk.gamma4_steps << " verify steps)\n"
              << "  gamma=8: " << (greedy_chk.gamma8_exact ? "PASS (EXACT)" : "FAIL")
              << " (" << greedy_chk.gamma8_steps << " verify steps)\n";

    std::cout << "[Check 2] Leviathan et al. (2023) stochastic rejection sampling ("
              << prob_chk.num_draws << " draws, V=" << prob_chk.vocab_size << "):\n"
              << std::fixed << std::setprecision(4)
              << "  Input TVD(p, q) = " << prob_chk.draft_target_tvd
              << " | Output TVD(p_emp, p) = " << prob_chk.empirical_tvd
              << " | chi2 = " << std::setprecision(2) << prob_chk.chi_square
              << " (df=" << prob_chk.df << ", crit@0.001=" << prob_chk.chi2_crit_001 << ")\n"
              << std::setprecision(4)
              << "  Acceptance alpha: theoretical=" << prob_chk.theoretical_alpha
              << ", empirical=" << prob_chk.empirical_alpha
              << " -> " << (prob_chk.passed ? "PASS" : "FAIL") << "\n\n";

    if (!greedy_chk.gamma4_exact || !greedy_chk.gamma8_exact || !prob_chk.passed) {
        std::cerr << "ERROR: Speculative rejection sampling verification FAILED!\n";
        return 1;
    }

    // -------------------------------------------------------------------------
    // 2) Allocate 4-Layer Q4_0 Stack & Verify Causal Batch vs Sequential M=1
    // -------------------------------------------------------------------------
    SpeculativeTransformerStack stack;
    stack.init_synthetic_weights(cfg, 2026);
    const double weight_mb = static_cast<double>(stack.total_weight_bytes()) / (1024.0 * 1024.0);
    std::cout << "Allocated 4-layer Q4_0 stack: " << std::fixed << std::setprecision(1)
              << weight_mb << " MB (far exceeds L3 -> cold DRAM streaming)\n";

    std::mt19937 rng_in(999);
    std::uniform_real_distribution<float> dist_in(-0.4f, 0.4f);
    std::vector<float> X_max(static_cast<size_t>(MAX_GAMMA) * cfg.hidden_dim);
    for (auto& v : X_max) v = dist_in(rng_in);

    // Causal consistency check: M=4 causal batch vs 4 sequential M=1 steps
    SpeculativeWorkspace ws;
    ws.allocate(cfg, MAX_GAMMA, KV_PREFIX + MAX_GAMMA);

    std::vector<LayerKVCache> kv_seq, kv_batch;
    stack.init_kv_caches(kv_seq,   KV_PREFIX + 4, KV_PREFIX, 777);
    stack.init_kv_caches(kv_batch, KV_PREFIX + 4, KV_PREFIX, 777);

    std::vector<float> out_seq(static_cast<size_t>(4) * cfg.hidden_dim);
    std::vector<float> out_batch(static_cast<size_t>(4) * cfg.hidden_dim);
    for (int t = 0; t < 4; ++t) {
        stack.forward_stack(
            1, KV_PREFIX + t,
            X_max.data() + static_cast<size_t>(t) * cfg.hidden_dim,
            out_seq.data() + static_cast<size_t>(t) * cfg.hidden_dim,
            kv_seq, ws
        );
    }
    stack.forward_stack(4, KV_PREFIX, X_max.data(), out_batch.data(), kv_batch, ws);
    const double causal_nrmse = compute_nrmse(out_batch, out_seq);
    const bool causal_passed = (causal_nrmse < 1e-3);
    std::cout << "[Check 3] 4-layer causal batch (M=4) vs 4x sequential M=1 NRMSE = "
              << std::scientific << std::setprecision(2) << causal_nrmse
              << " -> " << (causal_passed ? "PASS" : "FAIL") << "\n\n";

    if (!causal_passed) {
        std::cerr << "ERROR: Causal batch vs sequential M=1 consistency FAILED!\n";
        return 1;
    }

    // -------------------------------------------------------------------------
    // 3) Silicon Benchmarks on OMP_NUM_THREADS=4 at kv_len = 1024
    // -------------------------------------------------------------------------
    struct ModeBench {
        std::string name;
        int M;
        int kv_len;
        double ms_4L;
        double ms_per_layer;
        double proj_28L_ms;
        double raw_28L_tok_s;
        double cost_ratio_vs_m1;
    };

    auto run_mode_bench = [&](const std::string& name, int M) -> ModeBench {
        const int seq_kv = KV_PREFIX + M;
        std::vector<LayerKVCache> kv;
        stack.init_kv_caches(kv, seq_kv, KV_PREFIX, 777);
        std::vector<float> X_out(static_cast<size_t>(M) * cfg.hidden_dim);

        double ms_4L = measure_median_ms([&]() {
            stack.forward_stack(M, KV_PREFIX, X_max.data(), X_out.data(), kv, ws);
        }, /*warmup=*/2, /*iters=*/7);

        const double scale_28L = static_cast<double>(cfg.full_model_layers) / cfg.num_layers;
        ModeBench mb;
        mb.name = name;
        mb.M = M;
        mb.kv_len = seq_kv;
        mb.ms_4L = ms_4L;
        mb.ms_per_layer = ms_4L / cfg.num_layers;
        mb.proj_28L_ms = ms_4L * scale_28L;
        mb.raw_28L_tok_s = (M * 1000.0) / mb.proj_28L_ms;
        mb.cost_ratio_vs_m1 = 1.0;
        return mb;
    };

    ModeBench m1 = run_mode_bench("autoregressive_m1", 1);
    ModeBench g4 = run_mode_bench("speculative_gamma4", 4);
    ModeBench g8 = run_mode_bench("speculative_gamma8", 8);
    g4.cost_ratio_vs_m1 = g4.ms_4L / m1.ms_4L;
    g8.cost_ratio_vs_m1 = g8.ms_4L / m1.ms_4L;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Measured 4-Layer Stack Latencies (OMP_NUM_THREADS=" << threads << ", kv_prefix=1024) ===\n";
    for (const auto& b : {m1, g4, g8}) {
        std::cout << "  " << std::left << std::setw(20) << b.name
                  << " | M=" << b.M << ", kv=" << b.kv_len
                  << " | 4L=" << std::setw(6) << b.ms_4L << " ms"
                  << " | 1L=" << std::setw(5) << b.ms_per_layer << " ms"
                  << " | 28L=" << std::setw(6) << b.proj_28L_ms << " ms"
                  << " | cost_vs_M1=" << std::setw(4) << b.cost_ratio_vs_m1 << "x"
                  << " | raw_28L=" << std::setw(5) << b.raw_28L_tok_s << " tok/s\n";
    }

    // -------------------------------------------------------------------------
    // 4) Effective Verified Throughput & Wall-Clock Speedup (10% Draft Overhead)
    // -------------------------------------------------------------------------
    struct SpeedupRow {
        int gamma;
        double alpha;
        double expected_tokens;
        double verify_4L_ms;
        double cycle_4L_ms_with_draft;
        double effective_ms_per_tok_4L;
        double effective_28L_tok_s;
        double speedup_vs_m1_with_draft;
        double speedup_vs_m1_no_draft;
    };

    const std::vector<double> alphas = {0.70, 0.85, 0.95};
    std::vector<SpeedupRow> speedup_rows;

    std::cout << "\n=== Effective Speculative Decode Speedup vs M=1 (includes 10% draft-model overhead) ===\n";
    for (const ModeBench* mb : {&g4, &g8}) {
        for (double alpha : alphas) {
            const double exp_toks = expected_verified_tokens(mb->M, alpha);
            const double cycle_4L = mb->ms_4L * (1.0 + DRAFT_OVERHEAD_FRAC);
            const double eff_ms_4L = cycle_4L / exp_toks;
            const double scale_28L = static_cast<double>(cfg.full_model_layers) / cfg.num_layers;
            const double eff_28L_tok_s = 1000.0 / (eff_ms_4L * scale_28L);
            const double sp_with_draft = m1.ms_4L / eff_ms_4L;
            const double sp_no_draft   = (m1.ms_4L * exp_toks) / mb->ms_4L;

            speedup_rows.push_back({
                mb->M, alpha, exp_toks, mb->ms_4L, cycle_4L, eff_ms_4L,
                eff_28L_tok_s, sp_with_draft, sp_no_draft
            });

            std::cout << "  gamma=" << mb->M << ", alpha=" << std::setprecision(2) << alpha
                      << " | E[tok]=" << std::setw(4) << exp_toks
                      << " | cycle_4L=" << std::setw(6) << cycle_4L << " ms"
                      << " | eff_28L=" << std::setw(5) << eff_28L_tok_s << " tok/s"
                      << " | speedup=" << std::setw(4) << sp_with_draft << "x"
                      << " (no-draft: " << sp_no_draft << "x)\n";
        }
    }

    // -------------------------------------------------------------------------
    // 5) Write JSON Leaderboard
    // -------------------------------------------------------------------------
    const std::string json_path = "/home/antigravity/northstar-kernel/results/leaderboard_v10_speculative_4t.json";
    std::ofstream jf(json_path);
    jf << "{\n";
    jf << "  \"engine\": \"NorthStar-Kernel v10 Speculative Decode Verification Engine\",\n";
    jf << "  \"model\": \"Llama-3-3B-width 4-layer Q4_0 stack (D=3072, FFN=8192, 24H/8KV/128D, projected to 28L)\",\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"kv_prefix_len\": " << KV_PREFIX << ",\n";
    jf << "  \"stack_layers_measured\": " << cfg.num_layers << ",\n";
    jf << "  \"full_model_layers_projected\": " << cfg.full_model_layers << ",\n";
    jf << "  \"stack_q4_weights_mb\": " << std::fixed << std::setprecision(2) << weight_mb << ",\n";
    jf << "  \"draft_overhead_budget_fraction\": " << DRAFT_OVERHEAD_FRAC << ",\n";
    jf << "  \"draft_overhead_note\": \"T_cycle(gamma) = (1 + 0.10) * T_verify(gamma), explicitly budgeting 10% draft-model overhead\",\n";
    jf << "  \"correctness\": {\n";
    jf << "    \"greedy_temp0_exact_agreement\": {\n";
    jf << "      \"num_tokens_tested\": " << greedy_chk.num_tokens << ",\n";
    jf << "      \"gamma4_exact\": " << (greedy_chk.gamma4_exact ? "true" : "false") << ",\n";
    jf << "      \"gamma8_exact\": " << (greedy_chk.gamma8_exact ? "true" : "false") << ",\n";
    jf << "      \"gamma4_verify_steps\": " << greedy_chk.gamma4_steps << ",\n";
    jf << "      \"gamma8_verify_steps\": " << greedy_chk.gamma8_steps << "\n";
    jf << "    },\n";
    jf << "    \"probabilistic_rejection_sampling\": {\n";
    jf << "      \"algorithm\": \"Leviathan et al. (2023) exact rejection + residual sampling\",\n";
    jf << "      \"num_draws\": " << prob_chk.num_draws << ",\n";
    jf << "      \"vocab_size\": " << prob_chk.vocab_size << ",\n";
    jf << "      \"input_draft_vs_target_tvd\": " << std::setprecision(5) << prob_chk.draft_target_tvd << ",\n";
    jf << "      \"output_empirical_vs_target_tvd\": " << prob_chk.empirical_tvd << ",\n";
    jf << "      \"chi_square\": " << std::setprecision(3) << prob_chk.chi_square << ",\n";
    jf << "      \"degrees_of_freedom\": " << prob_chk.df << ",\n";
    jf << "      \"chi_square_crit_p001\": " << prob_chk.chi2_crit_001 << ",\n";
    jf << "      \"theoretical_alpha\": " << std::setprecision(5) << prob_chk.theoretical_alpha << ",\n";
    jf << "      \"empirical_alpha\": " << prob_chk.empirical_alpha << ",\n";
    jf << "      \"passed\": " << (prob_chk.passed ? "true" : "false") << "\n";
    jf << "    },\n";
    jf << "    \"causal_4L_batch_vs_sequential_m1\": {\n";
    jf << "      \"gamma\": 4,\n";
    jf << "      \"nrmse\": " << std::scientific << std::setprecision(3) << causal_nrmse << ",\n";
    jf << "      \"passed\": " << (causal_passed ? "true" : "false") << "\n";
    jf << "    }\n";
    jf << "  },\n";
    jf << std::fixed;
    jf << "  \"verification_passes\": [\n";
    const std::vector<ModeBench> modes = {m1, g4, g8};
    for (size_t i = 0; i < modes.size(); ++i) {
        const auto& b = modes[i];
        jf << "    {\"mode\":\"" << b.name << "\",\"M\":" << b.M
           << ",\"kv_len\":" << b.kv_len
           << ",\"measured_4L_ms\":" << std::setprecision(3) << b.ms_4L
           << ",\"per_layer_ms\":" << b.ms_per_layer
           << ",\"projected_28L_ms\":" << b.proj_28L_ms
           << ",\"cost_ratio_vs_m1\":" << std::setprecision(3) << b.cost_ratio_vs_m1
           << ",\"raw_28L_tok_s\":" << std::setprecision(2) << b.raw_28L_tok_s
           << "}" << (i + 1 < modes.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"effective_speedups\": [\n";
    for (size_t i = 0; i < speedup_rows.size(); ++i) {
        const auto& r = speedup_rows[i];
        jf << "    {\"gamma\":" << r.gamma
           << ",\"alpha\":" << std::setprecision(2) << r.alpha
           << ",\"expected_verified_tokens\":" << std::setprecision(4) << r.expected_tokens
           << ",\"verify_4L_ms\":" << std::setprecision(3) << r.verify_4L_ms
           << ",\"cycle_4L_ms_with_10pct_draft\":" << r.cycle_4L_ms_with_draft
           << ",\"effective_ms_per_tok_4L\":" << r.effective_ms_per_tok_4L
           << ",\"effective_28L_tok_s\":" << std::setprecision(2) << r.effective_28L_tok_s
           << ",\"wall_clock_speedup_vs_m1\":" << std::setprecision(3) << r.speedup_vs_m1_with_draft
           << ",\"raw_verify_speedup_no_draft\":" << r.speedup_vs_m1_no_draft
           << "}" << (i + 1 < speedup_rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "\nSaved JSON leaderboard to: " << json_path << "\n";
    return 0;
}
