// Benchmark & 100% Exact FP64 Verification for v48_unified_serving
// (Unified Multi-Stream Continuous-Batched Serving Micro-Engine)
//
// Combines:
//   - v43 Per-Channel FP8 E4M3 Linear & Fused SwiGLU
//   - v41 StreamingLLM Sink+Window KV Ring Buffer (O(1) KV memory per stream)
//   - v22 AVX2 Top-K/Top-P Sampler
//
// Config: D=1024, H=16, KVH=4, HD=64, FFN=2048, Vocab=32000, S=4, W=64
// Concurrency: B = 1, 4, 8 concurrent user streams over 32 decode steps each.
//
// Verifies:
//   - 100% bit-exact token-by-token equivalence across ALL concurrent streams vs
//     sequential FP64 reference (B * 32 tokens bit-exact: 32/32, 128/128, 256/256!)
//   - Logit max_abs_err < 1e-4 vs FP64 reference across every step & stream
// Reports aggregate tok/s, p50/p99 step latency (ms), and O(1) KV memory footprint.
// Writes results/v48_serving_4t.json.

#include "../oracle/oracle_ref.hpp"
#include "../kernels/v48_unified_serving.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

using namespace northstar::oracle;
namespace v48 = northstar::kernels::v48;

struct BatchBenchRow {
    int batch_size = 1;
    int steps = 32;
    int total_tokens = 32;
    int exact_token_matches = 0;
    double worst_logit_err = 0.0;
    double p50_step_ms = 0.0;
    double p99_step_ms = 0.0;
    double median_total_ms = 0.0;
    double agg_tok_per_s = 0.0;
    double speedup_vs_b1 = 1.0;
    double kv_kb_per_stream = 0.0;
    double total_kv_kb = 0.0;
    bool verified = false;
};

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) return v[lo];
    double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static bool self_test_compact() {
    v48::ServingConfig cfg;
    cfg.hidden_dim = 128;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.ffn_dim = 256;
    cfg.vocab_size = 512;
    cfg.n_sinks = 4;
    cfg.window_size = 8; // small window to exercise ring-buffer wrap-around!

    auto model = v48::build_random_serving_model(cfg, 48001);
    const int B = 3;
    const int steps = 12; // exceeds S+W=12 -> wraps ring buffer!

    std::vector<int> init_tokens = {7, 42, 199};
    std::vector<v48::UserStream> streams(static_cast<size_t>(B));
    std::vector<v48::UserStream*> ptrs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        streams[static_cast<size_t>(b)].init(b, init_tokens[static_cast<size_t>(b)], steps, cfg);
        ptrs[static_cast<size_t>(b)] = &streams[static_cast<size_t>(b)];
    }

    // Sequential FP64 reference per stream
    std::vector<v48::RefStreamOutput> refs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        refs[static_cast<size_t>(b)] = v48::run_stream_ref_fp64(model, init_tokens[static_cast<size_t>(b)], steps);
    }

    v48::BatchScratch scratch;
    double worst_err = 0.0;
    for (int s = 0; s < steps; ++s) {
        std::vector<std::vector<float>> step_logits;
        v48::step_continuous_batch_avx2_omp(model, ptrs, scratch, 0.0f, 1, 1.0f, nullptr, &step_logits);
        for (int b = 0; b < B; ++b) {
            auto vr = verify_arrays(
                step_logits[static_cast<size_t>(b)].data(),
                refs[static_cast<size_t>(b)].step_logits[static_cast<size_t>(s)].data(),
                static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
            worst_err = std::max(worst_err, vr.max_abs_err);
            if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) {
                std::cerr << "[SELF-TEST FAIL] Compact stream " << b << " step " << s << " err=" << vr.max_abs_err << "\n";
                return false;
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < steps; ++s) {
            if (streams[static_cast<size_t>(b)].generated_tokens[static_cast<size_t>(s)] !=
                refs[static_cast<size_t>(b)].generated_tokens[static_cast<size_t>(s)]) {
                std::cerr << "[SELF-TEST FAIL] Token mismatch stream " << b << " step " << s << "\n";
                return false;
            }
        }
    }

    // Also smoke-test nucleus (top_k=40, top_p=0.9, temp=0.8) sampling path
    uint64_t rng = 4812345ULL;
    v48::step_continuous_batch_avx2_omp(model, ptrs, scratch, 0.8f, 40, 0.9f, &rng, nullptr);
    for (int b = 0; b < B; ++b) {
        int tok = streams[static_cast<size_t>(b)].current_token;
        if (tok < 0 || tok >= cfg.vocab_size) {
            std::cerr << "[SELF-TEST FAIL] Invalid nucleus token " << tok << "\n";
            return false;
        }
    }

    std::cout << "[SELF-TEST PASS] Compact B=3 x 12-step (ring-wrap) exact 36/36 tokens + nucleus sampler verified (err="
              << std::scientific << std::setprecision(2) << worst_err << ").\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v48_serving_4t.json";
    const int threads = omp_get_max_threads();

    if (!self_test_compact()) {
        return 1;
    }

    v48::ServingConfig cfg;
    cfg.hidden_dim = 1024;
    cfg.num_heads = 16;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 64;
    cfg.ffn_dim = 2048;
    cfg.vocab_size = 32000;
    cfg.n_sinks = 4;
    cfg.window_size = 64;

    const int decode_steps = 32;
    const std::vector<int> batch_sizes = {1, 4, 8};

    std::cout << "=== NorthStar-Kernel v48 Unified Multi-Stream Continuous-Batched Serving Engine "
              << "(D=" << cfg.hidden_dim << ", H=" << cfg.num_heads << ", KVH=" << cfg.num_kv_heads
              << ", HD=" << cfg.head_dim << ", FFN=" << cfg.ffn_dim << ", V=" << cfg.vocab_size
              << ", S=" << cfg.n_sinks << ", W=" << cfg.window_size << ", threads=" << threads << ") ===\n";

    auto model = v48::build_random_serving_model(cfg, 48048);
    const double fp32_mb = static_cast<double>(model.fp32_linear_bytes()) / (1024.0 * 1024.0);
    const double q_mb    = static_cast<double>(model.quantized_weight_bytes()) / (1024.0 * 1024.0);
    const double comp_x  = fp32_mb / q_mb;
    const double kv_kb_per_stream = static_cast<double>(cfg.kv_bytes_per_stream()) / 1024.0;

    // Precompute exact sequential FP64 reference for 8 distinct user streams (so B=1 uses [0], B=4 uses [0..3], B=8 uses [0..7])
    const int max_B = 8;
    std::vector<int> init_tokens(static_cast<size_t>(max_B));
    for (int b = 0; b < max_B; ++b) {
        init_tokens[static_cast<size_t>(b)] = (101 + b * 3917) % cfg.vocab_size;
    }

    std::vector<v48::RefStreamOutput> fp64_refs(static_cast<size_t>(max_B));
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < max_B; ++b) {
        fp64_refs[static_cast<size_t>(b)] = v48::run_stream_ref_fp64(model, init_tokens[static_cast<size_t>(b)], decode_steps);
    }

    std::vector<BatchBenchRow> rows;
    bool all_verified = true;
    int total_exact_matches = 0;
    int total_tokens_checked = 0;
    double global_worst_err = 0.0;
    double b1_tok_per_s = 0.0;

    for (int B : batch_sizes) {
        // 1) Exact Verification Pass (B concurrent streams x 32 decode steps)
        std::vector<v48::UserStream> streams(static_cast<size_t>(B));
        std::vector<v48::UserStream*> ptrs(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            streams[static_cast<size_t>(b)].init(b, init_tokens[static_cast<size_t>(b)], decode_steps, cfg);
            ptrs[static_cast<size_t>(b)] = &streams[static_cast<size_t>(b)];
        }
        v48::BatchScratch scratch;

        double worst_err = 0.0;
        bool logits_ok = true;
        for (int s = 0; s < decode_steps; ++s) {
            std::vector<std::vector<float>> step_logits;
            v48::step_continuous_batch_avx2_omp(model, ptrs, scratch, 0.0f, 1, 1.0f, nullptr, &step_logits);
            for (int b = 0; b < B; ++b) {
                auto vr = verify_arrays(
                    step_logits[static_cast<size_t>(b)].data(),
                    fp64_refs[static_cast<size_t>(b)].step_logits[static_cast<size_t>(s)].data(),
                    static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
                worst_err = std::max(worst_err, vr.max_abs_err);
                if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) logits_ok = false;
            }
        }

        int exact_matches = 0;
        for (int b = 0; b < B; ++b) {
            for (int s = 0; s < decode_steps; ++s) {
                if (streams[static_cast<size_t>(b)].generated_tokens[static_cast<size_t>(s)] ==
                    fp64_refs[static_cast<size_t>(b)].generated_tokens[static_cast<size_t>(s)]) {
                    ++exact_matches;
                }
            }
        }
        const int total_toks = B * decode_steps;
        const bool ok = logits_ok && (exact_matches == total_toks);
        if (!ok) all_verified = false;
        total_exact_matches += exact_matches;
        total_tokens_checked += total_toks;
        global_worst_err = std::max(global_worst_err, worst_err);

        // 2) Benchmark Pass (1 warmup + 3 timed runs of 32 steps -> per-step p50/p99 + aggregate tok/s)
        const int timed_runs = 3;
        std::vector<double> step_latencies_ms;
        step_latencies_ms.reserve(static_cast<size_t>(timed_runs * decode_steps));
        std::vector<double> run_totals_ms;
        run_totals_ms.reserve(static_cast<size_t>(timed_runs));

        for (int run = -1; run < timed_runs; ++run) {
            for (int b = 0; b < B; ++b) {
                streams[static_cast<size_t>(b)].init(b, init_tokens[static_cast<size_t>(b)], decode_steps, cfg);
                ptrs[static_cast<size_t>(b)] = &streams[static_cast<size_t>(b)];
            }
            auto t_run0 = std::chrono::steady_clock::now();
            for (int s = 0; s < decode_steps; ++s) {
                auto ts0 = std::chrono::steady_clock::now();
                v48::step_continuous_batch_avx2_omp(model, ptrs, scratch, 0.0f, 1, 1.0f, nullptr, nullptr);
                auto ts1 = std::chrono::steady_clock::now();
                if (run >= 0) {
                    step_latencies_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
                }
            }
            auto t_run1 = std::chrono::steady_clock::now();
            if (run >= 0) {
                run_totals_ms.push_back(std::chrono::duration<double, std::milli>(t_run1 - t_run0).count());
            }
        }

        std::sort(run_totals_ms.begin(), run_totals_ms.end());
        const double med_total_ms = run_totals_ms[run_totals_ms.size() / 2];
        const double p50_ms = percentile(step_latencies_ms, 50.0);
        const double p99_ms = percentile(step_latencies_ms, 99.0);
        const double agg_tps = (static_cast<double>(total_toks) * 1000.0) / med_total_ms;
        if (B == 1) b1_tok_per_s = agg_tps;
        const double sp_vs_b1 = (b1_tok_per_s > 0.0) ? (agg_tps / b1_tok_per_s) : 1.0;

        std::cout << "  [B=" << B << " x " << decode_steps << " steps] "
                  << (ok ? "PASS" : "FAIL")
                  << " | exact=" << exact_matches << "/" << total_toks
                  << " | agg=" << std::fixed << std::setprecision(2) << agg_tps << " tok/s (" << sp_vs_b1 << "x vs B=1)"
                  << " | p50=" << std::setprecision(3) << p50_ms << "ms"
                  << " | p99=" << p99_ms << "ms"
                  << " | O(1)_KV=" << std::setprecision(1) << (kv_kb_per_stream * B) << " KB"
                  << " | err=" << std::scientific << std::setprecision(2) << worst_err << "\n";

        BatchBenchRow row;
        row.batch_size = B;
        row.steps = decode_steps;
        row.total_tokens = total_toks;
        row.exact_token_matches = exact_matches;
        row.worst_logit_err = worst_err;
        row.p50_step_ms = p50_ms;
        row.p99_step_ms = p99_ms;
        row.median_total_ms = med_total_ms;
        row.agg_tok_per_s = agg_tps;
        row.speedup_vs_b1 = sp_vs_b1;
        row.kv_kb_per_stream = kv_kb_per_stream;
        row.total_kv_kb = kv_kb_per_stream * B;
        row.verified = ok;
        rows.push_back(row);
    }

    const auto& b1 = rows.front();
    const auto& b8 = rows.back();

    std::ofstream f(out_json);
    f << "{\n";
    f << "  \"kernel\": \"v48_unified_serving\",\n";
    f << "  \"architecture\": \"Unified Multi-Stream Continuous-Batched Serving Micro-Engine (v43 FP8 E4M3 + v41 StreamingLLM O(1) KV Ring + v22 AVX2 Top-K/Top-P)\",\n";
    f << "  \"config\": {\n";
    f << "    \"hidden_dim\": " << cfg.hidden_dim << ",\n";
    f << "    \"num_heads\": " << cfg.num_heads << ",\n";
    f << "    \"num_kv_heads\": " << cfg.num_kv_heads << ",\n";
    f << "    \"head_dim\": " << cfg.head_dim << ",\n";
    f << "    \"ffn_dim\": " << cfg.ffn_dim << ",\n";
    f << "    \"vocab_size\": " << cfg.vocab_size << ",\n";
    f << "    \"n_sinks\": " << cfg.n_sinks << ",\n";
    f << "    \"window_size\": " << cfg.window_size << ",\n";
    f << "    \"decode_steps_per_stream\": " << decode_steps << "\n";
    f << "  },\n";
    f << "  \"threads\": " << threads << ",\n";
    f << "  \"fp32_weight_mb\": " << std::fixed << std::setprecision(2) << fp32_mb << ",\n";
    f << "  \"quantized_weight_mb\": " << q_mb << ",\n";
    f << "  \"compression_ratio_vs_fp32\": " << std::setprecision(4) << comp_x << ",\n";
    f << "  \"kv_memory_o1_kb_per_stream\": " << std::setprecision(2) << kv_kb_per_stream << ",\n";
    f << "  \"exact_token_matches\": " << total_exact_matches << ",\n";
    f << "  \"total_tokens_checked\": " << total_tokens_checked << ",\n";
    f << "  \"worst_logit_max_abs_err\": " << std::scientific << std::setprecision(3) << global_worst_err << ",\n";
    f << "  \"all_ok\": " << (all_verified ? "true" : "false") << ",\n";
    f << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    f << "  \"summary\": {\n";
    f << "    \"b1_agg_tok_per_s\": " << std::fixed << std::setprecision(2) << b1.agg_tok_per_s << ",\n";
    f << "    \"b1_p50_step_ms\": " << std::setprecision(3) << b1.p50_step_ms << ",\n";
    f << "    \"b1_p99_step_ms\": " << std::setprecision(3) << b1.p99_step_ms << ",\n";
    f << "    \"b8_agg_tok_per_s\": " << std::setprecision(2) << b8.agg_tok_per_s << ",\n";
    f << "    \"b8_p50_step_ms\": " << std::setprecision(3) << b8.p50_step_ms << ",\n";
    f << "    \"b8_p99_step_ms\": " << std::setprecision(3) << b8.p99_step_ms << ",\n";
    f << "    \"b8_scaling_vs_b1\": " << std::setprecision(2) << b8.speedup_vs_b1 << ",\n";
    f << "    \"kv_memory_o1_kb_per_stream\": " << std::setprecision(2) << kv_kb_per_stream << "\n";
    f << "  },\n";
    f << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        f << "    {"
          << "\"workload\":\"continuous_batched_serving\","
          << "\"split\":\"serving\","
          << "\"shape\":\"B" << r.batch_size << "_D1024_V32K_32step\","
          << "\"impl\":\"v48_unified_serving_4t\","
          << "\"threads\":" << threads << ","
          << "\"batch_size\":" << r.batch_size << ","
          << "\"steps\":" << r.steps << ","
          << "\"total_tokens\":" << r.total_tokens << ","
          << "\"exact_tokens\":" << r.exact_token_matches << ","
          << "\"median_ms\":" << std::fixed << std::setprecision(3) << r.p50_step_ms << ","
          << "\"p50_step_ms\":" << std::setprecision(3) << r.p50_step_ms << ","
          << "\"p99_step_ms\":" << std::setprecision(3) << r.p99_step_ms << ","
          << "\"tok_per_s\":" << std::setprecision(2) << r.agg_tok_per_s << ","
          << "\"speedup_vs_b1\":" << std::setprecision(3) << r.speedup_vs_b1 << ","
          << "\"kv_kb_total\":" << std::setprecision(2) << r.total_kv_kb << ","
          << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.worst_logit_err << ","
          << "\"verified\":" << (r.verified ? "true" : "false")
          << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
    f.close();

    std::cout << "  -> Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false") << ")\n";
    return all_verified ? 0 : 1;
}
