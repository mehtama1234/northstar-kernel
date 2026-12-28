// Benchmark & Verification Harness for v22_avx2_sampler (Track 3, NorthStar-Kernel v7.0)
// Compares v22 AVX2+OpenMP fused sampler against naive scalar FP32 + full std::sort baseline
// and verifies 100% Top-1 & Top-K/Nucleus ID match and max_abs_err < 1e-5 vs exact FP64 oracle.

#include "../oracle/oracle_sampler.hpp"
#include "../kernels/v22_avx2_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using northstar::oracle::baseline_naive_sampler_fp32;
using northstar::oracle::ref_topk_topp_probs_fp64;
using northstar::kernels::v22::avx2_topk_topp_sampler_omp;

struct WorkloadSpec {
    std::string name;
    int V;
    int top_k;
    float top_p;
    float temperature;
    float rep_penalty;
    int n_recent;
    uint32_t seed;
};

struct BenchResult {
    std::string workload;
    std::string impl;
    int V;
    int top_k;
    float top_p;
    float temperature;
    float rep_penalty;
    int n_recent;
    int threads;
    int nucleus_size;
    double median_ms;
    double speedup_vs_naive;
    double tokens_per_sec;
    bool top1_match;
    double topk_id_agreement_pct;
    double max_abs_err;
    bool finite_ok;
    bool verified;
    int sampled_token;
};

static void generate_realistic_logits(
    int V,
    uint32_t seed,
    std::vector<float>& logits,
    std::vector<int>& recent_tokens,
    int n_recent
) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> bg_dist(-2.0f, 2.2f);
    logits.resize(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        logits[i] = bg_dist(rng);
    }

    // Inject realistic heavy-tailed LLM candidate logits (80 tokens spanning [4.5, 11.2])
    // so Top-K=50 / Top-P=0.9 forms a non-trivial multi-token nucleus (~15-35 tokens).
    std::uniform_int_distribution<int> id_dist(0, V - 1);
    std::vector<int> hot_ids;
    hot_ids.reserve(80);
    for (int j = 0; j < 80; ++j) {
        int id = id_dist(rng);
        hot_ids.push_back(id);
        float boost = 11.2f - 0.14f * static_cast<float>(j) - 0.02f * static_cast<float>(j % 5);
        logits[id] = boost;
    }

    // Inject extreme negative logits to stress-test avx2_exp_ps underflow safety
    logits[0] = -120.0f;
    logits[V - 1] = -500.0f;
    if (V > 1000) {
        logits[777] = -88.37626f;
        logits[778] = -89.0f;
    }

    // Build recent_tokens including some hot tokens (to exercise positive rep_penalty),
    // some background negative logits (to exercise negative rep_penalty), and duplicates.
    recent_tokens.clear();
    recent_tokens.reserve(static_cast<size_t>(n_recent));
    for (int i = 0; i < n_recent; ++i) {
        if (i < 12) {
            recent_tokens.push_back(hot_ids[static_cast<size_t>(i * 2)]);
        } else if (i < 20) {
            // Deliberate duplicates to verify deduplication
            recent_tokens.push_back(hot_ids[static_cast<size_t>((i - 12) * 2)]);
        } else {
            recent_tokens.push_back(id_dist(rng));
        }
    }
}

static bool verify_against_oracle(
    const std::vector<std::pair<int, double>>& ref_probs,
    const std::vector<std::pair<int, float>>& got_probs,
    bool& top1_match,
    double& topk_id_agreement_pct,
    double& max_abs_err,
    bool& finite_ok
) {
    top1_match = false;
    topk_id_agreement_pct = 0.0;
    max_abs_err = 0.0;
    finite_ok = true;

    if (ref_probs.empty() || got_probs.empty()) {
        finite_ok = false;
        return false;
    }

    double sum_p = 0.0;
    for (const auto& kv : got_probs) {
        if (!std::isfinite(kv.second) || kv.second < 0.0f) {
            finite_ok = false;
        }
        sum_p += static_cast<double>(kv.second);
    }
    if (!std::isfinite(sum_p) || std::abs(sum_p - 1.0) > 1e-4) {
        finite_ok = false;
    }

    top1_match = (ref_probs[0].first == got_probs[0].first);

    const size_t min_len = std::min(ref_probs.size(), got_probs.size());
    const size_t max_len = std::max(ref_probs.size(), got_probs.size());
    size_t matched = 0;
    for (size_t i = 0; i < min_len; ++i) {
        if (ref_probs[i].first == got_probs[i].first) {
            ++matched;
        }
        double err = std::abs(static_cast<double>(got_probs[i].second) - ref_probs[i].second);
        if (err > max_abs_err) max_abs_err = err;
    }
    for (size_t i = min_len; i < ref_probs.size(); ++i) {
        if (ref_probs[i].second > max_abs_err) max_abs_err = ref_probs[i].second;
    }
    for (size_t i = min_len; i < got_probs.size(); ++i) {
        double v = static_cast<double>(got_probs[i].second);
        if (v > max_abs_err) max_abs_err = v;
    }

    topk_id_agreement_pct = 100.0 * static_cast<double>(matched) / static_cast<double>(max_len);

    return finite_ok && top1_match && (ref_probs.size() == got_probs.size()) &&
           (matched == max_len) && (max_abs_err < 1e-5);
}

static double median_of(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0) return 0.0;
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main() {
    const int threads = omp_get_max_threads();
    std::vector<WorkloadSpec> workloads = {
        {"mistral_32k_topk50_p09", 32000,  50, 0.9f, 0.8f, 1.15f, 128, 202601u},
        {"llama3_128k_topk50_p09", 128256, 50, 0.9f, 0.8f, 1.15f, 128, 202602u},
        {"llama3_128k_greedy",     128256,  1, 1.0f, 0.0f, 1.15f, 128, 202603u},
    };

    std::vector<BenchResult> all_results;
    bool all_ok = true;

    std::printf("NorthStar-Kernel v22 AVX2+OpenMP Fused Logit Sampler Benchmark (OMP_NUM_THREADS=%d)\n", threads);
    std::printf("====================================================================================================\n");
    std::printf("%-24s %-22s %8s %8s %8s %8s %10s %6s\n",
                "Workload", "Impl", "Med(ms)", "Speedup", "NucSz", "TopK%", "MaxAbsErr", "Gate");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    for (const auto& w : workloads) {
        std::vector<float> logits_orig;
        std::vector<int> recent_tokens;
        generate_realistic_logits(w.V, w.seed, logits_orig, recent_tokens, w.n_recent);

        // 1. Exact FP64 Reference Oracle
        std::vector<std::pair<int, double>> ref_probs;
        ref_topk_topp_probs_fp64(
            w.V, logits_orig.data(), recent_tokens.data(), w.n_recent,
            w.rep_penalty, w.temperature, w.top_k, w.top_p, ref_probs
        );

        // Save original values at recent_tokens so we can restore O(n_recent) between v22 runs
        std::vector<std::pair<int, float>> saved_recent;
        saved_recent.reserve(recent_tokens.size());
        for (int tok : recent_tokens) {
            if (tok >= 0 && tok < w.V) {
                saved_recent.push_back({tok, logits_orig[tok]});
            }
        }

        // 2. Naive Scalar FP32 + Full std::sort Baseline
        std::vector<std::pair<int, float>> naive_probs;
        uint64_t rng_naive = 0x123456789abcdef0ULL ^ w.seed;
        int naive_tok = baseline_naive_sampler_fp32(
            w.V, logits_orig.data(), recent_tokens.data(), w.n_recent,
            w.rep_penalty, w.temperature, w.top_k, w.top_p, rng_naive, &naive_probs
        );

        bool naive_top1 = false, naive_finite = false;
        double naive_agree = 0.0, naive_err = 0.0;
        bool naive_ok = verify_against_oracle(
            ref_probs, naive_probs, naive_top1, naive_agree, naive_err, naive_finite
        );

        const int naive_warmup = 3;
        const int naive_iters = (w.V > 65536) ? 15 : 30;
        for (int it = 0; it < naive_warmup; ++it) {
            uint64_t s = 0x123456789abcdef0ULL + static_cast<uint64_t>(it);
            volatile int t = baseline_naive_sampler_fp32(
                w.V, logits_orig.data(), recent_tokens.data(), w.n_recent,
                w.rep_penalty, w.temperature, w.top_k, w.top_p, s, nullptr
            );
            (void)t;
        }
        std::vector<double> naive_times;
        naive_times.reserve(static_cast<size_t>(naive_iters));
        for (int it = 0; it < naive_iters; ++it) {
            uint64_t s = 0x123456789abcdef0ULL + static_cast<uint64_t>(it);
            auto t0 = std::chrono::steady_clock::now();
            volatile int tok = baseline_naive_sampler_fp32(
                w.V, logits_orig.data(), recent_tokens.data(), w.n_recent,
                w.rep_penalty, w.temperature, w.top_k, w.top_p, s, nullptr
            );
            auto t1 = std::chrono::steady_clock::now();
            (void)tok;
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            naive_times.push_back(ms);
        }
        const double naive_med_ms = median_of(naive_times);

        BenchResult r_naive{
            w.name, "naive_scalar_sort_fp32", w.V, w.top_k, w.top_p, w.temperature,
            w.rep_penalty, w.n_recent, 1, static_cast<int>(naive_probs.size()),
            naive_med_ms, 1.0, 1000.0 / naive_med_ms,
            naive_top1, naive_agree, naive_err, naive_finite, naive_ok, naive_tok
        };
        all_results.push_back(r_naive);

        // 3. v22 AVX2 + OpenMP Fused Sampler
        std::vector<float> logits_work = logits_orig;
        std::vector<std::pair<int, float>> v22_probs;
        uint64_t rng_v22 = 0x123456789abcdef0ULL ^ w.seed;
        int v22_tok = avx2_topk_topp_sampler_omp(
            w.V, logits_work.data(), recent_tokens.data(), w.n_recent,
            w.rep_penalty, w.temperature, w.top_k, w.top_p, rng_v22, &v22_probs
        );

        // Verify deterministic repeatability
        for (const auto& kv : saved_recent) logits_work[kv.first] = kv.second;
        uint64_t rng_v22_check = 0x123456789abcdef0ULL ^ w.seed;
        int v22_tok_check = avx2_topk_topp_sampler_omp(
            w.V, logits_work.data(), recent_tokens.data(), w.n_recent,
            w.rep_penalty, w.temperature, w.top_k, w.top_p, rng_v22_check, nullptr
        );

        bool v22_top1 = false, v22_finite = false;
        double v22_agree = 0.0, v22_err = 0.0;
        bool v22_ok = verify_against_oracle(
            ref_probs, v22_probs, v22_top1, v22_agree, v22_err, v22_finite
        ) && (v22_tok == v22_tok_check);

        if (!v22_ok) all_ok = false;

        const int v22_warmup = 20;
        const int v22_iters = 200;
        for (int it = 0; it < v22_warmup; ++it) {
            for (const auto& kv : saved_recent) logits_work[kv.first] = kv.second;
            uint64_t s = 0x123456789abcdef0ULL + static_cast<uint64_t>(it);
            volatile int tok = avx2_topk_topp_sampler_omp(
                w.V, logits_work.data(), recent_tokens.data(), w.n_recent,
                w.rep_penalty, w.temperature, w.top_k, w.top_p, s, nullptr
            );
            (void)tok;
        }
        std::vector<double> v22_times;
        v22_times.reserve(static_cast<size_t>(v22_iters));
        for (int it = 0; it < v22_iters; ++it) {
            for (const auto& kv : saved_recent) logits_work[kv.first] = kv.second;
            uint64_t s = 0x123456789abcdef0ULL + static_cast<uint64_t>(it);
            auto t0 = std::chrono::steady_clock::now();
            volatile int tok = avx2_topk_topp_sampler_omp(
                w.V, logits_work.data(), recent_tokens.data(), w.n_recent,
                w.rep_penalty, w.temperature, w.top_k, w.top_p, s, nullptr
            );
            auto t1 = std::chrono::steady_clock::now();
            (void)tok;
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            v22_times.push_back(ms);
        }
        const double v22_med_ms = median_of(v22_times);
        const double speedup = naive_med_ms / v22_med_ms;

        BenchResult r_v22{
            w.name, "v22_avx2_sampler_omp", w.V, w.top_k, w.top_p, w.temperature,
            w.rep_penalty, w.n_recent, threads, static_cast<int>(v22_probs.size()),
            v22_med_ms, speedup, 1000.0 / v22_med_ms,
            v22_top1, v22_agree, v22_err, v22_finite, v22_ok, v22_tok
        };
        all_results.push_back(r_v22);

        std::printf("%-24s %-22s %8.4f %7.2fx %8d %7.2f%% %10.3e %6s\n",
                    r_naive.workload.c_str(), r_naive.impl.c_str(),
                    r_naive.median_ms, r_naive.speedup_vs_naive, r_naive.nucleus_size,
                    r_naive.topk_id_agreement_pct, r_naive.max_abs_err,
                    r_naive.verified ? "PASS" : "FAIL");
        std::printf("%-24s %-22s %8.4f %7.2fx %8d %7.2f%% %10.3e %6s\n",
                    r_v22.workload.c_str(), r_v22.impl.c_str(),
                    r_v22.median_ms, r_v22.speedup_vs_naive, r_v22.nucleus_size,
                    r_v22.topk_id_agreement_pct, r_v22.max_abs_err,
                    r_v22.verified ? "PASS" : "FAIL");
    }
    std::printf("====================================================================================================\n");

    // Write verified JSON leaderboard
    const std::string out_path = "/home/antigravity/northstar-kernel/results/leaderboard_v22_sampler_4t.json";
    std::ofstream ofs(out_path);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: Failed to open %s for writing\n", out_path.c_str());
        return 1;
    }

    ofs << "{\n";
    ofs << "  \"kernel\": \"v22_avx2_sampler\",\n";
    ofs << "  \"description\": \"128K-Vocabulary AVX2+FMA+OpenMP Fused Top-K / Top-P (Nucleus) / Temperature / Repetition-Penalty Logit Sampler\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_ok ? "true" : "false") << ",\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < all_results.size(); ++i) {
        const auto& r = all_results[i];
        ofs << "    {"
            << "\"workload\":\"" << r.workload << "\","
            << "\"impl\":\"" << r.impl << "\","
            << "\"V\":" << r.V << ","
            << "\"top_k\":" << r.top_k << ","
            << "\"top_p\":" << std::fixed << std::setprecision(2) << r.top_p << ","
            << "\"temperature\":" << std::fixed << std::setprecision(2) << r.temperature << ","
            << "\"rep_penalty\":" << std::fixed << std::setprecision(2) << r.rep_penalty << ","
            << "\"n_recent\":" << r.n_recent << ","
            << "\"threads\":" << r.threads << ","
            << "\"nucleus_size\":" << r.nucleus_size << ","
            << "\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms << ","
            << "\"speedup_vs_naive\":" << std::fixed << std::setprecision(2) << r.speedup_vs_naive << ","
            << "\"tokens_per_sec\":" << std::fixed << std::setprecision(1) << r.tokens_per_sec << ","
            << "\"top1_match\":" << (r.top1_match ? "true" : "false") << ","
            << "\"topk_id_agreement_pct\":" << std::fixed << std::setprecision(2) << r.topk_id_agreement_pct << ","
            << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err << ","
            << "\"finite_ok\":" << (r.finite_ok ? "true" : "false") << ","
            << "\"verified\":" << (r.verified ? "true" : "false") << ","
            << "\"sampled_token\":" << r.sampled_token
            << "}" << (i + 1 < all_results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::printf("Wrote %s (all_verified=%s)\n", out_path.c_str(), all_ok ? "true" : "false");
    return all_ok ? 0 : 1;
}
