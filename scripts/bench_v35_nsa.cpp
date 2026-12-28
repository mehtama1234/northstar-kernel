// Benchmark & Exact FP64 Verification Harness for NorthStar-Kernel v12.0 Track 1:
//   DeepSeek Native Sparse Attention (NSA) Tri-Branch Hardware-Aligned Decode
//   (Llama-3-3B GQA geometry: 24H / 8KV / 128D, seq_kv = 4096, 8192, 16384)
//
// Compile:
//   g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra scripts/bench_v35_nsa.cpp -o /tmp/bench_v35_nsa
// Run:
//   OMP_NUM_THREADS=4 /tmp/bench_v35_nsa

#include "../oracle/oracle_nsa.hpp"
#include "../kernels/v6_flash_attn_rope.hpp"
#include "../kernels/v35_native_sparse_attn.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

template <typename Fn>
static double benchmark_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        times[static_cast<size_t>(i)] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(times.begin(), times.end());
    return times[static_cast<size_t>(iters) / 2];
}

struct NSAStageResult {
    std::string stage;
    int seq_kv;
    int H;
    int KVH;
    int HD;
    int B_cmp;
    int B_sel;
    int K_sel;
    int W_win;
    int coarse_tokens;
    int selected_fine_tokens;
    int window_tokens;
    int active_kv_tokens;
    double kv_token_reduction;
    double dense_kv_mb;
    double active_kv_mb;
    double v6_dense_ms;
    double v35_nsa_ms;
    double speedup_vs_v6_dense;
    double v6_dense_gflops;
    double v35_nsa_gflops;
    double v35_active_kv_gb_s;
    double max_abs_err;
    double max_rel_err;
    double nrmse;
    int64_t nan_or_inf;
    int topk_matched;
    int topk_total;
    double topk_agreement_pct;
    bool passed;
};

static NSAStageResult run_nsa_stage(
    const std::string& name,
    int seq_kv, int H, int KVH, int HD,
    int warmup, int iters,
    uint32_t seed
) {
    northstar::oracle::NSAConfig ocfg{64, 64, 16, 512};
    northstar::kernels::v35::NSAParams kcfg{64, 64, 16, 512};

    const int num_cmp = (seq_kv + ocfg.B_cmp - 1) / ocfg.B_cmp;
    const int k_sel_eff = std::min(ocfg.K_sel, num_cmp);
    const int win_len = std::min(seq_kv, ocfg.W_win);
    const int sel_fine_tokens = k_sel_eff * ocfg.B_sel;
    const int active_tokens = num_cmp + sel_fine_tokens + win_len;

    const size_t q_elems = static_cast<size_t>(H) * HD;
    const size_t kv_elems = static_cast<size_t>(KVH) * seq_kv * HD;
    const size_t cmp_elems = static_cast<size_t>(KVH) * num_cmp * HD;

    std::vector<float> Q(q_elems);
    std::vector<float> K(kv_elems), V(kv_elems);
    std::vector<float> K_cmp(cmp_elems), V_cmp(cmp_elems);
    std::vector<float> gates(static_cast<size_t>(H) * 3);
    std::vector<float> Out_ref(q_elems), Out_v35(q_elems), Out_v6(q_elems);
    std::vector<int> sel_ref(static_cast<size_t>(KVH) * k_sel_eff);
    std::vector<int> sel_v35(static_cast<size_t>(KVH) * k_sel_eff);

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    std::uniform_real_distribution<float> gate_dist(0.15f, 0.85f);

    for (size_t i = 0; i < q_elems; ++i) Q[i] = norm(rng);
    for (size_t i = 0; i < gates.size(); ++i) gates[i] = gate_dist(rng);

    // Realistic block-structured KV cache: each 64-token block has a shared topic vector
    // plus per-token variation, so mean-pooled K_cmp carries genuine semantic block signal.
    #pragma omp parallel for schedule(static)
    for (int kv_h = 0; kv_h < KVH; ++kv_h) {
        std::mt19937 hrng(seed + 1009u * static_cast<uint32_t>(kv_h + 1));
        std::normal_distribution<float> topic_dist(0.0f, 0.35f);
        std::normal_distribution<float> tok_dist(0.0f, 0.45f);
        std::vector<float> topic(static_cast<size_t>(HD));

        float* K_h = K.data() + static_cast<size_t>(kv_h) * seq_kv * HD;
        float* V_h = V.data() + static_cast<size_t>(kv_h) * seq_kv * HD;

        for (int b = 0; b < num_cmp; ++b) {
            for (int d = 0; d < HD; ++d) topic[static_cast<size_t>(d)] = topic_dist(hrng);
            const int t0 = b * ocfg.B_cmp;
            const int t1 = std::min(t0 + ocfg.B_cmp, seq_kv);
            for (int t = t0; t < t1; ++t) {
                float* k_row = K_h + static_cast<size_t>(t) * HD;
                float* v_row = V_h + static_cast<size_t>(t) * HD;
                for (int d = 0; d < HD; ++d) {
                    k_row[d] = topic[static_cast<size_t>(d)] + tok_dist(hrng);
                    v_row[d] = tok_dist(hrng);
                }
            }
        }
    }

    // Precompute compressed coarse KV cache (maintained incrementally during decode)
    northstar::oracle::compress_kv_blocks_mean(
        seq_kv, KVH, HD, ocfg.B_cmp, K.data(), V.data(), K_cmp.data(), V_cmp.data()
    );

    // 1. Exact FP64 Tri-Branch NSA Oracle
    northstar::oracle::ref_nsa_decode_fp64(
        seq_kv, H, KVH, HD,
        Q.data(), K.data(), V.data(), K_cmp.data(), V_cmp.data(),
        gates.data(), Out_ref.data(), ocfg, sel_ref.data()
    );

    // 2. Correctness run of v35 NSA kernel (capturing selected Top-16 block indices)
    northstar::kernels::v35::nsa_decode_avx2_omp(
        seq_kv, H, KVH, HD,
        Q.data(), K.data(), V.data(), K_cmp.data(), V_cmp.data(),
        gates.data(), Out_v35.data(), kcfg, sel_v35.data()
    );

    auto ver = northstar::oracle::verify_nsa(
        Out_v35.data(), Out_ref.data(), q_elems,
        sel_v35.data(), sel_ref.data(), KVH, k_sel_eff,
        1e-5, 1e-6
    );

    // 3. Head-to-head benchmark: Dense v6 FlashAttention Decode vs v35 Tri-Branch NSA Decode
    double v6_ms = benchmark_median_ms([&]() {
        northstar::kernels::v6::flash_gqa_attn_avx2_omp(
            1, seq_kv, H, KVH, HD,
            Q.data(), K.data(), V.data(), Out_v6.data(), true
        );
    }, warmup, iters);

    double v35_ms = benchmark_median_ms([&]() {
        northstar::kernels::v35::nsa_decode_avx2_omp(
            seq_kv, H, KVH, HD,
            Q.data(), K.data(), V.data(), K_cmp.data(), V_cmp.data(),
            gates.data(), Out_v35.data(), kcfg, nullptr
        );
    }, warmup, iters);

    const double dense_flops = static_cast<double>(H) * static_cast<double>(seq_kv) * 4.0 * static_cast<double>(HD);
    const double nsa_flops = static_cast<double>(H) * static_cast<double>(active_tokens) * 4.0 * static_cast<double>(HD);
    const double dense_kv_bytes = 2.0 * static_cast<double>(KVH) * static_cast<double>(seq_kv) * static_cast<double>(HD) * sizeof(float);
    const double active_kv_bytes = 2.0 * static_cast<double>(KVH) * static_cast<double>(active_tokens) * static_cast<double>(HD) * sizeof(float);

    NSAStageResult r{};
    r.stage = name;
    r.seq_kv = seq_kv;
    r.H = H;
    r.KVH = KVH;
    r.HD = HD;
    r.B_cmp = ocfg.B_cmp;
    r.B_sel = ocfg.B_sel;
    r.K_sel = k_sel_eff;
    r.W_win = win_len;
    r.coarse_tokens = num_cmp;
    r.selected_fine_tokens = sel_fine_tokens;
    r.window_tokens = win_len;
    r.active_kv_tokens = active_tokens;
    r.kv_token_reduction = static_cast<double>(seq_kv) / static_cast<double>(active_tokens);
    r.dense_kv_mb = dense_kv_bytes / (1024.0 * 1024.0);
    r.active_kv_mb = active_kv_bytes / (1024.0 * 1024.0);
    r.v6_dense_ms = v6_ms;
    r.v35_nsa_ms = v35_ms;
    r.speedup_vs_v6_dense = v6_ms / v35_ms;
    r.v6_dense_gflops = dense_flops / (v6_ms * 1e6);
    r.v35_nsa_gflops = nsa_flops / (v35_ms * 1e6);
    r.v35_active_kv_gb_s = active_kv_bytes / (v35_ms * 1e6);
    r.max_abs_err = ver.max_abs_err;
    r.max_rel_err = ver.max_rel_err;
    r.nrmse = ver.nrmse;
    r.nan_or_inf = ver.nan_or_inf_count;
    r.topk_matched = ver.topk_matched;
    r.topk_total = ver.topk_total;
    r.topk_agreement_pct = ver.topk_agreement_pct;
    r.passed = ver.passed;
    return r;
}

int main() {
    const int threads = omp_get_max_threads();
    std::cout << "===================================================================================\n";
    std::cout << "NorthStar-Kernel v12.0 Track 1 — DeepSeek Native Sparse Attention (NSA) Decode\n";
    std::cout << "Geometry: Llama-3-3B (24H / 8KV / 128D) | Threads: " << threads << "\n";
    std::cout << "Branches: B_cmp=64, K_sel=16x64 (1,024 fine), W_win=512 + Per-Head Gated Combine\n";
    std::cout << "===================================================================================\n\n";

    std::vector<NSAStageResult> results;
    results.push_back(run_nsa_stage("nsa_decode_4k",   4096, 24, 8, 128, 10, 40, 12001));
    results.push_back(run_nsa_stage("nsa_decode_8k",   8192, 24, 8, 128, 10, 35, 12002));
    results.push_back(run_nsa_stage("nsa_decode_16k", 16384, 24, 8, 128,  8, 25, 12003));

    std::printf("%-16s | %6s | %6s | %6s | %9s | %9s | %7s | %9s | %9s | %7s | %s\n",
                "Stage", "SeqKV", "Active", "KVRed", "v6_ms", "v35_ms", "Speedup",
                "MaxAbsErr", "NRMSE", "Top16%", "Status");
    std::printf("-----------------+--------+--------+--------+-----------+-----------+---------+-----------+-----------+---------+-------\n");

    bool all_passed = true;
    for (const auto& r : results) {
        all_passed = all_passed && r.passed;
        std::printf("%-16s | %6d | %6d | %5.2fx | %9.4f | %9.4f | %6.2fx | %9.2e | %9.2e | %6.1f%% | %s\n",
                    r.stage.c_str(), r.seq_kv, r.active_kv_tokens, r.kv_token_reduction,
                    r.v6_dense_ms, r.v35_nsa_ms, r.speedup_vs_v6_dense,
                    r.max_abs_err, r.nrmse, r.topk_agreement_pct,
                    r.passed ? "PASS" : "FAIL");
    }

    const std::string out_path = "/home/antigravity/northstar-kernel/results/leaderboard_v35_nsa_4t.json";
    std::ofstream jf(out_path);
    jf << "{\n";
    jf << "  \"track\": \"Track 1 — DeepSeek Native Sparse Attention (NSA) Tri-Branch Hardware-Aligned Decode (v35_native_sparse_attn)\",\n";
    jf << "  \"kernel\": \"v35_native_sparse_attn\",\n";
    jf << "  \"baseline_kernel\": \"v6_flash_attn_rope::flash_gqa_attn_avx2_omp\",\n";
    jf << "  \"geometry\": {\"H\": 24, \"KVH\": 8, \"HD\": 128, \"group_size\": 3},\n";
    jf << "  \"nsa_config\": {\"B_cmp\": 64, \"B_sel\": 64, \"K_sel\": 16, \"W_win\": 512},\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"tolerances\": {\"max_abs_err\": 1.00e-05, \"nrmse\": 1.00e-06, \"topk_agreement_pct\": 100.0},\n";
    jf << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    jf << "  \"stages\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {"
           << "\"stage\":\"" << r.stage << "\","
           << "\"seq_kv\":" << r.seq_kv << ","
           << "\"H\":" << r.H << ","
           << "\"KVH\":" << r.KVH << ","
           << "\"HD\":" << r.HD << ","
           << "\"coarse_tokens\":" << r.coarse_tokens << ","
           << "\"selected_fine_tokens\":" << r.selected_fine_tokens << ","
           << "\"window_tokens\":" << r.window_tokens << ","
           << "\"active_kv_tokens\":" << r.active_kv_tokens << ","
           << "\"kv_token_reduction\":" << std::fixed << std::setprecision(2) << r.kv_token_reduction << ","
           << "\"dense_kv_mb\":" << std::fixed << std::setprecision(2) << r.dense_kv_mb << ","
           << "\"active_kv_mb\":" << std::fixed << std::setprecision(2) << r.active_kv_mb << ","
           << "\"v6_dense_ms\":" << std::fixed << std::setprecision(4) << r.v6_dense_ms << ","
           << "\"v35_nsa_ms\":" << std::fixed << std::setprecision(4) << r.v35_nsa_ms << ","
           << "\"speedup_vs_v6_dense\":" << std::fixed << std::setprecision(2) << r.speedup_vs_v6_dense << ","
           << "\"v6_dense_gflops\":" << std::fixed << std::setprecision(2) << r.v6_dense_gflops << ","
           << "\"v35_nsa_gflops\":" << std::fixed << std::setprecision(2) << r.v35_nsa_gflops << ","
           << "\"v35_active_kv_gb_s\":" << std::fixed << std::setprecision(2) << r.v35_active_kv_gb_s << ","
           << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err << ","
           << "\"max_rel_err\":" << std::scientific << std::setprecision(3) << r.max_rel_err << ","
           << "\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse << ","
           << "\"nan_or_inf\":" << r.nan_or_inf << ","
           << "\"topk_matched\":" << r.topk_matched << ","
           << "\"topk_total\":" << r.topk_total << ","
           << "\"topk_agreement_pct\":" << std::fixed << std::setprecision(1) << r.topk_agreement_pct << ","
           << "\"passed\":" << (r.passed ? "true" : "false")
           << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "\nSaved JSON leaderboard to: " << out_path << "\n";
    return all_passed ? 0 : 1;
}
