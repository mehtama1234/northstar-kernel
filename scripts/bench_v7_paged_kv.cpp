// Benchmark & strict verification harness for Track 1 (NorthStar-Kernel v2.0):
//   Paged Q8_0 KV-Cache FlashAttention (v7_paged_q8_kv_attn)
//   vs Contiguous FP32 FlashAttention (v6_flash_attn_rope)
//   vs Exact FP64 Oracle (oracle_attn::ref_gqa_attention)
//
// Targets Llama-3-3B long-context GQA decode:
//   seq_q = 1, num_heads = 24, num_kv_heads = 8, head_dim = 128
//   kv_len = 1024, 4096, 8192, 16384
// Uses a deterministic shuffled page_table to test realistic non-contiguous physical pages.

#include "../oracle/oracle_attn.hpp"
#include "../kernels/v6_flash_attn_rope.hpp"
#include "../kernels/v7_paged_q8_kv_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::kernels::v6;
using namespace northstar::kernels::v7;

struct BenchRow {
    std::string shape;
    int seq_q;
    int kv_len;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int page_size;
    int num_pages;
    int threads;
    double v6_fp32_ms;
    double v7_paged_q8_ms;
    double speedup_vs_v6;
    double v6_gflops;
    double v7_gflops;
    double kv_ram_fp32_mb;
    double kv_ram_q8_mb;
    double kv_ram_reduction;
    double v6_nrmse;
    double v7_nrmse;
    double v7_max_abs_err;
    int64_t v7_nan_or_inf;
    bool passed;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup = 3, int iters = 15) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t;
    t.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static double compute_rms(const std::vector<float>& v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(sq / static_cast<double>(v.size()));
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v7_paged_kv_4t.json";
    const int threads = omp_get_max_threads();

    constexpr int seq_q = 1;
    constexpr int num_heads = 24;
    constexpr int num_kv_heads = 8;
    constexpr int head_dim = 128;
    constexpr double nrmse_tol = 2e-2;

    const std::vector<int> kv_lens = {1024, 4096, 8192, 16384};

    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<BenchRow> rows;
    bool all_passed = true;

    std::cout << "=== NorthStar-Kernel v7 Paged Q8_0 KV-Cache FlashAttention (Llama-3-3B Decode, 24H/8KV/128D, threads="
              << threads << ") ===\n";

    for (int kv_len : kv_lens) {
        const size_t q_sz = static_cast<size_t>(num_heads) * seq_q * head_dim;
        const size_t kv_sz = static_cast<size_t>(num_kv_heads) * kv_len * head_dim;

        std::vector<float> Q(q_sz), K(kv_sz), V(kv_sz);
        std::vector<float> Out_ref(q_sz, 0.0f);
        std::vector<float> Out_v6(q_sz, 0.0f);
        std::vector<float> Out_v7(q_sz, 0.0f);

        for (auto& v : Q) v = dist(rng);
        for (auto& v : K) v = dist(rng);
        for (auto& v : V) v = dist(rng);

        // Create a non-trivial shuffled page table to verify page-table indirection
        const int num_pages = (kv_len + PAGE_SIZE - 1) / PAGE_SIZE;
        std::vector<int32_t> page_table(static_cast<size_t>(num_pages));
        std::iota(page_table.begin(), page_table.end(), 0);
        std::shuffle(page_table.begin(), page_table.end(), rng);

        PagedQ8KVCache cache;
        quantize_kv_to_paged_q8(kv_len, num_kv_heads, head_dim, K.data(), V.data(), cache, &page_table);

        // 1. Exact FP64 Oracle
        ref_gqa_attention(seq_q, kv_len, num_heads, num_kv_heads, head_dim,
                          Q.data(), K.data(), V.data(), Out_ref.data(), true);
        const double ref_rms = compute_rms(Out_ref);

        // 2. Contiguous FP32 FlashAttention (v6)
        flash_gqa_attn_avx2_omp(seq_q, kv_len, num_heads, num_kv_heads, head_dim,
                                Q.data(), K.data(), V.data(), Out_v6.data(), true);
        auto vr_v6 = verify_arrays(Out_v6.data(), Out_ref.data(), q_sz, 1e-4, 1e-4);
        const double v6_nrmse = (ref_rms > 0.0) ? (vr_v6.rmse / ref_rms) : 0.0;

        // 3. Paged Q8_0 FlashAttention (v7)
        paged_q8_gqa_decode_avx2_omp(kv_len, num_heads, Q.data(), cache, Out_v7.data());
        auto vr_v7 = verify_arrays(Out_v7.data(), Out_ref.data(), q_sz, 1.0, 0.1);
        const double v7_nrmse = (ref_rms > 0.0) ? (vr_v7.rmse / ref_rms) : 0.0;

        const bool ok = (vr_v7.nan_or_inf_count == 0) && (v7_nrmse < nrmse_tol) &&
                        (vr_v6.nan_or_inf_count == 0);
        if (!ok) all_passed = false;

        // Benchmark timings
        const int iters = (kv_len <= 4096) ? 21 : 15;
        const double v6_ms = measure_median_ms([&]() {
            flash_gqa_attn_avx2_omp(seq_q, kv_len, num_heads, num_kv_heads, head_dim,
                                    Q.data(), K.data(), V.data(), Out_v6.data(), true);
        }, 3, iters);

        const double v7_ms = measure_median_ms([&]() {
            paged_q8_gqa_decode_avx2_omp(kv_len, num_heads, Q.data(), cache, Out_v7.data());
        }, 3, iters);

        const double speedup = v6_ms / v7_ms;
        // Effective FLOPs: 2*D (QK^T) + 2*D (PV) = 4*D per (head, kv_token)
        const double flops = 4.0 * static_cast<double>(num_heads) * static_cast<double>(kv_len) * static_cast<double>(head_dim);
        const double v6_gf = (flops / (v6_ms * 1e-3)) / 1e9;
        const double v7_gf = (flops / (v7_ms * 1e-3)) / 1e9;

        const double fp32_bytes = 2.0 * static_cast<double>(kv_sz) * sizeof(float);
        const double q8_bytes = static_cast<double>(cache.kv_bytes());
        const double fp32_mb = fp32_bytes / (1024.0 * 1024.0);
        const double q8_mb = q8_bytes / (1024.0 * 1024.0);
        const double ram_red = fp32_bytes / q8_bytes;

        const std::string shape = "decode_q1_kv" + std::to_string(kv_len);
        rows.push_back({
            shape, seq_q, kv_len, num_heads, num_kv_heads, head_dim,
            PAGE_SIZE, num_pages, threads,
            v6_ms, v7_ms, speedup, v6_gf, v7_gf,
            fp32_mb, q8_mb, ram_red,
            v6_nrmse, v7_nrmse, vr_v7.max_abs_err, vr_v7.nan_or_inf_count, ok
        });

        std::cout << std::left << std::setw(18) << shape
                  << "v6_fp32=" << std::fixed << std::setprecision(4) << std::setw(8) << v6_ms << " ms | "
                  << "v7_q8=" << std::setw(8) << v7_ms << " ms | "
                  << std::setprecision(2) << std::setw(5) << speedup << "x | "
                  << "KV_RAM=" << std::setw(6) << fp32_mb << "->" << std::setw(5) << q8_mb << " MB ("
                  << ram_red << "x) | "
                  << "NRMSE=" << std::scientific << std::setprecision(2) << v7_nrmse
                  << " | " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // Write JSON leaderboard
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"track\": \"Track 1 — Paged Q8_0 KV-Cache FlashAttention (v7_paged_q8_kv_attn)\",\n";
    jf << "  \"model_config\": {\"name\": \"Llama-3-3B GQA Decode\", \"seq_q\": " << seq_q
       << ", \"num_heads\": " << num_heads << ", \"num_kv_heads\": " << num_kv_heads
       << ", \"head_dim\": " << head_dim << ", \"page_size\": " << PAGE_SIZE
       << ", \"q8_block_size\": " << Q8_BLOCK_SIZE
       << ", \"bytes_per_kv_vec_fp32\": " << (head_dim * 4)
       << ", \"bytes_per_kv_vec_q8\": " << ((head_dim / Q8_BLOCK_SIZE) * static_cast<int>(sizeof(Q8Block))) << "},\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"nrmse_tolerance\": " << std::scientific << std::setprecision(1) << nrmse_tol << ",\n";
    jf << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    jf << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"shape\":\"" << r.shape
           << "\",\"seq_q\":" << r.seq_q
           << ",\"kv_len\":" << r.kv_len
           << ",\"num_heads\":" << r.num_heads
           << ",\"num_kv_heads\":" << r.num_kv_heads
           << ",\"head_dim\":" << r.head_dim
           << ",\"page_size\":" << r.page_size
           << ",\"num_pages\":" << r.num_pages
           << ",\"threads\":" << r.threads
           << ",\"v6_fp32_ms\":" << std::fixed << std::setprecision(4) << r.v6_fp32_ms
           << ",\"v7_paged_q8_ms\":" << r.v7_paged_q8_ms
           << ",\"speedup_vs_v6\":" << std::setprecision(2) << r.speedup_vs_v6
           << ",\"v6_gflops\":" << r.v6_gflops
           << ",\"v7_gflops\":" << r.v7_gflops
           << ",\"kv_ram_fp32_mb\":" << std::setprecision(3) << r.kv_ram_fp32_mb
           << ",\"kv_ram_q8_mb\":" << r.kv_ram_q8_mb
           << ",\"kv_ram_reduction\":" << std::setprecision(2) << r.kv_ram_reduction
           << ",\"v6_nrmse\":" << std::scientific << std::setprecision(3) << r.v6_nrmse
           << ",\"v7_nrmse\":" << r.v7_nrmse
           << ",\"v7_max_abs_err\":" << r.v7_max_abs_err
           << ",\"v7_nan_or_inf\":" << r.v7_nan_or_inf
           << ",\"passed\":" << (r.passed ? "true" : "false")
           << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "\nWrote " << out_json << " | all_passed=" << (all_passed ? "TRUE" : "FALSE") << "\n";
    return all_passed ? 0 : 1;
}
