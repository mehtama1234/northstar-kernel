// Benchmark & strict verification harness for Track B:
//   - RoPE (ref_rope_inplace vs v6::rope_avx2_omp)
//   - GQA Attention (ref_gqa_attention vs naive_gqa_attention_fp32 vs v6::flash_gqa_attn_avx2_omp)
// Targets real Llama-3-3B GQA shapes (num_heads=24, num_kv_heads=8, head_dim=128).

#include "../oracle/oracle_attn.hpp"
#include "../kernels/v6_flash_attn_rope.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::kernels::v6;

struct AttnShape {
    std::string split;
    std::string label;
    int seq_q;
    int seq_kv;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    bool causal;
};

struct RopeShape {
    std::string split;
    std::string label;
    int seq_len;
    int num_heads;
    int head_dim;
    int pos_offset;
};

struct AttnRow {
    std::string split, shape;
    int seq_q, seq_kv, num_heads, num_kv_heads, head_dim;
    bool causal;
    int threads;
    double naive_ms;
    double flash_ms;
    double speedup_vs_naive;
    double naive_gflops;
    double flash_gflops;
    double naive_max_abs_err;
    double flash_max_abs_err;
    double flash_rmse;
    int64_t naive_score_bytes;
    int64_t flash_scratch_bytes;
    int64_t mem_saved_bytes;
    bool passed;
};

struct RopeRow {
    std::string split, shape;
    int seq_len, num_heads, head_dim, pos_offset, threads;
    double ref_ms;
    double avx2_ms;
    double speedup;
    double max_abs_err;
    double rmse;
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

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_attn_4t.json";
    int threads = omp_get_max_threads();

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    bool all_passed = true;

    // -------------------------------------------------------------------------
    // 1. RoPE Verification & Benchmark (Llama-3-3B: num_heads=24, head_dim=128)
    // -------------------------------------------------------------------------
    std::vector<RopeShape> rope_shapes = {
        {"train",   "rope_decode_s1_p2048",   1,   24, 128, 2048},
        {"train",   "rope_prefill_s64_p0",    64,  24, 128, 0},
        {"heldout", "rope_prefill_s128_p0",   128, 24, 128, 0},
        {"heldout", "rope_prefill_s128_p4096",128, 24, 128, 4096},
    };

    std::vector<RopeRow> rope_rows;
    std::cout << "=== RoPE Verification & Benchmark (threads=" << threads << ") ===\n";
    for (const auto& rs : rope_shapes) {
        const size_t n = static_cast<size_t>(rs.num_heads) * rs.seq_len * rs.head_dim;
        std::vector<float> X_init(n);
        for (auto& v : X_init) v = dist(rng);

        std::vector<float> X_ref = X_init;
        std::vector<float> X_cand = X_init;

        ref_rope_inplace(rs.seq_len, rs.num_heads, rs.head_dim, rs.pos_offset, X_ref.data(), 500000.0f);
        rope_avx2_omp(rs.seq_len, rs.num_heads, rs.head_dim, rs.pos_offset, X_cand.data(), 500000.0f);

        auto vr = verify_arrays(X_cand.data(), X_ref.data(), n, 1e-5, 1e-5);
        bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-5);
        if (!ok) all_passed = false;

        std::vector<float> X_bench = X_init;
        double ref_ms = measure_median_ms([&]() {
            ref_rope_inplace(rs.seq_len, rs.num_heads, rs.head_dim, rs.pos_offset, X_bench.data(), 500000.0f);
        }, 2, 11);
        double avx2_ms = measure_median_ms([&]() {
            rope_avx2_omp(rs.seq_len, rs.num_heads, rs.head_dim, rs.pos_offset, X_bench.data(), 500000.0f);
        }, 3, 21);

        double sp = ref_ms / avx2_ms;
        rope_rows.push_back({rs.split, rs.label, rs.seq_len, rs.num_heads, rs.head_dim, rs.pos_offset,
                             threads, ref_ms, avx2_ms, sp, vr.max_abs_err, vr.rmse, ok});
        std::cout << std::left << std::setw(9) << rs.split
                  << std::setw(24) << rs.label
                  << "ref=" << std::fixed << std::setprecision(4) << std::setw(8) << ref_ms << " ms | "
                  << "avx2=" << std::setw(8) << avx2_ms << " ms | "
                  << std::setprecision(2) << std::setw(6) << sp << "x | "
                  << "max_abs=" << std::scientific << std::setprecision(2) << vr.max_abs_err
                  << " | " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // -------------------------------------------------------------------------
    // 2. GQA FlashAttention Verification & Benchmark (Llama-3-3B: 24H / 8KV / 128D)
    // -------------------------------------------------------------------------
    std::vector<AttnShape> attn_shapes = {
        {"train",   "decode_q1_kv512",    1,   512,  24, 8, 128, true},
        {"train",   "decode_q1_kv2048",   1,   2048, 24, 8, 128, true},
        {"train",   "prefill_q64_kv64",   64,  64,   24, 8, 128, true},
        {"heldout", "decode_q1_kv1024",   1,   1024, 24, 8, 128, true},
        {"heldout", "decode_q1_kv4096",   1,   4096, 24, 8, 128, true},
        {"heldout", "prefill_q128_kv128", 128, 128,  24, 8, 128, true},
    };

    std::vector<AttnRow> attn_rows;
    std::cout << "\n=== GQA FlashAttention Verification & Benchmark (threads=" << threads << ") ===\n";

    for (const auto& s : attn_shapes) {
        const size_t q_sz = static_cast<size_t>(s.num_heads) * s.seq_q * s.head_dim;
        const size_t kv_sz = static_cast<size_t>(s.num_kv_heads) * s.seq_kv * s.head_dim;

        std::vector<float> Q(q_sz), K(kv_sz), V(kv_sz);
        std::vector<float> Out_ref(q_sz, 0.0f);
        std::vector<float> Out_naive(q_sz, 0.0f);
        std::vector<float> Out_flash(q_sz, 0.0f);

        for (auto& v : Q) v = dist(rng);
        for (auto& v : K) v = dist(rng);
        for (auto& v : V) v = dist(rng);

        // Exact FP64 Oracle
        ref_gqa_attention(s.seq_q, s.seq_kv, s.num_heads, s.num_kv_heads, s.head_dim,
                          Q.data(), K.data(), V.data(), Out_ref.data(), s.causal);

        // Naive 3-pass FP32 baseline
        naive_gqa_attention_fp32(s.seq_q, s.seq_kv, s.num_heads, s.num_kv_heads, s.head_dim,
                                 Q.data(), K.data(), V.data(), Out_naive.data(), s.causal);
        auto vr_naive = verify_arrays(Out_naive.data(), Out_ref.data(), q_sz, 1e-4, 1e-4);

        // v6 Online-Softmax FlashAttention (AVX2+FMA+OpenMP)
        flash_gqa_attn_avx2_omp(s.seq_q, s.seq_kv, s.num_heads, s.num_kv_heads, s.head_dim,
                                Q.data(), K.data(), V.data(), Out_flash.data(), s.causal);
        auto vr_flash = verify_arrays(Out_flash.data(), Out_ref.data(), q_sz, 1e-4, 1e-4);

        bool ok = (vr_flash.nan_or_inf_count == 0) && (vr_flash.max_abs_err < 1e-4) &&
                  (vr_naive.nan_or_inf_count == 0) && (vr_naive.max_abs_err < 1e-4);
        if (!ok) all_passed = false;

        // Effective FLOPs (2 * D for QK^T + 2 * D for PV = 4 * D per attended (q, k) pair)
        double eff_pairs = 0.0;
        for (int q = 0; q < s.seq_q; ++q) {
            int max_k = s.causal ? std::min(s.seq_kv - 1, s.seq_kv - s.seq_q + q) : (s.seq_kv - 1);
            eff_pairs += static_cast<double>(max_k + 1);
        }
        const double flops = 4.0 * static_cast<double>(s.num_heads) * eff_pairs * static_cast<double>(s.head_dim);

        const int iters = (s.seq_kv <= 1024 && s.seq_q <= 64) ? 21 : 13;
        double naive_ms = measure_median_ms([&]() {
            naive_gqa_attention_fp32(s.seq_q, s.seq_kv, s.num_heads, s.num_kv_heads, s.head_dim,
                                     Q.data(), K.data(), V.data(), Out_naive.data(), s.causal);
        }, 3, iters);
        double flash_ms = measure_median_ms([&]() {
            flash_gqa_attn_avx2_omp(s.seq_q, s.seq_kv, s.num_heads, s.num_kv_heads, s.head_dim,
                                    Q.data(), K.data(), V.data(), Out_flash.data(), s.causal);
        }, 3, iters);

        double speedup = naive_ms / flash_ms;
        double naive_gf = (flops / (naive_ms * 1e-3)) / 1e9;
        double flash_gf = (flops / (flash_ms * 1e-3)) / 1e9;

        int64_t naive_score_bytes = static_cast<int64_t>(s.num_heads) * s.seq_q * s.seq_kv * static_cast<int64_t>(sizeof(float));
        int64_t per_thread_scores = (s.seq_q == 1) ? (3 * FLASH_BC) : (FLASH_BR * FLASH_BC);
        int64_t flash_scratch_bytes = static_cast<int64_t>(threads) * per_thread_scores * static_cast<int64_t>(sizeof(float));
        int64_t mem_saved_bytes = naive_score_bytes - flash_scratch_bytes;

        attn_rows.push_back({
            s.split, s.label, s.seq_q, s.seq_kv, s.num_heads, s.num_kv_heads, s.head_dim, s.causal,
            threads, naive_ms, flash_ms, speedup, naive_gf, flash_gf,
            vr_naive.max_abs_err, vr_flash.max_abs_err, vr_flash.rmse,
            naive_score_bytes, flash_scratch_bytes, mem_saved_bytes, ok
        });

        std::cout << std::left << std::setw(9) << s.split
                  << std::setw(20) << s.label
                  << "naive=" << std::fixed << std::setprecision(4) << std::setw(8) << naive_ms << " ms | "
                  << "flash=" << std::setw(8) << flash_ms << " ms | "
                  << std::setprecision(2) << std::setw(6) << speedup << "x | "
                  << std::setw(6) << flash_gf << " GF/s | "
                  << "max_abs=" << std::scientific << std::setprecision(2) << vr_flash.max_abs_err
                  << " | score_RAM=" << std::fixed << std::setprecision(1) << (naive_score_bytes / 1024.0) << " KiB -> "
                  << (flash_scratch_bytes / 1024.0) << " KiB L1 | "
                  << (ok ? "PASS" : "FAIL") << "\n";
    }

    // Write JSON report
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"track\": \"Track B — FlashAttention + RoPE (v6_flash_attn_rope)\",\n";
    jf << "  \"model_config\": {\"name\": \"Llama-3-3B GQA\", \"num_heads\": 24, \"num_kv_heads\": 8, \"head_dim\": 128, \"rope_theta\": 500000.0, \"flash_bc\": " << FLASH_BC << "},\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    jf << "  \"rope_results\": [\n";
    for (size_t i = 0; i < rope_rows.size(); ++i) {
        const auto& r = rope_rows[i];
        jf << "    {\"split\":\"" << r.split << "\",\"shape\":\"" << r.shape
           << "\",\"seq_len\":" << r.seq_len << ",\"num_heads\":" << r.num_heads
           << ",\"head_dim\":" << r.head_dim << ",\"pos_offset\":" << r.pos_offset
           << ",\"threads\":" << r.threads
           << ",\"ref_ms\":" << std::fixed << std::setprecision(4) << r.ref_ms
           << ",\"avx2_ms\":" << r.avx2_ms
           << ",\"speedup\":" << std::setprecision(2) << r.speedup
           << ",\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err
           << ",\"rmse\":" << r.rmse
           << ",\"passed\":" << (r.passed ? "true" : "false")
           << "}" << (i + 1 < rope_rows.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"attn_results\": [\n";
    for (size_t i = 0; i < attn_rows.size(); ++i) {
        const auto& r = attn_rows[i];
        jf << "    {\"split\":\"" << r.split << "\",\"shape\":\"" << r.shape
           << "\",\"seq_q\":" << r.seq_q << ",\"seq_kv\":" << r.seq_kv
           << ",\"num_heads\":" << r.num_heads << ",\"num_kv_heads\":" << r.num_kv_heads
           << ",\"head_dim\":" << r.head_dim << ",\"causal\":" << (r.causal ? "true" : "false")
           << ",\"threads\":" << r.threads
           << ",\"naive_ms\":" << std::fixed << std::setprecision(4) << r.naive_ms
           << ",\"flash_ms\":" << r.flash_ms
           << ",\"speedup_vs_naive\":" << std::setprecision(2) << r.speedup_vs_naive
           << ",\"naive_gflops\":" << std::setprecision(2) << r.naive_gflops
           << ",\"flash_gflops\":" << r.flash_gflops
           << ",\"naive_max_abs_err\":" << std::scientific << std::setprecision(3) << r.naive_max_abs_err
           << ",\"flash_max_abs_err\":" << r.flash_max_abs_err
           << ",\"flash_rmse\":" << r.flash_rmse
           << ",\"naive_score_bytes\":" << r.naive_score_bytes
           << ",\"flash_scratch_bytes\":" << r.flash_scratch_bytes
           << ",\"mem_saved_bytes\":" << r.mem_saved_bytes
           << ",\"passed\":" << (r.passed ? "true" : "false")
           << "}" << (i + 1 < attn_rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";

    std::cout << "\nSaved JSON results to " << out_json << " (all_passed=" << (all_passed ? "true" : "false") << ")\n";
    return all_passed ? 0 : 1;
}
