// Benchmark & strict verification harness for Track 1 (NorthStar-Kernel v5.0):
//   DeepSeek-V3 Multi-Head Latent Attention (MLA) with Matrix Absorption (v14_deepseek_mla)
//   vs Unabsorbed FP32 Naive Baseline (oracle_mla::baseline_mla_unabsorbed_fp32)
//   vs Exact FP64 Unabsorbed Oracle (oracle_mla::ref_mla_decode_fp64)
//
// Config: num_heads = 16, head_dim = 128, d_latent = 512, seq_q = 1
//   seq_kv = 1024, 4096, 8192, 16384
//   KV cache compression vs FP32 MHA (16,384 B/tok):
//     - MLA FP32:  2,048 B/tok (8.00x)
//     - MLA Q8_0:    576 B/tok (28.44x)

#include "../oracle/oracle_mla.hpp"
#include "../kernels/v14_deepseek_mla.hpp"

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

using namespace northstar::oracle;
using namespace northstar::kernels::v14;

struct BenchRow {
    std::string shape;
    int seq_kv;
    int num_heads;
    int head_dim;
    int d_latent;
    int threads;
    double unabsorbed_fp32_ms;
    double absorbed_fp32_ms;
    double absorbed_q8_ms;
    double speedup_fp32_vs_unabsorbed;
    double speedup_q8_vs_unabsorbed;
    double speedup_q8_vs_fp32;
    double kv_ram_mha_fp32_mb;
    double kv_ram_mla_fp32_mb;
    double kv_ram_mla_q8_mb;
    double kv_compression_fp32;
    double kv_compression_q8;
    double fp32_max_abs_err;
    double fp32_nrmse;
    int64_t fp32_nan_or_inf;
    double q8_max_abs_err;
    double q8_nrmse;
    int64_t q8_nan_or_inf;
    bool passed;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t;
    t.reserve(static_cast<size_t>(iters));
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
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v14_mla_4t.json";
    const int threads = omp_get_max_threads();

    constexpr int num_heads = 16;
    constexpr int head_dim = 128;
    constexpr int d_latent = 512;
    constexpr double fp32_max_abs_tol = 1e-4;
    constexpr double fp32_nrmse_tol = 1e-5;
    constexpr double q8_nrmse_tol = 1e-2;

    const std::vector<int> seq_kv_list = {1024, 4096, 8192, 16384};

    std::mt19937 rng(202614);
    std::normal_distribution<float> act_dist(0.0f, 1.0f);
    std::normal_distribution<float> w_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(d_latent)));

    const size_t q_sz = static_cast<size_t>(num_heads) * head_dim;
    const size_t w_sz = static_cast<size_t>(num_heads) * head_dim * d_latent;

    std::vector<float> Q(q_sz);
    std::vector<float> W_UK(w_sz);
    std::vector<float> W_UV(w_sz);
    for (auto& v : Q) v = act_dist(rng);
    for (auto& v : W_UK) v = w_dist(rng);
    for (auto& v : W_UV) v = w_dist(rng);

    std::vector<BenchRow> rows;
    bool all_passed = true;

    std::cout << "=== NorthStar-Kernel v14 DeepSeek-V3 MLA with Matrix Absorption "
              << "(16H / 128D / 512L, threads=" << threads << ") ===\n";

    for (int seq_kv : seq_kv_list) {
        const size_t c_sz = static_cast<size_t>(seq_kv) * d_latent;
        const size_t nb = static_cast<size_t>(d_latent / Q8_BLOCK_SIZE);

        std::vector<float> c_KV(c_sz);
        for (auto& v : c_KV) v = act_dist(rng);

        std::vector<Q8Block> c_KV_q8(static_cast<size_t>(seq_kv) * nb);
        quantize_latent_cache_q8_omp(seq_kv, d_latent, c_KV.data(), c_KV_q8.data());

        std::vector<float> Out_ref(q_sz, 0.0f);
        std::vector<float> Out_base(q_sz, 0.0f);
        std::vector<float> Out_fp32(q_sz, 0.0f);
        std::vector<float> Out_q8(q_sz, 0.0f);

        // 1. Exact FP64 Unabsorbed Reference Oracle
        ref_mla_decode_fp64(seq_kv, num_heads, head_dim, d_latent,
                            Q.data(), c_KV.data(), W_UK.data(), W_UV.data(), Out_ref.data());
        const double ref_rms = compute_rms(Out_ref);

        // 2. Unabsorbed FP32 Naive Baseline
        baseline_mla_unabsorbed_fp32(seq_kv, num_heads, head_dim, d_latent,
                                     Q.data(), c_KV.data(), W_UK.data(), W_UV.data(), Out_base.data());
        auto vr_base = verify_arrays(Out_base.data(), Out_ref.data(), q_sz, fp32_max_abs_tol, 1e-4);

        // 3. Matrix-Absorbed FP32 AVX2+OMP
        mla_decode_absorbed_fp32_avx2_omp(seq_kv, num_heads, head_dim, d_latent,
                                          Q.data(), c_KV.data(), W_UK.data(), W_UV.data(), Out_fp32.data());
        auto vr_fp32 = verify_arrays(Out_fp32.data(), Out_ref.data(), q_sz, fp32_max_abs_tol, 1e-4);
        const double fp32_nrmse = (ref_rms > 0.0) ? (vr_fp32.rmse / ref_rms) : 0.0;

        // 4. Matrix-Absorbed Q8_0 AVX2+OMP
        mla_decode_absorbed_q8_avx2_omp(seq_kv, num_heads, head_dim, d_latent,
                                        Q.data(), c_KV_q8.data(), W_UK.data(), W_UV.data(), Out_q8.data());
        auto vr_q8 = verify_arrays(Out_q8.data(), Out_ref.data(), q_sz, 1.0, 0.1);
        const double q8_nrmse = (ref_rms > 0.0) ? (vr_q8.rmse / ref_rms) : 0.0;

        const bool ok_base = (vr_base.nan_or_inf_count == 0);
        const bool ok_fp32 = (vr_fp32.nan_or_inf_count == 0) &&
                             (vr_fp32.max_abs_err < fp32_max_abs_tol) &&
                             (fp32_nrmse < fp32_nrmse_tol);
        const bool ok_q8 = (vr_q8.nan_or_inf_count == 0) &&
                           (q8_nrmse < q8_nrmse_tol);
        const bool ok = ok_base && ok_fp32 && ok_q8;
        if (!ok) all_passed = false;

        // Benchmark timings (median)
        const int base_warmup = (seq_kv <= 4096) ? 1 : 0;
        const int base_iters = (seq_kv <= 4096) ? 3 : 1;
        const double unabs_ms = measure_median_ms([&]() {
            baseline_mla_unabsorbed_fp32(seq_kv, num_heads, head_dim, d_latent,
                                         Q.data(), c_KV.data(), W_UK.data(), W_UV.data(), Out_base.data());
        }, base_warmup, base_iters);

        const int fast_iters = (seq_kv <= 4096) ? 25 : 15;
        const double fp32_ms = measure_median_ms([&]() {
            mla_decode_absorbed_fp32_avx2_omp(seq_kv, num_heads, head_dim, d_latent,
                                              Q.data(), c_KV.data(), W_UK.data(), W_UV.data(), Out_fp32.data());
        }, 3, fast_iters);

        const double q8_ms = measure_median_ms([&]() {
            mla_decode_absorbed_q8_avx2_omp(seq_kv, num_heads, head_dim, d_latent,
                                            Q.data(), c_KV_q8.data(), W_UK.data(), W_UV.data(), Out_q8.data());
        }, 3, fast_iters);

        const double mha_fp32_bytes = 2.0 * static_cast<double>(num_heads) * head_dim * sizeof(float) * seq_kv;
        const double mla_fp32_bytes = static_cast<double>(seq_kv) * d_latent * sizeof(float);
        const double mla_q8_bytes = static_cast<double>(seq_kv) * nb * sizeof(Q8Block);

        BenchRow row;
        row.shape = "mla_decode_kv" + std::to_string(seq_kv);
        row.seq_kv = seq_kv;
        row.num_heads = num_heads;
        row.head_dim = head_dim;
        row.d_latent = d_latent;
        row.threads = threads;
        row.unabsorbed_fp32_ms = unabs_ms;
        row.absorbed_fp32_ms = fp32_ms;
        row.absorbed_q8_ms = q8_ms;
        row.speedup_fp32_vs_unabsorbed = unabs_ms / fp32_ms;
        row.speedup_q8_vs_unabsorbed = unabs_ms / q8_ms;
        row.speedup_q8_vs_fp32 = fp32_ms / q8_ms;
        row.kv_ram_mha_fp32_mb = mha_fp32_bytes / (1024.0 * 1024.0);
        row.kv_ram_mla_fp32_mb = mla_fp32_bytes / (1024.0 * 1024.0);
        row.kv_ram_mla_q8_mb = mla_q8_bytes / (1024.0 * 1024.0);
        row.kv_compression_fp32 = mha_fp32_bytes / mla_fp32_bytes;
        row.kv_compression_q8 = mha_fp32_bytes / mla_q8_bytes;
        row.fp32_max_abs_err = vr_fp32.max_abs_err;
        row.fp32_nrmse = fp32_nrmse;
        row.fp32_nan_or_inf = vr_fp32.nan_or_inf_count;
        row.q8_max_abs_err = vr_q8.max_abs_err;
        row.q8_nrmse = q8_nrmse;
        row.q8_nan_or_inf = vr_q8.nan_or_inf_count;
        row.passed = ok;
        rows.push_back(row);

        std::cout << std::fixed << std::setprecision(3)
                  << "seq_kv=" << std::setw(5) << seq_kv
                  << " | Unabs: " << std::setw(8) << unabs_ms << " ms"
                  << " | Abs-FP32: " << std::setw(6) << fp32_ms << " ms (" << std::setw(6) << std::setprecision(1) << row.speedup_fp32_vs_unabsorbed << "x)"
                  << " | Abs-Q8: " << std::setw(6) << std::setprecision(3) << q8_ms << " ms (" << std::setw(6) << std::setprecision(1) << row.speedup_q8_vs_unabsorbed << "x)"
                  << " | RAM: " << std::setprecision(2) << row.kv_ram_mha_fp32_mb << "->" << row.kv_ram_mla_q8_mb << " MB (" << row.kv_compression_q8 << "x)"
                  << " | FP32 NRMSE=" << std::scientific << std::setprecision(2) << fp32_nrmse
                  << " max_abs=" << vr_fp32.max_abs_err
                  << " | Q8 NRMSE=" << q8_nrmse
                  << " | " << (ok ? "PASS" : "FAIL") << std::endl;
    }

    // Write JSON leaderboard
    std::ofstream f(out_json);
    f << "{\n";
    f << "  \"track\": \"Track 1 — DeepSeek-V3 MLA with Matrix Absorption (v14_deepseek_mla)\",\n";
    f << "  \"model_config\": {\"name\": \"DeepSeek-V3 MLA Decode\", \"seq_q\": 1, \"num_heads\": " << num_heads
      << ", \"head_dim\": " << head_dim << ", \"d_latent\": " << d_latent
      << ", \"q8_block_size\": " << Q8_BLOCK_SIZE
      << ", \"bytes_per_tok_mha_fp32\": " << (2 * num_heads * head_dim * sizeof(float))
      << ", \"bytes_per_tok_mla_fp32\": " << (d_latent * sizeof(float))
      << ", \"bytes_per_tok_mla_q8\": " << ((d_latent / Q8_BLOCK_SIZE) * sizeof(Q8Block)) << "},\n";
    f << "  \"threads\": " << threads << ",\n";
    f << "  \"tolerances\": {\"fp32_max_abs_err\": " << std::scientific << fp32_max_abs_tol
      << ", \"fp32_nrmse\": " << fp32_nrmse_tol
      << ", \"q8_nrmse\": " << q8_nrmse_tol << "},\n";
    f << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    f << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        f << "    {"
          << "\"shape\":\"" << r.shape << "\","
          << "\"seq_kv\":" << r.seq_kv << ","
          << "\"num_heads\":" << r.num_heads << ","
          << "\"head_dim\":" << r.head_dim << ","
          << "\"d_latent\":" << r.d_latent << ","
          << "\"threads\":" << r.threads << ","
          << std::fixed << std::setprecision(4)
          << "\"unabsorbed_fp32_ms\":" << r.unabsorbed_fp32_ms << ","
          << "\"absorbed_fp32_ms\":" << r.absorbed_fp32_ms << ","
          << "\"absorbed_q8_ms\":" << r.absorbed_q8_ms << ","
          << std::setprecision(2)
          << "\"speedup_fp32_vs_unabsorbed\":" << r.speedup_fp32_vs_unabsorbed << ","
          << "\"speedup_q8_vs_unabsorbed\":" << r.speedup_q8_vs_unabsorbed << ","
          << "\"speedup_q8_vs_fp32\":" << r.speedup_q8_vs_fp32 << ","
          << std::setprecision(3)
          << "\"kv_ram_mha_fp32_mb\":" << r.kv_ram_mha_fp32_mb << ","
          << "\"kv_ram_mla_fp32_mb\":" << r.kv_ram_mla_fp32_mb << ","
          << "\"kv_ram_mla_q8_mb\":" << r.kv_ram_mla_q8_mb << ","
          << std::setprecision(2)
          << "\"kv_compression_fp32\":" << r.kv_compression_fp32 << ","
          << "\"kv_compression_q8\":" << r.kv_compression_q8 << ","
          << std::scientific << std::setprecision(3)
          << "\"fp32_max_abs_err\":" << r.fp32_max_abs_err << ","
          << "\"fp32_nrmse\":" << r.fp32_nrmse << ","
          << "\"fp32_nan_or_inf\":" << r.fp32_nan_or_inf << ","
          << "\"q8_max_abs_err\":" << r.q8_max_abs_err << ","
          << "\"q8_nrmse\":" << r.q8_nrmse << ","
          << "\"q8_nan_or_inf\":" << r.q8_nan_or_inf << ","
          << "\"passed\":" << (r.passed ? "true" : "false")
          << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
    f.close();

    std::cout << "\nSaved JSON to " << out_json << " (all_passed=" << (all_passed ? "true" : "false") << ")\n";
    return all_passed ? 0 : 1;
}
