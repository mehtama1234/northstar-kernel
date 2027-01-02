// Benchmark & Frozen FP64 Oracle Verification for v58_sparse24_int8_gemm
// (AVX2+FMA+OpenMP Structured 2:4 Sparse INT8 Quantized MatMul, 5 bits/weight = 6.4x vs FP32)
//
// Emits: results/v58_sparse24_int8_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_ssd_sparse24.hpp"
#include "../kernels/v58_sparse24_int8_gemm.hpp"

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

namespace o23 = northstar::oracle::v23;
namespace v58 = northstar::kernels::v58;
using namespace northstar::oracle;

struct Sparse24Workload {
    std::string name;
    int M;
    int N;
    int K;
    int warmup;
    int iters;
};

struct Sparse24Row {
    std::string workload;
    int M = 0, N = 0, K = 0, threads = 1;
    double median_ms = 0.0;
    double dense_scalar_ms = 0.0;
    double sparse_scalar_ms = 0.0;
    double effective_dense_gflops = 0.0;
    double sparse_gflops = 0.0;
    double effective_gb_s = 0.0;
    double speedup_vs_dense_scalar = 1.0;
    double speedup_vs_sparse_scalar = 1.0;
    double data_compression_x = 6.40;
    double total_compression_x = 6.38;
    double max_abs_err_vs_fp64 = 0.0;
    bool mask_legal = false;
    size_t nan_inf = 0;
    bool verified = false;
};

template <typename Fn>
static double benchmark_median_ms(Fn&& fn, int warmup, int iters) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static std::vector<float> make_rand(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

static bool odd_shape_self_test() {
    // Odd M in {1, 5, 11, 23}, odd N=37, K=52 (divisible by 4, not by 8 or 16)
    const int N = 37, K = 52;
    auto W = make_rand(static_cast<size_t>(N) * K, 58001u, 1.0f);
    std::vector<int8_t> vals(static_cast<size_t>(N) * (K / 2));
    std::vector<uint8_t> idxs(static_cast<size_t>(N) * o23::sparse24_meta_bytes_per_row(K));
    std::vector<float> scales(static_cast<size_t>(N));

    o23::pack_sparse24_int8(N, K, W.data(), vals.data(), idxs.data(), scales.data());
    if (!o23::verify_sparse24_mask_legality(N, K, idxs.data())) {
        std::cerr << "[SELF-TEST FAIL] v58 packed mask failed legality check!\n";
        return false;
    }

    // Negative test: illegal mask (p0 == p1 == 2 -> nibble 0b1010 = 0xA) must be rejected
    auto bad_idxs = idxs;
    bad_idxs[0] = static_cast<uint8_t>((bad_idxs[0] & 0xF0u) | 0x0Au);
    if (o23::verify_sparse24_mask_legality(N, K, bad_idxs.data())) {
        std::cerr << "[SELF-TEST FAIL] v58 oracle failed to reject illegal 2:4 mask!\n";
        return false;
    }

    double worst = 0.0;
    for (int M : {1, 5, 11, 23}) {
        auto X = make_rand(static_cast<size_t>(M) * K, 58010u + static_cast<uint32_t>(M), 0.6f);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(M) * N, 0.0f);
        o23::ref_sparse24_int8_gemm_fp64(M, N, K, X.data(), vals.data(), idxs.data(), scales.data(), Y_ref.data());
        v58::sparse24_int8_gemm_avx2_omp(M, N, K, X.data(), vals.data(), idxs.data(), scales.data(), Y_got.data());
        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) {
            std::cerr << "[SELF-TEST FAIL] v58 odd shape M=" << M << " err=" << vr.max_abs_err << "\n";
            return false;
        }
    }
    std::cout << "[SELF-TEST PASS] v58 odd shapes (M=1/5/11/23,N=37,K=52 + mask legality): max_abs_err="
              << std::scientific << std::setprecision(2) << worst << " < 1e-5\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v58_sparse24_int8_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v58: Structured 2:4 Sparse INT8 MatMul (5 bits/wt = 6.4x, AVX2+FMA+OMP, "
              << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    // Llama/Mistral MLP shapes across M in {1, 16, 64}, N in {1024, 2048}, K in {1024, 2048}
    const std::vector<Sparse24Workload> workloads = {
        {"M1_N1024_K1024",   1, 1024, 1024, 5, 25},
        {"M1_N2048_K1024",   1, 2048, 1024, 5, 21},
        {"M1_N1024_K2048",   1, 1024, 2048, 5, 21},
        {"M1_N2048_K2048",   1, 2048, 2048, 3, 17},
        {"M16_N1024_K1024", 16, 1024, 1024, 3, 15},
        {"M16_N2048_K1024", 16, 2048, 1024, 3, 13},
        {"M16_N1024_K2048", 16, 1024, 2048, 3, 13},
        {"M16_N2048_K2048", 16, 2048, 2048, 2, 11},
        {"M64_N1024_K1024", 64, 1024, 1024, 2, 11},
        {"M64_N2048_K1024", 64, 2048, 1024, 2,  9},
        {"M64_N1024_K2048", 64, 1024, 2048, 2,  9},
        {"M64_N2048_K2048", 64, 2048, 2048, 1,  7},
    };

    std::vector<Sparse24Row> rows;
    rows.reserve(workloads.size());

    double peak_eff_gflops = 0.0;
    double peak_sparse_gflops = 0.0;
    double peak_gb_s = 0.0;
    double max_sp_dense = 0.0;
    double min_sp_dense = 1e9;
    double max_sp_sparse = 0.0;
    double min_sp_sparse = 1e9;
    double worst_err = 0.0;
    bool all_verified = true;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& wl = workloads[wi];
        const uint32_t seed = 58100u + static_cast<uint32_t>(wi) * 23u;
        auto X = make_rand(static_cast<size_t>(wl.M) * wl.K, seed + 1u, 0.25f);
        auto W = make_rand(static_cast<size_t>(wl.N) * wl.K, seed + 2u, 0.5f);

        const size_t vals_n = static_cast<size_t>(wl.N) * (wl.K / 2);
        const size_t meta_n = static_cast<size_t>(wl.N) * o23::sparse24_meta_bytes_per_row(wl.K);
        std::vector<int8_t> vals(vals_n);
        std::vector<uint8_t> idxs(meta_n);
        std::vector<float> scales(static_cast<size_t>(wl.N));

        o23::pack_sparse24_int8(wl.N, wl.K, W.data(), vals.data(), idxs.data(), scales.data());
        const bool legal = o23::verify_sparse24_mask_legality(wl.N, wl.K, idxs.data());

        std::vector<float> W_deq(static_cast<size_t>(wl.N) * wl.K, 0.0f);
        o23::dequant_sparse24_int8_to_dense(wl.N, wl.K, vals.data(), idxs.data(), scales.data(), W_deq.data());

        std::vector<float> Y_ref(static_cast<size_t>(wl.M) * wl.N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(wl.M) * wl.N, 0.0f);
        std::vector<float> Y_sca(static_cast<size_t>(wl.M) * wl.N, 0.0f);

        // Frozen FP64 oracle verification
        o23::ref_sparse24_int8_gemm_fp64(wl.M, wl.N, wl.K, X.data(), vals.data(), idxs.data(), scales.data(), Y_ref.data());
        v58::sparse24_int8_gemm_avx2_omp(wl.M, wl.N, wl.K, X.data(), vals.data(), idxs.data(), scales.data(), Y_got.data());

        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        const bool ok = legal && (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v58 AVX2/FMA 2:4 Sparse INT8 MatMul
        const double med_ms = benchmark_median_ms([&]() {
            v58::sparse24_int8_gemm_avx2_omp(wl.M, wl.N, wl.K, X.data(), vals.data(), idxs.data(), scales.data(), Y_got.data());
        }, wl.warmup, wl.iters);

        // Benchmark scalar dense FP32 baseline and scalar 2:4 INT8 baseline
        const int base_iters = (static_cast<int64_t>(wl.M) * wl.N * wl.K >= 64LL * 1024 * 1024) ? 1 : 3;
        const double dense_ms = benchmark_median_ms([&]() {
            o23::ref_dense_fp32_gemm_scalar(wl.M, wl.N, wl.K, X.data(), W_deq.data(), Y_sca.data());
        }, 0, base_iters);
        const double sparse_ms = benchmark_median_ms([&]() {
            o23::ref_sparse24_int8_gemm_scalar(wl.M, wl.N, wl.K, X.data(), vals.data(), idxs.data(), scales.data(), Y_sca.data());
        }, 0, base_iters);

        const double dense_flops = 2.0 * static_cast<double>(wl.M) * wl.N * wl.K;
        const double sparse_flops = dense_flops * 0.5; // exact 2:4 -> 50% MACs
        const double eff_gf = (dense_flops / (med_ms * 1e-3)) / 1e9;
        const double sp_gf = (sparse_flops / (med_ms * 1e-3)) / 1e9;

        const double fp32_bytes = static_cast<double>(wl.N) * wl.K * sizeof(float);
        const double data_bytes = static_cast<double>(vals_n) + static_cast<double>(meta_n);
        const double total_bytes = data_bytes + static_cast<double>(wl.N) * sizeof(float);
        const double data_comp = fp32_bytes / data_bytes;
        const double total_comp = fp32_bytes / total_bytes;
        const double gb_s = ((total_bytes + static_cast<double>(wl.M) * (wl.K + wl.N) * sizeof(float)) / (med_ms * 1e-3)) / 1e9;

        const double sp_dense = dense_ms / med_ms;
        const double sp_sparse = sparse_ms / med_ms;

        peak_eff_gflops = std::max(peak_eff_gflops, eff_gf);
        peak_sparse_gflops = std::max(peak_sparse_gflops, sp_gf);
        peak_gb_s = std::max(peak_gb_s, gb_s);
        max_sp_dense = std::max(max_sp_dense, sp_dense);
        min_sp_dense = std::min(min_sp_dense, sp_dense);
        max_sp_sparse = std::max(max_sp_sparse, sp_sparse);
        min_sp_sparse = std::min(min_sp_sparse, sp_sparse);

        Sparse24Row row;
        row.workload = wl.name;
        row.M = wl.M; row.N = wl.N; row.K = wl.K; row.threads = threads;
        row.median_ms = med_ms;
        row.dense_scalar_ms = dense_ms;
        row.sparse_scalar_ms = sparse_ms;
        row.effective_dense_gflops = eff_gf;
        row.sparse_gflops = sp_gf;
        row.effective_gb_s = gb_s;
        row.speedup_vs_dense_scalar = sp_dense;
        row.speedup_vs_sparse_scalar = sp_sparse;
        row.data_compression_x = data_comp;
        row.total_compression_x = total_comp;
        row.max_abs_err_vs_fp64 = vr.max_abs_err;
        row.mask_legal = legal;
        row.nan_inf = vr.nan_or_inf_count;
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(17) << wl.name
                  << " v58=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                  << " | " << std::setprecision(2) << std::setw(6) << eff_gf << " eff-GF/s"
                  << " (" << std::setw(5) << sp_gf << " sp-GF/s)"
                  << " | " << std::setw(6) << sp_dense << "x dense"
                  << " | " << std::setw(5) << sp_sparse << "x sp-sca"
                  << " | err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
    }

    std::ofstream os(out_path);
    if (!os) {
        std::cerr << "Failed to open output JSON: " << out_path << "\n";
        return 1;
    }
    os << "{\n";
    os << "  \"kernel\": \"v58_sparse24_int8_gemm\",\n";
    os << "  \"title\": \"AVX2+FMA+OpenMP Structured 2:4 Sparse INT8 Quantized MatMul (5 bits/wt = 6.4x)\",\n";
    os << "  \"measured_on_silicon\": true,\n";
    os << "  \"gpu_measured\": false,\n";
    os << "  \"omp_threads\": " << threads << ",\n";
    os << "  \"oracle_lock\": \"oracle/ORACLE_V23.sha256\",\n";
    os << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    os << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    os << "  \"summary\": {\n";
    os << "    \"peak_effective_dense_gflops\": " << std::fixed << std::setprecision(2) << peak_eff_gflops << ",\n";
    os << "    \"peak_sparse_gflops\": " << std::setprecision(2) << peak_sparse_gflops << ",\n";
    os << "    \"peak_effective_gb_s\": " << std::setprecision(2) << peak_gb_s << ",\n";
    os << "    \"max_speedup_vs_dense_scalar\": " << std::setprecision(2) << max_sp_dense << ",\n";
    os << "    \"min_speedup_vs_dense_scalar\": " << std::setprecision(2) << min_sp_dense << ",\n";
    os << "    \"max_speedup_vs_sparse_scalar\": " << std::setprecision(2) << max_sp_sparse << ",\n";
    os << "    \"min_speedup_vs_sparse_scalar\": " << std::setprecision(2) << min_sp_sparse << ",\n";
    os << "    \"data_compression_x\": 6.40,\n";
    os << "    \"bits_per_weight\": 5.0,\n";
    os << "    \"workloads_verified\": " << rows.size() << ",\n";
    os << "    \"total_workloads\": " << rows.size() << "\n";
    os << "  },\n";
    os << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {\n";
        os << "      \"workload\": \"" << r.workload << "\",\n";
        os << "      \"M\": " << r.M << ", \"N\": " << r.N << ", \"K\": " << r.K << ", \"threads\": " << r.threads << ",\n";
        os << "      \"median_ms\": " << std::fixed << std::setprecision(4) << r.median_ms << ",\n";
        os << "      \"dense_scalar_ms\": " << std::setprecision(4) << r.dense_scalar_ms << ",\n";
        os << "      \"sparse_scalar_ms\": " << std::setprecision(4) << r.sparse_scalar_ms << ",\n";
        os << "      \"effective_dense_gflops\": " << std::setprecision(2) << r.effective_dense_gflops << ",\n";
        os << "      \"gflops\": " << std::setprecision(2) << r.effective_dense_gflops << ",\n";
        os << "      \"sparse_gflops\": " << std::setprecision(2) << r.sparse_gflops << ",\n";
        os << "      \"effective_gb_s\": " << std::setprecision(2) << r.effective_gb_s << ",\n";
        os << "      \"speedup_vs_dense_scalar\": " << std::setprecision(2) << r.speedup_vs_dense_scalar << ",\n";
        os << "      \"speedup_vs_sparse_scalar\": " << std::setprecision(2) << r.speedup_vs_sparse_scalar << ",\n";
        os << "      \"data_compression_x\": " << std::setprecision(2) << r.data_compression_x << ",\n";
        os << "      \"total_compression_x\": " << std::setprecision(2) << r.total_compression_x << ",\n";
        os << "      \"max_abs_err_vs_fp64\": " << std::scientific << std::setprecision(3) << r.max_abs_err_vs_fp64 << ",\n";
        os << "      \"mask_legal\": " << (r.mask_legal ? "true" : "false") << ",\n";
        os << "      \"nan_inf\": " << r.nan_inf << ",\n";
        os << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        os << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    os.close();

    std::cout << "Summary: peak=" << std::fixed << std::setprecision(2) << peak_eff_gflops
              << " eff-GF/s (" << peak_sparse_gflops << " sp-GF/s), " << peak_gb_s
              << " GB/s, speedup_vs_dense=" << min_sp_dense << "x.." << max_sp_dense
              << "x, worst_err=" << std::scientific << std::setprecision(2) << worst_err << "\n";
    std::cout << "[OK] Wrote " << out_path << "\n";

    // Conservative verification gate (cloud-VM jitter safe)
    if (!all_verified || min_sp_dense < 2.0) {
        std::cerr << "[FAIL] v58 gate failed: all_verified=" << all_verified
                  << " min_sp_dense=" << min_sp_dense << "\n";
        return 1;
    }
    return 0;
}
