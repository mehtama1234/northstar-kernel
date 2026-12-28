// Benchmark for v15_bitnet_ternary (BitNet b1.58 Ternary 2-Bit Packed AVX2+OpenMP Linear Kernel)
// Compares head-to-head against real OpenBLAS FP32 ceiling (on dequantized ternary FP32 weights)
// and verifies EVERY output against exact FP64 oracle `ref_ternary_matmul_fp64` (NRMSE < 5e-3, zero NaN/Inf).

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_ternary.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v15_bitnet_ternary.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::baselines;

struct MatMulShape {
    std::string split;
    std::string label;
    int M, N, K;
};

struct Row {
    std::string workload;
    std::string split;
    std::string shape;
    int M, N, K;
    std::string impl;
    int threads;
    double median_ms;
    double gflops;
    double speedup_vs_openblas;
    double weight_bytes_mb;
    double compression_ratio_vs_fp32;
    double nrmse;
    double max_abs_err;
    bool finite_ok;
    bool verified;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup = 2, int iters = 9) {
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
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v15_ternary_4t.json";
    int threads = omp_get_max_threads();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::normal_distribution<float> dist_w(0.0f, 0.05f);

    std::vector<MatMulShape> shapes = {
        {"train",   "decode_4096x4096",   1,  4096, 4096},
        {"train",   "decode_11008x4096",  1, 11008, 4096},
        {"train",   "prefill_32x4096",   32,  4096, 4096},
        {"heldout", "decode_3072x3072",   1,  3072, 3072},
        {"heldout", "decode_8192x3072",   1,  8192, 3072},
        {"heldout", "prefill_16x4096",   16,  4096, 4096},
        {"heldout", "prefill_64x3072",   64,  3072, 3072},
    };

    const double compression_ratio = (static_cast<double>(TERNARY_BLOCK_SIZE) * sizeof(float)) /
                                     static_cast<double>(sizeof(TernaryBlock128));

    std::vector<Row> rows;
    std::cout << "=== NorthStar-Kernel v15 BitNet b1.58 Ternary (128-wt / 36B = "
              << std::fixed << std::setprecision(2) << compression_ratio
              << "x compression) Benchmark (threads=" << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const int nb = K / TERNARY_BLOCK_SIZE;
        const double flops = 2.0 * M * N * K;
        const int iters = (M == 1) ? 11 : 7;

        const double fp32_mb = (static_cast<double>(N) * K * sizeof(float)) / (1024.0 * 1024.0);
        const double tern_mb = (static_cast<double>(N) * nb * sizeof(TernaryBlock128)) / (1024.0 * 1024.0);

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W_init(static_cast<size_t>(N) * K);
        std::vector<TernaryBlock128> W_t128(static_cast<size_t>(N) * nb);
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_x(rng);
        for (auto& v : W_init) v = dist_w(rng);

        // Pack into TernaryBlock128 (BitNet b1.58 absmean) and dequantize for OpenBLAS FP32 ceiling
        pack_ternary128(N, K, W_init.data(), W_t128.data());
        dequant_ternary128_to_fp32(N, K, W_t128.data(), W_fp32.data());
        ref_ternary_matmul_fp64(M, N, K, X.data(), W_t128.data(), Y_ref.data());

        double sq = 0.0;
        for (float v : Y_ref) sq += static_cast<double>(v) * v;
        const double ref_rms = std::sqrt(sq / static_cast<double>(Y_ref.size()));

        double openblas_ms = 0.0;

        auto run_one = [&](const std::string& impl_name, double nrmse_tol,
                           double w_mb, double comp_ratio,
                           std::function<void()> fn, bool is_openblas_ref = false) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1.0, 0.05);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (nrmse < nrmse_tol);
            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas_ref) openblas_ms = ms;
            double gf = (flops / (ms * 1e-3)) / 1e9;
            double speedup = (openblas_ms > 0.0) ? (openblas_ms / ms) : 1.0;

            rows.push_back({
                "ternary_matmul", s.split, s.label, M, N, K, impl_name, threads,
                ms, gf, speedup, w_mb, comp_ratio, nrmse, vr.max_abs_err,
                vr.nan_or_inf_count == 0, ok
            });

            std::cout << std::left << std::setw(9) << s.split
                      << std::setw(18) << s.label
                      << std::setw(21) << impl_name
                      << (ok ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms | "
                      << std::setprecision(2) << std::setw(7) << gf << " GF/s | "
                      << std::setprecision(2) << std::setw(5) << speedup << "x | "
                      << std::setprecision(2) << std::setw(6) << w_mb << " MB | "
                      << "NRMSE=" << std::scientific << std::setprecision(2) << nrmse << "\n";
        };

        // 1) OpenBLAS FP32 ceiling on dequantized ternary weights (also verifies oracle consistency)
        run_one("openblas_fp32_ceil", 1e-4, fp32_mb, 1.0,
                [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); }, true);

        // Let OpenBLAS's internal pthread spin-wait fully park before launching OpenMP threads on 4 cores
        std::this_thread::sleep_for(std::chrono::milliseconds(250));

        // 2) v15 BitNet b1.58 Ternary 2-bit packed AVX2+OpenMP kernel (strict NRMSE < 5e-3)
        run_one("v15_bitnet_ternary", 5e-3, tern_mb, compression_ratio,
                [&]() { northstar::kernels::v15::ternary_matmul_avx2_omp(M, N, K, X.data(), W_t128.data(), Y_cand.data()); });
    }

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"kernel\": \"v15_bitnet_ternary\",\n"
       << "  \"block_format\": \"TernaryBlock128 (4B float scale + 32B 2-bit packed = 36B / 128 weights)\",\n"
       << "  \"block_size\": " << TERNARY_BLOCK_SIZE << ",\n"
       << "  \"block_bytes\": " << sizeof(TernaryBlock128) << ",\n"
       << "  \"compression_ratio_vs_fp32\": " << std::fixed << std::setprecision(4) << compression_ratio << ",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"workload\":\"" << r.workload
           << "\",\"split\":\"" << r.split
           << "\",\"shape\":\"" << r.shape
           << "\",\"M\":" << r.M << ",\"N\":" << r.N << ",\"K\":" << r.K
           << ",\"impl\":\"" << r.impl
           << "\",\"threads\":" << r.threads
           << ",\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms
           << ",\"gflops\":" << std::setprecision(3) << r.gflops
           << ",\"speedup_vs_openblas_fp32\":" << std::setprecision(3) << r.speedup_vs_openblas
           << ",\"weight_bytes_mb\":" << std::setprecision(3) << r.weight_bytes_mb
           << ",\"compression_ratio_vs_fp32\":" << std::setprecision(4) << r.compression_ratio_vs_fp32
           << ",\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse
           << ",\"max_abs_err\":" << r.max_abs_err
           << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
           << ",\"verified\":" << (r.verified ? "true" : "false")
           << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "\nSaved verified v15 BitNet ternary leaderboard to " << out_json << "\n";

    for (const auto& r : rows) {
        if (!r.verified) {
            std::cerr << "[ERROR] Verification failed for " << r.shape << " " << r.impl
                      << " (NRMSE=" << r.nrmse << ", finite_ok=" << r.finite_ok << ")\n";
            return 1;
        }
    }
    return 0;
}
