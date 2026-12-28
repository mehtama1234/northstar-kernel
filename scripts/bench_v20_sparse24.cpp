// Benchmark for v20_sparse_2to4_q8 (2:4 Structured Sparsity + Q8_0 AVX2+OpenMP Linear Kernel)
// Compares head-to-head against real OpenBLAS FP32 ceiling (on dequantized sparse-2:4 FP32 weights)
// and verifies EVERY output against exact FP64 dense-equivalent oracle `ref_sparse24_matmul_fp64`
// (NRMSE < 5e-3, zero NaN/Inf).

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_sparse24.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v20_sparse_2to4_q8.hpp"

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

// Verify odd-block and remainder-M/N tail paths against FP64 oracle before running main benchmark.
static bool verify_edge_cases(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::normal_distribution<float> dist_w(0.0f, 0.05f);
    struct Case { int M, N, K; };
    Case cases[] = {{1, 131, 96}, {1, 133, 160}, {5, 131, 96}, {7, 135, 160}};
    for (const auto& c : cases) {
        const int nb = c.K / SPARSE24_BLOCK_SIZE;
        std::vector<float> X(static_cast<size_t>(c.M) * c.K);
        std::vector<float> W_init(static_cast<size_t>(c.N) * c.K);
        std::vector<Sparse24Q8Block> W_s24(static_cast<size_t>(c.N) * nb);
        std::vector<float> Y_ref(static_cast<size_t>(c.M) * c.N);
        std::vector<float> Y_cand(static_cast<size_t>(c.M) * c.N, 0.0f);
        for (auto& v : X) v = dist_x(rng);
        for (auto& v : W_init) v = dist_w(rng);
        pack_sparse24_q8(c.N, c.K, W_init.data(), W_s24.data());
        ref_sparse24_matmul_fp64(c.M, c.N, c.K, X.data(), W_s24.data(), Y_ref.data());
        northstar::kernels::v20::sparse24_q8_matmul_avx2_omp(
            c.M, c.N, c.K, X.data(), W_s24.data(), Y_cand.data()
        );
        auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1.0, 0.05);
        double sq = 0.0;
        for (float v : Y_ref) sq += static_cast<double>(v) * v;
        double ref_rms = std::sqrt(sq / static_cast<double>(Y_ref.size()));
        double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
        if (vr.nan_or_inf_count != 0 || nrmse >= 5e-3) {
            std::cerr << "[EDGE FAIL] M=" << c.M << " N=" << c.N << " K=" << c.K
                      << " NRMSE=" << nrmse << " nan_inf=" << vr.nan_or_inf_count << "\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v20_sparse24_4t.json";
    int threads = omp_get_max_threads();

    std::mt19937 rng(42);
    if (!verify_edge_cases(rng)) {
        return 1;
    }

    rng.seed(42);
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

    const double compression_ratio = (static_cast<double>(SPARSE24_BLOCK_SIZE) * sizeof(float)) /
                                     static_cast<double>(sizeof(Sparse24Q8Block));

    std::vector<Row> rows;
    std::cout << "=== NorthStar-Kernel v20 2:4 Structured Sparsity + Q8_0 (32-wt / 28B = "
              << std::fixed << std::setprecision(2) << compression_ratio
              << "x compression, 50% MACs) Benchmark (threads=" << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const int nb = K / SPARSE24_BLOCK_SIZE;
        const double flops = 2.0 * M * N * K; // Dense-equivalent effective FLOPs
        const int iters = (M == 1) ? 11 : 7;

        const double fp32_mb = (static_cast<double>(N) * K * sizeof(float)) / (1024.0 * 1024.0);
        const double s24_mb  = (static_cast<double>(N) * nb * sizeof(Sparse24Q8Block)) / (1024.0 * 1024.0);

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W_init(static_cast<size_t>(N) * K);
        std::vector<Sparse24Q8Block> W_s24(static_cast<size_t>(N) * nb);
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_x(rng);
        for (auto& v : W_init) v = dist_w(rng);

        // Pack into Sparse24Q8Block (2:4 top-2 pruning + Q8_0) and dequantize for OpenBLAS FP32 ceiling
        pack_sparse24_q8(N, K, W_init.data(), W_s24.data());
        dequant_sparse24_to_fp32(N, K, W_s24.data(), W_fp32.data());
        ref_sparse24_matmul_fp64(M, N, K, X.data(), W_s24.data(), Y_ref.data());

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
                "sparse24_q8_matmul", s.split, s.label, M, N, K, impl_name, threads,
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

        // 1) OpenBLAS FP32 ceiling on dequantized 2:4 sparse weights (also verifies oracle consistency)
        run_one("openblas_fp32_ceil", 1e-4, fp32_mb, 1.0,
                [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); }, true);

        // Let OpenBLAS's internal pthread spin-wait fully park before launching OpenMP threads on 4 cores
        std::this_thread::sleep_for(std::chrono::milliseconds(250));

        // 2) v20 2:4 Structured Sparsity + Q8_0 AVX2+OpenMP kernel (strict NRMSE < 5e-3)
        run_one("v20_sparse_2to4_q8", 5e-3, s24_mb, compression_ratio,
                [&]() { northstar::kernels::v20::sparse24_q8_matmul_avx2_omp(M, N, K, X.data(), W_s24.data(), Y_cand.data()); });
    }

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"kernel\": \"v20_sparse_2to4_q8\",\n"
       << "  \"block_format\": \"Sparse24Q8Block (4B float scale + 16B int8 nz + 8B 2:4 idx = 28B / 32 weights)\",\n"
       << "  \"block_size\": " << SPARSE24_BLOCK_SIZE << ",\n"
       << "  \"block_bytes\": " << sizeof(Sparse24Q8Block) << ",\n"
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
    std::cout << "\nSaved verified v20 2:4 sparse Q8 leaderboard to " << out_json << "\n";

    for (const auto& r : rows) {
        if (!r.verified) {
            std::cerr << "[ERROR] Verification failed for " << r.shape << " " << r.impl
                      << " (NRMSE=" << r.nrmse << ", finite_ok=" << r.finite_ok << ")\n";
            return 1;
        }
    }
    return 0;
}
