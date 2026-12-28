// Evaluates v5_avx2_l2_dp (both Q8_0 and Q4_0) head-to-head against real OpenBLAS FP32 ceiling,
// v3_avx2_omp, and v4_avx2_int8_dp using the UNMODIFIED, SHA-256-locked oracle/oracle_ref.hpp
// and exact FP64 oracle/oracle_q4.hpp.

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_q4.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v3_avx2_omp.hpp"
#include "../kernels/v4_avx2_int8_dp.hpp"
#include "../kernels/v5_avx2_l2_dp.hpp"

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
    std::string impl;
    int threads;
    double median_ms;
    double gflops;
    double nrmse;
    double max_abs_err;
    double speedup_vs_openblas;
    bool finite_ok;
    bool verified;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup = 2, int iters = 7) {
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
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v5_4t.json";
    int threads = omp_get_max_threads();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_f(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_i8(-127, 127);
    std::uniform_int_distribution<int> dist_i4(-8, 7);

    std::vector<MatMulShape> shapes = {
        {"train",   "decode_4096x4096",   1, 4096, 4096},
        {"train",   "decode_11008x4096",  1, 11008, 4096},
        {"train",   "prefill_32x4096",   32, 4096, 4096},
        {"heldout", "decode_3072x3072",   1, 3072, 3072},
        {"heldout", "decode_8192x3072",   1, 8192, 3072},
        {"heldout", "prefill_16x4096",   16, 4096, 4096},
        {"heldout", "prefill_64x3072",   64, 3072, 3072},
    };

    std::vector<Row> rows;
    std::cout << "=== NorthStar-Kernel v5 L2-Tiled Q8_0 & Q4_0 Benchmark (threads=" << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const int nb = K / Q8_BLOCK_SIZE;
        const double flops = 2.0 * M * N * K;
        const int iters = (M == 1) ? 11 : 7;

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<Q8Block> W_q8(static_cast<size_t>(N) * nb);
        std::vector<Q4Block> W_q4(static_cast<size_t>(N) * nb);
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        std::vector<float> W_q4_fp32(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref_q8(static_cast<size_t>(M) * N);
        std::vector<float> Y_ref_q4(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_f(rng);
        for (auto& blk : W_q8) {
            blk.scale = 0.01f * (0.5f + std::abs(dist_f(rng)));
            for (int i = 0; i < Q8_BLOCK_SIZE; ++i) blk.qs[i] = static_cast<int8_t>(dist_i8(rng));
        }
        for (auto& blk : W_q4) {
            float scale = 0.1f * (0.5f + std::abs(dist_f(rng)));
            int8_t qv[Q4_BLOCK_SIZE];
            for (int i = 0; i < Q4_BLOCK_SIZE; ++i) qv[i] = static_cast<int8_t>(dist_i4(rng));
            blk = pack_q4_block(scale, qv);
        }

        dequant_q8_to_fp32(N, K, W_q8.data(), W_fp32.data());
        dequant_q4_to_fp32(N, K, W_q4.data(), W_q4_fp32.data());
        ref_q8_matmul(M, N, K, X.data(), W_q8.data(), Y_ref_q8.data());
        ref_q4_matmul(M, N, K, X.data(), W_q4.data(), Y_ref_q4.data());

        auto compute_rms = [](const std::vector<float>& v) {
            double sq = 0.0;
            for (float x : v) sq += static_cast<double>(x) * x;
            return std::sqrt(sq / static_cast<double>(v.size()));
        };
        const double ref_rms_q8 = compute_rms(Y_ref_q8);
        const double ref_rms_q4 = compute_rms(Y_ref_q4);

        double openblas_ms = 0.0;

        auto run_one = [&](const std::string& workload, const std::string& name,
                           const std::vector<float>& Y_ref, double ref_rms,
                           double nrmse_tol, std::function<void()> fn, bool is_openblas_ref = false) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1.0, 0.05);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (nrmse <= nrmse_tol);
            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas_ref) openblas_ms = ms;
            double gf = (flops / (ms * 1e-3)) / 1e9;
            double speedup = (openblas_ms > 0.0) ? (openblas_ms / ms) : 1.0;

            rows.push_back({workload, s.split, s.label, name, threads, ms, gf, nrmse, vr.max_abs_err, speedup, vr.nan_or_inf_count == 0, ok});
            std::cout << std::left << std::setw(10) << workload
                      << std::setw(9) << s.split
                      << std::setw(18) << s.label
                      << std::setw(21) << name
                      << (ok ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms | "
                      << std::setprecision(2) << std::setw(7) << gf << " GF/s | "
                      << std::setprecision(2) << std::setw(5) << speedup << "x | "
                      << "NRMSE=" << std::scientific << std::setprecision(2) << nrmse << "\n";
        };

        // Q8_0 suite
        run_one("q8_matmul", "openblas_fp32_ceil", Y_ref_q8, ref_rms_q8, 1e-4,
                [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); }, true);
        run_one("q8_matmul", "v3_avx2_omp", Y_ref_q8, ref_rms_q8, 1e-4,
                [&]() { northstar::kernels::v3::q8_matmul(M, N, K, X.data(), W_q8.data(), Y_cand.data()); });
        run_one("q8_matmul", "v4_avx2_int8_dp", Y_ref_q8, ref_rms_q8, 1e-2,
                [&]() { northstar::kernels::v4::q8_matmul_int8_dp(M, N, K, X.data(), W_q8.data(), Y_cand.data()); });
        run_one("q8_matmul", "v5_q8_l2_dp", Y_ref_q8, ref_rms_q8, 1e-2,
                [&]() { northstar::kernels::v5::q8_matmul_l2_dp(M, N, K, X.data(), W_q8.data(), Y_cand.data()); });

        // Verify Q4_0 oracle consistency with dequant_q4_to_fp32 + OpenBLAS
        {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            openblas_fp32_matmul(M, N, K, X.data(), W_q4_fp32.data(), Y_cand.data());
            auto vr = verify_arrays(Y_cand.data(), Y_ref_q4.data(), Y_ref_q4.size(), 1e-2, 1e-3);
            double nrmse = (ref_rms_q4 > 0.0) ? (vr.rmse / ref_rms_q4) : 0.0;
            if (vr.nan_or_inf_count != 0 || nrmse > 1e-4) {
                std::cerr << "[ERROR] Q4_0 oracle dequant consistency check failed on " << s.label << " NRMSE=" << nrmse << "\n";
                return 1;
            }
        }

        // Q4_0 kernel
        run_one("q4_matmul", "v5_q4_avx2_dp", Y_ref_q4, ref_rms_q4, 1e-2,
                [&]() { northstar::kernels::v5::q4_matmul_avx2_dp(M, N, K, X.data(), W_q4.data(), Y_cand.data()); });
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"threads\": " << threads << ",\n  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"workload\":\"" << r.workload
           << "\",\"split\":\"" << r.split
           << "\",\"shape\":\"" << r.shape
           << "\",\"impl\":\"" << r.impl
           << "\",\"threads\":" << r.threads
           << ",\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms
           << ",\"gflops\":" << std::setprecision(3) << r.gflops
           << ",\"speedup_vs_openblas_fp32\":" << std::setprecision(3) << r.speedup_vs_openblas
           << ",\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse
           << ",\"max_abs_err\":" << r.max_abs_err
           << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
           << ",\"verified\":" << (r.verified ? "true" : "false")
           << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "\nSaved verified v5 leaderboard to " << out_json << "\n";

    for (const auto& r : rows) {
        if (!r.verified) {
            std::cerr << "[ERROR] Verification failed for " << r.workload << " " << r.shape << " " << r.impl << "\n";
            return 1;
        }
    }
    return 0;
}
