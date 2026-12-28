// Evaluates v4_avx2_int8_dp head-to-head against real OpenBLAS and v3_avx2_omp
// using the UNMODIFIED, SHA-256-locked oracle/oracle_ref.hpp.

#include "../oracle/oracle_ref.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v3_avx2_omp.hpp"
#include "../kernels/v4_avx2_int8_dp.hpp"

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
    std::string split, shape, impl;
    int threads;
    double median_ms, gflops, rmse, max_abs_err, max_rel_err;
    bool finite_ok;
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
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v4.json";
    int threads = omp_get_max_threads();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_f(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_i8(-127, 127);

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
    std::cout << "=== v4 AVX2 int8xint8 Dot-Product Benchmark (threads=" << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const int nb = K / Q8_BLOCK_SIZE;
        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<Q8Block> W_q8(static_cast<size_t>(N) * nb);
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        std::vector<float> W_scratch(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_f(rng);
        for (auto& blk : W_q8) {
            blk.scale = 0.01f * (0.5f + std::abs(dist_f(rng)));
            for (int i = 0; i < Q8_BLOCK_SIZE; ++i) blk.qs[i] = static_cast<int8_t>(dist_i8(rng));
        }
        dequant_q8_to_fp32(N, K, W_q8.data(), W_fp32.data());
        ref_q8_matmul(M, N, K, X.data(), W_q8.data(), Y_ref.data());

        // Compute RMS of Y_ref for honest normalized RMSE (NRMSE)
        double ref_sq = 0.0;
        for (float v : Y_ref) ref_sq += static_cast<double>(v) * v;
        double ref_rms = std::sqrt(ref_sq / static_cast<double>(Y_ref.size()));
        const double flops = 2.0 * M * N * K;

        auto run_one = [&](const std::string& name, std::function<void()> fn) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1.0, 0.05);
            double ms = measure_median_ms(fn, 2, (M == 1) ? 11 : 7);
            double gf = (flops / (ms * 1e-3)) / 1e9;
            double nrmse = (ref_rms > 0) ? (vr.rmse / ref_rms) : 0.0;
            rows.push_back({s.split, s.label, name, threads, ms, gf, nrmse, vr.max_abs_err, vr.max_rel_err, vr.nan_or_inf_count == 0});
            std::cout << std::left << std::setw(9) << s.split
                      << std::setw(18) << s.label
                      << std::setw(21) << name
                      << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms | "
                      << std::setprecision(2) << std::setw(7) << gf << " GF/s | "
                      << "NRMSE=" << std::scientific << std::setprecision(2) << nrmse
                      << " | max_abs=" << vr.max_abs_err << "\n";
        };

        run_one("openblas_fp32_ceil",  [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); });
        run_one("openblas_unfused_q8", [&]() { openblas_unfused_q8_matmul(M, N, K, X.data(), W_q8.data(), W_scratch.data(), Y_cand.data()); });
        run_one("v3_avx2_omp",         [&]() { northstar::kernels::v3::q8_matmul(M, N, K, X.data(), W_q8.data(), Y_cand.data()); });
        run_one("v4_avx2_int8_dp",     [&]() { northstar::kernels::v4::q8_matmul_int8_dp(M, N, K, X.data(), W_q8.data(), Y_cand.data()); });
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"threads\": " << threads << ",\n  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"split\":\"" << r.split << "\",\"shape\":\"" << r.shape
           << "\",\"impl\":\"" << r.impl << "\",\"threads\":" << r.threads
           << ",\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms
           << ",\"gflops\":" << std::setprecision(3) << r.gflops
           << ",\"nrmse\":" << std::scientific << r.rmse
           << ",\"max_abs_err\":" << r.max_abs_err
           << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
           << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
