// FROZEN BENCHMARK & VERIFICATION HARNESS
// Links against real libopenblas (-lopenblas) and verifies every kernel against
// the locked FP64 oracle (oracle_ref.hpp) before timing.

#include "oracle_ref.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v0_scalar.hpp"
#include "../kernels/v1_avx2_basic.hpp"
#include "../kernels/v2_avx2_tiled.hpp"
#include "../kernels/v3_avx2_omp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::baselines;

struct MatMulShape {
    std::string split; // "train" or "heldout"
    std::string label;
    int M, N, K;
};

struct NormShape {
    std::string split;
    std::string label;
    int M, D;
};

struct BenchRow {
    std::string workload;
    std::string split;
    std::string shape;
    std::string impl;
    int threads;
    bool verified;
    double max_abs_err;
    double max_rel_err;
    double median_ms;
    double gflops;
    double eff_gbps;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup = 2, int iters = 7) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard.json";
    int threads = omp_get_max_threads();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_f(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_i8(-127, 127);

    std::vector<MatMulShape> mm_shapes = {
        {"train",   "decode_4096x4096",   1, 4096, 4096},
        {"train",   "decode_11008x4096",  1, 11008, 4096},
        {"train",   "prefill_32x4096",   32, 4096, 4096},
        {"heldout", "decode_3072x3072",   1, 3072, 3072},
        {"heldout", "decode_8192x3072",   1, 8192, 3072},
        {"heldout", "prefill_16x4096",   16, 4096, 4096},
        {"heldout", "prefill_64x3072",   64, 3072, 3072},
    };

    std::vector<NormShape> norm_shapes = {
        {"train",   "norm_128x4096",   128, 4096},
        {"train",   "norm_512x4096",   512, 4096},
        {"heldout", "norm_256x3072",   256, 3072},
        {"heldout", "norm_1024x2048", 1024, 2048},
    };

    std::vector<BenchRow> rows;

    std::cout << "=== NorthStar-Kernel Frozen Verification & Benchmark Harness (threads=" << threads << ") ===\n";

    // --- WORKLOAD 1: Q8_0 MatMul ---
    for (const auto& s : mm_shapes) {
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

        const double flops = 2.0 * M * N * K;
        const double q8_bytes = static_cast<double>(M) * K * 4.0 + static_cast<double>(N) * nb * sizeof(Q8Block) + static_cast<double>(M) * N * 4.0;
        const double fp32_bytes = static_cast<double>(M) * K * 4.0 + static_cast<double>(N) * K * 4.0 + static_cast<double>(M) * N * 4.0;

        auto run_impl = [&](const std::string& name, double bytes, std::function<void()> fn, int iters = 7) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1e-2, 1e-3);
            double ms = measure_median_ms(fn, 2, iters);
            double gf = (flops / (ms * 1e-3)) / 1e9;
            double gb = (bytes / (ms * 1e-3)) / 1e9;
            rows.push_back({"q8_matmul", s.split, s.label, name, threads, vr.passed, vr.max_abs_err, vr.max_rel_err, ms, gf, gb});
            std::cout << std::left << std::setw(10) << s.split
                      << std::setw(19) << s.label
                      << std::setw(22) << name
                      << (vr.passed ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(9) << ms << " ms | "
                      << std::setprecision(2) << std::setw(6) << gf << " GF/s | "
                      << std::setw(6) << gb << " GB/s | rel=" << std::scientific << std::setprecision(1) << vr.max_rel_err << "\n";
        };

        int iters = (M == 1) ? 11 : 5;
        run_impl("openblas_fp32_ceil", fp32_bytes, [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); }, iters);
        run_impl("openblas_unfused_q8", fp32_bytes, [&]() { openblas_unfused_q8_matmul(M, N, K, X.data(), W_q8.data(), W_scratch.data(), Y_cand.data()); }, iters);
        if (M <= 16) {
            // Skip v0 scalar on huge prefill only if too slow, run on decode & M=16
            run_impl("v0_scalar", q8_bytes, [&]() { northstar::kernels::v0::q8_matmul(M, N, K, X.data(), W_q8.data(), Y_cand.data()); }, 3);
        }
        run_impl("v1_avx2_basic", q8_bytes, [&]() { northstar::kernels::v1::q8_matmul(M, N, K, X.data(), W_q8.data(), Y_cand.data()); }, iters);
        run_impl("v2_avx2_tiled", q8_bytes, [&]() { northstar::kernels::v2::q8_matmul(M, N, K, X.data(), W_q8.data(), Y_cand.data()); }, iters);
        run_impl("v3_avx2_omp",   q8_bytes, [&]() { northstar::kernels::v3::q8_matmul(M, N, K, X.data(), W_q8.data(), Y_cand.data()); }, iters);
    }

    // --- WORKLOAD 2: Fused RMSNorm + SwiGLU ---
    for (const auto& s : norm_shapes) {
        const int M = s.M, D = s.D;
        const size_t total = static_cast<size_t>(M) * D;
        std::vector<float> X(total), W(D), Gate(total), Up(total), Out_ref(total), Out_cand(total);
        std::vector<float> tmp1(total), tmp2(total);
        for (auto& v : X) v = dist_f(rng);
        for (auto& v : W) v = 0.5f + std::abs(dist_f(rng));
        for (auto& v : Gate) v = dist_f(rng);
        for (auto& v : Up) v = dist_f(rng);

        ref_rmsnorm_swiglu(M, D, X.data(), W.data(), Gate.data(), Up.data(), Out_ref.data());

        // Minimum algorithmic bytes: read X, Gate, Up (3*M*D*4), W (D*4), write Out (M*D*4)
        const double fused_bytes = (4.0 * total + D) * 4.0;
        const double flops = 10.0 * total; // ~10 ops/elem (sq, mul, norm, exp, div, mul)

        auto run_impl = [&](const std::string& name, std::function<void()> fn) {
            std::fill(Out_cand.begin(), Out_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Out_cand.data(), Out_ref.data(), total, 1e-4, 1e-4);
            double ms = measure_median_ms(fn, 3, 11);
            double gf = (flops / (ms * 1e-3)) / 1e9;
            double gb = (fused_bytes / (ms * 1e-3)) / 1e9;
            rows.push_back({"rmsnorm_swiglu", s.split, s.label, name, threads, vr.passed, vr.max_abs_err, vr.max_rel_err, ms, gf, gb});
            std::cout << std::left << std::setw(10) << s.split
                      << std::setw(19) << s.label
                      << std::setw(22) << name
                      << (vr.passed ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(9) << ms << " ms | "
                      << std::setprecision(2) << std::setw(6) << gf << " GF/s | "
                      << std::setw(6) << gb << " GB/s | rel=" << std::scientific << std::setprecision(1) << vr.max_rel_err << "\n";
        };

        run_impl("unfused_3pass_fp32", [&]() { unfused_rmsnorm_swiglu(M, D, X.data(), W.data(), Gate.data(), Up.data(), tmp1.data(), tmp2.data(), Out_cand.data()); });
        run_impl("v0_scalar",          [&]() { northstar::kernels::v0::rmsnorm_swiglu(M, D, X.data(), W.data(), Gate.data(), Up.data(), Out_cand.data()); });
        run_impl("v1_avx2_basic",      [&]() { northstar::kernels::v1::rmsnorm_swiglu(M, D, X.data(), W.data(), Gate.data(), Up.data(), Out_cand.data()); });
        run_impl("v2_avx2_tiled",      [&]() { northstar::kernels::v2::rmsnorm_swiglu(M, D, X.data(), W.data(), Gate.data(), Up.data(), Out_cand.data()); });
        run_impl("v3_avx2_omp",        [&]() { northstar::kernels::v3::rmsnorm_swiglu(M, D, X.data(), W.data(), Gate.data(), Up.data(), Out_cand.data()); });
    }

    // Write JSON leaderboard
    std::ofstream jf(out_json);
    jf << "{\n  \"threads\": " << threads << ",\n  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {"
           << "\"workload\":\"" << r.workload << "\","
           << "\"split\":\"" << r.split << "\","
           << "\"shape\":\"" << r.shape << "\","
           << "\"impl\":\"" << r.impl << "\","
           << "\"threads\":" << r.threads << ","
           << "\"verified\":" << (r.verified ? "true" : "false") << ","
           << "\"max_abs_err\":" << std::scientific << r.max_abs_err << ","
           << "\"max_rel_err\":" << r.max_rel_err << ","
           << "\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms << ","
           << "\"gflops\":" << std::setprecision(3) << r.gflops << ","
           << "\"eff_gbps\":" << std::setprecision(3) << r.eff_gbps
           << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "\nSaved verified leaderboard to " << out_json << "\n";

    // Exit non-zero if ANY implementation failed verification!
    for (const auto& r : rows) {
        if (!r.verified) {
            std::cerr << "[ERROR] Verification failed for " << r.workload << " " << r.shape << " " << r.impl << "\n";
            return 1;
        }
    }
    return 0;
}
