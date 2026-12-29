// Benchmark for v45_q2_g64_lut (Ultra-Low-Bit 2-Bit Asymmetric Group-64 Quantized Linear)
// Compares head-to-head on 4 cores against:
//   1) Real OpenBLAS FP32 ceiling (pre-dequantized FP32 weights, zero dequant cost)
//   2) Unfused Q2_G64 -> FP32 -> OpenBLAS (on-the-fly dequantization + OpenBLAS SGEMV/SGEMM)
//   3) v45_q2_g64_lut (AVX2 2-bit planar extraction + 4-entry LUT + FMA + K-tiled micro-kernel + OpenMP 4T)
// Verifies EVERY output against exact FP64 reference `ref_q2_g64_matmul_fp64` (max_abs_err < 1e-4, zero NaN/Inf).

#include "../oracle/oracle_ref.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v45_q2_g64_lut.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::baselines;
namespace v45 = northstar::kernels::v45;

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
    double speedup_vs_openblas_fp32;
    double speedup_vs_unfused;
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

// Exhaustive self-test: verify 20B/64w packing, AVX2 4-entry LUT unpack,
// and odd-shape (M=5, N=19, K=71) exact FP64 reference equivalence.
bool self_test_q2_g64() {
    std::mt19937 rng(45045);
    std::normal_distribution<float> dist(0.08f, 0.22f); // asymmetric distribution

    const int N = 19, K = 71, M = 5;
    std::vector<float> W(static_cast<size_t>(N) * K);
    std::vector<float> X(static_cast<size_t>(M) * K);
    for (auto& v : W) v = dist(rng);
    for (auto& v : X) v = dist(rng);

    auto mat = v45::pack_q2_g64(N, K, W.data());
    std::vector<float> W_deq(static_cast<size_t>(N) * K, 0.0f);
    v45::dequant_q2_g64_to_fp32(mat, W_deq.data());

    // Verify AVX2 group-64 LUT unpack matches scalar dequantization bit-for-bit
    alignas(32) float buf64[64];
    const __m256i mask3 = _mm256_set1_epi32(0x03);
    for (int n = 0; n < N; ++n) {
        const auto& blk = mat.blocks[static_cast<size_t>(n) * mat.ng];
        v45::unpack_group64_to_fp32_avx2(blk, buf64, mask3);
        for (int k = 0; k < 64; ++k) {
            float diff = std::abs(buf64[k] - W_deq[static_cast<size_t>(n) * K + k]);
            if (diff > 1e-7f) {
                std::cerr << "[SELF-TEST FAIL] AVX2 LUT unpack mismatch at n=" << n
                          << " k=" << k << " diff=" << diff << "\n";
                return false;
            }
        }
    }

    // Verify odd-shape prefill (M=5) and decode (M=1) against FP64 reference
    std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> Y_got(static_cast<size_t>(M) * N, 0.0f);
    v45::ref_q2_g64_matmul_fp64(M, mat, X.data(), Y_ref.data());
    v45::q2_g64_matmul_avx2_omp(M, mat, X.data(), Y_got.data());
    auto vr_pre = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
    if (vr_pre.nan_or_inf_count != 0 || vr_pre.max_abs_err >= 1e-4) {
        std::cerr << "[SELF-TEST FAIL] Odd-shape prefill err=" << vr_pre.max_abs_err << "\n";
        return false;
    }

    std::vector<float> Y_ref1(static_cast<size_t>(N), 0.0f);
    std::vector<float> Y_got1(static_cast<size_t>(N), 0.0f);
    v45::ref_q2_g64_matmul_fp64(1, mat, X.data(), Y_ref1.data());
    v45::q2_g64_matmul_avx2_omp(1, mat, X.data(), Y_got1.data());
    auto vr_dec = verify_arrays(Y_got1.data(), Y_ref1.data(), Y_ref1.size(), 1e-4, 1e-4);
    if (vr_dec.nan_or_inf_count != 0 || vr_dec.max_abs_err >= 1e-4) {
        std::cerr << "[SELF-TEST FAIL] Odd-shape decode err=" << vr_dec.max_abs_err << "\n";
        return false;
    }

    std::cout << "[SELF-TEST PASS] Q2_G64 (20B/64w = 12.80x) AVX2 4-entry LUT & odd-shape (M=5,N=19,K=71) verified.\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v45_q2_g64_4t.json";
    int threads = omp_get_max_threads();

    if (!self_test_q2_g64()) {
        return 1;
    }

    std::mt19937 rng(45);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::normal_distribution<float> dist_w(0.0f, 0.04f);

    // All 7 Llama-3-3B decode & prefill shapes (M=1..64, K=3072..8192, N=3072..8192)
    std::vector<MatMulShape> shapes = {
        {"train",   "decode_3072x3072",    1, 3072, 3072},
        {"train",   "decode_8192x3072",    1, 8192, 3072},
        {"train",   "decode_3072x8192",    1, 3072, 8192},
        {"heldout", "prefill_16x3072",    16, 3072, 3072},
        {"heldout", "prefill_32x8192",    32, 8192, 3072},
        {"heldout", "prefill_64x3072",    64, 3072, 3072},
        {"heldout", "prefill_32x3072x8K", 32, 3072, 8192},
    };

    const double nominal_compression = (static_cast<double>(v45::Q2_GROUP_SIZE) * sizeof(float))
                                     / static_cast<double>(sizeof(v45::Q2G64Block));

    std::vector<Row> rows;
    bool all_ok = true;
    int shapes_beating_openblas = 0;

    std::cout << "=== NorthStar-Kernel v45 Ultra-Low-Bit 2-Bit Asymmetric Group-64 (Q2_G64, "
              << std::fixed << std::setprecision(2) << nominal_compression
              << "x compression, threads=" << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const double flops = 2.0 * M * N * K;
        const int iters = (M == 1) ? 11 : 7;

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W_init(static_cast<size_t>(N) * K);
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        std::vector<float> W_scratch(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_x(rng);
        for (auto& v : W_init) v = dist_w(rng);

        auto W_q2 = v45::pack_q2_g64(N, K, W_init.data());
        v45::dequant_q2_g64_to_fp32(W_q2, W_fp32.data());
        v45::ref_q2_g64_matmul_fp64(M, W_q2, X.data(), Y_ref.data());

        const double fp32_bytes = static_cast<double>(N) * K * sizeof(float);
        const double q2_bytes   = static_cast<double>(W_q2.total_bytes());
        const double fp32_mb = fp32_bytes / (1024.0 * 1024.0);
        const double q2_mb   = q2_bytes / (1024.0 * 1024.0);
        const double comp_ratio = fp32_bytes / q2_bytes;

        double sq = 0.0;
        for (float v : Y_ref) sq += static_cast<double>(v) * v;
        const double ref_rms = std::sqrt(sq / static_cast<double>(Y_ref.size()));

        double openblas_fp32_ms = 0.0;
        double unfused_ms = 0.0;

        auto run_one = [&](const std::string& impl_name,
                           double w_mb, double c_ratio,
                           std::function<void()> fn,
                           bool is_openblas_fp32 = false,
                           bool is_unfused = false,
                           bool is_v45 = false) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-4);
            if (!ok) all_ok = false;

            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas_fp32) openblas_fp32_ms = ms;
            if (is_unfused) unfused_ms = ms;

            double gf = (flops / (ms * 1e-3)) / 1e9;
            double sp_fp32 = (openblas_fp32_ms > 0.0) ? (openblas_fp32_ms / ms) : 1.0;
            double sp_unfused = (unfused_ms > 0.0) ? (unfused_ms / ms) : 1.0;
            if (is_v45 && sp_fp32 > 1.0) shapes_beating_openblas++;

            rows.push_back({
                "q2_g64_lut_matmul", s.split, s.label, M, N, K, impl_name, threads,
                ms, gf, sp_fp32, sp_unfused, w_mb, c_ratio, nrmse, vr.max_abs_err,
                vr.nan_or_inf_count == 0, ok
            });

            std::cout << std::left << std::setw(9) << s.split
                      << std::setw(18) << s.label
                      << std::setw(24) << impl_name
                      << (ok ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms | "
                      << std::setprecision(2) << std::setw(7) << gf << " GF/s | "
                      << std::setprecision(2) << std::setw(5) << sp_fp32 << "x FP32 | "
                      << std::setprecision(2) << std::setw(5) << sp_unfused << "x Unf | "
                      << "max_err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
        };

        // 1) OpenBLAS FP32 ceiling
        run_one("openblas_fp32_ceil", fp32_mb, 1.0,
                [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); },
                true, false, false);

        // 2) Unfused Q2_G64 -> FP32 -> OpenBLAS
        run_one("openblas_unfused_q2", q2_mb, comp_ratio,
                [&]() {
                    v45::dequant_q2_g64_to_fp32(W_q2, W_scratch.data());
                    openblas_fp32_matmul(M, N, K, X.data(), W_scratch.data(), Y_cand.data());
                },
                false, true, false);

        // Allow OpenBLAS pthread spin-wait to park before OpenMP 4T
        std::this_thread::sleep_for(std::chrono::milliseconds(250));

        // 3) v45 Ultra-Low-Bit 2-Bit Group-64 AVX2 4-entry LUT + FMA + OpenMP 4T
        run_one("v45_q2_g64_lut", q2_mb, comp_ratio,
                [&]() { v45::q2_g64_matmul_avx2_omp(M, W_q2, X.data(), Y_cand.data()); },
                false, false, true);
    }

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"kernel\": \"v45_q2_g64_lut\",\n";
    ofs << "  \"block_format\": \"Group-64 Asymmetric 2-Bit (16B planar 2-bit qs + 2B FP16 scale + 2B FP16 zero_point = 20B / 64 weights)\",\n";
    ofs << "  \"group_size\": 64,\n";
    ofs << "  \"compression_ratio_vs_fp32\": " << std::fixed << std::setprecision(4) << nominal_compression << ",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"shapes_beating_openblas_fp32\": " << shapes_beating_openblas << ",\n";
    ofs << "  \"total_shapes\": " << shapes.size() << ",\n";
    ofs << "  \"all_verified\": " << (all_ok ? "true" : "false") << ",\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {"
            << "\"workload\":\"" << r.workload << "\","
            << "\"split\":\"" << r.split << "\","
            << "\"shape\":\"" << r.shape << "\","
            << "\"M\":" << r.M << ",\"N\":" << r.N << ",\"K\":" << r.K << ","
            << "\"impl\":\"" << r.impl << "\","
            << "\"threads\":" << r.threads << ","
            << "\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms << ","
            << "\"gflops\":" << std::setprecision(3) << r.gflops << ","
            << "\"speedup_vs_openblas_fp32\":" << std::setprecision(3) << r.speedup_vs_openblas_fp32 << ","
            << "\"speedup_vs_unfused\":" << std::setprecision(3) << r.speedup_vs_unfused << ","
            << "\"weight_bytes_mb\":" << std::setprecision(3) << r.weight_bytes_mb << ","
            << "\"compression_ratio_vs_fp32\":" << std::setprecision(4) << r.compression_ratio_vs_fp32 << ","
            << "\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse << ","
            << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err << ","
            << "\"finite_ok\":" << (r.finite_ok ? "true" : "false") << ","
            << "\"verified\":" << (r.verified ? "true" : "false")
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "Wrote " << out_json << " (" << rows.size() << " rows, "
              << shapes_beating_openblas << "/" << shapes.size()
              << " shapes beat OpenBLAS FP32, all_verified=" << (all_ok ? "true" : "false") << ")\n";
    return (all_ok && shapes_beating_openblas >= 5) ? 0 : 1;
}
