// Benchmark for v32_mxfp8_avx2 (OCP Microscaling MXFP8 E4M3 + E8M0 AVX2+FMA+OpenMP Linear Kernel)
// Compares head-to-head against:
//   1) Real OpenBLAS FP32 ceiling (pre-dequantized FP32 weights, zero dequant cost)
//   2) Unfused MXFP8 -> FP32 -> OpenBLAS (on-the-fly dequantization + OpenBLAS SGEMV/SGEMM)
//   3) v32_mxfp8_avx2 (fused branchless AVX2+FMA+OpenMP MXFP8 kernel)
// Verifies EVERY output against exact FP64 oracle `ref_mxfp8_matmul_fp64` (NRMSE < 1e-5, zero NaN/Inf).

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_mxfp8.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v32_mxfp8_avx2.hpp"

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

// Exhaustive self-test: verify AVX2 E4M3 decode is 100% bit-exact for all 254 finite codes
// and encode_e4m3 never emits 0x7F/0xFF NaN.
bool self_test_mxfp8_codec() {
    uint8_t all_bytes[256];
    for (int i = 0; i < 256; ++i) all_bytes[i] = static_cast<uint8_t>(i);

    const __m256i mask_7f  = _mm256_set1_epi32(0x7F);
    const __m256i seven    = _mm256_set1_epi32(7);
    const __m256i exp_bias = _mm256_set1_epi32(0x3C000000);
    const __m256  neg_zero = _mm256_set1_ps(-0.0f);
    const __m256  sub_lut  = _mm256_setr_ps(
        0.0f, 1.0f / 512.0f, 2.0f / 512.0f, 3.0f / 512.0f,
        4.0f / 512.0f, 5.0f / 512.0f, 6.0f / 512.0f, 7.0f / 512.0f
    );

    for (int i = 0; i < 256; i += 8) {
        __m256 v = northstar::kernels::v32::decode_e4m3_8_avx2(
            all_bytes + i, mask_7f, seven, exp_bias, neg_zero, sub_lut);
        float out[8];
        _mm256_storeu_ps(out, v);
        for (int j = 0; j < 8; ++j) {
            int b = i + j;
            if (b == 0x7F || b == 0xFF) continue;
            float ref = decode_e4m3(static_cast<uint8_t>(b));
            uint32_t rb = 0, ob = 0;
            std::memcpy(&rb, &ref, 4);
            std::memcpy(&ob, &out[j], 4);
            if (rb != ob) {
                std::cerr << "[SELF-TEST FAIL] E4M3 decode mismatch at 0x" << std::hex << b
                          << std::dec << ": got " << out[j] << " vs ref " << ref << "\n";
                return false;
            }
            // Round-trip encode(decode(b)) == b for all finite codes
            uint8_t rt = encode_e4m3(ref);
            if (rt != static_cast<uint8_t>(b)) {
                std::cerr << "[SELF-TEST FAIL] E4M3 round-trip mismatch at 0x" << std::hex << b
                          << " -> 0x" << static_cast<int>(rt) << std::dec << "\n";
                return false;
            }
        }
    }

    // Verify encode_e4m3 avoids 0x7F/0xFF NaN on extreme / non-finite inputs
    const float extremes[] = {
        448.0f, -448.0f, 449.0f, -449.0f, 1e9f, -1e9f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };
    for (float x : extremes) {
        uint8_t code = encode_e4m3(x);
        if (code == 0x7Fu || code == 0xFFu) {
            std::cerr << "[SELF-TEST FAIL] encode_e4m3 emitted NaN code for " << x << "\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v32_mxfp8_4t.json";
    int threads = omp_get_max_threads();

    if (!self_test_mxfp8_codec()) {
        return 1;
    }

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

    const double compression_ratio = (static_cast<double>(MXFP8_BLOCK_SIZE) * sizeof(float)) /
                                     static_cast<double>(sizeof(MXFP8Block));

    std::vector<Row> rows;
    std::cout << "=== NorthStar-Kernel v32 OCP MXFP8 (32-wt / 33B = "
              << std::fixed << std::setprecision(2) << compression_ratio
              << "x compression) Benchmark (threads=" << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const int nb = K / MXFP8_BLOCK_SIZE;
        const double flops = 2.0 * M * N * K;
        const int iters = (M == 1) ? 11 : 7;

        const double fp32_mb  = (static_cast<double>(N) * K * sizeof(float)) / (1024.0 * 1024.0);
        const double mxfp8_mb = (static_cast<double>(N) * nb * sizeof(MXFP8Block)) / (1024.0 * 1024.0);

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W_init(static_cast<size_t>(N) * K);
        std::vector<MXFP8Block> W_mxfp8(static_cast<size_t>(N) * nb);
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        std::vector<float> W_scratch(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_x(rng);
        for (auto& v : W_init) v = dist_w(rng);

        // Pack into MXFP8Block (E8M0 + 32x E4M3), dequantize for OpenBLAS FP32 ceiling, and compute FP64 reference
        pack_mxfp8(N, K, W_init.data(), W_mxfp8.data());
        dequant_mxfp8_to_fp32(N, K, W_mxfp8.data(), W_fp32.data());
        ref_mxfp8_matmul_fp64(M, N, K, X.data(), W_mxfp8.data(), Y_ref.data());

        double sq = 0.0;
        for (float v : Y_ref) sq += static_cast<double>(v) * v;
        const double ref_rms = std::sqrt(sq / static_cast<double>(Y_ref.size()));

        double openblas_fp32_ms = 0.0;
        double unfused_ms = 0.0;

        auto run_one = [&](const std::string& impl_name, double nrmse_tol,
                           double w_mb, double comp_ratio,
                           std::function<void()> fn,
                           bool is_openblas_fp32 = false,
                           bool is_unfused = false) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1e-3, 1e-4);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (nrmse < nrmse_tol);
            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas_fp32) openblas_fp32_ms = ms;
            if (is_unfused) unfused_ms = ms;

            double gf = (flops / (ms * 1e-3)) / 1e9;
            double sp_fp32 = (openblas_fp32_ms > 0.0) ? (openblas_fp32_ms / ms) : 1.0;
            double sp_unfused = (unfused_ms > 0.0) ? (unfused_ms / ms) : 1.0;

            rows.push_back({
                "mxfp8_matmul", s.split, s.label, M, N, K, impl_name, threads,
                ms, gf, sp_fp32, sp_unfused, w_mb, comp_ratio, nrmse, vr.max_abs_err,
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
                      << "NRMSE=" << std::scientific << std::setprecision(2) << nrmse << "\n";
        };

        // 1) OpenBLAS FP32 ceiling (pre-dequantized weights, zero dequant cost)
        run_one("openblas_fp32_ceil", 1e-5, fp32_mb, 1.0,
                [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); },
                true, false);

        // 2) Unfused MXFP8 -> FP32 -> OpenBLAS
        run_one("openblas_unfused_mxfp8", 1e-5, mxfp8_mb, compression_ratio,
                [&]() {
                    dequant_mxfp8_to_fp32(N, K, W_mxfp8.data(), W_scratch.data());
                    openblas_fp32_matmul(M, N, K, X.data(), W_scratch.data(), Y_cand.data());
                },
                false, true);

        // Let OpenBLAS's internal pthread spin-wait fully park before launching OpenMP threads on 4 cores
        std::this_thread::sleep_for(std::chrono::milliseconds(250));

        // 3) v32 OCP MXFP8 fused branchless AVX2+FMA+OpenMP kernel (strict NRMSE < 1e-5)
        run_one("v32_mxfp8_avx2", 1e-5, mxfp8_mb, compression_ratio,
                [&]() {
                    northstar::kernels::v32::mxfp8_matmul_avx2_omp(
                        M, N, K, X.data(), W_mxfp8.data(), Y_cand.data());
                },
                false, false);
    }

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"kernel\": \"v32_mxfp8_avx2\",\n"
       << "  \"block_format\": \"MXFP8Block (1B E8M0 shared exponent + 32B OCP FP8 E4M3 = 33B / 32 weights)\",\n"
       << "  \"decode_strategy\": \"branchless AVX2 vpmovsxbd + bit-shift + register-resident vpermps subnormal LUT + fused E8M0 exponent bias\",\n"
       << "  \"block_size\": " << MXFP8_BLOCK_SIZE << ",\n"
       << "  \"block_bytes\": " << sizeof(MXFP8Block) << ",\n"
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
           << ",\"speedup_vs_openblas_fp32\":" << std::setprecision(3) << r.speedup_vs_openblas_fp32
           << ",\"speedup_vs_unfused\":" << std::setprecision(3) << r.speedup_vs_unfused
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
    std::cout << "\nSaved verified v32 MXFP8 leaderboard to " << out_json << "\n";

    for (const auto& r : rows) {
        if (!r.verified) {
            std::cerr << "[ERROR] Verification failed for " << r.shape << " " << r.impl
                      << " (NRMSE=" << r.nrmse << ", finite_ok=" << r.finite_ok << ")\n";
            return 1;
        }
    }
    return 0;
}
