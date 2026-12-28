// Benchmark for v36_mxfp4_e2m1_avx2 (OCP Microscaling MXFP4 E2M1 + E8M0 AVX2+FMA+OpenMP Kernel)
// Compares head-to-head against:
//   1) Real OpenBLAS FP32 ceiling (pre-dequantized FP32 weights, zero dequant cost)
//   2) Unfused MXFP4 -> FP32 -> OpenBLAS (on-the-fly dequantization + OpenBLAS SGEMV/SGEMM)
//   3) v36_mxfp4_e2m1_avx2 (single-instruction vpshufb LUT + unsigned-offset maddubs + L1d tiling)
// Verifies EVERY output against exact FP64 oracle `ref_mxfp4_matmul_fp64` (NRMSE < 5e-3, zero NaN/Inf).

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_mxfp4.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v36_mxfp4_e2m1_avx2.hpp"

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

// Exhaustive 16/16 OCP E2M1 codec + AVX2 vpshufb LUT self-test
bool self_test_mxfp4_codec() {
    const float expected[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    // 1) Verify all 16 E2M1 decode & round-trip encode codes
    for (int c = 0; c < 16; ++c) {
        float d = decode_e2m1(static_cast<uint8_t>(c));
        uint32_t db = 0, eb = 0;
        std::memcpy(&db, &d, 4);
        std::memcpy(&eb, &expected[c], 4);
        if (db != eb) {
            std::cerr << "[SELF-TEST FAIL] E2M1 decode mismatch at code " << c
                      << ": got " << d << " vs expected " << expected[c] << "\n";
            return false;
        }
        uint8_t rt = encode_e2m1(d);
        if (rt != static_cast<uint8_t>(c)) {
            std::cerr << "[SELF-TEST FAIL] E2M1 round-trip mismatch at code " << c
                      << " -> " << static_cast<int>(rt) << "\n";
            return false;
        }
    }

    // 2) Verify AVX2 vpshufb unpack_mxfp4_u8x32 on all 16 codes in BOTH low and high nibbles
    uint8_t packed[16];
    for (int i = 0; i < 16; ++i) {
        uint8_t lo = static_cast<uint8_t>(i);
        uint8_t hi = static_cast<uint8_t>(15 - i);
        packed[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i lut = northstar::kernels::v36::e2m1_offset12_lut_avx2();
    __m256i uw = northstar::kernels::v36::unpack_mxfp4_u8x32(packed, mask0f, lut);
    alignas(32) uint8_t out_u8[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(out_u8), uw);

    for (int i = 0; i < 16; ++i) {
        int code_lo = i;
        int code_hi = 15 - i;
        float val_lo = 0.5f * static_cast<float>(static_cast<int>(out_u8[i]) - 12);
        float val_hi = 0.5f * static_cast<float>(static_cast<int>(out_u8[i + 16]) - 12);
        if (val_lo != expected[code_lo] || val_hi != expected[code_hi]) {
            std::cerr << "[SELF-TEST FAIL] AVX2 vpshufb LUT mismatch at lane " << i
                      << ": lo=" << val_lo << " (exp " << expected[code_lo] << ")"
                      << ", hi=" << val_hi << " (exp " << expected[code_hi] << ")\n";
            return false;
        }
        if (out_u8[i] > 24 || out_u8[i + 16] > 24) {
            std::cerr << "[SELF-TEST FAIL] AVX2 unsigned offset out of [0..24] at lane " << i << "\n";
            return false;
        }
    }

    // 3) Verify encode_e2m1 clamping on extreme / non-finite inputs
    const float extremes[] = {
        6.0f, -6.0f, 100.0f, -100.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };
    for (float x : extremes) {
        uint8_t code = encode_e2m1(x);
        if (code > 15u) {
            std::cerr << "[SELF-TEST FAIL] encode_e2m1 out-of-range code " << static_cast<int>(code) << "\n";
            return false;
        }
    }

    // 4) Verify E8M0 half-scale LUT matches 0.5f * decode_e8m0_mxfp4(e) for all e in [0..254]
    const auto& h_lut = northstar::kernels::v36::e8m0_half_scale_lut();
    for (int e = 0; e < 255; ++e) {
        float ref = 0.5f * decode_e8m0_mxfp4(static_cast<uint8_t>(e));
        if (h_lut[e] != ref) {
            std::cerr << "[SELF-TEST FAIL] E8M0 half-scale mismatch at e=" << e << "\n";
            return false;
        }
    }

    std::cout << "[SELF-TEST PASS] Exhaustive 16/16 OCP E2M1 codec + AVX2 vpshufb LUT + E8M0 half-scale verified.\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v36_mxfp4_4t.json";
    int threads = omp_get_max_threads();

    if (!self_test_mxfp4_codec()) {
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

    const double compression_ratio = (static_cast<double>(MXFP4_BLOCK_SIZE) * sizeof(float)) /
                                     static_cast<double>(sizeof(MXFP4Block));

    std::vector<Row> rows;
    std::cout << "=== NorthStar-Kernel v36 OCP MXFP4 (32-wt / 17B = "
              << std::fixed << std::setprecision(2) << compression_ratio
              << "x compression) Benchmark (threads=" << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const int nb = K / MXFP4_BLOCK_SIZE;
        const double flops = 2.0 * M * N * K;
        const int iters = (M == 1) ? 11 : 7;

        const double fp32_mb  = (static_cast<double>(N) * K * sizeof(float)) / (1024.0 * 1024.0);
        const double mxfp4_mb = (static_cast<double>(N) * nb * sizeof(MXFP4Block)) / (1024.0 * 1024.0);

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W_init(static_cast<size_t>(N) * K);
        std::vector<MXFP4Block> W_mxfp4(static_cast<size_t>(N) * nb);
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        std::vector<float> W_scratch(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_x(rng);
        for (auto& v : W_init) v = dist_w(rng);

        // Pack into MXFP4Block (E8M0 + 16B packed E2M1), dequantize for OpenBLAS FP32 ceiling, and compute FP64 ref
        pack_mxfp4(N, K, W_init.data(), W_mxfp4.data());
        dequant_mxfp4_to_fp32(N, K, W_mxfp4.data(), W_fp32.data());
        ref_mxfp4_matmul_fp64(M, N, K, X.data(), W_mxfp4.data(), Y_ref.data());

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
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1e-2, 1e-2);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (nrmse < nrmse_tol);
            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas_fp32) openblas_fp32_ms = ms;
            if (is_unfused) unfused_ms = ms;

            double gf = (flops / (ms * 1e-3)) / 1e9;
            double sp_fp32 = (openblas_fp32_ms > 0.0) ? (openblas_fp32_ms / ms) : 1.0;
            double sp_unfused = (unfused_ms > 0.0) ? (unfused_ms / ms) : 1.0;

            rows.push_back({
                "mxfp4_matmul", s.split, s.label, M, N, K, impl_name, threads,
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

        // 2) Unfused MXFP4 -> FP32 -> OpenBLAS
        run_one("openblas_unfused_mxfp4", 1e-5, mxfp4_mb, compression_ratio,
                [&]() {
                    dequant_mxfp4_to_fp32(N, K, W_mxfp4.data(), W_scratch.data());
                    openblas_fp32_matmul(M, N, K, X.data(), W_scratch.data(), Y_cand.data());
                },
                false, true);

        // Let OpenBLAS's internal pthread spin-wait fully park before launching OpenMP threads on 4 cores
        std::this_thread::sleep_for(std::chrono::milliseconds(250));

        // 3) v36 OCP MXFP4 fused vpshufb LUT + maddubs AVX2+FMA+OpenMP kernel (NRMSE < 5e-3)
        run_one("v36_mxfp4_e2m1_avx2", 5e-3, mxfp4_mb, compression_ratio,
                [&]() {
                    northstar::kernels::v36::mxfp4_matmul_avx2_omp(
                        M, N, K, X.data(), W_mxfp4.data(), Y_cand.data());
                },
                false, false);
    }

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"kernel\": \"v36_mxfp4_e2m1_avx2\",\n"
       << "  \"block_format\": \"MXFP4Block (1B E8M0 shared exponent + 16B packed OCP FP4 E2M1 = 17B / 32 weights)\",\n"
       << "  \"decode_strategy\": \"single-instruction AVX2 vpshufb LUT -> uint8(2*E2M1+12) in [0..24] -> unsigned-offset vpmaddubsw + vpmaddwd + L1d-tiled 2x4 prefill & 1x4 decode\",\n"
       << "  \"block_size\": " << MXFP4_BLOCK_SIZE << ",\n"
       << "  \"block_bytes\": " << sizeof(MXFP4Block) << ",\n"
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
    std::cout << "\nSaved verified v36 MXFP4 leaderboard to " << out_json << "\n";

    for (const auto& r : rows) {
        if (!r.verified) {
            std::cerr << "[ERROR] Verification failed for " << r.shape << " " << r.impl
                      << " (NRMSE=" << r.nrmse << ", finite_ok=" << r.finite_ok << ")\n";
            return 1;
        }
    }
    return 0;
}
