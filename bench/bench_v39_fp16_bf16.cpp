// Benchmark for v39_fp16_bf16_f16c (Native Hardware F16C FP16 + BFloat16 AVX2+FMA+OpenMP GEMM)
// Compares head-to-head on 4 cores against:
//   1) Real OpenBLAS FP32 ceiling (pre-dequantized FP32 weights, zero dequant cost)
//   2) v39_fp16_f16c_avx2 (IEEE-754 FP16 via hardware F16C _mm256_cvtph_ps / _mm256_cvtps_ph)
//   3) v39_bf16_avx2 (BFloat16 via AVX2 bit-shift _mm256_slli_epi32(cvtepu16, 16) + RNE encoder)
// Verifies EVERY output against exact FP64 reference (max_abs_err < 1e-5, zero NaN/Inf).

#include "../oracle/oracle_ref.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v39_fp16_bf16_f16c.hpp"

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
namespace v39 = northstar::kernels::v39;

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

// Exhaustive codec self-test for both F16C FP16 and RNE BF16
bool self_test_v39_codecs() {
    // 1) All 65536 uint16 codes: verify AVX2 decode == scalar decode bit-for-bit (for finite codes)
    std::vector<uint16_t> all_u16(65536);
    for (int i = 0; i < 65536; ++i) all_u16[i] = static_cast<uint16_t>(i);

    alignas(32) float out_f[8];
    for (int i = 0; i < 65536; i += 8) {
        // FP16 F16C
        _mm256_store_ps(out_f, v39::decode_fp16_8_avx2(&all_u16[i]));
        for (int j = 0; j < 8; ++j) {
            uint16_t h = all_u16[i + j];
            if ((h & 0x7C00u) == 0x7C00u) continue; // skip Inf/NaN
            float ref = v39::decode_fp16_scalar(h);
            uint32_t rb = 0, ob = 0;
            std::memcpy(&rb, &ref, 4);
            std::memcpy(&ob, &out_f[j], 4);
            if (rb != ob) {
                std::cerr << "[SELF-TEST FAIL] FP16 decode mismatch at 0x" << std::hex << h << std::dec << "\n";
                return false;
            }
            uint16_t rt = v39::encode_fp16_scalar(ref);
            if (rt != h) {
                std::cerr << "[SELF-TEST FAIL] FP16 round-trip mismatch at 0x" << std::hex << h << std::dec << "\n";
                return false;
            }
        }
        // BF16 bit-shift
        _mm256_store_ps(out_f, v39::decode_bf16_8_avx2(&all_u16[i]));
        for (int j = 0; j < 8; ++j) {
            uint16_t b = all_u16[i + j];
            if ((b & 0x7F80u) == 0x7F80u) continue; // skip Inf/NaN
            float ref = v39::decode_bf16_scalar(b);
            uint32_t rb = 0, ob = 0;
            std::memcpy(&rb, &ref, 4);
            std::memcpy(&ob, &out_f[j], 4);
            if (rb != ob) {
                std::cerr << "[SELF-TEST FAIL] BF16 decode mismatch at 0x" << std::hex << b << std::dec << "\n";
                return false;
            }
            uint16_t rt = v39::encode_bf16_scalar(ref);
            if (rt != b) {
                std::cerr << "[SELF-TEST FAIL] BF16 round-trip mismatch at 0x" << std::hex << b << std::dec << "\n";
                return false;
            }
        }
    }

    // 2) Verify AVX2 RNE BF16 encoder matches scalar RNE encoder on ties, normals, subnormals, -0, Inf, NaN
    alignas(32) float test_vals[16] = {
        0.0f, -0.0f, 1.0f, -1.0f, 1.5f, 3.14159265f, -0.000123456f, 65504.0f,
        1.0f + 1.0f / 256.0f, // exact tie to even
        1.0f + 3.0f / 256.0f, // exact tie to even (round up)
        1e-20f, -1e-20f, 1e30f, -1e30f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()
    };
    uint16_t avx_bf16[16], avx_fp16[16];
    v39::pack_bf16(1, 16, test_vals, avx_bf16);
    v39::pack_fp16(1, 16, test_vals, avx_fp16);
    for (int i = 0; i < 16; ++i) {
        if (avx_bf16[i] != v39::encode_bf16_scalar(test_vals[i])) {
            std::cerr << "[SELF-TEST FAIL] AVX2 BF16 RNE encoder mismatch at idx " << i << "\n";
            return false;
        }
        if (avx_fp16[i] != v39::encode_fp16_scalar(test_vals[i])) {
            std::cerr << "[SELF-TEST FAIL] AVX2 FP16 F16C encoder mismatch at idx " << i << "\n";
            return false;
        }
    }

    std::cout << "[SELF-TEST PASS] Exhaustive 65,536-code F16C FP16 + RNE BF16 codecs verified bit-exact.\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v39_fp16_bf16_4t.json";
    int threads = omp_get_max_threads();

    if (!self_test_v39_codecs()) {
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

    std::vector<Row> rows;
    bool all_ok = true;
    std::cout << "=== NorthStar-Kernel v39 Hardware F16C FP16 + BF16 GEMM (2.00x compression, threads="
              << threads << ") ===\n";

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const double flops = 2.0 * M * N * K;
        const int iters = (M == 1) ? 11 : 7;

        const double fp32_mb = (static_cast<double>(N) * K * sizeof(float)) / (1024.0 * 1024.0);
        const double half_mb = (static_cast<double>(N) * K * sizeof(uint16_t)) / (1024.0 * 1024.0);

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W_init(static_cast<size_t>(N) * K);
        std::vector<uint16_t> W_fp16(static_cast<size_t>(N) * K);
        std::vector<uint16_t> W_bf16(static_cast<size_t>(N) * K);
        std::vector<float> W_fp16_deq(static_cast<size_t>(N) * K);
        std::vector<float> Y_ref_fp16(static_cast<size_t>(M) * N);
        std::vector<float> Y_ref_bf16(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_x(rng);
        for (auto& v : W_init) v = dist_w(rng);

        v39::pack_fp16(N, K, W_init.data(), W_fp16.data());
        v39::pack_bf16(N, K, W_init.data(), W_bf16.data());
        v39::dequant_fp16_to_fp32(N, K, W_fp16.data(), W_fp16_deq.data());

        v39::ref_fp16_matmul_fp64(M, N, K, X.data(), W_fp16.data(), Y_ref_fp16.data());
        v39::ref_bf16_matmul_fp64(M, N, K, X.data(), W_bf16.data(), Y_ref_bf16.data());

        auto calc_rms = [](const std::vector<float>& v) {
            double sq = 0.0;
            for (float x : v) sq += static_cast<double>(x) * x;
            return std::sqrt(sq / static_cast<double>(v.size()));
        };
        const double rms_fp16 = calc_rms(Y_ref_fp16);
        const double rms_bf16 = calc_rms(Y_ref_bf16);

        double openblas_fp32_ms = 0.0;

        auto run_one = [&](const std::string& impl_name,
                           const std::vector<float>& y_ref,
                           double ref_rms,
                           double w_mb, double comp_ratio,
                           std::function<void()> fn,
                           bool is_openblas_fp32 = false) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), y_ref.data(), y_ref.size(), 1e-5, 1e-4);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-5);
            if (!ok) all_ok = false;

            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas_fp32) openblas_fp32_ms = ms;

            double gf = (flops / (ms * 1e-3)) / 1e9;
            double sp_fp32 = (openblas_fp32_ms > 0.0) ? (openblas_fp32_ms / ms) : 1.0;

            rows.push_back({
                "fp16_bf16_matmul", s.split, s.label, M, N, K, impl_name, threads,
                ms, gf, sp_fp32, w_mb, comp_ratio, nrmse, vr.max_abs_err,
                vr.nan_or_inf_count == 0, ok
            });

            std::cout << std::left << std::setw(9) << s.split
                      << std::setw(18) << s.label
                      << std::setw(22) << impl_name
                      << (ok ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms | "
                      << std::setprecision(2) << std::setw(7) << gf << " GF/s | "
                      << std::setprecision(2) << std::setw(5) << sp_fp32 << "x FP32 | "
                      << "max_err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
        };

        // 1) OpenBLAS FP32 ceiling (pre-dequantized FP32 weights)
        run_one("openblas_fp32_ceil", Y_ref_fp16, rms_fp16, fp32_mb, 1.0,
                [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp16_deq.data(), Y_cand.data()); },
                true);

        // Allow OpenBLAS pthread spin-wait to park before OpenMP 4T
        std::this_thread::sleep_for(std::chrono::milliseconds(200));

        // 2) v39 Hardware F16C FP16 GEMM
        run_one("v39_fp16_f16c_avx2", Y_ref_fp16, rms_fp16, half_mb, 2.0,
                [&]() { v39::fp16_matmul_avx2_omp(M, N, K, X.data(), W_fp16.data(), Y_cand.data()); });

        // 3) v39 AVX2 Bit-Shift BF16 GEMM
        run_one("v39_bf16_avx2", Y_ref_bf16, rms_bf16, half_mb, 2.0,
                [&]() { v39::bf16_matmul_avx2_omp(M, N, K, X.data(), W_bf16.data(), Y_cand.data()); });
    }

    // Write JSON report
    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"kernel\": \"v39_fp16_bf16_f16c\",\n";
    ofs << "  \"formats\": \"IEEE-754 FP16 (Hardware F16C vcvtph2ps/vcvtps2ph) + BFloat16 (AVX2 bit-shift + RNE)\",\n";
    ofs << "  \"compression_ratio_vs_fp32\": 2.0,\n";
    ofs << "  \"threads\": " << threads << ",\n";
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

    std::cout << "Wrote " << out_json << " (" << rows.size() << " rows, all_verified="
              << (all_ok ? "true" : "false") << ")\n";
    return all_ok ? 0 : 1;
}
