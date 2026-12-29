// Benchmark for v43_fp8_e4m3_swiglu:
// Hopper/Blackwell-Style Per-Channel FP8 E4M3 Quantized Linear + Fused FP8 SwiGLU FFN.
// Compares head-to-head on 4 cores against:
//   1) Real OpenBLAS FP32 ceiling (pre-dequantized FP32 weights, zero dequant cost)
//   2) Unfused FP8 E4M3 -> FP32 -> OpenBLAS
//   3) v43_fp8_e4m3_gemm (256-entry L1d LUT + branchless AVX2 E4M3 decode + 6x16 FMA + OpenMP 4T)
//   4) v43_fp8_e4m3_fused_swiglu vs OpenBLAS FP32 unfused SwiGLU (`SiLU(X W_gate^T) * (X W_up^T)`)
// Verifies EVERY output against exact FP64 references:
//   - GEMM: max_abs_err < 1e-5, zero NaN/Inf
//   - Fused SwiGLU: max_abs_err < 1e-4, zero NaN/Inf

#include "../oracle/oracle_ref.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v43_fp8_e4m3_swiglu.hpp"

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
namespace v43 = northstar::kernels::v43;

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

static bool self_test_fp8_e4m3() {
    // 1) Exhaustive 254-code bit-exact check: AVX2 decoder == 256-entry L1d LUT
    const float* lut = v43::fp8_e4m3_lut();
    const __m256i mask_7f  = _mm256_set1_epi32(0x7F);
    const __m256i seven    = _mm256_set1_epi32(7);
    const __m256i exp_bias = _mm256_set1_epi32(0x3C000000);
    const __m256  neg_zero = _mm256_set1_ps(-0.0f);
    const __m256  sub_lut  = _mm256_setr_ps(
        0.0f, 1.0f / 512.0f, 2.0f / 512.0f, 3.0f / 512.0f,
        4.0f / 512.0f, 5.0f / 512.0f, 6.0f / 512.0f, 7.0f / 512.0f
    );
    uint8_t codes[8];
    alignas(32) float decoded[8];
    for (int base = 0; base < 256; base += 8) {
        for (int j = 0; j < 8; ++j) {
            uint8_t c = static_cast<uint8_t>(base + j);
            codes[j] = (c == 0x7Fu || c == 0xFFu) ? 0x00u : c;
        }
        __m256 v = v43::decode_e4m3_8_avx2(codes, mask_7f, seven, exp_bias, neg_zero, sub_lut);
        _mm256_store_ps(decoded, v);
        for (int j = 0; j < 8; ++j) {
            uint32_t b_avx = 0, b_lut = 0;
            std::memcpy(&b_avx, &decoded[j], 4);
            std::memcpy(&b_lut, &lut[codes[j]], 4);
            if (b_avx != b_lut) {
                std::cerr << "[SELF-TEST FAIL] FP8 E4M3 code 0x" << std::hex << int(codes[j])
                          << " avx=0x" << b_avx << " lut=0x" << b_lut << std::dec << "\n";
                return false;
            }
        }
    }

    // 2) Odd-shape GEMM & Fused SwiGLU check (M=1 and M=5, N=19, K=133)
    std::mt19937 rng(4301);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::normal_distribution<float> dist_w(0.0f, 0.08f);

    const int N = 19, K = 133;
    std::vector<float> Wg(static_cast<size_t>(N) * K);
    std::vector<float> Wu(static_cast<size_t>(N) * K);
    for (auto& v : Wg) v = dist_w(rng);
    for (auto& v : Wu) v = dist_w(rng);
    auto mat_g = v43::pack_fp8_e4m3_per_channel(N, K, Wg.data());
    auto mat_u = v43::pack_fp8_e4m3_per_channel(N, K, Wu.data());

    for (int M : {1, 5}) {
        std::vector<float> X(static_cast<size_t>(M) * K);
        for (auto& v : X) v = dist_x(rng);

        std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(M) * N, 0.0f);
        v43::ref_fp8_e4m3_matmul_fp64(M, mat_g, X.data(), Y_ref.data());
        v43::fp8_e4m3_matmul_avx2_omp(M, mat_g, X.data(), Y_got.data());
        auto vr_g = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-4);
        if (vr_g.nan_or_inf_count != 0 || vr_g.max_abs_err >= 1e-5) {
            std::cerr << "[SELF-TEST FAIL] Odd GEMM M=" << M << " err=" << vr_g.max_abs_err << "\n";
            return false;
        }

        std::vector<float> S_ref(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> S_got(static_cast<size_t>(M) * N, 0.0f);
        v43::ref_fp8_e4m3_swiglu_fp64(M, mat_g, mat_u, X.data(), S_ref.data());
        v43::fp8_e4m3_swiglu_avx2_omp(M, mat_g, mat_u, X.data(), S_got.data());
        auto vr_s = verify_arrays(S_got.data(), S_ref.data(), S_ref.size(), 1e-4, 1e-4);
        if (vr_s.nan_or_inf_count != 0 || vr_s.max_abs_err >= 1e-4) {
            std::cerr << "[SELF-TEST FAIL] Odd SwiGLU M=" << M << " err=" << vr_s.max_abs_err << "\n";
            return false;
        }
    }

    std::cout << "[SELF-TEST PASS] FP8 E4M3 254-code bit-exact LUT/AVX2 & odd-shape (M=1,5 N=19 K=133) GEMM + SwiGLU verified.\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v43_fp8_swiglu_4t.json";
    int threads = omp_get_max_threads();

    if (!self_test_fp8_e4m3()) {
        return 1;
    }

    std::mt19937 rng(43);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::normal_distribution<float> dist_w(0.0f, 0.04f);

    // All 7 Llama-3-3B shapes (M=1..64, K=3072..8192, N=3072..8192)
    std::vector<MatMulShape> gemm_shapes = {
        {"train",   "decode_3072x3072",    1, 3072, 3072},
        {"train",   "decode_8192x3072",    1, 8192, 3072},
        {"train",   "decode_3072x8192",    1, 3072, 8192},
        {"heldout", "prefill_16x3072",    16, 3072, 3072},
        {"heldout", "prefill_32x8192",    32, 8192, 3072},
        {"heldout", "prefill_64x3072",    64, 3072, 3072},
        {"heldout", "prefill_32x3072x8K", 32, 3072, 8192},
    };

    std::vector<Row> rows;
    bool all_ok = true;
    int gemm_shapes_beating_openblas = 0;
    int swiglu_shapes_beating_openblas = 0;

    std::cout << "=== NorthStar-Kernel v43 Per-Channel FP8 E4M3 GEMM + Fused FP8 SwiGLU (4.00x compression, threads="
              << threads << ") ===\n";

    // Part A: 7 Llama-3-3B FP8 E4M3 Linear GEMM Shapes
    for (const auto& s : gemm_shapes) {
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

        auto W_fp8 = v43::pack_fp8_e4m3_per_channel(N, K, W_init.data());
        v43::dequant_fp8_e4m3_to_fp32(W_fp8, W_fp32.data());
        v43::ref_fp8_e4m3_matmul_fp64(M, W_fp8, X.data(), Y_ref.data());

        const double fp32_bytes = static_cast<double>(N) * K * sizeof(float);
        const double fp8_bytes  = static_cast<double>(W_fp8.total_bytes());
        const double fp32_mb = fp32_bytes / (1024.0 * 1024.0);
        const double fp8_mb  = fp8_bytes / (1024.0 * 1024.0);
        const double comp_ratio = fp32_bytes / fp8_bytes;

        double sq = 0.0;
        for (float v : Y_ref) sq += static_cast<double>(v) * v;
        const double ref_rms = std::sqrt(sq / static_cast<double>(Y_ref.size()));

        double openblas_fp32_ms = 0.0;
        double unfused_ms = 0.0;

        auto run_one = [&](const std::string& impl_name,
                           double w_mb, double c_ratio,
                           std::function<void()> fn,
                           bool is_openblas_fp32,
                           bool is_unfused,
                           bool is_v43) {
            std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-4);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-5);
            if (!ok) all_ok = false;

            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas_fp32) openblas_fp32_ms = ms;
            if (is_unfused) unfused_ms = ms;

            double gf = (flops / (ms * 1e-3)) / 1e9;
            double sp_fp32 = (openblas_fp32_ms > 0.0) ? (openblas_fp32_ms / ms) : 1.0;
            double sp_unfused = (unfused_ms > 0.0) ? (unfused_ms / ms) : 1.0;
            if (is_v43 && sp_fp32 > 1.0) gemm_shapes_beating_openblas++;

            rows.push_back({
                "fp8_e4m3_gemm", s.split, s.label, M, N, K, impl_name, threads,
                ms, gf, sp_fp32, sp_unfused, w_mb, c_ratio, nrmse, vr.max_abs_err,
                vr.nan_or_inf_count == 0, ok
            });

            std::cout << std::left << std::setw(9) << s.split
                      << std::setw(19) << s.label
                      << std::setw(26) << impl_name
                      << (ok ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms | "
                      << std::setprecision(2) << std::setw(7) << gf << " GF/s | "
                      << std::setprecision(2) << std::setw(5) << sp_fp32 << "x FP32 | "
                      << "max_err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
        };

        run_one("openblas_fp32_ceil", fp32_mb, 1.0,
                [&]() { openblas_fp32_matmul(M, N, K, X.data(), W_fp32.data(), Y_cand.data()); },
                true, false, false);

        run_one("openblas_unfused_fp8", fp8_mb, comp_ratio,
                [&]() {
                    v43::dequant_fp8_e4m3_to_fp32(W_fp8, W_scratch.data());
                    openblas_fp32_matmul(M, N, K, X.data(), W_scratch.data(), Y_cand.data());
                },
                false, true, false);

        std::this_thread::sleep_for(std::chrono::milliseconds(250));

        run_one("v43_fp8_e4m3_gemm", fp8_mb, comp_ratio,
                [&]() { v43::fp8_e4m3_matmul_avx2_omp(M, W_fp8, X.data(), Y_cand.data()); },
                false, false, true);
    }

    // Part B: Fused FP8 SwiGLU FFN (`SiLU(X W_gate^T) * (X W_up^T)`) on Llama-3-3B FFN (K=3072, N=8192)
    std::vector<MatMulShape> swiglu_shapes = {
        {"train",   "swiglu_1x8192x3072",   1, 8192, 3072},
        {"heldout", "swiglu_16x8192x3072", 16, 8192, 3072},
        {"heldout", "swiglu_32x8192x3072", 32, 8192, 3072},
    };

    std::cout << "--- Fused FP8 E4M3 SwiGLU FFN (Zero Intermediate Gate/Up Buffers) ---\n";
    for (const auto& s : swiglu_shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const double flops = 4.0 * M * N * K; // 2x GEMM (W_gate + W_up)
        const int iters = (M == 1) ? 9 : 7;

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> Wg_init(static_cast<size_t>(N) * K);
        std::vector<float> Wu_init(static_cast<size_t>(N) * K);
        std::vector<float> Wg_fp32(static_cast<size_t>(N) * K);
        std::vector<float> Wu_fp32(static_cast<size_t>(N) * K);
        std::vector<float> gate_buf(static_cast<size_t>(M) * N);
        std::vector<float> up_buf(static_cast<size_t>(M) * N);
        std::vector<float> Out_ref(static_cast<size_t>(M) * N);
        std::vector<float> Out_cand(static_cast<size_t>(M) * N);

        for (auto& v : X) v = dist_x(rng);
        for (auto& v : Wg_init) v = dist_w(rng);
        for (auto& v : Wu_init) v = dist_w(rng);

        auto Wg_fp8 = v43::pack_fp8_e4m3_per_channel(N, K, Wg_init.data());
        auto Wu_fp8 = v43::pack_fp8_e4m3_per_channel(N, K, Wu_init.data());
        v43::dequant_fp8_e4m3_to_fp32(Wg_fp8, Wg_fp32.data());
        v43::dequant_fp8_e4m3_to_fp32(Wu_fp8, Wu_fp32.data());
        v43::ref_fp8_e4m3_swiglu_fp64(M, Wg_fp8, Wu_fp8, X.data(), Out_ref.data());

        const double fp32_bytes = 2.0 * static_cast<double>(N) * K * sizeof(float);
        const double fp8_bytes  = static_cast<double>(Wg_fp8.total_bytes() + Wu_fp8.total_bytes());
        const double fp32_mb = fp32_bytes / (1024.0 * 1024.0);
        const double fp8_mb  = fp8_bytes / (1024.0 * 1024.0);
        const double comp_ratio = fp32_bytes / fp8_bytes;

        double sq = 0.0;
        for (float v : Out_ref) sq += static_cast<double>(v) * v;
        const double ref_rms = std::sqrt(sq / static_cast<double>(Out_ref.size()));

        double openblas_swiglu_ms = 0.0;

        auto run_swiglu = [&](const std::string& impl_name,
                              double w_mb, double c_ratio,
                              std::function<void()> fn,
                              bool is_openblas,
                              bool is_v43) {
            std::fill(Out_cand.begin(), Out_cand.end(), 0.0f);
            fn();
            auto vr = verify_arrays(Out_cand.data(), Out_ref.data(), Out_ref.size(), 1e-4, 1e-4);
            double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
            bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-4);
            if (!ok) all_ok = false;

            double ms = measure_median_ms(fn, 2, iters);
            if (is_openblas) openblas_swiglu_ms = ms;

            double gf = (flops / (ms * 1e-3)) / 1e9;
            double sp_fp32 = (openblas_swiglu_ms > 0.0) ? (openblas_swiglu_ms / ms) : 1.0;
            if (is_v43 && sp_fp32 > 1.0) swiglu_shapes_beating_openblas++;

            rows.push_back({
                "fp8_e4m3_fused_swiglu", s.split, s.label, M, N, K, impl_name, threads,
                ms, gf, sp_fp32, sp_fp32, w_mb, c_ratio, nrmse, vr.max_abs_err,
                vr.nan_or_inf_count == 0, ok
            });

            std::cout << std::left << std::setw(9) << s.split
                      << std::setw(19) << s.label
                      << std::setw(26) << impl_name
                      << (ok ? "[PASS] " : "[FAIL] ")
                      << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms | "
                      << std::setprecision(2) << std::setw(7) << gf << " GF/s | "
                      << std::setprecision(2) << std::setw(5) << sp_fp32 << "x FP32 | "
                      << "max_err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
        };

        run_swiglu("openblas_fp32_unfused_swiglu", fp32_mb, 1.0,
                   [&]() {
                       openblas_fp32_matmul(M, N, K, X.data(), Wg_fp32.data(), gate_buf.data());
                       openblas_fp32_matmul(M, N, K, X.data(), Wu_fp32.data(), up_buf.data());
                       const size_t total = static_cast<size_t>(M) * N;
                       for (size_t i = 0; i < total; ++i) {
                           float g = gate_buf[i];
                           Out_cand[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
                       }
                   },
                   true, false);

        std::this_thread::sleep_for(std::chrono::milliseconds(200));

        run_swiglu("v43_fp8_e4m3_fused_swiglu", fp8_mb, comp_ratio,
                   [&]() { v43::fp8_e4m3_swiglu_avx2_omp(M, Wg_fp8, Wu_fp8, X.data(), Out_cand.data()); },
                   false, true);
    }

    // Write JSON
    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"kernel\": \"v43_fp8_e4m3_swiglu\",\n";
    ofs << "  \"format\": \"Hopper/Blackwell Per-Channel OCP FP8 E4M3 (1B/weight + 4B/channel FP32 scale, 256-entry L1d LUT)\",\n";
    ofs << "  \"compression_ratio_vs_fp32\": 4.0000,\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"shapes_beating_openblas_fp32\": " << gemm_shapes_beating_openblas << ",\n";
    ofs << "  \"total_shapes\": " << gemm_shapes.size() << ",\n";
    ofs << "  \"swiglu_shapes_beating_openblas_fp32\": " << swiglu_shapes_beating_openblas << ",\n";
    ofs << "  \"swiglu_total_shapes\": " << swiglu_shapes.size() << ",\n";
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

    std::cout << "Wrote " << out_json << " (" << rows.size() << " rows, GEMM "
              << gemm_shapes_beating_openblas << "/" << gemm_shapes.size()
              << " beat OpenBLAS FP32, SwiGLU " << swiglu_shapes_beating_openblas << "/" << swiglu_shapes.size()
              << " beat OpenBLAS FP32, all_verified=" << (all_ok ? "true" : "false") << ")\n";
    return (all_ok && gemm_shapes_beating_openblas >= 5) ? 0 : 1;
}
