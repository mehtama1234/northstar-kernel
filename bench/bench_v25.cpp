// Combined Benchmark Driver for NorthStar-Kernel v25.0.0 (v61 MLA + v62 FP8 E4M3 Block-128 SwiGLU)
// Emits: results/kernel_v25_results.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_mla_fp8_e4m3.hpp"
#include "../kernels/v61_mla_compressed_kv.hpp"
#include "../kernels/v62_fp8_e4m3_gemm_swiglu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace o25 = northstar::oracle::v25;
namespace v61 = northstar::kernels::v61;
namespace v62 = northstar::kernels::v62;
using namespace northstar::oracle;

template <typename Fn>
static double benchmark_median_ms(Fn&& fn, int warmup, int iters) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static std::vector<float> make_rand(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

static double rel_l2(const float* got, const float* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        const double r = static_cast<double>(ref[i]);
        num += d * d;
        den += r * r;
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/kernel_v25_results.json";
    const int threads = omp_get_max_threads();

    // v61 MLA headline workload: H=8, S=512, d_h=64, d_c=64 (16.0x KV compression)
    const int H = 8, S = 512, d_h = 64, d_c = 64;
    auto Q    = make_rand(static_cast<size_t>(H) * S * d_h, 25001u, -0.3f, 0.3f);
    auto C_kv = make_rand(static_cast<size_t>(S) * d_c,     25002u, -0.3f, 0.3f);
    auto W_uk = make_rand(static_cast<size_t>(H) * d_h * d_c, 25003u, -0.25f, 0.25f);
    auto W_uv = make_rand(static_cast<size_t>(H) * d_h * d_c, 25004u, -0.25f, 0.25f);
    std::vector<float> O_ref(static_cast<size_t>(H) * S * d_h, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * S * d_h, 0.0f);
    std::vector<float> O_sca(static_cast<size_t>(H) * S * d_h, 0.0f);

    o25::ref_mla_compressed_kv_fp64(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_ref.data());
    v61::mla_compressed_kv_avx2_omp(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_got.data());
    auto vr_mla = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-4, 1e-4);

    const double mla_ms = benchmark_median_ms([&]() {
        v61::mla_compressed_kv_avx2_omp(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_got.data());
    }, 2, 9);
    const double mla_sca_ms = benchmark_median_ms([&]() {
        o25::scalar_mla_compressed_kv_fp32(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_sca.data());
    }, 1, 3);
    const double mla_flops = 4.0 * H * S * d_h * d_c + 2.0 * H * S * (S + 1.0) * d_c;
    const double mla_gflops = (mla_flops / (mla_ms * 1e-3)) * 1e-9;
    const double mla_sp = mla_sca_ms / mla_ms;
    const double mla_kv_comp = static_cast<double>(2 * H * d_h) / static_cast<double>(d_c);
    const bool mla_ok = (vr_mla.nan_or_inf_count == 0 && vr_mla.max_abs_err < 1e-4 && mla_sp >= 5.0 && mla_kv_comp >= 4.0);

    // v62 FP8 E4M3 Block-128 SwiGLU headline workload: M=32, N=2048, K=1024
    const int M = 32, N = 2048, K = 1024;
    const int nb = o25::fp8_num_blocks(K);
    auto X  = make_rand(static_cast<size_t>(M) * K, 25011u, -0.4f, 0.4f);
    auto Wg = make_rand(static_cast<size_t>(N) * K, 25012u, -0.25f, 0.25f);
    auto Wu = make_rand(static_cast<size_t>(N) * K, 25013u, -0.25f, 0.25f);
    std::vector<uint8_t> Wg_q8(static_cast<size_t>(N) * K), Wu_q8(static_cast<size_t>(N) * K);
    std::vector<float> Wg_sc(static_cast<size_t>(N) * nb), Wu_sc(static_cast<size_t>(N) * nb);
    o25::quantize_e4m3_block128(N, K, Wg.data(), Wg_q8.data(), Wg_sc.data());
    o25::quantize_e4m3_block128(N, K, Wu.data(), Wu_q8.data(), Wu_sc.data());

    std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> Y_got(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> Y_sca(static_cast<size_t>(M) * N, 0.0f);
    o25::ref_fp8_e4m3_gemm_swiglu_fp64(M, N, K, X.data(), Wg_q8.data(), Wg_sc.data(), Wu_q8.data(), Wu_sc.data(), Y_ref.data());
    v62::fp8_e4m3_gemm_swiglu_avx2_omp(M, N, K, X.data(), Wg_q8.data(), Wg_sc.data(), Wu_q8.data(), Wu_sc.data(), Y_got.data());
    auto vr_fp8 = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
    const double fp8_rl2 = rel_l2(Y_got.data(), Y_ref.data(), Y_ref.size());

    const double fp8_ms = benchmark_median_ms([&]() {
        v62::fp8_e4m3_gemm_swiglu_avx2_omp(M, N, K, X.data(), Wg_q8.data(), Wg_sc.data(), Wu_q8.data(), Wu_sc.data(), Y_got.data());
    }, 2, 9);
    const double fp8_sca_ms = benchmark_median_ms([&]() {
        o25::scalar_fp8_e4m3_gemm_swiglu_fp32(M, N, K, X.data(), Wg_q8.data(), Wg_sc.data(), Wu_q8.data(), Wu_sc.data(), Y_sca.data());
    }, 1, 3);
    const double fp8_flops = 4.0 * static_cast<double>(M) * N * K;
    const double fp8_gflops = (fp8_flops / (fp8_ms * 1e-3)) * 1e-9;
    const double fp8_sp = fp8_sca_ms / fp8_ms;
    const bool fp8_ok = (vr_fp8.nan_or_inf_count == 0 && vr_fp8.max_abs_err < 1e-4 && fp8_rl2 < 2.0e-2 && fp8_sp >= 5.0);

    std::ofstream os(out_path);
    if (!os) {
        std::cerr << "Failed to open output JSON: " << out_path << "\n";
        return 1;
    }
    os << "{\n";
    os << "  \"release\": \"v25.0.0\",\n";
    os << "  \"measured_on_silicon\": true,\n";
    os << "  \"gpu_measured\": false,\n";
    os << "  \"omp_threads\": " << threads << ",\n";
    os << "  \"oracle_lock\": \"oracle/ORACLE_V25.sha256\",\n";
    os << "  \"all_verified\": " << ((mla_ok && fp8_ok) ? "true" : "false") << ",\n";
    os << "  \"v61_mla_compressed_kv\": {\n";
    os << "    \"H\": " << H << ", \"S\": " << S << ", \"d_h\": " << d_h << ", \"d_c\": " << d_c << ",\n";
    os << "    \"median_ms\": " << std::fixed << std::setprecision(4) << mla_ms << ",\n";
    os << "    \"scalar_ms\": " << std::setprecision(4) << mla_sca_ms << ",\n";
    os << "    \"gflops\": " << std::setprecision(2) << mla_gflops << ",\n";
    os << "    \"speedup_vs_scalar\": " << std::setprecision(2) << mla_sp << ",\n";
    os << "    \"kv_compression_x\": " << std::setprecision(2) << mla_kv_comp << ",\n";
    os << "    \"max_abs_err_vs_fp64\": " << std::scientific << std::setprecision(6) << vr_mla.max_abs_err << ",\n";
    os << "    \"verified\": " << (mla_ok ? "true" : "false") << "\n";
    os << "  },\n";
    os << "  \"v62_fp8_e4m3_gemm_swiglu\": {\n";
    os << "    \"M\": " << M << ", \"N\": " << N << ", \"K\": " << K << ", \"block_size\": 128,\n";
    os << "    \"median_ms\": " << std::fixed << std::setprecision(4) << fp8_ms << ",\n";
    os << "    \"scalar_ms\": " << std::setprecision(4) << fp8_sca_ms << ",\n";
    os << "    \"gflops\": " << std::setprecision(2) << fp8_gflops << ",\n";
    os << "    \"speedup_vs_scalar\": " << std::setprecision(2) << fp8_sp << ",\n";
    os << "    \"weight_compression_vs_fp16\": 2.00,\n";
    os << "    \"weight_compression_vs_fp32\": 4.00,\n";
    os << "    \"max_abs_err_vs_fp64\": " << std::scientific << std::setprecision(6) << vr_fp8.max_abs_err << ",\n";
    os << "    \"rel_l2_vs_fp64\": " << std::setprecision(6) << fp8_rl2 << ",\n";
    os << "    \"verified\": " << (fp8_ok ? "true" : "false") << "\n";
    os << "  }\n";
    os << "}\n";
    os.close();

    std::cout << "[v25.0.0] v61 MLA (H=8,S=512,dh=64,dc=64): " << std::fixed << std::setprecision(2)
              << mla_gflops << " GF/s (" << mla_sp << "x vs scalar, " << mla_kv_comp << "x KV cut, err="
              << std::scientific << std::setprecision(2) << vr_mla.max_abs_err << ")\n";
    std::cout << "[v25.0.0] v62 FP8 SwiGLU (M=32,N=2048,K=1024): " << std::fixed << std::setprecision(2)
              << fp8_gflops << " GF/s (" << fp8_sp << "x vs scalar, 2.0x vs FP16 / 4.0x vs FP32, err="
              << std::scientific << std::setprecision(2) << vr_fp8.max_abs_err << ", rel_L2=" << fp8_rl2 << ")\n";
    return (mla_ok && fp8_ok) ? 0 : 1;
}
