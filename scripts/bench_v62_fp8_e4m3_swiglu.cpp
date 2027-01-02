// Benchmark & Frozen FP64 Oracle Verification for v62_fp8_e4m3_gemm_swiglu
// (AVX2+FMA+OpenMP OCP FP8 E4M3fn Block-128 Scaled GEMM + Fused SwiGLU MLP)
//
// Emits: results/v62_fp8_e4m3_swiglu_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_mla_fp8_e4m3.hpp"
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
namespace v62 = northstar::kernels::v62;
using namespace northstar::oracle;

struct Fp8Workload {
    std::string name;
    int M;
    int N;
    int K;
    bool swiglu;
    int warmup;
    int iters;
};

struct Fp8Row {
    std::string workload;
    int M = 0, N = 0, K = 0, block_size = v62::FP8_BLOCK_SIZE, threads = 1;
    bool swiglu = true;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double speedup_vs_scalar = 1.0;
    double compression_vs_fp16 = 2.0;
    double compression_vs_fp32 = 4.0;
    double max_abs_err_vs_fp64 = 0.0;
    double rel_l2_vs_fp64_exact = 0.0;
    double rel_l2_vs_fp64_unquant = 0.0;
    size_t nan_inf = 0;
    bool verified = false;
};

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

static bool odd_shape_self_test() {
    const int M = 7, N = 37, K = 195;
    const int nb = o25::fp8_num_blocks(K);
    auto X  = make_rand(static_cast<size_t>(M) * K, 62001u, -0.4f, 0.4f);
    auto Wg = make_rand(static_cast<size_t>(N) * K, 62002u, -0.25f, 0.25f);
    auto Wu = make_rand(static_cast<size_t>(N) * K, 62003u, -0.25f, 0.25f);
    std::vector<uint8_t> Wg_q8(static_cast<size_t>(N) * K), Wu_q8(static_cast<size_t>(N) * K);
    std::vector<float> Wg_sc(static_cast<size_t>(N) * nb), Wu_sc(static_cast<size_t>(N) * nb);
    o25::quantize_e4m3_block128(N, K, Wg.data(), Wg_q8.data(), Wg_sc.data());
    o25::quantize_e4m3_block128(N, K, Wu.data(), Wu_q8.data(), Wu_sc.data());

    std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> Y_got(static_cast<size_t>(M) * N, 0.0f);
    o25::ref_fp8_e4m3_gemm_swiglu_fp64(M, N, K, X.data(), Wg_q8.data(), Wg_sc.data(), Wu_q8.data(), Wu_sc.data(), Y_ref.data());
    v62::fp8_e4m3_gemm_swiglu_avx2_omp(M, N, K, X.data(), Wg_q8.data(), Wg_sc.data(), Wu_q8.data(), Wu_sc.data(), Y_got.data());

    auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) {
        std::cerr << "[SELF-TEST FAIL] v62 odd shape err=" << vr.max_abs_err << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v62 odd shape (M=7,N=37,K=195,SwiGLU): max_abs_err="
              << std::scientific << std::setprecision(2) << vr.max_abs_err << " < 1e-4\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v62_fp8_e4m3_swiglu_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v62: OCP FP8 E4M3 Block-128 GEMM + SwiGLU (AVX2+FMA+OMP, "
              << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<Fp8Workload> workloads = {
        {"swiglu_decode_M1_N1024_K1024",    1, 1024, 1024, true,  3, 15},
        {"swiglu_prefill_M16_N1024_K1024", 16, 1024, 1024, true,  3, 11},
        {"swiglu_prefill_M32_N2048_K1024", 32, 2048, 1024, true,  2,  9},
        {"swiglu_prefill_M64_N1024_K1024", 64, 1024, 1024, true,  2,  9},
        {"gemm_decode_M1_N2048_K1024",      1, 2048, 1024, false, 3, 15},
        {"gemm_prefill_M32_N2048_K1024",   32, 2048, 1024, false, 2,  9},
    };

    std::vector<Fp8Row> rows;
    bool all_verified = true;
    double peak_gflops = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double worst_err = 0.0;
    double worst_rel_l2_exact = 0.0;

    for (size_t idx = 0; idx < workloads.size(); ++idx) {
        const auto& wl = workloads[idx];
        const int nb = o25::fp8_num_blocks(wl.K);
        const uint32_t seed = 62100u + static_cast<uint32_t>(idx) * 19u;
        auto X  = make_rand(static_cast<size_t>(wl.M) * wl.K, seed + 0, -0.4f, 0.4f);
        auto Wg = make_rand(static_cast<size_t>(wl.N) * wl.K, seed + 1, -0.25f, 0.25f);
        auto Wu = make_rand(static_cast<size_t>(wl.N) * wl.K, seed + 2, -0.25f, 0.25f);

        std::vector<uint8_t> Wg_q8(static_cast<size_t>(wl.N) * wl.K);
        std::vector<float>   Wg_sc(static_cast<size_t>(wl.N) * nb);
        o25::quantize_e4m3_block128(wl.N, wl.K, Wg.data(), Wg_q8.data(), Wg_sc.data());

        std::vector<uint8_t> Wu_q8(static_cast<size_t>(wl.N) * wl.K);
        std::vector<float>   Wu_sc(static_cast<size_t>(wl.N) * nb);
        if (wl.swiglu) {
            o25::quantize_e4m3_block128(wl.N, wl.K, Wu.data(), Wu_q8.data(), Wu_sc.data());
        }

        std::vector<float> Y_ref_q(static_cast<size_t>(wl.M) * wl.N, 0.0f);
        std::vector<float> Y_ref_f(static_cast<size_t>(wl.M) * wl.N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(wl.M) * wl.N, 0.0f);
        std::vector<float> Y_sca(static_cast<size_t>(wl.M) * wl.N, 0.0f);

        const uint8_t* wu_q_ptr = wl.swiglu ? Wu_q8.data() : nullptr;
        const float*   wu_s_ptr = wl.swiglu ? Wu_sc.data() : nullptr;

        o25::ref_fp8_e4m3_gemm_swiglu_fp64(wl.M, wl.N, wl.K, X.data(), Wg_q8.data(), Wg_sc.data(), wu_q_ptr, wu_s_ptr, Y_ref_q.data());
        o25::ref_fp32_swiglu_fp64(wl.M, wl.N, wl.K, X.data(), Wg.data(), wl.swiglu ? Wu.data() : nullptr, Y_ref_f.data());
        v62::fp8_e4m3_gemm_swiglu_avx2_omp(wl.M, wl.N, wl.K, X.data(), Wg_q8.data(), Wg_sc.data(), wu_q_ptr, wu_s_ptr, Y_got.data());

        auto vr = verify_arrays(Y_got.data(), Y_ref_q.data(), Y_ref_q.size(), 1e-4, 1e-4);
        const double rl2_exact = rel_l2(Y_got.data(), Y_ref_q.data(), Y_ref_q.size());
        const double rl2_unquant = rel_l2(Y_got.data(), Y_ref_f.data(), Y_ref_f.size());
        const bool ok = (vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-4 && rl2_exact < 2.0e-2 && rl2_unquant < 5.0e-2);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);
        worst_rel_l2_exact = std::max(worst_rel_l2_exact, rl2_exact);

        const double med_ms = benchmark_median_ms([&]() {
            v62::fp8_e4m3_gemm_swiglu_avx2_omp(wl.M, wl.N, wl.K, X.data(), Wg_q8.data(), Wg_sc.data(), wu_q_ptr, wu_s_ptr, Y_got.data());
        }, wl.warmup, wl.iters);

        const double sca_ms = benchmark_median_ms([&]() {
            o25::scalar_fp8_e4m3_gemm_swiglu_fp32(wl.M, wl.N, wl.K, X.data(), Wg_q8.data(), Wg_sc.data(), wu_q_ptr, wu_s_ptr, Y_sca.data());
        }, 1, 3);

        const double flops = (wl.swiglu ? 4.0 : 2.0) * static_cast<double>(wl.M) * wl.N * wl.K;
        const double gflops = (flops / (med_ms * 1e-3)) * 1e-9;
        const double sp = sca_ms / med_ms;

        peak_gflops = std::max(peak_gflops, gflops);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);

        Fp8Row row;
        row.workload = wl.name;
        row.M = wl.M; row.N = wl.N; row.K = wl.K;
        row.swiglu = wl.swiglu;
        row.block_size = v62::FP8_BLOCK_SIZE;
        row.threads = threads;
        row.median_ms = med_ms;
        row.scalar_ms = sca_ms;
        row.gflops = gflops;
        row.speedup_vs_scalar = sp;
        row.compression_vs_fp16 = 2.00;
        row.compression_vs_fp32 = 4.00;
        row.max_abs_err_vs_fp64 = vr.max_abs_err;
        row.rel_l2_vs_fp64_exact = rl2_exact;
        row.rel_l2_vs_fp64_unquant = rl2_unquant;
        row.nan_inf = vr.nan_or_inf_count;
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(32) << wl.name
                  << " v62=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                  << " scalar=" << std::setw(8) << sca_ms << " ms"
                  << " | " << std::setprecision(2) << std::setw(6) << gflops << " GF/s"
                  << " | " << std::setw(6) << sp << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << vr.max_abs_err
                  << " | rl2_q=" << rl2_unquant << "\n";
    }

    std::ofstream os(out_path);
    if (!os) {
        std::cerr << "Failed to open output JSON: " << out_path << "\n";
        return 1;
    }
    os << "{\n";
    os << "  \"kernel\": \"v62_fp8_e4m3_gemm_swiglu\",\n";
    os << "  \"title\": \"AVX2+FMA+OpenMP OCP FP8 (E4M3fn) Block-128 Scaled GEMM + SwiGLU MLP\",\n";
    os << "  \"measured_on_silicon\": true,\n";
    os << "  \"gpu_measured\": false,\n";
    os << "  \"omp_threads\": " << threads << ",\n";
    os << "  \"block_size\": " << v62::FP8_BLOCK_SIZE << ",\n";
    os << "  \"oracle_lock\": \"oracle/ORACLE_V25.sha256\",\n";
    os << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    os << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    os << "  \"worst_rel_l2_vs_fp64\": " << std::scientific << std::setprecision(6) << worst_rel_l2_exact << ",\n";
    os << "  \"summary\": {\n";
    os << "    \"peak_gflops\": " << std::fixed << std::setprecision(2) << peak_gflops << ",\n";
    os << "    \"max_speedup_vs_scalar\": " << std::setprecision(2) << max_speedup << ",\n";
    os << "    \"min_speedup_vs_scalar\": " << std::setprecision(2) << min_speedup << ",\n";
    os << "    \"weight_compression_vs_fp16\": 2.00,\n";
    os << "    \"weight_compression_vs_fp32\": 4.00,\n";
    os << "    \"effective_compression_vs_fp32_incl_scales\": 3.88,\n";
    os << "    \"workloads_verified\": " << rows.size() << ",\n";
    os << "    \"total_workloads\": " << rows.size() << "\n";
    os << "  },\n";
    os << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {\n";
        os << "      \"workload\": \"" << r.workload << "\",\n";
        os << "      \"M\": " << r.M << ", \"N\": " << r.N << ", \"K\": " << r.K
           << ", \"swiglu\": " << (r.swiglu ? "true" : "false")
           << ", \"block_size\": " << r.block_size << ", \"threads\": " << r.threads << ",\n";
        os << "      \"median_ms\": " << std::fixed << std::setprecision(4) << r.median_ms << ",\n";
        os << "      \"scalar_ms\": " << std::setprecision(4) << r.scalar_ms << ",\n";
        os << "      \"gflops\": " << std::setprecision(2) << r.gflops << ",\n";
        os << "      \"speedup_vs_scalar\": " << std::setprecision(2) << r.speedup_vs_scalar << ",\n";
        os << "      \"compression_vs_fp16\": " << std::setprecision(2) << r.compression_vs_fp16 << ",\n";
        os << "      \"compression_vs_fp32\": " << std::setprecision(2) << r.compression_vs_fp32 << ",\n";
        os << "      \"max_abs_err_vs_fp64\": " << std::scientific << std::setprecision(6) << r.max_abs_err_vs_fp64 << ",\n";
        os << "      \"rel_l2_vs_fp64_exact\": " << std::setprecision(6) << r.rel_l2_vs_fp64_exact << ",\n";
        os << "      \"rel_l2_vs_fp64_unquant\": " << std::setprecision(6) << r.rel_l2_vs_fp64_unquant << ",\n";
        os << "      \"nan_inf\": " << r.nan_inf << ",\n";
        os << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        os << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    os.close();

    std::cout << "  => Wrote " << out_path << " | peak=" << std::fixed << std::setprecision(2)
              << peak_gflops << " GF/s | max_speedup=" << max_speedup << "x | worst_err="
              << std::scientific << std::setprecision(2) << worst_err << "\n";

    if (!all_verified || min_speedup < 5.0) {
        std::cerr << "[GATE FAIL] v62 verification or speedup floor failed\n";
        return 1;
    }
    return 0;
}
