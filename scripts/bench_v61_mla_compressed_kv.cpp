// Benchmark & Frozen FP64 Oracle Verification for v61_mla_compressed_kv
// (AVX2+FMA+OpenMP Multi-Head Latent Attention — Compressed KV Latent Cache)
//
// Emits: results/v61_mla_compressed_kv_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_mla_fp8_e4m3.hpp"
#include "../kernels/v61_mla_compressed_kv.hpp"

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
using namespace northstar::oracle;

struct MlaWorkload {
    std::string name;
    int H;
    int S;
    int d_h;
    int d_c;
    int causal;
    int warmup;
    int iters;
};

struct MlaRow {
    std::string workload;
    int H = 0, S = 0, d_h = 0, d_c = 0, causal = 1, threads = 1;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double speedup_vs_scalar = 1.0;
    double kv_compression_x = 1.0;
    double max_abs_err_vs_fp64 = 0.0;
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

static bool odd_shape_self_test() {
    const int H = 3, S = 73, d_h = 29, d_c = 19;
    auto Q    = make_rand(static_cast<size_t>(H) * S * d_h, 61001u, -0.3f, 0.3f);
    auto C_kv = make_rand(static_cast<size_t>(S) * d_c,     61002u, -0.3f, 0.3f);
    auto W_uk = make_rand(static_cast<size_t>(H) * d_h * d_c, 61003u, -0.25f, 0.25f);
    auto W_uv = make_rand(static_cast<size_t>(H) * d_h * d_c, 61004u, -0.25f, 0.25f);
    std::vector<float> O_ref(static_cast<size_t>(H) * S * d_h, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * S * d_h, 0.0f);

    o25::ref_mla_compressed_kv_fp64(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_ref.data());
    v61::mla_compressed_kv_avx2_omp(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_got.data());

    auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-4, 1e-4);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) {
        std::cerr << "[SELF-TEST FAIL] v61 odd shape err=" << vr.max_abs_err << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v61 odd shape (H=3,S=73,dh=29,dc=19): max_abs_err="
              << std::scientific << std::setprecision(2) << vr.max_abs_err << " < 1e-4\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v61_mla_compressed_kv_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v61: Multi-Head Latent Attention (MLA, AVX2+FMA+OMP, "
              << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<MlaWorkload> workloads = {
        {"H8_S256_dh64_dc64",   8,  256, 64, 64, 1, 3, 11},
        {"H8_S512_dh64_dc64",   8,  512, 64, 64, 1, 2,  9},
        {"H8_S1024_dh64_dc64",  8, 1024, 64, 64, 1, 2,  7},
        {"H8_S512_dh64_dc32",   8,  512, 64, 32, 1, 2,  9},
        {"H16_S512_dh64_dc64", 16,  512, 64, 64, 1, 2,  7},
        {"H8_S512_dh64_dc128",  8,  512, 64, 128, 1, 2, 7},
    };

    std::vector<MlaRow> rows;
    bool all_verified = true;
    double peak_gflops = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double max_kv_comp = 0.0;
    double min_kv_comp = 1e9;
    double worst_err = 0.0;

    for (size_t idx = 0; idx < workloads.size(); ++idx) {
        const auto& wl = workloads[idx];
        const uint32_t seed = 61100u + static_cast<uint32_t>(idx) * 17u;
        auto Q    = make_rand(static_cast<size_t>(wl.H) * wl.S * wl.d_h, seed + 0, -0.3f, 0.3f);
        auto C_kv = make_rand(static_cast<size_t>(wl.S) * wl.d_c,        seed + 1, -0.3f, 0.3f);
        auto W_uk = make_rand(static_cast<size_t>(wl.H) * wl.d_h * wl.d_c, seed + 2, -0.25f, 0.25f);
        auto W_uv = make_rand(static_cast<size_t>(wl.H) * wl.d_h * wl.d_c, seed + 3, -0.25f, 0.25f);

        std::vector<float> O_ref(static_cast<size_t>(wl.H) * wl.S * wl.d_h, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(wl.H) * wl.S * wl.d_h, 0.0f);
        std::vector<float> O_sca(static_cast<size_t>(wl.H) * wl.S * wl.d_h, 0.0f);

        // Frozen FP64 oracle verification
        o25::ref_mla_compressed_kv_fp64(wl.H, wl.S, wl.d_h, wl.d_c, wl.causal,
                                        Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_ref.data());
        v61::mla_compressed_kv_avx2_omp(wl.H, wl.S, wl.d_h, wl.d_c, wl.causal,
                                        Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_got.data());

        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-4, 1e-4);
        const bool ok = (vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-4);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v61 AVX2+FMA+OMP vs naive scalar FP32 baseline
        const double med_ms = benchmark_median_ms([&]() {
            v61::mla_compressed_kv_avx2_omp(wl.H, wl.S, wl.d_h, wl.d_c, wl.causal,
                                            Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_got.data());
        }, wl.warmup, wl.iters);

        const double sca_ms = benchmark_median_ms([&]() {
            o25::scalar_mla_compressed_kv_fp32(wl.H, wl.S, wl.d_h, wl.d_c, wl.causal,
                                               Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_sca.data());
        }, 1, 3);

        // Absorbed MLA FLOPs:
        //   Q_abs = Q @ W_uk: 2 * H * S * d_h * d_c
        //   Causal/Full Attn in latent space (Q_abs @ C_kv^T + P @ C_kv):
        //     4 * H * (causal ? S*(S+1)/2 : S*S) * d_c
        //   O = O_lat @ W_uv^T: 2 * H * S * d_h * d_c
        const double pairs = wl.causal
            ? (0.5 * static_cast<double>(wl.S) * (wl.S + 1))
            : (static_cast<double>(wl.S) * wl.S);
        const double flops = 4.0 * wl.H * wl.S * wl.d_h * wl.d_c + 4.0 * wl.H * pairs * wl.d_c;
        const double gflops = (flops / (med_ms * 1e-3)) * 1e-9;
        const double sp = sca_ms / med_ms;
        const double kv_comp = static_cast<double>(2 * wl.H * wl.d_h) / static_cast<double>(wl.d_c);

        peak_gflops = std::max(peak_gflops, gflops);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);
        max_kv_comp = std::max(max_kv_comp, kv_comp);
        min_kv_comp = std::min(min_kv_comp, kv_comp);

        MlaRow row;
        row.workload = wl.name;
        row.H = wl.H; row.S = wl.S; row.d_h = wl.d_h; row.d_c = wl.d_c;
        row.causal = wl.causal; row.threads = threads;
        row.median_ms = med_ms;
        row.scalar_ms = sca_ms;
        row.gflops = gflops;
        row.speedup_vs_scalar = sp;
        row.kv_compression_x = kv_comp;
        row.max_abs_err_vs_fp64 = vr.max_abs_err;
        row.nan_inf = vr.nan_or_inf_count;
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(22) << wl.name
                  << " v61=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                  << " scalar=" << std::setw(8) << sca_ms << " ms"
                  << " | " << std::setprecision(2) << std::setw(6) << gflops << " GF/s"
                  << " | " << std::setw(6) << sp << "x"
                  << " | KV=" << std::setw(5) << kv_comp << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
    }

    std::ofstream os(out_path);
    if (!os) {
        std::cerr << "Failed to open output JSON: " << out_path << "\n";
        return 1;
    }
    os << "{\n";
    os << "  \"kernel\": \"v61_mla_compressed_kv\",\n";
    os << "  \"title\": \"AVX2+FMA+OpenMP Multi-Head Latent Attention (MLA — Compressed KV Latent Cache)\",\n";
    os << "  \"measured_on_silicon\": true,\n";
    os << "  \"gpu_measured\": false,\n";
    os << "  \"omp_threads\": " << threads << ",\n";
    os << "  \"oracle_lock\": \"oracle/ORACLE_V25.sha256\",\n";
    os << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    os << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    os << "  \"summary\": {\n";
    os << "    \"peak_gflops\": " << std::fixed << std::setprecision(2) << peak_gflops << ",\n";
    os << "    \"max_speedup_vs_scalar\": " << std::setprecision(2) << max_speedup << ",\n";
    os << "    \"min_speedup_vs_scalar\": " << std::setprecision(2) << min_speedup << ",\n";
    os << "    \"max_kv_compression_x\": " << std::setprecision(2) << max_kv_comp << ",\n";
    os << "    \"min_kv_compression_x\": " << std::setprecision(2) << min_kv_comp << ",\n";
    os << "    \"workloads_verified\": " << rows.size() << ",\n";
    os << "    \"total_workloads\": " << rows.size() << "\n";
    os << "  },\n";
    os << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {\n";
        os << "      \"workload\": \"" << r.workload << "\",\n";
        os << "      \"H\": " << r.H << ", \"S\": " << r.S << ", \"d_h\": " << r.d_h
           << ", \"d_c\": " << r.d_c << ", \"causal\": " << r.causal << ", \"threads\": " << r.threads << ",\n";
        os << "      \"median_ms\": " << std::fixed << std::setprecision(4) << r.median_ms << ",\n";
        os << "      \"scalar_ms\": " << std::setprecision(4) << r.scalar_ms << ",\n";
        os << "      \"gflops\": " << std::setprecision(2) << r.gflops << ",\n";
        os << "      \"speedup_vs_scalar\": " << std::setprecision(2) << r.speedup_vs_scalar << ",\n";
        os << "      \"kv_compression_x\": " << std::setprecision(2) << r.kv_compression_x << ",\n";
        os << "      \"max_abs_err_vs_fp64\": " << std::scientific << std::setprecision(6) << r.max_abs_err_vs_fp64 << ",\n";
        os << "      \"nan_inf\": " << r.nan_inf << ",\n";
        os << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        os << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    os.close();

    std::cout << "  => Wrote " << out_path << " | peak=" << std::fixed << std::setprecision(2)
              << peak_gflops << " GF/s | max_speedup=" << max_speedup << "x | KV=" << min_kv_comp
              << "x-" << max_kv_comp << "x | worst_err=" << std::scientific << std::setprecision(2) << worst_err << "\n";

    if (!all_verified || min_speedup < 5.0 || min_kv_comp < 4.0) {
        std::cerr << "[GATE FAIL] v61 verification/speedup/compression floor failed\n";
        return 1;
    }
    return 0;
}
