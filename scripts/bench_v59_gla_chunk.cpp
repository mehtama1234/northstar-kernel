// Benchmark & Frozen FP64 Oracle Verification for v59_gla_chunk_attn
// (AVX2+FMA+OpenMP Chunked Gated Linear Attention / GLA, Q=64)
//
// Emits: results/v59_gla_chunk_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_gla_paged_kv4.hpp"
#include "../kernels/v59_gla_chunk_attn.hpp"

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

namespace o24 = northstar::oracle::v24;
namespace v59 = northstar::kernels::v59;
using namespace northstar::oracle;

struct GlaWorkload {
    std::string name;
    int H;
    int L;
    int D_k;
    int D_v;
    int warmup;
    int iters;
};

struct GlaRow {
    std::string workload;
    int H = 0, L = 0, D_k = 0, D_v = 0, Q = v59::GLA_CHUNK_Q, threads = 1;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double tokens_per_sec = 0.0;
    double speedup_vs_scalar = 1.0;
    double max_abs_err_o = 0.0;
    double max_abs_err_state = 0.0;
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
    // Odd H=3, L=137 (non-multiple of Q=64), D_k=29, D_v=35 with non-zero S_init and exact g=0 reset
    const int H = 3, L = 137, D_k = 29, D_v = 35;
    auto Q      = make_rand(static_cast<size_t>(H) * L * D_k, 59001u, -0.25f, 0.25f);
    auto K      = make_rand(static_cast<size_t>(H) * L * D_k, 59002u, -0.25f, 0.25f);
    auto V      = make_rand(static_cast<size_t>(H) * L * D_v, 59003u, -0.35f, 0.35f);
    auto G      = make_rand(static_cast<size_t>(H) * L * D_k, 59004u,  0.85f, 0.98f);
    auto S_init = make_rand(static_cast<size_t>(H) * D_k * D_v, 59005u, -0.2f, 0.2f);
    // Inject exact g = 0.0 reset mid-chunk to verify zero-decay fallback stability
    G[(static_cast<size_t>(1) * L + 71) * D_k + 5] = 0.0f;

    std::vector<float> O_ref(static_cast<size_t>(H) * L * D_v, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * L * D_v, 0.0f);
    std::vector<float> sf_ref(static_cast<size_t>(H) * D_k * D_v, 0.0f);
    std::vector<float> sf_got(static_cast<size_t>(H) * D_k * D_v, 0.0f);

    o24::ref_gla_fp64(H, L, D_k, D_v, Q.data(), K.data(), V.data(), G.data(), S_init.data(), O_ref.data(), sf_ref.data());
    v59::gla_chunk_attn_fp32_avx2_omp(H, L, D_k, D_v, Q.data(), K.data(), V.data(), G.data(), S_init.data(), O_got.data(), sf_got.data());

    auto vr_o = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
    auto vr_s = verify_arrays(sf_got.data(), sf_ref.data(), sf_ref.size(), 1e-5, 1e-5);
    const double worst = std::max(vr_o.max_abs_err, vr_s.max_abs_err);
    if (vr_o.nan_or_inf_count != 0 || vr_s.nan_or_inf_count != 0 || worst >= 1e-5) {
        std::cerr << "[SELF-TEST FAIL] v59 odd shape err_o=" << vr_o.max_abs_err
                  << " err_s=" << vr_s.max_abs_err << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v59 odd shape (H=3,L=137,Dk=29,Dv=35,S_init+g=0): max_abs_err="
              << std::scientific << std::setprecision(2) << worst << " < 1e-5\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v59_gla_chunk_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v59: Chunked Gated Linear Attention (GLA, Q=" << v59::GLA_CHUNK_Q
              << ", AVX2+FMA+OMP, " << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<GlaWorkload> workloads = {
        {"H8_L512_Dk64_Dv64",    8,  512, 64, 64, 3, 15},
        {"H8_L1024_Dk64_Dv64",   8, 1024, 64, 64, 3, 13},
        {"H8_L2048_Dk64_Dv64",   8, 2048, 64, 64, 2, 11},
        {"H8_L4096_Dk64_Dv64",   8, 4096, 64, 64, 2,  9},
        {"H16_L512_Dk64_Dv64",  16,  512, 64, 64, 3, 13},
        {"H16_L1024_Dk64_Dv64", 16, 1024, 64, 64, 2, 11},
        {"H16_L2048_Dk64_Dv64", 16, 2048, 64, 64, 2,  9},
        {"H16_L4096_Dk64_Dv64", 16, 4096, 64, 64, 1,  7},
    };

    std::vector<GlaRow> rows;
    rows.reserve(workloads.size());

    double peak_gflops = 0.0;
    double peak_tok_s = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double worst_err = 0.0;
    bool all_verified = true;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& wl = workloads[wi];
        const uint32_t seed = 59100u + static_cast<uint32_t>(wi) * 23u;
        auto Q = make_rand(static_cast<size_t>(wl.H) * wl.L * wl.D_k, seed + 1u, -0.15f, 0.15f);
        auto K = make_rand(static_cast<size_t>(wl.H) * wl.L * wl.D_k, seed + 2u, -0.15f, 0.15f);
        auto V = make_rand(static_cast<size_t>(wl.H) * wl.L * wl.D_v, seed + 3u, -0.30f, 0.30f);
        auto G = make_rand(static_cast<size_t>(wl.H) * wl.L * wl.D_k, seed + 4u,  0.88f, 0.98f);

        std::vector<float> O_ref(static_cast<size_t>(wl.H) * wl.L * wl.D_v, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(wl.H) * wl.L * wl.D_v, 0.0f);
        std::vector<float> O_sca(static_cast<size_t>(wl.H) * wl.L * wl.D_v, 0.0f);
        std::vector<float> sf_ref(static_cast<size_t>(wl.H) * wl.D_k * wl.D_v, 0.0f);
        std::vector<float> sf_got(static_cast<size_t>(wl.H) * wl.D_k * wl.D_v, 0.0f);
        std::vector<float> sf_sca(static_cast<size_t>(wl.H) * wl.D_k * wl.D_v, 0.0f);

        // Frozen FP64 oracle verification
        o24::ref_gla_fp64(wl.H, wl.L, wl.D_k, wl.D_v, Q.data(), K.data(), V.data(), G.data(), nullptr, O_ref.data(), sf_ref.data());
        v59::gla_chunk_attn_fp32_avx2_omp(wl.H, wl.L, wl.D_k, wl.D_v, Q.data(), K.data(), V.data(), G.data(), nullptr, O_got.data(), sf_got.data());

        auto vr_o = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        auto vr_s = verify_arrays(sf_got.data(), sf_ref.data(), sf_ref.size(), 1e-5, 1e-5);
        const double err = std::max(vr_o.max_abs_err, vr_s.max_abs_err);
        const size_t nans = vr_o.nan_or_inf_count + vr_s.nan_or_inf_count;
        const bool ok = (nans == 0 && err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, err);

        // Benchmark v59 Chunked GLA
        const double med_ms = benchmark_median_ms([&]() {
            v59::gla_chunk_attn_fp32_avx2_omp(
                wl.H, wl.L, wl.D_k, wl.D_v, Q.data(), K.data(), V.data(), G.data(), nullptr, O_got.data(), sf_got.data()
            );
        }, wl.warmup, wl.iters);

        // Benchmark naive scalar sequential GLA recurrence
        const int scalar_iters = (wl.H * wl.L >= 32768) ? 3 : 5;
        const double sca_ms = benchmark_median_ms([&]() {
            o24::ref_gla_scalar_fp32(
                wl.H, wl.L, wl.D_k, wl.D_v, Q.data(), K.data(), V.data(), G.data(), nullptr, O_sca.data(), sf_sca.data()
            );
        }, 1, scalar_iters);

        // Equivalent sequential recurrence FLOPs: 4 * H * L * D_k * D_v
        const double flops = 4.0 * static_cast<double>(wl.H) * wl.L * wl.D_k * wl.D_v;
        const double gflops = (flops / (med_ms * 1e-3)) / 1e9;
        const double tok_s = static_cast<double>(wl.L) / (med_ms * 1e-3);
        const double sp = sca_ms / med_ms;

        peak_gflops = std::max(peak_gflops, gflops);
        peak_tok_s = std::max(peak_tok_s, tok_s);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);

        GlaRow row;
        row.workload = wl.name;
        row.H = wl.H; row.L = wl.L; row.D_k = wl.D_k; row.D_v = wl.D_v;
        row.Q = v59::GLA_CHUNK_Q; row.threads = threads;
        row.median_ms = med_ms;
        row.scalar_ms = sca_ms;
        row.gflops = gflops;
        row.tokens_per_sec = tok_s;
        row.speedup_vs_scalar = sp;
        row.max_abs_err_o = vr_o.max_abs_err;
        row.max_abs_err_state = vr_s.max_abs_err;
        row.max_abs_err_vs_fp64 = err;
        row.nan_inf = nans;
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(22) << wl.name
                  << " v59=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                  << " scalar=" << std::setw(8) << sca_ms << " ms"
                  << " | " << std::setprecision(2) << std::setw(6) << gflops << " GF/s"
                  << " | " << std::setw(6) << sp << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << err << "\n";
    }

    // Write leaderboard JSON
    std::ofstream os(out_path);
    if (!os) {
        std::cerr << "Failed to open output JSON: " << out_path << "\n";
        return 1;
    }
    os << "{\n";
    os << "  \"kernel\": \"v59_gla_chunk_attn\",\n";
    os << "  \"title\": \"AVX2+FMA+OpenMP Chunked Gated Linear Attention (GLA / RetNet, Q=64)\",\n";
    os << "  \"measured_on_silicon\": true,\n";
    os << "  \"gpu_measured\": false,\n";
    os << "  \"omp_threads\": " << threads << ",\n";
    os << "  \"chunk_size_Q\": " << v59::GLA_CHUNK_Q << ",\n";
    os << "  \"oracle_lock\": \"oracle/ORACLE_V24.sha256\",\n";
    os << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    os << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    os << "  \"summary\": {\n";
    os << "    \"peak_gflops\": " << std::fixed << std::setprecision(2) << peak_gflops << ",\n";
    os << "    \"peak_tokens_per_sec\": " << std::setprecision(1) << peak_tok_s << ",\n";
    os << "    \"max_speedup_vs_scalar\": " << std::setprecision(2) << max_speedup << ",\n";
    os << "    \"min_speedup_vs_scalar\": " << std::setprecision(2) << min_speedup << ",\n";
    os << "    \"workloads_verified\": " << rows.size() << ",\n";
    os << "    \"total_workloads\": " << rows.size() << "\n";
    os << "  },\n";
    os << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {\n";
        os << "      \"workload\": \"" << r.workload << "\",\n";
        os << "      \"H\": " << r.H << ", \"L\": " << r.L << ", \"D_k\": " << r.D_k << ", \"D_v\": " << r.D_v
           << ", \"Q\": " << r.Q << ", \"threads\": " << r.threads << ",\n";
        os << "      \"median_ms\": " << std::fixed << std::setprecision(4) << r.median_ms << ",\n";
        os << "      \"scalar_ms\": " << std::setprecision(4) << r.scalar_ms << ",\n";
        os << "      \"gflops\": " << std::setprecision(2) << r.gflops << ",\n";
        os << "      \"tokens_per_sec\": " << std::setprecision(1) << r.tokens_per_sec << ",\n";
        os << "      \"speedup_vs_scalar\": " << std::setprecision(2) << r.speedup_vs_scalar << ",\n";
        os << "      \"max_abs_err_o\": " << std::scientific << std::setprecision(6) << r.max_abs_err_o << ",\n";
        os << "      \"max_abs_err_state\": " << std::setprecision(6) << r.max_abs_err_state << ",\n";
        os << "      \"max_abs_err_vs_fp64\": " << std::setprecision(6) << r.max_abs_err_vs_fp64 << ",\n";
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

    // Conservative floor against cloud-VM jitter
    if (!all_verified || min_speedup < 5.0) {
        std::cerr << "[GATE FAIL] v59 verification or speedup floor failed (all_verified="
                  << all_verified << ", min_speedup=" << min_speedup << ")\n";
        return 1;
    }
    return 0;
}
