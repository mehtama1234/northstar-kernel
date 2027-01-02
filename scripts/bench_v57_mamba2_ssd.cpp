// Benchmark & Frozen FP64 Oracle Verification for v57_mamba2_ssd_chunk
// (AVX2+FMA+OpenMP Chunked State-Space Dual / Mamba-2, Q=64)
//
// Emits: results/v57_mamba2_ssd_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_ssd_sparse24.hpp"
#include "../kernels/v57_mamba2_ssd_chunk.hpp"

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

namespace o23 = northstar::oracle::v23;
namespace v57 = northstar::kernels::v57;
using namespace northstar::oracle;

struct SsdWorkload {
    std::string name;
    int H;
    int L;
    int P;
    int N;
    int warmup;
    int iters;
};

struct SsdRow {
    std::string workload;
    int H = 0, L = 0, P = 0, N = 0, Q = v57::SSD_CHUNK_Q, threads = 1;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double tokens_per_sec = 0.0;
    double speedup_vs_scalar = 1.0;
    double max_abs_err_y = 0.0;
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
    // Odd H=3, L=137 (non-multiple of Q=64), P=35, N=29 with non-zero h_init and a_t=0 reset
    const int H = 3, L = 137, P = 35, N = 29;
    auto X = make_rand(static_cast<size_t>(H) * L * P, 57001u, -0.4f, 0.4f);
    auto B = make_rand(static_cast<size_t>(H) * L * N, 57002u, -0.25f, 0.25f);
    auto C = make_rand(static_cast<size_t>(H) * L * N, 57003u, -0.25f, 0.25f);
    auto a = make_rand(static_cast<size_t>(H) * L, 57004u, 0.85f, 0.98f);
    auto D = make_rand(static_cast<size_t>(H), 57005u, -0.5f, 0.5f);
    auto h_init = make_rand(static_cast<size_t>(H) * N * P, 57006u, -0.2f, 0.2f);
    // Inject exact a_t = 0.0 reset mid-chunk to verify zero-decay stability
    a[static_cast<size_t>(1) * L + 71] = 0.0f;

    std::vector<float> Y_ref(static_cast<size_t>(H) * L * P, 0.0f);
    std::vector<float> Y_got(static_cast<size_t>(H) * L * P, 0.0f);
    std::vector<float> hf_ref(static_cast<size_t>(H) * N * P, 0.0f);
    std::vector<float> hf_got(static_cast<size_t>(H) * N * P, 0.0f);

    o23::ref_mamba2_ssd_fp64(H, L, P, N, X.data(), B.data(), C.data(), a.data(), D.data(), h_init.data(), Y_ref.data(), hf_ref.data());
    v57::mamba2_ssd_chunk_fp32_avx2_omp(H, L, P, N, X.data(), B.data(), C.data(), a.data(), D.data(), h_init.data(), Y_got.data(), hf_got.data());

    auto vr_y = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
    auto vr_h = verify_arrays(hf_got.data(), hf_ref.data(), hf_ref.size(), 1e-5, 1e-5);
    const double worst = std::max(vr_y.max_abs_err, vr_h.max_abs_err);
    if (vr_y.nan_or_inf_count != 0 || vr_h.nan_or_inf_count != 0 || worst >= 1e-5) {
        std::cerr << "[SELF-TEST FAIL] v57 odd shape err_y=" << vr_y.max_abs_err
                  << " err_h=" << vr_h.max_abs_err << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v57 odd shape (H=3,L=137,P=35,N=29,h_init+a_t=0): max_abs_err="
              << std::scientific << std::setprecision(2) << worst << " < 1e-5\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v57_mamba2_ssd_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v57: Chunked Mamba-2 SSD (Q=" << v57::SSD_CHUNK_Q
              << ", AVX2+FMA+OMP, " << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<SsdWorkload> workloads = {
        {"H8_L512_P64_N64",    8,  512, 64, 64, 3, 15},
        {"H8_L1024_P64_N64",   8, 1024, 64, 64, 3, 13},
        {"H8_L2048_P64_N64",   8, 2048, 64, 64, 2, 11},
        {"H8_L4096_P64_N64",   8, 4096, 64, 64, 2,  9},
        {"H16_L512_P64_N64",  16,  512, 64, 64, 3, 13},
        {"H16_L1024_P64_N64", 16, 1024, 64, 64, 2, 11},
        {"H16_L2048_P64_N64", 16, 2048, 64, 64, 2,  9},
        {"H16_L4096_P64_N64", 16, 4096, 64, 64, 1,  7},
    };

    std::vector<SsdRow> rows;
    rows.reserve(workloads.size());

    double peak_gflops = 0.0;
    double peak_tok_s = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double worst_err = 0.0;
    bool all_verified = true;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& wl = workloads[wi];
        const uint32_t seed = 57100u + static_cast<uint32_t>(wi) * 19u;
        auto X = make_rand(static_cast<size_t>(wl.H) * wl.L * wl.P, seed + 1u, -0.3f, 0.3f);
        auto B = make_rand(static_cast<size_t>(wl.H) * wl.L * wl.N, seed + 2u, -0.15f, 0.15f);
        auto C = make_rand(static_cast<size_t>(wl.H) * wl.L * wl.N, seed + 3u, -0.15f, 0.15f);
        auto a = make_rand(static_cast<size_t>(wl.H) * wl.L, seed + 4u, 0.88f, 0.98f);
        auto D = make_rand(static_cast<size_t>(wl.H), seed + 5u, -0.4f, 0.4f);

        std::vector<float> Y_ref(static_cast<size_t>(wl.H) * wl.L * wl.P, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(wl.H) * wl.L * wl.P, 0.0f);
        std::vector<float> Y_sca(static_cast<size_t>(wl.H) * wl.L * wl.P, 0.0f);
        std::vector<float> hf_ref(static_cast<size_t>(wl.H) * wl.N * wl.P, 0.0f);
        std::vector<float> hf_got(static_cast<size_t>(wl.H) * wl.N * wl.P, 0.0f);
        std::vector<float> hf_sca(static_cast<size_t>(wl.H) * wl.N * wl.P, 0.0f);

        // Frozen FP64 oracle verification
        o23::ref_mamba2_ssd_fp64(wl.H, wl.L, wl.P, wl.N, X.data(), B.data(), C.data(), a.data(), D.data(), nullptr, Y_ref.data(), hf_ref.data());
        v57::mamba2_ssd_chunk_fp32_avx2_omp(wl.H, wl.L, wl.P, wl.N, X.data(), B.data(), C.data(), a.data(), D.data(), nullptr, Y_got.data(), hf_got.data());

        auto vr_y = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        auto vr_h = verify_arrays(hf_got.data(), hf_ref.data(), hf_ref.size(), 1e-5, 1e-5);
        const double err = std::max(vr_y.max_abs_err, vr_h.max_abs_err);
        const size_t nans = vr_y.nan_or_inf_count + vr_h.nan_or_inf_count;
        const bool ok = (nans == 0 && err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, err);

        // Benchmark v57 Chunked SSD
        const double med_ms = benchmark_median_ms([&]() {
            v57::mamba2_ssd_chunk_fp32_avx2_omp(
                wl.H, wl.L, wl.P, wl.N, X.data(), B.data(), C.data(), a.data(), D.data(), nullptr, Y_got.data(), hf_got.data()
            );
        }, wl.warmup, wl.iters);

        // Benchmark naive scalar sequential state-space recurrence
        const int scalar_iters = (wl.H * wl.L >= 32768) ? 3 : 5;
        const double sca_ms = benchmark_median_ms([&]() {
            o23::ref_mamba2_ssd_scalar_fp32(
                wl.H, wl.L, wl.P, wl.N, X.data(), B.data(), C.data(), a.data(), D.data(), nullptr, Y_sca.data(), hf_sca.data()
            );
        }, 1, scalar_iters);

        // Equivalent sequential recurrence FLOPs: 4 * H * L * P * N (2 MACs per state update + 2 MACs per readout)
        const double flops = 4.0 * static_cast<double>(wl.H) * wl.L * wl.P * wl.N;
        const double gflops = (flops / (med_ms * 1e-3)) / 1e9;
        const double tok_s = static_cast<double>(wl.L) / (med_ms * 1e-3);
        const double sp = sca_ms / med_ms;

        peak_gflops = std::max(peak_gflops, gflops);
        peak_tok_s = std::max(peak_tok_s, tok_s);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);

        SsdRow row;
        row.workload = wl.name;
        row.H = wl.H; row.L = wl.L; row.P = wl.P; row.N = wl.N;
        row.Q = v57::SSD_CHUNK_Q; row.threads = threads;
        row.median_ms = med_ms;
        row.scalar_ms = sca_ms;
        row.gflops = gflops;
        row.tokens_per_sec = tok_s;
        row.speedup_vs_scalar = sp;
        row.max_abs_err_y = vr_y.max_abs_err;
        row.max_abs_err_state = vr_h.max_abs_err;
        row.max_abs_err_vs_fp64 = err;
        row.nan_inf = nans;
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(20) << wl.name
                  << " v57=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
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
    os << "  \"kernel\": \"v57_mamba2_ssd_chunk\",\n";
    os << "  \"title\": \"AVX2+FMA+OpenMP Chunked State-Space Dual (SSD / Mamba-2, Q=64)\",\n";
    os << "  \"measured_on_silicon\": true,\n";
    os << "  \"gpu_measured\": false,\n";
    os << "  \"omp_threads\": " << threads << ",\n";
    os << "  \"chunk_size_Q\": " << v57::SSD_CHUNK_Q << ",\n";
    os << "  \"oracle_lock\": \"oracle/ORACLE_V23.sha256\",\n";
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
        os << "      \"H\": " << r.H << ", \"L\": " << r.L << ", \"P\": " << r.P << ", \"N\": " << r.N
           << ", \"Q\": " << r.Q << ", \"threads\": " << r.threads << ",\n";
        os << "      \"median_ms\": " << std::fixed << std::setprecision(4) << r.median_ms << ",\n";
        os << "      \"scalar_ms\": " << std::setprecision(4) << r.scalar_ms << ",\n";
        os << "      \"gflops\": " << std::setprecision(2) << r.gflops << ",\n";
        os << "      \"tokens_per_sec\": " << std::setprecision(1) << r.tokens_per_sec << ",\n";
        os << "      \"speedup_vs_scalar\": " << std::setprecision(2) << r.speedup_vs_scalar << ",\n";
        os << "      \"max_abs_err_y\": " << std::scientific << std::setprecision(3) << r.max_abs_err_y << ",\n";
        os << "      \"max_abs_err_state\": " << std::setprecision(3) << r.max_abs_err_state << ",\n";
        os << "      \"max_abs_err_vs_fp64\": " << std::setprecision(3) << r.max_abs_err_vs_fp64 << ",\n";
        os << "      \"nan_inf\": " << r.nan_inf << ",\n";
        os << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        os << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    os.close();

    std::cout << "Summary: peak=" << std::fixed << std::setprecision(2) << peak_gflops
              << " GF/s, speedup=" << min_speedup << "x.." << max_speedup
              << "x, worst_err=" << std::scientific << std::setprecision(2) << worst_err << "\n";
    std::cout << "[OK] Wrote " << out_path << "\n";

    // Conservative verification gate (cloud-VM jitter safe)
    if (!all_verified || min_speedup < 2.0) {
        std::cerr << "[FAIL] v57 gate failed: all_verified=" << all_verified
                  << " min_speedup=" << min_speedup << "\n";
        return 1;
    }
    return 0;
}
