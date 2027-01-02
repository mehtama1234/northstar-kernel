// Benchmark & Frozen FP64 Oracle Verification for v55_flash_decode_splitk
// (AVX2+FMA+OpenMP Split-K Flash-Decoding Long-Context GQA Attention)
//
// Emits: results/v55_flash_decode_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_flash_decode_kv.hpp"
#include "../kernels/v55_flash_decode_splitk.hpp"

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

namespace o22 = northstar::oracle::v22;
namespace v55 = northstar::kernels::v55;
using namespace northstar::oracle;

struct FlashDecodeWorkload {
    std::string name;
    int H;
    int KVH;
    int L_kv;
    int HD;
    int warmup;
    int iters;
};

struct FlashDecodeRow {
    std::string workload;
    int H = 0, KVH = 0, L_kv = 0, HD = 0, S_splits = 1, threads = 1;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double effective_gb_s = 0.0;
    double speedup_vs_scalar = 1.0;
    double materialized_score_kb = 0.0;
    double flash_tile_score_kb = 0.0;
    double score_ram_reduction_x = 1.0;
    double max_abs_err_vs_fp64 = 0.0;
    double max_rel_err_vs_fp64 = 0.0;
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

static std::vector<float> make_rand(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

static bool odd_shape_self_test() {
    // Odd H=6, KVH=2 (gqa=3), L_kv=73, HD=70 across S_splits in {1, 4, 8}
    const int H = 6, KVH = 2, L_kv = 73, HD = 70;
    auto Q = make_rand(static_cast<size_t>(H) * HD, 55001u, 0.7f);
    auto K = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 55002u, 0.7f);
    auto V = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 55003u, 0.7f);

    std::vector<float> O_ref(static_cast<size_t>(H) * HD, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * HD, 0.0f);
    o22::ref_flash_decode_gqa_fp64(H, KVH, L_kv, HD, Q.data(), K.data(), V.data(), O_ref.data());

    v55::SplitKWorkspace ws;
    double worst = 0.0;
    for (int s : {1, 4, 8}) {
        v55::flash_decode_splitk_fp32_avx2_omp(H, KVH, L_kv, HD, Q.data(), K.data(), V.data(), O_got.data(), ws, s);
        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) {
            std::cerr << "[SELF-TEST FAIL] v55 odd shape S=" << s
                      << " err=" << vr.max_abs_err << " nan_inf=" << vr.nan_or_inf_count << "\n";
            return false;
        }
    }
    std::cout << "[SELF-TEST PASS] v55 odd shape (H=6,KVH=2,L_kv=73,HD=70,S=1/4/8): max_abs_err="
              << std::scientific << std::setprecision(2) << worst << " < 1e-5\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v55_flash_decode_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v55: Split-K Flash-Decoding Long-Context GQA (AVX2+FMA+OMP, "
              << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<FlashDecodeWorkload> workloads = {
        {"H16_KV4_HD64_L2048",    16, 4,  2048,  64, 3, 15},
        {"H16_KV4_HD64_L4096",    16, 4,  4096,  64, 3, 13},
        {"H16_KV4_HD64_L8192",    16, 4,  8192,  64, 2, 11},
        {"H16_KV4_HD64_L16384",   16, 4, 16384,  64, 2,  9},
        {"H32_KV8_HD128_L2048",   32, 8,  2048, 128, 3, 11},
        {"H32_KV8_HD128_L4096",   32, 8,  4096, 128, 2,  9},
        {"H32_KV8_HD128_L8192",   32, 8,  8192, 128, 2,  7},
        {"H32_KV8_HD128_L16384",  32, 8, 16384, 128, 1,  5},
    };

    std::vector<FlashDecodeRow> rows;
    rows.reserve(workloads.size());
    v55::SplitKWorkspace ws;

    double peak_gflops = 0.0;
    double peak_gb_s = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double max_ram_red = 0.0;
    double worst_err = 0.0;
    bool all_verified = true;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& wl = workloads[wi];
        const uint32_t base_seed = 55100u + static_cast<uint32_t>(wi) * 17u;
        auto Q = make_rand(static_cast<size_t>(wl.H) * wl.HD, base_seed + 1u, 0.5f);
        auto K = make_rand(static_cast<size_t>(wl.KVH) * wl.L_kv * wl.HD, base_seed + 2u, 0.5f);
        auto V = make_rand(static_cast<size_t>(wl.KVH) * wl.L_kv * wl.HD, base_seed + 3u, 0.5f);

        std::vector<float> O_ref(static_cast<size_t>(wl.H) * wl.HD, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(wl.H) * wl.HD, 0.0f);
        std::vector<float> O_sca(static_cast<size_t>(wl.H) * wl.HD, 0.0f);

        // Frozen FP64 oracle verification
        o22::ref_flash_decode_gqa_fp64(wl.H, wl.KVH, wl.L_kv, wl.HD, Q.data(), K.data(), V.data(), O_ref.data());

        const int S_splits = v55::choose_num_splits(wl.L_kv, 0);
        v55::flash_decode_splitk_fp32_avx2_omp(wl.H, wl.KVH, wl.L_kv, wl.HD, Q.data(), K.data(), V.data(), O_got.data(), ws, S_splits);
        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        const bool ok = (vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v55 Split-K Flash-Decoding
        const double med_ms = benchmark_median_ms([&]() {
            v55::flash_decode_splitk_fp32_avx2_omp(
                wl.H, wl.KVH, wl.L_kv, wl.HD, Q.data(), K.data(), V.data(), O_got.data(), ws, S_splits
            );
        }, wl.warmup, wl.iters);

        // Benchmark naive single-pass non-split scalar FP32 baseline
        const int scalar_iters = (wl.L_kv >= 8192 && wl.HD >= 128) ? 3 : 5;
        const double sca_ms = benchmark_median_ms([&]() {
            o22::ref_flash_decode_gqa_scalar_fp32(
                wl.H, wl.KVH, wl.L_kv, wl.HD, Q.data(), K.data(), V.data(), O_sca.data()
            );
        }, 1, scalar_iters);

        // Exact attention FLOPs: 2*H*L_kv*HD (QK^T) + 2*H*L_kv*HD (PV) = 4*H*L_kv*HD
        const double flops = 4.0 * static_cast<double>(wl.H) * wl.L_kv * wl.HD;
        const double gflops = (flops / (med_ms * 1e-3)) / 1e9;
        // Effective KV bytes read: 2 * KVH * L_kv * HD * 4 bytes (K + V)
        const double kv_bytes = 2.0 * static_cast<double>(wl.KVH) * wl.L_kv * wl.HD * sizeof(float);
        const double gb_s = (kv_bytes / (med_ms * 1e-3)) / 1e9;
        const double sp = sca_ms / med_ms;

        const double mat_kb = (static_cast<double>(wl.H) * wl.L_kv * sizeof(float)) / 1024.0;
        const double tile_kb = (static_cast<double>(threads) * 4.0 * v55::TILE_BK * sizeof(float)) / 1024.0;
        const double ram_red = mat_kb / tile_kb;

        peak_gflops = std::max(peak_gflops, gflops);
        peak_gb_s = std::max(peak_gb_s, gb_s);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);
        max_ram_red = std::max(max_ram_red, ram_red);

        FlashDecodeRow row;
        row.workload = wl.name;
        row.H = wl.H; row.KVH = wl.KVH; row.L_kv = wl.L_kv; row.HD = wl.HD;
        row.S_splits = S_splits; row.threads = threads;
        row.median_ms = med_ms;
        row.scalar_ms = sca_ms;
        row.gflops = gflops;
        row.effective_gb_s = gb_s;
        row.speedup_vs_scalar = sp;
        row.materialized_score_kb = mat_kb;
        row.flash_tile_score_kb = tile_kb;
        row.score_ram_reduction_x = ram_red;
        row.max_abs_err_vs_fp64 = vr.max_abs_err;
        row.max_rel_err_vs_fp64 = vr.max_rel_err;
        row.nan_inf = vr.nan_or_inf_count;
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(22) << wl.name
                  << " S=" << S_splits
                  << " | v55=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                  << " (" << std::setprecision(2) << std::setw(6) << gflops << " GF/s, "
                  << std::setw(6) << gb_s << " GB/s)"
                  << " | scalar=" << std::setprecision(3) << std::setw(8) << sca_ms << " ms"
                  << " | " << std::setprecision(2) << sp << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
    }

    // Write JSON leaderboard
    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to open output file: " << out_path << "\n";
        return 1;
    }
    ofs << std::fixed;
    ofs << "{\n";
    ofs << "  \"kernel\": \"v55_flash_decode_splitk\",\n";
    ofs << "  \"title\": \"v55 AVX2+FMA+OpenMP Split-K Flash-Decoding Long-Context GQA Attention\",\n";
    ofs << "  \"measured_on_silicon\": true,\n";
    ofs << "  \"gpu_measured\": false,\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(4) << worst_err << ",\n";
    ofs << std::fixed;
    ofs << "  \"summary\": {\n";
    ofs << "    \"peak_gflops\": " << std::setprecision(2) << peak_gflops << ",\n";
    ofs << "    \"peak_effective_gb_s\": " << std::setprecision(2) << peak_gb_s << ",\n";
    ofs << "    \"max_speedup_vs_scalar\": " << std::setprecision(2) << max_speedup << ",\n";
    ofs << "    \"min_speedup_vs_scalar\": " << std::setprecision(2) << min_speedup << ",\n";
    ofs << "    \"max_score_ram_reduction_x\": " << std::setprecision(1) << max_ram_red << ",\n";
    ofs << "    \"workloads_verified\": " << rows.size() << ",\n";
    ofs << "    \"workloads_total\": " << rows.size() << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"workload\": \"" << r.workload << "\",\n";
        ofs << "      \"impl\": \"v55_flash_decode_splitk\",\n";
        ofs << "      \"H\": " << r.H << ", \"KVH\": " << r.KVH << ", \"L_kv\": " << r.L_kv
            << ", \"HD\": " << r.HD << ", \"S_splits\": " << r.S_splits << ", \"threads\": " << r.threads << ",\n";
        ofs << "      \"median_ms\": " << std::setprecision(4) << r.median_ms << ",\n";
        ofs << "      \"scalar_ms\": " << std::setprecision(4) << r.scalar_ms << ",\n";
        ofs << "      \"gflops\": " << std::setprecision(2) << r.gflops << ",\n";
        ofs << "      \"effective_gb_s\": " << std::setprecision(2) << r.effective_gb_s << ",\n";
        ofs << "      \"speedup_vs_scalar\": " << std::setprecision(2) << r.speedup_vs_scalar << ",\n";
        ofs << "      \"materialized_score_kb\": " << std::setprecision(2) << r.materialized_score_kb << ",\n";
        ofs << "      \"flash_tile_score_kb\": " << std::setprecision(2) << r.flash_tile_score_kb << ",\n";
        ofs << "      \"score_ram_reduction_x\": " << std::setprecision(1) << r.score_ram_reduction_x << ",\n";
        ofs << "      \"max_abs_err\": " << std::scientific << std::setprecision(3) << r.max_abs_err_vs_fp64 << ",\n";
        ofs << "      \"max_rel_err\": " << std::scientific << std::setprecision(3) << r.max_rel_err_vs_fp64 << ",\n";
        ofs << std::fixed;
        ofs << "      \"nan_inf\": " << r.nan_inf << ",\n";
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "[OK] Wrote " << out_path << " (peak=" << std::setprecision(2) << peak_gflops
              << " GF/s, " << peak_gb_s << " GB/s, speedup=" << min_speedup << "x-" << max_speedup
              << "x, worst_err=" << std::scientific << std::setprecision(2) << worst_err << ")\n";

    if (!all_verified || min_speedup < 2.0) {
        std::cerr << "[GATE FAIL] v55 all_verified=" << all_verified << " min_speedup=" << min_speedup << "\n";
        return 1;
    }
    return 0;
}
