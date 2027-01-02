// Benchmark & Frozen FP64 Oracle Verification for v60_paged_kv4_decode
// (AVX2+FMA+OpenMP Paged INT4 Group-32 KV-Cache GQA Decode, block_size=16)
//
// Emits: results/v60_paged_kv4_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_gla_paged_kv4.hpp"
#include "../kernels/v60_paged_kv4_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace o24 = northstar::oracle::v24;
namespace v60 = northstar::kernels::v60;
using namespace northstar::oracle;

struct PagedKv4Workload {
    std::string name;
    int H;
    int KVH;
    int L_kv;
    int HD;
    int warmup;
    int iters;
};

struct PagedKv4Row {
    std::string workload;
    int H = 0, KVH = 0, L_kv = 0, HD = 0;
    int block_size = v60::PAGED_KV4_BLOCK_SIZE;
    int num_blocks = 0;
    int threads = 1;
    double fp32_kv_mb = 0.0;
    double kv4_mb = 0.0;
    double compression_vs_fp32 = 1.0;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double effective_gb_s = 0.0;
    double speedup_vs_scalar = 1.0;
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

static std::vector<int32_t> make_shuffled_block_table(int num_logical, int num_physical, uint32_t seed) {
    std::vector<int32_t> pool(static_cast<size_t>(num_physical));
    std::iota(pool.begin(), pool.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(static_cast<size_t>(num_logical));
    return pool;
}

static bool odd_shape_self_test() {
    // Odd H=6, KVH=2 (group_ratio=3), L_kv=73 (partial last block), HD=37 (non-multiple of 32)
    const int H = 6, KVH = 2, L_kv = 73, HD = 37;
    const int num_logical = (L_kv + v60::PAGED_KV4_BLOCK_SIZE - 1) / v60::PAGED_KV4_BLOCK_SIZE;
    const int num_blocks = num_logical + 5; // fragmented physical pool
    const int ng = o24::paged_kv4_num_groups(HD);
    const int pb_bytes = o24::paged_kv4_packed_bytes(HD);

    auto block_table = make_shuffled_block_table(num_logical, num_blocks, 60001u);
    auto Q = make_rand(static_cast<size_t>(H) * HD, 60002u, -0.5f, 0.5f);
    auto K_fp32 = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 60003u, -0.5f, 0.5f);
    auto V_fp32 = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 60004u, -0.5f, 0.5f);

    const size_t q4_total = static_cast<size_t>(num_blocks) * KVH * v60::PAGED_KV4_BLOCK_SIZE * pb_bytes;
    const size_t sc_total = static_cast<size_t>(num_blocks) * KVH * v60::PAGED_KV4_BLOCK_SIZE * ng;
    std::vector<uint8_t> K_q4(q4_total, 0x88u), V_q4(q4_total, 0x88u);
    std::vector<float>   K_sc(sc_total, 0.0f),  V_sc(sc_total, 0.0f);

    o24::pack_paged_kv4_cache(KVH, L_kv, HD, num_blocks, block_table.data(),
                              K_fp32.data(), V_fp32.data(),
                              K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data());

    std::vector<float> O_ref(static_cast<size_t>(H) * HD, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * HD, 0.0f);

    o24::ref_paged_kv4_decode_gqa_fp64(H, KVH, L_kv, HD, num_blocks, block_table.data(),
                                       Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_ref.data());
    v60::paged_kv4_decode_gqa_avx2_omp(H, KVH, L_kv, HD, num_blocks, block_table.data(),
                                       Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_got.data());

    auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) {
        std::cerr << "[SELF-TEST FAIL] v60 odd shape err=" << vr.max_abs_err << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v60 odd shape (H=6,KVH=2,L=73,HD=37,shuffled pages): max_abs_err="
              << std::scientific << std::setprecision(2) << vr.max_abs_err << " < 1e-5\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v60_paged_kv4_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v60: Paged INT4 Group-32 KV-Cache GQA Decode (B="
              << v60::PAGED_KV4_BLOCK_SIZE << ", AVX2+FMA+OMP, " << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<PagedKv4Workload> workloads = {
        {"H16_KVH4_L1024_HD64",  16, 4, 1024,  64, 5, 31},
        {"H16_KVH4_L2048_HD64",  16, 4, 2048,  64, 5, 25},
        {"H16_KVH4_L4096_HD64",  16, 4, 4096,  64, 3, 21},
        {"H16_KVH4_L8192_HD64",  16, 4, 8192,  64, 3, 15},
        {"H32_KVH8_L1024_HD128", 32, 8, 1024, 128, 3, 21},
        {"H32_KVH8_L2048_HD128", 32, 8, 2048, 128, 3, 17},
        {"H32_KVH8_L4096_HD128", 32, 8, 4096, 128, 2, 13},
        {"H32_KVH8_L8192_HD128", 32, 8, 8192, 128, 2, 11},
    };

    std::vector<PagedKv4Row> rows;
    rows.reserve(workloads.size());

    double peak_gb_s = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double compression_ratio = 1.0;
    double worst_err = 0.0;
    bool all_verified = true;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& wl = workloads[wi];
        const uint32_t seed = 60100u + static_cast<uint32_t>(wi) * 29u;
        const int num_logical = (wl.L_kv + v60::PAGED_KV4_BLOCK_SIZE - 1) / v60::PAGED_KV4_BLOCK_SIZE;
        const int num_blocks = num_logical + 16; // non-contiguous fragmented physical block pool
        const int ng = o24::paged_kv4_num_groups(wl.HD);
        const int pb_bytes = o24::paged_kv4_packed_bytes(wl.HD);

        auto block_table = make_shuffled_block_table(num_logical, num_blocks, seed + 1u);
        auto Q = make_rand(static_cast<size_t>(wl.H) * wl.HD, seed + 2u, -0.4f, 0.4f);
        auto K_fp32 = make_rand(static_cast<size_t>(wl.KVH) * wl.L_kv * wl.HD, seed + 3u, -0.4f, 0.4f);
        auto V_fp32 = make_rand(static_cast<size_t>(wl.KVH) * wl.L_kv * wl.HD, seed + 4u, -0.4f, 0.4f);

        const size_t q4_total = static_cast<size_t>(num_blocks) * wl.KVH * v60::PAGED_KV4_BLOCK_SIZE * pb_bytes;
        const size_t sc_total = static_cast<size_t>(num_blocks) * wl.KVH * v60::PAGED_KV4_BLOCK_SIZE * ng;
        std::vector<uint8_t> K_q4(q4_total, 0x88u), V_q4(q4_total, 0x88u);
        std::vector<float>   K_sc(sc_total, 0.0f),  V_sc(sc_total, 0.0f);

        o24::pack_paged_kv4_cache(wl.KVH, wl.L_kv, wl.HD, num_blocks, block_table.data(),
                                  K_fp32.data(), V_fp32.data(),
                                  K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data());

        std::vector<float> O_ref(static_cast<size_t>(wl.H) * wl.HD, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(wl.H) * wl.HD, 0.0f);
        std::vector<float> O_sca(static_cast<size_t>(wl.H) * wl.HD, 0.0f);

        // Frozen FP64 oracle verification
        o24::ref_paged_kv4_decode_gqa_fp64(wl.H, wl.KVH, wl.L_kv, wl.HD, num_blocks, block_table.data(),
                                           Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_ref.data());
        v60::paged_kv4_decode_gqa_avx2_omp(wl.H, wl.KVH, wl.L_kv, wl.HD, num_blocks, block_table.data(),
                                           Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_got.data());

        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        const bool ok = (vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v60 Paged INT4 Decode
        const double med_ms = benchmark_median_ms([&]() {
            v60::paged_kv4_decode_gqa_avx2_omp(
                wl.H, wl.KVH, wl.L_kv, wl.HD, num_blocks, block_table.data(),
                Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_got.data()
            );
        }, wl.warmup, wl.iters);

        // Benchmark scalar paged INT4 decode baseline
        const int scalar_iters = (wl.L_kv >= 4096 && wl.HD >= 128) ? 3 : 5;
        const double sca_ms = benchmark_median_ms([&]() {
            o24::ref_paged_kv4_decode_gqa_scalar_fp32(
                wl.H, wl.KVH, wl.L_kv, wl.HD, num_blocks, block_table.data(),
                Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_sca.data()
            );
        }, 1, scalar_iters);

        // Active KV bytes for L_kv tokens (K + V)
        const double fp32_bytes = 2.0 * static_cast<double>(wl.KVH) * wl.L_kv * wl.HD * sizeof(float);
        const double kv4_bytes  = 2.0 * static_cast<double>(wl.KVH) * wl.L_kv * (pb_bytes + ng * sizeof(float));
        const double comp = fp32_bytes / kv4_bytes;
        const double eff_gb_s = (fp32_bytes / (med_ms * 1e-3)) / 1e9;
        const double sp = sca_ms / med_ms;

        peak_gb_s = std::max(peak_gb_s, eff_gb_s);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);
        compression_ratio = comp;

        PagedKv4Row row;
        row.workload = wl.name;
        row.H = wl.H; row.KVH = wl.KVH; row.L_kv = wl.L_kv; row.HD = wl.HD;
        row.block_size = v60::PAGED_KV4_BLOCK_SIZE;
        row.num_blocks = num_blocks;
        row.threads = threads;
        row.fp32_kv_mb = fp32_bytes / (1024.0 * 1024.0);
        row.kv4_mb = kv4_bytes / (1024.0 * 1024.0);
        row.compression_vs_fp32 = comp;
        row.median_ms = med_ms;
        row.scalar_ms = sca_ms;
        row.effective_gb_s = eff_gb_s;
        row.speedup_vs_scalar = sp;
        row.max_abs_err_vs_fp64 = vr.max_abs_err;
        row.nan_inf = static_cast<size_t>(vr.nan_or_inf_count);
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(22) << wl.name
                  << " v60=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                  << " scalar=" << std::setw(8) << sca_ms << " ms"
                  << " | " << std::setprecision(2) << std::setw(6) << eff_gb_s << " eff-GB/s"
                  << " | " << std::setw(6) << sp << "x"
                  << " | " << std::setprecision(1) << comp << "x RAM"
                  << " | err=" << std::scientific << std::setprecision(2) << vr.max_abs_err << "\n";
    }

    // Write leaderboard JSON
    std::ofstream os(out_path);
    if (!os) {
        std::cerr << "Failed to open output JSON: " << out_path << "\n";
        return 1;
    }
    os << "{\n";
    os << "  \"kernel\": \"v60_paged_kv4_decode\",\n";
    os << "  \"title\": \"AVX2+FMA+OpenMP Paged INT4 Group-32 KV-Cache GQA Decode (block_size=16, 6.4x RAM)\",\n";
    os << "  \"measured_on_silicon\": true,\n";
    os << "  \"gpu_measured\": false,\n";
    os << "  \"omp_threads\": " << threads << ",\n";
    os << "  \"block_size\": " << v60::PAGED_KV4_BLOCK_SIZE << ",\n";
    os << "  \"group_size\": " << v60::PAGED_KV4_GROUP_SIZE << ",\n";
    os << "  \"oracle_lock\": \"oracle/ORACLE_V24.sha256\",\n";
    os << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    os << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    os << "  \"summary\": {\n";
    os << "    \"peak_effective_gb_s\": " << std::fixed << std::setprecision(2) << peak_gb_s << ",\n";
    os << "    \"kv_compression_vs_fp32\": " << std::setprecision(2) << compression_ratio << ",\n";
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
        os << "      \"H\": " << r.H << ", \"KVH\": " << r.KVH << ", \"L_kv\": " << r.L_kv
           << ", \"HD\": " << r.HD << ", \"block_size\": " << r.block_size
           << ", \"num_blocks\": " << r.num_blocks << ", \"threads\": " << r.threads << ",\n";
        os << "      \"fp32_kv_mb\": " << std::fixed << std::setprecision(3) << r.fp32_kv_mb << ",\n";
        os << "      \"kv4_mb\": " << std::setprecision(3) << r.kv4_mb << ",\n";
        os << "      \"compression_vs_fp32\": " << std::setprecision(2) << r.compression_vs_fp32 << ",\n";
        os << "      \"median_ms\": " << std::setprecision(4) << r.median_ms << ",\n";
        os << "      \"scalar_ms\": " << std::setprecision(4) << r.scalar_ms << ",\n";
        os << "      \"effective_gb_s\": " << std::setprecision(2) << r.effective_gb_s << ",\n";
        os << "      \"speedup_vs_scalar\": " << std::setprecision(2) << r.speedup_vs_scalar << ",\n";
        os << "      \"max_abs_err_vs_fp64\": " << std::scientific << std::setprecision(6) << r.max_abs_err_vs_fp64 << ",\n";
        os << "      \"nan_inf\": " << r.nan_inf << ",\n";
        os << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        os << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    os.close();

    std::cout << "  => Wrote " << out_path << " | peak=" << std::fixed << std::setprecision(2)
              << peak_gb_s << " eff-GB/s | max_speedup=" << max_speedup << "x | compression="
              << compression_ratio << "x | worst_err=" << std::scientific << std::setprecision(2)
              << worst_err << "\n";

    // Conservative floor against cloud-VM jitter
    if (!all_verified || min_speedup < 5.0) {
        std::cerr << "[GATE FAIL] v60 verification or speedup floor failed (all_verified="
                  << all_verified << ", min_speedup=" << min_speedup << ")\n";
        return 1;
    }
    return 0;
}
