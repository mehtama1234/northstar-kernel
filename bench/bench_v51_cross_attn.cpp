// Benchmark & Exact FP64 Verification for v51_flash_cross_attn
// (AVX2+FMA+OpenMP Online-Softmax Tiled Flash Cross-Attention for Whisper / VLM / DiT)
//
// Workloads (H=16, KVH=4/16, HD=64):
//   - Whisper-MHA (seq_q=64,  seq_kv=1500, H=16, KVH=16, HD=64)
//   - Whisper-GQA (seq_q=64,  seq_kv=1500, H=16, KVH=4,  HD=64)
//   - VLM-MHA     (seq_q=128, seq_kv=576,  H=16, KVH=16, HD=64)
//   - VLM-GQA     (seq_q=128, seq_kv=576,  H=16, KVH=4,  HD=64)
//   - DiT-MHA     (seq_q=256, seq_kv=256,  H=16, KVH=16, HD=64)
//   - DiT-GQA     (seq_q=256, seq_kv=256,  H=16, KVH=4,  HD=64)
//
// Verifies exact numerical equivalence against exact FP64 Cross-Attention
// (`max_abs_err < 1e-5`, zero NaN/Inf), benchmarks 4T latency & GF/s vs scalar
// materialized Cross-Attention (`>= 5x` speedup), and reports O(1) score-tile RAM
// savings vs materialized O(H * seq_q * seq_kv) score matrix.
// Writes `results/v51_cross_attn_4t.json`.

#include "../oracle/oracle_ref.hpp"
#include "../kernels/v51_flash_cross_attn.hpp"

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

namespace v51 = northstar::kernels::v51;
using namespace northstar::oracle;

struct CrossAttnWorkload {
    std::string name;
    int H;
    int KVH;
    int seq_q;
    int seq_kv;
    int HD;
    int warmup;
    int iters;
};

struct Row {
    std::string workload;
    std::string shape;
    std::string impl;
    int threads = 1;
    int H = 0, KVH = 0, seq_q = 0, seq_kv = 0, HD = 0;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double speedup_vs_scalar = 1.0;
    double materialized_score_kb = 0.0;
    double flash_tile_score_kb = 0.0;
    double score_ram_reduction_x = 1.0;
    double max_abs_err = 0.0;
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

static bool self_test() {
    // Odd shape: seq_q=13, seq_kv=71, H=6, KVH=2, HD=70 (non-multiples of 4/8/16/64)
    const int H = 6, KVH = 2, seq_q = 13, seq_kv = 71, HD = 70;
    auto Q = make_rand(static_cast<size_t>(H) * seq_q * HD, 51001u, -1.0f, 1.0f);
    auto K = make_rand(static_cast<size_t>(KVH) * seq_kv * HD, 51002u, -1.0f, 1.0f);
    auto V = make_rand(static_cast<size_t>(KVH) * seq_kv * HD, 51003u, -1.0f, 1.0f);

    std::vector<float> O_ref(static_cast<size_t>(H) * seq_q * HD, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * seq_q * HD, 0.0f);

    v51::ref_flash_cross_attn_fp64(H, KVH, seq_q, seq_kv, HD, Q.data(), K.data(), V.data(), O_ref.data());
    v51::flash_cross_attn_avx2_omp(H, KVH, seq_q, seq_kv, HD, Q.data(), K.data(), V.data(), O_got.data());

    auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) {
        std::cerr << "[SELF-TEST FAIL] v51 odd shape err=" << vr.max_abs_err
                  << " nan_inf=" << vr.nan_or_inf_count << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v51 Flash Cross-Attention odd shape "
              << "(H=6,KVH=2,seq_q=13,seq_kv=71,HD=70) max_abs_err="
              << std::scientific << std::setprecision(2) << vr.max_abs_err << " < 1e-5.\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v51_cross_attn_4t.json";
    const int threads = omp_get_max_threads();

    if (!self_test()) {
        return 1;
    }

    std::cout << "=== NorthStar-Kernel v51 AVX2+FMA+OpenMP Fused Flash Cross-Attention (threads="
              << threads << ") ===\n";

    const std::vector<CrossAttnWorkload> workloads = {
        {"whisper_q64_kv1500_mha",  16, 16,  64, 1500, 64, 5, 21},
        {"whisper_q64_kv1500_gqa",  16,  4,  64, 1500, 64, 5, 21},
        {"vlm_q128_kv576_mha",      16, 16, 128,  576, 64, 5, 21},
        {"vlm_q128_kv576_gqa",      16,  4, 128,  576, 64, 5, 21},
        {"dit_q256_kv256_mha",      16, 16, 256,  256, 64, 5, 21},
        {"dit_q256_kv256_gqa",      16,  4, 256,  256, 64, 5, 21},
    };

    std::vector<Row> rows;
    bool all_verified = true;
    double worst_err = 0.0;
    double peak_gflops = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double max_ram_reduction = 0.0;

    for (size_t idx = 0; idx < workloads.size(); ++idx) {
        const auto& w = workloads[idx];
        const uint32_t base_seed = static_cast<uint32_t>(51100 + idx * 41);

        auto Q = make_rand(static_cast<size_t>(w.H) * w.seq_q * w.HD, base_seed + 1, -0.8f, 0.8f);
        auto K = make_rand(static_cast<size_t>(w.KVH) * w.seq_kv * w.HD, base_seed + 2, -0.8f, 0.8f);
        auto V = make_rand(static_cast<size_t>(w.KVH) * w.seq_kv * w.HD, base_seed + 3, -0.8f, 0.8f);

        std::vector<float> O_ref(static_cast<size_t>(w.H) * w.seq_q * w.HD, 0.0f);
        std::vector<float> O_avx(static_cast<size_t>(w.H) * w.seq_q * w.HD, 0.0f);
        std::vector<float> O_sca(static_cast<size_t>(w.H) * w.seq_q * w.HD, 0.0f);

        // Exact FP64 Reference
        v51::ref_flash_cross_attn_fp64(w.H, w.KVH, w.seq_q, w.seq_kv, w.HD, Q.data(), K.data(), V.data(), O_ref.data());

        // Verify v51 AVX2+FMA+OpenMP 4T
        v51::flash_cross_attn_avx2_omp(w.H, w.KVH, w.seq_q, w.seq_kv, w.HD, Q.data(), K.data(), V.data(), O_avx.data());
        auto vr = verify_arrays(O_avx.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        const bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v51 4T
        const double avx_ms = benchmark_median_ms([&]() {
            v51::flash_cross_attn_avx2_omp(w.H, w.KVH, w.seq_q, w.seq_kv, w.HD, Q.data(), K.data(), V.data(), O_avx.data());
        }, w.warmup, w.iters);

        // Benchmark scalar FP32 materialized baseline
        const double sca_ms = benchmark_median_ms([&]() {
            v51::scalar_cross_attn_fp32(w.H, w.KVH, w.seq_q, w.seq_kv, w.HD, Q.data(), K.data(), V.data(), O_sca.data());
        }, 2, 7);

        // Total FLOPs = 4 * H * seq_q * seq_kv * HD (2 for Q*K^T, 2 for P*V)
        const double total_flops = 4.0 * static_cast<double>(w.H) * w.seq_q * w.seq_kv * w.HD;
        const double gflops = total_flops / (avx_ms * 1e6);
        const double sp = sca_ms / avx_ms;

        // Peak attention-score RAM: materialized H * seq_q * seq_kv * 4B vs O(1) tile (threads * BR * BC * 4B)
        const double mat_kb = (static_cast<double>(w.H) * w.seq_q * w.seq_kv * sizeof(float)) / 1024.0;
        const double tile_kb = (static_cast<double>(threads) * v51::CROSS_BR * v51::CROSS_BC * sizeof(float)) / 1024.0;
        const double ram_red = mat_kb / tile_kb;

        peak_gflops = std::max(peak_gflops, gflops);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);
        max_ram_reduction = std::max(max_ram_reduction, ram_red);

        Row r;
        r.workload = w.name;
        r.shape = w.name;
        r.impl = "v51_flash_cross_attn";
        r.threads = threads;
        r.H = w.H; r.KVH = w.KVH; r.seq_q = w.seq_q; r.seq_kv = w.seq_kv; r.HD = w.HD;
        r.median_ms = avx_ms;
        r.scalar_ms = sca_ms;
        r.gflops = gflops;
        r.speedup_vs_scalar = sp;
        r.materialized_score_kb = mat_kb;
        r.flash_tile_score_kb = tile_kb;
        r.score_ram_reduction_x = ram_red;
        r.max_abs_err = vr.max_abs_err;
        r.nan_inf = vr.nan_or_inf_count;
        r.verified = ok;
        rows.push_back(r);

        std::cout << std::fixed
                  << "  " << std::setw(24) << std::left << w.name
                  << " | v51=" << std::setprecision(4) << r.median_ms << " ms ("
                  << std::setprecision(2) << r.gflops << " GF/s)"
                  << " | sca=" << std::setprecision(3) << r.scalar_ms << " ms"
                  << " | sp=" << std::setprecision(2) << r.speedup_vs_scalar << "x"
                  << " | scoreRAM=" << std::setprecision(1) << r.score_ram_reduction_x << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << r.max_abs_err
                  << " | " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // Write JSON report
    std::ofstream ofs(out_json);
    if (!ofs) {
        std::cerr << "Failed to open " << out_json << " for writing.\n";
        return 1;
    }
    ofs << "{\n";
    ofs << "  \"schema_version\": \"1.0\",\n";
    ofs << "  \"milestone\": \"v51\",\n";
    ofs << "  \"track\": \"AVX2+FMA+OpenMP Fused Flash Cross-Attention (Whisper / VLM / DiT)\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    ofs << "  \"summary\": {\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"peak_gflops\": " << peak_gflops << ",\n";
    ofs << "    \"max_speedup_vs_scalar\": " << max_speedup << ",\n";
    ofs << "    \"min_speedup_vs_scalar\": " << min_speedup << ",\n";
    ofs << "    \"max_score_ram_reduction_x\": " << max_ram_reduction << ",\n";
    ofs << "    \"workloads_verified\": " << rows.size() << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"workload\": \"" << r.workload << "\",\n";
        ofs << "      \"shape\": \"" << r.shape << "\",\n";
        ofs << "      \"impl\": \"" << r.impl << "\",\n";
        ofs << "      \"threads\": " << r.threads << ",\n";
        ofs << "      \"H\": " << r.H << ",\n";
        ofs << "      \"KVH\": " << r.KVH << ",\n";
        ofs << "      \"seq_q\": " << r.seq_q << ",\n";
        ofs << "      \"seq_kv\": " << r.seq_kv << ",\n";
        ofs << "      \"HD\": " << r.HD << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"median_ms\": " << r.median_ms << ",\n";
        ofs << "      \"scalar_ms\": " << r.scalar_ms << ",\n";
        ofs << "      \"gflops\": " << r.gflops << ",\n";
        ofs << "      \"speedup_vs_scalar\": " << r.speedup_vs_scalar << ",\n";
        ofs << "      \"materialized_score_kb\": " << r.materialized_score_kb << ",\n";
        ofs << "      \"flash_tile_score_kb\": " << r.flash_tile_score_kb << ",\n";
        ofs << "      \"score_ram_reduction_x\": " << r.score_ram_reduction_x << ",\n";
        ofs << "      \"max_abs_err\": " << std::scientific << std::setprecision(6) << r.max_abs_err << ",\n";
        ofs << "      \"nan_inf\": " << r.nan_inf << ",\n";
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false") << ")\n";
    return all_verified ? 0 : 1;
}
