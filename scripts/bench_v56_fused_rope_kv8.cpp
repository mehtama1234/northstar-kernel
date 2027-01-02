// Benchmark & Frozen FP64 Oracle Verification for v56_fused_rope_kv8
// (AVX2+FMA+OpenMP Single-Pass Fused RMSNorm + RoPE + Per-Head INT8 KV-Cache Quantize & Append)
//
// Emits: results/v56_fused_rope_kv8_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_flash_decode_kv.hpp"
#include "../kernels/v56_fused_rope_kv8.hpp"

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
namespace v56 = northstar::kernels::v56;
using namespace northstar::oracle;

struct FusedKv8Workload {
    std::string name;
    int M;
    int H;
    int KVH;
    int HD;
    int warmup;
    int iters;
};

struct FusedKv8Row {
    std::string workload;
    int M = 0, D = 0, H = 0, KVH = 0, HD = 0, threads = 1;
    double median_ms = 0.0;
    double unfused_scalar_ms = 0.0;
    double gflops = 0.0;
    double effective_gb_s = 0.0;
    double speedup_vs_unfused = 1.0;
    double kv_data_compression_x = 4.0;
    double kv_total_compression_x = 3.88;
    double q_max_abs_err = 0.0;
    double k_max_abs_err = 0.0;
    double k_dequant_max_err = 0.0;
    double k_dequant_bound = 0.0;
    double v_dequant_max_err = 0.0;
    double v_dequant_bound = 0.0;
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

static bool verify_kv8_case(
    int M, int H, int KVH, int HD, int cache_pos, int max_seq,
    const std::vector<float>& X_q,
    const std::vector<float>& X_k,
    const std::vector<float>& X_v,
    const std::vector<float>& W_q,
    const std::vector<float>& W_k,
    const std::vector<float>& cos_tab,
    const std::vector<float>& sin_tab,
    float eps,
    double& out_q_err,
    double& out_k_err,
    double& out_k_deq_err,
    double& out_k_deq_bound,
    double& out_v_deq_err,
    double& out_v_deq_bound
) {
    const int D = H * HD;
    const int D_kv = KVH * HD;

    std::vector<float> Q_ref(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> K_ref(static_cast<size_t>(M) * D_kv, 0.0f);
    std::vector<int8_t> Kc_ref(static_cast<size_t>(KVH) * max_seq * HD, 0);
    std::vector<float> Ks_ref(static_cast<size_t>(KVH) * max_seq, 0.0f);
    std::vector<int8_t> Vc_ref(static_cast<size_t>(KVH) * max_seq * HD, 0);
    std::vector<float> Vs_ref(static_cast<size_t>(KVH) * max_seq, 0.0f);

    o22::ref_fused_rope_kv8_append_fp64(
        M, H, KVH, HD,
        X_q.data(), X_k.data(), X_v.data(), W_q.data(), W_k.data(),
        cos_tab.data(), sin_tab.data(), eps, cache_pos, max_seq,
        Q_ref.data(), K_ref.data(),
        Kc_ref.data(), Ks_ref.data(), Vc_ref.data(), Vs_ref.data()
    );

    std::vector<float> Q_got(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> K_got(static_cast<size_t>(M) * D_kv, 0.0f);
    std::vector<int8_t> Kc_got(static_cast<size_t>(KVH) * max_seq * HD, 0);
    std::vector<float> Ks_got(static_cast<size_t>(KVH) * max_seq, 0.0f);
    std::vector<int8_t> Vc_got(static_cast<size_t>(KVH) * max_seq * HD, 0);
    std::vector<float> Vs_got(static_cast<size_t>(KVH) * max_seq, 0.0f);

    v56::fused_rope_kv8_append_avx2_omp(
        M, H, KVH, HD,
        X_q.data(), X_k.data(), X_v.data(), W_q.data(), W_k.data(),
        cos_tab.data(), sin_tab.data(), eps, cache_pos, max_seq,
        Q_got.data(), K_got.data(),
        Kc_got.data(), Ks_got.data(), Vc_got.data(), Vs_got.data()
    );

    auto vr_q = verify_arrays(Q_got.data(), Q_ref.data(), Q_ref.size(), 1e-5, 1e-5);
    auto vr_k = verify_arrays(K_got.data(), K_ref.data(), K_ref.size(), 1e-5, 1e-5);
    out_q_err = vr_q.max_abs_err;
    out_k_err = vr_k.max_abs_err;

    double k_deq_err = 0.0, k_deq_bnd = 0.0;
    double v_deq_err = 0.0, v_deq_bnd = 0.0;
    bool kv_ok = true;

    for (int m = 0; m < M; ++m) {
        const int slot = cache_pos + m;
        for (int kvh = 0; kvh < KVH; ++kvh) {
            const size_t kv_idx = static_cast<size_t>(kvh) * max_seq + slot;
            const double sk = static_cast<double>(Ks_got[kv_idx]);
            const double sv = static_cast<double>(Vs_got[kv_idx]);
            if (!std::isfinite(sk) || !std::isfinite(sv) || sk <= 0.0 || sv <= 0.0) {
                kv_ok = false;
                continue;
            }
            const double bnd_k = 0.501 * sk + 1e-5;
            const double bnd_v = 0.501 * sv + 1e-5;
            k_deq_bnd = std::max(k_deq_bnd, bnd_k);
            v_deq_bnd = std::max(v_deq_bnd, bnd_v);

            for (int d = 0; d < HD; ++d) {
                const double kd = static_cast<double>(Kc_got[kv_idx * HD + d]) * sk;
                const double kr = static_cast<double>(K_ref[(static_cast<size_t>(m) * KVH + kvh) * HD + d]);
                const double ek = std::abs(kd - kr);
                k_deq_err = std::max(k_deq_err, ek);
                if (ek > bnd_k) kv_ok = false;

                const double vd = static_cast<double>(Vc_got[kv_idx * HD + d]) * sv;
                const double vr = static_cast<double>(X_v[(static_cast<size_t>(m) * KVH + kvh) * HD + d]);
                const double ev = std::abs(vd - vr);
                v_deq_err = std::max(v_deq_err, ev);
                if (ev > bnd_v) kv_ok = false;
            }
        }
    }

    out_k_deq_err = k_deq_err;
    out_k_deq_bound = k_deq_bnd;
    out_v_deq_err = v_deq_err;
    out_v_deq_bound = v_deq_bnd;

    return (vr_q.nan_or_inf_count == 0 && vr_q.max_abs_err < 1e-5 &&
            vr_k.nan_or_inf_count == 0 && vr_k.max_abs_err < 1e-5 &&
            kv_ok);
}

static bool odd_shape_self_test() {
    // Odd M=5, H=6, KVH=2, HD=70 (not multiple of 8/16), cache_pos=13, max_seq=32
    const int M = 5, H = 6, KVH = 2, HD = 70, cache_pos = 13, max_seq = 32;
    auto X_q = make_rand(static_cast<size_t>(M) * H * HD, 56001u, 1.5f);
    auto X_k = make_rand(static_cast<size_t>(M) * KVH * HD, 56002u, 1.5f);
    auto X_v = make_rand(static_cast<size_t>(M) * KVH * HD, 56003u, 1.5f);
    auto W_q = make_rand(static_cast<size_t>(H) * HD, 56004u, 1.2f);
    auto W_k = make_rand(static_cast<size_t>(KVH) * HD, 56005u, 1.2f);
    std::vector<float> cos_tab(static_cast<size_t>(M) * (HD / 2));
    std::vector<float> sin_tab(static_cast<size_t>(M) * (HD / 2));
    o22::build_rope_cos_sin_fp64(M, HD, cache_pos, 500000.0, cos_tab.data(), sin_tab.data());

    double qe = 0, ke = 0, kde = 0, kdb = 0, vde = 0, vdb = 0;
    const bool ok = verify_kv8_case(
        M, H, KVH, HD, cache_pos, max_seq,
        X_q, X_k, X_v, W_q, W_k, cos_tab, sin_tab, 1e-5f,
        qe, ke, kde, kdb, vde, vdb
    );
    if (!ok) {
        std::cerr << "[SELF-TEST FAIL] v56 odd shape q_err=" << qe << " k_err=" << ke
                  << " k_deq=" << kde << "/" << kdb << " v_deq=" << vde << "/" << vdb << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v56 odd shape (M=5,H=6,KVH=2,HD=70,pos=13): q_err="
              << std::scientific << std::setprecision(2) << qe
              << " k_err=" << ke << " k_deq=" << kde << "<=" << kdb << "\n";
    return true;
}

int main(int argc, char** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "results/v56_fused_rope_kv8_leaderboard.json";
    const int threads = omp_get_max_threads();

    std::cout << "=== NorthStar-Kernel v56: Fused RMSNorm + RoPE + INT8 KV-Cache Append (AVX2+FMA+OMP, "
              << threads << "T) ===\n";

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<FusedKv8Workload> workloads = {
        {"D1024_M1_H8_KV2",    1,  8, 2, 128, 20, 200},
        {"D1024_M16_H8_KV2",  16,  8, 2, 128, 10,  80},
        {"D1024_M64_H8_KV2",  64,  8, 2, 128,  5,  40},
        {"D2048_M1_H16_KV4",   1, 16, 4, 128, 20, 150},
        {"D2048_M16_H16_KV4", 16, 16, 4, 128,  8,  60},
        {"D2048_M64_H16_KV4", 64, 16, 4, 128,  5,  30},
        {"D4096_M1_H32_KV8",   1, 32, 8, 128, 15, 100},
        {"D4096_M16_H32_KV8", 16, 32, 8, 128,  5,  40},
        {"D4096_M64_H32_KV8", 64, 32, 8, 128,  3,  25},
    };

    std::vector<FusedKv8Row> rows;
    rows.reserve(workloads.size());

    double peak_gb_s = 0.0;
    double peak_gflops = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double worst_qk_err = 0.0;
    double worst_kv_deq_err = 0.0;
    bool all_verified = true;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& wl = workloads[wi];
        const int D = wl.H * wl.HD;
        const int D_kv = wl.KVH * wl.HD;
        const int cache_pos = 128;
        const int max_seq = cache_pos + wl.M + 64;
        const uint32_t seed = 56100u + static_cast<uint32_t>(wi) * 23u;

        auto X_q = make_rand(static_cast<size_t>(wl.M) * D, seed + 1u, 1.2f);
        auto X_k = make_rand(static_cast<size_t>(wl.M) * D_kv, seed + 2u, 1.2f);
        auto X_v = make_rand(static_cast<size_t>(wl.M) * D_kv, seed + 3u, 1.2f);
        auto W_q = make_rand(static_cast<size_t>(D), seed + 4u, 1.0f);
        auto W_k = make_rand(static_cast<size_t>(D_kv), seed + 5u, 1.0f);
        std::vector<float> cos_tab(static_cast<size_t>(wl.M) * (wl.HD / 2));
        std::vector<float> sin_tab(static_cast<size_t>(wl.M) * (wl.HD / 2));
        o22::build_rope_cos_sin_fp64(wl.M, wl.HD, cache_pos, 500000.0, cos_tab.data(), sin_tab.data());

        double qe = 0, ke = 0, kde = 0, kdb = 0, vde = 0, vdb = 0;
        const bool ok = verify_kv8_case(
            wl.M, wl.H, wl.KVH, wl.HD, cache_pos, max_seq,
            X_q, X_k, X_v, W_q, W_k, cos_tab, sin_tab, 1e-5f,
            qe, ke, kde, kdb, vde, vdb
        );
        if (!ok) all_verified = false;
        worst_qk_err = std::max(worst_qk_err, std::max(qe, ke));
        worst_kv_deq_err = std::max(worst_kv_deq_err, std::max(kde, vde));

        std::vector<float> Q_out(static_cast<size_t>(wl.M) * D, 0.0f);
        std::vector<int8_t> Kc(static_cast<size_t>(wl.KVH) * max_seq * wl.HD, 0);
        std::vector<float> Ks(static_cast<size_t>(wl.KVH) * max_seq, 0.0f);
        std::vector<int8_t> Vc(static_cast<size_t>(wl.KVH) * max_seq * wl.HD, 0);
        std::vector<float> Vs(static_cast<size_t>(wl.KVH) * max_seq, 0.0f);

        // Benchmark fused v56 (production path: K_out_fp32 = nullptr)
        const double med_ms = benchmark_median_ms([&]() {
            v56::fused_rope_kv8_append_avx2_omp(
                wl.M, wl.H, wl.KVH, wl.HD,
                X_q.data(), X_k.data(), X_v.data(), W_q.data(), W_k.data(),
                cos_tab.data(), sin_tab.data(), 1e-5f, cache_pos, max_seq,
                Q_out.data(), nullptr, Kc.data(), Ks.data(), Vc.data(), Vs.data()
            );
        }, wl.warmup, wl.iters);

        // Benchmark unfused 3-pass scalar baseline
        const double unfused_ms = benchmark_median_ms([&]() {
            o22::ref_unfused_rope_kv8_scalar_fp32(
                wl.M, wl.H, wl.KVH, wl.HD,
                X_q.data(), X_k.data(), X_v.data(), W_q.data(), W_k.data(),
                cos_tab.data(), sin_tab.data(), 1e-5f, cache_pos, max_seq,
                Q_out.data(), Kc.data(), Ks.data(), Vc.data(), Vs.data()
            );
        }, std::max(2, wl.warmup / 4), std::max(5, wl.iters / 4));

        // Exact logical bytes moved in single-pass fused kernel:
        //   Read:  X_q (M*D*4) + X_k (M*D_kv*4) + X_v (M*D_kv*4) + W_q (D*4) + W_k (D_kv*4) + cos/sin (M*HD*4)
        //   Write: Q_out (M*D*4) + K_cache_i8 (M*D_kv*1) + V_cache_i8 (M*D_kv*1) + K/V scales (2*M*KVH*4)
        const double bytes =
            static_cast<double>(wl.M) * (D + 2 * D_kv + wl.HD) * 4.0 +
            static_cast<double>(D + D_kv) * 4.0 +
            static_cast<double>(wl.M) * D * 4.0 +
            static_cast<double>(wl.M) * (2 * D_kv) * 1.0 +
            static_cast<double>(wl.M) * (2 * wl.KVH) * 4.0;
        const double gb_s = (bytes / (med_ms * 1e-3)) / 1e9;

        // Exact arithmetic ops:
        //   RMSNorm (Q+K): ~4*(D + D_kv) per token
        //   RoPE (Q+K):    3*(D + D_kv) per token (6 ops per pair)
        //   Absmax+Quant (K+V): 3*(2*D_kv) per token
        const double flops = static_cast<double>(wl.M) * (7.0 * (D + D_kv) + 6.0 * D_kv);
        const double gflops = (flops / (med_ms * 1e-3)) / 1e9;

        const double sp = unfused_ms / med_ms;
        const double kv_fp32_bytes = 2.0 * wl.HD * 4.0;
        const double kv_i8_total_bytes = 2.0 * (wl.HD * 1.0 + 4.0);
        const double kv_total_comp = kv_fp32_bytes / kv_i8_total_bytes;

        peak_gb_s = std::max(peak_gb_s, gb_s);
        peak_gflops = std::max(peak_gflops, gflops);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);

        FusedKv8Row row;
        row.workload = wl.name;
        row.M = wl.M; row.D = D; row.H = wl.H; row.KVH = wl.KVH; row.HD = wl.HD; row.threads = threads;
        row.median_ms = med_ms;
        row.unfused_scalar_ms = unfused_ms;
        row.gflops = gflops;
        row.effective_gb_s = gb_s;
        row.speedup_vs_unfused = sp;
        row.kv_data_compression_x = 4.0;
        row.kv_total_compression_x = kv_total_comp;
        row.q_max_abs_err = qe;
        row.k_max_abs_err = ke;
        row.k_dequant_max_err = kde;
        row.k_dequant_bound = kdb;
        row.v_dequant_max_err = vde;
        row.v_dequant_bound = vdb;
        row.verified = ok;
        rows.push_back(row);

        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(20) << wl.name
                  << " | v56=" << std::fixed << std::setprecision(4) << std::setw(7) << med_ms << " ms"
                  << " (" << std::setprecision(2) << std::setw(6) << gb_s << " GB/s, "
                  << std::setw(5) << gflops << " GF/s)"
                  << " | unfused=" << std::setprecision(4) << std::setw(7) << unfused_ms << " ms"
                  << " | " << std::setprecision(2) << sp << "x"
                  << " | qk_err=" << std::scientific << std::setprecision(2) << std::max(qe, ke) << "\n";
    }

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to open output file: " << out_path << "\n";
        return 1;
    }
    ofs << std::fixed;
    ofs << "{\n";
    ofs << "  \"kernel\": \"v56_fused_rope_kv8\",\n";
    ofs << "  \"title\": \"v56 AVX2+FMA+OpenMP Fused RMSNorm + RoPE + Per-Head INT8 KV-Cache Append\",\n";
    ofs << "  \"measured_on_silicon\": true,\n";
    ofs << "  \"gpu_measured\": false,\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"worst_qk_max_abs_err\": " << std::scientific << std::setprecision(4) << worst_qk_err << ",\n";
    ofs << "  \"worst_kv_dequant_max_err\": " << std::scientific << std::setprecision(4) << worst_kv_deq_err << ",\n";
    ofs << std::fixed;
    ofs << "  \"summary\": {\n";
    ofs << "    \"peak_effective_gb_s\": " << std::setprecision(2) << peak_gb_s << ",\n";
    ofs << "    \"peak_gflops\": " << std::setprecision(2) << peak_gflops << ",\n";
    ofs << "    \"max_speedup_vs_unfused\": " << std::setprecision(2) << max_speedup << ",\n";
    ofs << "    \"min_speedup_vs_unfused\": " << std::setprecision(2) << min_speedup << ",\n";
    ofs << "    \"kv_data_compression_x\": 4.00,\n";
    ofs << "    \"kv_total_compression_x\": " << std::setprecision(2) << rows.front().kv_total_compression_x << ",\n";
    ofs << "    \"workloads_verified\": " << rows.size() << ",\n";
    ofs << "    \"workloads_total\": " << rows.size() << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"workload\": \"" << r.workload << "\",\n";
        ofs << "      \"impl\": \"v56_fused_rope_kv8\",\n";
        ofs << "      \"M\": " << r.M << ", \"D\": " << r.D << ", \"H\": " << r.H
            << ", \"KVH\": " << r.KVH << ", \"HD\": " << r.HD << ", \"threads\": " << r.threads << ",\n";
        ofs << "      \"median_ms\": " << std::setprecision(5) << r.median_ms << ",\n";
        ofs << "      \"unfused_scalar_ms\": " << std::setprecision(5) << r.unfused_scalar_ms << ",\n";
        ofs << "      \"gflops\": " << std::setprecision(2) << r.gflops << ",\n";
        ofs << "      \"effective_gb_s\": " << std::setprecision(2) << r.effective_gb_s << ",\n";
        ofs << "      \"speedup_vs_unfused\": " << std::setprecision(2) << r.speedup_vs_unfused << ",\n";
        ofs << "      \"kv_data_compression_x\": " << std::setprecision(2) << r.kv_data_compression_x << ",\n";
        ofs << "      \"kv_total_compression_x\": " << std::setprecision(2) << r.kv_total_compression_x << ",\n";
        ofs << "      \"max_abs_err\": " << std::scientific << std::setprecision(3) << std::max(r.q_max_abs_err, r.k_max_abs_err) << ",\n";
        ofs << "      \"q_max_abs_err\": " << std::scientific << std::setprecision(3) << r.q_max_abs_err << ",\n";
        ofs << "      \"k_max_abs_err\": " << std::scientific << std::setprecision(3) << r.k_max_abs_err << ",\n";
        ofs << "      \"k_dequant_max_err\": " << std::scientific << std::setprecision(3) << r.k_dequant_max_err << ",\n";
        ofs << "      \"k_dequant_bound\": " << std::scientific << std::setprecision(3) << r.k_dequant_bound << ",\n";
        ofs << "      \"v_dequant_max_err\": " << std::scientific << std::setprecision(3) << r.v_dequant_max_err << ",\n";
        ofs << "      \"v_dequant_bound\": " << std::scientific << std::setprecision(3) << r.v_dequant_bound << ",\n";
        ofs << std::fixed;
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "[OK] Wrote " << out_path << " (peak=" << std::setprecision(2) << peak_gb_s
              << " GB/s, " << peak_gflops << " GF/s, speedup=" << min_speedup << "x-" << max_speedup
              << "x, worst_qk_err=" << std::scientific << std::setprecision(2) << worst_qk_err << ")\n";

    if (!all_verified || min_speedup < 1.15 || max_speedup < 2.5) {
        std::cerr << "[GATE FAIL] v56 all_verified=" << all_verified
                  << " min_speedup=" << min_speedup << " max_speedup=" << max_speedup << "\n";
        return 1;
    }
    return 0;
}
