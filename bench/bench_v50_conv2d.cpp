// Benchmark & Exact FP64 Verification for v50_avx2_conv2d
// (AVX2+FMA+OpenMP im2col-Free Direct 3x3 Depthwise Conv2D + Fused 1x1 Pointwise Conv2D
//  + BatchNorm + ReLU6 — MobileNetV2 / ConvNeXt Core Primitive)
//
// Feature maps:
//   - 56x56x64  (stride 1 -> 56x56x64,  stride 2 -> 28x28x128)
//   - 28x28x128 (stride 1 -> 28x28x128, stride 2 -> 14x14x256)
//   - 14x14x256 (stride 1 -> 14x14x256, stride 2 -> 7x7x512)
//
// Verifies exact numerical equivalence vs scalar FP64 reference (`max_abs_err < 1e-5`,
// zero NaN/Inf) and benchmarks 4T latency & GF/s vs scalar Conv2D (`>= 8x` speedup).
// Writes `results/v50_conv2d_4t.json`.

#include "../oracle/oracle_ref.hpp"
#include "../kernels/v50_avx2_conv2d.hpp"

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

namespace v50 = northstar::kernels::v50;
using namespace northstar::oracle;

struct ConvWorkload {
    std::string name;
    int H_in;
    int W_in;
    int C_in;
    int C_out;
    int stride;
    int pad;
    int warmup;
    int iters;
};

struct Row {
    std::string workload;
    std::string shape;
    std::string impl;
    int threads = 1;
    int H_in = 0, W_in = 0, C_in = 0;
    int H_out = 0, W_out = 0, C_out = 0;
    int stride = 1;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double speedup_vs_scalar = 1.0;
    double l1_row_buf_kb = 0.0;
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
    // Odd H=13, W=17, C_in=19, C_out=23 across stride 1 & stride 2
    const int H = 13, W = 17, Cin = 19, Cout = 23, pad = 1;
    auto X = make_rand(static_cast<size_t>(H) * W * Cin, 50001u, -1.0f, 1.0f);
    auto W_dw = make_rand(static_cast<size_t>(9) * Cin, 50002u, -0.3f, 0.3f);
    auto W_pw = make_rand(static_cast<size_t>(Cout) * Cin, 50003u, -0.25f, 0.25f);

    auto dw_g = make_rand(Cin, 50004u, 0.5f, 1.5f);
    auto dw_b = make_rand(Cin, 50005u, -0.2f, 0.5f);
    auto dw_m = make_rand(Cin, 50006u, -0.2f, 0.2f);
    auto dw_v = make_rand(Cin, 50007u, 0.2f, 1.0f);
    auto dw_bn = v50::fold_batchnorm(Cin, dw_g.data(), dw_b.data(), dw_m.data(), dw_v.data());

    auto pw_g = make_rand(Cout, 50008u, 0.5f, 1.5f);
    auto pw_b = make_rand(Cout, 50009u, -0.2f, 0.5f);
    auto pw_m = make_rand(Cout, 50010u, -0.2f, 0.2f);
    auto pw_v = make_rand(Cout, 50011u, 0.2f, 1.0f);
    auto pw_bn = v50::fold_batchnorm(Cout, pw_g.data(), pw_b.data(), pw_m.data(), pw_v.data());

    auto pw_packed = v50::pack_pointwise_weights(Cout, Cin, W_pw.data());

    double worst = 0.0;
    for (int stride : {1, 2}) {
        const int Ho = v50::conv_out_dim(H, 3, stride, pad);
        const int Wo = v50::conv_out_dim(W, 3, stride, pad);
        std::vector<float> Y_ref(static_cast<size_t>(Ho) * Wo * Cout, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(Ho) * Wo * Cout, 0.0f);

        v50::ref_depthwise_separable_block_nhwc_fp64(
            H, W, Cin, Cout, stride, pad,
            X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
            W_pw.data(), pw_bn.scale.data(), pw_bn.shift.data(),
            true, Y_ref.data()
        );
        v50::depthwise_separable_block_nhwc_avx2_omp(
            H, W, Cin, stride, pad,
            X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
            pw_packed, pw_bn.scale.data(), pw_bn.shift.data(),
            true, Y_got.data()
        );
        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) {
            std::cerr << "[SELF-TEST FAIL] Odd block stride=" << stride
                      << " err=" << vr.max_abs_err << " nan_inf=" << vr.nan_or_inf_count << "\n";
            return false;
        }

        // Also check standalone dw3x3 + standalone pw1x1 match fused block
        std::vector<float> Mid(static_cast<size_t>(Ho) * Wo * Cin, 0.0f);
        std::vector<float> Y_sep(static_cast<size_t>(Ho) * Wo * Cout, 0.0f);
        v50::dw3x3_conv2d_nhwc_avx2_omp(
            H, W, Cin, stride, pad, X.data(), W_dw.data(),
            dw_bn.scale.data(), dw_bn.shift.data(), true, Mid.data()
        );
        v50::pw1x1_conv2d_nhwc_avx2_omp(
            Ho * Wo, pw_packed, Mid.data(),
            pw_bn.scale.data(), pw_bn.shift.data(), true, Y_sep.data()
        );
        auto vr2 = verify_arrays(Y_sep.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr2.max_abs_err);
        if (vr2.nan_or_inf_count != 0 || vr2.max_abs_err >= 1e-5) {
            std::cerr << "[SELF-TEST FAIL] Standalone DW+PW stride=" << stride
                      << " err=" << vr2.max_abs_err << "\n";
            return false;
        }
    }

    std::cout << "[SELF-TEST PASS] v50 Direct 3x3 DW + Fused 1x1 PW + BN + ReLU6 odd shape "
              << "(H=13,W=17,Cin=19,Cout=23, stride=1&2) max_abs_err="
              << std::scientific << std::setprecision(2) << worst << " < 1e-5.\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v50_conv2d_4t.json";
    const int threads = omp_get_max_threads();

    if (!self_test()) {
        return 1;
    }

    std::cout << "=== NorthStar-Kernel v50 AVX2+FMA+OpenMP Direct 3x3 Conv2D & Depthwise-Separable Block (threads="
              << threads << ") ===\n";

    const std::vector<ConvWorkload> workloads = {
        {"ds_56x56x64_s1",         56, 56,  64,  64, 1, 1, 5, 25},
        {"ds_56x56x64_to_128_s2",  56, 56,  64, 128, 2, 1, 5, 25},
        {"ds_28x28x128_s1",        28, 28, 128, 128, 1, 1, 5, 25},
        {"ds_28x28x128_to_256_s2", 28, 28, 128, 256, 2, 1, 5, 25},
        {"ds_14x14x256_s1",        14, 14, 256, 256, 1, 1, 5, 25},
        {"ds_14x14x256_to_512_s2", 14, 14, 256, 512, 2, 1, 5, 25},
    };

    std::vector<Row> rows;
    bool all_verified = true;
    double worst_err = 0.0;
    double peak_gflops = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;

    for (size_t idx = 0; idx < workloads.size(); ++idx) {
        const auto& w = workloads[idx];
        const int Ho = v50::conv_out_dim(w.H_in, 3, w.stride, w.pad);
        const int Wo = v50::conv_out_dim(w.W_in, 3, w.stride, w.pad);
        const uint32_t base_seed = static_cast<uint32_t>(50100 + idx * 37);

        auto X = make_rand(static_cast<size_t>(w.H_in) * w.W_in * w.C_in, base_seed + 1, -1.0f, 1.0f);
        auto W_dw = make_rand(static_cast<size_t>(9) * w.C_in, base_seed + 2, -0.2f, 0.2f);
        const float pw_scale = 1.0f / std::sqrt(static_cast<float>(w.C_in));
        auto W_pw = make_rand(static_cast<size_t>(w.C_out) * w.C_in, base_seed + 3, -pw_scale, pw_scale);

        auto dw_g = make_rand(w.C_in, base_seed + 4, 0.7f, 1.3f);
        auto dw_b = make_rand(w.C_in, base_seed + 5, -0.1f, 0.3f);
        auto dw_m = make_rand(w.C_in, base_seed + 6, -0.1f, 0.1f);
        auto dw_v = make_rand(w.C_in, base_seed + 7, 0.5f, 1.5f);
        auto dw_bn = v50::fold_batchnorm(w.C_in, dw_g.data(), dw_b.data(), dw_m.data(), dw_v.data());

        auto pw_g = make_rand(w.C_out, base_seed + 8, 0.7f, 1.3f);
        auto pw_b = make_rand(w.C_out, base_seed + 9, -0.1f, 0.3f);
        auto pw_m = make_rand(w.C_out, base_seed + 10, -0.1f, 0.1f);
        auto pw_v = make_rand(w.C_out, base_seed + 11, 0.5f, 1.5f);
        auto pw_bn = v50::fold_batchnorm(w.C_out, pw_g.data(), pw_b.data(), pw_m.data(), pw_v.data());

        auto pw_packed = v50::pack_pointwise_weights(w.C_out, w.C_in, W_pw.data());

        std::vector<float> Y_ref(static_cast<size_t>(Ho) * Wo * w.C_out, 0.0f);
        std::vector<float> Y_avx(static_cast<size_t>(Ho) * Wo * w.C_out, 0.0f);
        std::vector<float> Y_sca(static_cast<size_t>(Ho) * Wo * w.C_out, 0.0f);

        // Exact FP64 reference
        v50::ref_depthwise_separable_block_nhwc_fp64(
            w.H_in, w.W_in, w.C_in, w.C_out, w.stride, w.pad,
            X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
            W_pw.data(), pw_bn.scale.data(), pw_bn.shift.data(),
            true, Y_ref.data()
        );

        // Verify v50 AVX2+FMA+OpenMP 4T
        v50::depthwise_separable_block_nhwc_avx2_omp(
            w.H_in, w.W_in, w.C_in, w.stride, w.pad,
            X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
            pw_packed, pw_bn.scale.data(), pw_bn.shift.data(),
            true, Y_avx.data()
        );
        auto vr = verify_arrays(Y_avx.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        const bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v50 4T
        const double avx_ms = benchmark_median_ms([&]() {
            v50::depthwise_separable_block_nhwc_avx2_omp(
                w.H_in, w.W_in, w.C_in, w.stride, w.pad,
                X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
                pw_packed, pw_bn.scale.data(), pw_bn.shift.data(),
                true, Y_avx.data()
            );
        }, w.warmup, w.iters);

        // Benchmark scalar FP32 baseline
        const double sca_ms = benchmark_median_ms([&]() {
            v50::scalar_depthwise_separable_block_nhwc_fp32(
                w.H_in, w.W_in, w.C_in, w.C_out, w.stride, w.pad,
                X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
                W_pw.data(), pw_bn.scale.data(), pw_bn.shift.data(),
                true, Y_sca.data()
            );
        }, 2, 7);

        // Total FLOPs = DW 3x3 (2 * 9 * Ho * Wo * Cin) + PW 1x1 (2 * Ho * Wo * Cin * Cout) + BN/ReLU6 (~4 * Ho * Wo * (Cin + Cout))
        const double dw_flops = 2.0 * 9.0 * static_cast<double>(Ho) * Wo * w.C_in;
        const double pw_flops = 2.0 * static_cast<double>(Ho) * Wo * w.C_in * w.C_out;
        const double total_flops = dw_flops + pw_flops;
        const double gflops = total_flops / (avx_ms * 1e6);
        const double sp = sca_ms / avx_ms;
        const double row_buf_kb = static_cast<double>(Wo * w.C_in * sizeof(float)) / 1024.0;

        peak_gflops = std::max(peak_gflops, gflops);
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);

        Row r;
        r.workload = w.name;
        r.shape = w.name;
        r.impl = "v50_avx2_conv2d_ds";
        r.threads = threads;
        r.H_in = w.H_in; r.W_in = w.W_in; r.C_in = w.C_in;
        r.H_out = Ho; r.W_out = Wo; r.C_out = w.C_out;
        r.stride = w.stride;
        r.median_ms = avx_ms;
        r.scalar_ms = sca_ms;
        r.gflops = gflops;
        r.speedup_vs_scalar = sp;
        r.l1_row_buf_kb = row_buf_kb;
        r.max_abs_err = vr.max_abs_err;
        r.nan_inf = vr.nan_or_inf_count;
        r.verified = ok;
        rows.push_back(r);

        std::cout << std::fixed
                  << "  " << std::setw(24) << std::left << w.name
                  << " | v50=" << std::setprecision(4) << r.median_ms << " ms ("
                  << std::setprecision(2) << r.gflops << " GF/s)"
                  << " | sca=" << std::setprecision(3) << r.scalar_ms << " ms"
                  << " | sp=" << std::setprecision(2) << r.speedup_vs_scalar << "x"
                  << " | L1buf=" << std::setprecision(1) << r.l1_row_buf_kb << "KB"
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
    ofs << "  \"milestone\": \"v50\",\n";
    ofs << "  \"track\": \"AVX2+FMA+OpenMP Direct 3x3 Conv2D & Depthwise-Separable MobileNet/ResNet Block\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    ofs << "  \"summary\": {\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"peak_gflops\": " << peak_gflops << ",\n";
    ofs << "    \"max_speedup_vs_scalar\": " << max_speedup << ",\n";
    ofs << "    \"min_speedup_vs_scalar\": " << min_speedup << ",\n";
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
        ofs << "      \"H_in\": " << r.H_in << ",\n";
        ofs << "      \"W_in\": " << r.W_in << ",\n";
        ofs << "      \"C_in\": " << r.C_in << ",\n";
        ofs << "      \"H_out\": " << r.H_out << ",\n";
        ofs << "      \"W_out\": " << r.W_out << ",\n";
        ofs << "      \"C_out\": " << r.C_out << ",\n";
        ofs << "      \"stride\": " << r.stride << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"median_ms\": " << r.median_ms << ",\n";
        ofs << "      \"scalar_ms\": " << r.scalar_ms << ",\n";
        ofs << "      \"gflops\": " << r.gflops << ",\n";
        ofs << "      \"speedup_vs_scalar\": " << r.speedup_vs_scalar << ",\n";
        ofs << "      \"l1_row_buf_kb\": " << r.l1_row_buf_kb << ",\n";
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
