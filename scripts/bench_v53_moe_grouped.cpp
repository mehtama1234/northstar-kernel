// Benchmark & Frozen FP64 Oracle Verification for v53_moe_grouped_gemm
// (AVX2+FMA+OpenMP Top-K Sparse-Dense MoE Router + Token-Grouped INT4/FP8/FP32 SwiGLU)
//
// Emits: results/v53_moe_grouped_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_speculative_moe.hpp"
#include "../kernels/v53_moe_grouped_gemm.hpp"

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

namespace o21 = northstar::oracle::v21;
namespace v53 = northstar::kernels::v53;
using namespace northstar::oracle;

struct MoeShape {
    std::string name;
    int E;
    int top_k;
    int M;
    int D;
    int FFN;
    int warmup;
    int iters;
};

struct MoeResultRow {
    std::string shape;
    std::string precision;
    int E = 0, top_k = 0, M = 0, D = 0, FFN = 0, threads = 1;
    double median_ms = 0.0;
    double naive_baseline_ms = 0.0;
    double gflops = 0.0;
    double speedup_vs_naive = 1.0;
    double compression_vs_fp32 = 1.0;
    double max_abs_err_vs_fp64 = 0.0;
    double max_rel_err_vs_fp64 = 0.0;
    double quant_max_abs_err_vs_fp32 = 0.0;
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
    // Non-multiples of 4/8/32 to verify tail loops and zero OOB
    const int M = 11, D = 70, FFN = 98, E = 5, top_k = 2;
    const float wscale = 1.0f / std::sqrt(static_cast<float>(D));
    auto X = make_rand(static_cast<size_t>(M) * D, 53001u, 0.5f);
    auto W_router = make_rand(static_cast<size_t>(E) * D, 53002u, wscale);

    std::vector<std::vector<float>> wg_buf(E), wu_buf(E), wd_buf(E);
    std::vector<const float*> wg_ptr(E), wu_ptr(E), wd_ptr(E);
    std::vector<o21::MoeInt4Matrix> wg_i4(E), wu_i4(E), wd_i4(E);
    std::vector<o21::MoeFp8Matrix> wg_f8(E), wu_f8(E), wd_f8(E);

    for (int e = 0; e < E; ++e) {
        wg_buf[e] = make_rand(static_cast<size_t>(FFN) * D, 53100u + e * 3u, wscale);
        wu_buf[e] = make_rand(static_cast<size_t>(FFN) * D, 53101u + e * 3u, wscale);
        wd_buf[e] = make_rand(static_cast<size_t>(D) * FFN, 53102u + e * 3u, 1.0f / std::sqrt(static_cast<float>(FFN)));
        wg_ptr[e] = wg_buf[e].data();
        wu_ptr[e] = wu_buf[e].data();
        wd_ptr[e] = wd_buf[e].data();
        wg_i4[e] = o21::pack_moe_int4_g32(FFN, D, wg_ptr[e]);
        wu_i4[e] = o21::pack_moe_int4_g32(FFN, D, wu_ptr[e]);
        wd_i4[e] = o21::pack_moe_int4_g32(D, FFN, wd_ptr[e]);
        wg_f8[e] = o21::pack_moe_fp8_e4m3(FFN, D, wg_ptr[e]);
        wu_f8[e] = o21::pack_moe_fp8_e4m3(FFN, D, wu_ptr[e]);
        wd_f8[e] = o21::pack_moe_fp8_e4m3(D, FFN, wd_ptr[e]);
    }

    std::vector<float> y_ref_f32(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> y_got_f32(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> y_ref_i4(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> y_got_i4(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> y_ref_f8(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> y_got_f8(static_cast<size_t>(M) * D, 0.0f);

    v53::MoeGroupedWorkspace ws;
    o21::ref_moe_swiglu_fp32_fp64(M, D, FFN, E, top_k, X.data(), W_router.data(), wg_ptr, wu_ptr, wd_ptr, y_ref_f32.data());
    v53::moe_grouped_swiglu_fp32_avx2_omp(M, D, FFN, E, top_k, X.data(), W_router.data(), wg_ptr, wu_ptr, wd_ptr, y_got_f32.data(), ws);

    o21::ref_moe_swiglu_int4_fp64(M, D, FFN, E, top_k, X.data(), W_router.data(), wg_i4, wu_i4, wd_i4, y_ref_i4.data());
    v53::moe_grouped_swiglu_int4_avx2_omp(M, D, FFN, E, top_k, X.data(), W_router.data(), wg_i4, wu_i4, wd_i4, y_got_i4.data(), ws);

    o21::ref_moe_swiglu_fp8_fp64(M, D, FFN, E, top_k, X.data(), W_router.data(), wg_f8, wu_f8, wd_f8, y_ref_f8.data());
    v53::moe_grouped_swiglu_fp8_avx2_omp(M, D, FFN, E, top_k, X.data(), W_router.data(), wg_f8, wu_f8, wd_f8, y_got_f8.data(), ws);

    auto v_f32 = verify_arrays(y_got_f32.data(), y_ref_f32.data(), y_ref_f32.size(), 1e-5, 1e-5);
    auto v_i4  = verify_arrays(y_got_i4.data(),  y_ref_i4.data(),  y_ref_i4.size(),  1e-5, 1e-5);
    auto v_f8  = verify_arrays(y_got_f8.data(),  y_ref_f8.data(),  y_ref_f8.size(),  1e-5, 1e-5);

    if (v_f32.nan_or_inf_count || v_f32.max_abs_err >= 1e-5 ||
        v_i4.nan_or_inf_count  || v_i4.max_abs_err  >= 1e-5 ||
        v_f8.nan_or_inf_count  || v_f8.max_abs_err  >= 1e-5) {
        std::cerr << "[SELF-TEST FAIL] v53 odd shape: f32=" << v_f32.max_abs_err
                  << " i4=" << v_i4.max_abs_err << " f8=" << v_f8.max_abs_err << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v53 odd shape (M=11,D=70,FFN=98,E=5,k=2): "
              << std::scientific << std::setprecision(2)
              << "fp32=" << v_f32.max_abs_err
              << " int4=" << v_i4.max_abs_err
              << " fp8=" << v_f8.max_abs_err << " (< 1e-5)\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v53_moe_grouped_leaderboard.json";
    const int threads = omp_get_max_threads();

    if (!odd_shape_self_test()) {
        return 1;
    }

    const std::vector<MoeShape> shapes = {
        {"e8_k2_m32_d512_ffn1024",    8,  2, 32,  512,  1024, 2, 7},
        {"e8_k2_m128_d512_ffn1024",   8,  2, 128, 512,  1024, 2, 5},
        {"e16_k2_m64_d768_ffn1536",   16, 2, 64,  768,  1536, 1, 5},
        {"e16_k2_m128_d1024_ffn2048", 16, 2, 128, 1024, 2048, 1, 3},
        {"e64_k2_m64_d512_ffn1024",   64, 2, 64,  512,  1024, 2, 5},
        {"e64_k2_m128_d1024_ffn1024", 64, 2, 128, 1024, 1024, 1, 3},
    };

    std::vector<MoeResultRow> rows;
    v53::MoeGroupedWorkspace ws;
    bool all_verified = true;
    double worst_fp32_err = 0.0;
    double worst_int4_err = 0.0;
    double worst_fp8_err = 0.0;
    double peak_gflops_fp32 = 0.0;
    double peak_gflops_fp8 = 0.0;
    double peak_gflops_int4 = 0.0;
    double max_speedup_vs_naive = 0.0;

    for (size_t si = 0; si < shapes.size(); ++si) {
        const auto& sh = shapes[si];
        const float wscale = 0.5f / std::sqrt(static_cast<float>(sh.D));
        const float wdscale = 0.5f / std::sqrt(static_cast<float>(sh.FFN));

        auto X = make_rand(static_cast<size_t>(sh.M) * sh.D, 53200u + static_cast<uint32_t>(si) * 100u, 0.5f);
        auto W_router = make_rand(static_cast<size_t>(sh.E) * sh.D, 53201u + static_cast<uint32_t>(si) * 100u, wscale);

        std::vector<std::vector<float>> wg_buf(sh.E), wu_buf(sh.E), wd_buf(sh.E);
        std::vector<const float*> wg_ptr(sh.E), wu_ptr(sh.E), wd_ptr(sh.E);
        std::vector<o21::MoeInt4Matrix> wg_i4(sh.E), wu_i4(sh.E), wd_i4(sh.E);
        std::vector<o21::MoeFp8Matrix> wg_f8(sh.E), wu_f8(sh.E), wd_f8(sh.E);

        for (int e = 0; e < sh.E; ++e) {
            uint32_t base_seed = 54000u + static_cast<uint32_t>(si) * 1000u + static_cast<uint32_t>(e) * 7u;
            wg_buf[e] = make_rand(static_cast<size_t>(sh.FFN) * sh.D, base_seed + 0u, wscale);
            wu_buf[e] = make_rand(static_cast<size_t>(sh.FFN) * sh.D, base_seed + 1u, wscale);
            wd_buf[e] = make_rand(static_cast<size_t>(sh.D) * sh.FFN, base_seed + 2u, wdscale);
            wg_ptr[e] = wg_buf[e].data();
            wu_ptr[e] = wu_buf[e].data();
            wd_ptr[e] = wd_buf[e].data();
            wg_i4[e] = v53::pack_moe_int4_g32_fast_omp(sh.FFN, sh.D, wg_ptr[e]);
            wu_i4[e] = v53::pack_moe_int4_g32_fast_omp(sh.FFN, sh.D, wu_ptr[e]);
            wd_i4[e] = v53::pack_moe_int4_g32_fast_omp(sh.D, sh.FFN, wd_ptr[e]);
            wg_f8[e] = v53::pack_moe_fp8_e4m3_fast_omp(sh.FFN, sh.D, wg_ptr[e]);
            wu_f8[e] = v53::pack_moe_fp8_e4m3_fast_omp(sh.FFN, sh.D, wu_ptr[e]);
            wd_f8[e] = v53::pack_moe_fp8_e4m3_fast_omp(sh.D, sh.FFN, wd_ptr[e]);
        }

        const size_t y_elems = static_cast<size_t>(sh.M) * sh.D;
        std::vector<float> y_naive(y_elems, 0.0f);
        std::vector<float> y_ref_f32(y_elems, 0.0f);
        std::vector<float> y_ref_i4(y_elems, 0.0f);
        std::vector<float> y_ref_f8(y_elems, 0.0f);
        std::vector<float> y_got_f32(y_elems, 0.0f);
        std::vector<float> y_got_i4(y_elems, 0.0f);
        std::vector<float> y_got_f8(y_elems, 0.0f);

        // Exact FLOPs: router (2*M*E*D) + active expert SwiGLU (M*top_k * 3 * 2*D*FFN)
        const double total_flops =
            2.0 * sh.M * sh.E * sh.D +
            static_cast<double>(sh.M) * sh.top_k * 6.0 * sh.D * sh.FFN;

        // Measure naive per-token ungrouped baseline (1 warmup + 3 iters for speed)
        const double naive_ms = benchmark_median_ms([&]() {
            v53::moe_naive_ungrouped_fp32_baseline(
                sh.M, sh.D, sh.FFN, sh.E, sh.top_k,
                X.data(), W_router.data(), wg_ptr, wu_ptr, wd_ptr, y_naive.data()
            );
        }, 1, 3);

        // Verify against frozen FP64 oracle (verify first min(M, 32) tokens for large M, or full M)
        const int M_ver = std::min(sh.M, 32);
        const size_t ver_elems = static_cast<size_t>(M_ver) * sh.D;
        o21::ref_moe_swiglu_fp32_fp64(M_ver, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_ptr, wu_ptr, wd_ptr, y_ref_f32.data());
        o21::ref_moe_swiglu_int4_fp64(M_ver, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_i4, wu_i4, wd_i4, y_ref_i4.data());
        o21::ref_moe_swiglu_fp8_fp64(M_ver, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_f8, wu_f8, wd_f8, y_ref_f8.data());

        // 1) FP32 grouped
        v53::moe_grouped_swiglu_fp32_avx2_omp(M_ver, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_ptr, wu_ptr, wd_ptr, y_got_f32.data(), ws);
        auto vr_f32 = verify_arrays(y_got_f32.data(), y_ref_f32.data(), ver_elems, 1e-5, 1e-5);
        double ms_f32 = benchmark_median_ms([&]() {
            v53::moe_grouped_swiglu_fp32_avx2_omp(sh.M, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_ptr, wu_ptr, wd_ptr, y_got_f32.data(), ws);
        }, sh.warmup, sh.iters);

        // 2) FP8 E4M3 grouped
        v53::moe_grouped_swiglu_fp8_avx2_omp(M_ver, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_f8, wu_f8, wd_f8, y_got_f8.data(), ws);
        auto vr_f8 = verify_arrays(y_got_f8.data(), y_ref_f8.data(), ver_elems, 1e-5, 1e-5);
        auto vq_f8 = verify_arrays(y_got_f8.data(), y_ref_f32.data(), ver_elems, 1.0, 1.0);
        double ms_f8 = benchmark_median_ms([&]() {
            v53::moe_grouped_swiglu_fp8_avx2_omp(sh.M, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_f8, wu_f8, wd_f8, y_got_f8.data(), ws);
        }, sh.warmup, sh.iters);

        // 3) INT4 G32 grouped
        v53::moe_grouped_swiglu_int4_avx2_omp(M_ver, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_i4, wu_i4, wd_i4, y_got_i4.data(), ws);
        auto vr_i4 = verify_arrays(y_got_i4.data(), y_ref_i4.data(), ver_elems, 1e-5, 1e-5);
        auto vq_i4 = verify_arrays(y_got_i4.data(), y_ref_f32.data(), ver_elems, 1.0, 1.0);
        double ms_i4 = benchmark_median_ms([&]() {
            v53::moe_grouped_swiglu_int4_avx2_omp(sh.M, sh.D, sh.FFN, sh.E, sh.top_k, X.data(), W_router.data(), wg_i4, wu_i4, wd_i4, y_got_i4.data(), ws);
        }, sh.warmup, sh.iters);

        auto add_row = [&](const std::string& prec, double ms, double comp,
                           const VerifyResult& vr, double q_err) {
            MoeResultRow r;
            r.shape = sh.name;
            r.precision = prec;
            r.E = sh.E; r.top_k = sh.top_k; r.M = sh.M; r.D = sh.D; r.FFN = sh.FFN;
            r.threads = threads;
            r.median_ms = ms;
            r.naive_baseline_ms = naive_ms;
            r.gflops = (total_flops / 1e9) / (ms / 1e3);
            r.speedup_vs_naive = naive_ms / ms;
            r.compression_vs_fp32 = comp;
            r.max_abs_err_vs_fp64 = vr.max_abs_err;
            r.max_rel_err_vs_fp64 = vr.max_rel_err;
            r.quant_max_abs_err_vs_fp32 = q_err;
            r.nan_inf = vr.nan_or_inf_count;
            r.verified = (vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-5);
            if (!r.verified) all_verified = false;
            max_speedup_vs_naive = std::max(max_speedup_vs_naive, r.speedup_vs_naive);
            rows.push_back(r);

            std::cout << std::left << std::setw(28) << sh.name
                      << " [" << std::setw(8) << prec << "] "
                      << std::fixed << std::setprecision(2)
                      << std::setw(7) << r.median_ms << " ms ("
                      << std::setw(6) << r.gflops << " GF/s, "
                      << std::setw(5) << r.speedup_vs_naive << "x vs naive) "
                      << "err=" << std::scientific << std::setprecision(2) << r.max_abs_err_vs_fp64
                      << " " << (r.verified ? "PASS" : "FAIL") << "\n";
        };

        worst_fp32_err = std::max(worst_fp32_err, vr_f32.max_abs_err);
        worst_fp8_err  = std::max(worst_fp8_err,  vr_f8.max_abs_err);
        worst_int4_err = std::max(worst_int4_err, vr_i4.max_abs_err);

        const double gf_f32 = (total_flops / 1e9) / (ms_f32 / 1e3);
        const double gf_f8  = (total_flops / 1e9) / (ms_f8  / 1e3);
        const double gf_i4  = (total_flops / 1e9) / (ms_i4  / 1e3);
        peak_gflops_fp32 = std::max(peak_gflops_fp32, gf_f32);
        peak_gflops_fp8  = std::max(peak_gflops_fp8,  gf_f8);
        peak_gflops_int4 = std::max(peak_gflops_int4, gf_i4);

        add_row("fp32",     ms_f32, 1.00, vr_f32, 0.0);
        add_row("fp8_e4m3", ms_f8,  3.99, vr_f8,  vq_f8.max_abs_err);
        add_row("int4_g32", ms_i4,  6.40, vr_i4,  vq_i4.max_abs_err);
    }

    const double peak_gflops = std::max({peak_gflops_fp32, peak_gflops_fp8, peak_gflops_int4});
    const double worst_err = std::max({worst_fp32_err, worst_fp8_err, worst_int4_err});

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"schema_version\": \"1.0\",\n";
    ofs << "  \"milestone\": \"v53\",\n";
    ofs << "  \"track\": \"AVX2+FMA+OpenMP Top-K Sparse-Dense MoE Token-Grouped INT4/FP8/FP32 SwiGLU\",\n";
    ofs << "  \"measured_on_silicon\": true,\n";
    ofs << "  \"gpu_measured\": false,\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << std::scientific << std::setprecision(6);
    ofs << "  \"worst_max_abs_err\": " << worst_err << ",\n";
    ofs << "  \"summary\": {\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"peak_gflops\": " << peak_gflops << ",\n";
    ofs << "    \"peak_gflops_fp32\": " << peak_gflops_fp32 << ",\n";
    ofs << "    \"peak_gflops_fp8\": " << peak_gflops_fp8 << ",\n";
    ofs << "    \"peak_gflops_int4\": " << peak_gflops_int4 << ",\n";
    ofs << "    \"max_speedup_vs_naive\": " << max_speedup_vs_naive << ",\n";
    ofs << std::scientific << std::setprecision(6);
    ofs << "    \"worst_fp32_max_abs_err\": " << worst_fp32_err << ",\n";
    ofs << "    \"worst_fp8_max_abs_err\": " << worst_fp8_err << ",\n";
    ofs << "    \"worst_int4_max_abs_err\": " << worst_int4_err << ",\n";
    ofs << "    \"shapes_verified\": " << rows.size() << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"shape\": \"" << r.shape << "\",\n";
        ofs << "      \"precision\": \"" << r.precision << "\",\n";
        ofs << "      \"impl\": \"v53_moe_grouped_" << r.precision << "\",\n";
        ofs << "      \"threads\": " << r.threads << ",\n";
        ofs << "      \"E\": " << r.E << ", \"top_k\": " << r.top_k
            << ", \"M\": " << r.M << ", \"D\": " << r.D << ", \"FFN\": " << r.FFN << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"median_ms\": " << r.median_ms << ",\n";
        ofs << "      \"naive_baseline_ms\": " << r.naive_baseline_ms << ",\n";
        ofs << "      \"gflops\": " << r.gflops << ",\n";
        ofs << "      \"speedup_vs_naive\": " << r.speedup_vs_naive << ",\n";
        ofs << "      \"compression_vs_fp32\": " << r.compression_vs_fp32 << ",\n";
        ofs << std::scientific << std::setprecision(6);
        ofs << "      \"max_abs_err_vs_fp64\": " << r.max_abs_err_vs_fp64 << ",\n";
        ofs << "      \"max_rel_err_vs_fp64\": " << r.max_rel_err_vs_fp64 << ",\n";
        ofs << "      \"quant_max_abs_err_vs_fp32\": " << r.quant_max_abs_err_vs_fp32 << ",\n";
        ofs << "      \"nan_inf\": " << r.nan_inf << ",\n";
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "\n[v53] Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false")
              << ", peak=" << std::fixed << std::setprecision(2) << peak_gflops
              << " GF/s, max_speedup=" << max_speedup_vs_naive << "x)\n";
    return all_verified ? 0 : 1;
}
