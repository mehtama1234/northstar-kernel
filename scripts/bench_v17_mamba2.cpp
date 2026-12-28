// Benchmark & strict verification harness for NorthStar-Kernel v6.0 Track 1:
//   Mamba-2 Linear-Time State-Space Dual (SSD) & Recurrent Decode Kernel (v17_mamba2_ssd)
//   vs Naive Scalar FP32 Sequential Scan Baseline (oracle_mamba2::baseline_mamba2_scalar_fp32)
//   vs Exact FP64 Sequential Recurrence Oracle (oracle_mamba2::ref_mamba2_scan_fp64)
//
// Config: num_heads (H) = 16, head_dim (P) = 64, state_dim (N) = 64, CHUNK_SIZE = 64
//   Constant O(1) recurrent state size: 16 * 64 * 64 * 4 B = 262,144 B = 256.0 KiB
//   Compared against FP32 MHA KV-cache (2 * 16 * 64 * 4 B = 8,192 B/tok = 8.0 KiB/tok):
//     - L=512:  4,096 KiB (4.0 MiB)   -> 16x compression
//     - L=2048: 16,384 KiB (16.0 MiB) -> 64x compression
//     - L=8192: 65,536 KiB (64.0 MiB) -> 256x compression

#include "../oracle/oracle_mamba2.hpp"
#include "../kernels/v17_mamba2_ssd.hpp"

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

using namespace northstar::oracle;
using namespace northstar::kernels::v17;

struct BenchRow {
    std::string shape;
    std::string mode;
    int seq_len;
    int num_heads;
    int head_dim;
    int state_dim;
    int chunk_size;
    int threads;
    double baseline_scalar_fp32_ms;
    double v17_avx2_omp_ms;
    double speedup_vs_scalar;
    double tok_per_sec_v17;
    double mamba2_state_kib;
    double mha_kv_cache_kib;
    double state_ratio_vs_mha;
    double y_max_abs_err;
    double y_nrmse;
    int64_t y_nan_or_inf;
    double state_max_abs_err;
    double state_nrmse;
    int64_t state_nan_or_inf;
    double max_abs_err;
    double nrmse;
    int64_t nan_or_inf;
    bool passed;
};

template <typename Fn>
static double measure_median_ms(Fn&& fn, int warmup, int iters, int inner_reps = 1) {
    for (int i = 0; i < warmup; ++i) {
        for (int r = 0; r < inner_reps; ++r) fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < inner_reps; ++r) fn();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(ms / static_cast<double>(inner_reps));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static double compute_rms(const std::vector<float>& v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(sq / static_cast<double>(v.size()));
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v17_mamba2_4t.json";
    const int threads = omp_get_max_threads();

    constexpr int H = 16;
    constexpr int P = 64;
    constexpr int N = 64;
    constexpr double max_abs_tol = 1e-4;
    constexpr double nrmse_tol = 1e-5;
    constexpr double state_kib = static_cast<double>(H * P * N * sizeof(float)) / 1024.0; // 256.0 KiB
    constexpr double mha_kib_per_tok = static_cast<double>(2 * H * P * sizeof(float)) / 1024.0; // 8.0 KiB/tok

    struct ShapeSpec {
        std::string name;
        std::string mode;
        int L;
        int warmup;
        int iters;
        int inner_reps_v17;
        int inner_reps_base;
    };

    const std::vector<ShapeSpec> specs = {
        {"decode_step_l1", "recurrent_decode",  1,    5, 21, 200, 50},
        {"prefill_l512",   "chunked_ssd",       512,  3, 11,   1,  1},
        {"prefill_l2048",  "chunked_ssd",       2048, 2,  7,   1,  1},
        {"prefill_l8192",  "chunked_ssd",       8192, 1,  5,   1,  1},
    };

    std::mt19937 rng(202617);
    std::normal_distribution<float> act_dist(0.0f, 0.5f);
    std::normal_distribution<float> bc_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(N)));
    std::uniform_real_distribution<float> dt_dist(0.01f, 0.08f);
    std::uniform_real_distribution<float> A_dist(-6.0f, -1.0f);
    std::uniform_real_distribution<float> D_dist(0.5f, 1.5f);

    std::vector<float> A(H), D_skip(H);
    for (int h = 0; h < H; ++h) {
        A[h] = A_dist(rng);
        D_skip[h] = D_dist(rng);
    }

    const size_t state_sz = static_cast<size_t>(H) * P * N;
    std::vector<float> h_init(state_sz);
    for (auto& v : h_init) v = act_dist(rng) * 0.25f;

    std::vector<BenchRow> rows;
    bool all_passed = true;

    std::cout << "=== NorthStar-Kernel v17 Mamba-2 SSD & O(1) Recurrent Decode "
              << "(H=" << H << ", P=" << P << ", N=" << N << ", Q=" << MAMBA2_CHUNK_SIZE
              << ", state=" << state_kib << " KiB, threads=" << threads << ") ===\n";

    for (const auto& sp : specs) {
        const int L = sp.L;
        const size_t x_sz = static_cast<size_t>(L) * H * P;
        const size_t bc_sz = static_cast<size_t>(L) * H * N;
        const size_t dt_sz = static_cast<size_t>(L) * H;

        std::vector<float> X(x_sz), B(bc_sz), C(bc_sz), dt(dt_sz);
        for (auto& v : X) v = act_dist(rng);
        for (auto& v : B) v = bc_dist(rng);
        for (auto& v : C) v = bc_dist(rng);
        for (auto& v : dt) v = dt_dist(rng);

        // 1. Exact FP64 Reference Oracle
        std::vector<float> h_ref = h_init;
        std::vector<float> Y_ref(x_sz, 0.0f);
        ref_mamba2_scan_fp64(L, H, P, N, X.data(), B.data(), C.data(), dt.data(),
                             A.data(), D_skip.data(), h_ref.data(), Y_ref.data());

        // 2. Correctness run of v17 kernel
        std::vector<float> h_v17 = h_init;
        std::vector<float> Y_v17(x_sz, 0.0f);
        if (L == 1) {
            mamba2_step_decode_avx2_omp(H, P, N, X.data(), B.data(), C.data(), dt.data(),
                                        A.data(), D_skip.data(), h_v17.data(), Y_v17.data());
        } else {
            mamba2_chunk_ssd_avx2_omp(L, H, P, N, X.data(), B.data(), C.data(), dt.data(),
                                      A.data(), D_skip.data(), h_v17.data(), Y_v17.data());
        }

        const VerifyResult vy = verify_arrays(Y_v17.data(), Y_ref.data(), x_sz, max_abs_tol, 1e-3);
        const VerifyResult vs = verify_arrays(h_v17.data(), h_ref.data(), state_sz, max_abs_tol, 1e-3);
        const double y_rms = std::max(compute_rms(Y_ref), 1e-12);
        const double s_rms = std::max(compute_rms(h_ref), 1e-12);
        const double y_nrmse = vy.rmse / y_rms;
        const double s_nrmse = vs.rmse / s_rms;

        const double max_ae = std::max(vy.max_abs_err, vs.max_abs_err);
        const double max_nrmse = std::max(y_nrmse, s_nrmse);
        const int64_t total_nan = vy.nan_or_inf_count + vs.nan_or_inf_count;
        const bool passed = (total_nan == 0) && (max_ae < max_abs_tol) && (max_nrmse < nrmse_tol);
        if (!passed) all_passed = false;

        // 3. Timing: Naive Scalar FP32 Baseline vs v17 AVX2+FMA+OMP
        std::vector<float> h_bench = h_init;
        std::vector<float> Y_bench(x_sz, 0.0f);

        double base_ms = measure_median_ms([&]() {
            baseline_mamba2_scalar_fp32(L, H, P, N, X.data(), B.data(), C.data(), dt.data(),
                                        A.data(), D_skip.data(), h_bench.data(), Y_bench.data());
        }, sp.warmup, sp.iters, sp.inner_reps_base);

        h_bench = h_init;
        double v17_ms = measure_median_ms([&]() {
            if (L == 1) {
                mamba2_step_decode_avx2_omp(H, P, N, X.data(), B.data(), C.data(), dt.data(),
                                            A.data(), D_skip.data(), h_bench.data(), Y_bench.data());
            } else {
                mamba2_chunk_ssd_avx2_omp(L, H, P, N, X.data(), B.data(), C.data(), dt.data(),
                                          A.data(), D_skip.data(), h_bench.data(), Y_bench.data());
            }
        }, sp.warmup, sp.iters, sp.inner_reps_v17);

        const double speedup = base_ms / v17_ms;
        const double tok_per_sec = static_cast<double>(L) / (v17_ms * 1e-3);
        const double mha_kib = mha_kib_per_tok * static_cast<double>(L);
        const double state_ratio = mha_kib / state_kib;

        BenchRow row{
            sp.name, sp.mode, L, H, P, N, MAMBA2_CHUNK_SIZE, threads,
            base_ms, v17_ms, speedup, tok_per_sec,
            state_kib, mha_kib, state_ratio,
            vy.max_abs_err, y_nrmse, vy.nan_or_inf_count,
            vs.max_abs_err, s_nrmse, vs.nan_or_inf_count,
            max_ae, max_nrmse, total_nan, passed
        };
        rows.push_back(row);

        std::cout << std::left << std::setw(16) << sp.name
                  << " | scalar=" << std::fixed << std::setprecision(4) << std::setw(9) << base_ms << " ms"
                  << " | v17=" << std::setw(8) << v17_ms << " ms"
                  << " | speedup=" << std::setprecision(2) << std::setw(6) << speedup << "x"
                  << " | tok/s=" << std::setprecision(0) << std::setw(8) << tok_per_sec
                  << " | max_ae=" << std::scientific << std::setprecision(2) << max_ae
                  << " | nrmse=" << max_nrmse
                  << " | " << (passed ? "PASS" : "FAIL") << "\n";
    }

    // Write verified JSON leaderboard
    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"track\": \"Track 1 — Mamba-2 Linear-Time State-Space Dual (SSD) & O(1) Recurrent Decode (v17_mamba2_ssd)\",\n";
    ofs << "  \"model_config\": {"
        << "\"name\": \"Mamba-2 SSD\", "
        << "\"num_heads\": " << H << ", "
        << "\"head_dim\": " << P << ", "
        << "\"state_dim\": " << N << ", "
        << "\"chunk_size\": " << MAMBA2_CHUNK_SIZE << ", "
        << "\"constant_state_bytes\": " << (H * P * N * sizeof(float)) << ", "
        << "\"constant_state_kib\": " << std::fixed << std::setprecision(1) << state_kib << ", "
        << "\"mha_kv_bytes_per_tok_fp32\": " << (2 * H * P * sizeof(float)) << ", "
        << "\"mha_kv_kib_at_8192\": " << std::setprecision(1) << (mha_kib_per_tok * 8192.0) << ", "
        << "\"state_compression_at_8192\": " << std::setprecision(2) << ((mha_kib_per_tok * 8192.0) / state_kib)
        << "},\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"tolerances\": {\"max_abs_err\": " << std::scientific << max_abs_tol
        << ", \"nrmse\": " << nrmse_tol << "},\n";
    ofs << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    ofs << "  \"results\": [\n";

    for (size_t idx = 0; idx < rows.size(); ++idx) {
        const auto& r = rows[idx];
        ofs << "    {"
            << "\"shape\":\"" << r.shape << "\","
            << "\"mode\":\"" << r.mode << "\","
            << "\"seq_len\":" << r.seq_len << ","
            << "\"num_heads\":" << r.num_heads << ","
            << "\"head_dim\":" << r.head_dim << ","
            << "\"state_dim\":" << r.state_dim << ","
            << "\"chunk_size\":" << r.chunk_size << ","
            << "\"threads\":" << r.threads << ","
            << "\"baseline_scalar_fp32_ms\":" << std::fixed << std::setprecision(4) << r.baseline_scalar_fp32_ms << ","
            << "\"v17_avx2_omp_ms\":" << std::fixed << std::setprecision(4) << r.v17_avx2_omp_ms << ","
            << "\"speedup_vs_scalar\":" << std::fixed << std::setprecision(2) << r.speedup_vs_scalar << ","
            << "\"tok_per_sec_v17\":" << std::fixed << std::setprecision(1) << r.tok_per_sec_v17 << ","
            << "\"mamba2_state_kib\":" << std::fixed << std::setprecision(1) << r.mamba2_state_kib << ","
            << "\"mha_kv_cache_kib\":" << std::fixed << std::setprecision(1) << r.mha_kv_cache_kib << ","
            << "\"state_compression_vs_mha\":" << std::fixed << std::setprecision(2) << r.state_ratio_vs_mha << ","
            << "\"y_max_abs_err\":" << std::scientific << std::setprecision(3) << r.y_max_abs_err << ","
            << "\"y_nrmse\":" << std::scientific << std::setprecision(3) << r.y_nrmse << ","
            << "\"y_nan_or_inf\":" << r.y_nan_or_inf << ","
            << "\"state_max_abs_err\":" << std::scientific << std::setprecision(3) << r.state_max_abs_err << ","
            << "\"state_nrmse\":" << std::scientific << std::setprecision(3) << r.state_nrmse << ","
            << "\"state_nan_or_inf\":" << r.state_nan_or_inf << ","
            << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err << ","
            << "\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse << ","
            << "\"nan_or_inf\":" << r.nan_or_inf << ","
            << "\"passed\":" << (r.passed ? "true" : "false")
            << "}" << (idx + 1 < rows.size() ? "," : "") << "\n";
    }

    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "Saved leaderboard to " << out_json << " (all_passed=" << (all_passed ? "true" : "false") << ")\n";
    return all_passed ? 0 : 1;
}
