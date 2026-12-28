// Benchmark & Hardware Verification Harness for v23 QLoRA Training Step + Fused AVX2 AdamW
// Compile:
//   g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra scripts/bench_v23_qlora.cpp -o /tmp/bench_v23_qlora -lopenblas
// Run:
//   OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /tmp/bench_v23_qlora

#include "../kernels/v23_qlora_backprop_adamw.hpp"
#include "../oracle/oracle_qlora_train.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::kernels::v23;

static double median_ms(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    size_t n = samples.size();
    return (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

static std::vector<Q4Block> make_random_q4_weights(int N, int K, std::mt19937& rng) {
    const int nb = K / Q4_BLOCK_SIZE;
    std::vector<Q4Block> W(static_cast<size_t>(N) * nb);
    // Xavier-like scaling: std(q in [-8..7]) ~ 4.61 -> std(W) ~ 1/sqrt(K) -> std(Y_base) ~ std(X)
    const float base_s = 1.0f / (4.61f * std::sqrt(static_cast<float>(K)));
    std::uniform_real_distribution<float> scale_dist(0.5f * base_s, 1.5f * base_s);
    std::uniform_int_distribution<int> q_dist(-8, 7);
    int8_t qv[Q4_BLOCK_SIZE];
    for (size_t i = 0; i < W.size(); ++i) {
        float s = scale_dist(rng);
        for (int j = 0; j < Q4_BLOCK_SIZE; ++j) {
            qv[j] = static_cast<int8_t>(q_dist(rng));
        }
        W[i] = pack_q4_block(s, qv);
    }
    return W;
}

static std::vector<float> make_random_f32(size_t n, float stddev, std::mt19937& rng) {
    std::vector<float> v(n);
    std::normal_distribution<float> dist(0.0f, stddev);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct QLoRABenchRow {
    std::string workload;
    std::string impl;
    int M, N, K, r;
    int threads;
    double median_ms;
    double speedup_vs_openblas_unfused;
    double speedup_vs_openblas_predequant;
    double gflops;
    double da_nrmse;
    double db_nrmse;
    double da_max_abs_err;
    double db_max_abs_err;
    double loss_rel_err;
    bool finite_ok;
    bool verified;
};

struct AdamWBenchRow {
    std::string workload;
    std::string impl;
    size_t num_params;
    int threads;
    double median_ms;
    double speedup_vs_unfused;
    double effective_gb_s;
    double max_abs_err_p;
    double max_abs_err_m;
    double max_abs_err_v;
    bool finite_ok;
    bool verified;
};

struct ConvergenceResult {
    std::string workload;
    int M, N, K, r;
    int steps;
    float lr;
    std::vector<double> losses;
    double loss_step_1;
    double loss_step_10;
    double loss_reduction_pct;
    bool strictly_decreasing;
    bool finite_ok;
    bool verified;
};

static void run_qlora_workload(
    const std::string& name,
    int M, int N, int K, int r,
    int n_warmup, int n_iters,
    std::vector<QLoRABenchRow>& rows
) {
    std::mt19937 rng(42 + M + N + K + r);
    const float alpha = 16.0f;
    const float scale = alpha / static_cast<float>(r);
    AdamWConfig cfg{};
    cfg.lr = 1e-3f;
    cfg.beta1 = 0.9f;
    cfg.beta2 = 0.999f;
    cfg.eps = 1e-8f;
    cfg.weight_decay = 0.01f;

    auto W_q4 = make_random_q4_weights(N, K, rng);
    auto X = make_random_f32(static_cast<size_t>(M) * K, 0.5f, rng);
    auto Target = make_random_f32(static_cast<size_t>(M) * N, 1.0f, rng);
    auto A_init = make_random_f32(static_cast<size_t>(r) * K, 0.05f, rng);
    auto B_init = make_random_f32(static_cast<size_t>(N) * r, 0.05f, rng);

    const size_t rk = static_cast<size_t>(r) * K;
    const size_t nr = static_cast<size_t>(N) * r;
    const size_t mn = static_cast<size_t>(M) * N;

    // 1. Exact FP64 Oracle
    std::vector<float> A_ref = A_init, B_ref = B_init;
    std::vector<float> mA_ref(rk, 0.0f), vA_ref(rk, 0.0f);
    std::vector<float> mB_ref(nr, 0.0f), vB_ref(nr, 0.0f);
    std::vector<float> Y_ref(mn), dA_ref(rk), dB_ref(nr);

    double loss_ref = ref_qlora_train_step_fp64(
        M, N, K, r, scale,
        X.data(), W_q4.data(), Target.data(),
        A_ref.data(), B_ref.data(),
        mA_ref.data(), vA_ref.data(),
        mB_ref.data(), vB_ref.data(),
        1, cfg, Y_ref.data(), dA_ref.data(), dB_ref.data()
    );

    // Total FLOPs per QLoRA training step:
    //   Base fwd: 2*M*N*K
    //   LoRA fwd: 2*M*K*r + 2*M*N*r
    //   LoRA bwd: 2*N*r*M (dB) + 2*M*r*N (dH) + 2*r*K*M (dA)
    const double total_flops =
        2.0 * M * N * K +
        4.0 * M * K * r +
        6.0 * M * N * r;

    // 2. Verify & Benchmark: Unfused OpenBLAS FP32 (on-the-fly Q4 dequant + scalar 4-pass AdamW)
    QLoRABaselineWorkspace bl_ws;
    bl_ws.resize(M, N, K, r);

    std::vector<float> A_bl = A_init, B_bl = B_init;
    std::vector<float> mA_bl(rk, 0.0f), vA_bl(rk, 0.0f);
    std::vector<float> mB_bl(nr, 0.0f), vB_bl(nr, 0.0f);
    std::vector<float> dA_bl(rk), dB_bl(nr);

    double loss_bl = baseline_qlora_step_openblas_fp32(
        M, N, K, r, scale,
        X.data(), W_q4.data(), Target.data(),
        A_bl.data(), B_bl.data(),
        mA_bl.data(), vA_bl.data(),
        mB_bl.data(), vB_bl.data(),
        1, bl_ws, cfg, true, nullptr, dA_bl.data(), dB_bl.data()
    );
    auto st_da_bl = compute_error_stats(dA_bl.data(), dA_ref.data(), rk);
    auto st_db_bl = compute_error_stats(dB_bl.data(), dB_ref.data(), nr);
    double loss_rel_bl = std::abs(loss_bl - loss_ref) / std::max(std::abs(loss_ref), 1e-12);
    bool bl_ok = st_da_bl.finite_ok && st_db_bl.finite_ok && std::isfinite(loss_bl) &&
                 st_da_bl.nrmse < 5e-3 && st_db_bl.nrmse < 5e-3;

    // Time OpenBLAS unfused (dequant on fly)
    std::vector<double> t_bl_unfused;
    t_bl_unfused.reserve(n_iters);
    for (int it = -n_warmup; it < n_iters; ++it) {
        if (it % 10 == 0) {
            A_bl = A_init; B_bl = B_init;
            std::fill(mA_bl.begin(), mA_bl.end(), 0.0f);
            std::fill(vA_bl.begin(), vA_bl.end(), 0.0f);
            std::fill(mB_bl.begin(), mB_bl.end(), 0.0f);
            std::fill(vB_bl.begin(), vB_bl.end(), 0.0f);
        }
        auto t0 = std::chrono::steady_clock::now();
        baseline_qlora_step_openblas_fp32(
            M, N, K, r, scale,
            X.data(), W_q4.data(), Target.data(),
            A_bl.data(), B_bl.data(),
            mA_bl.data(), vA_bl.data(),
            mB_bl.data(), vB_bl.data(),
            (it + n_warmup) % 10 + 1, bl_ws, cfg, true
        );
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 0) {
            t_bl_unfused.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    double ms_bl_unfused = median_ms(t_bl_unfused);

    // 3. Benchmark: OpenBLAS FP32 Pre-Dequantized Ceiling (6.4x larger RAM footprint, zero dequant)
    dequant_q4_to_fp32(N, K, W_q4.data(), bl_ws.W_fp32.data());
    std::vector<double> t_bl_predeq;
    t_bl_predeq.reserve(n_iters);
    for (int it = -n_warmup; it < n_iters; ++it) {
        if (it % 10 == 0) {
            A_bl = A_init; B_bl = B_init;
            std::fill(mA_bl.begin(), mA_bl.end(), 0.0f);
            std::fill(vA_bl.begin(), vA_bl.end(), 0.0f);
            std::fill(mB_bl.begin(), mB_bl.end(), 0.0f);
            std::fill(vB_bl.begin(), vB_bl.end(), 0.0f);
        }
        auto t0 = std::chrono::steady_clock::now();
        baseline_qlora_step_openblas_fp32(
            M, N, K, r, scale,
            X.data(), W_q4.data(), Target.data(),
            A_bl.data(), B_bl.data(),
            mA_bl.data(), vA_bl.data(),
            mB_bl.data(), vB_bl.data(),
            (it + n_warmup) % 10 + 1, bl_ws, cfg, false
        );
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 0) {
            t_bl_predeq.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    double ms_bl_predeq = median_ms(t_bl_predeq);

    // 4. Verify & Benchmark: v23_qlora_avx2_omp
    QLoRAWorkspace v23_ws;
    v23_ws.ensure(M, N, K, r);

    std::vector<float> A_v23 = A_init, B_v23 = B_init;
    std::vector<float> mA_v23(rk, 0.0f), vA_v23(rk, 0.0f);
    std::vector<float> mB_v23(nr, 0.0f), vB_v23(nr, 0.0f);
    std::vector<float> dA_v23(rk), dB_v23(nr);

    double loss_v23 = qlora_train_step_avx2_omp(
        M, N, K, r, scale,
        X.data(), W_q4.data(), Target.data(),
        A_v23.data(), B_v23.data(),
        mA_v23.data(), vA_v23.data(),
        mB_v23.data(), vB_v23.data(),
        1, v23_ws, cfg, nullptr, dA_v23.data(), dB_v23.data()
    );
    auto st_da_v23 = compute_error_stats(dA_v23.data(), dA_ref.data(), rk);
    auto st_db_v23 = compute_error_stats(dB_v23.data(), dB_ref.data(), nr);
    auto st_a_v23  = compute_error_stats(A_v23.data(), A_ref.data(), rk);
    auto st_b_v23  = compute_error_stats(B_v23.data(), B_ref.data(), nr);
    double loss_rel_v23 = std::abs(loss_v23 - loss_ref) / std::max(std::abs(loss_ref), 1e-12);

    bool v23_finite = st_da_v23.finite_ok && st_db_v23.finite_ok &&
                      st_a_v23.finite_ok && st_b_v23.finite_ok && std::isfinite(loss_v23);
    bool v23_ok = v23_finite && (st_da_v23.nrmse < 5e-3) && (st_db_v23.nrmse < 5e-3);

    std::vector<double> t_v23;
    t_v23.reserve(n_iters);
    for (int it = -n_warmup; it < n_iters; ++it) {
        if (it % 10 == 0) {
            A_v23 = A_init; B_v23 = B_init;
            std::fill(mA_v23.begin(), mA_v23.end(), 0.0f);
            std::fill(vA_v23.begin(), vA_v23.end(), 0.0f);
            std::fill(mB_v23.begin(), mB_v23.end(), 0.0f);
            std::fill(vB_v23.begin(), vB_v23.end(), 0.0f);
        }
        auto t0 = std::chrono::steady_clock::now();
        qlora_train_step_avx2_omp(
            M, N, K, r, scale,
            X.data(), W_q4.data(), Target.data(),
            A_v23.data(), B_v23.data(),
            mA_v23.data(), vA_v23.data(),
            mB_v23.data(), vB_v23.data(),
            (it + n_warmup) % 10 + 1, v23_ws, cfg
        );
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 0) {
            t_v23.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    double ms_v23 = median_ms(t_v23);

    const int nthreads = omp_get_max_threads();
    rows.push_back(QLoRABenchRow{
        name, "openblas_unfused_q4_fp32", M, N, K, r, nthreads,
        ms_bl_unfused, 1.0, ms_bl_predeq / ms_bl_unfused,
        (total_flops / (ms_bl_unfused * 1e-3)) / 1e9,
        st_da_bl.nrmse, st_db_bl.nrmse, st_da_bl.max_abs_err, st_db_bl.max_abs_err,
        loss_rel_bl, st_da_bl.finite_ok && st_db_bl.finite_ok, bl_ok
    });
    rows.push_back(QLoRABenchRow{
        name, "openblas_predequant_fp32", M, N, K, r, nthreads,
        ms_bl_predeq, ms_bl_unfused / ms_bl_predeq, 1.0,
        (total_flops / (ms_bl_predeq * 1e-3)) / 1e9,
        st_da_bl.nrmse, st_db_bl.nrmse, st_da_bl.max_abs_err, st_db_bl.max_abs_err,
        loss_rel_bl, st_da_bl.finite_ok && st_db_bl.finite_ok, bl_ok
    });
    rows.push_back(QLoRABenchRow{
        name, "v23_qlora_avx2_omp", M, N, K, r, nthreads,
        ms_v23, ms_bl_unfused / ms_v23, ms_bl_predeq / ms_v23,
        (total_flops / (ms_v23 * 1e-3)) / 1e9,
        st_da_v23.nrmse, st_db_v23.nrmse, st_da_v23.max_abs_err, st_db_v23.max_abs_err,
        loss_rel_v23, v23_finite, v23_ok
    });

    std::printf(
        "%-26s | unfused_bl=%.3f ms | predeq_bl=%.3f ms | v23=%.3f ms (%.2fx vs unfused, %.2fx vs predeq) | dA_nrmse=%.3e dB_nrmse=%.3e | %s\n",
        name.c_str(), ms_bl_unfused, ms_bl_predeq, ms_v23,
        ms_bl_unfused / ms_v23, ms_bl_predeq / ms_v23,
        st_da_v23.nrmse, st_db_v23.nrmse,
        v23_ok ? "PASS" : "FAIL"
    );
}

static void run_adamw_16m_benchmark(std::vector<AdamWBenchRow>& rows) {
    constexpr size_t N = 16777216; // 16M params = 64 MiB per tensor (256 MiB total state + grads)
    std::mt19937 rng(2026);
    AdamWConfig cfg{};
    cfg.lr = 1e-3f;
    cfg.beta1 = 0.9f;
    cfg.beta2 = 0.999f;
    cfg.eps = 1e-8f;
    cfg.weight_decay = 0.01f;

    auto p_init = make_random_f32(N, 0.5f, rng);
    auto g_buf  = make_random_f32(N, 0.1f, rng);
    auto m_init = make_random_f32(N, 0.05f, rng);
    std::vector<float> v_init(N);
    {
        std::uniform_real_distribution<float> vdist(1e-5f, 1e-2f);
        for (size_t i = 0; i < N; ++i) v_init[i] = vdist(rng);
    }

    // 1. FP64 Oracle
    std::vector<float> p_ref = p_init, m_ref = m_init, v_ref = v_init;
    ref_adamw_step_fp64(N, p_ref.data(), g_buf.data(), m_ref.data(), v_ref.data(), 5, cfg);

    // 2. Unfused scalar 4-pass FP32 baseline
    std::vector<float> p_bl = p_init, m_bl = m_init, v_bl = v_init;
    baseline_adamw_unfused_4pass_fp32(N, p_bl.data(), g_buf.data(), m_bl.data(), v_bl.data(), 5, cfg);
    auto st_p_bl = compute_error_stats(p_bl.data(), p_ref.data(), N);
    auto st_m_bl = compute_error_stats(m_bl.data(), m_ref.data(), N);
    auto st_v_bl = compute_error_stats(v_bl.data(), v_ref.data(), N);
    bool bl_ok = st_p_bl.finite_ok && st_m_bl.finite_ok && st_v_bl.finite_ok &&
                 st_p_bl.max_abs_err < 1e-6;

    // 3. Fused AVX2+OMP single-pass
    std::vector<float> p_v23 = p_init, m_v23 = m_init, v_v23 = v_init;
    fused_adamw_avx2_omp(N, p_v23.data(), g_buf.data(), m_v23.data(), v_v23.data(), 5, cfg);
    auto st_p_v23 = compute_error_stats(p_v23.data(), p_ref.data(), N);
    auto st_m_v23 = compute_error_stats(m_v23.data(), m_ref.data(), N);
    auto st_v_v23 = compute_error_stats(v_v23.data(), v_ref.data(), N);
    bool v23_ok = st_p_v23.finite_ok && st_m_v23.finite_ok && st_v_v23.finite_ok &&
                  st_p_v23.max_abs_err < 1e-6 && st_m_v23.max_abs_err < 1e-6 && st_v_v23.max_abs_err < 1e-6;

    // Benchmark (3 warmup + 9 timed iterations)
    constexpr int n_warm = 3;
    constexpr int n_it = 9;
    std::vector<double> t_bl, t_v23;
    t_bl.reserve(n_it);
    t_v23.reserve(n_it);

    for (int it = -n_warm; it < n_it; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        baseline_adamw_unfused_4pass_fp32(N, p_bl.data(), g_buf.data(), m_bl.data(), v_bl.data(), it + n_warm + 1, cfg);
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 0) t_bl.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double ms_bl = median_ms(t_bl);

    for (int it = -n_warm; it < n_it; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        fused_adamw_avx2_omp(N, p_v23.data(), g_buf.data(), m_v23.data(), v_v23.data(), it + n_warm + 1, cfg);
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 0) t_v23.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double ms_v23 = median_ms(t_v23);

    // Minimum algorithmic bytes moved per step: read (p, g, m, v) + write (p, m, v) = 7 * N * 4 bytes
    const double algo_gb = 7.0 * static_cast<double>(N) * 4.0 / 1e9;
    const int nthreads = omp_get_max_threads();

    rows.push_back(AdamWBenchRow{
        "adamw_16m_params", "unfused_scalar_4pass_fp32", N, 1,
        ms_bl, 1.0, algo_gb / (ms_bl * 1e-3),
        st_p_bl.max_abs_err, st_m_bl.max_abs_err, st_v_bl.max_abs_err,
        st_p_bl.finite_ok && st_m_bl.finite_ok && st_v_bl.finite_ok, bl_ok
    });
    rows.push_back(AdamWBenchRow{
        "adamw_16m_params", "v23_fused_adamw_avx2_omp", N, nthreads,
        ms_v23, ms_bl / ms_v23, algo_gb / (ms_v23 * 1e-3),
        st_p_v23.max_abs_err, st_m_v23.max_abs_err, st_v_v23.max_abs_err,
        st_p_v23.finite_ok && st_m_v23.finite_ok && st_v_v23.finite_ok, v23_ok
    });

    std::printf(
        "%-26s | unfused_4pass=%.3f ms | v23_fused=%.3f ms (%.2fx, %.2f GB/s) | max_abs_err=%.3e | %s\n",
        "adamw_16m_params", ms_bl, ms_v23, ms_bl / ms_v23, algo_gb / (ms_v23 * 1e-3),
        st_p_v23.max_abs_err, v23_ok ? "PASS" : "FAIL"
    );
}

static ConvergenceResult run_10step_convergence() {
    constexpr int M = 32, N = 1024, K = 1024, r = 16;
    constexpr int steps = 10;
    const float alpha = 16.0f;
    const float scale = alpha / static_cast<float>(r);

    AdamWConfig cfg{};
    cfg.lr = 5e-3f;
    cfg.beta1 = 0.9f;
    cfg.beta2 = 0.999f;
    cfg.eps = 1e-8f;
    cfg.weight_decay = 0.01f;

    std::mt19937 rng(777);
    auto W_q4 = make_random_q4_weights(N, K, rng);
    auto X = make_random_f32(static_cast<size_t>(M) * K, 0.5f, rng);

    // Construct a learnable rank-16 target: Target = Y_base + scale * (X @ A_true^T) @ B_true^T
    auto A_true = make_random_f32(static_cast<size_t>(r) * K, 0.1f, rng);
    auto B_true = make_random_f32(static_cast<size_t>(N) * r, 0.1f, rng);
    std::vector<float> Target(static_cast<size_t>(M) * N, 0.0f);
    {
        std::vector<float> Y_base(static_cast<size_t>(M) * N);
        ref_q4_matmul(M, N, K, X.data(), W_q4.data(), Y_base.data());
        std::vector<float> H_true(static_cast<size_t>(M) * r, 0.0f);
        lora_down_proj_avx2_omp(M, K, r, X.data(), A_true.data(), H_true.data());
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int j = 0; j < r; ++j) {
                    acc += H_true[static_cast<size_t>(m) * r + j] * B_true[static_cast<size_t>(n) * r + j];
                }
                Target[static_cast<size_t>(m) * N + n] = Y_base[static_cast<size_t>(m) * N + n] + scale * acc;
            }
        }
    }

    // Initialize trainable LoRA parameters A (small random) and B (small random)
    auto A = make_random_f32(static_cast<size_t>(r) * K, 0.02f, rng);
    auto B = make_random_f32(static_cast<size_t>(N) * r, 0.02f, rng);
    std::vector<float> mA(static_cast<size_t>(r) * K, 0.0f);
    std::vector<float> vA(static_cast<size_t>(r) * K, 0.0f);
    std::vector<float> mB(static_cast<size_t>(N) * r, 0.0f);
    std::vector<float> vB(static_cast<size_t>(N) * r, 0.0f);

    QLoRAWorkspace ws;
    ws.ensure(M, N, K, r);

    ConvergenceResult res{};
    res.workload = "qlora_1024x1024_r16_m32";
    res.M = M; res.N = N; res.K = K; res.r = r;
    res.steps = steps;
    res.lr = cfg.lr;
    res.strictly_decreasing = true;
    res.finite_ok = true;

    for (int s = 1; s <= steps; ++s) {
        double loss = qlora_train_step_avx2_omp(
            M, N, K, r, scale,
            X.data(), W_q4.data(), Target.data(),
            A.data(), B.data(),
            mA.data(), vA.data(),
            mB.data(), vB.data(),
            s, ws, cfg
        );
        if (!std::isfinite(loss)) res.finite_ok = false;
        if (s > 1 && !(loss < res.losses.back())) res.strictly_decreasing = false;
        res.losses.push_back(loss);
    }

    res.loss_step_1 = res.losses.front();
    res.loss_step_10 = res.losses.back();
    res.loss_reduction_pct = 100.0 * (res.loss_step_1 - res.loss_step_10) / std::max(res.loss_step_1, 1e-12);
    res.verified = res.finite_ok && res.strictly_decreasing && (res.loss_step_10 < res.loss_step_1);

    std::printf(
        "10-step convergence        | step1=%.6f -> step10=%.6f (-%.2f%%) | strictly_decreasing=%s | %s\n",
        res.loss_step_1, res.loss_step_10, res.loss_reduction_pct,
        res.strictly_decreasing ? "true" : "false",
        res.verified ? "PASS" : "FAIL"
    );
    return res;
}

int main() {
    const int nthreads = omp_get_max_threads();
    std::printf("=== NorthStar-Kernel v23 QLoRA Training Step + Fused AVX2 AdamW (%d threads) ===\n", nthreads);

    std::vector<QLoRABenchRow> qlora_rows;
    run_qlora_workload("qlora_1024x1024_r16_m32", 32, 1024, 1024, 16, 5, 25, qlora_rows);
    run_qlora_workload("qlora_3072x3072_r16_m32", 32, 3072, 3072, 16, 5, 25, qlora_rows);

    std::vector<AdamWBenchRow> adamw_rows;
    run_adamw_16m_benchmark(adamw_rows);

    ConvergenceResult conv = run_10step_convergence();

    bool all_verified = conv.verified;
    for (const auto& r : qlora_rows) all_verified = all_verified && r.verified;
    for (const auto& r : adamw_rows) all_verified = all_verified && r.verified;

    // Write verified JSON leaderboard
    const std::string out_path = "/home/antigravity/northstar-kernel/results/leaderboard_v23_qlora_4t.json";
    std::ofstream ofs(out_path);
    ofs << std::fixed;
    ofs << "{\n";
    ofs << "  \"kernel\": \"v23_qlora_backprop_adamw\",\n";
    ofs << "  \"description\": \"QLoRA Training Step (Frozen Q4_0 Base Forward + Fused Zero-dY LoRA Backward + Single-Pass AVX2+OMP AdamW)\",\n";
    ofs << "  \"threads\": " << nthreads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";

    ofs << "  \"qlora_results\": [\n";
    for (size_t i = 0; i < qlora_rows.size(); ++i) {
        const auto& r = qlora_rows[i];
        ofs << "    {\"workload\":\"" << r.workload << "\""
            << ",\"impl\":\"" << r.impl << "\""
            << ",\"M\":" << r.M << ",\"N\":" << r.N << ",\"K\":" << r.K << ",\"r\":" << r.r
            << ",\"threads\":" << r.threads
            << ",\"median_ms\":" << std::setprecision(4) << r.median_ms
            << ",\"speedup_vs_openblas_unfused\":" << std::setprecision(3) << r.speedup_vs_openblas_unfused
            << ",\"speedup_vs_openblas_predequant\":" << std::setprecision(3) << r.speedup_vs_openblas_predequant
            << ",\"gflops\":" << std::setprecision(3) << r.gflops
            << ",\"da_nrmse\":" << std::scientific << std::setprecision(3) << r.da_nrmse
            << ",\"db_nrmse\":" << std::scientific << std::setprecision(3) << r.db_nrmse
            << ",\"da_max_abs_err\":" << std::scientific << std::setprecision(3) << r.da_max_abs_err
            << ",\"db_max_abs_err\":" << std::scientific << std::setprecision(3) << r.db_max_abs_err
            << ",\"loss_rel_err\":" << std::scientific << std::setprecision(3) << r.loss_rel_err
            << std::fixed
            << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
            << ",\"verified\":" << (r.verified ? "true" : "false")
            << "}" << (i + 1 < qlora_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"adamw_results\": [\n";
    for (size_t i = 0; i < adamw_rows.size(); ++i) {
        const auto& r = adamw_rows[i];
        ofs << "    {\"workload\":\"" << r.workload << "\""
            << ",\"impl\":\"" << r.impl << "\""
            << ",\"num_params\":" << r.num_params
            << ",\"threads\":" << r.threads
            << ",\"median_ms\":" << std::setprecision(4) << r.median_ms
            << ",\"speedup_vs_unfused\":" << std::setprecision(3) << r.speedup_vs_unfused
            << ",\"effective_gb_s\":" << std::setprecision(3) << r.effective_gb_s
            << ",\"max_abs_err_p\":" << std::scientific << std::setprecision(3) << r.max_abs_err_p
            << ",\"max_abs_err_m\":" << std::scientific << std::setprecision(3) << r.max_abs_err_m
            << ",\"max_abs_err_v\":" << std::scientific << std::setprecision(3) << r.max_abs_err_v
            << std::fixed
            << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
            << ",\"verified\":" << (r.verified ? "true" : "false")
            << "}" << (i + 1 < adamw_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"convergence_10step\": {\n";
    ofs << "    \"workload\": \"" << conv.workload << "\",\n";
    ofs << "    \"M\": " << conv.M << ", \"N\": " << conv.N << ", \"K\": " << conv.K << ", \"r\": " << conv.r << ",\n";
    ofs << "    \"steps\": " << conv.steps << ",\n";
    ofs << "    \"lr\": " << std::setprecision(4) << conv.lr << ",\n";
    ofs << "    \"loss_step_1\": " << std::setprecision(6) << conv.loss_step_1 << ",\n";
    ofs << "    \"loss_step_10\": " << std::setprecision(6) << conv.loss_step_10 << ",\n";
    ofs << "    \"loss_reduction_pct\": " << std::setprecision(3) << conv.loss_reduction_pct << ",\n";
    ofs << "    \"strictly_decreasing\": " << (conv.strictly_decreasing ? "true" : "false") << ",\n";
    ofs << "    \"finite_ok\": " << (conv.finite_ok ? "true" : "false") << ",\n";
    ofs << "    \"verified\": " << (conv.verified ? "true" : "false") << ",\n";
    ofs << "    \"losses\": [";
    for (size_t i = 0; i < conv.losses.size(); ++i) {
        ofs << std::setprecision(6) << conv.losses[i] << (i + 1 < conv.losses.size() ? ", " : "");
    }
    ofs << "]\n";
    ofs << "  }\n";
    ofs << "}\n";
    ofs.close();

    std::printf("Saved verified results to %s (all_verified=%s)\n", out_path.c_str(), all_verified ? "true" : "false");
    return all_verified ? 0 : 1;
}
