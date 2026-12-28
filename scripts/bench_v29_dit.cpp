// Benchmark & strict FP64 verification harness for NorthStar-Kernel v10.0 Track 1:
//   Diffusion Transformer (DiT-XL/2) adaLN-Zero + Flow-Matching Heun ODE Stepper
//
// Workloads (4T AVX2+FMA+OpenMP):
//   1) dit_xl2_adaln_b4_t256_d1152      (B=4, N_tok=256,  D=1152 — DiT-XL/2 256x256 latent)
//   2) dit_xl2_adaln_b4_t1024_d1152     (B=4, N_tok=1024, D=1152 — DiT-XL/2 512x512 latent)
//   3) dit_xl2_gated_res_b4_t256_d1152  (B=4, N_tok=256,  D=1152 — DiT-XL/2 gated residual)
//   4) dit_xl2_gated_res_b4_t1024_d1152 (B=4, N_tok=1024, D=1152 — DiT-XL/2 gated residual)
//   5) flow_heun_4m_latents             (N=4,194,304 latents — SD3/Flux video-frame batch)
//
// Verifies EVERY stage against exact FP64 oracles:
//   max_abs_err < 1e-5, NRMSE < 1e-6, zero NaN/Inf.

#include "../oracle/oracle_dit.hpp"
#include "../kernels/v29_dit_flow_matching.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::kernels::v29;

struct AlignedBuffer {
    float* ptr = nullptr;
    size_t count = 0;

    explicit AlignedBuffer(size_t n) : count(n) {
        size_t bytes = ((n * sizeof(float) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        ptr = static_cast<float*>(std::aligned_alloc(64, bytes));
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, bytes);
    }
    ~AlignedBuffer() { std::free(ptr); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    float* data() noexcept { return ptr; }
    const float* data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

struct StageResult {
    std::string stage;
    std::string shape;
    double bytes_transferred;
    double scalar_ms;
    double v29_ms;
    double speedup;
    double scalar_gb_s;
    double v29_gb_s;
    double max_abs_err;
    double nrmse;
    int64_t nan_or_inf;
    bool passed;
};

template <typename Fn>
static double measure_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void eval_accuracy(
    const float* cand,
    const float* ref,
    size_t n,
    double max_abs_tol,
    double nrmse_tol,
    double& out_max_abs,
    double& out_nrmse,
    int64_t& out_nan_inf,
    bool& out_passed
) {
    auto vr = verify_arrays(cand, ref, n, max_abs_tol, 1.0);
    double sq_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        sq_ref += r * r;
    }
    const double rms_ref = std::sqrt(sq_ref / static_cast<double>(n));
    out_max_abs = vr.max_abs_err;
    out_nrmse   = (rms_ref > 1e-12) ? (vr.rmse / rms_ref) : vr.rmse;
    out_nan_inf = vr.nan_or_inf_count;
    out_passed  = (out_nan_inf == 0) && (out_max_abs < max_abs_tol) && (out_nrmse < nrmse_tol);
}

static StageResult run_adaln_stage(
    const std::string& name,
    int B,
    int N_tok,
    int D,
    std::mt19937& rng,
    double max_abs_tol,
    double nrmse_tol,
    int warmup,
    int iters
) {
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(N_tok) * static_cast<size_t>(D);
    const size_t cond_n = static_cast<size_t>(B) * static_cast<size_t>(D);
    constexpr float EPS = 1e-6f;

    AlignedBuffer X(total), Out_ref(total), Out_scalar(total), Out_v29(total);
    AlignedBuffer shift(cond_n), scale(cond_n);

    std::normal_distribution<float> x_dist(0.15f, 1.25f);
    std::normal_distribution<float> c_dist(0.0f, 0.25f);
    for (size_t i = 0; i < total; ++i) X.data()[i] = x_dist(rng);
    for (size_t i = 0; i < cond_n; ++i) {
        shift.data()[i] = c_dist(rng);
        scale.data()[i] = c_dist(rng);
    }

    // Exact FP64 oracle
    ref_adaln_zero_modulate_fp64(B, N_tok, D, X.data(), shift.data(), scale.data(), Out_ref.data(), EPS);

    // Run once for accuracy check
    dit_adaln_zero_modulate_avx2_omp(B, N_tok, D, X.data(), shift.data(), scale.data(), Out_v29.data(), EPS);
    baseline_adaln_scalar_fp32(B, N_tok, D, X.data(), shift.data(), scale.data(), Out_scalar.data(), EPS);

    StageResult res{};
    res.stage = name;
    res.shape = "B=" + std::to_string(B) + ",T=" + std::to_string(N_tok) + ",D=" + std::to_string(D);
    eval_accuracy(Out_v29.data(), Out_ref.data(), total, max_abs_tol, nrmse_tol,
                  res.max_abs_err, res.nrmse, res.nan_or_inf, res.passed);

    // Verify scalar baseline also has no NaN/Inf
    double s_abs = 0.0, s_nrmse = 0.0;
    int64_t s_nan = 0;
    bool s_ok = false;
    eval_accuracy(Out_scalar.data(), Out_ref.data(), total, 1e-4, 1e-5, s_abs, s_nrmse, s_nan, s_ok);
    if (s_nan != 0) res.passed = false;

    // Benchmark
    res.scalar_ms = measure_median_ms([&]() {
        baseline_adaln_scalar_fp32(B, N_tok, D, X.data(), shift.data(), scale.data(), Out_scalar.data(), EPS);
    }, 3, std::max(7, iters / 3));

    res.v29_ms = measure_median_ms([&]() {
        dit_adaln_zero_modulate_avx2_omp(B, N_tok, D, X.data(), shift.data(), scale.data(), Out_v29.data(), EPS);
    }, warmup, iters);

    // Algorithmic minimum bytes: read X, shift, scale + write Out
    res.bytes_transferred = static_cast<double>(2 * total + 2 * cond_n) * sizeof(float);
    res.speedup     = res.scalar_ms / res.v29_ms;
    res.scalar_gb_s = res.bytes_transferred / (res.scalar_ms * 1e6);
    res.v29_gb_s    = res.bytes_transferred / (res.v29_ms * 1e6);
    return res;
}

static StageResult run_gated_residual_stage(
    const std::string& name,
    int B,
    int N_tok,
    int D,
    std::mt19937& rng,
    double max_abs_tol,
    double nrmse_tol,
    int warmup,
    int iters
) {
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(N_tok) * static_cast<size_t>(D);
    const size_t cond_n = static_cast<size_t>(B) * static_cast<size_t>(D);

    AlignedBuffer X_init(total), Y(total), gate(cond_n);
    AlignedBuffer X_ref(total), X_scalar(total), X_v29(total);

    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::normal_distribution<float> g_dist(0.0f, 0.2f);
    for (size_t i = 0; i < total; ++i) {
        X_init.data()[i] = dist(rng);
        Y.data()[i]      = dist(rng);
    }
    for (size_t i = 0; i < cond_n; ++i) gate.data()[i] = g_dist(rng);

    std::memcpy(X_ref.data(),    X_init.data(), total * sizeof(float));
    std::memcpy(X_scalar.data(), X_init.data(), total * sizeof(float));
    std::memcpy(X_v29.data(),    X_init.data(), total * sizeof(float));

    // Exact FP64 oracle
    ref_adaln_gated_residual_fp64(B, N_tok, D, X_ref.data(), Y.data(), gate.data());

    // Run once for accuracy verification
    dit_adaln_gated_residual_avx2_omp(B, N_tok, D, X_v29.data(), Y.data(), gate.data());
    baseline_adaln_gated_residual_scalar_fp32(B, N_tok, D, X_scalar.data(), Y.data(), gate.data());

    StageResult res{};
    res.stage = name;
    res.shape = "B=" + std::to_string(B) + ",T=" + std::to_string(N_tok) + ",D=" + std::to_string(D);
    eval_accuracy(X_v29.data(), X_ref.data(), total, max_abs_tol, nrmse_tol,
                  res.max_abs_err, res.nrmse, res.nan_or_inf, res.passed);

    // Benchmark (in-place accumulation; scale gate small enough to stay finite over iters)
    std::memcpy(X_scalar.data(), X_init.data(), total * sizeof(float));
    res.scalar_ms = measure_median_ms([&]() {
        baseline_adaln_gated_residual_scalar_fp32(B, N_tok, D, X_scalar.data(), Y.data(), gate.data());
    }, 3, std::max(7, iters / 3));

    std::memcpy(X_v29.data(), X_init.data(), total * sizeof(float));
    res.v29_ms = measure_median_ms([&]() {
        dit_adaln_gated_residual_avx2_omp(B, N_tok, D, X_v29.data(), Y.data(), gate.data());
    }, warmup, iters);

    // Algorithmic minimum bytes: read X, Y, gate + write X
    res.bytes_transferred = static_cast<double>(3 * total + cond_n) * sizeof(float);
    res.speedup     = res.scalar_ms / res.v29_ms;
    res.scalar_gb_s = res.bytes_transferred / (res.scalar_ms * 1e6);
    res.v29_gb_s    = res.bytes_transferred / (res.v29_ms * 1e6);
    return res;
}

static StageResult run_heun_stage(
    const std::string& name,
    size_t N,
    std::mt19937& rng,
    double max_abs_tol,
    double nrmse_tol,
    int warmup,
    int iters
) {
    constexpr float DT = 0.04f; // 25-step Flow-Matching ODE schedule (1 / 25)

    AlignedBuffer x_t(N), v1(N), v2(N), x_ref(N), x_scalar(N), x_v29(N);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < N; ++i) {
        x_t.data()[i] = dist(rng);
        v1.data()[i]  = dist(rng);
        v2.data()[i]  = dist(rng);
    }

    // Exact FP64 oracle
    ref_flow_heun_step_fp64(N, x_t.data(), v1.data(), v2.data(), DT, x_ref.data());

    // Run once for accuracy check
    flow_matching_heun_step_avx2_omp(N, x_t.data(), v1.data(), v2.data(), DT, x_v29.data());
    baseline_heun_scalar_fp32(N, x_t.data(), v1.data(), v2.data(), DT, x_scalar.data());

    StageResult res{};
    res.stage = name;
    res.shape = "N=" + std::to_string(N);
    eval_accuracy(x_v29.data(), x_ref.data(), N, max_abs_tol, nrmse_tol,
                  res.max_abs_err, res.nrmse, res.nan_or_inf, res.passed);

    // Benchmark
    res.scalar_ms = measure_median_ms([&]() {
        baseline_heun_scalar_fp32(N, x_t.data(), v1.data(), v2.data(), DT, x_scalar.data());
    }, 3, std::max(7, iters / 3));

    res.v29_ms = measure_median_ms([&]() {
        flow_matching_heun_step_avx2_omp(N, x_t.data(), v1.data(), v2.data(), DT, x_v29.data());
    }, warmup, iters);

    // Algorithmic minimum bytes: read x_t, v1, v2 + write x_next
    res.bytes_transferred = static_cast<double>(4 * N) * sizeof(float);
    res.speedup     = res.scalar_ms / res.v29_ms;
    res.scalar_gb_s = res.bytes_transferred / (res.scalar_ms * 1e6);
    res.v29_gb_s    = res.bytes_transferred / (res.v29_ms * 1e6);
    return res;
}

int main() {
    constexpr double MAX_ABS_TOL = 1e-5;
    constexpr double NRMSE_TOL   = 1e-6;

    const int threads = omp_get_max_threads();
    std::mt19937 rng(20261228);

    std::vector<StageResult> results;
    results.push_back(run_adaln_stage("dit_xl2_adaln_b4_t256_d1152",      4,  256, 1152, rng, MAX_ABS_TOL, NRMSE_TOL, 10, 41));
    results.push_back(run_adaln_stage("dit_xl2_adaln_b4_t1024_d1152",     4, 1024, 1152, rng, MAX_ABS_TOL, NRMSE_TOL,  5, 25));
    results.push_back(run_gated_residual_stage("dit_xl2_gated_res_b4_t256_d1152",  4,  256, 1152, rng, MAX_ABS_TOL, NRMSE_TOL, 10, 41));
    results.push_back(run_gated_residual_stage("dit_xl2_gated_res_b4_t1024_d1152", 4, 1024, 1152, rng, MAX_ABS_TOL, NRMSE_TOL,  5, 25));
    results.push_back(run_heun_stage("flow_heun_4m_latents", 4194304ULL, rng, MAX_ABS_TOL, NRMSE_TOL, 5, 25));

    bool all_passed = true;
    for (const auto& r : results) {
        if (!r.passed) all_passed = false;
    }

    std::cout << "=== NorthStar-Kernel v10.0 Track 1: DiT-XL/2 adaLN-Zero & Flow-Matching Heun ("
              << threads << "T AVX2+FMA+OpenMP) ===\n";
    std::cout << std::left << std::setw(34) << "Stage"
              << std::right << std::setw(11) << "Scalar(ms)"
              << std::setw(10) << "v29(ms)"
              << std::setw(10) << "Speedup"
              << std::setw(10) << "v29 GB/s"
              << std::setw(13) << "max_abs_err"
              << std::setw(13) << "NRMSE"
              << std::setw(8) << "Status" << "\n";
    std::cout << std::string(109, '-') << "\n";

    for (const auto& r : results) {
        std::cout << std::left << std::setw(34) << r.stage
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(11) << r.scalar_ms
                  << std::setw(10) << r.v29_ms
                  << std::setprecision(2) << std::setw(9) << r.speedup << "x"
                  << std::setprecision(2) << std::setw(10) << r.v29_gb_s
                  << std::scientific << std::setprecision(3)
                  << std::setw(13) << r.max_abs_err
                  << std::setw(13) << r.nrmse
                  << std::setw(8) << (r.passed ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "ALL_PASSED: " << (all_passed ? "true" : "false") << "\n";

    // Write verified JSON leaderboard
    const std::string out_path = "/home/antigravity/northstar-kernel/results/leaderboard_v29_dit_4t.json";
    std::ofstream ofs(out_path);
    ofs << "{\n";
    ofs << "  \"track\": \"Track 1 — DiT-XL/2 adaLN-Zero & Flow-Matching Heun ODE Stepper (v29_dit_flow_matching)\",\n";
    ofs << "  \"kernel\": \"v29_dit_flow_matching\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"tolerances\": {\"max_abs_err\": 1.00e-05, \"nrmse\": 1.00e-06},\n";
    ofs << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    ofs << "  \"stages\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {"
            << "\"stage\":\"" << r.stage << "\","
            << "\"shape\":\"" << r.shape << "\","
            << "\"bytes_mb\":" << std::fixed << std::setprecision(2) << (r.bytes_transferred / (1024.0 * 1024.0)) << ","
            << "\"scalar_ms\":" << std::fixed << std::setprecision(4) << r.scalar_ms << ","
            << "\"v29_ms\":" << std::fixed << std::setprecision(4) << r.v29_ms << ","
            << "\"speedup\":" << std::fixed << std::setprecision(2) << r.speedup << ","
            << "\"scalar_gb_s\":" << std::fixed << std::setprecision(2) << r.scalar_gb_s << ","
            << "\"v29_gb_s\":" << std::fixed << std::setprecision(2) << r.v29_gb_s << ","
            << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err << ","
            << "\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse << ","
            << "\"nan_or_inf\":" << r.nan_or_inf << ","
            << "\"passed\":" << (r.passed ? "true" : "false")
            << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    return all_passed ? 0 : 1;
}
