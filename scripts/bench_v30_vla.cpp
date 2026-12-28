// NorthStar-Kernel v10.0 Track 2 Benchmark & Verifier:
// Real-Time Physical AI / Vision-Language-Action (VLA) Diffusion Action-Chunking Control Head
//
// Compiles with:
//   g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra scripts/bench_v30_vla.cpp -o /tmp/bench_v30_vla
//
// Runs 100 consecutive live control ticks with OMP_NUM_THREADS=4, verifies:
//   - 100/100 ticks < 10.0 ms (100 Hz hard deadline) and < 100.0 ms (10 Hz deadline)
//   - 0 safety-barrier violations (pos in [-2.8, +2.8] rad, |a[t]-a[t-1]| <= 0.15 rad/step)
//   - Exact match vs ref_vla_action_chunk_fp64 (max_abs_err < 1e-4, NRMSE < 1e-5, 0 NaN/Inf)
// Saves verified JSON to /home/antigravity/northstar-kernel/results/leaderboard_v30_vla_4t.json.

#include "../oracle/oracle_vla.hpp"
#include "../kernels/v30_vla_action_head.hpp"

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
#include <string>
#include <vector>

using namespace northstar::oracle::vla;
using namespace northstar::kernels::v30;

struct LatencyStats {
    double p50_ms;
    double p95_ms;
    double p99_ms;
    double max_ms;
    double mean_ms;
    int    pass_100hz; // < 10.0 ms
    int    pass_10hz;  // < 100.0 ms
};

static LatencyStats compute_latency_stats(const std::vector<double>& raw_ms) {
    std::vector<double> s = raw_ms;
    std::sort(s.begin(), s.end());
    const int n = static_cast<int>(s.size());
    auto pct = [&](double p) -> double {
        int idx = static_cast<int>(std::ceil(p * static_cast<double>(n))) - 1;
        idx = std::max(0, std::min(n - 1, idx));
        return s[idx];
    };
    double sum = 0.0;
    int p100 = 0, p10 = 0;
    for (double v : raw_ms) {
        sum += v;
        if (v < 10.0)  ++p100;
        if (v < 100.0) ++p10;
    }
    return LatencyStats{
        pct(0.50),
        pct(0.95),
        pct(0.99),
        s.back(),
        sum / static_cast<double>(n),
        p100,
        p10
    };
}

static VlaWeights init_vla_weights(uint32_t seed) {
    std::mt19937 rng(seed);
    VlaWeights w;

    // Step 1: W_q [256, 14] + b_q [256]
    {
        std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(VLA_PROPRIO_DIM)));
        w.W_q.resize(static_cast<size_t>(VLA_D_MODEL) * VLA_PROPRIO_DIM);
        for (float& v : w.W_q) v = dist(rng);
        w.b_q.resize(VLA_D_MODEL);
        std::normal_distribution<float> bdist(0.0f, 0.05f);
        for (float& v : w.b_q) v = bdist(rng);
    }

    // Step 2 Layer 1: W1 [512, 400] -> Q8_0 [512 * 13], b1 [512]
    {
        std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(VLA_MLP_IN)));
        w.W1_q8.resize(static_cast<size_t>(VLA_MLP_HIDDEN) * VLA_MLP_IN_BLOCKS);
        std::vector<float> row(VLA_MLP_IN);
        for (int h = 0; h < VLA_MLP_HIDDEN; ++h) {
            for (float& v : row) v = dist(rng);
            quantize_row_q8(
                row.data(),
                VLA_MLP_IN,
                VLA_MLP_IN_PAD,
                w.W1_q8.data() + static_cast<size_t>(h) * VLA_MLP_IN_BLOCKS
            );
        }
        w.b1.resize(VLA_MLP_HIDDEN);
        std::normal_distribution<float> bdist(0.0f, 0.05f);
        for (float& v : w.b1) v = bdist(rng);
    }

    // Step 2 Layer 2: W2 [112, 512] -> Q8_0 [112 * 16], b2 [112]
    {
        std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(VLA_MLP_HIDDEN)));
        w.W2_q8.resize(static_cast<size_t>(VLA_MLP_OUT) * VLA_MLP_HIDDEN_BLOCKS);
        std::vector<float> row(VLA_MLP_HIDDEN);
        for (int o = 0; o < VLA_MLP_OUT; ++o) {
            for (float& v : row) v = dist(rng);
            quantize_row_q8(
                row.data(),
                VLA_MLP_HIDDEN,
                VLA_MLP_HIDDEN,
                w.W2_q8.data() + static_cast<size_t>(o) * VLA_MLP_HIDDEN_BLOCKS
            );
        }
        w.b2.resize(VLA_MLP_OUT);
        std::normal_distribution<float> bdist(0.0f, 0.05f);
        for (float& v : w.b2) v = bdist(rng);
    }

    return w;
}

struct ControlTickInput {
    std::vector<float> vision_tokens;     // [196 * 256]
    std::vector<float> proprio;           // [14]
    std::vector<float> action_chunk_init; // [16 * 7]
};

static std::vector<ControlTickInput> generate_live_ticks(int n_ticks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> vis_dist(0.0f, 0.7f);
    std::uniform_real_distribution<float> pos_dist(-2.5f, 2.5f);
    std::uniform_real_distribution<float> vel_dist(-1.0f, 1.0f);
    // Deliberately wide noisy trajectory initialization (+/- 3.5 rad) so the
    // Hard Safety-Barrier Clamp actively engages both position and velocity limits.
    std::normal_distribution<float> act_dist(0.0f, 1.4f);

    std::vector<ControlTickInput> ticks(n_ticks);
    for (int t = 0; t < n_ticks; ++t) {
        ticks[t].vision_tokens.resize(static_cast<size_t>(VLA_N_TOKENS) * VLA_D_MODEL);
        for (float& v : ticks[t].vision_tokens) v = vis_dist(rng);

        ticks[t].proprio.resize(VLA_PROPRIO_DIM);
        for (int j = 0; j < VLA_ACTION_DOF; ++j) {
            ticks[t].proprio[j]                  = pos_dist(rng);
            ticks[t].proprio[VLA_ACTION_DOF + j] = vel_dist(rng);
        }

        ticks[t].action_chunk_init.resize(VLA_ACTION_DIM);
        for (float& v : ticks[t].action_chunk_init) v = act_dist(rng);
    }
    return ticks;
}

int main() {
    constexpr int N_TICKS         = 100;
    constexpr int WARMUP_TICKS    = 10;
    constexpr double MAX_ABS_TOL  = 1e-4;
    constexpr double NRMSE_TOL    = 1e-5;

    const int n_threads = omp_get_max_threads();
    std::cout << "=== NorthStar-Kernel v10.0 Track 2: Real-Time VLA Action-Chunking Control Head ===\n";
    std::cout << "OMP_NUM_THREADS=" << n_threads
              << " | N_TICKS=" << N_TICKS
              << " | Vision=[196,256] | Proprio=[14] | ActionChunk=[16,7] | FlowSteps=4\n";

    const VlaWeights weights = init_vla_weights(20261228u);
    const auto ticks = generate_live_ticks(N_TICKS, 424242u);

    // 1. Compute exact FP64 reference trajectories for all 100 ticks
    std::vector<std::vector<float>> ref_outs(N_TICKS, std::vector<float>(VLA_ACTION_DIM, 0.0f));
    int64_t ref_safety_violations = 0;
    for (int k = 0; k < N_TICKS; ++k) {
        ref_vla_action_chunk_fp64(
            ticks[k].vision_tokens.data(),
            ticks[k].proprio.data(),
            ticks[k].action_chunk_init.data(),
            weights,
            ref_outs[k].data()
        );
        auto sc = check_safety_barrier(ref_outs[k].data());
        ref_safety_violations += sc.total_violations;
    }

    // 2. Benchmark & verify naive scalar FP32 baseline (100 consecutive ticks)
    std::vector<std::vector<float>> scalar_outs(N_TICKS, std::vector<float>(VLA_ACTION_DIM, 0.0f));
    std::vector<double> scalar_lat_ms(N_TICKS, 0.0);
    for (int w = 0; w < WARMUP_TICKS; ++w) {
        baseline_vla_scalar_fp32(
            ticks[w % N_TICKS].vision_tokens.data(),
            ticks[w % N_TICKS].proprio.data(),
            ticks[w % N_TICKS].action_chunk_init.data(),
            weights,
            scalar_outs[0].data()
        );
    }
    for (int k = 0; k < N_TICKS; ++k) {
        auto t0 = std::chrono::steady_clock::now();
        baseline_vla_scalar_fp32(
            ticks[k].vision_tokens.data(),
            ticks[k].proprio.data(),
            ticks[k].action_chunk_init.data(),
            weights,
            scalar_outs[k].data()
        );
        auto t1 = std::chrono::steady_clock::now();
        scalar_lat_ms[k] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    const LatencyStats scalar_stats = compute_latency_stats(scalar_lat_ms);

    // 3. Benchmark & verify v30 AVX2+FMA+OpenMP kernel (100 consecutive ticks)
    std::vector<std::vector<float>> v30_outs(N_TICKS, std::vector<float>(VLA_ACTION_DIM, 0.0f));
    std::vector<double> v30_lat_ms(N_TICKS, 0.0);
    for (int w = 0; w < WARMUP_TICKS; ++w) {
        vla_control_step_avx2_omp(
            ticks[w % N_TICKS].vision_tokens.data(),
            ticks[w % N_TICKS].proprio.data(),
            ticks[w % N_TICKS].action_chunk_init.data(),
            weights,
            v30_outs[0].data()
        );
    }
    for (int k = 0; k < N_TICKS; ++k) {
        auto t0 = std::chrono::steady_clock::now();
        vla_control_step_avx2_omp(
            ticks[k].vision_tokens.data(),
            ticks[k].proprio.data(),
            ticks[k].action_chunk_init.data(),
            weights,
            v30_outs[k].data()
        );
        auto t1 = std::chrono::steady_clock::now();
        v30_lat_ms[k] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    const LatencyStats v30_stats = compute_latency_stats(v30_lat_ms);

    // 4. Evaluate accuracy & safety barriers across all 100 ticks
    auto eval_all_ticks = [&](
        const std::vector<std::vector<float>>& cand,
        double& out_max_abs,
        double& out_nrmse,
        int64_t& out_nan_inf,
        int64_t& out_safety_viol,
        float& out_max_pos,
        float& out_max_vel
    ) {
        out_max_abs = 0.0;
        out_nan_inf = 0;
        out_safety_viol = 0;
        out_max_pos = 0.0f;
        out_max_vel = 0.0f;
        double sq_err_sum = 0.0;
        double sq_ref_sum = 0.0;
        size_t total_elems = 0;

        for (int k = 0; k < N_TICKS; ++k) {
            auto vr = verify_arrays(cand[k].data(), ref_outs[k].data(), VLA_ACTION_DIM, MAX_ABS_TOL, 1.0);
            if (vr.max_abs_err > out_max_abs) out_max_abs = vr.max_abs_err;
            out_nan_inf += vr.nan_or_inf_count;
            sq_err_sum += vr.rmse * vr.rmse * static_cast<double>(VLA_ACTION_DIM);
            for (float r : ref_outs[k]) {
                sq_ref_sum += static_cast<double>(r) * static_cast<double>(r);
            }
            total_elems += VLA_ACTION_DIM;

            auto sc = check_safety_barrier(cand[k].data());
            out_safety_viol += sc.total_violations;
            if (sc.max_abs_pos > out_max_pos) out_max_pos = sc.max_abs_pos;
            if (sc.max_abs_vel > out_max_vel) out_max_vel = sc.max_abs_vel;
        }
        double rmse = std::sqrt(sq_err_sum / static_cast<double>(total_elems));
        double rms_ref = std::sqrt(sq_ref_sum / static_cast<double>(total_elems));
        out_nrmse = (rms_ref > 1e-12) ? (rmse / rms_ref) : rmse;
    };

    double scalar_max_abs = 0.0, scalar_nrmse = 0.0;
    int64_t scalar_nan_inf = 0, scalar_safety_viol = 0;
    float scalar_max_pos = 0.0f, scalar_max_vel = 0.0f;
    eval_all_ticks(scalar_outs, scalar_max_abs, scalar_nrmse, scalar_nan_inf,
                   scalar_safety_viol, scalar_max_pos, scalar_max_vel);

    double v30_max_abs = 0.0, v30_nrmse = 0.0;
    int64_t v30_nan_inf = 0, v30_safety_viol = 0;
    float v30_max_pos = 0.0f, v30_max_vel = 0.0f;
    eval_all_ticks(v30_outs, v30_max_abs, v30_nrmse, v30_nan_inf,
                   v30_safety_viol, v30_max_pos, v30_max_vel);

    const double speedup_p50  = scalar_stats.p50_ms  / v30_stats.p50_ms;
    const double speedup_p95  = scalar_stats.p95_ms  / v30_stats.p95_ms;
    const double speedup_p99  = scalar_stats.p99_ms  / v30_stats.p99_ms;
    const double speedup_mean = scalar_stats.mean_ms / v30_stats.mean_ms;

    const double compliance_100hz_pct = 100.0 * static_cast<double>(v30_stats.pass_100hz) / static_cast<double>(N_TICKS);
    const double compliance_10hz_pct  = 100.0 * static_cast<double>(v30_stats.pass_10hz)  / static_cast<double>(N_TICKS);

    const bool v30_passed = (v30_stats.pass_100hz == N_TICKS) &&
                            (v30_safety_viol == 0) &&
                            (ref_safety_violations == 0) &&
                            (v30_nan_inf == 0) &&
                            (v30_max_abs < MAX_ABS_TOL) &&
                            (v30_nrmse < NRMSE_TOL);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n--- 100-Tick Live Control Loop Latency (ms) ---\n";
    std::cout << "Baseline Scalar FP32 (1T): p50=" << scalar_stats.p50_ms
              << " ms | p95=" << scalar_stats.p95_ms
              << " ms | p99=" << scalar_stats.p99_ms
              << " ms | max=" << scalar_stats.max_ms
              << " ms | mean=" << scalar_stats.mean_ms << " ms\n";
    std::cout << "v30 AVX2+FMA+OMP (" << n_threads << "T):     p50=" << v30_stats.p50_ms
              << " ms | p95=" << v30_stats.p95_ms
              << " ms | p99=" << v30_stats.p99_ms
              << " ms | max=" << v30_stats.max_ms
              << " ms | mean=" << v30_stats.mean_ms << " ms\n";
    std::cout << "Speedup vs Scalar:         p50=" << std::setprecision(2) << speedup_p50 << "x"
              << " | p95=" << speedup_p95 << "x"
              << " | p99=" << speedup_p99 << "x"
              << " | mean=" << speedup_mean << "x\n";
    std::cout << "100 Hz (<10ms) Compliance: " << v30_stats.pass_100hz << "/" << N_TICKS
              << " (" << compliance_100hz_pct << "%)"
              << " | 10 Hz (<100ms): " << v30_stats.pass_10hz << "/" << N_TICKS
              << " (" << compliance_10hz_pct << "%)\n";
    std::cout << "Effective Control Rate:    p50=" << (1000.0 / v30_stats.p50_ms) << " Hz"
              << " | p99=" << (1000.0 / v30_stats.p99_ms) << " Hz\n";
    std::cout << "Safety Barrier (11,200 cmds): violations=" << v30_safety_viol
              << " | max|pos|=" << std::setprecision(4) << v30_max_pos << " rad (<=2.8)"
              << " | max|vel|=" << v30_max_vel << " rad/step (<=0.15)\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "Accuracy vs FP64 Oracle:   max_abs_err=" << v30_max_abs
              << " (<1e-4) | NRMSE=" << v30_nrmse
              << " (<1e-5) | NaN/Inf=" << v30_nan_inf
              << " | ALL_PASSED=" << (v30_passed ? "TRUE" : "FALSE") << "\n";

    // 5. Write verified JSON to results/leaderboard_v30_vla_4t.json
    const std::string out_path = "/home/antigravity/northstar-kernel/results/leaderboard_v30_vla_4t.json";
    std::ofstream jf(out_path);
    if (!jf) {
        std::cerr << "ERROR: Failed to open " << out_path << " for writing!\n";
        return 1;
    }
    jf << "{\n";
    jf << "  \"track\": \"Track 2 — Real-Time Physical AI / VLA Diffusion Action-Chunking Control Head (v30_vla_action_head)\",\n";
    jf << "  \"kernel\": \"v30_vla_action_head\",\n";
    jf << "  \"threads\": " << n_threads << ",\n";
    jf << "  \"n_ticks\": " << N_TICKS << ",\n";
    jf << "  \"vla_config\": {\n";
    jf << "    \"vision_tokens\": [" << VLA_N_TOKENS << ", " << VLA_D_MODEL << "],\n";
    jf << "    \"proprio_dim\": " << VLA_PROPRIO_DIM << ",\n";
    jf << "    \"action_chunk\": [" << VLA_CHUNK_STEPS << ", " << VLA_ACTION_DOF << "],\n";
    jf << "    \"mlp_dims\": [" << VLA_MLP_IN << ", " << VLA_MLP_HIDDEN << ", " << VLA_MLP_OUT << "],\n";
    jf << "    \"weight_quant\": \"Q8_0\",\n";
    jf << "    \"flow_matching_steps\": " << VLA_FLOW_STEPS << ",\n";
    jf << "    \"flow_dt\": " << std::fixed << std::setprecision(2) << VLA_FLOW_DT << ",\n";
    jf << "    \"pos_limit_rad\": " << VLA_POS_LIMIT << ",\n";
    jf << "    \"vel_limit_rad_per_step\": " << VLA_VEL_LIMIT << "\n";
    jf << "  },\n";
    jf << "  \"deadlines_ms\": {\"hz_100\": 10.0, \"hz_10\": 100.0},\n";
    jf << "  \"tolerances\": {\"max_abs_err\": 1.00e-04, \"nrmse\": 1.00e-05},\n";
    jf << "  \"all_passed\": " << (v30_passed ? "true" : "false") << ",\n";
    jf << "  \"baseline_scalar_fp32\": {\n";
    jf << std::fixed << std::setprecision(4);
    jf << "    \"threads\": 1,\n";
    jf << "    \"p50_ms\": " << scalar_stats.p50_ms << ",\n";
    jf << "    \"p95_ms\": " << scalar_stats.p95_ms << ",\n";
    jf << "    \"p99_ms\": " << scalar_stats.p99_ms << ",\n";
    jf << "    \"max_ms\": " << scalar_stats.max_ms << ",\n";
    jf << "    \"mean_ms\": " << scalar_stats.mean_ms << ",\n";
    jf << "    \"deadline_100hz_passed\": " << scalar_stats.pass_100hz << ",\n";
    jf << "    \"deadline_100hz_pct\": " << std::setprecision(2) << (100.0 * scalar_stats.pass_100hz / N_TICKS) << ",\n";
    jf << "    \"safety_violations\": " << scalar_safety_viol << ",\n";
    jf << std::scientific << std::setprecision(3);
    jf << "    \"max_abs_err\": " << scalar_max_abs << ",\n";
    jf << "    \"nrmse\": " << scalar_nrmse << ",\n";
    jf << "    \"nan_or_inf\": " << scalar_nan_inf << "\n";
    jf << "  },\n";
    jf << "  \"v30_avx2_omp\": {\n";
    jf << std::fixed << std::setprecision(4);
    jf << "    \"threads\": " << n_threads << ",\n";
    jf << "    \"p50_ms\": " << v30_stats.p50_ms << ",\n";
    jf << "    \"p95_ms\": " << v30_stats.p95_ms << ",\n";
    jf << "    \"p99_ms\": " << v30_stats.p99_ms << ",\n";
    jf << "    \"max_ms\": " << v30_stats.max_ms << ",\n";
    jf << "    \"mean_ms\": " << v30_stats.mean_ms << ",\n";
    jf << std::setprecision(2);
    jf << "    \"speedup_vs_scalar_p50\": " << speedup_p50 << ",\n";
    jf << "    \"speedup_vs_scalar_p95\": " << speedup_p95 << ",\n";
    jf << "    \"speedup_vs_scalar_p99\": " << speedup_p99 << ",\n";
    jf << "    \"speedup_vs_scalar_mean\": " << speedup_mean << ",\n";
    jf << "    \"deadline_100hz_passed\": " << v30_stats.pass_100hz << ",\n";
    jf << "    \"deadline_100hz_pct\": " << compliance_100hz_pct << ",\n";
    jf << "    \"deadline_10hz_passed\": " << v30_stats.pass_10hz << ",\n";
    jf << "    \"deadline_10hz_pct\": " << compliance_10hz_pct << ",\n";
    jf << "    \"effective_hz_p50\": " << (1000.0 / v30_stats.p50_ms) << ",\n";
    jf << "    \"effective_hz_p99\": " << (1000.0 / v30_stats.p99_ms) << ",\n";
    jf << "    \"safety_violations\": " << v30_safety_viol << ",\n";
    jf << std::setprecision(4);
    jf << "    \"max_abs_pos_rad\": " << v30_max_pos << ",\n";
    jf << "    \"max_abs_vel_rad_per_step\": " << v30_max_vel << ",\n";
    jf << std::scientific << std::setprecision(3);
    jf << "    \"max_abs_err\": " << v30_max_abs << ",\n";
    jf << "    \"nrmse\": " << v30_nrmse << ",\n";
    jf << "    \"nan_or_inf\": " << v30_nan_inf << ",\n";
    jf << "    \"passed\": " << (v30_passed ? "true" : "false") << "\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();

    std::cout << "Saved JSON -> " << out_path << "\n";
    return v30_passed ? 0 : 1;
}
