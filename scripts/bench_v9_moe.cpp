// NorthStar-Kernel v3.0 — Track 1: Sparse Mixture-of-Experts (MoE) Top-2 / 8-Expert FFN Benchmark
// Evaluates v9::moe_ffn_q4_avx2_omp (grouped Q4_0/Q8_0 AVX2+FMA+OpenMP) head-to-head against
// real OpenBLAS FP32 per-token sparse expert baseline and exact FP64 reference oracle.
//
// Proportions: E=8, top_k=2, D=2048, FFN_e=5632 (Mixtral / Qwen-MoE style)

#include "../oracle/oracle_moe.hpp"
#include "../kernels/v9_moe_grouped_q4_q8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::kernels::v9;

struct MoeScenario {
    std::string name;
    int M;
    int E;
    int top_k;
    int D;
    int FFN;
    int warmup;
    int iters;
};

struct MoeBenchRow {
    std::string scenario;
    int M;
    int E;
    int top_k;
    int D;
    int FFN;
    double baseline_openblas_fp32_ms;
    double v9_moe_q4_ms;
    double speedup_vs_openblas_fp32;
    double baseline_tok_s;
    double v9_tok_s;
    double v9_effective_gflops;
    double baseline_routing_agreement_pct;
    double baseline_nrmse;
    double v9_routing_agreement_pct;
    double v9_nrmse;
    double v9_max_abs_err;
    int64_t v9_nan_or_inf;
    bool verified;
    std::vector<int> expert_counts;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    const std::string out_json = (argc > 1)
        ? argv[1]
        : "/home/antigravity/northstar-kernel/results/leaderboard_v9_moe_4t.json";

    const int threads = omp_get_max_threads();
    constexpr int E = 8;
    constexpr int TOP_K = 2;
    constexpr int D = 2048;
    constexpr int FFN = 5632;
    constexpr int NB_D = D / Q4_BLOCK_SIZE;
    constexpr int NB_F = FFN / Q4_BLOCK_SIZE;

    std::cout << "=== NorthStar-Kernel v9 Sparse MoE Top-2 / 8-Expert FFN Benchmark ===\n";
    std::cout << "Config: E=" << E << ", top_k=" << TOP_K << ", D=" << D
              << ", FFN_e=" << FFN << ", OMP threads=" << threads << "\n\n";

    // Deterministic RNG for weights
    std::mt19937 rng(202604);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_router(-0.05f, 0.05f);
    std::uniform_real_distribution<float> dist_u01(0.0f, 1.0f);
    std::uniform_int_distribution<int> dist_i4(-8, 7);

    // Router weights [E, D]
    std::vector<float> W_router(static_cast<size_t>(E) * D);
    for (auto& v : W_router) v = dist_router(rng);

    // Allocate Q4_0 and pre-dequantized FP32 weights for all E=8 experts
    std::vector<std::vector<Q4Block>> W_gate_q4_store(E);
    std::vector<std::vector<Q4Block>> W_up_q4_store(E);
    std::vector<std::vector<Q4Block>> W_down_q4_store(E);

    std::vector<std::vector<float>> W_gate_fp32_store(E);
    std::vector<std::vector<float>> W_up_fp32_store(E);
    std::vector<std::vector<float>> W_down_fp32_store(E);

    std::vector<const Q4Block*> W_gate_q4_ptrs(E), W_up_q4_ptrs(E), W_down_q4_ptrs(E);
    std::vector<const float*> W_gate_fp32_ptrs(E), W_up_fp32_ptrs(E), W_down_fp32_ptrs(E);

    auto init_q4_matrix = [&](std::vector<Q4Block>& dst_q4, std::vector<float>& dst_fp32,
                              int N, int K, float scale_base) {
        const int nb = K / Q4_BLOCK_SIZE;
        dst_q4.resize(static_cast<size_t>(N) * nb);
        dst_fp32.resize(static_cast<size_t>(N) * K);
        for (auto& blk : dst_q4) {
            const float s = scale_base * (0.5f + dist_u01(rng));
            int8_t qv[Q4_BLOCK_SIZE];
            for (int i = 0; i < Q4_BLOCK_SIZE; ++i) qv[i] = static_cast<int8_t>(dist_i4(rng));
            blk = pack_q4_block(s, qv);
        }
        dequant_q4_to_fp32(N, K, dst_q4.data(), dst_fp32.data());
    };

    for (int e = 0; e < E; ++e) {
        init_q4_matrix(W_gate_q4_store[e], W_gate_fp32_store[e], FFN, D, 0.01f);
        init_q4_matrix(W_up_q4_store[e],   W_up_fp32_store[e],   FFN, D, 0.01f);
        init_q4_matrix(W_down_q4_store[e], W_down_fp32_store[e], D, FFN, 0.005f);

        W_gate_q4_ptrs[e]   = W_gate_q4_store[e].data();
        W_up_q4_ptrs[e]     = W_up_q4_store[e].data();
        W_down_q4_ptrs[e]   = W_down_q4_store[e].data();
        W_gate_fp32_ptrs[e] = W_gate_fp32_store[e].data();
        W_up_fp32_ptrs[e]   = W_up_fp32_store[e].data();
        W_down_fp32_ptrs[e] = W_down_fp32_store[e].data();
    }

    std::vector<MoeScenario> scenarios = {
        {"decode_m1_e8_k2",   1,  E, TOP_K, D, FFN, 2, 9},
        {"prefill_m32_e8_k2", 32, E, TOP_K, D, FFN, 1, 5},
        {"prefill_m64_e8_k2", 64, E, TOP_K, D, FFN, 1, 5},
    };

    std::vector<MoeBenchRow> rows;
    bool all_passed = true;

    for (const auto& sc : scenarios) {
        const int M = sc.M;
        std::vector<float> X(static_cast<size_t>(M) * D);
        for (auto& v : X) v = dist_x(rng);

        std::vector<float> Y_ref(static_cast<size_t>(M) * D, 0.0f);
        std::vector<float> Y_base(static_cast<size_t>(M) * D, 0.0f);
        std::vector<float> Y_v9(static_cast<size_t>(M) * D, 0.0f);

        std::vector<int> ref_ids(static_cast<size_t>(M) * TOP_K, -1);
        std::vector<int> base_ids(static_cast<size_t>(M) * TOP_K, -1);
        std::vector<int> v9_ids(static_cast<size_t>(M) * TOP_K, -1);
        std::vector<float> ref_wts(static_cast<size_t>(M) * TOP_K, 0.0f);
        std::vector<float> base_wts(static_cast<size_t>(M) * TOP_K, 0.0f);
        std::vector<float> v9_wts(static_cast<size_t>(M) * TOP_K, 0.0f);

        // 1. Exact FP64 Reference Oracle
        ref_moe_ffn_fp64(
            M, D, FFN, E, TOP_K,
            X.data(), W_router.data(),
            W_gate_q4_ptrs.data(), W_up_q4_ptrs.data(), W_down_q4_ptrs.data(),
            Y_ref.data(), ref_ids.data(), ref_wts.data()
        );

        // 2. Verify OpenBLAS FP32 baseline
        baseline_moe_openblas_fp32(
            M, D, FFN, E, TOP_K,
            X.data(), W_router.data(),
            W_gate_fp32_ptrs.data(), W_up_fp32_ptrs.data(), W_down_fp32_ptrs.data(),
            Y_base.data(), base_ids.data(), base_wts.data()
        );
        MoeVerifyResult base_ver = verify_moe_output(
            M, D, TOP_K, Y_base.data(), Y_ref.data(), base_ids.data(), ref_ids.data(), 1e-4
        );

        // 3. Verify v9 grouped Q4_0/Q8_0 MoE kernel
        moe_ffn_q4_avx2_omp(
            M, D, FFN, E, TOP_K,
            X.data(), W_router.data(),
            W_gate_q4_ptrs.data(), W_up_q4_ptrs.data(), W_down_q4_ptrs.data(),
            Y_v9.data(), v9_ids.data(), v9_wts.data()
        );
        MoeVerifyResult v9_ver = verify_moe_output(
            M, D, TOP_K, Y_v9.data(), Y_ref.data(), v9_ids.data(), ref_ids.data(), 2.5e-2
        );

        if (!v9_ver.passed) all_passed = false;

        std::vector<int> e_counts(E, 0);
        for (int id : v9_ids) {
            if (id >= 0 && id < E) e_counts[id]++;
        }

        // 4. Benchmark OpenBLAS FP32 baseline
        const double base_ms = measure_median_ms([&]() {
            baseline_moe_openblas_fp32(
                M, D, FFN, E, TOP_K,
                X.data(), W_router.data(),
                W_gate_fp32_ptrs.data(), W_up_fp32_ptrs.data(), W_down_fp32_ptrs.data(),
                Y_base.data()
            );
        }, sc.warmup, sc.iters);

        // 5. Benchmark v9 grouped Q4_0/Q8_0 MoE kernel
        const double v9_ms = measure_median_ms([&]() {
            moe_ffn_q4_avx2_omp(
                M, D, FFN, E, TOP_K,
                X.data(), W_router.data(),
                W_gate_q4_ptrs.data(), W_up_q4_ptrs.data(), W_down_q4_ptrs.data(),
                Y_v9.data()
            );
        }, sc.warmup, sc.iters);

        const double speedup = base_ms / v9_ms;
        const double sparse_flops =
            2.0 * static_cast<double>(M) * E * D +
            2.0 * static_cast<double>(M) * TOP_K * (3.0 * D * FFN);
        const double v9_gflops = sparse_flops / (v9_ms * 1e6);
        const double base_tok_s = static_cast<double>(M) / (base_ms * 1e-3);
        const double v9_tok_s   = static_cast<double>(M) / (v9_ms * 1e-3);

        MoeBenchRow row{
            sc.name, M, E, TOP_K, D, FFN,
            base_ms, v9_ms, speedup,
            base_tok_s, v9_tok_s, v9_gflops,
            base_ver.routing_agreement_pct, base_ver.nrmse,
            v9_ver.routing_agreement_pct, v9_ver.nrmse, v9_ver.max_abs_err,
            v9_ver.nan_or_inf_count, v9_ver.passed, e_counts
        };
        rows.push_back(row);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "[" << sc.name << "] M=" << M
                  << " | OpenBLAS FP32: " << base_ms << " ms (" << base_tok_s << " tok/s)"
                  << " | v9 MoE Q4: " << v9_ms << " ms (" << v9_tok_s << " tok/s, "
                  << v9_gflops << " GFLOP/s)"
                  << " | Speedup: " << speedup << "x\n";
        std::cout << "    Routing agreement: " << std::setprecision(2) << v9_ver.routing_agreement_pct << "%"
                  << " | v9 NRMSE: " << std::scientific << std::setprecision(3) << v9_ver.nrmse
                  << " | base NRMSE: " << base_ver.nrmse
                  << " | NaN/Inf: " << v9_ver.nan_or_inf_count
                  << " | Gate: " << (v9_ver.passed ? "PASS" : "FAIL") << "\n";
        std::cout << "    Expert buckets: [";
        for (int e = 0; e < E; ++e) std::cout << e_counts[e] << (e + 1 < E ? ", " : "");
        std::cout << "]\n\n";
    }

    // Write JSON leaderboard
    std::ofstream ofs(out_json);
    if (!ofs) {
        std::cerr << "ERROR: Failed to open output JSON: " << out_json << "\n";
        return 1;
    }
    ofs << "{\n";
    ofs << "  \"model\": \"Mixtral/Qwen-MoE FFN (E=8, top_k=2, D=2048, FFN_e=5632)\",\n";
    ofs << "  \"kernel_track\": \"v9_moe_grouped_q4_q8\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_gates_passed\": " << (all_passed ? "true" : "false") << ",\n";
    ofs << "  \"scenarios\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"scenario\": \"" << r.scenario << "\",\n";
        ofs << "      \"M\": " << r.M << ",\n";
        ofs << "      \"E\": " << r.E << ",\n";
        ofs << "      \"top_k\": " << r.top_k << ",\n";
        ofs << "      \"D\": " << r.D << ",\n";
        ofs << "      \"FFN_e\": " << r.FFN << ",\n";
        ofs << std::fixed << std::setprecision(3);
        ofs << "      \"baseline_openblas_fp32_ms\": " << r.baseline_openblas_fp32_ms << ",\n";
        ofs << "      \"v9_moe_q4_ms\": " << r.v9_moe_q4_ms << ",\n";
        ofs << "      \"speedup_vs_openblas_fp32\": " << r.speedup_vs_openblas_fp32 << ",\n";
        ofs << "      \"baseline_tok_s\": " << r.baseline_tok_s << ",\n";
        ofs << "      \"v9_tok_s\": " << r.v9_tok_s << ",\n";
        ofs << "      \"v9_effective_gflops\": " << r.v9_effective_gflops << ",\n";
        ofs << std::setprecision(2);
        ofs << "      \"routing_agreement_pct\": " << r.v9_routing_agreement_pct << ",\n";
        ofs << "      \"baseline_routing_agreement_pct\": " << r.baseline_routing_agreement_pct << ",\n";
        ofs << std::scientific << std::setprecision(4);
        ofs << "      \"nrmse\": " << r.v9_nrmse << ",\n";
        ofs << "      \"baseline_nrmse\": " << r.baseline_nrmse << ",\n";
        ofs << "      \"max_abs_err\": " << r.v9_max_abs_err << ",\n";
        ofs << "      \"nan_or_inf_count\": " << r.v9_nan_or_inf << ",\n";
        ofs << "      \"expert_buckets\": [";
        for (size_t e = 0; e < r.expert_counts.size(); ++e) {
            ofs << r.expert_counts[e] << (e + 1 < r.expert_counts.size() ? ", " : "");
        }
        ofs << "],\n";
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "Saved JSON leaderboard to: " << out_json << "\n";
    return all_passed ? 0 : 1;
}
