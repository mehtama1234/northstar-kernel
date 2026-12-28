// Benchmark for v18_multitenant_lora:
// Multi-Tenant Punica/S-LoRA Fused Base-Q4_0 + Heterogeneous-Rank LoRA Adapter Serving
//   D = K = 3072, N = 3072, 8 customer adapters with heterogeneous ranks r in {8, 16, 32}
// Compares head-to-head against real OpenBLAS FP32 per-request serving (`cblas_sgemv`)
// and measures exact LoRA adapter overhead (%) on top of the shared Q4_0 base (`v5::q4_matmul_avx2_dp`).
// Verifies EVERY output against exact FP64 oracle `ref_multitenant_lora_fp64` (NRMSE < 5e-3, zero NaN/Inf).

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_q4.hpp"
#include "../oracle/oracle_lora.hpp"
#include "../kernels/v5_avx2_l2_dp.hpp"
#include "../kernels/v18_multitenant_lora.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace northstar::oracle;

struct WorkloadSpec {
    std::string name;
    int M;
    int N;
    int K;
};

struct ResultRow {
    std::string workload;
    int M, N, K;
    int num_adapters;
    std::string impl;
    int threads;
    double median_ms;
    double base_q4_only_ms;
    double lora_overhead_ms;
    double lora_overhead_pct;
    double gflops;
    double speedup_vs_openblas_fp32;
    double nrmse;
    double max_abs_err;
    bool finite_ok;
    bool verified;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup = 2, int iters = 9) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t;
    t.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v18_lora_4t.json";
    int threads = omp_get_max_threads();

    constexpr int D = 3072;
    constexpr int N = 3072;
    constexpr int K = D;
    constexpr int NUM_ADAPTERS = 8;
    const int ranks[NUM_ADAPTERS] = {8, 16, 32, 8, 16, 32, 16, 32};
    const float alpha = 16.0f;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_scale(0.01f, 0.05f);
    std::uniform_int_distribution<int> dist_q4(-8, 7);
    std::normal_distribution<float> dist_lora(0.0f, 0.05f);

    // 1) Construct shared Q4_0 base weights [N, K/32] and pre-dequantized FP32 copy for OpenBLAS baseline
    const int nb = K / Q4_BLOCK_SIZE;
    std::vector<Q4Block> W_base_q4(static_cast<size_t>(N) * nb);
    for (size_t i = 0; i < W_base_q4.size(); ++i) {
        int8_t qv[Q4_BLOCK_SIZE];
        for (int j = 0; j < Q4_BLOCK_SIZE; ++j) qv[j] = static_cast<int8_t>(dist_q4(rng));
        W_base_q4[i] = pack_q4_block(dist_scale(rng), qv);
    }
    std::vector<float> W_base_fp32(static_cast<size_t>(N) * K);
    dequant_q4_to_fp32(N, K, W_base_q4.data(), W_base_fp32.data());

    // 2) Construct 8 heterogeneous-rank customer LoRA adapters (r in {8, 16, 32})
    std::vector<LoRAAdapter> adapters;
    adapters.reserve(NUM_ADAPTERS);
    size_t total_adapter_bytes = 0;
    for (int a = 0; a < NUM_ADAPTERS; ++a) {
        auto ad = make_lora_adapter(ranks[a], alpha, K, N);
        for (auto& v : ad.A) v = dist_lora(rng);
        for (auto& v : ad.B) v = dist_lora(rng);
        total_adapter_bytes += (ad.A.size() + ad.B.size()) * sizeof(float);
        adapters.push_back(std::move(ad));
    }

    const double base_q4_mb = (static_cast<double>(W_base_q4.size()) * sizeof(Q4Block)) / (1024.0 * 1024.0);
    const double base_fp32_mb = (static_cast<double>(W_base_fp32.size()) * sizeof(float)) / (1024.0 * 1024.0);
    const double adapters_mb = static_cast<double>(total_adapter_bytes) / (1024.0 * 1024.0);

    std::vector<WorkloadSpec> workloads = {
        {"batch_m16_8adapters", 16, N, K},
        {"batch_m32_8adapters", 32, N, K},
        {"batch_m64_8adapters", 64, N, K},
    };

    std::vector<ResultRow> rows;
    std::cout << "=== NorthStar-Kernel v18 Multi-Tenant Punica/S-LoRA Fused Q4_0 Benchmark (threads="
              << threads << ") ===\n";
    std::cout << "Base Q4_0: " << std::fixed << std::setprecision(2) << base_q4_mb
              << " MB (vs " << base_fp32_mb << " MB FP32) | 8 Adapters (r in {8,16,32}): "
              << adapters_mb << " MB\n\n";

    for (const auto& w : workloads) {
        const int M = w.M;
        std::vector<float> X(static_cast<size_t>(M) * K);
        for (auto& v : X) v = dist_x(rng);

        // Assign tokens to all 8 adapters in a shuffled (unsorted) heterogeneous pattern
        std::vector<int> adapter_id(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) adapter_id[m] = m % NUM_ADAPTERS;
        std::shuffle(adapter_id.begin(), adapter_id.end(), rng);

        // Exact total FLOPs: base 2*M*N*K + sum_m 2*r_m*(K + N)
        double total_flops = 2.0 * M * N * K;
        for (int m = 0; m < M; ++m) {
            total_flops += 2.0 * adapters[adapter_id[m]].rank * (static_cast<double>(K) + N);
        }

        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N);
        ref_multitenant_lora_fp64(M, N, K, X.data(), W_base_q4.data(), adapters, adapter_id.data(), Y_ref.data());

        double sq = 0.0;
        for (float v : Y_ref) sq += static_cast<double>(v) * v;
        const double ref_rms = std::sqrt(sq / static_cast<double>(Y_ref.size()));

        const int iters = (M <= 32) ? 15 : 11;

        // 1) Real OpenBLAS FP32 per-request serving baseline
        std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
        baseline_multitenant_lora_openblas_fp32(
            M, N, K, X.data(), W_base_fp32.data(), adapters, adapter_id.data(), Y_cand.data()
        );
        auto vr_blas = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1.0, 0.05);
        double nrmse_blas = (ref_rms > 0.0) ? (vr_blas.rmse / ref_rms) : 0.0;
        bool ok_blas = (vr_blas.nan_or_inf_count == 0) && (nrmse_blas < 1e-4);
        double openblas_ms = measure_median_ms([&]() {
            baseline_multitenant_lora_openblas_fp32(
                M, N, K, X.data(), W_base_fp32.data(), adapters, adapter_id.data(), Y_cand.data()
            );
        }, 1, 5);
        double gf_blas = (total_flops / (openblas_ms * 1e-3)) / 1e9;

        // Let OpenBLAS's internal pthread spin-wait fully park before launching OpenMP threads on 4 cores
        std::this_thread::sleep_for(std::chrono::milliseconds(250));

        // 2) Verify v18 Multi-Tenant Punica/S-LoRA Fused Q4_0 + LoRA kernel against FP64 oracle
        std::fill(Y_cand.begin(), Y_cand.end(), 0.0f);
        northstar::kernels::v18::multitenant_lora_q4_avx2_omp(
            M, N, K, X.data(), W_base_q4.data(), adapters, adapter_id.data(), Y_cand.data()
        );
        auto vr_v18 = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1.0, 0.05);
        double nrmse_v18 = (ref_rms > 0.0) ? (vr_v18.rmse / ref_rms) : 0.0;
        bool ok_v18 = (vr_v18.nan_or_inf_count == 0) && (nrmse_v18 < 5e-3);

        // 3) Interleaved timing of base_q4_only vs v18_multitenant_lora_q4 (identical turbo/load state)
        for (int i = 0; i < 3; ++i) {
            northstar::kernels::v5::q4_matmul_avx2_dp(M, N, K, X.data(), W_base_q4.data(), Y_cand.data());
            northstar::kernels::v18::multitenant_lora_q4_avx2_omp(
                M, N, K, X.data(), W_base_q4.data(), adapters, adapter_id.data(), Y_cand.data()
            );
        }
        std::vector<double> t_base, t_v18;
        t_base.reserve(iters);
        t_v18.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            auto b0 = std::chrono::steady_clock::now();
            northstar::kernels::v5::q4_matmul_avx2_dp(M, N, K, X.data(), W_base_q4.data(), Y_cand.data());
            auto b1 = std::chrono::steady_clock::now();
            t_base.push_back(std::chrono::duration<double, std::milli>(b1 - b0).count());

            auto v0 = std::chrono::steady_clock::now();
            northstar::kernels::v18::multitenant_lora_q4_avx2_omp(
                M, N, K, X.data(), W_base_q4.data(), adapters, adapter_id.data(), Y_cand.data()
            );
            auto v1 = std::chrono::steady_clock::now();
            t_v18.push_back(std::chrono::duration<double, std::milli>(v1 - v0).count());
        }
        std::sort(t_base.begin(), t_base.end());
        std::sort(t_v18.begin(), t_v18.end());
        double base_q4_only_ms = t_base[t_base.size() / 2];
        double v18_ms = t_v18[t_v18.size() / 2];

        double gf_v18 = (total_flops / (v18_ms * 1e-3)) / 1e9;
        double speedup = openblas_ms / v18_ms;
        double overhead_ms = v18_ms - base_q4_only_ms;
        double overhead_pct = (base_q4_only_ms > 0.0) ? (overhead_ms / base_q4_only_ms) * 100.0 : 0.0;

        rows.push_back({
            w.name, M, N, K, NUM_ADAPTERS, "openblas_fp32_per_req", threads,
            openblas_ms, base_q4_only_ms, 0.0, 0.0, gf_blas, 1.0,
            nrmse_blas, vr_blas.max_abs_err, vr_blas.nan_or_inf_count == 0, ok_blas
        });
        rows.push_back({
            w.name, M, N, K, NUM_ADAPTERS, "v18_multitenant_lora_q4", threads,
            v18_ms, base_q4_only_ms, overhead_ms, overhead_pct, gf_v18, speedup,
            nrmse_v18, vr_v18.max_abs_err, vr_v18.nan_or_inf_count == 0, ok_v18
        });

        std::cout << std::left << std::setw(22) << w.name
                  << std::setw(25) << "openblas_fp32_per_req"
                  << (ok_blas ? "[PASS] " : "[FAIL] ")
                  << std::fixed << std::setprecision(3) << std::setw(8) << openblas_ms << " ms | "
                  << std::setprecision(2) << std::setw(6) << gf_blas << " GF/s | 1.00x | "
                  << "NRMSE=" << std::scientific << std::setprecision(2) << nrmse_blas << "\n";

        std::cout << std::left << std::setw(22) << w.name
                  << std::setw(25) << "v18_multitenant_lora_q4"
                  << (ok_v18 ? "[PASS] " : "[FAIL] ")
                  << std::fixed << std::setprecision(3) << std::setw(8) << v18_ms << " ms | "
                  << std::setprecision(2) << std::setw(6) << gf_v18 << " GF/s | "
                  << std::setprecision(2) << std::setw(5) << speedup << "x | "
                  << "base=" << std::setprecision(3) << base_q4_only_ms << " ms | "
                  << "LoRA=+" << std::setprecision(2) << overhead_pct << "% | "
                  << "NRMSE=" << std::scientific << std::setprecision(2) << nrmse_v18 << "\n";
    }

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"kernel\": \"v18_multitenant_lora\",\n"
       << "  \"description\": \"Multi-Tenant Punica/S-LoRA Fused Base-Q4_0 + Heterogeneous-Rank LoRA Adapter Serving\",\n"
       << "  \"D\": " << D << ",\n"
       << "  \"N\": " << N << ",\n"
       << "  \"num_adapters\": " << NUM_ADAPTERS << ",\n"
       << "  \"adapter_ranks\": [8, 16, 32, 8, 16, 32, 16, 32],\n"
       << "  \"alpha\": " << std::fixed << std::setprecision(1) << alpha << ",\n"
       << "  \"base_q4_mb\": " << std::setprecision(3) << base_q4_mb << ",\n"
       << "  \"base_fp32_mb\": " << std::setprecision(3) << base_fp32_mb << ",\n"
       << "  \"adapters_fp32_mb\": " << std::setprecision(3) << adapters_mb << ",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"workload\":\"" << r.workload
           << "\",\"M\":" << r.M << ",\"N\":" << r.N << ",\"K\":" << r.K
           << ",\"num_adapters\":" << r.num_adapters
           << ",\"impl\":\"" << r.impl
           << "\",\"threads\":" << r.threads
           << ",\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms
           << ",\"base_q4_only_ms\":" << std::setprecision(4) << r.base_q4_only_ms
           << ",\"lora_overhead_ms\":" << std::setprecision(4) << r.lora_overhead_ms
           << ",\"lora_overhead_pct\":" << std::setprecision(3) << r.lora_overhead_pct
           << ",\"gflops\":" << std::setprecision(3) << r.gflops
           << ",\"speedup_vs_openblas_fp32\":" << std::setprecision(3) << r.speedup_vs_openblas_fp32
           << ",\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse
           << ",\"max_abs_err\":" << r.max_abs_err
           << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
           << ",\"verified\":" << (r.verified ? "true" : "false")
           << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "\nSaved verified v18 Multi-Tenant LoRA leaderboard to " << out_json << "\n";

    for (const auto& r : rows) {
        if (!r.verified) {
            std::cerr << "[ERROR] Verification failed for " << r.workload << " " << r.impl
                      << " (NRMSE=" << r.nrmse << ", finite_ok=" << r.finite_ok << ")\n";
            return 1;
        }
    }
    return 0;
}
