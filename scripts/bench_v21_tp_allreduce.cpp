// Benchmark & Verification Suite for v21_tensor_parallel_ring:
//   1) Multi-threaded Collective AllReduce on P=4 shards:
//      naive_gather_bcast vs ring_avx2_omp vs butterfly_avx2_omp
//      Payloads: 64 KiB (decode), 512 KiB, 4 MiB (prefill)
//      Verifies all 4 shards against exact FP64 ref_allreduce_sum_fp64 (max_abs_err < 1e-6)
//   2) 4-Shard Megatron-LM Tensor-Parallel (TP=4) Llama-3-3B FFN (D=3072, FFN=8192 -> 4 x 2048):
//      Workloads: M=1 (decode) and M=32 (prefill)
//      - tp4_ffn_q8_exact_avx2 vs unsharded ref_ffn_unsharded_fp64 (max_abs_err < 1e-4, NRMSE < 1e-5)
//      - tp4_ffn_q4_fast_avx2  vs unsharded ref_ffn_unsharded_fp64 (NRMSE < 1e-2, zero NaN/Inf)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_q4.hpp"
#include "../oracle/oracle_tp.hpp"
#include "../kernels/v21_tensor_parallel_ring.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::kernels::v21;

struct AllReduceRow {
    std::string payload_name;
    size_t payload_bytes;
    size_t num_floats;
    std::string impl;
    int P;
    int threads;
    double median_ms;
    double alg_bw_gbs;
    double bus_bw_gbs;
    double speedup_vs_naive;
    double max_abs_err;
    double nrmse;
    bool finite_ok;
    bool verified;
};

struct TPFFNRow {
    std::string workload;
    int M, D, FFN, tp_shards;
    std::string impl;
    int threads;
    double median_ms;
    double allreduce_ms;
    double comm_overhead_pct;
    double gflops;
    double speedup_vs_q8_exact;
    double max_abs_err;
    double nrmse;
    bool finite_ok;
    bool verified;
};

template <typename SetupFn, typename RunFn>
double measure_median_ms_with_setup(SetupFn&& setup, RunFn&& run, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        setup();
        run();
    }
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        setup();
        auto t0 = std::chrono::steady_clock::now();
        run();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

template <typename RunFn>
double measure_median_ms(RunFn&& run, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) run();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        run();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    const std::string out_json = (argc > 1)
        ? argv[1]
        : "results/leaderboard_v21_tp_allreduce_4t.json";
    const int threads = omp_get_max_threads();
    constexpr int P = 4;

    bool all_passed = true;
    std::mt19937 rng(42);

    // ========================================================================
    // PART 1: Collective AllReduce Benchmark (Naive vs Ring vs Butterfly)
    // ========================================================================
    struct PayloadSpec {
        std::string name;
        size_t bytes;
        int warmup;
        int iters;
    };
    const std::vector<PayloadSpec> payloads = {
        {"64KiB_decode",   64ULL * 1024ULL,           5, 31},
        {"512KiB_mid",     512ULL * 1024ULL,          5, 25},
        {"4MiB_prefill",   4ULL * 1024ULL * 1024ULL,  3, 15},
    };

    std::vector<AllReduceRow> ar_rows;
    std::uniform_real_distribution<float> dist_ar(-1.0f, 1.0f);

    std::cout << "=== Part 1: Collective AllReduce (P=4, threads=" << threads << ") ===\n";
    std::cout << std::left << std::setw(16) << "Payload"
              << std::setw(28) << "Impl"
              << std::right << std::setw(11) << "Med (ms)"
              << std::setw(12) << "BusBW GB/s"
              << std::setw(10) << "Speedup"
              << std::setw(13) << "MaxAbsErr"
              << std::setw(8)  << "Pass" << "\n";

    for (const auto& ps : payloads) {
        const size_t N = ps.bytes / sizeof(float);
        std::vector<float> orig[P];
        std::vector<float> work[P];
        const float* orig_ptrs[P];
        float* work_ptrs[P];

        for (int r = 0; r < P; ++r) {
            orig[r].resize(N);
            work[r].resize(N);
            for (size_t i = 0; i < N; ++i) orig[r][i] = dist_ar(rng);
            orig_ptrs[r] = orig[r].data();
            work_ptrs[r] = work[r].data();
        }

        std::vector<float> ref(N);
        ref_allreduce_sum_fp64(P, N, orig_ptrs, ref.data());

        auto reset_shards = [&]() {
            for (int r = 0; r < P; ++r) {
                std::memcpy(work_ptrs[r], orig_ptrs[r], ps.bytes);
            }
        };

        auto run_and_record = [&](const std::string& impl_name, auto&& fn, double naive_ms_in) -> double {
            // Verify correctness across ALL P shards
            reset_shards();
            fn(P, N, work_ptrs);

            double worst_abs = 0.0;
            double worst_nrmse = 0.0;
            bool finite_ok = true;
            bool ok = true;
            for (int r = 0; r < P; ++r) {
                auto vr = verify_tp_arrays(work_ptrs[r], ref.data(), N, 1e-6, 0.0);
                worst_abs = std::max(worst_abs, vr.max_abs_err);
                worst_nrmse = std::max(worst_nrmse, vr.nrmse);
                if (vr.nan_or_inf_count > 0) finite_ok = false;
                if (!vr.passed) ok = false;
            }
            if (!ok) all_passed = false;

            const double med_ms = measure_median_ms_with_setup(
                reset_shards,
                [&]() { fn(P, N, work_ptrs); },
                ps.warmup, ps.iters
            );
            const double sec = med_ms * 1e-3;
            const double alg_bw = (static_cast<double>(ps.bytes) / sec) / 1e9;
            const double bus_bw = alg_bw * (2.0 * static_cast<double>(P - 1) / static_cast<double>(P));
            const double base_ms = (naive_ms_in > 0.0) ? naive_ms_in : med_ms;
            const double speedup = base_ms / med_ms;

            ar_rows.push_back(AllReduceRow{
                ps.name, ps.bytes, N, impl_name, P, threads,
                med_ms, alg_bw, bus_bw, speedup,
                worst_abs, worst_nrmse, finite_ok, ok
            });

            std::cout << std::left << std::setw(16) << ps.name
                      << std::setw(28) << impl_name
                      << std::right << std::fixed << std::setprecision(4) << std::setw(11) << med_ms
                      << std::setprecision(2) << std::setw(12) << bus_bw
                      << std::setprecision(2) << std::setw(9) << speedup << "x"
                      << std::scientific << std::setprecision(2) << std::setw(13) << worst_abs
                      << std::setw(8) << (ok ? "PASS" : "FAIL") << "\n";
            return med_ms;
        };

        const double naive_ms = run_and_record("allreduce_naive_gather_bcast", allreduce_naive_gather_bcast, 0.0);
        run_and_record("allreduce_ring_avx2_omp",      allreduce_ring_avx2_omp,      naive_ms);
        run_and_record("allreduce_butterfly_avx2_omp", allreduce_butterfly_avx2_omp, naive_ms);
    }

    // ========================================================================
    // PART 2: TP=4 Megatron-LM Llama-3-3B FFN (D=3072, FFN=8192 -> 4 x 2048)
    // ========================================================================
    constexpr int D   = 3072;
    constexpr int FFN = 8192;
    const int nb_d   = D / Q8_BLOCK_SIZE;
    const int nb_ffn = FFN / Q8_BLOCK_SIZE;

    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    // Realistic Llama-3-3B weight scales (~1/sqrt(K)) so Gate/Up/Y are O(1)
    std::uniform_real_distribution<float> dist_q8_scale(0.0002f, 0.0005f);
    std::uniform_int_distribution<int>    dist_q8(-127, 127);
    std::uniform_real_distribution<float> dist_q4_scale(0.003f, 0.008f);
    std::uniform_int_distribution<int>    dist_q4(-8, 7);

    // Allocate & initialize unsharded Q8_0 FFN weights
    std::vector<Q8Block> W_gate_q8(static_cast<size_t>(FFN) * nb_d);
    std::vector<Q8Block> W_up_q8(static_cast<size_t>(FFN) * nb_d);
    std::vector<Q8Block> W_down_q8(static_cast<size_t>(D) * nb_ffn);
    auto init_q8 = [&](std::vector<Q8Block>& w) {
        for (auto& blk : w) {
            blk.scale = dist_q8_scale(rng);
            for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                blk.qs[i] = static_cast<int8_t>(dist_q8(rng));
            }
        }
    };
    init_q8(W_gate_q8);
    init_q8(W_up_q8);
    init_q8(W_down_q8);

    // Allocate & initialize unsharded Q4_0 FFN weights
    std::vector<Q4Block> W_gate_q4(static_cast<size_t>(FFN) * nb_d);
    std::vector<Q4Block> W_up_q4(static_cast<size_t>(FFN) * nb_d);
    std::vector<Q4Block> W_down_q4(static_cast<size_t>(D) * nb_ffn);
    auto init_q4 = [&](std::vector<Q4Block>& w) {
        for (auto& blk : w) {
            int8_t qv[Q4_BLOCK_SIZE];
            for (int i = 0; i < Q4_BLOCK_SIZE; ++i) qv[i] = static_cast<int8_t>(dist_q4(rng));
            blk = pack_q4_block(dist_q4_scale(rng), qv);
        }
    };
    init_q4(W_gate_q4);
    init_q4(W_up_q4);
    init_q4(W_down_q4);

    // Shard weights across TP=4 ranks (W_gate/W_up column-parallel, W_down row-parallel)
    auto tp_q8 = shard_ffn_weights_q8(D, FFN, W_gate_q8.data(), W_up_q8.data(), W_down_q8.data());
    auto tp_q4 = shard_ffn_weights_q4(D, FFN, W_gate_q4.data(), W_up_q4.data(), W_down_q4.data());

    TP4Workspace ws;

    struct FFNWorkload {
        std::string name;
        int M;
        int warmup;
        int iters;
    };
    const std::vector<FFNWorkload> ffn_workloads = {
        {"decode_m1",   1,  3, 15},
        {"prefill_m32", 32, 2, 9},
    };

    std::vector<TPFFNRow> ffn_rows;

    std::cout << "\n=== Part 2: TP=4 Megatron-LM FFN (D=3072, FFN=8192 -> 4x2048, threads=" << threads << ") ===\n";
    std::cout << std::left << std::setw(14) << "Workload"
              << std::setw(26) << "Impl"
              << std::right << std::setw(10) << "Med (ms)"
              << std::setw(10) << "GFLOP/s"
              << std::setw(10) << "Comm (%)"
              << std::setw(13) << "MaxAbsErr"
              << std::setw(12) << "NRMSE"
              << std::setw(8)  << "Pass" << "\n";

    for (const auto& wl : ffn_workloads) {
        const size_t x_len = static_cast<size_t>(wl.M) * D;
        std::vector<float> X(x_len);
        for (size_t i = 0; i < x_len; ++i) X[i] = dist_x(rng);

        std::vector<float> Y_ref_q8(x_len, 0.0f);
        std::vector<float> Y_ref_q4(x_len, 0.0f);
        std::vector<float> Y_cand_q8(x_len, 0.0f);
        std::vector<float> Y_cand_q4(x_len, 0.0f);

        // Exact FP64 unsharded single-rank references
        ref_ffn_unsharded_fp64(wl.M, D, FFN, X.data(), W_gate_q8.data(), W_up_q8.data(), W_down_q8.data(), Y_ref_q8.data());
        ref_ffn_unsharded_fp64(wl.M, D, FFN, X.data(), W_gate_q4.data(), W_up_q4.data(), W_down_q4.data(), Y_ref_q4.data());

        // Measure standalone Butterfly AllReduce time for payload M * D floats
        std::vector<float> comm_orig[P], comm_work[P];
        float* comm_ptrs[P];
        for (int r = 0; r < P; ++r) {
            comm_orig[r].assign(x_len, 0.1f * static_cast<float>(r + 1));
            comm_work[r].resize(x_len);
            comm_ptrs[r] = comm_work[r].data();
        }
        const double ar_ms = measure_median_ms_with_setup(
            [&]() {
                for (int r = 0; r < P; ++r)
                    std::memcpy(comm_ptrs[r], comm_orig[r].data(), x_len * sizeof(float));
            },
            [&]() { allreduce_butterfly_avx2_omp(P, x_len, comm_ptrs); },
            5, 25
        );

        // Total FLOPs for Gate + Up + Down: 3 * 2 * M * D * FFN
        const double flops = 3.0 * 2.0 * static_cast<double>(wl.M) * static_cast<double>(D) * static_cast<double>(FFN);

        // 1) TP=4 Q8_0 Exact Mode
        tp4_ffn_q8_exact_avx2(wl.M, X.data(), tp_q8, Y_cand_q8.data(), ws);
        const auto vr_q8 = verify_tp_arrays(Y_cand_q8.data(), Y_ref_q8.data(), x_len, 1e-4, 1e-5);
        if (!vr_q8.passed) all_passed = false;

        const double q8_ms = measure_median_ms(
            [&]() { tp4_ffn_q8_exact_avx2(wl.M, X.data(), tp_q8, Y_cand_q8.data(), ws); },
            wl.warmup, wl.iters
        );
        const double q8_gflops = (flops / (q8_ms * 1e-3)) / 1e9;
        const double q8_comm_pct = (ar_ms / q8_ms) * 100.0;

        ffn_rows.push_back(TPFFNRow{
            wl.name, wl.M, D, FFN, P, "tp4_ffn_q8_exact_avx2", threads,
            q8_ms, ar_ms, q8_comm_pct, q8_gflops, 1.0,
            vr_q8.max_abs_err, vr_q8.nrmse, vr_q8.nan_or_inf_count == 0, vr_q8.passed
        });

        std::cout << std::left << std::setw(14) << wl.name
                  << std::setw(26) << "tp4_ffn_q8_exact_avx2"
                  << std::right << std::fixed << std::setprecision(3) << std::setw(10) << q8_ms
                  << std::setprecision(2) << std::setw(10) << q8_gflops
                  << std::setprecision(2) << std::setw(9) << q8_comm_pct << "%"
                  << std::scientific << std::setprecision(2) << std::setw(13) << vr_q8.max_abs_err
                  << std::setw(12) << vr_q8.nrmse
                  << std::setw(8) << (vr_q8.passed ? "PASS" : "FAIL") << "\n";

        // 2) TP=4 Q4_0 Fast Mode
        tp4_ffn_q4_fast_avx2(wl.M, X.data(), tp_q4, Y_cand_q4.data(), ws);
        const auto vr_q4 = verify_tp_arrays(Y_cand_q4.data(), Y_ref_q4.data(), x_len, 0.0, 1e-2);
        if (!vr_q4.passed) all_passed = false;

        const double q4_ms = measure_median_ms(
            [&]() { tp4_ffn_q4_fast_avx2(wl.M, X.data(), tp_q4, Y_cand_q4.data(), ws); },
            wl.warmup, wl.iters
        );
        const double q4_gflops = (flops / (q4_ms * 1e-3)) / 1e9;
        const double q4_comm_pct = (ar_ms / q4_ms) * 100.0;
        const double q4_speedup = q8_ms / q4_ms;

        ffn_rows.push_back(TPFFNRow{
            wl.name, wl.M, D, FFN, P, "tp4_ffn_q4_fast_avx2", threads,
            q4_ms, ar_ms, q4_comm_pct, q4_gflops, q4_speedup,
            vr_q4.max_abs_err, vr_q4.nrmse, vr_q4.nan_or_inf_count == 0, vr_q4.passed
        });

        std::cout << std::left << std::setw(14) << wl.name
                  << std::setw(26) << "tp4_ffn_q4_fast_avx2"
                  << std::right << std::fixed << std::setprecision(3) << std::setw(10) << q4_ms
                  << std::setprecision(2) << std::setw(10) << q4_gflops
                  << std::setprecision(2) << std::setw(9) << q4_comm_pct << "%"
                  << std::scientific << std::setprecision(2) << std::setw(13) << vr_q4.max_abs_err
                  << std::setw(12) << vr_q4.nrmse
                  << std::setw(8) << (vr_q4.passed ? "PASS" : "FAIL") << "\n";
    }

    // ========================================================================
    // Write JSON Leaderboard
    // ========================================================================
    std::ofstream ofs(out_json);
    if (!ofs) {
        std::cerr << "ERROR: Failed to open output JSON: " << out_json << "\n";
        return 1;
    }

    ofs << "{\n";
    ofs << "  \"kernel\": \"v21_tensor_parallel_ring\",\n";
    ofs << "  \"description\": \"4-Shard Megatron-LM Tensor-Parallel (TP=4) FFN + AVX2 Ring vs Butterfly AllReduce Collective Engine\",\n";
    ofs << "  \"tp_shards\": " << P << ",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"D\": " << D << ",\n";
    ofs << "  \"FFN\": " << FFN << ",\n";
    ofs << "  \"FFN_local\": " << (FFN / P) << ",\n";
    ofs << "  \"all_verified\": " << (all_passed ? "true" : "false") << ",\n";

    ofs << "  \"allreduce_results\": [\n";
    for (size_t i = 0; i < ar_rows.size(); ++i) {
        const auto& r = ar_rows[i];
        ofs << "    {"
            << "\"payload\":\"" << r.payload_name << "\","
            << "\"payload_bytes\":" << r.payload_bytes << ","
            << "\"num_floats\":" << r.num_floats << ","
            << "\"impl\":\"" << r.impl << "\","
            << "\"P\":" << r.P << ","
            << "\"threads\":" << r.threads << ","
            << std::fixed << std::setprecision(5) << "\"median_ms\":" << r.median_ms << ","
            << std::setprecision(3) << "\"alg_bw_gbs\":" << r.alg_bw_gbs << ","
            << std::setprecision(3) << "\"bus_bw_gbs\":" << r.bus_bw_gbs << ","
            << std::setprecision(3) << "\"speedup_vs_naive\":" << r.speedup_vs_naive << ","
            << std::scientific << std::setprecision(3) << "\"max_abs_err\":" << r.max_abs_err << ","
            << std::scientific << std::setprecision(3) << "\"nrmse\":" << r.nrmse << ","
            << "\"finite_ok\":" << (r.finite_ok ? "true" : "false") << ","
            << "\"verified\":" << (r.verified ? "true" : "false")
            << "}" << (i + 1 < ar_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"tp4_ffn_results\": [\n";
    for (size_t i = 0; i < ffn_rows.size(); ++i) {
        const auto& r = ffn_rows[i];
        ofs << "    {"
            << "\"workload\":\"" << r.workload << "\","
            << "\"M\":" << r.M << ","
            << "\"D\":" << r.D << ","
            << "\"FFN\":" << r.FFN << ","
            << "\"tp_shards\":" << r.tp_shards << ","
            << "\"impl\":\"" << r.impl << "\","
            << "\"threads\":" << r.threads << ","
            << std::fixed << std::setprecision(4) << "\"median_ms\":" << r.median_ms << ","
            << std::setprecision(5) << "\"allreduce_ms\":" << r.allreduce_ms << ","
            << std::setprecision(3) << "\"comm_overhead_pct\":" << r.comm_overhead_pct << ","
            << std::setprecision(3) << "\"gflops\":" << r.gflops << ","
            << std::setprecision(3) << "\"speedup_vs_q8_exact\":" << r.speedup_vs_q8_exact << ","
            << std::scientific << std::setprecision(3) << "\"max_abs_err\":" << r.max_abs_err << ","
            << std::scientific << std::setprecision(3) << "\"nrmse\":" << r.nrmse << ","
            << "\"finite_ok\":" << (r.finite_ok ? "true" : "false") << ","
            << "\"verified\":" << (r.verified ? "true" : "false")
            << "}" << (i + 1 < ffn_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "\nSaved verified leaderboard JSON to: " << out_json << "\n";
    std::cout << "Overall verification: " << (all_passed ? "ALL PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
