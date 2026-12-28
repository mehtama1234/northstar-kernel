// Benchmark & Exact FP64 Verification Harness for NorthStar-Kernel v11.0 Track 2:
//   Context-Parallel (CP=4) Ring Attention (Causal Prefill)
//   + 65,536-Token Split-KV FlashDecoding (CP=4 Decode)
//
// Compile:
//   g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra scripts/bench_v33_ring_attn.cpp -o /tmp/bench_v33_ring_attn
// Run:
//   OMP_NUM_THREADS=4 /tmp/bench_v33_ring_attn

#include "../oracle/oracle_ring_attn.hpp"
#include "../kernels/v33_ring_attention_cp4.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

template <typename Fn>
static double benchmark_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        times[static_cast<size_t>(i)] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(times.begin(), times.end());
    return times[static_cast<size_t>(iters) / 2];
}

struct StageResult {
    std::string stage;
    std::string mode;
    int seq_q;
    int seq_kv;
    int H;
    int KVH;
    int HD;
    int cp_ranks;
    bool causal;
    double baseline_ms;
    double v33_ms;
    double speedup;
    double baseline_gflops;
    double v33_gflops;
    double kv_cache_mb;
    double v33_kv_gb_s;
    int skipped_rank_blocks;
    int total_rank_blocks;
    double max_abs_err;
    double nrmse;
    int64_t nan_or_inf;
    bool passed;
};

static StageResult run_ring_prefill_stage(
    const std::string& name,
    int seq_len, int H, int KVH, int HD,
    int base_warmup, int base_iters,
    int v33_warmup, int v33_iters,
    uint32_t seed
) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const size_t q_elems = static_cast<size_t>(H) * seq_len * HD;
    const size_t kv_elems = static_cast<size_t>(KVH) * seq_len * HD;

    std::vector<float> Q(q_elems), K(kv_elems), V(kv_elems);
    std::vector<float> Out_ref(q_elems), Out_base(q_elems), Out_v33(q_elems);

    for (size_t i = 0; i < q_elems; ++i) Q[i] = dist(rng);
    for (size_t i = 0; i < kv_elems; ++i) {
        K[i] = dist(rng);
        V[i] = dist(rng);
    }

    // Exact FP64 unsharded global causal attention oracle
    northstar::oracle::ref_global_causal_attn_fp64(
        seq_len, seq_len, H, KVH, HD,
        Q.data(), K.data(), V.data(), Out_ref.data(), true
    );

    // Baseline: naive single-rank 3-pass FP32
    double base_ms = benchmark_median_ms([&]() {
        northstar::oracle::baseline_global_attn_fp32(
            seq_len, seq_len, H, KVH, HD,
            Q.data(), K.data(), V.data(), Out_base.data(), true
        );
    }, base_warmup, base_iters);

    // Candidate: CP=4 Ring Attention with causal block skipping
    northstar::kernels::v33::RingStats stats{};
    double v33_ms = benchmark_median_ms([&]() {
        northstar::kernels::v33::ring_attention_cp4_prefill_avx2_omp(
            seq_len, H, KVH, HD,
            Q.data(), K.data(), V.data(), Out_v33.data(), true, &stats
        );
    }, v33_warmup, v33_iters);

    auto ver = northstar::oracle::verify_ring_attn(Out_v33.data(), Out_ref.data(), q_elems, 1e-5, 1e-6);

    // Effective causal FLOPs: H * (seq * (seq + 1) / 2) * (4 * HD)
    const double causal_pairs = static_cast<double>(seq_len) * (seq_len + 1) * 0.5;
    const double flops = static_cast<double>(H) * causal_pairs * 4.0 * static_cast<double>(HD);
    const double kv_mb = (2.0 * static_cast<double>(kv_elems) * sizeof(float)) / (1024.0 * 1024.0);

    StageResult r{};
    r.stage = name;
    r.mode = "ring_cp4_causal_prefill";
    r.seq_q = seq_len;
    r.seq_kv = seq_len;
    r.H = H;
    r.KVH = KVH;
    r.HD = HD;
    r.cp_ranks = northstar::kernels::v33::CP_WORLD_SIZE;
    r.causal = true;
    r.baseline_ms = base_ms;
    r.v33_ms = v33_ms;
    r.speedup = base_ms / v33_ms;
    r.baseline_gflops = flops / (base_ms * 1e6);
    r.v33_gflops = flops / (v33_ms * 1e6);
    r.kv_cache_mb = kv_mb;
    r.v33_kv_gb_s = (2.0 * static_cast<double>(kv_elems) * sizeof(float)) / (v33_ms * 1e6);
    r.skipped_rank_blocks = stats.skipped_rank_blocks;
    r.total_rank_blocks = stats.total_rank_blocks;
    r.max_abs_err = ver.max_abs_err;
    r.nrmse = ver.nrmse;
    r.nan_or_inf = ver.nan_or_inf_count;
    r.passed = ver.passed;
    return r;
}

static StageResult run_flash_decode_stage(
    const std::string& name,
    int seq_kv, int H, int KVH, int HD,
    int base_warmup, int base_iters,
    int v33_warmup, int v33_iters,
    uint32_t seed
) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const size_t q_elems = static_cast<size_t>(H) * HD;
    const size_t kv_elems = static_cast<size_t>(KVH) * seq_kv * HD;

    std::vector<float> Q(q_elems), K(kv_elems), V(kv_elems);
    std::vector<float> Out_ref(q_elems), Out_base(q_elems), Out_v33(q_elems);

    for (size_t i = 0; i < q_elems; ++i) Q[i] = dist(rng);
    // Fast deterministic parallel fill for large 64K KV cache
    #pragma omp parallel
    {
        std::mt19937 trng(seed + 1009u * static_cast<uint32_t>(omp_get_thread_num() + 1));
        std::normal_distribution<float> tdist(0.0f, 0.5f);
        #pragma omp for schedule(static)
        for (size_t i = 0; i < kv_elems; ++i) {
            K[i] = tdist(trng);
            V[i] = tdist(trng);
        }
    }

    // Exact FP64 unsharded global attention oracle
    northstar::oracle::ref_global_causal_attn_fp64(
        1, seq_kv, H, KVH, HD,
        Q.data(), K.data(), V.data(), Out_ref.data(), true
    );

    // Baseline: naive single-rank 3-pass FP32
    double base_ms = benchmark_median_ms([&]() {
        northstar::oracle::baseline_global_attn_fp32(
            1, seq_kv, H, KVH, HD,
            Q.data(), K.data(), V.data(), Out_base.data(), true
        );
    }, base_warmup, base_iters);

    // Candidate: CP=4 Split-KV FlashDecoding with exact LSE reduction
    double v33_ms = benchmark_median_ms([&]() {
        northstar::kernels::v33::flash_decoding_cp4_64k_decode_avx2_omp(
            seq_kv, H, KVH, HD,
            Q.data(), K.data(), V.data(), Out_v33.data()
        );
    }, v33_warmup, v33_iters);

    auto ver = northstar::oracle::verify_ring_attn(Out_v33.data(), Out_ref.data(), q_elems, 1e-5, 1e-6);

    const double flops = static_cast<double>(H) * static_cast<double>(seq_kv) * 4.0 * static_cast<double>(HD);
    const double kv_bytes = 2.0 * static_cast<double>(kv_elems) * sizeof(float);
    const double kv_mb = kv_bytes / (1024.0 * 1024.0);

    StageResult r{};
    r.stage = name;
    r.mode = "flash_decoding_cp4_split_kv";
    r.seq_q = 1;
    r.seq_kv = seq_kv;
    r.H = H;
    r.KVH = KVH;
    r.HD = HD;
    r.cp_ranks = northstar::kernels::v33::CP_WORLD_SIZE;
    r.causal = true;
    r.baseline_ms = base_ms;
    r.v33_ms = v33_ms;
    r.speedup = base_ms / v33_ms;
    r.baseline_gflops = flops / (base_ms * 1e6);
    r.v33_gflops = flops / (v33_ms * 1e6);
    r.kv_cache_mb = kv_mb;
    r.v33_kv_gb_s = kv_bytes / (v33_ms * 1e6);
    r.skipped_rank_blocks = 0;
    r.total_rank_blocks = northstar::kernels::v33::CP_WORLD_SIZE;
    r.max_abs_err = ver.max_abs_err;
    r.nrmse = ver.nrmse;
    r.nan_or_inf = ver.nan_or_inf_count;
    r.passed = ver.passed;
    return r;
}

int main() {
    const int threads = omp_get_max_threads();
    std::printf("=== NorthStar-Kernel v11.0 Track 2: CP=4 Ring Attention & 64K Split-KV FlashDecoding (%dT) ===\n", threads);

    std::vector<StageResult> results;
    results.push_back(run_ring_prefill_stage("ring_cp4_prefill_512",   512,   16, 4,  64, 2, 5, 3, 9, 101));
    results.push_back(run_ring_prefill_stage("ring_cp4_prefill_2048",  2048,  16, 4,  64, 1, 3, 2, 5, 202));
    results.push_back(run_flash_decode_stage("flash_decode_cp4_16k",   16384, 24, 8, 128, 1, 5, 2, 7, 303));
    results.push_back(run_flash_decode_stage("flash_decode_cp4_64k",   65536, 24, 8, 128, 1, 3, 1, 5, 404));

    bool all_passed = true;
    std::printf("\n%-24s | %9s | %9s | %7s | %8s | %9s | %9s | %9s | %s\n",
                "Stage", "Base(ms)", "v33(ms)", "Speedup", "GFLOP/s", "KV GB/s", "MaxAbsErr", "NRMSE", "Status");
    std::printf("----------------------------------------------------------------------------------------------------------------\n");
    for (const auto& r : results) {
        all_passed = all_passed && r.passed;
        std::printf("%-24s | %9.3f | %9.3f | %6.2fx | %8.2f | %9.2f | %9.2e | %9.2e | %s\n",
                    r.stage.c_str(), r.baseline_ms, r.v33_ms, r.speedup,
                    r.v33_gflops, r.v33_kv_gb_s, r.max_abs_err, r.nrmse,
                    r.passed ? "PASS" : "FAIL");
    }

    const std::string out_path = "/home/antigravity/northstar-kernel/results/leaderboard_v33_ring_attn_4t.json";
    std::ofstream ofs(out_path);
    ofs << std::fixed;
    ofs << "{\n";
    ofs << "  \"track\": \"Track 2 — Context-Parallel (CP=4) Ring Attention & 64K Split-KV FlashDecoding (v33_ring_attention_cp4)\",\n";
    ofs << "  \"kernel\": \"v33_ring_attention_cp4\",\n";
    ofs << "  \"cp_world_size\": 4,\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"tolerances\": {\"max_abs_err\": 1.00e-05, \"nrmse\": 1.00e-06},\n";
    ofs << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    ofs << "  \"stages\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {"
            << "\"stage\":\"" << r.stage << "\","
            << "\"mode\":\"" << r.mode << "\","
            << "\"seq_q\":" << r.seq_q << ","
            << "\"seq_kv\":" << r.seq_kv << ","
            << "\"H\":" << r.H << ","
            << "\"KVH\":" << r.KVH << ","
            << "\"HD\":" << r.HD << ","
            << "\"cp_ranks\":" << r.cp_ranks << ","
            << "\"causal\":" << (r.causal ? "true" : "false") << ","
            << "\"skipped_rank_blocks\":" << r.skipped_rank_blocks << ","
            << "\"total_rank_blocks\":" << r.total_rank_blocks << ","
            << "\"kv_cache_mb\":" << std::fixed << std::setprecision(2) << r.kv_cache_mb << ","
            << "\"baseline_ms\":" << std::fixed << std::setprecision(4) << r.baseline_ms << ","
            << "\"v33_ms\":" << std::fixed << std::setprecision(4) << r.v33_ms << ","
            << "\"speedup\":" << std::fixed << std::setprecision(2) << r.speedup << ","
            << "\"baseline_gflops\":" << std::fixed << std::setprecision(2) << r.baseline_gflops << ","
            << "\"v33_gflops\":" << std::fixed << std::setprecision(2) << r.v33_gflops << ","
            << "\"v33_kv_gb_s\":" << std::fixed << std::setprecision(2) << r.v33_kv_gb_s << ","
            << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err << ","
            << "\"nrmse\":" << std::scientific << std::setprecision(3) << r.nrmse << ","
            << "\"nan_or_inf\":" << r.nan_or_inf << ","
            << "\"passed\":" << (r.passed ? "true" : "false")
            << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::printf("\nSaved JSON leaderboard to %s\n", out_path.c_str());
    return all_passed ? 0 : 1;
}
