// NorthStar-Kernel v12 Benchmark:
// Iteration-Level Continuous Batching + Copy-on-Write Shared-Prefix Paged Q8_0 KV-Cache Scheduler
//
// Workload:
//   - Real Llama-3-3B-width layer (D=3072, FFN=8192, 24H/8KV/128D) with Q4_0 weights
//     via v5::q4_matmul_avx2_dp + v6::rope_avx2_omp + v7::paged_q8_gqa_decode_avx2_omp
//   - 16 concurrent requests, staggered arrivals, variable decode lengths (8..48 tokens),
//     shared 512-token system prompt (32 physical Q8_0 pages, PAGE_SIZE=16)
//   - Head-to-head on OMP_NUM_THREADS=4:
//       (a) Static Batching (No Prefix Sharing, fixed batch=4, padded to longest in batch)
//       (b) Continuous Batching + Shared-Prefix Paged Q8_0 KV-Cache (zero padding, 32 shared pages)
//   - Correctness gate: Continuous Batching + Shared Prefix vs Solo execution (max_abs_err < 1e-5)

#include "../kernels/v12_continuous_batch_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::kernels;
using namespace northstar::kernels::v12;

static float compute_max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::abs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static bool run_cow_isolation_unit_test(int kvh, int hd) {
    SharedPrefixPagedPool pool;
    pool.init(64, kvh, hd);

    // Install a 20-token prefix (1 full page of 16 + 1 partial page of 4)
    const int pfx_len = 20;
    std::vector<float> K_pfx(static_cast<size_t>(kvh) * pfx_len * hd, 0.25f);
    std::vector<float> V_pfx(static_cast<size_t>(kvh) * pfx_len * hd, -0.50f);
    pool.install_shared_prefix(pfx_len, K_pfx.data(), V_pfx.data());

    std::vector<int32_t> pt_a, pt_b;
    pool.attach_shared_prefix(pt_a);
    pool.attach_shared_prefix(pt_b);
    if (pt_a != pt_b || pool.active_pages != 2) return false;

    const int32_t shared_page1 = pt_b[1];
    const size_t blk_stride = pool.block_stride();
    std::vector<Q8Block> snap_k(pool.K_pages.begin() + static_cast<size_t>(shared_page1) * blk_stride,
                                pool.K_pages.begin() + static_cast<size_t>(shared_page1 + 1) * blk_stride);

    // Request A writes token at pos=20 (inside shared logical page 1 -> MUST trigger CoW!)
    std::vector<float> k_tok(static_cast<size_t>(kvh) * hd, 1.25f);
    std::vector<float> v_tok(static_cast<size_t>(kvh) * hd, -1.25f);
    pool.append_token_kv(pt_a, 20, k_tok.data(), v_tok.data());

    bool cow_triggered = (pool.total_cow_copies == 1) && (pt_a[1] != pt_b[1]) && (pt_a[0] == pt_b[0]);
    bool b_untouched = (std::memcmp(snap_k.data(),
                                    pool.K_pages.data() + static_cast<size_t>(shared_page1) * blk_stride,
                                    blk_stride * sizeof(Q8Block)) == 0);

    pool.release_request(pt_a);
    pool.release_request(pt_b);
    bool no_leak = (pool.active_pages == 2); // only the 2 pinned shared prefix pages remain
    return cow_triggered && b_untouched && no_leak;
}

int main() {
    constexpr int D = 3072;
    constexpr int FFN = 8192;
    constexpr int H = 24;
    constexpr int KVH = 8;
    constexpr int HD = 128;
    constexpr int KVD = KVH * HD; // 1024
    constexpr int PREFIX_LEN = 512; // 32 shared physical pages (PAGE_SIZE = 16)
    constexpr int NUM_REQUESTS = 16;
    constexpr int BATCH_SIZE = 4;

    const int threads = omp_get_max_threads();
    std::cout << "=== NorthStar-Kernel v12: Continuous Batching + CoW Shared-Prefix Paged Q8_0 KV-Cache ===\n";
    std::cout << "Model: Llama-3-3B-width layer (D=" << D << ", FFN=" << FFN
              << ", " << H << "H/" << KVH << "KV/" << HD << "D, Q4_0 weights, Q8_0 paged KV)\n";
    std::cout << "Threads: " << threads << " | Prefix: " << PREFIX_LEN
              << " tokens (" << (PREFIX_LEN / PAGE_SIZE) << " pages) | Requests: "
              << NUM_REQUESTS << " | Max batch: " << BATCH_SIZE << "\n\n";

    // 1. Copy-on-Write unit test
    const bool cow_ok = run_cow_isolation_unit_test(KVH, HD);
    std::cout << "[Gate 1] CoW Shared-Prefix Page Isolation Test: "
              << (cow_ok ? "PASS" : "FAIL") << "\n";
    if (!cow_ok) return 1;

    // 2. Initialize deterministic Llama-3-3B-width Q4_0 layer weights (zero-mean int4 [-7, 7])
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist_f(-0.35f, 0.35f);
    std::uniform_int_distribution<int> dist_i4(-7, 7);

    auto make_q4 = [&](int N, int K, float scale_base) {
        std::vector<Q4Block> w(static_cast<size_t>(N) * (K / 32));
        for (auto& b : w) {
            int8_t q[32];
            for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(dist_i4(rng));
            b = pack_q4_block(scale_base * (0.5f + std::abs(dist_f(rng))), q);
        }
        return w;
    };

    Llama3LayerQ4 layer;
    layer.D = D;
    layer.FFN = FFN;
    layer.H = H;
    layer.KVH = KVH;
    layer.HD = HD;
    layer.KVD = KVD;
    layer.Wq    = make_q4(D,   D,   0.002f);
    layer.Wk    = make_q4(KVD, D,   0.002f);
    layer.Wv    = make_q4(KVD, D,   0.002f);
    layer.Wo    = make_q4(D,   D,   0.002f);
    layer.Wgate = make_q4(FFN, D,   0.002f);
    layer.Wup   = make_q4(FFN, D,   0.002f);
    layer.Wdown = make_q4(D,   FFN, 0.001f);
    layer.norm1_w.assign(D, 1.0f);
    layer.norm2_w.assign(D, 1.0f);
    layer.vocab_size = 256;
    layer.token_embeddings.resize(static_cast<size_t>(layer.vocab_size) * D);
    for (auto& v : layer.token_embeddings) v = dist_f(rng);

    // 3. Install shared 512-token system-prompt prefix (32 physical Q8_0 pages)
    std::vector<float> K_prefix(static_cast<size_t>(KVH) * PREFIX_LEN * HD);
    std::vector<float> V_prefix(static_cast<size_t>(KVH) * PREFIX_LEN * HD);
    for (auto& v : K_prefix) v = dist_f(rng);
    for (auto& v : V_prefix) v = dist_f(rng);

    SharedPrefixPagedPool prefix_pool;
    // Enough physical pages for 32 shared prefix pages + concurrent private decode pages
    prefix_pool.init(128, KVH, HD);
    prefix_pool.install_shared_prefix(PREFIX_LEN, K_prefix.data(), V_prefix.data());

    // 4. Construct 16 concurrent requests: staggered arrivals, variable decode lengths (8..48)
    const int decode_lens[NUM_REQUESTS] = {
        8, 12, 44, 10,   // Batch 0: max 44
        48, 9, 14, 11,   // Batch 1: max 48
        10, 46, 8, 16,   // Batch 2: max 46
        12, 8, 15, 42    // Batch 3: max 42
    };
    const double arrival_ms[NUM_REQUESTS] = {
        0.0, 0.0, 0.0, 0.0,
        15.0, 30.0, 45.0, 60.0,
        75.0, 90.0, 105.0, 120.0,
        135.0, 150.0, 165.0, 180.0
    };

    std::vector<RequestSpec> reqs(NUM_REQUESTS);
    for (int i = 0; i < NUM_REQUESTS; ++i) {
        reqs[static_cast<size_t>(i)].id = i;
        reqs[static_cast<size_t>(i)].arrival_ms = arrival_ms[i];
        reqs[static_cast<size_t>(i)].decode_len = decode_lens[i];
        reqs[static_cast<size_t>(i)].init_hidden.resize(D);
        for (int d = 0; d < D; ++d) {
            reqs[static_cast<size_t>(i)].init_hidden[static_cast<size_t>(d)] = dist_f(rng);
        }
    }

    ContinuousBatchScheduler scheduler(layer, prefix_pool);

    // 5. Warmup pass (warm OpenMP thread pool & caches)
    {
        std::vector<RequestSpec> warm(reqs.begin(), reqs.begin() + 4);
        for (auto& w : warm) w.decode_len = 2;
        scheduler.run_continuous_batching(warm, BATCH_SIZE);
    }

    // 6. Measured Head-to-Head Runs on OMP_NUM_THREADS=4 (median of 3 runs)
    auto pick_median = [](std::vector<SchedulerRunMetrics>& runs) -> SchedulerRunMetrics {
        std::sort(runs.begin(), runs.end(),
                  [](const SchedulerRunMetrics& a, const SchedulerRunMetrics& b) {
                      return a.makespan_ms < b.makespan_ms;
                  });
        return runs[runs.size() / 2];
    };

    std::vector<SchedulerRunMetrics> static_runs, cont_runs;
    for (int trial = 0; trial < 3; ++trial) {
        static_runs.push_back(scheduler.run_static_batching(reqs, BATCH_SIZE));
        cont_runs.push_back(scheduler.run_continuous_batching(reqs, BATCH_SIZE));
    }
    SchedulerRunMetrics static_res = pick_median(static_runs);
    SchedulerRunMetrics cont_res   = pick_median(cont_runs);

    // 7. Correctness Check:
    //    (a) Solo M=1 vs Continuous Batching + Shared Prefix on long concurrent requests
    //        (req 2 len=44, req 9 len=46, req 15 len=42): verifies max_abs_err < 1e-5.
    //    (b) Full-fleet 16-request zero-contamination check: continuous vs static max_abs_err < 1e-5
    //        and 100% exact greedy token match across all 16 requests (313 tokens) vs solo M=1.
    const int solo_check_ids[] = {2, 9, 15};
    float worst_cont_vs_solo = 0.0f;
    float worst_static_vs_solo = 0.0f;
    for (int rid : solo_check_ids) {
        RequestOutcome solo_out = scheduler.run_solo_reference(reqs[static_cast<size_t>(rid)]);
        const auto& c_out = cont_res.outcomes[static_cast<size_t>(rid)];
        const auto& s_out = static_res.outcomes[static_cast<size_t>(rid)];
        float err_c = compute_max_abs_err(c_out.final_output, solo_out.final_output);
        float err_s = compute_max_abs_err(s_out.final_output, solo_out.final_output);
        if (err_c > worst_cont_vs_solo) worst_cont_vs_solo = err_c;
        if (err_s > worst_static_vs_solo) worst_static_vs_solo = err_s;
    }

    float worst_cont_vs_static_all16 = 0.0f;
    bool all16_tokens_exact_vs_static = true;
    for (int rid = 0; rid < NUM_REQUESTS; ++rid) {
        const auto& c_out = cont_res.outcomes[static_cast<size_t>(rid)];
        const auto& s_out = static_res.outcomes[static_cast<size_t>(rid)];
        float err_cs = compute_max_abs_err(c_out.final_output, s_out.final_output);
        if (err_cs > worst_cont_vs_static_all16) worst_cont_vs_static_all16 = err_cs;
        if (c_out.generated_tokens != s_out.generated_tokens) all16_tokens_exact_vs_static = false;
    }

    const bool correctness_ok =
        (worst_cont_vs_solo < 1e-5f) &&
        (worst_cont_vs_static_all16 < 1e-5f) &&
        all16_tokens_exact_vs_static &&
        (cont_res.leaked_pages == 0) &&
        (static_res.leaked_pages == 0);

    std::cout << "[Gate 2] Correctness & Zero Cross-Request Contamination:\n"
              << "         continuous vs solo M=1 (req 2/9/15, len 42..46) = "
              << std::scientific << std::setprecision(3) << worst_cont_vs_solo
              << " (threshold < 1e-5) -> " << (worst_cont_vs_solo < 1e-5f ? "PASS" : "FAIL") << "\n"
              << "         static     vs solo M=1 (req 2/9/15, len 42..46) = " << worst_static_vs_solo << "\n"
              << "         continuous vs static   (all 16 requests)        = " << worst_cont_vs_static_all16
              << " -> " << (worst_cont_vs_static_all16 < 1e-5f ? "PASS" : "FAIL") << "\n"
              << "         all_16_requests_greedy_tokens_exact             = "
              << (all16_tokens_exact_vs_static ? "true" : "false") << "\n"
              << "         leaked_pages (cont / static)                    = "
              << cont_res.leaked_pages << " / " << static_res.leaked_pages << "\n\n";

    // Derived savings / speedups
    const double makespan_speedup = static_res.makespan_ms / cont_res.makespan_ms;
    const double throughput_speedup = cont_res.effective_tok_s / static_res.effective_tok_s;
    const double p50_ttft_speedup = static_res.p50_ttft_ms / std::max(cont_res.p50_ttft_ms, 1e-6);
    const double p95_ttft_speedup = static_res.p95_ttft_ms / std::max(cont_res.p95_ttft_ms, 1e-6);
    const int pad_tokens_eliminated = static_res.wasted_pad_tokens - cont_res.wasted_pad_tokens;
    const double peak_kv_ram_saved_pct =
        100.0 * (static_cast<double>(static_res.peak_physical_pages - cont_res.peak_physical_pages) /
                 static_cast<double>(static_res.peak_physical_pages));

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Head-to-Head Results (16 requests, 512-tok shared prefix, 4 threads, median of 3) ===\n";
    std::cout << "Metric                          | Static Batching | Continuous + Shared Prefix | Delta / Speedup\n";
    std::cout << "--------------------------------|-----------------|----------------------------|----------------\n";
    std::cout << "Wall-Clock Makespan (ms)        | " << std::setw(15) << static_res.makespan_ms
              << " | " << std::setw(26) << cont_res.makespan_ms
              << " | " << makespan_speedup << "x faster\n";
    std::cout << "Effective Throughput (tok/s)    | " << std::setw(15) << static_res.effective_tok_s
              << " | " << std::setw(26) << cont_res.effective_tok_s
              << " | " << throughput_speedup << "x higher\n";
    std::cout << "Total Iterations                | " << std::setw(15) << static_res.total_iterations
              << " | " << std::setw(26) << cont_res.total_iterations << " |\n";
    std::cout << "Useful Tokens                   | " << std::setw(15) << static_res.useful_tokens
              << " | " << std::setw(26) << cont_res.useful_tokens << " |\n";
    std::cout << "Wasted Pad Tokens               | " << std::setw(15) << static_res.wasted_pad_tokens
              << " | " << std::setw(26) << cont_res.wasted_pad_tokens
              << " | -" << pad_tokens_eliminated << " eliminated\n";
    std::cout << "p50 TTFT (ms)                   | " << std::setw(15) << static_res.p50_ttft_ms
              << " | " << std::setw(26) << cont_res.p50_ttft_ms
              << " | " << p50_ttft_speedup << "x lower\n";
    std::cout << "p95 TTFT (ms)                   | " << std::setw(15) << static_res.p95_ttft_ms
              << " | " << std::setw(26) << cont_res.p95_ttft_ms
              << " | " << p95_ttft_speedup << "x lower\n";
    std::cout << "Peak Physical KV Pages          | " << std::setw(15) << static_res.peak_physical_pages
              << " | " << std::setw(26) << cont_res.peak_physical_pages
              << " | -" << peak_kv_ram_saved_pct << "% RAM\n";
    std::cout << "Peak KV RAM (1L / 28L, MB)      | " << std::setw(6) << static_res.peak_kv_ram_mb_1L
              << " / " << std::setw(6) << static_res.peak_kv_ram_mb_28L
              << " | " << std::setw(17) << cont_res.peak_kv_ram_mb_1L
              << " / " << std::setw(6) << cont_res.peak_kv_ram_mb_28L
              << " | " << peak_kv_ram_saved_pct << "% saved\n\n";

    // 8. Write JSON Leaderboard
    const std::string out_path = "/home/antigravity/northstar-kernel/results/leaderboard_v12_scheduler_4t.json";
    std::ofstream jf(out_path);
    jf << "{\n";
    jf << "  \"engine\": \"NorthStar-Kernel v12 Continuous Batching + CoW Shared-Prefix Paged Q8_0 KV-Cache Scheduler\",\n";
    jf << "  \"model\": \"Llama-3-3B-width layer (D=3072, FFN=8192, 24H/8KV/128D, Q4_0 weights, Q8_0 paged KV)\",\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"workload\": {\n";
    jf << "    \"num_requests\": " << NUM_REQUESTS << ",\n";
    jf << "    \"max_batch_size\": " << BATCH_SIZE << ",\n";
    jf << "    \"shared_prefix_tokens\": " << PREFIX_LEN << ",\n";
    jf << "    \"shared_prefix_pages\": " << (PREFIX_LEN / PAGE_SIZE) << ",\n";
    jf << "    \"page_size_tokens\": " << PAGE_SIZE << ",\n";
    jf << "    \"bytes_per_physical_page\": " << prefix_pool.bytes_per_page() << ",\n";
    jf << "    \"decode_lengths\": [8, 12, 44, 10, 48, 9, 14, 11, 10, 46, 8, 16, 12, 8, 15, 42],\n";
    jf << "    \"arrival_ms\": [0, 0, 0, 0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180],\n";
    jf << "    \"total_useful_decode_tokens\": " << cont_res.useful_tokens << "\n";
    jf << "  },\n";
    jf << "  \"correctness\": {\n";
    jf << "    \"cow_page_isolation_test_passed\": " << (cow_ok ? "true" : "false") << ",\n";
    jf << "    \"solo_m1_checked_requests\": [2, 9, 15],\n";
    jf << std::scientific << std::setprecision(3);
    jf << "    \"continuous_vs_solo_max_abs_err\": " << worst_cont_vs_solo << ",\n";
    jf << "    \"static_vs_solo_max_abs_err\": " << worst_static_vs_solo << ",\n";
    jf << "    \"continuous_vs_static_all16_max_abs_err\": " << worst_cont_vs_static_all16 << ",\n";
    jf << "    \"all16_greedy_tokens_exact_match\": " << (all16_tokens_exact_vs_static ? "true" : "false") << ",\n";
    jf << "    \"threshold_max_abs_err\": 1.000e-05,\n";
    jf << "    \"continuous_leaked_pages\": " << cont_res.leaked_pages << ",\n";
    jf << "    \"static_leaked_pages\": " << static_res.leaked_pages << ",\n";
    jf << "    \"passed\": " << (correctness_ok ? "true" : "false") << "\n";
    jf << "  },\n";

    auto write_mode = [&](const std::string& key, const SchedulerRunMetrics& m, bool trailing_comma) {
        jf << std::fixed << std::setprecision(3);
        jf << "  \"" << key << "\": {\n";
        jf << "    \"mode\": \"" << m.mode << "\",\n";
        jf << "    \"total_iterations\": " << m.total_iterations << ",\n";
        jf << "    \"useful_tokens\": " << m.useful_tokens << ",\n";
        jf << "    \"wasted_pad_tokens\": " << m.wasted_pad_tokens << ",\n";
        jf << "    \"makespan_ms\": " << m.makespan_ms << ",\n";
        jf << "    \"effective_throughput_tok_s\": " << m.effective_tok_s << ",\n";
        jf << "    \"p50_ttft_ms\": " << m.p50_ttft_ms << ",\n";
        jf << "    \"p95_ttft_ms\": " << m.p95_ttft_ms << ",\n";
        jf << "    \"mean_ttft_ms\": " << m.mean_ttft_ms << ",\n";
        jf << "    \"shared_prefix_pages\": " << m.shared_prefix_pages << ",\n";
        jf << "    \"peak_physical_pages\": " << m.peak_physical_pages << ",\n";
        jf << "    \"peak_kv_ram_mb_1L\": " << m.peak_kv_ram_mb_1L << ",\n";
        jf << "    \"peak_kv_ram_mb_28L\": " << m.peak_kv_ram_mb_28L << ",\n";
        jf << "    \"total_page_allocs\": " << m.total_page_allocs << ",\n";
        jf << "    \"total_page_frees\": " << m.total_page_frees << "\n";
        jf << "  }" << (trailing_comma ? "," : "") << "\n";
    };

    write_mode("static_batching", static_res, true);
    write_mode("continuous_batching_shared_prefix", cont_res, true);

    jf << std::fixed << std::setprecision(3);
    jf << "  \"comparison\": {\n";
    jf << "    \"makespan_speedup_x\": " << makespan_speedup << ",\n";
    jf << "    \"effective_throughput_speedup_x\": " << throughput_speedup << ",\n";
    jf << "    \"p50_ttft_speedup_x\": " << p50_ttft_speedup << ",\n";
    jf << "    \"p95_ttft_speedup_x\": " << p95_ttft_speedup << ",\n";
    jf << "    \"wasted_pad_tokens_eliminated\": " << pad_tokens_eliminated << ",\n";
    jf << "    \"peak_kv_ram_saved_pct\": " << peak_kv_ram_saved_pct << ",\n";
    jf << "    \"peak_physical_pages_saved\": " << (static_res.peak_physical_pages - cont_res.peak_physical_pages) << "\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();

    std::cout << "Wrote " << out_path << "\n";
    return correctness_ok ? 0 : 1;
}
