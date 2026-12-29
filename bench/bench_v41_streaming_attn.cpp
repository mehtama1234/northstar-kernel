// Benchmark for v41_streaming_sink_attn:
// O(1)-Memory Infinite-Context StreamingLLM Sink-Token + Sliding-Window Ring-Buffer GQA Decode
// Compares head-to-head on 4 cores against full O(T) v6::flash_gqa_attn_avx2_omp at simulated
// stream positions pos = 4K, 16K, 64K, 128K (Llama-3-8B GQA: H=32, KVH=8, D=128) for both
// W=512 (S=4, C=516) and W=1024 (S=4, C=1028).
// Verifies EVERY configuration against exact FP64 reference (max_abs_err < 1e-5, zero NaN/Inf).

#include "../kernels/v6_flash_attn_rope.hpp"
#include "../kernels/v41_streaming_sink_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace v6 = northstar::kernels::v6;
namespace v41 = northstar::kernels::v41;

struct BenchRow {
    int stream_pos;
    std::string pos_label;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int n_sinks;
    int window_size;
    int active_kv_len;
    double v6_full_ms;
    double v41_streaming_ms;
    double speedup_vs_v6_full;
    double v6_kv_ram_mb;
    double v41_kv_ram_mb;
    double kv_ram_reduction_x;
    double max_abs_err;
    double nrmse;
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

struct ErrStats {
    double max_abs_err = 0.0;
    double nrmse = 0.0;
    bool finite_ok = true;
};

ErrStats compare_fp32(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats st;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.finite_ok = false;
            continue;
        }
        double diff = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        double ad = std::fabs(diff);
        if (ad > st.max_abs_err) st.max_abs_err = ad;
        sq_err += diff * diff;
        sq_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    st.nrmse = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err);
    return st;
}

// Exhaustive step-by-step ring-buffer wrap-around & sink-pinning self-test.
bool self_test_ring_wraparound(double& worst_err_out) {
    const int H = 6, KVH = 2, D = 64, S = 4, W = 13;
    const float theta = 500000.0f;
    std::mt19937 rng(41001);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    v41::StreamingSinkKVCache cache;
    cache.init(H, KVH, D, S, W, theta);

    std::vector<float> Q(static_cast<size_t>(H) * D);
    std::vector<float> K_new(static_cast<size_t>(KVH) * D);
    std::vector<float> V_new(static_cast<size_t>(KVH) * D);
    std::vector<float> out_avx(static_cast<size_t>(H) * D);
    std::vector<float> out_ref(static_cast<size_t>(H) * D);

    // Save first S sink keys to prove they are NEVER overwritten after wrap-around
    std::vector<std::vector<float>> saved_sinks(S);

    worst_err_out = 0.0;
    for (int pos = 0; pos < 45; ++pos) {
        for (float& x : Q) x = dist(rng);
        for (float& x : K_new) x = dist(rng);
        for (float& x : V_new) x = dist(rng);
        if (pos < S) saved_sinks[pos] = K_new;

        cache.step(Q.data(), K_new.data(), V_new.data(), out_avx.data(), true);

        // Verify sink slots [0 .. min(pos, S-1)] are bit-exact preserved
        const int cap = S + W;
        for (int s = 0; s <= std::min(pos, S - 1); ++s) {
            for (int kv_h = 0; kv_h < KVH; ++kv_h) {
                for (int d = 0; d < D; ++d) {
                    const float got = cache.k_cache[(static_cast<size_t>(kv_h) * cap + s) * D + d];
                    const float exp = saved_sinks[s][static_cast<size_t>(kv_h) * D + d];
                    if (got != exp) {
                        std::cerr << "FAIL: sink slot " << s << " overwritten at pos=" << pos << "\n";
                        return false;
                    }
                }
            }
        }

        v41::streaming_sink_gqa_decode_ref_fp64(
            H, KVH, D, S, W, pos, Q.data(), cache.k_cache.data(), cache.v_cache.data(),
            out_ref.data(), theta, true
        );

        ErrStats st = compare_fp32(out_avx, out_ref);
        if (st.max_abs_err > worst_err_out) worst_err_out = st.max_abs_err;
        if (!st.finite_ok || st.max_abs_err >= 1e-5) {
            std::cerr << "FAIL: self-test at pos=" << pos
                      << " max_abs_err=" << st.max_abs_err << "\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    const std::string out_json = (argc > 1) ? argv[1] : "results/v41_streaming_attn_4t.json";
    const int threads = omp_get_max_threads();

    double self_test_err = 0.0;
    const bool self_test_ok = self_test_ring_wraparound(self_test_err);
    if (!self_test_ok) {
        std::cerr << "v41 StreamingLLM ring-buffer self-test FAILED!\n";
        return 1;
    }

    // Llama-3-8B GQA geometry: H=32, KVH=8, D=128
    const int H = 32;
    const int KVH = 8;
    const int D = 128;
    const int S = 4;
    const float theta = 500000.0f;

    const std::vector<std::pair<int, std::string>> positions = {
        {4096,   "4K"},
        {16384,  "16K"},
        {65536,  "64K"},
        {131072, "128K"},
    };
    const std::vector<int> windows = {512, 1024};

    std::mt19937 rng(41042);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> Q(static_cast<size_t>(H) * D);
    std::vector<float> K_new(static_cast<size_t>(KVH) * D);
    std::vector<float> V_new(static_cast<size_t>(KVH) * D);
    for (float& x : Q) x = dist(rng);
    for (float& x : K_new) x = dist(rng);
    for (float& x : V_new) x = dist(rng);

    std::vector<float> out_v6(static_cast<size_t>(H) * D, 0.0f);
    std::vector<float> out_v41(static_cast<size_t>(H) * D, 0.0f);
    std::vector<float> out_ref(static_cast<size_t>(H) * D, 0.0f);

    // Measure full v6 O(T) GQA decode latency once per stream position
    std::vector<double> v6_ms_per_pos(positions.size(), 0.0);
    for (size_t pi = 0; pi < positions.size(); ++pi) {
        const int seq_kv = positions[pi].first;
        const size_t kv_elems = static_cast<size_t>(KVH) * seq_kv * D;
        std::vector<float> K_full(kv_elems);
        std::vector<float> V_full(kv_elems);
        // Deterministic fast fill
        for (size_t i = 0; i < kv_elems; ++i) {
            uint32_t h = static_cast<uint32_t>((i * 2654435761u) ^ 0x9e3779b9u);
            K_full[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
            V_full[i] = (static_cast<float>((h >> 16) & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
        }
        const int iters = (seq_kv >= 65536) ? 5 : 9;
        const int warmup = (seq_kv >= 65536) ? 1 : 2;
        v6_ms_per_pos[pi] = measure_median_ms([&]() {
            v6::flash_gqa_attn_avx2_omp(
                1, seq_kv, H, KVH, D, Q.data(), K_full.data(), V_full.data(), out_v6.data(), false
            );
        }, warmup, iters);
    }

    std::vector<BenchRow> rows;
    bool all_verified = self_test_ok;

    std::cout << "NorthStar-Kernel v41 StreamingLLM Sink+Window GQA Decode (" << threads << "T)\n";
    std::cout << "  Self-test (S=4, W=13, 45 wrap-around steps): PASS (worst max_abs_err="
              << std::scientific << std::setprecision(3) << self_test_err << ")\n";
    std::cout << std::fixed;
    std::cout << "-----------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(6) << "Pos"
              << std::setw(8) << "Window"
              << std::right << std::setw(11) << "v6_Full_ms"
              << std::setw(11) << "v41_ms"
              << std::setw(10) << "Speedup"
              << std::setw(12) << "v6_RAM_MB"
              << std::setw(11) << "v41_MB"
              << std::setw(11) << "RAM_Save"
              << std::setw(12) << "max_err"
              << "  Status\n";
    std::cout << "-----------------------------------------------------------------------------------------------------\n";

    for (int W : windows) {
        const int cap = S + W;
        const size_t cache_elems = static_cast<size_t>(KVH) * cap * D;
        std::vector<float> K_cache(cache_elems);
        std::vector<float> V_cache(cache_elems);
        for (size_t i = 0; i < cache_elems; ++i) {
            K_cache[i] = dist(rng);
            V_cache[i] = dist(rng);
        }

        for (size_t pi = 0; pi < positions.size(); ++pi) {
            const int pos = positions[pi].first;
            const std::string& label = positions[pi].second;

            // Benchmark v41 at simulated stream_pos = pos - 1 (total_tokens = pos)
            const int stream_pos = pos - 1;
            const double v41_ms = measure_median_ms([&]() {
                v41::streaming_sink_gqa_decode_step_avx2_omp(
                    H, KVH, D, S, W, stream_pos,
                    Q.data(), K_new.data(), V_new.data(),
                    K_cache.data(), V_cache.data(),
                    out_v41.data(), theta, true
                );
            }, 3, 15);

            // Verify exact numerical match vs FP64 reference on the exact post-append cache
            v41::streaming_sink_gqa_decode_ref_fp64(
                H, KVH, D, S, W, stream_pos,
                Q.data(), K_cache.data(), V_cache.data(),
                out_ref.data(), theta, true
            );
            ErrStats st = compare_fp32(out_v41, out_ref);
            const bool verified = st.finite_ok && (st.max_abs_err < 1e-5);
            if (!verified) all_verified = false;

            const double v6_ram_mb = (2.0 * KVH * static_cast<double>(pos) * D * sizeof(float)) / (1024.0 * 1024.0);
            const double v41_ram_mb = (2.0 * KVH * static_cast<double>(cap) * D * sizeof(float)) / (1024.0 * 1024.0);
            const double ram_red = v6_ram_mb / v41_ram_mb;
            const double sp = v6_ms_per_pos[pi] / v41_ms;

            BenchRow row;
            row.stream_pos = pos;
            row.pos_label = label;
            row.num_heads = H;
            row.num_kv_heads = KVH;
            row.head_dim = D;
            row.n_sinks = S;
            row.window_size = W;
            row.active_kv_len = cap;
            row.v6_full_ms = v6_ms_per_pos[pi];
            row.v41_streaming_ms = v41_ms;
            row.speedup_vs_v6_full = sp;
            row.v6_kv_ram_mb = v6_ram_mb;
            row.v41_kv_ram_mb = v41_ram_mb;
            row.kv_ram_reduction_x = ram_red;
            row.max_abs_err = st.max_abs_err;
            row.nrmse = st.nrmse;
            row.finite_ok = st.finite_ok;
            row.verified = verified;
            rows.push_back(row);

            std::cout << std::left << std::setw(6) << label
                      << std::setw(8) << ("S4+W" + std::to_string(W))
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(11) << row.v6_full_ms
                      << std::setw(11) << row.v41_streaming_ms
                      << std::setw(9) << row.speedup_vs_v6_full << "x"
                      << std::setw(12) << std::setprecision(2) << row.v6_kv_ram_mb
                      << std::setw(11) << row.v41_kv_ram_mb
                      << std::setw(10) << std::setprecision(1) << row.kv_ram_reduction_x << "x"
                      << std::setw(12) << std::scientific << std::setprecision(2) << row.max_abs_err
                      << "  " << (verified ? "PASS" : "FAIL") << "\n";
        }
    }

    // Compute O(1) latency stability & headline metrics
    double max_sp_w512 = 0.0, max_ram_w512 = 0.0;
    double max_sp_w1024 = 0.0, max_ram_w1024 = 0.0;
    double min_lat_w512 = 1e9, max_lat_w512 = 0.0;
    double worst_err = self_test_err;
    for (const auto& r : rows) {
        if (r.max_abs_err > worst_err) worst_err = r.max_abs_err;
        if (r.window_size == 512) {
            max_sp_w512 = std::max(max_sp_w512, r.speedup_vs_v6_full);
            max_ram_w512 = std::max(max_ram_w512, r.kv_ram_reduction_x);
            min_lat_w512 = std::min(min_lat_w512, r.v41_streaming_ms);
            max_lat_w512 = std::max(max_lat_w512, r.v41_streaming_ms);
        } else if (r.window_size == 1024) {
            max_sp_w1024 = std::max(max_sp_w1024, r.speedup_vs_v6_full);
            max_ram_w1024 = std::max(max_ram_w1024, r.kv_ram_reduction_x);
        }
    }

    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"kernel\": \"v41_streaming_sink_attn\",\n";
    jf << "  \"description\": \"O(1)-Memory Infinite-Context StreamingLLM Sink-Token + Sliding-Window Ring-Buffer GQA Decode (AVX2+FMA+OpenMP)\",\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"gqa_config\": {\"num_heads\": " << H << ", \"num_kv_heads\": " << KVH << ", \"head_dim\": " << D << ", \"n_sinks\": " << S << ", \"rope_theta\": " << std::fixed << std::setprecision(1) << theta << "},\n";
    jf << "  \"ring_wraparound_self_test_passed\": " << (self_test_ok ? "true" : "false") << ",\n";
    jf << "  \"ring_wraparound_self_test_max_abs_err\": " << std::scientific << std::setprecision(6) << self_test_err << ",\n";
    jf << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    jf << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    jf << "  \"summary\": {\n";
    jf << "    \"w512_128k_speedup_vs_v6_full\": " << std::fixed << std::setprecision(3) << max_sp_w512 << ",\n";
    jf << "    \"w512_128k_kv_ram_reduction_x\": " << std::setprecision(2) << max_ram_w512 << ",\n";
    jf << "    \"w512_o1_latency_min_ms\": " << std::setprecision(4) << min_lat_w512 << ",\n";
    jf << "    \"w512_o1_latency_max_ms\": " << std::setprecision(4) << max_lat_w512 << ",\n";
    jf << "    \"w1024_128k_speedup_vs_v6_full\": " << std::setprecision(3) << max_sp_w1024 << ",\n";
    jf << "    \"w1024_128k_kv_ram_reduction_x\": " << std::setprecision(2) << max_ram_w1024 << "\n";
    jf << "  },\n";
    jf << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\n";
        jf << "      \"stream_pos\": " << r.stream_pos << ",\n";
        jf << "      \"pos_label\": \"" << r.pos_label << "\",\n";
        jf << "      \"num_heads\": " << r.num_heads << ",\n";
        jf << "      \"num_kv_heads\": " << r.num_kv_heads << ",\n";
        jf << "      \"head_dim\": " << r.head_dim << ",\n";
        jf << "      \"n_sinks\": " << r.n_sinks << ",\n";
        jf << "      \"window_size\": " << r.window_size << ",\n";
        jf << "      \"active_kv_len\": " << r.active_kv_len << ",\n";
        jf << "      \"v6_full_ms\": " << std::fixed << std::setprecision(4) << r.v6_full_ms << ",\n";
        jf << "      \"v41_streaming_ms\": " << std::fixed << std::setprecision(4) << r.v41_streaming_ms << ",\n";
        jf << "      \"speedup_vs_v6_full\": " << std::fixed << std::setprecision(3) << r.speedup_vs_v6_full << ",\n";
        jf << "      \"v6_kv_ram_mb\": " << std::fixed << std::setprecision(3) << r.v6_kv_ram_mb << ",\n";
        jf << "      \"v41_kv_ram_mb\": " << std::fixed << std::setprecision(3) << r.v41_kv_ram_mb << ",\n";
        jf << "      \"kv_ram_reduction_x\": " << std::fixed << std::setprecision(2) << r.kv_ram_reduction_x << ",\n";
        jf << "      \"max_abs_err\": " << std::scientific << std::setprecision(6) << r.max_abs_err << ",\n";
        jf << "      \"nrmse\": " << std::scientific << std::setprecision(6) << r.nrmse << ",\n";
        jf << "      \"finite_ok\": " << (r.finite_ok ? "true" : "false") << ",\n";
        jf << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        jf << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "  [OK] Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false") << ")\n";
    return all_verified ? 0 : 1;
}
