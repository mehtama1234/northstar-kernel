// Benchmark & Exact FP64 Verification for v52_multimodal_vlm_e2e
// (Unified End-to-End Multimodal VLM/VLA Inference Pipeline:
//   v50 Direct 3x3 Depthwise-Separable Vision Stem [28x28x64 -> 14x14x128, 196 visual tokens]
//   -> v51 Fused Flash Cross-Attention [language queries attending to 196 visual tokens]
//   -> v43 Per-Channel FP8 E4M3 Fused SwiGLU FFN + LM-Head
//   -> v22 AVX2 Top-K/Top-P Sampler)
//
// Verifies 100% end-to-end FP64 numerical equivalence (`max_abs_err < 1e-4` on output logits
// and 100% bit-exact greedy token match!) across multimodal decode (`seq_q=1`), prompt prefill
// (`seq_q=16`), and VLA action-chunking (`seq_q=32`) workloads, and benchmarks 4-core
// end-to-end latency (`ms`) and speedup vs exact scalar FP64 reference.
// Writes `results/v52_multimodal_4t.json`.

#include "../oracle/oracle_ref.hpp"
#include "../kernels/v52_multimodal_vlm_e2e.hpp"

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

namespace v52 = northstar::kernels::v52;
using namespace northstar::oracle;

struct MultimodalWorkload {
    std::string name;
    int seq_q;
    int warmup;
    int iters;
    int ref_iters;
};

struct Row {
    std::string workload;
    std::string shape;
    std::string impl;
    int threads = 1;
    int seq_q = 0;
    int vis_tokens = 196;
    int hidden_dim = 512;
    int vocab_size = 16384;
    double median_ms = 0.0;
    double ref_fp64_ms = 0.0;
    double speedup_vs_ref = 1.0;
    double vision_stem_ms = 0.0;
    double cross_attn_ms = 0.0;
    double ffn_lm_head_ms = 0.0;
    double sampler_ms = 0.0;
    double max_abs_err = 0.0;
    size_t nan_inf = 0;
    int ref_greedy_token = -1;
    int avx_greedy_token = -1;
    bool greedy_exact = false;
    bool verified = false;
};

template <typename Fn>
static double benchmark_median_ms(Fn&& fn, int warmup, int iters) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static std::vector<float> make_rand(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

static bool self_test() {
    // Compact odd-shape end-to-end multimodal test
    v52::VlmConfig cfg;
    cfg.img_h = 11; cfg.img_w = 13; cfg.img_c = 19; cfg.vis_c = 23;
    cfg.vis_stride = 2; cfg.vis_pad = 1; // 6x7 = 42 visual tokens
    cfg.num_heads = 4; cfg.num_kv_heads = 2; cfg.head_dim = 18;
    cfg.hidden_dim = cfg.num_heads * cfg.head_dim; // 72 (non-mult of 16)
    cfg.ffn_dim = 110;
    cfg.vocab_size = 257;

    auto weights = v52::init_random_vlm_weights(cfg, 52001u);
    auto img = make_rand(static_cast<size_t>(cfg.img_h) * cfg.img_w * cfg.img_c, 52002u, -1.0f, 1.0f);
    const int seq_q = 7;
    auto lang = make_rand(static_cast<size_t>(seq_q) * cfg.hidden_dim, 52003u, -1.0f, 1.0f);

    v52::VlmWorkspace ws;
    auto ref_out = v52::vlm_forward_ref_fp64(weights, seq_q, img.data(), lang.data(), 0x521234ULL);
    auto avx_out = v52::vlm_forward_avx2_omp(weights, seq_q, img.data(), lang.data(), ws, 0x521234ULL);

    auto vr = verify_arrays(avx_out.logits.data(), ref_out.logits.data(), ref_out.logits.size(), 1e-4, 1e-4);
    const bool greedy_ok = (avx_out.greedy_token == ref_out.greedy_token);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4 || !greedy_ok) {
        std::cerr << "[SELF-TEST FAIL] v52 compact odd E2E err=" << vr.max_abs_err
                  << " greedy=" << avx_out.greedy_token << " vs " << ref_out.greedy_token << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v52 Compact Odd E2E Multimodal VLM "
              << "(11x13x19->6x7x23, 42 vis_tok, seq_q=7, D=72, V=257) "
              << "max_abs_err=" << std::scientific << std::setprecision(2) << vr.max_abs_err
              << " < 1e-4, greedy_tok=" << avx_out.greedy_token << " (exact).\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v52_multimodal_4t.json";
    const int threads = omp_get_max_threads();

    if (!self_test()) {
        return 1;
    }

    // Flagship VLM/VLA Configuration:
    //   Vision stem: 28x28x64 -> 14x14x128 (196 visual tokens)
    //   Language:    D=512, H=8, KVH=4, HD=64, FFN=1536, V=16384
    v52::VlmConfig cfg;
    cfg.img_h = 28; cfg.img_w = 28; cfg.img_c = 64; cfg.vis_c = 128;
    cfg.vis_stride = 2; cfg.vis_pad = 1;
    cfg.hidden_dim = 512;
    cfg.num_heads = 8;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 64;
    cfg.ffn_dim = 1536;
    cfg.vocab_size = 16384;

    std::cout << "=== NorthStar-Kernel v52 Unified End-to-End Multimodal VLM/VLA Pipeline "
              << "(v50+v51+v43+v22, threads=" << threads << ") ===\n";
    std::cout << "  Config: Vision 28x28x64 -> 14x14x128 (" << cfg.num_vis_tokens()
              << " vis tokens) | LM D=" << cfg.hidden_dim << " H=" << cfg.num_heads
              << " KVH=" << cfg.num_kv_heads << " FFN=" << cfg.ffn_dim
              << " V=" << cfg.vocab_size << "\n";

    auto weights = v52::init_random_vlm_weights(cfg, 52100u);
    auto img = make_rand(static_cast<size_t>(cfg.img_h) * cfg.img_w * cfg.img_c, 52101u, -1.0f, 1.0f);

    const std::vector<MultimodalWorkload> workloads = {
        {"vlm_decode_q1_vis196",    1, 5, 15, 3},
        {"vlm_prefill_q16_vis196", 16, 4, 13, 3},
        {"vla_action_q32_vis196",  32, 3, 11, 3},
    };

    std::vector<Row> rows;
    bool all_verified = true;
    int exact_greedy_matches = 0;
    double worst_err = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double best_e2e_ms = 1e9;
    v52::VlmWorkspace ws;

    for (size_t idx = 0; idx < workloads.size(); ++idx) {
        const auto& w = workloads[idx];
        auto lang = make_rand(static_cast<size_t>(w.seq_q) * cfg.hidden_dim,
                              static_cast<uint32_t>(52200 + idx * 17), -1.0f, 1.0f);
        const uint64_t seed = 0x520000ULL + idx;

        // Exact FP64 E2E Reference + timing
        v52::VlmOutput ref_out;
        const double ref_ms = benchmark_median_ms([&]() {
            ref_out = v52::vlm_forward_ref_fp64(weights, w.seq_q, img.data(), lang.data(), seed);
        }, 1, w.ref_iters);

        // Verify v52 AVX2+FMA+OpenMP 4T E2E
        v52::VlmStageTimingsMs stage_t{};
        v52::VlmOutput avx_out = v52::vlm_forward_avx2_omp(
            weights, w.seq_q, img.data(), lang.data(), ws, seed, &stage_t
        );

        auto vr = verify_arrays(avx_out.logits.data(), ref_out.logits.data(), ref_out.logits.size(), 1e-4, 1e-4);
        const bool greedy_ok = (avx_out.greedy_token == ref_out.greedy_token);
        const bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-4) && greedy_ok;
        if (!ok) all_verified = false;
        if (greedy_ok) ++exact_greedy_matches;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v52 4T E2E
        v52::VlmStageTimingsMs bench_t{};
        const double avx_ms = benchmark_median_ms([&]() {
            auto tmp = v52::vlm_forward_avx2_omp(
                weights, w.seq_q, img.data(), lang.data(), ws, seed, &bench_t
            );
            (void)tmp.greedy_token;
        }, w.warmup, w.iters);

        const double sp = ref_ms / avx_ms;
        max_speedup = std::max(max_speedup, sp);
        min_speedup = std::min(min_speedup, sp);
        best_e2e_ms = std::min(best_e2e_ms, avx_ms);

        Row r;
        r.workload = w.name;
        r.shape = w.name;
        r.impl = "v52_multimodal_vlm_e2e";
        r.threads = threads;
        r.seq_q = w.seq_q;
        r.vis_tokens = cfg.num_vis_tokens();
        r.hidden_dim = cfg.hidden_dim;
        r.vocab_size = cfg.vocab_size;
        r.median_ms = avx_ms;
        r.ref_fp64_ms = ref_ms;
        r.speedup_vs_ref = sp;
        r.vision_stem_ms = bench_t.vision_stem_ms;
        r.cross_attn_ms = bench_t.cross_attn_ms;
        r.ffn_lm_head_ms = bench_t.ffn_lm_head_ms;
        r.sampler_ms = bench_t.sampler_ms;
        r.max_abs_err = vr.max_abs_err;
        r.nan_inf = vr.nan_or_inf_count;
        r.ref_greedy_token = ref_out.greedy_token;
        r.avx_greedy_token = avx_out.greedy_token;
        r.greedy_exact = greedy_ok;
        r.verified = ok;
        rows.push_back(r);

        std::cout << std::fixed
                  << "  " << std::setw(24) << std::left << w.name
                  << " | v52=" << std::setprecision(3) << r.median_ms << " ms"
                  << " (v50=" << std::setprecision(2) << r.vision_stem_ms
                  << " v51=" << r.cross_attn_ms
                  << " v43=" << r.ffn_lm_head_ms
                  << " v22=" << r.sampler_ms << ")"
                  << " | ref=" << std::setprecision(2) << r.ref_fp64_ms << " ms"
                  << " | sp=" << std::setprecision(2) << r.speedup_vs_ref << "x"
                  << " | tok=" << r.avx_greedy_token << (r.greedy_exact ? "(exact)" : "(MISMATCH)")
                  << " | err=" << std::scientific << std::setprecision(2) << r.max_abs_err
                  << " | " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // Write JSON report
    std::ofstream ofs(out_json);
    if (!ofs) {
        std::cerr << "Failed to open " << out_json << " for writing.\n";
        return 1;
    }
    ofs << "{\n";
    ofs << "  \"schema_version\": \"1.0\",\n";
    ofs << "  \"milestone\": \"v52\",\n";
    ofs << "  \"track\": \"Unified End-to-End Multimodal VLM/VLA Pipeline (v50 Vision + v51 Cross-Attn + v43 FP8 SwiGLU/LM-Head + v22 Sampler)\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"exact_greedy_matches\": " << exact_greedy_matches << ",\n";
    ofs << "  \"total_workloads\": " << rows.size() << ",\n";
    ofs << "  \"worst_logit_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    ofs << "  \"summary\": {\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"decode_q1_e2e_ms\": " << rows[0].median_ms << ",\n";
    ofs << "    \"prefill_q16_e2e_ms\": " << rows[1].median_ms << ",\n";
    ofs << "    \"vla_q32_e2e_ms\": " << rows[2].median_ms << ",\n";
    ofs << "    \"best_e2e_ms\": " << best_e2e_ms << ",\n";
    ofs << "    \"max_speedup_vs_ref\": " << max_speedup << ",\n";
    ofs << "    \"min_speedup_vs_ref\": " << min_speedup << ",\n";
    ofs << "    \"vis_tokens\": " << cfg.num_vis_tokens() << ",\n";
    ofs << "    \"workloads_verified\": " << rows.size() << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"workload\": \"" << r.workload << "\",\n";
        ofs << "      \"shape\": \"" << r.shape << "\",\n";
        ofs << "      \"impl\": \"" << r.impl << "\",\n";
        ofs << "      \"threads\": " << r.threads << ",\n";
        ofs << "      \"seq_q\": " << r.seq_q << ",\n";
        ofs << "      \"vis_tokens\": " << r.vis_tokens << ",\n";
        ofs << "      \"hidden_dim\": " << r.hidden_dim << ",\n";
        ofs << "      \"vocab_size\": " << r.vocab_size << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"median_ms\": " << r.median_ms << ",\n";
        ofs << "      \"ref_fp64_ms\": " << r.ref_fp64_ms << ",\n";
        ofs << "      \"speedup_vs_ref\": " << r.speedup_vs_ref << ",\n";
        ofs << "      \"vision_stem_ms\": " << r.vision_stem_ms << ",\n";
        ofs << "      \"cross_attn_ms\": " << r.cross_attn_ms << ",\n";
        ofs << "      \"ffn_lm_head_ms\": " << r.ffn_lm_head_ms << ",\n";
        ofs << "      \"sampler_ms\": " << r.sampler_ms << ",\n";
        ofs << "      \"max_abs_err\": " << std::scientific << std::setprecision(6) << r.max_abs_err << ",\n";
        ofs << "      \"nan_inf\": " << r.nan_inf << ",\n";
        ofs << "      \"ref_greedy_token\": " << r.ref_greedy_token << ",\n";
        ofs << "      \"avx_greedy_token\": " << r.avx_greedy_token << ",\n";
        ofs << "      \"greedy_exact\": " << (r.greedy_exact ? "true" : "false") << ",\n";
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false") << ")\n";
    return all_verified ? 0 : 1;
}
