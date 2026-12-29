// Benchmark & Full FP64 Verification for v46_multilayer_e2e
// (Full 4-Layer Llama-3-Style Quantized Transformer E2E Inference Pipeline)
//
// Model Config:
//   L = 4 layers, D = 1024, H = 16, KVH = 4 (GQA 4:1), HD = 64, FFN = 2816, Vocab = 32000
// Pipeline:
//   Emb -> 4x [RMSNorm -> QKV Proj (v43 FP8) -> RoPE -> GQA KV-Cache Attn -> O-Proj + Res
//              -> RMSNorm -> Fused SwiGLU (v43 FP8) -> Down-Proj + Res]
//   -> Final RMSNorm -> LM-Head (v43 FP8) -> v22 Top-K/Top-P Sampler
//
// Verifies:
//   - Layer-by-layer FP64 hidden-state equivalence across all 4 layers (max_abs_err < 1e-4)
//   - Prefill & 32-step decode 32,000-dim logit FP64 equivalence (max_abs_err < 1e-4)
//   - 32/32 (100%) bit-exact greedy token match vs scalar FP64 reference
// Reports real 4-core prefill tok/s, decode tok/s, TTFT (ms), TPOT (ms/tok) vs scalar reference.

#include "../oracle/oracle_ref.hpp"
#include "../kernels/v46_multilayer_e2e.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

using namespace northstar::oracle;
namespace v46 = northstar::kernels::v46;

static bool self_test_compact() {
    v46::TransformerConfig cfg;
    cfg.num_layers = 2;
    cfg.hidden_dim = 128;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.ffn_dim = 256;
    cfg.vocab_size = 512;
    cfg.max_seq_len = 64;

    auto model = v46::build_random_transformer(cfg, 46001);
    v46::KVCache kv_fast;
    v46::KVCacheFP64 kv_ref;
    v46::ScratchBuffers buf;
    kv_fast.init(cfg);
    kv_ref.init(cfg);

    const std::vector<int> prompt = {1, 7, 42, 13, 255};
    std::vector<float> logits_ref;
    std::vector<std::vector<float>> layers_fast, layers_ref;

    v46::forward_tokens_avx2_omp(model, prompt.data(), static_cast<int>(prompt.size()), kv_fast, buf, &layers_fast);
    v46::forward_tokens_ref_fp64(model, prompt.data(), static_cast<int>(prompt.size()), kv_ref, logits_ref, &layers_ref);

    for (int l = 0; l < cfg.num_layers; ++l) {
        auto vr = verify_arrays(layers_fast[static_cast<size_t>(l)].data(),
                                layers_ref[static_cast<size_t>(l)].data(),
                                static_cast<size_t>(cfg.hidden_dim), 1e-4, 1e-4);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) {
            std::cerr << "[SELF-TEST FAIL] Compact layer " << l << " err=" << vr.max_abs_err << "\n";
            return false;
        }
    }
    auto vr_l = verify_arrays(buf.logits.data(), logits_ref.data(), static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
    if (vr_l.nan_or_inf_count != 0 || vr_l.max_abs_err >= 1e-4) {
        std::cerr << "[SELF-TEST FAIL] Compact logits err=" << vr_l.max_abs_err << "\n";
        return false;
    }

    // Test v22 Top-K/Top-P nucleus sampling path
    std::vector<float> logits_copy = buf.logits;
    uint64_t rng_state = 123456789ULL;
    int tok_nuc = v46::sample_next_token_v22(
        cfg, logits_copy.data(), prompt.data(), static_cast<int>(prompt.size()),
        1.1f, 0.8f, 40, 0.9f, rng_state);
    if (tok_nuc < 0 || tok_nuc >= cfg.vocab_size) {
        std::cerr << "[SELF-TEST FAIL] Nucleus sampler returned invalid token " << tok_nuc << "\n";
        return false;
    }

    std::cout << "[SELF-TEST PASS] Compact 2-layer E2E (D=128, V=512) + v22 Top-K/Top-P sampler verified (logit err="
              << std::scientific << std::setprecision(2) << vr_l.max_abs_err << ").\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v46_multilayer_e2e_4t.json";
    const int threads = omp_get_max_threads();

    if (!self_test_compact()) {
        return 1;
    }

    v46::TransformerConfig cfg;
    cfg.num_layers = 4;
    cfg.hidden_dim = 1024;
    cfg.num_heads = 16;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 64;
    cfg.ffn_dim = 2816;
    cfg.vocab_size = 32000;
    cfg.max_seq_len = 256;

    const int prompt_len = 32;
    const int gen_tokens = 32;

    std::cout << "=== NorthStar-Kernel v46 Full 4-Layer Llama-3-Style Quantized Transformer E2E "
              << "(L=" << cfg.num_layers << ", D=" << cfg.hidden_dim
              << ", H=" << cfg.num_heads << ", KVH=" << cfg.num_kv_heads
              << ", HD=" << cfg.head_dim << ", FFN=" << cfg.ffn_dim
              << ", V=" << cfg.vocab_size << ", threads=" << threads << ") ===\n";

    auto model = v46::build_random_transformer(cfg, 46046);
    const double fp32_mb = static_cast<double>(model.total_fp32_linear_bytes()) / (1024.0 * 1024.0);
    const double q_mb    = static_cast<double>(model.total_quantized_bytes()) / (1024.0 * 1024.0);
    const double comp_x  = fp32_mb / q_mb;

    std::vector<int> prompt(static_cast<size_t>(prompt_len));
    for (int i = 0; i < prompt_len; ++i) {
        prompt[static_cast<size_t>(i)] = (17 + i * 977) % cfg.vocab_size;
    }

    // ------------------------------------------------------------------------
    // 1) Full Layer-by-Layer + 32-Token Autoregressive FP64 Verification
    //    (also measures scalar FP64 reference prefill & decode latency)
    // ------------------------------------------------------------------------
    v46::KVCache kv_fast;
    v46::KVCacheFP64 kv_ref;
    v46::ScratchBuffers buf;
    kv_fast.init(cfg);
    kv_ref.init(cfg);

    std::vector<std::vector<float>> prefill_layers_fast, prefill_layers_ref;
    std::vector<float> ref_logits;

    auto t_ref_p0 = std::chrono::steady_clock::now();
    v46::forward_tokens_ref_fp64(model, prompt.data(), prompt_len, kv_ref, ref_logits, &prefill_layers_ref);
    int ref_tok0 = v46::greedy_argmax_ref(ref_logits);
    auto t_ref_p1 = std::chrono::steady_clock::now();
    const double ref_ttft_ms = std::chrono::duration<double, std::milli>(t_ref_p1 - t_ref_p0).count();

    v46::forward_tokens_avx2_omp(model, prompt.data(), prompt_len, kv_fast, buf, &prefill_layers_fast);
    uint64_t rng_greedy = 42ULL;
    int fast_tok0 = v46::sample_next_token_v22(
        cfg, buf.logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_greedy);

    std::vector<double> layer_max_errs(static_cast<size_t>(cfg.num_layers), 0.0);
    bool layers_ok = true;
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto vr = verify_arrays(prefill_layers_fast[static_cast<size_t>(l)].data(),
                                prefill_layers_ref[static_cast<size_t>(l)].data(),
                                static_cast<size_t>(cfg.hidden_dim), 1e-4, 1e-4);
        layer_max_errs[static_cast<size_t>(l)] = vr.max_abs_err;
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) layers_ok = false;
        std::cout << "  [Layer " << l << " FP64 Check] "
                  << (vr.max_abs_err < 1e-4 && vr.nan_or_inf_count == 0 ? "PASS" : "FAIL")
                  << " | max_abs_err=" << std::scientific << std::setprecision(3) << vr.max_abs_err << "\n";
    }

    auto vr_prefill_logits = verify_arrays(buf.logits.data(), ref_logits.data(),
                                           static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
    const double prefill_logit_err = vr_prefill_logits.max_abs_err;
    bool logits_ok = (vr_prefill_logits.nan_or_inf_count == 0) && (prefill_logit_err < 1e-4);

    // Generate 32 tokens autoregressively (tok0 is step 0, plus 31 decode steps -> 32 generated tokens total)
    std::vector<int> fast_tokens;
    std::vector<int> ref_tokens;
    fast_tokens.reserve(static_cast<size_t>(gen_tokens));
    ref_tokens.reserve(static_cast<size_t>(gen_tokens));
    fast_tokens.push_back(fast_tok0);
    ref_tokens.push_back(ref_tok0);

    double worst_decode_logit_err = prefill_logit_err;
    double ref_decode_total_ms = 0.0;

    int cur_fast_tok = fast_tok0;
    int cur_ref_tok = ref_tok0;
    for (int step = 1; step < gen_tokens; ++step) {
        auto tr0 = std::chrono::steady_clock::now();
        v46::forward_tokens_ref_fp64(model, &cur_ref_tok, 1, kv_ref, ref_logits, nullptr);
        int next_ref = v46::greedy_argmax_ref(ref_logits);
        auto tr1 = std::chrono::steady_clock::now();
        ref_decode_total_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

        v46::forward_tokens_avx2_omp(model, &cur_fast_tok, 1, kv_fast, buf, nullptr);
        int next_fast = v46::sample_next_token_v22(
            cfg, buf.logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_greedy);

        auto vr_step = verify_arrays(buf.logits.data(), ref_logits.data(),
                                     static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
        if (vr_step.max_abs_err > worst_decode_logit_err) worst_decode_logit_err = vr_step.max_abs_err;
        if (vr_step.nan_or_inf_count != 0 || vr_step.max_abs_err >= 1e-4) logits_ok = false;

        fast_tokens.push_back(next_fast);
        ref_tokens.push_back(next_ref);
        cur_fast_tok = next_fast;
        cur_ref_tok = next_ref;
    }

    int exact_token_matches = 0;
    for (int i = 0; i < gen_tokens; ++i) {
        if (fast_tokens[static_cast<size_t>(i)] == ref_tokens[static_cast<size_t>(i)]) {
            exact_token_matches++;
        }
    }
    const bool tokens_exact = (exact_token_matches == gen_tokens);

    std::cout << "  [E2E Verification] layers_ok=" << (layers_ok ? "true" : "false")
              << " | prefill_logit_err=" << std::scientific << std::setprecision(3) << prefill_logit_err
              << " | worst_32step_logit_err=" << worst_decode_logit_err
              << " | greedy_tokens=" << exact_token_matches << "/" << gen_tokens << "\n";

    // ------------------------------------------------------------------------
    // 2) Benchmark Fast 4-Core AVX2+FMA+OpenMP Prefill & 32-Token Decode
    //    (1 warmup + 3 timed runs -> median TTFT, TPOT, prefill tok/s, decode tok/s)
    // ------------------------------------------------------------------------
    const int timed_runs = 3;
    std::vector<double> ttft_samples;
    std::vector<double> decode_total_samples;
    ttft_samples.reserve(timed_runs);
    decode_total_samples.reserve(timed_runs);

    for (int run = -1; run < timed_runs; ++run) {
        kv_fast.reset();
        uint64_t rng_run = 42ULL;

        auto tp0 = std::chrono::steady_clock::now();
        v46::forward_tokens_avx2_omp(model, prompt.data(), prompt_len, kv_fast, buf, nullptr);
        int tok = v46::sample_next_token_v22(
            cfg, buf.logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_run);
        auto tp1 = std::chrono::steady_clock::now();

        auto td0 = std::chrono::steady_clock::now();
        for (int step = 1; step < gen_tokens; ++step) {
            v46::forward_tokens_avx2_omp(model, &tok, 1, kv_fast, buf, nullptr);
            tok = v46::sample_next_token_v22(
                cfg, buf.logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_run);
        }
        auto td1 = std::chrono::steady_clock::now();

        if (run >= 0) {
            ttft_samples.push_back(std::chrono::duration<double, std::milli>(tp1 - tp0).count());
            decode_total_samples.push_back(std::chrono::duration<double, std::milli>(td1 - td0).count());
        }
    }

    std::sort(ttft_samples.begin(), ttft_samples.end());
    std::sort(decode_total_samples.begin(), decode_total_samples.end());

    const double fast_ttft_ms = ttft_samples[ttft_samples.size() / 2];
    const double fast_decode_total_ms = decode_total_samples[decode_total_samples.size() / 2];
    const int decode_steps = gen_tokens - 1;

    const double fast_tpot_ms = fast_decode_total_ms / static_cast<double>(decode_steps);
    const double ref_tpot_ms  = ref_decode_total_ms / static_cast<double>(decode_steps);

    const double fast_prefill_tps = static_cast<double>(prompt_len) / (fast_ttft_ms * 1e-3);
    const double ref_prefill_tps  = static_cast<double>(prompt_len) / (ref_ttft_ms * 1e-3);

    const double fast_decode_tps  = 1000.0 / fast_tpot_ms;
    const double ref_decode_tps   = 1000.0 / ref_tpot_ms;

    const double speedup_prefill = ref_ttft_ms / fast_ttft_ms;
    const double speedup_decode  = ref_tpot_ms / fast_tpot_ms;

    const bool all_verified = layers_ok && logits_ok && tokens_exact;

    std::cout << std::fixed << std::setprecision(2)
              << "  [Ref  Scalar FP64] TTFT=" << ref_ttft_ms << " ms (" << ref_prefill_tps << " tok/s) | "
              << "TPOT=" << ref_tpot_ms << " ms/tok (" << ref_decode_tps << " tok/s)\n"
              << "  [Fast v46 4T AVX2] TTFT=" << fast_ttft_ms << " ms (" << fast_prefill_tps << " tok/s, "
              << speedup_prefill << "x) | "
              << "TPOT=" << fast_tpot_ms << " ms/tok (" << fast_decode_tps << " tok/s, "
              << speedup_decode << "x)\n"
              << "  [Weights] FP32=" << fp32_mb << " MB -> Quantized FP8=" << q_mb
              << " MB (" << comp_x << "x compression)\n";

    // Write JSON report
    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"kernel\": \"v46_multilayer_e2e\",\n";
    ofs << "  \"architecture\": \"4-Layer Llama-3-Style Quantized Transformer (RMSNorm + v43 FP8 QKV + RoPE + GQA KV-Cache + v43 Fused SwiGLU + LM-Head + v22 Sampler)\",\n";
    ofs << "  \"config\": {\n";
    ofs << "    \"num_layers\": " << cfg.num_layers << ",\n";
    ofs << "    \"hidden_dim\": " << cfg.hidden_dim << ",\n";
    ofs << "    \"num_heads\": " << cfg.num_heads << ",\n";
    ofs << "    \"num_kv_heads\": " << cfg.num_kv_heads << ",\n";
    ofs << "    \"head_dim\": " << cfg.head_dim << ",\n";
    ofs << "    \"ffn_dim\": " << cfg.ffn_dim << ",\n";
    ofs << "    \"vocab_size\": " << cfg.vocab_size << ",\n";
    ofs << "    \"prompt_len\": " << prompt_len << ",\n";
    ofs << "    \"generated_tokens\": " << gen_tokens << "\n";
    ofs << "  },\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"fp32_weight_mb\": " << std::fixed << std::setprecision(2) << fp32_mb << ",\n";
    ofs << "  \"quantized_weight_mb\": " << std::setprecision(2) << q_mb << ",\n";
    ofs << "  \"compression_ratio_vs_fp32\": " << std::setprecision(4) << comp_x << ",\n";
    ofs << "  \"layer_max_abs_err\": [";
    for (int l = 0; l < cfg.num_layers; ++l) {
        ofs << std::scientific << std::setprecision(3) << layer_max_errs[static_cast<size_t>(l)]
            << (l + 1 < cfg.num_layers ? ", " : "");
    }
    ofs << "],\n";
    ofs << "  \"prefill_logit_max_abs_err\": " << std::scientific << std::setprecision(3) << prefill_logit_err << ",\n";
    ofs << "  \"worst_decode_logit_max_abs_err\": " << std::scientific << std::setprecision(3) << worst_decode_logit_err << ",\n";
    ofs << "  \"exact_greedy_token_matches\": " << exact_token_matches << ",\n";
    ofs << "  \"total_generated_tokens\": " << gen_tokens << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"summary\": {\n";
    ofs << "    \"ttft_ms\": " << std::fixed << std::setprecision(3) << fast_ttft_ms << ",\n";
    ofs << "    \"ref_ttft_ms\": " << std::setprecision(3) << ref_ttft_ms << ",\n";
    ofs << "    \"prefill_tok_per_s\": " << std::setprecision(2) << fast_prefill_tps << ",\n";
    ofs << "    \"ref_prefill_tok_per_s\": " << std::setprecision(2) << ref_prefill_tps << ",\n";
    ofs << "    \"speedup_prefill_vs_ref\": " << std::setprecision(2) << speedup_prefill << ",\n";
    ofs << "    \"tpot_ms\": " << std::setprecision(3) << fast_tpot_ms << ",\n";
    ofs << "    \"ref_tpot_ms\": " << std::setprecision(3) << ref_tpot_ms << ",\n";
    ofs << "    \"decode_tok_per_s\": " << std::setprecision(2) << fast_decode_tps << ",\n";
    ofs << "    \"ref_decode_tok_per_s\": " << std::setprecision(2) << ref_decode_tps << ",\n";
    ofs << "    \"speedup_decode_vs_ref\": " << std::setprecision(2) << speedup_decode << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    ofs << "    {"
        << "\"workload\":\"4layer_e2e_prefill\","
        << "\"split\":\"e2e\","
        << "\"shape\":\"4L_D1024_V32K_P32\","
        << "\"impl\":\"ref_scalar_fp64\","
        << "\"threads\":1,"
        << "\"median_ms\":" << std::fixed << std::setprecision(3) << ref_ttft_ms << ","
        << "\"tok_per_s\":" << std::setprecision(2) << ref_prefill_tps << ","
        << "\"speedup_vs_ref\":1.000,"
        << "\"max_abs_err\":0.000e+00,"
        << "\"verified\":true"
        << "},\n";
    ofs << "    {"
        << "\"workload\":\"4layer_e2e_prefill\","
        << "\"split\":\"e2e\","
        << "\"shape\":\"4L_D1024_V32K_P32\","
        << "\"impl\":\"v46_multilayer_e2e_4t\","
        << "\"threads\":" << threads << ","
        << "\"median_ms\":" << std::fixed << std::setprecision(3) << fast_ttft_ms << ","
        << "\"tok_per_s\":" << std::setprecision(2) << fast_prefill_tps << ","
        << "\"speedup_vs_ref\":" << std::setprecision(3) << speedup_prefill << ","
        << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << prefill_logit_err << ","
        << "\"exact_tokens\":" << exact_token_matches << ","
        << "\"total_tokens\":" << gen_tokens << ","
        << "\"verified\":" << (all_verified ? "true" : "false")
        << "},\n";
    ofs << "    {"
        << "\"workload\":\"4layer_e2e_decode\","
        << "\"split\":\"e2e\","
        << "\"shape\":\"4L_D1024_V32K_32tok\","
        << "\"impl\":\"ref_scalar_fp64\","
        << "\"threads\":1,"
        << "\"median_ms\":" << std::fixed << std::setprecision(3) << ref_tpot_ms << ","
        << "\"tok_per_s\":" << std::setprecision(2) << ref_decode_tps << ","
        << "\"speedup_vs_ref\":1.000,"
        << "\"max_abs_err\":0.000e+00,"
        << "\"verified\":true"
        << "},\n";
    ofs << "    {"
        << "\"workload\":\"4layer_e2e_decode\","
        << "\"split\":\"e2e\","
        << "\"shape\":\"4L_D1024_V32K_32tok\","
        << "\"impl\":\"v46_multilayer_e2e_4t\","
        << "\"threads\":" << threads << ","
        << "\"median_ms\":" << std::fixed << std::setprecision(3) << fast_tpot_ms << ","
        << "\"tok_per_s\":" << std::setprecision(2) << fast_decode_tps << ","
        << "\"speedup_vs_ref\":" << std::setprecision(3) << speedup_decode << ","
        << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << worst_decode_logit_err << ","
        << "\"exact_tokens\":" << exact_token_matches << ","
        << "\"total_tokens\":" << gen_tokens << ","
        << "\"verified\":" << (all_verified ? "true" : "false")
        << "}\n";
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false")
              << ", exact_tokens=" << exact_token_matches << "/" << gen_tokens << ")\n";
    return all_verified ? 0 : 1;
}
