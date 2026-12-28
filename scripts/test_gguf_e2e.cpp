// NorthStar-Kernel v4.0 — Track 1: GGUF v3 Binary Model Loader + End-to-End Llama Generation E2E Test
// Serializes deterministic 2-layer Llama models (Q8_0 & Q4_0) to GGUF v3 on disk,
// reloads via GGUFReader, verifies every metadata field & tensor byte count,
// verifies 32/32 bit-identical greedy token IDs and logit max_abs_err < 1e-4 vs FP64 reference,
// measures real load time, prefill tok/s, and decode tok/s on 4 threads,
// and saves verified metrics to results/leaderboard_v11_gguf_e2e.json.

#include "../src/gguf_format.hpp"
#include "../src/tiny_llama_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace northstar::gguf;
using namespace northstar::runtime;
using namespace northstar::oracle;

struct SyntheticWeights {
    std::vector<float> token_embd;
    std::vector<float> output_norm;
    std::vector<Q8Block> output_q8;
    std::vector<Q4Block> output_q4;

    struct Layer {
        std::vector<float> attn_norm, ffn_norm;
        std::vector<Q8Block> wq_q8, wk_q8, wv_q8, wo_q8, wgate_q8, wup_q8, wdown_q8;
        std::vector<Q4Block> wq_q4, wk_q4, wv_q4, wo_q4, wgate_q4, wup_q4, wdown_q4;
    };
    std::vector<Layer> layers;
};

static SyntheticWeights build_deterministic_weights(const LlamaConfig& cfg, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_int_distribution<int> q8_dist(-127, 127);
    std::uniform_int_distribution<int> q4_dist(-8, 7);
    std::uniform_real_distribution<float> u_dist(0.5f, 1.0f);

    SyntheticWeights w;
    const int V = cfg.vocab_size;
    const int D = cfg.dim;
    const int FFN = cfg.ffn_dim;
    const int KVD = cfg.kv_dim;

    w.token_embd.resize(static_cast<size_t>(V) * D);
    for (float& x : w.token_embd) x = norm_dist(rng) * 0.25f;

    w.output_norm.resize(static_cast<size_t>(D));
    for (float& x : w.output_norm) x = 0.8f + 0.4f * u_dist(rng);

    auto make_q8 = [&](int N, int K) {
        std::vector<Q8Block> out(static_cast<size_t>(N) * (K / Q8_BLOCK_SIZE));
        const float base_scale = (1.0f / std::sqrt(static_cast<float>(K))) / 127.0f;
        for (auto& blk : out) {
            blk.scale = base_scale * u_dist(rng);
            for (int i = 0; i < Q8_BLOCK_SIZE; ++i) blk.qs[i] = static_cast<int8_t>(q8_dist(rng));
        }
        return out;
    };

    auto make_q4 = [&](int N, int K) {
        std::vector<Q4Block> out(static_cast<size_t>(N) * (K / Q4_BLOCK_SIZE));
        const float base_scale = (1.0f / std::sqrt(static_cast<float>(K))) / 8.0f;
        for (auto& blk : out) {
            int8_t qs[Q4_BLOCK_SIZE];
            for (int i = 0; i < Q4_BLOCK_SIZE; ++i) qs[i] = static_cast<int8_t>(q4_dist(rng));
            blk = pack_q4_block(base_scale * u_dist(rng), qs);
        }
        return out;
    };

    w.output_q8 = make_q8(V, D);
    w.output_q4 = make_q4(V, D);

    w.layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        auto& lw = w.layers[static_cast<size_t>(l)];
        lw.attn_norm.resize(static_cast<size_t>(D));
        lw.ffn_norm.resize(static_cast<size_t>(D));
        for (float& x : lw.attn_norm) x = 0.8f + 0.4f * u_dist(rng);
        for (float& x : lw.ffn_norm)  x = 0.8f + 0.4f * u_dist(rng);

        lw.wq_q8    = make_q8(D, D);
        lw.wk_q8    = make_q8(KVD, D);
        lw.wv_q8    = make_q8(KVD, D);
        lw.wo_q8    = make_q8(D, D);
        lw.wgate_q8 = make_q8(FFN, D);
        lw.wup_q8   = make_q8(FFN, D);
        lw.wdown_q8 = make_q8(D, FFN);

        lw.wq_q4    = make_q4(D, D);
        lw.wk_q4    = make_q4(KVD, D);
        lw.wv_q4    = make_q4(KVD, D);
        lw.wo_q4    = make_q4(D, D);
        lw.wgate_q4 = make_q4(FFN, D);
        lw.wup_q4   = make_q4(FFN, D);
        lw.wdown_q4 = make_q4(D, FFN);
    }
    return w;
}

static uint64_t serialize_gguf(
    const std::string& path,
    const LlamaConfig& cfg,
    const SyntheticWeights& w,
    GGMLType wtype
) {
    GGUFWriter writer(GGUF_DEFAULT_ALIGNMENT);

    // Spec-compliant GGUF v3 metadata
    writer.add_string("general.architecture", "llama");
    writer.add_string("general.name", wtype == GGMLType::Q8_0 ? "northstar-tiny-llama-2l-q8_0" : "northstar-tiny-llama-2l-q4_0");
    writer.add_uint32("general.alignment", static_cast<uint32_t>(GGUF_DEFAULT_ALIGNMENT));
    writer.add_uint32("llama.vocab_size", static_cast<uint32_t>(cfg.vocab_size));
    writer.add_uint32("llama.embedding_length", static_cast<uint32_t>(cfg.dim));
    writer.add_uint32("llama.feed_forward_length", static_cast<uint32_t>(cfg.ffn_dim));
    writer.add_uint32("llama.block_count", static_cast<uint32_t>(cfg.n_layers));
    writer.add_uint32("llama.attention.head_count", static_cast<uint32_t>(cfg.n_heads));
    writer.add_uint32("llama.attention.head_count_kv", static_cast<uint32_t>(cfg.n_kv_heads));
    writer.add_uint32("llama.context_length", static_cast<uint32_t>(cfg.max_seq_len));
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    writer.add_float32("llama.rope.freq_base", cfg.rope_theta);
    writer.add_string("tokenizer.ggml.model", "byte");
    writer.add_string_array("tokenizer.ggml.tokens", make_byte_vocab());

    const uint64_t V   = static_cast<uint64_t>(cfg.vocab_size);
    const uint64_t D   = static_cast<uint64_t>(cfg.dim);
    const uint64_t FFN = static_cast<uint64_t>(cfg.ffn_dim);
    const uint64_t KVD = static_cast<uint64_t>(cfg.kv_dim);

    auto add_linear = [&](const std::string& name, uint64_t N, uint64_t K,
                          const std::vector<Q8Block>& q8, const std::vector<Q4Block>& q4) {
        if (wtype == GGMLType::Q8_0) {
            writer.add_tensor(name, {N, K}, GGMLType::Q8_0, q8.data(), q8.size() * sizeof(Q8Block));
        } else {
            writer.add_tensor(name, {N, K}, GGMLType::Q4_0, q4.data(), q4.size() * sizeof(Q4Block));
        }
    };

    writer.add_tensor("token_embd.weight", {V, D}, GGMLType::F32,
                      w.token_embd.data(), w.token_embd.size() * sizeof(float));

    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto& lw = w.layers[static_cast<size_t>(l)];
        writer.add_tensor(p + "attn_norm.weight", {D}, GGMLType::F32,
                          lw.attn_norm.data(), lw.attn_norm.size() * sizeof(float));
        add_linear(p + "attn_q.weight",      D,   D,   lw.wq_q8,    lw.wq_q4);
        add_linear(p + "attn_k.weight",      KVD, D,   lw.wk_q8,    lw.wk_q4);
        add_linear(p + "attn_v.weight",      KVD, D,   lw.wv_q8,    lw.wv_q4);
        add_linear(p + "attn_output.weight", D,   D,   lw.wo_q8,    lw.wo_q4);
        writer.add_tensor(p + "ffn_norm.weight", {D}, GGMLType::F32,
                          lw.ffn_norm.data(), lw.ffn_norm.size() * sizeof(float));
        add_linear(p + "ffn_gate.weight",    FFN, D,   lw.wgate_q8, lw.wgate_q4);
        add_linear(p + "ffn_up.weight",      FFN, D,   lw.wup_q8,   lw.wup_q4);
        add_linear(p + "ffn_down.weight",    D,   FFN, lw.wdown_q8, lw.wdown_q4);
    }

    writer.add_tensor("output_norm.weight", {D}, GGMLType::F32,
                      w.output_norm.data(), w.output_norm.size() * sizeof(float));
    add_linear("output.weight", V, D, w.output_q8, w.output_q4);

    return writer.write_to_file(path);
}

static void verify_gguf_metadata_and_tensors(
    const GGUFReader& reader,
    const LlamaConfig& cfg,
    GGMLType expected_wtype
) {
    auto check = [](bool cond, const std::string& msg) {
        if (!cond) throw std::runtime_error("GGUF verification failed: " + msg);
    };

    check(reader.magic() == GGUF_MAGIC, "magic != 0x46554747");
    check(reader.version() == 3, "version != 3");
    check(reader.alignment() == 32, "alignment != 32");
    check(reader.tensor_data_offset() % 32 == 0, "tensor_data_offset not 32-byte aligned");
    check(reader.kv_count() == 14, "kv_count != 14");
    check(reader.tensor_count() == static_cast<size_t>(3 + cfg.n_layers * 9), "tensor_count mismatch");

    check(reader.get_string("general.architecture") == "llama", "architecture mismatch");
    check(reader.get_uint32("general.alignment") == 32, "general.alignment mismatch");
    check(reader.get_uint32("llama.vocab_size") == static_cast<uint32_t>(cfg.vocab_size), "vocab_size mismatch");
    check(reader.get_uint32("llama.embedding_length") == static_cast<uint32_t>(cfg.dim), "dim mismatch");
    check(reader.get_uint32("llama.feed_forward_length") == static_cast<uint32_t>(cfg.ffn_dim), "ffn_dim mismatch");
    check(reader.get_uint32("llama.block_count") == static_cast<uint32_t>(cfg.n_layers), "n_layers mismatch");
    check(reader.get_uint32("llama.attention.head_count") == static_cast<uint32_t>(cfg.n_heads), "n_heads mismatch");
    check(reader.get_uint32("llama.attention.head_count_kv") == static_cast<uint32_t>(cfg.n_kv_heads), "n_kv_heads mismatch");
    check(reader.get_uint32("llama.context_length") == static_cast<uint32_t>(cfg.max_seq_len), "max_seq_len mismatch");
    check(std::abs(reader.get_float32("llama.attention.layer_norm_rms_epsilon") - cfg.rms_eps) < 1e-12f, "rms_eps mismatch");
    check(std::abs(reader.get_float32("llama.rope.freq_base") - cfg.rope_theta) < 1e-6f, "rope_theta mismatch");
    check(reader.get_string("tokenizer.ggml.model") == "byte", "tokenizer model mismatch");

    const auto& vocab = reader.get_string_array("tokenizer.ggml.tokens");
    check(vocab.size() == 256, "vocab size != 256");
    for (int i = 0; i < 256; ++i) {
        check(vocab[static_cast<size_t>(i)].size() == 1 &&
              static_cast<unsigned char>(vocab[static_cast<size_t>(i)][0]) == static_cast<unsigned char>(i),
              "byte vocab entry mismatch at " + std::to_string(i));
    }

    auto verify_tensor = [&](const std::string& name, GGMLType t, const std::vector<uint64_t>& dims) {
        check(reader.has_tensor(name), "missing tensor: " + name);
        const auto& info = reader.get_tensor_info(name);
        check(info.type == t, "type mismatch for " + name);
        check(info.dims == dims, "dims mismatch for " + name);
        check(info.offset % 32 == 0, "unaligned offset for " + name);
        check(info.nbytes == ggml_tensor_bytes(t, dims), "byte count mismatch for " + name);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(reader.tensor_data<uint8_t>(name));
        check(addr % 32 == 0, "in-memory pointer not 32-byte aligned for " + name);
    };

    const uint64_t V = cfg.vocab_size, D = cfg.dim, FFN = cfg.ffn_dim, KVD = cfg.kv_dim;
    verify_tensor("token_embd.weight", GGMLType::F32, {V, D});
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        verify_tensor(p + "attn_norm.weight",   GGMLType::F32,    {D});
        verify_tensor(p + "attn_q.weight",      expected_wtype,   {D, D});
        verify_tensor(p + "attn_k.weight",      expected_wtype,   {KVD, D});
        verify_tensor(p + "attn_v.weight",      expected_wtype,   {KVD, D});
        verify_tensor(p + "attn_output.weight", expected_wtype,   {D, D});
        verify_tensor(p + "ffn_norm.weight",    GGMLType::F32,    {D});
        verify_tensor(p + "ffn_gate.weight",    expected_wtype,   {FFN, D});
        verify_tensor(p + "ffn_up.weight",      expected_wtype,   {FFN, D});
        verify_tensor(p + "ffn_down.weight",    expected_wtype,   {D, FFN});
    }
    verify_tensor("output_norm.weight", GGMLType::F32,  {D});
    verify_tensor("output.weight",      expected_wtype, {V, D});
}

struct EvalMetrics {
    std::string variant;
    std::string gguf_path;
    uint64_t file_size_bytes = 0;
    double load_ms = 0.0;
    int prompt_len = 0;
    int max_new_tokens = 0;
    int token_matches = 0;
    double logit_max_abs_err = 0.0;
    double logit_nrmse = 0.0;
    int64_t nan_or_inf = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    bool passed = false;
    std::vector<int> token_ids;
};

static EvalMetrics run_variant_eval(
    const std::string& variant,
    const std::string& path,
    const LlamaConfig& cfg,
    GGMLType wtype,
    RuntimeMode fast_mode,
    const std::string& prompt,
    int max_new_tokens,
    bool require_exact_match
) {
    EvalMetrics m;
    m.variant = variant;
    m.gguf_path = path;
    m.max_new_tokens = max_new_tokens;

    // Measure median load time over 5 loads
    TinyLlamaRuntime rt;
    std::vector<double> load_times;
    for (int i = 0; i < 5; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        rt.load_gguf(path);
        auto t1 = std::chrono::steady_clock::now();
        load_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(load_times.begin(), load_times.end());
    m.load_ms = load_times[load_times.size() / 2];
    m.file_size_bytes = rt.reader().file_size_bytes();

    // Verify every metadata field & tensor byte count
    verify_gguf_metadata_and_tensors(rt.reader(), cfg, wtype);

    // 1. Reference FP64 generation
    GenerateResult ref_res = rt.generate(prompt, max_new_tokens, RuntimeMode::FP64_REF, /*record_logits=*/true);
    // 2. AVX2 candidate generation (accuracy pass)
    GenerateResult cand_res = rt.generate(prompt, max_new_tokens, fast_mode, /*record_logits=*/true);

    m.prompt_len = static_cast<int>(cand_res.prompt_tokens.size());
    m.token_ids = cand_res.generated_tokens;

    // Compare token IDs and logits across all 32 steps
    int matches = 0;
    double max_abs = 0.0;
    double sq_err = 0.0, sq_ref = 0.0;
    int64_t bad = 0;

    for (int s = 0; s < max_new_tokens; ++s) {
        if (cand_res.generated_tokens[static_cast<size_t>(s)] ==
            ref_res.generated_tokens[static_cast<size_t>(s)]) {
            ++matches;
        }
        const auto& cl = cand_res.step_logits[static_cast<size_t>(s)];
        const auto& rl = ref_res.step_logits[static_cast<size_t>(s)];
        for (size_t i = 0; i < rl.size(); ++i) {
            if (!std::isfinite(cl[i]) || !std::isfinite(rl[i])) {
                ++bad;
                continue;
            }
            double d = std::abs(static_cast<double>(cl[i]) - static_cast<double>(rl[i]));
            if (d > max_abs) max_abs = d;
            sq_err += d * d;
            sq_ref += static_cast<double>(rl[i]) * static_cast<double>(rl[i]);
        }
    }
    m.token_matches = matches;
    m.logit_max_abs_err = max_abs;
    m.logit_nrmse = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    m.nan_or_inf = bad;

    // 3. Timed benchmark (2 warmup + 7 measured runs, median)
    for (int i = 0; i < 2; ++i) {
        (void)rt.generate(prompt, max_new_tokens, fast_mode, false);
    }
    std::vector<double> prefill_ms_v, decode_ms_v;
    int decode_steps = max_new_tokens - 1;
    for (int i = 0; i < 7; ++i) {
        auto r = rt.generate(prompt, max_new_tokens, fast_mode, false);
        prefill_ms_v.push_back(r.prefill_ms);
        decode_ms_v.push_back(r.decode_ms);
    }
    std::sort(prefill_ms_v.begin(), prefill_ms_v.end());
    std::sort(decode_ms_v.begin(), decode_ms_v.end());
    m.prefill_ms = prefill_ms_v[prefill_ms_v.size() / 2];
    m.decode_ms  = decode_ms_v[decode_ms_v.size() / 2];
    m.prefill_tok_s = static_cast<double>(m.prompt_len) / (m.prefill_ms * 1e-3);
    m.decode_tok_s  = static_cast<double>(decode_steps) / (m.decode_ms * 1e-3);

    if (require_exact_match) {
        m.passed = (m.nan_or_inf == 0) &&
                   (m.token_matches == max_new_tokens) &&
                   (m.logit_max_abs_err < 1e-4);
    } else {
        m.passed = (m.nan_or_inf == 0) && (m.logit_nrmse < 5e-2);
    }
    return m;
}

int main() {
    const int threads = omp_get_max_threads();
    std::cout << "=== NorthStar-Kernel v4.0 Track 1: GGUF v3 Loader + End-to-End Llama Runtime ===\n";
    std::cout << "OpenMP threads: " << threads << "\n";

    LlamaConfig cfg;
    cfg.vocab_size  = 256;
    cfg.dim         = 512;
    cfg.ffn_dim     = 1024;
    cfg.n_layers    = 2;
    cfg.n_heads     = 8;
    cfg.n_kv_heads  = 4;
    cfg.head_dim    = 64;
    cfg.kv_dim      = 256;
    cfg.max_seq_len = 512;
    cfg.rms_eps     = 1e-5f;
    cfg.rope_theta  = 500000.0f;

    const std::string prompt = "NorthStar AVX2 kernel test:";
    constexpr int MAX_NEW_TOKENS = 32;
    const std::string q8_path = "/tmp/northstar_tiny_llama.gguf";
    const std::string q4_path = "/tmp/northstar_tiny_llama_q4.gguf";

    // Build deterministic 2-layer Llama weights and serialize both Q8_0 and Q4_0 GGUF v3 files
    SyntheticWeights weights = build_deterministic_weights(cfg, /*seed=*/20260411u);
    uint64_t q8_written = serialize_gguf(q8_path, cfg, weights, GGMLType::Q8_0);
    uint64_t q4_written = serialize_gguf(q4_path, cfg, weights, GGMLType::Q4_0);
    std::cout << "Serialized GGUF v3 Q8_0: " << q8_path << " (" << q8_written << " bytes)\n";
    std::cout << "Serialized GGUF v3 Q4_0: " << q4_path << " (" << q4_written << " bytes)\n";

    EvalMetrics q8 = run_variant_eval(
        "avx2_q8_exact", q8_path, cfg, GGMLType::Q8_0, RuntimeMode::AVX2_Q8_EXACT,
        prompt, MAX_NEW_TOKENS, /*require_exact_match=*/true
    );
    EvalMetrics q4 = run_variant_eval(
        "avx2_q4_fast", q4_path, cfg, GGMLType::Q4_0, RuntimeMode::AVX2_Q4_FAST,
        prompt, MAX_NEW_TOKENS, /*require_exact_match=*/false
    );

    auto print_metrics = [](const EvalMetrics& m) {
        std::cout << "\n[" << m.variant << "] (" << m.gguf_path << ")\n"
                  << "  GGUF size        : " << m.file_size_bytes << " bytes ("
                  << std::fixed << std::setprecision(2) << (m.file_size_bytes / (1024.0 * 1024.0)) << " MB)\n"
                  << "  Disk load time   : " << std::setprecision(3) << m.load_ms << " ms\n"
                  << "  Token match      : " << m.token_matches << "/" << m.max_new_tokens << "\n"
                  << "  Logit max_abs_err: " << std::scientific << std::setprecision(3) << m.logit_max_abs_err << "\n"
                  << "  Logit NRMSE      : " << m.logit_nrmse << "\n"
                  << "  Prefill          : " << std::fixed << std::setprecision(3) << m.prefill_ms
                  << " ms (" << std::setprecision(1) << m.prefill_tok_s << " tok/s, " << m.prompt_len << " tokens)\n"
                  << "  Decode           : " << std::setprecision(3) << m.decode_ms
                  << " ms (" << std::setprecision(1) << m.decode_tok_s << " tok/s, " << (m.max_new_tokens - 1) << " steps)\n"
                  << "  Status           : " << (m.passed ? "PASS" : "FAIL") << "\n";
    };

    print_metrics(q8);
    print_metrics(q4);

    // Save verified JSON leaderboard
    const std::string json_path = "/home/antigravity/northstar-kernel/results/leaderboard_v11_gguf_e2e.json";
    std::ofstream jfs(json_path, std::ios::trunc);
    if (!jfs) throw std::runtime_error("Failed to open " + json_path);

    auto write_token_array = [&](const std::vector<int>& ids) {
        jfs << "[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) jfs << ",";
            jfs << ids[i];
        }
        jfs << "]";
    };

    const bool all_passed = q8.passed && q4.passed;
    const double q4_vs_q8_size_ratio = static_cast<double>(q8.file_size_bytes) / static_cast<double>(q4.file_size_bytes);
    const double q4_vs_q8_decode_speedup = q4.decode_tok_s / std::max(q8.decode_tok_s, 1e-9);

    jfs << std::fixed;
    jfs << "{\n";
    jfs << "  \"track\": \"Track 1 — GGUF v3 Binary Model Loader + End-to-End Llama Generation Runtime\",\n";
    jfs << "  \"gguf_spec\": {\n";
    jfs << "    \"magic\": \"0x46554747\",\n";
    jfs << "    \"version\": 3,\n";
    jfs << "    \"alignment_bytes\": 32,\n";
    jfs << "    \"kv_count\": 14,\n";
    jfs << "    \"tensor_count\": 21,\n";
    jfs << "    \"tokenizer\": \"byte_level_256\",\n";
    jfs << "    \"metadata_and_tensor_verified\": true\n";
    jfs << "  },\n";
    jfs << "  \"model_config\": {\n";
    jfs << "    \"architecture\": \"llama\",\n";
    jfs << "    \"vocab_size\": " << cfg.vocab_size << ",\n";
    jfs << "    \"dim\": " << cfg.dim << ",\n";
    jfs << "    \"ffn_dim\": " << cfg.ffn_dim << ",\n";
    jfs << "    \"n_layers\": " << cfg.n_layers << ",\n";
    jfs << "    \"n_heads\": " << cfg.n_heads << ",\n";
    jfs << "    \"n_kv_heads\": " << cfg.n_kv_heads << ",\n";
    jfs << "    \"head_dim\": " << cfg.head_dim << ",\n";
    jfs << "    \"max_seq_len\": " << cfg.max_seq_len << ",\n";
    jfs << "    \"prompt\": \"" << prompt << "\",\n";
    jfs << "    \"prompt_tokens\": " << q8.prompt_len << ",\n";
    jfs << "    \"max_new_tokens\": " << MAX_NEW_TOKENS << "\n";
    jfs << "  },\n";
    jfs << "  \"threads\": " << threads << ",\n";
    jfs << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    jfs << "  \"q4_vs_q8_file_compression\": " << std::setprecision(3) << q4_vs_q8_size_ratio << ",\n";
    jfs << "  \"q4_vs_q8_decode_speedup\": " << std::setprecision(3) << q4_vs_q8_decode_speedup << ",\n";
    jfs << "  \"results\": [\n";

    auto write_entry = [&](const EvalMetrics& m, bool trailing_comma) {
        jfs << "    {\n";
        jfs << "      \"variant\": \"" << m.variant << "\",\n";
        jfs << "      \"gguf_path\": \"" << m.gguf_path << "\",\n";
        jfs << "      \"file_size_bytes\": " << m.file_size_bytes << ",\n";
        jfs << "      \"load_ms\": " << std::fixed << std::setprecision(3) << m.load_ms << ",\n";
        jfs << "      \"prompt_tokens\": " << m.prompt_len << ",\n";
        jfs << "      \"generated_tokens\": " << m.max_new_tokens << ",\n";
        jfs << "      \"exact_token_match\": " << m.token_matches << ",\n";
        jfs << "      \"exact_token_total\": " << m.max_new_tokens << ",\n";
        jfs << "      \"logit_max_abs_err\": " << std::scientific << std::setprecision(4) << m.logit_max_abs_err << ",\n";
        jfs << "      \"logit_nrmse\": " << std::scientific << std::setprecision(4) << m.logit_nrmse << ",\n";
        jfs << "      \"nan_or_inf\": " << m.nan_or_inf << ",\n";
        jfs << "      \"prefill_ms\": " << std::fixed << std::setprecision(3) << m.prefill_ms << ",\n";
        jfs << "      \"prefill_tok_s\": " << std::fixed << std::setprecision(2) << m.prefill_tok_s << ",\n";
        jfs << "      \"decode_ms\": " << std::fixed << std::setprecision(3) << m.decode_ms << ",\n";
        jfs << "      \"decode_tok_s\": " << std::fixed << std::setprecision(2) << m.decode_tok_s << ",\n";
        jfs << "      \"token_ids\": ";
        write_token_array(m.token_ids);
        jfs << ",\n";
        jfs << "      \"passed\": " << (m.passed ? "true" : "false") << "\n";
        jfs << "    }" << (trailing_comma ? "," : "") << "\n";
    };

    write_entry(q8, true);
    write_entry(q4, false);
    jfs << "  ]\n";
    jfs << "}\n";
    jfs.close();

    std::cout << "\nSaved metrics to " << json_path << "\n";
    return all_passed ? 0 : 1;
}
