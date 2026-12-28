#pragma once
// NorthStar-Kernel v13.0.0 — End-to-End RAG-Augmented GGUF v3 Inference Pipeline
// Unifies:
//   - Stage 1: v27 1-Bit Binary POPCNT + Exact FP32 Rescore Vector Retrieval (32x RAM compression)
//   - Stage 2: v11 GGUF v3 Binary Model Loader + Byte-Level Prompt Prefill (v3 Q8_0 / v5 Q4_0 + v6 RoPE/FlashGQA)
//   - Stage 3: v22 AVX2+FMA+OpenMP Fused Top-K / Top-P (Nucleus) / Temperature / Repetition-Penalty Sampler
//
// Zero external dependencies. C++20 + AVX2 + FMA + POPCNT + OpenMP.

#include "gguf_format.hpp"
#include "tiny_llama_runtime.hpp"
#include "../kernels/v22_avx2_sampler.hpp"
#include "../kernels/v27_avx2_vecsearch.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace northstar::rag_chat {

struct RagDocument {
    int id = 0;
    std::string title;
    std::string content;
    std::string source;
};

struct RetrievedPassage {
    int doc_id = -1;
    float cosine_score = 0.0f;
    std::string title;
    std::string content;
    std::string source;
};

struct SamplerConfig {
    int top_k = 40;
    float top_p = 0.9f;
    float temperature = 0.7f;
    float rep_penalty = 1.1f;
    int rep_window = 64;
    uint64_t seed = 0x5EED202600000001ULL;
};

struct RagChatResult {
    std::string model_variant;
    std::string query_text;
    std::vector<RetrievedPassage> retrieved;
    std::string formatted_prompt;
    std::vector<int> prompt_tokens;
    std::vector<int> generated_tokens;
    std::string generated_text;
    int nan_or_inf_count = 0;

    // Exact end-to-end latency breakdown (milliseconds)
    double retrieval_ms = 0.0;
    double gguf_load_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_32tok_ms = 0.0;
    double sampling_ms = 0.0;
    double total_e2e_ms = 0.0;
    double warm_e2e_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
};

// ============================================================================
// Stage 1: Binary-Quantized RAG Vector Index (v27 1-Bit POPCNT + FP32 Rescore)
// ============================================================================
class BinaryRagIndex {
public:
    void build(
        std::vector<RagDocument> docs,
        std::vector<float> embeddings_fp32,
        int dim
    ) {
        if (dim <= 0) {
            throw std::runtime_error("BinaryRagIndex::build: dim must be > 0");
        }
        const size_t n_docs = docs.size();
        if (embeddings_fp32.size() != n_docs * static_cast<size_t>(dim)) {
            throw std::runtime_error("BinaryRagIndex::build: embeddings size mismatch");
        }
        n_docs_ = static_cast<int>(n_docs);
        dim_ = dim;
        docs_ = std::move(docs);
        corpus_fp32_ = std::move(embeddings_fp32);
        corpus_bin_ = northstar::kernels::v27::quantize_corpus_binary(
            n_docs_, dim_, corpus_fp32_.data()
        );
    }

    std::vector<RetrievedPassage> retrieve(
        const float* query_vec,
        int top_k = 3,
        int rescore_k = 32
    ) const {
        if (n_docs_ <= 0 || dim_ <= 0 || query_vec == nullptr) {
            return {};
        }
        std::vector<std::pair<int, float>> hits;
        northstar::kernels::v27::vecsearch_binary_rescore_avx2_omp(
            corpus_bin_, corpus_fp32_.data(), query_vec, top_k, rescore_k, hits
        );

        std::vector<RetrievedPassage> out;
        out.reserve(hits.size());
        for (const auto& [doc_id, score] : hits) {
            RetrievedPassage p;
            p.doc_id = doc_id;
            p.cosine_score = score;
            if (doc_id >= 0 && static_cast<size_t>(doc_id) < docs_.size()) {
                p.title = docs_[static_cast<size_t>(doc_id)].title;
                p.content = docs_[static_cast<size_t>(doc_id)].content;
                p.source = docs_[static_cast<size_t>(doc_id)].source;
            }
            out.push_back(std::move(p));
        }
        return out;
    }

    int n_docs() const noexcept { return n_docs_; }
    int dim() const noexcept { return dim_; }
    const float* corpus_fp32() const noexcept { return corpus_fp32_.data(); }
    const northstar::kernels::v27::BinaryCorpus& corpus_binary() const noexcept { return corpus_bin_; }
    const std::vector<RagDocument>& docs() const noexcept { return docs_; }

    size_t fp32_bytes() const noexcept { return corpus_fp32_.size() * sizeof(float); }
    size_t binary_bytes() const noexcept { return corpus_bin_.bytes_total(); }
    double compression_ratio() const noexcept {
        return (binary_bytes() > 0)
            ? (static_cast<double>(fp32_bytes()) / static_cast<double>(binary_bytes()))
            : 0.0;
    }

private:
    int n_docs_ = 0;
    int dim_ = 0;
    std::vector<RagDocument> docs_;
    std::vector<float> corpus_fp32_;
    northstar::kernels::v27::BinaryCorpus corpus_bin_;
};

// ============================================================================
// Stage 2 + Stage 3: Unified RAG-Augmented GGUF v3 Generation Engine
// ============================================================================
class RagChatEngine {
public:
    double load_model(const std::string& gguf_path) {
        auto t0 = std::chrono::steady_clock::now();
        runtime_.load_gguf(gguf_path);
        auto t1 = std::chrono::steady_clock::now();
        last_load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
        gguf_path_ = gguf_path;
        return last_load_ms_;
    }

    const northstar::runtime::TinyLlamaRuntime& runtime() const noexcept { return runtime_; }
    const northstar::runtime::LlamaConfig& config() const noexcept { return runtime_.config(); }
    double last_load_ms() const noexcept { return last_load_ms_; }
    const std::string& gguf_path() const noexcept { return gguf_path_; }

    static std::string format_rag_prompt(
        const std::string& question,
        const std::vector<RetrievedPassage>& passages,
        size_t max_prompt_bytes = 960
    ) {
        std::ostringstream oss;
        oss << "[Context]\n";
        for (size_t i = 0; i < passages.size(); ++i) {
            oss << "(" << (i + 1) << ") " << passages[i].title << ": " << passages[i].content << "\n";
        }
        oss << "[Question] " << question << "\n[Answer] ";
        std::string prompt = oss.str();
        if (prompt.size() > max_prompt_bytes) {
            prompt.resize(max_prompt_bytes);
        }
        return prompt;
    }

    RagChatResult generate_rag_response(
        const BinaryRagIndex& index,
        const std::string& question,
        const float* query_vec,
        int top_k = 3,
        int rescore_k = 32,
        int max_new_tokens = 32,
        const SamplerConfig& sampler_cfg = SamplerConfig{}
    ) const {
        if (max_new_tokens <= 0) {
            throw std::runtime_error("generate_rag_response: max_new_tokens must be > 0");
        }

        const auto& cfg = runtime_.config();
        RagChatResult res;
        res.query_text = question;
        res.gguf_load_ms = last_load_ms_;
        res.model_variant = (cfg.weight_type == northstar::gguf::GGMLType::Q4_0)
            ? "avx2_q4_fast"
            : "avx2_q8_exact";

        // ---- Stage 1: 1-Bit Binary POPCNT + FP32 Rescore Retrieval ----
        auto tr0 = std::chrono::steady_clock::now();
        res.retrieved = index.retrieve(query_vec, top_k, rescore_k);
        auto tr1 = std::chrono::steady_clock::now();
        res.retrieval_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();

        // Format prompt + byte-level tokenize
        const size_t max_prompt_bytes = static_cast<size_t>(
            std::max(1, cfg.max_seq_len - max_new_tokens)
        );
        res.formatted_prompt = format_rag_prompt(question, res.retrieved, max_prompt_bytes);
        res.prompt_tokens = northstar::gguf::encode_bytes(res.formatted_prompt);
        if (res.prompt_tokens.empty()) {
            throw std::runtime_error("generate_rag_response: encoded prompt is empty");
        }

        // Prepare KV cache & logit buffer
        northstar::runtime::KVCacheFP32 kv;
        kv.init(cfg);
        std::vector<float> logits(static_cast<size_t>(cfg.vocab_size), 0.0f);

        auto forward_step = [&](const std::vector<int>& toks, int pos) {
            if (cfg.weight_type == northstar::gguf::GGMLType::Q4_0) {
                runtime_.forward_avx2_q4_fast(toks, pos, kv, logits);
            } else {
                runtime_.forward_avx2_q8_exact(toks, pos, kv, logits);
            }
        };

        auto count_non_finite = [](const std::vector<float>& v) -> int {
            int bad = 0;
            for (float x : v) {
                if (!std::isfinite(x)) ++bad;
            }
            return bad;
        };

        // ---- Stage 2: GGUF v3 Prompt Prefill ----
        auto tp0 = std::chrono::steady_clock::now();
        forward_step(res.prompt_tokens, 0);
        auto tp1 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        res.prefill_tok_s = (res.prefill_ms > 0.0)
            ? (static_cast<double>(res.prompt_tokens.size()) / (res.prefill_ms * 1e-3))
            : 0.0;
        res.nan_or_inf_count += count_non_finite(logits);

        // ---- Stage 3: AVX2 Top-K / Top-P Nucleus Decoding (32 tokens) ----
        uint64_t rng_state = sampler_cfg.seed;
        std::vector<int> history;
        history.reserve(res.prompt_tokens.size() + static_cast<size_t>(max_new_tokens));
        history.insert(history.end(), res.prompt_tokens.begin(), res.prompt_tokens.end());

        auto sample_next = [&]() -> int {
            const int n_hist = static_cast<int>(history.size());
            const int n_recent = std::min(n_hist, sampler_cfg.rep_window);
            const int* recent_ptr = (n_recent > 0)
                ? (history.data() + (n_hist - n_recent))
                : nullptr;

            auto ts0 = std::chrono::steady_clock::now();
            int tok = northstar::kernels::v22::avx2_topk_topp_sampler_omp(
                cfg.vocab_size,
                logits.data(),
                recent_ptr,
                n_recent,
                sampler_cfg.rep_penalty,
                sampler_cfg.temperature,
                sampler_cfg.top_k,
                sampler_cfg.top_p,
                rng_state
            );
            auto ts1 = std::chrono::steady_clock::now();
            res.sampling_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            return tok;
        };

        res.generated_tokens.reserve(static_cast<size_t>(max_new_tokens));
        std::vector<int> single_tok(1);
        int cur_pos = static_cast<int>(res.prompt_tokens.size());

        auto td0 = std::chrono::steady_clock::now();

        // Sample first token from prefill logits
        int next_tok = sample_next();
        res.generated_tokens.push_back(next_tok);
        history.push_back(next_tok);

        // Autoregressively decode remaining (max_new_tokens - 1) tokens
        const int decode_steps = max_new_tokens - 1;
        for (int step = 0; step < decode_steps; ++step) {
            single_tok[0] = next_tok;
            forward_step(single_tok, cur_pos);
            ++cur_pos;
            res.nan_or_inf_count += count_non_finite(logits);

            next_tok = sample_next();
            res.generated_tokens.push_back(next_tok);
            history.push_back(next_tok);
        }

        auto td1 = std::chrono::steady_clock::now();
        res.decode_32tok_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        res.decode_tok_s = (res.decode_32tok_ms > 0.0)
            ? (static_cast<double>(max_new_tokens) / (res.decode_32tok_ms * 1e-3))
            : 0.0;

        res.warm_e2e_ms = res.retrieval_ms + res.prefill_ms + res.decode_32tok_ms;
        res.total_e2e_ms = res.gguf_load_ms + res.warm_e2e_ms;
        res.generated_text = northstar::gguf::decode_bytes(res.generated_tokens, runtime_.vocab());
        return res;
    }

private:
    northstar::runtime::TinyLlamaRuntime runtime_;
    double last_load_ms_ = 0.0;
    std::string gguf_path_;
};

} // namespace northstar::rag_chat
