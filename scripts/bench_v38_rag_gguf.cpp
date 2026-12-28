// NorthStar-Kernel v13.0.0 — Option 3: Real End-to-End RAG + GGUF v3 Generation Pipeline Benchmark
// Combines:
//   - Stage 1: v27 1-Bit Binary POPCNT + FP32 Rescore Retrieval (10,000 x 768 corpus: 30.72 MB -> 0.96 MB)
//   - Stage 2: v11 GGUF v3 Model Load (/tmp/northstar_rag_model_q4.gguf & q8.gguf) + Byte-Level Prompt Prefill
//   - Stage 3: v22 AVX2 Top-K / Top-P Nucleus Decoding (32 tokens, K=40, p=0.9, T=0.7, rep_penalty=1.1)
//
// Verifies:
//   - 100% Recall@3 vs exact FP64 cosine oracle (northstar::oracle::ref_topk_cosine_fp64)
//   - < 0.1 ms retrieval latency on 10,000 x 768 corpus
//   - 32/32 deterministic token reproducibility across repeated runs with identical seed
//   - 0 NaN/Inf logits across all prefill and decode steps
//   - Saves verified metrics to results/leaderboard_v38_rag_gguf_e2e.json

#include "../oracle/oracle_vecsearch.hpp"
#include "../src/northstar_rag_chat.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace northstar::gguf;
using namespace northstar::runtime;
using namespace northstar::oracle;
using namespace northstar::rag_chat;

namespace {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float next_uniform() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
    inline float next_normal() {
        float s = next_uniform() + next_uniform() + next_uniform()
                + next_uniform() + next_uniform() + next_uniform() - 3.0f;
        return s * 1.41421356237f;
    }
};

void normalize_l2(float* v, int D) {
    double norm2 = 0.0;
    for (int d = 0; d < D; ++d) {
        double x = static_cast<double>(v[d]);
        norm2 += x * x;
    }
    const double inv = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
    for (int d = 0; d < D; ++d) {
        v[d] = static_cast<float>(static_cast<double>(v[d]) * inv);
    }
}

double median_of(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n";  break;
            case '\r': oss << "\\r";  break;
            case '\t': oss << "\\t";  break;
            default:
                if (c < 0x20 || c >= 0x7f) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    oss << buf;
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

// ============================================================================
// Deterministic GGUF v3 Model Builder (Q4_0 & Q8_0)
// ============================================================================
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

SyntheticWeights build_deterministic_weights(const LlamaConfig& cfg, uint32_t seed) {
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

uint64_t serialize_gguf(
    const std::string& path,
    const LlamaConfig& cfg,
    const SyntheticWeights& w,
    GGMLType wtype
) {
    GGUFWriter writer(GGUF_DEFAULT_ALIGNMENT);
    writer.add_string("general.architecture", "llama");
    writer.add_string("general.name", wtype == GGMLType::Q8_0
        ? "northstar-rag-llama-2l-q8_0"
        : "northstar-rag-llama-2l-q4_0");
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

// ============================================================================
// Grounded NorthStar-Kernel Knowledge Corpus (10,000 x 768)
// ============================================================================
struct GroundedPassageSpec {
    int doc_id;
    int cluster_id;
    const char* title;
    const char* content;
    const char* source;
};

struct QuerySpec {
    int cluster_id;
    const char* question;
};

struct VariantMetrics {
    std::string variant;
    std::string gguf_path;
    uint64_t gguf_file_bytes = 0;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int deterministic_token_match = 0;
    int nan_or_inf = 0;
    double retrieval_ms = 0.0;
    double gguf_load_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_32tok_ms = 0.0;
    double sampling_ms = 0.0;
    double warm_e2e_ms = 0.0;
    double total_e2e_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double recall_at_3_pct = 0.0;
    std::vector<int> retrieved_ids;
    std::vector<double> retrieved_scores;
    std::vector<int> token_ids;
    bool passed = false;
};

} // namespace

int main() {
    constexpr int N_DOCS = 10000;
    constexpr int EMB_DIM = 768;
    constexpr int N_CLUSTERS = 64;
    constexpr int TOP_K = 3;
    constexpr int RESCORE_K = 32;
    constexpr int MAX_NEW_TOKENS = 32;

    const int omp_threads = omp_get_max_threads();
    std::printf("=== NorthStar-Kernel v13.0.0: End-to-End RAG + GGUF v3 Pipeline ===\n");
    std::printf("Corpus=%d x %d, TopK=%d, RescoreK=%d, Decode=%d tok, OMP_NUM_THREADS=%d\n",
                N_DOCS, EMB_DIM, TOP_K, RESCORE_K, MAX_NEW_TOKENS, omp_threads);

    // 1. Real grounded NorthStar-Kernel technical knowledge passages (5 topics x 3 passages)
    const std::vector<GroundedPassageSpec> grounded_passages = {
        // Cluster 0: v27 1-Bit Binary POPCNT + FP32 Rescore Retrieval
        {101, 0, "v27 Binary POPCNT Search",
         "Packs 768-dim FP32 vectors into 12 uint64 words for 32x RAM compression and hardware POPCNT Hamming scan.",
         "kernels/v27_avx2_vecsearch.hpp"},
        {102, 0, "v27 Exact FP32 Rescore",
         "Rescores top binary Hamming candidates with 4-way unrolled AVX2+FMA dot products to reach 100% Recall@K.",
         "kernels/v27_avx2_vecsearch.hpp"},
        {103, 0, "v27 Int8 Symmetric Search",
         "Uses AVX2 maddubs_epi16 and madd_epi16 with precomputed bias64 for 4x compressed dense cosine retrieval.",
         "kernels/v27_avx2_vecsearch.hpp"},

        // Cluster 1: GGUF v3 Binary Loader & TinyLlama Runtime
        {201, 1, "GGUF v3 Zero-Copy Alignment",
         "GGUFReader enforces 32-byte aligned tensor offsets and posix_memalign buffers for direct AVX2 loads.",
         "src/gguf_format.hpp"},
        {202, 1, "TinyLlama Q4_0 Fast Path",
         "Executes 2-layer Llama inference with v5 INT8xQ4_0 dot products, v6 RoPE, and single-pass GQA FlashAttention.",
         "src/tiny_llama_runtime.hpp"},
        {203, 1, "TinyLlama Q8_0 Exact Path",
         "Uses v3 FP32xQ8_0 AVX2 matmul matching the FP64 reference oracle to 32/32 bit-identical greedy tokens.",
         "src/tiny_llama_runtime.hpp"},

        // Cluster 2: v22 AVX2 Top-K / Top-P Nucleus Sampler
        {301, 2, "v22 Fused Top-K Min-Heap",
         "Performs 4x-unrolled AVX2 threshold-pruned Top-K selection per thread before merging tiny candidate lists.",
         "kernels/v22_avx2_sampler.hpp"},
        {302, 2, "v22 Vectorized Partition Z",
         "Computes exact softmax partition function Z via avx2_exp_ps with periodic FP64 accumulator flushes.",
         "kernels/v22_avx2_sampler.hpp"},
        {303, 2, "v22 Repetition Penalty",
         "Applies repetition penalty in-place over deduplicated recent token IDs in O(n_recent log n_recent) time.",
         "kernels/v22_avx2_sampler.hpp"},

        // Cluster 3: v6 FlashAttention GQA + RoPE
        {401, 3, "v6 Online Softmax FlashGQA",
         "Single-pass causal Grouped-Query Attention avoids materializing the O(S^2) attention score matrix in RAM.",
         "kernels/v6_flash_attn_rope.hpp"},
        {402, 3, "v6 Half-Rotated Llama-3 RoPE",
         "Applies Llama-3 half-rotated rotary positional embeddings across query and KV heads with AVX2+OpenMP.",
         "kernels/v6_flash_attn_rope.hpp"},
        {403, 3, "v5 Q4_0 AVX2 Dot-Product Kernel",
         "Unpacks 4-bit nibbles into signed integers and accumulates via AVX2 maddubs_epi16 with dynamic INT8 activations.",
         "kernels/v5_avx2_l2_dp.hpp"},

        // Cluster 4: Frontier Architectures (MLA, Ternary, MXFP4/8)
        {501, 4, "v14 Multi-Head Latent Attention",
         "Compresses KV cache into low-rank latent vectors reducing attention memory footprint for long-context decode.",
         "kernels/v14_mla_avx2.hpp"},
        {502, 4, "v15 BitNet Ternary MatMul",
         "Packs {-1, 0, +1} weights at 1.58 bits per weight and executes addition-only AVX2 matrix multiplication.",
         "kernels/v15_ternary_avx2.hpp"},
        {503, 4, "v36 OCP MXFP4 Microscaling",
         "Implements E2M1 4-bit floating-point blocks with shared E8M0 exponents for hardware-aligned quantization.",
         "kernels/v36_mxfp4_avx2.hpp"}
    };

    const std::vector<QuerySpec> queries_spec = {
        {0, "How does NorthStar v27 achieve 32x smaller RAG retrieval with high recall?"},
        {1, "How does NorthStar load GGUF v3 models with zero-copy AVX2 alignment?"},
        {2, "How does the v22 AVX2 sampler implement Top-K, Top-P, and repetition penalty?"},
        {3, "How does NorthStar combine FlashGQA attention, RoPE, and Q4_0 matmul?"},
        {4, "Which low-bit and latent-attention kernels does NorthStar support?"}
    };

    // 2. Build 10,000 x 768 unit-normalized clustered corpus + grounded passages
    std::vector<float> centroids(static_cast<size_t>(N_CLUSTERS) * EMB_DIM);
    {
        SplitMix64 rng(0x38BEEF2026000001ULL);
        for (int c = 0; c < N_CLUSTERS; ++c) {
            float* ctr = centroids.data() + static_cast<size_t>(c) * EMB_DIM;
            for (int d = 0; d < EMB_DIM; ++d) ctr[d] = rng.next_normal();
            normalize_l2(ctr, EMB_DIM);
        }
    }

    std::vector<RagDocument> docs(static_cast<size_t>(N_DOCS));
    std::vector<float> corpus_fp32(static_cast<size_t>(N_DOCS) * EMB_DIM);

    const char* bg_topics[8] = {
        "AVX2 MatMul", "FlashAttention", "GGUF Loader", "KV Cache",
        "RoPE Encoding", "Nucleus Sampler", "Binary Search", "Microscaling"
    };

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_DOCS; ++i) {
        SplitMix64 rng(0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL));
        const int c1 = i % N_CLUSTERS;
        const int c2 = static_cast<int>(rng.next_u64() % N_CLUSTERS);
        const float* ctr1 = centroids.data() + static_cast<size_t>(c1) * EMB_DIM;
        const float* ctr2 = centroids.data() + static_cast<size_t>(c2) * EMB_DIM;

        const float mix2 = 0.25f + 0.20f * rng.next_uniform();
        const float noise_std = (0.85f + 0.65f * rng.next_uniform()) / std::sqrt(static_cast<float>(EMB_DIM));
        float* vec = corpus_fp32.data() + static_cast<size_t>(i) * EMB_DIM;
        for (int d = 0; d < EMB_DIM; ++d) {
            vec[d] = ctr1[d] + mix2 * ctr2[d] + noise_std * rng.next_normal();
        }
        normalize_l2(vec, EMB_DIM);

        RagDocument doc;
        doc.id = i;
        doc.title = std::string("NorthStar Note #") + std::to_string(i) + " (" + bg_topics[i % 8] + ")";
        doc.content = "Archived benchmark note for cluster " + std::to_string(c1) + " subsystem telemetry.";
        doc.source = "docs/archive/note_" + std::to_string(i) + ".md";
        docs[static_cast<size_t>(i)] = std::move(doc);
    }

    // Place the 15 grounded passages with strong topic-centroid alignment
    {
        SplitMix64 rng(0x600D1DEA2026ULL);
        for (const auto& gp : grounded_passages) {
            docs[static_cast<size_t>(gp.doc_id)] = RagDocument{
                gp.doc_id, gp.title, gp.content, gp.source
            };
            const float* ctr = centroids.data() + static_cast<size_t>(gp.cluster_id) * EMB_DIM;
            float* vec = corpus_fp32.data() + static_cast<size_t>(gp.doc_id) * EMB_DIM;
            const float tight_noise = 0.22f / std::sqrt(static_cast<float>(EMB_DIM));
            for (int d = 0; d < EMB_DIM; ++d) {
                vec[d] = ctr[d] + tight_noise * rng.next_normal();
            }
            normalize_l2(vec, EMB_DIM);
        }
    }

    // Build 5 query embeddings anchored to clusters 0..4
    const int n_queries = static_cast<int>(queries_spec.size());
    std::vector<float> query_vecs(static_cast<size_t>(n_queries) * EMB_DIM);
    {
        SplitMix64 rng(0xCAFEBABE38383838ULL);
        for (int q = 0; q < n_queries; ++q) {
            const float* ctr = centroids.data() + static_cast<size_t>(queries_spec[static_cast<size_t>(q)].cluster_id) * EMB_DIM;
            float* qv = query_vecs.data() + static_cast<size_t>(q) * EMB_DIM;
            const float q_noise = 0.18f / std::sqrt(static_cast<float>(EMB_DIM));
            for (int d = 0; d < EMB_DIM; ++d) {
                qv[d] = ctr[d] + q_noise * rng.next_normal();
            }
            normalize_l2(qv, EMB_DIM);
        }
    }

    // Build BinaryRagIndex (v27 1-Bit Binary POPCNT + FP32 Rescore)
    BinaryRagIndex index;
    index.build(std::move(docs), std::move(corpus_fp32), EMB_DIM);

    const double fp32_mb = static_cast<double>(index.fp32_bytes()) / 1e6;
    const double bin_mb  = static_cast<double>(index.binary_bytes()) / 1e6;
    std::printf("Indexed %d x %d corpus: %.2f MB FP32 -> %.2f MB 1-bit Binary (%.1fx smaller)\n",
                index.n_docs(), index.dim(), fp32_mb, bin_mb, index.compression_ratio());

    // 3. Verify 100% Recall@3 vs exact FP64 cosine oracle across all 5 grounded RAG queries
    double total_recall = 0.0;
    std::vector<double> retrieval_times_ms;
    retrieval_times_ms.reserve(50);

    // Warmup OpenMP pool for retrieval
    for (int w = 0; w < 5; ++w) {
        (void)index.retrieve(query_vecs.data(), TOP_K, RESCORE_K);
    }

    for (int q = 0; q < n_queries; ++q) {
        const float* qv = query_vecs.data() + static_cast<size_t>(q) * EMB_DIM;
        std::vector<std::pair<int, double>> ref_top3;
        ref_topk_cosine_fp64(N_DOCS, EMB_DIM, index.corpus_fp32(), qv, TOP_K, ref_top3);

        auto hits = index.retrieve(qv, TOP_K, RESCORE_K);
        std::unordered_set<int> ref_set;
        for (const auto& p : ref_top3) ref_set.insert(p.first);

        int matched = 0;
        for (const auto& h : hits) {
            if (ref_set.count(h.doc_id)) ++matched;
        }
        const double r3 = static_cast<double>(matched) / static_cast<double>(TOP_K);
        total_recall += r3;

        // Time 10 iterations per query (50 total samples)
        for (int it = 0; it < 10; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            auto tmp = index.retrieve(qv, TOP_K, RESCORE_K);
            auto t1 = std::chrono::steady_clock::now();
            (void)tmp;
            retrieval_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }

    const double mean_recall_at_3_pct = (total_recall / static_cast<double>(n_queries)) * 100.0;
    const double median_retrieval_ms = median_of(retrieval_times_ms);
    std::printf("Stage 1 Retrieval Verification: Recall@3 = %.1f%% (5 queries vs FP64 oracle), median = %.4f ms\n",
                mean_recall_at_3_pct, median_retrieval_ms);

    // 4. Serialize GGUF v3 Models to /tmp/northstar_rag_model_q4.gguf & /tmp/northstar_rag_model_q8.gguf
    LlamaConfig cfg;
    cfg.vocab_size  = 256;
    cfg.dim         = 512;
    cfg.ffn_dim     = 1024;
    cfg.n_layers    = 2;
    cfg.n_heads     = 8;
    cfg.n_kv_heads  = 4;
    cfg.head_dim    = 64;
    cfg.kv_dim      = 256;
    cfg.max_seq_len = 1024;
    cfg.rms_eps     = 1e-5f;
    cfg.rope_theta  = 500000.0f;

    const SyntheticWeights weights = build_deterministic_weights(cfg, 20261228u);
    const std::string q4_path = "/tmp/northstar_rag_model_q4.gguf";
    const std::string q8_path = "/tmp/northstar_rag_model_q8.gguf";
    const uint64_t q4_bytes = serialize_gguf(q4_path, cfg, weights, GGMLType::Q4_0);
    const uint64_t q8_bytes = serialize_gguf(q8_path, cfg, weights, GGMLType::Q8_0);
    std::printf("Serialized GGUF v3 models: Q4_0=%.2f MB (%llu B), Q8_0=%.2f MB (%llu B)\n",
                static_cast<double>(q4_bytes) / 1e6, static_cast<unsigned long long>(q4_bytes),
                static_cast<double>(q8_bytes) / 1e6, static_cast<unsigned long long>(q8_bytes));

    // 5. Evaluate End-to-End RAG + GGUF v3 Pipeline for Q4_0 and Q8_0
    SamplerConfig sampler_cfg;
    sampler_cfg.top_k       = 40;
    sampler_cfg.top_p       = 0.9f;
    sampler_cfg.temperature = 0.7f;
    sampler_cfg.rep_penalty = 1.1f;
    sampler_cfg.rep_window  = 64;
    sampler_cfg.seed        = 0x5EED202600000038ULL;

    const std::string primary_question = queries_spec[0].question;
    const float* primary_qvec = query_vecs.data();

    auto run_variant = [&](const std::string& variant_name, const std::string& path, uint64_t fbytes) -> VariantMetrics {
        VariantMetrics vm;
        vm.variant = variant_name;
        vm.gguf_path = path;
        vm.gguf_file_bytes = fbytes;
        vm.recall_at_3_pct = mean_recall_at_3_pct;

        // Measure GGUF load latency (warmup + 5 timed loads, take median)
        RagChatEngine engine;
        engine.load_model(path);
        std::vector<double> load_times;
        for (int it = 0; it < 5; ++it) {
            load_times.push_back(engine.load_model(path));
        }
        vm.gguf_load_ms = median_of(load_times);

        // Verify GGUF v3 header invariants
        const auto& rdr = engine.runtime().reader();
        if (rdr.magic() != GGUF_MAGIC || rdr.version() != 3 || rdr.alignment() != 32) {
            throw std::runtime_error("GGUF v3 header validation failed for " + path);
        }

        // Warmup 1 full E2E pass
        RagChatResult warm = engine.generate_rag_response(
            index, primary_question, primary_qvec, TOP_K, RESCORE_K, MAX_NEW_TOKENS, sampler_cfg
        );

        // Repeat with identical seed to verify 32/32 deterministic reproducibility
        RagChatResult rep = engine.generate_rag_response(
            index, primary_question, primary_qvec, TOP_K, RESCORE_K, MAX_NEW_TOKENS, sampler_cfg
        );

        int det_match = 0;
        const size_t n_cmp = std::min(warm.generated_tokens.size(), rep.generated_tokens.size());
        for (size_t i = 0; i < n_cmp; ++i) {
            if (warm.generated_tokens[i] == rep.generated_tokens[i]) ++det_match;
        }
        vm.deterministic_token_match = det_match;
        vm.nan_or_inf = warm.nan_or_inf_count + rep.nan_or_inf_count;
        vm.prompt_tokens = static_cast<int>(warm.prompt_tokens.size());
        vm.generated_tokens = static_cast<int>(warm.generated_tokens.size());
        vm.token_ids = warm.generated_tokens;

        for (const auto& p : warm.retrieved) {
            vm.retrieved_ids.push_back(p.doc_id);
            vm.retrieved_scores.push_back(static_cast<double>(p.cosine_score));
        }

        // Timed E2E runs (5 iterations, take medians)
        std::vector<double> t_ret, t_pre, t_dec, t_samp;
        for (int it = 0; it < 5; ++it) {
            RagChatResult r = engine.generate_rag_response(
                index, primary_question, primary_qvec, TOP_K, RESCORE_K, MAX_NEW_TOKENS, sampler_cfg
            );
            t_ret.push_back(r.retrieval_ms);
            t_pre.push_back(r.prefill_ms);
            t_dec.push_back(r.decode_32tok_ms);
            t_samp.push_back(r.sampling_ms);
            vm.nan_or_inf += r.nan_or_inf_count;
        }

        vm.retrieval_ms    = median_of(t_ret);
        vm.prefill_ms      = median_of(t_pre);
        vm.decode_32tok_ms = median_of(t_dec);
        vm.sampling_ms     = median_of(t_samp);
        vm.warm_e2e_ms     = vm.retrieval_ms + vm.prefill_ms + vm.decode_32tok_ms;
        vm.total_e2e_ms    = vm.gguf_load_ms + vm.warm_e2e_ms;
        vm.prefill_tok_s   = static_cast<double>(vm.prompt_tokens) / (vm.prefill_ms * 1e-3);
        vm.decode_tok_s    = static_cast<double>(vm.generated_tokens) / (vm.decode_32tok_ms * 1e-3);

        vm.passed = (vm.deterministic_token_match == MAX_NEW_TOKENS) &&
                    (vm.nan_or_inf == 0) &&
                    (vm.recall_at_3_pct >= 100.0 - 1e-9) &&
                    (vm.retrieval_ms < 0.1);
        return vm;
    };

    const VariantMetrics m_q4 = run_variant("avx2_q4_fast",  q4_path, q4_bytes);
    const VariantMetrics m_q8 = run_variant("avx2_q8_exact", q8_path, q8_bytes);

    auto print_vm = [](const VariantMetrics& m) {
        std::printf(
            "\n[%s] (%s)\n"
            "  retrieval_ms    : %.4f ms (Recall@3=%.1f%%)\n"
            "  gguf_load_ms    : %.3f ms (%.2f MB)\n"
            "  prefill_ms      : %.3f ms (%d prompt tok -> %.1f tok/s)\n"
            "  decode_32tok_ms : %.3f ms (32 tok -> %.1f tok/s)\n"
            "  sampling_ms     : %.4f ms (32x v22 AVX2 Top-K/Top-P calls)\n"
            "  warm_e2e_ms     : %.3f ms (retrieval + prefill + 32-tok decode)\n"
            "  total_e2e_ms    : %.3f ms (cold load + retrieval + prefill + 32-tok decode)\n"
            "  reproducibility : %d/32 identical | NaN/Inf: %d | PASS: %s\n",
            m.variant.c_str(), m.gguf_path.c_str(),
            m.retrieval_ms, m.recall_at_3_pct,
            m.gguf_load_ms, static_cast<double>(m.gguf_file_bytes) / 1e6,
            m.prefill_ms, m.prompt_tokens, m.prefill_tok_s,
            m.decode_32tok_ms, m.decode_tok_s,
            m.sampling_ms,
            m.warm_e2e_ms,
            m.total_e2e_ms,
            m.deterministic_token_match, m.nan_or_inf,
            m.passed ? "YES" : "NO"
        );
    };

    print_vm(m_q4);
    print_vm(m_q8);

    const bool all_passed = m_q4.passed && m_q8.passed && (median_retrieval_ms < 0.1) && (mean_recall_at_3_pct >= 100.0 - 1e-9);

    // 6. Write verified JSON to results/leaderboard_v38_rag_gguf_e2e.json
    const std::string out_json = "/home/antigravity/northstar-kernel/results/leaderboard_v38_rag_gguf_e2e.json";
    std::ofstream ofs(out_json, std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to open output JSON: " + out_json);
    }

    auto write_variant_json = [&](const VariantMetrics& m, bool trailing_comma) {
        ofs << "    {\n";
        ofs << "      \"variant\": \"" << m.variant << "\",\n";
        ofs << "      \"gguf_path\": \"" << json_escape(m.gguf_path) << "\",\n";
        ofs << "      \"gguf_file_bytes\": " << m.gguf_file_bytes << ",\n";
        ofs << "      \"prompt_tokens\": " << m.prompt_tokens << ",\n";
        ofs << "      \"generated_tokens\": " << m.generated_tokens << ",\n";
        ofs << "      \"deterministic_token_match\": " << m.deterministic_token_match << ",\n";
        ofs << "      \"deterministic_token_total\": " << MAX_NEW_TOKENS << ",\n";
        ofs << "      \"nan_or_inf\": " << m.nan_or_inf << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"retrieval_ms\": " << m.retrieval_ms << ",\n";
        ofs << std::setprecision(3);
        ofs << "      \"gguf_load_ms\": " << m.gguf_load_ms << ",\n";
        ofs << "      \"prefill_ms\": " << m.prefill_ms << ",\n";
        ofs << "      \"decode_32tok_ms\": " << m.decode_32tok_ms << ",\n";
        ofs << std::setprecision(4);
        ofs << "      \"sampling_ms\": " << m.sampling_ms << ",\n";
        ofs << std::setprecision(3);
        ofs << "      \"warm_e2e_ms\": " << m.warm_e2e_ms << ",\n";
        ofs << "      \"total_e2e_ms\": " << m.total_e2e_ms << ",\n";
        ofs << std::setprecision(2);
        ofs << "      \"prefill_tok_s\": " << m.prefill_tok_s << ",\n";
        ofs << "      \"decode_tok_s\": " << m.decode_tok_s << ",\n";
        ofs << std::setprecision(1);
        ofs << "      \"recall_at_3_pct\": " << m.recall_at_3_pct << ",\n";
        ofs << "      \"retrieved_doc_ids\": [";
        for (size_t i = 0; i < m.retrieved_ids.size(); ++i) {
            if (i) ofs << ",";
            ofs << m.retrieved_ids[i];
        }
        ofs << "],\n";
        ofs << "      \"token_ids\": [";
        for (size_t i = 0; i < m.token_ids.size(); ++i) {
            if (i) ofs << ",";
            ofs << m.token_ids[i];
        }
        ofs << "],\n";
        ofs << "      \"passed\": " << (m.passed ? "true" : "false") << "\n";
        ofs << "    }" << (trailing_comma ? "," : "") << "\n";
    };

    ofs << "{\n";
    ofs << "  \"version\": \"v13.0.0\",\n";
    ofs << "  \"track\": \"Option 3 — Real End-to-End RAG + GGUF v3 Generation Pipeline\",\n";
    ofs << "  \"threads\": " << omp_threads << ",\n";
    ofs << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    ofs << "  \"stage1_retrieval\": {\n";
    ofs << "    \"kernel\": \"v27_avx2_vecsearch (1-Bit Binary POPCNT + FP32 Rescore)\",\n";
    ofs << "    \"n_docs\": " << N_DOCS << ",\n";
    ofs << "    \"embedding_dim\": " << EMB_DIM << ",\n";
    ofs << "    \"top_k\": " << TOP_K << ",\n";
    ofs << "    \"rescore_k\": " << RESCORE_K << ",\n";
    ofs << "    \"n_queries_verified\": " << n_queries << ",\n";
    ofs << "    \"fp32_corpus_bytes\": " << index.fp32_bytes() << ",\n";
    ofs << "    \"binary_corpus_bytes\": " << index.binary_bytes() << ",\n";
    ofs << std::fixed << std::setprecision(2);
    ofs << "    \"fp32_corpus_mb\": " << fp32_mb << ",\n";
    ofs << "    \"binary_corpus_mb\": " << bin_mb << ",\n";
    ofs << std::setprecision(1);
    ofs << "    \"compression_ratio\": " << index.compression_ratio() << ",\n";
    ofs << "    \"recall_at_3_pct\": " << mean_recall_at_3_pct << ",\n";
    ofs << std::setprecision(4);
    ofs << "    \"median_retrieval_ms\": " << median_retrieval_ms << "\n";
    ofs << "  },\n";
    ofs << "  \"stage2_gguf_model\": {\n";
    ofs << "    \"architecture\": \"llama\",\n";
    ofs << "    \"gguf_version\": 3,\n";
    ofs << "    \"vocab_size\": " << cfg.vocab_size << ",\n";
    ofs << "    \"dim\": " << cfg.dim << ",\n";
    ofs << "    \"ffn_dim\": " << cfg.ffn_dim << ",\n";
    ofs << "    \"n_layers\": " << cfg.n_layers << ",\n";
    ofs << "    \"n_heads\": " << cfg.n_heads << ",\n";
    ofs << "    \"n_kv_heads\": " << cfg.n_kv_heads << ",\n";
    ofs << "    \"max_seq_len\": " << cfg.max_seq_len << ",\n";
    ofs << "    \"primary_question\": \"" << json_escape(primary_question) << "\"\n";
    ofs << "  },\n";
    ofs << "  \"stage3_sampler\": {\n";
    ofs << "    \"kernel\": \"v22::avx2_topk_topp_sampler_omp\",\n";
    ofs << "    \"max_new_tokens\": " << MAX_NEW_TOKENS << ",\n";
    ofs << "    \"top_k\": " << sampler_cfg.top_k << ",\n";
    ofs << std::setprecision(2);
    ofs << "    \"top_p\": " << sampler_cfg.top_p << ",\n";
    ofs << "    \"temperature\": " << sampler_cfg.temperature << ",\n";
    ofs << "    \"rep_penalty\": " << sampler_cfg.rep_penalty << ",\n";
    ofs << "    \"rep_window\": " << sampler_cfg.rep_window << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    write_variant_json(m_q4, true);
    write_variant_json(m_q8, false);
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::printf("\nSaved verified JSON to %s (all_passed=%s)\n",
                out_json.c_str(), all_passed ? "true" : "false");
    return all_passed ? 0 : 1;
}
