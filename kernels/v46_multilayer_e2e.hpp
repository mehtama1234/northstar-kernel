#pragma once
// v46_multilayer_e2e:
// Full Multi-Layer Llama-3-Style Quantized Transformer End-to-End Inference Pipeline.
//
// Wires together verified NorthStar-Kernel subsystems into a real L-layer Transformer stack:
//   Token Embedding -> [L x TransformerBlock] -> Final RMSNorm -> LM-Head -> v22 Top-K/Top-P Sampler
//
// Inside each TransformerBlock:
//   1. AVX2+FMA RMSNorm (pre-attention)
//   2. Fused QKV Projection via v43 Per-Channel FP8 E4M3 Quantized Linear (`W_qkv [D + 2*KVH*HD, D]`)
//   3. AVX2 Pairwise Llama-3 RoPE (`theta = 500000.0`) with precomputed cos/sin tables
//   4. Causal GQA KV-Cache Attention (`H` query heads, `KVH` KV heads, `HD` head dim, online softmax + AVX2 FMA)
//   5. Output Projection (`v43` FP8 E4M3) + AVX2 Residual Add
//   6. AVX2+FMA RMSNorm (pre-FFN)
//   7. Fused FP8 SwiGLU (`v43::fp8_e4m3_swiglu_avx2_omp`, zero intermediate gate/up DRAM buffers)
//   8. Down Projection (`v43` FP8 E4M3) + AVX2 Residual Add
//
// Includes an exact single-threaded scalar FP64 reference (`forward_tokens_ref_fp64`) for
// layer-by-layer hidden-state & logit numerical verification (`max_abs_err < 1e-4`) and
// 100% bit-exact greedy token generation equivalence.

#include "v43_fp8_e4m3_swiglu.hpp"
#include "v22_avx2_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <random>
#include <vector>

namespace northstar::kernels::v46 {

namespace v43 = northstar::kernels::v43;
namespace v22 = northstar::kernels::v22;

struct TransformerConfig {
    int num_layers = 4;
    int hidden_dim = 1024;
    int num_heads = 16;
    int num_kv_heads = 4;
    int head_dim = 64;
    int ffn_dim = 2816;
    int vocab_size = 32000;
    int max_seq_len = 512;
    float rms_eps = 1e-5f;
    float rope_theta = 500000.0f;

    int kv_dim() const { return num_kv_heads * head_dim; }
    int qkv_dim() const { return hidden_dim + 2 * kv_dim(); }
    int gqa_group_size() const { return num_heads / num_kv_heads; }
};

struct TransformerLayerWeights {
    std::vector<float> attn_norm_w; // [D]
    std::vector<float> ffn_norm_w;  // [D]
    v43::Fp8E4M3Matrix W_qkv;       // [D + 2*KVH*HD, D]
    v43::Fp8E4M3Matrix W_o;         // [D, D]
    v43::Fp8E4M3Matrix W_gate;      // [FFN, D]
    v43::Fp8E4M3Matrix W_up;        // [FFN, D]
    v43::Fp8E4M3Matrix W_down;      // [D, FFN]

    size_t quantized_weight_bytes() const {
        return W_qkv.total_bytes() + W_o.total_bytes()
             + W_gate.total_bytes() + W_up.total_bytes() + W_down.total_bytes();
    }
};

struct MultiLayerTransformer {
    TransformerConfig cfg;
    std::vector<float> token_emb;    // [Vocab, D]
    std::vector<TransformerLayerWeights> layers;
    std::vector<float> final_norm_w; // [D]
    v43::Fp8E4M3Matrix W_lm_head;    // [Vocab, D]

    // Precomputed Llama-3 RoPE cos/sin tables: [max_seq_len, head_dim / 2]
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    size_t total_quantized_bytes() const {
        size_t total = W_lm_head.total_bytes();
        for (const auto& l : layers) total += l.quantized_weight_bytes();
        return total;
    }

    size_t total_fp32_linear_bytes() const {
        const size_t D = static_cast<size_t>(cfg.hidden_dim);
        const size_t QKV = static_cast<size_t>(cfg.qkv_dim());
        const size_t FFN = static_cast<size_t>(cfg.ffn_dim);
        const size_t V = static_cast<size_t>(cfg.vocab_size);
        const size_t per_layer = (QKV * D + D * D + 3 * FFN * D) * sizeof(float);
        return static_cast<size_t>(cfg.num_layers) * per_layer + V * D * sizeof(float);
    }
};

struct KVCache {
    int num_layers = 0;
    int max_seq_len = 0;
    int kv_dim = 0;
    int seq_len = 0;
    // Layout: [layer][pos * kv_dim + kvh * head_dim + d]
    std::vector<std::vector<float>> K;
    std::vector<std::vector<float>> V;

    void init(const TransformerConfig& cfg) {
        num_layers = cfg.num_layers;
        max_seq_len = cfg.max_seq_len;
        kv_dim = cfg.kv_dim();
        seq_len = 0;
        K.assign(static_cast<size_t>(num_layers),
                 std::vector<float>(static_cast<size_t>(max_seq_len) * kv_dim, 0.0f));
        V.assign(static_cast<size_t>(num_layers),
                 std::vector<float>(static_cast<size_t>(max_seq_len) * kv_dim, 0.0f));
    }

    void reset() { seq_len = 0; }
};

struct ScratchBuffers {
    std::vector<float> x;        // [max_M, D]
    std::vector<float> x_norm;   // [max_M, D]
    std::vector<float> qkv;      // [max_M, D + 2*KVH*HD]
    std::vector<float> attn_out; // [max_M, D]
    std::vector<float> proj_buf; // [max_M, D]
    std::vector<float> ffn_mid;  // [max_M, FFN]
    std::vector<float> logits;   // [Vocab]

    void ensure(const TransformerConfig& cfg, int M) {
        const size_t m_sz = static_cast<size_t>(M);
        const size_t D = static_cast<size_t>(cfg.hidden_dim);
        if (x.size() < m_sz * D) x.resize(m_sz * D);
        if (x_norm.size() < m_sz * D) x_norm.resize(m_sz * D);
        if (qkv.size() < m_sz * static_cast<size_t>(cfg.qkv_dim()))
            qkv.resize(m_sz * static_cast<size_t>(cfg.qkv_dim()));
        if (attn_out.size() < m_sz * D) attn_out.resize(m_sz * D);
        if (proj_buf.size() < m_sz * D) proj_buf.resize(m_sz * D);
        if (ffn_mid.size() < m_sz * static_cast<size_t>(cfg.ffn_dim))
            ffn_mid.resize(m_sz * static_cast<size_t>(cfg.ffn_dim));
        if (logits.size() < static_cast<size_t>(cfg.vocab_size))
            logits.resize(static_cast<size_t>(cfg.vocab_size));
    }
};

// Deterministic model builder with realistic Xavier/Llama-3 weight scales
inline MultiLayerTransformer build_random_transformer(const TransformerConfig& cfg, uint32_t seed = 46046) {
    MultiLayerTransformer model;
    model.cfg = cfg;
    std::mt19937 rng(seed);

    const int D = cfg.hidden_dim;
    const int QKV = cfg.qkv_dim();
    const int FFN = cfg.ffn_dim;
    const int V = cfg.vocab_size;

    // Precompute RoPE cos/sin tables in FP64 then cast to FP32
    const int half_hd = cfg.head_dim / 2;
    model.rope_cos.resize(static_cast<size_t>(cfg.max_seq_len) * half_hd);
    model.rope_sin.resize(static_cast<size_t>(cfg.max_seq_len) * half_hd);
    for (int pos = 0; pos < cfg.max_seq_len; ++pos) {
        for (int i = 0; i < half_hd; ++i) {
            double freq = 1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                                         (2.0 * i) / static_cast<double>(cfg.head_dim));
            double angle = static_cast<double>(pos) * freq;
            model.rope_cos[static_cast<size_t>(pos) * half_hd + i] = static_cast<float>(std::cos(angle));
            model.rope_sin[static_cast<size_t>(pos) * half_hd + i] = static_cast<float>(std::sin(angle));
        }
    }

    // Token embeddings
    model.token_emb.resize(static_cast<size_t>(V) * D);
    {
        std::normal_distribution<float> dist_emb(0.0f, 0.25f);
        for (auto& v : model.token_emb) v = dist_emb(rng);
    }

    auto make_fp8 = [&](int N, int K, float stddev) {
        std::vector<float> tmp(static_cast<size_t>(N) * K);
        std::normal_distribution<float> dist(0.0f, stddev);
        for (auto& v : tmp) v = dist(rng);
        return v43::pack_fp8_e4m3_per_channel(N, K, tmp.data());
    };

    const float std_d   = 0.8f / std::sqrt(static_cast<float>(D));
    const float std_ffn = 0.8f / std::sqrt(static_cast<float>(FFN));
    std::uniform_real_distribution<float> dist_norm(0.85f, 1.15f);

    model.layers.resize(static_cast<size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = model.layers[static_cast<size_t>(l)];
        lw.attn_norm_w.resize(static_cast<size_t>(D));
        lw.ffn_norm_w.resize(static_cast<size_t>(D));
        for (int i = 0; i < D; ++i) {
            lw.attn_norm_w[i] = dist_norm(rng);
            lw.ffn_norm_w[i]  = dist_norm(rng);
        }
        lw.W_qkv  = make_fp8(QKV, D, std_d);
        lw.W_o    = make_fp8(D, D, std_d * 0.5f);
        lw.W_gate = make_fp8(FFN, D, std_d);
        lw.W_up   = make_fp8(FFN, D, std_d);
        lw.W_down = make_fp8(D, FFN, std_ffn * 0.5f);
    }

    model.final_norm_w.resize(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) model.final_norm_w[i] = dist_norm(rng);
    model.W_lm_head = make_fp8(V, D, std_d);

    return model;
}

// ============================================================================
// Fast AVX2+FMA+OpenMP Building Blocks
// ============================================================================

inline void rmsnorm_avx2(int M, int D, const float* X, const float* W, float* Y, float eps) {
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* yr = Y + static_cast<size_t>(m) * D;
        __m256 ss0 = _mm256_setzero_ps();
        __m256 ss1 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 16 <= D; d += 16) {
            __m256 v0 = _mm256_loadu_ps(xr + d + 0);
            __m256 v1 = _mm256_loadu_ps(xr + d + 8);
            ss0 = _mm256_fmadd_ps(v0, v0, ss0);
            ss1 = _mm256_fmadd_ps(v1, v1, ss1);
        }
        float ss = v43::hsum256_ps(_mm256_add_ps(ss0, ss1));
        for (; d < D; ++d) ss += xr[d] * xr[d];

        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        const __m256 vinv = _mm256_set1_ps(inv_rms);
        d = 0;
        for (; d + 16 <= D; d += 16) {
            _mm256_storeu_ps(yr + d + 0, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d + 0), vinv), _mm256_loadu_ps(W + d + 0)));
            _mm256_storeu_ps(yr + d + 8, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d + 8), vinv), _mm256_loadu_ps(W + d + 8)));
        }
        for (; d < D; ++d) yr[d] = xr[d] * inv_rms * W[d];
    }
}

inline void residual_add_avx2(size_t count, float* dst, const float* src) {
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        _mm256_storeu_ps(dst + i + 0, _mm256_add_ps(_mm256_loadu_ps(dst + i + 0), _mm256_loadu_ps(src + i + 0)));
        _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(src + i + 8)));
    }
    for (; i < count; ++i) dst[i] += src[i];
}

// Apply split-half Llama-3 RoPE in-place to a single head vector [head_dim]
inline void apply_rope_head_avx2(float* vec, int head_dim, const float* c, const float* s) {
    const int half = head_dim / 2;
    int i = 0;
    for (; i + 8 <= half; i += 8) {
        __m256 x0 = _mm256_loadu_ps(vec + i);
        __m256 x1 = _mm256_loadu_ps(vec + half + i);
        __m256 vc = _mm256_loadu_ps(c + i);
        __m256 vs = _mm256_loadu_ps(s + i);
        __m256 y0 = _mm256_fnmadd_ps(x1, vs, _mm256_mul_ps(x0, vc)); // x0*c - x1*s
        __m256 y1 = _mm256_fmadd_ps(x0, vs, _mm256_mul_ps(x1, vc));  // x0*s + x1*c
        _mm256_storeu_ps(vec + i, y0);
        _mm256_storeu_ps(vec + half + i, y1);
    }
    for (; i < half; ++i) {
        float x0 = vec[i];
        float x1 = vec[half + i];
        vec[i]        = x0 * c[i] - x1 * s[i];
        vec[half + i] = x0 * s[i] + x1 * c[i];
    }
}

static inline float dot_avx2(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    float total = v43::hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

static inline void axpy_avx2(float alpha, const float* x, float* y, int n) {
    __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(y + i + 0, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 0), _mm256_loadu_ps(y + i + 0)));
        _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

// Causal GQA KV-Cache Attention (prefill M >= 1 and decode M == 1)
inline void gqa_kv_cache_attention_avx2_omp(
    const TransformerConfig& cfg,
    int layer_idx,
    int M,
    int pos_start,
    const float* qkv, // [M, D + 2*KVH*HD]
    KVCache& kv_cache,
    float* attn_out   // [M, D]
) {
    const int D = cfg.hidden_dim;
    const int H = cfg.num_heads;
    const int HD = cfg.head_dim;
    const int kv_dim = cfg.kv_dim();
    const int qkv_stride = cfg.qkv_dim();
    const int gqa_grp = cfg.gqa_group_size();
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    float* K_layer = kv_cache.K[static_cast<size_t>(layer_idx)].data();
    float* V_layer = kv_cache.V[static_cast<size_t>(layer_idx)].data();

    // Parallel over (m, h) tasks
    const int total_tasks = M * H;
    #pragma omp parallel for schedule(dynamic, 2) if(total_tasks >= 8)
    for (int task = 0; task < total_tasks; ++task) {
        const int m = task / H;
        const int h = task % H;
        const int kvh = h / gqa_grp;
        const int cur_pos = pos_start + m;
        const int attend_len = cur_pos + 1;

        const float* q_vec = qkv + static_cast<size_t>(m) * qkv_stride + static_cast<size_t>(h) * HD;
        float* o_vec = attn_out + static_cast<size_t>(m) * D + static_cast<size_t>(h) * HD;

        // Pass 1: scores + max
        std::vector<float> scores(static_cast<size_t>(attend_len));
        float max_s = -std::numeric_limits<float>::infinity();
        for (int p = 0; p < attend_len; ++p) {
            const float* k_vec = K_layer + static_cast<size_t>(p) * kv_dim + static_cast<size_t>(kvh) * HD;
            float s = dot_avx2(q_vec, k_vec, HD) * inv_sqrt_hd;
            scores[static_cast<size_t>(p)] = s;
            if (s > max_s) max_s = s;
        }

        // Pass 2: softmax weights + weighted V sum
        std::fill(o_vec, o_vec + HD, 0.0f);
        float sum_exp = 0.0f;
        for (int p = 0; p < attend_len; ++p) {
            float w = std::exp(scores[static_cast<size_t>(p)] - max_s);
            sum_exp += w;
            const float* v_vec = V_layer + static_cast<size_t>(p) * kv_dim + static_cast<size_t>(kvh) * HD;
            axpy_avx2(w, v_vec, o_vec, HD);
        }
        const float inv_sum = 1.0f / sum_exp;
        const __m256 vinv = _mm256_set1_ps(inv_sum);
        int d = 0;
        for (; d + 8 <= HD; d += 8) {
            _mm256_storeu_ps(o_vec + d, _mm256_mul_ps(_mm256_loadu_ps(o_vec + d), vinv));
        }
        for (; d < HD; ++d) o_vec[d] *= inv_sum;
    }
}

// ============================================================================
// Fast AVX2+FMA+OpenMP Multi-Layer Forward Pass
//   Runs `tokens[0..M-1]` starting at `kv_cache.seq_len`, advances `kv_cache.seq_len += M`,
//   and computes final LM-Head logits for the LAST token (`tokens[M-1]`) into `buf.logits`.
//   If `layer_outputs != nullptr`, stores a copy of hidden state `x[M-1, :]` after each layer.
// ============================================================================
inline void forward_tokens_avx2_omp(
    const MultiLayerTransformer& model,
    const int* tokens,
    int M,
    KVCache& kv_cache,
    ScratchBuffers& buf,
    std::vector<std::vector<float>>* layer_outputs = nullptr
) {
    const auto& cfg = model.cfg;
    const int D = cfg.hidden_dim;
    const int H = cfg.num_heads;
    const int KVH = cfg.num_kv_heads;
    const int HD = cfg.head_dim;
    const int half_hd = HD / 2;
    const int kv_dim = cfg.kv_dim();
    const int qkv_stride = cfg.qkv_dim();
    const int pos_start = kv_cache.seq_len;

    buf.ensure(cfg, M);
    if (layer_outputs) layer_outputs->assign(static_cast<size_t>(cfg.num_layers), {});

    // 0) Embedding lookup
    for (int m = 0; m < M; ++m) {
        const int tok = tokens[m];
        std::memcpy(buf.x.data() + static_cast<size_t>(m) * D,
                    model.token_emb.data() + static_cast<size_t>(tok) * D,
                    static_cast<size_t>(D) * sizeof(float));
    }

    // 1) L Transformer Blocks
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = model.layers[static_cast<size_t>(l)];

        // 1a) Pre-Attn RMSNorm
        rmsnorm_avx2(M, D, buf.x.data(), lw.attn_norm_w.data(), buf.x_norm.data(), cfg.rms_eps);

        // 1b) Fused QKV Projection (v43 FP8 E4M3)
        v43::fp8_e4m3_matmul_avx2_omp(M, lw.W_qkv, buf.x_norm.data(), buf.qkv.data());

        // 1c) RoPE on Q & K + Write K, V to KV-Cache
        float* K_layer = kv_cache.K[static_cast<size_t>(l)].data();
        float* V_layer = kv_cache.V[static_cast<size_t>(l)].data();
        for (int m = 0; m < M; ++m) {
            const int pos = pos_start + m;
            const float* c = model.rope_cos.data() + static_cast<size_t>(pos) * half_hd;
            const float* s = model.rope_sin.data() + static_cast<size_t>(pos) * half_hd;
            float* row = buf.qkv.data() + static_cast<size_t>(m) * qkv_stride;
            float* q_ptr = row;
            float* k_ptr = row + D;
            const float* v_ptr = row + D + kv_dim;

            for (int h = 0; h < H; ++h) {
                apply_rope_head_avx2(q_ptr + static_cast<size_t>(h) * HD, HD, c, s);
            }
            for (int kvh = 0; kvh < KVH; ++kvh) {
                apply_rope_head_avx2(k_ptr + static_cast<size_t>(kvh) * HD, HD, c, s);
            }
            std::memcpy(K_layer + static_cast<size_t>(pos) * kv_dim, k_ptr, static_cast<size_t>(kv_dim) * sizeof(float));
            std::memcpy(V_layer + static_cast<size_t>(pos) * kv_dim, v_ptr, static_cast<size_t>(kv_dim) * sizeof(float));
        }

        // 1d) Causal GQA KV-Cache Attention
        gqa_kv_cache_attention_avx2_omp(cfg, l, M, pos_start, buf.qkv.data(), kv_cache, buf.attn_out.data());

        // 1e) O-Proj + Residual
        v43::fp8_e4m3_matmul_avx2_omp(M, lw.W_o, buf.attn_out.data(), buf.proj_buf.data());
        residual_add_avx2(static_cast<size_t>(M) * D, buf.x.data(), buf.proj_buf.data());

        // 1f) Post-Attn RMSNorm
        rmsnorm_avx2(M, D, buf.x.data(), lw.ffn_norm_w.data(), buf.x_norm.data(), cfg.rms_eps);

        // 1g) Fused FP8 SwiGLU (v43)
        v43::fp8_e4m3_swiglu_avx2_omp(M, lw.W_gate, lw.W_up, buf.x_norm.data(), buf.ffn_mid.data());

        // 1h) Down-Proj + Residual
        v43::fp8_e4m3_matmul_avx2_omp(M, lw.W_down, buf.ffn_mid.data(), buf.proj_buf.data());
        residual_add_avx2(static_cast<size_t>(M) * D, buf.x.data(), buf.proj_buf.data());

        if (layer_outputs) {
            const float* last_x = buf.x.data() + static_cast<size_t>(M - 1) * D;
            (*layer_outputs)[static_cast<size_t>(l)].assign(last_x, last_x + D);
        }
    }

    kv_cache.seq_len += M;

    // 2) Final RMSNorm on last token -> LM-Head -> logits[Vocab]
    const float* last_hidden = buf.x.data() + static_cast<size_t>(M - 1) * D;
    rmsnorm_avx2(1, D, last_hidden, model.final_norm_w.data(), buf.x_norm.data(), cfg.rms_eps);
    v43::fp8_e4m3_matmul_avx2_omp(1, model.W_lm_head, buf.x_norm.data(), buf.logits.data());
}

// Convenience: sample next token via v22 Top-K/Top-P AVX2+OpenMP sampler
inline int sample_next_token_v22(
    const TransformerConfig& cfg,
    float* logits,
    const int* recent_tokens,
    int n_recent,
    float rep_penalty,
    float temperature,
    int top_k,
    float top_p,
    uint64_t& rng_state
) {
    return v22::avx2_topk_topp_sampler_omp(
        cfg.vocab_size, logits, recent_tokens, n_recent,
        rep_penalty, temperature, top_k, top_p, rng_state);
}

// ============================================================================
// Exact Single-Threaded Scalar FP64 Reference Pipeline
// ============================================================================

inline void rmsnorm_ref_fp64(int M, int D, const double* X, const float* W, double* Y, float eps) {
    for (int m = 0; m < M; ++m) {
        const double* xr = X + static_cast<size_t>(m) * D;
        double* yr = Y + static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += xr[d] * xr[d];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
        for (int d = 0; d < D; ++d) yr[d] = xr[d] * inv * static_cast<double>(W[d]);
    }
}

inline void fp8_matmul_ref_fp64(int M, const v43::Fp8E4M3Matrix& mat, const double* X, double* Y) {
    const float* lut = v43::fp8_e4m3_lut();
    const int N = mat.N, K = mat.K;
    for (int m = 0; m < M; ++m) {
        const double* xr = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint8_t* wr = mat.data.data() + static_cast<size_t>(n) * K;
            const double s = static_cast<double>(mat.scales[n]);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += xr[k] * (static_cast<double>(lut[wr[k]]) * s);
            }
            Y[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

inline void fp8_swiglu_ref_fp64(
    int M,
    const v43::Fp8E4M3Matrix& W_gate,
    const v43::Fp8E4M3Matrix& W_up,
    const double* X,
    double* Out
) {
    const float* lut = v43::fp8_e4m3_lut();
    const int N = W_gate.N, K = W_gate.K;
    for (int m = 0; m < M; ++m) {
        const double* xr = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint8_t* gr = W_gate.data.data() + static_cast<size_t>(n) * K;
            const uint8_t* ur = W_up.data.data()   + static_cast<size_t>(n) * K;
            const double sg = static_cast<double>(W_gate.scales[n]);
            const double su = static_cast<double>(W_up.scales[n]);
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < K; ++k) {
                ag += xr[k] * (static_cast<double>(lut[gr[k]]) * sg);
                au += xr[k] * (static_cast<double>(lut[ur[k]]) * su);
            }
            Out[static_cast<size_t>(m) * N + n] = (ag / (1.0 + std::exp(-ag))) * au;
        }
    }
}

struct KVCacheFP64 {
    int num_layers = 0;
    int max_seq_len = 0;
    int kv_dim = 0;
    int seq_len = 0;
    std::vector<std::vector<double>> K;
    std::vector<std::vector<double>> V;

    void init(const TransformerConfig& cfg) {
        num_layers = cfg.num_layers;
        max_seq_len = cfg.max_seq_len;
        kv_dim = cfg.kv_dim();
        seq_len = 0;
        K.assign(static_cast<size_t>(num_layers),
                 std::vector<double>(static_cast<size_t>(max_seq_len) * kv_dim, 0.0));
        V.assign(static_cast<size_t>(num_layers),
                 std::vector<double>(static_cast<size_t>(max_seq_len) * kv_dim, 0.0));
    }

    void reset() { seq_len = 0; }
};

inline void forward_tokens_ref_fp64(
    const MultiLayerTransformer& model,
    const int* tokens,
    int M,
    KVCacheFP64& kv_cache,
    std::vector<float>& logits_out,
    std::vector<std::vector<float>>* layer_outputs = nullptr
) {
    const auto& cfg = model.cfg;
    const int D = cfg.hidden_dim;
    const int H = cfg.num_heads;
    const int KVH = cfg.num_kv_heads;
    const int HD = cfg.head_dim;
    const int half_hd = HD / 2;
    const int kv_dim = cfg.kv_dim();
    const int qkv_stride = cfg.qkv_dim();
    const int gqa_grp = cfg.gqa_group_size();
    const double inv_sqrt_hd = 1.0 / std::sqrt(static_cast<double>(HD));
    const int pos_start = kv_cache.seq_len;

    std::vector<double> x(static_cast<size_t>(M) * D);
    std::vector<double> x_norm(static_cast<size_t>(M) * D);
    std::vector<double> qkv(static_cast<size_t>(M) * qkv_stride);
    std::vector<double> attn_out(static_cast<size_t>(M) * D);
    std::vector<double> proj_buf(static_cast<size_t>(M) * D);
    std::vector<double> ffn_mid(static_cast<size_t>(M) * cfg.ffn_dim);
    std::vector<double> logits_d(static_cast<size_t>(cfg.vocab_size));

    if (layer_outputs) layer_outputs->assign(static_cast<size_t>(cfg.num_layers), {});

    for (int m = 0; m < M; ++m) {
        const float* emb = model.token_emb.data() + static_cast<size_t>(tokens[m]) * D;
        for (int d = 0; d < D; ++d) x[static_cast<size_t>(m) * D + d] = static_cast<double>(emb[d]);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = model.layers[static_cast<size_t>(l)];

        rmsnorm_ref_fp64(M, D, x.data(), lw.attn_norm_w.data(), x_norm.data(), cfg.rms_eps);
        fp8_matmul_ref_fp64(M, lw.W_qkv, x_norm.data(), qkv.data());

        double* K_layer = kv_cache.K[static_cast<size_t>(l)].data();
        double* V_layer = kv_cache.V[static_cast<size_t>(l)].data();

        for (int m = 0; m < M; ++m) {
            const int pos = pos_start + m;
            const float* c = model.rope_cos.data() + static_cast<size_t>(pos) * half_hd;
            const float* s = model.rope_sin.data() + static_cast<size_t>(pos) * half_hd;
            double* row = qkv.data() + static_cast<size_t>(m) * qkv_stride;
            double* q_ptr = row;
            double* k_ptr = row + D;
            const double* v_ptr = row + D + kv_dim;

            for (int h = 0; h < H; ++h) {
                double* qh = q_ptr + static_cast<size_t>(h) * HD;
                for (int i = 0; i < half_hd; ++i) {
                    double x0 = qh[i], x1 = qh[half_hd + i];
                    double vc = static_cast<double>(c[i]), vs = static_cast<double>(s[i]);
                    qh[i]           = x0 * vc - x1 * vs;
                    qh[half_hd + i] = x0 * vs + x1 * vc;
                }
            }
            for (int kvh = 0; kvh < KVH; ++kvh) {
                double* kh = k_ptr + static_cast<size_t>(kvh) * HD;
                for (int i = 0; i < half_hd; ++i) {
                    double x0 = kh[i], x1 = kh[half_hd + i];
                    double vc = static_cast<double>(c[i]), vs = static_cast<double>(s[i]);
                    kh[i]           = x0 * vc - x1 * vs;
                    kh[half_hd + i] = x0 * vs + x1 * vc;
                }
            }
            std::memcpy(K_layer + static_cast<size_t>(pos) * kv_dim, k_ptr, static_cast<size_t>(kv_dim) * sizeof(double));
            std::memcpy(V_layer + static_cast<size_t>(pos) * kv_dim, v_ptr, static_cast<size_t>(kv_dim) * sizeof(double));
        }

        // Causal GQA Attention in FP64
        for (int m = 0; m < M; ++m) {
            const int attend_len = pos_start + m + 1;
            std::vector<double> scores(static_cast<size_t>(attend_len));
            for (int h = 0; h < H; ++h) {
                const int kvh = h / gqa_grp;
                const double* q_vec = qkv.data() + static_cast<size_t>(m) * qkv_stride + static_cast<size_t>(h) * HD;
                double* o_vec = attn_out.data() + static_cast<size_t>(m) * D + static_cast<size_t>(h) * HD;

                double max_s = -std::numeric_limits<double>::infinity();
                for (int p = 0; p < attend_len; ++p) {
                    const double* k_vec = K_layer + static_cast<size_t>(p) * kv_dim + static_cast<size_t>(kvh) * HD;
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += q_vec[d] * k_vec[d];
                    double sc = dot * inv_sqrt_hd;
                    scores[static_cast<size_t>(p)] = sc;
                    if (sc > max_s) max_s = sc;
                }
                std::fill(o_vec, o_vec + HD, 0.0);
                double sum_e = 0.0;
                for (int p = 0; p < attend_len; ++p) {
                    double w = std::exp(scores[static_cast<size_t>(p)] - max_s);
                    sum_e += w;
                    const double* v_vec = V_layer + static_cast<size_t>(p) * kv_dim + static_cast<size_t>(kvh) * HD;
                    for (int d = 0; d < HD; ++d) o_vec[d] += w * v_vec[d];
                }
                for (int d = 0; d < HD; ++d) o_vec[d] /= sum_e;
            }
        }

        fp8_matmul_ref_fp64(M, lw.W_o, attn_out.data(), proj_buf.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj_buf[i];

        rmsnorm_ref_fp64(M, D, x.data(), lw.ffn_norm_w.data(), x_norm.data(), cfg.rms_eps);
        fp8_swiglu_ref_fp64(M, lw.W_gate, lw.W_up, x_norm.data(), ffn_mid.data());
        fp8_matmul_ref_fp64(M, lw.W_down, ffn_mid.data(), proj_buf.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj_buf[i];

        if (layer_outputs) {
            const double* last_x = x.data() + static_cast<size_t>(M - 1) * D;
            auto& out_l = (*layer_outputs)[static_cast<size_t>(l)];
            out_l.resize(static_cast<size_t>(D));
            for (int d = 0; d < D; ++d) out_l[d] = static_cast<float>(last_x[d]);
        }
    }

    kv_cache.seq_len += M;

    const double* last_hidden = x.data() + static_cast<size_t>(M - 1) * D;
    rmsnorm_ref_fp64(1, D, last_hidden, model.final_norm_w.data(), x_norm.data(), cfg.rms_eps);
    fp8_matmul_ref_fp64(1, model.W_lm_head, x_norm.data(), logits_d.data());

    logits_out.resize(static_cast<size_t>(cfg.vocab_size));
    for (int v = 0; v < cfg.vocab_size; ++v) logits_out[static_cast<size_t>(v)] = static_cast<float>(logits_d[static_cast<size_t>(v)]);
}

inline int greedy_argmax_ref(const std::vector<float>& logits) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < static_cast<int>(logits.size()); ++i) {
        if (logits[static_cast<size_t>(i)] > best_v) {
            best_v = logits[static_cast<size_t>(i)];
            best = i;
        }
    }
    return best;
}

} // namespace northstar::kernels::v46
