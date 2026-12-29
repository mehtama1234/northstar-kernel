#pragma once
// v48_unified_serving:
// Unified Multi-Stream Continuous-Batched Serving Micro-Engine.
//
// Combines three flagship NorthStar-Kernel serving subsystems into a single
// concurrent continuous-batching scheduler (B = 1, 4, 8 concurrent user streams):
//   1. v43 Per-Channel FP8 E4M3 Linear & Fused SwiGLU (`W_qkv`, `W_o`, `W_gate/W_up`,
//      `W_down`, `W_lm_head`) — amortizes DRAM weight bandwidth across all B active streams.
//   2. v41 StreamingLLM Sink + Sliding-Window KV Ring Buffer — O(1) bounded KV memory
//      per user stream (`2 * KVH * (S + W) * HD * 4` bytes) with independent stream positions
//      and ring-buffer wrap-around.
//   3. v22 AVX2 Top-K / Top-P Sampler — vectorized 32,000-vocab next-token sampling
//      per stream.
//
// Includes an exact sequential FP64 reference (`run_stream_ref_fp64`) to verify
// 100% bit-exact token-by-token equivalence across all B concurrent streams.

#include "v43_fp8_e4m3_swiglu.hpp"
#include "v41_streaming_sink_attn.hpp"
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

namespace northstar::kernels::v48 {

namespace v43 = northstar::kernels::v43;
namespace v41 = northstar::kernels::v41;
namespace v22 = northstar::kernels::v22;

struct ServingConfig {
    int hidden_dim = 1024;
    int num_heads = 16;
    int num_kv_heads = 4;
    int head_dim = 64;
    int ffn_dim = 2048;
    int vocab_size = 32000;
    int n_sinks = 4;
    int window_size = 64;
    float rms_eps = 1e-5f;
    float rope_theta = 500000.0f;

    int kv_dim() const { return num_kv_heads * head_dim; }
    int qkv_dim() const { return hidden_dim + 2 * kv_dim(); }
    int kv_capacity_slots() const { return n_sinks + window_size; }
    size_t kv_bytes_per_stream() const {
        return 2ULL * static_cast<size_t>(num_kv_heads)
             * static_cast<size_t>(kv_capacity_slots())
             * static_cast<size_t>(head_dim)
             * sizeof(float);
    }
};

struct ServingModel {
    ServingConfig cfg;
    std::vector<float> token_emb;    // [Vocab, D]
    std::vector<float> attn_norm_w;  // [D]
    v43::Fp8E4M3Matrix W_qkv;        // [D + 2*KVH*HD, D]
    v43::Fp8E4M3Matrix W_o;          // [D, D]
    std::vector<float> ffn_norm_w;   // [D]
    v43::Fp8E4M3Matrix W_gate;       // [FFN, D]
    v43::Fp8E4M3Matrix W_up;         // [FFN, D]
    v43::Fp8E4M3Matrix W_down;       // [D, FFN]
    std::vector<float> final_norm_w; // [D]
    v43::Fp8E4M3Matrix W_lm_head;    // [Vocab, D]

    size_t quantized_weight_bytes() const {
        return W_qkv.total_bytes() + W_o.total_bytes()
             + W_gate.total_bytes() + W_up.total_bytes()
             + W_down.total_bytes() + W_lm_head.total_bytes();
    }

    size_t fp32_linear_bytes() const {
        const size_t D = static_cast<size_t>(cfg.hidden_dim);
        const size_t QKV = static_cast<size_t>(cfg.qkv_dim());
        const size_t FFN = static_cast<size_t>(cfg.ffn_dim);
        const size_t V = static_cast<size_t>(cfg.vocab_size);
        return (QKV * D + D * D + 3 * FFN * D + V * D) * sizeof(float);
    }
};

struct UserStream {
    int stream_id = 0;
    int current_token = 0;
    int steps_done = 0;
    int target_steps = 32;
    v41::StreamingSinkKVCache kv;
    std::vector<int> generated_tokens;

    void init(int id, int init_token, int steps, const ServingConfig& cfg) {
        stream_id = id;
        current_token = init_token;
        steps_done = 0;
        target_steps = steps;
        kv.init(cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                cfg.n_sinks, cfg.window_size, cfg.rope_theta);
        generated_tokens.clear();
        generated_tokens.reserve(static_cast<size_t>(steps));
    }

    bool finished() const { return steps_done >= target_steps; }
};

struct BatchScratch {
    std::vector<float> x_batch;
    std::vector<float> x_norm;
    std::vector<float> qkv;
    std::vector<float> attn_out;
    std::vector<float> o_out;
    std::vector<float> ffn_act;
    std::vector<float> ffn_out;
    std::vector<float> logits;

    void ensure(int B, const ServingConfig& cfg) {
        const size_t b = static_cast<size_t>(B);
        const size_t D = static_cast<size_t>(cfg.hidden_dim);
        const size_t QKV = static_cast<size_t>(cfg.qkv_dim());
        const size_t FFN = static_cast<size_t>(cfg.ffn_dim);
        const size_t V = static_cast<size_t>(cfg.vocab_size);
        if (x_batch.size() < b * D)      x_batch.resize(b * D);
        if (x_norm.size() < b * D)       x_norm.resize(b * D);
        if (qkv.size() < b * QKV)        qkv.resize(b * QKV);
        if (attn_out.size() < b * D)     attn_out.resize(b * D);
        if (o_out.size() < b * D)        o_out.resize(b * D);
        if (ffn_act.size() < b * FFN)    ffn_act.resize(b * FFN);
        if (ffn_out.size() < b * D)      ffn_out.resize(b * D);
        if (logits.size() < b * V)       logits.resize(b * V);
    }
};

namespace detail {

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 s2 = _mm_add_ps(s, sh);
    __m128 s3 = _mm_add_ss(s2, _mm_movehl_ps(sh, s2));
    return _mm_cvtss_f32(s3);
}

inline void rmsnorm_row_avx2(
    int D, const float* __restrict x, const float* __restrict w,
    float* __restrict y, float eps) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(vx, vx, acc);
    }
    double ss = static_cast<double>(hsum256_ps(acc));
    for (; i < D; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps)));
    const __m256 vinv = _mm256_set1_ps(inv_rms);
    i = 0;
    for (; i + 8 <= D; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < D; ++i) y[i] = x[i] * inv_rms * w[i];
}

inline void rmsnorm_row_fp64(
    int D, const float* x, const float* w, float* y, float eps) {
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
    for (int i = 0; i < D; ++i) {
        y[i] = static_cast<float>(static_cast<double>(x[i]) * inv_rms * static_cast<double>(w[i]));
    }
}

inline void residual_add_avx2(int n, float* __restrict dst, const float* __restrict src) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

inline std::vector<float> make_weight(int rows, int cols, float scale, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> w(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (auto& v : w) v = dist(rng);
    return w;
}

} // namespace detail

inline ServingModel build_random_serving_model(const ServingConfig& cfg, uint32_t seed = 48048) {
    ServingModel m;
    m.cfg = cfg;
    std::mt19937 rng(seed);
    const int D = cfg.hidden_dim;
    const int QKV = cfg.qkv_dim();
    const int FFN = cfg.ffn_dim;
    const int V = cfg.vocab_size;

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float inv_sqrt_ffn = 1.0f / std::sqrt(static_cast<float>(FFN));

    m.token_emb = detail::make_weight(V, D, 0.25f, rng);
    m.attn_norm_w.assign(static_cast<size_t>(D), 1.0f);
    m.ffn_norm_w.assign(static_cast<size_t>(D), 1.0f);
    m.final_norm_w.assign(static_cast<size_t>(D), 1.0f);

    std::uniform_real_distribution<float> norm_d(0.85f, 1.15f);
    for (int i = 0; i < D; ++i) {
        m.attn_norm_w[static_cast<size_t>(i)] = norm_d(rng);
        m.ffn_norm_w[static_cast<size_t>(i)] = norm_d(rng);
        m.final_norm_w[static_cast<size_t>(i)] = norm_d(rng);
    }

    auto wqkv = detail::make_weight(QKV, D, inv_sqrt_d, rng);
    auto wo   = detail::make_weight(D, D, inv_sqrt_d, rng);
    auto wg   = detail::make_weight(FFN, D, inv_sqrt_d, rng);
    auto wu   = detail::make_weight(FFN, D, inv_sqrt_d, rng);
    auto wd   = detail::make_weight(D, FFN, inv_sqrt_ffn, rng);
    auto wlm  = detail::make_weight(V, D, inv_sqrt_d * 1.5f, rng);

    m.W_qkv     = v43::pack_fp8_e4m3_per_channel(QKV, D, wqkv.data());
    m.W_o       = v43::pack_fp8_e4m3_per_channel(D, D, wo.data());
    m.W_gate    = v43::pack_fp8_e4m3_per_channel(FFN, D, wg.data());
    m.W_up      = v43::pack_fp8_e4m3_per_channel(FFN, D, wu.data());
    m.W_down    = v43::pack_fp8_e4m3_per_channel(D, FFN, wd.data());
    m.W_lm_head = v43::pack_fp8_e4m3_per_channel(V, D, wlm.data());
    return m;
}

inline int greedy_argmax_ref(const float* logits, int V) {
    int best_id = 0;
    float best_val = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

// ============================================================================
// Continuous-Batched Multi-Stream Decode Step (v43 FP8 + v41 StreamingLLM + v22 Sampler)
// ============================================================================
inline void step_continuous_batch_avx2_omp(
    const ServingModel& model,
    std::vector<UserStream*>& active_streams,
    BatchScratch& scratch,
    float temperature = 0.0f,
    int top_k = 1,
    float top_p = 1.0f,
    uint64_t* rng_state = nullptr,
    std::vector<std::vector<float>>* out_logits_per_stream = nullptr) {
    const int B = static_cast<int>(active_streams.size());
    if (B <= 0) return;

    const ServingConfig& cfg = model.cfg;
    const int D = cfg.hidden_dim;
    const int QKV = cfg.qkv_dim();
    const int KV = cfg.kv_dim();
    const int V = cfg.vocab_size;

    scratch.ensure(B, cfg);

    // 1) Gather embeddings + pre-attention RMSNorm
    for (int b = 0; b < B; ++b) {
        const int tok = active_streams[static_cast<size_t>(b)]->current_token;
        const float* emb = model.token_emb.data() + static_cast<size_t>(tok) * D;
        float* xb = scratch.x_batch.data() + static_cast<size_t>(b) * D;
        std::memcpy(xb, emb, static_cast<size_t>(D) * sizeof(float));
        detail::rmsnorm_row_avx2(D, xb, model.attn_norm_w.data(),
                                 scratch.x_norm.data() + static_cast<size_t>(b) * D, cfg.rms_eps);
    }

    // 2) Batched v43 FP8 E4M3 QKV Projection ([B, D] x [QKV, D]^T -> [B, QKV])
    v43::fp8_e4m3_matmul_avx2_omp(B, model.W_qkv, scratch.x_norm.data(), scratch.qkv.data());

    // 3) Per-stream v41 StreamingLLM Sink+Window GQA Attention (O(1) KV ring buffer)
    for (int b = 0; b < B; ++b) {
        const float* qkv_b = scratch.qkv.data() + static_cast<size_t>(b) * QKV;
        const float* q_b = qkv_b;
        const float* k_b = qkv_b + D;
        const float* v_b = qkv_b + D + KV;
        float* out_b = scratch.attn_out.data() + static_cast<size_t>(b) * D;
        active_streams[static_cast<size_t>(b)]->kv.step(q_b, k_b, v_b, out_b, true);
    }

    // 4) Batched v43 FP8 E4M3 Output Projection + Residual Add + pre-FFN RMSNorm
    v43::fp8_e4m3_matmul_avx2_omp(B, model.W_o, scratch.attn_out.data(), scratch.o_out.data());
    for (int b = 0; b < B; ++b) {
        float* xb = scratch.x_batch.data() + static_cast<size_t>(b) * D;
        detail::residual_add_avx2(D, xb, scratch.o_out.data() + static_cast<size_t>(b) * D);
        detail::rmsnorm_row_avx2(D, xb, model.ffn_norm_w.data(),
                                 scratch.x_norm.data() + static_cast<size_t>(b) * D, cfg.rms_eps);
    }

    // 5) Batched v43 Fused FP8 E4M3 SwiGLU + Down Projection + Residual Add + Final RMSNorm
    v43::fp8_e4m3_swiglu_avx2_omp(B, model.W_gate, model.W_up, scratch.x_norm.data(), scratch.ffn_act.data());
    v43::fp8_e4m3_matmul_avx2_omp(B, model.W_down, scratch.ffn_act.data(), scratch.ffn_out.data());
    for (int b = 0; b < B; ++b) {
        float* xb = scratch.x_batch.data() + static_cast<size_t>(b) * D;
        detail::residual_add_avx2(D, xb, scratch.ffn_out.data() + static_cast<size_t>(b) * D);
        detail::rmsnorm_row_avx2(D, xb, model.final_norm_w.data(),
                                 scratch.x_norm.data() + static_cast<size_t>(b) * D, cfg.rms_eps);
    }

    // 6) Batched v43 FP8 E4M3 LM-Head ([B, D] x [V, D]^T -> [B, V])
    v43::fp8_e4m3_matmul_avx2_omp(B, model.W_lm_head, scratch.x_norm.data(), scratch.logits.data());

    // 7) Per-stream v22 AVX2 Top-K / Top-P Sampling
    if (out_logits_per_stream) {
        out_logits_per_stream->resize(static_cast<size_t>(B));
    }
    uint64_t local_rng = 48001ULL;
    uint64_t& rng_ref = rng_state ? *rng_state : local_rng;

    for (int b = 0; b < B; ++b) {
        float* lb = scratch.logits.data() + static_cast<size_t>(b) * V;
        if (out_logits_per_stream) {
            (*out_logits_per_stream)[static_cast<size_t>(b)].assign(lb, lb + V);
        }
        int next_tok = v22::avx2_topk_topp_sampler_omp(
            V, lb, nullptr, 0, 1.0f, temperature, top_k, top_p, rng_ref);
        UserStream* st = active_streams[static_cast<size_t>(b)];
        st->generated_tokens.push_back(next_tok);
        st->current_token = next_tok;
        st->steps_done += 1;
    }
}

// ============================================================================
// Exact Sequential Scalar FP64 Reference (for 100% Bit-Exact Token Verification)
// ============================================================================
struct RefStreamOutput {
    std::vector<int> generated_tokens;
    std::vector<std::vector<float>> step_logits;
};

inline RefStreamOutput run_stream_ref_fp64(
    const ServingModel& model,
    int init_token,
    int num_steps,
    const std::vector<int>& warmup_tokens = {}) {
    const ServingConfig& cfg = model.cfg;
    const int D = cfg.hidden_dim;
    const int QKV = cfg.qkv_dim();
    const int KV = cfg.kv_dim();
    const int FFN = cfg.ffn_dim;
    const int V = cfg.vocab_size;

    const size_t kv_elems = static_cast<size_t>(cfg.num_kv_heads)
                          * static_cast<size_t>(cfg.kv_capacity_slots())
                          * static_cast<size_t>(cfg.head_dim);
    std::vector<float> k_cache(kv_elems, 0.0f);
    std::vector<float> v_cache(kv_elems, 0.0f);
    int next_pos = 0;

    std::vector<float> x(static_cast<size_t>(D));
    std::vector<float> x_norm(static_cast<size_t>(D));
    std::vector<float> qkv(static_cast<size_t>(QKV));
    std::vector<float> attn_out(static_cast<size_t>(D));
    std::vector<float> o_out(static_cast<size_t>(D));
    std::vector<float> ffn_act(static_cast<size_t>(FFN));
    std::vector<float> ffn_out(static_cast<size_t>(D));
    std::vector<float> logits(static_cast<size_t>(V));

    auto run_one_token = [&](int tok) {
        const float* emb = model.token_emb.data() + static_cast<size_t>(tok) * D;
        std::memcpy(x.data(), emb, static_cast<size_t>(D) * sizeof(float));
        detail::rmsnorm_row_fp64(D, x.data(), model.attn_norm_w.data(), x_norm.data(), cfg.rms_eps);
        v43::ref_fp8_e4m3_matmul_fp64(1, model.W_qkv, x_norm.data(), qkv.data());
        v41::streaming_kv_append(
            cfg.num_kv_heads, cfg.head_dim, cfg.n_sinks, cfg.window_size, next_pos,
            qkv.data() + D, qkv.data() + D + KV, k_cache.data(), v_cache.data());
        v41::streaming_sink_gqa_decode_ref_fp64(
            cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
            cfg.n_sinks, cfg.window_size, next_pos,
            qkv.data(), k_cache.data(), v_cache.data(), attn_out.data(),
            cfg.rope_theta, true);
        ++next_pos;
        v43::ref_fp8_e4m3_matmul_fp64(1, model.W_o, attn_out.data(), o_out.data());
        for (int i = 0; i < D; ++i) x[static_cast<size_t>(i)] += o_out[static_cast<size_t>(i)];
        detail::rmsnorm_row_fp64(D, x.data(), model.ffn_norm_w.data(), x_norm.data(), cfg.rms_eps);
        v43::ref_fp8_e4m3_swiglu_fp64(1, model.W_gate, model.W_up, x_norm.data(), ffn_act.data());
        v43::ref_fp8_e4m3_matmul_fp64(1, model.W_down, ffn_act.data(), ffn_out.data());
        for (int i = 0; i < D; ++i) x[static_cast<size_t>(i)] += ffn_out[static_cast<size_t>(i)];
        detail::rmsnorm_row_fp64(D, x.data(), model.final_norm_w.data(), x_norm.data(), cfg.rms_eps);
        v43::ref_fp8_e4m3_matmul_fp64(1, model.W_lm_head, x_norm.data(), logits.data());
    };

    for (int wt : warmup_tokens) {
        run_one_token(wt);
    }

    RefStreamOutput out;
    out.generated_tokens.reserve(static_cast<size_t>(num_steps));
    out.step_logits.reserve(static_cast<size_t>(num_steps));

    int cur = init_token;
    for (int s = 0; s < num_steps; ++s) {
        run_one_token(cur);
        int nxt = greedy_argmax_ref(logits.data(), V);
        out.generated_tokens.push_back(nxt);
        out.step_logits.push_back(logits);
        cur = nxt;
    }
    return out;
}

} // namespace northstar::kernels::v48
