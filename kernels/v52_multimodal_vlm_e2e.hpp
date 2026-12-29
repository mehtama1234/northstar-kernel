#pragma once
// NorthStar-Kernel v52 — Unified End-to-End Multimodal VLM/VLA Inference Pipeline
//
// Chains four flagship hardware-verified AVX2+FMA+OpenMP kernels into one unified
// end-to-end multimodal inference pipeline (Vision -> Cross-Attention -> FP8 SwiGLU -> Sampler):
//   Stage 1: v50 Direct 3x3 Depthwise-Separable Vision Stem
//            (28x28x64 -> 14x14x128, 196 visual tokens, zero im2col, L1d row-buffer fusion)
//   Stage 2: v43 Per-Channel FP8 E4M3 Vision K/V & Language Q Projections
//            + v51 Fused Flash Cross-Attention (O(1) score tile, language attending to 196 visual tokens)
//            + v43 FP8 E4M3 O-Projection + Residual
//   Stage 3: RMSNorm + v43 Per-Channel FP8 E4M3 Fused SwiGLU FFN (W_gate, W_up -> W_down) + Residual
//            + Final RMSNorm + v43 FP8 E4M3 LM-Head -> logits[V]
//   Stage 4: v22 AVX2+OpenMP Top-K/Top-P Sampler (greedy & nucleus sampling)
//
// Includes an exact end-to-end FP64 reference oracle (`vlm_forward_ref_fp64`) using the exact
// FP64 reference implementations of v50, v51, and v43, verifying max_abs_err < 1e-4 on output
// logits and 100% bit-exact greedy token equivalence.

#include "v22_avx2_sampler.hpp"
#include "v43_fp8_e4m3_swiglu.hpp"
#include "v50_avx2_conv2d.hpp"
#include "v51_flash_cross_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <random>
#include <vector>

namespace northstar::kernels::v52 {

struct VlmConfig {
    // Vision stem (v50)
    int img_h = 28;
    int img_w = 28;
    int img_c = 64;
    int vis_c = 128;
    int vis_stride = 2;
    int vis_pad = 1;

    // Language & Cross-Attention (v51 + v43)
    int hidden_dim = 512;   // D = num_heads * head_dim
    int num_heads = 8;
    int num_kv_heads = 4;
    int head_dim = 64;
    int ffn_dim = 1536;
    int vocab_size = 16384;
    float rms_eps = 1e-5f;

    int vis_h_out() const { return v50::conv_out_dim(img_h, 3, vis_stride, vis_pad); }
    int vis_w_out() const { return v50::conv_out_dim(img_w, 3, vis_stride, vis_pad); }
    int num_vis_tokens() const { return vis_h_out() * vis_w_out(); }
    int kv_dim() const { return num_kv_heads * head_dim; }
};

struct VlmWeights {
    VlmConfig cfg;

    // Stage 1: v50 Vision Stem
    std::vector<float> vis_w_dw;         // [9 * img_c]
    v50::BatchNormFolded vis_dw_bn;      // [img_c]
    std::vector<float> vis_w_pw_fp32;    // [vis_c, img_c] (for FP64 ref)
    v50::PointwiseWeightsPacked vis_pw;  // pre-packed 1x1 pointwise weights
    v50::BatchNormFolded vis_pw_bn;      // [vis_c]

    // Stage 2: Cross-Attention Projections (FP8 E4M3)
    std::vector<float> rms_attn_w;       // [D]
    v43::Fp8E4M3Matrix w_q;              // [D, D]
    v43::Fp8E4M3Matrix w_k_vis;          // [KV_D, vis_c]
    v43::Fp8E4M3Matrix w_v_vis;          // [KV_D, vis_c]
    v43::Fp8E4M3Matrix w_o;              // [D, D]

    // Stage 3: SwiGLU FFN + LM-Head (FP8 E4M3)
    std::vector<float> rms_ffn_w;        // [D]
    v43::Fp8E4M3Matrix w_gate;           // [FFN, D]
    v43::Fp8E4M3Matrix w_up;             // [FFN, D]
    v43::Fp8E4M3Matrix w_down;           // [D, FFN]
    std::vector<float> rms_final_w;      // [D]
    v43::Fp8E4M3Matrix w_lm_head;        // [V, D]
};

struct VlmOutput {
    std::vector<float> logits;           // [V]
    int greedy_token = -1;
    int nucleus_token = -1;
};

struct VlmStageTimingsMs {
    double vision_stem_ms = 0.0;
    double cross_attn_ms = 0.0;
    double ffn_lm_head_ms = 0.0;
    double sampler_ms = 0.0;
    double total_ms = 0.0;
};

// ============================================================================
// Deterministic Weight Initialization
// ============================================================================

inline VlmWeights init_random_vlm_weights(const VlmConfig& cfg, uint32_t seed = 52001u) {
    std::mt19937 rng(seed);
    auto make_vec = [&](size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<float> v(n);
        for (float& x : v) x = d(rng);
        return v;
    };

    VlmWeights w;
    w.cfg = cfg;
    const int D = cfg.hidden_dim;
    const int KV_D = cfg.kv_dim();
    const int FFN = cfg.ffn_dim;
    const int V = cfg.vocab_size;

    // Stage 1: Vision stem
    w.vis_w_dw = make_vec(static_cast<size_t>(9) * cfg.img_c, -0.25f, 0.25f);
    auto dw_g = make_vec(static_cast<size_t>(cfg.img_c), 0.8f, 1.2f);
    auto dw_b = make_vec(static_cast<size_t>(cfg.img_c), -0.1f, 0.2f);
    auto dw_m = make_vec(static_cast<size_t>(cfg.img_c), -0.1f, 0.1f);
    auto dw_v = make_vec(static_cast<size_t>(cfg.img_c), 0.5f, 1.5f);
    w.vis_dw_bn = v50::fold_batchnorm(cfg.img_c, dw_g.data(), dw_b.data(), dw_m.data(), dw_v.data());

    const float pw_sc = 0.6f / std::sqrt(static_cast<float>(cfg.img_c));
    w.vis_w_pw_fp32 = make_vec(static_cast<size_t>(cfg.vis_c) * cfg.img_c, -pw_sc, pw_sc);
    w.vis_pw = v50::pack_pointwise_weights(cfg.vis_c, cfg.img_c, w.vis_w_pw_fp32.data());
    auto pw_g = make_vec(static_cast<size_t>(cfg.vis_c), 0.8f, 1.2f);
    auto pw_b = make_vec(static_cast<size_t>(cfg.vis_c), -0.1f, 0.2f);
    auto pw_m = make_vec(static_cast<size_t>(cfg.vis_c), -0.1f, 0.1f);
    auto pw_v = make_vec(static_cast<size_t>(cfg.vis_c), 0.5f, 1.5f);
    w.vis_pw_bn = v50::fold_batchnorm(cfg.vis_c, pw_g.data(), pw_b.data(), pw_m.data(), pw_v.data());

    // Stage 2: Cross-Attention weights (FP8 E4M3)
    w.rms_attn_w = make_vec(static_cast<size_t>(D), 0.85f, 1.15f);
    const float sc_d = 0.6f / std::sqrt(static_cast<float>(D));
    const float sc_vis = 0.6f / std::sqrt(static_cast<float>(cfg.vis_c));
    auto fq = make_vec(static_cast<size_t>(D) * D, -sc_d, sc_d);
    auto fk = make_vec(static_cast<size_t>(KV_D) * cfg.vis_c, -sc_vis, sc_vis);
    auto fv = make_vec(static_cast<size_t>(KV_D) * cfg.vis_c, -sc_vis, sc_vis);
    auto fo = make_vec(static_cast<size_t>(D) * D, -sc_d, sc_d);
    w.w_q     = v43::pack_fp8_e4m3_per_channel(D, D, fq.data());
    w.w_k_vis = v43::pack_fp8_e4m3_per_channel(KV_D, cfg.vis_c, fk.data());
    w.w_v_vis = v43::pack_fp8_e4m3_per_channel(KV_D, cfg.vis_c, fv.data());
    w.w_o     = v43::pack_fp8_e4m3_per_channel(D, D, fo.data());

    // Stage 3: SwiGLU FFN + LM-Head (FP8 E4M3)
    w.rms_ffn_w = make_vec(static_cast<size_t>(D), 0.85f, 1.15f);
    const float sc_ffn = 0.6f / std::sqrt(static_cast<float>(FFN));
    auto fg = make_vec(static_cast<size_t>(FFN) * D, -sc_d, sc_d);
    auto fu = make_vec(static_cast<size_t>(FFN) * D, -sc_d, sc_d);
    auto fd = make_vec(static_cast<size_t>(D) * FFN, -sc_ffn, sc_ffn);
    w.w_gate = v43::pack_fp8_e4m3_per_channel(FFN, D, fg.data());
    w.w_up   = v43::pack_fp8_e4m3_per_channel(FFN, D, fu.data());
    w.w_down = v43::pack_fp8_e4m3_per_channel(D, FFN, fd.data());

    w.rms_final_w = make_vec(static_cast<size_t>(D), 0.85f, 1.15f);
    auto flm = make_vec(static_cast<size_t>(V) * D, -sc_d, sc_d);
    w.w_lm_head = v43::pack_fp8_e4m3_per_channel(V, D, flm.data());

    return w;
}

// ============================================================================
// Internal Helpers: RMSNorm (AVX2 & FP64), Head Layout Transpose, Residual Add
// ============================================================================

namespace detail {

inline void rmsnorm_rows_fp64(int M, int D, const float* X, const float* W, float eps, float* Y) {
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* yr = Y + static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            const double v = static_cast<double>(xr[d]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
        for (int d = 0; d < D; ++d) {
            yr[d] = static_cast<float>(static_cast<double>(xr[d]) * inv * static_cast<double>(W[d]));
        }
    }
}

inline void rmsnorm_rows_avx2(int M, int D, const float* X, const float* W, float eps, float* Y) {
    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* yr = Y + static_cast<size_t>(m) * D;
        __m256 vss = _mm256_setzero_ps();
        int d = 0;
        for (; d + 8 <= D; d += 8) {
            const __m256 xv = _mm256_loadu_ps(xr + d);
            vss = _mm256_fmadd_ps(xv, xv, vss);
        }
        float ss = v43::hsum256_ps(vss);
        for (; d < D; ++d) ss += xr[d] * xr[d];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        const __m256 vinv = _mm256_set1_ps(inv);
        d = 0;
        for (; d + 8 <= D; d += 8) {
            const __m256 xv = _mm256_loadu_ps(xr + d);
            const __m256 wv = _mm256_loadu_ps(W + d);
            _mm256_storeu_ps(yr + d, _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
        }
        for (; d < D; ++d) yr[d] = xr[d] * inv * W[d];
    }
}

// Transpose [seq, H * HD] -> [H, seq, HD]
inline void seq_to_head_major(int seq, int H, int HD, const float* src, float* dst) {
    const int D = H * HD;
    for (int s = 0; s < seq; ++s) {
        const float* s_row = src + static_cast<size_t>(s) * D;
        for (int h = 0; h < H; ++h) {
            std::memcpy(
                dst + (static_cast<size_t>(h) * seq + s) * HD,
                s_row + static_cast<size_t>(h) * HD,
                static_cast<size_t>(HD) * sizeof(float)
            );
        }
    }
}

// Transpose [H, seq, HD] -> [seq, H * HD]
inline void head_to_seq_major(int seq, int H, int HD, const float* src, float* dst) {
    const int D = H * HD;
    for (int s = 0; s < seq; ++s) {
        float* d_row = dst + static_cast<size_t>(s) * D;
        for (int h = 0; h < H; ++h) {
            std::memcpy(
                d_row + static_cast<size_t>(h) * HD,
                src + (static_cast<size_t>(h) * seq + s) * HD,
                static_cast<size_t>(HD) * sizeof(float)
            );
        }
    }
}

inline void residual_add_avx2(size_t n, const float* a, const float* b, float* out) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) out[i] = a[i] + b[i];
}

} // namespace detail

// ============================================================================
// Exact End-to-End FP64 Reference Oracle (Vision -> CrossAttn -> SwiGLU -> Sampler)
// ============================================================================

inline VlmOutput vlm_forward_ref_fp64(
    const VlmWeights& w,
    int seq_q,
    const float* image_nhwc,   // [img_h, img_w, img_c]
    const float* lang_hidden,  // [seq_q, D]
    uint64_t sampler_seed = 0x52C0FFEEULL
) {
    const auto& c = w.cfg;
    const int N_vis = c.num_vis_tokens();
    const int D = c.hidden_dim;
    const int KV_D = c.kv_dim();
    const int FFN = c.ffn_dim;
    const int V = c.vocab_size;

    // Stage 1: Exact FP64 Vision Stem (v50 ref)
    std::vector<float> vis_tokens(static_cast<size_t>(N_vis) * c.vis_c);
    v50::ref_depthwise_separable_block_nhwc_fp64(
        c.img_h, c.img_w, c.img_c, c.vis_c, c.vis_stride, c.vis_pad,
        image_nhwc, w.vis_w_dw.data(), w.vis_dw_bn.scale.data(), w.vis_dw_bn.shift.data(),
        w.vis_w_pw_fp32.data(), w.vis_pw_bn.scale.data(), w.vis_pw_bn.shift.data(),
        true, vis_tokens.data()
    );

    // Stage 2: RMSNorm + FP8 Q/K/V Projections + Exact FP64 Cross-Attention (v51 ref) + O-Proj + Residual
    std::vector<float> x_norm(static_cast<size_t>(seq_q) * D);
    detail::rmsnorm_rows_fp64(seq_q, D, lang_hidden, w.rms_attn_w.data(), c.rms_eps, x_norm.data());

    std::vector<float> q_seq(static_cast<size_t>(seq_q) * D);
    std::vector<float> k_seq(static_cast<size_t>(N_vis) * KV_D);
    std::vector<float> v_seq(static_cast<size_t>(N_vis) * KV_D);
    v43::ref_fp8_e4m3_matmul_fp64(seq_q, w.w_q,     x_norm.data(),     q_seq.data());
    v43::ref_fp8_e4m3_matmul_fp64(N_vis, w.w_k_vis, vis_tokens.data(), k_seq.data());
    v43::ref_fp8_e4m3_matmul_fp64(N_vis, w.w_v_vis, vis_tokens.data(), v_seq.data());

    std::vector<float> q_hnd(static_cast<size_t>(c.num_heads) * seq_q * c.head_dim);
    std::vector<float> k_hnd(static_cast<size_t>(c.num_kv_heads) * N_vis * c.head_dim);
    std::vector<float> v_hnd(static_cast<size_t>(c.num_kv_heads) * N_vis * c.head_dim);
    std::vector<float> attn_hnd(static_cast<size_t>(c.num_heads) * seq_q * c.head_dim);
    detail::seq_to_head_major(seq_q, c.num_heads, c.head_dim, q_seq.data(), q_hnd.data());
    detail::seq_to_head_major(N_vis, c.num_kv_heads, c.head_dim, k_seq.data(), k_hnd.data());
    detail::seq_to_head_major(N_vis, c.num_kv_heads, c.head_dim, v_seq.data(), v_hnd.data());

    v51::ref_flash_cross_attn_fp64(
        c.num_heads, c.num_kv_heads, seq_q, N_vis, c.head_dim,
        q_hnd.data(), k_hnd.data(), v_hnd.data(), attn_hnd.data()
    );

    std::vector<float> attn_seq(static_cast<size_t>(seq_q) * D);
    detail::head_to_seq_major(seq_q, c.num_heads, c.head_dim, attn_hnd.data(), attn_seq.data());

    std::vector<float> o_proj(static_cast<size_t>(seq_q) * D);
    v43::ref_fp8_e4m3_matmul_fp64(seq_q, w.w_o, attn_seq.data(), o_proj.data());

    std::vector<float> h1(static_cast<size_t>(seq_q) * D);
    for (size_t i = 0; i < h1.size(); ++i) {
        h1[i] = static_cast<float>(static_cast<double>(lang_hidden[i]) + static_cast<double>(o_proj[i]));
    }

    // Stage 3: RMSNorm + Exact FP64 FP8 SwiGLU FFN + W_down + Residual + Final RMSNorm + LM-Head
    std::vector<float> h1_norm(static_cast<size_t>(seq_q) * D);
    detail::rmsnorm_rows_fp64(seq_q, D, h1.data(), w.rms_ffn_w.data(), c.rms_eps, h1_norm.data());

    std::vector<float> ffn_mid(static_cast<size_t>(seq_q) * FFN);
    v43::ref_fp8_e4m3_swiglu_fp64(seq_q, w.w_gate, w.w_up, h1_norm.data(), ffn_mid.data());

    std::vector<float> ffn_out(static_cast<size_t>(seq_q) * D);
    v43::ref_fp8_e4m3_matmul_fp64(seq_q, w.w_down, ffn_mid.data(), ffn_out.data());

    // Final token hidden state -> Final RMSNorm -> LM-Head
    std::vector<float> last_h(static_cast<size_t>(D));
    const size_t last_off = static_cast<size_t>(seq_q - 1) * D;
    for (int d = 0; d < D; ++d) {
        last_h[static_cast<size_t>(d)] = static_cast<float>(
            static_cast<double>(h1[last_off + d]) + static_cast<double>(ffn_out[last_off + d])
        );
    }
    std::vector<float> last_norm(static_cast<size_t>(D));
    detail::rmsnorm_rows_fp64(1, D, last_h.data(), w.rms_final_w.data(), c.rms_eps, last_norm.data());

    VlmOutput out;
    out.logits.resize(static_cast<size_t>(V));
    v43::ref_fp8_e4m3_matmul_fp64(1, w.w_lm_head, last_norm.data(), out.logits.data());

    // Stage 4: Exact FP64 Greedy + Top-K/Top-P Reference Sampler
    int best_id = 0;
    float best_val = out.logits[0];
    for (int i = 1; i < V; ++i) {
        if (out.logits[static_cast<size_t>(i)] > best_val) {
            best_val = out.logits[static_cast<size_t>(i)];
            best_id = i;
        }
    }
    out.greedy_token = best_id;

    std::vector<std::pair<int, double>> ref_probs;
    northstar::oracle::ref_topk_topp_probs_fp64(
        V, out.logits.data(), nullptr, 0, 1.0f, 0.8f, 40, 0.9f, ref_probs
    );
    uint64_t rng = sampler_seed;
    const double u = northstar::oracle::sampler_rng_uniform_f64(rng);
    double cdf = 0.0;
    out.nucleus_token = ref_probs.empty() ? best_id : ref_probs.back().first;
    for (const auto& kv : ref_probs) {
        cdf += kv.second;
        if (u <= cdf) {
            out.nucleus_token = kv.first;
            break;
        }
    }
    return out;
}

// ============================================================================
// Reusable Workspace for Zero-Allocation Hot-Path Execution
// ============================================================================

struct VlmWorkspace {
    std::vector<float> vis_tokens;
    std::vector<float> x_norm;
    std::vector<float> q_seq, k_seq, v_seq;
    std::vector<float> q_hnd, k_hnd, v_hnd, attn_hnd, attn_seq, o_proj;
    std::vector<float> h1, h1_norm, ffn_mid, ffn_out;
    std::vector<float> last_h, last_norm;

    void ensure(const VlmConfig& c, int seq_q) {
        const size_t N_vis = static_cast<size_t>(c.num_vis_tokens());
        const size_t D = static_cast<size_t>(c.hidden_dim);
        const size_t KV_D = static_cast<size_t>(c.kv_dim());
        const size_t FFN = static_cast<size_t>(c.ffn_dim);
        const size_t sq = static_cast<size_t>(seq_q);

        vis_tokens.resize(N_vis * static_cast<size_t>(c.vis_c));
        x_norm.resize(sq * D);
        q_seq.resize(sq * D);
        k_seq.resize(N_vis * KV_D);
        v_seq.resize(N_vis * KV_D);
        q_hnd.resize(static_cast<size_t>(c.num_heads) * sq * static_cast<size_t>(c.head_dim));
        k_hnd.resize(static_cast<size_t>(c.num_kv_heads) * N_vis * static_cast<size_t>(c.head_dim));
        v_hnd.resize(static_cast<size_t>(c.num_kv_heads) * N_vis * static_cast<size_t>(c.head_dim));
        attn_hnd.resize(static_cast<size_t>(c.num_heads) * sq * static_cast<size_t>(c.head_dim));
        attn_seq.resize(sq * D);
        o_proj.resize(sq * D);
        h1.resize(sq * D);
        h1_norm.resize(sq * D);
        ffn_mid.resize(sq * FFN);
        ffn_out.resize(sq * D);
        last_h.resize(D);
        last_norm.resize(D);
    }
};

// ============================================================================
// Flagship End-to-End AVX2+FMA+OpenMP Multimodal VLM/VLA Forward Pass
// ============================================================================

inline VlmOutput vlm_forward_avx2_omp(
    const VlmWeights& w,
    int seq_q,
    const float* image_nhwc,   // [img_h, img_w, img_c]
    const float* lang_hidden,  // [seq_q, D]
    VlmWorkspace& ws,
    uint64_t sampler_seed = 0x52C0FFEEULL,
    VlmStageTimingsMs* timings = nullptr
) {
    const auto& c = w.cfg;
    const int N_vis = c.num_vis_tokens();
    const int D = c.hidden_dim;
    const int V = c.vocab_size;

    ws.ensure(c, seq_q);

    auto now = []() { return std::chrono::steady_clock::now(); };
    auto to_ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const auto t0 = now();

    // Stage 1: v50 Direct 3x3 Depthwise-Separable Vision Stem
    v50::depthwise_separable_block_nhwc_avx2_omp(
        c.img_h, c.img_w, c.img_c, c.vis_stride, c.vis_pad,
        image_nhwc, w.vis_w_dw.data(), w.vis_dw_bn.scale.data(), w.vis_dw_bn.shift.data(),
        w.vis_pw, w.vis_pw_bn.scale.data(), w.vis_pw_bn.shift.data(),
        true, ws.vis_tokens.data()
    );
    const auto t1 = now();

    // Stage 2: RMSNorm + v43 FP8 Q/K/V Projections + v51 Fused Flash Cross-Attention + O-Proj + Residual
    detail::rmsnorm_rows_avx2(seq_q, D, lang_hidden, w.rms_attn_w.data(), c.rms_eps, ws.x_norm.data());
    v43::fp8_e4m3_matmul_avx2_omp(seq_q, w.w_q,     ws.x_norm.data(),     ws.q_seq.data());
    v43::fp8_e4m3_matmul_avx2_omp(N_vis, w.w_k_vis, ws.vis_tokens.data(), ws.k_seq.data());
    v43::fp8_e4m3_matmul_avx2_omp(N_vis, w.w_v_vis, ws.vis_tokens.data(), ws.v_seq.data());

    detail::seq_to_head_major(seq_q, c.num_heads, c.head_dim, ws.q_seq.data(), ws.q_hnd.data());
    detail::seq_to_head_major(N_vis, c.num_kv_heads, c.head_dim, ws.k_seq.data(), ws.k_hnd.data());
    detail::seq_to_head_major(N_vis, c.num_kv_heads, c.head_dim, ws.v_seq.data(), ws.v_hnd.data());

    v51::flash_cross_attn_avx2_omp(
        c.num_heads, c.num_kv_heads, seq_q, N_vis, c.head_dim,
        ws.q_hnd.data(), ws.k_hnd.data(), ws.v_hnd.data(), ws.attn_hnd.data()
    );

    detail::head_to_seq_major(seq_q, c.num_heads, c.head_dim, ws.attn_hnd.data(), ws.attn_seq.data());
    v43::fp8_e4m3_matmul_avx2_omp(seq_q, w.w_o, ws.attn_seq.data(), ws.o_proj.data());
    detail::residual_add_avx2(static_cast<size_t>(seq_q) * D, lang_hidden, ws.o_proj.data(), ws.h1.data());
    const auto t2 = now();

    // Stage 3: RMSNorm + v43 Per-Channel FP8 E4M3 Fused SwiGLU FFN + W_down + Final RMSNorm + LM-Head
    detail::rmsnorm_rows_avx2(seq_q, D, ws.h1.data(), w.rms_ffn_w.data(), c.rms_eps, ws.h1_norm.data());
    v43::fp8_e4m3_swiglu_avx2_omp(seq_q, w.w_gate, w.w_up, ws.h1_norm.data(), ws.ffn_mid.data());
    v43::fp8_e4m3_matmul_avx2_omp(seq_q, w.w_down, ws.ffn_mid.data(), ws.ffn_out.data());

    const size_t last_off = static_cast<size_t>(seq_q - 1) * D;
    detail::residual_add_avx2(
        static_cast<size_t>(D),
        ws.h1.data() + last_off,
        ws.ffn_out.data() + last_off,
        ws.last_h.data()
    );
    detail::rmsnorm_rows_avx2(1, D, ws.last_h.data(), w.rms_final_w.data(), c.rms_eps, ws.last_norm.data());

    VlmOutput out;
    out.logits.resize(static_cast<size_t>(V));
    v43::fp8_e4m3_matmul_avx2_omp(1, w.w_lm_head, ws.last_norm.data(), out.logits.data());
    const auto t3 = now();

    // Stage 4: v22 AVX2 Top-K/Top-P Sampler (greedy + nucleus)
    uint64_t rng_greedy = sampler_seed;
    out.greedy_token = v22::avx2_topk_topp_sampler_omp(
        V, out.logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_greedy
    );
    uint64_t rng_nuc = sampler_seed;
    out.nucleus_token = v22::avx2_topk_topp_sampler_omp(
        V, out.logits.data(), nullptr, 0, 1.0f, 0.8f, 40, 0.9f, rng_nuc
    );
    const auto t4 = now();

    if (timings) {
        timings->vision_stem_ms = to_ms(t0, t1);
        timings->cross_attn_ms  = to_ms(t1, t2);
        timings->ffn_lm_head_ms = to_ms(t2, t3);
        timings->sampler_ms     = to_ms(t3, t4);
        timings->total_ms       = to_ms(t0, t4);
    }
    return out;
}

} // namespace northstar::kernels::v52
