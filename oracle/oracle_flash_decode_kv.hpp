#pragma once
// Frozen FP64 Reference Oracle for NorthStar-Kernel v22.0.0:
//   1. v55: Split-K Flash-Decoding Long-Context GQA (exact FP64 softmax + scalar FP32 baseline)
//   2. v56: Fused RMSNorm + Half-Split RoPE + Per-Head INT8 Symmetric KV-Cache Quantize & Append
//
// FROZEN CONTRACT: SHA-256 locked in oracle/ORACLE_V22.sha256.
// Never modify this file after freezing without re-auditing all downstream kernels.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace northstar::oracle::v22 {

// ============================================================================
// 1. Exact FP64 Reference: Long-Context GQA Decode Attention (batch=1)
//    Q: [H, HD], K: [KVH, L_kv, HD], V: [KVH, L_kv, HD], O: [H, HD]
// ============================================================================
inline void ref_flash_decode_gqa_fp64(
    int H, int KVH, int L_kv, int HD,
    const float* Q,
    const float* K,
    const float* V,
    float* O
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv <= 0 || HD <= 0) {
        return;
    }
    const int gqa_ratio = H / KVH;
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    std::vector<double> scores(static_cast<size_t>(L_kv));
    std::vector<double> out_acc(static_cast<size_t>(HD));

    for (int h = 0; h < H; ++h) {
        const int kvh = h / gqa_ratio;
        const float* q_h = Q + static_cast<size_t>(h) * HD;
        const float* k_h = K + static_cast<size_t>(kvh) * L_kv * HD;
        const float* v_h = V + static_cast<size_t>(kvh) * L_kv * HD;

        double max_s = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < L_kv; ++j) {
            const float* kj = k_h + static_cast<size_t>(j) * HD;
            double dot = 0.0;
            for (int d = 0; d < HD; ++d) {
                dot += static_cast<double>(q_h[d]) * static_cast<double>(kj[d]);
            }
            const double s = dot * scale;
            scores[static_cast<size_t>(j)] = s;
            if (s > max_s) max_s = s;
        }

        double denom = 0.0;
        for (int j = 0; j < L_kv; ++j) {
            const double w = std::exp(scores[static_cast<size_t>(j)] - max_s);
            scores[static_cast<size_t>(j)] = w;
            denom += w;
        }

        std::fill(out_acc.begin(), out_acc.end(), 0.0);
        for (int j = 0; j < L_kv; ++j) {
            const double w = scores[static_cast<size_t>(j)];
            const float* vj = v_h + static_cast<size_t>(j) * HD;
            for (int d = 0; d < HD; ++d) {
                out_acc[static_cast<size_t>(d)] += w * static_cast<double>(vj[d]);
            }
        }

        const double inv_denom = (denom > 0.0) ? (1.0 / denom) : 0.0;
        float* o_h = O + static_cast<size_t>(h) * HD;
        for (int d = 0; d < HD; ++d) {
            o_h[d] = static_cast<float>(out_acc[static_cast<size_t>(d)] * inv_denom);
        }
    }
}

// ============================================================================
// Naive single-pass non-split scalar FP32 baseline for v55 benchmarking
// ============================================================================
inline void ref_flash_decode_gqa_scalar_fp32(
    int H, int KVH, int L_kv, int HD,
    const float* Q,
    const float* K,
    const float* V,
    float* O
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv <= 0 || HD <= 0) {
        return;
    }
    const int gqa_ratio = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<float> scores(static_cast<size_t>(L_kv));

    for (int h = 0; h < H; ++h) {
        const int kvh = h / gqa_ratio;
        const float* q_h = Q + static_cast<size_t>(h) * HD;
        const float* k_h = K + static_cast<size_t>(kvh) * L_kv * HD;
        const float* v_h = V + static_cast<size_t>(kvh) * L_kv * HD;
        float* o_h = O + static_cast<size_t>(h) * HD;

        float max_s = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < L_kv; ++j) {
            const float* kj = k_h + static_cast<size_t>(j) * HD;
            float dot = 0.0f;
            for (int d = 0; d < HD; ++d) {
                dot += q_h[d] * kj[d];
            }
            const float s = dot * scale;
            scores[static_cast<size_t>(j)] = s;
            if (s > max_s) max_s = s;
        }

        float denom = 0.0f;
        for (int j = 0; j < L_kv; ++j) {
            const float w = std::exp(scores[static_cast<size_t>(j)] - max_s);
            scores[static_cast<size_t>(j)] = w;
            denom += w;
        }

        for (int d = 0; d < HD; ++d) o_h[d] = 0.0f;
        for (int j = 0; j < L_kv; ++j) {
            const float w = scores[static_cast<size_t>(j)];
            const float* vj = v_h + static_cast<size_t>(j) * HD;
            for (int d = 0; d < HD; ++d) {
                o_h[d] += w * vj[d];
            }
        }

        const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int d = 0; d < HD; ++d) {
            o_h[d] *= inv_denom;
        }
    }
}

// ============================================================================
// 2. Exact FP64 Reference: Fused RMSNorm + Half-Split RoPE + Per-Head INT8
//    Symmetric KV-Cache Quantize & Append
//
//    Inputs:
//      X_q:       [M, H * HD]     (FP32)
//      X_k:       [M, KVH * HD]   (FP32)
//      X_v:       [M, KVH * HD]   (FP32)
//      W_q:       [H * HD]        (FP32 RMSNorm weight for Q)
//      W_k:       [KVH * HD]      (FP32 RMSNorm weight for K)
//      cos_table: [M, HD / 2]     (FP32 precomputed cos for positions [pos..pos+M-1])
//      sin_table: [M, HD / 2]     (FP32 precomputed sin for positions [pos..pos+M-1])
//      eps:       RMSNorm epsilon (e.g. 1e-5f)
//      cache_pos: Starting token slot in KV cache
//      max_seq:   KV cache capacity (stride per KV head)
//
//    Outputs:
//      Q_out:       [M, H * HD]               (FP32 RMSNorm + RoPE Q)
//      K_out_fp32:  [M, KVH * HD] (optional, nullable; exact FP32 RMSNorm + RoPE K)
//      K_cache_i8:  [KVH, max_seq, HD]        (INT8 symmetric quantized K appended at [cache_pos..cache_pos+M-1])
//      K_scales:    [KVH, max_seq]            (FP32 absmax / 127.0f scale per head/token)
//      V_cache_i8:  [KVH, max_seq, HD]        (INT8 symmetric quantized V appended at [cache_pos..cache_pos+M-1])
//      V_scales:    [KVH, max_seq]            (FP32 absmax / 127.0f scale per head/token)
// ============================================================================
inline void build_rope_cos_sin_fp64(
    int M, int HD, int pos_offset, double theta,
    float* cos_table, float* sin_table
) {
    const int half = HD / 2;
    for (int m = 0; m < M; ++m) {
        const double pos = static_cast<double>(pos_offset + m);
        for (int i = 0; i < half; ++i) {
            const double inv_freq = 1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / static_cast<double>(HD));
            const double angle = pos * inv_freq;
            cos_table[static_cast<size_t>(m) * half + i] = static_cast<float>(std::cos(angle));
            sin_table[static_cast<size_t>(m) * half + i] = static_cast<float>(std::sin(angle));
        }
    }
}

inline int8_t quantize_sym_i8_fp64(double val, double inv_scale) {
    const double q = std::nearbyint(val * inv_scale);
    const double clamped = std::max(-127.0, std::min(127.0, q));
    return static_cast<int8_t>(clamped);
}

inline void ref_fused_rope_kv8_append_fp64(
    int M, int H, int KVH, int HD,
    const float* X_q,
    const float* X_k,
    const float* X_v,
    const float* W_q,
    const float* W_k,
    const float* cos_table,
    const float* sin_table,
    float eps,
    int cache_pos,
    int max_seq,
    float* Q_out,
    float* K_out_fp32,
    int8_t* K_cache_i8,
    float* K_scales,
    int8_t* V_cache_i8,
    float* V_scales
) {
    if (M <= 0 || H <= 0 || KVH <= 0 || HD <= 0 || (HD % 2) != 0 ||
        cache_pos < 0 || cache_pos + M > max_seq) {
        return;
    }
    const int D = H * HD;
    const int D_kv = KVH * HD;
    const int half = HD / 2;

    std::vector<double> norm_q(static_cast<size_t>(D));
    std::vector<double> norm_k(static_cast<size_t>(D_kv));
    std::vector<double> k_rot(static_cast<size_t>(HD));

    for (int m = 0; m < M; ++m) {
        const float* xq = X_q + static_cast<size_t>(m) * D;
        const float* xk = X_k + static_cast<size_t>(m) * D_kv;
        const float* xv = X_v + static_cast<size_t>(m) * D_kv;
        const float* cs = cos_table + static_cast<size_t>(m) * half;
        const float* sn = sin_table + static_cast<size_t>(m) * half;
        float* qo = Q_out + static_cast<size_t>(m) * D;
        float* ko = K_out_fp32 ? (K_out_fp32 + static_cast<size_t>(m) * D_kv) : nullptr;

        // 1) Exact FP64 RMSNorm for Q
        double ss_q = 0.0;
        for (int d = 0; d < D; ++d) {
            const double v = static_cast<double>(xq[d]);
            ss_q += v * v;
        }
        const double inv_rms_q = 1.0 / std::sqrt(ss_q / static_cast<double>(D) + static_cast<double>(eps));
        for (int d = 0; d < D; ++d) {
            norm_q[static_cast<size_t>(d)] = static_cast<double>(xq[d]) * inv_rms_q * static_cast<double>(W_q[d]);
        }

        // Half-split RoPE for Q
        for (int h = 0; h < H; ++h) {
            const size_t base = static_cast<size_t>(h) * HD;
            for (int i = 0; i < half; ++i) {
                const double x0 = norm_q[base + i];
                const double x1 = norm_q[base + i + half];
                const double c = static_cast<double>(cs[i]);
                const double s = static_cast<double>(sn[i]);
                qo[base + i]        = static_cast<float>(x0 * c - x1 * s);
                qo[base + i + half] = static_cast<float>(x0 * s + x1 * c);
            }
        }

        // 2) Exact FP64 RMSNorm for K
        double ss_k = 0.0;
        for (int d = 0; d < D_kv; ++d) {
            const double v = static_cast<double>(xk[d]);
            ss_k += v * v;
        }
        const double inv_rms_k = 1.0 / std::sqrt(ss_k / static_cast<double>(D_kv) + static_cast<double>(eps));
        for (int d = 0; d < D_kv; ++d) {
            norm_k[static_cast<size_t>(d)] = static_cast<double>(xk[d]) * inv_rms_k * static_cast<double>(W_k[d]);
        }

        // Half-split RoPE + Per-Head INT8 Symmetric Quantize & Append for K and V
        const int slot = cache_pos + m;
        for (int kvh = 0; kvh < KVH; ++kvh) {
            const size_t base = static_cast<size_t>(kvh) * HD;
            double absmax_k = 0.0;
            for (int i = 0; i < half; ++i) {
                const double x0 = norm_k[base + i];
                const double x1 = norm_k[base + i + half];
                const double c = static_cast<double>(cs[i]);
                const double s = static_cast<double>(sn[i]);
                const double r0 = x0 * c - x1 * s;
                const double r1 = x0 * s + x1 * c;
                k_rot[static_cast<size_t>(i)] = r0;
                k_rot[static_cast<size_t>(i + half)] = r1;
                if (std::abs(r0) > absmax_k) absmax_k = std::abs(r0);
                if (std::abs(r1) > absmax_k) absmax_k = std::abs(r1);
                if (ko) {
                    ko[base + i] = static_cast<float>(r0);
                    ko[base + i + half] = static_cast<float>(r1);
                }
            }
            const double scale_k = (absmax_k > 0.0) ? (absmax_k / 127.0) : 1.0;
            const double inv_scale_k = (absmax_k > 0.0) ? (127.0 / absmax_k) : 0.0;
            const size_t kv_idx = static_cast<size_t>(kvh) * max_seq + slot;
            K_scales[kv_idx] = static_cast<float>(scale_k);
            int8_t* k_dst = K_cache_i8 + kv_idx * HD;
            for (int d = 0; d < HD; ++d) {
                k_dst[d] = quantize_sym_i8_fp64(k_rot[static_cast<size_t>(d)], inv_scale_k);
            }

            // V per-head symmetric INT8 quantize & append
            double absmax_v = 0.0;
            for (int d = 0; d < HD; ++d) {
                const double v = std::abs(static_cast<double>(xv[base + d]));
                if (v > absmax_v) absmax_v = v;
            }
            const double scale_v = (absmax_v > 0.0) ? (absmax_v / 127.0) : 1.0;
            const double inv_scale_v = (absmax_v > 0.0) ? (127.0 / absmax_v) : 0.0;
            V_scales[kv_idx] = static_cast<float>(scale_v);
            int8_t* v_dst = V_cache_i8 + kv_idx * HD;
            for (int d = 0; d < HD; ++d) {
                v_dst[d] = quantize_sym_i8_fp64(static_cast<double>(xv[base + d]), inv_scale_v);
            }
        }
    }
}

// ============================================================================
// Unfused 3-pass scalar FP32 baseline for v56 benchmarking
//   Pass 1: RMSNorm -> intermediate buffers
//   Pass 2: RoPE -> Q_out & intermediate K_rot buffer
//   Pass 3: Per-head absmax + INT8 symmetric quantize & append to KV cache
// ============================================================================
inline void ref_unfused_rope_kv8_scalar_fp32(
    int M, int H, int KVH, int HD,
    const float* X_q,
    const float* X_k,
    const float* X_v,
    const float* W_q,
    const float* W_k,
    const float* cos_table,
    const float* sin_table,
    float eps,
    int cache_pos,
    int max_seq,
    float* Q_out,
    int8_t* K_cache_i8,
    float* K_scales,
    int8_t* V_cache_i8,
    float* V_scales
) {
    if (M <= 0 || H <= 0 || KVH <= 0 || HD <= 0 || (HD % 2) != 0 ||
        cache_pos < 0 || cache_pos + M > max_seq) {
        return;
    }
    const int D = H * HD;
    const int D_kv = KVH * HD;
    const int half = HD / 2;

    std::vector<float> q_norm(static_cast<size_t>(M) * D);
    std::vector<float> k_norm(static_cast<size_t>(M) * D_kv);
    std::vector<float> k_rot(static_cast<size_t>(M) * D_kv);

    // Pass 1: RMSNorm
    for (int m = 0; m < M; ++m) {
        const float* xq = X_q + static_cast<size_t>(m) * D;
        float* qn = q_norm.data() + static_cast<size_t>(m) * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += xq[d] * xq[d];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        for (int d = 0; d < D; ++d) qn[d] = xq[d] * inv * W_q[d];

        const float* xk = X_k + static_cast<size_t>(m) * D_kv;
        float* kn = k_norm.data() + static_cast<size_t>(m) * D_kv;
        float ssk = 0.0f;
        for (int d = 0; d < D_kv; ++d) ssk += xk[d] * xk[d];
        const float invk = 1.0f / std::sqrt(ssk / static_cast<float>(D_kv) + eps);
        for (int d = 0; d < D_kv; ++d) kn[d] = xk[d] * invk * W_k[d];
    }

    // Pass 2: RoPE
    for (int m = 0; m < M; ++m) {
        const float* cs = cos_table + static_cast<size_t>(m) * half;
        const float* sn = sin_table + static_cast<size_t>(m) * half;
        const float* qn = q_norm.data() + static_cast<size_t>(m) * D;
        float* qo = Q_out + static_cast<size_t>(m) * D;
        for (int h = 0; h < H; ++h) {
            const size_t base = static_cast<size_t>(h) * HD;
            for (int i = 0; i < half; ++i) {
                const float x0 = qn[base + i];
                const float x1 = qn[base + i + half];
                qo[base + i]        = x0 * cs[i] - x1 * sn[i];
                qo[base + i + half] = x0 * sn[i] + x1 * cs[i];
            }
        }
        const float* kn = k_norm.data() + static_cast<size_t>(m) * D_kv;
        float* kr = k_rot.data() + static_cast<size_t>(m) * D_kv;
        for (int kvh = 0; kvh < KVH; ++kvh) {
            const size_t base = static_cast<size_t>(kvh) * HD;
            for (int i = 0; i < half; ++i) {
                const float x0 = kn[base + i];
                const float x1 = kn[base + i + half];
                kr[base + i]        = x0 * cs[i] - x1 * sn[i];
                kr[base + i + half] = x0 * sn[i] + x1 * cs[i];
            }
        }
    }

    // Pass 3: Per-head INT8 Quantize & Append
    for (int m = 0; m < M; ++m) {
        const float* kr = k_rot.data() + static_cast<size_t>(m) * D_kv;
        const float* xv = X_v + static_cast<size_t>(m) * D_kv;
        const int slot = cache_pos + m;
        for (int kvh = 0; kvh < KVH; ++kvh) {
            const size_t base = static_cast<size_t>(kvh) * HD;
            const size_t kv_idx = static_cast<size_t>(kvh) * max_seq + slot;

            float am_k = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float a = std::fabs(kr[base + d]);
                if (a > am_k) am_k = a;
            }
            const float sc_k = (am_k > 0.0f) ? (am_k / 127.0f) : 1.0f;
            const float isc_k = (am_k > 0.0f) ? (127.0f / am_k) : 0.0f;
            K_scales[kv_idx] = sc_k;
            int8_t* k_dst = K_cache_i8 + kv_idx * HD;
            for (int d = 0; d < HD; ++d) {
                const float q = std::nearbyint(kr[base + d] * isc_k);
                k_dst[d] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, q)));
            }

            float am_v = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float a = std::fabs(xv[base + d]);
                if (a > am_v) am_v = a;
            }
            const float sc_v = (am_v > 0.0f) ? (am_v / 127.0f) : 1.0f;
            const float isc_v = (am_v > 0.0f) ? (127.0f / am_v) : 0.0f;
            V_scales[kv_idx] = sc_v;
            int8_t* v_dst = V_cache_i8 + kv_idx * HD;
            for (int d = 0; d < HD; ++d) {
                const float q = std::nearbyint(xv[base + d] * isc_v);
                v_dst[d] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, q)));
            }
        }
    }
}

} // namespace northstar::oracle::v22
