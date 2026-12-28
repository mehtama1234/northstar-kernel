#pragma once
// Exact FP64 unabsorbed reference oracle and FP32 unabsorbed naive baseline
// for NorthStar-Kernel v5.0 Track 1:
//   DeepSeek-V3 Multi-Head Latent Attention (MLA) Decode
//
// Tensor layouts (row-major):
//   Q:    [num_heads, head_dim]
//   c_KV: [seq_kv,    d_latent]              (compressed shared KV latent cache)
//   W_UK: [num_heads, head_dim, d_latent]    (K up-projection weights per head)
//   W_UV: [num_heads, head_dim, d_latent]    (V up-projection weights per head)
//   Out:  [num_heads, head_dim]
//
// Unabsorbed MLA mathematically reconstructs per-head K and V for every cached token t:
//   K[t, h] = c_KV[t] @ W_UK[h]^T   (dim head_dim)
//   V[t, h] = c_KV[t] @ W_UV[h]^T   (dim head_dim)
//   score[h, t] = (Q[h] . K[t, h]) / sqrt(head_dim)
//   p[h, :]     = softmax(score[h, :])
//   Out[h]      = sum_t p[h, t] * V[t, h]

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::oracle {

// Exact IEEE-754 FP64 dot product of two float[L] vectors (4-wide AVX2 FMA in double precision).
inline double dot_f32_to_fp64(const float* a, const float* b, int L) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int l = 0;
    for (; l + 8 <= L; l += 8) {
        __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(a + l));
        __m256d b0 = _mm256_cvtps_pd(_mm_loadu_ps(b + l));
        __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(a + l + 4));
        __m256d b1 = _mm256_cvtps_pd(_mm_loadu_ps(b + l + 4));
        acc0 = _mm256_fmadd_pd(a0, b0, acc0);
        acc1 = _mm256_fmadd_pd(a1, b1, acc1);
    }
    __m256d acc = _mm256_add_pd(acc0, acc1);
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, acc);
    double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; l < L; ++l) {
        sum += static_cast<double>(a[l]) * static_cast<double>(b[l]);
    }
    return sum;
}

// Exact FP64-accumulated unabsorbed reference for MLA Decode (seq_q = 1).
// Explicitly reconstructs K[t, h] = c_KV[t] @ W_UK[h]^T and V[t, h] = c_KV[t] @ W_UV[h]^T
// in double precision for every cached token t in [0..seq_kv-1].
inline void ref_mla_decode_fp64(
    int seq_kv,
    int num_heads,
    int head_dim,
    int d_latent,
    const float* Q,
    const float* c_KV,
    const float* W_UK,
    const float* W_UV,
    float* Out
) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const size_t w_head_stride = static_cast<size_t>(head_dim) * static_cast<size_t>(d_latent);

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < num_heads; ++h) {
        const float* q_h = Q + static_cast<size_t>(h) * head_dim;
        const float* w_uk_h = W_UK + static_cast<size_t>(h) * w_head_stride;
        const float* w_uv_h = W_UV + static_cast<size_t>(h) * w_head_stride;
        float* out_h = Out + static_cast<size_t>(h) * head_dim;

        std::vector<double> scores(static_cast<size_t>(seq_kv));
        std::vector<double> o_acc(static_cast<size_t>(head_dim), 0.0);

        // Pass 1: Reconstruct K[t, h] = c_KV[t] @ W_UK[h]^T and compute Q[h] . K[t, h] * scale
        double max_s = -std::numeric_limits<double>::infinity();
        for (int t = 0; t < seq_kv; ++t) {
            const float* c_t = c_KV + static_cast<size_t>(t) * d_latent;
            double qk = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                const float* w_row = w_uk_h + static_cast<size_t>(d) * d_latent;
                const double kd = dot_f32_to_fp64(c_t, w_row, d_latent);
                qk += static_cast<double>(q_h[d]) * kd;
            }
            const double s = qk * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        // Pass 2: Exact FP64 softmax
        double sum_exp = 0.0;
        for (int t = 0; t < seq_kv; ++t) {
            const double e = std::exp(scores[t] - max_s);
            scores[t] = e;
            sum_exp += e;
        }
        const double inv_sum = 1.0 / sum_exp;

        // Pass 3: Reconstruct V[t, h] = c_KV[t] @ W_UV[h]^T and accumulate p[t] * V[t, h]
        for (int t = 0; t < seq_kv; ++t) {
            const double p = scores[t] * inv_sum;
            const float* c_t = c_KV + static_cast<size_t>(t) * d_latent;
            for (int d = 0; d < head_dim; ++d) {
                const float* w_row = w_uv_h + static_cast<size_t>(d) * d_latent;
                const double vd = dot_f32_to_fp64(c_t, w_row, d_latent);
                o_acc[d] += p * vd;
            }
        }

        for (int d = 0; d < head_dim; ++d) {
            out_h[d] = static_cast<float>(o_acc[d]);
        }
    }
}

// FP32 unabsorbed naive baseline for MLA Decode (OpenMP across heads).
// Explicitly reconstructs K[t, h] = c_KV[t] @ W_UK[h]^T and V[t, h] = c_KV[t] @ W_UV[h]^T
// on the fly for every cached token t during decode (O(seq_kv * num_heads * head_dim * d_latent)).
inline void baseline_mla_unabsorbed_fp32(
    int seq_kv,
    int num_heads,
    int head_dim,
    int d_latent,
    const float* __restrict Q,
    const float* __restrict c_KV,
    const float* __restrict W_UK,
    const float* __restrict W_UV,
    float* __restrict Out
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t w_head_stride = static_cast<size_t>(head_dim) * static_cast<size_t>(d_latent);

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < num_heads; ++h) {
        const float* q_h = Q + static_cast<size_t>(h) * head_dim;
        const float* w_uk_h = W_UK + static_cast<size_t>(h) * w_head_stride;
        const float* w_uv_h = W_UV + static_cast<size_t>(h) * w_head_stride;
        float* out_h = Out + static_cast<size_t>(h) * head_dim;

        std::vector<float> scores(static_cast<size_t>(seq_kv));
        std::vector<float> o_acc(static_cast<size_t>(head_dim), 0.0f);

        // Pass 1: Reconstruct K[t, h] on the fly and compute scores[t]
        float max_s = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < seq_kv; ++t) {
            const float* c_t = c_KV + static_cast<size_t>(t) * d_latent;
            float qk = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                const float* w_row = w_uk_h + static_cast<size_t>(d) * d_latent;
                float kd = 0.0f;
                for (int l = 0; l < d_latent; ++l) {
                    kd += c_t[l] * w_row[l];
                }
                qk += q_h[d] * kd;
            }
            const float s = qk * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        // Pass 2: Softmax
        float sum_exp = 0.0f;
        for (int t = 0; t < seq_kv; ++t) {
            const float e = std::exp(scores[t] - max_s);
            scores[t] = e;
            sum_exp += e;
        }
        const float inv_sum = 1.0f / sum_exp;

        // Pass 3: Reconstruct V[t, h] on the fly and accumulate p[t] * V[t, h]
        for (int t = 0; t < seq_kv; ++t) {
            const float p = scores[t] * inv_sum;
            const float* c_t = c_KV + static_cast<size_t>(t) * d_latent;
            for (int d = 0; d < head_dim; ++d) {
                const float* w_row = w_uv_h + static_cast<size_t>(d) * d_latent;
                float vd = 0.0f;
                for (int l = 0; l < d_latent; ++l) {
                    vd += c_t[l] * w_row[l];
                }
                o_acc[d] += p * vd;
            }
        }

        for (int d = 0; d < head_dim; ++d) {
            out_h[d] = o_acc[d];
        }
    }
}

} // namespace northstar::oracle
