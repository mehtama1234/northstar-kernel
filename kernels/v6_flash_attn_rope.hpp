#pragma once
// v6_flash_attn_rope: AVX2 + FMA + OpenMP kernels for:
//   1) rope_avx2_omp: Llama-3 style half-rotated Rotary Position Embeddings
//   2) flash_gqa_attn_avx2_omp: Single-pass Online-Softmax FlashAttention for GQA
//      - Never materializes the [seq_q, seq_kv] score matrix in RAM
//      - Tiles over KV blocks of size Bc = 64 in L1 cache
//      - Fused GQA multi-head K/V reuse in decode (loads K/V once per group_size query heads)
//      - Br = 4 Q-row tiling in prefill (loads K/V once per 4 query positions)
//      - Zero heap allocations on hot path for head_dim <= 256
//      - Uses fast-accurate v1::avx2_exp_ps with safe underflow clamping
//
// Tensor layouts (head-major / HND):
//   Q:   [num_heads,    seq_q,  head_dim]
//   K:   [num_kv_heads, seq_kv, head_dim]
//   V:   [num_kv_heads, seq_kv, head_dim]
//   Out: [num_heads,    seq_q,  head_dim]
//   X (RoPE): [num_heads, seq_len, head_dim]

#include "v1_avx2_basic.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v6 {

constexpr int FLASH_BC = 64;
constexpr int FLASH_BR = 4;

// Safe wrapper around v1::avx2_exp_ps for non-positive softmax inputs (s - m <= 0).
// Clamps inputs < -87.0f so fx never reaches -127 (avoiding exponent bit underflow to -inf),
// and zeroes lanes where x < -87.0f.
inline __m256 avx2_exp_softmax_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.0f);
    const __m256 mask = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
    __m256 xc = _mm256_max_ps(x, lo);
    __m256 e = northstar::kernels::v1::avx2_exp_ps(xc);
    return _mm256_and_ps(e, mask);
}

// Fast AVX2+FMA dot product of two contiguous float[D] vectors (4-way unrolled).
inline float dot_avx2(const float* __restrict a, const float* __restrict b, int D) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 32 <= D; d += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 0),  _mm256_loadu_ps(b + d + 0),  acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8),  _mm256_loadu_ps(b + d + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16), _mm256_loadu_ps(b + d + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24), _mm256_loadu_ps(b + d + 24), acc3);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; d + 8 <= D; d += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    }
    float sum = northstar::kernels::v1::hsum256_ps(acc);
    for (; d < D; ++d) sum += a[d] * b[d];
    return sum;
}

// Fused 3-query x 1-key dot product: loads k once, computes q0·k, q1·k, q2·k.
inline void dot3q_1k_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict q2,
    const float* __restrict k,
    int D,
    float& out0, float& out1, float& out2
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps();
    __m256 b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        __m256 kv0 = _mm256_loadu_ps(k + d);
        __m256 kv1 = _mm256_loadu_ps(k + d + 8);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d),     kv0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8), kv1, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d),     kv0, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 8), kv1, b1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d),     kv0, a2);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d + 8), kv1, b2);
    }
    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    a2 = _mm256_add_ps(a2, b2);
    for (; d + 8 <= D; d += 8) {
        __m256 kv = _mm256_loadu_ps(k + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, a2);
    }
    out0 = northstar::kernels::v1::hsum256_ps(a0);
    out1 = northstar::kernels::v1::hsum256_ps(a1);
    out2 = northstar::kernels::v1::hsum256_ps(a2);
    for (; d < D; ++d) {
        float kd = k[d];
        out0 += q0[d] * kd;
        out1 += q1[d] * kd;
        out2 += q2[d] * kd;
    }
}

// Fused 4-query x 1-key dot product: loads k once, computes q0·k .. q3·k.
inline void dot4q_1k_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict q2,
    const float* __restrict q3,
    const float* __restrict k,
    int D,
    float& out0, float& out1, float& out2, float& out3
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 kv = _mm256_loadu_ps(k + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, a3);
    }
    out0 = northstar::kernels::v1::hsum256_ps(a0);
    out1 = northstar::kernels::v1::hsum256_ps(a1);
    out2 = northstar::kernels::v1::hsum256_ps(a2);
    out3 = northstar::kernels::v1::hsum256_ps(a3);
    for (; d < D; ++d) {
        float kd = k[d];
        out0 += q0[d] * kd;
        out1 += q1[d] * kd;
        out2 += q2[d] * kd;
        out3 += q3[d] * kd;
    }
}

// 4-way K-row dot product: computes q·k0, q·k1, q·k2, q·k3 loading q once.
inline void dot4_avx2(
    const float* __restrict q,
    const float* __restrict k0,
    const float* __restrict k1,
    const float* __restrict k2,
    const float* __restrict k3,
    int D,
    float& out0, float& out1, float& out2, float& out3
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 qv = _mm256_loadu_ps(q + d);
        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
        a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
        a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
        a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
    }
    out0 = northstar::kernels::v1::hsum256_ps(a0);
    out1 = northstar::kernels::v1::hsum256_ps(a1);
    out2 = northstar::kernels::v1::hsum256_ps(a2);
    out3 = northstar::kernels::v1::hsum256_ps(a3);
    for (; d < D; ++d) {
        float qd = q[d];
        out0 += qd * k0[d];
        out1 += qd * k1[d];
        out2 += qd * k2[d];
        out3 += qd * k3[d];
    }
}

// Fused 3-head PV accumulation: loads V_blk[j, d..d+15] ONCE and FMAs into acc0, acc1, acc2.
inline void accum_pv_3q_avx2(
    float* __restrict acc0,
    float* __restrict acc1,
    float* __restrict acc2,
    const float* __restrict p0,
    const float* __restrict p1,
    const float* __restrict p2,
    const float* __restrict V_blk,
    int blk_len, int D
) {
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        __m256 a00 = _mm256_loadu_ps(acc0 + d),     a01 = _mm256_loadu_ps(acc0 + d + 8);
        __m256 a10 = _mm256_loadu_ps(acc1 + d),     a11 = _mm256_loadu_ps(acc1 + d + 8);
        __m256 a20 = _mm256_loadu_ps(acc2 + d),     a21 = _mm256_loadu_ps(acc2 + d + 8);
        for (int j = 0; j < blk_len; ++j) {
            const float* vj = V_blk + static_cast<size_t>(j) * D + d;
            __m256 v0 = _mm256_loadu_ps(vj);
            __m256 v1 = _mm256_loadu_ps(vj + 8);
            __m256 w0 = _mm256_set1_ps(p0[j]);
            __m256 w1 = _mm256_set1_ps(p1[j]);
            __m256 w2 = _mm256_set1_ps(p2[j]);
            a00 = _mm256_fmadd_ps(w0, v0, a00);
            a01 = _mm256_fmadd_ps(w0, v1, a01);
            a10 = _mm256_fmadd_ps(w1, v0, a10);
            a11 = _mm256_fmadd_ps(w1, v1, a11);
            a20 = _mm256_fmadd_ps(w2, v0, a20);
            a21 = _mm256_fmadd_ps(w2, v1, a21);
        }
        _mm256_storeu_ps(acc0 + d, a00); _mm256_storeu_ps(acc0 + d + 8, a01);
        _mm256_storeu_ps(acc1 + d, a10); _mm256_storeu_ps(acc1 + d + 8, a11);
        _mm256_storeu_ps(acc2 + d, a20); _mm256_storeu_ps(acc2 + d + 8, a21);
    }
    for (; d < D; ++d) {
        float o0 = acc0[d], o1 = acc1[d], o2 = acc2[d];
        for (int j = 0; j < blk_len; ++j) {
            float vd = V_blk[static_cast<size_t>(j) * D + d];
            o0 += p0[j] * vd;
            o1 += p1[j] * vd;
            o2 += p2[j] * vd;
        }
        acc0[d] = o0; acc1[d] = o1; acc2[d] = o2;
    }
}

// Fused 4-query PV accumulation: loads V_blk[j, d..d+15] ONCE and FMAs into acc0..acc3.
inline void accum_pv_4q_avx2(
    float* __restrict acc0,
    float* __restrict acc1,
    float* __restrict acc2,
    float* __restrict acc3,
    const float* __restrict p0,
    const float* __restrict p1,
    const float* __restrict p2,
    const float* __restrict p3,
    const float* __restrict V_blk,
    int blk_len, int D
) {
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        __m256 a00 = _mm256_loadu_ps(acc0 + d), a01 = _mm256_loadu_ps(acc0 + d + 8);
        __m256 a10 = _mm256_loadu_ps(acc1 + d), a11 = _mm256_loadu_ps(acc1 + d + 8);
        __m256 a20 = _mm256_loadu_ps(acc2 + d), a21 = _mm256_loadu_ps(acc2 + d + 8);
        __m256 a30 = _mm256_loadu_ps(acc3 + d), a31 = _mm256_loadu_ps(acc3 + d + 8);
        for (int j = 0; j < blk_len; ++j) {
            const float* vj = V_blk + static_cast<size_t>(j) * D + d;
            __m256 v0 = _mm256_loadu_ps(vj);
            __m256 v1 = _mm256_loadu_ps(vj + 8);
            __m256 w0 = _mm256_set1_ps(p0[j]);
            __m256 w1 = _mm256_set1_ps(p1[j]);
            __m256 w2 = _mm256_set1_ps(p2[j]);
            __m256 w3 = _mm256_set1_ps(p3[j]);
            a00 = _mm256_fmadd_ps(w0, v0, a00); a01 = _mm256_fmadd_ps(w0, v1, a01);
            a10 = _mm256_fmadd_ps(w1, v0, a10); a11 = _mm256_fmadd_ps(w1, v1, a11);
            a20 = _mm256_fmadd_ps(w2, v0, a20); a21 = _mm256_fmadd_ps(w2, v1, a21);
            a30 = _mm256_fmadd_ps(w3, v0, a30); a31 = _mm256_fmadd_ps(w3, v1, a31);
        }
        _mm256_storeu_ps(acc0 + d, a00); _mm256_storeu_ps(acc0 + d + 8, a01);
        _mm256_storeu_ps(acc1 + d, a10); _mm256_storeu_ps(acc1 + d + 8, a11);
        _mm256_storeu_ps(acc2 + d, a20); _mm256_storeu_ps(acc2 + d + 8, a21);
        _mm256_storeu_ps(acc3 + d, a30); _mm256_storeu_ps(acc3 + d + 8, a31);
    }
    for (; d < D; ++d) {
        float o0 = acc0[d], o1 = acc1[d], o2 = acc2[d], o3 = acc3[d];
        for (int j = 0; j < blk_len; ++j) {
            float vd = V_blk[static_cast<size_t>(j) * D + d];
            o0 += p0[j] * vd; o1 += p1[j] * vd;
            o2 += p2[j] * vd; o3 += p3[j] * vd;
        }
        acc0[d] = o0; acc1[d] = o1; acc2[d] = o2; acc3[d] = o3;
    }
}

// Single-query PV accumulation with 4-way j unrolling.
inline void accum_pv_avx2(
    float* __restrict acc,
    const float* __restrict p,
    const float* __restrict V_blk,
    int blk_len, int D
) {
    int d = 0;
    for (; d + 32 <= D; d += 32) {
        __m256 o0 = _mm256_loadu_ps(acc + d);
        __m256 o1 = _mm256_loadu_ps(acc + d + 8);
        __m256 o2 = _mm256_loadu_ps(acc + d + 16);
        __m256 o3 = _mm256_loadu_ps(acc + d + 24);
        for (int j = 0; j < blk_len; ++j) {
            const float* vj = V_blk + static_cast<size_t>(j) * D + d;
            __m256 pj = _mm256_set1_ps(p[j]);
            o0 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vj),      o0);
            o1 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vj + 8),  o1);
            o2 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vj + 16), o2);
            o3 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vj + 24), o3);
        }
        _mm256_storeu_ps(acc + d,      o0);
        _mm256_storeu_ps(acc + d + 8,  o1);
        _mm256_storeu_ps(acc + d + 16, o2);
        _mm256_storeu_ps(acc + d + 24, o3);
    }
    for (; d + 8 <= D; d += 8) {
        __m256 o0 = _mm256_loadu_ps(acc + d);
        for (int j = 0; j < blk_len; ++j) {
            const float* vj = V_blk + static_cast<size_t>(j) * D + d;
            o0 = _mm256_fmadd_ps(_mm256_set1_ps(p[j]), _mm256_loadu_ps(vj), o0);
        }
        _mm256_storeu_ps(acc + d, o0);
    }
    for (; d < D; ++d) {
        float o = acc[d];
        for (int j = 0; j < blk_len; ++j) o += p[j] * V_blk[static_cast<size_t>(j) * D + d];
        acc[d] = o;
    }
}

// Helper: online softmax update for one query row on scores[0..valid_len-1],
// zeroing scores[valid_len..blk_len-1].
inline void online_softmax_block_avx2(
    float* __restrict scores,
    float* __restrict acc,
    float& m_old,
    float& l_old,
    float block_max,
    int valid_len,
    int blk_len,
    int head_dim,
    bool has_prev
) {
    if (valid_len <= 0) {
        for (int j = 0; j < blk_len; ++j) scores[j] = 0.0f;
        return;
    }
    const float m_new = std::max(m_old, block_max);
    if (has_prev) {
        const float alpha = std::exp(m_old - m_new);
        l_old *= alpha;
        const __m256 valpha = _mm256_set1_ps(alpha);
        int d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            _mm256_storeu_ps(acc + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), valpha));
        }
        for (; d < head_dim; ++d) acc[d] *= alpha;
    }
    const __m256 vm = _mm256_set1_ps(m_new);
    __m256 vsum = _mm256_setzero_ps();
    int jb = 0;
    for (; jb + 8 <= valid_len; jb += 8) {
        __m256 sv = _mm256_loadu_ps(scores + jb);
        __m256 ev = avx2_exp_softmax_ps(_mm256_sub_ps(sv, vm));
        _mm256_storeu_ps(scores + jb, ev);
        vsum = _mm256_add_ps(vsum, ev);
    }
    float block_sum = northstar::kernels::v1::hsum256_ps(vsum);
    for (; jb < valid_len; ++jb) {
        float e = std::exp(scores[jb] - m_new);
        scores[jb] = e;
        block_sum += e;
    }
    for (int j = valid_len; j < blk_len; ++j) scores[j] = 0.0f;
    m_old = m_new;
    l_old += block_sum;
}

// Vectorized Llama-3 style half-rotated RoPE in-place (AVX2 + FMA + OpenMP).
// X has shape [num_heads, seq_len, head_dim].
// Reuses cos/sin table per token position across all num_heads.
inline void rope_avx2_omp(
    int seq_len, int num_heads, int head_dim, int pos_offset,
    float* X, float theta = 500000.0f
) {
    const int half = head_dim / 2;
    alignas(32) double inv_freq_stack[128];
    std::vector<double> inv_freq_heap;
    double* inv_freq = (half <= 128) ? inv_freq_stack : (inv_freq_heap.resize(half), inv_freq_heap.data());

    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta),
                                     static_cast<double>(2 * i) / static_cast<double>(head_dim));
    }

    const size_t head_stride = static_cast<size_t>(seq_len) * head_dim;

    if (seq_len == 1) {
        alignas(32) float cos_stack[128], sin_stack[128];
        std::vector<float> cos_heap, sin_heap;
        float* cos_t = (half <= 128) ? cos_stack : (cos_heap.resize(half), cos_heap.data());
        float* sin_t = (half <= 128) ? sin_stack : (sin_heap.resize(half), sin_heap.data());

        const double pos = static_cast<double>(pos_offset);
        for (int i = 0; i < half; ++i) {
            const double angle = pos * inv_freq[i];
            cos_t[i] = static_cast<float>(std::cos(angle));
            sin_t[i] = static_cast<float>(std::sin(angle));
        }

        #pragma omp parallel for schedule(static) if(num_heads >= 32)
        for (int h = 0; h < num_heads; ++h) {
            float* row = X + static_cast<size_t>(h) * head_stride;
            int i = 0;
            for (; i + 8 <= half; i += 8) {
                __m256 x0 = _mm256_loadu_ps(row + i);
                __m256 x1 = _mm256_loadu_ps(row + i + half);
                __m256 vc = _mm256_loadu_ps(cos_t + i);
                __m256 vs = _mm256_loadu_ps(sin_t + i);
                __m256 o0 = _mm256_fmsub_ps(x0, vc, _mm256_mul_ps(x1, vs));
                __m256 o1 = _mm256_fmadd_ps(x0, vs, _mm256_mul_ps(x1, vc));
                _mm256_storeu_ps(row + i, o0);
                _mm256_storeu_ps(row + i + half, o1);
            }
            for (; i < half; ++i) {
                float x0 = row[i], x1 = row[i + half];
                float c = cos_t[i], s = sin_t[i];
                row[i]        = x0 * c - x1 * s;
                row[i + half] = x0 * s + x1 * c;
            }
        }
        return;
    }

    #pragma omp parallel
    {
        alignas(32) float cos_stack[128], sin_stack[128];
        std::vector<float> cos_heap, sin_heap;
        float* cos_t = (half <= 128) ? cos_stack : (cos_heap.resize(half), cos_heap.data());
        float* sin_t = (half <= 128) ? sin_stack : (sin_heap.resize(half), sin_heap.data());

        #pragma omp for schedule(static)
        for (int t = 0; t < seq_len; ++t) {
            const double pos = static_cast<double>(pos_offset + t);
            for (int i = 0; i < half; ++i) {
                const double angle = pos * inv_freq[i];
                cos_t[i] = static_cast<float>(std::cos(angle));
                sin_t[i] = static_cast<float>(std::sin(angle));
            }
            for (int h = 0; h < num_heads; ++h) {
                float* row = X + static_cast<size_t>(h) * head_stride + static_cast<size_t>(t) * head_dim;
                int i = 0;
                for (; i + 8 <= half; i += 8) {
                    __m256 x0 = _mm256_loadu_ps(row + i);
                    __m256 x1 = _mm256_loadu_ps(row + i + half);
                    __m256 vc = _mm256_loadu_ps(cos_t + i);
                    __m256 vs = _mm256_loadu_ps(sin_t + i);
                    __m256 o0 = _mm256_fmsub_ps(x0, vc, _mm256_mul_ps(x1, vs));
                    __m256 o1 = _mm256_fmadd_ps(x0, vs, _mm256_mul_ps(x1, vc));
                    _mm256_storeu_ps(row + i, o0);
                    _mm256_storeu_ps(row + i + half, o1);
                }
                for (; i < half; ++i) {
                    float x0 = row[i], x1 = row[i + half];
                    float c = cos_t[i], s = sin_t[i];
                    row[i]        = x0 * c - x1 * s;
                    row[i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

// Single-pass Online-Softmax FlashAttention for Grouped-Query Attention (AVX2 + FMA + OpenMP).
// Never materializes the [seq_q, seq_kv] score matrix in RAM; uses O(Bc) L1 stack scratch.
inline void flash_gqa_attn_avx2_omp(
    int seq_q, int seq_kv,
    int num_heads, int num_kv_heads, int head_dim,
    const float* __restrict Q,
    const float* __restrict K,
    const float* __restrict V,
    float* __restrict Out,
    bool causal
) {
    const int group_size = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int Bc = FLASH_BC;

    // -------------------------------------------------------------------------
    // Fast Path A: GQA Decode (seq_q == 1, group_size == 3, head_dim <= 256)
    // Loads each K and V vector ONCE and reuses across all 3 query heads!
    // -------------------------------------------------------------------------
    if (seq_q == 1 && group_size == 3 && head_dim <= 256) {
        #pragma omp parallel for schedule(static)
        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
            const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;
            const int h0 = kv_h * 3;
            const float* q0 = Q + static_cast<size_t>(h0 + 0) * head_dim;
            const float* q1 = Q + static_cast<size_t>(h0 + 1) * head_dim;
            const float* q2 = Q + static_cast<size_t>(h0 + 2) * head_dim;

            alignas(32) float acc0[256] = {0.0f};
            alignas(32) float acc1[256] = {0.0f};
            alignas(32) float acc2[256] = {0.0f};
            alignas(32) float s0[Bc], s1[Bc], s2[Bc];
            float m0 = -std::numeric_limits<float>::infinity(), l0 = 0.0f;
            float m1 = -std::numeric_limits<float>::infinity(), l1 = 0.0f;
            float m2 = -std::numeric_limits<float>::infinity(), l2 = 0.0f;

            for (int k0 = 0; k0 < seq_kv; k0 += Bc) {
                const int blk_len = std::min(Bc, seq_kv - k0);
                const float* K_blk = K_h + static_cast<size_t>(k0) * head_dim;
                const float* V_blk = V_h + static_cast<size_t>(k0) * head_dim;

                float bmax0 = -std::numeric_limits<float>::infinity();
                float bmax1 = -std::numeric_limits<float>::infinity();
                float bmax2 = -std::numeric_limits<float>::infinity();

                for (int j = 0; j < blk_len; ++j) {
                    float d0, d1, d2;
                    dot3q_1k_avx2(q0, q1, q2, K_blk + static_cast<size_t>(j) * head_dim, head_dim, d0, d1, d2);
                    float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale;
                    s0[j] = v0; s1[j] = v1; s2[j] = v2;
                    if (v0 > bmax0) bmax0 = v0;
                    if (v1 > bmax1) bmax1 = v1;
                    if (v2 > bmax2) bmax2 = v2;
                }

                const bool has_prev = (k0 > 0);
                online_softmax_block_avx2(s0, acc0, m0, l0, bmax0, blk_len, blk_len, head_dim, has_prev);
                online_softmax_block_avx2(s1, acc1, m1, l1, bmax1, blk_len, blk_len, head_dim, has_prev);
                online_softmax_block_avx2(s2, acc2, m2, l2, bmax2, blk_len, blk_len, head_dim, has_prev);

                accum_pv_3q_avx2(acc0, acc1, acc2, s0, s1, s2, V_blk, blk_len, head_dim);
            }

            float* o_ptrs[3] = {
                Out + static_cast<size_t>(h0 + 0) * head_dim,
                Out + static_cast<size_t>(h0 + 1) * head_dim,
                Out + static_cast<size_t>(h0 + 2) * head_dim
            };
            const float* a_ptrs[3] = {acc0, acc1, acc2};
            const float inv_l[3] = {1.0f / l0, 1.0f / l1, 1.0f / l2};
            for (int g = 0; g < 3; ++g) {
                const __m256 vinv = _mm256_set1_ps(inv_l[g]);
                int d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    _mm256_storeu_ps(o_ptrs[g] + d, _mm256_mul_ps(_mm256_loadu_ps(a_ptrs[g] + d), vinv));
                }
                for (; d < head_dim; ++d) o_ptrs[g][d] = a_ptrs[g][d] * inv_l[g];
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Fast Path B: Prefill with Br = 4 Q-row tiling (reuses K/V 4x per tile!)
    // Parallelizes over (head, q_block) with dynamic scheduling for causal balance.
    // -------------------------------------------------------------------------
    if (seq_q >= FLASH_BR && head_dim <= 256) {
        const int num_q_blocks = (seq_q + FLASH_BR - 1) / FLASH_BR;

        #pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int h = 0; h < num_heads; ++h) {
            for (int qb = 0; qb < num_q_blocks; ++qb) {
                const int kv_h = h / group_size;
                const int q0_idx = qb * FLASH_BR;
                const int br = std::min(FLASH_BR, seq_q - q0_idx);

                const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
                const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;

                if (br == 4) {
                    const float* q0 = Q + (static_cast<size_t>(h) * seq_q + q0_idx + 0) * head_dim;
                    const float* q1 = Q + (static_cast<size_t>(h) * seq_q + q0_idx + 1) * head_dim;
                    const float* q2 = Q + (static_cast<size_t>(h) * seq_q + q0_idx + 2) * head_dim;
                    const float* q3 = Q + (static_cast<size_t>(h) * seq_q + q0_idx + 3) * head_dim;

                    const int mk0 = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q0_idx + 0) : (seq_kv - 1);
                    const int mk1 = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q0_idx + 1) : (seq_kv - 1);
                    const int mk2 = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q0_idx + 2) : (seq_kv - 1);
                    const int mk3 = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q0_idx + 3) : (seq_kv - 1);
                    const int max_k_tile = mk3;

                    alignas(32) float acc0[256] = {0.0f}, acc1[256] = {0.0f}, acc2[256] = {0.0f}, acc3[256] = {0.0f};
                    alignas(32) float s0[Bc], s1[Bc], s2[Bc], s3[Bc];
                    float m0 = -std::numeric_limits<float>::infinity(), l0 = 0.0f;
                    float m1 = -std::numeric_limits<float>::infinity(), l1 = 0.0f;
                    float m2 = -std::numeric_limits<float>::infinity(), l2 = 0.0f;
                    float m3 = -std::numeric_limits<float>::infinity(), l3 = 0.0f;

                    for (int k0 = 0; k0 <= max_k_tile; k0 += Bc) {
                        const int blk_len = std::min(Bc, max_k_tile + 1 - k0);
                        const float* K_blk = K_h + static_cast<size_t>(k0) * head_dim;
                        const float* V_blk = V_h + static_cast<size_t>(k0) * head_dim;

                        const int vl0 = std::max(0, std::min(blk_len, mk0 + 1 - k0));
                        const int vl1 = std::max(0, std::min(blk_len, mk1 + 1 - k0));
                        const int vl2 = std::max(0, std::min(blk_len, mk2 + 1 - k0));
                        const int vl3 = std::max(0, std::min(blk_len, mk3 + 1 - k0));

                        float bmax0 = -std::numeric_limits<float>::infinity();
                        float bmax1 = -std::numeric_limits<float>::infinity();
                        float bmax2 = -std::numeric_limits<float>::infinity();
                        float bmax3 = -std::numeric_limits<float>::infinity();

                        for (int j = 0; j < blk_len; ++j) {
                            float d0, d1, d2, d3;
                            dot4q_1k_avx2(q0, q1, q2, q3, K_blk + static_cast<size_t>(j) * head_dim, head_dim, d0, d1, d2, d3);
                            float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale, v3 = d3 * scale;
                            s0[j] = v0; s1[j] = v1; s2[j] = v2; s3[j] = v3;
                            if (j < vl0 && v0 > bmax0) bmax0 = v0;
                            if (j < vl1 && v1 > bmax1) bmax1 = v1;
                            if (j < vl2 && v2 > bmax2) bmax2 = v2;
                            if (j < vl3 && v3 > bmax3) bmax3 = v3;
                        }

                        const bool has_prev = (k0 > 0);
                        online_softmax_block_avx2(s0, acc0, m0, l0, bmax0, vl0, blk_len, head_dim, has_prev);
                        online_softmax_block_avx2(s1, acc1, m1, l1, bmax1, vl1, blk_len, head_dim, has_prev);
                        online_softmax_block_avx2(s2, acc2, m2, l2, bmax2, vl2, blk_len, head_dim, has_prev);
                        online_softmax_block_avx2(s3, acc3, m3, l3, bmax3, vl3, blk_len, head_dim, has_prev);

                        accum_pv_4q_avx2(acc0, acc1, acc2, acc3, s0, s1, s2, s3, V_blk, blk_len, head_dim);
                    }

                    float* o_ptrs[4] = {
                        Out + (static_cast<size_t>(h) * seq_q + q0_idx + 0) * head_dim,
                        Out + (static_cast<size_t>(h) * seq_q + q0_idx + 1) * head_dim,
                        Out + (static_cast<size_t>(h) * seq_q + q0_idx + 2) * head_dim,
                        Out + (static_cast<size_t>(h) * seq_q + q0_idx + 3) * head_dim
                    };
                    const float* a_ptrs[4] = {acc0, acc1, acc2, acc3};
                    const float inv_l[4] = {1.0f / l0, 1.0f / l1, 1.0f / l2, 1.0f / l3};
                    for (int r = 0; r < 4; ++r) {
                        const __m256 vinv = _mm256_set1_ps(inv_l[r]);
                        int d = 0;
                        for (; d + 8 <= head_dim; d += 8) {
                            _mm256_storeu_ps(o_ptrs[r] + d, _mm256_mul_ps(_mm256_loadu_ps(a_ptrs[r] + d), vinv));
                        }
                        for (; d < head_dim; ++d) o_ptrs[r][d] = a_ptrs[r][d] * inv_l[r];
                    }
                } else {
                    // Tail rows when seq_q is not a multiple of 4
                    alignas(32) float acc[256];
                    alignas(32) float scores[Bc];
                    for (int r = 0; r < br; ++r) {
                        const int q = q0_idx + r;
                        const float* q_vec = Q + (static_cast<size_t>(h) * seq_q + q) * head_dim;
                        float* o_vec = Out + (static_cast<size_t>(h) * seq_q + q) * head_dim;
                        const int num_valid_k = (causal ? std::min(seq_kv - 1, seq_kv - seq_q + q) : (seq_kv - 1)) + 1;
                        std::memset(acc, 0, static_cast<size_t>(head_dim) * sizeof(float));
                        float m_old = -std::numeric_limits<float>::infinity(), l_old = 0.0f;
                        for (int k0 = 0; k0 < num_valid_k; k0 += Bc) {
                            const int blk_len = std::min(Bc, num_valid_k - k0);
                            const float* K_blk = K_h + static_cast<size_t>(k0) * head_dim;
                            const float* V_blk = V_h + static_cast<size_t>(k0) * head_dim;
                            float bmax = -std::numeric_limits<float>::infinity();
                            for (int j = 0; j < blk_len; ++j) {
                                float s = dot_avx2(q_vec, K_blk + static_cast<size_t>(j) * head_dim, head_dim) * scale;
                                scores[j] = s;
                                if (s > bmax) bmax = s;
                            }
                            online_softmax_block_avx2(scores, acc, m_old, l_old, bmax, blk_len, blk_len, head_dim, k0 > 0);
                            accum_pv_avx2(acc, scores, V_blk, blk_len, head_dim);
                        }
                        const float inv_l = 1.0f / l_old;
                        for (int d = 0; d < head_dim; ++d) o_vec[d] = acc[d] * inv_l;
                    }
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Generic Fallback (arbitrary head_dim, group_size, seq_q)
    // -------------------------------------------------------------------------
    #pragma omp parallel
    {
        std::vector<float> acc_buf(static_cast<size_t>(head_dim));
        alignas(32) float scores[Bc];

        #pragma omp for collapse(2) schedule(dynamic, 4)
        for (int h = 0; h < num_heads; ++h) {
            for (int q = 0; q < seq_q; ++q) {
                const int kv_h = h / group_size;
                const float* q_vec = Q + (static_cast<size_t>(h) * seq_q + q) * head_dim;
                const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
                const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;
                float* o_vec = Out + (static_cast<size_t>(h) * seq_q + q) * head_dim;

                const int num_valid_k = (causal ? std::min(seq_kv - 1, seq_kv - seq_q + q) : (seq_kv - 1)) + 1;

                float* acc = acc_buf.data();
                std::memset(acc, 0, static_cast<size_t>(head_dim) * sizeof(float));
                float m_old = -std::numeric_limits<float>::infinity();
                float l_old = 0.0f;

                for (int k0 = 0; k0 < num_valid_k; k0 += Bc) {
                    const int blk_len = std::min(Bc, num_valid_k - k0);
                    const float* K_blk = K_h + static_cast<size_t>(k0) * head_dim;
                    const float* V_blk = V_h + static_cast<size_t>(k0) * head_dim;

                    float block_max = -std::numeric_limits<float>::infinity();
                    int j = 0;
                    for (; j + 4 <= blk_len; j += 4) {
                        float d0, d1, d2, d3;
                        dot4_avx2(
                            q_vec,
                            K_blk + static_cast<size_t>(j + 0) * head_dim,
                            K_blk + static_cast<size_t>(j + 1) * head_dim,
                            K_blk + static_cast<size_t>(j + 2) * head_dim,
                            K_blk + static_cast<size_t>(j + 3) * head_dim,
                            head_dim, d0, d1, d2, d3
                        );
                        float s0 = d0 * scale, s1 = d1 * scale, s2 = d2 * scale, s3 = d3 * scale;
                        scores[j + 0] = s0; scores[j + 1] = s1; scores[j + 2] = s2; scores[j + 3] = s3;
                        block_max = std::max(block_max, std::max(std::max(s0, s1), std::max(s2, s3)));
                    }
                    for (; j < blk_len; ++j) {
                        float s = dot_avx2(q_vec, K_blk + static_cast<size_t>(j) * head_dim, head_dim) * scale;
                        scores[j] = s;
                        if (s > block_max) block_max = s;
                    }

                    online_softmax_block_avx2(scores, acc, m_old, l_old, block_max, blk_len, blk_len, head_dim, k0 > 0);
                    accum_pv_avx2(acc, scores, V_blk, blk_len, head_dim);
                }

                const float inv_l = 1.0f / l_old;
                const __m256 vinv = _mm256_set1_ps(inv_l);
                int d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    _mm256_storeu_ps(o_vec + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), vinv));
                }
                for (; d < head_dim; ++d) o_vec[d] = acc[d] * inv_l;
            }
        }
    }
}

} // namespace northstar::kernels::v6
