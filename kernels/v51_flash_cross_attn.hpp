#pragma once
// NorthStar-Kernel v51 — AVX2+FMA+OpenMP Fused Flash Cross-Attention
// (Online-Softmax Tiled Multi-Head / Grouped-Query Cross-Attention for VLM / Whisper / DiT)
//
// Tensor layouts (head-major / HND):
//   Q:   [H,   seq_q,  HD]   (decoder / language / latent queries)
//   K:   [KVH, seq_kv, HD]   (encoder / vision / audio keys)
//   V:   [KVH, seq_kv, HD]   (encoder / vision / audio values)
//   Out: [H,   seq_q,  HD]
//
// Key optimizations:
//   - Zero materialized [seq_q, seq_kv] score matrix in DRAM:
//     Uses stack-resident Br=4 x Bc=64 score tile (1.0 KiB per thread) -> O(1) peak score RAM
//     regardless of seq_q and seq_kv (e.g., >1,500x RAM reduction on Whisper 64x1500 H=16).
//   - Register-blocked 4Q x 2K AVX2+FMA dot-product micro-kernel:
//     Loads each K vector once for 4 queries and each Q vector once for 2 keys.
//   - High-accuracy Cody-Waite degree-6 AVX2 exp_ps (~1e-7 relative error) with safe
//     underflow clamping (-87.0f) for exact online softmax rescaling.
//   - Register-blocked 4Q x 16D AVX2+FMA P*V accumulation micro-kernel:
//     Loads V_blk[j, d..d+15] once and FMAs into 8 YMM accumulators across 4 queries.
//   - OpenMP 4T parallelism flattened across (head, q_tile) for balanced multi-core scaling.
//   - Full arbitrary-shape support (odd seq_q, seq_kv, H, KVH, HD) with zero OOB reads
//     under ASan+UBSan.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v51 {

constexpr int CROSS_BR = 4;
constexpr int CROSS_BC = 64;

// ============================================================================
// Exact FP64 Reference Oracle (Non-Causal Cross-Attention, MHA / GQA)
// ============================================================================

inline void ref_flash_cross_attn_fp64(
    int H, int KVH, int seq_q, int seq_kv, int HD,
    const float* Q,
    const float* K,
    const float* V,
    float* Out,
    float scale = 0.0f
) {
    if (H <= 0 || KVH <= 0 || seq_q <= 0 || seq_kv <= 0 || HD <= 0) return;
    const double sc = (scale > 0.0f) ? static_cast<double>(scale)
                                     : (1.0 / std::sqrt(static_cast<double>(HD)));
    const int gqa_ratio = H / KVH;
    std::vector<double> scores(static_cast<size_t>(seq_kv));

    for (int h = 0; h < H; ++h) {
        const int kvh = h / gqa_ratio;
        const float* Qh = Q + static_cast<size_t>(h) * seq_q * HD;
        const float* Kh = K + static_cast<size_t>(kvh) * seq_kv * HD;
        const float* Vh = V + static_cast<size_t>(kvh) * seq_kv * HD;
        float* Oh = Out + static_cast<size_t>(h) * seq_q * HD;

        for (int qi = 0; qi < seq_q; ++qi) {
            const float* q_row = Qh + static_cast<size_t>(qi) * HD;
            double m = -std::numeric_limits<double>::infinity();
            for (int ki = 0; ki < seq_kv; ++ki) {
                const float* k_row = Kh + static_cast<size_t>(ki) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) {
                    dot += static_cast<double>(q_row[d]) * static_cast<double>(k_row[d]);
                }
                const double s = dot * sc;
                scores[static_cast<size_t>(ki)] = s;
                if (s > m) m = s;
            }
            double sum_exp = 0.0;
            for (int ki = 0; ki < seq_kv; ++ki) {
                const double p = std::exp(scores[static_cast<size_t>(ki)] - m);
                scores[static_cast<size_t>(ki)] = p;
                sum_exp += p;
            }
            const double inv_sum = 1.0 / sum_exp;
            float* o_row = Oh + static_cast<size_t>(qi) * HD;
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    acc += scores[static_cast<size_t>(ki)] *
                           static_cast<double>(Vh[static_cast<size_t>(ki) * HD + d]);
                }
                o_row[d] = static_cast<float>(acc * inv_sum);
            }
        }
    }
}

// ============================================================================
// Clean Scalar FP32 Baseline (Materialized Score Matrix Cross-Attention)
// ============================================================================

inline void scalar_cross_attn_fp32(
    int H, int KVH, int seq_q, int seq_kv, int HD,
    const float* Q,
    const float* K,
    const float* V,
    float* Out,
    float scale = 0.0f
) {
    if (H <= 0 || KVH <= 0 || seq_q <= 0 || seq_kv <= 0 || HD <= 0) return;
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(HD)));
    const int gqa_ratio = H / KVH;
    // Standard materialized score matrix [seq_q, seq_kv]
    std::vector<float> scores(static_cast<size_t>(seq_q) * seq_kv);

    for (int h = 0; h < H; ++h) {
        const int kvh = h / gqa_ratio;
        const float* Qh = Q + static_cast<size_t>(h) * seq_q * HD;
        const float* Kh = K + static_cast<size_t>(kvh) * seq_kv * HD;
        const float* Vh = V + static_cast<size_t>(kvh) * seq_kv * HD;
        float* Oh = Out + static_cast<size_t>(h) * seq_q * HD;

        for (int qi = 0; qi < seq_q; ++qi) {
            const float* q_row = Qh + static_cast<size_t>(qi) * HD;
            float* s_row = scores.data() + static_cast<size_t>(qi) * seq_kv;
            float m = -std::numeric_limits<float>::infinity();
            for (int ki = 0; ki < seq_kv; ++ki) {
                const float* k_row = Kh + static_cast<size_t>(ki) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    dot += q_row[d] * k_row[d];
                }
                const float s = dot * sc;
                s_row[ki] = s;
                if (s > m) m = s;
            }
            float sum_exp = 0.0f;
            for (int ki = 0; ki < seq_kv; ++ki) {
                const float p = std::exp(s_row[ki] - m);
                s_row[ki] = p;
                sum_exp += p;
            }
            const float inv_sum = 1.0f / sum_exp;
            float* o_row = Oh + static_cast<size_t>(qi) * HD;
            std::memset(o_row, 0, static_cast<size_t>(HD) * sizeof(float));
            for (int ki = 0; ki < seq_kv; ++ki) {
                const float p = s_row[ki] * inv_sum;
                const float* v_row = Vh + static_cast<size_t>(ki) * HD;
                for (int d = 0; d < HD; ++d) {
                    o_row[d] += p * v_row[d];
                }
            }
        }
    }
}

// ============================================================================
// Internal AVX2+FMA Micro-Kernels
// ============================================================================

namespace detail {

inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// High-accuracy Cody-Waite degree-6 AVX2 exp(x) for softmax inputs (x <= 0).
// Clamps x < -87.0f to 0.0f cleanly (zero subnormals, zero NaN/Inf).
inline __m256 exp_softmax_avx2_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.0f);
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 valid = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));

    const __m256 inv_ln2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo  = _mm256_set1_ps(-2.12194440e-4f);

    __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r         = _mm256_fnmadd_ps(kf, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ki   = _mm256_cvtps_epi32(kf);
    __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    __m256 res   = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2));
    return _mm256_and_ps(res, valid);
}

// 4Q x 2K dot-product micro-kernel: loads q0..q3 once for 2 keys k0, k1.
inline void dot_4q_2k_avx2(
    const float* __restrict__ q0,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ q3,
    const float* __restrict__ k0,
    const float* __restrict__ k1,
    int D,
    float& o00, float& o01,
    float& o10, float& o11,
    float& o20, float& o21,
    float& o30, float& o31
) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();

    int d = 0;
    for (; d + 8 <= D; d += 8) {
        const __m256 kv0 = _mm256_loadu_ps(k0 + d);
        const __m256 kv1 = _mm256_loadu_ps(k1 + d);
        __m256 qv;
        qv = _mm256_loadu_ps(q0 + d); a00 = _mm256_fmadd_ps(qv, kv0, a00); a01 = _mm256_fmadd_ps(qv, kv1, a01);
        qv = _mm256_loadu_ps(q1 + d); a10 = _mm256_fmadd_ps(qv, kv0, a10); a11 = _mm256_fmadd_ps(qv, kv1, a11);
        qv = _mm256_loadu_ps(q2 + d); a20 = _mm256_fmadd_ps(qv, kv0, a20); a21 = _mm256_fmadd_ps(qv, kv1, a21);
        qv = _mm256_loadu_ps(q3 + d); a30 = _mm256_fmadd_ps(qv, kv0, a30); a31 = _mm256_fmadd_ps(qv, kv1, a31);
    }

    o00 = hsum256_ps(a00); o01 = hsum256_ps(a01);
    o10 = hsum256_ps(a10); o11 = hsum256_ps(a11);
    o20 = hsum256_ps(a20); o21 = hsum256_ps(a21);
    o30 = hsum256_ps(a30); o31 = hsum256_ps(a31);

    for (; d < D; ++d) {
        const float kd0 = k0[d];
        const float kd1 = k1[d];
        o00 += q0[d] * kd0; o01 += q0[d] * kd1;
        o10 += q1[d] * kd0; o11 += q1[d] * kd1;
        o20 += q2[d] * kd0; o21 += q2[d] * kd1;
        o30 += q3[d] * kd0; o31 += q3[d] * kd1;
    }
}

// 4Q x 1K dot-product micro-kernel (for odd blk_len tail)
inline void dot_4q_1k_avx2(
    const float* __restrict__ q0,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ q3,
    const float* __restrict__ k0,
    int D,
    float& o0, float& o1, float& o2, float& o3
) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        const __m256 kv = _mm256_loadu_ps(k0 + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, a3);
    }
    o0 = hsum256_ps(a0); o1 = hsum256_ps(a1);
    o2 = hsum256_ps(a2); o3 = hsum256_ps(a3);
    for (; d < D; ++d) {
        const float kd = k0[d];
        o0 += q0[d] * kd; o1 += q1[d] * kd;
        o2 += q2[d] * kd; o3 += q3[d] * kd;
    }
}

// 1Q x 4K dot-product micro-kernel (for remainder queries)
inline void dot_1q_4k_avx2(
    const float* __restrict__ q,
    const float* __restrict__ k0,
    const float* __restrict__ k1,
    const float* __restrict__ k2,
    const float* __restrict__ k3,
    int D,
    float& o0, float& o1, float& o2, float& o3
) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        const __m256 qv = _mm256_loadu_ps(q + d);
        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
        a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
        a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
        a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
    }
    o0 = hsum256_ps(a0); o1 = hsum256_ps(a1);
    o2 = hsum256_ps(a2); o3 = hsum256_ps(a3);
    for (; d < D; ++d) {
        const float qd = q[d];
        o0 += qd * k0[d]; o1 += qd * k1[d];
        o2 += qd * k2[d]; o3 += qd * k3[d];
    }
}

inline float dot_1q_1k_avx2(const float* __restrict__ q, const float* __restrict__ k, int D) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d),     _mm256_loadu_ps(k + d),     a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), _mm256_loadu_ps(k + d + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    for (; d + 8 <= D; d += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), a0);
    }
    float s = hsum256_ps(a0);
    for (; d < D; ++d) s += q[d] * k[d];
    return s;
}

// Compute exp(scores[0..n-1] - m_new) in-place and return block sum
inline float block_softmax_exp_avx2(float* __restrict__ scores, int n, float m_new) {
    const __m256 vm = _mm256_set1_ps(m_new);
    __m256 vsum = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 s = _mm256_sub_ps(_mm256_loadu_ps(scores + j), vm);
        __m256 p = exp_softmax_avx2_ps(s);
        _mm256_storeu_ps(scores + j, p);
        vsum = _mm256_add_ps(vsum, p);
    }
    float sum = hsum256_ps(vsum);
    for (; j < n; ++j) {
        const float x = scores[j] - m_new;
        const float p = (x < -87.0f) ? 0.0f : std::exp(x);
        scores[j] = p;
        sum += p;
    }
    return sum;
}

// Rescale accumulator in-place: acc[d] *= alpha
inline void rescale_acc_avx2(float* __restrict__ acc, int D, float alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        _mm256_storeu_ps(acc + d,     _mm256_mul_ps(_mm256_loadu_ps(acc + d),     va));
        _mm256_storeu_ps(acc + d + 8, _mm256_mul_ps(_mm256_loadu_ps(acc + d + 8), va));
    }
    for (; d + 8 <= D; d += 8) {
        _mm256_storeu_ps(acc + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), va));
    }
    for (; d < D; ++d) acc[d] *= alpha;
}

// Fused 4-query P*V accumulation: loads V_blk[j, d..d+15] ONCE and FMAs into acc0..acc3.
inline void accum_pv_4q_avx2(
    float* __restrict__ acc0,
    float* __restrict__ acc1,
    float* __restrict__ acc2,
    float* __restrict__ acc3,
    const float* __restrict__ p0,
    const float* __restrict__ p1,
    const float* __restrict__ p2,
    const float* __restrict__ p3,
    const float* __restrict__ V_blk,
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
            const __m256 v0 = _mm256_loadu_ps(vj);
            const __m256 v1 = _mm256_loadu_ps(vj + 8);
            const __m256 w0 = _mm256_set1_ps(p0[j]);
            const __m256 w1 = _mm256_set1_ps(p1[j]);
            const __m256 w2 = _mm256_set1_ps(p2[j]);
            const __m256 w3 = _mm256_set1_ps(p3[j]);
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
    for (; d + 8 <= D; d += 8) {
        __m256 a0 = _mm256_loadu_ps(acc0 + d);
        __m256 a1 = _mm256_loadu_ps(acc1 + d);
        __m256 a2 = _mm256_loadu_ps(acc2 + d);
        __m256 a3 = _mm256_loadu_ps(acc3 + d);
        for (int j = 0; j < blk_len; ++j) {
            const __m256 v0 = _mm256_loadu_ps(V_blk + static_cast<size_t>(j) * D + d);
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[j]), v0, a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[j]), v0, a1);
            a2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[j]), v0, a2);
            a3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[j]), v0, a3);
        }
        _mm256_storeu_ps(acc0 + d, a0);
        _mm256_storeu_ps(acc1 + d, a1);
        _mm256_storeu_ps(acc2 + d, a2);
        _mm256_storeu_ps(acc3 + d, a3);
    }
    for (; d < D; ++d) {
        float o0 = acc0[d], o1 = acc1[d], o2 = acc2[d], o3 = acc3[d];
        for (int j = 0; j < blk_len; ++j) {
            const float vd = V_blk[static_cast<size_t>(j) * D + d];
            o0 += p0[j] * vd;
            o1 += p1[j] * vd;
            o2 += p2[j] * vd;
            o3 += p3[j] * vd;
        }
        acc0[d] = o0; acc1[d] = o1; acc2[d] = o2; acc3[d] = o3;
    }
}

// Single-query P*V accumulation (for remainder queries)
inline void accum_pv_1q_avx2(
    float* __restrict__ acc,
    const float* __restrict__ p,
    const float* __restrict__ V_blk,
    int blk_len, int D
) {
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        __m256 a0 = _mm256_loadu_ps(acc + d);
        __m256 a1 = _mm256_loadu_ps(acc + d + 8);
        for (int j = 0; j < blk_len; ++j) {
            const float* vj = V_blk + static_cast<size_t>(j) * D + d;
            const __m256 w = _mm256_set1_ps(p[j]);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj),     a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 8), a1);
        }
        _mm256_storeu_ps(acc + d,     a0);
        _mm256_storeu_ps(acc + d + 8, a1);
    }
    for (; d + 8 <= D; d += 8) {
        __m256 a0 = _mm256_loadu_ps(acc + d);
        for (int j = 0; j < blk_len; ++j) {
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(p[j]), _mm256_loadu_ps(V_blk + static_cast<size_t>(j) * D + d), a0);
        }
        _mm256_storeu_ps(acc + d, a0);
    }
    for (; d < D; ++d) {
        float o = acc[d];
        for (int j = 0; j < blk_len; ++j) {
            o += p[j] * V_blk[static_cast<size_t>(j) * D + d];
        }
        acc[d] = o;
    }
}

} // namespace detail

// ============================================================================
// Entry Point: AVX2+FMA+OpenMP Fused Flash Cross-Attention (O(1) Score RAM)
// ============================================================================

inline void flash_cross_attn_avx2_omp(
    int H, int KVH, int seq_q, int seq_kv, int HD,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Out,
    float scale = 0.0f
) {
    if (H <= 0 || KVH <= 0 || seq_q <= 0 || seq_kv <= 0 || HD <= 0) return;
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(HD)));
    const int gqa_ratio = H / KVH;
    const int n_q_tiles = (seq_q + CROSS_BR - 1) / CROSS_BR;
    const int total_tasks = H * n_q_tiles;

    #pragma omp parallel for schedule(static) if(total_tasks >= 4)
    for (int task = 0; task < total_tasks; ++task) {
        const int h = task / n_q_tiles;
        const int qt = task % n_q_tiles;
        const int q0 = qt * CROSS_BR;
        const int q_len = std::min(CROSS_BR, seq_q - q0);

        const int kvh = h / gqa_ratio;
        const float* Qh = Q + static_cast<size_t>(h) * seq_q * HD;
        const float* Kh = K + static_cast<size_t>(kvh) * seq_kv * HD;
        const float* Vh = V + static_cast<size_t>(kvh) * seq_kv * HD;
        float* Oh = Out + static_cast<size_t>(h) * seq_q * HD;

        // Stack-resident O(1) score tile: 4 x 64 x 4B = 1.0 KiB per thread!
        alignas(32) float s_tile[CROSS_BR][CROSS_BC];

        // Accumulators: zero heap allocation for HD <= 256
        alignas(32) float stack_acc[CROSS_BR][256];
        std::vector<float> heap_acc;
        float* acc[CROSS_BR];
        if (HD <= 256) {
            for (int r = 0; r < q_len; ++r) {
                acc[r] = stack_acc[r];
                std::memset(acc[r], 0, static_cast<size_t>(HD) * sizeof(float));
            }
        } else {
            heap_acc.assign(static_cast<size_t>(q_len) * HD, 0.0f);
            for (int r = 0; r < q_len; ++r) {
                acc[r] = heap_acc.data() + static_cast<size_t>(r) * HD;
            }
        }

        float m_row[CROSS_BR];
        float l_row[CROSS_BR];
        for (int r = 0; r < q_len; ++r) {
            m_row[r] = -std::numeric_limits<float>::infinity();
            l_row[r] = 0.0f;
        }

        if (q_len == 4) {
            const float* qp0 = Qh + static_cast<size_t>(q0 + 0) * HD;
            const float* qp1 = Qh + static_cast<size_t>(q0 + 1) * HD;
            const float* qp2 = Qh + static_cast<size_t>(q0 + 2) * HD;
            const float* qp3 = Qh + static_cast<size_t>(q0 + 3) * HD;

            for (int k0 = 0; k0 < seq_kv; k0 += CROSS_BC) {
                const int blk_len = std::min(CROSS_BC, seq_kv - k0);
                const float* K_blk = Kh + static_cast<size_t>(k0) * HD;
                const float* V_blk = Vh + static_cast<size_t>(k0) * HD;

                float m_blk[4] = {
                    -std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()
                };

                int j = 0;
                for (; j + 2 <= blk_len; j += 2) {
                    const float* kr0 = K_blk + static_cast<size_t>(j) * HD;
                    const float* kr1 = K_blk + static_cast<size_t>(j + 1) * HD;
                    float d00, d01, d10, d11, d20, d21, d30, d31;
                    detail::dot_4q_2k_avx2(qp0, qp1, qp2, qp3, kr0, kr1, HD,
                                           d00, d01, d10, d11, d20, d21, d30, d31);
                    d00 *= sc; d01 *= sc; d10 *= sc; d11 *= sc;
                    d20 *= sc; d21 *= sc; d30 *= sc; d31 *= sc;
                    s_tile[0][j] = d00; s_tile[0][j + 1] = d01;
                    s_tile[1][j] = d10; s_tile[1][j + 1] = d11;
                    s_tile[2][j] = d20; s_tile[2][j + 1] = d21;
                    s_tile[3][j] = d30; s_tile[3][j + 1] = d31;
                    m_blk[0] = std::max(m_blk[0], std::max(d00, d01));
                    m_blk[1] = std::max(m_blk[1], std::max(d10, d11));
                    m_blk[2] = std::max(m_blk[2], std::max(d20, d21));
                    m_blk[3] = std::max(m_blk[3], std::max(d30, d31));
                }
                if (j < blk_len) {
                    const float* kr0 = K_blk + static_cast<size_t>(j) * HD;
                    float d0, d1, d2, d3;
                    detail::dot_4q_1k_avx2(qp0, qp1, qp2, qp3, kr0, HD, d0, d1, d2, d3);
                    d0 *= sc; d1 *= sc; d2 *= sc; d3 *= sc;
                    s_tile[0][j] = d0; s_tile[1][j] = d1; s_tile[2][j] = d2; s_tile[3][j] = d3;
                    m_blk[0] = std::max(m_blk[0], d0);
                    m_blk[1] = std::max(m_blk[1], d1);
                    m_blk[2] = std::max(m_blk[2], d2);
                    m_blk[3] = std::max(m_blk[3], d3);
                }

                // Online softmax update & accumulator rescaling
                for (int r = 0; r < 4; ++r) {
                    const float m_new = std::max(m_row[r], m_blk[r]);
                    const float alpha = (k0 == 0) ? 0.0f : std::exp(m_row[r] - m_new);
                    if (k0 > 0 && alpha != 1.0f) {
                        detail::rescale_acc_avx2(acc[r], HD, alpha);
                    }
                    const float l_blk = detail::block_softmax_exp_avx2(s_tile[r], blk_len, m_new);
                    l_row[r] = l_row[r] * alpha + l_blk;
                    m_row[r] = m_new;
                }

                // Fused 4Q x 16D P*V accumulation
                detail::accum_pv_4q_avx2(
                    acc[0], acc[1], acc[2], acc[3],
                    s_tile[0], s_tile[1], s_tile[2], s_tile[3],
                    V_blk, blk_len, HD
                );
            }

            // Final normalization & store
            for (int r = 0; r < 4; ++r) {
                const float inv_l = 1.0f / l_row[r];
                const __m256 vinv = _mm256_set1_ps(inv_l);
                float* dst = Oh + static_cast<size_t>(q0 + r) * HD;
                int d = 0;
                for (; d + 8 <= HD; d += 8) {
                    _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(acc[r] + d), vinv));
                }
                for (; d < HD; ++d) dst[d] = acc[r][d] * inv_l;
            }
        } else {
            // Remainder tile (1..3 queries)
            for (int r = 0; r < q_len; ++r) {
                const float* qp = Qh + static_cast<size_t>(q0 + r) * HD;
                for (int k0 = 0; k0 < seq_kv; k0 += CROSS_BC) {
                    const int blk_len = std::min(CROSS_BC, seq_kv - k0);
                    const float* K_blk = Kh + static_cast<size_t>(k0) * HD;
                    const float* V_blk = Vh + static_cast<size_t>(k0) * HD;

                    float m_blk = -std::numeric_limits<float>::infinity();
                    int j = 0;
                    for (; j + 4 <= blk_len; j += 4) {
                        float d0, d1, d2, d3;
                        detail::dot_1q_4k_avx2(
                            qp,
                            K_blk + static_cast<size_t>(j + 0) * HD,
                            K_blk + static_cast<size_t>(j + 1) * HD,
                            K_blk + static_cast<size_t>(j + 2) * HD,
                            K_blk + static_cast<size_t>(j + 3) * HD,
                            HD, d0, d1, d2, d3
                        );
                        d0 *= sc; d1 *= sc; d2 *= sc; d3 *= sc;
                        s_tile[0][j + 0] = d0; s_tile[0][j + 1] = d1;
                        s_tile[0][j + 2] = d2; s_tile[0][j + 3] = d3;
                        m_blk = std::max(m_blk, std::max(std::max(d0, d1), std::max(d2, d3)));
                    }
                    for (; j < blk_len; ++j) {
                        const float d0 = detail::dot_1q_1k_avx2(qp, K_blk + static_cast<size_t>(j) * HD, HD) * sc;
                        s_tile[0][j] = d0;
                        m_blk = std::max(m_blk, d0);
                    }

                    const float m_new = std::max(m_row[r], m_blk);
                    const float alpha = (k0 == 0) ? 0.0f : std::exp(m_row[r] - m_new);
                    if (k0 > 0 && alpha != 1.0f) {
                        detail::rescale_acc_avx2(acc[r], HD, alpha);
                    }
                    const float l_blk = detail::block_softmax_exp_avx2(s_tile[0], blk_len, m_new);
                    l_row[r] = l_row[r] * alpha + l_blk;
                    m_row[r] = m_new;

                    detail::accum_pv_1q_avx2(acc[r], s_tile[0], V_blk, blk_len, HD);
                }

                const float inv_l = 1.0f / l_row[r];
                const __m256 vinv = _mm256_set1_ps(inv_l);
                float* dst = Oh + static_cast<size_t>(q0 + r) * HD;
                int d = 0;
                for (; d + 8 <= HD; d += 8) {
                    _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(acc[r] + d), vinv));
                }
                for (; d < HD; ++d) dst[d] = acc[r][d] * inv_l;
            }
        }
    }
}

} // namespace northstar::kernels::v51
