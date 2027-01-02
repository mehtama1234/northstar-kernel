#pragma once
// NorthStar-Kernel v61 (v25.0.0):
// Fused AVX2+FMA+OpenMP Multi-Head Latent Attention (MLA — Compressed KV Latent Cache)
//
// Mathematical Contract (Exact Absorbed-Weight Equivalence):
//   Standard unabsorbed MLA materializes per-head K = C_kv @ W_uk[h]^T and V = C_kv @ W_uv[h]^T.
//   v61 avoids materializing K and V completely via exact matrix associativity:
//     1. Absorb W_uk[h] into Q[h]:   Q_abs[h] = Q[h] @ W_uk[h]           [S, d_c]
//     2. Online-tiled causal/full softmax directly in latent space d_c:
//            scores(i, j) = (Q_abs[h, i] . C_kv[j]) / sqrt(d_h)
//            O_lat[h, i]  = sum_j P(i, j) * C_kv[j]                      [S, d_c]
//     3. Output projection via W_uv[h]^T:
//            O[h] = O_lat[h] @ W_uv[h]^T                                 [S, d_h]
//
// KV-Cache Memory Compression vs Standard MHA:
//   Standard MHA stores K[S, H, d_h] + V[S, H, d_h] = 2 * H * d_h floats / token.
//   MLA stores only shared latent C_kv[S, d_c]      = d_c floats / token.
//   Compression ratio = (2 * H * d_h) / d_c (e.g. 16.0x for H=8, d_h=64, d_c=64).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v61 {

static constexpr int MLA_TILE_Q = 4;
static constexpr int MLA_TILE_K = 64;

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

// Register-tiled AVX2+FMA GEMM: C[M, N] = A[M, K] @ B[K, N] (all row-major)
// Processes 4 rows of A x 16 cols of B (2 x __m256) in registers, with clean scalar/8-wide tails.
inline void gemm_4x16_avx2(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
) {
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;

        int n = 0;
        for (; n + 16 <= N; n += 16) {
            __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
            __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
            __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
            __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* bk = B + static_cast<size_t>(k) * N + n;
                __m256 b0 = _mm256_loadu_ps(bk);
                __m256 b1 = _mm256_loadu_ps(bk + 8);
                __m256 va0 = _mm256_set1_ps(a0[k]);
                __m256 va1 = _mm256_set1_ps(a1[k]);
                __m256 va2 = _mm256_set1_ps(a2[k]);
                __m256 va3 = _mm256_set1_ps(a3[k]);
                r00 = _mm256_fmadd_ps(va0, b0, r00);
                r01 = _mm256_fmadd_ps(va0, b1, r01);
                r10 = _mm256_fmadd_ps(va1, b0, r10);
                r11 = _mm256_fmadd_ps(va1, b1, r11);
                r20 = _mm256_fmadd_ps(va2, b0, r20);
                r21 = _mm256_fmadd_ps(va2, b1, r21);
                r30 = _mm256_fmadd_ps(va3, b0, r30);
                r31 = _mm256_fmadd_ps(va3, b1, r31);
            }
            _mm256_storeu_ps(c0 + n,     r00);
            _mm256_storeu_ps(c0 + n + 8, r01);
            _mm256_storeu_ps(c1 + n,     r10);
            _mm256_storeu_ps(c1 + n + 8, r11);
            _mm256_storeu_ps(c2 + n,     r20);
            _mm256_storeu_ps(c2 + n + 8, r21);
            _mm256_storeu_ps(c3 + n,     r30);
            _mm256_storeu_ps(c3 + n + 8, r31);
        }
        for (; n + 8 <= N; n += 8) {
            __m256 r0 = _mm256_setzero_ps();
            __m256 r1 = _mm256_setzero_ps();
            __m256 r2 = _mm256_setzero_ps();
            __m256 r3 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 b0 = _mm256_loadu_ps(B + static_cast<size_t>(k) * N + n);
                r0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b0, r0);
                r1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b0, r1);
                r2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b0, r2);
                r3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b0, r3);
            }
            _mm256_storeu_ps(c0 + n, r0);
            _mm256_storeu_ps(c1 + n, r1);
            _mm256_storeu_ps(c2 + n, r2);
            _mm256_storeu_ps(c3 + n, r3);
        }
        for (; n < N; ++n) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float bv = B[static_cast<size_t>(k) * N + n];
                s0 += a0[k] * bv;
                s1 += a1[k] * bv;
                s2 += a2[k] * bv;
                s3 += a3[k] * bv;
            }
            c0[n] = s0;
            c1[n] = s1;
            c2[n] = s2;
            c3[n] = s3;
        }
    }
    for (; m < M; ++m) {
        const float* am = A + static_cast<size_t>(m) * K;
        float* cm = C + static_cast<size_t>(m) * N;
        int n = 0;
        for (; n + 8 <= N; n += 8) {
            __m256 r0 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                r0 = _mm256_fmadd_ps(_mm256_set1_ps(am[k]),
                                     _mm256_loadu_ps(B + static_cast<size_t>(k) * N + n),
                                     r0);
            }
            _mm256_storeu_ps(cm + n, r0);
        }
        for (; n < N; ++n) {
            float s0 = 0.0f;
            for (int k = 0; k < K; ++k) {
                s0 += am[k] * B[static_cast<size_t>(k) * N + n];
            }
            cm[n] = s0;
        }
    }
}

// Compute 4-row dot products of Q_abs[q0..q0+3] against a single C_kv[j] vector
inline void dot4_avx2(
    int d_c,
    const float* __restrict__ q0,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ q3,
    const float* __restrict__ cj,
    float& out0, float& out1, float& out2, float& out3
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int r = 0;
    for (; r + 8 <= d_c; r += 8) {
        __m256 vc = _mm256_loadu_ps(cj + r);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + r), vc, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + r), vc, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + r), vc, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + r), vc, a3);
    }
    float s0 = hsum256_ps(a0);
    float s1 = hsum256_ps(a1);
    float s2 = hsum256_ps(a2);
    float s3 = hsum256_ps(a3);
    for (; r < d_c; ++r) {
        const float cv = cj[r];
        s0 += q0[r] * cv;
        s1 += q1[r] * cv;
        s2 += q2[r] * cv;
        s3 += q3[r] * cv;
    }
    out0 = s0; out1 = s1; out2 = s2; out3 = s3;
}

inline float dot1_avx2(int d_c, const float* __restrict__ q, const float* __restrict__ cj) {
    __m256 a0 = _mm256_setzero_ps();
    int r = 0;
    for (; r + 8 <= d_c; r += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + r), _mm256_loadu_ps(cj + r), a0);
    }
    float s = hsum256_ps(a0);
    for (; r < d_c; ++r) s += q[r] * cj[r];
    return s;
}

// Accumulate O_lat[0..d_c-1] = alpha * O_lat + sum_{k=0}^{bk-1} w[k] * C_kv[j0 + k]
inline void rescale_and_accum_lat_avx2(
    int d_c, int bk, float alpha,
    const float* __restrict__ w,
    const float* __restrict__ c_base,
    float* __restrict__ o_lat
) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    int r = 0;
    for (; r + 16 <= d_c; r += 16) {
        __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(o_lat + r), valpha);
        __m256 acc1 = _mm256_mul_ps(_mm256_loadu_ps(o_lat + r + 8), valpha);
        for (int k = 0; k < bk; ++k) {
            const float wk = w[k];
            if (wk == 0.0f) continue;
            const __m256 vw = _mm256_set1_ps(wk);
            const float* ck = c_base + static_cast<size_t>(k) * d_c + r;
            acc0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(ck),     acc0);
            acc1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(ck + 8), acc1);
        }
        _mm256_storeu_ps(o_lat + r,     acc0);
        _mm256_storeu_ps(o_lat + r + 8, acc1);
    }
    for (; r + 8 <= d_c; r += 8) {
        __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(o_lat + r), valpha);
        for (int k = 0; k < bk; ++k) {
            const float wk = w[k];
            if (wk == 0.0f) continue;
            const float* ck = c_base + static_cast<size_t>(k) * d_c + r;
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wk), _mm256_loadu_ps(ck), acc0);
        }
        _mm256_storeu_ps(o_lat + r, acc0);
    }
    for (; r < d_c; ++r) {
        float acc = o_lat[r] * alpha;
        for (int k = 0; k < bk; ++k) {
            acc += w[k] * c_base[static_cast<size_t>(k) * d_c + r];
        }
        o_lat[r] = acc;
    }
}

// ============================================================================
// Main v61 Kernel: Absorbed-Weight AVX2+FMA+OpenMP Multi-Head Latent Attention
//   Q:    [H, S, d_h]
//   C_kv: [S, d_c]
//   W_uk: [H, d_h, d_c]
//   W_uv: [H, d_h, d_c]
//   O:    [H, S, d_h]
// ============================================================================
inline void mla_compressed_kv_avx2_omp(
    int H, int S, int d_h, int d_c, int causal,
    const float* __restrict__ Q,
    const float* __restrict__ C_kv,
    const float* __restrict__ W_uk,
    const float* __restrict__ W_uv,
    float* __restrict__ O
) {
    if (H <= 0 || S <= 0 || d_h <= 0 || d_c <= 0 || !Q || !C_kv || !W_uk || !W_uv || !O) {
        return;
    }

    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(d_h));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // Parallelize over heads when H >= threads (common case H=8,16,32),
    // otherwise parallelize over query tiles within each head.
    const int max_t = omp_get_max_threads();
    const bool parallel_heads = (H >= max_t);

    #pragma omp parallel if(parallel_heads)
    {
        std::vector<float> q_abs(static_cast<size_t>(S) * d_c);
        std::vector<float> o_lat(static_cast<size_t>(S) * d_c);
        std::vector<float> wuv_t(static_cast<size_t>(d_c) * d_h);

        #pragma omp for schedule(static)
        for (int h = 0; h < H; ++h) {
            const float* q_h   = Q    + static_cast<size_t>(h) * S * d_h;
            const float* wuk_h = W_uk + static_cast<size_t>(h) * d_h * d_c;
            const float* wuv_h = W_uv + static_cast<size_t>(h) * d_h * d_c;
            float*       o_h   = O    + static_cast<size_t>(h) * S * d_h;

            // Step 1: Absorb W_uk[h] into Q[h] -> q_abs[S, d_c]
            gemm_4x16_avx2(S, d_c, d_h, q_h, wuk_h, q_abs.data());

            // Step 2: Online-softmax attention directly in latent space d_c
            const int n_q_tiles = (S + MLA_TILE_Q - 1) / MLA_TILE_Q;
            #pragma omp parallel for if(!parallel_heads) schedule(dynamic, 4)
            for (int qt = 0; qt < n_q_tiles; ++qt) {
                const int i0 = qt * MLA_TILE_Q;
                const int bm = std::min(MLA_TILE_Q, S - i0);
                const int max_j_end = causal ? std::min(S, i0 + bm) : S;

                float m_cur[MLA_TILE_Q];
                float l_cur[MLA_TILE_Q];
                for (int p = 0; p < bm; ++p) {
                    m_cur[p] = neg_inf;
                    l_cur[p] = 0.0f;
                    float* olp = o_lat.data() + static_cast<size_t>(i0 + p) * d_c;
                    std::fill(olp, olp + d_c, 0.0f);
                }

                float s_tile[MLA_TILE_Q][MLA_TILE_K];

                for (int j0 = 0; j0 < max_j_end; j0 += MLA_TILE_K) {
                    const int bk = std::min(MLA_TILE_K, max_j_end - j0);
                    const float* c_blk = C_kv + static_cast<size_t>(j0) * d_c;

                    if (bm == 4) {
                        const float* r0 = q_abs.data() + static_cast<size_t>(i0 + 0) * d_c;
                        const float* r1 = q_abs.data() + static_cast<size_t>(i0 + 1) * d_c;
                        const float* r2 = q_abs.data() + static_cast<size_t>(i0 + 2) * d_c;
                        const float* r3 = q_abs.data() + static_cast<size_t>(i0 + 3) * d_c;
                        for (int k = 0; k < bk; ++k) {
                            float d0, d1, d2, d3;
                            dot4_avx2(d_c, r0, r1, r2, r3, c_blk + static_cast<size_t>(k) * d_c, d0, d1, d2, d3);
                            s_tile[0][k] = d0 * inv_sqrt_dh;
                            s_tile[1][k] = d1 * inv_sqrt_dh;
                            s_tile[2][k] = d2 * inv_sqrt_dh;
                            s_tile[3][k] = d3 * inv_sqrt_dh;
                        }
                    } else {
                        for (int p = 0; p < bm; ++p) {
                            const float* rp = q_abs.data() + static_cast<size_t>(i0 + p) * d_c;
                            for (int k = 0; k < bk; ++k) {
                                s_tile[p][k] = dot1_avx2(d_c, rp, c_blk + static_cast<size_t>(k) * d_c) * inv_sqrt_dh;
                            }
                        }
                    }

                    for (int p = 0; p < bm; ++p) {
                        const int qi = i0 + p;
                        const int valid_k = causal ? std::min(bk, std::max(0, qi - j0 + 1)) : bk;
                        if (valid_k <= 0) continue;

                        float m_blk = neg_inf;
                        for (int k = 0; k < valid_k; ++k) {
                            if (s_tile[p][k] > m_blk) m_blk = s_tile[p][k];
                        }
                        const float m_new = std::max(m_cur[p], m_blk);
                        const float alpha = (m_cur[p] == neg_inf) ? 0.0f : std::exp(m_cur[p] - m_new);
                        float l_blk = 0.0f;
                        for (int k = 0; k < valid_k; ++k) {
                            const float w = std::exp(s_tile[p][k] - m_new);
                            s_tile[p][k] = w;
                            l_blk += w;
                        }
                        m_cur[p] = m_new;
                        l_cur[p] = l_cur[p] * alpha + l_blk;

                        float* olp = o_lat.data() + static_cast<size_t>(qi) * d_c;
                        rescale_and_accum_lat_avx2(d_c, valid_k, alpha, s_tile[p], c_blk, olp);
                    }
                }

                // Finalize softmax normalization on o_lat[i0..i0+bm-1]
                for (int p = 0; p < bm; ++p) {
                    const float inv_l = (l_cur[p] > 0.0f) ? (1.0f / l_cur[p]) : 0.0f;
                    const __m256 vinv = _mm256_set1_ps(inv_l);
                    float* olp = o_lat.data() + static_cast<size_t>(i0 + p) * d_c;
                    int r = 0;
                    for (; r + 8 <= d_c; r += 8) {
                        _mm256_storeu_ps(olp + r, _mm256_mul_ps(_mm256_loadu_ps(olp + r), vinv));
                    }
                    for (; r < d_c; ++r) olp[r] *= inv_l;
                }
            }

            // Step 3: Transpose W_uv[h] ([d_h, d_c] -> [d_c, d_h]) and project O[h] = o_lat @ W_uv^T
            for (int d = 0; d < d_h; ++d) {
                const float* src = wuv_h + static_cast<size_t>(d) * d_c;
                for (int r = 0; r < d_c; ++r) {
                    wuv_t[static_cast<size_t>(r) * d_h + d] = src[r];
                }
            }
            gemm_4x16_avx2(S, d_h, d_c, o_lat.data(), wuv_t.data(), o_h);
        }
    }
}

} // namespace northstar::kernels::v61
