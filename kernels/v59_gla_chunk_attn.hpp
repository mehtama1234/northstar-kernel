#pragma once
// v59_gla_chunk_attn:
// AVX2 + FMA + OpenMP Chunked Gated Linear Attention (GLA / RetNet, chunk size Q=64).
//
// Implements the 3-stage chunked GLA decomposition per chunk c of length q <= Q=64:
//   0. Cumulative decay G_pos[i, k] = prod_{u=0}^{i} g[u, k] = exp(sum_{u=0}^{i} log(g[u, k]))
//      and inverse G_inv[i, k] = 1 / G_pos[i, k] (fused AVX2 pass with exact sequential
//      AVX2 fallback if any decay product drops below 1e-12f or g <= 0).
//      Q_scaled[i, k] = Q[i, k] * G_pos[i, k]
//      K_scaled[j, k] = K[j, k] * G_inv[j, k]
//   1. Intra-chunk causal masked GEMM:
//        A[i, j] = dot(Q_scaled[i], K_scaled[j])   (0 <= j <= i < q, 0 for j > i)
//        O_chunk = A @ V_chunk                     (4x16 AVX2/FMA register-tiled GEMM)
//   2. Off-diagonal inter-chunk state readout fused into O_chunk:
//        O_chunk += Q_scaled @ S_cur               (4x16 AVX2/FMA register-tiled GEMM)
//   3. Inter-chunk KV-state prefix update (L1/L2-resident S_cur [D_k, D_v]):
//        G_end[k] = G_pos[q - 1, k]
//        S_cur[k, :] *= G_end[k]
//        K_state_T[k, j] = K_scaled[j, k] * G_end[k]
//        S_cur += K_state_T @ V_chunk              (4x16 AVX2/FMA register-tiled GEMM)
//
// Layouts (head-major, row-major):
//   Q:       [H, L, D_k]
//   K:       [H, L, D_k]
//   V:       [H, L, D_v]
//   G:       [H, L, D_k]   (per-token, per-key-dim decay gate in [0, 1])
//   S_init:  [H, D_k, D_v] (optional, nullable -> 0)
//   O:       [H, L, D_v]
//   S_final: [H, D_k, D_v] (optional, nullable -> ignored)
//
// Full odd-shape support (arbitrary H, L, D_k, D_v including L < 64, L % 64 != 0,
// odd D_k/D_v, exact g=0 resets, nullable S_init/S_final) — ASan+UBSan clean.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v59 {

static constexpr int GLA_CHUNK_Q = 64;

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float dot_f32_avx2(const float* a, const float* b, int K) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),     _mm256_loadu_ps(b + k),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; k + 8 <= K; k += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; k < K; ++k) s += a[k] * b[k];
    return s;
}

inline void dot1x4_f32_avx2(
    const float* q_row,
    const float* k0, const float* k1, const float* k2, const float* k3,
    int K,
    float& s0, float& s1, float& s2, float& s3
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 vq = _mm256_loadu_ps(q_row + k);
        a0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k0 + k), a0);
        a1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k1 + k), a1);
        a2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k2 + k), a2);
        a3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k3 + k), a3);
    }
    s0 = hsum256_ps(a0);
    s1 = hsum256_ps(a1);
    s2 = hsum256_ps(a2);
    s3 = hsum256_ps(a3);
    for (; k < K; ++k) {
        const float qv = q_row[k];
        s0 += qv * k0[k];
        s1 += qv * k1[k];
        s2 += qv * k2[k];
        s3 += qv * k3[k];
    }
}

// 4x16 AVX2/FMA register-tiled GEMM:
//   C_out[M, N] = beta * C_out[M, N] + A[M, K] @ B[K, N]
template <bool LowerTri>
inline void gemm_4x16_avx2(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float beta
) {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const int k_lim = LowerTri ? std::min(K, i + 4) : K;
        const float* a0 = A + static_cast<size_t>(i + 0) * lda;
        const float* a1 = A + static_cast<size_t>(i + 1) * lda;
        const float* a2 = A + static_cast<size_t>(i + 2) * lda;
        const float* a3 = A + static_cast<size_t>(i + 3) * lda;
        float* c0 = C + static_cast<size_t>(i + 0) * ldc;
        float* c1 = C + static_cast<size_t>(i + 1) * ldc;
        float* c2 = C + static_cast<size_t>(i + 2) * ldc;
        float* c3 = C + static_cast<size_t>(i + 3) * ldc;

        int j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256 r00, r01, r10, r11, r20, r21, r30, r31;
            if (beta == 0.0f) {
                r00 = _mm256_setzero_ps(); r01 = _mm256_setzero_ps();
                r10 = _mm256_setzero_ps(); r11 = _mm256_setzero_ps();
                r20 = _mm256_setzero_ps(); r21 = _mm256_setzero_ps();
                r30 = _mm256_setzero_ps(); r31 = _mm256_setzero_ps();
            } else if (beta == 1.0f) {
                r00 = _mm256_loadu_ps(c0 + j); r01 = _mm256_loadu_ps(c0 + j + 8);
                r10 = _mm256_loadu_ps(c1 + j); r11 = _mm256_loadu_ps(c1 + j + 8);
                r20 = _mm256_loadu_ps(c2 + j); r21 = _mm256_loadu_ps(c2 + j + 8);
                r30 = _mm256_loadu_ps(c3 + j); r31 = _mm256_loadu_ps(c3 + j + 8);
            } else {
                const __m256 vb = _mm256_set1_ps(beta);
                r00 = _mm256_mul_ps(_mm256_loadu_ps(c0 + j), vb);
                r01 = _mm256_mul_ps(_mm256_loadu_ps(c0 + j + 8), vb);
                r10 = _mm256_mul_ps(_mm256_loadu_ps(c1 + j), vb);
                r11 = _mm256_mul_ps(_mm256_loadu_ps(c1 + j + 8), vb);
                r20 = _mm256_mul_ps(_mm256_loadu_ps(c2 + j), vb);
                r21 = _mm256_mul_ps(_mm256_loadu_ps(c2 + j + 8), vb);
                r30 = _mm256_mul_ps(_mm256_loadu_ps(c3 + j), vb);
                r31 = _mm256_mul_ps(_mm256_loadu_ps(c3 + j + 8), vb);
            }

            for (int k = 0; k < k_lim; ++k) {
                const float* bk = B + static_cast<size_t>(k) * ldb + j;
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

            _mm256_storeu_ps(c0 + j, r00); _mm256_storeu_ps(c0 + j + 8, r01);
            _mm256_storeu_ps(c1 + j, r10); _mm256_storeu_ps(c1 + j + 8, r11);
            _mm256_storeu_ps(c2 + j, r20); _mm256_storeu_ps(c2 + j + 8, r21);
            _mm256_storeu_ps(c3 + j, r30); _mm256_storeu_ps(c3 + j + 8, r31);
        }

        for (; j + 8 <= N; j += 8) {
            __m256 r0, r1, r2, r3;
            if (beta == 0.0f) {
                r0 = _mm256_setzero_ps(); r1 = _mm256_setzero_ps();
                r2 = _mm256_setzero_ps(); r3 = _mm256_setzero_ps();
            } else if (beta == 1.0f) {
                r0 = _mm256_loadu_ps(c0 + j); r1 = _mm256_loadu_ps(c1 + j);
                r2 = _mm256_loadu_ps(c2 + j); r3 = _mm256_loadu_ps(c3 + j);
            } else {
                const __m256 vb = _mm256_set1_ps(beta);
                r0 = _mm256_mul_ps(_mm256_loadu_ps(c0 + j), vb);
                r1 = _mm256_mul_ps(_mm256_loadu_ps(c1 + j), vb);
                r2 = _mm256_mul_ps(_mm256_loadu_ps(c2 + j), vb);
                r3 = _mm256_mul_ps(_mm256_loadu_ps(c3 + j), vb);
            }

            for (int k = 0; k < k_lim; ++k) {
                __m256 b0 = _mm256_loadu_ps(B + static_cast<size_t>(k) * ldb + j);
                r0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b0, r0);
                r1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b0, r1);
                r2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b0, r2);
                r3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b0, r3);
            }

            _mm256_storeu_ps(c0 + j, r0);
            _mm256_storeu_ps(c1 + j, r1);
            _mm256_storeu_ps(c2 + j, r2);
            _mm256_storeu_ps(c3 + j, r3);
        }

        for (; j < N; ++j) {
            float s0 = (beta == 0.0f) ? 0.0f : (beta * c0[j]);
            float s1 = (beta == 0.0f) ? 0.0f : (beta * c1[j]);
            float s2 = (beta == 0.0f) ? 0.0f : (beta * c2[j]);
            float s3 = (beta == 0.0f) ? 0.0f : (beta * c3[j]);
            for (int k = 0; k < k_lim; ++k) {
                const float bv = B[static_cast<size_t>(k) * ldb + j];
                s0 += a0[k] * bv;
                s1 += a1[k] * bv;
                s2 += a2[k] * bv;
                s3 += a3[k] * bv;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }

    for (; i < M; ++i) {
        const int k_lim = LowerTri ? std::min(K, i + 1) : K;
        const float* ai = A + static_cast<size_t>(i) * lda;
        float* ci = C + static_cast<size_t>(i) * ldc;

        int j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256 r = (beta == 0.0f) ? _mm256_setzero_ps()
                     : (beta == 1.0f) ? _mm256_loadu_ps(ci + j)
                                      : _mm256_mul_ps(_mm256_loadu_ps(ci + j), _mm256_set1_ps(beta));
            for (int k = 0; k < k_lim; ++k) {
                r = _mm256_fmadd_ps(_mm256_set1_ps(ai[k]), _mm256_loadu_ps(B + static_cast<size_t>(k) * ldb + j), r);
            }
            _mm256_storeu_ps(ci + j, r);
        }
        for (; j < N; ++j) {
            float s = (beta == 0.0f) ? 0.0f : (beta * ci[j]);
            for (int k = 0; k < k_lim; ++k) {
                s += ai[k] * B[static_cast<size_t>(k) * ldb + j];
            }
            ci[j] = s;
        }
    }
}

// Exact AVX2 sequential fallback for chunks with zero or extreme decay (G_end < 1e-12f).
inline void gla_chunk_sequential_avx2(
    int q, int D_k, int D_v,
    const float* Q_c,
    const float* K_c,
    const float* V_c,
    const float* G_c,
    float* S_cur,
    float* O_c
) {
    for (int t = 0; t < q; ++t) {
        const float* q_t = Q_c + static_cast<size_t>(t) * D_k;
        const float* k_t = K_c + static_cast<size_t>(t) * D_k;
        const float* g_t = G_c + static_cast<size_t>(t) * D_k;
        const float* v_t = V_c + static_cast<size_t>(t) * D_v;
        float* o_t       = O_c + static_cast<size_t>(t) * D_v;

        std::memset(o_t, 0, static_cast<size_t>(D_v) * sizeof(float));

        for (int k = 0; k < D_k; ++k) {
            const float g_tk = g_t[k];
            const float k_tk = k_t[k];
            const float q_tk = q_t[k];
            float* s_row = S_cur + static_cast<size_t>(k) * D_v;

            const __m256 vg = _mm256_set1_ps(g_tk);
            const __m256 vk = _mm256_set1_ps(k_tk);
            const __m256 vq = _mm256_set1_ps(q_tk);
            int v = 0;
            for (; v + 8 <= D_v; v += 8) {
                __m256 vs = _mm256_loadu_ps(s_row + v);
                __m256 vv = _mm256_loadu_ps(v_t + v);
                __m256 vs_new = _mm256_fmadd_ps(vk, vv, _mm256_mul_ps(vg, vs));
                _mm256_storeu_ps(s_row + v, vs_new);
                __m256 vo = _mm256_loadu_ps(o_t + v);
                _mm256_storeu_ps(o_t + v, _mm256_fmadd_ps(vq, vs_new, vo));
            }
            for (; v < D_v; ++v) {
                const float s_new = g_tk * s_row[v] + k_tk * v_t[v];
                s_row[v] = s_new;
                o_t[v] += q_tk * s_new;
            }
        }
    }
}

inline void gla_chunk_attn_fp32_avx2_omp(
    int H, int L, int D_k, int D_v,
    const float* Q,
    const float* K,
    const float* V,
    const float* G,
    const float* S_init,
    float* O,
    float* S_final
) {
    if (H <= 0 || L <= 0 || D_k <= 0 || D_v <= 0 || !Q || !K || !V || !G || !O) {
        return;
    }

    const size_t qk_head_stride = static_cast<size_t>(L) * D_k;
    const size_t v_head_stride  = static_cast<size_t>(L) * D_v;
    const size_t s_head_stride  = static_cast<size_t>(D_k) * D_v;
    const int num_chunks = (L + GLA_CHUNK_Q - 1) / GLA_CHUNK_Q;

    #pragma omp parallel if (H > 1)
    {
        std::vector<float> S_cur(s_head_stride, 0.0f);
        std::vector<float> G_pos(static_cast<size_t>(GLA_CHUNK_Q) * D_k, 0.0f);
        std::vector<float> G_inv(static_cast<size_t>(GLA_CHUNK_Q) * D_k, 0.0f);
        std::vector<float> Q_scaled(static_cast<size_t>(GLA_CHUNK_Q) * D_k, 0.0f);
        std::vector<float> K_scaled(static_cast<size_t>(GLA_CHUNK_Q) * D_k, 0.0f);
        std::vector<float> K_state_T(static_cast<size_t>(D_k) * GLA_CHUNK_Q, 0.0f);
        std::vector<float> A(static_cast<size_t>(GLA_CHUNK_Q) * GLA_CHUNK_Q, 0.0f);

        #pragma omp for schedule(static)
        for (int h = 0; h < H; ++h) {
            if (S_init) {
                std::memcpy(S_cur.data(), S_init + static_cast<size_t>(h) * s_head_stride,
                            s_head_stride * sizeof(float));
            } else {
                std::fill(S_cur.begin(), S_cur.end(), 0.0f);
            }

            const float* q_h = Q + static_cast<size_t>(h) * qk_head_stride;
            const float* k_h = K + static_cast<size_t>(h) * qk_head_stride;
            const float* g_h = G + static_cast<size_t>(h) * qk_head_stride;
            const float* v_h = V + static_cast<size_t>(h) * v_head_stride;
            float* o_h       = O + static_cast<size_t>(h) * v_head_stride;

            for (int c = 0; c < num_chunks; ++c) {
                const int t0 = c * GLA_CHUNK_Q;
                const int q  = std::min(GLA_CHUNK_Q, L - t0);

                const float* Q_c = q_h + static_cast<size_t>(t0) * D_k;
                const float* K_c = k_h + static_cast<size_t>(t0) * D_k;
                const float* G_c = g_h + static_cast<size_t>(t0) * D_k;
                const float* V_c = v_h + static_cast<size_t>(t0) * D_v;
                float* O_c       = o_h + static_cast<size_t>(t0) * D_v;

                // Stage 0: Cumulative decay G_pos[i, k] = prod_{u=0}^{i} g[u, k]
                // Track minimum decay product to guard against FP32 underflow or g == 0.
                float min_g_prod = 1.0f;
                {
                    float* gp0 = G_pos.data();
                    for (int k = 0; k < D_k; ++k) {
                        const float gv = G_c[k];
                        gp0[k] = gv;
                        if (gv < min_g_prod) min_g_prod = gv;
                    }
                    for (int i = 1; i < q; ++i) {
                        const float* gp_prev = G_pos.data() + static_cast<size_t>(i - 1) * D_k;
                        const float* g_row   = G_c + static_cast<size_t>(i) * D_k;
                        float* gp_cur        = G_pos.data() + static_cast<size_t>(i) * D_k;

                        __m256 vmin = _mm256_set1_ps(min_g_prod);
                        int k = 0;
                        for (; k + 8 <= D_k; k += 8) {
                            __m256 vp = _mm256_mul_ps(_mm256_loadu_ps(gp_prev + k), _mm256_loadu_ps(g_row + k));
                            _mm256_storeu_ps(gp_cur + k, vp);
                            vmin = _mm256_min_ps(vmin, vp);
                        }
                        alignas(32) float tmp[8];
                        _mm256_store_ps(tmp, vmin);
                        for (int u = 0; u < 8; ++u) {
                            if (tmp[u] < min_g_prod) min_g_prod = tmp[u];
                        }
                        for (; k < D_k; ++k) {
                            const float p = gp_prev[k] * g_row[k];
                            gp_cur[k] = p;
                            if (p < min_g_prod) min_g_prod = p;
                        }
                    }
                }

                if (min_g_prod < 1e-12f) {
                    // Exact AVX2 sequential fallback for chunks with zero or extreme decay
                    gla_chunk_sequential_avx2(q, D_k, D_v, Q_c, K_c, V_c, G_c, S_cur.data(), O_c);
                    continue;
                }

                // Fused scaling: Q_scaled = Q * G_pos, G_inv = 1 / G_pos, K_scaled = K * G_inv
                const __m256 vones = _mm256_set1_ps(1.0f);
                for (int i = 0; i < q; ++i) {
                    const float* q_row  = Q_c + static_cast<size_t>(i) * D_k;
                    const float* k_row  = K_c + static_cast<size_t>(i) * D_k;
                    const float* gp_row = G_pos.data() + static_cast<size_t>(i) * D_k;
                    float* gi_row       = G_inv.data() + static_cast<size_t>(i) * D_k;
                    float* qs_row       = Q_scaled.data() + static_cast<size_t>(i) * D_k;
                    float* ks_row       = K_scaled.data() + static_cast<size_t>(i) * D_k;

                    int k = 0;
                    for (; k + 8 <= D_k; k += 8) {
                        __m256 vgp = _mm256_loadu_ps(gp_row + k);
                        __m256 vgi = _mm256_div_ps(vones, vgp);
                        _mm256_storeu_ps(gi_row + k, vgi);
                        _mm256_storeu_ps(qs_row + k, _mm256_mul_ps(_mm256_loadu_ps(q_row + k), vgp));
                        _mm256_storeu_ps(ks_row + k, _mm256_mul_ps(_mm256_loadu_ps(k_row + k), vgi));
                    }
                    for (; k < D_k; ++k) {
                        const float gp = gp_row[k];
                        const float gi = 1.0f / gp;
                        gi_row[k] = gi;
                        qs_row[k] = q_row[k] * gp;
                        ks_row[k] = k_row[k] * gi;
                    }
                }

                // Stage 1: Intra-chunk causal lower-triangular A[i, j] = dot(Q_scaled[i], K_scaled[j])
                for (int i = 0; i < q; ++i) {
                    const float* qs_i = Q_scaled.data() + static_cast<size_t>(i) * D_k;
                    float* a_row = A.data() + static_cast<size_t>(i) * q;
                    int j = 0;
                    for (; j + 4 <= i + 1; j += 4) {
                        const float* ks0 = K_scaled.data() + static_cast<size_t>(j + 0) * D_k;
                        const float* ks1 = K_scaled.data() + static_cast<size_t>(j + 1) * D_k;
                        const float* ks2 = K_scaled.data() + static_cast<size_t>(j + 2) * D_k;
                        const float* ks3 = K_scaled.data() + static_cast<size_t>(j + 3) * D_k;
                        dot1x4_f32_avx2(qs_i, ks0, ks1, ks2, ks3, D_k,
                                        a_row[j + 0], a_row[j + 1], a_row[j + 2], a_row[j + 3]);
                    }
                    for (; j <= i; ++j) {
                        const float* ks_j = K_scaled.data() + static_cast<size_t>(j) * D_k;
                        a_row[j] = dot_f32_avx2(qs_i, ks_j, D_k);
                    }
                    for (; j < q; ++j) {
                        a_row[j] = 0.0f;
                    }
                }

                // Intra-chunk output: O_c = A @ V_c (lower-triangular 4x16 AVX2/FMA GEMM)
                gemm_4x16_avx2<true>(q, D_v, q, A.data(), q, V_c, D_v, O_c, D_v, 0.0f);

                // Stage 2: Off-diagonal inter-chunk state readout: O_c += Q_scaled @ S_cur
                gemm_4x16_avx2<false>(q, D_v, D_k, Q_scaled.data(), D_k, S_cur.data(), D_v, O_c, D_v, 1.0f);

                // Stage 3: Inter-chunk KV-state update
                //   S_cur[k, :] *= G_end[k]
                //   K_state_T[k, j] = K_scaled[j, k] * G_end[k]
                //   S_cur += K_state_T @ V_c
                const float* G_end = G_pos.data() + static_cast<size_t>(q - 1) * D_k;
                for (int k = 0; k < D_k; ++k) {
                    const float ge = G_end[k];
                    const __m256 vge = _mm256_set1_ps(ge);
                    float* s_row = S_cur.data() + static_cast<size_t>(k) * D_v;
                    int v = 0;
                    for (; v + 8 <= D_v; v += 8) {
                        _mm256_storeu_ps(s_row + v, _mm256_mul_ps(_mm256_loadu_ps(s_row + v), vge));
                    }
                    for (; v < D_v; ++v) {
                        s_row[v] *= ge;
                    }
                }

                for (int j = 0; j < q; ++j) {
                    const float* ks_j = K_scaled.data() + static_cast<size_t>(j) * D_k;
                    for (int k = 0; k < D_k; ++k) {
                        K_state_T[static_cast<size_t>(k) * q + j] = ks_j[k] * G_end[k];
                    }
                }

                gemm_4x16_avx2<false>(D_k, D_v, q, K_state_T.data(), q, V_c, D_v, S_cur.data(), D_v, 1.0f);
            }

            if (S_final) {
                std::memcpy(S_final + static_cast<size_t>(h) * s_head_stride, S_cur.data(),
                            s_head_stride * sizeof(float));
            }
        }
    }
}

} // namespace northstar::kernels::v59
