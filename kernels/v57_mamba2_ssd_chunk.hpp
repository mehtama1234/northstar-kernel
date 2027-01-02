#pragma once
// v57_mamba2_ssd_chunk:
// AVX2 + FMA + OpenMP Chunked State-Space Dual (SSD / Mamba-2) Kernel (chunk size Q=64).
//
// Implements the 3-stage Mamba-2 SSD decomposition per chunk c of length q <= Q=64:
//   1. Intra-chunk causal lower-triangular masked GEMM:
//        M[i, j] = L_mask[i, j] * dot(C[i], B[j])   (0 <= j <= i < q)
//        Y_chunk = D_h * X_chunk + M @ X_chunk      (4x16 AVX2/FMA register-tiled GEMM)
//   2. Off-diagonal inter-chunk state contribution fused into Y_chunk:
//        Y_chunk += (d_i * C_chunk) @ H_cur         (4x16 AVX2/FMA register-tiled GEMM)
//   3. Per-chunk state update (inter-chunk prefix state pass, L1/L2-resident H_cur):
//        H_cur = A_c * H_cur + (e_j * B_chunk)^T @ X_chunk
//
// Layouts (head-major, row-major):
//   X:       [H, L, P]
//   B:       [H, L, N]
//   C:       [H, L, N]
//   a:       [H, L]       (per-token scalar decay factor in [0, 1])
//   D_skip:  [H]          (optional, nullable -> 0)
//   h_init:  [H, N, P]    (optional, nullable -> 0)
//   Y:       [H, L, P]
//   h_final: [H, N, P]    (optional, nullable -> ignored)
//
// Full odd-shape support (arbitrary H, L, P, N including L < 64, L % 64 != 0,
// odd P and N, nullable D_skip/h_init/h_final) — ASan+UBSan clean.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v57 {

static constexpr int SSD_CHUNK_Q = 64;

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

// 4-way dot: compute dot(c_row, b0..b3) simultaneously, reusing c_row in registers.
inline void dot1x4_f32_avx2(
    const float* c_row,
    const float* b0, const float* b1, const float* b2, const float* b3,
    int K,
    float& s0, float& s1, float& s2, float& s3
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 vc = _mm256_loadu_ps(c_row + k);
        a0 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(b0 + k), a0);
        a1 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(b1 + k), a1);
        a2 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(b2 + k), a2);
        a3 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(b3 + k), a3);
    }
    s0 = hsum256_ps(a0);
    s1 = hsum256_ps(a1);
    s2 = hsum256_ps(a2);
    s3 = hsum256_ps(a3);
    for (; k < K; ++k) {
        const float cv = c_row[k];
        s0 += cv * b0[k];
        s1 += cv * b1[k];
        s2 += cv * b2[k];
        s3 += cv * b3[k];
    }
}

// 4x16 AVX2/FMA register-tiled GEMM:
//   C_out[M, N] = beta * C_out[M, N] + A[M, K] @ B[K, N]
// Optional lower-triangular mode (lower_tri=true, assumes M==K): for row block [i0..i0+3],
// only iterates k in [0, min(K, i0 + rows_in_block)).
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

    // Remainder rows (< 4)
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

inline void mamba2_ssd_chunk_fp32_avx2_omp(
    int H, int L, int P, int N,
    const float* X,
    const float* B,
    const float* C,
    const float* a,
    const float* D_skip,
    const float* h_init,
    float* Y,
    float* h_final
) {
    if (H <= 0 || L <= 0 || P <= 0 || N <= 0 || !X || !B || !C || !a || !Y) {
        return;
    }

    const size_t x_head_stride = static_cast<size_t>(L) * P;
    const size_t bc_head_stride = static_cast<size_t>(L) * N;
    const size_t h_head_stride = static_cast<size_t>(N) * P;
    const int num_chunks = (L + SSD_CHUNK_Q - 1) / SSD_CHUNK_Q;

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; ++h) {
        const float* x_h = X + static_cast<size_t>(h) * x_head_stride;
        const float* b_h = B + static_cast<size_t>(h) * bc_head_stride;
        const float* c_h = C + static_cast<size_t>(h) * bc_head_stride;
        const float* a_h = a + static_cast<size_t>(h) * L;
        float* y_h = Y + static_cast<size_t>(h) * x_head_stride;
        const float d_h = D_skip ? D_skip[h] : 0.0f;

        // Per-thread L1/L2-resident scratchpads
        std::vector<float> H_cur(h_head_stride, 0.0f);
        if (h_init) {
            std::memcpy(H_cur.data(), h_init + static_cast<size_t>(h) * h_head_stride,
                        h_head_stride * sizeof(float));
        }

        std::vector<float> M_mat(static_cast<size_t>(SSD_CHUNK_Q) * SSD_CHUNK_Q, 0.0f);
        std::vector<float> d_vec(static_cast<size_t>(SSD_CHUNK_Q), 0.0f);
        std::vector<float> e_vec(static_cast<size_t>(SSD_CHUNK_Q), 0.0f);
        std::vector<float> C_scaled(static_cast<size_t>(SSD_CHUNK_Q) * N, 0.0f);
        std::vector<float> Bt_scaled(static_cast<size_t>(N) * SSD_CHUNK_Q, 0.0f);

        for (int c = 0; c < num_chunks; ++c) {
            const int t0 = c * SSD_CHUNK_Q;
            const int q = std::min(SSD_CHUNK_Q, L - t0);
            const float* x_c = x_h + static_cast<size_t>(t0) * P;
            const float* b_c = b_h + static_cast<size_t>(t0) * N;
            const float* c_c = c_h + static_cast<size_t>(t0) * N;
            const float* a_c = a_h + t0;
            float* y_c = y_h + static_cast<size_t>(t0) * P;

            // -----------------------------------------------------------------
            // Step 0: Exact FP64 cumulative decays within chunk (handles a_t=0)
            //   d_vec[i] = prod_{k=0..i} a_c[k]
            //   e_vec[j] = prod_{k=j+1..q-1} a_c[k]
            //   A_chunk  = d_vec[q-1]
            // -----------------------------------------------------------------
            {
                double prod_d = 1.0;
                for (int i = 0; i < q; ++i) {
                    prod_d *= static_cast<double>(a_c[i]);
                    d_vec[static_cast<size_t>(i)] = static_cast<float>(prod_d);
                }
                double prod_e = 1.0;
                e_vec[static_cast<size_t>(q - 1)] = 1.0f;
                for (int j = q - 2; j >= 0; --j) {
                    prod_e *= static_cast<double>(a_c[j + 1]);
                    e_vec[static_cast<size_t>(j)] = static_cast<float>(prod_e);
                }
            }
            const float A_chunk = d_vec[static_cast<size_t>(q - 1)];

            // -----------------------------------------------------------------
            // Step 1a: Intra-chunk causal lower-triangular masked matrix
            //   M[i, j] = L[i, j] * dot(C[i], B[j]) for 0 <= j <= i < q
            //   M[i, j] = 0 for j > i
            // -----------------------------------------------------------------
            for (int i = 0; i < q; ++i) {
                float* m_row = M_mat.data() + static_cast<size_t>(i) * q;
                const float* ci = c_c + static_cast<size_t>(i) * N;

                // Compute exact FP64 lower-triangular decay L[i, j] for j <= i
                float l_row[SSD_CHUNK_Q];
                l_row[i] = 1.0f;
                double prod_l = 1.0;
                for (int j = i - 1; j >= 0; --j) {
                    prod_l *= static_cast<double>(a_c[j + 1]);
                    l_row[j] = static_cast<float>(prod_l);
                }

                int j = 0;
                for (; j + 4 <= i + 1; j += 4) {
                    float s0, s1, s2, s3;
                    dot1x4_f32_avx2(
                        ci,
                        b_c + static_cast<size_t>(j + 0) * N,
                        b_c + static_cast<size_t>(j + 1) * N,
                        b_c + static_cast<size_t>(j + 2) * N,
                        b_c + static_cast<size_t>(j + 3) * N,
                        N, s0, s1, s2, s3
                    );
                    m_row[j + 0] = l_row[j + 0] * s0;
                    m_row[j + 1] = l_row[j + 1] * s1;
                    m_row[j + 2] = l_row[j + 2] * s2;
                    m_row[j + 3] = l_row[j + 3] * s3;
                }
                for (; j <= i; ++j) {
                    m_row[j] = l_row[j] * dot_f32_avx2(ci, b_c + static_cast<size_t>(j) * N, N);
                }
                for (; j < q; ++j) {
                    m_row[j] = 0.0f;
                }
            }

            // -----------------------------------------------------------------
            // Step 1b: Intra-chunk output Y_c = D_h * X_c + M @ X_c
            // -----------------------------------------------------------------
            if (d_h != 0.0f) {
                const __m256 vd = _mm256_set1_ps(d_h);
                const size_t total = static_cast<size_t>(q) * P;
                size_t idx = 0;
                for (; idx + 8 <= total; idx += 8) {
                    _mm256_storeu_ps(y_c + idx, _mm256_mul_ps(vd, _mm256_loadu_ps(x_c + idx)));
                }
                for (; idx < total; ++idx) {
                    y_c[idx] = d_h * x_c[idx];
                }
                gemm_4x16_avx2<true>(q, P, q, M_mat.data(), q, x_c, P, y_c, P, 1.0f);
            } else {
                gemm_4x16_avx2<true>(q, P, q, M_mat.data(), q, x_c, P, y_c, P, 0.0f);
            }

            // -----------------------------------------------------------------
            // Step 2: Off-diagonal inter-chunk state contribution fused into Y_c
            //   Y_c += (d_i * C_c) @ H_cur
            // -----------------------------------------------------------------
            if (c > 0 || h_init != nullptr) {
                for (int i = 0; i < q; ++i) {
                    const float di = d_vec[static_cast<size_t>(i)];
                    const __m256 vdi = _mm256_set1_ps(di);
                    const float* ci = c_c + static_cast<size_t>(i) * N;
                    float* cs = C_scaled.data() + static_cast<size_t>(i) * N;
                    int n = 0;
                    for (; n + 8 <= N; n += 8) {
                        _mm256_storeu_ps(cs + n, _mm256_mul_ps(vdi, _mm256_loadu_ps(ci + n)));
                    }
                    for (; n < N; ++n) {
                        cs[n] = di * ci[n];
                    }
                }
                gemm_4x16_avx2<false>(q, P, N, C_scaled.data(), N, H_cur.data(), P, y_c, P, 1.0f);
            }

            // -----------------------------------------------------------------
            // Step 3: Per-chunk final state update (inter-chunk prefix state pass)
            //   H_cur = A_chunk * H_cur + (e_j * B_c)^T @ X_c
            // -----------------------------------------------------------------
            if (c + 1 < num_chunks || h_final != nullptr) {
                for (int j = 0; j < q; ++j) {
                    const float ej = e_vec[static_cast<size_t>(j)];
                    const float* bj = b_c + static_cast<size_t>(j) * N;
                    for (int n = 0; n < N; ++n) {
                        Bt_scaled[static_cast<size_t>(n) * q + j] = ej * bj[n];
                    }
                }
                const float state_beta = (c > 0 || h_init != nullptr) ? A_chunk : 0.0f;
                gemm_4x16_avx2<false>(N, P, q, Bt_scaled.data(), q, x_c, P, H_cur.data(), P, state_beta);
            }
        }

        if (h_final) {
            std::memcpy(h_final + static_cast<size_t>(h) * h_head_stride, H_cur.data(),
                        h_head_stride * sizeof(float));
        }
    }
}

} // namespace northstar::kernels::v57
