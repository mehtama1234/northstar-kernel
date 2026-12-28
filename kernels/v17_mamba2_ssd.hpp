#pragma once
// NorthStar-Kernel v6.0 Track 1:
//   Mamba-2 Linear-Time State-Space Dual (SSD) & Recurrent Decode Kernel (AVX2 + FMA + OpenMP)
//
// Model configuration:
//   num_heads (H) = 16, head_dim (P) = 64, state_dim (N) = 64, CHUNK_SIZE (Q) = 64
//   Constant O(1) recurrent state size: H * P * N * 4 B = 16 * 64 * 64 * 4 B = 256 KiB
//   regardless of sequence length L!
//
// Kernels:
//   1. mamba2_step_decode_avx2_omp:
//      Single-token (L = 1) O(1)-state recurrent decode step.
//      Vectorized across state_dim = 64 using 8 ymm registers per head_dim row p,
//      parallelized across num_heads = 16 with OpenMP.
//   2. mamba2_chunk_ssd_avx2_omp:
//      Chunked State-Space Duality (SSD, Dao & Gu 2024) prefill (CHUNK_SIZE = 64).
//      Decomposes linear recurrence into L1-resident 6x16 AVX2+FMA GEMM microkernels:
//        - Intra-chunk causal quadratic matrix:
//            M[i, j] = (C_i . B_j) * exp(cum_a[i] - cum_a[j]) * dt_j   for j <= i, else 0
//            Y_intra = M @ X_c + D_skip[h] * X_c   (lower-triangular k-skipping)
//        - Inter-chunk state-to-output:
//            Y_inter = C_weighted @ h_c^T          where C_weighted[i, :] = exp(cum_a[i]) * C_c[i, :]
//        - Inter-chunk state propagation:
//            h_{c+1} = decay_chunk * h_c + X_c^T @ B_weighted
//            where B_weighted[j, :] = exp(cum_a[Q-1] - cum_a[j]) * dt_j * B_c[j, :]
//      Parallelized across independent heads h in [0..H-1] with OpenMP.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v17 {

constexpr int MAMBA2_CHUNK_SIZE = 64;

namespace detail {

// Fast horizontal sum of 8 floats in a __m256 register.
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// In-register 8x8 FP32 matrix transpose using AVX2 unpack/shuffle/permute.
static inline void transpose_8x8_avx2(
    const float* __restrict src, int lds,
    float* __restrict dst, int ldd
) {
    __m256 r0 = _mm256_loadu_ps(src + 0 * lds);
    __m256 r1 = _mm256_loadu_ps(src + 1 * lds);
    __m256 r2 = _mm256_loadu_ps(src + 2 * lds);
    __m256 r3 = _mm256_loadu_ps(src + 3 * lds);
    __m256 r4 = _mm256_loadu_ps(src + 4 * lds);
    __m256 r5 = _mm256_loadu_ps(src + 5 * lds);
    __m256 r6 = _mm256_loadu_ps(src + 6 * lds);
    __m256 r7 = _mm256_loadu_ps(src + 7 * lds);

    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(dst + 0 * ldd, _mm256_permute2f128_ps(u0, u4, 0x20));
    _mm256_storeu_ps(dst + 1 * ldd, _mm256_permute2f128_ps(u1, u5, 0x20));
    _mm256_storeu_ps(dst + 2 * ldd, _mm256_permute2f128_ps(u2, u6, 0x20));
    _mm256_storeu_ps(dst + 3 * ldd, _mm256_permute2f128_ps(u3, u7, 0x20));
    _mm256_storeu_ps(dst + 4 * ldd, _mm256_permute2f128_ps(u0, u4, 0x31));
    _mm256_storeu_ps(dst + 5 * ldd, _mm256_permute2f128_ps(u1, u5, 0x31));
    _mm256_storeu_ps(dst + 6 * ldd, _mm256_permute2f128_ps(u2, u6, 0x31));
    _mm256_storeu_ps(dst + 7 * ldd, _mm256_permute2f128_ps(u3, u7, 0x31));
}

// Transpose [rows, cols] -> [cols, rows] using 8x8 AVX2 blocks + scalar tail.
static inline void transpose_f32_avx2(
    int rows, int cols,
    const float* __restrict src, int lds,
    float* __restrict dst, int ldd
) {
    int r = 0;
    for (; r + 8 <= rows; r += 8) {
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            transpose_8x8_avx2(src + r * lds + c, lds, dst + c * ldd + r, ldd);
        }
        for (; c < cols; ++c) {
            for (int rr = 0; rr < 8; ++rr) {
                dst[c * ldd + (r + rr)] = src[(r + rr) * lds + c];
            }
        }
    }
    for (; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[c * ldd + r] = src[r * lds + c];
        }
    }
}

// 6x16 AVX2+FMA microkernel: C[0..5, 0..15] = beta * C + A[0..5, 0..K-1] @ B[0..K-1, 0..15]
// Uses 12 ymm accumulators + 2 ymm B loads + 1 ymm A broadcast = 15 ymm (zero register spills).
static inline void microkernel_6x16(
    int K,
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    float beta
) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    const float* a0 = A + 0 * lda;
    const float* a1 = A + 1 * lda;
    const float* a2 = A + 2 * lda;
    const float* a3 = A + 3 * lda;
    const float* a4 = A + 4 * lda;
    const float* a5 = A + 5 * lda;

    for (int k = 0; k < K; ++k) {
        const float* bk = B + k * ldb;
        __m256 b0 = _mm256_loadu_ps(bk);
        __m256 b1 = _mm256_loadu_ps(bk + 8);
        __m256 av;

        av = _mm256_broadcast_ss(a0 + k);
        c00 = _mm256_fmadd_ps(av, b0, c00);
        c01 = _mm256_fmadd_ps(av, b1, c01);

        av = _mm256_broadcast_ss(a1 + k);
        c10 = _mm256_fmadd_ps(av, b0, c10);
        c11 = _mm256_fmadd_ps(av, b1, c11);

        av = _mm256_broadcast_ss(a2 + k);
        c20 = _mm256_fmadd_ps(av, b0, c20);
        c21 = _mm256_fmadd_ps(av, b1, c21);

        av = _mm256_broadcast_ss(a3 + k);
        c30 = _mm256_fmadd_ps(av, b0, c30);
        c31 = _mm256_fmadd_ps(av, b1, c31);

        av = _mm256_broadcast_ss(a4 + k);
        c40 = _mm256_fmadd_ps(av, b0, c40);
        c41 = _mm256_fmadd_ps(av, b1, c41);

        av = _mm256_broadcast_ss(a5 + k);
        c50 = _mm256_fmadd_ps(av, b0, c50);
        c51 = _mm256_fmadd_ps(av, b1, c51);
    }

    if (beta == 0.0f) {
        _mm256_storeu_ps(C + 0 * ldc, c00); _mm256_storeu_ps(C + 0 * ldc + 8, c01);
        _mm256_storeu_ps(C + 1 * ldc, c10); _mm256_storeu_ps(C + 1 * ldc + 8, c11);
        _mm256_storeu_ps(C + 2 * ldc, c20); _mm256_storeu_ps(C + 2 * ldc + 8, c21);
        _mm256_storeu_ps(C + 3 * ldc, c30); _mm256_storeu_ps(C + 3 * ldc + 8, c31);
        _mm256_storeu_ps(C + 4 * ldc, c40); _mm256_storeu_ps(C + 4 * ldc + 8, c41);
        _mm256_storeu_ps(C + 5 * ldc, c50); _mm256_storeu_ps(C + 5 * ldc + 8, c51);
    } else if (beta == 1.0f) {
        _mm256_storeu_ps(C + 0 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 0 * ldc),     c00));
        _mm256_storeu_ps(C + 0 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 0 * ldc + 8), c01));
        _mm256_storeu_ps(C + 1 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 1 * ldc),     c10));
        _mm256_storeu_ps(C + 1 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 1 * ldc + 8), c11));
        _mm256_storeu_ps(C + 2 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 2 * ldc),     c20));
        _mm256_storeu_ps(C + 2 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 2 * ldc + 8), c21));
        _mm256_storeu_ps(C + 3 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 3 * ldc),     c30));
        _mm256_storeu_ps(C + 3 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 3 * ldc + 8), c31));
        _mm256_storeu_ps(C + 4 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 4 * ldc),     c40));
        _mm256_storeu_ps(C + 4 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 4 * ldc + 8), c41));
        _mm256_storeu_ps(C + 5 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 5 * ldc),     c50));
        _mm256_storeu_ps(C + 5 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 5 * ldc + 8), c51));
    } else {
        __m256 vb = _mm256_set1_ps(beta);
        _mm256_storeu_ps(C + 0 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 0 * ldc),     c00));
        _mm256_storeu_ps(C + 0 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 0 * ldc + 8), c01));
        _mm256_storeu_ps(C + 1 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 1 * ldc),     c10));
        _mm256_storeu_ps(C + 1 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 1 * ldc + 8), c11));
        _mm256_storeu_ps(C + 2 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 2 * ldc),     c20));
        _mm256_storeu_ps(C + 2 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 2 * ldc + 8), c21));
        _mm256_storeu_ps(C + 3 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 3 * ldc),     c30));
        _mm256_storeu_ps(C + 3 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 3 * ldc + 8), c31));
        _mm256_storeu_ps(C + 4 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 4 * ldc),     c40));
        _mm256_storeu_ps(C + 4 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 4 * ldc + 8), c41));
        _mm256_storeu_ps(C + 5 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 5 * ldc),     c50));
        _mm256_storeu_ps(C + 5 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 5 * ldc + 8), c51));
    }
}

// 4x16 AVX2+FMA microkernel (exact remainder for M = 64 = 10*6 + 4).
static inline void microkernel_4x16(
    int K,
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    float beta
) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    const float* a0 = A + 0 * lda;
    const float* a1 = A + 1 * lda;
    const float* a2 = A + 2 * lda;
    const float* a3 = A + 3 * lda;

    for (int k = 0; k < K; ++k) {
        const float* bk = B + k * ldb;
        __m256 b0 = _mm256_loadu_ps(bk);
        __m256 b1 = _mm256_loadu_ps(bk + 8);
        __m256 av;

        av = _mm256_broadcast_ss(a0 + k);
        c00 = _mm256_fmadd_ps(av, b0, c00);
        c01 = _mm256_fmadd_ps(av, b1, c01);

        av = _mm256_broadcast_ss(a1 + k);
        c10 = _mm256_fmadd_ps(av, b0, c10);
        c11 = _mm256_fmadd_ps(av, b1, c11);

        av = _mm256_broadcast_ss(a2 + k);
        c20 = _mm256_fmadd_ps(av, b0, c20);
        c21 = _mm256_fmadd_ps(av, b1, c21);

        av = _mm256_broadcast_ss(a3 + k);
        c30 = _mm256_fmadd_ps(av, b0, c30);
        c31 = _mm256_fmadd_ps(av, b1, c31);
    }

    if (beta == 0.0f) {
        _mm256_storeu_ps(C + 0 * ldc, c00); _mm256_storeu_ps(C + 0 * ldc + 8, c01);
        _mm256_storeu_ps(C + 1 * ldc, c10); _mm256_storeu_ps(C + 1 * ldc + 8, c11);
        _mm256_storeu_ps(C + 2 * ldc, c20); _mm256_storeu_ps(C + 2 * ldc + 8, c21);
        _mm256_storeu_ps(C + 3 * ldc, c30); _mm256_storeu_ps(C + 3 * ldc + 8, c31);
    } else if (beta == 1.0f) {
        _mm256_storeu_ps(C + 0 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 0 * ldc),     c00));
        _mm256_storeu_ps(C + 0 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 0 * ldc + 8), c01));
        _mm256_storeu_ps(C + 1 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 1 * ldc),     c10));
        _mm256_storeu_ps(C + 1 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 1 * ldc + 8), c11));
        _mm256_storeu_ps(C + 2 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 2 * ldc),     c20));
        _mm256_storeu_ps(C + 2 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 2 * ldc + 8), c21));
        _mm256_storeu_ps(C + 3 * ldc,     _mm256_add_ps(_mm256_loadu_ps(C + 3 * ldc),     c30));
        _mm256_storeu_ps(C + 3 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(C + 3 * ldc + 8), c31));
    } else {
        __m256 vb = _mm256_set1_ps(beta);
        _mm256_storeu_ps(C + 0 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 0 * ldc),     c00));
        _mm256_storeu_ps(C + 0 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 0 * ldc + 8), c01));
        _mm256_storeu_ps(C + 1 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 1 * ldc),     c10));
        _mm256_storeu_ps(C + 1 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 1 * ldc + 8), c11));
        _mm256_storeu_ps(C + 2 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 2 * ldc),     c20));
        _mm256_storeu_ps(C + 2 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 2 * ldc + 8), c21));
        _mm256_storeu_ps(C + 3 * ldc,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 3 * ldc),     c30));
        _mm256_storeu_ps(C + 3 * ldc + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 3 * ldc + 8), c31));
    }
}

// 1x16 AVX2+FMA microkernel for arbitrary row remainders.
static inline void microkernel_1x16(
    int K,
    const float* __restrict A,
    const float* __restrict B, int ldb,
    float* __restrict C,
    float beta
) {
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    for (int k = 0; k < K; ++k) {
        const float* bk = B + k * ldb;
        __m256 av = _mm256_broadcast_ss(A + k);
        c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk), c0);
        c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 8), c1);
    }
    if (beta == 0.0f) {
        _mm256_storeu_ps(C, c0);
        _mm256_storeu_ps(C + 8, c1);
    } else if (beta == 1.0f) {
        _mm256_storeu_ps(C,     _mm256_add_ps(_mm256_loadu_ps(C),     c0));
        _mm256_storeu_ps(C + 8, _mm256_add_ps(_mm256_loadu_ps(C + 8), c1));
    } else {
        __m256 vb = _mm256_set1_ps(beta);
        _mm256_storeu_ps(C,     _mm256_fmadd_ps(vb, _mm256_loadu_ps(C),     c0));
        _mm256_storeu_ps(C + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(C + 8), c1));
    }
}

// General L1-resident GEMM: C[M, N] = beta * C[M, N] + A[M, K] @ B[K, N]
// If lower_tri_out == true, only tiles with j0 < i0 + mr are computed (for C @ B^T).
// If lower_tri_a == true, A is lower-triangular so k runs only up to min(K, i0 + mr) (for M @ X).
static inline void gemm_small_avx2(
    int M, int N, int K,
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    float beta,
    bool lower_tri_out = false,
    bool lower_tri_a = false
) {
    int i = 0;
    for (; i + 6 <= M; i += 6) {
        const int k_eff = lower_tri_a ? std::min(K, i + 6) : K;
        int j = 0;
        for (; j + 16 <= N; j += 16) {
            if (lower_tri_out && j >= i + 6) continue;
            microkernel_6x16(k_eff, A + i * lda, lda, B + j, ldb, C + i * ldc + j, ldc, beta);
        }
        for (; j < N; ++j) {
            if (lower_tri_out && j >= i + 6) continue;
            for (int ii = 0; ii < 6; ++ii) {
                float acc = 0.0f;
                for (int k = 0; k < k_eff; ++k) acc += A[(i + ii) * lda + k] * B[k * ldb + j];
                C[(i + ii) * ldc + j] = (beta == 0.0f) ? acc : (beta * C[(i + ii) * ldc + j] + acc);
            }
        }
    }
    if (i + 4 <= M) {
        const int k_eff = lower_tri_a ? std::min(K, i + 4) : K;
        int j = 0;
        for (; j + 16 <= N; j += 16) {
            if (lower_tri_out && j >= i + 4) continue;
            microkernel_4x16(k_eff, A + i * lda, lda, B + j, ldb, C + i * ldc + j, ldc, beta);
        }
        for (; j < N; ++j) {
            if (lower_tri_out && j >= i + 4) continue;
            for (int ii = 0; ii < 4; ++ii) {
                float acc = 0.0f;
                for (int k = 0; k < k_eff; ++k) acc += A[(i + ii) * lda + k] * B[k * ldb + j];
                C[(i + ii) * ldc + j] = (beta == 0.0f) ? acc : (beta * C[(i + ii) * ldc + j] + acc);
            }
        }
        i += 4;
    }
    for (; i < M; ++i) {
        const int k_eff = lower_tri_a ? std::min(K, i + 1) : K;
        int j = 0;
        for (; j + 16 <= N; j += 16) {
            if (lower_tri_out && j > i) continue;
            microkernel_1x16(k_eff, A + i * lda, B + j, ldb, C + i * ldc + j, beta);
        }
        for (; j < N; ++j) {
            if (lower_tri_out && j > i) continue;
            float acc = 0.0f;
            for (int k = 0; k < k_eff; ++k) acc += A[i * lda + k] * B[k * ldb + j];
            C[i * ldc + j] = (beta == 0.0f) ? acc : (beta * C[i * ldc + j] + acc);
        }
    }
}

} // namespace detail

// ============================================================================
// Kernel 1: Single-Token (L = 1) O(1)-State Recurrent Decode (AVX2 + FMA + OMP)
// ============================================================================
// Tensor layouts (row-major):
//   X:       [H, P]
//   B:       [H, N]
//   C:       [H, N]
//   dt:      [H]
//   A:       [H]
//   D_skip:  [H]
//   h_state: [H, P, N]   (in-out, constant 256 KiB for H=16, P=64, N=64)
//   Y:       [H, P]
inline void mamba2_step_decode_avx2_omp(
    int H,
    int P,
    int N,
    const float* __restrict X,
    const float* __restrict B,
    const float* __restrict C,
    const float* __restrict dt,
    const float* __restrict A,
    const float* __restrict D_skip,
    float* __restrict h_state,
    float* __restrict Y
) {
    const size_t h_head_stride = static_cast<size_t>(P) * static_cast<size_t>(N);

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; ++h) {
        const float dt_h = dt[h];
        const float a_h = static_cast<float>(
            std::exp(static_cast<double>(dt_h) * static_cast<double>(A[h]))
        );
        const float D_h = D_skip[h];

        const float* x_h = X + static_cast<size_t>(h) * P;
        const float* b_h = B + static_cast<size_t>(h) * N;
        const float* c_h = C + static_cast<size_t>(h) * N;
        float* h_head = h_state + static_cast<size_t>(h) * h_head_stride;
        float* y_h = Y + static_cast<size_t>(h) * P;

        if (N == 64) {
            // Fast path: state_dim == 64 vectorized across 8 ymm registers per p row.
            alignas(32) float dtB[64];
            __m256 vdt = _mm256_set1_ps(dt_h);
            for (int n = 0; n < 64; n += 8) {
                _mm256_store_ps(dtB + n, _mm256_mul_ps(vdt, _mm256_loadu_ps(b_h + n)));
            }

            const __m256 va = _mm256_set1_ps(a_h);

            for (int p = 0; p < P; ++p) {
                float* s_row = h_head + static_cast<size_t>(p) * 64;
                if (p + 2 < P) {
                    _mm_prefetch(reinterpret_cast<const char*>(s_row + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(s_row + 144), _MM_HINT_T0);
                }

                const float x_p = x_h[p];
                const __m256 vx = _mm256_set1_ps(x_p);

                // Load full state_dim=64 row into 8 ymm registers
                __m256 h0 = _mm256_loadu_ps(s_row +  0);
                __m256 h1 = _mm256_loadu_ps(s_row +  8);
                __m256 h2 = _mm256_loadu_ps(s_row + 16);
                __m256 h3 = _mm256_loadu_ps(s_row + 24);
                __m256 h4 = _mm256_loadu_ps(s_row + 32);
                __m256 h5 = _mm256_loadu_ps(s_row + 40);
                __m256 h6 = _mm256_loadu_ps(s_row + 48);
                __m256 h7 = _mm256_loadu_ps(s_row + 56);

                // State update: h = a * h + x_p * dtB
                h0 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB +  0), _mm256_mul_ps(va, h0));
                h1 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB +  8), _mm256_mul_ps(va, h1));
                h2 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB + 16), _mm256_mul_ps(va, h2));
                h3 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB + 24), _mm256_mul_ps(va, h3));
                h4 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB + 32), _mm256_mul_ps(va, h4));
                h5 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB + 40), _mm256_mul_ps(va, h5));
                h6 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB + 48), _mm256_mul_ps(va, h6));
                h7 = _mm256_fmadd_ps(vx, _mm256_load_ps(dtB + 56), _mm256_mul_ps(va, h7));

                // Write updated state back in-place
                _mm256_storeu_ps(s_row +  0, h0);
                _mm256_storeu_ps(s_row +  8, h1);
                _mm256_storeu_ps(s_row + 16, h2);
                _mm256_storeu_ps(s_row + 24, h3);
                _mm256_storeu_ps(s_row + 32, h4);
                _mm256_storeu_ps(s_row + 40, h5);
                _mm256_storeu_ps(s_row + 48, h6);
                _mm256_storeu_ps(s_row + 56, h7);

                // Output projection: sum_n C[h, n] * h_new[p, n] + D_skip[h] * x_p
                __m256 acc0 = _mm256_mul_ps(h0, _mm256_loadu_ps(c_h +  0));
                __m256 acc1 = _mm256_mul_ps(h1, _mm256_loadu_ps(c_h +  8));
                __m256 acc2 = _mm256_mul_ps(h2, _mm256_loadu_ps(c_h + 16));
                __m256 acc3 = _mm256_mul_ps(h3, _mm256_loadu_ps(c_h + 24));
                acc0 = _mm256_fmadd_ps(h4, _mm256_loadu_ps(c_h + 32), acc0);
                acc1 = _mm256_fmadd_ps(h5, _mm256_loadu_ps(c_h + 40), acc1);
                acc2 = _mm256_fmadd_ps(h6, _mm256_loadu_ps(c_h + 48), acc2);
                acc3 = _mm256_fmadd_ps(h7, _mm256_loadu_ps(c_h + 56), acc3);

                __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
                y_h[p] = detail::hsum256_ps(sum) + D_h * x_p;
            }
        } else {
            // General fallback for arbitrary N
            std::vector<float> dtB(static_cast<size_t>(N));
            for (int n = 0; n < N; ++n) dtB[n] = dt_h * b_h[n];
            const __m256 va = _mm256_set1_ps(a_h);

            for (int p = 0; p < P; ++p) {
                float* s_row = h_head + static_cast<size_t>(p) * N;
                const float x_p = x_h[p];
                const __m256 vx = _mm256_set1_ps(x_p);
                __m256 acc = _mm256_setzero_ps();
                int n = 0;
                for (; n + 8 <= N; n += 8) {
                    __m256 hv = _mm256_loadu_ps(s_row + n);
                    hv = _mm256_fmadd_ps(vx, _mm256_loadu_ps(dtB.data() + n), _mm256_mul_ps(va, hv));
                    _mm256_storeu_ps(s_row + n, hv);
                    acc = _mm256_fmadd_ps(hv, _mm256_loadu_ps(c_h + n), acc);
                }
                float y_acc = detail::hsum256_ps(acc) + D_h * x_p;
                for (; n < N; ++n) {
                    float s_new = a_h * s_row[n] + dtB[n] * x_p;
                    s_row[n] = s_new;
                    y_acc += c_h[n] * s_new;
                }
                y_h[p] = y_acc;
            }
        }
    }
}

// ============================================================================
// Kernel 2: Chunked State-Space Duality (SSD) Prefill (CHUNK_SIZE = 64)
// ============================================================================
// Tensor layouts (row-major):
//   X:       [L, H, P]
//   B:       [L, H, N]
//   C:       [L, H, N]
//   dt:      [L, H]
//   A:       [H]
//   D_skip:  [H]
//   h_state: [H, P, N]   (in-out recurrent state)
//   Y:       [L, H, P]
inline void mamba2_chunk_ssd_avx2_omp(
    int L,
    int H,
    int P,
    int N,
    const float* __restrict X,
    const float* __restrict B,
    const float* __restrict C,
    const float* __restrict dt,
    const float* __restrict A,
    const float* __restrict D_skip,
    float* __restrict h_state,
    float* __restrict Y
) {
    if (L <= 0) return;
    if (L == 1) {
        mamba2_step_decode_avx2_omp(H, P, N, X, B, C, dt, A, D_skip, h_state, Y);
        return;
    }

    const size_t x_tok_stride = static_cast<size_t>(H) * static_cast<size_t>(P);
    const size_t bc_tok_stride = static_cast<size_t>(H) * static_cast<size_t>(N);
    const size_t h_head_stride = static_cast<size_t>(P) * static_cast<size_t>(N);

    #pragma omp parallel
    {
        const int Q_max = MAMBA2_CHUNK_SIZE;
        const bool use_stack = (P <= 64 && N <= 64);

        alignas(32) float s_X_c[64 * 64];
        alignas(32) float s_X_c_T[64 * 64];
        alignas(32) float s_B_c[64 * 64];
        alignas(32) float s_B_c_T[64 * 64];
        alignas(32) float s_C_c[64 * 64];
        alignas(32) float s_C_w[64 * 64];
        alignas(32) float s_B_w[64 * 64];
        alignas(32) float s_h_T[64 * 64];
        alignas(32) float s_M[64 * 64];
        alignas(32) float s_Y_c[64 * 64];

        std::vector<float> h_buf;
        float* X_c_p   = s_X_c;
        float* X_c_T_p = s_X_c_T;
        float* B_c_p   = s_B_c;
        float* B_c_T_p = s_B_c_T;
        float* C_c_p   = s_C_c;
        float* C_w_p   = s_C_w;
        float* B_w_p   = s_B_w;
        float* h_T_p   = s_h_T;
        float* M_p     = s_M;
        float* Y_c_p   = s_Y_c;

        if (!use_stack) {
            const size_t qp = static_cast<size_t>(Q_max) * P;
            const size_t qn = static_cast<size_t>(Q_max) * N;
            const size_t pn = static_cast<size_t>(P) * N;
            const size_t qq = static_cast<size_t>(Q_max) * Q_max;
            h_buf.resize(3 * qp + 5 * qn + pn + qq);
            float* cur = h_buf.data();
            X_c_p   = cur; cur += qp;
            X_c_T_p = cur; cur += qp;
            Y_c_p   = cur; cur += qp;
            B_c_p   = cur; cur += qn;
            B_c_T_p = cur; cur += qn;
            C_c_p   = cur; cur += qn;
            C_w_p   = cur; cur += qn;
            B_w_p   = cur; cur += qn;
            h_T_p   = cur; cur += pn;
            M_p     = cur;
        }

        alignas(32) double cum_a[MAMBA2_CHUNK_SIZE];
        alignas(32) float dt_c[MAMBA2_CHUNK_SIZE];
        alignas(32) float exp_pos[MAMBA2_CHUNK_SIZE];
        alignas(32) float inv_exp_dt[MAMBA2_CHUNK_SIZE];

        #pragma omp for schedule(static)
        for (int h = 0; h < H; ++h) {
            const double A_h = static_cast<double>(A[h]);
            const float D_h = D_skip[h];
            float* h_head = h_state + static_cast<size_t>(h) * h_head_stride;

            for (int t0 = 0; t0 < L; t0 += MAMBA2_CHUNK_SIZE) {
                const int Q = std::min(MAMBA2_CHUNK_SIZE, L - t0);

                // Step 1: Gather contiguous per-head chunk slices X_c [Q,P], B_c [Q,N], C_c [Q,N]
                //         and compute cumulative log-decay cum_a[i] in FP64.
                double running_a = 0.0;
                for (int u = 0; u < Q; ++u) {
                    const size_t t = static_cast<size_t>(t0 + u);
                    const float dt_val = dt[t * H + h];
                    dt_c[u] = dt_val;
                    running_a += static_cast<double>(dt_val) * A_h;
                    cum_a[u] = running_a;

                    const float* x_src = X + t * x_tok_stride + static_cast<size_t>(h) * P;
                    const float* b_src = B + t * bc_tok_stride + static_cast<size_t>(h) * N;
                    const float* c_src = C + t * bc_tok_stride + static_cast<size_t>(h) * N;

                    std::memcpy(X_c_p + static_cast<size_t>(u) * P, x_src, static_cast<size_t>(P) * sizeof(float));
                    std::memcpy(B_c_p + static_cast<size_t>(u) * N, b_src, static_cast<size_t>(N) * sizeof(float));
                    std::memcpy(C_c_p + static_cast<size_t>(u) * N, c_src, static_cast<size_t>(N) * sizeof(float));
                }

                const double cum_a_end = cum_a[Q - 1];
                const float decay_chunk = static_cast<float>(std::exp(cum_a_end));
                const bool fast_exp_path = (cum_a_end > -40.0);

                if (fast_exp_path) {
                    for (int u = 0; u < Q; ++u) {
                        const double ep = std::exp(cum_a[u]);
                        exp_pos[u] = static_cast<float>(ep);
                        inv_exp_dt[u] = static_cast<float>(static_cast<double>(dt_c[u]) / ep);
                    }
                } else {
                    for (int u = 0; u < Q; ++u) {
                        exp_pos[u] = static_cast<float>(std::exp(cum_a[u]));
                    }
                }

                // Step 2: Intra-chunk causal attention-like matrix:
                //         G = C_c [Q, N] @ B_c^T [N, Q]  (lower-triangular tiles only)
                detail::transpose_f32_avx2(Q, N, B_c_p, N, B_c_T_p, Q);
                detail::gemm_small_avx2(
                    Q, Q, N,
                    C_c_p, N,
                    B_c_T_p, Q,
                    M_p, Q,
                    0.0f,
                    /*lower_tri_out=*/true,
                    /*lower_tri_a=*/false
                );

                // Apply causal decay mask: M[i, j] *= exp(cum_a[i] - cum_a[j]) * dt_j for j <= i, else 0
                if (fast_exp_path) {
                    for (int i = 0; i < Q; ++i) {
                        float* m_row = M_p + static_cast<size_t>(i) * Q;
                        const float ep_i = exp_pos[i];
                        const __m256 vep = _mm256_set1_ps(ep_i);
                        int j = 0;
                        for (; j + 8 <= i + 1; j += 8) {
                            __m256 mv = _mm256_loadu_ps(m_row + j);
                            __m256 iv = _mm256_loadu_ps(inv_exp_dt + j);
                            _mm256_storeu_ps(m_row + j, _mm256_mul_ps(mv, _mm256_mul_ps(vep, iv)));
                        }
                        for (; j <= i; ++j) {
                            m_row[j] *= ep_i * inv_exp_dt[j];
                        }
                        for (; j < Q; ++j) {
                            m_row[j] = 0.0f;
                        }
                    }
                } else {
                    for (int i = 0; i < Q; ++i) {
                        float* m_row = M_p + static_cast<size_t>(i) * Q;
                        const double ci = cum_a[i];
                        for (int j = 0; j <= i; ++j) {
                            const double diff = ci - cum_a[j];
                            const float decay = (diff > -88.0) ? static_cast<float>(std::exp(diff) * dt_c[j]) : 0.0f;
                            m_row[j] *= decay;
                        }
                        for (int j = i + 1; j < Q; ++j) {
                            m_row[j] = 0.0f;
                        }
                    }
                }

                // Step 3: Intra-chunk output Y_c = M [Q, Q] @ X_c [Q, P] (lower-triangular k-skipping)
                detail::gemm_small_avx2(
                    Q, P, Q,
                    M_p, Q,
                    X_c_p, P,
                    Y_c_p, P,
                    0.0f,
                    /*lower_tri_out=*/false,
                    /*lower_tri_a=*/true
                );

                // Step 4: Inter-chunk state-to-output: Y_c += C_weighted [Q, N] @ h_c^T [N, P]
                for (int i = 0; i < Q; ++i) {
                    const float* c_row = C_c_p + static_cast<size_t>(i) * N;
                    float* cw_row = C_w_p + static_cast<size_t>(i) * N;
                    const __m256 vep = _mm256_set1_ps(exp_pos[i]);
                    int n = 0;
                    for (; n + 8 <= N; n += 8) {
                        _mm256_storeu_ps(cw_row + n, _mm256_mul_ps(vep, _mm256_loadu_ps(c_row + n)));
                    }
                    for (; n < N; ++n) cw_row[n] = exp_pos[i] * c_row[n];
                }
                detail::transpose_f32_avx2(P, N, h_head, N, h_T_p, P);
                detail::gemm_small_avx2(
                    Q, P, N,
                    C_w_p, N,
                    h_T_p, P,
                    Y_c_p, P,
                    1.0f
                );

                // Add skip connection D_skip[h] * X_c and store Y[t0..t0+Q-1, h, :]
                const __m256 vD = _mm256_set1_ps(D_h);
                for (int u = 0; u < Q; ++u) {
                    const float* x_row = X_c_p + static_cast<size_t>(u) * P;
                    const float* yc_row = Y_c_p + static_cast<size_t>(u) * P;
                    float* y_dst = Y + static_cast<size_t>(t0 + u) * x_tok_stride + static_cast<size_t>(h) * P;
                    int p = 0;
                    for (; p + 8 <= P; p += 8) {
                        __m256 yv = _mm256_fmadd_ps(vD, _mm256_loadu_ps(x_row + p), _mm256_loadu_ps(yc_row + p));
                        _mm256_storeu_ps(y_dst + p, yv);
                    }
                    for (; p < P; ++p) {
                        y_dst[p] = yc_row[p] + D_h * x_row[p];
                    }
                }

                // Step 5: Inter-chunk state propagation:
                //         h_{c+1} = decay_chunk * h_c + X_c^T [P, Q] @ B_weighted [Q, N]
                for (int j = 0; j < Q; ++j) {
                    float bw_scale;
                    if (fast_exp_path) {
                        bw_scale = decay_chunk * inv_exp_dt[j];
                    } else {
                        const double diff = cum_a_end - cum_a[j];
                        bw_scale = (diff > -88.0) ? static_cast<float>(std::exp(diff) * dt_c[j]) : 0.0f;
                    }
                    const float* b_row = B_c_p + static_cast<size_t>(j) * N;
                    float* bw_row = B_w_p + static_cast<size_t>(j) * N;
                    const __m256 vs = _mm256_set1_ps(bw_scale);
                    int n = 0;
                    for (; n + 8 <= N; n += 8) {
                        _mm256_storeu_ps(bw_row + n, _mm256_mul_ps(vs, _mm256_loadu_ps(b_row + n)));
                    }
                    for (; n < N; ++n) bw_row[n] = bw_scale * b_row[n];
                }
                detail::transpose_f32_avx2(Q, P, X_c_p, P, X_c_T_p, Q);
                detail::gemm_small_avx2(
                    P, N, Q,
                    X_c_T_p, Q,
                    B_w_p, N,
                    h_head, N,
                    decay_chunk
                );
            }
        }
    }
}

} // namespace northstar::kernels::v17
