#pragma once
// v2_avx2_tiled: Register-blocked (4x4 / 1x4 micro-kernels) + software prefetch +
// unrolled reduction AVX2+FMA kernels (single-threaded).
// Key insight:
//   - For GEMV (M=1): process 4 output rows (N) simultaneously so each X[k] vector load
//     is reused 4x in registers (cuts X loads 4x and hides FMA latency with 4 independent chains).
//   - For GEMM (M>=4): process 4 rows of X x 2 rows of W_q8 simultaneously so each dequantized
//     W_q8 block is reused 4x across 4 tokens in registers (cuts dequantization work 4x!).
//   - For RMSNorm+SwiGLU: 4-way unrolled sum-of-squares + 2-way unrolled fused epilogue.

#include "v1_avx2_basic.hpp"
#include <immintrin.h>

namespace northstar::kernels::v2 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;
using northstar::kernels::v1::load_i8x8_to_f32;
using northstar::kernels::v1::avx2_exp_ps;

inline void q8_matmul(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* Y
) {
    const int nb = K / Q8_BLOCK_SIZE;

    if (M == 1) {
        // 1x4 micro-kernel: share X loads across 4 output rows
        const float* x_row = X;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            const Q8Block* w0 = W_q8 + static_cast<size_t>(n + 0) * nb;
            const Q8Block* w1 = W_q8 + static_cast<size_t>(n + 1) * nb;
            const Q8Block* w2 = W_q8 + static_cast<size_t>(n + 2) * nb;
            const Q8Block* w3 = W_q8 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                if (b + 2 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 2]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 2]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 2]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 2]), _MM_HINT_T0);
                }
                const float* xb = x_row + b * Q8_BLOCK_SIZE;
                __m256 x0 = _mm256_loadu_ps(xb + 0);
                __m256 x1 = _mm256_loadu_ps(xb + 8);
                __m256 x2 = _mm256_loadu_ps(xb + 16);
                __m256 x3 = _mm256_loadu_ps(xb + 24);

                auto dot_block = [&](const Q8Block& blk, __m256& acc) {
                    const int8_t* q = blk.qs;
                    __m256 s = _mm256_mul_ps(x0, load_i8x8_to_f32(q + 0));
                    s = _mm256_fmadd_ps(x1, load_i8x8_to_f32(q + 8), s);
                    s = _mm256_fmadd_ps(x2, load_i8x8_to_f32(q + 16), s);
                    s = _mm256_fmadd_ps(x3, load_i8x8_to_f32(q + 24), s);
                    acc = _mm256_fmadd_ps(s, _mm256_set1_ps(blk.scale), acc);
                };

                dot_block(w0[b], acc0);
                dot_block(w1[b], acc1);
                dot_block(w2[b], acc2);
                dot_block(w3[b], acc3);
            }
            Y[n + 0] = hsum256_ps(acc0);
            Y[n + 1] = hsum256_ps(acc1);
            Y[n + 2] = hsum256_ps(acc2);
            Y[n + 3] = hsum256_ps(acc3);
        }
        for (; n < N; ++n) {
            const Q8Block* w0 = W_q8 + static_cast<size_t>(n) * nb;
            __m256 acc = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const float* xb = x_row + b * Q8_BLOCK_SIZE;
                const int8_t* q = w0[b].qs;
                __m256 s = _mm256_mul_ps(_mm256_loadu_ps(xb + 0), load_i8x8_to_f32(q + 0));
                s = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 8), load_i8x8_to_f32(q + 8), s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 16), load_i8x8_to_f32(q + 16), s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 24), load_i8x8_to_f32(q + 24), s);
                acc = _mm256_fmadd_ps(s, _mm256_set1_ps(w0[b].scale), acc);
            }
            Y[n] = hsum256_ps(acc);
        }
        return;
    }

    // GEMM (M > 1): 4x2 micro-kernel — dequantize each W_q8 block ONCE and reuse across 4 token rows!
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* xr0 = X + static_cast<size_t>(m + 0) * K;
        const float* xr1 = X + static_cast<size_t>(m + 1) * K;
        const float* xr2 = X + static_cast<size_t>(m + 2) * K;
        const float* xr3 = X + static_cast<size_t>(m + 3) * K;

        float* yr0 = Y + static_cast<size_t>(m + 0) * N;
        float* yr1 = Y + static_cast<size_t>(m + 1) * N;
        float* yr2 = Y + static_cast<size_t>(m + 2) * N;
        float* yr3 = Y + static_cast<size_t>(m + 3) * N;

        int n = 0;
        for (; n + 2 <= N; n += 2) {
            const Q8Block* wa = W_q8 + static_cast<size_t>(n + 0) * nb;
            const Q8Block* wb = W_q8 + static_cast<size_t>(n + 1) * nb;

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                const int off = b * Q8_BLOCK_SIZE;
                const __m256 sa = _mm256_set1_ps(wa[b].scale);
                const __m256 sb = _mm256_set1_ps(wb[b].scale);

                // Dequantize 4 chunks of 8 elements for wa and wb once, reuse 4x across m0..m3
                __m256 b00 = _mm256_setzero_ps(), b01 = _mm256_setzero_ps();
                __m256 b10 = _mm256_setzero_ps(), b11 = _mm256_setzero_ps();
                __m256 b20 = _mm256_setzero_ps(), b21 = _mm256_setzero_ps();
                __m256 b30 = _mm256_setzero_ps(), b31 = _mm256_setzero_ps();

                for (int sub = 0; sub < 32; sub += 8) {
                    __m256 wva = load_i8x8_to_f32(wa[b].qs + sub);
                    __m256 wvb = load_i8x8_to_f32(wb[b].qs + sub);

                    __m256 xv0 = _mm256_loadu_ps(xr0 + off + sub);
                    __m256 xv1 = _mm256_loadu_ps(xr1 + off + sub);
                    __m256 xv2 = _mm256_loadu_ps(xr2 + off + sub);
                    __m256 xv3 = _mm256_loadu_ps(xr3 + off + sub);

                    b00 = _mm256_fmadd_ps(xv0, wva, b00);
                    b01 = _mm256_fmadd_ps(xv0, wvb, b01);
                    b10 = _mm256_fmadd_ps(xv1, wva, b10);
                    b11 = _mm256_fmadd_ps(xv1, wvb, b11);
                    b20 = _mm256_fmadd_ps(xv2, wva, b20);
                    b21 = _mm256_fmadd_ps(xv2, wvb, b21);
                    b30 = _mm256_fmadd_ps(xv3, wva, b30);
                    b31 = _mm256_fmadd_ps(xv3, wvb, b31);
                }

                c00 = _mm256_fmadd_ps(b00, sa, c00);
                c01 = _mm256_fmadd_ps(b01, sb, c01);
                c10 = _mm256_fmadd_ps(b10, sa, c10);
                c11 = _mm256_fmadd_ps(b11, sb, c11);
                c20 = _mm256_fmadd_ps(b20, sa, c20);
                c21 = _mm256_fmadd_ps(b21, sb, c21);
                c30 = _mm256_fmadd_ps(b30, sa, c30);
                c31 = _mm256_fmadd_ps(b31, sb, c31);
            }

            yr0[n + 0] = hsum256_ps(c00); yr0[n + 1] = hsum256_ps(c01);
            yr1[n + 0] = hsum256_ps(c10); yr1[n + 1] = hsum256_ps(c11);
            yr2[n + 0] = hsum256_ps(c20); yr2[n + 1] = hsum256_ps(c21);
            yr3[n + 0] = hsum256_ps(c30); yr3[n + 1] = hsum256_ps(c31);
        }
        for (; n < N; ++n) {
            const Q8Block* wa = W_q8 + static_cast<size_t>(n) * nb;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int off = b * Q8_BLOCK_SIZE;
                const __m256 sa = _mm256_set1_ps(wa[b].scale);
                __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                for (int sub = 0; sub < 32; sub += 8) {
                    __m256 wva = load_i8x8_to_f32(wa[b].qs + sub);
                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(xr0 + off + sub), wva, b0);
                    b1 = _mm256_fmadd_ps(_mm256_loadu_ps(xr1 + off + sub), wva, b1);
                    b2 = _mm256_fmadd_ps(_mm256_loadu_ps(xr2 + off + sub), wva, b2);
                    b3 = _mm256_fmadd_ps(_mm256_loadu_ps(xr3 + off + sub), wva, b3);
                }
                c0 = _mm256_fmadd_ps(b0, sa, c0);
                c1 = _mm256_fmadd_ps(b1, sa, c1);
                c2 = _mm256_fmadd_ps(b2, sa, c2);
                c3 = _mm256_fmadd_ps(b3, sa, c3);
            }
            yr0[n] = hsum256_ps(c0); yr1[n] = hsum256_ps(c1);
            yr2[n] = hsum256_ps(c2); yr3[n] = hsum256_ps(c3);
        }
    }
    // Tail rows
    if (m < M) {
        northstar::kernels::v1::q8_matmul(M - m, N, K, X + static_cast<size_t>(m) * K, W_q8, Y + static_cast<size_t>(m) * N);
    }
}

inline void rmsnorm_swiglu(
    int M, int D,
    const float* X,
    const float* W,
    const float* Gate,
    const float* Up,
    float* Out,
    float eps = 1e-5f
) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * D;
        const float* xr = X + base;
        const float* gr = Gate + base;
        const float* ur = Up + base;
        float* orow = Out + base;

        // 4-way unrolled sum-of-squares to saturate FMA pipeline
        __m256 ss0 = _mm256_setzero_ps(), ss1 = _mm256_setzero_ps();
        __m256 ss2 = _mm256_setzero_ps(), ss3 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 32 <= D; d += 32) {
            __m256 x0 = _mm256_loadu_ps(xr + d + 0);
            __m256 x1 = _mm256_loadu_ps(xr + d + 8);
            __m256 x2 = _mm256_loadu_ps(xr + d + 16);
            __m256 x3 = _mm256_loadu_ps(xr + d + 24);
            ss0 = _mm256_fmadd_ps(x0, x0, ss0);
            ss1 = _mm256_fmadd_ps(x1, x1, ss1);
            ss2 = _mm256_fmadd_ps(x2, x2, ss2);
            ss3 = _mm256_fmadd_ps(x3, x3, ss3);
        }
        ss0 = _mm256_add_ps(_mm256_add_ps(ss0, ss1), _mm256_add_ps(ss2, ss3));
        for (; d + 8 <= D; d += 8) {
            __m256 xv = _mm256_loadu_ps(xr + d);
            ss0 = _mm256_fmadd_ps(xv, xv, ss0);
        }
        float ss = hsum256_ps(ss0);
        for (; d < D; ++d) ss += xr[d] * xr[d];

        float inv_rms_s = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        __m256 inv_rms = _mm256_set1_ps(inv_rms_s);

        // 2-way unrolled fused epilogue
        d = 0;
        for (; d + 16 <= D; d += 16) {
            __m256 x0 = _mm256_loadu_ps(xr + d + 0);
            __m256 w0 = _mm256_loadu_ps(W + d + 0);
            __m256 g0 = _mm256_loadu_ps(gr + d + 0);
            __m256 u0 = _mm256_loadu_ps(ur + d + 0);

            __m256 x1 = _mm256_loadu_ps(xr + d + 8);
            __m256 w1 = _mm256_loadu_ps(W + d + 8);
            __m256 g1 = _mm256_loadu_ps(gr + d + 8);
            __m256 u1 = _mm256_loadu_ps(ur + d + 8);

            __m256 z0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(x0, inv_rms), w0), g0);
            __m256 z1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(x1, inv_rms), w1), g1);

            __m256 d0 = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(z0, neg_zero)));
            __m256 d1 = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(z1, neg_zero)));

            _mm256_storeu_ps(orow + d + 0, _mm256_mul_ps(_mm256_div_ps(z0, d0), u0));
            _mm256_storeu_ps(orow + d + 8, _mm256_mul_ps(_mm256_div_ps(z1, d1), u1));
        }
        for (; d + 8 <= D; d += 8) {
            __m256 z = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), inv_rms), _mm256_loadu_ps(W + d)), _mm256_loadu_ps(gr + d));
            __m256 denom = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(z, neg_zero)));
            _mm256_storeu_ps(orow + d, _mm256_mul_ps(_mm256_div_ps(z, denom), _mm256_loadu_ps(ur + d)));
        }
        for (; d < D; ++d) {
            float z = (xr[d] * inv_rms_s * W[d]) * gr[d];
            orow[d] = (z / (1.0f + std::exp(-z))) * ur[d];
        }
    }
}

} // namespace northstar::kernels::v2
