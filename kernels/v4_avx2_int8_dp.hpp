#pragma once
// v4_avx2_int8_dp:
// Two complementary v4 evolutions built to push compute-bound prefill (M=16..64)
// past OpenBLAS FP32 while keeping decode (M=1) ultra-fast:
//
// 1) v4a_f32x_q8w_4x4: Zero extra quantization error (FP32 activations x Q8_0 weights).
//    Uses a 4-row(M) x 4-col(N) register-blocked micro-kernel with L2 K-tiling (64 blocks = 2048 K)
//    and OpenMP parallelization so each dequantized weight block is reused 4x and each X load 4x.
//
// 2) v4b_q8x_q8w_dp: Symmetric Q8_0 x Q8_0 integer dot-product kernel using AVX2
//    _mm256_sign_epi8 + _mm256_maddubs_epi16 + _mm256_madd_epi16 (32 int8xint8 MACs/instruction).
//    Quantizes X[M, K] on the fly (O(M*K) negligible overhead) and runs 4x4 register-blocked
//    integer dot products across all 4 CPU cores.

#include "v3_avx2_omp.hpp"
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v4 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;
using northstar::kernels::v1::load_i8x8_to_f32;

// Exact 32-element signed int8 x signed int8 dot product in AVX2 -> 8 int32 partial sums in ymm
// Uses the standard trick: |a| * sign(b, a) via _mm256_sign_epi8 + _mm256_maddubs_epi16
inline __m256i dot_i8x32_avx2(const int8_t* a, const int8_t* b) {
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    // abs(a) as unsigned bytes in [0..127] (since we clamp q to [-127, 127], abs never overflows!)
    __m256i abs_a = _mm256_sign_epi8(va, va);
    // b with sign of a applied
    __m256i signed_b = _mm256_sign_epi8(vb, va);
    // 16x int16 pairwise products summed
    __m256i prod16 = _mm256_maddubs_epi16(abs_a, signed_b);
    // Sum pairs of int16 -> 8x int32
    return _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
}

// Quantize float[M, K] -> Q8Block[M, K/32] on the fly (parallelized over M)
inline void quantize_x_q8(int M, int K, const float* X, Q8Block* X_q8) {
    const int nb = K / Q8_BLOCK_SIZE;
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        Q8Block* dst_row = X_q8 + static_cast<size_t>(m) * nb;
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        for (int b = 0; b < nb; ++b) {
            const float* xb = x_row + b * Q8_BLOCK_SIZE;
            __m256 m0 = _mm256_and_ps(_mm256_loadu_ps(xb + 0), abs_mask);
            __m256 m1 = _mm256_and_ps(_mm256_loadu_ps(xb + 8), abs_mask);
            __m256 m2 = _mm256_and_ps(_mm256_loadu_ps(xb + 16), abs_mask);
            __m256 m3 = _mm256_and_ps(_mm256_loadu_ps(xb + 24), abs_mask);
            __m256 mx = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            __m128 hi = _mm256_extractf128_ps(mx, 1);
            __m128 lo = _mm256_castps256_ps128(mx);
            __m128 m4 = _mm_max_ps(lo, hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float amax = _mm_cvtss_f32(m4);

            float scale = amax / 127.0f;
            float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dst_row[b].scale = scale;

            __m256 v_inv = _mm256_set1_ps(inv_scale);
            int8_t* qs = dst_row[b].qs;
            for (int sub = 0; sub < 32; sub += 8) {
                __m256 fv = _mm256_mul_ps(_mm256_loadu_ps(xb + sub), v_inv);
                __m256i iv = _mm256_cvtps_epi32(fv); // round to nearest int
                // Pack 8x int32 -> 8x int8
                __m128i lo128 = _mm256_castsi256_si128(iv);
                __m128i hi128 = _mm256_extracti128_si256(iv, 1);
                __m128i p16 = _mm_packs_epi32(lo128, hi128);
                __m128i p8 = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(qs + sub), p8);
            }
        }
    }
}

// v4b: Symmetric Q8_0 x Q8_0 AVX2 integer dot-product kernel (1x4 GEMV, 4x4 GEMM)
inline void q8_matmul_int8_dp(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* Y
) {
    const int nb = K / Q8_BLOCK_SIZE;
    std::vector<Q8Block> X_q8(static_cast<size_t>(M) * nb);
    quantize_x_q8(M, K, X, X_q8.data());

    if (M == 1) {
        const int n_blocks = N / 4;
        const Q8Block* xr = X_q8.data();
        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const Q8Block* w0 = W_q8 + static_cast<size_t>(n + 0) * nb;
            const Q8Block* w1 = W_q8 + static_cast<size_t>(n + 1) * nb;
            const Q8Block* w2 = W_q8 + static_cast<size_t>(n + 2) * nb;
            const Q8Block* w3 = W_q8 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 4]), _MM_HINT_T0);
                }
                const float xs = xr[b].scale;
                const int8_t* xq = xr[b].qs;

                __m256 d0 = _mm256_cvtepi32_ps(dot_i8x32_avx2(xq, w0[b].qs));
                __m256 d1 = _mm256_cvtepi32_ps(dot_i8x32_avx2(xq, w1[b].qs));
                __m256 d2 = _mm256_cvtepi32_ps(dot_i8x32_avx2(xq, w2[b].qs));
                __m256 d3 = _mm256_cvtepi32_ps(dot_i8x32_avx2(xq, w3[b].qs));

                acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(xs * w0[b].scale), acc0);
                acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(xs * w1[b].scale), acc1);
                acc2 = _mm256_fmadd_ps(d2, _mm256_set1_ps(xs * w2[b].scale), acc2);
                acc3 = _mm256_fmadd_ps(d3, _mm256_set1_ps(xs * w3[b].scale), acc3);
            }
            Y[n + 0] = hsum256_ps(acc0);
            Y[n + 1] = hsum256_ps(acc1);
            Y[n + 2] = hsum256_ps(acc2);
            Y[n + 3] = hsum256_ps(acc3);
        }
        return;
    }

    // GEMM (M > 1): 4x4 register-blocked int8xint8 AVX2 micro-kernel!
    // Each X_q8 block is reused 4x across 4 weight rows, and each W_q8 block is reused 4x across 4 token rows.
    const int m_blocks = M / 4;
    const int n_blocks = N / 4;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int mb = 0; mb < m_blocks; ++mb) {
        for (int nb_i = 0; nb_i < n_blocks; ++nb_i) {
            const int m = mb * 4;
            const int n = nb_i * 4;

            const Q8Block* x0 = X_q8.data() + static_cast<size_t>(m + 0) * nb;
            const Q8Block* x1 = X_q8.data() + static_cast<size_t>(m + 1) * nb;
            const Q8Block* x2 = X_q8.data() + static_cast<size_t>(m + 2) * nb;
            const Q8Block* x3 = X_q8.data() + static_cast<size_t>(m + 3) * nb;

            const Q8Block* w0 = W_q8 + static_cast<size_t>(n + 0) * nb;
            const Q8Block* w1 = W_q8 + static_cast<size_t>(n + 1) * nb;
            const Q8Block* w2 = W_q8 + static_cast<size_t>(n + 2) * nb;
            const Q8Block* w3 = W_q8 + static_cast<size_t>(n + 3) * nb;

            // Use 2x4 tiles (8 accumulators live at once, zero register spilling on 16 YMM AVX2!)
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const float xs0 = x0[b].scale, xs1 = x1[b].scale;
                const float ws0 = w0[b].scale, ws1 = w1[b].scale, ws2 = w2[b].scale, ws3 = w3[b].scale;

                __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs));
                __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[b].qs));
                __m256i ax0 = _mm256_sign_epi8(vx0, vx0);
                __m256i ax1 = _mm256_sign_epi8(vx1, vx1);
                const __m256i ones = _mm256_set1_epi16(1);

                auto acc_col = [&](const Q8Block& wb, float ws, __m256& a0, __m256& a1) {
                    __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb.qs));
                    __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(vw, vx0)), ones);
                    __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(vw, vx1)), ones);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(xs1 * ws), a1);
                };

                acc_col(w0[b], ws0, c00, c10);
                acc_col(w1[b], ws1, c01, c11);
                acc_col(w2[b], ws2, c02, c12);
                acc_col(w3[b], ws3, c03, c13);
            }
            Y[static_cast<size_t>(m + 0) * N + n + 0] = hsum256_ps(c00);
            Y[static_cast<size_t>(m + 0) * N + n + 1] = hsum256_ps(c01);
            Y[static_cast<size_t>(m + 0) * N + n + 2] = hsum256_ps(c02);
            Y[static_cast<size_t>(m + 0) * N + n + 3] = hsum256_ps(c03);
            Y[static_cast<size_t>(m + 1) * N + n + 0] = hsum256_ps(c10);
            Y[static_cast<size_t>(m + 1) * N + n + 1] = hsum256_ps(c11);
            Y[static_cast<size_t>(m + 1) * N + n + 2] = hsum256_ps(c12);
            Y[static_cast<size_t>(m + 1) * N + n + 3] = hsum256_ps(c13);

            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const float xs2 = x2[b].scale, xs3 = x3[b].scale;
                const float ws0 = w0[b].scale, ws1 = w1[b].scale, ws2 = w2[b].scale, ws3 = w3[b].scale;

                __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2[b].qs));
                __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3[b].qs));
                __m256i ax2 = _mm256_sign_epi8(vx2, vx2);
                __m256i ax3 = _mm256_sign_epi8(vx3, vx3);
                const __m256i ones = _mm256_set1_epi16(1);

                auto acc_col = [&](const Q8Block& wb, float ws, __m256& a0, __m256& a1) {
                    __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb.qs));
                    __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, _mm256_sign_epi8(vw, vx2)), ones);
                    __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax3, _mm256_sign_epi8(vw, vx3)), ones);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs2 * ws), a0);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(xs3 * ws), a1);
                };

                acc_col(w0[b], ws0, c20, c30);
                acc_col(w1[b], ws1, c21, c31);
                acc_col(w2[b], ws2, c22, c32);
                acc_col(w3[b], ws3, c23, c33);
            }
            Y[static_cast<size_t>(m + 2) * N + n + 0] = hsum256_ps(c20);
            Y[static_cast<size_t>(m + 2) * N + n + 1] = hsum256_ps(c21);
            Y[static_cast<size_t>(m + 2) * N + n + 2] = hsum256_ps(c22);
            Y[static_cast<size_t>(m + 2) * N + n + 3] = hsum256_ps(c23);
            Y[static_cast<size_t>(m + 3) * N + n + 0] = hsum256_ps(c30);
            Y[static_cast<size_t>(m + 3) * N + n + 1] = hsum256_ps(c31);
            Y[static_cast<size_t>(m + 3) * N + n + 2] = hsum256_ps(c32);
            Y[static_cast<size_t>(m + 3) * N + n + 3] = hsum256_ps(c33);
        }
    }
}

} // namespace northstar::kernels::v4
