#pragma once
// v58_sparse24_int8_gemm:
// AVX2 + FMA + OpenMP Structured 2:4 Sparse INT8 Quantized MatMul.
//
// Compact 2:4 Sparse INT8 format (5 bits/weight = 6.4x compression vs FP32):
//   For every group of 4 weights along K (K divisible by 4):
//     - values[N, K/2]            : 2 surviving int8_t weights per group of 4
//     - indices[N, (K/4 + 1) / 2] : 1 packed 4-bit nibble per group (2 groups/byte)
//                                   low nibble  = (p0 & 3) | ((p1 & 3) << 2)
//                                   high nibble = ((p0 & 3) | ((p1 & 3) << 2)) << 4
//     - scales[N]                 : per-row FP32 dequantization scale
//
// Kernel strategy (zero dense weight expansion):
//   - Batched/Prefill path (M >= 8): tiles M into L2-resident transposed strips
//     Xt[K, 16] (or Xt[K, 8]) so each 2-bit index selects a contiguous 256-bit
//     activation vector directly with zero gather instructions (8-16x weight reuse).
//   - Decode/Small-M path (M < 8): 2x-unrolled 8-wide AVX2/FMA register-tiled
//     kernel unpacking 8 active activations per 16 K-elements directly from L1d
//     and widening 8 int8_t weights via vpmovsxbd + vcvtdq2ps.
//   - Full odd-shape support (arbitrary M >= 1, N >= 1, K >= 4 with K % 4 == 0) — ASan+UBSan clean.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v58 {

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Small-M / Decode path: unpack pairs of activations directly by 2-bit index
// without dense weight expansion, 2x-unrolled across 32 K-elements (8 groups).
inline void sparse24_int8_gemv_smallm_avx2_omp(
    int M, int N, int K,
    const float* X,
    const int8_t* values,
    const uint8_t* indices,
    const float* scales,
    float* Y
) {
    const int ng = K / 4;
    const int meta_bytes = (ng + 1) / 2;
    const int nz_per_row = K / 2;
    const int ng_vec8 = (ng / 8) * 8; // groups processed in 8-group (32 K) chunks
    const int ng_vec4 = (ng / 4) * 4; // groups processed in 4-group (16 K) chunks

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const int8_t* v_row = values + static_cast<size_t>(n) * nz_per_row;
        const uint8_t* idx_row = indices + static_cast<size_t>(n) * meta_bytes;
        const float sc = scales[n];

        for (int m = 0; m < M; ++m) {
            const float* x_row = X + static_cast<size_t>(m) * K;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();

            int g = 0;
            for (; g < ng_vec8; g += 8) {
                const float* xk0 = x_row + static_cast<size_t>(g) * 4;
                const float* xk1 = xk0 + 16;

                const uint8_t b0 = idx_row[(g >> 1) + 0];
                const uint8_t b1 = idx_row[(g >> 1) + 1];
                const uint8_t b2 = idx_row[(g >> 1) + 2];
                const uint8_t b3 = idx_row[(g >> 1) + 3];

                __m128i w8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(v_row + 2 * g));
                __m128i w8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(v_row + 2 * g + 8));
                __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_0));
                __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_1));

                __m256 vx0 = _mm256_setr_ps(
                    xk0[ 0 + (b0 & 3)], xk0[ 0 + ((b0 >> 2) & 3)],
                    xk0[ 4 + ((b0 >> 4) & 3)], xk0[ 4 + ((b0 >> 6) & 3)],
                    xk0[ 8 + (b1 & 3)], xk0[ 8 + ((b1 >> 2) & 3)],
                    xk0[12 + ((b1 >> 4) & 3)], xk0[12 + ((b1 >> 6) & 3)]
                );
                __m256 vx1 = _mm256_setr_ps(
                    xk1[ 0 + (b2 & 3)], xk1[ 0 + ((b2 >> 2) & 3)],
                    xk1[ 4 + ((b2 >> 4) & 3)], xk1[ 4 + ((b2 >> 6) & 3)],
                    xk1[ 8 + (b3 & 3)], xk1[ 8 + ((b3 >> 2) & 3)],
                    xk1[12 + ((b3 >> 4) & 3)], xk1[12 + ((b3 >> 6) & 3)]
                );

                acc0 = _mm256_fmadd_ps(vx0, wf0, acc0);
                acc1 = _mm256_fmadd_ps(vx1, wf1, acc1);
            }

            if (g < ng_vec4) {
                const float* xk0 = x_row + static_cast<size_t>(g) * 4;
                const uint8_t b0 = idx_row[(g >> 1) + 0];
                const uint8_t b1 = idx_row[(g >> 1) + 1];
                __m128i w8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(v_row + 2 * g));
                __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_0));
                __m256 vx0 = _mm256_setr_ps(
                    xk0[ 0 + (b0 & 3)], xk0[ 0 + ((b0 >> 2) & 3)],
                    xk0[ 4 + ((b0 >> 4) & 3)], xk0[ 4 + ((b0 >> 6) & 3)],
                    xk0[ 8 + (b1 & 3)], xk0[ 8 + ((b1 >> 2) & 3)],
                    xk0[12 + ((b1 >> 4) & 3)], xk0[12 + ((b1 >> 6) & 3)]
                );
                acc0 = _mm256_fmadd_ps(vx0, wf0, acc0);
                g += 4;
            }

            float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
            for (; g < ng; ++g) {
                const uint8_t byte = idx_row[g >> 1];
                const uint8_t nib = ((g & 1) == 0) ? (byte & 0x0Fu) : static_cast<uint8_t>(byte >> 4);
                const int p0 = nib & 3;
                const int p1 = (nib >> 2) & 3;
                sum += x_row[4 * g + p0] * static_cast<float>(v_row[2 * g + 0])
                     + x_row[4 * g + p1] * static_cast<float>(v_row[2 * g + 1]);
            }
            Y[static_cast<size_t>(m) * N + n] = sum * sc;
        }
    }
}

// Batched / Prefill path (M >= 8):
// Transposes M-strips of width 16 (or 8) into L2-resident Xt[K, strip] so each
// 2-bit sparse index directly loads a contiguous 256-bit activation vector.
inline void sparse24_int8_gemm_avx2_omp(
    int M, int N, int K,
    const float* X,
    const int8_t* values,
    const uint8_t* indices,
    const float* scales,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 4) != 0 || !X || !values || !indices || !scales || !Y) {
        return;
    }

    if (M < 8) {
        sparse24_int8_gemv_smallm_avx2_omp(M, N, K, X, values, indices, scales, Y);
        return;
    }

    const int ng = K / 4;
    const int meta_bytes = (ng + 1) / 2;
    const int nz_per_row = K / 2;
    const int full_pairs = ng / 2; // number of full metadata bytes (each holds 2 groups = 8 K)

    std::vector<float> Xt(static_cast<size_t>(K) * 16);

    int m0 = 0;
    // Process 16-row strips of M
    for (; m0 + 16 <= M; m0 += 16) {
        for (int k = 0; k < K; ++k) {
            float* dst = Xt.data() + static_cast<size_t>(k) * 16;
            for (int r = 0; r < 16; ++r) {
                dst[r] = X[static_cast<size_t>(m0 + r) * K + k];
            }
        }

        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            const int8_t* v_row = values + static_cast<size_t>(n) * nz_per_row;
            const uint8_t* idx_row = indices + static_cast<size_t>(n) * meta_bytes;
            const __m256 vsc = _mm256_set1_ps(scales[n]);

            __m256 sum0 = _mm256_setzero_ps();
            __m256 sum1 = _mm256_setzero_ps();

            for (int pb0 = 0; pb0 < full_pairs; pb0 += 32) {
                const int pb_end = std::min(full_pairs, pb0 + 32);
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 b0 = _mm256_setzero_ps();
                __m256 b1 = _mm256_setzero_ps();

                for (int pb = pb0; pb < pb_end; ++pb) {
                    const uint8_t b = idx_row[pb];
                    const int k_base = pb * 8;
                    const float* xt = Xt.data() + static_cast<size_t>(k_base) * 16;

                    const float* x0 = xt + static_cast<size_t>(b & 3) * 16;
                    const float* x1 = xt + static_cast<size_t>((b >> 2) & 3) * 16;
                    const float* x2 = xt + static_cast<size_t>(4 + ((b >> 4) & 3)) * 16;
                    const float* x3 = xt + static_cast<size_t>(4 + ((b >> 6) & 3)) * 16;

                    const __m256 w0 = _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 0]));
                    const __m256 w1 = _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 1]));
                    const __m256 w2 = _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 2]));
                    const __m256 w3 = _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 3]));

                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0),     w0, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + 8), w0, a1);
                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(x1),     w1, b0);
                    b1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + 8), w1, b1);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x2),     w2, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + 8), w2, a1);
                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(x3),     w3, b0);
                    b1 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + 8), w3, b1);
                }
                sum0 = _mm256_add_ps(sum0, _mm256_add_ps(a0, b0));
                sum1 = _mm256_add_ps(sum1, _mm256_add_ps(a1, b1));
            }

            if ((ng & 1) != 0) {
                const int g = ng - 1;
                const uint8_t nib = idx_row[g >> 1] & 0x0Fu;
                const float* xt = Xt.data() + static_cast<size_t>(4 * g) * 16;
                const float* x0 = xt + static_cast<size_t>(nib & 3) * 16;
                const float* x1 = xt + static_cast<size_t>((nib >> 2) & 3) * 16;
                const __m256 w0 = _mm256_set1_ps(static_cast<float>(v_row[2 * g + 0]));
                const __m256 w1 = _mm256_set1_ps(static_cast<float>(v_row[2 * g + 1]));
                sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0),     w0, sum0);
                sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + 8), w0, sum1);
                sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(x1),     w1, sum0);
                sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + 8), w1, sum1);
            }

            alignas(32) float out16[16];
            _mm256_store_ps(out16,     _mm256_mul_ps(sum0, vsc));
            _mm256_store_ps(out16 + 8, _mm256_mul_ps(sum1, vsc));
            for (int r = 0; r < 16; ++r) {
                Y[static_cast<size_t>(m0 + r) * N + n] = out16[r];
            }
        }
    }

    // Process 8-row strip if remaining M >= 8
    if (m0 + 8 <= M) {
        for (int k = 0; k < K; ++k) {
            float* dst = Xt.data() + static_cast<size_t>(k) * 8;
            for (int r = 0; r < 8; ++r) {
                dst[r] = X[static_cast<size_t>(m0 + r) * K + k];
            }
        }

        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            const int8_t* v_row = values + static_cast<size_t>(n) * nz_per_row;
            const uint8_t* idx_row = indices + static_cast<size_t>(n) * meta_bytes;
            const __m256 vsc = _mm256_set1_ps(scales[n]);
            __m256 sum0 = _mm256_setzero_ps();

            for (int pb0 = 0; pb0 < full_pairs; pb0 += 32) {
                const int pb_end = std::min(full_pairs, pb0 + 32);
                __m256 a0 = _mm256_setzero_ps();
                __m256 b0 = _mm256_setzero_ps();
                for (int pb = pb0; pb < pb_end; ++pb) {
                    const uint8_t b = idx_row[pb];
                    const float* xt = Xt.data() + static_cast<size_t>(pb * 8) * 8;
                    const float* x0 = xt + static_cast<size_t>(b & 3) * 8;
                    const float* x1 = xt + static_cast<size_t>((b >> 2) & 3) * 8;
                    const float* x2 = xt + static_cast<size_t>(4 + ((b >> 4) & 3)) * 8;
                    const float* x3 = xt + static_cast<size_t>(4 + ((b >> 6) & 3)) * 8;
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0), _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 0])), a0);
                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(x1), _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 1])), b0);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x2), _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 2])), a0);
                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(x3), _mm256_set1_ps(static_cast<float>(v_row[4 * pb + 3])), b0);
                }
                sum0 = _mm256_add_ps(sum0, _mm256_add_ps(a0, b0));
            }

            if ((ng & 1) != 0) {
                const int g = ng - 1;
                const uint8_t nib = idx_row[g >> 1] & 0x0Fu;
                const float* xt = Xt.data() + static_cast<size_t>(4 * g) * 8;
                sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + static_cast<size_t>(nib & 3) * 8),
                                       _mm256_set1_ps(static_cast<float>(v_row[2 * g + 0])), sum0);
                sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + static_cast<size_t>((nib >> 2) & 3) * 8),
                                       _mm256_set1_ps(static_cast<float>(v_row[2 * g + 1])), sum0);
            }

            alignas(32) float out8[8];
            _mm256_store_ps(out8, _mm256_mul_ps(sum0, vsc));
            for (int r = 0; r < 8; ++r) {
                Y[static_cast<size_t>(m0 + r) * N + n] = out8[r];
            }
        }
        m0 += 8;
    }

    // Remainder rows (M - m0 < 8)
    if (m0 < M) {
        sparse24_int8_gemv_smallm_avx2_omp(
            M - m0, N, K,
            X + static_cast<size_t>(m0) * K,
            values, indices, scales,
            Y + static_cast<size_t>(m0) * N
        );
    }
}

} // namespace northstar::kernels::v58
