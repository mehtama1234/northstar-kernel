#pragma once
// v39_fp16_bf16_f16c:
// Native Hardware F16C (IEEE-754 FP16) + BFloat16 Mixed-Precision AVX2+FMA+OpenMP GEMM.
//
// Features:
//   - IEEE-754 FP16: hardware x86 F16C `_mm256_cvtph_ps` / `_mm256_cvtps_ph` (exact 2.00x compression vs FP32).
//   - BFloat16: AVX2 bit-shift decode `_mm256_slli_epi32(_mm256_cvtepu16_epi32(...), 16)` +
//     vectorized IEEE round-to-nearest-even (RNE) encoder (exact 2.00x compression vs FP32).
//   - Decode (M == 1): 1x4 register-blocked micro-kernel with 2x8 K-unrolling & L1 prefetch + OpenMP 4T.
//   - Prefill (M > 1): L1d K-tiled (BK=128) AVX2 8x8 panel transpose + 6x16 outer-product FMA micro-kernel
//     (12 YMM accumulators, zero horizontal sums, zero register spills) + OpenMP 4T.
//   - Full arbitrary-shape support (odd M, N, K) with zero out-of-bounds reads/writes (ASan+UBSan clean).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v39 {

// ============================================================================
// Scalar & AVX2 Codecs: IEEE-754 FP16 (Hardware F16C) and BFloat16 (RNE)
// ============================================================================

inline uint16_t encode_fp16_scalar(float x) {
    __m128 vx = _mm_set_ss(x);
    __m128i vh = _mm_cvtps_ph(vx, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(vh) & 0xFFFF);
}

inline float decode_fp16_scalar(uint16_t h) {
    __m128i vh = _mm_cvtsi32_si128(static_cast<int>(h));
    __m128 vx = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vx);
}

inline __m128i encode_fp16_8_avx2(__m256 v) {
    return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
}

inline __m256 decode_fp16_8_avx2(const uint16_t* p) {
    __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtph_ps(vh);
}

inline uint16_t encode_bf16_scalar(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // preserve quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float decode_bf16_scalar(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline __m128i encode_bf16_8_avx2(__m256 v) {
    const __m256i u = _mm256_castps_si256(v);
    const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i inf_bits = _mm256_set1_epi32(0x7F800000);
    const __m256i is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, abs_mask), inf_bits);

    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    const __m256i qnan = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x0040));

    const __m256i res32 = _mm256_blendv_epi8(rounded, qnan, is_nan);
    const __m128i lo = _mm256_castsi256_si128(res32);
    const __m128i hi = _mm256_extracti128_si256(res32, 1);
    return _mm_packus_epi32(lo, hi);
}

inline __m256 decode_bf16_8_avx2(const uint16_t* p) {
    __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
    return _mm256_castsi256_ps(v32);
}

// ============================================================================
// Packing, Dequantization, and Exact FP64 Reference Helpers
// ============================================================================

inline void pack_fp16(int N, int K, const float* W_fp32, uint16_t* W_fp16) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        __m256 v = _mm256_loadu_ps(W_fp32 + i);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(W_fp16 + i), encode_fp16_8_avx2(v));
    }
    for (; i < total; ++i) {
        W_fp16[i] = encode_fp16_scalar(W_fp32[i]);
    }
}

inline void dequant_fp16_to_fp32(int N, int K, const uint16_t* W_fp16, float* W_fp32) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        _mm256_storeu_ps(W_fp32 + i, decode_fp16_8_avx2(W_fp16 + i));
    }
    for (; i < total; ++i) {
        W_fp32[i] = decode_fp16_scalar(W_fp16[i]);
    }
}

inline void pack_bf16(int N, int K, const float* W_fp32, uint16_t* W_bf16) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        __m256 v = _mm256_loadu_ps(W_fp32 + i);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(W_bf16 + i), encode_bf16_8_avx2(v));
    }
    for (; i < total; ++i) {
        W_bf16[i] = encode_bf16_scalar(W_fp32[i]);
    }
}

inline void dequant_bf16_to_fp32(int N, int K, const uint16_t* W_bf16, float* W_fp32) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        _mm256_storeu_ps(W_fp32 + i, decode_bf16_8_avx2(W_bf16 + i));
    }
    for (; i < total; ++i) {
        W_fp32[i] = decode_bf16_scalar(W_bf16[i]);
    }
}

inline void ref_fp16_matmul_fp64(
    int M, int N, int K,
    const float* X,
    const uint16_t* W_fp16,
    float* Y_ref
) {
    #pragma omp parallel for schedule(static) if(M * N >= 256)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint16_t* w_row = W_fp16 + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x_row[k]) * static_cast<double>(decode_fp16_scalar(w_row[k]));
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

inline void ref_bf16_matmul_fp64(
    int M, int N, int K,
    const float* X,
    const uint16_t* W_bf16,
    float* Y_ref
) {
    #pragma omp parallel for schedule(static) if(M * N >= 256)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint16_t* w_row = W_bf16 + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x_row[k]) * static_cast<double>(decode_bf16_scalar(w_row[k]));
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

// ============================================================================
// Internal SIMD Helpers
// ============================================================================

inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// In-register 8x8 FP32 transpose: rows r0..r7 become cols c0..c7
inline void transpose8x8_ps(
    __m256& r0, __m256& r1, __m256& r2, __m256& r3,
    __m256& r4, __m256& r5, __m256& r6, __m256& r7
) {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

enum class HalfFormat { FP16, BF16 };

template <HalfFormat Fmt>
inline __m256 decode8_u16(const uint16_t* p) {
    if constexpr (Fmt == HalfFormat::FP16) {
        return decode_fp16_8_avx2(p);
    } else {
        return decode_bf16_8_avx2(p);
    }
}

template <HalfFormat Fmt>
inline float decode1_u16(uint16_t v) {
    if constexpr (Fmt == HalfFormat::FP16) {
        return decode_fp16_scalar(v);
    } else {
        return decode_bf16_scalar(v);
    }
}

template <HalfFormat Fmt>
inline float dot_row_u16_avx2(int K, const float* x_row, const uint16_t* w_row) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_row + k),     decode8_u16<Fmt>(w_row + k),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x_row + k + 8), decode8_u16<Fmt>(w_row + k + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; k + 8 <= K; k += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_row + k), decode8_u16<Fmt>(w_row + k), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; k < K; ++k) {
        sum += x_row[k] * decode1_u16<Fmt>(w_row[k]);
    }
    return sum;
}

// ============================================================================
// Templated Mixed-Precision AVX2+FMA+OpenMP GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
// ============================================================================
template <HalfFormat Fmt>
inline void half_matmul_avx2_omp(
    int M, int N, int K,
    const float* X,
    const uint16_t* W,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    // ------------------------------------------------------------------------
    // 1) Decode GEMV (M == 1): 1x4 register-blocked micro-kernel + OpenMP 4T
    // ------------------------------------------------------------------------
    if (M == 1) {
        const int n_blocks = N / 4;
        #pragma omp parallel for schedule(static) if(n_blocks >= 16)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const uint16_t* w0 = W + static_cast<size_t>(n + 0) * K;
            const uint16_t* w1 = W + static_cast<size_t>(n + 1) * K;
            const uint16_t* w2 = W + static_cast<size_t>(n + 2) * K;
            const uint16_t* w3 = W + static_cast<size_t>(n + 3) * K;

            __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();

            int k = 0;
            for (; k + 16 <= K; k += 16) {
                if (k + 128 < K) {
                    _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w2 + k + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w3 + k + 128), _MM_HINT_T0);
                }
                __m256 x0 = _mm256_loadu_ps(X + k);
                __m256 x1 = _mm256_loadu_ps(X + k + 8);

                a0 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w0 + k),     a0);
                b0 = _mm256_fmadd_ps(x1, decode8_u16<Fmt>(w0 + k + 8), b0);
                a1 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w1 + k),     a1);
                b1 = _mm256_fmadd_ps(x1, decode8_u16<Fmt>(w1 + k + 8), b1);
                a2 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w2 + k),     a2);
                b2 = _mm256_fmadd_ps(x1, decode8_u16<Fmt>(w2 + k + 8), b2);
                a3 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w3 + k),     a3);
                b3 = _mm256_fmadd_ps(x1, decode8_u16<Fmt>(w3 + k + 8), b3);
            }
            a0 = _mm256_add_ps(a0, b0);
            a1 = _mm256_add_ps(a1, b1);
            a2 = _mm256_add_ps(a2, b2);
            a3 = _mm256_add_ps(a3, b3);

            for (; k + 8 <= K; k += 8) {
                __m256 x0 = _mm256_loadu_ps(X + k);
                a0 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w0 + k), a0);
                a1 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w1 + k), a1);
                a2 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w2 + k), a2);
                a3 = _mm256_fmadd_ps(x0, decode8_u16<Fmt>(w3 + k), a3);
            }

            float s0 = hsum256_ps(a0);
            float s1 = hsum256_ps(a1);
            float s2 = hsum256_ps(a2);
            float s3 = hsum256_ps(a3);
            for (; k < K; ++k) {
                float xv = X[k];
                s0 += xv * decode1_u16<Fmt>(w0[k]);
                s1 += xv * decode1_u16<Fmt>(w1[k]);
                s2 += xv * decode1_u16<Fmt>(w2[k]);
                s3 += xv * decode1_u16<Fmt>(w3[k]);
            }
            Y[n + 0] = s0;
            Y[n + 1] = s1;
            Y[n + 2] = s2;
            Y[n + 3] = s3;
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            Y[n] = dot_row_u16_avx2<Fmt>(K, X, W + static_cast<size_t>(n) * K);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // 2) Prefill GEMM (M > 1): L1d K-tiled (BK=128) + AVX2 8x8 transpose +
    //    6x16 outer-product FMA micro-kernel (12 YMM accumulators, zero hsum)
    // ------------------------------------------------------------------------
    constexpr int BK = 128;
    const int n_panels = N / 16;

    #pragma omp parallel for schedule(static) if(n_panels >= 4)
    for (int np = 0; np < n_panels; ++np) {
        const int n = np * 16;
        alignas(32) float w_panel[BK][16]; // 8 KiB L1d-resident transposed weight panel

        for (int m = 0; m < M; ++m) {
            float* dst = Y + static_cast<size_t>(m) * N + n;
            _mm256_storeu_ps(dst + 0, _mm256_setzero_ps());
            _mm256_storeu_ps(dst + 8, _mm256_setzero_ps());
        }

        for (int k0 = 0; k0 < K; k0 += BK) {
            const int k_len = std::min(BK, K - k0);

            // Decode and transpose 16 weight rows x k_len cols into w_panel[k][0..15]
            int k = 0;
            for (; k + 8 <= k_len; k += 8) {
                const int gk = k0 + k;
                // First 8 columns (n + 0..7)
                __m256 r0 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 0) * K + gk);
                __m256 r1 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 1) * K + gk);
                __m256 r2 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 2) * K + gk);
                __m256 r3 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 3) * K + gk);
                __m256 r4 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 4) * K + gk);
                __m256 r5 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 5) * K + gk);
                __m256 r6 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 6) * K + gk);
                __m256 r7 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 7) * K + gk);
                transpose8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
                _mm256_store_ps(&w_panel[k + 0][0], r0);
                _mm256_store_ps(&w_panel[k + 1][0], r1);
                _mm256_store_ps(&w_panel[k + 2][0], r2);
                _mm256_store_ps(&w_panel[k + 3][0], r3);
                _mm256_store_ps(&w_panel[k + 4][0], r4);
                _mm256_store_ps(&w_panel[k + 5][0], r5);
                _mm256_store_ps(&w_panel[k + 6][0], r6);
                _mm256_store_ps(&w_panel[k + 7][0], r7);

                // Next 8 columns (n + 8..15)
                __m256 q0 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 8)  * K + gk);
                __m256 q1 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 9)  * K + gk);
                __m256 q2 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 10) * K + gk);
                __m256 q3 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 11) * K + gk);
                __m256 q4 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 12) * K + gk);
                __m256 q5 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 13) * K + gk);
                __m256 q6 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 14) * K + gk);
                __m256 q7 = decode8_u16<Fmt>(W + static_cast<size_t>(n + 15) * K + gk);
                transpose8x8_ps(q0, q1, q2, q3, q4, q5, q6, q7);
                _mm256_store_ps(&w_panel[k + 0][8], q0);
                _mm256_store_ps(&w_panel[k + 1][8], q1);
                _mm256_store_ps(&w_panel[k + 2][8], q2);
                _mm256_store_ps(&w_panel[k + 3][8], q3);
                _mm256_store_ps(&w_panel[k + 4][8], q4);
                _mm256_store_ps(&w_panel[k + 5][8], q5);
                _mm256_store_ps(&w_panel[k + 6][8], q6);
                _mm256_store_ps(&w_panel[k + 7][8], q7);
            }
            for (; k < k_len; ++k) {
                const int gk = k0 + k;
                for (int c = 0; c < 16; ++c) {
                    w_panel[k][c] = decode1_u16<Fmt>(W[static_cast<size_t>(n + c) * K + gk]);
                }
            }

            // 6x16 outer-product FMA micro-kernel
            int m = 0;
            for (; m + 6 <= M; m += 6) {
                const float* xr0 = X + static_cast<size_t>(m + 0) * K + k0;
                const float* xr1 = X + static_cast<size_t>(m + 1) * K + k0;
                const float* xr2 = X + static_cast<size_t>(m + 2) * K + k0;
                const float* xr3 = X + static_cast<size_t>(m + 3) * K + k0;
                const float* xr4 = X + static_cast<size_t>(m + 4) * K + k0;
                const float* xr5 = X + static_cast<size_t>(m + 5) * K + k0;

                float* y0 = Y + static_cast<size_t>(m + 0) * N + n;
                float* y1 = Y + static_cast<size_t>(m + 1) * N + n;
                float* y2 = Y + static_cast<size_t>(m + 2) * N + n;
                float* y3 = Y + static_cast<size_t>(m + 3) * N + n;
                float* y4 = Y + static_cast<size_t>(m + 4) * N + n;
                float* y5 = Y + static_cast<size_t>(m + 5) * N + n;

                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

                for (int kk = 0; kk < k_len; ++kk) {
                    __m256 wv0 = _mm256_load_ps(&w_panel[kk][0]);
                    __m256 wv1 = _mm256_load_ps(&w_panel[kk][8]);

                    __m256 xv = _mm256_broadcast_ss(xr0 + kk);
                    c00 = _mm256_fmadd_ps(xv, wv0, c00);
                    c01 = _mm256_fmadd_ps(xv, wv1, c01);

                    xv = _mm256_broadcast_ss(xr1 + kk);
                    c10 = _mm256_fmadd_ps(xv, wv0, c10);
                    c11 = _mm256_fmadd_ps(xv, wv1, c11);

                    xv = _mm256_broadcast_ss(xr2 + kk);
                    c20 = _mm256_fmadd_ps(xv, wv0, c20);
                    c21 = _mm256_fmadd_ps(xv, wv1, c21);

                    xv = _mm256_broadcast_ss(xr3 + kk);
                    c30 = _mm256_fmadd_ps(xv, wv0, c30);
                    c31 = _mm256_fmadd_ps(xv, wv1, c31);

                    xv = _mm256_broadcast_ss(xr4 + kk);
                    c40 = _mm256_fmadd_ps(xv, wv0, c40);
                    c41 = _mm256_fmadd_ps(xv, wv1, c41);

                    xv = _mm256_broadcast_ss(xr5 + kk);
                    c50 = _mm256_fmadd_ps(xv, wv0, c50);
                    c51 = _mm256_fmadd_ps(xv, wv1, c51);
                }

                _mm256_storeu_ps(y0 + 0, _mm256_add_ps(_mm256_loadu_ps(y0 + 0), c00));
                _mm256_storeu_ps(y0 + 8, _mm256_add_ps(_mm256_loadu_ps(y0 + 8), c01));
                _mm256_storeu_ps(y1 + 0, _mm256_add_ps(_mm256_loadu_ps(y1 + 0), c10));
                _mm256_storeu_ps(y1 + 8, _mm256_add_ps(_mm256_loadu_ps(y1 + 8), c11));
                _mm256_storeu_ps(y2 + 0, _mm256_add_ps(_mm256_loadu_ps(y2 + 0), c20));
                _mm256_storeu_ps(y2 + 8, _mm256_add_ps(_mm256_loadu_ps(y2 + 8), c21));
                _mm256_storeu_ps(y3 + 0, _mm256_add_ps(_mm256_loadu_ps(y3 + 0), c30));
                _mm256_storeu_ps(y3 + 8, _mm256_add_ps(_mm256_loadu_ps(y3 + 8), c31));
                _mm256_storeu_ps(y4 + 0, _mm256_add_ps(_mm256_loadu_ps(y4 + 0), c40));
                _mm256_storeu_ps(y4 + 8, _mm256_add_ps(_mm256_loadu_ps(y4 + 8), c41));
                _mm256_storeu_ps(y5 + 0, _mm256_add_ps(_mm256_loadu_ps(y5 + 0), c50));
                _mm256_storeu_ps(y5 + 8, _mm256_add_ps(_mm256_loadu_ps(y5 + 8), c51));
            }

            // Remaining M tail rows (1..5 rows)
            for (; m < M; ++m) {
                const float* xr = X + static_cast<size_t>(m) * K + k0;
                float* ym = Y + static_cast<size_t>(m) * N + n;
                __m256 c0 = _mm256_setzero_ps();
                __m256 c1 = _mm256_setzero_ps();
                for (int kk = 0; kk < k_len; ++kk) {
                    __m256 xv = _mm256_broadcast_ss(xr + kk);
                    c0 = _mm256_fmadd_ps(xv, _mm256_load_ps(&w_panel[kk][0]), c0);
                    c1 = _mm256_fmadd_ps(xv, _mm256_load_ps(&w_panel[kk][8]), c1);
                }
                _mm256_storeu_ps(ym + 0, _mm256_add_ps(_mm256_loadu_ps(ym + 0), c0));
                _mm256_storeu_ps(ym + 8, _mm256_add_ps(_mm256_loadu_ps(ym + 8), c1));
            }
        }
    }

    // Tail handling for N % 16 != 0
    if (n_panels * 16 < N) {
        #pragma omp parallel for schedule(static) if(M >= 4)
        for (int m = 0; m < M; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            for (int n = n_panels * 16; n < N; ++n) {
                Y[static_cast<size_t>(m) * N + n] =
                    dot_row_u16_avx2<Fmt>(K, xr, W + static_cast<size_t>(n) * K);
            }
        }
    }
}

// Public entry points
inline void fp16_matmul_avx2_omp(
    int M, int N, int K,
    const float* X,
    const uint16_t* W_fp16,
    float* Y
) {
    half_matmul_avx2_omp<HalfFormat::FP16>(M, N, K, X, W_fp16, Y);
}

inline void bf16_matmul_avx2_omp(
    int M, int N, int K,
    const float* X,
    const uint16_t* W_bf16,
    float* Y
) {
    half_matmul_avx2_omp<HalfFormat::BF16>(M, N, K, X, W_bf16, Y);
}

} // namespace northstar::kernels::v39
