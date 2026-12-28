#pragma once
// v5_avx2_l2_dp:
// L1/L2-tiled single-pass AVX2 integer dot-product kernels for Q8_0 and Q4_0 weights.
//
// Key architectural fixes over v4_avx2_int8_dp:
//   1) Eliminates v4's double W_q8 scan per M-block: uses a single-pass 2x4 register-blocked
//      micro-kernel (8 YMM accumulators live, 8 YMM scratch -> zero register spills on AVX2).
//   2) K-tiling (BK=64 blocks = 2048 elements) + outer N-tiling (BN=16 cols = 64B cache line):
//      - 4 weight rows x BK=64 blocks = 9.2 KB (Q8_0) or 5.1 KB (Q4_0), 100% L1d resident
//        across all M rows in the K-tile!
//      - X_q8 tile (M x BK) stays L2/L3 resident and shared across all 4 cores.
//      - Disjoint 16-column N-tiles eliminate false sharing on Y writes.
//   3) Q4_0 direct AVX2 nibble-unpack dot-product:
//      - Unpacks 16 bytes -> 32 unsigned nibbles [0..15] in 4 instructions (load, srli, set_m128i, and).
//      - Uses unsigned-offset algebra: sum((u - 8) * x) = sum(u * x) - 8 * sum(x).
//        Since u in [0..15] and x in [-127..127], pairwise sum <= 3810 << 32767 (zero int16 overflow),
//        eliminating ALL _mm256_abs_epi8 / _mm256_sign_epi8 instructions in the inner loop!
//      - Separates the 1/32nd-work bias dot product (x_bias * w_scale) outside the hot nibble loop
//        so zero XMM/YMM registers are consumed by scalar bias accumulators (zero register spilling!).

#include "../oracle/oracle_q4.hpp"
#include "v4_avx2_int8_dp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v5 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::oracle::Q4Block;
using northstar::oracle::Q4_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;

// Quantize float[M, K] -> Q8Block[M, K/32] on the fly (parallelized over M).
// When NeedQ4Bias is true, also writes x_bias[m * nb + b] = 8.0f * scale * sum(qs[0..31]).
template <bool NeedQ4Bias>
inline void quantize_x_q8_v5(int M, int K, const float* X, Q8Block* X_q8, float* x_bias = nullptr) {
    const int nb = K / Q8_BLOCK_SIZE;
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        Q8Block* dst_row = X_q8 + static_cast<size_t>(m) * nb;
        float* bias_row = NeedQ4Bias ? (x_bias + static_cast<size_t>(m) * nb) : nullptr;
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i ones8  = _mm256_set1_epi8(1);

        for (int b = 0; b < nb; ++b) {
            const float* xb = x_row + b * Q8_BLOCK_SIZE;
            __m256 x0 = _mm256_loadu_ps(xb + 0);
            __m256 x1 = _mm256_loadu_ps(xb + 8);
            __m256 x2 = _mm256_loadu_ps(xb + 16);
            __m256 x3 = _mm256_loadu_ps(xb + 24);

            __m256 m0 = _mm256_and_ps(x0, abs_mask);
            __m256 m1 = _mm256_and_ps(x1, abs_mask);
            __m256 m2 = _mm256_and_ps(x2, abs_mask);
            __m256 m3 = _mm256_and_ps(x3, abs_mask);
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
            __m256i iv0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
            __m256i iv1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, v_inv));
            __m256i iv2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, v_inv));
            __m256i iv3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, v_inv));

            __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(iv0), _mm256_extracti128_si256(iv0, 1));
            __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(iv1), _mm256_extracti128_si256(iv1, 1));
            __m128i p16_2 = _mm_packs_epi32(_mm256_castsi256_si128(iv2), _mm256_extracti128_si256(iv2, 1));
            __m128i p16_3 = _mm_packs_epi32(_mm256_castsi256_si128(iv3), _mm256_extracti128_si256(iv3, 1));

            __m128i p8_lo = _mm_packs_epi16(p16_0, p16_1);
            __m128i p8_hi = _mm_packs_epi16(p16_2, p16_3);
            __m256i qv = _mm256_set_m128i(p8_hi, p8_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row[b].qs), qv);

            if constexpr (NeedQ4Bias) {
                __m256i s16 = _mm256_maddubs_epi16(ones8, qv);
                __m256i s32 = _mm256_madd_epi16(s16, ones16);
                __m128i sh  = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
                sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(1, 0, 3, 2)));
                sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(2, 3, 0, 1)));
                int sum_q = _mm_cvtsi128_si32(sh);
                bias_row[b] = 8.0f * scale * static_cast<float>(sum_q);
            }
        }
    }
}

// ============================================================================
// v5 Q8_0 MatMul: L1/L2-tiled single-pass 2x4 AVX2 int8xint8 dot-product
// ============================================================================
inline void q8_matmul_l2_dp(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* Y
) {
    const int nb = K / Q8_BLOCK_SIZE;
    static std::vector<Q8Block> X_q8;
    const size_t x_need = static_cast<size_t>(M) * nb;
    if (X_q8.size() < x_need) X_q8.resize(x_need);
    quantize_x_q8_v5<false>(M, K, X, X_q8.data());

    // Fast path: Decode (M == 1) — 1x4 micro-kernel with hoisted X load + abs(X)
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
            const __m256i ones = _mm256_set1_epi16(1);

            for (int b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 4]), _MM_HINT_T0);
                }
                const float xs = xr[b].scale;
                __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr[b].qs));
                __m256i ax = _mm256_abs_epi8(vx);

                auto acc_row = [&](const Q8Block& wb, __m256& acc) {
                    __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb.qs));
                    __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)), ones);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xs * wb.scale), acc);
                };
                acc_row(w0[b], acc0);
                acc_row(w1[b], acc1);
                acc_row(w2[b], acc2);
                acc_row(w3[b], acc3);
            }
            Y[n + 0] = hsum256_ps(acc0);
            Y[n + 1] = hsum256_ps(acc1);
            Y[n + 2] = hsum256_ps(acc2);
            Y[n + 3] = hsum256_ps(acc3);
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            const Q8Block* w0 = W_q8 + static_cast<size_t>(n) * nb;
            __m256 acc = _mm256_setzero_ps();
            const __m256i ones = _mm256_set1_epi16(1);
            for (int b = 0; b < nb; ++b) {
                __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr[b].qs));
                __m256i ax = _mm256_abs_epi8(vx);
                __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[b].qs));
                __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)), ones);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xr[b].scale * w0[b].scale), acc);
            }
            Y[n] = hsum256_ps(acc);
        }
        return;
    }

    // GEMM (M > 1):
    // Parallelize over N-tiles of BN=16 cols (disjoint 64B cache lines in Y).
    // Inside each 4-col weight group, tile K by BK=32 blocks:
    //   - Pre-pack 32-byte aligned w_buf (4 KB) + aw_buf = |w| (4 KB) ONCE per K-tile -> 8 KB L1d resident!
    //   - Eliminates unaligned 36B-stride cache-line splits AND all inner-loop vpabsb instructions!
    //   - X_q8 tile (64 x 32 x 36B = 73 KB) stays hot in L2 cache.
    constexpr int BK = 32;
    constexpr int BN = 16;
    const int n_tiles = (N + BN - 1) / BN;

    #pragma omp parallel
    {
        std::vector<float> y_tile(static_cast<size_t>(M) * 4);
        alignas(32) float ws_buf[4][BK];
        alignas(32) int8_t w_buf[4][BK][32];
        alignas(32) int8_t aw_buf[4][BK][32];

        #pragma omp for schedule(dynamic, 2)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, N);

            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                const Q8Block* w0 = W_q8 + static_cast<size_t>(n + 0) * nb;
                const Q8Block* w1 = W_q8 + static_cast<size_t>(n + 1) * nb;
                const Q8Block* w2 = W_q8 + static_cast<size_t>(n + 2) * nb;
                const Q8Block* w3 = W_q8 + static_cast<size_t>(n + 3) * nb;

                std::fill(y_tile.begin(), y_tile.end(), 0.0f);

                for (int kb = 0; kb < nb; kb += BK) {
                    const int k_end = std::min(kb + BK, nb);
                    const int len = k_end - kb;
                    const __m256i ones = _mm256_set1_epi16(1);

                    // Pack 4 x len Q8 blocks ONCE into 32B-aligned L1d buffers (w and |w|)
                    for (int i = 0; i < len; ++i) {
                        const Q8Block* ws_ptrs[4] = { &w0[kb + i], &w1[kb + i], &w2[kb + i], &w3[kb + i] };
                        for (int j = 0; j < 4; ++j) {
                            ws_buf[j][i] = ws_ptrs[j]->scale;
                            __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws_ptrs[j]->qs));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(w_buf[j][i]), vw);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(aw_buf[j][i]), _mm256_abs_epi8(vw));
                        }
                    }

                    int m = 0;
                    for (; m + 1 < M; m += 2) {
                        const Q8Block* x0 = X_q8.data() + static_cast<size_t>(m + 0) * nb + kb;
                        const Q8Block* x1 = X_q8.data() + static_cast<size_t>(m + 1) * nb + kb;

                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                        __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

                        for (int i = 0; i < len; ++i) {
                            const float xs0 = x0[i].scale;
                            const float xs1 = x1[i].scale;
                            __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                            __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].qs));

                            auto acc_col = [&](int j, __m256& a0, __m256& a1) {
                                const float ws = ws_buf[j][i];
                                __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_buf[j][i]));
                                __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw_buf[j][i]));
                                __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, vw)), ones);
                                __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, vw)), ones);
                                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(xs1 * ws), a1);
                            };

                            acc_col(0, c00, c10);
                            acc_col(1, c01, c11);
                            acc_col(2, c02, c12);
                            acc_col(3, c03, c13);
                        }
                        y_tile[static_cast<size_t>(m + 0) * 4 + 0] += hsum256_ps(c00);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 1] += hsum256_ps(c01);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 2] += hsum256_ps(c02);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 3] += hsum256_ps(c03);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 0] += hsum256_ps(c10);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 1] += hsum256_ps(c11);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 2] += hsum256_ps(c12);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 3] += hsum256_ps(c13);
                    }
                    for (; m < M; ++m) {
                        const Q8Block* x0 = X_q8.data() + static_cast<size_t>(m) * nb + kb;
                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                        for (int i = 0; i < len; ++i) {
                            const float xs0 = x0[i].scale;
                            __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                            auto acc_1 = [&](int j, __m256& a0) {
                                __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_buf[j][i]));
                                __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw_buf[j][i]));
                                __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, vw)), ones);
                                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws_buf[j][i]), a0);
                            };
                            acc_1(0, c00);
                            acc_1(1, c01);
                            acc_1(2, c02);
                            acc_1(3, c03);
                        }
                        y_tile[static_cast<size_t>(m) * 4 + 0] += hsum256_ps(c00);
                        y_tile[static_cast<size_t>(m) * 4 + 1] += hsum256_ps(c01);
                        y_tile[static_cast<size_t>(m) * 4 + 2] += hsum256_ps(c02);
                        y_tile[static_cast<size_t>(m) * 4 + 3] += hsum256_ps(c03);
                    }
                }

                for (int m = 0; m < M; ++m) {
                    float* y_dst = Y + static_cast<size_t>(m) * N + n;
                    y_dst[0] = y_tile[static_cast<size_t>(m) * 4 + 0];
                    y_dst[1] = y_tile[static_cast<size_t>(m) * 4 + 1];
                    y_dst[2] = y_tile[static_cast<size_t>(m) * 4 + 2];
                    y_dst[3] = y_tile[static_cast<size_t>(m) * 4 + 3];
                }
            }
            for (; n < n_end; ++n) {
                const Q8Block* w0 = W_q8 + static_cast<size_t>(n) * nb;
                const __m256i ones = _mm256_set1_epi16(1);
                for (int m = 0; m < M; ++m) {
                    const Q8Block* x0 = X_q8.data() + static_cast<size_t>(m) * nb;
                    __m256 acc = _mm256_setzero_ps();
                    for (int b = 0; b < nb; ++b) {
                        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs));
                        __m256i ax = _mm256_abs_epi8(vx);
                        __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[b].qs));
                        __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)), ones);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(x0[b].scale * w0[b].scale), acc);
                    }
                    Y[static_cast<size_t>(m) * N + n] = hsum256_ps(acc);
                }
            }
        }
    }
}

// ============================================================================
// v5 Q4_0 MatMul: Direct AVX2 4-bit nibble-unpack + unsigned-offset maddubs
// ============================================================================
inline __m256i unpack_q4_u8x32(const uint8_t* qs, __m256i mask0f) {
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    __m128i hi = _mm_srli_epi16(packed, 4);
    return _mm256_and_si256(_mm256_set_m128i(hi, packed), mask0f);
}

// Tiny SIMD dot product for Q4_0 bias correction: sum_{i=0..len-1} a[i] * b[i]
inline float dot_f32_avx2(const float* a, const float* b, int len) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < len; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s = hsum256_ps(acc);
    for (; i < len; ++i) s += a[i] * b[i];
    return s;
}

inline void q4_matmul_avx2_dp(
    int M, int N, int K,
    const float* X,
    const Q4Block* W_q4,
    float* Y
) {
    const int nb = K / Q4_BLOCK_SIZE;
    static std::vector<Q8Block> X_q8;
    static std::vector<float> X_bias;
    const size_t x_need = static_cast<size_t>(M) * nb;
    if (X_q8.size() < x_need) {
        X_q8.resize(x_need);
        X_bias.resize(x_need);
    }
    quantize_x_q8_v5<true>(M, K, X, X_q8.data(), X_bias.data());

    // Fast path: Decode (M == 1) — 1x4 micro-kernel
    if (M == 1) {
        const int n_blocks = N / 4;
        const Q8Block* xr = X_q8.data();
        const float* xbr = X_bias.data();
        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
            const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
            const Q4Block* w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
            const Q4Block* w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            const __m256i ones = _mm256_set1_epi16(1);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);

            for (int b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 4]), _MM_HINT_T0);
                }
                const float xs = xr[b].scale;
                const float xb = xbr[b];
                __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr[b].qs));

                auto acc_row = [&](const Q4Block& wb, __m256& acc, float& bias_acc) {
                    __m256i uw = unpack_q4_u8x32(wb.qs, mask0f);
                    __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx), ones);
                    const float ws = wb.scale;
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xs * ws), acc);
                    bias_acc += xb * ws;
                };
                acc_row(w0[b], acc0, b0);
                acc_row(w1[b], acc1, b1);
                acc_row(w2[b], acc2, b2);
                acc_row(w3[b], acc3, b3);
            }
            Y[n + 0] = hsum256_ps(acc0) - b0;
            Y[n + 1] = hsum256_ps(acc1) - b1;
            Y[n + 2] = hsum256_ps(acc2) - b2;
            Y[n + 3] = hsum256_ps(acc3) - b3;
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            const Q4Block* w0 = W_q4 + static_cast<size_t>(n) * nb;
            __m256 acc = _mm256_setzero_ps();
            float bias_acc = 0.0f;
            const __m256i ones = _mm256_set1_epi16(1);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            for (int b = 0; b < nb; ++b) {
                __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr[b].qs));
                __m256i uw = unpack_q4_u8x32(w0[b].qs, mask0f);
                __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx), ones);
                const float ws = w0[b].scale;
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xr[b].scale * ws), acc);
                bias_acc += xbr[b] * ws;
            }
            Y[n] = hsum256_ps(acc) - bias_acc;
        }
        return;
    }

    // GEMM (M > 1): L1/L2 K-tiled single-pass 2x4 micro-kernel with zero register spills!
    // Separating the bias correction (x_bias * w_scale) out of the hot nibble loop frees 8 XMM/YMM
    // registers so all 8 YMM accumulators + vx0, vx1, uw, ones, mask0f stay 100% in registers.
    constexpr int BK = 64;
    constexpr int BN = 16;
    const int n_tiles = (N + BN - 1) / BN;

    #pragma omp parallel
    {
        std::vector<float> y_tile(static_cast<size_t>(M) * 4);
        alignas(32) float ws0_buf[BK], ws1_buf[BK], ws2_buf[BK], ws3_buf[BK];
        alignas(32) uint8_t uw_buf[4][BK][32]; // 8 KB L1d-resident unpacked nibbles [0..15]

        #pragma omp for schedule(dynamic, 2)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, N);

            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
                const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
                const Q4Block* w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
                const Q4Block* w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

                std::fill(y_tile.begin(), y_tile.end(), 0.0f);

                for (int kb = 0; kb < nb; kb += BK) {
                    const int k_end = std::min(kb + BK, nb);
                    const int len = k_end - kb;
                    const __m256i ones = _mm256_set1_epi16(1);
                    const __m256i mask0f = _mm256_set1_epi8(0x0F);

                    // Unpack 4 x len Q4 blocks ONCE into 8 KB L1d buffer (reused across all M rows!)
                    for (int i = 0; i < len; ++i) {
                        ws0_buf[i] = w0[kb + i].scale;
                        ws1_buf[i] = w1[kb + i].scale;
                        ws2_buf[i] = w2[kb + i].scale;
                        ws3_buf[i] = w3[kb + i].scale;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[0][i]), unpack_q4_u8x32(w0[kb + i].qs, mask0f));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[1][i]), unpack_q4_u8x32(w1[kb + i].qs, mask0f));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[2][i]), unpack_q4_u8x32(w2[kb + i].qs, mask0f));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[3][i]), unpack_q4_u8x32(w3[kb + i].qs, mask0f));
                    }

                    int m = 0;
                    for (; m + 1 < M; m += 2) {
                        const Q8Block* x0 = X_q8.data() + static_cast<size_t>(m + 0) * nb + kb;
                        const Q8Block* x1 = X_q8.data() + static_cast<size_t>(m + 1) * nb + kb;

                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                        __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

                        for (int i = 0; i < len; ++i) {
                            const float xs0 = x0[i].scale;
                            const float xs1 = x1[i].scale;
                            __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                            __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].qs));

                            auto acc_col = [&](const uint8_t* uw_ptr, float ws, __m256& a0, __m256& a1) {
                                __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(uw_ptr));
                                __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx0), ones);
                                __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx1), ones);
                                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(xs1 * ws), a1);
                            };

                            acc_col(uw_buf[0][i], ws0_buf[i], c00, c10);
                            acc_col(uw_buf[1][i], ws1_buf[i], c01, c11);
                            acc_col(uw_buf[2][i], ws2_buf[i], c02, c12);
                            acc_col(uw_buf[3][i], ws3_buf[i], c03, c13);
                        }

                        const float* xb0 = X_bias.data() + static_cast<size_t>(m + 0) * nb + kb;
                        const float* xb1 = X_bias.data() + static_cast<size_t>(m + 1) * nb + kb;
                        y_tile[static_cast<size_t>(m + 0) * 4 + 0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws0_buf, len);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws1_buf, len);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws2_buf, len);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws3_buf, len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 0] += hsum256_ps(c10) - dot_f32_avx2(xb1, ws0_buf, len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 1] += hsum256_ps(c11) - dot_f32_avx2(xb1, ws1_buf, len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 2] += hsum256_ps(c12) - dot_f32_avx2(xb1, ws2_buf, len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 3] += hsum256_ps(c13) - dot_f32_avx2(xb1, ws3_buf, len);
                    }
                    for (; m < M; ++m) {
                        const Q8Block* x0 = X_q8.data() + static_cast<size_t>(m) * nb + kb;
                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                        for (int i = 0; i < len; ++i) {
                            const float xs0 = x0[i].scale;
                            __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                            auto acc_1 = [&](const uint8_t* uw_ptr, float ws, __m256& a0) {
                                __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(uw_ptr));
                                __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx0), ones);
                                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                            };
                            acc_1(uw_buf[0][i], ws0_buf[i], c00);
                            acc_1(uw_buf[1][i], ws1_buf[i], c01);
                            acc_1(uw_buf[2][i], ws2_buf[i], c02);
                            acc_1(uw_buf[3][i], ws3_buf[i], c03);
                        }
                        const float* xb0 = X_bias.data() + static_cast<size_t>(m) * nb + kb;
                        y_tile[static_cast<size_t>(m) * 4 + 0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws0_buf, len);
                        y_tile[static_cast<size_t>(m) * 4 + 1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws1_buf, len);
                        y_tile[static_cast<size_t>(m) * 4 + 2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws2_buf, len);
                        y_tile[static_cast<size_t>(m) * 4 + 3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws3_buf, len);
                    }
                }

                for (int m = 0; m < M; ++m) {
                    float* y_dst = Y + static_cast<size_t>(m) * N + n;
                    y_dst[0] = y_tile[static_cast<size_t>(m) * 4 + 0];
                    y_dst[1] = y_tile[static_cast<size_t>(m) * 4 + 1];
                    y_dst[2] = y_tile[static_cast<size_t>(m) * 4 + 2];
                    y_dst[3] = y_tile[static_cast<size_t>(m) * 4 + 3];
                }
            }
            for (; n < n_end; ++n) {
                const Q4Block* w0 = W_q4 + static_cast<size_t>(n) * nb;
                const __m256i ones = _mm256_set1_epi16(1);
                const __m256i mask0f = _mm256_set1_epi8(0x0F);
                for (int m = 0; m < M; ++m) {
                    const Q8Block* x0 = X_q8.data() + static_cast<size_t>(m) * nb;
                    const float* xb0 = X_bias.data() + static_cast<size_t>(m) * nb;
                    __m256 acc = _mm256_setzero_ps();
                    float bias_acc = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs));
                        __m256i uw = unpack_q4_u8x32(w0[b].qs, mask0f);
                        __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx), ones);
                        const float ws = w0[b].scale;
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(x0[b].scale * ws), acc);
                        bias_acc += xb0[b] * ws;
                    }
                    Y[static_cast<size_t>(m) * N + n] = hsum256_ps(acc) - bias_acc;
                }
            }
        }
    }
}

} // namespace northstar::kernels::v5
