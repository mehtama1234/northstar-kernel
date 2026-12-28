#pragma once
// v15_bitnet_ternary:
// BitNet b1.58 Ternary ({-1, 0, +1}) 2-Bit Packed AVX2+OpenMP Linear Kernel
//
// Format: TernaryBlock128 (4B float scale + 32B packed 2-bit codes = 36 bytes / 128 weights)
//   - 14.222x smaller than FP32 (512B -> 36B per 128 weights)
//   - 2.222x smaller than Q4_0 (80B -> 36B per 128 weights)
//
// Key micro-architectural optimizations for Intel Haswell/Xeon AVX2+FMA:
//   1) Zero-branch 8-instruction 2-bit unpack per 128 weights (0.0625 insns/weight):
//        u0 = p & 0x03, u1 = (p>>2) & 0x03, u2 = (p>>4) & 0x03, u3 = (p>>6) & 0x03
//      yielding unsigned codes u in {0, 1, 2} representing w = u - 1 in {-1, 0, +1}.
//   2) Exact algebraic offset identity:
//        sum_{k=0..127} (u_k - 1) * x_k = sum(u_k * x_k) - sum(x_k)
//      Eliminates ALL _mm256_abs_epi8 / _mm256_sign_epi8 instructions in the hot loop.
//   3) 4x int16 horizontal fusion before int32 conversion:
//      Since u in [0..2] and x in [-127..127], each maddubs_epi16 lane is in [-508, 508].
//      Summing all 4 sub-blocks (128 weights) in int16 stays within [-2032, 2032] << 32767
//      (zero overflow!), cutting vpmaddwd + vcvtdq2ps + vfmadd231ps overhead by 4x!
//   4) Decode (M == 1): 1x4 register-blocked micro-kernel with X hoisted in 4 YMM registers
//      and software prefetching of TernaryBlock128 rows.
//   5) Prefill (M > 1): L1d-tiled (BK=16 blocks = 8 KB unpacked weights) 2x4 register-blocked
//      micro-kernel (8 YMM accumulators, zero spills) with separated bias dot-product.

#include "../oracle/oracle_ternary.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v15 {

using northstar::oracle::TernaryBlock128;
using northstar::oracle::TERNARY_BLOCK_SIZE;

inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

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

// Quantize float X[M, K] into per-128-element int8 blocks (32B-aligned X_qs, plus X_scale and X_bias).
// X_bias[m * nb + b] = scale * sum(qs[0..127]) for exact algebraic offset correction.
inline void quantize_x_q8_128(
    int M, int K,
    const float* X,
    int8_t* X_qs,
    float* X_scale,
    float* X_bias
) {
    const int nb = K / TERNARY_BLOCK_SIZE;
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        int8_t* q_row = X_qs + static_cast<size_t>(m) * K;
        float* s_row = X_scale + static_cast<size_t>(m) * nb;
        float* b_row = X_bias + static_cast<size_t>(m) * nb;

        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256i ones8  = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);

        for (int b = 0; b < nb; ++b) {
            const float* xb = x_row + b * TERNARY_BLOCK_SIZE;
            int8_t* qb = q_row + b * TERNARY_BLOCK_SIZE;

            // Find absmax across 128 floats (16 x 8-wide AVX2 loads)
            __m256 m0 = _mm256_setzero_ps();
            __m256 m1 = _mm256_setzero_ps();
            __m256 m2 = _mm256_setzero_ps();
            __m256 m3 = _mm256_setzero_ps();
            for (int c = 0; c < 128; c += 32) {
                m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xb + c +  0), abs_mask));
                m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xb + c +  8), abs_mask));
                m2 = _mm256_max_ps(m2, _mm256_and_ps(_mm256_loadu_ps(xb + c + 16), abs_mask));
                m3 = _mm256_max_ps(m3, _mm256_and_ps(_mm256_loadu_ps(xb + c + 24), abs_mask));
            }
            __m256 mx = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float amax = _mm_cvtss_f32(m4);

            const float scale = amax / 127.0f;
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_row[b] = scale;

            const __m256 v_inv = _mm256_set1_ps(inv_scale);
            __m256i sum16 = _mm256_setzero_si256();

            for (int c = 0; c < 128; c += 32) {
                __m256i iv0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + c +  0), v_inv));
                __m256i iv1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + c +  8), v_inv));
                __m256i iv2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + c + 16), v_inv));
                __m256i iv3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + c + 24), v_inv));

                __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(iv0), _mm256_extracti128_si256(iv0, 1));
                __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(iv1), _mm256_extracti128_si256(iv1, 1));
                __m128i p16_2 = _mm_packs_epi32(_mm256_castsi256_si128(iv2), _mm256_extracti128_si256(iv2, 1));
                __m128i p16_3 = _mm_packs_epi32(_mm256_castsi256_si128(iv3), _mm256_extracti128_si256(iv3, 1));

                __m256i qv = _mm256_set_m128i(_mm_packs_epi16(p16_2, p16_3), _mm_packs_epi16(p16_0, p16_1));
                _mm256_store_si256(reinterpret_cast<__m256i*>(qb + c), qv);
                sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(ones8, qv));
            }

            __m256i s32 = _mm256_madd_epi16(sum16, ones16);
            __m128i sh = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
            sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(1, 0, 3, 2)));
            sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(2, 3, 0, 1)));
            b_row[b] = scale * static_cast<float>(_mm_cvtsi128_si32(sh));
        }
    }
}

// ============================================================================
// v15 BitNet b1.58 Ternary MatMul: Y[M, N] = X[M, K] @ dequant(W_t128[N, K])^T
// ============================================================================
inline void ternary_matmul_avx2_omp(
    int M, int N, int K,
    const float* X,
    const TernaryBlock128* W_t128,
    float* Y
) {
    const int nb = K / TERNARY_BLOCK_SIZE;

    // 32-byte aligned scratch buffers reused across calls (zero heap churn)
    struct alignas(32) Vec32i8 { int8_t data[32]; };
    static std::vector<Vec32i8> X_qs_vec;
    static std::vector<float> X_scale;
    static std::vector<float> X_bias;

    const size_t x_vecs_need = (static_cast<size_t>(M) * K) / 32;
    const size_t x_blk_need  = static_cast<size_t>(M) * nb;
    if (X_qs_vec.size() < x_vecs_need) X_qs_vec.resize(x_vecs_need);
    if (X_scale.size() < x_blk_need) {
        X_scale.resize(x_blk_need);
        X_bias.resize(x_blk_need);
    }

    int8_t* X_qs = reinterpret_cast<int8_t*>(X_qs_vec.data());
    quantize_x_q8_128(M, K, X, X_qs, X_scale.data(), X_bias.data());

    // ------------------------------------------------------------------------
    // Fast path: Decode (M == 1) — 1x4 micro-kernel with hoisted X[0..127]
    // ------------------------------------------------------------------------
    if (M == 1) {
        const int n_blocks = N / 4;
        const float* xsr = X_scale.data();
        const float* xbr = X_bias.data();

        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const TernaryBlock128* w0 = W_t128 + static_cast<size_t>(n + 0) * nb;
            const TernaryBlock128* w1 = W_t128 + static_cast<size_t>(n + 1) * nb;
            const TernaryBlock128* w2 = W_t128 + static_cast<size_t>(n + 2) * nb;
            const TernaryBlock128* w3 = W_t128 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            __m128 vbias = _mm_setzero_ps();

            const __m256i ones16 = _mm256_set1_epi16(1);
            const __m256i mask03 = _mm256_set1_epi8(0x03);

            for (int b = 0; b < nb; ++b) {
                if (b + 8 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 8]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 8]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 8]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 8]), _MM_HINT_T0);
                }

                const int8_t* xp = X_qs + static_cast<size_t>(b) * TERNARY_BLOCK_SIZE;
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp +  0));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
                const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64));
                const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96));
                const float xs = xsr[b];
                const float xb = xbr[b];

                auto acc_row = [&](const TernaryBlock128& wb, __m256& acc) {
                    __m256i p  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb.qs));
                    __m256i u0 = _mm256_and_si256(p, mask03);
                    __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(p, 2), mask03);
                    __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask03);
                    __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(p, 6), mask03);

                    __m256i s01 = _mm256_add_epi16(_mm256_maddubs_epi16(u0, x0),
                                                   _mm256_maddubs_epi16(u1, x1));
                    __m256i s23 = _mm256_add_epi16(_mm256_maddubs_epi16(u2, x2),
                                                   _mm256_maddubs_epi16(u3, x3));
                    __m256i d   = _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xs * wb.scale), acc);
                };

                acc_row(w0[b], acc0);
                acc_row(w1[b], acc1);
                acc_row(w2[b], acc2);
                acc_row(w3[b], acc3);

                __m128 vws = _mm_set_ps(w3[b].scale, w2[b].scale, w1[b].scale, w0[b].scale);
                vbias = _mm_fmadd_ps(_mm_set1_ps(xb), vws, vbias);
            }

            alignas(16) float bias_arr[4];
            _mm_store_ps(bias_arr, vbias);
            Y[n + 0] = hsum256_ps(acc0) - bias_arr[0];
            Y[n + 1] = hsum256_ps(acc1) - bias_arr[1];
            Y[n + 2] = hsum256_ps(acc2) - bias_arr[2];
            Y[n + 3] = hsum256_ps(acc3) - bias_arr[3];
        }

        // Tail columns (N % 4)
        for (int n = n_blocks * 4; n < N; ++n) {
            const TernaryBlock128* w0 = W_t128 + static_cast<size_t>(n) * nb;
            __m256 acc = _mm256_setzero_ps();
            float bias_acc = 0.0f;
            const __m256i ones16 = _mm256_set1_epi16(1);
            const __m256i mask03 = _mm256_set1_epi8(0x03);
            for (int b = 0; b < nb; ++b) {
                const int8_t* xp = X_qs + static_cast<size_t>(b) * TERNARY_BLOCK_SIZE;
                __m256i p  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[b].qs));
                __m256i u0 = _mm256_and_si256(p, mask03);
                __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(p, 2), mask03);
                __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask03);
                __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(p, 6), mask03);
                __m256i s01 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(u0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp +  0))),
                    _mm256_maddubs_epi16(u1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32))));
                __m256i s23 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(u2, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64))),
                    _mm256_maddubs_epi16(u3, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96))));
                __m256i d = _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xsr[b] * w0[b].scale), acc);
                bias_acc += xbr[b] * w0[b].scale;
            }
            Y[n] = hsum256_ps(acc) - bias_acc;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Prefill / GEMM (M > 1): L1d-tiled 2x4 register-blocked micro-kernel
    //   BK = 16 blocks (= 2048 weights) -> 4 x 16 x 128B = 8 KB L1d-resident!
    //   BN = 16 cols -> disjoint 64B cache lines in Y (zero false sharing).
    // ------------------------------------------------------------------------
    constexpr int BK = 16;
    constexpr int BN = 16;
    const int n_tiles = (N + BN - 1) / BN;

    #pragma omp parallel
    {
        std::vector<float> y_tile(static_cast<size_t>(M) * 4);
        alignas(32) float ws_buf[4][BK];
        alignas(32) uint8_t uw_buf[4][BK][128]; // 8 KB L1d-resident unpacked codes in {0, 1, 2}

        #pragma omp for schedule(dynamic, 2)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, N);

            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                const TernaryBlock128* w_ptrs[4] = {
                    W_t128 + static_cast<size_t>(n + 0) * nb,
                    W_t128 + static_cast<size_t>(n + 1) * nb,
                    W_t128 + static_cast<size_t>(n + 2) * nb,
                    W_t128 + static_cast<size_t>(n + 3) * nb
                };

                std::fill(y_tile.begin(), y_tile.end(), 0.0f);

                for (int kb = 0; kb < nb; kb += BK) {
                    const int k_end = std::min(kb + BK, nb);
                    const int len = k_end - kb;
                    const __m256i ones16 = _mm256_set1_epi16(1);
                    const __m256i mask03 = _mm256_set1_epi8(0x03);

                    // Unpack 4 x len TernaryBlock128 blocks ONCE into 8 KB L1d buffer
                    for (int j = 0; j < 4; ++j) {
                        for (int i = 0; i < len; ++i) {
                            const TernaryBlock128& wb = w_ptrs[j][kb + i];
                            ws_buf[j][i] = wb.scale;
                            __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb.qs));
                            uint8_t* dst = uw_buf[j][i];
                            _mm256_store_si256(reinterpret_cast<__m256i*>(dst +  0), _mm256_and_si256(p, mask03));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), _mm256_and_si256(_mm256_srli_epi16(p, 2), mask03));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 64), _mm256_and_si256(_mm256_srli_epi16(p, 4), mask03));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 96), _mm256_and_si256(_mm256_srli_epi16(p, 6), mask03));
                        }
                    }

                    // 2x4 register-blocked inner GEMM
                    int m = 0;
                    for (; m + 1 < M; m += 2) {
                        const int8_t* x0_base = X_qs + static_cast<size_t>(m + 0) * K + static_cast<size_t>(kb) * TERNARY_BLOCK_SIZE;
                        const int8_t* x1_base = X_qs + static_cast<size_t>(m + 1) * K + static_cast<size_t>(kb) * TERNARY_BLOCK_SIZE;
                        const float* xs0_ptr  = X_scale.data() + static_cast<size_t>(m + 0) * nb + kb;
                        const float* xs1_ptr  = X_scale.data() + static_cast<size_t>(m + 1) * nb + kb;

                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                        __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

                        for (int i = 0; i < len; ++i) {
                            const int8_t* x0p = x0_base + i * TERNARY_BLOCK_SIZE;
                            const int8_t* x1p = x1_base + i * TERNARY_BLOCK_SIZE;
                            const float xs0 = xs0_ptr[i];
                            const float xs1 = xs1_ptr[i];

                            auto acc_col = [&](const uint8_t* uwp, float ws, __m256& a0, __m256& a1) {
                                __m256i uw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(uwp +  0));
                                __m256i s0  = _mm256_maddubs_epi16(uw0, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p +  0)));
                                __m256i s1  = _mm256_maddubs_epi16(uw0, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1p +  0)));

                                __m256i uw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(uwp + 32));
                                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(uw1, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p + 32))));
                                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(uw1, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1p + 32))));

                                __m256i uw2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(uwp + 64));
                                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(uw2, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p + 64))));
                                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(uw2, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1p + 64))));

                                __m256i uw3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(uwp + 96));
                                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(uw3, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p + 96))));
                                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(uw3, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1p + 96))));

                                __m256i d0 = _mm256_madd_epi16(s0, ones16);
                                __m256i d1 = _mm256_madd_epi16(s1, ones16);
                                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(xs1 * ws), a1);
                            };

                            acc_col(uw_buf[0][i], ws_buf[0][i], c00, c10);
                            acc_col(uw_buf[1][i], ws_buf[1][i], c01, c11);
                            acc_col(uw_buf[2][i], ws_buf[2][i], c02, c12);
                            acc_col(uw_buf[3][i], ws_buf[3][i], c03, c13);
                        }

                        const float* xb0 = X_bias.data() + static_cast<size_t>(m + 0) * nb + kb;
                        const float* xb1 = X_bias.data() + static_cast<size_t>(m + 1) * nb + kb;
                        y_tile[static_cast<size_t>(m + 0) * 4 + 0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws_buf[0], len);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws_buf[1], len);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws_buf[2], len);
                        y_tile[static_cast<size_t>(m + 0) * 4 + 3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws_buf[3], len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 0] += hsum256_ps(c10) - dot_f32_avx2(xb1, ws_buf[0], len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 1] += hsum256_ps(c11) - dot_f32_avx2(xb1, ws_buf[1], len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 2] += hsum256_ps(c12) - dot_f32_avx2(xb1, ws_buf[2], len);
                        y_tile[static_cast<size_t>(m + 1) * 4 + 3] += hsum256_ps(c13) - dot_f32_avx2(xb1, ws_buf[3], len);
                    }

                    // Odd M tail
                    for (; m < M; ++m) {
                        const int8_t* x0_base = X_qs + static_cast<size_t>(m) * K + static_cast<size_t>(kb) * TERNARY_BLOCK_SIZE;
                        const float* xs0_ptr  = X_scale.data() + static_cast<size_t>(m) * nb + kb;
                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();

                        for (int i = 0; i < len; ++i) {
                            const int8_t* x0p = x0_base + i * TERNARY_BLOCK_SIZE;
                            const float xs0 = xs0_ptr[i];
                            const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p +  0));
                            const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p + 32));
                            const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p + 64));
                            const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0p + 96));

                            auto acc_1 = [&](const uint8_t* uwp, float ws, __m256& a0) {
                                __m256i s01 = _mm256_add_epi16(
                                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(uwp +  0)), x0),
                                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(uwp + 32)), x1));
                                __m256i s23 = _mm256_add_epi16(
                                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(uwp + 64)), x2),
                                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(uwp + 96)), x3));
                                __m256i d0 = _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16);
                                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                            };

                            acc_1(uw_buf[0][i], ws_buf[0][i], c00);
                            acc_1(uw_buf[1][i], ws_buf[1][i], c01);
                            acc_1(uw_buf[2][i], ws_buf[2][i], c02);
                            acc_1(uw_buf[3][i], ws_buf[3][i], c03);
                        }

                        const float* xb0 = X_bias.data() + static_cast<size_t>(m) * nb + kb;
                        y_tile[static_cast<size_t>(m) * 4 + 0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws_buf[0], len);
                        y_tile[static_cast<size_t>(m) * 4 + 1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws_buf[1], len);
                        y_tile[static_cast<size_t>(m) * 4 + 2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws_buf[2], len);
                        y_tile[static_cast<size_t>(m) * 4 + 3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws_buf[3], len);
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

            // Tail columns (N % 4)
            for (; n < n_end; ++n) {
                const TernaryBlock128* w0 = W_t128 + static_cast<size_t>(n) * nb;
                const __m256i ones16 = _mm256_set1_epi16(1);
                const __m256i mask03 = _mm256_set1_epi8(0x03);
                for (int m = 0; m < M; ++m) {
                    const int8_t* x_row = X_qs + static_cast<size_t>(m) * K;
                    const float* xs_row = X_scale.data() + static_cast<size_t>(m) * nb;
                    const float* xb_row = X_bias.data() + static_cast<size_t>(m) * nb;
                    __m256 acc = _mm256_setzero_ps();
                    float bias_acc = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const int8_t* xp = x_row + static_cast<size_t>(b) * TERNARY_BLOCK_SIZE;
                        __m256i p  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[b].qs));
                        __m256i u0 = _mm256_and_si256(p, mask03);
                        __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(p, 2), mask03);
                        __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask03);
                        __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(p, 6), mask03);
                        __m256i s01 = _mm256_add_epi16(
                            _mm256_maddubs_epi16(u0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp +  0))),
                            _mm256_maddubs_epi16(u1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32))));
                        __m256i s23 = _mm256_add_epi16(
                            _mm256_maddubs_epi16(u2, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64))),
                            _mm256_maddubs_epi16(u3, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96))));
                        __m256i d = _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xs_row[b] * w0[b].scale), acc);
                        bias_acc += xb_row[b] * w0[b].scale;
                    }
                    Y[static_cast<size_t>(m) * N + n] = hsum256_ps(acc) - bias_acc;
                }
            }
        }
    }
}

} // namespace northstar::kernels::v15
