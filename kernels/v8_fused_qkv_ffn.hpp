#pragma once
// v8_fused_qkv_ffn:
// Fused Transformer Layer kernels for Llama-3-3B on x86_64 AVX2 + FMA + OpenMP.
//
// Eliminates redundant activation quantization passes, OpenMP barriers, and
// intermediate FP32 DRAM writes/reads compared to unfused v5+v6:
//   1) fused_rmsnorm_quant_x_q8:
//      Computes RMSNorm(X, W) and quantizes directly into Q8Block (X_q8 + optional X_bias)
//      in registers/L1d without writing FP32 h_norm to DRAM.
//   2) fused_qkv_q8_dp / fused_qkv_q4_dp:
//      Consumes pre-quantized X_q8 ONCE and computes Q [M, N_q], K [M, N_k], V [M, N_v]
//      inside a SINGLE OpenMP parallel region (1 barrier instead of 3, zero redundant X quant).
//   3) fused_gate_up_swiglu_q8_dp / fused_gate_up_swiglu_q4_dp:
//      Consumes pre-quantized X_q8 ONCE, computes matching 8-col L1d tiles of Gate [M, FFN]
//      and Up [M, FFN] inside ONE OpenMP parallel region, and applies AVX2 SiLU(Gate) * Up
//      directly before storing ffn_act [M, FFN] — eliminating two [M, FFN] FP32 buffers.
//   4) Spill-free Q4_0 decode (M == 1) micro-kernel (packs 4 bias accumulators into one XMM)
//      and fused residual-add matmul helpers for Wo and Wd projections.

#include "../oracle/oracle_q4.hpp"
#include "v5_avx2_l2_dp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v8 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::oracle::Q4Block;
using northstar::oracle::Q4_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;
using northstar::kernels::v1::avx2_exp_ps;
using northstar::kernels::v5::unpack_q4_u8x32;
using northstar::kernels::v5::dot_f32_avx2;

// ============================================================================
// 1. Fused RMSNorm(X, W) + Q8_0 Activation Quantization (zero FP32 h_norm DRAM write)
// ============================================================================
template <bool NeedQ4Bias = false>
inline void fused_rmsnorm_quant_x_q8(
    int M, int D,
    const float* X,
    const float* W,
    Q8Block* X_q8,
    float* x_bias = nullptr,
    float eps = 1e-5f
) {
    const int nb = D / Q8_BLOCK_SIZE;
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * D;
        Q8Block* dst_row = X_q8 + static_cast<size_t>(m) * nb;
        float* bias_row = NeedQ4Bias ? (x_bias + static_cast<size_t>(m) * nb) : nullptr;

        // Pass 1: 4-way unrolled sum of squares (row stays hot in L1d)
        __m256 ss0 = _mm256_setzero_ps();
        __m256 ss1 = _mm256_setzero_ps();
        __m256 ss2 = _mm256_setzero_ps();
        __m256 ss3 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 32 <= D; d += 32) {
            __m256 v0 = _mm256_loadu_ps(x_row + d + 0);
            __m256 v1 = _mm256_loadu_ps(x_row + d + 8);
            __m256 v2 = _mm256_loadu_ps(x_row + d + 16);
            __m256 v3 = _mm256_loadu_ps(x_row + d + 24);
            ss0 = _mm256_fmadd_ps(v0, v0, ss0);
            ss1 = _mm256_fmadd_ps(v1, v1, ss1);
            ss2 = _mm256_fmadd_ps(v2, v2, ss2);
            ss3 = _mm256_fmadd_ps(v3, v3, ss3);
        }
        __m256 ss = _mm256_add_ps(_mm256_add_ps(ss0, ss1), _mm256_add_ps(ss2, ss3));
        float s = hsum256_ps(ss);
        for (; d < D; ++d) s += x_row[d] * x_row[d];

        const float inv = 1.0f / std::sqrt(s / static_cast<float>(D) + eps);
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i ones8  = _mm256_set1_epi8(1);

        // Pass 2: Fused norm * W -> Q8Block (+ optional Q4 bias) directly in registers
        for (int b = 0; b < nb; ++b) {
            const float* xb = x_row + b * Q8_BLOCK_SIZE;
            const float* wb = W + b * Q8_BLOCK_SIZE;

            __m256 y0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vinv), _mm256_loadu_ps(wb + 0));
            __m256 y1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vinv), _mm256_loadu_ps(wb + 8));
            __m256 y2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), vinv), _mm256_loadu_ps(wb + 16));
            __m256 y3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), vinv), _mm256_loadu_ps(wb + 24));

            __m256 m0 = _mm256_and_ps(y0, abs_mask);
            __m256 m1 = _mm256_and_ps(y1, abs_mask);
            __m256 m2 = _mm256_and_ps(y2, abs_mask);
            __m256 m3 = _mm256_and_ps(y3, abs_mask);
            __m256 mx = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            __m128 hi = _mm256_extractf128_ps(mx, 1);
            __m128 lo = _mm256_castps256_ps128(mx);
            __m128 m4 = _mm_max_ps(lo, hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float amax = _mm_cvtss_f32(m4);

            const float scale = amax / 127.0f;
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dst_row[b].scale = scale;

            const __m256 v_inv_q = _mm256_set1_ps(inv_scale);
            __m256i iv0 = _mm256_cvtps_epi32(_mm256_mul_ps(y0, v_inv_q));
            __m256i iv1 = _mm256_cvtps_epi32(_mm256_mul_ps(y1, v_inv_q));
            __m256i iv2 = _mm256_cvtps_epi32(_mm256_mul_ps(y2, v_inv_q));
            __m256i iv3 = _mm256_cvtps_epi32(_mm256_mul_ps(y3, v_inv_q));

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
                const int sum_q = _mm_cvtsi128_si32(sh);
                bias_row[b] = 8.0f * scale * static_cast<float>(sum_q);
            }
        }
    }
}

namespace detail {

// ============================================================================
// Reusable 1x4 Decode (M == 1) Micro-Kernels
// ============================================================================
inline void q8_decode_1x4(
    int nb,
    const Q8Block* xr,
    const Q8Block* W_q8,
    int n,
    float out[4]
) {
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
    out[0] = hsum256_ps(acc0);
    out[1] = hsum256_ps(acc1);
    out[2] = hsum256_ps(acc2);
    out[3] = hsum256_ps(acc3);
}

inline float q8_decode_1x1(int nb, const Q8Block* xr, const Q8Block* w0) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr[b].qs));
        __m256i ax = _mm256_abs_epi8(vx);
        __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[b].qs));
        __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)), ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xr[b].scale * w0[b].scale), acc);
    }
    return hsum256_ps(acc);
}

// Spill-free Q4_0 1x4 decode: packs all 4 bias accumulators into one XMM register
// so acc0..acc3, bias4, ones, mask0f, vx stay 100% in registers (zero spills).
inline void q4_decode_1x4(
    int nb,
    const Q8Block* xr,
    const float* xbr,
    const Q4Block* W_q4,
    int n,
    float out[4]
) {
    const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
    const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
    const Q4Block* w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
    const Q4Block* w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m128 bias4 = _mm_setzero_ps();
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
        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr[b].qs));

        const float ws0 = w0[b].scale;
        const float ws1 = w1[b].scale;
        const float ws2 = w2[b].scale;
        const float ws3 = w3[b].scale;

        auto acc_row = [&](const uint8_t* qs, float ws, __m256& acc) {
            __m256i uw = unpack_q4_u8x32(qs, mask0f);
            __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xs * ws), acc);
        };
        acc_row(w0[b].qs, ws0, acc0);
        acc_row(w1[b].qs, ws1, acc1);
        acc_row(w2[b].qs, ws2, acc2);
        acc_row(w3[b].qs, ws3, acc3);

        __m128 ws4 = _mm_set_ps(ws3, ws2, ws1, ws0);
        bias4 = _mm_fmadd_ps(_mm_set1_ps(xbr[b]), ws4, bias4);
    }
    alignas(16) float b_arr[4];
    _mm_store_ps(b_arr, bias4);
    out[0] = hsum256_ps(acc0) - b_arr[0];
    out[1] = hsum256_ps(acc1) - b_arr[1];
    out[2] = hsum256_ps(acc2) - b_arr[2];
    out[3] = hsum256_ps(acc3) - b_arr[3];
}

inline float q4_decode_1x1(int nb, const Q8Block* xr, const float* xbr, const Q4Block* w0) {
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
    return hsum256_ps(acc) - bias_acc;
}

// ============================================================================
// Reusable Prefill (M > 1) L1/L2 K-Tiled 2x4 Micro-Kernels
// ============================================================================
constexpr int Q8_BK = 32;
constexpr int Q4_BK = 64;
constexpr int TILE_BN = 16;

template <int YStride>
inline __attribute__((always_inline)) void q8_gemm_4cols_tile(
    int M, int nb,
    const Q8Block* __restrict__ X_q8,
    const Q8Block* __restrict__ W_q8,
    int n,
    float* __restrict__ y_tile, int y_off,
    float (* __restrict__ ws_buf)[Q8_BK],
    int8_t (* __restrict__ w_buf)[Q8_BK][32],
    int8_t (* __restrict__ aw_buf)[Q8_BK][32]
) {
    const Q8Block* __restrict__ w0 = W_q8 + static_cast<size_t>(n + 0) * nb;
    const Q8Block* __restrict__ w1 = W_q8 + static_cast<size_t>(n + 1) * nb;
    const Q8Block* __restrict__ w2 = W_q8 + static_cast<size_t>(n + 2) * nb;
    const Q8Block* __restrict__ w3 = W_q8 + static_cast<size_t>(n + 3) * nb;

    for (int m = 0; m < M; ++m) {
        float* yp = y_tile + static_cast<size_t>(m) * YStride + y_off;
        yp[0] = 0.0f; yp[1] = 0.0f; yp[2] = 0.0f; yp[3] = 0.0f;
    }

    const __m256i ones = _mm256_set1_epi16(1);

    for (int kb = 0; kb < nb; kb += Q8_BK) {
        const int k_end = std::min(kb + Q8_BK, nb);
        const int len = k_end - kb;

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
            const Q8Block* __restrict__ x0 = X_q8 + static_cast<size_t>(m + 0) * nb + kb;
            const Q8Block* __restrict__ x1 = X_q8 + static_cast<size_t>(m + 1) * nb + kb;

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
            float* yp0 = y_tile + static_cast<size_t>(m + 0) * YStride + y_off;
            float* yp1 = y_tile + static_cast<size_t>(m + 1) * YStride + y_off;
            yp0[0] += hsum256_ps(c00); yp0[1] += hsum256_ps(c01);
            yp0[2] += hsum256_ps(c02); yp0[3] += hsum256_ps(c03);
            yp1[0] += hsum256_ps(c10); yp1[1] += hsum256_ps(c11);
            yp1[2] += hsum256_ps(c12); yp1[3] += hsum256_ps(c13);
        }
        for (; m < M; ++m) {
            const Q8Block* __restrict__ x0 = X_q8 + static_cast<size_t>(m) * nb + kb;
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
                acc_1(0, c00); acc_1(1, c01); acc_1(2, c02); acc_1(3, c03);
            }
            float* yp0 = y_tile + static_cast<size_t>(m) * YStride + y_off;
            yp0[0] += hsum256_ps(c00); yp0[1] += hsum256_ps(c01);
            yp0[2] += hsum256_ps(c02); yp0[3] += hsum256_ps(c03);
        }
    }
}

template <int YStride>
inline __attribute__((always_inline)) void q4_gemm_4cols_tile(
    int M, int nb,
    const Q8Block* __restrict__ X_q8,
    const float* __restrict__ X_bias,
    const Q4Block* __restrict__ W_q4,
    int n,
    float* __restrict__ y_tile, int y_off,
    float* __restrict__ ws0_buf, float* __restrict__ ws1_buf,
    float* __restrict__ ws2_buf, float* __restrict__ ws3_buf,
    uint8_t (* __restrict__ uw_buf)[Q4_BK][32]
) {
    const Q4Block* __restrict__ w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
    const Q4Block* __restrict__ w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
    const Q4Block* __restrict__ w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
    const Q4Block* __restrict__ w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

    for (int m = 0; m < M; ++m) {
        float* yp = y_tile + static_cast<size_t>(m) * YStride + y_off;
        yp[0] = 0.0f; yp[1] = 0.0f; yp[2] = 0.0f; yp[3] = 0.0f;
    }

    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    for (int kb = 0; kb < nb; kb += Q4_BK) {
        const int k_end = std::min(kb + Q4_BK, nb);
        const int len = k_end - kb;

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
            const Q8Block* __restrict__ x0 = X_q8 + static_cast<size_t>(m + 0) * nb + kb;
            const Q8Block* __restrict__ x1 = X_q8 + static_cast<size_t>(m + 1) * nb + kb;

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

            const float* xb0 = X_bias + static_cast<size_t>(m + 0) * nb + kb;
            const float* xb1 = X_bias + static_cast<size_t>(m + 1) * nb + kb;
            float* yp0 = y_tile + static_cast<size_t>(m + 0) * YStride + y_off;
            float* yp1 = y_tile + static_cast<size_t>(m + 1) * YStride + y_off;
            yp0[0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws0_buf, len);
            yp0[1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws1_buf, len);
            yp0[2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws2_buf, len);
            yp0[3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws3_buf, len);
            yp1[0] += hsum256_ps(c10) - dot_f32_avx2(xb1, ws0_buf, len);
            yp1[1] += hsum256_ps(c11) - dot_f32_avx2(xb1, ws1_buf, len);
            yp1[2] += hsum256_ps(c12) - dot_f32_avx2(xb1, ws2_buf, len);
            yp1[3] += hsum256_ps(c13) - dot_f32_avx2(xb1, ws3_buf, len);
        }
        for (; m < M; ++m) {
            const Q8Block* __restrict__ x0 = X_q8 + static_cast<size_t>(m) * nb + kb;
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
            const float* xb0 = X_bias + static_cast<size_t>(m) * nb + kb;
            float* yp0 = y_tile + static_cast<size_t>(m) * YStride + y_off;
            yp0[0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws0_buf, len);
            yp0[1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws1_buf, len);
            yp0[2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws2_buf, len);
            yp0[3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws3_buf, len);
        }
    }
}

} // namespace detail

// ============================================================================
// 2. Fused QKV Projection (Q8_0 & Q4_0): 1 OpenMP region, 0 redundant X quant
// ============================================================================
inline void fused_qkv_q8_dp(
    int M, int K,
    int N_q, int N_k, int N_v,
    const Q8Block* X_q8,
    const Q8Block* Wq_q8,
    const Q8Block* Wk_q8,
    const Q8Block* Wv_q8,
    float* Q,
    float* K_out,
    float* V_out
) {
    const int nb = K / Q8_BLOCK_SIZE;

    if (M == 1) {
        const int bq = N_q / 4;
        const int bk = N_k / 4;
        const int bv = N_v / 4;
        const int total_b = bq + bk + bv;

        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < total_b; ++bi) {
            if (bi < bq) {
                const int n = bi * 4;
                detail::q8_decode_1x4(nb, X_q8, Wq_q8, n, Q + n);
            } else if (bi < bq + bk) {
                const int n = (bi - bq) * 4;
                detail::q8_decode_1x4(nb, X_q8, Wk_q8, n, K_out + n);
            } else {
                const int n = (bi - bq - bk) * 4;
                detail::q8_decode_1x4(nb, X_q8, Wv_q8, n, V_out + n);
            }
        }
        for (int n = bq * 4; n < N_q; ++n) Q[n]     = detail::q8_decode_1x1(nb, X_q8, Wq_q8 + static_cast<size_t>(n) * nb);
        for (int n = bk * 4; n < N_k; ++n) K_out[n] = detail::q8_decode_1x1(nb, X_q8, Wk_q8 + static_cast<size_t>(n) * nb);
        for (int n = bv * 4; n < N_v; ++n) V_out[n] = detail::q8_decode_1x1(nb, X_q8, Wv_q8 + static_cast<size_t>(n) * nb);
        return;
    }

    constexpr int BN = detail::TILE_BN;
    const int nt_q = (N_q + BN - 1) / BN;
    const int nt_k = (N_k + BN - 1) / BN;
    const int nt_v = (N_v + BN - 1) / BN;
    const int total_nt = nt_q + nt_k + nt_v;

    #pragma omp parallel
    {
        alignas(32) float y_stack[64 * 4];
        std::vector<float> y_heap;
        float* y_tile = y_stack;
        if (M > 64) {
            y_heap.resize(static_cast<size_t>(M) * 4);
            y_tile = y_heap.data();
        }
        alignas(32) float ws_buf[4][detail::Q8_BK];
        alignas(32) int8_t w_buf[4][detail::Q8_BK][32];
        alignas(32) int8_t aw_buf[4][detail::Q8_BK][32];

        #pragma omp for schedule(dynamic, 2)
        for (int t = 0; t < total_nt; ++t) {
            const Q8Block* W_cur;
            float* Y_cur;
            int N_cur, nt_local;
            if (t < nt_q) {
                W_cur = Wq_q8; Y_cur = Q; N_cur = N_q; nt_local = t;
            } else if (t < nt_q + nt_k) {
                W_cur = Wk_q8; Y_cur = K_out; N_cur = N_k; nt_local = t - nt_q;
            } else {
                W_cur = Wv_q8; Y_cur = V_out; N_cur = N_v; nt_local = t - nt_q - nt_k;
            }

            const int n_start = nt_local * BN;
            const int n_end   = std::min(n_start + BN, N_cur);
            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                detail::q8_gemm_4cols_tile<4>(M, nb, X_q8, W_cur, n, y_tile, 0, ws_buf, w_buf, aw_buf);
                for (int m = 0; m < M; ++m) {
                    float* y_dst = Y_cur + static_cast<size_t>(m) * N_cur + n;
                    const float* y_src = y_tile + static_cast<size_t>(m) * 4;
                    y_dst[0] = y_src[0]; y_dst[1] = y_src[1]; y_dst[2] = y_src[2]; y_dst[3] = y_src[3];
                }
            }
            for (; n < n_end; ++n) {
                const Q8Block* w0 = W_cur + static_cast<size_t>(n) * nb;
                for (int m = 0; m < M; ++m) {
                    Y_cur[static_cast<size_t>(m) * N_cur + n] =
                        detail::q8_decode_1x1(nb, X_q8 + static_cast<size_t>(m) * nb, w0);
                }
            }
        }
    }
}

inline void fused_qkv_q4_dp(
    int M, int K,
    int N_q, int N_k, int N_v,
    const Q8Block* X_q8,
    const float* X_bias,
    const Q4Block* Wq_q4,
    const Q4Block* Wk_q4,
    const Q4Block* Wv_q4,
    float* Q,
    float* K_out,
    float* V_out
) {
    const int nb = K / Q4_BLOCK_SIZE;

    if (M == 1) {
        const int bq = N_q / 4;
        const int bk = N_k / 4;
        const int bv = N_v / 4;
        const int total_b = bq + bk + bv;

        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < total_b; ++bi) {
            if (bi < bq) {
                const int n = bi * 4;
                detail::q4_decode_1x4(nb, X_q8, X_bias, Wq_q4, n, Q + n);
            } else if (bi < bq + bk) {
                const int n = (bi - bq) * 4;
                detail::q4_decode_1x4(nb, X_q8, X_bias, Wk_q4, n, K_out + n);
            } else {
                const int n = (bi - bq - bk) * 4;
                detail::q4_decode_1x4(nb, X_q8, X_bias, Wv_q4, n, V_out + n);
            }
        }
        for (int n = bq * 4; n < N_q; ++n) Q[n]     = detail::q4_decode_1x1(nb, X_q8, X_bias, Wq_q4 + static_cast<size_t>(n) * nb);
        for (int n = bk * 4; n < N_k; ++n) K_out[n] = detail::q4_decode_1x1(nb, X_q8, X_bias, Wk_q4 + static_cast<size_t>(n) * nb);
        for (int n = bv * 4; n < N_v; ++n) V_out[n] = detail::q4_decode_1x1(nb, X_q8, X_bias, Wv_q4 + static_cast<size_t>(n) * nb);
        return;
    }

    constexpr int BN = detail::TILE_BN;
    const int nt_q = (N_q + BN - 1) / BN;
    const int nt_k = (N_k + BN - 1) / BN;
    const int nt_v = (N_v + BN - 1) / BN;
    const int total_nt = nt_q + nt_k + nt_v;

    #pragma omp parallel
    {
        alignas(32) float y_stack[64 * 4];
        std::vector<float> y_heap;
        float* y_tile = y_stack;
        if (M > 64) {
            y_heap.resize(static_cast<size_t>(M) * 4);
            y_tile = y_heap.data();
        }
        alignas(32) float ws0_buf[detail::Q4_BK], ws1_buf[detail::Q4_BK];
        alignas(32) float ws2_buf[detail::Q4_BK], ws3_buf[detail::Q4_BK];
        alignas(32) uint8_t uw_buf[4][detail::Q4_BK][32];

        #pragma omp for schedule(dynamic, 2)
        for (int t = 0; t < total_nt; ++t) {
            const Q4Block* W_cur;
            float* Y_cur;
            int N_cur, nt_local;
            if (t < nt_q) {
                W_cur = Wq_q4; Y_cur = Q; N_cur = N_q; nt_local = t;
            } else if (t < nt_q + nt_k) {
                W_cur = Wk_q4; Y_cur = K_out; N_cur = N_k; nt_local = t - nt_q;
            } else {
                W_cur = Wv_q4; Y_cur = V_out; N_cur = N_v; nt_local = t - nt_q - nt_k;
            }

            const int n_start = nt_local * BN;
            const int n_end   = std::min(n_start + BN, N_cur);
            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                detail::q4_gemm_4cols_tile<4>(M, nb, X_q8, X_bias, W_cur, n, y_tile, 0,
                                              ws0_buf, ws1_buf, ws2_buf, ws3_buf, uw_buf);
                for (int m = 0; m < M; ++m) {
                    float* y_dst = Y_cur + static_cast<size_t>(m) * N_cur + n;
                    const float* y_src = y_tile + static_cast<size_t>(m) * 4;
                    y_dst[0] = y_src[0]; y_dst[1] = y_src[1]; y_dst[2] = y_src[2]; y_dst[3] = y_src[3];
                }
            }
            for (; n < n_end; ++n) {
                const Q4Block* w0 = W_cur + static_cast<size_t>(n) * nb;
                for (int m = 0; m < M; ++m) {
                    Y_cur[static_cast<size_t>(m) * N_cur + n] =
                        detail::q4_decode_1x1(nb, X_q8 + static_cast<size_t>(m) * nb,
                                              X_bias + static_cast<size_t>(m) * nb, w0);
                }
            }
        }
    }
}

// ============================================================================
// 3. Fused Gate + Up + SwiGLU (Q8_0 & Q4_0):
//    1 OpenMP region, 0 redundant X quant, eliminates [M, FFN] gate & up buffers!
// ============================================================================
inline void fused_gate_up_swiglu_q8_dp(
    int M, int FFN, int K,
    const Q8Block* X_q8,
    const Q8Block* Wg_q8,
    const Q8Block* Wu_q8,
    float* Y_ffn
) {
    const int nb = K / Q8_BLOCK_SIZE;

    if (M == 1) {
        const int n_groups = FFN / 8;
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 neg_zero = _mm256_set1_ps(-0.0f);

        #pragma omp parallel for schedule(static)
        for (int gi = 0; gi < n_groups; ++gi) {
            const int n = gi * 8;
            alignas(32) float g[8], u[8];
            detail::q8_decode_1x4(nb, X_q8, Wg_q8, n + 0, g + 0);
            detail::q8_decode_1x4(nb, X_q8, Wg_q8, n + 4, g + 4);
            detail::q8_decode_1x4(nb, X_q8, Wu_q8, n + 0, u + 0);
            detail::q8_decode_1x4(nb, X_q8, Wu_q8, n + 4, u + 4);

            __m256 vg = _mm256_load_ps(g);
            __m256 vu = _mm256_load_ps(u);
            __m256 denom = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(vg, neg_zero)));
            _mm256_storeu_ps(Y_ffn + n, _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
        }
        for (int n = n_groups * 8; n < FFN; ++n) {
            float gv = detail::q8_decode_1x1(nb, X_q8, Wg_q8 + static_cast<size_t>(n) * nb);
            float uv = detail::q8_decode_1x1(nb, X_q8, Wu_q8 + static_cast<size_t>(n) * nb);
            Y_ffn[n] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        return;
    }

    constexpr int BN = detail::TILE_BN;
    const int n_tiles = (FFN + BN - 1) / BN;

    #pragma omp parallel
    {
        alignas(32) float gate_stack[64 * 8];
        alignas(32) float up_stack[64 * 8];
        std::vector<float> gate_heap, up_heap;
        float* gate_tile = gate_stack;
        float* up_tile   = up_stack;
        if (M > 64) {
            gate_heap.resize(static_cast<size_t>(M) * 8);
            up_heap.resize(static_cast<size_t>(M) * 8);
            gate_tile = gate_heap.data();
            up_tile   = up_heap.data();
        }
        alignas(32) float ws_buf[4][detail::Q8_BK];
        alignas(32) int8_t w_buf[4][detail::Q8_BK][32];
        alignas(32) int8_t aw_buf[4][detail::Q8_BK][32];

        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 neg_zero = _mm256_set1_ps(-0.0f);

        #pragma omp for schedule(dynamic, 2)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, FFN);

            int n = n_start;
            for (; n + 7 < n_end; n += 8) {
                for (int pass = 0; pass < 4; ++pass) {
                    const Q8Block* W_sel = (pass < 2) ? Wg_q8 : Wu_q8;
                    float* dst_tile      = (pass < 2) ? gate_tile : up_tile;
                    const int col_off    = (pass & 1) * 4;
                    detail::q8_gemm_4cols_tile<8>(M, nb, X_q8, W_sel, n + col_off, dst_tile, col_off,
                                                  ws_buf, w_buf, aw_buf);
                }

                for (int m = 0; m < M; ++m) {
                    __m256 vg = _mm256_loadu_ps(gate_tile + static_cast<size_t>(m) * 8);
                    __m256 vu = _mm256_loadu_ps(up_tile   + static_cast<size_t>(m) * 8);
                    __m256 denom = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(vg, neg_zero)));
                    _mm256_storeu_ps(Y_ffn + static_cast<size_t>(m) * FFN + n,
                                     _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
                }
            }
            for (; n < n_end; ++n) {
                const Q8Block* wg0 = Wg_q8 + static_cast<size_t>(n) * nb;
                const Q8Block* wu0 = Wu_q8 + static_cast<size_t>(n) * nb;
                for (int m = 0; m < M; ++m) {
                    const Q8Block* x0 = X_q8 + static_cast<size_t>(m) * nb;
                    float gv = detail::q8_decode_1x1(nb, x0, wg0);
                    float uv = detail::q8_decode_1x1(nb, x0, wu0);
                    Y_ffn[static_cast<size_t>(m) * FFN + n] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
            }
        }
    }
}

inline void fused_gate_up_swiglu_q4_dp(
    int M, int FFN, int K,
    const Q8Block* X_q8,
    const float* X_bias,
    const Q4Block* Wg_q4,
    const Q4Block* Wu_q4,
    float* Y_ffn
) {
    const int nb = K / Q4_BLOCK_SIZE;

    if (M == 1) {
        const int n_groups = FFN / 8;
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 neg_zero = _mm256_set1_ps(-0.0f);

        #pragma omp parallel for schedule(static)
        for (int gi = 0; gi < n_groups; ++gi) {
            const int n = gi * 8;
            alignas(32) float g[8], u[8];
            detail::q4_decode_1x4(nb, X_q8, X_bias, Wg_q4, n + 0, g + 0);
            detail::q4_decode_1x4(nb, X_q8, X_bias, Wg_q4, n + 4, g + 4);
            detail::q4_decode_1x4(nb, X_q8, X_bias, Wu_q4, n + 0, u + 0);
            detail::q4_decode_1x4(nb, X_q8, X_bias, Wu_q4, n + 4, u + 4);

            __m256 vg = _mm256_load_ps(g);
            __m256 vu = _mm256_load_ps(u);
            __m256 denom = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(vg, neg_zero)));
            _mm256_storeu_ps(Y_ffn + n, _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
        }
        for (int n = n_groups * 8; n < FFN; ++n) {
            float gv = detail::q4_decode_1x1(nb, X_q8, X_bias, Wg_q4 + static_cast<size_t>(n) * nb);
            float uv = detail::q4_decode_1x1(nb, X_q8, X_bias, Wu_q4 + static_cast<size_t>(n) * nb);
            Y_ffn[n] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        return;
    }

    constexpr int BN = detail::TILE_BN;
    const int n_tiles = (FFN + BN - 1) / BN;

    #pragma omp parallel
    {
        alignas(32) float gate_stack[64 * 8];
        alignas(32) float up_stack[64 * 8];
        std::vector<float> gate_heap, up_heap;
        float* gate_tile = gate_stack;
        float* up_tile   = up_stack;
        if (M > 64) {
            gate_heap.resize(static_cast<size_t>(M) * 8);
            up_heap.resize(static_cast<size_t>(M) * 8);
            gate_tile = gate_heap.data();
            up_tile   = up_heap.data();
        }
        alignas(32) float ws0_buf[detail::Q4_BK], ws1_buf[detail::Q4_BK];
        alignas(32) float ws2_buf[detail::Q4_BK], ws3_buf[detail::Q4_BK];
        alignas(32) uint8_t uw_buf[4][detail::Q4_BK][32];

        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 neg_zero = _mm256_set1_ps(-0.0f);

        #pragma omp for schedule(dynamic, 2)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, FFN);

            int n = n_start;
            for (; n + 7 < n_end; n += 8) {
                for (int pass = 0; pass < 4; ++pass) {
                    const Q4Block* W_sel = (pass < 2) ? Wg_q4 : Wu_q4;
                    float* dst_tile      = (pass < 2) ? gate_tile : up_tile;
                    const int col_off    = (pass & 1) * 4;
                    detail::q4_gemm_4cols_tile<8>(M, nb, X_q8, X_bias, W_sel, n + col_off, dst_tile, col_off,
                                                  ws0_buf, ws1_buf, ws2_buf, ws3_buf, uw_buf);
                }

                for (int m = 0; m < M; ++m) {
                    __m256 vg = _mm256_loadu_ps(gate_tile + static_cast<size_t>(m) * 8);
                    __m256 vu = _mm256_loadu_ps(up_tile   + static_cast<size_t>(m) * 8);
                    __m256 denom = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(vg, neg_zero)));
                    _mm256_storeu_ps(Y_ffn + static_cast<size_t>(m) * FFN + n,
                                     _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
                }
            }
            for (; n < n_end; ++n) {
                const Q4Block* wg0 = Wg_q4 + static_cast<size_t>(n) * nb;
                const Q4Block* wu0 = Wu_q4 + static_cast<size_t>(n) * nb;
                for (int m = 0; m < M; ++m) {
                    const Q8Block* x0 = X_q8 + static_cast<size_t>(m) * nb;
                    const float* xb0  = X_bias + static_cast<size_t>(m) * nb;
                    float gv = detail::q4_decode_1x1(nb, x0, xb0, wg0);
                    float uv = detail::q4_decode_1x1(nb, x0, xb0, wu0);
                    Y_ffn[static_cast<size_t>(m) * FFN + n] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
            }
        }
    }
}

// ============================================================================
// 4. Fused MatMul + Residual Add (Y += X @ W^T) for Wo and Wd projections
//    Eliminates intermediate o_proj / down buffers + 2 residual-add passes!
// ============================================================================
inline void q8_matmul_residual_add_dp(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* Y_inout,
    Q8Block* X_q8_buf
) {
    const int nb = K / Q8_BLOCK_SIZE;
    v5::quantize_x_q8_v5<false>(M, K, X, X_q8_buf);

    if (M == 1) {
        const int n_blocks = N / 4;
        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            float tmp[4];
            detail::q8_decode_1x4(nb, X_q8_buf, W_q8, n, tmp);
            Y_inout[n + 0] += tmp[0];
            Y_inout[n + 1] += tmp[1];
            Y_inout[n + 2] += tmp[2];
            Y_inout[n + 3] += tmp[3];
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            Y_inout[n] += detail::q8_decode_1x1(nb, X_q8_buf, W_q8 + static_cast<size_t>(n) * nb);
        }
        return;
    }

    constexpr int BN = detail::TILE_BN;
    const int n_tiles = (N + BN - 1) / BN;

    #pragma omp parallel
    {
        alignas(32) float y_stack[64 * 4];
        std::vector<float> y_heap;
        float* y_tile = y_stack;
        if (M > 64) {
            y_heap.resize(static_cast<size_t>(M) * 4);
            y_tile = y_heap.data();
        }
        alignas(32) float ws_buf[4][detail::Q8_BK];
        alignas(32) int8_t w_buf[4][detail::Q8_BK][32];
        alignas(32) int8_t aw_buf[4][detail::Q8_BK][32];

        #pragma omp for schedule(dynamic, 2)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, N);
            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                detail::q8_gemm_4cols_tile<4>(M, nb, X_q8_buf, W_q8, n, y_tile, 0, ws_buf, w_buf, aw_buf);
                for (int m = 0; m < M; ++m) {
                    float* y_dst = Y_inout + static_cast<size_t>(m) * N + n;
                    const float* y_src = y_tile + static_cast<size_t>(m) * 4;
                    y_dst[0] += y_src[0]; y_dst[1] += y_src[1]; y_dst[2] += y_src[2]; y_dst[3] += y_src[3];
                }
            }
            for (; n < n_end; ++n) {
                const Q8Block* w0 = W_q8 + static_cast<size_t>(n) * nb;
                for (int m = 0; m < M; ++m) {
                    Y_inout[static_cast<size_t>(m) * N + n] +=
                        detail::q8_decode_1x1(nb, X_q8_buf + static_cast<size_t>(m) * nb, w0);
                }
            }
        }
    }
}

inline void q4_matmul_residual_add_dp(
    int M, int N, int K,
    const float* X,
    const Q4Block* W_q4,
    float* Y_inout,
    Q8Block* X_q8_buf,
    float* X_bias_buf
) {
    const int nb = K / Q4_BLOCK_SIZE;
    v5::quantize_x_q8_v5<true>(M, K, X, X_q8_buf, X_bias_buf);

    if (M == 1) {
        const int n_blocks = N / 4;
        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            float tmp[4];
            detail::q4_decode_1x4(nb, X_q8_buf, X_bias_buf, W_q4, n, tmp);
            Y_inout[n + 0] += tmp[0];
            Y_inout[n + 1] += tmp[1];
            Y_inout[n + 2] += tmp[2];
            Y_inout[n + 3] += tmp[3];
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            Y_inout[n] += detail::q4_decode_1x1(nb, X_q8_buf, X_bias_buf, W_q4 + static_cast<size_t>(n) * nb);
        }
        return;
    }

    constexpr int BN = detail::TILE_BN;
    const int n_tiles = (N + BN - 1) / BN;

    #pragma omp parallel
    {
        alignas(32) float y_stack[64 * 4];
        std::vector<float> y_heap;
        float* y_tile = y_stack;
        if (M > 64) {
            y_heap.resize(static_cast<size_t>(M) * 4);
            y_tile = y_heap.data();
        }
        alignas(32) float ws0_buf[detail::Q4_BK], ws1_buf[detail::Q4_BK];
        alignas(32) float ws2_buf[detail::Q4_BK], ws3_buf[detail::Q4_BK];
        alignas(32) uint8_t uw_buf[4][detail::Q4_BK][32];

        #pragma omp for schedule(dynamic, 2)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, N);
            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                detail::q4_gemm_4cols_tile<4>(M, nb, X_q8_buf, X_bias_buf, W_q4, n, y_tile, 0,
                                              ws0_buf, ws1_buf, ws2_buf, ws3_buf, uw_buf);
                for (int m = 0; m < M; ++m) {
                    float* y_dst = Y_inout + static_cast<size_t>(m) * N + n;
                    const float* y_src = y_tile + static_cast<size_t>(m) * 4;
                    y_dst[0] += y_src[0]; y_dst[1] += y_src[1]; y_dst[2] += y_src[2]; y_dst[3] += y_src[3];
                }
            }
            for (; n < n_end; ++n) {
                const Q4Block* w0 = W_q4 + static_cast<size_t>(n) * nb;
                for (int m = 0; m < M; ++m) {
                    Y_inout[static_cast<size_t>(m) * N + n] +=
                        detail::q4_decode_1x1(nb, X_q8_buf + static_cast<size_t>(m) * nb,
                                              X_bias_buf + static_cast<size_t>(m) * nb, w0);
                }
            }
        }
    }
}

} // namespace northstar::kernels::v8
