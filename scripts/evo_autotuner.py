#!/usr/bin/env python3
"""
NorthStar-Kernel v4.0 — Track 3: Hardware-in-the-Loop Evolutionary Kernel Auto-Tuner

Autonomously evolves compile-time hyperparameters of an AVX2+FMA Q4_0 GEMM micro-kernel
on real x86_64 silicon with:
  - Step A: Exact FP64 oracle verification (oracle/oracle_q4.hpp, NRMSE < 5e-3, zero NaN/Inf)
  - Step B: Train fitness on decode_4096x4096 (M=1) + prefill_32x4096 (M=32) (geomean GFLOP/s)
  - Step C: Zero-forgetting held-out regression gate on frozen shapes:
            decode_8192x3072 (M=1) + prefill_64x3072 (M=64) vs default baseline.

Stdlib-only Python 3.12. Build artifacts are isolated in /tmp/ns_evo_eval/.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/antigravity/northstar-kernel")
BUILD_DIR = Path("/tmp/ns_evo_eval")
OUT_JSON = REPO_ROOT / "results" / "leaderboard_v13_autotuner.json"
ORACLE_SHA_FILE = REPO_ROOT / "oracle" / "ORACLE.sha256"

SEARCH_SPACE: dict[str, list[int]] = {
    "BK_TILE": [16, 32, 64, 128],
    "BN_TILE": [8, 16, 32],
    "PREFETCH_DIST": [0, 2, 4, 8],
    "OMP_CHUNK": [1, 2, 4],
}

DEFAULT_CONFIG: dict[str, int] = {
    "BK_TILE": 64,
    "BN_TILE": 16,
    "PREFETCH_DIST": 4,
    "OMP_CHUNK": 2,
}

OMP_THREADS = 4
NRMSE_LIMIT = 5e-3
RNG_SEED = 20260401

CPP_BENCH_SOURCE = r'''
// Auto-generated parameterized AVX2+FMA Q4_0 GEMM micro-kernel evaluator
// Compile-time hyperparameters:
//   BK_TILE       in {16, 32, 64, 128}
//   BN_TILE       in {8, 16, 32}
//   PREFETCH_DIST in {0, 2, 4, 8}
//   OMP_CHUNK     in {1, 2, 4}

#include "oracle/oracle_q4.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

#ifndef BK_TILE
#define BK_TILE 64
#endif
#ifndef BN_TILE
#define BN_TILE 16
#endif
#ifndef PREFETCH_DIST
#define PREFETCH_DIST 4
#endif
#ifndef OMP_CHUNK
#define OMP_CHUNK 2
#endif

using namespace northstar::oracle;

namespace {

inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    shuf = _mm_movehl_ps(shuf, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, shuf));
}

inline __m256i unpack_q4_u8x32(const uint8_t* qs, __m256i mask0f) {
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    __m128i hi = _mm_srli_epi16(packed, 4);
    return _mm256_and_si256(_mm256_set_m128i(hi, packed), mask0f);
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

inline void quantize_x_q8_with_bias(int M, int K, const float* X, Q8Block* X_q8, float* x_bias) {
    const int nb = K / Q8_BLOCK_SIZE;
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        Q8Block* dst_row = X_q8 + static_cast<size_t>(m) * nb;
        float* bias_row = x_bias + static_cast<size_t>(m) * nb;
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

void q4_matmul_evo(
    int M, int N, int K,
    const float* X,
    const Q4Block* W_q4,
    float* Y
) {
    constexpr int BK = BK_TILE;
    constexpr int BN = BN_TILE;
    constexpr int PF = PREFETCH_DIST;

    const int nb = K / Q4_BLOCK_SIZE;
    static std::vector<Q8Block> X_q8;
    static std::vector<float> X_bias;
    const size_t x_need = static_cast<size_t>(M) * nb;
    if (X_q8.size() < x_need) {
        X_q8.resize(x_need);
        X_bias.resize(x_need);
    }
    quantize_x_q8_with_bias(M, K, X, X_q8.data(), X_bias.data());

    const int n_tiles = (N + BN - 1) / BN;

    // Decode path (M == 1): 1x4 micro-kernel tiled by BN with block-cyclic OMP_CHUNK and PF lookahead
    if (M == 1) {
        const Q8Block* xr = X_q8.data();
        const float* xbr = X_bias.data();
        #pragma omp parallel for schedule(static, OMP_CHUNK)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, N);
            const __m256i ones = _mm256_set1_epi16(1);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);

            int n = n_start;
            for (; n + 3 < n_end; n += 4) {
                const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
                const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
                const Q4Block* w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
                const Q4Block* w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

                for (int b = 0; b < nb; ++b) {
                    if constexpr (PF > 0) {
                        if (b + PF < nb) {
                            _mm_prefetch(reinterpret_cast<const char*>(&w0[b + PF]), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(&w1[b + PF]), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(&w2[b + PF]), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(&w3[b + PF]), _MM_HINT_T0);
                        }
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
            for (; n < n_end; ++n) {
                const Q4Block* w0 = W_q4 + static_cast<size_t>(n) * nb;
                __m256 acc = _mm256_setzero_ps();
                float bias_acc = 0.0f;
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
        }
        return;
    }

    // Prefill / GEMM path (M > 1): L1/L2 K-tiled single-pass 2x4 micro-kernel
    #pragma omp parallel
    {
        std::vector<float> y_tile(static_cast<size_t>(M) * 4);
        alignas(32) float ws0_buf[BK], ws1_buf[BK], ws2_buf[BK], ws3_buf[BK];
        alignas(32) uint8_t uw_buf[4][BK][32];

        #pragma omp for schedule(dynamic, OMP_CHUNK)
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

                    for (int i = 0; i < len; ++i) {
                        if constexpr (PF > 0) {
                            if (kb + i + PF < nb) {
                                _mm_prefetch(reinterpret_cast<const char*>(&w0[kb + i + PF]), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(&w1[kb + i + PF]), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(&w2[kb + i + PF]), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(&w3[kb + i + PF]), _MM_HINT_T0);
                            }
                        }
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
                            if constexpr (PF > 0) {
                                if (i + PF < len) {
                                    _mm_prefetch(reinterpret_cast<const char*>(&x0[i + PF]), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(&x1[i + PF]), _MM_HINT_T0);
                                }
                            }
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

struct ShapeSpec {
    std::string split;
    std::string label;
    int M, N, K;
    uint32_t seed;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "train";
    const double nrmse_tol = 5e-3;
    const int threads = omp_get_max_threads();

    std::vector<ShapeSpec> shapes;
    if (mode == "train") {
        shapes = {
            {"train", "decode_4096x4096", 1, 4096, 4096, 42u},
            {"train", "prefill_32x4096", 32, 4096, 4096, 43u},
        };
    } else if (mode == "heldout") {
        shapes = {
            {"heldout", "decode_8192x3072", 1, 8192, 3072, 101u},
            {"heldout", "prefill_64x3072", 64, 3072, 3072, 102u},
        };
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 2;
    }

    std::cout << "{\"mode\":\"" << mode << "\",\"threads\":" << threads << ",\"shapes\":[";
    bool all_ok = true;

    for (size_t si = 0; si < shapes.size(); ++si) {
        const auto& s = shapes[si];
        const int M = s.M, N = s.N, K = s.K;
        const int nb = K / Q4_BLOCK_SIZE;
        const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

        std::mt19937 rng(s.seed);
        std::uniform_real_distribution<float> dist_f(-1.0f, 1.0f);
        std::uniform_int_distribution<int> dist_i4(-8, 7);

        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<Q4Block> W_q4(static_cast<size_t>(N) * nb);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N);
        std::vector<float> Y_cand(static_cast<size_t>(M) * N, 0.0f);

        for (auto& v : X) v = dist_f(rng);
        for (auto& blk : W_q4) {
            float scale = 0.1f * (0.5f + std::abs(dist_f(rng)));
            int8_t qv[Q4_BLOCK_SIZE];
            for (int i = 0; i < Q4_BLOCK_SIZE; ++i) qv[i] = static_cast<int8_t>(dist_i4(rng));
            blk = pack_q4_block(scale, qv);
        }

        // Exact FP64 oracle verification (oracle/oracle_q4.hpp)
        ref_q4_matmul(M, N, K, X.data(), W_q4.data(), Y_ref.data());
        double sq_ref = 0.0;
        for (float v : Y_ref) sq_ref += static_cast<double>(v) * static_cast<double>(v);
        const double ref_rms = std::sqrt(sq_ref / static_cast<double>(Y_ref.size()));

        q4_matmul_evo(M, N, K, X.data(), W_q4.data(), Y_cand.data());
        auto vr = verify_arrays(Y_cand.data(), Y_ref.data(), Y_ref.size(), 1.0, 0.05);
        const double nrmse = (ref_rms > 0.0) ? (vr.rmse / ref_rms) : 0.0;
        const bool finite_ok = (vr.nan_or_inf_count == 0);
        const bool verified = finite_ok && (nrmse < nrmse_tol);
        if (!verified) all_ok = false;

        double ms = 0.0;
        double gflops = 0.0;
        if (verified) {
            const int warmup = 3;
            const int iters = (M == 1) ? 11 : 9;
            ms = measure_median_ms([&]() {
                q4_matmul_evo(M, N, K, X.data(), W_q4.data(), Y_cand.data());
            }, warmup, iters);
            gflops = (flops / (ms * 1e-3)) / 1e9;
        }

        if (si > 0) std::cout << ",";
        std::cout << "{\"split\":\"" << s.split
                  << "\",\"shape\":\"" << s.label
                  << "\",\"M\":" << M << ",\"N\":" << N << ",\"K\":" << K
                  << ",\"median_ms\":" << std::fixed << std::setprecision(4) << ms
                  << ",\"gflops\":" << std::fixed << std::setprecision(3) << gflops
                  << ",\"nrmse\":" << std::scientific << std::setprecision(4) << nrmse
                  << ",\"max_abs_err\":" << std::scientific << std::setprecision(4) << vr.max_abs_err
                  << ",\"nan_or_inf_count\":" << vr.nan_or_inf_count
                  << ",\"finite_ok\":" << (finite_ok ? "true" : "false")
                  << ",\"verified\":" << (verified ? "true" : "false")
                  << "}";
    }
    std::cout << "],\"all_verified\":" << (all_ok ? "true" : "false") << "}\n";
    return all_ok ? 0 : 1;
}
'''


def config_key(cfg: dict[str, int]) -> tuple[int, int, int, int]:
    return (cfg["BK_TILE"], cfg["BN_TILE"], cfg["PREFETCH_DIST"], cfg["OMP_CHUNK"])


def config_tag(cfg: dict[str, int]) -> str:
    return (
        f"bk{cfg['BK_TILE']}_bn{cfg['BN_TILE']}"
        f"_pf{cfg['PREFETCH_DIST']}_ch{cfg['OMP_CHUNK']}"
    )


def geomean(values: list[float]) -> float:
    if not values or any(v <= 0.0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def verify_oracle_checksum() -> dict[str, Any]:
    proc = subprocess.run(
        ["sha256sum", "-c", str(ORACLE_SHA_FILE)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    return {
        "passed": proc.returncode == 0,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def compile_candidate(src_path: Path, cfg: dict[str, int]) -> tuple[bool, Path, float, str]:
    tag = config_tag(cfg)
    bin_path = BUILD_DIR / f"evo_{tag}"
    cmd = [
        "g++",
        "-O3",
        "-march=native",
        "-mavx2",
        "-mfma",
        "-fopenmp",
        "-std=c++20",
        f"-I{REPO_ROOT}",
        f"-DBK_TILE={cfg['BK_TILE']}",
        f"-DBN_TILE={cfg['BN_TILE']}",
        f"-DPREFETCH_DIST={cfg['PREFETCH_DIST']}",
        f"-DOMP_CHUNK={cfg['OMP_CHUNK']}",
        str(src_path),
        "-o",
        str(bin_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, bin_path, dt, proc.stderr.strip()
    return True, bin_path, dt, ""


def run_benchmark(bin_path: Path, mode: str) -> tuple[bool, dict[str, Any], float, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(OMP_THREADS)
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(bin_path), mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    dt = time.perf_counter() - t0
    raw = proc.stdout.strip()
    if not raw:
        return False, {}, dt, proc.stderr.strip() or f"exit_code={proc.returncode}"
    try:
        data = json.loads(raw.splitlines()[-1])
    except json.JSONDecodeError as exc:
        return False, {}, dt, f"json_decode_error: {exc}; stdout={raw[:200]}"
    return (proc.returncode == 0 and bool(data.get("all_verified"))), data, dt, proc.stderr.strip()


def mutate_single(cfg: dict[str, int], rng: random.Random) -> dict[str, int]:
    child = dict(cfg)
    param = rng.choice(list(SEARCH_SPACE.keys()))
    choices = [v for v in SEARCH_SPACE[param] if v != child[param]]
    child[param] = rng.choice(choices)
    return child


def crossover_and_mutate(
    p1: dict[str, int], p2: dict[str, int], rng: random.Random
) -> dict[str, int]:
    child = {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in SEARCH_SPACE}
    if rng.random() < 0.8:
        child = mutate_single(child, rng)
    return child


def generate_neighbors(cfg: dict[str, int]) -> list[dict[str, int]]:
    """All 1-step adjacent parameter mutations around cfg."""
    neighbors: list[dict[str, int]] = []
    for k, vals in SEARCH_SPACE.items():
        idx = vals.index(cfg[k])
        for delta in (-1, 1):
            ni = idx + delta
            if 0 <= ni < len(vals):
                cand = dict(cfg)
                cand[k] = vals[ni]
                neighbors.append(cand)
    return neighbors


def summarize_split(data: dict[str, Any]) -> dict[str, Any]:
    shapes = data.get("shapes", [])
    gfs = [float(s["gflops"]) for s in shapes]
    mss = [float(s["median_ms"]) for s in shapes]
    max_nrmse = max((float(s["nrmse"]) for s in shapes), default=1.0)
    total_nan_inf = sum(int(s["nan_or_inf_count"]) for s in shapes)
    return {
        "all_verified": bool(data.get("all_verified", False)),
        "geomean_gflops": round(geomean(gfs), 4),
        "geomean_ms": round(geomean(mss), 4),
        "max_nrmse": max_nrmse,
        "total_nan_or_inf": total_nan_inf,
        "shapes": shapes,
    }


def main() -> int:
    wall_start = time.perf_counter()
    rng = random.Random(RNG_SEED)

    oracle_check_pre = verify_oracle_checksum()
    if not oracle_check_pre["passed"]:
        print("[ERROR] Pre-run ORACLE.sha256 check failed!", file=sys.stderr)
        return 1

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src_path = BUILD_DIR / "q4_evo_bench.cpp"
    src_path.write_text(CPP_BENCH_SOURCE, encoding="utf-8")

    evaluated: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    generation_summaries: list[dict[str, Any]] = []

    def evaluate_batch(
        specs: list[tuple[dict[str, int], str]], generation: int
    ) -> list[dict[str, Any]]:
        # Phase 1: Parallel compile across 4 cores (isolated from benchmark timing)
        to_compile = [(cfg, orig) for cfg, orig in specs if config_key(cfg) not in evaluated]
        compiled_results: dict[tuple[int, int, int, int], tuple[bool, Path, float, str]] = {}
        with ThreadPoolExecutor(max_workers=OMP_THREADS) as pool:
            futs = {
                config_key(cfg): pool.submit(compile_candidate, src_path, cfg)
                for cfg, _ in to_compile
            }
            for k, fut in futs.items():
                compiled_results[k] = fut.result()

        # Phase 2: Sequential hardware benchmark on OMP_NUM_THREADS=4
        batch_records: list[dict[str, Any]] = []
        for cfg, origin in specs:
            key = config_key(cfg)
            if key in evaluated:
                batch_records.append(evaluated[key])
                continue

            cid = len(history)
            tag = config_tag(cfg)
            ok_compile, bin_path, compile_s, compile_err = compiled_results[key]

            record: dict[str, Any] = {
                "candidate_id": cid,
                "tag": tag,
                "generation": generation,
                "origin": origin,
                "config": dict(cfg),
                "compile_ok": ok_compile,
                "compile_sec": round(compile_s, 3),
                "compile_error": compile_err,
                "oracle_verified_train": False,
                "train": None,
                "heldout": None,
                "heldout_gate_passed": None,
                "accepted_as_champion": False,
            }

            if ok_compile:
                ok_train, train_data, train_s, train_err = run_benchmark(bin_path, "train")
                train_sum = summarize_split(train_data) if train_data else None
                record["oracle_verified_train"] = ok_train
                record["train_eval_sec"] = round(train_s, 3)
                record["train"] = train_sum
                if train_err:
                    record["train_stderr"] = train_err
                gf = train_sum["geomean_gflops"] if (ok_train and train_sum) else 0.0
                nrmse = train_sum["max_nrmse"] if train_sum else -1.0
                status = "PASS" if ok_train else "FAIL"
                print(
                    f"  [Gen {generation} | #{cid:02d}] {tag:<22s} ({origin:<18s}) "
                    f"compile={compile_s:.2f}s | oracle={status} (max_nrmse={nrmse:.2e}) | "
                    f"train_geomean={gf:7.2f} GF/s",
                    flush=True,
                )
            else:
                print(
                    f"  [Gen {generation} | #{cid:02d}] {tag:<22s} COMPILE FAILED: {compile_err[:120]}",
                    flush=True,
                )

            evaluated[key] = record
            history.append(record)
            batch_records.append(record)
        return batch_records

    def evaluate_heldout(record: dict[str, Any]) -> dict[str, Any]:
        if record["heldout"] is not None:
            return record["heldout"]
        bin_path = BUILD_DIR / f"evo_{record['tag']}"
        ok_ho, ho_data, ho_s, ho_err = run_benchmark(bin_path, "heldout")
        ho_sum = summarize_split(ho_data) if ho_data else {"all_verified": False, "geomean_gflops": 0.0}
        record["heldout"] = ho_sum
        record["heldout_eval_sec"] = round(ho_s, 3)
        if ho_err:
            record["heldout_stderr"] = ho_err
        return ho_sum

    print(
        f"=== NorthStar-Kernel v4.0 Track 3: Evolutionary Q4_0 Auto-Tuner "
        f"(OMP_NUM_THREADS={OMP_THREADS}) ===",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Generation 0: Baseline + Diverse Seed Population (5 candidates)
    # -------------------------------------------------------------------------
    gen0_specs: list[tuple[dict[str, int], str]] = [
        (dict(DEFAULT_CONFIG), "default_baseline"),
        ({"BK_TILE": 32, "BN_TILE": 16, "PREFETCH_DIST": 4, "OMP_CHUNK": 2}, "seed_small_bk"),
        ({"BK_TILE": 128, "BN_TILE": 32, "PREFETCH_DIST": 8, "OMP_CHUNK": 1}, "seed_large_tile"),
        ({"BK_TILE": 16, "BN_TILE": 8, "PREFETCH_DIST": 0, "OMP_CHUNK": 4}, "seed_tiny_nopf"),
        ({"BK_TILE": 64, "BN_TILE": 32, "PREFETCH_DIST": 2, "OMP_CHUNK": 1}, "seed_wide_bn"),
    ]

    print("\n--- Generation 0: Baseline & Diverse Seed Exploration ---", flush=True)
    gen0_records = evaluate_batch(gen0_specs, 0)

    baseline_rec = gen0_records[0]
    if not baseline_rec["oracle_verified_train"]:
        print("[ERROR] Default baseline failed train oracle verification!", file=sys.stderr)
        return 1

    baseline_ho = evaluate_heldout(baseline_rec)
    if not baseline_ho["all_verified"]:
        print("[ERROR] Default baseline failed held-out oracle verification!", file=sys.stderr)
        return 1
    baseline_rec["heldout_gate_passed"] = True
    baseline_rec["accepted_as_champion"] = True
    baseline_train_gf = baseline_rec["train"]["geomean_gflops"]
    baseline_ho_gf = baseline_ho["geomean_gflops"]

    print(
        f"  [Baseline Anchor] {baseline_rec['tag']} | "
        f"train={baseline_train_gf:.2f} GF/s | heldout={baseline_ho_gf:.2f} GF/s",
        flush=True,
    )

    champion = baseline_rec

    def gate_generation_best(gen_idx: int, gen_recs: list[dict[str, Any]]) -> None:
        nonlocal champion
        valid_gen = [r for r in gen_recs if r["oracle_verified_train"] and r["train"]]
        valid_gen.sort(key=lambda r: r["train"]["geomean_gflops"], reverse=True)
        gen_best = valid_gen[0] if valid_gen else champion

        gate_decision = "retained_baseline"
        if gen_best["tag"] != champion["tag"]:
            ho = evaluate_heldout(gen_best)
            no_regression = ho["all_verified"] and (ho["geomean_gflops"] >= baseline_ho_gf)
            improves_champ = gen_best["train"]["geomean_gflops"] > champion["train"]["geomean_gflops"]
            gen_best["heldout_gate_passed"] = no_regression
            if no_regression and improves_champ:
                champion = gen_best
                gen_best["accepted_as_champion"] = True
                gate_decision = "promoted_new_champion"
            elif not no_regression:
                gate_decision = "rejected_heldout_regression"
            else:
                gate_decision = "passed_heldout_but_below_champion"
            print(
                f"  [Gen {gen_idx} Held-Out Gate] {gen_best['tag']} -> "
                f"heldout={ho['geomean_gflops']:.2f} GF/s vs base={baseline_ho_gf:.2f} GF/s "
                f"({ho['geomean_gflops'] / baseline_ho_gf:.3f}x) => {gate_decision}",
                flush=True,
            )

        generation_summaries.append(
            {
                "generation": gen_idx,
                "candidates_evaluated": len(gen_recs),
                "verified_count": len(valid_gen),
                "gen_best_tag": gen_best["tag"],
                "gen_best_train_geomean_gflops": gen_best["train"]["geomean_gflops"],
                "gate_decision": gate_decision,
                "champion_tag": champion["tag"],
                "champion_train_geomean_gflops": champion["train"]["geomean_gflops"],
                "champion_heldout_geomean_gflops": champion["heldout"]["geomean_gflops"],
            }
        )

    gate_generation_best(0, gen0_records)

    # -------------------------------------------------------------------------
    # Generation 1: Elitist Mutation & Crossover (5 new unique candidates)
    # -------------------------------------------------------------------------
    print("\n--- Generation 1: Elitist Mutation & Crossover ---", flush=True)
    ranked_all = sorted(
        [r for r in history if r["oracle_verified_train"] and r["train"]],
        key=lambda r: r["train"]["geomean_gflops"],
        reverse=True,
    )
    p1 = ranked_all[0]["config"]
    p2 = ranked_all[min(1, len(ranked_all) - 1)]["config"]

    gen1_specs: list[tuple[dict[str, int], str]] = []
    seen_keys = set(evaluated.keys())

    # Deterministic structured mutations of elite parent p1 + crossover with p2
    for nb_cfg in generate_neighbors(p1):
        if len(gen1_specs) >= 3:
            break
        k = config_key(nb_cfg)
        if k not in seen_keys:
            seen_keys.add(k)
            gen1_specs.append((nb_cfg, "gen1_elite_mut"))

    attempts = 0
    while len(gen1_specs) < 5 and attempts < 200:
        attempts += 1
        cand = crossover_and_mutate(p1, p2, rng)
        k = config_key(cand)
        if k not in seen_keys:
            seen_keys.add(k)
            gen1_specs.append((cand, "gen1_crossover_mut"))

    gen1_records = evaluate_batch(gen1_specs, 1)
    gate_generation_best(1, gen1_records)

    # -------------------------------------------------------------------------
    # Generation 2: Local Neighborhood Exploitation around Top Elites (5 new unique)
    # -------------------------------------------------------------------------
    print("\n--- Generation 2: Local Neighborhood Exploitation ---", flush=True)
    ranked_all = sorted(
        [r for r in history if r["oracle_verified_train"] and r["train"]],
        key=lambda r: r["train"]["geomean_gflops"],
        reverse=True,
    )
    best_cfg = ranked_all[0]["config"]
    second_cfg = ranked_all[min(1, len(ranked_all) - 1)]["config"]

    gen2_specs: list[tuple[dict[str, int], str]] = []
    seen_keys = set(evaluated.keys())

    for src_cfg, label in ((best_cfg, "gen2_local_top1"), (second_cfg, "gen2_local_top2")):
        for nb_cfg in generate_neighbors(src_cfg):
            if len(gen2_specs) >= 5:
                break
            k = config_key(nb_cfg)
            if k not in seen_keys:
                seen_keys.add(k)
                gen2_specs.append((nb_cfg, label))

    attempts = 0
    while len(gen2_specs) < 5 and attempts < 200:
        attempts += 1
        cand = mutate_single(best_cfg, rng)
        k = config_key(cand)
        if k not in seen_keys:
            seen_keys.add(k)
            gen2_specs.append((cand, "gen2_rand_mut"))

    gen2_records = evaluate_batch(gen2_specs, 2)
    gate_generation_best(2, gen2_records)

    # Final post-run ORACLE.sha256 integrity check
    oracle_check_post = verify_oracle_checksum()
    total_wall_sec = round(time.perf_counter() - wall_start, 2)

    champ_train_gf = champion["train"]["geomean_gflops"]
    champ_ho_gf = champion["heldout"]["geomean_gflops"]
    train_speedup = champ_train_gf / baseline_train_gf if baseline_train_gf > 0 else 1.0
    heldout_speedup = champ_ho_gf / baseline_ho_gf if baseline_ho_gf > 0 else 1.0

    # Per-shape comparison table between baseline and winning champion
    def shape_map(split_summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {s["shape"]: s for s in split_summary["shapes"]}

    base_train_m = shape_map(baseline_rec["train"])
    champ_train_m = shape_map(champion["train"])
    base_ho_m = shape_map(baseline_rec["heldout"])
    champ_ho_m = shape_map(champion["heldout"])

    per_shape_comparison: list[dict[str, Any]] = []
    for split_name, bm, cm in (("train", base_train_m, champ_train_m), ("heldout", base_ho_m, champ_ho_m)):
        for shape_name, bs in bm.items():
            cs = cm[shape_name]
            per_shape_comparison.append(
                {
                    "split": split_name,
                    "shape": shape_name,
                    "default_ms": bs["median_ms"],
                    "default_gflops": bs["gflops"],
                    "winner_ms": cs["median_ms"],
                    "winner_gflops": cs["gflops"],
                    "speedup_vs_default": round(cs["gflops"] / bs["gflops"], 4) if bs["gflops"] > 0 else 1.0,
                    "winner_nrmse": cs["nrmse"],
                }
            )

    payload: dict[str, Any] = {
        "benchmark": "NorthStar-Kernel v4.0 Track 3 — Evolutionary Q4_0 Kernel Auto-Tuner",
        "kernel_family": "q4_0_avx2_fma_microkernel",
        "threads": OMP_THREADS,
        "compiler": "g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "oracle_gate": {
            "reference": "oracle/oracle_q4.hpp (ref_q4_matmul FP64)",
            "nrmse_limit": NRMSE_LIMIT,
            "zero_nan_inf_required": True,
            "oracle_sha256_verified": oracle_check_post["passed"],
        },
        "search_space": SEARCH_SPACE,
        "generations_run": 3,
        "total_candidates_evaluated": len(history),
        "total_compiled_ok": sum(1 for r in history if r["compile_ok"]),
        "total_oracle_verified": sum(1 for r in history if r["oracle_verified_train"]),
        "total_wall_sec": total_wall_sec,
        "default_baseline": {
            "tag": baseline_rec["tag"],
            "config": baseline_rec["config"],
            "train_geomean_gflops": baseline_train_gf,
            "train_geomean_ms": baseline_rec["train"]["geomean_ms"],
            "heldout_geomean_gflops": baseline_ho_gf,
            "heldout_geomean_ms": baseline_rec["heldout"]["geomean_ms"],
        },
        "winning_champion": {
            "tag": champion["tag"],
            "config": champion["config"],
            "generation_found": champion["generation"],
            "origin": champion["origin"],
            "train_geomean_gflops": champ_train_gf,
            "train_geomean_ms": champion["train"]["geomean_ms"],
            "heldout_geomean_gflops": champ_ho_gf,
            "heldout_geomean_ms": champion["heldout"]["geomean_ms"],
            "train_speedup_vs_default": round(train_speedup, 4),
            "heldout_speedup_vs_default": round(heldout_speedup, 4),
            "heldout_zero_forgetting_passed": bool(champion["heldout_gate_passed"]),
        },
        "per_shape_comparison": per_shape_comparison,
        "generation_summaries": generation_summaries,
        "candidates": history,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Evolutionary Auto-Tuner Summary ===", flush=True)
    print(f"Total candidates compiled & verified : {payload['total_oracle_verified']}/{payload['total_candidates_evaluated']} in {total_wall_sec:.1f}s")
    print(f"Default baseline ({baseline_rec['tag']}) : train={baseline_train_gf:.2f} GF/s | heldout={baseline_ho_gf:.2f} GF/s")
    print(f"Winning champion ({champion['tag']}) : train={champ_train_gf:.2f} GF/s ({train_speedup:.3f}x) | heldout={champ_ho_gf:.2f} GF/s ({heldout_speedup:.3f}x)")
    print(f"ORACLE.sha256 verified               : {oracle_check_post['passed']}")
    print(f"Saved leaderboard                    : {OUT_JSON}", flush=True)

    return 0 if oracle_check_post["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
