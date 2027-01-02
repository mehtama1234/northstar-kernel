#pragma once
// NorthStar-Kernel v62 (v25.0.0):
// Fused AVX2+FMA+OpenMP OCP FP8 (E4M3fn) Block-128 Scaled GEMM + SwiGLU MLP
//
// Format & Compression:
//   - OCP FP8 E4M3fn: [s:1][e:4 (bias=7)][m:3], max=448.0f, no Inf, 0x7F/0xFF=NaN.
//   - Per-block-128 FP32 scaling along K: 128 uint8_t codes + 1 float scale = 132 B / 128 wt
//     (4.00x raw weight cut vs FP32, 2.00x raw weight cut vs FP16; 3.88x / 1.94x incl. scales).
//   - 256-entry L1d-resident float LUT (1 KiB) for branchless exact E4M3fn decode.
//   - Register-blocked 4-row (prefill) and 4-col (decode) AVX2+FMA microkernels that fuse
//     gate + up projections in registers and emit SiLU(x @ W_gate^T) * (x @ W_up^T) with
//     zero intermediate gate/up DRAM buffers.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <omp.h>

namespace northstar::kernels::v62 {

static constexpr int FP8_BLOCK_SIZE = 128;

struct alignas(64) E4M3Lut {
    float table[256];
    E4M3Lut() {
        for (int code = 0; code < 256; ++code) {
            const uint32_t sign = (static_cast<uint32_t>(code) >> 7) & 1u;
            const uint32_t exp  = (static_cast<uint32_t>(code) >> 3) & 0xFu;
            const uint32_t man  = static_cast<uint32_t>(code) & 0x7u;
            if (exp == 0xFu && man == 0x7u) {
                table[code] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            float val = (exp == 0u)
                ? std::ldexp(static_cast<float>(man), -9)
                : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
            table[code] = sign ? -val : val;
        }
    }
};

inline const float* get_e4m3_lut() {
    static const E4M3Lut lut;
    return lut.table;
}

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

inline __m256 load8_e4m3_lut(const uint8_t* __restrict__ p, const float* __restrict__ lut) {
    return _mm256_set_ps(
        lut[p[7]], lut[p[6]], lut[p[5]], lut[p[4]],
        lut[p[3]], lut[p[2]], lut[p[1]], lut[p[0]]
    );
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// ============================================================================
// Unified v62 Kernel: Block-128 FP8 E4M3 GEMM (when W_up_q8 == nullptr)
//                     or Fused SwiGLU MLP (when W_up_q8 != nullptr)
//   X:             [M, K]
//   W_gate_q8:     [N, K] uint8_t (E4M3fn)
//   W_gate_scales: [N, ceil(K/128)] float
//   W_up_q8:       optional [N, K] uint8_t (E4M3fn), nullable
//   W_up_scales:   optional [N, ceil(K/128)] float, nullable
//   Y:             [M, N] float
// ============================================================================
inline void fp8_e4m3_gemm_swiglu_avx2_omp(
    int M, int N, int K,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_gate_q8,
    const float* __restrict__ W_gate_scales,
    const uint8_t* __restrict__ W_up_q8,
    const float* __restrict__ W_up_scales,
    float* __restrict__ Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_gate_q8 || !W_gate_scales || !Y) {
        return;
    }

    const float* __restrict__ lut = get_e4m3_lut();
    const int nb = (K + FP8_BLOCK_SIZE - 1) / FP8_BLOCK_SIZE;
    const bool do_swiglu = (W_up_q8 != nullptr && W_up_scales != nullptr);

    if (M == 1) {
        // Decode path (M=1): tile 4 output rows n..n+3 simultaneously to reuse X[0, k..k+7] in registers
        const float* __restrict__ x0 = X;
        const int n_vec = (N / 4) * 4;

        #pragma omp parallel for schedule(static)
        for (int n = 0; n < n_vec; n += 4) {
            const uint8_t* wg0 = W_gate_q8 + static_cast<size_t>(n + 0) * K;
            const uint8_t* wg1 = W_gate_q8 + static_cast<size_t>(n + 1) * K;
            const uint8_t* wg2 = W_gate_q8 + static_cast<size_t>(n + 2) * K;
            const uint8_t* wg3 = W_gate_q8 + static_cast<size_t>(n + 3) * K;
            const float* sg0 = W_gate_scales + static_cast<size_t>(n + 0) * nb;
            const float* sg1 = W_gate_scales + static_cast<size_t>(n + 1) * nb;
            const float* sg2 = W_gate_scales + static_cast<size_t>(n + 2) * nb;
            const float* sg3 = W_gate_scales + static_cast<size_t>(n + 3) * nb;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            if (do_swiglu) {
                const uint8_t* wu0 = W_up_q8 + static_cast<size_t>(n + 0) * K;
                const uint8_t* wu1 = W_up_q8 + static_cast<size_t>(n + 1) * K;
                const uint8_t* wu2 = W_up_q8 + static_cast<size_t>(n + 2) * K;
                const uint8_t* wu3 = W_up_q8 + static_cast<size_t>(n + 3) * K;
                const float* su0 = W_up_scales + static_cast<size_t>(n + 0) * nb;
                const float* su1 = W_up_scales + static_cast<size_t>(n + 1) * nb;
                const float* su2 = W_up_scales + static_cast<size_t>(n + 2) * nb;
                const float* su3 = W_up_scales + static_cast<size_t>(n + 3) * nb;

                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
                    __m256 ag2 = _mm256_setzero_ps(), ag3 = _mm256_setzero_ps();
                    __m256 au0 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();
                    __m256 au2 = _mm256_setzero_ps(), au3 = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        __m256 vx = _mm256_loadu_ps(x0 + k);
                        ag0 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg0 + k, lut), ag0);
                        ag1 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg1 + k, lut), ag1);
                        ag2 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg2 + k, lut), ag2);
                        ag3 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg3 + k, lut), ag3);
                        au0 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wu0 + k, lut), au0);
                        au1 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wu1 + k, lut), au1);
                        au2 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wu2 + k, lut), au2);
                        au3 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wu3 + k, lut), au3);
                    }
                    float bg0 = hsum256_ps(ag0), bg1 = hsum256_ps(ag1);
                    float bg2 = hsum256_ps(ag2), bg3 = hsum256_ps(ag3);
                    float bu0 = hsum256_ps(au0), bu1 = hsum256_ps(au1);
                    float bu2 = hsum256_ps(au2), bu3 = hsum256_ps(au3);
                    for (; k < k1; ++k) {
                        const float xv = x0[k];
                        bg0 += xv * lut[wg0[k]]; bg1 += xv * lut[wg1[k]];
                        bg2 += xv * lut[wg2[k]]; bg3 += xv * lut[wg3[k]];
                        bu0 += xv * lut[wu0[k]]; bu1 += xv * lut[wu1[k]];
                        bu2 += xv * lut[wu2[k]]; bu3 += xv * lut[wu3[k]];
                    }
                    g0 += bg0 * sg0[b]; g1 += bg1 * sg1[b];
                    g2 += bg2 * sg2[b]; g3 += bg3 * sg3[b];
                    u0 += bu0 * su0[b]; u1 += bu1 * su1[b];
                    u2 += bu2 * su2[b]; u3 += bu3 * su3[b];
                }
                Y[n + 0] = silu_f32(g0) * u0;
                Y[n + 1] = silu_f32(g1) * u1;
                Y[n + 2] = silu_f32(g2) * u2;
                Y[n + 3] = silu_f32(g3) * u3;
            } else {
                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
                    __m256 ag2 = _mm256_setzero_ps(), ag3 = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        __m256 vx = _mm256_loadu_ps(x0 + k);
                        ag0 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg0 + k, lut), ag0);
                        ag1 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg1 + k, lut), ag1);
                        ag2 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg2 + k, lut), ag2);
                        ag3 = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg3 + k, lut), ag3);
                    }
                    float bg0 = hsum256_ps(ag0), bg1 = hsum256_ps(ag1);
                    float bg2 = hsum256_ps(ag2), bg3 = hsum256_ps(ag3);
                    for (; k < k1; ++k) {
                        const float xv = x0[k];
                        bg0 += xv * lut[wg0[k]]; bg1 += xv * lut[wg1[k]];
                        bg2 += xv * lut[wg2[k]]; bg3 += xv * lut[wg3[k]];
                    }
                    g0 += bg0 * sg0[b]; g1 += bg1 * sg1[b];
                    g2 += bg2 * sg2[b]; g3 += bg3 * sg3[b];
                }
                Y[n + 0] = g0;
                Y[n + 1] = g1;
                Y[n + 2] = g2;
                Y[n + 3] = g3;
            }
        }
        // Scalar/AVX2 tail for remaining N % 4 rows
        for (int n = n_vec; n < N; ++n) {
            const uint8_t* wg = W_gate_q8 + static_cast<size_t>(n) * K;
            const float* sg = W_gate_scales + static_cast<size_t>(n) * nb;
            float g = 0.0f, u = 0.0f;
            if (do_swiglu) {
                const uint8_t* wu = W_up_q8 + static_cast<size_t>(n) * K;
                const float* su = W_up_scales + static_cast<size_t>(n) * nb;
                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag = _mm256_setzero_ps(), au = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        __m256 vx = _mm256_loadu_ps(x0 + k);
                        ag = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg + k, lut), ag);
                        au = _mm256_fmadd_ps(vx, load8_e4m3_lut(wu + k, lut), au);
                    }
                    float bg = hsum256_ps(ag), bu = hsum256_ps(au);
                    for (; k < k1; ++k) {
                        bg += x0[k] * lut[wg[k]];
                        bu += x0[k] * lut[wu[k]];
                    }
                    g += bg * sg[b];
                    u += bu * su[b];
                }
                Y[n] = silu_f32(g) * u;
            } else {
                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        ag = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), load8_e4m3_lut(wg + k, lut), ag);
                    }
                    float bg = hsum256_ps(ag);
                    for (; k < k1; ++k) bg += x0[k] * lut[wg[k]];
                    g += bg * sg[b];
                }
                Y[n] = g;
            }
        }
        return;
    }

    // Batched / Prefill path (M >= 2):
    // Amortize each E4M3 LUT weight decode across 4 rows of X simultaneously in AVX2 registers!
    const int n_m4 = M / 4;
    const int m_rem = M % 4;

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const uint8_t* wg = W_gate_q8 + static_cast<size_t>(n) * K;
        const float* sg = W_gate_scales + static_cast<size_t>(n) * nb;
        const uint8_t* wu = do_swiglu ? (W_up_q8 + static_cast<size_t>(n) * K) : nullptr;
        const float* su = do_swiglu ? (W_up_scales + static_cast<size_t>(n) * nb) : nullptr;

        for (int mt = 0; mt < n_m4; ++mt) {
            const int m0 = mt * 4;
            const float* x0 = X + static_cast<size_t>(m0 + 0) * K;
            const float* x1 = X + static_cast<size_t>(m0 + 1) * K;
            const float* x2 = X + static_cast<size_t>(m0 + 2) * K;
            const float* x3 = X + static_cast<size_t>(m0 + 3) * K;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            if (do_swiglu) {
                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
                    __m256 ag2 = _mm256_setzero_ps(), ag3 = _mm256_setzero_ps();
                    __m256 au0 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();
                    __m256 au2 = _mm256_setzero_ps(), au3 = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        __m256 vwg = load8_e4m3_lut(wg + k, lut);
                        __m256 vwu = load8_e4m3_lut(wu + k, lut);
                        __m256 vx0 = _mm256_loadu_ps(x0 + k);
                        __m256 vx1 = _mm256_loadu_ps(x1 + k);
                        __m256 vx2 = _mm256_loadu_ps(x2 + k);
                        __m256 vx3 = _mm256_loadu_ps(x3 + k);
                        ag0 = _mm256_fmadd_ps(vx0, vwg, ag0);
                        ag1 = _mm256_fmadd_ps(vx1, vwg, ag1);
                        ag2 = _mm256_fmadd_ps(vx2, vwg, ag2);
                        ag3 = _mm256_fmadd_ps(vx3, vwg, ag3);
                        au0 = _mm256_fmadd_ps(vx0, vwu, au0);
                        au1 = _mm256_fmadd_ps(vx1, vwu, au1);
                        au2 = _mm256_fmadd_ps(vx2, vwu, au2);
                        au3 = _mm256_fmadd_ps(vx3, vwu, au3);
                    }
                    float bg0 = hsum256_ps(ag0), bg1 = hsum256_ps(ag1);
                    float bg2 = hsum256_ps(ag2), bg3 = hsum256_ps(ag3);
                    float bu0 = hsum256_ps(au0), bu1 = hsum256_ps(au1);
                    float bu2 = hsum256_ps(au2), bu3 = hsum256_ps(au3);
                    for (; k < k1; ++k) {
                        const float fg = lut[wg[k]];
                        const float fu = lut[wu[k]];
                        bg0 += x0[k] * fg; bg1 += x1[k] * fg; bg2 += x2[k] * fg; bg3 += x3[k] * fg;
                        bu0 += x0[k] * fu; bu1 += x1[k] * fu; bu2 += x2[k] * fu; bu3 += x3[k] * fu;
                    }
                    const float scg = sg[b];
                    const float scu = su[b];
                    g0 += bg0 * scg; g1 += bg1 * scg; g2 += bg2 * scg; g3 += bg3 * scg;
                    u0 += bu0 * scu; u1 += bu1 * scu; u2 += bu2 * scu; u3 += bu3 * scu;
                }
                Y[static_cast<size_t>(m0 + 0) * N + n] = silu_f32(g0) * u0;
                Y[static_cast<size_t>(m0 + 1) * N + n] = silu_f32(g1) * u1;
                Y[static_cast<size_t>(m0 + 2) * N + n] = silu_f32(g2) * u2;
                Y[static_cast<size_t>(m0 + 3) * N + n] = silu_f32(g3) * u3;
            } else {
                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
                    __m256 ag2 = _mm256_setzero_ps(), ag3 = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        __m256 vwg = load8_e4m3_lut(wg + k, lut);
                        ag0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), vwg, ag0);
                        ag1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k), vwg, ag1);
                        ag2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k), vwg, ag2);
                        ag3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k), vwg, ag3);
                    }
                    float bg0 = hsum256_ps(ag0), bg1 = hsum256_ps(ag1);
                    float bg2 = hsum256_ps(ag2), bg3 = hsum256_ps(ag3);
                    for (; k < k1; ++k) {
                        const float fg = lut[wg[k]];
                        bg0 += x0[k] * fg; bg1 += x1[k] * fg; bg2 += x2[k] * fg; bg3 += x3[k] * fg;
                    }
                    const float scg = sg[b];
                    g0 += bg0 * scg; g1 += bg1 * scg; g2 += bg2 * scg; g3 += bg3 * scg;
                }
                Y[static_cast<size_t>(m0 + 0) * N + n] = g0;
                Y[static_cast<size_t>(m0 + 1) * N + n] = g1;
                Y[static_cast<size_t>(m0 + 2) * N + n] = g2;
                Y[static_cast<size_t>(m0 + 3) * N + n] = g3;
            }
        }

        // Tail rows (M % 4)
        for (int r = 0; r < m_rem; ++r) {
            const int m = n_m4 * 4 + r;
            const float* xm = X + static_cast<size_t>(m) * K;
            float g = 0.0f, u = 0.0f;
            if (do_swiglu) {
                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag = _mm256_setzero_ps(), au = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        __m256 vx = _mm256_loadu_ps(xm + k);
                        ag = _mm256_fmadd_ps(vx, load8_e4m3_lut(wg + k, lut), ag);
                        au = _mm256_fmadd_ps(vx, load8_e4m3_lut(wu + k, lut), au);
                    }
                    float bg = hsum256_ps(ag), bu = hsum256_ps(au);
                    for (; k < k1; ++k) {
                        bg += xm[k] * lut[wg[k]];
                        bu += xm[k] * lut[wu[k]];
                    }
                    g += bg * sg[b];
                    u += bu * su[b];
                }
                Y[static_cast<size_t>(m) * N + n] = silu_f32(g) * u;
            } else {
                for (int b = 0; b < nb; ++b) {
                    const int k0 = b * FP8_BLOCK_SIZE;
                    const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                    __m256 ag = _mm256_setzero_ps();
                    int k = k0;
                    for (; k + 8 <= k1; k += 8) {
                        ag = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), load8_e4m3_lut(wg + k, lut), ag);
                    }
                    float bg = hsum256_ps(ag);
                    for (; k < k1; ++k) bg += xm[k] * lut[wg[k]];
                    g += bg * sg[b];
                }
                Y[static_cast<size_t>(m) * N + n] = g;
            }
        }
    }
}

} // namespace northstar::kernels::v62
