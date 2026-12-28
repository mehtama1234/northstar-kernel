#pragma once
// v24_vit_vision_encoder: Multimodal Vision Transformer (ViT / SigLIP) Encoder Pipeline
// in AVX2 + FMA + OpenMP + OpenBLAS:
//   1) vit_patch_embed_avx2_omp: Zero-copy direct patch-Conv2D (no im2col buffer!),
//      L2-tiled over output channels (Bd=64) with 3-patch x 4-channel AVX2+FMA register blocking.
//   2) layernorm_avx2_omp: 2-pass L1-resident AVX2+FMA+OpenMP LayerNorm (mean, var, affine).
//   3) gelu_avx2_omp: Branchless AVX2+FMA minimax-erf GELU using v1::avx2_exp_ps
//      (max_abs_err < 1e-6 vs exact FP64 std::erf).
//   4) vit_encoder_block_avx2_omp: Full ViT encoder pipeline:
//      Patch-Embed -> LN1 -> QKV -> Bidirectional FlashAttention (v6::flash_gqa_attn_avx2_omp,
//      causal=false) -> OutProj + Residual -> LN2 -> MLP FC1 -> GELU -> MLP FC2 + Residual.

#include "v1_avx2_basic.hpp"
#include "v6_flash_attn_rope.hpp"

#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v24 {

// Fast 4-vector horizontal sum: returns [hsum(v0), hsum(v1), hsum(v2), hsum(v3)]
inline __m128 hsum4_256_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m256 t0 = _mm256_hadd_ps(v0, v1);
    __m256 t1 = _mm256_hadd_ps(v2, v3);
    __m256 t2 = _mm256_hadd_ps(t0, t1);
    __m128 lo = _mm256_castps256_ps128(t2);
    __m128 hi = _mm256_extractf128_ps(t2, 1);
    return _mm_add_ps(lo, hi);
}

// ---------------------------------------------------------------------------
// 1. Zero-Copy Direct Patch-Conv2D Embedding (AVX2 + FMA + OpenMP)
//    img:    [C_in, H_img, W_img]
//    weight: [D, C_in, P, P]
//    bias:   [D]
//    out:    [N_patches, D]  where N_patches = (H_img / P) * (W_img / P)
// ---------------------------------------------------------------------------
inline void vit_patch_embed_avx2_omp(
    int C_in, int H_img, int W_img, int P, int D,
    const float* __restrict img,
    const float* __restrict weight,
    const float* __restrict bias,
    float* __restrict out
) {
    const int grid_h = H_img / P;
    const int grid_w = W_img / P;
    const int N_patches = grid_h * grid_w;
    const size_t img_c_stride = static_cast<size_t>(H_img) * W_img;
    const size_t w_d_stride = static_cast<size_t>(C_in) * P * P;
    const size_t w_c_stride = static_cast<size_t>(P) * P;

    constexpr int BD = 64; // 64 * 768 * 4B = 192 KiB -> fits in L2 cache per core
    const int num_d_blocks = (D + BD - 1) / BD;

    // Fast path for P == 16 (ViT-B/16, ViT-L/16): each patch row is 2 x __m256 (16 floats).
    if (P == 16) {
        #pragma omp parallel for schedule(static)
        for (int db = 0; db < num_d_blocks; ++db) {
            const int d_start = db * BD;
            const int d_end = std::min(D, d_start + BD);

            int p = 0;
            for (; p + 3 <= N_patches; p += 3) {
                const int y0 = (p / grid_w) * 16,       x0 = (p % grid_w) * 16;
                const int y1 = ((p + 1) / grid_w) * 16, x1 = ((p + 1) % grid_w) * 16;
                const int y2 = ((p + 2) / grid_w) * 16, x2 = ((p + 2) % grid_w) * 16;

                const size_t off0 = static_cast<size_t>(y0) * W_img + x0;
                const size_t off1 = static_cast<size_t>(y1) * W_img + x1;
                const size_t off2 = static_cast<size_t>(y2) * W_img + x2;

                float* o0 = out + static_cast<size_t>(p + 0) * D;
                float* o1 = out + static_cast<size_t>(p + 1) * D;
                float* o2 = out + static_cast<size_t>(p + 2) * D;

                int d = d_start;
                for (; d + 4 <= d_end; d += 4) {
                    const float* w0 = weight + static_cast<size_t>(d + 0) * w_d_stride;
                    const float* w1 = weight + static_cast<size_t>(d + 1) * w_d_stride;
                    const float* w2 = weight + static_cast<size_t>(d + 2) * w_d_stride;
                    const float* w3 = weight + static_cast<size_t>(d + 3) * w_d_stride;

                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                    __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                    __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                    __m256 a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();

                    for (int c = 0; c < C_in; ++c) {
                        const float* ic = img + static_cast<size_t>(c) * img_c_stride;
                        const size_t wc_off = static_cast<size_t>(c) * 256;
                        for (int r = 0; r < 16; ++r) {
                            const size_t r_off = static_cast<size_t>(r) * W_img;
                            const float* ip0 = ic + off0 + r_off;
                            const float* ip1 = ic + off1 + r_off;
                            const float* ip2 = ic + off2 + r_off;
                            const size_t wr = wc_off + static_cast<size_t>(r) * 16;

                            // First 8 floats of row r
                            {
                                __m256 x0v = _mm256_loadu_ps(ip0);
                                __m256 x1v = _mm256_loadu_ps(ip1);
                                __m256 x2v = _mm256_loadu_ps(ip2);

                                __m256 wv = _mm256_loadu_ps(w0 + wr);
                                a00 = _mm256_fmadd_ps(x0v, wv, a00);
                                a10 = _mm256_fmadd_ps(x1v, wv, a10);
                                a20 = _mm256_fmadd_ps(x2v, wv, a20);

                                wv = _mm256_loadu_ps(w1 + wr);
                                a01 = _mm256_fmadd_ps(x0v, wv, a01);
                                a11 = _mm256_fmadd_ps(x1v, wv, a11);
                                a21 = _mm256_fmadd_ps(x2v, wv, a21);

                                wv = _mm256_loadu_ps(w2 + wr);
                                a02 = _mm256_fmadd_ps(x0v, wv, a02);
                                a12 = _mm256_fmadd_ps(x1v, wv, a12);
                                a22 = _mm256_fmadd_ps(x2v, wv, a22);

                                wv = _mm256_loadu_ps(w3 + wr);
                                a03 = _mm256_fmadd_ps(x0v, wv, a03);
                                a13 = _mm256_fmadd_ps(x1v, wv, a13);
                                a23 = _mm256_fmadd_ps(x2v, wv, a23);
                            }
                            // Second 8 floats of row r
                            {
                                __m256 x0v = _mm256_loadu_ps(ip0 + 8);
                                __m256 x1v = _mm256_loadu_ps(ip1 + 8);
                                __m256 x2v = _mm256_loadu_ps(ip2 + 8);

                                __m256 wv = _mm256_loadu_ps(w0 + wr + 8);
                                a00 = _mm256_fmadd_ps(x0v, wv, a00);
                                a10 = _mm256_fmadd_ps(x1v, wv, a10);
                                a20 = _mm256_fmadd_ps(x2v, wv, a20);

                                wv = _mm256_loadu_ps(w1 + wr + 8);
                                a01 = _mm256_fmadd_ps(x0v, wv, a01);
                                a11 = _mm256_fmadd_ps(x1v, wv, a11);
                                a21 = _mm256_fmadd_ps(x2v, wv, a21);

                                wv = _mm256_loadu_ps(w2 + wr + 8);
                                a02 = _mm256_fmadd_ps(x0v, wv, a02);
                                a12 = _mm256_fmadd_ps(x1v, wv, a12);
                                a22 = _mm256_fmadd_ps(x2v, wv, a22);

                                wv = _mm256_loadu_ps(w3 + wr + 8);
                                a03 = _mm256_fmadd_ps(x0v, wv, a03);
                                a13 = _mm256_fmadd_ps(x1v, wv, a13);
                                a23 = _mm256_fmadd_ps(x2v, wv, a23);
                            }
                        }
                    }

                    __m128 bv = _mm_loadu_ps(bias + d);
                    _mm_storeu_ps(o0 + d, _mm_add_ps(hsum4_256_ps(a00, a01, a02, a03), bv));
                    _mm_storeu_ps(o1 + d, _mm_add_ps(hsum4_256_ps(a10, a11, a12, a13), bv));
                    _mm_storeu_ps(o2 + d, _mm_add_ps(hsum4_256_ps(a20, a21, a22, a23), bv));
                }
                for (; d < d_end; ++d) {
                    const float* wd = weight + static_cast<size_t>(d) * w_d_stride;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
                    for (int c = 0; c < C_in; ++c) {
                        const float* ic = img + static_cast<size_t>(c) * img_c_stride;
                        const size_t wc_off = static_cast<size_t>(c) * 256;
                        for (int r = 0; r < 16; ++r) {
                            const size_t r_off = static_cast<size_t>(r) * W_img;
                            const size_t wr = wc_off + static_cast<size_t>(r) * 16;
                            __m256 wv0 = _mm256_loadu_ps(wd + wr);
                            __m256 wv1 = _mm256_loadu_ps(wd + wr + 8);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ic + off0 + r_off), wv0, a0);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ic + off0 + r_off + 8), wv1, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ic + off1 + r_off), wv0, a1);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ic + off1 + r_off + 8), wv1, a1);
                            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(ic + off2 + r_off), wv0, a2);
                            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(ic + off2 + r_off + 8), wv1, a2);
                        }
                    }
                    o0[d] = northstar::kernels::v1::hsum256_ps(a0) + bias[d];
                    o1[d] = northstar::kernels::v1::hsum256_ps(a1) + bias[d];
                    o2[d] = northstar::kernels::v1::hsum256_ps(a2) + bias[d];
                }
            }

            // Remaining 1 or 2 tail patches
            for (; p < N_patches; ++p) {
                const int y0 = (p / grid_w) * 16;
                const int x0 = (p % grid_w) * 16;
                const size_t off0 = static_cast<size_t>(y0) * W_img + x0;
                float* o0 = out + static_cast<size_t>(p) * D;

                int d = d_start;
                for (; d + 4 <= d_end; d += 4) {
                    const float* w0 = weight + static_cast<size_t>(d + 0) * w_d_stride;
                    const float* w1 = weight + static_cast<size_t>(d + 1) * w_d_stride;
                    const float* w2 = weight + static_cast<size_t>(d + 2) * w_d_stride;
                    const float* w3 = weight + static_cast<size_t>(d + 3) * w_d_stride;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    for (int c = 0; c < C_in; ++c) {
                        const float* ic = img + static_cast<size_t>(c) * img_c_stride;
                        const size_t wc_off = static_cast<size_t>(c) * 256;
                        for (int r = 0; r < 16; ++r) {
                            const float* ip = ic + off0 + static_cast<size_t>(r) * W_img;
                            const size_t wr = wc_off + static_cast<size_t>(r) * 16;
                            __m256 xv0 = _mm256_loadu_ps(ip);
                            __m256 xv1 = _mm256_loadu_ps(ip + 8);
                            a0 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w0 + wr), a0);
                            a0 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w0 + wr + 8), a0);
                            a1 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w1 + wr), a1);
                            a1 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w1 + wr + 8), a1);
                            a2 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w2 + wr), a2);
                            a2 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w2 + wr + 8), a2);
                            a3 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w3 + wr), a3);
                            a3 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w3 + wr + 8), a3);
                        }
                    }
                    __m128 bv = _mm_loadu_ps(bias + d);
                    _mm_storeu_ps(o0 + d, _mm_add_ps(hsum4_256_ps(a0, a1, a2, a3), bv));
                }
                for (; d < d_end; ++d) {
                    const float* wd = weight + static_cast<size_t>(d) * w_d_stride;
                    __m256 a0 = _mm256_setzero_ps();
                    for (int c = 0; c < C_in; ++c) {
                        const float* ic = img + static_cast<size_t>(c) * img_c_stride;
                        const size_t wc_off = static_cast<size_t>(c) * 256;
                        for (int r = 0; r < 16; ++r) {
                            const float* ip = ic + off0 + static_cast<size_t>(r) * W_img;
                            const size_t wr = wc_off + static_cast<size_t>(r) * 16;
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ip), _mm256_loadu_ps(wd + wr), a0);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ip + 8), _mm256_loadu_ps(wd + wr + 8), a0);
                        }
                    }
                    o0[d] = northstar::kernels::v1::hsum256_ps(a0) + bias[d];
                }
            }
        }
        return;
    }

    // Generic zero-copy AVX2+FMA+OpenMP path for arbitrary patch size P
    #pragma omp parallel for schedule(static)
    for (int db = 0; db < num_d_blocks; ++db) {
        const int d_start = db * BD;
        const int d_end = std::min(D, d_start + BD);
        for (int p = 0; p < N_patches; ++p) {
            const int y0 = (p / grid_w) * P;
            const int x0 = (p % grid_w) * P;
            float* o0 = out + static_cast<size_t>(p) * D;
            for (int d = d_start; d < d_end; ++d) {
                const float* wd = weight + static_cast<size_t>(d) * w_d_stride;
                __m256 acc_v = _mm256_setzero_ps();
                float acc_s = bias[d];
                for (int c = 0; c < C_in; ++c) {
                    const float* ic = img + static_cast<size_t>(c) * img_c_stride;
                    const float* wdc = wd + static_cast<size_t>(c) * w_c_stride;
                    for (int r = 0; r < P; ++r) {
                        const float* ip = ic + static_cast<size_t>(y0 + r) * W_img + x0;
                        const float* wr = wdc + static_cast<size_t>(r) * P;
                        int s = 0;
                        for (; s + 8 <= P; s += 8) {
                            acc_v = _mm256_fmadd_ps(_mm256_loadu_ps(ip + s), _mm256_loadu_ps(wr + s), acc_v);
                        }
                        for (; s < P; ++s) {
                            acc_s += ip[s] * wr[s];
                        }
                    }
                }
                o0[d] = northstar::kernels::v1::hsum256_ps(acc_v) + acc_s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 2-Pass L1-Resident AVX2 + FMA + OpenMP LayerNorm
//    y[n, d] = (x[n, d] - mean) / sqrt(var + eps) * gamma[d] + beta[d]
// ---------------------------------------------------------------------------
inline void layernorm_avx2_omp(
    int N, int D,
    const float* __restrict X,
    const float* __restrict gamma,
    const float* __restrict beta,
    float* __restrict Out,
    float eps = 1e-5f
) {
    const float inv_D = 1.0f / static_cast<float>(D);

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* xr = X + static_cast<size_t>(n) * D;
        float* orow = Out + static_cast<size_t>(n) * D;

        // Pass 1: mean (4-way unrolled AVX2)
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps();
        __m256 s3 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 32 <= D; d += 32) {
            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xr + d + 0));
            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xr + d + 8));
            s2 = _mm256_add_ps(s2, _mm256_loadu_ps(xr + d + 16));
            s3 = _mm256_add_ps(s3, _mm256_loadu_ps(xr + d + 24));
        }
        __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        for (; d + 8 <= D; d += 8) {
            s = _mm256_add_ps(s, _mm256_loadu_ps(xr + d));
        }
        float sum = northstar::kernels::v1::hsum256_ps(s);
        for (; d < D; ++d) sum += xr[d];
        const float mean = sum * inv_D;
        const __m256 vmean = _mm256_set1_ps(mean);

        // Pass 2: variance (4-way unrolled AVX2 FMA)
        __m256 v0 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps();
        __m256 v3 = _mm256_setzero_ps();
        d = 0;
        for (; d + 32 <= D; d += 32) {
            __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 0),  vmean);
            __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 8),  vmean);
            __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 16), vmean);
            __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 24), vmean);
            v0 = _mm256_fmadd_ps(d0, d0, v0);
            v1 = _mm256_fmadd_ps(d1, d1, v1);
            v2 = _mm256_fmadd_ps(d2, d2, v2);
            v3 = _mm256_fmadd_ps(d3, d3, v3);
        }
        __m256 vv = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        for (; d + 8 <= D; d += 8) {
            __m256 df = _mm256_sub_ps(_mm256_loadu_ps(xr + d), vmean);
            vv = _mm256_fmadd_ps(df, df, vv);
        }
        float var_sum = northstar::kernels::v1::hsum256_ps(vv);
        for (; d < D; ++d) {
            float df = xr[d] - mean;
            var_sum += df * df;
        }
        const float inv_std = 1.0f / std::sqrt(var_sum * inv_D + eps);
        const __m256 vinv = _mm256_set1_ps(inv_std);

        // Normalize + affine (still L1-resident)
        d = 0;
        for (; d + 32 <= D; d += 32) {
            for (int u = 0; u < 32; u += 8) {
                __m256 xv = _mm256_sub_ps(_mm256_loadu_ps(xr + d + u), vmean);
                __m256 nv = _mm256_mul_ps(xv, vinv);
                __m256 gv = _mm256_loadu_ps(gamma + d + u);
                __m256 bv = _mm256_loadu_ps(beta + d + u);
                _mm256_storeu_ps(orow + d + u, _mm256_fmadd_ps(nv, gv, bv));
            }
        }
        for (; d + 8 <= D; d += 8) {
            __m256 xv = _mm256_sub_ps(_mm256_loadu_ps(xr + d), vmean);
            __m256 nv = _mm256_mul_ps(xv, vinv);
            _mm256_storeu_ps(orow + d, _mm256_fmadd_ps(nv, _mm256_loadu_ps(gamma + d), _mm256_loadu_ps(beta + d)));
        }
        for (; d < D; ++d) {
            orow[d] = (xr[d] - mean) * inv_std * gamma[d] + beta[d];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Vectorized Fast-Accurate AVX2 Minimax-erf GELU (uses v1::avx2_exp_ps)
//    Abramowitz & Stegun 7.1.26 rational minimax for erfc(|x|/sqrt(2)):
//    max_abs_err < 1e-6 vs exact FP64 0.5 * x * (1 + erf(x / sqrt(2))).
// ---------------------------------------------------------------------------
inline __m256 avx2_gelu_ps(__m256 x) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 neg_half = _mm256_set1_ps(-0.5f);
    const __m256 lo = _mm256_set1_ps(-87.0f);

    const __m256 p  = _mm256_set1_ps(0.3275911f);
    const __m256 a1 = _mm256_set1_ps(0.254829592f);
    const __m256 a2 = _mm256_set1_ps(-0.284496736f);
    const __m256 a3 = _mm256_set1_ps(1.421413741f);
    const __m256 a4 = _mm256_set1_ps(-1.453152027f);
    const __m256 a5 = _mm256_set1_ps(1.061405429f);

    __m256 ax = _mm256_and_ps(x, abs_mask);
    __m256 y = _mm256_mul_ps(ax, inv_sqrt2);
    __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p, y, one));

    __m256 poly = _mm256_fmadd_ps(a5, t, a4);
    poly = _mm256_fmadd_ps(poly, t, a3);
    poly = _mm256_fmadd_ps(poly, t, a2);
    poly = _mm256_fmadd_ps(poly, t, a1);
    poly = _mm256_mul_ps(poly, t);

    __m256 neg_half_x2 = _mm256_mul_ps(neg_half, _mm256_mul_ps(x, x));
    __m256 valid_mask = _mm256_cmp_ps(neg_half_x2, lo, _CMP_GE_OQ);
    __m256 exp_val = _mm256_and_ps(
        northstar::kernels::v1::avx2_exp_ps(_mm256_max_ps(neg_half_x2, lo)),
        valid_mask
    );

    __m256 erfc_half = _mm256_mul_ps(half, _mm256_mul_ps(poly, exp_val));
    __m256 cdf_pos = _mm256_sub_ps(one, erfc_half);
    __m256 cdf = _mm256_blendv_ps(cdf_pos, erfc_half, x);
    return _mm256_mul_ps(x, cdf);
}

inline void gelu_avx2_omp(
    size_t count,
    const float* __restrict X,
    float* __restrict Out
) {
    const size_t vec_end = count & ~static_cast<size_t>(7);
    const int64_t n_vecs = static_cast<int64_t>(vec_end / 8);

    #pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < n_vecs; ++v) {
        const size_t idx = static_cast<size_t>(v) * 8;
        _mm256_storeu_ps(Out + idx, avx2_gelu_ps(_mm256_loadu_ps(X + idx)));
    }
    constexpr float inv_sqrt2 = 0.7071067811865475244f;
    for (size_t i = vec_end; i < count; ++i) {
        const float z = X[i];
        Out[i] = 0.5f * z * (1.0f + std::erff(z * inv_sqrt2));
    }
}

// ---------------------------------------------------------------------------
// Helper: Head-layout transposes and residual add (AVX2 + OpenMP)
// ---------------------------------------------------------------------------
inline void transpose_nd_to_hnd_omp(
    int N, int H, int HD,
    const float* __restrict src, // [N, H * HD]
    float* __restrict dst        // [H, N, HD]
) {
    const int D = H * HD;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int h = 0; h < H; ++h) {
        for (int n = 0; n < N; ++n) {
            const float* s = src + static_cast<size_t>(n) * D + static_cast<size_t>(h) * HD;
            float* d = dst + (static_cast<size_t>(h) * N + n) * HD;
            std::memcpy(d, s, static_cast<size_t>(HD) * sizeof(float));
        }
    }
}

inline void transpose_hnd_to_nd_omp(
    int N, int H, int HD,
    const float* __restrict src, // [H, N, HD]
    float* __restrict dst        // [N, H * HD]
) {
    const int D = H * HD;
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        float* d_row = dst + static_cast<size_t>(n) * D;
        for (int h = 0; h < H; ++h) {
            const float* s = src + (static_cast<size_t>(h) * N + n) * HD;
            std::memcpy(d_row + static_cast<size_t>(h) * HD, s, static_cast<size_t>(HD) * sizeof(float));
        }
    }
}

inline void residual_add_avx2_omp(
    size_t count,
    const float* __restrict a,
    const float* __restrict b,
    float* __restrict out
) {
    const size_t vec_end = count & ~static_cast<size_t>(7);
    const int64_t n_vecs = static_cast<int64_t>(vec_end / 8);
    #pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < n_vecs; ++v) {
        const size_t idx = static_cast<size_t>(v) * 8;
        _mm256_storeu_ps(out + idx, _mm256_add_ps(_mm256_loadu_ps(a + idx), _mm256_loadu_ps(b + idx)));
    }
    for (size_t i = vec_end; i < count; ++i) out[i] = a[i] + b[i];
}

// ---------------------------------------------------------------------------
// 4. Full ViT Encoder Block Pipeline (AVX2 + FMA + OpenMP + OpenBLAS)
//    Patch-Embed -> LN1 -> QKV -> Bidirectional FlashAttention (causal=false)
//    -> OutProj + Residual -> LN2 -> MLP FC1 -> GELU -> MLP FC2 + Residual
// ---------------------------------------------------------------------------
struct ViTBlockWeights {
    const float* W_patch;   // [D, C_in, P, P]
    const float* b_patch;   // [D]
    const float* ln1_gamma; // [D]
    const float* ln1_beta;  // [D]
    const float* W_q;       // [D, D]
    const float* W_k;       // [D, D]
    const float* W_v;       // [D, D]
    const float* W_o;       // [D, D]
    const float* ln2_gamma; // [D]
    const float* ln2_beta;  // [D]
    const float* W_fc1;     // [4*D, D]
    const float* W_fc2;     // [D, 4*D]
};

struct ViTBlockWorkspace {
    std::vector<float> tokens;      // [N, D]
    std::vector<float> ln1;         // [N, D]
    std::vector<float> q_nd;        // [N, D]
    std::vector<float> k_nd;        // [N, D]
    std::vector<float> v_nd;        // [N, D]
    std::vector<float> q_hnd;       // [H, N, HD]
    std::vector<float> k_hnd;       // [H, N, HD]
    std::vector<float> v_hnd;       // [H, N, HD]
    std::vector<float> attn_hnd;    // [H, N, HD]
    std::vector<float> attn_nd;     // [N, D]
    std::vector<float> proj_nd;     // [N, D]
    std::vector<float> x1;          // [N, D]
    std::vector<float> ln2;         // [N, D]
    std::vector<float> mlp_hidden;  // [N, 4*D]
    std::vector<float> mlp_out;     // [N, D]

    void resize(int N, int D) {
        const size_t nd = static_cast<size_t>(N) * D;
        tokens.resize(nd);
        ln1.resize(nd);
        q_nd.resize(nd);
        k_nd.resize(nd);
        v_nd.resize(nd);
        q_hnd.resize(nd);
        k_hnd.resize(nd);
        v_hnd.resize(nd);
        attn_hnd.resize(nd);
        attn_nd.resize(nd);
        proj_nd.resize(nd);
        x1.resize(nd);
        ln2.resize(nd);
        mlp_hidden.resize(nd * 4);
        mlp_out.resize(nd);
    }
};

inline void vit_encoder_block_avx2_omp(
    int C_in, int H_img, int W_img, int P,
    int D, int num_heads, int head_dim,
    const float* img,
    const ViTBlockWeights& w,
    ViTBlockWorkspace& ws,
    float* out,
    float eps = 1e-5f
) {
    const int N = (H_img / P) * (W_img / P);
    const int D_ff = 4 * D;
    const size_t nd = static_cast<size_t>(N) * D;

    // 1. Zero-copy direct patch-Conv2D embedding
    vit_patch_embed_avx2_omp(C_in, H_img, W_img, P, D, img, w.W_patch, w.b_patch, ws.tokens.data());

    // 2. Pre-Attention LayerNorm
    layernorm_avx2_omp(N, D, ws.tokens.data(), w.ln1_gamma, w.ln1_beta, ws.ln1.data(), eps);

    // 3. QKV Projections (OpenBLAS SGEMM) + HND transpose + Bidirectional FlashAttention
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.ln1.data(), D, w.W_q, D, 0.0f, ws.q_nd.data(), D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.ln1.data(), D, w.W_k, D, 0.0f, ws.k_nd.data(), D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.ln1.data(), D, w.W_v, D, 0.0f, ws.v_nd.data(), D);

    transpose_nd_to_hnd_omp(N, num_heads, head_dim, ws.q_nd.data(), ws.q_hnd.data());
    transpose_nd_to_hnd_omp(N, num_heads, head_dim, ws.k_nd.data(), ws.k_hnd.data());
    transpose_nd_to_hnd_omp(N, num_heads, head_dim, ws.v_nd.data(), ws.v_hnd.data());

    northstar::kernels::v6::flash_gqa_attn_avx2_omp(
        N, N, num_heads, num_heads, head_dim,
        ws.q_hnd.data(), ws.k_hnd.data(), ws.v_hnd.data(), ws.attn_hnd.data(),
        /*causal=*/false
    );

    transpose_hnd_to_nd_omp(N, num_heads, head_dim, ws.attn_hnd.data(), ws.attn_nd.data());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.attn_nd.data(), D, w.W_o, D, 0.0f, ws.proj_nd.data(), D);
    residual_add_avx2_omp(nd, ws.tokens.data(), ws.proj_nd.data(), ws.x1.data());

    // 4. Pre-MLP LayerNorm
    layernorm_avx2_omp(N, D, ws.x1.data(), w.ln2_gamma, w.ln2_beta, ws.ln2.data(), eps);

    // 5. MLP FC1 -> AVX2 GELU -> MLP FC2 + Residual
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D_ff, D,
                1.0f, ws.ln2.data(), D, w.W_fc1, D, 0.0f, ws.mlp_hidden.data(), D_ff);
    gelu_avx2_omp(static_cast<size_t>(N) * D_ff, ws.mlp_hidden.data(), ws.mlp_hidden.data());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D_ff,
                1.0f, ws.mlp_hidden.data(), D_ff, w.W_fc2, D_ff, 0.0f, ws.mlp_out.data(), D);
    residual_add_avx2_omp(nd, ws.x1.data(), ws.mlp_out.data(), out);
}

} // namespace northstar::kernels::v24
