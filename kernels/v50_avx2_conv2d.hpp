#pragma once
// NorthStar-Kernel v50 — AVX2+FMA+OpenMP Direct 3x3 Conv2D & Depthwise-Separable Block
// (MobileNetV2 / ConvNeXt Core Primitive: im2col-Free Direct NHWC 3x3 Depthwise Conv2D
//  + Fused 1x1 Pointwise Conv2D + BatchNorm + ReLU6)
//
// Key optimizations:
//   - Completely `im2col`-free direct NHWC 3x3 depthwise convolution with branchless
//     interior 9-tap unrolled AVX2+FMA (`_mm256_fmadd_ps`) and safe boundary clamping.
//   - Pre-packed 1x1 Pointwise Conv2D weights (`[C_out/16, C_in, 16]`) driving a
//     4-pixel x 16-channel (8 YMM accumulator) register-blocked AVX2+FMA micro-kernel
//     with in-register fused BatchNorm (`scale * x + shift`) and ReLU6 (`clamp[0, 6]`).
//   - Row-fused L1d-resident Depthwise-Separable execution: each OpenMP thread computes
//     one output row of DW 3x3 + BN1 + ReLU6 into a tiny L1d-resident scratch row
//     (`W_out * C_in * 4B` ~ 14 KB) and immediately feeds it into PW 1x1 + BN2 + ReLU6,
//     eliminating intermediate feature-map DRAM reads/writes completely.
//   - Supports arbitrary odd H, W, C_in, C_out (non-multiples of 8/16), stride 1 & 2,
//     with zero out-of-bounds reads under ASan/UBSan.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v50 {

struct BatchNormFolded {
    std::vector<float> scale; // gamma / sqrt(var + eps)
    std::vector<float> shift; // beta - mean * scale
};

inline BatchNormFolded fold_batchnorm(
    int C,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    float eps = 1e-5f
) {
    BatchNormFolded bn;
    bn.scale.resize(static_cast<size_t>(C));
    bn.shift.resize(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) {
        const double inv_std = 1.0 / std::sqrt(static_cast<double>(var[c]) + static_cast<double>(eps));
        const double s = static_cast<double>(gamma[c]) * inv_std;
        const double b = static_cast<double>(beta[c]) - static_cast<double>(mean[c]) * s;
        bn.scale[static_cast<size_t>(c)] = static_cast<float>(s);
        bn.shift[static_cast<size_t>(c)] = static_cast<float>(b);
    }
    return bn;
}

// Pre-packed 1x1 Pointwise weights from row-major W [C_out, C_in]:
//   - panels16: (C_out / 16) panels, each [C_in, 16]
//   - panel8:   if (C_out % 16) >= 8, one panel [C_in, 8]
//   - tail:     remaining (C_out % 8) rows stored as [tail_c, C_in]
struct PointwiseWeightsPacked {
    int C_in = 0;
    int C_out = 0;
    int n_panels16 = 0;
    bool has_panel8 = false;
    int tail_c = 0;
    std::vector<float> panels16;
    std::vector<float> panel8;
    std::vector<float> tail;
};

inline PointwiseWeightsPacked pack_pointwise_weights(int C_out, int C_in, const float* W_rowmajor) {
    PointwiseWeightsPacked pw;
    pw.C_in = C_in;
    pw.C_out = C_out;
    pw.n_panels16 = C_out / 16;
    const int rem16 = C_out - pw.n_panels16 * 16;
    pw.has_panel8 = (rem16 >= 8);
    pw.tail_c = rem16 - (pw.has_panel8 ? 8 : 0);

    pw.panels16.resize(static_cast<size_t>(pw.n_panels16) * static_cast<size_t>(C_in) * 16);
    for (int p = 0; p < pw.n_panels16; ++p) {
        const int oc_base = p * 16;
        float* dst = pw.panels16.data() + static_cast<size_t>(p) * static_cast<size_t>(C_in) * 16;
        for (int ic = 0; ic < C_in; ++ic) {
            float* d = dst + static_cast<size_t>(ic) * 16;
            for (int k = 0; k < 16; ++k) {
                d[k] = W_rowmajor[static_cast<size_t>(oc_base + k) * static_cast<size_t>(C_in) + ic];
            }
        }
    }

    if (pw.has_panel8) {
        const int oc_base = pw.n_panels16 * 16;
        pw.panel8.resize(static_cast<size_t>(C_in) * 8);
        for (int ic = 0; ic < C_in; ++ic) {
            float* d = pw.panel8.data() + static_cast<size_t>(ic) * 8;
            for (int k = 0; k < 8; ++k) {
                d[k] = W_rowmajor[static_cast<size_t>(oc_base + k) * static_cast<size_t>(C_in) + ic];
            }
        }
    }

    if (pw.tail_c > 0) {
        const int oc_base = pw.n_panels16 * 16 + (pw.has_panel8 ? 8 : 0);
        pw.tail.resize(static_cast<size_t>(pw.tail_c) * static_cast<size_t>(C_in));
        for (int k = 0; k < pw.tail_c; ++k) {
            std::memcpy(
                pw.tail.data() + static_cast<size_t>(k) * static_cast<size_t>(C_in),
                W_rowmajor + static_cast<size_t>(oc_base + k) * static_cast<size_t>(C_in),
                static_cast<size_t>(C_in) * sizeof(float)
            );
        }
    }
    return pw;
}

inline int conv_out_dim(int in_dim, int kernel_size, int stride, int pad) {
    return (in_dim + 2 * pad - kernel_size) / stride + 1;
}

// ============================================================================
// Exact FP64 Reference Oracles (NHWC)
// ============================================================================

inline void ref_dw3x3_conv2d_nhwc_fp64(
    int H_in, int W_in, int C_in, int stride, int pad,
    const float* X,          // [H_in, W_in, C_in]
    const float* W_dw,       // [3, 3, C_in]
    const float* bn_scale,   // [C_in] (optional, nullptr = 1.0)
    const float* bn_shift,   // [C_in] (optional, nullptr = 0.0)
    bool apply_relu6,
    float* Y                 // [H_out, W_out, C_in]
) {
    const int H_out = conv_out_dim(H_in, 3, stride, pad);
    const int W_out = conv_out_dim(W_in, 3, stride, pad);

    for (int oh = 0; oh < H_out; ++oh) {
        const int ih_base = oh * stride - pad;
        for (int ow = 0; ow < W_out; ++ow) {
            const int iw_base = ow * stride - pad;
            float* y_ptr = Y + (static_cast<size_t>(oh) * W_out + ow) * C_in;
            for (int c = 0; c < C_in; ++c) {
                double acc = 0.0;
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = ih_base + kh;
                    if (ih < 0 || ih >= H_in) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = iw_base + kw;
                        if (iw < 0 || iw >= W_in) continue;
                        const double xv = static_cast<double>(
                            X[(static_cast<size_t>(ih) * W_in + iw) * C_in + c]
                        );
                        const double wv = static_cast<double>(
                            W_dw[(static_cast<size_t>(kh) * 3 + kw) * C_in + c]
                        );
                        acc += xv * wv;
                    }
                }
                if (bn_scale) acc *= static_cast<double>(bn_scale[c]);
                if (bn_shift) acc += static_cast<double>(bn_shift[c]);
                if (apply_relu6) {
                    if (acc < 0.0) acc = 0.0;
                    if (acc > 6.0) acc = 6.0;
                }
                y_ptr[c] = static_cast<float>(acc);
            }
        }
    }
}

inline void ref_pw1x1_conv2d_nhwc_fp64(
    int M, int C_in, int C_out,
    const float* X,          // [M, C_in]
    const float* W_pw,       // [C_out, C_in]
    const float* bn_scale,   // [C_out] (optional)
    const float* bn_shift,   // [C_out] (optional)
    bool apply_relu6,
    float* Y                 // [M, C_out]
) {
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * C_in;
        float* y_row = Y + static_cast<size_t>(m) * C_out;
        for (int oc = 0; oc < C_out; ++oc) {
            const float* w_row = W_pw + static_cast<size_t>(oc) * C_in;
            double acc = 0.0;
            for (int ic = 0; ic < C_in; ++ic) {
                acc += static_cast<double>(x_row[ic]) * static_cast<double>(w_row[ic]);
            }
            if (bn_scale) acc *= static_cast<double>(bn_scale[oc]);
            if (bn_shift) acc += static_cast<double>(bn_shift[oc]);
            if (apply_relu6) {
                if (acc < 0.0) acc = 0.0;
                if (acc > 6.0) acc = 6.0;
            }
            y_row[oc] = static_cast<float>(acc);
        }
    }
}

inline void ref_depthwise_separable_block_nhwc_fp64(
    int H_in, int W_in, int C_in, int C_out, int stride, int pad,
    const float* X,
    const float* W_dw,
    const float* dw_bn_scale, const float* dw_bn_shift,
    const float* W_pw,
    const float* pw_bn_scale, const float* pw_bn_shift,
    bool apply_relu6,
    float* Y
) {
    const int H_out = conv_out_dim(H_in, 3, stride, pad);
    const int W_out = conv_out_dim(W_in, 3, stride, pad);
    std::vector<float> mid(static_cast<size_t>(H_out) * W_out * C_in, 0.0f);
    ref_dw3x3_conv2d_nhwc_fp64(
        H_in, W_in, C_in, stride, pad, X, W_dw, dw_bn_scale, dw_bn_shift, apply_relu6, mid.data()
    );
    ref_pw1x1_conv2d_nhwc_fp64(
        H_out * W_out, C_in, C_out, mid.data(), W_pw, pw_bn_scale, pw_bn_shift, apply_relu6, Y
    );
}

// ============================================================================
// Clean Scalar FP32 Baseline (NHWC Depthwise-Separable Block)
// ============================================================================

inline void scalar_depthwise_separable_block_nhwc_fp32(
    int H_in, int W_in, int C_in, int C_out, int stride, int pad,
    const float* X,
    const float* W_dw,
    const float* dw_bn_scale, const float* dw_bn_shift,
    const float* W_pw,
    const float* pw_bn_scale, const float* pw_bn_shift,
    bool apply_relu6,
    float* Y
) {
    const int H_out = conv_out_dim(H_in, 3, stride, pad);
    const int W_out = conv_out_dim(W_in, 3, stride, pad);
    std::vector<float> mid(static_cast<size_t>(H_out) * W_out * C_in, 0.0f);

    // Stage 1: Scalar 3x3 Depthwise + BN + ReLU6
    for (int oh = 0; oh < H_out; ++oh) {
        const int ih_base = oh * stride - pad;
        for (int ow = 0; ow < W_out; ++ow) {
            const int iw_base = ow * stride - pad;
            float* m_ptr = mid.data() + (static_cast<size_t>(oh) * W_out + ow) * C_in;
            for (int c = 0; c < C_in; ++c) {
                float acc = 0.0f;
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = ih_base + kh;
                    if (ih < 0 || ih >= H_in) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = iw_base + kw;
                        if (iw < 0 || iw >= W_in) continue;
                        acc += X[(static_cast<size_t>(ih) * W_in + iw) * C_in + c]
                             * W_dw[(static_cast<size_t>(kh) * 3 + kw) * C_in + c];
                    }
                }
                if (dw_bn_scale) acc *= dw_bn_scale[c];
                if (dw_bn_shift) acc += dw_bn_shift[c];
                if (apply_relu6) {
                    acc = std::min(std::max(acc, 0.0f), 6.0f);
                }
                m_ptr[c] = acc;
            }
        }
    }

    // Stage 2: Scalar 1x1 Pointwise + BN + ReLU6
    const int M = H_out * W_out;
    for (int m = 0; m < M; ++m) {
        const float* x_row = mid.data() + static_cast<size_t>(m) * C_in;
        float* y_row = Y + static_cast<size_t>(m) * C_out;
        for (int oc = 0; oc < C_out; ++oc) {
            const float* w_row = W_pw + static_cast<size_t>(oc) * C_in;
            float acc = 0.0f;
            for (int ic = 0; ic < C_in; ++ic) {
                acc += x_row[ic] * w_row[ic];
            }
            if (pw_bn_scale) acc *= pw_bn_scale[oc];
            if (pw_bn_shift) acc += pw_bn_shift[oc];
            if (apply_relu6) {
                acc = std::min(std::max(acc, 0.0f), 6.0f);
            }
            y_row[oc] = acc;
        }
    }
}

// ============================================================================
// AVX2+FMA Direct 3x3 Depthwise Row Kernel (im2col-Free, Branchless Interior)
// ============================================================================

inline void dw3x3_row_nhwc_avx2(
    int oh,
    int H_in, int W_in, int W_out, int C_in, int stride, int pad,
    const float* __restrict__ X,
    const float* __restrict__ W_dw,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    bool apply_relu6,
    float* __restrict__ y_row
) {
    const int ih_base = oh * stride - pad;
    const size_t row_stride = static_cast<size_t>(W_in) * static_cast<size_t>(C_in);
    const size_t Cs = static_cast<size_t>(C_in);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_six  = _mm256_set1_ps(6.0f);

    const float* k00 = W_dw + 0 * Cs;
    const float* k01 = W_dw + 1 * Cs;
    const float* k02 = W_dw + 2 * Cs;
    const float* k10 = W_dw + 3 * Cs;
    const float* k11 = W_dw + 4 * Cs;
    const float* k12 = W_dw + 5 * Cs;
    const float* k20 = W_dw + 6 * Cs;
    const float* k21 = W_dw + 7 * Cs;
    const float* k22 = W_dw + 8 * Cs;

    const bool h_interior = (ih_base >= 0 && ih_base + 2 < H_in);

    for (int ow = 0; ow < W_out; ++ow) {
        const int iw_base = ow * stride - pad;
        float* dst = y_row + static_cast<size_t>(ow) * Cs;
        const bool interior = h_interior && (iw_base >= 0 && iw_base + 2 < W_in);

        if (interior) {
            const float* r0 = X + static_cast<size_t>(ih_base + 0) * row_stride + static_cast<size_t>(iw_base) * Cs;
            const float* r1 = X + static_cast<size_t>(ih_base + 1) * row_stride + static_cast<size_t>(iw_base) * Cs;
            const float* r2 = X + static_cast<size_t>(ih_base + 2) * row_stride + static_cast<size_t>(iw_base) * Cs;

            int c = 0;
            // 2x-unrolled AVX2 (16 channels at a time)
            for (; c + 16 <= C_in; c += 16) {
                __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(r0 + c),          _mm256_loadu_ps(k00 + c));
                __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(r0 + c + 8),      _mm256_loadu_ps(k00 + c + 8));

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + Cs + c),          _mm256_loadu_ps(k01 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + Cs + c + 8),      _mm256_loadu_ps(k01 + c + 8), a1);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + 2 * Cs + c),      _mm256_loadu_ps(k02 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + 2 * Cs + c + 8),  _mm256_loadu_ps(k02 + c + 8), a1);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c),               _mm256_loadu_ps(k10 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 8),           _mm256_loadu_ps(k10 + c + 8), a1);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + Cs + c),          _mm256_loadu_ps(k11 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + Cs + c + 8),      _mm256_loadu_ps(k11 + c + 8), a1);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + 2 * Cs + c),      _mm256_loadu_ps(k12 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + 2 * Cs + c + 8),  _mm256_loadu_ps(k12 + c + 8), a1);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c),               _mm256_loadu_ps(k20 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 8),           _mm256_loadu_ps(k20 + c + 8), a1);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + Cs + c),          _mm256_loadu_ps(k21 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + Cs + c + 8),      _mm256_loadu_ps(k21 + c + 8), a1);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + 2 * Cs + c),      _mm256_loadu_ps(k22 + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + 2 * Cs + c + 8),  _mm256_loadu_ps(k22 + c + 8), a1);

                if (bn_scale && bn_shift) {
                    a0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(bn_scale + c),     _mm256_loadu_ps(bn_shift + c));
                    a1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(bn_scale + c + 8), _mm256_loadu_ps(bn_shift + c + 8));
                } else {
                    if (bn_scale) {
                        a0 = _mm256_mul_ps(a0, _mm256_loadu_ps(bn_scale + c));
                        a1 = _mm256_mul_ps(a1, _mm256_loadu_ps(bn_scale + c + 8));
                    }
                    if (bn_shift) {
                        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(bn_shift + c));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(bn_shift + c + 8));
                    }
                }
                if (apply_relu6) {
                    a0 = _mm256_min_ps(_mm256_max_ps(a0, v_zero), v_six);
                    a1 = _mm256_min_ps(_mm256_max_ps(a1, v_zero), v_six);
                }
                _mm256_storeu_ps(dst + c,     a0);
                _mm256_storeu_ps(dst + c + 8, a1);
            }

            // 1x AVX2 (8 channels)
            for (; c + 8 <= C_in; c += 8) {
                __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(r0 + c),         _mm256_loadu_ps(k00 + c));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + Cs + c),         _mm256_loadu_ps(k01 + c), a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + 2 * Cs + c),     _mm256_loadu_ps(k02 + c), a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c),              _mm256_loadu_ps(k10 + c), a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + Cs + c),         _mm256_loadu_ps(k11 + c), a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + 2 * Cs + c),     _mm256_loadu_ps(k12 + c), a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c),              _mm256_loadu_ps(k20 + c), a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + Cs + c),         _mm256_loadu_ps(k21 + c), a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + 2 * Cs + c),     _mm256_loadu_ps(k22 + c), a0);
                if (bn_scale && bn_shift) {
                    a0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(bn_scale + c), _mm256_loadu_ps(bn_shift + c));
                } else {
                    if (bn_scale) a0 = _mm256_mul_ps(a0, _mm256_loadu_ps(bn_scale + c));
                    if (bn_shift) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(bn_shift + c));
                }
                if (apply_relu6) {
                    a0 = _mm256_min_ps(_mm256_max_ps(a0, v_zero), v_six);
                }
                _mm256_storeu_ps(dst + c, a0);
            }

            // Scalar tail for C_in % 8 != 0
            for (; c < C_in; ++c) {
                float a = r0[c] * k00[c];
                a = std::fmaf(r0[Cs + c],     k01[c], a);
                a = std::fmaf(r0[2 * Cs + c], k02[c], a);
                a = std::fmaf(r1[c],          k10[c], a);
                a = std::fmaf(r1[Cs + c],     k11[c], a);
                a = std::fmaf(r1[2 * Cs + c], k12[c], a);
                a = std::fmaf(r2[c],          k20[c], a);
                a = std::fmaf(r2[Cs + c],     k21[c], a);
                a = std::fmaf(r2[2 * Cs + c], k22[c], a);
                if (bn_scale) a *= bn_scale[c];
                if (bn_shift) a += bn_shift[c];
                if (apply_relu6) a = std::min(std::max(a, 0.0f), 6.0f);
                dst[c] = a;
            }
        } else {
            // Boundary pixel: gather valid taps only (zero OOB reads)
            const float* x_taps[9];
            const float* w_taps[9];
            int n_taps = 0;
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih_base + kh;
                if (ih < 0 || ih >= H_in) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    const int iw = iw_base + kw;
                    if (iw < 0 || iw >= W_in) continue;
                    x_taps[n_taps] = X + static_cast<size_t>(ih) * row_stride + static_cast<size_t>(iw) * Cs;
                    w_taps[n_taps] = W_dw + static_cast<size_t>(kh * 3 + kw) * Cs;
                    ++n_taps;
                }
            }

            int c = 0;
            for (; c + 8 <= C_in; c += 8) {
                __m256 a0 = _mm256_setzero_ps();
                for (int t = 0; t < n_taps; ++t) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_taps[t] + c), _mm256_loadu_ps(w_taps[t] + c), a0);
                }
                if (bn_scale && bn_shift) {
                    a0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(bn_scale + c), _mm256_loadu_ps(bn_shift + c));
                } else {
                    if (bn_scale) a0 = _mm256_mul_ps(a0, _mm256_loadu_ps(bn_scale + c));
                    if (bn_shift) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(bn_shift + c));
                }
                if (apply_relu6) {
                    a0 = _mm256_min_ps(_mm256_max_ps(a0, v_zero), v_six);
                }
                _mm256_storeu_ps(dst + c, a0);
            }
            for (; c < C_in; ++c) {
                float a = 0.0f;
                for (int t = 0; t < n_taps; ++t) {
                    a = std::fmaf(x_taps[t][c], w_taps[t][c], a);
                }
                if (bn_scale) a *= bn_scale[c];
                if (bn_shift) a += bn_shift[c];
                if (apply_relu6) a = std::min(std::max(a, 0.0f), 6.0f);
                dst[c] = a;
            }
        }
    }
}

// Standalone OpenMP 4T Direct 3x3 Depthwise Conv2D + BN + ReLU6
inline void dw3x3_conv2d_nhwc_avx2_omp(
    int H_in, int W_in, int C_in, int stride, int pad,
    const float* X,
    const float* W_dw,
    const float* bn_scale,
    const float* bn_shift,
    bool apply_relu6,
    float* Y
) {
    const int H_out = conv_out_dim(H_in, 3, stride, pad);
    const int W_out = conv_out_dim(W_in, 3, stride, pad);
    const size_t out_row_elems = static_cast<size_t>(W_out) * static_cast<size_t>(C_in);

    #pragma omp parallel for schedule(static)
    for (int oh = 0; oh < H_out; ++oh) {
        dw3x3_row_nhwc_avx2(
            oh, H_in, W_in, W_out, C_in, stride, pad,
            X, W_dw, bn_scale, bn_shift, apply_relu6,
            Y + static_cast<size_t>(oh) * out_row_elems
        );
    }
}

// ============================================================================
// AVX2+FMA Register-Blocked 1x1 Pointwise Conv2D + BN + ReLU6 (4x16 Micro-Kernel)
// ============================================================================

inline void pw1x1_rows_nhwc_avx2(
    int M,
    const PointwiseWeightsPacked& pw,
    const float* __restrict__ X,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    bool apply_relu6,
    float* __restrict__ Y
) {
    const int C_in = pw.C_in;
    const int C_out = pw.C_out;
    const size_t Cis = static_cast<size_t>(C_in);
    const size_t Cos = static_cast<size_t>(C_out);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_six  = _mm256_set1_ps(6.0f);

    auto epilogue_vec = [&](__m256 acc, int oc) -> __m256 {
        if (bn_scale && bn_shift) {
            acc = _mm256_fmadd_ps(acc, _mm256_loadu_ps(bn_scale + oc), _mm256_loadu_ps(bn_shift + oc));
        } else {
            if (bn_scale) acc = _mm256_mul_ps(acc, _mm256_loadu_ps(bn_scale + oc));
            if (bn_shift) acc = _mm256_add_ps(acc, _mm256_loadu_ps(bn_shift + oc));
        }
        if (apply_relu6) {
            acc = _mm256_min_ps(_mm256_max_ps(acc, v_zero), v_six);
        }
        return acc;
    };

    // 1) Main 16-channel panels
    for (int p = 0; p < pw.n_panels16; ++p) {
        const int oc = p * 16;
        const float* wp = pw.panels16.data() + static_cast<size_t>(p) * Cis * 16;

        int m = 0;
        // 4 spatial pixels x 16 output channels (8 YMM accumulators)
        for (; m + 4 <= M; m += 4) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

            const float* x0 = X + static_cast<size_t>(m + 0) * Cis;
            const float* x1 = X + static_cast<size_t>(m + 1) * Cis;
            const float* x2 = X + static_cast<size_t>(m + 2) * Cis;
            const float* x3 = X + static_cast<size_t>(m + 3) * Cis;

            for (int ic = 0; ic < C_in; ++ic) {
                const float* w_ic = wp + static_cast<size_t>(ic) * 16;
                const __m256 w0 = _mm256_loadu_ps(w_ic);
                const __m256 w1 = _mm256_loadu_ps(w_ic + 8);

                const __m256 vx0 = _mm256_set1_ps(x0[ic]);
                c00 = _mm256_fmadd_ps(vx0, w0, c00);
                c01 = _mm256_fmadd_ps(vx0, w1, c01);

                const __m256 vx1 = _mm256_set1_ps(x1[ic]);
                c10 = _mm256_fmadd_ps(vx1, w0, c10);
                c11 = _mm256_fmadd_ps(vx1, w1, c11);

                const __m256 vx2 = _mm256_set1_ps(x2[ic]);
                c20 = _mm256_fmadd_ps(vx2, w0, c20);
                c21 = _mm256_fmadd_ps(vx2, w1, c21);

                const __m256 vx3 = _mm256_set1_ps(x3[ic]);
                c30 = _mm256_fmadd_ps(vx3, w0, c30);
                c31 = _mm256_fmadd_ps(vx3, w1, c31);
            }

            float* y0 = Y + static_cast<size_t>(m + 0) * Cos + oc;
            float* y1 = Y + static_cast<size_t>(m + 1) * Cos + oc;
            float* y2 = Y + static_cast<size_t>(m + 2) * Cos + oc;
            float* y3 = Y + static_cast<size_t>(m + 3) * Cos + oc;

            _mm256_storeu_ps(y0 + 0, epilogue_vec(c00, oc));
            _mm256_storeu_ps(y0 + 8, epilogue_vec(c01, oc + 8));
            _mm256_storeu_ps(y1 + 0, epilogue_vec(c10, oc));
            _mm256_storeu_ps(y1 + 8, epilogue_vec(c11, oc + 8));
            _mm256_storeu_ps(y2 + 0, epilogue_vec(c20, oc));
            _mm256_storeu_ps(y2 + 8, epilogue_vec(c21, oc + 8));
            _mm256_storeu_ps(y3 + 0, epilogue_vec(c30, oc));
            _mm256_storeu_ps(y3 + 8, epilogue_vec(c31, oc + 8));
        }

        // Remainder spatial pixels (1..3) x 16 channels
        for (; m < M; ++m) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            const float* x0 = X + static_cast<size_t>(m) * Cis;
            for (int ic = 0; ic < C_in; ++ic) {
                const float* w_ic = wp + static_cast<size_t>(ic) * 16;
                const __m256 vx0 = _mm256_set1_ps(x0[ic]);
                c00 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w_ic),     c00);
                c01 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w_ic + 8), c01);
            }
            float* y0 = Y + static_cast<size_t>(m) * Cos + oc;
            _mm256_storeu_ps(y0 + 0, epilogue_vec(c00, oc));
            _mm256_storeu_ps(y0 + 8, epilogue_vec(c01, oc + 8));
        }
    }

    // 2) Optional 8-channel panel
    if (pw.has_panel8) {
        const int oc = pw.n_panels16 * 16;
        const float* wp = pw.panel8.data();
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            const float* x0 = X + static_cast<size_t>(m + 0) * Cis;
            const float* x1 = X + static_cast<size_t>(m + 1) * Cis;
            const float* x2 = X + static_cast<size_t>(m + 2) * Cis;
            const float* x3 = X + static_cast<size_t>(m + 3) * Cis;
            for (int ic = 0; ic < C_in; ++ic) {
                const __m256 w0 = _mm256_loadu_ps(wp + static_cast<size_t>(ic) * 8);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(x0[ic]), w0, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(x1[ic]), w0, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(x2[ic]), w0, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(x3[ic]), w0, c3);
            }
            _mm256_storeu_ps(Y + static_cast<size_t>(m + 0) * Cos + oc, epilogue_vec(c0, oc));
            _mm256_storeu_ps(Y + static_cast<size_t>(m + 1) * Cos + oc, epilogue_vec(c1, oc));
            _mm256_storeu_ps(Y + static_cast<size_t>(m + 2) * Cos + oc, epilogue_vec(c2, oc));
            _mm256_storeu_ps(Y + static_cast<size_t>(m + 3) * Cos + oc, epilogue_vec(c3, oc));
        }
        for (; m < M; ++m) {
            __m256 c0 = _mm256_setzero_ps();
            const float* x0 = X + static_cast<size_t>(m) * Cis;
            for (int ic = 0; ic < C_in; ++ic) {
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(x0[ic]), _mm256_loadu_ps(wp + static_cast<size_t>(ic) * 8), c0);
            }
            _mm256_storeu_ps(Y + static_cast<size_t>(m) * Cos + oc, epilogue_vec(c0, oc));
        }
    }

    // 3) Scalar tail for C_out % 8 != 0 (zero OOB reads/writes)
    if (pw.tail_c > 0) {
        const int oc_base = pw.n_panels16 * 16 + (pw.has_panel8 ? 8 : 0);
        for (int m = 0; m < M; ++m) {
            const float* x0 = X + static_cast<size_t>(m) * Cis;
            float* y0 = Y + static_cast<size_t>(m) * Cos + oc_base;
            for (int k = 0; k < pw.tail_c; ++k) {
                const float* w_row = pw.tail.data() + static_cast<size_t>(k) * Cis;
                float acc = 0.0f;
                for (int ic = 0; ic < C_in; ++ic) {
                    acc = std::fmaf(x0[ic], w_row[ic], acc);
                }
                const int oc = oc_base + k;
                if (bn_scale) acc *= bn_scale[oc];
                if (bn_shift) acc += bn_shift[oc];
                if (apply_relu6) acc = std::min(std::max(acc, 0.0f), 6.0f);
                y0[k] = acc;
            }
        }
    }
}

// Standalone OpenMP 4T 1x1 Pointwise Conv2D + BN + ReLU6
inline void pw1x1_conv2d_nhwc_avx2_omp(
    int M,
    const PointwiseWeightsPacked& pw,
    const float* X,
    const float* bn_scale,
    const float* bn_shift,
    bool apply_relu6,
    float* Y
) {
    if (M <= 0 || pw.C_in <= 0 || pw.C_out <= 0) return;
    const int n_threads = std::max(1, omp_get_max_threads());
    const int tile_m = std::max(16, ((M + n_threads * 4 - 1) / (n_threads * 4) + 3) & ~3);
    const int n_tiles = (M + tile_m - 1) / tile_m;

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_tiles; ++t) {
        const int m0 = t * tile_m;
        const int m1 = std::min(M, m0 + tile_m);
        pw1x1_rows_nhwc_avx2(
            m1 - m0, pw,
            X + static_cast<size_t>(m0) * static_cast<size_t>(pw.C_in),
            bn_scale, bn_shift, apply_relu6,
            Y + static_cast<size_t>(m0) * static_cast<size_t>(pw.C_out)
        );
    }
}

// ============================================================================
// Fused Row-Buffered Depthwise-Separable Block (DW 3x3 + BN + ReLU6 + PW 1x1 + BN + ReLU6)
// Zero im2col, zero intermediate DRAM tensor allocation!
// ============================================================================

inline void depthwise_separable_block_nhwc_avx2_omp(
    int H_in, int W_in, int C_in, int stride, int pad,
    const float* X,
    const float* W_dw,
    const float* dw_bn_scale, const float* dw_bn_shift,
    const PointwiseWeightsPacked& pw,
    const float* pw_bn_scale, const float* pw_bn_shift,
    bool apply_relu6,
    float* Y
) {
    const int H_out = conv_out_dim(H_in, 3, stride, pad);
    const int W_out = conv_out_dim(W_in, 3, stride, pad);
    if (H_out <= 0 || W_out <= 0 || C_in <= 0 || pw.C_out <= 0) return;

    const size_t y_row_elems = static_cast<size_t>(W_out) * static_cast<size_t>(pw.C_out);

    #pragma omp parallel
    {
        // Thread-local L1d-resident intermediate row buffer (e.g. 56*64*4B = 14 KB)
        std::vector<float> dw_row(static_cast<size_t>(W_out) * static_cast<size_t>(C_in));

        #pragma omp for schedule(static)
        for (int oh = 0; oh < H_out; ++oh) {
            dw3x3_row_nhwc_avx2(
                oh, H_in, W_in, W_out, C_in, stride, pad,
                X, W_dw, dw_bn_scale, dw_bn_shift, apply_relu6,
                dw_row.data()
            );
            pw1x1_rows_nhwc_avx2(
                W_out, pw, dw_row.data(),
                pw_bn_scale, pw_bn_shift, apply_relu6,
                Y + static_cast<size_t>(oh) * y_row_elems
            );
        }
    }
}

} // namespace northstar::kernels::v50
