#pragma once
// Exact FP64-accumulated reference oracles and naive scalar FP32 baselines
// for NorthStar-Kernel v8.0 Track 2:
//   Multimodal Vision Transformer (ViT / SigLIP) Encoder Pipeline
//
// Tensor layouts:
//   Image:        [C_in, H_img, W_img]           (CHW contiguous)
//   Patch Weight: [D, C_in, P, P]                (PyTorch Conv2d layout)
//   Patch Bias:   [D]
//   Tokens:       [N_patches, D]                 where N_patches = (H_img/P)*(W_img/P)
//   Q, K, V, Out: [num_heads, N_patches, HD]     (HND head-major, D = num_heads * HD)

#include "oracle_ref.hpp"
#include "oracle_attn.hpp"

#include <cmath>
#include <cstddef>
#include <vector>
#include <omp.h>

namespace northstar::oracle {

// ---------------------------------------------------------------------------
// 1. Exact FP64 References
// ---------------------------------------------------------------------------

// Exact FP64 Conv2D(C_in, H_img, W_img, kernel=P, stride=P, out_dim=D) + bias
inline void ref_patch_embed_fp64(
    int C_in, int H_img, int W_img, int P, int D,
    const float* img,
    const float* weight,
    const float* bias,
    float* out
) {
    const int grid_h = H_img / P;
    const int grid_w = W_img / P;
    const int N_patches = grid_h * grid_w;
    const size_t img_c_stride = static_cast<size_t>(H_img) * W_img;
    const size_t w_d_stride = static_cast<size_t>(C_in) * P * P;
    const size_t w_c_stride = static_cast<size_t>(P) * P;

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < N_patches; ++p) {
        const int ph = p / grid_w;
        const int pw = p % grid_w;
        const int y0 = ph * P;
        const int x0 = pw * P;
        float* out_row = out + static_cast<size_t>(p) * D;

        for (int d = 0; d < D; ++d) {
            const float* w_d = weight + static_cast<size_t>(d) * w_d_stride;
            double acc = static_cast<double>(bias[d]);
            for (int c = 0; c < C_in; ++c) {
                const float* img_c = img + static_cast<size_t>(c) * img_c_stride;
                const float* w_dc = w_d + static_cast<size_t>(c) * w_c_stride;
                for (int r = 0; r < P; ++r) {
                    const float* img_row = img_c + static_cast<size_t>(y0 + r) * W_img + x0;
                    const float* w_row = w_dc + static_cast<size_t>(r) * P;
                    for (int s = 0; s < P; ++s) {
                        acc += static_cast<double>(img_row[s]) * static_cast<double>(w_row[s]);
                    }
                }
            }
            out_row[d] = static_cast<float>(acc);
        }
    }
}

// Exact FP64 LayerNorm: y = (x - mean) / sqrt(var + eps) * gamma + beta
inline void ref_layernorm_fp64(
    int N, int D,
    const float* X,
    const float* gamma,
    const float* beta,
    float* Out,
    float eps = 1e-5f
) {
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* xr = X + static_cast<size_t>(n) * D;
        float* orow = Out + static_cast<size_t>(n) * D;

        double sum = 0.0;
        for (int d = 0; d < D; ++d) {
            sum += static_cast<double>(xr[d]);
        }
        const double mean = sum / static_cast<double>(D);

        double var_sum = 0.0;
        for (int d = 0; d < D; ++d) {
            const double diff = static_cast<double>(xr[d]) - mean;
            var_sum += diff * diff;
        }
        const double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(D) + static_cast<double>(eps));

        for (int d = 0; d < D; ++d) {
            const double norm = (static_cast<double>(xr[d]) - mean) * inv_std;
            orow[d] = static_cast<float>(norm * static_cast<double>(gamma[d]) + static_cast<double>(beta[d]));
        }
    }
}

// Exact FP64 GELU: 0.5 * z * (1 + erf(z / sqrt(2)))
inline void ref_gelu_fp64(
    size_t count,
    const float* X,
    float* Out
) {
    constexpr double inv_sqrt2 = 0.70710678118654752440084436210485;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
        const double z = static_cast<double>(X[i]);
        Out[i] = static_cast<float>(0.5 * z * (1.0 + std::erf(z * inv_sqrt2)));
    }
}

// Exact FP64 Fused LayerNorm + GELU reference
inline void ref_layernorm_gelu_fp64(
    int N, int D,
    const float* X,
    const float* gamma,
    const float* beta,
    float* Out,
    float eps = 1e-5f
) {
    constexpr double inv_sqrt2 = 0.70710678118654752440084436210485;
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* xr = X + static_cast<size_t>(n) * D;
        float* orow = Out + static_cast<size_t>(n) * D;

        double sum = 0.0;
        for (int d = 0; d < D; ++d) {
            sum += static_cast<double>(xr[d]);
        }
        const double mean = sum / static_cast<double>(D);

        double var_sum = 0.0;
        for (int d = 0; d < D; ++d) {
            const double diff = static_cast<double>(xr[d]) - mean;
            var_sum += diff * diff;
        }
        const double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(D) + static_cast<double>(eps));

        for (int d = 0; d < D; ++d) {
            const double z = ((static_cast<double>(xr[d]) - mean) * inv_std)
                             * static_cast<double>(gamma[d]) + static_cast<double>(beta[d]);
            orow[d] = static_cast<float>(0.5 * z * (1.0 + std::erf(z * inv_sqrt2)));
        }
    }
}

// Exact FP64 Linear projection Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (bias optional)
inline void ref_linear_fp64(
    int M, int N, int K,
    const float* X,
    const float* W,
    const float* bias,
    float* Y
) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * K;
        float* yr = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wr = W + static_cast<size_t>(n) * K;
            double acc = bias ? static_cast<double>(bias[n]) : 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            }
            yr[n] = static_cast<float>(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Naive Scalar FP32 Baselines (OpenMP 4T, auto-vectorization disabled)
// ---------------------------------------------------------------------------

__attribute__((optimize("no-tree-vectorize")))
inline void naive_patch_embed_fp32(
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

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < N_patches; ++p) {
        const int ph = p / grid_w;
        const int pw = p % grid_w;
        const int y0 = ph * P;
        const int x0 = pw * P;
        float* out_row = out + static_cast<size_t>(p) * D;

        for (int d = 0; d < D; ++d) {
            const float* w_d = weight + static_cast<size_t>(d) * w_d_stride;
            float acc = bias[d];
            for (int c = 0; c < C_in; ++c) {
                const float* img_c = img + static_cast<size_t>(c) * img_c_stride;
                const float* w_dc = w_d + static_cast<size_t>(c) * w_c_stride;
                for (int r = 0; r < P; ++r) {
                    const float* img_row = img_c + static_cast<size_t>(y0 + r) * W_img + x0;
                    const float* w_row = w_dc + static_cast<size_t>(r) * P;
                    for (int s = 0; s < P; ++s) {
                        acc += img_row[s] * w_row[s];
                    }
                }
            }
            out_row[d] = acc;
        }
    }
}

__attribute__((optimize("no-tree-vectorize")))
inline void naive_layernorm_fp32(
    int N, int D,
    const float* __restrict X,
    const float* __restrict gamma,
    const float* __restrict beta,
    float* __restrict Out,
    float eps = 1e-5f
) {
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* xr = X + static_cast<size_t>(n) * D;
        float* orow = Out + static_cast<size_t>(n) * D;

        float sum = 0.0f;
        for (int d = 0; d < D; ++d) {
            sum += xr[d];
        }
        const float mean = sum / static_cast<float>(D);

        float var_sum = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float diff = xr[d] - mean;
            var_sum += diff * diff;
        }
        const float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(D) + eps);

        for (int d = 0; d < D; ++d) {
            orow[d] = (xr[d] - mean) * inv_std * gamma[d] + beta[d];
        }
    }
}

__attribute__((optimize("no-tree-vectorize")))
inline void naive_gelu_fp32(
    size_t count,
    const float* __restrict X,
    float* __restrict Out
) {
    constexpr float inv_sqrt2 = 0.7071067811865475244f;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
        const float z = X[i];
        Out[i] = 0.5f * z * (1.0f + std::erff(z * inv_sqrt2));
    }
}

// Naive 3-pass FP32 Bidirectional Multi-Head Attention baseline (delegates to oracle_attn.hpp)
inline void naive_bidir_attn_fp32(
    int N, int num_heads, int head_dim,
    const float* Q, const float* K, const float* V,
    float* Out
) {
    naive_gqa_attention_fp32(N, N, num_heads, num_heads, head_dim, Q, K, V, Out, /*causal=*/false);
}

} // namespace northstar::oracle
