#pragma once
// Exact FP64 Reference Oracles and Naive Unfused Scalar FP32 Baselines
// for NorthStar-Kernel v10.0 Track 1:
//   Diffusion Transformer (DiT-XL/2) adaLN-Zero + Flow-Matching Heun ODE Stepper.

#include "oracle_ref.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace northstar::oracle {

#if defined(__GNUC__) && !defined(__clang__)
#define NORTHSTAR_NO_VEC __attribute__((noinline, optimize("no-tree-vectorize")))
#else
#define NORTHSTAR_NO_VEC
#endif

// ---------------------------------------------------------------------------
// 1. Exact FP64 Reference Oracles
// ---------------------------------------------------------------------------

// (a) Exact FP64 DiT adaLN-Zero modulation:
//     Out[b, t, d] = LayerNorm(X[b, t, :])[d] * (1.0 + scale[b, d]) + shift[b, d]
//     where LayerNorm has no affine weights (elementwise_affine=False).
//     Shapes: X[B, N_tok, D], shift[B, D], scale[B, D], Out[B, N_tok, D].
inline void ref_adaln_zero_modulate_fp64(
    int B,
    int N_tok,
    int D,
    const float* X,
    const float* shift,
    const float* scale,
    float* Out,
    float eps = 1e-6f
) {
    if (B <= 0 || N_tok <= 0 || D <= 0) return;
    const double inv_d = 1.0 / static_cast<double>(D);
    const double eps_d = static_cast<double>(eps);

    for (int b = 0; b < B; ++b) {
        const float* s_row = scale + static_cast<size_t>(b) * static_cast<size_t>(D);
        const float* h_row = shift + static_cast<size_t>(b) * static_cast<size_t>(D);
        for (int t = 0; t < N_tok; ++t) {
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(N_tok) +
                                 static_cast<size_t>(t)) * static_cast<size_t>(D);
            const float* x_row = X + base;
            float* out_row = Out + base;

            double sum = 0.0;
            for (int d = 0; d < D; ++d) {
                sum += static_cast<double>(x_row[d]);
            }
            const double mean = sum * inv_d;

            double var_sum = 0.0;
            for (int d = 0; d < D; ++d) {
                const double diff = static_cast<double>(x_row[d]) - mean;
                var_sum += diff * diff;
            }
            const double inv_std = 1.0 / std::sqrt(var_sum * inv_d + eps_d);

            for (int d = 0; d < D; ++d) {
                const double norm = (static_cast<double>(x_row[d]) - mean) * inv_std;
                const double val = norm * (1.0 + static_cast<double>(s_row[d])) +
                                   static_cast<double>(h_row[d]);
                out_row[d] = static_cast<float>(val);
            }
        }
    }
}

// (b) Exact FP64 DiT adaLN-Zero gated residual:
//     X[b, t, d] += gate[b, d] * Y[b, t, d]
//     Shapes: X[B, N_tok, D], Y[B, N_tok, D], gate[B, D].
inline void ref_adaln_gated_residual_fp64(
    int B,
    int N_tok,
    int D,
    float* X,
    const float* Y,
    const float* gate
) {
    if (B <= 0 || N_tok <= 0 || D <= 0) return;

    for (int b = 0; b < B; ++b) {
        const float* g_row = gate + static_cast<size_t>(b) * static_cast<size_t>(D);
        for (int t = 0; t < N_tok; ++t) {
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(N_tok) +
                                 static_cast<size_t>(t)) * static_cast<size_t>(D);
            float* x_row = X + base;
            const float* y_row = Y + base;
            for (int d = 0; d < D; ++d) {
                const double val = static_cast<double>(x_row[d]) +
                                   static_cast<double>(g_row[d]) * static_cast<double>(y_row[d]);
                x_row[d] = static_cast<float>(val);
            }
        }
    }
}

// (c) Exact FP64 2nd-order Flow-Matching Heun ODE step:
//     x_next[i] = x_t[i] + 0.5 * dt * (v1[i] + v2[i])
inline void ref_flow_heun_step_fp64(
    size_t N,
    const float* x_t,
    const float* v1,
    const float* v2,
    float dt,
    float* x_next
) {
    const double half_dt = 0.5 * static_cast<double>(dt);
    for (size_t i = 0; i < N; ++i) {
        const double val = static_cast<double>(x_t[i]) +
                           half_dt * (static_cast<double>(v1[i]) + static_cast<double>(v2[i]));
        x_next[i] = static_cast<float>(val);
    }
}

// ---------------------------------------------------------------------------
// 2. Naive Unfused Scalar FP32 Baselines (Single-Threaded, No AVX2, No OpenMP)
// ---------------------------------------------------------------------------

// Naive unfused scalar FP32 DiT adaLN-Zero modulation:
//   Stage 1: Materializes normalized tensor Norm[B, N_tok, D] in DRAM.
//   Stage 2: Reads Norm back from DRAM and applies * (1 + scale[b]) + shift[b].
NORTHSTAR_NO_VEC inline void baseline_adaln_scalar_fp32(
    int B,
    int N_tok,
    int D,
    const float* X,
    const float* shift,
    const float* scale,
    float* Out,
    float eps = 1e-6f
) {
    if (B <= 0 || N_tok <= 0 || D <= 0) return;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(N_tok) * static_cast<size_t>(D);
    std::vector<float> norm_buf(total);
    const float inv_d = 1.0f / static_cast<float>(D);

    // Stage 1: LayerNorm -> write intermediate normalized tensor to DRAM
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < N_tok; ++t) {
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(N_tok) +
                                 static_cast<size_t>(t)) * static_cast<size_t>(D);
            const float* x_row = X + base;
            float* n_row = norm_buf.data() + base;

            float sum = 0.0f;
            for (int d = 0; d < D; ++d) {
                sum += x_row[d];
            }
            const float mean = sum * inv_d;

            float var_sum = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float diff = x_row[d] - mean;
                var_sum += diff * diff;
            }
            const float inv_std = 1.0f / std::sqrt(var_sum * inv_d + eps);

            for (int d = 0; d < D; ++d) {
                n_row[d] = (x_row[d] - mean) * inv_std;
            }
        }
    }

    // Stage 2: Read normalized tensor back from DRAM and apply adaptive shift/scale
    for (int b = 0; b < B; ++b) {
        const float* s_row = scale + static_cast<size_t>(b) * static_cast<size_t>(D);
        const float* h_row = shift + static_cast<size_t>(b) * static_cast<size_t>(D);
        for (int t = 0; t < N_tok; ++t) {
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(N_tok) +
                                 static_cast<size_t>(t)) * static_cast<size_t>(D);
            const float* n_row = norm_buf.data() + base;
            float* out_row = Out + base;
            for (int d = 0; d < D; ++d) {
                out_row[d] = n_row[d] * (1.0f + s_row[d]) + h_row[d];
            }
        }
    }
}

// Naive scalar FP32 DiT adaLN-Zero gated residual: X += gate[b] * Y
NORTHSTAR_NO_VEC inline void baseline_adaln_gated_residual_scalar_fp32(
    int B,
    int N_tok,
    int D,
    float* X,
    const float* Y,
    const float* gate
) {
    if (B <= 0 || N_tok <= 0 || D <= 0) return;
    for (int b = 0; b < B; ++b) {
        const float* g_row = gate + static_cast<size_t>(b) * static_cast<size_t>(D);
        for (int t = 0; t < N_tok; ++t) {
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(N_tok) +
                                 static_cast<size_t>(t)) * static_cast<size_t>(D);
            float* x_row = X + base;
            const float* y_row = Y + base;
            for (int d = 0; d < D; ++d) {
                x_row[d] = x_row[d] + g_row[d] * y_row[d];
            }
        }
    }
}

// Naive unfused scalar FP32 2nd-order Flow-Matching Heun ODE step:
//   Stage 1: Materializes v_avg[i] = 0.5f * (v1[i] + v2[i]) in DRAM.
//   Stage 2: x_next[i] = x_t[i] + dt * v_avg[i].
NORTHSTAR_NO_VEC inline void baseline_heun_scalar_fp32(
    size_t N,
    const float* x_t,
    const float* v1,
    const float* v2,
    float dt,
    float* x_next
) {
    if (N == 0) return;
    std::vector<float> v_avg(N);
    for (size_t i = 0; i < N; ++i) {
        v_avg[i] = 0.5f * (v1[i] + v2[i]);
    }
    for (size_t i = 0; i < N; ++i) {
        x_next[i] = x_t[i] + dt * v_avg[i];
    }
}

#undef NORTHSTAR_NO_VEC

} // namespace northstar::oracle
