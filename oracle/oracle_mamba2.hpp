#pragma once
// Exact FP64 sequential recurrence oracle and naive scalar FP32 sequential scan baseline
// for NorthStar-Kernel v6.0 Track 1:
//   Mamba-2 Linear-Time State-Space Dual (SSD) & Recurrent Decode Kernel
//
// Tensor layouts (row-major):
//   X:       [L, H, P]    (input activations: seq_len, num_heads, head_dim)
//   B:       [L, H, N]    (input-to-state projection: seq_len, num_heads, state_dim)
//   C:       [L, H, N]    (state-to-output projection: seq_len, num_heads, state_dim)
//   dt:      [L, H]       (positive step size per token per head)
//   A:       [H]          (negative scalar decay rate per head, A[h] < 0)
//   D_skip:  [H]          (skip connection weight per head)
//   h_state: [H, P, N]    (in-out recurrent state: initial on entry, final on exit)
//   Y:       [L, H, P]    (output activations)
//
// Exact Mamba-2 scalar-decay recurrence per head h in [0..H-1], token t in [0..L-1]:
//   a_t              = exp(dt[t, h] * A[h])                     (0 < a_t < 1)
//   h_state[h, p, n] = a_t * h_state[h, p, n] + (dt[t, h] * B[t, h, n]) * X[t, h, p]
//   Y[t, h, p]       = sum_n (C[t, h, n] * h_state[h, p, n]) + D_skip[h] * X[t, h, p]

#include "oracle_ref.hpp"
#include <cmath>
#include <cstddef>
#include <omp.h>
#include <vector>

namespace northstar::oracle {

// Exact IEEE-754 FP64 sequential recurrence reference for Mamba-2 SSM scan.
// Parallelized across independent heads h in [0..H-1].
inline void ref_mamba2_scan_fp64(
    int L,
    int H,
    int P,
    int N,
    const float* X,
    const float* B,
    const float* C,
    const float* dt,
    const float* A,
    const float* D_skip,
    float* h_state,
    float* Y
) {
    const size_t x_tok_stride = static_cast<size_t>(H) * static_cast<size_t>(P);
    const size_t bc_tok_stride = static_cast<size_t>(H) * static_cast<size_t>(N);
    const size_t h_head_stride = static_cast<size_t>(P) * static_cast<size_t>(N);

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; ++h) {
        const double A_h = static_cast<double>(A[h]);
        const double D_h = static_cast<double>(D_skip[h]);
        float* h_out = h_state + static_cast<size_t>(h) * h_head_stride;

        std::vector<double> state_d(h_head_stride);
        for (size_t i = 0; i < h_head_stride; ++i) {
            state_d[i] = static_cast<double>(h_out[i]);
        }

        std::vector<double> dtB(static_cast<size_t>(N));

        for (int t = 0; t < L; ++t) {
            const double dt_th = static_cast<double>(dt[static_cast<size_t>(t) * H + h]);
            const double a_t = std::exp(dt_th * A_h);

            const float* x_th = X + static_cast<size_t>(t) * x_tok_stride + static_cast<size_t>(h) * P;
            const float* b_th = B + static_cast<size_t>(t) * bc_tok_stride + static_cast<size_t>(h) * N;
            const float* c_th = C + static_cast<size_t>(t) * bc_tok_stride + static_cast<size_t>(h) * N;
            float* y_th = Y + static_cast<size_t>(t) * x_tok_stride + static_cast<size_t>(h) * P;

            for (int n = 0; n < N; ++n) {
                dtB[n] = dt_th * static_cast<double>(b_th[n]);
            }

            for (int p = 0; p < P; ++p) {
                const double x_p = static_cast<double>(x_th[p]);
                double* s_row = state_d.data() + static_cast<size_t>(p) * N;
                double y_acc = D_h * x_p;
                for (int n = 0; n < N; ++n) {
                    const double s_new = a_t * s_row[n] + dtB[n] * x_p;
                    s_row[n] = s_new;
                    y_acc += static_cast<double>(c_th[n]) * s_new;
                }
                y_th[p] = static_cast<float>(y_acc);
            }
        }

        for (size_t i = 0; i < h_head_stride; ++i) {
            h_out[i] = static_cast<float>(state_d[i]);
        }
    }
}

// Naive scalar FP32 sequential scan baseline (OpenMP across heads, vectorization disabled
// for an honest scalar sequential recurrence reference).
__attribute__((optimize("no-tree-vectorize")))
inline void baseline_mamba2_scalar_fp32(
    int L,
    int H,
    int P,
    int N,
    const float* __restrict X,
    const float* __restrict B,
    const float* __restrict C,
    const float* __restrict dt,
    const float* __restrict A,
    const float* __restrict D_skip,
    float* __restrict h_state,
    float* __restrict Y
) {
    const size_t x_tok_stride = static_cast<size_t>(H) * static_cast<size_t>(P);
    const size_t bc_tok_stride = static_cast<size_t>(H) * static_cast<size_t>(N);
    const size_t h_head_stride = static_cast<size_t>(P) * static_cast<size_t>(N);

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; ++h) {
        const float A_h = A[h];
        const float D_h = D_skip[h];
        float* h_head = h_state + static_cast<size_t>(h) * h_head_stride;

        for (int t = 0; t < L; ++t) {
            const float dt_th = dt[static_cast<size_t>(t) * H + h];
            const float a_t = std::exp(dt_th * A_h);

            const float* x_th = X + static_cast<size_t>(t) * x_tok_stride + static_cast<size_t>(h) * P;
            const float* b_th = B + static_cast<size_t>(t) * bc_tok_stride + static_cast<size_t>(h) * N;
            const float* c_th = C + static_cast<size_t>(t) * bc_tok_stride + static_cast<size_t>(h) * N;
            float* y_th = Y + static_cast<size_t>(t) * x_tok_stride + static_cast<size_t>(h) * P;

            for (int p = 0; p < P; ++p) {
                const float x_p = x_th[p];
                float* s_row = h_head + static_cast<size_t>(p) * N;
                float y_acc = D_h * x_p;
                for (int n = 0; n < N; ++n) {
                    const float s_new = a_t * s_row[n] + (dt_th * b_th[n]) * x_p;
                    s_row[n] = s_new;
                    y_acc += c_th[n] * s_new;
                }
                y_th[p] = y_acc;
            }
        }
    }
}

} // namespace northstar::oracle
