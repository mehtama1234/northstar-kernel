#pragma once
// Frozen FP64 Reference Oracle for NorthStar-Kernel v23.0.0:
//   1. v57: Mamba-2 State-Space Dual (SSD) Chunked Decomposition
//           Exact FP64 sequential recurrence:
//             h_t = a_t * h_{t-1} + B_t * x_t
//             y_t = C_t^T * h_t + D * x_t
//   2. v58: Structured 2:4 Sparse INT8 Quantized MatMul (5 bits/weight = 6.4x vs FP32)
//           Exact 2:4 pruning mask legality checker + FP64 dequantized matmul oracle.
//
// FROZEN CONTRACT: SHA-256 locked in oracle/ORACLE_V23.sha256.
// Never modify this file after freezing without re-auditing all downstream kernels.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace northstar::oracle::v23 {

// ============================================================================
// 1. Exact FP64 Sequential Recurrence Reference: Mamba-2 SSD
//    Layouts (head-major, row-major):
//      X:       [H, L, P]   (input sequence)
//      B:       [H, L, N]   (input-to-state projection)
//      C:       [H, L, N]   (state-to-output projection)
//      a:       [H, L]      (per-token scalar decay factor a_t in [0, 1])
//      D_skip:  [H]         (optional per-head skip weight; nullptr -> 0)
//      h_init:  [H, N, P]   (optional initial state; nullptr -> 0)
//      Y:       [H, L, P]   (output sequence)
//      h_final: [H, N, P]   (optional final state; nullptr -> ignored)
// ============================================================================
inline void ref_mamba2_ssd_fp64(
    int H, int L, int P, int N,
    const float* X,
    const float* B,
    const float* C,
    const float* a,
    const float* D_skip,
    const float* h_init,
    float* Y,
    float* h_final
) {
    if (H <= 0 || L <= 0 || P <= 0 || N <= 0 || !X || !B || !C || !a || !Y) {
        return;
    }

    const size_t x_head_stride = static_cast<size_t>(L) * P;
    const size_t bc_head_stride = static_cast<size_t>(L) * N;
    const size_t h_head_stride = static_cast<size_t>(N) * P;

    std::vector<double> state(h_head_stride, 0.0);
    std::vector<double> y_acc(static_cast<size_t>(P), 0.0);

    for (int h = 0; h < H; ++h) {
        if (h_init) {
            const float* hi = h_init + static_cast<size_t>(h) * h_head_stride;
            for (size_t i = 0; i < h_head_stride; ++i) {
                state[i] = static_cast<double>(hi[i]);
            }
        } else {
            std::fill(state.begin(), state.end(), 0.0);
        }

        const double d_h = D_skip ? static_cast<double>(D_skip[h]) : 0.0;
        const float* x_h = X + static_cast<size_t>(h) * x_head_stride;
        const float* b_h = B + static_cast<size_t>(h) * bc_head_stride;
        const float* c_h = C + static_cast<size_t>(h) * bc_head_stride;
        const float* a_h = a + static_cast<size_t>(h) * L;
        float* y_h = Y + static_cast<size_t>(h) * x_head_stride;

        for (int t = 0; t < L; ++t) {
            const double a_t = static_cast<double>(a_h[t]);
            const float* x_t = x_h + static_cast<size_t>(t) * P;
            const float* b_t = b_h + static_cast<size_t>(t) * N;
            const float* c_t = c_h + static_cast<size_t>(t) * N;
            float* y_t = y_h + static_cast<size_t>(t) * P;

            for (int p = 0; p < P; ++p) {
                y_acc[static_cast<size_t>(p)] = d_h * static_cast<double>(x_t[p]);
            }

            for (int n = 0; n < N; ++n) {
                const double b_tn = static_cast<double>(b_t[n]);
                const double c_tn = static_cast<double>(c_t[n]);
                double* s_row = state.data() + static_cast<size_t>(n) * P;
                for (int p = 0; p < P; ++p) {
                    const double s_new = a_t * s_row[p] + b_tn * static_cast<double>(x_t[p]);
                    s_row[p] = s_new;
                    y_acc[static_cast<size_t>(p)] += c_tn * s_new;
                }
            }

            for (int p = 0; p < P; ++p) {
                y_t[p] = static_cast<float>(y_acc[static_cast<size_t>(p)]);
            }
        }

        if (h_final) {
            float* hf = h_final + static_cast<size_t>(h) * h_head_stride;
            for (size_t i = 0; i < h_head_stride; ++i) {
                hf[i] = static_cast<float>(state[i]);
            }
        }
    }
}

// ============================================================================
// Naive scalar FP32 sequential state-space recurrence baseline for v57
// (auto-vectorization disabled for an honest scalar sequential recurrence)
// ============================================================================
__attribute__((optimize("no-tree-vectorize")))
inline void ref_mamba2_ssd_scalar_fp32(
    int H, int L, int P, int N,
    const float* X,
    const float* B,
    const float* C,
    const float* a,
    const float* D_skip,
    const float* h_init,
    float* Y,
    float* h_final
) {
    if (H <= 0 || L <= 0 || P <= 0 || N <= 0 || !X || !B || !C || !a || !Y) {
        return;
    }

    const size_t x_head_stride = static_cast<size_t>(L) * P;
    const size_t bc_head_stride = static_cast<size_t>(L) * N;
    const size_t h_head_stride = static_cast<size_t>(N) * P;

    std::vector<float> state(h_head_stride, 0.0f);

    for (int h = 0; h < H; ++h) {
        if (h_init) {
            std::memcpy(state.data(), h_init + static_cast<size_t>(h) * h_head_stride,
                        h_head_stride * sizeof(float));
        } else {
            std::fill(state.begin(), state.end(), 0.0f);
        }

        const float d_h = D_skip ? D_skip[h] : 0.0f;
        const float* x_h = X + static_cast<size_t>(h) * x_head_stride;
        const float* b_h = B + static_cast<size_t>(h) * bc_head_stride;
        const float* c_h = C + static_cast<size_t>(h) * bc_head_stride;
        const float* a_h = a + static_cast<size_t>(h) * L;
        float* y_h = Y + static_cast<size_t>(h) * x_head_stride;

        for (int t = 0; t < L; ++t) {
            const float a_t = a_h[t];
            const float* x_t = x_h + static_cast<size_t>(t) * P;
            const float* b_t = b_h + static_cast<size_t>(t) * N;
            const float* c_t = c_h + static_cast<size_t>(t) * N;
            float* y_t = y_h + static_cast<size_t>(t) * P;

            for (int p = 0; p < P; ++p) {
                y_t[p] = d_h * x_t[p];
            }

            for (int n = 0; n < N; ++n) {
                const float b_tn = b_t[n];
                const float c_tn = c_t[n];
                float* s_row = state.data() + static_cast<size_t>(n) * P;
                for (int p = 0; p < P; ++p) {
                    const float s_new = a_t * s_row[p] + b_tn * x_t[p];
                    s_row[p] = s_new;
                    y_t[p] += c_tn * s_new;
                }
            }
        }

        if (h_final) {
            std::memcpy(h_final + static_cast<size_t>(h) * h_head_stride, state.data(),
                        h_head_stride * sizeof(float));
        }
    }
}

// ============================================================================
// 2. Structured 2:4 Sparse INT8 Compact Format (5 bits/weight = 6.4x vs FP32)
//    For every group of 4 weights along K (K divisible by 4):
//      - 2 surviving int8_t values:    values[N, K/2]
//      - 1 packed 4-bit index nibble:  indices[N, (K/4 + 1) / 2]
//          low nibble  = group 2g:     (p0 & 3) | ((p1 & 3) << 2), 0 <= p0 < p1 <= 3
//          high nibble = group 2g + 1: ((p0 & 3) | ((p1 & 3) << 2)) << 4
//      - Per-row FP32 dequant scale:   scales[N]
// ============================================================================
inline int sparse24_meta_bytes_per_row(int K) {
    const int ng = K / 4;
    return (ng + 1) / 2;
}

inline void pack_sparse24_int8(
    int N, int K,
    const float* W_fp32,
    int8_t* values_out,
    uint8_t* indices_out,
    float* scales_out
) {
    if (N <= 0 || K <= 0 || (K % 4) != 0 || !W_fp32 || !values_out || !indices_out || !scales_out) {
        return;
    }

    const int ng = K / 4;
    const int meta_bytes = sparse24_meta_bytes_per_row(K);
    const int nz_per_row = K / 2;
    std::vector<float> active(static_cast<size_t>(nz_per_row));

    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        int8_t* v_row = values_out + static_cast<size_t>(n) * nz_per_row;
        uint8_t* idx_row = indices_out + static_cast<size_t>(n) * meta_bytes;
        std::memset(idx_row, 0, static_cast<size_t>(meta_bytes));

        float amax = 0.0f;
        for (int g = 0; g < ng; ++g) {
            const float* grp = w_row + static_cast<size_t>(g) * 4;
            int best0 = 0;
            float abs0 = std::abs(grp[0]);
            for (int i = 1; i < 4; ++i) {
                const float a = std::abs(grp[i]);
                if (a > abs0) {
                    abs0 = a;
                    best0 = i;
                }
            }
            int best1 = (best0 == 0) ? 1 : 0;
            float abs1 = std::abs(grp[best1]);
            for (int i = 0; i < 4; ++i) {
                if (i == best0) continue;
                const float a = std::abs(grp[i]);
                if (a > abs1) {
                    abs1 = a;
                    best1 = i;
                }
            }
            const int p0 = std::min(best0, best1);
            const int p1 = std::max(best0, best1);

            active[static_cast<size_t>(2 * g + 0)] = grp[p0];
            active[static_cast<size_t>(2 * g + 1)] = grp[p1];
            amax = std::max(amax, std::max(std::abs(grp[p0]), std::abs(grp[p1])));

            const uint8_t nib = static_cast<uint8_t>((p0 & 3) | ((p1 & 3) << 2));
            if ((g & 1) == 0) {
                idx_row[g >> 1] |= nib;
            } else {
                idx_row[g >> 1] |= static_cast<uint8_t>(nib << 4);
            }
        }

        const float scale = amax / 127.0f;
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        scales_out[n] = scale;
        for (int i = 0; i < nz_per_row; ++i) {
            const int q = static_cast<int>(std::lround(active[static_cast<size_t>(i)] * inv_scale));
            v_row[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

// Verify exact 2:4 pruning mask legality: every group of 4 must have strictly 0 <= p0 < p1 <= 3.
inline bool verify_sparse24_mask_legality(
    int N, int K,
    const uint8_t* indices
) {
    if (N <= 0 || K <= 0 || (K % 4) != 0 || !indices) {
        return false;
    }
    const int ng = K / 4;
    const int meta_bytes = sparse24_meta_bytes_per_row(K);
    for (int n = 0; n < N; ++n) {
        const uint8_t* idx_row = indices + static_cast<size_t>(n) * meta_bytes;
        for (int g = 0; g < ng; ++g) {
            const uint8_t byte = idx_row[g >> 1];
            const uint8_t nib = ((g & 1) == 0) ? (byte & 0x0Fu) : static_cast<uint8_t>(byte >> 4);
            const int p0 = nib & 3;
            const int p1 = (nib >> 2) & 3;
            if (p0 < 0 || p1 > 3 || p0 >= p1) {
                return false;
            }
        }
    }
    return true;
}

inline void dequant_sparse24_int8_to_dense(
    int N, int K,
    const int8_t* values,
    const uint8_t* indices,
    const float* scales,
    float* W_dense_out
) {
    if (N <= 0 || K <= 0 || (K % 4) != 0 || !values || !indices || !scales || !W_dense_out) {
        return;
    }
    const int ng = K / 4;
    const int meta_bytes = sparse24_meta_bytes_per_row(K);
    const int nz_per_row = K / 2;
    std::memset(W_dense_out, 0, static_cast<size_t>(N) * K * sizeof(float));

    for (int n = 0; n < N; ++n) {
        const int8_t* v_row = values + static_cast<size_t>(n) * nz_per_row;
        const uint8_t* idx_row = indices + static_cast<size_t>(n) * meta_bytes;
        const float sc = scales[n];
        float* w_row = W_dense_out + static_cast<size_t>(n) * K;
        for (int g = 0; g < ng; ++g) {
            const uint8_t byte = idx_row[g >> 1];
            const uint8_t nib = ((g & 1) == 0) ? (byte & 0x0Fu) : static_cast<uint8_t>(byte >> 4);
            const int p0 = nib & 3;
            const int p1 = (nib >> 2) & 3;
            w_row[4 * g + p0] = static_cast<float>(v_row[2 * g + 0]) * sc;
            w_row[4 * g + p1] = static_cast<float>(v_row[2 * g + 1]) * sc;
        }
    }
}

// ============================================================================
// Exact FP64 Reference: Structured 2:4 Sparse INT8 Quantized MatMul
//   Y[M, N] = X[M, K] @ dequant(W_sparse24[N, K])^T
// ============================================================================
inline void ref_sparse24_int8_gemm_fp64(
    int M, int N, int K,
    const float* X,
    const int8_t* values,
    const uint8_t* indices,
    const float* scales,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 4) != 0 || !X || !values || !indices || !scales || !Y) {
        return;
    }
    const int ng = K / 4;
    const int meta_bytes = sparse24_meta_bytes_per_row(K);
    const int nz_per_row = K / 2;

    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        float* y_row = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const int8_t* v_row = values + static_cast<size_t>(n) * nz_per_row;
            const uint8_t* idx_row = indices + static_cast<size_t>(n) * meta_bytes;
            const double sc = static_cast<double>(scales[n]);
            double acc = 0.0;
            for (int g = 0; g < ng; ++g) {
                const uint8_t byte = idx_row[g >> 1];
                const uint8_t nib = ((g & 1) == 0) ? (byte & 0x0Fu) : static_cast<uint8_t>(byte >> 4);
                const int p0 = nib & 3;
                const int p1 = (nib >> 2) & 3;
                const double x0 = static_cast<double>(x_row[4 * g + p0]);
                const double x1 = static_cast<double>(x_row[4 * g + p1]);
                acc += x0 * static_cast<double>(v_row[2 * g + 0])
                     + x1 * static_cast<double>(v_row[2 * g + 1]);
            }
            y_row[n] = static_cast<float>(acc * sc);
        }
    }
}

// Naive scalar dense FP32 MatMul baseline (auto-vectorization disabled)
__attribute__((optimize("no-tree-vectorize")))
inline void ref_dense_fp32_gemm_scalar(
    int M, int N, int K,
    const float* X,
    const float* W_dense,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_dense || !Y) {
        return;
    }
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        float* y_row = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* w_row = W_dense + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += x_row[k] * w_row[k];
            }
            y_row[n] = acc;
        }
    }
}

// Naive scalar 2:4 Sparse INT8 MatMul baseline (auto-vectorization disabled)
__attribute__((optimize("no-tree-vectorize")))
inline void ref_sparse24_int8_gemm_scalar(
    int M, int N, int K,
    const float* X,
    const int8_t* values,
    const uint8_t* indices,
    const float* scales,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 4) != 0 || !X || !values || !indices || !scales || !Y) {
        return;
    }
    const int ng = K / 4;
    const int meta_bytes = sparse24_meta_bytes_per_row(K);
    const int nz_per_row = K / 2;

    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        float* y_row = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const int8_t* v_row = values + static_cast<size_t>(n) * nz_per_row;
            const uint8_t* idx_row = indices + static_cast<size_t>(n) * meta_bytes;
            float acc = 0.0f;
            for (int g = 0; g < ng; ++g) {
                const uint8_t byte = idx_row[g >> 1];
                const uint8_t nib = ((g & 1) == 0) ? (byte & 0x0Fu) : static_cast<uint8_t>(byte >> 4);
                const int p0 = nib & 3;
                const int p1 = (nib >> 2) & 3;
                acc += x_row[4 * g + p0] * static_cast<float>(v_row[2 * g + 0])
                     + x_row[4 * g + p1] * static_cast<float>(v_row[2 * g + 1]);
            }
            y_row[n] = acc * scales[n];
        }
    }
}

} // namespace northstar::oracle::v23
