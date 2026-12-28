#pragma once
// Real installed OpenBLAS baseline (libopenblas-dev) + unfused FP32 reference baseline.
// Runs on the exact same CPU, thread count, and inputs as all evolved kernels.

#include "../oracle/oracle_ref.hpp"
#include <cblas.h>
#include <cmath>
#include <vector>

namespace northstar::baselines {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;

// Helper: dequantize Q8_0 weight matrix [N, K] into FP32 [N, K]
inline void dequant_q8_to_fp32(int N, int K, const Q8Block* W_q8, float* W_fp32) {
    const int nb = K / Q8_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const Q8Block* w_row = W_q8 + static_cast<size_t>(n) * nb;
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        for (int b = 0; b < nb; ++b) {
            const float s = w_row[b].scale;
            const int8_t* qs = w_row[b].qs;
            float* dst = out_row + b * Q8_BLOCK_SIZE;
            for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                dst[i] = static_cast<float>(qs[i]) * s;
            }
        }
    }
}

// Baseline 1A: OpenBLAS SGEMM on PRE-DEQUANTIZED FP32 weights (zero dequant cost — FP32 memory ceiling)
inline void openblas_fp32_matmul(
    int M, int N, int K,
    const float* X,
    const float* W_fp32, // [N, K] row-major
    float* Y             // [M, N] row-major
) {
    if (M == 1) {
        // Y = W_fp32 [N, K] * X [K]
        cblas_sgemv(CblasRowMajor, CblasNoTrans, N, K, 1.0f, W_fp32, K, X, 1, 0.0f, Y, 1);
    } else {
        // Y [M, N] = X [M, K] * W_fp32^T [K, N]
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, X, K, W_fp32, K, 0.0f, Y, N);
    }
}

// Baseline 1B: OpenBLAS SGEMM with on-the-fly dequantization (unfused Q8 -> FP32 -> OpenBLAS)
inline void openblas_unfused_q8_matmul(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* W_scratch,
    float* Y
) {
    dequant_q8_to_fp32(N, K, W_q8, W_scratch);
    openblas_fp32_matmul(M, N, K, X, W_scratch, Y);
}

// Baseline 2: Unfused 3-pass FP32 RMSNorm + SwiGLU (mimics eager PyTorch/NumPy op-by-op execution)
inline void unfused_rmsnorm_swiglu(
    int M, int D,
    const float* X,
    const float* W,
    const float* Gate,
    const float* Up,
    float* tmp1,
    float* tmp2,
    float* Out,
    float eps = 1e-5f
) {
    // Pass 1: RMSNorm -> tmp1
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = X[base + d];
            ss += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        for (int d = 0; d < D; ++d) {
            tmp1[base + d] = X[base + d] * inv_rms * W[d];
        }
    }
    // Pass 2: SiLU(tmp1 * Gate) -> tmp2
    const size_t total = static_cast<size_t>(M) * D;
    for (size_t i = 0; i < total; ++i) {
        float z = tmp1[i] * Gate[i];
        tmp2[i] = z / (1.0f + std::exp(-z));
    }
    // Pass 3: tmp2 * Up -> Out
    for (size_t i = 0; i < total; ++i) {
        Out[i] = tmp2[i] * Up[i];
    }
}

} // namespace northstar::baselines
