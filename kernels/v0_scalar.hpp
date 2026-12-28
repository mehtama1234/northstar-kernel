#pragma once
// v0_scalar: Clean, readable C++20 scalar fused kernels (correctness & baseline reference).

#include "../oracle/oracle_ref.hpp"
#include <cmath>

namespace northstar::kernels::v0 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;

inline void q8_matmul(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* Y
) {
    const int nb = K / Q8_BLOCK_SIZE;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const Q8Block* w_row = W_q8 + static_cast<size_t>(n) * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float s = w_row[b].scale;
                const float* xb = x_row + b * Q8_BLOCK_SIZE;
                const int8_t* qb = w_row[b].qs;
                float bsum = 0.0f;
                for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    bsum += xb[i] * static_cast<float>(qb[i]);
                }
                acc += bsum * s;
            }
            Y[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

inline void rmsnorm_swiglu(
    int M, int D,
    const float* X,
    const float* W,
    const float* Gate,
    const float* Up,
    float* Out,
    float eps = 1e-5f
) {
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = X[base + d];
            ss += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        for (int d = 0; d < D; ++d) {
            float nx = X[base + d] * inv_rms * W[d];
            float z = nx * Gate[base + d];
            float silu = z / (1.0f + std::exp(-z));
            Out[base + d] = silu * Up[base + d];
        }
    }
}

} // namespace northstar::kernels::v0
