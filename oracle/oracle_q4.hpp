#pragma once
// Q4_0 Weight-Only 4-Bit Block Quantization Oracle Reference
// Exact FP64-accumulated reference implementation and FP32 dequantizer for:
//   Y[M, N] = X[M, K] @ dequant(W_q4[N, K])^T
//
// Format (GGML Q4_0 compatible):
//   - Block size: 32 weights
//   - 1 float32 scale (4 bytes) + 16 packed bytes of 4-bit nibbles = 20 bytes/block
//     (6.4x smaller than FP32's 128 bytes per 32 weights)
//   - Low nibble  (qs[i] & 0x0F) encodes weight[i]      as unsigned [0..15] -> signed (u - 8) in [-8..7]
//   - High nibble (qs[i] >> 4)   encodes weight[i + 16] as unsigned [0..15] -> signed (u - 8) in [-8..7]

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace northstar::oracle {

constexpr int Q4_BLOCK_SIZE = 32;

struct Q4Block {
    float scale;
    uint8_t qs[Q4_BLOCK_SIZE / 2]; // 16 bytes = 32 4-bit nibbles
};

static_assert(sizeof(Q4Block) == 20, "Q4Block must be 20 bytes (4B scale + 16B packed 4-bit nibbles)");

// Helper: pack 32 signed 4-bit integers in [-8..7] + scale into a Q4Block
inline Q4Block pack_q4_block(float scale, const int8_t q_vals[Q4_BLOCK_SIZE]) {
    Q4Block blk{};
    blk.scale = scale;
    for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
        int lo = std::clamp(static_cast<int>(q_vals[i]), -8, 7) + 8;
        int hi = std::clamp(static_cast<int>(q_vals[i + 16]), -8, 7) + 8;
        blk.qs[i] = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
    }
    return blk;
}

// Dequantize Q4_0 weight matrix [N, K] into FP32 [N, K]
inline void dequant_q4_to_fp32(int N, int K, const Q4Block* W_q4, float* W_fp32) {
    const int nb = K / Q4_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const Q4Block* w_row = W_q4 + static_cast<size_t>(n) * nb;
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        for (int b = 0; b < nb; ++b) {
            const float s = w_row[b].scale;
            const uint8_t* qs = w_row[b].qs;
            float* dst = out_row + b * Q4_BLOCK_SIZE;
            for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
                int lo = static_cast<int>(qs[i] & 0x0F) - 8;
                int hi = static_cast<int>(qs[i] >> 4) - 8;
                dst[i]      = static_cast<float>(lo) * s;
                dst[i + 16] = static_cast<float>(hi) * s;
            }
        }
    }
}

// Exact FP64-accumulated reference for Q4_0 MatMul: Y[M, N] = X[M, K] @ dequant(W_q4[N, K])^T
inline void ref_q4_matmul(
    int M, int N, int K,
    const float* X,
    const Q4Block* W_q4,
    float* Y_ref
) {
    const int nb = K / Q4_BLOCK_SIZE;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const Q4Block* w_row = W_q4 + static_cast<size_t>(n) * nb;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double s = static_cast<double>(w_row[b].scale);
                const float* xb = x_row + b * Q4_BLOCK_SIZE;
                const uint8_t* qb = w_row[b].qs;
                double block_sum = 0.0;
                for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
                    int lo = static_cast<int>(qb[i] & 0x0F) - 8;
                    int hi = static_cast<int>(qb[i] >> 4) - 8;
                    block_sum += static_cast<double>(xb[i]) * static_cast<double>(lo);
                    block_sum += static_cast<double>(xb[i + 16]) * static_cast<double>(hi);
                }
                acc += block_sum * s;
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

} // namespace northstar::oracle
