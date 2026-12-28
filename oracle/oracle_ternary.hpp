#pragma once
// BitNet b1.58 Ternary ({-1, 0, +1}) 2-Bit Packed Block Quantization Oracle Reference
// Exact FP64-accumulated reference implementation, packer, and FP32 dequantizer for:
//   Y[M, N] = X[M, K] @ dequant(W_t128[N, K])^T
//
// Format (TernaryBlock128):
//   - Block size: 128 ternary weights in {-1, 0, +1}
//   - 1 float32 scale (4 bytes) + 32 packed bytes (4 weights/byte, 2 bits/weight) = 36 bytes/block
//     (14.222x smaller than FP32's 512 bytes per 128 weights; 2.222x smaller than Q4_0's 80 bytes)
//   - 2-bit unsigned encoding u = w + 1:
//       00 (0) -> -1
//       01 (1) ->  0
//       10 (2) -> +1
//   - Planar AVX2-friendly byte layout for byte i in [0..31]:
//       bits [1:0] -> weight[i +  0]
//       bits [3:2] -> weight[i + 32]
//       bits [5:4] -> weight[i + 64]
//       bits [7:6] -> weight[i + 96]

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace northstar::oracle {

constexpr int TERNARY_BLOCK_SIZE = 128;

struct TernaryBlock128 {
    float scale;
    uint8_t qs[TERNARY_BLOCK_SIZE / 4]; // 32 bytes = 128 2-bit ternary weights
};

static_assert(sizeof(TernaryBlock128) == 36,
              "TernaryBlock128 must be 36 bytes (4B scale + 32B packed 2-bit ternary codes)");

// Pack 128 ternary values in {-1, 0, +1} + block scale into a TernaryBlock128
inline TernaryBlock128 pack_ternary128_block(float scale, const int8_t t_vals[TERNARY_BLOCK_SIZE]) {
    TernaryBlock128 blk{};
    blk.scale = scale;
    for (int i = 0; i < 32; ++i) {
        uint8_t c0 = static_cast<uint8_t>(std::clamp(static_cast<int>(t_vals[i +  0]), -1, 1) + 1);
        uint8_t c1 = static_cast<uint8_t>(std::clamp(static_cast<int>(t_vals[i + 32]), -1, 1) + 1);
        uint8_t c2 = static_cast<uint8_t>(std::clamp(static_cast<int>(t_vals[i + 64]), -1, 1) + 1);
        uint8_t c3 = static_cast<uint8_t>(std::clamp(static_cast<int>(t_vals[i + 96]), -1, 1) + 1);
        blk.qs[i] = static_cast<uint8_t>((c0 & 0x03u) |
                                         ((c1 & 0x03u) << 2) |
                                         ((c2 & 0x03u) << 4) |
                                         ((c3 & 0x03u) << 6));
    }
    return blk;
}

// Quantize & pack FP32 weight matrix [N, K] into TernaryBlock128 [N, K / 128]
// using BitNet b1.58 absmean scaling: scale = mean(|w|), q = clamp(round(w / scale), -1, +1)
inline void pack_ternary128(int N, int K, const float* W_fp32, TernaryBlock128* W_t128) {
    const int nb = K / TERNARY_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        TernaryBlock128* dst_row = W_t128 + static_cast<size_t>(n) * nb;
        for (int b = 0; b < nb; ++b) {
            const float* src = w_row + b * TERNARY_BLOCK_SIZE;
            double abs_sum = 0.0;
            for (int i = 0; i < TERNARY_BLOCK_SIZE; ++i) {
                abs_sum += std::abs(static_cast<double>(src[i]));
            }
            float scale = static_cast<float>(abs_sum / static_cast<double>(TERNARY_BLOCK_SIZE));
            float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
            int8_t t_vals[TERNARY_BLOCK_SIZE];
            for (int i = 0; i < TERNARY_BLOCK_SIZE; ++i) {
                int q = static_cast<int>(std::lround(src[i] * inv_scale));
                t_vals[i] = static_cast<int8_t>(std::clamp(q, -1, 1));
            }
            dst_row[b] = pack_ternary128_block(scale, t_vals);
        }
    }
}

// Dequantize TernaryBlock128 weight matrix [N, K / 128] into FP32 [N, K]
inline void dequant_ternary128_to_fp32(int N, int K, const TernaryBlock128* W_t128, float* W_fp32) {
    const int nb = K / TERNARY_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const TernaryBlock128* w_row = W_t128 + static_cast<size_t>(n) * nb;
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        for (int b = 0; b < nb; ++b) {
            const float s = w_row[b].scale;
            const uint8_t* qs = w_row[b].qs;
            float* dst = out_row + b * TERNARY_BLOCK_SIZE;
            for (int i = 0; i < 32; ++i) {
                const uint8_t byte = qs[i];
                int w0 = static_cast<int>((byte >> 0) & 0x03u) - 1;
                int w1 = static_cast<int>((byte >> 2) & 0x03u) - 1;
                int w2 = static_cast<int>((byte >> 4) & 0x03u) - 1;
                int w3 = static_cast<int>((byte >> 6) & 0x03u) - 1;
                dst[i +  0] = static_cast<float>(w0) * s;
                dst[i + 32] = static_cast<float>(w1) * s;
                dst[i + 64] = static_cast<float>(w2) * s;
                dst[i + 96] = static_cast<float>(w3) * s;
            }
        }
    }
}

// Exact FP64-accumulated reference for BitNet b1.58 Ternary MatMul:
//   Y_ref[M, N] = X[M, K] @ dequant(W_t128[N, K])^T
inline void ref_ternary_matmul_fp64(
    int M, int N, int K,
    const float* X,
    const TernaryBlock128* W_t128,
    float* Y_ref
) {
    const int nb = K / TERNARY_BLOCK_SIZE;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const TernaryBlock128* w_row = W_t128 + static_cast<size_t>(n) * nb;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double s = static_cast<double>(w_row[b].scale);
                const float* xb = x_row + b * TERNARY_BLOCK_SIZE;
                const uint8_t* qb = w_row[b].qs;
                double block_sum = 0.0;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t byte = qb[i];
                    int w0 = static_cast<int>((byte >> 0) & 0x03u) - 1;
                    int w1 = static_cast<int>((byte >> 2) & 0x03u) - 1;
                    int w2 = static_cast<int>((byte >> 4) & 0x03u) - 1;
                    int w3 = static_cast<int>((byte >> 6) & 0x03u) - 1;
                    block_sum += static_cast<double>(xb[i +  0]) * static_cast<double>(w0);
                    block_sum += static_cast<double>(xb[i + 32]) * static_cast<double>(w1);
                    block_sum += static_cast<double>(xb[i + 64]) * static_cast<double>(w2);
                    block_sum += static_cast<double>(xb[i + 96]) * static_cast<double>(w3);
                }
                acc += block_sum * s;
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

} // namespace northstar::oracle
