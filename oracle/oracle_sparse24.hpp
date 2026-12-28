#pragma once
// 2:4 Structured Sparsity + Q8_0 Block Quantization Oracle Reference
// Exact FP64-accumulated dense-equivalent reference implementation, packer, and FP32 dequantizer for:
//   Y[M, N] = X[M, K] @ dequant(W_s24[N, K])^T
//
// Format (Sparse24Q8Block):
//   - Covers 32 original weights = 8 consecutive groups of 4 weights.
//   - Enforces exact 2:4 structured sparsity: in every group of 4 consecutive weights,
//     exactly 2 are non-zero (top-2 by magnitude) and 2 are zero (50% fewer MACs).
//   - Layout:
//       float  scale;   //  4 bytes: max(|active_16|) / 127.0f
//       int8_t nz[16];  // 16 bytes: 16 quantized non-zero int8 weights in [-127, 127]
//       uint8_t idx[8]; //  8 bytes: 1 byte per group g in [0..7]:
//                       //   low nibble  = 4 * (g & 3) + p0  (p0 in 0..3, lane-local shuffle index)
//                       //   high nibble = 4 * (g & 3) + p1  (p1 in 0..3, p0 < p1)
//     Total = 28 bytes / 32 original weights vs 128 bytes FP32 = 4.5714x compression!

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace northstar::oracle {

constexpr int SPARSE24_BLOCK_SIZE = 32;
constexpr int SPARSE24_NZ_PER_BLOCK = 16;
constexpr int SPARSE24_GROUPS_PER_BLOCK = 8;

struct Sparse24Q8Block {
    float scale;
    int8_t nz[SPARSE24_NZ_PER_BLOCK];
    uint8_t idx[SPARSE24_GROUPS_PER_BLOCK];
};

static_assert(sizeof(Sparse24Q8Block) == 28,
              "Sparse24Q8Block must be 28 bytes (4B scale + 16B int8 nz + 8B 2:4 indices = 4.57x vs FP32)");

// Prune 32 FP32 weights to exact 2:4 structured sparsity (top-2 by |w| per group of 4)
// and quantize the 16 surviving non-zero weights to symmetric int8 in [-127, 127].
inline Sparse24Q8Block pack_sparse24_q8_block(const float src[SPARSE24_BLOCK_SIZE]) {
    Sparse24Q8Block blk{};
    float active[SPARSE24_NZ_PER_BLOCK];
    float amax = 0.0f;

    for (int g = 0; g < SPARSE24_GROUPS_PER_BLOCK; ++g) {
        const float* grp = src + g * 4;
        // Find top-2 indices by magnitude (deterministic tie-break: smaller index wins)
        int best0 = 0;
        float abs0 = std::abs(grp[0]);
        for (int i = 1; i < 4; ++i) {
            float a = std::abs(grp[i]);
            if (a > abs0) {
                abs0 = a;
                best0 = i;
            }
        }
        int best1 = (best0 == 0) ? 1 : 0;
        float abs1 = std::abs(grp[best1]);
        for (int i = 0; i < 4; ++i) {
            if (i == best0) continue;
            float a = std::abs(grp[i]);
            if (a > abs1) {
                abs1 = a;
                best1 = i;
            }
        }
        int p0 = std::min(best0, best1);
        int p1 = std::max(best0, best1);

        active[2 * g + 0] = grp[p0];
        active[2 * g + 1] = grp[p1];
        amax = std::max(amax, std::max(std::abs(grp[p0]), std::abs(grp[p1])));

        // Store lane-local shuffle indices (0..15) in low/high nibbles so AVX2 unpacklo_epi8
        // produces the exact pshufb control mask for both 16-byte halves with zero LUT lookups.
        const uint8_t lane_off = static_cast<uint8_t>(4 * (g & 3));
        const uint8_t s0 = static_cast<uint8_t>(lane_off + p0);
        const uint8_t s1 = static_cast<uint8_t>(lane_off + p1);
        blk.idx[g] = static_cast<uint8_t>((s0 & 0x0Fu) | ((s1 & 0x0Fu) << 4));
    }

    blk.scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int i = 0; i < SPARSE24_NZ_PER_BLOCK; ++i) {
        int q = static_cast<int>(std::lround(active[i] * inv_scale));
        blk.nz[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
    return blk;
}

// Pack FP32 weight matrix [N, K] (K divisible by 32) into Sparse24Q8Block [N, K / 32].
inline void pack_sparse24_q8(int N, int K, const float* W_fp32, Sparse24Q8Block* W_s24) {
    const int nb = K / SPARSE24_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        Sparse24Q8Block* dst_row = W_s24 + static_cast<size_t>(n) * nb;
        for (int b = 0; b < nb; ++b) {
            dst_row[b] = pack_sparse24_q8_block(w_row + b * SPARSE24_BLOCK_SIZE);
        }
    }
}

// Dequantize Sparse24Q8Block [N, K / 32] into dense FP32 [N, K] (pruned entries are exact 0.0f).
inline void dequant_sparse24_to_fp32(int N, int K, const Sparse24Q8Block* W_s24, float* W_fp32) {
    std::memset(W_fp32, 0, static_cast<size_t>(N) * K * sizeof(float));
    const int nb = K / SPARSE24_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const Sparse24Q8Block* w_row = W_s24 + static_cast<size_t>(n) * nb;
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        for (int b = 0; b < nb; ++b) {
            const Sparse24Q8Block& blk = w_row[b];
            const float s = blk.scale;
            float* dst = out_row + b * SPARSE24_BLOCK_SIZE;
            for (int g = 0; g < SPARSE24_GROUPS_PER_BLOCK; ++g) {
                const int p0 = static_cast<int>(blk.idx[g] & 0x03u);
                const int p1 = static_cast<int>((blk.idx[g] >> 4) & 0x03u);
                dst[4 * g + p0] = static_cast<float>(blk.nz[2 * g + 0]) * s;
                dst[4 * g + p1] = static_cast<float>(blk.nz[2 * g + 1]) * s;
            }
        }
    }
}

// Exact FP64 dense-equivalent oracle for 2:4 Sparse Q8_0 MatMul:
//   Y_ref[M, N] = X[M, K] @ dequant(W_s24[N, K])^T
inline void ref_sparse24_matmul_fp64(
    int M, int N, int K,
    const float* X,
    const Sparse24Q8Block* W_s24,
    float* Y_ref
) {
    const int nb = K / SPARSE24_BLOCK_SIZE;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const Sparse24Q8Block* w_row = W_s24 + static_cast<size_t>(n) * nb;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const Sparse24Q8Block& blk = w_row[b];
                const double s = static_cast<double>(blk.scale);
                const float* xb = x_row + b * SPARSE24_BLOCK_SIZE;
                double block_sum = 0.0;
                for (int g = 0; g < SPARSE24_GROUPS_PER_BLOCK; ++g) {
                    const int p0 = static_cast<int>(blk.idx[g] & 0x03u);
                    const int p1 = static_cast<int>((blk.idx[g] >> 4) & 0x03u);
                    block_sum += static_cast<double>(xb[4 * g + p0]) * static_cast<double>(blk.nz[2 * g + 0]);
                    block_sum += static_cast<double>(xb[4 * g + p1]) * static_cast<double>(blk.nz[2 * g + 1]);
                }
                acc += block_sum * s;
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

} // namespace northstar::oracle
