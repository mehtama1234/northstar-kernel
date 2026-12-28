#pragma once
// OCP Microscaling MXFP4 (E2M1 + E8M0 shared exponent) Oracle Reference
// Exact FP64-accumulated reference implementation, encoder, and FP32 dequantizer for:
//   Y[M, N] = X[M, K] @ dequant(W_mxfp4[N, K])^T
//
// Format (OCP Microscaling Formats v1.0 — MXFP4 E2M1):
//   - Block size: 32 weights
//   - 1 byte E8M0 shared scale (2^(e - 127), e in [0..254]; e=255 is NaN)
//   - 16 bytes packed 4-bit FP4 E2M1 nibbles (1 sign bit, 2 exponent bits bias 1, 1 mantissa bit):
//       Code 0..7  (+): {+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0}
//       Code 8..15 (-): {-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0}
//     * Low nibble  (qs[i] & 0x0F) encodes weight[i]      for i in [0..15]
//     * High nibble (qs[i] >> 4)   encodes weight[i + 16] for i in [0..15]
//   - Total: 17 bytes per 32 weights = 7.5294x smaller than FP32 (128 bytes per 32 weights)

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace northstar::oracle {

constexpr int MXFP4_BLOCK_SIZE = 32;

struct MXFP4Block {
    uint8_t shared_exp_e8m0;
    uint8_t qs[MXFP4_BLOCK_SIZE / 2]; // 16 bytes = 32 4-bit E2M1 nibbles
};

static_assert(sizeof(MXFP4Block) == 17,
              "MXFP4Block must be 17 bytes (1B E8M0 shared exponent + 16B packed E2M1 nibbles)");

// Exact OCP FP4 E2M1 lookup table (all 16 codes are finite)
inline constexpr float E2M1_DECODE_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact integer LUT: 2 * E2M1_DECODE_LUT[code] in [-12..12]
inline constexpr int8_t E2M1_X2_I8_LUT[16] = {
     0,  1,  2,  3,  4,  6,  8,  12,
     0, -1, -2, -3, -4, -6, -8, -12
};

// Unsigned offset LUT: 2 * E2M1_DECODE_LUT[code] + 12 in [0..24]
inline constexpr uint8_t E2M1_X2_U8_OFF12_LUT[16] = {
    12, 13, 14, 15, 16, 18, 20, 24,
    12, 11, 10,  9,  8,  6,  4,  0
};

// Exact OCP E8M0 shared scale decode: 2^(e - 127) for e in [0..254], NaN for e == 255
inline float decode_e8m0_mxfp4(uint8_t e) {
    if (e == 255u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float val;
    std::memcpy(&val, &bits, sizeof(float));
    return val;
}

// Exact OCP FP4 E2M1 decode (4-bit code in [0..15] -> FP32)
inline float decode_e2m1(uint8_t code) {
    return E2M1_DECODE_LUT[code & 0x0Fu];
}

// Exact OCP FP4 E2M1 encode (round-to-nearest-even, clamps to +/-6.0)
inline uint8_t encode_e2m1(float x) {
    if (std::isnan(x)) {
        return 0u;
    }
    const uint8_t sign = std::signbit(x) ? 0x08u : 0x00u;
    const float ax = std::fabs(x);
    uint8_t mag = 0u;
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    // Ties round to even code (LSB == 0: codes 0, 2, 4, 6).
    if (ax <= 0.25f) {
        mag = 0u; // 0.0
    } else if (ax < 0.75f) {
        mag = 1u; // 0.5
    } else if (ax <= 1.25f) {
        mag = 2u; // 1.0
    } else if (ax < 1.75f) {
        mag = 3u; // 1.5
    } else if (ax <= 2.5f) {
        mag = 4u; // 2.0
    } else if (ax < 3.5f) {
        mag = 5u; // 3.0
    } else if (ax <= 5.0f) {
        mag = 6u; // 4.0
    } else {
        mag = 7u; // 6.0
    }
    return static_cast<uint8_t>(sign | mag);
}

// Pack 32 FP32 weights into a single 17-byte MXFP4Block (E8M0 shared exponent + 32x E2M1 nibbles)
inline MXFP4Block pack_mxfp4_block(const float src[MXFP4_BLOCK_SIZE]) {
    MXFP4Block blk{};
    float amax = 0.0f;
    for (int i = 0; i < MXFP4_BLOCK_SIZE; ++i) {
        float a = std::fabs(src[i]);
        if (std::isfinite(a) && a > amax) {
            amax = a;
        }
    }

    if (amax == 0.0f) {
        blk.shared_exp_e8m0 = 127u; // scale = 1.0
        for (int i = 0; i < MXFP4_BLOCK_SIZE / 2; ++i) {
            blk.qs[i] = 0u;
        }
        return blk;
    }

    // Choose E8M0 power-of-two scale so max |w| / scale <= 6.0 (1.5 * 2^2) without clipping
    int exp2 = 0;
    float frac = std::frexp(amax, &exp2); // amax = frac * 2^exp2, frac in [0.5, 1.0)
    int e_max = exp2 - 1;                 // floor(log2(amax))
    int shared_unbiased = ((frac * 2.0f) > 1.5f) ? (e_max - 1) : (e_max - 2);
    int e8m0_int = std::clamp(shared_unbiased + 127, 0, 254);

    blk.shared_exp_e8m0 = static_cast<uint8_t>(e8m0_int);
    const float inv_scale = 1.0f / decode_e8m0_mxfp4(blk.shared_exp_e8m0);

    for (int i = 0; i < MXFP4_BLOCK_SIZE / 2; ++i) {
        uint8_t lo = encode_e2m1(src[i] * inv_scale);
        uint8_t hi = encode_e2m1(src[i + 16] * inv_scale);
        blk.qs[i] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
    return blk;
}

// Pack an entire [N, K] row-major FP32 weight matrix into [N, K/32] MXFP4Blocks
inline void pack_mxfp4(int N, int K, const float* W_fp32, MXFP4Block* W_mxfp4) {
    const int nb = K / MXFP4_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        MXFP4Block* dst_row = W_mxfp4 + static_cast<size_t>(n) * nb;
        for (int b = 0; b < nb; ++b) {
            dst_row[b] = pack_mxfp4_block(w_row + b * MXFP4_BLOCK_SIZE);
        }
    }
}

// Dequantize MXFP4 weight matrix [N, K] into FP32 [N, K]
inline void dequant_mxfp4_to_fp32(int N, int K, const MXFP4Block* W_mxfp4, float* W_fp32) {
    const int nb = K / MXFP4_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const MXFP4Block* w_row = W_mxfp4 + static_cast<size_t>(n) * nb;
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        for (int b = 0; b < nb; ++b) {
            const float s = decode_e8m0_mxfp4(w_row[b].shared_exp_e8m0);
            const uint8_t* qs = w_row[b].qs;
            float* dst = out_row + b * MXFP4_BLOCK_SIZE;
            for (int i = 0; i < MXFP4_BLOCK_SIZE / 2; ++i) {
                dst[i]      = E2M1_DECODE_LUT[qs[i] & 0x0Fu] * s;
                dst[i + 16] = E2M1_DECODE_LUT[qs[i] >> 4] * s;
            }
        }
    }
}

// Exact FP64-accumulated reference for MXFP4 MatMul:
//   Y[M, N] = X[M, K] @ dequant(W_mxfp4[N, K])^T
inline void ref_mxfp4_matmul_fp64(
    int M, int N, int K,
    const float* X,
    const MXFP4Block* W_mxfp4,
    float* Y_ref
) {
    const int nb = K / MXFP4_BLOCK_SIZE;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const MXFP4Block* w_row = W_mxfp4 + static_cast<size_t>(n) * nb;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double s = static_cast<double>(decode_e8m0_mxfp4(w_row[b].shared_exp_e8m0));
                const float* xb = x_row + b * MXFP4_BLOCK_SIZE;
                const uint8_t* qb = w_row[b].qs;
                double block_sum = 0.0;
                for (int i = 0; i < MXFP4_BLOCK_SIZE / 2; ++i) {
                    block_sum += static_cast<double>(xb[i]) * static_cast<double>(E2M1_DECODE_LUT[qb[i] & 0x0Fu]);
                    block_sum += static_cast<double>(xb[i + 16]) * static_cast<double>(E2M1_DECODE_LUT[qb[i] >> 4]);
                }
                acc += block_sum * s;
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

} // namespace northstar::oracle
