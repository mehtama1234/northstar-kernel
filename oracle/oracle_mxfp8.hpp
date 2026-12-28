#pragma once
// OCP Microscaling MXFP8 (E4M3 + E8M0 shared exponent) Oracle Reference
// Exact FP64-accumulated reference implementation, encoder, and FP32 dequantizer for:
//   Y[M, N] = X[M, K] @ dequant(W_mxfp8[N, K])^T
//
// Format (OCP Microscaling Formats v1.0 — MXFP8 E4M3):
//   - Block size: 32 weights
//   - 1 byte E8M0 shared scale (2^(e - 127), e in [0..254]; e=255 is NaN)
//   - 32 bytes FP8 E4M3 elements (1 sign bit, 4 exponent bits bias 7, 3 mantissa bits)
//     * Normal (1 <= E <= 15, excluding E=15,M=7): (-1)^S * 2^(E - 7) * (1 + M / 8)
//     * Subnormal (E == 0, M != 0):                (-1)^S * 2^(-6) * (M / 8) = (-1)^S * M * 2^(-9)
//     * Zero (E == 0, M == 0):                     (-1)^S * 0.0
//     * NaN (0x7F, 0xFF):                          avoided on encode (clamped to max finite +/-448.0)
//   - Total: 33 bytes per 32 weights = 3.8788x smaller than FP32 (128 bytes per 32 weights)

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace northstar::oracle {

constexpr int MXFP8_BLOCK_SIZE = 32;

struct MXFP8Block {
    uint8_t shared_exp_e8m0;
    uint8_t fp8[MXFP8_BLOCK_SIZE];
};

static_assert(sizeof(MXFP8Block) == 33,
              "MXFP8Block must be 33 bytes (1B E8M0 shared exponent + 32B FP8 E4M3)");

// Exact OCP E8M0 shared scale decode: 2^(e - 127) for e in [0..254], NaN for e == 255
inline float decode_e8m0(uint8_t e) {
    if (e == 255u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float val;
    std::memcpy(&val, &bits, sizeof(float));
    return val;
}

// Exact OCP FP8 E4M3 decode (1 sign, 4 exp bias 7, 3 mantissa; 0x7F/0xFF = NaN)
inline float decode_e4m3(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;

    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    float abs_val;
    if (exp == 0u) {
        // Zero (mant == 0) or subnormal: mant * 2^(-9)
        abs_val = static_cast<float>(mant) * (1.0f / 512.0f);
    } else {
        // Normal: 2^(exp - 7) * (1 + mant / 8)
        uint32_t f_bits = ((exp + 120u) << 23) | (mant << 20);
        std::memcpy(&abs_val, &f_bits, sizeof(float));
    }

    uint32_t out_bits;
    std::memcpy(&out_bits, &abs_val, sizeof(float));
    out_bits |= sign;
    float out;
    std::memcpy(&out, &out_bits, sizeof(float));
    return out;
}

// Exact OCP FP8 E4M3 encode (round-to-nearest-even, clamps to +/-448.0, never emits 0x7F/0xFF NaN)
inline uint8_t encode_e4m3(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    if (!std::isfinite(x)) {
        // Avoid emitting NaN (0x7F/0xFF); clamp to max finite magnitude 448.0 (0x7E)
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    const float ax = std::fabs(x);
    if (ax == 0.0f) {
        return sign;
    }
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }

    // Subnormal range: ax < 2^(-6) = 0.015625
    if (ax < 0.015625f) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (m <= 0) {
            return sign;
        }
        if (m >= 8) {
            // Rounds up to smallest normal: E=1, M=0 (2^-6)
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }

    // Normal range: 2^(-6) <= ax < 448.0
    int exp2 = 0;
    float frac = std::frexp(ax, &exp2); // ax = frac * 2^exp2, frac in [0.5, 1.0)
    int e4 = (exp2 - 1) + 7;            // unbiased exp + bias(7)
    int m = static_cast<int>(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
    if (m == 8) {
        m = 0;
        e4 += 1;
    }
    // Never emit 0x7F (E=15, M=7)
    if (e4 > 15 || (e4 == 15 && m >= 7)) {
        e4 = 15;
        m = 6;
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e4) << 3) | static_cast<uint8_t>(m));
}

// Pack 32 FP32 weights into a single 33-byte MXFP8Block (E8M0 shared exponent + 32x E4M3)
inline MXFP8Block pack_mxfp8_block(const float src[MXFP8_BLOCK_SIZE]) {
    MXFP8Block blk{};
    float amax = 0.0f;
    for (int i = 0; i < MXFP8_BLOCK_SIZE; ++i) {
        float a = std::fabs(src[i]);
        if (std::isfinite(a) && a > amax) {
            amax = a;
        }
    }

    if (amax == 0.0f) {
        blk.shared_exp_e8m0 = 127u; // scale = 1.0
        for (int i = 0; i < MXFP8_BLOCK_SIZE; ++i) {
            blk.fp8[i] = 0u;
        }
        return blk;
    }

    // Choose E8M0 power-of-two scale so max |w| / scale <= 448.0 (1.75 * 2^8) without clipping
    int exp2 = 0;
    float frac = std::frexp(amax, &exp2); // amax = frac * 2^exp2, frac in [0.5, 1.0)
    int e_max = exp2 - 1;                 // floor(log2(amax))
    // If significand (2*frac) > 1.75, bump shared_exp by +1 so amax / scale <= 256 < 448
    int shared_unbiased = ((frac * 2.0f) > 1.75f) ? (e_max - 7) : (e_max - 8);
    int e8m0_int = std::clamp(shared_unbiased + 127, 0, 254);

    blk.shared_exp_e8m0 = static_cast<uint8_t>(e8m0_int);
    const float scale = decode_e8m0(blk.shared_exp_e8m0);

    for (int i = 0; i < MXFP8_BLOCK_SIZE; ++i) {
        blk.fp8[i] = encode_e4m3(src[i] / scale);
    }
    return blk;
}

// Pack an entire [N, K] row-major FP32 weight matrix into [N, K/32] MXFP8Blocks
inline void pack_mxfp8(int N, int K, const float* W_fp32, MXFP8Block* W_mxfp8) {
    const int nb = K / MXFP8_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        MXFP8Block* dst_row = W_mxfp8 + static_cast<size_t>(n) * nb;
        for (int b = 0; b < nb; ++b) {
            dst_row[b] = pack_mxfp8_block(w_row + b * MXFP8_BLOCK_SIZE);
        }
    }
}

// Dequantize MXFP8 weight matrix [N, K] into FP32 [N, K]
inline void dequant_mxfp8_to_fp32(int N, int K, const MXFP8Block* W_mxfp8, float* W_fp32) {
    const int nb = K / MXFP8_BLOCK_SIZE;
    for (int n = 0; n < N; ++n) {
        const MXFP8Block* w_row = W_mxfp8 + static_cast<size_t>(n) * nb;
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        for (int b = 0; b < nb; ++b) {
            const float s = decode_e8m0(w_row[b].shared_exp_e8m0);
            const uint8_t* fp8 = w_row[b].fp8;
            float* dst = out_row + b * MXFP8_BLOCK_SIZE;
            for (int i = 0; i < MXFP8_BLOCK_SIZE; ++i) {
                dst[i] = decode_e4m3(fp8[i]) * s;
            }
        }
    }
}

// Exact FP64-accumulated reference for MXFP8 MatMul:
//   Y[M, N] = X[M, K] @ dequant(W_mxfp8[N, K])^T
inline void ref_mxfp8_matmul_fp64(
    int M, int N, int K,
    const float* X,
    const MXFP8Block* W_mxfp8,
    float* Y_ref
) {
    const int nb = K / MXFP8_BLOCK_SIZE;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const MXFP8Block* w_row = W_mxfp8 + static_cast<size_t>(n) * nb;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double s = static_cast<double>(decode_e8m0(w_row[b].shared_exp_e8m0));
                const float* xb = x_row + b * MXFP8_BLOCK_SIZE;
                const uint8_t* fp8 = w_row[b].fp8;
                double block_sum = 0.0;
                for (int i = 0; i < MXFP8_BLOCK_SIZE; ++i) {
                    block_sum += static_cast<double>(xb[i]) * static_cast<double>(decode_e4m3(fp8[i]));
                }
                acc += block_sum * s;
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

} // namespace northstar::oracle
