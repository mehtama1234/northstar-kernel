#pragma once
// v45_q2_g64_lut:
// Ultra-Low-Bit 2-Bit Asymmetric Group-64 (Q2_G64) Quantized Linear Kernel.
//
// Format (20 bytes / 64 weights = 2.50 bits/weight = 12.80x compression vs FP32):
//   - Q2_GROUP_SIZE = 64 weights per group
//   - Q2G64Block (20 bytes, packed, zero padding):
//       * scale_f16 (uint16_t, 2 bytes): IEEE-754 FP16 scale via hardware F16C
//       * zero_f16  (uint16_t, 2 bytes): IEEE-754 FP16 zero-point / min offset via F16C
//       * qs[16]    (uint8_t[16], 16 bytes): 64 x 2-bit unsigned codes q in {0, 1, 2, 3}
//         4 weights packed per byte in AVX2 lane-friendly planar order:
//           - Bytes 0..7  (lane l=0..7): plane p=0..3 holds weight (p*8 + l) at bits [2p+1 : 2p]
//           - Bytes 8..15 (lane l=0..7): plane p=0..3 holds weight (32 + p*8 + l) at bits [2p+1 : 2p]
//   - Exact dequantization formula:
//       w = zero + q * scale   (4-entry LUT: lut = {zero, zero+scale, zero+2*scale, zero+3*scale})
//
// Micro-kernels:
//   - Decode GEMV (M == 1): 1x4 register-blocked AVX2+FMA with single 128-bit load per 64 weights,
//     4-entry LUT via `_mm256_permutevar8x32_ps` (1 uop/8 weights), L1 prefetch + OpenMP 4T.
//   - Prefill GEMM (M > 1): L1d K-tiled (BK=64 = 1 group) AVX2 2-bit LUT unpack + 8x8 transpose
//     into 4 KiB L1d panel + 6x16 outer-product FMA micro-kernel (2x K-unrolled) + OpenMP 4T.
//   - Full arbitrary-shape support (odd M, N, and non-multiple-of-64 K) with zero OOB reads —
//     ASan+UBSan clean.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v45 {

constexpr int Q2_GROUP_SIZE = 64;

inline uint16_t f32_to_f16(float x) {
    __m128i h = _mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(h) & 0xFFFF);
}

inline float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

struct Q2G64Block {
    uint16_t scale_f16;
    uint16_t zero_f16;
    uint8_t  qs[16];
};
static_assert(sizeof(Q2G64Block) == 20, "Q2G64Block must be exactly 20 bytes (12.80x vs FP32)");

struct Q2G64Matrix {
    int N = 0;
    int K = 0;
    int ng = 0; // (K + 63) / 64
    std::vector<Q2G64Block> blocks; // [N, ng]

    size_t total_bytes() const {
        return blocks.size() * sizeof(Q2G64Block);
    }
};

// Quantize FP32 weights W[N, K] into Group-64 Asymmetric 2-Bit (q in {0, 1, 2, 3})
inline Q2G64Matrix pack_q2_g64(int N, int K, const float* W_fp32) {
    Q2G64Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.ng = (K + Q2_GROUP_SIZE - 1) / Q2_GROUP_SIZE;
    mat.blocks.resize(static_cast<size_t>(N) * mat.ng);

    #pragma omp parallel for schedule(static) if(N >= 64)
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        Q2G64Block* b_row = mat.blocks.data() + static_cast<size_t>(n) * mat.ng;

        for (int g = 0; g < mat.ng; ++g) {
            const int k0 = g * Q2_GROUP_SIZE;
            const int len = std::min(Q2_GROUP_SIZE, K - k0);

            float w_min = w_row[k0];
            float w_max = w_row[k0];
            for (int i = 1; i < len; ++i) {
                float v = w_row[k0 + i];
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }

            const float raw_scale = (w_max - w_min) / 3.0f;
            const uint16_t s16 = (raw_scale > 1e-12f) ? f32_to_f16(raw_scale) : 0u;
            const uint16_t z16 = f32_to_f16(w_min);
            const float s = f16_to_f32(s16);
            const float z = f16_to_f32(z16);
            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;

            Q2G64Block& blk = b_row[g];
            blk.scale_f16 = s16;
            blk.zero_f16  = z16;
            std::memset(blk.qs, 0, sizeof(blk.qs));

            for (int half = 0; half < 2; ++half) {
                for (int plane = 0; plane < 4; ++plane) {
                    const int shift = plane * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        const int idx = half * 32 + plane * 8 + lane;
                        uint8_t q = 0u;
                        if (idx < len && s > 0.0f) {
                            int qi = static_cast<int>(std::nearbyint((w_row[k0 + idx] - z) * inv_s));
                            q = static_cast<uint8_t>(std::clamp(qi, 0, 3));
                        }
                        blk.qs[half * 8 + lane] = static_cast<uint8_t>(
                            blk.qs[half * 8 + lane] | (q << shift));
                    }
                }
            }
        }
    }
    return mat;
}

// Dequantize Q2G64Matrix back to FP32 [N, K] (exact 4-entry LUT reference)
inline void dequant_q2_g64_to_fp32(const Q2G64Matrix& mat, float* W_fp32) {
    const int N = mat.N, K = mat.K, ng = mat.ng;
    for (int n = 0; n < N; ++n) {
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        const Q2G64Block* b_row = mat.blocks.data() + static_cast<size_t>(n) * ng;
        for (int g = 0; g < ng; ++g) {
            const int k0 = g * Q2_GROUP_SIZE;
            const int len = std::min(Q2_GROUP_SIZE, K - k0);
            const Q2G64Block& blk = b_row[g];
            const float s = f16_to_f32(blk.scale_f16);
            const float z = f16_to_f32(blk.zero_f16);
            const float lut[4] = {z, z + s, z + 2.0f * s, z + 3.0f * s};

            for (int half = 0; half < 2; ++half) {
                for (int plane = 0; plane < 4; ++plane) {
                    const int shift = plane * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        const int idx = half * 32 + plane * 8 + lane;
                        if (idx < len) {
                            uint8_t q = (blk.qs[half * 8 + lane] >> shift) & 0x03u;
                            out_row[k0 + idx] = lut[q];
                        }
                    }
                }
            }
        }
    }
}

// Exact FP64 reference: Y[M, N] = X[M, K] @ dequant(W_q2_g64[N, K])^T
inline void ref_q2_g64_matmul_fp64(
    int M,
    const Q2G64Matrix& mat,
    const float* X,
    float* Y_ref
) {
    const int N = mat.N, K = mat.K, ng = mat.ng;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const Q2G64Block* b_row = mat.blocks.data() + static_cast<size_t>(n) * ng;
            double acc = 0.0;
            for (int g = 0; g < ng; ++g) {
                const int k0 = g * Q2_GROUP_SIZE;
                const int len = std::min(Q2_GROUP_SIZE, K - k0);
                const Q2G64Block& blk = b_row[g];
                const double s = static_cast<double>(f16_to_f32(blk.scale_f16));
                const double z = static_cast<double>(f16_to_f32(blk.zero_f16));
                const double lut[4] = {z, z + s, z + 2.0 * s, z + 3.0 * s};
                for (int half = 0; half < 2; ++half) {
                    for (int plane = 0; plane < 4; ++plane) {
                        const int shift = plane * 2;
                        for (int lane = 0; lane < 8; ++lane) {
                            const int idx = half * 32 + plane * 8 + lane;
                            if (idx < len) {
                                uint8_t q = (blk.qs[half * 8 + lane] >> shift) & 0x03u;
                                acc += static_cast<double>(x_row[k0 + idx]) * lut[q];
                            }
                        }
                    }
                }
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

// ============================================================================
// Internal AVX2 Helpers
// ============================================================================

inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline void transpose8x8_ps(
    __m256& r0, __m256& r1, __m256& r2, __m256& r3,
    __m256& r4, __m256& r5, __m256& r6, __m256& r7
) {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Build 4-entry AVX2 LUT: {z, z+s, z+2s, z+3s, 0, 0, 0, 0} from FP16 scale & zero
static inline __m256 make_q2_lut_avx2(uint16_t scale_f16, uint16_t zero_f16) {
    const float s = f16_to_f32(scale_f16);
    const float z = f16_to_f32(zero_f16);
    return _mm256_setr_ps(z, z + s, z + 2.0f * s, z + 3.0f * s, 0.0f, 0.0f, 0.0f, 0.0f);
}

// Unpack 64 2-bit weights (1 Q2G64Block) into aligned float[64] using AVX2 4-entry LUT
inline void unpack_group64_to_fp32_avx2(
    const Q2G64Block& blk,
    float* dst64,
    const __m256i mask3
) {
    const __m256 lut = make_q2_lut_avx2(blk.scale_f16, blk.zero_f16);
    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    const __m256i p0 = _mm256_cvtepu8_epi32(raw16);
    const __m256i p1 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw16, 8));

    _mm256_store_ps(dst64 +  0, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(p0, mask3)));
    _mm256_store_ps(dst64 +  8, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p0, 2), mask3)));
    _mm256_store_ps(dst64 + 16, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p0, 4), mask3)));
    _mm256_store_ps(dst64 + 24, _mm256_permutevar8x32_ps(lut, _mm256_srli_epi32(p0, 6)));

    _mm256_store_ps(dst64 + 32, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(p1, mask3)));
    _mm256_store_ps(dst64 + 40, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p1, 2), mask3)));
    _mm256_store_ps(dst64 + 48, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p1, 4), mask3)));
    _mm256_store_ps(dst64 + 56, _mm256_permutevar8x32_ps(lut, _mm256_srli_epi32(p1, 6)));
}

// AVX2 4-entry LUT dot product of 64 FP32 activations (preloaded in x0..x7) with 1 Q2G64Block
static inline __m256 dot64_x_q2_lut_avx2(
    const __m256 x0, const __m256 x1, const __m256 x2, const __m256 x3,
    const __m256 x4, const __m256 x5, const __m256 x6, const __m256 x7,
    const Q2G64Block& blk,
    const __m256i mask3,
    __m256 acc
) {
    const __m256 lut = make_q2_lut_avx2(blk.scale_f16, blk.zero_f16);
    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    const __m256i p0 = _mm256_cvtepu8_epi32(raw16);
    const __m256i p1 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw16, 8));

    __m256 a0 = _mm256_fmadd_ps(x0, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(p0, mask3)), acc);
    __m256 a1 = _mm256_mul_ps(x1, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p0, 2), mask3)));
    a0 = _mm256_fmadd_ps(x2, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p0, 4), mask3)), a0);
    a1 = _mm256_fmadd_ps(x3, _mm256_permutevar8x32_ps(lut, _mm256_srli_epi32(p0, 6)), a1);

    a0 = _mm256_fmadd_ps(x4, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(p1, mask3)), a0);
    a1 = _mm256_fmadd_ps(x5, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p1, 2), mask3)), a1);
    a0 = _mm256_fmadd_ps(x6, _mm256_permutevar8x32_ps(lut, _mm256_and_si256(_mm256_srli_epi32(p1, 4), mask3)), a0);
    a1 = _mm256_fmadd_ps(x7, _mm256_permutevar8x32_ps(lut, _mm256_srli_epi32(p1, 6)), a1);
    return _mm256_add_ps(a0, a1);
}

// Tail dot product for K % 64 != 0 (zero OOB reads on x_row)
static inline float q2_tail_dot_scalar(const Q2G64Block& blk, const float* x_tail, int len) {
    const float s = f16_to_f32(blk.scale_f16);
    const float z = f16_to_f32(blk.zero_f16);
    const float lut[4] = {z, z + s, z + 2.0f * s, z + 3.0f * s};
    float gdot = 0.0f;
    for (int half = 0; half < 2; ++half) {
        for (int plane = 0; plane < 4; ++plane) {
            const int shift = plane * 2;
            for (int lane = 0; lane < 8; ++lane) {
                const int idx = half * 32 + plane * 8 + lane;
                if (idx < len) {
                    uint8_t q = (blk.qs[half * 8 + lane] >> shift) & 0x03u;
                    gdot += x_tail[idx] * lut[q];
                }
            }
        }
    }
    return gdot;
}

// Single-row AVX2 dot product (handles arbitrary K including non-64 K)
inline float q2_dot_row_avx2(const Q2G64Matrix& mat, int n, const float* x_row) {
    const int K = mat.K;
    const int ng = mat.ng;
    const int full_g = K / Q2_GROUP_SIZE;
    const Q2G64Block* b_row = mat.blocks.data() + static_cast<size_t>(n) * ng;
    const __m256i mask3 = _mm256_set1_epi32(0x03);

    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < full_g; ++g) {
        const float* xg = x_row + g * Q2_GROUP_SIZE;
        acc = dot64_x_q2_lut_avx2(
            _mm256_loadu_ps(xg +  0), _mm256_loadu_ps(xg +  8),
            _mm256_loadu_ps(xg + 16), _mm256_loadu_ps(xg + 24),
            _mm256_loadu_ps(xg + 32), _mm256_loadu_ps(xg + 40),
            _mm256_loadu_ps(xg + 48), _mm256_loadu_ps(xg + 56),
            b_row[g], mask3, acc);
    }
    float total = hsum256_ps(acc);
    if (full_g < ng) {
        const int k0 = full_g * Q2_GROUP_SIZE;
        total += q2_tail_dot_scalar(b_row[full_g], x_row + k0, K - k0);
    }
    return total;
}

// ============================================================================
// Main Entry Point: Y[M, N] = X[M, K] @ dequant(W_q2_g64[N, K])^T
// ============================================================================
inline void q2_g64_matmul_avx2_omp(
    int M,
    const Q2G64Matrix& mat,
    const float* X,
    float* Y
) {
    const int N = mat.N;
    const int K = mat.K;
    const int ng = mat.ng;
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int full_g = K / Q2_GROUP_SIZE;

    // ------------------------------------------------------------------------
    // 1) Decode GEMV (M == 1): 1x4 register-blocked AVX2 4-entry LUT + FMA
    // ------------------------------------------------------------------------
    if (M == 1) {
        const int n_blocks = N / 4;
        #pragma omp parallel for schedule(static) if(n_blocks >= 16)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const Q2G64Block* b0 = mat.blocks.data() + static_cast<size_t>(n + 0) * ng;
            const Q2G64Block* b1 = mat.blocks.data() + static_cast<size_t>(n + 1) * ng;
            const Q2G64Block* b2 = mat.blocks.data() + static_cast<size_t>(n + 2) * ng;
            const Q2G64Block* b3 = mat.blocks.data() + static_cast<size_t>(n + 3) * ng;

            const __m256i mask3 = _mm256_set1_epi32(0x03);
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int g = 0; g < full_g; ++g) {
                if (g + 8 < full_g) {
                    _mm_prefetch(reinterpret_cast<const char*>(b0 + g + 8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(b1 + g + 8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(b2 + g + 8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(b3 + g + 8), _MM_HINT_T0);
                }
                const float* xg = X + g * Q2_GROUP_SIZE;
                const __m256 x0 = _mm256_loadu_ps(xg +  0);
                const __m256 x1 = _mm256_loadu_ps(xg +  8);
                const __m256 x2 = _mm256_loadu_ps(xg + 16);
                const __m256 x3 = _mm256_loadu_ps(xg + 24);
                const __m256 x4 = _mm256_loadu_ps(xg + 32);
                const __m256 x5 = _mm256_loadu_ps(xg + 40);
                const __m256 x6 = _mm256_loadu_ps(xg + 48);
                const __m256 x7 = _mm256_loadu_ps(xg + 56);

                acc0 = dot64_x_q2_lut_avx2(x0, x1, x2, x3, x4, x5, x6, x7, b0[g], mask3, acc0);
                acc1 = dot64_x_q2_lut_avx2(x0, x1, x2, x3, x4, x5, x6, x7, b1[g], mask3, acc1);
                acc2 = dot64_x_q2_lut_avx2(x0, x1, x2, x3, x4, x5, x6, x7, b2[g], mask3, acc2);
                acc3 = dot64_x_q2_lut_avx2(x0, x1, x2, x3, x4, x5, x6, x7, b3[g], mask3, acc3);
            }

            float y0 = hsum256_ps(acc0);
            float y1 = hsum256_ps(acc1);
            float y2 = hsum256_ps(acc2);
            float y3 = hsum256_ps(acc3);

            if (full_g < ng) {
                const int k0 = full_g * Q2_GROUP_SIZE;
                const int len = K - k0;
                y0 += q2_tail_dot_scalar(b0[full_g], X + k0, len);
                y1 += q2_tail_dot_scalar(b1[full_g], X + k0, len);
                y2 += q2_tail_dot_scalar(b2[full_g], X + k0, len);
                y3 += q2_tail_dot_scalar(b3[full_g], X + k0, len);
            }

            Y[n + 0] = y0;
            Y[n + 1] = y1;
            Y[n + 2] = y2;
            Y[n + 3] = y3;
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            Y[n] = q2_dot_row_avx2(mat, n, X);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // 2) Prefill GEMM (M > 1): L1d K-tiled (BK=64 = 1 group) AVX2 4-entry LUT
    //    unpack + 8x8 panel transpose + 6x16 outer-product FMA + OpenMP 4T
    // ------------------------------------------------------------------------
    const int n_panels = N / 16;

    #pragma omp parallel if(n_panels >= 4)
    {
        const __m256i mask3 = _mm256_set1_epi32(0x03);
        alignas(32) float w_panel[Q2_GROUP_SIZE][16];
        std::vector<float> y_local(static_cast<size_t>(M) * 16);

        #pragma omp for schedule(dynamic, 4)
        for (int np = 0; np < n_panels; ++np) {
            const int n = np * 16;
            std::fill(y_local.begin(), y_local.end(), 0.0f);

            for (int g = 0; g < ng; ++g) {
                const int k0 = g * Q2_GROUP_SIZE;
                const int k_len = std::min(Q2_GROUP_SIZE, K - k0);

                // Unpack 2 x 8 rows of 2-bit codes via 4-entry LUT and 8x8 transpose into w_panel[64][16]
                for (int block8 = 0; block8 < 2; ++block8) {
                    const int col_off = block8 * 8;
                    __m256 lut[8];
                    __m128i raw16[8];
                    for (int r = 0; r < 8; ++r) {
                        const Q2G64Block& blk = mat.blocks[static_cast<size_t>(n + col_off + r) * ng + g];
                        lut[r] = make_q2_lut_avx2(blk.scale_f16, blk.zero_f16);
                        raw16[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
                    }

                    for (int half = 0; half < 2; ++half) {
                        const int k_half = half * 32;
                        if (k_half >= k_len) break;
                        __m256i p[8];
                        for (int r = 0; r < 8; ++r) {
                            __m128i h8 = (half == 0) ? raw16[r] : _mm_srli_si128(raw16[r], 8);
                            p[r] = _mm256_cvtepu8_epi32(h8);
                        }
                        for (int plane = 0; plane < 4; ++plane) {
                            const int kk = k_half + plane * 8;
                            if (kk >= k_len) break;
                            __m256 rv[8];
                            if (plane == 0) {
                                for (int r = 0; r < 8; ++r)
                                    rv[r] = _mm256_permutevar8x32_ps(lut[r], _mm256_and_si256(p[r], mask3));
                            } else if (plane < 3) {
                                for (int r = 0; r < 8; ++r) {
                                    p[r] = _mm256_srli_epi32(p[r], 2);
                                    rv[r] = _mm256_permutevar8x32_ps(lut[r], _mm256_and_si256(p[r], mask3));
                                }
                            } else {
                                for (int r = 0; r < 8; ++r) {
                                    p[r] = _mm256_srli_epi32(p[r], 2);
                                    rv[r] = _mm256_permutevar8x32_ps(lut[r], p[r]);
                                }
                            }
                            transpose8x8_ps(rv[0], rv[1], rv[2], rv[3], rv[4], rv[5], rv[6], rv[7]);
                            const int store_cnt = std::min(8, k_len - kk);
                            for (int j = 0; j < store_cnt; ++j) {
                                _mm256_store_ps(&w_panel[kk + j][col_off], rv[j]);
                            }
                        }
                    }
                }

                // 6x16 outer-product FMA micro-kernel with 2x K-unrolling
                int m = 0;
                for (; m + 6 <= M; m += 6) {
                    const float* xr0 = X + static_cast<size_t>(m + 0) * K + k0;
                    const float* xr1 = X + static_cast<size_t>(m + 1) * K + k0;
                    const float* xr2 = X + static_cast<size_t>(m + 2) * K + k0;
                    const float* xr3 = X + static_cast<size_t>(m + 3) * K + k0;
                    const float* xr4 = X + static_cast<size_t>(m + 4) * K + k0;
                    const float* xr5 = X + static_cast<size_t>(m + 5) * K + k0;

                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

                    int k = 0;
                    for (; k + 2 <= k_len; k += 2) {
                        __m256 wv0 = _mm256_load_ps(&w_panel[k][0]);
                        __m256 wv1 = _mm256_load_ps(&w_panel[k][8]);
                        __m256 xv;
                        xv = _mm256_broadcast_ss(xr0 + k); c00 = _mm256_fmadd_ps(xv, wv0, c00); c01 = _mm256_fmadd_ps(xv, wv1, c01);
                        xv = _mm256_broadcast_ss(xr1 + k); c10 = _mm256_fmadd_ps(xv, wv0, c10); c11 = _mm256_fmadd_ps(xv, wv1, c11);
                        xv = _mm256_broadcast_ss(xr2 + k); c20 = _mm256_fmadd_ps(xv, wv0, c20); c21 = _mm256_fmadd_ps(xv, wv1, c21);
                        xv = _mm256_broadcast_ss(xr3 + k); c30 = _mm256_fmadd_ps(xv, wv0, c30); c31 = _mm256_fmadd_ps(xv, wv1, c31);
                        xv = _mm256_broadcast_ss(xr4 + k); c40 = _mm256_fmadd_ps(xv, wv0, c40); c41 = _mm256_fmadd_ps(xv, wv1, c41);
                        xv = _mm256_broadcast_ss(xr5 + k); c50 = _mm256_fmadd_ps(xv, wv0, c50); c51 = _mm256_fmadd_ps(xv, wv1, c51);

                        wv0 = _mm256_load_ps(&w_panel[k + 1][0]);
                        wv1 = _mm256_load_ps(&w_panel[k + 1][8]);
                        xv = _mm256_broadcast_ss(xr0 + k + 1); c00 = _mm256_fmadd_ps(xv, wv0, c00); c01 = _mm256_fmadd_ps(xv, wv1, c01);
                        xv = _mm256_broadcast_ss(xr1 + k + 1); c10 = _mm256_fmadd_ps(xv, wv0, c10); c11 = _mm256_fmadd_ps(xv, wv1, c11);
                        xv = _mm256_broadcast_ss(xr2 + k + 1); c20 = _mm256_fmadd_ps(xv, wv0, c20); c21 = _mm256_fmadd_ps(xv, wv1, c21);
                        xv = _mm256_broadcast_ss(xr3 + k + 1); c30 = _mm256_fmadd_ps(xv, wv0, c30); c31 = _mm256_fmadd_ps(xv, wv1, c31);
                        xv = _mm256_broadcast_ss(xr4 + k + 1); c40 = _mm256_fmadd_ps(xv, wv0, c40); c41 = _mm256_fmadd_ps(xv, wv1, c41);
                        xv = _mm256_broadcast_ss(xr5 + k + 1); c50 = _mm256_fmadd_ps(xv, wv0, c50); c51 = _mm256_fmadd_ps(xv, wv1, c51);
                    }
                    for (; k < k_len; ++k) {
                        __m256 wv0 = _mm256_load_ps(&w_panel[k][0]);
                        __m256 wv1 = _mm256_load_ps(&w_panel[k][8]);
                        __m256 xv;
                        xv = _mm256_broadcast_ss(xr0 + k); c00 = _mm256_fmadd_ps(xv, wv0, c00); c01 = _mm256_fmadd_ps(xv, wv1, c01);
                        xv = _mm256_broadcast_ss(xr1 + k); c10 = _mm256_fmadd_ps(xv, wv0, c10); c11 = _mm256_fmadd_ps(xv, wv1, c11);
                        xv = _mm256_broadcast_ss(xr2 + k); c20 = _mm256_fmadd_ps(xv, wv0, c20); c21 = _mm256_fmadd_ps(xv, wv1, c21);
                        xv = _mm256_broadcast_ss(xr3 + k); c30 = _mm256_fmadd_ps(xv, wv0, c30); c31 = _mm256_fmadd_ps(xv, wv1, c31);
                        xv = _mm256_broadcast_ss(xr4 + k); c40 = _mm256_fmadd_ps(xv, wv0, c40); c41 = _mm256_fmadd_ps(xv, wv1, c41);
                        xv = _mm256_broadcast_ss(xr5 + k); c50 = _mm256_fmadd_ps(xv, wv0, c50); c51 = _mm256_fmadd_ps(xv, wv1, c51);
                    }

                    float* yl = y_local.data() + static_cast<size_t>(m) * 16;
                    _mm256_storeu_ps(yl +  0, _mm256_add_ps(_mm256_loadu_ps(yl +  0), c00));
                    _mm256_storeu_ps(yl +  8, _mm256_add_ps(_mm256_loadu_ps(yl +  8), c01));
                    _mm256_storeu_ps(yl + 16, _mm256_add_ps(_mm256_loadu_ps(yl + 16), c10));
                    _mm256_storeu_ps(yl + 24, _mm256_add_ps(_mm256_loadu_ps(yl + 24), c11));
                    _mm256_storeu_ps(yl + 32, _mm256_add_ps(_mm256_loadu_ps(yl + 32), c20));
                    _mm256_storeu_ps(yl + 40, _mm256_add_ps(_mm256_loadu_ps(yl + 40), c21));
                    _mm256_storeu_ps(yl + 48, _mm256_add_ps(_mm256_loadu_ps(yl + 48), c30));
                    _mm256_storeu_ps(yl + 56, _mm256_add_ps(_mm256_loadu_ps(yl + 56), c31));
                    _mm256_storeu_ps(yl + 64, _mm256_add_ps(_mm256_loadu_ps(yl + 64), c40));
                    _mm256_storeu_ps(yl + 72, _mm256_add_ps(_mm256_loadu_ps(yl + 72), c41));
                    _mm256_storeu_ps(yl + 80, _mm256_add_ps(_mm256_loadu_ps(yl + 80), c50));
                    _mm256_storeu_ps(yl + 88, _mm256_add_ps(_mm256_loadu_ps(yl + 88), c51));
                }

                // 2x16 / 1x16 tail rows
                for (; m + 2 <= M; m += 2) {
                    const float* xr0 = X + static_cast<size_t>(m + 0) * K + k0;
                    const float* xr1 = X + static_cast<size_t>(m + 1) * K + k0;
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    for (int k = 0; k < k_len; ++k) {
                        __m256 wv0 = _mm256_load_ps(&w_panel[k][0]);
                        __m256 wv1 = _mm256_load_ps(&w_panel[k][8]);
                        __m256 x0 = _mm256_broadcast_ss(xr0 + k);
                        __m256 x1 = _mm256_broadcast_ss(xr1 + k);
                        c00 = _mm256_fmadd_ps(x0, wv0, c00);
                        c01 = _mm256_fmadd_ps(x0, wv1, c01);
                        c10 = _mm256_fmadd_ps(x1, wv0, c10);
                        c11 = _mm256_fmadd_ps(x1, wv1, c11);
                    }
                    float* yl = y_local.data() + static_cast<size_t>(m) * 16;
                    _mm256_storeu_ps(yl +  0, _mm256_add_ps(_mm256_loadu_ps(yl +  0), c00));
                    _mm256_storeu_ps(yl +  8, _mm256_add_ps(_mm256_loadu_ps(yl +  8), c01));
                    _mm256_storeu_ps(yl + 16, _mm256_add_ps(_mm256_loadu_ps(yl + 16), c10));
                    _mm256_storeu_ps(yl + 24, _mm256_add_ps(_mm256_loadu_ps(yl + 24), c11));
                }
                for (; m < M; ++m) {
                    const float* xr = X + static_cast<size_t>(m) * K + k0;
                    __m256 c0 = _mm256_setzero_ps();
                    __m256 c1 = _mm256_setzero_ps();
                    for (int k = 0; k < k_len; ++k) {
                        __m256 xv = _mm256_broadcast_ss(xr + k);
                        c0 = _mm256_fmadd_ps(xv, _mm256_load_ps(&w_panel[k][0]), c0);
                        c1 = _mm256_fmadd_ps(xv, _mm256_load_ps(&w_panel[k][8]), c1);
                    }
                    float* yl = y_local.data() + static_cast<size_t>(m) * 16;
                    _mm256_storeu_ps(yl + 0, _mm256_add_ps(_mm256_loadu_ps(yl + 0), c0));
                    _mm256_storeu_ps(yl + 8, _mm256_add_ps(_mm256_loadu_ps(yl + 8), c1));
                }
            }

            // Write contiguous y_local[M][16] to Y[m, n..n+15] ONCE per N-panel
            for (int m = 0; m < M; ++m) {
                float* dst = Y + static_cast<size_t>(m) * N + n;
                const float* src = y_local.data() + static_cast<size_t>(m) * 16;
                _mm256_storeu_ps(dst + 0, _mm256_loadu_ps(src + 0));
                _mm256_storeu_ps(dst + 8, _mm256_loadu_ps(src + 8));
            }
        }
    }

    // Tail handling for N % 16 != 0 (zero OOB reads)
    if (n_panels * 16 < N) {
        #pragma omp parallel for schedule(static) if(M >= 4)
        for (int m = 0; m < M; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            for (int n = n_panels * 16; n < N; ++n) {
                Y[static_cast<size_t>(m) * N + n] = q2_dot_row_avx2(mat, n, xr);
            }
        }
    }
}

} // namespace northstar::kernels::v45
