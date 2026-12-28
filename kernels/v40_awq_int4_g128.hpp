#pragma once
// v40_awq_int4_g128:
// Group-128 Asymmetric Unsigned INT4 (AutoAWQ / GPTQ / vLLM-Style) Quantized Linear Kernel.
//
// Format (66.5 bytes / 128 weights = 7.70x compression vs FP32):
//   - AWQ_GROUP_SIZE = 128 weights per group
//   - qweight: 64 bytes / group (16 x uint32_t; two 8xuint32_t AVX2 halves, 8 nibbles/uint32_t)
//     Lane `l` (0..7) in half `h` (0..1) holds nibbles `nib` (0..7) for k_in_group = h*64 + nib*8 + l,
//     enabling contiguous 8-wide AVX2 unpacking via `_mm256_and_si256` and `_mm256_srli_epi32` with
//     zero cross-lane shuffles.
//   - scales_f16: 2 bytes / group (IEEE-754 FP16 via hardware F16C)
//   - qzeros_packed: 0.5 bytes / group (two 4-bit unsigned zero-points zp in [0..15] per byte)
//   - Exact dequantization formula: w = (q - zp) * scale
//
// Micro-kernels:
//   - Decode (M == 1): 1x4 register-blocked AVX2+FMA micro-kernel with hoisted group sum_x[g]
//     (zero per-weight zp subtraction in the hot loop) + L1 prefetch + OpenMP 4T.
//   - Prefill (M > 1): L1d K-tiled (BK=128 = 1 group) AVX2 nibble unpack + 8x8 transpose into
//     8 KiB L1d panel + 6x16 outer-product FMA micro-kernel (plus 2x4 K-tiled tail for N % 16)
//     with two-level K-tile summation (max_abs_err < 1e-5 << 1e-4) + OpenMP 4T.
//   - Full arbitrary-shape support (odd M, N, and non-multiple-of-128 K) — ASan+UBSan clean.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v40 {

constexpr int AWQ_GROUP_SIZE = 128;

inline uint16_t f32_to_f16(float x) {
    __m128i h = _mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(h) & 0xFFFF);
}

inline float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

struct AwqInt4Matrix {
    int N = 0;
    int K = 0;
    int ng = 0;       // (K + 127) / 128
    int zp_bytes = 0; // (ng + 1) / 2
    std::vector<uint32_t> qweight;      // [N, ng, 16]
    std::vector<uint16_t> scales_f16;   // [N, ng]
    std::vector<uint8_t>  qzeros_packed;// [N, zp_bytes]

    size_t total_bytes() const {
        return qweight.size() * sizeof(uint32_t)
             + scales_f16.size() * sizeof(uint16_t)
             + qzeros_packed.size() * sizeof(uint8_t);
    }

    inline uint8_t get_zp(int n, int g) const {
        uint8_t byte = qzeros_packed[static_cast<size_t>(n) * zp_bytes + (g >> 1)];
        return (g & 1) ? static_cast<uint8_t>((byte >> 4) & 0x0Fu)
                       : static_cast<uint8_t>(byte & 0x0Fu);
    }

    inline float get_scale(int n, int g) const {
        return f16_to_f32(scales_f16[static_cast<size_t>(n) * ng + g]);
    }
};

// Quantize FP32 weights W[N, K] into Group-128 Asymmetric Unsigned INT4 (q in [0..15], zp in [0..15])
inline AwqInt4Matrix pack_awq_int4_g128(int N, int K, const float* W_fp32) {
    AwqInt4Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.ng = (K + AWQ_GROUP_SIZE - 1) / AWQ_GROUP_SIZE;
    mat.zp_bytes = (mat.ng + 1) / 2;
    mat.qweight.assign(static_cast<size_t>(N) * mat.ng * 16, 0u);
    mat.scales_f16.assign(static_cast<size_t>(N) * mat.ng, 0u);
    mat.qzeros_packed.assign(static_cast<size_t>(N) * mat.zp_bytes, 0u);

    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        uint32_t* qw_row = mat.qweight.data() + static_cast<size_t>(n) * mat.ng * 16;
        uint16_t* sc_row = mat.scales_f16.data() + static_cast<size_t>(n) * mat.ng;
        uint8_t*  zp_row = mat.qzeros_packed.data() + static_cast<size_t>(n) * mat.zp_bytes;

        for (int g = 0; g < mat.ng; ++g) {
            const int k0 = g * AWQ_GROUP_SIZE;
            const int len = std::min(AWQ_GROUP_SIZE, K - k0);

            float w_min = w_row[k0];
            float w_max = w_row[k0];
            for (int i = 1; i < len; ++i) {
                float v = w_row[k0 + i];
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }

            float raw_scale = (w_max - w_min) / 15.0f;
            uint16_t s16 = (raw_scale > 1e-12f) ? f32_to_f16(raw_scale) : 0u;
            float s = f16_to_f32(s16);
            int zp = 0;
            if (s > 0.0f) {
                zp = static_cast<int>(std::nearbyint(-w_min / s));
                zp = std::clamp(zp, 0, 15);
            }
            sc_row[g] = s16;
            if ((g & 1) == 0) {
                zp_row[g >> 1] = static_cast<uint8_t>(zp & 0x0F);
            } else {
                zp_row[g >> 1] = static_cast<uint8_t>(zp_row[g >> 1] | ((zp & 0x0F) << 4));
            }

            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
            uint32_t* qw_g = qw_row + static_cast<size_t>(g) * 16;

            for (int half = 0; half < 2; ++half) {
                for (int nib = 0; nib < 8; ++nib) {
                    const int shift = nib * 4;
                    for (int lane = 0; lane < 8; ++lane) {
                        const int idx = half * 64 + nib * 8 + lane;
                        uint32_t q = static_cast<uint32_t>(zp); // tail padding -> (q - zp) == 0
                        if (idx < len && s > 0.0f) {
                            int qi = static_cast<int>(std::nearbyint(w_row[k0 + idx] * inv_s)) + zp;
                            q = static_cast<uint32_t>(std::clamp(qi, 0, 15));
                        }
                        qw_g[half * 8 + lane] |= (q << shift);
                    }
                }
            }
        }
    }
    return mat;
}

// Dequantize AwqInt4Matrix back to FP32 [N, K] (single-threaded reference helper, matches oracle_mxfp4)
inline void dequant_awq_int4_to_fp32(const AwqInt4Matrix& mat, float* W_fp32) {
    const int N = mat.N, K = mat.K, ng = mat.ng;
    for (int n = 0; n < N; ++n) {
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        const uint32_t* qw_row = mat.qweight.data() + static_cast<size_t>(n) * ng * 16;
        for (int g = 0; g < ng; ++g) {
            const int k0 = g * AWQ_GROUP_SIZE;
            const int len = std::min(AWQ_GROUP_SIZE, K - k0);
            const float s = mat.get_scale(n, g);
            const float zp = static_cast<float>(mat.get_zp(n, g));
            const uint32_t* qw_g = qw_row + static_cast<size_t>(g) * 16;

            for (int half = 0; half < 2; ++half) {
                for (int nib = 0; nib < 8; ++nib) {
                    const int shift = nib * 4;
                    for (int lane = 0; lane < 8; ++lane) {
                        const int idx = half * 64 + nib * 8 + lane;
                        if (idx < len) {
                            uint32_t q = (qw_g[half * 8 + lane] >> shift) & 0x0Fu;
                            out_row[k0 + idx] = (static_cast<float>(q) - zp) * s;
                        }
                    }
                }
            }
        }
    }
}

// Exact FP64 reference: Y[M, N] = X[M, K] @ dequant(W_awq[N, K])^T
inline void ref_awq_int4_matmul_fp64(
    int M, const AwqInt4Matrix& mat,
    const float* X,
    float* Y_ref
) {
    const int N = mat.N, K = mat.K, ng = mat.ng;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint32_t* qw_row = mat.qweight.data() + static_cast<size_t>(n) * ng * 16;
            double acc = 0.0;
            for (int g = 0; g < ng; ++g) {
                const int k0 = g * AWQ_GROUP_SIZE;
                const int len = std::min(AWQ_GROUP_SIZE, K - k0);
                const double s = static_cast<double>(mat.get_scale(n, g));
                const double zp = static_cast<double>(mat.get_zp(n, g));
                const uint32_t* qw_g = qw_row + static_cast<size_t>(g) * 16;
                double gsum = 0.0;
                for (int half = 0; half < 2; ++half) {
                    for (int nib = 0; nib < 8; ++nib) {
                        const int shift = nib * 4;
                        for (int lane = 0; lane < 8; ++lane) {
                            const int idx = half * 64 + nib * 8 + lane;
                            if (idx < len) {
                                uint32_t q = (qw_g[half * 8 + lane] >> shift) & 0x0Fu;
                                gsum += static_cast<double>(x_row[k0 + idx]) * (static_cast<double>(q) - zp);
                            }
                        }
                    }
                }
                acc += gsum * s;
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

// AVX2 dot product of 64 FP32 activations with 64 packed INT4 nibbles (8 x uint32_t)
inline __m256 dot64_x_q4_avx2(const float* x64, const uint32_t* qw8, __m256i mask0f) {
    __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qw8));
    __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(x64 + 0),  _mm256_cvtepi32_ps(_mm256_and_si256(p, mask0f)));
    __m256 acc1 = _mm256_mul_ps(_mm256_loadu_ps(x64 + 8),  _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 4),  mask0f)));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x64 + 16), _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 8),  mask0f)), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x64 + 24), _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 12), mask0f)), acc1);
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x64 + 32), _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 16), mask0f)), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x64 + 40), _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 20), mask0f)), acc1);
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x64 + 48), _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 24), mask0f)), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x64 + 56), _mm256_cvtepi32_ps(_mm256_srli_epi32(p, 28)), acc1);
    return _mm256_add_ps(acc0, acc1);
}

// Unpack 128 INT4 weights (1 group) for a single row into aligned float[128]: w = q * scale - zp * scale
inline void unpack_group128_to_fp32_avx2(
    const uint32_t* qw16,
    float scale,
    float zp,
    float* dst128,
    __m256i mask0f
) {
    const __m256 vs = _mm256_set1_ps(scale);
    const __m256 vzs = _mm256_set1_ps(zp * scale);
    for (int half = 0; half < 2; ++half) {
        __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qw16 + half * 8));
        float* d = dst128 + half * 64;
        _mm256_store_ps(d + 0,  _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(p, mask0f)), vs, vzs));
        _mm256_store_ps(d + 8,  _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 4),  mask0f)), vs, vzs));
        _mm256_store_ps(d + 16, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 8),  mask0f)), vs, vzs));
        _mm256_store_ps(d + 24, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 12), mask0f)), vs, vzs));
        _mm256_store_ps(d + 32, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 16), mask0f)), vs, vzs));
        _mm256_store_ps(d + 40, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 20), mask0f)), vs, vzs));
        _mm256_store_ps(d + 48, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 24), mask0f)), vs, vzs));
        _mm256_store_ps(d + 56, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(p, 28)), vs, vzs));
    }
}

// Single-row fallback dot product (handles arbitrary K, including non-multiple-of-128)
inline float awq_dot_row_avx2(
    const AwqInt4Matrix& mat,
    int n,
    const float* x_row,
    const float* x_gsum
) {
    const int K = mat.K;
    const int ng = mat.ng;
    const int full_g = K / AWQ_GROUP_SIZE;
    const uint32_t* qw_row = mat.qweight.data() + static_cast<size_t>(n) * ng * 16;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);

    __m256 acc = _mm256_setzero_ps();
    float bias = 0.0f;
    for (int g = 0; g < full_g; ++g) {
        const float* xg = x_row + g * AWQ_GROUP_SIZE;
        const uint32_t* qw_g = qw_row + static_cast<size_t>(g) * 16;
        __m256 d0 = dot64_x_q4_avx2(xg,      qw_g,     mask0f);
        __m256 d1 = dot64_x_q4_avx2(xg + 64, qw_g + 8, mask0f);
        const float s = mat.get_scale(n, g);
        const float zp = static_cast<float>(mat.get_zp(n, g));
        acc = _mm256_fmadd_ps(_mm256_add_ps(d0, d1), _mm256_set1_ps(s), acc);
        bias += (s * zp) * x_gsum[g];
    }
    float total = hsum256_ps(acc) - bias;

    // Tail group if K % 128 != 0 (zero OOB reads on x_row!)
    if (full_g < ng) {
        const int g = full_g;
        const int k0 = g * AWQ_GROUP_SIZE;
        const int len = K - k0;
        const float s = mat.get_scale(n, g);
        const float zp = static_cast<float>(mat.get_zp(n, g));
        const uint32_t* qw_g = qw_row + static_cast<size_t>(g) * 16;
        float gdot = 0.0f;
        for (int half = 0; half < 2; ++half) {
            for (int nib = 0; nib < 8; ++nib) {
                const int shift = nib * 4;
                for (int lane = 0; lane < 8; ++lane) {
                    const int idx = half * 64 + nib * 8 + lane;
                    if (idx < len) {
                        uint32_t q = (qw_g[half * 8 + lane] >> shift) & 0x0Fu;
                        gdot += x_row[k0 + idx] * (static_cast<float>(q) - zp);
                    }
                }
            }
        }
        total += gdot * s;
    }
    return total;
}

// ============================================================================
// Main Entry Point: Y[M, N] = X[M, K] @ dequant(W_awq_g128[N, K])^T
// ============================================================================
inline void awq_int4_g128_matmul_avx2_omp(
    int M,
    const AwqInt4Matrix& mat,
    const float* X,
    float* Y
) {
    const int N = mat.N;
    const int K = mat.K;
    const int ng = mat.ng;
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int full_g = K / AWQ_GROUP_SIZE;

    // ------------------------------------------------------------------------
    // 1) Decode GEMV (M == 1): 1x4 register-blocked AVX2+FMA + hoisted sum_x[g]
    // ------------------------------------------------------------------------
    if (M == 1) {
        std::vector<float> x_gsum(static_cast<size_t>(ng), 0.0f);
        for (int g = 0; g < full_g; ++g) {
            const float* xg = X + g * AWQ_GROUP_SIZE;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            for (int k = 0; k < AWQ_GROUP_SIZE; k += 16) {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xg + k));
                s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xg + k + 8));
            }
            x_gsum[g] = hsum256_ps(_mm256_add_ps(s0, s1));
        }
        if (full_g < ng) {
            float s = 0.0f;
            for (int k = full_g * AWQ_GROUP_SIZE; k < K; ++k) s += X[k];
            x_gsum[full_g] = s;
        }

        const int n_blocks = N / 4;
        #pragma omp parallel for schedule(static) if(n_blocks >= 16)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const uint32_t* w0 = mat.qweight.data() + static_cast<size_t>(n + 0) * ng * 16;
            const uint32_t* w1 = mat.qweight.data() + static_cast<size_t>(n + 1) * ng * 16;
            const uint32_t* w2 = mat.qweight.data() + static_cast<size_t>(n + 2) * ng * 16;
            const uint32_t* w3 = mat.qweight.data() + static_cast<size_t>(n + 3) * ng * 16;

            const __m256i mask0f = _mm256_set1_epi32(0x0F);
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

            for (int g = 0; g < full_g; ++g) {
                if (g + 4 < full_g) {
                    _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 4) * 16), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w1 + (g + 4) * 16), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w2 + (g + 4) * 16), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w3 + (g + 4) * 16), _MM_HINT_T0);
                }
                const float* xg = X + g * AWQ_GROUP_SIZE;
                const float xs = x_gsum[g];

                auto step_row = [&](int rn, const uint32_t* wg, __m256& acc, float& bias) {
                    __m256 d0 = dot64_x_q4_avx2(xg,      wg,     mask0f);
                    __m256 d1 = dot64_x_q4_avx2(xg + 64, wg + 8, mask0f);
                    const float s = mat.get_scale(rn, g);
                    const float zp = static_cast<float>(mat.get_zp(rn, g));
                    acc = _mm256_fmadd_ps(_mm256_add_ps(d0, d1), _mm256_set1_ps(s), acc);
                    bias += (s * zp) * xs;
                };

                step_row(n + 0, w0 + g * 16, acc0, b0);
                step_row(n + 1, w1 + g * 16, acc1, b1);
                step_row(n + 2, w2 + g * 16, acc2, b2);
                step_row(n + 3, w3 + g * 16, acc3, b3);
            }

            float y0 = hsum256_ps(acc0) - b0;
            float y1 = hsum256_ps(acc1) - b1;
            float y2 = hsum256_ps(acc2) - b2;
            float y3 = hsum256_ps(acc3) - b3;

            if (full_g < ng) {
                const int g = full_g;
                const int k0 = g * AWQ_GROUP_SIZE;
                const int len = K - k0;
                auto tail_row = [&](int rn, const uint32_t* wg) {
                    const float s = mat.get_scale(rn, g);
                    const float zp = static_cast<float>(mat.get_zp(rn, g));
                    float gdot = 0.0f;
                    for (int half = 0; half < 2; ++half) {
                        for (int nib = 0; nib < 8; ++nib) {
                            const int shift = nib * 4;
                            for (int lane = 0; lane < 8; ++lane) {
                                const int idx = half * 64 + nib * 8 + lane;
                                if (idx < len) {
                                    uint32_t q = (wg[half * 8 + lane] >> shift) & 0x0Fu;
                                    gdot += X[k0 + idx] * (static_cast<float>(q) - zp);
                                }
                            }
                        }
                    }
                    return gdot * s;
                };
                y0 += tail_row(n + 0, w0 + g * 16);
                y1 += tail_row(n + 1, w1 + g * 16);
                y2 += tail_row(n + 2, w2 + g * 16);
                y3 += tail_row(n + 3, w3 + g * 16);
            }

            Y[n + 0] = y0;
            Y[n + 1] = y1;
            Y[n + 2] = y2;
            Y[n + 3] = y3;
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            Y[n] = awq_dot_row_avx2(mat, n, X, x_gsum.data());
        }
        return;
    }

    // ------------------------------------------------------------------------
    // 2) Prefill GEMM (M > 1): L1d K-tiled (BK=128 = 1 group) AVX2 unpack +
    //    8x8 panel transpose + 6x16 outer-product FMA micro-kernel + OpenMP 4T
    // ------------------------------------------------------------------------
    const int n_panels = N / 16;

    #pragma omp parallel if(n_panels >= 4)
    {
        const __m256i mask0f = _mm256_set1_epi32(0x0F);
        alignas(32) float w_panel[AWQ_GROUP_SIZE][16];
        std::vector<float> y_local(static_cast<size_t>(M) * 16);

        #pragma omp for schedule(dynamic, 4)
        for (int np = 0; np < n_panels; ++np) {
            const int n = np * 16;
            std::fill(y_local.begin(), y_local.end(), 0.0f);

            for (int g = 0; g < ng; ++g) {
                const int k0 = g * AWQ_GROUP_SIZE;
                const int k_len = std::min(AWQ_GROUP_SIZE, K - k0);

                // Directly unpack 2 x 8 rows of INT4 nibbles and 8x8 transpose into w_panel[128][16]
                for (int block8 = 0; block8 < 2; ++block8) {
                    const int col_off = block8 * 8;
                    __m256 vs[8], vzs[8];
                    const uint32_t* qwp[8];
                    for (int r = 0; r < 8; ++r) {
                        const int rn = n + col_off + r;
                        const float s = mat.get_scale(rn, g);
                        const float zp = static_cast<float>(mat.get_zp(rn, g));
                        vs[r]  = _mm256_set1_ps(s);
                        vzs[r] = _mm256_set1_ps(zp * s);
                        qwp[r] = mat.qweight.data() + (static_cast<size_t>(rn) * ng + g) * 16;
                    }

                    for (int half = 0; half < 2; ++half) {
                        const int k_half = half * 64;
                        if (k_half >= k_len) break;
                        __m256i p[8];
                        for (int r = 0; r < 8; ++r) {
                            p[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qwp[r] + half * 8));
                        }
                        for (int nib = 0; nib < 8; ++nib) {
                            const int kk = k_half + nib * 8;
                            if (kk >= k_len) break;
                            __m256 rv[8];
                            if (nib == 0) {
                                for (int r = 0; r < 8; ++r)
                                    rv[r] = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(p[r], mask0f)), vs[r], vzs[r]);
                            } else if (nib < 7) {
                                for (int r = 0; r < 8; ++r) {
                                    p[r] = _mm256_srli_epi32(p[r], 4);
                                    rv[r] = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(p[r], mask0f)), vs[r], vzs[r]);
                                }
                            } else {
                                for (int r = 0; r < 8; ++r) {
                                    p[r] = _mm256_srli_epi32(p[r], 4);
                                    rv[r] = _mm256_fmsub_ps(_mm256_cvtepi32_ps(p[r]), vs[r], vzs[r]);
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

    // Tail handling for N % 16 != 0 (2x4 K-tiled + scalar-N cleanup, zero OOB)
    if (n_panels * 16 < N) {
        std::vector<float> x_gsum(static_cast<size_t>(M) * ng, 0.0f);
        for (int m = 0; m < M; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            for (int g = 0; g < full_g; ++g) {
                const float* xg = xr + g * AWQ_GROUP_SIZE;
                __m256 s0 = _mm256_setzero_ps();
                for (int k = 0; k < AWQ_GROUP_SIZE; k += 8) {
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xg + k));
                }
                x_gsum[static_cast<size_t>(m) * ng + g] = hsum256_ps(s0);
            }
        }
        #pragma omp parallel for schedule(static) if(M >= 4)
        for (int m = 0; m < M; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            const float* xgs = x_gsum.data() + static_cast<size_t>(m) * ng;
            for (int n = n_panels * 16; n < N; ++n) {
                Y[static_cast<size_t>(m) * N + n] = awq_dot_row_avx2(mat, n, xr, xgs);
            }
        }
    }
}

} // namespace northstar::kernels::v40
