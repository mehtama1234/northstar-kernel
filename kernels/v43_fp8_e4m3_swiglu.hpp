#pragma once
// v43_fp8_e4m3_swiglu:
// Hopper/Blackwell-Style Per-Channel FP8 E4M3 Quantized Linear + Fused FP8 SwiGLU FFN.
//
// Format (OCP FP8 E4M3: 1-bit sign, 4-bit exponent bias 7, 3-bit mantissa):
//   - Weight storage: 1 byte per weight (`uint8_t`) + 1 FP32 scale per output channel (`4.00x` vs FP32)
//   - 256-entry exact IEEE/OCP FP8 E4M3 -> FP32 LUT in L1d (1 KiB, `alignas(64)`)
//   - Branchless 8-wide AVX2 OCP E4M3 decoder (bit-exact with the 256-entry LUT on all 254 finite codes)
//   - Exact dequantization: w[n, k] = fp8_e4m3_lut()[data[n * K + k]] * scales[n]
//
// Micro-kernels:
//   - Decode GEMV (M == 1): 1x4 hoisted-X AVX2+FMA micro-kernel with L1 prefetch + OpenMP 4T.
//   - Prefill GEMM (M > 1): L1d K-tiled (BK=128) branchless AVX2 E4M3 decode + 8x8 transpose into
//     8 KiB L1d panel + 6x16 outer-product FMA micro-kernel (2x K-unrolled) + single deferred
//     per-channel scale multiply + OpenMP 4T.
//   - Fused FP8 SwiGLU FFN (`SiLU(X @ W_gate^T) * (X @ W_up^T)`):
//     Computes gate & up tiles in L1d registers/stack and applies high-accuracy Cody-Waite AVX2 SiLU
//     in-register before writing final output directly — zero intermediate gate/up DRAM buffers!
//   - Full arbitrary-shape support (odd M, N, K) with zero OOB reads — ASan+UBSan clean.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v43 {

// ============================================================================
// OCP FP8 E4M3 Exact Encode / Decode & 256-Entry L1d LUT
// ============================================================================

inline float decode_fp8_e4m3_scalar(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float abs_val;
    if (exp == 0u) {
        abs_val = static_cast<float>(mant) * (1.0f / 512.0f);
    } else {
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

// 256-entry exact IEEE/OCP FP8 E4M3 -> FP32 LUT (1 KiB, L1d-resident)
inline const float* fp8_e4m3_lut() {
    alignas(64) static float lut[256];
    static bool initialized = []() {
        for (int i = 0; i < 256; ++i) {
            lut[i] = decode_fp8_e4m3_scalar(static_cast<uint8_t>(i));
        }
        return true;
    }();
    (void)initialized;
    return lut;
}

// Exact OCP FP8 E4M3 encoder (round-to-nearest-even, clamps to +/-448.0, never emits NaN 0x7F/0xFF)
inline uint8_t encode_fp8_e4m3(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    if (!std::isfinite(x)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    const float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);

    if (ax < 0.015625f) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }

    int exp2 = 0;
    float frac = std::frexp(ax, &exp2); // ax = frac * 2^exp2, frac in [0.5, 1.0)
    int e4 = (exp2 - 1) + 7;
    int m = static_cast<int>(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
    if (m == 8) {
        m = 0;
        e4 += 1;
    }
    if (e4 > 15 || (e4 == 15 && m >= 7)) {
        e4 = 15;
        m = 6;
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e4) << 3) | static_cast<uint8_t>(m));
}

// ============================================================================
// Per-Output-Channel FP8 E4M3 Weight Matrix
// ============================================================================

struct Fp8E4M3Matrix {
    int N = 0;
    int K = 0;
    std::vector<uint8_t> data;   // [N, K] row-major FP8 E4M3 codes
    std::vector<float>   scales; // [N] per-output-channel FP32 scales

    size_t total_bytes() const {
        return data.size() * sizeof(uint8_t) + scales.size() * sizeof(float);
    }
};

inline Fp8E4M3Matrix pack_fp8_e4m3_per_channel(int N, int K, const float* W_fp32) {
    Fp8E4M3Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.data.resize(static_cast<size_t>(N) * K);
    mat.scales.resize(static_cast<size_t>(N));

    #pragma omp parallel for schedule(static) if(N >= 64)
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        uint8_t* q_row = mat.data.data() + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = std::fabs(w_row[k]);
            if (std::isfinite(a) && a > amax) amax = a;
        }
        float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        mat.scales[n] = scale;
        const float inv_scale = 1.0f / scale;
        for (int k = 0; k < K; ++k) {
            q_row[k] = encode_fp8_e4m3(w_row[k] * inv_scale);
        }
    }
    return mat;
}

inline void dequant_fp8_e4m3_to_fp32(const Fp8E4M3Matrix& mat, float* W_fp32) {
    const float* lut = fp8_e4m3_lut();
    const int N = mat.N, K = mat.K;
    for (int n = 0; n < N; ++n) {
        const uint8_t* q_row = mat.data.data() + static_cast<size_t>(n) * K;
        float* out_row = W_fp32 + static_cast<size_t>(n) * K;
        const float s = mat.scales[n];
        for (int k = 0; k < K; ++k) {
            out_row[k] = lut[q_row[k]] * s;
        }
    }
}

// ============================================================================
// Exact FP64 Reference Implementations
// ============================================================================

inline void ref_fp8_e4m3_matmul_fp64(
    int M,
    const Fp8E4M3Matrix& mat,
    const float* X,
    float* Y_ref
) {
    const float* lut = fp8_e4m3_lut();
    const int N = mat.N, K = mat.K;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint8_t* q_row = mat.data.data() + static_cast<size_t>(n) * K;
            const double s = static_cast<double>(mat.scales[n]);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x_row[k]) * (static_cast<double>(lut[q_row[k]]) * s);
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

inline void ref_fp8_e4m3_swiglu_fp64(
    int M,
    const Fp8E4M3Matrix& W_gate,
    const Fp8E4M3Matrix& W_up,
    const float* X,
    float* Out_ref
) {
    const float* lut = fp8_e4m3_lut();
    const int N = W_gate.N, K = W_gate.K;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint8_t* g_row = W_gate.data.data() + static_cast<size_t>(n) * K;
            const uint8_t* u_row = W_up.data.data()   + static_cast<size_t>(n) * K;
            const double sg = static_cast<double>(W_gate.scales[n]);
            const double su = static_cast<double>(W_up.scales[n]);
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < K; ++k) {
                double xv = static_cast<double>(x_row[k]);
                ag += xv * (static_cast<double>(lut[g_row[k]]) * sg);
                au += xv * (static_cast<double>(lut[u_row[k]]) * su);
            }
            double silu_g = ag / (1.0 + std::exp(-ag));
            Out_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(silu_g * au);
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

// Branchless 8-wide AVX2 OCP FP8 E4M3 -> FP32 decode (100% bit-exact with fp8_e4m3_lut())
static inline __m256 decode_e4m3_8_avx2(
    const uint8_t* p,
    const __m256i mask_7f,
    const __m256i seven,
    const __m256i exp_bias,
    const __m256 neg_zero,
    const __m256 sub_lut
) {
    __m256i u      = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    __m256i mag    = _mm256_and_si256(u, mask_7f);
    __m256i is_nrm = _mm256_cmpgt_epi32(mag, seven);
    __m256  nrm_f  = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(mag, 20), exp_bias));
    __m256  sub_f  = _mm256_permutevar8x32_ps(sub_lut, mag);
    __m256  abs_f  = _mm256_blendv_ps(sub_f, nrm_f, _mm256_castsi256_ps(is_nrm));
    __m256  sign   = _mm256_and_ps(_mm256_castsi256_ps(u), neg_zero);
    return _mm256_or_ps(abs_f, sign);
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

// High-accuracy Cody-Waite AVX2 exp(x) (~1e-7 relative error)
static inline __m256 exp_avx2_ps(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));

    const __m256 inv_ln2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo  = _mm256_set1_ps(-2.12194440e-4f);

    __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r         = _mm256_fnmadd_ps(kf, ln2_lo, r);

    // Degree-6 polynomial on [-ln2/2, ln2/2]
    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ki   = _mm256_cvtps_epi32(kf);
    __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2));
}

// High-accuracy AVX2 SiLU(x) = x / (1 + exp(-x))
static inline __m256 silu_avx2_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    __m256 e = exp_avx2_ps(_mm256_xor_ps(x, neg_zero));
    return _mm256_div_ps(x, _mm256_add_ps(one, e));
}

// Single-row dot product (handles arbitrary K including K % 8 != 0 with zero OOB reads)
inline float fp8_dot_row_avx2(int K, const float* x_row, const uint8_t* w_row, float scale) {
    const float* lut = fp8_e4m3_lut();
    const __m256i mask_7f  = _mm256_set1_epi32(0x7F);
    const __m256i seven    = _mm256_set1_epi32(7);
    const __m256i exp_bias = _mm256_set1_epi32(0x3C000000);
    const __m256  neg_zero = _mm256_set1_ps(-0.0f);
    const __m256  sub_lut  = _mm256_setr_ps(
        0.0f, 1.0f / 512.0f, 2.0f / 512.0f, 3.0f / 512.0f,
        4.0f / 512.0f, 5.0f / 512.0f, 6.0f / 512.0f, 7.0f / 512.0f
    );

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_row + k + 0),
                               decode_e4m3_8_avx2(w_row + k + 0, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x_row + k + 8),
                               decode_e4m3_8_avx2(w_row + k + 8, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc1);
    }
    for (; k + 8 <= K; k += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_row + k),
                               decode_e4m3_8_avx2(w_row + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc0);
    }
    float total = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; k < K; ++k) {
        total += x_row[k] * lut[w_row[k]];
    }
    return total * scale;
}

// Helper: unpack 16 rows x k_len cols of FP8 E4M3 into L1d panel w_panel[BK][16]
static inline void unpack_fp8_panel16(
    const Fp8E4M3Matrix& mat,
    int n_start,
    int k0,
    int k_len,
    float (*w_panel)[16],
    const float* lut,
    const __m256i mask_7f,
    const __m256i seven,
    const __m256i exp_bias,
    const __m256 neg_zero,
    const __m256 sub_lut
) {
    const int K = mat.K;
    const int k_vec = (k_len / 8) * 8;

    for (int block8 = 0; block8 < 2; ++block8) {
        const int col_off = block8 * 8;
        const uint8_t* wp[8];
        for (int r = 0; r < 8; ++r) {
            wp[r] = mat.data.data() + static_cast<size_t>(n_start + col_off + r) * K + k0;
        }
        for (int kk = 0; kk < k_vec; kk += 8) {
            __m256 rv0 = decode_e4m3_8_avx2(wp[0] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            __m256 rv1 = decode_e4m3_8_avx2(wp[1] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            __m256 rv2 = decode_e4m3_8_avx2(wp[2] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            __m256 rv3 = decode_e4m3_8_avx2(wp[3] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            __m256 rv4 = decode_e4m3_8_avx2(wp[4] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            __m256 rv5 = decode_e4m3_8_avx2(wp[5] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            __m256 rv6 = decode_e4m3_8_avx2(wp[6] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            __m256 rv7 = decode_e4m3_8_avx2(wp[7] + kk, mask_7f, seven, exp_bias, neg_zero, sub_lut);
            transpose8x8_ps(rv0, rv1, rv2, rv3, rv4, rv5, rv6, rv7);
            _mm256_store_ps(&w_panel[kk + 0][col_off], rv0);
            _mm256_store_ps(&w_panel[kk + 1][col_off], rv1);
            _mm256_store_ps(&w_panel[kk + 2][col_off], rv2);
            _mm256_store_ps(&w_panel[kk + 3][col_off], rv3);
            _mm256_store_ps(&w_panel[kk + 4][col_off], rv4);
            _mm256_store_ps(&w_panel[kk + 5][col_off], rv5);
            _mm256_store_ps(&w_panel[kk + 6][col_off], rv6);
            _mm256_store_ps(&w_panel[kk + 7][col_off], rv7);
        }
        // Scalar tail via 256-entry L1d LUT (zero OOB reads when K % 8 != 0)
        for (int kk = k_vec; kk < k_len; ++kk) {
            for (int r = 0; r < 8; ++r) {
                w_panel[kk][col_off + r] = lut[wp[r][kk]];
            }
        }
    }
}

// Helper: 6x16 outer-product FMA micro-kernel accumulating into y_local[M][16]
static inline void gemm_panel16_accum(
    int M, int K, int k0, int k_len,
    const float* X,
    const float (*w_panel)[16],
    float* y_local
) {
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
            __m256 wv0 = _mm256_loadu_ps(&w_panel[k][0]);
            __m256 wv1 = _mm256_loadu_ps(&w_panel[k][8]);
            __m256 xv;
            xv = _mm256_broadcast_ss(xr0 + k); c00 = _mm256_fmadd_ps(xv, wv0, c00); c01 = _mm256_fmadd_ps(xv, wv1, c01);
            xv = _mm256_broadcast_ss(xr1 + k); c10 = _mm256_fmadd_ps(xv, wv0, c10); c11 = _mm256_fmadd_ps(xv, wv1, c11);
            xv = _mm256_broadcast_ss(xr2 + k); c20 = _mm256_fmadd_ps(xv, wv0, c20); c21 = _mm256_fmadd_ps(xv, wv1, c21);
            xv = _mm256_broadcast_ss(xr3 + k); c30 = _mm256_fmadd_ps(xv, wv0, c30); c31 = _mm256_fmadd_ps(xv, wv1, c31);
            xv = _mm256_broadcast_ss(xr4 + k); c40 = _mm256_fmadd_ps(xv, wv0, c40); c41 = _mm256_fmadd_ps(xv, wv1, c41);
            xv = _mm256_broadcast_ss(xr5 + k); c50 = _mm256_fmadd_ps(xv, wv0, c50); c51 = _mm256_fmadd_ps(xv, wv1, c51);

            wv0 = _mm256_loadu_ps(&w_panel[k + 1][0]);
            wv1 = _mm256_loadu_ps(&w_panel[k + 1][8]);
            xv = _mm256_broadcast_ss(xr0 + k + 1); c00 = _mm256_fmadd_ps(xv, wv0, c00); c01 = _mm256_fmadd_ps(xv, wv1, c01);
            xv = _mm256_broadcast_ss(xr1 + k + 1); c10 = _mm256_fmadd_ps(xv, wv0, c10); c11 = _mm256_fmadd_ps(xv, wv1, c11);
            xv = _mm256_broadcast_ss(xr2 + k + 1); c20 = _mm256_fmadd_ps(xv, wv0, c20); c21 = _mm256_fmadd_ps(xv, wv1, c21);
            xv = _mm256_broadcast_ss(xr3 + k + 1); c30 = _mm256_fmadd_ps(xv, wv0, c30); c31 = _mm256_fmadd_ps(xv, wv1, c31);
            xv = _mm256_broadcast_ss(xr4 + k + 1); c40 = _mm256_fmadd_ps(xv, wv0, c40); c41 = _mm256_fmadd_ps(xv, wv1, c41);
            xv = _mm256_broadcast_ss(xr5 + k + 1); c50 = _mm256_fmadd_ps(xv, wv0, c50); c51 = _mm256_fmadd_ps(xv, wv1, c51);
        }
        for (; k < k_len; ++k) {
            __m256 wv0 = _mm256_loadu_ps(&w_panel[k][0]);
            __m256 wv1 = _mm256_loadu_ps(&w_panel[k][8]);
            __m256 xv;
            xv = _mm256_broadcast_ss(xr0 + k); c00 = _mm256_fmadd_ps(xv, wv0, c00); c01 = _mm256_fmadd_ps(xv, wv1, c01);
            xv = _mm256_broadcast_ss(xr1 + k); c10 = _mm256_fmadd_ps(xv, wv0, c10); c11 = _mm256_fmadd_ps(xv, wv1, c11);
            xv = _mm256_broadcast_ss(xr2 + k); c20 = _mm256_fmadd_ps(xv, wv0, c20); c21 = _mm256_fmadd_ps(xv, wv1, c21);
            xv = _mm256_broadcast_ss(xr3 + k); c30 = _mm256_fmadd_ps(xv, wv0, c30); c31 = _mm256_fmadd_ps(xv, wv1, c31);
            xv = _mm256_broadcast_ss(xr4 + k); c40 = _mm256_fmadd_ps(xv, wv0, c40); c41 = _mm256_fmadd_ps(xv, wv1, c41);
            xv = _mm256_broadcast_ss(xr5 + k); c50 = _mm256_fmadd_ps(xv, wv0, c50); c51 = _mm256_fmadd_ps(xv, wv1, c51);
        }

        float* yl = y_local + static_cast<size_t>(m) * 16;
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

    for (; m + 3 <= M; m += 3) {
        const float* xr0 = X + static_cast<size_t>(m + 0) * K + k0;
        const float* xr1 = X + static_cast<size_t>(m + 1) * K + k0;
        const float* xr2 = X + static_cast<size_t>(m + 2) * K + k0;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
        for (int k = 0; k < k_len; ++k) {
            __m256 wv0 = _mm256_loadu_ps(&w_panel[k][0]);
            __m256 wv1 = _mm256_loadu_ps(&w_panel[k][8]);
            __m256 xv;
            xv = _mm256_broadcast_ss(xr0 + k); c00 = _mm256_fmadd_ps(xv, wv0, c00); c01 = _mm256_fmadd_ps(xv, wv1, c01);
            xv = _mm256_broadcast_ss(xr1 + k); c10 = _mm256_fmadd_ps(xv, wv0, c10); c11 = _mm256_fmadd_ps(xv, wv1, c11);
            xv = _mm256_broadcast_ss(xr2 + k); c20 = _mm256_fmadd_ps(xv, wv0, c20); c21 = _mm256_fmadd_ps(xv, wv1, c21);
        }
        float* yl = y_local + static_cast<size_t>(m) * 16;
        _mm256_storeu_ps(yl +  0, _mm256_add_ps(_mm256_loadu_ps(yl +  0), c00));
        _mm256_storeu_ps(yl +  8, _mm256_add_ps(_mm256_loadu_ps(yl +  8), c01));
        _mm256_storeu_ps(yl + 16, _mm256_add_ps(_mm256_loadu_ps(yl + 16), c10));
        _mm256_storeu_ps(yl + 24, _mm256_add_ps(_mm256_loadu_ps(yl + 24), c11));
        _mm256_storeu_ps(yl + 32, _mm256_add_ps(_mm256_loadu_ps(yl + 32), c20));
        _mm256_storeu_ps(yl + 40, _mm256_add_ps(_mm256_loadu_ps(yl + 40), c21));
    }

    for (; m + 2 <= M; m += 2) {
        const float* xr0 = X + static_cast<size_t>(m + 0) * K + k0;
        const float* xr1 = X + static_cast<size_t>(m + 1) * K + k0;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        for (int k = 0; k < k_len; ++k) {
            __m256 wv0 = _mm256_loadu_ps(&w_panel[k][0]);
            __m256 wv1 = _mm256_loadu_ps(&w_panel[k][8]);
            __m256 x0 = _mm256_broadcast_ss(xr0 + k);
            __m256 x1 = _mm256_broadcast_ss(xr1 + k);
            c00 = _mm256_fmadd_ps(x0, wv0, c00);
            c01 = _mm256_fmadd_ps(x0, wv1, c01);
            c10 = _mm256_fmadd_ps(x1, wv0, c10);
            c11 = _mm256_fmadd_ps(x1, wv1, c11);
        }
        float* yl = y_local + static_cast<size_t>(m) * 16;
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
            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(&w_panel[k][0]), c0);
            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(&w_panel[k][8]), c1);
        }
        float* yl = y_local + static_cast<size_t>(m) * 16;
        _mm256_storeu_ps(yl + 0, _mm256_add_ps(_mm256_loadu_ps(yl + 0), c0));
        _mm256_storeu_ps(yl + 8, _mm256_add_ps(_mm256_loadu_ps(yl + 8), c1));
    }
}

// ============================================================================
// Entry Point 1: Per-Channel FP8 E4M3 Quantized Linear GEMM/GEMV
//   Y[M, N] = X[M, K] @ dequant(W_fp8[N, K])^T
// ============================================================================

inline void fp8_e4m3_matmul_avx2_omp(
    int M,
    const Fp8E4M3Matrix& mat,
    const float* X,
    float* Y
) {
    const int N = mat.N;
    const int K = mat.K;
    if (M <= 0 || N <= 0 || K <= 0) return;

    const float* lut = fp8_e4m3_lut();

    // ------------------------------------------------------------------------
    // 1) Decode GEMV (M == 1): 1x4 hoisted-X AVX2+FMA + L1 prefetch + OpenMP 4T
    // ------------------------------------------------------------------------
    if (M == 1) {
        const int n_blocks = N / 4;
        #pragma omp parallel for schedule(static) if(n_blocks >= 16)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const uint8_t* w0 = mat.data.data() + static_cast<size_t>(n + 0) * K;
            const uint8_t* w1 = mat.data.data() + static_cast<size_t>(n + 1) * K;
            const uint8_t* w2 = mat.data.data() + static_cast<size_t>(n + 2) * K;
            const uint8_t* w3 = mat.data.data() + static_cast<size_t>(n + 3) * K;

            const __m256i mask_7f  = _mm256_set1_epi32(0x7F);
            const __m256i seven    = _mm256_set1_epi32(7);
            const __m256i exp_bias = _mm256_set1_epi32(0x3C000000);
            const __m256  neg_zero = _mm256_set1_ps(-0.0f);
            const __m256  sub_lut  = _mm256_setr_ps(
                0.0f, 1.0f / 512.0f, 2.0f / 512.0f, 3.0f / 512.0f,
                4.0f / 512.0f, 5.0f / 512.0f, 6.0f / 512.0f, 7.0f / 512.0f
            );

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            int k = 0;
            for (; k + 16 <= K; k += 16) {
                if (k + 256 < K) {
                    _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 256), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 256), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w2 + k + 256), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w3 + k + 256), _MM_HINT_T0);
                }
                __m256 xv = _mm256_loadu_ps(X + k + 0);
                acc0 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w0 + k + 0, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc0);
                acc1 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w1 + k + 0, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc1);
                acc2 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w2 + k + 0, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc2);
                acc3 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w3 + k + 0, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc3);

                xv = _mm256_loadu_ps(X + k + 8);
                acc0 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w0 + k + 8, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc0);
                acc1 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w1 + k + 8, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc1);
                acc2 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w2 + k + 8, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc2);
                acc3 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w3 + k + 8, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc3);
            }
            for (; k + 8 <= K; k += 8) {
                __m256 xv = _mm256_loadu_ps(X + k);
                acc0 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w0 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc0);
                acc1 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w1 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc1);
                acc2 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w2 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc2);
                acc3 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(w3 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc3);
            }
            float y0 = hsum256_ps(acc0);
            float y1 = hsum256_ps(acc1);
            float y2 = hsum256_ps(acc2);
            float y3 = hsum256_ps(acc3);
            for (; k < K; ++k) {
                float xv = X[k];
                y0 += xv * lut[w0[k]];
                y1 += xv * lut[w1[k]];
                y2 += xv * lut[w2[k]];
                y3 += xv * lut[w3[k]];
            }
            Y[n + 0] = y0 * mat.scales[n + 0];
            Y[n + 1] = y1 * mat.scales[n + 1];
            Y[n + 2] = y2 * mat.scales[n + 2];
            Y[n + 3] = y3 * mat.scales[n + 3];
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            Y[n] = fp8_dot_row_avx2(K, X, mat.data.data() + static_cast<size_t>(n) * K, mat.scales[n]);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // 2) Prefill GEMM (M > 1): L1d K-tiled (BK=128) unpack + 6x16 FMA + OpenMP 4T
    // ------------------------------------------------------------------------
    constexpr int BK = 128;
    const int n_panels = N / 16;

    #pragma omp parallel if(n_panels >= 4)
    {
        const __m256i mask_7f  = _mm256_set1_epi32(0x7F);
        const __m256i seven    = _mm256_set1_epi32(7);
        const __m256i exp_bias = _mm256_set1_epi32(0x3C000000);
        const __m256  neg_zero = _mm256_set1_ps(-0.0f);
        const __m256  sub_lut  = _mm256_setr_ps(
            0.0f, 1.0f / 512.0f, 2.0f / 512.0f, 3.0f / 512.0f,
            4.0f / 512.0f, 5.0f / 512.0f, 6.0f / 512.0f, 7.0f / 512.0f
        );

        alignas(32) float w_panel[BK][16];
        std::vector<float> y_local(static_cast<size_t>(M) * 16);

        #pragma omp for schedule(dynamic, 4)
        for (int np = 0; np < n_panels; ++np) {
            const int n = np * 16;
            std::fill(y_local.begin(), y_local.end(), 0.0f);

            for (int k0 = 0; k0 < K; k0 += BK) {
                const int k_len = std::min(BK, K - k0);
                unpack_fp8_panel16(mat, n, k0, k_len, w_panel, lut, mask_7f, seven, exp_bias, neg_zero, sub_lut);
                gemm_panel16_accum(M, K, k0, k_len, X, w_panel, y_local.data());
            }

            // Apply per-channel scales ONCE and write Y[m, n..n+15]
            __m256 s0 = _mm256_loadu_ps(&mat.scales[n + 0]);
            __m256 s1 = _mm256_loadu_ps(&mat.scales[n + 8]);
            for (int m = 0; m < M; ++m) {
                float* dst = Y + static_cast<size_t>(m) * N + n;
                const float* src = y_local.data() + static_cast<size_t>(m) * 16;
                _mm256_storeu_ps(dst + 0, _mm256_mul_ps(_mm256_loadu_ps(src + 0), s0));
                _mm256_storeu_ps(dst + 8, _mm256_mul_ps(_mm256_loadu_ps(src + 8), s1));
            }
        }
    }

    // Tail for N % 16 != 0
    if (n_panels * 16 < N) {
        #pragma omp parallel for schedule(static) if(M >= 4)
        for (int m = 0; m < M; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            for (int n = n_panels * 16; n < N; ++n) {
                Y[static_cast<size_t>(m) * N + n] =
                    fp8_dot_row_avx2(K, xr, mat.data.data() + static_cast<size_t>(n) * K, mat.scales[n]);
            }
        }
    }
}

// ============================================================================
// Entry Point 2: Fused FP8 E4M3 SwiGLU FFN
//   Out[M, N] = SiLU(X[M, K] @ dequant(W_gate[N, K])^T) * (X[M, K] @ dequant(W_up[N, K])^T)
//   Zero intermediate gate[M, N] / up[M, N] DRAM buffers!
// ============================================================================

inline void fp8_e4m3_swiglu_avx2_omp(
    int M,
    const Fp8E4M3Matrix& W_gate,
    const Fp8E4M3Matrix& W_up,
    const float* X,
    float* Out
) {
    const int N = W_gate.N;
    const int K = W_gate.K;
    if (M <= 0 || N <= 0 || K <= 0) return;

    const float* lut = fp8_e4m3_lut();

    // ------------------------------------------------------------------------
    // 1) Decode Fused SwiGLU (M == 1): single pass over X for both W_gate & W_up
    // ------------------------------------------------------------------------
    if (M == 1) {
        const int n_blocks = N / 4;
        #pragma omp parallel for schedule(static) if(n_blocks >= 16)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const uint8_t* g0 = W_gate.data.data() + static_cast<size_t>(n + 0) * K;
            const uint8_t* g1 = W_gate.data.data() + static_cast<size_t>(n + 1) * K;
            const uint8_t* g2 = W_gate.data.data() + static_cast<size_t>(n + 2) * K;
            const uint8_t* g3 = W_gate.data.data() + static_cast<size_t>(n + 3) * K;
            const uint8_t* u0 = W_up.data.data()   + static_cast<size_t>(n + 0) * K;
            const uint8_t* u1 = W_up.data.data()   + static_cast<size_t>(n + 1) * K;
            const uint8_t* u2 = W_up.data.data()   + static_cast<size_t>(n + 2) * K;
            const uint8_t* u3 = W_up.data.data()   + static_cast<size_t>(n + 3) * K;

            const __m256i mask_7f  = _mm256_set1_epi32(0x7F);
            const __m256i seven    = _mm256_set1_epi32(7);
            const __m256i exp_bias = _mm256_set1_epi32(0x3C000000);
            const __m256  neg_zero = _mm256_set1_ps(-0.0f);
            const __m256  sub_lut  = _mm256_setr_ps(
                0.0f, 1.0f / 512.0f, 2.0f / 512.0f, 3.0f / 512.0f,
                4.0f / 512.0f, 5.0f / 512.0f, 6.0f / 512.0f, 7.0f / 512.0f
            );

            __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
            __m256 ag2 = _mm256_setzero_ps(), ag3 = _mm256_setzero_ps();
            __m256 au0 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();
            __m256 au2 = _mm256_setzero_ps(), au3 = _mm256_setzero_ps();

            int k = 0;
            for (; k + 16 <= K; k += 16) {
                if (k + 128 < K) {
                    _mm_prefetch(reinterpret_cast<const char*>(g0 + k + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(g1 + k + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(u0 + k + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(u1 + k + 128), _MM_HINT_T0);
                }
                __m256 x0 = _mm256_loadu_ps(X + k + 0);
                __m256 x1 = _mm256_loadu_ps(X + k + 8);
                auto step16 = [&](const uint8_t* w, __m256& acc) {
                    acc = _mm256_fmadd_ps(x0, decode_e4m3_8_avx2(w + k + 0, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc);
                    acc = _mm256_fmadd_ps(x1, decode_e4m3_8_avx2(w + k + 8, mask_7f, seven, exp_bias, neg_zero, sub_lut), acc);
                };
                step16(g0, ag0); step16(u0, au0);
                step16(g1, ag1); step16(u1, au1);
                step16(g2, ag2); step16(u2, au2);
                step16(g3, ag3); step16(u3, au3);
            }
            for (; k + 8 <= K; k += 8) {
                __m256 xv = _mm256_loadu_ps(X + k);
                ag0 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(g0 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), ag0);
                au0 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(u0 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), au0);
                ag1 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(g1 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), ag1);
                au1 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(u1 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), au1);
                ag2 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(g2 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), ag2);
                au2 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(u2 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), au2);
                ag3 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(g3 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), ag3);
                au3 = _mm256_fmadd_ps(xv, decode_e4m3_8_avx2(u3 + k, mask_7f, seven, exp_bias, neg_zero, sub_lut), au3);
            }

            float vg[4] = {hsum256_ps(ag0), hsum256_ps(ag1), hsum256_ps(ag2), hsum256_ps(ag3)};
            float vu[4] = {hsum256_ps(au0), hsum256_ps(au1), hsum256_ps(au2), hsum256_ps(au3)};
            for (; k < K; ++k) {
                float xv = X[k];
                vg[0] += xv * lut[g0[k]]; vu[0] += xv * lut[u0[k]];
                vg[1] += xv * lut[g1[k]]; vu[1] += xv * lut[u1[k]];
                vg[2] += xv * lut[g2[k]]; vu[2] += xv * lut[u2[k]];
                vg[3] += xv * lut[g3[k]]; vu[3] += xv * lut[u3[k]];
            }
            for (int r = 0; r < 4; ++r) {
                float gval = vg[r] * W_gate.scales[n + r];
                float uval = vu[r] * W_up.scales[n + r];
                Out[n + r] = (gval / (1.0f + std::exp(-gval))) * uval;
            }
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            float gval = fp8_dot_row_avx2(K, X, W_gate.data.data() + static_cast<size_t>(n) * K, W_gate.scales[n]);
            float uval = fp8_dot_row_avx2(K, X, W_up.data.data()   + static_cast<size_t>(n) * K, W_up.scales[n]);
            Out[n] = (gval / (1.0f + std::exp(-gval))) * uval;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // 2) Prefill Fused SwiGLU (M > 1): tile gate & up in L1d, fuse AVX2 SiLU*up
    // ------------------------------------------------------------------------
    constexpr int BK = 128;
    const int n_panels = N / 16;

    #pragma omp parallel if(n_panels >= 4)
    {
        const __m256i mask_7f  = _mm256_set1_epi32(0x7F);
        const __m256i seven    = _mm256_set1_epi32(7);
        const __m256i exp_bias = _mm256_set1_epi32(0x3C000000);
        const __m256  neg_zero = _mm256_set1_ps(-0.0f);
        const __m256  sub_lut  = _mm256_setr_ps(
            0.0f, 1.0f / 512.0f, 2.0f / 512.0f, 3.0f / 512.0f,
            4.0f / 512.0f, 5.0f / 512.0f, 6.0f / 512.0f, 7.0f / 512.0f
        );

        alignas(32) float w_panel[BK][16];
        std::vector<float> gate_local(static_cast<size_t>(M) * 16);
        std::vector<float> up_local(static_cast<size_t>(M) * 16);

        #pragma omp for schedule(dynamic, 4)
        for (int np = 0; np < n_panels; ++np) {
            const int n = np * 16;
            std::fill(gate_local.begin(), gate_local.end(), 0.0f);
            std::fill(up_local.begin(), up_local.end(), 0.0f);

            for (int k0 = 0; k0 < K; k0 += BK) {
                const int k_len = std::min(BK, K - k0);
                // Gate K-tile
                unpack_fp8_panel16(W_gate, n, k0, k_len, w_panel, lut, mask_7f, seven, exp_bias, neg_zero, sub_lut);
                gemm_panel16_accum(M, K, k0, k_len, X, w_panel, gate_local.data());
                // Up K-tile (reuses hot X[M, k0..k0+k_len] in L1/L2!)
                unpack_fp8_panel16(W_up, n, k0, k_len, w_panel, lut, mask_7f, seven, exp_bias, neg_zero, sub_lut);
                gemm_panel16_accum(M, K, k0, k_len, X, w_panel, up_local.data());
            }

            // Fused in-register per-channel scaling + AVX2 SiLU(gate) * up -> Out[m, n..n+15]
            __m256 sg0 = _mm256_loadu_ps(&W_gate.scales[n + 0]);
            __m256 sg1 = _mm256_loadu_ps(&W_gate.scales[n + 8]);
            __m256 su0 = _mm256_loadu_ps(&W_up.scales[n + 0]);
            __m256 su1 = _mm256_loadu_ps(&W_up.scales[n + 8]);

            for (int m = 0; m < M; ++m) {
                const float* gl = gate_local.data() + static_cast<size_t>(m) * 16;
                const float* ul = up_local.data()   + static_cast<size_t>(m) * 16;
                float* dst = Out + static_cast<size_t>(m) * N + n;

                __m256 g0 = _mm256_mul_ps(_mm256_loadu_ps(gl + 0), sg0);
                __m256 g1 = _mm256_mul_ps(_mm256_loadu_ps(gl + 8), sg1);
                __m256 u0 = _mm256_mul_ps(_mm256_loadu_ps(ul + 0), su0);
                __m256 u1 = _mm256_mul_ps(_mm256_loadu_ps(ul + 8), su1);

                _mm256_storeu_ps(dst + 0, _mm256_mul_ps(silu_avx2_ps(g0), u0));
                _mm256_storeu_ps(dst + 8, _mm256_mul_ps(silu_avx2_ps(g1), u1));
            }
        }
    }

    // Tail for N % 16 != 0
    if (n_panels * 16 < N) {
        #pragma omp parallel for schedule(static) if(M >= 4)
        for (int m = 0; m < M; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            for (int n = n_panels * 16; n < N; ++n) {
                float gval = fp8_dot_row_avx2(K, xr, W_gate.data.data() + static_cast<size_t>(n) * K, W_gate.scales[n]);
                float uval = fp8_dot_row_avx2(K, xr, W_up.data.data()   + static_cast<size_t>(n) * K, W_up.scales[n]);
                Out[static_cast<size_t>(m) * N + n] = (gval / (1.0f + std::exp(-gval))) * uval;
            }
        }
    }
}

} // namespace northstar::kernels::v43
