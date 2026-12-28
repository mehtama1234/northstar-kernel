#pragma once
// v1_avx2_basic: AVX2 + FMA fused dequant-in-register Q8_0 MatMul
// and AVX2-vectorized RMSNorm + SwiGLU (single-threaded).

#include "../oracle/oracle_ref.hpp"
#include <cmath>
#include <immintrin.h>

namespace northstar::kernels::v1 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

// Convert 8 int8_t values directly to 8 floats in a ymm register
inline __m256 load_i8x8_to_f32(const int8_t* ptr) {
    __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    __m256i v32 = _mm256_cvtepi8_epi32(v8);
    return _mm256_cvtepi32_ps(v32);
}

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
            __m256 acc = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m256 scale = _mm256_set1_ps(w_row[b].scale);
                const float* xb = x_row + b * Q8_BLOCK_SIZE;
                const int8_t* qb = w_row[b].qs;

                __m256 bsum = _mm256_mul_ps(_mm256_loadu_ps(xb + 0), load_i8x8_to_f32(qb + 0));
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 8), load_i8x8_to_f32(qb + 8), bsum);
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 16), load_i8x8_to_f32(qb + 16), bsum);
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 24), load_i8x8_to_f32(qb + 24), bsum);

                acc = _mm256_fmadd_ps(bsum, scale, acc);
            }
            Y[static_cast<size_t>(m) * N + n] = hsum256_ps(acc);
        }
    }
}

// Fast-accurate AVX2 exp(x) using Cody-Waite range reduction + degree-5 minimax polynomial (< 2e-7 rel err)
inline __m256 avx2_exp_ps(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    const __m256 c5 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 c4 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 c3 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 c2 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 c1 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 c0 = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c0);
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));

    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(emm0);
    return _mm256_mul_ps(p, pow2n);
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
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * D;
        const float* xr = X + base;
        const float* gr = Gate + base;
        const float* ur = Up + base;
        float* orow = Out + base;

        __m256 ss_v = _mm256_setzero_ps();
        int d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 xv = _mm256_loadu_ps(xr + d);
            ss_v = _mm256_fmadd_ps(xv, xv, ss_v);
        }
        float ss = hsum256_ps(ss_v);
        for (; d < D; ++d) ss += xr[d] * xr[d];

        float inv_rms_s = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        __m256 inv_rms = _mm256_set1_ps(inv_rms_s);

        d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 xv = _mm256_loadu_ps(xr + d);
            __m256 wv = _mm256_loadu_ps(W + d);
            __m256 gv = _mm256_loadu_ps(gr + d);
            __m256 uv = _mm256_loadu_ps(ur + d);

            __m256 nx = _mm256_mul_ps(_mm256_mul_ps(xv, inv_rms), wv);
            __m256 z = _mm256_mul_ps(nx, gv);
            __m256 neg_z = _mm256_xor_ps(z, neg_zero);
            __m256 denom = _mm256_add_ps(one, avx2_exp_ps(neg_z));
            __m256 silu = _mm256_div_ps(z, denom);
            _mm256_storeu_ps(orow + d, _mm256_mul_ps(silu, uv));
        }
        for (; d < D; ++d) {
            float nx = xr[d] * inv_rms_s * W[d];
            float z = nx * gr[d];
            orow[d] = (z / (1.0f + std::exp(-z))) * ur[d];
        }
    }
}

} // namespace northstar::kernels::v1
