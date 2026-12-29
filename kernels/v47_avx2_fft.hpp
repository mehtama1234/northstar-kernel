#pragma once
// v47_avx2_fft:
// AVX2 + FMA + OpenMP Radix-2/4 Stockham Auto-Sort 1D & 2D Spectral FFT Engine.
//
// Features:
//   - Split-complex SoA layout (re[], im[]) for pure 8-wide AVX2+FMA vectorization.
//   - Stockham auto-sort Radix-4 / Radix-2 formulation (zero bit-reversal pass,
//     100% sequential/coalesced loads & stores at every stage).
//   - Specialized AVX2 4x8 register-interleave s=1 stage (zero twiddle muls),
//     paired-p AVX2 s=4 stage (128-bit twiddle broadcast), and 8-wide AVX2+FMA
//     s>=8 stages with inverse 1/N scaling fused into the final stage store.
//   - Persistent single-region OpenMP 4-core parallelism for large 1D FFTs
//     (N >= 16384) and row/column-parallel + AVX2 8x8 cache-blocked transpose
//     for 2D (R x C) FFTs.
//   - Exact scalar FP64 DFT (O(N^2)), scalar FP64 FFT, scalar FP32 FFT baseline,
//     and Parseval energy conservation verifier.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v47 {

static constexpr double kPi = 3.141592653589793238462643383279502884;

inline bool is_power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

inline int log2_exact(int n) {
    int k = 0;
    while ((1 << k) < n) ++k;
    return k;
}

// ============================================================================
// Reusable 1D Stockham Radix-4 / Radix-2 Plan (precomputed FP64->FP32 twiddles)
// ============================================================================
struct FftStage {
    int radix = 4; // 4 or 2
    int s = 1;
    int m = 1;
    std::vector<float> w1_re, w1_im;
    std::vector<float> w2_re, w2_im;
    std::vector<float> w3_re, w3_im;
};

struct FftPlan1D {
    int N = 0;
    bool inverse = false;
    std::vector<FftStage> stages;

    void init(int n, bool inv) {
        N = n;
        inverse = inv;
        stages.clear();
        if (n <= 1) return;

        const double sign = inv ? 1.0 : -1.0;
        int s = 1;
        while (4 * s <= n) {
            FftStage st;
            st.radix = 4;
            st.s = s;
            st.m = n / (4 * s);
            if (s > 1) {
                st.w1_re.resize(static_cast<size_t>(s));
                st.w1_im.resize(static_cast<size_t>(s));
                st.w2_re.resize(static_cast<size_t>(s));
                st.w2_im.resize(static_cast<size_t>(s));
                st.w3_re.resize(static_cast<size_t>(s));
                st.w3_im.resize(static_cast<size_t>(s));
                const double base = sign * 2.0 * kPi / static_cast<double>(4 * s);
                for (int q = 0; q < s; ++q) {
                    const double a1 = base * static_cast<double>(q);
                    const double a2 = base * static_cast<double>(2 * q);
                    const double a3 = base * static_cast<double>(3 * q);
                    st.w1_re[static_cast<size_t>(q)] = static_cast<float>(std::cos(a1));
                    st.w1_im[static_cast<size_t>(q)] = static_cast<float>(std::sin(a1));
                    st.w2_re[static_cast<size_t>(q)] = static_cast<float>(std::cos(a2));
                    st.w2_im[static_cast<size_t>(q)] = static_cast<float>(std::sin(a2));
                    st.w3_re[static_cast<size_t>(q)] = static_cast<float>(std::cos(a3));
                    st.w3_im[static_cast<size_t>(q)] = static_cast<float>(std::sin(a3));
                }
            }
            stages.push_back(std::move(st));
            s *= 4;
        }
        if (2 * s <= n) {
            FftStage st;
            st.radix = 2;
            st.s = s;
            st.m = n / (2 * s);
            st.w1_re.resize(static_cast<size_t>(s));
            st.w1_im.resize(static_cast<size_t>(s));
            const double base = sign * 2.0 * kPi / static_cast<double>(2 * s);
            for (int q = 0; q < s; ++q) {
                const double a1 = base * static_cast<double>(q);
                st.w1_re[static_cast<size_t>(q)] = static_cast<float>(std::cos(a1));
                st.w1_im[static_cast<size_t>(q)] = static_cast<float>(std::sin(a1));
            }
            stages.push_back(std::move(st));
            s *= 2;
        }
    }
};

struct FftScratch1D {
    std::vector<float> buf_re;
    std::vector<float> buf_im;
    void ensure(int n) {
        if (static_cast<int>(buf_re.size()) < n) {
            buf_re.resize(static_cast<size_t>(n));
            buf_im.resize(static_cast<size_t>(n));
        }
    }
};

namespace detail {

// Interleave 4 __m256 vectors (v0, v1, v2, v3) of 8 floats each into 4 contiguous
// 8-float blocks: [v0[0],v1[0],v2[0],v3[0], v0[1],v1[1],v2[1],v3[1]], ...
static inline void store_interleaved4x8_ps(
    float* __restrict dst,
    __m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m256 t0 = _mm256_unpacklo_ps(v0, v1);
    __m256 t1 = _mm256_unpackhi_ps(v0, v1);
    __m256 t2 = _mm256_unpacklo_ps(v2, v3);
    __m256 t3 = _mm256_unpackhi_ps(v2, v3);

    __m256 u0 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t2)));
    __m256 u1 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t2)));
    __m256 u2 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t1), _mm256_castps_pd(t3)));
    __m256 u3 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t1), _mm256_castps_pd(t3)));

    _mm256_storeu_ps(dst + 0,  _mm256_permute2f128_ps(u0, u1, 0x20));
    _mm256_storeu_ps(dst + 8,  _mm256_permute2f128_ps(u2, u3, 0x20));
    _mm256_storeu_ps(dst + 16, _mm256_permute2f128_ps(u0, u1, 0x31));
    _mm256_storeu_ps(dst + 24, _mm256_permute2f128_ps(u2, u3, 0x31));
}

// Radix-4 butterfly kernel (forward: inverse=false, inverse: inverse=true)
template <bool Inverse>
static inline void radix4_butterfly_avx2(
    __m256 t0r, __m256 t0i,
    __m256 t1r, __m256 t1i,
    __m256 t2r, __m256 t2i,
    __m256 t3r, __m256 t3i,
    __m256& y0r, __m256& y0i,
    __m256& y1r, __m256& y1i,
    __m256& y2r, __m256& y2i,
    __m256& y3r, __m256& y3i) {
    __m256 a0r = _mm256_add_ps(t0r, t2r);
    __m256 a0i = _mm256_add_ps(t0i, t2i);
    __m256 a1r = _mm256_sub_ps(t0r, t2r);
    __m256 a1i = _mm256_sub_ps(t0i, t2i);

    __m256 b0r = _mm256_add_ps(t1r, t3r);
    __m256 b0i = _mm256_add_ps(t1i, t3i);
    __m256 b1r = _mm256_sub_ps(t1r, t3r);
    __m256 b1i = _mm256_sub_ps(t1i, t3i);

    y0r = _mm256_add_ps(a0r, b0r);
    y0i = _mm256_add_ps(a0i, b0i);
    y2r = _mm256_sub_ps(a0r, b0r);
    y2i = _mm256_sub_ps(a0i, b0i);

    if constexpr (!Inverse) {
        // (-i) * b1 = (b1i, -b1r)
        y1r = _mm256_add_ps(a1r, b1i);
        y1i = _mm256_sub_ps(a1i, b1r);
        y3r = _mm256_sub_ps(a1r, b1i);
        y3i = _mm256_add_ps(a1i, b1r);
    } else {
        // (+i) * b1 = (-b1i, b1r)
        y1r = _mm256_sub_ps(a1r, b1i);
        y1i = _mm256_add_ps(a1i, b1r);
        y3r = _mm256_add_ps(a1r, b1i);
        y3i = _mm256_sub_ps(a1i, b1r);
    }
}

template <bool Inverse>
static inline void stage_r4_s1_range(
    const float* __restrict src_re, const float* __restrict src_im,
    float* __restrict dst_re, float* __restrict dst_im,
    int m, int p_begin, int p_end, float scale) {
    const bool do_scale = (scale != 1.0f);
    const __m256 vscale = _mm256_set1_ps(scale);
    int p = p_begin;
    for (; p + 8 <= p_end; p += 8) {
        __m256 x0r = _mm256_loadu_ps(src_re + p);
        __m256 x0i = _mm256_loadu_ps(src_im + p);
        __m256 x1r = _mm256_loadu_ps(src_re + p + m);
        __m256 x1i = _mm256_loadu_ps(src_im + p + m);
        __m256 x2r = _mm256_loadu_ps(src_re + p + 2 * m);
        __m256 x2i = _mm256_loadu_ps(src_im + p + 2 * m);
        __m256 x3r = _mm256_loadu_ps(src_re + p + 3 * m);
        __m256 x3i = _mm256_loadu_ps(src_im + p + 3 * m);

        __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        radix4_butterfly_avx2<Inverse>(
            x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
            y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);

        if (do_scale) {
            y0r = _mm256_mul_ps(y0r, vscale); y0i = _mm256_mul_ps(y0i, vscale);
            y1r = _mm256_mul_ps(y1r, vscale); y1i = _mm256_mul_ps(y1i, vscale);
            y2r = _mm256_mul_ps(y2r, vscale); y2i = _mm256_mul_ps(y2i, vscale);
            y3r = _mm256_mul_ps(y3r, vscale); y3i = _mm256_mul_ps(y3i, vscale);
        }
        store_interleaved4x8_ps(dst_re + 4 * p, y0r, y1r, y2r, y3r);
        store_interleaved4x8_ps(dst_im + 4 * p, y0i, y1i, y2i, y3i);
    }
    for (; p < p_end; ++p) {
        const float x0r = src_re[p],         x0i = src_im[p];
        const float x1r = src_re[p + m],     x1i = src_im[p + m];
        const float x2r = src_re[p + 2 * m], x2i = src_im[p + 2 * m];
        const float x3r = src_re[p + 3 * m], x3i = src_im[p + 3 * m];
        const float a0r = x0r + x2r, a0i = x0i + x2i;
        const float a1r = x0r - x2r, a1i = x0i - x2i;
        const float b0r = x1r + x3r, b0i = x1i + x3i;
        const float b1r = x1r - x3r, b1i = x1i - x3i;
        dst_re[4 * p + 0] = (a0r + b0r) * scale;
        dst_im[4 * p + 0] = (a0i + b0i) * scale;
        dst_re[4 * p + 2] = (a0r - b0r) * scale;
        dst_im[4 * p + 2] = (a0i - b0i) * scale;
        if constexpr (!Inverse) {
            dst_re[4 * p + 1] = (a1r + b1i) * scale;
            dst_im[4 * p + 1] = (a1i - b1r) * scale;
            dst_re[4 * p + 3] = (a1r - b1i) * scale;
            dst_im[4 * p + 3] = (a1i + b1r) * scale;
        } else {
            dst_re[4 * p + 1] = (a1r - b1i) * scale;
            dst_im[4 * p + 1] = (a1i + b1r) * scale;
            dst_re[4 * p + 3] = (a1r + b1i) * scale;
            dst_im[4 * p + 3] = (a1i - b1r) * scale;
        }
    }
}

template <bool Inverse>
static inline void stage_r4_s4_range(
    const float* __restrict src_re, const float* __restrict src_im,
    float* __restrict dst_re, float* __restrict dst_im,
    const FftStage& st, int p_begin, int p_end, float scale) {
    const int m = st.m;
    const int sm = 4 * m;
    const bool do_scale = (scale != 1.0f);
    const __m256 vscale = _mm256_set1_ps(scale);

    // Load 4-element twiddles once and duplicate across both 128-bit lanes
    __m128 w1r_4 = _mm_loadu_ps(st.w1_re.data());
    __m128 w1i_4 = _mm_loadu_ps(st.w1_im.data());
    __m128 w2r_4 = _mm_loadu_ps(st.w2_re.data());
    __m128 w2i_4 = _mm_loadu_ps(st.w2_im.data());
    __m128 w3r_4 = _mm_loadu_ps(st.w3_re.data());
    __m128 w3i_4 = _mm_loadu_ps(st.w3_im.data());

    __m256 w1r = _mm256_set_m128(w1r_4, w1r_4);
    __m256 w1i = _mm256_set_m128(w1i_4, w1i_4);
    __m256 w2r = _mm256_set_m128(w2r_4, w2r_4);
    __m256 w2i = _mm256_set_m128(w2i_4, w2i_4);
    __m256 w3r = _mm256_set_m128(w3r_4, w3r_4);
    __m256 w3i = _mm256_set_m128(w3i_4, w3i_4);

    int p = p_begin;
    for (; p + 2 <= p_end; p += 2) {
        const int off = 4 * p;
        __m256 t0r = _mm256_loadu_ps(src_re + off);
        __m256 t0i = _mm256_loadu_ps(src_im + off);
        __m256 x1r = _mm256_loadu_ps(src_re + off + sm);
        __m256 x1i = _mm256_loadu_ps(src_im + off + sm);
        __m256 x2r = _mm256_loadu_ps(src_re + off + 2 * sm);
        __m256 x2i = _mm256_loadu_ps(src_im + off + 2 * sm);
        __m256 x3r = _mm256_loadu_ps(src_re + off + 3 * sm);
        __m256 x3i = _mm256_loadu_ps(src_im + off + 3 * sm);

        __m256 t1r = _mm256_fmsub_ps(x1r, w1r, _mm256_mul_ps(x1i, w1i));
        __m256 t1i = _mm256_fmadd_ps(x1r, w1i, _mm256_mul_ps(x1i, w1r));
        __m256 t2r = _mm256_fmsub_ps(x2r, w2r, _mm256_mul_ps(x2i, w2i));
        __m256 t2i = _mm256_fmadd_ps(x2r, w2i, _mm256_mul_ps(x2i, w2r));
        __m256 t3r = _mm256_fmsub_ps(x3r, w3r, _mm256_mul_ps(x3i, w3i));
        __m256 t3i = _mm256_fmadd_ps(x3r, w3i, _mm256_mul_ps(x3i, w3r));

        __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        radix4_butterfly_avx2<Inverse>(
            t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
            y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);

        if (do_scale) {
            y0r = _mm256_mul_ps(y0r, vscale); y0i = _mm256_mul_ps(y0i, vscale);
            y1r = _mm256_mul_ps(y1r, vscale); y1i = _mm256_mul_ps(y1i, vscale);
            y2r = _mm256_mul_ps(y2r, vscale); y2i = _mm256_mul_ps(y2i, vscale);
            y3r = _mm256_mul_ps(y3r, vscale); y3i = _mm256_mul_ps(y3i, vscale);
        }

        float* dr = dst_re + 16 * p;
        float* di = dst_im + 16 * p;
        _mm256_storeu_ps(dr + 0,  _mm256_permute2f128_ps(y0r, y1r, 0x20));
        _mm256_storeu_ps(dr + 8,  _mm256_permute2f128_ps(y2r, y3r, 0x20));
        _mm256_storeu_ps(dr + 16, _mm256_permute2f128_ps(y0r, y1r, 0x31));
        _mm256_storeu_ps(dr + 24, _mm256_permute2f128_ps(y2r, y3r, 0x31));

        _mm256_storeu_ps(di + 0,  _mm256_permute2f128_ps(y0i, y1i, 0x20));
        _mm256_storeu_ps(di + 8,  _mm256_permute2f128_ps(y2i, y3i, 0x20));
        _mm256_storeu_ps(di + 16, _mm256_permute2f128_ps(y0i, y1i, 0x31));
        _mm256_storeu_ps(di + 24, _mm256_permute2f128_ps(y2i, y3i, 0x31));
    }
    for (; p < p_end; ++p) {
        const int off = 4 * p;
        const int doff = 16 * p;
        for (int q = 0; q < 4; ++q) {
            const float t0r = src_re[off + q], t0i = src_im[off + q];
            const float x1r = src_re[off + sm + q],     x1i = src_im[off + sm + q];
            const float x2r = src_re[off + 2 * sm + q], x2i = src_im[off + 2 * sm + q];
            const float x3r = src_re[off + 3 * sm + q], x3i = src_im[off + 3 * sm + q];
            const float t1r = x1r * st.w1_re[q] - x1i * st.w1_im[q];
            const float t1i = x1r * st.w1_im[q] + x1i * st.w1_re[q];
            const float t2r = x2r * st.w2_re[q] - x2i * st.w2_im[q];
            const float t2i = x2r * st.w2_im[q] + x2i * st.w2_re[q];
            const float t3r = x3r * st.w3_re[q] - x3i * st.w3_im[q];
            const float t3i = x3r * st.w3_im[q] + x3i * st.w3_re[q];
            const float a0r = t0r + t2r, a0i = t0i + t2i;
            const float a1r = t0r - t2r, a1i = t0i - t2i;
            const float b0r = t1r + t3r, b0i = t1i + t3i;
            const float b1r = t1r - t3r, b1i = t1i - t3i;
            dst_re[doff + q]      = (a0r + b0r) * scale;
            dst_im[doff + q]      = (a0i + b0i) * scale;
            dst_re[doff + 8 + q]  = (a0r - b0r) * scale;
            dst_im[doff + 8 + q]  = (a0i - b0i) * scale;
            if constexpr (!Inverse) {
                dst_re[doff + 4 + q]  = (a1r + b1i) * scale;
                dst_im[doff + 4 + q]  = (a1i - b1r) * scale;
                dst_re[doff + 12 + q] = (a1r - b1i) * scale;
                dst_im[doff + 12 + q] = (a1i + b1r) * scale;
            } else {
                dst_re[doff + 4 + q]  = (a1r - b1i) * scale;
                dst_im[doff + 4 + q]  = (a1i + b1r) * scale;
                dst_re[doff + 12 + q] = (a1r + b1i) * scale;
                dst_im[doff + 12 + q] = (a1i - b1r) * scale;
            }
        }
    }
}

template <bool Inverse>
static inline void stage_r4_general_pq(
    const float* __restrict src_re, const float* __restrict src_im,
    float* __restrict dst_re, float* __restrict dst_im,
    const FftStage& st, int p_begin, int p_end, int q_begin, int q_end, float scale) {
    const int s = st.s;
    const int sm = s * st.m;
    const bool do_scale = (scale != 1.0f);
    const __m256 vscale = _mm256_set1_ps(scale);
    const float* __restrict w1r_p = st.w1_re.data();
    const float* __restrict w1i_p = st.w1_im.data();
    const float* __restrict w2r_p = st.w2_re.data();
    const float* __restrict w2i_p = st.w2_im.data();
    const float* __restrict w3r_p = st.w3_re.data();
    const float* __restrict w3i_p = st.w3_im.data();

    for (int p = p_begin; p < p_end; ++p) {
        const int soff = s * p;
        const int doff = 4 * s * p;
        int q = q_begin;
        for (; q + 8 <= q_end; q += 8) {
            __m256 t0r = _mm256_loadu_ps(src_re + soff + q);
            __m256 t0i = _mm256_loadu_ps(src_im + soff + q);
            __m256 x1r = _mm256_loadu_ps(src_re + soff + sm + q);
            __m256 x1i = _mm256_loadu_ps(src_im + soff + sm + q);
            __m256 x2r = _mm256_loadu_ps(src_re + soff + 2 * sm + q);
            __m256 x2i = _mm256_loadu_ps(src_im + soff + 2 * sm + q);
            __m256 x3r = _mm256_loadu_ps(src_re + soff + 3 * sm + q);
            __m256 x3i = _mm256_loadu_ps(src_im + soff + 3 * sm + q);

            __m256 w1r = _mm256_loadu_ps(w1r_p + q);
            __m256 w1i = _mm256_loadu_ps(w1i_p + q);
            __m256 w2r = _mm256_loadu_ps(w2r_p + q);
            __m256 w2i = _mm256_loadu_ps(w2i_p + q);
            __m256 w3r = _mm256_loadu_ps(w3r_p + q);
            __m256 w3i = _mm256_loadu_ps(w3i_p + q);

            __m256 t1r = _mm256_fmsub_ps(x1r, w1r, _mm256_mul_ps(x1i, w1i));
            __m256 t1i = _mm256_fmadd_ps(x1r, w1i, _mm256_mul_ps(x1i, w1r));
            __m256 t2r = _mm256_fmsub_ps(x2r, w2r, _mm256_mul_ps(x2i, w2i));
            __m256 t2i = _mm256_fmadd_ps(x2r, w2i, _mm256_mul_ps(x2i, w2r));
            __m256 t3r = _mm256_fmsub_ps(x3r, w3r, _mm256_mul_ps(x3i, w3i));
            __m256 t3i = _mm256_fmadd_ps(x3r, w3i, _mm256_mul_ps(x3i, w3r));

            __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            radix4_butterfly_avx2<Inverse>(
                t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);

            if (do_scale) {
                y0r = _mm256_mul_ps(y0r, vscale); y0i = _mm256_mul_ps(y0i, vscale);
                y1r = _mm256_mul_ps(y1r, vscale); y1i = _mm256_mul_ps(y1i, vscale);
                y2r = _mm256_mul_ps(y2r, vscale); y2i = _mm256_mul_ps(y2i, vscale);
                y3r = _mm256_mul_ps(y3r, vscale); y3i = _mm256_mul_ps(y3i, vscale);
            }

            _mm256_storeu_ps(dst_re + doff + q,         y0r);
            _mm256_storeu_ps(dst_im + doff + q,         y0i);
            _mm256_storeu_ps(dst_re + doff + s + q,     y1r);
            _mm256_storeu_ps(dst_im + doff + s + q,     y1i);
            _mm256_storeu_ps(dst_re + doff + 2 * s + q, y2r);
            _mm256_storeu_ps(dst_im + doff + 2 * s + q, y2i);
            _mm256_storeu_ps(dst_re + doff + 3 * s + q, y3r);
            _mm256_storeu_ps(dst_im + doff + 3 * s + q, y3i);
        }
        for (; q < q_end; ++q) {
            const float t0r = src_re[soff + q], t0i = src_im[soff + q];
            const float x1r = src_re[soff + sm + q],     x1i = src_im[soff + sm + q];
            const float x2r = src_re[soff + 2 * sm + q], x2i = src_im[soff + 2 * sm + q];
            const float x3r = src_re[soff + 3 * sm + q], x3i = src_im[soff + 3 * sm + q];
            const float t1r = x1r * w1r_p[q] - x1i * w1i_p[q];
            const float t1i = x1r * w1i_p[q] + x1i * w1r_p[q];
            const float t2r = x2r * w2r_p[q] - x2i * w2i_p[q];
            const float t2i = x2r * w2i_p[q] + x2i * w2r_p[q];
            const float t3r = x3r * w3r_p[q] - x3i * w3i_p[q];
            const float t3i = x3r * w3i_p[q] + x3i * w3r_p[q];
            const float a0r = t0r + t2r, a0i = t0i + t2i;
            const float a1r = t0r - t2r, a1i = t0i - t2i;
            const float b0r = t1r + t3r, b0i = t1i + t3i;
            const float b1r = t1r - t3r, b1i = t1i - t3i;
            dst_re[doff + q]         = (a0r + b0r) * scale;
            dst_im[doff + q]         = (a0i + b0i) * scale;
            dst_re[doff + 2 * s + q] = (a0r - b0r) * scale;
            dst_im[doff + 2 * s + q] = (a0i - b0i) * scale;
            if constexpr (!Inverse) {
                dst_re[doff + s + q]     = (a1r + b1i) * scale;
                dst_im[doff + s + q]     = (a1i - b1r) * scale;
                dst_re[doff + 3 * s + q] = (a1r - b1i) * scale;
                dst_im[doff + 3 * s + q] = (a1i + b1r) * scale;
            } else {
                dst_re[doff + s + q]     = (a1r - b1i) * scale;
                dst_im[doff + s + q]     = (a1i + b1r) * scale;
                dst_re[doff + 3 * s + q] = (a1r + b1i) * scale;
                dst_im[doff + 3 * s + q] = (a1i - b1r) * scale;
            }
        }
    }
}

static inline void stage_r2_pq(
    const float* __restrict src_re, const float* __restrict src_im,
    float* __restrict dst_re, float* __restrict dst_im,
    const FftStage& st, int p_begin, int p_end, int q_begin, int q_end, float scale) {
    const int s = st.s;
    const int sm = s * st.m;
    const bool do_scale = (scale != 1.0f);
    const __m256 vscale = _mm256_set1_ps(scale);
    const float* __restrict wr_p = st.w1_re.data();
    const float* __restrict wi_p = st.w1_im.data();

    for (int p = p_begin; p < p_end; ++p) {
        const int soff = s * p;
        const int doff = 2 * s * p;
        int q = q_begin;
        for (; q + 8 <= q_end; q += 8) {
            __m256 ar = _mm256_loadu_ps(src_re + soff + q);
            __m256 ai = _mm256_loadu_ps(src_im + soff + q);
            __m256 br = _mm256_loadu_ps(src_re + soff + sm + q);
            __m256 bi = _mm256_loadu_ps(src_im + soff + sm + q);
            __m256 wr = _mm256_loadu_ps(wr_p + q);
            __m256 wi = _mm256_loadu_ps(wi_p + q);

            __m256 tr = _mm256_fmsub_ps(br, wr, _mm256_mul_ps(bi, wi));
            __m256 ti = _mm256_fmadd_ps(br, wi, _mm256_mul_ps(bi, wr));

            __m256 y0r = _mm256_add_ps(ar, tr);
            __m256 y0i = _mm256_add_ps(ai, ti);
            __m256 y1r = _mm256_sub_ps(ar, tr);
            __m256 y1i = _mm256_sub_ps(ai, ti);

            if (do_scale) {
                y0r = _mm256_mul_ps(y0r, vscale); y0i = _mm256_mul_ps(y0i, vscale);
                y1r = _mm256_mul_ps(y1r, vscale); y1i = _mm256_mul_ps(y1i, vscale);
            }
            _mm256_storeu_ps(dst_re + doff + q,     y0r);
            _mm256_storeu_ps(dst_im + doff + q,     y0i);
            _mm256_storeu_ps(dst_re + doff + s + q, y1r);
            _mm256_storeu_ps(dst_im + doff + s + q, y1i);
        }
        for (; q < q_end; ++q) {
            const float ar = src_re[soff + q], ai = src_im[soff + q];
            const float br = src_re[soff + sm + q], bi = src_im[soff + sm + q];
            const float tr = br * wr_p[q] - bi * wi_p[q];
            const float ti = br * wi_p[q] + bi * wr_p[q];
            dst_re[doff + q]     = (ar + tr) * scale;
            dst_im[doff + q]     = (ai + ti) * scale;
            dst_re[doff + s + q] = (ar - tr) * scale;
            dst_im[doff + s + q] = (ai - ti) * scale;
        }
    }
}

// 8x8 AVX2 matrix transpose helper (in-registers)
static inline void transpose8x8_block_avx2(
    const float* __restrict src, int src_stride,
    float* __restrict dst, int dst_stride) {
    __m256 r0 = _mm256_loadu_ps(src + 0 * src_stride);
    __m256 r1 = _mm256_loadu_ps(src + 1 * src_stride);
    __m256 r2 = _mm256_loadu_ps(src + 2 * src_stride);
    __m256 r3 = _mm256_loadu_ps(src + 3 * src_stride);
    __m256 r4 = _mm256_loadu_ps(src + 4 * src_stride);
    __m256 r5 = _mm256_loadu_ps(src + 5 * src_stride);
    __m256 r6 = _mm256_loadu_ps(src + 6 * src_stride);
    __m256 r7 = _mm256_loadu_ps(src + 7 * src_stride);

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

    _mm256_storeu_ps(dst + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

template <bool Inverse>
static inline void execute_1d_single_thread(
    const FftPlan1D& plan,
    float* __restrict io_re, float* __restrict io_im,
    float* __restrict tmp_re, float* __restrict tmp_im) {
    const int n_stages = static_cast<int>(plan.stages.size());
    if (n_stages == 0) return;

    float* src_re = io_re;
    float* src_im = io_im;
    float* dst_re = tmp_re;
    float* dst_im = tmp_im;

    const float inv_scale = Inverse ? (1.0f / static_cast<float>(plan.N)) : 1.0f;

    for (int si = 0; si < n_stages; ++si) {
        const FftStage& st = plan.stages[static_cast<size_t>(si)];
        const float scale = (si == n_stages - 1) ? inv_scale : 1.0f;
        if (st.radix == 4) {
            if (st.s == 1) {
                stage_r4_s1_range<Inverse>(src_re, src_im, dst_re, dst_im, st.m, 0, st.m, scale);
            } else if (st.s == 4) {
                stage_r4_s4_range<Inverse>(src_re, src_im, dst_re, dst_im, st, 0, st.m, scale);
            } else {
                stage_r4_general_pq<Inverse>(src_re, src_im, dst_re, dst_im, st, 0, st.m, 0, st.s, scale);
            }
        } else {
            stage_r2_pq(src_re, src_im, dst_re, dst_im, st, 0, st.m, 0, st.s, scale);
        }
        std::swap(src_re, dst_re);
        std::swap(src_im, dst_im);
    }

    if (src_re != io_re) {
        std::memcpy(io_re, src_re, static_cast<size_t>(plan.N) * sizeof(float));
        std::memcpy(io_im, src_im, static_cast<size_t>(plan.N) * sizeof(float));
    }
}

template <bool Inverse>
static inline void execute_1d_omp(
    const FftPlan1D& plan,
    float* __restrict io_re, float* __restrict io_im,
    float* __restrict tmp_re, float* __restrict tmp_im) {
    const int n_stages = static_cast<int>(plan.stages.size());
    if (n_stages == 0) return;

    // Under OMP_WAIT_POLICY=PASSIVE, per-stage barriers cost more than the entire
    // AVX2+FMA Stockham pass for N <= 65536; only fork threads for N >= 131072.
    if (plan.N < 131072 || omp_get_max_threads() <= 1) {
        execute_1d_single_thread<Inverse>(plan, io_re, io_im, tmp_re, tmp_im);
        return;
    }

    const float inv_scale = Inverse ? (1.0f / static_cast<float>(plan.N)) : 1.0f;

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();

        float* src_re = io_re;
        float* src_im = io_im;
        float* dst_re = tmp_re;
        float* dst_im = tmp_im;

        for (int si = 0; si < n_stages; ++si) {
            const FftStage& st = plan.stages[static_cast<size_t>(si)];
            const float scale = (si == n_stages - 1) ? inv_scale : 1.0f;

            if (st.radix == 4) {
                if (st.s == 1) {
                    const int chunks = (st.m + 7) / 8;
                    const int c0 = (chunks * tid) / nthr;
                    const int c1 = (chunks * (tid + 1)) / nthr;
                    const int p0 = std::min(c0 * 8, st.m);
                    const int p1 = std::min(c1 * 8, st.m);
                    if (p0 < p1) {
                        stage_r4_s1_range<Inverse>(src_re, src_im, dst_re, dst_im, st.m, p0, p1, scale);
                    }
                } else if (st.s == 4) {
                    const int chunks = (st.m + 1) / 2;
                    const int c0 = (chunks * tid) / nthr;
                    const int c1 = (chunks * (tid + 1)) / nthr;
                    const int p0 = std::min(c0 * 2, st.m);
                    const int p1 = std::min(c1 * 2, st.m);
                    if (p0 < p1) {
                        stage_r4_s4_range<Inverse>(src_re, src_im, dst_re, dst_im, st, p0, p1, scale);
                    }
                } else if (st.m >= nthr) {
                    const int p0 = (st.m * tid) / nthr;
                    const int p1 = (st.m * (tid + 1)) / nthr;
                    if (p0 < p1) {
                        stage_r4_general_pq<Inverse>(src_re, src_im, dst_re, dst_im, st, p0, p1, 0, st.s, scale);
                    }
                } else {
                    const int q_chunks = (st.s + 7) / 8;
                    const int c0 = (q_chunks * tid) / nthr;
                    const int c1 = (q_chunks * (tid + 1)) / nthr;
                    const int q0 = std::min(c0 * 8, st.s);
                    const int q1 = std::min(c1 * 8, st.s);
                    if (q0 < q1) {
                        stage_r4_general_pq<Inverse>(src_re, src_im, dst_re, dst_im, st, 0, st.m, q0, q1, scale);
                    }
                }
            } else {
                if (st.m >= nthr) {
                    const int p0 = (st.m * tid) / nthr;
                    const int p1 = (st.m * (tid + 1)) / nthr;
                    if (p0 < p1) {
                        stage_r2_pq(src_re, src_im, dst_re, dst_im, st, p0, p1, 0, st.s, scale);
                    }
                } else {
                    const int q_chunks = (st.s + 7) / 8;
                    const int c0 = (q_chunks * tid) / nthr;
                    const int c1 = (q_chunks * (tid + 1)) / nthr;
                    const int q0 = std::min(c0 * 8, st.s);
                    const int q1 = std::min(c1 * 8, st.s);
                    if (q0 < q1) {
                        stage_r2_pq(src_re, src_im, dst_re, dst_im, st, 0, st.m, q0, q1, scale);
                    }
                }
            }
            #pragma omp barrier
            std::swap(src_re, dst_re);
            std::swap(src_im, dst_im);
        }

        if (src_re != io_re) {
            const int i0 = (plan.N * tid) / nthr;
            const int i1 = (plan.N * (tid + 1)) / nthr;
            if (i0 < i1) {
                std::memcpy(io_re + i0, src_re + i0, static_cast<size_t>(i1 - i0) * sizeof(float));
                std::memcpy(io_im + i0, src_im + i0, static_cast<size_t>(i1 - i0) * sizeof(float));
            }
        }
    }
}

} // namespace detail

// ============================================================================
// Public 1D, Batched-1D, and 2D AVX2+FMA+OpenMP FFT Entry Points
// ============================================================================
inline void fft_1d_avx2_omp(
    const FftPlan1D& plan,
    float* __restrict io_re, float* __restrict io_im,
    FftScratch1D& scratch) {
    if (plan.N <= 1) return;
    scratch.ensure(plan.N);
    if (plan.inverse) {
        detail::execute_1d_omp<true>(plan, io_re, io_im, scratch.buf_re.data(), scratch.buf_im.data());
    } else {
        detail::execute_1d_omp<false>(plan, io_re, io_im, scratch.buf_re.data(), scratch.buf_im.data());
    }
}

inline void fft_1d_batched_avx2_omp(
    const FftPlan1D& plan, int batch,
    float* __restrict io_re, float* __restrict io_im) {
    if (plan.N <= 1 || batch <= 0) return;
    const int N = plan.N;
    #pragma omp parallel if (static_cast<int64_t>(batch) * N >= 16384)
    {
        alignas(32) float stack_re[4096];
        alignas(32) float stack_im[4096];
        std::vector<float> heap_re, heap_im;
        float* tmp_re = stack_re;
        float* tmp_im = stack_im;
        if (N > 4096) {
            heap_re.resize(static_cast<size_t>(N));
            heap_im.resize(static_cast<size_t>(N));
            tmp_re = heap_re.data();
            tmp_im = heap_im.data();
        }
        #pragma omp for schedule(static)
        for (int b = 0; b < batch; ++b) {
            float* r = io_re + static_cast<size_t>(b) * N;
            float* i = io_im + static_cast<size_t>(b) * N;
            if (plan.inverse) {
                detail::execute_1d_single_thread<true>(plan, r, i, tmp_re, tmp_im);
            } else {
                detail::execute_1d_single_thread<false>(plan, r, i, tmp_re, tmp_im);
            }
        }
    }
}

inline void transpose_2d_avx2_omp(
    int R, int C,
    const float* __restrict src_re, const float* __restrict src_im,
    float* __restrict dst_re, float* __restrict dst_im) {
    const int rb = (R / 8) * 8;
    const int cb = (C / 8) * 8;
    #pragma omp parallel for schedule(static) if (static_cast<int64_t>(R) * C >= 16384)
    for (int r = 0; r < rb; r += 8) {
        for (int c = 0; c < cb; c += 8) {
            detail::transpose8x8_block_avx2(src_re + r * C + c, C, dst_re + c * R + r, R);
            detail::transpose8x8_block_avx2(src_im + r * C + c, C, dst_im + c * R + r, R);
        }
        for (int rr = r; rr < r + 8; ++rr) {
            for (int c = cb; c < C; ++c) {
                dst_re[c * R + rr] = src_re[rr * C + c];
                dst_im[c * R + rr] = src_im[rr * C + c];
            }
        }
    }
    for (int r = rb; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            dst_re[c * R + r] = src_re[r * C + c];
            dst_im[c * R + r] = src_im[r * C + c];
        }
    }
}

inline void fft_2d_avx2_omp(
    const FftPlan1D& row_plan, const FftPlan1D& col_plan,
    float* __restrict io_re, float* __restrict io_im,
    std::vector<float>& trans_re, std::vector<float>& trans_im) {
    const int R = col_plan.N;
    const int C = row_plan.N;
    const size_t total = static_cast<size_t>(R) * static_cast<size_t>(C);
    if (trans_re.size() < total) {
        trans_re.resize(total);
        trans_im.resize(total);
    }
    const int max_dim = std::max(R, C);
    const int rb = (R / 8) * 8;
    const int cb = (C / 8) * 8;
    float* tre = trans_re.data();
    float* tim = trans_im.data();

    // Fused single OpenMP parallel region across all 4 phases (rows -> transpose -> cols -> transpose)
    #pragma omp parallel if (total >= 16384)
    {
        alignas(32) float stack_re[4096];
        alignas(32) float stack_im[4096];
        std::vector<float> heap_re, heap_im;
        float* tmp_re = stack_re;
        float* tmp_im = stack_im;
        if (max_dim > 4096) {
            heap_re.resize(static_cast<size_t>(max_dim));
            heap_im.resize(static_cast<size_t>(max_dim));
            tmp_re = heap_re.data();
            tmp_im = heap_im.data();
        }

        // 1) Row-wise 1D FFTs
        #pragma omp for schedule(static)
        for (int r = 0; r < R; ++r) {
            float* rr = io_re + static_cast<size_t>(r) * C;
            float* ri = io_im + static_cast<size_t>(r) * C;
            if (row_plan.inverse) {
                detail::execute_1d_single_thread<true>(row_plan, rr, ri, tmp_re, tmp_im);
            } else {
                detail::execute_1d_single_thread<false>(row_plan, rr, ri, tmp_re, tmp_im);
            }
        }

        // 2) Transpose R x C -> C x R
        #pragma omp for schedule(static)
        for (int r = 0; r < rb; r += 8) {
            for (int c = 0; c < cb; c += 8) {
                detail::transpose8x8_block_avx2(io_re + r * C + c, C, tre + c * R + r, R);
                detail::transpose8x8_block_avx2(io_im + r * C + c, C, tim + c * R + r, R);
            }
            for (int rr = r; rr < r + 8; ++rr) {
                for (int c = cb; c < C; ++c) {
                    tre[c * R + rr] = io_re[rr * C + c];
                    tim[c * R + rr] = io_im[rr * C + c];
                }
            }
        }
        #pragma omp single
        {
            for (int r = rb; r < R; ++r) {
                for (int c = 0; c < C; ++c) {
                    tre[c * R + r] = io_re[r * C + c];
                    tim[c * R + r] = io_im[r * C + c];
                }
            }
        }

        // 3) Column-wise 1D FFTs (contiguous rows of length R)
        #pragma omp for schedule(static)
        for (int c = 0; c < C; ++c) {
            float* cr = tre + static_cast<size_t>(c) * R;
            float* ci = tim + static_cast<size_t>(c) * R;
            if (col_plan.inverse) {
                detail::execute_1d_single_thread<true>(col_plan, cr, ci, tmp_re, tmp_im);
            } else {
                detail::execute_1d_single_thread<false>(col_plan, cr, ci, tmp_re, tmp_im);
            }
        }

        // 4) Transpose C x R -> R x C
        #pragma omp for schedule(static)
        for (int c = 0; c < cb; c += 8) {
            for (int r = 0; r < rb; r += 8) {
                detail::transpose8x8_block_avx2(tre + c * R + r, R, io_re + r * C + c, C);
                detail::transpose8x8_block_avx2(tim + c * R + r, R, io_im + r * C + c, C);
            }
            for (int cc = c; cc < c + 8; ++cc) {
                for (int r = rb; r < R; ++r) {
                    io_re[r * C + cc] = tre[cc * R + r];
                    io_im[r * C + cc] = tim[cc * R + r];
                }
            }
        }
        #pragma omp single
        {
            for (int c = cb; c < C; ++c) {
                for (int r = 0; r < R; ++r) {
                    io_re[r * C + c] = tre[c * R + r];
                    io_im[r * C + c] = tim[c * R + r];
                }
            }
        }
    }
}

// ============================================================================
// Scalar Baselines & Exact FP64 Reference / Parseval Verifiers
// ============================================================================

// Exact O(N^2) FP64 DFT reference
inline void dft_1d_ref_fp64(
    int N, bool inverse,
    const float* in_re, const float* in_im,
    double* out_re, double* out_im) {
    const double sign = inverse ? 1.0 : -1.0;
    const double scale = inverse ? (1.0 / static_cast<double>(N)) : 1.0;
    const double base = sign * 2.0 * kPi / static_cast<double>(N);
    for (int k = 0; k < N; ++k) {
        double sr = 0.0, si = 0.0;
        for (int n = 0; n < N; ++n) {
            const double ang = base * static_cast<double>(static_cast<int64_t>(k) * n);
            const double wr = std::cos(ang);
            const double wi = std::sin(ang);
            const double xr = static_cast<double>(in_re[n]);
            const double xi = static_cast<double>(in_im[n]);
            sr += xr * wr - xi * wi;
            si += xr * wi + xi * wr;
        }
        out_re[k] = sr * scale;
        out_im[k] = si * scale;
    }
}

// Exact O(N log N) FP64 Radix-2 Cooley-Tukey FFT reference
inline void fft_1d_ref_fp64(
    int N, bool inverse,
    double* re, double* im) {
    if (N <= 1) return;
    // Bit-reversal permutation
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const double ang = sign * 2.0 * kPi / static_cast<double>(len);
        const double wlen_r = std::cos(ang);
        const double wlen_i = std::sin(ang);
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; ++j) {
                const int u = i + j;
                const int v = u + half;
                const double tr = re[v] * wr - im[v] * wi;
                const double ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] = re[u] + tr;
                im[u] = im[u] + ti;
                const double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(N);
        for (int i = 0; i < N; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

inline void fft_2d_ref_fp64(int R, int C, bool inverse, double* re, double* im) {
    for (int r = 0; r < R; ++r) {
        fft_1d_ref_fp64(C, inverse, re + r * C, im + r * C);
    }
    std::vector<double> col_r(static_cast<size_t>(R)), col_i(static_cast<size_t>(R));
    for (int c = 0; c < C; ++c) {
        for (int r = 0; r < R; ++r) {
            col_r[static_cast<size_t>(r)] = re[r * C + c];
            col_i[static_cast<size_t>(r)] = im[r * C + c];
        }
        fft_1d_ref_fp64(R, inverse, col_r.data(), col_i.data());
        for (int r = 0; r < R; ++r) {
            re[r * C + c] = col_r[static_cast<size_t>(r)];
            im[r * C + c] = col_i[static_cast<size_t>(r)];
        }
    }
}

// Clean scalar FP32 Cooley-Tukey Radix-2 FFT baseline (for honest speedup benchmark)
inline void fft_1d_scalar_fp32(int N, bool inverse, float* re, float* im) {
    if (N <= 1) return;
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const double ang = sign * 2.0 * kPi / static_cast<double>(len);
        const float wlen_r = static_cast<float>(std::cos(ang));
        const float wlen_i = static_cast<float>(std::sin(ang));
        for (int i = 0; i < N; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < half; ++j) {
                const int u = i + j;
                const int v = u + half;
                const float tr = re[v] * wr - im[v] * wi;
                const float ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] = re[u] + tr;
                im[u] = im[u] + ti;
                const float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(N);
        for (int i = 0; i < N; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

inline void fft_2d_scalar_fp32(int R, int C, bool inverse, float* re, float* im) {
    for (int r = 0; r < R; ++r) {
        fft_1d_scalar_fp32(C, inverse, re + r * C, im + r * C);
    }
    std::vector<float> col_r(static_cast<size_t>(R)), col_i(static_cast<size_t>(R));
    for (int c = 0; c < C; ++c) {
        for (int r = 0; r < R; ++r) {
            col_r[static_cast<size_t>(r)] = re[r * C + c];
            col_i[static_cast<size_t>(r)] = im[r * C + c];
        }
        fft_1d_scalar_fp32(R, inverse, col_r.data(), col_i.data());
        for (int r = 0; r < R; ++r) {
            re[r * C + c] = col_r[static_cast<size_t>(r)];
            im[r * C + c] = col_i[static_cast<size_t>(r)];
        }
    }
}

inline double parseval_relative_error(
    size_t N,
    const float* time_re, const float* time_im,
    const float* freq_re, const float* freq_im) {
    double e_time = 0.0, e_freq = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double tr = static_cast<double>(time_re[i]);
        const double ti = static_cast<double>(time_im[i]);
        const double fr = static_cast<double>(freq_re[i]);
        const double fi = static_cast<double>(freq_im[i]);
        e_time += tr * tr + ti * ti;
        e_freq += fr * fr + fi * fi;
    }
    e_freq /= static_cast<double>(N);
    if (e_time == 0.0) return e_freq;
    return std::fabs(e_time - e_freq) / e_time;
}

} // namespace northstar::kernels::v47
