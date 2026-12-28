#pragma once
// NorthStar-Kernel v10.0 Track 1:
//   Diffusion Transformer (DiT-XL/2) adaLN-Zero + Flow-Matching Heun ODE Stepper
//   Hardware target: x86_64 AVX2 + FMA + OpenMP (4T)
//
// Kernels:
//   1) dit_adaln_zero_modulate_avx2_omp : Single-pass L1-resident LayerNorm +
//      (1 + scale[b]) + shift[b] modulation with zero intermediate DRAM traffic.
//   2) dit_adaln_gated_residual_avx2_omp: Fused AVX2+FMA+OpenMP X += gate[b] * Y.
//   3) flow_matching_heun_step_avx2_omp : 4-way unrolled AVX2+FMA+OpenMP 2nd-order
//      Heun ODE step x_next = x_t + 0.5 * dt * (v1 + v2).

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace northstar::kernels::v29 {

namespace detail {

static inline double hsum256_pd(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s  = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

static inline double hsum256_ps_as_f64(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m256d d_lo = _mm256_cvtps_pd(lo);
    __m256d d_hi = _mm256_cvtps_pd(hi);
    return hsum256_pd(_mm256_add_pd(d_lo, d_hi));
}

} // namespace detail

// ---------------------------------------------------------------------------
// 1. DiT-XL/2 adaLN-Zero Single-Pass L1-Resident Modulation
//    Out[b, t, d] = LayerNorm(X[b, t, :])[d] * (1 + scale[b, d]) + shift[b, d]
//
//    - Pass 1 (stats): Single pass over X[b, t, :] using 4-way unrolled AVX2+FMA
//      (32 floats/iter) with FP64 lane reduction, warming the 4.5 KiB token row
//      into L1d cache.
//    - Pass 2 (modulate): Reads X[b, t, :], scale[b, :], and shift[b, :]
//      directly from L1d cache, applies fused FMA normalization & modulation,
//      and writes Out[b, t, :] directly to memory. Zero intermediate normalized
//      tensor is ever materialized in DRAM.
// ---------------------------------------------------------------------------
inline void dit_adaln_zero_modulate_avx2_omp(
    int B,
    int N_tok,
    int D,
    const float* __restrict__ X,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    float* __restrict__ Out,
    float eps = 1e-6f
) {
    if (B <= 0 || N_tok <= 0 || D <= 0) return;

    const double inv_d = 1.0 / static_cast<double>(D);
    const double eps_d = static_cast<double>(eps);

    #pragma omp parallel for schedule(static) collapse(2)
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < N_tok; ++t) {
            const float* __restrict__ s_row = scale + static_cast<size_t>(b) * static_cast<size_t>(D);
            const float* __restrict__ h_row = shift + static_cast<size_t>(b) * static_cast<size_t>(D);
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(N_tok) +
                                 static_cast<size_t>(t)) * static_cast<size_t>(D);
            const float* __restrict__ x_row = X + base;
            float* __restrict__ out_row = Out + base;

            // --- Pass 1: Single-pass 4-way unrolled AVX2+FMA mean & variance (32 floats/iter) ---
            __m256 vsum0 = _mm256_setzero_ps();
            __m256 vsum1 = _mm256_setzero_ps();
            __m256 vsum2 = _mm256_setzero_ps();
            __m256 vsum3 = _mm256_setzero_ps();

            __m256 vsq0 = _mm256_setzero_ps();
            __m256 vsq1 = _mm256_setzero_ps();
            __m256 vsq2 = _mm256_setzero_ps();
            __m256 vsq3 = _mm256_setzero_ps();

            int d = 0;
            for (; d + 31 < D; d += 32) {
                __m256 x0 = _mm256_loadu_ps(x_row + d);
                __m256 x1 = _mm256_loadu_ps(x_row + d + 8);
                __m256 x2 = _mm256_loadu_ps(x_row + d + 16);
                __m256 x3 = _mm256_loadu_ps(x_row + d + 24);

                vsum0 = _mm256_add_ps(vsum0, x0);
                vsum1 = _mm256_add_ps(vsum1, x1);
                vsum2 = _mm256_add_ps(vsum2, x2);
                vsum3 = _mm256_add_ps(vsum3, x3);

                vsq0 = _mm256_fmadd_ps(x0, x0, vsq0);
                vsq1 = _mm256_fmadd_ps(x1, x1, vsq1);
                vsq2 = _mm256_fmadd_ps(x2, x2, vsq2);
                vsq3 = _mm256_fmadd_ps(x3, x3, vsq3);
            }

            double sum = detail::hsum256_ps_as_f64(vsum0) + detail::hsum256_ps_as_f64(vsum1)
                       + detail::hsum256_ps_as_f64(vsum2) + detail::hsum256_ps_as_f64(vsum3);
            double sq  = detail::hsum256_ps_as_f64(vsq0)  + detail::hsum256_ps_as_f64(vsq1)
                       + detail::hsum256_ps_as_f64(vsq2)  + detail::hsum256_ps_as_f64(vsq3);

            for (; d < D; ++d) {
                const double xv = static_cast<double>(x_row[d]);
                sum += xv;
                sq  += xv * xv;
            }

            const double mean = sum * inv_d;
            double var = sq * inv_d - mean * mean;
            if (var < 0.0) var = 0.0;
            const double inv_std = 1.0 / std::sqrt(var + eps_d);

            const float inv_std_f      = static_cast<float>(inv_std);
            const float neg_mean_inv_f = static_cast<float>(-mean * inv_std);

            // --- Pass 2: L1-resident fused normalize + (1 + scale) + shift (32 floats/iter) ---
            const __m256 v_inv_std      = _mm256_set1_ps(inv_std_f);
            const __m256 v_neg_mean_inv = _mm256_set1_ps(neg_mean_inv_f);
            const __m256 v_one          = _mm256_set1_ps(1.0f);

            d = 0;
            for (; d + 31 < D; d += 32) {
                __m256 vx0 = _mm256_loadu_ps(x_row + d);
                __m256 vx1 = _mm256_loadu_ps(x_row + d + 8);
                __m256 vx2 = _mm256_loadu_ps(x_row + d + 16);
                __m256 vx3 = _mm256_loadu_ps(x_row + d + 24);

                __m256 vs0 = _mm256_loadu_ps(s_row + d);
                __m256 vs1 = _mm256_loadu_ps(s_row + d + 8);
                __m256 vs2 = _mm256_loadu_ps(s_row + d + 16);
                __m256 vs3 = _mm256_loadu_ps(s_row + d + 24);

                __m256 vh0 = _mm256_loadu_ps(h_row + d);
                __m256 vh1 = _mm256_loadu_ps(h_row + d + 8);
                __m256 vh2 = _mm256_loadu_ps(h_row + d + 16);
                __m256 vh3 = _mm256_loadu_ps(h_row + d + 24);

                __m256 vn0 = _mm256_fmadd_ps(vx0, v_inv_std, v_neg_mean_inv);
                __m256 vn1 = _mm256_fmadd_ps(vx1, v_inv_std, v_neg_mean_inv);
                __m256 vn2 = _mm256_fmadd_ps(vx2, v_inv_std, v_neg_mean_inv);
                __m256 vn3 = _mm256_fmadd_ps(vx3, v_inv_std, v_neg_mean_inv);

                __m256 vm0 = _mm256_add_ps(v_one, vs0);
                __m256 vm1 = _mm256_add_ps(v_one, vs1);
                __m256 vm2 = _mm256_add_ps(v_one, vs2);
                __m256 vm3 = _mm256_add_ps(v_one, vs3);

                _mm256_storeu_ps(out_row + d,      _mm256_fmadd_ps(vn0, vm0, vh0));
                _mm256_storeu_ps(out_row + d + 8,  _mm256_fmadd_ps(vn1, vm1, vh1));
                _mm256_storeu_ps(out_row + d + 16, _mm256_fmadd_ps(vn2, vm2, vh2));
                _mm256_storeu_ps(out_row + d + 24, _mm256_fmadd_ps(vn3, vm3, vh3));
            }
            for (; d + 7 < D; d += 8) {
                __m256 vx = _mm256_loadu_ps(x_row + d);
                __m256 vs = _mm256_loadu_ps(s_row + d);
                __m256 vh = _mm256_loadu_ps(h_row + d);
                __m256 vn = _mm256_fmadd_ps(vx, v_inv_std, v_neg_mean_inv);
                __m256 vm = _mm256_add_ps(v_one, vs);
                _mm256_storeu_ps(out_row + d, _mm256_fmadd_ps(vn, vm, vh));
            }
            for (; d < D; ++d) {
                const float vn = x_row[d] * inv_std_f + neg_mean_inv_f;
                out_row[d] = vn * (1.0f + s_row[d]) + h_row[d];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. DiT-XL/2 adaLN-Zero Gated Residual
//    X[b, t, d] += gate[b, d] * Y[b, t, d]
// ---------------------------------------------------------------------------
inline void dit_adaln_gated_residual_avx2_omp(
    int B,
    int N_tok,
    int D,
    float* __restrict__ X,
    const float* __restrict__ Y,
    const float* __restrict__ gate
) {
    if (B <= 0 || N_tok <= 0 || D <= 0) return;

    #pragma omp parallel for schedule(static) collapse(2)
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < N_tok; ++t) {
            const float* __restrict__ g_row = gate + static_cast<size_t>(b) * static_cast<size_t>(D);
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(N_tok) +
                                 static_cast<size_t>(t)) * static_cast<size_t>(D);
            float* __restrict__ x_row = X + base;
            const float* __restrict__ y_row = Y + base;

            int d = 0;
            for (; d + 31 < D; d += 32) {
                __m256 vx0 = _mm256_loadu_ps(x_row + d);
                __m256 vx1 = _mm256_loadu_ps(x_row + d + 8);
                __m256 vx2 = _mm256_loadu_ps(x_row + d + 16);
                __m256 vx3 = _mm256_loadu_ps(x_row + d + 24);

                __m256 vy0 = _mm256_loadu_ps(y_row + d);
                __m256 vy1 = _mm256_loadu_ps(y_row + d + 8);
                __m256 vy2 = _mm256_loadu_ps(y_row + d + 16);
                __m256 vy3 = _mm256_loadu_ps(y_row + d + 24);

                __m256 vg0 = _mm256_loadu_ps(g_row + d);
                __m256 vg1 = _mm256_loadu_ps(g_row + d + 8);
                __m256 vg2 = _mm256_loadu_ps(g_row + d + 16);
                __m256 vg3 = _mm256_loadu_ps(g_row + d + 24);

                _mm256_storeu_ps(x_row + d,      _mm256_fmadd_ps(vg0, vy0, vx0));
                _mm256_storeu_ps(x_row + d + 8,  _mm256_fmadd_ps(vg1, vy1, vx1));
                _mm256_storeu_ps(x_row + d + 16, _mm256_fmadd_ps(vg2, vy2, vx2));
                _mm256_storeu_ps(x_row + d + 24, _mm256_fmadd_ps(vg3, vy3, vx3));
            }
            for (; d + 7 < D; d += 8) {
                __m256 vx = _mm256_loadu_ps(x_row + d);
                __m256 vy = _mm256_loadu_ps(y_row + d);
                __m256 vg = _mm256_loadu_ps(g_row + d);
                _mm256_storeu_ps(x_row + d, _mm256_fmadd_ps(vg, vy, vx));
            }
            for (; d < D; ++d) {
                x_row[d] += g_row[d] * y_row[d];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Flow-Matching 2nd-Order Heun ODE Stepper (4-Way Unrolled AVX2+FMA+OpenMP)
//    x_next[i] = x_t[i] + 0.5 * dt * (v1[i] + v2[i])
//
//    Uses 32-float (128-byte) aligned thread partitions to eliminate false sharing,
//    and non-temporal streaming stores (_mm256_stream_ps) when x_next is 32-byte
//    aligned and N >= 1M floats to bypass Read-For-Ownership (RFO) DRAM traffic.
// ---------------------------------------------------------------------------
inline void flow_matching_heun_step_avx2_omp(
    size_t N,
    const float* __restrict__ x_t,
    const float* __restrict__ v1,
    const float* __restrict__ v2,
    float dt,
    float* __restrict__ x_next
) {
    if (N == 0) return;

    const float half_dt = 0.5f * dt;
    const bool use_stream =
        (N >= (1ULL << 20)) &&
        ((reinterpret_cast<uintptr_t>(x_next) & 31ULL) == 0ULL);

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();

        // Partition in multiples of 32 floats (128 bytes = 2 cache lines)
        const size_t total_blocks = N / 32;
        const size_t blocks_per_thread = (total_blocks + static_cast<size_t>(nthreads) - 1) /
                                         static_cast<size_t>(nthreads);
        const size_t b_start = std::min(static_cast<size_t>(tid) * blocks_per_thread, total_blocks);
        const size_t b_end   = std::min(b_start + blocks_per_thread, total_blocks);
        const size_t i_start = b_start * 32;
        const size_t i_end   = b_end * 32;

        const __m256 v_half_dt = _mm256_set1_ps(half_dt);

        if (use_stream) {
            for (size_t i = i_start; i < i_end; i += 32) {
                __m256 vx0 = _mm256_loadu_ps(x_t + i);
                __m256 va0 = _mm256_loadu_ps(v1  + i);
                __m256 vb0 = _mm256_loadu_ps(v2  + i);

                __m256 vx1 = _mm256_loadu_ps(x_t + i + 8);
                __m256 va1 = _mm256_loadu_ps(v1  + i + 8);
                __m256 vb1 = _mm256_loadu_ps(v2  + i + 8);

                __m256 vx2 = _mm256_loadu_ps(x_t + i + 16);
                __m256 va2 = _mm256_loadu_ps(v1  + i + 16);
                __m256 vb2 = _mm256_loadu_ps(v2  + i + 16);

                __m256 vx3 = _mm256_loadu_ps(x_t + i + 24);
                __m256 va3 = _mm256_loadu_ps(v1  + i + 24);
                __m256 vb3 = _mm256_loadu_ps(v2  + i + 24);

                __m256 r0 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va0, vb0), vx0);
                __m256 r1 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va1, vb1), vx1);
                __m256 r2 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va2, vb2), vx2);
                __m256 r3 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va3, vb3), vx3);

                _mm256_stream_ps(x_next + i,      r0);
                _mm256_stream_ps(x_next + i + 8,  r1);
                _mm256_stream_ps(x_next + i + 16, r2);
                _mm256_stream_ps(x_next + i + 24, r3);
            }
        } else {
            for (size_t i = i_start; i < i_end; i += 32) {
                __m256 vx0 = _mm256_loadu_ps(x_t + i);
                __m256 va0 = _mm256_loadu_ps(v1  + i);
                __m256 vb0 = _mm256_loadu_ps(v2  + i);

                __m256 vx1 = _mm256_loadu_ps(x_t + i + 8);
                __m256 va1 = _mm256_loadu_ps(v1  + i + 8);
                __m256 vb1 = _mm256_loadu_ps(v2  + i + 8);

                __m256 vx2 = _mm256_loadu_ps(x_t + i + 16);
                __m256 va2 = _mm256_loadu_ps(v1  + i + 16);
                __m256 vb2 = _mm256_loadu_ps(v2  + i + 16);

                __m256 vx3 = _mm256_loadu_ps(x_t + i + 24);
                __m256 va3 = _mm256_loadu_ps(v1  + i + 24);
                __m256 vb3 = _mm256_loadu_ps(v2  + i + 24);

                __m256 r0 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va0, vb0), vx0);
                __m256 r1 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va1, vb1), vx1);
                __m256 r2 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va2, vb2), vx2);
                __m256 r3 = _mm256_fmadd_ps(v_half_dt, _mm256_add_ps(va3, vb3), vx3);

                _mm256_storeu_ps(x_next + i,      r0);
                _mm256_storeu_ps(x_next + i + 8,  r1);
                _mm256_storeu_ps(x_next + i + 16, r2);
                _mm256_storeu_ps(x_next + i + 24, r3);
            }
        }

        // Tail handled by thread 0
        if (tid == 0) {
            for (size_t i = total_blocks * 32; i < N; ++i) {
                x_next[i] = x_t[i] + half_dt * (v1[i] + v2[i]);
            }
        }
    }

    if (use_stream) {
        _mm_sfence();
    }
}

} // namespace northstar::kernels::v29
