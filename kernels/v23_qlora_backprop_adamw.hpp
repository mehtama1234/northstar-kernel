#pragma once
// v23_qlora_backprop_adamw:
// Hardware-Verified QLoRA Training Step on 4-Core x86_64 AVX2+FMA+OpenMP:
//   1) Frozen Q4_0 Base Forward via v5::q4_matmul_avx2_dp (direct 4-bit nibble unpack, 6.4x smaller than FP32)
//   2) AVX2+FMA+OpenMP 2x4 Register-Blocked LoRA Down-Projection: H[M, r] = X[M, K] @ A[r, K]^T
//   3) Single-Pass Fused LoRA Up-Projection + MSE Loss + dY + dB + dH:
//        - Streams Y_base and Target ONCE in 8-wide AVX2 tiles with ZERO dY DRAM materialization!
//        - Keeps H [M, r], b_tile [r, 8], dB_tile [r, 8], and thread-local dH [M, r] 100% L1d-resident.
//   4) AVX2+FMA+OpenMP 4x16 Register-Blocked LoRA Input Gradient: dA[r, K] = dH[M, r]^T @ X[M, K]
//   5) Fused Single-Pass AVX2+FMA+OpenMP AdamW Optimizer (fused_adamw_avx2_omp):
//        - Loads (p, g, m, v) ONCE into YMM registers and applies decoupled weight decay +
//          moment updates + bias-corrected AdamW step in a single DRAM pass (vs 4 separate passes).

#include "../oracle/oracle_qlora_train.hpp"
#include "v5_avx2_l2_dp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v23 {

using northstar::oracle::AdamWConfig;
using northstar::oracle::Q4Block;
using northstar::kernels::v1::hsum256_ps;

// ============================================================================
// 1. Fused Single-Pass AVX2+FMA+OpenMP AdamW Optimizer
//    Loads (p, g, m, v) once in YMM registers -> 1 DRAM pass instead of 4.
// ============================================================================
inline void fused_adamw_avx2_omp(
    size_t n,
    float* __restrict__ params,
    const float* __restrict__ grads,
    float* __restrict__ m_state,
    float* __restrict__ v_state,
    int step,
    float lr = 1e-3f,
    float beta1 = 0.9f,
    float beta2 = 0.999f,
    float eps = 1e-8f,
    float weight_decay = 0.01f
) {
    const double d_lr = static_cast<double>(lr);
    const double d_b1 = static_cast<double>(beta1);
    const double d_b2 = static_cast<double>(beta2);
    const double bc1 = 1.0 - std::pow(d_b1, step);
    const double bc2 = 1.0 - std::pow(d_b2, step);

    const float one_minus_b1 = static_cast<float>(1.0 - d_b1);
    const float one_minus_b2 = static_cast<float>(1.0 - d_b2);
    const float step_size    = static_cast<float>(d_lr / bc1);
    const float inv_bc2      = static_cast<float>(1.0 / bc2);
    const float decay        = static_cast<float>(1.0 - d_lr * static_cast<double>(weight_decay));

    const size_t n_vec = n & ~static_cast<size_t>(7);

    #pragma omp parallel for schedule(static) if(n >= 8192)
    for (size_t i = 0; i < n_vec; i += 8) {
        const __m256 vb1        = _mm256_set1_ps(beta1);
        const __m256 v1mb1      = _mm256_set1_ps(one_minus_b1);
        const __m256 vb2        = _mm256_set1_ps(beta2);
        const __m256 v1mb2      = _mm256_set1_ps(one_minus_b2);
        const __m256 v_inv_bc2  = _mm256_set1_ps(inv_bc2);
        const __m256 veps       = _mm256_set1_ps(eps);
        const __m256 v_step     = _mm256_set1_ps(step_size);
        const __m256 v_decay    = _mm256_set1_ps(decay);

        __m256 vp = _mm256_loadu_ps(params + i);
        __m256 vg = _mm256_loadu_ps(grads + i);
        __m256 vm = _mm256_loadu_ps(m_state + i);
        __m256 vv = _mm256_loadu_ps(v_state + i);

        // m = beta1 * m + (1 - beta1) * g
        vm = _mm256_fmadd_ps(vb1, vm, _mm256_mul_ps(v1mb1, vg));
        // v = beta2 * v + (1 - beta2) * g * g
        __m256 vg2 = _mm256_mul_ps(vg, vg);
        vv = _mm256_fmadd_ps(vb2, vv, _mm256_mul_ps(v1mb2, vg2));

        // denom = sqrt(v / bc2) + eps
        __m256 v_hat = _mm256_mul_ps(vv, v_inv_bc2);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(v_hat), veps);

        // p = p * (1 - lr * wd) - (lr / bc1) * m / denom
        __m256 upd = _mm256_div_ps(_mm256_mul_ps(v_step, vm), denom);
        vp = _mm256_fmsub_ps(vp, v_decay, upd);

        _mm256_storeu_ps(m_state + i, vm);
        _mm256_storeu_ps(v_state + i, vv);
        _mm256_storeu_ps(params + i, vp);
    }

    // Scalar tail for n % 8 != 0
    for (size_t i = n_vec; i < n; ++i) {
        float g = grads[i];
        float m = beta1 * m_state[i] + one_minus_b1 * g;
        float v = beta2 * v_state[i] + one_minus_b2 * g * g;
        float denom = std::sqrt(v * inv_bc2) + eps;
        float p = params[i] * decay - step_size * m / denom;
        m_state[i] = m;
        v_state[i] = v;
        params[i]  = p;
    }
}

inline void fused_adamw_avx2_omp(
    size_t n,
    float* __restrict__ params,
    const float* __restrict__ grads,
    float* __restrict__ m_state,
    float* __restrict__ v_state,
    int step,
    const AdamWConfig& cfg
) {
    fused_adamw_avx2_omp(n, params, grads, m_state, v_state, step,
                         cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
}

// ============================================================================
// 2. Reusable Workspace for Zero-Allocation QLoRA Training Steps
// ============================================================================
struct QLoRAWorkspace {
    std::vector<float> Y_base; // [M, N]
    std::vector<float> H;      // [M, r]
    std::vector<float> dH;     // [M, r]
    std::vector<float> dA;     // [r, K]
    std::vector<float> dB;     // [N, r]

    void ensure(int M, int N, int K, int r) {
        const size_t mn = static_cast<size_t>(M) * N;
        const size_t mr = static_cast<size_t>(M) * r;
        const size_t rk = static_cast<size_t>(r) * K;
        const size_t nr = static_cast<size_t>(N) * r;
        if (Y_base.size() < mn) Y_base.resize(mn);
        if (H.size() < mr)      H.resize(mr);
        if (dH.size() < mr)     dH.resize(mr);
        if (dA.size() < rk)     dA.resize(rk);
        if (dB.size() < nr)     dB.resize(nr);
    }
};

// ============================================================================
// Internal helper: H[M, r] = X[M, K] @ A[r, K]^T (2x4 AVX2+FMA+OMP)
// ============================================================================
inline void lora_down_proj_avx2_omp(
    int M, int K, int r,
    const float* __restrict__ X,
    const float* __restrict__ A,
    float* __restrict__ H
) {
    const int m_pairs = M / 2;
    const int r_quads = r / 4;
    const int k_vec = K & ~7;

    #pragma omp parallel for schedule(static) collapse(2) if(m_pairs * r_quads >= 4)
    for (int mp = 0; mp < m_pairs; ++mp) {
        for (int rq = 0; rq < r_quads; ++rq) {
            const int m = mp * 2;
            const int j = rq * 4;
            const float* x0 = X + static_cast<size_t>(m + 0) * K;
            const float* x1 = X + static_cast<size_t>(m + 1) * K;
            const float* a0 = A + static_cast<size_t>(j + 0) * K;
            const float* a1 = A + static_cast<size_t>(j + 1) * K;
            const float* a2 = A + static_cast<size_t>(j + 2) * K;
            const float* a3 = A + static_cast<size_t>(j + 3) * K;

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

            for (int k = 0; k < k_vec; k += 8) {
                __m256 vx0 = _mm256_loadu_ps(x0 + k);
                __m256 vx1 = _mm256_loadu_ps(x1 + k);

                __m256 va0 = _mm256_loadu_ps(a0 + k);
                c00 = _mm256_fmadd_ps(vx0, va0, c00);
                c10 = _mm256_fmadd_ps(vx1, va0, c10);

                __m256 va1 = _mm256_loadu_ps(a1 + k);
                c01 = _mm256_fmadd_ps(vx0, va1, c01);
                c11 = _mm256_fmadd_ps(vx1, va1, c11);

                __m256 va2 = _mm256_loadu_ps(a2 + k);
                c02 = _mm256_fmadd_ps(vx0, va2, c02);
                c12 = _mm256_fmadd_ps(vx1, va2, c12);

                __m256 va3 = _mm256_loadu_ps(a3 + k);
                c03 = _mm256_fmadd_ps(vx0, va3, c03);
                c13 = _mm256_fmadd_ps(vx1, va3, c13);
            }

            float s00 = hsum256_ps(c00), s01 = hsum256_ps(c01), s02 = hsum256_ps(c02), s03 = hsum256_ps(c03);
            float s10 = hsum256_ps(c10), s11 = hsum256_ps(c11), s12 = hsum256_ps(c12), s13 = hsum256_ps(c13);
            for (int k = k_vec; k < K; ++k) {
                float vx0 = x0[k], vx1 = x1[k];
                s00 += vx0 * a0[k]; s01 += vx0 * a1[k]; s02 += vx0 * a2[k]; s03 += vx0 * a3[k];
                s10 += vx1 * a0[k]; s11 += vx1 * a1[k]; s12 += vx1 * a2[k]; s13 += vx1 * a3[k];
            }

            H[static_cast<size_t>(m + 0) * r + j + 0] = s00;
            H[static_cast<size_t>(m + 0) * r + j + 1] = s01;
            H[static_cast<size_t>(m + 0) * r + j + 2] = s02;
            H[static_cast<size_t>(m + 0) * r + j + 3] = s03;
            H[static_cast<size_t>(m + 1) * r + j + 0] = s10;
            H[static_cast<size_t>(m + 1) * r + j + 1] = s11;
            H[static_cast<size_t>(m + 1) * r + j + 2] = s12;
            H[static_cast<size_t>(m + 1) * r + j + 3] = s13;
        }
    }

    // Remainder rows (M odd) or remainder ranks (r % 4 != 0)
    for (int m = 0; m < M; ++m) {
        const int j_start = (m < m_pairs * 2) ? (r_quads * 4) : 0;
        const float* xr = X + static_cast<size_t>(m) * K;
        for (int j = j_start; j < r; ++j) {
            const float* ar = A + static_cast<size_t>(j) * K;
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < k_vec; k += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(ar + k), acc);
            }
            float s = hsum256_ps(acc);
            for (int k = k_vec; k < K; ++k) s += xr[k] * ar[k];
            H[static_cast<size_t>(m) * r + j] = s;
        }
    }
}

// ============================================================================
// Internal helper: Fused LoRA Up + MSE Loss + dY + dB + dH (Zero dY DRAM!)
//   Computes:
//     Y[m, n]   = Y_base[m, n] + scale * dot(H[m], B[n])
//     loss      = 0.5 / (M * N) * sum((Y - Target)^2)
//     dB[n, j]  = scale * sum_m ((Y[m, n] - Target[m, n]) / (M * N)) * H[m, j]
//     dH[m, j]  = scale * sum_n ((Y[m, n] - Target[m, n]) / (M * N)) * B[n, j]
// ============================================================================
inline double fused_lora_up_mse_db_dh_avx2_omp(
    int M, int N, int r,
    float scale,
    const float* __restrict__ Y_base,  // [M, N]
    const float* __restrict__ Target,  // [M, N]
    const float* __restrict__ H,       // [M, r]
    const float* __restrict__ B,       // [N, r]
    float* __restrict__ dB,            // [N, r]
    float* __restrict__ dH,            // [M, r]
    float* __restrict__ out_Y = nullptr
) {
    const float inv_mn = 1.0f / (static_cast<float>(M) * static_cast<float>(N));
    const float scale_inv_mn = scale * inv_mn;
    const int n_tiles = N / 8;
    const int r_quads = r / 4;

    std::fill(dH, dH + static_cast<size_t>(M) * r, 0.0f);
    double total_loss_sq = 0.0;

    #pragma omp parallel
    {
        std::vector<float> dH_local(static_cast<size_t>(M) * r, 0.0f);
        std::vector<float> b_tile(static_cast<size_t>(r) * 8);
        std::vector<float> db_tile(static_cast<size_t>(r) * 8);
        double local_loss_sq = 0.0;

        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256 v_s_inv_mn = _mm256_set1_ps(scale_inv_mn);

        #pragma omp for schedule(static)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n = nt * 8;

            // Pack B[n..n+7, 0..r-1] -> b_tile[j][0..7] (L1d resident)
            for (int j = 0; j < r; ++j) {
                float* dst = b_tile.data() + static_cast<size_t>(j) * 8;
                dst[0] = B[static_cast<size_t>(n + 0) * r + j];
                dst[1] = B[static_cast<size_t>(n + 1) * r + j];
                dst[2] = B[static_cast<size_t>(n + 2) * r + j];
                dst[3] = B[static_cast<size_t>(n + 3) * r + j];
                dst[4] = B[static_cast<size_t>(n + 4) * r + j];
                dst[5] = B[static_cast<size_t>(n + 5) * r + j];
                dst[6] = B[static_cast<size_t>(n + 6) * r + j];
                dst[7] = B[static_cast<size_t>(n + 7) * r + j];
            }
            std::fill(db_tile.begin(), db_tile.end(), 0.0f);

            for (int m = 0; m < M; ++m) {
                const float* hm = H + static_cast<size_t>(m) * r;

                // 1. LoRA up-projection: vy_lora = sum_j H[m, j] * b_tile[j][0..7]
                __m256 vy_lora = _mm256_setzero_ps();
                for (int j = 0; j < r; ++j) {
                    vy_lora = _mm256_fmadd_ps(
                        _mm256_set1_ps(hm[j]),
                        _mm256_loadu_ps(b_tile.data() + static_cast<size_t>(j) * 8),
                        vy_lora
                    );
                }

                // 2. Fuse Y_base + scale * Y_lora - Target -> diff, loss, scaled dY
                const size_t y_off = static_cast<size_t>(m) * N + n;
                __m256 vy = _mm256_fmadd_ps(vscale, vy_lora, _mm256_loadu_ps(Y_base + y_off));
                if (out_Y) _mm256_storeu_ps(out_Y + y_off, vy);

                __m256 vdiff = _mm256_sub_ps(vy, _mm256_loadu_ps(Target + y_off));
                local_loss_sq += static_cast<double>(hsum256_ps(_mm256_mul_ps(vdiff, vdiff)));

                __m256 vdy_s = _mm256_mul_ps(vdiff, v_s_inv_mn); // scale * dY[m, n..n+7]

                // 3. Fuse dB_tile and dH_local accumulation (4 ranks at a time)
                float* dhm = dH_local.data() + static_cast<size_t>(m) * r;
                int j = 0;
                for (; j < r_quads * 4; j += 4) {
                    const float* bt0 = b_tile.data() + static_cast<size_t>(j + 0) * 8;
                    const float* bt1 = b_tile.data() + static_cast<size_t>(j + 1) * 8;
                    const float* bt2 = b_tile.data() + static_cast<size_t>(j + 2) * 8;
                    const float* bt3 = b_tile.data() + static_cast<size_t>(j + 3) * 8;

                    float* db0 = db_tile.data() + static_cast<size_t>(j + 0) * 8;
                    float* db1 = db_tile.data() + static_cast<size_t>(j + 1) * 8;
                    float* db2 = db_tile.data() + static_cast<size_t>(j + 2) * 8;
                    float* db3 = db_tile.data() + static_cast<size_t>(j + 3) * 8;

                    _mm256_storeu_ps(db0, _mm256_fmadd_ps(_mm256_set1_ps(hm[j + 0]), vdy_s, _mm256_loadu_ps(db0)));
                    _mm256_storeu_ps(db1, _mm256_fmadd_ps(_mm256_set1_ps(hm[j + 1]), vdy_s, _mm256_loadu_ps(db1)));
                    _mm256_storeu_ps(db2, _mm256_fmadd_ps(_mm256_set1_ps(hm[j + 2]), vdy_s, _mm256_loadu_ps(db2)));
                    _mm256_storeu_ps(db3, _mm256_fmadd_ps(_mm256_set1_ps(hm[j + 3]), vdy_s, _mm256_loadu_ps(db3)));

                    __m256 p0 = _mm256_mul_ps(vdy_s, _mm256_loadu_ps(bt0));
                    __m256 p1 = _mm256_mul_ps(vdy_s, _mm256_loadu_ps(bt1));
                    __m256 p2 = _mm256_mul_ps(vdy_s, _mm256_loadu_ps(bt2));
                    __m256 p3 = _mm256_mul_ps(vdy_s, _mm256_loadu_ps(bt3));

                    __m256 s01   = _mm256_hadd_ps(p0, p1);
                    __m256 s23   = _mm256_hadd_ps(p2, p3);
                    __m256 s0123 = _mm256_hadd_ps(s01, s23);
                    __m128 sum4  = _mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1));
                    _mm_storeu_ps(dhm + j, _mm_add_ps(_mm_loadu_ps(dhm + j), sum4));
                }
                for (; j < r; ++j) {
                    float* dbj = db_tile.data() + static_cast<size_t>(j) * 8;
                    _mm256_storeu_ps(dbj, _mm256_fmadd_ps(_mm256_set1_ps(hm[j]), vdy_s, _mm256_loadu_ps(dbj)));
                    __m256 pj = _mm256_mul_ps(vdy_s, _mm256_loadu_ps(b_tile.data() + static_cast<size_t>(j) * 8));
                    dhm[j] += hsum256_ps(pj);
                }
            }

            // Unpack db_tile[j][0..7] -> dB[n..n+7, j]
            for (int c = 0; c < 8; ++c) {
                float* dst = dB + static_cast<size_t>(n + c) * r;
                for (int j = 0; j < r; ++j) {
                    dst[j] = db_tile[static_cast<size_t>(j) * 8 + c];
                }
            }
        }

        // Scalar tail for N % 8 != 0
        #pragma omp single
        {
            for (int n = n_tiles * 8; n < N; ++n) {
                const float* bn = B + static_cast<size_t>(n) * r;
                float* dbn = dB + static_cast<size_t>(n) * r;
                std::fill(dbn, dbn + r, 0.0f);
                for (int m = 0; m < M; ++m) {
                    const float* hm = H + static_cast<size_t>(m) * r;
                    float y_lora = 0.0f;
                    for (int j = 0; j < r; ++j) y_lora += hm[j] * bn[j];
                    const size_t y_off = static_cast<size_t>(m) * N + n;
                    float y_val = Y_base[y_off] + scale * y_lora;
                    if (out_Y) out_Y[y_off] = y_val;
                    float diff = y_val - Target[y_off];
                    local_loss_sq += static_cast<double>(diff) * static_cast<double>(diff);
                    float dy_s = diff * scale_inv_mn;
                    float* dhm = dH_local.data() + static_cast<size_t>(m) * r;
                    for (int j = 0; j < r; ++j) {
                        dbn[j] += dy_s * hm[j];
                        dhm[j] += dy_s * bn[j];
                    }
                }
            }
        }

        #pragma omp critical
        {
            total_loss_sq += local_loss_sq;
            const size_t mr = static_cast<size_t>(M) * r;
            for (size_t i = 0; i < mr; ++i) {
                dH[i] += dH_local[i];
            }
        }
    }

    return 0.5 * total_loss_sq / (static_cast<double>(M) * static_cast<double>(N));
}

// ============================================================================
// Internal helper: dA[r, K] = dH[M, r]^T @ X[M, K] (4x16 AVX2+FMA+OMP)
// ============================================================================
inline void lora_grad_a_avx2_omp(
    int M, int K, int r,
    const float* __restrict__ dH, // [M, r]
    const float* __restrict__ X,  // [M, K]
    float* __restrict__ dA        // [r, K]
) {
    const int k_tiles = K / 16;
    const int r_quads = r / 4;

    #pragma omp parallel for schedule(static) if(k_tiles >= 4)
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k = kt * 16;

        for (int rq = 0; rq < r_quads; ++rq) {
            const int j = rq * 4;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();

            for (int m = 0; m < M; ++m) {
                const float* xm = X + static_cast<size_t>(m) * K + k;
                const float* dhm = dH + static_cast<size_t>(m) * r + j;
                __m256 vx0 = _mm256_loadu_ps(xm + 0);
                __m256 vx1 = _mm256_loadu_ps(xm + 8);

                __m256 vd0 = _mm256_set1_ps(dhm[0]);
                a00 = _mm256_fmadd_ps(vd0, vx0, a00);
                a01 = _mm256_fmadd_ps(vd0, vx1, a01);

                __m256 vd1 = _mm256_set1_ps(dhm[1]);
                a10 = _mm256_fmadd_ps(vd1, vx0, a10);
                a11 = _mm256_fmadd_ps(vd1, vx1, a11);

                __m256 vd2 = _mm256_set1_ps(dhm[2]);
                a20 = _mm256_fmadd_ps(vd2, vx0, a20);
                a21 = _mm256_fmadd_ps(vd2, vx1, a21);

                __m256 vd3 = _mm256_set1_ps(dhm[3]);
                a30 = _mm256_fmadd_ps(vd3, vx0, a30);
                a31 = _mm256_fmadd_ps(vd3, vx1, a31);
            }

            _mm256_storeu_ps(dA + static_cast<size_t>(j + 0) * K + k + 0, a00);
            _mm256_storeu_ps(dA + static_cast<size_t>(j + 0) * K + k + 8, a01);
            _mm256_storeu_ps(dA + static_cast<size_t>(j + 1) * K + k + 0, a10);
            _mm256_storeu_ps(dA + static_cast<size_t>(j + 1) * K + k + 8, a11);
            _mm256_storeu_ps(dA + static_cast<size_t>(j + 2) * K + k + 0, a20);
            _mm256_storeu_ps(dA + static_cast<size_t>(j + 2) * K + k + 8, a21);
            _mm256_storeu_ps(dA + static_cast<size_t>(j + 3) * K + k + 0, a30);
            _mm256_storeu_ps(dA + static_cast<size_t>(j + 3) * K + k + 8, a31);
        }

        // Tail ranks (r % 4 != 0) for this K-tile
        for (int j = r_quads * 4; j < r; ++j) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int m = 0; m < M; ++m) {
                const float* xm = X + static_cast<size_t>(m) * K + k;
                __m256 vd = _mm256_set1_ps(dH[static_cast<size_t>(m) * r + j]);
                a0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(xm + 0), a0);
                a1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(xm + 8), a1);
            }
            _mm256_storeu_ps(dA + static_cast<size_t>(j) * K + k + 0, a0);
            _mm256_storeu_ps(dA + static_cast<size_t>(j) * K + k + 8, a1);
        }
    }

    // Scalar tail for K % 16 != 0
    for (int j = 0; j < r; ++j) {
        for (int k = k_tiles * 16; k < K; ++k) {
            float acc = 0.0f;
            for (int m = 0; m < M; ++m) {
                acc += dH[static_cast<size_t>(m) * r + j] * X[static_cast<size_t>(m) * K + k];
            }
            dA[static_cast<size_t>(j) * K + k] = acc;
        }
    }
}

// ============================================================================
// 3. Full QLoRA Training Step: Frozen Q4_0 Forward + Fused LoRA Backward + AdamW
// ============================================================================
inline double qlora_train_step_avx2_omp(
    int M, int N, int K, int r,
    float scale,
    const float* X,          // [M, K]
    const Q4Block* W_q4,     // [N, K/32] frozen Q4_0 base
    const float* Target,     // [M, N]
    float* A,                // [r, K] in-out
    float* B,                // [N, r] in-out
    float* mA,               // [r, K] in-out
    float* vA,               // [r, K] in-out
    float* mB,               // [N, r] in-out
    float* vB,               // [N, r] in-out
    int step,
    QLoRAWorkspace& ws,
    const AdamWConfig& cfg = AdamWConfig{},
    float* out_Y = nullptr,
    float* out_dA = nullptr,
    float* out_dB = nullptr
) {
    ws.ensure(M, N, K, r);

    // 1. Frozen Q4_0 base forward: Y_base[M, N] = X[M, K] @ dequant(W_q4[N, K])^T
    northstar::kernels::v5::q4_matmul_avx2_dp(M, N, K, X, W_q4, ws.Y_base.data());

    // 2. LoRA down-projection: H[M, r] = X[M, K] @ A[r, K]^T
    lora_down_proj_avx2_omp(M, K, r, X, A, ws.H.data());

    // 3. Fused LoRA up-projection + MSE loss + dB + dH (zero dY DRAM materialization)
    double loss = fused_lora_up_mse_db_dh_avx2_omp(
        M, N, r, scale,
        ws.Y_base.data(), Target, ws.H.data(), B,
        ws.dB.data(), ws.dH.data(), out_Y
    );

    // 4. LoRA A gradient: dA[r, K] = dH[M, r]^T @ X[M, K]
    lora_grad_a_avx2_omp(M, K, r, ws.dH.data(), X, ws.dA.data());

    if (out_dA) std::copy(ws.dA.begin(), ws.dA.begin() + static_cast<size_t>(r) * K, out_dA);
    if (out_dB) std::copy(ws.dB.begin(), ws.dB.begin() + static_cast<size_t>(N) * r, out_dB);

    // 5. Fused single-pass AVX2+OMP AdamW update on A and B
    fused_adamw_avx2_omp(static_cast<size_t>(r) * K, A, ws.dA.data(), mA, vA, step, cfg);
    fused_adamw_avx2_omp(static_cast<size_t>(N) * r, B, ws.dB.data(), mB, vB, step, cfg);

    return loss;
}

// Convenience overload with internal static workspace
inline double qlora_train_step_avx2_omp(
    int M, int N, int K, int r,
    float scale,
    const float* X,
    const Q4Block* W_q4,
    const float* Target,
    float* A, float* B,
    float* mA, float* vA,
    float* mB, float* vB,
    int step,
    const AdamWConfig& cfg = AdamWConfig{},
    float* out_Y = nullptr,
    float* out_dA = nullptr,
    float* out_dB = nullptr
) {
    static QLoRAWorkspace ws;
    return qlora_train_step_avx2_omp(
        M, N, K, r, scale, X, W_q4, Target,
        A, B, mA, vA, mB, vB, step, ws, cfg,
        out_Y, out_dA, out_dB
    );
}

} // namespace northstar::kernels::v23
