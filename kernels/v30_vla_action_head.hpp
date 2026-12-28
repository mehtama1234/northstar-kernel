#pragma once
// v30_vla_action_head:
// Hardware-verified Real-Time Physical AI / Vision-Language-Action (VLA)
// Diffusion Action-Chunking Control Head (AVX2 + FMA + OpenMP).
//
// Targets strict 100 Hz (< 10 ms) and 10 Hz (< 100 ms) robot control deadlines:
//   - Single OpenMP parallel region across the entire control tick with minimal
//     barriers (zero redundant single regions across the 4 flow-matching steps).
//   - Stack-allocated 32B-aligned L1d-resident buffers (< 6 KB, zero heap allocs).
//   - Step 1: 4-row register-blocked AVX2+FMA proprio-conditioned attention pooling
//             over 196 x 256 ViT scene tokens with vectorized Cody-Waite exp softmax
//             and false-sharing-free 64-float-per-thread context accumulation.
//   - Step 2: 4-step Flow-Matching Action Denoiser (400 -> 512 SiLU -> 112) using
//             1x4 register-blocked Q8_0 dequant-in-register AVX2+FMA micro-kernels
//             (128-bit paired int8 loads), 4-way transpose horizontal reduction,
//             fused bias+SiLU, and fused Euler update.
//   - Step 3: Vectorized AVX2 Hard Safety-Barrier Clamp enforcing exact physical
//             joint position limits [-2.8, +2.8] rad and max inter-step velocity
//             |a[t, j] - a[t-1, j]| <= 0.15 rad/step.

#include "../oracle/oracle_vla.hpp"
#include "v1_avx2_basic.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

namespace northstar::kernels::v30 {

using namespace northstar::oracle::vla;
using northstar::kernels::v1::avx2_exp_ps;
using northstar::kernels::v1::hsum256_ps;

// Reduce 4 __m256 accumulators into 1 __m128: [hsum(a0), hsum(a1), hsum(a2), hsum(a3)]
inline __m128 hsum4x256_ps(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    __m256 s01 = _mm256_hadd_ps(a0, a1);
    __m256 s23 = _mm256_hadd_ps(a2, a3);
    __m256 s   = _mm256_hadd_ps(s01, s23);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

// Precomputed sinusoidal Fourier time embeddings for the 4 fixed Flow-Matching steps
struct TimeEmbTable {
    alignas(32) float emb[VLA_FLOW_STEPS][VLA_TIME_DIM];
    TimeEmbTable() {
        for (int step = 0; step < VLA_FLOW_STEPS; ++step) {
            float t = static_cast<float>(step) * VLA_FLOW_DT;
            compute_time_embedding_fp32(t, emb[step]);
        }
    }
};

inline const TimeEmbTable& get_time_emb_table() {
    static const TimeEmbTable table;
    return table;
}

// 1x4 register-blocked Q8_0 x FP32 dot product using 128-bit paired int8 loads
// Returns [dot(x, w0), dot(x, w1), dot(x, w2), dot(x, w3)]
inline __m128 q8_matvec_1x4_avx2(
    const float* __restrict__ x,
    const Q8Block* __restrict__ w0,
    const Q8Block* __restrict__ w1,
    const Q8Block* __restrict__ w2,
    const Q8Block* __restrict__ w3,
    int nb
) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 2]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 2]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 2]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 2]), _MM_HINT_T0);
        }
        const float* xb = x + b * Q8_BLOCK_SIZE;
        const __m256 x0 = _mm256_load_ps(xb + 0);
        const __m256 x1 = _mm256_load_ps(xb + 8);
        const __m256 x2 = _mm256_load_ps(xb + 16);
        const __m256 x3 = _mm256_load_ps(xb + 24);

        auto acc_row = [&](const Q8Block& wb, __m256& acc) {
            const int8_t* qb = wb.qs;
            __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + 0));
            __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + 16));
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8)));

            __m256 bsum = _mm256_mul_ps(x0, f0);
            bsum = _mm256_fmadd_ps(x1, f1, bsum);
            bsum = _mm256_fmadd_ps(x2, f2, bsum);
            bsum = _mm256_fmadd_ps(x3, f3, bsum);
            acc = _mm256_fmadd_ps(bsum, _mm256_set1_ps(wb.scale), acc);
        };

        acc_row(w0[b], acc0);
        acc_row(w1[b], acc1);
        acc_row(w2[b], acc2);
        acc_row(w3[b], acc3);
    }

    return hsum4x256_ps(acc0, acc1, acc2, acc3);
}

// ============================================================================
// Full Real-Time VLA Control Tick: AVX2 + FMA + OpenMP
// ============================================================================
inline void vla_control_step_avx2_omp(
    const float* __restrict__ vision_tokens,     // [196, 256]
    const float* __restrict__ proprio,           // [14]
    const float* __restrict__ action_chunk_init, // [16, 7]
    const VlaWeights& w,
    float* __restrict__ action_chunk_out         // [16, 7]
) {
    // L1d-resident aligned scratch buffers (total ~5.5 KB, zero heap allocation)
    alignas(32) float q[VLA_D_MODEL];
    alignas(32) float scores[VLA_N_TOKENS + 4];
    alignas(32) float attn_w[VLA_N_TOKENS + 4];
    alignas(32) float inp[VLA_MLP_IN_PAD];    // [action(112) | ctx(256) | proprio(14) | t_emb(18) | pad(16)]
    alignas(32) float hidden[VLA_MLP_HIDDEN]; // [512]

    const float* W_q_ptr  = w.W_q.data();
    const float* b_q_ptr  = w.b_q.data();
    const Q8Block* W1_ptr = w.W1_q8.data();
    const float* b1_ptr   = w.b1.data();
    const Q8Block* W2_ptr = w.W2_q8.data();
    const float* b2_ptr   = w.b2.data();
    const auto& t_table   = get_time_emb_table();

    constexpr float inv_sqrt_d = 0.0625f; // 1.0f / sqrt(256.0f)

    // ------------------------------------------------------------------------
    // Pre-parallel master-thread setup (~0.5 us, eliminates 2 OpenMP barriers):
    //   - Proprio -> Query projection: q[256] = W_q[256, 14] @ proprio + b_q
    //   - Initialize inp[0..111] = action_chunk_init, proprio, step-0 t_emb, zero pad
    // ------------------------------------------------------------------------
    {
        const __m256 p0_7  = _mm256_loadu_ps(proprio + 0);
        const __m128 p8_11 = _mm_loadu_ps(proprio + 8);
        const float p12    = proprio[12];
        const float p13    = proprio[13];

        for (int d = 0; d < VLA_D_MODEL; ++d) {
            const float* wr = W_q_ptr + static_cast<size_t>(d) * VLA_PROPRIO_DIM;
            __m256 v8 = _mm256_mul_ps(_mm256_loadu_ps(wr + 0), p0_7);
            __m128 v4 = _mm_mul_ps(_mm_loadu_ps(wr + 8), p8_11);
            __m128 sum4 = _mm_add_ps(
                _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps(v8, 1)),
                v4
            );
            sum4 = _mm_hadd_ps(sum4, sum4);
            sum4 = _mm_hadd_ps(sum4, sum4);
            q[d] = b_q_ptr[d] + _mm_cvtss_f32(sum4) + wr[12] * p12 + wr[13] * p13;
        }

        std::memcpy(inp, action_chunk_init, VLA_ACTION_DIM * sizeof(float));
        std::memcpy(inp + VLA_ACTION_DIM + VLA_D_MODEL, proprio, VLA_PROPRIO_DIM * sizeof(float));
        std::memcpy(inp + VLA_ACTION_DIM + VLA_D_MODEL + VLA_PROPRIO_DIM, t_table.emb[0], VLA_TIME_DIM * sizeof(float));
        std::memset(inp + VLA_MLP_IN, 0, (VLA_MLP_IN_PAD - VLA_MLP_IN) * sizeof(float));
    }

    #pragma omp parallel
    {
        // --------------------------------------------------------------------
        // Step 1b: Attention scores[196] = (vision_tokens @ q) * inv_sqrt_d
        //          4-row register-blocked AVX2+FMA (196 = 49 * 4 exact)
        // --------------------------------------------------------------------
        const __m128 v_scale = _mm_set1_ps(inv_sqrt_d);
        #pragma omp for schedule(static)
        for (int bi = 0; bi < VLA_N_TOKENS / 4; ++bi) {
            const int i = bi * 4;
            const float* t0 = vision_tokens + static_cast<size_t>(i + 0) * VLA_D_MODEL;
            const float* t1 = vision_tokens + static_cast<size_t>(i + 1) * VLA_D_MODEL;
            const float* t2 = vision_tokens + static_cast<size_t>(i + 2) * VLA_D_MODEL;
            const float* t3 = vision_tokens + static_cast<size_t>(i + 3) * VLA_D_MODEL;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();

            for (int d = 0; d < VLA_D_MODEL; d += 8) {
                __m256 qv = _mm256_load_ps(q + d);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(t0 + d), qv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(t1 + d), qv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(t2 + d), qv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(t3 + d), qv, a3);
            }
            _mm_store_ps(scores + i, _mm_mul_ps(hsum4x256_ps(a0, a1, a2, a3), v_scale));
        }

        // --------------------------------------------------------------------
        // Step 1c: Vectorized softmax over scores[196]
        // --------------------------------------------------------------------
        #pragma omp single
        {
            __m256 vmax = _mm256_set1_ps(-1e30f);
            int i = 0;
            for (; i + 8 <= VLA_N_TOKENS; i += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_load_ps(scores + i));
            }
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float max_s = _mm_cvtss_f32(m4);
            for (; i < VLA_N_TOKENS; ++i) {
                if (scores[i] > max_s) max_s = scores[i];
            }

            const __m256 v_max_s = _mm256_set1_ps(max_s);
            __m256 v_sum = _mm256_setzero_ps();
            i = 0;
            for (; i + 8 <= VLA_N_TOKENS; i += 8) {
                __m256 ev = avx2_exp_ps(_mm256_sub_ps(_mm256_load_ps(scores + i), v_max_s));
                _mm256_store_ps(attn_w + i, ev);
                v_sum = _mm256_add_ps(v_sum, ev);
            }
            float sum_exp = hsum256_ps(v_sum);
            for (; i < VLA_N_TOKENS; ++i) {
                float e = std::exp(scores[i] - max_s);
                attn_w[i] = e;
                sum_exp += e;
            }

            const float inv_sum = 1.0f / sum_exp;
            const __m256 v_inv = _mm256_set1_ps(inv_sum);
            i = 0;
            for (; i + 8 <= VLA_N_TOKENS; i += 8) {
                _mm256_store_ps(attn_w + i, _mm256_mul_ps(_mm256_load_ps(attn_w + i), v_inv));
            }
            for (; i < VLA_N_TOKENS; ++i) {
                attn_w[i] *= inv_sum;
            }
        }

        // --------------------------------------------------------------------
        // Step 1d: Weighted context sum ctx[256] -> inp[112..367]
        //          4 disjoint 64-float blocks (8 YMM accumulators per thread)
        // --------------------------------------------------------------------
        #pragma omp for schedule(static)
        for (int db = 0; db < 4; ++db) {
            const int d0 = db * 64;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            __m256 c4 = _mm256_setzero_ps(), c5 = _mm256_setzero_ps();
            __m256 c6 = _mm256_setzero_ps(), c7 = _mm256_setzero_ps();

            for (int i = 0; i < VLA_N_TOKENS; ++i) {
                const float* tok = vision_tokens + static_cast<size_t>(i) * VLA_D_MODEL + d0;
                const __m256 wv = _mm256_set1_ps(attn_w[i]);
                c0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 0),  c0);
                c1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 8),  c1);
                c2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 16), c2);
                c3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 24), c3);
                c4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 32), c4);
                c5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 40), c5);
                c6 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 48), c6);
                c7 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(tok + 56), c7);
            }

            float* dst = inp + VLA_ACTION_DIM + d0;
            _mm256_storeu_ps(dst + 0,  c0);
            _mm256_storeu_ps(dst + 8,  c1);
            _mm256_storeu_ps(dst + 16, c2);
            _mm256_storeu_ps(dst + 24, c3);
            _mm256_storeu_ps(dst + 32, c4);
            _mm256_storeu_ps(dst + 40, c5);
            _mm256_storeu_ps(dst + 48, c6);
            _mm256_storeu_ps(dst + 56, c7);
        }

        // --------------------------------------------------------------------
        // Step 2: 4-step Flow-Matching Action Denoiser (400 -> 512 SiLU -> 112)
        // --------------------------------------------------------------------
        const __m256 v_one      = _mm256_set1_ps(1.0f);
        const __m256 v_neg_zero = _mm256_set1_ps(-0.0f);
        const __m128 v_dt       = _mm_set1_ps(VLA_FLOW_DT);

        for (int step = 0; step < VLA_FLOW_STEPS; ++step) {
            // Layer 1: [512, 416_q8] @ inp + b1 -> SiLU -> hidden[512]
            #pragma omp for schedule(static)
            for (int bg = 0; bg < VLA_MLP_HIDDEN / 8; ++bg) {
                const int n0 = bg * 8;
                const int n1 = n0 + 4;

                __m128 z_lo = q8_matvec_1x4_avx2(
                    inp,
                    W1_ptr + static_cast<size_t>(n0 + 0) * VLA_MLP_IN_BLOCKS,
                    W1_ptr + static_cast<size_t>(n0 + 1) * VLA_MLP_IN_BLOCKS,
                    W1_ptr + static_cast<size_t>(n0 + 2) * VLA_MLP_IN_BLOCKS,
                    W1_ptr + static_cast<size_t>(n0 + 3) * VLA_MLP_IN_BLOCKS,
                    VLA_MLP_IN_BLOCKS
                );
                __m128 z_hi = q8_matvec_1x4_avx2(
                    inp,
                    W1_ptr + static_cast<size_t>(n1 + 0) * VLA_MLP_IN_BLOCKS,
                    W1_ptr + static_cast<size_t>(n1 + 1) * VLA_MLP_IN_BLOCKS,
                    W1_ptr + static_cast<size_t>(n1 + 2) * VLA_MLP_IN_BLOCKS,
                    W1_ptr + static_cast<size_t>(n1 + 3) * VLA_MLP_IN_BLOCKS,
                    VLA_MLP_IN_BLOCKS
                );

                __m256 z = _mm256_add_ps(_mm256_set_m128(z_hi, z_lo), _mm256_loadu_ps(b1_ptr + n0));
                __m256 neg_z = _mm256_xor_ps(z, v_neg_zero);
                __m256 silu = _mm256_div_ps(z, _mm256_add_ps(v_one, avx2_exp_ps(neg_z)));
                _mm256_store_ps(hidden + n0, silu);
            }

            // Layer 2: [112, 512_q8] @ hidden + b2 -> fused Euler update inp[o] += dt * v_pred
            // Also piggyback next step's time-embedding copy on bi==0 (saves 4 barriers!)
            #pragma omp for schedule(static)
            for (int bi = 0; bi < VLA_MLP_OUT / 4; ++bi) {
                const int o = bi * 4;
                __m128 v_pred = q8_matvec_1x4_avx2(
                    hidden,
                    W2_ptr + static_cast<size_t>(o + 0) * VLA_MLP_HIDDEN_BLOCKS,
                    W2_ptr + static_cast<size_t>(o + 1) * VLA_MLP_HIDDEN_BLOCKS,
                    W2_ptr + static_cast<size_t>(o + 2) * VLA_MLP_HIDDEN_BLOCKS,
                    W2_ptr + static_cast<size_t>(o + 3) * VLA_MLP_HIDDEN_BLOCKS,
                    VLA_MLP_HIDDEN_BLOCKS
                );
                v_pred = _mm_add_ps(v_pred, _mm_loadu_ps(b2_ptr + o));
                __m128 cur = _mm_load_ps(inp + o);
                _mm_store_ps(inp + o, _mm_fmadd_ps(v_dt, v_pred, cur));

                if (bi == 0 && step + 1 < VLA_FLOW_STEPS) {
                    std::memcpy(
                        inp + VLA_ACTION_DIM + VLA_D_MODEL + VLA_PROPRIO_DIM,
                        t_table.emb[step + 1],
                        VLA_TIME_DIM * sizeof(float)
                    );
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 3: Vectorized AVX2 Hard Safety-Barrier Clamp (master thread, ~0.03 us)
    //         Enforces exact [-2.8, +2.8] rad and |a[t] - a[t-1]| <= 0.15 rad/step
    // ------------------------------------------------------------------------
    {
        const __m256 pos_hi = _mm256_set1_ps(VLA_POS_LIMIT);
        const __m256 pos_lo = _mm256_set1_ps(-VLA_POS_LIMIT);
        const __m256 vel_hi = _mm256_set1_ps(VLA_VEL_LIMIT);
        const __m256 vel_lo = _mm256_set1_ps(-VLA_VEL_LIMIT);
        alignas(32) float tmp[8];

        __m256 prev = _mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(inp), pos_hi), pos_lo);
        _mm256_store_ps(tmp, prev);
        std::memcpy(action_chunk_out, tmp, VLA_ACTION_DOF * sizeof(float));

        for (int t = 1; t < VLA_CHUNK_STEPS; ++t) {
            __m256 cur   = _mm256_loadu_ps(inp + t * VLA_ACTION_DOF);
            __m256 delta = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(cur, prev), vel_hi), vel_lo);
            __m256 next  = _mm256_max_ps(_mm256_min_ps(_mm256_add_ps(prev, delta), pos_hi), pos_lo);
            _mm256_store_ps(tmp, next);
            std::memcpy(action_chunk_out + t * VLA_ACTION_DOF, tmp, VLA_ACTION_DOF * sizeof(float));
            prev = next;
        }
    }
}

} // namespace northstar::kernels::v30
