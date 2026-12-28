#pragma once
// v14_deepseek_mla: DeepSeek-V3 Multi-Head Latent Attention (MLA) with Matrix Absorption
//
// Core architectural win (num_heads=16, head_dim=128, d_latent=512):
//   - Standard FP32 MHA KV cache: 2 * 16 * 128 * 4B = 16,384 bytes/token
//   - Compressed FP32 latent c_KV: 512 * 4B         =  2,048 bytes/token (8.00x compression)
//   - Compressed Q8_0 latent c_KV: 16 * 36B         =    576 bytes/token (28.44x compression)
//
// Matrix Absorption identity (mathematically equivalent to unabsorbed K/V reconstruction):
//   Instead of reconstructing K[t, h] = c_KV[t] @ W_UK[h]^T and V[t, h] = c_KV[t] @ W_UV[h]^T
//   for every cached token t in [0..seq_kv-1] (O(seq_kv * H * D * L)):
//     1) Absorb W_UK into Q ONCE per decode step:
//          q_abs[h] = Q[h] @ W_UK[h]                      (dim d_latent = 512)
//     2) Attend directly over the shared compressed latent cache c_KV (seq_kv x 512)
//        using Split-K FlashDecoding + online softmax + 4-head fused K/V reuse:
//          o_lat[h] = softmax((q_abs[h] @ c_KV^T) / sqrt(head_dim)) @ c_KV   (dim 512)
//     3) Project latent output back to head_dim ONCE at the end:
//          Out[h]   = o_lat[h] @ W_UV[h]^T                (dim head_dim = 128)
//
// Two precision modes (both AVX2 + FMA + OpenMP 4T, single parallel region):
//   (a) mla_decode_absorbed_fp32_avx2_omp: FP32 compressed c_KV cache (8.0x RAM compression)
//   (b) mla_decode_absorbed_q8_avx2_omp:   Q8_0 compressed c_KV_q8 cache (28.4x RAM compression)
//       with AVX2 Q8xQ8 integer dot products and in-register int8->FP32 PV dequantization.

#include "v6_flash_attn_rope.hpp"
#include "v7_paged_q8_kv_attn.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v14 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;
using northstar::kernels::v1::load_i8x8_to_f32;
using northstar::kernels::v6::dot_avx2;
using northstar::kernels::v6::dot4_avx2;
using northstar::kernels::v6::accum_pv_avx2;
using northstar::kernels::v6::accum_pv_4q_avx2;
using northstar::kernels::v7::quantize_vec_q8_avx2;
using northstar::kernels::v7::online_softmax_page_avx2;
using northstar::kernels::v7::dot1q_1k_q8_avx2;
using northstar::kernels::v7::accum_pv_1q_q8_avx2;

constexpr int MLA_TILE_BC = 16;

// Quantize contiguous FP32 latent cache c_KV[seq_kv, d_latent] into Q8_0 blocks
// c_KV_q8[seq_kv, d_latent / 32] (16 Q8Blocks = 576 bytes/token for d_latent = 512).
inline void quantize_latent_cache_q8_omp(
    int seq_kv,
    int d_latent,
    const float* __restrict c_KV,
    Q8Block* __restrict c_KV_q8
) {
    const int nb = d_latent / Q8_BLOCK_SIZE;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < seq_kv; ++t) {
        quantize_vec_q8_avx2(
            c_KV + static_cast<size_t>(t) * d_latent,
            c_KV_q8 + static_cast<size_t>(t) * nb,
            d_latent
        );
    }
}

// Compute q_abs[l] = sum_{d=0}^{D-1} q[d] * W_UK[d, l] (vector-matrix product).
// Streams linearly through W_UK[D, L] in 4-row chunks while keeping q_abs[L] hot in L1D.
inline void absorb_query_fp32_avx2(
    const float* __restrict q,
    const float* __restrict W_UK,
    float* __restrict q_abs,
    int head_dim,
    int d_latent
) {
    std::memset(q_abs, 0, static_cast<size_t>(d_latent) * sizeof(float));
    int d = 0;
    for (; d + 4 <= head_dim; d += 4) {
        const __m256 q0 = _mm256_set1_ps(q[d + 0]);
        const __m256 q1 = _mm256_set1_ps(q[d + 1]);
        const __m256 q2 = _mm256_set1_ps(q[d + 2]);
        const __m256 q3 = _mm256_set1_ps(q[d + 3]);
        const float* w0 = W_UK + static_cast<size_t>(d + 0) * d_latent;
        const float* w1 = W_UK + static_cast<size_t>(d + 1) * d_latent;
        const float* w2 = W_UK + static_cast<size_t>(d + 2) * d_latent;
        const float* w3 = W_UK + static_cast<size_t>(d + 3) * d_latent;

        int l = 0;
        for (; l + 16 <= d_latent; l += 16) {
            __m256 a0 = _mm256_loadu_ps(q_abs + l);
            __m256 a1 = _mm256_loadu_ps(q_abs + l + 8);
            a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(w0 + l),     a0);
            a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(w0 + l + 8), a1);
            a0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(w1 + l),     a0);
            a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(w1 + l + 8), a1);
            a0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(w2 + l),     a0);
            a1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(w2 + l + 8), a1);
            a0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(w3 + l),     a0);
            a1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(w3 + l + 8), a1);
            _mm256_storeu_ps(q_abs + l,     a0);
            _mm256_storeu_ps(q_abs + l + 8, a1);
        }
        for (; l + 8 <= d_latent; l += 8) {
            __m256 a0 = _mm256_loadu_ps(q_abs + l);
            a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(w0 + l), a0);
            a0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(w1 + l), a0);
            a0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(w2 + l), a0);
            a0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(w3 + l), a0);
            _mm256_storeu_ps(q_abs + l, a0);
        }
        for (; l < d_latent; ++l) {
            q_abs[l] += q[d + 0] * w0[l] + q[d + 1] * w1[l] + q[d + 2] * w2[l] + q[d + 3] * w3[l];
        }
    }
    for (; d < head_dim; ++d) {
        const float qd = q[d];
        const __m256 vq = _mm256_set1_ps(qd);
        const float* wd = W_UK + static_cast<size_t>(d) * d_latent;
        int l = 0;
        for (; l + 8 <= d_latent; l += 8) {
            __m256 a0 = _mm256_loadu_ps(q_abs + l);
            _mm256_storeu_ps(q_abs + l, _mm256_fmadd_ps(vq, _mm256_loadu_ps(wd + l), a0));
        }
        for (; l < d_latent; ++l) q_abs[l] += qd * wd[l];
    }
}

// Compute Out[d] = sum_{l=0}^{L-1} o_lat[l] * W_UV[d, l] (matrix-vector product).
// Uses 4-row dot product to reuse o_lat[L] in registers across 4 rows of W_UV.
inline void project_latent_out_fp32_avx2(
    const float* __restrict o_lat,
    const float* __restrict W_UV,
    float* __restrict out,
    int head_dim,
    int d_latent
) {
    int d = 0;
    for (; d + 4 <= head_dim; d += 4) {
        dot4_avx2(
            o_lat,
            W_UV + static_cast<size_t>(d + 0) * d_latent,
            W_UV + static_cast<size_t>(d + 1) * d_latent,
            W_UV + static_cast<size_t>(d + 2) * d_latent,
            W_UV + static_cast<size_t>(d + 3) * d_latent,
            d_latent,
            out[d + 0], out[d + 1], out[d + 2], out[d + 3]
        );
    }
    for (; d < head_dim; ++d) {
        out[d] = dot_avx2(o_lat, W_UV + static_cast<size_t>(d) * d_latent, d_latent);
    }
}

// 2x-unrolled 4-query x 1-latent-key FP32 AVX2 dot product (loads c_KV[t] ONCE for 4 heads).
// Uses 8 YMM accumulators + 2 key registers = 10 YMMs to hide FMA latency completely.
inline void dot4q_1k_fp32_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict q2,
    const float* __restrict q3,
    const float* __restrict k,
    int L,
    float& out0, float& out1, float& out2, float& out3
) {
    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    int l = 0;
    for (; l + 16 <= L; l += 16) {
        const __m256 k0 = _mm256_loadu_ps(k + l);
        const __m256 k1 = _mm256_loadu_ps(k + l + 8);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + l),     k0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + l + 8), k1, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + l),     k0, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + l + 8), k1, b1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + l),     k0, a2);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + l + 8), k1, b2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + l),     k0, a3);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + l + 8), k1, b3);
    }
    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    a2 = _mm256_add_ps(a2, b2);
    a3 = _mm256_add_ps(a3, b3);
    for (; l + 8 <= L; l += 8) {
        const __m256 kv = _mm256_loadu_ps(k + l);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + l), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + l), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + l), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + l), kv, a3);
    }
    out0 = hsum256_ps(a0);
    out1 = hsum256_ps(a1);
    out2 = hsum256_ps(a2);
    out3 = hsum256_ps(a3);
    for (; l < L; ++l) {
        const float kl = k[l];
        out0 += q0[l] * kl;
        out1 += q1[l] * kl;
        out2 += q2[l] * kl;
        out3 += q3[l] * kl;
    }
}

// Fused 4-query x 1-latent-key Q8_0 x Q8_0 AVX2 integer dot product.
// Loads each c_KV_q8[b] ONCE and reuses across 4 absorbed query heads.
template <int NB_FIXED = 0>
inline void dot4q_1k_q8_avx2(
    const Q8Block* __restrict q0,
    const Q8Block* __restrict q1,
    const Q8Block* __restrict q2,
    const Q8Block* __restrict q3,
    const uint8_t* __restrict q0_abs,
    const uint8_t* __restrict q1_abs,
    const uint8_t* __restrict q2_abs,
    const uint8_t* __restrict q3_abs,
    const float* __restrict q0_scaled,
    const float* __restrict q1_scaled,
    const float* __restrict q2_scaled,
    const float* __restrict q3_scaled,
    const Q8Block* __restrict k_blk,
    int nb_runtime,
    float& out0, float& out1, float& out2, float& out3
) {
    const int nb = (NB_FIXED > 0) ? NB_FIXED : nb_runtime;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const float ks = k_blk[b].scale;
        const __m256i vk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_blk[b].qs));
        const size_t boff = static_cast<size_t>(b) * 32;

        const __m256i vq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0[b].qs));
        const __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0_abs + boff));
        const __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aq0, _mm256_sign_epi8(vk, vq0)), ones);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(q0_scaled[b] * ks), a0);

        const __m256i vq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1[b].qs));
        const __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1_abs + boff));
        const __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aq1, _mm256_sign_epi8(vk, vq1)), ones);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(q1_scaled[b] * ks), a1);

        const __m256i vq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2[b].qs));
        const __m256i aq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2_abs + boff));
        const __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aq2, _mm256_sign_epi8(vk, vq2)), ones);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(q2_scaled[b] * ks), a2);

        const __m256i vq3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3[b].qs));
        const __m256i aq3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3_abs + boff));
        const __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aq3, _mm256_sign_epi8(vk, vq3)), ones);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(q3_scaled[b] * ks), a3);
    }

    out0 = hsum256_ps(a0);
    out1 = hsum256_ps(a1);
    out2 = hsum256_ps(a2);
    out3 = hsum256_ps(a3);
}

// Fused 4-head PV accumulation over a Q8_0 latent tile (blk_len <= MLA_TILE_BC).
// Processes 16 floats (2 YMMs) per inner pass across 4 heads:
//   8 YMM accumulators + 4 weight broadcasts + 2 V dequant regs = 14 YMMs (zero spills!).
inline void accum_pv_4q_q8_avx2(
    float* __restrict acc0,
    float* __restrict acc1,
    float* __restrict acc2,
    float* __restrict acc3,
    const float* __restrict p0,
    const float* __restrict p1,
    const float* __restrict p2,
    const float* __restrict p3,
    const Q8Block* __restrict V_tile,
    int blk_len,
    int nb
) {
    for (int b = 0; b < nb; ++b) {
        const int d_base = b * Q8_BLOCK_SIZE;

        // First half of Q8Block: elements [0..15]
        {
            __m256 a00 = _mm256_loadu_ps(acc0 + d_base + 0), a01 = _mm256_loadu_ps(acc0 + d_base + 8);
            __m256 a10 = _mm256_loadu_ps(acc1 + d_base + 0), a11 = _mm256_loadu_ps(acc1 + d_base + 8);
            __m256 a20 = _mm256_loadu_ps(acc2 + d_base + 0), a21 = _mm256_loadu_ps(acc2 + d_base + 8);
            __m256 a30 = _mm256_loadu_ps(acc3 + d_base + 0), a31 = _mm256_loadu_ps(acc3 + d_base + 8);

            for (int j = 0; j < blk_len; ++j) {
                const Q8Block& vb = V_tile[static_cast<size_t>(j) * nb + b];
                const float vs = vb.scale;
                const __m256 w0 = _mm256_set1_ps(p0[j] * vs);
                const __m256 w1 = _mm256_set1_ps(p1[j] * vs);
                const __m256 w2 = _mm256_set1_ps(p2[j] * vs);
                const __m256 w3 = _mm256_set1_ps(p3[j] * vs);

                const __m256 v0 = load_i8x8_to_f32(vb.qs + 0);
                const __m256 v1 = load_i8x8_to_f32(vb.qs + 8);

                a00 = _mm256_fmadd_ps(w0, v0, a00); a01 = _mm256_fmadd_ps(w0, v1, a01);
                a10 = _mm256_fmadd_ps(w1, v0, a10); a11 = _mm256_fmadd_ps(w1, v1, a11);
                a20 = _mm256_fmadd_ps(w2, v0, a20); a21 = _mm256_fmadd_ps(w2, v1, a21);
                a30 = _mm256_fmadd_ps(w3, v0, a30); a31 = _mm256_fmadd_ps(w3, v1, a31);
            }

            _mm256_storeu_ps(acc0 + d_base + 0, a00); _mm256_storeu_ps(acc0 + d_base + 8, a01);
            _mm256_storeu_ps(acc1 + d_base + 0, a10); _mm256_storeu_ps(acc1 + d_base + 8, a11);
            _mm256_storeu_ps(acc2 + d_base + 0, a20); _mm256_storeu_ps(acc2 + d_base + 8, a21);
            _mm256_storeu_ps(acc3 + d_base + 0, a30); _mm256_storeu_ps(acc3 + d_base + 8, a31);
        }

        // Second half of Q8Block: elements [16..31]
        {
            __m256 a00 = _mm256_loadu_ps(acc0 + d_base + 16), a01 = _mm256_loadu_ps(acc0 + d_base + 24);
            __m256 a10 = _mm256_loadu_ps(acc1 + d_base + 16), a11 = _mm256_loadu_ps(acc1 + d_base + 24);
            __m256 a20 = _mm256_loadu_ps(acc2 + d_base + 16), a21 = _mm256_loadu_ps(acc2 + d_base + 24);
            __m256 a30 = _mm256_loadu_ps(acc3 + d_base + 16), a31 = _mm256_loadu_ps(acc3 + d_base + 24);

            for (int j = 0; j < blk_len; ++j) {
                const Q8Block& vb = V_tile[static_cast<size_t>(j) * nb + b];
                const float vs = vb.scale;
                const __m256 w0 = _mm256_set1_ps(p0[j] * vs);
                const __m256 w1 = _mm256_set1_ps(p1[j] * vs);
                const __m256 w2 = _mm256_set1_ps(p2[j] * vs);
                const __m256 w3 = _mm256_set1_ps(p3[j] * vs);

                const __m256 v0 = load_i8x8_to_f32(vb.qs + 16);
                const __m256 v1 = load_i8x8_to_f32(vb.qs + 24);

                a00 = _mm256_fmadd_ps(w0, v0, a00); a01 = _mm256_fmadd_ps(w0, v1, a01);
                a10 = _mm256_fmadd_ps(w1, v0, a10); a11 = _mm256_fmadd_ps(w1, v1, a11);
                a20 = _mm256_fmadd_ps(w2, v0, a20); a21 = _mm256_fmadd_ps(w2, v1, a21);
                a30 = _mm256_fmadd_ps(w3, v0, a30); a31 = _mm256_fmadd_ps(w3, v1, a31);
            }

            _mm256_storeu_ps(acc0 + d_base + 16, a00); _mm256_storeu_ps(acc0 + d_base + 24, a01);
            _mm256_storeu_ps(acc1 + d_base + 16, a10); _mm256_storeu_ps(acc1 + d_base + 24, a11);
            _mm256_storeu_ps(acc2 + d_base + 16, a20); _mm256_storeu_ps(acc2 + d_base + 24, a21);
            _mm256_storeu_ps(acc3 + d_base + 16, a30); _mm256_storeu_ps(acc3 + d_base + 24, a31);
        }
    }
}

// =============================================================================
// (a) Matrix-Absorbed MLA Decode over FP32 compressed c_KV cache (AVX2+FMA+OMP)
//     8.0x KV-cache compression vs FP32 MHA (2,048 B/tok vs 16,384 B/tok)
//     Uses Split-K FlashDecoding so c_KV is streamed strictly 1x from DRAM!
// =============================================================================
inline void mla_decode_absorbed_fp32_avx2_omp(
    int seq_kv,
    int num_heads,
    int head_dim,
    int d_latent,
    const float* __restrict Q,
    const float* __restrict c_KV,
    const float* __restrict W_UK,
    const float* __restrict W_UV,
    float* __restrict Out
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t w_head_stride = static_cast<size_t>(head_dim) * static_cast<size_t>(d_latent);
    const int max_threads = omp_get_max_threads();
    const int num_splits = std::min(max_threads, std::max(1, seq_kv / 64));

    // Shared scratch allocated once per call (tiny: ~160 KB total for 4T, 16H, 512L)
    std::vector<float> q_abs_all(static_cast<size_t>(num_heads) * d_latent);
    std::vector<float> o_part(static_cast<size_t>(num_splits) * num_heads * d_latent, 0.0f);
    std::vector<float> m_part(static_cast<size_t>(num_splits) * num_heads, -std::numeric_limits<float>::infinity());
    std::vector<float> l_part(static_cast<size_t>(num_splits) * num_heads, 0.0f);

    #pragma omp parallel num_threads(max_threads)
    {
        const int tid = omp_get_thread_num();

        // Stage 1: Absorb W_UK into Q ONCE per head -> q_abs[h] = Q[h] @ W_UK[h]
        #pragma omp for schedule(static)
        for (int h = 0; h < num_heads; ++h) {
            absorb_query_fp32_avx2(
                Q + static_cast<size_t>(h) * head_dim,
                W_UK + static_cast<size_t>(h) * w_head_stride,
                q_abs_all.data() + static_cast<size_t>(h) * d_latent,
                head_dim, d_latent
            );
        }
        // Implicit barrier at end of omp for ensures q_abs_all is ready for all splits

        // Stage 2: Split-K FlashDecoding over compressed c_KV[seq_kv, d_latent]
        // Each split streams its disjoint c_KV slice ONCE and reuses every tile across all heads!
        if (tid < num_splits) {
            const int chunk = (seq_kv + num_splits - 1) / num_splits;
            const int t_start = tid * chunk;
            const int t_end = std::min(seq_kv, t_start + chunk);

            float* my_o = o_part.data() + static_cast<size_t>(tid) * num_heads * d_latent;
            float* my_m = m_part.data() + static_cast<size_t>(tid) * num_heads;
            float* my_l = l_part.data() + static_cast<size_t>(tid) * num_heads;

            alignas(32) float s0[MLA_TILE_BC], s1[MLA_TILE_BC], s2[MLA_TILE_BC], s3[MLA_TILE_BC];

            for (int k0 = t_start; k0 < t_end; k0 += MLA_TILE_BC) {
                const int blk_len = std::min(MLA_TILE_BC, t_end - k0);
                const float* c_tile = c_KV + static_cast<size_t>(k0) * d_latent;
                const bool has_prev = (k0 > t_start);

                int h = 0;
                for (; h + 4 <= num_heads; h += 4) {
                    const float* q0 = q_abs_all.data() + static_cast<size_t>(h + 0) * d_latent;
                    const float* q1 = q_abs_all.data() + static_cast<size_t>(h + 1) * d_latent;
                    const float* q2 = q_abs_all.data() + static_cast<size_t>(h + 2) * d_latent;
                    const float* q3 = q_abs_all.data() + static_cast<size_t>(h + 3) * d_latent;

                    float bmax0 = -std::numeric_limits<float>::infinity();
                    float bmax1 = -std::numeric_limits<float>::infinity();
                    float bmax2 = -std::numeric_limits<float>::infinity();
                    float bmax3 = -std::numeric_limits<float>::infinity();

                    for (int j = 0; j < blk_len; ++j) {
                        float d0, d1, d2, d3;
                        dot4q_1k_fp32_avx2(q0, q1, q2, q3, c_tile + static_cast<size_t>(j) * d_latent,
                                           d_latent, d0, d1, d2, d3);
                        float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale, v3 = d3 * scale;
                        s0[j] = v0; s1[j] = v1; s2[j] = v2; s3[j] = v3;
                        if (v0 > bmax0) bmax0 = v0;
                        if (v1 > bmax1) bmax1 = v1;
                        if (v2 > bmax2) bmax2 = v2;
                        if (v3 > bmax3) bmax3 = v3;
                    }

                    float* acc0 = my_o + static_cast<size_t>(h + 0) * d_latent;
                    float* acc1 = my_o + static_cast<size_t>(h + 1) * d_latent;
                    float* acc2 = my_o + static_cast<size_t>(h + 2) * d_latent;
                    float* acc3 = my_o + static_cast<size_t>(h + 3) * d_latent;

                    online_softmax_page_avx2(s0, acc0, my_m[h + 0], my_l[h + 0], bmax0, blk_len, d_latent, has_prev);
                    online_softmax_page_avx2(s1, acc1, my_m[h + 1], my_l[h + 1], bmax1, blk_len, d_latent, has_prev);
                    online_softmax_page_avx2(s2, acc2, my_m[h + 2], my_l[h + 2], bmax2, blk_len, d_latent, has_prev);
                    online_softmax_page_avx2(s3, acc3, my_m[h + 3], my_l[h + 3], bmax3, blk_len, d_latent, has_prev);

                    accum_pv_4q_avx2(acc0, acc1, acc2, acc3, s0, s1, s2, s3, c_tile, blk_len, d_latent);
                }
                // Tail heads if num_heads is not a multiple of 4
                for (; h < num_heads; ++h) {
                    const float* qh = q_abs_all.data() + static_cast<size_t>(h) * d_latent;
                    float bmax = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < blk_len; ++j) {
                        float v = dot_avx2(qh, c_tile + static_cast<size_t>(j) * d_latent, d_latent) * scale;
                        s0[j] = v;
                        if (v > bmax) bmax = v;
                    }
                    float* acch = my_o + static_cast<size_t>(h) * d_latent;
                    online_softmax_page_avx2(s0, acch, my_m[h], my_l[h], bmax, blk_len, d_latent, has_prev);
                    accum_pv_avx2(acch, s0, c_tile, blk_len, d_latent);
                }
            }
        }

        #pragma omp barrier

        // Stage 3: Merge Split-K online-softmax states & project Out[h] = o_lat[h] @ W_UV[h]^T ONCE
        alignas(32) float o_lat_stack[1024];
        std::vector<float> o_lat_heap;
        float* o_lat = (d_latent <= 1024)
            ? o_lat_stack
            : (o_lat_heap.resize(static_cast<size_t>(d_latent)), o_lat_heap.data());

        #pragma omp for schedule(static)
        for (int h = 0; h < num_heads; ++h) {
            float m_global = -std::numeric_limits<float>::infinity();
            for (int sp = 0; sp < num_splits; ++sp) {
                float ms = m_part[static_cast<size_t>(sp) * num_heads + h];
                if (ms > m_global) m_global = ms;
            }

            float l_global = 0.0f;
            std::memset(o_lat, 0, static_cast<size_t>(d_latent) * sizeof(float));
            for (int sp = 0; sp < num_splits; ++sp) {
                const float ms = m_part[static_cast<size_t>(sp) * num_heads + h];
                const float ls = l_part[static_cast<size_t>(sp) * num_heads + h];
                if (ls <= 0.0f) continue;
                const float w = std::exp(ms - m_global);
                l_global += ls * w;
                const float* os = o_part.data() + (static_cast<size_t>(sp) * num_heads + h) * d_latent;
                const __m256 vw = _mm256_set1_ps(w);
                int l = 0;
                for (; l + 8 <= d_latent; l += 8) {
                    _mm256_storeu_ps(o_lat + l, _mm256_fmadd_ps(vw, _mm256_loadu_ps(os + l), _mm256_loadu_ps(o_lat + l)));
                }
                for (; l < d_latent; ++l) o_lat[l] += w * os[l];
            }

            const float inv_l = 1.0f / l_global;
            const __m256 vinv = _mm256_set1_ps(inv_l);
            int l = 0;
            for (; l + 8 <= d_latent; l += 8) {
                _mm256_storeu_ps(o_lat + l, _mm256_mul_ps(_mm256_loadu_ps(o_lat + l), vinv));
            }
            for (; l < d_latent; ++l) o_lat[l] *= inv_l;

            project_latent_out_fp32_avx2(
                o_lat,
                W_UV + static_cast<size_t>(h) * w_head_stride,
                Out + static_cast<size_t>(h) * head_dim,
                head_dim, d_latent
            );
        }
    }
}

// =============================================================================
// (b) Matrix-Absorbed MLA Decode over Q8_0 compressed c_KV_q8 cache (AVX2+FMA+OMP)
//     28.44x KV-cache compression vs FP32 MHA (576 B/tok vs 16,384 B/tok)!
//     Uses AVX2 Q8xQ8 integer dot products + Split-K FlashDecoding + 4-head reuse.
// =============================================================================
inline void mla_decode_absorbed_q8_avx2_omp(
    int seq_kv,
    int num_heads,
    int head_dim,
    int d_latent,
    const float* __restrict Q,
    const Q8Block* __restrict c_KV_q8,
    const float* __restrict W_UK,
    const float* __restrict W_UV,
    float* __restrict Out
) {
    const int nb = d_latent / Q8_BLOCK_SIZE;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t w_head_stride = static_cast<size_t>(head_dim) * static_cast<size_t>(d_latent);
    const int max_threads = omp_get_max_threads();
    const int num_splits = std::min(max_threads, std::max(1, seq_kv / 64));

    std::vector<Q8Block> q_q8_all(static_cast<size_t>(num_heads) * nb);
    std::vector<uint8_t> q_abs_i8_all(static_cast<size_t>(num_heads) * nb * 32);
    std::vector<float> q_scaled_all(static_cast<size_t>(num_heads) * nb);

    std::vector<float> o_part(static_cast<size_t>(num_splits) * num_heads * d_latent, 0.0f);
    std::vector<float> m_part(static_cast<size_t>(num_splits) * num_heads, -std::numeric_limits<float>::infinity());
    std::vector<float> l_part(static_cast<size_t>(num_splits) * num_heads, 0.0f);

    #pragma omp parallel num_threads(max_threads)
    {
        const int tid = omp_get_thread_num();

        // Stage 1: Absorb W_UK into Q ONCE per head and quantize q_abs[h] to Q8_0
        alignas(32) float q_abs_stack[1024];
        std::vector<float> q_abs_heap;
        float* q_abs_tmp = (d_latent <= 1024)
            ? q_abs_stack
            : (q_abs_heap.resize(static_cast<size_t>(d_latent)), q_abs_heap.data());

        #pragma omp for schedule(static)
        for (int h = 0; h < num_heads; ++h) {
            absorb_query_fp32_avx2(
                Q + static_cast<size_t>(h) * head_dim,
                W_UK + static_cast<size_t>(h) * w_head_stride,
                q_abs_tmp,
                head_dim, d_latent
            );
            Q8Block* qh_blk = q_q8_all.data() + static_cast<size_t>(h) * nb;
            uint8_t* qh_abs = q_abs_i8_all.data() + static_cast<size_t>(h) * nb * 32;
            float* qh_s = q_scaled_all.data() + static_cast<size_t>(h) * nb;

            quantize_vec_q8_avx2(q_abs_tmp, qh_blk, d_latent);
            for (int b = 0; b < nb; ++b) {
                __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_blk[b].qs));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qh_abs + static_cast<size_t>(b) * 32),
                                    _mm256_sign_epi8(vq, vq));
                qh_s[b] = qh_blk[b].scale * attn_scale;
            }
        }
        // Implicit barrier ensures q_q8_all, q_abs_i8_all, q_scaled_all are ready

        // Stage 2: Split-K FlashDecoding over Q8_0 latent cache c_KV_q8[seq_kv, nb]
        if (tid < num_splits) {
            const int chunk = (seq_kv + num_splits - 1) / num_splits;
            const int t_start = tid * chunk;
            const int t_end = std::min(seq_kv, t_start + chunk);

            float* my_o = o_part.data() + static_cast<size_t>(tid) * num_heads * d_latent;
            float* my_m = m_part.data() + static_cast<size_t>(tid) * num_heads;
            float* my_l = l_part.data() + static_cast<size_t>(tid) * num_heads;

            alignas(32) float s0[MLA_TILE_BC], s1[MLA_TILE_BC], s2[MLA_TILE_BC], s3[MLA_TILE_BC];

            for (int k0 = t_start; k0 < t_end; k0 += MLA_TILE_BC) {
                const int blk_len = std::min(MLA_TILE_BC, t_end - k0);
                const Q8Block* c_tile = c_KV_q8 + static_cast<size_t>(k0) * nb;
                const Q8Block* c_next = (k0 + MLA_TILE_BC < t_end)
                    ? (c_KV_q8 + static_cast<size_t>(k0 + MLA_TILE_BC) * nb)
                    : nullptr;
                const bool has_prev = (k0 > t_start);

                int h = 0;
                for (; h + 4 <= num_heads; h += 4) {
                    const Q8Block* q0 = q_q8_all.data() + static_cast<size_t>(h + 0) * nb;
                    const Q8Block* q1 = q_q8_all.data() + static_cast<size_t>(h + 1) * nb;
                    const Q8Block* q2 = q_q8_all.data() + static_cast<size_t>(h + 2) * nb;
                    const Q8Block* q3 = q_q8_all.data() + static_cast<size_t>(h + 3) * nb;

                    const uint8_t* q0a = q_abs_i8_all.data() + static_cast<size_t>(h + 0) * nb * 32;
                    const uint8_t* q1a = q_abs_i8_all.data() + static_cast<size_t>(h + 1) * nb * 32;
                    const uint8_t* q2a = q_abs_i8_all.data() + static_cast<size_t>(h + 2) * nb * 32;
                    const uint8_t* q3a = q_abs_i8_all.data() + static_cast<size_t>(h + 3) * nb * 32;

                    const float* q0s = q_scaled_all.data() + static_cast<size_t>(h + 0) * nb;
                    const float* q1s = q_scaled_all.data() + static_cast<size_t>(h + 1) * nb;
                    const float* q2s = q_scaled_all.data() + static_cast<size_t>(h + 2) * nb;
                    const float* q3s = q_scaled_all.data() + static_cast<size_t>(h + 3) * nb;

                    float bmax0 = -std::numeric_limits<float>::infinity();
                    float bmax1 = -std::numeric_limits<float>::infinity();
                    float bmax2 = -std::numeric_limits<float>::infinity();
                    float bmax3 = -std::numeric_limits<float>::infinity();

                    if (nb == 16) {
                        for (int j = 0; j < blk_len; ++j) {
                            if (c_next != nullptr && h == 0) {
                                const char* cn = reinterpret_cast<const char*>(c_next + static_cast<size_t>(j) * 16);
                                _mm_prefetch(cn + 0,   _MM_HINT_T0);
                                _mm_prefetch(cn + 128, _MM_HINT_T0);
                                _mm_prefetch(cn + 256, _MM_HINT_T0);
                                _mm_prefetch(cn + 384, _MM_HINT_T0);
                                _mm_prefetch(cn + 512, _MM_HINT_T0);
                            }
                            float v0, v1, v2, v3;
                            dot4q_1k_q8_avx2<16>(q0, q1, q2, q3, q0a, q1a, q2a, q3a, q0s, q1s, q2s, q3s,
                                                 c_tile + static_cast<size_t>(j) * 16, 16, v0, v1, v2, v3);
                            s0[j] = v0; s1[j] = v1; s2[j] = v2; s3[j] = v3;
                            if (v0 > bmax0) bmax0 = v0;
                            if (v1 > bmax1) bmax1 = v1;
                            if (v2 > bmax2) bmax2 = v2;
                            if (v3 > bmax3) bmax3 = v3;
                        }
                    } else {
                        for (int j = 0; j < blk_len; ++j) {
                            float v0, v1, v2, v3;
                            dot4q_1k_q8_avx2<0>(q0, q1, q2, q3, q0a, q1a, q2a, q3a, q0s, q1s, q2s, q3s,
                                                c_tile + static_cast<size_t>(j) * nb, nb, v0, v1, v2, v3);
                            s0[j] = v0; s1[j] = v1; s2[j] = v2; s3[j] = v3;
                            if (v0 > bmax0) bmax0 = v0;
                            if (v1 > bmax1) bmax1 = v1;
                            if (v2 > bmax2) bmax2 = v2;
                            if (v3 > bmax3) bmax3 = v3;
                        }
                    }

                    float* acc0 = my_o + static_cast<size_t>(h + 0) * d_latent;
                    float* acc1 = my_o + static_cast<size_t>(h + 1) * d_latent;
                    float* acc2 = my_o + static_cast<size_t>(h + 2) * d_latent;
                    float* acc3 = my_o + static_cast<size_t>(h + 3) * d_latent;

                    online_softmax_page_avx2(s0, acc0, my_m[h + 0], my_l[h + 0], bmax0, blk_len, d_latent, has_prev);
                    online_softmax_page_avx2(s1, acc1, my_m[h + 1], my_l[h + 1], bmax1, blk_len, d_latent, has_prev);
                    online_softmax_page_avx2(s2, acc2, my_m[h + 2], my_l[h + 2], bmax2, blk_len, d_latent, has_prev);
                    online_softmax_page_avx2(s3, acc3, my_m[h + 3], my_l[h + 3], bmax3, blk_len, d_latent, has_prev);

                    accum_pv_4q_q8_avx2(acc0, acc1, acc2, acc3, s0, s1, s2, s3, c_tile, blk_len, nb);
                }
                // Tail heads if num_heads is not a multiple of 4
                for (; h < num_heads; ++h) {
                    const Q8Block* qh = q_q8_all.data() + static_cast<size_t>(h) * nb;
                    const float* qhs = q_scaled_all.data() + static_cast<size_t>(h) * nb;
                    float bmax = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < blk_len; ++j) {
                        float v = dot1q_1k_q8_avx2(qh, qhs, c_tile + static_cast<size_t>(j) * nb, nb);
                        s0[j] = v;
                        if (v > bmax) bmax = v;
                    }
                    float* acch = my_o + static_cast<size_t>(h) * d_latent;
                    online_softmax_page_avx2(s0, acch, my_m[h], my_l[h], bmax, blk_len, d_latent, has_prev);
                    accum_pv_1q_q8_avx2(acch, s0, c_tile, blk_len, nb);
                }
            }
        }

        #pragma omp barrier

        // Stage 3: Merge Split-K states & project Out[h] = o_lat[h] @ W_UV[h]^T ONCE
        alignas(32) float o_lat_stack[1024];
        std::vector<float> o_lat_heap;
        float* o_lat = (d_latent <= 1024)
            ? o_lat_stack
            : (o_lat_heap.resize(static_cast<size_t>(d_latent)), o_lat_heap.data());

        #pragma omp for schedule(static)
        for (int h = 0; h < num_heads; ++h) {
            float m_global = -std::numeric_limits<float>::infinity();
            for (int sp = 0; sp < num_splits; ++sp) {
                float ms = m_part[static_cast<size_t>(sp) * num_heads + h];
                if (ms > m_global) m_global = ms;
            }

            float l_global = 0.0f;
            std::memset(o_lat, 0, static_cast<size_t>(d_latent) * sizeof(float));
            for (int sp = 0; sp < num_splits; ++sp) {
                const float ms = m_part[static_cast<size_t>(sp) * num_heads + h];
                const float ls = l_part[static_cast<size_t>(sp) * num_heads + h];
                if (ls <= 0.0f) continue;
                const float w = std::exp(ms - m_global);
                l_global += ls * w;
                const float* os = o_part.data() + (static_cast<size_t>(sp) * num_heads + h) * d_latent;
                const __m256 vw = _mm256_set1_ps(w);
                int l = 0;
                for (; l + 8 <= d_latent; l += 8) {
                    _mm256_storeu_ps(o_lat + l, _mm256_fmadd_ps(vw, _mm256_loadu_ps(os + l), _mm256_loadu_ps(o_lat + l)));
                }
                for (; l < d_latent; ++l) o_lat[l] += w * os[l];
            }

            const float inv_l = 1.0f / l_global;
            const __m256 vinv = _mm256_set1_ps(inv_l);
            int l = 0;
            for (; l + 8 <= d_latent; l += 8) {
                _mm256_storeu_ps(o_lat + l, _mm256_mul_ps(_mm256_loadu_ps(o_lat + l), vinv));
            }
            for (; l < d_latent; ++l) o_lat[l] *= inv_l;

            project_latent_out_fp32_avx2(
                o_lat,
                W_UV + static_cast<size_t>(h) * w_head_stride,
                Out + static_cast<size_t>(h) * head_dim,
                head_dim, d_latent
            );
        }
    }
}

} // namespace northstar::kernels::v14
