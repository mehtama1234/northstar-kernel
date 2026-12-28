#pragma once
// v7_paged_q8_kv_attn: Paged Q8_0 KV-Cache FlashAttention for Long-Context GQA Decode
//
// Key design features:
//   1) Fixed-page-size (PAGE_SIZE = 16 tokens) block-table Paged KV-Cache.
//      Each KV head vector of head_dim=128 is stored as 4 Q8Blocks (4 * 36 = 144 bytes)
//      vs 512 bytes in FP32 -> 3.56x reduction in KV-cache RAM and memory bandwidth!
//   2) Page layout: [physical_block, kv_head, slot (0..PAGE_SIZE-1), d_block (0..head_dim/32-1)]
//      so all 16 tokens of a KV head in a page are contiguous (2304 bytes -> fits in L1D).
//   3) Q*K^T uses symmetric Q8_0 x Q8_0 AVX2 integer dot products (_mm256_sign_epi8 +
//      _mm256_maddubs_epi16 + _mm256_madd_epi16), fusing 3 Q-heads per KV-head group.
//   4) Online softmax in L1 stack scratch with fast-skip rescaling when block_max <= m_old.
//   5) P*V fuses V_scale into attention weights and dequantizes int8->FP32 directly inside
//      AVX2 ymm registers while reusing each V vector across all 3 Q-heads.
//   6) Software prefetching of the next physical page via page_table[p + 1] hides random
//      page-table indirection latency in DRAM-bound long-context decode.

#include "v6_flash_attn_rope.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v7 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;
using northstar::kernels::v1::load_i8x8_to_f32;
using northstar::kernels::v6::avx2_exp_softmax_ps;

constexpr int PAGE_SIZE = 16;

struct PagedQ8KVCache {
    int num_physical_blocks = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int blocks_per_head = 0; // head_dim / Q8_BLOCK_SIZE

    // Layout: [physical_block][kv_head][slot (0..PAGE_SIZE-1)][d_block (0..blocks_per_head-1)]
    std::vector<Q8Block> K_pages;
    std::vector<Q8Block> V_pages;

    // Logical page index -> physical block index
    std::vector<int32_t> page_table;

    size_t head_page_stride() const {
        return static_cast<size_t>(PAGE_SIZE) * static_cast<size_t>(blocks_per_head);
    }

    size_t block_stride() const {
        return static_cast<size_t>(num_kv_heads) * head_page_stride();
    }

    size_t kv_bytes() const {
        return (K_pages.size() + V_pages.size()) * sizeof(Q8Block);
    }

    size_t page_table_bytes() const {
        return page_table.size() * sizeof(int32_t);
    }
};

// Quantize a single FP32 vector of length D (multiple of 32) into D/32 Q8Blocks.
// Clamps quantized int8 values strictly to [-127, 127] so _mm256_sign_epi8(x, x) never overflows.
inline void quantize_vec_q8_avx2(const float* __restrict src, Q8Block* __restrict dst, int D) {
    const int nb = D / Q8_BLOCK_SIZE;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);

    for (int b = 0; b < nb; ++b) {
        const float* xb = src + b * Q8_BLOCK_SIZE;
        __m256 m0 = _mm256_and_ps(_mm256_loadu_ps(xb + 0),  abs_mask);
        __m256 m1 = _mm256_and_ps(_mm256_loadu_ps(xb + 8),  abs_mask);
        __m256 m2 = _mm256_and_ps(_mm256_loadu_ps(xb + 16), abs_mask);
        __m256 m3 = _mm256_and_ps(_mm256_loadu_ps(xb + 24), abs_mask);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 hi = _mm256_extractf128_ps(mx, 1);
        __m128 lo = _mm256_castps256_ps128(mx);
        __m128 m4 = _mm_max_ps(lo, hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);

        const float scale = amax / 127.0f;
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst[b].scale = scale;

        const __m256 v_inv = _mm256_set1_ps(inv_scale);
        int8_t* qs = dst[b].qs;
        for (int sub = 0; sub < Q8_BLOCK_SIZE; sub += 8) {
            __m256 fv = _mm256_mul_ps(_mm256_loadu_ps(xb + sub), v_inv);
            __m256i iv = _mm256_cvtps_epi32(fv);
            iv = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, iv));
            __m128i lo128 = _mm256_castsi256_si128(iv);
            __m128i hi128 = _mm256_extracti128_si256(iv, 1);
            __m128i p16 = _mm_packs_epi32(lo128, hi128);
            __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(qs + sub), p8);
        }
    }
}

// Quantize contiguous HND FP32 K and V tensors ([num_kv_heads, seq_kv, head_dim])
// into a PagedQ8KVCache with PAGE_SIZE = 16 tokens per physical block.
// If custom_page_table is provided, it must have at least ceil(seq_kv / PAGE_SIZE) entries.
inline void quantize_kv_to_paged_q8(
    int seq_kv,
    int num_kv_heads,
    int head_dim,
    const float* __restrict K_fp32,
    const float* __restrict V_fp32,
    PagedQ8KVCache& cache,
    const std::vector<int32_t>* custom_page_table = nullptr
) {
    const int nb = head_dim / Q8_BLOCK_SIZE;
    const int num_logical_pages = (seq_kv + PAGE_SIZE - 1) / PAGE_SIZE;

    cache.num_kv_heads = num_kv_heads;
    cache.head_dim = head_dim;
    cache.blocks_per_head = nb;

    if (custom_page_table != nullptr) {
        cache.page_table = *custom_page_table;
        int max_pb = 0;
        for (int32_t pb : cache.page_table) {
            if (pb > max_pb) max_pb = pb;
        }
        cache.num_physical_blocks = std::max(num_logical_pages, max_pb + 1);
    } else {
        cache.num_physical_blocks = num_logical_pages;
        cache.page_table.resize(static_cast<size_t>(num_logical_pages));
        for (int p = 0; p < num_logical_pages; ++p) {
            cache.page_table[static_cast<size_t>(p)] = p;
        }
    }

    const size_t total_blocks = static_cast<size_t>(cache.num_physical_blocks) * cache.block_stride();
    cache.K_pages.resize(total_blocks);
    cache.V_pages.resize(total_blocks);

    const size_t blk_stride = cache.block_stride();
    const size_t hp_stride = cache.head_page_stride();

    #pragma omp parallel for collapse(2) schedule(static)
    for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
        for (int lp = 0; lp < num_logical_pages; ++lp) {
            const int32_t pb = cache.page_table[static_cast<size_t>(lp)];
            const size_t page_base = static_cast<size_t>(pb) * blk_stride + static_cast<size_t>(kv_h) * hp_stride;
            Q8Block* K_dst_page = cache.K_pages.data() + page_base;
            Q8Block* V_dst_page = cache.V_pages.data() + page_base;

            const float* K_h = K_fp32 + static_cast<size_t>(kv_h) * seq_kv * head_dim;
            const float* V_h = V_fp32 + static_cast<size_t>(kv_h) * seq_kv * head_dim;

            const int t_start = lp * PAGE_SIZE;
            const int valid = std::min(PAGE_SIZE, seq_kv - t_start);

            for (int slot = 0; slot < valid; ++slot) {
                const int t = t_start + slot;
                quantize_vec_q8_avx2(K_h + static_cast<size_t>(t) * head_dim,
                                     K_dst_page + static_cast<size_t>(slot) * nb, head_dim);
                quantize_vec_q8_avx2(V_h + static_cast<size_t>(t) * head_dim,
                                     V_dst_page + static_cast<size_t>(slot) * nb, head_dim);
            }
            if (valid < PAGE_SIZE) {
                std::memset(K_dst_page + static_cast<size_t>(valid) * nb, 0,
                            static_cast<size_t>(PAGE_SIZE - valid) * nb * sizeof(Q8Block));
                std::memset(V_dst_page + static_cast<size_t>(valid) * nb, 0,
                            static_cast<size_t>(PAGE_SIZE - valid) * nb * sizeof(Q8Block));
            }
        }
    }
}

// Fused 3-query x 1-key Q8_0 x Q8_0 AVX2 integer dot product (loads K once, reuses across 3 Q-heads).
// q*_abs[b] = |q*[b].qs| is precomputed once before the page loop; q*_scaled[b] = q*[b].scale * (1/sqrt(D)).
template <int NB_FIXED = 0>
inline void dot3q_1k_q8_avx2(
    const Q8Block* __restrict q0,
    const Q8Block* __restrict q1,
    const Q8Block* __restrict q2,
    const __m256i* __restrict q0_abs,
    const __m256i* __restrict q1_abs,
    const __m256i* __restrict q2_abs,
    const float* __restrict q0_scaled,
    const float* __restrict q1_scaled,
    const float* __restrict q2_scaled,
    const Q8Block* __restrict k_blk,
    int nb_runtime,
    float& out0, float& out1, float& out2
) {
    const int nb = (NB_FIXED > 0) ? NB_FIXED : nb_runtime;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const float ks = k_blk[b].scale;
        const __m256i vk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_blk[b].qs));

        const __m256i vq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0[b].qs));
        const __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0_abs[b], _mm256_sign_epi8(vk, vq0)), ones);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(q0_scaled[b] * ks), a0);

        const __m256i vq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1[b].qs));
        const __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1_abs[b], _mm256_sign_epi8(vk, vq1)), ones);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(q1_scaled[b] * ks), a1);

        const __m256i vq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2[b].qs));
        const __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_abs[b], _mm256_sign_epi8(vk, vq2)), ones);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(q2_scaled[b] * ks), a2);
    }

    out0 = hsum256_ps(a0);
    out1 = hsum256_ps(a1);
    out2 = hsum256_ps(a2);
}

// Single-query x 1-key Q8_0 x Q8_0 AVX2 integer dot product (for generic fallback).
inline float dot1q_1k_q8_avx2(
    const Q8Block* __restrict q,
    const float* __restrict q_scaled,
    const Q8Block* __restrict k_blk,
    int nb
) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i vk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_blk[b].qs));
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q[b].qs));
        const __m256i abs_k = _mm256_sign_epi8(vk, vk);
        const __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_k, _mm256_sign_epi8(vq, vk)), ones);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(q_scaled[b] * k_blk[b].scale), a0);
    }
    return hsum256_ps(a0);
}

// Online softmax update for one query head over a page of valid_len (<= PAGE_SIZE) scores.
// Skips acc rescaling completely whenever block_max <= m_old (alpha == 1.0).
inline void online_softmax_page_avx2(
    float* __restrict scores,
    float* __restrict acc,
    float& m_old,
    float& l_old,
    float block_max,
    int valid_len,
    int head_dim,
    bool has_prev
) {
    const float m_new = std::max(m_old, block_max);
    if (has_prev && m_new > m_old) {
        const float alpha = std::exp(m_old - m_new);
        l_old *= alpha;
        const __m256 valpha = _mm256_set1_ps(alpha);
        int d = 0;
        for (; d + 16 <= head_dim; d += 16) {
            _mm256_storeu_ps(acc + d,     _mm256_mul_ps(_mm256_loadu_ps(acc + d),     valpha));
            _mm256_storeu_ps(acc + d + 8, _mm256_mul_ps(_mm256_loadu_ps(acc + d + 8), valpha));
        }
        for (; d < head_dim; ++d) acc[d] *= alpha;
    }

    const __m256 vm = _mm256_set1_ps(m_new);
    __m256 vsum = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= valid_len; j += 8) {
        __m256 sv = _mm256_loadu_ps(scores + j);
        __m256 ev = avx2_exp_softmax_ps(_mm256_sub_ps(sv, vm));
        _mm256_storeu_ps(scores + j, ev);
        vsum = _mm256_add_ps(vsum, ev);
    }
    float block_sum = hsum256_ps(vsum);
    for (; j < valid_len; ++j) {
        float e = std::exp(scores[j] - m_new);
        scores[j] = e;
        block_sum += e;
    }
    m_old = m_new;
    l_old += block_sum;
}

// Fused 3-head PV accumulation over a Q8_0 page (blk_len <= PAGE_SIZE).
// Single pass over j per Q8Block b (12 YMM accumulators + 3 weight broadcasts + 1 V register = 16 YMMs),
// interleaving software prefetch of the next physical V page without overflowing the LFB.
inline void accum_pv_3q_q8_avx2(
    float* __restrict acc0,
    float* __restrict acc1,
    float* __restrict acc2,
    const float* __restrict p0,
    const float* __restrict p1,
    const float* __restrict p2,
    const Q8Block* __restrict V_page,
    const Q8Block* __restrict V_next_page,
    int blk_len,
    int nb
) {
    for (int b = 0; b < nb; ++b) {
        const int d_base = b * Q8_BLOCK_SIZE;

        __m256 a00 = _mm256_loadu_ps(acc0 + d_base + 0);
        __m256 a01 = _mm256_loadu_ps(acc0 + d_base + 8);
        __m256 a02 = _mm256_loadu_ps(acc0 + d_base + 16);
        __m256 a03 = _mm256_loadu_ps(acc0 + d_base + 24);

        __m256 a10 = _mm256_loadu_ps(acc1 + d_base + 0);
        __m256 a11 = _mm256_loadu_ps(acc1 + d_base + 8);
        __m256 a12 = _mm256_loadu_ps(acc1 + d_base + 16);
        __m256 a13 = _mm256_loadu_ps(acc1 + d_base + 24);

        __m256 a20 = _mm256_loadu_ps(acc2 + d_base + 0);
        __m256 a21 = _mm256_loadu_ps(acc2 + d_base + 8);
        __m256 a22 = _mm256_loadu_ps(acc2 + d_base + 16);
        __m256 a23 = _mm256_loadu_ps(acc2 + d_base + 24);

        for (int j = 0; j < blk_len; ++j) {
            if (V_next_page != nullptr && b == 0) {
                const char* vn = reinterpret_cast<const char*>(V_next_page + static_cast<size_t>(j) * nb);
                _mm_prefetch(vn,       _MM_HINT_T0);
                _mm_prefetch(vn + 64,  _MM_HINT_T0);
                _mm_prefetch(vn + 128, _MM_HINT_T0);
            }
            const Q8Block& vb = V_page[static_cast<size_t>(j) * nb + b];
            const float vs = vb.scale;
            const __m256 w0 = _mm256_set1_ps(p0[j] * vs);
            const __m256 w1 = _mm256_set1_ps(p1[j] * vs);
            const __m256 w2 = _mm256_set1_ps(p2[j] * vs);

            __m256 v = load_i8x8_to_f32(vb.qs + 0);
            a00 = _mm256_fmadd_ps(w0, v, a00);
            a10 = _mm256_fmadd_ps(w1, v, a10);
            a20 = _mm256_fmadd_ps(w2, v, a20);

            v = load_i8x8_to_f32(vb.qs + 8);
            a01 = _mm256_fmadd_ps(w0, v, a01);
            a11 = _mm256_fmadd_ps(w1, v, a11);
            a21 = _mm256_fmadd_ps(w2, v, a21);

            v = load_i8x8_to_f32(vb.qs + 16);
            a02 = _mm256_fmadd_ps(w0, v, a02);
            a12 = _mm256_fmadd_ps(w1, v, a12);
            a22 = _mm256_fmadd_ps(w2, v, a22);

            v = load_i8x8_to_f32(vb.qs + 24);
            a03 = _mm256_fmadd_ps(w0, v, a03);
            a13 = _mm256_fmadd_ps(w1, v, a13);
            a23 = _mm256_fmadd_ps(w2, v, a23);
        }

        _mm256_storeu_ps(acc0 + d_base + 0,  a00);
        _mm256_storeu_ps(acc0 + d_base + 8,  a01);
        _mm256_storeu_ps(acc0 + d_base + 16, a02);
        _mm256_storeu_ps(acc0 + d_base + 24, a03);

        _mm256_storeu_ps(acc1 + d_base + 0,  a10);
        _mm256_storeu_ps(acc1 + d_base + 8,  a11);
        _mm256_storeu_ps(acc1 + d_base + 16, a12);
        _mm256_storeu_ps(acc1 + d_base + 24, a13);

        _mm256_storeu_ps(acc2 + d_base + 0,  a20);
        _mm256_storeu_ps(acc2 + d_base + 8,  a21);
        _mm256_storeu_ps(acc2 + d_base + 16, a22);
        _mm256_storeu_ps(acc2 + d_base + 24, a23);
    }
}

// Single-head PV accumulation over a Q8_0 page (for generic fallback).
inline void accum_pv_1q_q8_avx2(
    float* __restrict acc,
    const float* __restrict p,
    const Q8Block* __restrict V_page,
    int blk_len,
    int nb
) {
    for (int b = 0; b < nb; ++b) {
        const int d_base = b * Q8_BLOCK_SIZE;
        __m256 o0 = _mm256_loadu_ps(acc + d_base + 0);
        __m256 o1 = _mm256_loadu_ps(acc + d_base + 8);
        __m256 o2 = _mm256_loadu_ps(acc + d_base + 16);
        __m256 o3 = _mm256_loadu_ps(acc + d_base + 24);

        for (int j = 0; j < blk_len; ++j) {
            const Q8Block& vb = V_page[static_cast<size_t>(j) * nb + b];
            const __m256 w = _mm256_set1_ps(p[j] * vb.scale);
            o0 = _mm256_fmadd_ps(w, load_i8x8_to_f32(vb.qs + 0),  o0);
            o1 = _mm256_fmadd_ps(w, load_i8x8_to_f32(vb.qs + 8),  o1);
            o2 = _mm256_fmadd_ps(w, load_i8x8_to_f32(vb.qs + 16), o2);
            o3 = _mm256_fmadd_ps(w, load_i8x8_to_f32(vb.qs + 24), o3);
        }

        _mm256_storeu_ps(acc + d_base + 0,  o0);
        _mm256_storeu_ps(acc + d_base + 8,  o1);
        _mm256_storeu_ps(acc + d_base + 16, o2);
        _mm256_storeu_ps(acc + d_base + 24, o3);
    }
}

// Paged Q8_0 GQA Decode FlashAttention (AVX2 + FMA + OpenMP).
// Walks page_table[logical_block] -> physical_block, fuses 3 Q-heads per KV-head group,
// computes Q*K^T via Q8xQ8 AVX2 integer dot products, runs online softmax in L1 stack
// scratch, and dequantizes V directly inside AVX2 ymm registers.
inline void paged_q8_gqa_decode_avx2_omp(
    int seq_kv,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const float* __restrict Q,
    const Q8Block* __restrict K_pages,
    const Q8Block* __restrict V_pages,
    const int32_t* __restrict page_table,
    float* __restrict Out
) {
    const int group_size = num_heads / num_kv_heads;
    const int nb = head_dim / Q8_BLOCK_SIZE;
    const int num_pages = (seq_kv + PAGE_SIZE - 1) / PAGE_SIZE;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t hp_stride = static_cast<size_t>(PAGE_SIZE) * static_cast<size_t>(nb);
    const size_t blk_stride = static_cast<size_t>(num_kv_heads) * hp_stride;

    // -------------------------------------------------------------------------
    // Fast Path: Llama-3-3B GQA Decode (group_size == 3, head_dim <= 256)
    // Zero heap allocations on hot path; fuses 3 Q-heads per KV-head group!
    // -------------------------------------------------------------------------
    if (group_size == 3 && head_dim <= 256) {
        #pragma omp parallel for schedule(static)
        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            const int h0 = kv_h * 3;
            const float* q0_fp32 = Q + static_cast<size_t>(h0 + 0) * head_dim;
            const float* q1_fp32 = Q + static_cast<size_t>(h0 + 1) * head_dim;
            const float* q2_fp32 = Q + static_cast<size_t>(h0 + 2) * head_dim;

            // Quantize the 3 query heads on L1 stack (3 * 144 = 432 bytes for head_dim=128)
            Q8Block q0_q8[8], q1_q8[8], q2_q8[8];
            quantize_vec_q8_avx2(q0_fp32, q0_q8, head_dim);
            quantize_vec_q8_avx2(q1_fp32, q1_q8, head_dim);
            quantize_vec_q8_avx2(q2_fp32, q2_q8, head_dim);

            alignas(32) __m256i q0_abs[8], q1_abs[8], q2_abs[8];
            float q0_s[8], q1_s[8], q2_s[8];
            for (int b = 0; b < nb; ++b) {
                __m256i vq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0_q8[b].qs));
                __m256i vq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1_q8[b].qs));
                __m256i vq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2_q8[b].qs));
                q0_abs[b] = _mm256_sign_epi8(vq0, vq0);
                q1_abs[b] = _mm256_sign_epi8(vq1, vq1);
                q2_abs[b] = _mm256_sign_epi8(vq2, vq2);
                q0_s[b] = q0_q8[b].scale * attn_scale;
                q1_s[b] = q1_q8[b].scale * attn_scale;
                q2_s[b] = q2_q8[b].scale * attn_scale;
            }

            alignas(32) float acc0[256] = {0.0f};
            alignas(32) float acc1[256] = {0.0f};
            alignas(32) float acc2[256] = {0.0f};
            alignas(32) float s0[PAGE_SIZE], s1[PAGE_SIZE], s2[PAGE_SIZE];

            float m0 = -std::numeric_limits<float>::infinity(), l0 = 0.0f;
            float m1 = -std::numeric_limits<float>::infinity(), l1 = 0.0f;
            float m2 = -std::numeric_limits<float>::infinity(), l2 = 0.0f;

            const size_t kv_offset = static_cast<size_t>(kv_h) * hp_stride;

            for (int p = 0; p < num_pages; ++p) {
                const int32_t pb = page_table[p];
                const size_t page_base = static_cast<size_t>(pb) * blk_stride + kv_offset;
                const Q8Block* K_page = K_pages + page_base;
                const Q8Block* V_page = V_pages + page_base;
                const size_t next_base = (p + 1 < num_pages)
                    ? (static_cast<size_t>(page_table[p + 1]) * blk_stride + kv_offset)
                    : 0;
                const Q8Block* K_next = (p + 1 < num_pages) ? (K_pages + next_base) : nullptr;
                const Q8Block* V_next = (p + 1 < num_pages) ? (V_pages + next_base) : nullptr;
                const int blk_len = std::min(PAGE_SIZE, seq_kv - p * PAGE_SIZE);

                float bmax0 = -std::numeric_limits<float>::infinity();
                float bmax1 = -std::numeric_limits<float>::infinity();
                float bmax2 = -std::numeric_limits<float>::infinity();

                if (nb == 4) {
                    for (int j = 0; j < blk_len; ++j) {
                        // Prefetch K[p+1] during K[p] so it has full softmax + V[p] lead time
                        if (K_next != nullptr) {
                            const char* kn = reinterpret_cast<const char*>(K_next + static_cast<size_t>(j) * 4);
                            _mm_prefetch(kn,       _MM_HINT_T0);
                            _mm_prefetch(kn + 64,  _MM_HINT_T0);
                            _mm_prefetch(kn + 128, _MM_HINT_T0);
                        }

                        float v0, v1, v2;
                        dot3q_1k_q8_avx2<4>(q0_q8, q1_q8, q2_q8, q0_abs, q1_abs, q2_abs,
                                            q0_s, q1_s, q2_s, K_page + static_cast<size_t>(j) * 4, 4, v0, v1, v2);
                        s0[j] = v0; s1[j] = v1; s2[j] = v2;
                        if (v0 > bmax0) bmax0 = v0;
                        if (v1 > bmax1) bmax1 = v1;
                        if (v2 > bmax2) bmax2 = v2;
                    }
                } else {
                    for (int j = 0; j < blk_len; ++j) {
                        float v0, v1, v2;
                        dot3q_1k_q8_avx2<0>(q0_q8, q1_q8, q2_q8, q0_abs, q1_abs, q2_abs,
                                            q0_s, q1_s, q2_s, K_page + static_cast<size_t>(j) * nb, nb, v0, v1, v2);
                        s0[j] = v0; s1[j] = v1; s2[j] = v2;
                        if (v0 > bmax0) bmax0 = v0;
                        if (v1 > bmax1) bmax1 = v1;
                        if (v2 > bmax2) bmax2 = v2;
                    }
                }

                const bool has_prev = (p > 0);
                online_softmax_page_avx2(s0, acc0, m0, l0, bmax0, blk_len, head_dim, has_prev);
                online_softmax_page_avx2(s1, acc1, m1, l1, bmax1, blk_len, head_dim, has_prev);
                online_softmax_page_avx2(s2, acc2, m2, l2, bmax2, blk_len, head_dim, has_prev);

                accum_pv_3q_q8_avx2(acc0, acc1, acc2, s0, s1, s2, V_page, V_next, blk_len, nb);
            }

            float* o_ptrs[3] = {
                Out + static_cast<size_t>(h0 + 0) * head_dim,
                Out + static_cast<size_t>(h0 + 1) * head_dim,
                Out + static_cast<size_t>(h0 + 2) * head_dim
            };
            const float* a_ptrs[3] = {acc0, acc1, acc2};
            const float inv_l[3] = {1.0f / l0, 1.0f / l1, 1.0f / l2};
            for (int g = 0; g < 3; ++g) {
                const __m256 vinv = _mm256_set1_ps(inv_l[g]);
                int d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    _mm256_storeu_ps(o_ptrs[g] + d, _mm256_mul_ps(_mm256_loadu_ps(a_ptrs[g] + d), vinv));
                }
                for (; d < head_dim; ++d) o_ptrs[g][d] = a_ptrs[g][d] * inv_l[g];
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Generic Fallback (arbitrary group_size, head_dim multiple of 32)
    // -------------------------------------------------------------------------
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < num_heads; ++h) {
        const int kv_h = h / group_size;
        const float* q_fp32 = Q + static_cast<size_t>(h) * head_dim;
        float* o_vec = Out + static_cast<size_t>(h) * head_dim;

        std::vector<Q8Block> q_q8(static_cast<size_t>(nb));
        std::vector<float> q_s(static_cast<size_t>(nb));
        quantize_vec_q8_avx2(q_fp32, q_q8.data(), head_dim);
        for (int b = 0; b < nb; ++b) q_s[b] = q_q8[b].scale * attn_scale;

        std::vector<float> acc(static_cast<size_t>(head_dim), 0.0f);
        alignas(32) float scores[PAGE_SIZE];
        float m_old = -std::numeric_limits<float>::infinity();
        float l_old = 0.0f;

        const size_t kv_offset = static_cast<size_t>(kv_h) * hp_stride;
        for (int p = 0; p < num_pages; ++p) {
            const int32_t pb = page_table[p];
            const size_t page_base = static_cast<size_t>(pb) * blk_stride + kv_offset;
            const Q8Block* K_page = K_pages + page_base;
            const Q8Block* V_page = V_pages + page_base;
            const int blk_len = std::min(PAGE_SIZE, seq_kv - p * PAGE_SIZE);

            float bmax = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < blk_len; ++j) {
                float s = dot1q_1k_q8_avx2(q_q8.data(), q_s.data(),
                                           K_page + static_cast<size_t>(j) * nb, nb);
                scores[j] = s;
                if (s > bmax) bmax = s;
            }
            online_softmax_page_avx2(scores, acc.data(), m_old, l_old, bmax, blk_len, head_dim, p > 0);
            accum_pv_1q_q8_avx2(acc.data(), scores, V_page, blk_len, nb);
        }

        const float inv_l = 1.0f / l_old;
        const __m256 vinv = _mm256_set1_ps(inv_l);
        int d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            _mm256_storeu_ps(o_vec + d, _mm256_mul_ps(_mm256_loadu_ps(acc.data() + d), vinv));
        }
        for (; d < head_dim; ++d) o_vec[d] = acc[d] * inv_l;
    }
}

// Convenience overload taking PagedQ8KVCache directly.
inline void paged_q8_gqa_decode_avx2_omp(
    int seq_kv,
    int num_heads,
    const float* __restrict Q,
    const PagedQ8KVCache& cache,
    float* __restrict Out
) {
    paged_q8_gqa_decode_avx2_omp(
        seq_kv, num_heads, cache.num_kv_heads, cache.head_dim,
        Q, cache.K_pages.data(), cache.V_pages.data(), cache.page_table.data(), Out
    );
}

} // namespace northstar::kernels::v7
