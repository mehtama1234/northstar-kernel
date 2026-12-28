#pragma once
// v35_native_sparse_attn: DeepSeek Native Sparse Attention (NSA)
// Tri-Branch Hardware-Aligned Decode Kernel (AVX2 + FMA + OpenMP)
//
// Architecture (Llama-3-3B GQA decode: 24H / 8KV / 128D, group_size = 3):
//   Single OpenMP parallel region over the 8 KV groups (3 Q-heads fused per KV group,
//   matching v6's 3-head K/V reuse across ALL THREE branches):
//     - Branch 1 (Compressed Coarse Blocks):
//         Attends over K_cmp, V_cmp (stride B_cmp = 64 -> 256 tokens at 16K).
//         Computes O_cmp[3, D] and group-shared block importance imp[b] = sum_g p_cmp[g, b].
//         Selects top K_sel = 16 fine blocks per KV group and sorts indices ascending.
//     - Branch 2 (Top-K Fine Block Selection):
//         Gathers the 16 selected 64-token blocks (1,024 fine tokens) from K, V with
//         software prefetching across block jumps and 3-head fused online-softmax FlashAttention.
//     - Branch 3 (Sliding Window):
//         Attends over the most recent W_win = 512 tokens with 3-head fused online-softmax.
//     - Fused Normalization + Per-Head Gated Combine (AVX2+FMA):
//         Out[h] = g_cmp[h] * O_cmp[h] + (g_sel[h]/l_sel[h]) * acc_sel[h]
//                                       + (g_win[h]/l_win[h]) * acc_win[h]
//
// At seq_kv = 16,384: active tokens = 256 + 1,024 + 512 = 1,792 (9.14x fewer KV tokens!).
// Zero heap allocations on the hot path for head_dim <= 256 and num_cmp <= 1024.

#include "v6_flash_attn_rope.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v35 {

struct NSAParams {
    int B_cmp = 64;   // Coarse compression block size & stride
    int B_sel = 64;   // Fine selection block size (aligned 1:1 with B_cmp)
    int K_sel = 16;   // Top-K fine blocks selected per KV group
    int W_win = 512;  // Sliding window length
};

// Fast AVX2 normalized softmax over n elements in-place: x[i] -> exp(x[i] - max) / sum.
inline void softmax_inplace_avx2(float* __restrict x, int n, float max_val) {
    const __m256 vm = _mm256_set1_ps(max_val);
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 ev = northstar::kernels::v6::avx2_exp_softmax_ps(
            _mm256_sub_ps(_mm256_loadu_ps(x + i), vm)
        );
        _mm256_storeu_ps(x + i, ev);
        vsum = _mm256_add_ps(vsum, ev);
    }
    float sum = northstar::kernels::v1::hsum256_ps(vsum);
    for (; i < n; ++i) {
        float e = std::exp(x[i] - max_val);
        x[i] = e;
        sum += e;
    }
    const float inv_sum = 1.0f / sum;
    const __m256 vinv = _mm256_set1_ps(inv_sum);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    }
    for (; i < n; ++i) x[i] *= inv_sum;
}

// Fast top-K block selection with exact tie-breaking (higher score first; smaller index first).
// Outputs selected block indices sorted in ascending order for sequential DRAM prefetching.
inline void select_topk_blocks_sorted(
    const float* __restrict imp,
    int num_cmp,
    int k_sel_eff,
    int* __restrict sel_blocks
) {
    if (k_sel_eff >= num_cmp) {
        for (int b = 0; b < num_cmp; ++b) sel_blocks[b] = b;
        return;
    }

    auto better = [imp](int a, int b) {
        if (imp[a] != imp[b]) return imp[a] > imp[b];
        return a < b;
    };

    // Maintain the current top-k_sel_eff elements with the worst element tracked at worst_pos.
    int worst_pos = 0;
    for (int i = 0; i < k_sel_eff; ++i) {
        sel_blocks[i] = i;
        if (i > 0 && better(sel_blocks[worst_pos], i)) {
            worst_pos = i;
        }
    }

    for (int b = k_sel_eff; b < num_cmp; ++b) {
        if (better(b, sel_blocks[worst_pos])) {
            sel_blocks[worst_pos] = b;
            // Recompute worst among the k_sel_eff candidates (k_sel_eff = 16 -> tiny L1 scan)
            worst_pos = 0;
            for (int i = 1; i < k_sel_eff; ++i) {
                if (better(sel_blocks[worst_pos], sel_blocks[i])) {
                    worst_pos = i;
                }
            }
        }
    }

    std::sort(sel_blocks, sel_blocks + k_sel_eff);
}

// Fused normalization + tri-branch gated combine for one head (AVX2 + FMA):
//   out[d] = w_cmp * acc_cmp[d] + w_sel * acc_sel[d] + w_win * acc_win[d]
inline void gated_combine_3branch_avx2(
    float* __restrict out,
    const float* __restrict acc_cmp, float w_cmp,
    const float* __restrict acc_sel, float w_sel,
    const float* __restrict acc_win, float w_win,
    int head_dim
) {
    const __m256 vc = _mm256_set1_ps(w_cmp);
    const __m256 vs = _mm256_set1_ps(w_sel);
    const __m256 vw = _mm256_set1_ps(w_win);
    int d = 0;
    for (; d + 16 <= head_dim; d += 16) {
        __m256 r0 = _mm256_mul_ps(vc, _mm256_loadu_ps(acc_cmp + d));
        __m256 r1 = _mm256_mul_ps(vc, _mm256_loadu_ps(acc_cmp + d + 8));
        r0 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(acc_sel + d),     r0);
        r1 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(acc_sel + d + 8), r1);
        r0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(acc_win + d),     r0);
        r1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(acc_win + d + 8), r1);
        _mm256_storeu_ps(out + d,     r0);
        _mm256_storeu_ps(out + d + 8, r1);
    }
    for (; d + 8 <= head_dim; d += 8) {
        __m256 r = _mm256_mul_ps(vc, _mm256_loadu_ps(acc_cmp + d));
        r = _mm256_fmadd_ps(vs, _mm256_loadu_ps(acc_sel + d), r);
        r = _mm256_fmadd_ps(vw, _mm256_loadu_ps(acc_win + d), r);
        _mm256_storeu_ps(out + d, r);
    }
    for (; d < head_dim; ++d) {
        out[d] = w_cmp * acc_cmp[d] + w_sel * acc_sel[d] + w_win * acc_win[d];
    }
}

// DeepSeek Native Sparse Attention (NSA) Tri-Branch Hardware-Aligned Decode (AVX2 + FMA + OpenMP).
inline void nsa_decode_avx2_omp(
    int seq_kv,
    int num_heads, int num_kv_heads, int head_dim,
    const float* __restrict Q,
    const float* __restrict K,
    const float* __restrict V,
    const float* __restrict K_cmp,
    const float* __restrict V_cmp,
    const float* __restrict gates,
    float* __restrict Out,
    const NSAParams& params = NSAParams{},
    int* __restrict selected_blocks_out = nullptr
) {
    const int group_size = num_heads / num_kv_heads;
    const int num_cmp = (seq_kv + params.B_cmp - 1) / params.B_cmp;
    const int k_sel_eff = std::min(params.K_sel, num_cmp);
    const int win_start = std::max(0, seq_kv - params.W_win);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int Bc = northstar::kernels::v6::FLASH_BC;

    // -------------------------------------------------------------------------
    // Fast Path: GQA group_size == 3 (Llama-3-3B 24H/8KV/128D), stack-only L1
    // Single OpenMP parallel region across the 8 KV groups!
    // -------------------------------------------------------------------------
    if (group_size == 3 && head_dim <= 256 && num_cmp <= 1024 && params.B_sel <= Bc && k_sel_eff <= 64) {
        #pragma omp parallel for schedule(static)
        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            const float* K_h  = K     + static_cast<size_t>(kv_h) * seq_kv  * head_dim;
            const float* V_h  = V     + static_cast<size_t>(kv_h) * seq_kv  * head_dim;
            const float* Kc_h = K_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;
            const float* Vc_h = V_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;

            const int h0 = kv_h * 3;
            const float* q0 = Q + static_cast<size_t>(h0 + 0) * head_dim;
            const float* q1 = Q + static_cast<size_t>(h0 + 1) * head_dim;
            const float* q2 = Q + static_cast<size_t>(h0 + 2) * head_dim;

            // =================================================================
            // Branch 1: Compressed Coarse Blocks (num_cmp tokens) + Top-K Select
            // =================================================================
            alignas(32) float s0[1024], s1[1024], s2[1024];
            alignas(32) float imp[1024];

            float cmax0 = -std::numeric_limits<float>::infinity();
            float cmax1 = -std::numeric_limits<float>::infinity();
            float cmax2 = -std::numeric_limits<float>::infinity();

            for (int b = 0; b < num_cmp; ++b) {
                float d0, d1, d2;
                northstar::kernels::v6::dot3q_1k_avx2(
                    q0, q1, q2, Kc_h + static_cast<size_t>(b) * head_dim, head_dim, d0, d1, d2
                );
                float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale;
                s0[b] = v0; s1[b] = v1; s2[b] = v2;
                if (v0 > cmax0) cmax0 = v0;
                if (v1 > cmax1) cmax1 = v1;
                if (v2 > cmax2) cmax2 = v2;
            }

            softmax_inplace_avx2(s0, num_cmp, cmax0);
            softmax_inplace_avx2(s1, num_cmp, cmax1);
            softmax_inplace_avx2(s2, num_cmp, cmax2);

            // Group-shared block importance score: imp[b] = p0[b] + p1[b] + p2[b]
            {
                int b = 0;
                for (; b + 8 <= num_cmp; b += 8) {
                    __m256 p0v = _mm256_loadu_ps(s0 + b);
                    __m256 p1v = _mm256_loadu_ps(s1 + b);
                    __m256 p2v = _mm256_loadu_ps(s2 + b);
                    _mm256_storeu_ps(imp + b, _mm256_add_ps(_mm256_add_ps(p0v, p1v), p2v));
                }
                for (; b < num_cmp; ++b) {
                    imp[b] = s0[b] + s1[b] + s2[b];
                }
            }

            alignas(32) float acc_cmp0[256] = {0.0f};
            alignas(32) float acc_cmp1[256] = {0.0f};
            alignas(32) float acc_cmp2[256] = {0.0f};
            northstar::kernels::v6::accum_pv_3q_avx2(
                acc_cmp0, acc_cmp1, acc_cmp2, s0, s1, s2, Vc_h, num_cmp, head_dim
            );

            int sel_blocks[64];
            select_topk_blocks_sorted(imp, num_cmp, k_sel_eff, sel_blocks);
            if (selected_blocks_out != nullptr) {
                for (int i = 0; i < k_sel_eff; ++i) {
                    selected_blocks_out[kv_h * k_sel_eff + i] = sel_blocks[i];
                }
            }

            // =================================================================
            // Branch 2: Top-K Selected Fine Blocks (k_sel_eff * B_sel tokens)
            // =================================================================
            alignas(32) float acc_sel0[256] = {0.0f};
            alignas(32) float acc_sel1[256] = {0.0f};
            alignas(32) float acc_sel2[256] = {0.0f};
            float ms0 = -std::numeric_limits<float>::infinity(), ls0 = 0.0f;
            float ms1 = -std::numeric_limits<float>::infinity(), ls1 = 0.0f;
            float ms2 = -std::numeric_limits<float>::infinity(), ls2 = 0.0f;

            for (int bi = 0; bi < k_sel_eff; ++bi) {
                const int b = sel_blocks[bi];
                const int t0 = b * params.B_sel;
                const int blk_len = std::min(params.B_sel, seq_kv - t0);
                const float* K_blk = K_h + static_cast<size_t>(t0) * head_dim;
                const float* V_blk = V_h + static_cast<size_t>(t0) * head_dim;

                // Prefetch the start of the next selected block to hide DRAM jump latency
                if (bi + 1 < k_sel_eff) {
                    const int next_t0 = sel_blocks[bi + 1] * params.B_sel;
                    const float* K_next = K_h + static_cast<size_t>(next_t0) * head_dim;
                    _mm_prefetch(reinterpret_cast<const char*>(K_next), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(K_next + head_dim), _MM_HINT_T0);
                }

                float bmax0 = -std::numeric_limits<float>::infinity();
                float bmax1 = -std::numeric_limits<float>::infinity();
                float bmax2 = -std::numeric_limits<float>::infinity();

                for (int j = 0; j < blk_len; ++j) {
                    float d0, d1, d2;
                    northstar::kernels::v6::dot3q_1k_avx2(
                        q0, q1, q2, K_blk + static_cast<size_t>(j) * head_dim, head_dim, d0, d1, d2
                    );
                    float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale;
                    s0[j] = v0; s1[j] = v1; s2[j] = v2;
                    if (v0 > bmax0) bmax0 = v0;
                    if (v1 > bmax1) bmax1 = v1;
                    if (v2 > bmax2) bmax2 = v2;
                }

                const bool has_prev = (bi > 0);
                northstar::kernels::v6::online_softmax_block_avx2(s0, acc_sel0, ms0, ls0, bmax0, blk_len, blk_len, head_dim, has_prev);
                northstar::kernels::v6::online_softmax_block_avx2(s1, acc_sel1, ms1, ls1, bmax1, blk_len, blk_len, head_dim, has_prev);
                northstar::kernels::v6::online_softmax_block_avx2(s2, acc_sel2, ms2, ls2, bmax2, blk_len, blk_len, head_dim, has_prev);

                northstar::kernels::v6::accum_pv_3q_avx2(acc_sel0, acc_sel1, acc_sel2, s0, s1, s2, V_blk, blk_len, head_dim);
            }

            // =================================================================
            // Branch 3: Sliding Window (most recent W_win tokens)
            // =================================================================
            alignas(32) float acc_win0[256] = {0.0f};
            alignas(32) float acc_win1[256] = {0.0f};
            alignas(32) float acc_win2[256] = {0.0f};
            float mw0 = -std::numeric_limits<float>::infinity(), lw0 = 0.0f;
            float mw1 = -std::numeric_limits<float>::infinity(), lw1 = 0.0f;
            float mw2 = -std::numeric_limits<float>::infinity(), lw2 = 0.0f;

            for (int k0 = win_start; k0 < seq_kv; k0 += Bc) {
                const int blk_len = std::min(Bc, seq_kv - k0);
                const float* K_blk = K_h + static_cast<size_t>(k0) * head_dim;
                const float* V_blk = V_h + static_cast<size_t>(k0) * head_dim;

                float bmax0 = -std::numeric_limits<float>::infinity();
                float bmax1 = -std::numeric_limits<float>::infinity();
                float bmax2 = -std::numeric_limits<float>::infinity();

                for (int j = 0; j < blk_len; ++j) {
                    float d0, d1, d2;
                    northstar::kernels::v6::dot3q_1k_avx2(
                        q0, q1, q2, K_blk + static_cast<size_t>(j) * head_dim, head_dim, d0, d1, d2
                    );
                    float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale;
                    s0[j] = v0; s1[j] = v1; s2[j] = v2;
                    if (v0 > bmax0) bmax0 = v0;
                    if (v1 > bmax1) bmax1 = v1;
                    if (v2 > bmax2) bmax2 = v2;
                }

                const bool has_prev = (k0 > win_start);
                northstar::kernels::v6::online_softmax_block_avx2(s0, acc_win0, mw0, lw0, bmax0, blk_len, blk_len, head_dim, has_prev);
                northstar::kernels::v6::online_softmax_block_avx2(s1, acc_win1, mw1, lw1, bmax1, blk_len, blk_len, head_dim, has_prev);
                northstar::kernels::v6::online_softmax_block_avx2(s2, acc_win2, mw2, lw2, bmax2, blk_len, blk_len, head_dim, has_prev);

                northstar::kernels::v6::accum_pv_3q_avx2(acc_win0, acc_win1, acc_win2, s0, s1, s2, V_blk, blk_len, head_dim);
            }

            // =================================================================
            // Fused Normalization + Per-Head Gated Combine (AVX2 + FMA)
            // =================================================================
            const float* cmp_ptrs[3] = {acc_cmp0, acc_cmp1, acc_cmp2};
            const float* sel_ptrs[3] = {acc_sel0, acc_sel1, acc_sel2};
            const float* win_ptrs[3] = {acc_win0, acc_win1, acc_win2};
            const float inv_ls[3] = {1.0f / ls0, 1.0f / ls1, 1.0f / ls2};
            const float inv_lw[3] = {1.0f / lw0, 1.0f / lw1, 1.0f / lw2};

            for (int g = 0; g < 3; ++g) {
                const int h = h0 + g;
                const float w_cmp = gates[h * 3 + 0];
                const float w_sel = gates[h * 3 + 1] * inv_ls[g];
                const float w_win = gates[h * 3 + 2] * inv_lw[g];
                gated_combine_3branch_avx2(
                    Out + static_cast<size_t>(h) * head_dim,
                    cmp_ptrs[g], w_cmp,
                    sel_ptrs[g], w_sel,
                    win_ptrs[g], w_win,
                    head_dim
                );
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Generic Fallback (arbitrary group_size, head_dim, num_cmp)
    // -------------------------------------------------------------------------
    #pragma omp parallel for schedule(static)
    for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
        const float* K_h  = K     + static_cast<size_t>(kv_h) * seq_kv  * head_dim;
        const float* V_h  = V     + static_cast<size_t>(kv_h) * seq_kv  * head_dim;
        const float* Kc_h = K_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;
        const float* Vc_h = V_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;

        std::vector<float> imp(static_cast<size_t>(num_cmp), 0.0f);
        std::vector<float> scores_cmp(static_cast<size_t>(num_cmp));
        std::vector<std::vector<float>> acc_cmp(
            static_cast<size_t>(group_size), std::vector<float>(static_cast<size_t>(head_dim), 0.0f));

        for (int g = 0; g < group_size; ++g) {
            const int h = kv_h * group_size + g;
            const float* q_vec = Q + static_cast<size_t>(h) * head_dim;
            float cmax = -std::numeric_limits<float>::infinity();
            for (int b = 0; b < num_cmp; ++b) {
                float s = northstar::kernels::v6::dot_avx2(
                    q_vec, Kc_h + static_cast<size_t>(b) * head_dim, head_dim
                ) * scale;
                scores_cmp[b] = s;
                if (s > cmax) cmax = s;
            }
            softmax_inplace_avx2(scores_cmp.data(), num_cmp, cmax);
            for (int b = 0; b < num_cmp; ++b) imp[b] += scores_cmp[b];
            northstar::kernels::v6::accum_pv_avx2(
                acc_cmp[g].data(), scores_cmp.data(), Vc_h, num_cmp, head_dim
            );
        }

        std::vector<int> sel_blocks(static_cast<size_t>(k_sel_eff));
        select_topk_blocks_sorted(imp.data(), num_cmp, k_sel_eff, sel_blocks.data());
        if (selected_blocks_out != nullptr) {
            for (int i = 0; i < k_sel_eff; ++i) {
                selected_blocks_out[kv_h * k_sel_eff + i] = sel_blocks[i];
            }
        }

        std::vector<float> acc_sel(static_cast<size_t>(head_dim));
        std::vector<float> acc_win(static_cast<size_t>(head_dim));
        std::vector<float> scores_blk(static_cast<size_t>(std::max(params.B_sel, Bc)));

        for (int g = 0; g < group_size; ++g) {
            const int h = kv_h * group_size + g;
            const float* q_vec = Q + static_cast<size_t>(h) * head_dim;

            std::fill(acc_sel.begin(), acc_sel.end(), 0.0f);
            float ms = -std::numeric_limits<float>::infinity(), ls = 0.0f;
            for (int bi = 0; bi < k_sel_eff; ++bi) {
                const int t0 = sel_blocks[bi] * params.B_sel;
                const int blk_len = std::min(params.B_sel, seq_kv - t0);
                const float* K_blk = K_h + static_cast<size_t>(t0) * head_dim;
                const float* V_blk = V_h + static_cast<size_t>(t0) * head_dim;
                float bmax = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < blk_len; ++j) {
                    float s = northstar::kernels::v6::dot_avx2(
                        q_vec, K_blk + static_cast<size_t>(j) * head_dim, head_dim
                    ) * scale;
                    scores_blk[j] = s;
                    if (s > bmax) bmax = s;
                }
                northstar::kernels::v6::online_softmax_block_avx2(
                    scores_blk.data(), acc_sel.data(), ms, ls, bmax, blk_len, blk_len, head_dim, bi > 0
                );
                northstar::kernels::v6::accum_pv_avx2(
                    acc_sel.data(), scores_blk.data(), V_blk, blk_len, head_dim
                );
            }

            std::fill(acc_win.begin(), acc_win.end(), 0.0f);
            float mw = -std::numeric_limits<float>::infinity(), lw = 0.0f;
            for (int k0 = win_start; k0 < seq_kv; k0 += Bc) {
                const int blk_len = std::min(Bc, seq_kv - k0);
                const float* K_blk = K_h + static_cast<size_t>(k0) * head_dim;
                const float* V_blk = V_h + static_cast<size_t>(k0) * head_dim;
                float bmax = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < blk_len; ++j) {
                    float s = northstar::kernels::v6::dot_avx2(
                        q_vec, K_blk + static_cast<size_t>(j) * head_dim, head_dim
                    ) * scale;
                    scores_blk[j] = s;
                    if (s > bmax) bmax = s;
                }
                northstar::kernels::v6::online_softmax_block_avx2(
                    scores_blk.data(), acc_win.data(), mw, lw, bmax, blk_len, blk_len, head_dim, k0 > win_start
                );
                northstar::kernels::v6::accum_pv_avx2(
                    acc_win.data(), scores_blk.data(), V_blk, blk_len, head_dim
                );
            }

            gated_combine_3branch_avx2(
                Out + static_cast<size_t>(h) * head_dim,
                acc_cmp[g].data(), gates[h * 3 + 0],
                acc_sel.data(),    gates[h * 3 + 1] / ls,
                acc_win.data(),    gates[h * 3 + 2] / lw,
                head_dim
            );
        }
    }
}

} // namespace northstar::kernels::v35
