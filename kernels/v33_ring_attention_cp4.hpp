#pragma once
// v33_ring_attention_cp4: Context-Parallel (CP=4) Ring Attention (Causal Prefill)
// + 65,536-Token Split-KV FlashDecoding (CP=4 Decode) in AVX2 + FMA + OpenMP.
//
// Kernels in namespace northstar::kernels::v33:
//   1) ring_attention_cp4_prefill_avx2_omp:
//      - Shards Q, K, V across P=4 sequence ranks (seq_len / 4 tokens per rank)
//      - Executes P=4 explicit ring steps with Causal Block Skipping:
//        skips all (q_rank, kv_rank) blocks where kv_rank > q_rank (6 of 16 rank
//        blocks = 37.5% skipped at rank granularity; 50% total compute saved with
//        diagonal causal triangular masking)
//      - Accumulates exact online-softmax state (O_r, m_r, l_r) across ring hops
//      - Uses 4Q x 2K AVX2+FMA register-blocked QK^T and 4Q x 16D PV micro-kernels
//   2) flash_decoding_cp4_64k_decode_avx2_omp:
//      - Shards up to 65,536-token (64K) KV cache across P=4 ranks (16,384 tok/rank)
//      - Runs parallel per-rank AVX2 FlashAttention producing (O_r, LSE_r) across
//        all 4 CPU cores with 3-head GQA KV reuse (3x DRAM bandwidth reduction)
//        and software prefetching
//      - Merges all 4 ranks with exact log-sum-exp (LSE) rescaling in AVX2+FMA
//
// Tensor layouts (head-major / HND):
//   Q:   [H,   seq_q,  HD]
//   K:   [KVH, seq_kv, HD]
//   V:   [KVH, seq_kv, HD]
//   Out: [H,   seq_q,  HD]

#include "v6_flash_attn_rope.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v33 {

constexpr int CP_WORLD_SIZE = 4;
constexpr int RING_BR = 4;
constexpr int RING_BC = 64;
constexpr int DECODE_BC = 32;

struct RingStats {
    int cp_ranks = CP_WORLD_SIZE;
    int total_rank_blocks = CP_WORLD_SIZE * CP_WORLD_SIZE;
    int skipped_rank_blocks = 0;
    int computed_rank_blocks = 0;
    double block_skip_ratio = 0.0;
};

// 4-query x 2-key AVX2+FMA register-blocked dot product:
// Loads k0, k1 once across 4 queries, and loads q0..q3 once across 2 keys.
// Register budget: 8 acc + 2 k + 1 q = 11 YMM registers (zero spills).
inline void dot4q_2k_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict q2,
    const float* __restrict q3,
    const float* __restrict k0,
    const float* __restrict k1,
    int D,
    float& o00, float& o01,
    float& o10, float& o11,
    float& o20, float& o21,
    float& o30, float& o31
) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 kv0 = _mm256_loadu_ps(k0 + d);
        __m256 kv1 = _mm256_loadu_ps(k1 + d);
        __m256 qv;
        qv = _mm256_loadu_ps(q0 + d);
        a00 = _mm256_fmadd_ps(qv, kv0, a00);
        a01 = _mm256_fmadd_ps(qv, kv1, a01);
        qv = _mm256_loadu_ps(q1 + d);
        a10 = _mm256_fmadd_ps(qv, kv0, a10);
        a11 = _mm256_fmadd_ps(qv, kv1, a11);
        qv = _mm256_loadu_ps(q2 + d);
        a20 = _mm256_fmadd_ps(qv, kv0, a20);
        a21 = _mm256_fmadd_ps(qv, kv1, a21);
        qv = _mm256_loadu_ps(q3 + d);
        a30 = _mm256_fmadd_ps(qv, kv0, a30);
        a31 = _mm256_fmadd_ps(qv, kv1, a31);
    }
    o00 = northstar::kernels::v1::hsum256_ps(a00);
    o01 = northstar::kernels::v1::hsum256_ps(a01);
    o10 = northstar::kernels::v1::hsum256_ps(a10);
    o11 = northstar::kernels::v1::hsum256_ps(a11);
    o20 = northstar::kernels::v1::hsum256_ps(a20);
    o21 = northstar::kernels::v1::hsum256_ps(a21);
    o30 = northstar::kernels::v1::hsum256_ps(a30);
    o31 = northstar::kernels::v1::hsum256_ps(a31);
    for (; d < D; ++d) {
        const float kd0 = k0[d], kd1 = k1[d];
        o00 += q0[d] * kd0; o01 += q0[d] * kd1;
        o10 += q1[d] * kd0; o11 += q1[d] * kd1;
        o20 += q2[d] * kd0; o21 += q2[d] * kd1;
        o30 += q3[d] * kd0; o31 += q3[d] * kd1;
    }
}

// 3-query x 2-key AVX2+FMA register-blocked dot product for GQA group_size == 3 decode:
// Register budget: 6 acc + 2 k + 1 q = 9 YMM registers (zero spills).
inline void dot3q_2k_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict q2,
    const float* __restrict k0,
    const float* __restrict k1,
    int D,
    float& o00, float& o01,
    float& o10, float& o11,
    float& o20, float& o21
) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 kv0 = _mm256_loadu_ps(k0 + d);
        __m256 kv1 = _mm256_loadu_ps(k1 + d);
        __m256 qv;
        qv = _mm256_loadu_ps(q0 + d);
        a00 = _mm256_fmadd_ps(qv, kv0, a00);
        a01 = _mm256_fmadd_ps(qv, kv1, a01);
        qv = _mm256_loadu_ps(q1 + d);
        a10 = _mm256_fmadd_ps(qv, kv0, a10);
        a11 = _mm256_fmadd_ps(qv, kv1, a11);
        qv = _mm256_loadu_ps(q2 + d);
        a20 = _mm256_fmadd_ps(qv, kv0, a20);
        a21 = _mm256_fmadd_ps(qv, kv1, a21);
    }
    o00 = northstar::kernels::v1::hsum256_ps(a00);
    o01 = northstar::kernels::v1::hsum256_ps(a01);
    o10 = northstar::kernels::v1::hsum256_ps(a10);
    o11 = northstar::kernels::v1::hsum256_ps(a11);
    o20 = northstar::kernels::v1::hsum256_ps(a20);
    o21 = northstar::kernels::v1::hsum256_ps(a21);
    for (; d < D; ++d) {
        const float kd0 = k0[d], kd1 = k1[d];
        o00 += q0[d] * kd0; o01 += q0[d] * kd1;
        o10 += q1[d] * kd0; o11 += q1[d] * kd1;
        o20 += q2[d] * kd0; o21 += q2[d] * kd1;
    }
}

// Exact online-softmax merge of one ring hop's unnormalized (O_hop, m_hop, l_hop)
// into rank r's persistent unnormalized state (O_r, m_r, l_r).
inline void merge_ring_hop_avx2(
    float* __restrict O_r,
    float& m_r,
    float& l_r,
    const float* __restrict O_hop,
    float m_hop,
    float l_hop,
    int HD
) {
    if (l_hop <= 0.0f) return;
    if (l_r <= 0.0f) {
        std::memcpy(O_r, O_hop, static_cast<size_t>(HD) * sizeof(float));
        m_r = m_hop;
        l_r = l_hop;
        return;
    }
    const float m_new = std::max(m_r, m_hop);
    const float alpha = std::exp(m_r - m_new);
    const float beta  = std::exp(m_hop - m_new);
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 vbeta  = _mm256_set1_ps(beta);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        __m256 cur = _mm256_loadu_ps(O_r + d);
        __m256 add = _mm256_loadu_ps(O_hop + d);
        __m256 res = _mm256_fmadd_ps(valpha, cur, _mm256_mul_ps(vbeta, add));
        _mm256_storeu_ps(O_r + d, res);
    }
    for (; d < HD; ++d) {
        O_r[d] = alpha * O_r[d] + beta * O_hop[d];
    }
    l_r = alpha * l_r + beta * l_hop;
    m_r = m_new;
}

// ============================================================================
// Kernel 1: Context-Parallel (CP=4) Ring Attention for Causal Prefill
// ============================================================================
// Shards Q, K, V across P=4 sequence ranks (seq_len / 4 tokens each), executes
// P=4 ring steps with causal block skipping (skips KV ranks strictly in the
// future of Q rank), and accumulates exact online-softmax (O_r, m_r, l_r)
// across ring hops in AVX2 + FMA + OpenMP.
inline void ring_attention_cp4_prefill_avx2_omp(
    int seq_len, int H, int KVH, int HD,
    const float* __restrict Q,
    const float* __restrict K,
    const float* __restrict V,
    float* __restrict Out,
    bool causal = true,
    RingStats* stats_out = nullptr
) {
    const int group_size = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    constexpr int P = CP_WORLD_SIZE;
    constexpr int Bc = RING_BC;
    constexpr int Br = RING_BR;

    // Sequence sharding boundaries across P=4 CP ranks
    int r_start[P], r_end[P], r_len[P];
    for (int r = 0; r < P; ++r) {
        r_start[r] = (r * seq_len) / P;
        r_end[r]   = ((r + 1) * seq_len) / P;
        r_len[r]   = r_end[r] - r_start[r];
    }

    // Per-rank online-softmax scalars (m_r, l_r); O_r accumulates directly in Out
    const size_t total_q_rows = static_cast<size_t>(H) * seq_len;
    std::vector<float> m_state(total_q_rows, -std::numeric_limits<float>::infinity());
    std::vector<float> l_state(total_q_rows, 0.0f);

    // Precompute ring schedule and causal block-skipping statistics
    int skipped_blocks = 0;
    int computed_blocks = 0;
    struct ActivePair {
        int q_rank;
        int kv_rank;
        int num_q_blocks;
    };
    ActivePair step_pairs[P][P];
    int step_pair_count[P] = {0, 0, 0, 0};

    for (int step = 0; step < P; ++step) {
        for (int qr = 0; qr < P; ++qr) {
            // Ring hop: rank qr receives KV shard from rank (qr - step + P) % P
            const int kvr = (qr - step + P) % P;
            if (causal && kvr > qr) {
                skipped_blocks++;
                continue;
            }
            computed_blocks++;
            const int qlen = r_len[qr];
            const int nqb = (qlen + Br - 1) / Br;
            step_pairs[step][step_pair_count[step]++] = {qr, kvr, nqb};
        }
    }

    if (stats_out) {
        stats_out->cp_ranks = P;
        stats_out->total_rank_blocks = P * P;
        stats_out->skipped_rank_blocks = skipped_blocks;
        stats_out->computed_rank_blocks = computed_blocks;
        stats_out->block_skip_ratio = static_cast<double>(skipped_blocks) / static_cast<double>(P * P);
    }

    #pragma omp parallel
    {
        // Execute P=4 explicit ring steps with implicit barrier between ring hops
        for (int step = 0; step < P; ++step) {
            const int npairs = step_pair_count[step];

            // Count total (pair, kv_h, qb) tasks in this ring step
            int pair_task_offset[P + 1];
            pair_task_offset[0] = 0;
            for (int p = 0; p < npairs; ++p) {
                pair_task_offset[p + 1] = pair_task_offset[p] + KVH * step_pairs[step][p].num_q_blocks;
            }
            const int total_tasks = pair_task_offset[npairs];

            #pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < total_tasks; ++task) {
                // Locate (pair_idx, kv_h, qb)
                int p = 0;
                while (p + 1 < npairs && task >= pair_task_offset[p + 1]) ++p;
                const int local_t = task - pair_task_offset[p];
                const int nqb = step_pairs[step][p].num_q_blocks;
                const int kv_h = local_t / nqb;
                const int qb = local_t % nqb;

                const int qr  = step_pairs[step][p].q_rank;
                const int kvr = step_pairs[step][p].kv_rank;

                const int q_base_global = r_start[qr] + qb * Br;
                const int br = std::min(Br, r_end[qr] - q_base_global);
                const int kv_base_global = r_start[kvr];
                const int kv_len = r_len[kvr];
                const bool is_diag = causal && (kvr == qr);

                const float* K_shard = K + (static_cast<size_t>(kv_h) * seq_len + kv_base_global) * HD;
                const float* V_shard = V + (static_cast<size_t>(kv_h) * seq_len + kv_base_global) * HD;

                // Reuse K_shard / V_shard in L2 cache across all query heads in this GQA group
                for (int g = 0; g < group_size; ++g) {
                    const int h = kv_h * group_size + g;

                    if (br == 4 && HD <= 256) {
                        const float* q0 = Q + (static_cast<size_t>(h) * seq_len + q_base_global + 0) * HD;
                        const float* q1 = Q + (static_cast<size_t>(h) * seq_len + q_base_global + 1) * HD;
                        const float* q2 = Q + (static_cast<size_t>(h) * seq_len + q_base_global + 2) * HD;
                        const float* q3 = Q + (static_cast<size_t>(h) * seq_len + q_base_global + 3) * HD;

                        // Local valid key limit inside this KV rank shard
                        const int mk0 = is_diag ? std::min(kv_len - 1, (q_base_global + 0) - kv_base_global) : (kv_len - 1);
                        const int mk1 = is_diag ? std::min(kv_len - 1, (q_base_global + 1) - kv_base_global) : (kv_len - 1);
                        const int mk2 = is_diag ? std::min(kv_len - 1, (q_base_global + 2) - kv_base_global) : (kv_len - 1);
                        const int mk3 = is_diag ? std::min(kv_len - 1, (q_base_global + 3) - kv_base_global) : (kv_len - 1);
                        const int max_k_tile = mk3;

                        alignas(32) float acc0[256] = {0.0f}, acc1[256] = {0.0f};
                        alignas(32) float acc2[256] = {0.0f}, acc3[256] = {0.0f};
                        alignas(32) float s0[Bc], s1[Bc], s2[Bc], s3[Bc];
                        float m0 = -std::numeric_limits<float>::infinity(), l0 = 0.0f;
                        float m1 = -std::numeric_limits<float>::infinity(), l1 = 0.0f;
                        float m2 = -std::numeric_limits<float>::infinity(), l2 = 0.0f;
                        float m3 = -std::numeric_limits<float>::infinity(), l3 = 0.0f;

                        for (int k0 = 0; k0 <= max_k_tile; k0 += Bc) {
                            const int blk_len = std::min(Bc, max_k_tile + 1 - k0);
                            const float* K_blk = K_shard + static_cast<size_t>(k0) * HD;
                            const float* V_blk = V_shard + static_cast<size_t>(k0) * HD;

                            const int vl0 = std::max(0, std::min(blk_len, mk0 + 1 - k0));
                            const int vl1 = std::max(0, std::min(blk_len, mk1 + 1 - k0));
                            const int vl2 = std::max(0, std::min(blk_len, mk2 + 1 - k0));
                            const int vl3 = std::max(0, std::min(blk_len, mk3 + 1 - k0));

                            float bmax0 = -std::numeric_limits<float>::infinity();
                            float bmax1 = -std::numeric_limits<float>::infinity();
                            float bmax2 = -std::numeric_limits<float>::infinity();
                            float bmax3 = -std::numeric_limits<float>::infinity();

                            int j = 0;
                            for (; j + 2 <= blk_len; j += 2) {
                                float d00, d01, d10, d11, d20, d21, d30, d31;
                                dot4q_2k_avx2(
                                    q0, q1, q2, q3,
                                    K_blk + static_cast<size_t>(j) * HD,
                                    K_blk + static_cast<size_t>(j + 1) * HD,
                                    HD,
                                    d00, d01, d10, d11, d20, d21, d30, d31
                                );
                                float v00 = d00 * scale, v01 = d01 * scale;
                                float v10 = d10 * scale, v11 = d11 * scale;
                                float v20 = d20 * scale, v21 = d21 * scale;
                                float v30 = d30 * scale, v31 = d31 * scale;
                                s0[j] = v00; s0[j + 1] = v01;
                                s1[j] = v10; s1[j + 1] = v11;
                                s2[j] = v20; s2[j + 1] = v21;
                                s3[j] = v30; s3[j + 1] = v31;
                                if (j < vl0 && v00 > bmax0) bmax0 = v00;
                                if (j + 1 < vl0 && v01 > bmax0) bmax0 = v01;
                                if (j < vl1 && v10 > bmax1) bmax1 = v10;
                                if (j + 1 < vl1 && v11 > bmax1) bmax1 = v11;
                                if (j < vl2 && v20 > bmax2) bmax2 = v20;
                                if (j + 1 < vl2 && v21 > bmax2) bmax2 = v21;
                                if (j < vl3 && v30 > bmax3) bmax3 = v30;
                                if (j + 1 < vl3 && v31 > bmax3) bmax3 = v31;
                            }
                            for (; j < blk_len; ++j) {
                                float d0, d1, d2, d3;
                                northstar::kernels::v6::dot4q_1k_avx2(
                                    q0, q1, q2, q3, K_blk + static_cast<size_t>(j) * HD, HD,
                                    d0, d1, d2, d3
                                );
                                float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale, v3 = d3 * scale;
                                s0[j] = v0; s1[j] = v1; s2[j] = v2; s3[j] = v3;
                                if (j < vl0 && v0 > bmax0) bmax0 = v0;
                                if (j < vl1 && v1 > bmax1) bmax1 = v1;
                                if (j < vl2 && v2 > bmax2) bmax2 = v2;
                                if (j < vl3 && v3 > bmax3) bmax3 = v3;
                            }

                            northstar::kernels::v6::online_softmax_block_avx2(s0, acc0, m0, l0, bmax0, vl0, blk_len, HD, l0 > 0.0f);
                            northstar::kernels::v6::online_softmax_block_avx2(s1, acc1, m1, l1, bmax1, vl1, blk_len, HD, l1 > 0.0f);
                            northstar::kernels::v6::online_softmax_block_avx2(s2, acc2, m2, l2, bmax2, vl2, blk_len, HD, l2 > 0.0f);
                            northstar::kernels::v6::online_softmax_block_avx2(s3, acc3, m3, l3, bmax3, vl3, blk_len, HD, l3 > 0.0f);

                            northstar::kernels::v6::accum_pv_4q_avx2(acc0, acc1, acc2, acc3, s0, s1, s2, s3, V_blk, blk_len, HD);
                        }

                        // Merge this ring hop's (acc, m, l) into rank qr's persistent (O_r, m_r, l_r)
                        const size_t row_base = static_cast<size_t>(h) * seq_len + q_base_global;
                        merge_ring_hop_avx2(Out + (row_base + 0) * HD, m_state[row_base + 0], l_state[row_base + 0], acc0, m0, l0, HD);
                        merge_ring_hop_avx2(Out + (row_base + 1) * HD, m_state[row_base + 1], l_state[row_base + 1], acc1, m1, l1, HD);
                        merge_ring_hop_avx2(Out + (row_base + 2) * HD, m_state[row_base + 2], l_state[row_base + 2], acc2, m2, l2, HD);
                        merge_ring_hop_avx2(Out + (row_base + 3) * HD, m_state[row_base + 3], l_state[row_base + 3], acc3, m3, l3, HD);
                    } else {
                        // Tail rows or HD > 256 fallback
                        std::vector<float> acc_buf(static_cast<size_t>(HD));
                        alignas(32) float scores[Bc];
                        for (int r = 0; r < br; ++r) {
                            const int qg = q_base_global + r;
                            const float* q_vec = Q + (static_cast<size_t>(h) * seq_len + qg) * HD;
                            const int num_valid_k = (is_diag ? std::min(kv_len - 1, qg - kv_base_global) : (kv_len - 1)) + 1;
                            if (num_valid_k <= 0) continue;

                            float* acc = acc_buf.data();
                            std::memset(acc, 0, static_cast<size_t>(HD) * sizeof(float));
                            float m_hop = -std::numeric_limits<float>::infinity();
                            float l_hop = 0.0f;

                            for (int k0 = 0; k0 < num_valid_k; k0 += Bc) {
                                const int blk_len = std::min(Bc, num_valid_k - k0);
                                const float* K_blk = K_shard + static_cast<size_t>(k0) * HD;
                                const float* V_blk = V_shard + static_cast<size_t>(k0) * HD;
                                float bmax = -std::numeric_limits<float>::infinity();
                                for (int j = 0; j < blk_len; ++j) {
                                    float s = northstar::kernels::v6::dot_avx2(q_vec, K_blk + static_cast<size_t>(j) * HD, HD) * scale;
                                    scores[j] = s;
                                    if (s > bmax) bmax = s;
                                }
                                northstar::kernels::v6::online_softmax_block_avx2(scores, acc, m_hop, l_hop, bmax, blk_len, blk_len, HD, l_hop > 0.0f);
                                northstar::kernels::v6::accum_pv_avx2(acc, scores, V_blk, blk_len, HD);
                            }

                            const size_t row_idx = static_cast<size_t>(h) * seq_len + qg;
                            merge_ring_hop_avx2(Out + row_idx * HD, m_state[row_idx], l_state[row_idx], acc, m_hop, l_hop, HD);
                        }
                    }
                }
            }
        }

        // Final normalization across all ranks: Out_r = O_r / l_r
        #pragma omp for schedule(static)
        for (size_t row = 0; row < total_q_rows; ++row) {
            float* o_vec = Out + row * HD;
            const float inv_l = 1.0f / l_state[row];
            const __m256 vinv = _mm256_set1_ps(inv_l);
            int d = 0;
            for (; d + 8 <= HD; d += 8) {
                _mm256_storeu_ps(o_vec + d, _mm256_mul_ps(_mm256_loadu_ps(o_vec + d), vinv));
            }
            for (; d < HD; ++d) {
                o_vec[d] *= inv_l;
            }
        }
    }
}

// Helper: compute block softmax weights in FP32 and update FP64 running (m_old, l_old),
// returning the exact FP64 rescaling factor alpha_d = exp(m_old - m_new) for FP64 rank accumulators.
inline double online_softmax_weights_f64state_avx2(
    float* __restrict scores,
    double& m_old,
    double& l_old,
    float block_max,
    int valid_len,
    int blk_len,
    bool has_prev
) {
    if (valid_len <= 0) {
        for (int j = 0; j < blk_len; ++j) scores[j] = 0.0f;
        return 1.0;
    }
    const double m_new = std::max(m_old, static_cast<double>(block_max));
    double alpha_d = 1.0;
    if (has_prev) {
        alpha_d = std::exp(m_old - m_new);
        l_old *= alpha_d;
    }
    const float m_new_f = static_cast<float>(m_new);
    const __m256 vm = _mm256_set1_ps(m_new_f);
    __m256 vsum = _mm256_setzero_ps();
    int jb = 0;
    for (; jb + 8 <= valid_len; jb += 8) {
        __m256 sv = _mm256_loadu_ps(scores + jb);
        __m256 ev = northstar::kernels::v6::avx2_exp_softmax_ps(_mm256_sub_ps(sv, vm));
        _mm256_storeu_ps(scores + jb, ev);
        vsum = _mm256_add_ps(vsum, ev);
    }
    double block_sum = static_cast<double>(northstar::kernels::v1::hsum256_ps(vsum));
    for (; jb < valid_len; ++jb) {
        const double e = std::exp(static_cast<double>(scores[jb]) - m_new);
        scores[jb] = static_cast<float>(e);
        block_sum += e;
    }
    for (int j = valid_len; j < blk_len; ++j) scores[j] = 0.0f;
    m_old = m_new;
    l_old += block_sum;
    return alpha_d;
}

// Rescale FP64 rank accumulator by alpha_d and add FP32 Bc-tile result:
//   acc64[d] = acc64[d] * alpha_d + (double)blk_acc[d]
// Runs once per Bc=32 tokens (~1 AVX2 op per KV token -> 0% bandwidth overhead).
inline void merge_blk_to_f64_avx2(
    double* __restrict acc64,
    const float* __restrict blk_acc,
    double alpha_d,
    int HD,
    bool has_prev
) {
    int d = 0;
    if (has_prev) {
        const __m256d valpha = _mm256_set1_pd(alpha_d);
        for (; d + 4 <= HD; d += 4) {
            __m256d cur = _mm256_loadu_pd(acc64 + d);
            __m256d add = _mm256_cvtps_pd(_mm_loadu_ps(blk_acc + d));
            _mm256_storeu_pd(acc64 + d, _mm256_fmadd_pd(cur, valpha, add));
        }
        for (; d < HD; ++d) {
            acc64[d] = acc64[d] * alpha_d + static_cast<double>(blk_acc[d]);
        }
    } else {
        for (; d + 4 <= HD; d += 4) {
            _mm256_storeu_pd(acc64 + d, _mm256_cvtps_pd(_mm_loadu_ps(blk_acc + d)));
        }
        for (; d < HD; ++d) {
            acc64[d] = static_cast<double>(blk_acc[d]);
        }
    }
}

// ============================================================================
// Kernel 2: 65,536-Token Split-KV FlashDecoding (CP=4 Decode)
// ============================================================================
// Shards the KV cache (up to 64K+ tokens) across P=4 ranks (seq_kv / 4 tokens
// per rank), runs parallel per-rank AVX2 FlashAttention producing (O_r, LSE_r)
// across all 4 CPU cores with fused GQA K/V reuse, then merges all 4 ranks
// with exact log-sum-exp (LSE) rescaling.
inline void flash_decoding_cp4_64k_decode_avx2_omp(
    int seq_kv, int H, int KVH, int HD,
    const float* __restrict Q,
    const float* __restrict K,
    const float* __restrict V,
    float* __restrict Out
) {
    const int group_size = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    constexpr int P = CP_WORLD_SIZE;
    constexpr int Bc = DECODE_BC;

    // KV shard boundaries across P=4 ranks
    int kv_start[P], kv_end[P];
    for (int r = 0; r < P; ++r) {
        kv_start[r] = (r * seq_kv) / P;
        kv_end[r]   = ((r + 1) * seq_kv) / P;
    }

    // Per-rank partial outputs O_partial[P, H, HD] and exact FP64 log-sum-exp LSE[P, H]
    // For H=24, HD=128, P=4: O_partial is 96 KB and LSE is 768 bytes (fits in L2!).
    std::vector<double> O_partial(static_cast<size_t>(P) * H * HD, 0.0);
    std::vector<double> LSE(static_cast<size_t>(P) * H, -std::numeric_limits<double>::infinity());

    #pragma omp parallel
    {
        // ---------------------------------------------------------------------
        // Phase 1: Parallel Per-Rank Split-KV FlashAttention -> (O_r, LSE_r)
        // ---------------------------------------------------------------------
        if (group_size == 3 && HD <= 256) {
            #pragma omp for collapse(2) schedule(static)
            for (int kv_h = 0; kv_h < KVH; ++kv_h) {
                for (int r = 0; r < P; ++r) {
                    const int k_beg = kv_start[r];
                    const int k_len = kv_end[r] - k_beg;
                    if (k_len <= 0) continue;

                    const float* K_shard = K + (static_cast<size_t>(kv_h) * seq_kv + k_beg) * HD;
                    const float* V_shard = V + (static_cast<size_t>(kv_h) * seq_kv + k_beg) * HD;

                    const int h0 = kv_h * 3;
                    const float* q0 = Q + static_cast<size_t>(h0 + 0) * HD;
                    const float* q1 = Q + static_cast<size_t>(h0 + 1) * HD;
                    const float* q2 = Q + static_cast<size_t>(h0 + 2) * HD;

                    alignas(32) double acc64_0[256] = {0.0};
                    alignas(32) double acc64_1[256] = {0.0};
                    alignas(32) double acc64_2[256] = {0.0};
                    alignas(32) float blk0[256], blk1[256], blk2[256];
                    alignas(32) float s0[Bc], s1[Bc], s2[Bc];
                    double m0 = -std::numeric_limits<double>::infinity(), l0 = 0.0;
                    double m1 = -std::numeric_limits<double>::infinity(), l1 = 0.0;
                    double m2 = -std::numeric_limits<double>::infinity(), l2 = 0.0;

                    for (int k0 = 0; k0 < k_len; k0 += Bc) {
                        const int blk_len = std::min(Bc, k_len - k0);
                        const float* K_blk = K_shard + static_cast<size_t>(k0) * HD;
                        const float* V_blk = V_shard + static_cast<size_t>(k0) * HD;

                        float bmax0 = -std::numeric_limits<float>::infinity();
                        float bmax1 = -std::numeric_limits<float>::infinity();
                        float bmax2 = -std::numeric_limits<float>::infinity();

                        int j = 0;
                        for (; j + 2 <= blk_len; j += 2) {
                            if (j + 4 < blk_len) {
                                _mm_prefetch(reinterpret_cast<const char*>(K_blk + static_cast<size_t>(j + 4) * HD), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(K_blk + static_cast<size_t>(j + 4) * HD + 64), _MM_HINT_T0);
                            }
                            float d00, d01, d10, d11, d20, d21;
                            dot3q_2k_avx2(
                                q0, q1, q2,
                                K_blk + static_cast<size_t>(j) * HD,
                                K_blk + static_cast<size_t>(j + 1) * HD,
                                HD,
                                d00, d01, d10, d11, d20, d21
                            );
                            float v00 = d00 * scale, v01 = d01 * scale;
                            float v10 = d10 * scale, v11 = d11 * scale;
                            float v20 = d20 * scale, v21 = d21 * scale;
                            s0[j] = v00; s0[j + 1] = v01;
                            s1[j] = v10; s1[j + 1] = v11;
                            s2[j] = v20; s2[j + 1] = v21;
                            if (v00 > bmax0) bmax0 = v00;
                            if (v01 > bmax0) bmax0 = v01;
                            if (v10 > bmax1) bmax1 = v10;
                            if (v11 > bmax1) bmax1 = v11;
                            if (v20 > bmax2) bmax2 = v20;
                            if (v21 > bmax2) bmax2 = v21;
                        }
                        for (; j < blk_len; ++j) {
                            float d0, d1, d2;
                            northstar::kernels::v6::dot3q_1k_avx2(
                                q0, q1, q2, K_blk + static_cast<size_t>(j) * HD, HD, d0, d1, d2
                            );
                            float v0 = d0 * scale, v1 = d1 * scale, v2 = d2 * scale;
                            s0[j] = v0; s1[j] = v1; s2[j] = v2;
                            if (v0 > bmax0) bmax0 = v0;
                            if (v1 > bmax1) bmax1 = v1;
                            if (v2 > bmax2) bmax2 = v2;
                        }

                        const bool has_prev = (k0 > 0);
                        const double a0 = online_softmax_weights_f64state_avx2(s0, m0, l0, bmax0, blk_len, blk_len, has_prev);
                        const double a1 = online_softmax_weights_f64state_avx2(s1, m1, l1, bmax1, blk_len, blk_len, has_prev);
                        const double a2 = online_softmax_weights_f64state_avx2(s2, m2, l2, bmax2, blk_len, blk_len, has_prev);

                        std::memset(blk0, 0, static_cast<size_t>(HD) * sizeof(float));
                        std::memset(blk1, 0, static_cast<size_t>(HD) * sizeof(float));
                        std::memset(blk2, 0, static_cast<size_t>(HD) * sizeof(float));
                        northstar::kernels::v6::accum_pv_3q_avx2(blk0, blk1, blk2, s0, s1, s2, V_blk, blk_len, HD);

                        merge_blk_to_f64_avx2(acc64_0, blk0, a0, HD, has_prev);
                        merge_blk_to_f64_avx2(acc64_1, blk1, a1, HD, has_prev);
                        merge_blk_to_f64_avx2(acc64_2, blk2, a2, HD, has_prev);
                    }

                    // Store normalized FP64 partial output O_r and exact FP64 LSE_r = m_r + log(l_r)
                    const double* accs[3] = {acc64_0, acc64_1, acc64_2};
                    const double ms[3] = {m0, m1, m2};
                    const double ls[3] = {l0, l1, l2};
                    for (int g = 0; g < 3; ++g) {
                        const int h = h0 + g;
                        double* op = O_partial.data() + (static_cast<size_t>(r) * H + h) * HD;
                        const double inv_l = 1.0 / ls[g];
                        const __m256d vinv = _mm256_set1_pd(inv_l);
                        int d = 0;
                        for (; d + 4 <= HD; d += 4) {
                            _mm256_storeu_pd(op + d, _mm256_mul_pd(_mm256_loadu_pd(accs[g] + d), vinv));
                        }
                        for (; d < HD; ++d) op[d] = accs[g][d] * inv_l;
                        LSE[static_cast<size_t>(r) * H + h] = ms[g] + std::log(ls[g]);
                    }
                }
            }
        } else {
            // Generic fallback for arbitrary group_size or HD > 256
            std::vector<double> acc64_buf(static_cast<size_t>(HD));
            std::vector<float> blk_buf(static_cast<size_t>(HD));
            alignas(32) float scores[Bc];

            #pragma omp for collapse(2) schedule(static)
            for (int h = 0; h < H; ++h) {
                for (int r = 0; r < P; ++r) {
                    const int k_beg = kv_start[r];
                    const int k_len = kv_end[r] - k_beg;
                    if (k_len <= 0) continue;

                    const int kv_h = h / group_size;
                    const float* q_vec = Q + static_cast<size_t>(h) * HD;
                    const float* K_shard = K + (static_cast<size_t>(kv_h) * seq_kv + k_beg) * HD;
                    const float* V_shard = V + (static_cast<size_t>(kv_h) * seq_kv + k_beg) * HD;

                    double* acc64 = acc64_buf.data();
                    float* blk = blk_buf.data();
                    std::memset(acc64, 0, static_cast<size_t>(HD) * sizeof(double));
                    double m_r = -std::numeric_limits<double>::infinity();
                    double l_r = 0.0;

                    for (int k0 = 0; k0 < k_len; k0 += Bc) {
                        const int blk_len = std::min(Bc, k_len - k0);
                        const float* K_blk = K_shard + static_cast<size_t>(k0) * HD;
                        const float* V_blk = V_shard + static_cast<size_t>(k0) * HD;
                        float bmax = -std::numeric_limits<float>::infinity();
                        for (int j = 0; j < blk_len; ++j) {
                            float s = northstar::kernels::v6::dot_avx2(q_vec, K_blk + static_cast<size_t>(j) * HD, HD) * scale;
                            scores[j] = s;
                            if (s > bmax) bmax = s;
                        }
                        const bool has_prev = (k0 > 0);
                        const double alpha_d = online_softmax_weights_f64state_avx2(scores, m_r, l_r, bmax, blk_len, blk_len, has_prev);
                        std::memset(blk, 0, static_cast<size_t>(HD) * sizeof(float));
                        northstar::kernels::v6::accum_pv_avx2(blk, scores, V_blk, blk_len, HD);
                        merge_blk_to_f64_avx2(acc64, blk, alpha_d, HD, has_prev);
                    }

                    double* op = O_partial.data() + (static_cast<size_t>(r) * H + h) * HD;
                    const double inv_l = 1.0 / l_r;
                    for (int d = 0; d < HD; ++d) op[d] = acc64[d] * inv_l;
                    LSE[static_cast<size_t>(r) * H + h] = m_r + std::log(l_r);
                }
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2: Exact Log-Sum-Exp (LSE) Reduction Across All P=4 Ranks
        // ---------------------------------------------------------------------
        #pragma omp for schedule(static)
        for (int h = 0; h < H; ++h) {
            double lse_vals[P];
            double lse_max = -std::numeric_limits<double>::infinity();
            for (int r = 0; r < P; ++r) {
                lse_vals[r] = LSE[static_cast<size_t>(r) * H + h];
                if (lse_vals[r] > lse_max) lse_max = lse_vals[r];
            }

            double wd[P];
            double w_sum = 0.0;
            for (int r = 0; r < P; ++r) {
                wd[r] = std::isfinite(lse_vals[r]) ? std::exp(lse_vals[r] - lse_max) : 0.0;
                w_sum += wd[r];
            }
            const double inv_wsum = 1.0 / w_sum;
            for (int r = 0; r < P; ++r) wd[r] *= inv_wsum;

            const double* op0 = O_partial.data() + (static_cast<size_t>(0) * H + h) * HD;
            const double* op1 = O_partial.data() + (static_cast<size_t>(1) * H + h) * HD;
            const double* op2 = O_partial.data() + (static_cast<size_t>(2) * H + h) * HD;
            const double* op3 = O_partial.data() + (static_cast<size_t>(3) * H + h) * HD;
            float* o_out = Out + static_cast<size_t>(h) * HD;

            const __m256d vw0 = _mm256_set1_pd(wd[0]);
            const __m256d vw1 = _mm256_set1_pd(wd[1]);
            const __m256d vw2 = _mm256_set1_pd(wd[2]);
            const __m256d vw3 = _mm256_set1_pd(wd[3]);

            int d = 0;
            for (; d + 4 <= HD; d += 4) {
                __m256d acc = _mm256_mul_pd(vw0, _mm256_loadu_pd(op0 + d));
                acc = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(op1 + d), acc);
                acc = _mm256_fmadd_pd(vw2, _mm256_loadu_pd(op2 + d), acc);
                acc = _mm256_fmadd_pd(vw3, _mm256_loadu_pd(op3 + d), acc);
                _mm_storeu_ps(o_out + d, _mm256_cvtpd_ps(acc));
            }
            for (; d < HD; ++d) {
                o_out[d] = static_cast<float>(wd[0] * op0[d] + wd[1] * op1[d] + wd[2] * op2[d] + wd[3] * op3[d]);
            }
        }
    }
}

} // namespace northstar::kernels::v33
