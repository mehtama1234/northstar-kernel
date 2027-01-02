#pragma once
// Frozen FP64 Reference Oracle for NorthStar-Kernel v24.0.0:
//   1. v59: Chunked Gated Linear Attention (GLA / RetNet)
//           Exact FP64 sequential recurrence:
//             S_t = diag(g_t) * S_{t-1} + k_t * v_t^T
//             o_t = q_t^T * S_t
//   2. v60: Paged INT4 Group-32 KV-Cache GQA Decode
//           Compact paged KV blocks (block_size=16, symmetric INT4 [-7..+7],
//           per-group-32 FP32 scale -> 6.4x RAM compression vs FP32 for HD=64/128)
//           with indirect block_table lookup and exact FP64 softmax + V accumulation.
//
// FROZEN CONTRACT: SHA-256 locked in oracle/ORACLE_V24.sha256.
// Never modify this file after freezing without re-auditing all downstream kernels.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace northstar::oracle::v24 {

// ============================================================================
// 1. Exact FP64 Sequential Recurrence Reference: Gated Linear Attention (GLA)
//    Layouts (head-major, row-major):
//      Q:       [H, L, D_k]
//      K:       [H, L, D_k]
//      V:       [H, L, D_v]
//      G:       [H, L, D_k]   (per-token, per-key-dim decay gate g_{t,k} in [0, 1])
//      S_init:  [H, D_k, D_v] (optional initial state; nullptr -> 0)
//      O:       [H, L, D_v]   (output sequence)
//      S_final: [H, D_k, D_v] (optional final state; nullptr -> ignored)
// ============================================================================
inline void ref_gla_fp64(
    int H, int L, int D_k, int D_v,
    const float* Q,
    const float* K,
    const float* V,
    const float* G,
    const float* S_init,
    float* O,
    float* S_final
) {
    if (H <= 0 || L <= 0 || D_k <= 0 || D_v <= 0 || !Q || !K || !V || !G || !O) {
        return;
    }

    const size_t qk_head_stride = static_cast<size_t>(L) * D_k;
    const size_t v_head_stride  = static_cast<size_t>(L) * D_v;
    const size_t s_head_stride  = static_cast<size_t>(D_k) * D_v;

    std::vector<double> state(s_head_stride, 0.0);
    std::vector<double> o_acc(static_cast<size_t>(D_v), 0.0);

    for (int h = 0; h < H; ++h) {
        if (S_init) {
            const float* si = S_init + static_cast<size_t>(h) * s_head_stride;
            for (size_t i = 0; i < s_head_stride; ++i) {
                state[i] = static_cast<double>(si[i]);
            }
        } else {
            std::fill(state.begin(), state.end(), 0.0);
        }

        const float* q_h = Q + static_cast<size_t>(h) * qk_head_stride;
        const float* k_h = K + static_cast<size_t>(h) * qk_head_stride;
        const float* g_h = G + static_cast<size_t>(h) * qk_head_stride;
        const float* v_h = V + static_cast<size_t>(h) * v_head_stride;
        float* o_h       = O + static_cast<size_t>(h) * v_head_stride;

        for (int t = 0; t < L; ++t) {
            const float* q_t = q_h + static_cast<size_t>(t) * D_k;
            const float* k_t = k_h + static_cast<size_t>(t) * D_k;
            const float* g_t = g_h + static_cast<size_t>(t) * D_k;
            const float* v_t = v_h + static_cast<size_t>(t) * D_v;
            float* o_t       = o_h + static_cast<size_t>(t) * D_v;

            std::fill(o_acc.begin(), o_acc.end(), 0.0);

            for (int k = 0; k < D_k; ++k) {
                const double g_tk = static_cast<double>(g_t[k]);
                const double k_tk = static_cast<double>(k_t[k]);
                const double q_tk = static_cast<double>(q_t[k]);
                double* s_row = state.data() + static_cast<size_t>(k) * D_v;
                for (int v = 0; v < D_v; ++v) {
                    const double s_new = g_tk * s_row[v] + k_tk * static_cast<double>(v_t[v]);
                    s_row[v] = s_new;
                    o_acc[static_cast<size_t>(v)] += q_tk * s_new;
                }
            }

            for (int v = 0; v < D_v; ++v) {
                o_t[v] = static_cast<float>(o_acc[static_cast<size_t>(v)]);
            }
        }

        if (S_final) {
            float* sf = S_final + static_cast<size_t>(h) * s_head_stride;
            for (size_t i = 0; i < s_head_stride; ++i) {
                sf[i] = static_cast<float>(state[i]);
            }
        }
    }
}

// ============================================================================
// Naive scalar FP32 sequential GLA recurrence baseline for v59
// (auto-vectorization disabled for an honest scalar sequential baseline)
// ============================================================================
__attribute__((optimize("no-tree-vectorize")))
inline void ref_gla_scalar_fp32(
    int H, int L, int D_k, int D_v,
    const float* Q,
    const float* K,
    const float* V,
    const float* G,
    const float* S_init,
    float* O,
    float* S_final
) {
    if (H <= 0 || L <= 0 || D_k <= 0 || D_v <= 0 || !Q || !K || !V || !G || !O) {
        return;
    }

    const size_t qk_head_stride = static_cast<size_t>(L) * D_k;
    const size_t v_head_stride  = static_cast<size_t>(L) * D_v;
    const size_t s_head_stride  = static_cast<size_t>(D_k) * D_v;

    std::vector<float> state(s_head_stride, 0.0f);

    for (int h = 0; h < H; ++h) {
        if (S_init) {
            std::memcpy(state.data(), S_init + static_cast<size_t>(h) * s_head_stride,
                        s_head_stride * sizeof(float));
        } else {
            std::fill(state.begin(), state.end(), 0.0f);
        }

        const float* q_h = Q + static_cast<size_t>(h) * qk_head_stride;
        const float* k_h = K + static_cast<size_t>(h) * qk_head_stride;
        const float* g_h = G + static_cast<size_t>(h) * qk_head_stride;
        const float* v_h = V + static_cast<size_t>(h) * v_head_stride;
        float* o_h       = O + static_cast<size_t>(h) * v_head_stride;

        for (int t = 0; t < L; ++t) {
            const float* q_t = q_h + static_cast<size_t>(t) * D_k;
            const float* k_t = k_h + static_cast<size_t>(t) * D_k;
            const float* g_t = g_h + static_cast<size_t>(t) * D_k;
            const float* v_t = v_h + static_cast<size_t>(t) * D_v;
            float* o_t       = o_h + static_cast<size_t>(t) * D_v;

            for (int v = 0; v < D_v; ++v) {
                o_t[v] = 0.0f;
            }

            for (int k = 0; k < D_k; ++k) {
                const float g_tk = g_t[k];
                const float k_tk = k_t[k];
                const float q_tk = q_t[k];
                float* s_row = state.data() + static_cast<size_t>(k) * D_v;
                for (int v = 0; v < D_v; ++v) {
                    const float s_new = g_tk * s_row[v] + k_tk * v_t[v];
                    s_row[v] = s_new;
                    o_t[v] += q_tk * s_new;
                }
            }
        }

        if (S_final) {
            std::memcpy(S_final + static_cast<size_t>(h) * s_head_stride, state.data(),
                        s_head_stride * sizeof(float));
        }
    }
}

// ============================================================================
// 2. Paged INT4 Group-32 KV-Cache Format & Exact FP64 GQA Decode Oracle (v60)
//
//    Physical KV Pool Layout:
//      PAGED_KV4_BLOCK_SIZE = 16 tokens per block
//      PAGED_KV4_GROUP_SIZE = 32 elements per symmetric INT4 quantization group
//      num_groups   = (HD + 31) / 32
//      packed_bytes = num_groups * 16  (2 nibbles/byte, split-half per group-32)
//        For group g (base = g * 32), byte b in [0..15]:
//          low  nibble (byte & 0x0F): (q[base + b]      + 8)  for q in [-7..+7]
//          high nibble (byte >> 4):   (q[base + 16 + b] + 8)  for q in [-7..+7]
//        Unused tail lanes (index >= HD) store biased 8 (q == 0).
//
//      K_blocks_q4, V_blocks_q4: [num_blocks, KVH, 16, packed_bytes] uint8_t
//      K_scales,    V_scales:    [num_blocks, KVH, 16, num_groups]   float
//      block_table:              [num_logical_blocks]                 int32_t
//        where num_logical_blocks = (L_kv + 15) / 16
// ============================================================================
static constexpr int PAGED_KV4_BLOCK_SIZE = 16;
static constexpr int PAGED_KV4_GROUP_SIZE = 32;

inline int paged_kv4_num_groups(int HD) {
    return (HD + PAGED_KV4_GROUP_SIZE - 1) / PAGED_KV4_GROUP_SIZE;
}

inline int paged_kv4_packed_bytes(int HD) {
    return paged_kv4_num_groups(HD) * (PAGED_KV4_GROUP_SIZE / 2);
}

inline void pack_kv4_g32_vec(
    int HD,
    const float* src,
    uint8_t* dst_q4,
    float* dst_scales
) {
    if (HD <= 0 || !src || !dst_q4 || !dst_scales) {
        return;
    }
    const int ng = paged_kv4_num_groups(HD);
    for (int g = 0; g < ng; ++g) {
        const int base = g * PAGED_KV4_GROUP_SIZE;
        const int glen = std::min(PAGED_KV4_GROUP_SIZE, HD - base);
        float amax = 0.0f;
        for (int i = 0; i < glen; ++i) {
            const float a = std::fabs(src[base + i]);
            if (a > amax) amax = a;
        }
        const float scale = amax / 7.0f;
        const float inv_scale = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        dst_scales[g] = scale;

        int8_t q[PAGED_KV4_GROUP_SIZE];
        for (int i = 0; i < PAGED_KV4_GROUP_SIZE; ++i) {
            if (i < glen) {
                int qi = static_cast<int>(std::lround(src[base + i] * inv_scale));
                q[i] = static_cast<int8_t>(std::clamp(qi, -7, 7));
            } else {
                q[i] = 0;
            }
        }

        uint8_t* out = dst_q4 + static_cast<size_t>(g) * 16;
        for (int b = 0; b < 16; ++b) {
            const uint8_t lo = static_cast<uint8_t>(q[b] + 8) & 0x0Fu;
            const uint8_t hi = static_cast<uint8_t>(q[16 + b] + 8) & 0x0Fu;
            out[b] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline void pack_paged_kv4_cache(
    int KVH, int L_kv, int HD, int num_blocks,
    const int32_t* block_table,
    const float* K_fp32,
    const float* V_fp32,
    uint8_t* K_blocks_q4,
    float* K_scales,
    uint8_t* V_blocks_q4,
    float* V_scales
) {
    if (KVH <= 0 || L_kv <= 0 || HD <= 0 || num_blocks <= 0 ||
        !block_table || !K_fp32 || !V_fp32 ||
        !K_blocks_q4 || !K_scales || !V_blocks_q4 || !V_scales) {
        return;
    }
    const int ng = paged_kv4_num_groups(HD);
    const int pb_bytes = paged_kv4_packed_bytes(HD);
    const size_t q4_block_stride = static_cast<size_t>(KVH) * PAGED_KV4_BLOCK_SIZE * pb_bytes;
    const size_t sc_block_stride = static_cast<size_t>(KVH) * PAGED_KV4_BLOCK_SIZE * ng;
    const size_t q4_head_stride  = static_cast<size_t>(PAGED_KV4_BLOCK_SIZE) * pb_bytes;
    const size_t sc_head_stride  = static_cast<size_t>(PAGED_KV4_BLOCK_SIZE) * ng;

    for (int t = 0; t < L_kv; ++t) {
        const int lb = t / PAGED_KV4_BLOCK_SIZE;
        const int slot = t % PAGED_KV4_BLOCK_SIZE;
        const int pb = block_table[lb];
        if (pb < 0 || pb >= num_blocks) continue;

        for (int kvh = 0; kvh < KVH; ++kvh) {
            const float* k_src = K_fp32 + (static_cast<size_t>(kvh) * L_kv + t) * HD;
            const float* v_src = V_fp32 + (static_cast<size_t>(kvh) * L_kv + t) * HD;

            uint8_t* k_dst = K_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                         + static_cast<size_t>(kvh) * q4_head_stride
                                         + static_cast<size_t>(slot) * pb_bytes;
            float* ks_dst  = K_scales    + static_cast<size_t>(pb) * sc_block_stride
                                         + static_cast<size_t>(kvh) * sc_head_stride
                                         + static_cast<size_t>(slot) * ng;

            uint8_t* v_dst = V_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                         + static_cast<size_t>(kvh) * q4_head_stride
                                         + static_cast<size_t>(slot) * pb_bytes;
            float* vs_dst  = V_scales    + static_cast<size_t>(pb) * sc_block_stride
                                         + static_cast<size_t>(kvh) * sc_head_stride
                                         + static_cast<size_t>(slot) * ng;

            pack_kv4_g32_vec(HD, k_src, k_dst, ks_dst);
            pack_kv4_g32_vec(HD, v_src, v_dst, vs_dst);
        }
    }
}

inline void ref_paged_kv4_decode_gqa_fp64(
    int H, int KVH, int L_kv, int HD, int num_blocks,
    const int32_t* block_table,
    const float* Q,
    const uint8_t* K_blocks_q4,
    const float* K_scales,
    const uint8_t* V_blocks_q4,
    const float* V_scales,
    float* O
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv <= 0 || HD <= 0 || num_blocks <= 0 ||
        !block_table || !Q || !K_blocks_q4 || !K_scales || !V_blocks_q4 || !V_scales || !O) {
        return;
    }

    const int group_ratio = H / KVH;
    const int ng = paged_kv4_num_groups(HD);
    const int pb_bytes = paged_kv4_packed_bytes(HD);
    const size_t q4_block_stride = static_cast<size_t>(KVH) * PAGED_KV4_BLOCK_SIZE * pb_bytes;
    const size_t sc_block_stride = static_cast<size_t>(KVH) * PAGED_KV4_BLOCK_SIZE * ng;
    const size_t q4_head_stride  = static_cast<size_t>(PAGED_KV4_BLOCK_SIZE) * pb_bytes;
    const size_t sc_head_stride  = static_cast<size_t>(PAGED_KV4_BLOCK_SIZE) * ng;
    const double inv_sqrt_hd = 1.0 / std::sqrt(static_cast<double>(HD));

    std::vector<double> scores(static_cast<size_t>(L_kv), 0.0);
    std::vector<double> weights(static_cast<size_t>(L_kv), 0.0);
    std::vector<double> o_acc(static_cast<size_t>(HD), 0.0);

    for (int h = 0; h < H; ++h) {
        const int kvh = h / group_ratio;
        const float* q_h = Q + static_cast<size_t>(h) * HD;
        float* o_h = O + static_cast<size_t>(h) * HD;

        double max_score = -std::numeric_limits<double>::infinity();
        for (int t = 0; t < L_kv; ++t) {
            const int lb = t / PAGED_KV4_BLOCK_SIZE;
            const int slot = t % PAGED_KV4_BLOCK_SIZE;
            const int pb = block_table[lb];
            const uint8_t* k_q4 = K_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                              + static_cast<size_t>(kvh) * q4_head_stride
                                              + static_cast<size_t>(slot) * pb_bytes;
            const float* k_sc   = K_scales    + static_cast<size_t>(pb) * sc_block_stride
                                              + static_cast<size_t>(kvh) * sc_head_stride
                                              + static_cast<size_t>(slot) * ng;

            double dot = 0.0;
            for (int g = 0; g < ng; ++g) {
                const int base = g * PAGED_KV4_GROUP_SIZE;
                const int glen = std::min(PAGED_KV4_GROUP_SIZE, HD - base);
                const uint8_t* gb = k_q4 + static_cast<size_t>(g) * 16;
                const double sc = static_cast<double>(k_sc[g]);
                double g_dot = 0.0;
                for (int i = 0; i < glen; ++i) {
                    const int q_val = (i < 16)
                        ? (static_cast<int>(gb[i] & 0x0Fu) - 8)
                        : (static_cast<int>((gb[i - 16] >> 4) & 0x0Fu) - 8);
                    g_dot += static_cast<double>(q_h[base + i]) * static_cast<double>(q_val);
                }
                dot += g_dot * sc;
            }
            const double s = dot * inv_sqrt_hd;
            scores[static_cast<size_t>(t)] = s;
            if (s > max_score) max_score = s;
        }

        double sum_w = 0.0;
        for (int t = 0; t < L_kv; ++t) {
            const double w = std::exp(scores[static_cast<size_t>(t)] - max_score);
            weights[static_cast<size_t>(t)] = w;
            sum_w += w;
        }
        const double inv_sum_w = 1.0 / sum_w;

        std::fill(o_acc.begin(), o_acc.end(), 0.0);
        for (int t = 0; t < L_kv; ++t) {
            const double p = weights[static_cast<size_t>(t)] * inv_sum_w;
            const int lb = t / PAGED_KV4_BLOCK_SIZE;
            const int slot = t % PAGED_KV4_BLOCK_SIZE;
            const int pb = block_table[lb];
            const uint8_t* v_q4 = V_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                              + static_cast<size_t>(kvh) * q4_head_stride
                                              + static_cast<size_t>(slot) * pb_bytes;
            const float* v_sc   = V_scales    + static_cast<size_t>(pb) * sc_block_stride
                                              + static_cast<size_t>(kvh) * sc_head_stride
                                              + static_cast<size_t>(slot) * ng;

            for (int g = 0; g < ng; ++g) {
                const int base = g * PAGED_KV4_GROUP_SIZE;
                const int glen = std::min(PAGED_KV4_GROUP_SIZE, HD - base);
                const uint8_t* gb = v_q4 + static_cast<size_t>(g) * 16;
                const double ps = p * static_cast<double>(v_sc[g]);
                for (int i = 0; i < glen; ++i) {
                    const int q_val = (i < 16)
                        ? (static_cast<int>(gb[i] & 0x0Fu) - 8)
                        : (static_cast<int>((gb[i - 16] >> 4) & 0x0Fu) - 8);
                    o_acc[static_cast<size_t>(base + i)] += ps * static_cast<double>(q_val);
                }
            }
        }

        for (int d = 0; d < HD; ++d) {
            o_h[d] = static_cast<float>(o_acc[static_cast<size_t>(d)]);
        }
    }
}

// ============================================================================
// Naive scalar FP32 paged INT4 decode baseline for v60
// (auto-vectorization disabled for an honest scalar paged decode baseline)
// ============================================================================
__attribute__((optimize("no-tree-vectorize")))
inline void ref_paged_kv4_decode_gqa_scalar_fp32(
    int H, int KVH, int L_kv, int HD, int num_blocks,
    const int32_t* block_table,
    const float* Q,
    const uint8_t* K_blocks_q4,
    const float* K_scales,
    const uint8_t* V_blocks_q4,
    const float* V_scales,
    float* O
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv <= 0 || HD <= 0 || num_blocks <= 0 ||
        !block_table || !Q || !K_blocks_q4 || !K_scales || !V_blocks_q4 || !V_scales || !O) {
        return;
    }

    const int group_ratio = H / KVH;
    const int ng = paged_kv4_num_groups(HD);
    const int pb_bytes = paged_kv4_packed_bytes(HD);
    const size_t q4_block_stride = static_cast<size_t>(KVH) * PAGED_KV4_BLOCK_SIZE * pb_bytes;
    const size_t sc_block_stride = static_cast<size_t>(KVH) * PAGED_KV4_BLOCK_SIZE * ng;
    const size_t q4_head_stride  = static_cast<size_t>(PAGED_KV4_BLOCK_SIZE) * pb_bytes;
    const size_t sc_head_stride  = static_cast<size_t>(PAGED_KV4_BLOCK_SIZE) * ng;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> scores(static_cast<size_t>(L_kv), 0.0f);

    for (int h = 0; h < H; ++h) {
        const int kvh = h / group_ratio;
        const float* q_h = Q + static_cast<size_t>(h) * HD;
        float* o_h = O + static_cast<size_t>(h) * HD;

        float max_score = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < L_kv; ++t) {
            const int lb = t / PAGED_KV4_BLOCK_SIZE;
            const int slot = t % PAGED_KV4_BLOCK_SIZE;
            const int pb = block_table[lb];
            const uint8_t* k_q4 = K_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                              + static_cast<size_t>(kvh) * q4_head_stride
                                              + static_cast<size_t>(slot) * pb_bytes;
            const float* k_sc   = K_scales    + static_cast<size_t>(pb) * sc_block_stride
                                              + static_cast<size_t>(kvh) * sc_head_stride
                                              + static_cast<size_t>(slot) * ng;

            float dot = 0.0f;
            for (int g = 0; g < ng; ++g) {
                const int base = g * PAGED_KV4_GROUP_SIZE;
                const int glen = std::min(PAGED_KV4_GROUP_SIZE, HD - base);
                const uint8_t* gb = k_q4 + static_cast<size_t>(g) * 16;
                float g_dot = 0.0f;
                for (int i = 0; i < glen; ++i) {
                    const int q_val = (i < 16)
                        ? (static_cast<int>(gb[i] & 0x0Fu) - 8)
                        : (static_cast<int>((gb[i - 16] >> 4) & 0x0Fu) - 8);
                    g_dot += q_h[base + i] * static_cast<float>(q_val);
                }
                dot += g_dot * k_sc[g];
            }
            const float s = dot * inv_sqrt_hd;
            scores[static_cast<size_t>(t)] = s;
            if (s > max_score) max_score = s;
        }

        float sum_w = 0.0f;
        for (int t = 0; t < L_kv; ++t) {
            const float w = std::exp(scores[static_cast<size_t>(t)] - max_score);
            scores[static_cast<size_t>(t)] = w;
            sum_w += w;
        }
        const float inv_sum_w = 1.0f / sum_w;

        for (int d = 0; d < HD; ++d) o_h[d] = 0.0f;

        for (int t = 0; t < L_kv; ++t) {
            const float p = scores[static_cast<size_t>(t)] * inv_sum_w;
            const int lb = t / PAGED_KV4_BLOCK_SIZE;
            const int slot = t % PAGED_KV4_BLOCK_SIZE;
            const int pb = block_table[lb];
            const uint8_t* v_q4 = V_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                              + static_cast<size_t>(kvh) * q4_head_stride
                                              + static_cast<size_t>(slot) * pb_bytes;
            const float* v_sc   = V_scales    + static_cast<size_t>(pb) * sc_block_stride
                                              + static_cast<size_t>(kvh) * sc_head_stride
                                              + static_cast<size_t>(slot) * ng;

            for (int g = 0; g < ng; ++g) {
                const int base = g * PAGED_KV4_GROUP_SIZE;
                const int glen = std::min(PAGED_KV4_GROUP_SIZE, HD - base);
                const uint8_t* gb = v_q4 + static_cast<size_t>(g) * 16;
                const float ps = p * v_sc[g];
                for (int i = 0; i < glen; ++i) {
                    const int q_val = (i < 16)
                        ? (static_cast<int>(gb[i] & 0x0Fu) - 8)
                        : (static_cast<int>((gb[i - 16] >> 4) & 0x0Fu) - 8);
                    o_h[base + i] += ps * static_cast<float>(q_val);
                }
            }
        }
    }
}

} // namespace northstar::oracle::v24
