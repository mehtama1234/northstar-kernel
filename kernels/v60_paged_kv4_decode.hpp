#pragma once
// v60_paged_kv4_decode:
// AVX2 + FMA + OpenMP Paged INT4 Group-32 KV-Cache GQA Decode Kernel.
//
// Compact paged KV-cache format (block_size=16, symmetric INT4 [-7..+7],
// per-group-32 FP32 scale -> 6.4x RAM compression vs FP32 for HD=64/128):
//   num_groups   = (HD + 31) / 32
//   packed_bytes = num_groups * 16  (2 nibbles/byte, split-half per group-32)
//   K_blocks_q4, V_blocks_q4: [num_blocks, KVH, 16, packed_bytes] uint8_t
//   K_scales,    V_scales:    [num_blocks, KVH, 16, num_groups]   float
//   block_table:              [num_logical_blocks]                 int32_t
//
// Features:
//   - Non-contiguous indirect block_table lookup per 16-token physical KV block
//   - Fused AVX2 INT4 nibble unpack + FMA dot product + block-wise online softmax
//   - GQA KV-head reuse: unpacks each INT4 K/V group ONCE and reuses across all
//     (H / KVH) query heads sharing that KV head when KVH >= num_threads
//   - Zero-padded Q/O staging for full odd-HD, odd-L_kv, odd-H/KVH safety (ASan+UBSan clean)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v60 {

static constexpr int PAGED_KV4_BLOCK_SIZE = 16;
static constexpr int PAGED_KV4_GROUP_SIZE = 32;

inline int paged_kv4_num_groups(int HD) {
    return (HD + PAGED_KV4_GROUP_SIZE - 1) / PAGED_KV4_GROUP_SIZE;
}

inline int paged_kv4_packed_bytes(int HD) {
    return paged_kv4_num_groups(HD) * (PAGED_KV4_GROUP_SIZE / 2);
}

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Unpack 16 bytes (one group of 32 symmetric INT4 values, biased +8, split-half)
// into 4 AVX2 FP32 vectors representing elements [0..7], [8..15], [16..23], [24..31].
inline void unpack_q4_g32_avx2(
    const uint8_t* ptr16,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i bias_8  = _mm_set1_epi8(8);

    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr16));
    const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), bias_8);
    const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f), bias_8);

    f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
    f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
    f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
    f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
}

// Process a group of `n_heads` query heads (starting at h_start) sharing a single KV head `kvh`.
inline void decode_kvh_group_avx2(
    int h_start, int n_heads, int kvh,
    int L_kv, int HD, int ng, int pb_bytes, int num_blocks,
    size_t q4_block_stride, size_t sc_block_stride,
    size_t q4_head_stride,  size_t sc_head_stride,
    const int32_t* block_table,
    const float* Q,
    const uint8_t* K_blocks_q4,
    const float* K_scales,
    const uint8_t* V_blocks_q4,
    const float* V_scales,
    float* O
) {
    const int hd_pad = ng * PAGED_KV4_GROUP_SIZE;
    const int num_logical_blocks = (L_kv + PAGED_KV4_BLOCK_SIZE - 1) / PAGED_KV4_BLOCK_SIZE;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    // Zero-padded Q and O staging buffers for the n_heads query heads in this KV group
    std::vector<float> q_pad(static_cast<size_t>(n_heads) * hd_pad, 0.0f);
    std::vector<float> o_pad(static_cast<size_t>(n_heads) * hd_pad, 0.0f);
    std::vector<float> m_state(static_cast<size_t>(n_heads), -std::numeric_limits<float>::infinity());
    std::vector<float> l_state(static_cast<size_t>(n_heads), 0.0f);
    std::vector<float> scores(static_cast<size_t>(n_heads) * PAGED_KV4_BLOCK_SIZE, 0.0f);

    for (int r = 0; r < n_heads; ++r) {
        const float* q_src = Q + static_cast<size_t>(h_start + r) * HD;
        float* q_dst = q_pad.data() + static_cast<size_t>(r) * hd_pad;
        for (int d = 0; d < HD; ++d) {
            q_dst[d] = q_src[d] * inv_sqrt_hd;
        }
    }

    for (int lb = 0; lb < num_logical_blocks; ++lb) {
        const int pb = block_table[lb];
        if (pb < 0 || pb >= num_blocks) continue;
        const int n_tok = std::min(PAGED_KV4_BLOCK_SIZE, L_kv - lb * PAGED_KV4_BLOCK_SIZE);

        const uint8_t* k_blk = K_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                           + static_cast<size_t>(kvh) * q4_head_stride;
        const float*   ks_blk = K_scales   + static_cast<size_t>(pb) * sc_block_stride
                                           + static_cast<size_t>(kvh) * sc_head_stride;
        const uint8_t* v_blk = V_blocks_q4 + static_cast<size_t>(pb) * q4_block_stride
                                           + static_cast<size_t>(kvh) * q4_head_stride;
        const float*   vs_blk = V_scales   + static_cast<size_t>(pb) * sc_block_stride
                                           + static_cast<size_t>(kvh) * sc_head_stride;

        // 1. Fused INT4 K unpack + Q·K dot products across all n_heads query heads
        for (int s = 0; s < n_tok; ++s) {
            const uint8_t* k_q4 = k_blk + static_cast<size_t>(s) * pb_bytes;
            const float*   k_sc = ks_blk + static_cast<size_t>(s) * ng;

            if (n_heads == 4) {
                const float* q0 = q_pad.data() + static_cast<size_t>(0) * hd_pad;
                const float* q1 = q_pad.data() + static_cast<size_t>(1) * hd_pad;
                const float* q2 = q_pad.data() + static_cast<size_t>(2) * hd_pad;
                const float* q3 = q_pad.data() + static_cast<size_t>(3) * hd_pad;
                __m256 tot0 = _mm256_setzero_ps();
                __m256 tot1 = _mm256_setzero_ps();
                __m256 tot2 = _mm256_setzero_ps();
                __m256 tot3 = _mm256_setzero_ps();

                for (int g = 0; g < ng; ++g) {
                    __m256 fk0, fk1, fk2, fk3;
                    unpack_q4_g32_avx2(k_q4 + static_cast<size_t>(g) * 16, fk0, fk1, fk2, fk3);
                    const __m256 vsc = _mm256_set1_ps(k_sc[g]);
                    const int base = g * PAGED_KV4_GROUP_SIZE;

                    __m256 d0 = _mm256_mul_ps(_mm256_loadu_ps(q0 + base),      fk0);
                    d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + base + 8),  fk1, d0);
                    d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + base + 16), fk2, d0);
                    d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + base + 24), fk3, d0);
                    tot0 = _mm256_fmadd_ps(d0, vsc, tot0);

                    __m256 d1 = _mm256_mul_ps(_mm256_loadu_ps(q1 + base),      fk0);
                    d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + base + 8),  fk1, d1);
                    d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + base + 16), fk2, d1);
                    d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + base + 24), fk3, d1);
                    tot1 = _mm256_fmadd_ps(d1, vsc, tot1);

                    __m256 d2 = _mm256_mul_ps(_mm256_loadu_ps(q2 + base),      fk0);
                    d2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + base + 8),  fk1, d2);
                    d2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + base + 16), fk2, d2);
                    d2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + base + 24), fk3, d2);
                    tot2 = _mm256_fmadd_ps(d2, vsc, tot2);

                    __m256 d3 = _mm256_mul_ps(_mm256_loadu_ps(q3 + base),      fk0);
                    d3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + base + 8),  fk1, d3);
                    d3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + base + 16), fk2, d3);
                    d3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + base + 24), fk3, d3);
                    tot3 = _mm256_fmadd_ps(d3, vsc, tot3);
                }
                scores[0 * PAGED_KV4_BLOCK_SIZE + s] = hsum256_ps(tot0);
                scores[1 * PAGED_KV4_BLOCK_SIZE + s] = hsum256_ps(tot1);
                scores[2 * PAGED_KV4_BLOCK_SIZE + s] = hsum256_ps(tot2);
                scores[3 * PAGED_KV4_BLOCK_SIZE + s] = hsum256_ps(tot3);
            } else {
                for (int r = 0; r < n_heads; ++r) {
                    scores[static_cast<size_t>(r) * PAGED_KV4_BLOCK_SIZE + s] = 0.0f;
                }
                for (int g = 0; g < ng; ++g) {
                    __m256 fk0, fk1, fk2, fk3;
                    unpack_q4_g32_avx2(k_q4 + static_cast<size_t>(g) * 16, fk0, fk1, fk2, fk3);
                    const float sc = k_sc[g];
                    const int base = g * PAGED_KV4_GROUP_SIZE;
                    for (int r = 0; r < n_heads; ++r) {
                        const float* qr = q_pad.data() + static_cast<size_t>(r) * hd_pad + base;
                        __m256 dr = _mm256_mul_ps(_mm256_loadu_ps(qr),      fk0);
                        dr = _mm256_fmadd_ps(_mm256_loadu_ps(qr + 8),  fk1, dr);
                        dr = _mm256_fmadd_ps(_mm256_loadu_ps(qr + 16), fk2, dr);
                        dr = _mm256_fmadd_ps(_mm256_loadu_ps(qr + 24), fk3, dr);
                        scores[static_cast<size_t>(r) * PAGED_KV4_BLOCK_SIZE + s] += hsum256_ps(dr) * sc;
                    }
                }
            }
        }

        // 2. Block-wise online softmax update for each query head in the group
        for (int r = 0; r < n_heads; ++r) {
            float* sr = scores.data() + static_cast<size_t>(r) * PAGED_KV4_BLOCK_SIZE;
            float bmax = sr[0];
            for (int s = 1; s < n_tok; ++s) {
                if (sr[s] > bmax) bmax = sr[s];
            }
            const float m_old = m_state[static_cast<size_t>(r)];
            const float m_new = std::max(m_old, bmax);
            const float rescale = (lb == 0) ? 0.0f : std::exp(m_old - m_new);

            if (lb > 0 && rescale != 1.0f) {
                float* o_r = o_pad.data() + static_cast<size_t>(r) * hd_pad;
                const __m256 vres = _mm256_set1_ps(rescale);
                for (int d = 0; d < hd_pad; d += 8) {
                    _mm256_storeu_ps(o_r + d, _mm256_mul_ps(_mm256_loadu_ps(o_r + d), vres));
                }
            }

            float l_sum = l_state[static_cast<size_t>(r)] * rescale;
            for (int s = 0; s < n_tok; ++s) {
                const float w = std::exp(sr[s] - m_new);
                sr[s] = w;
                l_sum += w;
            }
            m_state[static_cast<size_t>(r)] = m_new;
            l_state[static_cast<size_t>(r)] = l_sum;
        }

        // 3. Fused INT4 V unpack + weighted accumulation across all n_heads query heads
        for (int s = 0; s < n_tok; ++s) {
            const uint8_t* v_q4 = v_blk + static_cast<size_t>(s) * pb_bytes;
            const float*   v_sc = vs_blk + static_cast<size_t>(s) * ng;

            if (n_heads == 4) {
                const float w0 = scores[0 * PAGED_KV4_BLOCK_SIZE + s];
                const float w1 = scores[1 * PAGED_KV4_BLOCK_SIZE + s];
                const float w2 = scores[2 * PAGED_KV4_BLOCK_SIZE + s];
                const float w3 = scores[3 * PAGED_KV4_BLOCK_SIZE + s];
                float* o0 = o_pad.data() + static_cast<size_t>(0) * hd_pad;
                float* o1 = o_pad.data() + static_cast<size_t>(1) * hd_pad;
                float* o2 = o_pad.data() + static_cast<size_t>(2) * hd_pad;
                float* o3 = o_pad.data() + static_cast<size_t>(3) * hd_pad;

                for (int g = 0; g < ng; ++g) {
                    __m256 fv0, fv1, fv2, fv3;
                    unpack_q4_g32_avx2(v_q4 + static_cast<size_t>(g) * 16, fv0, fv1, fv2, fv3);
                    const float sc = v_sc[g];
                    const int base = g * PAGED_KV4_GROUP_SIZE;

                    const __m256 vw0 = _mm256_set1_ps(w0 * sc);
                    _mm256_storeu_ps(o0 + base,      _mm256_fmadd_ps(vw0, fv0, _mm256_loadu_ps(o0 + base)));
                    _mm256_storeu_ps(o0 + base + 8,  _mm256_fmadd_ps(vw0, fv1, _mm256_loadu_ps(o0 + base + 8)));
                    _mm256_storeu_ps(o0 + base + 16, _mm256_fmadd_ps(vw0, fv2, _mm256_loadu_ps(o0 + base + 16)));
                    _mm256_storeu_ps(o0 + base + 24, _mm256_fmadd_ps(vw0, fv3, _mm256_loadu_ps(o0 + base + 24)));

                    const __m256 vw1 = _mm256_set1_ps(w1 * sc);
                    _mm256_storeu_ps(o1 + base,      _mm256_fmadd_ps(vw1, fv0, _mm256_loadu_ps(o1 + base)));
                    _mm256_storeu_ps(o1 + base + 8,  _mm256_fmadd_ps(vw1, fv1, _mm256_loadu_ps(o1 + base + 8)));
                    _mm256_storeu_ps(o1 + base + 16, _mm256_fmadd_ps(vw1, fv2, _mm256_loadu_ps(o1 + base + 16)));
                    _mm256_storeu_ps(o1 + base + 24, _mm256_fmadd_ps(vw1, fv3, _mm256_loadu_ps(o1 + base + 24)));

                    const __m256 vw2 = _mm256_set1_ps(w2 * sc);
                    _mm256_storeu_ps(o2 + base,      _mm256_fmadd_ps(vw2, fv0, _mm256_loadu_ps(o2 + base)));
                    _mm256_storeu_ps(o2 + base + 8,  _mm256_fmadd_ps(vw2, fv1, _mm256_loadu_ps(o2 + base + 8)));
                    _mm256_storeu_ps(o2 + base + 16, _mm256_fmadd_ps(vw2, fv2, _mm256_loadu_ps(o2 + base + 16)));
                    _mm256_storeu_ps(o2 + base + 24, _mm256_fmadd_ps(vw2, fv3, _mm256_loadu_ps(o2 + base + 24)));

                    const __m256 vw3 = _mm256_set1_ps(w3 * sc);
                    _mm256_storeu_ps(o3 + base,      _mm256_fmadd_ps(vw3, fv0, _mm256_loadu_ps(o3 + base)));
                    _mm256_storeu_ps(o3 + base + 8,  _mm256_fmadd_ps(vw3, fv1, _mm256_loadu_ps(o3 + base + 8)));
                    _mm256_storeu_ps(o3 + base + 16, _mm256_fmadd_ps(vw3, fv2, _mm256_loadu_ps(o3 + base + 16)));
                    _mm256_storeu_ps(o3 + base + 24, _mm256_fmadd_ps(vw3, fv3, _mm256_loadu_ps(o3 + base + 24)));
                }
            } else {
                for (int g = 0; g < ng; ++g) {
                    __m256 fv0, fv1, fv2, fv3;
                    unpack_q4_g32_avx2(v_q4 + static_cast<size_t>(g) * 16, fv0, fv1, fv2, fv3);
                    const float sc = v_sc[g];
                    const int base = g * PAGED_KV4_GROUP_SIZE;
                    for (int r = 0; r < n_heads; ++r) {
                        const float wr = scores[static_cast<size_t>(r) * PAGED_KV4_BLOCK_SIZE + s];
                        const __m256 vwr = _mm256_set1_ps(wr * sc);
                        float* o_r = o_pad.data() + static_cast<size_t>(r) * hd_pad + base;
                        _mm256_storeu_ps(o_r,      _mm256_fmadd_ps(vwr, fv0, _mm256_loadu_ps(o_r)));
                        _mm256_storeu_ps(o_r + 8,  _mm256_fmadd_ps(vwr, fv1, _mm256_loadu_ps(o_r + 8)));
                        _mm256_storeu_ps(o_r + 16, _mm256_fmadd_ps(vwr, fv2, _mm256_loadu_ps(o_r + 16)));
                        _mm256_storeu_ps(o_r + 24, _mm256_fmadd_ps(vwr, fv3, _mm256_loadu_ps(o_r + 24)));
                    }
                }
            }
        }
    }

    // 4. Final normalization and writeback to O[h, 0..HD-1]
    for (int r = 0; r < n_heads; ++r) {
        const float inv_l = (l_state[static_cast<size_t>(r)] > 0.0f)
            ? (1.0f / l_state[static_cast<size_t>(r)]) : 0.0f;
        const float* o_r = o_pad.data() + static_cast<size_t>(r) * hd_pad;
        float* o_dst = O + static_cast<size_t>(h_start + r) * HD;
        const __m256 vinv = _mm256_set1_ps(inv_l);
        int d = 0;
        for (; d + 8 <= HD; d += 8) {
            _mm256_storeu_ps(o_dst + d, _mm256_mul_ps(_mm256_loadu_ps(o_r + d), vinv));
        }
        for (; d < HD; ++d) {
            o_dst[d] = o_r[d] * inv_l;
        }
    }
}

inline void paged_kv4_decode_gqa_avx2_omp(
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

    const int max_threads = omp_get_max_threads();

    if (KVH >= max_threads || group_ratio == 1) {
        // Parallelize across KV heads and share each unpacked INT4 KV block across all group_ratio Q heads
        #pragma omp parallel for schedule(static) if (KVH > 1)
        for (int kvh = 0; kvh < KVH; ++kvh) {
            decode_kvh_group_avx2(
                kvh * group_ratio, group_ratio, kvh,
                L_kv, HD, ng, pb_bytes, num_blocks,
                q4_block_stride, sc_block_stride,
                q4_head_stride, sc_head_stride,
                block_table, Q, K_blocks_q4, K_scales, V_blocks_q4, V_scales, O
            );
        }
    } else {
        // Few KV heads (< threads): parallelize across query heads for full thread utilization
        #pragma omp parallel for schedule(static) if (H > 1)
        for (int h = 0; h < H; ++h) {
            const int kvh = h / group_ratio;
            decode_kvh_group_avx2(
                h, 1, kvh,
                L_kv, HD, ng, pb_bytes, num_blocks,
                q4_block_stride, sc_block_stride,
                q4_head_stride, sc_head_stride,
                block_table, Q, K_blocks_q4, K_scales, V_blocks_q4, V_scales, O
            );
        }
    }
}

} // namespace northstar::kernels::v60
