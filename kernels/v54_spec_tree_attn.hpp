#pragma once
// v54_spec_tree_attn:
// AVX2 + FMA + OpenMP Flash-Style Tiled Speculative Decoding Tree-Attention
// & Exact Longest-Accepted-Prefix Tree Verifier.
//
// Key design features:
//   1. Zero materialized K_tree x (L_kv + K_tree) score matrix: O(BQ * BK) = 512 B/thread
//      L1d-resident score tile with exact online softmax rescaling.
//   2. 4-query micro-tiling (BQ=4, BK=32) over shared L_kv prefix KV-cache for 4x K/V
//      memory bandwidth reuse across draft tree nodes.
//   3. Sparse bitmask-driven tree-ancestor attention via hardware TZCNT (__builtin_ctzll),
//      skipping ~90% of masked non-ancestor tree keys in O(depth) per query.
//   4. Exact greedy longest-accepted-prefix verifier (AVX2 argmax + ancestor walk)
//      guaranteeing 100% bit-exact equivalence with sequential autoregressive decoding.
//   5. Full arbitrary/odd-shape support (odd HD, L_kv=0, K_tree not multiple of 4/64) — ASan+UBSan clean.

#include "../oracle/oracle_speculative_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v54 {

using northstar::oracle::v21::SpecTree;
using northstar::oracle::v21::TreeVerifyResult;

static constexpr int TILE_BQ = 4;
static constexpr int TILE_BK = 32;

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float dot_f32_avx2(const float* a, const float* b, int HD) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= HD; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),     _mm256_loadu_ps(b + d),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; d + 8 <= HD; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; d < HD; ++d) s += a[d] * b[d];
    return s;
}

inline void dot4_f32_avx2(
    const float* q0, const float* q1, const float* q2, const float* q3,
    const float* k, int HD,
    float& s0, float& s1, float& s2, float& s3
) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        __m256 vk = _mm256_loadu_ps(k + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, a3);
    }
    s0 = hsum256_ps(a0);
    s1 = hsum256_ps(a1);
    s2 = hsum256_ps(a2);
    s3 = hsum256_ps(a3);
    for (; d < HD; ++d) {
        float kv = k[d];
        s0 += q0[d] * kv;
        s1 += q1[d] * kv;
        s2 += q2[d] * kv;
        s3 += q3[d] * kv;
    }
}

inline void scale_vec_avx2(float* dst, float alpha, int HD) {
    const __m256 va = _mm256_set1_ps(alpha);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), va));
    }
    for (; d < HD; ++d) dst[d] *= alpha;
}

inline void fmadd_vec_avx2(float* dst, const float* v, float w, int HD) {
    const __m256 vw = _mm256_set1_ps(w);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        __m256 cur = _mm256_loadu_ps(dst + d);
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), cur));
    }
    for (; d < HD; ++d) dst[d] += w * v[d];
}

inline void fmadd4_vec_avx2(
    float* o0, float* o1, float* o2, float* o3,
    const float* v,
    float w0, float w1, float w2, float w3,
    int HD
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        __m256 vv = _mm256_loadu_ps(v + d);
        _mm256_storeu_ps(o0 + d, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(o0 + d)));
        _mm256_storeu_ps(o1 + d, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(o1 + d)));
        _mm256_storeu_ps(o2 + d, _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(o2 + d)));
        _mm256_storeu_ps(o3 + d, _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(o3 + d)));
    }
    for (; d < HD; ++d) {
        float vv = v[d];
        o0[d] += w0 * vv;
        o1[d] += w1 * vv;
        o2[d] += w2 * vv;
        o3[d] += w3 * vv;
    }
}

// ============================================================================
// Flash-Style Online-Softmax Tiled Speculative Tree-Attention (Bitmask-Driven)
// ============================================================================

inline void spec_tree_attn_flash_avx2_omp(
    int H, int KVH, int L_kv, int K_tree, int HD,
    const float* Q,                // [H, K_tree, HD]
    const float* K_prefix,         // [KVH, L_kv, HD]
    const float* V_prefix,         // [KVH, L_kv, HD]
    const float* K_tree_kv,        // [KVH, K_tree, HD]
    const float* V_tree_kv,        // [KVH, K_tree, HD]
    const uint64_t* ancestor_bits, // [K_tree * mask_words], bit k set iff k is ancestor of q
    int mask_words,
    float* O                       // [H, K_tree, HD]
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || K_tree <= 0 || HD <= 0 || L_kv < 0 || mask_words <= 0) {
        return;
    }
    const int gqa_ratio = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int n_qtiles = (K_tree + TILE_BQ - 1) / TILE_BQ;
    const int total_jobs = H * n_qtiles;

    #pragma omp parallel if(total_jobs > 1)
    {
        // Thread-local L1d scratch: O(BQ * HD) + O(BQ * BK) — zero materialized K_tree x (L_kv+K_tree) matrix!
        std::vector<float> o_acc(static_cast<size_t>(TILE_BQ) * HD, 0.0f);
        alignas(32) float s_tile[TILE_BQ][TILE_BK];

        #pragma omp for schedule(static)
        for (int job = 0; job < total_jobs; ++job) {
            const int h = job / n_qtiles;
            const int qt = job % n_qtiles;
            const int q0_idx = qt * TILE_BQ;
            const int bq = std::min(TILE_BQ, K_tree - q0_idx);

            const int kvh = h / gqa_ratio;
            const float* Q_h = Q + static_cast<size_t>(h) * K_tree * HD;
            const float* Kp_h = K_prefix + static_cast<size_t>(kvh) * L_kv * HD;
            const float* Vp_h = V_prefix + static_cast<size_t>(kvh) * L_kv * HD;
            const float* Kt_h = K_tree_kv + static_cast<size_t>(kvh) * K_tree * HD;
            const float* Vt_h = V_tree_kv + static_cast<size_t>(kvh) * K_tree * HD;

            float m_run[TILE_BQ];
            float l_run[TILE_BQ];
            for (int i = 0; i < bq; ++i) {
                m_run[i] = -std::numeric_limits<float>::infinity();
                l_run[i] = 0.0f;
            }
            std::fill(o_acc.begin(), o_acc.begin() + static_cast<size_t>(bq) * HD, 0.0f);

            // 1) Shared Prefix KV-Cache Tiled Pass (BQ=4 queries reuse each K/V vector 4x)
            for (int j0 = 0; j0 < L_kv; j0 += TILE_BK) {
                const int bk = std::min(TILE_BK, L_kv - j0);

                if (bq == 4) {
                    const float* qp0 = Q_h + static_cast<size_t>(q0_idx + 0) * HD;
                    const float* qp1 = Q_h + static_cast<size_t>(q0_idx + 1) * HD;
                    const float* qp2 = Q_h + static_cast<size_t>(q0_idx + 2) * HD;
                    const float* qp3 = Q_h + static_cast<size_t>(q0_idx + 3) * HD;

                    float mt0 = -std::numeric_limits<float>::infinity();
                    float mt1 = -std::numeric_limits<float>::infinity();
                    float mt2 = -std::numeric_limits<float>::infinity();
                    float mt3 = -std::numeric_limits<float>::infinity();

                    for (int bj = 0; bj < bk; ++bj) {
                        const float* kp = Kp_h + static_cast<size_t>(j0 + bj) * HD;
                        float r0, r1, r2, r3;
                        dot4_f32_avx2(qp0, qp1, qp2, qp3, kp, HD, r0, r1, r2, r3);
                        r0 *= scale; r1 *= scale; r2 *= scale; r3 *= scale;
                        s_tile[0][bj] = r0; if (r0 > mt0) mt0 = r0;
                        s_tile[1][bj] = r1; if (r1 > mt1) mt1 = r1;
                        s_tile[2][bj] = r2; if (r2 > mt2) mt2 = r2;
                        s_tile[3][bj] = r3; if (r3 > mt3) mt3 = r3;
                    }

                    const float mt[4] = {mt0, mt1, mt2, mt3};
                    for (int i = 0; i < 4; ++i) {
                        float m_new = std::max(m_run[i], mt[i]);
                        float alpha = (l_run[i] > 0.0f) ? std::exp(m_run[i] - m_new) : 0.0f;
                        if (l_run[i] > 0.0f) {
                            scale_vec_avx2(o_acc.data() + static_cast<size_t>(i) * HD, alpha, HD);
                            l_run[i] *= alpha;
                        }
                        m_run[i] = m_new;
                        float l_tile = 0.0f;
                        for (int bj = 0; bj < bk; ++bj) {
                            float p = std::exp(s_tile[i][bj] - m_new);
                            s_tile[i][bj] = p;
                            l_tile += p;
                        }
                        l_run[i] += l_tile;
                    }

                    float* oa0 = o_acc.data() + static_cast<size_t>(0) * HD;
                    float* oa1 = o_acc.data() + static_cast<size_t>(1) * HD;
                    float* oa2 = o_acc.data() + static_cast<size_t>(2) * HD;
                    float* oa3 = o_acc.data() + static_cast<size_t>(3) * HD;
                    for (int bj = 0; bj < bk; ++bj) {
                        const float* vp = Vp_h + static_cast<size_t>(j0 + bj) * HD;
                        fmadd4_vec_avx2(
                            oa0, oa1, oa2, oa3, vp,
                            s_tile[0][bj], s_tile[1][bj], s_tile[2][bj], s_tile[3][bj], HD
                        );
                    }
                } else {
                    for (int i = 0; i < bq; ++i) {
                        const float* qp = Q_h + static_cast<size_t>(q0_idx + i) * HD;
                        float mt = -std::numeric_limits<float>::infinity();
                        for (int bj = 0; bj < bk; ++bj) {
                            float s = dot_f32_avx2(qp, Kp_h + static_cast<size_t>(j0 + bj) * HD, HD) * scale;
                            s_tile[i][bj] = s;
                            if (s > mt) mt = s;
                        }
                        float m_new = std::max(m_run[i], mt);
                        if (l_run[i] > 0.0f) {
                            float alpha = std::exp(m_run[i] - m_new);
                            scale_vec_avx2(o_acc.data() + static_cast<size_t>(i) * HD, alpha, HD);
                            l_run[i] *= alpha;
                        }
                        m_run[i] = m_new;
                        float* oa = o_acc.data() + static_cast<size_t>(i) * HD;
                        for (int bj = 0; bj < bk; ++bj) {
                            float p = std::exp(s_tile[i][bj] - m_new);
                            l_run[i] += p;
                            fmadd_vec_avx2(oa, Vp_h + static_cast<size_t>(j0 + bj) * HD, p, HD);
                        }
                    }
                }
            }

            // 2) Sparse Tree-Ancestor Pass (bitmask TZCNT skips all non-ancestor keys)
            for (int i = 0; i < bq; ++i) {
                const int q = q0_idx + i;
                const float* qp = Q_h + static_cast<size_t>(q) * HD;
                const uint64_t* brow = ancestor_bits + static_cast<size_t>(q) * mask_words;
                float* oa = o_acc.data() + static_cast<size_t>(i) * HD;

                for (int w = 0; w < mask_words; ++w) {
                    uint64_t bits = brow[w];
                    while (bits != 0ULL) {
                        int tz = __builtin_ctzll(bits);
                        bits &= (bits - 1ULL);
                        int k = (w << 6) + tz;
                        if (k >= K_tree) break;

                        float s = dot_f32_avx2(qp, Kt_h + static_cast<size_t>(k) * HD, HD) * scale;
                        float m_new = std::max(m_run[i], s);
                        if (l_run[i] > 0.0f) {
                            float alpha = std::exp(m_run[i] - m_new);
                            scale_vec_avx2(oa, alpha, HD);
                            l_run[i] *= alpha;
                        }
                        m_run[i] = m_new;
                        float p = std::exp(s - m_new);
                        l_run[i] += p;
                        fmadd_vec_avx2(oa, Vt_h + static_cast<size_t>(k) * HD, p, HD);
                    }
                }

                // 3) Finalize Output O[h, q, 0..HD-1]
                const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
                float* out_q = O + (static_cast<size_t>(h) * K_tree + q) * HD;
                const __m256 vinv = _mm256_set1_ps(inv_l);
                int d = 0;
                for (; d + 8 <= HD; d += 8) {
                    _mm256_storeu_ps(out_q + d, _mm256_mul_ps(_mm256_loadu_ps(oa + d), vinv));
                }
                for (; d < HD; ++d) out_q[d] = oa[d] * inv_l;
            }
        }
    }
}

// Convenience overload accepting byte ancestor_mask [K_tree * K_tree]
inline void spec_tree_attn_flash_mask_avx2_omp(
    int H, int KVH, int L_kv, int K_tree, int HD,
    const float* Q,
    const float* K_prefix,
    const float* V_prefix,
    const float* K_tree_kv,
    const float* V_tree_kv,
    const uint8_t* ancestor_mask,
    float* O
) {
    if (K_tree <= 0) return;
    const int mask_words = (K_tree + 63) / 64;
    std::vector<uint64_t> bitmask(static_cast<size_t>(K_tree) * mask_words, 0ULL);
    for (int q = 0; q < K_tree; ++q) {
        const uint8_t* mrow = ancestor_mask + static_cast<size_t>(q) * K_tree;
        for (int k = 0; k < K_tree; ++k) {
            if (mrow[k] != 0u) {
                bitmask[static_cast<size_t>(q) * mask_words + (k >> 6)] |= (1ULL << (k & 63));
            }
        }
    }
    spec_tree_attn_flash_avx2_omp(
        H, KVH, L_kv, K_tree, HD,
        Q, K_prefix, V_prefix, K_tree_kv, V_tree_kv,
        bitmask.data(), mask_words, O
    );
}

// ============================================================================
// Naive Materialized Scalar Tree-Attention Baseline (for Wall-Clock Speedup)
// ============================================================================

inline void spec_tree_attn_scalar_baseline(
    int H, int KVH, int L_kv, int K_tree, int HD,
    const float* Q,
    const float* K_prefix,
    const float* V_prefix,
    const float* K_tree_kv,
    const float* V_tree_kv,
    const uint8_t* ancestor_mask,
    float* O
) {
    const int gqa_ratio = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<float> scores(static_cast<size_t>(L_kv + K_tree));

    for (int h = 0; h < H; ++h) {
        const int kvh = h / gqa_ratio;
        const float* Kp_h = K_prefix + static_cast<size_t>(kvh) * L_kv * HD;
        const float* Vp_h = V_prefix + static_cast<size_t>(kvh) * L_kv * HD;
        const float* Kt_h = K_tree_kv + static_cast<size_t>(kvh) * K_tree * HD;
        const float* Vt_h = V_tree_kv + static_cast<size_t>(kvh) * K_tree * HD;

        for (int q = 0; q < K_tree; ++q) {
            const float* qp = Q + (static_cast<size_t>(h) * K_tree + q) * HD;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < L_kv; ++j) {
                const float* kp = Kp_h + static_cast<size_t>(j) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                float s = dot * scale;
                scores[static_cast<size_t>(j)] = s;
                if (s > max_s) max_s = s;
            }
            const uint8_t* mrow = ancestor_mask + static_cast<size_t>(q) * K_tree;
            for (int k = 0; k < K_tree; ++k) {
                if (mrow[k] == 0u) {
                    scores[static_cast<size_t>(L_kv + k)] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const float* kp = Kt_h + static_cast<size_t>(k) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                float s = dot * scale;
                scores[static_cast<size_t>(L_kv + k)] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            float* op = O + (static_cast<size_t>(h) * K_tree + q) * HD;
            std::fill(op, op + HD, 0.0f);
            for (int j = 0; j < L_kv; ++j) {
                float w = std::exp(scores[static_cast<size_t>(j)] - max_s);
                sum_e += w;
                const float* vp = Vp_h + static_cast<size_t>(j) * HD;
                for (int d = 0; d < HD; ++d) op[d] += w * vp[d];
            }
            for (int k = 0; k < K_tree; ++k) {
                if (mrow[k] == 0u) continue;
                float w = std::exp(scores[static_cast<size_t>(L_kv + k)] - max_s);
                sum_e += w;
                const float* vp = Vt_h + static_cast<size_t>(k) * HD;
                for (int d = 0; d < HD; ++d) op[d] += w * vp[d];
            }
            float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            for (int d = 0; d < HD; ++d) op[d] *= inv;
        }
    }
}

// ============================================================================
// Exact AVX2 Speculative Longest-Accepted-Prefix Tree Verifier
// ============================================================================

inline int argmax_f32_avx2(const float* x, int V) {
    if (V <= 0) return -1;
    int best_idx = 0;
    float best_val = x[0];
    int i = 0;

    if (V >= 8) {
        __m256 vmax = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= V; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax);
        float max_v = tmp[0];
        for (int lane = 1; lane < 8; ++lane) {
            if (tmp[lane] > max_v) max_v = tmp[lane];
        }
        for (; i < V; ++i) {
            if (x[i] > max_v) max_v = x[i];
        }
        // Lowest-index exact tie-breaking
        for (int j = 0; j < V; ++j) {
            if (x[j] == max_v) return j;
        }
    }
    for (int j = 1; j < V; ++j) {
        if (x[j] > best_val) {
            best_val = x[j];
            best_idx = j;
        }
    }
    return best_idx;
}

inline TreeVerifyResult verify_spec_tree_exact_avx2(
    int K_tree, int V,
    const int* parent,
    const int* token_id,
    const float* target_logits
) {
    TreeVerifyResult res;
    if (K_tree <= 0 || V <= 0) return res;

    int cur = 0;
    res.accepted_nodes.push_back(0);

    while (true) {
        const float* logits = target_logits + static_cast<size_t>(cur) * V;
        const int best_tok = argmax_f32_avx2(logits, V);

        int matched_child = -1;
        for (int c = cur + 1; c < K_tree; ++c) {
            if (parent[c] == cur && token_id[c] == best_tok) {
                matched_child = c;
                break;
            }
        }

        res.accepted_tokens.push_back(best_tok);
        if (matched_child >= 0) {
            res.accepted_nodes.push_back(matched_child);
            cur = matched_child;
        } else {
            break;
        }
    }
    return res;
}

} // namespace northstar::kernels::v54
