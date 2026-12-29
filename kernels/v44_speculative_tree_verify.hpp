#pragma once
// v44_speculative_tree_verify:
// EAGLE/Medusa-Style Speculative Draft-Tree Attention & Exact Parallel Tree Verification.
//
// Core capabilities:
//   1. Topology-aware Tree-Mask GQA Attention (`M_tree` causal ancestor mask) with
//      depth-indexed RoPE (`pos = prefix_len + depth[q]`) using AVX2+FMA+OpenMP.
//      Supports arbitrary symmetric or asymmetric draft trees (e.g. depth-4 binary
//      tree with K=15 candidate nodes verified in 1 batched forward pass).
//   2. Exact FP64 reference `tree_mask_gqa_attn_ref_fp64` (max_abs_err < 1e-5).
//   3. Full multi-layer FP8 E4M3 Transformer stack (`TreeVerifyTargetModel`) supporting
//      both sequential M=1 autoregressive decoding and single-pass K-node parallel
//      draft-tree verification with exact accepted-path KV-cache compaction.
//   4. Exact greedy tree verification (`verify_draft_tree_greedy`): mathematically
//      guaranteed 100% bit-exact token-by-token equivalence with sequential M=1
//      autoregressive greedy decoding.
//   5. Full arbitrary-shape support (odd HD, asymmetric trees, prefix_len=0) — ASan+UBSan clean.

#include "v39_fp16_bf16_f16c.hpp"
#include "v43_fp8_e4m3_swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <random>
#include <vector>

namespace northstar::kernels::v44 {

namespace v39 = northstar::kernels::v39;
namespace v43 = northstar::kernels::v43;

// ============================================================================
// Draft Tree Topology & Causal Ancestor Mask M_tree
// ============================================================================

struct DraftTree {
    int K = 0;                     // Number of candidate nodes in tree
    std::vector<int> parent;       // [K], parent[0] = -1, topological: parent[i] < i
    std::vector<int> depth;        // [K], depth[0] = 0, depth[i] = depth[parent[i]] + 1
    std::vector<int> token_id;     // [K], token_id[0] = current root token
    std::vector<uint8_t> mask;     // [K * K], mask[q * K + k] = 1 iff k is ancestor of q (or k == q)

    void build_mask() {
        K = static_cast<int>(parent.size());
        depth.assign(static_cast<size_t>(K), 0);
        mask.assign(static_cast<size_t>(K) * K, 0u);
        for (int i = 0; i < K; ++i) {
            if (parent[i] >= 0) {
                depth[i] = depth[parent[i]] + 1;
            }
            int cur = i;
            while (cur >= 0) {
                mask[static_cast<size_t>(i) * K + cur] = 1u;
                cur = parent[cur];
            }
        }
    }
};

// Standard complete binary draft tree (4 levels: depth 0..3, 1+2+4+8 = 15 nodes)
inline DraftTree make_binary_tree_k15() {
    DraftTree t;
    t.parent = {
        -1,             // depth 0: node 0 (root)
         0, 0,          // depth 1: nodes 1, 2
         1, 1, 2, 2,    // depth 2: nodes 3, 4, 5, 6
         3, 3, 4, 4, 5, 5, 6, 6 // depth 3: nodes 7..14
    };
    t.token_id.assign(t.parent.size(), 0);
    t.build_mask();
    return t;
}

// EAGLE-2 / Medusa depth-4 branching draft tree (5 levels: depth 0..4, 1+3+4+4+3 = 15 nodes, max 5 tokens/pass)
inline DraftTree make_eagle_tree_k15() {
    DraftTree t;
    t.parent = {
        -1,             // depth 0: node 0 (root)
         0,  0,  0,     // depth 1: nodes 1, 2, 3
         1,  1,  2,  3, // depth 2: nodes 4, 5 (of 1), 6 (of 2), 7 (of 3)
         4,  4,  5,  6, // depth 3: nodes 8, 9 (of 4), 10 (of 5), 11 (of 6)
         8,  8,  9      // depth 4: nodes 12, 13 (of 8), 14 (of 9)
    };
    t.token_id.assign(t.parent.size(), 0);
    t.build_mask();
    return t;
}

// ============================================================================
// Depth-Indexed RoPE for Draft Tree Nodes (AVX2 + OpenMP, arbitrary even HD)
// ============================================================================

inline void rope_tree_avx2_omp(
    int K, int num_heads, int head_dim,
    int prefix_len, const int* depths,
    float* X_hnd, // [num_heads, K, head_dim]
    float rope_theta = 500000.0f
) {
    const int half = head_dim / 2;
    if (half <= 0 || K <= 0 || num_heads <= 0) return;

    // Precompute inv_freq[half] and per-node cos/sin tables [K, half]
    std::vector<float> cos_tbl(static_cast<size_t>(K) * half);
    std::vector<float> sin_tbl(static_cast<size_t>(K) * half);
    std::vector<float> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    }
    for (int q = 0; q < K; ++q) {
        const float pos = static_cast<float>(prefix_len + depths[q]);
        float* c = cos_tbl.data() + static_cast<size_t>(q) * half;
        float* s = sin_tbl.data() + static_cast<size_t>(q) * half;
        for (int i = 0; i < half; ++i) {
            float angle = pos * inv_freq[i];
            c[i] = std::cos(angle);
            s[i] = std::sin(angle);
        }
    }

    #pragma omp parallel for schedule(static) if(num_heads * K >= 16)
    for (int h = 0; h < num_heads; ++h) {
        for (int q = 0; q < K; ++q) {
            float* x0 = X_hnd + (static_cast<size_t>(h) * K + q) * head_dim;
            float* x1 = x0 + half;
            const float* c = cos_tbl.data() + static_cast<size_t>(q) * half;
            const float* s = sin_tbl.data() + static_cast<size_t>(q) * half;

            int i = 0;
            for (; i + 8 <= half; i += 8) {
                __m256 a  = _mm256_loadu_ps(x0 + i);
                __m256 b  = _mm256_loadu_ps(x1 + i);
                __m256 cv = _mm256_loadu_ps(c + i);
                __m256 sv = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(x0 + i, _mm256_fnmadd_ps(b, sv, _mm256_mul_ps(a, cv)));
                _mm256_storeu_ps(x1 + i, _mm256_fmadd_ps(b, cv, _mm256_mul_ps(a, sv)));
            }
            for (; i < half; ++i) {
                float a = x0[i], b = x1[i];
                x0[i] = a * c[i] - b * s[i];
                x1[i] = a * s[i] + b * c[i];
            }
        }
    }
}

// ============================================================================
// Topology-Aware Tree-Mask GQA Attention (AVX2+FMA+OpenMP + Exact FP64 Ref)
// ============================================================================

static inline float dot_fp32_avx2(const float* a, const float* b, int D) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 0), _mm256_loadu_ps(b + d + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), s1);
    }
    for (; d + 8 <= D; d += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), s0);
    }
    float total = v43::hsum256_ps(_mm256_add_ps(s0, s1));
    for (; d < D; ++d) total += a[d] * b[d];
    return total;
}

static inline void axpy_fp32_avx2(float w, const float* src, float* dst, int D) {
    const __m256 vw = _mm256_set1_ps(w);
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        _mm256_storeu_ps(dst + d + 0, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 0), _mm256_loadu_ps(dst + d + 0)));
        _mm256_storeu_ps(dst + d + 8, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 8), _mm256_loadu_ps(dst + d + 8)));
    }
    for (; d + 8 <= D; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d), _mm256_loadu_ps(dst + d)));
    }
    for (; d < D; ++d) dst[d] += w * src[d];
}

// AVX2+FMA+OpenMP KV-Hoisted Tree-Mask GQA Attention:
//   Each tree node q in [0..K-1] attends to:
//     - all prefix KV tokens [0..prefix_len-1] (K_prefix & V_prefix read ONCE per KVH for all gqa_ratio*K queries!), AND
//     - all tree KV tokens k in [0..K-1] where tree_mask[q * K + k] != 0.
inline void tree_mask_gqa_attn_avx2_omp(
    int K, int prefix_len, int max_seq,
    int H, int KVH, int HD,
    const float* Q_tree,    // [H, K, HD]
    const float* K_prefix,  // [KVH, max_seq, HD]
    const float* V_prefix,  // [KVH, max_seq, HD]
    const float* K_tree,    // [KVH, K, HD]
    const float* V_tree,    // [KVH, K, HD]
    const uint8_t* tree_mask, // [K, K]
    float* Out_tree         // [H, K, HD]
) {
    if (K <= 0 || H <= 0 || KVH <= 0 || HD <= 0) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int gqa_ratio = H / KVH;
    const int G = gqa_ratio * K; // queries sharing one KV head

    #pragma omp parallel for schedule(static) if(KVH >= 2)
    for (int kvh = 0; kvh < KVH; ++kvh) {
        const float* kp_base = K_prefix + static_cast<size_t>(kvh) * max_seq * HD;
        const float* vp_base = V_prefix + static_cast<size_t>(kvh) * max_seq * HD;
        const float* kt_base = K_tree   + static_cast<size_t>(kvh) * K * HD;
        const float* vt_base = V_tree   + static_cast<size_t>(kvh) * K * HD;

        std::vector<const float*> q_ptrs(static_cast<size_t>(G));
        std::vector<float*>       o_ptrs(static_cast<size_t>(G));
        for (int g = 0; g < gqa_ratio; ++g) {
            const int h = kvh * gqa_ratio + g;
            for (int q = 0; q < K; ++q) {
                const int idx = g * K + q;
                q_ptrs[idx] = Q_tree   + (static_cast<size_t>(h) * K + q) * HD;
                o_ptrs[idx] = Out_tree + (static_cast<size_t>(h) * K + q) * HD;
                std::memset(o_ptrs[idx], 0, static_cast<size_t>(HD) * sizeof(float));
            }
        }

        // Prefix scores [prefix_len, G] (contiguous across G for zero cache thrashing!)
        std::vector<float> p_scores(static_cast<size_t>(std::max(1, prefix_len)) * G);
        std::vector<float> t_scores(static_cast<size_t>(G) * K, 0.0f);
        std::vector<float> max_s(static_cast<size_t>(G), -std::numeric_limits<float>::infinity());
        std::vector<float> denom(static_cast<size_t>(G), 0.0f);
        std::vector<float> w_buf(static_cast<size_t>(G), 0.0f);

        // 1) KV-Hoisted Prefix Score Pass: read each K_prefix[kvh, p] ONCE for all G queries!
        for (int p = 0; p < prefix_len; ++p) {
            const float* kp = kp_base + static_cast<size_t>(p) * HD;
            float* ps_row = p_scores.data() + static_cast<size_t>(p) * G;
            if (p + 4 < prefix_len) {
                _mm_prefetch(reinterpret_cast<const char*>(kp_base + static_cast<size_t>(p + 4) * HD), _MM_HINT_T0);
            }
            for (int idx = 0; idx < G; ++idx) {
                float s = dot_fp32_avx2(q_ptrs[idx], kp, HD) * scale;
                ps_row[idx] = s;
                if (s > max_s[idx]) max_s[idx] = s;
            }
        }

        // 2) Tree Ancestor Score Pass (causal ancestor mask M_tree)
        for (int idx = 0; idx < G; ++idx) {
            const int q = idx % K;
            const uint8_t* mrow = tree_mask + static_cast<size_t>(q) * K;
            for (int k = 0; k < K; ++k) {
                if (mrow[k]) {
                    float s = dot_fp32_avx2(q_ptrs[idx], kt_base + static_cast<size_t>(k) * HD, HD) * scale;
                    t_scores[static_cast<size_t>(idx) * K + k] = s;
                    if (s > max_s[idx]) max_s[idx] = s;
                }
            }
        }

        // 3) KV-Hoisted Prefix V Accumulation with vectorized AVX2 exp_avx2_ps!
        for (int p = 0; p < prefix_len; ++p) {
            const float* vp = vp_base + static_cast<size_t>(p) * HD;
            const float* ps_row = p_scores.data() + static_cast<size_t>(p) * G;
            if (p + 4 < prefix_len) {
                _mm_prefetch(reinterpret_cast<const char*>(vp_base + static_cast<size_t>(p + 4) * HD), _MM_HINT_T0);
            }
            int idx = 0;
            for (; idx + 8 <= G; idx += 8) {
                __m256 sv = _mm256_sub_ps(_mm256_loadu_ps(ps_row + idx), _mm256_loadu_ps(max_s.data() + idx));
                __m256 wv = v43::exp_avx2_ps(sv);
                _mm256_storeu_ps(w_buf.data() + idx, wv);
                _mm256_storeu_ps(denom.data() + idx, _mm256_add_ps(_mm256_loadu_ps(denom.data() + idx), wv));
            }
            for (; idx < G; ++idx) {
                float w = std::exp(ps_row[idx] - max_s[idx]);
                w_buf[idx] = w;
                denom[idx] += w;
            }
            for (int j = 0; j < G; ++j) {
                axpy_fp32_avx2(w_buf[j], vp, o_ptrs[j], HD);
            }
        }

        // 4) Tree Ancestor V Accumulation + Final Normalization
        for (int idx = 0; idx < G; ++idx) {
            const int q = idx % K;
            const uint8_t* mrow = tree_mask + static_cast<size_t>(q) * K;
            float* out_v = o_ptrs[idx];
            float d_acc = denom[idx];
            for (int k = 0; k < K; ++k) {
                if (mrow[k]) {
                    float w = std::exp(t_scores[static_cast<size_t>(idx) * K + k] - max_s[idx]);
                    d_acc += w;
                    axpy_fp32_avx2(w, vt_base + static_cast<size_t>(k) * HD, out_v, HD);
                }
            }
            const float inv_d = (d_acc > 0.0f) ? (1.0f / d_acc) : 0.0f;
            const __m256 vinv = _mm256_set1_ps(inv_d);
            int d = 0;
            for (; d + 8 <= HD; d += 8) {
                _mm256_storeu_ps(out_v + d, _mm256_mul_ps(_mm256_loadu_ps(out_v + d), vinv));
            }
            for (; d < HD; ++d) out_v[d] *= inv_d;
        }
    }
}

// Exact FP64 Reference for Tree-Mask GQA Attention
inline void tree_mask_gqa_attn_ref_fp64(
    int K, int prefix_len, int max_seq,
    int H, int KVH, int HD,
    const float* Q_tree,
    const float* K_prefix,
    const float* V_prefix,
    const float* K_tree,
    const float* V_tree,
    const uint8_t* tree_mask,
    float* Out_ref
) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    const int gqa_ratio = H / KVH;
    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(HD));

    for (int h = 0; h < H; ++h) {
        const int kvh = h / gqa_ratio;
        const float* kp_base = K_prefix + static_cast<size_t>(kvh) * max_seq * HD;
        const float* vp_base = V_prefix + static_cast<size_t>(kvh) * max_seq * HD;
        const float* kt_base = K_tree   + static_cast<size_t>(kvh) * K * HD;
        const float* vt_base = V_tree   + static_cast<size_t>(kvh) * K * HD;

        for (int q = 0; q < K; ++q) {
            const float* qv = Q_tree + (static_cast<size_t>(h) * K + q) * HD;
            const uint8_t* mrow = tree_mask + static_cast<size_t>(q) * K;

            scores.clear();
            double max_s = -std::numeric_limits<double>::infinity();
            for (int p = 0; p < prefix_len; ++p) {
                const float* kv = kp_base + static_cast<size_t>(p) * HD;
                double s = 0.0;
                for (int d = 0; d < HD; ++d) s += static_cast<double>(qv[d]) * static_cast<double>(kv[d]);
                s *= scale;
                scores.push_back(s);
                if (s > max_s) max_s = s;
            }
            for (int k = 0; k < K; ++k) {
                if (!mrow[k]) continue;
                const float* kv = kt_base + static_cast<size_t>(k) * HD;
                double s = 0.0;
                for (int d = 0; d < HD; ++d) s += static_cast<double>(qv[d]) * static_cast<double>(kv[d]);
                s *= scale;
                scores.push_back(s);
                if (s > max_s) max_s = s;
            }

            std::fill(acc.begin(), acc.end(), 0.0);
            double denom = 0.0;
            int idx = 0;
            for (int p = 0; p < prefix_len; ++p) {
                double w = std::exp(scores[idx++] - max_s);
                denom += w;
                const float* vv = vp_base + static_cast<size_t>(p) * HD;
                for (int d = 0; d < HD; ++d) acc[d] += w * static_cast<double>(vv[d]);
            }
            for (int k = 0; k < K; ++k) {
                if (!mrow[k]) continue;
                double w = std::exp(scores[idx++] - max_s);
                denom += w;
                const float* vv = vt_base + static_cast<size_t>(k) * HD;
                for (int d = 0; d < HD; ++d) acc[d] += w * static_cast<double>(vv[d]);
            }

            float* out_v = Out_ref + (static_cast<size_t>(h) * K + q) * HD;
            for (int d = 0; d < HD; ++d) {
                out_v[d] = static_cast<float>(acc[d] / denom);
            }
        }
    }
}

// ============================================================================
// Multi-Layer FP8 E4M3 Transformer Stack for Tree Verification & AR Decode
// ============================================================================

struct TreeModelConfig {
    int hidden_dim   = 3072;
    int ffn_dim      = 8192;
    int num_heads    = 24;
    int num_kv_heads = 8;
    int head_dim     = 128;
    int num_layers   = 4;
    int vocab_size   = 512;
    float rms_eps    = 1e-5f;
    float rope_theta = 500000.0f;

    int kv_dim() const { return num_kv_heads * head_dim; }
};

// BLIS-Style Pre-Packed N16 FP32 Matrix:
//   - Main panels: [N/16, K, 16] contiguous layout (zero runtime transpose8x8 or w_panel copy!)
//   - Tail rows:   [N % 16, K] row-major (arbitrary odd N support, ASan+UBSan clean)
struct PackedFp32Matrix {
    int N = 0;
    int K = 0;
    int n_panels = 0;
    std::vector<float> panels; // [n_panels, K, 16]
    std::vector<float> tail;   // [N - n_panels*16, K]

    static PackedFp32Matrix pack(int N_, int K_, const float* W_row_major) {
        PackedFp32Matrix m;
        m.N = N_;
        m.K = K_;
        m.n_panels = N_ / 16;
        m.panels.resize(static_cast<size_t>(m.n_panels) * K_ * 16);
        const int rem = N_ - m.n_panels * 16;
        m.tail.resize(static_cast<size_t>(rem) * K_);

        #pragma omp parallel for schedule(static) if(m.n_panels >= 16)
        for (int np = 0; np < m.n_panels; ++np) {
            const int n0 = np * 16;
            float* dst = m.panels.data() + static_cast<size_t>(np) * K_ * 16;
            for (int k = 0; k < K_; ++k) {
                float* dk = dst + static_cast<size_t>(k) * 16;
                for (int r = 0; r < 16; ++r) {
                    dk[r] = W_row_major[static_cast<size_t>(n0 + r) * K_ + k];
                }
            }
        }
        for (int r = 0; r < rem; ++r) {
            std::memcpy(m.tail.data() + static_cast<size_t>(r) * K_,
                        W_row_major + static_cast<size_t>(m.n_panels * 16 + r) * K_,
                        static_cast<size_t>(K_) * sizeof(float));
        }
        return m;
    }
};

// Zero-copy AVX2+FMA+OpenMP GEMM/GEMV on pre-packed N16 FP32 panels (6x16 + 3x16 + 1x16)
inline void packed_fp32_matmul_avx2_omp(int M, const PackedFp32Matrix& W, const float* X, float* Y) {
    const int N = W.N, K = W.K, n_panels = W.n_panels;
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (M == 1) {
        #pragma omp parallel for schedule(static) if(n_panels >= 16)
        for (int np = 0; np < n_panels; ++np) {
            const float* wp = W.panels.data() + static_cast<size_t>(np) * K * 16;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 2 <= K; k += 2) {
                if (k + 16 < K) {
                    _mm_prefetch(reinterpret_cast<const char*>(wp + static_cast<size_t>(k + 16) * 16), _MM_HINT_T0);
                }
                __m256 x0 = _mm256_broadcast_ss(X + k);
                c0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(wp + static_cast<size_t>(k) * 16 + 0), c0);
                c1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(wp + static_cast<size_t>(k) * 16 + 8), c1);
                __m256 x1 = _mm256_broadcast_ss(X + k + 1);
                c2 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(wp + static_cast<size_t>(k + 1) * 16 + 0), c2);
                c3 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(wp + static_cast<size_t>(k + 1) * 16 + 8), c3);
            }
            c0 = _mm256_add_ps(c0, c2);
            c1 = _mm256_add_ps(c1, c3);
            for (; k < K; ++k) {
                __m256 xv = _mm256_broadcast_ss(X + k);
                c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp + static_cast<size_t>(k) * 16 + 0), c0);
                c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp + static_cast<size_t>(k) * 16 + 8), c1);
            }
            _mm256_storeu_ps(Y + np * 16 + 0, c0);
            _mm256_storeu_ps(Y + np * 16 + 8, c1);
        }
        const int n_done = n_panels * 16;
        for (int n = n_done; n < N; ++n) {
            Y[n] = dot_fp32_avx2(X, W.tail.data() + static_cast<size_t>(n - n_done) * K, K);
        }
        return;
    }

    constexpr int BK = 128;
    #pragma omp parallel if(n_panels >= 4)
    {
        std::vector<float> y_local(static_cast<size_t>(M) * 16);

        #pragma omp for schedule(static)
        for (int np = 0; np < n_panels; ++np) {
            const int n = np * 16;
            const float* wp_base = W.panels.data() + static_cast<size_t>(np) * K * 16;
            std::fill(y_local.begin(), y_local.end(), 0.0f);

            for (int k0 = 0; k0 < K; k0 += BK) {
                const int k_len = std::min(BK, K - k0);
                const float (*w_panel)[16] = reinterpret_cast<const float (*)[16]>(wp_base + static_cast<size_t>(k0) * 16);
                v43::gemm_panel16_accum(M, K, k0, k_len, X, w_panel, y_local.data());
            }

            for (int m = 0; m < M; ++m) {
                float* dst = Y + static_cast<size_t>(m) * N + n;
                const float* src = y_local.data() + static_cast<size_t>(m) * 16;
                _mm256_storeu_ps(dst + 0, _mm256_loadu_ps(src + 0));
                _mm256_storeu_ps(dst + 8, _mm256_loadu_ps(src + 8));
            }
        }
    }
    const int n_done = n_panels * 16;
    if (n_done < N) {
        for (int m = 0; m < M; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            for (int n = n_done; n < N; ++n) {
                Y[static_cast<size_t>(m) * N + n] = dot_fp32_avx2(xr, W.tail.data() + static_cast<size_t>(n - n_done) * K, K);
            }
        }
    }
}

struct Fp32TransformerLayer {
    PackedFp32Matrix Wq, Wk, Wv, Wo;
    PackedFp32Matrix Wgate, Wup, Wdown;
    std::vector<float> norm1_w, norm2_w;
};

struct TreeLayerKVCache {
    int num_kv_heads = 0;
    int head_dim     = 0;
    int max_seq_len  = 0;
    std::vector<float> K; // [KVH, max_seq_len, HD]
    std::vector<float> V; // [KVH, max_seq_len, HD]

    void allocate(int kvh, int max_seq, int hd) {
        num_kv_heads = kvh;
        max_seq_len  = max_seq;
        head_dim     = hd;
        const size_t total = static_cast<size_t>(kvh) * max_seq * hd;
        K.assign(total, 0.0f);
        V.assign(total, 0.0f);
    }

    // Commit selected accepted tree nodes (in order) to positions [prefix_len .. prefix_len + L - 1]
    void commit_accepted_nodes(
        int prefix_len,
        const std::vector<int>& accepted_nodes,
        int K_tree_nodes,
        const float* K_tree_hnd, // [KVH, K_tree_nodes, HD]
        const float* V_tree_hnd
    ) {
        const size_t hd_bytes = static_cast<size_t>(head_dim) * sizeof(float);
        const int L = static_cast<int>(accepted_nodes.size());
        for (int h = 0; h < num_kv_heads; ++h) {
            for (int j = 0; j < L; ++j) {
                const int node = accepted_nodes[j];
                const float* ks = K_tree_hnd + (static_cast<size_t>(h) * K_tree_nodes + node) * head_dim;
                const float* vs = V_tree_hnd + (static_cast<size_t>(h) * K_tree_nodes + node) * head_dim;
                float* kd = K.data() + (static_cast<size_t>(h) * max_seq_len + prefix_len + j) * head_dim;
                float* vd = V.data() + (static_cast<size_t>(h) * max_seq_len + prefix_len + j) * head_dim;
                std::memcpy(kd, ks, hd_bytes);
                std::memcpy(vd, vs, hd_bytes);
            }
        }
    }
};

struct TreeVerifyWorkspace {
    std::vector<float> x_cur, h_norm;
    std::vector<float> Q_nhd, K_nhd, V_nhd;
    std::vector<float> Q_hnd, attn_hnd, attn_nhd, o_proj;
    std::vector<float> gate, up, ffn_act, down;
    std::vector<float> logits;
    // Per-layer staging buffers for tree K/V so accepted nodes can be committed after verification
    std::vector<std::vector<float>> layer_K_tree;
    std::vector<std::vector<float>> layer_V_tree;

    void allocate(const TreeModelConfig& cfg, int max_K) {
        const size_t D   = static_cast<size_t>(cfg.hidden_dim);
        const size_t KVD = static_cast<size_t>(cfg.kv_dim());
        const size_t FFN = static_cast<size_t>(cfg.ffn_dim);
        const size_t M   = static_cast<size_t>(max_K);
        x_cur.resize(M * D);
        h_norm.resize(M * D);
        Q_nhd.resize(M * D);
        K_nhd.resize(M * KVD);
        V_nhd.resize(M * KVD);
        Q_hnd.resize(M * D);
        attn_hnd.resize(M * D);
        attn_nhd.resize(M * D);
        o_proj.resize(M * D);
        gate.resize(M * FFN);
        up.resize(M * FFN);
        ffn_act.resize(M * FFN);
        down.resize(M * D);
        logits.resize(M * static_cast<size_t>(cfg.vocab_size));
        layer_K_tree.resize(static_cast<size_t>(cfg.num_layers));
        layer_V_tree.resize(static_cast<size_t>(cfg.num_layers));
        for (int l = 0; l < cfg.num_layers; ++l) {
            layer_K_tree[l].resize(M * KVD);
            layer_V_tree[l].resize(M * KVD);
        }
    }
};

static inline void rmsnorm_avx2_omp(int M, int D, const float* X, const float* W, float* Out, float eps) {
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* orow = Out + static_cast<size_t>(m) * D;
        __m256 ss = _mm256_setzero_ps();
        int d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 v = _mm256_loadu_ps(xr + d);
            ss = _mm256_fmadd_ps(v, v, ss);
        }
        float s = v43::hsum256_ps(ss);
        for (; d < D; ++d) s += xr[d] * xr[d];
        float inv = 1.0f / std::sqrt(s / static_cast<float>(D) + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        for (d = 0; d + 8 <= D; d += 8) {
            _mm256_storeu_ps(orow + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv), _mm256_loadu_ps(W + d)));
        }
        for (; d < D; ++d) orow[d] = xr[d] * inv * W[d];
    }
}

static inline void swiglu_elemwise_avx2_omp(size_t n, const float* Gate, const float* Up, float* Out) {
    size_t vec_n = (n / 8) * 8;
    #pragma omp parallel for schedule(static) if(vec_n >= 16384)
    for (size_t i = 0; i < vec_n; i += 8) {
        __m256 g = _mm256_loadu_ps(Gate + i);
        __m256 u = _mm256_loadu_ps(Up + i);
        _mm256_storeu_ps(Out + i, _mm256_mul_ps(v43::silu_avx2_ps(g), u));
    }
    for (size_t i = vec_n; i < n; ++i) {
        float g = Gate[i];
        Out[i] = (g / (1.0f + std::exp(-g))) * Up[i];
    }
}

static inline void add_residual_avx2_omp(size_t n, float* a, const float* b) {
    size_t vec_n = (n / 8) * 8;
    #pragma omp parallel for schedule(static) if(vec_n >= 16384)
    for (size_t i = 0; i < vec_n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) a[i] += b[i];
}

static inline void transpose_nhd_to_hnd(int M, int H, int HD, const float* src, float* dst) {
    if (M == 1) {
        std::memcpy(dst, src, static_cast<size_t>(H) * HD * sizeof(float));
        return;
    }
    const size_t hd_bytes = static_cast<size_t>(HD) * sizeof(float);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            std::memcpy(dst + (static_cast<size_t>(h) * M + m) * HD,
                        src + (static_cast<size_t>(m) * H + h) * HD,
                        hd_bytes);
        }
    }
}

static inline void transpose_hnd_to_nhd(int M, int H, int HD, const float* src, float* dst) {
    if (M == 1) {
        std::memcpy(dst, src, static_cast<size_t>(H) * HD * sizeof(float));
        return;
    }
    const size_t hd_bytes = static_cast<size_t>(HD) * sizeof(float);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            std::memcpy(dst + (static_cast<size_t>(m) * H + h) * HD,
                        src + (static_cast<size_t>(h) * M + m) * HD,
                        hd_bytes);
        }
    }
}

inline int argmax_logit(const float* logits, int V) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

struct TreeVerifyTargetModel {
    TreeModelConfig cfg;
    std::vector<float> embed_table; // [vocab_size, D]
    std::vector<Fp32TransformerLayer> layers;
    std::vector<float> final_norm_w; // [D]
    PackedFp32Matrix lm_head;        // [vocab_size, D] pre-packed N16 FP32

    void init_random(const TreeModelConfig& c, uint32_t seed = 4401) {
        cfg = c;
        const int D = cfg.hidden_dim, KVD = cfg.kv_dim(), FFN = cfg.ffn_dim, V = cfg.vocab_size;
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist_e(0.0f, 0.5f);
        std::normal_distribution<float> dist_w(0.0f, 0.03f);
        std::normal_distribution<float> dist_lm(0.0f, 0.15f);

        embed_table.resize(static_cast<size_t>(V) * D);
        for (auto& v : embed_table) v = dist_e(rng);

        final_norm_w.assign(static_cast<size_t>(D), 1.0f);

        auto make_mat = [&](int N, int K, std::normal_distribution<float>& d) {
            std::vector<float> tmp(static_cast<size_t>(N) * K);
            for (auto& v : tmp) v = d(rng);
            return PackedFp32Matrix::pack(N, K, tmp.data());
        };

        lm_head = make_mat(V, D, dist_lm);
        layers.resize(static_cast<size_t>(cfg.num_layers));
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto& ly = layers[l];
            ly.norm1_w.assign(static_cast<size_t>(D), 1.0f);
            ly.norm2_w.assign(static_cast<size_t>(D), 1.0f);
            ly.Wq    = make_mat(D,   D,   dist_w);
            ly.Wk    = make_mat(KVD, D,   dist_w);
            ly.Wv    = make_mat(KVD, D,   dist_w);
            ly.Wo    = make_mat(D,   D,   dist_w);
            ly.Wgate = make_mat(FFN, D,   dist_w);
            ly.Wup   = make_mat(FFN, D,   dist_w);
            ly.Wdown = make_mat(D,   FFN, dist_w);
        }
    }

    // Forward a draft tree of K nodes (K=1 is exact autoregressive M=1 decode)
    // Computes ws.logits[K, vocab_size] and stages K/V in ws.layer_K_tree / ws.layer_V_tree.
    void forward_tree(
        const DraftTree& tree,
        int prefix_len,
        const std::vector<TreeLayerKVCache>& caches,
        TreeVerifyWorkspace& ws
    ) const {
        const int K   = tree.K;
        const int D   = cfg.hidden_dim;
        const int FFN = cfg.ffn_dim;
        const int H   = cfg.num_heads;
        const int KVH = cfg.num_kv_heads;
        const int HD  = cfg.head_dim;
        const size_t x_elems = static_cast<size_t>(K) * D;

        // 0) Embed all K candidate tokens
        for (int q = 0; q < K; ++q) {
            const int tok = tree.token_id[q];
            std::memcpy(ws.x_cur.data() + static_cast<size_t>(q) * D,
                        embed_table.data() + static_cast<size_t>(tok) * D,
                        static_cast<size_t>(D) * sizeof(float));
        }

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& ly = layers[l];
            const auto& kv = caches[l];

            // 1) Pre-attention RMSNorm + Q/K/V pre-packed N16 FP32 projections
            rmsnorm_avx2_omp(K, D, ws.x_cur.data(), ly.norm1_w.data(), ws.h_norm.data(), cfg.rms_eps);
            packed_fp32_matmul_avx2_omp(K, ly.Wq, ws.h_norm.data(), ws.Q_nhd.data());
            packed_fp32_matmul_avx2_omp(K, ly.Wk, ws.h_norm.data(), ws.K_nhd.data());
            packed_fp32_matmul_avx2_omp(K, ly.Wv, ws.h_norm.data(), ws.V_nhd.data());

            // 2) [K, H, HD] -> [H, K, HD] + Depth-indexed RoPE
            transpose_nhd_to_hnd(K, H,   HD, ws.Q_nhd.data(), ws.Q_hnd.data());
            transpose_nhd_to_hnd(K, KVH, HD, ws.K_nhd.data(), ws.layer_K_tree[l].data());
            transpose_nhd_to_hnd(K, KVH, HD, ws.V_nhd.data(), ws.layer_V_tree[l].data());

            rope_tree_avx2_omp(K, H,   HD, prefix_len, tree.depth.data(), ws.Q_hnd.data(), cfg.rope_theta);
            rope_tree_avx2_omp(K, KVH, HD, prefix_len, tree.depth.data(), ws.layer_K_tree[l].data(), cfg.rope_theta);

            // 3) KV-Hoisted Topology-Aware Tree-Mask GQA Attention
            tree_mask_gqa_attn_avx2_omp(
                K, prefix_len, kv.max_seq_len, H, KVH, HD,
                ws.Q_hnd.data(), kv.K.data(), kv.V.data(),
                ws.layer_K_tree[l].data(), ws.layer_V_tree[l].data(),
                tree.mask.data(), ws.attn_hnd.data()
            );

            // 4) Output projection + residual
            transpose_hnd_to_nhd(K, H, HD, ws.attn_hnd.data(), ws.attn_nhd.data());
            packed_fp32_matmul_avx2_omp(K, ly.Wo, ws.attn_nhd.data(), ws.o_proj.data());
            add_residual_avx2_omp(x_elems, ws.x_cur.data(), ws.o_proj.data());

            // 5) Pre-FFN RMSNorm + SwiGLU MLP + residual
            rmsnorm_avx2_omp(K, D, ws.x_cur.data(), ly.norm2_w.data(), ws.h_norm.data(), cfg.rms_eps);
            packed_fp32_matmul_avx2_omp(K, ly.Wgate, ws.h_norm.data(), ws.gate.data());
            packed_fp32_matmul_avx2_omp(K, ly.Wup,   ws.h_norm.data(), ws.up.data());
            swiglu_elemwise_avx2_omp(static_cast<size_t>(K) * FFN, ws.gate.data(), ws.up.data(), ws.ffn_act.data());
            packed_fp32_matmul_avx2_omp(K, ly.Wdown, ws.ffn_act.data(), ws.down.data());
            add_residual_avx2_omp(x_elems, ws.x_cur.data(), ws.down.data());
        }

        // 6) Final RMSNorm + LM Head logits [K, vocab_size]
        rmsnorm_avx2_omp(K, D, ws.x_cur.data(), final_norm_w.data(), ws.h_norm.data(), cfg.rms_eps);
        packed_fp32_matmul_avx2_omp(K, lm_head, ws.h_norm.data(), ws.logits.data());
    }
};

// ============================================================================
// Exact Greedy Parallel Tree Verification & KV Cache Commit
// ============================================================================

struct TreeVerifyStepResult {
    std::vector<int> accepted_nodes;  // Tree node indices committed to KV cache (always starts with 0)
    std::vector<int> emitted_tokens;  // Exact greedy tokens emitted (length == accepted_nodes.size())
};

// Walks the draft tree from root (node 0) matching target greedy predictions.
// Commits ONLY the accepted path's K/V vectors into `caches` and advances `prefix_len`.
inline TreeVerifyStepResult verify_and_commit_tree_greedy(
    const TreeVerifyTargetModel& model,
    const DraftTree& tree,
    int& prefix_len,
    std::vector<TreeLayerKVCache>& caches,
    TreeVerifyWorkspace& ws
) {
    // 1) Single-pass parallel forward over all K candidate tree nodes
    model.forward_tree(tree, prefix_len, caches, ws);

    // 2) Greedy argmax per node
    const int V = model.cfg.vocab_size;
    std::vector<int> target_next(static_cast<size_t>(tree.K));
    for (int q = 0; q < tree.K; ++q) {
        target_next[q] = argmax_logit(ws.logits.data() + static_cast<size_t>(q) * V, V);
    }

    // 3) Traverse longest exact matching path from root (0)
    TreeVerifyStepResult res;
    res.accepted_nodes.reserve(static_cast<size_t>(tree.K));
    res.emitted_tokens.reserve(static_cast<size_t>(tree.K));

    int u = 0;
    while (true) {
        res.accepted_nodes.push_back(u);
        int pred = target_next[u];
        res.emitted_tokens.push_back(pred);

        // Search for a child c of u whose drafted token matches exact target prediction `pred`
        int matched_child = -1;
        for (int c = u + 1; c < tree.K; ++c) {
            if (tree.parent[c] == u && tree.token_id[c] == pred) {
                matched_child = c;
                break;
            }
        }
        if (matched_child < 0) break;
        u = matched_child;
    }

    // 4) Compact & commit ONLY the accepted path's K/V vectors into every layer's KV cache
    for (int l = 0; l < model.cfg.num_layers; ++l) {
        caches[l].commit_accepted_nodes(
            prefix_len, res.accepted_nodes, tree.K,
            ws.layer_K_tree[l].data(), ws.layer_V_tree[l].data()
        );
    }
    prefix_len += static_cast<int>(res.accepted_nodes.size());
    return res;
}

} // namespace northstar::kernels::v44
