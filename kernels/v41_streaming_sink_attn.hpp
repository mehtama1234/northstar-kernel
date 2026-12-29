#pragma once
// v41_streaming_sink_attn:
// O(1)-Memory Infinite-Context StreamingLLM / Mistral Sliding-Window + Attention-Sink
// Grouped-Query Attention (GQA) Decode Kernel (AVX2 + FMA + OpenMP).
//
// Algorithm (Xiao et al., ICLR 2024 "Efficient Streaming Language Models with Attention Sinks"):
//   - Pins `n_sinks` initial tokens (default 4) permanently at slots [0 .. n_sinks - 1].
//   - Maintains a circular ring buffer of `window_size` recent tokens at slots
//     [n_sinks .. n_sinks + window_size - 1].
//   - Total KV cache capacity is strictly O(1): `C = n_sinks + window_size` slots per KV head,
//     completely independent of total stream length `stream_pos` (4K, 16K, 64K, 128K, 1M+).
//   - Applies exact StreamingLLM cache-relative RoPE re-indexing:
//       * Active tokens in chronological order receive cache-relative positions `0 .. active_len - 1`.
//       * Current query Q receives relative position `active_len - 1`.
//       * Cached FP64-precomputed cos/sin table for [0 .. C - 1] eliminates transcendental calls
//         from the decode hot loop and prevents FP32 phase drift at 128K+ positions.
//   - Decomposes the ring buffer into at most 3 contiguous physical segments (sinks, ring tail,
//     ring head) with zero modulo in the inner loop.
//   - Fused GQA multi-head reuse (4-Q / 3-Q / 2-Q / 1-Q) loads & rotates each K vector once per
//     GQA group and computes online-softmax FlashAttention in L1 tiles of Bc = 64.
//   - Full arbitrary-shape & wrap-around support (odd window_size, odd head counts, n_sinks=0,
//     wrap-around boundaries) — ASan + UBSan clean.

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

namespace northstar::kernels::v41 {

constexpr int STREAMING_BC = 64;

// Precomputed RoPE cos/sin table for cache-relative positions [0 .. max_pos - 1].
struct RelRopeTable {
    int max_pos = 0;
    int head_dim = 0;
    float theta = 0.0f;
    std::vector<float> cos_tab; // [max_pos, head_dim / 2]
    std::vector<float> sin_tab; // [max_pos, head_dim / 2]

    void ensure(int req_max_pos, int req_head_dim, float req_theta) {
        if (max_pos >= req_max_pos && head_dim == req_head_dim && theta == req_theta) {
            return;
        }
        max_pos = std::max(req_max_pos, 1);
        head_dim = req_head_dim;
        theta = req_theta;
        const int half = head_dim / 2;
        cos_tab.resize(static_cast<size_t>(max_pos) * half);
        sin_tab.resize(static_cast<size_t>(max_pos) * half);

        std::vector<double> inv_freq(half);
        for (int i = 0; i < half; ++i) {
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta), (2.0 * i) / static_cast<double>(head_dim));
        }
        for (int p = 0; p < max_pos; ++p) {
            float* c_row = cos_tab.data() + static_cast<size_t>(p) * half;
            float* s_row = sin_tab.data() + static_cast<size_t>(p) * half;
            const double pd = static_cast<double>(p);
            for (int i = 0; i < half; ++i) {
                const double angle = pd * inv_freq[i];
                c_row[i] = static_cast<float>(std::cos(angle));
                s_row[i] = static_cast<float>(std::sin(angle));
            }
        }
    }
};

// Apply Llama-3 half-rotated RoPE to a single vector `src[D]` -> `dst[D]` using precomputed cos/sin.
inline void apply_rope_vec_avx2(
    const float* __restrict src,
    float* __restrict dst,
    const float* __restrict cos_row,
    const float* __restrict sin_row,
    int head_dim
) {
    const int half = head_dim / 2;
    const float* s0 = src;
    const float* s1 = src + half;
    float* d0 = dst;
    float* d1 = dst + half;

    int i = 0;
    for (; i + 8 <= half; i += 8) {
        __m256 x0 = _mm256_loadu_ps(s0 + i);
        __m256 x1 = _mm256_loadu_ps(s1 + i);
        __m256 cv = _mm256_loadu_ps(cos_row + i);
        __m256 sv = _mm256_loadu_ps(sin_row + i);
        __m256 y0 = _mm256_fmsub_ps(x0, cv, _mm256_mul_ps(x1, sv));
        __m256 y1 = _mm256_fmadd_ps(x0, sv, _mm256_mul_ps(x1, cv));
        _mm256_storeu_ps(d0 + i, y0);
        _mm256_storeu_ps(d1 + i, y1);
    }
    for (; i < half; ++i) {
        const float x0 = s0[i];
        const float x1 = s1[i];
        const float c = cos_row[i];
        const float s = sin_row[i];
        d0[i] = x0 * c - x1 * s;
        d1[i] = x0 * s + x1 * c;
    }
}

// Compute physical cache slot where token at `stream_pos` is written.
inline int streaming_write_slot(int n_sinks, int window_size, int stream_pos) {
    if (stream_pos < n_sinks) {
        return stream_pos;
    }
    return n_sinks + ((stream_pos - n_sinks) % window_size);
}

// Compute physical cache slot for logical chronological index `idx in [0, active_len)`.
inline int streaming_logical_to_phys_slot(
    int n_sinks, int window_size, int stream_pos, int idx
) {
    const int total_tokens = stream_pos + 1;
    const int cap = n_sinks + window_size;
    if (idx < n_sinks || total_tokens <= cap) {
        return idx;
    }
    const int ring_start = (total_tokens - window_size - n_sinks) % window_size;
    return n_sinks + ((ring_start + (idx - n_sinks)) % window_size);
}

// Append one token's K/V into the O(1) sink+ring-buffer KV cache.
inline void streaming_kv_append(
    int num_kv_heads,
    int head_dim,
    int n_sinks,
    int window_size,
    int stream_pos,
    const float* __restrict K_new, // [num_kv_heads, head_dim]
    const float* __restrict V_new, // [num_kv_heads, head_dim]
    float* __restrict K_cache,     // [num_kv_heads, n_sinks + window_size, head_dim]
    float* __restrict V_cache      // [num_kv_heads, n_sinks + window_size, head_dim]
) {
    const int cap = n_sinks + window_size;
    const int slot = streaming_write_slot(n_sinks, window_size, stream_pos);
    const size_t bytes = static_cast<size_t>(head_dim) * sizeof(float);
    for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
        const size_t dst_off = (static_cast<size_t>(kv_h) * cap + slot) * head_dim;
        const size_t src_off = static_cast<size_t>(kv_h) * head_dim;
        std::memcpy(K_cache + dst_off, K_new + src_off, bytes);
        std::memcpy(V_cache + dst_off, V_new + src_off, bytes);
    }
}

namespace detail {

inline void dot2q_1k_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict k,
    int D,
    float& out0, float& out1
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps();
    __m256 b1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        __m256 kv0 = _mm256_loadu_ps(k + d);
        __m256 kv1 = _mm256_loadu_ps(k + d + 8);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d),     kv0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8), kv1, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d),     kv0, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 8), kv1, b1);
    }
    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    for (; d + 8 <= D; d += 8) {
        __m256 kv = _mm256_loadu_ps(k + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
    }
    out0 = northstar::kernels::v1::hsum256_ps(a0);
    out1 = northstar::kernels::v1::hsum256_ps(a1);
    for (; d < D; ++d) {
        const float kd = k[d];
        out0 += q0[d] * kd;
        out1 += q1[d] * kd;
    }
}

inline void scale_avx2(float* __restrict a, float alpha, int D) {
    const __m256 va = _mm256_set1_ps(alpha);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        _mm256_storeu_ps(a + d, _mm256_mul_ps(_mm256_loadu_ps(a + d), va));
    }
    for (; d < D; ++d) a[d] *= alpha;
}

inline void axpy_avx2(float* __restrict a, float w, const float* __restrict v, int D) {
    const __m256 vw = _mm256_set1_ps(w);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        _mm256_storeu_ps(a + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(a + d)));
    }
    for (; d < D; ++d) a[d] += w * v[d];
}

inline void axpy2_1v_avx2(
    float* __restrict a0, float* __restrict a1,
    float w0, float w1,
    const float* __restrict v, int D
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 vv = _mm256_loadu_ps(v + d);
        _mm256_storeu_ps(a0 + d, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(a0 + d)));
        _mm256_storeu_ps(a1 + d, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(a1 + d)));
    }
    for (; d < D; ++d) {
        const float vd = v[d];
        a0[d] += w0 * vd;
        a1[d] += w1 * vd;
    }
}

inline void axpy3_1v_avx2(
    float* __restrict a0, float* __restrict a1, float* __restrict a2,
    float w0, float w1, float w2,
    const float* __restrict v, int D
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 vv = _mm256_loadu_ps(v + d);
        _mm256_storeu_ps(a0 + d, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(a0 + d)));
        _mm256_storeu_ps(a1 + d, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(a1 + d)));
        _mm256_storeu_ps(a2 + d, _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(a2 + d)));
    }
    for (; d < D; ++d) {
        const float vd = v[d];
        a0[d] += w0 * vd;
        a1[d] += w1 * vd;
        a2[d] += w2 * vd;
    }
}

inline void axpy4_1v_avx2(
    float* __restrict a0, float* __restrict a1, float* __restrict a2, float* __restrict a3,
    float w0, float w1, float w2, float w3,
    const float* __restrict v, int D
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 vv = _mm256_loadu_ps(v + d);
        _mm256_storeu_ps(a0 + d, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(a0 + d)));
        _mm256_storeu_ps(a1 + d, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(a1 + d)));
        _mm256_storeu_ps(a2 + d, _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(a2 + d)));
        _mm256_storeu_ps(a3 + d, _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(a3 + d)));
    }
    for (; d < D; ++d) {
        const float vd = v[d];
        a0[d] += w0 * vd;
        a1[d] += w1 * vd;
        a2[d] += w2 * vd;
        a3[d] += w3 * vd;
    }
}

struct PhysSegment {
    int phys_start;
    int rel_start;
    int count;
};

// Decompose active logical tokens [0 .. active_len - 1] into <= 3 contiguous physical segments.
inline int build_phys_segments(
    int n_sinks,
    int window_size,
    int stream_pos,
    PhysSegment segs[3]
) {
    const int total_tokens = stream_pos + 1;
    const int cap = n_sinks + window_size;
    int n_segs = 0;
    if (total_tokens <= cap) {
        // Linear prefix [0 .. total_tokens - 1], not wrapped yet.
        segs[n_segs++] = {0, 0, total_tokens};
        return n_segs;
    }
    // Wrapped: sinks [0 .. n_sinks - 1], then ring tail [ring_start .. window_size - 1],
    // then ring head [0 .. ring_start - 1].
    if (n_sinks > 0) {
        segs[n_segs++] = {0, 0, n_sinks};
    }
    const int ring_start = (total_tokens - window_size - n_sinks) % window_size;
    const int tail_len = window_size - ring_start;
    segs[n_segs++] = {n_sinks + ring_start, n_sinks, tail_len};
    if (ring_start > 0) {
        segs[n_segs++] = {n_sinks, n_sinks + tail_len, ring_start};
    }
    return n_segs;
}

// Compute GQA decode for a contiguous chunk of `q_count` query heads (1..4) sharing one KV head.
inline void decode_qchunk_streaming_avx2(
    int q_count,
    const float* const q_ptrs[4],
    const float* __restrict k_head, // [cap, head_dim]
    const float* __restrict v_head, // [cap, head_dim]
    const PhysSegment* segs,
    int n_segs,
    int head_dim,
    float scale,
    bool apply_rope,
    const float* __restrict cos_tab,
    const float* __restrict sin_tab,
    float* const out_ptrs[4]
) {
    const int half = head_dim / 2;
    alignas(32) float acc_stack[4][256];
    std::vector<float> acc_heap;
    float* acc[4];
    if (head_dim <= 256) {
        for (int g = 0; g < q_count; ++g) {
            acc[g] = acc_stack[g];
            std::memset(acc[g], 0, static_cast<size_t>(head_dim) * sizeof(float));
        }
    } else {
        acc_heap.assign(static_cast<size_t>(q_count) * head_dim, 0.0f);
        for (int g = 0; g < q_count; ++g) {
            acc[g] = acc_heap.data() + static_cast<size_t>(g) * head_dim;
        }
    }

    alignas(32) float k_rot_stack[256];
    std::vector<float> k_rot_heap;
    float* k_rot = k_rot_stack;
    if (apply_rope && head_dim > 256) {
        k_rot_heap.resize(static_cast<size_t>(head_dim));
        k_rot = k_rot_heap.data();
    }

    float m_val[4];
    float l_val[4];
    for (int g = 0; g < q_count; ++g) {
        m_val[g] = -std::numeric_limits<float>::infinity();
        l_val[g] = 0.0f;
    }

    alignas(32) float scores[4][STREAMING_BC];
    alignas(32) float weights[4][STREAMING_BC];

    for (int s = 0; s < n_segs; ++s) {
        const int p0 = segs[s].phys_start;
        const int r0 = segs[s].rel_start;
        const int seg_len = segs[s].count;

        for (int off = 0; off < seg_len; off += STREAMING_BC) {
            const int bc = std::min(STREAMING_BC, seg_len - off);
            float blk_max[4];
            for (int g = 0; g < q_count; ++g) {
                blk_max[g] = -std::numeric_limits<float>::infinity();
            }

            // Step 1: Load (and optionally RoPE-rotate) each K once, dot against all q_count heads.
            for (int j = 0; j < bc; ++j) {
                const int phys = p0 + off + j;
                const float* k_raw = k_head + static_cast<size_t>(phys) * head_dim;
                const float* k_vec = k_raw;
                if (apply_rope) {
                    const int rel = r0 + off + j;
                    apply_rope_vec_avx2(
                        k_raw,
                        k_rot,
                        cos_tab + static_cast<size_t>(rel) * half,
                        sin_tab + static_cast<size_t>(rel) * half,
                        head_dim
                    );
                    k_vec = k_rot;
                }

                if (q_count == 4) {
                    float d0, d1, d2, d3;
                    northstar::kernels::v6::dot4q_1k_avx2(
                        q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k_vec, head_dim, d0, d1, d2, d3
                    );
                    const float sc0 = d0 * scale;
                    const float sc1 = d1 * scale;
                    const float sc2 = d2 * scale;
                    const float sc3 = d3 * scale;
                    scores[0][j] = sc0; if (sc0 > blk_max[0]) blk_max[0] = sc0;
                    scores[1][j] = sc1; if (sc1 > blk_max[1]) blk_max[1] = sc1;
                    scores[2][j] = sc2; if (sc2 > blk_max[2]) blk_max[2] = sc2;
                    scores[3][j] = sc3; if (sc3 > blk_max[3]) blk_max[3] = sc3;
                } else if (q_count == 3) {
                    float d0, d1, d2;
                    northstar::kernels::v6::dot3q_1k_avx2(
                        q_ptrs[0], q_ptrs[1], q_ptrs[2], k_vec, head_dim, d0, d1, d2
                    );
                    const float sc0 = d0 * scale;
                    const float sc1 = d1 * scale;
                    const float sc2 = d2 * scale;
                    scores[0][j] = sc0; if (sc0 > blk_max[0]) blk_max[0] = sc0;
                    scores[1][j] = sc1; if (sc1 > blk_max[1]) blk_max[1] = sc1;
                    scores[2][j] = sc2; if (sc2 > blk_max[2]) blk_max[2] = sc2;
                } else if (q_count == 2) {
                    float d0, d1;
                    dot2q_1k_avx2(
                        q_ptrs[0], q_ptrs[1], k_vec, head_dim, d0, d1
                    );
                    const float sc0 = d0 * scale;
                    const float sc1 = d1 * scale;
                    scores[0][j] = sc0; if (sc0 > blk_max[0]) blk_max[0] = sc0;
                    scores[1][j] = sc1; if (sc1 > blk_max[1]) blk_max[1] = sc1;
                } else {
                    const float sc0 = northstar::kernels::v6::dot_avx2(q_ptrs[0], k_vec, head_dim) * scale;
                    scores[0][j] = sc0;
                    if (sc0 > blk_max[0]) blk_max[0] = sc0;
                }
            }

            // Step 2: Online softmax rescale + vectorized exp(scores - new_m).
            for (int g = 0; g < q_count; ++g) {
                const float new_m = std::max(m_val[g], blk_max[g]);
                const float alpha = (m_val[g] == -std::numeric_limits<float>::infinity())
                                        ? 0.0f
                                        : std::exp(m_val[g] - new_m);
                if (alpha != 1.0f) {
                    scale_avx2(acc[g], alpha, head_dim);
                }
                l_val[g] *= alpha;
                m_val[g] = new_m;

                const __m256 vm = _mm256_set1_ps(new_m);
                __m256 vsum = _mm256_setzero_ps();
                int j = 0;
                for (; j + 8 <= bc; j += 8) {
                    __m256 vs = _mm256_sub_ps(_mm256_load_ps(scores[g] + j), vm);
                    __m256 ve = northstar::kernels::v6::avx2_exp_softmax_ps(vs);
                    _mm256_store_ps(weights[g] + j, ve);
                    vsum = _mm256_add_ps(vsum, ve);
                }
                float bsum = northstar::kernels::v1::hsum256_ps(vsum);
                for (; j < bc; ++j) {
                    const float e = std::exp(scores[g][j] - new_m);
                    weights[g][j] = e;
                    bsum += e;
                }
                l_val[g] += bsum;
            }

            // Step 3: Load each V once, accumulate across all q_count heads.
            for (int j = 0; j < bc; ++j) {
                const int phys = p0 + off + j;
                const float* v_vec = v_head + static_cast<size_t>(phys) * head_dim;
                if (q_count == 4) {
                    axpy4_1v_avx2(
                        acc[0], acc[1], acc[2], acc[3],
                        weights[0][j], weights[1][j], weights[2][j], weights[3][j],
                        v_vec, head_dim
                    );
                } else if (q_count == 3) {
                    axpy3_1v_avx2(
                        acc[0], acc[1], acc[2],
                        weights[0][j], weights[1][j], weights[2][j],
                        v_vec, head_dim
                    );
                } else if (q_count == 2) {
                    axpy2_1v_avx2(
                        acc[0], acc[1],
                        weights[0][j], weights[1][j],
                        v_vec, head_dim
                    );
                } else {
                    axpy_avx2(acc[0], weights[0][j], v_vec, head_dim);
                }
            }
        }
    }

    // Step 4: Normalize by 1 / l_val and write out.
    for (int g = 0; g < q_count; ++g) {
        const float inv_l = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv_l);
        int d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            _mm256_storeu_ps(out_ptrs[g] + d, _mm256_mul_ps(_mm256_loadu_ps(acc[g] + d), vinv));
        }
        for (; d < head_dim; ++d) {
            out_ptrs[g][d] = acc[g][d] * inv_l;
        }
    }
}

} // namespace detail

// ============================================================================
// Public Entry Point: StreamingLLM Sink + Sliding-Window GQA Decode Step
// ============================================================================
// Appends (K_new, V_new) at `stream_pos` into the O(1) ring-buffer KV cache
// and computes StreamingLLM GQA decode attention for Q_new with cache-relative
// RoPE re-indexing (if `apply_rope == true`).
inline void streaming_sink_gqa_decode_step_avx2_omp(
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int n_sinks,
    int window_size,
    int stream_pos,
    const float* __restrict Q_new,   // [num_heads, head_dim]
    const float* __restrict K_new,   // [num_kv_heads, head_dim]
    const float* __restrict V_new,   // [num_kv_heads, head_dim]
    float* __restrict K_cache,       // [num_kv_heads, n_sinks + window_size, head_dim]
    float* __restrict V_cache,       // [num_kv_heads, n_sinks + window_size, head_dim]
    float* __restrict Out,           // [num_heads, head_dim]
    float rope_theta = 500000.0f,
    bool apply_rope = true
) {
    if (num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        (num_heads % num_kv_heads) != 0 || n_sinks < 0 || window_size <= 0 ||
        stream_pos < 0 || !Q_new || !K_new || !V_new || !K_cache || !V_cache || !Out) {
        return;
    }
    if (apply_rope && (head_dim % 2) != 0) {
        return;
    }

    const int cap = n_sinks + window_size;
    const int active_len = std::min(stream_pos + 1, cap);
    const int group_size = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // 1. O(1) ring-buffer KV append
    streaming_kv_append(num_kv_heads, head_dim, n_sinks, window_size, stream_pos, K_new, V_new, K_cache, V_cache);

    // 2. Ensure cached RoPE cos/sin table covers [0 .. cap - 1]
    thread_local RelRopeTable rope_tab;
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    if (apply_rope) {
        rope_tab.ensure(cap, head_dim, rope_theta);
        cos_tab = rope_tab.cos_tab.data();
        sin_tab = rope_tab.sin_tab.data();
    }

    // 3. Build <= 3 contiguous physical KV segments
    detail::PhysSegment segs[3];
    const int n_segs = detail::build_phys_segments(n_sinks, window_size, stream_pos, segs);

    const int q_rel_pos = active_len - 1;
    const int half = head_dim / 2;

    // 4. Parallel GQA decode across KV heads
    #pragma omp parallel for schedule(static) if(num_kv_heads >= 2 && active_len >= 32)
    for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
        const float* k_head = K_cache + static_cast<size_t>(kv_h) * cap * head_dim;
        const float* v_head = V_cache + static_cast<size_t>(kv_h) * cap * head_dim;
        const int h_base = kv_h * group_size;

        // Pre-rotate Q vectors for this KV head group into stack/heap buffer if apply_rope
        alignas(32) float q_rot_stack[4][256];
        std::vector<float> q_rot_heap;

        for (int g0 = 0; g0 < group_size; g0 += 4) {
            const int q_cnt = std::min(4, group_size - g0);
            const float* q_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            float* out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};

            if (apply_rope && head_dim > 256) {
                q_rot_heap.resize(static_cast<size_t>(q_cnt) * head_dim);
            }
            for (int g = 0; g < q_cnt; ++g) {
                const int h = h_base + g0 + g;
                const float* q_raw = Q_new + static_cast<size_t>(h) * head_dim;
                out_ptrs[g] = Out + static_cast<size_t>(h) * head_dim;
                if (apply_rope) {
                    float* qr = (head_dim <= 256)
                                    ? q_rot_stack[g]
                                    : (q_rot_heap.data() + static_cast<size_t>(g) * head_dim);
                    apply_rope_vec_avx2(
                        q_raw,
                        qr,
                        cos_tab + static_cast<size_t>(q_rel_pos) * half,
                        sin_tab + static_cast<size_t>(q_rel_pos) * half,
                        head_dim
                    );
                    q_ptrs[g] = qr;
                } else {
                    q_ptrs[g] = q_raw;
                }
            }

            detail::decode_qchunk_streaming_avx2(
                q_cnt, q_ptrs, k_head, v_head, segs, n_segs, head_dim, scale,
                apply_rope, cos_tab, sin_tab, out_ptrs
            );
        }
    }
}

// ============================================================================
// Exact FP64 Reference for StreamingLLM Sink + Sliding-Window GQA Decode
// ============================================================================
// Operates on the already-updated (K_cache, V_cache) at `stream_pos`.
inline void streaming_sink_gqa_decode_ref_fp64(
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int n_sinks,
    int window_size,
    int stream_pos,
    const float* Q_new,
    const float* K_cache,
    const float* V_cache,
    float* Out_ref,
    float rope_theta = 500000.0f,
    bool apply_rope = true
) {
    const int cap = n_sinks + window_size;
    const int active_len = std::min(stream_pos + 1, cap);
    const int group_size = num_heads / num_kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const int half = head_dim / 2;

    auto rope_fp64 = [&](const float* src, int rel_pos, std::vector<double>& dst) {
        dst.resize(static_cast<size_t>(head_dim));
        if (!apply_rope) {
            for (int d = 0; d < head_dim; ++d) dst[d] = static_cast<double>(src[d]);
            return;
        }
        for (int i = 0; i < half; ++i) {
            const double inv_freq = 1.0 / std::pow(static_cast<double>(rope_theta), (2.0 * i) / static_cast<double>(head_dim));
            const double angle = static_cast<double>(rel_pos) * inv_freq;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const double x0 = static_cast<double>(src[i]);
            const double x1 = static_cast<double>(src[i + half]);
            dst[i] = x0 * c - x1 * s;
            dst[i + half] = x0 * s + x1 * c;
        }
    };

    std::vector<double> q_rot, k_rot;
    std::vector<double> scores(static_cast<size_t>(active_len));
    std::vector<double> acc(static_cast<size_t>(head_dim));

    for (int h = 0; h < num_heads; ++h) {
        const int kv_h = h / group_size;
        const float* k_head = K_cache + static_cast<size_t>(kv_h) * cap * head_dim;
        const float* v_head = V_cache + static_cast<size_t>(kv_h) * cap * head_dim;

        rope_fp64(Q_new + static_cast<size_t>(h) * head_dim, active_len - 1, q_rot);

        double max_s = -std::numeric_limits<double>::infinity();
        for (int idx = 0; idx < active_len; ++idx) {
            const int phys = streaming_logical_to_phys_slot(n_sinks, window_size, stream_pos, idx);
            rope_fp64(k_head + static_cast<size_t>(phys) * head_dim, idx, k_rot);
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) dot += q_rot[d] * k_rot[d];
            const double sc = dot * scale;
            scores[idx] = sc;
            if (sc > max_s) max_s = sc;
        }

        double sum_e = 0.0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int idx = 0; idx < active_len; ++idx) {
            const double e = std::exp(scores[idx] - max_s);
            sum_e += e;
            const int phys = streaming_logical_to_phys_slot(n_sinks, window_size, stream_pos, idx);
            const float* v_vec = v_head + static_cast<size_t>(phys) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                acc[d] += e * static_cast<double>(v_vec[d]);
            }
        }
        const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
        float* out_h = Out_ref + static_cast<size_t>(h) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            out_h[d] = static_cast<float>(acc[d] * inv_sum);
        }
    }
}

// Ergonomic stateful wrapper for multi-step streaming decode.
struct StreamingSinkKVCache {
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int n_sinks = 4;
    int window_size = 512;
    float rope_theta = 500000.0f;
    int next_pos = 0;
    std::vector<float> k_cache;
    std::vector<float> v_cache;

    void init(int H, int KVH, int D, int S = 4, int W = 512, float theta = 500000.0f) {
        num_heads = H;
        num_kv_heads = KVH;
        head_dim = D;
        n_sinks = S;
        window_size = W;
        rope_theta = theta;
        next_pos = 0;
        const size_t elems = static_cast<size_t>(num_kv_heads) * (n_sinks + window_size) * head_dim;
        k_cache.assign(elems, 0.0f);
        v_cache.assign(elems, 0.0f);
    }

    size_t kv_bytes() const {
        return (k_cache.size() + v_cache.size()) * sizeof(float);
    }

    void step(const float* Q_new, const float* K_new, const float* V_new, float* Out, bool apply_rope = true) {
        streaming_sink_gqa_decode_step_avx2_omp(
            num_heads, num_kv_heads, head_dim, n_sinks, window_size, next_pos,
            Q_new, K_new, V_new, k_cache.data(), v_cache.data(), Out, rope_theta, apply_rope
        );
        ++next_pos;
    }
};

} // namespace northstar::kernels::v41
