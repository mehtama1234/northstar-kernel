#pragma once
// v9_moe_grouped_q4_q8:
// Hardware-verified Sparse Mixture-of-Experts (MoE) Top-K FFN Kernel for x86_64 AVX2 + FMA + OpenMP.
//
// Architecture (Mixtral / Qwen-MoE style, e.g. E=8, top_k=2, D=2048, FFN_e=5632):
//   1) Vectorized AVX2+FMA Router Projection:
//        Computes 4 expert logits simultaneously per token so X[m] stays L1d-resident,
//        followed by fast Top-K selection and normalized softmax weights.
//   2) Token-to-Expert Grouping / Bucketing:
//        Permutes all (M * top_k) routed token slots by expert ID e in [0..E-1].
//        All tokens routed to expert e execute as a SINGLE contiguous v5::q4_matmul_avx2_dp
//        batch (reusing expert e's 4-bit Q4_0 weights in L1/L2 across all tokens routed to it,
//        instead of re-streaming weights per token).
//   3) Vectorized AVX2 SwiGLU + Weighted Scatter-Add:
//        Applies AVX2 SiLU(gate) * up with Cody-Waite range-reduced avx2_exp_ps,
//        projects down with v5::q4_matmul_avx2_dp, and scatter-adds weighted expert outputs
//        back into original token order using AVX2 FMA.

#include "../oracle/oracle_q4.hpp"
#include "v5_avx2_l2_dp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v9 {

using northstar::oracle::Q4Block;
using northstar::oracle::Q4_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;
using northstar::kernels::v1::avx2_exp_ps;

// ============================================================================
// Helper 1: AVX2 Vectorized Router Projection + Top-K Selection + Softmax
// ============================================================================
inline void route_tokens_avx2(
    int M, int D, int E, int top_k,
    const float* X,             // [M, D]
    const float* W_router,      // [E, D]
    int* top_expert_ids,        // [M, top_k]
    float* top_expert_weights   // [M, top_k]
) {
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * D;
        alignas(32) float logits_stack[64];
        std::vector<float> logits_heap;
        float* logits = (E <= 64) ? logits_stack : (logits_heap.resize(E), logits_heap.data());

        // Compute 4 expert logits per pass to reuse X[m] in registers / L1d
        int e = 0;
        for (; e + 3 < E; e += 4) {
            const float* w0 = W_router + static_cast<size_t>(e + 0) * D;
            const float* w1 = W_router + static_cast<size_t>(e + 1) * D;
            const float* w2 = W_router + static_cast<size_t>(e + 2) * D;
            const float* w3 = W_router + static_cast<size_t>(e + 3) * D;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps();
            __m256 b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps();
            __m256 b3 = _mm256_setzero_ps();

            int d = 0;
            for (; d + 15 < D; d += 16) {
                __m256 xv0 = _mm256_loadu_ps(x_row + d);
                __m256 xv1 = _mm256_loadu_ps(x_row + d + 8);
                a0 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w0 + d), a0);
                b0 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w0 + d + 8), b0);
                a1 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w1 + d), a1);
                b1 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w1 + d + 8), b1);
                a2 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w2 + d), a2);
                b2 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w2 + d + 8), b2);
                a3 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(w3 + d), a3);
                b3 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(w3 + d + 8), b3);
            }
            float s0 = hsum256_ps(_mm256_add_ps(a0, b0));
            float s1 = hsum256_ps(_mm256_add_ps(a1, b1));
            float s2 = hsum256_ps(_mm256_add_ps(a2, b2));
            float s3 = hsum256_ps(_mm256_add_ps(a3, b3));
            for (; d < D; ++d) {
                const float xv = x_row[d];
                s0 += xv * w0[d];
                s1 += xv * w1[d];
                s2 += xv * w2[d];
                s3 += xv * w3[d];
            }
            logits[e + 0] = s0;
            logits[e + 1] = s1;
            logits[e + 2] = s2;
            logits[e + 3] = s3;
        }
        for (; e < E; ++e) {
            const float* w0 = W_router + static_cast<size_t>(e) * D;
            __m256 a0 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 7 < D; d += 8) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_row + d), _mm256_loadu_ps(w0 + d), a0);
            }
            float s0 = hsum256_ps(a0);
            for (; d < D; ++d) s0 += x_row[d] * w0[d];
            logits[e] = s0;
        }

        int* dst_ids = top_expert_ids + static_cast<size_t>(m) * top_k;
        float* dst_wts = top_expert_weights + static_cast<size_t>(m) * top_k;

        if (top_k == 2) {
            // Fast specialized Top-2 selection (deterministic tie-break: smaller expert id wins)
            int best0 = 0, best1 = 1;
            float val0 = logits[0], val1 = logits[1];
            if (val1 > val0) {
                std::swap(best0, best1);
                std::swap(val0, val1);
            }
            for (int i = 2; i < E; ++i) {
                const float v = logits[i];
                if (v > val0) {
                    best1 = best0;
                    val1 = val0;
                    best0 = i;
                    val0 = v;
                } else if (v > val1) {
                    best1 = i;
                    val1 = v;
                }
            }
            // Normalized softmax over Top-2 logits (val0 >= val1)
            const float e0 = 1.0f;
            const float e1 = std::exp(val1 - val0);
            const float inv_s = 1.0f / (e0 + e1);
            dst_ids[0] = best0;
            dst_ids[1] = best1;
            dst_wts[0] = e0 * inv_s;
            dst_wts[1] = e1 * inv_s;
        } else {
            std::vector<int> idx(E);
            for (int i = 0; i < E; ++i) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                [&](int a, int b) {
                    if (logits[a] != logits[b]) return logits[a] > logits[b];
                    return a < b;
                });
            float max_l = logits[idx[0]];
            float sum_e = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                dst_ids[k] = idx[k];
                dst_wts[k] = std::exp(logits[idx[k]] - max_l);
                sum_e += dst_wts[k];
            }
            const float inv_s = 1.0f / sum_e;
            for (int k = 0; k < top_k; ++k) dst_wts[k] *= inv_s;
        }
    }
}

// ============================================================================
// Helper 2: AVX2 Vectorized SwiGLU: act[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
// ============================================================================
inline void avx2_swiglu(size_t count, const float* gate, const float* up, float* act) {
    const size_t vec_end = count & ~static_cast<size_t>(7);
    #pragma omp parallel for schedule(static) if(count >= 16384)
    for (size_t i = 0; i < vec_end; i += 8) {
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);
        const __m256 max_neg = _mm256_set1_ps(80.0f);

        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 neg_g = _mm256_min_ps(_mm256_sub_ps(zero, g), max_neg);
        __m256 denom = _mm256_add_ps(one, avx2_exp_ps(neg_g));
        __m256 silu = _mm256_div_ps(g, denom);
        _mm256_storeu_ps(act + i, _mm256_mul_ps(silu, u));
    }
    for (size_t i = vec_end; i < count; ++i) {
        const float g = gate[i];
        const float neg_g = std::min(-g, 80.0f);
        act[i] = (g / (1.0f + std::exp(neg_g))) * up[i];
    }
}

// ============================================================================
// Helper 3: AVX2 Weighted Scatter-Add: Y_out[m, d] += weight * down[i, d]
// ============================================================================
inline void avx2_weighted_scatter_add(
    int count, int D,
    const int* perm_tok,        // [count] distinct token indices within one expert
    const float* perm_wt,       // [count] routing weights
    const float* down_buf,      // [count, D]
    float* Y_out                // [M, D]
) {
    #pragma omp parallel for schedule(static) if(count >= 4)
    for (int i = 0; i < count; ++i) {
        const int tok = perm_tok[i];
        const float wt = perm_wt[i];
        const float* src = down_buf + static_cast<size_t>(i) * D;
        float* dst = Y_out + static_cast<size_t>(tok) * D;

        const __m256 vw = _mm256_set1_ps(wt);
        int d = 0;
        for (; d + 31 < D; d += 32) {
            __m256 y0 = _mm256_loadu_ps(dst + d + 0);
            __m256 y1 = _mm256_loadu_ps(dst + d + 8);
            __m256 y2 = _mm256_loadu_ps(dst + d + 16);
            __m256 y3 = _mm256_loadu_ps(dst + d + 24);
            y0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 0),  y0);
            y1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 8),  y1);
            y2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 16), y2);
            y3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 24), y3);
            _mm256_storeu_ps(dst + d + 0,  y0);
            _mm256_storeu_ps(dst + d + 8,  y1);
            _mm256_storeu_ps(dst + d + 16, y2);
            _mm256_storeu_ps(dst + d + 24, y3);
        }
        for (; d + 7 < D; d += 8) {
            __m256 y0 = _mm256_loadu_ps(dst + d);
            y0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d), y0);
            _mm256_storeu_ps(dst + d, y0);
        }
        for (; d < D; ++d) {
            dst[d] += wt * src[d];
        }
    }
}

// ============================================================================
// Main Kernel: moe_ffn_q4_avx2_omp
// ============================================================================
inline void moe_ffn_q4_avx2_omp(
    int M, int D, int FFN, int E, int top_k,
    const float* X,                         // [M, D]
    const float* W_router,                  // [E, D] row-major
    const Q4Block* const* W_gate_q4,        // [E] pointers, each [FFN, D/32]
    const Q4Block* const* W_up_q4,          // [E] pointers, each [FFN, D/32]
    const Q4Block* const* W_down_q4,        // [E] pointers, each [D, FFN/32]
    float* Y_out,                           // [M, D]
    int* out_expert_ids = nullptr,          // optional [M, top_k]
    float* out_expert_weights = nullptr     // optional [M, top_k]
) {
    const int total_routed = M * top_k;

    // Reusable scratch buffers (zero heap churn across calls)
    static std::vector<int> top_ids_buf;
    static std::vector<float> top_wts_buf;
    static std::vector<int> counts;
    static std::vector<int> offsets;
    static std::vector<int> write_pos;
    static std::vector<int> perm_tok;
    static std::vector<float> perm_wt;
    static std::vector<float> x_grouped;
    static std::vector<float> gate_buf;
    static std::vector<float> up_buf;
    static std::vector<float> act_buf;
    static std::vector<float> down_buf;

    if (top_ids_buf.size() < static_cast<size_t>(total_routed)) {
        top_ids_buf.resize(total_routed);
        top_wts_buf.resize(total_routed);
        perm_tok.resize(total_routed);
        perm_wt.resize(total_routed);
    }
    int* ids_ptr = out_expert_ids ? out_expert_ids : top_ids_buf.data();
    float* wts_ptr = out_expert_weights ? out_expert_weights : top_wts_buf.data();

    // 1. Vectorized router + Top-K selection + softmax normalization
    route_tokens_avx2(M, D, E, top_k, X, W_router, ids_ptr, wts_ptr);

    // Zero output accumulator
    std::memset(Y_out, 0, static_cast<size_t>(M) * D * sizeof(float));

    // 2. Token-to-expert grouping / bucketing
    counts.assign(E, 0);
    for (int i = 0; i < total_routed; ++i) {
        counts[ids_ptr[i]]++;
    }

    offsets.resize(E + 1);
    offsets[0] = 0;
    int max_bucket = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e + 1] = offsets[e] + counts[e];
        if (counts[e] > max_bucket) max_bucket = counts[e];
    }

    write_pos.assign(offsets.begin(), offsets.begin() + E);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const int slot = m * top_k + k;
            const int e = ids_ptr[slot];
            const int pos = write_pos[e]++;
            perm_tok[pos] = m;
            perm_wt[pos]  = wts_ptr[slot];
        }
    }

    // Ensure scratch buffers fit the largest expert bucket
    const size_t x_need    = static_cast<size_t>(max_bucket) * D;
    const size_t ffn_need  = static_cast<size_t>(max_bucket) * FFN;
    if (x_grouped.size() < x_need) x_grouped.resize(x_need);
    if (gate_buf.size()  < ffn_need) {
        gate_buf.resize(ffn_need);
        up_buf.resize(ffn_need);
        act_buf.resize(ffn_need);
    }
    if (down_buf.size() < x_need) down_buf.resize(x_need);

    // 3. Execute each active expert as a single contiguous v5::q4_matmul_avx2_dp batch
    for (int e = 0; e < E; ++e) {
        const int start = offsets[e];
        const int count = counts[e];
        if (count == 0) continue;

        // Gather tokens routed to expert e (zero-copy when count == 1)
        const float* x_in = nullptr;
        if (count == 1) {
            x_in = X + static_cast<size_t>(perm_tok[start]) * D;
        } else {
            #pragma omp parallel for schedule(static) if(count >= 4)
            for (int i = 0; i < count; ++i) {
                std::memcpy(
                    x_grouped.data() + static_cast<size_t>(i) * D,
                    X + static_cast<size_t>(perm_tok[start + i]) * D,
                    static_cast<size_t>(D) * sizeof(float)
                );
            }
            x_in = x_grouped.data();
        }

        // Batched Gate & Up Q4_0 matmuls reusing expert e's weights across all `count` tokens
        northstar::kernels::v5::q4_matmul_avx2_dp(count, FFN, D, x_in, W_gate_q4[e], gate_buf.data());
        northstar::kernels::v5::q4_matmul_avx2_dp(count, FFN, D, x_in, W_up_q4[e],   up_buf.data());

        // Vectorized AVX2 SwiGLU
        avx2_swiglu(static_cast<size_t>(count) * FFN, gate_buf.data(), up_buf.data(), act_buf.data());

        // Batched Down Q4_0 matmul
        northstar::kernels::v5::q4_matmul_avx2_dp(count, D, FFN, act_buf.data(), W_down_q4[e], down_buf.data());

        // Weighted scatter-add back to original token order
        avx2_weighted_scatter_add(count, D, perm_tok.data() + start, perm_wt.data() + start, down_buf.data(), Y_out);
    }
}

} // namespace northstar::kernels::v9
