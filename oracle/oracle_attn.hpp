#pragma once
// Exact FP64-accumulated reference oracle and naive unfused 3-pass FP32 baseline
// for NorthStar-Kernel Track B:
//   1) Grouped-Query Attention (GQA) with optional causal masking
//   2) Llama-3 style half-rotated Rotary Position Embeddings (RoPE)
//
// Tensor layouts (head-major / HND):
//   Q:   [num_heads,    seq_q,  head_dim]
//   K:   [num_kv_heads, seq_kv, head_dim]
//   V:   [num_kv_heads, seq_kv, head_dim]
//   Out: [num_heads,    seq_q,  head_dim]
//   X (RoPE): [num_heads, seq_len, head_dim]

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace northstar::oracle {

// Exact FP64-accumulated reference for Grouped-Query Attention (GQA).
// When causal=true, query index q attends to keys k <= (seq_kv - seq_q + q),
// which naturally handles both decode (seq_q=1, attends to all seq_kv)
// and prefill (seq_q==seq_kv, lower-triangular k <= q).
inline void ref_gqa_attention(
    int seq_q, int seq_kv,
    int num_heads, int num_kv_heads, int head_dim,
    const float* Q, const float* K, const float* V,
    float* Out, bool causal
) {
    const int group_size = num_heads / num_kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> scores(static_cast<size_t>(seq_kv));

    for (int h = 0; h < num_heads; ++h) {
        const int kv_h = h / group_size;
        const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;

        for (int q = 0; q < seq_q; ++q) {
            const float* q_vec = Q + (static_cast<size_t>(h) * seq_q + q) * head_dim;
            float* o_vec = Out + (static_cast<size_t>(h) * seq_q + q) * head_dim;

            const int max_k = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q) : (seq_kv - 1);

            double max_s = -std::numeric_limits<double>::infinity();
            for (int k = 0; k <= max_k; ++k) {
                const float* k_vec = K_h + static_cast<size_t>(k) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
                }
                double s = dot * scale;
                scores[k] = s;
                if (s > max_s) max_s = s;
            }

            double sum_exp = 0.0;
            for (int k = 0; k <= max_k; ++k) {
                double e = std::exp(scores[k] - max_s);
                scores[k] = e;
                sum_exp += e;
            }
            const double inv_sum = 1.0 / sum_exp;

            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int k = 0; k <= max_k; ++k) {
                    const float* v_vec = V_h + static_cast<size_t>(k) * head_dim;
                    acc += (scores[k] * inv_sum) * static_cast<double>(v_vec[d]);
                }
                o_vec[d] = static_cast<float>(acc);
            }
        }
    }
}

// Exact FP64-accumulated reference for Llama-3 style half-rotated RoPE in-place.
// X has shape [num_heads, seq_len, head_dim].
inline void ref_rope_inplace(
    int seq_len, int num_heads, int head_dim, int pos_offset,
    float* X, float theta = 500000.0f
) {
    const int half = head_dim / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta),
                                     static_cast<double>(2 * i) / static_cast<double>(head_dim));
    }

    for (int h = 0; h < num_heads; ++h) {
        for (int t = 0; t < seq_len; ++t) {
            const double pos = static_cast<double>(pos_offset + t);
            float* row = X + (static_cast<size_t>(h) * seq_len + t) * head_dim;
            for (int i = 0; i < half; ++i) {
                const double angle = pos * inv_freq[i];
                const double c = std::cos(angle);
                const double s = std::sin(angle);
                const double x0 = static_cast<double>(row[i]);
                const double x1 = static_cast<double>(row[i + half]);
                row[i]        = static_cast<float>(x0 * c - x1 * s);
                row[i + half] = static_cast<float>(x0 * s + x1 * c);
            }
        }
    }
}

// Naive unfused 3-pass FP32 GQA attention baseline (4T OpenMP across heads).
// Materializes the full [num_heads, seq_q, seq_kv] score matrix in RAM:
//   Pass 1: S = (Q @ K^T) / sqrt(head_dim) + causal mask
//   Pass 2: P = softmax(S) in-place
//   Pass 3: Out = P @ V
inline void naive_gqa_attention_fp32(
    int seq_q, int seq_kv,
    int num_heads, int num_kv_heads, int head_dim,
    const float* Q, const float* K, const float* V,
    float* Out, bool causal
) {
    const int group_size = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t head_scores_size = static_cast<size_t>(seq_q) * seq_kv;
    std::vector<float> scores(static_cast<size_t>(num_heads) * head_scores_size);

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < num_heads; ++h) {
        const int kv_h = h / group_size;
        const float* Q_h = Q + static_cast<size_t>(h) * seq_q * head_dim;
        const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        float* O_h = Out + static_cast<size_t>(h) * seq_q * head_dim;
        float* S_h = scores.data() + static_cast<size_t>(h) * head_scores_size;

        // Pass 1: Materialize full [seq_q, seq_kv] score matrix with causal mask
        for (int q = 0; q < seq_q; ++q) {
            const float* q_vec = Q_h + static_cast<size_t>(q) * head_dim;
            float* s_row = S_h + static_cast<size_t>(q) * seq_kv;
            const int max_k = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q) : (seq_kv - 1);
            for (int k = 0; k <= max_k; ++k) {
                const float* k_vec = K_h + static_cast<size_t>(k) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_vec[d] * k_vec[d];
                }
                s_row[k] = dot * scale;
            }
            for (int k = max_k + 1; k < seq_kv; ++k) {
                s_row[k] = -std::numeric_limits<float>::infinity();
            }
        }

        // Pass 2: Softmax over materialized [seq_q, seq_kv] matrix
        for (int q = 0; q < seq_q; ++q) {
            float* s_row = S_h + static_cast<size_t>(q) * seq_kv;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < seq_kv; ++k) {
                if (s_row[k] > max_s) max_s = s_row[k];
            }
            float sum_exp = 0.0f;
            for (int k = 0; k < seq_kv; ++k) {
                float e = std::exp(s_row[k] - max_s);
                s_row[k] = e;
                sum_exp += e;
            }
            const float inv_sum = 1.0f / sum_exp;
            for (int k = 0; k < seq_kv; ++k) {
                s_row[k] *= inv_sum;
            }
        }

        // Pass 3: Multiply materialized probabilities P[seq_q, seq_kv] by V[seq_kv, head_dim]
        for (int q = 0; q < seq_q; ++q) {
            const float* p_row = S_h + static_cast<size_t>(q) * seq_kv;
            float* o_vec = O_h + static_cast<size_t>(q) * head_dim;
            for (int d = 0; d < head_dim; ++d) o_vec[d] = 0.0f;
            for (int k = 0; k < seq_kv; ++k) {
                const float p = p_row[k];
                if (p == 0.0f) continue;
                const float* v_vec = V_h + static_cast<size_t>(k) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    o_vec[d] += p * v_vec[d];
                }
            }
        }
    }
}

} // namespace northstar::oracle
