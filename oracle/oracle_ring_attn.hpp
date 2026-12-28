#pragma once
// Track 2 — Context-Parallel (CP=4) Ring Attention & 64K Split-KV FlashDecoding Oracle
//
// Provides:
//   1) ref_global_causal_attn_fp64:
//      Exact FP64-accumulated unsharded global GQA attention reference with optional
//      causal masking (handles both causal prefill seq_q == seq_kv and decode seq_q == 1).
//   2) baseline_global_attn_fp32:
//      Naive single-rank 3-pass FP32 GQA attention baseline (materializes [seq_q, seq_kv]
//      score matrix in RAM; 4T OpenMP across heads for fair comparison).
//   3) verify_ring_attn:
//      Strict verifier checking max_abs_err, max_rel_err, rmse, nrmse, and zero NaN/Inf.
//
// Tensor layouts (head-major / HND):
//   Q:   [H,   seq_q,  HD]
//   K:   [KVH, seq_kv, HD]
//   V:   [KVH, seq_kv, HD]
//   Out: [H,   seq_q,  HD]

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::oracle {

struct RingVerifyResult {
    bool passed;
    double max_abs_err;
    double max_rel_err;
    double rmse;
    double nrmse;
    int64_t nan_or_inf_count;
};

// Exact FP64 unsharded global causal attention oracle.
// When causal=true, query index q attends to keys k <= min(seq_kv - 1, seq_kv - seq_q + q),
// which naturally covers both prefill (seq_q == seq_kv, lower-triangular k <= q)
// and decode (seq_q == 1, attends to all seq_kv tokens).
inline void ref_global_causal_attn_fp64(
    int seq_q, int seq_kv, int H, int KVH, int HD,
    const float* Q, const float* K, const float* V,
    float* Out, bool causal
) {
    const int group_size = H / KVH;
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    const int64_t total_rows = static_cast<int64_t>(H) * seq_q;

    #pragma omp parallel
    {
        std::vector<double> scores(static_cast<size_t>(seq_kv));

        #pragma omp for schedule(dynamic, 1)
        for (int64_t row = 0; row < total_rows; ++row) {
            const int h = static_cast<int>(row / seq_q);
            const int q = static_cast<int>(row % seq_q);
            const int kv_h = h / group_size;

            const float* q_vec = Q + (static_cast<size_t>(h) * seq_q + q) * HD;
            const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * HD;
            const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * HD;
            float* o_vec = Out + (static_cast<size_t>(h) * seq_q + q) * HD;

            const int max_k = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q) : (seq_kv - 1);

            double max_s = -std::numeric_limits<double>::infinity();
            for (int k = 0; k <= max_k; ++k) {
                const float* k_vec = K_h + static_cast<size_t>(k) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) {
                    dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
                }
                const double s = dot * scale;
                scores[k] = s;
                if (s > max_s) max_s = s;
            }

            double sum_exp = 0.0;
            for (int k = 0; k <= max_k; ++k) {
                const double e = std::exp(scores[k] - max_s);
                scores[k] = e;
                sum_exp += e;
            }
            const double inv_sum = 1.0 / sum_exp;

            std::vector<double> acc(static_cast<size_t>(HD), 0.0);
            for (int k = 0; k <= max_k; ++k) {
                const double w = scores[k] * inv_sum;
                const float* v_vec = V_h + static_cast<size_t>(k) * HD;
                for (int d = 0; d < HD; ++d) {
                    acc[d] += w * static_cast<double>(v_vec[d]);
                }
            }
            for (int d = 0; d < HD; ++d) {
                o_vec[d] = static_cast<float>(acc[d]);
            }
        }
    }
}

// Naive single-rank 3-pass FP32 baseline for fair comparison (4T OpenMP across heads).
// Materializes the full [seq_q, seq_kv] score matrix per head in RAM:
//   Pass 1: S = (Q @ K^T) / sqrt(HD) + causal mask
//   Pass 2: P = softmax(S) in-place
//   Pass 3: Out = P @ V
inline void baseline_global_attn_fp32(
    int seq_q, int seq_kv, int H, int KVH, int HD,
    const float* Q, const float* K, const float* V,
    float* Out, bool causal
) {
    const int group_size = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const size_t head_scores_size = static_cast<size_t>(seq_q) * seq_kv;

    #pragma omp parallel
    {
        std::vector<float> S_h(head_scores_size);

        #pragma omp for schedule(static)
        for (int h = 0; h < H; ++h) {
            const int kv_h = h / group_size;
            const float* Q_h = Q + static_cast<size_t>(h) * seq_q * HD;
            const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * HD;
            const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * HD;
            float* O_h = Out + static_cast<size_t>(h) * seq_q * HD;

            // Pass 1: Materialize [seq_q, seq_kv] scores with causal mask
            for (int q = 0; q < seq_q; ++q) {
                const float* q_vec = Q_h + static_cast<size_t>(q) * HD;
                float* s_row = S_h.data() + static_cast<size_t>(q) * seq_kv;
                const int max_k = causal ? std::min(seq_kv - 1, seq_kv - seq_q + q) : (seq_kv - 1);
                for (int k = 0; k <= max_k; ++k) {
                    const float* k_vec = K_h + static_cast<size_t>(k) * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) {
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
                float* s_row = S_h.data() + static_cast<size_t>(q) * seq_kv;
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

            // Pass 3: Multiply materialized probabilities P[seq_q, seq_kv] by V[seq_kv, HD]
            for (int q = 0; q < seq_q; ++q) {
                const float* p_row = S_h.data() + static_cast<size_t>(q) * seq_kv;
                float* o_vec = O_h + static_cast<size_t>(q) * HD;
                for (int d = 0; d < HD; ++d) o_vec[d] = 0.0f;
                for (int k = 0; k < seq_kv; ++k) {
                    const float p = p_row[k];
                    if (p == 0.0f) continue;
                    const float* v_vec = V_h + static_cast<size_t>(k) * HD;
                    for (int d = 0; d < HD; ++d) {
                        o_vec[d] += p * v_vec[d];
                    }
                }
            }
        }
    }
}

// Strict numerical verifier for Ring Attention & Split-KV FlashDecoding
inline RingVerifyResult verify_ring_attn(
    const float* cand,
    const float* ref,
    size_t count,
    double max_abs_tol = 1e-5,
    double nrmse_tol = 1e-6
) {
    RingVerifyResult res{true, 0.0, 0.0, 0.0, 0.0, 0};
    double sq_err_sum = 0.0;
    double sq_ref_sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const float c = cand[i];
        const float r = ref[i];
        if (!std::isfinite(c) || !std::isfinite(r)) {
            res.nan_or_inf_count++;
            res.passed = false;
            continue;
        }
        const double dc = static_cast<double>(c);
        const double dr = static_cast<double>(r);
        const double ae = std::abs(dc - dr);
        const double re = ae / std::max(std::abs(dr), 1e-6);
        if (ae > res.max_abs_err) res.max_abs_err = ae;
        if (re > res.max_rel_err) res.max_rel_err = re;
        sq_err_sum += ae * ae;
        sq_ref_sum += dr * dr;
    }
    res.rmse = count > 0 ? std::sqrt(sq_err_sum / static_cast<double>(count)) : 0.0;
    const double ref_rms = count > 0 ? std::sqrt(sq_ref_sum / static_cast<double>(count)) : 1.0;
    res.nrmse = res.rmse / std::max(ref_rms, 1e-12);

    if (res.nan_or_inf_count > 0 || res.max_abs_err >= max_abs_tol || res.nrmse >= nrmse_tol) {
        res.passed = false;
    }
    return res;
}

} // namespace northstar::oracle
