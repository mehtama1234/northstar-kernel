#pragma once
// Track 1 (NorthStar-Kernel v12.0) — DeepSeek Native Sparse Attention (NSA)
// Tri-Branch Hardware-Aligned Decode Oracle (Exact FP64)
//
// Implements the exact FP64 reference for DeepSeek NSA decode:
//   - Branch 1 (Compressed Coarse Blocks):
//       K_cmp, V_cmp compressed at stride B_cmp = 64 (16,384 tokens -> 256 coarse tokens).
//       Computes per-head coarse attention O_cmp and group-shared block importance:
//         imp[b] = sum_{g=0}^{G-1} p_cmp[g, b]
//   - Branch 2 (Top-K Fine Block Selection):
//       Selects top K_sel = 16 fine blocks of size B_sel = 64 (16 * 64 = 1,024 tokens)
//       per KV group by group-shared coarse importance score imp[b], then computes exact
//       fine attention O_sel over the selected blocks.
//   - Branch 3 (Sliding Window):
//       Computes exact local attention O_win over the most recent W_win = 512 tokens.
//   - Learned Per-Head Gated Combine:
//       Out[h] = g_cmp[h] * O_cmp[h] + g_sel[h] * O_sel[h] + g_win[h] * O_win[h]
//
// Tensor layouts (head-major / HND, decode seq_q = 1):
//   Q:     [num_heads,    head_dim]
//   K:     [num_kv_heads, seq_kv,  head_dim]
//   V:     [num_kv_heads, seq_kv,  head_dim]
//   K_cmp: [num_kv_heads, num_cmp, head_dim]   where num_cmp = (seq_kv + B_cmp - 1) / B_cmp
//   V_cmp: [num_kv_heads, num_cmp, head_dim]
//   gates: [num_heads,    3]                   (g_cmp, g_sel, g_win)
//   Out:   [num_heads,    head_dim]

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <omp.h>
#include <utility>
#include <vector>

namespace northstar::oracle {

struct NSAConfig {
    int B_cmp = 64;   // Coarse compression block size & stride
    int B_sel = 64;   // Fine selection block size (aligned 1:1 with B_cmp)
    int K_sel = 16;   // Top-K fine blocks selected per KV group
    int W_win = 512;  // Sliding window length (most recent tokens)
};

struct NSAVerifyResult {
    bool passed;
    double max_abs_err;
    double max_rel_err;
    double rmse;
    double nrmse;
    int64_t nan_or_inf_count;
    int topk_matched;
    int topk_total;
    double topk_agreement_pct;
};

// Mean-pool compression helper to construct K_cmp, V_cmp from dense K, V.
// Block b covers fine tokens [b * B_cmp, min((b + 1) * B_cmp, seq_kv)).
inline void compress_kv_blocks_mean(
    int seq_kv, int num_kv_heads, int head_dim, int B_cmp,
    const float* K, const float* V,
    float* K_cmp, float* V_cmp
) {
    const int num_cmp = (seq_kv + B_cmp - 1) / B_cmp;

    #pragma omp parallel for schedule(static)
    for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
        const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        float* Kc_h = K_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;
        float* Vc_h = V_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;

        for (int b = 0; b < num_cmp; ++b) {
            const int t0 = b * B_cmp;
            const int t1 = std::min(t0 + B_cmp, seq_kv);
            const double inv_len = 1.0 / static_cast<double>(t1 - t0);
            float* kc_row = Kc_h + static_cast<size_t>(b) * head_dim;
            float* vc_row = Vc_h + static_cast<size_t>(b) * head_dim;

            for (int d = 0; d < head_dim; ++d) {
                double sk = 0.0;
                double sv = 0.0;
                for (int t = t0; t < t1; ++t) {
                    const size_t idx = static_cast<size_t>(t) * head_dim + d;
                    sk += static_cast<double>(K_h[idx]);
                    sv += static_cast<double>(V_h[idx]);
                }
                kc_row[d] = static_cast<float>(sk * inv_len);
                vc_row[d] = static_cast<float>(sv * inv_len);
            }
        }
    }
}

// Exact FP64 Tri-Branch DeepSeek NSA Decode Reference.
inline void ref_nsa_decode_fp64(
    int seq_kv,
    int num_heads, int num_kv_heads, int head_dim,
    const float* Q,
    const float* K,
    const float* V,
    const float* K_cmp,
    const float* V_cmp,
    const float* gates,
    float* Out,
    const NSAConfig& cfg = NSAConfig{},
    int* selected_blocks_out = nullptr
) {
    const int group_size = num_heads / num_kv_heads;
    const int num_cmp = (seq_kv + cfg.B_cmp - 1) / cfg.B_cmp;
    const int k_sel_eff = std::min(cfg.K_sel, num_cmp);
    const int win_start = std::max(0, seq_kv - cfg.W_win);
    const int win_len = seq_kv - win_start;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

    #pragma omp parallel for schedule(static)
    for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
        const float* K_h = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        const float* V_h = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        const float* Kc_h = K_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;
        const float* Vc_h = V_cmp + static_cast<size_t>(kv_h) * num_cmp * head_dim;

        // ---------------------------------------------------------------------
        // Branch 1: Compressed Coarse Attention + Group-Shared Importance
        // ---------------------------------------------------------------------
        std::vector<std::vector<double>> O_cmp(
            static_cast<size_t>(group_size), std::vector<double>(static_cast<size_t>(head_dim), 0.0));
        std::vector<double> imp(static_cast<size_t>(num_cmp), 0.0);
        std::vector<double> scores_cmp(static_cast<size_t>(num_cmp));

        for (int g = 0; g < group_size; ++g) {
            const int h = kv_h * group_size + g;
            const float* q_vec = Q + static_cast<size_t>(h) * head_dim;

            double max_s = -std::numeric_limits<double>::infinity();
            for (int b = 0; b < num_cmp; ++b) {
                const float* kc_vec = Kc_h + static_cast<size_t>(b) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q_vec[d]) * static_cast<double>(kc_vec[d]);
                }
                const double s = dot * scale;
                scores_cmp[b] = s;
                if (s > max_s) max_s = s;
            }

            double sum_exp = 0.0;
            for (int b = 0; b < num_cmp; ++b) {
                const double e = std::exp(scores_cmp[b] - max_s);
                scores_cmp[b] = e;
                sum_exp += e;
            }
            const double inv_sum = 1.0 / sum_exp;

            for (int b = 0; b < num_cmp; ++b) {
                const double p = scores_cmp[b] * inv_sum;
                imp[b] += p;
                const float* vc_vec = Vc_h + static_cast<size_t>(b) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    O_cmp[g][d] += p * static_cast<double>(vc_vec[d]);
                }
            }
        }

        // Top-K block selection (descending by imp[b], deterministic tie-break by smaller b)
        std::vector<int> blk_order(static_cast<size_t>(num_cmp));
        std::iota(blk_order.begin(), blk_order.end(), 0);
        std::partial_sort(
            blk_order.begin(),
            blk_order.begin() + k_sel_eff,
            blk_order.end(),
            [&imp](int a, int b) {
                if (imp[a] != imp[b]) return imp[a] > imp[b];
                return a < b;
            }
        );

        std::vector<int> sel_blocks(blk_order.begin(), blk_order.begin() + k_sel_eff);
        std::sort(sel_blocks.begin(), sel_blocks.end());

        if (selected_blocks_out != nullptr) {
            for (int i = 0; i < k_sel_eff; ++i) {
                selected_blocks_out[kv_h * k_sel_eff + i] = sel_blocks[i];
            }
        }

        // ---------------------------------------------------------------------
        // Branch 2: Selected Fine Blocks Attention
        // ---------------------------------------------------------------------
        std::vector<int> sel_tokens;
        sel_tokens.reserve(static_cast<size_t>(k_sel_eff) * static_cast<size_t>(cfg.B_sel));
        for (int b : sel_blocks) {
            const int t0 = b * cfg.B_sel;
            const int t1 = std::min(t0 + cfg.B_sel, seq_kv);
            for (int t = t0; t < t1; ++t) {
                sel_tokens.push_back(t);
            }
        }

        std::vector<std::vector<double>> O_sel(
            static_cast<size_t>(group_size), std::vector<double>(static_cast<size_t>(head_dim), 0.0));
        std::vector<double> scores_sel(sel_tokens.size());

        for (int g = 0; g < group_size; ++g) {
            const int h = kv_h * group_size + g;
            const float* q_vec = Q + static_cast<size_t>(h) * head_dim;

            double max_s = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < sel_tokens.size(); ++i) {
                const float* k_vec = K_h + static_cast<size_t>(sel_tokens[i]) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
                }
                const double s = dot * scale;
                scores_sel[i] = s;
                if (s > max_s) max_s = s;
            }

            double sum_exp = 0.0;
            for (size_t i = 0; i < sel_tokens.size(); ++i) {
                const double e = std::exp(scores_sel[i] - max_s);
                scores_sel[i] = e;
                sum_exp += e;
            }
            const double inv_sum = 1.0 / sum_exp;

            for (size_t i = 0; i < sel_tokens.size(); ++i) {
                const double p = scores_sel[i] * inv_sum;
                const float* v_vec = V_h + static_cast<size_t>(sel_tokens[i]) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    O_sel[g][d] += p * static_cast<double>(v_vec[d]);
                }
            }
        }

        // ---------------------------------------------------------------------
        // Branch 3: Sliding Window Attention (most recent W_win tokens)
        // ---------------------------------------------------------------------
        std::vector<std::vector<double>> O_win(
            static_cast<size_t>(group_size), std::vector<double>(static_cast<size_t>(head_dim), 0.0));
        std::vector<double> scores_win(static_cast<size_t>(win_len));

        for (int g = 0; g < group_size; ++g) {
            const int h = kv_h * group_size + g;
            const float* q_vec = Q + static_cast<size_t>(h) * head_dim;

            double max_s = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < win_len; ++j) {
                const float* k_vec = K_h + static_cast<size_t>(win_start + j) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
                }
                const double s = dot * scale;
                scores_win[j] = s;
                if (s > max_s) max_s = s;
            }

            double sum_exp = 0.0;
            for (int j = 0; j < win_len; ++j) {
                const double e = std::exp(scores_win[j] - max_s);
                scores_win[j] = e;
                sum_exp += e;
            }
            const double inv_sum = 1.0 / sum_exp;

            for (int j = 0; j < win_len; ++j) {
                const double p = scores_win[j] * inv_sum;
                const float* v_vec = V_h + static_cast<size_t>(win_start + j) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    O_win[g][d] += p * static_cast<double>(v_vec[d]);
                }
            }
        }

        // ---------------------------------------------------------------------
        // Learned Per-Head Gated Combine
        // ---------------------------------------------------------------------
        for (int g = 0; g < group_size; ++g) {
            const int h = kv_h * group_size + g;
            const double g_cmp = static_cast<double>(gates[h * 3 + 0]);
            const double g_sel = static_cast<double>(gates[h * 3 + 1]);
            const double g_win = static_cast<double>(gates[h * 3 + 2]);
            float* o_vec = Out + static_cast<size_t>(h) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                o_vec[d] = static_cast<float>(
                    g_cmp * O_cmp[g][d] + g_sel * O_sel[g][d] + g_win * O_win[g][d]
                );
            }
        }
    }
}

// Strict verifier for NSA output + 100% Top-K block selection agreement.
inline NSAVerifyResult verify_nsa(
    const float* got,
    const float* ref,
    size_t n,
    const int* sel_got,
    const int* sel_ref,
    int num_kv_heads,
    int k_sel_eff,
    double max_abs_tol = 1e-5,
    double nrmse_tol = 1e-6
) {
    NSAVerifyResult res{};
    double max_abs = 0.0;
    double max_rel = 0.0;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    int64_t bad = 0;

    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++bad;
            continue;
        }
        const double diff = std::abs(static_cast<double>(g) - static_cast<double>(r));
        const double rabs = std::abs(static_cast<double>(r));
        if (diff > max_abs) max_abs = diff;
        const double rel = diff / std::max(rabs, 1e-12);
        if (rel > max_rel) max_rel = rel;
        sum_sq_err += diff * diff;
        sum_sq_ref += static_cast<double>(r) * static_cast<double>(r);
    }

    const double rmse = std::sqrt(sum_sq_err / static_cast<double>(std::max<size_t>(n, 1)));
    const double rms_ref = std::sqrt(sum_sq_ref / static_cast<double>(std::max<size_t>(n, 1)));
    const double nrmse = (rms_ref > 1e-12) ? (rmse / rms_ref) : rmse;

    int topk_total = num_kv_heads * k_sel_eff;
    int topk_matched = 0;
    if (sel_got != nullptr && sel_ref != nullptr) {
        for (int i = 0; i < topk_total; ++i) {
            if (sel_got[i] == sel_ref[i]) ++topk_matched;
        }
    }

    res.max_abs_err = max_abs;
    res.max_rel_err = max_rel;
    res.rmse = rmse;
    res.nrmse = nrmse;
    res.nan_or_inf_count = bad;
    res.topk_matched = topk_matched;
    res.topk_total = topk_total;
    res.topk_agreement_pct = (topk_total > 0)
        ? (100.0 * static_cast<double>(topk_matched) / static_cast<double>(topk_total))
        : 100.0;
    res.passed = (bad == 0) &&
                 (max_abs < max_abs_tol) &&
                 (nrmse < nrmse_tol) &&
                 (topk_matched == topk_total);
    return res;
}

} // namespace northstar::oracle
