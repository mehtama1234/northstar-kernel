#pragma once
// Sparse Mixture-of-Experts (MoE) Top-K FFN Oracle Reference & OpenBLAS FP32 Baseline
//
// Exact FP64 reference and real OpenBLAS FP32 per-token sparse expert baseline for:
//   1) Router logits: L[M, E] = X[M, D] @ W_router[E, D]^T
//   2) Per-token Top-K expert selection + softmax normalization over Top-K logits
//   3) Per-expert SwiGLU FFN:
//        FFN_e(x) = (SiLU(x @ W_gate_e^T) * (x @ W_up_e^T)) @ W_down_e^T
//   4) Weighted accumulation:
//        Y[m] = sum_{k=0..top_k-1} w_{m,k} * FFN_{e_{m,k}}(X[m])

#include "oracle_q4.hpp"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <omp.h>
#include <vector>

namespace northstar::oracle {

// Exact FP64 dot product of an FP64 input vector with one row of a Q4_0 weight matrix.
inline double dot_q4_row_fp64(int K, const double* x_row, const Q4Block* w_row) {
    const int nb = K / Q4_BLOCK_SIZE;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const double s = static_cast<double>(w_row[b].scale);
        const double* xb = x_row + b * Q4_BLOCK_SIZE;
        const uint8_t* qb = w_row[b].qs;
        double block_sum = 0.0;
        for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
            const int lo = static_cast<int>(qb[i] & 0x0F) - 8;
            const int hi = static_cast<int>(qb[i] >> 4) - 8;
            block_sum += xb[i] * static_cast<double>(lo);
            block_sum += xb[i + 16] * static_cast<double>(hi);
        }
        acc += block_sum * s;
    }
    return acc;
}

// Exact FP64 dot product of an FP32 input vector with one row of a Q4_0 weight matrix.
inline double dot_q4_row_f32_fp64(int K, const float* x_row, const Q4Block* w_row) {
    const int nb = K / Q4_BLOCK_SIZE;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const double s = static_cast<double>(w_row[b].scale);
        const float* xb = x_row + b * Q4_BLOCK_SIZE;
        const uint8_t* qb = w_row[b].qs;
        double block_sum = 0.0;
        for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
            const int lo = static_cast<int>(qb[i] & 0x0F) - 8;
            const int hi = static_cast<int>(qb[i] >> 4) - 8;
            block_sum += static_cast<double>(xb[i]) * static_cast<double>(lo);
            block_sum += static_cast<double>(xb[i + 16]) * static_cast<double>(hi);
        }
        acc += block_sum * s;
    }
    return acc;
}

// ============================================================================
// 1. Exact FP64 Reference: ref_moe_ffn_fp64
// ============================================================================
inline void ref_moe_ffn_fp64(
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
    const int nb_d = D / Q4_BLOCK_SIZE;
    const int nb_f = FFN / Q4_BLOCK_SIZE;

    #pragma omp parallel
    {
        std::vector<double> logits(E);
        std::vector<int> idx(E);
        std::vector<double> top_w(top_k);
        std::vector<double> act(FFN);
        std::vector<double> acc_out(D);

        #pragma omp for schedule(static)
        for (int m = 0; m < M; ++m) {
            const float* x_row = X + static_cast<size_t>(m) * D;

            // Step 1: Exact FP64 router logits L[m, e] = X[m] . W_router[e]
            for (int e = 0; e < E; ++e) {
                const float* wr = W_router + static_cast<size_t>(e) * D;
                double s = 0.0;
                for (int d = 0; d < D; ++d) {
                    s += static_cast<double>(x_row[d]) * static_cast<double>(wr[d]);
                }
                logits[e] = s;
                idx[e] = e;
            }

            // Step 2: Deterministic Top-K selection (highest logit; ties broken by smaller expert id)
            std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                [&](int a, int b) {
                    if (logits[a] != logits[b]) return logits[a] > logits[b];
                    return a < b;
                });

            // Step 3: Normalized softmax weights over Top-K logits
            double max_l = logits[idx[0]];
            for (int k = 1; k < top_k; ++k) {
                if (logits[idx[k]] > max_l) max_l = logits[idx[k]];
            }
            double sum_exp = 0.0;
            for (int k = 0; k < top_k; ++k) {
                top_w[k] = std::exp(logits[idx[k]] - max_l);
                sum_exp += top_w[k];
            }
            for (int k = 0; k < top_k; ++k) {
                top_w[k] /= sum_exp;
                if (out_expert_ids) {
                    out_expert_ids[static_cast<size_t>(m) * top_k + k] = idx[k];
                }
                if (out_expert_weights) {
                    out_expert_weights[static_cast<size_t>(m) * top_k + k] = static_cast<float>(top_w[k]);
                }
            }

            // Step 4: Exact FP64 SwiGLU FFN for each selected expert + weighted accumulation
            std::fill(acc_out.begin(), acc_out.end(), 0.0);
            for (int k = 0; k < top_k; ++k) {
                const int e = idx[k];
                const double w = top_w[k];
                const Q4Block* wg = W_gate_q4[e];
                const Q4Block* wu = W_up_q4[e];
                const Q4Block* wd = W_down_q4[e];

                for (int f = 0; f < FFN; ++f) {
                    const double g = dot_q4_row_f32_fp64(D, x_row, wg + static_cast<size_t>(f) * nb_d);
                    const double u = dot_q4_row_f32_fp64(D, x_row, wu + static_cast<size_t>(f) * nb_d);
                    const double silu_g = g / (1.0 + std::exp(-g));
                    act[f] = silu_g * u;
                }

                for (int d = 0; d < D; ++d) {
                    const double down = dot_q4_row_fp64(FFN, act.data(), wd + static_cast<size_t>(d) * nb_f);
                    acc_out[d] += w * down;
                }
            }

            float* y_row = Y_out + static_cast<size_t>(m) * D;
            for (int d = 0; d < D; ++d) {
                y_row[d] = static_cast<float>(acc_out[d]);
            }
        }
    }
}

// ============================================================================
// 2. Real OpenBLAS FP32 Per-Token Sparse Expert Baseline: baseline_moe_openblas_fp32
// ============================================================================
inline void baseline_moe_openblas_fp32(
    int M, int D, int FFN, int E, int top_k,
    const float* X,                         // [M, D]
    const float* W_router,                  // [E, D] row-major
    const float* const* W_gate_fp32,        // [E] pointers, each [FFN, D]
    const float* const* W_up_fp32,          // [E] pointers, each [FFN, D]
    const float* const* W_down_fp32,        // [E] pointers, each [D, FFN]
    float* Y_out,                           // [M, D]
    int* out_expert_ids = nullptr,          // optional [M, top_k]
    float* out_expert_weights = nullptr     // optional [M, top_k]
) {
    static std::vector<float> logits;
    static std::vector<float> gate_buf;
    static std::vector<float> up_buf;
    static std::vector<float> act_buf;

    const size_t logits_need = static_cast<size_t>(M) * E;
    if (logits.size() < logits_need) logits.resize(logits_need);
    if (gate_buf.size() < static_cast<size_t>(FFN)) {
        gate_buf.resize(FFN);
        up_buf.resize(FFN);
        act_buf.resize(FFN);
    }

    // Step 1: Router projection via OpenBLAS
    if (M == 1) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, E, D, 1.0f, W_router, D, X, 1, 0.0f, logits.data(), 1);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, E, D, 1.0f, X, D, W_router, D, 0.0f, logits.data(), E);
    }

    std::vector<int> idx(E);
    std::vector<float> top_w(top_k);

    // Step 2: Per-token Top-K routing + sparse OpenBLAS expert FFN execution
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * D;
        const float* l_row = logits.data() + static_cast<size_t>(m) * E;
        float* y_row = Y_out + static_cast<size_t>(m) * D;

        for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
            [&](int a, int b) {
                if (l_row[a] != l_row[b]) return l_row[a] > l_row[b];
                return a < b;
            });

        float max_l = l_row[idx[0]];
        for (int k = 1; k < top_k; ++k) {
            if (l_row[idx[k]] > max_l) max_l = l_row[idx[k]];
        }
        float sum_exp = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            top_w[k] = std::exp(l_row[idx[k]] - max_l);
            sum_exp += top_w[k];
        }
        const float inv_sum = 1.0f / sum_exp;
        for (int k = 0; k < top_k; ++k) {
            top_w[k] *= inv_sum;
            if (out_expert_ids) {
                out_expert_ids[static_cast<size_t>(m) * top_k + k] = idx[k];
            }
            if (out_expert_weights) {
                out_expert_weights[static_cast<size_t>(m) * top_k + k] = top_w[k];
            }
        }

        for (int k = 0; k < top_k; ++k) {
            const int e = idx[k];
            const float w = top_w[k];

            // gate = W_gate[e] @ x, up = W_up[e] @ x
            cblas_sgemv(CblasRowMajor, CblasNoTrans, FFN, D, 1.0f, W_gate_fp32[e], D, x_row, 1, 0.0f, gate_buf.data(), 1);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, FFN, D, 1.0f, W_up_fp32[e],   D, x_row, 1, 0.0f, up_buf.data(),   1);

            // Scalar SwiGLU
            for (int f = 0; f < FFN; ++f) {
                const float g = gate_buf[f];
                act_buf[f] = (g / (1.0f + std::exp(-g))) * up_buf[f];
            }

            // y_row = (k == 0 ? 0 : y_row) + w * (W_down[e] @ act)
            cblas_sgemv(CblasRowMajor, CblasNoTrans, D, FFN, w, W_down_fp32[e], FFN, act_buf.data(), 1,
                        (k == 0 ? 0.0f : 1.0f), y_row, 1);
        }
    }
}

// ============================================================================
// 3. Verification Helpers (Routing Agreement + NRMSE + NaN/Inf check)
// ============================================================================
struct MoeVerifyResult {
    bool passed;
    double routing_agreement_pct;
    double nrmse;
    double rmse;
    double max_abs_err;
    int64_t nan_or_inf_count;
};

inline MoeVerifyResult verify_moe_output(
    int M, int D, int top_k,
    const float* cand,
    const float* ref,
    const int* cand_ids,
    const int* ref_ids,
    double nrmse_tol = 2.5e-2
) {
    MoeVerifyResult res{true, 100.0, 0.0, 0.0, 0.0, 0};

    // Routing index agreement across all M * top_k routed slots
    int64_t total_slots = static_cast<int64_t>(M) * top_k;
    int64_t matched_slots = 0;
    for (int64_t i = 0; i < total_slots; ++i) {
        if (cand_ids[i] == ref_ids[i]) matched_slots++;
    }
    res.routing_agreement_pct = total_slots > 0
        ? (100.0 * static_cast<double>(matched_slots) / static_cast<double>(total_slots))
        : 100.0;

    // Output numerical accuracy
    const size_t count = static_cast<size_t>(M) * D;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const float c = cand[i];
        const float r = ref[i];
        if (!std::isfinite(c) || !std::isfinite(r)) {
            res.nan_or_inf_count++;
            res.passed = false;
            continue;
        }
        const double diff = static_cast<double>(c) - static_cast<double>(r);
        const double ae = std::abs(diff);
        if (ae > res.max_abs_err) res.max_abs_err = ae;
        sq_err += diff * diff;
        sq_ref += static_cast<double>(r) * static_cast<double>(r);
    }

    res.rmse = count > 0 ? std::sqrt(sq_err / static_cast<double>(count)) : 0.0;
    const double ref_rms = count > 0 ? std::sqrt(sq_ref / static_cast<double>(count)) : 1.0;
    res.nrmse = (ref_rms > 1e-12) ? (res.rmse / ref_rms) : res.rmse;

    if (res.nan_or_inf_count > 0 || res.routing_agreement_pct < 100.0 || res.nrmse >= nrmse_tol) {
        res.passed = false;
    }
    return res;
}

} // namespace northstar::oracle
