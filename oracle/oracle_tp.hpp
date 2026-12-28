#pragma once
// Tensor-Parallel (TP=4) FFN & Collective AllReduce Exact FP64 Oracle Reference
//
// Provides:
//   1) ref_allreduce_sum_fp64(P, N, shards, out):
//      Exact FP64 element-wise sum across P rank buffers.
//   2) ref_ffn_unsharded_fp64(...) for Q8_0 weights and Q4_0 weights:
//      Exact FP64-accumulated single-rank SwiGLU FFN:
//        Gate[M, FFN] = X[M, D] @ dequant(W_gate[FFN, D])^T
//        Up[M, FFN]   = X[M, D] @ dequant(W_up[FFN, D])^T
//        Act[M, FFN]  = silu(Gate[M, FFN]) * Up[M, FFN]
//        Y[M, D]      = Act[M, FFN] @ dequant(W_down[D, FFN])^T
//   3) verify_tp_arrays(...):
//      Strict verifier returning max_abs_err, max_rel_err, rmse, nrmse, nan_or_inf_count.

#include "oracle_ref.hpp"
#include "oracle_q4.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace northstar::oracle {

struct TPVerifyResult {
    bool passed;
    double max_abs_err;
    double max_rel_err;
    double rmse;
    double nrmse;
    int64_t nan_or_inf_count;
};

// Exact FP64 collective AllReduce (Sum) across P shard buffers of length N.
inline void ref_allreduce_sum_fp64(
    int P,
    size_t N,
    const float* const* shards,
    float* out
) {
    for (size_t i = 0; i < N; ++i) {
        double acc = 0.0;
        for (int p = 0; p < P; ++p) {
            acc += static_cast<double>(shards[p][i]);
        }
        out[i] = static_cast<float>(acc);
    }
}

// Exact FP64 unsharded single-rank SwiGLU FFN reference (Q8_0 weights):
//   Y[M, D] = SwiGLU(X[M, D] @ W_gate[FFN, D]^T, X[M, D] @ W_up[FFN, D]^T) @ W_down[D, FFN]^T
inline void ref_ffn_unsharded_fp64(
    int M, int D, int FFN,
    const float* X,
    const Q8Block* W_gate,
    const Q8Block* W_up,
    const Q8Block* W_down,
    float* Y_ref
) {
    const int nb_d   = D / Q8_BLOCK_SIZE;
    const int nb_ffn = FFN / Q8_BLOCK_SIZE;

    std::vector<double> act(static_cast<size_t>(M) * FFN, 0.0);

    // Phase 1: Gate, Up, and SwiGLU in exact FP64
    #pragma omp parallel for schedule(static)
    for (int mh = 0; mh < M * FFN; ++mh) {
        const int m = mh / FFN;
        const int h = mh % FFN;
        const float* x_row = X + static_cast<size_t>(m) * D;
        const Q8Block* wg_row = W_gate + static_cast<size_t>(h) * nb_d;
        const Q8Block* wu_row = W_up + static_cast<size_t>(h) * nb_d;

        double acc_g = 0.0;
        double acc_u = 0.0;
        for (int b = 0; b < nb_d; ++b) {
            const float* xb = x_row + b * Q8_BLOCK_SIZE;
            const double sg = static_cast<double>(wg_row[b].scale);
            const double su = static_cast<double>(wu_row[b].scale);
            const int8_t* qg = wg_row[b].qs;
            const int8_t* qu = wu_row[b].qs;
            double bg = 0.0;
            double bu = 0.0;
            for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                const double xv = static_cast<double>(xb[i]);
                bg += xv * static_cast<double>(qg[i]);
                bu += xv * static_cast<double>(qu[i]);
            }
            acc_g += bg * sg;
            acc_u += bu * su;
        }
        const double silu_g = acc_g / (1.0 + std::exp(-acc_g));
        act[static_cast<size_t>(m) * FFN + h] = silu_g * acc_u;
    }

    // Phase 2: Down projection in exact FP64
    #pragma omp parallel for schedule(static)
    for (int md = 0; md < M * D; ++md) {
        const int m = md / D;
        const int d = md % D;
        const double* a_row = act.data() + static_cast<size_t>(m) * FFN;
        const Q8Block* wd_row = W_down + static_cast<size_t>(d) * nb_ffn;

        double acc = 0.0;
        for (int b = 0; b < nb_ffn; ++b) {
            const double* ab = a_row + b * Q8_BLOCK_SIZE;
            const double sd = static_cast<double>(wd_row[b].scale);
            const int8_t* qd = wd_row[b].qs;
            double bd = 0.0;
            for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                bd += ab[i] * static_cast<double>(qd[i]);
            }
            acc += bd * sd;
        }
        Y_ref[static_cast<size_t>(m) * D + d] = static_cast<float>(acc);
    }
}

// Exact FP64 unsharded single-rank SwiGLU FFN reference (Q4_0 weights):
//   Y[M, D] = SwiGLU(X[M, D] @ W_gate[FFN, D]^T, X[M, D] @ W_up[FFN, D]^T) @ W_down[D, FFN]^T
inline void ref_ffn_unsharded_fp64(
    int M, int D, int FFN,
    const float* X,
    const Q4Block* W_gate,
    const Q4Block* W_up,
    const Q4Block* W_down,
    float* Y_ref
) {
    const int nb_d   = D / Q4_BLOCK_SIZE;
    const int nb_ffn = FFN / Q4_BLOCK_SIZE;

    std::vector<double> act(static_cast<size_t>(M) * FFN, 0.0);

    // Phase 1: Gate, Up, and SwiGLU in exact FP64
    #pragma omp parallel for schedule(static)
    for (int mh = 0; mh < M * FFN; ++mh) {
        const int m = mh / FFN;
        const int h = mh % FFN;
        const float* x_row = X + static_cast<size_t>(m) * D;
        const Q4Block* wg_row = W_gate + static_cast<size_t>(h) * nb_d;
        const Q4Block* wu_row = W_up + static_cast<size_t>(h) * nb_d;

        double acc_g = 0.0;
        double acc_u = 0.0;
        for (int b = 0; b < nb_d; ++b) {
            const float* xb = x_row + b * Q4_BLOCK_SIZE;
            const double sg = static_cast<double>(wg_row[b].scale);
            const double su = static_cast<double>(wu_row[b].scale);
            const uint8_t* qg = wg_row[b].qs;
            const uint8_t* qu = wu_row[b].qs;
            double bg = 0.0;
            double bu = 0.0;
            for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
                const double x_lo = static_cast<double>(xb[i]);
                const double x_hi = static_cast<double>(xb[i + 16]);
                bg += x_lo * static_cast<double>(static_cast<int>(qg[i] & 0x0F) - 8);
                bg += x_hi * static_cast<double>(static_cast<int>(qg[i] >> 4) - 8);
                bu += x_lo * static_cast<double>(static_cast<int>(qu[i] & 0x0F) - 8);
                bu += x_hi * static_cast<double>(static_cast<int>(qu[i] >> 4) - 8);
            }
            acc_g += bg * sg;
            acc_u += bu * su;
        }
        const double silu_g = acc_g / (1.0 + std::exp(-acc_g));
        act[static_cast<size_t>(m) * FFN + h] = silu_g * acc_u;
    }

    // Phase 2: Down projection in exact FP64
    #pragma omp parallel for schedule(static)
    for (int md = 0; md < M * D; ++md) {
        const int m = md / D;
        const int d = md % D;
        const double* a_row = act.data() + static_cast<size_t>(m) * FFN;
        const Q4Block* wd_row = W_down + static_cast<size_t>(d) * nb_ffn;

        double acc = 0.0;
        for (int b = 0; b < nb_ffn; ++b) {
            const double* ab = a_row + b * Q4_BLOCK_SIZE;
            const double sd = static_cast<double>(wd_row[b].scale);
            const uint8_t* qd = wd_row[b].qs;
            double bd = 0.0;
            for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
                bd += ab[i]      * static_cast<double>(static_cast<int>(qd[i] & 0x0F) - 8);
                bd += ab[i + 16] * static_cast<double>(static_cast<int>(qd[i] >> 4) - 8);
            }
            acc += bd * sd;
        }
        Y_ref[static_cast<size_t>(m) * D + d] = static_cast<float>(acc);
    }
}

// Strict numerical verifier for TP=4 FFN & AllReduce outputs.
// Checks zero NaN/Inf, max_abs_err <= max_abs_tol (if > 0), and nrmse <= nrmse_tol (if > 0).
inline TPVerifyResult verify_tp_arrays(
    const float* cand,
    const float* ref,
    size_t count,
    double max_abs_tol,
    double nrmse_tol
) {
    TPVerifyResult res{true, 0.0, 0.0, 0.0, 0.0, 0};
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
        const double rd = static_cast<double>(r);
        const double ae = std::abs(static_cast<double>(c) - rd);
        const double re = ae / std::max(std::abs(rd), 1e-6);
        if (ae > res.max_abs_err) res.max_abs_err = ae;
        if (re > res.max_rel_err) res.max_rel_err = re;
        sq_err += ae * ae;
        sq_ref += rd * rd;
    }
    res.rmse = (count > 0) ? std::sqrt(sq_err / static_cast<double>(count)) : 0.0;
    const double ref_rms = (count > 0) ? std::sqrt(sq_ref / static_cast<double>(count)) : 0.0;
    res.nrmse = (ref_rms > 1e-12) ? (res.rmse / ref_rms) : res.rmse;

    if (res.nan_or_inf_count > 0) res.passed = false;
    if (max_abs_tol > 0.0 && res.max_abs_err > max_abs_tol) res.passed = false;
    if (nrmse_tol > 0.0 && res.nrmse > nrmse_tol) res.passed = false;
    return res;
}

} // namespace northstar::oracle
