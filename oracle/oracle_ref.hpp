#pragma once
// FROZEN EXTERNAL ORACLE — DO NOT MODIFY AFTER LOCKING (see ORACLE.sha256)
// Exact double-precision reference implementations and strict numerical verifiers
// for NorthStar-Kernel workloads:
//   1) Q8_0 Weight-Only Quantized Linear Projection: Y[M, N] = X[M, K] @ dequant(W_q8[N, K])^T
//   2) Fused RMSNorm + SwiGLU: Out[M, D] = silu(RMSNorm(X[M, D], W[D]) * Gate[M, D]) * Up[M, D]

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace northstar::oracle {

constexpr int Q8_BLOCK_SIZE = 32;

struct Q8Block {
    float scale;
    int8_t qs[Q8_BLOCK_SIZE];
};

static_assert(sizeof(Q8Block) == 36, "Q8Block must be 36 bytes (4B scale + 32B int8)");

struct VerifyResult {
    bool passed;
    double max_abs_err;
    double max_rel_err;
    double rmse;
    int64_t nan_or_inf_count;
};

// Exact FP64-accumulated reference for Q8_0 MatMul: Y[M, N] = X[M, K] @ W_q8[N, K]^T
inline void ref_q8_matmul(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* Y_ref
) {
    const int nb = K / Q8_BLOCK_SIZE;
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const Q8Block* w_row = W_q8 + static_cast<size_t>(n) * nb;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double s = static_cast<double>(w_row[b].scale);
                const float* xb = x_row + b * Q8_BLOCK_SIZE;
                const int8_t* qb = w_row[b].qs;
                double block_sum = 0.0;
                for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    block_sum += static_cast<double>(xb[i]) * static_cast<double>(qb[i]);
                }
                acc += block_sum * s;
            }
            Y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

// Exact FP64-accumulated reference for RMSNorm + SwiGLU:
//   norm_x[m, d] = x[m, d] / sqrt(mean(x[m, :]^2) + eps) * weight[d]
//   out[m, d]    = silu(norm_x[m, d] * gate[m, d]) * up[m, d]
//   silu(z)      = z / (1 + exp(-z))
inline void ref_rmsnorm_swiglu(
    int M, int D,
    const float* X,
    const float* W,
    const float* Gate,
    const float* Up,
    float* Out_ref,
    float eps = 1e-5f
) {
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            double v = static_cast<double>(X[base + d]);
            ss += v * v;
        }
        double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
        for (int d = 0; d < D; ++d) {
            double nx = static_cast<double>(X[base + d]) * inv_rms * static_cast<double>(W[d]);
            double z = nx * static_cast<double>(Gate[base + d]);
            double silu = z / (1.0 + std::exp(-z));
            Out_ref[base + d] = static_cast<float>(silu * static_cast<double>(Up[base + d]));
        }
    }
}

// Strict numerical verifier: checks NaN/Inf, max_abs_err, max_rel_err, RMSE
inline VerifyResult verify_arrays(
    const float* cand,
    const float* ref,
    size_t count,
    double max_abs_tol,
    double max_rel_tol
) {
    VerifyResult res{true, 0.0, 0.0, 0.0, 0};
    double sq_sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        float c = cand[i];
        float r = ref[i];
        if (!std::isfinite(c) || !std::isfinite(r)) {
            res.nan_or_inf_count++;
            res.passed = false;
            continue;
        }
        double ae = std::abs(static_cast<double>(c) - static_cast<double>(r));
        double denom = std::max(std::abs(static_cast<double>(r)), 1e-6);
        double re = ae / denom;
        if (ae > res.max_abs_err) res.max_abs_err = ae;
        if (re > res.max_rel_err) res.max_rel_err = re;
        sq_sum += ae * ae;
        // Pass condition per element: abs_err <= max_abs_tol OR rel_err <= max_rel_tol
        if (ae > max_abs_tol && re > max_rel_tol) {
            res.passed = false;
        }
    }
    res.rmse = count > 0 ? std::sqrt(sq_sum / static_cast<double>(count)) : 0.0;
    return res;
}

} // namespace northstar::oracle
