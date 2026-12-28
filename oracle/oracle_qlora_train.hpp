#pragma once
// QLoRA Training Step Exact FP64 Autograd Oracle + Unfused OpenBLAS FP32 Baseline
//
// Workload:
//   Frozen Q4_0 Base Forward + LoRA Forward + MSE Loss + Exact LoRA Backward (dB, dA) + AdamW
//   - X      : [M, K]       FP32 input activations
//   - W_q4   : [N, K/32]    Frozen Q4_0 base weights (6.4x smaller than FP32)
//   - A      : [r, K]       Trainable LoRA down-projection (FP32)
//   - B      : [N, r]       Trainable LoRA up-projection   (FP32)
//   - Target : [M, N]       FP32 supervision targets
//
// Forward:
//   H[M, r] = X[M, K] @ A[r, K]^T
//   Y[M, N] = X[M, K] @ dequant(W_q4[N, K])^T + scale * H[M, r] @ B[N, r]^T
//
// Loss & Output Gradient:
//   L        = 0.5 / (M * N) * sum_{m,n} (Y[m,n] - Target[m,n])^2
//   dY[M, N] = (Y - Target) / (M * N)
//
// Backward:
//   dB[N, r] = scale * dY[M, N]^T @ H[M, r]
//   dH[M, r] = scale * dY[M, N]   @ B[N, r]
//   dA[r, K] = dH[M, r]^T         @ X[M, K]
//
// Optimizer (Bias-Corrected Decoupled AdamW on A and B):
//   m = beta1 * m + (1 - beta1) * g
//   v = beta2 * v + (1 - beta2) * g^2
//   m_hat = m / (1 - beta1^t)
//   v_hat = v / (1 - beta2^t)
//   p = p * (1 - lr * wd) - lr * m_hat / (sqrt(v_hat) + eps)

#include "oracle_q4.hpp"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace northstar::oracle {

struct AdamWConfig {
    float lr = 1e-3f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 0.01f;
};

struct ErrorStats {
    bool finite_ok = true;
    double nrmse = 0.0;
    double max_abs_err = 0.0;
    double rmse = 0.0;
    int64_t nan_or_inf_count = 0;
};

inline ErrorStats compute_error_stats(const float* cand, const float* ref, size_t n) {
    ErrorStats st{};
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float c = cand[i];
        float r = ref[i];
        if (!std::isfinite(c) || !std::isfinite(r)) {
            st.finite_ok = false;
            st.nan_or_inf_count++;
            continue;
        }
        double diff = static_cast<double>(c) - static_cast<double>(r);
        double ae = std::abs(diff);
        if (ae > st.max_abs_err) st.max_abs_err = ae;
        sq_err += diff * diff;
        sq_ref += static_cast<double>(r) * static_cast<double>(r);
    }
    st.rmse = (n > 0) ? std::sqrt(sq_err / static_cast<double>(n)) : 0.0;
    double ref_rms = (n > 0) ? std::sqrt(sq_ref / static_cast<double>(n)) : 0.0;
    st.nrmse = (ref_rms > 1e-12) ? (st.rmse / ref_rms) : st.rmse;
    return st;
}

// ============================================================================
// Exact FP64 AdamW Oracle
// ============================================================================
inline void ref_adamw_step_fp64(
    size_t n,
    float* params,
    const float* grads,
    float* m_state,
    float* v_state,
    int step,
    const AdamWConfig& cfg = AdamWConfig{}
) {
    const double lr = static_cast<double>(cfg.lr);
    const double b1 = static_cast<double>(cfg.beta1);
    const double b2 = static_cast<double>(cfg.beta2);
    const double eps = static_cast<double>(cfg.eps);
    const double wd = static_cast<double>(cfg.weight_decay);
    const double bc1 = 1.0 - std::pow(b1, step);
    const double bc2 = 1.0 - std::pow(b2, step);
    const double decay = 1.0 - lr * wd;

    #pragma omp parallel for schedule(static) if(n >= 16384)
    for (size_t i = 0; i < n; ++i) {
        double p = static_cast<double>(params[i]);
        double g = static_cast<double>(grads[i]);
        double m = static_cast<double>(m_state[i]);
        double v = static_cast<double>(v_state[i]);

        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        double m_hat = m / bc1;
        double v_hat = v / bc2;
        p = p * decay - lr * m_hat / (std::sqrt(v_hat) + eps);

        params[i]  = static_cast<float>(p);
        m_state[i] = static_cast<float>(m);
        v_state[i] = static_cast<float>(v);
    }
}

// ============================================================================
// Exact FP64 QLoRA Training Step Autograd Oracle
// ============================================================================
inline double ref_qlora_train_step_fp64(
    int M, int N, int K, int r,
    float scale,
    const float* X,          // [M, K]
    const Q4Block* W_q4,     // [N, K/32]
    const float* Target,     // [M, N]
    float* A,                // [r, K] in-out
    float* B,                // [N, r] in-out
    float* mA,               // [r, K] in-out
    float* vA,               // [r, K] in-out
    float* mB,               // [N, r] in-out
    float* vB,               // [N, r] in-out
    int step,
    const AdamWConfig& cfg = AdamWConfig{},
    float* out_Y = nullptr,  // optional [M, N]
    float* out_dA = nullptr, // optional [r, K]
    float* out_dB = nullptr  // optional [N, r]
) {
    const int nb = K / Q4_BLOCK_SIZE;
    const double dscale = static_cast<double>(scale);
    const double inv_MN = 1.0 / (static_cast<double>(M) * static_cast<double>(N));

    // 1. H[M, r] = X[M, K] @ A[r, K]^T in FP64
    std::vector<double> H(static_cast<size_t>(M) * r, 0.0);
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (int j = 0; j < r; ++j) {
            const float* a_row = A + static_cast<size_t>(j) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x_row[k]) * static_cast<double>(a_row[k]);
            }
            H[static_cast<size_t>(m) * r + j] = acc;
        }
    }

    // 2. Y[M, N] = X @ dequant(W_q4)^T + scale * H @ B^T, MSE loss, and dY[M, N]
    std::vector<double> dY(static_cast<size_t>(M) * N, 0.0);
    std::vector<double> row_loss(static_cast<size_t>(M), 0.0);

    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        const double* h_row = H.data() + static_cast<size_t>(m) * r;
        double local_loss = 0.0;
        for (int n = 0; n < N; ++n) {
            const Q4Block* w_row = W_q4 + static_cast<size_t>(n) * nb;
            double base_acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double s = static_cast<double>(w_row[b].scale);
                const float* xb = x_row + b * Q4_BLOCK_SIZE;
                const uint8_t* qb = w_row[b].qs;
                double block_sum = 0.0;
                for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
                    int lo = static_cast<int>(qb[i] & 0x0F) - 8;
                    int hi = static_cast<int>(qb[i] >> 4) - 8;
                    block_sum += static_cast<double>(xb[i]) * static_cast<double>(lo);
                    block_sum += static_cast<double>(xb[i + 16]) * static_cast<double>(hi);
                }
                base_acc += block_sum * s;
            }
            const float* b_row = B + static_cast<size_t>(n) * r;
            double lora_acc = 0.0;
            for (int j = 0; j < r; ++j) {
                lora_acc += h_row[j] * static_cast<double>(b_row[j]);
            }
            double y_val = base_acc + dscale * lora_acc;
            size_t idx = static_cast<size_t>(m) * N + n;
            if (out_Y) out_Y[idx] = static_cast<float>(y_val);
            double diff = y_val - static_cast<double>(Target[idx]);
            local_loss += diff * diff;
            dY[idx] = diff * inv_MN;
        }
        row_loss[static_cast<size_t>(m)] = local_loss;
    }

    double sum_sq = 0.0;
    for (int m = 0; m < M; ++m) sum_sq += row_loss[static_cast<size_t>(m)];
    double loss = 0.5 * inv_MN * sum_sq;

    // 3. dB[N, r] = scale * dY^T @ H
    std::vector<float> dB_f32(static_cast<size_t>(N) * r, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        for (int j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int m = 0; m < M; ++m) {
                acc += dY[static_cast<size_t>(m) * N + n] * H[static_cast<size_t>(m) * r + j];
            }
            dB_f32[static_cast<size_t>(n) * r + j] = static_cast<float>(dscale * acc);
        }
    }

    // 4. dH[M, r] = scale * dY @ B
    std::vector<double> dH(static_cast<size_t>(M) * r, 0.0);
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const double* dy_row = dY.data() + static_cast<size_t>(m) * N;
        for (int j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int n = 0; n < N; ++n) {
                acc += dy_row[n] * static_cast<double>(B[static_cast<size_t>(n) * r + j]);
            }
            dH[static_cast<size_t>(m) * r + j] = dscale * acc;
        }
    }

    // 5. dA[r, K] = dH^T @ X
    std::vector<float> dA_f32(static_cast<size_t>(r) * K, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < r; ++j) {
        for (int k = 0; k < K; ++k) {
            double acc = 0.0;
            for (int m = 0; m < M; ++m) {
                acc += dH[static_cast<size_t>(m) * r + j] * static_cast<double>(X[static_cast<size_t>(m) * K + k]);
            }
            dA_f32[static_cast<size_t>(j) * K + k] = static_cast<float>(acc);
        }
    }

    if (out_dA) std::copy(dA_f32.begin(), dA_f32.end(), out_dA);
    if (out_dB) std::copy(dB_f32.begin(), dB_f32.end(), out_dB);

    // 6. Exact FP64 AdamW update on A and B
    ref_adamw_step_fp64(static_cast<size_t>(r) * K, A, dA_f32.data(), mA, vA, step, cfg);
    ref_adamw_step_fp64(static_cast<size_t>(N) * r, B, dB_f32.data(), mB, vB, step, cfg);

    return loss;
}

// ============================================================================
// Unfused Scalar 4-Pass FP32 AdamW Baseline (mimics eager op-by-op optimizer)
//   Pass 1: m = beta1 * m + (1 - beta1) * g
//   Pass 2: v = beta2 * v + (1 - beta2) * g * g
//   Pass 3: p = p * (1 - lr * wd)
//   Pass 4: p = p - (lr / bc1) * m / (sqrt(v / bc2) + eps)
// ============================================================================
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
inline void baseline_adamw_unfused_4pass_fp32(
    size_t n,
    float* params,
    const float* grads,
    float* m_state,
    float* v_state,
    int step,
    const AdamWConfig& cfg = AdamWConfig{}
) {
    const float b1 = cfg.beta1;
    const float b2 = cfg.beta2;
    const float one_minus_b1 = 1.0f - b1;
    const float one_minus_b2 = 1.0f - b2;
    const double bc1 = 1.0 - std::pow(static_cast<double>(b1), step);
    const double bc2 = 1.0 - std::pow(static_cast<double>(b2), step);
    const float step_size = static_cast<float>(static_cast<double>(cfg.lr) / bc1);
    const float inv_bc2 = static_cast<float>(1.0 / bc2);
    const float decay = static_cast<float>(1.0 - static_cast<double>(cfg.lr) * static_cast<double>(cfg.weight_decay));
    const float eps = cfg.eps;

    // Pass 1: First moment update
    for (size_t i = 0; i < n; ++i) {
        m_state[i] = b1 * m_state[i] + one_minus_b1 * grads[i];
    }
    // Pass 2: Second moment update
    for (size_t i = 0; i < n; ++i) {
        float g = grads[i];
        v_state[i] = b2 * v_state[i] + one_minus_b2 * g * g;
    }
    // Pass 3: Decoupled weight decay
    for (size_t i = 0; i < n; ++i) {
        params[i] = params[i] * decay;
    }
    // Pass 4: Bias-corrected parameter update
    for (size_t i = 0; i < n; ++i) {
        float denom = std::sqrt(v_state[i] * inv_bc2) + eps;
        params[i] -= step_size * m_state[i] / denom;
    }
}

// ============================================================================
// Unfused OpenBLAS FP32 + Scalar 4-Pass AdamW Baseline for QLoRA Training Step
// ============================================================================
struct QLoRABaselineWorkspace {
    std::vector<float> W_fp32;
    std::vector<float> Y;
    std::vector<float> dY;
    std::vector<float> H;
    std::vector<float> dH;
    std::vector<float> dA;
    std::vector<float> dB;

    void resize(int M, int N, int K, int r) {
        W_fp32.resize(static_cast<size_t>(N) * K);
        Y.resize(static_cast<size_t>(M) * N);
        dY.resize(static_cast<size_t>(M) * N);
        H.resize(static_cast<size_t>(M) * r);
        dH.resize(static_cast<size_t>(M) * r);
        dA.resize(static_cast<size_t>(r) * K);
        dB.resize(static_cast<size_t>(N) * r);
    }
};

inline double baseline_qlora_step_openblas_fp32(
    int M, int N, int K, int r,
    float scale,
    const float* X,          // [M, K]
    const Q4Block* W_q4,     // [N, K/32]
    const float* Target,     // [M, N]
    float* A,                // [r, K] in-out
    float* B,                // [N, r] in-out
    float* mA,               // [r, K] in-out
    float* vA,               // [r, K] in-out
    float* mB,               // [N, r] in-out
    float* vB,               // [N, r] in-out
    int step,
    QLoRABaselineWorkspace& ws,
    const AdamWConfig& cfg = AdamWConfig{},
    bool dequant_on_fly = true,
    float* out_Y = nullptr,
    float* out_dA = nullptr,
    float* out_dB = nullptr
) {
    // 1. Dequantize Q4_0 base weights to FP32 (unless pre-dequantized in ws.W_fp32)
    if (dequant_on_fly) {
        dequant_q4_to_fp32(N, K, W_q4, ws.W_fp32.data());
    }

    // 2. Base forward: Y[M, N] = X[M, K] @ W_fp32[N, K]^T
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, X, K, ws.W_fp32.data(), K, 0.0f, ws.Y.data(), N);

    // 3. LoRA forward: H[M, r] = X[M, K] @ A[r, K]^T; Y += scale * H @ B^T
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, r, K, 1.0f, X, K, A, K, 0.0f, ws.H.data(), r);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, r, scale, ws.H.data(), r, B, r, 1.0f, ws.Y.data(), N);

    if (out_Y) std::copy(ws.Y.begin(), ws.Y.end(), out_Y);

    // 4. MSE Loss + dY = (Y - Target) / (M * N)
    const size_t mn = static_cast<size_t>(M) * N;
    const float inv_mn_f = 1.0f / static_cast<float>(mn);
    double sum_sq = 0.0;
    for (size_t i = 0; i < mn; ++i) {
        float diff = ws.Y[i] - Target[i];
        sum_sq += static_cast<double>(diff) * static_cast<double>(diff);
        ws.dY[i] = diff * inv_mn_f;
    }
    double loss = 0.5 * sum_sq / static_cast<double>(mn);

    // 5. Backward:
    //    dB[N, r] = scale * dY[M, N]^T @ H[M, r]
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                N, r, M, scale, ws.dY.data(), N, ws.H.data(), r, 0.0f, ws.dB.data(), r);
    //    dH[M, r] = scale * dY[M, N] @ B[N, r]
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, r, N, scale, ws.dY.data(), N, B, r, 0.0f, ws.dH.data(), r);
    //    dA[r, K] = dH[M, r]^T @ X[M, K]
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                r, K, M, 1.0f, ws.dH.data(), r, X, K, 0.0f, ws.dA.data(), K);

    if (out_dA) std::copy(ws.dA.begin(), ws.dA.end(), out_dA);
    if (out_dB) std::copy(ws.dB.begin(), ws.dB.end(), out_dB);

    // 6. Unfused 4-pass scalar AdamW on A and B
    baseline_adamw_unfused_4pass_fp32(static_cast<size_t>(r) * K, A, ws.dA.data(), mA, vA, step, cfg);
    baseline_adamw_unfused_4pass_fp32(static_cast<size_t>(N) * r, B, ws.dB.data(), mB, vB, step, cfg);

    return loss;
}

} // namespace northstar::oracle
