#pragma once
// Multi-Tenant Heterogeneous-Rank LoRA + Q4_0 Base Oracle Reference & OpenBLAS Baseline
// Exact FP64-accumulated reference for:
//   Y[m, :] = X[m, :] @ dequant(W_base_q4)^T + scale_a * (X[m, :] @ A_a^T) @ B_a^T
// where a = adapter_id[m], A_a has shape [rank_a, K], B_a has shape [N, rank_a],
// and scale_a = alpha_a / rank_a.
//
// Also provides a real OpenBLAS FP32 per-request serving baseline (`cblas_sgemv`)
// simulating multi-tenant serving without adapter-batched Q4 fusion.

#include "oracle_q4.hpp"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace northstar::oracle {

struct LoRAAdapter {
    int rank = 0;
    float alpha = 0.0f;
    float scale = 0.0f;         // alpha / rank
    std::vector<float> A;       // [rank, K] row-major FP32
    std::vector<float> B;       // [N, rank] row-major FP32
};

inline LoRAAdapter make_lora_adapter(int rank, float alpha, int K, int N) {
    LoRAAdapter ad;
    ad.rank = rank;
    ad.alpha = alpha;
    ad.scale = (rank > 0) ? (alpha / static_cast<float>(rank)) : 0.0f;
    ad.A.resize(static_cast<size_t>(rank) * K);
    ad.B.resize(static_cast<size_t>(N) * rank);
    return ad;
}

// Exact FP64-accumulated reference for Multi-Tenant Q4_0 Base + Heterogeneous-Rank LoRA
inline void ref_multitenant_lora_fp64(
    int M, int N, int K,
    const float* X,                            // [M, K]
    const Q4Block* W_base_q4,                  // [N, K / Q4_BLOCK_SIZE]
    const std::vector<LoRAAdapter>& adapters,
    const int* adapter_id,                     // [M], in [0..adapters.size()-1] or < 0 for base-only
    float* Y_ref                               // [M, N]
) {
    const int nb = K / Q4_BLOCK_SIZE;

    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        float* y_row = Y_ref + static_cast<size_t>(m) * N;
        const int a = adapter_id[m];

        std::vector<double> tmp;
        const float* B_ptr = nullptr;
        int r = 0;
        if (a >= 0 && a < static_cast<int>(adapters.size())) {
            const auto& ad = adapters[a];
            r = ad.rank;
            B_ptr = ad.B.data();
            tmp.assign(static_cast<size_t>(r), 0.0);
            const double sc = static_cast<double>(ad.scale);
            for (int j = 0; j < r; ++j) {
                const float* a_row = ad.A.data() + static_cast<size_t>(j) * K;
                double s = 0.0;
                for (int k = 0; k < K; ++k) {
                    s += static_cast<double>(x_row[k]) * static_cast<double>(a_row[k]);
                }
                tmp[j] = sc * s;
            }
        }

        for (int n = 0; n < N; ++n) {
            const Q4Block* w_row = W_base_q4 + static_cast<size_t>(n) * nb;
            double acc = 0.0;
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
                acc += block_sum * s;
            }
            if (r > 0) {
                const float* b_row = B_ptr + static_cast<size_t>(n) * r;
                double lora_acc = 0.0;
                for (int j = 0; j < r; ++j) {
                    lora_acc += tmp[j] * static_cast<double>(b_row[j]);
                }
                acc += lora_acc;
            }
            y_row[n] = static_cast<float>(acc);
        }
    }
}

// Real OpenBLAS FP32 per-request serving baseline (cblas_sgemv for base + LoRA A/B per token)
// Simulates serving heterogeneous adapters without adapter-batched Q4 fusion.
inline void baseline_multitenant_lora_openblas_fp32(
    int M, int N, int K,
    const float* X,                            // [M, K]
    const float* W_base_fp32,                  // [N, K] pre-dequantized FP32 base weights
    const std::vector<LoRAAdapter>& adapters,
    const int* adapter_id,                     // [M]
    float* Y                                   // [M, N]
) {
    int max_r = 0;
    for (const auto& ad : adapters) {
        if (ad.rank > max_r) max_r = ad.rank;
    }
    std::vector<float> tmp(static_cast<size_t>(std::max(1, max_r)), 0.0f);

    for (int m = 0; m < M; ++m) {
        const float* x_m = X + static_cast<size_t>(m) * K;
        float* y_m = Y + static_cast<size_t>(m) * N;

        // Per-request FP32 base projection: y_m = W_base_fp32 [N, K] * x_m [K]
        cblas_sgemv(
            CblasRowMajor, CblasNoTrans,
            N, K,
            1.0f, W_base_fp32, K,
            x_m, 1,
            0.0f, y_m, 1
        );

        const int a = adapter_id[m];
        if (a >= 0 && a < static_cast<int>(adapters.size())) {
            const auto& ad = adapters[a];
            const int r = ad.rank;
            if (r > 0) {
                // tmp [r] = scale * A_a [r, K] * x_m [K]
                cblas_sgemv(
                    CblasRowMajor, CblasNoTrans,
                    r, K,
                    ad.scale, ad.A.data(), K,
                    x_m, 1,
                    0.0f, tmp.data(), 1
                );
                // y_m [N] += B_a [N, r] * tmp [r]
                cblas_sgemv(
                    CblasRowMajor, CblasNoTrans,
                    N, r,
                    1.0f, ad.B.data(), r,
                    tmp.data(), 1,
                    1.0f, y_m, 1
                );
            }
        }
    }
}

} // namespace northstar::oracle
