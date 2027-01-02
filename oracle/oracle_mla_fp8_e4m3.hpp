#pragma once
// Frozen FP64 Reference Oracle for NorthStar-Kernel v25.0.0:
//   1. v61: Multi-Head Latent Attention (MLA — Compressed KV Latent Cache)
//           Exact FP64 unabsorbed reference:
//             k_{h,t} = W_uk[h] * c_t,   v_{h,t} = W_uv[h] * c_t
//             score(h, i, j) = (q_{h,i}^T * k_{h,j}) / sqrt(d_h)   (j <= i if causal)
//             P(h, i, :) = softmax(score(h, i, :))
//             o_{h,i} = sum_j P(h, i, j) * v_{h,j}
//           plus naive scalar FP32 unabsorbed baseline for honest speedup measurement.
//   2. v62: OCP FP8 (E4M3fn) Block-128 Scaled GEMM + Fused SwiGLU MLP
//           Exact IEEE/OCP FP8 E4M3fn (1 sign, 4 exp bias=7, 3 mantissa, max=448.0, no Inf)
//           quantizer/dequantizer with per-block-128 FP32 scaling, exact FP64 reference
//           oracle (both raw FP64 and dequantized-weight FP64), and naive scalar FP32 baseline.
//
// FROZEN CONTRACT: SHA-256 locked in oracle/ORACLE_V25.sha256.
// Never modify this file after freezing without re-auditing all downstream kernels.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace northstar::oracle::v25 {

static constexpr int FP8_BLOCK_SIZE = 128;
static constexpr float FP8_E4M3_MAX = 448.0f;

// ============================================================================
// 1. v61 Exact FP64 Unabsorbed MLA Reference
//    Layouts:
//      Q:    [H, S, d_h]
//      C_kv: [S, d_c]
//      W_uk: [H, d_h, d_c]
//      W_uv: [H, d_h, d_c]
//      O:    [H, S, d_h]
// ============================================================================
inline void ref_mla_compressed_kv_fp64(
    int H, int S, int d_h, int d_c, int causal,
    const float* Q,
    const float* C_kv,
    const float* W_uk,
    const float* W_uv,
    float* O
) {
    if (H <= 0 || S <= 0 || d_h <= 0 || d_c <= 0 || !Q || !C_kv || !W_uk || !W_uv || !O) {
        return;
    }

    const double inv_sqrt_dh = 1.0 / std::sqrt(static_cast<double>(d_h));
    std::vector<double> K_h(static_cast<size_t>(S) * d_h, 0.0);
    std::vector<double> V_h(static_cast<size_t>(S) * d_h, 0.0);
    std::vector<double> scores(static_cast<size_t>(S), 0.0);
    std::vector<double> acc(static_cast<size_t>(d_h), 0.0);

    for (int h = 0; h < H; ++h) {
        const float* wuk_h = W_uk + static_cast<size_t>(h) * d_h * d_c;
        const float* wuv_h = W_uv + static_cast<size_t>(h) * d_h * d_c;
        const float* q_h   = Q    + static_cast<size_t>(h) * S * d_h;
        float*       o_h   = O    + static_cast<size_t>(h) * S * d_h;

        // Materialize K_h[t, d] = sum_r W_uk[h, d, r] * C_kv[t, r]
        // and         V_h[t, d] = sum_r W_uv[h, d, r] * C_kv[t, r]
        for (int t = 0; t < S; ++t) {
            const float* c_t = C_kv + static_cast<size_t>(t) * d_c;
            double* k_t = K_h.data() + static_cast<size_t>(t) * d_h;
            double* v_t = V_h.data() + static_cast<size_t>(t) * d_h;
            for (int d = 0; d < d_h; ++d) {
                const float* wuk_row = wuk_h + static_cast<size_t>(d) * d_c;
                const float* wuv_row = wuv_h + static_cast<size_t>(d) * d_c;
                double sk = 0.0;
                double sv = 0.0;
                for (int r = 0; r < d_c; ++r) {
                    const double cr = static_cast<double>(c_t[r]);
                    sk += static_cast<double>(wuk_row[r]) * cr;
                    sv += static_cast<double>(wuv_row[r]) * cr;
                }
                k_t[d] = sk;
                v_t[d] = sv;
            }
        }

        // Exact FP64 causal/full softmax attention
        for (int i = 0; i < S; ++i) {
            const int j_end = causal ? (i + 1) : S;
            const float* q_i = q_h + static_cast<size_t>(i) * d_h;
            double max_s = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < j_end; ++j) {
                const double* k_j = K_h.data() + static_cast<size_t>(j) * d_h;
                double dot = 0.0;
                for (int d = 0; d < d_h; ++d) {
                    dot += static_cast<double>(q_i[d]) * k_j[d];
                }
                const double s = dot * inv_sqrt_dh;
                scores[static_cast<size_t>(j)] = s;
                if (s > max_s) max_s = s;
            }

            double sum_w = 0.0;
            for (int j = 0; j < j_end; ++j) {
                const double w = std::exp(scores[static_cast<size_t>(j)] - max_s);
                scores[static_cast<size_t>(j)] = w;
                sum_w += w;
            }
            const double inv_sum = 1.0 / sum_w;

            std::fill(acc.begin(), acc.end(), 0.0);
            for (int j = 0; j < j_end; ++j) {
                const double p = scores[static_cast<size_t>(j)] * inv_sum;
                const double* v_j = V_h.data() + static_cast<size_t>(j) * d_h;
                for (int d = 0; d < d_h; ++d) {
                    acc[static_cast<size_t>(d)] += p * v_j[d];
                }
            }

            float* o_i = o_h + static_cast<size_t>(i) * d_h;
            for (int d = 0; d < d_h; ++d) {
                o_i[d] = static_cast<float>(acc[static_cast<size_t>(d)]);
            }
        }
    }
}

// ============================================================================
// 2. v61 Naive Single-Threaded Scalar FP32 Unabsorbed MLA Baseline
// ============================================================================
inline void scalar_mla_compressed_kv_fp32(
    int H, int S, int d_h, int d_c, int causal,
    const float* Q,
    const float* C_kv,
    const float* W_uk,
    const float* W_uv,
    float* O
) {
    if (H <= 0 || S <= 0 || d_h <= 0 || d_c <= 0 || !Q || !C_kv || !W_uk || !W_uv || !O) {
        return;
    }

    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(d_h));
    std::vector<float> K_h(static_cast<size_t>(S) * d_h, 0.0f);
    std::vector<float> V_h(static_cast<size_t>(S) * d_h, 0.0f);
    std::vector<float> scores(static_cast<size_t>(S), 0.0f);
    std::vector<float> acc(static_cast<size_t>(d_h), 0.0f);

    for (int h = 0; h < H; ++h) {
        const float* wuk_h = W_uk + static_cast<size_t>(h) * d_h * d_c;
        const float* wuv_h = W_uv + static_cast<size_t>(h) * d_h * d_c;
        const float* q_h   = Q    + static_cast<size_t>(h) * S * d_h;
        float*       o_h   = O    + static_cast<size_t>(h) * S * d_h;

        for (int t = 0; t < S; ++t) {
            const float* c_t = C_kv + static_cast<size_t>(t) * d_c;
            float* k_t = K_h.data() + static_cast<size_t>(t) * d_h;
            float* v_t = V_h.data() + static_cast<size_t>(t) * d_h;
            for (int d = 0; d < d_h; ++d) {
                const float* wuk_row = wuk_h + static_cast<size_t>(d) * d_c;
                const float* wuv_row = wuv_h + static_cast<size_t>(d) * d_c;
                float sk = 0.0f;
                float sv = 0.0f;
                for (int r = 0; r < d_c; ++r) {
                    const float cr = c_t[r];
                    sk += wuk_row[r] * cr;
                    sv += wuv_row[r] * cr;
                }
                k_t[d] = sk;
                v_t[d] = sv;
            }
        }

        for (int i = 0; i < S; ++i) {
            const int j_end = causal ? (i + 1) : S;
            const float* q_i = q_h + static_cast<size_t>(i) * d_h;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < j_end; ++j) {
                const float* k_j = K_h.data() + static_cast<size_t>(j) * d_h;
                float dot = 0.0f;
                for (int d = 0; d < d_h; ++d) {
                    dot += q_i[d] * k_j[d];
                }
                const float s = dot * inv_sqrt_dh;
                scores[static_cast<size_t>(j)] = s;
                if (s > max_s) max_s = s;
            }

            float sum_w = 0.0f;
            for (int j = 0; j < j_end; ++j) {
                const float w = std::exp(scores[static_cast<size_t>(j)] - max_s);
                scores[static_cast<size_t>(j)] = w;
                sum_w += w;
            }
            const float inv_sum = 1.0f / sum_w;

            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int j = 0; j < j_end; ++j) {
                const float p = scores[static_cast<size_t>(j)] * inv_sum;
                const float* v_j = V_h.data() + static_cast<size_t>(j) * d_h;
                for (int d = 0; d < d_h; ++d) {
                    acc[static_cast<size_t>(d)] += p * v_j[d];
                }
            }

            float* o_i = o_h + static_cast<size_t>(i) * d_h;
            for (int d = 0; d < d_h; ++d) {
                o_i[d] = acc[static_cast<size_t>(d)];
            }
        }
    }
}

// ============================================================================
// 3. v62 Exact OCP FP8 E4M3fn Codec & Block-128 Quantizer / Dequantizer
//    Format: [s:1][e:4 (bias=7)][m:3], no Inf, 0x7F/0xFF = NaN, max = 448.0f
// ============================================================================
inline float e4m3_to_fp32(uint8_t code) {
    const uint32_t sign = (code >> 7) & 1u;
    const uint32_t exp  = (code >> 3) & 0xFu;
    const uint32_t man  = code & 0x7u;

    if (exp == 0xFu && man == 0x7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    float val = 0.0f;
    if (exp == 0u) {
        // Subnormal: (-1)^s * 2^(-6) * (man / 8) = man * 2^(-9)
        val = std::ldexp(static_cast<float>(man), -9);
    } else {
        // Normal: (-1)^s * 2^(exp - 7) * (1 + man / 8)
        val = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t fp32_to_e4m3(float x) {
    if (std::isnan(x)) {
        return 0x7Fu;
    }
    const uint8_t sign_bit = (std::signbit(x) ? 0x80u : 0x00u);
    float ax = std::fabs(x);
    if (ax == 0.0f) {
        return sign_bit;
    }
    if (ax >= FP8_E4M3_MAX) {
        return static_cast<uint8_t>(sign_bit | 0x7Eu); // +/- 448.0
    }

    // Exact nearest-to-even search over the 126 non-negative finite E4M3 codes (0..126)
    uint8_t best_code = 0u;
    float best_err = ax; // error vs 0.0
    for (uint8_t c = 1u; c <= 0x7Eu; ++c) {
        const float cand = e4m3_to_fp32(c);
        const float err = std::fabs(ax - cand);
        if (err < best_err || (err == best_err && (c & 1u) == 0u)) {
            best_err = err;
            best_code = c;
        }
    }
    return static_cast<uint8_t>(sign_bit | best_code);
}

inline int fp8_num_blocks(int K) {
    return (K + FP8_BLOCK_SIZE - 1) / FP8_BLOCK_SIZE;
}

// Quantize W [N, K] FP32 -> W_q8 [N, K] uint8_t + W_scales [N, ceil(K/128)] FP32
inline void quantize_e4m3_block128(
    int N, int K,
    const float* W_fp32,
    uint8_t* W_q8,
    float* W_scales
) {
    if (N <= 0 || K <= 0 || !W_fp32 || !W_q8 || !W_scales) return;
    const int nb = fp8_num_blocks(K);
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        uint8_t* q_row = W_q8 + static_cast<size_t>(n) * K;
        float* s_row = W_scales + static_cast<size_t>(n) * nb;
        for (int b = 0; b < nb; ++b) {
            const int k0 = b * FP8_BLOCK_SIZE;
            const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
            float amax = 0.0f;
            for (int k = k0; k < k1; ++k) {
                const float a = std::fabs(w_row[k]);
                if (a > amax) amax = a;
            }
            const float scale = (amax > 0.0f) ? (amax / FP8_E4M3_MAX) : 0.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            s_row[b] = scale;
            for (int k = k0; k < k1; ++k) {
                q_row[k] = (scale > 0.0f) ? fp32_to_e4m3(w_row[k] * inv_scale) : 0u;
            }
        }
    }
}

inline void dequantize_e4m3_block128(
    int N, int K,
    const uint8_t* W_q8,
    const float* W_scales,
    float* W_out
) {
    if (N <= 0 || K <= 0 || !W_q8 || !W_scales || !W_out) return;
    const int nb = fp8_num_blocks(K);
    for (int n = 0; n < N; ++n) {
        const uint8_t* q_row = W_q8 + static_cast<size_t>(n) * K;
        const float* s_row = W_scales + static_cast<size_t>(n) * nb;
        float* o_row = W_out + static_cast<size_t>(n) * K;
        for (int b = 0; b < nb; ++b) {
            const int k0 = b * FP8_BLOCK_SIZE;
            const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
            const float sc = s_row[b];
            for (int k = k0; k < k1; ++k) {
                o_row[k] = e4m3_to_fp32(q_row[k]) * sc;
            }
        }
    }
}

// Exact FP64 reference for Block-128 FP8 E4M3 GEMM (if W_up_q8 == nullptr)
// or Fused SwiGLU MLP: Y[m, n] = SiLU(X[m] @ W_gate[n]^T) * (X[m] @ W_up[n]^T)
inline void ref_fp8_e4m3_gemm_swiglu_fp64(
    int M, int N, int K,
    const float* X,
    const uint8_t* W_gate_q8,
    const float* W_gate_scales,
    const uint8_t* W_up_q8,
    const float* W_up_scales,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_gate_q8 || !W_gate_scales || !Y) return;
    const int nb = fp8_num_blocks(K);
    const bool do_swiglu = (W_up_q8 != nullptr && W_up_scales != nullptr);

    for (int m = 0; m < M; ++m) {
        const float* x_m = X + static_cast<size_t>(m) * K;
        float* y_m = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* wg_row = W_gate_q8 + static_cast<size_t>(n) * K;
            const float* sg_row = W_gate_scales + static_cast<size_t>(n) * nb;
            double g_acc = 0.0;
            double u_acc = 0.0;
            const uint8_t* wu_row = do_swiglu ? (W_up_q8 + static_cast<size_t>(n) * K) : nullptr;
            const float* su_row = do_swiglu ? (W_up_scales + static_cast<size_t>(n) * nb) : nullptr;

            for (int b = 0; b < nb; ++b) {
                const int k0 = b * FP8_BLOCK_SIZE;
                const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                const double sg = static_cast<double>(sg_row[b]);
                double bg = 0.0;
                if (do_swiglu) {
                    const double su = static_cast<double>(su_row[b]);
                    double bu = 0.0;
                    for (int k = k0; k < k1; ++k) {
                        const double xv = static_cast<double>(x_m[k]);
                        bg += xv * static_cast<double>(e4m3_to_fp32(wg_row[k]));
                        bu += xv * static_cast<double>(e4m3_to_fp32(wu_row[k]));
                    }
                    g_acc += bg * sg;
                    u_acc += bu * su;
                } else {
                    for (int k = k0; k < k1; ++k) {
                        bg += static_cast<double>(x_m[k]) * static_cast<double>(e4m3_to_fp32(wg_row[k]));
                    }
                    g_acc += bg * sg;
                }
            }

            if (do_swiglu) {
                const double silu = g_acc / (1.0 + std::exp(-g_acc));
                y_m[n] = static_cast<float>(silu * u_acc);
            } else {
                y_m[n] = static_cast<float>(g_acc);
            }
        }
    }
}

// Exact FP64 reference directly on unquantized FP32 weights (for quantization rel_L2 verification)
inline void ref_fp32_swiglu_fp64(
    int M, int N, int K,
    const float* X,
    const float* W_gate,
    const float* W_up,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_gate || !Y) return;
    const bool do_swiglu = (W_up != nullptr);
    for (int m = 0; m < M; ++m) {
        const float* x_m = X + static_cast<size_t>(m) * K;
        float* y_m = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wg = W_gate + static_cast<size_t>(n) * K;
            const float* wu = do_swiglu ? (W_up + static_cast<size_t>(n) * K) : nullptr;
            double g = 0.0;
            double u = 0.0;
            for (int k = 0; k < K; ++k) {
                const double xv = static_cast<double>(x_m[k]);
                g += xv * static_cast<double>(wg[k]);
                if (do_swiglu) u += xv * static_cast<double>(wu[k]);
            }
            if (do_swiglu) {
                const double silu = g / (1.0 + std::exp(-g));
                y_m[n] = static_cast<float>(silu * u);
            } else {
                y_m[n] = static_cast<float>(g);
            }
        }
    }
}

// Naive single-threaded scalar FP32 baseline for Block-128 FP8 E4M3 GEMM / SwiGLU
inline void scalar_fp8_e4m3_gemm_swiglu_fp32(
    int M, int N, int K,
    const float* X,
    const uint8_t* W_gate_q8,
    const float* W_gate_scales,
    const uint8_t* W_up_q8,
    const float* W_up_scales,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_gate_q8 || !W_gate_scales || !Y) return;
    const int nb = fp8_num_blocks(K);
    const bool do_swiglu = (W_up_q8 != nullptr && W_up_scales != nullptr);

    for (int m = 0; m < M; ++m) {
        const float* x_m = X + static_cast<size_t>(m) * K;
        float* y_m = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* wg_row = W_gate_q8 + static_cast<size_t>(n) * K;
            const float* sg_row = W_gate_scales + static_cast<size_t>(n) * nb;
            float g_acc = 0.0f;
            float u_acc = 0.0f;
            const uint8_t* wu_row = do_swiglu ? (W_up_q8 + static_cast<size_t>(n) * K) : nullptr;
            const float* su_row = do_swiglu ? (W_up_scales + static_cast<size_t>(n) * nb) : nullptr;

            for (int b = 0; b < nb; ++b) {
                const int k0 = b * FP8_BLOCK_SIZE;
                const int k1 = std::min(k0 + FP8_BLOCK_SIZE, K);
                const float sg = sg_row[b];
                float bg = 0.0f;
                if (do_swiglu) {
                    const float su = su_row[b];
                    float bu = 0.0f;
                    for (int k = k0; k < k1; ++k) {
                        const float xv = x_m[k];
                        bg += xv * e4m3_to_fp32(wg_row[k]);
                        bu += xv * e4m3_to_fp32(wu_row[k]);
                    }
                    g_acc += bg * sg;
                    u_acc += bu * su;
                } else {
                    for (int k = k0; k < k1; ++k) {
                        bg += x_m[k] * e4m3_to_fp32(wg_row[k]);
                    }
                    g_acc += bg * sg;
                }
            }

            if (do_swiglu) {
                const float silu = g_acc / (1.0f + std::exp(-g_acc));
                y_m[n] = silu * u_acc;
            } else {
                y_m[n] = g_acc;
            }
        }
    }
}

} // namespace northstar::oracle::v25
