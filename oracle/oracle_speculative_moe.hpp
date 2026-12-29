#pragma once
// NorthStar-Kernel v21.0.0 — Frozen FP64 Oracle for:
//   1) v53: Top-K Sparse-Dense MoE Router + Token-Grouped INT4/FP8/FP32 SwiGLU Expert Dispatch
//   2) v54: Speculative Decoding Tree-Attention (KV Prefix + Arbitrary Causal Tree Mask)
//           & Exact Longest-Accepted-Prefix Tree Verifier
//
// FROZEN ARTIFACT: SHA-256 locked in oracle/ORACLE_V21.sha256.
// All arithmetic in reference functions is performed in IEEE-754 FP64 (double).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace northstar::oracle::v21 {

// ============================================================================
// Part 1: Quantization Formats & Exact FP64 Dequantizers (INT4 G32 & FP8 E4M3)
// ============================================================================

static constexpr int MOE_INT4_GROUP_SIZE = 32;

// Group-32 Symmetric INT4 weight matrix: N rows x K cols.
// For each row n and group g in [0, nb) where nb = (K + 31) / 32:
//   - scales[n * nb + g] is FP32 group scale (amax / 7.0f)
//   - qs[(n * nb + g) * 16 + i] packs two 4-bit offset-binary nibbles (q + 8 in [0, 15]):
//       lo nibble -> element i       (i in 0..15)
//       hi nibble -> element i + 16  (i in 0..15)
struct MoeInt4Matrix {
    int N = 0;
    int K = 0;
    int nb = 0;
    std::vector<float> scales;  // [N * nb]
    std::vector<uint8_t> qs;    // [N * nb * 16]
};

// Per-row scaled OCP FP8 E4M3 weight matrix: N rows x K cols.
// E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa, max finite = 448.0, 0x7F/0xFF = NaN -> 0.0.
struct MoeFp8Matrix {
    int N = 0;
    int K = 0;
    std::vector<float> scales;  // [N]
    std::vector<uint8_t> q;     // [N * K]
};

inline double fp8_e4m3_to_fp64(uint8_t code) {
    const uint8_t sign = (code >> 7) & 1u;
    const uint8_t exp = (code >> 3) & 0x0Fu;
    const uint8_t mant = code & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return 0.0; // NaN mapped to 0.0 in deterministic inference
    }
    double val = 0.0;
    if (exp == 0u) {
        // Subnormal: (-1)^s * 2^(-6) * (mant / 8)
        val = std::ldexp(static_cast<double>(mant) / 8.0, -6);
    } else {
        // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
        val = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t fp32_to_fp8_e4m3(float x) {
    if (!std::isfinite(x)) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    double ax = std::fabs(static_cast<double>(x));
    if (ax == 0.0) return sign;
    if (ax > 448.0) ax = 448.0;

    // Nearest representable E4M3 magnitude (0..126, excluding 127 NaN)
    uint8_t best_code = 0u;
    double best_err = std::numeric_limits<double>::infinity();
    for (uint8_t c = 0u; c < 127u; ++c) {
        double v = fp8_e4m3_to_fp64(c);
        double err = std::fabs(v - ax);
        if (err < best_err) {
            best_err = err;
            best_code = c;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

inline MoeInt4Matrix pack_moe_int4_g32(int N, int K, const float* W_fp32) {
    MoeInt4Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.nb = (K + MOE_INT4_GROUP_SIZE - 1) / MOE_INT4_GROUP_SIZE;
    mat.scales.assign(static_cast<size_t>(N) * mat.nb, 0.0f);
    mat.qs.assign(static_cast<size_t>(N) * mat.nb * 16u, 0x88u); // 0x88 -> (0, 0)

    for (int n = 0; n < N; ++n) {
        const float* row = W_fp32 + static_cast<size_t>(n) * K;
        for (int g = 0; g < mat.nb; ++g) {
            const int k0 = g * MOE_INT4_GROUP_SIZE;
            const int len = std::min(MOE_INT4_GROUP_SIZE, K - k0);
            float amax = 0.0f;
            for (int i = 0; i < len; ++i) {
                float a = std::fabs(row[k0 + i]);
                if (a > amax) amax = a;
            }
            const float scale = amax / 7.0f;
            const float inv_scale = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            mat.scales[static_cast<size_t>(n) * mat.nb + g] = scale;

            int qv[MOE_INT4_GROUP_SIZE] = {};
            for (int i = 0; i < len; ++i) {
                int q = static_cast<int>(std::lround(row[k0 + i] * inv_scale));
                qv[i] = std::clamp(q, -8, 7);
            }
            uint8_t* dst = mat.qs.data() + (static_cast<size_t>(n) * mat.nb + g) * 16u;
            for (int i = 0; i < 16; ++i) {
                uint8_t lo = static_cast<uint8_t>(qv[i] + 8);
                uint8_t hi = static_cast<uint8_t>(qv[i + 16] + 8);
                dst[i] = static_cast<uint8_t>((hi << 4) | (lo & 0x0Fu));
            }
        }
    }
    return mat;
}

inline MoeFp8Matrix pack_moe_fp8_e4m3(int N, int K, const float* W_fp32) {
    MoeFp8Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.scales.assign(static_cast<size_t>(N), 0.0f);
    mat.q.assign(static_cast<size_t>(N) * K, 0u);

    for (int n = 0; n < N; ++n) {
        const float* row = W_fp32 + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = std::fabs(row[k]);
            if (a > amax) amax = a;
        }
        const float scale = amax / 448.0f;
        const float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        mat.scales[static_cast<size_t>(n)] = scale;
        uint8_t* dst = mat.q.data() + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) {
            dst[k] = fp32_to_fp8_e4m3(row[k] * inv_scale);
        }
    }
    return mat;
}

// ============================================================================
// Part 2: Exact FP64 Top-K MoE Router, Token Binning & Grouped SwiGLU Oracle
// ============================================================================

struct MoeRoutingPlan {
    int M = 0;
    int E = 0;
    int top_k = 0;
    std::vector<int> token_expert_ids;      // [M * top_k]
    std::vector<double> token_weights;      // [M * top_k]
    std::vector<int> expert_offsets;        // [E + 1]
    std::vector<int> sorted_token_ids;      // [M * top_k]
    std::vector<double> sorted_weights;     // [M * top_k]
};

inline MoeRoutingPlan ref_moe_router_topk_fp64(
    int M, int D, int E, int top_k,
    const float* X,         // [M, D]
    const float* W_router   // [E, D]
) {
    MoeRoutingPlan plan;
    plan.M = M;
    plan.E = E;
    plan.top_k = top_k;
    plan.token_expert_ids.assign(static_cast<size_t>(M) * top_k, 0);
    plan.token_weights.assign(static_cast<size_t>(M) * top_k, 0.0);

    std::vector<int> counts(static_cast<size_t>(E), 0);
    std::vector<double> logits(static_cast<size_t>(E), 0.0);
    std::vector<double> probs(static_cast<size_t>(E), 0.0);
    std::vector<int> order(static_cast<size_t>(E), 0);

    for (int m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * D;
        double max_l = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < E; ++e) {
            const float* wr = W_router + static_cast<size_t>(e) * D;
            double acc = 0.0;
            for (int d = 0; d < D; ++d) {
                acc += static_cast<double>(xm[d]) * static_cast<double>(wr[d]);
            }
            logits[static_cast<size_t>(e)] = acc;
            if (acc > max_l) max_l = acc;
            order[static_cast<size_t>(e)] = e;
        }
        double sum_exp = 0.0;
        for (int e = 0; e < E; ++e) {
            double ex = std::exp(logits[static_cast<size_t>(e)] - max_l);
            probs[static_cast<size_t>(e)] = ex;
            sum_exp += ex;
        }
        for (int e = 0; e < E; ++e) {
            probs[static_cast<size_t>(e)] /= sum_exp;
        }

        // Deterministic top-K by descending logit, tie-break ascending expert id
        std::partial_sort(
            order.begin(), order.begin() + top_k, order.end(),
            [&](int a, int b) {
                if (logits[static_cast<size_t>(a)] != logits[static_cast<size_t>(b)]) {
                    return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
                }
                return a < b;
            }
        );

        double w_sum = 0.0;
        for (int r = 0; r < top_k; ++r) {
            w_sum += probs[static_cast<size_t>(order[static_cast<size_t>(r)])];
        }
        for (int r = 0; r < top_k; ++r) {
            int eid = order[static_cast<size_t>(r)];
            double w = (w_sum > 0.0) ? (probs[static_cast<size_t>(eid)] / w_sum) : (1.0 / top_k);
            plan.token_expert_ids[static_cast<size_t>(m) * top_k + r] = eid;
            plan.token_weights[static_cast<size_t>(m) * top_k + r] = w;
            counts[static_cast<size_t>(eid)] += 1;
        }
    }

    plan.expert_offsets.assign(static_cast<size_t>(E) + 1u, 0);
    for (int e = 0; e < E; ++e) {
        plan.expert_offsets[static_cast<size_t>(e) + 1u] =
            plan.expert_offsets[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
    }

    const int total_assign = M * top_k;
    plan.sorted_token_ids.assign(static_cast<size_t>(total_assign), 0);
    plan.sorted_weights.assign(static_cast<size_t>(total_assign), 0.0);
    std::vector<int> cursor = plan.expert_offsets;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < top_k; ++r) {
            int eid = plan.token_expert_ids[static_cast<size_t>(m) * top_k + r];
            double w = plan.token_weights[static_cast<size_t>(m) * top_k + r];
            int pos = cursor[static_cast<size_t>(eid)]++;
            plan.sorted_token_ids[static_cast<size_t>(pos)] = m;
            plan.sorted_weights[static_cast<size_t>(pos)] = w;
        }
    }
    return plan;
}

inline double silu_fp64(double x) {
    return x / (1.0 + std::exp(-x));
}

inline double dot_int4_row_fp64(int K, const double* x, const MoeInt4Matrix& W, int n) {
    double acc = 0.0;
    const int nb = W.nb;
    const float* scales = W.scales.data() + static_cast<size_t>(n) * nb;
    const uint8_t* qs = W.qs.data() + static_cast<size_t>(n) * nb * 16u;
    for (int g = 0; g < nb; ++g) {
        const int k0 = g * MOE_INT4_GROUP_SIZE;
        const int len = std::min(MOE_INT4_GROUP_SIZE, K - k0);
        const double s = static_cast<double>(scales[g]);
        const uint8_t* qb = qs + static_cast<size_t>(g) * 16u;
        double gsum = 0.0;
        for (int i = 0; i < 16; ++i) {
            const int lo = static_cast<int>(qb[i] & 0x0Fu) - 8;
            const int hi = static_cast<int>(qb[i] >> 4) - 8;
            if (i < len) gsum += x[k0 + i] * static_cast<double>(lo);
            if (i + 16 < len) gsum += x[k0 + i + 16] * static_cast<double>(hi);
        }
        acc += gsum * s;
    }
    return acc;
}

inline double dot_fp8_row_fp64(int K, const double* x, const MoeFp8Matrix& W, int n) {
    const double s = static_cast<double>(W.scales[static_cast<size_t>(n)]);
    const uint8_t* row = W.q.data() + static_cast<size_t>(n) * K;
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        acc += x[k] * fp8_e4m3_to_fp64(row[k]);
    }
    return acc * s;
}

// Exact FP64 MoE SwiGLU Reference with FP32 weights
inline MoeRoutingPlan ref_moe_swiglu_fp32_fp64(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const std::vector<const float*>& W_gate,  // [E], each [FFN, D]
    const std::vector<const float*>& W_up,    // [E], each [FFN, D]
    const std::vector<const float*>& W_down,  // [E], each [D, FFN]
    float* Y_out
) {
    MoeRoutingPlan plan = ref_moe_router_topk_fp64(M, D, E, top_k, X, W_router);
    std::vector<double> Y_acc(static_cast<size_t>(M) * D, 0.0);
    std::vector<double> x_d(static_cast<size_t>(D), 0.0);
    std::vector<double> h_d(static_cast<size_t>(FFN), 0.0);

    for (int e = 0; e < E; ++e) {
        const int beg = plan.expert_offsets[static_cast<size_t>(e)];
        const int end = plan.expert_offsets[static_cast<size_t>(e) + 1u];
        const float* wg = W_gate[static_cast<size_t>(e)];
        const float* wu = W_up[static_cast<size_t>(e)];
        const float* wd = W_down[static_cast<size_t>(e)];
        for (int p = beg; p < end; ++p) {
            const int m = plan.sorted_token_ids[static_cast<size_t>(p)];
            const double w = plan.sorted_weights[static_cast<size_t>(p)];
            const float* xm = X + static_cast<size_t>(m) * D;
            for (int d = 0; d < D; ++d) x_d[static_cast<size_t>(d)] = static_cast<double>(xm[d]);
            for (int f = 0; f < FFN; ++f) {
                const float* wgf = wg + static_cast<size_t>(f) * D;
                const float* wuf = wu + static_cast<size_t>(f) * D;
                double g_acc = 0.0, u_acc = 0.0;
                for (int d = 0; d < D; ++d) {
                    g_acc += x_d[static_cast<size_t>(d)] * static_cast<double>(wgf[d]);
                    u_acc += x_d[static_cast<size_t>(d)] * static_cast<double>(wuf[d]);
                }
                h_d[static_cast<size_t>(f)] = silu_fp64(g_acc) * u_acc;
            }
            double* ym = Y_acc.data() + static_cast<size_t>(m) * D;
            for (int d = 0; d < D; ++d) {
                const float* wdd = wd + static_cast<size_t>(d) * FFN;
                double out_val = 0.0;
                for (int f = 0; f < FFN; ++f) {
                    out_val += h_d[static_cast<size_t>(f)] * static_cast<double>(wdd[f]);
                }
                ym[d] += w * out_val;
            }
        }
    }
    for (size_t i = 0; i < Y_acc.size(); ++i) Y_out[i] = static_cast<float>(Y_acc[i]);
    return plan;
}

// Exact FP64 MoE SwiGLU Reference with Group-32 INT4 weights
inline MoeRoutingPlan ref_moe_swiglu_int4_fp64(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const std::vector<MoeInt4Matrix>& W_gate,
    const std::vector<MoeInt4Matrix>& W_up,
    const std::vector<MoeInt4Matrix>& W_down,
    float* Y_out
) {
    MoeRoutingPlan plan = ref_moe_router_topk_fp64(M, D, E, top_k, X, W_router);
    std::vector<double> Y_acc(static_cast<size_t>(M) * D, 0.0);
    std::vector<double> x_d(static_cast<size_t>(D), 0.0);
    std::vector<double> h_d(static_cast<size_t>(FFN), 0.0);

    for (int e = 0; e < E; ++e) {
        const int beg = plan.expert_offsets[static_cast<size_t>(e)];
        const int end = plan.expert_offsets[static_cast<size_t>(e) + 1u];
        for (int p = beg; p < end; ++p) {
            const int m = plan.sorted_token_ids[static_cast<size_t>(p)];
            const double w = plan.sorted_weights[static_cast<size_t>(p)];
            const float* xm = X + static_cast<size_t>(m) * D;
            for (int d = 0; d < D; ++d) x_d[static_cast<size_t>(d)] = static_cast<double>(xm[d]);
            for (int f = 0; f < FFN; ++f) {
                double g_val = dot_int4_row_fp64(D, x_d.data(), W_gate[static_cast<size_t>(e)], f);
                double u_val = dot_int4_row_fp64(D, x_d.data(), W_up[static_cast<size_t>(e)], f);
                h_d[static_cast<size_t>(f)] = silu_fp64(g_val) * u_val;
            }
            double* ym = Y_acc.data() + static_cast<size_t>(m) * D;
            for (int d = 0; d < D; ++d) {
                double out_val = dot_int4_row_fp64(FFN, h_d.data(), W_down[static_cast<size_t>(e)], d);
                ym[d] += w * out_val;
            }
        }
    }
    for (size_t i = 0; i < Y_acc.size(); ++i) Y_out[i] = static_cast<float>(Y_acc[i]);
    return plan;
}

// Exact FP64 MoE SwiGLU Reference with OCP FP8 E4M3 weights
inline MoeRoutingPlan ref_moe_swiglu_fp8_fp64(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const std::vector<MoeFp8Matrix>& W_gate,
    const std::vector<MoeFp8Matrix>& W_up,
    const std::vector<MoeFp8Matrix>& W_down,
    float* Y_out
) {
    MoeRoutingPlan plan = ref_moe_router_topk_fp64(M, D, E, top_k, X, W_router);
    std::vector<double> Y_acc(static_cast<size_t>(M) * D, 0.0);
    std::vector<double> x_d(static_cast<size_t>(D), 0.0);
    std::vector<double> h_d(static_cast<size_t>(FFN), 0.0);

    for (int e = 0; e < E; ++e) {
        const int beg = plan.expert_offsets[static_cast<size_t>(e)];
        const int end = plan.expert_offsets[static_cast<size_t>(e) + 1u];
        for (int p = beg; p < end; ++p) {
            const int m = plan.sorted_token_ids[static_cast<size_t>(p)];
            const double w = plan.sorted_weights[static_cast<size_t>(p)];
            const float* xm = X + static_cast<size_t>(m) * D;
            for (int d = 0; d < D; ++d) x_d[static_cast<size_t>(d)] = static_cast<double>(xm[d]);
            for (int f = 0; f < FFN; ++f) {
                double g_val = dot_fp8_row_fp64(D, x_d.data(), W_gate[static_cast<size_t>(e)], f);
                double u_val = dot_fp8_row_fp64(D, x_d.data(), W_up[static_cast<size_t>(e)], f);
                h_d[static_cast<size_t>(f)] = silu_fp64(g_val) * u_val;
            }
            double* ym = Y_acc.data() + static_cast<size_t>(m) * D;
            for (int d = 0; d < D; ++d) {
                double out_val = dot_fp8_row_fp64(FFN, h_d.data(), W_down[static_cast<size_t>(e)], d);
                ym[d] += w * out_val;
            }
        }
    }
    for (size_t i = 0; i < Y_acc.size(); ++i) Y_out[i] = static_cast<float>(Y_acc[i]);
    return plan;
}

// ============================================================================
// Part 3: Exact FP64 Speculative Decoding Tree-Attention & Prefix Verifier
// ============================================================================

struct SpecTree {
    int K_tree = 0;
    std::vector<int> parent;           // [K_tree], parent[0] = -1, parent[i] < i
    std::vector<int> depth;            // [K_tree]
    std::vector<int> token_id;         // [K_tree]
    std::vector<uint8_t> mask;         // [K_tree * K_tree], 1 iff k is ancestor of q or k == q
    int mask_words = 0;                // ceil(K_tree / 64)
    std::vector<uint64_t> bitmask;     // [K_tree * mask_words]
    std::vector<std::vector<int>> ancestors; // ancestors[q] sorted ascending (ends with q)

    void build_tables() {
        K_tree = static_cast<int>(parent.size());
        depth.assign(static_cast<size_t>(K_tree), 0);
        mask.assign(static_cast<size_t>(K_tree) * K_tree, 0u);
        mask_words = (K_tree + 63) / 64;
        bitmask.assign(static_cast<size_t>(K_tree) * mask_words, 0ULL);
        ancestors.assign(static_cast<size_t>(K_tree), {});

        for (int i = 0; i < K_tree; ++i) {
            if (parent[static_cast<size_t>(i)] >= 0) {
                depth[static_cast<size_t>(i)] = depth[static_cast<size_t>(parent[static_cast<size_t>(i)])] + 1;
            }
            int cur = i;
            while (cur >= 0) {
                mask[static_cast<size_t>(i) * K_tree + cur] = 1u;
                bitmask[static_cast<size_t>(i) * mask_words + (cur >> 6)] |= (1ULL << (cur & 63));
                ancestors[static_cast<size_t>(i)].push_back(cur);
                cur = parent[static_cast<size_t>(cur)];
            }
            std::reverse(ancestors[static_cast<size_t>(i)].begin(), ancestors[static_cast<size_t>(i)].end());
        }
    }
};

// Exact FP64 Tree-Attention over L_kv prefix KV-cache + K_tree draft tree tokens.
// Layouts:
//   Q:         [H, K_tree, HD]
//   K_prefix:  [KVH, L_kv, HD]
//   V_prefix:  [KVH, L_kv, HD]
//   K_tree_kv: [KVH, K_tree, HD]
//   V_tree_kv: [KVH, K_tree, HD]
//   O:         [H, K_tree, HD]
inline void ref_spec_tree_attn_fp64(
    int H, int KVH, int L_kv, int K_tree, int HD,
    const float* Q,
    const float* K_prefix,
    const float* V_prefix,
    const float* K_tree_kv,
    const float* V_tree_kv,
    const uint8_t* ancestor_mask, // [K_tree * K_tree]
    float* O
) {
    const int gqa_ratio = H / KVH;
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));

    std::vector<double> scores_pref(static_cast<size_t>(L_kv), 0.0);
    std::vector<double> scores_tree(static_cast<size_t>(K_tree), 0.0);
    std::vector<double> out_acc(static_cast<size_t>(HD), 0.0);

    for (int h = 0; h < H; ++h) {
        const int kvh = h / gqa_ratio;
        const float* Kp_h = K_prefix + static_cast<size_t>(kvh) * L_kv * HD;
        const float* Vp_h = V_prefix + static_cast<size_t>(kvh) * L_kv * HD;
        const float* Kt_h = K_tree_kv + static_cast<size_t>(kvh) * K_tree * HD;
        const float* Vt_h = V_tree_kv + static_cast<size_t>(kvh) * K_tree * HD;

        for (int q = 0; q < K_tree; ++q) {
            const float* q_ptr = Q + (static_cast<size_t>(h) * K_tree + q) * HD;
            double max_s = -std::numeric_limits<double>::infinity();

            for (int j = 0; j < L_kv; ++j) {
                const float* k_ptr = Kp_h + static_cast<size_t>(j) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) {
                    dot += static_cast<double>(q_ptr[d]) * static_cast<double>(k_ptr[d]);
                }
                double s = dot * scale;
                scores_pref[static_cast<size_t>(j)] = s;
                if (s > max_s) max_s = s;
            }

            const uint8_t* mrow = ancestor_mask + static_cast<size_t>(q) * K_tree;
            for (int k = 0; k < K_tree; ++k) {
                if (mrow[k] == 0u) continue;
                const float* k_ptr = Kt_h + static_cast<size_t>(k) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) {
                    dot += static_cast<double>(q_ptr[d]) * static_cast<double>(k_ptr[d]);
                }
                double s = dot * scale;
                scores_tree[static_cast<size_t>(k)] = s;
                if (s > max_s) max_s = s;
            }

            double sum_exp = 0.0;
            std::fill(out_acc.begin(), out_acc.end(), 0.0);

            for (int j = 0; j < L_kv; ++j) {
                double w = std::exp(scores_pref[static_cast<size_t>(j)] - max_s);
                sum_exp += w;
                const float* v_ptr = Vp_h + static_cast<size_t>(j) * HD;
                for (int d = 0; d < HD; ++d) {
                    out_acc[static_cast<size_t>(d)] += w * static_cast<double>(v_ptr[d]);
                }
            }

            for (int k = 0; k < K_tree; ++k) {
                if (mrow[k] == 0u) continue;
                double w = std::exp(scores_tree[static_cast<size_t>(k)] - max_s);
                sum_exp += w;
                const float* v_ptr = Vt_h + static_cast<size_t>(k) * HD;
                for (int d = 0; d < HD; ++d) {
                    out_acc[static_cast<size_t>(d)] += w * static_cast<double>(v_ptr[d]);
                }
            }

            const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            float* o_ptr = O + (static_cast<size_t>(h) * K_tree + q) * HD;
            for (int d = 0; d < HD; ++d) {
                o_ptr[d] = static_cast<float>(out_acc[static_cast<size_t>(d)] * inv_sum);
            }
        }
    }
}

struct TreeVerifyResult {
    std::vector<int> accepted_nodes;   // tree node indices accepted along the path (starts with 0)
    std::vector<int> accepted_tokens;  // emitted tokens: matched draft tokens + final bonus token
};

// Exact greedy longest-accepted-prefix verifier over arbitrary draft tree.
// Matches sequential autoregressive decoding bit-for-bit:
//   - target_logits: [K_tree, V]
//   - Starting at root node 0, computes pred = argmax(target_logits[cur]).
//   - If any child c of cur has token_id[c] == pred, accepts c and advances cur = c.
//   - Otherwise appends bonus token pred and terminates.
inline TreeVerifyResult ref_verify_spec_tree_exact(
    int K_tree, int V,
    const int* parent,
    const int* token_id,
    const float* target_logits
) {
    TreeVerifyResult res;
    if (K_tree <= 0 || V <= 0) return res;

    int cur = 0;
    res.accepted_nodes.push_back(0);

    while (true) {
        const float* logits = target_logits + static_cast<size_t>(cur) * V;
        int best_tok = 0;
        double best_val = static_cast<double>(logits[0]);
        for (int v = 1; v < V; ++v) {
            double val = static_cast<double>(logits[v]);
            if (val > best_val) {
                best_val = val;
                best_tok = v;
            }
        }

        int matched_child = -1;
        for (int c = cur + 1; c < K_tree; ++c) {
            if (parent[c] == cur && token_id[c] == best_tok) {
                matched_child = c;
                break;
            }
        }

        res.accepted_tokens.push_back(best_tok);
        if (matched_child >= 0) {
            res.accepted_nodes.push_back(matched_child);
            cur = matched_child;
        } else {
            break;
        }
    }
    return res;
}

} // namespace northstar::oracle::v21
