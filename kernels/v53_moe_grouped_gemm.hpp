#pragma once
// v53_moe_grouped_gemm:
// AVX2 + FMA + OpenMP Top-K Sparse-Dense MoE Router & Token-Grouped INT4 / FP8 / FP32
// Fused SwiGLU Expert Dispatch.
//
// Key design features:
//   1. Exact deterministic Top-K softmax router + token permutation/binning by expert.
//   2. LPT-sorted (largest-bucket-first) OpenMP dynamic expert-level load-balanced dispatch.
//   3. 4-token register-tiled AVX2+FMA fused dequant + SwiGLU microkernels:
//        - Group-32 Symmetric INT4 (in-register nibble unpack, 4x amortized across 4 tokens)
//        - OCP FP8 E4M3 (1 KiB L1d LUT, 4x amortized across 4 tokens)
//        - Exact FP32 (for exact <1e-5 verification and baseline comparison)
//   4. Lock-free, race-free deterministic weighted scatter-add (zero atomics).
//   5. Full arbitrary/odd-shape support (non-multiple of 4/8/32) — ASan+UBSan clean.

#include "../oracle/oracle_speculative_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v53 {

using northstar::oracle::v21::MOE_INT4_GROUP_SIZE;
using northstar::oracle::v21::MoeFp8Matrix;
using northstar::oracle::v21::MoeInt4Matrix;
using northstar::oracle::v21::fp8_e4m3_to_fp64;

// ============================================================================
// L1d-Resident FP8 E4M3 -> FP32 Decode LUT (256 * 4B = 1 KiB)
// ============================================================================

inline const float* get_fp8_e4m3_lut_f32() {
    static const struct LutInit {
        alignas(64) float table[256];
        LutInit() {
            for (int i = 0; i < 256; ++i) {
                table[i] = static_cast<float>(fp8_e4m3_to_fp64(static_cast<uint8_t>(i)));
            }
        }
    } kLut;
    return kLut.table;
}

inline uint8_t fp32_to_fp8_e4m3_fast(float x) {
    if (!std::isfinite(x)) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = std::min(std::fabs(x), 448.0f);
    if (ax == 0.0f) return sign;
    const float* lut = get_fp8_e4m3_lut_f32(); // lut[0..126] strictly increasing
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (lut[mid] < ax) lo = mid + 1;
        else hi = mid;
    }
    int best = lo;
    if (lo > 0 && (ax - lut[lo - 1]) <= (lut[lo] - ax)) {
        best = lo - 1;
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

inline MoeFp8Matrix pack_moe_fp8_e4m3_fast_omp(int N, int K, const float* W_fp32) {
    MoeFp8Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.scales.assign(static_cast<size_t>(N), 0.0f);
    mat.q.assign(static_cast<size_t>(N) * K, 0u);
    #pragma omp parallel for schedule(static) if(N >= 16)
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
            dst[k] = fp32_to_fp8_e4m3_fast(row[k] * inv_scale);
        }
    }
    return mat;
}

inline MoeInt4Matrix pack_moe_int4_g32_fast_omp(int N, int K, const float* W_fp32) {
    MoeInt4Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.nb = (K + MOE_INT4_GROUP_SIZE - 1) / MOE_INT4_GROUP_SIZE;
    mat.scales.assign(static_cast<size_t>(N) * mat.nb, 0.0f);
    mat.qs.assign(static_cast<size_t>(N) * mat.nb * 16u, 0x88u);
    #pragma omp parallel for schedule(static) if(N >= 16)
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

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float fast_silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// ============================================================================
// Reusable Workspace (Zero Per-Call Heap Churn in Hot Loops)
// ============================================================================

struct MoeGroupedWorkspace {
    std::vector<int> token_expert_ids;   // [M * top_k]
    std::vector<float> token_weights;    // [M * top_k]
    std::vector<int> expert_offsets;     // [E + 1]
    std::vector<int> sorted_token_ids;   // [M * top_k]
    std::vector<int> slot_to_perm_pos;   // [M * top_k]
    std::vector<int> active_experts;     // [<= E], sorted by descending token count
    std::vector<float> X_perm;           // [M * top_k, D]
    std::vector<float> H_perm;           // [M * top_k, FFN]
    std::vector<float> Y_perm;           // [M * top_k, D]
};

// ============================================================================
// Step 1: AVX2+FMA Top-K Softmax Router + Expert Binning & Contiguous Gather
// ============================================================================

inline void route_and_bin_avx2_omp(
    int M, int D, int E, int top_k,
    const float* X,         // [M, D]
    const float* W_router,  // [E, D]
    MoeGroupedWorkspace& ws
) {
    const int total = M * top_k;
    ws.token_expert_ids.resize(static_cast<size_t>(total));
    ws.token_weights.resize(static_cast<size_t>(total));
    ws.expert_offsets.assign(static_cast<size_t>(E) + 1u, 0);
    ws.sorted_token_ids.resize(static_cast<size_t>(total));
    ws.slot_to_perm_pos.resize(static_cast<size_t>(total));
    ws.X_perm.resize(static_cast<size_t>(total) * D);

    #pragma omp parallel if(M >= 8 && E * D >= 2048)
    {
        std::vector<double> logits(static_cast<size_t>(E), 0.0);
        std::vector<double> probs(static_cast<size_t>(E), 0.0);
        std::vector<int> order(static_cast<size_t>(E), 0);

        #pragma omp for schedule(static)
        for (int m = 0; m < M; ++m) {
            const float* xm = X + static_cast<size_t>(m) * D;
            double max_l = -std::numeric_limits<double>::infinity();

            for (int e = 0; e < E; ++e) {
                const float* wr = W_router + static_cast<size_t>(e) * D;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                int d = 0;
                for (; d + 16 <= D; d += 16) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + d), _mm256_loadu_ps(wr + d), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + d + 8), _mm256_loadu_ps(wr + d + 8), acc1);
                }
                acc0 = _mm256_add_ps(acc0, acc1);
                for (; d + 8 <= D; d += 8) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + d), _mm256_loadu_ps(wr + d), acc0);
                }
                double sum = static_cast<double>(hsum256_ps(acc0));
                for (; d < D; ++d) {
                    sum += static_cast<double>(xm[d]) * static_cast<double>(wr[d]);
                }
                logits[static_cast<size_t>(e)] = sum;
                if (sum > max_l) max_l = sum;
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
                ws.token_expert_ids[static_cast<size_t>(m) * top_k + r] = eid;
                ws.token_weights[static_cast<size_t>(m) * top_k + r] = static_cast<float>(w);
            }
        }
    }

    // Histogram + prefix sum
    for (int i = 0; i < total; ++i) {
        ws.expert_offsets[static_cast<size_t>(ws.token_expert_ids[static_cast<size_t>(i)]) + 1u] += 1;
    }
    for (int e = 0; e < E; ++e) {
        ws.expert_offsets[static_cast<size_t>(e) + 1u] += ws.expert_offsets[static_cast<size_t>(e)];
    }

    // Permute token indices + build reverse map for lock-free scatter-add
    std::vector<int> cursor = ws.expert_offsets;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < top_k; ++r) {
            const size_t slot = static_cast<size_t>(m) * top_k + r;
            const int eid = ws.token_expert_ids[slot];
            const int pos = cursor[static_cast<size_t>(eid)]++;
            ws.sorted_token_ids[static_cast<size_t>(pos)] = m;
            ws.slot_to_perm_pos[slot] = pos;
        }
    }

    // Contiguous activation gather into X_perm
    #pragma omp parallel for schedule(static) if(total >= 16)
    for (int pos = 0; pos < total; ++pos) {
        const int m = ws.sorted_token_ids[static_cast<size_t>(pos)];
        std::memcpy(
            ws.X_perm.data() + static_cast<size_t>(pos) * D,
            X + static_cast<size_t>(m) * D,
            static_cast<size_t>(D) * sizeof(float)
        );
    }

    // LPT-sorted active experts (largest token bucket first for optimal dynamic load balance)
    ws.active_experts.clear();
    ws.active_experts.reserve(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
        if (ws.expert_offsets[static_cast<size_t>(e) + 1u] > ws.expert_offsets[static_cast<size_t>(e)]) {
            ws.active_experts.push_back(e);
        }
    }
    std::sort(ws.active_experts.begin(), ws.active_experts.end(), [&](int a, int b) {
        int ca = ws.expert_offsets[static_cast<size_t>(a) + 1u] - ws.expert_offsets[static_cast<size_t>(a)];
        int cb = ws.expert_offsets[static_cast<size_t>(b) + 1u] - ws.expert_offsets[static_cast<size_t>(b)];
        return (ca != cb) ? (ca > cb) : (a < b);
    });
}

// ============================================================================
// Step 2: Lock-Free Deterministic AVX2 Weighted Scatter-Add
// ============================================================================

inline void scatter_add_avx2_omp(
    int M, int D, int top_k,
    const MoeGroupedWorkspace& ws,
    float* Y_out
) {
    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int m = 0; m < M; ++m) {
        float* ym = Y_out + static_cast<size_t>(m) * D;
        const size_t base = static_cast<size_t>(m) * top_k;

        // First slot initializes ym
        {
            const int pos0 = ws.slot_to_perm_pos[base];
            const float w0 = ws.token_weights[base];
            const float* yp0 = ws.Y_perm.data() + static_cast<size_t>(pos0) * D;
            const __m256 vw0 = _mm256_set1_ps(w0);
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                _mm256_storeu_ps(ym + d, _mm256_mul_ps(vw0, _mm256_loadu_ps(yp0 + d)));
            }
            for (; d < D; ++d) {
                ym[d] = w0 * yp0[d];
            }
        }
        // Remaining slots accumulate via FMA
        for (int r = 1; r < top_k; ++r) {
            const int pos = ws.slot_to_perm_pos[base + r];
            const float w = ws.token_weights[base + r];
            const float* yp = ws.Y_perm.data() + static_cast<size_t>(pos) * D;
            const __m256 vw = _mm256_set1_ps(w);
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 cur = _mm256_loadu_ps(ym + d);
                _mm256_storeu_ps(ym + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(yp + d), cur));
            }
            for (; d < D; ++d) {
                ym[d] += w * yp[d];
            }
        }
    }
}

// ============================================================================
// Microkernels: 4-Token Register-Tiled AVX2+FMA GEMM (FP32 / INT4-G32 / FP8-E4M3)
// ============================================================================

// Helper: unpack 16 packed bytes (32 INT4 values) into four __m256 float vectors scaled by s
inline void unpack_int4_g32_avx2(
    const uint8_t* qb, float scale,
    __m256& w0, __m256& w1, __m256& w2, __m256& w3
) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);

    const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
    const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);

    const __m256 vs = _mm256_set1_ps(scale);
    w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8)), vs);
    w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8))), vs);
    w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8)), vs);
    w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8))), vs);
}

// Helper: decode 8 FP8 E4M3 bytes via L1d LUT into __m256
inline __m256 load_fp8_x8_avx2(const uint8_t* p, const float* lut) {
    return _mm256_setr_ps(
        lut[p[0]], lut[p[1]], lut[p[2]], lut[p[3]],
        lut[p[4]], lut[p[5]], lut[p[6]], lut[p[7]]
    );
}

// --- INT4 G32: Grouped Matmul Y[M_e, N] = X[M_e, K] @ W_int4[N, K]^T ---
inline void gemm_int4_g32_grouped_avx2(
    int M_e, int N, int K,
    const float* X,
    const MoeInt4Matrix& W,
    float* Y
) {
    const int nb = W.nb;
    const int full_groups = K / MOE_INT4_GROUP_SIZE;
    const int rem_k = K - full_groups * MOE_INT4_GROUP_SIZE;

    int m = 0;
    for (; m + 4 <= M_e; m += 4) {
        const float* x0 = X + static_cast<size_t>(m + 0) * K;
        const float* x1 = X + static_cast<size_t>(m + 1) * K;
        const float* x2 = X + static_cast<size_t>(m + 2) * K;
        const float* x3 = X + static_cast<size_t>(m + 3) * K;

        for (int n = 0; n < N; ++n) {
            const float* sc = W.scales.data() + static_cast<size_t>(n) * nb;
            const uint8_t* qs = W.qs.data() + static_cast<size_t>(n) * nb * 16u;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();

            for (int g = 0; g < full_groups; ++g) {
                __m256 w0, w1, w2, w3;
                unpack_int4_g32_avx2(qs + static_cast<size_t>(g) * 16u, sc[g], w0, w1, w2, w3);
                const int k0 = g * 32;

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k0 + 0),  w0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k0 + 0),  w0, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k0 + 0),  w0, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k0 + 0),  w0, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k0 + 8),  w1, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k0 + 8),  w1, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k0 + 8),  w1, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k0 + 8),  w1, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k0 + 16), w2, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k0 + 16), w2, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k0 + 16), w2, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k0 + 16), w2, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k0 + 24), w3, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k0 + 24), w3, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k0 + 24), w3, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k0 + 24), w3, a3);
            }

            float s0 = hsum256_ps(a0);
            float s1 = hsum256_ps(a1);
            float s2 = hsum256_ps(a2);
            float s3 = hsum256_ps(a3);

            if (rem_k > 0) {
                const int g = full_groups;
                const int k0 = g * 32;
                const float scale = sc[g];
                const uint8_t* qb = qs + static_cast<size_t>(g) * 16u;
                for (int i = 0; i < 16; ++i) {
                    const float lo = static_cast<float>(static_cast<int>(qb[i] & 0x0Fu) - 8) * scale;
                    const float hi = static_cast<float>(static_cast<int>(qb[i] >> 4) - 8) * scale;
                    if (i < rem_k) {
                        s0 += x0[k0 + i] * lo;
                        s1 += x1[k0 + i] * lo;
                        s2 += x2[k0 + i] * lo;
                        s3 += x3[k0 + i] * lo;
                    }
                    if (i + 16 < rem_k) {
                        s0 += x0[k0 + i + 16] * hi;
                        s1 += x1[k0 + i + 16] * hi;
                        s2 += x2[k0 + i + 16] * hi;
                        s3 += x3[k0 + i + 16] * hi;
                    }
                }
            }

            Y[static_cast<size_t>(m + 0) * N + n] = s0;
            Y[static_cast<size_t>(m + 1) * N + n] = s1;
            Y[static_cast<size_t>(m + 2) * N + n] = s2;
            Y[static_cast<size_t>(m + 3) * N + n] = s3;
        }
    }

    for (; m < M_e; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* sc = W.scales.data() + static_cast<size_t>(n) * nb;
            const uint8_t* qs = W.qs.data() + static_cast<size_t>(n) * nb * 16u;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            for (int g = 0; g < full_groups; ++g) {
                __m256 w0, w1, w2, w3;
                unpack_int4_g32_avx2(qs + static_cast<size_t>(g) * 16u, sc[g], w0, w1, w2, w3);
                const int k0 = g * 32;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 0),  w0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 8),  w1, a1);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 16), w2, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 24), w3, a1);
            }
            float s = hsum256_ps(_mm256_add_ps(a0, a1));
            if (rem_k > 0) {
                const int g = full_groups;
                const int k0 = g * 32;
                const float scale = sc[g];
                const uint8_t* qb = qs + static_cast<size_t>(g) * 16u;
                for (int i = 0; i < 16; ++i) {
                    const float lo = static_cast<float>(static_cast<int>(qb[i] & 0x0Fu) - 8) * scale;
                    const float hi = static_cast<float>(static_cast<int>(qb[i] >> 4) - 8) * scale;
                    if (i < rem_k) s += xm[k0 + i] * lo;
                    if (i + 16 < rem_k) s += xm[k0 + i + 16] * hi;
                }
            }
            ym[n] = s;
        }
    }
}

// --- INT4 G32: Fused Gate + Up + SiLU*Up (eliminates separate G and U buffers) ---
inline void fused_swiglu_int4_g32_grouped_avx2(
    int M_e, int FFN, int D,
    const float* X,
    const MoeInt4Matrix& W_gate,
    const MoeInt4Matrix& W_up,
    float* H_out
) {
    const int nb = W_gate.nb;
    const int full_groups = D / MOE_INT4_GROUP_SIZE;
    const int rem_k = D - full_groups * MOE_INT4_GROUP_SIZE;

    int m = 0;
    for (; m + 4 <= M_e; m += 4) {
        const float* x0 = X + static_cast<size_t>(m + 0) * D;
        const float* x1 = X + static_cast<size_t>(m + 1) * D;
        const float* x2 = X + static_cast<size_t>(m + 2) * D;
        const float* x3 = X + static_cast<size_t>(m + 3) * D;

        for (int f = 0; f < FFN; ++f) {
            const float* scg = W_gate.scales.data() + static_cast<size_t>(f) * nb;
            const uint8_t* qsg = W_gate.qs.data() + static_cast<size_t>(f) * nb * 16u;
            const float* scu = W_up.scales.data() + static_cast<size_t>(f) * nb;
            const uint8_t* qsu = W_up.qs.data() + static_cast<size_t>(f) * nb * 16u;

            __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
            __m256 g2 = _mm256_setzero_ps(), g3 = _mm256_setzero_ps();
            __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
            __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();

            for (int g = 0; g < full_groups; ++g) {
                __m256 wg0, wg1, wg2, wg3;
                __m256 wu0, wu1, wu2, wu3;
                unpack_int4_g32_avx2(qsg + static_cast<size_t>(g) * 16u, scg[g], wg0, wg1, wg2, wg3);
                unpack_int4_g32_avx2(qsu + static_cast<size_t>(g) * 16u, scu[g], wu0, wu1, wu2, wu3);
                const int k0 = g * 32;

                __m256 vx0, vx1, vx2, vx3;

                vx0 = _mm256_loadu_ps(x0 + k0 + 0);  vx1 = _mm256_loadu_ps(x1 + k0 + 0);
                vx2 = _mm256_loadu_ps(x2 + k0 + 0);  vx3 = _mm256_loadu_ps(x3 + k0 + 0);
                g0 = _mm256_fmadd_ps(vx0, wg0, g0);  u0 = _mm256_fmadd_ps(vx0, wu0, u0);
                g1 = _mm256_fmadd_ps(vx1, wg0, g1);  u1 = _mm256_fmadd_ps(vx1, wu0, u1);
                g2 = _mm256_fmadd_ps(vx2, wg0, g2);  u2 = _mm256_fmadd_ps(vx2, wu0, u2);
                g3 = _mm256_fmadd_ps(vx3, wg0, g3);  u3 = _mm256_fmadd_ps(vx3, wu0, u3);

                vx0 = _mm256_loadu_ps(x0 + k0 + 8);  vx1 = _mm256_loadu_ps(x1 + k0 + 8);
                vx2 = _mm256_loadu_ps(x2 + k0 + 8);  vx3 = _mm256_loadu_ps(x3 + k0 + 8);
                g0 = _mm256_fmadd_ps(vx0, wg1, g0);  u0 = _mm256_fmadd_ps(vx0, wu1, u0);
                g1 = _mm256_fmadd_ps(vx1, wg1, g1);  u1 = _mm256_fmadd_ps(vx1, wu1, u1);
                g2 = _mm256_fmadd_ps(vx2, wg1, g2);  u2 = _mm256_fmadd_ps(vx2, wu1, u2);
                g3 = _mm256_fmadd_ps(vx3, wg1, g3);  u3 = _mm256_fmadd_ps(vx3, wu1, u3);

                vx0 = _mm256_loadu_ps(x0 + k0 + 16); vx1 = _mm256_loadu_ps(x1 + k0 + 16);
                vx2 = _mm256_loadu_ps(x2 + k0 + 16); vx3 = _mm256_loadu_ps(x3 + k0 + 16);
                g0 = _mm256_fmadd_ps(vx0, wg2, g0);  u0 = _mm256_fmadd_ps(vx0, wu2, u0);
                g1 = _mm256_fmadd_ps(vx1, wg2, g1);  u1 = _mm256_fmadd_ps(vx1, wu2, u1);
                g2 = _mm256_fmadd_ps(vx2, wg2, g2);  u2 = _mm256_fmadd_ps(vx2, wu2, u2);
                g3 = _mm256_fmadd_ps(vx3, wg2, g3);  u3 = _mm256_fmadd_ps(vx3, wu2, u3);

                vx0 = _mm256_loadu_ps(x0 + k0 + 24); vx1 = _mm256_loadu_ps(x1 + k0 + 24);
                vx2 = _mm256_loadu_ps(x2 + k0 + 24); vx3 = _mm256_loadu_ps(x3 + k0 + 24);
                g0 = _mm256_fmadd_ps(vx0, wg3, g0);  u0 = _mm256_fmadd_ps(vx0, wu3, u0);
                g1 = _mm256_fmadd_ps(vx1, wg3, g1);  u1 = _mm256_fmadd_ps(vx1, wu3, u1);
                g2 = _mm256_fmadd_ps(vx2, wg3, g2);  u2 = _mm256_fmadd_ps(vx2, wu3, u2);
                g3 = _mm256_fmadd_ps(vx3, wg3, g3);  u3 = _mm256_fmadd_ps(vx3, wu3, u3);
            }

            float sg0 = hsum256_ps(g0), sg1 = hsum256_ps(g1), sg2 = hsum256_ps(g2), sg3 = hsum256_ps(g3);
            float su0 = hsum256_ps(u0), su1 = hsum256_ps(u1), su2 = hsum256_ps(u2), su3 = hsum256_ps(u3);

            if (rem_k > 0) {
                const int g = full_groups;
                const int k0 = g * 32;
                const float sg_sc = scg[g], su_sc = scu[g];
                const uint8_t* qbg = qsg + static_cast<size_t>(g) * 16u;
                const uint8_t* qbu = qsu + static_cast<size_t>(g) * 16u;
                for (int i = 0; i < 16; ++i) {
                    const float glo = static_cast<float>(static_cast<int>(qbg[i] & 0x0Fu) - 8) * sg_sc;
                    const float ghi = static_cast<float>(static_cast<int>(qbg[i] >> 4) - 8) * sg_sc;
                    const float ulo = static_cast<float>(static_cast<int>(qbu[i] & 0x0Fu) - 8) * su_sc;
                    const float uhi = static_cast<float>(static_cast<int>(qbu[i] >> 4) - 8) * su_sc;
                    if (i < rem_k) {
                        sg0 += x0[k0 + i] * glo; su0 += x0[k0 + i] * ulo;
                        sg1 += x1[k0 + i] * glo; su1 += x1[k0 + i] * ulo;
                        sg2 += x2[k0 + i] * glo; su2 += x2[k0 + i] * ulo;
                        sg3 += x3[k0 + i] * glo; su3 += x3[k0 + i] * ulo;
                    }
                    if (i + 16 < rem_k) {
                        sg0 += x0[k0 + i + 16] * ghi; su0 += x0[k0 + i + 16] * uhi;
                        sg1 += x1[k0 + i + 16] * ghi; su1 += x1[k0 + i + 16] * uhi;
                        sg2 += x2[k0 + i + 16] * ghi; su2 += x2[k0 + i + 16] * uhi;
                        sg3 += x3[k0 + i + 16] * ghi; su3 += x3[k0 + i + 16] * uhi;
                    }
                }
            }

            H_out[static_cast<size_t>(m + 0) * FFN + f] = fast_silu_f32(sg0) * su0;
            H_out[static_cast<size_t>(m + 1) * FFN + f] = fast_silu_f32(sg1) * su1;
            H_out[static_cast<size_t>(m + 2) * FFN + f] = fast_silu_f32(sg2) * su2;
            H_out[static_cast<size_t>(m + 3) * FFN + f] = fast_silu_f32(sg3) * su3;
        }
    }

    for (; m < M_e; ++m) {
        const float* xm = X + static_cast<size_t>(m) * D;
        float* hm = H_out + static_cast<size_t>(m) * FFN;
        for (int f = 0; f < FFN; ++f) {
            const float* scg = W_gate.scales.data() + static_cast<size_t>(f) * nb;
            const uint8_t* qsg = W_gate.qs.data() + static_cast<size_t>(f) * nb * 16u;
            const float* scu = W_up.scales.data() + static_cast<size_t>(f) * nb;
            const uint8_t* qsu = W_up.qs.data() + static_cast<size_t>(f) * nb * 16u;

            __m256 ga = _mm256_setzero_ps(), ua = _mm256_setzero_ps();
            for (int g = 0; g < full_groups; ++g) {
                __m256 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
                unpack_int4_g32_avx2(qsg + static_cast<size_t>(g) * 16u, scg[g], wg0, wg1, wg2, wg3);
                unpack_int4_g32_avx2(qsu + static_cast<size_t>(g) * 16u, scu[g], wu0, wu1, wu2, wu3);
                const int k0 = g * 32;
                __m256 v0 = _mm256_loadu_ps(xm + k0 + 0);
                __m256 v1 = _mm256_loadu_ps(xm + k0 + 8);
                __m256 v2 = _mm256_loadu_ps(xm + k0 + 16);
                __m256 v3 = _mm256_loadu_ps(xm + k0 + 24);
                ga = _mm256_fmadd_ps(v0, wg0, ga); ua = _mm256_fmadd_ps(v0, wu0, ua);
                ga = _mm256_fmadd_ps(v1, wg1, ga); ua = _mm256_fmadd_ps(v1, wu1, ua);
                ga = _mm256_fmadd_ps(v2, wg2, ga); ua = _mm256_fmadd_ps(v2, wu2, ua);
                ga = _mm256_fmadd_ps(v3, wg3, ga); ua = _mm256_fmadd_ps(v3, wu3, ua);
            }
            float sg = hsum256_ps(ga), su = hsum256_ps(ua);
            if (rem_k > 0) {
                const int g = full_groups;
                const int k0 = g * 32;
                const float sg_sc = scg[g], su_sc = scu[g];
                const uint8_t* qbg = qsg + static_cast<size_t>(g) * 16u;
                const uint8_t* qbu = qsu + static_cast<size_t>(g) * 16u;
                for (int i = 0; i < 16; ++i) {
                    const float glo = static_cast<float>(static_cast<int>(qbg[i] & 0x0Fu) - 8) * sg_sc;
                    const float ghi = static_cast<float>(static_cast<int>(qbg[i] >> 4) - 8) * sg_sc;
                    const float ulo = static_cast<float>(static_cast<int>(qbu[i] & 0x0Fu) - 8) * su_sc;
                    const float uhi = static_cast<float>(static_cast<int>(qbu[i] >> 4) - 8) * su_sc;
                    if (i < rem_k) { sg += xm[k0 + i] * glo; su += xm[k0 + i] * ulo; }
                    if (i + 16 < rem_k) { sg += xm[k0 + i + 16] * ghi; su += xm[k0 + i + 16] * uhi; }
                }
            }
            hm[f] = fast_silu_f32(sg) * su;
        }
    }
}

// --- FP8 E4M3: Grouped Matmul & Fused SwiGLU ---
inline void gemm_fp8_grouped_avx2(
    int M_e, int N, int K,
    const float* X,
    const MoeFp8Matrix& W,
    float* Y
) {
    const float* lut = get_fp8_e4m3_lut_f32();
    int m = 0;
    for (; m + 4 <= M_e; m += 4) {
        const float* x0 = X + static_cast<size_t>(m + 0) * K;
        const float* x1 = X + static_cast<size_t>(m + 1) * K;
        const float* x2 = X + static_cast<size_t>(m + 2) * K;
        const float* x3 = X + static_cast<size_t>(m + 3) * K;

        for (int n = 0; n < N; ++n) {
            const float sc = W.scales[static_cast<size_t>(n)];
            const uint8_t* wq = W.q.data() + static_cast<size_t>(n) * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 wv = load_fp8_x8_avx2(wq + k, lut);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), wv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k), wv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k), wv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k), wv, a3);
            }
            float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1);
            float s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
            for (; k < K; ++k) {
                float wv = lut[wq[k]];
                s0 += x0[k] * wv; s1 += x1[k] * wv;
                s2 += x2[k] * wv; s3 += x3[k] * wv;
            }
            Y[static_cast<size_t>(m + 0) * N + n] = s0 * sc;
            Y[static_cast<size_t>(m + 1) * N + n] = s1 * sc;
            Y[static_cast<size_t>(m + 2) * N + n] = s2 * sc;
            Y[static_cast<size_t>(m + 3) * N + n] = s3 * sc;
        }
    }
    for (; m < M_e; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float sc = W.scales[static_cast<size_t>(n)];
            const uint8_t* wq = W.q.data() + static_cast<size_t>(n) * K;
            __m256 a0 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), load_fp8_x8_avx2(wq + k, lut), a0);
            }
            float s = hsum256_ps(a0);
            for (; k < K; ++k) s += xm[k] * lut[wq[k]];
            ym[n] = s * sc;
        }
    }
}

inline void fused_swiglu_fp8_grouped_avx2(
    int M_e, int FFN, int D,
    const float* X,
    const MoeFp8Matrix& W_gate,
    const MoeFp8Matrix& W_up,
    float* H_out
) {
    const float* lut = get_fp8_e4m3_lut_f32();
    int m = 0;
    for (; m + 4 <= M_e; m += 4) {
        const float* x0 = X + static_cast<size_t>(m + 0) * D;
        const float* x1 = X + static_cast<size_t>(m + 1) * D;
        const float* x2 = X + static_cast<size_t>(m + 2) * D;
        const float* x3 = X + static_cast<size_t>(m + 3) * D;

        for (int f = 0; f < FFN; ++f) {
            const float scg = W_gate.scales[static_cast<size_t>(f)];
            const float scu = W_up.scales[static_cast<size_t>(f)];
            const uint8_t* qg = W_gate.q.data() + static_cast<size_t>(f) * D;
            const uint8_t* qu = W_up.q.data() + static_cast<size_t>(f) * D;

            __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
            __m256 g2 = _mm256_setzero_ps(), g3 = _mm256_setzero_ps();
            __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
            __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();

            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 wg = load_fp8_x8_avx2(qg + d, lut);
                __m256 wu = load_fp8_x8_avx2(qu + d, lut);
                __m256 vx0 = _mm256_loadu_ps(x0 + d);
                __m256 vx1 = _mm256_loadu_ps(x1 + d);
                __m256 vx2 = _mm256_loadu_ps(x2 + d);
                __m256 vx3 = _mm256_loadu_ps(x3 + d);
                g0 = _mm256_fmadd_ps(vx0, wg, g0); u0 = _mm256_fmadd_ps(vx0, wu, u0);
                g1 = _mm256_fmadd_ps(vx1, wg, g1); u1 = _mm256_fmadd_ps(vx1, wu, u1);
                g2 = _mm256_fmadd_ps(vx2, wg, g2); u2 = _mm256_fmadd_ps(vx2, wu, u2);
                g3 = _mm256_fmadd_ps(vx3, wg, g3); u3 = _mm256_fmadd_ps(vx3, wu, u3);
            }
            float sg0 = hsum256_ps(g0), sg1 = hsum256_ps(g1), sg2 = hsum256_ps(g2), sg3 = hsum256_ps(g3);
            float su0 = hsum256_ps(u0), su1 = hsum256_ps(u1), su2 = hsum256_ps(u2), su3 = hsum256_ps(u3);
            for (; d < D; ++d) {
                float wg = lut[qg[d]], wu = lut[qu[d]];
                sg0 += x0[d] * wg; su0 += x0[d] * wu;
                sg1 += x1[d] * wg; su1 += x1[d] * wu;
                sg2 += x2[d] * wg; su2 += x2[d] * wu;
                sg3 += x3[d] * wg; su3 += x3[d] * wu;
            }
            H_out[static_cast<size_t>(m + 0) * FFN + f] = fast_silu_f32(sg0 * scg) * (su0 * scu);
            H_out[static_cast<size_t>(m + 1) * FFN + f] = fast_silu_f32(sg1 * scg) * (su1 * scu);
            H_out[static_cast<size_t>(m + 2) * FFN + f] = fast_silu_f32(sg2 * scg) * (su2 * scu);
            H_out[static_cast<size_t>(m + 3) * FFN + f] = fast_silu_f32(sg3 * scg) * (su3 * scu);
        }
    }
    for (; m < M_e; ++m) {
        const float* xm = X + static_cast<size_t>(m) * D;
        float* hm = H_out + static_cast<size_t>(m) * FFN;
        for (int f = 0; f < FFN; ++f) {
            const float scg = W_gate.scales[static_cast<size_t>(f)];
            const float scu = W_up.scales[static_cast<size_t>(f)];
            const uint8_t* qg = W_gate.q.data() + static_cast<size_t>(f) * D;
            const uint8_t* qu = W_up.q.data() + static_cast<size_t>(f) * D;
            __m256 ga = _mm256_setzero_ps(), ua = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 vx = _mm256_loadu_ps(xm + d);
                ga = _mm256_fmadd_ps(vx, load_fp8_x8_avx2(qg + d, lut), ga);
                ua = _mm256_fmadd_ps(vx, load_fp8_x8_avx2(qu + d, lut), ua);
            }
            float sg = hsum256_ps(ga), su = hsum256_ps(ua);
            for (; d < D; ++d) {
                sg += xm[d] * lut[qg[d]];
                su += xm[d] * lut[qu[d]];
            }
            hm[f] = fast_silu_f32(sg * scg) * (su * scu);
        }
    }
}

// --- FP32: Grouped Matmul & Fused SwiGLU ---
inline void gemm_fp32_grouped_avx2(
    int M_e, int N, int K,
    const float* X,
    const float* W,
    float* Y
) {
    int m = 0;
    for (; m + 4 <= M_e; m += 4) {
        const float* x0 = X + static_cast<size_t>(m + 0) * K;
        const float* x1 = X + static_cast<size_t>(m + 1) * K;
        const float* x2 = X + static_cast<size_t>(m + 2) * K;
        const float* x3 = X + static_cast<size_t>(m + 3) * K;
        for (int n = 0; n < N; ++n) {
            const float* wn = W + static_cast<size_t>(n) * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 wv = _mm256_loadu_ps(wn + k);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), wv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k), wv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k), wv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k), wv, a3);
            }
            float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1);
            float s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
            for (; k < K; ++k) {
                float wv = wn[k];
                s0 += x0[k] * wv; s1 += x1[k] * wv;
                s2 += x2[k] * wv; s3 += x3[k] * wv;
            }
            Y[static_cast<size_t>(m + 0) * N + n] = s0;
            Y[static_cast<size_t>(m + 1) * N + n] = s1;
            Y[static_cast<size_t>(m + 2) * N + n] = s2;
            Y[static_cast<size_t>(m + 3) * N + n] = s3;
        }
    }
    for (; m < M_e; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wn = W + static_cast<size_t>(n) * K;
            __m256 a0 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), _mm256_loadu_ps(wn + k), a0);
            }
            float s = hsum256_ps(a0);
            for (; k < K; ++k) s += xm[k] * wn[k];
            ym[n] = s;
        }
    }
}

inline void fused_swiglu_fp32_grouped_avx2(
    int M_e, int FFN, int D,
    const float* X,
    const float* W_gate,
    const float* W_up,
    float* H_out
) {
    int m = 0;
    for (; m + 4 <= M_e; m += 4) {
        const float* x0 = X + static_cast<size_t>(m + 0) * D;
        const float* x1 = X + static_cast<size_t>(m + 1) * D;
        const float* x2 = X + static_cast<size_t>(m + 2) * D;
        const float* x3 = X + static_cast<size_t>(m + 3) * D;
        for (int f = 0; f < FFN; ++f) {
            const float* wg = W_gate + static_cast<size_t>(f) * D;
            const float* wu = W_up + static_cast<size_t>(f) * D;
            __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
            __m256 g2 = _mm256_setzero_ps(), g3 = _mm256_setzero_ps();
            __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
            __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 vwg = _mm256_loadu_ps(wg + d);
                __m256 vwu = _mm256_loadu_ps(wu + d);
                __m256 vx0 = _mm256_loadu_ps(x0 + d);
                __m256 vx1 = _mm256_loadu_ps(x1 + d);
                __m256 vx2 = _mm256_loadu_ps(x2 + d);
                __m256 vx3 = _mm256_loadu_ps(x3 + d);
                g0 = _mm256_fmadd_ps(vx0, vwg, g0); u0 = _mm256_fmadd_ps(vx0, vwu, u0);
                g1 = _mm256_fmadd_ps(vx1, vwg, g1); u1 = _mm256_fmadd_ps(vx1, vwu, u1);
                g2 = _mm256_fmadd_ps(vx2, vwg, g2); u2 = _mm256_fmadd_ps(vx2, vwu, u2);
                g3 = _mm256_fmadd_ps(vx3, vwg, g3); u3 = _mm256_fmadd_ps(vx3, vwu, u3);
            }
            float sg0 = hsum256_ps(g0), sg1 = hsum256_ps(g1), sg2 = hsum256_ps(g2), sg3 = hsum256_ps(g3);
            float su0 = hsum256_ps(u0), su1 = hsum256_ps(u1), su2 = hsum256_ps(u2), su3 = hsum256_ps(u3);
            for (; d < D; ++d) {
                float vw = wg[d], vu = wu[d];
                sg0 += x0[d] * vw; su0 += x0[d] * vu;
                sg1 += x1[d] * vw; su1 += x1[d] * vu;
                sg2 += x2[d] * vw; su2 += x2[d] * vu;
                sg3 += x3[d] * vw; su3 += x3[d] * vu;
            }
            H_out[static_cast<size_t>(m + 0) * FFN + f] = fast_silu_f32(sg0) * su0;
            H_out[static_cast<size_t>(m + 1) * FFN + f] = fast_silu_f32(sg1) * su1;
            H_out[static_cast<size_t>(m + 2) * FFN + f] = fast_silu_f32(sg2) * su2;
            H_out[static_cast<size_t>(m + 3) * FFN + f] = fast_silu_f32(sg3) * su3;
        }
    }
    for (; m < M_e; ++m) {
        const float* xm = X + static_cast<size_t>(m) * D;
        float* hm = H_out + static_cast<size_t>(m) * FFN;
        for (int f = 0; f < FFN; ++f) {
            const float* wg = W_gate + static_cast<size_t>(f) * D;
            const float* wu = W_up + static_cast<size_t>(f) * D;
            __m256 ga = _mm256_setzero_ps(), ua = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 vx = _mm256_loadu_ps(xm + d);
                ga = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wg + d), ga);
                ua = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wu + d), ua);
            }
            float sg = hsum256_ps(ga), su = hsum256_ps(ua);
            for (; d < D; ++d) { sg += xm[d] * wg[d]; su += xm[d] * wu[d]; }
            hm[f] = fast_silu_f32(sg) * su;
        }
    }
}

// ============================================================================
// Top-Level Grouped MoE SwiGLU Dispatch APIs (INT4 / FP8 / FP32)
// ============================================================================

inline void moe_grouped_swiglu_int4_avx2_omp(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const std::vector<MoeInt4Matrix>& W_gate,
    const std::vector<MoeInt4Matrix>& W_up,
    const std::vector<MoeInt4Matrix>& W_down,
    float* Y_out,
    MoeGroupedWorkspace& ws
) {
    if (M <= 0 || D <= 0 || FFN <= 0 || E <= 0 || top_k <= 0 || top_k > E) return;
    const int total = M * top_k;
    ws.H_perm.resize(static_cast<size_t>(total) * FFN);
    ws.Y_perm.resize(static_cast<size_t>(total) * D);

    route_and_bin_avx2_omp(M, D, E, top_k, X, W_router, ws);

    const int n_active = static_cast<int>(ws.active_experts.size());
    #pragma omp parallel for schedule(dynamic, 1) if(n_active > 1)
    for (int idx = 0; idx < n_active; ++idx) {
        const int e = ws.active_experts[static_cast<size_t>(idx)];
        const int beg = ws.expert_offsets[static_cast<size_t>(e)];
        const int M_e = ws.expert_offsets[static_cast<size_t>(e) + 1u] - beg;
        const float* Xe = ws.X_perm.data() + static_cast<size_t>(beg) * D;
        float* He = ws.H_perm.data() + static_cast<size_t>(beg) * FFN;
        float* Ye = ws.Y_perm.data() + static_cast<size_t>(beg) * D;

        fused_swiglu_int4_g32_grouped_avx2(M_e, FFN, D, Xe, W_gate[static_cast<size_t>(e)], W_up[static_cast<size_t>(e)], He);
        gemm_int4_g32_grouped_avx2(M_e, D, FFN, He, W_down[static_cast<size_t>(e)], Ye);
    }

    scatter_add_avx2_omp(M, D, top_k, ws, Y_out);
}

inline void moe_grouped_swiglu_fp8_avx2_omp(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const std::vector<MoeFp8Matrix>& W_gate,
    const std::vector<MoeFp8Matrix>& W_up,
    const std::vector<MoeFp8Matrix>& W_down,
    float* Y_out,
    MoeGroupedWorkspace& ws
) {
    if (M <= 0 || D <= 0 || FFN <= 0 || E <= 0 || top_k <= 0 || top_k > E) return;
    const int total = M * top_k;
    ws.H_perm.resize(static_cast<size_t>(total) * FFN);
    ws.Y_perm.resize(static_cast<size_t>(total) * D);

    route_and_bin_avx2_omp(M, D, E, top_k, X, W_router, ws);

    const int n_active = static_cast<int>(ws.active_experts.size());
    #pragma omp parallel for schedule(dynamic, 1) if(n_active > 1)
    for (int idx = 0; idx < n_active; ++idx) {
        const int e = ws.active_experts[static_cast<size_t>(idx)];
        const int beg = ws.expert_offsets[static_cast<size_t>(e)];
        const int M_e = ws.expert_offsets[static_cast<size_t>(e) + 1u] - beg;
        const float* Xe = ws.X_perm.data() + static_cast<size_t>(beg) * D;
        float* He = ws.H_perm.data() + static_cast<size_t>(beg) * FFN;
        float* Ye = ws.Y_perm.data() + static_cast<size_t>(beg) * D;

        fused_swiglu_fp8_grouped_avx2(M_e, FFN, D, Xe, W_gate[static_cast<size_t>(e)], W_up[static_cast<size_t>(e)], He);
        gemm_fp8_grouped_avx2(M_e, D, FFN, He, W_down[static_cast<size_t>(e)], Ye);
    }

    scatter_add_avx2_omp(M, D, top_k, ws, Y_out);
}

inline void moe_grouped_swiglu_fp32_avx2_omp(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const std::vector<const float*>& W_gate,
    const std::vector<const float*>& W_up,
    const std::vector<const float*>& W_down,
    float* Y_out,
    MoeGroupedWorkspace& ws
) {
    if (M <= 0 || D <= 0 || FFN <= 0 || E <= 0 || top_k <= 0 || top_k > E) return;
    const int total = M * top_k;
    ws.H_perm.resize(static_cast<size_t>(total) * FFN);
    ws.Y_perm.resize(static_cast<size_t>(total) * D);

    route_and_bin_avx2_omp(M, D, E, top_k, X, W_router, ws);

    const int n_active = static_cast<int>(ws.active_experts.size());
    #pragma omp parallel for schedule(dynamic, 1) if(n_active > 1)
    for (int idx = 0; idx < n_active; ++idx) {
        const int e = ws.active_experts[static_cast<size_t>(idx)];
        const int beg = ws.expert_offsets[static_cast<size_t>(e)];
        const int M_e = ws.expert_offsets[static_cast<size_t>(e) + 1u] - beg;
        const float* Xe = ws.X_perm.data() + static_cast<size_t>(beg) * D;
        float* He = ws.H_perm.data() + static_cast<size_t>(beg) * FFN;
        float* Ye = ws.Y_perm.data() + static_cast<size_t>(beg) * D;

        fused_swiglu_fp32_grouped_avx2(M_e, FFN, D, Xe, W_gate[static_cast<size_t>(e)], W_up[static_cast<size_t>(e)], He);
        gemm_fp32_grouped_avx2(M_e, D, FFN, He, W_down[static_cast<size_t>(e)], Ye);
    }

    scatter_add_avx2_omp(M, D, top_k, ws, Y_out);
}

// ============================================================================
// Naive Per-Token Ungrouped Baseline (Scalar FP32 per-token expert dispatch)
// ============================================================================

inline void moe_naive_ungrouped_fp32_baseline(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const std::vector<const float*>& W_gate,
    const std::vector<const float*>& W_up,
    const std::vector<const float*>& W_down,
    float* Y_out
) {
    std::vector<float> logits(static_cast<size_t>(E));
    std::vector<float> probs(static_cast<size_t>(E));
    std::vector<int> order(static_cast<size_t>(E));
    std::vector<float> h(static_cast<size_t>(FFN));

    for (int m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * D;
        float max_l = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < E; ++e) {
            const float* wr = W_router + static_cast<size_t>(e) * D;
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += xm[d] * wr[d];
            logits[static_cast<size_t>(e)] = acc;
            if (acc > max_l) max_l = acc;
            order[static_cast<size_t>(e)] = e;
        }
        float sum_e = 0.0f;
        for (int e = 0; e < E; ++e) {
            probs[static_cast<size_t>(e)] = std::exp(logits[static_cast<size_t>(e)] - max_l);
            sum_e += probs[static_cast<size_t>(e)];
        }
        for (int e = 0; e < E; ++e) probs[static_cast<size_t>(e)] /= sum_e;
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
            return (logits[static_cast<size_t>(a)] != logits[static_cast<size_t>(b)])
                ? (logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)])
                : (a < b);
        });
        float w_sum = 0.0f;
        for (int r = 0; r < top_k; ++r) w_sum += probs[static_cast<size_t>(order[static_cast<size_t>(r)])];

        float* ym = Y_out + static_cast<size_t>(m) * D;
        std::fill(ym, ym + D, 0.0f);

        for (int r = 0; r < top_k; ++r) {
            const int eid = order[static_cast<size_t>(r)];
            const float w = probs[static_cast<size_t>(eid)] / w_sum;
            const float* wg = W_gate[static_cast<size_t>(eid)];
            const float* wu = W_up[static_cast<size_t>(eid)];
            const float* wd = W_down[static_cast<size_t>(eid)];
            for (int f = 0; f < FFN; ++f) {
                const float* wgf = wg + static_cast<size_t>(f) * D;
                const float* wuf = wu + static_cast<size_t>(f) * D;
                float g = 0.0f, u = 0.0f;
                for (int d = 0; d < D; ++d) {
                    g += xm[d] * wgf[d];
                    u += xm[d] * wuf[d];
                }
                h[static_cast<size_t>(f)] = fast_silu_f32(g) * u;
            }
            for (int d = 0; d < D; ++d) {
                const float* wdd = wd + static_cast<size_t>(d) * FFN;
                float acc = 0.0f;
                for (int f = 0; f < FFN; ++f) acc += h[static_cast<size_t>(f)] * wdd[f];
                ym[d] += w * acc;
            }
        }
    }
}

} // namespace northstar::kernels::v53
