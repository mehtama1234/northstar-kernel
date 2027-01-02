#pragma once
// v55_flash_decode_splitk:
// AVX2 + FMA + OpenMP Split-K Flash-Decoding Long-Context GQA Attention (batch=1).
//
// Key design features:
//   1. 2D Parallelism across BOTH KV-head groups AND KV-sequence splits (S_splits)
//      across OpenMP threads — saturating all cores even for small KVH or long L_kv.
//   2. 4-head GQA micro-tiling (dot4_f32_avx2 + fmadd4_vec_avx2) over BK=32 KV tiles:
//      each K and V cache line is loaded ONCE and reused across 4 query heads (4x DRAM BW cut).
//   3. L1d-resident partial (o_s, m_s, l_s) online softmax per split — zero L_kv score matrix!
//   4. Numerically stable Phase-2 Log-Sum-Exp (LSE) reduction across S_splits:
//      m = max_s(m_s), l = sum_s(l_s * exp(m_s - m)), O = sum_s(o_s * exp(m_s - m)) / l.
//   5. Full arbitrary/odd-shape support (odd HD, gqa_ratio % 4 != 0, L_kv=1, S_splits > L_kv) — ASan+UBSan clean.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v55 {

static constexpr int TILE_BK = 32;

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float dot_f32_avx2(const float* a, const float* b, int HD) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= HD; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),     _mm256_loadu_ps(b + d),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; d + 8 <= HD; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; d < HD; ++d) s += a[d] * b[d];
    return s;
}

inline void dot4_f32_avx2(
    const float* q0, const float* q1, const float* q2, const float* q3,
    const float* k, int HD,
    float& s0, float& s1, float& s2, float& s3
) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        __m256 vk = _mm256_loadu_ps(k + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, a3);
    }
    s0 = hsum256_ps(a0);
    s1 = hsum256_ps(a1);
    s2 = hsum256_ps(a2);
    s3 = hsum256_ps(a3);
    for (; d < HD; ++d) {
        const float kv = k[d];
        s0 += q0[d] * kv;
        s1 += q1[d] * kv;
        s2 += q2[d] * kv;
        s3 += q3[d] * kv;
    }
}

inline void scale_vec_avx2(float* dst, float alpha, int HD) {
    const __m256 va = _mm256_set1_ps(alpha);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), va));
    }
    for (; d < HD; ++d) dst[d] *= alpha;
}

inline void fmadd_vec_avx2(float* dst, const float* v, float w, int HD) {
    const __m256 vw = _mm256_set1_ps(w);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        __m256 cur = _mm256_loadu_ps(dst + d);
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), cur));
    }
    for (; d < HD; ++d) dst[d] += w * v[d];
}

inline void fmadd4_vec_avx2(
    float* o0, float* o1, float* o2, float* o3,
    const float* v,
    float w0, float w1, float w2, float w3,
    int HD
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        __m256 vv = _mm256_loadu_ps(v + d);
        _mm256_storeu_ps(o0 + d, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(o0 + d)));
        _mm256_storeu_ps(o1 + d, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(o1 + d)));
        _mm256_storeu_ps(o2 + d, _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(o2 + d)));
        _mm256_storeu_ps(o3 + d, _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(o3 + d)));
    }
    for (; d < HD; ++d) {
        const float vv = v[d];
        o0[d] += w0 * vv;
        o1[d] += w1 * vv;
        o2[d] += w2 * vv;
        o3[d] += w3 * vv;
    }
}

struct SplitKWorkspace {
    std::vector<float> part_O; // [H, S_splits, HD]
    std::vector<float> part_m; // [H, S_splits]
    std::vector<float> part_l; // [H, S_splits]

    void ensure(int H, int S_splits, int HD) {
        const size_t o_need = static_cast<size_t>(H) * S_splits * HD;
        const size_t ml_need = static_cast<size_t>(H) * S_splits;
        if (part_O.size() < o_need) part_O.resize(o_need);
        if (part_m.size() < ml_need) part_m.resize(ml_need);
        if (part_l.size() < ml_need) part_l.resize(ml_need);
    }
};

inline int choose_num_splits(int L_kv, int num_splits_req) {
    if (L_kv <= 1) return 1;
    if (num_splits_req > 0) {
        return std::max(1, std::min(num_splits_req, L_kv));
    }
    const int nthreads = std::max(1, omp_get_max_threads());
    if (L_kv < 256) return 1;
    int s = std::max(nthreads, (L_kv + 1023) / 1024);
    s = std::min(s, 8);
    return std::min(s, L_kv);
}

inline void flash_decode_splitk_fp32_avx2_omp(
    int H, int KVH, int L_kv, int HD,
    const float* Q,        // [H, HD]
    const float* K,        // [KVH, L_kv, HD]
    const float* V,        // [KVH, L_kv, HD]
    float* O,              // [H, HD]
    SplitKWorkspace& ws,
    int num_splits = 0
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv <= 0 || HD <= 0 || !Q || !K || !V || !O) {
        return;
    }
    const int gqa_ratio = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int S_splits = choose_num_splits(L_kv, num_splits);
    ws.ensure(H, S_splits, HD);

    const int total_jobs = KVH * S_splits;

    // Phase 1: Parallel Split-K Flash-Decoding over (KV-head, Split)
    #pragma omp parallel if(total_jobs > 1)
    {
        alignas(32) float s_tile[4][TILE_BK];

        #pragma omp for schedule(static)
        for (int job = 0; job < total_jobs; ++job) {
            const int kvh = job / S_splits;
            const int s_idx = job % S_splits;
            const int j_start = static_cast<int>((static_cast<int64_t>(L_kv) * s_idx) / S_splits);
            const int j_end   = static_cast<int>((static_cast<int64_t>(L_kv) * (s_idx + 1)) / S_splits);

            const float* K_h = K + static_cast<size_t>(kvh) * L_kv * HD;
            const float* V_h = V + static_cast<size_t>(kvh) * L_kv * HD;
            const int h_base = kvh * gqa_ratio;

            int g = 0;
            // 4-head GQA micro-tiled path: 4x K/V memory bandwidth reuse
            for (; g + 4 <= gqa_ratio; g += 4) {
                const int h0 = h_base + g + 0;
                const int h1 = h_base + g + 1;
                const int h2 = h_base + g + 2;
                const int h3 = h_base + g + 3;

                const float* qp0 = Q + static_cast<size_t>(h0) * HD;
                const float* qp1 = Q + static_cast<size_t>(h1) * HD;
                const float* qp2 = Q + static_cast<size_t>(h2) * HD;
                const float* qp3 = Q + static_cast<size_t>(h3) * HD;

                float* oa0 = ws.part_O.data() + (static_cast<size_t>(h0) * S_splits + s_idx) * HD;
                float* oa1 = ws.part_O.data() + (static_cast<size_t>(h1) * S_splits + s_idx) * HD;
                float* oa2 = ws.part_O.data() + (static_cast<size_t>(h2) * S_splits + s_idx) * HD;
                float* oa3 = ws.part_O.data() + (static_cast<size_t>(h3) * S_splits + s_idx) * HD;

                std::fill(oa0, oa0 + HD, 0.0f);
                std::fill(oa1, oa1 + HD, 0.0f);
                std::fill(oa2, oa2 + HD, 0.0f);
                std::fill(oa3, oa3 + HD, 0.0f);

                float m_run[4] = {
                    -std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()
                };
                float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float* oa[4] = {oa0, oa1, oa2, oa3};

                for (int j0 = j_start; j0 < j_end; j0 += TILE_BK) {
                    const int bk = std::min(TILE_BK, j_end - j0);
                    float mt0 = -std::numeric_limits<float>::infinity();
                    float mt1 = -std::numeric_limits<float>::infinity();
                    float mt2 = -std::numeric_limits<float>::infinity();
                    float mt3 = -std::numeric_limits<float>::infinity();

                    for (int bj = 0; bj < bk; ++bj) {
                        const float* kp = K_h + static_cast<size_t>(j0 + bj) * HD;
                        float r0, r1, r2, r3;
                        dot4_f32_avx2(qp0, qp1, qp2, qp3, kp, HD, r0, r1, r2, r3);
                        r0 *= scale; r1 *= scale; r2 *= scale; r3 *= scale;
                        s_tile[0][bj] = r0; if (r0 > mt0) mt0 = r0;
                        s_tile[1][bj] = r1; if (r1 > mt1) mt1 = r1;
                        s_tile[2][bj] = r2; if (r2 > mt2) mt2 = r2;
                        s_tile[3][bj] = r3; if (r3 > mt3) mt3 = r3;
                    }

                    const float mt[4] = {mt0, mt1, mt2, mt3};
                    for (int i = 0; i < 4; ++i) {
                        const float m_new = std::max(m_run[i], mt[i]);
                        if (l_run[i] > 0.0f) {
                            const float alpha = std::exp(m_run[i] - m_new);
                            scale_vec_avx2(oa[i], alpha, HD);
                            l_run[i] *= alpha;
                        }
                        m_run[i] = m_new;
                        float l_tile = 0.0f;
                        for (int bj = 0; bj < bk; ++bj) {
                            const float p = std::exp(s_tile[i][bj] - m_new);
                            s_tile[i][bj] = p;
                            l_tile += p;
                        }
                        l_run[i] += l_tile;
                    }

                    for (int bj = 0; bj < bk; ++bj) {
                        const float* vp = V_h + static_cast<size_t>(j0 + bj) * HD;
                        fmadd4_vec_avx2(
                            oa0, oa1, oa2, oa3, vp,
                            s_tile[0][bj], s_tile[1][bj], s_tile[2][bj], s_tile[3][bj], HD
                        );
                    }
                }

                const int hs[4] = {h0, h1, h2, h3};
                for (int i = 0; i < 4; ++i) {
                    const size_t idx = static_cast<size_t>(hs[i]) * S_splits + s_idx;
                    ws.part_m[idx] = m_run[i];
                    ws.part_l[idx] = l_run[i];
                }
            }

            // General tail path for gqa_ratio % 4 != 0
            for (; g < gqa_ratio; ++g) {
                const int h = h_base + g;
                const float* qp = Q + static_cast<size_t>(h) * HD;
                float* oa = ws.part_O.data() + (static_cast<size_t>(h) * S_splits + s_idx) * HD;
                std::fill(oa, oa + HD, 0.0f);

                float m_run = -std::numeric_limits<float>::infinity();
                float l_run = 0.0f;

                for (int j0 = j_start; j0 < j_end; j0 += TILE_BK) {
                    const int bk = std::min(TILE_BK, j_end - j0);
                    float mt = -std::numeric_limits<float>::infinity();
                    for (int bj = 0; bj < bk; ++bj) {
                        const float r = dot_f32_avx2(qp, K_h + static_cast<size_t>(j0 + bj) * HD, HD) * scale;
                        s_tile[0][bj] = r;
                        if (r > mt) mt = r;
                    }
                    const float m_new = std::max(m_run, mt);
                    if (l_run > 0.0f) {
                        const float alpha = std::exp(m_run - m_new);
                        scale_vec_avx2(oa, alpha, HD);
                        l_run *= alpha;
                    }
                    m_run = m_new;
                    float l_tile = 0.0f;
                    for (int bj = 0; bj < bk; ++bj) {
                        const float p = std::exp(s_tile[0][bj] - m_new);
                        s_tile[0][bj] = p;
                        l_tile += p;
                    }
                    l_run += l_tile;
                    for (int bj = 0; bj < bk; ++bj) {
                        fmadd_vec_avx2(oa, V_h + static_cast<size_t>(j0 + bj) * HD, s_tile[0][bj], HD);
                    }
                }

                const size_t idx = static_cast<size_t>(h) * S_splits + s_idx;
                ws.part_m[idx] = m_run;
                ws.part_l[idx] = l_run;
            }
        }
    }

    // Phase 2: Exact Online Log-Sum-Exp (LSE) Split-K Reduction
    #pragma omp parallel for schedule(static) if(H >= 4)
    for (int h = 0; h < H; ++h) {
        float* o_out = O + static_cast<size_t>(h) * HD;
        const size_t ml_base = static_cast<size_t>(h) * S_splits;

        float m_global = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < S_splits; ++s) {
            if (ws.part_l[ml_base + s] > 0.0f && ws.part_m[ml_base + s] > m_global) {
                m_global = ws.part_m[ml_base + s];
            }
        }

        std::fill(o_out, o_out + HD, 0.0f);
        float l_global = 0.0f;
        for (int s = 0; s < S_splits; ++s) {
            const float ls = ws.part_l[ml_base + s];
            if (ls > 0.0f) {
                const float alpha = std::exp(ws.part_m[ml_base + s] - m_global);
                l_global += ls * alpha;
                const float* po = ws.part_O.data() + (ml_base + s) * HD;
                fmadd_vec_avx2(o_out, po, alpha, HD);
            }
        }

        const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        scale_vec_avx2(o_out, inv_l, HD);
    }
}

// Convenience overload allocating a temporary workspace (for C ABI & one-shot callers)
inline void flash_decode_splitk_fp32_avx2_omp(
    int H, int KVH, int L_kv, int HD,
    const float* Q, const float* K, const float* V, float* O,
    int num_splits = 0
) {
    SplitKWorkspace ws;
    flash_decode_splitk_fp32_avx2_omp(H, KVH, L_kv, HD, Q, K, V, O, ws, num_splits);
}

} // namespace northstar::kernels::v55
