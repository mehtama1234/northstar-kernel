#pragma once
// v18_multitenant_lora:
// Multi-Tenant Punica/S-LoRA Fused Base-Q4_0 + Heterogeneous-Rank LoRA Adapter Serving
//
// Architecture:
//   1) Shared Q4_0 Base Projection ONCE across the entire heterogeneous batch via
//      `v5::q4_matmul_avx2_dp` (amortizing base weight bandwidth across all M tokens).
//   2) Punica/S-LoRA Segmented Gather-Scatter by `adapter_id`:
//      - Buckets tokens by adapter_id in O(M) with zero per-call heap allocations.
//      - Stage A (Shrink): `tmp[t, r] = scale_a * (X[tok_t] @ A_a^T)` using a 2x4
//        AVX2+FMA register-blocked micro-kernel (8 YMM accumulators, 4 A-rows per pass,
//        cutting X bandwidth by 4x and hitting full vector utilization even at T=2).
//      - Stage B (Expand + Fused Scatter-Add): `Y[tok_t, n] += tmp[t, :] @ B_a[n, :]^T`
//        with L1d-resident B_a tiles (BN=128), hoisted `tmp_a` YMM registers for
//        r in {8, 16, 32} (plus general fallback), contiguous Y streaming, and
//        4-way `_mm256_hadd_ps` reduction directly fused into `Y`.
//      - Both Stage A and Stage B execute inside a single `#pragma omp parallel` region
//        (1 barrier, zero extra thread fork/join, zero false sharing).

#include "../oracle/oracle_lora.hpp"
#include "v5_avx2_l2_dp.hpp"
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v18 {

using northstar::oracle::Q4Block;
using northstar::oracle::LoRAAdapter;
using northstar::kernels::v1::hsum256_ps;

// Reduce 4 AVX2 __m256 partial-sum vectors into a packed __m128:
//   result = [hsum(v0), hsum(v1), hsum(v2), hsum(v3)]
inline __m128 hsum4_256_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m256 h01   = _mm256_hadd_ps(v0, v1);
    __m256 h23   = _mm256_hadd_ps(v2, v3);
    __m256 h0123 = _mm256_hadd_ps(h01, h23);
    __m128 lo    = _mm256_castps256_ps128(h0123);
    __m128 hi    = _mm256_extractf128_ps(h0123, 1);
    return _mm_add_ps(lo, hi);
}

struct ShrinkTask {
    int adapter_idx;
    int r_start;
    int r_end; // up to 4 rows per task
};

struct ExpandTask {
    int adapter_idx;
    int n_start;
    int n_end;
};

inline void multitenant_lora_q4_avx2_omp(
    int M, int N, int K,
    const float* X,
    const Q4Block* W_base_q4,
    const std::vector<LoRAAdapter>& adapters,
    const int* adapter_id,
    float* Y
) {
    // 1) Shared Q4_0 base projection ONCE across the entire heterogeneous batch
    northstar::kernels::v5::q4_matmul_avx2_dp(M, N, K, X, W_base_q4, Y);

    const int num_adapters = static_cast<int>(adapters.size());
    if (num_adapters == 0 || M == 0) return;

    // 2) Punica/S-LoRA segmented bucketization by adapter_id (reused buffers, zero hot allocs)
    static std::vector<int> counts;
    static std::vector<int> seg_offsets;
    static std::vector<int> cursor;
    static std::vector<int> perm_tokens;
    static std::vector<size_t> tmp_offsets;
    static std::vector<float> tmp_buf;
    static std::vector<ShrinkTask> shrink_tasks;
    static std::vector<ExpandTask> expand_tasks;

    counts.assign(static_cast<size_t>(num_adapters), 0);
    for (int m = 0; m < M; ++m) {
        const int a = adapter_id[m];
        if (a >= 0 && a < num_adapters && adapters[a].rank > 0) {
            counts[a]++;
        }
    }

    seg_offsets.resize(static_cast<size_t>(num_adapters) + 1);
    tmp_offsets.resize(static_cast<size_t>(num_adapters));
    int total_active_tokens = 0;
    size_t total_tmp_floats = 0;
    for (int a = 0; a < num_adapters; ++a) {
        seg_offsets[a] = total_active_tokens;
        tmp_offsets[a] = total_tmp_floats;
        total_active_tokens += counts[a];
        total_tmp_floats += static_cast<size_t>(counts[a]) * static_cast<size_t>(adapters[a].rank);
    }
    seg_offsets[num_adapters] = total_active_tokens;
    if (total_active_tokens == 0) return;

    perm_tokens.resize(static_cast<size_t>(total_active_tokens));
    cursor = seg_offsets;
    for (int m = 0; m < M; ++m) {
        const int a = adapter_id[m];
        if (a >= 0 && a < num_adapters && adapters[a].rank > 0) {
            perm_tokens[cursor[a]++] = m;
        }
    }

    if (tmp_buf.size() < total_tmp_floats) {
        tmp_buf.resize(total_tmp_floats);
    }

    // Build flat task lists for balanced OpenMP execution across heterogeneous ranks & token counts
    constexpr int BN_EXPAND = 128; // 128 * 32 * 4B = 16 KB (L1d-resident across all T tokens)
    shrink_tasks.clear();
    expand_tasks.clear();
    for (int a = 0; a < num_adapters; ++a) {
        if (counts[a] == 0) continue;
        const int r = adapters[a].rank;
        for (int j = 0; j < r; j += 4) {
            shrink_tasks.push_back({a, j, std::min(j + 4, r)});
        }
        for (int n0 = 0; n0 < N; n0 += BN_EXPAND) {
            expand_tasks.push_back({a, n0, std::min(n0 + BN_EXPAND, N)});
        }
    }

    const int n_shrink = static_cast<int>(shrink_tasks.size());
    const int n_expand = static_cast<int>(expand_tasks.size());

    // 3) Single OpenMP parallel region for both Shrink (A) and Fused Scatter-Expand (B)
    #pragma omp parallel
    {
        // --- Stage A: Segmented Shrink: tmp[t, j] = scale_a * dot(X[tok_t], A_a[j]) ---
        #pragma omp for schedule(dynamic, 2)
        for (int ti = 0; ti < n_shrink; ++ti) {
            const int a = shrink_tasks[ti].adapter_idx;
            const int j0 = shrink_tasks[ti].r_start;
            const int j_end = shrink_tasks[ti].r_end;
            const int nr = j_end - j0;
            const auto& ad = adapters[a];
            const int r = ad.rank;
            const float scale = ad.scale;
            const int T = counts[a];
            const int* toks = perm_tokens.data() + seg_offsets[a];
            float* tmp_a = tmp_buf.data() + tmp_offsets[a];

            if (nr == 4) {
                const float* a0 = ad.A.data() + static_cast<size_t>(j0 + 0) * K;
                const float* a1 = ad.A.data() + static_cast<size_t>(j0 + 1) * K;
                const float* a2 = ad.A.data() + static_cast<size_t>(j0 + 2) * K;
                const float* a3 = ad.A.data() + static_cast<size_t>(j0 + 3) * K;

                int t = 0;
                // 2 tokens x 4 A-rows micro-kernel (8 YMM accumulators, 4x X bandwidth reuse)
                for (; t + 1 < T; t += 2) {
                    const float* x0 = X + static_cast<size_t>(toks[t + 0]) * K;
                    const float* x1 = X + static_cast<size_t>(toks[t + 1]) * K;

                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

                    int k = 0;
                    for (; k + 7 < K; k += 8) {
                        __m256 vx0 = _mm256_loadu_ps(x0 + k);
                        __m256 vx1 = _mm256_loadu_ps(x1 + k);

                        __m256 va0 = _mm256_loadu_ps(a0 + k);
                        c00 = _mm256_fmadd_ps(vx0, va0, c00);
                        c10 = _mm256_fmadd_ps(vx1, va0, c10);

                        __m256 va1 = _mm256_loadu_ps(a1 + k);
                        c01 = _mm256_fmadd_ps(vx0, va1, c01);
                        c11 = _mm256_fmadd_ps(vx1, va1, c11);

                        __m256 va2 = _mm256_loadu_ps(a2 + k);
                        c02 = _mm256_fmadd_ps(vx0, va2, c02);
                        c12 = _mm256_fmadd_ps(vx1, va2, c12);

                        __m256 va3 = _mm256_loadu_ps(a3 + k);
                        c03 = _mm256_fmadd_ps(vx0, va3, c03);
                        c13 = _mm256_fmadd_ps(vx1, va3, c13);
                    }
                    __m128 vsc = _mm_set1_ps(scale);
                    __m128 s0 = hsum4_256_ps(c00, c01, c02, c03);
                    __m128 s1 = hsum4_256_ps(c10, c11, c12, c13);
                    if (k < K) {
                        float t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0};
                        for (; k < K; ++k) {
                            float fx0 = x0[k], fx1 = x1[k];
                            t0[0] += fx0 * a0[k]; t1[0] += fx1 * a0[k];
                            t0[1] += fx0 * a1[k]; t1[1] += fx1 * a1[k];
                            t0[2] += fx0 * a2[k]; t1[2] += fx1 * a2[k];
                            t0[3] += fx0 * a3[k]; t1[3] += fx1 * a3[k];
                        }
                        s0 = _mm_add_ps(s0, _mm_loadu_ps(t0));
                        s1 = _mm_add_ps(s1, _mm_loadu_ps(t1));
                    }
                    _mm_storeu_ps(tmp_a + static_cast<size_t>(t + 0) * r + j0, _mm_mul_ps(s0, vsc));
                    _mm_storeu_ps(tmp_a + static_cast<size_t>(t + 1) * r + j0, _mm_mul_ps(s1, vsc));
                }
                // Tail single token x 4 A-rows
                for (; t < T; ++t) {
                    const float* x0 = X + static_cast<size_t>(toks[t]) * K;
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 7 < K; k += 8) {
                        __m256 vx0 = _mm256_loadu_ps(x0 + k);
                        c00 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(a0 + k), c00);
                        c01 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(a1 + k), c01);
                        c02 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(a2 + k), c02);
                        c03 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(a3 + k), c03);
                    }
                    __m128 s0 = hsum4_256_ps(c00, c01, c02, c03);
                    if (k < K) {
                        float t0[4] = {0, 0, 0, 0};
                        for (; k < K; ++k) {
                            float fx0 = x0[k];
                            t0[0] += fx0 * a0[k]; t0[1] += fx0 * a1[k];
                            t0[2] += fx0 * a2[k]; t0[3] += fx0 * a3[k];
                        }
                        s0 = _mm_add_ps(s0, _mm_loadu_ps(t0));
                    }
                    _mm_storeu_ps(tmp_a + static_cast<size_t>(t) * r + j0, _mm_mul_ps(s0, _mm_set1_ps(scale)));
                }
            } else {
                // General tail for rank % 4 != 0
                for (int j = j0; j < j_end; ++j) {
                    const float* aj = ad.A.data() + static_cast<size_t>(j) * K;
                    for (int t = 0; t < T; ++t) {
                        const float* x0 = X + static_cast<size_t>(toks[t]) * K;
                        __m256 acc = _mm256_setzero_ps();
                        int k = 0;
                        for (; k + 7 < K; k += 8) {
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), _mm256_loadu_ps(aj + k), acc);
                        }
                        float s = hsum256_ps(acc);
                        for (; k < K; ++k) s += x0[k] * aj[k];
                        tmp_a[static_cast<size_t>(t) * r + j] = scale * s;
                    }
                }
            }
        }
        // Implicit barrier at end of `#pragma omp for` ensures all `tmp_buf` entries are ready

        // --- Stage B: Fused Scatter-Expand: Y[tok_t, n] += tmp_a[t, :] @ B_a[n, :]^T ---
        // B_a[n_start..n_end, :] is <= 16 KB (L1d-resident). Loop t outside n so Y is streamed contiguously
        // and tmp_a[t, :] stays 100% hoisted in YMM registers across all n in [n_start, n_end).
        #pragma omp for schedule(static)
        for (int ei = 0; ei < n_expand; ++ei) {
            const int a = expand_tasks[ei].adapter_idx;
            const int n_start = expand_tasks[ei].n_start;
            const int n_end = expand_tasks[ei].n_end;
            const auto& ad = adapters[a];
            const int r = ad.rank;
            const int T = counts[a];
            const int* toks = perm_tokens.data() + seg_offsets[a];
            const float* tmp_a = tmp_buf.data() + tmp_offsets[a];
            const float* B_a = ad.B.data();

            if (r == 8) {
                for (int t = 0; t < T; ++t) {
                    const __m256 vt0 = _mm256_loadu_ps(tmp_a + static_cast<size_t>(t) * 8);
                    float* y_row = Y + static_cast<size_t>(toks[t]) * N;
                    int n = n_start;
                    for (; n + 3 < n_end; n += 4) {
                        const float* bn = B_a + static_cast<size_t>(n) * 8;
                        __m256 c0 = _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 0));
                        __m256 c1 = _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 8));
                        __m256 c2 = _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 16));
                        __m256 c3 = _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 24));
                        __m128 d = hsum4_256_ps(c0, c1, c2, c3);
                        _mm_storeu_ps(y_row + n, _mm_add_ps(_mm_loadu_ps(y_row + n), d));
                    }
                    for (; n < n_end; ++n) {
                        const float* bn = B_a + static_cast<size_t>(n) * 8;
                        y_row[n] += hsum256_ps(_mm256_mul_ps(vt0, _mm256_loadu_ps(bn)));
                    }
                }
            } else if (r == 16) {
                for (int t = 0; t < T; ++t) {
                    const float* tp = tmp_a + static_cast<size_t>(t) * 16;
                    const __m256 vt0 = _mm256_loadu_ps(tp + 0);
                    const __m256 vt1 = _mm256_loadu_ps(tp + 8);
                    float* y_row = Y + static_cast<size_t>(toks[t]) * N;
                    int n = n_start;
                    for (; n + 3 < n_end; n += 4) {
                        const float* bn = B_a + static_cast<size_t>(n) * 16;
                        __m256 c0 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(bn + 8),  _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 0)));
                        __m256 c1 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(bn + 24), _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 16)));
                        __m256 c2 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(bn + 40), _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 32)));
                        __m256 c3 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(bn + 56), _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 48)));
                        __m128 d = hsum4_256_ps(c0, c1, c2, c3);
                        _mm_storeu_ps(y_row + n, _mm_add_ps(_mm_loadu_ps(y_row + n), d));
                    }
                    for (; n < n_end; ++n) {
                        const float* bn = B_a + static_cast<size_t>(n) * 16;
                        __m256 acc = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(bn + 8), _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 0)));
                        y_row[n] += hsum256_ps(acc);
                    }
                }
            } else if (r == 32) {
                for (int t = 0; t < T; ++t) {
                    const float* tp = tmp_a + static_cast<size_t>(t) * 32;
                    const __m256 vt0 = _mm256_loadu_ps(tp + 0);
                    const __m256 vt1 = _mm256_loadu_ps(tp + 8);
                    const __m256 vt2 = _mm256_loadu_ps(tp + 16);
                    const __m256 vt3 = _mm256_loadu_ps(tp + 24);
                    float* y_row = Y + static_cast<size_t>(toks[t]) * N;
                    int n = n_start;
                    for (; n + 3 < n_end; n += 4) {
                        const float* b0 = B_a + static_cast<size_t>(n + 0) * 32;
                        const float* b1 = b0 + 32;
                        const float* b2 = b0 + 64;
                        const float* b3 = b0 + 96;

                        __m256 c0 = _mm256_mul_ps(vt0, _mm256_loadu_ps(b0 + 0));
                        c0 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(b0 + 8),  c0);
                        c0 = _mm256_fmadd_ps(vt2, _mm256_loadu_ps(b0 + 16), c0);
                        c0 = _mm256_fmadd_ps(vt3, _mm256_loadu_ps(b0 + 24), c0);

                        __m256 c1 = _mm256_mul_ps(vt0, _mm256_loadu_ps(b1 + 0));
                        c1 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(b1 + 8),  c1);
                        c1 = _mm256_fmadd_ps(vt2, _mm256_loadu_ps(b1 + 16), c1);
                        c1 = _mm256_fmadd_ps(vt3, _mm256_loadu_ps(b1 + 24), c1);

                        __m256 c2 = _mm256_mul_ps(vt0, _mm256_loadu_ps(b2 + 0));
                        c2 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(b2 + 8),  c2);
                        c2 = _mm256_fmadd_ps(vt2, _mm256_loadu_ps(b2 + 16), c2);
                        c2 = _mm256_fmadd_ps(vt3, _mm256_loadu_ps(b2 + 24), c2);

                        __m256 c3 = _mm256_mul_ps(vt0, _mm256_loadu_ps(b3 + 0));
                        c3 = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(b3 + 8),  c3);
                        c3 = _mm256_fmadd_ps(vt2, _mm256_loadu_ps(b3 + 16), c3);
                        c3 = _mm256_fmadd_ps(vt3, _mm256_loadu_ps(b3 + 24), c3);

                        __m128 d = hsum4_256_ps(c0, c1, c2, c3);
                        _mm_storeu_ps(y_row + n, _mm_add_ps(_mm_loadu_ps(y_row + n), d));
                    }
                    for (; n < n_end; ++n) {
                        const float* bn = B_a + static_cast<size_t>(n) * 32;
                        __m256 acc = _mm256_mul_ps(vt0, _mm256_loadu_ps(bn + 0));
                        acc = _mm256_fmadd_ps(vt1, _mm256_loadu_ps(bn + 8),  acc);
                        acc = _mm256_fmadd_ps(vt2, _mm256_loadu_ps(bn + 16), acc);
                        acc = _mm256_fmadd_ps(vt3, _mm256_loadu_ps(bn + 24), acc);
                        y_row[n] += hsum256_ps(acc);
                    }
                }
            } else {
                // General fallback for arbitrary rank r
                for (int t = 0; t < T; ++t) {
                    const float* tp = tmp_a + static_cast<size_t>(t) * r;
                    float* y_row = Y + static_cast<size_t>(toks[t]) * N;
                    int n = n_start;
                    for (; n + 3 < n_end; n += 4) {
                        const float* b0 = B_a + static_cast<size_t>(n + 0) * r;
                        const float* b1 = B_a + static_cast<size_t>(n + 1) * r;
                        const float* b2 = B_a + static_cast<size_t>(n + 2) * r;
                        const float* b3 = B_a + static_cast<size_t>(n + 3) * r;
                        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                        __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                        int j = 0;
                        for (; j + 7 < r; j += 8) {
                            __m256 vt = _mm256_loadu_ps(tp + j);
                            c0 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(b0 + j), c0);
                            c1 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(b1 + j), c1);
                            c2 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(b2 + j), c2);
                            c3 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(b3 + j), c3);
                        }
                        __m128 d = hsum4_256_ps(c0, c1, c2, c3);
                        if (j < r) {
                            float tail[4] = {0, 0, 0, 0};
                            for (; j < r; ++j) {
                                float fv = tp[j];
                                tail[0] += fv * b0[j]; tail[1] += fv * b1[j];
                                tail[2] += fv * b2[j]; tail[3] += fv * b3[j];
                            }
                            d = _mm_add_ps(d, _mm_loadu_ps(tail));
                        }
                        _mm_storeu_ps(y_row + n, _mm_add_ps(_mm_loadu_ps(y_row + n), d));
                    }
                    for (; n < n_end; ++n) {
                        const float* bn = B_a + static_cast<size_t>(n) * r;
                        __m256 acc = _mm256_setzero_ps();
                        int j = 0;
                        for (; j + 7 < r; j += 8) {
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tp + j), _mm256_loadu_ps(bn + j), acc);
                        }
                        float s = hsum256_ps(acc);
                        for (; j < r; ++j) s += tp[j] * bn[j];
                        y_row[n] += s;
                    }
                }
            }
        }
    }
}

} // namespace northstar::kernels::v18
