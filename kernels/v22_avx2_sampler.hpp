#pragma once
// v22_avx2_sampler: 128K-Vocabulary AVX2 + FMA + OpenMP Fused
// Top-K / Top-P (Nucleus) / Temperature / Repetition-Penalty Logit Sampler.
//
// Key optimizations over naive scalar softmax + full std::sort:
//   1. O(n_recent) in-place repetition penalty on deduplicated recent tokens (vs O(V)).
//   2. Greedy fast path (top_k == 1 or temperature <= 0): single-pass 4x-unrolled AVX2
//      threshold-pruned argmax with zero exp() and zero sorting.
//   3. Single OpenMP parallel region with internal barrier:
//      - Pass 1: 4x-unrolled AVX2 scan finding global max_logit AND per-thread exact
//        Top-K min-heaps (branch taken only ~K*ln(V/(T*K)) times, ~1% of blocks).
//      - Pass 2: 4x-unrolled vectorized v1::avx2_exp_ps with periodic FP64 flush to
//        compute exact partition function Z over all V logits (clamped >= -87.0f to
//        avoid exponent underflow to -Inf).
//   4. Merges only nthreads * K candidates (e.g. 4 * 50 = 200 vs 128,256), computes
//      exact FP64 nucleus probabilities against Z, truncates to Top-P, renormalizes,
//      and samples with deterministic SplitMix64 RNG.

#include "v1_avx2_basic.hpp"
#include "../oracle/oracle_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <utility>
#include <vector>

namespace northstar::kernels::v22 {

namespace detail {

struct Candidate {
    float val;
    int id;
};

// Returns true if a is strictly worse than b for Top-K selection
// (smaller logit is worse; on equal logit, larger token ID is worse).
inline bool is_worse(const Candidate& a, const Candidate& b) {
    if (a.val != b.val) return a.val < b.val;
    return a.id > b.id;
}

inline void heap_sift_up(Candidate* heap, int idx) {
    while (idx > 0) {
        int parent = (idx - 1) >> 1;
        if (is_worse(heap[idx], heap[parent])) {
            Candidate tmp = heap[idx];
            heap[idx] = heap[parent];
            heap[parent] = tmp;
            idx = parent;
        } else {
            break;
        }
    }
}

inline void heap_sift_down(Candidate* heap, int n, int idx) {
    while (true) {
        int left = (idx << 1) + 1;
        if (left >= n) break;
        int worst = left;
        int right = left + 1;
        if (right < n && is_worse(heap[right], heap[left])) {
            worst = right;
        }
        if (is_worse(heap[worst], heap[idx])) {
            Candidate tmp = heap[idx];
            heap[idx] = heap[worst];
            heap[worst] = tmp;
            idx = worst;
        } else {
            break;
        }
    }
}

inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    __m128 shuf = _mm_movehl_ps(m, m);
    m = _mm_max_ps(m, shuf);
    shuf = _mm_shuffle_ps(m, m, 1);
    m = _mm_max_ps(m, shuf);
    return _mm_cvtss_f32(m);
}

struct alignas(64) ThreadSlot {
    float max_val = -std::numeric_limits<float>::infinity();
    int best_id = 0;
    double partial_z = 0.0;
    std::vector<Candidate> topk;
};

// Apply repetition penalty in-place in O(n_recent log n_recent) without O(V) memory.
inline void apply_rep_penalty_inplace(
    int V,
    float* logits,
    const int* recent_tokens,
    int n_recent,
    float rep_penalty
) {
    if (recent_tokens == nullptr || n_recent <= 0 || rep_penalty == 1.0f) return;

    int stack_buf[256];
    std::vector<int> heap_buf;
    int* uniq = stack_buf;
    if (n_recent > 256) {
        heap_buf.resize(static_cast<size_t>(n_recent));
        uniq = heap_buf.data();
    }

    int count = 0;
    for (int i = 0; i < n_recent; ++i) {
        int tok = recent_tokens[i];
        if (tok >= 0 && tok < V) {
            uniq[count++] = tok;
        }
    }
    if (count == 0) return;

    std::sort(uniq, uniq + count);
    int ucount = static_cast<int>(std::unique(uniq, uniq + count) - uniq);

    for (int i = 0; i < ucount; ++i) {
        int tok = uniq[i];
        float v = logits[tok];
        logits[tok] = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
}

} // namespace detail

// Fused AVX2 + OpenMP Logit Sampler.
// Modifies `logits` in-place ONLY at the `n_recent` unique recent_tokens indices.
// If `out_probs != nullptr`, populates the final renormalized nucleus distribution
// sorted descending by probability (matching `ref_topk_topp_probs_fp64`).
inline int avx2_topk_topp_sampler_omp(
    int V,
    float* logits,
    const int* recent_tokens,
    int n_recent,
    float rep_penalty,
    float temperature,
    int top_k,
    float top_p,
    uint64_t& rng_state,
    std::vector<std::pair<int, float>>* out_probs = nullptr
) {
    if (out_probs) out_probs->clear();
    if (V <= 0 || logits == nullptr) return -1;

    // Step 1: O(n_recent) in-place repetition penalty
    detail::apply_rep_penalty_inplace(V, logits, recent_tokens, n_recent, rep_penalty);

    const int max_threads = std::max(1, std::min(omp_get_max_threads(), 64));

    // Step 2: Greedy fast path (top_k == 1 or temperature <= 0)
    if (top_k == 1 || temperature <= 0.0f) {
        const int nthreads = (V >= 4096) ? max_threads : 1;
        detail::ThreadSlot slots[64];

        #pragma omp parallel num_threads(nthreads)
        {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            const int chunk = (V + nt - 1) / nt;
            const int start = std::min(V, tid * chunk);
            const int end = std::min(V, start + chunk);

            if (start < end) {
                float best_val = logits[start];
                int best_id = start;
                __m256 v_best = _mm256_set1_ps(best_val);

                int i = start + 1;
                for (; i + 32 <= end; i += 32) {
                    __m256 v0 = _mm256_loadu_ps(logits + i);
                    __m256 v1 = _mm256_loadu_ps(logits + i + 8);
                    __m256 v2 = _mm256_loadu_ps(logits + i + 16);
                    __m256 v3 = _mm256_loadu_ps(logits + i + 24);
                    __m256 m0 = _mm256_cmp_ps(v0, v_best, _CMP_GT_OQ);
                    __m256 m1 = _mm256_cmp_ps(v1, v_best, _CMP_GT_OQ);
                    __m256 m2 = _mm256_cmp_ps(v2, v_best, _CMP_GT_OQ);
                    __m256 m3 = _mm256_cmp_ps(v3, v_best, _CMP_GT_OQ);
                    __m256 any = _mm256_or_ps(_mm256_or_ps(m0, m1), _mm256_or_ps(m2, m3));
                    if (__builtin_expect(_mm256_movemask_ps(any) != 0, 0)) {
                        const int masks[4] = {
                            _mm256_movemask_ps(m0),
                            _mm256_movemask_ps(m1),
                            _mm256_movemask_ps(m2),
                            _mm256_movemask_ps(m3)
                        };
                        for (int b = 0; b < 4; ++b) {
                            int mask = masks[b];
                            while (mask) {
                                int lane = __builtin_ctz(mask);
                                mask &= mask - 1;
                                int idx = i + b * 8 + lane;
                                float val = logits[idx];
                                if (val > best_val) {
                                    best_val = val;
                                    best_id = idx;
                                }
                            }
                        }
                        v_best = _mm256_set1_ps(best_val);
                    }
                }
                for (; i < end; ++i) {
                    if (logits[i] > best_val) {
                        best_val = logits[i];
                        best_id = i;
                    }
                }
                slots[tid].max_val = best_val;
                slots[tid].best_id = best_id;
            }
        }

        float best_val = -std::numeric_limits<float>::infinity();
        int best_id = 0;
        for (int t = 0; t < nthreads; ++t) {
            if (slots[t].max_val > best_val ||
                (slots[t].max_val == best_val && slots[t].best_id < best_id)) {
                best_val = slots[t].max_val;
                best_id = slots[t].best_id;
            }
        }
        if (out_probs) out_probs->push_back({best_id, 1.0f});
        return best_id;
    }

    // Step 3: General Top-K + Top-P Nucleus Sampling
    const int k_eff = (top_k > 0 && top_k < V) ? top_k : V;
    const bool use_heap = (top_k > 0 && top_k < V);
    const int nthreads = (V >= 4096) ? max_threads : 1;
    const float inv_temp = 1.0f / temperature;

    detail::ThreadSlot slots[64];
    if (use_heap) {
        for (int t = 0; t < nthreads; ++t) {
            slots[t].topk.reserve(static_cast<size_t>(k_eff));
        }
    }

    float global_max = -std::numeric_limits<float>::infinity();

    #pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const int chunk = (V + nt - 1) / nt;
        const int start = std::min(V, tid * chunk);
        const int end = std::min(V, start + chunk);

        // ---- Pass 1: AVX2 max_logit + per-thread exact Top-K min-heap ----
        float local_max = -std::numeric_limits<float>::infinity();
        if (start < end) {
            if (use_heap) {
                // Use stack buffer for fast K <= 256, fallback to vector for larger K
                detail::Candidate stack_heap[256];
                std::vector<detail::Candidate> dyn_heap;
                detail::Candidate* heap = stack_heap;
                if (k_eff > 256) {
                    dyn_heap.resize(static_cast<size_t>(k_eff));
                    heap = dyn_heap.data();
                }

                const int fill_n = std::min(k_eff, end - start);
                int i = start;
                for (int h = 0; h < fill_n; ++h, ++i) {
                    float v = logits[i];
                    if (v > local_max) local_max = v;
                    heap[h] = {v, i};
                    detail::heap_sift_up(heap, h);
                }

                if (fill_n == k_eff && i < end) {
                    __m256 v_thresh = _mm256_set1_ps(heap[0].val);
                    __m256 vmax0 = _mm256_set1_ps(local_max);
                    __m256 vmax1 = vmax0;
                    __m256 vmax2 = vmax0;
                    __m256 vmax3 = vmax0;

                    for (; i + 32 <= end; i += 32) {
                        __m256 v0 = _mm256_loadu_ps(logits + i);
                        __m256 v1 = _mm256_loadu_ps(logits + i + 8);
                        __m256 v2 = _mm256_loadu_ps(logits + i + 16);
                        __m256 v3 = _mm256_loadu_ps(logits + i + 24);
                        vmax0 = _mm256_max_ps(vmax0, v0);
                        vmax1 = _mm256_max_ps(vmax1, v1);
                        vmax2 = _mm256_max_ps(vmax2, v2);
                        vmax3 = _mm256_max_ps(vmax3, v3);

                        __m256 m0 = _mm256_cmp_ps(v0, v_thresh, _CMP_GT_OQ);
                        __m256 m1 = _mm256_cmp_ps(v1, v_thresh, _CMP_GT_OQ);
                        __m256 m2 = _mm256_cmp_ps(v2, v_thresh, _CMP_GT_OQ);
                        __m256 m3 = _mm256_cmp_ps(v3, v_thresh, _CMP_GT_OQ);
                        __m256 any = _mm256_or_ps(_mm256_or_ps(m0, m1), _mm256_or_ps(m2, m3));
                        if (__builtin_expect(_mm256_movemask_ps(any) != 0, 0)) {
                            const int masks[4] = {
                                _mm256_movemask_ps(m0),
                                _mm256_movemask_ps(m1),
                                _mm256_movemask_ps(m2),
                                _mm256_movemask_ps(m3)
                            };
                            for (int b = 0; b < 4; ++b) {
                                int mask = masks[b];
                                while (mask) {
                                    int lane = __builtin_ctz(mask);
                                    mask &= mask - 1;
                                    int idx = i + b * 8 + lane;
                                    float val = logits[idx];
                                    if (val > heap[0].val) {
                                        heap[0] = {val, idx};
                                        detail::heap_sift_down(heap, k_eff, 0);
                                    }
                                }
                            }
                            v_thresh = _mm256_set1_ps(heap[0].val);
                        }
                    }

                    __m256 vm01 = _mm256_max_ps(vmax0, vmax1);
                    __m256 vm23 = _mm256_max_ps(vmax2, vmax3);
                    local_max = detail::hmax256_ps(_mm256_max_ps(vm01, vm23));

                    for (; i < end; ++i) {
                        float val = logits[i];
                        if (val > local_max) local_max = val;
                        if (val > heap[0].val) {
                            heap[0] = {val, i};
                            detail::heap_sift_down(heap, k_eff, 0);
                        }
                    }
                }

                slots[tid].topk.assign(heap, heap + fill_n);
            } else {
                // Top-P only (no Top-K cap): find local_max first
                __m256 vmax0 = _mm256_set1_ps(local_max);
                __m256 vmax1 = vmax0;
                __m256 vmax2 = vmax0;
                __m256 vmax3 = vmax0;
                int i = start;
                for (; i + 32 <= end; i += 32) {
                    vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(logits + i));
                    vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(logits + i + 8));
                    vmax2 = _mm256_max_ps(vmax2, _mm256_loadu_ps(logits + i + 16));
                    vmax3 = _mm256_max_ps(vmax3, _mm256_loadu_ps(logits + i + 24));
                }
                local_max = detail::hmax256_ps(_mm256_max_ps(_mm256_max_ps(vmax0, vmax1),
                                                             _mm256_max_ps(vmax2, vmax3)));
                for (; i < end; ++i) {
                    if (logits[i] > local_max) local_max = logits[i];
                }
            }
        }
        slots[tid].max_val = local_max;

        #pragma omp barrier

        // Reduce global_max across the tiny thread array (4 floats)
        #pragma omp single
        {
            float gm = slots[0].max_val;
            for (int t = 1; t < nt; ++t) {
                if (slots[t].max_val > gm) gm = slots[t].max_val;
            }
            global_max = gm;
        }
        // Implicit barrier at end of omp single

        // ---- Pass 2: Vectorized avx2_exp_ps sum-of-exp for exact Z ----
        double local_z = 0.0;
        if (start < end) {
            const __m256 v_gmax = _mm256_set1_ps(global_max);
            const __m256 v_inv_t = _mm256_set1_ps(inv_temp);
            // Clamp >= -87.0f so v1::avx2_exp_ps never rounds exponent to -128 (-Inf)
            const __m256 v_min_z = _mm256_set1_ps(-87.0f);
            const float thresh_cand = global_max - 16.0f * temperature;

            __m256 vsum0 = _mm256_setzero_ps();
            __m256 vsum1 = _mm256_setzero_ps();
            __m256 vsum2 = _mm256_setzero_ps();
            __m256 vsum3 = _mm256_setzero_ps();

            int i = start;
            int block_cnt = 0;
            for (; i + 32 <= end; i += 32) {
                __m256 x0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i), v_gmax), v_inv_t);
                __m256 x1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i + 8), v_gmax), v_inv_t);
                __m256 x2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i + 16), v_gmax), v_inv_t);
                __m256 x3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i + 24), v_gmax), v_inv_t);

                vsum0 = _mm256_add_ps(vsum0, v1::avx2_exp_ps(_mm256_max_ps(x0, v_min_z)));
                vsum1 = _mm256_add_ps(vsum1, v1::avx2_exp_ps(_mm256_max_ps(x1, v_min_z)));
                vsum2 = _mm256_add_ps(vsum2, v1::avx2_exp_ps(_mm256_max_ps(x2, v_min_z)));
                vsum3 = _mm256_add_ps(vsum3, v1::avx2_exp_ps(_mm256_max_ps(x3, v_min_z)));

                if (!use_heap) {
                    const __m256 v_tc = _mm256_set1_ps(thresh_cand);
                    __m256 m0 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i), v_tc, _CMP_GE_OQ);
                    __m256 m1 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 8), v_tc, _CMP_GE_OQ);
                    __m256 m2 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 16), v_tc, _CMP_GE_OQ);
                    __m256 m3 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 24), v_tc, _CMP_GE_OQ);
                    if (_mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(m0, m1), _mm256_or_ps(m2, m3))) != 0) {
                        for (int j = i; j < i + 32; ++j) {
                            if (logits[j] >= thresh_cand) slots[tid].topk.push_back({logits[j], j});
                        }
                    }
                }

                // Periodically flush FP32 vector accumulators into FP64 to prevent drift
                if (++block_cnt == 64) {
                    __m256 vs = _mm256_add_ps(_mm256_add_ps(vsum0, vsum1),
                                              _mm256_add_ps(vsum2, vsum3));
                    local_z += static_cast<double>(v1::hsum256_ps(vs));
                    vsum0 = _mm256_setzero_ps();
                    vsum1 = _mm256_setzero_ps();
                    vsum2 = _mm256_setzero_ps();
                    vsum3 = _mm256_setzero_ps();
                    block_cnt = 0;
                }
            }

            for (; i + 8 <= end; i += 8) {
                __m256 x0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i), v_gmax), v_inv_t);
                vsum0 = _mm256_add_ps(vsum0, v1::avx2_exp_ps(_mm256_max_ps(x0, v_min_z)));
                if (!use_heap) {
                    for (int j = i; j < i + 8; ++j) {
                        if (logits[j] >= thresh_cand) slots[tid].topk.push_back({logits[j], j});
                    }
                }
            }

            __m256 vs = _mm256_add_ps(_mm256_add_ps(vsum0, vsum1),
                                      _mm256_add_ps(vsum2, vsum3));
            local_z += static_cast<double>(v1::hsum256_ps(vs));

            for (; i < end; ++i) {
                double z = (static_cast<double>(logits[i]) - static_cast<double>(global_max)) /
                           static_cast<double>(temperature);
                local_z += std::exp(z);
                if (!use_heap && logits[i] >= thresh_cand) {
                    slots[tid].topk.push_back({logits[i], i});
                }
            }
        }
        slots[tid].partial_z = local_z;
    }

    // Step 4: Merge tiny thread-local Top-K lists (nthreads * K elements)
    double Z = 0.0;
    size_t total_cands = 0;
    for (int t = 0; t < nthreads; ++t) {
        Z += slots[t].partial_z;
        total_cands += slots[t].topk.size();
    }

    std::vector<detail::Candidate> merged;
    merged.reserve(total_cands);
    for (int t = 0; t < nthreads; ++t) {
        merged.insert(merged.end(), slots[t].topk.begin(), slots[t].topk.end());
    }

    std::sort(merged.begin(), merged.end(),
              [](const detail::Candidate& a, const detail::Candidate& b) {
                  if (a.val != b.val) return a.val > b.val;
                  return a.id < b.id;
              });

    const int n_keep = std::min(k_eff, static_cast<int>(merged.size()));
    const double inv_Z = 1.0 / Z;
    const double d_gmax = static_cast<double>(global_max);
    const double d_inv_temp = 1.0 / static_cast<double>(temperature);
    const double p_thresh = static_cast<double>(top_p);

    // Step 5: Compute exact FP64 probabilities against Z, truncate to Top-P, renormalize
    std::vector<std::pair<int, double>> nucleus;
    nucleus.reserve(static_cast<size_t>(n_keep));
    double cum_p = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        double p = std::exp((static_cast<double>(merged[i].val) - d_gmax) * d_inv_temp) * inv_Z;
        nucleus.push_back({merged[i].id, p});
        cum_p += p;
        if (p_thresh < 1.0 && cum_p >= p_thresh) {
            break;
        }
    }

    const double inv_cum = (cum_p > 0.0) ? (1.0 / cum_p) : 1.0;
    for (auto& kv : nucleus) {
        kv.second *= inv_cum;
    }

    if (out_probs) {
        out_probs->resize(nucleus.size());
        for (size_t i = 0; i < nucleus.size(); ++i) {
            (*out_probs)[i] = {nucleus[i].first, static_cast<float>(nucleus[i].second)};
        }
    }

    // Step 6: Deterministic RNG sampling from renormalized nucleus
    const double u = northstar::oracle::sampler_rng_uniform_f64(rng_state);
    double acc = 0.0;
    for (size_t i = 0; i < nucleus.size(); ++i) {
        acc += nucleus[i].second;
        if (u < acc || i + 1 == nucleus.size()) {
            return nucleus[i].first;
        }
    }
    return nucleus.back().first;
}

} // namespace northstar::kernels::v22
