#pragma once
// NorthStar-Kernel v27: High-Throughput Dense Vector Search Engine
// FP32 AVX2+FMA+OMP | Int8 Symmetric AVX2 (maddubs_epi16 + madd_epi16) | 1-Bit Binary POPCNT + FP32 Rescore
// Target: 100,000 unit-normalized 768-dim embeddings (307.2 MB -> 76.8 MB -> 9.6 MB = 32x smaller)

#include <immintrin.h>
#include <nmmintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace northstar::kernels::v27 {

// ============================================================================
// Low-level AVX2+FMA / Int8 / POPCNT primitives
// ============================================================================

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(sum);
}

// 4-way unrolled AVX2+FMA FP32 dot product (32 floats per iteration)
inline float dot_fp32_avx2(const float* __restrict__ a, const float* __restrict__ b, int D) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    int d = 0;
    for (; d + 31 < D; d += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),      _mm256_loadu_ps(b + d),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8),  _mm256_loadu_ps(b + d + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16), _mm256_loadu_ps(b + d + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24), _mm256_loadu_ps(b + d + 24), acc3);
    }
    for (; d + 7 < D; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }

    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float sum = hsum256_ps(acc);
    for (; d < D; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

// ============================================================================
// Compact Per-Thread Top-K Heaps (Zero allocations in hot loops)
// ============================================================================

struct ScoredDoc {
    float score;
    int id;
};

// Min-heap of size K keeping the K highest scores (tie-break: smaller id wins)
struct TopKMinHeap {
    std::vector<ScoredDoc> heap;
    int K = 0;
    float min_score = -std::numeric_limits<float>::infinity();

    explicit TopKMinHeap(int k) : K(k) {
        heap.reserve(static_cast<size_t>(k));
    }

    // Returns true if a is "worse" than b (so a sits closer to the min-heap root)
    static inline bool is_worse(const ScoredDoc& a, const ScoredDoc& b) {
        if (a.score != b.score) return a.score < b.score;
        return a.id > b.id;
    }

    inline void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) >> 1;
            if (is_worse(heap[idx], heap[parent])) {
                std::swap(heap[idx], heap[parent]);
                idx = parent;
            } else {
                break;
            }
        }
    }

    inline void sift_down(size_t idx) {
        const size_t n = heap.size();
        while (true) {
            size_t left = (idx << 1) + 1;
            if (left >= n) break;
            size_t right = left + 1;
            size_t worst = left;
            if (right < n && is_worse(heap[right], heap[left])) {
                worst = right;
            }
            if (is_worse(heap[worst], heap[idx])) {
                std::swap(heap[idx], heap[worst]);
                idx = worst;
            } else {
                break;
            }
        }
    }

    inline void push(int id, float score) {
        if (K <= 0) return;
        if (static_cast<int>(heap.size()) < K) {
            heap.push_back({score, id});
            sift_up(heap.size() - 1);
            if (static_cast<int>(heap.size()) == K) {
                min_score = heap[0].score;
            }
        } else if (score > min_score || (score == min_score && id < heap[0].id)) {
            heap[0] = {score, id};
            sift_down(0);
            min_score = heap[0].score;
        }
    }
};

// Max-heap of packed uint64_t: (hamming_dist << 32) | doc_id
// Keeps the R smallest Hamming distances (largest key at root for O(1) fast reject)
struct TopRHammingMaxHeap {
    std::vector<uint64_t> heap;
    int R = 0;
    uint32_t max_dist = std::numeric_limits<uint32_t>::max();

    explicit TopRHammingMaxHeap(int r) : R(r) {
        heap.reserve(static_cast<size_t>(r));
    }

    inline void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) >> 1;
            if (heap[idx] > heap[parent]) {
                std::swap(heap[idx], heap[parent]);
                idx = parent;
            } else {
                break;
            }
        }
    }

    inline void sift_down(size_t idx) {
        const size_t n = heap.size();
        while (true) {
            size_t left = (idx << 1) + 1;
            if (left >= n) break;
            size_t right = left + 1;
            size_t largest = left;
            if (right < n && heap[right] > heap[left]) {
                largest = right;
            }
            if (heap[largest] > heap[idx]) {
                std::swap(heap[idx], heap[largest]);
                idx = largest;
            } else {
                break;
            }
        }
    }

    inline void push(uint32_t dist, uint32_t id) {
        if (R <= 0) return;
        const uint64_t key = (static_cast<uint64_t>(dist) << 32) | static_cast<uint64_t>(id);
        if (static_cast<int>(heap.size()) < R) {
            heap.push_back(key);
            sift_up(heap.size() - 1);
            if (static_cast<int>(heap.size()) == R) {
                max_dist = static_cast<uint32_t>(heap[0] >> 32);
            }
        } else if (key < heap[0]) {
            heap[0] = key;
            sift_down(0);
            max_dist = static_cast<uint32_t>(heap[0] >> 32);
        }
    }
};

// ============================================================================
// 1. Exact FP32 AVX2+FMA+OpenMP Vector Search (100% Recall@K)
// ============================================================================

inline void vecsearch_fp32_avx2_omp(
    int N_docs,
    int D,
    const float* __restrict__ corpus,
    const float* __restrict__ query,
    int K,
    std::vector<std::pair<int, float>>& topk
) {
    topk.clear();
    if (N_docs <= 0 || D <= 0 || K <= 0 || corpus == nullptr || query == nullptr) {
        return;
    }

    const int k_eff = std::min(K, N_docs);
    const int max_threads = omp_get_max_threads();
    std::vector<std::vector<ScoredDoc>> thread_heaps(static_cast<size_t>(max_threads));

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int chunk = (N_docs + nthreads - 1) / nthreads;
        const int start = tid * chunk;
        const int end = std::min(N_docs, start + chunk);

        TopKMinHeap local_heap(k_eff);

        for (int i = start; i < end; ++i) {
            const float* doc = corpus + static_cast<size_t>(i) * static_cast<size_t>(D);
            if (i + 2 < end) {
                const float* next_doc = corpus + static_cast<size_t>(i + 2) * static_cast<size_t>(D);
                _mm_prefetch(reinterpret_cast<const char*>(next_doc), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(next_doc + 16), _MM_HINT_T0);
            }
            const float score = dot_fp32_avx2(doc, query, D);
            if (score >= local_heap.min_score || static_cast<int>(local_heap.heap.size()) < k_eff) {
                local_heap.push(i, score);
            }
        }
        thread_heaps[static_cast<size_t>(tid)] = std::move(local_heap.heap);
    }

    std::vector<ScoredDoc> merged;
    merged.reserve(static_cast<size_t>(max_threads * k_eff));
    for (auto& h : thread_heaps) {
        merged.insert(merged.end(), h.begin(), h.end());
    }

    auto cmp = [](const ScoredDoc& a, const ScoredDoc& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    };
    const size_t keep = std::min(merged.size(), static_cast<size_t>(k_eff));
    std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(keep), merged.end(), cmp);

    topk.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        topk[i] = {merged[i].id, merged[i].score};
    }
}

// ============================================================================
// 2. Int8 Symmetric Quantized AVX2+OpenMP Vector Search (4x Compression)
// ============================================================================
// Uses _mm256_maddubs_epi16 (u8 * i8 -> i16) + _mm256_madd_epi16 (i16 -> i32).
// Query is quantized to [-63, 63] and shifted by +64 into [1, 127] (uint8_t).
// Corpus is symmetric int8_t in [-127, 127].
// Max pair product sum = 2 * 127 * 127 = 32,258 <= 32,767 (ZERO saturation!).
// Bias 64 * sum_d(doc_q[d]) is precomputed once per document at index build time.

struct Int8Corpus {
    int N_docs = 0;
    int D = 0;
    std::vector<int8_t> data;   // [N_docs * D] -> 76.8 MB for 100k x 768
    std::vector<float> scales;  // [N_docs] per-doc symmetric scale
    std::vector<int32_t> bias64; // [N_docs] = 64 * sum_d(data[i, d])

    size_t bytes_data() const { return data.size() * sizeof(int8_t); }
    size_t bytes_total() const {
        return data.size() * sizeof(int8_t) +
               scales.size() * sizeof(float) +
               bias64.size() * sizeof(int32_t);
    }
};

inline Int8Corpus quantize_corpus_int8(int N_docs, int D, const float* corpus) {
    Int8Corpus out;
    out.N_docs = N_docs;
    out.D = D;
    out.data.resize(static_cast<size_t>(N_docs) * static_cast<size_t>(D));
    out.scales.resize(static_cast<size_t>(N_docs));
    out.bias64.resize(static_cast<size_t>(N_docs));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_docs; ++i) {
        const float* doc = corpus + static_cast<size_t>(i) * static_cast<size_t>(D);
        int8_t* dst = out.data.data() + static_cast<size_t>(i) * static_cast<size_t>(D);

        float max_abs = 0.0f;
        for (int d = 0; d < D; ++d) {
            float a = std::fabs(doc[d]);
            if (a > max_abs) max_abs = a;
        }
        const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
        const float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
        out.scales[static_cast<size_t>(i)] = scale;

        int32_t sum_q = 0;
        for (int d = 0; d < D; ++d) {
            int q = static_cast<int>(std::lrintf(doc[d] * inv_scale));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[d] = static_cast<int8_t>(q);
            sum_q += q;
        }
        out.bias64[static_cast<size_t>(i)] = 64 * sum_q;
    }
    return out;
}

inline int32_t dot_u8_i8_avx2(
    const uint8_t* __restrict__ uq,
    const int8_t* __restrict__ doc,
    int D
) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();

    int d = 0;
    for (; d + 127 < D; d += 128) {
        __m256i p0 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + d)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(doc + d)));
        __m256i p1 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + d + 32)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(doc + d + 32)));
        __m256i p2 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + d + 64)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(doc + d + 64)));
        __m256i p3 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + d + 96)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(doc + d + 96)));

        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones16));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2, ones16));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3, ones16));
    }
    for (; d + 31 < D; d += 32) {
        __m256i p0 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + d)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(doc + d)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones16));
    }

    __m256i acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
    int32_t sum = hsum256_epi32(acc);
    for (; d < D; ++d) {
        sum += static_cast<int32_t>(uq[d]) * static_cast<int32_t>(doc[d]);
    }
    return sum;
}

inline void vecsearch_int8_avx2_omp(
    const Int8Corpus& corpus_i8,
    const float* __restrict__ query,
    int K,
    std::vector<std::pair<int, float>>& topk
) {
    topk.clear();
    const int N_docs = corpus_i8.N_docs;
    const int D = corpus_i8.D;
    if (N_docs <= 0 || D <= 0 || K <= 0 || query == nullptr) {
        return;
    }

    const int k_eff = std::min(K, N_docs);

    // Quantize query once to [-63, 63] and shift +64 -> uint8_t in [1, 127]
    float q_max_abs = 0.0f;
    for (int d = 0; d < D; ++d) {
        float a = std::fabs(query[d]);
        if (a > q_max_abs) q_max_abs = a;
    }
    const float q_scale = (q_max_abs > 0.0f) ? (q_max_abs / 63.0f) : 1.0f;
    const float q_inv_scale = (q_max_abs > 0.0f) ? (63.0f / q_max_abs) : 0.0f;

    alignas(32) uint8_t uq_stack[1024];
    std::vector<uint8_t> uq_heap;
    uint8_t* uq = uq_stack;
    if (D > 1024) {
        uq_heap.resize(static_cast<size_t>(D));
        uq = uq_heap.data();
    }
    for (int d = 0; d < D; ++d) {
        int q = static_cast<int>(std::lrintf(query[d] * q_inv_scale));
        if (q > 63) q = 63;
        if (q < -63) q = -63;
        uq[d] = static_cast<uint8_t>(q + 64);
    }

    const int8_t* data_ptr = corpus_i8.data.data();
    const float* scales_ptr = corpus_i8.scales.data();
    const int32_t* bias_ptr = corpus_i8.bias64.data();

    const int max_threads = omp_get_max_threads();
    std::vector<std::vector<ScoredDoc>> thread_heaps(static_cast<size_t>(max_threads));

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int chunk = (N_docs + nthreads - 1) / nthreads;
        const int start = tid * chunk;
        const int end = std::min(N_docs, start + chunk);

        TopKMinHeap local_heap(k_eff);

        for (int i = start; i < end; ++i) {
            const int8_t* doc = data_ptr + static_cast<size_t>(i) * static_cast<size_t>(D);
            if (i + 4 < end) {
                const int8_t* next_doc = data_ptr + static_cast<size_t>(i + 4) * static_cast<size_t>(D);
                _mm_prefetch(reinterpret_cast<const char*>(next_doc), _MM_HINT_T0);
            }
            const int32_t raw_dot = dot_u8_i8_avx2(uq, doc, D) - bias_ptr[i];
            const float score = static_cast<float>(raw_dot) * scales_ptr[i] * q_scale;
            if (score >= local_heap.min_score || static_cast<int>(local_heap.heap.size()) < k_eff) {
                local_heap.push(i, score);
            }
        }
        thread_heaps[static_cast<size_t>(tid)] = std::move(local_heap.heap);
    }

    std::vector<ScoredDoc> merged;
    merged.reserve(static_cast<size_t>(max_threads * k_eff));
    for (auto& h : thread_heaps) {
        merged.insert(merged.end(), h.begin(), h.end());
    }

    auto cmp = [](const ScoredDoc& a, const ScoredDoc& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    };
    const size_t keep = std::min(merged.size(), static_cast<size_t>(k_eff));
    std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(keep), merged.end(), cmp);

    topk.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        topk[i] = {merged[i].id, merged[i].score};
    }
}

// ============================================================================
// 3. 1-Bit Binary POPCNT + Exact FP32 Rescore (32x Compression: 9.6 MB!)
// ============================================================================

struct BinaryCorpus {
    int N_docs = 0;
    int D = 0;
    int n_words = 0;            // (D + 63) / 64 -> 12 for D=768 (96 bytes/doc)
    std::vector<uint64_t> bits; // [N_docs * n_words] -> 9.6 MB for 100k x 768

    size_t bytes_total() const { return bits.size() * sizeof(uint64_t); }
};

inline void pack_binary_vec(const float* src, int D, uint64_t* dst, int n_words) {
    for (int w = 0; w < n_words; ++w) {
        uint64_t word = 0;
        const int base = w * 64;
        const int limit = std::min(64, D - base);
        for (int b = 0; b < limit; ++b) {
            if (src[base + b] >= 0.0f) {
                word |= (1ULL << b);
            }
        }
        dst[w] = word;
    }
}

inline BinaryCorpus quantize_corpus_binary(int N_docs, int D, const float* corpus) {
    BinaryCorpus out;
    out.N_docs = N_docs;
    out.D = D;
    out.n_words = (D + 63) / 64;
    out.bits.resize(static_cast<size_t>(N_docs) * static_cast<size_t>(out.n_words));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_docs; ++i) {
        const float* doc = corpus + static_cast<size_t>(i) * static_cast<size_t>(D);
        uint64_t* dst = out.bits.data() + static_cast<size_t>(i) * static_cast<size_t>(out.n_words);
        pack_binary_vec(doc, D, dst, out.n_words);
    }
    return out;
}

inline void vecsearch_binary_rescore_avx2_omp(
    const BinaryCorpus& corpus_bin,
    const float* __restrict__ corpus_fp32,
    const float* __restrict__ query,
    int K,
    int rescore_k,
    std::vector<std::pair<int, float>>& topk
) {
    topk.clear();
    const int N_docs = corpus_bin.N_docs;
    const int D = corpus_bin.D;
    const int n_words = corpus_bin.n_words;
    if (N_docs <= 0 || D <= 0 || K <= 0 || corpus_fp32 == nullptr || query == nullptr) {
        return;
    }

    const int k_eff = std::min(K, N_docs);
    const int r_eff = std::min(std::max(rescore_k, k_eff), N_docs);

    // Pack query into binary words (12 uint64_t for D=768)
    uint64_t q_stack[32];
    std::vector<uint64_t> q_heap;
    uint64_t* q_bits = q_stack;
    if (n_words > 32) {
        q_heap.resize(static_cast<size_t>(n_words));
        q_bits = q_heap.data();
    }
    pack_binary_vec(query, D, q_bits, n_words);

    const uint64_t* bits_ptr = corpus_bin.bits.data();
    const int max_threads = omp_get_max_threads();
    std::vector<std::vector<uint64_t>> thread_cands(static_cast<size_t>(max_threads));

    // Stage 1: Ultra-fast parallel Hamming scan via hardware _mm_popcnt_u64
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int chunk = (N_docs + nthreads - 1) / nthreads;
        const int start = tid * chunk;
        const int end = std::min(N_docs, start + chunk);

        TopRHammingMaxHeap local_heap(r_eff);

        if (n_words == 12) {
            // Specialized unrolled 12-word (768-dim) path: 12 POPCNT instructions per doc
            const uint64_t q0 = q_bits[0],  q1 = q_bits[1],  q2 = q_bits[2],  q3 = q_bits[3];
            const uint64_t q4 = q_bits[4],  q5 = q_bits[5],  q6 = q_bits[6],  q7 = q_bits[7];
            const uint64_t q8 = q_bits[8],  q9 = q_bits[9],  q10 = q_bits[10], q11 = q_bits[11];

            for (int i = start; i < end; ++i) {
                const uint64_t* d = bits_ptr + static_cast<size_t>(i) * 12;
                uint64_t dist =
                    static_cast<uint64_t>(_mm_popcnt_u64(d[0] ^ q0)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[1] ^ q1)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[2] ^ q2)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[3] ^ q3)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[4] ^ q4)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[5] ^ q5)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[6] ^ q6)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[7] ^ q7)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[8] ^ q8)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[9] ^ q9)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[10] ^ q10)) +
                    static_cast<uint64_t>(_mm_popcnt_u64(d[11] ^ q11));
                const uint32_t d32 = static_cast<uint32_t>(dist);
                if (d32 <= local_heap.max_dist || static_cast<int>(local_heap.heap.size()) < r_eff) {
                    local_heap.push(d32, static_cast<uint32_t>(i));
                }
            }
        } else {
            for (int i = start; i < end; ++i) {
                const uint64_t* d = bits_ptr + static_cast<size_t>(i) * static_cast<size_t>(n_words);
                uint64_t dist = 0;
                for (int w = 0; w < n_words; ++w) {
                    dist += static_cast<uint64_t>(_mm_popcnt_u64(d[w] ^ q_bits[w]));
                }
                const uint32_t d32 = static_cast<uint32_t>(dist);
                if (d32 <= local_heap.max_dist || static_cast<int>(local_heap.heap.size()) < r_eff) {
                    local_heap.push(d32, static_cast<uint32_t>(i));
                }
            }
        }
        thread_cands[static_cast<size_t>(tid)] = std::move(local_heap.heap);
    }

    // Merge per-thread candidates and select global top-R by Hamming distance
    std::vector<uint64_t> merged;
    merged.reserve(static_cast<size_t>(max_threads * r_eff));
    for (auto& c : thread_cands) {
        merged.insert(merged.end(), c.begin(), c.end());
    }

    const size_t n_cand = std::min(merged.size(), static_cast<size_t>(r_eff));
    if (merged.size() > n_cand) {
        std::nth_element(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(n_cand), merged.end());
        merged.resize(n_cand);
    }

    // Stage 2: Exact FP32 AVX2+FMA rescore of Top-R candidates
    std::vector<ScoredDoc> rescored(n_cand);
    for (size_t c = 0; c < n_cand; ++c) {
        const int doc_id = static_cast<int>(merged[c] & 0xFFFFFFFFULL);
        const float* doc_fp32 = corpus_fp32 + static_cast<size_t>(doc_id) * static_cast<size_t>(D);
        rescored[c] = {dot_fp32_avx2(doc_fp32, query, D), doc_id};
    }

    auto cmp = [](const ScoredDoc& a, const ScoredDoc& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    };
    const size_t keep = std::min(rescored.size(), static_cast<size_t>(k_eff));
    std::partial_sort(rescored.begin(), rescored.begin() + static_cast<std::ptrdiff_t>(keep), rescored.end(), cmp);

    topk.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        topk[i] = {rescored[i].id, rescored[i].score};
    }
}

} // namespace northstar::kernels::v27
