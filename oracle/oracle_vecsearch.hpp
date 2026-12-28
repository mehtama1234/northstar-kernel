#pragma once
// Exact FP64 Reference Oracle, Naive Scalar FP32 Baseline, and Recall@K Evaluator
// for High-Throughput Dense Vector Search (Cosine Similarity Top-K).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace northstar::oracle {

// Exact FP64 cosine-similarity Top-K ground-truth oracle.
// Computes exact FP64 dot(corpus[i], query) / (||corpus[i]||_2 * ||query||_2)
// for all N_docs documents and returns the Top-K (doc_id, score) pairs sorted
// by descending score (tie-breaking by smaller doc_id).
inline void ref_topk_cosine_fp64(
    int N_docs,
    int D,
    const float* corpus,
    const float* query,
    int K,
    std::vector<std::pair<int, double>>& topk
) {
    topk.clear();
    if (N_docs <= 0 || D <= 0 || K <= 0 || corpus == nullptr || query == nullptr) {
        return;
    }

    const int k_eff = std::min(K, N_docs);

    double q_norm2 = 0.0;
    for (int d = 0; d < D; ++d) {
        const double qv = static_cast<double>(query[d]);
        q_norm2 += qv * qv;
    }
    const double inv_q_norm = (q_norm2 > 0.0) ? (1.0 / std::sqrt(q_norm2)) : 0.0;

    std::vector<std::pair<int, double>> scores(static_cast<size_t>(N_docs));
    for (int i = 0; i < N_docs; ++i) {
        const float* doc = corpus + static_cast<size_t>(i) * static_cast<size_t>(D);
        double dot = 0.0;
        double d_norm2 = 0.0;
        for (int d = 0; d < D; ++d) {
            const double dv = static_cast<double>(doc[d]);
            const double qv = static_cast<double>(query[d]);
            dot += dv * qv;
            d_norm2 += dv * dv;
        }
        const double inv_d_norm = (d_norm2 > 0.0) ? (1.0 / std::sqrt(d_norm2)) : 0.0;
        scores[static_cast<size_t>(i)] = {i, dot * inv_d_norm * inv_q_norm};
    }

    auto cmp = [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    };

    std::partial_sort(scores.begin(), scores.begin() + k_eff, scores.end(), cmp);
    topk.assign(scores.begin(), scores.begin() + k_eff);
}

// Naive single-threaded scalar FP32 baseline for dense cosine search on unit-normalized vectors.
// Evaluates scalar FP32 dot product over all N_docs and performs a full std::sort.
inline void baseline_vecsearch_scalar_fp32(
    int N_docs,
    int D,
    const float* corpus,
    const float* query,
    int K,
    std::vector<std::pair<int, float>>& topk
) {
    topk.clear();
    if (N_docs <= 0 || D <= 0 || K <= 0 || corpus == nullptr || query == nullptr) {
        return;
    }

    const int k_eff = std::min(K, N_docs);
    std::vector<std::pair<int, float>> scores(static_cast<size_t>(N_docs));

    for (int i = 0; i < N_docs; ++i) {
        const float* doc = corpus + static_cast<size_t>(i) * static_cast<size_t>(D);
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
            dot += doc[d] * query[d];
        }
        scores[static_cast<size_t>(i)] = {i, dot};
    }

    std::sort(scores.begin(), scores.end(),
              [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });

    topk.assign(scores.begin(), scores.begin() + k_eff);
}

// Computes Recall@K = |cand_ids ∩ ref_ids| / |ref_ids| in [0.0, 1.0].
inline double compute_recall_at_k(
    const std::vector<int>& cand_ids,
    const std::vector<int>& ref_ids
) {
    if (ref_ids.empty()) return 1.0;
    std::unordered_set<int> ref_set(ref_ids.begin(), ref_ids.end());
    std::unordered_set<int> matched;
    matched.reserve(ref_set.size());
    for (int id : cand_ids) {
        if (ref_set.find(id) != ref_set.end()) {
            matched.insert(id);
        }
    }
    return static_cast<double>(matched.size()) / static_cast<double>(ref_set.size());
}

} // namespace northstar::oracle
