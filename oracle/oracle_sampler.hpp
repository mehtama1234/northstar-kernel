#pragma once
// Exact FP64 Reference & Naive Scalar FP32 Baseline for
// Top-K / Top-P (Nucleus) / Temperature / Repetition-Penalty Logit Sampling.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace northstar::oracle {

// Deterministic SplitMix64 -> uniform double in [0, 1)
inline double sampler_rng_uniform_f64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// Exact FP64 reference:
// 1. Applies repetition penalty on unique recent_tokens: v > 0 ? v / rep_penalty : v * rep_penalty
// 2. If top_k == 1 or temperature <= 0, returns exact greedy argmax with prob 1.0
// 3. Otherwise divides by temperature, computes exact FP64 softmax over all V logits,
//    keeps Top-K, truncates to Top-P nucleus (using full-vocab softmax probs), and renormalizes.
inline void ref_topk_topp_probs_fp64(
    int V,
    const float* logits,
    const int* recent_tokens,
    int n_recent,
    float rep_penalty,
    float temperature,
    int top_k,
    float top_p,
    std::vector<std::pair<int, double>>& out_probs
) {
    out_probs.clear();
    if (V <= 0 || logits == nullptr) return;

    std::vector<double> adj(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        adj[i] = static_cast<double>(logits[i]);
    }

    // Apply repetition penalty once per unique valid recent token
    if (recent_tokens != nullptr && n_recent > 0 && rep_penalty != 1.0f) {
        std::vector<int> uniq;
        uniq.reserve(static_cast<size_t>(n_recent));
        for (int i = 0; i < n_recent; ++i) {
            int tok = recent_tokens[i];
            if (tok >= 0 && tok < V) uniq.push_back(tok);
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        const double rp = static_cast<double>(rep_penalty);
        for (int tok : uniq) {
            double v = adj[tok];
            adj[tok] = (v > 0.0) ? (v / rp) : (v * rp);
        }
    }

    // Greedy fast path
    if (top_k == 1 || temperature <= 0.0f) {
        int best_id = 0;
        double best_val = adj[0];
        for (int i = 1; i < V; ++i) {
            if (adj[i] > best_val) {
                best_val = adj[i];
                best_id = i;
            }
        }
        out_probs.push_back({best_id, 1.0});
        return;
    }

    const double inv_temp = 1.0 / static_cast<double>(temperature);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < V; ++i) {
        adj[i] *= inv_temp;
        if (adj[i] > max_logit) max_logit = adj[i];
    }

    std::vector<double> exps(static_cast<size_t>(V));
    double Z = 0.0;
    for (int i = 0; i < V; ++i) {
        double e = std::exp(adj[i] - max_logit);
        exps[i] = e;
        Z += e;
    }

    const double inv_Z = 1.0 / Z;
    std::vector<std::pair<int, double>> all_probs(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        all_probs[i] = {i, exps[i] * inv_Z};
    }

    std::sort(all_probs.begin(), all_probs.end(),
              [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });

    const int k_eff = (top_k > 0 && top_k < V) ? top_k : V;
    const double p_thresh = static_cast<double>(top_p);

    out_probs.reserve(static_cast<size_t>(k_eff));
    double cum_p = 0.0;
    for (int i = 0; i < k_eff; ++i) {
        out_probs.push_back(all_probs[i]);
        cum_p += all_probs[i].second;
        if (p_thresh < 1.0 && cum_p >= p_thresh) {
            break;
        }
    }

    if (cum_p > 0.0) {
        const double inv_cum = 1.0 / cum_p;
        for (auto& kv : out_probs) {
            kv.second *= inv_cum;
        }
    }
}

// Naive scalar FP32 baseline:
// O(V) repetition penalty scan + scalar std::exp softmax + full std::sort over all V tokens.
inline int baseline_naive_sampler_fp32(
    int V,
    const float* logits,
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

    std::vector<float> buf(logits, logits + V);

    // Naive O(V) repetition penalty via boolean mask over full vocabulary
    if (recent_tokens != nullptr && n_recent > 0 && rep_penalty != 1.0f) {
        std::vector<uint8_t> seen(static_cast<size_t>(V), 0);
        for (int i = 0; i < n_recent; ++i) {
            int tok = recent_tokens[i];
            if (tok >= 0 && tok < V) seen[tok] = 1;
        }
        for (int i = 0; i < V; ++i) {
            if (seen[i]) {
                float v = buf[i];
                buf[i] = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            }
        }
    }

    const float eff_temp = (temperature > 0.0f) ? temperature : 1.0f;
    const float inv_temp = 1.0f / eff_temp;
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        buf[i] *= inv_temp;
        if (buf[i] > max_logit) max_logit = buf[i];
    }

    // Scalar std::exp softmax over all V tokens
    std::vector<std::pair<int, float>> pairs(static_cast<size_t>(V));
    float Z = 0.0f;
    for (int i = 0; i < V; ++i) {
        float e = std::exp(buf[i] - max_logit);
        pairs[i] = {i, e};
        Z += e;
    }
    const float inv_Z = 1.0f / Z;
    for (int i = 0; i < V; ++i) {
        pairs[i].second *= inv_Z;
    }

    // Full std::sort over all V tokens
    std::sort(pairs.begin(), pairs.end(),
              [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });

    if (top_k == 1 || temperature <= 0.0f) {
        if (out_probs) out_probs->push_back({pairs[0].first, 1.0f});
        return pairs[0].first;
    }

    const int k_eff = (top_k > 0 && top_k < V) ? top_k : V;
    std::vector<std::pair<int, float>> nucleus;
    nucleus.reserve(static_cast<size_t>(k_eff));
    float cum_p = 0.0f;
    for (int i = 0; i < k_eff; ++i) {
        nucleus.push_back(pairs[i]);
        cum_p += pairs[i].second;
        if (top_p < 1.0f && cum_p >= top_p) {
            break;
        }
    }

    const float inv_cum = (cum_p > 0.0f) ? (1.0f / cum_p) : 1.0f;
    for (auto& kv : nucleus) {
        kv.second *= inv_cum;
    }

    if (out_probs) *out_probs = nucleus;

    // Sample from renormalized nucleus
    const double u = sampler_rng_uniform_f64(rng_state);
    double acc = 0.0;
    for (size_t i = 0; i < nucleus.size(); ++i) {
        acc += static_cast<double>(nucleus[i].second);
        if (u < acc || i + 1 == nucleus.size()) {
            return nucleus[i].first;
        }
    }
    return nucleus.back().first;
}

} // namespace northstar::oracle
