// Benchmark & Frozen FP64 Oracle Verification for v54_spec_tree_attn
// (AVX2+FMA+OpenMP Flash-Style Speculative Decoding Tree-Attention & Exact Prefix Verifier)
//
// Emits: results/v54_spec_tree_attn_leaderboard.json (measured_on_silicon: true, gpu_measured: false)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_speculative_moe.hpp"
#include "../kernels/v54_spec_tree_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace o21 = northstar::oracle::v21;
namespace v54 = northstar::kernels::v54;
using namespace northstar::oracle;

struct TreeAttnWorkload {
    std::string name;
    int H;
    int KVH;
    int L_kv;
    int K_tree;
    int HD;
    int warmup;
    int iters;
};

struct TreeAttnRow {
    std::string workload;
    int H = 0, KVH = 0, L_kv = 0, K_tree = 0, HD = 0, threads = 1;
    double avg_tree_depth = 0.0;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double gflops = 0.0;
    double speedup_vs_scalar = 1.0;
    double materialized_score_kb = 0.0;
    double flash_tile_score_kb = 0.0;
    double score_ram_reduction_x = 1.0;
    double max_abs_err_vs_fp64 = 0.0;
    double max_rel_err_vs_fp64 = 0.0;
    size_t nan_inf = 0;
    bool verified = false;
};

template <typename Fn>
static double benchmark_median_ms(Fn&& fn, int warmup, int iters) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static std::vector<float> make_rand(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

// Deterministic Medusa/EAGLE-style arbitrary causal draft tree generator
static o21::SpecTree make_random_draft_tree(int K_tree, uint32_t seed, int max_depth = 6) {
    std::mt19937 rng(seed);
    o21::SpecTree t;
    t.parent.assign(static_cast<size_t>(K_tree), -1);
    t.token_id.assign(static_cast<size_t>(K_tree), 0);
    std::vector<int> depths(static_cast<size_t>(K_tree), 0);
    for (int i = 1; i < K_tree; ++i) {
        // Pick a valid parent with depth < max_depth, preferring shallower nodes for branching
        std::vector<int> candidates;
        for (int p = 0; p < i; ++p) {
            if (depths[static_cast<size_t>(p)] < max_depth) {
                candidates.push_back(p);
            }
        }
        int par = candidates[rng() % candidates.size()];
        t.parent[static_cast<size_t>(i)] = par;
        depths[static_cast<size_t>(i)] = depths[static_cast<size_t>(par)] + 1;
    }
    t.build_tables();
    return t;
}

static bool odd_shape_self_test() {
    // Non-multiples of 4/8/64
    const int H = 6, KVH = 2, L_kv = 71, K_tree = 13, HD = 70;
    auto tree = make_random_draft_tree(K_tree, 54001u, 5);

    auto Q  = make_rand(static_cast<size_t>(H) * K_tree * HD, 54002u, 0.7f);
    auto Kp = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 54003u, 0.7f);
    auto Vp = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 54004u, 0.7f);
    auto Kt = make_rand(static_cast<size_t>(KVH) * K_tree * HD, 54005u, 0.7f);
    auto Vt = make_rand(static_cast<size_t>(KVH) * K_tree * HD, 54006u, 0.7f);

    std::vector<float> O_ref(static_cast<size_t>(H) * K_tree * HD, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * K_tree * HD, 0.0f);

    o21::ref_spec_tree_attn_fp64(H, KVH, L_kv, K_tree, HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.mask.data(), O_ref.data());
    v54::spec_tree_attn_flash_avx2_omp(H, KVH, L_kv, K_tree, HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.bitmask.data(), tree.mask_words, O_got.data());

    auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) {
        std::cerr << "[SELF-TEST FAIL] v54 odd shape err=" << vr.max_abs_err
                  << " nan_inf=" << vr.nan_or_inf_count << "\n";
        return false;
    }
    std::cout << "[SELF-TEST PASS] v54 odd shape (H=6,KVH=2,L_kv=71,K_tree=13,HD=70): max_abs_err="
              << std::scientific << std::setprecision(2) << vr.max_abs_err << " < 1e-5\n";
    return true;
}

// Verify 100% bit-exact accepted token sequence vs sequential autoregressive decoding
// across randomized draft trees (K=16, 32, 64) using a real GQA attention + LM-head layer.
struct ExactTreeEquivSummary {
    int trees_tested = 0;
    int trees_bit_exact = 0;
    int total_accepted_tokens = 0;
    int total_oracle_matches = 0;
    double max_attn_err_vs_ar = 0.0;
};

static ExactTreeEquivSummary run_randomized_ar_equivalence_audit() {
    ExactTreeEquivSummary summary;
    const int H = 4, KVH = 2, HD = 32, D = H * HD, V = 64, L_kv = 48;
    auto Emb  = make_rand(static_cast<size_t>(V) * D, 54500u, 0.5f);
    auto W_q  = make_rand(static_cast<size_t>(D) * D, 54501u, 0.2f);
    auto W_k  = make_rand(static_cast<size_t>(KVH * HD) * D, 54502u, 0.2f);
    auto W_v  = make_rand(static_cast<size_t>(KVH * HD) * D, 54503u, 0.2f);
    auto W_lm = make_rand(static_cast<size_t>(V) * D, 54504u, 0.25f);
    auto Kp   = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 54505u, 0.5f);
    auto Vp   = make_rand(static_cast<size_t>(KVH) * L_kv * HD, 54506u, 0.5f);

    auto project = [](int out_dim, int in_dim, const float* x, const float* W, float* y) {
        for (int o = 0; o < out_dim; ++o) {
            const float* w = W + static_cast<size_t>(o) * in_dim;
            double acc = 0.0;
            for (int i = 0; i < in_dim; ++i) acc += static_cast<double>(x[i]) * static_cast<double>(w[i]);
            y[o] = static_cast<float>(acc);
        }
    };

    const int tree_sizes[3] = {16, 32, 64};
    for (int ts_idx = 0; ts_idx < 3; ++ts_idx) {
        const int K_tree = tree_sizes[ts_idx];
        for (int trial = 0; trial < 8; ++trial) {
            const uint32_t seed = 55000u + static_cast<uint32_t>(ts_idx) * 100u + static_cast<uint32_t>(trial);
            std::mt19937 rng(seed);
            o21::SpecTree tree = make_random_draft_tree(K_tree, seed, 6);

            // 1) First run sequential AR for up to 6 steps to obtain a realistic ground-truth
            //    continuation, then plant a prefix of it into a random root-to-leaf path so
            //    the draft tree experiences real multi-token acceptance chains (length 1..6)!
            const int root_tok = static_cast<int>(rng() % static_cast<uint32_t>(V));
            std::vector<int> ar_seq;
            std::vector<float> seq_K = Kp; // [KVH, L_kv + step, HD] stored per-head below
            std::vector<float> seq_V = Vp;

            // Helper: run 1 sequential AR step given history of accepted tokens [0..step]
            auto run_ar_sequence = [&](const std::vector<int>& prefix_tokens, std::vector<int>& out_preds, std::vector<std::vector<float>>& out_attn) {
                out_preds.clear();
                out_attn.clear();
                const int steps = static_cast<int>(prefix_tokens.size());
                // Maintain per-head KV cache
                std::vector<float> cur_K(static_cast<size_t>(KVH) * (L_kv + steps) * HD, 0.0f);
                std::vector<float> cur_V(static_cast<size_t>(KVH) * (L_kv + steps) * HD, 0.0f);
                for (int kvh = 0; kvh < KVH; ++kvh) {
                    std::memcpy(cur_K.data() + static_cast<size_t>(kvh) * (L_kv + steps) * HD,
                                Kp.data() + static_cast<size_t>(kvh) * L_kv * HD,
                                static_cast<size_t>(L_kv) * HD * sizeof(float));
                    std::memcpy(cur_V.data() + static_cast<size_t>(kvh) * (L_kv + steps) * HD,
                                Vp.data() + static_cast<size_t>(kvh) * L_kv * HD,
                                static_cast<size_t>(L_kv) * HD * sizeof(float));
                }

                std::vector<float> q_vec(static_cast<size_t>(D));
                std::vector<float> k_vec(static_cast<size_t>(KVH * HD));
                std::vector<float> v_vec(static_cast<size_t>(KVH * HD));
                std::vector<float> o_vec(static_cast<size_t>(D));
                std::vector<float> logits(static_cast<size_t>(V));

                for (int s = 0; s < steps; ++s) {
                    const float* emb = Emb.data() + static_cast<size_t>(prefix_tokens[static_cast<size_t>(s)]) * D;
                    project(D, D, emb, W_q.data(), q_vec.data());
                    project(KVH * HD, D, emb, W_k.data(), k_vec.data());
                    project(KVH * HD, D, emb, W_v.data(), v_vec.data());

                    // Append K, V at slot L_kv + s
                    for (int kvh = 0; kvh < KVH; ++kvh) {
                        std::memcpy(cur_K.data() + (static_cast<size_t>(kvh) * (L_kv + steps) + L_kv + s) * HD,
                                    k_vec.data() + static_cast<size_t>(kvh) * HD,
                                    static_cast<size_t>(HD) * sizeof(float));
                        std::memcpy(cur_V.data() + (static_cast<size_t>(kvh) * (L_kv + steps) + L_kv + s) * HD,
                                    v_vec.data() + static_cast<size_t>(kvh) * HD,
                                    static_cast<size_t>(HD) * sizeof(float));
                    }

                    // Repack contiguous [KVH, L_kv + s + 1, HD] for exact FP64 attention
                    const int cur_len = L_kv + s + 1;
                    std::vector<float> K_step(static_cast<size_t>(KVH) * cur_len * HD);
                    std::vector<float> V_step(static_cast<size_t>(KVH) * cur_len * HD);
                    for (int kvh = 0; kvh < KVH; ++kvh) {
                        std::memcpy(K_step.data() + static_cast<size_t>(kvh) * cur_len * HD,
                                    cur_K.data() + static_cast<size_t>(kvh) * (L_kv + steps) * HD,
                                    static_cast<size_t>(cur_len) * HD * sizeof(float));
                        std::memcpy(V_step.data() + static_cast<size_t>(kvh) * cur_len * HD,
                                    cur_V.data() + static_cast<size_t>(kvh) * (L_kv + steps) * HD,
                                    static_cast<size_t>(cur_len) * HD * sizeof(float));
                    }
                    const uint8_t mask1[1] = {0u};
                    // Use K_step as prefix (length cur_len), empty tree mask (so only attends to cur_len keys)
                    o21::ref_spec_tree_attn_fp64(H, KVH, cur_len, 1, HD, q_vec.data(), K_step.data(), V_step.data(), k_vec.data(), v_vec.data(), mask1, o_vec.data());
                    out_attn.push_back(o_vec);
                    project(V, D, o_vec.data(), W_lm.data(), logits.data());
                    int pred = v54::argmax_f32_avx2(logits.data(), V);
                    out_preds.push_back(pred);
                }
            };

            // Generate 5 ground-truth AR tokens starting from root_tok
            std::vector<int> gt_chain = {root_tok};
            for (int step = 0; step < 5; ++step) {
                std::vector<int> preds;
                std::vector<std::vector<float>> attns;
                run_ar_sequence(gt_chain, preds, attns);
                gt_chain.push_back(preds.back());
            }

            // Fill tree with random tokens, then plant a random prefix of gt_chain along a real tree branch
            for (int i = 0; i < K_tree; ++i) tree.token_id[static_cast<size_t>(i)] = static_cast<int>(rng() % static_cast<uint32_t>(V));
            tree.token_id[0] = root_tok;

            // Find deepest node in tree
            int deepest = 0;
            for (int i = 1; i < K_tree; ++i) {
                if (tree.depth[static_cast<size_t>(i)] > tree.depth[static_cast<size_t>(deepest)]) deepest = i;
            }
            const auto& branch = tree.ancestors[static_cast<size_t>(deepest)];
            const size_t plant_len = std::min(branch.size(), static_cast<size_t>(1 + (rng() % 5)));
            for (size_t b = 0; b < plant_len && b < gt_chain.size(); ++b) {
                tree.token_id[static_cast<size_t>(branch[b])] = gt_chain[b];
            }

            // 2) Parallel Single-Pass Tree Attention + Exact Verifier (v54)
            std::vector<float> Q_tree(static_cast<size_t>(H) * K_tree * HD);
            std::vector<float> K_tree_kv(static_cast<size_t>(KVH) * K_tree * HD);
            std::vector<float> V_tree_kv(static_cast<size_t>(KVH) * K_tree * HD);
            std::vector<float> q_tmp(static_cast<size_t>(D));
            std::vector<float> k_tmp(static_cast<size_t>(KVH * HD));
            std::vector<float> v_tmp(static_cast<size_t>(KVH * HD));

            for (int i = 0; i < K_tree; ++i) {
                const float* emb = Emb.data() + static_cast<size_t>(tree.token_id[static_cast<size_t>(i)]) * D;
                project(D, D, emb, W_q.data(), q_tmp.data());
                project(KVH * HD, D, emb, W_k.data(), k_tmp.data());
                project(KVH * HD, D, emb, W_v.data(), v_tmp.data());
                for (int h = 0; h < H; ++h) {
                    std::memcpy(Q_tree.data() + (static_cast<size_t>(h) * K_tree + i) * HD,
                                q_tmp.data() + static_cast<size_t>(h) * HD, static_cast<size_t>(HD) * sizeof(float));
                }
                for (int kvh = 0; kvh < KVH; ++kvh) {
                    std::memcpy(K_tree_kv.data() + (static_cast<size_t>(kvh) * K_tree + i) * HD,
                                k_tmp.data() + static_cast<size_t>(kvh) * HD, static_cast<size_t>(HD) * sizeof(float));
                    std::memcpy(V_tree_kv.data() + (static_cast<size_t>(kvh) * K_tree + i) * HD,
                                v_tmp.data() + static_cast<size_t>(kvh) * HD, static_cast<size_t>(HD) * sizeof(float));
                }
            }

            std::vector<float> O_tree(static_cast<size_t>(H) * K_tree * HD, 0.0f);
            v54::spec_tree_attn_flash_avx2_omp(
                H, KVH, L_kv, K_tree, HD,
                Q_tree.data(), Kp.data(), Vp.data(), K_tree_kv.data(), V_tree_kv.data(),
                tree.bitmask.data(), tree.mask_words, O_tree.data()
            );

            std::vector<float> target_logits(static_cast<size_t>(K_tree) * V, 0.0f);
            std::vector<float> o_node(static_cast<size_t>(D));
            for (int i = 0; i < K_tree; ++i) {
                for (int h = 0; h < H; ++h) {
                    std::memcpy(o_node.data() + static_cast<size_t>(h) * HD,
                                O_tree.data() + (static_cast<size_t>(h) * K_tree + i) * HD,
                                static_cast<size_t>(HD) * sizeof(float));
                }
                project(V, D, o_node.data(), W_lm.data(), target_logits.data() + static_cast<size_t>(i) * V);
            }

            auto got_res = v54::verify_spec_tree_exact_avx2(K_tree, V, tree.parent.data(), tree.token_id.data(), target_logits.data());
            auto ref_res = o21::ref_verify_spec_tree_exact(K_tree, V, tree.parent.data(), tree.token_id.data(), target_logits.data());

            // 3) Run Sequential AR along the exact accepted input token sequence and compare bit-for-bit!
            std::vector<int> input_chain;
            for (int node : got_res.accepted_nodes) {
                input_chain.push_back(tree.token_id[static_cast<size_t>(node)]);
            }
            std::vector<int> ar_preds;
            std::vector<std::vector<float>> ar_attns;
            run_ar_sequence(input_chain, ar_preds, ar_attns);

            for (size_t s = 0; s < got_res.accepted_nodes.size(); ++s) {
                int node = got_res.accepted_nodes[s];
                for (int h = 0; h < H; ++h) {
                    for (int d = 0; d < HD; ++d) {
                        double diff = std::fabs(
                            static_cast<double>(O_tree[(static_cast<size_t>(h) * K_tree + node) * HD + d]) -
                            static_cast<double>(ar_attns[s][static_cast<size_t>(h) * HD + d])
                        );
                        if (diff > summary.max_attn_err_vs_ar) summary.max_attn_err_vs_ar = diff;
                    }
                }
            }

            summary.trees_tested += 1;
            summary.total_accepted_tokens += static_cast<int>(got_res.accepted_tokens.size());
            if (got_res.accepted_tokens == ref_res.accepted_tokens && got_res.accepted_nodes == ref_res.accepted_nodes) {
                summary.total_oracle_matches += 1;
            }
            if (got_res.accepted_tokens == ar_preds) {
                summary.trees_bit_exact += 1;
            }
        }
    }
    return summary;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v54_spec_tree_attn_leaderboard.json";
    const int threads = omp_get_max_threads();

    if (!odd_shape_self_test()) {
        return 1;
    }

    auto equiv = run_randomized_ar_equivalence_audit();
    const bool equiv_ok = (equiv.trees_bit_exact == equiv.trees_tested &&
                           equiv.total_oracle_matches == equiv.trees_tested &&
                           equiv.max_attn_err_vs_ar < 1e-5);
    std::cout << "[AR-EQUIV " << (equiv_ok ? "PASS" : "FAIL") << "] "
              << equiv.trees_bit_exact << "/" << equiv.trees_tested
              << " randomized draft trees (K=16,32,64) 100% bit-exact vs sequential AR ("
              << equiv.total_accepted_tokens << " accepted tokens, max_attn_err="
              << std::scientific << std::setprecision(2) << equiv.max_attn_err_vs_ar << ")\n";
    if (!equiv_ok) return 1;

    const std::vector<TreeAttnWorkload> workloads = {
        {"l256_k16_gqa16x4_hd64",  16, 4, 256,  16, 64, 3, 15},
        {"l256_k32_gqa16x4_hd64",  16, 4, 256,  32, 64, 3, 15},
        {"l256_k64_gqa16x4_hd64",  16, 4, 256,  64, 64, 3, 11},
        {"l512_k16_gqa16x4_hd64",  16, 4, 512,  16, 64, 3, 15},
        {"l512_k32_gqa16x4_hd64",  16, 4, 512,  32, 64, 3, 11},
        {"l512_k64_gqa16x4_hd64",  16, 4, 512,  64, 64, 2, 9},
        {"l1024_k16_gqa16x4_hd64", 16, 4, 1024, 16, 64, 2, 11},
        {"l1024_k32_gqa16x4_hd64", 16, 4, 1024, 32, 64, 2, 9},
        {"l1024_k64_gqa16x4_hd64", 16, 4, 1024, 64, 64, 2, 7},
    };

    std::vector<TreeAttnRow> rows;
    bool all_verified = equiv_ok;
    double worst_err = 0.0;
    double peak_gflops = 0.0;
    double max_speedup = 0.0;
    double min_speedup = 1e9;
    double max_ram_cut = 0.0;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& w = workloads[wi];
        auto tree = make_random_draft_tree(w.K_tree, 54800u + static_cast<uint32_t>(wi), 6);

        double depth_sum = 0.0;
        long long active_tree_pairs = 0;
        for (int q = 0; q < w.K_tree; ++q) {
            depth_sum += static_cast<double>(tree.depth[static_cast<size_t>(q)] + 1);
            active_tree_pairs += static_cast<long long>(tree.ancestors[static_cast<size_t>(q)].size());
        }
        const double avg_depth = depth_sum / static_cast<double>(w.K_tree);

        auto Q  = make_rand(static_cast<size_t>(w.H) * w.K_tree * w.HD, 54900u + static_cast<uint32_t>(wi) * 10u + 0u, 0.5f);
        auto Kp = make_rand(static_cast<size_t>(w.KVH) * w.L_kv * w.HD, 54900u + static_cast<uint32_t>(wi) * 10u + 1u, 0.5f);
        auto Vp = make_rand(static_cast<size_t>(w.KVH) * w.L_kv * w.HD, 54900u + static_cast<uint32_t>(wi) * 10u + 2u, 0.5f);
        auto Kt = make_rand(static_cast<size_t>(w.KVH) * w.K_tree * w.HD, 54900u + static_cast<uint32_t>(wi) * 10u + 3u, 0.5f);
        auto Vt = make_rand(static_cast<size_t>(w.KVH) * w.K_tree * w.HD, 54900u + static_cast<uint32_t>(wi) * 10u + 4u, 0.5f);

        std::vector<float> O_ref(static_cast<size_t>(w.H) * w.K_tree * w.HD, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(w.H) * w.K_tree * w.HD, 0.0f);
        std::vector<float> O_sca(static_cast<size_t>(w.H) * w.K_tree * w.HD, 0.0f);

        o21::ref_spec_tree_attn_fp64(w.H, w.KVH, w.L_kv, w.K_tree, w.HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.mask.data(), O_ref.data());
        v54::spec_tree_attn_flash_avx2_omp(w.H, w.KVH, w.L_kv, w.K_tree, w.HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.bitmask.data(), tree.mask_words, O_got.data());

        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        const bool ok = (vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        const double scalar_ms = benchmark_median_ms([&]() {
            v54::spec_tree_attn_scalar_baseline(w.H, w.KVH, w.L_kv, w.K_tree, w.HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.mask.data(), O_sca.data());
        }, 1, 5);

        const double flash_ms = benchmark_median_ms([&]() {
            v54::spec_tree_attn_flash_avx2_omp(w.H, w.KVH, w.L_kv, w.K_tree, w.HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.bitmask.data(), tree.mask_words, O_got.data());
        }, w.warmup, w.iters);

        // Exact active FLOPs: 4 * HD * H * (K_tree * L_kv + active_tree_pairs) (QK dot + PV mac)
        const double total_flops = 4.0 * w.HD * w.H * (static_cast<double>(w.K_tree) * w.L_kv + static_cast<double>(active_tree_pairs));
        const double gflops = (total_flops / 1e9) / (flash_ms / 1e3);
        const double speedup = scalar_ms / flash_ms;

        // Materialized score matrix vs L1d Flash tile (threads * BQ * BK * 4 bytes)
        const double mat_kb = (static_cast<double>(w.H) * w.K_tree * (w.L_kv + w.K_tree) * 4.0) / 1024.0;
        const double tile_kb = (static_cast<double>(threads) * v54::TILE_BQ * v54::TILE_BK * 4.0) / 1024.0;
        const double ram_cut = mat_kb / tile_kb;

        peak_gflops = std::max(peak_gflops, gflops);
        max_speedup = std::max(max_speedup, speedup);
        min_speedup = std::min(min_speedup, speedup);
        max_ram_cut = std::max(max_ram_cut, ram_cut);

        TreeAttnRow r;
        r.workload = w.name;
        r.H = w.H; r.KVH = w.KVH; r.L_kv = w.L_kv; r.K_tree = w.K_tree; r.HD = w.HD;
        r.threads = threads;
        r.avg_tree_depth = avg_depth;
        r.median_ms = flash_ms;
        r.scalar_ms = scalar_ms;
        r.gflops = gflops;
        r.speedup_vs_scalar = speedup;
        r.materialized_score_kb = mat_kb;
        r.flash_tile_score_kb = tile_kb;
        r.score_ram_reduction_x = ram_cut;
        r.max_abs_err_vs_fp64 = vr.max_abs_err;
        r.max_rel_err_vs_fp64 = vr.max_rel_err;
        r.nan_inf = vr.nan_or_inf_count;
        r.verified = ok;
        rows.push_back(r);

        std::cout << std::left << std::setw(25) << w.name
                  << std::fixed << std::setprecision(3)
                  << std::setw(7) << flash_ms << " ms ("
                  << std::setprecision(2) << std::setw(6) << gflops << " GF/s, "
                  << std::setw(5) << speedup << "x vs scalar, "
                  << std::setw(5) << ram_cut << "x RAM cut) "
                  << "err=" << std::scientific << std::setprecision(2) << vr.max_abs_err
                  << " " << (ok ? "PASS" : "FAIL") << "\n";
    }

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"schema_version\": \"1.0\",\n";
    ofs << "  \"milestone\": \"v54\",\n";
    ofs << "  \"track\": \"AVX2+FMA+OpenMP Speculative Decoding Flash Tree-Attention & Exact Prefix Verifier\",\n";
    ofs << "  \"measured_on_silicon\": true,\n";
    ofs << "  \"gpu_measured\": false,\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << std::scientific << std::setprecision(6);
    ofs << "  \"worst_max_abs_err\": " << worst_err << ",\n";
    ofs << "  \"ar_equivalence_audit\": {\n";
    ofs << "    \"trees_tested\": " << equiv.trees_tested << ",\n";
    ofs << "    \"trees_bit_exact\": " << equiv.trees_bit_exact << ",\n";
    ofs << "    \"oracle_verifier_matches\": " << equiv.total_oracle_matches << ",\n";
    ofs << "    \"total_accepted_tokens_verified\": " << equiv.total_accepted_tokens << ",\n";
    ofs << "    \"max_attn_err_vs_sequential_ar\": " << equiv.max_attn_err_vs_ar << ",\n";
    ofs << "    \"bit_exact_100pct\": " << (equiv_ok ? "true" : "false") << "\n";
    ofs << "  },\n";
    ofs << "  \"summary\": {\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"peak_gflops\": " << peak_gflops << ",\n";
    ofs << "    \"max_speedup_vs_scalar\": " << max_speedup << ",\n";
    ofs << "    \"min_speedup_vs_scalar\": " << min_speedup << ",\n";
    ofs << "    \"max_score_ram_reduction_x\": " << max_ram_cut << ",\n";
    ofs << "    \"workloads_verified\": " << rows.size() << ",\n";
    ofs << "    \"trees_bit_exact\": " << equiv.trees_bit_exact << ",\n";
    ofs << "    \"trees_tested\": " << equiv.trees_tested << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"workload\": \"" << r.workload << "\",\n";
        ofs << "      \"shape\": \"" << r.workload << "\",\n";
        ofs << "      \"impl\": \"v54_spec_tree_attn_flash\",\n";
        ofs << "      \"threads\": " << r.threads << ",\n";
        ofs << "      \"H\": " << r.H << ", \"KVH\": " << r.KVH
            << ", \"L_kv\": " << r.L_kv << ", \"K_tree\": " << r.K_tree << ", \"HD\": " << r.HD << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"avg_tree_depth\": " << r.avg_tree_depth << ",\n";
        ofs << "      \"median_ms\": " << r.median_ms << ",\n";
        ofs << "      \"scalar_ms\": " << r.scalar_ms << ",\n";
        ofs << "      \"gflops\": " << r.gflops << ",\n";
        ofs << "      \"speedup_vs_scalar\": " << r.speedup_vs_scalar << ",\n";
        ofs << "      \"materialized_score_kb\": " << r.materialized_score_kb << ",\n";
        ofs << "      \"flash_tile_score_kb\": " << r.flash_tile_score_kb << ",\n";
        ofs << "      \"score_ram_reduction_x\": " << r.score_ram_reduction_x << ",\n";
        ofs << std::scientific << std::setprecision(6);
        ofs << "      \"max_abs_err_vs_fp64\": " << r.max_abs_err_vs_fp64 << ",\n";
        ofs << "      \"max_rel_err_vs_fp64\": " << r.max_rel_err_vs_fp64 << ",\n";
        ofs << "      \"nan_inf\": " << r.nan_inf << ",\n";
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "\n[v54] Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false")
              << ", peak=" << std::fixed << std::setprecision(2) << peak_gflops
              << " GF/s, max_speedup=" << max_speedup << "x, ram_cut=" << max_ram_cut << "x)\n";
    return all_verified ? 0 : 1;
}
