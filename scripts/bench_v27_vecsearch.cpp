// NorthStar-Kernel v27 Benchmark & Verification Harness:
// High-Throughput Dense Vector Search (FP32 AVX2+FMA, Int8 AVX2, 1-Bit Binary POPCNT + Rescore)
// 100,000 unit-normalized 768-dim embeddings, 10 realistic clustered queries, Top-10.

#include "../oracle/oracle_vecsearch.hpp"
#include "../kernels/v27_avx2_vecsearch.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

// Deterministic SplitMix64 PRNG
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float next_uniform() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
    // Fast zero-mean unit-variance Gaussian via Irwin-Hall (sum of 6 uniforms - 3) * sqrt(2)
    inline float next_normal() {
        float s = next_uniform() + next_uniform() + next_uniform()
                + next_uniform() + next_uniform() + next_uniform() - 3.0f;
        return s * 1.41421356237f;
    }
};

void normalize_l2(float* v, int D) {
    double norm2 = 0.0;
    for (int d = 0; d < D; ++d) {
        double x = static_cast<double>(v[d]);
        norm2 += x * x;
    }
    const double inv = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
    for (int d = 0; d < D; ++d) {
        v[d] = static_cast<float>(static_cast<double>(v[d]) * inv);
    }
}

double median_of(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

struct BenchRow {
    std::string impl;
    int threads;
    int N_docs;
    int D;
    int K;
    int rescore_k;
    double median_ms;
    double qps;
    double speedup_vs_naive;
    double corpus_ram_mb;
    double compression_ratio;
    double max_abs_err;
    double mean_recall_at_10;
    double recall_at_10_pct;
    bool verified;
};

} // namespace

int main() {
    constexpr int N_DOCS = 100000;
    constexpr int D = 768;
    constexpr int K = 10;
    constexpr int N_QUERIES = 10;
    constexpr int N_CLUSTERS = 256;
    constexpr int RESCORE_K = 200;

    const int omp_threads = omp_get_max_threads();
    std::printf("=== NorthStar-Kernel v27: Dense Vector Search Benchmark ===\n");
    std::printf("N_docs=%d, D=%d, K=%d, N_queries=%d, Rescore_K=%d, OMP_NUM_THREADS=%d\n",
                N_DOCS, D, K, N_QUERIES, RESCORE_K, omp_threads);

    // 1. Generate realistic clustered unit-normalized 768-dim corpus
    std::vector<float> centroids(static_cast<size_t>(N_CLUSTERS) * D);
    {
        SplitMix64 rng(0x27BEEF1234567890ULL);
        for (int c = 0; c < N_CLUSTERS; ++c) {
            float* ctr = centroids.data() + static_cast<size_t>(c) * D;
            for (int d = 0; d < D; ++d) {
                ctr[d] = rng.next_normal();
            }
            normalize_l2(ctr, D);
        }
    }

    std::vector<float> corpus(static_cast<size_t>(N_DOCS) * D);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_DOCS; ++i) {
        SplitMix64 rng(0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL));
        const int c1 = i % N_CLUSTERS;
        const int c2 = static_cast<int>(rng.next_u64() % N_CLUSTERS);
        const float* ctr1 = centroids.data() + static_cast<size_t>(c1) * D;
        const float* ctr2 = centroids.data() + static_cast<size_t>(c2) * D;

        // Smooth intra-cluster dispersion so nearest neighbors span cosine 0.60 - 0.95
        const float mix2 = 0.12f * rng.next_uniform();
        const float noise_std = (0.45f + 0.75f * rng.next_uniform()) / std::sqrt(static_cast<float>(D));
        float* doc = corpus.data() + static_cast<size_t>(i) * D;
        for (int d = 0; d < D; ++d) {
            doc[d] = ctr1[d] + mix2 * ctr2[d] + noise_std * rng.next_normal();
        }
        normalize_l2(doc, D);
    }

    // Generate 10 realistic clustered queries (each anchored to a distinct cluster + query perturbation)
    std::vector<float> queries(static_cast<size_t>(N_QUERIES) * D);
    {
        SplitMix64 rng(0xCAFEBABE27272727ULL);
        for (int q = 0; q < N_QUERIES; ++q) {
            const int c = (q * 23 + 7) % N_CLUSTERS;
            const float* ctr = centroids.data() + static_cast<size_t>(c) * D;
            const float q_noise_std = 0.35f / std::sqrt(static_cast<float>(D));
            float* qv = queries.data() + static_cast<size_t>(q) * D;
            for (int d = 0; d < D; ++d) {
                qv[d] = ctr[d] + q_noise_std * rng.next_normal();
            }
            normalize_l2(qv, D);
        }
    }

    // 2. Compute exact FP64 ground-truth oracle for all 10 queries
    std::vector<std::vector<std::pair<int, double>>> ref_topks(N_QUERIES);
    std::vector<std::vector<int>> ref_ids(N_QUERIES);
    double min_top10_cos = 1.0, max_top1_cos = -1.0;

    for (int q = 0; q < N_QUERIES; ++q) {
        const float* qv = queries.data() + static_cast<size_t>(q) * D;
        northstar::oracle::ref_topk_cosine_fp64(N_DOCS, D, corpus.data(), qv, K, ref_topks[q]);
        ref_ids[q].resize(K);
        for (int k = 0; k < K; ++k) {
            ref_ids[q][k] = ref_topks[q][k].first;
        }
        if (ref_topks[q][0].second > max_top1_cos) max_top1_cos = ref_topks[q][0].second;
        if (ref_topks[q][K - 1].second < min_top10_cos) min_top10_cos = ref_topks[q][K - 1].second;
    }
    std::printf("Oracle FP64 Top-10 cosine range across %d queries: [%.4f, %.4f]\n",
                N_QUERIES, min_top10_cos, max_top1_cos);

    // 3. Build quantized indices (Int8 & 1-bit Binary)
    auto t_q0 = std::chrono::steady_clock::now();
    auto corpus_i8 = northstar::kernels::v27::quantize_corpus_int8(N_DOCS, D, corpus.data());
    auto t_q1 = std::chrono::steady_clock::now();
    auto corpus_bin = northstar::kernels::v27::quantize_corpus_binary(N_DOCS, D, corpus.data());
    auto t_q2 = std::chrono::steady_clock::now();

    const double i8_build_ms = std::chrono::duration<double, std::milli>(t_q1 - t_q0).count();
    const double bin_build_ms = std::chrono::duration<double, std::milli>(t_q2 - t_q1).count();
    std::printf("Index build: Int8=%.1f ms (%.2f MB), Binary=%.1f ms (%.2f MB)\n\n",
                i8_build_ms,
                static_cast<double>(corpus_i8.bytes_data()) / 1e6,
                bin_build_ms,
                static_cast<double>(corpus_bin.bytes_total()) / 1e6);

    const double fp32_mb = static_cast<double>(static_cast<size_t>(N_DOCS) * D * sizeof(float)) / 1e6;
    const double int8_mb = static_cast<double>(corpus_i8.bytes_data()) / 1e6;
    const double bin_mb  = static_cast<double>(corpus_bin.bytes_total()) / 1e6;

    std::vector<BenchRow> rows;
    double naive_median_ms = 0.0;

    // Helper to evaluate accuracy & timing over all 10 queries
    auto run_bench = [&](const std::string& name,
                         int threads,
                         int rescore_k,
                         double ram_mb,
                         int reps_per_query,
                         auto&& fn) -> BenchRow {
        std::vector<std::pair<int, float>> out;
        // Warmup
        fn(queries.data(), out);

        double max_abs_err = 0.0;
        double sum_recall = 0.0;
        std::vector<double> lat_ms;
        lat_ms.reserve(static_cast<size_t>(N_QUERIES * reps_per_query));

        for (int q = 0; q < N_QUERIES; ++q) {
            const float* qv = queries.data() + static_cast<size_t>(q) * D;
            for (int r = 0; r < reps_per_query; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                fn(qv, out);
                auto t1 = std::chrono::steady_clock::now();
                lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }

            std::vector<int> cand_ids;
            cand_ids.reserve(out.size());
            for (const auto& kv : out) cand_ids.push_back(kv.first);
            sum_recall += northstar::oracle::compute_recall_at_k(cand_ids, ref_ids[q]);

            // Exact score error on matching positions (or matched IDs)
            for (size_t k = 0; k < out.size() && k < ref_topks[q].size(); ++k) {
                if (out[k].first == ref_topks[q][k].first) {
                    double err = std::fabs(static_cast<double>(out[k].second) - ref_topks[q][k].second);
                    if (err > max_abs_err) max_abs_err = err;
                }
            }
        }

        const double med_ms = median_of(lat_ms);
        const double qps = 1000.0 / med_ms;
        const double mean_rec = sum_recall / static_cast<double>(N_QUERIES);
        const double comp_ratio = fp32_mb / ram_mb;

        if (naive_median_ms == 0.0) {
            naive_median_ms = med_ms;
        }
        const double speedup = naive_median_ms / med_ms;

        bool ok = false;
        if (name == "naive_scalar_fp32" || name == "vecsearch_fp32_avx2_omp") {
            ok = (mean_rec == 1.0) && (max_abs_err < 1e-4);
        } else {
            ok = (mean_rec >= 0.90);
        }

        return BenchRow{
            name, threads, N_DOCS, D, K, rescore_k,
            med_ms, qps, speedup, ram_mb, comp_ratio,
            max_abs_err, mean_rec, mean_rec * 100.0, ok
        };
    };

    // 4. Run all 4 implementations
    rows.push_back(run_bench("naive_scalar_fp32", 1, 0, fp32_mb, 1,
        [&](const float* qv, std::vector<std::pair<int, float>>& out) {
            northstar::oracle::baseline_vecsearch_scalar_fp32(N_DOCS, D, corpus.data(), qv, K, out);
        }));

    rows.push_back(run_bench("vecsearch_fp32_avx2_omp", omp_threads, 0, fp32_mb, 3,
        [&](const float* qv, std::vector<std::pair<int, float>>& out) {
            northstar::kernels::v27::vecsearch_fp32_avx2_omp(N_DOCS, D, corpus.data(), qv, K, out);
        }));

    rows.push_back(run_bench("vecsearch_int8_avx2_omp", omp_threads, 0, int8_mb, 5,
        [&](const float* qv, std::vector<std::pair<int, float>>& out) {
            northstar::kernels::v27::vecsearch_int8_avx2_omp(corpus_i8, qv, K, out);
        }));

    rows.push_back(run_bench("vecsearch_binary_rescore_avx2_omp", omp_threads, RESCORE_K, bin_mb, 10,
        [&](const float* qv, std::vector<std::pair<int, float>>& out) {
            northstar::kernels::v27::vecsearch_binary_rescore_avx2_omp(
                corpus_bin, corpus.data(), qv, K, RESCORE_K, out);
        }));

    // 5. Print summary table
    std::printf("%-36s %3s %10s %10s %9s %9s %7s %11s %10s %8s\n",
                "Implementation", "Thr", "Median(ms)", "QPS", "Speedup", "RAM(MB)", "Comp", "MaxAbsErr", "Recall@10", "Status");
    std::printf("%s\n", std::string(122, '-').c_str());

    bool all_verified = true;
    for (const auto& r : rows) {
        if (!r.verified) all_verified = false;
        std::printf("%-36s %3d %10.4f %10.1f %8.2fx %9.2f %6.1fx %11.3e %9.2f%% %8s\n",
                    r.impl.c_str(), r.threads, r.median_ms, r.qps, r.speedup_vs_naive,
                    r.corpus_ram_mb, r.compression_ratio, r.max_abs_err, r.recall_at_10_pct,
                    r.verified ? "PASS" : "FAIL");
    }

    // 6. Write verified JSON leaderboard
    const std::string json_path = "/home/antigravity/northstar-kernel/results/leaderboard_v27_vecsearch_4t.json";
    std::ofstream ofs(json_path);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: failed to open %s for writing\n", json_path.c_str());
        return 1;
    }

    ofs << "{\n";
    ofs << "  \"kernel\": \"v27_avx2_vecsearch\",\n";
    ofs << "  \"description\": \"High-Throughput Dense Vector Search Engine (FP32 AVX2+FMA, Int8 AVX2 maddubs, 1-Bit Binary POPCNT + FP32 Rescore) for 100k x 768-dim Embeddings\",\n";
    ofs << "  \"threads\": " << omp_threads << ",\n";
    ofs << "  \"n_docs\": " << N_DOCS << ",\n";
    ofs << "  \"dim\": " << D << ",\n";
    ofs << "  \"top_k\": " << K << ",\n";
    ofs << "  \"n_queries\": " << N_QUERIES << ",\n";
    ofs << "  \"rescore_k\": " << RESCORE_K << ",\n";
    ofs << std::fixed << std::setprecision(4);
    ofs << "  \"oracle_top10_cos_min\": " << min_top10_cos << ",\n";
    ofs << "  \"oracle_top1_cos_max\": " << max_top1_cos << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        std::ostringstream err_ss;
        err_ss << std::scientific << std::setprecision(3) << r.max_abs_err;
        ofs << "    {"
            << "\"impl\":\"" << r.impl << "\","
            << "\"threads\":" << r.threads << ","
            << "\"N_docs\":" << r.N_docs << ","
            << "\"D\":" << r.D << ","
            << "\"K\":" << r.K << ","
            << "\"rescore_k\":" << r.rescore_k << ","
            << "\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms << ","
            << "\"qps\":" << std::fixed << std::setprecision(2) << r.qps << ","
            << "\"speedup_vs_naive\":" << std::fixed << std::setprecision(2) << r.speedup_vs_naive << ","
            << "\"corpus_ram_mb\":" << std::fixed << std::setprecision(2) << r.corpus_ram_mb << ","
            << "\"compression_ratio\":" << std::fixed << std::setprecision(1) << r.compression_ratio << ","
            << "\"max_abs_err\":" << err_ss.str() << ","
            << "\"mean_recall_at_10\":" << std::fixed << std::setprecision(4) << r.mean_recall_at_10 << ","
            << "\"recall_at_10_pct\":" << std::fixed << std::setprecision(2) << r.recall_at_10_pct << ","
            << "\"verified\":" << (r.verified ? "true" : "false")
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::printf("\nWrote verified JSON to %s (all_verified=%s)\n",
                json_path.c_str(), all_verified ? "true" : "false");
    return all_verified ? 0 : 1;
}
