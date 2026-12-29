// Benchmark & Exact FP64 Verification for v49_avx2_spmm_gnn
// (AVX2+FMA+OpenMP Sparse CSR x Dense Matrix Multiplication for Graph Neural Networks)
//
// Workloads:
//   - N = 2048, 4096, 8192 power-law/GNN graphs at 98% & 99% sparsity
//   - Dense node feature widths D = 64, 128, 256
//
// Compares head-to-head against BOTH:
//   1) Scalar FP32 CSR SpMM baseline (`spmm_csr_scalar_fp32`)
//   2) Dense OpenBLAS FP32 4T (`cblas_sgemm` on materialized dense A [N x N] * X [N x D])
//
// Verifies exact numerical equivalence against exact FP64 CSR SpMM (`max_abs_err < 1e-5`,
// zero NaN/Inf) and writes `results/v49_spmm_4t.json`.

#include "../oracle/oracle_ref.hpp"
#include "../kernels/v49_avx2_spmm_gnn.hpp"

#include <algorithm>
#include <cblas.h>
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

namespace v49 = northstar::kernels::v49;
using namespace northstar::oracle;

struct Workload {
    std::string name;
    int N;
    int D;
    double target_sparsity;
    int warmup;
    int iters;
    int openblas_iters;
};

struct Row {
    std::string workload;
    std::string shape;
    std::string impl;
    int threads = 1;
    int N = 0;
    int D = 0;
    int64_t nnz = 0;
    double sparsity_pct = 0.0;
    double csr_mem_mb = 0.0;
    double dense_mem_mb = 0.0;
    double mem_compression_x = 0.0;
    double median_ms = 0.0;
    double scalar_ms = 0.0;
    double openblas_dense_ms = 0.0;
    double gflops = 0.0;
    double effective_dense_gflops = 0.0;
    double speedup_vs_scalar = 1.0;
    double speedup_vs_openblas_fp32 = 1.0;
    double max_abs_err = 0.0;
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

static bool self_test() {
    // Odd N=37, D=70 with explicit empty rows and non-aligned nnz
    const int N = 37;
    const int D = 70;
    v49::CsrMatrix A;
    A.num_rows = N;
    A.num_cols = N;
    A.row_ptr.resize(static_cast<size_t>(N) + 1, 0);

    std::mt19937 rng(49037);
    std::uniform_real_distribution<float> vdist(-0.5f, 0.5f);
    for (int i = 0; i < N; ++i) {
        A.row_ptr[static_cast<size_t>(i)] = static_cast<int32_t>(A.col_idx.size());
        // Make rows 0, 5, 19, 36 empty to test empty-row handling
        if (i == 0 || i == 5 || i == 19 || i == 36) continue;
        int deg = 1 + (i % 7);
        for (int j = 0; j < deg; ++j) {
            int c = (i * 5 + j * 3) % N;
            A.col_idx.push_back(c);
            A.values.push_back(vdist(rng));
        }
    }
    A.row_ptr[static_cast<size_t>(N)] = static_cast<int32_t>(A.col_idx.size());
    A.nnz = static_cast<int64_t>(A.col_idx.size());

    std::vector<float> X(static_cast<size_t>(N) * D);
    for (float& x : X) x = vdist(rng);

    std::vector<float> Y_ref(static_cast<size_t>(N) * D, -999.0f);
    std::vector<float> Y_got(static_cast<size_t>(N) * D, -999.0f);

    v49::spmm_csr_ref_fp64(A, D, X.data(), Y_ref.data());
    v49::spmm_csr_avx2_omp(A, D, X.data(), Y_got.data());

    auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) {
        std::cerr << "[SELF-TEST FAIL] N=37 D=70 err=" << vr.max_abs_err
                  << " nan_inf=" << vr.nan_or_inf_count << "\n";
        return false;
    }

    // Verify empty rows are exact 0.0f
    for (int er : {0, 5, 19, 36}) {
        for (int d = 0; d < D; ++d) {
            if (Y_got[static_cast<size_t>(er) * D + d] != 0.0f) {
                std::cerr << "[SELF-TEST FAIL] Empty row " << er << " not zeroed!\n";
                return false;
            }
        }
    }

    std::cout << "[SELF-TEST PASS] v49 CSR SpMM odd shape (N=37, D=70, empty rows, nnz="
              << A.nnz << ") max_abs_err=" << std::scientific << std::setprecision(2)
              << vr.max_abs_err << " < 1e-5.\n";
    return true;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v49_spmm_4t.json";
    const int threads = omp_get_max_threads();

    if (!self_test()) {
        return 1;
    }

    std::cout << "=== NorthStar-Kernel v49 AVX2+FMA+OpenMP CSR SpMM for GNNs (threads=" << threads << ") ===\n";

    const std::vector<Workload> workloads = {
        {"gnn_n2048_d64_s98",  2048,  64, 0.98, 3, 15, 5},
        {"gnn_n2048_d128_s99", 2048, 128, 0.99, 3, 15, 5},
        {"gnn_n4096_d128_s98", 4096, 128, 0.98, 2, 11, 3},
        {"gnn_n4096_d256_s99", 4096, 256, 0.99, 2, 11, 3},
        {"gnn_n8192_d128_s98", 8192, 128, 0.98, 2,  9, 3},
        {"gnn_n8192_d256_s99", 8192, 256, 0.99, 2,  9, 3},
    };

    std::vector<Row> rows;
    bool all_verified = true;
    double worst_err = 0.0;
    double peak_spmm_gflops = 0.0;
    double peak_effective_dense_gflops = 0.0;
    double max_sp_openblas = 0.0;
    double min_sp_openblas = 1e9;
    double max_sp_scalar = 0.0;
    double min_sp_scalar = 1e9;

    for (size_t idx = 0; idx < workloads.size(); ++idx) {
        const auto& w = workloads[idx];
        const auto A = v49::make_powerlaw_gnn_csr(w.N, w.target_sparsity, static_cast<uint32_t>(49100 + idx * 17));

        std::mt19937 rng(static_cast<uint32_t>(49200 + idx * 31));
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        std::vector<float> X(static_cast<size_t>(w.N) * static_cast<size_t>(w.D));
        for (float& x : X) x = xdist(rng);

        std::vector<float> Y_ref(static_cast<size_t>(w.N) * static_cast<size_t>(w.D), 0.0f);
        std::vector<float> Y_avx(static_cast<size_t>(w.N) * static_cast<size_t>(w.D), 0.0f);
        std::vector<float> Y_sca(static_cast<size_t>(w.N) * static_cast<size_t>(w.D), 0.0f);
        std::vector<float> Y_blas(static_cast<size_t>(w.N) * static_cast<size_t>(w.D), 0.0f);

        // Exact FP64 CSR SpMM reference
        v49::spmm_csr_ref_fp64(A, w.D, X.data(), Y_ref.data());

        // Run & verify v49 AVX2+FMA+OpenMP 4T
        v49::spmm_csr_avx2_omp(A, w.D, X.data(), Y_avx.data());
        auto vr = verify_arrays(Y_avx.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        const bool ok = (vr.nan_or_inf_count == 0) && (vr.max_abs_err < 1e-5);
        if (!ok) all_verified = false;
        worst_err = std::max(worst_err, vr.max_abs_err);

        // Benchmark v49 AVX2+FMA+OpenMP 4T
        const double avx_ms = benchmark_median_ms([&]() {
            v49::spmm_csr_avx2_omp(A, w.D, X.data(), Y_avx.data());
        }, w.warmup, w.iters);

        // Benchmark scalar CSR SpMM baseline
        const double sca_ms = benchmark_median_ms([&]() {
            v49::spmm_csr_scalar_fp32(A, w.D, X.data(), Y_sca.data());
        }, 1, std::max(3, w.iters / 2));

        // Materialize dense A [N x N] and benchmark Dense OpenBLAS FP32 4T
        std::vector<float> A_dense;
        v49::csr_to_dense_fp32(A, A_dense);
        const double blas_ms = benchmark_median_ms([&]() {
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                w.N, w.D, w.N,
                1.0f, A_dense.data(), w.N,
                X.data(), w.D,
                0.0f, Y_blas.data(), w.D
            );
        }, 1, w.openblas_iters);

        // Sanity check OpenBLAS dense agrees with FP64 sparse ref
        auto vr_blas = verify_arrays(Y_blas.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
        if (vr_blas.nan_or_inf_count != 0 || vr_blas.max_abs_err >= 1e-4) {
            std::cerr << "[WARN] OpenBLAS dense mismatch on " << w.name << ": " << vr_blas.max_abs_err << "\n";
        }

        const double sparse_flops = 2.0 * static_cast<double>(A.nnz) * static_cast<double>(w.D);
        const double dense_flops  = 2.0 * static_cast<double>(w.N) * static_cast<double>(w.N) * static_cast<double>(w.D);
        const double spmm_gflops = sparse_flops / (avx_ms * 1e6);
        const double eff_dense_gflops = dense_flops / (avx_ms * 1e6);
        const double sp_scalar = sca_ms / avx_ms;
        const double sp_blas = blas_ms / avx_ms;
        const double csr_mb = static_cast<double>(A.csr_bytes()) / (1024.0 * 1024.0);
        const double dense_mb = static_cast<double>(A.dense_fp32_bytes()) / (1024.0 * 1024.0);

        peak_spmm_gflops = std::max(peak_spmm_gflops, spmm_gflops);
        peak_effective_dense_gflops = std::max(peak_effective_dense_gflops, eff_dense_gflops);
        max_sp_openblas = std::max(max_sp_openblas, sp_blas);
        min_sp_openblas = std::min(min_sp_openblas, sp_blas);
        max_sp_scalar = std::max(max_sp_scalar, sp_scalar);
        min_sp_scalar = std::min(min_sp_scalar, sp_scalar);

        Row r;
        r.workload = w.name;
        r.shape = w.name;
        r.impl = "v49_avx2_spmm_gnn";
        r.threads = threads;
        r.N = w.N;
        r.D = w.D;
        r.nnz = A.nnz;
        r.sparsity_pct = A.sparsity() * 100.0;
        r.csr_mem_mb = csr_mb;
        r.dense_mem_mb = dense_mb;
        r.mem_compression_x = dense_mb / std::max(csr_mb, 1e-9);
        r.median_ms = avx_ms;
        r.scalar_ms = sca_ms;
        r.openblas_dense_ms = blas_ms;
        r.gflops = spmm_gflops;
        r.effective_dense_gflops = eff_dense_gflops;
        r.speedup_vs_scalar = sp_scalar;
        r.speedup_vs_openblas_fp32 = sp_blas;
        r.max_abs_err = vr.max_abs_err;
        r.nan_inf = vr.nan_or_inf_count;
        r.verified = ok;
        rows.push_back(r);

        std::cout << std::fixed
                  << "  " << std::setw(20) << std::left << w.name
                  << " | sp=" << std::setprecision(2) << r.sparsity_pct << "%"
                  << " | v49=" << std::setprecision(3) << r.median_ms << " ms ("
                  << std::setprecision(2) << r.gflops << " GF/s)"
                  << " | sca=" << std::setprecision(3) << r.scalar_ms << " ms ("
                  << std::setprecision(2) << r.speedup_vs_scalar << "x)"
                  << " | BLAS=" << std::setprecision(2) << r.openblas_dense_ms << " ms ("
                  << std::setprecision(2) << r.speedup_vs_openblas_fp32 << "x)"
                  << " | err=" << std::scientific << std::setprecision(2) << r.max_abs_err
                  << " | " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // Write JSON report
    std::ofstream ofs(out_json);
    if (!ofs) {
        std::cerr << "Failed to open " << out_json << " for writing.\n";
        return 1;
    }
    ofs << "{\n";
    ofs << "  \"schema_version\": \"1.0\",\n";
    ofs << "  \"milestone\": \"v49\",\n";
    ofs << "  \"track\": \"AVX2+FMA+OpenMP Sparse CSR x Dense Matrix Multiplication (SpMM) for GNNs\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    ofs << "  \"worst_max_abs_err\": " << std::scientific << std::setprecision(6) << worst_err << ",\n";
    ofs << "  \"summary\": {\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"peak_spmm_gflops\": " << peak_spmm_gflops << ",\n";
    ofs << "    \"peak_effective_dense_gflops\": " << peak_effective_dense_gflops << ",\n";
    ofs << "    \"max_speedup_vs_openblas_fp32\": " << max_sp_openblas << ",\n";
    ofs << "    \"min_speedup_vs_openblas_fp32\": " << min_sp_openblas << ",\n";
    ofs << "    \"max_speedup_vs_scalar\": " << max_sp_scalar << ",\n";
    ofs << "    \"min_speedup_vs_scalar\": " << min_sp_scalar << ",\n";
    ofs << "    \"workloads_verified\": " << rows.size() << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\n";
        ofs << "      \"workload\": \"" << r.workload << "\",\n";
        ofs << "      \"shape\": \"" << r.shape << "\",\n";
        ofs << "      \"impl\": \"" << r.impl << "\",\n";
        ofs << "      \"threads\": " << r.threads << ",\n";
        ofs << "      \"N\": " << r.N << ",\n";
        ofs << "      \"D\": " << r.D << ",\n";
        ofs << "      \"nnz\": " << r.nnz << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"sparsity_pct\": " << r.sparsity_pct << ",\n";
        ofs << "      \"csr_mem_mb\": " << r.csr_mem_mb << ",\n";
        ofs << "      \"dense_mem_mb\": " << r.dense_mem_mb << ",\n";
        ofs << "      \"mem_compression_x\": " << r.mem_compression_x << ",\n";
        ofs << "      \"median_ms\": " << r.median_ms << ",\n";
        ofs << "      \"scalar_ms\": " << r.scalar_ms << ",\n";
        ofs << "      \"openblas_dense_ms\": " << r.openblas_dense_ms << ",\n";
        ofs << "      \"gflops\": " << r.gflops << ",\n";
        ofs << "      \"effective_dense_gflops\": " << r.effective_dense_gflops << ",\n";
        ofs << "      \"speedup_vs_scalar\": " << r.speedup_vs_scalar << ",\n";
        ofs << "      \"speedup_vs_openblas_fp32\": " << r.speedup_vs_openblas_fp32 << ",\n";
        ofs << "      \"max_abs_err\": " << std::scientific << std::setprecision(6) << r.max_abs_err << ",\n";
        ofs << "      \"nan_inf\": " << r.nan_inf << ",\n";
        ofs << "      \"verified\": " << (r.verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "Wrote " << out_json << " (all_verified=" << (all_verified ? "true" : "false") << ")\n";
    return all_verified ? 0 : 1;
}
