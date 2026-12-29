#pragma once
// NorthStar-Kernel v49 — AVX2+FMA+OpenMP Sparse CSR x Dense Matrix Multiplication (SpMM) for GNNs
//
// Computes Y [M x D] = A_sparse [M x K] * X_dense [K x D]
// where A_sparse is in Compressed Sparse Row (CSR) format (typically 95%–99% sparse
// power-law / Graph Neural Network adjacency matrices) and X_dense is row-major FP32.
//
// Key optimizations:
//   - 4x/8x-unrolled AVX2 FMA row-accumulation (`_mm256_fmadd_ps`) keeping output
//     feature tiles in YMM registers across the entire CSR neighbor list (zero
//     intermediate Y loads/stores).
//   - Software L1/L2 prefetching (`_mm_prefetch`) of upcoming neighbor feature rows
//     to hide irregular graph gather latency.
//   - NNZ-balanced prefix-sum row partitioning (`std::lower_bound` on `row_ptr`)
//     paired with OpenMP `schedule(dynamic, 1)` for skew-resistant 4T load balancing
//     on power-law / hub-heavy GNN graphs.
//   - Exact tail handling for arbitrary odd M, K, D (non-multiples of 8/32),
//     empty rows (`row_ptr[i] == row_ptr[i+1]`), and zero-NNZ matrices.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <random>
#include <vector>

namespace northstar::kernels::v49 {

struct CsrMatrix {
    int num_rows = 0;
    int num_cols = 0;
    int64_t nnz = 0;
    std::vector<int32_t> row_ptr; // length num_rows + 1
    std::vector<int32_t> col_idx; // length nnz
    std::vector<float> values;    // length nnz

    double sparsity() const {
        const double total = static_cast<double>(num_rows) * static_cast<double>(num_cols);
        if (total <= 0.0) return 1.0;
        return 1.0 - (static_cast<double>(nnz) / total);
    }

    size_t csr_bytes() const {
        return row_ptr.size() * sizeof(int32_t)
             + col_idx.size() * sizeof(int32_t)
             + values.size() * sizeof(float);
    }

    size_t dense_fp32_bytes() const {
        return static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols) * sizeof(float);
    }
};

// Deterministic power-law / GNN graph generator in CSR format.
// Produces a realistic heavy-tailed degree distribution (hub nodes + sparse tail)
// matching target_sparsity (e.g., 0.98 or 0.99) with GCN-normalized edge weights
// (row-normalized 1/sqrt(deg_i * deg_j) style) so feature norms stay well-conditioned.
inline CsrMatrix make_powerlaw_gnn_csr(int N, double target_sparsity, uint32_t seed) {
    CsrMatrix A;
    A.num_rows = N;
    A.num_cols = N;
    A.row_ptr.resize(static_cast<size_t>(N) + 1, 0);
    if (N <= 0) return A;

    std::mt19937 rng(seed);
    const double density = std::clamp(1.0 - target_sparsity, 0.0, 1.0);
    const double mean_deg = std::max(1.0, density * static_cast<double>(N));

    // Power-law weights w_i ~ (rank + 2)^(-0.65), shuffled across rows
    std::vector<double> raw_w(static_cast<size_t>(N));
    double w_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        raw_w[static_cast<size_t>(i)] = std::pow(static_cast<double>(i + 2), -0.65);
        w_sum += raw_w[static_cast<size_t>(i)];
    }
    std::shuffle(raw_w.begin(), raw_w.end(), rng);

    const double target_total_nnz = mean_deg * static_cast<double>(N);
    std::vector<int32_t> deg(static_cast<size_t>(N), 0);
    int64_t total_nnz = 0;
    for (int i = 0; i < N; ++i) {
        int d = static_cast<int>(std::llround((raw_w[static_cast<size_t>(i)] / w_sum) * target_total_nnz));
        d = std::clamp(d, 0, N);
        deg[static_cast<size_t>(i)] = d;
        total_nnz += d;
    }

    A.nnz = total_nnz;
    A.col_idx.resize(static_cast<size_t>(total_nnz));
    A.values.resize(static_cast<size_t>(total_nnz));

    std::uniform_real_distribution<float> val_dist(0.5f, 1.5f);
    std::vector<int32_t> cols;
    std::vector<uint8_t> used(static_cast<size_t>(N), 0);

    int64_t offset = 0;
    for (int i = 0; i < N; ++i) {
        A.row_ptr[static_cast<size_t>(i)] = static_cast<int32_t>(offset);
        const int d = deg[static_cast<size_t>(i)];
        if (d == 0) continue;

        cols.clear();
        cols.reserve(static_cast<size_t>(d));

        // Always include self-loop when d >= 1 (standard GCN A_hat = A + I)
        cols.push_back(i);
        used[static_cast<size_t>(i)] = 1;

        // Sample distinct neighbor columns with slight locality + hub bias
        while (static_cast<int>(cols.size()) < d) {
            int c = static_cast<int>(rng() % static_cast<uint32_t>(N));
            if (!used[static_cast<size_t>(c)]) {
                used[static_cast<size_t>(c)] = 1;
                cols.push_back(c);
            }
        }
        std::sort(cols.begin(), cols.end());

        const float inv_deg = 1.0f / static_cast<float>(d);
        for (int j = 0; j < d; ++j) {
            const int32_t c = cols[static_cast<size_t>(j)];
            used[static_cast<size_t>(c)] = 0;
            A.col_idx[static_cast<size_t>(offset + j)] = c;
            A.values[static_cast<size_t>(offset + j)] = val_dist(rng) * inv_deg;
        }
        offset += d;
    }
    A.row_ptr[static_cast<size_t>(N)] = static_cast<int32_t>(offset);
    return A;
}

inline void csr_to_dense_fp32(const CsrMatrix& A, std::vector<float>& dense) {
    dense.assign(static_cast<size_t>(A.num_rows) * static_cast<size_t>(A.num_cols), 0.0f);
    for (int i = 0; i < A.num_rows; ++i) {
        const int32_t start = A.row_ptr[static_cast<size_t>(i)];
        const int32_t end = A.row_ptr[static_cast<size_t>(i) + 1];
        float* row = dense.data() + static_cast<size_t>(i) * static_cast<size_t>(A.num_cols);
        for (int32_t p = start; p < end; ++p) {
            row[A.col_idx[static_cast<size_t>(p)]] = A.values[static_cast<size_t>(p)];
        }
    }
}

// Exact FP64 CSR SpMM Reference Oracle: Y [M x D] = A [M x K] * X [K x D]
inline void spmm_csr_ref_fp64(
    const CsrMatrix& A,
    int D,
    const float* X,
    float* Y
) {
    const int M = A.num_rows;
    if (M <= 0 || D <= 0) return;

    std::vector<double> acc(static_cast<size_t>(D), 0.0);
    for (int i = 0; i < M; ++i) {
        const int32_t start = A.row_ptr[static_cast<size_t>(i)];
        const int32_t end = A.row_ptr[static_cast<size_t>(i) + 1];
        float* y_row = Y + static_cast<size_t>(i) * static_cast<size_t>(D);
        if (start == end) {
            std::memset(y_row, 0, static_cast<size_t>(D) * sizeof(float));
            continue;
        }
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int32_t p = start; p < end; ++p) {
            const double a_val = static_cast<double>(A.values[static_cast<size_t>(p)]);
            const float* x_row = X + static_cast<size_t>(A.col_idx[static_cast<size_t>(p)]) * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) {
                acc[static_cast<size_t>(d)] += a_val * static_cast<double>(x_row[d]);
            }
        }
        for (int d = 0; d < D; ++d) {
            y_row[d] = static_cast<float>(acc[static_cast<size_t>(d)]);
        }
    }
}

// Clean Scalar FP32 CSR SpMM Baseline (single-threaded, no intrinsics)
inline void spmm_csr_scalar_fp32(
    const CsrMatrix& A,
    int D,
    const float* X,
    float* Y
) {
    const int M = A.num_rows;
    if (M <= 0 || D <= 0) return;

    for (int i = 0; i < M; ++i) {
        const int32_t start = A.row_ptr[static_cast<size_t>(i)];
        const int32_t end = A.row_ptr[static_cast<size_t>(i) + 1];
        float* y_row = Y + static_cast<size_t>(i) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) y_row[d] = 0.0f;
        for (int32_t p = start; p < end; ++p) {
            const float a_val = A.values[static_cast<size_t>(p)];
            const float* x_row = X + static_cast<size_t>(A.col_idx[static_cast<size_t>(p)]) * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) {
                y_row[d] += a_val * x_row[d];
            }
        }
    }
}

// Inner single-row AVX2+FMA CSR SpMM kernel with register-resident 8x/4x unrolled
// `_mm256_fmadd_ps` accumulation and neighbor prefetching.
inline void spmm_csr_row_avx2(
    int32_t start,
    int32_t end,
    const int32_t* __restrict__ col_idx,
    const float* __restrict__ values,
    int D,
    const float* __restrict__ X,
    float* __restrict__ y_row
) {
    if (start >= end) {
        std::memset(y_row, 0, static_cast<size_t>(D) * sizeof(float));
        return;
    }

    const size_t Ds = static_cast<size_t>(D);
    int d = 0;

    // 8x-unrolled AVX2 FMA (64 floats = 8 YMM accumulators kept in registers across p)
    // Halves CSR index/value streaming traffic for D = 64, 128, 256.
    for (; d + 64 <= D; d += 64) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps();
        __m256 acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps();
        __m256 acc7 = _mm256_setzero_ps();

        for (int32_t p = start; p < end; ++p) {
            if (p + 2 < end) {
                const float* xp = X + static_cast<size_t>(col_idx[p + 2]) * Ds + d;
                _mm_prefetch(reinterpret_cast<const char*>(xp), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(xp + 16), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(xp + 32), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(xp + 48), _MM_HINT_T0);
            }
            const __m256 a_val = _mm256_set1_ps(values[p]);
            const float* x_ptr = X + static_cast<size_t>(col_idx[p]) * Ds + d;

            acc0 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 0),  acc0);
            acc1 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 8),  acc1);
            acc2 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 16), acc2);
            acc3 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 24), acc3);
            acc4 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 32), acc4);
            acc5 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 40), acc5);
            acc6 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 48), acc6);
            acc7 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 56), acc7);
        }

        _mm256_storeu_ps(y_row + d + 0,  acc0);
        _mm256_storeu_ps(y_row + d + 8,  acc1);
        _mm256_storeu_ps(y_row + d + 16, acc2);
        _mm256_storeu_ps(y_row + d + 24, acc3);
        _mm256_storeu_ps(y_row + d + 32, acc4);
        _mm256_storeu_ps(y_row + d + 40, acc5);
        _mm256_storeu_ps(y_row + d + 48, acc6);
        _mm256_storeu_ps(y_row + d + 56, acc7);
    }

    // 4x-unrolled AVX2 FMA (32 floats = 4 YMM accumulators)
    for (; d + 32 <= D; d += 32) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (int32_t p = start; p < end; ++p) {
            if (p + 2 < end) {
                const float* xp = X + static_cast<size_t>(col_idx[p + 2]) * Ds + d;
                _mm_prefetch(reinterpret_cast<const char*>(xp), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(xp + 16), _MM_HINT_T0);
            }
            const __m256 a_val = _mm256_set1_ps(values[p]);
            const float* x_ptr = X + static_cast<size_t>(col_idx[p]) * Ds + d;

            acc0 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 0),  acc0);
            acc1 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 8),  acc1);
            acc2 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 16), acc2);
            acc3 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr + 24), acc3);
        }

        _mm256_storeu_ps(y_row + d + 0,  acc0);
        _mm256_storeu_ps(y_row + d + 8,  acc1);
        _mm256_storeu_ps(y_row + d + 16, acc2);
        _mm256_storeu_ps(y_row + d + 24, acc3);
    }

    // 1x AVX2 FMA (8 floats)
    for (; d + 8 <= D; d += 8) {
        __m256 acc0 = _mm256_setzero_ps();
        for (int32_t p = start; p < end; ++p) {
            const __m256 a_val = _mm256_set1_ps(values[p]);
            const float* x_ptr = X + static_cast<size_t>(col_idx[p]) * Ds + d;
            acc0 = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(x_ptr), acc0);
        }
        _mm256_storeu_ps(y_row + d, acc0);
    }

    // Scalar tail for D % 8 != 0 (zero OOB reads)
    if (d < D) {
        for (int t = d; t < D; ++t) y_row[t] = 0.0f;
        for (int32_t p = start; p < end; ++p) {
            const float a_val = values[p];
            const float* x_ptr = X + static_cast<size_t>(col_idx[p]) * Ds;
            for (int t = d; t < D; ++t) {
                y_row[t] = std::fmaf(a_val, x_ptr[t], y_row[t]);
            }
        }
    }
}

// Vectorized AVX2+FMA+OpenMP 4T Load-Balanced CSR SpMM
inline void spmm_csr_avx2_omp(
    const CsrMatrix& A,
    int D,
    const float* X,
    float* Y
) {
    const int M = A.num_rows;
    if (M <= 0 || D <= 0) return;

    const int32_t* row_ptr = A.row_ptr.data();
    const int32_t* col_idx = A.col_idx.data();
    const float* values = A.values.data();
    const int32_t total_nnz = row_ptr[M];

    if (total_nnz == 0) {
        std::memset(Y, 0, static_cast<size_t>(M) * static_cast<size_t>(D) * sizeof(float));
        return;
    }

    // NNZ-balanced prefix-sum row partitioning into fine buckets for power-law GNN skew
    const int max_threads = std::max(1, omp_get_max_threads());
    const int num_buckets = std::min(M, max_threads * 16);
    std::vector<int> bucket_bounds(static_cast<size_t>(num_buckets) + 1, 0);
    bucket_bounds[0] = 0;
    bucket_bounds[static_cast<size_t>(num_buckets)] = M;

    for (int b = 1; b < num_buckets; ++b) {
        const int32_t target = static_cast<int32_t>(
            (static_cast<int64_t>(total_nnz) * static_cast<int64_t>(b)) / static_cast<int64_t>(num_buckets)
        );
        const int32_t* it = std::lower_bound(row_ptr, row_ptr + M + 1, target);
        int r = static_cast<int>(it - row_ptr);
        if (r < bucket_bounds[static_cast<size_t>(b - 1)]) {
            r = bucket_bounds[static_cast<size_t>(b - 1)];
        }
        if (r > M) r = M;
        bucket_bounds[static_cast<size_t>(b)] = r;
    }

    const size_t Ds = static_cast<size_t>(D);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < num_buckets; ++b) {
        const int r0 = bucket_bounds[static_cast<size_t>(b)];
        const int r1 = bucket_bounds[static_cast<size_t>(b + 1)];
        for (int i = r0; i < r1; ++i) {
            spmm_csr_row_avx2(
                row_ptr[i], row_ptr[i + 1],
                col_idx, values,
                D, X,
                Y + static_cast<size_t>(i) * Ds
            );
        }
    }
}

} // namespace northstar::kernels::v49
