#pragma once
// v21_tensor_parallel_ring:
// 4-Shard Megatron-LM Tensor-Parallel (TP=4) FFN + AVX2 Collective AllReduce Engine
//
// Collectives on P=4 shard buffers (`float* shards[4]`):
//   1) allreduce_naive_gather_bcast : Rank-0 single-threaded gather-sum + broadcast
//   2) allreduce_ring_avx2_omp      : 2*(P-1)-step Ring Reduce-Scatter + All-Gather (AVX2 + OMP)
//   3) allreduce_butterfly_avx2_omp : 2*log2(P)-step Recursive Halving-Doubling (Butterfly) AllReduce (AVX2 + OMP)
//
// Tensor-Parallel FFN (Llama-3-3B: D=3072, FFN=8192 sharded as 4 x 2048):
//   - Column-parallel W_gate [8192, 3072] -> 4 x [2048, 3072]
//   - Column-parallel W_up   [8192, 3072] -> 4 x [2048, 3072]
//   - Row-parallel    W_down [3072, 8192] -> 4 x [3072, 2048]
//   - ZERO communication during Gate, Up, SwiGLU, and Down-proj;
//     ONE single Butterfly AllReduce after W_down!
//   - Exact mode (`tp4_ffn_q8_exact_avx2`): FP32 activations x Q8_0 weights (exact math equivalence vs unsharded FP64).
//   - Fast mode  (`tp4_ffn_q4_fast_avx2`) : AVX2 direct nibble-unpack Q4_0 maddubs (L1-tiled 2x4 GEMM / 1x4 GEMV).

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_q4.hpp"
#include "v1_avx2_basic.hpp"
#include "v5_avx2_l2_dp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v21 {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::oracle::Q4Block;
using northstar::oracle::Q4_BLOCK_SIZE;
using northstar::kernels::v1::hsum256_ps;
using northstar::kernels::v1::load_i8x8_to_f32;
using northstar::kernels::v1::avx2_exp_ps;
using northstar::kernels::v5::unpack_q4_u8x32;
using northstar::kernels::v5::dot_f32_avx2;

// ============================================================================
// Low-level AVX2 vector add / copy primitives for collective AllReduce
// ============================================================================
inline void avx2_add_inplace(float* dst, const float* src, size_t len) {
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256 d0 = _mm256_loadu_ps(dst + i + 0);
        __m256 d1 = _mm256_loadu_ps(dst + i + 8);
        __m256 d2 = _mm256_loadu_ps(dst + i + 16);
        __m256 d3 = _mm256_loadu_ps(dst + i + 24);
        __m256 s0 = _mm256_loadu_ps(src + i + 0);
        __m256 s1 = _mm256_loadu_ps(src + i + 8);
        __m256 s2 = _mm256_loadu_ps(src + i + 16);
        __m256 s3 = _mm256_loadu_ps(src + i + 24);
        _mm256_storeu_ps(dst + i + 0,  _mm256_add_ps(d0, s0));
        _mm256_storeu_ps(dst + i + 8,  _mm256_add_ps(d1, s1));
        _mm256_storeu_ps(dst + i + 16, _mm256_add_ps(d2, s2));
        _mm256_storeu_ps(dst + i + 24, _mm256_add_ps(d3, s3));
    }
    for (; i + 8 <= len; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(d, s));
    }
    for (; i < len; ++i) {
        dst[i] += src[i];
    }
}

inline void avx2_copy(float* dst, const float* src, size_t len) {
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256 s0 = _mm256_loadu_ps(src + i + 0);
        __m256 s1 = _mm256_loadu_ps(src + i + 8);
        __m256 s2 = _mm256_loadu_ps(src + i + 16);
        __m256 s3 = _mm256_loadu_ps(src + i + 24);
        _mm256_storeu_ps(dst + i + 0,  s0);
        _mm256_storeu_ps(dst + i + 8,  s1);
        _mm256_storeu_ps(dst + i + 16, s2);
        _mm256_storeu_ps(dst + i + 24, s3);
    }
    for (; i + 8 <= len; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_loadu_ps(src + i));
    }
    for (; i < len; ++i) {
        dst[i] = src[i];
    }
}

// ============================================================================
// Collective 1: Naive Rank-0 Gather-Sum + Broadcast AllReduce
// ============================================================================
inline void allreduce_naive_gather_bcast(int P, size_t N, float* const* shards) {
    if (P <= 1 || N == 0) return;
    float* root = shards[0];
    for (int p = 1; p < P; ++p) {
        const float* sp = shards[p];
        for (size_t i = 0; i < N; ++i) {
            root[i] += sp[i];
        }
    }
    for (int p = 1; p < P; ++p) {
        std::memcpy(shards[p], root, N * sizeof(float));
    }
}

// ============================================================================
// Collective 2: 2*(P-1)-Step Ring Reduce-Scatter + All-Gather (AVX2 + OpenMP)
// ============================================================================
inline void allreduce_ring_avx2_in_region(int rank, int P, size_t N, float* const* shards) {
    if (P <= 1 || N == 0) return;
    const int src = (rank - 1 + P) % P;

    // Phase 1: Ring Reduce-Scatter (P - 1 steps)
    for (int step = 0; step < P - 1; ++step) {
        const int c = (rank - step - 1 + 2 * P) % P;
        const size_t start = (N * static_cast<size_t>(c)) / static_cast<size_t>(P);
        const size_t end   = (N * static_cast<size_t>(c + 1)) / static_cast<size_t>(P);
        avx2_add_inplace(shards[rank] + start, shards[src] + start, end - start);
        #pragma omp barrier
    }

    // Phase 2: Ring All-Gather (P - 1 steps)
    for (int step = 0; step < P - 1; ++step) {
        const int c = (rank - step + 2 * P) % P;
        const size_t start = (N * static_cast<size_t>(c)) / static_cast<size_t>(P);
        const size_t end   = (N * static_cast<size_t>(c + 1)) / static_cast<size_t>(P);
        avx2_copy(shards[rank] + start, shards[src] + start, end - start);
        #pragma omp barrier
    }
}

inline void allreduce_ring_avx2_omp(int P, size_t N, float* const* shards) {
    if (P <= 1 || N == 0) return;
    #pragma omp parallel num_threads(P)
    {
        const int rank = omp_get_thread_num();
        allreduce_ring_avx2_in_region(rank, P, N, shards);
    }
}

// ============================================================================
// Collective 3: log2(P)-Step Recursive Halving-Doubling (Butterfly) AllReduce
// ============================================================================
inline void allreduce_butterfly_avx2_in_region(int rank, int P, size_t N, float* const* shards) {
    if (P <= 1 || N == 0) return;
    if ((P & (P - 1)) != 0) {
        allreduce_ring_avx2_in_region(rank, P, N, shards);
        return;
    }

    int lo_chunk = 0;
    int hi_chunk = P;

    // Phase 1: Recursive Halving (Reduce-Scatter, log2(P) steps)
    for (int dist = P >> 1; dist >= 1; dist >>= 1) {
        const int peer = rank ^ dist;
        const int mid  = (lo_chunk + hi_chunk) >> 1;
        if ((rank & dist) == 0) {
            hi_chunk = mid;
        } else {
            lo_chunk = mid;
        }
        const size_t start = (N * static_cast<size_t>(lo_chunk)) / static_cast<size_t>(P);
        const size_t end   = (N * static_cast<size_t>(hi_chunk)) / static_cast<size_t>(P);
        avx2_add_inplace(shards[rank] + start, shards[peer] + start, end - start);
        #pragma omp barrier
    }

    // Phase 2: Recursive Doubling (All-Gather, log2(P) steps)
    for (int dist = 1; dist < P; dist <<= 1) {
        const int peer = rank ^ dist;
        int copy_lo = 0;
        int copy_hi = 0;
        if ((rank & dist) == 0) {
            copy_lo = hi_chunk;
            copy_hi = hi_chunk + dist;
            hi_chunk += dist;
        } else {
            copy_lo = lo_chunk - dist;
            copy_hi = lo_chunk;
            lo_chunk -= dist;
        }
        const size_t start = (N * static_cast<size_t>(copy_lo)) / static_cast<size_t>(P);
        const size_t end   = (N * static_cast<size_t>(copy_hi)) / static_cast<size_t>(P);
        avx2_copy(shards[rank] + start, shards[peer] + start, end - start);
        #pragma omp barrier
    }
}

inline void allreduce_butterfly_avx2_omp(int P, size_t N, float* const* shards) {
    if (P <= 1 || N == 0) return;
    #pragma omp parallel num_threads(P)
    {
        const int rank = omp_get_thread_num();
        allreduce_butterfly_avx2_in_region(rank, P, N, shards);
    }
}

// ============================================================================
// Megatron-LM TP=4 Weight Sharding Structures & Helpers
// ============================================================================
struct TP4FFNWeightsQ8 {
    int D = 0;
    int FFN = 0;
    int FFN_local = 0;
    std::vector<Q8Block> W_gate[4]; // Each [FFN_local, D/32] (column-parallel)
    std::vector<Q8Block> W_up[4];   // Each [FFN_local, D/32] (column-parallel)
    std::vector<Q8Block> W_down[4]; // Each [D, FFN_local/32] (row-parallel)
};

struct TP4FFNWeightsQ4 {
    int D = 0;
    int FFN = 0;
    int FFN_local = 0;
    std::vector<Q4Block> W_gate[4]; // Each [FFN_local, D/32] (column-parallel)
    std::vector<Q4Block> W_up[4];   // Each [FFN_local, D/32] (column-parallel)
    std::vector<Q4Block> W_down[4]; // Each [D, FFN_local/32] (row-parallel)
};

inline TP4FFNWeightsQ8 shard_ffn_weights_q8(
    int D, int FFN,
    const Q8Block* W_gate,
    const Q8Block* W_up,
    const Q8Block* W_down
) {
    TP4FFNWeightsQ8 out;
    out.D = D;
    out.FFN = FFN;
    out.FFN_local = FFN / 4;
    const int nb_d = D / Q8_BLOCK_SIZE;
    const int nb_ffn = FFN / Q8_BLOCK_SIZE;
    const int nb_ffn_local = out.FFN_local / Q8_BLOCK_SIZE;

    for (int r = 0; r < 4; ++r) {
        // Column-parallel sharding of W_gate and W_up
        const size_t shard_gu = static_cast<size_t>(out.FFN_local) * nb_d;
        out.W_gate[r].assign(W_gate + static_cast<size_t>(r) * shard_gu,
                             W_gate + static_cast<size_t>(r + 1) * shard_gu);
        out.W_up[r].assign(W_up + static_cast<size_t>(r) * shard_gu,
                           W_up + static_cast<size_t>(r + 1) * shard_gu);

        // Row-parallel sharding of W_down [D, FFN] -> [D, FFN_local]
        out.W_down[r].resize(static_cast<size_t>(D) * nb_ffn_local);
        for (int d = 0; d < D; ++d) {
            const Q8Block* src_row = W_down + static_cast<size_t>(d) * nb_ffn + static_cast<size_t>(r) * nb_ffn_local;
            Q8Block* dst_row = out.W_down[r].data() + static_cast<size_t>(d) * nb_ffn_local;
            std::memcpy(dst_row, src_row, static_cast<size_t>(nb_ffn_local) * sizeof(Q8Block));
        }
    }
    return out;
}

inline TP4FFNWeightsQ4 shard_ffn_weights_q4(
    int D, int FFN,
    const Q4Block* W_gate,
    const Q4Block* W_up,
    const Q4Block* W_down
) {
    TP4FFNWeightsQ4 out;
    out.D = D;
    out.FFN = FFN;
    out.FFN_local = FFN / 4;
    const int nb_d = D / Q4_BLOCK_SIZE;
    const int nb_ffn = FFN / Q4_BLOCK_SIZE;
    const int nb_ffn_local = out.FFN_local / Q4_BLOCK_SIZE;

    for (int r = 0; r < 4; ++r) {
        const size_t shard_gu = static_cast<size_t>(out.FFN_local) * nb_d;
        out.W_gate[r].assign(W_gate + static_cast<size_t>(r) * shard_gu,
                             W_gate + static_cast<size_t>(r + 1) * shard_gu);
        out.W_up[r].assign(W_up + static_cast<size_t>(r) * shard_gu,
                           W_up + static_cast<size_t>(r + 1) * shard_gu);

        out.W_down[r].resize(static_cast<size_t>(D) * nb_ffn_local);
        for (int d = 0; d < D; ++d) {
            const Q4Block* src_row = W_down + static_cast<size_t>(d) * nb_ffn + static_cast<size_t>(r) * nb_ffn_local;
            Q4Block* dst_row = out.W_down[r].data() + static_cast<size_t>(d) * nb_ffn_local;
            std::memcpy(dst_row, src_row, static_cast<size_t>(nb_ffn_local) * sizeof(Q4Block));
        }
    }
    return out;
}

// Reusable per-shard workspace (zero per-call heap allocations in steady state)
struct TP4Workspace {
    std::vector<float> gate[4];
    std::vector<float> up[4];
    std::vector<float> act[4];
    std::vector<float> y_partial[4];

    // Q4 fast-path quantized activation buffers
    std::vector<Q8Block> x_q8;
    std::vector<float>   x_bias;
    std::vector<Q8Block> act_q8[4];
    std::vector<float>   act_bias[4];

    void ensure(int M, int D, int FFN_local) {
        const size_t m_ffn = static_cast<size_t>(M) * FFN_local;
        const size_t m_d   = static_cast<size_t>(M) * D;
        const size_t m_nb_d   = static_cast<size_t>(M) * (D / Q8_BLOCK_SIZE);
        const size_t m_nb_ffn = static_cast<size_t>(M) * (FFN_local / Q8_BLOCK_SIZE);

        if (x_q8.size() < m_nb_d) {
            x_q8.resize(m_nb_d);
            x_bias.resize(m_nb_d);
        }
        for (int r = 0; r < 4; ++r) {
            if (gate[r].size() < m_ffn) {
                gate[r].resize(m_ffn);
                up[r].resize(m_ffn);
                act[r].resize(m_ffn);
            }
            if (y_partial[r].size() < m_d) {
                y_partial[r].resize(m_d);
            }
            if (act_q8[r].size() < m_nb_ffn) {
                act_q8[r].resize(m_nb_ffn);
                act_bias[r].resize(m_nb_ffn);
            }
        }
    }
};

// ============================================================================
// Single-thread per-shard AVX2 micro-kernels (called inside TP=4 parallel region)
// ============================================================================
inline void swiglu_avx2_st(size_t count, const float* gate, const float* up, float* out) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m256 g0 = _mm256_loadu_ps(gate + i + 0);
        __m256 g1 = _mm256_loadu_ps(gate + i + 8);
        __m256 u0 = _mm256_loadu_ps(up + i + 0);
        __m256 u1 = _mm256_loadu_ps(up + i + 8);
        __m256 d0 = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(g0, neg_zero)));
        __m256 d1 = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(g1, neg_zero)));
        _mm256_storeu_ps(out + i + 0, _mm256_mul_ps(_mm256_div_ps(g0, d0), u0));
        _mm256_storeu_ps(out + i + 8, _mm256_mul_ps(_mm256_div_ps(g1, d1), u1));
    }
    for (; i + 8 <= count; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 d = _mm256_add_ps(one, avx2_exp_ps(_mm256_xor_ps(g, neg_zero)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, d), u));
    }
    for (; i < count; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

// Single-thread exact FP32-activation x Q8_0-weight AVX2+FMA MatMul (v3 micro-kernel)
inline void q8_matmul_exact_st(
    int M, int N, int K,
    const float* X,
    const Q8Block* W_q8,
    float* Y
) {
    const int nb = K / Q8_BLOCK_SIZE;

    if (M == 1) {
        const int n_blocks = N / 4;
        for (int b_idx = 0; b_idx < n_blocks; ++b_idx) {
            const int n = b_idx * 4;
            const Q8Block* w0 = W_q8 + static_cast<size_t>(n + 0) * nb;
            const Q8Block* w1 = W_q8 + static_cast<size_t>(n + 1) * nb;
            const Q8Block* w2 = W_q8 + static_cast<size_t>(n + 2) * nb;
            const Q8Block* w3 = W_q8 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                if (b + 2 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 2]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 2]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 2]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 2]), _MM_HINT_T0);
                }
                const float* xb = X + b * Q8_BLOCK_SIZE;
                __m256 x0 = _mm256_loadu_ps(xb + 0);
                __m256 x1 = _mm256_loadu_ps(xb + 8);
                __m256 x2 = _mm256_loadu_ps(xb + 16);
                __m256 x3 = _mm256_loadu_ps(xb + 24);

                auto dot_block = [&](const Q8Block& blk, __m256& acc) {
                    const int8_t* q = blk.qs;
                    __m256 s = _mm256_mul_ps(x0, load_i8x8_to_f32(q + 0));
                    s = _mm256_fmadd_ps(x1, load_i8x8_to_f32(q + 8), s);
                    s = _mm256_fmadd_ps(x2, load_i8x8_to_f32(q + 16), s);
                    s = _mm256_fmadd_ps(x3, load_i8x8_to_f32(q + 24), s);
                    acc = _mm256_fmadd_ps(s, _mm256_set1_ps(blk.scale), acc);
                };

                dot_block(w0[b], acc0);
                dot_block(w1[b], acc1);
                dot_block(w2[b], acc2);
                dot_block(w3[b], acc3);
            }
            Y[n + 0] = hsum256_ps(acc0);
            Y[n + 1] = hsum256_ps(acc1);
            Y[n + 2] = hsum256_ps(acc2);
            Y[n + 3] = hsum256_ps(acc3);
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            northstar::kernels::v1::q8_matmul(1, 1, K, X, W_q8 + static_cast<size_t>(n) * nb, Y + n);
        }
        return;
    }

    // GEMM (M > 1): 4x2 register-blocked exact FP32 x Q8_0
    const int m_blocks = M / 4;
    const int n_blocks = N / 2;
    for (int mb = 0; mb < m_blocks; ++mb) {
        const int m = mb * 4;
        const float* xr0 = X + static_cast<size_t>(m + 0) * K;
        const float* xr1 = X + static_cast<size_t>(m + 1) * K;
        const float* xr2 = X + static_cast<size_t>(m + 2) * K;
        const float* xr3 = X + static_cast<size_t>(m + 3) * K;

        for (int nb_i = 0; nb_i < n_blocks; ++nb_i) {
            const int n = nb_i * 2;
            const Q8Block* wa = W_q8 + static_cast<size_t>(n + 0) * nb;
            const Q8Block* wb = W_q8 + static_cast<size_t>(n + 1) * nb;

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                const int off = b * Q8_BLOCK_SIZE;
                const __m256 sa = _mm256_set1_ps(wa[b].scale);
                const __m256 sb = _mm256_set1_ps(wb[b].scale);

                __m256 b00 = _mm256_setzero_ps(), b01 = _mm256_setzero_ps();
                __m256 b10 = _mm256_setzero_ps(), b11 = _mm256_setzero_ps();
                __m256 b20 = _mm256_setzero_ps(), b21 = _mm256_setzero_ps();
                __m256 b30 = _mm256_setzero_ps(), b31 = _mm256_setzero_ps();

                for (int sub = 0; sub < 32; sub += 8) {
                    __m256 wva = load_i8x8_to_f32(wa[b].qs + sub);
                    __m256 wvb = load_i8x8_to_f32(wb[b].qs + sub);

                    __m256 xv0 = _mm256_loadu_ps(xr0 + off + sub);
                    __m256 xv1 = _mm256_loadu_ps(xr1 + off + sub);
                    __m256 xv2 = _mm256_loadu_ps(xr2 + off + sub);
                    __m256 xv3 = _mm256_loadu_ps(xr3 + off + sub);

                    b00 = _mm256_fmadd_ps(xv0, wva, b00);
                    b01 = _mm256_fmadd_ps(xv0, wvb, b01);
                    b10 = _mm256_fmadd_ps(xv1, wva, b10);
                    b11 = _mm256_fmadd_ps(xv1, wvb, b11);
                    b20 = _mm256_fmadd_ps(xv2, wva, b20);
                    b21 = _mm256_fmadd_ps(xv2, wvb, b21);
                    b30 = _mm256_fmadd_ps(xv3, wva, b30);
                    b31 = _mm256_fmadd_ps(xv3, wvb, b31);
                }

                c00 = _mm256_fmadd_ps(b00, sa, c00);
                c01 = _mm256_fmadd_ps(b01, sb, c01);
                c10 = _mm256_fmadd_ps(b10, sa, c10);
                c11 = _mm256_fmadd_ps(b11, sb, c11);
                c20 = _mm256_fmadd_ps(b20, sa, c20);
                c21 = _mm256_fmadd_ps(b21, sb, c21);
                c30 = _mm256_fmadd_ps(b30, sa, c30);
                c31 = _mm256_fmadd_ps(b31, sb, c31);
            }

            Y[static_cast<size_t>(m + 0) * N + n + 0] = hsum256_ps(c00);
            Y[static_cast<size_t>(m + 0) * N + n + 1] = hsum256_ps(c01);
            Y[static_cast<size_t>(m + 1) * N + n + 0] = hsum256_ps(c10);
            Y[static_cast<size_t>(m + 1) * N + n + 1] = hsum256_ps(c11);
            Y[static_cast<size_t>(m + 2) * N + n + 0] = hsum256_ps(c20);
            Y[static_cast<size_t>(m + 2) * N + n + 1] = hsum256_ps(c21);
            Y[static_cast<size_t>(m + 3) * N + n + 0] = hsum256_ps(c30);
            Y[static_cast<size_t>(m + 3) * N + n + 1] = hsum256_ps(c31);
        }
        for (int n = n_blocks * 2; n < N; ++n) {
            northstar::kernels::v1::q8_matmul(
                4, 1, K, X + static_cast<size_t>(m) * K,
                W_q8 + static_cast<size_t>(n) * nb, Y + static_cast<size_t>(m) * N + n);
        }
    }
    if (m_blocks * 4 < M) {
        northstar::kernels::v1::q8_matmul(
            M - m_blocks * 4, N, K,
            X + static_cast<size_t>(m_blocks * 4) * K, W_q8,
            Y + static_cast<size_t>(m_blocks * 4) * N
        );
    }
}

// Single-thread activation quantizer for Q4_0 fast path (quantizes rows [m_start, m_end))
inline void quantize_rows_q8_bias_st(
    int m_start, int m_end, int K,
    const float* X,
    Q8Block* X_q8,
    float* X_bias
) {
    const int nb = K / Q8_BLOCK_SIZE;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8  = _mm256_set1_epi8(1);

    for (int m = m_start; m < m_end; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        Q8Block* dst_row = X_q8 + static_cast<size_t>(m) * nb;
        float* bias_row = X_bias + static_cast<size_t>(m) * nb;

        for (int b = 0; b < nb; ++b) {
            const float* xb = x_row + b * Q8_BLOCK_SIZE;
            __m256 x0 = _mm256_loadu_ps(xb + 0);
            __m256 x1 = _mm256_loadu_ps(xb + 8);
            __m256 x2 = _mm256_loadu_ps(xb + 16);
            __m256 x3 = _mm256_loadu_ps(xb + 24);

            __m256 mx = _mm256_max_ps(
                _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask)),
                _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask)));
            __m128 hi = _mm256_extractf128_ps(mx, 1);
            __m128 lo = _mm256_castps256_ps128(mx);
            __m128 m4 = _mm_max_ps(lo, hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float amax = _mm_cvtss_f32(m4);

            const float scale = amax / 127.0f;
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dst_row[b].scale = scale;

            const __m256 v_inv = _mm256_set1_ps(inv_scale);
            __m256i iv0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
            __m256i iv1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, v_inv));
            __m256i iv2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, v_inv));
            __m256i iv3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, v_inv));

            __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(iv0), _mm256_extracti128_si256(iv0, 1));
            __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(iv1), _mm256_extracti128_si256(iv1, 1));
            __m128i p16_2 = _mm_packs_epi32(_mm256_castsi256_si128(iv2), _mm256_extracti128_si256(iv2, 1));
            __m128i p16_3 = _mm_packs_epi32(_mm256_castsi256_si128(iv3), _mm256_extracti128_si256(iv3, 1));

            __m128i p8_lo = _mm_packs_epi16(p16_0, p16_1);
            __m128i p8_hi = _mm_packs_epi16(p16_2, p16_3);
            __m256i qv = _mm256_set_m128i(p8_hi, p8_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row[b].qs), qv);

            __m256i s16 = _mm256_maddubs_epi16(ones8, qv);
            __m256i s32 = _mm256_madd_epi16(s16, ones16);
            __m128i sh  = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
            sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(1, 0, 3, 2)));
            sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(2, 3, 0, 1)));
            bias_row[b] = 8.0f * scale * static_cast<float>(_mm_cvtsi128_si32(sh));
        }
    }
}

// Single-thread v5-style L1-tiled Q4_0 nibble-unpack maddubs MatMul
inline void q4_matmul_dp_st(
    int M, int N, int K,
    const Q8Block* X_q8,
    const float* X_bias,
    const Q4Block* W_q4,
    float* Y
) {
    const int nb = K / Q4_BLOCK_SIZE;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    if (M == 1) {
        const int n_blocks = N / 4;
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
            const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
            const Q4Block* w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
            const Q4Block* w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

            for (int b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 4]), _MM_HINT_T0);
                }
                const float xs = X_q8[b].scale;
                const float xb = X_bias[b];
                __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(X_q8[b].qs));

                auto acc_row = [&](const Q4Block& wb, __m256& acc, float& bias_acc) {
                    __m256i uw = unpack_q4_u8x32(wb.qs, mask0f);
                    __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx), ones);
                    const float ws = wb.scale;
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xs * ws), acc);
                    bias_acc += xb * ws;
                };
                acc_row(w0[b], acc0, b0);
                acc_row(w1[b], acc1, b1);
                acc_row(w2[b], acc2, b2);
                acc_row(w3[b], acc3, b3);
            }
            Y[n + 0] = hsum256_ps(acc0) - b0;
            Y[n + 1] = hsum256_ps(acc1) - b1;
            Y[n + 2] = hsum256_ps(acc2) - b2;
            Y[n + 3] = hsum256_ps(acc3) - b3;
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            const Q4Block* w0 = W_q4 + static_cast<size_t>(n) * nb;
            __m256 acc = _mm256_setzero_ps();
            float bias_acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(X_q8[b].qs));
                __m256i uw = unpack_q4_u8x32(w0[b].qs, mask0f);
                __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx), ones);
                const float ws = w0[b].scale;
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(X_q8[b].scale * ws), acc);
                bias_acc += X_bias[b] * ws;
            }
            Y[n] = hsum256_ps(acc) - bias_acc;
        }
        return;
    }

    // GEMM (M > 1): L1-tiled 2x4 single-pass nibble-unpack micro-kernel
    constexpr int BK = 64;
    std::vector<float> y_tile(static_cast<size_t>(M) * 4);
    alignas(32) float ws0_buf[BK], ws1_buf[BK], ws2_buf[BK], ws3_buf[BK];
    alignas(32) uint8_t uw_buf[4][BK][32];

    int n = 0;
    for (; n + 3 < N; n += 4) {
        const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
        const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
        const Q4Block* w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
        const Q4Block* w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

        std::fill(y_tile.begin(), y_tile.end(), 0.0f);

        for (int kb = 0; kb < nb; kb += BK) {
            const int k_end = std::min(kb + BK, nb);
            const int len = k_end - kb;

            for (int i = 0; i < len; ++i) {
                ws0_buf[i] = w0[kb + i].scale;
                ws1_buf[i] = w1[kb + i].scale;
                ws2_buf[i] = w2[kb + i].scale;
                ws3_buf[i] = w3[kb + i].scale;
                _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[0][i]), unpack_q4_u8x32(w0[kb + i].qs, mask0f));
                _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[1][i]), unpack_q4_u8x32(w1[kb + i].qs, mask0f));
                _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[2][i]), unpack_q4_u8x32(w2[kb + i].qs, mask0f));
                _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf[3][i]), unpack_q4_u8x32(w3[kb + i].qs, mask0f));
            }

            int m = 0;
            for (; m + 1 < M; m += 2) {
                const Q8Block* x0 = X_q8 + static_cast<size_t>(m + 0) * nb + kb;
                const Q8Block* x1 = X_q8 + static_cast<size_t>(m + 1) * nb + kb;

                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

                for (int i = 0; i < len; ++i) {
                    const float xs0 = x0[i].scale;
                    const float xs1 = x1[i].scale;
                    __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                    __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].qs));

                    auto acc_col = [&](const uint8_t* uw_ptr, float ws, __m256& a0, __m256& a1) {
                        __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(uw_ptr));
                        __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx0), ones);
                        __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx1), ones);
                        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(xs1 * ws), a1);
                    };

                    acc_col(uw_buf[0][i], ws0_buf[i], c00, c10);
                    acc_col(uw_buf[1][i], ws1_buf[i], c01, c11);
                    acc_col(uw_buf[2][i], ws2_buf[i], c02, c12);
                    acc_col(uw_buf[3][i], ws3_buf[i], c03, c13);
                }

                const float* xb0 = X_bias + static_cast<size_t>(m + 0) * nb + kb;
                const float* xb1 = X_bias + static_cast<size_t>(m + 1) * nb + kb;
                y_tile[static_cast<size_t>(m + 0) * 4 + 0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws0_buf, len);
                y_tile[static_cast<size_t>(m + 0) * 4 + 1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws1_buf, len);
                y_tile[static_cast<size_t>(m + 0) * 4 + 2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws2_buf, len);
                y_tile[static_cast<size_t>(m + 0) * 4 + 3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws3_buf, len);
                y_tile[static_cast<size_t>(m + 1) * 4 + 0] += hsum256_ps(c10) - dot_f32_avx2(xb1, ws0_buf, len);
                y_tile[static_cast<size_t>(m + 1) * 4 + 1] += hsum256_ps(c11) - dot_f32_avx2(xb1, ws1_buf, len);
                y_tile[static_cast<size_t>(m + 1) * 4 + 2] += hsum256_ps(c12) - dot_f32_avx2(xb1, ws2_buf, len);
                y_tile[static_cast<size_t>(m + 1) * 4 + 3] += hsum256_ps(c13) - dot_f32_avx2(xb1, ws3_buf, len);
            }
            for (; m < M; ++m) {
                const Q8Block* x0 = X_q8 + static_cast<size_t>(m) * nb + kb;
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                for (int i = 0; i < len; ++i) {
                    const float xs0 = x0[i].scale;
                    __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                    auto acc_1 = [&](const uint8_t* uw_ptr, float ws, __m256& a0) {
                        __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(uw_ptr));
                        __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx0), ones);
                        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs0 * ws), a0);
                    };
                    acc_1(uw_buf[0][i], ws0_buf[i], c00);
                    acc_1(uw_buf[1][i], ws1_buf[i], c01);
                    acc_1(uw_buf[2][i], ws2_buf[i], c02);
                    acc_1(uw_buf[3][i], ws3_buf[i], c03);
                }
                const float* xb0 = X_bias + static_cast<size_t>(m) * nb + kb;
                y_tile[static_cast<size_t>(m) * 4 + 0] += hsum256_ps(c00) - dot_f32_avx2(xb0, ws0_buf, len);
                y_tile[static_cast<size_t>(m) * 4 + 1] += hsum256_ps(c01) - dot_f32_avx2(xb0, ws1_buf, len);
                y_tile[static_cast<size_t>(m) * 4 + 2] += hsum256_ps(c02) - dot_f32_avx2(xb0, ws2_buf, len);
                y_tile[static_cast<size_t>(m) * 4 + 3] += hsum256_ps(c03) - dot_f32_avx2(xb0, ws3_buf, len);
            }
        }

        for (int m = 0; m < M; ++m) {
            float* y_dst = Y + static_cast<size_t>(m) * N + n;
            y_dst[0] = y_tile[static_cast<size_t>(m) * 4 + 0];
            y_dst[1] = y_tile[static_cast<size_t>(m) * 4 + 1];
            y_dst[2] = y_tile[static_cast<size_t>(m) * 4 + 2];
            y_dst[3] = y_tile[static_cast<size_t>(m) * 4 + 3];
        }
    }
    for (; n < N; ++n) {
        const Q4Block* w0 = W_q4 + static_cast<size_t>(n) * nb;
        for (int m = 0; m < M; ++m) {
            const Q8Block* x0 = X_q8 + static_cast<size_t>(m) * nb;
            const float* xb0 = X_bias + static_cast<size_t>(m) * nb;
            __m256 acc = _mm256_setzero_ps();
            float bias_acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs));
                __m256i uw = unpack_q4_u8x32(w0[b].qs, mask0f);
                __m256i d = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, vx), ones);
                const float ws = w0[b].scale;
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(x0[b].scale * ws), acc);
                bias_acc += xb0[b] * ws;
            }
            Y[static_cast<size_t>(m) * N + n] = hsum256_ps(acc) - bias_acc;
        }
    }
}

// Direct AVX2 Q4_0 nibble-to-FP32 unpacker (32 signed weights in [-8..7])
inline void unpack_q4_f32x32(
    const uint8_t* qs,
    __m128i mask0f_128,
    __m256i eight32,
    __m256& w0, __m256& w1, __m256& w2, __m256& w3
) {
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    __m128i lo_u8 = _mm_and_si128(packed, mask0f_128);
    __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f_128);
    w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_u8), eight32));
    w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_u8, 8)), eight32));
    w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_u8), eight32));
    w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_u8, 8)), eight32));
}

// Single-thread exact-FP32-activation x Q4_0-weight AVX2+FMA MatMul
// Avoids re-quantizing heavy-tailed SwiGLU activations before W_down.
inline void q4_matmul_fp32act_st(
    int M, int N, int K,
    const float* X,
    const Q4Block* W_q4,
    float* Y
) {
    const int nb = K / Q4_BLOCK_SIZE;
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i eight32    = _mm256_set1_epi32(8);

    if (M == 1) {
        const int n_blocks = N / 4;
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
            const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;
            const Q4Block* w2 = W_q4 + static_cast<size_t>(n + 2) * nb;
            const Q4Block* w3 = W_q4 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 4]), _MM_HINT_T0);
                }
                const float* xb = X + b * Q4_BLOCK_SIZE;
                __m256 x0 = _mm256_loadu_ps(xb + 0);
                __m256 x1 = _mm256_loadu_ps(xb + 8);
                __m256 x2 = _mm256_loadu_ps(xb + 16);
                __m256 x3 = _mm256_loadu_ps(xb + 24);

                auto dot_q4 = [&](const Q4Block& blk, __m256& acc) {
                    __m256 q0, q1, q2, q3;
                    unpack_q4_f32x32(blk.qs, mask0f_128, eight32, q0, q1, q2, q3);
                    __m256 s = _mm256_mul_ps(x0, q0);
                    s = _mm256_fmadd_ps(x1, q1, s);
                    s = _mm256_fmadd_ps(x2, q2, s);
                    s = _mm256_fmadd_ps(x3, q3, s);
                    acc = _mm256_fmadd_ps(s, _mm256_set1_ps(blk.scale), acc);
                };
                dot_q4(w0[b], acc0);
                dot_q4(w1[b], acc1);
                dot_q4(w2[b], acc2);
                dot_q4(w3[b], acc3);
            }
            Y[n + 0] = hsum256_ps(acc0);
            Y[n + 1] = hsum256_ps(acc1);
            Y[n + 2] = hsum256_ps(acc2);
            Y[n + 3] = hsum256_ps(acc3);
        }
        for (int n = n_blocks * 4; n < N; ++n) {
            const Q4Block* w0 = W_q4 + static_cast<size_t>(n) * nb;
            __m256 acc = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const float* xb = X + b * Q4_BLOCK_SIZE;
                __m256 q0, q1, q2, q3;
                unpack_q4_f32x32(w0[b].qs, mask0f_128, eight32, q0, q1, q2, q3);
                __m256 s = _mm256_mul_ps(_mm256_loadu_ps(xb + 0), q0);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 8), q1, s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 16), q2, s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 24), q3, s);
                acc = _mm256_fmadd_ps(s, _mm256_set1_ps(w0[b].scale), acc);
            }
            Y[n] = hsum256_ps(acc);
        }
        return;
    }

    // GEMM (M > 1): 4x2 register-blocked exact FP32 x Q4_0
    const int m_blocks = M / 4;
    const int n_blocks = N / 2;
    for (int mb = 0; mb < m_blocks; ++mb) {
        const int m = mb * 4;
        const float* xr0 = X + static_cast<size_t>(m + 0) * K;
        const float* xr1 = X + static_cast<size_t>(m + 1) * K;
        const float* xr2 = X + static_cast<size_t>(m + 2) * K;
        const float* xr3 = X + static_cast<size_t>(m + 3) * K;

        for (int nb_i = 0; nb_i < n_blocks; ++nb_i) {
            const int n = nb_i * 2;
            const Q4Block* wa = W_q4 + static_cast<size_t>(n + 0) * nb;
            const Q4Block* wb = W_q4 + static_cast<size_t>(n + 1) * nb;

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                const int off = b * Q4_BLOCK_SIZE;
                const __m256 sa = _mm256_set1_ps(wa[b].scale);
                const __m256 sb = _mm256_set1_ps(wb[b].scale);
                __m256 qa[4], qb[4];
                unpack_q4_f32x32(wa[b].qs, mask0f_128, eight32, qa[0], qa[1], qa[2], qa[3]);
                unpack_q4_f32x32(wb[b].qs, mask0f_128, eight32, qb[0], qb[1], qb[2], qb[3]);

                __m256 b00 = _mm256_setzero_ps(), b01 = _mm256_setzero_ps();
                __m256 b10 = _mm256_setzero_ps(), b11 = _mm256_setzero_ps();
                __m256 b20 = _mm256_setzero_ps(), b21 = _mm256_setzero_ps();
                __m256 b30 = _mm256_setzero_ps(), b31 = _mm256_setzero_ps();

                for (int sub = 0; sub < 4; ++sub) {
                    const int s_off = off + sub * 8;
                    __m256 xv0 = _mm256_loadu_ps(xr0 + s_off);
                    __m256 xv1 = _mm256_loadu_ps(xr1 + s_off);
                    __m256 xv2 = _mm256_loadu_ps(xr2 + s_off);
                    __m256 xv3 = _mm256_loadu_ps(xr3 + s_off);

                    b00 = _mm256_fmadd_ps(xv0, qa[sub], b00);
                    b01 = _mm256_fmadd_ps(xv0, qb[sub], b01);
                    b10 = _mm256_fmadd_ps(xv1, qa[sub], b10);
                    b11 = _mm256_fmadd_ps(xv1, qb[sub], b11);
                    b20 = _mm256_fmadd_ps(xv2, qa[sub], b20);
                    b21 = _mm256_fmadd_ps(xv2, qb[sub], b21);
                    b30 = _mm256_fmadd_ps(xv3, qa[sub], b30);
                    b31 = _mm256_fmadd_ps(xv3, qb[sub], b31);
                }

                c00 = _mm256_fmadd_ps(b00, sa, c00);
                c01 = _mm256_fmadd_ps(b01, sb, c01);
                c10 = _mm256_fmadd_ps(b10, sa, c10);
                c11 = _mm256_fmadd_ps(b11, sb, c11);
                c20 = _mm256_fmadd_ps(b20, sa, c20);
                c21 = _mm256_fmadd_ps(b21, sb, c21);
                c30 = _mm256_fmadd_ps(b30, sa, c30);
                c31 = _mm256_fmadd_ps(b31, sb, c31);
            }

            Y[static_cast<size_t>(m + 0) * N + n + 0] = hsum256_ps(c00);
            Y[static_cast<size_t>(m + 0) * N + n + 1] = hsum256_ps(c01);
            Y[static_cast<size_t>(m + 1) * N + n + 0] = hsum256_ps(c10);
            Y[static_cast<size_t>(m + 1) * N + n + 1] = hsum256_ps(c11);
            Y[static_cast<size_t>(m + 2) * N + n + 0] = hsum256_ps(c20);
            Y[static_cast<size_t>(m + 2) * N + n + 1] = hsum256_ps(c21);
            Y[static_cast<size_t>(m + 3) * N + n + 0] = hsum256_ps(c30);
            Y[static_cast<size_t>(m + 3) * N + n + 1] = hsum256_ps(c31);
        }
    }
    for (int m = m_blocks * 4; m < M; ++m) {
        q4_matmul_fp32act_st(1, N, K, X + static_cast<size_t>(m) * K, W_q4, Y + static_cast<size_t>(m) * N);
    }
}

// ============================================================================
// TP=4 Megatron-LM FFN — Exact Q8_0 Mode (FP32 activations, 1 Butterfly AllReduce)
// ============================================================================
inline void tp4_ffn_q8_exact_avx2(
    int M,
    const float* X,
    const TP4FFNWeightsQ8& w,
    float* Y_out,
    TP4Workspace& ws
) {
    const int D = w.D;
    const int FFN_local = w.FFN_local;
    const size_t out_len = static_cast<size_t>(M) * D;
    ws.ensure(M, D, FFN_local);

    float* y_ptrs[4] = {
        ws.y_partial[0].data(),
        ws.y_partial[1].data(),
        ws.y_partial[2].data(),
        ws.y_partial[3].data()
    };

    #pragma omp parallel num_threads(4)
    {
        const int r = omp_get_thread_num();

        // 1) Column-parallel Gate & Up + local SwiGLU (ZERO cross-rank communication)
        q8_matmul_exact_st(M, FFN_local, D, X, w.W_gate[r].data(), ws.gate[r].data());
        q8_matmul_exact_st(M, FFN_local, D, X, w.W_up[r].data(),   ws.up[r].data());
        swiglu_avx2_st(static_cast<size_t>(M) * FFN_local, ws.gate[r].data(), ws.up[r].data(), ws.act[r].data());

        // 2) Row-parallel Down projection -> local partial sum Y_partial[r] (ZERO communication)
        q8_matmul_exact_st(M, D, FFN_local, ws.act[r].data(), w.W_down[r].data(), y_ptrs[r]);

        // 3) Synchronize & execute ONE single Butterfly AllReduce across all 4 shards
        #pragma omp barrier
        allreduce_butterfly_avx2_in_region(r, 4, out_len, y_ptrs);

        // 4) Parallel copy of fully-reduced output into Y_out
        const size_t start = (out_len * static_cast<size_t>(r)) / 4;
        const size_t end   = (out_len * static_cast<size_t>(r + 1)) / 4;
        avx2_copy(Y_out + start, y_ptrs[r] + start, end - start);
    }
}

// ============================================================================
// TP=4 Megatron-LM FFN — Fast Q4_0 Mode (AVX2 maddubs + FP32-act Down, 1 Butterfly AllReduce)
// ============================================================================
inline void tp4_ffn_q4_fast_avx2(
    int M,
    const float* X,
    const TP4FFNWeightsQ4& w,
    float* Y_out,
    TP4Workspace& ws
) {
    const int D = w.D;
    const int FFN_local = w.FFN_local;
    const size_t out_len = static_cast<size_t>(M) * D;
    ws.ensure(M, D, FFN_local);

    float* y_ptrs[4] = {
        ws.y_partial[0].data(),
        ws.y_partial[1].data(),
        ws.y_partial[2].data(),
        ws.y_partial[3].data()
    };

    #pragma omp parallel num_threads(4)
    {
        const int r = omp_get_thread_num();

        // Cooperative quantization of shared input X[M, D] across 4 threads
        const int m0 = (M * r) / 4;
        const int m1 = (M * (r + 1)) / 4;
        if (m0 < m1) {
            quantize_rows_q8_bias_st(m0, m1, D, X, ws.x_q8.data(), ws.x_bias.data());
        }
        #pragma omp barrier

        // 1) Column-parallel Gate & Up (AVX2 Q4_0 maddubs) + local SwiGLU (ZERO cross-rank communication)
        q4_matmul_dp_st(M, FFN_local, D, ws.x_q8.data(), ws.x_bias.data(), w.W_gate[r].data(), ws.gate[r].data());
        q4_matmul_dp_st(M, FFN_local, D, ws.x_q8.data(), ws.x_bias.data(), w.W_up[r].data(),   ws.up[r].data());
        swiglu_avx2_st(static_cast<size_t>(M) * FFN_local, ws.gate[r].data(), ws.up[r].data(), ws.act[r].data());

        // 2) Row-parallel Down projection using FP32 SwiGLU activations x Q4_0 weights (ZERO communication)
        q4_matmul_fp32act_st(M, D, FFN_local, ws.act[r].data(), w.W_down[r].data(), y_ptrs[r]);

        // 3) Synchronize & execute ONE single Butterfly AllReduce across all 4 shards
        #pragma omp barrier
        allreduce_butterfly_avx2_in_region(r, 4, out_len, y_ptrs);

        // 4) Parallel copy of fully-reduced output into Y_out
        const size_t start = (out_len * static_cast<size_t>(r)) / 4;
        const size_t end   = (out_len * static_cast<size_t>(r + 1)) / 4;
        avx2_copy(Y_out + start, y_ptrs[r] + start, end - start);
    }
}

} // namespace northstar::kernels::v21
