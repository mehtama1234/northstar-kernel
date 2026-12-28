#pragma once
// v10_speculative_engine:
// Speculative Decode Verification Engine for 4-core AVX2+FMA x86_64 CPUs.
//
// Proves how multi-token draft verification (gamma = 4 and gamma = 8 tokens in
// a single causal batch forward pass) breaks the M=1 memory-bandwidth decode wall:
//   1) 4-layer Llama-3-3B-width Transformer stack (D=3072, FFN=8192, 24H/8KV/128D)
//      using Q4_0 weights (v5::q4_matmul_avx2_dp), v6::rope_avx2_omp,
//      v6::flash_gqa_attn_avx2_omp with causal multi-token KV verification over
//      kv_len = 1024 + gamma, and AVX2+OpenMP RMSNorm & SwiGLU.
//   2) Exact Leviathan et al. (2023) speculative rejection sampling
//      (speculative_verify_step) with deterministic RNG:
//      - Greedy (temperature == 0): bit-identical / exact token agreement with
//        sequential M=1 target decoding.
//      - Stochastic (temperature > 0): exact target distribution preservation
//        via residual sampling p_res(x) = norm(max(0, p(x) - q(x))).

#include "../oracle/oracle_q4.hpp"
#include "v5_avx2_l2_dp.hpp"
#include "v6_flash_attn_rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <random>
#include <vector>

namespace northstar::kernels::v10 {

using northstar::oracle::Q4Block;
using northstar::oracle::Q4_BLOCK_SIZE;
using northstar::oracle::pack_q4_block;

// ============================================================================
// Model Configuration & Layer Storage
// ============================================================================

struct Llama3Config {
    int hidden_dim        = 3072;
    int ffn_dim           = 8192;
    int num_heads         = 24;
    int num_kv_heads      = 8;
    int head_dim          = 128;
    int num_layers        = 4;
    int full_model_layers = 28;
    float rms_eps         = 1e-5f;
    float rope_theta      = 500000.0f;

    int kv_dim() const { return num_kv_heads * head_dim; }
};

struct Q4TransformerLayer {
    std::vector<Q4Block> Wq;    // [D, D]
    std::vector<Q4Block> Wk;    // [KVD, D]
    std::vector<Q4Block> Wv;    // [KVD, D]
    std::vector<Q4Block> Wo;    // [D, D]
    std::vector<Q4Block> Wgate; // [FFN, D]
    std::vector<Q4Block> Wup;   // [FFN, D]
    std::vector<Q4Block> Wdown; // [D, FFN]
    std::vector<float> norm1_w; // [D]
    std::vector<float> norm2_w; // [D]
};

// Head-major KV cache: [num_kv_heads, max_seq_len, head_dim]
struct LayerKVCache {
    int num_kv_heads = 0;
    int head_dim     = 0;
    int max_seq_len  = 0;
    std::vector<float> K;
    std::vector<float> V;

    void allocate(int kvh, int max_seq, int hd) {
        num_kv_heads = kvh;
        max_seq_len  = max_seq;
        head_dim     = hd;
        const size_t total = static_cast<size_t>(kvh) * max_seq * hd;
        K.assign(total, 0.0f);
        V.assign(total, 0.0f);
    }

    // Write M new tokens (in HND layout [KVH, M, HD]) at positions [pos_offset .. pos_offset + M - 1].
    void write_tokens_hnd(int pos_offset, int M, const float* K_hnd, const float* V_hnd) {
        const size_t copy_bytes = static_cast<size_t>(M) * head_dim * sizeof(float);
        for (int h = 0; h < num_kv_heads; ++h) {
            const float* ks = K_hnd + static_cast<size_t>(h) * M * head_dim;
            const float* vs = V_hnd + static_cast<size_t>(h) * M * head_dim;
            float* kd = K.data() + (static_cast<size_t>(h) * max_seq_len + pos_offset) * head_dim;
            float* vd = V.data() + (static_cast<size_t>(h) * max_seq_len + pos_offset) * head_dim;
            std::memcpy(kd, ks, copy_bytes);
            std::memcpy(vd, vs, copy_bytes);
        }
    }

    // Pack [KVH, seq_kv, HD] into contiguous view buffers when seq_kv != max_seq_len.
    void pack_view(int seq_kv, float* K_view, float* V_view) const {
        const size_t copy_bytes = static_cast<size_t>(seq_kv) * head_dim * sizeof(float);
        for (int h = 0; h < num_kv_heads; ++h) {
            const float* ks = K.data() + static_cast<size_t>(h) * max_seq_len * head_dim;
            const float* vs = V.data() + static_cast<size_t>(h) * max_seq_len * head_dim;
            float* kd = K_view + static_cast<size_t>(h) * seq_kv * head_dim;
            float* vd = V_view + static_cast<size_t>(h) * seq_kv * head_dim;
            std::memcpy(kd, ks, copy_bytes);
            std::memcpy(vd, vs, copy_bytes);
        }
    }
};

struct SpeculativeWorkspace {
    std::vector<float> h_norm;
    std::vector<float> Q_nhd, K_nhd, V_nhd;
    std::vector<float> Q_hnd, K_hnd, V_hnd;
    std::vector<float> K_view, V_view;
    std::vector<float> attn_hnd, attn_nhd;
    std::vector<float> o_proj;
    std::vector<float> gate, up, ffn_act, down;

    void allocate(const Llama3Config& cfg, int max_M, int max_seq_len) {
        const size_t D   = static_cast<size_t>(cfg.hidden_dim);
        const size_t KVD = static_cast<size_t>(cfg.kv_dim());
        const size_t FFN = static_cast<size_t>(cfg.ffn_dim);
        const size_t M   = static_cast<size_t>(max_M);
        h_norm.resize(M * D);
        Q_nhd.resize(M * D);
        K_nhd.resize(M * KVD);
        V_nhd.resize(M * KVD);
        Q_hnd.resize(M * D);
        K_hnd.resize(M * KVD);
        V_hnd.resize(M * KVD);
        K_view.resize(static_cast<size_t>(max_seq_len) * KVD);
        V_view.resize(static_cast<size_t>(max_seq_len) * KVD);
        attn_hnd.resize(M * D);
        attn_nhd.resize(M * D);
        o_proj.resize(M * D);
        gate.resize(M * FFN);
        up.resize(M * FFN);
        ffn_act.resize(M * FFN);
        down.resize(M * D);
    }
};

// ============================================================================
// AVX2 + OpenMP Auxiliary Kernels (RMSNorm, SwiGLU, Residual, Layout Transpose)
// ============================================================================

inline void rmsnorm_avx2_omp(int M, int D, const float* X, const float* W, float* Out, float eps = 1e-5f) {
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* orow = Out + static_cast<size_t>(m) * D;
        __m256 ss = _mm256_setzero_ps();
        int d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 v = _mm256_loadu_ps(xr + d);
            ss = _mm256_fmadd_ps(v, v, ss);
        }
        float s = northstar::kernels::v1::hsum256_ps(ss);
        for (; d < D; ++d) s += xr[d] * xr[d];
        float inv = 1.0f / std::sqrt(s / static_cast<float>(D) + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        for (d = 0; d + 8 <= D; d += 8) {
            _mm256_storeu_ps(orow + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv), _mm256_loadu_ps(W + d)));
        }
        for (; d < D; ++d) orow[d] = xr[d] * inv * W[d];
    }
}

inline void swiglu_avx2_omp(int M, int FFN, const float* Gate, const float* Up, float* Out) {
    const size_t total = static_cast<size_t>(M) * FFN;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    #pragma omp parallel for schedule(static) if(total >= 16384)
    for (size_t i = 0; i < total; i += 8) {
        __m256 g = _mm256_loadu_ps(Gate + i);
        __m256 u = _mm256_loadu_ps(Up + i);
        __m256 denom = _mm256_add_ps(one, northstar::kernels::v1::avx2_exp_ps(_mm256_xor_ps(g, neg_zero)));
        _mm256_storeu_ps(Out + i, _mm256_mul_ps(_mm256_div_ps(g, denom), u));
    }
}

inline void add_residual_avx2_omp(size_t n, float* a, const float* b) {
    #pragma omp parallel for schedule(static) if(n >= 16384)
    for (size_t i = 0; i < n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
}

// Convert token-major [M, H, HD] -> head-major [H, M, HD]
inline void transpose_nhd_to_hnd(int M, int num_heads, int head_dim, const float* src, float* dst) {
    if (M == 1) {
        std::memcpy(dst, src, static_cast<size_t>(num_heads) * head_dim * sizeof(float));
        return;
    }
    const size_t hd_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < num_heads; ++h) {
            const float* s = src + (static_cast<size_t>(m) * num_heads + h) * head_dim;
            float* d       = dst + (static_cast<size_t>(h) * M + m) * head_dim;
            std::memcpy(d, s, hd_bytes);
        }
    }
}

// Convert head-major [H, M, HD] -> token-major [M, H, HD]
inline void transpose_hnd_to_nhd(int M, int num_heads, int head_dim, const float* src, float* dst) {
    if (M == 1) {
        std::memcpy(dst, src, static_cast<size_t>(num_heads) * head_dim * sizeof(float));
        return;
    }
    const size_t hd_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < num_heads; ++h) {
            const float* s = src + (static_cast<size_t>(h) * M + m) * head_dim;
            float* d       = dst + (static_cast<size_t>(m) * num_heads + h) * head_dim;
            std::memcpy(d, s, hd_bytes);
        }
    }
}

// ============================================================================
// 4-Layer Llama-3-3B-Width Q4_0 Speculative Transformer Stack
// ============================================================================

class SpeculativeTransformerStack {
public:
    Llama3Config cfg;
    std::vector<Q4TransformerLayer> layers;

    void init_synthetic_weights(const Llama3Config& config, uint32_t seed = 2026) {
        cfg = config;
        layers.resize(static_cast<size_t>(cfg.num_layers));
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist_s(0.01f, 0.03f);
        std::uniform_int_distribution<int> dist_i4(-8, 7);

        auto make_q4 = [&](int N, int K) {
            std::vector<Q4Block> w(static_cast<size_t>(N) * (K / Q4_BLOCK_SIZE));
            for (auto& b : w) {
                int8_t q[32];
                for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(dist_i4(rng));
                b = pack_q4_block(dist_s(rng), q);
            }
            return w;
        };

        const int D   = cfg.hidden_dim;
        const int KVD = cfg.kv_dim();
        const int FFN = cfg.ffn_dim;

        for (int l = 0; l < cfg.num_layers; ++l) {
            auto& ly = layers[static_cast<size_t>(l)];
            ly.Wq    = make_q4(D, D);
            ly.Wk    = make_q4(KVD, D);
            ly.Wv    = make_q4(KVD, D);
            ly.Wo    = make_q4(D, D);
            ly.Wgate = make_q4(FFN, D);
            ly.Wup   = make_q4(FFN, D);
            ly.Wdown = make_q4(D, FFN);
            ly.norm1_w.assign(static_cast<size_t>(D), 1.0f);
            ly.norm2_w.assign(static_cast<size_t>(D), 1.0f);
        }
    }

    size_t total_weight_bytes() const {
        size_t total = 0;
        for (const auto& ly : layers) {
            total += (ly.Wq.size() + ly.Wk.size() + ly.Wv.size() + ly.Wo.size() +
                      ly.Wgate.size() + ly.Wup.size() + ly.Wdown.size()) * sizeof(Q4Block);
            total += (ly.norm1_w.size() + ly.norm2_w.size()) * sizeof(float);
        }
        return total;
    }

    // Allocate and pre-populate KV caches with synthetic prefix of length `kv_prefix`.
    void init_kv_caches(std::vector<LayerKVCache>& caches, int max_seq_len, int kv_prefix, uint32_t seed = 777) const {
        caches.resize(static_cast<size_t>(cfg.num_layers));
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        for (int l = 0; l < cfg.num_layers; ++l) {
            caches[static_cast<size_t>(l)].allocate(cfg.num_kv_heads, max_seq_len, cfg.head_dim);
            for (int h = 0; h < cfg.num_kv_heads; ++h) {
                float* kh = caches[static_cast<size_t>(l)].K.data() + static_cast<size_t>(h) * max_seq_len * cfg.head_dim;
                float* vh = caches[static_cast<size_t>(l)].V.data() + static_cast<size_t>(h) * max_seq_len * cfg.head_dim;
                const size_t n = static_cast<size_t>(kv_prefix) * cfg.head_dim;
                for (size_t i = 0; i < n; ++i) {
                    kh[i] = dist(rng);
                    vh[i] = dist(rng);
                }
            }
        }
    }

// ============================================================================
// Register-Resident Small-Batch Q4_0 Verification MatMul (M = 4, 8)
// Built directly on v5::quantize_x_q8_v5, v5::unpack_q4_u8x32, v5::dot_f32_avx2,
// and delegating M == 1 (or general M) to v5::q4_matmul_avx2_dp.
// Eliminates L1 uw_buf store/reload and per-call heap allocations for M = 4, 8.
// ============================================================================

static inline void q4_matmul_spec_verify_avx2(
    int M, int N, int K,
    const float* X,
    const Q4Block* W_q4,
    float* Y
) {
    if (M != 4 && M != 8) {
        northstar::kernels::v5::q4_matmul_avx2_dp(M, N, K, X, W_q4, Y);
        return;
    }

    const int nb = K / Q4_BLOCK_SIZE;
    static std::vector<northstar::oracle::Q8Block> X_q8;
    static std::vector<northstar::oracle::Q8Block> X_q8_bm; // block-major [nb, M] for sequential L1 streaming
    static std::vector<float> X_bias;
    const size_t x_need = static_cast<size_t>(M) * nb;
    if (X_q8.size() < x_need) {
        X_q8.resize(x_need);
        X_q8_bm.resize(x_need);
        X_bias.resize(x_need);
    }
    northstar::kernels::v5::quantize_x_q8_v5<true>(M, K, X, X_q8.data(), X_bias.data());

    // Transpose X_q8 [M, nb] -> block-major [nb, M] (only ~14-73 KB, L1/L2 hot)
    for (int b = 0; b < nb; ++b) {
        for (int m = 0; m < M; ++m) {
            X_q8_bm[static_cast<size_t>(b) * M + m] = X_q8[static_cast<size_t>(m) * nb + b];
        }
    }

    if (M == 4) {
        // 2x4 register-blocked single-pass kernel:
        // 8 YMM accumulators + uw0 + uw1 + vx + ones + mask0f = 13 YMM regs (zero spills!).
        const int n_pairs = N / 2;
        #pragma omp parallel for schedule(static)
        for (int np = 0; np < n_pairs; ++np) {
            const int n = np * 2;
            const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
            const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;

            alignas(32) float ws0[512], ws1[512];
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
            const __m256i ones   = _mm256_set1_epi16(1);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);

            for (int b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 4]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 4]), _MM_HINT_T0);
                }
                const auto* xb = X_q8_bm.data() + static_cast<size_t>(b) * 4;
                const float s0 = w0[b].scale;
                const float s1 = w1[b].scale;
                ws0[b] = s0;
                ws1[b] = s1;

                __m256i uw0 = northstar::kernels::v5::unpack_q4_u8x32(w0[b].qs, mask0f);
                __m256i uw1 = northstar::kernels::v5::unpack_q4_u8x32(w1[b].qs, mask0f);
                auto acc_pair = [&](int m, __m256& a0, __m256& a1) {
                    __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[m].qs));
                    const float xs = xb[m].scale;
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(uw0, vx), ones)), _mm256_set1_ps(xs * s0), a0);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(uw1, vx), ones)), _mm256_set1_ps(xs * s1), a1);
                };
                acc_pair(0, c00, c10);
                acc_pair(1, c01, c11);
                acc_pair(2, c02, c12);
                acc_pair(3, c03, c13);
            }

            const float* b0 = X_bias.data() + static_cast<size_t>(0) * nb;
            const float* b1 = X_bias.data() + static_cast<size_t>(1) * nb;
            const float* b2 = X_bias.data() + static_cast<size_t>(2) * nb;
            const float* b3 = X_bias.data() + static_cast<size_t>(3) * nb;

            Y[static_cast<size_t>(0) * N + n + 0] = northstar::kernels::v1::hsum256_ps(c00) - northstar::kernels::v5::dot_f32_avx2(b0, ws0, nb);
            Y[static_cast<size_t>(1) * N + n + 0] = northstar::kernels::v1::hsum256_ps(c01) - northstar::kernels::v5::dot_f32_avx2(b1, ws0, nb);
            Y[static_cast<size_t>(2) * N + n + 0] = northstar::kernels::v1::hsum256_ps(c02) - northstar::kernels::v5::dot_f32_avx2(b2, ws0, nb);
            Y[static_cast<size_t>(3) * N + n + 0] = northstar::kernels::v1::hsum256_ps(c03) - northstar::kernels::v5::dot_f32_avx2(b3, ws0, nb);

            Y[static_cast<size_t>(0) * N + n + 1] = northstar::kernels::v1::hsum256_ps(c10) - northstar::kernels::v5::dot_f32_avx2(b0, ws1, nb);
            Y[static_cast<size_t>(1) * N + n + 1] = northstar::kernels::v1::hsum256_ps(c11) - northstar::kernels::v5::dot_f32_avx2(b1, ws1, nb);
            Y[static_cast<size_t>(2) * N + n + 1] = northstar::kernels::v1::hsum256_ps(c12) - northstar::kernels::v5::dot_f32_avx2(b2, ws1, nb);
            Y[static_cast<size_t>(3) * N + n + 1] = northstar::kernels::v1::hsum256_ps(c13) - northstar::kernels::v5::dot_f32_avx2(b3, ws1, nb);
        }
        return;
    }

    // M == 8: K-tiled (BK=64) 2x4 register-blocked passes over m_grp in {0, 1}.
    // Each K-tile holds 2x64 Q4 blocks (2.5 KB) + 4x64 Q8 blocks (9.2 KB) = 11.7 KB
    // -> 100% L1d resident, zero DRAM re-reads for tokens 4..7, zero register spills!
    constexpr int BK = 64;
    const int n_pairs = N / 2;
    #pragma omp parallel for schedule(static)
    for (int np = 0; np < n_pairs; ++np) {
        const int n = np * 2;
        const Q4Block* w0 = W_q4 + static_cast<size_t>(n + 0) * nb;
        const Q4Block* w1 = W_q4 + static_cast<size_t>(n + 1) * nb;

        alignas(32) float ws0[512], ws1[512];
        float y_acc[2][8] = {{0.0f}};
        const __m256i ones   = _mm256_set1_epi16(1);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);

        for (int b = 0; b < nb; ++b) {
            ws0[b] = w0[b].scale;
            ws1[b] = w1[b].scale;
        }

        for (int kb = 0; kb < nb; kb += BK) {
            const int k_end = std::min(kb + BK, nb);
            for (int mg = 0; mg < 2; ++mg) {
                const int m_off = mg * 4;
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

                for (int b = kb; b < k_end; ++b) {
                    if (mg == 0 && b + 4 < k_end) {
                        _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 4]), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 4]), _MM_HINT_T0);
                    }
                    const auto* xb = X_q8_bm.data() + static_cast<size_t>(b) * 8 + m_off;
                    const float s0 = ws0[b];
                    const float s1 = ws1[b];
                    __m256i uw0 = northstar::kernels::v5::unpack_q4_u8x32(w0[b].qs, mask0f);
                    __m256i uw1 = northstar::kernels::v5::unpack_q4_u8x32(w1[b].qs, mask0f);
                    auto acc_pair = [&](int m, __m256& a0, __m256& a1) {
                        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[m].qs));
                        const float xs = xb[m].scale;
                        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(uw0, vx), ones)), _mm256_set1_ps(xs * s0), a0);
                        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(uw1, vx), ones)), _mm256_set1_ps(xs * s1), a1);
                    };
                    acc_pair(0, c00, c10);
                    acc_pair(1, c01, c11);
                    acc_pair(2, c02, c12);
                    acc_pair(3, c03, c13);
                }

                y_acc[0][m_off + 0] += northstar::kernels::v1::hsum256_ps(c00);
                y_acc[0][m_off + 1] += northstar::kernels::v1::hsum256_ps(c01);
                y_acc[0][m_off + 2] += northstar::kernels::v1::hsum256_ps(c02);
                y_acc[0][m_off + 3] += northstar::kernels::v1::hsum256_ps(c03);
                y_acc[1][m_off + 0] += northstar::kernels::v1::hsum256_ps(c10);
                y_acc[1][m_off + 1] += northstar::kernels::v1::hsum256_ps(c11);
                y_acc[1][m_off + 2] += northstar::kernels::v1::hsum256_ps(c12);
                y_acc[1][m_off + 3] += northstar::kernels::v1::hsum256_ps(c13);
            }
        }

        for (int m = 0; m < 8; ++m) {
            const float* bm = X_bias.data() + static_cast<size_t>(m) * nb;
            Y[static_cast<size_t>(m) * N + n + 0] = y_acc[0][m] - northstar::kernels::v5::dot_f32_avx2(bm, ws0, nb);
            Y[static_cast<size_t>(m) * N + n + 1] = y_acc[1][m] - northstar::kernels::v5::dot_f32_avx2(bm, ws1, nb);
        }
    }
}

    // Forward M tokens (M=1 autoregressive decode, or M=gamma speculative verification batch)
    // starting at KV position `kv_prefix`, attending causally over `seq_kv = kv_prefix + M`.
    void forward_stack(
        int M,
        int kv_prefix,
        const float* X_in,
        float* X_out,
        std::vector<LayerKVCache>& caches,
        SpeculativeWorkspace& ws
    ) const {
        const int D   = cfg.hidden_dim;
        const int KVD = cfg.kv_dim();
        const int FFN = cfg.ffn_dim;
        const int H   = cfg.num_heads;
        const int KVH = cfg.num_kv_heads;
        const int HD  = cfg.head_dim;
        const int seq_kv = kv_prefix + M;
        const size_t x_elems = static_cast<size_t>(M) * D;

        std::memcpy(X_out, X_in, x_elems * sizeof(float));

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& ly = layers[static_cast<size_t>(l)];
            auto& kv = caches[static_cast<size_t>(l)];

            // 1) Pre-attention RMSNorm
            rmsnorm_avx2_omp(M, D, X_out, ly.norm1_w.data(), ws.h_norm.data(), cfg.rms_eps);

            // 2) Q, K, V projections via Q4_0 AVX2 integer dot-product
            q4_matmul_spec_verify_avx2(M, D,   D, ws.h_norm.data(), ly.Wq.data(), ws.Q_nhd.data());
            q4_matmul_spec_verify_avx2(M, KVD, D, ws.h_norm.data(), ly.Wk.data(), ws.K_nhd.data());
            q4_matmul_spec_verify_avx2(M, KVD, D, ws.h_norm.data(), ly.Wv.data(), ws.V_nhd.data());

            // 3) Convert [M, H, HD] -> [H, M, HD] for v6 RoPE + FlashAttention
            transpose_nhd_to_hnd(M, H,   HD, ws.Q_nhd.data(), ws.Q_hnd.data());
            transpose_nhd_to_hnd(M, KVH, HD, ws.K_nhd.data(), ws.K_hnd.data());
            transpose_nhd_to_hnd(M, KVH, HD, ws.V_nhd.data(), ws.V_hnd.data());

            // 4) Apply RoPE at positions [kv_prefix .. kv_prefix + M - 1]
            northstar::kernels::v6::rope_avx2_omp(M, H,   HD, kv_prefix, ws.Q_hnd.data(), cfg.rope_theta);
            northstar::kernels::v6::rope_avx2_omp(M, KVH, HD, kv_prefix, ws.K_hnd.data(), cfg.rope_theta);

            // 5) Append K, V to layer KV cache and obtain contiguous [KVH, seq_kv, HD] view
            kv.write_tokens_hnd(kv_prefix, M, ws.K_hnd.data(), ws.V_hnd.data());
            const float* K_ptr = kv.K.data();
            const float* V_ptr = kv.V.data();
            if (seq_kv != kv.max_seq_len) {
                kv.pack_view(seq_kv, ws.K_view.data(), ws.V_view.data());
                K_ptr = ws.K_view.data();
                V_ptr = ws.V_view.data();
            }

            // 6) Causal Flash GQA Attention over [0 .. kv_prefix + m] for each m in [0 .. M-1]
            northstar::kernels::v6::flash_gqa_attn_avx2_omp(
                M, seq_kv, H, KVH, HD,
                ws.Q_hnd.data(), K_ptr, V_ptr, ws.attn_hnd.data(),
                /*causal=*/true
            );

            // 7) Convert [H, M, HD] -> [M, D], output projection + residual
            transpose_hnd_to_nhd(M, H, HD, ws.attn_hnd.data(), ws.attn_nhd.data());
            q4_matmul_spec_verify_avx2(M, D, D, ws.attn_nhd.data(), ly.Wo.data(), ws.o_proj.data());
            add_residual_avx2_omp(x_elems, X_out, ws.o_proj.data());

            // 8) Pre-FFN RMSNorm + SwiGLU MLP + residual
            rmsnorm_avx2_omp(M, D, X_out, ly.norm2_w.data(), ws.h_norm.data(), cfg.rms_eps);
            q4_matmul_spec_verify_avx2(M, FFN, D, ws.h_norm.data(), ly.Wgate.data(), ws.gate.data());
            q4_matmul_spec_verify_avx2(M, FFN, D, ws.h_norm.data(), ly.Wup.data(),   ws.up.data());
            swiglu_avx2_omp(M, FFN, ws.gate.data(), ws.up.data(), ws.ffn_act.data());
            q4_matmul_spec_verify_avx2(M, D, FFN, ws.ffn_act.data(), ly.Wdown.data(), ws.down.data());
            add_residual_avx2_omp(x_elems, X_out, ws.down.data());
        }
    }
};

// ============================================================================
// Exact Leviathan et al. (2023) Speculative Rejection Sampling
// ============================================================================

inline int argmax_token(const float* logits, int vocab_size) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

inline void logits_to_probs(const float* logits, int vocab_size, float temperature, double* probs) {
    const double inv_t = 1.0 / static_cast<double>(temperature);
    double max_v = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        double v = static_cast<double>(logits[i]) * inv_t;
        if (v > max_v) max_v = v;
    }
    double sum = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        double e = std::exp(static_cast<double>(logits[i]) * inv_t - max_v);
        probs[i] = e;
        sum += e;
    }
    const double inv_sum = 1.0 / sum;
    for (int i = 0; i < vocab_size; ++i) probs[i] *= inv_sum;
}

inline int sample_categorical(const double* probs, int vocab_size, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double u = u01(rng);
    double cdf = 0.0;
    for (int i = 0; i < vocab_size - 1; ++i) {
        cdf += probs[i];
        if (u < cdf) return i;
    }
    return vocab_size - 1;
}

struct SpeculativeVerifyResult {
    std::vector<int> emitted_tokens; // Length in [1, gamma + 1]
    int num_draft_accepted = 0;      // Number of draft tokens accepted in [0, gamma]
    bool bonus_token_used  = false;  // True iff all gamma draft tokens accepted
    int first_rejected_pos = -1;     // -1 if all accepted, else in [0, gamma - 1]
};

// Exact Leviathan et al. (2023) Algorithm 1 operating on normalized probability arrays:
//   draft_tokens : [gamma]
//   draft_probs  : [gamma, vocab_size]
//   target_probs : [gamma + 1, vocab_size] (index gamma is the bonus distribution)
inline SpeculativeVerifyResult speculative_verify_step_probs(
    int gamma,
    int vocab_size,
    const int* draft_tokens,
    const double* draft_probs,
    const double* target_probs,
    std::mt19937_64& rng
) {
    SpeculativeVerifyResult res;
    res.emitted_tokens.reserve(static_cast<size_t>(gamma + 1));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> residual(static_cast<size_t>(vocab_size));

    for (int i = 0; i < gamma; ++i) {
        const int tok = draft_tokens[i];
        const double* q = draft_probs  + static_cast<size_t>(i) * vocab_size;
        const double* p = target_probs + static_cast<size_t>(i) * vocab_size;

        const double p_tok = p[tok];
        const double q_tok = q[tok];
        const double accept_prob = (q_tok > 0.0) ? std::min(1.0, p_tok / q_tok)
                                                 : (p_tok > 0.0 ? 1.0 : 0.0);
        const double r = u01(rng);

        if (r < accept_prob) {
            res.emitted_tokens.push_back(tok);
            res.num_draft_accepted++;
        } else {
            // Rejection: sample correction token from norm(max(0, p - q))
            res.first_rejected_pos = i;
            double z = 0.0;
            for (int v = 0; v < vocab_size; ++v) {
                double diff = p[v] - q[v];
                residual[static_cast<size_t>(v)] = (diff > 0.0) ? diff : 0.0;
                z += residual[static_cast<size_t>(v)];
            }
            if (z > 1e-15) {
                const double inv_z = 1.0 / z;
                for (int v = 0; v < vocab_size; ++v) residual[static_cast<size_t>(v)] *= inv_z;
                res.emitted_tokens.push_back(sample_categorical(residual.data(), vocab_size, rng));
            } else {
                res.emitted_tokens.push_back(sample_categorical(p, vocab_size, rng));
            }
            return res;
        }
    }

    // All gamma draft tokens accepted: sample bonus token from p[gamma]
    const double* p_bonus = target_probs + static_cast<size_t>(gamma) * vocab_size;
    res.emitted_tokens.push_back(sample_categorical(p_bonus, vocab_size, rng));
    res.bonus_token_used = true;
    return res;
}

// Exact Leviathan et al. (2023) verification operating on logits with temperature:
//   - temperature <= 0.0f : exact greedy verification (bit-identical to M=1 greedy target decode)
//   - temperature >  0.0f : exact stochastic rejection sampling
inline SpeculativeVerifyResult speculative_verify_step(
    int gamma,
    int vocab_size,
    const int* draft_tokens,
    const float* draft_logits,
    const float* target_logits,
    float temperature,
    std::mt19937_64& rng
) {
    if (temperature <= 0.0f) {
        SpeculativeVerifyResult res;
        res.emitted_tokens.reserve(static_cast<size_t>(gamma + 1));
        for (int i = 0; i < gamma; ++i) {
            const int t_tok = argmax_token(target_logits + static_cast<size_t>(i) * vocab_size, vocab_size);
            if (draft_tokens[i] == t_tok) {
                res.emitted_tokens.push_back(draft_tokens[i]);
                res.num_draft_accepted++;
            } else {
                res.first_rejected_pos = i;
                res.emitted_tokens.push_back(t_tok);
                return res;
            }
        }
        const int bonus_tok = argmax_token(target_logits + static_cast<size_t>(gamma) * vocab_size, vocab_size);
        res.emitted_tokens.push_back(bonus_tok);
        res.bonus_token_used = true;
        return res;
    }

    std::vector<double> q_probs(static_cast<size_t>(gamma) * vocab_size);
    std::vector<double> p_probs(static_cast<size_t>(gamma + 1) * vocab_size);
    for (int i = 0; i < gamma; ++i) {
        logits_to_probs(draft_logits + static_cast<size_t>(i) * vocab_size, vocab_size, temperature,
                        q_probs.data() + static_cast<size_t>(i) * vocab_size);
    }
    for (int i = 0; i <= gamma; ++i) {
        logits_to_probs(target_logits + static_cast<size_t>(i) * vocab_size, vocab_size, temperature,
                        p_probs.data() + static_cast<size_t>(i) * vocab_size);
    }
    return speculative_verify_step_probs(gamma, vocab_size, draft_tokens, q_probs.data(), p_probs.data(), rng);
}

// Leviathan et al. (2023) Theorem 3.8 expected verified tokens per step:
//   E[#tokens] = (1 - alpha^(gamma + 1)) / (1 - alpha)
inline double expected_verified_tokens(int gamma, double alpha) {
    if (alpha >= 1.0 - 1e-12) return static_cast<double>(gamma + 1);
    return (1.0 - std::pow(alpha, static_cast<double>(gamma + 1))) / (1.0 - alpha);
}

} // namespace northstar::kernels::v10
