#pragma once
// v12_continuous_batch_scheduler:
// Iteration-Level Continuous Batching + Copy-on-Write Shared-Prefix Paged Q8_0 KV-Cache Scheduler
//
// Built directly on NorthStar-Kernel real AVX2+FMA+OpenMP kernels:
//   - v5::q4_matmul_avx2_dp          (Q4_0 weights, L1/L2-tiled 2x4 AVX2 nibble-unpack DP)
//   - v6::rope_avx2_omp              (Llama-3 half-rotated RoPE per-request position)
//   - v7::paged_q8_gqa_decode_avx2_omp (Paged Q8_0 GQA FlashAttention, PAGE_SIZE = 16)
//
// Core components:
//   1) SharedPrefixPagedPool:
//      - Physical page pool of Q8_0 KV pages (PAGE_SIZE = 16 tokens/page).
//      - Reference-counted Copy-on-Write (CoW) page management.
//      - Shared read-only system-prompt prefix (prefix_len = 512 -> 32 physical pages)
//        referenced by all concurrent requests with zero KV memory duplication.
//      - Per-request private decode pages allocated on demand and immediately freed
//        the instant a request completes.
//   2) Llama3LayerQ4:
//      - Full Llama-3-3B-width layer (D=3072, FFN=8192, 24H/8KV/128D) in Q4_0 weights.
//      - Zero-allocation hot path for batched decode iterations (B = 1..max_batch).
//   3) ContinuousBatchScheduler:
//      - Head-to-head execution of Static Batching (No Prefix Sharing, fixed batch=4, padded)
//        vs Continuous Batching + Shared-Prefix Paged Q8_0 KV-Cache (zero padding, immediate
//        slot recycling, shared 32-page prefix).

#include "v5_avx2_l2_dp.hpp"
#include "v6_flash_attn_rope.hpp"
#include "v7_paged_q8_kv_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace northstar::kernels::v12 {

using northstar::oracle::Q4Block;
using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::kernels::v7::PAGE_SIZE;

// ============================================================================
// AVX2 + OpenMP layer helpers (RMSNorm, SwiGLU, Residual Add)
// ============================================================================
inline void rmsnorm_avx2_omp(int M, int D, const float* __restrict X,
                             const float* __restrict W, float* __restrict Out,
                             float eps = 1e-5f) {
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
        const float inv = 1.0f / std::sqrt(s / static_cast<float>(D) + eps);
        const __m256 vinv = _mm256_set1_ps(inv);
        for (d = 0; d + 8 <= D; d += 8) {
            __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv),
                                     _mm256_loadu_ps(W + d));
            _mm256_storeu_ps(orow + d, y);
        }
        for (; d < D; ++d) orow[d] = xr[d] * inv * W[d];
    }
}

inline void swiglu_avx2_omp(int M, int FFN, const float* __restrict Gate,
                            const float* __restrict Up, float* __restrict Out) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(FFN);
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

inline void add_residual_avx2_omp(size_t n, const float* __restrict a,
                                  const float* __restrict b, float* __restrict dst) {
    #pragma omp parallel for schedule(static) if(n >= 16384)
    for (size_t i = 0; i < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
}

// ============================================================================
// 1) SharedPrefixPagedPool: Reference-Counted CoW Paged Q8_0 KV-Cache Pool
// ============================================================================
struct SharedPrefixPagedPool {
    int max_physical_pages = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int blocks_per_head = 0; // head_dim / 32
    int prefix_len = 0;

    // Layout matches v7::PagedQ8KVCache:
    // [physical_block][kv_head][slot (0..PAGE_SIZE-1)][d_block (0..blocks_per_head-1)]
    std::vector<Q8Block> K_pages;
    std::vector<Q8Block> V_pages;

    std::vector<int32_t> ref_count;
    std::vector<int32_t> free_list;
    std::vector<int32_t> shared_prefix_pages;

    int active_pages = 0;
    int peak_pages = 0;
    int total_allocations = 0;
    int total_frees = 0;
    int total_cow_copies = 0;

    size_t head_page_stride() const {
        return static_cast<size_t>(PAGE_SIZE) * static_cast<size_t>(blocks_per_head);
    }

    size_t block_stride() const {
        return static_cast<size_t>(num_kv_heads) * head_page_stride();
    }

    size_t bytes_per_page() const {
        return 2 * block_stride() * sizeof(Q8Block);
    }

    size_t active_kv_bytes() const {
        return static_cast<size_t>(active_pages) * bytes_per_page();
    }

    size_t peak_kv_bytes() const {
        return static_cast<size_t>(peak_pages) * bytes_per_page();
    }

    void init(int max_pages, int num_kv_heads_, int head_dim_) {
        max_physical_pages = max_pages;
        num_kv_heads = num_kv_heads_;
        head_dim = head_dim_;
        blocks_per_head = head_dim / Q8_BLOCK_SIZE;
        prefix_len = 0;

        const size_t total_q8 = static_cast<size_t>(max_physical_pages) * block_stride();
        K_pages.assign(total_q8, Q8Block{});
        V_pages.assign(total_q8, Q8Block{});

        ref_count.assign(static_cast<size_t>(max_physical_pages), 0);
        free_list.resize(static_cast<size_t>(max_physical_pages));
        for (int i = 0; i < max_physical_pages; ++i) {
            // LIFO stack so page 0 is allocated first
            free_list[static_cast<size_t>(i)] = max_physical_pages - 1 - i;
        }
        shared_prefix_pages.clear();
        active_pages = 0;
        peak_pages = 0;
        total_allocations = 0;
        total_frees = 0;
        total_cow_copies = 0;
    }

    int32_t alloc_page() {
        if (free_list.empty()) {
            throw std::runtime_error("SharedPrefixPagedPool: out of physical KV pages");
        }
        const int32_t pb = free_list.back();
        free_list.pop_back();
        ref_count[static_cast<size_t>(pb)] = 1;
        ++active_pages;
        ++total_allocations;
        if (active_pages > peak_pages) peak_pages = active_pages;
        return pb;
    }

    void retain_page(int32_t pb) {
        ++ref_count[static_cast<size_t>(pb)];
    }

    void release_page(int32_t pb) {
        int32_t& rc = ref_count[static_cast<size_t>(pb)];
        if (rc <= 0) {
            throw std::runtime_error("SharedPrefixPagedPool: double-free detected");
        }
        --rc;
        if (rc == 0) {
            free_list.push_back(pb);
            --active_pages;
            ++total_frees;
        }
    }

    // Install the shared read-only system-prompt prefix (e.g., prefix_len = 512 -> 32 pages).
    // K_prefix_hnd, V_prefix_hnd have layout [num_kv_heads, prefix_tokens, head_dim].
    void install_shared_prefix(int prefix_tokens,
                               const float* __restrict K_prefix_hnd,
                               const float* __restrict V_prefix_hnd) {
        // Release any previously installed shared prefix
        for (int32_t pb : shared_prefix_pages) release_page(pb);
        shared_prefix_pages.clear();

        prefix_len = prefix_tokens;
        const int num_prefix_pages = (prefix_tokens + PAGE_SIZE - 1) / PAGE_SIZE;
        shared_prefix_pages.resize(static_cast<size_t>(num_prefix_pages));
        for (int lp = 0; lp < num_prefix_pages; ++lp) {
            shared_prefix_pages[static_cast<size_t>(lp)] = alloc_page();
        }

        const size_t blk_stride = block_stride();
        const size_t hp_stride = head_page_stride();
        const int nb = blocks_per_head;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            for (int lp = 0; lp < num_prefix_pages; ++lp) {
                const int32_t pb = shared_prefix_pages[static_cast<size_t>(lp)];
                const size_t base = static_cast<size_t>(pb) * blk_stride +
                                    static_cast<size_t>(kv_h) * hp_stride;
                Q8Block* K_dst = K_pages.data() + base;
                Q8Block* V_dst = V_pages.data() + base;

                const float* K_h = K_prefix_hnd + static_cast<size_t>(kv_h) * prefix_tokens * head_dim;
                const float* V_h = V_prefix_hnd + static_cast<size_t>(kv_h) * prefix_tokens * head_dim;

                const int t_start = lp * PAGE_SIZE;
                const int valid = std::min(PAGE_SIZE, prefix_tokens - t_start);
                for (int slot = 0; slot < valid; ++slot) {
                    const int t = t_start + slot;
                    v7::quantize_vec_q8_avx2(K_h + static_cast<size_t>(t) * head_dim,
                                             K_dst + static_cast<size_t>(slot) * nb, head_dim);
                    v7::quantize_vec_q8_avx2(V_h + static_cast<size_t>(t) * head_dim,
                                             V_dst + static_cast<size_t>(slot) * nb, head_dim);
                }
                if (valid < PAGE_SIZE) {
                    std::memset(K_dst + static_cast<size_t>(valid) * nb, 0,
                                static_cast<size_t>(PAGE_SIZE - valid) * nb * sizeof(Q8Block));
                    std::memset(V_dst + static_cast<size_t>(valid) * nb, 0,
                                static_cast<size_t>(PAGE_SIZE - valid) * nb * sizeof(Q8Block));
                }
            }
        }
    }

    // Zero-duplication attach: request shares the 32 physical prefix pages via ref_count++.
    void attach_shared_prefix(std::vector<int32_t>& page_table) {
        page_table.clear();
        page_table.reserve(shared_prefix_pages.size() + 8);
        for (int32_t pb : shared_prefix_pages) {
            retain_page(pb);
            page_table.push_back(pb);
        }
    }

    // Non-shared baseline: allocates private physical pages and copies the prefix KV blocks
    // (simulating standard serving without prefix caching/sharing).
    void allocate_duplicated_prefix(std::vector<int32_t>& page_table,
                                    const SharedPrefixPagedPool& src_prefix_pool) {
        page_table.clear();
        const size_t n_pages = src_prefix_pool.shared_prefix_pages.size();
        page_table.reserve(n_pages + 8);
        const size_t blk_stride = block_stride();
        const size_t copy_bytes = blk_stride * sizeof(Q8Block);
        for (size_t lp = 0; lp < n_pages; ++lp) {
            const int32_t src_pb = src_prefix_pool.shared_prefix_pages[lp];
            const int32_t dst_pb = alloc_page();
            std::memcpy(K_pages.data() + static_cast<size_t>(dst_pb) * blk_stride,
                        src_prefix_pool.K_pages.data() + static_cast<size_t>(src_pb) * blk_stride,
                        copy_bytes);
            std::memcpy(V_pages.data() + static_cast<size_t>(dst_pb) * blk_stride,
                        src_prefix_pool.V_pages.data() + static_cast<size_t>(src_pb) * blk_stride,
                        copy_bytes);
            page_table.push_back(dst_pb);
        }
    }

    // Copy-on-Write: if logical_page points to a shared physical page (ref_count > 1),
    // allocate a private physical page, copy its contents, and decrement the shared ref_count.
    int32_t ensure_writable_page(std::vector<int32_t>& page_table, int logical_page) {
        const int32_t old_pb = page_table[static_cast<size_t>(logical_page)];
        if (ref_count[static_cast<size_t>(old_pb)] > 1) {
            const int32_t new_pb = alloc_page();
            const size_t blk_stride = block_stride();
            const size_t copy_bytes = blk_stride * sizeof(Q8Block);
            std::memcpy(K_pages.data() + static_cast<size_t>(new_pb) * blk_stride,
                        K_pages.data() + static_cast<size_t>(old_pb) * blk_stride,
                        copy_bytes);
            std::memcpy(V_pages.data() + static_cast<size_t>(new_pb) * blk_stride,
                        V_pages.data() + static_cast<size_t>(old_pb) * blk_stride,
                        copy_bytes);
            release_page(old_pb);
            page_table[static_cast<size_t>(logical_page)] = new_pb;
            ++total_cow_copies;
            return new_pb;
        }
        return old_pb;
    }

    // Append a single decoded token's K/V (each [num_kv_heads * head_dim]) at token position `pos`.
    // Allocates a new private physical page on demand when crossing a PAGE_SIZE boundary,
    // and enforces CoW if writing into a shared page.
    void append_token_kv(std::vector<int32_t>& page_table, int pos,
                         const float* __restrict k_token,
                         const float* __restrict v_token) {
        const int lp = pos / PAGE_SIZE;
        const int slot = pos % PAGE_SIZE;
        while (static_cast<int>(page_table.size()) <= lp) {
            page_table.push_back(alloc_page());
        }
        const int32_t pb = ensure_writable_page(page_table, lp);
        const size_t blk_stride = block_stride();
        const size_t hp_stride = head_page_stride();
        const int nb = blocks_per_head;

        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            const size_t dst_off = static_cast<size_t>(pb) * blk_stride +
                                   static_cast<size_t>(kv_h) * hp_stride +
                                   static_cast<size_t>(slot) * nb;
            v7::quantize_vec_q8_avx2(k_token + static_cast<size_t>(kv_h) * head_dim,
                                     K_pages.data() + dst_off, head_dim);
            v7::quantize_vec_q8_avx2(v_token + static_cast<size_t>(kv_h) * head_dim,
                                     V_pages.data() + dst_off, head_dim);
        }
    }

    // Immediately free all private pages owned by a finished request;
    // shared prefix pages decrement ref_count and stay resident while pinned.
    void release_request(std::vector<int32_t>& page_table) {
        for (int32_t pb : page_table) {
            release_page(pb);
        }
        page_table.clear();
    }
};

// ============================================================================
// 2) Llama-3-3B-width Q4_0 Transformer Layer (D=3072, FFN=8192, 24H/8KV/128D)
// ============================================================================
struct Llama3LayerQ4 {
    int D = 3072;
    int FFN = 8192;
    int H = 24;
    int KVH = 8;
    int HD = 128;
    int KVD = 1024;

    std::vector<Q4Block> Wq;    // [D, D]
    std::vector<Q4Block> Wk;    // [KVD, D]
    std::vector<Q4Block> Wv;    // [KVD, D]
    std::vector<Q4Block> Wo;    // [D, D]
    std::vector<Q4Block> Wgate; // [FFN, D]
    std::vector<Q4Block> Wup;   // [FFN, D]
    std::vector<Q4Block> Wdown; // [D, FFN]
    std::vector<float> norm1_w; // [D]
    std::vector<float> norm2_w; // [D]
    int vocab_size = 256;
    std::vector<float> token_embeddings; // [vocab_size, D]

    // Deterministic greedy token selection from output hidden state [D]
    // Every dimension of X_out contributes to one of vocab_size logits.
    int greedy_next_token(const float* __restrict x_out) const {
        const int stride = D / vocab_size; // 3072 / 256 = 12
        int best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < vocab_size; ++v) {
            float s = 0.0f;
            const float* row = x_out + static_cast<size_t>(v) * stride;
            for (int k = 0; k < stride; ++k) s += row[k];
            if (s > best_val) {
                best_val = s;
                best_id = v;
            }
        }
        return best_id;
    }

    const float* embed_token(int token_id) const {
        return token_embeddings.data() + static_cast<size_t>(token_id) * D;
    }

    // Reusable scratch buffers for up to max_batch concurrent tokens
    mutable std::vector<float> h_norm;
    mutable std::vector<float> Q;
    mutable std::vector<float> K;
    mutable std::vector<float> V;
    mutable std::vector<float> attn_out;
    mutable std::vector<float> o_proj;
    mutable std::vector<float> h_mid;
    mutable std::vector<float> h_norm2;
    mutable std::vector<float> gate;
    mutable std::vector<float> up;
    mutable std::vector<float> ffn_act;
    mutable std::vector<float> down;

    void reserve_scratch(int max_batch) const {
        const size_t mb = static_cast<size_t>(max_batch);
        if (h_norm.size() < mb * D) {
            h_norm.resize(mb * D);
            Q.resize(mb * D);
            K.resize(mb * KVD);
            V.resize(mb * KVD);
            attn_out.resize(mb * D);
            o_proj.resize(mb * D);
            h_mid.resize(mb * D);
            h_norm2.resize(mb * D);
            gate.resize(mb * FFN);
            up.resize(mb * FFN);
            ffn_act.resize(mb * FFN);
            down.resize(mb * D);
        }
    }

    // Execute one batched decode iteration for B active slots.
    // - X_in:        [B, D]
    // - positions:   [B] current token position for each slot
    // - is_pad:      [B] 1 if slot is a finished/padded slot (static batching waste), 0 if active
    // - page_tables: [B] pointers to each slot's logical->physical page table
    // - X_out:       [B, D]
    void forward_decode_batch(
        int B,
        const float* __restrict X_in,
        const int* __restrict positions,
        const uint8_t* __restrict is_pad,
        std::vector<int32_t>** page_tables,
        SharedPrefixPagedPool& pool,
        float* __restrict X_out
    ) const {
        reserve_scratch(B);

        // 1. Pre-Attention RMSNorm
        rmsnorm_avx2_omp(B, D, X_in, norm1_w.data(), h_norm.data());

        // 2. Batched Q / K / V projections via v5 Q4_0 AVX2 DP
        v5::q4_matmul_avx2_dp(B, D,   D, h_norm.data(), Wq.data(), Q.data());
        v5::q4_matmul_avx2_dp(B, KVD, D, h_norm.data(), Wk.data(), K.data());
        v5::q4_matmul_avx2_dp(B, KVD, D, h_norm.data(), Wv.data(), V.data());

        // 3. Per-slot RoPE, Paged Q8 KV append, and v7 Paged Q8 GQA Decode Attention
        for (int b = 0; b < B; ++b) {
            float* qb = Q.data() + static_cast<size_t>(b) * D;
            float* kb = K.data() + static_cast<size_t>(b) * KVD;
            const float* vb = V.data() + static_cast<size_t>(b) * KVD;
            float* ab = attn_out.data() + static_cast<size_t>(b) * D;

            const int pos = positions[b];
            v6::rope_avx2_omp(1, H,   HD, pos, qb);
            v6::rope_avx2_omp(1, KVH, HD, pos, kb);

            int seq_kv = pos + 1;
            if (!is_pad[b]) {
                pool.append_token_kv(*page_tables[b], pos, kb, vb);
            } else {
                // Padded slot: still pays full attention compute over its existing KV length
                // without writing garbage into its completed KV cache.
                seq_kv = pos;
            }

            v7::paged_q8_gqa_decode_avx2_omp(
                seq_kv, H, KVH, HD,
                qb,
                pool.K_pages.data(),
                pool.V_pages.data(),
                page_tables[b]->data(),
                ab
            );
        }

        // 4. Batched Output Projection + Residual
        v5::q4_matmul_avx2_dp(B, D, D, attn_out.data(), Wo.data(), o_proj.data());
        add_residual_avx2_omp(static_cast<size_t>(B) * D, X_in, o_proj.data(), h_mid.data());

        // 5. Pre-FFN RMSNorm + Batched SwiGLU FFN + Residual
        rmsnorm_avx2_omp(B, D, h_mid.data(), norm2_w.data(), h_norm2.data());
        v5::q4_matmul_avx2_dp(B, FFN, D,   h_norm2.data(), Wgate.data(), gate.data());
        v5::q4_matmul_avx2_dp(B, FFN, D,   h_norm2.data(), Wup.data(),   up.data());
        swiglu_avx2_omp(B, FFN, gate.data(), up.data(), ffn_act.data());
        v5::q4_matmul_avx2_dp(B, D,   FFN, ffn_act.data(), Wdown.data(), down.data());
        add_residual_avx2_omp(static_cast<size_t>(B) * D, h_mid.data(), down.data(), X_out);
    }
};

// ============================================================================
// 3) Request & Scheduler Structures
// ============================================================================
struct RequestSpec {
    int id = 0;
    double arrival_ms = 0.0;
    int decode_len = 16;
    std::vector<float> init_hidden; // [D]
};

struct RequestOutcome {
    int id = 0;
    double arrival_ms = 0.0;
    double admit_ms = 0.0;
    double first_token_ms = 0.0;
    double finish_ms = 0.0;
    double ttft_ms = 0.0;
    int decode_len = 0;
    std::vector<int> generated_tokens;
    std::vector<float> final_output; // [D] output vector after last decode step
};

struct SchedulerRunMetrics {
    std::string mode;
    int num_requests = 0;
    int max_batch_size = 0;
    int prefix_len = 0;
    int total_iterations = 0;
    int useful_tokens = 0;
    int wasted_pad_tokens = 0;
    double makespan_ms = 0.0;
    double effective_tok_s = 0.0;
    double p50_ttft_ms = 0.0;
    double p95_ttft_ms = 0.0;
    double mean_ttft_ms = 0.0;
    int peak_physical_pages = 0;
    int shared_prefix_pages = 0;
    double peak_kv_ram_mb_1L = 0.0;
    double peak_kv_ram_mb_28L = 0.0;
    int total_page_allocs = 0;
    int total_page_frees = 0;
    int total_cow_copies = 0;
    int leaked_pages = 0;
    std::vector<RequestOutcome> outcomes;
};

inline double percentile_sorted(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = p * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

class ContinuousBatchScheduler {
public:
    const Llama3LayerQ4& layer;
    const SharedPrefixPagedPool& shared_prefix_template;
    int prefix_len;

    ContinuousBatchScheduler(const Llama3LayerQ4& layer_,
                             const SharedPrefixPagedPool& prefix_template_)
        : layer(layer_),
          shared_prefix_template(prefix_template_),
          prefix_len(prefix_template_.prefix_len) {}

    // ------------------------------------------------------------------------
    // Mode A: Static Batching (No Prefix Sharing, Fixed Batch Size = 4)
    // - Groups requests in fixed batches of `batch_size`.
    // - Duplicates the 512-token prefix KV pages for every request in the batch.
    // - Pads every finished request in the batch until the longest finishes.
    // ------------------------------------------------------------------------
    SchedulerRunMetrics run_static_batching(const std::vector<RequestSpec>& reqs,
                                            int batch_size = 4) const {
        const int n_req = static_cast<int>(reqs.size());
        const int D = layer.D;
        const int num_prefix_pages = static_cast<int>(shared_prefix_template.shared_prefix_pages.size());

        // Pool sized for worst-case duplicated prefix + decode pages per static batch
        SharedPrefixPagedPool pool;
        pool.init(batch_size * (num_prefix_pages + 8) + 16, layer.KVH, layer.HD);

        SchedulerRunMetrics res;
        res.mode = "static_batching_no_prefix_sharing";
        res.num_requests = n_req;
        res.max_batch_size = batch_size;
        res.prefix_len = prefix_len;
        res.shared_prefix_pages = 0;
        res.outcomes.resize(static_cast<size_t>(n_req));

        std::vector<float> X_in(static_cast<size_t>(batch_size) * D);
        std::vector<float> X_out(static_cast<size_t>(batch_size) * D);
        std::vector<int> positions(static_cast<size_t>(batch_size));
        std::vector<uint8_t> is_pad(static_cast<size_t>(batch_size));
        std::vector<std::vector<int32_t>> page_tables(static_cast<size_t>(batch_size));
        std::vector<std::vector<int32_t>*> pt_ptrs(static_cast<size_t>(batch_size));
        for (int b = 0; b < batch_size; ++b) pt_ptrs[static_cast<size_t>(b)] = &page_tables[static_cast<size_t>(b)];

        auto t_start = std::chrono::steady_clock::now();
        auto now_ms = [&]() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
        };

        for (int base = 0; base < n_req; base += batch_size) {
            const int B = std::min(batch_size, n_req - base);

            // In static batching, the batch cannot launch until all B requests in the group have arrived.
            double batch_ready_arrival = 0.0;
            int max_decode = 0;
            for (int b = 0; b < B; ++b) {
                const auto& r = reqs[static_cast<size_t>(base + b)];
                if (r.arrival_ms > batch_ready_arrival) batch_ready_arrival = r.arrival_ms;
                if (r.decode_len > max_decode) max_decode = r.decode_len;
            }
            const double admit_t = std::max(now_ms(), batch_ready_arrival);

            // Duplicate the 512-token prefix into private physical pages for every request in the batch
            for (int b = 0; b < B; ++b) {
                const auto& r = reqs[static_cast<size_t>(base + b)];
                pool.allocate_duplicated_prefix(page_tables[static_cast<size_t>(b)], shared_prefix_template);
                std::memcpy(X_in.data() + static_cast<size_t>(b) * D,
                            r.init_hidden.data(), static_cast<size_t>(D) * sizeof(float));
                positions[static_cast<size_t>(b)] = prefix_len;
                is_pad[static_cast<size_t>(b)] = 0;

                auto& out = res.outcomes[static_cast<size_t>(base + b)];
                out.id = r.id;
                out.arrival_ms = r.arrival_ms;
                out.admit_ms = admit_t;
                out.decode_len = r.decode_len;
                out.generated_tokens.reserve(static_cast<size_t>(r.decode_len));
            }

            // Lockstep decode for max_decode iterations (finished slots become wasted pad tokens)
            for (int step = 0; step < max_decode; ++step) {
                for (int b = 0; b < B; ++b) {
                    const auto& r = reqs[static_cast<size_t>(base + b)];
                    if (step < r.decode_len) {
                        is_pad[static_cast<size_t>(b)] = 0;
                        positions[static_cast<size_t>(b)] = prefix_len + step;
                        ++res.useful_tokens;
                    } else {
                        is_pad[static_cast<size_t>(b)] = 1;
                        positions[static_cast<size_t>(b)] = prefix_len + r.decode_len;
                        ++res.wasted_pad_tokens;
                    }
                }

                layer.forward_decode_batch(B, X_in.data(), positions.data(),
                                           is_pad.data(), pt_ptrs.data(), pool, X_out.data());
                ++res.total_iterations;

                const double step_done_t = now_ms();
                for (int b = 0; b < B; ++b) {
                    const auto& r = reqs[static_cast<size_t>(base + b)];
                    auto& out = res.outcomes[static_cast<size_t>(base + b)];
                    if (step == 0) {
                        out.first_token_ms = step_done_t;
                        out.ttft_ms = std::max(0.0, step_done_t - r.arrival_ms);
                    }
                    if (step < r.decode_len) {
                        const float* src = X_out.data() + static_cast<size_t>(b) * D;
                        const int tok = layer.greedy_next_token(src);
                        out.generated_tokens.push_back(tok);
                        if (step + 1 == r.decode_len) {
                            out.finish_ms = step_done_t;
                            out.final_output.assign(src, src + D);
                        } else {
                            const float* next_in = layer.token_embeddings.empty() ? src : layer.embed_token(tok);
                            std::memcpy(X_in.data() + static_cast<size_t>(b) * D,
                                        next_in, static_cast<size_t>(D) * sizeof(float));
                        }
                    }
                }
            }

            // Static batching only frees pages once the entire batch finishes
            for (int b = 0; b < B; ++b) {
                pool.release_request(page_tables[static_cast<size_t>(b)]);
            }
        }

        res.makespan_ms = now_ms();
        res.effective_tok_s = static_cast<double>(res.useful_tokens) / (res.makespan_ms * 1e-3);
        res.peak_physical_pages = pool.peak_pages;
        res.peak_kv_ram_mb_1L = static_cast<double>(pool.peak_kv_bytes()) / (1024.0 * 1024.0);
        res.peak_kv_ram_mb_28L = res.peak_kv_ram_mb_1L * 28.0;
        res.total_page_allocs = pool.total_allocations;
        res.total_page_frees = pool.total_frees;
        res.total_cow_copies = pool.total_cow_copies;
        res.leaked_pages = pool.active_pages;

        std::vector<double> ttfts;
        ttfts.reserve(static_cast<size_t>(n_req));
        double ttft_sum = 0.0;
        for (const auto& o : res.outcomes) {
            ttfts.push_back(o.ttft_ms);
            ttft_sum += o.ttft_ms;
        }
        res.p50_ttft_ms = percentile_sorted(ttfts, 0.50);
        res.p95_ttft_ms = percentile_sorted(ttfts, 0.95);
        res.mean_ttft_ms = ttft_sum / static_cast<double>(n_req);
        return res;
    }

    // ------------------------------------------------------------------------
    // Mode B: Iteration-Level Continuous Batching + Shared-Prefix Paged Q8 KV
    // - All active requests share the 32 physical prefix pages (zero duplication).
    // - Waiting requests are admitted immediately on the very next iteration as
    //   any slot finishes.
    // - Zero padded/wasted tokens.
    // - Finished requests immediately free their private decode pages.
    // ------------------------------------------------------------------------
    SchedulerRunMetrics run_continuous_batching(const std::vector<RequestSpec>& reqs,
                                                int max_batch_size = 4) const {
        const int n_req = static_cast<int>(reqs.size());
        const int D = layer.D;
        const int num_prefix_pages = static_cast<int>(shared_prefix_template.shared_prefix_pages.size());

        // Copy the pre-installed shared prefix pool (32 shared pages pinned once)
        SharedPrefixPagedPool pool = shared_prefix_template;

        SchedulerRunMetrics res;
        res.mode = "continuous_batching_shared_prefix_paged_q8";
        res.num_requests = n_req;
        res.max_batch_size = max_batch_size;
        res.prefix_len = prefix_len;
        res.shared_prefix_pages = num_prefix_pages;
        res.outcomes.resize(static_cast<size_t>(n_req));

        struct ActiveSlot {
            int req_idx = -1;
            int step = 0;
            std::vector<float> hidden;
            std::vector<int32_t> page_table;
        };

        std::vector<ActiveSlot> active;
        active.reserve(static_cast<size_t>(max_batch_size));

        // Waiting queue ordered by arrival_ms (stable by index)
        std::deque<int> waiting;
        for (int i = 0; i < n_req; ++i) waiting.push_back(i);

        std::vector<float> X_in(static_cast<size_t>(max_batch_size) * D);
        std::vector<float> X_out(static_cast<size_t>(max_batch_size) * D);
        std::vector<int> positions(static_cast<size_t>(max_batch_size));
        std::vector<uint8_t> is_pad(static_cast<size_t>(max_batch_size), 0);
        std::vector<std::vector<int32_t>*> pt_ptrs(static_cast<size_t>(max_batch_size));

        auto t_start = std::chrono::steady_clock::now();
        auto now_ms = [&]() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
        };

        while (!waiting.empty() || !active.empty()) {
            const double cur_t = now_ms();

            // Admit any arrived waiting requests into free slots immediately
            while (static_cast<int>(active.size()) < max_batch_size && !waiting.empty()) {
                const int next_idx = waiting.front();
                const auto& r = reqs[static_cast<size_t>(next_idx)];
                // If active is non-empty, only admit requests that have already arrived.
                // If active is empty, admit the next request immediately (no artificial sleep).
                if (!active.empty() && r.arrival_ms > cur_t) break;

                waiting.pop_front();
                ActiveSlot slot;
                slot.req_idx = next_idx;
                slot.step = 0;
                slot.hidden = r.init_hidden;
                pool.attach_shared_prefix(slot.page_table); // ZERO KV duplication!
                active.push_back(std::move(slot));

                auto& out = res.outcomes[static_cast<size_t>(next_idx)];
                out.id = r.id;
                out.arrival_ms = r.arrival_ms;
                out.admit_ms = cur_t;
                out.decode_len = r.decode_len;
                out.generated_tokens.reserve(static_cast<size_t>(r.decode_len));
            }

            const int B = static_cast<int>(active.size());
            for (int b = 0; b < B; ++b) {
                std::memcpy(X_in.data() + static_cast<size_t>(b) * D,
                            active[static_cast<size_t>(b)].hidden.data(),
                            static_cast<size_t>(D) * sizeof(float));
                positions[static_cast<size_t>(b)] = prefix_len + active[static_cast<size_t>(b)].step;
                is_pad[static_cast<size_t>(b)] = 0; // ZERO padded tokens!
                pt_ptrs[static_cast<size_t>(b)] = &active[static_cast<size_t>(b)].page_table;
            }

            layer.forward_decode_batch(B, X_in.data(), positions.data(),
                                       is_pad.data(), pt_ptrs.data(), pool, X_out.data());
            ++res.total_iterations;
            res.useful_tokens += B;

            const double step_done_t = now_ms();

            // Update each active request; immediately evict & free private pages on completion
            std::vector<ActiveSlot> next_active;
            next_active.reserve(static_cast<size_t>(max_batch_size));
            for (int b = 0; b < B; ++b) {
                auto& s = active[static_cast<size_t>(b)];
                const auto& r = reqs[static_cast<size_t>(s.req_idx)];
                auto& out = res.outcomes[static_cast<size_t>(s.req_idx)];
                const float* src = X_out.data() + static_cast<size_t>(b) * D;

                if (s.step == 0) {
                    out.first_token_ms = step_done_t;
                    out.ttft_ms = std::max(0.0, step_done_t - r.arrival_ms);
                }

                const int tok = layer.greedy_next_token(src);
                out.generated_tokens.push_back(tok);

                ++s.step;
                if (s.step >= r.decode_len) {
                    out.finish_ms = step_done_t;
                    out.final_output.assign(src, src + D);
                    pool.release_request(s.page_table); // Immediate private page reclamation!
                } else {
                    const float* next_in = layer.token_embeddings.empty() ? src : layer.embed_token(tok);
                    std::memcpy(s.hidden.data(), next_in, static_cast<size_t>(D) * sizeof(float));
                    next_active.push_back(std::move(s));
                }
            }
            active = std::move(next_active);
        }

        res.makespan_ms = now_ms();
        res.effective_tok_s = static_cast<double>(res.useful_tokens) / (res.makespan_ms * 1e-3);
        res.peak_physical_pages = pool.peak_pages;
        res.peak_kv_ram_mb_1L = static_cast<double>(pool.peak_kv_bytes()) / (1024.0 * 1024.0);
        res.peak_kv_ram_mb_28L = res.peak_kv_ram_mb_1L * 28.0;
        res.total_page_allocs = pool.total_allocations;
        res.total_page_frees = pool.total_frees;
        res.total_cow_copies = pool.total_cow_copies;
        // Only the 32 pinned shared prefix pages should remain active after all requests finish
        res.leaked_pages = pool.active_pages - num_prefix_pages;

        std::vector<double> ttfts;
        ttfts.reserve(static_cast<size_t>(n_req));
        double ttft_sum = 0.0;
        for (const auto& o : res.outcomes) {
            ttfts.push_back(o.ttft_ms);
            ttft_sum += o.ttft_ms;
        }
        res.p50_ttft_ms = percentile_sorted(ttfts, 0.50);
        res.p95_ttft_ms = percentile_sorted(ttfts, 0.95);
        res.mean_ttft_ms = ttft_sum / static_cast<double>(n_req);
        return res;
    }

    // ------------------------------------------------------------------------
    // Solo reference execution for a single request (no sharing, batch_size=1)
    // Used to verify zero cross-request contamination (max_abs_err < 1e-5).
    // ------------------------------------------------------------------------
    RequestOutcome run_solo_reference(const RequestSpec& req) const {
        const int D = layer.D;
        const int num_prefix_pages = static_cast<int>(shared_prefix_template.shared_prefix_pages.size());

        SharedPrefixPagedPool pool;
        pool.init(num_prefix_pages + 16, layer.KVH, layer.HD);
        std::vector<int32_t> page_table;
        pool.allocate_duplicated_prefix(page_table, shared_prefix_template);
        std::vector<int32_t>* pt_ptr = &page_table;

        std::vector<float> X_in = req.init_hidden;
        std::vector<float> X_out(static_cast<size_t>(D));
        uint8_t pad = 0;

        RequestOutcome out;
        out.id = req.id;
        out.decode_len = req.decode_len;
        out.generated_tokens.reserve(static_cast<size_t>(req.decode_len));

        for (int step = 0; step < req.decode_len; ++step) {
            int pos = prefix_len + step;
            layer.forward_decode_batch(1, X_in.data(), &pos, &pad, &pt_ptr, pool, X_out.data());
            const int tok = layer.greedy_next_token(X_out.data());
            out.generated_tokens.push_back(tok);
            if (step + 1 < req.decode_len) {
                const float* next_in = layer.token_embeddings.empty() ? X_out.data() : layer.embed_token(tok);
                std::memcpy(X_in.data(), next_in, static_cast<size_t>(D) * sizeof(float));
            }
        }
        out.final_output = X_out;
        pool.release_request(page_table);
        return out;
    }
};

} // namespace northstar::kernels::v12
