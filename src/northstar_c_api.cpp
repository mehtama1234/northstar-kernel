// NorthStar-Kernel v4.0 C ABI Shared Library Interface (ABI v4, 100% v2/v3 backwards compatible)
// Exposes verified AVX2+FMA+F16C+OpenMP C++ kernels via extern "C" for zero-dependency
// Python ctypes (and any FFI consumer) integration.

#include "northstar_c_api.h"

#include "../oracle/oracle_q4.hpp"
#include "../oracle/oracle_ternary.hpp"
#include "../kernels/v3_avx2_omp.hpp"
#include "../kernels/v5_avx2_l2_dp.hpp"
#include "../kernels/v6_flash_attn_rope.hpp"
#include "../kernels/v15_bitnet_ternary.hpp"
#include "../kernels/v17_mamba2_ssd.hpp"
#include "../kernels/v22_avx2_sampler.hpp"
#include "../kernels/v39_fp16_bf16_f16c.hpp"
#include "../kernels/v40_awq_int4_g128.hpp"
#include "../kernels/v41_streaming_sink_attn.hpp"
#include "../kernels/v53_moe_grouped_gemm.hpp"
#include "../kernels/v54_spec_tree_attn.hpp"
#include "../kernels/v55_flash_decode_splitk.hpp"
#include "../kernels/v56_fused_rope_kv8.hpp"
#include "../kernels/v57_mamba2_ssd_chunk.hpp"
#include "../kernels/v58_sparse24_int8_gemm.hpp"
#include "../kernels/v59_gla_chunk_attn.hpp"
#include "../kernels/v60_paged_kv4_decode.hpp"
#include "../kernels/v61_mla_compressed_kv.hpp"
#include "../kernels/v62_fp8_e4m3_gemm_swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>

extern "C" {

NS_API const char* ns_version(void) {
    return "4.5.0";
}

NS_API int ns_abi_version(void) {
    return 4;
}

NS_API int ns_num_threads(void) {
    return omp_get_max_threads();
}

NS_API void ns_quantize_q8_0(
    int N, int K,
    const float* W_fp32,
    void* W_q8_out
) {
    if (N <= 0 || K <= 0 || (K % northstar::oracle::Q8_BLOCK_SIZE) != 0 || !W_fp32 || !W_q8_out) {
        return;
    }
    auto* dst = static_cast<northstar::oracle::Q8Block*>(W_q8_out);
    northstar::kernels::v5::quantize_x_q8_v5<false>(N, K, W_fp32, dst);
}

NS_API void ns_quantize_q4_0(
    int N, int K,
    const float* W_fp32,
    void* W_q4_out
) {
    if (N <= 0 || K <= 0 || (K % northstar::oracle::Q4_BLOCK_SIZE) != 0 || !W_fp32 || !W_q4_out) {
        return;
    }
    constexpr int BS = northstar::oracle::Q4_BLOCK_SIZE;
    const int nb = K / BS;
    auto* dst = static_cast<northstar::oracle::Q4Block*>(W_q4_out);

    #pragma omp parallel for schedule(static) if(N >= 16)
    for (int n = 0; n < N; ++n) {
        const float* w_row = W_fp32 + static_cast<size_t>(n) * K;
        northstar::oracle::Q4Block* out_row = dst + static_cast<size_t>(n) * nb;
        for (int b = 0; b < nb; ++b) {
            const float* wb = w_row + b * BS;
            float amax = 0.0f;
            for (int i = 0; i < BS; ++i) {
                float a = std::fabs(wb[i]);
                if (a > amax) amax = a;
            }
            const float scale = amax / 7.0f;
            const float inv_scale = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int8_t q_vals[BS];
            for (int i = 0; i < BS; ++i) {
                int q = static_cast<int>(std::lround(wb[i] * inv_scale));
                q_vals[i] = static_cast<int8_t>(std::clamp(q, -8, 7));
            }
            out_row[b] = northstar::oracle::pack_q4_block(scale, q_vals);
        }
    }
}

NS_API void ns_q8_matmul_exact(
    int M, int N, int K,
    const float* X,
    const void* W_q8,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % northstar::oracle::Q8_BLOCK_SIZE) != 0 || !X || !W_q8 || !Y) {
        return;
    }
    const auto* W = static_cast<const northstar::oracle::Q8Block*>(W_q8);
    northstar::kernels::v3::q8_matmul(M, N, K, X, W, Y);
    // v3::q8_matmul GEMM path (M >= 4) tiles N by 2 without an odd-N tail for the first (M/4)*4 rows.
    if (M >= 4 && (N & 1) != 0) {
        const int nb = K / northstar::oracle::Q8_BLOCK_SIZE;
        const int m_main = (M / 4) * 4;
        const int n_last = N - 1;
        const auto* w_last = W + static_cast<size_t>(n_last) * nb;
        for (int m = 0; m < m_main; ++m) {
            northstar::kernels::v1::q8_matmul(
                1, 1, K, X + static_cast<size_t>(m) * K, w_last, Y + static_cast<size_t>(m) * N + n_last
            );
        }
    }
}

NS_API void ns_q8_matmul_fast(
    int M, int N, int K,
    const float* X,
    const void* W_q8,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % northstar::oracle::Q8_BLOCK_SIZE) != 0 || !X || !W_q8 || !Y) {
        return;
    }
    northstar::kernels::v5::q8_matmul_l2_dp(
        M, N, K, X, static_cast<const northstar::oracle::Q8Block*>(W_q8), Y
    );
}

NS_API void ns_q4_matmul_fast(
    int M, int N, int K,
    const float* X,
    const void* W_q4,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % northstar::oracle::Q4_BLOCK_SIZE) != 0 || !X || !W_q4 || !Y) {
        return;
    }
    northstar::kernels::v5::q4_matmul_avx2_dp(
        M, N, K, X, static_cast<const northstar::oracle::Q4Block*>(W_q4), Y
    );
}

NS_API void ns_rmsnorm_swiglu(
    int M, int D,
    const float* X,
    const float* W,
    const float* Gate,
    const float* Up,
    float* Out,
    float eps
) {
    if (M <= 0 || D <= 0 || !X || !W || !Gate || !Up || !Out) {
        return;
    }
    northstar::kernels::v3::rmsnorm_swiglu(M, D, X, W, Gate, Up, Out, eps);
}

NS_API void ns_rope_inplace(
    int seq_len, int num_heads, int head_dim, int pos_offset,
    float* X,
    float theta
) {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0 || !X) {
        return;
    }
    northstar::kernels::v6::rope_avx2_omp(seq_len, num_heads, head_dim, pos_offset, X, theta);
}

NS_API void ns_flash_gqa_attn(
    int seq_q, int seq_kv,
    int num_heads, int num_kv_heads, int head_dim,
    const float* Q,
    const float* K,
    const float* V,
    float* Out,
    int causal
) {
    if (seq_q <= 0 || seq_kv <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        (num_heads % num_kv_heads) != 0 || !Q || !K || !V || !Out) {
        return;
    }
    northstar::kernels::v6::flash_gqa_attn_avx2_omp(
        seq_q, seq_kv, num_heads, num_kv_heads, head_dim, Q, K, V, Out, causal != 0
    );
}

NS_API void ns_pack_ternary128(
    int N, int K,
    const float* W_fp32,
    void* W_t128_out
) {
    if (N <= 0 || K <= 0 || (K % northstar::oracle::TERNARY_BLOCK_SIZE) != 0 || !W_fp32 || !W_t128_out) {
        return;
    }
    northstar::oracle::pack_ternary128(
        N, K, W_fp32, static_cast<northstar::oracle::TernaryBlock128*>(W_t128_out)
    );
}

NS_API void ns_bitnet_ternary_matmul(
    int M, int N, int K,
    const float* X,
    const void* W_t128,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % northstar::oracle::TERNARY_BLOCK_SIZE) != 0 || !X || !W_t128 || !Y) {
        return;
    }
    northstar::kernels::v15::ternary_matmul_avx2_omp(
        M, N, K, X, static_cast<const northstar::oracle::TernaryBlock128*>(W_t128), Y
    );
}

NS_API void ns_mamba2_step_decode(
    int H, int P, int N,
    const float* X,
    const float* dt,
    const float* A,
    const float* B,
    const float* C,
    const float* D_skip,
    float* h_state,
    float* Y
) {
    if (H <= 0 || P <= 0 || N <= 0 || !X || !dt || !A || !B || !C || !D_skip || !h_state || !Y) {
        return;
    }
    northstar::kernels::v17::mamba2_step_decode_avx2_omp(
        H, P, N, X, B, C, dt, A, D_skip, h_state, Y
    );
}

NS_API int ns_avx2_topk_topp_sample(
    int V,
    const float* logits,
    const int* recent_tokens,
    int n_recent,
    float rep_penalty,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed
) {
    if (V <= 0 || !logits) {
        return -1;
    }
    uint64_t rng_state = seed;
    if (recent_tokens != nullptr && n_recent > 0 && rep_penalty != 1.0f) {
        thread_local std::vector<float> logits_copy;
        logits_copy.assign(logits, logits + static_cast<size_t>(V));
        return northstar::kernels::v22::avx2_topk_topp_sampler_omp(
            V, logits_copy.data(), recent_tokens, n_recent,
            rep_penalty, temperature, top_k, top_p, rng_state, nullptr
        );
    }
    return northstar::kernels::v22::avx2_topk_topp_sampler_omp(
        V, const_cast<float*>(logits), nullptr, 0,
        1.0f, temperature, top_k, top_p, rng_state, nullptr
    );
}

// ============================================================================
// C ABI v4.0 Additions: v39 FP16/BF16, v40 Group-128 AWQ INT4, v41 StreamingLLM
// ============================================================================

NS_API void ns_pack_fp16(
    int N, int K,
    const float* W_fp32,
    uint16_t* W_fp16_out
) {
    if (N <= 0 || K <= 0 || !W_fp32 || !W_fp16_out) {
        return;
    }
    northstar::kernels::v39::pack_fp16(N, K, W_fp32, W_fp16_out);
}

NS_API void ns_fp16_matmul(
    int M, int N, int K,
    const float* X,
    const uint16_t* W_fp16,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_fp16 || !Y) {
        return;
    }
    northstar::kernels::v39::fp16_matmul_avx2_omp(M, N, K, X, W_fp16, Y);
}

NS_API void ns_pack_bf16(
    int N, int K,
    const float* W_fp32,
    uint16_t* W_bf16_out
) {
    if (N <= 0 || K <= 0 || !W_fp32 || !W_bf16_out) {
        return;
    }
    northstar::kernels::v39::pack_bf16(N, K, W_fp32, W_bf16_out);
}

NS_API void ns_bf16_matmul(
    int M, int N, int K,
    const float* X,
    const uint16_t* W_bf16,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_bf16 || !Y) {
        return;
    }
    northstar::kernels::v39::bf16_matmul_avx2_omp(M, N, K, X, W_bf16, Y);
}

NS_API void ns_pack_awq_int4_g128(
    int N, int K,
    const float* W_fp32,
    uint32_t* qweight_out,
    uint16_t* scales_f16_out,
    uint8_t* qzeros_packed_out
) {
    if (N <= 0 || K <= 0 || !W_fp32 || !qweight_out || !scales_f16_out || !qzeros_packed_out) {
        return;
    }
    auto mat = northstar::kernels::v40::pack_awq_int4_g128(N, K, W_fp32);
    std::memcpy(qweight_out, mat.qweight.data(), mat.qweight.size() * sizeof(uint32_t));
    std::memcpy(scales_f16_out, mat.scales_f16.data(), mat.scales_f16.size() * sizeof(uint16_t));
    std::memcpy(qzeros_packed_out, mat.qzeros_packed.data(), mat.qzeros_packed.size() * sizeof(uint8_t));
}

NS_API void ns_awq_int4_g128_matmul(
    int M, int N, int K,
    const float* X,
    const uint32_t* qweight,
    const uint16_t* scales_f16,
    const uint8_t* qzeros_packed,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !qweight || !scales_f16 || !qzeros_packed || !Y) {
        return;
    }
    const int ng = (K + northstar::kernels::v40::AWQ_GROUP_SIZE - 1) / northstar::kernels::v40::AWQ_GROUP_SIZE;
    const int zp_bytes = (ng + 1) / 2;
    northstar::kernels::v40::AwqInt4Matrix mat;
    mat.N = N;
    mat.K = K;
    mat.ng = ng;
    mat.zp_bytes = zp_bytes;
    mat.qweight.assign(qweight, qweight + static_cast<size_t>(N) * ng * 16);
    mat.scales_f16.assign(scales_f16, scales_f16 + static_cast<size_t>(N) * ng);
    mat.qzeros_packed.assign(qzeros_packed, qzeros_packed + static_cast<size_t>(N) * zp_bytes);
    northstar::kernels::v40::awq_int4_g128_matmul_avx2_omp(M, mat, X, Y);
}

NS_API void ns_streaming_sink_attn_step(
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int n_sinks,
    int window_size,
    int stream_pos,
    const float* Q_new,
    const float* K_new,
    const float* V_new,
    float* K_cache,
    float* V_cache,
    float* Out,
    float rope_theta,
    int apply_rope
) {
    if (num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        (num_heads % num_kv_heads) != 0 || n_sinks < 0 || window_size <= 0 ||
        stream_pos < 0 || !Q_new || !K_new || !V_new || !K_cache || !V_cache || !Out) {
        return;
    }
    if (apply_rope != 0 && (head_dim % 2) != 0) {
        return;
    }
    northstar::kernels::v41::streaming_sink_gqa_decode_step_avx2_omp(
        num_heads, num_kv_heads, head_dim, n_sinks, window_size, stream_pos,
        Q_new, K_new, V_new, K_cache, V_cache, Out, rope_theta, apply_rope != 0
    );
}

// ============================================================================
// C ABI v4.1 Additions (v21.0.0): v53 MoE Grouped SwiGLU & v54 Spec Tree-Attn
// ============================================================================

NS_API void ns_moe_grouped_swiglu_fp32(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const float* W_gate_all,
    const float* W_up_all,
    const float* W_down_all,
    float* Y_out
) {
    if (M <= 0 || D <= 0 || FFN <= 0 || E <= 0 || top_k <= 0 || top_k > E ||
        !X || !W_router || !W_gate_all || !W_up_all || !W_down_all || !Y_out) {
        return;
    }
    std::vector<const float*> wg(static_cast<size_t>(E));
    std::vector<const float*> wu(static_cast<size_t>(E));
    std::vector<const float*> wd(static_cast<size_t>(E));
    const size_t stride_gu = static_cast<size_t>(FFN) * D;
    const size_t stride_dn = static_cast<size_t>(D) * FFN;
    for (int e = 0; e < E; ++e) {
        wg[static_cast<size_t>(e)] = W_gate_all + static_cast<size_t>(e) * stride_gu;
        wu[static_cast<size_t>(e)] = W_up_all   + static_cast<size_t>(e) * stride_gu;
        wd[static_cast<size_t>(e)] = W_down_all + static_cast<size_t>(e) * stride_dn;
    }
    northstar::kernels::v53::MoeGroupedWorkspace ws;
    northstar::kernels::v53::moe_grouped_swiglu_fp32_avx2_omp(
        M, D, FFN, E, top_k, X, W_router, wg, wu, wd, Y_out, ws
    );
}

NS_API void ns_spec_tree_attn_flash(
    int H, int KVH, int L_kv, int K_tree, int HD,
    const float* Q,
    const float* K_prefix,
    const float* V_prefix,
    const float* K_tree_kv,
    const float* V_tree_kv,
    const uint8_t* ancestor_mask,
    float* O
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv < 0 || K_tree <= 0 || HD <= 0 ||
        !Q || !K_tree_kv || !V_tree_kv || !ancestor_mask || !O) {
        return;
    }
    if (L_kv > 0 && (!K_prefix || !V_prefix)) {
        return;
    }
    northstar::kernels::v54::spec_tree_attn_flash_mask_avx2_omp(
        H, KVH, L_kv, K_tree, HD,
        Q, K_prefix, V_prefix, K_tree_kv, V_tree_kv, ancestor_mask, O
    );
}

NS_API void ns_verify_spec_tree_exact(
    int K_tree, int V,
    const int* parent,
    const int* token_id,
    const float* target_logits,
    int* accepted_nodes_out,
    int* accepted_tokens_out,
    int* out_num_nodes,
    int* out_num_tokens
) {
    if (out_num_nodes) *out_num_nodes = 0;
    if (out_num_tokens) *out_num_tokens = 0;
    if (K_tree <= 0 || V <= 0 || !parent || !token_id || !target_logits) {
        return;
    }
    auto res = northstar::kernels::v54::verify_spec_tree_exact_avx2(
        K_tree, V, parent, token_id, target_logits
    );
    if (accepted_nodes_out && !res.accepted_nodes.empty()) {
        std::memcpy(accepted_nodes_out, res.accepted_nodes.data(), res.accepted_nodes.size() * sizeof(int));
    }
    if (accepted_tokens_out && !res.accepted_tokens.empty()) {
        std::memcpy(accepted_tokens_out, res.accepted_tokens.data(), res.accepted_tokens.size() * sizeof(int));
    }
    if (out_num_nodes) *out_num_nodes = static_cast<int>(res.accepted_nodes.size());
    if (out_num_tokens) *out_num_tokens = static_cast<int>(res.accepted_tokens.size());
}

// ============================================================================
// C ABI v4.2 Additions (v22.0.0): v55 Split-K Flash-Decoding & v56 Fused KV8
// ============================================================================

NS_API void ns_flash_decode_splitk_fp32(
    int H, int KVH, int L_kv, int HD,
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int num_splits
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv <= 0 || HD <= 0 ||
        !Q || !K || !V || !O) {
        return;
    }
    northstar::kernels::v55::flash_decode_splitk_fp32_avx2_omp(
        H, KVH, L_kv, HD, Q, K, V, O, num_splits
    );
}

NS_API void ns_fused_rope_kv8_append(
    int M, int H, int KVH, int HD,
    const float* X_q,
    const float* X_k,
    const float* X_v,
    const float* W_q,
    const float* W_k,
    const float* cos_table,
    const float* sin_table,
    float eps,
    int cache_pos,
    int max_seq,
    float* Q_out,
    float* K_out_fp32,
    int8_t* K_cache_i8,
    float* K_scales,
    int8_t* V_cache_i8,
    float* V_scales
) {
    if (M <= 0 || H <= 0 || KVH <= 0 || HD <= 0 || (HD % 2) != 0 ||
        cache_pos < 0 || cache_pos + M > max_seq ||
        !X_q || !X_k || !X_v || !W_q || !W_k || !cos_table || !sin_table ||
        !Q_out || !K_cache_i8 || !K_scales || !V_cache_i8 || !V_scales) {
        return;
    }
    northstar::kernels::v56::fused_rope_kv8_append_avx2_omp(
        M, H, KVH, HD,
        X_q, X_k, X_v, W_q, W_k, cos_table, sin_table,
        eps, cache_pos, max_seq,
        Q_out, K_out_fp32, K_cache_i8, K_scales, V_cache_i8, V_scales
    );
}

// ============================================================================
// C ABI v4.3 Additions (v23.0.0): v57 Chunked Mamba-2 SSD & v58 Sparse 2:4 INT8
// ============================================================================

NS_API void ns_mamba2_ssd_chunk_fp32(
    int H, int L, int P, int N,
    const float* X,
    const float* B,
    const float* C,
    const float* a,
    const float* D_skip,
    const float* h_init,
    float* Y,
    float* h_final
) {
    if (H <= 0 || L <= 0 || P <= 0 || N <= 0 || !X || !B || !C || !a || !Y) {
        return;
    }
    northstar::kernels::v57::mamba2_ssd_chunk_fp32_avx2_omp(
        H, L, P, N, X, B, C, a, D_skip, h_init, Y, h_final
    );
}

NS_API void ns_sparse24_int8_gemm(
    int M, int N, int K,
    const float* X,
    const int8_t* values,
    const uint8_t* indices,
    const float* scales,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 4) != 0 ||
        !X || !values || !indices || !scales || !Y) {
        return;
    }
    northstar::kernels::v58::sparse24_int8_gemm_avx2_omp(
        M, N, K, X, values, indices, scales, Y
    );
}

// ============================================================================
// C ABI v4.4 Additions (v24.0.0): v59 Chunked GLA & v60 Paged INT4 KV-Cache Decode
// ============================================================================

NS_API void ns_gla_chunk_attn_fp32(
    int H, int L, int D_k, int D_v,
    const float* Q,
    const float* K,
    const float* V,
    const float* G,
    const float* S_init,
    float* O,
    float* S_final
) {
    if (H <= 0 || L <= 0 || D_k <= 0 || D_v <= 0 || !Q || !K || !V || !G || !O) {
        return;
    }
    northstar::kernels::v59::gla_chunk_attn_fp32_avx2_omp(
        H, L, D_k, D_v, Q, K, V, G, S_init, O, S_final
    );
}

NS_API void ns_paged_kv4_decode_gqa(
    int H, int KVH, int L_kv, int HD, int num_blocks,
    const int32_t* block_table,
    const float* Q,
    const uint8_t* K_blocks_q4,
    const float* K_scales,
    const uint8_t* V_blocks_q4,
    const float* V_scales,
    float* O
) {
    if (H <= 0 || KVH <= 0 || (H % KVH) != 0 || L_kv <= 0 || HD <= 0 || num_blocks <= 0 ||
        !block_table || !Q || !K_blocks_q4 || !K_scales || !V_blocks_q4 || !V_scales || !O) {
        return;
    }
    northstar::kernels::v60::paged_kv4_decode_gqa_avx2_omp(
        H, KVH, L_kv, HD, num_blocks, block_table,
        Q, K_blocks_q4, K_scales, V_blocks_q4, V_scales, O
    );
}

// ============================================================================
// C ABI v4.5 Additions (v25.0.0): v61 MLA & v62 FP8 E4M3 Block-128 GEMM+SwiGLU
// ============================================================================

NS_API void ns_kernel_mla_compressed_kv(
    int H, int S, int d_h, int d_c, int causal,
    const float* Q,
    const float* C_kv,
    const float* W_uk,
    const float* W_uv,
    float* O
) {
    if (H <= 0 || S <= 0 || d_h <= 0 || d_c <= 0 || !Q || !C_kv || !W_uk || !W_uv || !O) {
        return;
    }
    northstar::kernels::v61::mla_compressed_kv_avx2_omp(
        H, S, d_h, d_c, causal, Q, C_kv, W_uk, W_uv, O
    );
}

NS_API void ns_kernel_fp8_e4m3_gemm(
    int M, int N, int K,
    const float* X,
    const uint8_t* W_gate_q8,
    const float* W_gate_scales,
    const uint8_t* W_up_q8,
    const float* W_up_scales,
    float* Y
) {
    if (M <= 0 || N <= 0 || K <= 0 || !X || !W_gate_q8 || !W_gate_scales || !Y) {
        return;
    }
    northstar::kernels::v62::fp8_e4m3_gemm_swiglu_avx2_omp(
        M, N, K, X, W_gate_q8, W_gate_scales, W_up_q8, W_up_scales, Y
    );
}

} // extern "C"
