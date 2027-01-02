#ifndef NORTHSTAR_KERNEL_C_API_H
#define NORTHSTAR_KERNEL_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define NS_API __declspec(dllexport)
#else
#define NS_API __attribute__((visibility("default")))
#endif

// ============================================================================
// NorthStar-Kernel C ABI v4.0 (100% backwards-compatible with v2 & v3)
// ============================================================================

NS_API const char* ns_version(void);
NS_API int ns_abi_version(void);
NS_API int ns_num_threads(void);

// --- v2 / v3 Core Quantization & GEMM ---
NS_API void ns_quantize_q8_0(int N, int K, const float* W_fp32, void* W_q8_out);
NS_API void ns_quantize_q4_0(int N, int K, const float* W_fp32, void* W_q4_out);
NS_API void ns_q8_matmul_exact(int M, int N, int K, const float* X, const void* W_q8, float* Y);
NS_API void ns_q8_matmul_fast(int M, int N, int K, const float* X, const void* W_q8, float* Y);
NS_API void ns_q4_matmul_fast(int M, int N, int K, const float* X, const void* W_q4, float* Y);

// --- v2 / v3 Transformer, BitNet, Mamba-2 & Sampler ---
NS_API void ns_rmsnorm_swiglu(
    int M, int D,
    const float* X, const float* W, const float* Gate, const float* Up,
    float* Out, float eps
);
NS_API void ns_rope_inplace(
    int seq_len, int num_heads, int head_dim, int pos_offset,
    float* X, float theta
);
NS_API void ns_flash_gqa_attn(
    int seq_q, int seq_kv, int num_heads, int num_kv_heads, int head_dim,
    const float* Q, const float* K, const float* V, float* Out, int causal
);
NS_API void ns_pack_ternary128(int N, int K, const float* W_fp32, void* W_t128_out);
NS_API void ns_bitnet_ternary_matmul(int M, int N, int K, const float* X, const void* W_t128, float* Y);
NS_API void ns_mamba2_step_decode(
    int H, int P, int N,
    const float* X, const float* dt, const float* A, const float* B,
    const float* C, const float* D_skip, float* h_state, float* Y
);
NS_API int ns_avx2_topk_topp_sample(
    int V, const float* logits, const int* recent_tokens, int n_recent,
    float rep_penalty, float temperature, int top_k, float top_p, uint64_t seed
);

// --- v4.0 Additions: v39 FP16/BF16, v40 Group-128 AWQ INT4, v41 StreamingLLM ---
NS_API void ns_pack_fp16(int N, int K, const float* W_fp32, uint16_t* W_fp16_out);
NS_API void ns_fp16_matmul(int M, int N, int K, const float* X, const uint16_t* W_fp16, float* Y);

NS_API void ns_pack_bf16(int N, int K, const float* W_fp32, uint16_t* W_bf16_out);
NS_API void ns_bf16_matmul(int M, int N, int K, const float* X, const uint16_t* W_bf16, float* Y);

// Group-128 AWQ INT4:
//   ng = (K + 127) / 128, zp_bytes = (ng + 1) / 2
//   qweight:       [N * ng * 16] uint32_t
//   scales_f16:    [N * ng]      uint16_t (IEEE-754 FP16)
//   qzeros_packed: [N * zp_bytes] uint8_t (2 x 4-bit unsigned zero-points per byte)
NS_API void ns_pack_awq_int4_g128(
    int N, int K,
    const float* W_fp32,
    uint32_t* qweight_out,
    uint16_t* scales_f16_out,
    uint8_t* qzeros_packed_out
);
NS_API void ns_awq_int4_g128_matmul(
    int M, int N, int K,
    const float* X,
    const uint32_t* qweight,
    const uint16_t* scales_f16,
    const uint8_t* qzeros_packed,
    float* Y
);

// StreamingLLM Sink-Token + Sliding-Window Ring-Buffer GQA Decode Step:
//   K_cache, V_cache: [num_kv_heads, n_sinks + window_size, head_dim]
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
);

// --- v4.1 Additions (v21.0.0): v53 Top-K MoE Grouped SwiGLU & v54 Speculative Tree-Attention ---
// Contiguous expert layouts:
//   W_gate_all: [E, FFN, D], W_up_all: [E, FFN, D], W_down_all: [E, D, FFN]
NS_API void ns_moe_grouped_swiglu_fp32(
    int M, int D, int FFN, int E, int top_k,
    const float* X,
    const float* W_router,
    const float* W_gate_all,
    const float* W_up_all,
    const float* W_down_all,
    float* Y_out
);

// Flash-style online-softmax Speculative Decoding Tree-Attention:
//   Q: [H, K_tree, HD], K_prefix/V_prefix: [KVH, L_kv, HD],
//   K_tree_kv/V_tree_kv: [KVH, K_tree, HD], ancestor_mask: [K_tree, K_tree] uint8,
//   O: [H, K_tree, HD]
NS_API void ns_spec_tree_attn_flash(
    int H, int KVH, int L_kv, int K_tree, int HD,
    const float* Q,
    const float* K_prefix,
    const float* V_prefix,
    const float* K_tree_kv,
    const float* V_tree_kv,
    const uint8_t* ancestor_mask,
    float* O
);

// Exact greedy longest-accepted-prefix speculative tree verifier:
//   accepted_nodes_out:  capacity >= K_tree
//   accepted_tokens_out: capacity >= K_tree + 1
NS_API void ns_verify_spec_tree_exact(
    int K_tree, int V,
    const int* parent,
    const int* token_id,
    const float* target_logits,
    int* accepted_nodes_out,
    int* accepted_tokens_out,
    int* out_num_nodes,
    int* out_num_tokens
);

// --- v4.2 Additions (v22.0.0): v55 Split-K Flash-Decoding GQA & v56 Fused RoPE + INT8 KV-Cache Append ---
// Split-K Flash-Decoding Long-Context GQA (batch=1):
//   Q: [H, HD], K: [KVH, L_kv, HD], V: [KVH, L_kv, HD], O: [H, HD]
//   num_splits <= 0 auto-selects optimal Split-K parallelism across OpenMP threads.
NS_API void ns_flash_decode_splitk_fp32(
    int H, int KVH, int L_kv, int HD,
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int num_splits
);

// Single-Pass Fused RMSNorm + Half-Split RoPE + Per-Head INT8 Symmetric KV-Cache Append:
//   X_q: [M, H*HD], X_k: [M, KVH*HD], X_v: [M, KVH*HD], W_q: [H*HD], W_k: [KVH*HD]
//   cos_table/sin_table: [M, HD/2]
//   Q_out: [M, H*HD], K_out_fp32: optional [M, KVH*HD] (nullable)
//   K_cache_i8/V_cache_i8: [KVH, max_seq, HD], K_scales/V_scales: [KVH, max_seq]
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
);

// --- v4.3 Additions (v23.0.0): v57 Chunked Mamba-2 SSD & v58 Structured 2:4 Sparse INT8 GEMM ---
// Chunked State-Space Dual (SSD / Mamba-2, Q=64):
//   X: [H, L, P], B: [H, L, N], C: [H, L, N], a: [H, L],
//   D_skip: optional [H] (nullable), h_init: optional [H, N, P] (nullable),
//   Y: [H, L, P], h_final: optional [H, N, P] (nullable)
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
);

// Structured 2:4 Sparse INT8 Quantized MatMul (5 bits/weight = 6.4x vs FP32):
//   X: [M, K], values: [N, K/2] int8_t, indices: [N, (K/4 + 1) / 2] uint8_t,
//   scales: [N] float, Y: [M, N] float (K must be divisible by 4)
NS_API void ns_sparse24_int8_gemm(
    int M, int N, int K,
    const float* X,
    const int8_t* values,
    const uint8_t* indices,
    const float* scales,
    float* Y
);

// --- v4.4 Additions (v24.0.0): v59 Chunked GLA & v60 Paged INT4 Group-32 KV-Cache Decode ---
// Chunked Gated Linear Attention (GLA / RetNet, Q=64):
//   Q: [H, L, D_k], K: [H, L, D_k], V: [H, L, D_v], G: [H, L, D_k],
//   S_init: optional [H, D_k, D_v] (nullable), O: [H, L, D_v],
//   S_final: optional [H, D_k, D_v] (nullable)
NS_API void ns_gla_chunk_attn_fp32(
    int H, int L, int D_k, int D_v,
    const float* Q,
    const float* K,
    const float* V,
    const float* G,
    const float* S_init,
    float* O,
    float* S_final
);

// Paged INT4 Group-32 KV-Cache GQA Decode (block_size=16, 6.4x RAM compression vs FP32):
//   block_table: [ceil(L_kv / 16)] int32_t
//   Q: [H, HD], O: [H, HD]
//   K_blocks_q4, V_blocks_q4: [num_blocks, KVH, 16, ((HD + 31) / 32) * 16] uint8_t
//   K_scales,    V_scales:    [num_blocks, KVH, 16,  (HD + 31) / 32]       float
NS_API void ns_paged_kv4_decode_gqa(
    int H, int KVH, int L_kv, int HD, int num_blocks,
    const int32_t* block_table,
    const float* Q,
    const uint8_t* K_blocks_q4,
    const float* K_scales,
    const uint8_t* V_blocks_q4,
    const float* V_scales,
    float* O
);

// --- v4.5 Additions (v25.0.0): v61 Multi-Head Latent Attention & v62 FP8 E4M3 Block-128 GEMM+SwiGLU ---
// Multi-Head Latent Attention (MLA — Compressed KV Latent Cache, absorbed-weight exact):
//   Q: [H, S, d_h], C_kv: [S, d_c], W_uk: [H, d_h, d_c], W_uv: [H, d_h, d_c], O: [H, S, d_h]
//   causal: 1 for causal mask (j <= i), 0 for full attention
NS_API void ns_kernel_mla_compressed_kv(
    int H, int S, int d_h, int d_c, int causal,
    const float* Q,
    const float* C_kv,
    const float* W_uk,
    const float* W_uv,
    float* O
);

// OCP FP8 (E4M3fn) Block-128 Scaled GEMM / Fused SwiGLU MLP:
//   X: [M, K], W_gate_q8: [N, K] uint8_t, W_gate_scales: [N, ceil(K/128)] float, Y: [M, N]
//   W_up_q8 / W_up_scales: optional (nullable); if non-null, computes fused SiLU(X W_gate^T) * (X W_up^T)
NS_API void ns_kernel_fp8_e4m3_gemm(
    int M, int N, int K,
    const float* X,
    const uint8_t* W_gate_q8,
    const float* W_gate_scales,
    const uint8_t* W_up_q8,
    const float* W_up_scales,
    float* Y
);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // NORTHSTAR_KERNEL_C_API_H
