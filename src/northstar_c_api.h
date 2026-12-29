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

#ifdef __cplusplus
} // extern "C"
#endif

#endif // NORTHSTAR_KERNEL_C_API_H
