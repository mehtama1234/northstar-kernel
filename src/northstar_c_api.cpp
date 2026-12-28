// NorthStar-Kernel v3.0 C ABI Shared Library Interface (ABI v3, 100% v2.0 backwards compatible)
// Exposes verified AVX2+FMA+OpenMP C++ kernels via extern "C" for zero-dependency
// Python ctypes (and any FFI consumer) integration.

#include "../oracle/oracle_q4.hpp"
#include "../oracle/oracle_ternary.hpp"
#include "../kernels/v3_avx2_omp.hpp"
#include "../kernels/v5_avx2_l2_dp.hpp"
#include "../kernels/v6_flash_attn_rope.hpp"
#include "../kernels/v15_bitnet_ternary.hpp"
#include "../kernels/v17_mamba2_ssd.hpp"
#include "../kernels/v22_avx2_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>

#define NS_API __attribute__((visibility("default")))

extern "C" {

NS_API const char* ns_version() {
    return "2.0.0";
}

NS_API int ns_abi_version() {
    return 3;
}

NS_API int ns_num_threads() {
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

} // extern "C"
