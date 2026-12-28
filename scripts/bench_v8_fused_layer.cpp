// End-to-End Llama-3-3B Transformer Layer Benchmark: v8 Fused QKV/FFN vs v5+v6 Unfused vs OpenBLAS FP32
// Dimensions: D=3072, FFN=8192, num_heads=24, num_kv_heads=8, head_dim=128 (kv_dim=1024)
// Compares:
//   1) baseline_openblas_fp32 : Pre-dequantized FP32 OpenBLAS + naive 3-pass GQA + scalar RMSNorm/RoPE/SwiGLU
//   2) v5_v6_unfused_q8 / q4  : v5 Q8_0/Q4_0 L2-DP + v6 RoPE + v6 FlashAttention + separate RMSNorm/SwiGLU/Residual
//   3) v8_fused_q8_layer      : v8 fused RMSNorm+Quant + fused QKV + v6 RoPE/FlashAttn + fused Gate+Up+SwiGLU + fused Residual Wo/Wd
//   4) v8_fused_q4_layer      : v8 fused RMSNorm+Quant + fused QKV + v6 RoPE/FlashAttn + fused Gate+Up+SwiGLU + fused Residual Wo/Wd

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_q4.hpp"
#include "../oracle/oracle_attn.hpp"
#include "../baselines/openblas_baseline.hpp"
#include "../kernels/v5_avx2_l2_dp.hpp"
#include "../kernels/v6_flash_attn_rope.hpp"
#include "../kernels/v8_fused_qkv_ffn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace northstar::oracle;
using namespace northstar::baselines;
using namespace northstar::kernels;

static inline void rmsnorm_avx2_omp(int M, int D, const float* X, const float* W, float* Out, float eps = 1e-5f) {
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
        float s = v1::hsum256_ps(ss);
        for (; d < D; ++d) s += xr[d] * xr[d];
        float inv = 1.0f / std::sqrt(s / static_cast<float>(D) + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        for (d = 0; d + 8 <= D; d += 8) {
            _mm256_storeu_ps(orow + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv), _mm256_loadu_ps(W + d)));
        }
        for (; d < D; ++d) orow[d] = xr[d] * inv * W[d];
    }
}

static inline void swiglu_avx2_omp(int M, int FFN, const float* Gate, const float* Up, float* Out) {
    const size_t total = static_cast<size_t>(M) * FFN;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    #pragma omp parallel for schedule(static) if(total >= 16384)
    for (size_t i = 0; i < total; i += 8) {
        __m256 g = _mm256_loadu_ps(Gate + i);
        __m256 u = _mm256_loadu_ps(Up + i);
        __m256 denom = _mm256_add_ps(one, v1::avx2_exp_ps(_mm256_xor_ps(g, neg_zero)));
        _mm256_storeu_ps(Out + i, _mm256_mul_ps(_mm256_div_ps(g, denom), u));
    }
}

static inline void add_residual_avx2_omp(size_t n, float* a, const float* b) {
    #pragma omp parallel for schedule(static) if(n >= 16384)
    for (size_t i = 0; i < n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
}

static inline void rmsnorm_scalar(int M, int D, const float* X, const float* W, float* Out, float eps = 1e-5f) {
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* orow = Out + static_cast<size_t>(m) * D;
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += xr[d] * xr[d];
        float inv = 1.0f / std::sqrt(s / static_cast<float>(D) + eps);
        for (int d = 0; d < D; ++d) orow[d] = xr[d] * inv * W[d];
    }
}

static inline void swiglu_scalar(int M, int FFN, const float* Gate, const float* Up, float* Out) {
    const size_t total = static_cast<size_t>(M) * FFN;
    for (size_t i = 0; i < total; ++i) {
        float g = Gate[i];
        Out[i] = (g / (1.0f + std::exp(-g))) * Up[i];
    }
}

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup = 2, int iters = 7) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t;
    t.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

struct AccuracyStats {
    double nrmse;
    double max_abs_diff;
    bool all_finite;
};

AccuracyStats compute_accuracy(const std::vector<float>& cand, const std::vector<float>& ref) {
    double sq_err = 0.0, sq_ref = 0.0, max_diff = 0.0;
    bool ok = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(cand[i])) ok = false;
        double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        sq_err += d * d;
        sq_ref += static_cast<double>(ref[i]) * ref[i];
        max_diff = std::max(max_diff, std::abs(d));
    }
    return {std::sqrt(sq_err / std::max(sq_ref, 1e-12)), max_diff, ok};
}

int main() {
    constexpr int D = 3072;
    constexpr int FFN = 8192;
    constexpr int H = 24;
    constexpr int KVH = 8;
    constexpr int HD = 128;
    constexpr int KVD = KVH * HD; // 1024
    constexpr int LAYERS = 28;    // Llama-3-3B total layers

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist_f(-0.5f, 0.5f);
    std::uniform_int_distribution<int> dist_i8(-127, 127);
    std::uniform_int_distribution<int> dist_i4(-8, 7);

    auto make_q8 = [&](int N, int K) {
        std::vector<Q8Block> w(static_cast<size_t>(N) * (K / 32));
        for (auto& b : w) {
            b.scale = 0.002f * (0.5f + std::abs(dist_f(rng)));
            for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(dist_i8(rng));
        }
        return w;
    };
    auto make_q4 = [&](int N, int K) {
        std::vector<Q4Block> w(static_cast<size_t>(N) * (K / 32));
        for (auto& b : w) {
            int8_t q[32];
            for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(dist_i4(rng));
            b = pack_q4_block(0.02f * (0.5f + std::abs(dist_f(rng))), q);
        }
        return w;
    };

    // Allocate 7 Llama-3-3B projections in Q8, Q4, and pre-dequantized FP32
    auto Wq_q8 = make_q8(D, D), Wk_q8 = make_q8(KVD, D), Wv_q8 = make_q8(KVD, D), Wo_q8 = make_q8(D, D);
    auto Wg_q8 = make_q8(FFN, D), Wu_q8 = make_q8(FFN, D), Wd_q8 = make_q8(D, FFN);

    auto Wq_q4 = make_q4(D, D), Wk_q4 = make_q4(KVD, D), Wv_q4 = make_q4(KVD, D), Wo_q4 = make_q4(D, D);
    auto Wg_q4 = make_q4(FFN, D), Wu_q4 = make_q4(FFN, D), Wd_q4 = make_q4(D, FFN);

    std::vector<float> Wq_f(D*D), Wk_f(KVD*D), Wv_f(KVD*D), Wo_f(D*D), Wg_f(FFN*D), Wu_f(FFN*D), Wd_f(D*FFN);
    dequant_q8_to_fp32(D, D, Wq_q8.data(), Wq_f.data());
    dequant_q8_to_fp32(KVD, D, Wk_q8.data(), Wk_f.data());
    dequant_q8_to_fp32(KVD, D, Wv_q8.data(), Wv_f.data());
    dequant_q8_to_fp32(D, D, Wo_q8.data(), Wo_f.data());
    dequant_q8_to_fp32(FFN, D, Wg_q8.data(), Wg_f.data());
    dequant_q8_to_fp32(FFN, D, Wu_q8.data(), Wu_f.data());
    dequant_q8_to_fp32(D, FFN, Wd_q8.data(), Wd_f.data());

    std::vector<float> Wq_f4(D*D), Wk_f4(KVD*D), Wv_f4(KVD*D), Wo_f4(D*D), Wg_f4(FFN*D), Wu_f4(FFN*D), Wd_f4(D*FFN);
    dequant_q4_to_fp32(D, D, Wq_q4.data(), Wq_f4.data());
    dequant_q4_to_fp32(KVD, D, Wk_q4.data(), Wk_f4.data());
    dequant_q4_to_fp32(KVD, D, Wv_q4.data(), Wv_f4.data());
    dequant_q4_to_fp32(D, D, Wo_q4.data(), Wo_f4.data());
    dequant_q4_to_fp32(FFN, D, Wg_q4.data(), Wg_f4.data());
    dequant_q4_to_fp32(FFN, D, Wu_q4.data(), Wu_f4.data());
    dequant_q4_to_fp32(D, FFN, Wd_q4.data(), Wd_f4.data());

    std::vector<float> norm1_w(D, 1.0f), norm2_w(D, 1.0f);

    struct Scenario { std::string name; int M; int kv_len; bool causal; int pos_off; };
    std::vector<Scenario> scenarios = {
        {"decode_m1_kv1024", 1, 1024, false, 1023},
        {"prefill_m32_kv32", 32, 32, true, 0},
        {"prefill_m64_kv64", 64, 64, true, 0},
    };

    std::cout << "=== Llama-3-3B Layer: v8 Fused QKV/FFN vs v5+v6 Unfused vs OpenBLAS FP32 (threads="
              << omp_get_max_threads() << ") ===\n";

    std::ofstream jf("/home/antigravity/northstar-kernel/results/leaderboard_v8_fused_layer_4t.json");
    jf << "{\n  \"model\": \"Llama-3-3B (1-layer measured, 28-layer projected)\",\n"
       << "  \"kernel_track\": \"v8_fused_qkv_ffn\",\n"
       << "  \"threads\": " << omp_get_max_threads() << ",\n"
       << "  \"scenarios\": [\n";

    bool all_verified = true;

    for (size_t si = 0; si < scenarios.size(); ++si) {
        const auto& sc = scenarios[si];
        const int M = sc.M, kv_len = sc.kv_len;

        std::vector<float> X(static_cast<size_t>(M) * D);
        std::vector<float> K_cache(static_cast<size_t>(kv_len) * KVD);
        std::vector<float> V_cache(static_cast<size_t>(kv_len) * KVD);
        for (auto& v : X) v = dist_f(rng);
        for (auto& v : K_cache) v = dist_f(rng);
        for (auto& v : V_cache) v = dist_f(rng);

        // Shared buffers for baseline and v5+v6 unfused
        std::vector<float> h_norm(M * D), Q(M * D), K_cur(M * KVD), V_cur(M * KVD), attn_out(M * D), o_proj(M * D);
        std::vector<float> gate(M * FFN), up(M * FFN), ffn_act(M * FFN), down(M * D);

        // Compact pre-quantized scratch buffers for v8 (NO h_norm, NO gate, NO up, NO o_proj, NO down!)
        std::vector<Q8Block> X_q8_buf(static_cast<size_t>(M) * (FFN / 32));
        std::vector<float> X_bias_buf(static_cast<size_t>(M) * (FFN / 32));

        std::vector<float> out_base_q8(M * D), out_base_q4(M * D);
        std::vector<float> out_v5v6_q8(M * D), out_v5v6_q4(M * D);
        std::vector<float> out_v8_q8(M * D),   out_v8_q4(M * D);

        auto run_baseline = [&](const float* Wq, const float* Wk, const float* Wv, const float* Wo,
                                const float* Wg, const float* Wu, const float* Wd, std::vector<float>& out) {
            out = X;
            rmsnorm_scalar(M, D, out.data(), norm1_w.data(), h_norm.data());
            openblas_fp32_matmul(M, D, D, h_norm.data(), Wq, Q.data());
            openblas_fp32_matmul(M, KVD, D, h_norm.data(), Wk, K_cur.data());
            openblas_fp32_matmul(M, KVD, D, h_norm.data(), Wv, V_cur.data());
            ref_rope_inplace(M, H, HD, sc.pos_off, Q.data());
            ref_rope_inplace(M, KVH, HD, sc.pos_off, K_cur.data());
            const float* K_use = (M == 1) ? K_cache.data() : K_cur.data();
            const float* V_use = (M == 1) ? V_cache.data() : V_cur.data();
            naive_gqa_attention_fp32(M, kv_len, H, KVH, HD, Q.data(), K_use, V_use, attn_out.data(), sc.causal);
            openblas_fp32_matmul(M, D, D, attn_out.data(), Wo, o_proj.data());
            for (size_t i = 0; i < out.size(); ++i) out[i] += o_proj[i];
            rmsnorm_scalar(M, D, out.data(), norm2_w.data(), h_norm.data());
            openblas_fp32_matmul(M, FFN, D, h_norm.data(), Wg, gate.data());
            openblas_fp32_matmul(M, FFN, D, h_norm.data(), Wu, up.data());
            swiglu_scalar(M, FFN, gate.data(), up.data(), ffn_act.data());
            openblas_fp32_matmul(M, D, FFN, ffn_act.data(), Wd, down.data());
            for (size_t i = 0; i < out.size(); ++i) out[i] += down[i];
        };

        auto run_v5v6_q8 = [&]() {
            out_v5v6_q8 = X;
            rmsnorm_avx2_omp(M, D, out_v5v6_q8.data(), norm1_w.data(), h_norm.data());
            v5::q8_matmul_l2_dp(M, D, D, h_norm.data(), Wq_q8.data(), Q.data());
            v5::q8_matmul_l2_dp(M, KVD, D, h_norm.data(), Wk_q8.data(), K_cur.data());
            v5::q8_matmul_l2_dp(M, KVD, D, h_norm.data(), Wv_q8.data(), V_cur.data());
            v6::rope_avx2_omp(M, H, HD, sc.pos_off, Q.data());
            v6::rope_avx2_omp(M, KVH, HD, sc.pos_off, K_cur.data());
            const float* K_use = (M == 1) ? K_cache.data() : K_cur.data();
            const float* V_use = (M == 1) ? V_cache.data() : V_cur.data();
            v6::flash_gqa_attn_avx2_omp(M, kv_len, H, KVH, HD, Q.data(), K_use, V_use, attn_out.data(), sc.causal);
            v5::q8_matmul_l2_dp(M, D, D, attn_out.data(), Wo_q8.data(), o_proj.data());
            add_residual_avx2_omp(out_v5v6_q8.size(), out_v5v6_q8.data(), o_proj.data());
            rmsnorm_avx2_omp(M, D, out_v5v6_q8.data(), norm2_w.data(), h_norm.data());
            v5::q8_matmul_l2_dp(M, FFN, D, h_norm.data(), Wg_q8.data(), gate.data());
            v5::q8_matmul_l2_dp(M, FFN, D, h_norm.data(), Wu_q8.data(), up.data());
            swiglu_avx2_omp(M, FFN, gate.data(), up.data(), ffn_act.data());
            v5::q8_matmul_l2_dp(M, D, FFN, ffn_act.data(), Wd_q8.data(), down.data());
            add_residual_avx2_omp(out_v5v6_q8.size(), out_v5v6_q8.data(), down.data());
        };

        auto run_v5v6_q4 = [&]() {
            out_v5v6_q4 = X;
            rmsnorm_avx2_omp(M, D, out_v5v6_q4.data(), norm1_w.data(), h_norm.data());
            v5::q4_matmul_avx2_dp(M, D, D, h_norm.data(), Wq_q4.data(), Q.data());
            v5::q4_matmul_avx2_dp(M, KVD, D, h_norm.data(), Wk_q4.data(), K_cur.data());
            v5::q4_matmul_avx2_dp(M, KVD, D, h_norm.data(), Wv_q4.data(), V_cur.data());
            v6::rope_avx2_omp(M, H, HD, sc.pos_off, Q.data());
            v6::rope_avx2_omp(M, KVH, HD, sc.pos_off, K_cur.data());
            const float* K_use = (M == 1) ? K_cache.data() : K_cur.data();
            const float* V_use = (M == 1) ? V_cache.data() : V_cur.data();
            v6::flash_gqa_attn_avx2_omp(M, kv_len, H, KVH, HD, Q.data(), K_use, V_use, attn_out.data(), sc.causal);
            v5::q4_matmul_avx2_dp(M, D, D, attn_out.data(), Wo_q4.data(), o_proj.data());
            add_residual_avx2_omp(out_v5v6_q4.size(), out_v5v6_q4.data(), o_proj.data());
            rmsnorm_avx2_omp(M, D, out_v5v6_q4.data(), norm2_w.data(), h_norm.data());
            v5::q4_matmul_avx2_dp(M, FFN, D, h_norm.data(), Wg_q4.data(), gate.data());
            v5::q4_matmul_avx2_dp(M, FFN, D, h_norm.data(), Wu_q4.data(), up.data());
            swiglu_avx2_omp(M, FFN, gate.data(), up.data(), ffn_act.data());
            v5::q4_matmul_avx2_dp(M, D, FFN, ffn_act.data(), Wd_q4.data(), down.data());
            add_residual_avx2_omp(out_v5v6_q4.size(), out_v5v6_q4.data(), down.data());
        };

        auto run_v8_q8 = [&]() {
            out_v8_q8 = X;
            v8::fused_rmsnorm_quant_x_q8<false>(M, D, out_v8_q8.data(), norm1_w.data(), X_q8_buf.data());
            v8::fused_qkv_q8_dp(M, D, D, KVD, KVD, X_q8_buf.data(),
                                Wq_q8.data(), Wk_q8.data(), Wv_q8.data(),
                                Q.data(), K_cur.data(), V_cur.data());
            v6::rope_avx2_omp(M, H, HD, sc.pos_off, Q.data());
            v6::rope_avx2_omp(M, KVH, HD, sc.pos_off, K_cur.data());
            const float* K_use = (M == 1) ? K_cache.data() : K_cur.data();
            const float* V_use = (M == 1) ? V_cache.data() : V_cur.data();
            v6::flash_gqa_attn_avx2_omp(M, kv_len, H, KVH, HD, Q.data(), K_use, V_use, attn_out.data(), sc.causal);
            v8::q8_matmul_residual_add_dp(M, D, D, attn_out.data(), Wo_q8.data(), out_v8_q8.data(), X_q8_buf.data());
            v8::fused_rmsnorm_quant_x_q8<false>(M, D, out_v8_q8.data(), norm2_w.data(), X_q8_buf.data());
            v8::fused_gate_up_swiglu_q8_dp(M, FFN, D, X_q8_buf.data(), Wg_q8.data(), Wu_q8.data(), ffn_act.data());
            v8::q8_matmul_residual_add_dp(M, D, FFN, ffn_act.data(), Wd_q8.data(), out_v8_q8.data(), X_q8_buf.data());
        };

        auto run_v8_q4 = [&]() {
            out_v8_q4 = X;
            v8::fused_rmsnorm_quant_x_q8<true>(M, D, out_v8_q4.data(), norm1_w.data(), X_q8_buf.data(), X_bias_buf.data());
            v8::fused_qkv_q4_dp(M, D, D, KVD, KVD, X_q8_buf.data(), X_bias_buf.data(),
                                Wq_q4.data(), Wk_q4.data(), Wv_q4.data(),
                                Q.data(), K_cur.data(), V_cur.data());
            v6::rope_avx2_omp(M, H, HD, sc.pos_off, Q.data());
            v6::rope_avx2_omp(M, KVH, HD, sc.pos_off, K_cur.data());
            const float* K_use = (M == 1) ? K_cache.data() : K_cur.data();
            const float* V_use = (M == 1) ? V_cache.data() : V_cur.data();
            v6::flash_gqa_attn_avx2_omp(M, kv_len, H, KVH, HD, Q.data(), K_use, V_use, attn_out.data(), sc.causal);
            v8::q4_matmul_residual_add_dp(M, D, D, attn_out.data(), Wo_q4.data(), out_v8_q4.data(), X_q8_buf.data(), X_bias_buf.data());
            v8::fused_rmsnorm_quant_x_q8<true>(M, D, out_v8_q4.data(), norm2_w.data(), X_q8_buf.data(), X_bias_buf.data());
            v8::fused_gate_up_swiglu_q4_dp(M, FFN, D, X_q8_buf.data(), X_bias_buf.data(), Wg_q4.data(), Wu_q4.data(), ffn_act.data());
            v8::q4_matmul_residual_add_dp(M, D, FFN, ffn_act.data(), Wd_q4.data(), out_v8_q4.data(), X_q8_buf.data(), X_bias_buf.data());
        };

        // 1. Correctness verification against baseline_openblas_fp32 and v5+v6
        run_baseline(Wq_f.data(), Wk_f.data(), Wv_f.data(), Wo_f.data(), Wg_f.data(), Wu_f.data(), Wd_f.data(), out_base_q8);
        run_v5v6_q8();
        run_v8_q8();
        auto acc_v5v6_q8 = compute_accuracy(out_v5v6_q8, out_base_q8);
        auto acc_v8_q8   = compute_accuracy(out_v8_q8, out_base_q8);
        auto diff_q8     = compute_accuracy(out_v8_q8, out_v5v6_q8);

        run_baseline(Wq_f4.data(), Wk_f4.data(), Wv_f4.data(), Wo_f4.data(), Wg_f4.data(), Wu_f4.data(), Wd_f4.data(), out_base_q4);
        run_v5v6_q4();
        run_v8_q4();
        auto acc_v5v6_q4 = compute_accuracy(out_v5v6_q4, out_base_q4);
        auto acc_v8_q4   = compute_accuracy(out_v8_q4, out_base_q4);
        auto diff_q4     = compute_accuracy(out_v8_q4, out_v5v6_q4);

        if (!acc_v8_q8.all_finite || !acc_v8_q4.all_finite) {
            std::cerr << "ERROR: Non-finite values detected in " << sc.name << "!\n";
            all_verified = false;
        }

        // 2. Median Latency Benchmarks
        int iters = (M == 1) ? 9 : 7;
        double ms_base    = measure_median_ms([&]() { run_baseline(Wq_f.data(), Wk_f.data(), Wv_f.data(), Wo_f.data(), Wg_f.data(), Wu_f.data(), Wd_f.data(), out_base_q8); }, 2, iters);
        double ms_v5v6_q8 = measure_median_ms(run_v5v6_q8, 2, iters);
        double ms_v5v6_q4 = measure_median_ms(run_v5v6_q4, 2, iters);
        double ms_v8_q8   = measure_median_ms(run_v8_q8,   2, iters);
        double ms_v8_q4   = measure_median_ms(run_v8_q4,   2, iters);

        double tok_base    = (M * 1000.0) / (ms_base * LAYERS);
        double tok_v5v6_q8 = (M * 1000.0) / (ms_v5v6_q8 * LAYERS);
        double tok_v5v6_q4 = (M * 1000.0) / (ms_v5v6_q4 * LAYERS);
        double tok_v8_q8   = (M * 1000.0) / (ms_v8_q8 * LAYERS);
        double tok_v8_q4   = (M * 1000.0) / (ms_v8_q4 * LAYERS);

        std::cout << "\n[" << sc.name << "] (M=" << M << ", kv_len=" << kv_len << ")\n"
                  << "  baseline_openblas_fp32 : " << std::fixed << std::setprecision(3) << std::setw(8) << ms_base    << " ms | 28L: " << std::setprecision(2) << std::setw(6) << tok_base    << " tok/s\n"
                  << "  v5_v6_unfused_q8       : " << std::setprecision(3) << std::setw(8) << ms_v5v6_q8 << " ms | 28L: " << std::setprecision(2) << std::setw(6) << tok_v5v6_q8 << " tok/s | vs FP32: " << (ms_base / ms_v5v6_q8) << "x | NRMSE=" << std::scientific << std::setprecision(2) << acc_v5v6_q8.nrmse << "\n"
                  << "  v8_fused_q8_layer      : " << std::fixed << std::setprecision(3) << std::setw(8) << ms_v8_q8   << " ms | 28L: " << std::setprecision(2) << std::setw(6) << tok_v8_q8   << " tok/s | vs FP32: " << (ms_base / ms_v8_q8)   << "x | vs v5+v6: " << (ms_v5v6_q8 / ms_v8_q8) << "x | NRMSE=" << std::scientific << std::setprecision(2) << acc_v8_q8.nrmse << " (vs v5+v6 max_diff=" << diff_q8.max_abs_diff << ")\n"
                  << "  v5_v6_unfused_q4       : " << std::fixed << std::setprecision(3) << std::setw(8) << ms_v5v6_q4 << " ms | 28L: " << std::setprecision(2) << std::setw(6) << tok_v5v6_q4 << " tok/s | vs FP32: " << (ms_base / ms_v5v6_q4) << "x | NRMSE=" << std::scientific << std::setprecision(2) << acc_v5v6_q4.nrmse << "\n"
                  << "  v8_fused_q4_layer      : " << std::fixed << std::setprecision(3) << std::setw(8) << ms_v8_q4   << " ms | 28L: " << std::setprecision(2) << std::setw(6) << tok_v8_q4   << " tok/s | vs FP32: " << (ms_base / ms_v8_q4)   << "x | vs v5+v6: " << (ms_v5v6_q4 / ms_v8_q4) << "x | NRMSE=" << std::scientific << std::setprecision(2) << acc_v8_q4.nrmse << " (vs v5+v6 max_diff=" << diff_q4.max_abs_diff << ")\n";

        jf << "    {\n"
           << "      \"scenario\": \"" << sc.name << "\",\n"
           << "      \"M\": " << M << ",\n"
           << "      \"kv_len\": " << kv_len << ",\n"
           << "      \"baseline_openblas_fp32_ms\": " << std::fixed << std::setprecision(3) << ms_base << ",\n"
           << "      \"v5_v6_unfused_q8_ms\": " << ms_v5v6_q8 << ",\n"
           << "      \"v5_v6_unfused_q4_ms\": " << ms_v5v6_q4 << ",\n"
           << "      \"v8_fused_q8_ms\": " << ms_v8_q8 << ",\n"
           << "      \"v8_fused_q4_ms\": " << ms_v8_q4 << ",\n"
           << "      \"speedup_v8_q8_vs_fp32\": " << std::setprecision(3) << (ms_base / ms_v8_q8) << ",\n"
           << "      \"speedup_v8_q8_vs_v5v6\": " << (ms_v5v6_q8 / ms_v8_q8) << ",\n"
           << "      \"speedup_v8_q4_vs_fp32\": " << (ms_base / ms_v8_q4) << ",\n"
           << "      \"speedup_v8_q4_vs_v5v6\": " << (ms_v5v6_q4 / ms_v8_q4) << ",\n"
           << "      \"proj_28L_tok_s_base\": " << std::setprecision(2) << tok_base << ",\n"
           << "      \"proj_28L_tok_s_v5v6_q8\": " << tok_v5v6_q8 << ",\n"
           << "      \"proj_28L_tok_s_v5v6_q4\": " << tok_v5v6_q4 << ",\n"
           << "      \"proj_28L_tok_s_v8_q8\": " << tok_v8_q8 << ",\n"
           << "      \"proj_28L_tok_s_v8_q4\": " << tok_v8_q4 << ",\n"
           << "      \"nrmse_v5v6_q8\": " << std::scientific << std::setprecision(3) << acc_v5v6_q8.nrmse << ",\n"
           << "      \"nrmse_v8_q8\": " << acc_v8_q8.nrmse << ",\n"
           << "      \"nrmse_v5v6_q4\": " << acc_v5v6_q4.nrmse << ",\n"
           << "      \"nrmse_v8_q4\": " << acc_v8_q4.nrmse << ",\n"
           << "      \"v8_vs_v5v6_max_diff_q8\": " << diff_q8.max_abs_diff << ",\n"
           << "      \"v8_vs_v5v6_max_diff_q4\": " << diff_q4.max_abs_diff << ",\n"
           << "      \"all_finite\": " << (acc_v8_q8.all_finite && acc_v8_q4.all_finite ? "true" : "false") << "\n"
           << "    }" << (si + 1 < scenarios.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();

    return all_verified ? 0 : 1;
}
