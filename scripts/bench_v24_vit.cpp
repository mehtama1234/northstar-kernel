// Benchmark & strict FP64 verification harness for NorthStar-Kernel v8.0 Track 2:
//   Multimodal Vision Transformer (ViT / SigLIP) Encoder Pipeline (v24_vit_vision_encoder)
//   - vit_b16_224:  224x224x3, P=16 -> N=196 tokens, D=768,  H=12, HD=64
//   - vit_l16_384:  384x384x3, P=16 -> N=576 tokens, D=1024, H=16, HD=64
//
// Verifies EVERY stage (patch_embed, layernorm, gelu, bidirectional_attn, and full
// vit_encoder_block_avx2_omp) against exact FP64 oracles:
//   max_abs_err < 2e-4 (gelu < 1e-4), NRMSE < 1e-4, zero NaN/Inf.

#include "../oracle/oracle_vit.hpp"
#include "../kernels/v24_vit_vision_encoder.hpp"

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

using namespace northstar::oracle;
using namespace northstar::kernels::v24;

struct StageMetrics {
    std::string stage;
    double naive_ms;
    double v24_ms;
    double speedup;
    double max_abs_err;
    double nrmse;
    int64_t nan_or_inf;
    bool passed;
};

struct ModelResult {
    std::string model;
    int H_img;
    int W_img;
    int C_in;
    int patch_size;
    int N_patches;
    int D;
    int num_heads;
    int head_dim;
    int threads;
    std::vector<StageMetrics> stages;
    double core_4stage_naive_ms;
    double core_4stage_v24_ms;
    double core_4stage_speedup;
    double e2e_block_naive_ms;
    double e2e_block_v24_ms;
    double e2e_block_speedup;
    double e2e_max_abs_err;
    double e2e_nrmse;
    int64_t e2e_nan_or_inf;
    bool e2e_passed;
    double img_per_sec_e2e;
    bool all_passed;
};

template <typename Fn>
static double measure_median_ms(Fn&& fn, int warmup, int iters, int inner_reps = 1) {
    for (int i = 0; i < warmup; ++i) {
        for (int r = 0; r < inner_reps; ++r) fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < inner_reps; ++r) fn();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(ms / static_cast<double>(inner_reps));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void eval_accuracy(
    const std::vector<float>& cand,
    const std::vector<float>& ref,
    double max_abs_tol,
    double nrmse_tol,
    double& out_max_abs,
    double& out_nrmse,
    int64_t& out_nan_inf,
    bool& out_passed
) {
    auto vr = verify_arrays(cand.data(), ref.data(), ref.size(), max_abs_tol, 1.0);
    double sq_ref = 0.0;
    for (float x : ref) sq_ref += static_cast<double>(x) * static_cast<double>(x);
    double rms_ref = std::sqrt(sq_ref / static_cast<double>(ref.size()));
    out_max_abs = vr.max_abs_err;
    out_nrmse = (rms_ref > 1e-12) ? (vr.rmse / rms_ref) : vr.rmse;
    out_nan_inf = vr.nan_or_inf_count;
    out_passed = (out_nan_inf == 0) && (out_max_abs < max_abs_tol) && (out_nrmse < nrmse_tol);
}

// Exact FP64 reference for the full ViT encoder block
static void ref_vit_encoder_block_fp64(
    int C_in, int H_img, int W_img, int P,
    int D, int num_heads, int head_dim,
    const float* img,
    const ViTBlockWeights& w,
    float* out,
    float eps = 1e-5f
) {
    const int N = (H_img / P) * (W_img / P);
    const int D_ff = 4 * D;
    const size_t nd = static_cast<size_t>(N) * D;

    std::vector<float> tokens(nd), ln1(nd), q_nd(nd), k_nd(nd), v_nd(nd);
    std::vector<float> q_hnd(nd), k_hnd(nd), v_hnd(nd), attn_hnd(nd), attn_nd(nd);
    std::vector<float> proj_nd(nd), x1(nd), ln2(nd), mlp_h(nd * 4), mlp_out(nd);

    ref_patch_embed_fp64(C_in, H_img, W_img, P, D, img, w.W_patch, w.b_patch, tokens.data());
    ref_layernorm_fp64(N, D, tokens.data(), w.ln1_gamma, w.ln1_beta, ln1.data(), eps);

    ref_linear_fp64(N, D, D, ln1.data(), w.W_q, nullptr, q_nd.data());
    ref_linear_fp64(N, D, D, ln1.data(), w.W_k, nullptr, k_nd.data());
    ref_linear_fp64(N, D, D, ln1.data(), w.W_v, nullptr, v_nd.data());

    transpose_nd_to_hnd_omp(N, num_heads, head_dim, q_nd.data(), q_hnd.data());
    transpose_nd_to_hnd_omp(N, num_heads, head_dim, k_nd.data(), k_hnd.data());
    transpose_nd_to_hnd_omp(N, num_heads, head_dim, v_nd.data(), v_hnd.data());

    ref_gqa_attention(N, N, num_heads, num_heads, head_dim,
                      q_hnd.data(), k_hnd.data(), v_hnd.data(), attn_hnd.data(), /*causal=*/false);

    transpose_hnd_to_nd_omp(N, num_heads, head_dim, attn_hnd.data(), attn_nd.data());
    ref_linear_fp64(N, D, D, attn_nd.data(), w.W_o, nullptr, proj_nd.data());

    for (size_t i = 0; i < nd; ++i) {
        x1[i] = static_cast<float>(static_cast<double>(tokens[i]) + static_cast<double>(proj_nd[i]));
    }

    ref_layernorm_fp64(N, D, x1.data(), w.ln2_gamma, w.ln2_beta, ln2.data(), eps);
    ref_linear_fp64(N, D_ff, D, ln2.data(), w.W_fc1, nullptr, mlp_h.data());
    ref_gelu_fp64(static_cast<size_t>(N) * D_ff, mlp_h.data(), mlp_h.data());
    ref_linear_fp64(N, D, D_ff, mlp_h.data(), w.W_fc2, nullptr, mlp_out.data());

    for (size_t i = 0; i < nd; ++i) {
        out[i] = static_cast<float>(static_cast<double>(x1[i]) + static_cast<double>(mlp_out[i]));
    }
}

// Naive ViT encoder block baseline (naive scalar FP32 for all 4 ViT stages + SGEMM projections)
static void naive_vit_encoder_block_fp32(
    int C_in, int H_img, int W_img, int P,
    int D, int num_heads, int head_dim,
    const float* img,
    const ViTBlockWeights& w,
    ViTBlockWorkspace& ws,
    float* out,
    float eps = 1e-5f
) {
    const int N = (H_img / P) * (W_img / P);
    const int D_ff = 4 * D;
    const size_t nd = static_cast<size_t>(N) * D;

    naive_patch_embed_fp32(C_in, H_img, W_img, P, D, img, w.W_patch, w.b_patch, ws.tokens.data());
    naive_layernorm_fp32(N, D, ws.tokens.data(), w.ln1_gamma, w.ln1_beta, ws.ln1.data(), eps);

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.ln1.data(), D, w.W_q, D, 0.0f, ws.q_nd.data(), D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.ln1.data(), D, w.W_k, D, 0.0f, ws.k_nd.data(), D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.ln1.data(), D, w.W_v, D, 0.0f, ws.v_nd.data(), D);

    transpose_nd_to_hnd_omp(N, num_heads, head_dim, ws.q_nd.data(), ws.q_hnd.data());
    transpose_nd_to_hnd_omp(N, num_heads, head_dim, ws.k_nd.data(), ws.k_hnd.data());
    transpose_nd_to_hnd_omp(N, num_heads, head_dim, ws.v_nd.data(), ws.v_hnd.data());

    naive_bidir_attn_fp32(N, num_heads, head_dim,
                          ws.q_hnd.data(), ws.k_hnd.data(), ws.v_hnd.data(), ws.attn_hnd.data());

    transpose_hnd_to_nd_omp(N, num_heads, head_dim, ws.attn_hnd.data(), ws.attn_nd.data());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D,
                1.0f, ws.attn_nd.data(), D, w.W_o, D, 0.0f, ws.proj_nd.data(), D);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nd; ++i) ws.x1[i] = ws.tokens[i] + ws.proj_nd[i];

    naive_layernorm_fp32(N, D, ws.x1.data(), w.ln2_gamma, w.ln2_beta, ws.ln2.data(), eps);

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D_ff, D,
                1.0f, ws.ln2.data(), D, w.W_fc1, D, 0.0f, ws.mlp_hidden.data(), D_ff);
    naive_gelu_fp32(static_cast<size_t>(N) * D_ff, ws.mlp_hidden.data(), ws.mlp_hidden.data());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D_ff,
                1.0f, ws.mlp_hidden.data(), D_ff, w.W_fc2, D_ff, 0.0f, ws.mlp_out.data(), D);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nd; ++i) out[i] = ws.x1[i] + ws.mlp_out[i];
}

struct ModelSpec {
    std::string name;
    int C_in;
    int H_img;
    int W_img;
    int P;
    int D;
    int H;
    int HD;
    int warmup;
    int iters;
};

static ModelResult run_model(const ModelSpec& spec, int threads) {
    const int C_in = spec.C_in;
    const int H_img = spec.H_img;
    const int W_img = spec.W_img;
    const int P = spec.P;
    const int D = spec.D;
    const int H = spec.H;
    const int HD = spec.HD;
    const int N = (H_img / P) * (W_img / P);
    const int D_ff = 4 * D;
    const size_t nd = static_cast<size_t>(N) * D;
    const size_t nd_ff = static_cast<size_t>(N) * D_ff;

    constexpr double tol_abs = 2e-4;
    constexpr double tol_gelu_abs = 1e-4;
    constexpr double tol_nrmse = 1e-4;

    std::mt19937 rng(202624 + D);
    std::normal_distribution<float> img_dist(0.0f, 1.0f);
    std::normal_distribution<float> patch_w_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(C_in * P * P)));
    std::normal_distribution<float> proj_w_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(D)));
    std::normal_distribution<float> fc2_w_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(D_ff)));
    std::uniform_real_distribution<float> gamma_dist(0.8f, 1.2f);
    std::uniform_real_distribution<float> beta_dist(-0.1f, 0.1f);
    std::normal_distribution<float> gelu_dist(0.0f, 2.0f);

    std::vector<float> img(static_cast<size_t>(C_in) * H_img * W_img);
    std::vector<float> W_patch(static_cast<size_t>(D) * C_in * P * P);
    std::vector<float> b_patch(D);
    std::vector<float> ln1_gamma(D), ln1_beta(D), ln2_gamma(D), ln2_beta(D);
    std::vector<float> W_q(static_cast<size_t>(D) * D), W_k(static_cast<size_t>(D) * D);
    std::vector<float> W_v(static_cast<size_t>(D) * D), W_o(static_cast<size_t>(D) * D);
    std::vector<float> W_fc1(static_cast<size_t>(D_ff) * D), W_fc2(static_cast<size_t>(D) * D_ff);

    for (float& x : img) x = img_dist(rng);
    for (float& x : W_patch) x = patch_w_dist(rng);
    for (float& x : b_patch) x = beta_dist(rng);
    for (int d = 0; d < D; ++d) {
        ln1_gamma[d] = gamma_dist(rng);
        ln1_beta[d]  = beta_dist(rng);
        ln2_gamma[d] = gamma_dist(rng);
        ln2_beta[d]  = beta_dist(rng);
    }
    for (float& x : W_q) x = proj_w_dist(rng);
    for (float& x : W_k) x = proj_w_dist(rng);
    for (float& x : W_v) x = proj_w_dist(rng);
    for (float& x : W_o) x = proj_w_dist(rng);
    for (float& x : W_fc1) x = proj_w_dist(rng);
    for (float& x : W_fc2) x = fc2_w_dist(rng);

    ModelResult mr{};
    mr.model = spec.name;
    mr.H_img = H_img;
    mr.W_img = W_img;
    mr.C_in = C_in;
    mr.patch_size = P;
    mr.N_patches = N;
    mr.D = D;
    mr.num_heads = H;
    mr.head_dim = HD;
    mr.threads = threads;
    mr.all_passed = true;

    // -----------------------------------------------------------------------
    // Stage 1: Patch-Embed
    // -----------------------------------------------------------------------
    std::vector<float> pe_ref(nd), pe_v24(nd), pe_naive(nd);
    ref_patch_embed_fp64(C_in, H_img, W_img, P, D, img.data(), W_patch.data(), b_patch.data(), pe_ref.data());
    vit_patch_embed_avx2_omp(C_in, H_img, W_img, P, D, img.data(), W_patch.data(), b_patch.data(), pe_v24.data());

    StageMetrics sm_pe{"patch_embed", 0, 0, 0, 0, 0, 0, false};
    eval_accuracy(pe_v24, pe_ref, tol_abs, tol_nrmse, sm_pe.max_abs_err, sm_pe.nrmse, sm_pe.nan_or_inf, sm_pe.passed);
    sm_pe.naive_ms = measure_median_ms([&]() {
        naive_patch_embed_fp32(C_in, H_img, W_img, P, D, img.data(), W_patch.data(), b_patch.data(), pe_naive.data());
    }, spec.warmup, spec.iters);
    sm_pe.v24_ms = measure_median_ms([&]() {
        vit_patch_embed_avx2_omp(C_in, H_img, W_img, P, D, img.data(), W_patch.data(), b_patch.data(), pe_v24.data());
    }, spec.warmup, spec.iters);
    sm_pe.speedup = sm_pe.naive_ms / sm_pe.v24_ms;
    mr.stages.push_back(sm_pe);
    mr.all_passed = mr.all_passed && sm_pe.passed;

    // -----------------------------------------------------------------------
    // Stage 2: LayerNorm
    // -----------------------------------------------------------------------
    std::vector<float> ln_ref(nd), ln_v24(nd), ln_naive(nd);
    ref_layernorm_fp64(N, D, pe_ref.data(), ln1_gamma.data(), ln1_beta.data(), ln_ref.data());
    layernorm_avx2_omp(N, D, pe_ref.data(), ln1_gamma.data(), ln1_beta.data(), ln_v24.data());

    StageMetrics sm_ln{"layernorm", 0, 0, 0, 0, 0, 0, false};
    eval_accuracy(ln_v24, ln_ref, tol_abs, tol_nrmse, sm_ln.max_abs_err, sm_ln.nrmse, sm_ln.nan_or_inf, sm_ln.passed);
    sm_ln.naive_ms = measure_median_ms([&]() {
        naive_layernorm_fp32(N, D, pe_ref.data(), ln1_gamma.data(), ln1_beta.data(), ln_naive.data());
    }, spec.warmup, spec.iters, 20);
    sm_ln.v24_ms = measure_median_ms([&]() {
        layernorm_avx2_omp(N, D, pe_ref.data(), ln1_gamma.data(), ln1_beta.data(), ln_v24.data());
    }, spec.warmup, spec.iters, 50);
    sm_ln.speedup = sm_ln.naive_ms / sm_ln.v24_ms;
    mr.stages.push_back(sm_ln);
    mr.all_passed = mr.all_passed && sm_ln.passed;

    // -----------------------------------------------------------------------
    // Stage 3: Bidirectional FlashAttention (causal = false)
    // -----------------------------------------------------------------------
    std::vector<float> Q(nd), K(nd), V(nd), attn_ref(nd), attn_v24(nd), attn_naive(nd);
    std::normal_distribution<float> qkv_dist(0.0f, 0.5f);
    for (float& x : Q) x = qkv_dist(rng);
    for (float& x : K) x = qkv_dist(rng);
    for (float& x : V) x = qkv_dist(rng);

    ref_gqa_attention(N, N, H, H, HD, Q.data(), K.data(), V.data(), attn_ref.data(), /*causal=*/false);
    northstar::kernels::v6::flash_gqa_attn_avx2_omp(
        N, N, H, H, HD, Q.data(), K.data(), V.data(), attn_v24.data(), /*causal=*/false);

    StageMetrics sm_attn{"bidirectional_attn", 0, 0, 0, 0, 0, 0, false};
    eval_accuracy(attn_v24, attn_ref, tol_abs, tol_nrmse, sm_attn.max_abs_err, sm_attn.nrmse, sm_attn.nan_or_inf, sm_attn.passed);
    sm_attn.naive_ms = measure_median_ms([&]() {
        naive_bidir_attn_fp32(N, H, HD, Q.data(), K.data(), V.data(), attn_naive.data());
    }, spec.warmup, spec.iters);
    sm_attn.v24_ms = measure_median_ms([&]() {
        northstar::kernels::v6::flash_gqa_attn_avx2_omp(
            N, N, H, H, HD, Q.data(), K.data(), V.data(), attn_v24.data(), /*causal=*/false);
    }, spec.warmup, spec.iters);
    sm_attn.speedup = sm_attn.naive_ms / sm_attn.v24_ms;
    mr.stages.push_back(sm_attn);
    mr.all_passed = mr.all_passed && sm_attn.passed;

    // -----------------------------------------------------------------------
    // Stage 4: GELU (on [N, 4*D] MLP hidden activations)
    // -----------------------------------------------------------------------
    std::vector<float> gelu_in(nd_ff), gelu_ref(nd_ff), gelu_v24(nd_ff), gelu_naive(nd_ff);
    for (float& x : gelu_in) x = gelu_dist(rng);

    ref_gelu_fp64(nd_ff, gelu_in.data(), gelu_ref.data());
    gelu_avx2_omp(nd_ff, gelu_in.data(), gelu_v24.data());

    StageMetrics sm_gelu{"gelu", 0, 0, 0, 0, 0, 0, false};
    eval_accuracy(gelu_v24, gelu_ref, tol_gelu_abs, tol_nrmse, sm_gelu.max_abs_err, sm_gelu.nrmse, sm_gelu.nan_or_inf, sm_gelu.passed);
    sm_gelu.naive_ms = measure_median_ms([&]() {
        naive_gelu_fp32(nd_ff, gelu_in.data(), gelu_naive.data());
    }, spec.warmup, spec.iters, 5);
    sm_gelu.v24_ms = measure_median_ms([&]() {
        gelu_avx2_omp(nd_ff, gelu_in.data(), gelu_v24.data());
    }, spec.warmup, spec.iters, 20);
    sm_gelu.speedup = sm_gelu.naive_ms / sm_gelu.v24_ms;
    mr.stages.push_back(sm_gelu);
    mr.all_passed = mr.all_passed && sm_gelu.passed;

    // Also verify fused ref_layernorm_gelu_fp64 against layernorm_avx2_omp + gelu_avx2_omp
    {
        std::vector<float> lng_ref(nd), lng_tmp(nd), lng_v24(nd);
        ref_layernorm_gelu_fp64(N, D, pe_ref.data(), ln1_gamma.data(), ln1_beta.data(), lng_ref.data());
        layernorm_avx2_omp(N, D, pe_ref.data(), ln1_gamma.data(), ln1_beta.data(), lng_tmp.data());
        gelu_avx2_omp(nd, lng_tmp.data(), lng_v24.data());
        double ae = 0, nr = 0;
        int64_t ni = 0;
        bool ok = false;
        eval_accuracy(lng_v24, lng_ref, tol_abs, tol_nrmse, ae, nr, ni, ok);
        mr.all_passed = mr.all_passed && ok;
    }

    // Sum of the 4 ViT-specific stages (Patch-Embed + 2*LayerNorm + Bidirectional Attn + GELU)
    mr.core_4stage_naive_ms = sm_pe.naive_ms + 2.0 * sm_ln.naive_ms + sm_attn.naive_ms + sm_gelu.naive_ms;
    mr.core_4stage_v24_ms   = sm_pe.v24_ms   + 2.0 * sm_ln.v24_ms   + sm_attn.v24_ms   + sm_gelu.v24_ms;
    mr.core_4stage_speedup  = mr.core_4stage_naive_ms / mr.core_4stage_v24_ms;

    // -----------------------------------------------------------------------
    // Stage 5: Full End-to-End ViT Encoder Block
    // -----------------------------------------------------------------------
    ViTBlockWeights weights{
        W_patch.data(), b_patch.data(),
        ln1_gamma.data(), ln1_beta.data(),
        W_q.data(), W_k.data(), W_v.data(), W_o.data(),
        ln2_gamma.data(), ln2_beta.data(),
        W_fc1.data(), W_fc2.data()
    };
    ViTBlockWorkspace ws;
    ws.resize(N, D);

    std::vector<float> e2e_ref(nd), e2e_v24(nd), e2e_naive(nd);
    ref_vit_encoder_block_fp64(C_in, H_img, W_img, P, D, H, HD, img.data(), weights, e2e_ref.data());
    vit_encoder_block_avx2_omp(C_in, H_img, W_img, P, D, H, HD, img.data(), weights, ws, e2e_v24.data());

    eval_accuracy(e2e_v24, e2e_ref, tol_abs, tol_nrmse,
                  mr.e2e_max_abs_err, mr.e2e_nrmse, mr.e2e_nan_or_inf, mr.e2e_passed);
    mr.all_passed = mr.all_passed && mr.e2e_passed;

    mr.e2e_block_naive_ms = measure_median_ms([&]() {
        naive_vit_encoder_block_fp32(C_in, H_img, W_img, P, D, H, HD, img.data(), weights, ws, e2e_naive.data());
    }, std::max(1, spec.warmup - 1), std::max(3, spec.iters - 2));
    mr.e2e_block_v24_ms = measure_median_ms([&]() {
        vit_encoder_block_avx2_omp(C_in, H_img, W_img, P, D, H, HD, img.data(), weights, ws, e2e_v24.data());
    }, std::max(1, spec.warmup - 1), std::max(3, spec.iters - 2));
    mr.e2e_block_speedup = mr.e2e_block_naive_ms / mr.e2e_block_v24_ms;
    mr.img_per_sec_e2e = 1000.0 / mr.e2e_block_v24_ms;

    return mr;
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/leaderboard_v24_vit_4t.json";
    const int threads = omp_get_max_threads();

    const std::vector<ModelSpec> specs = {
        {"vit_b16_224", 3, 224, 224, 16,  768, 12, 64, 3, 9},
        {"vit_l16_384", 3, 384, 384, 16, 1024, 16, 64, 2, 7},
    };

    std::vector<ModelResult> results;
    bool all_passed = true;

    std::cout << "=== NorthStar-Kernel v8.0 Track 2: ViT / SigLIP Vision Encoder (" << threads << "T) ===\n";
    for (const auto& s : specs) {
        ModelResult mr = run_model(s, threads);
        all_passed = all_passed && mr.all_passed;
        results.push_back(mr);

        std::cout << "\nModel: " << mr.model
                  << " (" << mr.H_img << "x" << mr.W_img << "x" << mr.C_in
                  << ", P=" << mr.patch_size << " -> N=" << mr.N_patches
                  << ", D=" << mr.D << ", H=" << mr.num_heads << ", HD=" << mr.head_dim << ")\n";
        std::cout << std::left << std::setw(22) << "Stage"
                  << std::right << std::setw(12) << "Naive(ms)"
                  << std::setw(12) << "v24(ms)"
                  << std::setw(10) << "Speedup"
                  << std::setw(13) << "MaxAbsErr"
                  << std::setw(13) << "NRMSE"
                  << std::setw(8) << "Pass" << "\n";
        for (const auto& st : mr.stages) {
            std::cout << std::left << std::setw(22) << st.stage
                      << std::right << std::fixed << std::setprecision(4)
                      << std::setw(12) << st.naive_ms
                      << std::setw(12) << st.v24_ms
                      << std::setprecision(2) << std::setw(9) << st.speedup << "x"
                      << std::scientific << std::setprecision(2)
                      << std::setw(13) << st.max_abs_err
                      << std::setw(13) << st.nrmse
                      << std::setw(8) << (st.passed ? "PASS" : "FAIL") << "\n";
        }
        std::cout << std::left << std::setw(22) << "core_4stage_total"
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(12) << mr.core_4stage_naive_ms
                  << std::setw(12) << mr.core_4stage_v24_ms
                  << std::setprecision(2) << std::setw(9) << mr.core_4stage_speedup << "x"
                  << std::setw(34) << (mr.all_passed ? "PASS" : "FAIL") << "\n";
        std::cout << std::left << std::setw(22) << "e2e_vit_block"
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(12) << mr.e2e_block_naive_ms
                  << std::setw(12) << mr.e2e_block_v24_ms
                  << std::setprecision(2) << std::setw(9) << mr.e2e_block_speedup << "x"
                  << std::scientific << std::setprecision(2)
                  << std::setw(13) << mr.e2e_max_abs_err
                  << std::setw(13) << mr.e2e_nrmse
                  << std::setw(8) << (mr.e2e_passed ? "PASS" : "FAIL") << "\n";
    }

    // Write verified JSON leaderboard
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"track\": \"Track 2 — Multimodal Vision Transformer (ViT / SigLIP) Encoder Pipeline (v24_vit_vision_encoder)\",\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"tolerances\": {\"max_abs_err\": 2.00e-04, \"gelu_max_abs_err\": 1.00e-04, \"nrmse\": 1.00e-04},\n";
    jf << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    jf << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\n";
        jf << "      \"model\": \"" << r.model << "\",\n";
        jf << "      \"image_hwc\": [" << r.H_img << ", " << r.W_img << ", " << r.C_in << "],\n";
        jf << "      \"patch_size\": " << r.patch_size << ",\n";
        jf << "      \"num_patches\": " << r.N_patches << ",\n";
        jf << "      \"embed_dim\": " << r.D << ",\n";
        jf << "      \"num_heads\": " << r.num_heads << ",\n";
        jf << "      \"head_dim\": " << r.head_dim << ",\n";
        jf << "      \"threads\": " << r.threads << ",\n";
        jf << "      \"core_4stage_naive_ms\": " << std::fixed << std::setprecision(4) << r.core_4stage_naive_ms << ",\n";
        jf << "      \"core_4stage_v24_ms\": " << std::fixed << std::setprecision(4) << r.core_4stage_v24_ms << ",\n";
        jf << "      \"core_4stage_speedup\": " << std::fixed << std::setprecision(2) << r.core_4stage_speedup << ",\n";
        jf << "      \"e2e_block_naive_ms\": " << std::fixed << std::setprecision(4) << r.e2e_block_naive_ms << ",\n";
        jf << "      \"e2e_block_v24_ms\": " << std::fixed << std::setprecision(4) << r.e2e_block_v24_ms << ",\n";
        jf << "      \"e2e_block_speedup\": " << std::fixed << std::setprecision(2) << r.e2e_block_speedup << ",\n";
        jf << "      \"img_per_sec_e2e\": " << std::fixed << std::setprecision(2) << r.img_per_sec_e2e << ",\n";
        jf << "      \"e2e_max_abs_err\": " << std::scientific << std::setprecision(3) << r.e2e_max_abs_err << ",\n";
        jf << "      \"e2e_nrmse\": " << std::scientific << std::setprecision(3) << r.e2e_nrmse << ",\n";
        jf << "      \"e2e_nan_or_inf\": " << r.e2e_nan_or_inf << ",\n";
        jf << "      \"e2e_passed\": " << (r.e2e_passed ? "true" : "false") << ",\n";
        jf << "      \"all_passed\": " << (r.all_passed ? "true" : "false") << ",\n";
        jf << "      \"stages\": [\n";
        for (size_t j = 0; j < r.stages.size(); ++j) {
            const auto& st = r.stages[j];
            jf << "        {\"stage\":\"" << st.stage << "\","
               << "\"naive_ms\":" << std::fixed << std::setprecision(4) << st.naive_ms << ","
               << "\"v24_ms\":" << std::fixed << std::setprecision(4) << st.v24_ms << ","
               << "\"speedup\":" << std::fixed << std::setprecision(2) << st.speedup << ","
               << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << st.max_abs_err << ","
               << "\"nrmse\":" << std::scientific << std::setprecision(3) << st.nrmse << ","
               << "\"nan_or_inf\":" << st.nan_or_inf << ","
               << "\"passed\":" << (st.passed ? "true" : "false") << "}"
               << (j + 1 < r.stages.size() ? "," : "") << "\n";
        }
        jf << "      ]\n";
        jf << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "\nSaved verified leaderboard to " << out_json << " (all_passed=" << (all_passed ? "true" : "false") << ")\n";
    return all_passed ? 0 : 1;
}
