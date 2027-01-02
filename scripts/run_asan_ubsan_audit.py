#!/usr/bin/env python3
"""
NorthStar-Kernel v37 — ASan + UBSan Edge-Case Sanitizer Audit (10 Flagship Kernels).

Stdlib-only Python 3.12 script that:
1. Generates a comprehensive C++20 sanitizer stress harness in
   `/tmp/ns_asan_audit/asan_stress.cpp`.
2. Compiles it with AddressSanitizer + UndefinedBehaviorSanitizer:
   `g++ -O1 -g -march=native -mavx2 -mfma -mpopcnt -fopenmp -std=c++20
        -fsanitize=address,undefined -fno-omit-frame-pointer`
3. Exercises 10 flagship kernels on odd, unaligned, edge-case shapes designed to
   catch AVX2 32-byte out-of-bounds reads, odd-M/N tail bugs, partial pages,
   extreme logits, and signed integer UB.
4. Runs the compiled binary under:
   `OMP_NUM_THREADS=4 ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`
   If the combined run fails, also runs each of the 10 cases individually so
   every kernel's exact ASan/UBSan result is reported honestly.
5. Writes the verified audit report to
   `/home/antigravity/northstar-kernel/results/leaderboard_v37_sanitizer_audit.json`.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = Path("/tmp/ns_asan_audit")
CPP_PATH = WORK_DIR / "asan_stress.cpp"
BIN_PATH = WORK_DIR / "asan_stress"
OUT_JSON = REPO_ROOT / "results" / "leaderboard_v37_sanitizer_audit.json"

COMPILE_FLAGS = [
    "-O1",
    "-g",
    "-march=native",
    "-mavx2",
    "-mf16c",
    "-mfma",
    "-mpopcnt",
    "-fopenmp",
    "-std=c++20",
    "-fsanitize=address,undefined",
    "-fno-omit-frame-pointer",
]

RUN_ENV_OVERRIDES = {
    "OMP_NUM_THREADS": "4",
    "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
}

KERNEL_CASES: list[tuple[str, str, str]] = [
    ("k01_v3_q8_matmul", "v3::q8_matmul", "M=1,N=19,K=128; M=7,N=23,K=128"),
    ("k02_v5_q8_q4_dp", "v5::q8_matmul_l2_dp & v5::q4_matmul_avx2_dp", "M=1,3,7; N=19,37; K=128"),
    ("k03_v6_rope_flash_gqa", "v6::rope_avx2_omp & v6::flash_gqa_attn_avx2_omp", "seq_q=1,5; seq_kv=13,67; H=6,KVH=2,HD=64"),
    ("k04_v7_paged_q8_gqa", "v7::paged_q8_gqa_decode_avx2_omp", "seq_kv=53 (partial page), shuffled table, H=6,KVH=2,HD=64"),
    ("k05_v15_ternary_matmul", "v15::ternary_matmul_avx2_omp", "M=1,5; N=19; K=256"),
    ("k06_v17_mamba2_decode", "v17::mamba2_step_decode_avx2_omp", "H=4, P=13, N=64"),
    ("k07_v20_sparse24_q8", "v20::sparse24_q8_matmul_avx2_omp", "M=1,5; N=19; K=128"),
    ("k08_v22_sampler", "v22::avx2_topk_topp_sampler_omp", "V=4099 (odd), K=17, extreme -500 logits"),
    ("k09_v29_dit_heun", "v29::dit_adaln_zero_modulate_avx2_omp & flow_matching_heun_step_avx2_omp", "B=2,T=13,D=72; N=1031"),
    ("k10_v30_vla_control", "v30::vla_control_step_avx2_omp", "196x256 vis, 14 proprio, 16x7 chunk + safety barrier"),
    ("k11_v39_fp16_bf16", "v39::fp16_matmul_avx2_omp & v39::bf16_matmul_avx2_omp", "M=1,7; N=19,37; K=133 (odd M/N/K)"),
    ("k12_v40_awq_int4_g128", "v40::awq_int4_g128_matmul_avx2_omp", "M=1,5,7; N=19,37; K=133,261 (non-128 K, odd M/N)"),
    ("k13_v41_streaming_sink_attn", "v41::streaming_sink_gqa_decode_step_avx2_omp", "H=6,KVH=2,D=70,S=4,W=13 & S=0,W=7 (odd D/W wrap-around)"),
    ("k14_v42_cabi_v4_smoke", "C ABI v4.0 (ns_fp16/bf16/awq_int4/streaming_sink)", "ABI v4.0 direct FFI calls under ASan+UBSan"),
    ("k15_v43_fp8_swiglu", "v43::fp8_e4m3_matmul_avx2_omp & v43::fp8_e4m3_swiglu_avx2_omp", "M=1,5,7; N=19,37; K=133,261 (odd M/N/K FP8 GEMM + Fused SwiGLU)"),
    ("k16_v44_speculative_tree", "v44::tree_mask_gqa_attn_avx2_omp & verify_and_commit_tree_greedy", "K=11 asymmetric tree, odd HD=70, 16-tok exact AR equivalence"),
    ("k17_v45_q2_g64", "v45::q2_g64_matmul_avx2_omp", "M=1,5,7; N=19,37; K=71,135 (odd M/N, non-64 K, 20B/64w LUT)"),
    ("k18_v46_multilayer_e2e", "v46::forward_tokens_avx2_omp & sample_next_token_v22", "2-layer compact E2E (D=128,H=4,KVH=2,HD=32,FFN=256,V=512) prefill+8-tok decode"),
    ("k19_v47_avx2_fft", "v47::fft_1d_avx2_omp & v47::fft_2d_avx2_omp", "1D N=64,256,1024 vs FP64 DFT + 2D 32x32 forward/inverse/Parseval"),
    ("k20_v48_unified_serving", "v48::step_continuous_batch_avx2_omp (v43+v41+v22)", "B=3 concurrent streams x 8 steps (D=128,V=512,S=4,W=8) exact FP64 equivalence"),
    ("k21_v49_spmm_gnn", "v49::spmm_csr_avx2_omp", "Odd N=37, D=70, empty rows, non-aligned nnz vs exact FP64 CSR SpMM"),
    ("k22_v50_conv2d", "v50::depthwise_separable_block_nhwc_avx2_omp", "Odd H=13, W=17, C_in=19, C_out=23, stride 1 & 2 vs exact FP64"),
    ("k23_v51_flash_cross_attn", "v51::flash_cross_attn_avx2_omp", "Odd seq_q=13, seq_kv=71, H=6, KVH=2, HD=70 vs exact FP64 Cross-Attn"),
    ("k24_v52_multimodal_vlm", "v52::vlm_forward_avx2_omp (v50+v51+v43+v22)", "Compact odd E2E Multimodal VLM (11x13x19->6x7x23, seq_q=7, D=72, V=257) vs FP64"),
    ("k25_v53_moe_grouped", "v53::moe_grouped_swiglu_{fp32,int4,fp8}_avx2_omp", "Odd M=11, D=70, FFN=98, E=5, top_k=2 (FP32 + INT4-G32 + FP8-E4M3) vs frozen FP64"),
    ("k26_v54_spec_tree_attn", "v54::spec_tree_attn_flash_avx2_omp & verify_spec_tree_exact_avx2", "Odd H=6, KVH=2, L_kv=71/0, K_tree=13, HD=70 + exact prefix verifier vs frozen FP64"),
    ("k27_v55_flash_decode_splitk", "v55::flash_decode_splitk_fp32_avx2_omp", "Odd H=6, KVH=2, L_kv=73 & 1, HD=70, S=4/8 Split-K LSE vs frozen FP64"),
    ("k28_v56_fused_rope_kv8", "v56::fused_rope_kv8_append_avx2_omp", "Odd M=5, H=6, KVH=2, HD=70 & HD=300, pos=13 RMSNorm+RoPE+INT8 KV vs frozen FP64"),
    ("k29_v57_mamba2_ssd_chunk", "v57::mamba2_ssd_chunk_fp32_avx2_omp", "Odd H=3, L=137 & L=1, P=35, N=29 (h_init + a_t=0 reset) Chunked SSD vs frozen FP64"),
    ("k30_v58_sparse24_int8_gemm", "v58::sparse24_int8_gemm_avx2_omp", "Odd M=1/5/11/23, N=37, K=52 (2:4 mask legality + 5-bit INT8) vs frozen FP64"),
    ("k31_v59_gla_chunk_attn", "v59::gla_chunk_attn_fp32_avx2_omp", "Odd H=3, L=137 & L=1, D_k=29, D_v=35 (S_init + g=0 reset) Chunked GLA vs frozen FP64"),
    ("k32_v60_paged_kv4_decode", "v60::paged_kv4_decode_gqa_avx2_omp", "Odd H=6/KVH=2 & H=8/KVH=2, L_kv=73 & 1, HD=37/70 (shuffled pages, INT4 g32) vs frozen FP64"),
    ("k33_v61_mla_compressed_kv", "v61::mla_compressed_kv_avx2_omp", "Odd H=3, S=73 & 1, d_h=29, d_c=19 (causal & full MLA) via C ABI vs frozen FP64"),
    ("k34_v62_fp8_e4m3_swiglu", "v62::fp8_e4m3_gemm_swiglu_avx2_omp", "Odd M=7/1, N=37/13, K=195/131 (E4M3 block-128 GEMM+SwiGLU) via C ABI vs frozen FP64"),
]

CPP_SOURCE = r'''// Auto-generated by scripts/run_asan_ubsan_audit.py
// Comprehensive ASan + UBSan odd/unaligned edge-case stress harness for 34 flagship kernels.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "oracle/oracle_ref.hpp"
#include "oracle/oracle_q4.hpp"
#include "oracle/oracle_ternary.hpp"
#include "oracle/oracle_sparse24.hpp"
#include "oracle/oracle_vla.hpp"
#include "oracle/oracle_speculative_moe.hpp"
#include "oracle/oracle_flash_decode_kv.hpp"
#include "oracle/oracle_ssd_sparse24.hpp"
#include "oracle/oracle_gla_paged_kv4.hpp"
#include "oracle/oracle_mla_fp8_e4m3.hpp"

#include "kernels/v3_avx2_omp.hpp"
#include "kernels/v5_avx2_l2_dp.hpp"
#include "kernels/v6_flash_attn_rope.hpp"
#include "kernels/v7_paged_q8_kv_attn.hpp"
#include "kernels/v15_bitnet_ternary.hpp"
#include "kernels/v17_mamba2_ssd.hpp"
#include "kernels/v20_sparse_2to4_q8.hpp"
#include "kernels/v22_avx2_sampler.hpp"
#include "kernels/v29_dit_flow_matching.hpp"
#include "kernels/v30_vla_action_head.hpp"
#include "kernels/v39_fp16_bf16_f16c.hpp"
#include "kernels/v40_awq_int4_g128.hpp"
#include "kernels/v41_streaming_sink_attn.hpp"
#include "kernels/v43_fp8_e4m3_swiglu.hpp"
#include "kernels/v44_speculative_tree_verify.hpp"
#include "kernels/v45_q2_g64_lut.hpp"
#include "kernels/v46_multilayer_e2e.hpp"
#include "kernels/v47_avx2_fft.hpp"
#include "kernels/v48_unified_serving.hpp"
#include "kernels/v49_avx2_spmm_gnn.hpp"
#include "kernels/v50_avx2_conv2d.hpp"
#include "kernels/v51_flash_cross_attn.hpp"
#include "kernels/v52_multimodal_vlm_e2e.hpp"
#include "kernels/v53_moe_grouped_gemm.hpp"
#include "kernels/v54_spec_tree_attn.hpp"
#include "kernels/v55_flash_decode_splitk.hpp"
#include "kernels/v56_fused_rope_kv8.hpp"
#include "kernels/v57_mamba2_ssd_chunk.hpp"
#include "kernels/v58_sparse24_int8_gemm.hpp"
#include "kernels/v59_gla_chunk_attn.hpp"
#include "kernels/v60_paged_kv4_decode.hpp"
#include "kernels/v61_mla_compressed_kv.hpp"
#include "kernels/v62_fp8_e4m3_gemm_swiglu.hpp"
#include "src/northstar_c_api.h"

using namespace northstar::oracle;
namespace o21 = northstar::oracle::v21;
namespace o22 = northstar::oracle::v22;
namespace o23 = northstar::oracle::v23;
namespace o24 = northstar::oracle::v24;
namespace o25 = northstar::oracle::v25;
namespace v3  = northstar::kernels::v3;
namespace v5  = northstar::kernels::v5;
namespace v6  = northstar::kernels::v6;
namespace v7  = northstar::kernels::v7;
namespace v15 = northstar::kernels::v15;
namespace v17 = northstar::kernels::v17;
namespace v20 = northstar::kernels::v20;
namespace v22 = northstar::kernels::v22;
namespace v29 = northstar::kernels::v29;
namespace v30 = northstar::kernels::v30;
namespace v39 = northstar::kernels::v39;
namespace v40 = northstar::kernels::v40;
namespace v43 = northstar::kernels::v43;
namespace v44 = northstar::kernels::v44;
namespace v45 = northstar::kernels::v45;
namespace v46 = northstar::kernels::v46;
namespace v47 = northstar::kernels::v47;
namespace v48 = northstar::kernels::v48;
namespace v49 = northstar::kernels::v49;
namespace v50 = northstar::kernels::v50;
namespace v51 = northstar::kernels::v51;
namespace v52 = northstar::kernels::v52;
namespace v53 = northstar::kernels::v53;
namespace v54 = northstar::kernels::v54;
namespace v55 = northstar::kernels::v55;
namespace v56 = northstar::kernels::v56;
namespace v57 = northstar::kernels::v57;
namespace v58 = northstar::kernels::v58;

struct CaseReport {
    bool ok = true;
    double ms = 0.0;
    double max_err = 0.0;
    std::string notes;
};

static std::vector<float> make_rand_fp32(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static std::vector<Q8Block> make_rand_q8(int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sdist(0.01f, 0.25f);
    std::uniform_int_distribution<int> qdist(-127, 127);
    const int nb = K / Q8_BLOCK_SIZE;
    std::vector<Q8Block> W(static_cast<size_t>(N) * nb);
    for (size_t b = 0; b < W.size(); ++b) {
        W[b].scale = sdist(rng);
        for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
            W[b].qs[i] = static_cast<int8_t>(qdist(rng));
        }
    }
    return W;
}

static std::vector<Q4Block> make_rand_q4(int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sdist(0.02f, 0.30f);
    std::uniform_int_distribution<int> qdist(-8, 7);
    const int nb = K / Q4_BLOCK_SIZE;
    std::vector<Q4Block> W(static_cast<size_t>(N) * nb);
    int8_t tmp[Q4_BLOCK_SIZE];
    for (size_t b = 0; b < W.size(); ++b) {
        for (int i = 0; i < Q4_BLOCK_SIZE; ++i) tmp[i] = static_cast<int8_t>(qdist(rng));
        W[b] = pack_q4_block(sdist(rng), tmp);
    }
    return W;
}

static bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// 1. v3::q8_matmul (M=1, N=19, K=128 and M=7, N=23, K=128)
static CaseReport test_k01_v3_q8_matmul() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const std::pair<int, int> shapes[] = {{1, 19}, {7, 23}};
    const int K = 128;
    double err_1_19 = 0.0, err_7_23 = 0.0;
    bool ok_1_19 = true, ok_7_23 = true;
    for (auto [M, N] : shapes) {
        auto X = make_rand_fp32(static_cast<size_t>(M) * K, 101u + M * 13u + N);
        auto W = make_rand_q8(N, K, 202u + M * 17u + N);
        std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
        v3::q8_matmul(M, N, K, X.data(), W.data(), Y.data());
        ref_q8_matmul(M, N, K, X.data(), W.data(), Y_ref.data());
        auto vr = verify_arrays(Y.data(), Y_ref.data(), Y.size(), 1e-3, 1e-3);
        if (M == 1) {
            err_1_19 = vr.max_abs_err;
            ok_1_19 = vr.passed && all_finite(Y);
        } else {
            err_7_23 = vr.max_abs_err;
            ok_7_23 = vr.passed && all_finite(Y);
        }
    }
    rep.ok = ok_1_19 && ok_7_23;
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = std::max(err_1_19, err_7_23);
    if (!ok_7_23 && ok_1_19) {
        rep.notes = "M=1,N=19 PASS; M=7,N=23 NUMERIC BUG (missing odd-N tail in v3_avx2_omp.hpp for m<(M/4)*4)";
    } else {
        rep.notes = "2 odd shapes verified vs ref_q8_matmul";
    }
    return rep;
}

static double calc_nrmse(const std::vector<float>& cand, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// 2. v5::q8_matmul_l2_dp & v5::q4_matmul_avx2_dp (M=1,3,7; N=19,37; K=128)
static CaseReport test_k02_v5_q8_q4_dp() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int Ms[] = {1, 3, 7};
    const int Ns[] = {19, 37};
    const int K = 128;
    double worst_nrmse = 0.0;
    int subcases = 0;
    for (int M : Ms) {
        for (int N : Ns) {
            auto X = make_rand_fp32(static_cast<size_t>(M) * K, 303u + M * 31u + N);
            // Q8 L2 DP
            {
                auto W = make_rand_q8(N, K, 404u + M * 37u + N);
                std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
                std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
                v5::q8_matmul_l2_dp(M, N, K, X.data(), W.data(), Y.data());
                ref_q8_matmul(M, N, K, X.data(), W.data(), Y_ref.data());
                double nrmse = calc_nrmse(Y, Y_ref);
                worst_nrmse = std::max(worst_nrmse, nrmse);
                if (!all_finite(Y) || nrmse > 0.05) rep.ok = false;
                subcases++;
            }
            // Q4 AVX2 DP
            {
                auto W4 = make_rand_q4(N, K, 505u + M * 41u + N);
                std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
                std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
                v5::q4_matmul_avx2_dp(M, N, K, X.data(), W4.data(), Y.data());
                ref_q4_matmul(M, N, K, X.data(), W4.data(), Y_ref.data());
                double nrmse = calc_nrmse(Y, Y_ref);
                worst_nrmse = std::max(worst_nrmse, nrmse);
                if (!all_finite(Y) || nrmse > 0.05) rep.ok = false;
                subcases++;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_nrmse;
    rep.notes = std::to_string(subcases) + " Q8+Q4 odd subcases verified (NRMSE)";
    return rep;
}

// 3. v6::rope_avx2_omp & v6::flash_gqa_attn_avx2_omp (seq_q=1,5; seq_kv=13,67; H=6, KVH=2, HD=64)
static CaseReport test_k03_v6_rope_flash_gqa() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int H = 6, KVH = 2, HD = 64;
    const int seq_qs[] = {1, 5};
    const int seq_kvs[] = {13, 67};
    double worst_err = 0.0;
    int subcases = 0;

    for (int sq : seq_qs) {
        for (int skv : seq_kvs) {
            // v6 layout is head-major: [num_heads, seq, head_dim]
            auto Q = make_rand_fp32(static_cast<size_t>(H) * sq * HD, 601u + sq * 11u + skv);
            auto K = make_rand_fp32(static_cast<size_t>(KVH) * skv * HD, 602u + sq * 13u + skv);
            auto V = make_rand_fp32(static_cast<size_t>(KVH) * skv * HD, 603u + sq * 17u + skv);

            v6::rope_avx2_omp(sq, H, HD, skv - sq, Q.data());
            v6::rope_avx2_omp(skv, KVH, HD, 0, K.data());
            if (!all_finite(Q) || !all_finite(K)) rep.ok = false;

            for (bool causal : {false, true}) {
                std::vector<float> Out(static_cast<size_t>(H) * sq * HD, 0.0f);
                v6::flash_gqa_attn_avx2_omp(sq, skv, H, KVH, HD, Q.data(), K.data(), V.data(), Out.data(), causal);
                if (!all_finite(Out)) rep.ok = false;

                // Check scalar reference on causal=false using head-major [H, seq, HD] layout
                if (!causal) {
                    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));
                    const int gqa_ratio = H / KVH;
                    for (int h = 0; h < H; ++h) {
                        int kvh = h / gqa_ratio;
                        for (int q = 0; q < sq; ++q) {
                            const float* qv = Q.data() + (static_cast<size_t>(h) * sq + q) * HD;
                            std::vector<double> scores(skv);
                            double mx = -1e30;
                            for (int k = 0; k < skv; ++k) {
                                const float* kv = K.data() + (static_cast<size_t>(kvh) * skv + k) * HD;
                                double s = 0.0;
                                for (int d = 0; d < HD; ++d) s += static_cast<double>(qv[d]) * kv[d];
                                scores[k] = s * inv_sqrt_d;
                                mx = std::max(mx, scores[k]);
                            }
                            double denom = 0.0;
                            for (int k = 0; k < skv; ++k) {
                                scores[k] = std::exp(scores[k] - mx);
                                denom += scores[k];
                            }
                            const float* ov = Out.data() + (static_cast<size_t>(h) * sq + q) * HD;
                            for (int d = 0; d < HD; ++d) {
                                double ref = 0.0;
                                for (int k = 0; k < skv; ++k) {
                                    const float* vv = V.data() + (static_cast<size_t>(kvh) * skv + k) * HD;
                                    ref += (scores[k] / denom) * vv[d];
                                }
                                worst_err = std::max(worst_err, std::abs(ref - ov[d]));
                            }
                        }
                    }
                }
                subcases++;
            }
        }
    }
    if (worst_err > 1e-3) rep.ok = false;
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = std::to_string(subcases) + " RoPE+FlashGQA subcases (causal & non-causal)";
    return rep;
}

// 4. v7::paged_q8_gqa_decode_avx2_omp (seq_kv=53 partial last page, shuffled page table)
static CaseReport test_k04_v7_paged_q8_gqa() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int seq_kv = 53; // 3 full pages of 16 + 1 partial last page of 5
    const int H = 6, KVH = 2, HD = 64;
    auto Q = make_rand_fp32(static_cast<size_t>(H) * HD, 701u);
    auto K = make_rand_fp32(static_cast<size_t>(KVH) * seq_kv * HD, 702u);
    auto V = make_rand_fp32(static_cast<size_t>(KVH) * seq_kv * HD, 703u);

    v7::PagedQ8KVCache cache;
    std::vector<int32_t> shuffled_table = {3, 0, 2, 1}; // 4 physical blocks shuffled
    v7::quantize_kv_to_paged_q8(seq_kv, KVH, HD, K.data(), V.data(), cache, &shuffled_table);

    std::vector<float> Out(static_cast<size_t>(H) * HD, 0.0f);
    v7::paged_q8_gqa_decode_avx2_omp(seq_kv, H, Q.data(), cache, Out.data());

    // Compare against FP32 reference GQA decode (seq_q=1)
    std::vector<float> Out_ref(static_cast<size_t>(H) * HD, 0.0f);
    v6::flash_gqa_attn_avx2_omp(1, seq_kv, H, KVH, HD, Q.data(), K.data(), V.data(), Out_ref.data(), false);
    double nrmse = calc_nrmse(Out, Out_ref);
    if (!all_finite(Out) || nrmse > 0.05) rep.ok = false;

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = nrmse;
    rep.notes = "seq_kv=53 (3x16 + 5 partial page), shuffled page_table={3,0,2,1}";
    return rep;
}

// 5. v15::ternary_matmul_avx2_omp (M=1,5; N=19; K=256)
static CaseReport test_k05_v15_ternary_matmul() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int Ms[] = {1, 5};
    const int N = 19, K = 256;
    const int nb = K / TERNARY_BLOCK_SIZE;
    double worst_nrmse = 0.0;
    for (int M : Ms) {
        auto X = make_rand_fp32(static_cast<size_t>(M) * K, 1501u + M);
        auto W_fp32 = make_rand_fp32(static_cast<size_t>(N) * K, 1502u + M);
        std::vector<TernaryBlock128> W_t128(static_cast<size_t>(N) * nb);
        pack_ternary128(N, K, W_fp32.data(), W_t128.data());

        std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
        v15::ternary_matmul_avx2_omp(M, N, K, X.data(), W_t128.data(), Y.data());
        ref_ternary_matmul_fp64(M, N, K, X.data(), W_t128.data(), Y_ref.data());
        double nrmse = calc_nrmse(Y, Y_ref);
        worst_nrmse = std::max(worst_nrmse, nrmse);
        if (!all_finite(Y) || nrmse > 0.02) rep.ok = false;
    }
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_nrmse;
    rep.notes = "M=1,5 N=19 K=256 verified vs ref_ternary_matmul_fp64 (NRMSE)";
    return rep;
}

// 6. v17::mamba2_step_decode_avx2_omp (H=4, P=13, N=64)
static CaseReport test_k06_v17_mamba2_decode() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int H = 4, P = 13, N = 64;
    auto X = make_rand_fp32(static_cast<size_t>(H) * P, 1701u);
    auto B = make_rand_fp32(static_cast<size_t>(H) * N, 1702u);
    auto C = make_rand_fp32(static_cast<size_t>(H) * N, 1703u);
    auto dt = make_rand_fp32(H, 1704u, 0.01f, 0.2f);
    auto A = make_rand_fp32(H, 1705u, -2.0f, -0.1f);
    auto D_skip = make_rand_fp32(H, 1706u, 0.1f, 1.0f);
    auto h_state = make_rand_fp32(static_cast<size_t>(H) * P * N, 1707u);
    auto h_ref = h_state;
    std::vector<float> Y(static_cast<size_t>(H) * P, 0.0f);
    std::vector<float> Y_ref(static_cast<size_t>(H) * P, 0.0f);

    v17::mamba2_step_decode_avx2_omp(H, P, N, X.data(), B.data(), C.data(), dt.data(), A.data(), D_skip.data(), h_state.data(), Y.data());

    // Scalar FP64 reference check
    for (int h = 0; h < H; ++h) {
        double a_h = std::exp(static_cast<double>(dt[h]) * static_cast<double>(A[h]));
        for (int p = 0; p < P; ++p) {
            double xp = X[h * P + p];
            double acc = 0.0;
            for (int n = 0; n < N; ++n) {
                size_t idx = (static_cast<size_t>(h) * P + p) * N + n;
                double nh = a_h * h_ref[idx] + static_cast<double>(dt[h]) * B[h * N + n] * xp;
                h_ref[idx] = static_cast<float>(nh);
                acc += nh * C[h * N + n];
            }
            Y_ref[h * P + p] = static_cast<float>(acc + static_cast<double>(D_skip[h]) * xp);
        }
    }
    auto vr = verify_arrays(Y.data(), Y_ref.data(), Y.size(), 1e-4, 1e-4);
    if (!vr.passed || !all_finite(Y) || !all_finite(h_state)) rep.ok = false;

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = vr.max_abs_err;
    rep.notes = "H=4 P=13 N=64 verified vs FP64 recurrence";
    return rep;
}

// 7. v20::sparse24_q8_matmul_avx2_omp (M=1,5; N=19; K=128)
static CaseReport test_k07_v20_sparse24_q8() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int Ms[] = {1, 5};
    const int N = 19, K = 128;
    const int nb = K / SPARSE24_BLOCK_SIZE;
    double worst_nrmse = 0.0;
    for (int M : Ms) {
        auto X = make_rand_fp32(static_cast<size_t>(M) * K, 2001u + M);
        auto W_fp32 = make_rand_fp32(static_cast<size_t>(N) * K, 2002u + M);
        std::vector<Sparse24Q8Block> W_s24(static_cast<size_t>(N) * nb);
        pack_sparse24_q8(N, K, W_fp32.data(), W_s24.data());

        std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
        v20::sparse24_q8_matmul_avx2_omp(M, N, K, X.data(), W_s24.data(), Y.data());
        ref_sparse24_matmul_fp64(M, N, K, X.data(), W_s24.data(), Y_ref.data());
        double nrmse = calc_nrmse(Y, Y_ref);
        worst_nrmse = std::max(worst_nrmse, nrmse);
        if (!all_finite(Y) || nrmse > 0.02) rep.ok = false;
    }
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_nrmse;
    rep.notes = "M=1,5 N=19 K=128 verified vs ref_sparse24_matmul_fp64 (NRMSE)";
    return rep;
}

// 8. v22::avx2_topk_topp_sampler_omp (V=4099 odd vocab size, K=17, extreme -500 logits)
static CaseReport test_k08_v22_sampler() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int V = 4099;
    const int K = 17;
    const std::vector<int> recent = {0, 17, 2048, 4098, 17};
    uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    double worst_sum_err = 0.0;

    // Case A: extreme -500 logits with sparse finite peaks
    {
        std::vector<float> logits(V, -500.0f);
        logits[0] = -499.5f;
        logits[137] = -498.0f;
        logits[4098] = -497.25f;
        std::vector<std::pair<int, float>> probs;
        int tok = ::v22::avx2_topk_topp_sampler_omp(
            V, logits.data(), recent.data(), static_cast<int>(recent.size()),
            1.15f, 0.8f, K, 0.9f, rng_state, &probs
        );
        if (tok < 0 || tok >= V || probs.empty()) rep.ok = false;
        double psum = 0.0;
        for (const auto& [id, p] : probs) {
            if (id < 0 || id >= V || !std::isfinite(p) || p < 0.0f) rep.ok = false;
            psum += p;
        }
        worst_sum_err = std::max(worst_sum_err, std::abs(psum - 1.0));
    }

    // Case B: all logits == -500.0f (uniform extreme underflow stress)
    {
        std::vector<float> logits(V, -500.0f);
        std::vector<std::pair<int, float>> probs;
        int tok = ::v22::avx2_topk_topp_sampler_omp(
            V, logits.data(), recent.data(), static_cast<int>(recent.size()),
            1.2f, 1.0f, K, 0.95f, rng_state, &probs
        );
        if (tok < 0 || tok >= V || probs.empty()) rep.ok = false;
        double psum = 0.0;
        for (const auto& [id, p] : probs) {
            if (id < 0 || id >= V || !std::isfinite(p) || p < 0.0f) rep.ok = false;
            psum += p;
        }
        worst_sum_err = std::max(worst_sum_err, std::abs(psum - 1.0));
    }

    // Case C: greedy fast path on V=4099
    {
        std::vector<float> logits(V, -500.0f);
        logits[4098] = -12.5f;
        int tok = ::v22::avx2_topk_topp_sampler_omp(
            V, logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_state, nullptr
        );
        if (tok != 4098) rep.ok = false;
    }

    if (worst_sum_err > 1e-4) rep.ok = false;
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_sum_err;
    rep.notes = "V=4099 K=17 extreme -500 logits + uniform -500 + greedy tail";
    return rep;
}

// 9. v29::dit_adaln_zero_modulate_avx2_omp & flow_matching_heun_step_avx2_omp (B=2, T=13, D=72; N=1031)
static CaseReport test_k09_v29_dit_heun() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int B = 2, T = 13, D = 72;
    auto X = make_rand_fp32(static_cast<size_t>(B) * T * D, 2901u);
    auto shift = make_rand_fp32(static_cast<size_t>(B) * D, 2902u);
    auto scale = make_rand_fp32(static_cast<size_t>(B) * D, 2903u);
    std::vector<float> Out(static_cast<size_t>(B) * T * D, 0.0f);
    std::vector<float> Out_ref(static_cast<size_t>(B) * T * D, 0.0f);

    v29::dit_adaln_zero_modulate_avx2_omp(B, T, D, X.data(), shift.data(), scale.data(), Out.data(), 1e-6f);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            size_t base = (static_cast<size_t>(b) * T + t) * D;
            double mean = 0.0;
            for (int d = 0; d < D; ++d) mean += X[base + d];
            mean /= D;
            double var = 0.0;
            for (int d = 0; d < D; ++d) {
                double diff = X[base + d] - mean;
                var += diff * diff;
            }
            double inv_std = 1.0 / std::sqrt(var / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                double norm = (X[base + d] - mean) * inv_std;
                Out_ref[base + d] = static_cast<float>(norm * (1.0 + scale[b * D + d]) + shift[b * D + d]);
            }
        }
    }
    auto vr1 = verify_arrays(Out.data(), Out_ref.data(), Out.size(), 1e-4, 1e-4);

    const size_t N = 1031;
    auto x_t = make_rand_fp32(N, 2904u);
    auto v1  = make_rand_fp32(N, 2905u);
    auto v2  = make_rand_fp32(N, 2906u);
    std::vector<float> x_next(N, 0.0f);
    std::vector<float> x_ref(N, 0.0f);
    const float dt = 0.125f;
    v29::flow_matching_heun_step_avx2_omp(N, x_t.data(), v1.data(), v2.data(), dt, x_next.data());
    for (size_t i = 0; i < N; ++i) {
        x_ref[i] = x_t[i] + 0.5f * dt * (v1[i] + v2[i]);
    }
    auto vr2 = verify_arrays(x_next.data(), x_ref.data(), N, 1e-5, 1e-5);

    if (!vr1.passed || !vr2.passed || !all_finite(Out) || !all_finite(x_next)) rep.ok = false;
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = std::max(vr1.max_abs_err, vr2.max_abs_err);
    rep.notes = "AdaLN-Zero (B=2,T=13,D=72) + Heun (N=1031 prime) verified";
    return rep;
}

// 10. v30::vla_control_step_avx2_omp (live control tick + safety barrier check)
static CaseReport test_k10_v30_vla_control() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    using namespace northstar::oracle::vla;

    VlaWeights w;
    w.W_q = make_rand_fp32(static_cast<size_t>(VLA_D_MODEL) * VLA_PROPRIO_DIM, 3001u, -0.2f, 0.2f);
    w.b_q = make_rand_fp32(VLA_D_MODEL, 3002u, -0.1f, 0.1f);
    w.W1_q8.resize(static_cast<size_t>(VLA_MLP_HIDDEN) * (VLA_MLP_IN_PAD / Q8_BLOCK_SIZE));
    auto W1_fp32 = make_rand_fp32(static_cast<size_t>(VLA_MLP_HIDDEN) * VLA_MLP_IN, 3003u, -0.15f, 0.15f);
    for (int r = 0; r < VLA_MLP_HIDDEN; ++r) {
        quantize_row_q8(
            W1_fp32.data() + static_cast<size_t>(r) * VLA_MLP_IN,
            VLA_MLP_IN, VLA_MLP_IN_PAD,
            w.W1_q8.data() + static_cast<size_t>(r) * (VLA_MLP_IN_PAD / Q8_BLOCK_SIZE)
        );
    }
    w.b1 = make_rand_fp32(VLA_MLP_HIDDEN, 3004u, -0.1f, 0.1f);
    w.W2_q8.resize(static_cast<size_t>(VLA_MLP_OUT) * (VLA_MLP_HIDDEN / Q8_BLOCK_SIZE));
    auto W2_fp32 = make_rand_fp32(static_cast<size_t>(VLA_MLP_OUT) * VLA_MLP_HIDDEN, 3005u, -0.15f, 0.15f);
    for (int r = 0; r < VLA_MLP_OUT; ++r) {
        quantize_row_q8(
            W2_fp32.data() + static_cast<size_t>(r) * VLA_MLP_HIDDEN,
            VLA_MLP_HIDDEN, VLA_MLP_HIDDEN,
            w.W2_q8.data() + static_cast<size_t>(r) * (VLA_MLP_HIDDEN / Q8_BLOCK_SIZE)
        );
    }
    w.b2 = make_rand_fp32(VLA_MLP_OUT, 3006u, -0.1f, 0.1f);

    auto vision = make_rand_fp32(static_cast<size_t>(VLA_N_TOKENS) * VLA_D_MODEL, 3007u, -1.0f, 1.0f);
    auto proprio = make_rand_fp32(VLA_PROPRIO_DIM, 3008u, -1.5f, 1.5f);
    // Intentionally include large out-of-range initial actions to stress the hard safety barrier
    auto init_act = make_rand_fp32(static_cast<size_t>(VLA_CHUNK_STEPS) * VLA_ACTION_DOF, 3009u, -4.0f, 4.0f);
    std::vector<float> out_act(static_cast<size_t>(VLA_CHUNK_STEPS) * VLA_ACTION_DOF, 0.0f);
    std::vector<float> ref_act(static_cast<size_t>(VLA_CHUNK_STEPS) * VLA_ACTION_DOF, 0.0f);

    v30::vla_control_step_avx2_omp(vision.data(), proprio.data(), init_act.data(), w, out_act.data());
    ref_vla_action_chunk_fp64(vision.data(), proprio.data(), init_act.data(), w, ref_act.data());

    auto safety = check_safety_barrier(out_act.data());
    auto vr = verify_arrays(out_act.data(), ref_act.data(), out_act.size(), 1e-3, 1e-3);
    if (!all_finite(out_act) || safety.total_violations != 0 || !vr.passed) rep.ok = false;

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = vr.max_abs_err;
    rep.notes = "safety_violations=" + std::to_string(safety.total_violations) +
                " max_pos=" + std::to_string(safety.max_abs_pos) +
                " max_vel=" + std::to_string(safety.max_abs_vel);
    return rep;
}

static CaseReport test_k11_v39_fp16_bf16() {
    auto t0 = std::chrono::steady_clock::now();
    CaseReport rep;
    std::mt19937 rng(4211);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const std::pair<int, int> mn_shapes[] = {{1, 19}, {7, 37}};
    const int K = 133; // odd, non-multiple of 8 and 16
    double worst_err = 0.0;

    for (auto [M, N] : mn_shapes) {
        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W(static_cast<size_t>(N) * K);
        for (auto& v : X) v = dist(rng);
        for (auto& v : W) v = dist(rng) * 0.1f;

        std::vector<uint16_t> W_f16(static_cast<size_t>(N) * K);
        std::vector<uint16_t> W_bf16(static_cast<size_t>(N) * K);
        v39::pack_fp16(N, K, W.data(), W_f16.data());
        v39::pack_bf16(N, K, W.data(), W_bf16.data());

        std::vector<float> Y_ref_f16(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_got_f16(static_cast<size_t>(M) * N, 0.0f);
        v39::ref_fp16_matmul_fp64(M, N, K, X.data(), W_f16.data(), Y_ref_f16.data());
        v39::fp16_matmul_avx2_omp(M, N, K, X.data(), W_f16.data(), Y_got_f16.data());
        auto vr1 = verify_arrays(Y_got_f16.data(), Y_ref_f16.data(), Y_ref_f16.size(), 1e-5, 1e-4);
        worst_err = std::max(worst_err, vr1.max_abs_err);
        if (!all_finite(Y_got_f16) || vr1.max_abs_err >= 1e-5) rep.ok = false;

        std::vector<float> Y_ref_bf16(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_got_bf16(static_cast<size_t>(M) * N, 0.0f);
        v39::ref_bf16_matmul_fp64(M, N, K, X.data(), W_bf16.data(), Y_ref_bf16.data());
        v39::bf16_matmul_avx2_omp(M, N, K, X.data(), W_bf16.data(), Y_got_bf16.data());
        auto vr2 = verify_arrays(Y_got_bf16.data(), Y_ref_bf16.data(), Y_ref_bf16.size(), 1e-5, 1e-4);
        worst_err = std::max(worst_err, vr2.max_abs_err);
        if (!all_finite(Y_got_bf16) || vr2.max_abs_err >= 1e-5) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "FP16(F16C)+BF16 odd M/N/K=133 exact match";
    return rep;
}

static CaseReport test_k12_v40_awq_int4_g128() {
    auto t0 = std::chrono::steady_clock::now();
    CaseReport rep;
    std::mt19937 rng(4212);
    std::normal_distribution<float> dist(0.08f, 0.2f);

    struct Shape { int M, N, K; };
    const Shape shapes[] = {
        {1, 19, 133},
        {5, 19, 133},
        {7, 37, 261},
    };
    double worst_err = 0.0;

    for (const auto& s : shapes) {
        std::vector<float> X(static_cast<size_t>(s.M) * s.K);
        std::vector<float> W(static_cast<size_t>(s.N) * s.K);
        for (auto& v : X) v = dist(rng);
        for (auto& v : W) v = dist(rng);

        auto mat = v40::pack_awq_int4_g128(s.N, s.K, W.data());
        std::vector<float> Y_ref(static_cast<size_t>(s.M) * s.N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(s.M) * s.N, 0.0f);
        v40::ref_awq_int4_matmul_fp64(s.M, mat, X.data(), Y_ref.data());
        v40::awq_int4_g128_matmul_avx2_omp(s.M, mat, X.data(), Y_got.data());

        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
        worst_err = std::max(worst_err, vr.max_abs_err);
        if (!all_finite(Y_got) || vr.max_abs_err >= 1e-4) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "AWQ INT4 g128 odd M/N & non-128 K=133,261 exact match";
    return rep;
}

static CaseReport test_k13_v41_streaming_sink_attn() {
    namespace v41 = northstar::kernels::v41;
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(41301);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    double worst_err = 0.0;
    struct Cfg { int H, KVH, D, S, W, steps; bool rope; };
    const Cfg cfgs[] = {
        {6, 2, 70, 4, 13, 35, true},   // odd-pair head_dim=70 (not mult of 8), odd W=13, 2+ wraps
        {5, 1, 35, 0, 7, 20, false},   // odd head_dim=35, S=0 (pure sliding window), odd H=5
    };
    for (const auto& c : cfgs) {
        v41::StreamingSinkKVCache cache;
        cache.init(c.H, c.KVH, c.D, c.S, c.W, 500000.0f);
        std::vector<float> Q(static_cast<size_t>(c.H) * c.D);
        std::vector<float> K_new(static_cast<size_t>(c.KVH) * c.D);
        std::vector<float> V_new(static_cast<size_t>(c.KVH) * c.D);
        std::vector<float> out_avx(static_cast<size_t>(c.H) * c.D, 0.0f);
        std::vector<float> out_ref(static_cast<size_t>(c.H) * c.D, 0.0f);

        for (int pos = 0; pos < c.steps; ++pos) {
            for (float& x : Q) x = dist(rng);
            for (float& x : K_new) x = dist(rng);
            for (float& x : V_new) x = dist(rng);
            cache.step(Q.data(), K_new.data(), V_new.data(), out_avx.data(), c.rope);
            v41::streaming_sink_gqa_decode_ref_fp64(
                c.H, c.KVH, c.D, c.S, c.W, pos,
                Q.data(), cache.k_cache.data(), cache.v_cache.data(),
                out_ref.data(), 500000.0f, c.rope
            );
            for (size_t i = 0; i < out_avx.size(); ++i) {
                if (!std::isfinite(out_avx[i])) rep.ok = false;
                double e = std::fabs(static_cast<double>(out_avx[i]) - static_cast<double>(out_ref[i]));
                if (e > worst_err) worst_err = e;
            }
        }
    }
    if (worst_err >= 1e-5) rep.ok = false;
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "StreamingLLM odd D=70/35, odd W=13/7, S=4 & S=0 multi-wrap exact match";
    return rep;
}

static CaseReport test_k14_v42_cabi_v4_smoke() {
    namespace v39 = northstar::kernels::v39;
    namespace v40 = northstar::kernels::v40;
    namespace v41 = northstar::kernels::v41;
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(42401);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    if (ns_abi_version() != 4 || std::strcmp(ns_version(), "4.5.0") != 0) {
        rep.ok = false;
    }

    double worst_err = 0.0;

    // 1) ns_pack_fp16 + ns_fp16_matmul + ns_pack_bf16 + ns_bf16_matmul (odd M=3, N=19, K=133)
    {
        const int M = 3, N = 19, K = 133;
        std::vector<float> X(M * K), W(N * K), Y_fp16(M * N), Y_bf16(M * N), Y_ref(M * N);
        for (float& v : X) v = dist(rng);
        for (float& v : W) v = dist(rng);
        std::vector<uint16_t> W_fp16(N * K), W_bf16(N * K);

        ns_pack_fp16(N, K, W.data(), W_fp16.data());
        ns_fp16_matmul(M, N, K, X.data(), W_fp16.data(), Y_fp16.data());
        v39::ref_fp16_matmul_fp64(M, N, K, X.data(), W_fp16.data(), Y_ref.data());
        for (size_t i = 0; i < Y_fp16.size(); ++i) {
            worst_err = std::max(worst_err, std::fabs(double(Y_fp16[i]) - double(Y_ref[i])));
        }

        ns_pack_bf16(N, K, W.data(), W_bf16.data());
        ns_bf16_matmul(M, N, K, X.data(), W_bf16.data(), Y_bf16.data());
        v39::ref_bf16_matmul_fp64(M, N, K, X.data(), W_bf16.data(), Y_ref.data());
        for (size_t i = 0; i < Y_bf16.size(); ++i) {
            worst_err = std::max(worst_err, std::fabs(double(Y_bf16[i]) - double(Y_ref[i])));
        }
    }

    // 2) ns_pack_awq_int4_g128 + ns_awq_int4_g128_matmul (M=3, N=19, K=133)
    {
        const int M = 3, N = 19, K = 133;
        const int ng = (K + 127) / 128;
        const int zp_bytes = (ng + 1) / 2;
        std::vector<float> X(M * K), W(N * K), Y(M * N), Y_ref(M * N);
        for (float& v : X) v = dist(rng);
        for (float& v : W) v = dist(rng);
        std::vector<uint32_t> qw(static_cast<size_t>(N) * ng * 16);
        std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
        std::vector<uint8_t>  zp(static_cast<size_t>(N) * zp_bytes);

        ns_pack_awq_int4_g128(N, K, W.data(), qw.data(), sc.data(), zp.data());
        ns_awq_int4_g128_matmul(M, N, K, X.data(), qw.data(), sc.data(), zp.data(), Y.data());
        auto mat = v40::pack_awq_int4_g128(N, K, W.data());
        v40::ref_awq_int4_matmul_fp64(M, mat, X.data(), Y_ref.data());
        for (size_t i = 0; i < Y.size(); ++i) {
            worst_err = std::max(worst_err, std::fabs(double(Y[i]) - double(Y_ref[i])));
        }
    }

    // 3) ns_streaming_sink_attn_step (H=6, KVH=2, D=64, S=4, W=11, 20 steps)
    {
        const int H = 6, KVH = 2, D = 64, S = 4, W = 11, cap = S + W;
        std::vector<float> K_cache(static_cast<size_t>(KVH) * cap * D, 0.0f);
        std::vector<float> V_cache(static_cast<size_t>(KVH) * cap * D, 0.0f);
        std::vector<float> Q(H * D), K_new(KVH * D), V_new(KVH * D), Out(H * D), Ref(H * D);
        for (int pos = 0; pos < 20; ++pos) {
            for (float& v : Q) v = dist(rng);
            for (float& v : K_new) v = dist(rng);
            for (float& v : V_new) v = dist(rng);
            ns_streaming_sink_attn_step(
                H, KVH, D, S, W, pos,
                Q.data(), K_new.data(), V_new.data(),
                K_cache.data(), V_cache.data(), Out.data(),
                500000.0f, 1
            );
            v41::streaming_sink_gqa_decode_ref_fp64(
                H, KVH, D, S, W, pos, Q.data(), K_cache.data(), V_cache.data(), Ref.data(), 500000.0f, true
            );
            for (size_t i = 0; i < Out.size(); ++i) {
                worst_err = std::max(worst_err, std::fabs(double(Out[i]) - double(Ref[i])));
            }
        }
    }

    if (worst_err >= 1e-4) rep.ok = false;
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "C ABI v4.0 (ns_fp16/bf16/awq_int4/streaming_sink) direct FFI clean";
    return rep;
}

static CaseReport test_k15_v43_fp8_swiglu() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(43501);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::normal_distribution<float> dist_w(0.0f, 0.08f);

    struct Shape { int M, N, K; };
    const Shape shapes[] = {
        {1, 19, 133},
        {5, 19, 133},
        {7, 37, 261},
    };
    double worst_err = 0.0;

    for (const auto& s : shapes) {
        std::vector<float> X(static_cast<size_t>(s.M) * s.K);
        std::vector<float> Wg(static_cast<size_t>(s.N) * s.K);
        std::vector<float> Wu(static_cast<size_t>(s.N) * s.K);
        for (auto& v : X)  v = dist_x(rng);
        for (auto& v : Wg) v = dist_w(rng);
        for (auto& v : Wu) v = dist_w(rng);

        auto mat_g = v43::pack_fp8_e4m3_per_channel(s.N, s.K, Wg.data());
        auto mat_u = v43::pack_fp8_e4m3_per_channel(s.N, s.K, Wu.data());

        // 1) Per-channel FP8 E4M3 GEMM
        std::vector<float> Y_ref(static_cast<size_t>(s.M) * s.N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(s.M) * s.N, 0.0f);
        v43::ref_fp8_e4m3_matmul_fp64(s.M, mat_g, X.data(), Y_ref.data());
        v43::fp8_e4m3_matmul_avx2_omp(s.M, mat_g, X.data(), Y_got.data());
        auto vr1 = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-4);
        worst_err = std::max(worst_err, vr1.max_abs_err);
        if (!all_finite(Y_got) || vr1.max_abs_err >= 1e-5) rep.ok = false;

        // 2) Fused FP8 E4M3 SwiGLU
        std::vector<float> S_ref(static_cast<size_t>(s.M) * s.N, 0.0f);
        std::vector<float> S_got(static_cast<size_t>(s.M) * s.N, 0.0f);
        v43::ref_fp8_e4m3_swiglu_fp64(s.M, mat_g, mat_u, X.data(), S_ref.data());
        v43::fp8_e4m3_swiglu_avx2_omp(s.M, mat_g, mat_u, X.data(), S_got.data());
        auto vr2 = verify_arrays(S_got.data(), S_ref.data(), S_ref.size(), 1e-4, 1e-4);
        worst_err = std::max(worst_err, vr2.max_abs_err);
        if (!all_finite(S_got) || vr2.max_abs_err >= 1e-4) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "FP8 E4M3 GEMM + Fused SwiGLU odd M=1,5,7 N=19,37 K=133,261 exact match";
    return rep;
}

static CaseReport test_k16_v44_speculative_tree() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(44601);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    double worst_err = 0.0;

    // 1) Asymmetric branching tree (K=11), odd HD=70, prefix_len=0 & prefix_len=19
    v44::DraftTree asym;
    asym.parent = {-1, 0, 0, 0, 1, 1, 2, 4, 4, 6, 7};
    asym.token_id.assign(asym.parent.size(), 0);
    asym.build_mask();

    for (int P : {0, 19}) {
        const int K = asym.K, max_seq = 32, H = 6, KVH = 2, HD = 70;
        std::vector<float> Q(static_cast<size_t>(H) * K * HD);
        std::vector<float> Kp(static_cast<size_t>(KVH) * max_seq * HD);
        std::vector<float> Vp(static_cast<size_t>(KVH) * max_seq * HD);
        std::vector<float> Kt(static_cast<size_t>(KVH) * K * HD);
        std::vector<float> Vt(static_cast<size_t>(KVH) * K * HD);
        std::vector<float> Out_avx(static_cast<size_t>(H) * K * HD, 0.0f);
        std::vector<float> Out_ref(static_cast<size_t>(H) * K * HD, 0.0f);
        for (auto& v : Q) v = dist(rng);
        for (auto& v : Kp) v = dist(rng);
        for (auto& v : Vp) v = dist(rng);
        for (auto& v : Kt) v = dist(rng);
        for (auto& v : Vt) v = dist(rng);

        v44::rope_tree_avx2_omp(K, H, HD, P, asym.depth.data(), Q.data());
        v44::rope_tree_avx2_omp(K, KVH, HD, P, asym.depth.data(), Kt.data());

        v44::tree_mask_gqa_attn_avx2_omp(
            K, P, max_seq, H, KVH, HD,
            Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), asym.mask.data(), Out_avx.data()
        );
        v44::tree_mask_gqa_attn_ref_fp64(
            K, P, max_seq, H, KVH, HD,
            Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), asym.mask.data(), Out_ref.data()
        );
        auto vr = verify_arrays(Out_avx.data(), Out_ref.data(), Out_ref.size(), 1e-5, 1e-5);
        worst_err = std::max(worst_err, vr.max_abs_err);
        if (!all_finite(Out_avx) || vr.max_abs_err >= 1e-5) rep.ok = false;
    }

    // 2) End-to-end 16-token exact AR equivalence on compact odd-shaped Transformer + asymmetric K=11 tree
    {
        v44::TreeModelConfig cfg;
        cfg.hidden_dim = 84;   // 6 heads * 14 head_dim (odd-pair, non-mult-of-8!)
        cfg.ffn_dim = 133;     // odd FFN dim
        cfg.num_heads = 6;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 14;
        cfg.num_layers = 2;
        cfg.vocab_size = 37;   // odd vocab

        v44::TreeVerifyTargetModel model;
        model.init_random(cfg, 44602);
        const int gen_n = 16;
        const int max_seq = 32;
        const int start_tok = 5;

        // Sequential AR M=1 ground truth
        std::vector<v44::TreeLayerKVCache> ar_caches(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) ar_caches[l].allocate(cfg.num_kv_heads, max_seq, cfg.head_dim);
        v44::TreeVerifyWorkspace ar_ws;
        ar_ws.allocate(cfg, 1);
        v44::DraftTree single;
        single.parent = {-1};
        single.token_id = {start_tok};
        single.build_mask();

        int ar_prefix = 0;
        std::vector<int> ar_toks;
        for (int s = 0; s < gen_n; ++s) {
            auto r = v44::verify_and_commit_tree_greedy(model, single, ar_prefix, ar_caches, ar_ws);
            ar_toks.push_back(r.emitted_tokens[0]);
            single.token_id[0] = r.emitted_tokens[0];
        }

        // Parallel asymmetric K=11 tree verification
        std::vector<v44::TreeLayerKVCache> tr_caches(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) tr_caches[l].allocate(cfg.num_kv_heads, max_seq, cfg.head_dim);
        v44::TreeVerifyWorkspace tr_ws;
        tr_ws.allocate(cfg, asym.K);

        int tr_prefix = 0;
        int cur_tok = start_tok;
        std::vector<int> tr_toks;
        while (static_cast<int>(tr_toks.size()) < gen_n) {
            const int idx = static_cast<int>(tr_toks.size());
            asym.token_id[0] = cur_tok;
            for (int i = 1; i < asym.K; ++i) asym.token_id[i] = (cur_tok + i * 7) % cfg.vocab_size;
            // Place a partial matching path on nodes 1 -> 4 -> 7
            if (idx + 0 < gen_n) asym.token_id[1] = ar_toks[idx + 0];
            if (idx + 1 < gen_n) asym.token_id[4] = ar_toks[idx + 1];
            if (idx + 2 < gen_n) asym.token_id[7] = (idx % 2 == 0) ? ar_toks[idx + 2] : (ar_toks[idx + 2] + 1) % cfg.vocab_size;
            auto r = v44::verify_and_commit_tree_greedy(model, asym, tr_prefix, tr_caches, tr_ws);
            for (int tok : r.emitted_tokens) {
                if (static_cast<int>(tr_toks.size()) < gen_n) tr_toks.push_back(tok);
            }
            cur_tok = r.emitted_tokens.back();
        }
        if (tr_toks != ar_toks) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "Asymmetric K=11 tree odd HD=70/14 P=0,19 + 16/16 exact AR equivalence";
    return rep;
}

static CaseReport test_k17_v45_q2_g64() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst_err = 0.0;

    struct Shape { int M, N, K; };
    const Shape shapes[] = {
        {1, 19,  71},
        {5, 19,  71},
        {7, 37, 135},
        {1, 37, 135},
    };
    uint32_t seed = 45701;
    for (const auto& s : shapes) {
        auto X = make_rand_fp32(static_cast<size_t>(s.M) * s.K, seed++, -0.6f, 0.6f);
        auto W = make_rand_fp32(static_cast<size_t>(s.N) * s.K, seed++, -0.25f, 0.35f);
        auto mat = v45::pack_q2_g64(s.N, s.K, W.data());
        std::vector<float> Y_got(static_cast<size_t>(s.M) * s.N, 0.0f);
        std::vector<float> Y_ref(static_cast<size_t>(s.M) * s.N, 0.0f);
        v45::q2_g64_matmul_avx2_omp(s.M, mat, X.data(), Y_got.data());
        v45::ref_q2_g64_matmul_fp64(s.M, mat, X.data(), Y_ref.data());
        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
        worst_err = std::max(worst_err, vr.max_abs_err);
        if (!all_finite(Y_got) || vr.max_abs_err >= 1e-4) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "Q2_G64 (20B/64w) odd M=1,5,7 N=19,37 non-64 K=71,135 exact match";
    return rep;
}

static CaseReport test_k18_v46_multilayer_e2e() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst_err = 0.0;

    v46::TransformerConfig cfg;
    cfg.num_layers = 2;
    cfg.hidden_dim = 128;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.ffn_dim = 256;
    cfg.vocab_size = 512;
    cfg.max_seq_len = 64;

    auto model = v46::build_random_transformer(cfg, 46801);
    v46::KVCache kv_fast;
    v46::KVCacheFP64 kv_ref;
    v46::ScratchBuffers buf;
    kv_fast.init(cfg);
    kv_ref.init(cfg);

    const std::vector<int> prompt = {3, 19, 77, 141, 257};
    std::vector<float> ref_logits;
    std::vector<std::vector<float>> layers_fast, layers_ref;

    v46::forward_tokens_avx2_omp(model, prompt.data(), static_cast<int>(prompt.size()), kv_fast, buf, &layers_fast);
    v46::forward_tokens_ref_fp64(model, prompt.data(), static_cast<int>(prompt.size()), kv_ref, ref_logits, &layers_ref);

    for (int l = 0; l < cfg.num_layers; ++l) {
        auto vr = verify_arrays(layers_fast[static_cast<size_t>(l)].data(),
                                layers_ref[static_cast<size_t>(l)].data(),
                                static_cast<size_t>(cfg.hidden_dim), 1e-4, 1e-4);
        worst_err = std::max(worst_err, vr.max_abs_err);
        if (!all_finite(layers_fast[static_cast<size_t>(l)]) || vr.max_abs_err >= 1e-4) rep.ok = false;
    }
    auto vr0 = verify_arrays(buf.logits.data(), ref_logits.data(), static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
    worst_err = std::max(worst_err, vr0.max_abs_err);
    if (!all_finite(buf.logits) || vr0.max_abs_err >= 1e-4) rep.ok = false;

    uint64_t rng_g = 99ULL;
    int fast_tok = v46::sample_next_token_v22(cfg, buf.logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_g);
    int ref_tok  = v46::greedy_argmax_ref(ref_logits);
    if (fast_tok != ref_tok) rep.ok = false;

    // 8 autoregressive decode steps under ASan+UBSan
    for (int step = 0; step < 8; ++step) {
        v46::forward_tokens_avx2_omp(model, &fast_tok, 1, kv_fast, buf, nullptr);
        v46::forward_tokens_ref_fp64(model, &ref_tok, 1, kv_ref, ref_logits, nullptr);
        auto vr = verify_arrays(buf.logits.data(), ref_logits.data(), static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
        worst_err = std::max(worst_err, vr.max_abs_err);
        if (!all_finite(buf.logits) || vr.max_abs_err >= 1e-4) rep.ok = false;
        fast_tok = v46::sample_next_token_v22(cfg, buf.logits.data(), nullptr, 0, 1.0f, 0.0f, 1, 1.0f, rng_g);
        ref_tok  = v46::greedy_argmax_ref(ref_logits);
        if (fast_tok != ref_tok) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "2-layer E2E prefill(P=5) + 8-tok greedy decode exact match + layer-by-layer FP64";
    return rep;
}

static CaseReport test_k19_v47_avx2_fft() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst_err = 0.0;
    double worst_pars = 0.0;
    double worst_rt = 0.0;

    for (int N : {64, 256, 1024}) {
        std::mt19937 rng(static_cast<uint32_t>(4700 + N));
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> orig_re(static_cast<size_t>(N)), orig_im(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            orig_re[static_cast<size_t>(i)] = dist(rng);
            orig_im[static_cast<size_t>(i)] = dist(rng);
        }

        std::vector<double> dft_re(static_cast<size_t>(N)), dft_im(static_cast<size_t>(N));
        v47::dft_1d_ref_fp64(N, false, orig_re.data(), orig_im.data(), dft_re.data(), dft_im.data());

        v47::FftPlan1D fwd, inv;
        fwd.init(N, false);
        inv.init(N, true);
        v47::FftScratch1D scratch;

        std::vector<float> re = orig_re, im = orig_im;
        v47::fft_1d_avx2_omp(fwd, re.data(), im.data(), scratch);

        double err = 0.0;
        for (int i = 0; i < N; ++i) {
            err = std::max(err, std::fabs(static_cast<double>(re[static_cast<size_t>(i)]) - dft_re[static_cast<size_t>(i)]));
            err = std::max(err, std::fabs(static_cast<double>(im[static_cast<size_t>(i)]) - dft_im[static_cast<size_t>(i)]));
        }
        double pars = v47::parseval_relative_error(static_cast<size_t>(N), orig_re.data(), orig_im.data(), re.data(), im.data());

        v47::fft_1d_avx2_omp(inv, re.data(), im.data(), scratch);
        double rt = 0.0;
        for (int i = 0; i < N; ++i) {
            rt = std::max(rt, std::fabs(static_cast<double>(re[static_cast<size_t>(i)]) - static_cast<double>(orig_re[static_cast<size_t>(i)])));
            rt = std::max(rt, std::fabs(static_cast<double>(im[static_cast<size_t>(i)]) - static_cast<double>(orig_im[static_cast<size_t>(i)])));
        }

        const double fwd_tol = 1e-4 * std::sqrt(static_cast<double>(N));
        if (!all_finite(re) || !all_finite(im) || err >= fwd_tol || pars >= 1e-6 || rt >= 1e-5) rep.ok = false;
        worst_err = std::max(worst_err, err);
        worst_pars = std::max(worst_pars, pars);
        worst_rt = std::max(worst_rt, rt);
    }

    // 2D 32x32 forward / inverse / Parseval check
    {
        const int R = 32, C = 32;
        const size_t tot = static_cast<size_t>(R * C);
        std::mt19937 rng(4732);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> orig_re(tot), orig_im(tot);
        for (size_t i = 0; i < tot; ++i) { orig_re[i] = dist(rng); orig_im[i] = dist(rng); }

        std::vector<double> ref_re(orig_re.begin(), orig_re.end()), ref_im(orig_im.begin(), orig_im.end());
        v47::fft_2d_ref_fp64(R, C, false, ref_re.data(), ref_im.data());

        v47::FftPlan1D pf, pi;
        pf.init(C, false);
        pi.init(C, true);
        std::vector<float> re = orig_re, im = orig_im, tre, tim;
        v47::fft_2d_avx2_omp(pf, pf, re.data(), im.data(), tre, tim);

        double err = 0.0;
        for (size_t i = 0; i < tot; ++i) {
            err = std::max(err, std::fabs(static_cast<double>(re[i]) - ref_re[i]));
            err = std::max(err, std::fabs(static_cast<double>(im[i]) - ref_im[i]));
        }
        double pars = v47::parseval_relative_error(tot, orig_re.data(), orig_im.data(), re.data(), im.data());
        v47::fft_2d_avx2_omp(pi, pi, re.data(), im.data(), tre, tim);
        double rt = 0.0;
        for (size_t i = 0; i < tot; ++i) {
            rt = std::max(rt, std::fabs(static_cast<double>(re[i]) - static_cast<double>(orig_re[i])));
            rt = std::max(rt, std::fabs(static_cast<double>(im[i]) - static_cast<double>(orig_im[i])));
        }
        const double fwd_tol = 1e-4 * std::sqrt(static_cast<double>(tot));
        if (!all_finite(re) || !all_finite(im) || err >= fwd_tol || pars >= 1e-6 || rt >= 1e-5) rep.ok = false;
        worst_err = std::max(worst_err, err);
        worst_pars = std::max(worst_pars, pars);
        worst_rt = std::max(worst_rt, rt);
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "1D N=64,256,1024 vs FP64 DFT + 2D 32x32 + Parseval(<1e-6) + IFFT roundtrip(<1e-5)";
    return rep;
}

static CaseReport test_k20_v48_unified_serving() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst_err = 0.0;

    v48::ServingConfig cfg;
    cfg.hidden_dim = 128;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.ffn_dim = 256;
    cfg.vocab_size = 512;
    cfg.n_sinks = 4;
    cfg.window_size = 6; // forces ring-buffer wrap during 8 steps

    auto model = v48::build_random_serving_model(cfg, 48099);
    const int B = 3;
    const int steps = 8;
    const std::vector<int> init_toks = {5, 73, 211};

    std::vector<v48::UserStream> streams(static_cast<size_t>(B));
    std::vector<v48::UserStream*> ptrs(static_cast<size_t>(B));
    std::vector<v48::RefStreamOutput> refs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        streams[static_cast<size_t>(b)].init(b, init_toks[static_cast<size_t>(b)], steps, cfg);
        ptrs[static_cast<size_t>(b)] = &streams[static_cast<size_t>(b)];
        refs[static_cast<size_t>(b)] = v48::run_stream_ref_fp64(model, init_toks[static_cast<size_t>(b)], steps);
    }

    v48::BatchScratch scratch;
    for (int s = 0; s < steps; ++s) {
        std::vector<std::vector<float>> step_logits;
        v48::step_continuous_batch_avx2_omp(model, ptrs, scratch, 0.0f, 1, 1.0f, nullptr, &step_logits);
        for (int b = 0; b < B; ++b) {
            auto vr = verify_arrays(
                step_logits[static_cast<size_t>(b)].data(),
                refs[static_cast<size_t>(b)].step_logits[static_cast<size_t>(s)].data(),
                static_cast<size_t>(cfg.vocab_size), 1e-4, 1e-4);
            worst_err = std::max(worst_err, vr.max_abs_err);
            if (!all_finite(step_logits[static_cast<size_t>(b)]) || vr.max_abs_err >= 1e-4) rep.ok = false;
        }
    }
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < steps; ++s) {
            if (streams[static_cast<size_t>(b)].generated_tokens[static_cast<size_t>(s)] !=
                refs[static_cast<size_t>(b)].generated_tokens[static_cast<size_t>(s)]) {
                rep.ok = false;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "B=3 concurrent streams x 8 steps (24/24 exact tokens vs sequential FP64, O(1) KV wrap)";
    return rep;
}

static CaseReport test_k21_v49_spmm_gnn() {
    auto t0 = std::chrono::steady_clock::now();
    CaseReport rep;
    const int N = 37;
    const int D = 70; // odd, non-multiple of 8/32/64

    v49::CsrMatrix A;
    A.num_rows = N;
    A.num_cols = N;
    A.row_ptr.resize(static_cast<size_t>(N) + 1, 0);

    std::mt19937 rng(49021);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (int i = 0; i < N; ++i) {
        A.row_ptr[static_cast<size_t>(i)] = static_cast<int32_t>(A.col_idx.size());
        // Include empty rows at start, middle, and end
        if (i == 0 || i == 7 || i == 19 || i == 36) continue;
        int deg = 1 + (i % 9);
        for (int j = 0; j < deg; ++j) {
            int c = (i * 7 + j * 5) % N;
            A.col_idx.push_back(c);
            A.values.push_back(dist(rng));
        }
    }
    A.row_ptr[static_cast<size_t>(N)] = static_cast<int32_t>(A.col_idx.size());
    A.nnz = static_cast<int64_t>(A.col_idx.size());

    auto X = make_rand_fp32(static_cast<size_t>(N) * D, 49022u, -1.0f, 1.0f);
    std::vector<float> Y_ref(static_cast<size_t>(N) * D, -123.0f);
    std::vector<float> Y_got(static_cast<size_t>(N) * D, -123.0f);

    v49::spmm_csr_ref_fp64(A, D, X.data(), Y_ref.data());
    v49::spmm_csr_avx2_omp(A, D, X.data(), Y_got.data());

    auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
    if (!all_finite(Y_got) || vr.max_abs_err >= 1e-5) rep.ok = false;

    for (int er : {0, 7, 19, 36}) {
        for (int d = 0; d < D; ++d) {
            if (Y_got[static_cast<size_t>(er) * D + d] != 0.0f) rep.ok = false;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = vr.max_abs_err;
    rep.notes = "N=37, D=70, 4 empty rows, non-aligned nnz=" + std::to_string(A.nnz) + " exact vs FP64";
    return rep;
}

static CaseReport test_k22_v50_conv2d() {
    auto t0 = std::chrono::steady_clock::now();
    CaseReport rep;
    const int H = 13, W = 17, Cin = 19, Cout = 23, pad = 1;
    auto X = make_rand_fp32(static_cast<size_t>(H) * W * Cin, 50021u, -1.0f, 1.0f);
    auto W_dw = make_rand_fp32(static_cast<size_t>(9) * Cin, 50022u, -0.25f, 0.25f);
    auto W_pw = make_rand_fp32(static_cast<size_t>(Cout) * Cin, 50023u, -0.2f, 0.2f);
    auto dw_g = make_rand_fp32(Cin, 50024u, 0.5f, 1.5f);
    auto dw_b = make_rand_fp32(Cin, 50025u, -0.2f, 0.4f);
    auto dw_m = make_rand_fp32(Cin, 50026u, -0.2f, 0.2f);
    auto dw_v = make_rand_fp32(Cin, 50027u, 0.2f, 1.0f);
    auto dw_bn = v50::fold_batchnorm(Cin, dw_g.data(), dw_b.data(), dw_m.data(), dw_v.data());

    auto pw_g = make_rand_fp32(Cout, 50028u, 0.5f, 1.5f);
    auto pw_b = make_rand_fp32(Cout, 50029u, -0.2f, 0.4f);
    auto pw_m = make_rand_fp32(Cout, 50030u, -0.2f, 0.2f);
    auto pw_v = make_rand_fp32(Cout, 50031u, 0.2f, 1.0f);
    auto pw_bn = v50::fold_batchnorm(Cout, pw_g.data(), pw_b.data(), pw_m.data(), pw_v.data());

    auto pw_packed = v50::pack_pointwise_weights(Cout, Cin, W_pw.data());

    double worst_err = 0.0;
    for (int stride : {1, 2}) {
        const int Ho = v50::conv_out_dim(H, 3, stride, pad);
        const int Wo = v50::conv_out_dim(W, 3, stride, pad);
        std::vector<float> Y_ref(static_cast<size_t>(Ho) * Wo * Cout, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(Ho) * Wo * Cout, 0.0f);

        v50::ref_depthwise_separable_block_nhwc_fp64(
            H, W, Cin, Cout, stride, pad,
            X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
            W_pw.data(), pw_bn.scale.data(), pw_bn.shift.data(),
            true, Y_ref.data()
        );
        v50::depthwise_separable_block_nhwc_avx2_omp(
            H, W, Cin, stride, pad,
            X.data(), W_dw.data(), dw_bn.scale.data(), dw_bn.shift.data(),
            pw_packed, pw_bn.scale.data(), pw_bn.shift.data(),
            true, Y_got.data()
        );
        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        worst_err = std::max(worst_err, vr.max_abs_err);
        if (!all_finite(Y_got) || vr.max_abs_err >= 1e-5) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst_err;
    rep.notes = "Odd H=13,W=17,Cin=19,Cout=23 (stride=1 & stride=2) DW3x3+PW1x1+BN+ReLU6 exact vs FP64";
    return rep;
}

static CaseReport test_k23_v51_flash_cross_attn() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();

    // Odd seq_q=13, seq_kv=71, H=6, KVH=2, HD=70 (non-multiples of 4/8/16/64)
    const int H = 6, KVH = 2, seq_q = 13, seq_kv = 71, HD = 70;
    auto Q = make_rand_fp32(static_cast<size_t>(H) * seq_q * HD, 51001u, -1.0f, 1.0f);
    auto K = make_rand_fp32(static_cast<size_t>(KVH) * seq_kv * HD, 51002u, -1.0f, 1.0f);
    auto V = make_rand_fp32(static_cast<size_t>(KVH) * seq_kv * HD, 51003u, -1.0f, 1.0f);

    std::vector<float> O_ref(static_cast<size_t>(H) * seq_q * HD, 0.0f);
    std::vector<float> O_got(static_cast<size_t>(H) * seq_q * HD, 0.0f);

    v51::ref_flash_cross_attn_fp64(H, KVH, seq_q, seq_kv, HD, Q.data(), K.data(), V.data(), O_ref.data());
    v51::flash_cross_attn_avx2_omp(H, KVH, seq_q, seq_kv, HD, Q.data(), K.data(), V.data(), O_got.data());

    auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) rep.ok = false;

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = vr.max_abs_err;
    rep.notes = "Odd seq_q=13,seq_kv=71,H=6,KVH=2,HD=70 O(1) score-tile Flash Cross-Attn exact vs FP64";
    return rep;
}

static CaseReport test_k24_v52_multimodal_vlm() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();

    // Compact odd-shape E2E multimodal step (v50 + v51 + v43 + v22)
    v52::VlmConfig cfg;
    cfg.img_h = 11; cfg.img_w = 13; cfg.img_c = 19; cfg.vis_c = 23;
    cfg.vis_stride = 2; cfg.vis_pad = 1; // 6x7 = 42 visual tokens
    cfg.num_heads = 4; cfg.num_kv_heads = 2; cfg.head_dim = 18;
    cfg.hidden_dim = cfg.num_heads * cfg.head_dim; // 72
    cfg.ffn_dim = 110;
    cfg.vocab_size = 257;

    auto weights = v52::init_random_vlm_weights(cfg, 52001u);
    auto img = make_rand_fp32(static_cast<size_t>(cfg.img_h) * cfg.img_w * cfg.img_c, 52002u, -1.0f, 1.0f);
    const int seq_q = 7;
    auto lang = make_rand_fp32(static_cast<size_t>(seq_q) * cfg.hidden_dim, 52003u, -1.0f, 1.0f);

    v52::VlmWorkspace ws;
    auto ref_out = v52::vlm_forward_ref_fp64(weights, seq_q, img.data(), lang.data(), 0x521234ULL);
    auto avx_out = v52::vlm_forward_avx2_omp(weights, seq_q, img.data(), lang.data(), ws, 0x521234ULL);

    auto vr = verify_arrays(avx_out.logits.data(), ref_out.logits.data(), ref_out.logits.size(), 1e-4, 1e-4);
    if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4 || avx_out.greedy_token != ref_out.greedy_token) {
        rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = vr.max_abs_err;
    rep.notes = "Compact odd E2E Multimodal VLM (v50+v51+v43+v22, 42 vis_tok, seq_q=7, D=72, V=257) exact greedy + logits vs FP64";
    return rep;
}

static CaseReport test_k25_v53_moe_grouped() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int M = 11, D = 70, FFN = 98, E = 5, top_k = 2;
    auto X = make_rand_fp32(static_cast<size_t>(M) * D, 53501u, -0.5f, 0.5f);
    auto Wr = make_rand_fp32(static_cast<size_t>(E) * D, 53502u, -0.2f, 0.2f);
    std::vector<std::vector<float>> wg_b(E), wu_b(E), wd_b(E);
    std::vector<const float*> wg_p(E), wu_p(E), wd_p(E);
    std::vector<o21::MoeInt4Matrix> wg_i4(E), wu_i4(E), wd_i4(E);
    std::vector<o21::MoeFp8Matrix> wg_f8(E), wu_f8(E), wd_f8(E);
    for (int e = 0; e < E; ++e) {
        wg_b[e] = make_rand_fp32(static_cast<size_t>(FFN) * D, 53600u + e * 3u, -0.15f, 0.15f);
        wu_b[e] = make_rand_fp32(static_cast<size_t>(FFN) * D, 53601u + e * 3u, -0.15f, 0.15f);
        wd_b[e] = make_rand_fp32(static_cast<size_t>(D) * FFN, 53602u + e * 3u, -0.15f, 0.15f);
        wg_p[e] = wg_b[e].data(); wu_p[e] = wu_b[e].data(); wd_p[e] = wd_b[e].data();
        wg_i4[e] = v53::pack_moe_int4_g32_fast_omp(FFN, D, wg_p[e]);
        wu_i4[e] = v53::pack_moe_int4_g32_fast_omp(FFN, D, wu_p[e]);
        wd_i4[e] = v53::pack_moe_int4_g32_fast_omp(D, FFN, wd_p[e]);
        wg_f8[e] = v53::pack_moe_fp8_e4m3_fast_omp(FFN, D, wg_p[e]);
        wu_f8[e] = v53::pack_moe_fp8_e4m3_fast_omp(FFN, D, wu_p[e]);
        wd_f8[e] = v53::pack_moe_fp8_e4m3_fast_omp(D, FFN, wd_p[e]);
    }
    const size_t n = static_cast<size_t>(M) * D;
    std::vector<float> rf32(n), gf32(n), ri4(n), gi4(n), rf8(n), gf8(n);
    v53::MoeGroupedWorkspace ws;
    o21::ref_moe_swiglu_fp32_fp64(M, D, FFN, E, top_k, X.data(), Wr.data(), wg_p, wu_p, wd_p, rf32.data());
    v53::moe_grouped_swiglu_fp32_avx2_omp(M, D, FFN, E, top_k, X.data(), Wr.data(), wg_p, wu_p, wd_p, gf32.data(), ws);
    o21::ref_moe_swiglu_int4_fp64(M, D, FFN, E, top_k, X.data(), Wr.data(), wg_i4, wu_i4, wd_i4, ri4.data());
    v53::moe_grouped_swiglu_int4_avx2_omp(M, D, FFN, E, top_k, X.data(), Wr.data(), wg_i4, wu_i4, wd_i4, gi4.data(), ws);
    o21::ref_moe_swiglu_fp8_fp64(M, D, FFN, E, top_k, X.data(), Wr.data(), wg_f8, wu_f8, wd_f8, rf8.data());
    v53::moe_grouped_swiglu_fp8_avx2_omp(M, D, FFN, E, top_k, X.data(), Wr.data(), wg_f8, wu_f8, wd_f8, gf8.data(), ws);

    auto v1 = verify_arrays(gf32.data(), rf32.data(), n, 1e-5, 1e-5);
    auto v2 = verify_arrays(gi4.data(),  ri4.data(),  n, 1e-5, 1e-5);
    auto v3 = verify_arrays(gf8.data(),  rf8.data(),  n, 1e-5, 1e-5);
    double worst = std::max({v1.max_abs_err, v2.max_abs_err, v3.max_abs_err});
    if (v1.nan_or_inf_count || v2.nan_or_inf_count || v3.nan_or_inf_count || worst >= 1e-5) {
        rep.ok = false;
    }
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd M=11, D=70, FFN=98, E=5, k=2 (FP32 + INT4-G32 + FP8-E4M3) vs frozen FP64";
    return rep;
}

static CaseReport test_k26_v54_spec_tree_attn() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    const int H = 6, KVH = 2, L_kv = 71, K_tree = 13, HD = 70;
    o21::SpecTree tree;
    tree.parent = {-1, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7};
    tree.token_id = {3, 7, 11, 2, 9, 5, 13, 1, 4, 8, 6, 12, 15};
    tree.build_tables();

    auto Q  = make_rand_fp32(static_cast<size_t>(H) * K_tree * HD, 54501u, -0.7f, 0.7f);
    auto Kp = make_rand_fp32(static_cast<size_t>(KVH) * L_kv * HD, 54502u, -0.7f, 0.7f);
    auto Vp = make_rand_fp32(static_cast<size_t>(KVH) * L_kv * HD, 54503u, -0.7f, 0.7f);
    auto Kt = make_rand_fp32(static_cast<size_t>(KVH) * K_tree * HD, 54504u, -0.7f, 0.7f);
    auto Vt = make_rand_fp32(static_cast<size_t>(KVH) * K_tree * HD, 54505u, -0.7f, 0.7f);

    std::vector<float> o_ref(static_cast<size_t>(H) * K_tree * HD, 0.0f);
    std::vector<float> o_got(static_cast<size_t>(H) * K_tree * HD, 0.0f);
    o21::ref_spec_tree_attn_fp64(H, KVH, L_kv, K_tree, HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.mask.data(), o_ref.data());
    v54::spec_tree_attn_flash_avx2_omp(H, KVH, L_kv, K_tree, HD, Q.data(), Kp.data(), Vp.data(), Kt.data(), Vt.data(), tree.bitmask.data(), tree.mask_words, o_got.data());
    auto vr1 = verify_arrays(o_got.data(), o_ref.data(), o_ref.size(), 1e-5, 1e-5);

    // Also test L_kv = 0 edge case (pure tree attention without prefix)
    o21::ref_spec_tree_attn_fp64(H, KVH, 0, K_tree, HD, Q.data(), nullptr, nullptr, Kt.data(), Vt.data(), tree.mask.data(), o_ref.data());
    v54::spec_tree_attn_flash_avx2_omp(H, KVH, 0, K_tree, HD, Q.data(), nullptr, nullptr, Kt.data(), Vt.data(), tree.bitmask.data(), tree.mask_words, o_got.data());
    auto vr2 = verify_arrays(o_got.data(), o_ref.data(), o_ref.size(), 1e-5, 1e-5);

    // Exact prefix verifier check
    const int V = 19;
    std::vector<float> logits(static_cast<size_t>(K_tree) * V, -1.0f);
    logits[0 * V + 7] = 5.0f;
    logits[1 * V + 9] = 5.0f;
    logits[4 * V + 8] = 5.0f;
    logits[9 * V + 17] = 5.0f;
    auto got_v = v54::verify_spec_tree_exact_avx2(K_tree, V, tree.parent.data(), tree.token_id.data(), logits.data());
    auto ref_v = o21::ref_verify_spec_tree_exact(K_tree, V, tree.parent.data(), tree.token_id.data(), logits.data());

    double worst = std::max(vr1.max_abs_err, vr2.max_abs_err);
    if (vr1.nan_or_inf_count || vr2.nan_or_inf_count || worst >= 1e-5 ||
        got_v.accepted_nodes != ref_v.accepted_nodes || got_v.accepted_tokens != ref_v.accepted_tokens) {
        rep.ok = false;
    }
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd H=6, KVH=2, L_kv=71 & 0, K_tree=13, HD=70 + exact prefix verifier vs frozen FP64";
    return rep;
}

static CaseReport test_k27_v55_flash_decode_splitk() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst = 0.0;

    // Odd shape 1: H=6, KVH=2 (gqa=3), L_kv=73, HD=70 across S=1, 4, 8
    {
        const int H = 6, KVH = 2, L_kv = 73, HD = 70;
        auto Q = make_rand_fp32(static_cast<size_t>(H) * HD, 55001u, -0.7f, 0.7f);
        auto K = make_rand_fp32(static_cast<size_t>(KVH) * L_kv * HD, 55002u, -0.7f, 0.7f);
        auto V = make_rand_fp32(static_cast<size_t>(KVH) * L_kv * HD, 55003u, -0.7f, 0.7f);
        std::vector<float> o_ref(static_cast<size_t>(H) * HD, 0.0f);
        std::vector<float> o_got(static_cast<size_t>(H) * HD, 0.0f);
        o22::ref_flash_decode_gqa_fp64(H, KVH, L_kv, HD, Q.data(), K.data(), V.data(), o_ref.data());
        for (int s : {1, 4, 8}) {
            ns_flash_decode_splitk_fp32(H, KVH, L_kv, HD, Q.data(), K.data(), V.data(), o_got.data(), s);
            auto vr = verify_arrays(o_got.data(), o_ref.data(), o_ref.size(), 1e-5, 1e-5);
            worst = std::max(worst, vr.max_abs_err);
            if (vr.nan_or_inf_count || vr.max_abs_err >= 1e-5) rep.ok = false;
        }
    }
    // Edge case 2: L_kv=1, S_splits=8 > L_kv, H=4, KVH=1, HD=35 (odd HD)
    {
        const int H = 4, KVH = 1, L_kv = 1, HD = 35;
        auto Q = make_rand_fp32(static_cast<size_t>(H) * HD, 55011u, -0.7f, 0.7f);
        auto K = make_rand_fp32(static_cast<size_t>(KVH) * L_kv * HD, 55012u, -0.7f, 0.7f);
        auto V = make_rand_fp32(static_cast<size_t>(KVH) * L_kv * HD, 55013u, -0.7f, 0.7f);
        std::vector<float> o_ref(static_cast<size_t>(H) * HD, 0.0f);
        std::vector<float> o_got(static_cast<size_t>(H) * HD, 0.0f);
        o22::ref_flash_decode_gqa_fp64(H, KVH, L_kv, HD, Q.data(), K.data(), V.data(), o_ref.data());
        ns_flash_decode_splitk_fp32(H, KVH, L_kv, HD, Q.data(), K.data(), V.data(), o_got.data(), 8);
        auto vr = verify_arrays(o_got.data(), o_ref.data(), o_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count || vr.max_abs_err >= 1e-5) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd H=6,KVH=2,L_kv=73,HD=70 (S=1/4/8) + L_kv=1,HD=35 edge case vs frozen FP64";
    return rep;
}

static CaseReport test_k28_v56_fused_rope_kv8() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst = 0.0;

    struct Cfg { int M, H, KVH, HD, pos, max_seq; };
    const Cfg cfgs[] = {
        {5, 6, 2,  70, 13, 32},  // odd M, H, non-mult-8 HD=70, non-zero cache_pos
        {2, 2, 1, 300,  3, 10},  // HD=300 > 256 exercises heap scratch fallback
    };
    for (int ci = 0; ci < 2; ++ci) {
        const auto& c = cfgs[ci];
        const int D = c.H * c.HD;
        const int D_kv = c.KVH * c.HD;
        const uint32_t sd = 56000u + static_cast<uint32_t>(ci) * 31u;
        auto X_q = make_rand_fp32(static_cast<size_t>(c.M) * D, sd + 1u, -1.5f, 1.5f);
        auto X_k = make_rand_fp32(static_cast<size_t>(c.M) * D_kv, sd + 2u, -1.5f, 1.5f);
        auto X_v = make_rand_fp32(static_cast<size_t>(c.M) * D_kv, sd + 3u, -1.5f, 1.5f);
        auto W_q = make_rand_fp32(static_cast<size_t>(D), sd + 4u, -1.0f, 1.0f);
        auto W_k = make_rand_fp32(static_cast<size_t>(D_kv), sd + 5u, -1.0f, 1.0f);
        std::vector<float> cs(static_cast<size_t>(c.M) * (c.HD / 2));
        std::vector<float> sn(static_cast<size_t>(c.M) * (c.HD / 2));
        o22::build_rope_cos_sin_fp64(c.M, c.HD, c.pos, 500000.0, cs.data(), sn.data());

        std::vector<float> q_ref(static_cast<size_t>(c.M) * D, 0.0f);
        std::vector<float> k_ref(static_cast<size_t>(c.M) * D_kv, 0.0f);
        std::vector<int8_t> kc_ref(static_cast<size_t>(c.KVH) * c.max_seq * c.HD, 0);
        std::vector<float> ks_ref(static_cast<size_t>(c.KVH) * c.max_seq, 0.0f);
        std::vector<int8_t> vc_ref(static_cast<size_t>(c.KVH) * c.max_seq * c.HD, 0);
        std::vector<float> vs_ref(static_cast<size_t>(c.KVH) * c.max_seq, 0.0f);
        o22::ref_fused_rope_kv8_append_fp64(
            c.M, c.H, c.KVH, c.HD,
            X_q.data(), X_k.data(), X_v.data(), W_q.data(), W_k.data(),
            cs.data(), sn.data(), 1e-5f, c.pos, c.max_seq,
            q_ref.data(), k_ref.data(), kc_ref.data(), ks_ref.data(), vc_ref.data(), vs_ref.data()
        );

        std::vector<float> q_got(static_cast<size_t>(c.M) * D, 0.0f);
        std::vector<float> k_got(static_cast<size_t>(c.M) * D_kv, 0.0f);
        std::vector<int8_t> kc_got(static_cast<size_t>(c.KVH) * c.max_seq * c.HD, 0);
        std::vector<float> ks_got(static_cast<size_t>(c.KVH) * c.max_seq, 0.0f);
        std::vector<int8_t> vc_got(static_cast<size_t>(c.KVH) * c.max_seq * c.HD, 0);
        std::vector<float> vs_got(static_cast<size_t>(c.KVH) * c.max_seq, 0.0f);
        ns_fused_rope_kv8_append(
            c.M, c.H, c.KVH, c.HD,
            X_q.data(), X_k.data(), X_v.data(), W_q.data(), W_k.data(),
            cs.data(), sn.data(), 1e-5f, c.pos, c.max_seq,
            q_got.data(), k_got.data(), kc_got.data(), ks_got.data(), vc_got.data(), vs_got.data()
        );

        auto vrq = verify_arrays(q_got.data(), q_ref.data(), q_ref.size(), 1e-5, 1e-5);
        auto vrk = verify_arrays(k_got.data(), k_ref.data(), k_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, std::max(vrq.max_abs_err, vrk.max_abs_err));
        if (vrq.nan_or_inf_count || vrk.nan_or_inf_count || vrq.max_abs_err >= 1e-5 || vrk.max_abs_err >= 1e-5) {
            rep.ok = false;
        }
        for (int m = 0; m < c.M; ++m) {
            const int slot = c.pos + m;
            for (int kvh = 0; kvh < c.KVH; ++kvh) {
                const size_t kv_idx = static_cast<size_t>(kvh) * c.max_seq + slot;
                const double sk = ks_got[kv_idx], sv = vs_got[kv_idx];
                if (sk <= 0.0 || sv <= 0.0) { rep.ok = false; continue; }
                for (int d = 0; d < c.HD; ++d) {
                    const double ek = std::abs(kc_got[kv_idx * c.HD + d] * sk - k_ref[(static_cast<size_t>(m) * c.KVH + kvh) * c.HD + d]);
                    const double ev = std::abs(vc_got[kv_idx * c.HD + d] * sv - X_v[(static_cast<size_t>(m) * c.KVH + kvh) * c.HD + d]);
                    if (ek > 0.501 * sk + 1e-5 || ev > 0.501 * sv + 1e-5) rep.ok = false;
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd M=5,H=6,KVH=2,HD=70,pos=13 + HD=300 heap fallback vs frozen FP64";
    return rep;
}

// 29. v57::mamba2_ssd_chunk_fp32_avx2_omp (odd H=3, L=137 & L=1, P=35, N=29, h_init + a_t=0 reset)
static CaseReport test_k29_v57_mamba2_ssd_chunk() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst = 0.0;

    struct Cfg { int H, L, P, N; bool use_init; };
    const Cfg cfgs[] = {
        {3, 137, 35, 29, true},
        {2,   1, 19, 13, true},
        {2,  65, 17, 25, false},
    };
    for (int ci = 0; ci < 3; ++ci) {
        const auto& c = cfgs[ci];
        const uint32_t s = 57900u + static_cast<uint32_t>(ci) * 11u;
        auto X = make_rand_fp32(static_cast<size_t>(c.H) * c.L * c.P, s + 1u, -0.35f, 0.35f);
        auto B = make_rand_fp32(static_cast<size_t>(c.H) * c.L * c.N, s + 2u, -0.20f, 0.20f);
        auto C = make_rand_fp32(static_cast<size_t>(c.H) * c.L * c.N, s + 3u, -0.20f, 0.20f);
        auto a = make_rand_fp32(static_cast<size_t>(c.H) * c.L, s + 4u, 0.88f, 0.98f);
        auto D = make_rand_fp32(static_cast<size_t>(c.H), s + 5u, -0.4f, 0.4f);
        auto hi = make_rand_fp32(static_cast<size_t>(c.H) * c.N * c.P, s + 6u, -0.15f, 0.15f);
        if (c.L > 71) a[static_cast<size_t>(1) * c.L + 71] = 0.0f;

        std::vector<float> Y_ref(static_cast<size_t>(c.H) * c.L * c.P, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(c.H) * c.L * c.P, 0.0f);
        std::vector<float> hf_ref(static_cast<size_t>(c.H) * c.N * c.P, 0.0f);
        std::vector<float> hf_got(static_cast<size_t>(c.H) * c.N * c.P, 0.0f);

        const float* hi_ptr = c.use_init ? hi.data() : nullptr;
        o23::ref_mamba2_ssd_fp64(c.H, c.L, c.P, c.N, X.data(), B.data(), C.data(), a.data(), D.data(), hi_ptr, Y_ref.data(), hf_ref.data());
        ns_mamba2_ssd_chunk_fp32(c.H, c.L, c.P, c.N, X.data(), B.data(), C.data(), a.data(), D.data(), hi_ptr, Y_got.data(), hf_got.data());

        auto vry = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        auto vrh = verify_arrays(hf_got.data(), hf_ref.data(), hf_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, std::max(vry.max_abs_err, vrh.max_abs_err));
        if (vry.nan_or_inf_count || vrh.nan_or_inf_count || vry.max_abs_err >= 1e-5 || vrh.max_abs_err >= 1e-5) {
            rep.ok = false;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd H=3,L=137 & L=1 & L=65,P=35,N=29 (h_init + a_t=0 reset) via C ABI vs frozen FP64";
    return rep;
}

// 30. v58::sparse24_int8_gemm_avx2_omp (odd M=1/5/11/23, N=37, K=52 + 2:4 mask legality)
static CaseReport test_k30_v58_sparse24_int8_gemm() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    double worst = 0.0;

    const int N = 37, K = 52;
    auto W = make_rand_fp32(static_cast<size_t>(N) * K, 58901u, -1.0f, 1.0f);
    std::vector<int8_t> vals(static_cast<size_t>(N) * (K / 2), 0);
    std::vector<uint8_t> idxs(static_cast<size_t>(N) * o23::sparse24_meta_bytes_per_row(K), 0);
    std::vector<float> scales(static_cast<size_t>(N), 0.0f);

    o23::pack_sparse24_int8(N, K, W.data(), vals.data(), idxs.data(), scales.data());
    if (!o23::verify_sparse24_mask_legality(N, K, idxs.data())) {
        rep.ok = false;
    }

    const int Ms[] = {1, 5, 11, 23};
    for (int M : Ms) {
        auto X = make_rand_fp32(static_cast<size_t>(M) * K, 58910u + static_cast<uint32_t>(M), -0.5f, 0.5f);
        std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(M) * N, 0.0f);
        o23::ref_sparse24_int8_gemm_fp64(M, N, K, X.data(), vals.data(), idxs.data(), scales.data(), Y_ref.data());
        ns_sparse24_int8_gemm(M, N, K, X.data(), vals.data(), idxs.data(), scales.data(), Y_got.data());

        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count || vr.max_abs_err >= 1e-5) {
            rep.ok = false;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd M=1/5/11/23,N=37,K=52 (2:4 legality + 5-bit INT8) via C ABI vs frozen FP64";
    return rep;
}

static CaseReport test_k31_v59_gla_chunk_attn() {
    namespace v59 = northstar::kernels::v59;
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(59591);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> gdist(0.85f, 0.98f);
    double worst = 0.0;

    // Case A: Odd H=3, L=137 (non-multiple of Q=64), D_k=29, D_v=35 with S_init + g=0 reset
    {
        const int H = 3, L = 137, D_k = 29, D_v = 35;
        std::vector<float> Q(static_cast<size_t>(H) * L * D_k);
        std::vector<float> K(static_cast<size_t>(H) * L * D_k);
        std::vector<float> V(static_cast<size_t>(H) * L * D_v);
        std::vector<float> G(static_cast<size_t>(H) * L * D_k);
        std::vector<float> Si(static_cast<size_t>(H) * D_k * D_v);
        for (float& v : Q) v = dist(rng);
        for (float& v : K) v = dist(rng);
        for (float& v : V) v = dist(rng);
        for (float& v : G) v = gdist(rng);
        for (float& v : Si) v = dist(rng);
        G[(static_cast<size_t>(1) * L + 71) * D_k + 5] = 0.0f;

        std::vector<float> O_ref(static_cast<size_t>(H) * L * D_v, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(H) * L * D_v, 0.0f);
        std::vector<float> sf_ref(static_cast<size_t>(H) * D_k * D_v, 0.0f);
        std::vector<float> sf_got(static_cast<size_t>(H) * D_k * D_v, 0.0f);

        o24::ref_gla_fp64(H, L, D_k, D_v, Q.data(), K.data(), V.data(), G.data(), Si.data(), O_ref.data(), sf_ref.data());
        ns_gla_chunk_attn_fp32(H, L, D_k, D_v, Q.data(), K.data(), V.data(), G.data(), Si.data(), O_got.data(), sf_got.data());

        auto vr_o = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        auto vr_s = verify_arrays(sf_got.data(), sf_ref.data(), sf_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, std::max(vr_o.max_abs_err, vr_s.max_abs_err));
        if (vr_o.nan_or_inf_count != 0 || vr_s.nan_or_inf_count != 0 || worst >= 1e-5) rep.ok = false;
    }

    // Case B: Minimal L=1, H=1, D_k=7, D_v=11 with nullable S_init/S_final
    {
        const int H = 1, L = 1, D_k = 7, D_v = 11;
        std::vector<float> Q(D_k), K(D_k), V(D_v), G(D_k);
        for (float& v : Q) v = dist(rng);
        for (float& v : K) v = dist(rng);
        for (float& v : V) v = dist(rng);
        for (float& v : G) v = gdist(rng);
        std::vector<float> O_ref(D_v, 0.0f), O_got(D_v, 0.0f);
        o24::ref_gla_fp64(H, L, D_k, D_v, Q.data(), K.data(), V.data(), G.data(), nullptr, O_ref.data(), nullptr);
        v59::gla_chunk_attn_fp32_avx2_omp(H, L, D_k, D_v, Q.data(), K.data(), V.data(), G.data(), nullptr, O_got.data(), nullptr);
        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd H=3,L=137,Dk=29,Dv=35 (S_init+g=0) & L=1 via C ABI vs frozen FP64";
    return rep;
}

static CaseReport test_k32_v60_paged_kv4_decode() {
    namespace v60 = northstar::kernels::v60;
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(60601);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    double worst = 0.0;

    // Exercise both KVH < threads (H=6,KVH=2) and KVH >= threads (H=16,KVH=4, group_ratio=4), plus L_kv=1
    struct Cfg { int H, KVH, L_kv, HD; };
    const Cfg cfgs[] = {
        {6,  2, 73, 37},
        {16, 4, 53, 70},
        {4,  4,  1, 64},
    };
    for (const auto& c : cfgs) {
        const int nl = (c.L_kv + v60::PAGED_KV4_BLOCK_SIZE - 1) / v60::PAGED_KV4_BLOCK_SIZE;
        const int nb = nl + 5;
        const int ng = o24::paged_kv4_num_groups(c.HD);
        const int pbb = o24::paged_kv4_packed_bytes(c.HD);

        std::vector<int32_t> bt(static_cast<size_t>(nb));
        std::iota(bt.begin(), bt.end(), 0);
        std::shuffle(bt.begin(), bt.end(), rng);
        bt.resize(static_cast<size_t>(nl));

        std::vector<float> Q(static_cast<size_t>(c.H) * c.HD);
        std::vector<float> K_f(static_cast<size_t>(c.KVH) * c.L_kv * c.HD);
        std::vector<float> V_f(static_cast<size_t>(c.KVH) * c.L_kv * c.HD);
        for (float& v : Q) v = dist(rng);
        for (float& v : K_f) v = dist(rng);
        for (float& v : V_f) v = dist(rng);

        const size_t q4_tot = static_cast<size_t>(nb) * c.KVH * v60::PAGED_KV4_BLOCK_SIZE * pbb;
        const size_t sc_tot = static_cast<size_t>(nb) * c.KVH * v60::PAGED_KV4_BLOCK_SIZE * ng;
        std::vector<uint8_t> K_q4(q4_tot, 0x88u), V_q4(q4_tot, 0x88u);
        std::vector<float> K_sc(sc_tot, 0.0f), V_sc(sc_tot, 0.0f);

        o24::pack_paged_kv4_cache(c.KVH, c.L_kv, c.HD, nb, bt.data(), K_f.data(), V_f.data(),
                                  K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data());

        std::vector<float> O_ref(static_cast<size_t>(c.H) * c.HD, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(c.H) * c.HD, 0.0f);
        o24::ref_paged_kv4_decode_gqa_fp64(c.H, c.KVH, c.L_kv, c.HD, nb, bt.data(),
                                           Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_ref.data());
        ns_paged_kv4_decode_gqa(c.H, c.KVH, c.L_kv, c.HD, nb, bt.data(),
                                Q.data(), K_q4.data(), K_sc.data(), V_q4.data(), V_sc.data(), O_got.data());

        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-5, 1e-5);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-5) rep.ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd H=6/16/4, L=73/53/1, HD=37/70/64 (shuffled pages, INT4 g32) via C ABI vs frozen FP64";
    return rep;
}

static CaseReport test_k33_v61_mla_compressed_kv() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(61611);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    double worst = 0.0;

    struct Cfg { int H, S, dh, dc, causal; };
    const Cfg cfgs[] = {
        {3, 73, 29, 19, 1},
        {2, 17, 13, 11, 0},
        {1,  1, 37, 17, 1},
    };
    for (const auto& c : cfgs) {
        std::vector<float> Q(static_cast<size_t>(c.H) * c.S * c.dh);
        std::vector<float> Ckv(static_cast<size_t>(c.S) * c.dc);
        std::vector<float> Wuk(static_cast<size_t>(c.H) * c.dh * c.dc);
        std::vector<float> Wuv(static_cast<size_t>(c.H) * c.dh * c.dc);
        for (float& v : Q) v = dist(rng);
        for (float& v : Ckv) v = dist(rng);
        for (float& v : Wuk) v = dist(rng);
        for (float& v : Wuv) v = dist(rng);

        std::vector<float> O_ref(static_cast<size_t>(c.H) * c.S * c.dh, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(c.H) * c.S * c.dh, 0.0f);
        o25::ref_mla_compressed_kv_fp64(c.H, c.S, c.dh, c.dc, c.causal, Q.data(), Ckv.data(), Wuk.data(), Wuv.data(), O_ref.data());
        ns_kernel_mla_compressed_kv(c.H, c.S, c.dh, c.dc, c.causal, Q.data(), Ckv.data(), Wuk.data(), Wuv.data(), O_got.data());

        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-4, 1e-4);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) rep.ok = false;
    }
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd H=3/2/1, S=73/17/1, dh=29/13/37, dc=19/11/17 (causal+full MLA) via C ABI vs frozen FP64";
    return rep;
}

static CaseReport test_k34_v62_fp8_e4m3_swiglu() {
    CaseReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(62621);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    double worst = 0.0;

    struct Cfg { int M, N, K; bool swiglu; };
    const Cfg cfgs[] = {
        {7, 37, 195, true},
        {1, 13, 131, false},
        {1, 29, 256, true},
    };
    for (const auto& c : cfgs) {
        const int nb = o25::fp8_num_blocks(c.K);
        std::vector<float> X(static_cast<size_t>(c.M) * c.K);
        std::vector<float> Wg(static_cast<size_t>(c.N) * c.K);
        std::vector<float> Wu(static_cast<size_t>(c.N) * c.K);
        for (float& v : X) v = dist(rng);
        for (float& v : Wg) v = dist(rng);
        for (float& v : Wu) v = dist(rng);

        std::vector<uint8_t> Wg_q8(static_cast<size_t>(c.N) * c.K), Wu_q8(static_cast<size_t>(c.N) * c.K);
        std::vector<float> Wg_sc(static_cast<size_t>(c.N) * nb), Wu_sc(static_cast<size_t>(c.N) * nb);
        o25::quantize_e4m3_block128(c.N, c.K, Wg.data(), Wg_q8.data(), Wg_sc.data());
        if (c.swiglu) o25::quantize_e4m3_block128(c.N, c.K, Wu.data(), Wu_q8.data(), Wu_sc.data());

        std::vector<float> Y_ref(static_cast<size_t>(c.M) * c.N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(c.M) * c.N, 0.0f);
        o25::ref_fp8_e4m3_gemm_swiglu_fp64(
            c.M, c.N, c.K, X.data(), Wg_q8.data(), Wg_sc.data(),
            c.swiglu ? Wu_q8.data() : nullptr, c.swiglu ? Wu_sc.data() : nullptr, Y_ref.data()
        );
        ns_kernel_fp8_e4m3_gemm(
            c.M, c.N, c.K, X.data(), Wg_q8.data(), Wg_sc.data(),
            c.swiglu ? Wu_q8.data() : nullptr, c.swiglu ? Wu_sc.data() : nullptr, Y_got.data()
        );
        auto vr = verify_arrays(Y_got.data(), Y_ref.data(), Y_ref.size(), 1e-4, 1e-4);
        worst = std::max(worst, vr.max_abs_err);
        if (vr.nan_or_inf_count != 0 || vr.max_abs_err >= 1e-4) rep.ok = false;
    }
    auto t1 = std::chrono::steady_clock::now();
    rep.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.max_err = worst;
    rep.notes = "Odd M=7/1, N=37/13/29, K=195/131/256 (E4M3 block-128 GEMM+SwiGLU) via C ABI vs frozen FP64";
    return rep;
}

static int run_one(const std::string& name, CaseReport (*fn)()) {
    CaseReport r = fn();
    std::cout << "CASE_RESULT|" << name << "|" << (r.ok ? "PASS" : "FAIL")
              << "|" << std::fixed << std::setprecision(4) << r.ms
              << "|" << std::scientific << std::setprecision(3) << r.max_err
              << "|" << r.notes << "\n" << std::flush;
    return r.ok ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string target = (argc > 1) ? std::string(argv[1]) : "all";
    struct Entry { const char* id; CaseReport (*fn)(); };
    const Entry entries[] = {
        {"k01_v3_q8_matmul", test_k01_v3_q8_matmul},
        {"k02_v5_q8_q4_dp", test_k02_v5_q8_q4_dp},
        {"k03_v6_rope_flash_gqa", test_k03_v6_rope_flash_gqa},
        {"k04_v7_paged_q8_gqa", test_k04_v7_paged_q8_gqa},
        {"k05_v15_ternary_matmul", test_k05_v15_ternary_matmul},
        {"k06_v17_mamba2_decode", test_k06_v17_mamba2_decode},
        {"k07_v20_sparse24_q8", test_k07_v20_sparse24_q8},
        {"k08_v22_sampler", test_k08_v22_sampler},
        {"k09_v29_dit_heun", test_k09_v29_dit_heun},
        {"k10_v30_vla_control", test_k10_v30_vla_control},
        {"k11_v39_fp16_bf16", test_k11_v39_fp16_bf16},
        {"k12_v40_awq_int4_g128", test_k12_v40_awq_int4_g128},
        {"k13_v41_streaming_sink_attn", test_k13_v41_streaming_sink_attn},
        {"k14_v42_cabi_v4_smoke", test_k14_v42_cabi_v4_smoke},
        {"k15_v43_fp8_swiglu", test_k15_v43_fp8_swiglu},
        {"k16_v44_speculative_tree", test_k16_v44_speculative_tree},
        {"k17_v45_q2_g64", test_k17_v45_q2_g64},
        {"k18_v46_multilayer_e2e", test_k18_v46_multilayer_e2e},
        {"k19_v47_avx2_fft", test_k19_v47_avx2_fft},
        {"k20_v48_unified_serving", test_k20_v48_unified_serving},
        {"k21_v49_spmm_gnn", test_k21_v49_spmm_gnn},
        {"k22_v50_conv2d", test_k22_v50_conv2d},
        {"k23_v51_flash_cross_attn", test_k23_v51_flash_cross_attn},
        {"k24_v52_multimodal_vlm", test_k24_v52_multimodal_vlm},
        {"k25_v53_moe_grouped", test_k25_v53_moe_grouped},
        {"k26_v54_spec_tree_attn", test_k26_v54_spec_tree_attn},
        {"k27_v55_flash_decode_splitk", test_k27_v55_flash_decode_splitk},
        {"k28_v56_fused_rope_kv8", test_k28_v56_fused_rope_kv8},
        {"k29_v57_mamba2_ssd_chunk", test_k29_v57_mamba2_ssd_chunk},
        {"k30_v58_sparse24_int8_gemm", test_k30_v58_sparse24_int8_gemm},
        {"k31_v59_gla_chunk_attn", test_k31_v59_gla_chunk_attn},
        {"k32_v60_paged_kv4_decode", test_k32_v60_paged_kv4_decode},
        {"k33_v61_mla_compressed_kv", test_k33_v61_mla_compressed_kv},
        {"k34_v62_fp8_e4m3_swiglu", test_k34_v62_fp8_e4m3_swiglu},
    };

    bool matched = false;
    for (const auto& e : entries) {
        if (target == "all" || target == e.id) {
            matched = true;
            run_one(e.id, e.fn);
        }
    }
    if (!matched) {
        std::cerr << "Unknown case: " << target << "\n";
        return 2;
    }
    return 0;
}
'''


def count_sanitizer_issues(output: str) -> tuple[int, int, int]:
    asan = len(re.findall(r"ERROR:\s*AddressSanitizer", output))
    ubsan = len(re.findall(r"runtime error:", output))
    leaks = len(re.findall(r"ERROR:\s*LeakSanitizer", output))
    return asan, ubsan, leaks


def parse_case_lines(stdout: str) -> dict[str, dict[str, Any]]:
    parsed: dict[str, dict[str, Any]] = {}
    for line in stdout.splitlines():
        if not line.startswith("CASE_RESULT|"):
            continue
        parts = line.split("|", 5)
        if len(parts) != 6:
            continue
        _, cid, status, ms_s, err_s, notes = parts
        parsed[cid] = {
            "numeric_passed": status == "PASS",
            "median_ms": float(ms_s),
            "max_abs_err": float(err_s),
            "notes": notes,
        }
    return parsed


def get_gpp_version() -> str:
    res = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False)
    return res.stdout.splitlines()[0].strip() if res.stdout else "unknown"


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CPP_PATH.write_text(CPP_SOURCE, encoding="utf-8")

    compile_cmd = [
        "g++",
        *COMPILE_FLAGS,
        f"-I{REPO_ROOT}",
        str(CPP_PATH),
        str(REPO_ROOT / "src" / "northstar_c_api.cpp"),
        "-o",
        str(BIN_PATH),
    ]
    t_comp0 = time.monotonic()
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    compile_ms = (time.monotonic() - t_comp0) * 1000.0
    if comp.returncode != 0:
        sys.stderr.write("Compilation failed:\n" + comp.stderr + "\n")
        return comp.returncode

    env = os.environ.copy()
    env.update(RUN_ENV_OVERRIDES)

    t_run0 = time.monotonic()
    combined = subprocess.run([str(BIN_PATH), "all"], capture_output=True, text=True, env=env, check=False)
    total_runtime_ms = (time.monotonic() - t_run0) * 1000.0

    combined_text = combined.stdout + "\n" + combined.stderr
    comb_asan, comb_ubsan, comb_leaks = count_sanitizer_issues(combined_text)
    parsed = parse_case_lines(combined.stdout)

    results: list[dict[str, Any]] = []
    total_asan = comb_asan
    total_ubsan = comb_ubsan
    total_leaks = comb_leaks

    if combined.returncode == 0 and comb_asan == 0 and comb_ubsan == 0 and comb_leaks == 0 and len(parsed) == len(KERNEL_CASES):
        for cid, kernel_name, shape in KERNEL_CASES:
            info = parsed[cid]
            num_ok = bool(info["numeric_passed"])
            results.append(
                {
                    "id": cid,
                    "kernel": kernel_name,
                    "shape": shape,
                    "median_ms": round(info["median_ms"], 4),
                    "max_abs_err": info["max_abs_err"],
                    "asan_errors": 0,
                    "ubsan_errors": 0,
                    "memory_leaks": 0,
                    "sanitizer_passed": True,
                    "numeric_passed": num_ok,
                    "passed": num_ok,
                    "notes": f"0 ASan, 0 UBSan, 0 leaks | {info['notes']}",
                }
            )
    else:
        # Isolate each kernel individually to report exact per-kernel sanitizer status honestly.
        total_asan = 0
        total_ubsan = 0
        total_leaks = 0
        for cid, kernel_name, shape in KERNEL_CASES:
            sub = subprocess.run([str(BIN_PATH), cid], capture_output=True, text=True, env=env, check=False)
            sub_text = sub.stdout + "\n" + sub.stderr
            a_err, u_err, l_err = count_sanitizer_issues(sub_text)
            total_asan += a_err
            total_ubsan += u_err
            total_leaks += l_err
            sub_parsed = parse_case_lines(sub.stdout).get(cid)
            san_ok = sub.returncode == 0 and a_err == 0 and u_err == 0 and l_err == 0
            num_ok = bool(sub_parsed and sub_parsed["numeric_passed"])
            passed = san_ok and num_ok
            diag_snippet = ""
            if not san_ok:
                err_lines = [ln.strip() for ln in sub.stderr.splitlines() if ln.strip()]
                diag_snippet = " | ".join(err_lines[:4])
            notes = (
                f"{a_err} ASan, {u_err} UBSan, {l_err} leaks | "
                + (sub_parsed["notes"] if sub_parsed else "aborted before completion")
                + (f" | {diag_snippet}" if diag_snippet else "")
            )
            results.append(
                {
                    "id": cid,
                    "kernel": kernel_name,
                    "shape": shape,
                    "median_ms": round(sub_parsed["median_ms"], 4) if sub_parsed else None,
                    "max_abs_err": sub_parsed["max_abs_err"] if sub_parsed else None,
                    "asan_errors": a_err,
                    "ubsan_errors": u_err,
                    "memory_leaks": l_err,
                    "exit_code": sub.returncode,
                    "sanitizer_passed": san_ok,
                    "numeric_passed": num_ok,
                    "passed": passed,
                    "notes": notes,
                }
            )

    sanitizer_passed_count = sum(1 for r in results if r["sanitizer_passed"])
    numeric_passed_count = sum(1 for r in results if r["numeric_passed"])
    kernels_passed = sum(1 for r in results if r["passed"])
    kernels_failed = len(results) - kernels_passed
    sanitizer_all_passed = (
        combined.returncode == 0
        and sanitizer_passed_count == len(results)
        and total_asan == 0
        and total_ubsan == 0
        and total_leaks == 0
    )
    numeric_all_passed = numeric_passed_count == len(results)

    report = {
        "schema_version": "1.0",
        "milestone": "v37",
        "title": "ASan+UBSan Edge-Case Sanitizer Audit (32 Flagship Kernels incl. v59 Chunked GLA & v60 Paged INT4 KV-Cache Decode)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "compiler": get_gpp_version(),
        },
        "compile_flags": " ".join(COMPILE_FLAGS),
        "compile_ms": round(compile_ms, 2),
        "env": RUN_ENV_OVERRIDES,
        "harness_source": str(CPP_PATH),
        "sanitizer_all_passed": sanitizer_all_passed,
        "numeric_all_passed": numeric_all_passed,
        "all_passed": sanitizer_all_passed and numeric_all_passed,
        "summary": {
            "kernels_audited": len(results),
            "sanitizer_passed": sanitizer_passed_count,
            "numeric_passed": numeric_passed_count,
            "kernels_passed": kernels_passed,
            "kernels_failed": kernels_failed,
            "combined_exit_code": combined.returncode,
            "asan_errors": total_asan,
            "ubsan_errors": total_ubsan,
            "memory_leaks": total_leaks,
            "total_runtime_ms": round(total_runtime_ms, 2),
        },
        "results": results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v37 ASan+UBSan Audit] Sanitizer={sanitizer_passed_count}/{len(results)} PASS | "
        f"Numeric={numeric_passed_count}/{len(results)} PASS | "
        f"exit={combined.returncode} | ASan={total_asan} UBSan={total_ubsan} Leaks={total_leaks} | "
        f"{total_runtime_ms:.1f} ms -> {OUT_JSON}"
    )
    for r in results:
        san_tag = "SAN:PASS" if r["sanitizer_passed"] else "SAN:FAIL"
        num_tag = "NUM:PASS" if r["numeric_passed"] else "NUM:FAIL"
        print(f"  [{san_tag} {num_tag}] {r['id']}: {r['kernel']} ({r['shape']}) -> {r['notes']}")

    return 0 if sanitizer_all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
