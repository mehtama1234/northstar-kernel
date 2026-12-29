# NorthStar-Kernel (`v20.0.0`) — Hardware-Verified AVX2+FMA+F16C AI Compute & Inference Engine

A self-contained, zero-dependency **C++20 / AVX2+FMA+F16C+OpenMP** kernel, compiler, spectral, graph, vision, training, multimodal, and serving engine spanning **`v0`–`v52`** (**53 verified kernels & subsystems**), built under a strict **"No Self-Grading" Verification Contract**:
- **SHA-256 Locked FP64 Oracles:** [`oracle/oracle_ref.hpp`](oracle/oracle_ref.hpp) and [`oracle/bench_harness.cpp`](oracle/bench_harness.cpp) are frozen in [`oracle/ORACLE.sha256`](oracle/ORACLE.sha256) with 6 adversarial unit tests ([`oracle/test_oracle.cpp`](oracle/test_oracle.cpp)) and 15+ domain-specific FP64 oracles.
- **Real Installed Baseline & Dual-Compiler Matrix:** Benchmarked on a 4-core Intel Xeon x86_64 (`AVX2`, `FMA`, `F16C`, `POPCNT`, 45 MiB L3) against system `libopenblas-dev 0.3.26` (`4T` vs `4T`) and verified across both **`g++ 13.3.0`** and **`clang++ 18.1.3`** (`55 GCC + 55 Clang` rows, `100%` pass), plus **24-kernel ASan+UBSan** odd-shape memory-safety audit (`24/24` PASS, `0` ASan / `0` UBSan / `0` leaks).
- **Tamper-Evident Silicon Receipt & Zero-CDN Dashboard:** Every artifact hash (`88/88` pinned SHA-256 artifacts) and benchmark result is sealed in [`results/silicon_receipt_x86_avx2.json`](results/silicon_receipt_x86_avx2.json) (`northstar_silicon_receipt.v20`) and rendered into the self-contained interactive dashboard [`site/index.html`](site/index.html) (`v0`–`v52`, zero external CDNs).

For the full subsystem technical deep dive, see **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## Verified 4-Thread Headline Benchmarks (`results/*.json`)

| Subsystem | Kernel / Track | Verified Metric (4T, x86_64 AVX2+FMA+F16C) | Compression / Efficiency | Source JSON |
| :--- | :--- | :--- | :--- | :--- |
| **Flash Cross-Attn (`v20.0.0`)** | `v51` AVX2+FMA+OMP Online-Softmax Cross-Attn | Up to **`56.11 GF/s`** (`VLM 128×576`, **`21.79×`** vs scalar), **`55.27 GF/s`** (`Whisper 64×1500 GQA`, **`20.04×`**), **`54.92 GF/s`** (`DiT 256×256`, **`19.30×`**), **`15.12×–21.79×`** across Whisper/VLM/DiT (MHA & GQA); **6/6** exact vs FP64 (`max_abs_err <= 1.04e-07 < 1e-5`) | Zero materialized score matrix: **`O(1)` tile (1 KB/thread)** -> **`1,024×–1,500×`** score RAM cut | [`v51_cross_attn_4t.json`](results/v51_cross_attn_4t.json) |
| **Multimodal VLM/VLA (`v20.0.0`)** | `v52` Unified E2E Pipeline (`v50+v51+v43+v22`) | **3/3 (100%) bit-exact greedy tokens** & exact logits vs FP64 (`max_abs_err <= 3.58e-07 < 1e-4`); **`3.20 ms`** decode (`q=1`, **`12.74×`**), **`4.45 ms`** prefill (`q=16`, **`21.25×`**), **`5.66 ms`** VLA action-chunk (`q=32`, **`26.87×`**) | `28×28×64→14×14×128` (`196` vis tok) + Flash Cross-Attn + FP8 SwiGLU/LM-Head (`D=512, V=16K`) + `v22` Sampler | [`v52_multimodal_4t.json`](results/v52_multimodal_4t.json) |
| **ASan+UBSan Audit (`v20.0.0`)** | `v37` 24-Kernel Odd-Shape Sanitizer | **24/24 PASS** (incl. `v51` odd `q=13,kv=71,H=6,KVH=2,HD=70` & `v52` compact odd E2E VLM): **`0` ASan, `0` UBSan, `0` leaks** | `24/24` odd-shape numerical PASS | [`leaderboard_v37_sanitizer_audit.json`](results/leaderboard_v37_sanitizer_audit.json) |
| **GNN Sparse SpMM (`v19.0.0`)** | `v49` AVX2+FMA+OMP CSR SpMM | Up to **`33.74×`** vs Dense OpenBLAS FP32 4T (`gnn_n2048_d128_s99`, **`21.10×`** @ `N=8192, D=256, 99%`) & **`5.89×`** vs scalar CSR; up to **`29.22 GF/s`** sparse (**`2,822.6 GF/s`** eff. dense); **6/6** exact vs FP64 (`max_abs_err <= 1.49e-07 < 1e-5`) | 4×/8×-unrolled FMA + NNZ-balanced 4T buckets + CSR `24–50×` RAM cut | [`v49_spmm_4t.json`](results/v49_spmm_4t.json) |
| **Direct Conv2D (`v19.0.0`)** | `v50` `im2col`-Free `3×3` DW + `1×1` PW + BN + ReLU6 | Up to **`44.89 GF/s`** (`56×56×64`, **`33.22×`** vs scalar), **`39.79 GF/s`** (`14×14×256`, **`31.18×`**), **`17.90×–33.22×`** across `56×56×64`, `28×28×128`, `14×14×256` (stride 1 & 2); **6/6** exact vs FP64 (`max_abs_err <= 2.98e-07 < 1e-5`) | Zero `im2col` + L1d row-buffer fusion (`7–14 KB/thread`, zero DRAM mid-tensor) | [`v50_conv2d_4t.json`](results/v50_conv2d_4t.json) |
| **Spectral FFT (`v18.0.0`)** | `v47` AVX2+FMA Stockham 1D & 2D FFT | Up to **`20.10 GF/s`** (`1D_N1024`, **`8.72×`** vs scalar), **`10.96 GF/s`** (`1D_N16384`, **`5.73×`**), **`9.12 GF/s`** (`1D_N65536`, **`5.06×`**), **`6.11 GF/s`** (`2D_256x256`, **`3.52×`**); exact FP64 DFT/FFT, Parseval `<= 8.78e-08 < 1e-6`, IFFT roundtrip `<= 5.36e-07 < 1e-5` | Split-complex SoA Radix-4/2 auto-sort (zero bit-reversal) + fused 4T AVX2 8×8 transpose | [`v47_fft_4t.json`](results/v47_fft_4t.json) |
| **Unified Serving (`v18.0.0`)** | `v48` Multi-Stream Continuous Batch (`v43+v41+v22`) | **416/416 (100%) bit-exact tokens** across `B=1,4,8 × 32 steps` vs sequential FP64 (`max_abs_err <= 4.87e-06 < 1e-4`); **`451.95 agg tok/s`** at `B=8` (**`2.91×`** vs `B=1` `155.29 tok/s`, `p50=17.64 ms`, `p99=20.53 ms`) | `D=1024, H=16, KVH=4, V=32K`; **`O(1)` KV (`136 KB/stream`)** + **`3.99×`** FP8 weights | [`v48_serving_4t.json`](results/v48_serving_4t.json) |
| **Ultra-Low-Bit Q2 (`v17.0.0`)** | `v45` 2-Bit Asymmetric Group-64 (`Q2_G64`) | **7/7** Llama-3-3B shapes beat OpenBLAS FP32 (up to **`132.92 GF/s`** prefill, **`4.14×`** decode vs FP32; **21/21** PASS `max_abs_err <= 2.62e-06 < 1e-4`) | **`12.80×`** weight compression (`20 B / 64 wt`, AVX2 4-entry `vpermps` LUT) | [`v45_q2_g64_4t.json`](results/v45_q2_g64_4t.json) |
| **4-Layer E2E LLM (`v17.0.0`)** | `v46` 4-Layer Llama-3 Transformer E2E | **32/32 (100%) bit-exact greedy tokens** & **4/4 layers** verified vs FP64 (`max_abs_err <= 2.21e-06 < 1e-4`); **`1108.11 tok/s`** prefill (`TTFT = 28.88 ms`, **`62.81×`**) & **`81.29 tok/s`** decode (`TPOT = 12.30 ms/tok`, **`9.15×`**) | `D=1024, H=16, KVH=4, FFN=2816, V=32K`; **`3.99×`** weights (`297 → 74.5 MB`) | [`v46_multilayer_e2e_4t.json`](results/v46_multilayer_e2e_4t.json) |
| **FP8 E4M3 & SwiGLU (`v16.0.0`)** | `v43` Per-Channel FP8 E4M3 + Fused SwiGLU | **7/7** Llama-3-3B GEMM shapes beat OpenBLAS FP32 (up to **`158.64 GF/s`** `prefill_32x8192`, **`1.69×`** decode, `max_abs_err <= 2.62e-06 < 1e-5`); **3/3** Fused FP8 SwiGLU beat OpenBLAS FP32 up to **`3.63×`** (`max_abs_err <= 1.67e-06 < 1e-4`) | **`4.00×`** weight compression (256-entry L1d LUT, zero intermediate gate/up buffers) | [`v43_fp8_swiglu_4t.json`](results/v43_fp8_swiglu_4t.json) |
| **Speculative Tree (`v16.0.0`)** | `v44` EAGLE/Medusa Tree-Mask Attn (`K=15`) | **128/128 (100%) bit-exact greedy equivalence** vs sequential M=1 AR; **`2.26×`** speedup (`105.57 tok/s`, `4.57 tok/step` high acceptance) & **`1.62×`** (`75.50 tok/s`, `2.84 tok/step` medium); `K=15, P=1024` tree-attn `max_abs_err = 3.35e-08` | Depth-4 (`K=15`) single-pass parallel verify + KV-hoisted `M_tree` GQA | [`v44_speculative_tree_4t.json`](results/v44_speculative_tree_4t.json) |
| **StreamingLLM (`v15.0.0`)** | `v41` Sink + Sliding-Window Ring GQA | **O(1) constant latency (`0.292–0.340 ms`, `S=4, W=512`)** from 4K to 128K: **`54.7×`** @ 16K, **`215.1×`** @ 64K, **`466.1×`** @ 128K vs full `v6` GQA (`max_abs_err <= 5.96e-08 < 1e-5`) | **`254.0×`** KV RAM cut at 128K (`1024 → 4.03 MB`; **`127.5×`** @ `W=1024`) | [`v41_streaming_attn_4t.json`](results/v41_streaming_attn_4t.json) |
| **C ABI v4.0 (`v15.0.0`)** | `v42` `libnorthstar_kernel.so` (`ABI v4`) | **22 exported C symbols** (`ns_fp16_matmul`, `ns_bf16_matmul`, `ns_awq_int4_g128_matmul`, `ns_streaming_sink_attn_step` + 100% v3 compat); `ctypes` E2E **`max_abs_err <= 1.01e-06`** vs pure-Python FP64 | Zero-dependency `ctypes` + C header [`src/northstar_c_api.h`](src/northstar_c_api.h) | [`v42_cabi_v4_e2e.json`](results/v42_cabi_v4_e2e.json) |
| **FP16 (F16C) & BF16 (`v14.0.0`)** | `v39` Native Hardware F16C + BF16 GEMM | **21/21** exact FP64 match (`max_abs_err <= 3.10e-06 < 1e-5`); up to **`10.09×`** decode speedup vs OpenBLAS FP32 (`87.83 GF/s` FP16 / `79.23 GF/s` BF16) | **`2.00×`** weight compression (IEEE FP16 + RNE BF16) | [`v39_fp16_bf16_4t.json`](results/v39_fp16_bf16_4t.json) |
| **AWQ / GPTQ INT4 (`v14.0.0`)** | `v40` Group-128 Asymmetric INT4 | Up to **`179.44 GF/s`** `prefill_64x3072` & **`10.18×`** decode vs OpenBLAS FP32 (`max_abs_err <= 3.10e-06 < 1e-4`) | **`7.70×`** weight compression (`66.5 B / 128 wt`) | [`v40_awq_int4_4t.json`](results/v40_awq_int4_4t.json) |
| **OCP MXFP4 & NSA (`v12.0.0`)** | `v35` DeepSeek NSA / `v36` MXFP4 E2M1 | **`14.45×`** NSA at 16K (`0.370 ms`, `100%` Top-16); **`172.26 GF/s`** MXFP4 (`7.32×` decode) | **`7.53×`** MXFP4 / **`9.14×`** NSA KV cut | [`leaderboard_v35_nsa_4t.json`](results/leaderboard_v35_nsa_4t.json) / [`leaderboard_v36_mxfp4_4t.json`](results/leaderboard_v36_mxfp4_4t.json) |
| **Quantized Linear** | `v5` L2-DP `Q8_0` / `Q4_0` | **7/7** train & held-out shapes beat OpenBLAS FP32 (`176.4 GF/s` prefill, **`6.49×`** decode) | `3.56×` (`Q8_0`) / `7.11×` (`Q4_0`) | [`leaderboard_v5_4t.json`](results/leaderboard_v5_4t.json) |
| **1.58-Bit Ternary** | `v15` BitNet (`TernaryBlock128`) | **`314.08 GF/s`** peak (`313.20 GF/s` held-out, GCC 13.3); up to **`27.89×`** vs OpenBLAS | **`14.22×`** weight compression | [`leaderboard_v28_compiler_matrix.json`](results/leaderboard_v28_compiler_matrix.json) / [`leaderboard_v15_ternary_4t.json`](results/leaderboard_v15_ternary_4t.json) |
| **2:4 Sparsity** | `v20` Sparse 2:4 `Q8_0` | **`208.00 GF/s`** held-out `prefill_64x3072`; up to **`6.42×`** decode vs OpenBLAS | **`4.57×`** weight compression | [`leaderboard_v20_sparse24_4t.json`](results/leaderboard_v20_sparse24_4t.json) |
| **Long-Context KV** | `v7` Paged `Q8_0` FlashAttn | **`2.305 ms`** at `16K` context (**`2.83×`** vs `v6` FP32 FlashAttn, `87.3 GF/s`) | **`3.56×`** KV RAM (`128 → 36 MB`) | [`leaderboard_v7_paged_kv_4t.json`](results/leaderboard_v7_paged_kv_4t.json) |
| **Latent Attention** | `v14` DeepSeek-V3 MLA | **`1.316 ms`** absorbed `Q8_0` at `4K` (**`2,779.7×`** vs unabsorbed FP32) | **`28.44×`** KV compression | [`leaderboard_v14_mla_4t.json`](results/leaderboard_v14_mla_4t.json) |
| **Linear-Time SSM** | `v17` Mamba-2 SSD | **`0.0067 ms`** decode (**`6.45×`**, `149,409.7 tok/s`) | **`256 KiB`** `O(1)` state (`256×` at `8K`) | [`leaderboard_v17_mamba2_4t.json`](results/leaderboard_v17_mamba2_4t.json) |
| **Sparse MoE** | `v9` Grouped `Q4_0` MoE (`E=8,k=2`) | **`54.76 ms`** at `M=64` (**`8.10×`** vs OpenBLAS FP32) | `3.03×` decode / `7.19×` `M=32` | [`leaderboard_v9_moe_4t.json`](results/leaderboard_v9_moe_4t.json) |
| **Speculative & Batch** | `v10` SpecDecode / `v12` CoW Sched | **`1.71×`** net speculative (`γ=8, α=0.95`); **`2.15×`** continuous batch (`4.24×` p50 TTFT) | **`70.15%`** KV RAM saved, `0` leaks | [`leaderboard_v10_speculative_4t.json`](results/leaderboard_v10_speculative_4t.json) / [`leaderboard_v12_scheduler_4t.json`](results/leaderboard_v12_scheduler_4t.json) |
| **Multi-Tenant & Sample** | `v18` S-LoRA / `v22` 128K Sampler | **`4.05%`** LoRA overhead (`M=32`, `4.76×` vs OpenBLAS); **`0.0609 ms`** 128K sample (**`250.79×`**) | `8` heterogeneous ranks; `100%` Top-K | [`leaderboard_v18_lora_4t.json`](results/leaderboard_v18_lora_4t.json) / [`leaderboard_v22_sampler_4t.json`](results/leaderboard_v22_sampler_4t.json) |
| **Distributed & Train** | `v21` TP=4 AllReduce / `v23` QLoRA | **`4.60×`** Butterfly AllReduce (`4 MiB`); **`8.38×`** fused AdamW (`38.5 GB/s`, **`-59.16%`** loss) | `0.16%–0.28%` TP=4 comm overhead | [`leaderboard_v21_tp_allreduce_4t.json`](results/leaderboard_v21_tp_allreduce_4t.json) / [`leaderboard_v23_qlora_4t.json`](results/leaderboard_v23_qlora_4t.json) |
| **Vision, Audio & RAG** | `v24` ViT / `v26` Whisper / `v27` RAG / `v38` E2E | **`11.45×`** ViT-B/16; **`2,431.2×` RTF** Whisper 30s; **`349.92×`** 100K RAG; **`7,956 tok/s`** E2E RAG+GGUF | **`32.0×`** RAG RAM, **`100%`** Recall@3/10 | [`leaderboard_v24_vit_4t.json`](results/leaderboard_v24_vit_4t.json) / [`leaderboard_v26_audio_4t.json`](results/leaderboard_v26_audio_4t.json) / [`leaderboard_v27_vecsearch_4t.json`](results/leaderboard_v27_vecsearch_4t.json) / [`leaderboard_v38_rag_gguf_e2e.json`](results/leaderboard_v38_rag_gguf_e2e.json) |
| **Runtime & Compilers** | `v11` GGUF / `v13` Tuner / `v16` IR / `v25` SSE | **`32/32`** exact GGUF (`1,737.9 tok/s` Q4); **`1.40×`** held-out tuner; **`1,498.2 tok/s`** SSE server | `41.2%` IR nodes / `66.3%` DRAM cut | [`leaderboard_v11_gguf_e2e.json`](results/leaderboard_v11_gguf_e2e.json) / [`leaderboard_v13_autotuner.json`](results/leaderboard_v13_autotuner.json) / [`leaderboard_v16_compiler.json`](results/leaderboard_v16_compiler.json) / [`leaderboard_server_e2e.json`](results/leaderboard_server_e2e.json) |

*`v20.0.0` reaches **53 verified kernels & subsystems (`v0`–`v52`)**, adding AVX2+FMA+OpenMP Online-Softmax Tiled Flash Cross-Attention (`v51`, up to `56.11 GF/s`, `15.12×–21.79×` vs scalar across Whisper/VLM/DiT, `O(1)` score-tile `1,024×–1,500×` RAM cut, `max_abs_err <= 1.04e-07 < 1e-5`), Unified End-to-End Multimodal VLM/VLA Pipeline (`v52`, chaining `v50` Vision Stem + `v51` Flash Cross-Attention + `v43` FP8 SwiGLU/LM-Head + `v22` Sampler, `3.20–5.66 ms` E2E on 4 cores, `12.74×–26.87×` vs FP64 ref, `3/3` bit-exact greedy tokens, `max_abs_err <= 3.58e-07 < 1e-4`), 24-kernel ASan+UBSan verification (`24/24` PASS), `88/88` pinned SHA-256 artifacts, and 12-gate CI across 49 JSON leaderboards.*

---

## Quickstart

### 1. Run All Verification Gates (One-Command CI)
Verifies SHA-256 oracle locks, adversarial unit tests, `libnorthstar_kernel.so` (C ABI v4.0, 22 symbols), `v42` ctypes E2E verification, Python CLI, live OpenAI SSE server, 4-pass graph compiler, `v39`–`v52` 4T benchmarks, 24-kernel ASan+UBSan audit, all 49 JSON leaderboards, the zero-CDN `v0–v52` dashboard, and the signed `v20.0.0` silicon receipt (`88/88` pinned SHA-256 artifacts):

```bash
./scripts/run_all_gates.sh
```

### 2. Unified Zero-Dependency Python CLI (`info` | `verify` | `bench`)
```bash
PYTHONPATH=python python3 -m northstar_kernel.cli info
PYTHONPATH=python python3 -m northstar_kernel.cli verify
PYTHONPATH=python python3 -m northstar_kernel.cli bench
```

### 3. Launch the Live OpenAI-Compatible HTTP/SSE Server
Exposes `GET /health`, `GET /v1/models`, `GET /v1/silicon-receipt`, `POST /v1/chat/completions` (JSON + SSE streaming), and `GET /metrics` (Prometheus):

```bash
PYTHONPATH=python python3 -m northstar_kernel.server --host 127.0.0.1 --port 8000
```

### 4. Interactive Dashboard & Documentation
- **Architecture Reference (`v0`–`v30`):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Zero-CDN Interactive Benchmark Dashboard:** [`site/index.html`](site/index.html) (rebuilt via `python3 scripts/build_dashboard.py`)
- **Early Kernel Evolution (`v0`–`v4`):** [`docs/EVOLUTION_LOG.md`](docs/EVOLUTION_LOG.md)
