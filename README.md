# NorthStar-Kernel (`v15.0.0`) — Hardware-Verified AVX2+FMA+F16C AI Compute & Inference Engine

A self-contained, zero-dependency **C++20 / AVX2+FMA+F16C+OpenMP** kernel, compiler, training, multimodal, and serving engine spanning **`v0`–`v42`**, built under a strict **"No Self-Grading" Verification Contract**:
- **SHA-256 Locked FP64 Oracles:** [`oracle/oracle_ref.hpp`](oracle/oracle_ref.hpp) and [`oracle/bench_harness.cpp`](oracle/bench_harness.cpp) are frozen in [`oracle/ORACLE.sha256`](oracle/ORACLE.sha256) with 6 adversarial unit tests ([`oracle/test_oracle.cpp`](oracle/test_oracle.cpp)) and 15+ domain-specific FP64 oracles.
- **Real Installed Baseline & Dual-Compiler Matrix:** Benchmarked on a 4-core Intel Xeon x86_64 (`AVX2`, `FMA`, `F16C`, `POPCNT`, 45 MiB L3) against system `libopenblas-dev 0.3.26` (`4T` vs `4T`) and verified across both **`g++ 13.3.0`** and **`clang++ 18.1.3`** (`55 GCC + 55 Clang` rows, `100%` pass), plus **14-kernel ASan+UBSan** odd-shape memory-safety audit (`14/14` PASS, `0` ASan / `0` UBSan / `0` leaks).
- **Tamper-Evident Silicon Receipt & Zero-CDN Dashboard:** Every artifact hash and benchmark result is sealed in [`results/silicon_receipt_x86_avx2.json`](results/silicon_receipt_x86_avx2.json) (`northstar_silicon_receipt.v15`) and rendered into the self-contained interactive dashboard [`site/index.html`](site/index.html) (`327` verified rows, `v0`–`v42`).

For the full subsystem technical deep dive, see **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## Verified 4-Thread Headline Benchmarks (`results/*.json`)

| Subsystem | Kernel / Track | Verified Metric (4T, x86_64 AVX2+FMA+F16C) | Compression / Efficiency | Source JSON |
| :--- | :--- | :--- | :--- | :--- |
| **StreamingLLM (`v15.0.0`)** | `v41` Sink + Sliding-Window Ring GQA | **O(1) constant latency (`0.292–0.340 ms`, `S=4, W=512`)** from 4K to 128K: **`54.7×`** @ 16K, **`215.1×`** @ 64K, **`466.1×`** @ 128K vs full `v6` GQA (`max_abs_err <= 5.96e-08 < 1e-5`) | **`254.0×`** KV RAM cut at 128K (`1024 → 4.03 MB`; **`127.5×`** @ `W=1024`) | [`v41_streaming_attn_4t.json`](results/v41_streaming_attn_4t.json) |
| **C ABI v4.0 (`v15.0.0`)** | `v42` `libnorthstar_kernel.so` (`ABI v4`) | **22 exported C symbols** (`ns_fp16_matmul`, `ns_bf16_matmul`, `ns_awq_int4_g128_matmul`, `ns_streaming_sink_attn_step` + 100% v3 compat); `ctypes` E2E **`max_abs_err <= 1.01e-06`** vs pure-Python FP64 | Zero-dependency `ctypes` + C header [`src/northstar_c_api.h`](src/northstar_c_api.h) | [`v42_cabi_v4_e2e.json`](results/v42_cabi_v4_e2e.json) |
| **ASan+UBSan Audit (`v15.0.0`)** | `v37` 14-Kernel Odd-Shape Sanitizer | **14/14 PASS** (incl. `v39`, `v40`, `v41` odd `D/W` wrap-around & `v42` C ABI v4.0 direct FFI): **`0` ASan, `0` UBSan, `0` leaks** | `14/14` odd-shape numerical PASS | [`leaderboard_v37_sanitizer_audit.json`](results/leaderboard_v37_sanitizer_audit.json) |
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

*`v15.0.0` adds O(1)-memory infinite-context StreamingLLM Sink-Token + Sliding-Window Ring-Buffer GQA Attention (`v41`), Unified C ABI v4.0 (`v42`, 22 exported symbols), 14-kernel ASan+UBSan verification, and 12-gate CI.*

---

## Quickstart

### 1. Run All Verification Gates (One-Command CI)
Verifies SHA-256 oracle locks, adversarial unit tests, `libnorthstar_kernel.so` (C ABI v4.0, 22 symbols), `v42` ctypes E2E verification, Python CLI, live OpenAI SSE server, 4-pass graph compiler, `v39`/`v40`/`v41` 4T benchmarks, 14-kernel ASan+UBSan audit, all 39 JSON leaderboards, the zero-CDN dashboard, and the signed silicon receipt:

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
