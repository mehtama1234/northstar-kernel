# NorthStar-Kernel Architecture Reference (`v0`–`v30`, Release `v10.0.0`)

NorthStar-Kernel is a self-contained, zero-dependency **C++20 / AVX2+FMA+OpenMP** AI compute, serving, training, and multimodal kernel library engineered under a strict **"No Self-Grading" Verification Contract**. Every kernel is verified against an independent **FP64 reference oracle** and benchmarked on real x86_64 silicon against system **OpenBLAS (`0.3.26+ds-1ubuntu0.1`, pthread)** at matched thread counts (`4T` vs `4T`).

> **Reference Silicon Profile (`results/silicon_receipt_x86_avx2.json`):**
> - **CPU:** Intel Xeon CPU @ 2.30 GHz (`x86_64`, 4 cores, 45 MiB L3 cache)
> - **ISA Extensions:** `AVX2`, `FMA`, `F16C`, `BMI1`, `BMI2`, `POPCNT`
> - **Compilers Verified:** `g++ 13.3.0` and `clang++ 18.1.3` (`-O3 -march=native -mavx2 -mfma -std=c++20 -fopenmp`)
> - **Baseline Library:** `libopenblas-dev 0.3.26+ds-1ubuntu0.1 (pthread)`
> - **Scope Honesty:** `measured_on_silicon: true`, `silicon_class: x86_64_avx2_fma_4core_cpu`, `gpu_measured: false`

---

## System Overview

```text
+---------------------------------------------------------------------------------------------------+
|                           NorthStar-Kernel v10.0.0 (v0 -> v30 Stack)                              |
+---------------------------------------------------------------------------------------------------+
|  Python Zero-Dep SDK / CLI (v25) | OpenAI HTTP+SSE Server (v25) | 4-Pass Graph Compiler (v16)     |
|  C ABI v3: libnorthstar_kernel.so (15 extern "C" symbols)       | Evo Auto-Tuner (v13)            |
+---------------------------------------------------------------------------------------------------+
|  1. Quantized Linear & Sparsity   |  2. Long-Context & Hybrid Seq  |  3. Serving & Speculative    |
|     v0-v5 Q8/Q4 L2-DP             |     v6 GQA FlashAttn + RoPE    |     v8 Fused QKV/SwiGLU      |
|     v15 BitNet 1.58-bit Ternary   |     v7 Paged Q8 KV-Cache       |     v9 Sparse MoE (E=8,k=2)  |
|     v20 2:4 Structured Sparsity   |     v14 DeepSeek-V3 MLA        |     v10 Speculative Decode   |
|                                   |     v17 Mamba-2 SSD O(1) State |     v12 Cont. Batch + CoW    |
|                                   |                                |     v18 Multi-Tenant LoRA    |
|                                   |                                |     v22 128K AVX2 Sampler    |
+-----------------------------------+--------------------------------+------------------------------+
|  4. Distributed & QLoRA Training  |  5. Multimodal, Diffusion & Physical AI                       |
|     v21 TP=4 Butterfly AllReduce  |     v24 ViT/SigLIP Vision Encoder   v26 Whisper 30s Audio     |
|     v23 QLoRA Backprop + AdamW    |     v27 100K RAG Vector Search      v29 DiT Flow-Matching*    |
|                                   |     v30 VLA 100Hz Control*                                    |
+-----------------------------------+---------------------------------------------------------------+
|  6. Verification & Silicon Receipt Contract (No Self-Grading)                                     |
|     SHA-256 Locked FP64 Oracles | Adversarial Tests | GCC vs Clang Matrix (v28) | Signed Receipt  |
+---------------------------------------------------------------------------------------------------+
```

*\*`v29` and `v30` are the v10.0.0 Diffusion & Physical AI architecture tracks; their verified metrics are populated upon passing their dedicated FP64 oracle gates.*

---

## 1. Core Quantized Linear & Sparsity Engines (`v0`–`v5`, `v15`, `v20`)

The linear-algebra foundation progresses from scalar fused dequantization (`v0`) through AVX2 register blocking (`v1`–`v2`), 4-thread OpenMP exact-activation kernels (`v3`), symmetric INT8 dot-product instructions (`v4`), L2-blocked `Q8_0`/`Q4_0` microkernels (`v5`), 1.58-bit ternary BitNet (`v15`), and 2:4 structured sparsity (`v20`).

### 1.1 `v0`–`v5` Quantized `Q8_0` and `Q4_0` Microkernels
- **Files:** `kernels/v0_scalar.hpp` → `kernels/v5_avx2_l2_dp.hpp`
- **Mechanics:**
  - `v3_avx2_omp` (Exact-Activation Mode): dequantizes `Q8_0` blocks in AVX2 registers and accumulates against FP32 activations (`NRMSE = 1.88e-7` on held-out shapes, tighter than OpenBLAS FP32's `3.5e-7`).
  - `v4_avx2_int8_dp`: introduces symmetric `Q8_0 × Q8_0` inner products via `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
  - `v5_avx2_l2_dp`: adds K-dimension L2 cache blocking (`Q8_0` and nibble-unpacked `Q4_0`), eliminating the `M=64` L2 thrashing regression caught in `v4` and beating pre-dequantized OpenBLAS FP32 on **7/7 train and held-out shapes** (`results/leaderboard_v5_4t.json`):
    - **Train Decode `4096×4096`:** OpenBLAS `1.425 ms` → `v5` Q8 **`0.335 ms`** (`100.1 GF/s`, **4.25×**) / `v5` Q4 **`0.287 ms`** (`117.1 GF/s`, **4.97×**).
    - **Train Decode `11008×4096`:** OpenBLAS `7.308 ms` → `v5` Q8 **`1.425 ms`** (`63.3 GF/s`, **5.13×**) / `v5` Q4 **`1.126 ms`** (`80.1 GF/s`, **6.49×**).
    - **Train Prefill `32×4096`:** OpenBLAS `8.546 ms` → `v5` Q8 **`7.159 ms`** (`150.0 GF/s`, **1.19×**) / `v5` Q4 **`6.088 ms`** (`176.4 GF/s`, **1.40×**).
    - **Held-Out Decode `3072×3072`:** OpenBLAS `0.719 ms` → `v5` Q8 **`0.220 ms`** (`85.8 GF/s`, **3.27×**) / `v5` Q4 **`0.165 ms`** (`114.2 GF/s`, **4.35×**).
    - **Held-Out Decode `8192×3072`:** OpenBLAS `2.243 ms` → `v5` Q8 **`0.565 ms`** (`89.0 GF/s`, **3.97×**) / `v5` Q4 **`0.512 ms`** (`98.4 GF/s`, **4.38×**).
    - **Held-Out Prefill `16×4096`:** OpenBLAS `6.068 ms` → `v5` Q8 **`4.234 ms`** (`126.8 GF/s`, **1.43×**) / `v5` Q4 **`3.277 ms`** (`163.8 GF/s`, **1.85×**).
    - **Held-Out Prefill `64×3072`:** OpenBLAS `10.274 ms` → `v5` Q8 **`8.015 ms`** (`150.7 GF/s`, **1.28×**) / `v5` Q4 **`6.968 ms`** (`173.3 GF/s`, **1.47×**).

### 1.2 `v15` BitNet b1.58 Ternary Engine (`{-1, 0, +1}`)
- **File:** `kernels/v15_bitnet_ternary.hpp` | **Oracle:** `oracle/oracle_ternary.hpp`
- **Format:** `TernaryBlock128` packs 128 ternary weights into **36 bytes** (4-byte FP32 block scale + 32 bytes of 2-bit packed trits), delivering **`14.22×` (`14.2222×`) weight compression** vs FP32 (`512 B → 36 B`).
- **Execution:** Replaces floating-point multiplications with AVX2 sign-masked integer add/subtract (`_mm256_sign_epi8` / int16 accumulation) over quantized activations.
- **Verified Silicon Results:**
  - **Dual-Compiler Peak (`results/leaderboard_v28_compiler_matrix.json`, 4T):** **`314.08 GF/s`** on `prefill_32x4096` (`3.4186 ms`, GCC 13.3) and **`313.20 GF/s`** on held-out `prefill_64x3072` (`3.8568 ms`, GCC 13.3); `146.75 GF/s` on `decode_11008x4096` (Clang 18.1).
  - **OpenBLAS Comparison (`results/leaderboard_v15_ternary_4t.json`, 4T):** Up to **`27.89×`** speedup on held-out `decode_3072x3072` (`0.2869 ms`) and **`13.49×`** on held-out `prefill_16x4096`, with `NRMSE ≈ 3.88e-3–4.09e-3` across all 7 shapes.

### 1.3 `v20` 2:4 Structured Sparsity (`Q8_0` Compressed)
- **File:** `kernels/v20_sparse_2to4_q8.hpp` | **Oracle:** `oracle/oracle_sparse24.hpp`
- **Format:** Enforces 50% fine-grained 2:4 sparsity (exactly 2 non-zeros per 4 weights) with packed 4-bit index metadata + `Q8_0` values, yielding **`4.57×` (`4.5714×`) compression** vs dense FP32 (`172.0 MB → 37.625 MB` for `11008×4096`).
- **Verified Silicon Results (`results/leaderboard_v20_sparse24_4t.json`, 4T):**
  - Peak compute throughput: **`208.00 GF/s`** on held-out `prefill_64x3072` (`5.8074 ms`), `183.96 GF/s` on held-out `prefill_16x4096` (`2.9185 ms`, **2.16×** vs OpenBLAS FP32), and `179.51 GF/s` on `prefill_32x4096` (`5.9814 ms`, **2.57×**).
  - Decode speedups: **`6.42×`** on `decode_11008x4096` (`1.1234 ms`, `80.27 GF/s`) and **`4.56×`** on held-out `decode_8192x3072` (`0.4583 ms`, `109.83 GF/s`), with `NRMSE = 3.64e-3–3.83e-3`.

---

## 2. Long-Context & Hybrid Sequence Engines (`v6`, `v7`, `v14`, `v17`)

Memory bandwidth of the KV cache dominates long-context decoding. NorthStar-Kernel provides four complementary sequence engines spanning standard GQA, paged quantized KV, latent-compressed MLA, and `O(1)`-state linear-time SSMs.

### 2.1 `v6` GQA FlashAttention + Fused RoPE
- **File:** `kernels/v6_flash_attn_rope.hpp` | **Oracle:** `oracle/oracle_attn.hpp`
- **Design:** Online-softmax tiled FlashAttention (`Bc=64`, Llama-3-3B geometry `24H / 8KV / 128D`, `rope_theta=500000`) with zero `O(N²)` score matrix materialization (reducing scratch memory from `1,572,864 B` to `4,096 B` at `q128/kv128`).
- **Verified Results (`results/leaderboard_attn_4t.json`, 4T):**
  - **RoPE:** Up to **`54.32×`** speedup on held-out `rope_prefill_s128_p0` (`0.0751 ms`, `max_abs_err = 1.192e-7`).
  - **FlashAttention:** **`11.96×`** at `decode_q1_kv512` (`0.0838 ms`, `75.11 GF/s`), **`9.95×`** at held-out `prefill_q128_kv128` (`1.0229 ms`, **`99.18 GF/s`**), `max_abs_err ≤ 1.192e-7`.

### 2.2 `v7` Paged `Q8_0` KV-Cache FlashAttention
- **File:** `kernels/v7_paged_q8_kv_attn.hpp`
- **Design:** Block-table indirection over non-contiguous `PAGE_SIZE=16` shuffled physical pages storing `Q8_0`-quantized K/V vectors (`512 B → 144 B` per KV vector = **`3.56×` KV RAM compression**).
- **Verified Results (`results/leaderboard_v7_paged_kv_4t.json`, 4T, vs `v6` FP32 FlashAttention):**
  - `kv_len = 1024`: `0.3223 ms → 0.1922 ms` (**`1.68×`**), `8.0 → 2.25 MB`.
  - `kv_len = 4096`: `1.7058 ms → 0.8369 ms` (**`2.04×`**), `32.0 → 9.00 MB`.
  - `kv_len = 8192`: `3.9550 ms → 1.7052 ms` (**`2.32×`**), `64.0 → 18.0 MB`.
  - `kv_len = 16384`: `6.5259 ms →` **`2.3053 ms`** (`87.3 GF/s`, **`2.83×`**), `128.0 → 36.0 MB`, `NRMSE = 4.23e-3`.

### 2.3 `v14` DeepSeek-V3 Multi-Head Latent Attention (MLA) with Matrix Absorption
- **File:** `kernels/v14_deepseek_mla.hpp` | **Oracle:** `oracle/oracle_mla.hpp`
- **Design:** Caches only the compressed low-rank latent vector `c_KV` (`d_latent=512` vs `16H × 128D` full K+V) and algebraically absorbs `W_UK` into `Q` and `W_UV` into output projection, avoiding KV decompression at decode time. Supports both FP32 (`2,048 B/tok`, `8.0×`) and `Q8_0` (`576 B/tok`, **`28.44×` KV compression** vs `16,384 B/tok` MHA FP32).
- **Verified Results (`results/leaderboard_v14_mla_4t.json`, 4T):**
  - `kv = 1024`: Unabsorbed `794.77 ms` → Absorbed FP32 `0.5197 ms` (`1,529.36×`) / Absorbed `Q8_0` **`0.6243 ms`** (`1,273.06×`, `0.562 MB` vs `16.0 MB`).
  - `kv = 4096`: Unabsorbed `3,658.76 ms` → Absorbed `Q8_0` **`1.3163 ms`** (**`2,779.65×`** vs unabsorbed, `1.24×` vs absorbed FP32, `2.25 MB` vs `64.0 MB`, `NRMSE = 6.59e-3`).
  - `kv = 8192`: Unabsorbed `8,023.59 ms` → Absorbed `Q8_0` **`4.6656 ms`** (`1,719.74×`, `NRMSE < 0.01`).

### 2.4 `v17` Mamba-2 State-Space Dual (SSD) Engine
- **File:** `kernels/v17_mamba2_ssd.hpp` | **Oracle:** `oracle/oracle_mamba2.hpp`
- **Design:** Implements both chunked parallel prefill (`chunk_size=64`) and `O(1)` recurrent decode (`16 heads × 64 head_dim × 64 state_dim`), holding a **constant `256 KiB` (`262,144 B`) recurrent state** regardless of sequence length (`256×` smaller than `65,536 KiB` FP32 MHA KV-cache at `L=8192`).
- **Verified Results (`results/leaderboard_v17_mamba2_4t.json`, 4T):**
  - `decode_step_l1`: **`0.0067 ms`** (**`6.45×`** vs scalar, **`149,409.7 tok/s`**, `max_abs_err = 1.192e-7`, `NRMSE = 3.00e-7`).
  - `prefill_l512`: `2.7745 ms` (`5.13×`), `prefill_l2048`: `11.7423 ms` (`4.93×`), `prefill_l8192`: `40.9704 ms` (`6.05×`, `256×` state compression).

---

## 3. Serving, Scheduling & Speculative Inference (`v8`, `v9`, `v10`, `v12`, `v18`, `v22`)

### 3.1 `v8` Fused Transformer Layer (`RMSNorm→Q8` + `QKV` + `Gate/Up/SwiGLU`)
- **File:** `kernels/v8_fused_qkv_ffn.hpp` | **Benchmark:** `results/leaderboard_v8_fused_layer_4t.json`, `results/silicon_receipt_x86_avx2.json`
- **Design:** Fuses RMSNorm with on-the-fly `Q8_0` activation quantization, merges `Q/K/V` projections, and fuses `Gate + Up + SwiGLU` — eliminating `12.5 MB` of FP32 intermediate buffers at `M=64`, 3 redundant quantizations, and 6 OpenMP synchronization barriers per Llama-3-3B layer.
- **Verified Layer Speedup (Llama-3-3B `D=3072, FFN=8192, 24H/8KV/128D`, 4T):**
  - Decode `M=1, kv=1024`: OpenBLAS FP32 `31.85 ms` → `v8` Fused `Q4_0` **`3.371 ms`** (`9.45×`) / `v5+v6` `Q4_0` `3.226 ms` (`9.87×`); receipt E2E layer (`silicon_receipt_x86_avx2.json`) records `32.285 ms → 3.963 ms` (`Q8_0`, **8.15×**, `9.01 tok/s` projected 28L).
  - Prefill `M=32`: `78.736 ms → 42.453 ms` (`v8` `Q4_0`), `M=64`: `109.419 ms → 76.472 ms` (`v8` `Q4_0`).

### 3.2 `v9` Sparse Mixture-of-Experts (`E=8, top_k=2`)
- **File:** `kernels/v9_moe_grouped_q4_q8.hpp` | **Oracle:** `oracle/oracle_moe.hpp`
- **Design:** Token-to-expert routing with grouped `Q4_0` expert GEMM batching (`D=2048, FFN_e=5632`, Mixtral/Qwen-MoE geometry).
- **Verified Results (`results/leaderboard_v9_moe_4t.json`, 4T):**
  - `decode_m1_e8_k2`: `7.708 ms → 2.544 ms` (**`3.03×`**, `393.1 tok/s`).
  - `prefill_m32_e8_k2`: `226.661 ms → 31.546 ms` (**`7.19×`**).
  - `prefill_m64_e8_k2`: `443.618 ms →` **`54.761 ms`** (**`8.10×`** vs OpenBLAS FP32).

### 3.3 `v10` Speculative Decoding Engine
- **File:** `kernels/v10_speculative_engine.hpp`
- **Design:** Implements **Leviathan et al. (2023)** exact rejection + residual sampling over a 4-layer `Q4_0` target verifier with causal tree/batch verification (`gamma ∈ {4, 8}`) and a 10% draft-overhead budget.
- **Verified Results (`results/leaderboard_v10_speculative_4t.json`, 4T):**
  - **Lossless Correctness:** `64/64` exact greedy token agreement (`temp=0`) for both `gamma=4` and `gamma=8`; probabilistic 10,000-draw chi-square test passes (`χ² = 31.136 < 37.697` critical `p=0.01`, empirical `α = 0.7104` vs theoretical `0.71312`); causal 4L batch vs sequential `NRMSE = 9.9e-5`.
  - **Net Speedup (including 10% draft budget):** **`1.71×`** (`1.711×`) net wall-clock speedup (**`1.88×`** raw verify) at `gamma=8, α=0.95` (`7.395` expected verified tokens/step, `16.79 tok/s` projected 28L); **`1.55×`** net at `gamma=4, α=0.95`.

### 3.4 `v12` Continuous Batching + Copy-on-Write (CoW) Shared-Prefix Scheduler
- **File:** `kernels/v12_continuous_batch_scheduler.hpp`
- **Design:** Iteration-level request admission/eviction over paged `Q8_0` KV-cache (`16` requests, `max_batch=4`, `512`-token shared system prefix = `32` CoW physical pages).
- **Verified Results (`results/leaderboard_v12_scheduler_4t.json`, 4T):**
  - **Throughput & Makespan:** Static `1,339.62 ms` (`233.65 tok/s`, `407` wasted pad tokens) → Continuous **`623.18 ms`** (`502.26 tok/s`, **`0` wasted pad tokens**) = **`2.15×`** makespan & throughput speedup.
  - **Latency:** p50 TTFT `447.54 ms → 105.65 ms` (**`4.24×`**); p95 TTFT `886.52 ms → 267.39 ms` (**`3.32×`**).
  - **Memory & Isolation:** Peak KV RAM drops `4.711 MB → 1.406 MB` per layer (`131.91 → 39.38 MB` for 28L, **`70.15%` KV RAM saved**, `94` physical pages saved, `0` leaked pages); `16/16` exact greedy token match vs solo execution (`max_abs_err = 8.941e-8`).

### 3.5 `v18` Multi-Tenant Punica / S-LoRA Adapter Serving
- **File:** `kernels/v18_multitenant_lora.hpp` | **Oracle:** `oracle/oracle_lora.hpp`
- **Design:** Shares a single frozen `Q4_0` base weight matrix (`5.625 MB` vs `36.0 MB` FP32 for `3072×3072`) across 8 concurrent tenant adapters with heterogeneous ranks `[8, 16, 32, 8, 16, 32, 16, 32]` (`3.75 MB` total FP32 adapters), fusing the per-request low-rank `B(Ax)` delta onto the base GEMM output.
- **Verified Results (`results/leaderboard_v18_lora_4t.json`, 4T):**
  - `M=16`: **`2.004 ms`** (**`7.96×`** vs per-request OpenBLAS FP32, `5.98%` LoRA overhead).
  - `M=32`: **`4.866 ms`** (**`4.76×`** vs OpenBLAS FP32, **`4.05%`** LoRA overhead).
  - `M=64`: **`7.454 ms`** (**`6.79×`** vs OpenBLAS FP32, `4.81%` LoRA overhead).

### 3.6 `v22` 128K-Vocabulary AVX2 Fused Logit Sampler
- **File:** `kernels/v22_avx2_sampler.hpp` | **Oracle:** `oracle/oracle_sampler.hpp`
- **Design:** Parallel AVX2+OpenMP fused repetition-penalty, temperature scaling, Top-K heap selection, and Top-P (nucleus) softmax sampling without full-vocabulary `O(V log V)` sorting.
- **Verified Results (`results/leaderboard_v22_sampler_4t.json`, 4T):**
  - **Llama-3 128K (`V=128,256, top_k=50, top_p=0.9`):** Naive sort `15.263 ms` → `v22` **`0.0609 ms`** (**`250.79×` speedup**, `16,431.3 tok/s`, `100.0%` Top-K ID agreement, `max_abs_err = 2.427e-8`).
  - **Mistral 32K (`V=32,000`):** `3.396 ms → 0.0486 ms` (**`69.82×`**, `20,560.9 tok/s`).

---

## 4. Distributed Collectives & Quantized Training (`v21`, `v23`)

### 4.1 `v21` Tensor-Parallel (`TP=4`) FFN & AVX2 Ring / Butterfly AllReduce
- **File:** `kernels/v21_tensor_parallel_ring.hpp` | **Oracle:** `oracle/oracle_tp.hpp`
- **Design:** Megatron-LM column/row-parallel FFN (`D=3072, FFN=8192, FFN_local=2048` across 4 shards) paired with cache-aware AVX2 Ring and Recursive-Doubling Butterfly AllReduce collectives.
- **Verified Results (`results/leaderboard_v21_tp_allreduce_4t.json`, 4T):**
  - **AllReduce (`4 MiB` prefill payload):** Naive gather+bcast `4.257 ms` (`1.478 GB/s`) → Ring `1.445 ms` (`2.95×`) → **Butterfly `0.925 ms` (`4.60×` speedup, `6.798 GB/s` bus bandwidth, `NRMSE = 3.2e-8`)**.
  - **AllReduce (`512 KiB` mid payload):** Butterfly `0.1055 ms` (`1.78×`, `7.455 GB/s`).
  - **TP=4 FFN Communication Overhead:** Only **`0.20%`–`0.28%`** at decode `M=1` (`3.941 ms` `Q4_0` fast / `5.421 ms` `Q8_0` exact) and **`0.16%`–`0.23%`** at prefill `M=32` (`35.381 ms` `Q4_0`, `136.57 GF/s`).

### 4.2 `v23` QLoRA Backpropagation & Single-Pass Fused AdamW
- **File:** `kernels/v23_qlora_backprop_adamw.hpp` | **Oracle:** `oracle/oracle_qlora_train.hpp`
- **Design:** Executes frozen `Q4_0` base forward, zero-`dY` fused LoRA gradient accumulation (`dA`, `dB`), and a single-pass AVX2+OpenMP fused AdamW optimizer step (reading/writing `p, m, v, g` once instead of 4 unfused passes).
- **Verified Results (`results/leaderboard_v23_qlora_4t.json`, 4T):**
  - **Fused AdamW (`16,777,216` params):** Unfused 4-pass scalar `102.142 ms` (`4.60 GB/s`) → `v23` **`12.196 ms`** (**`8.375×` speedup**, **`38.517 GB/s`** effective bandwidth, `max_abs_err_p = 2.384e-7`).
  - **QLoRA Step (`1024×1024, r=16, M=32`):** **`0.6785 ms`** (`106.63 GF/s`, **`1.74×`** vs unfused OpenBLAS, `1.16×` vs pre-dequantized OpenBLAS).
  - **10-Step Convergence Gate:** Strictly decreasing MSE loss from `0.21683 → 0.088554` (**`-59.16%` loss reduction**, zero NaN/Inf).

---

## 5. Multimodal Vision, Speech, Diffusion & Physical AI (`v24`, `v26`, `v27`, `v29`, `v30`)

### 5.1 `v24` Vision Transformer (ViT / SigLIP) Encoder Pipeline
- **File:** `kernels/v24_vit_vision_encoder.hpp` | **Oracle:** `oracle/oracle_vit.hpp`
- **Design:** End-to-end AVX2+FMA image patch embedding, LayerNorm, bidirectional MHSA, and GELU MLP blocks for `ViT-B/16@224` (`196` patches, `D=768, 12H`) and `ViT-L/16@384` (`576` patches, `D=1024`).
- **Verified Results (`results/leaderboard_v24_vit_4t.json`, 4T):**
  - **`ViT-B/16@224`:** 4-stage core `110.73 ms →` **`9.67 ms`** (**`11.45×` speedup**); E2E block `223.99 ms → 97.80 ms` (`2.29×`, `10.23 img/s`, `NRMSE = 3.317e-7`).
  - **`ViT-L/16@384`:** 4-stage core `413.78 ms → 40.53 ms` (**`10.21×`**); E2E block `501.25 ms → 183.44 ms` (`2.73×`, `5.45 img/s`, `NRMSE = 3.30e-7`).

### 5.2 `v26` Whisper 30-Second Speech AI Front-End Pipeline
- **File:** `kernels/v26_whisper_audio.hpp` | **Oracle:** `oracle/oracle_audio.hpp`
- **Design:** Full 30-second (`480,000` samples @ 16 kHz) Hann-windowed 512-pt FFT Log-Mel Spectrogram (`3,000` frames × `80` mels) + 2-stage Conv1D+GELU stem (`80→384`, `384→384` stride-2 → `1,500` audio tokens).
- **Verified Results (`results/leaderboard_v26_audio_4t.json`, 4T):**
  - `log_mel_30s`: `136.57 ms → 0.6608 ms` (**`206.66×`**).
  - `conv1d_stem1` (`80→384`): `453.62 ms → 5.527 ms` (`82.07×`).
  - `conv1d_stem2` (`384→384, s=2`): `1,108.81 ms → 8.302 ms` (`133.55×`).
  - **Full 30s Front-End Total:** `1,886.99 ms →` **`12.3396 ms`** (**`152.92×` speedup**, **`2,431.2×` Real-Time Factor** vs `15.9×` scalar, `NRMSE = 7.638e-7`).

### 5.3 `v27` 100K-Document Dense RAG Vector Search Engine
- **File:** `kernels/v27_avx2_vecsearch.hpp` | **Oracle:** `oracle/oracle_vecsearch.hpp`
- **Design:** Three-tier AVX2+OpenMP vector search over `100,000 × 768-dim` normalized embeddings (`top_k=10`): FP32 AVX2+FMA, Int8 `maddubs`, and 1-bit Binary `XOR + POPCNT` coarse scan followed by exact FP32 Top-200 rescore.
- **Verified Results (`results/leaderboard_v27_vecsearch_4t.json`, 4T):**
  - `naive_scalar_fp32` (1T): `128.44 ms` (`7.79 QPS`, `307.2 MB`, `100%` Recall@10).
  - `vecsearch_fp32_avx2_omp` (4T): `23.59 ms` (`42.39 QPS`, `5.44×`, `100%` Recall@10).
  - `vecsearch_int8_avx2_omp` (4T): `6.31 ms` (`158.52 QPS`, `20.36×`, `76.8 MB` / `4.0×` RAM, `97.0%` Recall@10).
  - **`vecsearch_binary_rescore_avx2_omp` (4T):** **`0.367 ms`** (**`2,724.44 QPS`**, **`349.92×` speedup**, `9.6 MB` / **`32.0×` RAM compression**, **`100.0%` Recall@10**, `max_abs_err = 6.009e-8`).

### 5.4 `v29` Diffusion Transformer (DiT) Flow-Matching & `v30` VLA 100 Hz Physical AI Control (`v10.0.0` Tracks)
- **`v29` DiT Flow-Matching (Adaptive LayerNorm-Zero + Rectified Flow ODE):** Extends the `v24` patchify/bidirectional-attention stack with AdaLN-Zero timestep/class conditioning (`scale`, `shift`, `gate` modulation) and Euler/Heun rectified-flow denoising steps for latent image/video synthesis.
- **`v30` Vision-Language-Action (VLA) 100 Hz Control Loop:** Couples `v24` visual patch encoding, `v5`/`v15` quantized policy projection, and deterministic low-latency action-chunk decoding targeting a `< 10 ms` (100 Hz) closed-loop robotics control budget on edge CPUs.
- **Verification Policy:** Both `v29` and `v30` follow the identical FP64 oracle and JSON leaderboard contract; their silicon measurements are recorded in `results/leaderboard_v29_*.json`, `results/leaderboard_v30_*.json`, and the signed `v10.0.0` silicon receipt once their respective oracle gates complete.

---

## 6. Compilers, Auto-Tuning & Runtime (`v11`, `v13`, `v16`, `v25`, `v28`)

### 6.1 `v11` GGUF v3 Binary Loader & End-to-End Llama Runtime
- **Files:** `src/gguf_format.hpp`, `src/tiny_llama_runtime.hpp` | **Results:** `results/leaderboard_v11_gguf_e2e.json`
- **Design:** Zero-dependency GGUF v3 binary serializer/loader (`magic 0x46554747`, 32-byte alignment, 14 KV metadata entries, 21 tensors, byte-level 256-token vocabulary) driving a 2-layer Llama runtime (`D=512, FFN=1024, 8H/4KV/64D`).
- **Verified Results (4T):** **`32/32` exact greedy token match** against FP64 reference in both modes:
  - `avx2_q8_exact`: `5.99 MB` file, `1,792.79 tok/s` prefill, `1,260.32 tok/s` decode (`logit_nrmse = 1.58e-7`).
  - `avx2_q4_fast`: `3.57 MB` file (`1.68×` smaller), `4,167.59 tok/s` prefill, **`1,737.94 tok/s`** decode (`1.38×` faster decode, `logit_nrmse = 7.43e-3`).

### 6.2 `v13` Evolutionary `Q4_0` Microkernel Auto-Tuner
- **File:** `scripts/evo_autotuner.py` | **Results:** `results/leaderboard_v13_autotuner.json`
- **Design:** Searches `{BK_TILE ∈ [16,32,64,128], BN_TILE ∈ [8,16,32], PREFETCH_DIST ∈ [0,2,4,8], OMP_CHUNK ∈ [1,2,4]}` across 3 generations (15 candidates compiled, 15/15 verified against `oracle/oracle_q4.hpp` at `NRMSE < 0.005`, `65.14 s` wall time).
- **Winning Schedule:** `bk128_bn32_pf8_ch1` (`BK=128, BN=32, PF=8, CHUNK=1`) improves default baseline from `59.20 → 105.08 GF/s` train (**`1.77×`**) and `77.33 → 108.57 GF/s` held-out (**`1.40×`** / `1.404×`), passing the zero-forgetting held-out gate.

### 6.3 `v16` 4-Pass Declarative Graph Fusion Compiler
- **File:** `python/northstar_kernel/compiler.py` | **Results:** `results/leaderboard_v16_compiler.json`
- **Design:** Pure-Python IR and 4-pass lowering pipeline (pattern matching, vertical RMSNorm+SwiGLU fusion, dead-buffer elimination, and `v13` champion schedule binding) executing directly on `libnorthstar_kernel.so`.
- **Verified Results:**
  - **Transformer Block:** Reduces `17 → 10` IR nodes (**`41.18%`** node reduction); `exact_q8` cosine similarity `0.9999916` (`M=1`) / `0.9999957` (`M=16`); `fast_q4` achieves `501.45×` (`M=1`) / `242.50×` (`M=16`) speedup vs unfused Python reference.
  - **RMSNorm + SwiGLU Subgraph (`M=16, D=512`):** Reduces `5 → 1` node, cuts DRAM traffic `395,264 B → 133,120 B` (**`66.32%` DRAM saved**), `max_abs_err = 1.192e-7`, `cosine_sim = 1.0`.

### 6.4 `v25` C ABI v3 (`15` Symbols), Python CLI & Live OpenAI HTTP/SSE Server
- **Files:** `src/northstar_c_api.cpp`, `python/northstar_kernel/__init__.py`, `python/northstar_kernel/cli.py`, `python/northstar_kernel/server.py`
- **15 Exported `extern "C"` Symbols (`libnorthstar_kernel.so`):**
  `ns_version`, `ns_abi_version`, `ns_num_threads`, `ns_quantize_q8_0`, `ns_quantize_q4_0`, `ns_q8_matmul_exact`, `ns_q8_matmul_fast`, `ns_q4_matmul_fast`, `ns_rmsnorm_swiglu`, `ns_rope_inplace`, `ns_flash_gqa_attn`, `ns_pack_ternary128`, `ns_bitnet_ternary_matmul`, `ns_mamba2_step_decode`, `ns_avx2_topk_topp_sample`.
- **Live OpenAI Server (`results/leaderboard_server_e2e.json`):** Zero-dependency `http.server` exposing `GET /health`, `GET /v1/models`, `GET /v1/silicon-receipt` (live-verifying all `42/42` pinned SHA-256 artifacts), `POST /v1/chat/completions` (JSON + SSE streaming), and `GET /metrics` (Prometheus). Verified across 5×16-token SSE streams at **`1,498.2 tok/s`** mean (`1,778.42 tok/s` peak, `2.07 ms` median E2E TTFT, `0.53 ms` median ITL).

### 6.5 `v28` Dual-Compiler Matrix (GCC 13.3 vs Clang 18.1)
- **File:** `scripts/bench_compiler_matrix.py` | **Results:** `results/leaderboard_v28_compiler_matrix.json`
- **Verified Results:** Compiles and verifies `v5`, `v15`, and `v22` identically under `g++ 13.3.0` (**55/55 rows**) and `clang++ 18.1.3` (**55/55 rows**, `100%` pass). Across 24 flagship comparisons, Clang vs GCC overall geomean speedup is **`1.046×`** (Clang wins 9, GCC wins 15: `v5` `1.101×`, `v15` `0.947×`, `v22` `1.041×`).

---

## 7. Anti-Slop "No Self-Grading" Verification Contract

NorthStar-Kernel enforces five non-negotiable engineering gates in [`scripts/run_all_gates.sh`](../scripts/run_all_gates.sh):

1. **SHA-256 Locked FP64 Oracles:** Core `oracle/oracle_ref.hpp` (`9b650339...`) and `oracle/bench_harness.cpp` (`b0ceb9ad...`) are frozen in `oracle/ORACLE.sha256`, backed by 15 domain-specific FP64 oracles (`oracle_q4.hpp`, `oracle_attn.hpp`, `oracle_moe.hpp`, `oracle_mla.hpp`, `oracle_ternary.hpp`, `oracle_mamba2.hpp`, `oracle_lora.hpp`, `oracle_sparse24.hpp`, `oracle_tp.hpp`, `oracle_sampler.hpp`, `oracle_qlora_train.hpp`, `oracle_vit.hpp`, `oracle_audio.hpp`, `oracle_vecsearch.hpp`).
2. **Adversarial Oracle Unit Tests:** `oracle/test_oracle.cpp` verifies that perturbed outputs, NaN/Inf injections, and off-by-one indexing fail loudly before any benchmark runs.
3. **Real Installed Baseline:** Every GEMM/FFN/MoE/LoRA/QLoRA claim compares against system `libopenblas-dev 0.3.26` at matched `4T` threads — never a strawman scalar loop when a BLAS routine exists.
4. **Train vs Held-Out Splits & Zero-Forgetting:** Kernel tuning (`v0`–`v5`, `v6`, `v13`, `v15`, `v20`) separates `train` shapes from `heldout` shapes so microkernel schedules cannot overfit a single matrix size.
5. **Tamper-Evident Signed Silicon Receipt:** `results/silicon_receipt_x86_avx2.json` pins SHA-256 hashes of all 42 oracle, kernel, runtime, and script artifacts and seals the canonical JSON payload with a top-level `receipt_sha256` verified by Gate 9 and live `/v1/silicon-receipt`.

---

## 8. Ecosystem Integration Map

`results/silicon_receipt_x86_avx2.json` declares 7 downstream Signal-Desk / NorthStar repositories consuming NorthStar-Kernel primitives and receipts:

| Target Consumer Repository | Primary NorthStar-Kernel Subsystems Consumed | Integration Surface |
| :--- | :--- | :--- |
| `mehtama1234/inference-north-star` | `v5` Q8/Q4, `v7` Paged KV, `v10` Speculative, `v12` Continuous Batching, `v14` MLA, `v15` BitNet | `libnorthstar_kernel.so` + `silicon_receipt_x86_avx2.json` |
| `mehtama1234/prompt-to-silicon-os` | `v13` Evo Auto-Tuner, `v16` 4-Pass Graph Compiler, `v28` GCC/Clang Matrix | `compiler.py`, `evo_autotuner.py`, leaderboard JSONs |
| `mehtama1234/inferlens-bench` | All 27+ JSON leaderboards, `v25` OpenAI SSE Server (`/metrics`, `/v1/silicon-receipt`) | Prometheus metrics + zero-CDN dashboard (`site/index.html`) |
| `mehtama1234/signal-intake-hub` | `v25` CLI & signed silicon receipt provenance | `python3 -m northstar_kernel.cli verify` |
| `mehtama1234/sightline-vision-os` | `v24` ViT/SigLIP Vision Encoder, `v29` DiT Flow-Matching, `v30` VLA Control | C++ headers (`v24_vit_vision_encoder.hpp`) + C ABI |
| `mehtama1234/auralis-os` | `v26` Whisper 30s Audio Front-End (`2,431.2×` RTF) | `kernels/v26_whisper_audio.hpp` |
| `mehtama1234/vericite-rag` | `v27` 100K Dense Vector Search (`349.92×`, `100%` Recall@10) | `kernels/v27_avx2_vecsearch.hpp` |
