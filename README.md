# NorthStar-Kernel — Hardware-Verified AVX2+FMA AI Inference Kernels

A self-contained, anti-slop C++20/AVX2+FMA+OpenMP kernel evolution benchmark built under a strict **"No Self-Grading" Contract**:
- **Frozen FP64 Oracle:** [`oracle/oracle_ref.hpp`](oracle/oracle_ref.hpp) and [`oracle/bench_harness.cpp`](oracle/bench_harness.cpp) are SHA-256 locked in [`oracle/ORACLE.sha256`](oracle/ORACLE.sha256) and validated by 6 adversarial unit tests in [`oracle/test_oracle.cpp`](oracle/test_oracle.cpp).
- **Real Installed Baseline:** Links directly against system `libopenblas-dev` (`0.3.26`, pthread) on the exact same 4-core Intel Xeon x86_64 (`AVX2`, `FMA`, `F16C`, 45 MiB L3) with matched thread counts (`1T` vs `1T` and `4T` vs `4T`).
- **Train vs. Frozen Held-Out Shapes:** Real Llama-7B / Llama-3-3B projection dimensions split into `train` and `heldout`.

## Verified 4-Thread Results (`results/leaderboard_4t.json`)

Every single implementation passed `[PASS]` against the locked FP64 oracle (zero NaN/Inf, strict numerical tolerances).

### Workload 1: Q8_0 Weight-Only Quantized MatMul (`Y = X @ W_q8^T`)
| Split | Shape `(M, N, K)` | OpenBLAS FP32 Ceiling (pre-dequant) | OpenBLAS Unfused Q8 | `v3_avx2_omp` (Fused AVX2+FMA+OMP) | Speedup vs FP32 Ceil | Speedup vs Unfused Q8 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | `decode_4096x4096` (`M=1`) | 2.555 ms | 12.534 ms | **0.441 ms** | **5.80×** | **28.45×** |
| `train` | `decode_11008x4096` (`M=1`) | 7.655 ms | 34.468 ms | **1.670 ms** | **4.58×** | **20.64×** |
| `heldout` | `decode_3072x3072` (`M=1`) | 0.667 ms | 5.867 ms | **0.228 ms** | **2.93×** | **25.77×** |
| `heldout` | `decode_8192x3072` (`M=1`) | 2.252 ms | 20.796 ms | **0.782 ms** | **2.88×** | **26.59×** |
| `heldout` | `prefill_16x4096` (`M=16`) | 5.947 ms | 16.394 ms | **6.533 ms** | 0.91× | **2.51×** |
| `train` | `prefill_32x4096` (`M=32`) | 10.692 ms | 21.589 ms | **12.414 ms** | 0.86× | **1.74×** |
| `heldout` | `prefill_64x3072` (`M=64`) | 6.777 ms | 13.585 ms | **13.213 ms** | 0.51× | **1.03×** |

### Workload 2: Fused `RMSNorm + SwiGLU` (`max_rel_err <= 5e-7`)
| Split | Shape `(M, D)` | Unfused 3-Pass FP32 | `v3_avx2_omp` (Single-Pass AVX2+OMP) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `train` | `norm_128x4096` | 4.993 ms | **0.322 ms** | **15.49×** |
| `train` | `norm_512x4096` | 20.945 ms | **1.467 ms** | **14.27×** |
| `heldout` | `norm_256x3072` | 7.617 ms | **0.505 ms** | **15.08×** |
| `heldout` | `norm_1024x2048` | 21.075 ms | **1.419 ms** | **14.85×** |

## Honest Roofline Takeaway & Next Evolution (`v4`)
- **Where fusion + quantization wins big (`waiting_or_movement`):** During decode (`M=1`) and elementwise activations (`RMSNorm+SwiGLU`), CPU execution is bottlenecked by moving bytes across L3/DRAM. Streaming 36-byte `Q8_0` blocks instead of 128-byte FP32 blocks (3.56× fewer bytes) and keeping intermediates in `ymm` registers beats even pre-dequantized OpenBLAS FP32 by **2.88×–5.80×** and unfused Q8 OpenBLAS by **20.6×–28.5×**.
- **Where OpenBLAS FP32 still wins (compute-bound prefill `M=64`):** Once arithmetic intensity exceeds the CPU's ridge point, OpenBLAS's hand-tuned AVX2 assembly + L2/L3 cache packing reaches `178.25 GF/s`, whereas `v3_avx2_omp` reaches `91.42 GF/s` because it still converts `int8` weights to `float` before FMA. The clear next hypothesis (`v4`) is symmetric `Q8_0 × Q8_0` activation+weight quantization using AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.

## Ecosystem Tie-In (`mehtama1234` Repos)
- **`signal-intake-hub`:** Grounded in [`labs/lab06_hardware_kernel_migration.py`](../mehtama1234/signal-intake-hub/labs/lab06_hardware_kernel_migration.py) and wired via `labs/lab18_northstar_avx2_kernel_roofline.py`, `research/deep-surveys/northstar-avx2-kernel-roofline.md`, and `mml/northstar-avx2-kernel-roofline.json`.
- **`social-research`:** Empirical CPU-silicon proof of the memory-bandwidth wall studied in `in-memory-computing/`.
- **`sensemaking-os`:** Feeds directly into `packs/pack_systems_scaling.json` (`waiting_or_movement` & `boundary_constraint`).
