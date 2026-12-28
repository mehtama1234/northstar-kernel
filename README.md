# NorthStar-Kernel (`v2.0.0`) — Hardware-Verified AVX2+FMA AI Inference Engine

A self-contained, zero-dependency C++20/AVX2+FMA+OpenMP kernel & inference library built under a strict **"No Self-Grading" Contract**:
- **Frozen FP64 Oracles:** [`oracle/oracle_ref.hpp`](oracle/oracle_ref.hpp) and [`oracle/bench_harness.cpp`](oracle/bench_harness.cpp) are SHA-256 locked in [`oracle/ORACLE.sha256`](oracle/ORACLE.sha256) with 6 adversarial tests ([`oracle/test_oracle.cpp`](oracle/test_oracle.cpp)), plus exact FP64 oracles for `Q4_0` ([`oracle/oracle_q4.hpp`](oracle/oracle_q4.hpp)) and GQA Attention/RoPE ([`oracle/oracle_attn.hpp`](oracle/oracle_attn.hpp)).
- **Real Installed Baseline:** Linked directly against system `libopenblas-dev` (`0.3.26`, pthread) on a 4-core Intel Xeon x86_64 (`AVX2`, `FMA`, `F16C`, 45 MiB L3) with matched thread counts (`4T` vs `4T`).
- **One-Command Reproducible CI:** Run `./scripts/run_all_gates.sh` to verify oracle locks, adversarial unit tests, `libnorthstar_kernel.so` + zero-dependency Python `ctypes` SDK, all 8 JSON leaderboards, and the tamper-evident v3 silicon receipt (`receipt_sha256: 6ab6a07234a2fe94b36db8da29410d462738a3aaf65bb12cc669bc61c8a0a785`).

---

## Verified 4-Thread Highlights (`v2.0.0`)

### 1. Isolated Linear Projections (`v5` L2-Blocked `Q8_0` & `Q4_0` — **7/7 Shapes Beat OpenBLAS FP32**)
| Split | Shape | OpenBLAS FP32 Ceil | `v5` Q8_0 (`ms` / `GF/s` / Speedup) | `v5` Q4_0 (`ms` / `GF/s` / Speedup) |
| :--- | :--- | ---: | :--- | :--- |
| `train` | `decode_4096x4096` | 1.425 ms | **0.335 ms** / 100.1 GF/s / **4.25×** | **0.287 ms** / 117.1 GF/s / **4.97×** |
| `train` | `decode_11008x4096` | 7.308 ms | **1.425 ms** / 63.3 GF/s / **5.13×** | **1.126 ms** / 80.1 GF/s / **6.49×** |
| `train` | `prefill_32x4096` | 8.546 ms | **7.159 ms** / 150.0 GF/s / **1.19×** | **6.088 ms** / 176.4 GF/s / **1.40×** |
| `heldout` | `decode_3072x3072` | 0.719 ms | **0.220 ms** / 85.8 GF/s / **3.27×** | **0.165 ms** / 114.2 GF/s / **4.35×** |
| `heldout` | `decode_8192x3072` | 2.243 ms | **0.565 ms** / 89.0 GF/s / **3.97×** | **0.512 ms** / 98.4 GF/s / **4.39×** |
| `heldout` | `prefill_16x4096` | 6.068 ms | **4.234 ms** / 126.8 GF/s / **1.43×** | **3.277 ms** / 163.8 GF/s / **1.85×** |
| `heldout` | `prefill_64x3072` | 10.274 ms | **8.015 ms** / 150.7 GF/s / **1.28×** | **6.968 ms** / 173.4 GF/s / **1.47×** |

### 2. Long-Context Paged `Q8_0` KV-Cache FlashAttention (`v7` vs `v6` FP32 FlashAttention, Llama-3-3B `24H/8KV/128D`)
| Context Length | `v6` FP32 FlashAttn | `v7` Paged `Q8_0` (`PAGE_SIZE=16`, shuffled) | Speedup vs `v6` | KV RAM (FP32 → Q8_0) | NRMSE vs FP64 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `kv_len = 1024` | 0.322 ms | **0.192 ms** (65.5 GF/s) | **1.68×** | 8.0 → 2.25 MB (3.56×) | `4.14e-3` |
| `kv_len = 4096` | 1.706 ms | **0.837 ms** (60.1 GF/s) | **2.04×** | 32.0 → 9.00 MB (3.56×) | `4.35e-3` |
| `kv_len = 8192` | 3.955 ms | **1.705 ms** (59.0 GF/s) | **2.32×** | 64.0 → 18.0 MB (3.56×) | `4.09e-3` |
| `kv_len = 16384` | 6.526 ms | **2.305 ms** (87.3 GF/s) | **2.83×** | 128.0 → 36.0 MB (3.56×) | `4.23e-3` |

### 3. End-to-End Llama-3-3B Transformer Layer (`D=3072, FFN=8192, 24H/8KV/128D`, 4T)
- **Decode (`M=1, kv=1024`):** `31.85 ms` OpenBLAS FP32 → **`3.23 ms`** (`Q4_0`, **9.87×**, ~11.1 tok/s projected 28L) / **`3.88 ms`** (`Q8_0`, **8.20×**, ~9.2 tok/s projected 28L).
- **Prefill (`M=32, causal`):** `78.74 ms` → **`39.02 ms`** (`Q4_0`, **2.02×**, ~29.3 tok/s projected 28L).
- **Fused `v8` (`RMSNorm→Q8` + `QKV` + `Gate+Up+SwiGLU`):** Eliminates `12.5 MB` of FP32 intermediates at `M=64`, 3 redundant activation quantizations, and 6 OpenMP barriers per layer.

---

## Zero-Dependency Python Quickstart (`ctypes` → `libnorthstar_kernel.so`)
```bash
./scripts/run_all_gates.sh
```
```python
from array import array
import northstar_kernel as nk

print(nk.version(), nk.num_threads())  # 2.0.0 4
w_q8 = nk.quantize_q8_0(w_fp32, N=3072, K=3072)
y = nk.q8_matmul_fast(x_fp32, w_q8, M=1, N=3072, K=3072)  # 0.287 ms (65.7 GF/s) from pure Python!
```
