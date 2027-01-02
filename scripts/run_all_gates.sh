#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/12] Oracle SHA-256 Lock (v1 + v21 + v22 + v23 + v24 + v25) ==="
sha256sum -c oracle/ORACLE.sha256
sha256sum -c oracle/ORACLE_V21.sha256
sha256sum -c oracle/ORACLE_V22.sha256
sha256sum -c oracle/ORACLE_V23.sha256
sha256sum -c oracle/ORACLE_V24.sha256
sha256sum -c oracle/ORACLE_V25.sha256

echo "=== [Gate 2/12] Adversarial Oracle Unit Tests (incl. v61 MLA & v62 FP8 E4M3) ==="
g++ -O3 -std=c++20 oracle/test_oracle.cpp -o oracle/test_oracle
./oracle/test_oracle
g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    tests/test_v61_v62_oracle.cpp -o /tmp/test_v61_v62_oracle
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 /tmp/test_v61_v62_oracle

echo "=== [Gate 3/12] Build libnorthstar_kernel.so (C ABI v4.5) & Verify Zero-Dep Python SDK ==="
mkdir -p lib
g++ -O3 -march=native -mavx2 -mf16c -mfma -fopenmp -fPIC -shared -std=c++20 -Wall -Wextra -Werror \
    src/northstar_c_api.cpp -o lib/libnorthstar_kernel.so
PYTHONPATH="$ROOT/python" python3 python/tests/test_python_bindings.py

echo "=== [Gate 4/12] v42 Unified C ABI v4.5 End-to-End Test (ctypes vs FP64) ==="
python3 tests/test_cabi_v4.py
python3 tests/test_cabi_v45.py

echo "=== [Gate 5/12] Unified Python CLI (info + verify) & pyproject.toml ==="
python3 -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; assert p['name'] == 'northstar-kernel' and p['version'] == '25.0.0'; print(f'  [OK] pyproject.toml ({p[\"name\"]} {p[\"version\"]})')"
PYTHONPATH="$ROOT/python" python3 -m northstar_kernel.cli info
PYTHONPATH="$ROOT/python" python3 -m northstar_kernel.cli verify

echo "=== [Gate 6/12] Live OpenAI HTTP/SSE Server End-to-End Test ==="
PYTHONPATH="$ROOT/python" python3 python/tests/test_server_e2e.py

echo "=== [Gate 7/12] Graph Fusion Compiler & Live Lowering Test ==="
PYTHONPATH="$ROOT/python" python3 python/tests/test_graph_compiler.py

echo "=== [Gate 8/12] v39..v62 4T Benchmarks (incl. v61 MLA Compressed KV & v62 FP8 E4M3 Block-128 SwiGLU) ==="
g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v39_fp16_bf16.cpp -lopenblas -o /tmp/bench_v39_fp16_bf16
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    /tmp/bench_v39_fp16_bf16 results/v39_fp16_bf16_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v40_awq_int4.cpp -lopenblas -o /tmp/bench_v40_awq_int4
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    /tmp/bench_v40_awq_int4 results/v40_awq_int4_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v41_streaming_attn.cpp -o /tmp/bench_v41_streaming_attn
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v41_streaming_attn results/v41_streaming_attn_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v43_fp8_swiglu.cpp -lopenblas -o /tmp/bench_v43_fp8_swiglu
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    /tmp/bench_v43_fp8_swiglu results/v43_fp8_swiglu_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v44_speculative_tree.cpp -o /tmp/bench_v44_speculative_tree
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v44_speculative_tree results/v44_speculative_tree_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v45_q2_g64.cpp -lopenblas -o /tmp/bench_v45_q2_g64
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    /tmp/bench_v45_q2_g64 results/v45_q2_g64_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v46_multilayer_e2e.cpp -o /tmp/bench_v46_multilayer_e2e
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v46_multilayer_e2e results/v46_multilayer_e2e_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v47_fft.cpp -o /tmp/bench_v47_fft
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v47_fft results/v47_fft_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v48_serving.cpp -o /tmp/bench_v48_serving
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v48_serving results/v48_serving_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v49_spmm.cpp -lopenblas -o /tmp/bench_v49_spmm
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    /tmp/bench_v49_spmm results/v49_spmm_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v50_conv2d.cpp -o /tmp/bench_v50_conv2d
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v50_conv2d results/v50_conv2d_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v51_cross_attn.cpp -o /tmp/bench_v51_cross_attn
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v51_cross_attn results/v51_cross_attn_4t.json

g++ -O3 -march=native -mf16c -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v52_multimodal.cpp -o /tmp/bench_v52_multimodal
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v52_multimodal results/v52_multimodal_4t.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v53_moe_grouped.cpp -o /tmp/bench_v53_moe_grouped
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v53_moe_grouped results/v53_moe_grouped_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v54_spec_tree_attn.cpp -o /tmp/bench_v54_spec_tree_attn
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v54_spec_tree_attn results/v54_spec_tree_attn_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v55_flash_decode.cpp -o /tmp/bench_v55_flash_decode
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v55_flash_decode results/v55_flash_decode_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v56_fused_rope_kv8.cpp -o /tmp/bench_v56_fused_rope_kv8
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v56_fused_rope_kv8 results/v56_fused_rope_kv8_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v57_mamba2_ssd.cpp -o /tmp/bench_v57_mamba2_ssd
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v57_mamba2_ssd results/v57_mamba2_ssd_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v58_sparse24_int8.cpp -o /tmp/bench_v58_sparse24_int8
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v58_sparse24_int8 results/v58_sparse24_int8_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v59_gla_chunk.cpp -o /tmp/bench_v59_gla_chunk
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v59_gla_chunk results/v59_gla_chunk_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v60_paged_kv4_decode.cpp -o /tmp/bench_v60_paged_kv4_decode
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v60_paged_kv4_decode results/v60_paged_kv4_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v61_mla_compressed_kv.cpp -o /tmp/bench_v61_mla_compressed_kv
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v61_mla_compressed_kv results/v61_mla_compressed_kv_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    scripts/bench_v62_fp8_e4m3_swiglu.cpp -o /tmp/bench_v62_fp8_e4m3_swiglu
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v62_fp8_e4m3_swiglu results/v62_fp8_e4m3_swiglu_leaderboard.json

g++ -O3 -march=native -mavx2 -mfma -fopenmp -std=c++20 -Wall -Wextra -Werror \
    bench/bench_v25.cpp -o /tmp/bench_v25
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 \
    /tmp/bench_v25 results/kernel_v25_results.json

echo "=== [Gate 9/12] 34-Kernel ASan + UBSan Edge-Case Memory-Safety Audit (incl. v61 MLA & v62 FP8 E4M3 SwiGLU) ==="
python3 scripts/run_asan_ubsan_audit.py

echo "=== [Gate 10/12] Verify All 60 JSON Leaderboards ==="
for f in results/leaderboard_1t.json results/leaderboard_4t.json results/leaderboard_v4_4t.json \
         results/leaderboard_v5_4t.json results/leaderboard_attn_4t.json \
         results/leaderboard_llama3_layer_4t.json results/leaderboard_v7_paged_kv_4t.json \
         results/leaderboard_v8_fused_layer_4t.json results/leaderboard_v9_moe_4t.json \
         results/leaderboard_v10_speculative_4t.json results/leaderboard_server_e2e.json \
         results/leaderboard_v11_gguf_e2e.json results/leaderboard_v12_scheduler_4t.json \
         results/leaderboard_v13_autotuner.json results/leaderboard_v14_mla_4t.json \
         results/leaderboard_v15_ternary_4t.json results/leaderboard_v16_compiler.json \
         results/leaderboard_v17_mamba2_4t.json results/leaderboard_v18_lora_4t.json \
         results/leaderboard_v20_sparse24_4t.json results/leaderboard_v21_tp_allreduce_4t.json \
         results/leaderboard_v22_sampler_4t.json results/leaderboard_v23_qlora_4t.json \
         results/leaderboard_v24_vit_4t.json results/leaderboard_v26_audio_4t.json \
         results/leaderboard_v27_vecsearch_4t.json results/leaderboard_v28_compiler_matrix.json \
         results/leaderboard_v29_dit_4t.json results/leaderboard_v30_vla_4t.json \
         results/leaderboard_v32_mxfp8_4t.json results/leaderboard_v33_ring_attn_4t.json \
         results/leaderboard_v35_nsa_4t.json results/leaderboard_v36_mxfp4_4t.json \
         results/leaderboard_v37_sanitizer_audit.json results/leaderboard_v38_rag_gguf_e2e.json \
         results/v39_fp16_bf16_4t.json results/v40_awq_int4_4t.json \
         results/v41_streaming_attn_4t.json results/v42_cabi_v4_e2e.json \
         results/v43_fp8_swiglu_4t.json results/v44_speculative_tree_4t.json \
         results/v45_q2_g64_4t.json results/v46_multilayer_e2e_4t.json \
         results/v47_fft_4t.json results/v48_serving_4t.json \
         results/v49_spmm_4t.json results/v50_conv2d_4t.json \
         results/v51_cross_attn_4t.json results/v52_multimodal_4t.json \
         results/v53_moe_grouped_leaderboard.json results/v54_spec_tree_attn_leaderboard.json \
         results/v55_flash_decode_leaderboard.json results/v56_fused_rope_kv8_leaderboard.json \
         results/v57_mamba2_ssd_leaderboard.json results/v58_sparse24_int8_leaderboard.json \
         results/v59_gla_chunk_leaderboard.json results/v60_paged_kv4_leaderboard.json \
         results/v61_mla_compressed_kv_leaderboard.json results/v62_fp8_e4m3_swiglu_leaderboard.json \
         results/kernel_v25_results.json; do
    python3 -m json.tool "$f" > /dev/null
    echo "  [OK] $f"
done

echo "=== [Gate 11/12] Sign Silicon Receipt (v25.0.0) & Build Zero-CDN Interactive Dashboard ==="
python3 scripts/generate_receipt.py
python3 scripts/build_dashboard.py
python3 -c "
html = open('site/index.html', encoding='utf-8').read()
assert len(html) > 50000, 'Dashboard too small'
assert '<script src=\"http' not in html and '<link rel=\"stylesheet\" href=\"http' not in html, 'External CDN found!'
assert 'v0–v62' in html, 'Dashboard missing v0–v62 heading!'
print(f'  [OK] site/index.html ({len(html)} bytes, zero external CDNs, v0-v62)')
"

echo "=== [Gate 12/12] Verify Signed Silicon Receipt SHA-256 ==="
python3 -c "
import hashlib, json
p = 'results/silicon_receipt_x86_avx2.json'
d = json.load(open(p))
claimed = d['receipt_sha256']
payload = {k: v for k, v in d.items() if k != 'receipt_sha256'}
actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
assert actual == claimed, f'Mismatch: {actual} != {claimed}'
assert len(d['pinned_artifacts_sha256']) == 121, f'Expected 121 pinned artifacts, got {len(d[\"pinned_artifacts_sha256\"])}'
print(f'  [OK] {p} ({d[\"schema\"]}, release={d[\"release\"]}, pinned={len(d[\"pinned_artifacts_sha256\"])}/121, sha256={claimed[:16]}...)')
"

echo "=== ALL 12 NORTHSTAR-KERNEL v25.0.0 GATES PASSED ==="
