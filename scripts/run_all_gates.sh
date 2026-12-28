#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/10] Oracle SHA-256 Lock ==="
sha256sum -c oracle/ORACLE.sha256

echo "=== [Gate 2/10] Adversarial Oracle Unit Tests ==="
g++ -O3 -std=c++20 oracle/test_oracle.cpp -o oracle/test_oracle
./oracle/test_oracle

echo "=== [Gate 3/10] Build libnorthstar_kernel.so (C ABI v3) & Verify Zero-Dep Python SDK ==="
mkdir -p lib
g++ -O3 -march=native -mavx2 -mfma -fopenmp -shared -fPIC -std=c++20 \
    src/northstar_c_api.cpp -o lib/libnorthstar_kernel.so
PYTHONPATH="$ROOT/python" python3 python/tests/test_python_bindings.py

echo "=== [Gate 4/10] Unified Python CLI (info + verify) & pyproject.toml ==="
python3 -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; assert p['name'] == 'northstar-kernel'; print(f'  [OK] pyproject.toml ({p[\"name\"]} {p[\"version\"]})')"
PYTHONPATH="$ROOT/python" python3 -m northstar_kernel.cli info
PYTHONPATH="$ROOT/python" python3 -m northstar_kernel.cli verify

echo "=== [Gate 5/10] Live OpenAI HTTP/SSE Server End-to-End Test ==="
PYTHONPATH="$ROOT/python" python3 python/tests/test_server_e2e.py

echo "=== [Gate 6/10] Graph Fusion Compiler & Live Lowering Test ==="
PYTHONPATH="$ROOT/python" python3 python/tests/test_graph_compiler.py

echo "=== [Gate 7/10] 10-Kernel ASan + UBSan Edge-Case Memory-Safety Audit ==="
python3 scripts/run_asan_ubsan_audit.py

echo "=== [Gate 8/10] Verify All 34 JSON Leaderboards ==="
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
         results/leaderboard_v37_sanitizer_audit.json; do
    python3 -m json.tool "$f" > /dev/null
    echo "  [OK] $f"
done

echo "=== [Gate 9/10] Build & Verify Zero-CDN Interactive Dashboard ==="
python3 scripts/build_dashboard.py
python3 -c "
html = open('site/index.html', encoding='utf-8').read()
assert len(html) > 50000, 'Dashboard too small'
assert '<script src=\"http' not in html and '<link rel=\"stylesheet\" href=\"http' not in html, 'External CDN found!'
print(f'  [OK] site/index.html ({len(html)} bytes, zero external CDNs)')
"

echo "=== [Gate 10/10] Verify Signed Silicon Receipt SHA-256 ==="
python3 -c "
import hashlib, json
p = 'results/silicon_receipt_x86_avx2.json'
d = json.load(open(p))
claimed = d['receipt_sha256']
payload = {k: v for k, v in d.items() if k != 'receipt_sha256'}
actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
assert actual == claimed, f'Mismatch: {actual} != {claimed}'
print(f'  [OK] {p} ({d[\"schema\"]}, sha256={claimed[:16]}...)')
"

echo "=== ALL 10 NORTHSTAR-KERNEL v12.0.0 GATES PASSED ==="
