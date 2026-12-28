#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/5] Oracle SHA-256 Lock ==="
sha256sum -c oracle/ORACLE.sha256

echo "=== [Gate 2/5] Adversarial Oracle Unit Tests ==="
g++ -O3 -std=c++20 oracle/test_oracle.cpp -o oracle/test_oracle
./oracle/test_oracle

echo "=== [Gate 3/5] Build libnorthstar_kernel.so & Verify Zero-Dep Python ctypes SDK ==="
mkdir -p lib
g++ -O3 -march=native -mavx2 -mfma -fopenmp -shared -fPIC -std=c++20 \
    src/northstar_c_api.cpp -o lib/libnorthstar_kernel.so
PYTHONPATH="$ROOT/python" python3 python/tests/test_python_bindings.py

echo "=== [Gate 4/5] Verify JSON Leaderboards ==="
for f in results/leaderboard_1t.json results/leaderboard_4t.json results/leaderboard_v4_4t.json \
         results/leaderboard_v5_4t.json results/leaderboard_attn_4t.json \
         results/leaderboard_llama3_layer_4t.json results/leaderboard_v7_paged_kv_4t.json \
         results/leaderboard_v8_fused_layer_4t.json; do
    python3 -m json.tool "$f" > /dev/null
    echo "  [OK] $f"
done

echo "=== [Gate 5/5] Verify Signed Silicon Receipt SHA-256 ==="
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

echo "=== ALL 5 NORTHSTAR-KERNEL v2.0 GATES PASSED ==="
