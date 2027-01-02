"""NorthStar-Kernel v3.0 — Unified Zero-Dependency CLI (`python3 -m northstar_kernel.cli`).

Subcommands:
  info    Print hardware capabilities, C library path, ABI version, and all 15 C ABI exports.
  verify  Verify SHA-256 integrity of results/silicon_receipt_x86_avx2.json and pinned artifacts.
  bench   Run a live microbenchmark of BitNet 1.58-bit, Q4_0, and 128K-vocab AVX2 sampling.
"""

from __future__ import annotations

import argparse
from array import array
import ctypes
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from typing import Any

import northstar_kernel as nk
from northstar_kernel.server import verify_silicon_receipt

EXPORTED_C_ABI_SYMBOLS: tuple[str, ...] = (
    "ns_version",
    "ns_abi_version",
    "ns_num_threads",
    "ns_quantize_q8_0",
    "ns_quantize_q4_0",
    "ns_q8_matmul_exact",
    "ns_q8_matmul_fast",
    "ns_q4_matmul_fast",
    "ns_rmsnorm_swiglu",
    "ns_rope_inplace",
    "ns_flash_gqa_attn",
    "ns_pack_ternary128",
    "ns_bitnet_ternary_matmul",
    "ns_mamba2_step_decode",
    "ns_avx2_topk_topp_sample",
    "ns_pack_fp16",
    "ns_fp16_matmul",
    "ns_pack_bf16",
    "ns_bf16_matmul",
    "ns_pack_awq_int4_g128",
    "ns_awq_int4_g128_matmul",
    "ns_streaming_sink_attn_step",
    "ns_moe_grouped_swiglu_fp32",
    "ns_spec_tree_attn_flash",
    "ns_verify_spec_tree_exact",
    "ns_flash_decode_splitk_fp32",
    "ns_fused_rope_kv8_append",
    "ns_mamba2_ssd_chunk_fp32",
    "ns_sparse24_int8_gemm",
    "ns_gla_chunk_attn_fp32",
    "ns_paged_kv4_decode_gqa",
    "ns_kernel_mla_compressed_kv",
    "ns_kernel_fp8_e4m3_gemm",
)


def _detect_hardware() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    isa_flags: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.startswith("model name") and ":" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and ":" in line:
                    raw_flags = set(line.split(":", 1)[1].strip().split())
                    for flag in ("avx2", "fma", "f16c", "bmi1", "bmi2", "avx512f", "avx_vnni"):
                        if flag in raw_flags:
                            isa_flags.append(flag.upper())
                    break
        except OSError:
            pass

    return {
        "arch": platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu_model": cpu_model,
        "logical_cores": os.cpu_count() or 1,
        "omp_threads": nk.num_threads(),
        "isa_extensions": isa_flags,
        "python": platform.python_version(),
    }


def cmd_info(as_json: bool = False) -> int:
    hw = _detect_hardware()
    symbols_present = [sym for sym in EXPORTED_C_ABI_SYMBOLS if hasattr(nk.lib, sym)]
    payload = {
        "library_version": nk.version(),
        "abi_version": nk.abi_version(),
        "library_path": nk.lib_path(),
        "exported_symbols_count": len(symbols_present),
        "exported_symbols": symbols_present,
        "hardware": hw,
    }

    if as_json:
        print(json.dumps(payload, indent=2))
        return 0

    print("NorthStar-Kernel Runtime Info")
    print("=" * 60)
    print(f"Library Version : {payload['library_version']} (C ABI v{payload['abi_version']})")
    print(f"Shared Library  : {payload['library_path']}")
    print(f"Architecture    : {hw['arch']} ({hw['os']})")
    print(f"CPU Model       : {hw['cpu_model']}")
    print(f"Cores / OpenMP  : {hw['logical_cores']} logical cores / {hw['omp_threads']} OpenMP threads")
    print(f"ISA Extensions  : {', '.join(hw['isa_extensions']) or 'N/A'}")
    print(f"Python Runtime  : {hw['python']} (zero third-party dependencies)")
    print(f"C ABI Exports   : {len(symbols_present)}/{len(EXPORTED_C_ABI_SYMBOLS)} symbols loaded")
    for sym in symbols_present:
        print(f"  - {sym}")
    return 0


def cmd_verify(receipt_path: str | None = None, as_json: bool = False) -> int:
    path = Path(receipt_path) if receipt_path else None
    result = verify_silicon_receipt(path)
    ver = result["live_sha256_verification"]

    if as_json:
        print(json.dumps(ver, indent=2))
        return 0 if ver["verified"] else 1

    print("NorthStar-Kernel Silicon Receipt Verification")
    print("=" * 60)
    print(f"Receipt Path    : {ver['receipt_path']}")
    print(f"Schema / Release: {result.get('schema', 'unknown')} / {result.get('release', 'unknown')}")
    print(f"Receipt SHA-256 : {'MATCH' if ver['receipt_sha256_match'] else 'MISMATCH'} ({ver['computed_receipt_sha256'][:16]}...)")
    print(
        f"Pinned Artifacts: {ver['pinned_artifacts_matched']}/{ver['pinned_artifacts_total']} matched"
    )
    if ver["mismatched_artifacts"]:
        print("Mismatched Artifacts:")
        for item in ver["mismatched_artifacts"]:
            print(
                f"  - {item['artifact']}: expected {item['expected_sha256'][:12]}..., "
                f"got {item['actual_sha256'][:12]}..."
            )
    status = "VERIFIED" if ver["verified"] else "FAILED"
    print(f"Overall Status  : {status}")
    return 0 if ver["verified"] else 1


def _rand_f32(n: int, seed: int, scale: float = 1.0) -> array:
    rng = random.Random(seed)
    return array("f", ((rng.random() * 2.0 - 1.0) * scale for _ in range(n)))


def cmd_bench(iters: int = 25, as_json: bool = False) -> int:
    # 1. BitNet 1.58-bit & Q4_0 Decode MatMul (Llama-3.2-3B shape: M=1, N=3072, K=3072)
    M, N, K = 1, 3072, 3072
    X = _rand_f32(M * K, seed=42, scale=0.5)
    row_fp32 = _rand_f32(K, seed=43, scale=0.3)

    row_t128 = nk.pack_ternary128(1, K, row_fp32).as_bytes()
    w_t128_buf = (ctypes.c_char * (len(row_t128) * N))()
    ctypes.memmove(w_t128_buf, row_t128 * N, len(w_t128_buf))
    W_t128 = nk.Ternary128Weights(N, K, w_t128_buf)

    row_q4 = nk.quantize_q4_0(1, K, row_fp32).as_bytes()
    w_q4_buf = (ctypes.c_char * (len(row_q4) * N))()
    ctypes.memmove(w_q4_buf, row_q4 * N, len(w_q4_buf))
    W_q4 = nk.Q4Weights(N, K, w_q4_buf)

    Y = array("f", [0.0]) * N
    flops = 2.0 * M * N * K

    def _bench_matmul(fn: Any, W_mat: Any, nbytes: int) -> dict[str, Any]:
        for _ in range(5):
            fn(M, N, K, X, W_mat, out=Y)
        times_s: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(M, N, K, X, W_mat, out=Y)
            times_s.append(time.perf_counter() - t0)
        med_s = statistics.median(times_s)
        total_bytes = nbytes + (M * K + M * N) * 4
        return {
            "shape": f"{M}x{N}x{K}",
            "weight_bytes": nbytes,
            "median_ms": round(med_s * 1e3, 4),
            "gflops": round((flops / med_s) / 1e9, 2),
            "effective_gb_s": round((total_bytes / med_s) / 1e9, 2),
        }

    bitnet_res = _bench_matmul(nk.bitnet_ternary_matmul, W_t128, W_t128.nbytes)
    q4_res = _bench_matmul(nk.q4_matmul_fast, W_q4, W_q4.nbytes)

    # 2. 128K-Vocab AVX2 Top-K / Top-P Sampler (Llama-3 vocab V=128,256)
    V = 128256
    tile_logits = _rand_f32(1024, seed=100, scale=4.0)
    logits = array("f")
    reps = V // len(tile_logits)
    for _ in range(reps):
        logits.extend(tile_logits)
    logits.extend(tile_logits[: V - len(logits)])
    logits[777] = 11.5
    logits[42424] = 11.1
    logits[120001] = 10.8
    recent = array("i", [777, 100, 200, 300, 42424, 50000, 99999, 120001])

    def _bench_sampler(top_k: int, top_p: float, temp: float, rep_pen: float) -> dict[str, Any]:
        last_tok = -1
        for i in range(5):
            last_tok = nk.avx2_topk_topp_sample(
                logits, recent_tokens=recent, rep_penalty=rep_pen,
                temperature=temp, top_k=top_k, top_p=top_p, seed=1000 + i
            )
        times_s: list[float] = []
        for i in range(iters):
            t0 = time.perf_counter()
            last_tok = nk.avx2_topk_topp_sample(
                logits, recent_tokens=recent, rep_penalty=rep_pen,
                temperature=temp, top_k=top_k, top_p=top_p, seed=2000 + i
            )
            times_s.append(time.perf_counter() - t0)
        med_s = statistics.median(times_s)
        return {
            "vocab_size": V,
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temp,
            "rep_penalty": rep_pen,
            "median_us": round(med_s * 1e6, 2),
            "samples_per_sec": round(1.0 / med_s, 1),
            "last_token": last_tok,
        }

    sampler_nucleus = _bench_sampler(top_k=50, top_p=0.9, temp=0.8, rep_pen=1.15)
    sampler_greedy = _bench_sampler(top_k=1, top_p=1.0, temp=0.0, rep_pen=1.0)

    report = {
        "abi_version": nk.abi_version(),
        "omp_threads": nk.num_threads(),
        "iters": iters,
        "bitnet_158bit_decode": bitnet_res,
        "q4_0_decode": q4_res,
        "sampler_128k_topk50_topp09": sampler_nucleus,
        "sampler_128k_greedy": sampler_greedy,
    }

    if as_json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"NorthStar-Kernel Live Microbenchmark (ABI v{nk.abi_version()}, {nk.num_threads()} OpenMP threads, {iters} iters)")
    print("=" * 78)
    print(
        f"BitNet b1.58 [1x3072x3072] : {bitnet_res['median_ms']:7.3f} ms | "
        f"{bitnet_res['gflops']:6.2f} GFLOP/s | {bitnet_res['effective_gb_s']:5.2f} GB/s "
        f"({bitnet_res['weight_bytes'] / (1024 * 1024):.2f} MiB weights)"
    )
    print(
        f"Q4_0 Direct  [1x3072x3072] : {q4_res['median_ms']:7.3f} ms | "
        f"{q4_res['gflops']:6.2f} GFLOP/s | {q4_res['effective_gb_s']:5.2f} GB/s "
        f"({q4_res['weight_bytes'] / (1024 * 1024):.2f} MiB weights)"
    )
    print(
        f"128K Sampler [TopK=50,P=.9]: {sampler_nucleus['median_us']:7.1f} us | "
        f"{sampler_nucleus['samples_per_sec']:8.1f} tok/s (tok={sampler_nucleus['last_token']})"
    )
    print(
        f"128K Sampler [Greedy K=1]  : {sampler_greedy['median_us']:7.1f} us | "
        f"{sampler_greedy['samples_per_sec']:8.1f} tok/s (tok={sampler_greedy['last_token']})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="northstar_kernel.cli",
        description="NorthStar-Kernel v3.0 zero-dependency CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print hardware info, ABI version, and C ABI exports")
    p_info.add_argument("--json", action="store_true", help="Emit JSON output")

    p_verify = sub.add_parser("verify", help="Verify results/silicon_receipt_x86_avx2.json SHA-256")
    p_verify.add_argument("--receipt", default=None, help="Optional custom receipt JSON path")
    p_verify.add_argument("--json", action="store_true", help="Emit JSON output")

    p_bench = sub.add_parser("bench", help="Run live BitNet + Q4 + 128K-sampler microbenchmark")
    p_bench.add_argument("--iters", type=int, default=25, help="Timed iterations per kernel")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return cmd_info(as_json=args.json)
    if args.command == "verify":
        return cmd_verify(receipt_path=args.receipt, as_json=args.json)
    if args.command == "bench":
        return cmd_bench(iters=args.iters, as_json=args.json)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
