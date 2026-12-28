#!/usr/bin/env python3
"""
NorthStar-Kernel v28 — Dual-Compiler Benchmark Matrix (GCC 13.3 vs Clang 18.1).

Compiles and runs 3 flagship C++20/AVX2+FMA+OpenMP benchmarks under BOTH g++ and clang++
into /tmp/ns_cmp_matrix/ (never touching repo results/leaderboard_v5_4t.json etc.),
verifies 100% oracle PASS on both compilers, and writes verified JSON to:
  results/leaderboard_v28_compiler_matrix.json

Stdlib-only Python 3.12.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "leaderboard_v28_compiler_matrix.json"
TMP_DIR = Path("/tmp/ns_cmp_matrix")

BASE_FLAGS = ["-O3", "-march=native", "-mavx2", "-mfma", "-std=c++20"]
THREADS = 4


def get_compiler_version(compiler: str) -> str:
    res = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True)
    return res.stdout.splitlines()[0].strip()


def detect_omp_flags(compiler: str) -> list[str]:
    """Detect working OpenMP flags for compiler (supports real multi-thread pragma omp)."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    probe_cpp = TMP_DIR / f"omp_probe_{Path(compiler).name}.cpp"
    probe_bin = TMP_DIR / f"omp_probe_{Path(compiler).name}"
    probe_cpp.write_text(
        "#include <omp.h>\n"
        "#include <cstdio>\n"
        "int main() {\n"
        "  int n = 0;\n"
        "#pragma omp parallel reduction(+:n)\n"
        "  { n += 1; }\n"
        "  std::printf(\"%d %d\\n\", omp_get_max_threads(), n);\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )

    candidates = [["-fopenmp"], ["-fopenmp=libgomp"]]
    last_err = ""
    for flags in candidates:
        cmd = [compiler, *BASE_FLAGS, *flags, str(probe_cpp), "-o", str(probe_bin)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(THREADS)
            run = subprocess.run([str(probe_bin)], env=env, capture_output=True, text=True)
            if run.returncode == 0:
                parts = run.stdout.strip().split()
                if len(parts) == 2 and int(parts[1]) >= 2:
                    return flags
            last_err = f"probe ran with non-parallel threads: {run.stdout.strip()}"
        else:
            last_err = res.stderr.strip()

    raise RuntimeError(f"Failed to configure OpenMP for {compiler}: {last_err}")


def prepare_v22_source(compiler_key: str, out_json_path: Path) -> Path:
    """
    Create a temporary copy of scripts/bench_v22_sampler.cpp in /tmp/ns_cmp_matrix/
    with absolute include paths and redirected JSON output path so the repo's
    results/leaderboard_v22_sampler_4t.json is never overwritten.
    """
    src_path = SCRIPTS_DIR / "bench_v22_sampler.cpp"
    code = src_path.read_text(encoding="utf-8")
    code = code.replace('#include "../oracle/', f'#include "{ROOT}/oracle/')
    code = code.replace('#include "../kernels/', f'#include "{ROOT}/kernels/')

    repo_target = "/home/antigravity/northstar-kernel/results/leaderboard_v22_sampler_4t.json"
    if repo_target not in code:
        raise RuntimeError("Expected hardcoded output path not found in bench_v22_sampler.cpp")
    code = code.replace(repo_target, str(out_json_path))

    tmp_src = TMP_DIR / f"bench_v22_sampler_{compiler_key}.cpp"
    tmp_src.write_text(code, encoding="utf-8")
    return tmp_src


def compile_binary(
    compiler: str,
    omp_flags: list[str],
    src_path: Path,
    bin_path: Path,
    extra_libs: list[str],
) -> tuple[float, list[str]]:
    cmd = [compiler, *BASE_FLAGS, *omp_flags, str(src_path), "-o", str(bin_path), *extra_libs]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"Compilation failed ({' '.join(cmd)}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return round(dt, 3), cmd


def run_benchmark(bin_path: Path, args: list[str]) -> tuple[float, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(THREADS)
    env["OMP_NUM_THREADS"] = str(THREADS)
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    t0 = time.perf_counter()
    res = subprocess.run([str(bin_path), *args], env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"Benchmark failed ({bin_path} {' '.join(args)}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return round(dt, 3), res.stdout


def geo_mean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0]
    if not pos:
        return 1.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def main() -> int:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    compilers = {
        "gcc": {"bin": "g++", "label": "g++ 13.3"},
        "clang": {"bin": "clang++", "label": "clang++ 18.1"},
    }

    for key, cfg in compilers.items():
        cfg["version"] = get_compiler_version(cfg["bin"])
        cfg["omp_flags"] = detect_omp_flags(cfg["bin"])
        print(f"[compiler] {key}: {cfg['version']} | omp_flags={cfg['omp_flags']}")

    benchmarks = [
        {
            "suite": "v5",
            "name": "v5_l2_dp_q8_q4",
            "src": SCRIPTS_DIR / "bench_v5.cpp",
            "libs": ["-lopenblas"],
            "flagship_impls": {"v5_q8_l2_dp", "v5_q4_avx2_dp"},
            "uses_argv_out": True,
        },
        {
            "suite": "v15",
            "name": "v15_bitnet_ternary",
            "src": SCRIPTS_DIR / "bench_v15_ternary.cpp",
            "libs": ["-lopenblas"],
            "flagship_impls": {"v15_bitnet_ternary"},
            "uses_argv_out": True,
        },
        {
            "suite": "v22",
            "name": "v22_avx2_sampler",
            "src": SCRIPTS_DIR / "bench_v22_sampler.cpp",
            "libs": [],
            "flagship_impls": {"v22_avx2_sampler_omp"},
            "uses_argv_out": False,
        },
    ]

    raw_outputs: dict[str, dict[str, dict[str, Any]]] = {b["suite"]: {} for b in benchmarks}
    compile_meta: dict[str, dict[str, Any]] = {b["suite"]: {} for b in benchmarks}

    for bench in benchmarks:
        suite = bench["suite"]
        for ckey, cfg in compilers.items():
            out_path = TMP_DIR / f"{suite}_{ckey}.json"
            if out_path.exists():
                out_path.unlink()
            bin_path = TMP_DIR / f"bench_{suite}_{ckey}"
            src_to_compile = (
                bench["src"] if bench["uses_argv_out"] else prepare_v22_source(ckey, out_path)
            )
            print(f"[compile] {suite} with {cfg['bin']} ...")
            compile_s, cmd = compile_binary(
                cfg["bin"], cfg["omp_flags"], src_to_compile, bin_path, bench["libs"]
            )
            print(f"[run]     {suite} ({ckey}, {THREADS}T) ...")
            run_args = [str(out_path)] if bench["uses_argv_out"] else []
            run_s, _stdout = run_benchmark(bin_path, run_args)
            if not out_path.exists():
                raise RuntimeError(f"Expected JSON output missing: {out_path}")
            data = json.loads(out_path.read_text(encoding="utf-8"))
            raw_outputs[suite][ckey] = data
            compile_meta[suite][ckey] = {
                "compile_sec": compile_s,
                "run_sec": run_s,
                "flags": BASE_FLAGS + cfg["omp_flags"] + bench["libs"],
                "binary_bytes": bin_path.stat().st_size,
            }

    # Verify 100% oracle pass on BOTH compilers across EVERY row (including baselines)
    total_verified_rows = {"gcc": 0, "clang": 0}
    all_oracle_passed = True
    for suite, by_comp in raw_outputs.items():
        for ckey, data in by_comp.items():
            items = data.get("results", [])
            if not items:
                raise RuntimeError(f"No results returned for {suite}/{ckey}")
            for row in items:
                ok = bool(row.get("verified", False)) and bool(row.get("finite_ok", True))
                if suite == "v22":
                    ok = ok and bool(row.get("top1_match", False)) and float(row.get("topk_id_agreement_pct", 0.0)) == 100.0
                if not ok:
                    all_oracle_passed = False
                    raise RuntimeError(f"Oracle verification FAILED in {suite}/{ckey}: {row}")
                total_verified_rows[ckey] += 1

    # Build flagship comparison rows
    comparison_rows: list[dict[str, Any]] = []
    suite_summaries: dict[str, dict[str, Any]] = {}

    for bench in benchmarks:
        suite = bench["suite"]
        gcc_rows = raw_outputs[suite]["gcc"]["results"]
        clang_rows = raw_outputs[suite]["clang"]["results"]

        def row_key(r: dict[str, Any]) -> tuple[str, str]:
            shape = str(r.get("shape") or r.get("workload"))
            impl = str(r.get("impl"))
            return (shape, impl)

        gcc_map = {row_key(r): r for r in gcc_rows}
        clang_map = {row_key(r): r for r in clang_rows}

        suite_ratios: list[float] = []
        clang_wins = 0
        gcc_wins = 0

        for r_gcc in gcc_rows:
            shape, impl = row_key(r_gcc)
            if impl not in bench["flagship_impls"]:
                continue
            r_clang = clang_map.get((shape, impl))
            if r_clang is None:
                raise RuntimeError(f"Missing Clang row for {suite} {(shape, impl)}")

            gcc_ms = float(r_gcc["median_ms"])
            clang_ms = float(r_clang["median_ms"])
            ratio = gcc_ms / clang_ms if clang_ms > 0 else 1.0
            suite_ratios.append(ratio)
            if clang_ms < gcc_ms:
                clang_wins += 1
                winner = "clang++ 18.1"
            else:
                gcc_wins += 1
                winner = "g++ 13.3"

            is_v22 = suite == "v22"
            gcc_tp = float(r_gcc["tokens_per_sec"]) if is_v22 else float(r_gcc["gflops"])
            clang_tp = float(r_clang["tokens_per_sec"]) if is_v22 else float(r_clang["gflops"])
            err_key = "max_abs_err" if is_v22 else "nrmse"
            err_kind = "MaxAbs" if is_v22 else "NRMSE"
            gcc_err = float(r_gcc[err_key])
            clang_err = float(r_clang[err_key])

            entry: dict[str, Any] = {
                "suite": suite,
                "split": str(r_gcc.get("split") or "e2e"),
                "shape": shape,
                "impl": impl,
                "threads": THREADS,
                "gcc_ms": round(gcc_ms, 4),
                "clang_ms": round(clang_ms, 4),
                "median_ms": round(min(gcc_ms, clang_ms), 4),
                "clang_vs_gcc_speedup": round(ratio, 3),
                "faster_compiler": winner,
                "err_kind": err_kind,
                "gcc_err": gcc_err,
                "clang_err": clang_err,
                "gcc_verified": True,
                "clang_verified": True,
                "verified": True,
            }
            if is_v22:
                entry["gcc_tok_s"] = round(gcc_tp, 1)
                entry["clang_tok_s"] = round(clang_tp, 1)
                entry["tok_s"] = round(max(gcc_tp, clang_tp), 1)
                entry["max_abs_err"] = max(gcc_err, clang_err)
            else:
                entry["gcc_gflops"] = round(gcc_tp, 2)
                entry["clang_gflops"] = round(clang_tp, 2)
                entry["gflops"] = round(max(gcc_tp, clang_tp), 2)
                entry["nrmse"] = max(gcc_err, clang_err)

            comparison_rows.append(entry)

        suite_summaries[suite] = {
            "benchmark": bench["name"],
            "flagship_shapes_compared": len(suite_ratios),
            "geomean_clang_vs_gcc_speedup": round(geo_mean(suite_ratios), 3),
            "min_clang_vs_gcc_speedup": round(min(suite_ratios), 3),
            "max_clang_vs_gcc_speedup": round(max(suite_ratios), 3),
            "clang_wins": clang_wins,
            "gcc_wins": gcc_wins,
            "all_verified_both_compilers": True,
            "compile_meta": compile_meta[suite],
        }

    overall_geomean = round(geo_mean([r["clang_vs_gcc_speedup"] for r in comparison_rows]), 3)
    overall_clang_wins = sum(s["clang_wins"] for s in suite_summaries.values())
    overall_gcc_wins = sum(s["gcc_wins"] for s in suite_summaries.values())

    payload = {
        "track": "v28_compiler_matrix",
        "description": "Dual-Compiler Verification & Performance Matrix (GCC 13.3 vs Clang 18.1) across v5 (Q8/Q4 MatMul), v15 (BitNet 1.58b Ternary), and v22 (128K AVX2 Sampler)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "threads": THREADS,
        "compilers": {
            "gcc": {
                "command": compilers["gcc"]["bin"],
                "version": compilers["gcc"]["version"],
                "flags": BASE_FLAGS + compilers["gcc"]["omp_flags"],
                "verified_rows": total_verified_rows["gcc"],
            },
            "clang": {
                "command": compilers["clang"]["bin"],
                "version": compilers["clang"]["version"],
                "flags": BASE_FLAGS + compilers["clang"]["omp_flags"],
                "verified_rows": total_verified_rows["clang"],
            },
        },
        "all_verified": all_oracle_passed,
        "summary": {
            "total_flagship_comparisons": len(comparison_rows),
            "overall_geomean_clang_vs_gcc_speedup": overall_geomean,
            "clang_wins": overall_clang_wins,
            "gcc_wins": overall_gcc_wins,
            "suites": suite_summaries,
        },
        "results": comparison_rows,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Print concise summary table
    print("\n=== NorthStar-Kernel v28 Compiler Matrix: GCC 13.3 vs Clang 18.1 (4 Threads) ===")
    print(f"{'Suite':<6} {'Impl':<22} {'Shape':<24} {'GCC(ms)':>9} {'Clang(ms)':>10} {'Clang/GCC':>10} {'Winner':<12} {'Oracle'}")
    print("-" * 104)
    for r in comparison_rows:
        print(
            f"{r['suite']:<6} {r['impl']:<22} {r['shape']:<24} "
            f"{r['gcc_ms']:>9.4f} {r['clang_ms']:>10.4f} {r['clang_vs_gcc_speedup']:>9.3f}x "
            f"{r['faster_compiler']:<12} PASS"
        )
    print("-" * 104)
    print(
        f"Overall Geomean (Clang vs GCC): {overall_geomean:.3f}x | "
        f"Wins: Clang {overall_clang_wins} / GCC {overall_gcc_wins} | "
        f"Oracle Verified: {total_verified_rows['gcc']} GCC + {total_verified_rows['clang']} Clang (100% PASS)"
    )
    print(f"[OK] Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
