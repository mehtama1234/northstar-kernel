"""Verification & live benchmark suite for NorthStar-Kernel v5.0 Track 3 Graph Compiler.

Tests all 4 deterministic compiler passes (DCE, Horizontal Linear Fusion, Vertical
Epilogue Fusion, Hardware Lowering & Memory Planner), verifies numerical equivalence
between the unfused reference IR graph and the compiled fused execution plan backed by
`libnorthstar_kernel.so`, measures real wall-clock speedups, and writes verified results
to `results/leaderboard_v16_compiler.json`.
"""

from __future__ import annotations

from array import array
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import statistics
import time
from typing import Any

import northstar_kernel as nk
from northstar_kernel.compiler import (
    NorthStarCompiler,
    build_rmsnorm_swiglu_ir,
    build_transformer_block_ir,
    execute_unfused_reference,
    prepare_unfused_kernel_runner,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
LEADERBOARD_OUT = REPO_ROOT / "results" / "leaderboard_v16_compiler.json"


def _rand_f32(n: int, seed: int, scale: float = 0.2) -> array:
    rng = random.Random(seed)
    return array("f", ((rng.random() * 2.0 - 1.0) * scale for _ in range(n)))


def _make_transformer_weights(D: int, FFN: int, KVH: int, HD: int, seed: int = 42) -> dict[str, array]:
    kv_dim = KVH * HD
    inv_sqrt_d = 1.0 / math.sqrt(float(D))
    inv_sqrt_ffn = 1.0 / math.sqrt(float(FFN))
    return {
        "w_attn_norm": array("f", [1.0 + 0.05 * ((i % 7) - 3) for i in range(D)]),
        "w_q": _rand_f32(D * D, seed + 1, scale=inv_sqrt_d),
        "w_k": _rand_f32(kv_dim * D, seed + 2, scale=inv_sqrt_d),
        "w_v": _rand_f32(kv_dim * D, seed + 3, scale=inv_sqrt_d),
        "w_o": _rand_f32(D * D, seed + 4, scale=inv_sqrt_d),
        "w_ffn_norm": array("f", [1.0 + 0.05 * ((i % 5) - 2) for i in range(D)]),
        "w_gate": _rand_f32(FFN * D, seed + 5, scale=inv_sqrt_d),
        "w_up": _rand_f32(FFN * D, seed + 6, scale=inv_sqrt_d),
        "w_down": _rand_f32(D * FFN, seed + 7, scale=inv_sqrt_ffn),
    }


def _metrics(cand: array, ref: array) -> dict[str, float]:
    assert len(cand) == len(ref), f"Length mismatch: {len(cand)} != {len(ref)}"
    max_abs = 0.0
    sq_sum = 0.0
    dot = 0.0
    norm_c = 0.0
    norm_r = 0.0
    non_finite = 0
    for c, r in zip(cand, ref):
        if not (math.isfinite(c) and math.isfinite(r)):
            non_finite += 1
            continue
        diff = c - r
        ae = abs(diff)
        if ae > max_abs:
            max_abs = ae
        sq_sum += diff * diff
        dot += c * r
        norm_c += c * c
        norm_r += r * r
    rmse = math.sqrt(sq_sum / max(len(cand), 1))
    cos = dot / (math.sqrt(norm_c * norm_r) + 1e-30)
    return {
        "max_abs_err": max_abs,
        "rmse": rmse,
        "cosine_sim": cos,
        "nan_or_inf_count": non_finite,
    }


def _median_ms(fn, warmup: int = 2, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def test_rmsnorm_swiglu_fusion_pass_and_accuracy() -> dict[str, Any]:
    M, D = 16, 512
    graph = build_rmsnorm_swiglu_ir(M=M, D=D, eps=1e-5, include_dead_node=True)
    assert len(graph.nodes) == 5, f"Expected 5 unfused nodes, got {len(graph.nodes)}"

    weights = {"w_norm": array("f", [1.0 + 0.03 * ((i % 9) - 4) for i in range(D)])}
    inputs = {
        "x": _rand_f32(M * D, seed=1001, scale=0.8),
        "gate": _rand_f32(M * D, seed=1002, scale=0.8),
        "up": _rand_f32(M * D, seed=1003, scale=0.8),
    }

    compiler = NorthStarCompiler()
    plan = compiler.compile(graph, mode="exact_q8", weights=weights)

    # Verify pass reductions: 5 -> 4 (DCE) -> 4 (Horiz) -> 1 (FusedRMSNormSwiGLU)
    assert len(plan.compiled_graph.nodes) == 1
    assert plan.compiled_graph.nodes[0].op == "FusedRMSNormSwiGLU"
    assert plan.compiled_graph.nodes[0].attrs["unit_norm"] is False
    assert plan.compiled_graph.nodes[0].schedule["c_kernel"] == "ns_rmsnorm_swiglu"
    assert plan.memory_plan.dram_bytes_saved > 0

    ref_out = execute_unfused_reference(graph, inputs, weights)["out"]
    fused_out = plan.execute(inputs)["out"]
    m = _metrics(fused_out, ref_out)
    assert m["nan_or_inf_count"] == 0, f"Non-finite values in FusedRMSNormSwiGLU: {m}"
    assert m["max_abs_err"] < 1e-4, f"FusedRMSNormSwiGLU max_abs_err={m['max_abs_err']:.3e} >= 1e-4"
    assert m["cosine_sim"] > 0.999999, f"FusedRMSNormSwiGLU cos={m['cosine_sim']:.8f}"

    ref_ms = _median_ms(lambda: execute_unfused_reference(graph, inputs, weights), warmup=1, iters=5)
    fused_ms = _median_ms(lambda: plan.execute(inputs), warmup=3, iters=25)
    speedup = ref_ms / max(fused_ms, 1e-9)

    print(
        f"[PASS] RMSNorm+SwiGLU Fusion (M={M}, D={D}): "
        f"nodes {len(graph.nodes)}->{len(plan.compiled_graph.nodes)}, "
        f"DRAM -{plan.memory_plan.dram_reduction_pct:.1f}%, "
        f"max_abs_err={m['max_abs_err']:.2e}, cos={m['cosine_sim']:.7f}, "
        f"speedup={speedup:.1f}x ({ref_ms:.3f}ms -> {fused_ms:.3f}ms)"
    )
    return {
        "shape": {"M": M, "D": D},
        "nodes_before": len(graph.nodes),
        "nodes_after": len(plan.compiled_graph.nodes),
        "dram_before_bytes": plan.memory_plan.dram_before["total_dram_bytes"],
        "dram_after_bytes": plan.memory_plan.dram_after["total_dram_bytes"],
        "dram_bytes_saved": plan.memory_plan.dram_bytes_saved,
        "dram_reduction_pct": round(plan.memory_plan.dram_reduction_pct, 3),
        "accuracy": {
            "max_abs_err": float(f"{m['max_abs_err']:.6e}"),
            "rmse": float(f"{m['rmse']:.6e}"),
            "cosine_sim": round(m["cosine_sim"], 8),
            "nan_or_inf_count": m["nan_or_inf_count"],
        },
        "latency_ms": {
            "unfused_reference_ms": round(ref_ms, 4),
            "compiled_fused_ms": round(fused_ms, 4),
            "speedup_vs_unfused_reference": round(speedup, 2),
        },
        "verified": True,
    }


def test_transformer_block_compile_and_execute(
    M: int,
    D: int = 512,
    FFN: int = 1024,
    H: int = 8,
    KVH: int = 4,
    HD: int = 64,
    mode: str = "exact_q8",
) -> dict[str, Any]:
    graph = build_transformer_block_ir(
        M=M, D=D, FFN=FFN, H=H, KVH=KVH, HD=HD, include_dead_node=True
    )
    assert len(graph.nodes) == 17, f"Expected 17 unfused nodes, got {len(graph.nodes)}"

    weights = _make_transformer_weights(D=D, FFN=FFN, KVH=KVH, HD=HD, seed=2026 + M)
    inputs = {"x": _rand_f32(M * D, seed=3030 + M, scale=0.6)}

    compiler = NorthStarCompiler()
    plan = compiler.compile(graph, mode=mode, weights=weights)

    # Verify all 4 passes
    r_dce, r_horiz, r_vert, r_lower = plan.pass_records
    assert r_dce.pass_name == "dead_code_elimination"
    assert r_dce.metrics["removed_count"] == 1
    assert "dead_aux_silu" in r_dce.metrics["removed_nodes"]
    assert r_dce.nodes_before == 17 and r_dce.nodes_after == 16

    assert r_horiz.pass_name == "horizontal_linear_fusion"
    assert r_horiz.metrics["fused_qkv_count"] == 1
    assert r_horiz.metrics["fused_gate_up_count"] == 1
    assert r_horiz.nodes_before == 16 and r_horiz.nodes_after == 13

    assert r_vert.pass_name == "vertical_epilogue_fusion"
    assert r_vert.metrics["fused_swiglu_epilogue_count"] == 1
    assert r_vert.metrics["fused_linear_residual_count"] == 2
    assert r_vert.nodes_before == 13 and r_vert.nodes_after == 10

    assert r_lower.pass_name == "hardware_lowering_and_memory_planner"
    assert plan.schedule.tag == "bk128_bn32_pf8_ch1"
    assert plan.memory_plan.dram_bytes_saved > 0
    assert plan.memory_plan.activation_bytes_saved > 0
    assert plan.memory_plan.planned_workspace_bytes < plan.memory_plan.naive_workspace_bytes

    # Execute unfused reference, unfused C-kernel baseline, and compiled fused plan
    ref_out = execute_unfused_reference(graph, inputs, weights)["y"]
    unfused_kernel_run = prepare_unfused_kernel_runner(graph, weights, mode=mode)
    unfused_k_out = unfused_kernel_run(inputs)["y"]
    fused_out = plan.execute(inputs)["y"]

    m_vs_ref = _metrics(fused_out, ref_out)
    m_vs_unfused_k = _metrics(fused_out, unfused_k_out)

    assert m_vs_ref["nan_or_inf_count"] == 0, f"NaN/Inf in compiled output ({mode}, M={M})"
    assert m_vs_unfused_k["nan_or_inf_count"] == 0

    # Fusion equivalence: compiled fused plan must match unfused C-kernel output to FP32 tolerance
    assert m_vs_unfused_k["max_abs_err"] < 1e-4, (
        f"Fusion mismatch vs unfused kernels ({mode}, M={M}): max_abs={m_vs_unfused_k['max_abs_err']:.3e}"
    )
    assert m_vs_unfused_k["cosine_sim"] > 0.999999, (
        f"Fusion cosine mismatch ({mode}, M={M}): cos={m_vs_unfused_k['cosine_sim']:.8f}"
    )

    # End-to-end accuracy vs FP64 unfused reference
    if mode == "exact_q8":
        assert m_vs_ref["cosine_sim"] > 0.9999, (
            f"exact_q8 M={M} cosine_sim={m_vs_ref['cosine_sim']:.6f} <= 0.9999"
        )
    else:
        assert m_vs_ref["cosine_sim"] > 0.98, (
            f"fast_q4 M={M} cosine_sim={m_vs_ref['cosine_sim']:.6f} <= 0.98"
        )

    # Measure real wall-clock latencies
    ref_iters = 3 if M == 1 else 1
    ref_warmup = 1 if M == 1 else 0
    ref_ms = _median_ms(
        lambda: execute_unfused_reference(graph, inputs, weights),
        warmup=ref_warmup,
        iters=ref_iters,
    )
    unfused_k_ms = _median_ms(lambda: unfused_kernel_run(inputs), warmup=3, iters=15)
    fused_ms = _median_ms(lambda: plan.execute(inputs), warmup=3, iters=15)

    speedup_vs_ref = ref_ms / max(fused_ms, 1e-9)
    speedup_vs_unfused_k = unfused_k_ms / max(fused_ms, 1e-9)

    print(
        f"[PASS] TransformerBlock M={M:2d} mode={mode:8s}: "
        f"nodes {len(graph.nodes)}->{len(plan.compiled_graph.nodes)}, "
        f"DRAM -{plan.memory_plan.dram_reduction_pct:.2f}% "
        f"(act -{plan.memory_plan.activation_reduction_pct:.1f}%), "
        f"cos_vs_ref={m_vs_ref['cosine_sim']:.6f}, "
        f"fusion_err={m_vs_unfused_k['max_abs_err']:.2e}, "
        f"fused={fused_ms:.3f}ms "
        f"({speedup_vs_ref:.1f}x vs py-ref, {speedup_vs_unfused_k:.2f}x vs unfused-C)"
    )

    return {
        "shape": {"M": M, "D": D, "FFN": FFN, "H": H, "KVH": KVH, "HD": HD},
        "mode": mode,
        "compiler_summary": plan.summary(),
        "accuracy_vs_unfused_reference": {
            "max_abs_err": float(f"{m_vs_ref['max_abs_err']:.6e}"),
            "rmse": float(f"{m_vs_ref['rmse']:.6e}"),
            "cosine_sim": round(m_vs_ref["cosine_sim"], 8),
            "nan_or_inf_count": m_vs_ref["nan_or_inf_count"],
        },
        "fusion_equivalence_vs_unfused_kernels": {
            "max_abs_err": float(f"{m_vs_unfused_k['max_abs_err']:.6e}"),
            "rmse": float(f"{m_vs_unfused_k['rmse']:.6e}"),
            "cosine_sim": round(m_vs_unfused_k["cosine_sim"], 8),
            "nan_or_inf_count": m_vs_unfused_k["nan_or_inf_count"],
        },
        "latency_ms": {
            "unfused_reference_ms": round(ref_ms, 4),
            "unfused_kernels_ms": round(unfused_k_ms, 4),
            "compiled_fused_ms": round(fused_ms, 4),
            "speedup_vs_unfused_reference": round(speedup_vs_ref, 2),
            "speedup_vs_unfused_kernels": round(speedup_vs_unfused_k, 3),
        },
        "verified": True,
    }


def main() -> None:
    print(
        f"NorthStar-Kernel v5.0 Graph Fusion Compiler Suite "
        f"(lib={nk.version()}, threads={nk.num_threads()})"
    )
    t_start = time.perf_counter()

    rmsnorm_swiglu_res = test_rmsnorm_swiglu_fusion_pass_and_accuracy()

    benchmarks: list[dict[str, Any]] = []
    for M in (1, 16):
        for mode in ("exact_q8", "fast_q4"):
            benchmarks.append(
                test_transformer_block_compile_and_execute(
                    M=M, D=512, FFN=1024, H=8, KVH=4, HD=64, mode=mode
                )
            )

    total_sec = time.perf_counter() - t_start

    # Summarize headline metrics
    exact_m1 = next(b for b in benchmarks if b["shape"]["M"] == 1 and b["mode"] == "exact_q8")
    exact_m16 = next(b for b in benchmarks if b["shape"]["M"] == 16 and b["mode"] == "exact_q8")
    fast_m1 = next(b for b in benchmarks if b["shape"]["M"] == 1 and b["mode"] == "fast_q4")
    fast_m16 = next(b for b in benchmarks if b["shape"]["M"] == 16 and b["mode"] == "fast_q4")

    report = {
        "benchmark": "NorthStar-Kernel v5.0 Track 3 — Declarative Transformer IR & Graph Fusion Compiler",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "northstar_lib_version": nk.version(),
            "openmp_threads": nk.num_threads(),
        },
        "v13_champion_schedule": exact_m1["compiler_summary"]["schedule"],
        "headline": {
            "transformer_nodes_before": exact_m1["compiler_summary"]["nodes_before"],
            "transformer_nodes_after": exact_m1["compiler_summary"]["nodes_after"],
            "transformer_node_reduction_pct": exact_m1["compiler_summary"]["node_reduction_pct"],
            "rmsnorm_swiglu_nodes_before": rmsnorm_swiglu_res["nodes_before"],
            "rmsnorm_swiglu_nodes_after": rmsnorm_swiglu_res["nodes_after"],
            "rmsnorm_swiglu_max_abs_err": rmsnorm_swiglu_res["accuracy"]["max_abs_err"],
            "exact_q8_m1_cosine_sim": exact_m1["accuracy_vs_unfused_reference"]["cosine_sim"],
            "exact_q8_m16_cosine_sim": exact_m16["accuracy_vs_unfused_reference"]["cosine_sim"],
            "fast_q4_m1_speedup_vs_ref": fast_m1["latency_ms"]["speedup_vs_unfused_reference"],
            "fast_q4_m16_speedup_vs_ref": fast_m16["latency_ms"]["speedup_vs_unfused_reference"],
            "fast_q4_m1_speedup_vs_unfused_c": fast_m1["latency_ms"]["speedup_vs_unfused_kernels"],
            "fast_q4_m16_speedup_vs_unfused_c": fast_m16["latency_ms"]["speedup_vs_unfused_kernels"],
            "all_tests_passed": True,
            "total_suite_wall_sec": round(total_sec, 3),
        },
        "rmsnorm_swiglu_subgraph": rmsnorm_swiglu_res,
        "transformer_block_benchmarks": benchmarks,
    }

    LEADERBOARD_OUT.parent.mkdir(parents=True, exist_ok=True)
    LEADERBOARD_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] All graph compiler tests passed in {total_sec:.2f}s -> {LEADERBOARD_OUT}")


if __name__ == "__main__":
    main()
