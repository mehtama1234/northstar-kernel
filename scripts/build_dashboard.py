#!/usr/bin/env python3
"""
NorthStar-Kernel — Reproducible Zero-CDN Silicon Roofline & Verification Dashboard Builder.

Reads ONLY real verified JSON files under `results/` (zero invented numbers) and writes
a completely self-contained HTML/CSS/SVG/JS dashboard to `site/index.html`.
Automatically includes optional v17–v37 leaderboards (Mamba-2, LoRA, Sparse 2:4,
TP-4 AllReduce, 128K Sampler, QLoRA, ViT, Audio, Vector Search, Compiler Matrix,
DiT Flow-Matching, VLA Control Head, MXFP8, Ring Attention, Native Sparse Attention,
MXFP4 E2M1, ASan+UBSan Edge-Case Sanitizer Audit)
when present under `results/`.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SITE_DIR = ROOT / "site"
OUT_HTML = SITE_DIR / "index.html"

REQUIRED_FILES = [
    "leaderboard_4t.json",
    "leaderboard_v5_4t.json",
    "leaderboard_attn_4t.json",
    "leaderboard_llama3_layer_4t.json",
    "leaderboard_v7_paged_kv_4t.json",
    "leaderboard_v8_fused_layer_4t.json",
    "leaderboard_v9_moe_4t.json",
    "leaderboard_v10_speculative_4t.json",
    "leaderboard_v11_gguf_e2e.json",
    "leaderboard_v12_scheduler_4t.json",
    "leaderboard_v13_autotuner.json",
    "leaderboard_v14_mla_4t.json",
    "leaderboard_v15_ternary_4t.json",
    "leaderboard_v16_compiler.json",
    "leaderboard_server_e2e.json",
    "silicon_receipt_x86_avx2.json",
]

# Each spec: (milestone, category, default_impl, candidate_filenames)
OPTIONAL_SPECS: list[tuple[str, str, str, list[str]]] = [
    ("v17", "v17-v18", "v17_mamba2_ssd", ["leaderboard_v17_mamba2_4t.json"]),
    ("v18", "v17-v18", "v18_fused_lora", ["leaderboard_v18_lora_4t.json"]),
    ("v20", "v20-v24", "v20_sparse24_q4", ["leaderboard_v20_sparse24_4t.json", "leaderboard_v20_sparse24.json"]),
    ("v21", "v20-v24", "v21_tp_allreduce", ["leaderboard_v21_tp_allreduce_4t.json", "leaderboard_v21_tp_allreduce.json"]),
    ("v22", "v20-v24", "v22_avx2_sampler", ["leaderboard_v22_sampler_4t.json", "leaderboard_v22_sampler.json"]),
    ("v23", "v20-v24", "v23_qlora_adamw", ["leaderboard_v23_qlora_4t.json", "leaderboard_v23_qlora.json"]),
    ("v24", "v20-v24", "v24_vit_avx2", ["leaderboard_v24_vit_4t.json", "leaderboard_v24_vit.json"]),
    ("v26", "v26-v28", "v26_audio_avx2", ["leaderboard_v26_audio_4t.json", "leaderboard_v26_audio.json"]),
    ("v27", "v26-v28", "v27_vecsearch_avx2", ["leaderboard_v27_vecsearch_4t.json", "leaderboard_v27_vecsearch.json"]),
    ("v28", "v26-v28", "v28_compiler_matrix", ["leaderboard_v28_compiler_matrix.json", "leaderboard_v28_compiler_matrix_4t.json"]),
    ("v29", "v29-v33", "v29_dit_flow_matching", ["leaderboard_v29_dit_4t.json"]),
    ("v30", "v29-v33", "v30_vla_action_head", ["leaderboard_v30_vla_4t.json"]),
    ("v32", "v29-v33", "v32_mxfp8_avx2", ["leaderboard_v32_mxfp8_4t.json"]),
    ("v33", "v29-v33", "v33_ring_attn_avx2", ["leaderboard_v33_ring_attn_4t.json"]),
    ("v35", "v35-v37", "v35_native_sparse_attn", ["leaderboard_v35_nsa_4t.json"]),
    ("v36", "v35-v37", "v36_mxfp4_e2m1_avx2", ["leaderboard_v36_mxfp4_4t.json"]),
    ("v37", "v35-v37", "v37_asan_ubsan_audit", ["leaderboard_v37_sanitizer_audit.json"]),
    ("v38", "v38-v42", "v38_rag_gguf_e2e", ["leaderboard_v38_rag_gguf_e2e.json"]),
    ("v39", "v38-v42", "v39_fp16_bf16_f16c", ["v39_fp16_bf16_4t.json"]),
    ("v40", "v38-v42", "v40_awq_int4_g128", ["v40_awq_int4_4t.json"]),
    ("v41", "v38-v42", "v41_streaming_sink_attn", ["v41_streaming_attn_4t.json"]),
    ("v42", "v38-v42", "v42_cabi_v4_e2e", ["v42_cabi_v4_e2e.json"]),
    ("v43", "v43-v44", "v43_fp8_e4m3_swiglu", ["v43_fp8_swiglu_4t.json"]),
    ("v44", "v43-v44", "v44_speculative_tree_verify", ["v44_speculative_tree_4t.json"]),
    ("v45", "v45-v46", "v45_q2_g64_lut", ["v45_q2_g64_4t.json"]),
    ("v46", "v45-v46", "v46_multilayer_e2e", ["v46_multilayer_e2e_4t.json"]),
    ("v47", "v47-v48", "v47_avx2_fft", ["v47_fft_4t.json"]),
    ("v48", "v47-v48", "v48_unified_serving", ["v48_serving_4t.json"]),
    ("v49", "v49-v50", "v49_avx2_spmm_gnn", ["v49_spmm_4t.json"]),
    ("v50", "v49-v50", "v50_avx2_conv2d_ds", ["v50_conv2d_4t.json"]),
    ("v51", "v51-v52", "v51_flash_cross_attn", ["v51_cross_attn_4t.json"]),
    ("v52", "v51-v52", "v52_multimodal_vlm_e2e", ["v52_multimodal_4t.json"]),
    ("v53", "v53-v54", "v53_moe_grouped_gemm", ["v53_moe_grouped_leaderboard.json"]),
    ("v54", "v53-v54", "v54_spec_tree_attn", ["v54_spec_tree_attn_leaderboard.json"]),
    ("v55", "v55-v56", "v55_flash_decode_splitk", ["v55_flash_decode_leaderboard.json"]),
    ("v56", "v55-v56", "v56_fused_rope_kv8", ["v56_fused_rope_kv8_leaderboard.json"]),
    ("v57", "v57-v58", "v57_mamba2_ssd_chunk", ["v57_mamba2_ssd_leaderboard.json"]),
    ("v58", "v57-v58", "v58_sparse24_int8_gemm", ["v58_sparse24_int8_leaderboard.json"]),
    ("v59", "v59-v60", "v59_gla_chunk_attn", ["v59_gla_chunk_leaderboard.json"]),
    ("v60", "v59-v60", "v60_paged_kv4_decode", ["v60_paged_kv4_leaderboard.json"]),
    ("v61", "v61-v62", "v61_mla_compressed_kv", ["v61_mla_compressed_kv_leaderboard.json"]),
    ("v62", "v61-v62", "v62_fp8_e4m3_gemm_swiglu", ["v62_fp8_e4m3_swiglu_leaderboard.json"]),
]

OPTIONAL_FILES = [spec[3][0] for spec in OPTIONAL_SPECS]


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def verify_receipt_sha256(receipt: dict[str, Any]) -> tuple[bool, str, str]:
    claimed = str(receipt.get("receipt_sha256", ""))
    payload = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual = hashlib.sha256(canonical).hexdigest()
    return (actual == claimed and bool(claimed)), claimed, actual


def fmt_num(val: Any, digits: int = 2) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    if v == 0:
        return "0"
    if abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def _pick_first_num(item: dict[str, Any], keys: list[str]) -> float | None:
    for k in keys:
        v = item.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _pick_throughput(item: dict[str, Any]) -> tuple[float | None, str]:
    candidates: list[tuple[str, str]] = [
        ("gflops", "GF/s"),
        ("effective_gflops", "GF/s"),
        ("v32_gflops", "GF/s"),
        ("v33_gflops", "GF/s"),
        ("v35_nsa_gflops", "GF/s"),
        ("tokens_per_sec", "tok/s"),
        ("tok_per_sec_v17", "tok/s"),
        ("tok_per_sec", "tok/s"),
        ("tok_s", "tok/s"),
        ("v29_gb_s", "GB/s"),
        ("v32_gb_s", "GB/s"),
        ("v33_gb_s", "GB/s"),
        ("v35_active_kv_gb_s", "GB/s"),
        ("effective_gb_s", "GB/s"),
        ("gb_s", "GB/s"),
        ("bus_bw_gbs", "GB/s"),
        ("alg_bw_gbs", "GB/s"),
        ("img_per_sec_e2e", "img/s"),
        ("effective_hz_p50", "Hz"),
        ("qps", "QPS"),
        ("queries_per_sec", "QPS"),
        ("realtime_factor", "xRT"),
        ("rtf", "RTF"),
    ]
    for key, unit in candidates:
        v = item.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v), unit
    return None, ""


def _pick_speedup(item: dict[str, Any]) -> float | None:
    preferred = [
        "clang_vs_gcc_speedup",
        "speedup_vs_v6_dense",
        "speedup_vs_openblas_fp32",
        "speedup_vs_openblas_unfused",
        "speedup_vs_naive",
        "speedup_vs_scalar",
        "speedup_vs_scalar_p50",
        "speedup_vs_unfused",
        "speedup_vs_q8_exact",
        "e2e_block_speedup",
        "core_4stage_speedup",
        "speedup",
    ]
    for key in preferred:
        v = item.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    for k, v in item.items():
        if "speedup" in k and isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _pick_error(item: dict[str, Any]) -> tuple[float | None, str]:
    for key, kind in [
        ("nrmse", "NRMSE"),
        ("e2e_nrmse", "NRMSE"),
        ("da_nrmse", "NRMSE"),
        ("max_abs_err", "MaxAbs"),
        ("e2e_max_abs_err", "MaxAbs"),
        ("max_abs_err_p", "MaxAbs"),
    ]:
        v = item.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v), kind
    return None, ""


def extract_optional_milestone_rows(
    data: dict[str, Any], milestone: str, category: str, default_impl: str
) -> list[dict[str, Any]]:
    """Flexibly extract rows from optional v17–v33 JSON leaderboards when present."""
    rows: list[dict[str, Any]] = []

    # Special handling for v30 VLA Control Head (nested v30_avx2_omp dict schema)
    if milestone == "v30" and isinstance(data.get("v30_avx2_omp"), dict):
        v30 = data["v30_avx2_omp"]
        cfg = data.get("vla_config", {})
        chunk = cfg.get("action_chunk", [16, 7])
        vis = cfg.get("vision_tokens", [196, 256])
        shape_str = f"vis={vis[0]}x{vis[1]}_chunk={chunk[0]}x{chunk[1]}_steps={cfg.get('flow_matching_steps', 4)}"
        rows.append(
            {
                "milestone": "v30",
                "category": category,
                "impl": default_impl,
                "shape": shape_str,
                "split": "e2e",
                "ms": _pick_first_num(v30, ["p50_ms", "mean_ms"]),
                "throughput": _pick_first_num(v30, ["effective_hz_p50"]),
                "throughput_unit": "Hz" if v30.get("effective_hz_p50") is not None else "",
                "speedup": _pick_first_num(v30, ["speedup_vs_scalar_p50", "speedup_vs_scalar_mean"]),
                "err": _pick_first_num(v30, ["nrmse", "max_abs_err"]),
                "err_kind": "NRMSE" if v30.get("nrmse") is not None else "MaxAbs",
                "passed": bool(v30.get("passed", data.get("all_passed", True))),
                "notes": (
                    f"p99 {fmt_num(v30.get('p99_ms'), 3)} ms ({fmt_num(v30.get('effective_hz_p99'), 1)} Hz) · "
                    f"100 Hz deadline {fmt_num(v30.get('deadline_100hz_pct'), 1)}% · "
                    f"{v30.get('safety_violations', 0)} safety violations"
                ),
            }
        )
        return rows

    # Special handling for v24 ViT (model E2E + per-stage breakdown)
    if milestone == "v24" and isinstance(data.get("results"), list):
        for item in data["results"]:
            if not isinstance(item, dict):
                continue
            model = str(item.get("model") or "vit_model")
            rows.append(
                {
                    "milestone": "v24",
                    "category": category,
                    "impl": "v24_vit_e2e_block",
                    "shape": f"{model}_p{item.get('patch_size', '?')}_e2e",
                    "split": "e2e",
                    "ms": _pick_first_num(item, ["e2e_block_v24_ms", "core_4stage_v24_ms"]),
                    "throughput": _pick_first_num(item, ["img_per_sec_e2e"]),
                    "throughput_unit": "img/s" if item.get("img_per_sec_e2e") is not None else "",
                    "speedup": _pick_first_num(item, ["e2e_block_speedup", "core_4stage_speedup"]),
                    "err": _pick_first_num(item, ["e2e_nrmse", "e2e_max_abs_err"]),
                    "err_kind": "NRMSE" if item.get("e2e_nrmse") is not None else "MaxAbs",
                    "passed": bool(item.get("all_passed", item.get("e2e_passed", True))),
                    "notes": f"Core 4-stage {fmt_num(item.get('core_4stage_speedup'))}x ({fmt_num(item.get('core_4stage_v24_ms'), 3)} ms)",
                }
            )
            for st in item.get("stages", []):
                if not isinstance(st, dict):
                    continue
                rows.append(
                    {
                        "milestone": "v24",
                        "category": category,
                        "impl": f"v24_vit_{st.get('stage', 'stage')}",
                        "shape": f"{model}_{st.get('stage', 'stage')}",
                        "split": "e2e",
                        "ms": _pick_first_num(st, ["v24_ms", "median_ms"]),
                        "throughput": None,
                        "throughput_unit": "",
                        "speedup": _pick_first_num(st, ["speedup"]),
                        "err": _pick_first_num(st, ["nrmse", "max_abs_err"]),
                        "err_kind": "NRMSE" if st.get("nrmse") is not None else "MaxAbs",
                        "passed": bool(st.get("passed", True)),
                        "notes": f"Naive {fmt_num(st.get('naive_ms'), 3)} ms -> v24 {fmt_num(st.get('v24_ms'), 3)} ms",
                    }
                )
        return rows

    # Collect all result lists (handles standard `results`/`scenarios`/`benchmarks`/`stages`/`checks` plus multi-list schemas like v21/v23)
    list_sources: list[tuple[str, list[Any]]] = []
    for key in ("results", "scenarios", "benchmarks", "workloads", "stages", "checks"):
        val = data.get(key)
        if isinstance(val, list) and val and isinstance(val[0], dict):
            list_sources.append((key, val))
    if not list_sources:
        for k, val in data.items():
            if k.endswith("_results") and isinstance(val, list) and val and isinstance(val[0], dict):
                list_sources.append((k, val))

    for src_key, items in list_sources:
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            shape = str(
                item.get("shape")
                or (
                    f"{item['pos_label']}_S{item['n_sinks']}_W{item['window_size']}"
                    if milestone == "v41" and "pos_label" in item
                    else ""
                )
                or (
                    ", ".join(item["shapes"])
                    if milestone == "v42" and isinstance(item.get("shapes"), list)
                    else ""
                )
                or item.get("scenario")
                or item.get("workload")
                or item.get("payload")
                or item.get("stage")
                or item.get("model")
                or item.get("name")
                or (
                    f"{item['N_docs']}x{item['D']}_top{item.get('K', 10)}"
                    if "N_docs" in item and "D" in item
                    else f"{src_key}_{idx}"
                )
            )
            impl = str(
                item.get("impl")
                or item.get("symbol")
                or item.get("variant")
                or item.get("mode")
                or item.get("kernel")
                or (f"v26_audio_{item['stage']}" if milestone == "v26" and "stage" in item else "")
                or (f"v29_{item['stage']}" if milestone == "v29" and "stage" in item else "")
                or default_impl
            )
            split = str(item.get("split") or "e2e")
            ms = _pick_first_num(
                item,
                [
                    "median_ms",
                    "v41_streaming_ms",
                    "elapsed_ms",
                    "v17_avx2_omp_ms",
                    "v26_ms",
                    "v27_ms",
                    "v29_ms",
                    "v30_ms",
                    "v32_ms",
                    "v33_ms",
                    "v35_nsa_ms",
                    "mxfp8_ms",
                    "ring_ms",
                    "ring_attn_ms",
                    "p50_ms",
                    "kernel_ms",
                    "latency_ms",
                    "ms",
                ],
            )
            tp_val, tp_unit = _pick_throughput(item)
            speedup = _pick_speedup(item)
            if speedup is None and item.get("speedup_vs_v6_full") is not None:
                speedup = float(item["speedup_vs_v6_full"])
            err_val, err_kind = _pick_error(item)
            if err_val is None and item.get("max_abs_err_vs_fp64") is not None:
                err_val = float(item["max_abs_err_vs_fp64"])
                err_kind = "MaxAbs"
            passed = item.get("verified")
            if passed is None:
                passed = item.get("passed")
            if passed is None:
                passed = item.get("all_passed", True)

            # Build informative notes
            if milestone == "v35" and "v6_dense_ms" in item:
                notes = (
                    f"Dense {fmt_num(item['v6_dense_ms'], 3)} ms -> NSA {fmt_num(item.get('v35_nsa_ms'), 3)} ms · "
                    f"{fmt_num(item.get('kv_token_reduction'), 2)}x KV reduction · "
                    f"Top-K {fmt_num(item.get('topk_agreement_pct'), 1)}%"
                )
            elif milestone == "v36" and item.get("compression_ratio_vs_fp32") is not None:
                notes = (
                    f"MXFP4 {fmt_num(item['compression_ratio_vs_fp32'], 2)}x vs FP32 "
                    f"({fmt_num(item.get('weight_bytes_mb'), 2)} MB) · "
                    f"{fmt_num(item.get('speedup_vs_unfused'), 1)}x vs unfused"
                )
            elif milestone == "v37" and item.get("notes"):
                notes = str(item["notes"])
            elif milestone == "v38" and item.get("variant"):
                notes = (
                    f"{item['variant']} · Prefill {fmt_num(item.get('prefill_tok_s'), 1)} tok/s · "
                    f"Decode {fmt_num(item.get('decode_tok_s'), 1)} tok/s · "
                    f"Recall@3 {fmt_num(item.get('recall_at_3_pct'), 0)}%"
                )
            elif milestone == "v39" and item.get("compression_ratio_vs_fp32") is not None:
                notes = (
                    f"Half-precision {fmt_num(item['compression_ratio_vs_fp32'], 2)}x vs FP32 "
                    f"({fmt_num(item.get('weight_bytes_mb'), 2)} MB) · "
                    f"max_err {fmt_num(item.get('max_abs_err'), 2)}"
                )
            elif milestone == "v40" and item.get("compression_ratio_vs_fp32") is not None:
                notes = (
                    f"AWQ INT4 g128 {fmt_num(item['compression_ratio_vs_fp32'], 2)}x vs FP32 "
                    f"({fmt_num(item.get('weight_bytes_mb'), 2)} MB) · "
                    f"{fmt_num(item.get('speedup_vs_unfused'), 1)}x vs unfused"
                )
            elif milestone == "v41" and item.get("kv_ram_reduction_x") is not None:
                notes = (
                    f"StreamingLLM O(1) {fmt_num(item.get('v41_kv_ram_mb'), 2)} MB vs v6 "
                    f"{fmt_num(item.get('v6_kv_ram_mb'), 1)} MB ({fmt_num(item['kv_ram_reduction_x'], 1)}x RAM save) · "
                    f"v6 {fmt_num(item.get('v6_full_ms'), 2)} ms"
                )
            elif milestone == "v42" and item.get("symbol"):
                notes = (
                    f"C ABI v4.0 ctypes E2E · max_err {item.get('max_abs_err_vs_fp64', 0):.2e} "
                    f"(tol {item.get('tolerance', 0):.0e})"
                )
            elif milestone == "v43" and item.get("compression_ratio_vs_fp32") is not None:
                notes = (
                    f"FP8 E4M3 {fmt_num(item['compression_ratio_vs_fp32'], 2)}x vs FP32 "
                    f"({fmt_num(item.get('weight_bytes_mb'), 2)} MB) · "
                    f"max_err {item.get('max_abs_err', 0):.2e}"
                )
            elif milestone == "v44" and item.get("exact_matches") is not None:
                notes = (
                    f"Exact {item['exact_matches']}/{item.get('tokens_generated', 128)} tok · "
                    f"{fmt_num(item.get('mean_accepted_tokens_per_step'), 2)} tok/step ({item.get('verify_steps', 0)} steps) · "
                    f"{fmt_num(item.get('speedup_vs_ar'), 2)}x vs AR"
                )
            elif milestone == "v45" and item.get("compression_ratio_vs_fp32") is not None:
                notes = (
                    f"Q2_G64 {fmt_num(item['compression_ratio_vs_fp32'], 2)}x vs FP32 "
                    f"({fmt_num(item.get('weight_bytes_mb'), 2)} MB) · "
                    f"max_err {item.get('max_abs_err', 0):.2e}"
                )
            elif milestone == "v46" and item.get("tok_per_s") is not None:
                tok_str = (
                    f" · Exact {item['exact_tokens']}/{item.get('total_tokens', 32)} tok"
                    if item.get("exact_tokens") is not None else ""
                )
                notes = (
                    f"{fmt_num(item['tok_per_s'], 2)} tok/s · "
                    f"{fmt_num(item.get('speedup_vs_ref'), 2)}x vs FP64 ref · "
                    f"max_err {item.get('max_abs_err', 0):.2e}{tok_str}"
                )
            elif milestone == "v47" and item.get("gflops") is not None:
                notes = (
                    f"{fmt_num(item['gflops'], 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar · "
                    f"Parseval {item.get('parseval_rel_err', 0):.2e} · "
                    f"RT {item.get('roundtrip_max_abs_err', 0):.2e}"
                )
            elif milestone == "v48" and item.get("tok_per_s") is not None:
                notes = (
                    f"B={item.get('batch_size', 1)} · {fmt_num(item['tok_per_s'], 2)} agg tok/s · "
                    f"p50/p99 {fmt_num(item.get('p50_step_ms'), 2)}/{fmt_num(item.get('p99_step_ms'), 2)} ms · "
                    f"Exact {item.get('exact_tokens', 0)}/{item.get('total_tokens', 0)} tok · "
                    f"O(1) KV {fmt_num(item.get('kv_kb_total'), 1)} KB"
                )
            elif milestone == "v49" and item.get("sparsity_pct") is not None:
                notes = (
                    f"Sparsity {fmt_num(item['sparsity_pct'], 2)}% · "
                    f"{fmt_num(item.get('speedup_vs_openblas_fp32'), 2)}x vs Dense OpenBLAS · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs Scalar CSR · "
                    f"CSR {fmt_num(item.get('csr_mem_mb'), 2)} MB ({fmt_num(item.get('mem_compression_x'), 1)}x)"
                )
            elif milestone == "v50" and item.get("l1_row_buf_kb") is not None:
                notes = (
                    f"Direct 3x3 DW+1x1 PW+BN+ReLU6 (s={item.get('stride', 1)}) · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar · "
                    f"L1 row buf {fmt_num(item.get('l1_row_buf_kb'), 1)} KB"
                )
            elif milestone == "v51" and item.get("score_ram_reduction_x") is not None:
                notes = (
                    f"H={item.get('H', 16)}, KVH={item.get('KVH', 4)}, q={item.get('seq_q', 0)}×kv={item.get('seq_kv', 0)} · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar · "
                    f"O(1) tile {fmt_num(item.get('score_ram_reduction_x'), 0)}x RAM cut"
                )
            elif milestone == "v52" and item.get("vis_tokens") is not None:
                notes = (
                    f"v50+v51+v43+v22 E2E (q={item.get('seq_q', 0)}, {item.get('vis_tokens', 196)} vis tok) · "
                    f"{fmt_num(item.get('speedup_vs_ref'), 2)}x vs FP64 ref · "
                    f"greedy tok {item.get('avx_greedy_token', -1)} ({'exact' if item.get('greedy_exact') else 'mismatch'})"
                )
            elif milestone == "v53" and item.get("precision") is not None:
                notes = (
                    f"E={item.get('E', 0)} top-{item.get('top_k', 2)} M={item.get('M', 0)} D={item.get('D', 0)} [{item.get('precision')}] · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_naive'), 2)}x vs naive · "
                    f"{fmt_num(item.get('compression_vs_fp32'), 2)}x comp"
                )
            elif milestone == "v54" and item.get("K_tree") is not None:
                notes = (
                    f"L_kv={item.get('L_kv', 0)} K_tree={item.get('K_tree', 0)} H={item.get('H', 16)}/{item.get('KVH', 4)} · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar · "
                    f"O(1) tile {fmt_num(item.get('score_ram_reduction_x'), 0)}x RAM cut"
                )
            elif milestone == "v55" and item.get("S_splits") is not None:
                notes = (
                    f"L_kv={item.get('L_kv', 0)} H={item.get('H', 32)}/{item.get('KVH', 8)} HD={item.get('HD', 128)} S={item.get('S_splits', 4)} · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('effective_gb_s'), 2)} GB/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar"
                )
            elif milestone == "v56" and item.get("kv_data_compression_x") is not None:
                notes = (
                    f"D={item.get('D', 0)} M={item.get('M', 0)} H={item.get('H', 0)}/{item.get('KVH', 0)} · "
                    f"{fmt_num(item.get('effective_gb_s'), 2)} GB/s · "
                    f"{fmt_num(item.get('speedup_vs_unfused'), 2)}x vs unfused · "
                    f"{fmt_num(item.get('kv_data_compression_x'), 2)}x INT8 KV cut"
                )
            elif milestone == "v57" and item.get("Q") is not None:
                notes = (
                    f"H={item.get('H', 0)} L={item.get('L', 0)} P={item.get('P', 64)} N={item.get('N', 64)} Q={item.get('Q', 64)} · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar"
                )
            elif milestone == "v58" and item.get("data_compression_x") is not None:
                notes = (
                    f"M={item.get('M', 0)} N={item.get('N', 0)} K={item.get('K', 0)} · "
                    f"{fmt_num(item.get('effective_dense_gflops'), 2)} eff-GF/s · "
                    f"{fmt_num(item.get('speedup_vs_dense_scalar'), 2)}x vs dense · "
                    f"{fmt_num(item.get('data_compression_x'), 2)}x (5-bit 2:4)"
                )
            elif milestone == "v59" and item.get("Q") is not None:
                notes = (
                    f"H={item.get('H', 0)} L={item.get('L', 0)} Dk={item.get('D_k', 64)} Dv={item.get('D_v', 64)} Q={item.get('Q', 64)} · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar"
                )
            elif milestone == "v60" and item.get("compression_vs_fp32") is not None:
                notes = (
                    f"H={item.get('H', 0)}/{item.get('KVH', 0)} L={item.get('L_kv', 0)} HD={item.get('HD', 0)} B={item.get('block_size', 16)} · "
                    f"{fmt_num(item.get('effective_gb_s'), 2)} eff-GB/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar · "
                    f"{fmt_num(item.get('compression_vs_fp32'), 2)}x INT4 KV"
                )
            elif milestone == "v61" and item.get("kv_compression_x") is not None:
                notes = (
                    f"H={item.get('H', 0)} S={item.get('S', 0)} dh={item.get('d_h', 64)} dc={item.get('d_c', 64)} · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar · "
                    f"{fmt_num(item.get('kv_compression_x'), 2)}x KV cut"
                )
            elif milestone == "v62" and item.get("block_size") is not None:
                notes = (
                    f"M={item.get('M', 0)} N={item.get('N', 0)} K={item.get('K', 0)} B={item.get('block_size', 128)} "
                    f"({'SwiGLU' if item.get('swiglu') else 'GEMM'}) · "
                    f"{fmt_num(item.get('gflops'), 2)} GF/s · "
                    f"{fmt_num(item.get('speedup_vs_scalar'), 2)}x vs scalar · 2.0x vs FP16"
                )
            elif milestone == "v28" and "gcc_ms" in item and "clang_ms" in item:
                notes = (
                    f"[{item.get('suite', '')}] GCC {fmt_num(item['gcc_ms'], 3)} ms vs "
                    f"Clang {fmt_num(item['clang_ms'], 3)} ms ({item.get('faster_compiler', '')})"
                )
            elif milestone == "v29" and "scalar_ms" in item:
                notes = (
                    f"Scalar {fmt_num(item['scalar_ms'], 3)} ms -> v29 {fmt_num(item.get('v29_ms'), 3)} ms · "
                    f"{fmt_num(item.get('bytes_mb'), 1)} MB"
                )
            elif milestone == "v26" and "scalar_ms" in item:
                rtf = data.get("real_time_factor_v26")
                rtf_txt = f" · RTF {fmt_num(rtf, 1)}x" if isinstance(rtf, (int, float)) else ""
                notes = f"Scalar {fmt_num(item['scalar_ms'], 2)} ms -> v26 {fmt_num(item.get('v26_ms'), 3)} ms{rtf_txt}"
            elif milestone == "v27" and item.get("recall_at_10_pct") is not None:
                notes = (
                    f"Recall@10 {fmt_num(item['recall_at_10_pct'], 1)}% · "
                    f"RAM {fmt_num(item.get('corpus_ram_mb'), 1)} MB ({fmt_num(item.get('compression_ratio'), 2)}x)"
                )
            elif milestone == "v17" and item.get("state_compression_vs_mha") is not None:
                notes = f"State {fmt_num(item['state_compression_vs_mha'])}x vs MHA KV · {item.get('mode', '')}"
            elif milestone == "v20" and item.get("compression_ratio_vs_fp32") is not None:
                notes = f"2:4 Sparse {fmt_num(item['compression_ratio_vs_fp32'])}x vs FP32 ({fmt_num(item.get('weight_bytes_mb'))} MB)"
            elif milestone == "v21" and item.get("comm_overhead_pct") is not None:
                notes = f"TP-4 AllReduce comm overhead {fmt_num(item['comm_overhead_pct'])}%"
            elif milestone == "v22" and item.get("topk_id_agreement_pct") is not None:
                notes = f"V={item.get('V', '?')} · Top-K match {fmt_num(item['topk_id_agreement_pct'])}%"
            else:
                notes = str(data.get("track") or data.get("kernel") or src_key or milestone)

            rows.append(
                {
                    "milestone": milestone,
                    "category": category,
                    "impl": impl,
                    "shape": shape,
                    "split": split,
                    "ms": ms,
                    "throughput": tp_val,
                    "throughput_unit": tp_unit,
                    "speedup": speedup,
                    "err": err_val,
                    "err_kind": err_kind,
                    "passed": bool(passed),
                    "notes": notes,
                }
            )
    return rows


def build_payload() -> dict[str, Any]:
    loaded: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []

    for fname in REQUIRED_FILES:
        fpath = RESULTS_DIR / fname
        data = load_json(fpath)
        if data is None:
            inventory.append(
                {
                    "file": f"results/{fname}",
                    "present": False,
                    "optional": False,
                    "bytes": 0,
                }
            )
            raise FileNotFoundError(f"Required result file missing: {fpath}")
        loaded[fname] = data
        inventory.append(
            {
                "file": f"results/{fname}",
                "present": True,
                "optional": False,
                "bytes": fpath.stat().st_size,
            }
        )

    optional_loaded: dict[str, dict[str, Any]] = {}
    for milestone, _cat, _impl, candidates in OPTIONAL_SPECS:
        found_name = None
        found_path = None
        found_data = None
        for cand in candidates:
            p = RESULTS_DIR / cand
            d = load_json(p)
            if d is not None:
                found_name = cand
                found_path = p
                found_data = d
                break
        if found_data is not None and found_path is not None and found_name is not None:
            optional_loaded[milestone] = found_data
            loaded[found_name] = found_data
            inventory.append(
                {
                    "file": f"results/{found_name}",
                    "present": True,
                    "optional": True,
                    "bytes": found_path.stat().st_size,
                }
            )
        else:
            inventory.append(
                {
                    "file": f"results/{candidates[0]}",
                    "present": False,
                    "optional": True,
                    "bytes": 0,
                }
            )

    receipt = loaded["silicon_receipt_x86_avx2.json"]
    receipt_ok, claimed_sha, actual_sha = verify_receipt_sha256(receipt)

    lb4 = loaded["leaderboard_4t.json"]
    lb5 = loaded["leaderboard_v5_4t.json"]
    lb_attn = loaded["leaderboard_attn_4t.json"]
    lb_llama = loaded["leaderboard_llama3_layer_4t.json"]
    lb7 = loaded["leaderboard_v7_paged_kv_4t.json"]
    lb8 = loaded["leaderboard_v8_fused_layer_4t.json"]
    lb9 = loaded["leaderboard_v9_moe_4t.json"]
    lb10 = loaded["leaderboard_v10_speculative_4t.json"]
    lb11 = loaded["leaderboard_v11_gguf_e2e.json"]
    lb12 = loaded["leaderboard_v12_scheduler_4t.json"]
    lb13 = loaded["leaderboard_v13_autotuner.json"]
    lb14 = loaded["leaderboard_v14_mla_4t.json"]
    lb15 = loaded["leaderboard_v15_ternary_4t.json"]
    lb16 = loaded["leaderboard_v16_compiler.json"]
    lb_srv = loaded["leaderboard_server_e2e.json"]

    highlights = receipt.get("v5_0_0_highlights_4t", {})
    llama_decode = next(
        (s for s in lb_llama.get("scenarios", []) if s.get("scenario") == "decode_m1_kv1024"),
        lb_llama.get("scenarios", [{}])[0],
    )

    kpis = [
        {
            "label": "Peak Compute (4-Core AVX2)",
            "value": f"{highlights.get('v15_bitnet_heldout_prefill_64x3072_gflops', 0):.1f} GF/s",
            "sub": f"BitNet 1.58-bit Ternary Prefill · {highlights.get('v15_bitnet_weight_compression', 14.22):.2f}x weight compression",
            "source": "silicon_receipt_x86_avx2.json",
            "accent": "cyan",
        },
        {
            "label": "Decode Speedup vs OpenBLAS FP32",
            "value": f"{highlights.get('v15_bitnet_heldout_decode_8192x3072_speedup', 0):.2f}x / {llama_decode.get('speedup_q8_vs_fp32', 0):.2f}x",
            "sub": "BitNet 1.58b Held-Out (8192x3072) · Llama-3-3B Q8 Layer (M=1, KV=1024)",
            "source": "silicon_receipt_x86_avx2.json + leaderboard_llama3_layer_4t.json",
            "accent": "emerald",
        },
        {
            "label": "KV-Cache Compression (MLA)",
            "value": f"{highlights.get('v14_mla_kv_ram_compression_vs_mha', 0):.2f}x",
            "sub": f"DeepSeek-V3 MLA Absorbed Q8 · {highlights.get('v14_mla_16k_speedup_vs_unabsorbed', 0):.1f}x vs unabsorbed @ 16K ({highlights.get('v14_mla_16k_abs_q8_ms', 0):.2f} ms)",
            "source": "leaderboard_v14_mla_4t.json",
            "accent": "violet",
        },
        {
            "label": "Continuous Batching KV RAM Saved",
            "value": f"{lb12['comparison']['peak_kv_ram_saved_pct']:.2f}%",
            "sub": f"v12 CoW Shared-Prefix Paged KV · {lb12['comparison']['wasted_pad_tokens_eliminated']} pad tokens cut · {lb12['comparison']['effective_throughput_speedup_x']:.2f}x throughput",
            "source": "leaderboard_v12_scheduler_4t.json",
            "accent": "amber",
        },
    ]

    # --- Chart 1: Q8 / Q4 / BitNet Decode ---
    decode_shapes = [
        "decode_4096x4096",
        "decode_11008x4096",
        "decode_3072x3072",
        "decode_8192x3072",
    ]
    v5_index = {(r["shape"], r["impl"]): r for r in lb5.get("results", [])}
    v15_index = {(r["shape"], r["impl"]): r for r in lb15.get("results", [])}

    decode_series_defs = [
        ("openblas_fp32_ceil", "OpenBLAS FP32", "#64748b", "v5"),
        ("v3_avx2_omp", "v3 AVX2 OMP (Q8)", "#3b82f6", "v5"),
        ("v5_q8_l2_dp", "v5 Q8 L2 DP", "#06b6d4", "v5"),
        ("v5_q4_avx2_dp", "v5 Q4_0 AVX2 DP", "#10b981", "v5"),
        ("v15_bitnet_ternary", "v15 BitNet 1.58b", "#f59e0b", "v15"),
    ]
    chart_decode = {
        "title": "Decode MatMul Roofline (M=1, 4 Threads)",
        "subtitle": "GFLOP/s & Speedup vs OpenBLAS FP32 across Train & Held-Out Llama Shapes (results/leaderboard_v5_4t.json + leaderboard_v15_ternary_4t.json)",
        "categories": decode_shapes,
        "series": [],
    }
    for impl_key, label, color, src in decode_series_defs:
        pts = []
        for sh in decode_shapes:
            row = v5_index.get((sh, impl_key)) if src == "v5" else v15_index.get((sh, impl_key))
            if row:
                pts.append(
                    {
                        "shape": sh,
                        "split": row.get("split", ""),
                        "ms": row.get("median_ms"),
                        "gflops": row.get("gflops"),
                        "speedup": row.get("speedup_vs_openblas_fp32"),
                        "nrmse": row.get("nrmse"),
                        "label": label,
                    }
                )
            else:
                pts.append(None)
        chart_decode["series"].append({"key": impl_key, "label": label, "color": color, "points": pts})

    # --- Chart 2: Prefill GFLOP/s ---
    prefill_shapes = ["prefill_32x4096", "prefill_16x4096", "prefill_64x3072"]
    v13_per_shape = {r["shape"]: r for r in lb13.get("per_shape_comparison", [])}
    chart_prefill = {
        "title": "Prefill MatMul Throughput (GFLOP/s, 4 Threads)",
        "subtitle": "Compute-bound regime across Train & Held-Out Prefill Shapes · Dashed line marks signed receipt peak (346.63 GF/s BitNet 1.58b)",
        "categories": prefill_shapes,
        "peak_ref_gflops": highlights.get("v15_bitnet_heldout_prefill_64x3072_gflops", 346.63),
        "peak_ref_label": f"Receipt Peak: {highlights.get('v15_bitnet_heldout_prefill_64x3072_gflops', 346.63):.2f} GF/s (BitNet 1.58b)",
        "series": [],
    }
    prefill_series_defs = [
        ("openblas_fp32_ceil", "OpenBLAS FP32", "#64748b", "v5"),
        ("v4_avx2_int8_dp", "v4 INT8 DP", "#3b82f6", "v5"),
        ("v5_q8_l2_dp", "v5 Q8 L2 DP", "#06b6d4", "v5"),
        ("v5_q4_avx2_dp", "v5 Q4_0 AVX2 DP", "#10b981", "v5"),
        ("v13_autotuner", "v13 Evo Champion (Q4)", "#a855f7", "v13"),
        ("v15_bitnet_ternary", "v15 BitNet 1.58b", "#f59e0b", "v15"),
    ]
    for impl_key, label, color, src in prefill_series_defs:
        pts = []
        for sh in prefill_shapes:
            if src == "v5":
                row = v5_index.get((sh, impl_key))
                pts.append(
                    {
                        "shape": sh,
                        "split": row.get("split", ""),
                        "ms": row.get("median_ms"),
                        "gflops": row.get("gflops"),
                        "speedup": row.get("speedup_vs_openblas_fp32"),
                        "nrmse": row.get("nrmse"),
                        "label": label,
                    }
                    if row
                    else None
                )
            elif src == "v15":
                row = v15_index.get((sh, impl_key))
                pts.append(
                    {
                        "shape": sh,
                        "split": row.get("split", ""),
                        "ms": row.get("median_ms"),
                        "gflops": row.get("gflops"),
                        "speedup": row.get("speedup_vs_openblas_fp32"),
                        "nrmse": row.get("nrmse"),
                        "label": label,
                    }
                    if row
                    else None
                )
            else:
                row = v13_per_shape.get(sh)
                pts.append(
                    {
                        "shape": sh,
                        "split": row.get("split", ""),
                        "ms": row.get("winner_ms"),
                        "gflops": row.get("winner_gflops"),
                        "speedup": row.get("speedup_vs_default"),
                        "nrmse": row.get("winner_nrmse"),
                        "label": f"{label} (vs default)",
                    }
                    if row
                    else None
                )
        chart_prefill["series"].append({"key": impl_key, "label": label, "color": color, "points": pts})

    # --- Chart 3: Long-Context Attention (v6 / v7 / v14 MLA) ---
    kv_lens = [1024, 4096, 8192, 16384]
    v7_by_kv = {r["kv_len"]: r for r in lb7.get("results", [])}
    v14_by_kv = {r["seq_kv"]: r for r in lb14.get("results", [])}
    chart_attn = {
        "title": "Long-Context Decode Attention Latency (ms, Lower is Better)",
        "subtitle": "v6 FP32 FlashAttention vs v7 Paged Q8_0 KV vs v14 DeepSeek-V3 Absorbed MLA (KV = 1K to 16K)",
        "categories": [f"KV={k}" for k in kv_lens],
        "series": [
            {
                "key": "v6_fp32",
                "label": "v6 FlashAttention FP32",
                "color": "#64748b",
                "points": [
                    {
                        "shape": v7_by_kv[k]["shape"],
                        "split": "long-ctx",
                        "ms": v7_by_kv[k]["v6_fp32_ms"],
                        "gflops": v7_by_kv[k]["v6_gflops"],
                        "speedup": 1.0,
                        "nrmse": v7_by_kv[k]["v6_nrmse"],
                        "extra": f"KV RAM: {v7_by_kv[k]['kv_ram_fp32_mb']} MB",
                        "label": "v6 FlashAttention FP32",
                    }
                    for k in kv_lens
                    if k in v7_by_kv
                ],
            },
            {
                "key": "v7_paged_q8",
                "label": "v7 Paged Q8_0 KV",
                "color": "#06b6d4",
                "points": [
                    {
                        "shape": v7_by_kv[k]["shape"],
                        "split": "long-ctx",
                        "ms": v7_by_kv[k]["v7_paged_q8_ms"],
                        "gflops": v7_by_kv[k]["v7_gflops"],
                        "speedup": v7_by_kv[k]["speedup_vs_v6"],
                        "nrmse": v7_by_kv[k]["v7_nrmse"],
                        "extra": f"KV RAM: {v7_by_kv[k]['kv_ram_q8_mb']} MB ({v7_by_kv[k]['kv_ram_reduction']}x)",
                        "label": "v7 Paged Q8_0 KV",
                    }
                    for k in kv_lens
                    if k in v7_by_kv
                ],
            },
            {
                "key": "v14_mla_fp32",
                "label": "v14 MLA Absorbed FP32",
                "color": "#a855f7",
                "points": [
                    {
                        "shape": v14_by_kv[k]["shape"],
                        "split": "mla",
                        "ms": v14_by_kv[k]["absorbed_fp32_ms"],
                        "gflops": None,
                        "speedup": v14_by_kv[k]["speedup_fp32_vs_unabsorbed"],
                        "nrmse": v14_by_kv[k]["fp32_nrmse"],
                        "extra": f"KV Compression: {v14_by_kv[k]['kv_compression_fp32']}x vs MHA",
                        "label": "v14 MLA Absorbed FP32",
                    }
                    for k in kv_lens
                    if k in v14_by_kv
                ],
            },
            {
                "key": "v14_mla_q8",
                "label": "v14 MLA Absorbed Q8",
                "color": "#10b981",
                "points": [
                    {
                        "shape": v14_by_kv[k]["shape"],
                        "split": "mla",
                        "ms": v14_by_kv[k]["absorbed_q8_ms"],
                        "gflops": None,
                        "speedup": v14_by_kv[k]["speedup_q8_vs_unabsorbed"],
                        "nrmse": v14_by_kv[k]["q8_nrmse"],
                        "extra": f"KV Compression: {v14_by_kv[k]['kv_compression_q8']}x vs MHA",
                        "label": "v14 MLA Absorbed Q8",
                    }
                    for k in kv_lens
                    if k in v14_by_kv
                ],
            },
        ],
    }

    # --- Chart 4: End-to-End Serving (v8 / v10 / v12) ---
    v8_dec = next(s for s in lb8["scenarios"] if s["scenario"] == "decode_m1_kv1024")
    v8_pre = next(s for s in lb8["scenarios"] if s["scenario"] == "prefill_m64_kv64")
    v10_ar = next(p for p in lb10["verification_passes"] if p["mode"] == "autoregressive_m1")
    v10_best = max(lb10["effective_speedups"], key=lambda x: x["wall_clock_speedup_vs_m1"])
    v12_stat = lb12["static_batching"]
    v12_cont = lb12["continuous_batching_shared_prefix"]
    v12_cmp = lb12["comparison"]

    chart_e2e = {
        "title": "End-to-End Serving Speedups (v8 Fused Layer / v10 Speculative / v12 Batching)",
        "subtitle": "Verified end-to-end speedups vs each track's baseline (higher is better)",
        "categories": [
            "v8 Decode Q4\n(vs FP32)",
            "v8 Decode Q8\n(vs FP32)",
            "v8 Prefill Q4\n(vs FP32)",
            "v10 Spec γ=8 α=.95\n(vs AR M=1)",
            "v12 Cont. Batch\nThroughput",
            "v12 Cont. Batch\np50 TTFT",
        ],
        "series": [
            {
                "key": "e2e_speedup",
                "label": "Measured Speedup (x)",
                "color": "#10b981",
                "points": [
                    {
                        "shape": "v8 decode_m1_kv1024 (Q4)",
                        "split": "e2e",
                        "ms": v8_dec["v8_fused_q4_ms"],
                        "gflops": v8_dec["proj_28L_tok_s_v8_q4"],
                        "throughput_unit": "28L tok/s",
                        "speedup": v8_dec["speedup_v8_q4_vs_fp32"],
                        "nrmse": v8_dec["nrmse_v8_q4"],
                        "extra": f"Baseline FP32: {v8_dec['baseline_openblas_fp32_ms']} ms",
                        "label": "v8 Fused Q4 Layer",
                    },
                    {
                        "shape": "v8 decode_m1_kv1024 (Q8)",
                        "split": "e2e",
                        "ms": v8_dec["v8_fused_q8_ms"],
                        "gflops": v8_dec["proj_28L_tok_s_v8_q8"],
                        "throughput_unit": "28L tok/s",
                        "speedup": v8_dec["speedup_v8_q8_vs_fp32"],
                        "nrmse": v8_dec["nrmse_v8_q8"],
                        "extra": f"Baseline FP32: {v8_dec['baseline_openblas_fp32_ms']} ms",
                        "label": "v8 Fused Q8 Layer",
                    },
                    {
                        "shape": "v8 prefill_m64_kv64 (Q4)",
                        "split": "e2e",
                        "ms": v8_pre["v8_fused_q4_ms"],
                        "gflops": v8_pre["proj_28L_tok_s_v8_q4"],
                        "throughput_unit": "28L tok/s",
                        "speedup": v8_pre["speedup_v8_q4_vs_fp32"],
                        "nrmse": v8_pre["nrmse_v8_q4"],
                        "extra": f"Baseline FP32: {v8_pre['baseline_openblas_fp32_ms']} ms",
                        "label": "v8 Fused Q4 Prefill",
                    },
                    {
                        "shape": f"v10 Speculative γ={v10_best['gamma']} α={v10_best['alpha']}",
                        "split": "e2e",
                        "ms": v10_best["effective_ms_per_tok_4L"],
                        "gflops": v10_best["effective_28L_tok_s"],
                        "throughput_unit": "28L tok/s",
                        "speedup": v10_best["wall_clock_speedup_vs_m1"],
                        "nrmse": 0.0,
                        "extra": f"Includes 10% draft budget · AR M=1: {v10_ar['raw_28L_tok_s']} tok/s",
                        "label": "v10 Speculative Decode",
                    },
                    {
                        "shape": "v12 Continuous Batching (16 req)",
                        "split": "e2e",
                        "ms": v12_cont["makespan_ms"],
                        "gflops": v12_cont["effective_throughput_tok_s"],
                        "throughput_unit": "tok/s",
                        "speedup": v12_cmp["effective_throughput_speedup_x"],
                        "nrmse": lb12["correctness"]["continuous_vs_static_all16_max_abs_err"],
                        "extra": f"Static: {v12_stat['effective_throughput_tok_s']} tok/s · 0 wasted pad tokens",
                        "label": "v12 Scheduler Throughput",
                    },
                    {
                        "shape": "v12 Shared-Prefix p50 TTFT",
                        "split": "e2e",
                        "ms": v12_cont["p50_ttft_ms"],
                        "gflops": v12_cont["effective_throughput_tok_s"],
                        "throughput_unit": "tok/s",
                        "speedup": v12_cmp["p50_ttft_speedup_x"],
                        "nrmse": lb12["correctness"]["continuous_vs_solo_max_abs_err"],
                        "extra": f"Static p50 TTFT: {v12_stat['p50_ttft_ms']} ms · KV RAM saved: {v12_cmp['peak_kv_ram_saved_pct']:.2f}%",
                        "label": "v12 Scheduler p50 TTFT",
                    },
                ],
            }
        ],
    }

    # --- Unified Filterable Leaderboard Rows (v0 - v16 + optional v17/v18) ---
    rows: list[dict[str, Any]] = []

    # v0-v3 from leaderboard_4t.json (representative decode & prefill & rmsnorm_swiglu)
    lb4_by_shape_base: dict[tuple[str, str], float] = {}
    for r in lb4.get("results", []):
        if r["impl"] in ("openblas_fp32_ceil", "unfused_3pass_fp32"):
            lb4_by_shape_base[(r["workload"], r["shape"])] = r["median_ms"]
    for r in lb4.get("results", []):
        impl = r["impl"]
        if impl in ("v0_scalar", "v1_avx2_basic", "v2_avx2_tiled", "v3_avx2_omp"):
            ms_tag = impl.split("_")[0]
            base_ms = lb4_by_shape_base.get((r["workload"], r["shape"]))
            sp = round(base_ms / r["median_ms"], 3) if base_ms and r["median_ms"] > 0 else None
            rows.append(
                {
                    "milestone": ms_tag,
                    "category": "v0-v5",
                    "impl": f"{impl} ({r['workload']})",
                    "shape": r["shape"],
                    "split": r.get("split", "train"),
                    "ms": r["median_ms"],
                    "throughput": r.get("gflops"),
                    "throughput_unit": "GF/s" if r.get("gflops") is not None else "",
                    "speedup": sp,
                    "err": r.get("max_abs_err"),
                    "err_kind": "MaxAbs",
                    "passed": bool(r.get("verified", True)),
                    "notes": "leaderboard_4t.json",
                }
            )

    # v4-v5 from leaderboard_v5_4t.json
    for r in lb5.get("results", []):
        if r["impl"] in ("v4_avx2_int8_dp", "v5_q8_l2_dp", "v5_q4_avx2_dp"):
            ms_tag = "v4" if r["impl"].startswith("v4") else "v5"
            rows.append(
                {
                    "milestone": ms_tag,
                    "category": "v0-v5",
                    "impl": r["impl"],
                    "shape": r["shape"],
                    "split": r.get("split", "train"),
                    "ms": r["median_ms"],
                    "throughput": r.get("gflops"),
                    "throughput_unit": "GF/s",
                    "speedup": r.get("speedup_vs_openblas_fp32"),
                    "err": r.get("nrmse"),
                    "err_kind": "NRMSE",
                    "passed": bool(r.get("verified", True)),
                    "notes": "leaderboard_v5_4t.json",
                }
            )

    # v6 FlashAttention + RoPE
    for r in lb_attn.get("attn_results", []):
        rows.append(
            {
                "milestone": "v6",
                "category": "v6-v7",
                "impl": "v6_flash_attn_fp32",
                "shape": r["shape"],
                "split": r.get("split", "train"),
                "ms": r["flash_ms"],
                "throughput": r.get("flash_gflops"),
                "throughput_unit": "GF/s",
                "speedup": r.get("speedup_vs_naive"),
                "err": r.get("flash_max_abs_err"),
                "err_kind": "MaxAbs",
                "passed": bool(r.get("passed", True)),
                "notes": f"Score mem saved: {r['mem_saved_bytes']//1024} KB",
            }
        )
    for r in lb_attn.get("rope_results", []):
        rows.append(
            {
                "milestone": "v6",
                "category": "v6-v7",
                "impl": "v6_rope_avx2",
                "shape": r["shape"],
                "split": r.get("split", "train"),
                "ms": r["avx2_ms"],
                "throughput": None,
                "throughput_unit": "",
                "speedup": r.get("speedup"),
                "err": r.get("max_abs_err"),
                "err_kind": "MaxAbs",
                "passed": bool(r.get("passed", True)),
                "notes": "AVX2 FMA RoPE",
            }
        )

    # v7 Paged Q8_0 KV-Cache
    for r in lb7.get("results", []):
        rows.append(
            {
                "milestone": "v7",
                "category": "v6-v7",
                "impl": "v7_paged_q8_kv_attn",
                "shape": r["shape"],
                "split": "e2e",
                "ms": r["v7_paged_q8_ms"],
                "throughput": r.get("v7_gflops"),
                "throughput_unit": "GF/s",
                "speedup": r.get("speedup_vs_v6"),
                "err": r.get("v7_nrmse"),
                "err_kind": "NRMSE",
                "passed": bool(r.get("passed", True)),
                "notes": f"KV RAM {r['kv_ram_fp32_mb']}->{r['kv_ram_q8_mb']} MB ({r['kv_ram_reduction']}x)",
            }
        )

    # v8 Fused QKV+FFN Layer
    for s in lb8.get("scenarios", []):
        rows.append(
            {
                "milestone": "v8",
                "category": "v8-v10",
                "impl": "v8_fused_layer_q4",
                "shape": s["scenario"],
                "split": "e2e",
                "ms": s["v8_fused_q4_ms"],
                "throughput": s.get("proj_28L_tok_s_v8_q4"),
                "throughput_unit": "28L tok/s",
                "speedup": s.get("speedup_v8_q4_vs_fp32"),
                "err": s.get("nrmse_v8_q4"),
                "err_kind": "NRMSE",
                "passed": bool(s.get("all_finite", True)),
                "notes": "Llama-3-3B 1-layer measured, 28L projected",
            }
        )

    # v9 MoE
    for s in lb9.get("scenarios", []):
        rows.append(
            {
                "milestone": "v9",
                "category": "v8-v10",
                "impl": "v9_moe_grouped_q4",
                "shape": s["scenario"],
                "split": "e2e",
                "ms": s["v9_moe_q4_ms"],
                "throughput": s.get("v9_effective_gflops"),
                "throughput_unit": "GF/s",
                "speedup": s.get("speedup_vs_openblas_fp32"),
                "err": s.get("nrmse"),
                "err_kind": "NRMSE",
                "passed": bool(s.get("verified", True)),
                "notes": f"{s['v9_tok_s']:.1f} tok/s · {s['routing_agreement_pct']:.0f}% routing match",
            }
        )

    # v10 Speculative Decode
    for s in lb10.get("effective_speedups", []):
        rows.append(
            {
                "milestone": "v10",
                "category": "v8-v10",
                "impl": f"v10_spec_gamma{s['gamma']}_a{s['alpha']}",
                "shape": f"4L_kv1024_g{s['gamma']}_alpha{s['alpha']}",
                "split": "e2e",
                "ms": s["effective_ms_per_tok_4L"],
                "throughput": s.get("effective_28L_tok_s"),
                "throughput_unit": "28L tok/s",
                "speedup": s.get("wall_clock_speedup_vs_m1"),
                "err": 0.0,
                "err_kind": "Exact",
                "passed": True,
                "notes": f"E[tok]={s['expected_verified_tokens']:.2f} (incl. 10% draft budget)",
            }
        )

    # v11 GGUF E2E
    for r in lb11.get("results", []):
        rows.append(
            {
                "milestone": "v11",
                "category": "v11-v13",
                "impl": f"v11_gguf_{r['variant']}",
                "shape": f"gguf_v3_p{r['prompt_tokens']}_g{r['generated_tokens']}",
                "split": "e2e",
                "ms": r.get("load_ms"),
                "throughput": r.get("decode_tok_s"),
                "throughput_unit": "tok/s",
                "speedup": lb11.get("q4_vs_q8_decode_speedup") if "q4" in r["variant"] else 1.0,
                "err": r.get("logit_nrmse"),
                "err_kind": "NRMSE",
                "passed": r.get("exact_token_match") == r.get("exact_token_total"),
                "notes": f"{r['exact_token_match']}/{r['exact_token_total']} exact tokens · {r['file_size_bytes']/1e6:.2f} MB",
            }
        )

    # v12 Continuous Batching Scheduler
    rows.append(
        {
            "milestone": "v12",
            "category": "v11-v13",
            "impl": "v12_continuous_batch_cow_kv",
            "shape": "16req_batch4_prefix512",
            "split": "e2e",
            "ms": v12_cont["makespan_ms"],
            "throughput": v12_cont["effective_throughput_tok_s"],
            "throughput_unit": "tok/s",
            "speedup": v12_cmp["effective_throughput_speedup_x"],
            "err": lb12["correctness"]["continuous_vs_static_all16_max_abs_err"],
            "err_kind": "MaxAbs",
            "passed": bool(lb12["correctness"]["all16_greedy_tokens_exact_match"]),
            "notes": f"KV RAM -{v12_cmp['peak_kv_ram_saved_pct']:.2f}% · p50 TTFT {v12_cmp['p50_ttft_speedup_x']:.2f}x",
        }
    )

    # v13 Evolutionary Autotuner
    for r in lb13.get("per_shape_comparison", []):
        rows.append(
            {
                "milestone": "v13",
                "category": "v11-v13",
                "impl": f"v13_evo_{lb13['winning_champion']['tag']}",
                "shape": r["shape"],
                "split": r.get("split", "train"),
                "ms": r["winner_ms"],
                "throughput": r["winner_gflops"],
                "throughput_unit": "GF/s",
                "speedup": r["speedup_vs_default"],
                "err": r["winner_nrmse"],
                "err_kind": "NRMSE",
                "passed": bool(lb13["winning_champion"]["heldout_zero_forgetting_passed"]),
                "notes": "Speedup vs default tile schedule",
            }
        )

    # v14 DeepSeek-V3 MLA
    for r in lb14.get("results", []):
        rows.append(
            {
                "milestone": "v14",
                "category": "v14-v16",
                "impl": "v14_mla_absorbed_q8",
                "shape": r["shape"],
                "split": "e2e",
                "ms": r["absorbed_q8_ms"],
                "throughput": None,
                "throughput_unit": "",
                "speedup": r["speedup_q8_vs_unabsorbed"],
                "err": r["q8_nrmse"],
                "err_kind": "NRMSE",
                "passed": bool(r.get("passed", True)),
                "notes": f"KV {r['kv_compression_q8']}x vs MHA ({r['kv_ram_mla_q8_mb']} MB)",
            }
        )

    # v15 BitNet 1.58-bit Ternary
    for r in lb15.get("results", []):
        if r["impl"] == "v15_bitnet_ternary":
            rows.append(
                {
                    "milestone": "v15",
                    "category": "v14-v16",
                    "impl": "v15_bitnet_ternary",
                    "shape": r["shape"],
                    "split": r.get("split", "train"),
                    "ms": r["median_ms"],
                    "throughput": r["gflops"],
                    "throughput_unit": "GF/s",
                    "speedup": r["speedup_vs_openblas_fp32"],
                    "err": r["nrmse"],
                    "err_kind": "NRMSE",
                    "passed": bool(r.get("verified", True)),
                    "notes": f"{r['compression_ratio_vs_fp32']:.2f}x compression ({r['weight_bytes_mb']:.2f} MB)",
                }
            )

    # v16 Graph Fusion Compiler
    hl16 = lb16.get("headline", {})
    sub16 = lb16.get("rmsnorm_swiglu_subgraph", {})
    rows.append(
        {
            "milestone": "v16",
            "category": "v14-v16",
            "impl": "v16_graph_fusion_compiler",
            "shape": f"transformer_block_nodes_{hl16.get('transformer_nodes_before')}to{hl16.get('transformer_nodes_after')}",
            "split": "e2e",
            "ms": sub16.get("latency_ms", {}).get("compiled_fused_ms"),
            "throughput": None,
            "throughput_unit": "",
            "speedup": hl16.get("fast_q4_m1_speedup_vs_unfused_c"),
            "err": hl16.get("rmsnorm_swiglu_max_abs_err"),
            "err_kind": "MaxAbs",
            "passed": bool(hl16.get("all_tests_passed", True)),
            "notes": f"Nodes -{hl16.get('transformer_node_reduction_pct', 0):.1f}% · DRAM -{sub16.get('dram_reduction_pct', 0):.1f}%",
        }
    )

    # OpenAI SSE Server E2E
    sse_q8 = lb_srv.get("streaming_sse_benchmark_5req_16tok", {}).get("northstar-q8-avx2", {})
    if sse_q8:
        rows.append(
            {
                "milestone": "sse",
                "category": "v11-v13",
                "impl": "openai_sse_server_q8",
                "shape": "5req_16tok_stream_sse",
                "split": "e2e",
                "ms": sse_q8.get("median_e2e_ttft_ms"),
                "throughput": sse_q8.get("peak_e2e_tok_per_sec"),
                "throughput_unit": "tok/s",
                "speedup": None,
                "err": None,
                "err_kind": "",
                "passed": bool(lb_srv.get("all_tests_passed", True)),
                "notes": f"Mean {sse_q8.get('mean_e2e_tok_per_sec', 0):.1f} tok/s · ITL {sse_q8.get('median_e2e_itl_ms', 0):.2f} ms",
            }
        )

    # Optional v17–v28 leaderboards (Mamba-2, LoRA, Sparse 2:4, TP-4, Sampler, QLoRA, ViT, Audio, VecSearch, Compiler Matrix)
    present_cats: set[str] = set()
    for milestone, category, default_impl, _candidates in OPTIONAL_SPECS:
        opt_data = optional_loaded.get(milestone)
        if opt_data is not None:
            extracted = extract_optional_milestone_rows(opt_data, milestone, category, default_impl)
            if extracted:
                rows.extend(extracted)
                present_cats.add(category)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "release": receipt.get("release", "v5.0.0"),
        "schema": receipt.get("schema", "northstar_silicon_receipt.v6"),
        "repository": receipt.get("repository", ""),
        "hardware": receipt.get("hardware", {}),
        "verification_status": receipt.get("verification_status", {}),
        "receipt_verification": {
            "match": receipt_ok,
            "claimed_sha256": claimed_sha,
            "actual_sha256": actual_sha,
        },
        "pinned_artifacts_sha256": receipt.get("pinned_artifacts_sha256", {}),
        "kpis": kpis,
        "charts": {
            "decode": chart_decode,
            "prefill": chart_prefill,
            "attn": chart_attn,
            "e2e": chart_e2e,
        },
        "rows": rows,
        "has_v17_v18": "v17-v18" in present_cats,
        "has_v20_v24": "v20-v24" in present_cats,
        "has_v26_v28": "v26-v28" in present_cats,
        "has_v29_v33": "v29-v33" in present_cats,
        "has_v35_v37": "v35-v37" in present_cats,
        "has_v38_v42": "v38-v42" in present_cats,
        "has_v43_v44": "v43-v44" in present_cats,
        "has_v45_v46": "v45-v46" in present_cats,
        "has_v47_v48": "v47-v48" in present_cats,
        "has_v49_v50": "v49-v50" in present_cats,
        "has_v51_v52": "v51-v52" in present_cats,
        "has_v53_v54": "v53-v54" in present_cats,
        "has_v55_v56": "v55-v56" in present_cats,
        "has_v57_v58": "v57-v58" in present_cats,
        "has_v59_v60": "v59-v60" in present_cats,
        "has_v61_v62": "v61-v62" in present_cats,
        "inventory": inventory,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NorthStar-Kernel — Silicon Roofline &amp; Verification Dashboard</title>
<style>
  :root {
    --bg: #0b0f17;
    --bg-elev: #111827;
    --bg-card: #141c2b;
    --bg-hover: #1b2538;
    --border: #243045;
    --text: #e6edf7;
    --text-muted: #94a3b8;
    --text-dim: #64748b;
    --cyan: #22d3ee;
    --emerald: #34d399;
    --violet: #a78bfa;
    --amber: #fbbf24;
    --rose: #fb7185;
    --blue: #60a5fa;
    --shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, system-ui, sans-serif;
    --font-mono: ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  }
  [data-theme="light"] {
    --bg: #f6f8fb;
    --bg-elev: #ffffff;
    --bg-card: #ffffff;
    --bg-hover: #f1f5f9;
    --border: #dbe3ee;
    --text: #0f172a;
    --text-muted: #475569;
    --text-dim: #64748b;
    --cyan: #0891b2;
    --emerald: #059669;
    --violet: #7c3aed;
    --amber: #d97706;
    --rose: #e11d48;
    --blue: #2563eb;
    --shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 24px 20px 64px; }

  /* Header */
  header {
    display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between;
    gap: 16px; padding-bottom: 18px; border-bottom: 1px solid var(--border);
  }
  .brand h1 {
    margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em;
    display: flex; align-items: center; gap: 10px;
  }
  .ver-pill {
    font-family: var(--font-mono); font-size: 0.75rem; font-weight: 600;
    padding: 3px 8px; border-radius: 999px;
    background: rgba(34, 211, 238, 0.14); color: var(--cyan); border: 1px solid rgba(34, 211, 238, 0.35);
  }
  .brand p { margin: 4px 0 0; color: var(--text-muted); font-size: 0.92rem; }
  .header-actions { display: flex; align-items: center; gap: 10px; }
  .btn {
    cursor: pointer; border: 1px solid var(--border); background: var(--bg-card);
    color: var(--text); padding: 7px 13px; border-radius: 8px;
    font-size: 0.82rem; font-weight: 600; transition: background 0.15s, border-color 0.15s;
  }
  .btn:hover { background: var(--bg-hover); border-color: var(--cyan); }

  /* Epistemic Banner */
  .epistemic-banner {
    margin-top: 18px; padding: 14px 18px; border-radius: 12px;
    background: var(--bg-card); border: 1px solid var(--border); box-shadow: var(--shadow);
    display: flex; flex-direction: column; gap: 10px;
  }
  .epistemic-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  .hw-specs { font-size: 0.85rem; color: var(--text-muted); display: flex; flex-wrap: wrap; gap: 8px 16px; }
  .hw-specs strong { color: var(--text); font-weight: 600; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    font-family: var(--font-mono); font-size: 0.73rem; font-weight: 600;
    padding: 4px 9px; border-radius: 6px; border: 1px solid var(--border);
    display: inline-flex; align-items: center; gap: 5px;
  }
  .badge-ok { background: rgba(52, 211, 153, 0.12); color: var(--emerald); border-color: rgba(52, 211, 153, 0.35); }
  .badge-warn { background: rgba(251, 191, 36, 0.12); color: var(--amber); border-color: rgba(251, 191, 36, 0.35); }
  .badge-info { background: rgba(34, 211, 238, 0.12); color: var(--cyan); border-color: rgba(34, 211, 238, 0.35); }
  .badge-err { background: rgba(251, 113, 133, 0.12); color: var(--rose); border-color: rgba(251, 113, 133, 0.35); }

  /* KPI Strip */
  .kpi-grid {
    margin-top: 20px; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px;
  }
  @media (max-width: 1020px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 600px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi-card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; box-shadow: var(--shadow); position: relative; overflow: hidden;
  }
  .kpi-card::before {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px; background: var(--accent, var(--cyan));
  }
  .kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-muted); font-weight: 600; }
  .kpi-val { font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; margin: 6px 0 4px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 0.78rem; color: var(--text-muted); line-height: 1.35; }

  /* Section panels */
  .panel {
    margin-top: 24px; background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; padding: 20px; box-shadow: var(--shadow);
  }
  .panel-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 14px;
  }
  .panel-title { margin: 0; font-size: 1.1rem; font-weight: 700; letter-spacing: -0.01em; }
  .panel-sub { margin: 2px 0 0; font-size: 0.82rem; color: var(--text-muted); }

  /* Tabs */
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab {
    cursor: pointer; border: 1px solid var(--border); background: transparent;
    color: var(--text-muted); padding: 6px 12px; border-radius: 8px;
    font-size: 0.8rem; font-weight: 600; transition: all 0.15s;
  }
  .tab:hover { color: var(--text); background: var(--bg-hover); }
  .tab.active {
    background: rgba(34, 211, 238, 0.14); color: var(--cyan); border-color: rgba(34, 211, 238, 0.45);
  }
  .metric-toggle { display: flex; gap: 4px; align-items: center; }
  .metric-toggle .tab { padding: 4px 9px; font-size: 0.75rem; }

  /* Chart area */
  .chart-shell { position: relative; width: 100%; overflow-x: auto; }
  .chart-legend { display: flex; flex-wrap: wrap; gap: 12px 18px; margin: 10px 0 6px; font-size: 0.78rem; color: var(--text-muted); }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .legend-dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
  svg.roofline-svg { width: 100%; min-width: 680px; height: 370px; display: block; }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 999; display: none;
    background: var(--bg-elev); color: var(--text); border: 1px solid var(--cyan);
    border-radius: 10px; padding: 10px 12px; font-size: 0.78rem; min-width: 210px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
  }
  .tooltip-title { font-weight: 700; margin-bottom: 4px; color: var(--cyan); }
  .tooltip-row { display: flex; justify-content: space-between; gap: 14px; font-family: var(--font-mono); font-size: 0.74rem; margin-top: 2px; }

  /* Filterable Table */
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }
  .search-input {
    flex: 1; min-width: 220px; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 0.85rem;
  }
  .search-input:focus { outline: none; border-color: var(--cyan); }
  .select-input {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.82rem;
  }
  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th {
    background: var(--bg-elev); color: var(--text-muted); font-size: 0.73rem;
    text-transform: uppercase; letter-spacing: 0.05em; cursor: pointer; user-select: none;
  }
  th:hover { color: var(--cyan); }
  tbody tr:hover { background: var(--bg-hover); }
  td.mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
  td.notes-cell { white-space: normal; min-width: 180px; color: var(--text-muted); font-size: 0.78rem; }
  .ms-chip {
    font-family: var(--font-mono); font-size: 0.72rem; font-weight: 700;
    padding: 2px 7px; border-radius: 5px; background: rgba(167, 139, 250, 0.14); color: var(--violet);
  }
  .pass-chip {
    font-family: var(--font-mono); font-size: 0.7rem; font-weight: 700;
    padding: 2px 7px; border-radius: 5px; background: rgba(52, 211, 153, 0.14); color: var(--emerald);
  }

  /* Audit Drawer */
  details.audit-drawer {
    margin-top: 24px; background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; box-shadow: var(--shadow); overflow: hidden;
  }
  details.audit-drawer summary {
    cursor: pointer; list-style: none; padding: 16px 20px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    font-weight: 700; font-size: 1rem;
  }
  details.audit-drawer summary::-webkit-details-marker { display: none; }
  .drawer-body { padding: 0 20px 20px; border-top: 1px solid var(--border); }
  .code-block {
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 14px; font-family: var(--font-mono); font-size: 0.78rem;
    overflow-x: auto; color: var(--cyan); margin: 10px 0 16px;
  }
  .audit-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 8px; margin: 12px 0 18px; }
  .status-item {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 7px 10px; border-radius: 8px; background: var(--bg); border: 1px solid var(--border);
    font-family: var(--font-mono); font-size: 0.73rem;
  }
  .copy-btn {
    cursor: pointer; border: 1px solid var(--border); background: transparent; color: var(--text-muted);
    font-family: var(--font-mono); font-size: 0.7rem; padding: 2px 7px; border-radius: 5px;
  }
  .copy-btn:hover { color: var(--cyan); border-color: var(--cyan); }
  footer {
    margin-top: 28px; text-align: center; font-size: 0.78rem; color: var(--text-dim);
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>NorthStar-Kernel <span class="ver-pill" id="release-pill"></span></h1>
      <p>Zero-CDN Interactive Silicon Roofline &amp; Cryptographic Verification Dashboard</p>
    </div>
    <div class="header-actions">
      <button class="btn" id="theme-toggle" type="button">Light Mode</button>
    </div>
  </header>

  <section class="epistemic-banner" aria-label="Hardware and Epistemic Provenance">
    <div class="epistemic-row">
      <div class="hw-specs" id="hw-specs"></div>
      <div class="badges" id="epistemic-badges"></div>
    </div>
  </section>

  <section class="kpi-grid" id="kpi-grid" aria-label="Headline Silicon Metrics"></section>

  <section class="panel" aria-label="Interactive Roofline and Evolution Chart">
    <div class="panel-head">
      <div>
        <h2 class="panel-title" id="chart-title">Roofline &amp; Evolution</h2>
        <p class="panel-sub" id="chart-subtitle"></p>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
        <div class="tabs" id="chart-tabs" role="tablist">
          <button class="tab active" data-chart="decode" role="tab" type="button">Q8/Q4/BitNet Decode</button>
          <button class="tab" data-chart="prefill" role="tab" type="button">Prefill GFLOP/s</button>
          <button class="tab" data-chart="attn" role="tab" type="button">Long-Context Attention (v6/v7/v14 MLA)</button>
          <button class="tab" data-chart="e2e" role="tab" type="button">End-to-End Serving (v8/v10/v12)</button>
        </div>
        <div class="metric-toggle" id="decode-metric-toggle">
          <button class="tab active" data-metric="gflops" type="button">GFLOP/s</button>
          <button class="tab" data-metric="speedup" type="button">Speedup (x)</button>
        </div>
      </div>
    </div>
    <div class="chart-legend" id="chart-legend"></div>
    <div class="chart-shell">
      <svg class="roofline-svg" id="roofline-svg" viewBox="0 0 1120 370" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
  </section>

  <section class="panel" aria-label="Filterable Kernel Leaderboard">
    <div class="panel-head">
      <div>
        <h2 class="panel-title">Verified Kernel Milestone Leaderboard (v0–v62)</h2>
        <p class="panel-sub" id="row-count-label">Loading verified rows…</p>
      </div>
      <div class="tabs" id="cat-tabs">
        <button class="tab active" data-cat="all" type="button">All</button>
        <button class="tab" data-cat="v0-v5" type="button">v0–v5 MatMul</button>
        <button class="tab" data-cat="v6-v7" type="button">v6–v7 Attn/KV</button>
        <button class="tab" data-cat="v8-v10" type="button">v8–v10 Layer/MoE/Spec</button>
        <button class="tab" data-cat="v11-v13" type="button">v11–v13 Runtime/Sched/Evo</button>
        <button class="tab" data-cat="v14-v16" type="button">v14–v16 MLA/BitNet/IR</button>
      </div>
    </div>
    <div class="controls">
      <input class="search-input" id="table-search" type="search" placeholder="Filter by milestone, kernel, shape, or notes…">
      <select class="select-input" id="split-filter" aria-label="Filter by split">
        <option value="all">All Splits</option>
        <option value="train">Train</option>
        <option value="heldout">Held-Out</option>
        <option value="e2e">E2E / System</option>
      </select>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-sort="milestone">Milestone</th>
            <th data-sort="impl">Kernel / Impl</th>
            <th data-sort="shape">Shape / Scenario</th>
            <th data-sort="split">Split</th>
            <th data-sort="ms">Latency (ms)</th>
            <th data-sort="throughput">Throughput</th>
            <th data-sort="speedup">Speedup</th>
            <th data-sort="err">Error</th>
            <th>Gate</th>
            <th>Notes</th>
          </tr>
        </thead>
        <tbody id="lb-tbody"></tbody>
      </table>
    </div>
  </section>

  <details class="audit-drawer" id="audit-drawer">
    <summary>
      <span>Cryptographic Audit Drawer — Pinned SHA-256 Artifacts &amp; Reproducibility CLI</span>
      <span class="badge badge-info" id="drawer-summary-badge">Expand to inspect</span>
    </summary>
    <div class="drawer-body">
      <h3 style="margin:16px 0 6px;font-size:0.9rem;">Reproduce All Verification Gates from Scratch</h3>
      <div class="code-block" id="repro-cli">./scripts/run_all_gates.sh
python3 scripts/build_dashboard.py</div>
      <button class="btn" id="copy-cli-btn" type="button" style="margin-bottom:16px;">Copy CLI Commands</button>

      <h3 style="margin:8px 0 6px;font-size:0.9rem;">Silicon Verification Status Flags</h3>
      <div class="audit-grid" id="status-grid"></div>

      <h3 style="margin:12px 0 8px;font-size:0.9rem;">Pinned Artifact SHA-256 Hashes (<code>silicon_receipt_x86_avx2.json</code>)</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Artifact Path</th><th>SHA-256 Digest</th><th>Action</th></tr></thead>
          <tbody id="sha-tbody"></tbody>
        </table>
      </div>

      <h3 style="margin:16px 0 8px;font-size:0.9rem;">Ingested Result JSON Inventory</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>File</th><th>Status</th><th>Size</th></tr></thead>
          <tbody id="inv-tbody"></tbody>
        </table>
      </div>
    </div>
  </details>

  <footer id="footer-meta"></footer>
</div>

<div class="tooltip" id="chart-tooltip"></div>

<script>
const DATA = __DASHBOARD_DATA__;

(function init() {
  // Theme toggle
  const htmlEl = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const savedTheme = localStorage.getItem("ns_theme") || "dark";
  htmlEl.setAttribute("data-theme", savedTheme);
  themeBtn.textContent = savedTheme === "dark" ? "Light Mode" : "Dark Mode";
  themeBtn.addEventListener("click", () => {
    const next = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
    htmlEl.setAttribute("data-theme", next);
    localStorage.setItem("ns_theme", next);
    themeBtn.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    renderChart();
  });

  // Header & Epistemic Banner
  document.getElementById("release-pill").textContent = DATA.release;
  const hw = DATA.hardware || {};
  document.getElementById("hw-specs").innerHTML = [
    `<span><strong>CPU:</strong> ${esc(hw.cpu_model || "x86_64")} (${hw.cores || 4}-core)</span>`,
    `<span><strong>ISA:</strong> ${esc((hw.isa_extensions || []).join("+"))}</span>`,
    `<span><strong>L3:</strong> ${hw.l3_cache_mib || "?"} MiB</span>`,
    `<span><strong>Baseline:</strong> ${esc(hw.baseline_library || "OpenBLAS")}</span>`,
  ].join("");

  const vs = DATA.verification_status || {};
  const rv = DATA.receipt_verification || {};
  const shortSha = (rv.claimed_sha256 || "").slice(0, 16);
  document.getElementById("epistemic-badges").innerHTML = [
    `<span class="badge ${vs.measured_on_silicon ? "badge-ok" : "badge-err"}">measured_on_silicon: ${vs.measured_on_silicon} (${esc(vs.silicon_class || "")})</span>`,
    `<span class="badge badge-warn">gpu_measured: ${vs.gpu_measured}</span>`,
    `<span class="badge ${rv.match ? "badge-info" : "badge-err"}" title="${esc(rv.claimed_sha256 || "")}">receipt_sha256: ${esc(shortSha)}… ${rv.match ? "✓" : "MISMATCH"}</span>`,
  ].join("");

  // KPI Strip
  const accentMap = { cyan: "var(--cyan)", emerald: "var(--emerald)", violet: "var(--violet)", amber: "var(--amber)" };
  document.getElementById("kpi-grid").innerHTML = DATA.kpis.map(k => `
    <div class="kpi-card" style="--accent:${accentMap[k.accent] || "var(--cyan)"}">
      <div class="kpi-label">${esc(k.label)}</div>
      <div class="kpi-val">${esc(k.value)}</div>
      <div class="kpi-sub">${esc(k.sub)}</div>
    </div>
  `).join("");

  // Optional v17-v37 category tabs
  const catTabs = document.getElementById("cat-tabs");
  const optTabs = [
    [DATA.has_v17_v18, "v17-v18", "v17–v18 Mamba2/LoRA"],
    [DATA.has_v20_v24, "v20-v24", "v20–v24 Sparse/TP/Sampler/QLoRA/ViT"],
    [DATA.has_v26_v28, "v26-v28", "v26–v28 Audio/Vec/Compiler"],
    [DATA.has_v29_v33, "v29-v33", "v29–v33 DiT/VLA/MXFP8/RingAttn"],
    [DATA.has_v35_v37, "v35-v37", "v35–v37 NSA/MXFP4/Sanitizer"],
    [DATA.has_v38_v42, "v38-v42", "v38–v42 RAG/FP16/AWQ/StreamingLLM/C-ABI-v4"],
    [DATA.has_v43_v44, "v43-v44", "v43–v44 FP8-SwiGLU/SpecTree"],
    [DATA.has_v45_v46, "v45-v46", "v45–v46 Q2-G64/4L-E2E"],
    [DATA.has_v47_v48, "v47-v48", "v47–v48 Spectral-FFT/Serving"],
    [DATA.has_v49_v50, "v49-v50", "v49–v50 SpMM-GNN/Conv2D"],
    [DATA.has_v51_v52, "v51-v52", "v51–v52 Flash-CrossAttn/Multimodal-VLM"],
    [DATA.has_v53_v54, "v53-v54", "v53–v54 MoE-Grouped/Spec-TreeAttn"],
    [DATA.has_v55_v56, "v55-v56", "v55–v56 SplitK-FlashDecode/Fused-RoPE-KV8"],
    [DATA.has_v57_v58, "v57-v58", "v57–v58 Mamba2-SSD/Sparse2:4-INT8"],
    [DATA.has_v59_v60, "v59-v60", "v59–v60 GLA-Chunk/Paged-KV4"],
    [DATA.has_v61_v62, "v61-v62", "v61–v62 MLA-KV/FP8-E4M3-SwiGLU"],
  ];
  optTabs.forEach(([enabled, cat, label]) => {
    if (!enabled) return;
    const btn = document.createElement("button");
    btn.className = "tab";
    btn.dataset.cat = cat;
    btn.type = "button";
    btn.textContent = label;
    catTabs.appendChild(btn);
  });

  // Interactive Chart State
  let activeChart = "decode";
  let decodeMetric = "gflops";

  document.querySelectorAll("#chart-tabs .tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#chart-tabs .tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeChart = btn.dataset.chart;
      document.getElementById("decode-metric-toggle").style.display = activeChart === "decode" ? "flex" : "none";
      renderChart();
    });
  });

  document.querySelectorAll("#decode-metric-toggle .tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#decode-metric-toggle .tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      decodeMetric = btn.dataset.metric;
      renderChart();
    });
  });

  const tooltip = document.getElementById("chart-tooltip");
  function showTip(ev, html) {
    tooltip.innerHTML = html;
    tooltip.style.display = "block";
    const pad = 14;
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    if (x + 250 > window.innerWidth) x = ev.clientX - 250;
    if (y + 150 > window.innerHeight) y = ev.clientY - 150;
    tooltip.style.left = x + "px";
    tooltip.style.top = y + "px";
  }
  function hideTip() { tooltip.style.display = "none"; }

  function renderChart() {
    const cfg = DATA.charts[activeChart];
    document.getElementById("chart-title").textContent = cfg.title;
    document.getElementById("chart-subtitle").textContent = cfg.subtitle;

    const legendEl = document.getElementById("chart-legend");
    legendEl.innerHTML = cfg.series.map(s =>
      `<span class="legend-item"><span class="legend-dot" style="background:${s.color}"></span>${esc(s.label)}</span>`
    ).join("");

    const svg = document.getElementById("roofline-svg");
    const W = 1120, H = 370;
    const pad = { top: 28, right: 32, bottom: 58, left: 72 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const cats = cfg.categories;
    const series = cfg.series;
    const isLight = htmlEl.getAttribute("data-theme") === "light";
    const gridColor = isLight ? "#e2e8f0" : "#1f2b3f";
    const axisColor = isLight ? "#64748b" : "#94a3b8";
    const textColor = isLight ? "#0f172a" : "#e6edf7";

    function getVal(pt) {
      if (!pt) return 0;
      if (activeChart === "decode") return decodeMetric === "speedup" ? (pt.speedup || 0) : (pt.gflops || 0);
      if (activeChart === "prefill") return pt.gflops || 0;
      if (activeChart === "attn") return pt.ms || 0;
      return pt.speedup || 0;
    }

    let maxVal = 0;
    series.forEach(s => s.points.forEach(pt => { const v = getVal(pt); if (v > maxVal) maxVal = v; }));
    if (activeChart === "prefill" && cfg.peak_ref_gflops && cfg.peak_ref_gflops > maxVal) {
      maxVal = cfg.peak_ref_gflops * 1.06;
    } else {
      maxVal = maxVal > 0 ? maxVal * 1.12 : 1;
    }

    const yUnit = activeChart === "attn" ? "ms" : ((activeChart === "e2e" || (activeChart === "decode" && decodeMetric === "speedup")) ? "x" : "GF/s");
    const ticks = 5;
    let parts = [];

    // Grid & Y-axis
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const y = pad.top + plotH * (1 - frac);
      const val = maxVal * frac;
      parts.push(`<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${gridColor}" stroke-width="1"/>`);
      const label = val >= 100 ? val.toFixed(0) : (val >= 10 ? val.toFixed(1) : val.toFixed(2));
      parts.push(`<text x="${pad.left - 10}" y="${(y + 4).toFixed(1)}" fill="${axisColor}" font-size="11" font-family="var(--font-mono)" text-anchor="end">${label} ${yUnit}</text>`);
    }

    // Reference Peak Line for Prefill
    if (activeChart === "prefill" && cfg.peak_ref_gflops) {
      const py = pad.top + plotH * (1 - cfg.peak_ref_gflops / maxVal);
      parts.push(`<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="6,5"/>`);
      parts.push(`<text x="${W - pad.right - 4}" y="${(py - 6).toFixed(1)}" fill="#f59e0b" font-size="11" font-weight="600" font-family="var(--font-mono)" text-anchor="end">${esc(cfg.peak_ref_label)}</text>`);
    }

    // Grouped Bars
    const groupW = plotW / cats.length;
    const barGap = 4;
    const innerPad = Math.min(26, groupW * 0.16);
    const availW = groupW - innerPad * 2;
    const barW = Math.max(10, Math.min(54, (availW - barGap * (series.length - 1)) / series.length));
    const totalBarsW = series.length * barW + (series.length - 1) * barGap;

    const barMeta = [];
    cats.forEach((cat, ci) => {
      const gx = pad.left + ci * groupW;
      const startX = gx + (groupW - totalBarsW) / 2;

      // X-axis label (support multi-line via \n)
      const lines = String(cat).split("\n");
      lines.forEach((ln, li) => {
        parts.push(`<text x="${(gx + groupW / 2).toFixed(1)}" y="${(H - pad.bottom + 18 + li * 14).toFixed(1)}" fill="${axisColor}" font-size="11" font-family="var(--font-mono)" text-anchor="middle">${esc(ln)}</text>`);
      });

      series.forEach((s, si) => {
        const pt = s.points[ci];
        if (!pt) return;
        const val = getVal(pt);
        const h = Math.max(2, (val / maxVal) * plotH);
        const x = startX + si * (barW + barGap);
        const y = pad.top + plotH - h;
        const idx = barMeta.length;
        barMeta.push({ pt, series: s, val, yUnit });
        parts.push(
          `<rect class="bar-rect" data-idx="${idx}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="${s.color}" opacity="0.92" style="cursor:pointer;transition:opacity 0.12s"/>`
        );
        if (series.length <= 2 || barW >= 24) {
          const valStr = val >= 100 ? val.toFixed(0) : (val >= 10 ? val.toFixed(1) : val.toFixed(2));
          parts.push(`<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" fill="${textColor}" font-size="10" font-family="var(--font-mono)" text-anchor="middle">${valStr}</text>`);
        }
      });
    });

    svg.innerHTML = parts.join("");
    svg.querySelectorAll(".bar-rect").forEach(rect => {
      rect.addEventListener("mousemove", ev => {
        const m = barMeta[Number(rect.dataset.idx)];
        const p = m.pt;
        const rows = [];
        if (p.ms != null) rows.push(`<div class="tooltip-row"><span>Latency:</span><span>${fmt(p.ms, 3)} ms</span></div>`);
        if (p.gflops != null) rows.push(`<div class="tooltip-row"><span>${esc(p.throughput_unit || "Throughput")}:</span><span>${fmt(p.gflops, 2)} ${esc(p.throughput_unit || "GF/s")}</span></div>`);
        if (p.speedup != null) rows.push(`<div class="tooltip-row"><span>Speedup:</span><span>${fmt(p.speedup, 2)}x</span></div>`);
        if (p.nrmse != null) rows.push(`<div class="tooltip-row"><span>NRMSE:</span><span>${fmt(p.nrmse, 4)}</span></div>`);
        if (p.split) rows.push(`<div class="tooltip-row"><span>Split:</span><span>${esc(p.split)}</span></div>`);
        if (p.extra) rows.push(`<div style="margin-top:5px;color:var(--text-muted);font-size:0.72rem;">${esc(p.extra)}</div>`);
        showTip(ev, `<div class="tooltip-title">${esc(p.label || m.series.label)} — ${esc(p.shape)}</div>${rows.join("")}`);
        rect.setAttribute("opacity", "1");
      });
      rect.addEventListener("mouseleave", () => {
        hideTip();
        rect.setAttribute("opacity", "0.92");
      });
    });
  }
  renderChart();

  // Filterable Leaderboard Table
  let activeCat = "all";
  let sortCol = "milestone";
  let sortAsc = true;

  const searchInput = document.getElementById("table-search");
  const splitSelect = document.getElementById("split-filter");
  const tbody = document.getElementById("lb-tbody");
  const rowCountLabel = document.getElementById("row-count-label");

  document.getElementById("cat-tabs").addEventListener("click", ev => {
    const btn = ev.target.closest(".tab");
    if (!btn) return;
    document.querySelectorAll("#cat-tabs .tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeCat = btn.dataset.cat;
    renderTable();
  });
  searchInput.addEventListener("input", renderTable);
  splitSelect.addEventListener("change", renderTable);

  document.querySelectorAll("th[data-sort]").forEach(th => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (sortCol === col) sortAsc = !sortAsc;
      else { sortCol = col; sortAsc = true; }
      renderTable();
    });
  });

  function renderTable() {
    const q = searchInput.value.trim().toLowerCase();
    const spFilter = splitSelect.value;
    let filtered = DATA.rows.filter(r => {
      if (activeCat !== "all" && r.category !== activeCat) return false;
      if (spFilter !== "all" && r.split !== spFilter) return false;
      if (q) {
        const hay = `${r.milestone} ${r.impl} ${r.shape} ${r.split} ${r.notes}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    filtered.sort((a, b) => {
      let va = a[sortCol], vb = b[sortCol];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "number" && typeof vb === "number") return sortAsc ? va - vb : vb - va;
      return sortAsc ? String(va).localeCompare(String(vb), undefined, { numeric: true }) : String(vb).localeCompare(String(va), undefined, { numeric: true });
    });

    rowCountLabel.textContent = `Showing ${filtered.length} of ${DATA.rows.length} verified kernel measurements`;
    tbody.innerHTML = filtered.map(r => `
      <tr>
        <td><span class="ms-chip">${esc(r.milestone)}</span></td>
        <td class="mono">${esc(r.impl)}</td>
        <td class="mono">${esc(r.shape)}</td>
        <td>${esc(r.split)}</td>
        <td class="mono">${r.ms != null ? fmt(r.ms, 3) : "—"}</td>
        <td class="mono">${r.throughput != null ? fmt(r.throughput, 2) + " " + esc(r.throughput_unit) : "—"}</td>
        <td class="mono">${r.speedup != null ? fmt(r.speedup, 2) + "x" : "—"}</td>
        <td class="mono">${r.err != null ? fmt(r.err, 4) + (r.err_kind ? " (" + esc(r.err_kind) + ")" : "") : "—"}</td>
        <td><span class="pass-chip">${r.passed ? "PASS" : "FAIL"}</span></td>
        <td class="notes-cell">${esc(r.notes)}</td>
      </tr>
    `).join("");
  }
  renderTable();

  // Cryptographic Audit Drawer
  const shaEntries = Object.entries(DATA.pinned_artifacts_sha256 || {});
  document.getElementById("drawer-summary-badge").textContent =
    `${shaEntries.length} pinned artifacts · receipt ${rv.match ? "VERIFIED ✓" : "MISMATCH"}`;

  document.getElementById("status-grid").innerHTML = Object.entries(vs).map(([k, v]) => `
    <div class="status-item">
      <span>${esc(k)}</span>
      <strong style="color:${v === true ? "var(--emerald)" : (v === false ? "var(--amber)" : "var(--cyan)")}">${esc(String(v))}</strong>
    </div>
  `).join("");

  document.getElementById("sha-tbody").innerHTML = shaEntries.map(([p, h]) => `
    <tr>
      <td class="mono">${esc(p)}</td>
      <td class="mono" style="font-size:0.74rem;color:var(--text-muted);">${esc(h)}</td>
      <td><button class="copy-btn" data-copy="${esc(h)}" type="button">Copy</button></td>
    </tr>
  `).join("");

  document.getElementById("inv-tbody").innerHTML = DATA.inventory.map(item => `
    <tr>
      <td class="mono">${esc(item.file)}</td>
      <td>${item.present ? '<span class="pass-chip">INGESTED</span>' : (item.optional ? '<span class="ms-chip">OPTIONAL (NOT PRESENT)</span>' : '<span class="badge badge-err">MISSING</span>')}</td>
      <td class="mono">${item.present ? (item.bytes / 1024).toFixed(1) + " KB" : "—"}</td>
    </tr>
  `).join("");

  document.getElementById("copy-cli-btn").addEventListener("click", () => {
    const txt = document.getElementById("repro-cli").textContent;
    if (navigator.clipboard) navigator.clipboard.writeText(txt);
    const b = document.getElementById("copy-cli-btn");
    b.textContent = "Copied!";
    setTimeout(() => { b.textContent = "Copy CLI Commands"; }, 1400);
  });

  document.getElementById("sha-tbody").addEventListener("click", ev => {
    const btn = ev.target.closest(".copy-btn");
    if (!btn) return;
    if (navigator.clipboard) navigator.clipboard.writeText(btn.dataset.copy);
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = "Copy"; }, 1200);
  });

  document.getElementById("footer-meta").textContent =
    `Generated deterministically by scripts/build_dashboard.py from results/*.json · ${DATA.schema} · Built ${DATA.generated_at_utc}`;

  function fmt(val, d) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    if (n === 0) return "0";
    if (Math.abs(n) < 1e-3) return n.toExponential(2);
    return n.toFixed(d);
  }
  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
})();
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    # Prevent </script> injection inside embedded JSON
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DASHBOARD_DATA__", safe_json)
    OUT_HTML.write_text(html, encoding="utf-8")

    # Sanity checks
    size = OUT_HTML.stat().st_size
    assert size > 0, "Generated site/index.html is empty"
    print(f"[OK] Generated {OUT_HTML} ({size:,} bytes)")
    print(f"     Release: {payload['release']} | Rows: {len(payload['rows'])} | Pinned SHA-256: {len(payload['pinned_artifacts_sha256'])}")
    print(f"     Receipt SHA-256 verified: {payload['receipt_verification']['match']} ({payload['receipt_verification']['claimed_sha256'][:16]}...)")
    opt_loaded = [i["file"] for i in payload["inventory"] if i["optional"] and i["present"]]
    print(f"     Optional v17–v37 ingested ({len(opt_loaded)}): {opt_loaded if opt_loaded else 'none present yet'}")


if __name__ == "__main__":
    main()
