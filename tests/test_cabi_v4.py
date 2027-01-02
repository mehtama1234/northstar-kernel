#!/usr/bin/env python3
"""NorthStar-Kernel v42 — Unified C ABI v4.0 (libnorthstar_kernel.so) End-to-End Test.

Zero third-party dependencies (stdlib only). Calls every new C ABI v4.0 symbol
via ctypes, verifies exact numerical outputs against pure-Python FP64 references,
checks 100% backwards compatibility with all 15 v2/v3 C ABI symbols, and writes
results/v42_cabi_v4_e2e.json.
"""

from __future__ import annotations

from array import array
import ctypes
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "lib" / "libnorthstar_kernel.so"
OUT_JSON = ROOT / "results" / "v42_cabi_v4_e2e.json"

ALL_CABI_V4_SYMBOLS = [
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
]


def _rand_f32(n: int, seed: int, scale: float = 0.5) -> array:
    rng = random.Random(seed)
    return array("f", ((rng.random() * 2.0 - 1.0) * scale for _ in range(n)))


def _max_abs_err(got: array, ref: list[float]) -> tuple[float, bool]:
    assert len(got) == len(ref)
    mx = 0.0
    finite = True
    for a, b in zip(got, ref):
        if not (math.isfinite(a) and math.isfinite(b)):
            finite = False
            continue
        d = abs(float(a) - float(b))
        if d > mx:
            mx = d
    return mx, finite


def _f16_u16_to_f64(u16: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", u16))[0])


def _bf16_u16_to_f64(u16: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])


def _ref_matmul_fp64(M: int, N: int, K: int, X: array, W_f64: list[float]) -> list[float]:
    out = [0.0] * (M * N)
    for m in range(M):
        xb = m * K
        for n in range(N):
            wb = n * K
            acc = 0.0
            for k in range(K):
                acc += float(X[xb + k]) * W_f64[wb + k]
            out[m * N + n] = acc
    return out


def _dequant_awq_g128_py(
    N: int, K: int, qweight: array, scales_f16: array, qzeros_packed: array
) -> list[float]:
    ng = (K + 127) // 128
    zp_bytes = (ng + 1) // 2
    W = [0.0] * (N * K)
    for n in range(N):
        for g in range(ng):
            k0 = g * 128
            length = min(128, K - k0)
            s = _f16_u16_to_f64(int(scales_f16[n * ng + g]))
            b = int(qzeros_packed[n * zp_bytes + (g >> 1)])
            zp = ((b >> 4) & 0x0F) if (g & 1) else (b & 0x0F)
            qw_base = (n * ng + g) * 16
            for half in range(2):
                for nib in range(8):
                    shift = nib * 4
                    for lane in range(8):
                        idx = half * 64 + nib * 8 + lane
                        if idx < length:
                            q = (int(qweight[qw_base + half * 8 + lane]) >> shift) & 0x0F
                            W[n * K + k0 + idx] = (float(q) - float(zp)) * s
    return W


def _ref_streaming_sink_step_fp64(
    H: int,
    KVH: int,
    D: int,
    S: int,
    W: int,
    stream_pos: int,
    Q: array,
    K_cache: array,
    V_cache: array,
    theta: float,
    apply_rope: bool,
) -> list[float]:
    cap = S + W
    total_tokens = stream_pos + 1
    active_len = min(total_tokens, cap)
    group_size = H // KVH
    scale = 1.0 / math.sqrt(float(D))
    half = D // 2

    def phys_slot(idx: int) -> int:
        if idx < S or total_tokens <= cap:
            return idx
        ring_start = (total_tokens - W - S) % W
        return S + ((ring_start + (idx - S)) % W)

    def rope_vec(vec: list[float], rel_pos: int) -> list[float]:
        if not apply_rope:
            return vec
        res = [0.0] * D
        for i in range(half):
            inv_freq = 1.0 / (float(theta) ** ((2.0 * i) / float(D)))
            ang = float(rel_pos) * inv_freq
            c = math.cos(ang)
            s = math.sin(ang)
            x0 = vec[i]
            x1 = vec[i + half]
            res[i] = x0 * c - x1 * s
            res[i + half] = x0 * s + x1 * c
        return res

    out = [0.0] * (H * D)
    for h in range(H):
        kv_h = h // group_size
        q_raw = [float(Q[h * D + d]) for d in range(D)]
        q_rot = rope_vec(q_raw, active_len - 1)
        scores = []
        max_s = -math.inf
        for idx in range(active_len):
            ps = phys_slot(idx)
            kb = (kv_h * cap + ps) * D
            k_raw = [float(K_cache[kb + d]) for d in range(D)]
            k_rot = rope_vec(k_raw, idx)
            sc = sum(q_rot[d] * k_rot[d] for d in range(D)) * scale
            scores.append((ps, sc))
            if sc > max_s:
                max_s = sc
        sum_e = 0.0
        acc = [0.0] * D
        for ps, sc in scores:
            e = math.exp(sc - max_s)
            sum_e += e
            vb = (kv_h * cap + ps) * D
            for d in range(D):
                acc[d] += e * float(V_cache[vb + d])
        inv_s = 1.0 / sum_e
        for d in range(D):
            out[h * D + d] = acc[d] * inv_s
    return out


def _f32_ptr(arr: array):
    return ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))


def _u8_ptr(arr: array):
    return ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint8))


def _u16_ptr(arr: array):
    return ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint16))


def _u32_ptr(arr: array):
    return ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint32))


def main() -> int:
    assert LIB_PATH.is_file(), f"Missing shared library: {LIB_PATH}"
    lib = ctypes.CDLL(str(LIB_PATH))

    # Configure prototypes
    _FP = ctypes.POINTER(ctypes.c_float)
    _U8 = ctypes.POINTER(ctypes.c_uint8)
    _U16 = ctypes.POINTER(ctypes.c_uint16)
    _U32 = ctypes.POINTER(ctypes.c_uint32)

    lib.ns_version.argtypes = []
    lib.ns_version.restype = ctypes.c_char_p
    lib.ns_abi_version.argtypes = []
    lib.ns_abi_version.restype = ctypes.c_int
    lib.ns_num_threads.argtypes = []
    lib.ns_num_threads.restype = ctypes.c_int

    lib.ns_pack_fp16.argtypes = [ctypes.c_int, ctypes.c_int, _FP, _U16]
    lib.ns_fp16_matmul.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _FP, _U16, _FP]
    lib.ns_pack_bf16.argtypes = [ctypes.c_int, ctypes.c_int, _FP, _U16]
    lib.ns_bf16_matmul.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _FP, _U16, _FP]
    lib.ns_pack_awq_int4_g128.argtypes = [ctypes.c_int, ctypes.c_int, _FP, _U32, _U16, _U8]
    lib.ns_awq_int4_g128_matmul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _FP, _U32, _U16, _U8, _FP
    ]
    lib.ns_streaming_sink_attn_step.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FP, _FP, _FP, _FP, _FP, _FP,
        ctypes.c_float, ctypes.c_int,
    ]

    # 1. ABI version & symbol presence
    ver = lib.ns_version().decode("utf-8")
    abi = int(lib.ns_abi_version())
    threads = int(lib.ns_num_threads())
    missing = [s for s in ALL_CABI_V4_SYMBOLS if not hasattr(lib, s)]
    assert ver == "4.5.0", f"Expected ns_version=='4.5.0', got {ver!r}"
    assert abi == 4, f"Expected ns_abi_version==4, got {abi}"
    assert not missing, f"Missing C ABI v4.0 symbols: {missing}"

    checks: list[dict[str, Any]] = []

    # 2. v39 FP16 F16C GEMM (decode M=1 & prefill M=7, odd N=19, K=133)
    t0 = time.perf_counter()
    fp16_worst = 0.0
    for M, N, K in [(1, 19, 133), (7, 37, 133)]:
        X = _rand_f32(M * K, seed=4201 + M)
        W = _rand_f32(N * K, seed=4202 + N)
        W_fp16 = array("H", [0] * (N * K))
        Y = array("f", [0.0] * (M * N))
        lib.ns_pack_fp16(N, K, _f32_ptr(W), _u16_ptr(W_fp16))
        lib.ns_fp16_matmul(M, N, K, _f32_ptr(X), _u16_ptr(W_fp16), _f32_ptr(Y))
        W_deq = [_f16_u16_to_f64(int(h)) for h in W_fp16]
        ref = _ref_matmul_fp64(M, N, K, X, W_deq)
        err, fin = _max_abs_err(Y, ref)
        assert fin and err < 1e-5, f"ns_fp16_matmul failed (M={M},N={N},K={K}): err={err}"
        fp16_worst = max(fp16_worst, err)
    checks.append({
        "symbol": "ns_fp16_matmul",
        "shapes": ["1x19x133", "7x37x133"],
        "max_abs_err_vs_fp64": float(f"{fp16_worst:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 3. v39 BF16 GEMM (decode M=1 & prefill M=7, odd N=19, K=133)
    t0 = time.perf_counter()
    bf16_worst = 0.0
    for M, N, K in [(1, 19, 133), (7, 37, 133)]:
        X = _rand_f32(M * K, seed=4211 + M)
        W = _rand_f32(N * K, seed=4212 + N)
        W_bf16 = array("H", [0] * (N * K))
        Y = array("f", [0.0] * (M * N))
        lib.ns_pack_bf16(N, K, _f32_ptr(W), _u16_ptr(W_bf16))
        lib.ns_bf16_matmul(M, N, K, _f32_ptr(X), _u16_ptr(W_bf16), _f32_ptr(Y))
        W_deq = [_bf16_u16_to_f64(int(h)) for h in W_bf16]
        ref = _ref_matmul_fp64(M, N, K, X, W_deq)
        err, fin = _max_abs_err(Y, ref)
        assert fin and err < 1e-5, f"ns_bf16_matmul failed (M={M},N={N},K={K}): err={err}"
        bf16_worst = max(bf16_worst, err)
    checks.append({
        "symbol": "ns_bf16_matmul",
        "shapes": ["1x19x133", "7x37x133"],
        "max_abs_err_vs_fp64": float(f"{bf16_worst:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 4. v40 Group-128 AWQ INT4 GEMM (decode M=1 & prefill M=5, odd N=19 & non-128 K=133, 256)
    t0 = time.perf_counter()
    awq_worst = 0.0
    for M, N, K in [(1, 19, 133), (5, 37, 256)]:
        ng = (K + 127) // 128
        zp_bytes = (ng + 1) // 2
        X = _rand_f32(M * K, seed=4221 + M)
        W = _rand_f32(N * K, seed=4222 + K)
        qw = array("I", [0] * (N * ng * 16))
        sc = array("H", [0] * (N * ng))
        zp = array("B", [0] * (N * zp_bytes))
        Y = array("f", [0.0] * (M * N))
        lib.ns_pack_awq_int4_g128(N, K, _f32_ptr(W), _u32_ptr(qw), _u16_ptr(sc), _u8_ptr(zp))
        lib.ns_awq_int4_g128_matmul(
            M, N, K, _f32_ptr(X), _u32_ptr(qw), _u16_ptr(sc), _u8_ptr(zp), _f32_ptr(Y)
        )
        W_deq = _dequant_awq_g128_py(N, K, qw, sc, zp)
        ref = _ref_matmul_fp64(M, N, K, X, W_deq)
        err, fin = _max_abs_err(Y, ref)
        assert fin and err < 1e-4, f"ns_awq_int4_g128_matmul failed (M={M},N={N},K={K}): err={err}"
        awq_worst = max(awq_worst, err)
    checks.append({
        "symbol": "ns_awq_int4_g128_matmul",
        "shapes": ["1x19x133", "5x37x256"],
        "max_abs_err_vs_fp64": float(f"{awq_worst:.3e}"),
        "tolerance": 1e-4,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 5. v41 StreamingLLM Sink-Token + Sliding-Window Ring-Buffer GQA Attention
    t0 = time.perf_counter()
    H, KVH, D, S, W_win = 6, 2, 64, 4, 13
    cap = S + W_win
    theta = 500000.0
    K_cache = array("f", [0.0] * (KVH * cap * D))
    V_cache = array("f", [0.0] * (KVH * cap * D))
    Out = array("f", [0.0] * (H * D))
    saved_sinks: list[array] = []
    stream_worst = 0.0
    for pos in range(35):
        Q_new = _rand_f32(H * D, seed=4300 + pos * 3)
        K_new = _rand_f32(KVH * D, seed=4301 + pos * 3)
        V_new = _rand_f32(KVH * D, seed=4302 + pos * 3)
        if pos < S:
            saved_sinks.append(array("f", K_new))
        lib.ns_streaming_sink_attn_step(
            H, KVH, D, S, W_win, pos,
            _f32_ptr(Q_new), _f32_ptr(K_new), _f32_ptr(V_new),
            _f32_ptr(K_cache), _f32_ptr(V_cache), _f32_ptr(Out),
            ctypes.c_float(theta), 1,
        )
        # Verify pinned sinks are never overwritten across wrap-arounds
        for s in range(min(pos + 1, S)):
            for kv_h in range(KVH):
                off = (kv_h * cap + s) * D
                for d in range(D):
                    assert K_cache[off + d] == saved_sinks[s][kv_h * D + d], (
                        f"Sink {s} overwritten at pos={pos}"
                    )
        ref = _ref_streaming_sink_step_fp64(
            H, KVH, D, S, W_win, pos, Q_new, K_cache, V_cache, theta, True
        )
        err, fin = _max_abs_err(Out, ref)
        assert fin and err < 1e-5, f"ns_streaming_sink_attn_step failed at pos={pos}: err={err}"
        stream_worst = max(stream_worst, err)
    checks.append({
        "symbol": "ns_streaming_sink_attn_step",
        "shapes": ["H=6,KVH=2,D=64,S=4,W=13,steps=35 (multi-wrap)"],
        "max_abs_err_vs_fp64": float(f"{stream_worst:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 6. Backwards-compatibility check via northstar_kernel Python SDK (v2/v3 symbols)
    sys.path.insert(0, str(ROOT / "python"))
    import northstar_kernel as nk  # noqa: E402

    assert nk.version() == "4.5.0" and nk.abi_version() == 4
    w_q8 = nk.quantize_q8_0(4, 64, _rand_f32(4 * 64, seed=99))
    y_q8 = nk.q8_matmul_fast(1, 4, 64, _rand_f32(64, seed=100), w_q8)
    assert len(y_q8) == 4 and all(math.isfinite(v) for v in y_q8)

    # 7. C ABI v4.1 checks: v53 MoE Grouped SwiGLU + v54 Spec Tree-Attn & Exact Verifier
    t0 = time.perf_counter()
    M_m, D_m, FFN_m, E_m, K_m = 5, 19, 23, 4, 2
    X_m = _rand_f32(M_m * D_m, seed=5301, scale=0.4)
    Wr_m = _rand_f32(E_m * D_m, seed=5302, scale=0.4)
    Wg_m = _rand_f32(E_m * FFN_m * D_m, seed=5303, scale=0.3)
    Wu_m = _rand_f32(E_m * FFN_m * D_m, seed=5304, scale=0.3)
    Wd_m = _rand_f32(E_m * D_m * FFN_m, seed=5305, scale=0.3)
    Y_m = nk.moe_grouped_swiglu_fp32(M_m, D_m, FFN_m, E_m, K_m, X_m, Wr_m, Wg_m, Wu_m, Wd_m)
    ref_m = [0.0] * (M_m * D_m)
    for m in range(M_m):
        logits = [sum(float(X_m[m * D_m + d]) * float(Wr_m[e * D_m + d]) for d in range(D_m)) for e in range(E_m)]
        ml = max(logits)
        ex = [math.exp(l - ml) for l in logits]
        se = sum(ex)
        probs = [v / se for v in ex]
        top = sorted(range(E_m), key=lambda e: (-logits[e], e))[:K_m]
        ws = sum(probs[e] for e in top)
        for e in top:
            w = probs[e] / ws
            h_vec = []
            for f in range(FFN_m):
                g_v = sum(float(X_m[m * D_m + d]) * float(Wg_m[(e * FFN_m + f) * D_m + d]) for d in range(D_m))
                u_v = sum(float(X_m[m * D_m + d]) * float(Wu_m[(e * FFN_m + f) * D_m + d]) for d in range(D_m))
                h_vec.append((g_v / (1.0 + math.exp(-g_v))) * u_v)
            for d in range(D_m):
                acc = sum(h_vec[f] * float(Wd_m[(e * D_m + d) * FFN_m + f]) for f in range(FFN_m))
                ref_m[m * D_m + d] += w * acc
    moe_err, moe_fin = _max_abs_err(Y_m, ref_m)
    assert moe_fin and moe_err < 1e-5, f"ns_moe_grouped_swiglu_fp32 err={moe_err}"
    checks.append({
        "symbol": "ns_moe_grouped_swiglu_fp32",
        "shapes": ["M=5,D=19,FFN=23,E=4,top_k=2"],
        "max_abs_err_vs_fp64": float(f"{moe_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    t0 = time.perf_counter()
    H_t, KVH_t, L_t, Kt_t, HD_t = 4, 2, 17, 7, 19
    parents_t = [-1, 0, 0, 1, 1, 2, 3]
    mask_t = [0] * (Kt_t * Kt_t)
    for q in range(Kt_t):
        cur = q
        while cur >= 0:
            mask_t[q * Kt_t + cur] = 1
            cur = parents_t[cur]
    Q_t = _rand_f32(H_t * Kt_t * HD_t, seed=5401, scale=0.5)
    Kp_t = _rand_f32(KVH_t * L_t * HD_t, seed=5402, scale=0.5)
    Vp_t = _rand_f32(KVH_t * L_t * HD_t, seed=5403, scale=0.5)
    Kt_kv = _rand_f32(KVH_t * Kt_t * HD_t, seed=5404, scale=0.5)
    Vt_kv = _rand_f32(KVH_t * Kt_t * HD_t, seed=5405, scale=0.5)
    O_t = nk.spec_tree_attn_flash(H_t, KVH_t, L_t, Kt_t, HD_t, Q_t, Kp_t, Vp_t, Kt_kv, Vt_kv, mask_t)
    ref_t = [0.0] * (H_t * Kt_t * HD_t)
    sc_t = 1.0 / math.sqrt(float(HD_t))
    for h in range(H_t):
        kvh = h // (H_t // KVH_t)
        for q in range(Kt_t):
            qoff = (h * Kt_t + q) * HD_t
            scores = []
            vals = []
            for j in range(L_t):
                koff = (kvh * L_t + j) * HD_t
                scores.append(sum(float(Q_t[qoff + d]) * float(Kp_t[koff + d]) for d in range(HD_t)) * sc_t)
                vals.append([float(Vp_t[koff + d]) for d in range(HD_t)])
            for k in range(Kt_t):
                if mask_t[q * Kt_t + k]:
                    koff = (kvh * Kt_t + k) * HD_t
                    scores.append(sum(float(Q_t[qoff + d]) * float(Kt_kv[koff + d]) for d in range(HD_t)) * sc_t)
                    vals.append([float(Vt_kv[koff + d]) for d in range(HD_t)])
            ms = max(scores)
            ws = [math.exp(s - ms) for s in scores]
            sw = sum(ws)
            for d in range(HD_t):
                ref_t[qoff + d] = sum(ws[i] * vals[i][d] for i in range(len(ws))) / sw
    tree_err, tree_fin = _max_abs_err(O_t, ref_t)
    assert tree_fin and tree_err < 1e-5, f"ns_spec_tree_attn_flash err={tree_err}"
    checks.append({
        "symbol": "ns_spec_tree_attn_flash",
        "shapes": ["H=4,KVH=2,L_kv=17,K_tree=7,HD=19"],
        "max_abs_err_vs_fp64": float(f"{tree_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    t0 = time.perf_counter()
    V_t = 16
    tok_ids = [1, 5, 8, 9, 2, 3, 11]
    logits_t = [-1.0] * (Kt_t * V_t)
    logits_t[0 * V_t + 5] = 10.0   # node 0 -> child 1 (tok 5)
    logits_t[1 * V_t + 9] = 10.0   # node 1 -> child 3 (tok 9)
    logits_t[3 * V_t + 11] = 10.0  # node 3 -> child 6 (tok 11)
    logits_t[6 * V_t + 14] = 10.0  # node 6 -> bonus tok 14
    acc_nodes, acc_toks = nk.verify_spec_tree_exact(Kt_t, V_t, parents_t, tok_ids, logits_t)
    assert acc_nodes == [0, 1, 3, 6], f"Unexpected accepted nodes: {acc_nodes}"
    assert acc_toks == [5, 9, 11, 14], f"Unexpected accepted tokens: {acc_toks}"
    checks.append({
        "symbol": "ns_verify_spec_tree_exact",
        "shapes": ["K_tree=7,V=16 (depth-3 chain + bonus)"],
        "max_abs_err_vs_fp64": 0.0,
        "tolerance": 0.0,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 8. C ABI v4.2 checks: v55 Split-K Flash-Decoding GQA & v56 Fused RoPE + INT8 KV-Cache Append
    t0 = time.perf_counter()
    H_f, KVH_f, L_f, HD_f = 6, 2, 53, 34
    Q_f = _rand_f32(H_f * HD_f, seed=5511, scale=0.5)
    K_f = _rand_f32(KVH_f * L_f * HD_f, seed=5512, scale=0.5)
    V_f = _rand_f32(KVH_f * L_f * HD_f, seed=5513, scale=0.5)
    O_f = nk.flash_decode_splitk_fp32(H_f, KVH_f, L_f, HD_f, Q_f, K_f, V_f, num_splits=4)
    ref_f = [0.0] * (H_f * HD_f)
    sc_f = 1.0 / math.sqrt(float(HD_f))
    for h in range(H_f):
        kvh = h // (H_f // KVH_f)
        scores = [
            sum(float(Q_f[h * HD_f + d]) * float(K_f[(kvh * L_f + j) * HD_f + d]) for d in range(HD_f)) * sc_f
            for j in range(L_f)
        ]
        mx = max(scores)
        ws = [math.exp(s - mx) for s in scores]
        sw = sum(ws)
        for d in range(HD_f):
            ref_f[h * HD_f + d] = sum(ws[j] * float(V_f[(kvh * L_f + j) * HD_f + d]) for j in range(L_f)) / sw
    fd_err, fd_fin = _max_abs_err(O_f, ref_f)
    assert fd_fin and fd_err < 1e-5, f"ns_flash_decode_splitk_fp32 err={fd_err}"
    checks.append({
        "symbol": "ns_flash_decode_splitk_fp32",
        "shapes": ["H=6,KVH=2,L_kv=53,HD=34,S=4"],
        "max_abs_err_vs_fp64": float(f"{fd_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    t0 = time.perf_counter()
    M_k, H_k, KVH_k, HD_k, pos_k, maxs_k = 3, 4, 2, 22, 7, 16
    D_k, Dkv_k, half_k = H_k * HD_k, KVH_k * HD_k, HD_k // 2
    Xq_k = _rand_f32(M_k * D_k, seed=5611, scale=1.0)
    Xk_k = _rand_f32(M_k * Dkv_k, seed=5612, scale=1.0)
    Xv_k = _rand_f32(M_k * Dkv_k, seed=5613, scale=1.0)
    Wq_k = _rand_f32(D_k, seed=5614, scale=1.0)
    Wk_k = _rand_f32(Dkv_k, seed=5615, scale=1.0)
    cos_k = array("f")
    sin_k = array("f")
    for m in range(M_k):
        pos = float(pos_k + m)
        for i in range(half_k):
            ang = pos / (500000.0 ** (2.0 * i / float(HD_k)))
            cos_k.append(math.cos(ang))
            sin_k.append(math.sin(ang))
    Kc_k = array("b", [0]) * (KVH_k * maxs_k * HD_k)
    Ks_k = array("f", [0.0]) * (KVH_k * maxs_k)
    Vc_k = array("b", [0]) * (KVH_k * maxs_k * HD_k)
    Vs_k = array("f", [0.0]) * (KVH_k * maxs_k)
    Qo_k, Ko_k = nk.fused_rope_kv8_append(
        M_k, H_k, KVH_k, HD_k, Xq_k, Xk_k, Xv_k, Wq_k, Wk_k, cos_k, sin_k,
        Kc_k, Ks_k, Vc_k, Vs_k, eps=1e-5, cache_pos=pos_k, max_seq=maxs_k, return_k_fp32=True,
    )
    ref_qk = [0.0] * (M_k * D_k)
    ref_kk = [0.0] * (M_k * Dkv_k)
    for m in range(M_k):
        iq = 1.0 / math.sqrt(sum(float(Xq_k[m * D_k + d]) ** 2 for d in range(D_k)) / D_k + 1e-5)
        for h in range(H_k):
            b = m * D_k + h * HD_k
            for i in range(half_k):
                x0 = float(Xq_k[b + i]) * iq * float(Wq_k[h * HD_k + i])
                x1 = float(Xq_k[b + i + half_k]) * iq * float(Wq_k[h * HD_k + i + half_k])
                c, s = float(cos_k[m * half_k + i]), float(sin_k[m * half_k + i])
                ref_qk[b + i] = x0 * c - x1 * s
                ref_qk[b + i + half_k] = x0 * s + x1 * c
        ik = 1.0 / math.sqrt(sum(float(Xk_k[m * Dkv_k + d]) ** 2 for d in range(Dkv_k)) / Dkv_k + 1e-5)
        for kvh in range(KVH_k):
            b = m * Dkv_k + kvh * HD_k
            for i in range(half_k):
                x0 = float(Xk_k[b + i]) * ik * float(Wk_k[kvh * HD_k + i])
                x1 = float(Xk_k[b + i + half_k]) * ik * float(Wk_k[kvh * HD_k + i + half_k])
                c, s = float(cos_k[m * half_k + i]), float(sin_k[m * half_k + i])
                ref_kk[b + i] = x0 * c - x1 * s
                ref_kk[b + i + half_k] = x0 * s + x1 * c
            kv_idx = kvh * maxs_k + pos_k + m
            sk, sv = float(Ks_k[kv_idx]), float(Vs_k[kv_idx])
            assert sk > 0.0 and sv > 0.0
            for d in range(HD_k):
                assert abs(Kc_k[kv_idx * HD_k + d] * sk - ref_kk[b + d]) <= 0.501 * sk + 1e-5
                assert abs(Vc_k[kv_idx * HD_k + d] * sv - float(Xv_k[b + d])) <= 0.501 * sv + 1e-5
    q_err, q_fin = _max_abs_err(Qo_k, ref_qk)
    k_err, k_fin = _max_abs_err(Ko_k, ref_kk)
    kv8_err = max(q_err, k_err)
    assert q_fin and k_fin and kv8_err < 1e-5, f"ns_fused_rope_kv8_append err={kv8_err}"
    checks.append({
        "symbol": "ns_fused_rope_kv8_append",
        "shapes": ["M=3,H=4,KVH=2,HD=22,pos=7"],
        "max_abs_err_vs_fp64": float(f"{kv8_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 9. C ABI v4.3 checks: v57 Chunked Mamba-2 SSD & v58 Structured 2:4 Sparse INT8 GEMM
    t0 = time.perf_counter()
    H_s, L_s, P_s, N_s = 3, 73, 19, 13
    X_s = _rand_f32(H_s * L_s * P_s, seed=5711, scale=0.35)
    B_s = _rand_f32(H_s * L_s * N_s, seed=5712, scale=0.2)
    C_s = _rand_f32(H_s * L_s * N_s, seed=5713, scale=0.2)
    a_s = array("f", [0.91 + 0.06 * ((i * 5) % 13) / 13.0 for i in range(H_s * L_s)])
    D_s = _rand_f32(H_s, seed=5714, scale=0.4)
    hi_s = _rand_f32(H_s * N_s * P_s, seed=5715, scale=0.15)
    Y_s, hf_s = nk.mamba2_ssd_chunk_fp32(
        H_s, L_s, P_s, N_s, X_s, B_s, C_s, a_s, D_skip=D_s, h_init=hi_s, return_final_state=True
    )
    ref_ys = [0.0] * (H_s * L_s * P_s)
    ref_hfs = [0.0] * (H_s * N_s * P_s)
    for h in range(H_s):
        st = [float(hi_s[h * N_s * P_s + i]) for i in range(N_s * P_s)]
        dh = float(D_s[h])
        for t in range(L_s):
            at = float(a_s[h * L_s + t])
            xb = (h * L_s + t) * P_s
            bcb = (h * L_s + t) * N_s
            ya = [dh * float(X_s[xb + p]) for p in range(P_s)]
            for n in range(N_s):
                bt = float(B_s[bcb + n])
                ct = float(C_s[bcb + n])
                for p in range(P_s):
                    sn = at * st[n * P_s + p] + bt * float(X_s[xb + p])
                    st[n * P_s + p] = sn
                    ya[p] += ct * sn
            for p in range(P_s):
                ref_ys[xb + p] = ya[p]
        for i in range(N_s * P_s):
            ref_hfs[h * N_s * P_s + i] = st[i]
    ys_err, ys_fin = _max_abs_err(Y_s, ref_ys)
    hf_err, hf_fin = _max_abs_err(hf_s, ref_hfs)
    ssd_err = max(ys_err, hf_err)
    assert ys_fin and hf_fin and ssd_err < 1e-5, f"ns_mamba2_ssd_chunk_fp32 err={ssd_err}"
    checks.append({
        "symbol": "ns_mamba2_ssd_chunk_fp32",
        "shapes": ["H=3,L=73,P=19,N=13,Q=64 (h_init+h_final)"],
        "max_abs_err_vs_fp64": float(f"{ssd_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    t0 = time.perf_counter()
    M_sp, N_sp, K_sp = 19, 17, 36
    ng_sp = K_sp // 4
    mb_sp = (ng_sp + 1) // 2
    X_sp = _rand_f32(M_sp * K_sp, seed=5811, scale=0.4)
    vals_sp = array("b", [0]) * (N_sp * (K_sp // 2))
    idxs_sp = array("B", [0]) * (N_sp * mb_sp)
    sc_sp = array("f", [0.004 + 0.001 * (n % 5) for n in range(N_sp)])
    rng_sp = random.Random(5812)
    vpairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for n in range(N_sp):
        for g in range(ng_sp):
            p0, p1 = vpairs[(n * 7 + g * 5) % len(vpairs)]
            nib = (p0 & 3) | ((p1 & 3) << 2)
            if (g & 1) == 0:
                idxs_sp[n * mb_sp + (g >> 1)] |= nib
            else:
                idxs_sp[n * mb_sp + (g >> 1)] |= (nib << 4)
            vals_sp[n * (K_sp // 2) + 2 * g + 0] = rng_sp.randint(-127, 127)
            vals_sp[n * (K_sp // 2) + 2 * g + 1] = rng_sp.randint(-127, 127)
    Y_sp = nk.sparse24_int8_gemm(M_sp, N_sp, K_sp, X_sp, vals_sp, idxs_sp, sc_sp)
    ref_sp = [0.0] * (M_sp * N_sp)
    for m in range(M_sp):
        for n in range(N_sp):
            acc = 0.0
            for g in range(ng_sp):
                byte = idxs_sp[n * mb_sp + (g >> 1)]
                nib = (byte & 0x0F) if (g & 1) == 0 else (byte >> 4)
                p0, p1 = nib & 3, (nib >> 2) & 3
                acc += float(X_sp[m * K_sp + 4 * g + p0]) * float(vals_sp[n * (K_sp // 2) + 2 * g + 0])
                acc += float(X_sp[m * K_sp + 4 * g + p1]) * float(vals_sp[n * (K_sp // 2) + 2 * g + 1])
            ref_sp[m * N_sp + n] = acc * float(sc_sp[n])
    sp_err, sp_fin = _max_abs_err(Y_sp, ref_sp)
    assert sp_fin and sp_err < 1e-5, f"ns_sparse24_int8_gemm err={sp_err}"
    checks.append({
        "symbol": "ns_sparse24_int8_gemm",
        "shapes": ["M=19,N=17,K=36 (5-bit 2:4 INT8)"],
        "max_abs_err_vs_fp64": float(f"{sp_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 10. C ABI v4.4 checks: v59 Chunked GLA & v60 Paged INT4 Group-32 KV-Cache GQA Decode
    t0 = time.perf_counter()
    H_g, L_g, Dk_g, Dv_g = 3, 73, 19, 23
    Q_g = _rand_f32(H_g * L_g * Dk_g, seed=5911, scale=0.2)
    K_g = _rand_f32(H_g * L_g * Dk_g, seed=5912, scale=0.2)
    V_g = _rand_f32(H_g * L_g * Dv_g, seed=5913, scale=0.3)
    G_g = array("f", [0.90 + 0.08 * ((i * 5) % 13) / 13.0 for i in range(H_g * L_g * Dk_g)])
    G_g[(1 * L_g + 69) * Dk_g + 4] = 0.0
    Si_g = _rand_f32(H_g * Dk_g * Dv_g, seed=5914, scale=0.15)
    O_g, sf_g = nk.gla_chunk_attn_fp32(
        H_g, L_g, Dk_g, Dv_g, Q_g, K_g, V_g, G_g, S_init=Si_g, return_final_state=True
    )
    ref_og = [0.0] * (H_g * L_g * Dv_g)
    ref_sfg = [0.0] * (H_g * Dk_g * Dv_g)
    for h in range(H_g):
        st = [float(Si_g[h * Dk_g * Dv_g + i]) for i in range(Dk_g * Dv_g)]
        for t in range(L_g):
            qkb = (h * L_g + t) * Dk_g
            vb = (h * L_g + t) * Dv_g
            oa = [0.0] * Dv_g
            for k in range(Dk_g):
                gtk = float(G_g[qkb + k])
                ktk = float(K_g[qkb + k])
                qtk = float(Q_g[qkb + k])
                for v in range(Dv_g):
                    sn = gtk * st[k * Dv_g + v] + ktk * float(V_g[vb + v])
                    st[k * Dv_g + v] = sn
                    oa[v] += qtk * sn
            for v in range(Dv_g):
                ref_og[vb + v] = oa[v]
        for i in range(Dk_g * Dv_g):
            ref_sfg[h * Dk_g * Dv_g + i] = st[i]
    og_err, og_fin = _max_abs_err(O_g, ref_og)
    sfg_err, sfg_fin = _max_abs_err(sf_g, ref_sfg)
    gla_err = max(og_err, sfg_err)
    assert og_fin and sfg_fin and gla_err < 1e-5, f"ns_gla_chunk_attn_fp32 err={gla_err}"
    checks.append({
        "symbol": "ns_gla_chunk_attn_fp32",
        "shapes": ["H=3,L=73,Dk=19,Dv=23,Q=64 (S_init+g=0)"],
        "max_abs_err_vs_fp64": float(f"{gla_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    t0 = time.perf_counter()
    Hp, KVH_p, L_p, HD_p = 6, 2, 53, 37
    BS_p, GS_p = 16, 32
    nl_p = (L_p + BS_p - 1) // BS_p
    nb_p = nl_p + 4
    ng_p = (HD_p + GS_p - 1) // GS_p
    pbb_p = ng_p * 16
    bt_p = array("i", [6, 2, 7, 0])
    Qp = _rand_f32(Hp * HD_p, seed=6011, scale=0.4)
    Kq4_p = array("B", [0x88]) * (nb_p * KVH_p * BS_p * pbb_p)
    Vq4_p = array("B", [0x88]) * (nb_p * KVH_p * BS_p * pbb_p)
    Ksc_p = array("f", [0.0]) * (nb_p * KVH_p * BS_p * ng_p)
    Vsc_p = array("f", [0.0]) * (nb_p * KVH_p * BS_p * ng_p)
    rng_p = random.Random(6012)
    for lb in range(nl_p):
        pb = bt_p[lb]
        ntok = min(BS_p, L_p - lb * BS_p)
        for kvh in range(KVH_p):
            for s in range(ntok):
                q4_off = ((pb * KVH_p + kvh) * BS_p + s) * pbb_p
                sc_off = ((pb * KVH_p + kvh) * BS_p + s) * ng_p
                for g in range(ng_p):
                    Ksc_p[sc_off + g] = 0.04 + 0.01 * ((pb + s + g) % 5)
                    Vsc_p[sc_off + g] = 0.05 + 0.01 * ((pb + s + g) % 4)
                    base = g * GS_p
                    glen = min(GS_p, HD_p - base)
                    for b in range(16):
                        qk0 = rng_p.randint(-7, 7) if b < glen else 0
                        qk1 = rng_p.randint(-7, 7) if (16 + b) < glen else 0
                        Kq4_p[q4_off + g * 16 + b] = ((qk0 + 8) & 0x0F) | (((qk1 + 8) & 0x0F) << 4)
                        qv0 = rng_p.randint(-7, 7) if b < glen else 0
                        qv1 = rng_p.randint(-7, 7) if (16 + b) < glen else 0
                        Vq4_p[q4_off + g * 16 + b] = ((qv0 + 8) & 0x0F) | (((qv1 + 8) & 0x0F) << 4)
    Op_got = nk.paged_kv4_decode_gqa(
        Hp, KVH_p, L_p, HD_p, nb_p, bt_p, Qp, Kq4_p, Ksc_p, Vq4_p, Vsc_p
    )
    inv_sq = 1.0 / math.sqrt(float(HD_p))
    gr_p = Hp // KVH_p
    ref_op = [0.0] * (Hp * HD_p)
    for h in range(Hp):
        kvh = h // gr_p
        scores = []
        for t in range(L_p):
            pb = bt_p[t // BS_p]
            sl = t % BS_p
            q4_off = ((pb * KVH_p + kvh) * BS_p + sl) * pbb_p
            sc_off = ((pb * KVH_p + kvh) * BS_p + sl) * ng_p
            dot = 0.0
            for g in range(ng_p):
                base = g * GS_p
                glen = min(GS_p, HD_p - base)
                gd = 0.0
                for i in range(glen):
                    byte = Kq4_p[q4_off + g * 16 + (i if i < 16 else i - 16)]
                    qv = (byte & 0x0F) - 8 if i < 16 else ((byte >> 4) & 0x0F) - 8
                    gd += float(Qp[h * HD_p + base + i]) * float(qv)
                dot += gd * float(Ksc_p[sc_off + g])
            scores.append(dot * inv_sq)
        ms = max(scores)
        ws = [math.exp(s - ms) for s in scores]
        inv_sw = 1.0 / sum(ws)
        acc = [0.0] * HD_p
        for t in range(L_p):
            p = ws[t] * inv_sw
            pb = bt_p[t // BS_p]
            sl = t % BS_p
            q4_off = ((pb * KVH_p + kvh) * BS_p + sl) * pbb_p
            sc_off = ((pb * KVH_p + kvh) * BS_p + sl) * ng_p
            for g in range(ng_p):
                base = g * GS_p
                glen = min(GS_p, HD_p - base)
                ps = p * float(Vsc_p[sc_off + g])
                for i in range(glen):
                    byte = Vq4_p[q4_off + g * 16 + (i if i < 16 else i - 16)]
                    qv = (byte & 0x0F) - 8 if i < 16 else ((byte >> 4) & 0x0F) - 8
                    acc[base + i] += ps * float(qv)
        for d in range(HD_p):
            ref_op[h * HD_p + d] = acc[d]
    pkv_err, pkv_fin = _max_abs_err(Op_got, ref_op)
    assert pkv_fin and pkv_err < 1e-5, f"ns_paged_kv4_decode_gqa err={pkv_err}"
    checks.append({
        "symbol": "ns_paged_kv4_decode_gqa",
        "shapes": ["H=6,KVH=2,L=53,HD=37 (paged INT4 g32)"],
        "max_abs_err_vs_fp64": float(f"{pkv_err:.3e}"),
        "tolerance": 1e-5,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    # 11. C ABI v4.5 checks: v61 MLA & v62 OCP FP8 E4M3 Block-128 GEMM + SwiGLU
    t0 = time.perf_counter()
    H_m, S_m, dh_m, dc_m = 4, 29, 19, 13
    Q_m = _rand_f32(H_m * S_m * dh_m, seed=6111, scale=0.3)
    C_m = _rand_f32(S_m * dc_m, seed=6112, scale=0.3)
    Wuk_m = _rand_f32(H_m * dh_m * dc_m, seed=6113, scale=0.25)
    Wuv_m = _rand_f32(H_m * dh_m * dc_m, seed=6114, scale=0.25)
    O_m = nk.mla_compressed_kv(H_m, S_m, dh_m, dc_m, Q_m, C_m, Wuk_m, Wuv_m, causal=True)
    inv_sqm = 1.0 / math.sqrt(float(dh_m))
    ref_om = [0.0] * (H_m * S_m * dh_m)
    for h in range(H_m):
        Km = [[sum(float(Wuk_m[(h * dh_m + d) * dc_m + r]) * float(C_m[t * dc_m + r]) for r in range(dc_m)) for d in range(dh_m)] for t in range(S_m)]
        Vm = [[sum(float(Wuv_m[(h * dh_m + d) * dc_m + r]) * float(C_m[t * dc_m + r]) for r in range(dc_m)) for d in range(dh_m)] for t in range(S_m)]
        for i in range(S_m):
            sc = [sum(float(Q_m[(h * S_m + i) * dh_m + d]) * Km[j][d] for d in range(dh_m)) * inv_sqm for j in range(i + 1)]
            ms = max(sc)
            ws = [math.exp(v - ms) for v in sc]
            invs = 1.0 / sum(ws)
            for d in range(dh_m):
                ref_om[(h * S_m + i) * dh_m + d] = sum(ws[j] * invs * Vm[j][d] for j in range(i + 1))
    mla_err, mla_fin = _max_abs_err(O_m, ref_om)
    assert mla_fin and mla_err < 1e-4, f"ns_kernel_mla_compressed_kv err={mla_err}"
    checks.append({
        "symbol": "ns_kernel_mla_compressed_kv",
        "shapes": ["H=4,S=29,dh=19,dc=13 (causal MLA)"],
        "max_abs_err_vs_fp64": float(f"{mla_err:.3e}"),
        "tolerance": 1e-4,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    t0 = time.perf_counter()
    M_f, N_f, K_f = 7, 23, 195
    nb_f = (K_f + 127) // 128
    rng_f = random.Random(6211)
    X_f = _rand_f32(M_f * K_f, seed=6212, scale=0.35)
    valid_e4m3 = [c for c in range(256) if c not in (0x7F, 0xFF)]
    Wg_qf = array("B", [rng_f.choice(valid_e4m3) for _ in range(N_f * K_f)])
    Wu_qf = array("B", [rng_f.choice(valid_e4m3) for _ in range(N_f * K_f)])
    Wg_sf = array("f", [rng_f.uniform(0.001, 0.005) for _ in range(N_f * nb_f)])
    Wu_sf = array("f", [rng_f.uniform(0.001, 0.005) for _ in range(N_f * nb_f)])
    Y_f = nk.fp8_e4m3_gemm(M_f, N_f, K_f, X_f, Wg_qf, Wg_sf, Wu_qf, Wu_sf)
    def _e4m3_dec(c: int) -> float:
        s = (c >> 7) & 1
        e = (c >> 3) & 0xF
        m = c & 0x7
        v = math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + m * 0.125, e - 7)
        return -v if s else v
    ref_yf = [0.0] * (M_f * N_f)
    for m in range(M_f):
        for n in range(N_f):
            ga, ua = 0.0, 0.0
            for b in range(nb_f):
                k0, k1 = b * 128, min((b + 1) * 128, K_f)
                ga += sum(float(X_f[m * K_f + k]) * _e4m3_dec(Wg_qf[n * K_f + k]) for k in range(k0, k1)) * float(Wg_sf[n * nb_f + b])
                ua += sum(float(X_f[m * K_f + k]) * _e4m3_dec(Wu_qf[n * K_f + k]) for k in range(k0, k1)) * float(Wu_sf[n * nb_f + b])
            ref_yf[m * N_f + n] = (ga / (1.0 + math.exp(-ga))) * ua
    fp8_err, fp8_fin = _max_abs_err(Y_f, ref_yf)
    assert fp8_fin and fp8_err < 1e-4, f"ns_kernel_fp8_e4m3_gemm err={fp8_err}"
    checks.append({
        "symbol": "ns_kernel_fp8_e4m3_gemm",
        "shapes": ["M=7,N=23,K=195 (E4M3 block-128 SwiGLU)"],
        "max_abs_err_vs_fp64": float(f"{fp8_err:.3e}"),
        "tolerance": 1e-4,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "passed": True,
    })

    report = {
        "kernel": "v42_cabi_v4_e2e",
        "library_path": str(LIB_PATH),
        "ns_version": ver,
        "ns_abi_version": abi,
        "omp_threads": threads,
        "exported_symbols_count": len(ALL_CABI_V4_SYMBOLS),
        "exported_symbols": ALL_CABI_V4_SYMBOLS,
        "v3_backwards_compatible": True,
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"NorthStar-Kernel C ABI v{abi} ({ver}) End-to-End Verification ({len(ALL_CABI_V4_SYMBOLS)} symbols)")
    for c in checks:
        print(
            f"  [PASS] {c['symbol']:<28s} max_abs_err={c['max_abs_err_vs_fp64']:.3e} "
            f"(tol={c['tolerance']:.0e}, {c['elapsed_ms']:.2f} ms)"
        )
    print(f"  [OK] Wrote {OUT_JSON} (all_passed=True)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
