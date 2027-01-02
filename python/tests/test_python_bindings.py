"""Verification & live latency benchmark suite for NorthStar-Kernel v2.0 Python bindings.

Zero third-party dependencies (stdlib only). Verifies every exported C API symbol
against pure-Python FP64 reference math and measures live Python-callable Q8_0 and
Q4_0 decode latencies.
"""

from __future__ import annotations

from array import array
import ctypes
import math
import random
import statistics
import struct
import time

import northstar_kernel as nk


def _rand_f32(n: int, seed: int, scale: float = 1.0) -> array:
    rng = random.Random(seed)
    return array("f", ((rng.random() * 2.0 - 1.0) * scale for _ in range(n)))


def _metrics(cand: array, ref: list[float]) -> tuple[float, float, float, float]:
    assert len(cand) == len(ref)
    max_abs = 0.0
    max_rel = 0.0
    sq_sum = 0.0
    dot = 0.0
    norm_c = 0.0
    norm_r = 0.0
    for c, r in zip(cand, ref):
        assert math.isfinite(c) and math.isfinite(r), f"Non-finite value: cand={c}, ref={r}"
        ae = abs(c - r)
        re = ae / max(abs(r), 1e-6)
        if ae > max_abs:
            max_abs = ae
        if re > max_rel:
            max_rel = re
        sq_sum += ae * ae
        dot += c * r
        norm_c += c * c
        norm_r += r * r
    rmse = math.sqrt(sq_sum / max(len(cand), 1))
    cos = dot / (math.sqrt(norm_c * norm_r) + 1e-30)
    return max_abs, max_rel, rmse, cos


def _dequant_q8_py(N: int, K: int, raw: bytes) -> list[float]:
    nb = K // nk.Q8_BLOCK_SIZE
    out: list[float] = []
    for idx in range(N * nb):
        off = idx * nk.Q8_BLOCK_BYTES
        vals = struct.unpack_from("<f32b", raw, off)
        scale = float(vals[0])
        for q in vals[1:]:
            out.append(scale * float(q))
    return out


def _dequant_q4_py(N: int, K: int, raw: bytes) -> list[float]:
    nb = K // nk.Q4_BLOCK_SIZE
    out: list[float] = []
    for idx in range(N * nb):
        off = idx * nk.Q4_BLOCK_BYTES
        vals = struct.unpack_from("<f16B", raw, off)
        scale = float(vals[0])
        qs = vals[1:]
        block = [0.0] * 32
        for i in range(16):
            lo = (qs[i] & 0x0F) - 8
            hi = (qs[i] >> 4) - 8
            block[i] = scale * float(lo)
            block[i + 16] = scale * float(hi)
        out.extend(block)
    return out


def _ref_matmul_fp64(M: int, N: int, K: int, X: array, W_deq: list[float]) -> list[float]:
    out = [0.0] * (M * N)
    for m in range(M):
        x_base = m * K
        for n in range(N):
            w_base = n * K
            acc = 0.0
            for k in range(K):
                acc += float(X[x_base + k]) * float(W_deq[w_base + k])
            out[m * N + n] = acc
    return out


def _ref_rmsnorm_swiglu_fp64(
    M: int, D: int, X: array, W: array, Gate: array, Up: array, eps: float
) -> list[float]:
    out = [0.0] * (M * D)
    for m in range(M):
        base = m * D
        ss = 0.0
        for d in range(D):
            v = float(X[base + d])
            ss += v * v
        inv_rms = 1.0 / math.sqrt(ss / float(D) + float(eps))
        for d in range(D):
            nx = float(X[base + d]) * inv_rms * float(W[d])
            z = nx * float(Gate[base + d])
            silu = z / (1.0 + math.exp(-z))
            out[base + d] = silu * float(Up[base + d])
    return out


def _ref_rope_fp64(
    seq_len: int, num_heads: int, head_dim: int, pos_offset: int, X: array, theta: float
) -> list[float]:
    out = [float(v) for v in X]
    half = head_dim // 2
    inv_freq = [1.0 / (float(theta) ** (2.0 * i / float(head_dim))) for i in range(half)]
    for h in range(num_heads):
        for t in range(seq_len):
            pos = float(pos_offset + t)
            base = (h * seq_len + t) * head_dim
            for i in range(half):
                angle = pos * inv_freq[i]
                c = math.cos(angle)
                s = math.sin(angle)
                x0 = out[base + i]
                x1 = out[base + i + half]
                out[base + i] = x0 * c - x1 * s
                out[base + i + half] = x0 * s + x1 * c
    return out


def _ref_gqa_attn_fp64(
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    Q: array,
    K: array,
    V: array,
    causal: bool,
) -> list[float]:
    group_size = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    out = [0.0] * (num_heads * seq_q * head_dim)
    for h in range(num_heads):
        kv_h = h // group_size
        k_head = kv_h * seq_kv * head_dim
        v_head = kv_h * seq_kv * head_dim
        for q in range(seq_q):
            q_base = (h * seq_q + q) * head_dim
            o_base = q_base
            max_k = min(seq_kv - 1, seq_kv - seq_q + q) if causal else (seq_kv - 1)
            scores = []
            max_s = -math.inf
            for k in range(max_k + 1):
                k_base = k_head + k * head_dim
                dot = 0.0
                for d in range(head_dim):
                    dot += float(Q[q_base + d]) * float(K[k_base + d])
                s = dot * scale
                scores.append(s)
                if s > max_s:
                    max_s = s
            exps = [math.exp(s - max_s) for s in scores]
            inv_sum = 1.0 / sum(exps)
            for d in range(head_dim):
                acc = 0.0
                for k in range(max_k + 1):
                    acc += (exps[k] * inv_sum) * float(V[v_head + k * head_dim + d])
                out[o_base + d] = acc
    return out


def _dequant_ternary128_py(N: int, K: int, raw: bytes) -> list[float]:
    nb = K // nk.TERNARY_BLOCK_SIZE
    out: list[float] = []
    for idx in range(N * nb):
        off = idx * nk.TERNARY_BLOCK_BYTES
        vals = struct.unpack_from("<f32B", raw, off)
        scale = float(vals[0])
        qs = vals[1:]
        block = [0.0] * 128
        for i in range(32):
            byte = qs[i]
            block[i + 0] = scale * float(((byte >> 0) & 0x03) - 1)
            block[i + 32] = scale * float(((byte >> 2) & 0x03) - 1)
            block[i + 64] = scale * float(((byte >> 4) & 0x03) - 1)
            block[i + 96] = scale * float(((byte >> 6) & 0x03) - 1)
        out.extend(block)
    return out


def _ref_mamba2_step_fp64(
    H: int,
    P: int,
    N: int,
    X: array,
    dt: array,
    A: array,
    B: array,
    C: array,
    D_skip: array,
    h_state: list[float],
) -> list[float]:
    y_out = [0.0] * (H * P)
    for h in range(H):
        dt_h = float(dt[h])
        a_h = math.exp(dt_h * float(A[h]))
        d_h = float(D_skip[h])
        for p in range(P):
            x_p = float(X[h * P + p])
            y_acc = d_h * x_p
            base = (h * P + p) * N
            for n in range(N):
                s_new = a_h * h_state[base + n] + (dt_h * float(B[h * N + n])) * x_p
                h_state[base + n] = s_new
                y_acc += float(C[h * N + n]) * s_new
            y_out[h * P + p] = y_acc
    return y_out


def _splitmix64_uniform_f64(seed: int) -> float:
    mask = 0xFFFFFFFFFFFFFFFF
    z = (seed + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z = (z ^ (z >> 31)) & mask
    return float(z >> 11) * (1.0 / 9007199254740992.0)


def _ref_topk_topp_sample_fp64(
    logits: array,
    recent_tokens: list[int] | None,
    rep_penalty: float,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
) -> int:
    V = len(logits)
    adj = [float(v) for v in logits]
    if recent_tokens and rep_penalty != 1.0:
        for tok in sorted({t for t in recent_tokens if 0 <= t < V}):
            v = adj[tok]
            adj[tok] = (v / float(rep_penalty)) if v > 0.0 else (v * float(rep_penalty))

    if top_k == 1 or temperature <= 0.0:
        best_id = 0
        best_val = adj[0]
        for i in range(1, V):
            if adj[i] > best_val:
                best_val = adj[i]
                best_id = i
        return best_id

    inv_t = 1.0 / float(temperature)
    scaled = [v * inv_t for v in adj]
    max_l = max(scaled)
    exps = [math.exp(v - max_l) for v in scaled]
    inv_z = 1.0 / sum(exps)
    probs = [(i, exps[i] * inv_z) for i in range(V)]
    probs.sort(key=lambda kv: (-kv[1], kv[0]))

    k_eff = top_k if (0 < top_k < V) else V
    nucleus: list[tuple[int, float]] = []
    cum_p = 0.0
    for i in range(k_eff):
        nucleus.append(probs[i])
        cum_p += probs[i][1]
        if top_p < 1.0 and cum_p >= float(top_p):
            break

    inv_cum = 1.0 / cum_p if cum_p > 0.0 else 1.0
    u = _splitmix64_uniform_f64(seed)
    acc = 0.0
    for i, (tok, p) in enumerate(nucleus):
        acc += p * inv_cum
        if u < acc or i + 1 == len(nucleus):
            return tok
    return nucleus[-1][0]


def test_version_and_threads() -> None:
    ver = nk.version()
    abi = nk.abi_version()
    threads = nk.num_threads()
    assert ver == "4.5.0", f"Expected version 4.5.0, got {ver!r}"
    assert abi == 4, f"Expected ABI version 4, got {abi!r}"
    assert threads >= 1, f"Expected >= 1 OpenMP thread, got {threads}"
    print(f"[PASS] ns_version={ver}, ns_abi_version={abi}, ns_num_threads={threads}, lib={nk.lib_path()}")


def test_quantize_q8_and_q4() -> None:
    N, K = 8, 96
    W = _rand_f32(N * K, seed=101, scale=2.0)

    w_q8 = nk.quantize_q8_0(N, K, W)
    assert w_q8.nbytes == N * (K // 32) * 36
    w_q8_deq = _dequant_q8_py(N, K, w_q8.as_bytes())
    max_abs_q8, _, rmse_q8, cos_q8 = _metrics(W, w_q8_deq)
    assert max_abs_q8 < 0.02 and cos_q8 > 0.99995, f"Q8 quant error too high: {max_abs_q8}, {cos_q8}"

    # Also verify writing into an external bytearray
    raw_q8 = bytearray(w_q8.nbytes)
    nk.quantize_q8_0(N, K, list(W), out=raw_q8)
    assert bytes(raw_q8) == w_q8.as_bytes()

    w_q4 = nk.quantize_q4_0(N, K, W)
    assert w_q4.nbytes == N * (K // 32) * 20
    w_q4_deq = _dequant_q4_py(N, K, w_q4.as_bytes())
    max_abs_q4, _, rmse_q4, cos_q4 = _metrics(W, w_q4_deq)
    assert max_abs_q4 < 0.25 and cos_q4 > 0.99, f"Q4 quant error too high: {max_abs_q4}, {cos_q4}"

    print(
        f"[PASS] ns_quantize_q8_0 (max_abs={max_abs_q8:.5f}, rmse={rmse_q8:.5f}, cos={cos_q8:.6f}) "
        f"& ns_quantize_q4_0 (max_abs={max_abs_q4:.5f}, rmse={rmse_q4:.5f}, cos={cos_q4:.6f})"
    )


def test_q8_matmul_exact_and_fast() -> None:
    for M, N, K in [(1, 19, 128), (7, 23, 128)]:
        X = _rand_f32(M * K, seed=200 + M, scale=1.0)
        W = _rand_f32(N * K, seed=300 + N, scale=0.5)
        W_q8 = nk.quantize_q8_0(N, K, W)
        W_deq = _dequant_q8_py(N, K, W_q8.as_bytes())
        Y_ref = _ref_matmul_fp64(M, N, K, X, W_deq)

        # v3 exact (FP32 activations)
        Y_exact = nk.q8_matmul_exact(M, N, K, X, W_q8)
        ma_e, mr_e, rmse_e, cos_e = _metrics(Y_exact, Y_ref)
        assert ma_e < 1e-4, f"q8_matmul_exact M={M} max_abs={ma_e}"

        # v5 fast (on-the-fly Q8 activation quantization + AVX2 int8 DP)
        Y_fast = nk.q8_matmul_fast(M, N, K, X, W_q8)
        ma_f, mr_f, rmse_f, cos_f = _metrics(Y_fast, Y_ref)
        assert rmse_f < 0.05 and cos_f > 0.9999, f"q8_matmul_fast M={M} rmse={rmse_f} cos={cos_f}"

        # Also test with raw bytes weights and pre-allocated ctypes float buffer
        out_c = (ctypes.c_float * (M * N))()
        nk.q8_matmul_exact(M, N, K, list(X), W_q8.as_bytes(), out=out_c)
        ma_c, _, _, _ = _metrics(array("f", out_c), Y_ref)
        assert ma_c < 1e-4

        print(
            f"[PASS] Q8 MatMul M={M},N={N},K={K}: "
            f"exact(max_abs={ma_e:.2e}) fast(rmse={rmse_f:.4f}, cos={cos_f:.6f})"
        )


def test_q4_matmul_fast() -> None:
    for M, N, K in [(1, 19, 128), (7, 23, 128)]:
        X = _rand_f32(M * K, seed=400 + M, scale=1.0)
        W = _rand_f32(N * K, seed=500 + N, scale=0.5)
        W_q4 = nk.quantize_q4_0(N, K, W)
        W_deq = _dequant_q4_py(N, K, W_q4.as_bytes())
        Y_ref = _ref_matmul_fp64(M, N, K, X, W_deq)

        Y_fast = nk.q4_matmul_fast(M, N, K, X, W_q4)
        ma, _, rmse, cos = _metrics(Y_fast, Y_ref)
        assert rmse < 0.05 and cos > 0.9998, f"q4_matmul_fast M={M} rmse={rmse} cos={cos}"
        print(
            f"[PASS] Q4 MatMul M={M},N={N},K={K}: "
            f"fast(max_abs={ma:.4f}, rmse={rmse:.4f}, cos={cos:.6f})"
        )


def test_rmsnorm_swiglu() -> None:
    M, D = 5, 73  # non-multiple of 32 to hit all vector + scalar tails
    eps = 1e-5
    X = _rand_f32(M * D, seed=601, scale=1.5)
    W = _rand_f32(D, seed=602, scale=1.0)
    Gate = _rand_f32(M * D, seed=603, scale=1.0)
    Up = _rand_f32(M * D, seed=604, scale=1.0)

    out = nk.rmsnorm_swiglu(M, D, X, W, Gate, Up, eps=eps)
    ref = _ref_rmsnorm_swiglu_fp64(M, D, X, W, Gate, Up, eps=eps)
    ma, mr, rmse, cos = _metrics(out, ref)
    assert ma < 1e-5, f"rmsnorm_swiglu max_abs={ma}"
    print(f"[PASS] ns_rmsnorm_swiglu M={M},D={D}: max_abs={ma:.2e}, rmse={rmse:.2e}, cos={cos:.8f}")


def test_rope_inplace() -> None:
    # 1) Decode path (seq_len=1) with array('f')
    for seq_len, num_heads, head_dim, pos_offset in [(1, 8, 64, 17), (6, 4, 70, 5)]:
        X0 = _rand_f32(num_heads * seq_len * head_dim, seed=700 + seq_len, scale=1.0)
        ref = _ref_rope_fp64(seq_len, num_heads, head_dim, pos_offset, X0, theta=500000.0)

        X_arr = array("f", X0)
        nk.rope_inplace(seq_len, num_heads, head_dim, pos_offset, X_arr, theta=500000.0)
        ma, _, rmse, cos = _metrics(X_arr, ref)
        assert ma < 1e-5, f"rope_inplace seq_len={seq_len} max_abs={ma}"

        # Also test Python list in-place support
        X_list = list(X0)
        nk.rope_inplace(seq_len, num_heads, head_dim, pos_offset, X_list, theta=500000.0)
        ma_l, _, _, _ = _metrics(array("f", X_list), ref)
        assert ma_l < 1e-5

        print(
            f"[PASS] ns_rope_inplace seq={seq_len},H={num_heads},D={head_dim},off={pos_offset}: "
            f"max_abs={ma:.2e}, rmse={rmse:.2e}"
        )


def test_flash_gqa_attn() -> None:
    cases = [
        # Fast Path A: GQA Decode (seq_q=1, group_size=3, head_dim<=256)
        (1, 96, 6, 2, 64, True, "decode-GQA3"),
        # Fast Path B: Prefill (seq_q>=4, Br=4 + tail rows)
        (10, 10, 4, 2, 64, True, "prefill-causal"),
        # Generic Fallback (seq_q=3, non-causal, non-multiple-of-16 head_dim)
        (3, 19, 4, 2, 40, False, "fallback-noncausal"),
    ]
    for idx, (sq, skv, nh, nkvh, hd, causal, label) in enumerate(cases):
        Q = _rand_f32(nh * sq * hd, seed=800 + idx * 10 + 1, scale=0.8)
        K = _rand_f32(nkvh * skv * hd, seed=800 + idx * 10 + 2, scale=0.8)
        V = _rand_f32(nkvh * skv * hd, seed=800 + idx * 10 + 3, scale=0.8)

        out = nk.flash_gqa_attn(sq, skv, nh, nkvh, hd, Q, K, V, causal=causal)
        ref = _ref_gqa_attn_fp64(sq, skv, nh, nkvh, hd, Q, K, V, causal=causal)
        ma, mr, rmse, cos = _metrics(out, ref)
        assert ma < 1e-4, f"flash_gqa_attn {label} max_abs={ma}"
        print(
            f"[PASS] ns_flash_gqa_attn [{label}] ({sq}x{skv}, H={nh}/{nkvh}, D={hd}, causal={causal}): "
            f"max_abs={ma:.2e}, rmse={rmse:.2e}, cos={cos:.8f}"
        )


def test_pack_and_bitnet_ternary_matmul() -> None:
    # 1. Verify ns_pack_ternary128 layout, byte size, and bytearray output
    N_p, K_p = 6, 256
    W_p = _rand_f32(N_p * K_p, seed=1101, scale=1.5)
    W_t = nk.pack_ternary128(N_p, K_p, W_p)
    assert W_t.nbytes == N_p * (K_p // 128) * 36
    raw_t = bytearray(W_t.nbytes)
    nk.pack_ternary128(N_p, K_p, list(W_p), out=raw_t)
    assert bytes(raw_t) == W_t.as_bytes()

    # Verify dequantized values are exact {-scale, 0, +scale} and correlate strongly with W_p
    W_deq_p = _dequant_ternary128_py(N_p, K_p, W_t.as_bytes())
    _, _, _, cos_q = _metrics(W_p, W_deq_p)
    assert cos_q > 0.85, f"Ternary128 quantization cosine too low: {cos_q}"

    # 2. Verify ns_bitnet_ternary_matmul on decode (M=1) and prefill (M=7) with N%4 tails
    for M, N, K in [(1, 19, 256), (7, 23, 256)]:
        X = _rand_f32(M * K, seed=1200 + M, scale=1.0)
        W = _rand_f32(N * K, seed=1300 + N, scale=0.8)
        W_t128 = nk.pack_ternary128(N, K, W)
        W_deq = _dequant_ternary128_py(N, K, W_t128.as_bytes())
        Y_ref = _ref_matmul_fp64(M, N, K, X, W_deq)

        Y = nk.bitnet_ternary_matmul(M, N, K, X, W_t128)
        ma, _, rmse, cos = _metrics(Y, Y_ref)
        assert rmse < 0.08 and cos > 0.999, f"bitnet_ternary_matmul M={M} rmse={rmse} cos={cos}"

        # Also test with raw bytes weights and pre-allocated ctypes float buffer
        out_c = (ctypes.c_float * (M * N))()
        nk.bitnet_ternary_matmul(M, N, K, list(X), W_t128.as_bytes(), out=out_c)
        ma_c, _, _, _ = _metrics(array("f", out_c), Y_ref)
        assert abs(ma_c - ma) < 1e-6

        print(
            f"[PASS] BitNet b1.58 Ternary MatMul M={M},N={N},K={K}: "
            f"max_abs={ma:.4f}, rmse={rmse:.4f}, cos={cos:.6f}"
        )


def test_mamba2_step_decode() -> None:
    # Test both fast path (N=64) and general fallback (N=37) across 3 consecutive recurrent steps
    for idx, (H, P, N, label) in enumerate([(8, 16, 64, "fast-N64"), (4, 12, 37, "fallback-N37")]):
        h_state = _rand_f32(H * P * N, seed=1400 + idx * 20, scale=0.2)
        h_ref = [float(v) for v in h_state]
        A = array("f", (-0.5 - 0.1 * h for h in range(H)))
        D_skip = _rand_f32(H, seed=1401 + idx * 20, scale=0.5)

        for step in range(3):
            X = _rand_f32(H * P, seed=1410 + idx * 20 + step, scale=0.8)
            dt = array("f", (0.05 + 0.02 * ((h + step) % 5) for h in range(H)))
            B = _rand_f32(H * N, seed=1420 + idx * 20 + step, scale=0.6)
            C = _rand_f32(H * N, seed=1430 + idx * 20 + step, scale=0.6)

            Y = nk.mamba2_step_decode(H, P, N, X, dt, A, B, C, D_skip, h_state)
            Y_ref = _ref_mamba2_step_fp64(H, P, N, X, dt, A, B, C, D_skip, h_ref)

            ma_y, _, rmse_y, cos_y = _metrics(Y, Y_ref)
            ma_h, _, _, _ = _metrics(h_state, h_ref)
            assert ma_y < 1e-5, f"mamba2_step_decode [{label}] step={step} Y max_abs={ma_y}"
            assert ma_h < 1e-5, f"mamba2_step_decode [{label}] step={step} h_state max_abs={ma_h}"

        # Also verify Python list in-place h_state support
        h_list = [0.0] * (H * P * N)
        h_list_ref = [0.0] * (H * P * N)
        X0 = _rand_f32(H * P, seed=1490 + idx, scale=0.5)
        dt0 = array("f", [0.1] * H)
        B0 = _rand_f32(H * N, seed=1491 + idx, scale=0.5)
        C0 = _rand_f32(H * N, seed=1492 + idx, scale=0.5)
        Y_l = nk.mamba2_step_decode(H, P, N, X0, dt0, A, B0, C0, D_skip, h_list)
        Y_l_ref = _ref_mamba2_step_fp64(H, P, N, X0, dt0, A, B0, C0, D_skip, h_list_ref)
        ma_yl, _, _, _ = _metrics(Y_l, Y_l_ref)
        ma_hl, _, _, _ = _metrics(array("f", h_list), h_list_ref)
        assert ma_yl < 1e-5 and ma_hl < 1e-5

        print(
            f"[PASS] ns_mamba2_step_decode [{label}] (H={H},P={P},N={N}, 3 steps): "
            f"Y max_abs={ma_y:.2e}, h_state max_abs={ma_h:.2e}, cos={cos_y:.8f}"
        )


def test_avx2_topk_topp_sample() -> None:
    # 1. Exact verification vs pure-Python FP64 + SplitMix64 reference (V=8192)
    V = 8192
    logits = _rand_f32(V, seed=1501, scale=3.0)
    # Plant clear top candidates so FP32 vs FP64 softmax boundaries are well-conditioned
    logits[123] = 10.2
    logits[4567] = 9.9
    logits[7890] = 9.4
    logits[42] = 8.8
    logits_snapshot = array("f", logits)
    recent = [123, 4567, 123, -5, V + 10]  # includes duplicate & out-of-range IDs

    # Greedy without rep penalty
    tok_g0 = nk.avx2_topk_topp_sample(logits, top_k=1, temperature=0.0, seed=1)
    ref_g0 = _ref_topk_topp_sample_fp64(logits, None, 1.0, 0.0, 1, 1.0, 1)
    assert tok_g0 == ref_g0 == 123, f"Greedy mismatch: {tok_g0} vs {ref_g0}"

    # Greedy WITH rep penalty (penalizes 123 and 4567 -> 7890 becomes top)
    tok_g1 = nk.avx2_topk_topp_sample(logits, recent_tokens=recent, rep_penalty=1.3, top_k=1, temperature=0.0, seed=1)
    ref_g1 = _ref_topk_topp_sample_fp64(logits, recent, 1.3, 0.0, 1, 1.0, 1)
    assert tok_g1 == ref_g1 == 7890, f"Greedy+rep mismatch: {tok_g1} vs {ref_g1}"

    # Ensure const float* logits was NOT mutated by repetition penalty
    assert logits == logits_snapshot, "Input logits buffer was unexpectedly mutated!"

    # Nucleus Top-K=50, Top-P=0.9, temp=0.8, rep_penalty=1.2 across 5 deterministic seeds
    for s in (101, 202, 303, 404, 505):
        tok = nk.avx2_topk_topp_sample(
            logits, recent_tokens=array("i", recent), rep_penalty=1.2,
            temperature=0.8, top_k=50, top_p=0.9, seed=s
        )
        ref = _ref_topk_topp_sample_fp64(logits, recent, 1.2, 0.8, 50, 0.9, s)
        assert tok == ref, f"Nucleus seed={s} mismatch: {tok} vs {ref}"
    assert logits == logits_snapshot, "Input logits buffer mutated after nucleus sampling!"

    # 2. Full 128K-vocabulary Llama-3 shape (V=128,256)
    V_128k = 128256
    tile = _rand_f32(1024, seed=1601, scale=2.5)
    logits_128k = array("f")
    for _ in range(V_128k // len(tile)):
        logits_128k.extend(tile)
    logits_128k.extend(tile[: V_128k - len(logits_128k)])
    logits_128k[111111] = 12.0
    logits_128k[22222] = 11.4
    logits_128k[99999] = 10.9

    tok_128k_g = nk.avx2_topk_topp_sample(logits_128k, top_k=1, temperature=0.0, seed=7)
    assert tok_128k_g == 111111, f"128K greedy expected 111111, got {tok_128k_g}"

    tok_128k_n = nk.avx2_topk_topp_sample(
        logits_128k, recent_tokens=[111111], rep_penalty=1.2,
        temperature=0.8, top_k=50, top_p=0.9, seed=99
    )
    assert tok_128k_n in (111111, 22222, 99999), f"128K nucleus picked unexpected token {tok_128k_n}"

    print(
        f"[PASS] ns_avx2_topk_topp_sample (V=8192 exact FP64+SplitMix64 match + V=128256 Llama-3): "
        f"greedy={tok_128k_g}, nucleus_128k={tok_128k_n}, logits_const=True"
    )


def test_validation_guards() -> None:
    try:
        nk.quantize_q8_0(4, 30, _rand_f32(120, seed=1))
        raise AssertionError("Expected ValueError for K % 32 != 0")
    except ValueError:
        pass
    try:
        nk.flash_gqa_attn(1, 4, 5, 2, 32, _rand_f32(5 * 32, 1), _rand_f32(2 * 4 * 32, 2), _rand_f32(2 * 4 * 32, 3))
        raise AssertionError("Expected ValueError for num_heads % num_kv_heads != 0")
    except ValueError:
        pass
    try:
        nk.pack_ternary128(4, 96, _rand_f32(4 * 96, seed=1))
        raise AssertionError("Expected ValueError for K % 128 != 0")
    except ValueError:
        pass
    try:
        nk.avx2_topk_topp_sample(array("f"))
        raise AssertionError("Expected ValueError for V == 0")
    except ValueError:
        pass
    print("[PASS] Python API input validation guards")


def bench_decode_latency() -> None:
    # Llama-3.2-3B hidden projection decode shape: M=1, N=3072, K=3072
    M, N, K = 1, 3072, 3072
    X = _rand_f32(M * K, seed=901, scale=0.5)
    # Build deterministic weights quickly via tiled pattern to keep setup instant in pure Python
    tile = _rand_f32(K, seed=902, scale=0.25)
    W_q8_buf = (ctypes.c_char * (N * (K // 32) * 36))()
    W_q4_buf = (ctypes.c_char * (N * (K // 32) * 20))()
    W_t128_buf = (ctypes.c_char * (N * (K // 128) * 36))()
    row_q8 = nk.quantize_q8_0(1, K, tile).as_bytes()
    row_q4 = nk.quantize_q4_0(1, K, tile).as_bytes()
    row_t128 = nk.pack_ternary128(1, K, tile).as_bytes()
    ctypes.memmove(W_q8_buf, row_q8 * N, len(W_q8_buf))
    ctypes.memmove(W_q4_buf, row_q4 * N, len(W_q4_buf))
    ctypes.memmove(W_t128_buf, row_t128 * N, len(W_t128_buf))
    W_q8 = nk.Q8Weights(N, K, W_q8_buf)
    W_q4 = nk.Q4Weights(N, K, W_q4_buf)
    W_t128 = nk.Ternary128Weights(N, K, W_t128_buf)

    Y = array("f", [0.0]) * N
    flops = 2.0 * M * N * K

    for name, fn, W_mat, nbytes in [
        ("Q8_0 exact  (v3) ", nk.q8_matmul_exact, W_q8, W_q8.nbytes),
        ("Q8_0 fast   (v5) ", nk.q8_matmul_fast, W_q8, W_q8.nbytes),
        ("Q4_0 fast   (v5) ", nk.q4_matmul_fast, W_q4, W_q4.nbytes),
        ("BitNet 1.58 (v15)", nk.bitnet_ternary_matmul, W_t128, W_t128.nbytes),
    ]:
        # Warmup
        for _ in range(5):
            fn(M, N, K, X, W_mat, out=Y)
        times_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            fn(M, N, K, X, W_mat, out=Y)
            times_ms.append((time.perf_counter() - t0) * 1e3)
        med_ms = statistics.median(times_ms)
        gflops = (flops / (med_ms * 1e-3)) / 1e9
        gbps = ((nbytes + (M * K + M * N) * 4) / (med_ms * 1e-3)) / 1e9
        print(
            f"[BENCH] Python -> {name} [M={M}, N={N}, K={K}]: "
            f"median={med_ms:.3f} ms | {gflops:.2f} GFLOP/s | {gbps:.2f} GB/s"
        )


def test_flash_decode_splitk_and_fused_rope_kv8() -> None:
    # 1) v55 Split-K Flash-Decoding GQA (odd H=6, KVH=2, L_kv=41, HD=34, S=4)
    H, KVH, L_kv, HD = 6, 2, 41, 34
    Q = _rand_f32(H * HD, seed=5501, scale=0.5)
    K = _rand_f32(KVH * L_kv * HD, seed=5502, scale=0.5)
    V = _rand_f32(KVH * L_kv * HD, seed=5503, scale=0.5)
    O = nk.flash_decode_splitk_fp32(H, KVH, L_kv, HD, Q, K, V, num_splits=4)
    ref = [0.0] * (H * HD)
    sc = 1.0 / math.sqrt(float(HD))
    gqa = H // KVH
    for h in range(H):
        kvh = h // gqa
        scores = [
            sum(float(Q[h * HD + d]) * float(K[(kvh * L_kv + j) * HD + d]) for d in range(HD)) * sc
            for j in range(L_kv)
        ]
        mx = max(scores)
        ws = [math.exp(s - mx) for s in scores]
        sw = sum(ws)
        for d in range(HD):
            ref[h * HD + d] = sum(ws[j] * float(V[(kvh * L_kv + j) * HD + d]) for j in range(L_kv)) / sw
    ae, _, _, _ = _metrics(O, ref)
    assert ae < 1e-5, f"flash_decode_splitk_fp32 max_abs_err={ae}"

    # 2) v56 Fused RMSNorm + RoPE + Per-Head INT8 KV-Cache Append (odd M=3, H=4, KVH=2, HD=22)
    M, H2, KVH2, HD2, cache_pos, max_seq = 3, 4, 2, 22, 5, 16
    D, D_kv, half = H2 * HD2, KVH2 * HD2, HD2 // 2
    X_q = _rand_f32(M * D, seed=5601, scale=1.0)
    X_k = _rand_f32(M * D_kv, seed=5602, scale=1.0)
    X_v = _rand_f32(M * D_kv, seed=5603, scale=1.0)
    W_q = _rand_f32(D, seed=5604, scale=1.0)
    W_k = _rand_f32(D_kv, seed=5605, scale=1.0)
    cos_t = array("f")
    sin_t = array("f")
    for m in range(M):
        pos = float(cache_pos + m)
        for i in range(half):
            ang = pos / (500000.0 ** (2.0 * i / float(HD2)))
            cos_t.append(math.cos(ang))
            sin_t.append(math.sin(ang))
    Kc = array("b", [0]) * (KVH2 * max_seq * HD2)
    Ks = array("f", [0.0]) * (KVH2 * max_seq)
    Vc = array("b", [0]) * (KVH2 * max_seq * HD2)
    Vs = array("f", [0.0]) * (KVH2 * max_seq)
    Q_out, K_out = nk.fused_rope_kv8_append(
        M, H2, KVH2, HD2, X_q, X_k, X_v, W_q, W_k, cos_t, sin_t,
        Kc, Ks, Vc, Vs, eps=1e-5, cache_pos=cache_pos, max_seq=max_seq, return_k_fp32=True,
    )
    # Verify Q_out and K_out vs exact FP64 + INT8 dequant roundtrip bound
    ref_q = [0.0] * (M * D)
    ref_k = [0.0] * (M * D_kv)
    for m in range(M):
        inv_q = 1.0 / math.sqrt(sum(float(X_q[m * D + d]) ** 2 for d in range(D)) / D + 1e-5)
        for h in range(H2):
            base = m * D + h * HD2
            for i in range(half):
                x0 = float(X_q[base + i]) * inv_q * float(W_q[h * HD2 + i])
                x1 = float(X_q[base + i + half]) * inv_q * float(W_q[h * HD2 + i + half])
                c, s = float(cos_t[m * half + i]), float(sin_t[m * half + i])
                ref_q[base + i] = x0 * c - x1 * s
                ref_q[base + i + half] = x0 * s + x1 * c
        inv_k = 1.0 / math.sqrt(sum(float(X_k[m * D_kv + d]) ** 2 for d in range(D_kv)) / D_kv + 1e-5)
        for kvh in range(KVH2):
            base = m * D_kv + kvh * HD2
            for i in range(half):
                x0 = float(X_k[base + i]) * inv_k * float(W_k[kvh * HD2 + i])
                x1 = float(X_k[base + i + half]) * inv_k * float(W_k[kvh * HD2 + i + half])
                c, s = float(cos_t[m * half + i]), float(sin_t[m * half + i])
                ref_k[base + i] = x0 * c - x1 * s
                ref_k[base + i + half] = x0 * s + x1 * c
            kv_idx = kvh * max_seq + cache_pos + m
            sk, sv = float(Ks[kv_idx]), float(Vs[kv_idx])
            assert sk > 0.0 and sv > 0.0
            for d in range(HD2):
                assert abs(Kc[kv_idx * HD2 + d] * sk - ref_k[base + d]) <= 0.501 * sk + 1e-5
                assert abs(Vc[kv_idx * HD2 + d] * sv - float(X_v[base + d])) <= 0.501 * sv + 1e-5
    ae_q, _, _, _ = _metrics(Q_out, ref_q)
    ae_k, _, _, _ = _metrics(K_out, ref_k)
    assert ae_q < 1e-5 and ae_k < 1e-5, f"fused_rope_kv8_append errs: q={ae_q}, k={ae_k}"
    print(f"[PASS] v55 flash_decode_splitk_fp32 (err={ae:.2e}) & v56 fused_rope_kv8_append (q={ae_q:.2e}, k={ae_k:.2e})")


def test_mamba2_ssd_chunk_and_sparse24_int8() -> None:
    # 1) v57 Chunked Mamba-2 SSD (odd H=3, L=73, P=19, N=13 with D_skip + h_init)
    H, L, P, N = 3, 73, 19, 13
    X = _rand_f32(H * L * P, seed=5701, scale=0.35)
    B = _rand_f32(H * L * N, seed=5702, scale=0.2)
    C = _rand_f32(H * L * N, seed=5703, scale=0.2)
    a = array("f", [0.92 + 0.05 * ((i * 7) % 11) / 11.0 for i in range(H * L)])
    D_skip = _rand_f32(H, seed=5704, scale=0.4)
    h_init = _rand_f32(H * N * P, seed=5705, scale=0.15)

    Y_got, hf_got = nk.mamba2_ssd_chunk_fp32(
        H, L, P, N, X, B, C, a, D_skip=D_skip, h_init=h_init, return_final_state=True
    )

    Y_ref = [0.0] * (H * L * P)
    hf_ref = [0.0] * (H * N * P)
    for h in range(H):
        st = [float(h_init[h * N * P + i]) for i in range(N * P)]
        dh = float(D_skip[h])
        for t in range(L):
            at = float(a[h * L + t])
            xb = (h * L + t) * P
            bcb = (h * L + t) * N
            y_acc = [dh * float(X[xb + p]) for p in range(P)]
            for n in range(N):
                bt = float(B[bcb + n])
                ct = float(C[bcb + n])
                for p in range(P):
                    s_new = at * st[n * P + p] + bt * float(X[xb + p])
                    st[n * P + p] = s_new
                    y_acc[p] += ct * s_new
            for p in range(P):
                Y_ref[xb + p] = y_acc[p]
        for i in range(N * P):
            hf_ref[h * N * P + i] = st[i]

    ae_y, _, _, _ = _metrics(Y_got, Y_ref)
    ae_h, _, _, _ = _metrics(hf_got, hf_ref)
    assert max(ae_y, ae_h) < 1e-5, f"mamba2_ssd_chunk_fp32 err: y={ae_y}, h={ae_h}"

    # 2) v58 Structured 2:4 Sparse INT8 MatMul (odd M=19, N=17, K=36)
    M, Ns, Ks = 19, 17, 36
    ng = Ks // 4
    meta_bytes = (ng + 1) // 2
    Xs = _rand_f32(M * Ks, seed=5801, scale=0.4)
    vals = array("b", [0]) * (Ns * (Ks // 2))
    idxs = array("B", [0]) * (Ns * meta_bytes)
    scales = array("f", [0.005 + 0.001 * (n % 7) for n in range(Ns)])
    rng = random.Random(5802)
    valid_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for n in range(Ns):
        for g in range(ng):
            p0, p1 = valid_pairs[(n * 5 + g * 3) % len(valid_pairs)]
            nib = (p0 & 3) | ((p1 & 3) << 2)
            if (g & 1) == 0:
                idxs[n * meta_bytes + (g >> 1)] |= nib
            else:
                idxs[n * meta_bytes + (g >> 1)] |= (nib << 4)
            vals[n * (Ks // 2) + 2 * g + 0] = rng.randint(-127, 127)
            vals[n * (Ks // 2) + 2 * g + 1] = rng.randint(-127, 127)

    Ys_got = nk.sparse24_int8_gemm(M, Ns, Ks, Xs, vals, idxs, scales)
    Ys_ref = [0.0] * (M * Ns)
    for m in range(M):
        for n in range(Ns):
            acc = 0.0
            for g in range(ng):
                byte = idxs[n * meta_bytes + (g >> 1)]
                nib = (byte & 0x0F) if (g & 1) == 0 else (byte >> 4)
                p0, p1 = nib & 3, (nib >> 2) & 3
                acc += float(Xs[m * Ks + 4 * g + p0]) * float(vals[n * (Ks // 2) + 2 * g + 0])
                acc += float(Xs[m * Ks + 4 * g + p1]) * float(vals[n * (Ks // 2) + 2 * g + 1])
            Ys_ref[m * Ns + n] = acc * float(scales[n])
    ae_s, _, _, _ = _metrics(Ys_got, Ys_ref)
    assert ae_s < 1e-5, f"sparse24_int8_gemm err={ae_s}"
    print(f"[PASS] v57 mamba2_ssd_chunk_fp32 (y={ae_y:.2e}, h={ae_h:.2e}) & v58 sparse24_int8_gemm (err={ae_s:.2e})")


def test_gla_chunk_and_paged_kv4_decode() -> None:
    # 1) v59 Chunked GLA (odd H=3, L=73, D_k=19, D_v=23 with S_init + g=0 reset)
    H, L, D_k, D_v = 3, 73, 19, 23
    Q = _rand_f32(H * L * D_k, seed=5901, scale=0.2)
    K = _rand_f32(H * L * D_k, seed=5902, scale=0.2)
    V = _rand_f32(H * L * D_v, seed=5903, scale=0.3)
    G = array("f", [0.90 + 0.08 * ((i * 7) % 13) / 13.0 for i in range(H * L * D_k)])
    G[(1 * L + 67) * D_k + 3] = 0.0
    S_init = _rand_f32(H * D_k * D_v, seed=5904, scale=0.15)

    O_got, sf_got = nk.gla_chunk_attn_fp32(
        H, L, D_k, D_v, Q, K, V, G, S_init=S_init, return_final_state=True
    )

    O_ref = [0.0] * (H * L * D_v)
    sf_ref = [0.0] * (H * D_k * D_v)
    for h in range(H):
        st = [float(S_init[h * D_k * D_v + i]) for i in range(D_k * D_v)]
        for t in range(L):
            qkb = (h * L + t) * D_k
            vb = (h * L + t) * D_v
            oa = [0.0] * D_v
            for k in range(D_k):
                gtk = float(G[qkb + k])
                ktk = float(K[qkb + k])
                qtk = float(Q[qkb + k])
                for v in range(D_v):
                    sn = gtk * st[k * D_v + v] + ktk * float(V[vb + v])
                    st[k * D_v + v] = sn
                    oa[v] += qtk * sn
            for v in range(D_v):
                O_ref[vb + v] = oa[v]
        for i in range(D_k * D_v):
            sf_ref[h * D_k * D_v + i] = st[i]

    ae_o, _, _, _ = _metrics(O_got, O_ref)
    ae_s, _, _, _ = _metrics(sf_got, sf_ref)
    assert max(ae_o, ae_s) < 1e-5, f"gla_chunk_attn_fp32 err: o={ae_o}, s={ae_s}"

    # 2) v60 Paged INT4 Group-32 KV-Cache GQA Decode (odd H=6, KVH=2, L_kv=53, HD=37)
    Hp, KVH, L_kv, HD = 6, 2, 53, 37
    BS, GS = 16, 32
    num_logical = (L_kv + BS - 1) // BS
    num_blocks = num_logical + 4
    ng = (HD + GS - 1) // GS
    pb_bytes = ng * 16
    bt = array("i", [5, 1, 7, 2])
    Qp = _rand_f32(Hp * HD, seed=6001, scale=0.4)
    K_q4 = array("B", [0x88]) * (num_blocks * KVH * BS * pb_bytes)
    V_q4 = array("B", [0x88]) * (num_blocks * KVH * BS * pb_bytes)
    K_sc = array("f", [0.0]) * (num_blocks * KVH * BS * ng)
    V_sc = array("f", [0.0]) * (num_blocks * KVH * BS * ng)

    rng = random.Random(6002)
    for lb in range(num_logical):
        pb = bt[lb]
        ntok = min(BS, L_kv - lb * BS)
        for kvh in range(KVH):
            for s in range(ntok):
                q4_off = ((pb * KVH + kvh) * BS + s) * pb_bytes
                sc_off = ((pb * KVH + kvh) * BS + s) * ng
                for g in range(ng):
                    K_sc[sc_off + g] = 0.04 + 0.01 * ((pb + s + g) % 5)
                    V_sc[sc_off + g] = 0.05 + 0.01 * ((pb + s + g) % 4)
                    base = g * GS
                    glen = min(GS, HD - base)
                    for b in range(16):
                        qk0 = rng.randint(-7, 7) if b < glen else 0
                        qk1 = rng.randint(-7, 7) if (16 + b) < glen else 0
                        K_q4[q4_off + g * 16 + b] = ((qk0 + 8) & 0x0F) | (((qk1 + 8) & 0x0F) << 4)
                        qv0 = rng.randint(-7, 7) if b < glen else 0
                        qv1 = rng.randint(-7, 7) if (16 + b) < glen else 0
                        V_q4[q4_off + g * 16 + b] = ((qv0 + 8) & 0x0F) | (((qv1 + 8) & 0x0F) << 4)

    Op_got = nk.paged_kv4_decode_gqa(
        Hp, KVH, L_kv, HD, num_blocks, bt, Qp, K_q4, K_sc, V_q4, V_sc
    )
    inv_sqrt = 1.0 / math.sqrt(float(HD))
    gr = Hp // KVH
    Op_ref = [0.0] * (Hp * HD)
    for h in range(Hp):
        kvh = h // gr
        scores = []
        for t in range(L_kv):
            pb = bt[t // BS]
            sl = t % BS
            q4_off = ((pb * KVH + kvh) * BS + sl) * pb_bytes
            sc_off = ((pb * KVH + kvh) * BS + sl) * ng
            dot = 0.0
            for g in range(ng):
                base = g * GS
                glen = min(GS, HD - base)
                gd = 0.0
                for i in range(glen):
                    byte = K_q4[q4_off + g * 16 + (i if i < 16 else i - 16)]
                    qv = (byte & 0x0F) - 8 if i < 16 else ((byte >> 4) & 0x0F) - 8
                    gd += float(Qp[h * HD + base + i]) * float(qv)
                dot += gd * float(K_sc[sc_off + g])
            scores.append(dot * inv_sqrt)
        ms = max(scores)
        ws = [math.exp(s - ms) for s in scores]
        inv_sw = 1.0 / sum(ws)
        acc = [0.0] * HD
        for t in range(L_kv):
            p = ws[t] * inv_sw
            pb = bt[t // BS]
            sl = t % BS
            q4_off = ((pb * KVH + kvh) * BS + sl) * pb_bytes
            sc_off = ((pb * KVH + kvh) * BS + sl) * ng
            for g in range(ng):
                base = g * GS
                glen = min(GS, HD - base)
                ps = p * float(V_sc[sc_off + g])
                for i in range(glen):
                    byte = V_q4[q4_off + g * 16 + (i if i < 16 else i - 16)]
                    qv = (byte & 0x0F) - 8 if i < 16 else ((byte >> 4) & 0x0F) - 8
                    acc[base + i] += ps * float(qv)
        for d in range(HD):
            Op_ref[h * HD + d] = acc[d]

    ae_p, _, _, _ = _metrics(Op_got, Op_ref)
    assert ae_p < 1e-5, f"paged_kv4_decode_gqa err={ae_p}"
    print(f"[PASS] v59 gla_chunk_attn_fp32 (o={ae_o:.2e}, s={ae_s:.2e}) & v60 paged_kv4_decode_gqa (err={ae_p:.2e})")


def test_mla_and_fp8_e4m3() -> None:
    # 1) v61 MLA (H=3, S=19, d_h=17, d_c=11)
    H, S, dh, dc = 3, 19, 17, 11
    Q = _rand_f32(H * S * dh, seed=6101, scale=0.25)
    C_kv = _rand_f32(S * dc, seed=6102, scale=0.25)
    W_uk = _rand_f32(H * dh * dc, seed=6103, scale=0.2)
    W_uv = _rand_f32(H * dh * dc, seed=6104, scale=0.2)
    O_got = nk.mla_compressed_kv(H, S, dh, dc, Q, C_kv, W_uk, W_uv, causal=True)
    inv_sq = 1.0 / math.sqrt(float(dh))
    O_ref = [0.0] * (H * S * dh)
    for h in range(H):
        Kh = [[sum(float(W_uk[(h * dh + d) * dc + r]) * float(C_kv[t * dc + r]) for r in range(dc)) for d in range(dh)] for t in range(S)]
        Vh = [[sum(float(W_uv[(h * dh + d) * dc + r]) * float(C_kv[t * dc + r]) for r in range(dc)) for d in range(dh)] for t in range(S)]
        for i in range(S):
            sc = [sum(float(Q[(h * S + i) * dh + d]) * Kh[j][d] for d in range(dh)) * inv_sq for j in range(i + 1)]
            ms = max(sc)
            ws = [math.exp(v - ms) for v in sc]
            invs = 1.0 / sum(ws)
            for d in range(dh):
                O_ref[(h * S + i) * dh + d] = sum(ws[j] * invs * Vh[j][d] for j in range(i + 1))
    ae_m, _, _, _ = _metrics(O_got, O_ref)
    assert ae_m < 1e-4, f"mla_compressed_kv err={ae_m}"

    # 2) v62 FP8 E4M3 Block-128 SwiGLU (M=5, N=13, K=135)
    M, N, K = 5, 13, 135
    nb = (K + 127) // 128
    rng = random.Random(6201)
    X = _rand_f32(M * K, seed=6202, scale=0.35)
    valid = [c for c in range(256) if c not in (0x7F, 0xFF)]
    Wg_q = array("B", [rng.choice(valid) for _ in range(N * K)])
    Wu_q = array("B", [rng.choice(valid) for _ in range(N * K)])
    Wg_s = array("f", [rng.uniform(0.001, 0.004) for _ in range(N * nb)])
    Wu_s = array("f", [rng.uniform(0.001, 0.004) for _ in range(N * nb)])
    Y_got = nk.fp8_e4m3_gemm(M, N, K, X, Wg_q, Wg_s, Wu_q, Wu_s)
    def _e4m3(c: int) -> float:
        s = (c >> 7) & 1
        e = (c >> 3) & 0xF
        m = c & 0x7
        v = math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + m * 0.125, e - 7)
        return -v if s else v
    Y_ref = [0.0] * (M * N)
    for m in range(M):
        for n in range(N):
            g_acc = 0.0
            u_acc = 0.0
            for b in range(nb):
                k0, k1 = b * 128, min((b + 1) * 128, K)
                g_acc += sum(float(X[m * K + k]) * _e4m3(Wg_q[n * K + k]) for k in range(k0, k1)) * float(Wg_s[n * nb + b])
                u_acc += sum(float(X[m * K + k]) * _e4m3(Wu_q[n * K + k]) for k in range(k0, k1)) * float(Wu_s[n * nb + b])
            Y_ref[m * N + n] = (g_acc / (1.0 + math.exp(-g_acc))) * u_acc
    ae_f, _, _, _ = _metrics(Y_got, Y_ref)
    assert ae_f < 1e-4, f"fp8_e4m3_gemm err={ae_f}"
    print(f"[PASS] v61 mla_compressed_kv (err={ae_m:.2e}) & v62 fp8_e4m3_gemm (err={ae_f:.2e})")


def main() -> None:
    test_version_and_threads()
    test_quantize_q8_and_q4()
    test_q8_matmul_exact_and_fast()
    test_q4_matmul_fast()
    test_rmsnorm_swiglu()
    test_rope_inplace()
    test_flash_gqa_attn()
    test_pack_and_bitnet_ternary_matmul()
    test_mamba2_step_decode()
    test_avx2_topk_topp_sample()
    test_flash_decode_splitk_and_fused_rope_kv8()
    test_mamba2_ssd_chunk_and_sparse24_int8()
    test_gla_chunk_and_paged_kv4_decode()
    test_mla_and_fp8_e4m3()
    test_validation_guards()
    bench_decode_latency()
    print("\nALL PYTHON BINDING TESTS PASSED (100%).")


if __name__ == "__main__":
    main()
