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


def test_version_and_threads() -> None:
    ver = nk.version()
    threads = nk.num_threads()
    assert ver == "2.0.0", f"Expected version 2.0.0, got {ver!r}"
    assert threads >= 1, f"Expected >= 1 OpenMP thread, got {threads}"
    print(f"[PASS] ns_version={ver}, ns_num_threads={threads}, lib={nk.lib_path()}")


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
    print("[PASS] Python API input validation guards")


def bench_decode_latency() -> None:
    # Llama-3.2-3B hidden projection decode shape: M=1, N=3072, K=3072
    M, N, K = 1, 3072, 3072
    X = _rand_f32(M * K, seed=901, scale=0.5)
    # Build deterministic weights quickly via tiled pattern to keep setup instant in pure Python
    tile = _rand_f32(K, seed=902, scale=0.25)
    W_q8_buf = (ctypes.c_char * (N * (K // 32) * 36))()
    W_q4_buf = (ctypes.c_char * (N * (K // 32) * 20))()
    row_q8 = nk.quantize_q8_0(1, K, tile).as_bytes()
    row_q4 = nk.quantize_q4_0(1, K, tile).as_bytes()
    ctypes.memmove(W_q8_buf, row_q8 * N, len(W_q8_buf))
    ctypes.memmove(W_q4_buf, row_q4 * N, len(W_q4_buf))
    W_q8 = nk.Q8Weights(N, K, W_q8_buf)
    W_q4 = nk.Q4Weights(N, K, W_q4_buf)

    Y = array("f", [0.0]) * N
    flops = 2.0 * M * N * K

    for name, fn, W_mat, nbytes in [
        ("Q8_0 exact (v3)", nk.q8_matmul_exact, W_q8, W_q8.nbytes),
        ("Q8_0 fast  (v5)", nk.q8_matmul_fast, W_q8, W_q8.nbytes),
        ("Q4_0 fast  (v5)", nk.q4_matmul_fast, W_q4, W_q4.nbytes),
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


def main() -> None:
    test_version_and_threads()
    test_quantize_q8_and_q4()
    test_q8_matmul_exact_and_fast()
    test_q4_matmul_fast()
    test_rmsnorm_swiglu()
    test_rope_inplace()
    test_flash_gqa_attn()
    test_validation_guards()
    bench_decode_latency()
    print("\nALL PYTHON BINDING TESTS PASSED (100%).")


if __name__ == "__main__":
    main()
