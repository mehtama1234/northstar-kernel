#!/usr/bin/env python3
"""C ABI v4.5 End-to-End Verification for NorthStar-Kernel v25.0.0:
  - ns_kernel_mla_compressed_kv (v61 Multi-Head Latent Attention)
  - ns_kernel_fp8_e4m3_gemm     (v62 OCP FP8 E4M3fn Block-128 GEMM + Fused SwiGLU)
"""
from __future__ import annotations

import math
import random
import sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import northstar_kernel as nk  # noqa: E402


def _rand_f32(n: int, seed: int, scale: float = 0.3) -> array:
    rng = random.Random(seed)
    return array("f", [rng.uniform(-scale, scale) for _ in range(n)])


def _e4m3_to_f32(code: int) -> float:
    sign = (code >> 7) & 1
    exp = (code >> 3) & 0xF
    man = code & 0x7
    if exp == 0xF and man == 0x7:
        return float("nan")
    if exp == 0:
        val = math.ldexp(float(man), -9)
    else:
        val = math.ldexp(1.0 + float(man) * 0.125, exp - 7)
    return -val if sign else val


def _max_abs_err(got, ref) -> float:
    assert len(got) == len(ref)
    m = 0.0
    for a, b in zip(got, ref):
        assert math.isfinite(a), f"Non-finite output: {a}"
        d = abs(float(a) - float(b))
        if d > m:
            m = d
    return m


def test_v61_mla_compressed_kv() -> None:
    H, S, d_h, d_c = 4, 29, 19, 13
    Q = _rand_f32(H * S * d_h, seed=61451, scale=0.3)
    C_kv = _rand_f32(S * d_c, seed=61452, scale=0.3)
    W_uk = _rand_f32(H * d_h * d_c, seed=61453, scale=0.25)
    W_uv = _rand_f32(H * d_h * d_c, seed=61454, scale=0.25)

    O_got = nk.mla_compressed_kv(H, S, d_h, d_c, Q, C_kv, W_uk, W_uv, causal=True)
    inv_sq = 1.0 / math.sqrt(float(d_h))
    O_ref = [0.0] * (H * S * d_h)
    for h in range(H):
        K_h = [[0.0] * d_h for _ in range(S)]
        V_h = [[0.0] * d_h for _ in range(S)]
        for t in range(S):
            for d in range(d_h):
                sk = 0.0
                sv = 0.0
                for r in range(d_c):
                    c = float(C_kv[t * d_c + r])
                    sk += float(W_uk[(h * d_h + d) * d_c + r]) * c
                    sv += float(W_uv[(h * d_h + d) * d_c + r]) * c
                K_h[t][d] = sk
                V_h[t][d] = sv
        for i in range(S):
            scores = []
            for j in range(i + 1):
                dot = sum(float(Q[(h * S + i) * d_h + d]) * K_h[j][d] for d in range(d_h))
                scores.append(dot * inv_sq)
            ms = max(scores)
            ws = [math.exp(s - ms) for s in scores]
            inv_s = 1.0 / sum(ws)
            for d in range(d_h):
                O_ref[(h * S + i) * d_h + d] = sum(ws[j] * inv_s * V_h[j][d] for j in range(i + 1))

    err = _max_abs_err(O_got, O_ref)
    kv_comp = (2 * H * d_h) / d_c
    assert err < 1e-4, f"v61 MLA err={err}"
    assert kv_comp >= 4.0
    print(f"[PASS] ns_kernel_mla_compressed_kv (H={H},S={S},dh={d_h},dc={d_c}): err={err:.3e}, KV={kv_comp:.2f}x")


def test_v62_fp8_e4m3_gemm_and_swiglu() -> None:
    M, N, K = 7, 23, 195
    nb = (K + 127) // 128
    rng = random.Random(62451)
    X = _rand_f32(M * K, seed=62452, scale=0.4)
    # Valid non-NaN E4M3 codes (0..126 and 128..254)
    valid_codes = [c for c in range(256) if c not in (0x7F, 0xFF)]
    Wg_q8 = array("B", [rng.choice(valid_codes) for _ in range(N * K)])
    Wu_q8 = array("B", [rng.choice(valid_codes) for _ in range(N * K)])
    Wg_sc = array("f", [rng.uniform(0.001, 0.005) for _ in range(N * nb)])
    Wu_sc = array("f", [rng.uniform(0.001, 0.005) for _ in range(N * nb)])

    # 1) Pure FP8 E4M3 Block-128 GEMM
    Y_gemm = nk.fp8_e4m3_gemm(M, N, K, X, Wg_q8, Wg_sc)
    # 2) Fused FP8 E4M3 Block-128 SwiGLU MLP
    Y_swiglu = nk.fp8_e4m3_gemm(M, N, K, X, Wg_q8, Wg_sc, Wu_q8, Wu_sc)

    ref_gemm = [0.0] * (M * N)
    ref_swiglu = [0.0] * (M * N)
    for m in range(M):
        for n in range(N):
            g_acc = 0.0
            u_acc = 0.0
            for b in range(nb):
                k0 = b * 128
                k1 = min(k0 + 128, K)
                bg = 0.0
                bu = 0.0
                for k in range(k0, k1):
                    xv = float(X[m * K + k])
                    bg += xv * _e4m3_to_f32(Wg_q8[n * K + k])
                    bu += xv * _e4m3_to_f32(Wu_q8[n * K + k])
                g_acc += bg * float(Wg_sc[n * nb + b])
                u_acc += bu * float(Wu_sc[n * nb + b])
            ref_gemm[m * N + n] = g_acc
            ref_swiglu[m * N + n] = (g_acc / (1.0 + math.exp(-g_acc))) * u_acc

    err_g = _max_abs_err(Y_gemm, ref_gemm)
    err_s = _max_abs_err(Y_swiglu, ref_swiglu)
    assert err_g < 1e-4, f"v62 FP8 GEMM err={err_g}"
    assert err_s < 1e-4, f"v62 FP8 SwiGLU err={err_s}"
    print(f"[PASS] ns_kernel_fp8_e4m3_gemm (M={M},N={N},K={K}): gemm_err={err_g:.3e}, swiglu_err={err_s:.3e}")


def main() -> int:
    ver = nk.version()
    abi = nk.abi_version()
    ver_tuple = tuple(int(x) for x in ver.split("."))
    assert ver_tuple >= (4, 5, 0), f"Expected C ABI >= 4.5.0, got {ver}"
    assert abi == 4, f"Expected ABI 4, got {abi}"
    print(f"=== NorthStar-Kernel C ABI v4.5 Verification (ns_version={ver}, abi={abi}) ===")
    test_v61_mla_compressed_kv()
    test_v62_fp8_e4m3_gemm_and_swiglu()
    print("=== ALL C ABI v4.5 TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
