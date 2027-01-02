"""NorthStar-Kernel v3.0 — Zero-dependency Python ctypes SDK (ABI v3).

Exposes verified AVX2 + FMA + OpenMP C++ kernels from libnorthstar_kernel.so
without requiring NumPy or any third-party packages. Works zero-copy with
`array('f')`, `array('i')`, and `ctypes` buffers, and seamlessly accepts plain Python lists.
"""

from __future__ import annotations

from array import array
import ctypes
import os
from pathlib import Path
from typing import Iterable, Optional, Union

Q8_BLOCK_SIZE = 32
Q8_BLOCK_BYTES = 36  # 4B float32 scale + 32B int8 qs
Q4_BLOCK_SIZE = 32
Q4_BLOCK_BYTES = 20  # 4B float32 scale + 16B packed 4-bit nibbles
TERNARY_BLOCK_SIZE = 128
TERNARY_BLOCK_BYTES = 36  # 4B float32 scale + 32B packed 2-bit ternary codes

FloatBuffer = Union[array, ctypes.Array, ctypes.POINTER(ctypes.c_float), list, tuple]
IntBuffer = Union[array, ctypes.Array, ctypes.POINTER(ctypes.c_int), list, tuple]
RawBuffer = Union["Q8Weights", "Q4Weights", "Ternary128Weights", bytearray, bytes, ctypes.Array, ctypes.c_void_p]

_FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
_INT_PTR = ctypes.POINTER(ctypes.c_int)


def _find_library() -> Path:
    env_path = os.environ.get("NORTHSTAR_KERNEL_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"NORTHSTAR_KERNEL_LIB points to missing file: {p}")

    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "lib" / "libnorthstar_kernel.so",
        here.parent / "libnorthstar_kernel.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate libnorthstar_kernel.so (searched: {searched})")


def _load_library() -> tuple[Path, ctypes.CDLL]:
    path = _find_library()
    cdll = ctypes.CDLL(str(path))

    cdll.ns_version.argtypes = []
    cdll.ns_version.restype = ctypes.c_char_p

    cdll.ns_abi_version.argtypes = []
    cdll.ns_abi_version.restype = ctypes.c_int

    cdll.ns_num_threads.argtypes = []
    cdll.ns_num_threads.restype = ctypes.c_int

    cdll.ns_quantize_q8_0.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_void_p,
    ]
    cdll.ns_quantize_q8_0.restype = None

    cdll.ns_quantize_q4_0.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_void_p,
    ]
    cdll.ns_quantize_q4_0.restype = None

    cdll.ns_q8_matmul_exact.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_void_p,
        _FLOAT_PTR,
    ]
    cdll.ns_q8_matmul_exact.restype = None

    cdll.ns_q8_matmul_fast.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_void_p,
        _FLOAT_PTR,
    ]
    cdll.ns_q8_matmul_fast.restype = None

    cdll.ns_q4_matmul_fast.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_void_p,
        _FLOAT_PTR,
    ]
    cdll.ns_q4_matmul_fast.restype = None

    cdll.ns_rmsnorm_swiglu.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_float,
    ]
    cdll.ns_rmsnorm_swiglu.restype = None

    cdll.ns_rope_inplace.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_float,
    ]
    cdll.ns_rope_inplace.restype = None

    cdll.ns_flash_gqa_attn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_int,
    ]
    cdll.ns_flash_gqa_attn.restype = None

    cdll.ns_pack_ternary128.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_void_p,
    ]
    cdll.ns_pack_ternary128.restype = None

    cdll.ns_bitnet_ternary_matmul.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        ctypes.c_void_p,
        _FLOAT_PTR,
    ]
    cdll.ns_bitnet_ternary_matmul.restype = None

    cdll.ns_mamba2_step_decode.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
    ]
    cdll.ns_mamba2_step_decode.restype = None

    cdll.ns_avx2_topk_topp_sample.argtypes = [
        ctypes.c_int,
        _FLOAT_PTR,
        _INT_PTR,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    cdll.ns_avx2_topk_topp_sample.restype = ctypes.c_int

    _U8_PTR = ctypes.POINTER(ctypes.c_uint8)
    _U16_PTR = ctypes.POINTER(ctypes.c_uint16)
    _U32_PTR = ctypes.POINTER(ctypes.c_uint32)

    cdll.ns_pack_fp16.argtypes = [ctypes.c_int, ctypes.c_int, _FLOAT_PTR, _U16_PTR]
    cdll.ns_pack_fp16.restype = None

    cdll.ns_fp16_matmul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOAT_PTR, _U16_PTR, _FLOAT_PTR
    ]
    cdll.ns_fp16_matmul.restype = None

    cdll.ns_pack_bf16.argtypes = [ctypes.c_int, ctypes.c_int, _FLOAT_PTR, _U16_PTR]
    cdll.ns_pack_bf16.restype = None

    cdll.ns_bf16_matmul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOAT_PTR, _U16_PTR, _FLOAT_PTR
    ]
    cdll.ns_bf16_matmul.restype = None

    cdll.ns_pack_awq_int4_g128.argtypes = [
        ctypes.c_int, ctypes.c_int, _FLOAT_PTR, _U32_PTR, _U16_PTR, _U8_PTR
    ]
    cdll.ns_pack_awq_int4_g128.restype = None

    cdll.ns_awq_int4_g128_matmul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _U32_PTR, _U16_PTR, _U8_PTR, _FLOAT_PTR
    ]
    cdll.ns_awq_int4_g128_matmul.restype = None

    cdll.ns_streaming_sink_attn_step.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
        ctypes.c_float, ctypes.c_int
    ]
    cdll.ns_streaming_sink_attn_step.restype = None

    cdll.ns_moe_grouped_swiglu_fp32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
    ]
    cdll.ns_moe_grouped_swiglu_fp32.restype = None

    cdll.ns_spec_tree_attn_flash.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _U8_PTR, _FLOAT_PTR,
    ]
    cdll.ns_spec_tree_attn_flash.restype = None

    cdll.ns_verify_spec_tree_exact.argtypes = [
        ctypes.c_int, ctypes.c_int,
        _INT_PTR, _INT_PTR, _FLOAT_PTR,
        _INT_PTR, _INT_PTR, _INT_PTR, _INT_PTR,
    ]
    cdll.ns_verify_spec_tree_exact.restype = None

    _I8_PTR = ctypes.POINTER(ctypes.c_int8)

    cdll.ns_flash_decode_splitk_fp32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
        ctypes.c_int,
    ]
    cdll.ns_flash_decode_splitk_fp32.restype = None

    cdll.ns_fused_rope_kv8_append.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
        _FLOAT_PTR, _FLOAT_PTR,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR,
        _I8_PTR, _FLOAT_PTR, _I8_PTR, _FLOAT_PTR,
    ]
    cdll.ns_fused_rope_kv8_append.restype = None

    cdll.ns_mamba2_ssd_chunk_fp32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
    ]
    cdll.ns_mamba2_ssd_chunk_fp32.restype = None

    cdll.ns_sparse24_int8_gemm.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _I8_PTR, _U8_PTR, _FLOAT_PTR, _FLOAT_PTR,
    ]
    cdll.ns_sparse24_int8_gemm.restype = None

    cdll.ns_gla_chunk_attn_fp32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
    ]
    cdll.ns_gla_chunk_attn_fp32.restype = None

    cdll.ns_paged_kv4_decode_gqa.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _INT_PTR, _FLOAT_PTR, _U8_PTR, _FLOAT_PTR, _U8_PTR, _FLOAT_PTR, _FLOAT_PTR,
    ]
    cdll.ns_paged_kv4_decode_gqa.restype = None

    cdll.ns_kernel_mla_compressed_kv.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR, _FLOAT_PTR,
    ]
    cdll.ns_kernel_mla_compressed_kv.restype = None

    cdll.ns_kernel_fp8_e4m3_gemm.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _FLOAT_PTR, _U8_PTR, _FLOAT_PTR, _U8_PTR, _FLOAT_PTR, _FLOAT_PTR,
    ]
    cdll.ns_kernel_fp8_e4m3_gemm.restype = None

    return path, cdll


_LIB_PATH, lib = _load_library()


def lib_path() -> str:
    """Return the absolute path to the loaded libnorthstar_kernel.so."""
    return str(_LIB_PATH)


def version() -> str:
    """Return the NorthStar-Kernel C library version string."""
    return lib.ns_version().decode("utf-8")


def abi_version() -> int:
    """Return the NorthStar-Kernel C ABI version integer (4 for v4.0)."""
    return int(lib.ns_abi_version())


def num_threads() -> int:
    """Return the active OpenMP max thread count."""
    return int(lib.ns_num_threads())


class Q8Weights:
    """Packed Q8_0 weight matrix [N, K] backed by a contiguous ctypes buffer."""

    __slots__ = ("N", "K", "buffer")

    def __init__(self, N: int, K: int, buffer: ctypes.Array):
        self.N = N
        self.K = K
        self.buffer = buffer

    @property
    def nbytes(self) -> int:
        return len(self.buffer)

    @property
    def ptr(self) -> ctypes.c_void_p:
        return ctypes.cast(self.buffer, ctypes.c_void_p)

    def as_bytes(self) -> bytes:
        return bytes(self.buffer)


class Q4Weights:
    """Packed Q4_0 weight matrix [N, K] backed by a contiguous ctypes buffer."""

    __slots__ = ("N", "K", "buffer")

    def __init__(self, N: int, K: int, buffer: ctypes.Array):
        self.N = N
        self.K = K
        self.buffer = buffer

    @property
    def nbytes(self) -> int:
        return len(self.buffer)

    @property
    def ptr(self) -> ctypes.c_void_p:
        return ctypes.cast(self.buffer, ctypes.c_void_p)

    def as_bytes(self) -> bytes:
        return bytes(self.buffer)


class Ternary128Weights:
    """Packed BitNet b1.58 TernaryBlock128 weight matrix [N, K] backed by a contiguous ctypes buffer."""

    __slots__ = ("N", "K", "buffer")

    def __init__(self, N: int, K: int, buffer: ctypes.Array):
        self.N = N
        self.K = K
        self.buffer = buffer

    @property
    def nbytes(self) -> int:
        return len(self.buffer)

    @property
    def ptr(self) -> ctypes.c_void_p:
        return ctypes.cast(self.buffer, ctypes.c_void_p)

    def as_bytes(self) -> bytes:
        return bytes(self.buffer)


def _as_f32_ptr(
    buf: FloatBuffer,
    expected_len: Optional[int] = None,
    name: str = "buffer",
    writable: bool = False,
) -> tuple[ctypes.POINTER(ctypes.c_float), object]:
    """Return (float* pointer, keepalive_owner) with zero-copy for array('f') and ctypes arrays."""
    if isinstance(buf, array):
        if buf.typecode != "f":
            raise TypeError(f"{name} must have array typecode 'f', got '{buf.typecode}'")
        if expected_len is not None and len(buf) != expected_len:
            raise ValueError(f"{name} length {len(buf)} != expected {expected_len}")
        addr, _ = buf.buffer_info()
        return ctypes.cast(addr, _FLOAT_PTR), buf

    if isinstance(buf, ctypes.Array):
        if buf._type_ is not ctypes.c_float:
            raise TypeError(f"{name} ctypes.Array must hold c_float, got {buf._type_}")
        if expected_len is not None and len(buf) != expected_len:
            raise ValueError(f"{name} length {len(buf)} != expected {expected_len}")
        return ctypes.cast(buf, _FLOAT_PTR), buf

    if isinstance(buf, _FLOAT_PTR):
        return buf, buf

    if writable:
        raise TypeError(f"Writable {name} must be array('f'), c_float ctypes.Array, or POINTER(c_float)")

    arr = array("f", buf)
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(f"{name} length {len(arr)} != expected {expected_len}")
    addr, _ = arr.buffer_info()
    return ctypes.cast(addr, _FLOAT_PTR), arr


def _as_i32_ptr(
    buf: Optional[IntBuffer],
    name: str = "tokens",
) -> tuple[Optional[ctypes.POINTER(ctypes.c_int)], int, object]:
    """Return (int* pointer, length, keepalive_owner) with zero-copy for array('i') and c_int arrays."""
    if buf is None:
        return None, 0, None

    if isinstance(buf, array):
        if buf.typecode == "i" and buf.itemsize == ctypes.sizeof(ctypes.c_int):
            if len(buf) == 0:
                return None, 0, buf
            addr, _ = buf.buffer_info()
            return ctypes.cast(addr, _INT_PTR), len(buf), buf
        items = list(buf)
        if not items:
            return None, 0, items
        cbuf = (ctypes.c_int * len(items))(*items)
        return ctypes.cast(cbuf, _INT_PTR), len(items), cbuf

    if isinstance(buf, ctypes.Array):
        if buf._type_ is not ctypes.c_int:
            raise TypeError(f"{name} ctypes.Array must hold c_int, got {buf._type_}")
        if len(buf) == 0:
            return None, 0, buf
        return ctypes.cast(buf, _INT_PTR), len(buf), buf

    if isinstance(buf, _INT_PTR):
        raise TypeError(f"{name} as raw POINTER(c_int) requires an explicit sequence or ctypes.Array")

    items = list(buf)
    if not items:
        return None, 0, items
    if array("i").itemsize == ctypes.sizeof(ctypes.c_int):
        arr = array("i", items)
        addr, _ = arr.buffer_info()
        return ctypes.cast(addr, _INT_PTR), len(arr), arr
    cbuf = (ctypes.c_int * len(items))(*items)
    return ctypes.cast(cbuf, _INT_PTR), len(items), cbuf


def _as_void_ptr(
    buf: RawBuffer,
    expected_bytes: Optional[int] = None,
    name: str = "weights",
    writable: bool = False,
) -> tuple[ctypes.c_void_p, object]:
    """Return (void* pointer, keepalive_owner) for quantized weight buffers."""
    if isinstance(buf, (Q8Weights, Q4Weights, Ternary128Weights)):
        if expected_bytes is not None and buf.nbytes != expected_bytes:
            raise ValueError(f"{name} size {buf.nbytes}B != expected {expected_bytes}B")
        return buf.ptr, buf.buffer

    if isinstance(buf, ctypes.Array):
        nbytes = ctypes.sizeof(buf)
        if expected_bytes is not None and nbytes != expected_bytes:
            raise ValueError(f"{name} size {nbytes}B != expected {expected_bytes}B")
        return ctypes.cast(buf, ctypes.c_void_p), buf

    if isinstance(buf, bytearray):
        if expected_bytes is not None and len(buf) != expected_bytes:
            raise ValueError(f"{name} size {len(buf)}B != expected {expected_bytes}B")
        cbuf = (ctypes.c_char * len(buf)).from_buffer(buf)
        return ctypes.cast(cbuf, ctypes.c_void_p), cbuf

    if isinstance(buf, bytes):
        if writable:
            raise TypeError(f"Writable {name} cannot be immutable bytes")
        if expected_bytes is not None and len(buf) != expected_bytes:
            raise ValueError(f"{name} size {len(buf)}B != expected {expected_bytes}B")
        return ctypes.cast(ctypes.c_char_p(buf), ctypes.c_void_p), buf

    if isinstance(buf, ctypes.c_void_p):
        return buf, buf

    raise TypeError(f"Unsupported {name} buffer type: {type(buf).__name__}")


def _alloc_f32(n: int) -> array:
    return array("f", [0.0]) * n


def quantize_q8_0(
    N: int,
    K: int,
    W_fp32: FloatBuffer,
    out: Optional[RawBuffer] = None,
) -> Union[Q8Weights, RawBuffer]:
    """Quantize FP32 weight matrix [N, K] into packed Q8_0 blocks (36 bytes / 32 weights)."""
    if N <= 0 or K <= 0 or (K % Q8_BLOCK_SIZE) != 0:
        raise ValueError(f"Invalid Q8_0 dimensions: N={N}, K={K} (K must be a positive multiple of {Q8_BLOCK_SIZE})")
    nbytes = N * (K // Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES
    w_ptr, _w_keep = _as_f32_ptr(W_fp32, expected_len=N * K, name="W_fp32")
    if out is None:
        buf = (ctypes.c_char * nbytes)()
        lib.ns_quantize_q8_0(N, K, w_ptr, ctypes.cast(buf, ctypes.c_void_p))
        return Q8Weights(N, K, buf)
    out_ptr, _o_keep = _as_void_ptr(out, expected_bytes=nbytes, name="out", writable=True)
    lib.ns_quantize_q8_0(N, K, w_ptr, out_ptr)
    return out


def quantize_q4_0(
    N: int,
    K: int,
    W_fp32: FloatBuffer,
    out: Optional[RawBuffer] = None,
) -> Union[Q4Weights, RawBuffer]:
    """Quantize FP32 weight matrix [N, K] into packed Q4_0 blocks (20 bytes / 32 weights)."""
    if N <= 0 or K <= 0 or (K % Q4_BLOCK_SIZE) != 0:
        raise ValueError(f"Invalid Q4_0 dimensions: N={N}, K={K} (K must be a positive multiple of {Q4_BLOCK_SIZE})")
    nbytes = N * (K // Q4_BLOCK_SIZE) * Q4_BLOCK_BYTES
    w_ptr, _w_keep = _as_f32_ptr(W_fp32, expected_len=N * K, name="W_fp32")
    if out is None:
        buf = (ctypes.c_char * nbytes)()
        lib.ns_quantize_q4_0(N, K, w_ptr, ctypes.cast(buf, ctypes.c_void_p))
        return Q4Weights(N, K, buf)
    out_ptr, _o_keep = _as_void_ptr(out, expected_bytes=nbytes, name="out", writable=True)
    lib.ns_quantize_q4_0(N, K, w_ptr, out_ptr)
    return out


def q8_matmul_exact(
    M: int,
    N: int,
    K: int,
    X: FloatBuffer,
    W_q8: RawBuffer,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Compute Y[M, N] = X[M, K] @ dequant(W_q8[N, K])^T using v3 exact FP32-activation AVX2+OpenMP."""
    if M <= 0 or N <= 0 or K <= 0 or (K % Q8_BLOCK_SIZE) != 0:
        raise ValueError(f"Invalid dimensions: M={M}, N={N}, K={K}")
    nbytes = N * (K // Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES
    x_ptr, _x_keep = _as_f32_ptr(X, expected_len=M * K, name="X")
    w_ptr, _w_keep = _as_void_ptr(W_q8, expected_bytes=nbytes, name="W_q8")
    y_buf = _alloc_f32(M * N) if out is None else out
    y_ptr, _y_keep = _as_f32_ptr(y_buf, expected_len=M * N, name="out", writable=True)
    lib.ns_q8_matmul_exact(M, N, K, x_ptr, w_ptr, y_ptr)
    return y_buf


def q8_matmul_fast(
    M: int,
    N: int,
    K: int,
    X: FloatBuffer,
    W_q8: RawBuffer,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Compute Y[M, N] = X[M, K] @ dequant(W_q8[N, K])^T using v5 L2-tiled int8 dot-product kernel."""
    if M <= 0 or N <= 0 or K <= 0 or (K % Q8_BLOCK_SIZE) != 0:
        raise ValueError(f"Invalid dimensions: M={M}, N={N}, K={K}")
    nbytes = N * (K // Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES
    x_ptr, _x_keep = _as_f32_ptr(X, expected_len=M * K, name="X")
    w_ptr, _w_keep = _as_void_ptr(W_q8, expected_bytes=nbytes, name="W_q8")
    y_buf = _alloc_f32(M * N) if out is None else out
    y_ptr, _y_keep = _as_f32_ptr(y_buf, expected_len=M * N, name="out", writable=True)
    lib.ns_q8_matmul_fast(M, N, K, x_ptr, w_ptr, y_ptr)
    return y_buf


def q4_matmul_fast(
    M: int,
    N: int,
    K: int,
    X: FloatBuffer,
    W_q4: RawBuffer,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Compute Y[M, N] = X[M, K] @ dequant(W_q4[N, K])^T using v5 direct 4-bit nibble AVX2 dot-product."""
    if M <= 0 or N <= 0 or K <= 0 or (K % Q4_BLOCK_SIZE) != 0:
        raise ValueError(f"Invalid dimensions: M={M}, N={N}, K={K}")
    nbytes = N * (K // Q4_BLOCK_SIZE) * Q4_BLOCK_BYTES
    x_ptr, _x_keep = _as_f32_ptr(X, expected_len=M * K, name="X")
    w_ptr, _w_keep = _as_void_ptr(W_q4, expected_bytes=nbytes, name="W_q4")
    y_buf = _alloc_f32(M * N) if out is None else out
    y_ptr, _y_keep = _as_f32_ptr(y_buf, expected_len=M * N, name="out", writable=True)
    lib.ns_q4_matmul_fast(M, N, K, x_ptr, w_ptr, y_ptr)
    return y_buf


def rmsnorm_swiglu(
    M: int,
    D: int,
    X: FloatBuffer,
    W: FloatBuffer,
    Gate: FloatBuffer,
    Up: FloatBuffer,
    out: Optional[FloatBuffer] = None,
    eps: float = 1e-5,
) -> FloatBuffer:
    """Compute fused Out[M, D] = silu(RMSNorm(X, W, eps) * Gate) * Up using v3 AVX2+OpenMP."""
    if M <= 0 or D <= 0:
        raise ValueError(f"Invalid dimensions: M={M}, D={D}")
    x_ptr, _x_keep = _as_f32_ptr(X, expected_len=M * D, name="X")
    w_ptr, _w_keep = _as_f32_ptr(W, expected_len=D, name="W")
    g_ptr, _g_keep = _as_f32_ptr(Gate, expected_len=M * D, name="Gate")
    u_ptr, _u_keep = _as_f32_ptr(Up, expected_len=M * D, name="Up")
    o_buf = _alloc_f32(M * D) if out is None else out
    o_ptr, _o_keep = _as_f32_ptr(o_buf, expected_len=M * D, name="out", writable=True)
    lib.ns_rmsnorm_swiglu(M, D, x_ptr, w_ptr, g_ptr, u_ptr, o_ptr, float(eps))
    return o_buf


def rope_inplace(
    seq_len: int,
    num_heads: int,
    head_dim: int,
    pos_offset: int,
    X: FloatBuffer,
    theta: float = 500000.0,
) -> FloatBuffer:
    """Apply Llama-3 style half-rotated RoPE in-place to X[num_heads, seq_len, head_dim]."""
    if seq_len <= 0 or num_heads <= 0 or head_dim <= 0 or (head_dim % 2) != 0:
        raise ValueError(
            f"Invalid RoPE dimensions: seq_len={seq_len}, num_heads={num_heads}, head_dim={head_dim}"
        )
    expected = num_heads * seq_len * head_dim
    if isinstance(X, list):
        if len(X) != expected:
            raise ValueError(f"X length {len(X)} != expected {expected}")
        arr = array("f", X)
        x_ptr, _ = _as_f32_ptr(arr, expected_len=expected, name="X", writable=True)
        lib.ns_rope_inplace(seq_len, num_heads, head_dim, pos_offset, x_ptr, float(theta))
        X[:] = arr
        return X

    x_ptr, _x_keep = _as_f32_ptr(X, expected_len=expected, name="X", writable=True)
    lib.ns_rope_inplace(seq_len, num_heads, head_dim, pos_offset, x_ptr, float(theta))
    return X


def flash_gqa_attn(
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    Q: FloatBuffer,
    K: FloatBuffer,
    V: FloatBuffer,
    out: Optional[FloatBuffer] = None,
    causal: bool = True,
) -> FloatBuffer:
    """Compute single-pass online-softmax Flash GQA attention (HND layout)."""
    if (
        seq_q <= 0
        or seq_kv <= 0
        or num_heads <= 0
        or num_kv_heads <= 0
        or head_dim <= 0
        or (num_heads % num_kv_heads) != 0
    ):
        raise ValueError(
            f"Invalid GQA dimensions: seq_q={seq_q}, seq_kv={seq_kv}, "
            f"num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )
    q_ptr, _q_keep = _as_f32_ptr(Q, expected_len=num_heads * seq_q * head_dim, name="Q")
    k_ptr, _k_keep = _as_f32_ptr(K, expected_len=num_kv_heads * seq_kv * head_dim, name="K")
    v_ptr, _v_keep = _as_f32_ptr(V, expected_len=num_kv_heads * seq_kv * head_dim, name="V")
    o_buf = _alloc_f32(num_heads * seq_q * head_dim) if out is None else out
    o_ptr, _o_keep = _as_f32_ptr(o_buf, expected_len=num_heads * seq_q * head_dim, name="out", writable=True)
    lib.ns_flash_gqa_attn(
        seq_q,
        seq_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        1 if causal else 0,
    )
    return o_buf


def pack_ternary128(
    N: int,
    K: int,
    W_fp32: FloatBuffer,
    out: Optional[RawBuffer] = None,
) -> Union[Ternary128Weights, RawBuffer]:
    """Quantize & pack FP32 weight matrix [N, K] into BitNet b1.58 TernaryBlock128 (36 bytes / 128 weights)."""
    if N <= 0 or K <= 0 or (K % TERNARY_BLOCK_SIZE) != 0:
        raise ValueError(
            f"Invalid Ternary128 dimensions: N={N}, K={K} (K must be a positive multiple of {TERNARY_BLOCK_SIZE})"
        )
    nbytes = N * (K // TERNARY_BLOCK_SIZE) * TERNARY_BLOCK_BYTES
    w_ptr, _w_keep = _as_f32_ptr(W_fp32, expected_len=N * K, name="W_fp32")
    if out is None:
        buf = (ctypes.c_char * nbytes)()
        lib.ns_pack_ternary128(N, K, w_ptr, ctypes.cast(buf, ctypes.c_void_p))
        return Ternary128Weights(N, K, buf)
    out_ptr, _o_keep = _as_void_ptr(out, expected_bytes=nbytes, name="out", writable=True)
    lib.ns_pack_ternary128(N, K, w_ptr, out_ptr)
    return out


def bitnet_ternary_matmul(
    M: int,
    N: int,
    K: int,
    X: FloatBuffer,
    W_t128: RawBuffer,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Compute Y[M, N] = X[M, K] @ dequant(W_t128[N, K])^T using v15 BitNet b1.58 AVX2+OpenMP kernel."""
    if M <= 0 or N <= 0 or K <= 0 or (K % TERNARY_BLOCK_SIZE) != 0:
        raise ValueError(
            f"Invalid BitNet Ternary dimensions: M={M}, N={N}, K={K} "
            f"(K must be a positive multiple of {TERNARY_BLOCK_SIZE})"
        )
    nbytes = N * (K // TERNARY_BLOCK_SIZE) * TERNARY_BLOCK_BYTES
    x_ptr, _x_keep = _as_f32_ptr(X, expected_len=M * K, name="X")
    w_ptr, _w_keep = _as_void_ptr(W_t128, expected_bytes=nbytes, name="W_t128")
    y_buf = _alloc_f32(M * N) if out is None else out
    y_ptr, _y_keep = _as_f32_ptr(y_buf, expected_len=M * N, name="out", writable=True)
    lib.ns_bitnet_ternary_matmul(M, N, K, x_ptr, w_ptr, y_ptr)
    return y_buf


def mamba2_step_decode(
    H: int,
    P: int,
    N: int,
    X: FloatBuffer,
    dt: FloatBuffer,
    A: FloatBuffer,
    B: FloatBuffer,
    C: FloatBuffer,
    D_skip: FloatBuffer,
    h_state: FloatBuffer,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Run one O(1)-state Mamba-2 recurrent decode step (updates h_state[H, P, N] in-place, returns Y[H, P])."""
    if H <= 0 or P <= 0 or N <= 0:
        raise ValueError(f"Invalid Mamba-2 dimensions: H={H}, P={P}, N={N}")
    x_ptr, _x_keep = _as_f32_ptr(X, expected_len=H * P, name="X")
    dt_ptr, _dt_keep = _as_f32_ptr(dt, expected_len=H, name="dt")
    a_ptr, _a_keep = _as_f32_ptr(A, expected_len=H, name="A")
    b_ptr, _b_keep = _as_f32_ptr(B, expected_len=H * N, name="B")
    c_ptr, _c_keep = _as_f32_ptr(C, expected_len=H * N, name="C")
    d_ptr, _d_keep = _as_f32_ptr(D_skip, expected_len=H, name="D_skip")
    y_buf = _alloc_f32(H * P) if out is None else out
    y_ptr, _y_keep = _as_f32_ptr(y_buf, expected_len=H * P, name="out", writable=True)

    state_len = H * P * N
    if isinstance(h_state, list):
        if len(h_state) != state_len:
            raise ValueError(f"h_state length {len(h_state)} != expected {state_len}")
        h_arr = array("f", h_state)
        h_ptr, _ = _as_f32_ptr(h_arr, expected_len=state_len, name="h_state", writable=True)
        lib.ns_mamba2_step_decode(H, P, N, x_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, h_ptr, y_ptr)
        h_state[:] = h_arr
        return y_buf

    h_ptr, _h_keep = _as_f32_ptr(h_state, expected_len=state_len, name="h_state", writable=True)
    lib.ns_mamba2_step_decode(H, P, N, x_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, h_ptr, y_ptr)
    return y_buf


def avx2_topk_topp_sample(
    logits: FloatBuffer,
    recent_tokens: Optional[IntBuffer] = None,
    rep_penalty: float = 1.0,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    seed: int = 42,
    V: Optional[int] = None,
) -> int:
    """Sample a single token ID using v22 fused AVX2+OpenMP Top-K / Top-P / temperature / rep-penalty sampler."""
    if V is None:
        if isinstance(logits, _FLOAT_PTR):
            raise ValueError("V must be provided when logits is a raw POINTER(c_float)")
        V = len(logits)
    if V <= 0:
        raise ValueError(f"Invalid vocabulary size: V={V}")
    l_ptr, _l_keep = _as_f32_ptr(logits, expected_len=V, name="logits")
    rec_ptr, n_recent, _r_keep = _as_i32_ptr(recent_tokens, name="recent_tokens")
    return int(
        lib.ns_avx2_topk_topp_sample(
            V,
            l_ptr,
            rec_ptr,
            n_recent,
            float(rep_penalty),
            float(temperature),
            int(top_k),
            float(top_p),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
        )
    )


def moe_grouped_swiglu_fp32(
    M: int,
    D: int,
    FFN: int,
    E: int,
    top_k: int,
    X: FloatBuffer,
    W_router: FloatBuffer,
    W_gate_all: FloatBuffer,
    W_up_all: FloatBuffer,
    W_down_all: FloatBuffer,
) -> array:
    """Run v53 AVX2+FMA+OpenMP Top-K Sparse-Dense MoE Grouped SwiGLU (FP32 weights)."""
    x_ptr, _xk = _as_f32_ptr(X, expected_len=M * D, name="X")
    wr_ptr, _wrk = _as_f32_ptr(W_router, expected_len=E * D, name="W_router")
    wg_ptr, _wgk = _as_f32_ptr(W_gate_all, expected_len=E * FFN * D, name="W_gate_all")
    wu_ptr, _wuk = _as_f32_ptr(W_up_all, expected_len=E * FFN * D, name="W_up_all")
    wd_ptr, _wdk = _as_f32_ptr(W_down_all, expected_len=E * D * FFN, name="W_down_all")
    out = array("f", [0.0]) * (M * D)
    out_ptr = ctypes.cast(out.buffer_info()[0], _FLOAT_PTR)
    lib.ns_moe_grouped_swiglu_fp32(M, D, FFN, E, top_k, x_ptr, wr_ptr, wg_ptr, wu_ptr, wd_ptr, out_ptr)
    return out


def spec_tree_attn_flash(
    H: int,
    KVH: int,
    L_kv: int,
    K_tree: int,
    HD: int,
    Q: FloatBuffer,
    K_prefix: FloatBuffer,
    V_prefix: FloatBuffer,
    K_tree_kv: FloatBuffer,
    V_tree_kv: FloatBuffer,
    ancestor_mask: Union[bytes, bytearray, array, list, tuple],
) -> array:
    """Run v54 AVX2+FMA+OpenMP Flash-style Online-Softmax Speculative Tree-Attention."""
    q_ptr, _qk = _as_f32_ptr(Q, expected_len=H * K_tree * HD, name="Q")
    kp_ptr, _kpk = _as_f32_ptr(K_prefix, expected_len=KVH * L_kv * HD, name="K_prefix") if L_kv > 0 else (ctypes.cast(0, _FLOAT_PTR), None)
    vp_ptr, _vpk = _as_f32_ptr(V_prefix, expected_len=KVH * L_kv * HD, name="V_prefix") if L_kv > 0 else (ctypes.cast(0, _FLOAT_PTR), None)
    kt_ptr, _ktk = _as_f32_ptr(K_tree_kv, expected_len=KVH * K_tree * HD, name="K_tree_kv")
    vt_ptr, _vtk = _as_f32_ptr(V_tree_kv, expected_len=KVH * K_tree * HD, name="V_tree_kv")
    mask_arr = ancestor_mask if isinstance(ancestor_mask, array) and ancestor_mask.typecode == "B" else array("B", ancestor_mask)
    if len(mask_arr) != K_tree * K_tree:
        raise ValueError(f"ancestor_mask length {len(mask_arr)} != K_tree*K_tree ({K_tree * K_tree})")
    mask_ptr = ctypes.cast(mask_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint8))
    out = array("f", [0.0]) * (H * K_tree * HD)
    out_ptr = ctypes.cast(out.buffer_info()[0], _FLOAT_PTR)
    lib.ns_spec_tree_attn_flash(H, KVH, L_kv, K_tree, HD, q_ptr, kp_ptr, vp_ptr, kt_ptr, vt_ptr, mask_ptr, out_ptr)
    return out


def verify_spec_tree_exact(
    K_tree: int,
    V: int,
    parent: IntBuffer,
    token_id: IntBuffer,
    target_logits: FloatBuffer,
) -> tuple[list[int], list[int]]:
    """Run v54 exact greedy longest-accepted-prefix speculative tree verifier."""
    p_ptr, _pn, _pk = _as_i32_ptr(parent, name="parent")
    t_ptr, _tn, _tk = _as_i32_ptr(token_id, name="token_id")
    l_ptr, _lk = _as_f32_ptr(target_logits, expected_len=K_tree * V, name="target_logits")
    nodes_buf = array("i", [0]) * K_tree
    toks_buf = array("i", [0]) * (K_tree + 1)
    n_nodes = ctypes.c_int(0)
    n_toks = ctypes.c_int(0)
    lib.ns_verify_spec_tree_exact(
        K_tree,
        V,
        p_ptr,
        t_ptr,
        l_ptr,
        ctypes.cast(nodes_buf.buffer_info()[0], _INT_PTR),
        ctypes.cast(toks_buf.buffer_info()[0], _INT_PTR),
        ctypes.byref(n_nodes),
        ctypes.byref(n_toks),
    )
    return list(nodes_buf[: n_nodes.value]), list(toks_buf[: n_toks.value])


def flash_decode_splitk_fp32(
    H: int,
    KVH: int,
    L_kv: int,
    HD: int,
    Q: FloatBuffer,
    K: FloatBuffer,
    V: FloatBuffer,
    num_splits: int = 0,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Run v55 AVX2+FMA+OpenMP Split-K Flash-Decoding Long-Context GQA Attention (batch=1)."""
    if H <= 0 or KVH <= 0 or (H % KVH) != 0 or L_kv <= 0 or HD <= 0:
        raise ValueError(
            f"Invalid Split-K Flash-Decode dimensions: H={H}, KVH={KVH}, L_kv={L_kv}, HD={HD}"
        )
    q_ptr, _qk = _as_f32_ptr(Q, expected_len=H * HD, name="Q")
    k_ptr, _kk = _as_f32_ptr(K, expected_len=KVH * L_kv * HD, name="K")
    v_ptr, _vk = _as_f32_ptr(V, expected_len=KVH * L_kv * HD, name="V")
    o_buf = _alloc_f32(H * HD) if out is None else out
    o_ptr, _ok = _as_f32_ptr(o_buf, expected_len=H * HD, name="out", writable=True)
    lib.ns_flash_decode_splitk_fp32(H, KVH, L_kv, HD, q_ptr, k_ptr, v_ptr, o_ptr, int(num_splits))
    return o_buf


def fused_rope_kv8_append(
    M: int,
    H: int,
    KVH: int,
    HD: int,
    X_q: FloatBuffer,
    X_k: FloatBuffer,
    X_v: FloatBuffer,
    W_q: FloatBuffer,
    W_k: FloatBuffer,
    cos_table: FloatBuffer,
    sin_table: FloatBuffer,
    K_cache_i8: array,
    K_scales: FloatBuffer,
    V_cache_i8: array,
    V_scales: FloatBuffer,
    eps: float = 1e-5,
    cache_pos: int = 0,
    max_seq: Optional[int] = None,
    return_k_fp32: bool = False,
) -> Union[array, tuple[array, array]]:
    """Run v56 single-pass fused RMSNorm + Half-Split RoPE + Per-Head INT8 KV-Cache Quantize & Append."""
    if M <= 0 or H <= 0 or KVH <= 0 or HD <= 0 or (HD % 2) != 0:
        raise ValueError(
            f"Invalid v56 dimensions: M={M}, H={H}, KVH={KVH}, HD={HD} (HD must be positive even)"
        )
    if max_seq is None:
        max_seq = len(K_scales) // KVH
    if cache_pos < 0 or cache_pos + M > max_seq:
        raise ValueError(f"Invalid cache range: cache_pos={cache_pos}, M={M}, max_seq={max_seq}")
    if not (isinstance(K_cache_i8, array) and K_cache_i8.typecode == "b" and len(K_cache_i8) == KVH * max_seq * HD):
        raise ValueError("K_cache_i8 must be array('b') of length KVH * max_seq * HD")
    if not (isinstance(V_cache_i8, array) and V_cache_i8.typecode == "b" and len(V_cache_i8) == KVH * max_seq * HD):
        raise ValueError("V_cache_i8 must be array('b') of length KVH * max_seq * HD")

    xq_ptr, _xqk = _as_f32_ptr(X_q, expected_len=M * H * HD, name="X_q")
    xk_ptr, _xkk = _as_f32_ptr(X_k, expected_len=M * KVH * HD, name="X_k")
    xv_ptr, _xvk = _as_f32_ptr(X_v, expected_len=M * KVH * HD, name="X_v")
    wq_ptr, _wqk = _as_f32_ptr(W_q, expected_len=H * HD, name="W_q")
    wk_ptr, _wkk = _as_f32_ptr(W_k, expected_len=KVH * HD, name="W_k")
    cs_ptr, _csk = _as_f32_ptr(cos_table, expected_len=M * (HD // 2), name="cos_table")
    sn_ptr, _snk = _as_f32_ptr(sin_table, expected_len=M * (HD // 2), name="sin_table")
    ks_ptr, _ksk = _as_f32_ptr(K_scales, expected_len=KVH * max_seq, name="K_scales", writable=True)
    vs_ptr, _vsk = _as_f32_ptr(V_scales, expected_len=KVH * max_seq, name="V_scales", writable=True)

    q_out = array("f", [0.0]) * (M * H * HD)
    qo_ptr = ctypes.cast(q_out.buffer_info()[0], _FLOAT_PTR)
    if return_k_fp32:
        k_out = array("f", [0.0]) * (M * KVH * HD)
        ko_ptr = ctypes.cast(k_out.buffer_info()[0], _FLOAT_PTR)
    else:
        k_out = None
        ko_ptr = ctypes.cast(0, _FLOAT_PTR)

    _i8_ptr = ctypes.POINTER(ctypes.c_int8)
    kc_ptr = ctypes.cast(K_cache_i8.buffer_info()[0], _i8_ptr)
    vc_ptr = ctypes.cast(V_cache_i8.buffer_info()[0], _i8_ptr)

    lib.ns_fused_rope_kv8_append(
        M, H, KVH, HD,
        xq_ptr, xk_ptr, xv_ptr, wq_ptr, wk_ptr, cs_ptr, sn_ptr,
        float(eps), int(cache_pos), int(max_seq),
        qo_ptr, ko_ptr, kc_ptr, ks_ptr, vc_ptr, vs_ptr,
    )
    return (q_out, k_out) if return_k_fp32 and k_out is not None else q_out


def mamba2_ssd_chunk_fp32(
    H: int,
    L: int,
    P: int,
    N: int,
    X: FloatBuffer,
    B: FloatBuffer,
    C: FloatBuffer,
    a: FloatBuffer,
    D_skip: Optional[FloatBuffer] = None,
    h_init: Optional[FloatBuffer] = None,
    return_final_state: bool = False,
) -> Union[array, tuple[array, array]]:
    """Run v57 AVX2+FMA+OpenMP Chunked State-Space Dual (SSD / Mamba-2, Q=64)."""
    if H <= 0 or L <= 0 or P <= 0 or N <= 0:
        raise ValueError(f"Invalid v57 SSD dimensions: H={H}, L={L}, P={P}, N={N}")
    x_ptr, _xk = _as_f32_ptr(X, expected_len=H * L * P, name="X")
    b_ptr, _bk = _as_f32_ptr(B, expected_len=H * L * N, name="B")
    c_ptr, _ck = _as_f32_ptr(C, expected_len=H * L * N, name="C")
    a_ptr, _ak = _as_f32_ptr(a, expected_len=H * L, name="a")
    if D_skip is not None:
        d_ptr, _dk = _as_f32_ptr(D_skip, expected_len=H, name="D_skip")
    else:
        d_ptr, _dk = ctypes.cast(0, _FLOAT_PTR), None
    if h_init is not None:
        hi_ptr, _hik = _as_f32_ptr(h_init, expected_len=H * N * P, name="h_init")
    else:
        hi_ptr, _hik = ctypes.cast(0, _FLOAT_PTR), None

    y_out = array("f", [0.0]) * (H * L * P)
    y_ptr = ctypes.cast(y_out.buffer_info()[0], _FLOAT_PTR)
    if return_final_state:
        hf_out = array("f", [0.0]) * (H * N * P)
        hf_ptr = ctypes.cast(hf_out.buffer_info()[0], _FLOAT_PTR)
    else:
        hf_out = None
        hf_ptr = ctypes.cast(0, _FLOAT_PTR)

    lib.ns_mamba2_ssd_chunk_fp32(
        H, L, P, N, x_ptr, b_ptr, c_ptr, a_ptr, d_ptr, hi_ptr, y_ptr, hf_ptr
    )
    return (y_out, hf_out) if return_final_state and hf_out is not None else y_out


def sparse24_int8_gemm(
    M: int,
    N: int,
    K: int,
    X: FloatBuffer,
    values: Union[array, bytes, bytearray, list, tuple],
    indices: Union[array, bytes, bytearray, list, tuple],
    scales: FloatBuffer,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Run v58 AVX2+FMA+OpenMP Structured 2:4 Sparse INT8 Quantized MatMul (5 bits/wt = 6.4x)."""
    if M <= 0 or N <= 0 or K <= 0 or (K % 4) != 0:
        raise ValueError(f"Invalid v58 dimensions: M={M}, N={N}, K={K} (K must be positive multiple of 4)")
    meta_bytes = ((K // 4) + 1) // 2
    x_ptr, _xk = _as_f32_ptr(X, expected_len=M * K, name="X")
    s_ptr, _sk = _as_f32_ptr(scales, expected_len=N, name="scales")

    val_arr = values if isinstance(values, array) and values.typecode == "b" else array("b", values)
    if len(val_arr) != N * (K // 2):
        raise ValueError(f"values length {len(val_arr)} != N*(K//2) ({N * (K // 2)})")
    idx_arr = indices if isinstance(indices, array) and indices.typecode == "B" else array("B", indices)
    if len(idx_arr) != N * meta_bytes:
        raise ValueError(f"indices length {len(idx_arr)} != N*meta_bytes ({N * meta_bytes})")

    v_ptr = ctypes.cast(val_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int8))
    i_ptr = ctypes.cast(idx_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint8))

    y_buf = _alloc_f32(M * N) if out is None else out
    y_ptr, _yk = _as_f32_ptr(y_buf, expected_len=M * N, name="out", writable=True)
    lib.ns_sparse24_int8_gemm(M, N, K, x_ptr, v_ptr, i_ptr, s_ptr, y_ptr)
    return y_buf


def gla_chunk_attn_fp32(
    H: int,
    L: int,
    D_k: int,
    D_v: int,
    Q: FloatBuffer,
    K: FloatBuffer,
    V: FloatBuffer,
    G: FloatBuffer,
    S_init: Optional[FloatBuffer] = None,
    return_final_state: bool = False,
) -> Union[array, tuple[array, array]]:
    """Run v59 AVX2+FMA+OpenMP Chunked Gated Linear Attention (GLA / RetNet, Q=64)."""
    if H <= 0 or L <= 0 or D_k <= 0 or D_v <= 0:
        raise ValueError(f"Invalid v59 GLA dimensions: H={H}, L={L}, D_k={D_k}, D_v={D_v}")
    q_ptr, _qk = _as_f32_ptr(Q, expected_len=H * L * D_k, name="Q")
    k_ptr, _kk = _as_f32_ptr(K, expected_len=H * L * D_k, name="K")
    v_ptr, _vk = _as_f32_ptr(V, expected_len=H * L * D_v, name="V")
    g_ptr, _gk = _as_f32_ptr(G, expected_len=H * L * D_k, name="G")
    if S_init is not None:
        si_ptr, _sik = _as_f32_ptr(S_init, expected_len=H * D_k * D_v, name="S_init")
    else:
        si_ptr, _sik = ctypes.cast(0, _FLOAT_PTR), None

    o_out = array("f", [0.0]) * (H * L * D_v)
    o_ptr = ctypes.cast(o_out.buffer_info()[0], _FLOAT_PTR)
    if return_final_state:
        sf_out = array("f", [0.0]) * (H * D_k * D_v)
        sf_ptr = ctypes.cast(sf_out.buffer_info()[0], _FLOAT_PTR)
    else:
        sf_out = None
        sf_ptr = ctypes.cast(0, _FLOAT_PTR)

    lib.ns_gla_chunk_attn_fp32(
        H, L, D_k, D_v, q_ptr, k_ptr, v_ptr, g_ptr, si_ptr, o_ptr, sf_ptr
    )
    return (o_out, sf_out) if return_final_state and sf_out is not None else o_out


def paged_kv4_decode_gqa(
    H: int,
    KVH: int,
    L_kv: int,
    HD: int,
    num_blocks: int,
    block_table: IntBuffer,
    Q: FloatBuffer,
    K_blocks_q4: Union[array, bytes, bytearray, list, tuple],
    K_scales: FloatBuffer,
    V_blocks_q4: Union[array, bytes, bytearray, list, tuple],
    V_scales: FloatBuffer,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Run v60 AVX2+FMA+OpenMP Paged INT4 Group-32 KV-Cache GQA Decode (block_size=16)."""
    if H <= 0 or KVH <= 0 or (H % KVH) != 0 or L_kv <= 0 or HD <= 0 or num_blocks <= 0:
        raise ValueError(
            f"Invalid v60 dimensions: H={H}, KVH={KVH}, L_kv={L_kv}, HD={HD}, num_blocks={num_blocks}"
        )
    block_size = 16
    num_logical = (L_kv + block_size - 1) // block_size
    ng = (HD + 31) // 32
    pb_bytes = ng * 16
    q4_total = num_blocks * KVH * block_size * pb_bytes
    sc_total = num_blocks * KVH * block_size * ng

    bt_ptr, bt_len, _btk = _as_i32_ptr(block_table, name="block_table")
    if bt_len < num_logical:
        raise ValueError(f"block_table length {bt_len} < num_logical ({num_logical})")
    q_ptr, _qk = _as_f32_ptr(Q, expected_len=H * HD, name="Q")
    ks_ptr, _ksk = _as_f32_ptr(K_scales, expected_len=sc_total, name="K_scales")
    vs_ptr, _vsk = _as_f32_ptr(V_scales, expected_len=sc_total, name="V_scales")

    kq_arr = K_blocks_q4 if isinstance(K_blocks_q4, array) and K_blocks_q4.typecode == "B" else array("B", K_blocks_q4)
    if len(kq_arr) != q4_total:
        raise ValueError(f"K_blocks_q4 length {len(kq_arr)} != expected ({q4_total})")
    vq_arr = V_blocks_q4 if isinstance(V_blocks_q4, array) and V_blocks_q4.typecode == "B" else array("B", V_blocks_q4)
    if len(vq_arr) != q4_total:
        raise ValueError(f"V_blocks_q4 length {len(vq_arr)} != expected ({q4_total})")

    _u8_ptr = ctypes.POINTER(ctypes.c_uint8)
    kq_ptr = ctypes.cast(kq_arr.buffer_info()[0], _u8_ptr)
    vq_ptr = ctypes.cast(vq_arr.buffer_info()[0], _u8_ptr)

    o_buf = _alloc_f32(H * HD) if out is None else out
    o_ptr, _ok = _as_f32_ptr(o_buf, expected_len=H * HD, name="out", writable=True)
    lib.ns_paged_kv4_decode_gqa(
        H, KVH, L_kv, HD, num_blocks, bt_ptr, q_ptr, kq_ptr, ks_ptr, vq_ptr, vs_ptr, o_ptr
    )
    return o_buf


def mla_compressed_kv(
    H: int,
    S: int,
    d_h: int,
    d_c: int,
    Q: FloatBuffer,
    C_kv: FloatBuffer,
    W_uk: FloatBuffer,
    W_uv: FloatBuffer,
    causal: bool = True,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Run v61 AVX2+FMA+OpenMP Multi-Head Latent Attention (MLA — Compressed KV Latent Cache)."""
    if H <= 0 or S <= 0 or d_h <= 0 or d_c <= 0:
        raise ValueError(f"Invalid v61 MLA dimensions: H={H}, S={S}, d_h={d_h}, d_c={d_c}")
    q_ptr, _qk = _as_f32_ptr(Q, expected_len=H * S * d_h, name="Q")
    c_ptr, _ck = _as_f32_ptr(C_kv, expected_len=S * d_c, name="C_kv")
    wuk_ptr, _wukk = _as_f32_ptr(W_uk, expected_len=H * d_h * d_c, name="W_uk")
    wuv_ptr, _wuvk = _as_f32_ptr(W_uv, expected_len=H * d_h * d_c, name="W_uv")
    o_buf = _alloc_f32(H * S * d_h) if out is None else out
    o_ptr, _ok = _as_f32_ptr(o_buf, expected_len=H * S * d_h, name="out", writable=True)
    lib.ns_kernel_mla_compressed_kv(
        H, S, d_h, d_c, 1 if causal else 0, q_ptr, c_ptr, wuk_ptr, wuv_ptr, o_ptr
    )
    return o_buf


def fp8_e4m3_gemm(
    M: int,
    N: int,
    K: int,
    X: FloatBuffer,
    W_gate_q8: Union[array, bytes, bytearray, list, tuple],
    W_gate_scales: FloatBuffer,
    W_up_q8: Optional[Union[array, bytes, bytearray, list, tuple]] = None,
    W_up_scales: Optional[FloatBuffer] = None,
    out: Optional[FloatBuffer] = None,
) -> FloatBuffer:
    """Run v62 AVX2+FMA+OpenMP OCP FP8 (E4M3fn) Block-128 Scaled GEMM or Fused SwiGLU MLP."""
    if M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Invalid v62 FP8 dimensions: M={M}, N={N}, K={K}")
    nb = (K + 127) // 128
    x_ptr, _xk = _as_f32_ptr(X, expected_len=M * K, name="X")
    sg_ptr, _sgk = _as_f32_ptr(W_gate_scales, expected_len=N * nb, name="W_gate_scales")
    wg_arr = W_gate_q8 if isinstance(W_gate_q8, array) and W_gate_q8.typecode == "B" else array("B", W_gate_q8)
    if len(wg_arr) != N * K:
        raise ValueError(f"W_gate_q8 length {len(wg_arr)} != expected ({N * K})")
    _u8_ptr = ctypes.POINTER(ctypes.c_uint8)
    wg_ptr = ctypes.cast(wg_arr.buffer_info()[0], _u8_ptr)

    if W_up_q8 is not None and W_up_scales is not None:
        su_ptr, _suk = _as_f32_ptr(W_up_scales, expected_len=N * nb, name="W_up_scales")
        wu_arr = W_up_q8 if isinstance(W_up_q8, array) and W_up_q8.typecode == "B" else array("B", W_up_q8)
        if len(wu_arr) != N * K:
            raise ValueError(f"W_up_q8 length {len(wu_arr)} != expected ({N * K})")
        wu_ptr = ctypes.cast(wu_arr.buffer_info()[0], _u8_ptr)
    else:
        wu_arr = None
        wu_ptr = ctypes.cast(0, _u8_ptr)
        su_ptr = ctypes.cast(0, _FLOAT_PTR)
        _suk = None

    y_buf = _alloc_f32(M * N) if out is None else out
    y_ptr, _yk = _as_f32_ptr(y_buf, expected_len=M * N, name="out", writable=True)
    lib.ns_kernel_fp8_e4m3_gemm(M, N, K, x_ptr, wg_ptr, sg_ptr, wu_ptr, su_ptr, y_ptr)
    return y_buf


__all__ = [
    "Q8_BLOCK_SIZE",
    "Q8_BLOCK_BYTES",
    "Q4_BLOCK_SIZE",
    "Q4_BLOCK_BYTES",
    "TERNARY_BLOCK_SIZE",
    "TERNARY_BLOCK_BYTES",
    "Q8Weights",
    "Q4Weights",
    "Ternary128Weights",
    "lib",
    "lib_path",
    "version",
    "abi_version",
    "num_threads",
    "quantize_q8_0",
    "quantize_q4_0",
    "q8_matmul_exact",
    "q8_matmul_fast",
    "q4_matmul_fast",
    "rmsnorm_swiglu",
    "rope_inplace",
    "flash_gqa_attn",
    "pack_ternary128",
    "bitnet_ternary_matmul",
    "mamba2_step_decode",
    "avx2_topk_topp_sample",
    "moe_grouped_swiglu_fp32",
    "spec_tree_attn_flash",
    "verify_spec_tree_exact",
    "flash_decode_splitk_fp32",
    "fused_rope_kv8_append",
    "mamba2_ssd_chunk_fp32",
    "sparse24_int8_gemm",
    "gla_chunk_attn_fp32",
    "paged_kv4_decode_gqa",
    "mla_compressed_kv",
    "fp8_e4m3_gemm",
]
