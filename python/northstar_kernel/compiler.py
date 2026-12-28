"""NorthStar-Kernel v5.0 — Zero-Dependency Declarative Transformer IR & Graph Fusion Compiler.

Compiles an unfused declarative Transformer block IR graph into an optimized fused
execution plan backed by real AVX2 + FMA + OpenMP kernels in `libnorthstar_kernel.so`.

Passes (deterministic, stdlib-only):
  1. `dead_code_elimination`           — prunes nodes unreachable from graph outputs
  2. `horizontal_linear_fusion`        — fuses sibling Q/K/V and Gate/Up Linear ops
  3. `vertical_epilogue_fusion`        — fuses RMSNorm+Mul+SiLU+Mul -> FusedRMSNormSwiGLU
                                         (ns_rmsnorm_swiglu) and Linear+Add -> FusedLinearResidual
  4. `hardware_lowering_and_memory_planner`
                                       — attaches v13 auto-tuner champion schedule
                                         (bk128_bn32_pf8_ch1), plans reusable activation
                                         buffers, computes exact algorithmic DRAM traffic
                                         before vs after fusion, and lowers to a live
                                         `CompiledPlan` backed by `libnorthstar_kernel.so`.
"""

from __future__ import annotations

from array import array
import ctypes
from dataclasses import dataclass, field
import json
import math
import operator
from pathlib import Path
from typing import Any, Optional, Sequence

import northstar_kernel as nk


SUPPORTED_MODES = ("fast_q4", "exact_q8")

_DEFAULT_V13_CHAMPION: dict[str, Any] = {
    "tag": "bk128_bn32_pf8_ch1",
    "config": {
        "BK_TILE": 128,
        "BN_TILE": 32,
        "PREFETCH_DIST": 8,
        "OMP_CHUNK": 1,
    },
    "train_geomean_gflops": 105.0777,
    "heldout_geomean_gflops": 108.5749,
    "heldout_speedup_vs_default": 1.404,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_autotuner_path() -> Path:
    return _repo_root() / "results" / "leaderboard_v13_autotuner.json"


def _prod(shape: Sequence[int]) -> int:
    acc = 1
    for dim in shape:
        acc *= int(dim)
    return acc


@dataclass(frozen=True)
class TensorSpec:
    """Declarative shape/dtype/layout descriptor for an IR tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "fp32"
    layout: str = "row_major"

    @property
    def numel(self) -> int:
        return _prod(self.shape)

    def nbytes_for_dtype(self, dtype: Optional[str] = None) -> int:
        dt = dtype or self.dtype
        if dt == "fp32":
            return self.numel * 4
        if dt == "q8_0":
            if len(self.shape) == 2 and (self.shape[1] % nk.Q8_BLOCK_SIZE) == 0:
                return self.shape[0] * (self.shape[1] // nk.Q8_BLOCK_SIZE) * nk.Q8_BLOCK_BYTES
            return (self.numel // nk.Q8_BLOCK_SIZE) * nk.Q8_BLOCK_BYTES
        if dt == "q4_0":
            if len(self.shape) == 2 and (self.shape[1] % nk.Q4_BLOCK_SIZE) == 0:
                return self.shape[0] * (self.shape[1] // nk.Q4_BLOCK_SIZE) * nk.Q4_BLOCK_BYTES
            return (self.numel // nk.Q4_BLOCK_SIZE) * nk.Q4_BLOCK_BYTES
        raise ValueError(f"Unsupported dtype: {dt!r}")

    @property
    def nbytes(self) -> int:
        return self.nbytes_for_dtype(self.dtype)


@dataclass
class IRNode:
    """Single declarative operator node inside an `IRGraph`."""

    name: str
    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, Any] = field(default_factory=dict)
    schedule: Optional[dict[str, Any]] = None

    def clone(self) -> "IRNode":
        return IRNode(
            name=self.name,
            op=self.op,
            inputs=tuple(self.inputs),
            outputs=tuple(self.outputs),
            attrs=dict(self.attrs),
            schedule=dict(self.schedule) if self.schedule is not None else None,
        )


class IRGraph:
    """Topologically ordered declarative computation graph."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.inputs: list[str] = []
        self.weights: dict[str, TensorSpec] = {}
        self.tensors: dict[str, TensorSpec] = {}
        self.nodes: list[IRNode] = []
        self.outputs: list[str] = []

    def add_input(self, spec: TensorSpec) -> TensorSpec:
        self.inputs.append(spec.name)
        self.tensors[spec.name] = spec
        return spec

    def add_weight(self, spec: TensorSpec) -> TensorSpec:
        self.weights[spec.name] = spec
        self.tensors[spec.name] = spec
        return spec

    def add_tensor(self, spec: TensorSpec) -> TensorSpec:
        self.tensors[spec.name] = spec
        return spec

    def add_node(self, node: IRNode) -> IRNode:
        self.nodes.append(node)
        return node

    def set_outputs(self, outputs: Sequence[str]) -> None:
        self.outputs = list(outputs)

    def clone(self) -> "IRGraph":
        g = IRGraph(self.name)
        g.inputs = list(self.inputs)
        g.weights = dict(self.weights)
        g.tensors = dict(self.tensors)
        g.nodes = [n.clone() for n in self.nodes]
        g.outputs = list(self.outputs)
        return g

    def validate(self) -> None:
        available = set(self.inputs) | set(self.weights.keys())
        produced: set[str] = set()
        for node in self.nodes:
            for inp in node.inputs:
                if inp not in available:
                    raise ValueError(
                        f"Node {node.name!r} ({node.op}) consumes undefined tensor {inp!r}"
                    )
            for out in node.outputs:
                if out in produced:
                    raise ValueError(f"Duplicate producer for tensor {out!r}")
                if out not in self.tensors:
                    raise ValueError(f"Output tensor {out!r} missing from graph.tensors")
                produced.add(out)
                available.add(out)
        for out in self.outputs:
            if out not in available:
                raise ValueError(f"Graph output {out!r} is never produced")

    def dram_traffic_breakdown(self, mode: str = "exact_q8") -> dict[str, int]:
        """Compute exact algorithmic DRAM bytes moved (reads + writes) for this graph."""
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
        w_dtype = "q4_0" if mode == "fast_q4" else "q8_0"

        activation_read_bytes = 0
        activation_write_bytes = 0
        weight_read_bytes = 0

        for node in self.nodes:
            is_quant_linear = node.op in (
                "Linear",
                "FusedQKVLinear",
                "FusedGateUpLinear",
                "FusedLinearResidual",
            )
            for inp in node.inputs:
                spec = self.tensors[inp]
                if inp in self.weights:
                    dt = w_dtype if (is_quant_linear and len(spec.shape) == 2) else spec.dtype
                    weight_read_bytes += spec.nbytes_for_dtype(dt)
                else:
                    activation_read_bytes += spec.nbytes
            for out in node.outputs:
                activation_write_bytes += self.tensors[out].nbytes

        activation_total = activation_read_bytes + activation_write_bytes
        total = activation_total + weight_read_bytes
        return {
            "activation_read_bytes": activation_read_bytes,
            "activation_write_bytes": activation_write_bytes,
            "activation_total_bytes": activation_total,
            "weight_read_bytes": weight_read_bytes,
            "total_dram_bytes": total,
        }


@dataclass
class PassRecord:
    """Structured telemetry emitted by each compiler pass."""

    pass_name: str
    nodes_before: int
    nodes_after: int
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HardwareSchedule:
    """Auto-tuned AVX2+FMA+OpenMP schedule metadata loaded from v13 leaderboard."""

    tag: str
    config: dict[str, int]
    train_geomean_gflops: float
    heldout_geomean_gflops: float
    heldout_speedup_vs_default: float
    source_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "config": dict(self.config),
            "train_geomean_gflops": self.train_geomean_gflops,
            "heldout_geomean_gflops": self.heldout_geomean_gflops,
            "heldout_speedup_vs_default": self.heldout_speedup_vs_default,
            "source_path": self.source_path,
        }


@dataclass
class MemoryPlan:
    """DRAM traffic and workspace buffer reuse analysis."""

    mode: str
    dram_before: dict[str, int]
    dram_after: dict[str, int]
    dram_bytes_saved: int
    dram_reduction_pct: float
    activation_bytes_saved: int
    activation_reduction_pct: float
    naive_workspace_bytes: int
    planned_workspace_bytes: int
    workspace_slot_count: int
    tensor_to_slot: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "dram_before": dict(self.dram_before),
            "dram_after": dict(self.dram_after),
            "dram_bytes_saved": self.dram_bytes_saved,
            "dram_reduction_pct": round(self.dram_reduction_pct, 3),
            "activation_bytes_saved": self.activation_bytes_saved,
            "activation_reduction_pct": round(self.activation_reduction_pct, 3),
            "naive_workspace_bytes": self.naive_workspace_bytes,
            "planned_workspace_bytes": self.planned_workspace_bytes,
            "workspace_slot_count": self.workspace_slot_count,
        }


def load_v13_champion_schedule(path: Optional[Path] = None) -> HardwareSchedule:
    """Load the v13 evolutionary auto-tuner winning champion schedule."""
    target = path or _default_autotuner_path()
    if target.is_file():
        data = json.loads(target.read_text(encoding="utf-8"))
        champ = data.get("winning_champion", _DEFAULT_V13_CHAMPION)
        return HardwareSchedule(
            tag=str(champ["tag"]),
            config={k: int(v) for k, v in champ["config"].items()},
            train_geomean_gflops=float(champ["train_geomean_gflops"]),
            heldout_geomean_gflops=float(champ["heldout_geomean_gflops"]),
            heldout_speedup_vs_default=float(champ["heldout_speedup_vs_default"]),
            source_path=str(target),
        )
    return HardwareSchedule(
        tag=str(_DEFAULT_V13_CHAMPION["tag"]),
        config=dict(_DEFAULT_V13_CHAMPION["config"]),
        train_geomean_gflops=float(_DEFAULT_V13_CHAMPION["train_geomean_gflops"]),
        heldout_geomean_gflops=float(_DEFAULT_V13_CHAMPION["heldout_geomean_gflops"]),
        heldout_speedup_vs_default=float(_DEFAULT_V13_CHAMPION["heldout_speedup_vs_default"]),
        source_path="builtin_v13_fallback",
    )


def _as_f32_array(buf: nk.FloatBuffer) -> array:
    if isinstance(buf, array) and buf.typecode == "f":
        return buf
    return array("f", buf)


def _transpose_nhd_to_hnd(src: array, M: int, H: int, HD: int, dst: array) -> None:
    """Transpose [M, H * HD] (NHD) -> [H, M, HD] (HND)."""
    if M == 1:
        dst[:] = src
        return
    stride_m = H * HD
    for h in range(H):
        h_off = h * HD
        dst_h_base = h * M * HD
        for m in range(M):
            s0 = m * stride_m + h_off
            d0 = dst_h_base + m * HD
            dst[d0 : d0 + HD] = src[s0 : s0 + HD]


def _transpose_hnd_to_nhd(src: array, M: int, H: int, HD: int, dst: array) -> None:
    """Transpose [H, M, HD] (HND) -> [M, H * HD] (NHD)."""
    if M == 1:
        dst[:] = src
        return
    stride_m = H * HD
    for h in range(H):
        h_off = h * HD
        src_h_base = h * M * HD
        for m in range(M):
            s0 = src_h_base + m * HD
            d0 = m * stride_m + h_off
            dst[d0 : d0 + HD] = src[s0 : s0 + HD]


def _rmsnorm_f32(M: int, D: int, x: array, w: array, out: array, eps: float) -> None:
    """Fast stdlib RMSNorm[M, D] into pre-allocated `out` array('f')."""
    inv_d = 1.0 / float(D)
    for m in range(M):
        base = m * D
        row = x[base : base + D]
        ss = sum(map(operator.mul, row, row))
        inv_rms = 1.0 / math.sqrt(ss * inv_d + eps)
        for d in range(D):
            out[base + d] = row[d] * inv_rms * w[d]


def _quantize_concat_weights(
    weight_arrays: Sequence[array],
    shapes: Sequence[tuple[int, int]],
    mode: str,
) -> nk.Q4Weights | nk.Q8Weights:
    """Quantize and vertically concatenate weight matrices [N_i, K] into [sum(N_i), K]."""
    quant_fn = nk.quantize_q4_0 if mode == "fast_q4" else nk.quantize_q8_0
    K = shapes[0][1]
    total_N = 0
    chunks: list[bytes] = []
    for w_arr, (n_i, k_i) in zip(weight_arrays, shapes):
        if k_i != K:
            raise ValueError(f"Mismatched K dimensions in fused linear: {k_i} != {K}")
        q = quant_fn(n_i, k_i, w_arr)
        chunks.append(q.as_bytes())
        total_N += n_i
    raw = b"".join(chunks)
    buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
    if mode == "fast_q4":
        return nk.Q4Weights(total_N, K, buf)
    return nk.Q8Weights(total_N, K, buf)


class CompiledPlan:
    """Executable fused execution plan backed by `libnorthstar_kernel.so`."""

    def __init__(
        self,
        original_graph: IRGraph,
        compiled_graph: IRGraph,
        mode: str,
        schedule: HardwareSchedule,
        memory_plan: MemoryPlan,
        pass_records: list[PassRecord],
        packed_weights: dict[str, Any],
        fp32_weights: dict[str, array],
        workspace_slots: list[array],
        aux_buffers: dict[str, Any],
    ) -> None:
        self.original_graph = original_graph
        self.compiled_graph = compiled_graph
        self.mode = mode
        self.schedule = schedule
        self.memory_plan = memory_plan
        self.pass_records = pass_records
        self._packed_weights = packed_weights
        self._fp32_weights = fp32_weights
        self._slots = workspace_slots
        self._aux = aux_buffers
        self._matmul_fn = nk.q4_matmul_fast if mode == "fast_q4" else nk.q8_matmul_exact

    def execute(self, inputs: dict[str, nk.FloatBuffer]) -> dict[str, array]:
        """Run the compiled fused graph live on `libnorthstar_kernel.so`."""
        env: dict[str, array] = {}
        for name in self.compiled_graph.inputs:
            if name not in inputs:
                raise KeyError(f"Missing required graph input {name!r}")
            env[name] = _as_f32_array(inputs[name])

        tensor_to_slot = self.memory_plan.tensor_to_slot
        tensors = self.compiled_graph.tensors
        matmul_fn = self._matmul_fn

        for node in self.compiled_graph.nodes:
            op = node.op
            if op == "RMSNorm":
                x = env[node.inputs[0]]
                w = self._fp32_weights[node.inputs[1]]
                out_name = node.outputs[0]
                M, D = tensors[out_name].shape
                out = self._slots[tensor_to_slot[out_name]]
                _rmsnorm_f32(M, D, x, w, out, float(node.attrs.get("eps", 1e-5)))
                env[out_name] = out

            elif op == "Linear":
                x = env[node.inputs[0]]
                w_q = self._packed_weights[node.name]
                out_name = node.outputs[0]
                M, N = tensors[out_name].shape
                K = tensors[node.inputs[0]].shape[1]
                out = self._slots[tensor_to_slot[out_name]]
                matmul_fn(M, N, K, x, w_q, out=out)
                env[out_name] = out

            elif op in ("FusedQKVLinear", "FusedGateUpLinear"):
                x = env[node.inputs[0]]
                w_q = self._packed_weights[node.name]
                M = tensors[node.inputs[0]].shape[0]
                K = int(node.attrs["in_features"])
                slices: list[int] = list(node.attrs["out_slices"])
                N_tot = int(node.attrs["total_out_features"])
                tmp = self._aux[f"{node.name}:fused_out"]
                matmul_fn(M, N_tot, K, x, w_q, out=tmp)

                out_bufs = [self._slots[tensor_to_slot[o]] for o in node.outputs]
                if M == 1:
                    off = 0
                    for o_buf, s_len in zip(out_bufs, slices):
                        o_buf[:] = tmp[off : off + s_len]
                        off += s_len
                else:
                    for m in range(M):
                        row_off = m * N_tot
                        off = row_off
                        for o_buf, s_len in zip(out_bufs, slices):
                            dst_off = m * s_len
                            o_buf[dst_off : dst_off + s_len] = tmp[off : off + s_len]
                            off += s_len
                for o_name, o_buf in zip(node.outputs, out_bufs):
                    env[o_name] = o_buf

            elif op == "RoPE":
                x = env[node.inputs[0]]
                out_name = node.outputs[0]
                M = tensors[out_name].shape[0]
                H = int(node.attrs["num_heads"])
                HD = int(node.attrs["head_dim"])
                pos_offset = int(node.attrs.get("pos_offset", 0))
                theta = float(node.attrs.get("theta", 500000.0))
                out = self._slots[tensor_to_slot[out_name]]
                if M == 1:
                    out[:] = x
                    nk.rope_inplace(M, H, HD, pos_offset, out, theta=theta)
                else:
                    hnd = self._aux[f"{node.name}:hnd"]
                    _transpose_nhd_to_hnd(x, M, H, HD, hnd)
                    nk.rope_inplace(M, H, HD, pos_offset, hnd, theta=theta)
                    _transpose_hnd_to_nhd(hnd, M, H, HD, out)
                env[out_name] = out

            elif op == "GQA_Attention":
                q = env[node.inputs[0]]
                k = env[node.inputs[1]]
                v = env[node.inputs[2]]
                out_name = node.outputs[0]
                M = tensors[out_name].shape[0]
                H = int(node.attrs["num_heads"])
                KVH = int(node.attrs["num_kv_heads"])
                HD = int(node.attrs["head_dim"])
                causal = bool(node.attrs.get("causal", True))
                out = self._slots[tensor_to_slot[out_name]]
                if M == 1:
                    nk.flash_gqa_attn(M, M, H, KVH, HD, q, k, v, out=out, causal=causal)
                else:
                    q_hnd = self._aux[f"{node.name}:q_hnd"]
                    k_hnd = self._aux[f"{node.name}:k_hnd"]
                    v_hnd = self._aux[f"{node.name}:v_hnd"]
                    o_hnd = self._aux[f"{node.name}:o_hnd"]
                    _transpose_nhd_to_hnd(q, M, H, HD, q_hnd)
                    _transpose_nhd_to_hnd(k, M, KVH, HD, k_hnd)
                    _transpose_nhd_to_hnd(v, M, KVH, HD, v_hnd)
                    nk.flash_gqa_attn(
                        M, M, H, KVH, HD, q_hnd, k_hnd, v_hnd, out=o_hnd, causal=causal
                    )
                    _transpose_hnd_to_nhd(o_hnd, M, H, HD, out)
                env[out_name] = out

            elif op == "FusedRMSNormSwiGLU":
                out_name = node.outputs[0]
                M, D = tensors[out_name].shape
                out = self._slots[tensor_to_slot[out_name]]
                eps = float(node.attrs.get("eps", 1e-5))
                if node.attrs.get("unit_norm", False):
                    gate = env[node.inputs[0]]
                    up = env[node.inputs[1]]
                    ones = self._aux[f"{node.name}:ones"]
                    w_unit = self._aux[f"{node.name}:w_unit"]
                    nk.rmsnorm_swiglu(M, D, ones, w_unit, gate, up, out=out, eps=eps)
                else:
                    x = env[node.inputs[0]]
                    w = self._fp32_weights[node.inputs[1]]
                    gate = env[node.inputs[2]]
                    up = env[node.inputs[3]]
                    nk.rmsnorm_swiglu(M, D, x, w, gate, up, out=out, eps=eps)
                env[out_name] = out

            elif op == "FusedLinearResidual":
                x = env[node.inputs[0]]
                w_q = self._packed_weights[node.name]
                res = env[node.inputs[2]]
                out_name = node.outputs[0]
                M, N = tensors[out_name].shape
                K = tensors[node.inputs[0]].shape[1]
                out = self._slots[tensor_to_slot[out_name]]
                matmul_fn(M, N, K, x, w_q, out=out)
                # Epilogue residual accumulate in-place
                total = M * N
                for i in range(total):
                    out[i] += res[i]
                env[out_name] = out

            elif op == "SiLU":
                x = env[node.inputs[0]]
                out_name = node.outputs[0]
                out = self._slots[tensor_to_slot[out_name]]
                for i, v in enumerate(x):
                    out[i] = v / (1.0 + math.exp(-v))
                env[out_name] = out

            elif op == "Mul":
                a = env[node.inputs[0]]
                b = env[node.inputs[1]]
                out_name = node.outputs[0]
                out = self._slots[tensor_to_slot[out_name]]
                for i in range(len(a)):
                    out[i] = a[i] * b[i]
                env[out_name] = out

            elif op == "Add":
                a = env[node.inputs[0]]
                b = env[node.inputs[1]]
                out_name = node.outputs[0]
                out = self._slots[tensor_to_slot[out_name]]
                for i in range(len(a)):
                    out[i] = a[i] + b[i]
                env[out_name] = out

            else:
                raise NotImplementedError(f"Unsupported lowered op: {op!r}")

        return {name: array("f", env[name]) for name in self.compiled_graph.outputs}

    def summary(self) -> dict[str, Any]:
        return {
            "graph_name": self.compiled_graph.name,
            "mode": self.mode,
            "nodes_before": len(self.original_graph.nodes),
            "nodes_after": len(self.compiled_graph.nodes),
            "node_reduction_count": len(self.original_graph.nodes) - len(self.compiled_graph.nodes),
            "node_reduction_pct": round(
                100.0
                * (len(self.original_graph.nodes) - len(self.compiled_graph.nodes))
                / max(len(self.original_graph.nodes), 1),
                2,
            ),
            "schedule": self.schedule.to_dict(),
            "memory_plan": self.memory_plan.to_dict(),
            "passes": [
                {
                    "pass_name": r.pass_name,
                    "nodes_before": r.nodes_before,
                    "nodes_after": r.nodes_after,
                    "metrics": r.metrics,
                }
                for r in self.pass_records
            ],
            "lowered_ops": [
                {
                    "name": n.name,
                    "op": n.op,
                    "c_kernel": (n.schedule or {}).get("c_kernel", "python_epilogue"),
                    "schedule_tag": (n.schedule or {}).get("schedule_tag"),
                }
                for n in self.compiled_graph.nodes
            ],
        }


class NorthStarCompiler:
    """4-pass deterministic graph fusion compiler for NorthStar-Kernel."""

    def __init__(self, autotuner_results_path: Optional[Path] = None) -> None:
        self.schedule = load_v13_champion_schedule(autotuner_results_path)

    # ------------------------------------------------------------------
    # Pass 1: Dead Code Elimination
    # ------------------------------------------------------------------
    def dead_code_elimination(self, graph: IRGraph) -> tuple[IRGraph, PassRecord]:
        g = graph.clone()
        nodes_before = len(g.nodes)

        live_tensors: set[str] = set(g.outputs)
        kept_rev: list[IRNode] = []
        removed_names: list[str] = []

        for node in reversed(g.nodes):
            if any(out in live_tensors for out in node.outputs):
                kept_rev.append(node)
                for inp in node.inputs:
                    live_tensors.add(inp)
            else:
                removed_names.append(node.name)

        g.nodes = list(reversed(kept_rev))
        # Prune unused intermediate tensors (keep inputs and live tensors)
        keep_t = live_tensors | set(g.inputs)
        g.tensors = {k: v for k, v in g.tensors.items() if k in keep_t}
        g.weights = {k: v for k, v in g.weights.items() if k in keep_t}
        g.validate()

        rec = PassRecord(
            pass_name="dead_code_elimination",
            nodes_before=nodes_before,
            nodes_after=len(g.nodes),
            metrics={
                "removed_count": len(removed_names),
                "removed_nodes": list(reversed(removed_names)),
            },
        )
        return g, rec

    # ------------------------------------------------------------------
    # Pass 2: Horizontal Linear Fusion (QKV and Gate/Up)
    # ------------------------------------------------------------------
    def horizontal_linear_fusion(self, graph: IRGraph) -> tuple[IRGraph, PassRecord]:
        g = graph.clone()
        nodes_before = len(g.nodes)

        # Group sibling Linear nodes sharing the same activation input
        groups: dict[str, list[int]] = {}
        for idx, node in enumerate(g.nodes):
            if node.op == "Linear":
                act_in = node.inputs[0]
                groups.setdefault(act_in, []).append(idx)

        fused_first_idx: dict[int, IRNode] = {}
        skip_indices: set[int] = set()
        qkv_fusions = 0
        gate_up_fusions = 0

        for act_in, idxs in groups.items():
            if len(idxs) not in (2, 3):
                continue
            siblings = [g.nodes[i] for i in idxs]
            # Verify all sibling weights share the same K dimension
            ks = [g.tensors[s.inputs[1]].shape[1] for s in siblings]
            if len(set(ks)) != 1:
                continue
            K = ks[0]
            slices = [g.tensors[s.inputs[1]].shape[0] for s in siblings]
            weight_names = [s.inputs[1] for s in siblings]
            out_names = tuple(s.outputs[0] for s in siblings)

            if len(siblings) == 3:
                op_name = "FusedQKVLinear"
                node_name = f"fused_qkv_{qkv_fusions}"
                qkv_fusions += 1
            else:
                op_name = "FusedGateUpLinear"
                node_name = f"fused_gate_up_{gate_up_fusions}"
                gate_up_fusions += 1

            fused_node = IRNode(
                name=node_name,
                op=op_name,
                inputs=(act_in, *weight_names),
                outputs=out_names,
                attrs={
                    "in_features": K,
                    "out_slices": slices,
                    "total_out_features": sum(slices),
                    "weight_names": weight_names,
                    "fused_from": [s.name for s in siblings],
                },
            )
            fused_first_idx[idxs[0]] = fused_node
            for i in idxs[1:]:
                skip_indices.add(i)

        new_nodes: list[IRNode] = []
        for idx, node in enumerate(g.nodes):
            if idx in skip_indices:
                continue
            if idx in fused_first_idx:
                new_nodes.append(fused_first_idx[idx])
            else:
                new_nodes.append(node)

        g.nodes = new_nodes
        g.validate()

        rec = PassRecord(
            pass_name="horizontal_linear_fusion",
            nodes_before=nodes_before,
            nodes_after=len(g.nodes),
            metrics={
                "fused_qkv_count": qkv_fusions,
                "fused_gate_up_count": gate_up_fusions,
                "total_horizontal_fusions": qkv_fusions + gate_up_fusions,
            },
        )
        return g, rec

    # ------------------------------------------------------------------
    # Pass 3: Vertical Epilogue Fusion
    #   - RMSNorm + Mul(Gate) + SiLU + Mul(Up) -> FusedRMSNormSwiGLU
    #   - SiLU(Gate) + Mul(Up)                 -> FusedRMSNormSwiGLU (unit_norm=True)
    #   - Linear + Add(Residual)               -> FusedLinearResidual
    # ------------------------------------------------------------------
    def vertical_epilogue_fusion(self, graph: IRGraph) -> tuple[IRGraph, PassRecord]:
        g = graph.clone()
        nodes_before = len(g.nodes)

        def _build_use_maps(nodes: list[IRNode]) -> tuple[dict[str, int], dict[str, list[int]]]:
            counts: dict[str, int] = {}
            consumers: dict[str, list[int]] = {}
            for idx, n in enumerate(nodes):
                for inp in n.inputs:
                    counts[inp] = counts.get(inp, 0) + 1
                    consumers.setdefault(inp, []).append(idx)
            for out in g.outputs:
                counts[out] = counts.get(out, 0) + 1
            return counts, consumers

        rmsnorm_swiglu_fusions = 0
        swiglu_epilogue_fusions = 0
        linear_residual_fusions = 0

        # Sub-pass 3a: RMSNorm + Mul(Gate) + SiLU + Mul(Up) -> FusedRMSNormSwiGLU
        counts, consumers = _build_use_maps(g.nodes)
        skip: set[int] = set()
        replace_at: dict[int, IRNode] = {}

        for i0, n0 in enumerate(g.nodes):
            if i0 in skip or n0.op != "RMSNorm":
                continue
            t0 = n0.outputs[0]
            if counts.get(t0, 0) != 1 or len(consumers.get(t0, [])) != 1:
                continue
            i1 = consumers[t0][0]
            n1 = g.nodes[i1]
            if i1 in skip or n1.op != "Mul":
                continue
            gate = n1.inputs[1] if n1.inputs[0] == t0 else n1.inputs[0]
            t1 = n1.outputs[0]
            if counts.get(t1, 0) != 1 or len(consumers.get(t1, [])) != 1:
                continue
            i2 = consumers[t1][0]
            n2 = g.nodes[i2]
            if i2 in skip or n2.op != "SiLU":
                continue
            t2 = n2.outputs[0]
            if counts.get(t2, 0) != 1 or len(consumers.get(t2, [])) != 1:
                continue
            i3 = consumers[t2][0]
            n3 = g.nodes[i3]
            if i3 in skip or n3.op != "Mul":
                continue
            up = n3.inputs[1] if n3.inputs[0] == t2 else n3.inputs[0]
            t3 = n3.outputs[0]

            fused = IRNode(
                name=f"fused_rmsnorm_swiglu_{rmsnorm_swiglu_fusions}",
                op="FusedRMSNormSwiGLU",
                inputs=(n0.inputs[0], n0.inputs[1], gate, up),
                outputs=(t3,),
                attrs={
                    "eps": float(n0.attrs.get("eps", 1e-5)),
                    "unit_norm": False,
                    "fused_from": [n0.name, n1.name, n2.name, n3.name],
                },
            )
            rmsnorm_swiglu_fusions += 1
            skip.update((i0, i1, i2))
            replace_at[i3] = fused

        g.nodes = [replace_at.get(i, n) for i, n in enumerate(g.nodes) if i not in skip]

        # Sub-pass 3b: SiLU(Gate) + Mul(Up) -> FusedRMSNormSwiGLU (unit_norm=True)
        counts, consumers = _build_use_maps(g.nodes)
        skip = set()
        replace_at = {}

        for i0, n0 in enumerate(g.nodes):
            if i0 in skip or n0.op != "SiLU":
                continue
            t0 = n0.outputs[0]
            if counts.get(t0, 0) != 1 or len(consumers.get(t0, [])) != 1:
                continue
            i1 = consumers[t0][0]
            n1 = g.nodes[i1]
            if i1 in skip or n1.op != "Mul":
                continue
            up = n1.inputs[1] if n1.inputs[0] == t0 else n1.inputs[0]
            t1 = n1.outputs[0]

            fused = IRNode(
                name=f"fused_swiglu_{swiglu_epilogue_fusions}",
                op="FusedRMSNormSwiGLU",
                inputs=(n0.inputs[0], up),
                outputs=(t1,),
                attrs={
                    "eps": 1e-5,
                    "unit_norm": True,
                    "fused_from": [n0.name, n1.name],
                },
            )
            swiglu_epilogue_fusions += 1
            skip.add(i0)
            replace_at[i1] = fused

        g.nodes = [replace_at.get(i, n) for i, n in enumerate(g.nodes) if i not in skip]

        # Sub-pass 3c: Linear + Add(Residual) -> FusedLinearResidual
        counts, consumers = _build_use_maps(g.nodes)
        skip = set()
        replace_at = {}

        for i0, n0 in enumerate(g.nodes):
            if i0 in skip or n0.op != "Linear":
                continue
            t0 = n0.outputs[0]
            if counts.get(t0, 0) != 1 or len(consumers.get(t0, [])) != 1:
                continue
            i1 = consumers[t0][0]
            n1 = g.nodes[i1]
            if i1 in skip or n1.op != "Add":
                continue
            res = n1.inputs[1] if n1.inputs[0] == t0 else n1.inputs[0]
            t1 = n1.outputs[0]

            fused = IRNode(
                name=f"fused_linear_residual_{linear_residual_fusions}",
                op="FusedLinearResidual",
                inputs=(n0.inputs[0], n0.inputs[1], res),
                outputs=(t1,),
                attrs={
                    **n0.attrs,
                    "fused_from": [n0.name, n1.name],
                },
            )
            linear_residual_fusions += 1
            skip.add(i0)
            replace_at[i1] = fused

        g.nodes = [replace_at.get(i, n) for i, n in enumerate(g.nodes) if i not in skip]

        # Prune eliminated intermediate tensors from g.tensors
        live_t = set(g.inputs) | set(g.weights.keys()) | set(g.outputs)
        for n in g.nodes:
            live_t.update(n.inputs)
            live_t.update(n.outputs)
        g.tensors = {k: v for k, v in g.tensors.items() if k in live_t}
        g.validate()

        rec = PassRecord(
            pass_name="vertical_epilogue_fusion",
            nodes_before=nodes_before,
            nodes_after=len(g.nodes),
            metrics={
                "fused_rmsnorm_swiglu_count": rmsnorm_swiglu_fusions,
                "fused_swiglu_epilogue_count": swiglu_epilogue_fusions,
                "fused_linear_residual_count": linear_residual_fusions,
                "total_vertical_fusions": (
                    rmsnorm_swiglu_fusions + swiglu_epilogue_fusions + linear_residual_fusions
                ),
            },
        )
        return g, rec

    # ------------------------------------------------------------------
    # Pass 4: Hardware Lowering & Memory Planner
    # ------------------------------------------------------------------
    def hardware_lowering_and_memory_planner(
        self,
        original_graph: IRGraph,
        graph: IRGraph,
        mode: str = "fast_q4",
        weights: Optional[dict[str, nk.FloatBuffer]] = None,
        prior_records: Optional[list[PassRecord]] = None,
    ) -> tuple[CompiledPlan, PassRecord]:
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")

        g = graph.clone()
        nodes_before = len(g.nodes)
        matmul_c_symbol = "ns_q4_matmul_fast" if mode == "fast_q4" else "ns_q8_matmul_exact"
        quant_fn = nk.quantize_q4_0 if mode == "fast_q4" else nk.quantize_q8_0

        # 1. Attach hardware schedule & C ABI lowering metadata to every node
        for node in g.nodes:
            if node.op in ("Linear", "FusedQKVLinear", "FusedGateUpLinear", "FusedLinearResidual"):
                node.schedule = {
                    "c_kernel": matmul_c_symbol,
                    "mode": mode,
                    "schedule_tag": self.schedule.tag,
                    "tile_config": dict(self.schedule.config),
                    "threads": nk.num_threads(),
                }
            elif node.op == "FusedRMSNormSwiGLU":
                node.schedule = {
                    "c_kernel": "ns_rmsnorm_swiglu",
                    "mode": "fp32_avx2_fma",
                    "schedule_tag": self.schedule.tag,
                    "threads": nk.num_threads(),
                }
            elif node.op == "RoPE":
                node.schedule = {
                    "c_kernel": "ns_rope_inplace",
                    "mode": "fp32_avx2_fma",
                    "schedule_tag": self.schedule.tag,
                    "threads": nk.num_threads(),
                }
            elif node.op == "GQA_Attention":
                node.schedule = {
                    "c_kernel": "ns_flash_gqa_attn",
                    "mode": "fp32_online_softmax_avx2",
                    "schedule_tag": self.schedule.tag,
                    "threads": nk.num_threads(),
                }
            else:
                node.schedule = {
                    "c_kernel": "stdlib_f32",
                    "mode": "fp32",
                    "schedule_tag": self.schedule.tag,
                    "threads": 1,
                }

        # 2. Liveness-based activation workspace memory planner (exact buffer reuse)
        last_use: dict[str, int] = {}
        for idx, node in enumerate(g.nodes):
            for inp in node.inputs:
                if inp not in g.weights and inp not in g.inputs:
                    last_use[inp] = idx
        for out in g.outputs:
            last_use[out] = len(g.nodes)

        slot_sizes: list[int] = []
        free_slots_by_size: dict[int, list[int]] = {}
        tensor_to_slot: dict[str, int] = {}
        active_tensors: dict[str, int] = {}
        naive_workspace_bytes = 0

        for idx, node in enumerate(g.nodes):
            # Allocate slots for outputs first (cannot alias inputs of the same op)
            for out in node.outputs:
                numel = g.tensors[out].numel
                naive_workspace_bytes += g.tensors[out].nbytes
                bucket = free_slots_by_size.get(numel)
                if bucket:
                    slot_id = bucket.pop()
                else:
                    slot_id = len(slot_sizes)
                    slot_sizes.append(numel)
                tensor_to_slot[out] = slot_id
                active_tensors[out] = slot_id

            # Release input tensors whose last use was this node
            for inp in node.inputs:
                if inp in active_tensors and last_use.get(inp, -1) <= idx:
                    slot_id = active_tensors.pop(inp)
                    free_slots_by_size.setdefault(slot_sizes[slot_id], []).append(slot_id)

        workspace_slots = [array("f", [0.0]) * sz for sz in slot_sizes]
        planned_workspace_bytes = sum(sz * 4 for sz in slot_sizes)

        # 3. Compute exact algorithmic DRAM traffic before vs after fusion
        dram_before = original_graph.dram_traffic_breakdown(mode=mode)
        dram_after = g.dram_traffic_breakdown(mode=mode)
        dram_saved = dram_before["total_dram_bytes"] - dram_after["total_dram_bytes"]
        dram_pct = (
            100.0 * dram_saved / dram_before["total_dram_bytes"]
            if dram_before["total_dram_bytes"] > 0
            else 0.0
        )
        act_saved = (
            dram_before["activation_total_bytes"] - dram_after["activation_total_bytes"]
        )
        act_pct = (
            100.0 * act_saved / dram_before["activation_total_bytes"]
            if dram_before["activation_total_bytes"] > 0
            else 0.0
        )

        memory_plan = MemoryPlan(
            mode=mode,
            dram_before=dram_before,
            dram_after=dram_after,
            dram_bytes_saved=dram_saved,
            dram_reduction_pct=dram_pct,
            activation_bytes_saved=act_saved,
            activation_reduction_pct=act_pct,
            naive_workspace_bytes=naive_workspace_bytes,
            planned_workspace_bytes=planned_workspace_bytes,
            workspace_slot_count=len(workspace_slots),
            tensor_to_slot=tensor_to_slot,
        )

        # 4. Pack & quantize weights and pre-allocate node scratch buffers
        packed_weights: dict[str, Any] = {}
        fp32_weights: dict[str, array] = {}
        aux_buffers: dict[str, Any] = {}

        if weights is not None:
            for w_name, w_spec in g.weights.items():
                if w_name not in weights:
                    raise KeyError(f"Missing weight tensor {w_name!r}")
                w_arr = _as_f32_array(weights[w_name])
                if len(w_arr) != w_spec.numel:
                    raise ValueError(
                        f"Weight {w_name!r} has length {len(w_arr)}, expected {w_spec.numel}"
                    )
                fp32_weights[w_name] = w_arr

            for node in g.nodes:
                if node.op in ("Linear", "FusedLinearResidual"):
                    w_name = node.inputs[1]
                    N, K = g.tensors[w_name].shape
                    packed_weights[node.name] = quant_fn(N, K, fp32_weights[w_name])
                elif node.op in ("FusedQKVLinear", "FusedGateUpLinear"):
                    w_names: list[str] = list(node.attrs["weight_names"])
                    w_arrs = [fp32_weights[wn] for wn in w_names]
                    w_shapes = [
                        (int(g.tensors[wn].shape[0]), int(g.tensors[wn].shape[1]))
                        for wn in w_names
                    ]
                    packed_weights[node.name] = _quantize_concat_weights(w_arrs, w_shapes, mode)
                    M = g.tensors[node.inputs[0]].shape[0]
                    N_tot = int(node.attrs["total_out_features"])
                    aux_buffers[f"{node.name}:fused_out"] = array("f", [0.0]) * (M * N_tot)
                elif node.op == "RoPE":
                    M = g.tensors[node.outputs[0]].shape[0]
                    if M > 1:
                        H = int(node.attrs["num_heads"])
                        HD = int(node.attrs["head_dim"])
                        aux_buffers[f"{node.name}:hnd"] = array("f", [0.0]) * (M * H * HD)
                elif node.op == "GQA_Attention":
                    M = g.tensors[node.outputs[0]].shape[0]
                    if M > 1:
                        H = int(node.attrs["num_heads"])
                        KVH = int(node.attrs["num_kv_heads"])
                        HD = int(node.attrs["head_dim"])
                        aux_buffers[f"{node.name}:q_hnd"] = array("f", [0.0]) * (H * M * HD)
                        aux_buffers[f"{node.name}:k_hnd"] = array("f", [0.0]) * (KVH * M * HD)
                        aux_buffers[f"{node.name}:v_hnd"] = array("f", [0.0]) * (KVH * M * HD)
                        aux_buffers[f"{node.name}:o_hnd"] = array("f", [0.0]) * (H * M * HD)
                elif node.op == "FusedRMSNormSwiGLU" and node.attrs.get("unit_norm", False):
                    M, D = g.tensors[node.outputs[0]].shape
                    eps = float(node.attrs.get("eps", 1e-5))
                    aux_buffers[f"{node.name}:ones"] = array("f", [1.0]) * (M * D)
                    aux_buffers[f"{node.name}:w_unit"] = array(
                        "f", [math.sqrt(1.0 + eps)]
                    ) * D

        rec = PassRecord(
            pass_name="hardware_lowering_and_memory_planner",
            nodes_before=nodes_before,
            nodes_after=len(g.nodes),
            metrics={
                "mode": mode,
                "champion_schedule_tag": self.schedule.tag,
                "dram_bytes_saved": dram_saved,
                "dram_reduction_pct": round(dram_pct, 3),
                "activation_bytes_saved": act_saved,
                "activation_reduction_pct": round(act_pct, 3),
                "workspace_slot_count": len(workspace_slots),
                "planned_workspace_bytes": planned_workspace_bytes,
                "naive_workspace_bytes": naive_workspace_bytes,
            },
        )
        all_records = list(prior_records or []) + [rec]
        plan = CompiledPlan(
            original_graph=original_graph.clone(),
            compiled_graph=g,
            mode=mode,
            schedule=self.schedule,
            memory_plan=memory_plan,
            pass_records=all_records,
            packed_weights=packed_weights,
            fp32_weights=fp32_weights,
            workspace_slots=workspace_slots,
            aux_buffers=aux_buffers,
        )
        return plan, rec

    def compile(
        self,
        graph: IRGraph,
        mode: str = "fast_q4",
        weights: Optional[dict[str, nk.FloatBuffer]] = None,
    ) -> CompiledPlan:
        """Run all 4 deterministic compiler passes and return an executable `CompiledPlan`."""
        graph.validate()
        g1, r1 = self.dead_code_elimination(graph)
        g2, r2 = self.horizontal_linear_fusion(g1)
        g3, r3 = self.vertical_epilogue_fusion(g2)
        plan, _r4 = self.hardware_lowering_and_memory_planner(
            original_graph=graph,
            graph=g3,
            mode=mode,
            weights=weights,
            prior_records=[r1, r2, r3],
        )
        return plan


# ======================================================================
# Declarative Graph Builders
# ======================================================================


def build_transformer_block_ir(
    M: int,
    D: int,
    FFN: int,
    H: int,
    KVH: int,
    HD: int,
    include_dead_node: bool = True,
    eps: float = 1e-5,
    theta: float = 500000.0,
    pos_offset: int = 0,
    causal: bool = True,
    name: str = "transformer_block",
) -> IRGraph:
    """Build an unfused Llama-style Transformer block IR graph."""
    if H * HD != D:
        raise ValueError(f"Expected H * HD == D, got {H} * {HD} != {D}")
    if (H % KVH) != 0:
        raise ValueError(f"Expected H % KVH == 0, got H={H}, KVH={KVH}")
    kv_dim = KVH * HD

    g = IRGraph(name=name)
    g.add_input(TensorSpec("x", (M, D)))

    # Weights
    g.add_weight(TensorSpec("w_attn_norm", (D,)))
    g.add_weight(TensorSpec("w_q", (D, D)))
    g.add_weight(TensorSpec("w_k", (kv_dim, D)))
    g.add_weight(TensorSpec("w_v", (kv_dim, D)))
    g.add_weight(TensorSpec("w_o", (D, D)))
    g.add_weight(TensorSpec("w_ffn_norm", (D,)))
    g.add_weight(TensorSpec("w_gate", (FFN, D)))
    g.add_weight(TensorSpec("w_up", (FFN, D)))
    g.add_weight(TensorSpec("w_down", (D, FFN)))

    # Intermediate & output tensors
    g.add_tensor(TensorSpec("h_norm1", (M, D)))
    if include_dead_node:
        g.add_tensor(TensorSpec("dead_aux_out", (M, D)))
    g.add_tensor(TensorSpec("q_lin", (M, D)))
    g.add_tensor(TensorSpec("k_lin", (M, kv_dim)))
    g.add_tensor(TensorSpec("v_lin", (M, kv_dim)))
    g.add_tensor(TensorSpec("q_rope", (M, D)))
    g.add_tensor(TensorSpec("k_rope", (M, kv_dim)))
    g.add_tensor(TensorSpec("attn_out", (M, D)))
    g.add_tensor(TensorSpec("o_lin", (M, D)))
    g.add_tensor(TensorSpec("h_mid", (M, D)))
    g.add_tensor(TensorSpec("h_norm2", (M, D)))
    g.add_tensor(TensorSpec("gate_lin", (M, FFN)))
    g.add_tensor(TensorSpec("up_lin", (M, FFN)))
    g.add_tensor(TensorSpec("gate_act", (M, FFN)))
    g.add_tensor(TensorSpec("ffn_act", (M, FFN)))
    g.add_tensor(TensorSpec("down_lin", (M, D)))
    g.add_tensor(TensorSpec("y", (M, D)))

    # Attention block
    g.add_node(IRNode("attn_norm", "RMSNorm", ("x", "w_attn_norm"), ("h_norm1",), {"eps": eps}))
    if include_dead_node:
        g.add_node(IRNode("dead_aux_silu", "SiLU", ("h_norm1",), ("dead_aux_out",), {}))
    g.add_node(IRNode("q_proj", "Linear", ("h_norm1", "w_q"), ("q_lin",), {"in_features": D, "out_features": D}))
    g.add_node(IRNode("k_proj", "Linear", ("h_norm1", "w_k"), ("k_lin",), {"in_features": D, "out_features": kv_dim}))
    g.add_node(IRNode("v_proj", "Linear", ("h_norm1", "w_v"), ("v_lin",), {"in_features": D, "out_features": kv_dim}))
    g.add_node(
        IRNode(
            "rope_q",
            "RoPE",
            ("q_lin",),
            ("q_rope",),
            {"num_heads": H, "head_dim": HD, "pos_offset": pos_offset, "theta": theta},
        )
    )
    g.add_node(
        IRNode(
            "rope_k",
            "RoPE",
            ("k_lin",),
            ("k_rope",),
            {"num_heads": KVH, "head_dim": HD, "pos_offset": pos_offset, "theta": theta},
        )
    )
    g.add_node(
        IRNode(
            "gqa_attn",
            "GQA_Attention",
            ("q_rope", "k_rope", "v_lin"),
            ("attn_out",),
            {"num_heads": H, "num_kv_heads": KVH, "head_dim": HD, "causal": causal},
        )
    )
    g.add_node(IRNode("o_proj", "Linear", ("attn_out", "w_o"), ("o_lin",), {"in_features": D, "out_features": D}))
    g.add_node(IRNode("attn_res", "Add", ("x", "o_lin"), ("h_mid",), {}))

    # FFN block
    g.add_node(IRNode("ffn_norm", "RMSNorm", ("h_mid", "w_ffn_norm"), ("h_norm2",), {"eps": eps}))
    g.add_node(IRNode("gate_proj", "Linear", ("h_norm2", "w_gate"), ("gate_lin",), {"in_features": D, "out_features": FFN}))
    g.add_node(IRNode("up_proj", "Linear", ("h_norm2", "w_up"), ("up_lin",), {"in_features": D, "out_features": FFN}))
    g.add_node(IRNode("ffn_silu", "SiLU", ("gate_lin",), ("gate_act",), {}))
    g.add_node(IRNode("ffn_mul", "Mul", ("gate_act", "up_lin"), ("ffn_act",), {}))
    g.add_node(IRNode("down_proj", "Linear", ("ffn_act", "w_down"), ("down_lin",), {"in_features": FFN, "out_features": D}))
    g.add_node(IRNode("ffn_res", "Add", ("h_mid", "down_lin"), ("y",), {}))

    g.set_outputs(["y"])
    g.validate()
    return g


def build_rmsnorm_swiglu_ir(
    M: int,
    D: int,
    eps: float = 1e-5,
    include_dead_node: bool = True,
    name: str = "rmsnorm_swiglu_subgraph",
) -> IRGraph:
    """Build an unfused RMSNorm + Mul(Gate) + SiLU + Mul(Up) IR subgraph."""
    g = IRGraph(name=name)
    g.add_input(TensorSpec("x", (M, D)))
    g.add_input(TensorSpec("gate", (M, D)))
    g.add_input(TensorSpec("up", (M, D)))
    g.add_weight(TensorSpec("w_norm", (D,)))

    g.add_tensor(TensorSpec("x_norm", (M, D)))
    if include_dead_node:
        g.add_tensor(TensorSpec("dead_branch", (M, D)))
    g.add_tensor(TensorSpec("gated", (M, D)))
    g.add_tensor(TensorSpec("act", (M, D)))
    g.add_tensor(TensorSpec("out", (M, D)))

    g.add_node(IRNode("norm", "RMSNorm", ("x", "w_norm"), ("x_norm",), {"eps": eps}))
    if include_dead_node:
        g.add_node(IRNode("dead_silu", "SiLU", ("x_norm",), ("dead_branch",), {}))
    g.add_node(IRNode("mul_gate", "Mul", ("x_norm", "gate"), ("gated",), {}))
    g.add_node(IRNode("silu", "SiLU", ("gated",), ("act",), {}))
    g.add_node(IRNode("mul_up", "Mul", ("act", "up"), ("out",), {}))

    g.set_outputs(["out"])
    g.validate()
    return g


# ======================================================================
# Unfused Reference & Unfused-Kernel Baseline Executors
# ======================================================================


def execute_unfused_reference(
    graph: IRGraph,
    inputs: dict[str, nk.FloatBuffer],
    weights: dict[str, nk.FloatBuffer],
) -> dict[str, array]:
    """Execute an unfused IRGraph op-by-op in pure Python (FP64 accumulation)."""
    env: dict[str, list[float]] = {}
    for name in graph.inputs:
        env[name] = [float(v) for v in inputs[name]]
    w_env: dict[str, list[float]] = {
        name: [float(v) for v in weights[name]] for name in graph.weights
    }

    for node in graph.nodes:
        op = node.op
        if op == "RMSNorm":
            x = env[node.inputs[0]]
            w = w_env[node.inputs[1]]
            M, D = graph.tensors[node.outputs[0]].shape
            eps = float(node.attrs.get("eps", 1e-5))
            out = [0.0] * (M * D)
            inv_d = 1.0 / float(D)
            for m in range(M):
                base = m * D
                row = x[base : base + D]
                ss = sum(map(operator.mul, row, row))
                inv_rms = 1.0 / math.sqrt(ss * inv_d + eps)
                for d in range(D):
                    out[base + d] = row[d] * inv_rms * w[d]
            env[node.outputs[0]] = out

        elif op == "Linear":
            x = env[node.inputs[0]]
            w = w_env[node.inputs[1]]
            M, N = graph.tensors[node.outputs[0]].shape
            K = graph.tensors[node.inputs[0]].shape[1]
            out = [0.0] * (M * N)
            w_rows = [w[n * K : (n + 1) * K] for n in range(N)]
            for m in range(M):
                x_row = x[m * K : (m + 1) * K]
                out_base = m * N
                for n in range(N):
                    out[out_base + n] = sum(map(operator.mul, x_row, w_rows[n]))
            env[node.outputs[0]] = out

        elif op == "RoPE":
            x = env[node.inputs[0]]
            M = graph.tensors[node.outputs[0]].shape[0]
            H = int(node.attrs["num_heads"])
            HD = int(node.attrs["head_dim"])
            pos_offset = int(node.attrs.get("pos_offset", 0))
            theta = float(node.attrs.get("theta", 500000.0))
            half = HD // 2
            inv_freq = [1.0 / (theta ** (2.0 * i / float(HD))) for i in range(half)]
            out = list(x)
            stride_m = H * HD
            for m in range(M):
                pos = float(pos_offset + m)
                cos_t = [math.cos(pos * f) for f in inv_freq]
                sin_t = [math.sin(pos * f) for f in inv_freq]
                for h in range(H):
                    base = m * stride_m + h * HD
                    for i in range(half):
                        x0 = out[base + i]
                        x1 = out[base + i + half]
                        out[base + i] = x0 * cos_t[i] - x1 * sin_t[i]
                        out[base + i + half] = x0 * sin_t[i] + x1 * cos_t[i]
            env[node.outputs[0]] = out

        elif op == "GQA_Attention":
            q = env[node.inputs[0]]
            k = env[node.inputs[1]]
            v = env[node.inputs[2]]
            M = graph.tensors[node.outputs[0]].shape[0]
            H = int(node.attrs["num_heads"])
            KVH = int(node.attrs["num_kv_heads"])
            HD = int(node.attrs["head_dim"])
            causal = bool(node.attrs.get("causal", True))
            group = H // KVH
            scale = 1.0 / math.sqrt(float(HD))
            out = [0.0] * (M * H * HD)
            q_stride = H * HD
            kv_stride = KVH * HD
            for h in range(H):
                kv_h = h // group
                for qi in range(M):
                    q_base = qi * q_stride + h * HD
                    q_vec = q[q_base : q_base + HD]
                    max_k = qi if causal else (M - 1)
                    scores = []
                    max_s = -math.inf
                    for ki in range(max_k + 1):
                        k_base = ki * kv_stride + kv_h * HD
                        s = sum(map(operator.mul, q_vec, k[k_base : k_base + HD])) * scale
                        scores.append(s)
                        if s > max_s:
                            max_s = s
                    exps = [math.exp(s - max_s) for s in scores]
                    inv_sum = 1.0 / sum(exps)
                    o_base = q_base
                    for d in range(HD):
                        acc = 0.0
                        for ki in range(max_k + 1):
                            v_base = ki * kv_stride + kv_h * HD
                            acc += (exps[ki] * inv_sum) * v[v_base + d]
                        out[o_base + d] = acc
            env[node.outputs[0]] = out

        elif op == "SiLU":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = [v / (1.0 + math.exp(-v)) for v in x]

        elif op == "Mul":
            a = env[node.inputs[0]]
            b = env[node.inputs[1]]
            env[node.outputs[0]] = [x * y for x, y in zip(a, b)]

        elif op == "Add":
            a = env[node.inputs[0]]
            b = env[node.inputs[1]]
            env[node.outputs[0]] = [x + y for x, y in zip(a, b)]

        else:
            raise NotImplementedError(f"Unsupported reference op: {op!r}")

    return {name: array("f", env[name]) for name in graph.outputs}


def prepare_unfused_kernel_runner(
    graph: IRGraph,
    weights: dict[str, nk.FloatBuffer],
    mode: str = "exact_q8",
):
    """Build an unfused op-by-op runner using `libnorthstar_kernel.so` (no graph fusion)."""
    quant_fn = nk.quantize_q4_0 if mode == "fast_q4" else nk.quantize_q8_0
    matmul_fn = nk.q4_matmul_fast if mode == "fast_q4" else nk.q8_matmul_exact
    fp32_w = {k: _as_f32_array(weights[k]) for k in graph.weights}
    quant_w: dict[str, Any] = {}
    for node in graph.nodes:
        if node.op == "Linear":
            wn = node.inputs[1]
            N, K = graph.tensors[wn].shape
            quant_w[node.name] = quant_fn(N, K, fp32_w[wn])

    def _run(inputs: dict[str, nk.FloatBuffer]) -> dict[str, array]:
        env: dict[str, array] = {k: _as_f32_array(inputs[k]) for k in graph.inputs}
        for node in graph.nodes:
            op = node.op
            out_name = node.outputs[0]
            if op == "RMSNorm":
                M, D = graph.tensors[out_name].shape
                out = array("f", [0.0]) * (M * D)
                _rmsnorm_f32(
                    M, D, env[node.inputs[0]], fp32_w[node.inputs[1]], out, float(node.attrs.get("eps", 1e-5))
                )
                env[out_name] = out
            elif op == "Linear":
                M, N = graph.tensors[out_name].shape
                K = graph.tensors[node.inputs[0]].shape[1]
                env[out_name] = matmul_fn(M, N, K, env[node.inputs[0]], quant_w[node.name])
            elif op == "RoPE":
                M = graph.tensors[out_name].shape[0]
                H = int(node.attrs["num_heads"])
                HD = int(node.attrs["head_dim"])
                x = env[node.inputs[0]]
                if M == 1:
                    out = array("f", x)
                    nk.rope_inplace(M, H, HD, int(node.attrs.get("pos_offset", 0)), out, float(node.attrs.get("theta", 500000.0)))
                else:
                    hnd = array("f", [0.0]) * (M * H * HD)
                    out = array("f", [0.0]) * (M * H * HD)
                    _transpose_nhd_to_hnd(x, M, H, HD, hnd)
                    nk.rope_inplace(M, H, HD, int(node.attrs.get("pos_offset", 0)), hnd, float(node.attrs.get("theta", 500000.0)))
                    _transpose_hnd_to_nhd(hnd, M, H, HD, out)
                env[out_name] = out
            elif op == "GQA_Attention":
                M = graph.tensors[out_name].shape[0]
                H = int(node.attrs["num_heads"])
                KVH = int(node.attrs["num_kv_heads"])
                HD = int(node.attrs["head_dim"])
                causal = bool(node.attrs.get("causal", True))
                q, k, v = env[node.inputs[0]], env[node.inputs[1]], env[node.inputs[2]]
                if M == 1:
                    env[out_name] = nk.flash_gqa_attn(M, M, H, KVH, HD, q, k, v, causal=causal)
                else:
                    q_hnd = array("f", [0.0]) * (H * M * HD)
                    k_hnd = array("f", [0.0]) * (KVH * M * HD)
                    v_hnd = array("f", [0.0]) * (KVH * M * HD)
                    o_hnd = array("f", [0.0]) * (H * M * HD)
                    out = array("f", [0.0]) * (M * H * HD)
                    _transpose_nhd_to_hnd(q, M, H, HD, q_hnd)
                    _transpose_nhd_to_hnd(k, M, KVH, HD, k_hnd)
                    _transpose_nhd_to_hnd(v, M, KVH, HD, v_hnd)
                    nk.flash_gqa_attn(M, M, H, KVH, HD, q_hnd, k_hnd, v_hnd, out=o_hnd, causal=causal)
                    _transpose_hnd_to_nhd(o_hnd, M, H, HD, out)
                    env[out_name] = out
            elif op == "SiLU":
                x = env[node.inputs[0]]
                env[out_name] = array("f", (v / (1.0 + math.exp(-v)) for v in x))
            elif op == "Mul":
                env[out_name] = array("f", map(operator.mul, env[node.inputs[0]], env[node.inputs[1]]))
            elif op == "Add":
                env[out_name] = array("f", map(operator.add, env[node.inputs[0]], env[node.inputs[1]]))
            else:
                raise NotImplementedError(f"Unsupported op in unfused runner: {op!r}")
        return {name: env[name] for name in graph.outputs}

    return _run


__all__ = [
    "SUPPORTED_MODES",
    "TensorSpec",
    "IRNode",
    "IRGraph",
    "PassRecord",
    "HardwareSchedule",
    "MemoryPlan",
    "CompiledPlan",
    "NorthStarCompiler",
    "load_v13_champion_schedule",
    "build_transformer_block_ir",
    "build_rmsnorm_swiglu_ir",
    "execute_unfused_reference",
    "prepare_unfused_kernel_runner",
]
