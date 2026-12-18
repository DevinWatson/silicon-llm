"""Filling the 256 GiB Combined UMA of 2x Mac Studio M5 Max over live 3x TB5 RDMA (TP=2).

Pushes the 2-node cluster from the v3.0.0 ceiling (Qwen3-235B-A22B-4bit, ~126 GiB = 49% of 256 GiB)
to ~75-85% of combined Unified Memory, measuring REAL Metal/OS memory (never estimated):

  Workload A - Real-weight co-residency + sovereign KV fleet (real checkpoints, mlx_lm TP=2 sharding):
      Qwen3-235B-A22B-4bit (TP=2) + Llama-3.3-70B-Instruct-4bit (TP=2) resident at the same time,
      each with a B=16 x 4K-token real-text KV fleet (real chunked prefill), batched greedy decode,
      and interleaved co-serving of both models.
  Workload B - Exact-dimension frontier models instantiated in Metal memory with random quantized codes:
      * Llama-3.1-405B (126L, H=16384, I=53248, GQA 128/8) 4-bit (g128)  -> ~201 GiB weights
      * SiliconNativeLM-671B-CoarseMoE (61L, H=7168, 32 coarse experts Top-1 + dense shared expert,
        671.9B total / 36.9B active) native 2-bit g64 (= 2.5 bits/weight incl. bf16 scale+bias) -> ~196 GiB
      Decode sweeps at L=1, L=13 (MTP-12 verify), B=16 and B=32 with real all_sum over 3x TB5 RDMA.

Telemetry per rank: mx.get_active_memory / mx.get_peak_memory / cache, process RSS, vm_stat
(wired / compressor / swapins / swapouts / pageouts), sysctl vm.swapusage, libIOReport GPU watts.
Per-node wired limit is clamped to <= 108 GiB and every allocation plan is pre-checked (<= 106 GiB).

Usage:
  python benchmark_uma_256gb.py --suite all|real|synthetic   (launches 2-node runs via mlx.launch)
  python benchmark_uma_256gb.py --plan                        (pure accounting, no hardware)
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "uma_256gb_frontier_report.json"
DATA_DIR = ROOT / "data"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
TELEMETRY_DYLIB = ROOT / "native" / "libioreport_telemetry.dylib"

GIB = 1024 ** 3
MIB = 1024 ** 2
NODE_UMA_GIB = 128.0
CLUSTER_UMA_GIB = 256.0
PER_NODE_WIRED_CAP_GIB = 108.0      # hard cap requested by the cluster mutex protocol
PER_NODE_PLAN_CAP_GIB = 106.0       # allocation plans must stay below this (2 GiB headroom)
CLUSTER_NAX_TFLOPS = 121.84
SWAP_THRASH_PAGES = 4096            # >64 MiB of swapouts during a phase counts as thrashing


# =============================================================================
# 1. Memory telemetry helpers (pure parsers + live samplers)
# =============================================================================
_VM_KEYS = {
    "Pages free": "free",
    "Pages active": "active",
    "Pages inactive": "inactive",
    "Pages speculative": "speculative",
    "Pages wired down": "wired",
    "Pages purgeable": "purgeable",
    "Pages occupied by compressor": "compressor",
    "Pageins": "pageins",
    "Pageouts": "pageouts",
    "Swapins": "swapins",
    "Swapouts": "swapouts",
}


def parse_vm_stat(text: str) -> dict[str, int]:
    """Parse macOS `vm_stat` output into page counters (+ `page_size` in bytes)."""
    out: dict[str, int] = {"page_size": 16384}
    m = re.search(r"page size of (\d+) bytes", text)
    if m:
        out["page_size"] = int(m.group(1))
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().strip('"')
        if k in _VM_KEYS:
            try:
                out[_VM_KEYS[k]] = int(v.strip().rstrip("."))
            except ValueError:
                pass
    return out


def parse_swapusage(text: str) -> dict[str, float]:
    """Parse `sysctl vm.swapusage` (e.g. 'total = 2048.00M  used = 1.50M  free = ...') into MiB."""
    out: dict[str, float] = {}
    for key in ("total", "used", "free"):
        m = re.search(rf"{key}\s*=\s*([\d.]+)([KMG])", text)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            out[f"{key}_mib"] = val / 1024.0 if unit == "K" else (val * 1024.0 if unit == "G" else val)
    return out


def _run_text(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def read_vm_stat() -> dict[str, int]:
    return parse_vm_stat(_run_text(["vm_stat"]))


def read_swapusage() -> dict[str, float]:
    return parse_swapusage(_run_text(["sysctl", "vm.swapusage"]))


def available_gib(vm: dict[str, int]) -> float:
    """Reclaimable + free memory (free + inactive + speculative + purgeable)."""
    ps = vm.get("page_size", 16384)
    pages = sum(vm.get(k, 0) for k in ("free", "inactive", "speculative", "purgeable"))
    return pages * ps / GIB


def sample_memory(label: str = "") -> dict[str, Any]:
    """Snapshot MLX/Metal + OS memory state of this process/node."""
    import mlx.core as mx

    try:
        import psutil
        rss = psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        rss = 0
    vm = read_vm_stat()
    sw = read_swapusage()
    ps = vm.get("page_size", 16384)
    return {
        "label": label,
        "t": round(time.time(), 3),
        "mlx_active_gib": round(mx.get_active_memory() / GIB, 3),
        "mlx_peak_gib": round(mx.get_peak_memory() / GIB, 3),
        "mlx_cache_gib": round(mx.get_cache_memory() / GIB, 3),
        "rss_gib": round(rss / GIB, 3),
        "os_wired_gib": round(vm.get("wired", 0) * ps / GIB, 3),
        "os_compressor_gib": round(vm.get("compressor", 0) * ps / GIB, 3),
        "os_available_gib": round(available_gib(vm), 3),
        "swap_used_mib": round(sw.get("used_mib", 0.0), 2),
        "swapins": int(vm.get("swapins", 0)),
        "swapouts": int(vm.get("swapouts", 0)),
        "pageouts": int(vm.get("pageouts", 0)),
    }


def swap_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Swap/paging activity between two `sample_memory` snapshots (thrashing verdict)."""
    d_out = int(after.get("swapouts", 0)) - int(before.get("swapouts", 0))
    d_in = int(after.get("swapins", 0)) - int(before.get("swapins", 0))
    d_po = int(after.get("pageouts", 0)) - int(before.get("pageouts", 0))
    return {
        "swapouts_delta_pages": d_out,
        "swapins_delta_pages": d_in,
        "pageouts_delta_pages": d_po,
        "swap_used_delta_mib": round(float(after.get("swap_used_mib", 0.0)) - float(before.get("swap_used_mib", 0.0)), 2),
        "swap_thrashing": bool(d_out > SWAP_THRASH_PAGES or d_in > SWAP_THRASH_PAGES),
    }


def set_node_memory_limits(cap_gib: float = PER_NODE_WIRED_CAP_GIB) -> dict[str, float]:
    """Clamp Metal wired residency to min(cap, recommended working set)."""
    import mlx.core as mx

    rec = int(mx.device_info().get("max_recommended_working_set_size", 0))
    cap = int(cap_gib * GIB)
    wired = min(cap, rec) if rec > 0 else cap
    mx.set_wired_limit(wired)
    mx.set_cache_limit(int(2 * GIB))
    return {"wired_limit_gib": round(wired / GIB, 2), "recommended_ws_gib": round(rec / GIB, 2)}


class GPUPowerMonitor:
    """Minimal zero-sudo libIOReport GPU power sampler (does NOT reset MLX peak memory)."""

    def __init__(self, dylib_path: Path = TELEMETRY_DYLIB) -> None:
        self._ctx = None
        self.available = False
        try:
            self._lib = ctypes.CDLL(str(dylib_path))
            self._lib.silicon_telemetry_create.restype = ctypes.c_void_p
            self._lib.silicon_telemetry_begin.argtypes = [ctypes.c_void_p]
            self._lib.silicon_telemetry_end_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            self._lib.silicon_telemetry_end_json.restype = ctypes.c_int
            self._lib.silicon_telemetry_destroy.argtypes = [ctypes.c_void_p]
            self._ctx = self._lib.silicon_telemetry_create()
            self.available = bool(self._ctx)
        except OSError:
            self.available = False

    def begin(self) -> None:
        if self.available:
            self._lib.silicon_telemetry_begin(self._ctx)
        self._t0 = time.perf_counter()

    def end(self) -> dict[str, float]:
        dt = time.perf_counter() - self._t0
        if not self.available:
            return {"gpu_watts": 0.0, "gpu_joules": 0.0, "elapsed_sec": dt}
        buf = ctypes.create_string_buffer(65536)
        n = self._lib.silicon_telemetry_end_json(self._ctx, buf, 65536)
        if n <= 0:
            return {"gpu_watts": 0.0, "gpu_joules": 0.0, "elapsed_sec": dt}
        data = json.loads(buf.value.decode("utf-8"))
        return {
            "gpu_watts": float(data.get("gpu_watts", 0.0)),
            "gpu_joules": float(data.get("gpu_joules", 0.0)),
            "elapsed_sec": float(data.get("elapsed_sec", dt)),
        }

    def close(self) -> None:
        if self._ctx:
            self._lib.silicon_telemetry_destroy(self._ctx)
            self._ctx = None


# =============================================================================
# 2. Exact frontier architecture accounting (pure python, unit-tested)
# =============================================================================
def qbytes(out_d: int, in_d: int, bits: int, group_size: int, n: int = 1) -> int:
    """Bytes of an MLX affine-quantized (out_d x in_d) matrix: packed codes + bf16 scales + bf16 biases."""
    assert in_d % group_size == 0 and (in_d * bits) % 32 == 0, (out_d, in_d, bits, group_size)
    return n * (out_d * in_d * bits // 8 + out_d * (in_d // group_size) * 2 * 2)


@dataclass(frozen=True)
class FrontierSpec:
    name: str
    num_layers: int
    hidden: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab: int
    bits: int
    group_size: int
    intermediate: int = 0          # dense FFN width (0 -> MoE)
    num_experts: int = 0
    top_k: int = 0
    expert_inter: int = 0
    shared_inter: int = 0
    embed_bits: int = 4
    embed_group_size: int = 64
    parallel_block: bool = False   # Parallel Attn+FFN (1 collective per synced layer)
    sync_every: int = 1

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @property
    def bits_per_weight(self) -> float:
        return self.bits + 32.0 / self.group_size

    def attn_params_layer(self) -> int:
        q = self.num_heads * self.head_dim
        kv = self.num_kv_heads * self.head_dim
        return self.hidden * q + 2 * self.hidden * kv + q * self.hidden

    def ffn_params_layer(self, active: bool = False) -> int:
        if not self.is_moe:
            return 3 * self.hidden * self.intermediate
        n_routed = self.top_k if active else self.num_experts
        return 3 * self.hidden * (n_routed * self.expert_inter + self.shared_inter)

    def embed_params(self) -> int:
        return 2 * self.vocab * self.hidden   # untied embedding + lm_head

    def total_params(self) -> int:
        return self.num_layers * (self.attn_params_layer() + self.ffn_params_layer()) + self.embed_params()

    def active_params(self) -> int:
        return self.num_layers * (self.attn_params_layer() + self.ffn_params_layer(active=True)) + self.embed_params()

    def active_matmul_params_per_token(self) -> int:
        """Weights touched per token in decode (layers + lm_head; embedding is a lookup)."""
        return self.num_layers * (self.attn_params_layer() + self.ffn_params_layer(active=True)) + self.vocab * self.hidden

    # ---- TP sharded per-node layout --------------------------------------------------
    def local_dims(self, tp: int = 2) -> dict[str, int]:
        d = {
            "q_local": self.num_heads // tp * self.head_dim,
            "kv_local": max(1, self.num_kv_heads // tp) * self.head_dim,
            "heads_local": self.num_heads // tp,
            "kv_heads_local": max(1, self.num_kv_heads // tp),
            "vocab_local": self.vocab // tp,
        }
        if self.is_moe:
            d["expert_inter_local"] = self.expert_inter // tp
            d["shared_inter_local"] = self.shared_inter // tp
        else:
            d["inter_local"] = self.intermediate // tp
        return d

    def layer_bytes_node(self, tp: int = 2) -> dict[str, int]:
        d = self.local_dims(tp)
        b, g, H = self.bits, self.group_size, self.hidden
        out = {
            "qkv": qbytes(d["q_local"] + 2 * d["kv_local"], H, b, g),
            "o": qbytes(H, d["q_local"], b, g),
        }
        if self.is_moe:
            out["shared_gu"] = qbytes(2 * d["shared_inter_local"], H, b, g)
            out["shared_dn"] = qbytes(H, d["shared_inter_local"], b, g)
            out["experts_gu"] = qbytes(2 * d["expert_inter_local"], H, b, g, n=self.num_experts)
            out["experts_dn"] = qbytes(H, d["expert_inter_local"], b, g, n=self.num_experts)
        else:
            out["gu"] = qbytes(2 * d["inter_local"], H, b, g)
            out["dn"] = qbytes(H, d["inter_local"], b, g)
        return out

    def embed_bytes_node(self, tp: int = 2) -> int:
        d = self.local_dims(tp)
        return 2 * qbytes(d["vocab_local"], self.hidden, self.embed_bits, self.embed_group_size)

    def weight_bytes_node(self, tp: int = 2) -> int:
        return self.num_layers * sum(self.layer_bytes_node(tp).values()) + self.embed_bytes_node(tp)

    def active_weight_bytes_node(self, tp: int = 2, distinct_experts: float | None = None) -> int:
        lb = self.layer_bytes_node(tp)
        if not self.is_moe:
            per_layer = sum(lb.values())
        else:
            n_e = self.top_k if distinct_experts is None else distinct_experts
            frac = n_e / self.num_experts
            per_layer = lb["qkv"] + lb["o"] + lb["shared_gu"] + lb["shared_dn"] + frac * (lb["experts_gu"] + lb["experts_dn"])
        d = self.local_dims(tp)
        return int(self.num_layers * per_layer + qbytes(d["vocab_local"], self.hidden, self.embed_bits, self.embed_group_size))

    def kv_bytes_per_token_node(self, tp: int = 2, dtype_bytes: int = 2) -> int:
        return self.num_layers * 2 * self.local_dims(tp)["kv_local"] * dtype_bytes

    def rdma_collectives_per_sweep(self) -> int:
        if self.parallel_block:
            return (self.num_layers + self.sync_every - 1) // self.sync_every
        return 2 * self.num_layers

    def plan(self, kv_tokens_node: int, tp: int = 2) -> dict[str, Any]:
        w = self.weight_bytes_node(tp)
        kv = kv_tokens_node * self.kv_bytes_per_token_node(tp)
        node = (w + kv) / GIB
        return {
            "name": self.name,
            "total_params_b": round(self.total_params() / 1e9, 2),
            "active_params_b": round(self.active_params() / 1e9, 2),
            "bits_per_weight": self.bits_per_weight,
            "weights_total_gib": round(tp * w / GIB, 2),
            "weights_node_gib": round(w / GIB, 2),
            "kv_tokens_node": kv_tokens_node,
            "kv_node_gib": round(kv / GIB, 2),
            "planned_node_gib": round(node, 2),
            "planned_cluster_gib": round(tp * node, 2),
            "planned_cluster_uma_pct": round(100.0 * tp * node / CLUSTER_UMA_GIB, 1),
            "within_node_cap": bool(node <= PER_NODE_PLAN_CAP_GIB),
            "rdma_collectives_per_sweep": self.rdma_collectives_per_sweep(),
        }


LLAMA_405B_4BIT = FrontierSpec(
    name="Llama-3.1-405B-4bit-g128",
    num_layers=126, hidden=16384, num_heads=128, num_kv_heads=8, head_dim=128,
    vocab=128256, bits=4, group_size=128, intermediate=53248,
    parallel_block=False, sync_every=1,
)

SNLM_671B_COARSE_MOE = FrontierSpec(
    name="SiliconNativeLM-671B-CoarseMoE-2.5bit",
    num_layers=61, hidden=7168, num_heads=56, num_kv_heads=8, head_dim=128,
    vocab=129280, bits=2, group_size=64,
    num_experts=32, top_k=1, expert_inter=15616, shared_inter=5632,
    parallel_block=True, sync_every=2,
)

# (spec, KV batch, KV ctx) -> sized so each node lands at ~103-104.5 GiB (< 106 GiB plan cap)
SYNTH_PLANS = {
    "llama405b": (LLAMA_405B_4BIT, 16, 1024),
    "snlm671b": (SNLM_671B_COARSE_MOE, 32, 1536),
}

# Tiny same-code-path specs for local smoke tests (singleton group, all_sum = identity)
SMOKE_PLANS = {
    "llama405b": (FrontierSpec(name="tiny-dense", num_layers=3, hidden=512, num_heads=8, num_kv_heads=4, head_dim=64,
                               vocab=1024, bits=4, group_size=128, intermediate=1024), 16, 64),
    "snlm671b": (FrontierSpec(name="tiny-moe", num_layers=3, hidden=512, num_heads=8, num_kv_heads=4, head_dim=64,
                              vocab=1024, bits=2, group_size=64, num_experts=8, top_k=1, expert_inter=512,
                              shared_inter=256, parallel_block=True, sync_every=2), 32, 64),
}


# =============================================================================
# 3. Workload B worker: exact-dimension frontier models, live TP=2 over 3x TB5
# =============================================================================
def _rand_qlinear(out_d: int, in_d: int, bits: int, gs: int, n: int | None = None):
    import mlx.core as mx

    lead = () if n is None else (n,)
    shp = lead + (out_d, in_d * bits // 32)
    hi = mx.random.randint(0, 1 << 16, shp, dtype=mx.uint32)
    lo = mx.random.randint(0, 1 << 16, shp, dtype=mx.uint32)
    codes = (hi << 16) | lo   # uniformly random packed quantization codes (incompressible pages)
    scale_v = 0.5 / (math.sqrt(in_d) * (2 ** bits - 1))
    sc = mx.full(lead + (out_d, in_d // gs), scale_v, dtype=mx.bfloat16)
    bi = mx.full(lead + (out_d, in_d // gs), -0.5 * (2 ** bits - 1) * scale_v, dtype=mx.bfloat16)
    mx.eval(codes, sc, bi)
    return codes, sc, bi


def _synthetic_worker(which: list[str], iters: int = 4, smoke: bool = False) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    limits = set_node_memory_limits()
    grp = mx.distributed.init() if smoke else mx.distributed.init(strict=True, backend="jaccl")
    rank, world = grp.rank(), grp.size()
    assert smoke or world == 2, world
    plans = SMOKE_PLANS if smoke else SYNTH_PLANS
    mon = GPUPowerMonitor()

    def barrier():
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=grp, stream=mx.cpu))

    out: dict[str, Any] = {"rank": rank, "limits": limits, "models": {}}
    for key in which:
        spec, kv_b, kv_ctx = plans[key]
        plan = spec.plan(kv_b * kv_ctx)
        pre = sample_memory(f"{key}:pre")
        if not plan["within_node_cap"]:
            out["models"][key] = {"skipped": "plan exceeds per-node cap", "plan": plan}
            continue
        need = plan["planned_node_gib"] + 6.0
        if pre["os_available_gib"] + pre["mlx_active_gib"] < need:
            out["models"][key] = {"skipped": f"insufficient available memory ({pre['os_available_gib']} GiB)", "plan": plan}
            barrier()
            continue
        mx.reset_peak_memory()
        d = spec.local_dims(2)
        H, b, g = spec.hidden, spec.bits, spec.group_size
        t_alloc = time.perf_counter()
        mx.random.seed(1234 + rank)
        layers = []
        for _ in range(spec.num_layers):
            lay = {
                "qkv": _rand_qlinear(d["q_local"] + 2 * d["kv_local"], H, b, g),
                "o": _rand_qlinear(H, d["q_local"], b, g),
            }
            if spec.is_moe:
                lay["sgu"] = _rand_qlinear(2 * d["shared_inter_local"], H, b, g)
                lay["sdn"] = _rand_qlinear(H, d["shared_inter_local"], b, g)
                lay["egu"] = _rand_qlinear(2 * d["expert_inter_local"], H, b, g, n=spec.num_experts)
                lay["edn"] = _rand_qlinear(H, d["expert_inter_local"], b, g, n=spec.num_experts)
            else:
                lay["gu"] = _rand_qlinear(2 * d["inter_local"], H, b, g)
                lay["dn"] = _rand_qlinear(H, d["inter_local"], b, g)
            layers.append(lay)
        embed = _rand_qlinear(d["vocab_local"], H, spec.embed_bits, spec.embed_group_size)
        lm_head = _rand_qlinear(d["vocab_local"], H, spec.embed_bits, spec.embed_group_size)
        # Shared KV context buffer (bf16), one per layer: (kv_b, kv_heads_local, kv_ctx, head_dim)
        kv_shape = (kv_b, d["kv_heads_local"], kv_ctx, spec.head_dim)
        kvs = []
        for _ in range(spec.num_layers):
            k = (mx.random.normal(kv_shape) * 0.5).astype(mx.bfloat16)
            v = (mx.random.normal(kv_shape) * 0.5).astype(mx.bfloat16)
            mx.eval(k, v)
            kvs.append((k, v))
        alloc_sec = time.perf_counter() - t_alloc
        weight_bytes = sum(int(a.nbytes) for lay in layers for t in lay.values() for a in t)
        weight_bytes += sum(int(a.nbytes) for a in embed + lm_head)
        kv_bytes = sum(int(k.nbytes + v.nbytes) for k, v in kvs)
        gc.collect(); mx.clear_cache()
        resident = sample_memory(f"{key}:resident")
        barrier()

        hq, hkv, hd = d["heads_local"], d["kv_heads_local"], spec.head_dim
        norm_w = mx.ones((H,), dtype=mx.bfloat16)

        def qmm(x, w, bits=b, gsz=g):
            return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=gsz, bits=bits)

        def attn(x, li, Bq, L, kv_view):
            qkv = qmm(x, layers[li]["qkv"])
            q = qkv[..., : d["q_local"]].reshape(Bq, L, hq, hd).transpose(0, 2, 1, 3)
            k, v = kv_view(li)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)
            return qmm(o.transpose(0, 2, 1, 3).reshape(Bq, L, d["q_local"]), layers[li]["o"])

        def ffn(x, li, inds):
            lay = layers[li]
            if not spec.is_moe:
                gu = qmm(x, lay["gu"])
                I = d["inter_local"]
                return qmm(nn.silu(gu[..., :I]) * gu[..., I:], lay["dn"])
            Bq, L, D = x.shape
            Is, Ie = d["shared_inter_local"], d["expert_inter_local"]
            sgu = qmm(x, lay["sgu"])
            s_out = qmm(nn.silu(sgu[..., :Is]) * sgu[..., Is:], lay["sdn"])
            N = Bq * L
            xe = x.reshape(N, 1, 1, D)
            egu = mx.gather_qmm(xe, *lay["egu"], rhs_indices=inds, transpose=True, group_size=g, bits=b)
            egu = egu.reshape(N, spec.top_k, 2 * Ie)
            act = (nn.silu(egu[..., :Ie]) * egu[..., Ie:]).reshape(N, spec.top_k, 1, Ie)
            edn = mx.gather_qmm(act, *lay["edn"], rhs_indices=inds, transpose=True, group_size=g, bits=b)
            return s_out + mx.sum(edn.reshape(N, spec.top_k, D), axis=1).reshape(Bq, L, D)

        def sweep(x, inds, kv_view):
            h = x
            Bq, L, _ = x.shape
            for li in range(spec.num_layers):
                nx = mx.fast.rms_norm(h, norm_w, 1e-6)
                if spec.parallel_block:
                    delta = attn(nx, li, Bq, L, kv_view) + ffn(nx, li, inds)
                    if ((li + 1) % spec.sync_every == 0) or li == spec.num_layers - 1:
                        delta = mx.distributed.all_sum(delta, group=grp)
                    h = h + delta
                else:
                    a = mx.distributed.all_sum(attn(nx, li, Bq, L, kv_view), group=grp)
                    h = h + a
                    m = mx.distributed.all_sum(ffn(mx.fast.rms_norm(h, norm_w, 1e-6), li, inds), group=grp)
                    h = h + m
            return qmm(mx.fast.rms_norm(h, norm_w, 1e-6), lm_head, spec.embed_bits, spec.embed_group_size)

        rows: dict[str, Any] = {}
        rng = np.random.default_rng(7)
        for label, Bq, L in (("L1_B1", 1, 1), ("MTP12_verify_L13_B1", 1, 13), ("Batched_B16", 16, 1), ("Batched_B32", 32, 1)):
            # KV view: B<=kv_b uses a slice; B=2*kv_b re-views the buffer as (2*kv_b, ..., ctx/2)
            if Bq <= kv_b:
                ctx = kv_ctx
                kv_view = lambda li, Bq=Bq: (kvs[li][0][:Bq], kvs[li][1][:Bq])
            else:
                fac = Bq // kv_b
                ctx = kv_ctx // fac
                kv_view = lambda li, Bq=Bq, ctx=ctx: (kvs[li][0].reshape(Bq, hkv, ctx, hd), kvs[li][1].reshape(Bq, hkv, ctx, hd))
            x = (mx.random.normal((Bq, L, H)) * 0.1).astype(mx.bfloat16)
            if spec.is_moe:
                inds_np = rng.integers(0, spec.num_experts, size=(Bq * L, spec.top_k)).astype(np.uint32)
                inds = mx.array(inds_np)
                distinct = float(len(np.unique(inds_np)))
            else:
                inds, distinct = None, None
            mx.eval(x)
            mx.eval(sweep(x, inds, kv_view))  # warmup
            barrier(); mx.synchronize()
            mon.begin()
            t0 = time.perf_counter()
            for _ in range(iters):
                y = sweep(x, inds, kv_view)
                mx.eval(y)
            dt = (time.perf_counter() - t0) / iters
            tel = mon.end()
            ntok = Bq * L
            w_flops_node = 2.0 * (spec.active_matmul_params_per_token() / 2.0) * ntok
            attn_flops_node = 4.0 * spec.num_layers * hq * hd * ctx * ntok
            node_tflops = (w_flops_node + attn_flops_node) / dt / 1e12
            # Bytes streamed per sweep per node: layer weights touched (distinct experts for MoE) + lm_head + KV read
            bytes_node = spec.active_weight_bytes_node(2, distinct_experts=distinct) + Bq * ctx * spec.kv_bytes_per_token_node(2)
            gen_tok_per_sweep = Bq  # L=13 verify still commits >=1 token/sequence; accepted count is model-dependent
            rows[label] = {
                "B": Bq, "L": L, "kv_ctx": ctx,
                "sweep_ms": round(dt * 1000.0, 2),
                "positions_per_sec": round(ntok / dt, 2),
                "committed_tok_per_sec_lower_bound": round(gen_tok_per_sweep / dt, 2),
                "node_tflops": round(node_tflops, 3),
                "dram_bytes_node_gib": round(bytes_node / GIB, 3),
                "dram_gbs_node": round(bytes_node / dt / 1e9, 1),
                "distinct_experts_per_layer": distinct,
                "rdma_collectives_per_sweep": spec.rdma_collectives_per_sweep(),
                "node_gpu_watts": round(tel["gpu_watts"], 2),
                "node_gpu_joules": round(tel["gpu_joules"], 3),
                "finite_output": bool(mx.all(mx.isfinite(y.astype(mx.float32))).item()),
            }
            if rank == 0:
                print(f"  [{key} r0] {label}: {rows[label]['sweep_ms']} ms/sweep, {rows[label]['positions_per_sec']} pos/s, "
                      f"{rows[label]['dram_gbs_node']} GB/s/node, {rows[label]['node_gpu_watts']} W", flush=True)
        peak = sample_memory(f"{key}:peak")
        out["models"][key] = {
            "plan": plan,
            "alloc_sec": round(alloc_sec, 2),
            "measured_weight_gib_node": round(weight_bytes / GIB, 3),
            "measured_kv_gib_node": round(kv_bytes / GIB, 3),
            "mem_pre": pre, "mem_resident": resident, "mem_peak": peak,
            "swap": swap_delta(pre, peak),
            "runs": rows,
        }
        del layers, kvs, embed, lm_head
        gc.collect(); mx.clear_cache()
        out["models"][key]["mem_after_free"] = sample_memory(f"{key}:freed")
        barrier()
    mon.close()
    barrier()
    if not smoke:
        print("UMA_SYNTH_JSON:" + json.dumps(out), flush=True)
    return out


# =============================================================================
# 4. Workload A worker: real Qwen3-235B-4bit + Llama-3.3-70B-4bit co-resident + KV fleets
# =============================================================================
def _corpus_token_windows(tok, n: int, length: int, seed: int) -> list[list[int]]:
    import numpy as np

    text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    text += "\n" + (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")
    ids = tok.encode(text)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ids) - length - 1, size=n)
    return [ids[s : s + length] for s in starts]


def _preallocate_cache(caches, ctx: int) -> None:
    """Grow every mlx_lm KVCache once to `ctx` slots (avoids 2x concat transients)."""
    import mlx.core as mx

    for c in caches:
        if getattr(c, "keys", None) is None:
            continue
        B, nkv, _, hd = c.keys.shape
        vd = c.values.shape[3]
        nk = mx.zeros((B, nkv, ctx, hd), c.keys.dtype)
        nv = mx.zeros((B, nkv, ctx, vd), c.values.dtype)
        nk[..., : c.offset, :] = c.keys[..., : c.offset, :]
        nv[..., : c.offset, :] = c.values[..., : c.offset, :]
        mx.eval(nk, nv)
        c.keys, c.values = nk, nv


def _real_worker(B: int, prompt_len: int, decode_steps: int, chunk: int) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    import numpy as np

    limits = set_node_memory_limits()
    grp = mx.distributed.init(strict=True, backend="jaccl")
    rank = grp.rank()
    mon = GPUPowerMonitor()

    def barrier():
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=grp, stream=mx.cpu))

    m0 = sample_memory("start")
    mx.reset_peak_memory()
    specs = [
        ("Qwen3-235B-A22B-4bit", 22.0e9),
        ("Llama-3.3-70B-Instruct-4bit", 70.6e9),
    ]
    models = {}
    mem_steps = [m0]
    for name, active in specs:
        t0 = time.perf_counter()
        model, tok = load(str(MODELS_CACHE / name), lazy=True)
        model.shard(grp)
        mx.eval(model.parameters())
        gc.collect(); mx.clear_cache()
        barrier()
        wb = sum(int(v.nbytes) for _, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters()))
        models[name] = {"model": model, "tok": tok, "active_params": active, "weights_node_gib": round(wb / GIB, 3),
                        "load_shard_sec": round(time.perf_counter() - t0, 2)}
        mem_steps.append(sample_memory(f"loaded:{name}"))
        if rank == 0:
            print(f"  [real r0] loaded {name}: {wb / GIB:.2f} GiB/node in {models[name]['load_shard_sec']}s "
                  f"(active={mem_steps[-1]['mlx_active_gib']} GiB)", flush=True)

    ctx = prompt_len + decode_steps + 8
    fleet_rows = {}
    fleet_state = {}
    for name, info in models.items():
        model, tok = info["model"], info["tok"]
        prompts = _corpus_token_windows(tok, B, prompt_len, seed=11)
        toks = mx.array(np.array(prompts, dtype=np.int32))
        caches = make_prompt_cache(model)
        barrier(); mx.synchronize()
        mon.begin()
        t0 = time.perf_counter()
        logits = None
        for s in range(0, prompt_len, chunk):
            logits = model(toks[:, s : s + chunk], cache=caches)
            if s == 0:
                _preallocate_cache(caches, ctx)
            mx.eval(logits)
            if s == 0:
                gc.collect(); mx.clear_cache()
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        prefill_sec = time.perf_counter() - t0
        tel_p = mon.end()
        del logits
        gc.collect(); mx.clear_cache()
        mem_fleet = sample_memory(f"fleet_prefilled:{name}")
        mem_steps.append(mem_fleet)

        gen = [nxt]
        barrier(); mx.synchronize()
        mon.begin()
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            lg = model(gen[-1][:, None], cache=caches)
            nxt = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(nxt)
            gen.append(nxt)
        dec_sec = time.perf_counter() - t0
        tel_d = mon.end()
        gen_np = np.array(mx.stack(gen, axis=1))
        kv_bytes = sum(int(c.keys.nbytes + c.values.nbytes) for c in caches if getattr(c, "keys", None) is not None)
        agg_tps = B * decode_steps / dec_sec
        fleet_rows[name] = {
            "batch": B, "prompt_len": prompt_len, "kv_ctx_slots": ctx,
            "kv_node_gib": round(kv_bytes / GIB, 3),
            "prefill_tokens": B * prompt_len,
            "prefill_sec": round(prefill_sec, 2),
            "prefill_tok_per_sec": round(B * prompt_len / prefill_sec, 1),
            "prefill_node_gpu_watts": round(tel_p["gpu_watts"], 2),
            "decode_steps": decode_steps,
            "decode_aggregate_tok_per_sec": round(agg_tps, 2),
            "decode_per_user_tok_per_sec": round(decode_steps / dec_sec, 2),
            "decode_node_gpu_watts": round(tel_d["gpu_watts"], 2),
            "decode_node_gpu_joules": round(tel_d["gpu_joules"], 3),
            "decode_node_weight_tflops": round(2.0 * info["active_params"] / 2.0 * B * decode_steps / dec_sec / 1e12, 3),
            "sample_continuation": tok.decode(gen_np[0].tolist())[:400],
            "sample_prompt_tail": tok.decode(prompts[0][-48:]),
        }
        if rank == 0:
            r = fleet_rows[name]
            print(f"  [real r0] {name}: prefill {r['prefill_tok_per_sec']} tok/s, B={B} decode {r['decode_aggregate_tok_per_sec']} tok/s, "
                  f"KV {r['kv_node_gib']} GiB/node, active {mem_fleet['mlx_active_gib']} GiB", flush=True)
        fleet_state[name] = (caches, gen[-1])

    # Co-serving: both fleets resident, interleaved decode rounds (model A step, model B step)
    mem_co_pre = sample_memory("coserve:pre")
    barrier(); mx.synchronize()
    mon.begin()
    t0 = time.perf_counter()
    rounds = max(4, decode_steps // 2)
    for _ in range(rounds):
        for name, info in models.items():
            caches, last = fleet_state[name]
            lg = info["model"](last[:, None], cache=caches)
            last = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(last)
            fleet_state[name] = (caches, last)
    co_sec = time.perf_counter() - t0
    tel_co = mon.end()
    mem_peak = sample_memory("coserve:peak")
    out = {
        "rank": rank,
        "limits": limits,
        "models": {n: {k: v for k, v in i.items() if k not in ("model", "tok")} for n, i in models.items()},
        "fleets": fleet_rows,
        "coserve": {
            "rounds": rounds,
            "sec": round(co_sec, 2),
            "aggregate_tok_per_sec": round(rounds * B * len(models) / co_sec, 2),
            "node_gpu_watts": round(tel_co["gpu_watts"], 2),
            "node_gpu_joules": round(tel_co["gpu_joules"], 3),
        },
        "mem_steps": mem_steps + [mem_co_pre, mem_peak],
        "swap": swap_delta(m0, mem_peak),
    }
    mon.close()
    barrier()
    print("UMA_REAL_JSON:" + json.dumps(out), flush=True)


# =============================================================================
# 5. Launcher (2-node mlx.launch over jaccl / 3x TB5 RDMA)
# =============================================================================
def launch_2node(worker_args: list[str], port: int, prefix: str, extra_files: list[Path] | None = None,
                 timeout: int = 3600) -> dict[int, dict[str, Any]]:
    from benchmark_3xtb5_hillclimb import RDMA_RAILS, STUDIO1_LAN_IP, STUDIO2_LAN_IP, STUDIO2_SSH

    files = [Path(__file__).resolve()] + list(extra_files or [])
    for f in files:
        subprocess.run(["scp", "-q", str(f), f"{STUDIO2_SSH}:~/Desktop/appleai/silicon_llm/{f.name}"], check=True)
    hf = {
        "backend": "jaccl",
        "envs": ["MLX_METAL_FAST_SYNCH=1", "SILICON_RDMA_DEVICES=" + ",".join(RDMA_RAILS)],
        "hosts": [
            {"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, RDMA_RAILS]},
            {"ssh": STUDIO2_SSH, "ips": [STUDIO2_LAN_IP], "rdma": [RDMA_RAILS, None]},
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(hf, f)
        hf_path = f.name
    mlx_launch = str(Path(sys.executable).parent / "mlx.launch")
    script = files[0].name if len(worker_args) == 0 or not worker_args[0].endswith(".py") else worker_args.pop(0)
    cmd = [mlx_launch, "--hostfile", hf_path, "--starting-port", str(port), "--cwd", str(ROOT),
           "--python", sys.executable, "--", script] + worker_args
    ranks: dict[int, dict[str, Any]] = {}
    lines: list[str] = []
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        t0 = time.time()
        assert p.stdout is not None
        for line in p.stdout:
            lines.append(line)
            if line.startswith(prefix):
                obj = json.loads(line.split(prefix, 1)[1])
                ranks[int(obj["rank"])] = obj
            elif line.strip():
                print(line.rstrip(), flush=True)
            if time.time() - t0 > timeout:
                p.kill()
                break
        rc = p.wait()
    finally:
        Path(hf_path).unlink(missing_ok=True)
    if 0 not in ranks or 1 not in ranks:
        raise RuntimeError(f"Missing ranks (rc={rc}):\n" + "".join(lines[-80:]))
    return ranks


def _merge_report(section: str, payload: Any) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    rep[section] = payload
    rep["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    REPORT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def run_synthetic(models: list[str] | None = None) -> dict[str, Any]:
    targets = models or ["llama405b", "snlm671b"]
    rep = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    summary: dict[str, Any] = dict(rep.get("workload_b_exact_scale_synthetic", {}).get("models", {}))
    for idx, key in enumerate(targets):
        ranks = launch_2node(["--worker-synth", key], port=33410 + idx * 10, prefix="UMA_SYNTH_JSON:")
        r0, r1 = ranks[0], ranks[1]
        m0, m1 = r0["models"][key], r1["models"][key]
        if "skipped" in m0 or "skipped" in m1:
            summary[key] = {"rank0": m0, "rank1": m1}
            continue
        peak_c = m0["mem_peak"]["mlx_peak_gib"] + m1["mem_peak"]["mlx_peak_gib"]
        act_c = m0["mem_resident"]["mlx_active_gib"] + m1["mem_resident"]["mlx_active_gib"]
        runs = {}
        for lbl, a in m0["runs"].items():
            bb = m1["runs"][lbl]
            cw = a["node_gpu_watts"] + bb["node_gpu_watts"]
            runs[lbl] = {
                **{k: a[k] for k in ("B", "L", "kv_ctx", "positions_per_sec", "committed_tok_per_sec_lower_bound",
                                     "rdma_collectives_per_sweep", "distinct_experts_per_layer", "finite_output")},
                "sweep_ms": round(max(a["sweep_ms"], bb["sweep_ms"]), 2),
                "cluster_tflops": round(a["node_tflops"] + bb["node_tflops"], 3),
                "cluster_nax_util_pct": round(100.0 * (a["node_tflops"] + bb["node_tflops"]) / CLUSTER_NAX_TFLOPS, 2),
                "dram_gbs_node": a["dram_gbs_node"],
                "cluster_gpu_watts": round(cw, 2),
                "cluster_mj_per_committed_tok": round(1000.0 * cw / max(1e-9, a["committed_tok_per_sec_lower_bound"]), 1),
            }
        l1 = runs.get("L1_B1", {}).get("sweep_ms", 0.0)
        l13 = runs.get("MTP12_verify_L13_B1", {}).get("sweep_ms", 0.0)
        summary[key] = {
            "plan": m0["plan"],
            "measured_weight_gib_cluster": round(m0["measured_weight_gib_node"] + m1["measured_weight_gib_node"], 2),
            "measured_kv_gib_cluster": round(m0["measured_kv_gib_node"] + m1["measured_kv_gib_node"], 2),
            "cluster_active_gib_resident": round(act_c, 2),
            "cluster_peak_gib": round(peak_c, 2),
            "cluster_uma_pct_peak": round(100.0 * peak_c / CLUSTER_UMA_GIB, 1),
            "node_peak_gib": [m0["mem_peak"]["mlx_peak_gib"], m1["mem_peak"]["mlx_peak_gib"]],
            "node_os_wired_gib_resident": [m0["mem_resident"]["os_wired_gib"], m1["mem_resident"]["os_wired_gib"]],
            "swap": [m0["swap"], m1["swap"]],
            "alloc_sec": [m0["alloc_sec"], m1["alloc_sec"]],
            "mtp12_break_even_accepted_tokens": round(l13 / l1, 2) if l1 else None,
            "runs": runs,
            "raw_rank0": m0, "raw_rank1": m1,
        }
        print(f"[synthetic] {key}: cluster peak {peak_c:.2f} GiB ({100 * peak_c / CLUSTER_UMA_GIB:.1f}% of 256 GiB)", flush=True)
    payload = {
        "note": "Exact-dimension TP=2 layouts instantiated in Metal with random quantized codes; timings and memory are real, "
                "model quality is not meaningful. MTP-12 row times one L=13 verify sweep; accepted tokens depend on a trained model.",
        "models": summary,
    }
    _merge_report("workload_b_exact_scale_synthetic", payload)
    return payload


def run_real(B: int = 16, prompt_len: int = 4096, decode_steps: int = 24, chunk: int = 256) -> dict[str, Any]:
    ranks = launch_2node(["--worker-real", "--batch", str(B), "--prompt-len", str(prompt_len),
                          "--decode-steps", str(decode_steps), "--chunk", str(chunk)], port=33450, prefix="UMA_REAL_JSON:")
    r0, r1 = ranks[0], ranks[1]
    peak0 = max(s["mlx_peak_gib"] for s in r0["mem_steps"])
    peak1 = max(s["mlx_peak_gib"] for s in r1["mem_steps"])
    act0 = r0["mem_steps"][-1]["mlx_active_gib"]
    act1 = r1["mem_steps"][-1]["mlx_active_gib"]
    fleets = {}
    for name, f0 in r0["fleets"].items():
        f1 = r1["fleets"][name]
        cw = f0["decode_node_gpu_watts"] + f1["decode_node_gpu_watts"]
        tfl = f0["decode_node_weight_tflops"] + f1["decode_node_weight_tflops"]
        fleets[name] = {
            **f0,
            "weights_node_gib": r0["models"][name]["weights_node_gib"],
            "decode_cluster_gpu_watts": round(cw, 2),
            "decode_cluster_mj_per_tok": round(1000.0 * cw / max(1e-9, f0["decode_aggregate_tok_per_sec"]), 1),
            "decode_cluster_weight_tflops": round(tfl, 3),
            "decode_cluster_nax_util_pct": round(100.0 * tfl / CLUSTER_NAX_TFLOPS, 2),
        }
    co_w = r0["coserve"]["node_gpu_watts"] + r1["coserve"]["node_gpu_watts"]
    payload = {
        "cluster_active_gib_coresident": round(act0 + act1, 2),
        "cluster_peak_gib": round(peak0 + peak1, 2),
        "cluster_uma_pct_active": round(100.0 * (act0 + act1) / CLUSTER_UMA_GIB, 1),
        "cluster_uma_pct_peak": round(100.0 * (peak0 + peak1) / CLUSTER_UMA_GIB, 1),
        "node_active_gib": [act0, act1],
        "node_peak_gib": [peak0, peak1],
        "node_os_wired_gib": [r0["mem_steps"][-1]["os_wired_gib"], r1["mem_steps"][-1]["os_wired_gib"]],
        "swap": [r0["swap"], r1["swap"]],
        "models": r0["models"],
        "fleets": fleets,
        "coserve": {**r0["coserve"], "cluster_gpu_watts": round(co_w, 2),
                    "cluster_mj_per_tok": round(1000.0 * co_w / max(1e-9, r0["coserve"]["aggregate_tok_per_sec"]), 1)},
        "mem_steps_rank0": r0["mem_steps"],
        "mem_steps_rank1": r1["mem_steps"],
    }
    print(f"[real] co-resident cluster active {act0 + act1:.2f} GiB / peak {peak0 + peak1:.2f} GiB "
          f"({payload['cluster_uma_pct_peak']}% of 256 GiB)", flush=True)
    _merge_report("workload_a_real_coresidency_kv_fleet", payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["all", "real", "synthetic"])
    ap.add_argument("--synth-models", default=None)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--worker-synth", default=None)
    ap.add_argument("--worker-real", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--prompt-len", type=int, default=4096)
    ap.add_argument("--decode-steps", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()

    if args.worker_synth:
        _synthetic_worker(args.worker_synth.split(","))
        return
    if args.worker_real:
        _real_worker(args.batch, args.prompt_len, args.decode_steps, args.chunk)
        return
    if args.plan:
        plans = {k: s.plan(b * c) for k, (s, b, c) in SYNTH_PLANS.items()}
        print(json.dumps(plans, indent=2))
        return
    if args.suite in ("all", "synthetic"):
        run_synthetic(args.synth_models.split(",") if args.synth_models else None)
    if args.suite in ("all", "real"):
        run_real(args.batch, args.prompt_len, args.decode_steps, args.chunk)


if __name__ == "__main__":
    main()
