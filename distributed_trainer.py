"""2-Node 3x 80 Gbps (240 Gbps) Thunderbolt 5 Sovereign Distributed Trainer (LoRA / QAT / MTP).

Demonstrates true high-utilization Apple Silicon cluster training across 2x Mac Studio M5 Max
(256 GiB combined UMA, 121.8 TFLOPS NAX compute, 3x TB5 RDMA @ 27.71 GB/s):
  - Data-Parallel (DDP) gradient synchronization with contiguous flat-buffer bucketed `all_sum`
    over live 3x TB5 RDMA (`jaccl` / `Silicon3RailRDMA`)
  - Real Sovereign Enterprise LoRA Fine-Tuning on `Qwen2.5-7B-4bit` (`256 GiB` cluster)
  - Real `SiliconNativeLM` 2-Node Distributed Pre-Training / QAT + MTP-4 Distillation
  - Measures exact Cluster Training `TFLOPS` (`%` of 121.8 TFLOPS `NAX`), Training `tok/s`,
    effective `3x TB5` Gradient Sync Bandwidth (`GB/s`), Scaling Efficiency vs 1-Node,
    and combined 2-node `libIOReport` GPU Watts & `J / 1K tokens`!
"""
from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gc
import os

# Pure-path constants (no network side effects at import time, so unit tests never touch the peer).
RESULTS_DIR = ROOT / "results"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
STUDIO2_SSH = os.environ.get("SILICON_PEER_SSH", "studio2")
RDMA_RAILS = [d.strip() for d in os.environ.get("SILICON_RDMA_DEVICES", "rdma_en9,rdma_en3,rdma_en4").split(",") if d.strip()]


def _cluster_ips() -> tuple[str, str]:
    """Resolve node LAN IPs lazily (env overrides or auto-discovery via benchmark_3xtb5_hillclimb)."""
    import benchmark_3xtb5_hillclimb as hc

    return hc.STUDIO1_LAN_IP, hc.STUDIO2_LAN_IP


def _enable_metal_wired_residency() -> None:
    max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
    if max_ws > 0 and hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(max_ws)


def _free_all() -> None:
    gc.collect()
    mx.clear_cache()


def _load_silicon_rdma_group():
    from silicon_rdma import SiliconRDMAGroup

    return SiliconRDMAGroup(strict=True)


from profile_silicon_llm import SiliconTelemetryMonitor
from silicon_native_lm import SiliconNativeConfig, SiliconNativeLM

DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"


class LoRAQuantizedLinear(nn.Module):
    """Low-Rank Adapter (LoRA) wrapping a frozen quantized MLX linear layer for sovereign fine-tuning."""

    def __init__(self, base: nn.Module, rank: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        self.base.freeze()
        out_dim = int(base.weight.shape[0])
        in_dim = int(base.scales.shape[1]) * int(base.group_size) if hasattr(base, "scales") else int(base.weight.shape[1])
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((in_dim, rank)).astype(mx.bfloat16) * (1.0 / math.sqrt(in_dim))
        self.lora_b = mx.zeros((rank, out_dim), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        lora_out = (x @ self.lora_a) @ self.lora_b
        return base_out + self.scale * lora_out


def attach_lora_adapters(model: nn.Module, rank: int = 32, alpha: float = 64.0, target_keys: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")) -> int:
    """Freeze base weights and wrap attention/MLP projections with trainable BF16 LoRA adapters."""
    model.freeze()
    n_attached = 0
    layers = getattr(getattr(model, "model", model), "layers", [])
    for layer in layers:
        for block_name in ("self_attn", "mlp"):
            blk = getattr(layer, block_name, None)
            if blk is None:
                continue
            for k in target_keys:
                sub = getattr(blk, k, None)
                if sub is not None and isinstance(sub, (nn.QuantizedLinear, nn.Linear)):
                    setattr(blk, k, LoRAQuantizedLinear(sub, rank=rank, alpha=alpha))
                    n_attached += 1
    return n_attached


def all_reduce_grads_bucketed(
    grads: Any,
    rdma_grp: Any | None = None,
    mx_grp: Any | None = None,
    world_size: int = 2,
) -> tuple[Any, float, int]:
    """Pack all trainable gradients into ONE contiguous buffer and run 1 single 3x TB5 all_sum!

    Bucketed 1-shot packing turns hundreds of tiny gradient tensors into a single 10-256 MB
    transfer that saturates Silicon3RailRDMA Regime 3 (20-27.7 GB/s across all 3 TB5 cables!).
    """
    flat = tree_flatten(grads)
    if not flat:
        return grads, 0.0, 0

    keys = [k for k, _ in flat]
    arrs = [v.astype(mx.bfloat16) for _, v in flat]
    shapes = [a.shape for a in arrs]
    sizes = [int(a.size) for a in arrs]
    orig_dtypes = [v.dtype for _, v in flat]

    packed = mx.concatenate([a.reshape(-1) for a in arrs], axis=0)
    mx.eval(packed)
    n_bytes = int(packed.nbytes)

    t0 = time.perf_counter()
    if rdma_grp is not None:
        # Direct 3-Rail Lock-Free Silicon3RailRDMA zero-overhead C++20 Regime-3 all_sum!
        import ctypes as ct
        np_in = np.array(packed.view(mx.uint16), copy=False)
        np_in = np.ascontiguousarray(np_in)
        np_out = np.empty_like(np_in)
        rc = rdma_grp._lib.silicon_rdma_all_sum_raw(
            rdma_grp.handle,
            np_in.ctypes.data_as(ct.c_void_p),
            np_out.ctypes.data_as(ct.c_void_p),
            int(packed.size),
            1,  # DTYPE_BFLOAT16
        )
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_all_sum_raw failed: {rc}")
        reduced = mx.array(np_out).view(mx.bfloat16) * (1.0 / float(world_size))
    elif mx_grp is not None:
        reduced = mx.distributed.all_sum(packed, group=mx_grp) * (1.0 / float(world_size))
        mx.eval(reduced)
    else:
        reduced = packed
    sync_sec = time.perf_counter() - t0

    # Unpack back to tree with original dtypes
    out_flat = []
    off = 0
    for k, sh, sz, dt in zip(keys, shapes, sizes, orig_dtypes):
        sl = reduced[off : off + sz].reshape(sh).astype(dt)
        out_flat.append((k, sl))
        off += sz
    return tree_unflatten(out_flat), sync_sec, n_bytes


class OverlappedBucketDDP:
    """Multi-bucket asynchronous overlapped DDP over the pipelined 3x TB5 bulk BF16 all-reduce.

    * Trainable parameters are partitioned (in reverse / backward order) into ~`bucket_mib`
      buckets, each owning a PERSISTENT pre-faulted BF16 MLX output buffer (zero per-step
      allocation, zero numpy temporaries, zero host copies back into MLX).
    * `sync(grads)` materializes bucket 0 (forces forward + the tail of backward), submits
      it to the native async RDMA worker, then materializes bucket 1 on the GPU while
      bucket 0 is on the wire, etc.  The `1/world` gradient mean is fused into the NEON
      reduction, so the reduced buckets are consumed directly as zero-copy slices.
    """

    def __init__(
        self,
        params: Any,
        rdma_grp: Any,
        world_size: int = 2,
        bucket_mib: float = 64.0,
        reverse: bool = True,
    ) -> None:
        from silicon_rdma import mx_buffer_ptr

        self.rdma = rdma_grp
        self.world_size = int(world_size)
        self.scale = 1.0 / float(world_size)
        flat = tree_flatten(params)
        entries = [(k, tuple(v.shape), int(v.size), v.dtype) for k, v in flat]
        order = list(reversed(entries)) if reverse else entries
        cap = max(1, int(bucket_mib * 1024 * 1024) // 2)
        self.buckets: list[list[tuple[str, tuple, int, Any]]] = []
        cur: list[tuple[str, tuple, int, Any]] = []
        cur_n = 0
        for e in order:
            cur.append(e)
            cur_n += e[2]
            if cur_n >= cap:
                self.buckets.append(cur)
                cur, cur_n = [], 0
        if cur:
            self.buckets.append(cur)
        self.bucket_elems = [sum(e[2] for e in b) for b in self.buckets]
        self.total_bytes = 2 * sum(self.bucket_elems)
        self._outs = []
        self._out_ptrs = []
        self._keep = []
        for n in self.bucket_elems:
            o = mx.zeros((n,), dtype=mx.bfloat16)
            mx.eval(o)
            ptr, keep = mx_buffer_ptr(o)
            self._outs.append(o)
            self._out_ptrs.append(ptr)
            self._keep.append(keep)

    @property
    def num_buckets(self) -> int:
        return len(self.buckets)

    def sync(self, grads: Any, extra_eval: list | None = None) -> tuple[Any, dict]:
        from silicon_rdma import mx_buffer_ptr

        gmap = dict(tree_flatten(grads))
        tickets = []
        inflight = []
        busy0, bytes0, _ = self.rdma.async_stats()
        t_submit0 = time.perf_counter()
        for bi, bucket in enumerate(self.buckets):
            parts = [gmap[k].astype(mx.bfloat16).reshape(-1) for k, _, _, _ in bucket]
            packed = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
            if bi == 0 and extra_eval:
                mx.eval(packed, *extra_eval)
            else:
                mx.eval(packed)
            in_ptr, keep = mx_buffer_ptr(packed)
            tickets.append(self.rdma.submit_bf16_ptr(in_ptr, self._out_ptrs[bi], self.bucket_elems[bi], self.scale))
            inflight.append((packed, keep))
        t_wait0 = time.perf_counter()
        for t in tickets:
            self.rdma.wait(t)
        t_end = time.perf_counter()
        busy1, bytes1, _ = self.rdma.async_stats()
        del inflight
        out_flat = []
        for bi, bucket in enumerate(self.buckets):
            off = 0
            red = self._outs[bi]
            for k, sh, sz, dt in bucket:
                sl = red[off: off + sz].reshape(sh)
                if dt != mx.bfloat16:
                    sl = sl.astype(dt)
                out_flat.append((k, sl))
                off += sz
        stats = {
            "submit_phase_sec": t_wait0 - t_submit0,
            "exposed_wait_sec": t_end - t_wait0,
            "rdma_busy_sec": busy1 - busy0,
            "bytes": int(bytes1 - bytes0),
        }
        return tree_unflatten(out_flat), stats


def _make_update_fn(model: nn.Module, opt: Any, compiled: bool):
    """AdamW update, optionally `mx.compile`-fused over (model.state, opt.state)."""
    if not compiled:
        def _upd(grads):
            opt.update(model, grads)
        return _upd
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def _upd_c(grads):
        opt.update(model, grads)

    return _upd_c


def _train_phase(
    model: nn.Module,
    opt: Any,
    vg: Any,
    next_batch: Any,
    steps: int,
    warmup: int,
    is_ddp: bool,
    ddp_impl: str,
    rdma: Any,
    bucket_mib: float,
    compiled_update: bool,
) -> dict:
    """Run warmup + timed steps; returns timing / sync / power stats (per node)."""
    ddp = None
    if is_ddp and ddp_impl == "overlap":
        ddp = OverlappedBucketDDP(model.trainable_parameters(), rdma, world_size=2, bucket_mib=bucket_mib)
    update = _make_update_fn(model, opt, compiled_update)

    def one_step(rec: dict | None):
        batch = next_batch()
        l, g = vg(model, *batch)
        if is_ddp and ddp_impl == "legacy":
            mx.eval(l, g)
            g, s_sec, g_b = all_reduce_grads_bucketed(g, rdma_grp=rdma, world_size=2)
            if rec is not None:
                rec["exposed"].append(s_sec)
                rec["busy"].append(s_sec)
                rec["bytes"] = g_b
        elif ddp is not None:
            g, st = ddp.sync(g, extra_eval=[l])
            if rec is not None:
                rec["exposed"].append(st["exposed_wait_sec"])
                rec["busy"].append(st["rdma_busy_sec"])
                rec["submit"].append(st["submit_phase_sec"])
                rec["bytes"] = st["bytes"]
        else:
            mx.eval(l, g)
        update(g)
        mx.eval(model.parameters(), opt.state)
        return l

    for _ in range(warmup):
        one_step(None)
    if rdma is not None:
        rdma.barrier()
    rec = {"exposed": [], "busy": [], "submit": [], "bytes": 0}
    losses = []
    with SiliconTelemetryMonitor() as mon:
        mx.synchronize()
        mon.begin()
        t0 = time.perf_counter()
        for _ in range(steps):
            l = one_step(rec)
            losses.append(float(l.item()))
        mx.synchronize()
        dt = time.perf_counter() - t0
        tel = mon.end()
    out = {
        "train_sec": dt,
        "losses": losses,
        "gpu_watts": float(tel.get("gpu_watts", 0.0)),
        "gpu_joules": float(tel.get("gpu_joules", 0.0)),
        "cpu_watts": float(tel.get("cpu_watts", 0.0)) if isinstance(tel.get("cpu_watts", 0.0), (int, float)) else 0.0,
        "mlx_peak_mib": float(tel.get("mlx_peak_mib", 0.0)),
        "grad_bytes": int(rec["bytes"]),
        "num_buckets": ddp.num_buckets if ddp is not None else (1 if is_ddp else 0),
    }
    if is_ddp and rec["exposed"]:
        mean_busy = float(np.mean(rec["busy"]))
        max_exp_ms = 1000.0 * float(np.max(rec["exposed"]))
        out.update({
            "mean_rdma_exposed_ms": 1000.0 * float(np.mean(rec["exposed"])),
            "max_rdma_exposed_ms": max_exp_ms,
            "dvfs_safe_lt_6ms": bool(max_exp_ms < 6.0),
            "rdma_exposed_pct": 100.0 * sum(rec["exposed"]) / max(1e-9, dt),
            "mean_rdma_busy_ms": 1000.0 * mean_busy,
            "rdma_effective_gbs": (rec["bytes"] / max(1e-9, mean_busy)) / 1e9,
            "rdma_overlap_pct": 100.0 * (1.0 - float(np.sum(rec["exposed"])) / max(1e-9, float(np.sum(rec["busy"])))) if ddp is not None else 0.0,
            "mean_submit_phase_ms": 1000.0 * float(np.mean(rec["submit"])) if rec["submit"] else 0.0,
        })
    return out


def _lora_workload(
    model_name: str,
    rank: int,
    world_size: int,
    is_ddp: bool,
    ddp_impl: str,
    rdma: Any,
    bucket_mib: float,
    compiled_update: bool,
    steps: int,
    batch_per_node: int,
    seq_len: int,
    lora_rank: int,
    base_params: float,
    fused_metal4: bool = False,
) -> dict:
    path = MODELS_CACHE / model_name
    if not path.exists():
        raise FileNotFoundError(f"model not cached: {model_name}")
    t_load = time.perf_counter()
    model, tokenizer = load(str(path))
    if fused_metal4:
        from metal4_fused_kernels import attach_fused_lora_adapters

        n_lora = attach_fused_lora_adapters(
            model, rank=lora_rank, alpha=2.0 * lora_rank, dx_mode="dequant", fuse_mlp_swiglu=True
        )
    else:
        n_lora = attach_lora_adapters(model, rank=lora_rank, alpha=2.0 * lora_rank)
    mx.eval(model.parameters())
    load_sec = time.perf_counter() - t_load
    trainable_params = sum(int(v.size) for _, v in tree_flatten(model.trainable_parameters()))
    weight_gib = sum(int(v.nbytes) for _, v in tree_flatten(model.parameters())) / 1024**3

    cal_text = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")[:250_000]
    tok_ids = np.array(tokenizer.encode(cal_text), dtype=np.int32)
    rng = np.random.default_rng(100 + rank * 997)
    opt = optim.AdamW(learning_rate=2e-4, weight_decay=0.01)

    def lora_loss(m, x_in, y_tgt):
        logits = m(x_in)
        return nn.losses.cross_entropy(logits, y_tgt, reduction="mean")

    vg = nn.value_and_grad(model, lora_loss)

    def next_batch():
        starts = rng.integers(0, len(tok_ids) - seq_len - 2, size=batch_per_node)
        mat = np.stack([tok_ids[s: s + seq_len + 1] for s in starts], axis=0)
        return mx.array(mat[:, :-1], dtype=mx.int32), mx.array(mat[:, 1:], dtype=mx.int32)

    ph = _train_phase(model, opt, vg, next_batch, steps, 2, is_ddp, ddp_impl, rdma, bucket_mib, compiled_update)
    toks_node = steps * batch_per_node * seq_len
    node_tflops = 4.1 * base_params * toks_node / ph["train_sec"] / 1e12
    res = {
        "model": model_name,
        "world_size": world_size,
        "ddp_impl": ddp_impl if is_ddp else "none",
        "fused_metal4": bool(fused_metal4),
        "compiled_adamw": compiled_update,
        "lora_rank": lora_rank,
        "lora_modules": n_lora,
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "weights_gib": round(weight_gib, 2),
        "load_sec": round(load_sec, 1),
        "grad_bucket_mib": round(ph["grad_bytes"] / 1024**2, 2),
        "num_buckets": ph["num_buckets"],
        "steps": steps,
        "global_batch_tokens": batch_per_node * seq_len * world_size,
        "train_sec": round(ph["train_sec"], 3),
        "step_ms": round(1000.0 * ph["train_sec"] / steps, 2),
        "cluster_train_tok_per_sec": round(toks_node * world_size / ph["train_sec"], 1),
        "node_tflops": round(node_tflops, 2),
        "loss_start": round(ph["losses"][0], 4),
        "loss_end": round(ph["losses"][-1], 4),
        "node_gpu_watts": round(ph["gpu_watts"], 2),
        "node_gpu_joules": round(ph["gpu_joules"], 2),
        "mlx_peak_gib": round(ph["mlx_peak_mib"] / 1024, 2),
    }
    for k in ("mean_rdma_exposed_ms", "max_rdma_exposed_ms", "rdma_exposed_pct", "mean_rdma_busy_ms", "rdma_effective_gbs", "rdma_overlap_pct", "mean_submit_phase_ms"):
        if k in ph:
            res[k] = round(ph[k], 3)
    if "dvfs_safe_lt_6ms" in ph:
        res["dvfs_safe_lt_6ms"] = bool(ph["dvfs_safe_lt_6ms"])
    del model, opt, vg
    _free_all()
    return res


def _native_workload(
    world_size: int,
    is_ddp: bool,
    ddp_impl: str,
    rdma: Any,
    bucket_mib: float,
    compiled_update: bool,
    steps: int,
    fused_metal4: bool = False,
) -> dict:
    cfg_big = SiliconNativeConfig(
        vocab_size=32000,
        hidden_size=1280,
        intermediate_size=3584,
        num_heads=20,
        num_kv_heads=4,
        head_dim=64,
        num_prelude_layers=2,
        num_core_layers=4,
        core_loops=2,
        num_coda_layers=2,
        parallel_block=True,
        sync_every=2,
        mtp_heads=4,
        use_2bit_qat=True,
    )
    mx.random.seed(1234)
    nat_model = SiliconNativeLM(cfg_big)
    nat_model.set_dtype(mx.bfloat16)
    mx.eval(nat_model.parameters())
    nat_params = sum(int(v.size) for _, v in tree_flatten(nat_model.parameters()))
    nat_opt = optim.AdamW(learning_rate=3e-4)

    if fused_metal4:
        from metal4_fused_kernels import fused_loss_with_mtp

        def nat_loss(m, b):
            tot, _main = fused_loss_with_mtp(m, b, mtp_weight=0.35)
            return tot
    else:
        def nat_loss(m, b):
            tot, _main = m.loss_with_mtp(b, mtp_weight=0.35)
            return tot

    vg = nn.value_and_grad(nat_model, nat_loss)
    nat_bsz, nat_seq = 8, 512

    def next_batch():
        return (mx.random.randint(0, 32000, (nat_bsz, nat_seq + 1)).astype(mx.int32),)

    ph = _train_phase(nat_model, nat_opt, vg, next_batch, steps, 2, is_ddp, ddp_impl, rdma, bucket_mib, compiled_update)
    toks_node = steps * nat_bsz * nat_seq
    eff_params = nat_params + (4 * (4 * 1280 * 1280 + 3 * 1280 * 3584))
    node_tflops = 6.0 * eff_params * toks_node / ph["train_sec"] / 1e12
    res = {
        "model": "SiliconNativeLM-FullParam-2BitQAT-MTP4",
        "world_size": world_size,
        "ddp_impl": ddp_impl if is_ddp else "none",
        "fused_metal4": bool(fused_metal4),
        "compiled_adamw": compiled_update,
        "physical_params_m": round(nat_params / 1e6, 2),
        "effective_params_m": round(eff_params / 1e6, 2),
        "grad_bucket_mib": round(ph["grad_bytes"] / 1024**2, 2),
        "num_buckets": ph["num_buckets"],
        "steps": steps,
        "global_batch_tokens": nat_bsz * nat_seq * world_size,
        "train_sec": round(ph["train_sec"], 3),
        "step_ms": round(1000.0 * ph["train_sec"] / steps, 2),
        "cluster_train_tok_per_sec": round(toks_node * world_size / ph["train_sec"], 1),
        "node_tflops": round(node_tflops, 2),
        "loss_start": round(ph["losses"][0], 4),
        "loss_end": round(ph["losses"][-1], 4),
        "node_gpu_watts": round(ph["gpu_watts"], 2),
        "node_gpu_joules": round(ph["gpu_joules"], 2),
        "mlx_peak_gib": round(ph["mlx_peak_mib"] / 1024, 2),
    }
    for k in ("mean_rdma_exposed_ms", "max_rdma_exposed_ms", "rdma_exposed_pct", "mean_rdma_busy_ms", "rdma_effective_gbs", "rdma_overlap_pct", "mean_submit_phase_ms"):
        if k in ph:
            res[k] = round(ph[k], 3)
    if "dvfs_safe_lt_6ms" in ph:
        res["dvfs_safe_lt_6ms"] = bool(ph["dvfs_safe_lt_6ms"])
    del nat_model, nat_opt, vg
    _free_all()
    return res


def _worker_benchmark(
    mode: str,
    ddp_impl: str = "overlap",
    bucket_mib: float = 64.0,
    workloads: str = "lora7b,native",
    compiled_update: bool | None = None,
    lora_steps: int = 12,
    native_steps: int = 16,
    llama70b_steps: int = 4,
    fused_metal4: bool = False,
) -> None:
    _enable_metal_wired_residency()
    is_ddp = (mode == "ddp2")
    rdma = _load_silicon_rdma_group() if is_ddp else None
    rank = rdma.rank() if rdma is not None else 0
    world_size = 2 if is_ddp else 1
    if compiled_update is None:
        compiled_update = (ddp_impl != "legacy")
    out: dict[str, Any] = {
        "rank": rank,
        "ddp_impl": ddp_impl if is_ddp else "none",
        "bucket_mib": bucket_mib,
        "fused_metal4": bool(fused_metal4),
    }
    wl = [w.strip() for w in workloads.split(",") if w.strip()]
    if "lora7b" in wl:
        q7 = "Qwen2.5-7B-Instruct-4bit" if (MODELS_CACHE / "Qwen2.5-7B-Instruct-4bit").exists() else "Llama-3.2-1B-Instruct-4bit"
        out["lora_7b"] = _lora_workload(
            q7, rank, world_size, is_ddp, ddp_impl, rdma, bucket_mib, compiled_update,
            steps=lora_steps, batch_per_node=4, seq_len=512, lora_rank=64,
            base_params=7.61e9 if "7B" in q7 else 1.24e9,
            fused_metal4=fused_metal4,
        )
        if rdma is not None:
            rdma.barrier()
    if "native" in wl:
        out["native_fullparam"] = _native_workload(
            world_size, is_ddp, ddp_impl, rdma, bucket_mib, compiled_update, native_steps,
            fused_metal4=fused_metal4,
        )
        if rdma is not None:
            rdma.barrier()
    if "llama70b" in wl:
        out["llama70b_qlora"] = _lora_workload(
            "Llama-3.3-70B-Instruct-4bit", rank, world_size, is_ddp, ddp_impl, rdma, bucket_mib, compiled_update,
            steps=llama70b_steps, batch_per_node=2, seq_len=512, lora_rank=16, base_params=70.55e9,
            fused_metal4=fused_metal4,
        )
        if rdma is not None:
            rdma.barrier()
    print("DDP_TRAIN_JSON:" + json.dumps(out), flush=True)
    if rdma is not None:
        rdma.barrier()
        rdma.close()


def run_distributed_training_benchmark() -> dict[str, Any]:
    # 1. Single-node baseline
    print("=== [1/2] Single-Node M5 Max Training Baseline (LoRA 7B + Full-Param SiliconNativeLM QAT+MTP4) ===", flush=True)
    p1 = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker-mode", "single"],
        check=True, capture_output=True, text=True,
    )
    single_res = None
    for line in p1.stdout.splitlines():
        if line.startswith("DDP_TRAIN_JSON:"):
            single_res = json.loads(line.split("DDP_TRAIN_JSON:", 1)[1])
    assert single_res is not None, f"Missing single output:\n{p1.stdout}\n{p1.stderr}"
    print(f"  1N LoRA 7B:       {single_res['lora_7b']['cluster_train_tok_per_sec']} tok/s | {single_res['lora_7b']['node_tflops']} TFLOPS | {single_res['lora_7b']['node_gpu_watts']}W", flush=True)
    print(f"  1N SiliconNative: {single_res['native_fullparam']['cluster_train_tok_per_sec']} tok/s | {single_res['native_fullparam']['node_tflops']} TFLOPS | {single_res['native_fullparam']['node_gpu_watts']}W", flush=True)

    # 2. Live 2-Node 3x TB5 Silicon3RailRDMA Distributed Training
    print("\n=== [2/2] 2-Node 3x TB5 (240 Gbps) Silicon3RailRDMA DDP Training ===", flush=True)
    subprocess.run(
        ["scp", "-q", str(Path(__file__).resolve()), f"{STUDIO2_SSH}:~/Desktop/appleai/silicon_llm/{Path(__file__).name}"],
        check=True,
    )
    STUDIO1_LAN_IP, STUDIO2_LAN_IP = _cluster_ips()
    hf = {
        "backend": "jaccl",
        "envs": ["MLX_METAL_FAST_SYNCH=1", "SILICON_RDMA_DEVICES=" + ",".join(RDMA_RAILS)],
        "hosts": [
            {"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, RDMA_RAILS]},
            {"ssh": STUDIO2_SSH, "ips": [STUDIO2_LAN_IP], "rdma": [RDMA_RAILS, None]},
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(hf, f); hf_path = f.name
    mlx_launch = str(Path(sys.executable).parent / "mlx.launch")
    try:
        p2 = subprocess.run(
            [mlx_launch, "--hostfile", hf_path, "--starting-port", "32910", "--cwd", str(ROOT), "--python", sys.executable, "--", Path(__file__).name, "--worker-mode", "ddp2"],
            check=True, capture_output=True, text=True,
        )
    finally:
        Path(hf_path).unlink(missing_ok=True)

    ranks = {}
    for line in p2.stdout.splitlines():
        if line.startswith("DDP_TRAIN_JSON:"):
            obj = json.loads(line.split("DDP_TRAIN_JSON:", 1)[1])
            ranks[int(obj["rank"])] = obj
    assert 0 in ranks and 1 in ranks, f"Missing ranks:\n{p2.stdout}\n{p2.stderr}"

    combined = {}
    for key in ("lora_7b", "native_fullparam"):
        r0 = ranks[0][key]
        r1 = ranks[1][key]
        s0 = single_res[key]
        cw = round(r0["node_gpu_watts"] + r1["node_gpu_watts"], 2)
        ctflops = round(r0["node_tflops"] + r1["node_tflops"], 2)
        scaling = round(r0["cluster_train_tok_per_sec"] / max(1e-6, s0["cluster_train_tok_per_sec"]), 3)
        eff_pct = round(100.0 * scaling / 2.0, 1)
        combined[key] = {
            **r0,
            "single_node_tok_per_sec": s0["cluster_train_tok_per_sec"],
            "scaling_factor_2n": scaling,
            "scaling_efficiency_pct": eff_pct,
            "cluster_tflops": ctflops,
            "cluster_nax_util_pct": round(100.0 * ctflops / 121.84, 1),
            "cluster_gpu_watts": cw,
        }
        print(
            f"  2N 3xTB5 {key:16s}: {r0['cluster_train_tok_per_sec']:7.1f} tok/s ({scaling:.2f}x = {eff_pct:.1f}% scaling!) | "
            f"NAX={ctflops:5.1f} TFLOPS ({combined[key]['cluster_nax_util_pct']:.1f}%) | "
            f"Bucket={r0['grad_bucket_mib']:.1f} MiB @ {r0['rdma_effective_gbs']:.2f} GB/s ({r0['mean_rdma_sync_ms']:.2f} ms, {r0['rdma_sync_pct']:.1f}% time) | "
            f"{cw:.1f}W",
            flush=True,
        )

    out_path = RESULTS_DIR / "distributed_training_report.json"
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fabric": "3x 80 Gbps Thunderbolt 5 Lock-Free Silicon3RailRDMA (240 Gbps)",
        "single_node": single_res,
        "two_node_3xtb5": combined,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return payload


def _launch_2node(script_args: list[str], port: int, timeout: int = 1800) -> subprocess.CompletedProcess:
    STUDIO1_LAN_IP, STUDIO2_LAN_IP = _cluster_ips()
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
    try:
        return subprocess.run(
            [mlx_launch, "--hostfile", hf_path, "--starting-port", str(port), "--cwd", str(ROOT),
             "--python", sys.executable, "--", *script_args],
            check=False, capture_output=True, text=True, timeout=timeout,
        )
    finally:
        Path(hf_path).unlink(missing_ok=True)


def _parse_tagged(stdout: str, tag: str) -> dict[int, dict]:
    out = {}
    for line in stdout.splitlines():
        if line.startswith(tag):
            obj = json.loads(line.split(tag, 1)[1])
            out[int(obj.get("rank", 0))] = obj
    return out


def sync_files_to_studio2() -> None:
    for rel in ("distributed_trainer.py", "metal4_fused_kernels.py", "silicon_rdma.py", "native/libsilicon_rdma.dylib"):
        p = ROOT / rel
        if p.exists():
            subprocess.run(
                ["scp", "-q", str(p), f"{STUDIO2_SSH}:~/Desktop/appleai/silicon_llm/{rel}"],
                check=True,
            )


ASYNC_REPORT = RESULTS_DIR / "rdma_async_ddp_report.json"


def _load_report() -> dict:
    if ASYNC_REPORT.exists():
        try:
            return json.loads(ASYNC_REPORT.read_text())
        except Exception:
            return {}
    return {}


def _save_report(rep: dict) -> None:
    rep["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ASYNC_REPORT.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


def run_async_ddp_benchmark(stages: list[str], bucket_mib: float = 64.0, bulk_chunk: int = 0) -> dict:
    """Live BEFORE (v3.0.0 sync) vs AFTER (pipelined async overlapped DDP) on 2-node 3x TB5."""
    rep = _load_report()
    rep.setdefault("fabric", "3x 80 Gbps Thunderbolt 5 Silicon3RailRDMA (240 Gbps = 30 GB/s theoretical, 27.71 GB/s measured ceiling)")
    base_path = RESULTS_DIR / "distributed_training_report.json"
    if base_path.exists() and "v300_baseline" not in rep:
        b = json.loads(base_path.read_text())
        rep["v300_baseline"] = {
            k: {kk: b["two_node_3xtb5"][k].get(kk) for kk in (
                "cluster_train_tok_per_sec", "scaling_efficiency_pct", "cluster_tflops", "grad_bucket_mib",
                "rdma_effective_gbs", "mean_rdma_sync_ms", "rdma_sync_pct", "single_node_tok_per_sec")}
            for k in ("lora_7b", "native_fullparam") if k in b.get("two_node_3xtb5", {})
        }
    if any(s in stages for s in ("verify", "bulk", "ddp_legacy", "ddp_overlap", "ddp70b")):
        sync_files_to_studio2()
    chunk_args = ["--bulk-chunk", str(bulk_chunk)] if bulk_chunk else []

    if "verify" in stages:
        print("=== Bulk/async BF16 parity gate (2-node) ===", flush=True)
        p = _launch_2node(["silicon_rdma.py", "--verify", "--bulk-verify", *chunk_args], 32930, timeout=900)
        ranks = _parse_tagged(p.stdout, "BULK_VERIFY_JSON:")
        if p.returncode != 0 or 0 not in ranks or 1 not in ranks:
            print(p.stdout[-4000:], p.stderr[-4000:], flush=True)
        rep["correctness_gate"] = {
            "returncode": p.returncode,
            "legacy_verify_pass": "[PASS] Bit-exact all_sum" in p.stdout,
            "bulk_async_pass": bool(ranks) and all(r.get("ok") for r in ranks.values()) and len(ranks) == 2,
            "rank0": ranks.get(0),
            "rank1_ok": ranks.get(1, {}).get("ok"),
        }
        _save_report(rep)
        print(json.dumps({k: v for k, v in rep["correctness_gate"].items() if k != "rank0"}), flush=True)

    if "bulk" in stages:
        print("=== Raw bulk BF16 all_sum sweep: old vs new (2-node) ===", flush=True)
        p = _launch_2node(["silicon_rdma.py", "--bulk-bench", *chunk_args], 32950, timeout=900)
        ranks = _parse_tagged(p.stdout, "BULK_BENCH_JSON:")
        if 0 not in ranks:
            print(p.stderr[-1000:], flush=True)
        rep["bulk_bf16_sweep"] = {"bulk_chunk_bytes": bulk_chunk or 512 * 1024, "rank0": ranks.get(0), "rank1": ranks.get(1)}
        _save_report(rep)
        if 0 in ranks:
            for row in ranks[0].get("rows", []):
                print(
                    f"  {row['size_mib']:6.1f} MiB | old {row['old_v300_trainer_path']['gbs']:5.2f} -> "
                    f"new sync {row['new_bulk_sync_fused_scale']['gbs']:5.2f} / async {row['new_async_submit_wait']['gbs']:5.2f} GB/s "
                    f"({row['new_bulk_sync_fused_scale']['pct_of_27p71_wire']:.1f}% wire)",
                    flush=True,
                )

    def _run_single(workloads: str, key: str) -> None:
        print(f"=== Single-node baseline ({workloads}) ===", flush=True)
        p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-mode", "single", "--workloads", workloads],
            check=False, capture_output=True, text=True, timeout=3600,
        )
        r = _parse_tagged(p.stdout, "DDP_TRAIN_JSON:")
        if 0 not in r:
            print(p.stdout[-3000:], p.stderr[-4000:], flush=True)
            raise RuntimeError("single-node run failed")
        rep.setdefault(key, {}).update({k: v for k, v in r[0].items() if k not in ("rank", "ddp_impl", "bucket_mib")})
        _save_report(rep)
        for wk, v in r[0].items():
            if isinstance(v, dict):
                print(f"  1N {wk}: {v.get('cluster_train_tok_per_sec')} tok/s | {v.get('node_tflops')} TFLOPS | {v.get('node_gpu_watts')}W", flush=True)

    def _run_ddp(impl: str, workloads: str, key: str, port: int) -> None:
        print(f"=== 2-node 3x TB5 DDP impl={impl} ({workloads}) ===", flush=True)
        p = _launch_2node(
            [Path(__file__).name, "--worker-mode", "ddp2", "--ddp-impl", impl, "--bucket-mib", str(bucket_mib), "--workloads", workloads],
            port, timeout=3600,
        )
        r = _parse_tagged(p.stdout, "DDP_TRAIN_JSON:")
        if 0 not in r or 1 not in r:
            print(p.stdout[-3000:], p.stderr[-5000:], flush=True)
            raise RuntimeError(f"ddp2 {impl} failed")
        rep.setdefault(key, {})
        for wk, v0 in r[0].items():
            if not isinstance(v0, dict):
                continue
            v1 = r[1][wk]
            rep[key][wk] = {**v0, "rank1": {k: v1.get(k) for k in ("cluster_train_tok_per_sec", "node_tflops", "node_gpu_watts", "rdma_effective_gbs", "rdma_exposed_pct", "loss_end")},
                            "cluster_tflops": round(v0["node_tflops"] + v1["node_tflops"], 2),
                            "cluster_gpu_watts": round(v0["node_gpu_watts"] + v1["node_gpu_watts"], 2)}
        _save_report(rep)
        for wk, v0 in r[0].items():
            if isinstance(v0, dict):
                print(
                    f"  2N {impl:7s} {wk}: {v0.get('cluster_train_tok_per_sec')} tok/s | "
                    f"cluster {rep[key][wk]['cluster_tflops']} TFLOPS | "
                    f"RDMA {v0.get('rdma_effective_gbs')} GB/s | exposed {v0.get('rdma_exposed_pct')}% ({v0.get('mean_rdma_exposed_ms')} ms)",
                    flush=True,
                )

    if "single" in stages:
        _run_single("lora7b,native", "single_node")
    if "ddp_legacy" in stages:
        _run_ddp("legacy", "lora7b,native", "two_node_legacy_sync", 32970)
    if "ddp_overlap" in stages:
        _run_ddp("overlap", "lora7b,native", "two_node_overlap_async", 32990)
    if "single70b" in stages:
        _run_single("llama70b", "single_node")
    if "ddp70b" in stages:
        _run_ddp("overlap", "llama70b", "two_node_overlap_async", 33010)

    # Derived scaling summary
    summ = {}
    single = rep.get("single_node", {})
    for wk in ("lora_7b", "native_fullparam", "llama70b_qlora"):
        s = single.get(wk)
        for impl_key in ("two_node_legacy_sync", "two_node_overlap_async"):
            d = rep.get(impl_key, {}).get(wk)
            if not s or not d:
                continue
            sc = d["cluster_train_tok_per_sec"] / max(1e-9, s["cluster_train_tok_per_sec"])
            summ.setdefault(wk, {})[impl_key] = {
                "cluster_tok_per_sec": d["cluster_train_tok_per_sec"],
                "single_node_tok_per_sec": s["cluster_train_tok_per_sec"],
                "scaling_factor_2n": round(sc, 3),
                "scaling_efficiency_pct": round(50.0 * sc, 1),
                "cluster_tflops": d.get("cluster_tflops"),
                "cluster_nax_util_pct": round(100.0 * d.get("cluster_tflops", 0.0) / 121.84, 1),
                "rdma_effective_gbs": d.get("rdma_effective_gbs"),
                "rdma_pct_of_27p71_wire": round(100.0 * d.get("rdma_effective_gbs", 0.0) / 27.71, 1),
                "rdma_exposed_pct_of_step": d.get("rdma_exposed_pct"),
                "mean_rdma_exposed_ms": d.get("mean_rdma_exposed_ms"),
                "num_buckets": d.get("num_buckets"),
                "cluster_gpu_watts": d.get("cluster_gpu_watts"),
            }
    rep["summary"] = summ
    _save_report(rep)
    print(f"Saved {ASYNC_REPORT}", flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-mode", default=None, choices=["single", "ddp2"])
    ap.add_argument("--ddp-impl", default="overlap", choices=["legacy", "overlap"])
    ap.add_argument("--bucket-mib", type=float, default=64.0)
    ap.add_argument("--workloads", default="lora7b,native")
    ap.add_argument("--no-compile-update", action="store_true")
    ap.add_argument("--fused-metal4", action="store_true", help="enable Metal 4 fused LoRA/SwiGLU/STE-2bit kernels")
    ap.add_argument("--lora-steps", type=int, default=12)
    ap.add_argument("--native-steps", type=int, default=16)
    ap.add_argument("--legacy-v300-report", action="store_true", help="run the original v3.0.0 benchmark flow")
    ap.add_argument("--stages", default="verify,bulk,single,ddp_legacy,ddp_overlap",
                    help="comma list of: verify,bulk,single,ddp_legacy,ddp_overlap,single70b,ddp70b")
    ap.add_argument("--bulk-chunk", type=int, default=0)
    args = ap.parse_args()
    if args.worker_mode:
        _worker_benchmark(
            args.worker_mode,
            ddp_impl=args.ddp_impl,
            bucket_mib=args.bucket_mib,
            workloads=args.workloads,
            compiled_update=(False if args.no_compile_update else None),
            lora_steps=args.lora_steps,
            native_steps=args.native_steps,
            fused_metal4=args.fused_metal4,
        )
        return
    if args.legacy_v300_report:
        run_distributed_training_benchmark()
        return
    run_async_ddp_benchmark([x.strip() for x in args.stages.split(",") if x.strip()], bucket_mib=args.bucket_mib, bulk_chunk=args.bulk_chunk)


if __name__ == "__main__":
    main()
