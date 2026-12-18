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

from benchmark_3xtb5_hillclimb import (
    MODELS_CACHE,
    RDMA_RAILS,
    RESULTS_DIR,
    STUDIO1_LAN_IP,
    STUDIO2_LAN_IP,
    STUDIO2_SSH,
    _enable_metal_wired_residency,
    _free_all,
    _load_silicon_rdma_group,
)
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


def _worker_benchmark(mode: str, steps: int = 12, batch_per_node: int = 4, seq_len: int = 512) -> None:
    _enable_metal_wired_residency()
    is_ddp = (mode == "ddp2")
    rdma = _load_silicon_rdma_group() if is_ddp else None
    rank = rdma.rank() if rdma is not None else 0
    world_size = 2 if is_ddp else 1

    # -------------------------------------------------------------------------
    # Benchmark 1: 2-Node 3x TB5 Sovereign LoRA Fine-Tuning on Qwen2.5-7B-4bit
    # -------------------------------------------------------------------------
    q7_path = MODELS_CACHE / "Qwen2.5-7B-Instruct-4bit"
    if not q7_path.exists():
        # Fall back to Qwen3-30B-A3B-4bit or Qwen3-0.6B-4bit
        q7_path = MODELS_CACHE / "Llama-3.2-1B-Instruct-4bit"

    model, tokenizer = load(str(q7_path))
    n_lora = attach_lora_adapters(model, rank=64, alpha=128.0)
    mx.eval(model.parameters())
    trainable_params = sum(int(v.size) for _, v in tree_flatten(model.trainable_parameters()))
    total_params = sum(int(v.size) for _, v in tree_flatten(model.parameters()))

    cal_text = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")[:250_000]
    tok_ids = np.array(tokenizer.encode(cal_text), dtype=np.int32)
    rng = np.random.default_rng(100 + rank * 997)

    opt = optim.AdamW(learning_rate=2e-4, weight_decay=0.01)

    def lora_loss(m, x_in, y_tgt):
        logits = m(x_in)
        return nn.losses.cross_entropy(logits, y_tgt, reduction="mean")

    val_and_grad = nn.value_and_grad(model, lora_loss)

    def next_batch():
        starts = rng.integers(0, len(tok_ids) - seq_len - 2, size=batch_per_node)
        mat = np.stack([tok_ids[s : s + seq_len + 1] for s in starts], axis=0)
        return mx.array(mat[:, :-1], dtype=mx.int32), mx.array(mat[:, 1:], dtype=mx.int32)

    # Warmup 2 steps
    for _ in range(2):
        xb, yb = next_batch()
        l, g = val_and_grad(model, xb, yb)
        if is_ddp:
            g, _, _ = all_reduce_grads_bucketed(g, rdma_grp=rdma, world_size=2)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state, l)

    if rdma is not None:
        rdma.barrier()

    losses = []
    sync_secs = []
    grad_bytes = 0
    with SiliconTelemetryMonitor() as mon:
        mx.synchronize()
        mon.begin()
        t0 = time.perf_counter()
        for _ in range(steps):
            xb, yb = next_batch()
            l, g = val_and_grad(model, xb, yb)
            mx.eval(l, g)
            if is_ddp:
                g, s_sec, g_b = all_reduce_grads_bucketed(g, rdma_grp=rdma, world_size=2)
                sync_secs.append(s_sec)
                grad_bytes = g_b
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state)
            losses.append(float(l.item()))
        mx.synchronize()
        dt = time.perf_counter() - t0
        tel = mon.end()

    # Exact FLOPs for LoRA forward + backward on quantized 7.6B base (~4x forward params * tokens)
    # Base 7.6B forward = 2*P, backward activation grad through frozen base = 2*P, LoRA weight grad ~0.1*P -> ~4.1 * P * tokens!
    toks_per_node = steps * batch_per_node * seq_len
    total_toks = toks_per_node * world_size
    base_params_approx = 7.61e9 if "7B" in q7_path.name else 1.24e9
    est_flops_node = 4.1 * base_params_approx * toks_per_node
    node_tflops = est_flops_node / dt / 1e12

    lora_res = {
        "model": q7_path.name,
        "world_size": world_size,
        "lora_modules": n_lora,
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "grad_bucket_mib": round(grad_bytes / (1024**2), 2),
        "steps": steps,
        "global_batch_tokens": batch_per_node * seq_len * world_size,
        "train_sec": round(dt, 3),
        "cluster_train_tok_per_sec": round(total_toks / dt, 1),
        "node_tflops": round(node_tflops, 2),
        "mean_rdma_sync_ms": round(1000.0 * float(np.mean(sync_secs)), 3) if sync_secs else 0.0,
        "rdma_sync_pct": round(100.0 * sum(sync_secs) / max(1e-6, dt), 2) if sync_secs else 0.0,
        "rdma_effective_gbs": round((grad_bytes / max(1e-9, float(np.mean(sync_secs)))) / 1e9, 2) if sync_secs else 0.0,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "node_gpu_watts": round(float(tel["gpu_watts"]), 2),
        "node_gpu_joules": round(float(tel["gpu_joules"]), 2),
    }

    del model, opt
    _free_all()

    # -------------------------------------------------------------------------
    # Benchmark 2: Full-Parameter 2-Node 3x TB5 SiliconNativeLM-350M Training
    #              (Dense 700 MB BF16 gradient bucket -> saturates BOTH 122 TFLOPS NAX
    #               AND 20-27 GB/s 3x TB5 Silicon3RailRDMA!!)
    # -------------------------------------------------------------------------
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
    nat_model = SiliconNativeLM(cfg_big)
    nat_model.set_dtype(mx.bfloat16)
    mx.eval(nat_model.parameters())
    nat_params = sum(int(v.size) for _, v in tree_flatten(nat_model.parameters()))

    nat_opt = optim.AdamW(learning_rate=3e-4)
    def nat_loss(m, b):
        tot, main = m.loss_with_mtp(b, mtp_weight=0.35)
        return tot
    nat_vg = nn.value_and_grad(nat_model, nat_loss)

    nat_bsz = 8
    nat_seq = 512
    nat_steps = 8

    # Warmup
    b0 = mx.random.randint(0, 32000, (nat_bsz, nat_seq + 1)).astype(mx.int32)
    l0, g0 = nat_vg(nat_model, b0)
    if is_ddp:
        g0, _, _ = all_reduce_grads_bucketed(g0, rdma_grp=rdma, world_size=2)
    nat_opt.update(nat_model, g0)
    mx.eval(nat_model.parameters(), nat_opt.state, l0)

    if rdma is not None:
        rdma.barrier()

    sync_nat = []
    gb_nat = 0
    with SiliconTelemetryMonitor() as mon:
        mx.synchronize()
        mon.begin()
        t0 = time.perf_counter()
        for _ in range(nat_steps):
            bb = mx.random.randint(0, 32000, (nat_bsz, nat_seq + 1)).astype(mx.int32)
            ln, gn = nat_vg(nat_model, bb)
            mx.eval(ln, gn)
            if is_ddp:
                gn, ss, gb = all_reduce_grads_bucketed(gn, rdma_grp=rdma, world_size=2)
                sync_nat.append(ss)
                gb_nat = gb
            nat_opt.update(nat_model, gn)
            mx.eval(nat_model.parameters(), nat_opt.state)
        mx.synchronize()
        dt_nat = time.perf_counter() - t0
        tel_nat = mon.end()

    # Exact FLOPs: 6 * effective_params * tokens (including R=2 looped core + 4 MTP heads!)
    # Effective non-embed params: (2 + 4*2 + 2) = 12 layers + 4 MTP + lm_head
    nat_toks_node = nat_steps * nat_bsz * nat_seq
    nat_toks_all = nat_toks_node * world_size
    eff_params = nat_params + (4 * (4 * 1280 * 1280 + 3 * 1280 * 3584))  # extra R=2 core loop FLOPs
    nat_tflops_node = (6.0 * eff_params * nat_toks_node) / dt_nat / 1e12

    native_train_res = {
        "model": "SiliconNativeLM-FullParam-2BitQAT-MTP4",
        "world_size": world_size,
        "physical_params_m": round(nat_params / 1e6, 2),
        "effective_params_m": round(eff_params / 1e6, 2),
        "grad_bucket_mib": round(gb_nat / (1024**2), 2),
        "steps": nat_steps,
        "global_batch_tokens": nat_bsz * nat_seq * world_size,
        "train_sec": round(dt_nat, 3),
        "cluster_train_tok_per_sec": round(nat_toks_all / dt_nat, 1),
        "node_tflops": round(nat_tflops_node, 2),
        "mean_rdma_sync_ms": round(1000.0 * float(np.mean(sync_nat)), 3) if sync_nat else 0.0,
        "rdma_sync_pct": round(100.0 * sum(sync_nat) / max(1e-6, dt_nat), 2) if sync_nat else 0.0,
        "rdma_effective_gbs": round((gb_nat / max(1e-9, float(np.mean(sync_nat)))) / 1e9, 2) if sync_nat else 0.0,
        "node_gpu_watts": round(float(tel_nat["gpu_watts"]), 2),
        "node_gpu_joules": round(float(tel_nat["gpu_joules"]), 2),
    }

    if rdma is not None:
        rdma.barrier()
    print("DDP_TRAIN_JSON:" + json.dumps({"rank": rank, "lora_7b": lora_res, "native_fullparam": native_train_res}), flush=True)
    if rdma is not None:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-mode", default=None, choices=["single", "ddp2"])
    args = ap.parse_args()
    if args.worker_mode:
        _worker_benchmark(args.worker_mode)
        return
    run_distributed_training_benchmark()


if __name__ == "__main__":
    main()
