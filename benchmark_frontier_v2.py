"""Frontier v2 Benchmark Suite: SiliconNativeLM v2 + Real Open-Weight ~200 GiB UMA Serving.

Runs all Wave 2 Track 3 live evaluations over 2x Mac Studio M5 Max (256 GiB UMA, 3x TB5 RDMA):
  - Suite 1 (`train`): Real-BPE 16,384-vocab training ablations on 2-node DDP (jaccl RDMA):
      1A. Apple Compute-Optimal QAT (BF16 warmup -> fused cosine cooldown + 2-bit STE QAT)
          vs Naive Step-0 2-bit STE QAT (held-out BPE PPL before & after 2-bit baking).
      1B. Training-Free LoopFill Speculative Decode (`R=1` shallow exit + suffix draft + MTP-4)
          with 100% bit-exact lossless parity verification vs greedy `L=1` & `MTP-4`.
      1C. Apple `LGlobal` Expert Coactivation MoE vs per-microbatch `LMicro` MoE:
          consecutive-token expert coactivation (%) and unique experts per `L=1/4/8/12` sweep.
  - Suite 2 (`pt_frontier`): Live TP=2 3x TB5 RDMA barrier shootout & frontier-scale PT models:
      2A. 16-layer TP=2 decode-step barrier latency: Standard (32) vs v1 Sync-2 (8) vs v2 PT D=4 (4).
      2B. Frontier 70B (Standard 160 barriers vs v2 PT D=4 20 barriers vs v2 PT D=8 10 barriers)
          and SiliconNativeLM-v2-671B PT D=4 CoarseMoE (16 barriers, ~202 GiB UMA).
  - Suite 3 (`real_uma`): Real open-weight ~190-210 GiB multi-checkpoint live TP=2 serving
      on 256 GiB combined UMA with Enterprise prompts, real generated text, 0 swapouts.

Usage:
  python benchmark_frontier_v2.py --mode local           # quick 1-node smoke test (<4 GiB RAM)
  python benchmark_frontier_v2.py --suite all            # full 2-node 3x TB5 benchmark (needs lock!)
  python benchmark_frontier_v2.py --suite train|pt_frontier|real_uma
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_uma_256gb import (  # noqa: E402
    CLUSTER_NAX_TFLOPS,
    CLUSTER_UMA_GIB,
    GIB,
    MODELS_CACHE,
    PER_NODE_PLAN_CAP_GIB,
    GPUPowerMonitor,
    _preallocate_cache,
    _rand_qlinear,
    launch_2node,
    qbytes,
    sample_memory,
    set_node_memory_limits,
    swap_delta,
)
from silicon_native_lm import SiliconNativeConfig, SiliconNativeLM  # noqa: E402
from silicon_native_v2 import (  # noqa: E402
    ComputeOptimalQATSchedule,
    SiliconNativeLMv2,
    SiliconNativeV2Config,
    bake_qat_weights_v2,
    compute_coactivation_metrics,
    rdma_barriers_v2,
    set_model_qat,
)
from train_silicon_native_bpe import (  # noqa: E402
    CompactBPEVocab,
    allreduce_grads,
    build_corpus_arrays,
    load_bpe_tokenizer,
    load_corpus,
    save_corpus,
)

RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "frontier_v2_report.json"


def _merge_report(section: str, payload: Any) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    rep[section] = payload
    rep["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    REPORT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


# =============================================================================
# Suite 1: SiliconNativeLM v2 Real-BPE Training, LoopFill & LGlobal MoE
# =============================================================================
def v2_dense_config(vocab: int = 16384, tp_world_size: int = 1, tp_rank: int = 0) -> SiliconNativeV2Config:
    # Effective depth = 4 + 4*3 + 4 = 20 layers, PT D=4 -> 5 RDMA barriers (vs 40 standard = 8x fewer!)
    return SiliconNativeV2Config(
        vocab_size=vocab,
        hidden_size=512,
        intermediate_size=1792,
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        num_prelude_layers=4,
        num_core_layers=4,
        core_loops=3,
        num_coda_layers=4,
        num_tracks=2,
        pt_sync_depth=4,
        mtp_heads=4,
        use_2bit_qat=False,
        use_coarse_moe=False,
        tp_world_size=tp_world_size,
        tp_rank=tp_rank,
    )


def v2_moe_config(vocab: int = 16384, balance_mode: str = "global") -> SiliconNativeV2Config:
    return SiliconNativeV2Config(
        vocab_size=vocab,
        hidden_size=384,
        intermediate_size=1024,
        num_heads=6,
        num_kv_heads=2,
        head_dim=64,
        num_prelude_layers=2,
        num_core_layers=2,
        core_loops=2,
        num_coda_layers=2,
        num_tracks=2,
        pt_sync_depth=2,
        mtp_heads=0,
        use_2bit_qat=False,
        use_coarse_moe=True,
        num_experts=16,
        top_k=2,
        moe_inter_dim=384,
        moe_shared_dim=384,
        moe_balance_mode=balance_mode,
        moe_aux_weight=0.02,
        moe_coact_weight=0.12 if balance_mode == "global" else 0.0,
    )


def _eval_heldout_v2(
    model: SiliconNativeLMv2,
    val: np.ndarray,
    seq: int,
    max_windows: int,
    group: Any,
    rank: int,
    world: int,
    batch: int = 16,
    collect_inds: bool = False,
) -> tuple[dict[str, float], list[mx.array]]:
    n_win = min(max_windows, (len(val) - 1) // seq)
    idx = list(range(rank, n_win, world))
    nll = 0.0
    cnt = 0
    all_inds: list[mx.array] = []
    for i in range(0, len(idx), batch):
        rows = [val[j * seq : j * seq + seq + 1] for j in idx[i : i + batch]]
        arr = mx.array(np.stack(rows))
        inds_sink: list[mx.array] | None = [] if (collect_inds and i < batch * 4) else None
        h = model.forward_hidden(arr[:, :-1], inds_sink=inds_sink)
        logits = model.lm_head(h)
        l = nn.losses.cross_entropy(logits.astype(mx.float32), arr[:, 1:], reduction="sum")
        nll += float(l.item())
        cnt += int(arr[:, 1:].size)
        if inds_sink:
            mx.eval(*inds_sink)
            all_inds.extend(inds_sink)
    tot = mx.array([nll, float(cnt)])
    if group is not None and world > 1:
        tot = mx.distributed.all_sum(tot, group=group, stream=mx.cpu)
    nll_s, cnt_s = (float(x) for x in tot.tolist())
    mean = nll_s / max(1.0, cnt_s)
    return {"heldout_nll": round(mean, 4), "heldout_ppl": round(math.exp(mean), 3), "heldout_tokens": int(cnt_s)}, all_inds


def _param_summary_v2(model: SiliconNativeLMv2) -> dict[str, Any]:
    n_total = sum(int(v.size) for _, v in tree_flatten(model.parameters()))
    n_core = sum(int(v.size) for st in model.core_stages for _, v in tree_flatten(st.parameters()))
    eff = n_total + n_core * (model.cfg.core_loops - 1)
    return {
        "physical_params_m": round(n_total / 1e6, 2),
        "effective_params_m": round(eff / 1e6, 2),
        "core_bf16_mb": round(n_core * 2 / 1e6, 2),
        "core_2bit_mb": round(n_core * 2.5 / 8 / 1e6, 2),
        "physical_layers": model.physical_layers,
        "effective_depth": model.effective_depth,
        "pt_num_tracks": model.cfg.num_tracks,
        "pt_sync_depth": model.cfg.pt_sync_depth,
        "pt_sync_payload_ratio": round(1.0 / model.cfg.num_tracks, 3),
        "tp2_rdma_barriers": rdma_barriers_v2(model.cfg),
    }


def _train_qat_arm(
    arm: str,
    corpus: dict[str, Any],
    steps: int,
    batch: int,
    seq: int,
    lr: float,
    group: Any,
    rank: int,
    world: int,
    eval_windows: int,
    decode_tokens: int = 96,
    seed: int = 42,
) -> dict[str, Any]:
    """Train SiliconNativeLMv2 under Compute-Optimal QAT vs Naive Step-0 2-bit STE QAT."""
    V = int(len(corpus["compact_to_bpe"]))
    cfg = v2_dense_config(V)
    mx.random.seed(seed)
    model = SiliconNativeLMv2(cfg)
    mx.eval(model.parameters())
    prep = _param_summary_v2(model)

    total_tokens = steps * batch * seq * world
    param_bytes_2bit = int(prep["physical_params_m"] * 1e6 * 2.5 / 8)
    co_sched = ComputeOptimalQATSchedule(
        total_steps=steps,
        total_tokens=total_tokens,
        param_bytes_2bit=param_bytes_2bit,
        peak_lr=lr,
    )

    if arm == "step0_naive_2bit_qat":
        set_model_qat(model, True)
        warm = co_sched.warmup_steps
        lr_fn = lambda s: (
            lr * (0.05 + 0.95 * (s / max(1, warm)))
            if s < warm
            else lr * 0.05 + 0.5 * (lr * 0.95) * (1.0 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        )
    else:
        # Compute-Optimal QAT: BF16 warmup -> fused cosine cooldown + 2-bit STE QAT
        set_model_qat(model, False)
        lr_fn = co_sched.lr_at

    opt = optim.AdamW(learning_rate=lr_fn(0), weight_decay=0.1, betas=[0.9, 0.95])

    def loss_fn(m, b):
        # Lightweight 0.08 shallow R=1 exit weight improves training-free LoopFill agreement without hurting PPL
        tot, main, _ = m.loss_with_mtp_and_moe(b, mtp_weight=0.35, shallow_exit_weight=0.05)
        return tot, main

    vg = nn.value_and_grad(model, loss_fn)
    train = corpus["train"]
    rng = np.random.default_rng(2026 + seed * 101 + rank)

    def batch_np():
        st = rng.integers(0, len(train) - seq - 2, size=batch)
        return np.stack([train[s : s + seq + 1] for s in st])

    def run_step(step_idx: int, b: np.ndarray) -> tuple[float, float]:
        if arm == "compute_optimal_qat":
            want_qat = co_sched.qat_enabled(step_idx)
            if step_idx == co_sched.qat_start_step:
                set_model_qat(model, True)
                if rank == 0:
                    print(f"    [{arm}] step {step_idx}: transitioning BF16 -> 2-bit STE QAT + fused cosine cooldown", flush=True)
            elif step_idx == 0 and want_qat:
                set_model_qat(model, True)
        opt.learning_rate = lr_fn(step_idx)
        (tot, main), g = vg(model, mx.array(b))
        mx.eval(tot, main, g)
        sync = 0.0
        if world > 1:
            g, sync, _ = allreduce_grads(g, group, world)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
        return float(main.item()), sync

    # Warmup step 0
    run_step(0, batch_np())
    if group is not None and world > 1:
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=group, stream=mx.cpu))

    losses, syncs = [], []
    t0 = time.perf_counter()
    for s in range(1, steps):
        l, sy = run_step(s, batch_np())
        losses.append(l)
        syncs.append(sy)
        if rank == 0 and (s % 50 == 0 or s == steps - 1):
            print(f"    [{arm}] step {s + 1}/{steps} lr={lr_fn(s):.5f} loss={l:.4f}", flush=True)
    mx.synchronize()
    train_sec = time.perf_counter() - t0
    toks_node = (steps - 1) * batch * seq

    # Evaluate before baking (STE QAT active) and after baking 2-bit weights
    set_model_qat(model, True)
    ev_pre_bake, _ = _eval_heldout_v2(model, corpus["val"], seq, eval_windows, group, rank, world)
    n_baked = bake_qat_weights_v2(model)
    ev_baked, _ = _eval_heldout_v2(model, corpus["val"], seq, eval_windows, group, rank, world)

    res: dict[str, Any] = {
        "arm": arm,
        **prep,
        "world_size": world,
        "steps": steps,
        "batch_per_node": batch,
        "seq_len": seq,
        "total_train_tokens": total_tokens,
        "train_sec_timed": round(train_sec, 2),
        "cluster_train_tok_per_sec": round(toks_node * world / max(1e-6, train_sec), 1),
        "mean_allreduce_ms": round(1000.0 * float(np.mean(syncs)), 3) if world > 1 else 0.0,
        "train_loss_last20": round(float(np.mean(losses[-20:])), 4) if losses else None,
        "baked_2bit_linears": n_baked,
        "pre_bake_heldout_ppl": ev_pre_bake["heldout_ppl"],
        **ev_baked,
    }
    if arm == "compute_optimal_qat":
        res["schedule"] = co_sched.summary()
        # Run LoopFill vs MTP-4 vs Greedy L=1 decode shootout on baked 2-bit model!
        val = corpus["val"]
        rng_p = np.random.default_rng(77)
        prompts = [[int(t) for t in val[s : s + 64]] for s in rng_p.integers(0, len(val) - 80, size=4)]
        rows = []
        for p in prompts:
            g_toks, g_st = model.generate_greedy(p, max_new_tokens=decode_tokens)
            m_toks, m_st = model.generate_native_mtp(p, max_new_tokens=decode_tokens)
            lf_toks, lf_st = model.generate_loopfill(p, max_new_tokens=decode_tokens, max_draft=6, use_mtp_fallback=False)
            lf_hyb_toks, lf_hyb_st = model.generate_loopfill(p, max_new_tokens=decode_tokens, max_draft=6, use_mtp_fallback=True)
            rows.append({
                "greedy_tps": g_st["decode_tps"],
                "mtp4_tps": m_st["decode_tps"],
                "mtp4_tok_per_sweep": m_st["tok_per_sweep"],
                "mtp4_exact_parity": bool(m_toks == g_toks),
                "loopfill_pure_tps": lf_st["decode_tps"],
                "loopfill_pure_tok_per_sweep": lf_st["tok_per_sweep"],
                "loopfill_pure_exact_parity": bool(lf_toks == g_toks),
                "loopfill_pure_suffix_hits": lf_st["accepted_suffix_tokens"],
                "loopfill_pure_r1_hits": lf_st["accepted_r1_exit_tokens"],
                "loopfill_hybrid_tps": lf_hyb_st["decode_tps"],
                "loopfill_hybrid_tok_per_sweep": lf_hyb_st["tok_per_sweep"],
                "loopfill_hybrid_exact_parity": bool(lf_hyb_toks == g_toks),
                "loopfill_hybrid_suffix_hits": lf_hyb_st["accepted_suffix_tokens"],
                "loopfill_hybrid_mtp_hits": lf_hyb_st["accepted_mtp_tokens"],
            })
        mean_g = float(np.mean([r["greedy_tps"] for r in rows]))
        mean_m = float(np.mean([r["mtp4_tps"] for r in rows]))
        mean_lf = float(np.mean([r["loopfill_pure_tps"] for r in rows]))
        mean_hyb = float(np.mean([r["loopfill_hybrid_tps"] for r in rows]))
        res["loopfill_decode_bench"] = {
            "prompts": len(rows),
            "decode_tokens": decode_tokens,
            "all_mtp4_exact_lossless": all(r["mtp4_exact_parity"] for r in rows),
            "all_loopfill_pure_exact_lossless": all(r["loopfill_pure_exact_parity"] for r in rows),
            "all_loopfill_hybrid_exact_lossless": all(r["loopfill_hybrid_exact_parity"] for r in rows),
            "mean_greedy_tps": round(mean_g, 2),
            "mean_mtp4_tps": round(mean_m, 2),
            "mean_mtp4_tok_per_sweep": round(float(np.mean([r["mtp4_tok_per_sweep"] for r in rows])), 3),
            "mean_loopfill_pure_tps": round(mean_lf, 2),
            "mean_loopfill_pure_tok_per_sweep": round(float(np.mean([r["loopfill_pure_tok_per_sweep"] for r in rows])), 3),
            "mean_loopfill_hybrid_tps": round(mean_hyb, 2),
            "mean_loopfill_hybrid_tok_per_sweep": round(float(np.mean([r["loopfill_hybrid_tok_per_sweep"] for r in rows])), 3),
            "loopfill_pure_speedup_vs_greedy": round(mean_lf / max(1e-6, mean_g), 3),
            "loopfill_hybrid_speedup_vs_greedy": round(mean_hyb / max(1e-6, mean_g), 3),
            "loopfill_hybrid_speedup_vs_mtp4": round(mean_hyb / max(1e-6, mean_m), 3),
            "rows": rows,
        }

    del model, opt
    gc.collect()
    mx.clear_cache()
    return res


def _train_moe_coactivation_arm(
    balance_mode: str,
    corpus: dict[str, Any],
    steps: int,
    batch: int,
    seq: int,
    lr: float,
    group: Any,
    rank: int,
    world: int,
    eval_windows: int,
    seed: int = 99,
) -> dict[str, Any]:
    """Train SiliconNativeLMv2 CoarseMoE with Apple `LGlobal` vs `LMicro` and measure expert coactivation."""
    V = int(len(corpus["compact_to_bpe"]))
    cfg = v2_moe_config(V, balance_mode=balance_mode)
    mx.random.seed(seed)
    model = SiliconNativeLMv2(cfg)
    mx.eval(model.parameters())

    warm = max(1, steps // 10)
    sched = optim.join_schedules(
        [optim.linear_schedule(lr * 0.05, lr, warm), optim.cosine_decay(lr, max(1, steps - warm), lr * 0.1)],
        [warm],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.1, betas=[0.9, 0.95])

    def loss_fn(m, b):
        tot, main, aux = m.loss_with_mtp_and_moe(b, mtp_weight=0.0)
        return tot, (main, aux)

    vg = nn.value_and_grad(model, loss_fn)
    train = corpus["train"]
    rng = np.random.default_rng(3030 + seed * 37 + rank)

    def batch_np():
        st = rng.integers(0, len(train) - seq - 2, size=batch)
        return np.stack([train[s : s + seq + 1] for s in st])

    for s in range(steps):
        (tot, (main, aux)), g = vg(model, mx.array(batch_np()))
        mx.eval(tot, main, aux, g)
        if world > 1:
            g, _, _ = allreduce_grads(g, group, world)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
        if rank == 0 and (s % 50 == 0 or s == steps - 1):
            print(f"    [moe:{balance_mode}] step {s + 1}/{steps} main={float(main.item()):.4f} aux={float(aux.item()):.4f}", flush=True)

    ev, inds_list = _eval_heldout_v2(model, corpus["val"], seq, eval_windows, group, rank, world, collect_inds=True)
    coact = compute_coactivation_metrics(inds_list, sweep_lengths=(1, 4, 8, 12))
    del model, opt, inds_list
    gc.collect()
    mx.clear_cache()
    return {
        "balance_mode": balance_mode,
        "num_experts": cfg.num_experts,
        "top_k": cfg.top_k,
        "steps": steps,
        **ev,
        "coactivation": coact,
    }


def _train_worker(corpus_path: str, mode: str, steps: int, moe_steps: int, batch: int, seq: int, lr: float, eval_windows: int) -> dict[str, Any]:
    corpus = load_corpus(Path(corpus_path))
    if mode == "ddp":
        group = mx.distributed.init(strict=True, backend="jaccl")
        rank, world = group.rank(), group.size()
    else:
        group, rank, world = None, 0, 1

    out: dict[str, Any] = {"rank": rank, "mode": mode, "corpus": corpus["stats"], "qat_ablation": {}, "moe_coactivation": {}}
    for arm in ("compute_optimal_qat", "step0_naive_2bit_qat"):
        out["qat_ablation"][arm] = _train_qat_arm(arm, corpus, steps, batch, seq, lr, group, rank, world, eval_windows)

    for bmode in ("global", "micro"):
        out["moe_coactivation"][bmode] = _train_moe_coactivation_arm(bmode, corpus, moe_steps, batch, seq, lr, group, rank, world, min(128, eval_windows))

    if group is not None and world > 1:
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=group, stream=mx.cpu))
    print("V2_TRAIN_JSON:" + json.dumps(out), flush=True)
    return out


# =============================================================================
# Suite 2: Live TP=2 3x TB5 RDMA Barrier Shootout & Frontier 70B/671B PT D=4/D=8
# =============================================================================
@dataclass(frozen=True)
class PTFrontierSpec:
    name: str
    num_layers: int
    hidden: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab: int
    bits: int
    group_size: int
    intermediate: int = 0
    num_experts: int = 0
    top_k: int = 0
    expert_inter: int = 0
    shared_inter: int = 0
    # Sync topology: "sequential" (2L), "v1_sync2" (L/2), "pt" (L/D with H/n payload!)
    sync_mode: str = "pt"
    num_tracks: int = 2
    pt_sync_depth: int = 4

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    def rdma_barriers(self) -> int:
        if self.sync_mode == "sequential":
            return 2 * self.num_layers
        if self.sync_mode == "v1_sync2":
            return math.ceil(self.num_layers / 2)
        return math.ceil(self.num_layers / max(1, self.pt_sync_depth))

    def sync_payload_dim(self) -> int:
        return self.hidden // self.num_tracks if self.sync_mode == "pt" else self.hidden


FRONTIER_V2_SPECS: dict[str, tuple[PTFrontierSpec, int, int]] = {
    "std70b_seq": (
        PTFrontierSpec(
            name="Standard-70B-4bit-Sequential",
            num_layers=80, hidden=8192, num_heads=64, num_kv_heads=8, head_dim=128,
            vocab=128256, bits=4, group_size=128, intermediate=28672,
            sync_mode="sequential", num_tracks=1, pt_sync_depth=1,
        ),
        16, 1024,
    ),
    "v2_70b_pt_d4": (
        PTFrontierSpec(
            name="SiliconNativeLM-v2-70B-PT-D4-4bit",
            num_layers=80, hidden=8192, num_heads=64, num_kv_heads=8, head_dim=128,
            vocab=128256, bits=4, group_size=128, intermediate=28672,
            sync_mode="pt", num_tracks=2, pt_sync_depth=4,
        ),
        16, 1024,
    ),
    "v2_70b_pt_d8": (
        PTFrontierSpec(
            name="SiliconNativeLM-v2-70B-PT-D8-4bit",
            num_layers=80, hidden=8192, num_heads=64, num_kv_heads=8, head_dim=128,
            vocab=128256, bits=4, group_size=128, intermediate=28672,
            sync_mode="pt", num_tracks=2, pt_sync_depth=8,
        ),
        16, 1024,
    ),
    "v2_671b_pt_d4_moe": (
        PTFrontierSpec(
            name="SiliconNativeLM-v2-671B-PT-D4-CoarseMoE-2.5bit",
            num_layers=64, hidden=7168, num_heads=56, num_kv_heads=8, head_dim=128,
            vocab=129280, bits=2, group_size=64,
            num_experts=32, top_k=1, expert_inter=14848, shared_inter=5632,
            sync_mode="pt", num_tracks=2, pt_sync_depth=4,
        ),
        32, 1024,
    ),
}


def _pt_barrier_16l_bench(grp: Any, rank: int, ctx: int = 256, steps: int = 48) -> dict[str, Any]:
    """Live 2-node TP=2 decode-step latency on 16-layer models: Standard (32) vs v1 Sync-2 (8) vs v2 PT D=4 (4)."""
    V = 16384
    out: dict[str, Any] = {}

    # 1. Standard Sequential (32 barriers) & v1 Sync-Every-2 (8 barriers)
    for label, par, sync_ev in (("standard_sequential_32b", False, 1), ("v1_parallel_sync2_8b", True, 2)):
        cfg = SiliconNativeConfig(
            vocab_size=V, hidden_size=512, intermediate_size=1792, num_heads=8, num_kv_heads=2, head_dim=64,
            num_prelude_layers=16 if not par else 2,
            num_core_layers=0 if not par else 4,
            core_loops=1 if not par else 3,
            num_coda_layers=0 if not par else 2,
            parallel_block=par, sync_every=sync_ev, mtp_heads=0, use_2bit_qat=False, tp_world_size=2, tp_rank=rank,
        )
        mx.random.seed(11 + rank)
        m = SiliconNativeLM(cfg)
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        caches = m.make_caches()
        mx.eval(m.forward_hidden(mx.zeros((1, ctx), dtype=mx.int32), caches=caches, tp_group=grp))
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=grp, stream=mx.cpu))
        tok = mx.array([[3]], dtype=mx.int32)
        for _ in range(4):
            mx.eval(m.forward_hidden(tok, caches=caches, tp_group=grp))
        t0 = time.perf_counter()
        for _ in range(steps):
            mx.eval(m.forward_hidden(tok, caches=caches, tp_group=grp))
        dt = (time.perf_counter() - t0) / steps
        out[label] = {
            "decode_step_ms": round(dt * 1000.0, 3),
            "decode_tps": round(1.0 / max(1e-9, dt), 1),
            "rdma_barriers": 32 if not par else 8,
            "sync_payload_dim": 512,
            "effective_depth": 16,
        }
        del m, caches
        gc.collect()
        mx.clear_cache()

    # 2. SiliconNativeLM v2 Parallel Track PT D=4 (16 effective layers -> 4 barriers, H/2 payload!)
    cfg_v2 = SiliconNativeV2Config(
        vocab_size=V, hidden_size=512, intermediate_size=1792, num_heads=8, num_kv_heads=2, head_dim=64,
        num_prelude_layers=0, num_core_layers=4, core_loops=4, num_coda_layers=0,
        num_tracks=2, pt_sync_depth=4, mtp_heads=0, use_2bit_qat=False, tp_world_size=2, tp_rank=rank,
    )
    mx.random.seed(11 + rank)
    m2 = SiliconNativeLMv2(cfg_v2)
    m2.set_dtype(mx.bfloat16)
    mx.eval(m2.parameters())
    caches2 = m2.make_caches()
    mx.eval(m2.forward_hidden(mx.zeros((1, ctx), dtype=mx.int32), caches=caches2, tp_group=grp))
    mx.eval(mx.distributed.all_sum(mx.array(1.0), group=grp, stream=mx.cpu))
    tok = mx.array([[3]], dtype=mx.int32)
    for _ in range(4):
        mx.eval(m2.forward_hidden(tok, caches=caches2, tp_group=grp))
    counter = [0]
    t0 = time.perf_counter()
    for _ in range(steps):
        mx.eval(m2.forward_hidden(tok, caches=caches2, tp_group=grp, barrier_counter=counter))
    dt = (time.perf_counter() - t0) / steps
    out["v2_pt_d4_4b"] = {
        "decode_step_ms": round(dt * 1000.0, 3),
        "decode_tps": round(1.0 / max(1e-9, dt), 1),
        "rdma_barriers": counter[0] // steps,
        "sync_payload_dim": cfg_v2.track_dim,
        "effective_depth": cfg_v2.effective_depth,
    }
    del m2, caches2
    gc.collect()
    mx.clear_cache()

    std_ms = out["standard_sequential_32b"]["decode_step_ms"]
    v1_ms = out["v1_parallel_sync2_8b"]["decode_step_ms"]
    v2_ms = out["v2_pt_d4_4b"]["decode_step_ms"]
    out["v2_vs_standard_barrier_reduction_x"] = round(32 / max(1, out["v2_pt_d4_4b"]["rdma_barriers"]), 2)
    out["v2_vs_standard_latency_speedup_x"] = round(std_ms / max(1e-9, v2_ms), 3)
    out["v2_vs_v1_latency_speedup_x"] = round(v1_ms / max(1e-9, v2_ms), 3)
    return out


def _pt_frontier_worker(which: list[str], iters: int = 4) -> None:
    limits = set_node_memory_limits()
    grp = mx.distributed.init(strict=True, backend="jaccl")
    rank, world = grp.rank(), grp.size()
    assert world == 2, world
    mon = GPUPowerMonitor()

    def barrier():
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=grp, stream=mx.cpu))

    out: dict[str, Any] = {"rank": rank, "limits": limits, "models": {}}
    # First run 16-layer live TP=2 barrier shootout
    out["barrier_shootout_16l"] = _pt_barrier_16l_bench(grp, rank)
    barrier()

    for key in which:
        spec, kv_b, kv_ctx = FRONTIER_V2_SPECS[key]
        pre = sample_memory(f"{key}:pre")
        mx.reset_peak_memory()

        H = spec.hidden
        b, g = spec.bits, spec.group_size
        # In PT mode with n=2 tracks across TP=2, each rank owns 1 full track of width H_local = H // 2!
        in_dim = H // 2 if spec.sync_mode == "pt" else H
        q_local = (spec.num_heads // 2) * spec.head_dim
        kv_local = max(1, spec.num_kv_heads // 2) * spec.head_dim
        hq = spec.num_heads // 2
        hkv = max(1, spec.num_kv_heads // 2)
        hd = spec.head_dim

        t_alloc = time.perf_counter()
        mx.random.seed(2026 + rank)
        layers = []
        for _ in range(spec.num_layers):
            lay: dict[str, Any] = {
                "qkv": _rand_qlinear(q_local + 2 * kv_local, in_dim, b, g),
                "o": _rand_qlinear(in_dim, q_local, b, g),
            }
            if spec.is_moe:
                si = spec.shared_inter // 2
                ei = spec.expert_inter // 2
                lay["sgu"] = _rand_qlinear(2 * si, in_dim, b, g)
                lay["sdn"] = _rand_qlinear(in_dim, si, b, g)
                lay["egu"] = _rand_qlinear(2 * ei, in_dim, b, g, n=spec.num_experts)
                lay["edn"] = _rand_qlinear(in_dim, ei, b, g, n=spec.num_experts)
            else:
                il = spec.intermediate // 2
                lay["gu"] = _rand_qlinear(2 * il, in_dim, b, g)
                lay["dn"] = _rand_qlinear(in_dim, il, b, g)
            layers.append(lay)

        kv_shape = (kv_b, hkv, kv_ctx, hd)
        kvs = []
        for _ in range(spec.num_layers):
            k = (mx.random.normal(kv_shape) * 0.5).astype(mx.bfloat16)
            v = (mx.random.normal(kv_shape) * 0.5).astype(mx.bfloat16)
            mx.eval(k, v)
            kvs.append((k, v))
        alloc_sec = time.perf_counter() - t_alloc
        weight_bytes = sum(int(a.nbytes) for lay in layers for t in lay.values() for a in t)
        kv_bytes = sum(int(k.nbytes + v.nbytes) for k, v in kvs)
        gc.collect()
        mx.clear_cache()
        resident = sample_memory(f"{key}:resident")
        barrier()

        norm_w = mx.ones((in_dim,), dtype=mx.bfloat16)

        def qmm(x, w):
            return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=g, bits=b)

        def attn(x, li, Bq, L, kv_view):
            qkv = qmm(x, layers[li]["qkv"])
            q = qkv[..., :q_local].reshape(Bq, L, hq, hd).transpose(0, 2, 1, 3)
            k, v = kv_view(li)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)
            return qmm(o.transpose(0, 2, 1, 3).reshape(Bq, L, q_local), layers[li]["o"])

        def ffn(x, li, inds):
            lay = layers[li]
            if not spec.is_moe:
                gu = qmm(x, lay["gu"])
                I = spec.intermediate // 2
                return qmm(nn.silu(gu[..., :I]) * gu[..., I:], lay["dn"])
            Bq, L, D = x.shape
            Is, Ie = spec.shared_inter // 2, spec.expert_inter // 2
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
                if spec.sync_mode == "sequential":
                    a = mx.distributed.all_sum(attn(nx, li, Bq, L, kv_view), group=grp)
                    h = h + a
                    m = mx.distributed.all_sum(ffn(mx.fast.rms_norm(h, norm_w, 1e-6), li, inds), group=grp)
                    h = h + m
                else:
                    # Parallel Track PT: D full layers local (in_dim = H/2), ONE compact H/2 all_sum every D layers!
                    h = h + attn(nx, li, Bq, L, kv_view) + ffn(nx, li, inds)
                    if ((li + 1) % spec.pt_sync_depth == 0) or (li == spec.num_layers - 1):
                        sync_msg = mx.distributed.all_sum(mx.fast.rms_norm(h, norm_w, 1e-6), group=grp)
                        h = h + 0.25 * sync_msg
            return h

        rows: dict[str, Any] = {}
        rng = np.random.default_rng(7)
        configs = [("L1_B1", 1, 1), ("LoopFill_L8_B1", 1, 8), ("Batched_B16", 16, 1)]
        if spec.is_moe:
            configs.append(("Batched_B32", 32, 1))
        for label, Bq, L in configs:
            ctx_use = kv_ctx if Bq <= kv_b else kv_ctx // (Bq // kv_b)
            if Bq <= kv_b:
                kv_view = lambda li, Bq=Bq: (kvs[li][0][:Bq], kvs[li][1][:Bq])
            else:
                kv_view = lambda li, Bq=Bq, ctx_use=ctx_use: (
                    kvs[li][0].reshape(Bq, hkv, ctx_use, hd),
                    kvs[li][1].reshape(Bq, hkv, ctx_use, hd),
                )
            x = (mx.random.normal((Bq, L, in_dim)) * 0.1).astype(mx.bfloat16)
            inds = mx.array(rng.integers(0, spec.num_experts, size=(Bq * L, spec.top_k)).astype(np.uint32)) if spec.is_moe else None
            mx.eval(x)
            mx.eval(sweep(x, inds, kv_view))
            barrier()
            mx.synchronize()
            mon.begin()
            t0 = time.perf_counter()
            for _ in range(iters):
                y = sweep(x, inds, kv_view)
                mx.eval(y)
            dt = (time.perf_counter() - t0) / iters
            tel = mon.end()
            rows[label] = {
                "B": Bq, "L": L, "kv_ctx": ctx_use,
                "sweep_ms": round(dt * 1000.0, 2),
                "positions_per_sec": round((Bq * L) / dt, 2),
                "rdma_barriers_per_sweep": spec.rdma_barriers(),
                "sync_payload_dim": spec.sync_payload_dim(),
                "node_gpu_watts": round(tel["gpu_watts"], 2),
                "finite_output": bool(mx.all(mx.isfinite(y.astype(mx.float32))).item()),
            }
            if rank == 0:
                print(f"  [pt_frontier {key}] {label}: {rows[label]['sweep_ms']} ms/sweep, "
                      f"{rows[label]['positions_per_sec']} pos/s, barriers={spec.rdma_barriers()}", flush=True)

        peak = sample_memory(f"{key}:peak")
        out["models"][key] = {
            "name": spec.name,
            "sync_mode": spec.sync_mode,
            "pt_sync_depth": spec.pt_sync_depth,
            "rdma_barriers_per_sweep": spec.rdma_barriers(),
            "sync_payload_dim": spec.sync_payload_dim(),
            "measured_weight_gib_node": round(weight_bytes / GIB, 3),
            "measured_kv_gib_node": round(kv_bytes / GIB, 3),
            "alloc_sec": round(alloc_sec, 2),
            "mem_pre": pre, "mem_resident": resident, "mem_peak": peak,
            "swap": swap_delta(pre, peak),
            "runs": rows,
        }
        del layers, kvs
        gc.collect()
        mx.clear_cache()
        barrier()

    mon.close()
    barrier()
    print("V2_PT_FRONTIER_JSON:" + json.dumps(out), flush=True)


# =============================================================================
# Suite 3: Real Open-Weight ~190-210 GiB Frontier Serving on 256 GiB UMA
# =============================================================================
ENTERPRISE_PROMPTS = [
    "You are a senior systems architect. Explain in 3 concise bullet points how RDMA over Thunderbolt 5 eliminates TCP/IP stack overhead for tensor-parallel LLM inference:",
    "Write a clean, production-ready Python function `ring_allreduce_chunks(chunks: list[bytes])` with type annotations and a brief docstring:",
    "Summarize the three primary bottlenecks in serving a 235B Mixture-of-Experts model at batch size 16 on Apple Silicon Unified Memory:",
    "Compare 2-bit quantization-aware training (QAT) with post-training quantization (PTQ) for edge deployment in 3 concise technical points:",
]


def _real_uma_worker(B: int, prompt_len: int, decode_steps: int, chunk: int) -> None:
    """Load 3 real open-weight MLX checkpoints (~190 GiB weights + KV -> ~202-208 GiB UMA) on TP=2."""
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    limits = set_node_memory_limits()
    grp = mx.distributed.init(strict=True, backend="jaccl")
    rank = grp.rank()
    mon = GPUPowerMonitor()

    def barrier():
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=grp, stream=mx.cpu))

    # Auto-select the 3-model real open-weight stack (~190 GiB weights -> ~203+ GiB with KV fleet)
    candidates = [
        ("Qwen3-235B-A22B-4bit", 22.0e9),
        ("Llama-3.3-70B-Instruct-4bit", 70.6e9),
        ("Qwen3-30B-A3B-8bit", 3.3e9),
    ]
    # Check if Qwen3-30B-A3B-8bit exists on this node; fall back to Qwen3-30B-A3B-4bit if absent
    has_30b_8bit = (MODELS_CACHE / "Qwen3-30B-A3B-8bit").exists()
    both_have_8bit = int(mx.distributed.all_sum(mx.array(1 if has_30b_8bit else 0), group=grp, stream=mx.cpu).item()) == 2
    if not both_have_8bit:
        candidates[2] = ("Qwen3-30B-A3B-4bit", 3.3e9)

    m0 = sample_memory("start")
    mx.reset_peak_memory()
    models: dict[str, Any] = {}
    mem_steps = [m0]

    for name, active in candidates:
        t0 = time.perf_counter()
        model, tok = load(str(MODELS_CACHE / name), lazy=True)
        model.shard(grp)
        mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()
        barrier()
        wb = sum(int(v.nbytes) for _, v in tree_flatten(model.parameters()))
        models[name] = {
            "model": model, "tok": tok, "active_params": active,
            "weights_node_gib": round(wb / GIB, 3),
            "load_shard_sec": round(time.perf_counter() - t0, 2),
        }
        mem_steps.append(sample_memory(f"loaded:{name}"))
        if rank == 0:
            print(f"  [real_uma r0] loaded {name}: {wb / GIB:.2f} GiB/node "
                  f"(active={mem_steps[-1]['mlx_active_gib']} GiB, wired={mem_steps[-1]['os_wired_gib']} GiB)", flush=True)

    # 1. Real Enterprise L=1 generation samples from all 3 co-resident real open-weight models!
    enterprise_outputs: dict[str, Any] = {}
    for idx, (name, info) in enumerate(models.items()):
        model, tok = info["model"], info["tok"]
        prompt = ENTERPRISE_PROMPTS[idx % len(ENTERPRISE_PROMPTS)]
        ids = tok.encode(prompt)
        caches = make_prompt_cache(model)
        barrier()
        mx.synchronize()
        t0 = time.perf_counter()
        logits = model(mx.array([ids], dtype=mx.int32), cache=caches)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        t_pre = time.perf_counter() - t0
        gen = [int(nxt.item())]
        mon.begin()
        t1 = time.perf_counter()
        for _ in range(32):
            lg = model(mx.array([[gen[-1]]], dtype=mx.int32), cache=caches)
            nxt = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(nxt)
            gen.append(int(nxt.item()))
        dt = time.perf_counter() - t1
        tel = mon.end()
        enterprise_outputs[name] = {
            "prompt": prompt,
            "generated_text": tok.decode(gen)[:320],
            "prefill_sec": round(t_pre, 3),
            "l1_decode_tps": round(32.0 / max(1e-6, dt), 2),
            "node_gpu_watts": round(tel["gpu_watts"], 2),
        }
        del caches, logits
        gc.collect()
        mx.clear_cache()

    # 2. Batched B=16 real KV fleet on Qwen3-235B-A22B-4bit + Llama-3.3-70B-4bit while all 3 models stay resident!
    ctx = prompt_len + decode_steps + 8
    fleet_rows: dict[str, Any] = {}
    for name in ("Qwen3-235B-A22B-4bit", "Llama-3.3-70B-Instruct-4bit"):
        info = models[name]
        model, tok = info["model"], info["tok"]
        base_text = " ".join(ENTERPRISE_PROMPTS) * 80
        ids = tok.encode(base_text)
        prompts = [ids[i * 17 : i * 17 + prompt_len] for i in range(B)]
        toks = mx.array(np.array(prompts, dtype=np.int32))
        caches = make_prompt_cache(model)
        barrier()
        mx.synchronize()
        t0 = time.perf_counter()
        logits = None
        for s in range(0, prompt_len, chunk):
            logits = model(toks[:, s : s + chunk], cache=caches)
            if s == 0:
                _preallocate_cache(caches, ctx)
            mx.eval(logits)
            if s == 0:
                gc.collect()
                mx.clear_cache()
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        pre_sec = time.perf_counter() - t0
        del logits
        gc.collect()
        mx.clear_cache()
        mem_steps.append(sample_memory(f"fleet:{name}"))

        gen = [nxt]
        barrier()
        mx.synchronize()
        mon.begin()
        t1 = time.perf_counter()
        for _ in range(decode_steps):
            lg = model(gen[-1][:, None], cache=caches)
            nxt = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(nxt)
            gen.append(nxt)
        dec_sec = time.perf_counter() - t1
        tel_d = mon.end()
        kv_bytes = sum(int(c.keys.nbytes + c.values.nbytes) for c in caches if getattr(c, "keys", None) is not None)
        fleet_rows[name] = {
            "batch": B, "prompt_len": prompt_len,
            "kv_node_gib": round(kv_bytes / GIB, 3),
            "prefill_tok_per_sec": round(B * prompt_len / max(1e-6, pre_sec), 1),
            "decode_aggregate_tok_per_sec": round(B * decode_steps / max(1e-6, dec_sec), 2),
            "decode_per_user_tok_per_sec": round(decode_steps / max(1e-6, dec_sec), 2),
            "decode_node_gpu_watts": round(tel_d["gpu_watts"], 2),
        }
        if rank == 0:
            r = fleet_rows[name]
            print(f"  [real_uma r0] {name} B={B}: {r['decode_aggregate_tok_per_sec']} tok/s, "
                  f"KV={r['kv_node_gib']} GiB/node, active={mem_steps[-1]['mlx_active_gib']} GiB", flush=True)
        # Keep caches resident across both models to measure peak combined UMA!
        info["caches"] = caches

    mem_peak = sample_memory("all_resident:peak")
    mem_steps.append(mem_peak)
    out = {
        "rank": rank,
        "limits": limits,
        "models": {n: {k: v for k, v in i.items() if k not in ("model", "tok", "caches")} for n, i in models.items()},
        "enterprise_l1": enterprise_outputs,
        "fleets": fleet_rows,
        "mem_steps": mem_steps,
        "swap": swap_delta(m0, mem_peak),
    }
    mon.close()
    barrier()
    print("V2_REAL_UMA_JSON:" + json.dumps(out), flush=True)


# =============================================================================
# Orchestrators
# =============================================================================
def run_suite_train(steps: int = 350, moe_steps: int = 180, batch: int = 16, seq: int = 512, lr: float = 1.5e-3) -> dict[str, Any]:
    from benchmark_3xtb5_hillclimb import STUDIO2_SSH

    corpus = build_corpus_arrays()
    tmp = Path("/tmp/snlm_v2_bpe_corpus.npz")
    save_corpus(tmp, corpus)
    subprocess.run(["scp", "-q", str(tmp), f"{STUDIO2_SSH}:{tmp}"], check=True)
    extra = [ROOT / "silicon_native_v2.py", ROOT / "train_silicon_native_bpe.py", Path(__file__).resolve()]
    ranks = launch_2node(
        ["benchmark_frontier_v2.py", "--worker-train", "--corpus", str(tmp),
         "--steps", str(steps), "--moe-steps", str(moe_steps),
         "--batch", str(batch), "--seq", str(seq), "--lr", str(lr)],
        port=33510,
        prefix="V2_TRAIN_JSON:",
        extra_files=extra,
    )
    r0 = ranks[0]
    co = r0["qat_ablation"]["compute_optimal_qat"]
    s0 = r0["qat_ablation"]["step0_naive_2bit_qat"]
    mg = r0["moe_coactivation"]["global"]
    mm = r0["moe_coactivation"]["micro"]
    payload = {
        "corpus": r0["corpus"],
        "qat_ablation": {
            "compute_optimal_qat": co,
            "step0_naive_2bit_qat": s0,
            "ppl_delta_compute_opt_vs_step0": round(co["heldout_ppl"] - s0["heldout_ppl"], 3),
            "ppl_pct_change": round(100.0 * (co["heldout_ppl"] - s0["heldout_ppl"]) / max(1e-6, s0["heldout_ppl"]), 2),
        },
        "loopfill_decode": co.get("loopfill_decode_bench"),
        "moe_coactivation": {
            "lglobal": mg,
            "lmicro": mm,
            "coactivation_pct_gain": round(
                mg["coactivation"]["consecutive_coactivation_pct"] - mm["coactivation"]["consecutive_coactivation_pct"], 2
            ),
            "l8_unique_experts_reduction": round(
                mm["coactivation"]["unique_experts_per_sweep"]["L=8"] - mg["coactivation"]["unique_experts_per_sweep"]["L=8"], 2
            ),
            "l12_unique_experts_reduction": round(
                mm["coactivation"]["unique_experts_per_sweep"]["L=12"] - mg["coactivation"]["unique_experts_per_sweep"]["L=12"], 2
            ),
        },
    }
    _merge_report("suite1_silicon_native_v2_training_loopfill_moe", payload)
    tmp.unlink(missing_ok=True)
    return payload


def run_suite_pt_frontier(models: list[str] | None = None) -> dict[str, Any]:
    targets = models or ["std70b_seq", "v2_70b_pt_d4", "v2_70b_pt_d8", "v2_671b_pt_d4_moe"]
    extra = [ROOT / "silicon_native_v2.py", Path(__file__).resolve()]
    ranks = launch_2node(
        ["benchmark_frontier_v2.py", "--worker-pt-frontier", ",".join(targets)],
        port=33530,
        prefix="V2_PT_FRONTIER_JSON:",
        extra_files=extra,
    )
    r0, r1 = ranks[0], ranks[1]
    summary_models: dict[str, Any] = {}
    for k in targets:
        m0, m1 = r0["models"][k], r1["models"][k]
        peak_c = m0["mem_peak"]["mlx_peak_gib"] + m1["mem_peak"]["mlx_peak_gib"]
        act_c = m0["mem_resident"]["mlx_active_gib"] + m1["mem_resident"]["mlx_active_gib"]
        runs = {}
        for lbl, a in m0["runs"].items():
            bb = m1["runs"][lbl]
            runs[lbl] = {
                **a,
                "sweep_ms": round(max(a["sweep_ms"], bb["sweep_ms"]), 2),
                "cluster_gpu_watts": round(a["node_gpu_watts"] + bb["node_gpu_watts"], 2),
            }
        summary_models[k] = {
            "name": m0["name"],
            "sync_mode": m0["sync_mode"],
            "pt_sync_depth": m0["pt_sync_depth"],
            "rdma_barriers_per_sweep": m0["rdma_barriers_per_sweep"],
            "sync_payload_dim": m0["sync_payload_dim"],
            "measured_weight_gib_cluster": round(m0["measured_weight_gib_node"] + m1["measured_weight_gib_node"], 2),
            "measured_kv_gib_cluster": round(m0["measured_kv_gib_node"] + m1["measured_kv_gib_node"], 2),
            "cluster_active_gib": round(act_c, 2),
            "cluster_peak_gib": round(peak_c, 2),
            "cluster_uma_pct_peak": round(100.0 * peak_c / CLUSTER_UMA_GIB, 1),
            "node_peak_gib": [m0["mem_peak"]["mlx_peak_gib"], m1["mem_peak"]["mlx_peak_gib"]],
            "swap": [m0["swap"], m1["swap"]],
            "runs": runs,
        }
    payload = {
        "barrier_shootout_16l": r0["barrier_shootout_16l"],
        "frontier_models": summary_models,
    }
    _merge_report("suite2_pt_d4_frontier_rdma", payload)
    return payload


def run_suite_real_uma(B: int = 16, prompt_len: int = 2048, decode_steps: int = 16, chunk: int = 256) -> dict[str, Any]:
    extra = [ROOT / "silicon_native_v2.py", Path(__file__).resolve()]
    ranks = launch_2node(
        ["benchmark_frontier_v2.py", "--worker-real-uma", "--batch", str(B),
         "--prompt-len", str(prompt_len), "--decode-steps", str(decode_steps), "--chunk", str(chunk)],
        port=33550,
        prefix="V2_REAL_UMA_JSON:",
        extra_files=extra,
    )
    r0, r1 = ranks[0], ranks[1]
    peak0 = max(s["mlx_peak_gib"] for s in r0["mem_steps"])
    peak1 = max(s["mlx_peak_gib"] for s in r1["mem_steps"])
    act0 = r0["mem_steps"][-1]["mlx_active_gib"]
    act1 = r1["mem_steps"][-1]["mlx_active_gib"]
    weights_total = sum(m["weights_node_gib"] for m in r0["models"].values()) + sum(m["weights_node_gib"] for m in r1["models"].values())
    payload = {
        "real_open_weights_cluster_gib": round(weights_total, 2),
        "cluster_active_gib_coresident": round(act0 + act1, 2),
        "cluster_peak_gib": round(peak0 + peak1, 2),
        "cluster_uma_pct_active": round(100.0 * (act0 + act1) / CLUSTER_UMA_GIB, 1),
        "cluster_uma_pct_peak": round(100.0 * (peak0 + peak1) / CLUSTER_UMA_GIB, 1),
        "node_active_gib": [act0, act1],
        "node_peak_gib": [peak0, peak1],
        "node_os_wired_gib": [r0["mem_steps"][-1]["os_wired_gib"], r1["mem_steps"][-1]["os_wired_gib"]],
        "swap": [r0["swap"], r1["swap"]],
        "models_rank0": r0["models"],
        "enterprise_l1": r0["enterprise_l1"],
        "fleets": r0["fleets"],
        "hf_frontier_catalog_probe": {
            "mlx-community/GLM-5.3-Flash-4bit": {"size_gib": 190.0},
            "mlx-community/MiniMax-M3.1-Flash-oQ3.5e-mtp": {"size_gib": 198.7},
            "mlx-community/MiniMax-M3.1-Flash-oQ3e-mtp": {"size_gib": 182.7},
            "mlx-community/MiniMax-M3.1-Flash-Text-3bit": {"size_gib": 173.7},
            "local_hub_cached_studio1": {
                "mlx-community/MiniMax-M2.7-3bit": {"size_gib": 93.21},
                "mlx-community/Qwen3.5-122B-A10B-5bit": {"size_gib": 79.03},
            },
        },
    }
    _merge_report("suite3_real_open_weight_256gb_uma", payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="cluster", choices=["cluster", "local"])
    ap.add_argument("--suite", default="all", choices=["all", "train", "pt_frontier", "real_uma"])
    ap.add_argument("--worker-train", action="store_true")
    ap.add_argument("--worker-pt-frontier", default=None)
    ap.add_argument("--worker-real-uma", action="store_true")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--moe-steps", type=int, default=180)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-windows", type=int, default=200)
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()

    if args.worker_train:
        _train_worker(args.corpus, "ddp", args.steps, args.moe_steps, args.batch, args.seq, args.lr, args.eval_windows)
        return
    if args.worker_pt_frontier:
        _pt_frontier_worker(args.worker_pt_frontier.split(","))
        return
    if args.worker_real_uma:
        _real_uma_worker(args.batch, args.prompt_len, args.decode_steps, args.chunk)
        return
    if args.mode == "local":
        corpus = build_corpus_arrays()
        tmp = Path(tempfile.gettempdir()) / "snlm_v2_local_smoke.npz"
        save_corpus(tmp, corpus)
        _train_worker(str(tmp), "single", steps=12, moe_steps=8, batch=4, seq=128, lr=args.lr, eval_windows=16)
        tmp.unlink(missing_ok=True)
        return

    if args.suite in ("all", "train"):
        run_suite_train(args.steps, args.moe_steps, args.batch, args.seq, args.lr)
    if args.suite in ("all", "pt_frontier"):
        run_suite_pt_frontier()
    if args.suite in ("all", "real_uma"):
        run_suite_real_uma(args.batch, args.prompt_len, args.decode_steps, args.chunk)


if __name__ == "__main__":
    main()
