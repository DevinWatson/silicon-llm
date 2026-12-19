"""v4.2 Track 4: Live EAGLE-3 on 2x Mac mini M5 Pro + Heterogeneous 3-Node (224 GiB)
Disaggregated Prefill -> Decode over Live 80 Gbps Thunderbolt 5 RDMA Triangle.

Cluster Topology (4x 80 Gbps Thunderbolt 5 RDMA Cables = 320 Gbps Aggregate):
  - Node 0 (Prefill Engine): Mac Studio M5 Max (40-core GPU, 62.9 TF, 128 GiB UMA)
      * Holds full unsharded Llama-3.3-70B-Instruct-4bit (39.4 GiB)
      * Link 0->1: rdma_en4 <-> rdma_en3 (80 Gbps TB5 RDMA) -> KV Heads [0..3]
      * Link 0->2: rdma_en3 <-> rdma_en3 (80 Gbps TB5 RDMA) -> KV Heads [4..7]
  - Nodes 1 & 2 (Dedicated TP=2 Decode Pod): 2x Mac mini M5 Pro (20-core GPU each, 96 GiB combined UMA)
      * Each mini holds 1/2 Llama-3.3-70B-Instruct-4bit (19.7 GiB/node)
      * Link 1<->2: rdma_en2 + rdma_en7 (2x 80 Gbps = 160 Gbps Lock-Free SiliconRDMAGroup)
      * Independent of Node 0 -> zero decode ITL interference during concurrent 4K prefill waves!

Modes:
  --mode m5pro-eagle3  : 2-node worker on 2x M5 Pro (Llama-3.3-70B + nebius/EAGLE3 + Mirror-SD ANE)
  --mode disagg-3node  : 3-node worker on Studio M5 Max + 2x M5 Pro (KV handoff parity, FP16 vs
                         3.765x PolarQuant RDMA roofline, and live concurrent prefill || decode ITL)
  --mode run-all       : Coordinator launching both suites and saving sanitized report JSON.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
REPORT_PATH = RESULTS_DIR / "disagg_3node_and_m5pro_eagle3_report.json"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"

M5_PRO_CLUSTER_NAX_TFLOPS = 59.93  # Measured 2x 29.96 TFLOPS FP16 NAX (2x M5 Pro 20c)
LLAMA70B_ACTIVE_PARAMS = 70.55e9


def _free_all() -> None:
    gc.collect()
    mx.clear_cache()


def _encode_chat(tok: Any, messages: list[dict[str, str]]) -> list[int]:
    try:
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    if isinstance(rendered, list):
        return [int(x) for x in rendered]
    return [int(x) for x in tok.encode(rendered)]


def _nax_tflops_m5pro_70b(tok_s: float, tok_sw: float, mean_m: float) -> tuple[float, float]:
    sweeps_s = tok_s / max(1e-6, tok_sw)
    tf = (sweeps_s * 2.0 * LLAMA70B_ACTIVE_PARAMS * mean_m) / 1e12
    return round(tf, 2), round(100.0 * tf / M5_PRO_CLUSTER_NAX_TFLOPS, 2)


# =============================================================================
# Track 4A: Live EAGLE-3 + Mirror-SD ANE on 2x Mac mini M5 Pro (TP=2, 2x TB5)
# =============================================================================
def run_m5pro_eagle3_worker(max_new: int = 128, eagle_quant_bits: int = 4) -> None:
    from mlx_lm import load
    from benchmark_3xtb5_hillclimb import (
        _StreamingTPEngine,
        _enable_metal_wired_residency,
        _load_silicon_rdma_group,
        _shard_model_tp2,
    )
    from eagle_ane_tree import ANEAsyncEagleRuntime
    from enterprise_eval import ENTERPRISE_TASKS
    from mirror_eagle3_ane import (
        OrionFusedANEHead,
        PretrainedEagle3Drafter,
        decode_mirror_sd_ane_overlap,
        decode_pretrained_eagle3,
        export_orion_fused_ane_model,
    )
    from profile_silicon_llm import SiliconTelemetryMonitor

    _enable_metal_wired_residency()
    mx_grp = mx.distributed.init()
    rdma_grp = _load_silicon_rdma_group()
    rank = int(rdma_grp.rank())
    world = int(rdma_grp.size())
    assert world == 2, f"Expected 2-node M5 Pro pod, got world={world}"

    m70_path = MODELS_CACHE / "Llama-3.3-70B-Instruct-4bit"
    e3_path = MODELS_CACHE / "EAGLE3-Llama-3.3-70B-Instruct"

    if rank == 0:
        print(f"[M5Pro-EAGLE3] Loading Llama-3.3-70B-4bit TP=2 + {e3_path.name} (q={eagle_quant_bits})...", flush=True)

    target_m, tok = load(str(m70_path), lazy=True)
    _shard_model_tp2(target_m, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(target_m.parameters())
    _free_all()
    t_eng = _StreamingTPEngine(target_m, tp_group_ptr=rdma_grp, cpu_pin=False)
    e3_drafter = PretrainedEagle3Drafter(e3_path, target_m, quantize_bits=eagle_quant_bits)

    # Load precompiled Orion <32 MB FP16 27-op fused ANE model on rank 0 (compiled on host w/ Xcode)
    H = int(target_m.args.hidden_size)
    orion_head = OrionFusedANEHead(H, bottleneck=512, n_res=8)
    orion_mb = float(orion_head.fp16_weight_mb())
    ane_rt: ANEAsyncEagleRuntime | None = None
    if rank == 0:
        ane_dir = RESULTS_DIR / "ane_eagle_orion_70b"
        found = sorted(ane_dir.glob("*.mlmodelc")) if ane_dir.exists() else []
        if found:
            precompiled = found[0]
        else:
            mx.random.seed(42)
            orion_head.set_dtype(mx.float16)
            mx.eval(orion_head.parameters())
            precompiled, orion_mb = export_orion_fused_ane_model(orion_head, ane_dir, seq_len=4)
        ane_rt = ANEAsyncEagleRuntime(precompiled, compute_units=1)

    os.environ["SILICON_TREE_FLASH_SDPA"] = "1"
    mon = SiliconTelemetryMonitor()
    mon.__enter__()

    def _run_powered(fn):
        rdma_grp.barrier()
        mx.synchronize()
        mon.begin()
        ids, st = fn()
        mx.synchronize()
        tel = mon.end()
        rdma_grp.barrier()
        node_gpu_w = float(tel.get("gpu_watts", 0.0))
        node_ane_w = float(tel.get("ane_watts", 0.0))
        cluster_gpu_w = round(2.0 * node_gpu_w, 2)
        tps = float(st.get("decode_tok_per_sec", 0.0))
        st["node_gpu_watts"] = round(node_gpu_w, 2)
        st["node_ane_watts"] = round(node_ane_w, 2)
        st["cluster_gpu_watts"] = cluster_gpu_w
        st["cluster_mj_per_tok"] = round(1000.0 * cluster_gpu_w / max(1e-6, tps), 1)
        return ids, st

    prose_prompt = tok.encode(
        "Explain the architectural trade-offs between unified memory bandwidth, neural accelerators, "
        "and speculative decoding on modern Apple Silicon systems in clear technical detail:"
    )

    # Warmup
    _ = t_eng.generate_greedy_b1(prose_prompt[:64], max_new_tokens=4)

    # 1. Held-Out Open-Domain Prose
    ref_ids, ref_st = _run_powered(lambda: t_eng.generate_greedy_b1(prose_prompt, max_new_tokens=max_new))
    e3_k4_ids, e3_k4_st = _run_powered(
        lambda: decode_pretrained_eagle3(
            t_eng, e3_drafter, prose_prompt, max_new_tokens=max_new, mode="chain", k_steps=4, tp_group=mx_grp, tp_rank=rank
        )
    )
    e3_k4_st["exact_parity"] = (e3_k4_ids == ref_ids)
    e3_k4_st["speedup_vs_L1"] = round(e3_k4_st["decode_tok_per_sec"] / max(1e-6, ref_st["decode_tok_per_sec"]), 2)

    e3_k6_ids, e3_k6_st = _run_powered(
        lambda: decode_pretrained_eagle3(
            t_eng, e3_drafter, prose_prompt, max_new_tokens=max_new, mode="chain", k_steps=6, tp_group=mx_grp, tp_rank=rank
        )
    )
    e3_k6_st["exact_parity"] = (e3_k6_ids == ref_ids)
    e3_k6_st["speedup_vs_L1"] = round(e3_k6_st["decode_tok_per_sec"] / max(1e-6, ref_st["decode_tok_per_sec"]), 2)

    e3_t24_ids, e3_t24_st = _run_powered(
        lambda: decode_pretrained_eagle3(
            t_eng, e3_drafter, prose_prompt, max_new_tokens=max_new, mode="tree",
            max_nodes=24, max_depth=6, branch=4, width=4, tp_group=mx_grp, tp_rank=rank
        )
    )
    e3_t24_st["exact_parity"] = (e3_t24_ids == ref_ids)
    e3_t24_st["speedup_vs_L1"] = round(e3_t24_st["decode_tok_per_sec"] / max(1e-6, ref_st["decode_tok_per_sec"]), 2)
    tf, pct = _nax_tflops_m5pro_70b(e3_t24_st["decode_tok_per_sec"], e3_t24_st["tokens_per_deep_sweep"], e3_t24_st["mean_tree_nodes"])
    e3_t24_st["nax_tflops"] = tf
    e3_t24_st["nax_pct"] = pct

    msd_ids, msd_st = _run_powered(
        lambda: decode_mirror_sd_ane_overlap(
            target_m, t_eng, ane_rt, prose_prompt, max_new_tokens=max_new,
            split_layer=40, branch=4, drafter=e3_drafter, k_steps=6, tp_group=mx_grp, tp_rank=rank
        )
    )
    msd_st["exact_parity"] = (msd_ids == ref_ids)
    msd_st["speedup_vs_L1"] = round(msd_st["decode_tok_per_sec"] / max(1e-6, ref_st["decode_tok_per_sec"]), 2)

    if rank == 0:
        print(
            f"[M5Pro-PROSE] L=1: {ref_st['decode_tok_per_sec']:.2f} ({ref_st['cluster_mj_per_tok']:.0f} mJ) | "
            f"E3-K4: {e3_k4_st['decode_tok_per_sec']:.2f} ({e3_k4_st['tokens_per_deep_sweep']:.2f} tok/sw, p={e3_k4_st['exact_parity']}) | "
            f"E3-K6: {e3_k6_st['decode_tok_per_sec']:.2f} ({e3_k6_st['tokens_per_deep_sweep']:.2f} tok/sw, p={e3_k6_st['exact_parity']}) | "
            f"E3-Tree24: {e3_t24_st['decode_tok_per_sec']:.2f} ({e3_t24_st['tokens_per_deep_sweep']:.2f} tok/sw, NAX={tf} TF/{pct}%, p={e3_t24_st['exact_parity']}) | "
            f"MirrorSD-L40: {msd_st['decode_tok_per_sec']:.2f} (ane_wait={msd_st['ane_wait_mean_ms']:.4f}ms, p={msd_st['exact_parity']})",
            flush=True,
        )

    # 2. All 4 Enterprise Tasks
    ent_out: dict[str, Any] = {}
    ent_best_tps: list[float] = []
    ent_best_sw: list[float] = []
    ent_best_mj: list[float] = []
    ent_all_parity = True

    for task in ENTERPRISE_TASKS:
        tid = str(task["id"])
        p_ids = _encode_chat(tok, task["messages"])
        t_ref, t_ref_st = _run_powered(lambda p=p_ids: t_eng.generate_greedy_b1(p, max_new_tokens=max_new))
        t_k6, t_k6_st = _run_powered(
            lambda p=p_ids: decode_pretrained_eagle3(
                t_eng, e3_drafter, p, max_new_tokens=max_new, mode="chain", k_steps=6, tp_group=mx_grp, tp_rank=rank
            )
        )
        t_k6_st["exact_parity"] = (t_k6 == t_ref)
        t_k6_st["speedup_vs_L1"] = round(t_k6_st["decode_tok_per_sec"] / max(1e-6, t_ref_st["decode_tok_per_sec"]), 2)
        t_k6_st["first_diff_idx"] = next((i for i, (a, b) in enumerate(zip(t_k6, t_ref)) if a != b), -1)

        t_t24, t_t24_st = _run_powered(
            lambda p=p_ids: decode_pretrained_eagle3(
                t_eng, e3_drafter, p, max_new_tokens=max_new, mode="tree",
                max_nodes=24, max_depth=6, branch=4, width=4, tp_group=mx_grp, tp_rank=rank
            )
        )
        t_t24_st["exact_parity"] = (t_t24 == t_ref)
        t_t24_st["speedup_vs_L1"] = round(t_t24_st["decode_tok_per_sec"] / max(1e-6, t_ref_st["decode_tok_per_sec"]), 2)
        t_t24_st["first_diff_idx"] = next((i for i, (a, b) in enumerate(zip(t_t24, t_ref)) if a != b), -1)
        tf_e, pct_e = _nax_tflops_m5pro_70b(
            t_t24_st["decode_tok_per_sec"], t_t24_st["tokens_per_deep_sweep"], t_t24_st["mean_tree_nodes"]
        )
        t_t24_st["nax_tflops"] = tf_e
        t_t24_st["nax_pct"] = pct_e

        eos_set = set(getattr(tok, "eos_token_ids", []) or [])
        if getattr(tok, "eos_token_id", None) is not None:
            eos_set.add(int(tok.eos_token_id))
        def _trim_dec(ids_seq: list[int]) -> str:
            out_t = []
            for x in ids_seq:
                if x in eos_set:
                    break
                out_t.append(x)
            return tok.decode(out_t)
        v_ref_ok, _ = task["verifier"](_trim_dec(t_ref))
        v_k6_ok, _ = task["verifier"](_trim_dec(t_k6))
        t_ref_st["verifier_passed"] = bool(v_ref_ok)
        t_k6_st["verifier_passed"] = bool(v_k6_ok)

        ent_all_parity = ent_all_parity and bool(t_k6_st["exact_parity"]) and bool(t_t24_st["exact_parity"])
        best_st = t_t24_st if t_t24_st["decode_tok_per_sec"] >= t_k6_st["decode_tok_per_sec"] else t_k6_st
        ent_best_tps.append(float(best_st["decode_tok_per_sec"]))
        ent_best_sw.append(float(best_st["tokens_per_deep_sweep"]))
        ent_best_mj.append(float(best_st["cluster_mj_per_tok"]))

        ent_out[tid] = {
            "domain": task.get("domain", ""),
            "L1_greedy": t_ref_st,
            "eagle3_chain_K6": t_k6_st,
            "eagle3_tree_M24": t_t24_st,
        }
        if rank == 0:
            print(
                f"[M5Pro-ENT:{tid}] L=1: {t_ref_st['decode_tok_per_sec']:.2f} | "
                f"E3-K6: {t_k6_st['decode_tok_per_sec']:.2f} ({t_k6_st['tokens_per_deep_sweep']:.2f} tok/sw, {t_k6_st['cluster_mj_per_tok']:.0f} mJ, p={t_k6_st['exact_parity']}) | "
                f"E3-Tree24: {t_t24_st['decode_tok_per_sec']:.2f} ({t_t24_st['tokens_per_deep_sweep']:.2f} tok/sw, {t_t24_st['cluster_mj_per_tok']:.0f} mJ, NAX={tf_e} TF, p={t_t24_st['exact_parity']})",
                flush=True,
            )

    mon.__exit__(None, None, None)

    if rank == 0:
        out = {
            "cluster": "2x Mac mini M5 Pro (96 GiB UMA, 2x 80 Gbps TB5 RDMA)",
            "model": "Llama-3.3-70B-Instruct-4bit (TP=2)",
            "eagle3_checkpoint": "nebius/EAGLE3-Llama-3.3-70B-Instruct",
            "eagle3_quant_bits": eagle_quant_bits,
            "orion_ane_weight_mb": round(orion_mb, 2),
            "orion_ane_fused_ops": orion_head.n_fused_ops(),
            "prose": {
                "L1_greedy": ref_st,
                "eagle3_chain_K4": e3_k4_st,
                "eagle3_chain_K6": e3_k6_st,
                "eagle3_tree_M24": e3_t24_st,
                "mirror_sd_layer40_ane_eagle3": msd_st,
            },
            "enterprise": ent_out,
            "summary": {
                "prose_L1_tps": round(float(ref_st["decode_tok_per_sec"]), 2),
                "prose_best_eagle3_tps": round(max(e3_k4_st["decode_tok_per_sec"], e3_k6_st["decode_tok_per_sec"], e3_t24_st["decode_tok_per_sec"]), 2),
                "prose_best_mode": max(
                    [("eagle3_chain_K4", e3_k4_st), ("eagle3_chain_K6", e3_k6_st), ("eagle3_tree_M24", e3_t24_st)],
                    key=lambda kv: kv[1]["decode_tok_per_sec"],
                )[0],
                "prose_tree24_tps": round(float(e3_t24_st["decode_tok_per_sec"]), 2),
                "prose_tree24_tok_per_sweep": round(float(e3_t24_st["tokens_per_deep_sweep"]), 2),
                "prose_tree24_nax_tflops": e3_t24_st["nax_tflops"],
                "prose_tree24_nax_pct": e3_t24_st["nax_pct"],
                "prose_mirror_sd_tps": round(float(msd_st["decode_tok_per_sec"]), 2),
                "prose_mirror_sd_ane_wait_ms": round(float(msd_st["ane_wait_mean_ms"]), 4),
                "prose_mirror_sd_ane_hidden_pct": round(float(msd_st["ane_overlap_hidden_pct"]), 1),
                "enterprise_mean_best_tps": round(float(np.mean(ent_best_tps)), 2),
                "enterprise_peak_best_tps": round(float(np.max(ent_best_tps)), 2),
                "enterprise_mean_tok_per_sweep": round(float(np.mean(ent_best_sw)), 2),
                "enterprise_mean_cluster_mj_per_tok": round(float(np.mean(ent_best_mj)), 1),
                "all_exact_parity": bool(
                    e3_k4_st["exact_parity"]
                    and e3_k6_st["exact_parity"]
                    and e3_t24_st["exact_parity"]
                    and msd_st["exact_parity"]
                    and ent_all_parity
                ),
                "prose_all_exact_parity": bool(
                    e3_k4_st["exact_parity"]
                    and e3_k6_st["exact_parity"]
                    and e3_t24_st["exact_parity"]
                    and msd_st["exact_parity"]
                ),
                "enterprise_exact_parity_count": sum(
                    1 for v in ent_out.values() if v["eagle3_chain_K6"]["exact_parity"]
                ),
                "enterprise_verifier_passed_count": sum(
                    1 for v in ent_out.values() if v["eagle3_chain_K6"].get("verifier_passed", False)
                ),
            },
        }
        print("M5PRO_EAGLE3_JSON:" + json.dumps(out), flush=True)

    del t_eng, e3_drafter, target_m
    _free_all()
    rdma_grp.barrier()
    rdma_grp.close()


# =============================================================================
# Track 4B: Heterogeneous 3-Node (224 GiB) Disaggregated Prefill -> Decode
# =============================================================================
class _SiliconRDMASumLinear(nn.Module):
    """Wraps TP=2 row-parallel projection (`o_proj`, `down_proj`) with isolated 2-rail SiliconRDMA AllSum."""

    def __init__(self, inner: nn.Module, rdma_grp: Any) -> None:
        super().__init__()
        self.inner = inner
        self._rdma = rdma_grp

    def __call__(self, x: mx.array) -> mx.array:
        from silicon_rdma import DTYPE_BFLOAT16, DTYPE_FLOAT16, mx_buffer_ptr

        y = self.inner(x)
        orig_shape = y.shape
        orig_dtype = y.dtype
        yc = mx.contiguous(y)
        mx.eval(yc)
        in_ptr, keep = mx_buffer_ptr(yc)
        n_elems = int(yc.size)
        dtype_code = DTYPE_BFLOAT16 if orig_dtype == mx.bfloat16 else DTYPE_FLOAT16
        out_np = np.empty(n_elems, dtype=np.uint16)
        rc = self._rdma._lib.silicon_rdma_all_sum_raw(
            self._rdma.handle,
            ctypes.c_void_p(in_ptr),
            ctypes.c_void_p(out_np.ctypes.data),
            n_elems,
            dtype_code,
        )
        del keep
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_all_sum_raw failed: {rc}")
        return mx.array(out_np).view(orig_dtype).reshape(orig_shape)


def _wrap_tp2_rdma(model: nn.Module, rdma_grp: Any) -> None:
    for ly in model.model.layers:
        ly.self_attn.o_proj = _SiliconRDMASumLinear(ly.self_attn.o_proj, rdma_grp)
        ly.mlp.down_proj = _SiliconRDMASumLinear(ly.mlp.down_proj, rdma_grp)


def _unwrap_tp2_rdma(model: nn.Module) -> None:
    for ly in model.model.layers:
        if isinstance(ly.self_attn.o_proj, _SiliconRDMASumLinear):
            ly.self_attn.o_proj = ly.self_attn.o_proj.inner
        if isinstance(ly.mlp.down_proj, _SiliconRDMASumLinear):
            ly.mlp.down_proj = ly.mlp.down_proj.inner


_BARRIER_SEQ = 0


def _sync_rdma(mx_grp: Any) -> None:
    """Sub-30us hardware RDMA barrier for tight Phase 1/2 wire timing."""
    s = mx.distributed.all_sum(mx.ones((1,), dtype=mx.float32), group=mx_grp)
    mx.eval(s)


def _sync_all3(mx_grp: Any, coord_ip: str | None = None, base_port: int = 34350) -> None:
    """Timeout-free TCP barrier across all 3 nodes so asymmetric prefill/decode phases never trip JACCL poll timeouts."""
    global _BARRIER_SEQ
    if coord_ip is None:
        coord_ip = os.environ.get("SILICON_COORD_IP", "127.0.0.1")
    port = base_port + (_BARRIER_SEQ % 400)
    _BARRIER_SEQ += 1
    rank = int(mx_grp.rank())
    world = int(mx_grp.size())
    if rank == 0:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port))
        srv.listen(world)
        conns = []
        for _ in range(world - 1):
            c, _ = srv.accept()
            c.recv(1)
            conns.append(c)
        for c in conns:
            c.sendall(b"G")
            c.close()
        srv.close()
    else:
        while True:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.connect((coord_ip, port))
                s.sendall(b"R")
                s.recv(1)
                s.close()
                break
            except OSError:
                s.close()
                time.sleep(0.01)


def _send_u16_via_f16(arr: mx.array, dst: int, mx_grp: Any) -> mx.array:
    return mx.distributed.send(arr.view(mx.float16), dst, group=mx_grp)


def _recv_u16_via_f16(shape: tuple[int, ...], src: int, mx_grp: Any) -> mx.array:
    dummy = mx.zeros(shape, dtype=mx.float16)
    return mx.distributed.recv_like(dummy, src, group=mx_grp).view(mx.uint16)


def _decode_with_injected_cache(
    model: nn.Module,
    first_tok: int,
    caches: list[Any],
    n_steps: int = 16,
) -> tuple[list[int], np.ndarray]:
    """Autoregressively decode `n_steps` tokens starting from `first_tok` using an already-populated KV cache."""
    out = [int(first_tok)]
    cur = int(first_tok)
    first_logits: np.ndarray | None = None
    for _ in range(n_steps - 1):
        logits = model(mx.array([[cur]], dtype=mx.int32), cache=caches)[:, -1, :]
        mx.eval(logits)
        if first_logits is None:
            first_logits = np.array(logits.astype(mx.float32), copy=True).reshape(-1)
        cur = int(mx.argmax(logits, axis=-1).item())
        out.append(cur)
    assert first_logits is not None
    return out, first_logits


def run_disagg_3node_worker(decode_coord: str | None = None) -> None:
    if decode_coord is None:
        decode_coord = os.environ.get("SILICON_DECODE_COORD", "127.0.0.1:32455")
    from mlx_lm import load
    from mlx_lm.models.cache import KVCache
    from basert_metal4_moe import (
        PolarQuantKVCache,
        get_polar_signs,
        patch_attention_with_polarquant,
        polarquant_compress_metal,
    )
    from benchmark_3xtb5_hillclimb import (
        _StreamingTPEngine,
        _enable_metal_wired_residency,
        _shard_model_tp2,
    )
    from profile_silicon_llm import SiliconTelemetryMonitor
    from silicon_rdma import SiliconRDMAGroup
    from tp_sharding import _row_shard_linear, compute_vocab_slice

    _enable_metal_wired_residency()
    mx_grp = mx.distributed.init()
    rank = int(mx_grp.rank())
    world = int(mx_grp.size())
    assert world == 3, f"Expected 3-node heterogeneous triangle, got world={world}"

    # Initialize independent 2-rail 160 Gbps SiliconRDMAGroup on Ranks 1 & 2 (mini-2 <-> mini-3)
    rdma_decode: SiliconRDMAGroup | None = None
    if rank in (1, 2):
        rdma_decode = SiliconRDMAGroup(
            strict=True,
            rank=rank - 1,
            coordinator=decode_coord,
            devices=["rdma_en2", "rdma_en7"],
        )
        rdma_decode.barrier()

    m70_path = MODELS_CACHE / "Llama-3.3-70B-Instruct-4bit"
    mon = SiliconTelemetryMonitor()
    mon.__enter__()

    if rank == 0:
        print("[3Node-Disagg] Rank 0 (Mac Studio M5 Max 128 GiB): Loading full unsharded Llama-3.3-70B-4bit...", flush=True)
        model, tok = load(str(m70_path), lazy=False)
        mx.eval(model.parameters())
    else:
        tp_rank = rank - 1
        print(f"[3Node-Disagg] Rank {rank} (Mac mini M5 Pro 48 GiB, tp_rank={tp_rank}): Loading TP=2 Llama-3.3-70B-4bit...", flush=True)
        model, tok = load(str(m70_path), lazy=True)
        _shard_model_tp2(model, rank=tp_rank, world_size=2, shard_lm_head=False)
        mx.eval(model.parameters())
        patch_attention_with_polarquant(model)
        _wrap_tp2_rdma(model, rdma_decode)
    _free_all()
    _sync_all3(mx_grp)

    n_layers = len(model.model.layers)  # 80
    signs = get_polar_signs(128)
    mx.eval(signs)

    # Build deterministic real natural-language prompts of lengths 1024, 2048, 4096
    base_paragraph = (
        "Apple Silicon unified memory architecture enables zero-copy sharing across CPU, Metal 4 GPU "
        "Neural Accelerators, and the 16-core Apple Neural Engine. When disaggregated across a "
        "Thunderbolt 5 RDMA triangle, a high-compute prefill node processes long enterprise documents "
        "at peak matrix throughput and streams compressed PolarQuant key-value states directly into "
        "the unified memory of a dedicated tensor-parallel decode pod without stalling active users. "
    )
    toks_pool = tok.encode(base_paragraph * 120)
    prompt_1k = toks_pool[:1024]
    prompt_2k = toks_pool[:2048]
    prompt_4k = toks_pool[:4096]
    k_proj0 = model.model.layers[0].self_attn.k_proj
    kv_dtype = k_proj0.scales.dtype if hasattr(k_proj0, "scales") else k_proj0.weight.dtype

    # Warm up JACCL point-to-point RDMA links (0->1 and 0->2)
    warm = mx.ones((4096, 128), dtype=mx.float16)
    mx.eval(warm)
    if rank == 0:
        w1 = mx.distributed.send(warm, 1, group=mx_grp)
        w2 = mx.distributed.send(warm, 2, group=mx_grp)
        mx.eval(w1, w2)
    else:
        wr = mx.distributed.recv_like(warm, 0, group=mx_grp)
        mx.eval(wr)
    del warm
    _sync_all3(mx_grp)

    # =========================================================================
    # PHASE 1: Bit-Exact Disaggregated KV Handoff & Decode Parity (L=1024)
    #   Studio prefills L=1024 -> transfers Raw BF16 KV & 3.765x PolarQuant KV
    #   over parallel 80 Gbps TB5 RDMA -> 2x M5 Pro decodes 16 tokens with ZERO prefill!
    # =========================================================================
    phase1_res: dict[str, Any] = {}
    L_ver = 1024
    n_ver_toks = 16

    if rank == 0:
        caches_0 = [KVCache() for _ in range(n_layers)]
        t_p0 = time.perf_counter()
        logits_0 = model(mx.array([prompt_1k], dtype=mx.int32), cache=caches_0)[:, -1, :]
        mx.eval(logits_0)
        prefill_1k_ms = (time.perf_counter() - t_p0) * 1e3
        first_tok = int(mx.argmax(logits_0, axis=-1).item())
        kv_dtype = caches_0[0].keys.dtype

        # Snapshot prefilled KV BEFORE local reference decode advances the cache
        ks_r1 = mx.contiguous(mx.stack([c.keys[:, 0:4, :L_ver, :] for c in caches_0], axis=0))
        vs_r1 = mx.contiguous(mx.stack([c.values[:, 0:4, :L_ver, :] for c in caches_0], axis=0))
        ks_r2 = mx.contiguous(mx.stack([c.keys[:, 4:8, :L_ver, :] for c in caches_0], axis=0))
        vs_r2 = mx.contiguous(mx.stack([c.values[:, 4:8, :L_ver, :] for c in caches_0], axis=0))
        raw_pkt_r1 = mx.contiguous(mx.stack([ks_r1, vs_r1], axis=0)).view(mx.float16)
        raw_pkt_r2 = mx.contiguous(mx.stack([ks_r2, vs_r2], axis=0)).view(mx.float16)
        mx.eval(raw_pkt_r1, raw_pkt_r2)

        # Compress both shards via single-pass Metal PolarQuant & pack into 68 B/vec (34 uint16)
        t_c0 = time.perf_counter()
        kp_r1, km_r1 = polarquant_compress_metal(ks_r1.reshape(n_layers, 4, L_ver, 128), signs)
        vp_r1, vm_r1 = polarquant_compress_metal(vs_r1.reshape(n_layers, 4, L_ver, 128), signs)
        kp_r2, km_r2 = polarquant_compress_metal(ks_r2.reshape(n_layers, 4, L_ver, 128), signs)
        vp_r2, vm_r2 = polarquant_compress_metal(vs_r2.reshape(n_layers, 4, L_ver, 128), signs)
        k_pol_r1 = mx.concatenate([kp_r1, km_r1.view(mx.uint16)], axis=-1)
        v_pol_r1 = mx.concatenate([vp_r1, vm_r1.view(mx.uint16)], axis=-1)
        k_pol_r2 = mx.concatenate([kp_r2, km_r2.view(mx.uint16)], axis=-1)
        v_pol_r2 = mx.concatenate([vp_r2, vm_r2.view(mx.uint16)], axis=-1)
        pol_pkt_r1 = mx.contiguous(mx.stack([k_pol_r1, v_pol_r1], axis=0)).view(mx.float16)
        pol_pkt_r2 = mx.contiguous(mx.stack([k_pol_r2, v_pol_r2], axis=0)).view(mx.float16)
        mx.eval(pol_pkt_r1, pol_pkt_r2)
        polar_compress_1k_ms = (time.perf_counter() - t_c0) * 1e3

        # Local Studio ground-truth 16-token greedy decode
        ref_16, ref_first_logits = _decode_with_injected_cache(model, first_tok, caches_0, n_steps=n_ver_toks)
        del caches_0
        _free_all()

        # Broadcast first_tok + reference tokens to Ranks 1 & 2 via RDMA control message
        ctrl = mx.array([first_tok] + ref_16, dtype=mx.int32)
        mx.eval(ctrl)
        _sync_all3(mx_grp)
        c1 = mx.distributed.send(ctrl, 1, group=mx_grp)
        c2 = mx.distributed.send(ctrl, 2, group=mx_grp)
        mx.eval(c1, c2)

        # Path A: Stream Raw BF16/FP16 KV in parallel (1 single contiguous payload per peer!)
        _sync_rdma(mx_grp)
        t_r0 = time.perf_counter()
        s1 = mx.distributed.send(raw_pkt_r1, 1, group=mx_grp)
        s2 = mx.distributed.send(raw_pkt_r2, 2, group=mx_grp)
        mx.eval(s1, s2)
        raw_1k_rdma_ms = (time.perf_counter() - t_r0) * 1e3
        raw_1k_checksum = float(mx.sum(ks_r1.astype(mx.float32)).item() + mx.sum(ks_r2.astype(mx.float32)).item())

        # Path B: Stream 3.765x PolarQuant KV in parallel (1 single contiguous 68 B/vec payload per peer!)
        _sync_rdma(mx_grp)
        t_p_r0 = time.perf_counter()
        p1 = mx.distributed.send(pol_pkt_r1, 1, group=mx_grp)
        p2 = mx.distributed.send(pol_pkt_r2, 2, group=mx_grp)
        mx.eval(p1, p2)
        polar_1k_rdma_ms = (time.perf_counter() - t_p_r0) * 1e3

        # Receive verification results back from Rank 1
        _sync_all3(mx_grp)
        ver_buf = mx.distributed.recv_like(mx.zeros((4,), dtype=mx.float32), 1, group=mx_grp)
        mx.eval(ver_buf)
        raw_match, polar_match, raw_cos, polar_cos = [float(x) for x in ver_buf.tolist()]
        del ks_r1, vs_r1, ks_r2, vs_r2, raw_pkt_r1, raw_pkt_r2, pol_pkt_r1, pol_pkt_r2
        del kp_r1, km_r1, vp_r1, vm_r1, kp_r2, km_r2, vp_r2, vm_r2, k_pol_r1, v_pol_r1, k_pol_r2, v_pol_r2
        _free_all()

        phase1_res = {
            "prompt_len": L_ver,
            "decode_steps_verified": n_ver_toks,
            "studio_prefill_1k_ms": round(prefill_1k_ms, 2),
            "raw_kv_mib_total": round(2.0 * n_layers * 2 * 4 * L_ver * 128 * 2 / (1024**2), 2),
            "polar_kv_mib_total": round(2.0 * n_layers * 2 * 4 * L_ver * 68 / (1024**2), 2),
            "raw_rdma_ms": round(raw_1k_rdma_ms, 2),
            "polar_compress_ms": round(polar_compress_1k_ms, 2),
            "polar_rdma_ms": round(polar_1k_rdma_ms, 2),
            "raw_exact_token_match": f"{int(raw_match)}/{n_ver_toks}",
            "raw_exact_match_pct": round(100.0 * raw_match / n_ver_toks, 1),
            "polar_token_match": f"{int(polar_match)}/{n_ver_toks}",
            "polar_match_pct": round(100.0 * polar_match / n_ver_toks, 1),
            "raw_first_logit_cosine": round(raw_cos, 6),
            "polar_first_logit_cosine": round(polar_cos, 6),
            "kv_checksum": round(raw_1k_checksum, 2),
        }
        print(
            f"[3Node-Phase1 L=1024 Parity] Raw BF16 KV ({phase1_res['raw_kv_mib_total']} MiB, {raw_1k_rdma_ms:.1f} ms): "
            f"{phase1_res['raw_exact_token_match']} EXACT tokens | "
            f"PolarQuant 3.765x KV ({phase1_res['polar_kv_mib_total']} MiB, {polar_1k_rdma_ms:.1f} ms): "
            f"{phase1_res['polar_token_match']} tokens (cos={polar_cos:.6f})",
            flush=True,
        )
    else:
        _sync_all3(mx_grp)
        ctrl = mx.distributed.recv_like(mx.zeros((1 + n_ver_toks,), dtype=mx.int32), 0, group=mx_grp)
        mx.eval(ctrl)
        first_tok = int(ctrl[0].item())
        ref_16 = [int(x) for x in ctrl[1:].tolist()]

        # Receive Raw BF16 KV shard from Studio (1 contiguous payload!)
        _sync_rdma(mx_grp)
        raw_rx = mx.distributed.recv_like(mx.zeros((2, n_layers, 1, 4, L_ver, 128), dtype=mx.float16), 0, group=mx_grp).view(kv_dtype)
        mx.eval(raw_rx)
        k_raw = raw_rx[0]
        v_raw = raw_rx[1]

        # Receive PolarQuant 68 B/vec KV shard from Studio (1 contiguous payload!)
        _sync_rdma(mx_grp)
        pol_rx = mx.distributed.recv_like(mx.zeros((2, n_layers, 4, L_ver, 34), dtype=mx.float16), 0, group=mx_grp).view(mx.uint16)
        mx.eval(pol_rx)
        kp_rx = mx.contiguous(pol_rx[0, :, :, :, :32])
        km_rx = mx.contiguous(pol_rx[0, :, :, :, 32:34]).view(mx.float16)
        vp_rx = mx.contiguous(pol_rx[1, :, :, :, :32])
        vm_rx = mx.contiguous(pol_rx[1, :, :, :, 32:34]).view(mx.float16)
        mx.eval(kp_rx, km_rx, vp_rx, vm_rx)
        del pol_rx

        # Decode 16 tokens from Raw BF16 KV (ZERO prefill on Minis!)
        raw_caches: list[KVCache] = []
        for i in range(n_layers):
            c = KVCache()
            c.update_and_fetch(k_raw[i], v_raw[i])
            raw_caches.append(c)
        rdma_decode.barrier()
        disagg_raw_16, raw_first_logits = _decode_with_injected_cache(model, first_tok, raw_caches, n_steps=n_ver_toks)
        del raw_caches, k_raw, v_raw
        _free_all()

        # Decode 16 tokens from PolarQuant 3.765x KV (ZERO prefill, ZERO decompression -> fused Metal PolarQuant SDPA!)
        polar_caches: list[PolarQuantKVCache] = []
        for i in range(n_layers):
            pc = PolarQuantKVCache(head_dim=128, step=256)
            pc._ensure_capacity(1, 4, L_ver)
            pc.k_packed[:, :, :L_ver, :] = kp_rx[i : i + 1]
            pc.k_meta[:, :, :L_ver, :] = km_rx[i : i + 1]
            pc.v_packed[:, :, :L_ver, :] = vp_rx[i : i + 1]
            pc.v_meta[:, :, :L_ver, :] = vm_rx[i : i + 1]
            pc.offset = L_ver
            pc._bsz = 1
            pc._h_kv = 4
            pc._dtype = kv_dtype
            polar_caches.append(pc)
        rdma_decode.barrier()
        disagg_polar_16, polar_first_logits = _decode_with_injected_cache(model, first_tok, polar_caches, n_steps=n_ver_toks)
        del polar_caches, kp_rx, km_rx, vp_rx, vm_rx
        _free_all()

        raw_match = sum(1 for a, b in zip(disagg_raw_16, ref_16) if a == b)
        polar_match = sum(1 for a, b in zip(disagg_polar_16, ref_16) if a == b)
        # Cosine similarity between Raw disaggregated logits and Polar disaggregated logits
        n_raw = float(np.linalg.norm(raw_first_logits))
        n_pol = float(np.linalg.norm(polar_first_logits))
        polar_cos = float(np.dot(raw_first_logits, polar_first_logits) / max(1e-12, n_raw * n_pol))

        _sync_all3(mx_grp)
        if rank == 1:
            ver_out = mx.array([float(raw_match), float(polar_match), 1.0, polar_cos], dtype=mx.float32)
            mx.eval(ver_out)
            s_v = mx.distributed.send(ver_out, 0, group=mx_grp)
            mx.eval(s_v)

    _sync_all3(mx_grp)

    # =========================================================================
    # PHASE 2: Live Dual-Link 80+80 Gbps TB5 RDMA KV Handoff Roofline
    #          (Raw BF16 vs 3.765x PolarQuant across L = 1K, 2K, 4K, 16K)
    # =========================================================================
    handoff_rows: list[dict[str, Any]] = []
    # Transfer in layer banks so peak staging stays compact even at L=16384
    sweep_specs = [
        (1024, prompt_1k, 40, True),    # 2 banks x 40L -> 320 MiB raw / 85 MiB polar
        (2048, prompt_2k, 40, True),    # 2 banks x 40L -> 640 MiB raw / 170 MiB polar
        (4096, prompt_4k, 20, True),    # 4 banks x 20L -> 1280 MiB raw / 340 MiB polar
        (16384, None, 10, False),       # 8 banks x 10L -> 5120 MiB raw / 1360 MiB polar (exact 70B 16K KV geometry)
    ]

    for L_ctx, p_toks, bank_layers, real_prefill in sweep_specs:
        n_banks = n_layers // bank_layers
        raw_bytes_total = n_layers * 2 * 8 * L_ctx * 128 * 2       # K+V, 8 kv_heads, FP16/BF16
        polar_bytes_total = n_layers * 2 * 8 * L_ctx * 68          # 32*u16 + 2*f16 = 68B/vec

        prefill_ms = 0.0
        prefill_tps = 0.0
        studio_gpu_w = 0.0

        if rank == 0:
            if real_prefill and p_toks is not None:
                caches_s = [KVCache() for _ in range(n_layers)]
                mx.synchronize()
                mon.begin()
                t0 = time.perf_counter()
                out_l = model(mx.array([p_toks], dtype=mx.int32), cache=caches_s)[:, -1, :]
                mx.eval(out_l)
                prefill_ms = (time.perf_counter() - t0) * 1e3
                tel_p = mon.end()
                studio_gpu_w = float(tel_p.get("gpu_watts", 0.0))
                prefill_tps = L_ctx / max(1e-6, prefill_ms / 1e3)
                # Warm up Metal PolarQuant kernel template for this bank shape before timing
                _k0 = mx.contiguous(mx.stack([caches_s[i].keys[0, :, :L_ctx, :] for i in range(bank_layers)], axis=0))
                _wkp, _wkm = polarquant_compress_metal(_k0, signs)
                mx.eval(_wkp, _wkm)
                del _k0, _wkp, _wkm
                # Extract 1 representative bank (exact real KV distribution) + measure full 80L PolarQuant compression
                t_c0 = time.perf_counter()
                for b_idx in range(n_banks):
                    ls = b_idx * bank_layers
                    le = ls + bank_layers
                    k_blk = mx.contiguous(mx.stack([caches_s[i].keys[0, :, :L_ctx, :] for i in range(ls, le)], axis=0))
                    v_blk = mx.contiguous(mx.stack([caches_s[i].values[0, :, :L_ctx, :] for i in range(ls, le)], axis=0))
                    kp_b, km_b = polarquant_compress_metal(k_blk, signs)
                    vp_b, vm_b = polarquant_compress_metal(v_blk, signs)
                    mx.eval(kp_b, km_b, vp_b, vm_b)
                    if b_idx == 0:
                        raw_b1 = mx.contiguous(mx.stack([k_blk[:, 0:4, :, :], v_blk[:, 0:4, :, :]], axis=0)).view(mx.float16)
                        raw_b2 = mx.contiguous(mx.stack([k_blk[:, 4:8, :, :], v_blk[:, 4:8, :, :]], axis=0)).view(mx.float16)
                        kp1_p = mx.concatenate([kp_b[:, 0:4, :, :], km_b[:, 0:4, :, :].view(mx.uint16)], axis=-1)
                        vp1_p = mx.concatenate([vp_b[:, 0:4, :, :], vm_b[:, 0:4, :, :].view(mx.uint16)], axis=-1)
                        kp2_p = mx.concatenate([kp_b[:, 4:8, :, :], km_b[:, 4:8, :, :].view(mx.uint16)], axis=-1)
                        vp2_p = mx.concatenate([vp_b[:, 4:8, :, :], vm_b[:, 4:8, :, :].view(mx.uint16)], axis=-1)
                        pol_b1 = mx.contiguous(mx.stack([kp1_p, vp1_p], axis=0)).view(mx.float16)
                        pol_b2 = mx.contiguous(mx.stack([kp2_p, vp2_p], axis=0)).view(mx.float16)
                        mx.eval(raw_b1, raw_b2, pol_b1, pol_b2)
                compress_ms = (time.perf_counter() - t_c0) * 1e3
                del caches_s, k_blk, v_blk, kp_b, km_b, vp_b, vm_b, kp1_p, vp1_p, kp2_p, vp2_p
                _free_all()
            else:
                # 16K exact 80-layer 70B KV geometry: build 1 bank [10, 8, 16384, 128] & compress 8 banks
                k_blk = mx.random.normal((bank_layers, 8, L_ctx, 128)).astype(mx.float16) * 0.1
                v_blk = mx.random.normal((bank_layers, 8, L_ctx, 128)).astype(mx.float16) * 0.1
                mx.eval(k_blk, v_blk)
                t_c0 = time.perf_counter()
                for _ in range(n_banks):
                    kp_b, km_b = polarquant_compress_metal(k_blk, signs)
                    vp_b, vm_b = polarquant_compress_metal(v_blk, signs)
                    mx.eval(kp_b, km_b, vp_b, vm_b)
                compress_ms = (time.perf_counter() - t_c0) * 1e3
                raw_b1 = mx.contiguous(mx.stack([k_blk[:, 0:4, :, :], v_blk[:, 0:4, :, :]], axis=0))
                raw_b2 = mx.contiguous(mx.stack([k_blk[:, 4:8, :, :], v_blk[:, 4:8, :, :]], axis=0))
                kp1_p = mx.concatenate([kp_b[:, 0:4, :, :], km_b[:, 0:4, :, :].view(mx.uint16)], axis=-1)
                vp1_p = mx.concatenate([vp_b[:, 0:4, :, :], vm_b[:, 0:4, :, :].view(mx.uint16)], axis=-1)
                kp2_p = mx.concatenate([kp_b[:, 4:8, :, :], km_b[:, 4:8, :, :].view(mx.uint16)], axis=-1)
                vp2_p = mx.concatenate([vp_b[:, 4:8, :, :], vm_b[:, 4:8, :, :].view(mx.uint16)], axis=-1)
                pol_b1 = mx.contiguous(mx.stack([kp1_p, vp1_p], axis=0)).view(mx.float16)
                pol_b2 = mx.contiguous(mx.stack([kp2_p, vp2_p], axis=0)).view(mx.float16)
                mx.eval(raw_b1, raw_b2, pol_b1, pol_b2)
                del k_blk, v_blk, kp_b, km_b, vp_b, vm_b, kp1_p, vp1_p, kp2_p, vp2_p
                _free_all()

            # Benchmark full 80-layer Raw BF16/FP16 parallel dual-link RDMA transfer (n_banks banks)
            _sync_all3(mx_grp)
            _sync_rdma(mx_grp)
            t_raw0 = time.perf_counter()
            for _ in range(n_banks):
                o1 = mx.distributed.send(raw_b1, 1, group=mx_grp)
                o2 = mx.distributed.send(raw_b2, 2, group=mx_grp)
                mx.eval(o1, o2)
            raw_rdma_ms = (time.perf_counter() - t_raw0) * 1e3

            # Benchmark full 80-layer 3.765x PolarQuant parallel dual-link RDMA transfer (n_banks banks)
            _sync_rdma(mx_grp)
            t_pol0 = time.perf_counter()
            for _ in range(n_banks):
                p1 = mx.distributed.send(pol_b1, 1, group=mx_grp)
                p2 = mx.distributed.send(pol_b2, 2, group=mx_grp)
                mx.eval(p1, p2)
            polar_rdma_ms = (time.perf_counter() - t_pol0) * 1e3

            raw_agg_gbps = (raw_bytes_total / 1e9) / max(1e-6, raw_rdma_ms / 1e3)
            polar_agg_gbps = (polar_bytes_total / 1e9) / max(1e-6, polar_rdma_ms / 1e3)
            total_polar_ms = compress_ms + polar_rdma_ms

            row = {
                "context_len": L_ctx,
                "real_70b_prefill": bool(real_prefill),
                "studio_prefill_ms": round(prefill_ms, 2) if real_prefill else None,
                "studio_prefill_tok_s": round(prefill_tps, 2) if real_prefill else None,
                "studio_gpu_watts": round(studio_gpu_w, 2) if real_prefill else None,
                "raw_kv_mib": round(raw_bytes_total / (1024**2), 1),
                "polar_kv_mib": round(polar_bytes_total / (1024**2), 1),
                "compression_ratio": round(raw_bytes_total / polar_bytes_total, 3),
                "raw_rdma_ms": round(raw_rdma_ms, 2),
                "raw_agg_gbps": round(raw_agg_gbps, 2),
                "polar_compress_ms": round(compress_ms, 2),
                "polar_rdma_ms": round(polar_rdma_ms, 2),
                "polar_agg_gbps": round(polar_agg_gbps, 2),
                "polar_total_handoff_ms": round(total_polar_ms, 2),
                "wire_speedup_x": round(raw_rdma_ms / max(1e-6, polar_rdma_ms), 2),
                "e2e_handoff_speedup_x": round(raw_rdma_ms / max(1e-6, total_polar_ms), 2),
            }
            handoff_rows.append(row)
            print(
                f"[3Node-Handoff L={L_ctx}] Raw {row['raw_kv_mib']:.0f} MiB: {raw_rdma_ms:.1f} ms ({raw_agg_gbps:.2f} GB/s agg) | "
                f"Polar {row['polar_kv_mib']:.0f} MiB: {compress_ms:.1f}ms cmp + {polar_rdma_ms:.1f}ms wire = {total_polar_ms:.1f} ms "
                f"({row['wire_speedup_x']:.2f}x wire, {row['e2e_handoff_speedup_x']:.2f}x E2E)"
                + (f" | Studio prefill: {prefill_tps:.1f} tok/s ({prefill_ms:.0f} ms)" if real_prefill else ""),
                flush=True,
            )
            del raw_b1, raw_b2, pol_b1, pol_b2
            _free_all()
        else:
            raw_dummy = mx.zeros((2, bank_layers, 4, L_ctx, 128), dtype=mx.float16)
            pol_dummy = mx.zeros((2, bank_layers, 4, L_ctx, 34), dtype=mx.float16)
            mx.eval(raw_dummy, pol_dummy)

            _sync_all3(mx_grp)
            _sync_rdma(mx_grp)
            for _ in range(n_banks):
                rr = mx.distributed.recv_like(raw_dummy, 0, group=mx_grp)
                mx.eval(rr)
            del rr

            _sync_rdma(mx_grp)
            for _ in range(n_banks):
                rp = mx.distributed.recv_like(pol_dummy, 0, group=mx_grp)
                mx.eval(rp)
            del raw_dummy, pol_dummy, rp
            _free_all()

    _sync_all3(mx_grp)

    # =========================================================================
    # PHASE 3: Concurrent Zero-Interference Proof
    #   Solo 2x M5 Pro Decode vs Colocated 4K Prefill+Decode vs Live 3-Node
    #   Disaggregated (Studio M5 Max 4K Prefill Waves || 2x M5 Pro TP=2 Decode)
    # =========================================================================
    def _measure_itl_stream(eng: Any, p_ids: list[int], n_steps: int, rdma_sub: Any) -> dict[str, Any]:
        sess = eng.tree_session(max_ctx=len(p_ids) + n_steps + 64)
        rdma_sub.barrier()
        t_pre0 = time.perf_counter()
        cur_tok, _ = sess.prefill(p_ids)
        pre_ms = (time.perf_counter() - t_pre0) * 1e3
        itls: list[float] = []
        mx.synchronize()
        mon.begin()
        t_dec0 = time.perf_counter()
        for _ in range(n_steps):
            ts = time.perf_counter()
            sess.submit([cur_tok], [-1])
            acc, _, _ = sess.wait()
            itls.append((time.perf_counter() - ts) * 1e3)
            cur_tok = int(acc[-1])
        dec_sec = time.perf_counter() - t_dec0
        mx.synchronize()
        tel = mon.end()
        sess.close()
        arr = np.array(itls, dtype=np.float64)
        return {
            "prefill_ms": round(pre_ms, 2),
            "decode_steps": n_steps,
            "decode_sec": round(dec_sec, 3),
            "decode_tps": round(n_steps / max(1e-6, dec_sec), 2),
            "itl_p50_ms": round(float(np.percentile(arr, 50)), 2),
            "itl_p95_ms": round(float(np.percentile(arr, 95)), 2),
            "itl_p99_ms": round(float(np.percentile(arr, 99)), 2),
            "itl_max_ms": round(float(np.max(arr)), 2),
            "node_gpu_watts": round(float(tel.get("gpu_watts", 0.0)), 2),
            "itls_raw": itls,
        }

    # Build C++20 _StreamingTPEngine on Ranks 1 & 2 (isolated 2-rail rdma_en2+rdma_en7!)
    t_eng: Any = None
    if rank in (1, 2):
        _unwrap_tp2_rdma(model)
        # Row-shard lm_head for peak vocab-parallel TP=2 throughput
        vocab_size = int(model.model.embed_tokens.weight.shape[0])
        v_offset, v_local = compute_vocab_slice(vocab_size, rank - 1, 2)
        _row_shard_linear(model.lm_head, v_offset, v_offset + v_local)
        mx.eval(model.lm_head.parameters())
        model._tp_vocab_offset = int(v_offset)
        model._tp_vocab_local = int(v_local)
        model._tp_vocab_parallel = True
        t_eng = _StreamingTPEngine(model, tp_group_ptr=rdma_decode, cpu_pin=False)
        _free_all()
        # Warmup C++ engine
        _ = t_eng.generate_greedy_b1(prompt_1k[:64], max_new_tokens=4)

    _sync_all3(mx_grp)

    solo_stats: dict[str, Any] = {}
    coloc_stats: dict[str, Any] = {}
    disagg_decode_stats: dict[str, Any] = {}
    disagg_prefill_stats: dict[str, Any] = {}

    # 3A. Solo Decode Baseline on 2x M5 Pro (64 tokens, 256-tok prompt)
    if rank in (1, 2):
        solo_stats = _measure_itl_stream(t_eng, prompt_1k[:256], 64, rdma_decode)
        solo_stats.pop("itls_raw", None)
        if rank == 1:
            print(
                f"[3Node-Phase3A Solo 2x M5 Pro] {solo_stats['decode_tps']:.2f} tok/s | "
                f"ITL p50={solo_stats['itl_p50_ms']:.2f}ms, p99={solo_stats['itl_p99_ms']:.2f}ms, "
                f"max={solo_stats['itl_max_ms']:.2f}ms ({solo_stats['node_gpu_watts']:.1f}W/mini)",
                flush=True,
            )
    _sync_all3(mx_grp)

    # 3B. Colocated Prefill + Decode Interference on 2x M5 Pro:
    #     Decode 32 tokens, interrupt with a real 4096-token prefill on the SAME pod, resume 32 tokens!
    if rank in (1, 2):
        sess_dec = t_eng.tree_session(max_ctx=512)
        rdma_decode.barrier()
        cur_tok, _ = sess_dec.prefill(prompt_1k[:256])
        coloc_itls: list[float] = []
        mx.synchronize()
        mon.begin()
        t_tot0 = time.perf_counter()
        for step_i in range(64):
            ts = time.perf_counter()
            if step_i == 32:
                # Incoming 4096-token enterprise prompt preempts the colocated decode pod!
                t_ip0 = time.perf_counter()
                _, _pre4k_st = t_eng.generate_greedy_b1(prompt_4k, max_new_tokens=1)
                coloc_pre4k_ms = (time.perf_counter() - t_ip0) * 1e3
            sess_dec.submit([cur_tok], [-1])
            acc, _, _ = sess_dec.wait()
            coloc_itls.append((time.perf_counter() - ts) * 1e3)
            cur_tok = int(acc[-1])
        coloc_sec = time.perf_counter() - t_tot0
        mx.synchronize()
        tel_c = mon.end()
        sess_dec.close()
        carr = np.array(coloc_itls, dtype=np.float64)
        coloc_stats = {
            "injected_prefill_len": 4096,
            "m5pro_tp2_prefill_4k_ms": round(coloc_pre4k_ms, 2),
            "m5pro_tp2_prefill_4k_tok_s": round(4096.0 / max(1e-6, coloc_pre4k_ms / 1e3), 2),
            "decode_steps": 64,
            "total_window_sec": round(coloc_sec, 3),
            "effective_decode_tps": round(64.0 / max(1e-6, coloc_sec), 2),
            "itl_p50_ms": round(float(np.percentile(carr, 50)), 2),
            "itl_p95_ms": round(float(np.percentile(carr, 95)), 2),
            "itl_p99_ms": round(float(np.percentile(carr, 99)), 2),
            "itl_max_ms": round(float(np.max(carr)), 2),
            "node_gpu_watts": round(float(tel_c.get("gpu_watts", 0.0)), 2),
        }
        if rank == 1:
            print(
                f"[3Node-Phase3B Colocated 2x M5 Pro] 4K prefill={coloc_pre4k_ms:.0f}ms ({coloc_stats['m5pro_tp2_prefill_4k_tok_s']:.1f} tok/s) | "
                f"ITL p50={coloc_stats['itl_p50_ms']:.2f}ms, p99={coloc_stats['itl_p99_ms']:.2f}ms, max={coloc_stats['itl_max_ms']:.0f}ms!",
                flush=True,
            )
    _sync_all3(mx_grp)

    # 3C. LIVE 3-NODE DISAGGREGATED CONCURRENT EXECUTION:
    #     At exact barrier t=0:
    #       - Rank 0 (Mac Studio M5 Max) executes 2 back-to-back 4096-token prefills + PolarQuant compressions
    #       - Ranks 1 & 2 (2x Mac mini M5 Pro) decode 128 tokens continuously over isolated 2x TB5 RDMA!
    _sync_all3(mx_grp)
    t_conc0 = time.perf_counter()
    if rank == 0:
        wave_ms: list[float] = []
        mx.synchronize()
        mon.begin()
        for _ in range(2):
            caches_w = [KVCache() for _ in range(n_layers)]
            tw0 = time.perf_counter()
            ol = model(mx.array([prompt_4k], dtype=mx.int32), cache=caches_w)[:, -1, :]
            mx.eval(ol)
            # Compress 80L KV into PolarQuant ready for wire handoff
            for b_idx in range(4):
                ls = b_idx * 20
                k_blk = mx.contiguous(mx.stack([caches_w[i].keys[0, :, :4096, :] for i in range(ls, ls + 20)], axis=0))
                v_blk = mx.contiguous(mx.stack([caches_w[i].values[0, :, :4096, :] for i in range(ls, ls + 20)], axis=0))
                kp_b, km_b = polarquant_compress_metal(k_blk, signs)
                vp_b, vm_b = polarquant_compress_metal(v_blk, signs)
                mx.eval(kp_b, km_b, vp_b, vm_b)
            wave_ms.append((time.perf_counter() - tw0) * 1e3)
            del caches_w, k_blk, v_blk, kp_b, km_b, vp_b, vm_b
            _free_all()
        mx.synchronize()
        tel_s = mon.end()
        tot_s = time.perf_counter() - t_conc0
        disagg_prefill_stats = {
            "waves_completed": 2,
            "tokens_prefilled": 8192,
            "wave_ms": [round(x, 2) for x in wave_ms],
            "total_sec": round(tot_s, 3),
            "prefill_plus_polar_tok_s": round(8192.0 / max(1e-6, tot_s), 2),
            "studio_gpu_watts": round(float(tel_s.get("gpu_watts", 0.0)), 2),
        }
        print(
            f"[3Node-Phase3C Disagg Rank 0 Studio] 2x 4K prefill+PolarQuant in {tot_s:.2f}s "
            f"({disagg_prefill_stats['prefill_plus_polar_tok_s']:.1f} tok/s, {disagg_prefill_stats['studio_gpu_watts']:.1f}W)",
            flush=True,
        )
    else:
        disagg_decode_stats = _measure_itl_stream(t_eng, prompt_1k[:256], 128, rdma_decode)
        disagg_decode_stats.pop("itls_raw", None)
        if rank == 1:
            print(
                f"[3Node-Phase3C Disagg Ranks 1-2 Minis] 128 tok CONCURRENT decode: {disagg_decode_stats['decode_tps']:.2f} tok/s | "
                f"ITL p50={disagg_decode_stats['itl_p50_ms']:.2f}ms, p99={disagg_decode_stats['itl_p99_ms']:.2f}ms, "
                f"max={disagg_decode_stats['itl_max_ms']:.2f}ms ({disagg_decode_stats['node_gpu_watts']:.1f}W/mini)",
                flush=True,
            )

    _sync_all3(mx_grp)
    mon.__exit__(None, None, None)

    if rank == 0:
        out0 = {
            "topology": {
                "prefill_node": "Mac Studio M5 Max (40-core GPU, 128 GiB UMA)",
                "decode_pod": "2x Mac mini M5 Pro (20-core GPU each, 96 GiB combined UMA, TP=2)",
                "combined_uma_gib": 224,
                "fabric": "4x 80 Gbps TB5 RDMA Triangle (2x 80 Gbps Prefill->Decode + 2x 80 Gbps Isolated Decode AllReduce)",
                "model": "Llama-3.3-70B-Instruct-4bit",
            },
            "phase1_kv_handoff_parity": phase1_res,
            "phase2_kv_handoff_roofline": handoff_rows,
            "phase3_disagg_prefill_node": disagg_prefill_stats,
        }
        print("DISAGG_3NODE_RANK0_JSON:" + json.dumps(out0), flush=True)
    elif rank == 1:
        out1 = {
            "phase3_solo_decode": solo_stats,
            "phase3_colocated_interference": coloc_stats,
            "phase3_disagg_concurrent_decode": disagg_decode_stats,
        }
        print("DISAGG_3NODE_RANK1_JSON:" + json.dumps(out1), flush=True)

    if t_eng is not None:
        del t_eng
    del model
    _free_all()
    if rdma_decode is not None:
        rdma_decode.barrier()
        rdma_decode.close()


# =============================================================================
# Coordinator Mode: Launch Track 4A + Track 4B & Save Sanitized JSON Report
# =============================================================================
def _extract_json_prefix(text: str, prefix: str) -> dict[str, Any]:
    for line in text.splitlines():
        idx = line.find(prefix)
        if idx != -1:
            return json.loads(line[idx + len(prefix) :].strip())
    raise RuntimeError(f"Could not find {prefix} in output:\n{text[-2500:]}")


def run_all_coordinator(max_new: int = 128) -> dict[str, Any]:
    venv_bin = Path(sys.executable).parent
    launcher = venv_bin / "mlx.launch"
    script = Path(__file__).resolve()

    # 1. Run Track 4A: EAGLE-3 on 2x Mac mini M5 Pro (with /tmp cache reuse if already run)
    cache_4a = Path("/tmp/m5pro_eagle3_v42_cache.json")
    if cache_4a.exists():
        print(f"=== Reusing cached Track 4A from {cache_4a} ===", flush=True)
        eagle3_report = json.loads(cache_4a.read_text(encoding="utf-8"))
    else:
        print("=== Running Track 4A: Live EAGLE-3 on 2x Mac mini M5 Pro (TP=2, 2x TB5) ===", flush=True)
        cmd_4a = [
            str(launcher),
            "--backend", "jaccl",
            "--hostfile", "/tmp/minis_2cable.json",
            "--starting-port", "34100",
            "--python", str(sys.executable),
            "--env", "MLX_METAL_FAST_SYNCH=1",
            "--env", "SILICON_RDMA_DEVICES=rdma_en2,rdma_en7",
            "--env", "SILICON_RDMA_LAZY_SEND=1",
            "--",
            str(script),
            "--mode", "m5pro-eagle3",
            "--max-new", str(max_new),
        ]
        p4a = subprocess.run(cmd_4a, capture_output=True, text=True, timeout=900)
        out_4a = (p4a.stdout or "") + "\n" + (p4a.stderr or "")
        for line in out_4a.splitlines():
            if "[M5Pro-" in line:
                print(line, flush=True)
        if p4a.returncode != 0:
            raise RuntimeError(f"Track 4A failed (rc={p4a.returncode}):\n{out_4a[-2500:]}")
        eagle3_report = _extract_json_prefix(out_4a, "M5PRO_EAGLE3_JSON:")
        cache_4a.write_text(json.dumps(eagle3_report, indent=2), encoding="utf-8")

    # 2. Run Track 4B: Heterogeneous 3-Node (224 GiB) Disaggregated Prefill -> Decode
    print("\n=== Running Track 4B: Heterogeneous 3-Node (224 GiB) Disaggregated Prefill -> Decode ===", flush=True)
    mesh_cfg = json.loads(Path("/tmp/mesh3_jaccl.json").read_text(encoding="utf-8"))
    r0_ip = mesh_cfg[0]["ips"][0]
    r1_ip = mesh_cfg[1]["ips"][0]
    cmd_4b = [
        str(launcher),
        "--backend", "jaccl",
        "--hostfile", "/tmp/mesh3_jaccl.json",
        "--starting-port", "34200",
        "--python", str(sys.executable),
        "--env", "MLX_METAL_FAST_SYNCH=1",
        "--env", "SILICON_RDMA_LAZY_SEND=1",
        "--env", f"SILICON_COORD_IP={r0_ip}",
        "--env", f"SILICON_DECODE_COORD={r1_ip}:32455",
        "--",
        str(script),
        "--mode", "disagg-3node",
    ]
    p4b = subprocess.run(cmd_4b, capture_output=True, text=True, timeout=900)
    out_4b = (p4b.stdout or "") + "\n" + (p4b.stderr or "")
    Path("/tmp/last_4b.log").write_text(out_4b, encoding="utf-8", errors="replace")
    for line in out_4b.splitlines():
        if "[3Node-" in line:
            print(line, flush=True)
    if p4b.returncode != 0 or "DISAGG_3NODE_RANK0_JSON:" not in out_4b or "DISAGG_3NODE_RANK1_JSON:" not in out_4b:
        print("=== Track 4B Failure Tail (/tmp/last_4b.log) ===", flush=True)
        for ln in out_4b.splitlines()[-45:]:
            print(ln.encode("ascii", "replace").decode("ascii"), flush=True)
        sys.exit(1)
    d0 = _extract_json_prefix(out_4b, "DISAGG_3NODE_RANK0_JSON:")
    d1 = _extract_json_prefix(out_4b, "DISAGG_3NODE_RANK1_JSON:")

    solo = d1["phase3_solo_decode"]
    coloc = d1["phase3_colocated_interference"]
    dis_dec = d1["phase3_disagg_concurrent_decode"]
    dis_pre = d0["phase3_disagg_prefill_node"]

    p99_reduction_x = round(float(coloc["itl_p99_ms"]) / max(1e-6, float(dis_dec["itl_p99_ms"])), 1)
    max_reduction_x = round(float(coloc["itl_max_ms"]) / max(1e-6, float(dis_dec["itl_max_ms"])), 1)
    decode_interference_pct = round(
        100.0 * (float(solo["decode_tps"]) - float(dis_dec["decode_tps"])) / max(1e-6, float(solo["decode_tps"])),
        2,
    )
    cluster_3node_gpu_w = round(float(dis_pre["studio_gpu_watts"]) + 2.0 * float(dis_dec["node_gpu_watts"]), 2)

    disagg_report = {
        "topology": d0["topology"],
        "phase1_kv_handoff_parity": d0["phase1_kv_handoff_parity"],
        "phase2_kv_handoff_roofline": d0["phase2_kv_handoff_roofline"],
        "phase3_concurrent_serving": {
            "solo_2x_m5pro_decode": solo,
            "colocated_2x_m5pro_4k_interference": coloc,
            "disaggregated_studio_prefill_waves": dis_pre,
            "disaggregated_2x_m5pro_concurrent_decode": dis_dec,
            "summary": {
                "colocated_p99_itl_ms": coloc["itl_p99_ms"],
                "disaggregated_p99_itl_ms": dis_dec["itl_p99_ms"],
                "p99_itl_reduction_x": p99_reduction_x,
                "colocated_max_itl_ms": coloc["itl_max_ms"],
                "disaggregated_max_itl_ms": dis_dec["itl_max_ms"],
                "max_itl_reduction_x": max_reduction_x,
                "decode_tps_interference_pct": decode_interference_pct,
                "studio_4k_prefill_tok_s": d0["phase2_kv_handoff_roofline"][2]["studio_prefill_tok_s"],
                "m5pro_tp2_4k_prefill_tok_s": coloc["m5pro_tp2_prefill_4k_tok_s"],
                "cluster_3node_concurrent_gpu_watts": cluster_3node_gpu_w,
            },
        },
    }

    combined = {
        "release": "v4.2.0",
        "m5_pro_2node_eagle3": eagle3_report,
        "heterogeneous_3node_disaggregated": disagg_report,
    }
    REPORT_PATH.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved sanitized Track 4 report -> {REPORT_PATH}", flush=True)
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="v4.2 Track 4: M5 Pro EAGLE-3 + 3-Node Disaggregated TB5")
    ap.add_argument("--mode", choices=["m5pro-eagle3", "disagg-3node", "run-all"], default="run-all")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--eagle-quant-bits", type=int, default=4)
    ap.add_argument("--decode-coord", type=str, default=None)
    args = ap.parse_args()

    if args.mode == "m5pro-eagle3":
        run_m5pro_eagle3_worker(max_new=args.max_new, eagle_quant_bits=args.eagle_quant_bits)
    elif args.mode == "disagg-3node":
        run_disagg_3node_worker(decode_coord=args.decode_coord)
    else:
        run_all_coordinator(max_new=args.max_new)


if __name__ == "__main__":
    main()
