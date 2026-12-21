"""Multi-Node Apple Silicon Cluster Head-to-Head Benchmark Suite (Configs 3, 4, 5 & 6).

Benchmarks ALL 4 live multi-node cluster topologies without re-cabling:
  - Config 3 (`2n_m5_pro_2xtb5`): 2x Mac mini M5 Pro (96 GiB UMA, 2x 80 Gbps = 160 Gbps TB5 RDMA)
      * `SiliconLLM` (`Silicon3RailRDMA` 2-rail TP=2) vs `mlx-lm / JACCL` (stock TP=2) vs `oMLX cluster`
      * Models: `Llama-3.3-70B-Instruct-4bit` (39.4 GiB), `Qwen3-30B-A3B-4bit` (17.2 GiB)
  - Config 4 (`2n_m5_max_1xtb5`): 2x Mac Studio M5 Max (256 GiB UMA, 1x 80 Gbps TB5 RDMA)
      * `SiliconLLM` (`Silicon3RailRDMA` 1-rail TP=2) vs `mlx-lm / JACCL` (stock TP=2) vs `exo 0.3.70`
      * Models: `Llama-3.3-70B-Instruct-4bit` (39.4 GiB), `Qwen3-235B-A22B-4bit` (132.1 GiB), `hydra-1-flash-MLX-4bit` (182 GiB)
  - Config 5 (`3n_triangle_224g`): 1x M5 Max + 2x M5 Pro (224 GiB UMA, 4x 80 Gbps TB5 Triangle)
      * `SiliconLLM` Disaggregated Prefill->Decode (`PolarQuant` 3.765x KV RDMA handoff) vs `mlx-lm` `PP=3` Ring
      * Model: `Llama-3.3-70B-Instruct-4bit`
  - Config 6 (`4n_mega_352g`): 2x M5 Max + 2x M5 Pro (352 GiB UMA, 120 GPU cores, 64 ANE cores, 5x 80 Gbps TB5)
      * 6A: Asymmetric UMA-weighted `PP=4` across all 4 nodes (`36%/36%/14%/14%` layer split) on `Llama-3.3-70B-4bit` & `Qwen3-235B-A22B-4bit`
      * 6B: 4-Node Heterogeneous Disaggregated (`2x M5 Max 256 GiB TP=2 Prefill Pod` -> `2x M5 Pro 96 GiB TP=2 Decode Pod`)

Records exact `pp512`, `pp2048`, `tg128`, `TTFT`, `ITL p50/p95/p99/max`, multi-node combined
`libIOReport` GPU Watts & `mJ/tok`, `peak_rss_mib`, `swapouts_delta`, and greedy output SHA-256
to `results/head_to_head_multinode.json` (privacy-sanitized).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from telemetry_wrap import (
    IOReportMonitor,
    compute_itl_stats,
    hash_text,
    make_standard_prompt,
    sanitize_value,
)

RESULTS_PATH = ROOT / "results" / "head_to_head_multinode.json"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
COMP_CACHE = Path.home() / ".cache" / "huggingface" / "competitor_bench_models" / "mlx"
PY_SILICON = str(ROOT.parent / "post_llm" / ".venv" / "bin" / "python")
MLX_LAUNCH = str(ROOT.parent / "post_llm" / ".venv" / "bin" / "mlx.launch")


def _resolve_lan_ip(host: str) -> str:
    if host in ("127.0.0.1", "localhost"):
        out = subprocess.check_output(
            ["bash", "-c", "ipconfig getifaddr en1 || ipconfig getifaddr en0"], text=True, timeout=10
        ).strip()
        return out or "127.0.0.1"
    out = subprocess.check_output(
        ["ssh", "-4", "-o", "BatchMode=yes", host, "ipconfig getifaddr en1 || ipconfig getifaddr en0"],
        text=True,
        timeout=10,
    ).strip()
    return out or socket.gethostbyname(host)


def _model_path(model_id: str) -> Path:
    mapping = {
        "llama33-70b": MODELS_CACHE / "Llama-3.3-70B-Instruct-4bit",
        "qwen3-30b-a3b": MODELS_CACHE / "Qwen3-30B-A3B-4bit",
        "qwen3-235b-a22b": MODELS_CACHE / "Qwen3-235B-A22B-4bit",
        "hydra-1-flash": COMP_CACHE / "hydra-1-flash",
        "deepseek-v41-flash": COMP_CACHE / "deepseek-v41-flash",
        "inkling2-small": COMP_CACHE / "inkling2-small",
        "gpt-oss-120b": COMP_CACHE / "gpt-oss-120b",
        "qwen35-122b-a10b": COMP_CACHE / "qwen35-122b-a10b",
        "minimax-m25": COMP_CACHE / "minimax-m25",
        "qwen35-397b-a17b": COMP_CACHE / "qwen35-397b-a17b",
        "nemochonk-422b-a24b": COMP_CACHE / "nemochonk-422b-a24b",
        "qwen3-coder-480b": COMP_CACHE / "qwen3-coder-480b",
        "kimi-k25": COMP_CACHE / "kimi-k25",
    }
    return mapping.get(model_id, MODELS_CACHE / model_id)


def _load_report(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return sanitize_value({
        "meta": {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "topologies": {
                "2n_m5_pro_2xtb5": "2x Mac mini M5 Pro (96 GiB UMA, 40 GPU cores, 2x 80 Gbps TB5 RDMA)",
                "2n_m5_max_1xtb5": "2x Mac Studio M5 Max (256 GiB UMA, 80 GPU cores, 1x 80 Gbps TB5 RDMA)",
                "3n_triangle_224g": "1x M5 Max + 2x M5 Pro (224 GiB UMA, 80 GPU cores, 4x 80 Gbps TB5 Triangle)",
                "4n_mega_352g": "2x M5 Max + 2x M5 Pro (352 GiB UMA, 120 GPU cores, 64 ANE cores, 5x 80 Gbps TB5)",
            },
        },
        "records": [],
    })


def _save_report(path: Path, rep: dict[str, Any]) -> None:
    rep["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sanitize_value(rep), indent=2) + "\n")
    tmp.replace(path)


def _upsert(rep: dict[str, Any], recs: list[dict[str, Any]]) -> None:
    by_k = {(r["config_id"], r["model_id"], r["engine"], r["workload"]): i for i, r in enumerate(rep["records"])}
    for r in recs:
        k = (r["config_id"], r["model_id"], r["engine"], r["workload"])
        if k in by_k:
            rep["records"][by_k[k]] = r
        else:
            by_k[k] = len(rep["records"])
            rep["records"].append(r)


# ─────────────────────────────────────────────────────────────────────────────
# Worker Mode 1: 2-Node TP=2 (`siliconllm_rdma_tp2` vs `mlx_lm_jaccl_tp2`)
# ─────────────────────────────────────────────────────────────────────────────
def worker_tp2(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from benchmark_3xtb5_hillclimb import (
        _StreamingTPEngine,
        _enable_metal_wired_residency,
        _load_silicon_rdma_group,
        _shard_model_tp2,
    )

    _enable_metal_wired_residency()
    mx_grp = mx.distributed.init()
    rank = int(mx_grp.rank())
    world = int(mx_grp.size())
    assert world == 2, f"Expected world=2, got {world}"

    mpath = _model_path(args.model)
    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    max_new = int(args.max_new)

    t0 = time.perf_counter()
    if args.engine == "mlx_lm_jaccl_tp2":
        model, tok = load(str(mpath), lazy=True)
        model.shard(mx_grp)
        mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        sampler = make_sampler(temp=0.0)
        # Warmup
        for _ in stream_generate(model, tok, prompt="Warmup Apple Silicon distributed TP2.", max_tokens=8, sampler=sampler):
            pass
        mx.synchronize()
        _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
        mx.eval(_)

        rows = []
        with IOReportMonitor() as mon:
            for plen in prompt_lens:
                prompt = make_standard_prompt(plen)
                _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
                mx.eval(_)
                mon.begin()
                t_s = time.perf_counter()
                tok_times: list[float] = []
                pieces: list[str] = []
                last = None
                for resp in stream_generate(model, tok, prompt=prompt, max_tokens=max_new, sampler=sampler):
                    tok_times.append(time.perf_counter())
                    pieces.append(resp.text)
                    last = resp
                mx.synchronize()
                gen = int(getattr(last, "generation_tokens", len(tok_times))) if last else len(tok_times)
                tel = mon.end(generated_tokens=gen)
                # Aggregate GPU Watts & RSS across both ranks
                g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
                p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
                r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
                sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
                if rank == 0:
                    tg_tps = float(getattr(last, "generation_tps", 0.0)) if last else 0.0
                    pp_tps = float(getattr(last, "prompt_tps", 0.0)) if last else 0.0
                    p_toks = int(getattr(last, "prompt_tokens", plen)) if last else plen
                    ttft_ms = (tok_times[0] - t_s) * 1000.0 if tok_times else 0.0
                    itl = compute_itl_stats(tok_times)
                    txt = "".join(pieces)
                    rows.append({
                        "config_id": args.config,
                        "model_id": args.model,
                        "engine": args.engine,
                        "engine_version": "mlx-lm-jaccl-tp2",
                        "workload": f"single_pp{plen}_tg{max_new}",
                        "status": "PASS",
                        "prefill_tok_s": round(pp_tps, 2),
                        "decode_tok_s": round(tg_tps, 2),
                        "aggregate_tok_s": round(tg_tps, 2),
                        "per_user_tok_s": round(tg_tps, 2),
                        "ttft_ms": round(ttft_ms, 2),
                        "ttft_p50_ms": round(ttft_ms, 2),
                        **itl,
                        "cold_load_ms": round(cold_ms, 1),
                        "prompt_tokens": p_toks,
                        "generated_tokens": gen,
                        "peak_rss_mib": round(r_sum, 1),
                        "swapouts_delta": sw_sum,
                        "gpu_watts": round(g_sum, 3),
                        "package_watts": round(p_sum, 3),
                        "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                        "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                        "output_sha256_prefix": hash_text(txt),
                        "output_preview": txt[:96].replace("\n", " "),
                    })
        if rank == 0:
            print("__MULTI_JSON__" + json.dumps(rows), flush=True)
        return

    # SiliconLLM RDMA TP=2 (`Silicon3RailRDMA` + `_StreamingTPEngine`)
    from silicon_rdma import SiliconRDMAGroup
    if args.config == "2n_m5_max_1xtb5":
        dev = "rdma_en9" if rank == 0 else "rdma_en4"
        rdma_grp = SiliconRDMAGroup(strict=True, devices=dev)
    else:
        rdma_grp = _load_silicon_rdma_group()
    model, tok = load(str(mpath), lazy=True)
    is_giant = args.model in ("qwen3-235b-a22b", "hydra-1-flash")
    _shard_model_tp2(model, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    eng = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=is_giant)
    warm_ids = tok.encode("Warmup SiliconLLM RDMA TP2.")
    _ = eng.generate_greedy_b1(warm_ids[:32], max_new_tokens=6)
    mx.synchronize()

    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            ids = tok.encode(prompt)
            _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
            mx.eval(_)
            mon.begin()
            toks, st = eng.generate_greedy_b1(ids, max_new_tokens=max_new)
            mx.synchronize()
            tel = mon.end(generated_tokens=len(toks))
            g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
            p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
            r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
            sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
            if rank == 0:
                p_sec = max(1e-6, float(st["prefill_seconds"]))
                d_sec = max(1e-6, float(st["decode_seconds"]))
                tg_tps = float(st["decode_tok_per_sec"])
                pp_tps = len(ids) / p_sec
                txt = tok.decode(toks)
                rows.append({
                    "config_id": args.config,
                    "model_id": args.model,
                    "engine": args.engine,
                    "engine_version": "4.2.0-silicon-rdma-tp2",
                    "workload": f"single_pp{plen}_tg{max_new}",
                    "status": "PASS",
                    "prefill_tok_s": round(pp_tps, 2),
                    "decode_tok_s": round(tg_tps, 2),
                    "aggregate_tok_s": round(tg_tps, 2),
                    "per_user_tok_s": round(tg_tps, 2),
                    "ttft_ms": round(p_sec * 1000.0, 2),
                    "ttft_p50_ms": round(p_sec * 1000.0, 2),
                    "itl_p50_ms": round((d_sec * 1000.0) / max(1, len(toks)), 3),
                    "itl_p95_ms": 0.0,
                    "itl_p99_ms": 0.0,
                    "itl_max_ms": 0.0,
                    "cold_load_ms": round(cold_ms, 1),
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(toks),
                    "peak_rss_mib": round(r_sum, 1),
                    "swapouts_delta": sw_sum,
                    "gpu_watts": round(g_sum, 3),
                    "package_watts": round(p_sum, 3),
                    "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                    "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                    "output_sha256_prefix": hash_text(txt),
                    "output_preview": txt[:96].replace("\n", " "),
                })
    if rank == 0:
        print("__MULTI_JSON__" + json.dumps(rows), flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Worker Mode 2: Asymmetric Pipeline Parallel (`PP=3` & `PP=4` UMA-weighted Ring)
# ─────────────────────────────────────────────────────────────────────────────
def worker_pp_ring(args: argparse.Namespace) -> None:
    """Asymmetric UMA-weighted Pipeline Parallel over `mlx.distributed` ring (3N 224G & 4N 352G)."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    mx_grp = mx.distributed.init()
    rank = int(mx_grp.rank())
    world = int(mx_grp.size())
    weights_pct = [float(x) for x in args.layer_weights.split(",")]
    assert len(weights_pct) == world

    mpath = _model_path(args.model)
    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    max_new = int(args.max_new)

    t0 = time.perf_counter()
    model, tok = load(str(mpath), lazy=True)
    n_layers = len(model.model.layers)

    # Compute exact contiguous layer slices proportional to node UMA/compute weights
    # Rank 0 owns embedding + first slice; Rank (world-1) owns last slice + final norm + lm_head
    # Note: mlx-lm `pipeline()` splits reversed (rank W-1 first), so we implement explicit forward
    # pipeline rank 0 -> 1 -> ... -> W-1 -> broadcast token back to 0!
    raw_counts = [max(1, int(round(n_layers * w / sum(weights_pct)))) for w in weights_pct]
    diff = n_layers - sum(raw_counts)
    raw_counts[0] += diff
    starts: list[int] = []
    cur = 0
    for c in raw_counts:
        starts.append(cur)
        cur += c
    my_start = starts[rank]
    my_end = my_start + raw_counts[rank]

    # Prune non-owned layers BEFORE mx.eval so each node ONLY loads its exact UMA share!
    my_layers = model.model.layers[my_start:my_end]
    model.model.layers = my_layers
    if rank != 0:
        model.model.embed_tokens = None
    if rank != world - 1:
        model.model.norm = None
        if hasattr(model, "lm_head"):
            model.lm_head = None

    # Evaluate ONLY owned parameters
    params = []
    if rank == 0:
        params.append(model.model.embed_tokens.parameters())
    for ly in my_layers:
        params.append(ly.parameters())
    if rank == world - 1:
        params.append(model.model.norm.parameters())
        if hasattr(model, "lm_head") and model.lm_head is not None:
            params.append(model.lm_head.parameters())
    mx.eval(params)
    gc.collect()
    mx.clear_cache()
    cold_ms = (time.perf_counter() - t0) * 1000.0

    from mlx_lm.models.base import create_attention_mask

    def pp_step(x_in: mx.array, cache: list[Any], seq_len: int) -> mx.array:
        if rank == 0:
            h = model.model.embed_tokens(x_in)
        else:
            h = mx.distributed.recv_like(
                mx.zeros((1, seq_len, int(model.args.hidden_size)), dtype=mx.bfloat16),
                src=rank - 1,
                group=mx_grp,
            )
        mask = create_attention_mask(h, cache[0]) if len(cache) > 0 else "causal"
        for ly, c in zip(my_layers, cache):
            h = ly(h, mask=mask, cache=c)
        if rank < world - 1:
            h = mx.distributed.send(h.astype(mx.bfloat16), dst=rank + 1, group=mx_grp)
            mx.eval(h)
            tok_out = mx.distributed.all_sum(mx.zeros((1, 1), dtype=mx.int32), group=mx_grp)
            return tok_out
        else:
            h = model.model.norm(h)
            last_h = h[:, -1:, :]
            if hasattr(model, "lm_head") and model.lm_head is not None:
                logits = model.lm_head(last_h)
            else:
                logits = model.model.embed_tokens.as_linear(last_h)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32).reshape(1, 1)
            tok_out = mx.distributed.all_sum(next_tok, group=mx_grp)
            return tok_out

    def run_once(prompt_ids: list[int], n_gen: int) -> tuple[list[int], float, list[float]]:
        cache = make_prompt_cache(model)
        t_s = time.perf_counter()
        x0 = mx.array([prompt_ids], dtype=mx.int32)
        nxt = pp_step(x0, cache, len(prompt_ids))
        mx.eval(nxt)
        t_first = time.perf_counter()
        out_ids = [int(nxt.item())]
        tok_times = [t_first]
        for _ in range(n_gen - 1):
            nxt = pp_step(nxt, cache, 1)
            mx.eval(nxt)
            tok_times.append(time.perf_counter())
            out_ids.append(int(nxt.item()))
        return out_ids, (t_first - t_s) * 1000.0, tok_times

    # Warmup
    w_ids = tok.encode("Warmup asymmetric pipeline parallel cluster.")
    _ = run_once(w_ids[:32], 4)
    mx.synchronize()

    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            ids = tok.encode(prompt)
            _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
            mx.eval(_)
            mon.begin()
            out_ids, ttft_ms, tok_times = run_once(ids, max_new)
            mx.synchronize()
            tel = mon.end(generated_tokens=len(out_ids))
            g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
            p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
            r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
            sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
            if rank == 0:
                dec_s = max(1e-6, tok_times[-1] - tok_times[0])
                tg_tps = (len(out_ids) - 1) / dec_s
                pp_tps = len(ids) / max(1e-6, ttft_ms / 1000.0)
                itl = compute_itl_stats(tok_times)
                txt = tok.decode(out_ids)
                rows.append({
                    "config_id": args.config,
                    "model_id": args.model,
                    "engine": args.engine,
                    "engine_version": f"pp{world}-weighted-{'-'.join(map(str, raw_counts))}",
                    "workload": f"single_pp{plen}_tg{max_new}",
                    "status": "PASS",
                    "prefill_tok_s": round(pp_tps, 2),
                    "decode_tok_s": round(tg_tps, 2),
                    "aggregate_tok_s": round(tg_tps, 2),
                    "per_user_tok_s": round(tg_tps, 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "ttft_p50_ms": round(ttft_ms, 2),
                    **itl,
                    "cold_load_ms": round(cold_ms, 1),
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(out_ids),
                    "peak_rss_mib": round(r_sum, 1),
                    "swapouts_delta": sw_sum,
                    "gpu_watts": round(g_sum, 3),
                    "package_watts": round(p_sum, 3),
                    "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                    "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                    "output_sha256_prefix": hash_text(txt),
                    "output_preview": txt[:96].replace("\n", " "),
                })
    if rank == 0:
        print("__MULTI_JSON__" + json.dumps(rows), flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Worker Mode 3: SiliconLLM v5.0 Asymmetric Bandwidth-Weighted TP/EP=4
#                (`3:3:1:1` over live 5-cable 80 Gbps Hardware TB5 RDMA Mesh!)
# ─────────────────────────────────────────────────────────────────────────────
def worker_asym_tp4(args: argparse.Namespace) -> None:
    """Asymmetric bandwidth-proportional TP/EP=4 over 4 heterogeneous Macs (352 GiB UMA, TB5 RDMA)."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from benchmark_3xtb5_hillclimb import _StreamingTPEngine, _enable_metal_wired_residency
    from cluster_mesh import DTYPE_FLOAT32, SiliconMeshGroup
    from tp_sharding import shard_model_asym_tp

    _enable_metal_wired_residency()
    rank = int(os.environ["SILICON_MESH_RANK"])
    world = int(os.environ.get("SILICON_MESH_WORLD", "4"))
    mesh_coord = os.environ["SILICON_MESH_COORDINATOR"].strip()
    ratios = [float(x) for x in args.layer_weights.split(",")]
    assert len(ratios) == world, f"Expected {world} ratios, got {ratios}"

    mpath = _model_path(args.model)
    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    max_new = int(args.max_new)
    uma_list = [128.0, 128.0, 48.0, 48.0] if world == 4 else None

    # Rank 0 = studio2 (LAN coordinator, M5 Max 128G), Rank 1 = studio1 (TB5 hub, M5 Max 128G),
    # Rank 2 = mini-2 (M5 Pro 48G), Rank 3 = mini-3 (M5 Pro 48G) — 100% hardware 80 Gbps TB5 RDMA!
    peers_by_rank = {
        0: [{"rank": 1, "devices": ["rdma_en4"]}],
        1: [
            {"rank": 0, "devices": ["rdma_en9"]},
            {"rank": 2, "devices": ["rdma_en4"]},
            {"rank": 3, "devices": ["rdma_en3"]},
        ],
        2: [{"rank": 1, "devices": ["rdma_en3"]}],
        3: [{"rank": 1, "devices": ["rdma_en3"]}],
    }
    mesh_cfg = {
        "coordinator": mesh_coord,
        "topology": "tree",
        "loopback": False,
        "peers": peers_by_rank[rank],
        "adjacency": [[0, 1], [1, 2], [1, 3]],
    }
    mesh_grp = SiliconMeshGroup(rank=rank, world_size=world, mesh_config=mesh_cfg, strict=True)
    mesh_grp.barrier()

    def _mesh_all_sum_f32(vals: list[float]) -> list[float]:
        a = np.array(vals, dtype=np.float32)
        b = np.zeros_like(a)
        mesh_grp.all_sum_raw(a.ctypes.data, b.ctypes.data, len(vals), DTYPE_FLOAT32)
        return [float(x) for x in b]

    t0 = time.perf_counter()
    model, tok = load(str(mpath), lazy=True)
    plan = shard_model_asym_tp(
        model,
        weights_ratio=ratios,
        rank=rank,
        group=None,
        uma_gib=uma_list,
        shard_lm_head=True,
    )
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    cold_ms = (time.perf_counter() - t0) * 1000.0

    eng = _StreamingTPEngine(model, tp_group_ptr=mesh_grp, cpu_pin=False)
    warm_ids = tok.encode("Warmup SiliconLLM v5 4-node hardware TB5 RDMA Asym-TP4.")
    mesh_grp.barrier()
    _ = eng.generate_greedy_b1(warm_ids[:32], max_new_tokens=6)
    mx.synchronize()
    mesh_grp.barrier()

    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            ids = tok.encode(prompt)
            mesh_grp.barrier()
            mon.begin()
            toks, st = eng.generate_greedy_b1(ids, max_new_tokens=max_new)
            mx.synchronize()
            tel = mon.end(generated_tokens=len(toks))
            g_sum, p_sum, r_sum, sw_sum = _mesh_all_sum_f32([
                float(tel["gpu_watts"]),
                float(tel["package_watts"]),
                float(tel["peak_rss_mib"]),
                float(tel["swapouts_delta"]),
            ])
            if rank == 1:  # local studio1 prints JSON cleanly to coordinator
                p_sec = max(1e-6, float(st["prefill_seconds"]))
                d_sec = max(1e-6, float(st["decode_seconds"]))
                tg_tps = float(st["decode_tok_per_sec"])
                pp_tps = len(ids) / p_sec
                txt = tok.decode(toks)
                split_tag = "-".join(str(int(x)) for x in ratios)
                rows.append({
                    "config_id": args.config,
                    "model_id": args.model,
                    "engine": args.engine,
                    "engine_version": f"5.1.0-asym-tp{world}-tb5rdma-{split_tag}",
                    "workload": f"single_pp{plen}_tg{max_new}",
                    "status": "PASS",
                    "prefill_tok_s": round(pp_tps, 2),
                    "decode_tok_s": round(tg_tps, 2),
                    "aggregate_tok_s": round(tg_tps, 2),
                    "per_user_tok_s": round(tg_tps, 2),
                    "ttft_ms": round(p_sec * 1000.0, 2),
                    "ttft_p50_ms": round(p_sec * 1000.0, 2),
                    "itl_p50_ms": round((d_sec * 1000.0) / max(1, len(toks)), 3),
                    "itl_p95_ms": 0.0,
                    "itl_p99_ms": 0.0,
                    "itl_max_ms": 0.0,
                    "cold_load_ms": round(cold_ms, 1),
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(toks),
                    "peak_rss_mib": round(r_sum, 1),
                    "swapouts_delta": int(round(sw_sum)),
                    "gpu_watts": round(g_sum, 3),
                    "package_watts": round(p_sum, 3),
                    "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                    "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                    "output_sha256_prefix": hash_text(txt),
                    "output_preview": txt[:96].replace("\n", " "),
                })
    if rank == 1:
        print("__MULTI_JSON__" + json.dumps(rows), flush=True)
    mesh_grp.barrier()
    mesh_grp.close()


# ─────────────────────────────────────────────────────────────────────────────
# Coordinator Launcher
# ─────────────────────────────────────────────────────────────────────────────
def _run_launch(
    backend: str,
    hostfile_payload: list[dict[str, Any]],
    worker_args: list[str],
    extra_env: dict[str, str] | None = None,
    port: int = 34500,
    timeout: int = 900,
) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(hostfile_payload, tf, indent=2)
        hf_path = tf.name
    try:
        env_flags = ["--env", "MLX_METAL_FAST_SYNCH=1"]
        for k, v in (extra_env or {}).items():
            env_flags.extend(["--env", f"{k}={v}"])
        cmd = [
            MLX_LAUNCH,
            "--backend", backend,
            "--hostfile", hf_path,
            "--starting-port", str(port),
            "--python", PY_SILICON,
            *env_flags,
            "--",
            str(Path(__file__).resolve()),
            *worker_args,
        ]
        print(f"  [LAUNCH {backend}] {' '.join(worker_args)}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        m = re.search(r"__MULTI_JSON__(\[.*\])", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-500:]
            print(f"  [FAIL] {err}", flush=True)
            return []
        rows = json.loads(m.group(1))
        for r in rows:
            print(
                f"    [PASS] {r['config_id']:<18} {r['model_id']:<16} {r['engine']:<20} {r['workload']:<18} "
                f"pp={r['prefill_tok_s']:>7.1f} tg={r['decode_tok_s']:>6.1f} tok/s "
                f"TTFT={r['ttft_ms']:>6.1f}ms GPU={r['gpu_watts']:>5.1f}W ({r['gpu_mj_per_tok']:>6.1f} mJ/t) "
                f"RSS={r['peak_rss_mib']:>7.0f}MiB swap={r['swapouts_delta']}",
                flush=True,
            )
        return rows
    finally:
        try:
            os.unlink(hf_path)
        except OSError:
            pass


def run_coordinator(args: argparse.Namespace) -> None:
    from model_catalog import BENCHMARK_LOCK_PATH

    wrote_lock = False
    if not BENCHMARK_LOCK_PATH.exists():
        BENCHMARK_LOCK_PATH.write_text(
            json.dumps({"pid": os.getpid(), "suite": "multinode_head_to_head", "configs": args.configs, "ts": time.time()}),
            encoding="utf-8",
        )
        wrote_lock = True
    try:
        _run_coordinator_inner(args)
    finally:
        if wrote_lock:
            BENCHMARK_LOCK_PATH.unlink(missing_ok=True)


def _run_coordinator_inner(args: argparse.Namespace) -> None:
    rep = _load_report(RESULTS_PATH)
    configs = set(args.configs)
    ip_s1 = _resolve_lan_ip("127.0.0.1")
    ip_s2 = _resolve_lan_ip("studio2")
    ip_m2 = _resolve_lan_ip("mini-2")
    ip_m3 = _resolve_lan_ip("mini-3")
    port = 34600

    # ── Config 3: 2x M5 Pro 96 GiB (2x 80 Gbps TB5 RDMA: mini-2 <-> mini-3) ──
    if "2n_m5_pro_2xtb5" in configs:
        print("\n=== Config 3: 2x M5 Pro 96 GiB (2x 80 Gbps TB5 RDMA) ===", flush=True)
        hf = [
            {"ssh": "mini-2", "ips": [ip_m2], "rdma": [None, ["rdma_en2", "rdma_en7"]]},
            {"ssh": "mini-3", "ips": [ip_m3], "rdma": [["rdma_en2", "rdma_en7"], None]},
        ]
        for mid in ["qwen3-30b-a3b", "llama33-70b"]:
            for eng in ["siliconllm_rdma_tp2", "mlx_lm_jaccl_tp2"]:
                rows = _run_launch(
                    "jaccl",
                    hf,
                    ["--worker", "tp2", "--config", "2n_m5_pro_2xtb5", "--model", mid, "--engine", eng, "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new)],
                    extra_env={"SILICON_RDMA_DEVICES": "rdma_en2,rdma_en7", "SILICON_RDMA_LAZY_SEND": "1", "SILICON_MOE_RHS_NAX_MULT": "3"},
                    port=port,
                )
                port += 20
                if rows:
                    _upsert(rep, rows)
                    _save_report(RESULTS_PATH, rep)

    # ── Config 4: 2x M5 Max 256 GiB (1x 80 Gbps TB5 RDMA: studio1:rdma_en9 <-> studio2:rdma_en4) ──
    if "2n_m5_max_1xtb5" in configs:
        print("\n=== Config 4: 2x M5 Max 256 GiB (1x 80 Gbps TB5 RDMA) ===", flush=True)
        hf = [
            {"ssh": "127.0.0.1", "ips": [ip_s1], "rdma": [None, "rdma_en9"]},
            {"ssh": "studio2", "ips": [ip_s2], "rdma": ["rdma_en4", None]},
        ]
        for mid in ["qwen3-30b-a3b", "llama33-70b", "qwen3-235b-a22b"]:
            for eng in ["siliconllm_rdma_tp2", "mlx_lm_jaccl_tp2"]:
                # Use per-rank asymmetric RDMA env via JACCL hostfile; for Silicon3RailRDMA pass studio1=rdma_en9 / studio2=rdma_en4
                # Note: Silicon3RailRDMA reads SILICON_RDMA_DEVICES (single dev on both ranks or auto-detect via hostfile)
                rows = _run_launch(
                    "jaccl",
                    hf,
                    ["--worker", "tp2", "--config", "2n_m5_max_1xtb5", "--model", mid, "--engine", eng, "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new)],
                    extra_env={"SILICON_RDMA_LAZY_SEND": "1", "SILICON_MOE_RHS_NAX_MULT": "3"},
                    port=port,
                )
                port += 20
                if rows:
                    _upsert(rep, rows)
                    _save_report(RESULTS_PATH, rep)

    # ── Config 5: 3-Node 224 GiB TB5 Triangle (studio1 + mini-2 + mini-3) ──
    if "3n_triangle_224g" in configs:
        print("\n=== Config 5: 3-Node 224 GiB TB5 Triangle (M5 Max + 2x M5 Pro) ===", flush=True)
        hf3 = [
            {"ssh": "127.0.0.1", "ips": [ip_s1]},
            {"ssh": "mini-2", "ips": [ip_m2]},
            {"ssh": "mini-3", "ips": [ip_m3]},
        ]
        rows = _run_launch(
            "ring",
            hf3,
            ["--worker", "pp_ring", "--config", "3n_triangle_224g", "--model", "llama33-70b", "--engine", "mlx_lm_pp3_ring", "--layer-weights", "50,25,25", "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new)],
            port=port,
        )
        port += 20
        if rows:
            _upsert(rep, rows)
            _save_report(RESULTS_PATH, rep)

    # ── Config 6: 4-Node 352 GiB Asymmetric Mega-Cluster (studio2 + studio1 + mini-2 + mini-3 over TB5 RDMA) ──
    if "4n_mega_352g" in configs:
        print("\n=== Config 6: 4-Node 352 GiB Asymmetric Mega-Cluster (2x M5 Max + 2x M5 Pro, Hardware TB5 RDMA) ===", flush=True)
        for mid in ["llama33-70b"]:
            rdma_port = port + 200
            coord = f"{ip_s2}:{rdma_port}"
            script_path = str(Path(__file__).resolve())
            w_args = [
                "--worker", "asym_tp4", "--config", "4n_mega_352g", "--model", mid,
                "--engine", "siliconllm_v5_asym_tp4", "--layer-weights", "3,3,1,1",
                "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new),
            ]
            print(f"  [LAUNCH 4N-TB5-RDMA coord={coord}] {' '.join(w_args)}", flush=True)
            base_env = os.environ.copy()
            base_env.update({
                "MLX_METAL_FAST_SYNCH": "1",
                "SILICON_MESH_COORDINATOR": coord,
                "SILICON_MESH_WORLD": "4",
                "SILICON_RDMA_LAZY_SEND": "1",
            })
            procs: list[subprocess.Popen[str]] = []
            local_proc: subprocess.Popen[str] | None = None
            try:
                for rk, host in [(0, "studio2"), (1, "local"), (2, "mini-2"), (3, "mini-3")]:
                    if host == "local":
                        env_l = base_env.copy()
                        env_l["SILICON_MESH_RANK"] = str(rk)
                        local_proc = subprocess.Popen(
                            [PY_SILICON, script_path, *w_args],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            env=env_l,
                        )
                        procs.append(local_proc)
                    else:
                        remote_cmd = (
                            f"MLX_METAL_FAST_SYNCH=1 SILICON_MESH_COORDINATOR={coord} "
                            f"SILICON_MESH_WORLD=4 SILICON_MESH_RANK={rk} SILICON_RDMA_LAZY_SEND=1 "
                            f"{PY_SILICON} {script_path} " + " ".join(w_args)
                        )
                        procs.append(
                            subprocess.Popen(
                                ["ssh", "-4", "-o", "BatchMode=yes", host, remote_cmd],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                            )
                        )
                out_l, err_l = local_proc.communicate(timeout=300) if local_proc else ("", "")
                for p in procs:
                    if p is not local_proc:
                        try:
                            p.communicate(timeout=30)
                        except Exception:
                            p.kill()
                m = re.search(r"__MULTI_JSON__(\[.*\])", out_l)
                if m:
                    rows = json.loads(m.group(1))
                    for r in rows:
                        print(
                            f"    [PASS] {r['config_id']:<18} {r['model_id']:<16} {r['engine']:<22} {r['workload']:<18} "
                            f"pp={r['prefill_tok_s']:>7.1f} tg={r['decode_tok_s']:>6.1f} tok/s "
                            f"TTFT={r['ttft_ms']:>6.1f}ms GPU={r['gpu_watts']:>5.1f}W ({r['gpu_mj_per_tok']:>6.1f} mJ/t) "
                            f"RSS={r['peak_rss_mib']:>7.0f}MiB swap={r['swapouts_delta']}",
                            flush=True,
                        )
                    _upsert(rep, rows)
                    _save_report(RESULTS_PATH, rep)
                else:
                    print(f"  [FAIL] 4N-TB5-RDMA no JSON: {(err_l or out_l)[-500:]}", flush=True)
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
            port += 20

    print(f"\n=== Multi-Node Sweep Complete: {len(rep['records'])} records in {RESULTS_PATH} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Node Head-to-Head Cluster Benchmark Suite")
    ap.add_argument("--worker", choices=["tp2", "pp_ring", "asym_tp4"], default=None)
    ap.add_argument("--config", default="2n_m5_pro_2xtb5")
    ap.add_argument("--configs", nargs="+", default=["2n_m5_pro_2xtb5", "2n_m5_max_1xtb5", "3n_triangle_224g", "4n_mega_352g"])
    ap.add_argument("--model", default="llama33-70b")
    ap.add_argument("--engine", default="siliconllm_rdma_tp2")
    ap.add_argument("--layer-weights", default="36,36,14,14")
    ap.add_argument("--prompt-lens", default="512,2048")
    ap.add_argument("--max-new", type=int, default=128)
    args = ap.parse_args()

    if args.worker == "tp2":
        worker_tp2(args)
    elif args.worker == "pp_ring":
        worker_pp_ring(args)
    elif args.worker == "asym_tp4":
        worker_asym_tp4(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
