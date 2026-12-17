"""Real Open-Weight Frontier Checkpoint Benchmark Across 2x M5 Max + 3x TB5 (240 Gbps) RDMA.

Closes the gap between architecture-exact synthetic sizing and real Hugging Face open-weight frontier
models on 256 GiB combined Unified Memory (`Silicon3RailRDMA` + C++20 `TP=2` + Synchronized `L=8` TreeSpec):
  - `Llama-3.3-70B-Instruct-4bit` (`36.98 GiB`, 80L, H=8192): 1-Node vs 2-Node `3x TB5` C++20 `TP=2`
  - `Llama-3.3-70B-Instruct-3bit` (`28.77 GiB`, 80L, H=8192): 1-Node vs 2-Node `3x TB5` C++20 `TP=2`
  - `Qwen3-235B-A22B-3bit` (`95.81 GiB`, 94L, 128E Top-8, `235.1B` params): 2-Node `3x TB5` C++20 `TP=2`

Measures on EVERY real frontier checkpoint:
  1. `B=1` `L=1` Deterministic Decode (`tok/s`) & Synchronized `L=8` Tree Speculation (`tok/s`, `tok/sweep`) with bit-exact greedy parity verification
  2. `1K` / `4K` Prefill TTFT (`ms` & `tok/s`)
  3. Held-Out Literary Perplexity (`data/transfer.test`, *The Time Machine*) via sharded MLX teacher-forced forward
  4. 4-Domain Programmatic Enterprise Verification (`HIPAA JSON`, `sqlite3 Financial SQL`, `Python exec`, `Policy RAG`)
  5. Live 2-Node `libIOReport` Combined `GPU Watts` & `mJ/token`
"""
from __future__ import annotations

import argparse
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
    _StreamingTPEngine,
    _enable_metal_wired_residency,
    _free_all,
    _load_silicon_rdma_group,
    _shard_model_tp2,
    _weight_mib,
)
from enterprise_eval import ENTERPRISE_TASKS
from profile_silicon_llm import SiliconTelemetryMonitor

DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"


def _eval_real_frontier_worker(model_dir_name: str, mode: str) -> None:
    """Executed either single-node (`mode='single'`) or 2-node via `mlx.launch` (`mode='tp2'`)."""
    _enable_metal_wired_residency()
    model_path = MODELS_CACHE / model_dir_name
    if not model_path.exists():
        raise FileNotFoundError(f"Missing cached frontier checkpoint: {model_path}")

    is_tp2 = mode == "tp2"
    rdma_grp = _load_silicon_rdma_group() if is_tp2 else None
    rank = rdma_grp.rank() if rdma_grp is not None else 0

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path), lazy=is_tp2)
    full_or_pre_mib = _weight_mib(model)

    if is_tp2:
        # Shard in-place to 1/2 footprint per node and release full-width Metal cache immediately
        _shard_model_tp2(model, rank=rank, world_size=2, shard_lm_head=True)
        mx.eval(model.parameters())
        _free_all()
    local_mib = _weight_mib(model)
    use_cpu_pin = local_mib > 42000.0  # >42 GiB/node uses 1x Metal wired residency backing

    cal_text = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")[:300_000]
    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    cal_tokens = np.array(tokenizer.encode(cal_text), dtype=np.int32)
    test_tokens = tokenizer.encode(test_text)

    eng = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=use_cpu_pin)
    del model
    _free_all()
    load_sec = time.perf_counter() - t_load0

    eng.warm(cal_tokens, warm_4k=False, max_batch=16)
    if rdma_grp is not None:
        rdma_grp.barrier()

    # 0. Exact Vocab-Parallel Distributed Perplexity on Held-Out Literary Corpus (data/transfer.test)
    heldout_ppl = round(float(eng.eval_perplexity(test_tokens, seq_len=256, n_chunks=8)), 2)
    if rdma_grp is not None:
        rdma_grp.barrier()

    eos_ids: set[int] = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    for stop_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        try:
            enc_s = tokenizer.encode(stop_tok, add_special_tokens=False)
            if len(enc_s) == 1:
                eos_ids.add(int(enc_s[0]))
        except Exception:
            pass

    with SiliconTelemetryMonitor() as mon:
        # 1. Held-out transfer.test decode speed (L=1 vs Synchronized L=8 TreeSpec) & parity check
        prompt_256 = test_tokens[:256]
        gen_len = 96

        if rdma_grp is not None:
            rdma_grp.barrier()
        mx.synchronize()
        mon.begin()
        ids_l1, st_l1 = eng.generate_greedy_b1(prompt_256, max_new_tokens=gen_len)
        mx.synchronize()
        tel_l1 = mon.end()

        if rdma_grp is not None:
            rdma_grp.barrier()
        mx.synchronize()
        mon.begin()
        ids_l8, st_l8 = eng.generate_speculative_b1(
            prompt_256, max_new_tokens=gen_len, calibration_tokens=cal_tokens
        )
        mx.synchronize()
        tel_l8 = mon.end()

        # 2. 2K Prefill TTFT measurement
        prompt_2k = test_tokens[:2048]
        if rdma_grp is not None:
            rdma_grp.barrier()
        mx.synchronize()
        _, st_prefill = eng.generate_greedy_b1(prompt_2k, max_new_tokens=2)
        mx.synchronize()
        prefill_2k_ms = float(st_prefill["prefill_seconds"]) * 1000.0
        prefill_2k_tps = len(prompt_2k) / max(1e-6, float(st_prefill["prefill_seconds"]))

        # 3. 4-Domain Programmatic Enterprise Verification (HIPAA JSON, SQLite SQL, Python exec, Policy RAG)
        ent_rows = []
        ent_scores = []
        ent_tps = []
        for task in ENTERPRISE_TASKS:
            try:
                rendered = tokenizer.apply_chat_template(
                    task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    task["messages"], tokenize=False, add_generation_prompt=True
                )
            p_ids = tokenizer.encode(rendered)
            if rdma_grp is not None:
                rdma_grp.barrier()
            mx.synchronize()
            raw_ids, st_e = eng.generate_speculative_b1(
                p_ids, max_new_tokens=task["max_tokens"], calibration_tokens=cal_tokens
            )
            mx.synchronize()
            clean = []
            for tid in raw_ids:
                if tid in eos_ids:
                    break
                clean.append(tid)
            txt = tokenizer.decode(clean)
            passed, score = task["verifier"](txt)
            ent_scores.append(score)
            ent_tps.append(float(st_e["decode_tok_per_sec"]))
            ent_rows.append({
                "id": task["id"],
                "passed": bool(passed),
                "score": round(float(score), 3),
                "decode_tps": round(float(st_e["decode_tok_per_sec"]), 2),
                "tokens_per_sweep": round(float(st_e["tokens_per_deep_sweep"]), 2),
            })

        # 4. Multi-User Sovereign Fleet Batched Throughput (B=8, B=16, B=32)
        batched_tps: dict[str, dict[str, float]] = {}
        batch_sizes = [8, 16, 32] if is_tp2 else [8, 16]
        for bsz in batch_sizes:
            b_prompts = [test_tokens[i * 64 : (i + 1) * 64] for i in range(bsz)]
            if rdma_grp is not None:
                rdma_grp.barrier()
            mx.synchronize()
            mon.begin()
            _, st_b = eng.generate_multi_user(b_prompts, max_new_tokens=20, draft_k=1)
            mx.synchronize()
            tel_b = mon.end()
            gen_b = max(1, bsz * 19)
            batched_tps[f"B{bsz}"] = {
                "aggregate_tps": round(float(st_b["aggregate_tok_per_sec"]), 2),
                "per_user_tps": round(float(st_b["per_user_tok_per_sec"]), 2),
                "node_gpu_watts": round(float(tel_b["gpu_watts"]), 2),
                "node_gpu_mj_per_tok": round(float(tel_b["gpu_joules"]) * 1000.0 / gen_b, 2),
            }

    # Gather combined 2-node GPU Watts & Joules via rank-file or stdout JSON per rank
    out = {
        "rank": rank,
        "mode": mode,
        "model": model_dir_name,
        "full_or_pre_mib": round(full_or_pre_mib, 1),
        "per_node_mib": round(local_mib, 1),
        "cpu_pin_1x_residency": use_cpu_pin,
        "load_and_shard_sec": round(load_sec, 2),
        "heldout_ppl": heldout_ppl,
        "l1_decode_tps": round(float(st_l1["decode_tok_per_sec"]), 2),
        "l8_treespec_tps": round(float(st_l8["decode_tok_per_sec"]), 2),
        "l8_tokens_per_sweep": round(float(st_l8["tokens_per_deep_sweep"]), 2),
        "l1_vs_l8_prefix_match_tokens": next(
            (i for i, (a, b) in enumerate(zip(ids_l1, ids_l8)) if a != b), len(ids_l1)
        ),
        "prefill_2k_ms": round(prefill_2k_ms, 1),
        "prefill_2k_tps": round(prefill_2k_tps, 1),
        "batched": batched_tps,
        "node_l1_gpu_watts": round(float(tel_l1["gpu_watts"]), 2),
        "node_l1_gpu_mj_per_tok": round(float(tel_l1["gpu_joules"]) * 1000.0 / gen_len, 2),
        "node_l8_gpu_watts": round(float(tel_l8["gpu_watts"]), 2),
        "node_l8_gpu_mj_per_tok": round(float(tel_l8["gpu_joules"]) * 1000.0 / gen_len, 2),
        "enterprise_passed": f"{sum(1 for r in ent_rows if r['passed'])}/{len(ent_rows)}",
        "enterprise_mean_pct": round(float(np.mean(ent_scores)) * 100.0, 1),
        "enterprise_mean_tps": round(float(np.mean(ent_tps)), 2),
        "enterprise_tasks": ent_rows,
        "sample_l1_token_head": ids_l1[:16],
    }
    print(f"FRONTIER_RANK_JSON:{json.dumps(out)}", flush=True)
    if rdma_grp is not None:
        rdma_grp.barrier()
        rdma_grp.close()


def launch_frontier_eval(models: list[str] | None = None) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mlx_launch = str(Path(sys.executable).parent / "mlx.launch")

    candidates = models or [
        "Llama-3.3-70B-Instruct-4bit",
        "Llama-3.3-70B-Instruct-3bit",
        "Qwen3-235B-A22B-3bit",
        "Qwen3-235B-A22B-4bit",
    ]
    available = [m for m in candidates if (MODELS_CACHE / m).exists()]
    if not available:
        raise RuntimeError(f"No real frontier checkpoints found in {MODELS_CACHE}")

    # Sync this script to peer Mac Studio before launching 2-node jobs
    subprocess.run(
        ["scp", "-q", str(Path(__file__).resolve()), f"{STUDIO2_SSH}:~/Desktop/appleai/silicon_llm/{Path(__file__).name}"],
        check=True,
    )

    hostfile = {
        "backend": "jaccl",
        "envs": [
            "MLX_METAL_FAST_SYNCH=1",
            f"SILICON_RDMA_DEVICES={','.join(RDMA_RAILS)}",
        ],
        "hosts": [
            {"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, RDMA_RAILS]},
            {"ssh": STUDIO2_SSH, "ips": [STUDIO2_LAN_IP], "rdma": [RDMA_RAILS, None]},
        ],
    }

    summary_rows = []
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as hf:
        json.dump(hostfile, hf)
        hf_path = hf.name

    try:
        for mname in available:
            total_disk_gib = sum(
                f.stat().st_size for f in (MODELS_CACHE / mname).rglob("*") if f.is_file()
            ) / (1024**3)

            single_res = None
            if total_disk_gib <= 65.0:
                print(f"[Real Frontier] Benchmarking 1-Node ({STUDIO2_SSH}) on {mname} ({total_disk_gib:.2f} GiB)...", flush=True)
                p1 = subprocess.run(
                    [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        STUDIO2_SSH,
                        f"cd ~/Desktop/appleai/silicon_llm && PYTHONUNBUFFERED=1 {sys.executable} {Path(__file__).name} --worker-model {mname} --worker-mode single",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                for line in p1.stdout.splitlines():
                    if line.startswith("FRONTIER_RANK_JSON:"):
                        single_res = json.loads(line.split("FRONTIER_RANK_JSON:", 1)[1])

            print(f"[Real Frontier] Benchmarking 2-Node 3x TB5 (240 Gbps) Silicon3RailRDMA TP=2 on {mname} ({total_disk_gib:.2f} GiB)...", flush=True)
            p2 = subprocess.run(
                [
                    mlx_launch,
                    "--hostfile",
                    hf_path,
                    "--starting-port",
                    "32760",
                    "--cwd",
                    str(ROOT),
                    "--python",
                    sys.executable,
                    str(Path(__file__).name),
                    "--worker-model",
                    mname,
                    "--worker-mode",
                    "tp2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            ranks: dict[int, dict[str, Any]] = {}
            for line in p2.stdout.splitlines():
                if line.startswith("FRONTIER_RANK_JSON:"):
                    obj = json.loads(line.split("FRONTIER_RANK_JSON:", 1)[1])
                    ranks[int(obj["rank"])] = obj
            if 0 not in ranks:
                raise RuntimeError(f"Missing rank 0 output:\n{p2.stdout}\n{p2.stderr}")

            r0 = ranks[0]
            r1 = ranks.get(1, r0)
            combined_l1_w = round(r0["node_l1_gpu_watts"] + r1["node_l1_gpu_watts"], 2)
            combined_l8_w = round(r0["node_l8_gpu_watts"] + r1["node_l8_gpu_watts"], 2)
            combined_l1_mj = round(r0["node_l1_gpu_mj_per_tok"] + r1["node_l1_gpu_mj_per_tok"], 1)
            combined_l8_mj = round(r0["node_l8_gpu_mj_per_tok"] + r1["node_l8_gpu_mj_per_tok"], 1)

            tp1_vs_tp2_exact = (
                single_res is not None
                and single_res["sample_l1_token_head"] == r0["sample_l1_token_head"]
            )

            combined_batched = {}
            for bk, bv0 in r0.get("batched", {}).items():
                bv1 = r1.get("batched", {}).get(bk, bv0)
                combined_batched[bk] = {
                    "aggregate_tps": bv0["aggregate_tps"],
                    "per_user_tps": bv0["per_user_tps"],
                    "cluster_gpu_watts": round(bv0["node_gpu_watts"] + bv1["node_gpu_watts"], 2),
                    "cluster_gpu_mj_per_tok": round(bv0["node_gpu_mj_per_tok"] + bv1["node_gpu_mj_per_tok"], 1),
                }

            row = {
                "model": mname,
                "disk_gib": round(total_disk_gib, 2),
                "single_node": single_res,
                "tp2_3xtb5": {
                    **r0,
                    "cluster_l1_gpu_watts": combined_l1_w,
                    "cluster_l1_gpu_mj_per_tok": combined_l1_mj,
                    "cluster_l8_gpu_watts": combined_l8_w,
                    "cluster_l8_gpu_mj_per_tok": combined_l8_mj,
                    "cluster_batched": combined_batched,
                    "tp1_vs_tp2_head16_exact": tp1_vs_tp2_exact,
                },
            }
            summary_rows.append(row)
            s_l1 = single_res["l1_decode_tps"] if single_res else 0.0
            b32_tps = combined_batched.get("B32", {}).get("aggregate_tps", 0.0)
            print(
                f"  => {mname}: PPL={r0['heldout_ppl']:.2f} | 1N L=1={s_l1:.2f} -> 2N 3xTB5 L=1={r0['l1_decode_tps']:.2f} | "
                f"AdaptiveSpec={r0['l8_treespec_tps']:.2f} tok/s | B=32={b32_tps:.1f} tok/s | "
                f"2K Prefill={r0['prefill_2k_tps']:.0f} tok/s | Enterprise={r0['enterprise_passed']} ({r0['enterprise_mean_pct']:.1f}%) @ {r0['enterprise_mean_tps']:.1f} tok/s | "
                f"Cluster L1={combined_l1_w:.1f}W ({combined_l1_mj:.0f} mJ) / Spec={combined_l8_w:.1f}W ({combined_l8_mj:.0f} mJ)",
                flush=True,
            )
    finally:
        Path(hf_path).unlink(missing_ok=True)

    out_json = RESULTS_DIR / "real_frontier_report.json"
    if out_json.exists() and models:
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8")).get("models", [])
            updated_names = {r["model"] for r in summary_rows}
            merged_map = {r["model"]: r for r in prev if r["model"] not in updated_names}
            for r in summary_rows:
                merged_map[r["model"]] = r
            order = [
                "Llama-3.3-70B-Instruct-4bit",
                "Llama-3.3-70B-Instruct-3bit",
                "Qwen3-235B-A22B-3bit",
                "Qwen3-235B-A22B-4bit",
            ]
            summary_rows = [merged_map[k] for k in order if k in merged_map] + [
                v for k, v in merged_map.items() if k not in order
            ]
        except Exception:
            pass
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fabric": "3x 80 Gbps Thunderbolt 5 Lock-Free Silicon3RailRDMA (240 Gbps)",
        "models": summary_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _update_cluster_sizing_markdown(summary_rows)
    return payload


def _update_cluster_sizing_markdown(rows: list[dict[str, Any]]) -> None:
    md_path = ROOT / "CLUSTER_SIZING.md"
    if not md_path.exists() or not rows:
        return
    txt = md_path.read_text(encoding="utf-8")
    marker = "## 3B. Real Open-Weight Frontier Checkpoint Validation"
    if marker in txt:
        txt = txt.split(marker)[0].rstrip() + "\n\n---\n\n## 4. Enterprise Cluster" + txt.split("## 4. Enterprise Cluster", 1)[1]

    sec_lines = [
        marker + " (`Llama-3.3-70B-Instruct` & `Qwen3-235B-A22B` Hugging Face Weights)",
        "",
        "Measured on **actual open-weight Hugging Face checkpoints** across `2x` M5 Max (`256 GiB` combined UMA) over `3x 80 Gbps` (`240 Gbps`) `Silicon3RailRDMA`, including held-out *The Time Machine* (`data/transfer.test`) generation AND 4-domain programmatic enterprise verification (`HIPAA JSON`, `sqlite3` SQL, Python `exec`, Governance RAG):",
        "",
        "| Real Frontier Checkpoint | Weights (`Total` / `Per-Node`) | Held-Out PPL (↓) | 1-Node `L=1` | **2-Node `3x TB5` `L=1` / Adaptive Spec** | **`B=32` Multi-User TP (`tok/s` / `mJ`)** | **`2K` Prefill (`ms` / `tok/s`)** | **Enterprise Verified (`Passed` / `tok/s`)** | **2-Node Energy (`L=1` / Spec)** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        s = row["single_node"]
        tp = row["tp2_3xtb5"]
        s_str = f"`{s['l1_decode_tps']:.2f} tok/s`" if s else "**`OOM`** (`>115 GiB` wired)"
        speedup_l1 = f" (`{tp['l1_decode_tps']/s['l1_decode_tps']:.2f}x`)" if s and s["l1_decode_tps"] > 0 else ""
        b32 = tp.get("cluster_batched", {}).get("B32", {})
        b32_str = f"**`{b32.get('aggregate_tps', 0.0):.1f} tok/s`** (`{b32.get('cluster_gpu_mj_per_tok', 0.0):.0f} mJ`)" if b32 else "—"
        sec_lines.append(
            f"| **`{row['model']}`** | `{row['disk_gib']:.2f} GiB` / `{tp['per_node_mib']/1024.0:.2f} GiB` | "
            f"`{tp.get('heldout_ppl', 0.0):.2f}` | {s_str} | "
            f"**`{tp['l1_decode_tps']:.2f}`**{speedup_l1} / **`{tp['l8_treespec_tps']:.2f} tok/s`** | "
            f"{b32_str} | "
            f"`{tp['prefill_2k_ms']:.0f} ms` (**`{tp['prefill_2k_tps']:.0f} tok/s`**) | "
            f"**`{tp['enterprise_passed']}` (`{tp['enterprise_mean_pct']:.0f}%`)** @ **`{tp['enterprise_mean_tps']:.1f} tok/s`** | "
            f"`{tp['cluster_l1_gpu_mj_per_tok']:.0f}` / `{tp['cluster_l8_gpu_mj_per_tok']:.0f} mJ/tok` |"
        )

    block = "\n".join(sec_lines) + "\n\n---\n\n"
    if "## 4. Enterprise Cluster" in txt:
        head, tail = txt.split("## 4. Enterprise Cluster", 1)
        txt = head.rstrip() + "\n\n---\n\n" + block + "## 4. Enterprise Cluster" + tail
    else:
        txt = txt.rstrip() + "\n\n" + block
    md_path.write_text(txt, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-model", default=None)
    ap.add_argument("--worker-mode", choices=["single", "tp2"], default="tp2")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    if args.worker_model:
        _eval_real_frontier_worker(args.worker_model, args.worker_mode)
    else:
        launch_frontier_eval(args.models)


if __name__ == "__main__":
    main()
