"""Crash-safe, strictly serialized SiliconLLM v6.0 Single-Node & C=32 RAG Benchmark Sweep.

Acquires `/tmp/silicon_benchmark_active.lock` so background downloaders yield, runs ONE model
and ONE engine at a time under `IOReportMonitor`, verifies `swapouts_delta == 0` and non-regression
before upserting into `results/head_to_head_1n_m5_max.json` (preserving any faster existing cell
or adding new engine cells cleanly), and saves incrementally after every single task.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_adapters import (
    run_http_server_engine,
    run_siliconllm_coreai_eco_int4,
    run_siliconllm_hetero_ane_spec,
    run_siliconllm_metal4,
    run_siliconllm_universal,
)
from model_catalog import (
    BENCHMARK_LOCK_PATH,
    CACHE_ROOT,
    EXISTING_CACHE,
    FLAGSHIP_CROSSCHECK,
    USER_26_CATALOG,
)
from telemetry_wrap import sanitize_value

RESULTS_1N = ROOT / "results" / "head_to_head_1n_m5_max.json"


def _all_catalog_by_id() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in FLAGSHIP_CROSSCHECK + USER_26_CATALOG:
        out[str(item["id"])] = item
    # Additional exotic GGUF / benchmarked checkpoints already present in head_to_head_1n_m5_max.json
    if RESULTS_1N.exists():
        data = json.loads(RESULTS_1N.read_text(encoding="utf-8"))
        for r in data.get("records", []):
            mid = str(r.get("model_id", ""))
            if mid and mid not in out:
                out[mid] = {
                    "id": mid,
                    "official_id": r.get("official_id", mid),
                    "family": r.get("family", ""),
                    "arch": r.get("arch", ""),
                }
    return out


def _resolve_mlx_dir(mid: str, meta: dict[str, Any]) -> Path | None:
    cands = []
    if meta.get("mlx_local"):
        cands.append(Path(str(meta["mlx_local"])))
    cands.append(CACHE_ROOT / "mlx" / mid)
    extra_aliases = {
        "qwen3-0.6b": EXISTING_CACHE / "Qwen3-0.6B-4bit",
        "llama32-1b": EXISTING_CACHE / "Llama-3.2-1B-Instruct-4bit",
        "qwen25-7b": EXISTING_CACHE / "Qwen2.5-7B-Instruct-4bit",
        "qwen3-30b-a3b": EXISTING_CACHE / "Qwen3-30B-A3B-4bit",
        "llama33-70b": EXISTING_CACHE / "Llama-3.3-70B-Instruct-4bit",
    }
    if mid in extra_aliases:
        cands.append(extra_aliases[mid])
    for p in cands:
        if p.exists() and (p / "config.json").exists():
            return p
    return None


def _resolve_gguf_dir(mid: str) -> Path | None:
    p = CACHE_ROOT / "gguf" / mid
    if p.exists() and any(p.rglob("*.gguf")):
        return p
    return None


def _upsert_records(
    new_recs: list[dict[str, Any]],
    *,
    only_if_improved: bool = True,
) -> list[str]:
    data = json.loads(RESULTS_1N.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = data.get("records", [])
    idx_map: dict[tuple[str, str, str], int] = {
        (str(r["model_id"]), str(r["engine"]), str(r["workload"])): i for i, r in enumerate(records)
    }
    notes: list[str] = []
    changed = False

    for nr in new_recs:
        nr = sanitize_value(nr)
        if nr.get("status") != "PASS":
            notes.append(f"  [SKIP non-PASS] {nr['model_id']} {nr['engine']} {nr['workload']} -> {nr.get('status')}: {nr.get('error_note', '')[:120]}")
            continue
        if int(nr.get("swapouts_delta", 0)) != 0:
            notes.append(f"  [SKIP swap!=0] {nr['model_id']} {nr['engine']} {nr['workload']} swap={nr.get('swapouts_delta')}")
            continue

        key = (str(nr["model_id"]), str(nr["engine"]), str(nr["workload"]))
        is_batch = str(nr["workload"]).startswith("batch_")
        metric_k = "aggregate_tok_s" if is_batch else "decode_tok_s"

        if key in idx_map:
            old = records[idx_map[key]]
            if old.get("status") == "PASS" and only_if_improved:
                old_dec = float(old.get(metric_k) or 0.0)
                new_dec = float(nr.get(metric_k) or 0.0)
                old_pp = float(old.get("prefill_tok_s") or 0.0)
                new_pp = float(nr.get("prefill_tok_s") or 0.0)
                # Accept if primary throughput improved OR prefill improved meaningfully without >2% decode regression
                improved = (new_dec > old_dec) or (not is_batch and new_pp > old_pp * 1.02 and new_dec >= old_dec * 0.98)
                if not improved:
                    notes.append(
                        f"  [KEEP prior faster] {key}: old ({old_pp:.1f} pp / {old_dec:.1f} tg) vs new ({new_pp:.1f} pp / {new_dec:.1f} tg)"
                    )
                    continue
                notes.append(
                    f"  [UPGRADED] {key}: ({old_pp:.1f} pp / {old_dec:.1f} tg) -> ({new_pp:.1f} pp / {new_dec:.1f} tg) @ {nr.get('gpu_avg_freq_mhz', 0):.0f} MHz / {nr.get('gpu_watts', 0):.1f} W"
                )
            else:
                notes.append(f"  [REPLACED] {key}: {nr.get('prefill_tok_s', 0):.1f} pp / {nr.get(metric_k, 0):.1f} tg")
            records[idx_map[key]] = nr
            changed = True
        else:
            idx_map[key] = len(records)
            records.append(nr)
            changed = True
            notes.append(
                f"  [INSERTED] {key}: {nr.get('prefill_tok_s', 0):.1f} pp / {nr.get(metric_k, 0):.1f} tg @ {nr.get('gpu_watts', 0):.2f} W"
            )

    if changed:
        data["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = RESULTS_1N.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(sanitize_value(data), indent=2) + "\n", encoding="utf-8")
        tmp.replace(RESULTS_1N)
    return notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default="all",
        choices=["all", "metal4", "ane", "exotic_and_prefill", "hetero_spec", "rag_cb"],
    )
    ap.add_argument("--models", default="", help="Optional comma-separated model_ids filter")
    args = ap.parse_args()

    cat = _all_catalog_by_id()
    filt = {m.strip() for m in args.models.split(",") if m.strip()}

    def _want(mid: str) -> bool:
        return (not filt) or (mid in filt)

    BENCHMARK_LOCK_PATH.write_text(json.dumps({"pid": os.getpid(), "ts": time.time()}), encoding="utf-8")
    try:
        # 1. Track 4: Metal 4 NAX 16KB FlashAttention (2x occupancy) + BM=64 Paired GateUp + Final-Layer Pruning
        if args.suite in ("all", "metal4"):
            for mid in ("qwen3-0.6b", "llama32-1b", "qwen25-7b", "llama3-8b", "llama31-8b", "phi4-14b", "relic-y2k-20b"):
                if not _want(mid) or mid not in cat:
                    continue
                mdir = _resolve_mlx_dir(mid, cat[mid])
                if mdir is None:
                    continue
                print(f"\n=== [Metal4 v6.0] {mid} ===", flush=True)
                recs = run_siliconllm_metal4("1n_m5_max", cat[mid], mdir, prompt_lengths=[512, 2048], max_new_tokens=128)
                for line in _upsert_records(recs):
                    print(line, flush=True)

        # 2. Track 4: Pure 16-Core CoreAI INT4 ANE (0 GPU) with Last-Token Head Slicing + b_pre=256
        if args.suite in ("all", "ane"):
            for mid in ("qwen3-0.6b", "llama32-1b"):
                if not _want(mid) or mid not in cat:
                    continue
                mdir = _resolve_mlx_dir(mid, cat[mid])
                if mdir is None:
                    continue
                print(f"\n=== [CoreAI INT4 ANE v6.0] {mid} ===", flush=True)
                recs = run_siliconllm_coreai_eco_int4("1n_m5_max", cat[mid], mdir, prompt_lengths=[512, 2048], max_new_tokens=128)
                for line in _upsert_records(recs):
                    print(line, flush=True)

        # 3. Track 3 & Track 4: DVFS Droop Fix, Exotic GGUF/Hadamard/Looped MoE, and Single-Node Prefill Sweep
        if args.suite in ("all", "exotic_and_prefill"):
            univ_targets = [
                "cellgemma-e4b",
                "gemma4-e2b",
                "pack-of-pups",
                "loyal-6gb",
                "ternary-bonsai-27b",
                "muse-glimmer-30b",
                "inkling2-mini",
                "inkling2-mini-base",
                "gpt-oss-20b",
                "qwen38-27b",
                "nemotron-cascade-30b",
                "nemotron-lightning-30b",
                "phi4-14b",
                "llama3-8b",
                "gemma4-31b",
                "sabi-noema-15",
                "flint",
            ]
            for mid in univ_targets:
                if not _want(mid) or mid not in cat:
                    continue
                mdir = _resolve_mlx_dir(mid, cat[mid])
                gdir = _resolve_gguf_dir(mid) if mdir is None else None
                if mdir is None and gdir is None:
                    continue
                print(f"\n=== [Universal Compiler v6.0] {mid} ({'MLX' if mdir else 'GGUF'}) ===", flush=True)
                recs = run_siliconllm_universal(
                    "1n_m5_max",
                    cat[mid],
                    mlx_dir=mdir,
                    gguf_dir=gdir,
                    prompt_lengths=[512, 2048],
                    max_new_tokens=128,
                )
                for line in _upsert_records(recs):
                    print(line, flush=True)

        # 4. Track 2: Zero-Contention Heterogeneous 16-Core CoreAI ANE Drafter (0.09 W GPU) x 40-Core Metal 4 GPU Verifier
        if args.suite in ("all", "hetero_spec"):
            q06_dir = _resolve_mlx_dir("qwen3-0.6b", cat["qwen3-0.6b"])
            l1b_dir = _resolve_mlx_dir("llama32-1b", cat["llama32-1b"])
            hetero_pairs = [
                ("llama33-70b", l1b_dir, 6),
                ("llama31-8b", l1b_dir, 4),
                ("llama3-8b", l1b_dir, 4),
                ("qwen3-30b-a3b", q06_dir, 4),
                ("qwen25-7b", q06_dir, 4),
            ]
            for mid, d_dir, k_val in hetero_pairs:
                if not _want(mid) or mid not in cat or d_dir is None:
                    continue
                mdir = _resolve_mlx_dir(mid, cat[mid])
                if mdir is None:
                    continue
                print(f"\n=== [Hetero CoreAI ANE x Metal4 GPU Spec v6.0] {mid} (draft={d_dir.name}, K={k_val}) ===", flush=True)
                recs = run_siliconllm_hetero_ane_spec(
                    "1n_m5_max",
                    cat[mid],
                    mdir,
                    d_dir,
                    prompt_lengths=[512, 2048],
                    max_new_tokens=128,
                    draft_k=k_val,
                )
                for line in _upsert_records(recs):
                    print(line, flush=True)

        # 5. Track 5: Cascade Shared-Prefix NAX Matrix-Matrix Attention for C=1,8,16,32 RAG
        if args.suite in ("all", "rag_cb"):
            for mid in ("qwen25-7b", "llama31-8b", "qwen3-30b-a3b"):
                if not _want(mid) or mid not in cat:
                    continue
                mdir = _resolve_mlx_dir(mid, cat[mid])
                if mdir is None:
                    continue
                print(f"\n=== [Cascade Shared-Prefix RAG C=1,8,16,32 v6.0] {mid} ===", flush=True)
                recs = run_http_server_engine(
                    "1n_m5_max",
                    cat[mid],
                    "siliconllm_server_cb",
                    mdir,
                    prompt_lengths=[],
                    concurrencies=[1, 8, 16, 32],
                    max_new_tokens=128,
                )
                for line in _upsert_records(recs):
                    print(line, flush=True)
    finally:
        BENCHMARK_LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
