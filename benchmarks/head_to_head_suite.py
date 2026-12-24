"""Unified Head-to-Head Competitor Benchmark Orchestrator for Apple Silicon.

Runs all 10 single-node LLM engines head-to-head across the 26 user-requested Hugging Face
models + 5 cached SiliconLLM flagship cross-check models, capturing identical hardware
telemetry (`libIOReport` GPU/ANE/CPU/Package Watts, mJ/tok, GPU DVFS MHz, peak RSS,
`vm_stat` swapouts, TTFT, ITL p50/p95/p99/max, prefill/decode tok/s, cold load ms, and
greedy output SHA-256 parity) into incrementally checkpointed, privacy-sanitized JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from engine_adapters import (
    run_anemll,
    run_http_server_engine,
    run_litert_lm,
    run_llama_cpp,
    run_metalrt,
    run_mlx_lm,
    run_mlx_lm_spec,
    run_ollama,
    run_siliconllm_bitplane_spec,
    run_siliconllm_cpp,
    run_siliconllm_cpp_spec,
    run_siliconllm_eco_ane,
    run_siliconllm_metal4,
    run_siliconllm_universal,
    run_uzu,
)
from model_catalog import BENCHMARK_LOCK_PATH, CACHE_ROOT, EXISTING_CACHE, FLAGSHIP_CROSSCHECK, USER_26_CATALOG
from telemetry_wrap import get_hardware_profile, sanitize_value

RESULTS_DIR = ROOT / "results"

# Extra official Mirai (`uzu`) benchmarks matching catalog + flagship tiers
UZU_MODEL_MAP: dict[str, str] = {
    "qwen3-0.6b": "trymirai/Qwen3.5-0.8B-M",
    "muse-glimmer-30b": "trymirai/Muse-Glimmer-30B-M",
    "qwen4-35b-a3b": "trymirai/Qwen4-35B-A3B-M",
    "smolswarm-9b": "trymirai/Qwen3.5-9B-M",
    "sabi-noema-15": "trymirai/Qwen3.8-27B-M",
}

ANEMLL_MODEL_MAP: dict[str, Path] = {
    "llama32-1b": CACHE_ROOT / "anemll" / "llama32-1b",
}

ALL_CATALOG: list[dict[str, Any]] = FLAGSHIP_CROSSCHECK + USER_26_CATALOG


def _dir_is_complete(d: Path, kind: str) -> bool:
    """Return True when a downloaded repo dir has all required weights."""
    if not d.exists() or not d.is_dir():
        return False
    dl_cache = d / ".cache" / "huggingface" / "download"
    if kind == "mlx":
        if not (d / "config.json").exists():
            return False
        sfs = [p for p in d.rglob("*.safetensors") if p.is_file() and p.stat().st_size > 1_000_000]
        if not sfs:
            return False
        idx = d / "model.safetensors.index.json"
        if idx.exists():
            try:
                wmap = json.loads(idx.read_text()).get("weight_map", {})
                needed = set(wmap.values())
                have = {p.name for p in d.glob("*.safetensors") if p.stat().st_size > 1_000_000}
                return bool(needed) and needed.issubset(have)
            except Exception:
                return False
        if dl_cache.exists() and any(dl_cache.rglob("*.incomplete")):
            return False
        return True
    if kind == "gguf":
        if dl_cache.exists() and any(dl_cache.rglob("*.incomplete")):
            return False
        ggufs = [
            p for p in d.rglob("*.gguf")
            if p.is_file() and "mmproj" not in p.name.lower() and p.stat().st_size > 10_000_000
        ]
        if not ggufs:
            return False
        # Verify sharded completeness if named *-00001-of-0000N.gguf
        import re
        for g in ggufs:
            m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", g.name)
            if m:
                tot = int(m.group(2))
                if len(ggufs) < tot:
                    return False
        return True
    if kind == "anemll":
        return (d / "meta.yaml").exists()
    if kind == "litert":
        if dl_cache.exists() and any(dl_cache.rglob("*.incomplete")):
            return False
        return any(p.is_file() and p.stat().st_size > 10_000_000 for p in d.glob("*.litertlm"))
    return False


def resolve_local_assets(m: dict[str, Any]) -> dict[str, Path | None]:
    mid = m["id"]
    mlx_path: Path | None = None
    if m.get("mlx_local") and _dir_is_complete(Path(m["mlx_local"]), "mlx"):
        mlx_path = Path(m["mlx_local"])
    elif _dir_is_complete(CACHE_ROOT / "mlx" / mid, "mlx"):
        mlx_path = CACHE_ROOT / "mlx" / mid

    gguf_path: Path | None = None
    if _dir_is_complete(CACHE_ROOT / "gguf" / mid, "gguf"):
        gguf_path = CACHE_ROOT / "gguf" / mid

    mirai_path: Path | None = None
    if (CACHE_ROOT / "mirai" / mid).exists():
        mirai_path = CACHE_ROOT / "mirai" / mid

    anemll_path: Path | None = None
    cand_a = ANEMLL_MODEL_MAP.get(mid)
    if cand_a and _dir_is_complete(cand_a, "anemll"):
        anemll_path = cand_a

    litert_path: Path | None = None
    if _dir_is_complete(CACHE_ROOT / "litert" / mid, "litert"):
        litert_path = CACHE_ROOT / "litert" / mid

    litert_npu_path: Path | None = None
    if _dir_is_complete(CACHE_ROOT / "litert" / f"{mid}-npu", "litert"):
        litert_npu_path = CACHE_ROOT / "litert" / f"{mid}-npu"

    return {
        "mlx": mlx_path,
        "gguf": gguf_path,
        "mirai": mirai_path,
        "anemll": anemll_path,
        "litert": litert_path,
        "litert_npu": litert_npu_path,
    }


def _load_report(path: Path, config_id: str) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return sanitize_value({
        "meta": {
            "config_id": config_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware": get_hardware_profile(),
            "methodology": {
                "decoding": "greedy (temperature=0.0, seed=42)",
                "single_stream_workloads": ["single_pp512_tg128", "single_pp2048_tg128"],
                "batch_serving_workloads": ["batch_c1_rag", "batch_c8_rag", "batch_c16_rag", "batch_c32_rag"],
                "telemetry": "libIOReport hardware energy counters (GPU/ANE/CPU/Package Watts, mJ/tok, GPU DVFS MHz, IOAccel util), 50ms process-tree peak RSS, macOS vm_stat swapouts delta",
            },
        },
        "catalog_access_audit": [
            {
                "id": m["id"],
                "official_id": m["official_id"],
                "access": m.get("access", "public"),
                "tier": m.get("tier", ""),
                "arch": m.get("arch", ""),
                "access_note": m.get("access_note", ""),
            }
            for m in USER_26_CATALOG
        ],
        "records": [],
    })


def _save_report(path: Path, rep: dict[str, Any]) -> None:
    rep["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sanitize_value(rep), indent=2) + "\n")
    tmp.replace(path)


def _upsert_records(rep: dict[str, Any], new_recs: list[dict[str, Any]]) -> None:
    by_key = {
        (r["config_id"], r["model_id"], r["engine"], r["workload"]): i
        for i, r in enumerate(rep["records"])
    }
    for r in new_recs:
        k = (r["config_id"], r["model_id"], r["engine"], r["workload"])
        if k in by_key:
            rep["records"][by_key[k]] = r
        else:
            by_key[k] = len(rep["records"])
            rep["records"].append(r)


def _has_done(rep: dict[str, Any], config_id: str, model_id: str, engine: str, workloads: list[str]) -> bool:
    existing = {
        r["workload"]: r["status"]
        for r in rep["records"]
        if r["config_id"] == config_id and r["model_id"] == model_id and r["engine"] == engine
    }
    return all(w in existing and existing[w] in ("PASS", "UNSUPPORTED_ARCH", "OOM") for w in workloads)


def _print_recs(recs: list[dict[str, Any]]) -> None:
    for r in recs:
        if r["status"] == "PASS":
            print(
                f"    [PASS] {r['engine']:<21} {r['workload']:<20} "
                f"pp={r['prefill_tok_s']:>7.1f}  tg={r['decode_tok_s']:>6.1f} tok/s  "
                f"TTFT={r['ttft_ms']:>6.1f}ms  ITL50/99={r['itl_p50_ms']:>5.1f}/{r['itl_p99_ms']:>5.1f}ms  "
                f"GPU={r['gpu_watts']:>5.1f}W ({r['gpu_mj_per_tok']:>6.1f} mJ/t)  "
                f"RSS={r['peak_rss_mib']:>7.0f}MiB  swap={r['swapouts_delta']}",
                flush=True,
            )
        else:
            note = (r.get("error_note") or "").replace("\n", " ")[:90]
            print(f"    [{r['status']:<16}] {r['engine']:<21} {r['workload']:<20} {note}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="SiliconLLM Head-to-Head Competitor Benchmark Suite")
    ap.add_argument("--config", default="1n_m5_max", help="Hardware config ID (e.g. 1n_m5_max, 1n_m5_pro)")
    ap.add_argument("--out", default=None, help="Output JSON path (default results/head_to_head_<config>.json)")
    ap.add_argument("--models", nargs="*", default=None, help="Specific catalog model IDs to run (default: all ready)")
    ap.add_argument(
        "--engines",
        nargs="*",
        default=[
            "siliconllm_cpp",
            "siliconllm_metal4",
            "mlx_lm",
            "llama_cpp",
            "ollama",
            "vllm_mlx",
            "omlx",
            "metalrt",
            "uzu",
            "anemll",
            "litert_lm",
            "litert_lm_mtp",
            "litert_lm_npu",
            "litert_lm_npu_mtp",
        ],
        help="Engines to benchmark",
    )
    ap.add_argument("--prompt-lens", nargs="+", type=int, default=[512, 2048])
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--batch-serving", action="store_true", help="Also run C=1,8,16,32 shared-prefix RAG batching")
    ap.add_argument("--batch-models", nargs="*", default=["qwen25-7b", "llama31-8b", "qwen3-30b-a3b", "muse-glimmer-30b"])
    ap.add_argument("--concurrencies", nargs="+", type=int, default=[1, 8, 16, 32])
    ap.add_argument("--resume", action="store_true", help="Skip already-completed (model, engine, workload) entries")
    ap.add_argument("--list-ready", action="store_true", help="List currently downloaded/ready models and exit")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else (RESULTS_DIR / f"head_to_head_{args.config}.json")
    selected = [m for m in ALL_CATALOG if (not args.models or m["id"] in set(args.models))]

    if args.list_ready:
        print(f"Checking local assets for {len(selected)} catalog models...")
        for m in selected:
            a = resolve_local_assets(m)
            flags = [k for k, v in a.items() if v is not None]
            if m["id"] in UZU_MODEL_MAP:
                flags.append(f"uzu:{UZU_MODEL_MAP[m['id']]}")
            print(f"  {m['id']:<24} tier={m['tier']:<9} ready={','.join(flags) or 'NONE'}")
        return

    rep = _load_report(out_path, args.config)
    _save_report(out_path, rep)
    engines_set = set(args.engines)
    single_wks = [f"single_pp{p}_tg{args.max_new}" for p in args.prompt_lens]

    import os as _os
    wrote_lock = False
    if not BENCHMARK_LOCK_PATH.exists():
        BENCHMARK_LOCK_PATH.write_text(
            json.dumps({"pid": _os.getpid(), "suite": "head_to_head_suite", "config": args.config, "ts": time.time()}),
            encoding="utf-8",
        )
        wrote_lock = True

    print(f"=== Head-to-Head Suite | config={args.config} | out={out_path} ===", flush=True)
    try:
        _run_selected_sweep(args, out_path, rep, selected, engines_set, single_wks)
    finally:
        if wrote_lock:
            BENCHMARK_LOCK_PATH.unlink(missing_ok=True)

    print(f"\n=== Completed sweep: {len(rep['records'])} total records saved to {out_path} ===", flush=True)


def _run_selected_sweep(
    args: argparse.Namespace,
    out_path: Path,
    rep: dict[str, Any],
    selected: list[dict[str, Any]],
    engines_set: set[str],
    single_wks: list[str],
) -> None:
    for m in selected:
        mid = m["id"]
        assets = resolve_local_assets(m)
        has_any = any(assets.values()) or (mid in UZU_MODEL_MAP and "uzu" in engines_set)
        if not has_any:
            continue
        print(
            f"\n>>> Model: {mid} ({m['official_id']}, arch={m.get('arch')}) "
            f"[mlx={'Y' if assets['mlx'] else 'N'} gguf={'Y' if assets['gguf'] else 'N'} "
            f"anemll={'Y' if assets['anemll'] else 'N'} litert={'Y' if (assets['litert'] or assets['litert_npu']) else 'N'}]",
            flush=True,
        )

        # MLX-weight engines
        if assets["mlx"]:
            mlx_dir = assets["mlx"]
            if "siliconllm_cpp" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "siliconllm_cpp", single_wks)):
                recs = run_siliconllm_cpp(args.config, m, mlx_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if mid == "llama33-70b" and "siliconllm_cpp_spec" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "siliconllm_cpp_spec", single_wks)):
                recs = run_siliconllm_cpp_spec(args.config, m, mlx_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if "siliconllm_metal4" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "siliconllm_metal4", single_wks)):
                recs = run_siliconllm_metal4(args.config, m, mlx_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if "siliconllm_v5_selfspec" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "siliconllm_v5_selfspec", single_wks)):
                recs = run_siliconllm_bitplane_spec(args.config, m, mlx_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if "mlx_lm" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "mlx_lm", single_wks)):
                recs = run_mlx_lm(args.config, m, mlx_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            draft_1b = EXISTING_CACHE / "Llama-3.2-1B-Instruct-4bit"
            if mid == "llama33-70b" and draft_1b.exists() and "mlx_lm_spec" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "mlx_lm_spec", single_wks)):
                recs = run_mlx_lm_spec(args.config, m, mlx_dir, draft_1b, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if "metalrt" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "metalrt", single_wks)):
                recs = run_metalrt(args.config, m, mlx_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if "vllm_mlx" in engines_set:
                concs = args.concurrencies if (args.batch_serving and mid in args.batch_models) else None
                wks = single_wks + ([f"batch_c{c}_rag" for c in concs] if concs else [])
                if not (args.resume and _has_done(rep, args.config, mid, "vllm_mlx", wks)):
                    recs = run_http_server_engine(args.config, m, "vllm_mlx", mlx_dir, args.prompt_lens, concs, args.max_new)
                    _print_recs(recs)
                    _upsert_records(rep, recs)
                    _save_report(out_path, rep)

            if "omlx" in engines_set:
                concs = args.concurrencies if (args.batch_serving and mid in args.batch_models) else None
                wks = single_wks + ([f"batch_c{c}_rag" for c in concs] if concs else [])
                if not (args.resume and _has_done(rep, args.config, mid, "omlx", wks)):
                    recs = run_http_server_engine(args.config, m, "omlx", mlx_dir, args.prompt_lens, concs, args.max_new)
                    _print_recs(recs)
                    _upsert_records(rep, recs)
                    _save_report(out_path, rep)

            if args.batch_serving and mid in args.batch_models and "siliconllm_server_cb" in engines_set:
                wks = [f"batch_c{c}_rag" for c in args.concurrencies]
                if not (args.resume and _has_done(rep, args.config, mid, "siliconllm_server_cb", wks)):
                    recs = run_http_server_engine(
                        args.config, m, "siliconllm_server_cb", mlx_dir, [], args.concurrencies, args.max_new, kv_quant="none"
                    )
                    _print_recs(recs)
                    _upsert_records(rep, recs)
                    _save_report(out_path, rep)

        # GGUF-weight engines
        if assets["gguf"]:
            gguf_dir = assets["gguf"]
            if "llama_cpp" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "llama_cpp", single_wks)):
                recs = run_llama_cpp(args.config, m, gguf_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if "ollama" in engines_set and not (args.resume and _has_done(rep, args.config, mid, "ollama", single_wks)):
                recs = run_ollama(args.config, m, gguf_dir, args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

            if args.batch_serving and mid in args.batch_models and "llama_server" in engines_set:
                wks = [f"batch_c{c}_rag" for c in args.concurrencies]
                if not (args.resume and _has_done(rep, args.config, mid, "llama_server", wks)):
                    recs = run_http_server_engine(
                        args.config, m, "llama_server", gguf_dir, [], args.concurrencies, args.max_new
                    )
                    _print_recs(recs)
                    _upsert_records(rep, recs)
                    _save_report(out_path, rep)

        # Mirai `uzu` engine
        if "uzu" in engines_set and mid in UZU_MODEL_MAP:
            if not (args.resume and _has_done(rep, args.config, mid, "uzu", single_wks)):
                recs = run_uzu(args.config, m, UZU_MODEL_MAP[mid], assets["mirai"], args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

        # SiliconLLM v5.0 Universal ICB Compiler (MLX or GGUF, 150+ architectures)
        if "siliconllm_v5_universal" in engines_set and (assets["mlx"] or assets["gguf"]):
            if not (args.resume and _has_done(rep, args.config, mid, "siliconllm_v5_universal", single_wks)):
                recs = run_siliconllm_universal(args.config, m, assets["mlx"], assets["gguf"], args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

        # ANEMLL Core ML ANE engine + SiliconLLM v5.0 Eco ANE Gear
        if "anemll" in engines_set and assets["anemll"]:
            ane_wks = [f"single_pp256_tg{args.max_new}"]
            if not (args.resume and _has_done(rep, args.config, mid, "anemll", ane_wks)):
                recs = run_anemll(args.config, m, assets["anemll"], args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

        if "siliconllm_v5_eco_ane" in engines_set and assets["anemll"]:
            ane_wks = [f"single_pp256_tg{args.max_new}"]
            if not (args.resume and _has_done(rep, args.config, mid, "siliconllm_v5_eco_ane", ane_wks)):
                recs = run_siliconllm_eco_ane(args.config, m, assets["anemll"], args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

        # Google AI Edge LiteRT-LM (ML Drift Metal GPU + Apple Core AI ANE + On-Device MTP)
        if "litert_lm" in engines_set and assets["litert"]:
            if not (args.resume and _has_done(rep, args.config, mid, "litert_lm", single_wks)):
                recs = run_litert_lm(args.config, m, assets["litert"], "gpu", "off", args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

        if "litert_lm_mtp" in engines_set and assets["litert"]:
            if not (args.resume and _has_done(rep, args.config, mid, "litert_lm_mtp", single_wks)):
                recs = run_litert_lm(args.config, m, assets["litert"], "gpu", "on", args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

        if "litert_lm_npu" in engines_set and assets["litert_npu"]:
            if not (args.resume and _has_done(rep, args.config, mid, "litert_lm_npu", single_wks)):
                recs = run_litert_lm(args.config, m, assets["litert_npu"], "npu", "off", args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)

        if "litert_lm_npu_mtp" in engines_set and assets["litert_npu"]:
            if not (args.resume and _has_done(rep, args.config, mid, "litert_lm_npu_mtp", single_wks)):
                recs = run_litert_lm(args.config, m, assets["litert_npu"], "npu", "on", args.prompt_lens, args.max_new)
                _print_recs(recs)
                _upsert_records(rep, recs)
                _save_report(out_path, rep)


if __name__ == "__main__":
    main()
