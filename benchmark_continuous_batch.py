"""Multi-User Concurrent Serving Benchmark: Serialized `server.py` vs Continuous Batching + Radix Prefix Cache + PolarQuant KV.

Measures live concurrent multi-user serving (`concurrency = 1, 4, 8, 16, 32`) on:
  - `Qwen2.5-7B-Instruct-4bit`
  - `Qwen3-30B-A3B-4bit`

Compares:
  1. Serialized `server.py` (`continuous_batching=False`, greedy)
  2. Continuous Batching (`continuous_batching=True`, cold / unique prompts)
  3. Continuous Batching + Radix Prefix Cache (`continuous_batching=True`, shared ~512-tok RAG/system prefix)
  4. Continuous Batching + Radix Prefix Cache + PolarQuant (`kv_quant="polar"`, `3.765x` KV compression)

Records `aggregate tok/s`, `per-user tok/s`, `P50/P95 TTFT` (cold vs prefix-cached), `prefix_hit_pct`,
`GPU Watts`, and `mJ/tok` to `results/continuous_batch_report.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

import mlx.core as mx

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profile_silicon_llm import SiliconTelemetryMonitor
from server import SiliconInferenceRuntime, create_http_server


SHARED_RAG_SYSTEM_PROMPT = (
    "You are SiliconLLM, an enterprise Apple Silicon local inference engine deployed on M5 Max unified memory. "
    "Use the following internal architecture brief as authoritative context when answering user questions.\n\n"
    "=== INTERNAL ARCHITECTURE BRIEF ===\n"
    "1. Unified Memory Architecture (UMA): CPU, GPU, and 16-core Neural Engine share a single coherent physical "
    "memory pool with up to 546 GB/s bandwidth per Mac Studio node and zero PCIe host-to-device copy overhead. "
    "This eliminates discrete VRAM ceilings and allows 7B, 30B MoE, 70B, and 235B-405B quantized models to run "
    "locally with zero cloud egress and deterministic memory residency.\n"
    "2. Metal 4 Neural Accelerator (NAX): Dedicated matrix-multiply acceleration tiles inside each GPU core deliver "
    "high compute throughput for both prefill GEMMs and batched decode GEMMs when batch size scales from B=1 to B=32. "
    "Single-user B=1 decode is strictly memory-bandwidth bound, so packing multiple concurrent user requests into "
    "a single batched weight read amortizes weight memory bandwidth across B users, scaling aggregate throughput "
    "and slashing energy per generated token (mJ/tok).\n"
    "3. Radix Prefix Cache: Enterprise RAG, coding agents, and multi-turn chat workloads repeatedly share long "
    "system prompts, tool schemas, and retrieved documents. A token-level Patricia radix trie stores per-layer KV "
    "tensors bounded by an explicit MiB budget with LRU eviction, skipping redundant prefill compute and reducing "
    "Time-To-First-Token (TTFT) by 5x-20x on shared prefixes.\n"
    "4. DoubleKV Single-Pass PolarQuant: Compresses head_dim=128 KV cache vectors from 256 bytes (FP16) down to "
    "68 bytes (3.765x compression) using random Hadamard sign rotation and packed 4-bit polar quantization, enabling "
    "3.765x more concurrent users and cached prefixes within the same UMA memory footprint.\n"
    "5. MiniMesh DVFS Keepalive Guard: Apple Silicon GPU frequency governors downclock by ~50% after 6-7 ms of "
    "idle time. A lightweight <4 ms keepalive pulse prevents DVFS cliff stalls between bursty request waves while "
    "auto-pausing to ~0 W standby after 30 s of true inactivity.\n"
    "=== END BRIEF ===\n"
    "Answer concisely in 2-3 factual sentences."
)

USER_QUESTIONS = [
    "How does UMA eliminate PCIe copy overhead on Apple Silicon?",
    "Why does continuous batching scale aggregate throughput over B=1 decode?",
    "How does the Radix Prefix Cache lower TTFT for enterprise RAG workloads?",
    "What compression ratio does DoubleKV PolarQuant achieve for head_dim=128?",
    "Why does MiniMesh DVFS keepalive pulse at under 6 ms?",
    "How does batched decode reduce GPU millijoules per token?",
    "What happens when the DVFS keepalive guard is idle for more than 30 seconds?",
    "Why is single-user B=1 decode memory-bandwidth bound on M5 Max?",
    "How does Patricia trie edge splitting help multi-turn chat histories?",
    "What role does Metal 4 NAX play during prefill and batched decode?",
    "How does PolarQuant affect concurrent user capacity in unified memory?",
    "Why does left-padded BatchKVCache preserve exact greedy token parity?",
    "What is the benefit of immediate per-sequence retirement on EOS?",
    "How does zero cloud egress benefit regulated enterprise deployments?",
    "Why does weight amortization improve tokens per second at B=16 and B=32?",
    "How does LRU leaf eviction keep prefix cache memory strictly bounded?",
]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _resolve_model(name: str) -> str:
    p = Path(name).expanduser()
    if p.exists():
        return str(p)
    cand = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / name
    if cand.exists():
        return str(cand)
    return name


def _run_http_wave(
    base_url: str,
    model_id: str,
    payloads: list[dict[str, Any]],
    concurrency: int,
    monitor: SiliconTelemetryMonitor,
) -> dict[str, Any]:
    opener = build_opener(ProxyHandler({}))

    def _call(body_dict: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(body_dict).encode("utf-8")
        req = Request(
            f"{base_url}/v1/chat/completions",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with opener.open(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            hdrs = dict(resp.headers.items())
        t1 = time.perf_counter()
        tel = data["apple_silicon_telemetry"]
        usage = data["usage"]
        return {
            "wall_s": t1 - t0,
            "prompt_tokens": int(usage["prompt_tokens"]),
            "completion_tokens": int(usage["completion_tokens"]),
            "ttft_ms": float(tel.get("ttft_ms", tel.get("prefill_ms", 0.0))),
            "decode_tok_s": float(tel.get("decode_tok_per_sec", 0.0)),
            "active_batch": int(tel.get("active_batch_size", 1)),
            "peak_batch": int(tel.get("peak_batch_size", 1)),
            "prefix_hit_pct": float(tel.get("prefix_cache_hit_pct", 0.0)),
            "active_kv_mib": float(tel.get("active_kv_mib", 0.0)),
            "hdr_cb": hdrs.get("X-Apple-Silicon-Continuous-Batch", "false"),
        }

    mx.synchronize()
    monitor.begin()
    t_wave0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(_call, payloads))
    t_wave1 = time.perf_counter()
    mx.synchronize()
    hw = monitor.end()

    wall_s = max(1e-6, t_wave1 - t_wave0)
    total_comp = sum(r["completion_tokens"] for r in results)
    total_prompt = sum(r["prompt_tokens"] for r in results)
    agg_tps = total_comp / wall_s
    per_user_tps = statistics.mean(r["decode_tok_s"] for r in results) if results else 0.0
    ttfts = [r["ttft_ms"] for r in results]
    gpu_watts = float(hw.get("gpu_watts", 0.0))
    gpu_joules = float(hw.get("gpu_joules", 0.0))
    mj_per_tok = (gpu_joules * 1000.0) / max(1, total_comp)

    return {
        "concurrency": concurrency,
        "num_requests": len(results),
        "wall_seconds": round(wall_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "aggregate_tok_s": round(agg_tps, 2),
        "per_user_tok_s": round(per_user_tps, 2),
        "p50_ttft_ms": round(_percentile(ttfts, 50.0), 2),
        "p95_ttft_ms": round(_percentile(ttfts, 95.0), 2),
        "prefix_hit_pct": round(statistics.mean(r["prefix_hit_pct"] for r in results), 2),
        "peak_batch_size": max(r["peak_batch"] for r in results),
        "active_kv_mib": round(max(r["active_kv_mib"] for r in results), 2),
        "gpu_watts": round(gpu_watts, 2),
        "gpu_joules": round(gpu_joules, 3),
        "mj_per_tok": round(mj_per_tok, 2),
    }


def _build_payloads(
    model_id: str,
    concurrency: int,
    max_tokens: int,
    *,
    shared_prefix: bool,
    salt: str = "",
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for i in range(concurrency):
        q = USER_QUESTIONS[i % len(USER_QUESTIONS)]
        if shared_prefix:
            sys_msg = SHARED_RAG_SYSTEM_PROMPT
            user_msg = f"[Request {i + 1}] {q}"
        else:
            # Unique prefix per request so RadixPrefixCache has 0% hit (true cold TTFT baseline)
            sys_msg = f"[Session {salt}-{i + 1:03d}] {SHARED_RAG_SYSTEM_PROMPT}"
            user_msg = f"[ColdReq {i + 1}] {q}"
        payloads.append({
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": max_tokens,
            "speculative": False,
        })
    return payloads


def benchmark_model(
    model_name: str,
    concurrencies: list[int],
    *,
    max_tokens: int = 64,
    prefix_cache_mb: float = 2048.0,
    include_polar: bool = True,
) -> dict[str, Any]:
    resolved = _resolve_model(model_name)
    print(f"\n{'=' * 78}\nBenchmarking {model_name} ({resolved})\n{'=' * 78}", flush=True)
    report: dict[str, Any] = {
        "model": model_name,
        "max_tokens": max_tokens,
        "concurrencies": concurrencies,
        "serialized": {},
        "continuous_cold": {},
        "continuous_prefix_cached": {},
        "continuous_polar_cached": {},
    }

    with SiliconTelemetryMonitor() as hw_mon:
        # ------------------------------------------------------------------
        # 1. Serialized server.py baseline
        # ------------------------------------------------------------------
        print(f"[{model_name}] Loading serialized server.py baseline...", flush=True)
        rt_ser = SiliconInferenceRuntime(
            resolved,
            continuous_batching=False,
            dvfs_keepalive=True,
            dvfs_interval_ms=4.0,
        )
        srv_ser = create_http_server(rt_ser, host="127.0.0.1", port=0)
        port_ser = srv_ser.server_address[1]
        th_ser = threading.Thread(target=srv_ser.serve_forever, daemon=True)
        th_ser.start()
        base_ser = f"http://127.0.0.1:{port_ser}"
        try:
            # Warmup 1 request
            _run_http_wave(base_ser, model_name, _build_payloads(model_name, 1, 8, shared_prefix=True), 1, hw_mon)
            for c in concurrencies:
                # For serialized server, run all C concurrent clients (or cap at 8 if huge? No, run all C with max_tokens=64!)
                pls = _build_payloads(model_name, c, max_tokens, shared_prefix=True)
                m = _run_http_wave(base_ser, model_name, pls, c, hw_mon)
                report["serialized"][str(c)] = m
                print(
                    f"  [Serialized C={c:2d}] agg={m['aggregate_tok_s']:7.1f} tok/s | "
                    f"user={m['per_user_tok_s']:6.1f} tok/s | P50/P95 TTFT={m['p50_ttft_ms']:7.1f}/{m['p95_ttft_ms']:7.1f} ms | "
                    f"{m['gpu_watts']:5.1f} W | {m['mj_per_tok']:6.1f} mJ/tok",
                    flush=True,
                )
        finally:
            srv_ser.shutdown()
            srv_ser.server_close()
            rt_ser.close()
            del rt_ser
            gc.collect()
            mx.clear_cache()

        # ------------------------------------------------------------------
        # 2. Continuous Batching + Radix Prefix Cache (FP16)
        # ------------------------------------------------------------------
        print(f"[{model_name}] Loading Continuous Batching + Radix Prefix Cache (FP16)...", flush=True)
        rt_cb = SiliconInferenceRuntime(
            resolved,
            continuous_batching=True,
            max_batch_size=max(32, max(concurrencies)),
            prefix_cache_mb=prefix_cache_mb,
            kv_quant="none",
            dvfs_keepalive=True,
            dvfs_interval_ms=4.0,
        )
        srv_cb = create_http_server(rt_cb, host="127.0.0.1", port=0)
        port_cb = srv_cb.server_address[1]
        th_cb = threading.Thread(target=srv_cb.serve_forever, daemon=True)
        th_cb.start()
        base_cb = f"http://127.0.0.1:{port_cb}"
        try:
            # Warmup
            _run_http_wave(base_cb, model_name, _build_payloads(model_name, 1, 8, shared_prefix=False, salt="warm"), 1, hw_mon)
            assert rt_cb.batch_scheduler is not None

            # 2a. Cold (unique prefixes per request, prefix cache cleared before each C)
            for c in concurrencies:
                rt_cb.batch_scheduler.prefix_cache.clear()
                pls = _build_payloads(model_name, c, max_tokens, shared_prefix=False, salt=f"cold-{c}")
                m = _run_http_wave(base_cb, model_name, pls, c, hw_mon)
                report["continuous_cold"][str(c)] = m
                print(
                    f"  [CB-Cold    C={c:2d}] agg={m['aggregate_tok_s']:7.1f} tok/s | "
                    f"user={m['per_user_tok_s']:6.1f} tok/s | P50/P95 TTFT={m['p50_ttft_ms']:7.1f}/{m['p95_ttft_ms']:7.1f} ms | "
                    f"hit={m['prefix_hit_pct']:5.1f}% | {m['gpu_watts']:5.1f} W | {m['mj_per_tok']:6.1f} mJ/tok",
                    flush=True,
                )

            # 2b. Prefix-Cached (seed shared RAG system prompt once, then measure warm RadixPrefixCache waves)
            rt_cb.batch_scheduler.prefix_cache.clear()
            _run_http_wave(base_cb, model_name, _build_payloads(model_name, 1, 4, shared_prefix=True), 1, hw_mon)
            for c in concurrencies:
                pls = _build_payloads(model_name, c, max_tokens, shared_prefix=True)
                m = _run_http_wave(base_cb, model_name, pls, c, hw_mon)
                report["continuous_prefix_cached"][str(c)] = m
                print(
                    f"  [CB-Radix   C={c:2d}] agg={m['aggregate_tok_s']:7.1f} tok/s | "
                    f"user={m['per_user_tok_s']:6.1f} tok/s | P50/P95 TTFT={m['p50_ttft_ms']:7.1f}/{m['p95_ttft_ms']:7.1f} ms | "
                    f"hit={m['prefix_hit_pct']:5.1f}% | {m['gpu_watts']:5.1f} W | {m['mj_per_tok']:6.1f} mJ/tok",
                    flush=True,
                )
        finally:
            srv_cb.shutdown()
            srv_cb.server_close()
            rt_cb.close()
            del rt_cb
            gc.collect()
            mx.clear_cache()

        # ------------------------------------------------------------------
        # 3. Continuous Batching + Radix Prefix Cache + PolarQuant (3.765x KV)
        # ------------------------------------------------------------------
        if include_polar:
            print(f"[{model_name}] Loading Continuous Batching + Radix + PolarQuant (3.765x KV)...", flush=True)
            rt_pq = SiliconInferenceRuntime(
                resolved,
                continuous_batching=True,
                max_batch_size=max(32, max(concurrencies)),
                prefix_cache_mb=prefix_cache_mb,
                kv_quant="polar",
                dvfs_keepalive=True,
                dvfs_interval_ms=4.0,
            )
            srv_pq = create_http_server(rt_pq, host="127.0.0.1", port=0)
            port_pq = srv_pq.server_address[1]
            th_pq = threading.Thread(target=srv_pq.serve_forever, daemon=True)
            th_pq.start()
            base_pq = f"http://127.0.0.1:{port_pq}"
            try:
                _run_http_wave(base_pq, model_name, _build_payloads(model_name, 1, 4, shared_prefix=True), 1, hw_mon)
                polar_cs = [c for c in concurrencies if c in (1, 16, 32)] or [concurrencies[-1]]
                for c in polar_cs:
                    pls = _build_payloads(model_name, c, max_tokens, shared_prefix=True)
                    m = _run_http_wave(base_pq, model_name, pls, c, hw_mon)
                    report["continuous_polar_cached"][str(c)] = m
                    print(
                        f"  [CB-Polar   C={c:2d}] agg={m['aggregate_tok_s']:7.1f} tok/s | "
                        f"user={m['per_user_tok_s']:6.1f} tok/s | P50/P95 TTFT={m['p50_ttft_ms']:7.1f}/{m['p95_ttft_ms']:7.1f} ms | "
                        f"hit={m['prefix_hit_pct']:5.1f}% | KV={m['active_kv_mib']:6.1f} MiB | {m['gpu_watts']:5.1f} W",
                        flush=True,
                    )
            finally:
                srv_pq.shutdown()
                srv_pq.server_close()
                rt_pq.close()
                del rt_pq
                gc.collect()
                mx.clear_cache()

    # Summary ratios
    summary: dict[str, Any] = {}
    for c in concurrencies:
        cs = str(c)
        ser = report["serialized"].get(cs)
        cold = report["continuous_cold"].get(cs)
        rad = report["continuous_prefix_cached"].get(cs)
        if ser and rad and cold:
            summary[cs] = {
                "agg_tps_speedup_vs_serialized": round(rad["aggregate_tok_s"] / max(1e-6, ser["aggregate_tok_s"]), 2),
                "ttft_p50_speedup_cached_vs_cold": round(cold["p50_ttft_ms"] / max(1e-6, rad["p50_ttft_ms"]), 2),
                "ttft_p95_speedup_cached_vs_cold": round(cold["p95_ttft_ms"] / max(1e-6, rad["p95_ttft_ms"]), 2),
                "mj_per_tok_reduction_vs_serialized": round(ser["mj_per_tok"] / max(1e-6, rad["mj_per_tok"]), 2),
            }
    report["summary"] = summary
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Continuous Batching + Radix Prefix Cache + PolarQuant KV")
    ap.add_argument(
        "--models",
        default="Qwen2.5-7B-Instruct-4bit,Qwen3-30B-A3B-4bit",
        help="Comma-separated list of model names or paths",
    )
    ap.add_argument(
        "--concurrencies",
        default="1,4,8,16,32",
        help="Comma-separated concurrency levels (default: 1,4,8,16,32)",
    )
    ap.add_argument("--max-tokens", type=int, default=64, help="Completion tokens per request (default: 64)")
    ap.add_argument("--prefix-cache-mb", type=float, default=2048.0, help="Radix prefix cache MiB budget (default: 2048)")
    ap.add_argument("--no-polar", action="store_true", help="Skip PolarQuant KV benchmark pass")
    ap.add_argument(
        "--out",
        default=str(ROOT / "results" / "continuous_batch_report.json"),
        help="Output JSON path",
    )
    ns = ap.parse_args()

    models = [m.strip() for m in ns.models.split(",") if m.strip()]
    concurrencies = [int(x.strip()) for x in ns.concurrencies.split(",") if x.strip()]

    full_report: dict[str, Any] = {
        "benchmark": "SiliconLLM Production Continuous Batching + Radix Prefix Cache + PolarQuant KV",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": mx.device_info(),
        "concurrencies": concurrencies,
        "max_tokens": ns.max_tokens,
        "prefix_cache_mb": ns.prefix_cache_mb,
        "models": {},
    }

    for model_name in models:
        full_report["models"][model_name] = benchmark_model(
            model_name,
            concurrencies,
            max_tokens=ns.max_tokens,
            prefix_cache_mb=ns.prefix_cache_mb,
            include_polar=not ns.no_polar,
        )

    out_path = Path(ns.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
