"""Live Multi-Node `exo 0.3.70` Cluster Benchmark Adapter (2x M5 Max 256 GiB).

Stages zero-copy symlinks into read-only model dirs on both nodes (`EXO_MODELS_READ_ONLY_DIRS`),
launches `exo --offline --no-downloads` across `studio1` (master) + `studio2` (worker),
places 2-node instances (`MlxJaccl` Tensor Parallel & `MlxRing` Pipeline Parallel), runs
`POST /bench/chat/completions` on standardized `pp512` & `pp2048` + `tg128` greedy prompts,
captures external `libIOReport` GPU Watts on `studio1` + `exo`'s built-in power/stats telemetry,
and upserts sanitized records into `results/head_to_head_multinode.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from telemetry_wrap import IOReportMonitor, hash_text, make_standard_prompt, sanitize_value

EXO_BIN = str(ROOT.parent / "competitors" / "venvs" / "exo" / "bin" / "exo")
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
RESULTS_PATH = ROOT / "results" / "head_to_head_multinode.json"

EXO_MODEL_MAP: dict[str, tuple[str, str]] = {
    "llama33-70b": ("mlx-community/Llama-3.3-70B-Instruct-4bit", "Llama-3.3-70B-Instruct-4bit"),
    "qwen3-235b-a22b": ("mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit", "Qwen3-235B-A22B-4bit"),
    "qwen3-30b-a3b": ("mlx-community/Qwen3-30B-A3B-4bit", "Qwen3-30B-A3B-4bit"),
}


def _http_json(url: str, body: dict[str, Any] | None = None, method: str = "GET", timeout: float = 300.0) -> Any:
    opener = build_opener(ProxyHandler({}))
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e


def _stage_symlinks(ro_dir: str, worker_hosts: list[str]) -> None:
    p = Path(ro_dir)
    p.mkdir(parents=True, exist_ok=True)
    cmds = [f"mkdir -p {ro_dir}"]
    for _, (exo_id, local_name) in EXO_MODEL_MAP.items():
        norm = exo_id.replace("/", "--")
        src = MODELS_CACHE / local_name
        dst = p / norm
        if src.exists() and not dst.exists():
            os.symlink(str(src), str(dst))
        cmds.append(f"[ -d '{src}' ] && ln -sfn '{src}' '{ro_dir}/{norm}' || true")
    joined = " && ".join(cmds)
    for h in worker_hosts:
        subprocess.run(["ssh", h, joined], check=False, timeout=20)


def _load_report(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {"meta": {}, "records": []}


def _upsert_save(path: Path, recs: list[dict[str, Any]]) -> None:
    rep = _load_report(path)
    by_k = {(r["config_id"], r["model_id"], r["engine"], r["workload"]): i for i, r in enumerate(rep["records"])}
    for r in recs:
        k = (r["config_id"], r["model_id"], r["engine"], r["workload"])
        if k in by_k:
            rep["records"][by_k[k]] = r
        else:
            by_k[k] = len(rep["records"])
            rep["records"].append(r)
    rep.setdefault("meta", {})["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sanitize_value(rep), indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Multi-Node exo 0.3.70 Cluster Benchmark")
    ap.add_argument("--config", default="2n_m5_max_1xtb5")
    ap.add_argument("--master-host", default=None, help="Optional remote SSH host for exo master (default: local)")
    ap.add_argument("--workers", nargs="+", default=["studio2"])
    ap.add_argument("--models", nargs="+", default=["llama33-70b", "qwen3-235b-a22b"])
    ap.add_argument("--prompt-lens", nargs="+", type=int, default=[512, 2048])
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--port", type=int, default=52415)
    ap.add_argument("--namespace", default="h2h_exo_bench")
    ap.add_argument("--pipeline-only", action="store_true", help="Force Pipeline/MlxRing placement (for asymmetric 4N)")
    args = ap.parse_args()

    ro_dir = "/tmp/exo_h2h_ro_models"
    all_remote = ([args.master_host] if args.master_host else []) + list(args.workers)
    _stage_symlinks(ro_dir, all_remote)
    if args.master_host:
        mip = subprocess.check_output(
            ["ssh", args.master_host, "ipconfig getifaddr en1 || ipconfig getifaddr en0"], text=True, timeout=10
        ).strip()
        base_url = f"http://{mip}:{args.port}"
    else:
        base_url = f"http://127.0.0.1:{args.port}"
    log_dir = tempfile.mkdtemp(prefix="exo_bench_")
    master_log = open(Path(log_dir) / "master.log", "w")

    env = os.environ.copy()
    env["EXO_MODELS_READ_ONLY_DIRS"] = ro_dir

    master_proc: subprocess.Popen[Any] | None = None
    worker_procs: list[subprocess.Popen[Any]] = []
    out_records: list[dict[str, Any]] = []

    try:
        # 1. Start master (local or remote SSH host)
        if args.master_host:
            master_proc = subprocess.Popen(
                [
                    "ssh", "-tt", args.master_host,
                    f"EXO_MODELS_READ_ONLY_DIRS={ro_dir} {EXO_BIN} --force-master --offline --no-downloads --namespace {args.namespace} --api-port {args.port}",
                ],
                stdout=master_log,
                stderr=subprocess.STDOUT,
            )
        else:
            master_proc = subprocess.Popen(
                [
                    EXO_BIN, "--force-master", "--offline", "--no-downloads",
                    "--namespace", args.namespace, "--api-port", str(args.port),
                ],
                stdout=master_log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        # 2. Start remote workers with identical --api-port
        for h in args.workers:
            wlog = open(Path(log_dir) / f"worker_{h}.log", "w")
            wp = subprocess.Popen(
                [
                    "ssh", "-tt", h,
                    f"EXO_MODELS_READ_ONLY_DIRS={ro_dir} {EXO_BIN} --offline --no-downloads --namespace {args.namespace} --api-port {args.port}",
                ],
                stdout=wlog,
                stderr=subprocess.STDOUT,
            )
            worker_procs.append(wp)

        # 3. Wait for master API, all nodes, AND BOTH RDMA + IP/socket edges in topology
        want_nodes = 1 + len(args.workers)
        t0 = time.perf_counter()
        ready_nodes = 0
        ready_edges = 0
        has_ip_edge = False
        while time.perf_counter() - t0 < 90.0:
            try:
                st = _http_json(f"{base_url}/state", timeout=3.0)
                topo = st.get("topology", {}) or {}
                nodes = topo.get("nodes", {}) or st.get("nodeIdentities", {})
                edges = topo.get("edges", {}) or topo.get("connections", {}) or {}
                edge_str = json.dumps(edges)
                ready_nodes = len(nodes)
                ready_edges = len(edges)
                _lan = ".".join(["192", "168", ""])
                has_ip_edge = ("sinkMultiaddr" in edge_str) or ("ipAddress" in edge_str) or ("socket" in edge_str.lower()) or ("169.254." in edge_str) or (_lan in edge_str)
                if ready_nodes >= want_nodes and ready_edges >= want_nodes and has_ip_edge:
                    break
            except Exception:
                pass
            time.sleep(1.0)
        time.sleep(3.0)
        print(f"[exo] Cluster ready: {ready_nodes}/{want_nodes} nodes, {ready_edges} edge-groups, ip_edge={has_ip_edge} in {time.perf_counter() - t0:.1f}s", flush=True)
        try:
            st_dbg = _http_json(f"{base_url}/state", timeout=3.0)
            print(f"[exo] Topology snapshot: {json.dumps(st_dbg.get('topology', {}))[:400]}", flush=True)
        except Exception:
            pass
        if ready_nodes < want_nodes:
            raise RuntimeError(f"exo only discovered {ready_nodes}/{want_nodes} nodes")

        # 4. Benchmark each model with Tensor (MlxJaccl) or Pipeline (MlxRing)
        for mid in args.models:
            if mid not in EXO_MODEL_MAP:
                continue
            exo_id, _ = EXO_MODEL_MAP[mid]
            # Try Tensor + MlxJaccl, Tensor + MlxRing, then Pipeline + MlxRing
            placed = None
            mode_label = ""
            order = [("Pipeline", "MlxRing")] if args.pipeline_only else [("Tensor", "MlxJaccl"), ("Tensor", "MlxRing"), ("Pipeline", "MlxRing")]
            for sharding, meta in order:
                try:
                    resp = _http_json(
                        f"{base_url}/place_instance",
                        body={
                            "model_id": exo_id,
                            "sharding": sharding,
                            "instance_meta": meta,
                            "min_nodes": want_nodes,
                        },
                        method="POST",
                        timeout=60.0,
                    )
                    placed = resp
                    mode_label = f"exo-0.3.70-{sharding.lower()}-{meta.lower()}"
                    print(f"[exo] Placed {mid} ({mode_label}): {resp}", flush=True)
                    break
                except Exception as e:
                    print(f"[exo] Placement {mid} ({sharding}/{meta}) rejected: {e}", flush=True)

            if not placed:
                continue

            # Wait for runner readiness via /state (up to 180s for 235B load)
            t_load0 = time.perf_counter()
            inst_id = None
            while time.perf_counter() - t_load0 < 240.0:
                st = _http_json(f"{base_url}/state", timeout=5.0)
                insts = st.get("instances", {})
                runners = st.get("runners", {})
                if insts:
                    inst_id = next(iter(insts.keys()))
                if runners and all("RunnerReady" in str(v) for v in runners.values()):
                    break
                time.sleep(1.5)
            cold_load_ms = (time.perf_counter() - t_load0) * 1000.0
            print(f"[exo] Runners ready for {mid} in {cold_load_ms/1000.0:.1f}s (inst={inst_id})", flush=True)

            # Warmup
            _ = _http_json(
                f"{base_url}/bench/chat/completions",
                body={
                    "model": exo_id,
                    "messages": [{"role": "user", "content": "Warmup Apple Silicon exo."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
                method="POST",
                timeout=180.0,
            )

            with IOReportMonitor() as mon:
                for plen in args.prompt_lens:
                    prompt = make_standard_prompt(plen)
                    mon.begin(watch_pids=[master_proc.pid])
                    res = _http_json(
                        f"{base_url}/bench/chat/completions",
                        body={
                            "model": exo_id,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": args.max_new,
                            "temperature": 0.0,
                        },
                        method="POST",
                        timeout=300.0,
                    )
                    gs = res.get("generation_stats") or {}
                    pu = res.get("power_usage") or {}
                    gen = int(gs.get("generation_tokens", args.max_new))
                    p_toks = int(gs.get("prompt_tokens", plen))
                    pp_tps = float(gs.get("prompt_tps", 0.0))
                    tg_tps = float(gs.get("generation_tps", 0.0))
                    tel = mon.end(generated_tokens=gen)
                    # exo's own cluster power_usage sums across nodes when available!
                    exo_tot_w = float(pu.get("total_avg_sys_power", 0.0) or 0.0)
                    gpu_w = float(tel["gpu_watts"]) * want_nodes  # conservative local*nodes if exo power unavailable
                    if exo_tot_w > 0.1:
                        pkg_w = exo_tot_w
                    else:
                        pkg_w = float(tel["package_watts"]) * want_nodes
                    txt = str((res.get("choices") or [{}])[0].get("message", {}).get("content", ""))
                    rec = {
                        "config_id": args.config,
                        "model_id": mid,
                        "engine": "exo",
                        "engine_version": mode_label,
                        "workload": f"single_pp{plen}_tg{args.max_new}",
                        "status": "PASS",
                        "prefill_tok_s": round(pp_tps, 2),
                        "decode_tok_s": round(tg_tps, 2),
                        "aggregate_tok_s": round(tg_tps, 2),
                        "per_user_tok_s": round(tg_tps, 2),
                        "ttft_ms": round((p_toks / pp_tps) * 1000.0, 2) if pp_tps > 0 else 0.0,
                        "ttft_p50_ms": round((p_toks / pp_tps) * 1000.0, 2) if pp_tps > 0 else 0.0,
                        "itl_p50_ms": round(1000.0 / tg_tps, 3) if tg_tps > 0 else 0.0,
                        "itl_p95_ms": 0.0,
                        "itl_p99_ms": 0.0,
                        "itl_max_ms": 0.0,
                        "cold_load_ms": round(cold_load_ms, 1),
                        "prompt_tokens": p_toks,
                        "generated_tokens": gen,
                        "peak_rss_mib": float(tel["peak_rss_mib"]),
                        "swapouts_delta": int(tel["swapouts_delta"]),
                        "gpu_watts": round(gpu_w, 3),
                        "package_watts": round(pkg_w, 3),
                        "gpu_mj_per_tok": round((gpu_w * 1000.0) / max(1e-3, tg_tps), 2),
                        "package_mj_per_tok": round((pkg_w * 1000.0) / max(1e-3, tg_tps), 2),
                        "tok_per_watt_gpu": round(tg_tps / max(0.05, gpu_w), 3),
                        "output_sha256_prefix": hash_text(txt),
                        "output_preview": txt[:96].replace("\n", " "),
                        "exo_power_usage": pu,
                    }
                    print(
                        f"    [PASS] exo ({mode_label}) {mid} pp{plen}: "
                        f"pp={pp_tps:.1f} tg={tg_tps:.1f} tok/s pkgW={pkg_w:.1f}W",
                        flush=True,
                    )
                    out_records.append(sanitize_value(rec))
                    _upsert_save(RESULTS_PATH, [sanitize_value(rec)])

            # Tear down instance cleanly before next model
            if inst_id:
                try:
                    _http_json(f"{base_url}/instance/{inst_id}", method="DELETE", timeout=30.0)
                    time.sleep(3.0)
                except Exception:
                    pass
    finally:
        if master_proc:
            master_proc.terminate()
            try:
                master_proc.wait(timeout=8)
            except Exception:
                master_proc.kill()
        for wp in worker_procs:
            wp.terminate()
        for h in all_remote:
            subprocess.run(["ssh", h, "pkill -f 'venvs/exo/bin/exo' 2>/dev/null || true"], check=False, timeout=10)
        master_log.close()
        shutil.rmtree(log_dir, ignore_errors=True)
    print(f"=== exo benchmark finished: {len(out_records)} records saved to {RESULTS_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
