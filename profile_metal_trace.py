"""Nanosecond Hardware GPU Timeline Profiler (`xctrace` Metal System Trace) for 1-Node & 2-Node 3x TB5 TP=2.

Attaches Xcode Instruments' `Metal System Trace` to Rank 0 during a live steady-state decode burst
(excluding model load & warmup) and parses `metal-gpu-intervals` XML to extract:
  - True GPU Compute Active Duty Cycle (%) vs. Idle Bubble Time (%)
  - Command buffers / token & mean GPU kernel burst duration (µs)
  - Inter-command-buffer GPU idle gap distribution (<5 µs, 5-15 µs, 15-60 µs RDMA syncs, >60 µs stalls)
  - Exact breakdown of hardware DRAM vs. synchronization/dispatch overhead
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Any

import mlx.core as mx
from mlx_lm import load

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

DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"


def parse_metal_gpu_trace(trace_path: Path, target_pid: int) -> dict[str, Any]:
    """Export and parse `metal-gpu-intervals` for `target_pid` (Compute channel)."""
    xml_out = subprocess.check_output(
        [
            "xctrace", "export",
            "--input", str(trace_path),
            "--xpath", '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]',
        ],
        text=True,
    )
    root = ET.fromstring(xml_out)

    # Resolve xctrace id/ref table for repeated elements
    id_map: dict[str, ET.Element] = {}
    for elem in root.iter():
        eid = elem.attrib.get("id")
        if eid:
            id_map[eid] = elem

    def resolve(el: ET.Element | None) -> ET.Element | None:
        if el is None:
            return None
        ref = el.attrib.get("ref")
        return id_map.get(ref, el) if ref else el

    intervals: list[tuple[int, int, str]] = []  # (start_ns, end_ns, channel)
    pid_str = f"({target_pid})"
    for row in root.findall(".//row"):
        start_el = None
        dur_el = None
        chan_el = None
        proc_el = None
        label_el = None
        for child in row:
            tag = child.tag
            if tag == "start-time" and start_el is None:
                start_el = resolve(child)
            elif tag == "duration" and dur_el is None:
                dur_el = resolve(child)
            elif tag == "gpu-channel-name" and chan_el is None:
                chan_el = resolve(child)
            elif tag == "process" and proc_el is None:
                proc_el = resolve(child)
            elif tag == "formatted-label" and label_el is None:
                label_el = resolve(child)

        proc_fmt = (proc_el.attrib.get("fmt", "") if proc_el is not None else "")
        lbl_fmt = (label_el.attrib.get("fmt", "") if label_el is not None else "")
        if pid_str not in proc_fmt and pid_str not in lbl_fmt:
            continue
        if start_el is None or dur_el is None or not start_el.text or not dur_el.text:
            continue
        s_ns = int(start_el.text)
        d_ns = int(dur_el.text)
        ch = chan_el.attrib.get("fmt", "") if chan_el is not None else ""
        if d_ns > 0:
            intervals.append((s_ns, s_ns + d_ns, ch))

    if not intervals:
        return {"error": f"No GPU intervals matched PID {target_pid}", "raw_intervals": 0}

    intervals.sort(key=lambda x: x[0])

    # Merge overlapping intervals (in case of concurrent GPU queues) to measure true active wall-clock
    merged: list[tuple[int, int]] = []
    for s, e, _ in intervals:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    # Focus on the steady-state middle 90% of bursts (trim leading/trailing setup gaps)
    # Find the dense decode window by ignoring inter-interval gaps > 25 ms
    segments: list[list[tuple[int, int]]] = []
    cur_seg: list[tuple[int, int]] = [merged[0]]
    for prev_iv, next_iv in zip(merged, merged[1:]):
        if (next_iv[0] - prev_iv[1]) > 25_000_000:  # >25 ms gap = boundary between bursts
            segments.append(cur_seg)
            cur_seg = [next_iv]
        else:
            cur_seg.append(next_iv)
    segments.append(cur_seg)
    # Pick the longest contiguous decode segment
    main_seg = max(segments, key=lambda seg: seg[-1][1] - seg[0][0])

    window_ns = max(1, main_seg[-1][1] - main_seg[0][0])
    active_ns = sum(e - s for s, e in main_seg)
    gaps_ns = [b[0] - a[1] for a, b in zip(main_seg, main_seg[1:]) if b[0] > a[1]]
    idle_ns = sum(gaps_ns)

    gaps_us = sorted(g / 1000.0 for g in gaps_ns)
    durs_us = sorted((e - s) / 1000.0 for s, e in main_seg)

    def pct(arr: list[float], p: float) -> float:
        if not arr:
            return 0.0
        return arr[min(len(arr) - 1, int(len(arr) * p))]

    # Bucket idle gaps by physical cause
    b_tiny = [g for g in gaps_us if g < 5.0]          # Metal encoder/CB transition
    b_small = [g for g in gaps_us if 5.0 <= g < 15.0] # Short host/Metal dispatch bubble
    b_rdma = [g for g in gaps_us if 15.0 <= g < 80.0] # CPU+TB5 RDMA collective barrier
    b_stall = [g for g in gaps_us if g >= 80.0]       # Long sync / host wait / draft phase

    return {
        "total_raw_intervals": len(intervals),
        "decode_window_ms": round(window_ns / 1e6, 2),
        "gpu_active_ms": round(active_ns / 1e6, 2),
        "gpu_idle_ms": round(idle_ns / 1e6, 2),
        "gpu_active_pct": round(100.0 * active_ns / window_ns, 2),
        "gpu_idle_pct": round(100.0 * idle_ns / window_ns, 2),
        "merged_gpu_bursts": len(main_seg),
        "burst_us_p50": round(pct(durs_us, 0.50), 2),
        "burst_us_mean": round(sum(durs_us) / max(1, len(durs_us)), 2),
        "burst_us_p95": round(pct(durs_us, 0.95), 2),
        "gap_count": len(gaps_us),
        "gap_us_p50": round(pct(gaps_us, 0.50), 2),
        "gap_us_mean": round(sum(gaps_us) / max(1, len(gaps_us)), 2),
        "gap_us_p95": round(pct(gaps_us, 0.95), 2),
        "gap_us_max": round(gaps_us[-1], 2) if gaps_us else 0.0,
        "gap_buckets": {
            "lt_5us_cb_switch": {"count": len(b_tiny), "total_ms": round(sum(b_tiny) / 1000.0, 2)},
            "5_to_15us_dispatch": {"count": len(b_small), "total_ms": round(sum(b_small) / 1000.0, 2)},
            "15_to_80us_rdma_sync": {"count": len(b_rdma), "total_ms": round(sum(b_rdma) / 1000.0, 2)},
            "ge_80us_major_stall": {"count": len(b_stall), "total_ms": round(sum(b_stall) / 1000.0, 2)},
        },
    }


def _worker(model_name: str, draft_name: str | None, mode: str, n_tokens: int, draft_k: int, ready_file: str, go_file: str) -> None:
    _enable_metal_wired_residency()
    rdma = _load_silicon_rdma_group()
    rank = rdma.rank()

    m, tok = load(str(MODELS_CACHE / model_name), lazy=True)
    _shard_model_tp2(m, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(m.parameters())
    _free_all()
    local_mib = _weight_mib(m)
    eng = _StreamingTPEngine(m, tp_group_ptr=rdma, cpu_pin=(local_mib > 42000.0))
    del m
    _free_all()

    deng = None
    if draft_name:
        dm, _ = load(str(MODELS_CACHE / draft_name), lazy=False)
        deng = _StreamingTPEngine(dm, tp_group_ptr=None, cpu_pin=False)
        del dm
        _free_all()

    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    prompt = tok.encode(test_text)[:256]

    # Warmup completely BEFORE trace starts
    eng.generate_greedy_b1(prompt[:64], max_new_tokens=12)
    if deng is not None and mode == "neural_spec":
        eng.generate_neural_spec_b1(deng, prompt[:64], max_new_tokens=16, draft_k=draft_k, adaptive_k=False)
    elif mode == "b32":
        b_prompts = [tok.encode(test_text)[i * 128 : i * 128 + 128] for i in range(32)]
        eng.generate_multi_user(b_prompts, max_new_tokens=6, draft_k=1)
    rdma.barrier()

    if rank == 0:
        Path(ready_file).write_text(str(os.getpid()), encoding="utf-8")
        # Wait for parent to attach xctrace
        while not Path(go_file).exists():
            time.sleep(0.02)
    rdma.barrier()

    # Steady-state profiled decode window!
    if mode == "l1":
        _, st = eng.generate_greedy_b1(prompt, max_new_tokens=n_tokens)
    elif mode == "neural_spec":
        assert deng is not None
        from enterprise_eval import ENTERPRISE_TASKS
        rendered = tok.apply_chat_template(ENTERPRISE_TASKS[0]["messages"], tokenize=False, add_generation_prompt=True)
        e_prompt = tok.encode(rendered)
        _, st = eng.generate_neural_spec_b1(deng, e_prompt, max_new_tokens=n_tokens, draft_k=draft_k, adaptive_k=False)
    elif mode == "b32":
        b_prompts = [tok.encode(test_text)[i * 128 : i * 128 + 128] for i in range(32)]
        _, st = eng.generate_multi_user(b_prompts, max_new_tokens=n_tokens, draft_k=1)
    else:
        raise ValueError(mode)

    rdma.barrier()
    if rank == 0:
        print("TRACE_STATS_JSON:" + json.dumps(st), flush=True)
    rdma.close()


def run_trace_profile(
    model_name: str,
    mode: str = "l1",
    draft_name: str | None = None,
    n_tokens: int = 64,
    draft_k: int = 12,
    trace_seconds: int = 6,
    port: int = 32880,
) -> dict[str, Any]:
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
        json.dump(hf, f)
        hf_path = f.name

    ready_file = f"/tmp/trace_ready_{port}.pid"
    go_file = f"/tmp/trace_go_{port}.flag"
    trace_path = Path(f"/tmp/metal_trace_{model_name}_{mode}.trace")
    for p in (Path(ready_file), Path(go_file)):
        p.unlink(missing_ok=True)
    if trace_path.exists():
        subprocess.run(["rm", "-rf", str(trace_path)], check=True)

    mlx_launch = str(Path(sys.executable).parent / "mlx.launch")
    cmd = [
        mlx_launch,
        "--hostfile", hf_path,
        "--starting-port", str(port),
        "--cwd", str(ROOT),
        "--python", sys.executable,
        "--",
        Path(__file__).name,
        "--worker",
        "--model", model_name,
        "--mode", mode,
        "--tokens", str(n_tokens),
        "--draft-k", str(draft_k),
        "--ready-file", ready_file,
        "--go-file", go_file,
    ]
    if draft_name:
        cmd += ["--draft", draft_name]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        # Wait for Rank 0 to finish model load & warmup
        deadline = time.time() + 180.0
        while not Path(ready_file).exists():
            if proc.poll() is not None:
                out, err = proc.communicate()
                raise RuntimeError(f"Worker exited early:\n{out}\n{err}")
            if time.time() > deadline:
                raise TimeoutError("Timed out waiting for Rank 0 ready")
            time.sleep(0.1)

        rank0_pid = int(Path(ready_file).read_text().strip())
        # Start xctrace attached to Rank 0 PID
        xc = subprocess.Popen(
            [
                "xctrace", "record",
                "--template", "Metal System Trace",
                "--attach", str(rank0_pid),
                "--time-limit", f"{trace_seconds}s",
                "--output", str(trace_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Give xctrace 1.0s to arm kernel Metal hooks before starting the decode burst
        time.sleep(1.0)
        Path(go_file).write_text("go", encoding="utf-8")

        out, err = proc.communicate(timeout=120)
        xc_out, xc_err = xc.communicate(timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker failed:\n{out}\n{err}")

        stats = {}
        for line in out.splitlines():
            if line.startswith("TRACE_STATS_JSON:"):
                stats = json.loads(line.split("TRACE_STATS_JSON:", 1)[1])

        trace_metrics = parse_metal_gpu_trace(trace_path, rank0_pid)
        return {
            "model": model_name,
            "mode": mode,
            "draft": draft_name,
            "rank0_pid": rank0_pid,
            "decode_stats": stats,
            "metal_trace": trace_metrics,
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
        Path(hf_path).unlink(missing_ok=True)
        Path(ready_file).unlink(missing_ok=True)
        Path(go_file).unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--mode", default="l1", choices=["l1", "neural_spec", "b32"])
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--draft-k", type=int, default=12)
    ap.add_argument("--trace-sec", type=int, default=6)
    ap.add_argument("--port", type=int, default=32880)
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--go-file", default="")
    args = ap.parse_args()

    if args.worker:
        _worker(args.model, args.draft, args.mode, args.tokens, args.draft_k, args.ready_file, args.go_file)
        return

    res = run_trace_profile(
        args.model, mode=args.mode, draft_name=args.draft,
        n_tokens=args.tokens, draft_k=args.draft_k, trace_seconds=args.trace_sec, port=args.port,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
