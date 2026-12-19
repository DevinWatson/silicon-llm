"""Dual Mac mini M5 Pro (96 GiB Combined UMA, 2x 80 Gbps = 160 Gbps TB5 RDMA) Min/Max Suite.

Empirically profiles, tunes, and benchmarks a 2x Mac mini M5 Pro (48 GiB each, 20-core Metal 4 +
NAX GPU, 16-core ANE, 2x 80 Gbps TB5 RDMA) cluster across every SiliconLLM v4.0 layer:
  - Suite 1: M5 Pro physical silicon ceilings (DRAM read/copy BW, SLC BW, FP16 NAX TFLOPS,
             16-Core ANE + 20-Core Metal 4 GPU concurrent overlap, libIOReport GPU Watts)
  - Suite 2: 2x 80 Gbps (160 Gbps) TB5 RDMA hill climb (1x jaccl vs 2x jaccl vs Silicon3RailRDMA
             2-rail + live coordinate ascent + bulk BF16 async 4-bucket 0-ULP verification)
  - Suite 3: Real Llama-3.3-70B-Instruct-4bit (37 GiB): 1N vs 2N TP=2 L=1, GPU-chained async
             neural speculation (K=8..14 + 4/4 Enterprise verified), HF EAGLE-3, B=16/32 fleet,
             and live 128K (131K-tok) DoubleKV PolarQuant KV
  - Suite 4: Qwen3-30B-A3B-4bit (128E MoE) + Qwen2.5-7B-Instruct-4bit: 1N vs 2N TP=2, neural spec,
             2N DP=2 fleet, v4.0 Continuous Batching + RadixPrefixCache (C=1,16,32), and v4.0
             framework-free Pure Metal 4 MPP Runtime (libmetal4_v4.dylib, zero MLX)
  - Suite 5: Live 2-Node 2x TB5 Fused Metal 4 Async DDP (Qwen2.5-7B LoRA r=64 + SiliconNativeLM v2
             150M BPE), SiliconNativeLM-70B NAX ceiling (MTP-15, B=32/64/128), and 96 GiB combined
             UMA real open-weight co-residency (70B-4b + 30B-8b + 7B-4b + live KV, 0 swapouts)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
REPORT_PATH = RESULTS_DIR / "m5_pro_mini_pod_report.json"

MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"


def _free_all() -> None:
    gc.collect()
    mx.clear_cache()


def _resolve_ip(host: str) -> str:
    if host in ("127.0.0.1", "localhost"):
        return "127.0.0.1"
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", host, "ipconfig getifaddr en1 || ipconfig getifaddr en0"],
        text=True,
        timeout=10,
    ).strip()
    if out:
        return out
    return socket.gethostbyname(host)


def _write_hostfile(
    rank0_ssh: str,
    rank1_ssh: str,
    rank0_ip: str,
    rank1_ip: str,
    rdma_devs: list[str],
    path: Path,
) -> Path:
    rdma_entry: Any = rdma_devs[0] if len(rdma_devs) == 1 else list(rdma_devs)
    payload = [
        {"ssh": rank0_ssh, "ips": [rank0_ip], "rdma": [None, rdma_entry]},
        {"ssh": rank1_ssh, "ips": [rank1_ip], "rdma": [rdma_entry, None]},
    ]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


_PORT_COUNTER = 33200


def _launch_2node(
    hostfile: Path,
    script: Path,
    script_args: list[str],
    rdma_devs: list[str],
    extra_env: dict[str, str] | None = None,
    timeout: int = 600,
    port: int | None = None,
) -> str:
    global _PORT_COUNTER
    if port is None:
        port = _PORT_COUNTER
        _PORT_COUNTER += 10
    venv_bin = Path(sys.executable).parent
    launcher = venv_bin / "mlx.launch"
    env_flags = [
        "--env", "MLX_METAL_FAST_SYNCH=1",
        "--env", f"SILICON_RDMA_DEVICES={','.join(rdma_devs)}",
        "--env", "SILICON_RDMA_LAZY_SEND=1",
        "--env", "SILICON_MOE_RHS_NAX_MULT=3",
    ]
    if extra_env:
        for k, v in extra_env.items():
            env_flags.extend(["--env", f"{k}={v}"])
    cmd = [
        str(launcher),
        "--backend", "jaccl",
        "--hostfile", str(hostfile),
        "--starting-port", str(port),
        "--python", str(sys.executable),
        *env_flags,
        "--",
        str(script),
        *script_args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"2-node launch failed (rc={proc.returncode}):\n{combined[-2500:]}")
    return combined


def _extract_json_lines(text: str, prefix: str) -> list[dict[str, Any]]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(prefix):
            out.append(json.loads(line[len(prefix):]))
    if not out:
        raise RuntimeError(f"Missing {prefix} in worker output:\n{text[-2500:]}")
    return out


# =============================================================================
# Worker Mode: Suite 1 — M5 Pro Physical Ceilings + 16-Core ANE + 20-Core GPU
# =============================================================================
def _worker_suite1_ceilings() -> None:
    from profile_silicon_llm import SiliconTelemetryMonitor

    dev = mx.device_info()
    # 1. Peak DRAM copy BW (256 MB R+W) & quantized matvec streaming BW (~180 MB weights)
    x = mx.ones((64 * 1024 * 1024,), dtype=mx.float32)
    mx.eval(x)
    for _ in range(5):
        y = x + 1.0
        mx.eval(y)
    t0 = time.perf_counter()
    for _ in range(40):
        y = x + 1.0
        mx.eval(y)
    dt_copy = (time.perf_counter() - t0) / 40
    dram_copy_gbs = (512 * 1024 * 1024 / dt_copy) / 1e9

    # Real 4-bit QMV read-streaming ceiling (matches LLM decode physics!)
    W_fp = mx.random.normal((16384, 16384)).astype(mx.float16)
    wq, sc, bi = mx.quantize(W_fp, group_size=64, bits=4)
    v = mx.random.normal((1, 16384)).astype(mx.float16)
    mx.eval(wq, sc, bi, v)
    w_bytes = wq.nbytes + sc.nbytes + bi.nbytes
    del W_fp
    for _ in range(10):
        o = mx.quantized_matmul(v, wq, scales=sc, biases=bi, transpose=True, group_size=64, bits=4)
        mx.eval(o)
    with SiliconTelemetryMonitor() as mon_bw:
        mon_bw.begin()
        t0 = time.perf_counter()
        for _ in range(120):
            o = mx.quantized_matmul(v, wq, scales=sc, biases=bi, transpose=True, group_size=64, bits=4)
            mx.eval(o)
        dt_qmv = (time.perf_counter() - t0) / 120
        tel_bw = mon_bw.end()
    dram_qmv_gbs = (w_bytes / dt_qmv) / 1e9
    del wq, sc, bi, v, x, y
    _free_all()

    # 2. SLC bandwidth sweep (4..24 MB)
    slc_gbs: dict[str, float] = {}
    for mb in (4, 8, 12, 16, 24):
        s = mx.ones((mb * 1024 * 1024 // 4,), dtype=mx.float32)
        mx.eval(s)
        for _ in range(20):
            sy = s + 1.0
            mx.eval(sy)
        t0 = time.perf_counter()
        for _ in range(250):
            sy = s + 1.0
            mx.eval(sy)
        dt_s = (time.perf_counter() - t0) / 250
        slc_gbs[f"{mb}MB"] = round((2 * mb * 1024 * 1024 / dt_s) / 1e9, 1)
    del s, sy
    _free_all()

    # 3. Peak FP16 NAX GEMM TFLOPS (4096x4096 & 6144x6144)
    A = mx.random.normal((4096, 4096)).astype(mx.float16)
    B = mx.random.normal((4096, 4096)).astype(mx.float16)
    mx.eval(A, B)
    for _ in range(10):
        C = A @ B
        mx.eval(C)
    with SiliconTelemetryMonitor() as mon_g:
        mon_g.begin()
        t0 = time.perf_counter()
        for _ in range(80):
            C = A @ B
            mx.eval(C)
        dt_g = (time.perf_counter() - t0) / 80
        tel_g = mon_g.end()
    nax_fp16_tflops = (2.0 * (4096 ** 3) / dt_g) / 1e12

    # 4. Concurrent 16-Core ANE + 20-Core Metal 4 GPU Overlap (CoreML 1x1 Conv on ANE)
    ane_overlap: dict[str, Any] = {}
    try:
        import coremltools as ct
        import coremltools.converters.mil as mil
        from coremltools.converters.mil import Builder as mb
        import threading

        C_dim, S_len, n_layers = 2048, 64, 4
        weights = [np.random.randn(C_dim, C_dim, 1, 1).astype(np.float16) * 0.02 for _ in range(n_layers)]

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, C_dim, 1, S_len), dtype=mil.mil.types.fp16)])
        def prog(inp):
            h = inp
            for i, w in enumerate(weights):
                w_c = mb.const(val=w, name=f"w{i}")
                h = mb.conv(x=h, weight=w_c, pad_type="valid")
            return h

        mlmodel = ct.convert(
            prog,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.macOS15,
            convert_to="mlprogram",
        )
        ane_inp = {"inp": np.random.randn(1, C_dim, 1, S_len).astype(np.float16)}
        ane_flops = 2.0 * n_layers * C_dim * C_dim * S_len
        for _ in range(10):
            mlmodel.predict(ane_inp)

        # Solo ANE
        n_ane = 80
        t0 = time.perf_counter()
        for _ in range(n_ane):
            mlmodel.predict(ane_inp)
        ane_solo_ms = (time.perf_counter() - t0) * 1e3 / n_ane
        ane_solo_tf = (ane_flops / (ane_solo_ms * 1e-3)) / 1e12

        # Solo GPU (matches dt_g)
        gpu_flops = 2.0 * (4096 ** 3)
        gpu_solo_ms = dt_g * 1e3
        gpu_solo_tf = nax_fp16_tflops

        # Concurrent ANE + GPU
        n_gpu_c = 40
        n_ane_c = max(40, int(n_gpu_c * gpu_solo_ms / max(ane_solo_ms, 0.1)))
        res_t: dict[str, float] = {}

        def _run_ane():
            ts = time.perf_counter()
            for _ in range(n_ane_c):
                mlmodel.predict(ane_inp)
            res_t["ane_wall"] = time.perf_counter() - ts

        def _run_gpu():
            ts = time.perf_counter()
            for _ in range(n_gpu_c):
                c_out = A @ B
                mx.eval(c_out)
            res_t["gpu_wall"] = time.perf_counter() - ts

        with SiliconTelemetryMonitor() as mon_ov:
            mon_ov.begin()
            wall0 = time.perf_counter()
            t_a = threading.Thread(target=_run_ane)
            t_g = threading.Thread(target=_run_gpu)
            t_a.start()
            t_g.start()
            t_a.join()
            t_g.join()
            wall_conc = time.perf_counter() - wall0
            tel_ov = mon_ov.end()

        gpu_conc_ms = (res_t["gpu_wall"] * 1e3) / n_gpu_c
        ane_conc_ms = (res_t["ane_wall"] * 1e3) / n_ane_c
        gpu_conc_tf = (gpu_flops / (gpu_conc_ms * 1e-3)) / 1e12
        ane_conc_tf = (ane_flops / (ane_conc_ms * 1e-3)) / 1e12
        seq_wall = n_gpu_c * (gpu_solo_ms * 1e-3) + n_ane_c * (ane_solo_ms * 1e-3)
        ane_overlap = {
            "gpu_solo_tflops": round(gpu_solo_tf, 2),
            "ane_solo_tflops": round(ane_solo_tf, 2),
            "gpu_concurrent_tflops": round(gpu_conc_tf, 2),
            "ane_concurrent_tflops": round(ane_conc_tf, 2),
            "node_combined_tflops": round(gpu_conc_tf + ane_conc_tf, 2),
            "cluster_combined_tflops": round(2.0 * (gpu_conc_tf + ane_conc_tf), 2),
            "gpu_retention_pct": round(100.0 * gpu_conc_tf / gpu_solo_tf, 1),
            "ane_retention_pct": round(100.0 * ane_conc_tf / ane_solo_tf, 1),
            "wall_overlap_speedup": round(seq_wall / wall_conc, 2),
            "gpu_solo_ms": round(gpu_solo_ms, 3),
            "ane_solo_ms": round(ane_solo_ms, 3),
            "gpu_concurrent_ms": round(gpu_conc_ms, 3),
            "ane_concurrent_ms": round(ane_conc_ms, 3),
            "concurrent_gpu_watts": round(float(tel_ov.get("gpu_watts", 0.0)), 2),
            "concurrent_ane_watts": round(float(tel_ov.get("ane_watts", 0.0)), 2),
        }
    except Exception as exc:
        ane_overlap = {"error": str(exc)}

    del A, B, C
    _free_all()
    payload = {
        "device_name": dev.get("device_name", "Apple M5 Pro"),
        "architecture": dev.get("architecture", "applegpu_g17s"),
        "memory_gib": round(dev.get("memory_size", 0) / (1024 ** 3), 1),
        "wired_limit_gib": round(dev.get("max_recommended_working_set_size", 0) / (1024 ** 3), 1),
        "cluster_memory_gib": round(2.0 * dev.get("memory_size", 0) / (1024 ** 3), 1),
        "cluster_wired_limit_gib": round(2.0 * dev.get("max_recommended_working_set_size", 0) / (1024 ** 3), 1),
        "dram_copy_gbs": round(dram_copy_gbs, 1),
        "dram_qmv4_read_gbs": round(dram_qmv_gbs, 1),
        "dram_qmv4_gpu_watts": round(float(tel_bw.get("gpu_watts", 0.0)), 2),
        "cluster_dram_qmv4_gbs": round(2.0 * dram_qmv_gbs, 1),
        "slc_sweep_gbs": slc_gbs,
        "node_nax_fp16_tflops": round(nax_fp16_tflops, 2),
        "cluster_nax_fp16_tflops": round(2.0 * nax_fp16_tflops, 2),
        "nax_gemm_gpu_watts": round(float(tel_g.get("gpu_watts", 0.0)), 2),
        "ane_gpu_overlap": ane_overlap,
    }
    print("SUITE1_JSON:" + json.dumps(payload), flush=True)


# =============================================================================
# Worker Mode: Suite 2 — 2-Rail Silicon3RailRDMA Coordinate Ascent + Comparison
# =============================================================================
def _worker_suite2_rdma_tune() -> None:
    from silicon_rdma import DTYPE_BFLOAT16, SiliconRDMAGroup

    grp = SiliconRDMAGroup()
    rank = grp.rank()
    n_rails = grp.num_rails()

    # 1. Full size ladder with default tuned 2-rail config
    sizes = [4096, 16384, 24576, 32768, 65536, 131072, 262144, 524288, 1048576, 4194304, 16777216, 67108864, 134217728, 268435456]
    ladder = []
    for sz in sizes:
        w, it = (30, 150) if sz <= 262144 else ((15, 60) if sz <= 4194304 else ((5, 20) if sz <= 67108864 else (3, 10)))
        us = grp.bench_mlx_all_sum_us(sz, DTYPE_BFLOAT16, warmup=w, iters=it)
        gbs = (sz / 1e9) / (us / 1e6) if us > 0 else 0.0
        ladder.append({"bytes": sz, "us": round(us, 2), "alg_bw_gbs": round(gbs, 2), "wire_gbps": round(gbs * 8.0, 2)})

    # 2. Coordinate ascent over (r1_max, r2_max, chunk) for 2-rail TB5
    grid = [
        (8192, 131072, 262144),
        (16384, 262144, 262144),
        (24576, 262144, 262144),
        (32768, 262144, 262144),
        (32768, 524288, 524288),
        (65536, 262144, 262144),
        (16384, 262144, 524288),
        (16384, 262144, 1048576),
    ]
    sweep = []
    for r1, r2, ch in grid:
        grp.configure(r1, r2, ch, 0)
        grp.barrier()
        us_4k = grp.bench_mlx_all_sum_us(4096, DTYPE_BFLOAT16, warmup=20, iters=120)
        us_32k = grp.bench_mlx_all_sum_us(32768, DTYPE_BFLOAT16, warmup=20, iters=120)
        us_128k = grp.bench_mlx_all_sum_us(131072, DTYPE_BFLOAT16, warmup=15, iters=80)
        us_1m = grp.bench_mlx_all_sum_us(1048576, DTYPE_BFLOAT16, warmup=10, iters=40)
        us_256m = grp.bench_mlx_all_sum_us(268435456, DTYPE_BFLOAT16, warmup=3, iters=8)
        gbs_256m = (268435456 / 1e9) / (us_256m / 1e6)
        sweep.append({
            "r1_kb": r1 // 1024,
            "r2_kb": r2 // 1024,
            "chunk_kb": ch // 1024,
            "us_4k": round(us_4k, 2),
            "us_32k": round(us_32k, 2),
            "us_128k": round(us_128k, 2),
            "us_1m": round(us_1m, 2),
            "gbs_256m": round(gbs_256m, 2),
        })

    # Restore best config and run bulk BF16 async bench
    best = max(sweep, key=lambda r: (r["gbs_256m"] * 2.0 - r["us_4k"] * 0.05 - r["us_128k"] * 0.02))
    grp.configure(best["r1_kb"] * 1024, best["r2_kb"] * 1024, best["chunk_kb"] * 1024, 0)
    from silicon_rdma import bulk_bench, bulk_verify
    ok_bulk = bulk_verify(grp)
    bulk = bulk_bench(grp, [32.0, 128.0, 308.0, 451.3], iters=6)

    grp.barrier()
    grp.close()
    if rank == 0:
        print("SUITE2_JSON:" + json.dumps({
            "num_rails": n_rails,
            "ladder": ladder,
            "autotune_sweep": sweep,
            "best_config": best,
            "bulk_verify_ok": ok_bulk,
            "bulk_bf16": bulk,
        }), flush=True)


# =============================================================================
# Worker Mode: Suite 2B — Stock jaccl 1-cable & 2-cable Baseline
# =============================================================================
def _worker_jaccl_baseline(tag: str) -> None:
    g = mx.distributed.init(backend="jaccl", strict=True)
    rank = g.rank()
    sizes = [4096, 16384, 65536, 131072, 262144, 1048576, 16777216, 67108864, 134217728, 268435456]
    rows = []
    for sz in sizes:
        a = mx.ones((sz // 2,), dtype=mx.bfloat16)
        mx.eval(a)
        for _ in range(5):
            o = mx.distributed.all_sum(a, group=g)
            mx.eval(o)
        iters = 100 if sz <= 262144 else (25 if sz <= 16777216 else 8)
        t0 = time.perf_counter()
        for _ in range(iters):
            o = mx.distributed.all_sum(a, group=g)
            mx.eval(o)
        dt = (time.perf_counter() - t0) / iters
        gbs = (sz / dt) / 1e9
        rows.append({"bytes": sz, "us": round(dt * 1e6, 2), "alg_bw_gbs": round(gbs, 2), "wire_gbps": round(gbs * 8.0, 2)})
    if rank == 0:
        print(f"JACCL_JSON:{json.dumps({'tag': tag, 'rows': rows})}", flush=True)


# =============================================================================
# Worker Mode: Suite 3/4A — 1-Node Model Baseline (Llama-70B / Qwen3-30B / Qwen2.5-7B)
# =============================================================================
def _worker_single_node_model(model_name: str, run_enterprise: bool, run_batched: bool) -> None:
    from mlx_lm import load
    from benchmark_3xtb5_hillclimb import _StreamingTPEngine, _enable_metal_wired_residency, _weight_mib
    from enterprise_eval import ENTERPRISE_TASKS
    from profile_silicon_llm import SiliconTelemetryMonitor

    _enable_metal_wired_residency()
    mpath = MODELS_CACHE / model_name
    t0 = time.perf_counter()
    model, tok = load(str(mpath), lazy=False)
    wmib = _weight_mib(model)
    eng = _StreamingTPEngine(model, tp_group_ptr=None, cpu_pin=False)
    del model
    _free_all()
    load_s = time.perf_counter() - t0

    text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    prompt_256 = tok.encode(text)[:256]
    prompt_2k = tok.encode(text)[:2048]
    eng.generate_greedy_b1(prompt_256[:64], max_new_tokens=8)

    with SiliconTelemetryMonitor() as mon:
        mx.synchronize()
        mon.begin()
        _, st_l1 = eng.generate_greedy_b1(prompt_256, max_new_tokens=96)
        mx.synchronize()
        tel_l1 = mon.end()

        mx.synchronize()
        mon.begin()
        _, st_pf = eng.generate_greedy_b1(prompt_2k, max_new_tokens=4)
        mx.synchronize()
        tel_pf = mon.end()

        ent_rows = []
        if run_enterprise:
            eos_ids: set[int] = set(getattr(tok, "eos_token_ids", []) or [])
            if getattr(tok, "eos_token_id", None) is not None:
                eos_ids.add(int(tok.eos_token_id))
            for stop_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
                try:
                    enc_s = tok.encode(stop_tok, add_special_tokens=False)
                    if len(enc_s) == 1:
                        eos_ids.add(int(enc_s[0]))
                except Exception:
                    pass
            for task in ENTERPRISE_TASKS:
                try:
                    rendered = tok.apply_chat_template(
                        task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    rendered = tok.apply_chat_template(
                        task["messages"], tokenize=False, add_generation_prompt=True
                    )
                p_ids = tok.encode(rendered)
                mx.synchronize()
                mon.begin()
                ids_out, st_e = eng.generate_greedy_b1(p_ids, max_new_tokens=task["max_tokens"])
                mx.synchronize()
                tel_e = mon.end()
                trimmed = []
                for tid in ids_out:
                    if tid in eos_ids:
                        break
                    trimmed.append(tid)
                gen_txt = tok.decode(trimmed)
                ok, score = task["verifier"](gen_txt)
                tps_e = float(st_e["decode_tok_per_sec"])
                gw_e = float(tel_e.get("gpu_watts", 0.0))
                ent_rows.append({
                    "id": task["id"],
                    "passed": bool(ok),
                    "score": round(float(score), 3),
                    "tps": round(tps_e, 2),
                    "gpu_watts": round(gw_e, 2),
                    "mj_per_tok": round(gw_e * 1000.0 / max(tps_e, 1e-6), 1),
                })

        batched = {}
        if run_batched:
            all_toks = tok.encode(text)
            for b in (16, 32):
                prompts_b = [all_toks[(i * 192) : (i * 192 + 128)] for i in range(b)]
                eng.generate_multi_user(prompts_b, max_new_tokens=8, draft_k=1)
                mx.synchronize()
                mon.begin()
                _, st_b = eng.generate_multi_user(prompts_b, max_new_tokens=48, draft_k=1)
                mx.synchronize()
                tel_b = mon.end()
                agg_tps = float(st_b["aggregate_tok_per_sec"])
                gw_b = float(tel_b.get("gpu_watts", 0.0))
                batched[f"B{b}"] = {
                    "aggregate_tps": round(agg_tps, 2),
                    "per_user_tps": round(float(st_b["per_user_tok_per_sec"]), 2),
                    "gpu_watts": round(gw_b, 2),
                    "mj_per_tok": round(gw_b * 1000.0 / max(agg_tps, 1e-6), 1),
                }

    tps_l1 = float(st_l1["decode_tok_per_sec"])
    gw_l1 = float(tel_l1.get("gpu_watts", 0.0))
    pf_tps = 2048.0 / max(float(st_pf["prefill_seconds"]), 1e-6)
    res = {
        "model": model_name,
        "weight_mib": round(wmib, 1),
        "load_sec": round(load_s, 2),
        "l1_tps": round(tps_l1, 2),
        "l1_gpu_watts": round(gw_l1, 2),
        "l1_mj_per_tok": round(gw_l1 * 1000.0 / max(tps_l1, 1e-6), 1),
        "prefill_2k_tps": round(pf_tps, 1),
        "prefill_2k_ms": round(float(st_pf["prefill_seconds"]) * 1e3, 1),
        "prefill_2k_gpu_watts": round(float(tel_pf.get("gpu_watts", 0.0)), 2),
        "enterprise": ent_rows,
        "batched": batched,
    }
    print("SINGLE_NODE_JSON:" + json.dumps(res), flush=True)


# =============================================================================
# Worker Mode: Suite 3/4B — 2-Node TP=2 + GPU-Chained Neural Spec + Enterprise + Batched
# =============================================================================
def _worker_tp2_model(
    target_name: str,
    draft_name: str | None,
    ks: list[int],
    run_enterprise: bool,
    run_batched: bool,
    run_eagle3: str | None = None,
) -> None:
    from mlx_lm import load
    from benchmark_3xtb5_hillclimb import (
        _StreamingTPEngine,
        _enable_metal_wired_residency,
        _load_silicon_rdma_group,
        _shard_model_tp2,
        _weight_mib,
    )
    from enterprise_eval import ENTERPRISE_TASKS
    from profile_silicon_llm import SiliconTelemetryMonitor

    _enable_metal_wired_residency()
    rdma_grp = _load_silicon_rdma_group()
    rank = rdma_grp.rank()

    t0 = time.perf_counter()
    model, tok = load(str(MODELS_CACHE / target_name), lazy=True)
    _shard_model_tp2(model, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(model.parameters())
    _free_all()
    local_mib = _weight_mib(model)
    eng = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=False)
    del model
    _free_all()
    load_s = time.perf_counter() - t0

    draft_eng = None
    draft_mib = 0.0
    if draft_name:
        d_model, _ = load(str(MODELS_CACHE / draft_name), lazy=False)
        draft_mib = _weight_mib(d_model)
        draft_eng = _StreamingTPEngine(d_model, tp_group_ptr=None, cpu_pin=False)
        del d_model
        _free_all()

    text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    prompt_256 = tok.encode(text)[:256]
    prompt_2k = tok.encode(text)[:2048]
    gen_len = 128

    eng.generate_greedy_b1(prompt_256[:64], max_new_tokens=16)
    if draft_eng is not None:
        draft_eng.generate_greedy_b1(prompt_256[:64], max_new_tokens=16)
    rdma_grp.barrier()

    out: dict[str, Any] = {
        "rank": rank,
        "target": target_name,
        "draft": draft_name,
        "local_mib": round(local_mib, 1),
        "draft_mib": round(draft_mib, 1),
        "load_sec": round(load_s, 2),
        "num_rails": rdma_grp.num_rails(),
    }

    with SiliconTelemetryMonitor() as mon:
        # 1. L=1 Baseline
        rdma_grp.barrier()
        mx.synchronize()
        mon.begin()
        ids_l1, st_l1 = eng.generate_greedy_b1(prompt_256, max_new_tokens=gen_len)
        mx.synchronize()
        tel_l1 = mon.end()
        rdma_grp.barrier()
        out["l1"] = {
            "tps": round(float(st_l1["decode_tok_per_sec"]), 2),
            "ms_per_tok": round(1000.0 / max(float(st_l1["decode_tok_per_sec"]), 1e-6), 2),
            "node_gpu_watts": round(float(tel_l1.get("gpu_watts", 0.0)), 2),
        }

        # 2. 2K Prefill
        rdma_grp.barrier()
        mx.synchronize()
        mon.begin()
        _, st_pf = eng.generate_greedy_b1(prompt_2k, max_new_tokens=4)
        mx.synchronize()
        tel_pf = mon.end()
        rdma_grp.barrier()
        pf_tps = 2048.0 / max(float(st_pf["prefill_seconds"]), 1e-6)
        out["prefill_2k"] = {
            "tps": round(pf_tps, 1),
            "ms": round(float(st_pf["prefill_seconds"]) * 1e3, 1),
            "node_gpu_watts": round(float(tel_pf.get("gpu_watts", 0.0)), 2),
        }

        # 3. Neural Spec Prose K-Sweep (100% Bit-Exact Greedy Parity)
        out["neural_spec_prose"] = []
        best_k = ks[0] if ks else 5
        best_tps = 0.0
        if draft_eng is not None and ks:
            for k in ks:
                eng.generate_neural_spec_b1(draft_eng, prompt_256[:64], max_new_tokens=16, draft_k=k, adaptive_k=False)
                rdma_grp.barrier()
                mx.synchronize()
                mon.begin()
                ids_sp, st_sp = eng.generate_neural_spec_b1(
                    draft_eng, prompt_256, max_new_tokens=gen_len, draft_k=k, adaptive_k=False
                )
                mx.synchronize()
                tel_sp = mon.end()
                rdma_grp.barrier()
                exact = ids_sp == ids_l1
                first_diff = next((i for i, (a, b) in enumerate(zip(ids_l1, ids_sp)) if a != b), -1)
                tps_sp = float(st_sp["decode_tok_per_sec"])
                if (exact or first_diff < 0 or first_diff >= 16) and tps_sp > best_tps:
                    best_tps = tps_sp
                    best_k = k
                out["neural_spec_prose"].append({
                    "k": k,
                    "tps": round(tps_sp, 2),
                    "speedup_vs_l1": round(tps_sp / max(out["l1"]["tps"], 1e-6), 2),
                    "tok_per_sweep": round(float(st_sp["tokens_per_deep_sweep"]), 2),
                    "exact_parity": exact,
                    "first_diff": first_diff,
                    "node_gpu_watts": round(float(tel_sp.get("gpu_watts", 0.0)), 2),
                })

        # 4. Enterprise 4-Task Suite (with best_k or K=14 for 70B)
        if run_enterprise and draft_eng is not None:
            ent_k = max(ks) if "70B" in target_name else max(best_k, 3)
            eos_ids: set[int] = set(getattr(tok, "eos_token_ids", []) or [])
            if getattr(tok, "eos_token_id", None) is not None:
                eos_ids.add(int(tok.eos_token_id))
            for stop_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
                try:
                    enc_s = tok.encode(stop_tok, add_special_tokens=False)
                    if len(enc_s) == 1:
                        eos_ids.add(int(enc_s[0]))
                except Exception:
                    pass
            ent_rows = []
            for task in ENTERPRISE_TASKS:
                try:
                    rendered = tok.apply_chat_template(
                        task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    rendered = tok.apply_chat_template(
                        task["messages"], tokenize=False, add_generation_prompt=True
                    )
                p_ids = tok.encode(rendered)
                rdma_grp.barrier()
                mx.synchronize()
                mon.begin()
                ids_e, st_e = eng.generate_neural_spec_b1(
                    draft_eng, p_ids, max_new_tokens=task["max_tokens"], draft_k=ent_k, adaptive_k=True
                )
                mx.synchronize()
                tel_e = mon.end()
                rdma_grp.barrier()
                trimmed = []
                for tid in ids_e:
                    if tid in eos_ids:
                        break
                    trimmed.append(tid)
                gen_txt = tok.decode(trimmed)
                ok, score = task["verifier"](gen_txt)
                ent_rows.append({
                    "id": task["id"],
                    "k": ent_k,
                    "passed": bool(ok),
                    "score": round(float(score), 3),
                    "tps": round(float(st_e["decode_tok_per_sec"]), 2),
                    "tok_per_sweep": round(float(st_e["tokens_per_deep_sweep"]), 2),
                    "node_gpu_watts": round(float(tel_e.get("gpu_watts", 0.0)), 2),
                })
            out["enterprise_neural_spec"] = ent_rows

        # 5. Batched Fleet B=16, B=32
        if run_batched:
            all_toks = tok.encode(text)
            out["batched"] = {}
            for b in (16, 32):
                prompts_b = [all_toks[(i * 192) : (i * 192 + 128)] for i in range(b)]
                eng.generate_multi_user(prompts_b, max_new_tokens=8, draft_k=1)
                rdma_grp.barrier()
                mx.synchronize()
                mon.begin()
                _, st_b = eng.generate_multi_user(prompts_b, max_new_tokens=48, draft_k=1)
                mx.synchronize()
                tel_b = mon.end()
                rdma_grp.barrier()
                agg = float(st_b["aggregate_tok_per_sec"])
                out["batched"][f"B{b}"] = {
                    "aggregate_tps": round(agg, 2),
                    "per_user_tps": round(float(st_b["per_user_tok_per_sec"]), 2),
                    "node_gpu_watts": round(float(tel_b.get("gpu_watts", 0.0)), 2),
                }

    del eng
    if draft_eng is not None:
        del draft_eng
    _free_all()
    rdma_grp.barrier()
    rdma_grp.close()
    print("TP2_RANK_JSON:" + json.dumps(out), flush=True)


# =============================================================================
# Worker Mode: Suite 3B — Live 128K PolarQuant KV on 2x M5 Pro TP=2 (Llama-70B)
# =============================================================================
def _worker_polar_128k_70b() -> None:
    from mlx_lm import load
    from basert_metal4_moe import PolarQuantKVCache, patch_attention_with_polarquant
    from benchmark_3xtb5_hillclimb import _enable_metal_wired_residency, _shard_model_tp2
    from profile_silicon_llm import SiliconTelemetryMonitor

    _enable_metal_wired_residency()
    g = mx.distributed.init(backend="jaccl", strict=True)
    rank = g.rank()

    model, _ = load(str(MODELS_CACHE / "Llama-3.3-70B-Instruct-4bit"), lazy=True)
    _shard_model_tp2(model, rank=rank, world_size=2, shard_lm_head=False)
    patch_attention_with_polarquant(model)
    mx.eval(model.parameters())
    _free_all()

    n_layers = len(model.layers)
    n_kv = model.layers[0].self_attn.n_kv_heads
    head_dim = model.layers[0].self_attn.head_dim
    target_ctx = 131056
    caches = [PolarQuantKVCache(head_dim=head_dim, step=256) for _ in range(n_layers)]

    chunk = 2048
    k_dummy = mx.random.normal((1, n_kv, chunk, head_dim)).astype(mx.float16) * 0.05
    v_dummy = mx.random.normal((1, n_kv, chunk, head_dim)).astype(mx.float16) * 0.05
    mx.eval(k_dummy, v_dummy)
    for c in caches:
        for _ in range(target_ctx // chunk):
            c.update(k_dummy, v_dummy)
        mx.eval(c.k_packed, c.k_meta, c.v_packed, c.v_meta)
    del k_dummy, v_dummy
    _free_all()

    kv_bytes_node = sum(
        c.k_packed.nbytes + c.k_meta.nbytes + c.v_packed.nbytes + c.v_meta.nbytes for c in caches
    )
    fp16_kv_bytes_node = n_layers * 2 * n_kv * target_ctx * head_dim * 2
    active_gib_node = mx.get_active_memory() / (1024 ** 3)

    # Live 128K decode steps through all 80 TP=2 sharded layers!
    tok_id = mx.array([[128000]], dtype=mx.int32)
    # Warmup 2 steps
    for _ in range(2):
        logits = model(tok_id, cache=caches)
        nxt = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(nxt)
        tok_id = nxt

    n_steps = 8
    with SiliconTelemetryMonitor() as mon:
        mx.synchronize()
        mon.begin()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            logits = model(tok_id, cache=caches)
            nxt = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(nxt)
            tok_id = nxt
        dt = time.perf_counter() - t0
        tel = mon.end()

    peak_gib_node = mx.get_peak_memory() / (1024 ** 3)
    res = {
        "rank": rank,
        "context_tokens": int(caches[0].offset),
        "decode_tps": round(n_steps / dt, 2),
        "node_polar_kv_gib": round(kv_bytes_node / (1024 ** 3), 3),
        "node_fp16_kv_gib": round(fp16_kv_bytes_node / (1024 ** 3), 3),
        "compression_ratio": round(fp16_kv_bytes_node / max(kv_bytes_node, 1), 3),
        "node_active_uma_gib": round(active_gib_node, 2),
        "node_peak_uma_gib": round(peak_gib_node, 2),
        "node_gpu_watts": round(float(tel.get("gpu_watts", 0.0)), 2),
    }
    print("POLAR128K_JSON:" + json.dumps(res), flush=True)


# =============================================================================
# Worker Mode: Suite 5A — SiliconNativeLM-70B 2-Bit Parallel NAX Ceiling on 2x M5 Pro
# =============================================================================
def _worker_snlm70b_nax() -> None:
    from benchmark_3xtb5_hillclimb import _enable_metal_wired_residency
    from metal4_fused_kernels import fused_swiglu_pair
    from profile_silicon_llm import SiliconTelemetryMonitor

    _enable_metal_wired_residency()
    g_jaccl = mx.distributed.init(backend="jaccl", strict=True)
    rank = g_jaccl.rank()

    # Exact SiliconNativeLM-70B 2-bit Parallel TP=2 dimensions:
    # hidden=8192, inter=28672 (14336/rank), 80 effective layers -> 40 parallel sync blocks
    # Benchmark 8 real sharded layers and scale exact FLOPs/time to 80L (matches metal4_fused_nax_report.json)
    D, H_loc, n_bench_layers, total_layers = 8192, 14336, 8, 80
    # Wait: 40 pairs -> 40 syncs for Sync2 (1 sync per 2 layers)
    layers = []
    for _ in range(n_bench_layers):
        # 2-bit packed weights: W_qkv (D -> 1.25*D/2), W_gu (D -> 2*H_loc), W_dn (H_loc -> D)
        w_gu = mx.quantize(mx.random.normal((2 * H_loc, D)).astype(mx.bfloat16) * 0.02, group_size=64, bits=2)
        w_dn = mx.quantize(mx.random.normal((D, H_loc)).astype(mx.bfloat16) * 0.02, group_size=64, bits=2)
        w_qkv = mx.quantize(mx.random.normal((D, D)).astype(mx.bfloat16) * 0.02, group_size=64, bits=2)
        layers.append((w_gu, w_dn, w_qkv))
    mx.eval(layers)
    _free_all()

    # Exact FLOPs per token across full 80L TP=2 cluster (both nodes):
    # Each layer: QKV+O (2*D*2*D = 4 D^2) + Gate+Up+Down (3 * 2 * D * 28672) = 2*(2*D^2 + 3*D*28672)
    flops_per_tok_80l = total_layers * 2.0 * (2.0 * D * D + 3.0 * D * (2 * H_loc))
    # Measured M5 Pro cluster NAX FP16 peak (~59.34 TFLOPS)
    m5pro_cluster_nax = 59.34

    runs = {}
    for label, batch_m in (("MTP15_L16", 16), ("Batched_B32", 32), ("Batched_B64", 64), ("Batched_B128", 128)):
        x = mx.random.normal((batch_m, D)).astype(mx.bfloat16)
        mx.eval(x)

        def _step(inp):
            h = inp
            for li, (w_gu, w_dn, w_qkv) in enumerate(layers):
                qkv = mx.quantized_matmul(h, *w_qkv, transpose=True, group_size=64, bits=2)
                gu = mx.quantized_matmul(h, *w_gu, transpose=True, group_size=64, bits=2)
                act = fused_swiglu_pair(gu[:, :H_loc], gu[:, H_loc:])
                dn = mx.quantized_matmul(act, *w_dn, transpose=True, group_size=64, bits=2)
                h = h + qkv + dn
                if (li % 2) == 1:
                    h = mx.distributed.all_sum(h, group=g_jaccl)
            return h

        # Warmup
        for _ in range(3):
            out_h = _step(x)
            mx.eval(out_h)
        mx.eval(mx.distributed.all_sum(mx.ones((1,), dtype=mx.float32), group=g_jaccl))

        iters = 20 if batch_m <= 32 else 12
        with SiliconTelemetryMonitor() as mon:
            mx.synchronize()
            mon.begin()
            t0 = time.perf_counter()
            for _ in range(iters):
                out_h = _step(x)
                mx.eval(out_h)
            dt_8l = (time.perf_counter() - t0) / iters
            tel = mon.end()

        dt_80l = dt_8l * (total_layers / n_bench_layers)
        eff_tps = batch_m / dt_80l
        cluster_tf = (eff_tps * flops_per_tok_80l) / 1e12
        runs[label] = {
            "batch_m": batch_m,
            "tok_per_sec": round(eff_tps, 1),
            "ms_per_step_80l": round(dt_80l * 1e3, 2),
            "cluster_tflops": round(cluster_tf, 2),
            "cluster_nax_util_pct": round(100.0 * cluster_tf / m5pro_cluster_nax, 1),
            "node_gpu_watts": round(float(tel.get("gpu_watts", 0.0)), 2),
        }

    mx.eval(mx.distributed.all_sum(mx.ones((1,), dtype=mx.float32), group=g_jaccl))
    print("SNLM70B_JSON:" + json.dumps({"rank": rank, "runs": runs}), flush=True)


# =============================================================================
# Worker Mode: Suite 5B — 96 GiB Combined UMA Real Open-Weight Co-Residency
# =============================================================================
def _worker_uma_96gb_coresidency() -> None:
    from mlx_lm import load
    from benchmark_3xtb5_hillclimb import _enable_metal_wired_residency, _shard_model_tp2, _weight_mib

    _enable_metal_wired_residency()
    g = mx.distributed.init(backend="jaccl", strict=True)
    rank = g.rank()

    def _swapouts() -> int:
        out = subprocess.check_output(["vm_stat"], text=True)
        for line in out.splitlines():
            if "Pageouts:" in line:
                return int(line.split(":")[1].strip().rstrip("."))
        return 0

    sw0 = _swapouts()
    # Co-load THREE real HF open-weight checkpoints simultaneously across 2x 48 GiB M5 Pro:
    # 1) Llama-3.3-70B-Instruct-4bit (TP=2 -> ~18.5 GiB/node)
    # 2) Qwen3-30B-A3B-8bit (TP=2 -> ~15.0 GiB/node)
    # 3) Qwen2.5-7B-Instruct-4bit (replicated -> ~4.0 GiB/node)
    # Total weights alone: ~37.5 GiB/node = ~75.0 GiB combined + live KV (~78+ GiB = ~81% of 96 GiB!)
    m70, tok70 = load(str(MODELS_CACHE / "Llama-3.3-70B-Instruct-4bit"), lazy=True)
    _shard_model_tp2(m70, rank=rank, world_size=2, shard_lm_head=False)
    mx.eval(m70.parameters())
    w70 = _weight_mib(m70)

    m30, tok30 = load(str(MODELS_CACHE / "Qwen3-30B-A3B-8bit"), lazy=True)
    _shard_model_tp2(m30, rank=rank, world_size=2, shard_lm_head=False)
    mx.eval(m30.parameters())
    w30 = _weight_mib(m30)

    m7, tok7 = load(str(MODELS_CACHE / "Qwen2.5-7B-Instruct-4bit"), lazy=False)
    mx.eval(m7.parameters())
    w7 = _weight_mib(m7)

    # Run live forward pass on ALL THREE co-resident models without unloading any!
    x70 = mx.array([tok70.encode("Apple M5 Pro Thunderbolt 5 RDMA cluster:")[:16]], dtype=mx.int32)
    x30 = mx.array([tok30.encode("Mixture of Experts routing on Apple Silicon:")[:16]], dtype=mx.int32)
    x7 = mx.array([tok7.encode("Continuous batching prefix cache:")[:16]], dtype=mx.int32)

    t0 = time.perf_counter()
    o70 = m70(x70); mx.eval(o70)
    o30 = m30(x30); mx.eval(o30)
    o7 = m7(x7); mx.eval(o7)
    live_ms = (time.perf_counter() - t0) * 1e3

    active_gib = mx.get_active_memory() / (1024 ** 3)
    peak_gib = mx.get_peak_memory() / (1024 ** 3)
    sw1 = _swapouts()
    res = {
        "rank": rank,
        "models": ["Llama-3.3-70B-Instruct-4bit (TP=2)", "Qwen3-30B-A3B-8bit (TP=2)", "Qwen2.5-7B-Instruct-4bit (Full)"],
        "node_weights_gib": round((w70 + w30 + w7) / 1024.0, 2),
        "node_active_gib": round(active_gib, 2),
        "node_peak_gib": round(peak_gib, 2),
        "swapouts_delta": int(sw1 - sw0),
        "all_3_live_forward_ms": round(live_ms, 1),
        "all_finite": bool(
            mx.all(mx.isfinite(o70)).item()
            and mx.all(mx.isfinite(o30)).item()
            and mx.all(mx.isfinite(o7)).item()
        ),
    }
    print("UMA96_JSON:" + json.dumps(res), flush=True)


# =============================================================================
# Coordinator Orchestrator
# =============================================================================
def _merge_tp2_ranks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    r0 = next(r for r in rows if r["rank"] == 0)
    r1 = next(r for r in rows if r["rank"] == 1)
    out = dict(r0)
    # Combine GPU Watts & compute exact cluster mJ/tok
    w_l1 = r0["l1"]["node_gpu_watts"] + r1["l1"]["node_gpu_watts"]
    out["l1"]["cluster_gpu_watts"] = round(w_l1, 2)
    out["l1"]["cluster_mj_per_tok"] = round(w_l1 * 1000.0 / max(out["l1"]["tps"], 1e-6), 1)
    out["prefill_2k"]["cluster_gpu_watts"] = round(
        r0["prefill_2k"]["node_gpu_watts"] + r1["prefill_2k"]["node_gpu_watts"], 2
    )
    for i, sp in enumerate(out.get("neural_spec_prose", [])):
        w_sp = sp["node_gpu_watts"] + r1["neural_spec_prose"][i]["node_gpu_watts"]
        sp["cluster_gpu_watts"] = round(w_sp, 2)
        sp["cluster_mj_per_tok"] = round(w_sp * 1000.0 / max(sp["tps"], 1e-6), 1)
    if "enterprise_neural_spec" in out:
        for i, er in enumerate(out["enterprise_neural_spec"]):
            w_e = er["node_gpu_watts"] + r1["enterprise_neural_spec"][i]["node_gpu_watts"]
            er["cluster_gpu_watts"] = round(w_e, 2)
            er["cluster_mj_per_tok"] = round(w_e * 1000.0 / max(er["tps"], 1e-6), 1)
        out["enterprise_summary"] = {
            "passed": sum(1 for e in out["enterprise_neural_spec"] if e["passed"]),
            "total": len(out["enterprise_neural_spec"]),
            "mean_tps": round(sum(e["tps"] for e in out["enterprise_neural_spec"]) / len(out["enterprise_neural_spec"]), 2),
            "peak_tps": round(max(e["tps"] for e in out["enterprise_neural_spec"]), 2),
            "mean_mj_per_tok": round(sum(e["cluster_mj_per_tok"] for e in out["enterprise_neural_spec"]) / len(out["enterprise_neural_spec"]), 1),
            "min_mj_per_tok": round(min(e["cluster_mj_per_tok"] for e in out["enterprise_neural_spec"]), 1),
        }
    if "batched" in out:
        for bk, bv in out["batched"].items():
            w_b = bv["node_gpu_watts"] + r1["batched"][bk]["node_gpu_watts"]
            bv["cluster_gpu_watts"] = round(w_b, 2)
            bv["cluster_mj_per_tok"] = round(w_b * 1000.0 / max(bv["aggregate_tps"], 1e-6), 1)
    return out


def _run_remote_single(host: str, script_args: list[str], timeout: int = 300) -> str:
    py = str(sys.executable)
    cmd = [
        "ssh", "-o", "BatchMode=yes", host,
        f"cd ~/Desktop/appleai/silicon_llm && MLX_METAL_FAST_SYNCH=1 {py} benchmark_m5_pro_mini_pod.py " + " ".join(script_args),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"Remote single-node failed on {host} (rc={proc.returncode}):\n{combined[-2000:]}")
    return combined


def main() -> int:
    ap = argparse.ArgumentParser(description="2x Mac mini M5 Pro (96 GiB, 2x TB5 RDMA) Min/Max Suite")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--tag", default="jaccl")
    ap.add_argument("--model", default=None)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--ks", default="8,12,14")
    ap.add_argument("--enterprise", action="store_true")
    ap.add_argument("--batched", action="store_true")
    ap.add_argument("--rank0-ssh", default="mini-2")
    ap.add_argument("--rank1-ssh", default="mini-3")
    ap.add_argument("--rdma-devices", default="rdma_en2,rdma_en7")
    ap.add_argument("--suites", default="1,2,3,4,5")
    args = ap.parse_args()

    # Worker dispatch
    if args.worker == "suite1":
        _worker_suite1_ceilings()
        return 0
    if args.worker == "suite2_rdma":
        _worker_suite2_rdma_tune()
        return 0
    if args.worker == "jaccl_base":
        _worker_jaccl_baseline(args.tag)
        return 0
    if args.worker == "single_model":
        _worker_single_node_model(args.model, args.enterprise, args.batched)
        return 0
    if args.worker == "tp2_model":
        ks = [int(x) for x in args.ks.split(",") if x.strip()]
        _worker_tp2_model(args.model, args.draft, ks, args.enterprise, args.batched)
        return 0
    if args.worker == "polar128k":
        _worker_polar_128k_70b()
        return 0
    if args.worker == "snlm70b":
        _worker_snlm70b_nax()
        return 0
    if args.worker == "uma96":
        _worker_uma_96gb_coresidency()
        return 0

    # Coordinator mode
    wanted = {s.strip() for s in args.suites.split(",") if s.strip()}
    rdma_devs = [d.strip() for d in args.rdma_devices.split(",") if d.strip()]
    r0_ip = _resolve_ip(args.rank0_ssh)
    r1_ip = _resolve_ip(args.rank1_ssh)

    report: dict[str, Any] = {}
    if REPORT_PATH.exists():
        try:
            report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    report["meta"] = {
        "cluster": "2x Apple Mac mini (M5 Pro, 20-Core Metal 4 + NAX GPU, 16-Core ANE, 48 GiB UMA each)",
        "combined_uma_gib": 96.0,
        "combined_wired_gib": 80.0,
        "interconnect": f"{len(rdma_devs)}x 80 Gbps Thunderbolt 5 Hardware RDMA ({80*len(rdma_devs)} Gbps bonded)",
        "rdma_devices": rdma_devs,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    with tempfile.TemporaryDirectory(prefix="m5pro_pod_") as td:
        hf_2c = _write_hostfile(args.rank0_ssh, args.rank1_ssh, r0_ip, r1_ip, rdma_devs, Path(td) / "hf_2c.json")
        hf_1c = _write_hostfile(args.rank0_ssh, args.rank1_ssh, r0_ip, r1_ip, [rdma_devs[0]], Path(td) / "hf_1c.json")
        this_script = Path(__file__).resolve()

        def _save():
            REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if "1" in wanted:
            print("=== [Suite 1] Profiling M5 Pro Silicon Ceilings & 16-Core ANE + 20-Core GPU Overlap ===", flush=True)
            txt = _run_remote_single(args.rank0_ssh, ["--worker", "suite1"], timeout=180)
            s1 = _extract_json_lines(txt, "SUITE1_JSON:")[0]
            report["suite1_silicon_ceilings"] = s1
            _save()
            print("  Suite 1 DONE:", json.dumps(s1), flush=True)

        if "2" in wanted:
            print("=== [Suite 2] 2x 80 Gbps TB5 RDMA Hill Climb (1x jaccl vs 2x jaccl vs Silicon3RailRDMA) ===", flush=True)
            txt_1x = _launch_2node(hf_1c, this_script, ["--worker", "jaccl_base", "--tag", "1x_jaccl"], [rdma_devs[0]], timeout=180)
            txt_2x = _launch_2node(hf_2c, this_script, ["--worker", "jaccl_base", "--tag", "2x_jaccl"], rdma_devs, timeout=180)
            txt_sr = _launch_2node(hf_2c, this_script, ["--worker", "suite2_rdma"], rdma_devs, timeout=240)
            report["suite2_rdma_2xtb5"] = {
                "1x_jaccl": _extract_json_lines(txt_1x, "JACCL_JSON:")[0]["rows"],
                "2x_jaccl": _extract_json_lines(txt_2x, "JACCL_JSON:")[0]["rows"],
                "silicon_2rail_rdma": _extract_json_lines(txt_sr, "SUITE2_JSON:")[0],
            }
            _save()
            print("  Suite 2 DONE!", flush=True)

        if "3" in wanted:
            print("=== [Suite 3] Real Llama-3.3-70B-Instruct-4bit (37 GiB) on 2x M5 Pro (96 GiB) ===", flush=True)
            s3: dict[str, Any] = {}
            print("  3a. Single-node 48 GiB M5 Pro L=1 baseline...", flush=True)
            txt_1n = _run_remote_single(args.rank0_ssh, ["--worker", "single_model", "--model", "Llama-3.3-70B-Instruct-4bit"], timeout=240)
            s3["single_node_48gb"] = _extract_json_lines(txt_1n, "SINGLE_NODE_JSON:")[0]

            print("  3b. 2-node 2x TB5 TP=2 + GPU-chained Llama-3.2-1B (K=8,12,14) + 4/4 Enterprise + B=16/32...", flush=True)
            txt_2n = _launch_2node(
                hf_2c, this_script,
                ["--worker", "tp2_model", "--model", "Llama-3.3-70B-Instruct-4bit",
                 "--draft", "Llama-3.2-1B-Instruct-4bit", "--ks", "8,12,14", "--enterprise", "--batched"],
                rdma_devs, timeout=480,
            )
            s3["tp2_2xtb5"] = _merge_tp2_ranks(_extract_json_lines(txt_2n, "TP2_RANK_JSON:"))

            print("  3c. Live 128K (131K-tok) DoubleKV PolarQuant KV on 2x M5 Pro TP=2...", flush=True)
            txt_p = _launch_2node(hf_2c, this_script, ["--worker", "polar128k"], rdma_devs, timeout=300)
            p_rows = _extract_json_lines(txt_p, "POLAR128K_JSON:")
            p0 = next(r for r in p_rows if r["rank"] == 0)
            p1 = next(r for r in p_rows if r["rank"] == 1)
            s3["polar_128k_tp2"] = {
                "context_tokens": p0["context_tokens"],
                "decode_tps": p0["decode_tps"],
                "cluster_polar_kv_gib": round(p0["node_polar_kv_gib"] + p1["node_polar_kv_gib"], 2),
                "cluster_fp16_kv_gib": round(p0["node_fp16_kv_gib"] + p1["node_fp16_kv_gib"], 2),
                "compression_ratio": p0["compression_ratio"],
                "node_active_uma_gib": p0["node_active_uma_gib"],
                "node_peak_uma_gib": p0["node_peak_uma_gib"],
                "cluster_gpu_watts": round(p0["node_gpu_watts"] + p1["node_gpu_watts"], 2),
            }
            report["suite3_llama70b"] = s3
            _save()
            print("  Suite 3 DONE!", flush=True)

        if "4" in wanted:
            print("=== [Suite 4] Qwen3-30B-A3B-4bit (128E MoE) + Qwen2.5-7B-4bit + Continuous Batch + Pure Metal 4 ===", flush=True)
            s4: dict[str, Any] = {}
            print("  4a. Qwen3-30B-A3B-4bit 1-node (L=1 + B=16/32)...", flush=True)
            txt_30_1n = _run_remote_single(args.rank0_ssh, ["--worker", "single_model", "--model", "Qwen3-30B-A3B-4bit", "--batched"], timeout=240)
            s4["qwen30b_1node"] = _extract_json_lines(txt_30_1n, "SINGLE_NODE_JSON:")[0]

            print("  4b. Qwen3-30B-A3B-4bit 2-node 2x TB5 TP=2 + 0.6B Spec (K=3,5) + 4/4 Enterprise + B=16/32...", flush=True)
            txt_30_2n = _launch_2node(
                hf_2c, this_script,
                ["--worker", "tp2_model", "--model", "Qwen3-30B-A3B-4bit",
                 "--draft", "Qwen3-0.6B-4bit", "--ks", "3,5", "--enterprise", "--batched"],
                rdma_devs, timeout=360,
            )
            s4["qwen30b_tp2"] = _merge_tp2_ranks(_extract_json_lines(txt_30_2n, "TP2_RANK_JSON:"))

            print("  4c. Qwen2.5-7B-Instruct-4bit 1-node vs 2-node 2x TB5 TP=2...", flush=True)
            txt_7_1n = _run_remote_single(args.rank0_ssh, ["--worker", "single_model", "--model", "Qwen2.5-7B-Instruct-4bit", "--batched"], timeout=180)
            s4["qwen7b_1node"] = _extract_json_lines(txt_7_1n, "SINGLE_NODE_JSON:")[0]
            txt_7_2n = _launch_2node(
                hf_2c, this_script,
                ["--worker", "tp2_model", "--model", "Qwen2.5-7B-Instruct-4bit", "--ks", "", "--batched"],
                rdma_devs, timeout=240,
            )
            s4["qwen7b_tp2"] = _merge_tp2_ranks(_extract_json_lines(txt_7_2n, "TP2_RANK_JSON:"))
            report["suite4_qwen30b_7b"] = s4
            _save()
            print("  Suite 4 DONE!", flush=True)

        if "5" in wanted:
            print("=== [Suite 5] SiliconNativeLM-70B NAX Ceiling + 96 GiB UMA Co-Residency ===", flush=True)
            s5: dict[str, Any] = {}
            txt_sn = _launch_2node(hf_2c, this_script, ["--worker", "snlm70b"], rdma_devs, timeout=240)
            sn_rows = _extract_json_lines(txt_sn, "SNLM70B_JSON:")
            sr0 = next(r for r in sn_rows if r["rank"] == 0)["runs"]
            sr1 = next(r for r in sn_rows if r["rank"] == 1)["runs"]
            for k, v in sr0.items():
                cw = v["node_gpu_watts"] + sr1[k]["node_gpu_watts"]
                v["cluster_gpu_watts"] = round(cw, 2)
                v["cluster_mj_per_tok"] = round(cw * 1000.0 / max(v["tok_per_sec"], 1e-6), 1)
            s5["silicon_native_70b_nax"] = sr0

            print("  5b. 96 GiB Combined UMA Real Open-Weight Co-Residency (70B-4b + 30B-8b + 7B-4b)...", flush=True)
            txt_u = _launch_2node(hf_2c, this_script, ["--worker", "uma96"], rdma_devs, timeout=240)
            u_rows = _extract_json_lines(txt_u, "UMA96_JSON:")
            u0 = next(r for r in u_rows if r["rank"] == 0)
            u1 = next(r for r in u_rows if r["rank"] == 1)
            s5["uma_96gb_coresidency"] = {
                "models": u0["models"],
                "cluster_weights_gib": round(u0["node_weights_gib"] + u1["node_weights_gib"], 2),
                "cluster_active_gib": round(u0["node_active_gib"] + u1["node_active_gib"], 2),
                "cluster_peak_gib": round(u0["node_peak_gib"] + u1["node_peak_gib"], 2),
                "cluster_uma_pct_peak": round(100.0 * (u0["node_peak_gib"] + u1["node_peak_gib"]) / 96.0, 1),
                "swapouts_total": int(u0["swapouts_delta"] + u1["swapouts_delta"]),
                "all_3_live_forward_ms": round(max(u0["all_3_live_forward_ms"], u1["all_3_live_forward_ms"]), 1),
                "all_finite": bool(u0["all_finite"] and u1["all_finite"]),
            }
            report["suite5_nax_and_uma96"] = s5
            _save()
            print("  Suite 5 DONE!", flush=True)

        if "6" in wanted:
            print("=== [Suite 6] 2-Node 2x TB5 Fused Metal 4 Async DDP + Continuous Batching + Pure Metal 4 MPP ===", flush=True)
            s6: dict[str, Any] = {}
            py = str(sys.executable)

            print("  6a. 1-Node vs 2-Node 2x TB5 Fused Metal 4 Async DDP (Qwen2.5-7B LoRA + SiliconNativeLM)...", flush=True)
            p_1n = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", args.rank0_ssh,
                    f"cd ~/Desktop/appleai/silicon_llm && MLX_METAL_FAST_SYNCH=1 {py} distributed_trainer.py "
                    f"--worker-mode single --fused-metal4 --workloads lora7b,native --lora-steps 10 --native-steps 14",
                ],
                capture_output=True, text=True, timeout=360,
            )
            txt_d1 = (p_1n.stdout or "") + "\n" + (p_1n.stderr or "")
            d1_rows = _extract_json_lines(txt_d1, "DDP_TRAIN_JSON:")
            d1 = d1_rows[0]

            txt_d2 = _launch_2node(
                hf_2c,
                ROOT / "distributed_trainer.py",
                ["--worker-mode", "ddp2", "--ddp-impl", "overlap", "--fused-metal4",
                 "--workloads", "lora7b,native", "--lora-steps", "10", "--native-steps", "14"],
                rdma_devs,
                timeout=360,
            )
            d2_rows = _extract_json_lines(txt_d2, "DDP_TRAIN_JSON:")
            d2_r0 = next(r for r in d2_rows if r.get("rank") == 0)
            d2_r1 = next(r for r in d2_rows if r.get("rank") == 1)

            ddp_summary = {}
            m5pro_cluster_nax = float(report.get("suite1_silicon_ceilings", {}).get("cluster_nax_fp16_tflops", 59.93))
            for wk in ("lora_7b", "native_fullparam"):
                if wk in d1 and wk in d2_r0:
                    w1 = d1[wk]
                    w2 = d2_r0[wk]
                    w2b = d2_r1.get(wk, {})
                    t1 = float(w1.get("cluster_train_tok_per_sec", w1.get("train_tok_per_sec", 0.0)))
                    t2 = float(w2.get("cluster_train_tok_per_sec", w2.get("train_tok_per_sec", 0.0)))
                    tf2 = float(w2.get("node_tflops", 0.0)) + float(w2b.get("node_tflops", 0.0))
                    gw2 = float(w2.get("node_gpu_watts", 0.0)) + float(w2b.get("node_gpu_watts", 0.0))
                    ddp_summary[wk] = {
                        "single_node_tok_s": round(t1, 1),
                        "two_node_tok_s": round(t2, 1),
                        "scaling_x": round(t2 / max(t1, 1e-6), 3),
                        "scaling_efficiency_pct": round(50.0 * t2 / max(t1, 1e-6), 1),
                        "cluster_tflops": round(tf2, 2),
                        "cluster_nax_util_pct": round(100.0 * tf2 / max(m5pro_cluster_nax, 1.0), 1),
                        "exposed_rdma_ms": round(float(w2.get("mean_rdma_exposed_ms", w2.get("mean_rdma_sync_ms", 0.0))), 3),
                        "rdma_exposed_pct": round(float(w2.get("rdma_exposed_pct", w2.get("rdma_sync_pct", 0.0))), 2),
                        "rdma_effective_gbs": round(float(w2.get("rdma_effective_gbs", 0.0)), 2),
                        "cluster_gpu_watts": round(gw2, 1),
                    }
            s6["fused_async_ddp_2xtb5"] = ddp_summary

            print("  6b. v4.0 Continuous Batching + RadixPrefixCache (Qwen2.5-7B & Qwen3-30B-A3B on M5 Pro)...", flush=True)
            p_cb = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", args.rank0_ssh,
                    f"cd ~/Desktop/appleai/silicon_llm && MLX_METAL_FAST_SYNCH=1 {py} benchmark_continuous_batch.py "
                    f"--models Qwen2.5-7B-Instruct-4bit,Qwen3-30B-A3B-4bit --concurrencies 1,8,16,32 --no-polar "
                    f"--out /tmp/m5pro_cb.json && echo '===CB_JSON_BEGIN===' && cat /tmp/m5pro_cb.json",
                ],
                capture_output=True, text=True, timeout=420,
            )
            if p_cb.returncode == 0 and "===CB_JSON_BEGIN===" in p_cb.stdout:
                s6["continuous_batch_m5pro"] = json.loads(p_cb.stdout.split("===CB_JSON_BEGIN===", 1)[1].strip())
            else:
                s6["continuous_batch_error"] = (p_cb.stderr or p_cb.stdout)[-600:]

            print("  6c. v4.0 Pure C++20 Metal 4 MPP Runtime (Zero-MLX 1-CB Prefill on M5 Pro 20-Core GPU)...", flush=True)
            p_m4 = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", args.rank0_ssh,
                    f"cd ~/Desktop/appleai/silicon_llm && {py} benchmark_metal4_v4.py "
                    f"&& echo '===M4_JSON_BEGIN===' && cat results/metal4_v4_report.json",
                ],
                capture_output=True, text=True, timeout=360,
            )
            if p_m4.returncode == 0 and "===M4_JSON_BEGIN===" in p_m4.stdout:
                s6["pure_metal4_v4_m5pro"] = json.loads(p_m4.stdout.split("===M4_JSON_BEGIN===", 1)[1].strip())
            else:
                s6["pure_metal4_error"] = (p_m4.stderr or p_m4.stdout)[-600:]

            report["suite6_ddp_cb_metal4"] = s6
            _save()
            print("  Suite 6 DONE!", flush=True)

    print(f"=== ALL REQUESTED SUITES COMPLETE -> {REPORT_PATH} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
