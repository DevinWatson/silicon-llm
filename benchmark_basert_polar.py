"""Wave 2 Track 2 Benchmark Suite:
  1. `moe`:   BaseRT Metal 4 NAX single-dispatch fused MoE `gate_up + SiLU` vs stock MLX
              (isolated Qwen3-30B-A3B & Qwen3-235B-A22B expert shapes M=16..128, routed 128E
               SwitchGLU, and end-to-end Qwen3-30B-A3B-4bit prefill & B=32 serving).
  2. `polar`: DoubleKV single-pass Metal PolarQuant KV cache vs FP16 KV
              (compression ratio, cosine/RMSE on real activations, 64K-128K capacity, and real
               decode tok/s on Qwen2.5-7B-Instruct-4bit and Llama-3.3-70B-Instruct-4bit).
  3. `ddp`:   Live 2-Node 3x TB5 OverlappedBucketDDP + Metal 4 Fused Kernels A/B
              (Qwen2.5-7B-Instruct-4bit LoRA r=64 & SiliconNativeLM full-param 2-bit QAT + MTP-4).

Saves consolidated report to `results/basert_polar_report.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import basert_metal4_moe as bm  # noqa: E402
from distributed_trainer import (  # noqa: E402
    MODELS_CACHE,
    RESULTS_DIR,
    _launch_2node,
    _parse_tagged,
    sync_files_to_studio2,
)

REPORT_PATH = RESULTS_DIR / "basert_polar_report.json"


def _free_all() -> None:
    gc.collect()
    mx.clear_cache()


def _load_report() -> dict[str, Any]:
    if REPORT_PATH.exists():
        try:
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_report(rep: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rep["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    REPORT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


def _cosine(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    return float((mx.sum(af * bf) / (mx.linalg.norm(af) * mx.linalg.norm(bf) + 1e-12)).item())


def bench_moe_suite(run_e2e: bool = True) -> dict[str, Any]:
    print("=== [Track 2A] BaseRT Metal 4 NAX Fused MoE `gate_up + SiLU` Benchmark ===", flush=True)
    mx.random.seed(42)
    isolated = []
    N_REP = 24
    for name, K, N in [("Qwen3-30B-A3B-4bit", 2048, 768), ("Qwen3-235B-A22B-4bit", 4096, 1536)]:
        wg = (mx.random.normal((N, K)) * 0.05).astype(mx.float16)
        wu = (mx.random.normal((N, K)) * 0.05).astype(mx.float16)
        gw, gs, gb = mx.quantize(wg, group_size=64, bits=4)
        uw, us, ub = mx.quantize(wu, group_size=64, bits=4)
        mx.eval(gw, gs, gb, uw, us, ub)
        for M in (16, 32, 64, 128):
            x = (mx.random.normal((M, K)) * 0.5).astype(mx.float16)
            mx.eval(x)

            def _ref():
                g = mx.quantized_matmul(x, gw, gs, gb, transpose=True, group_size=64, bits=4)
                u = mx.quantized_matmul(x, uw, us, ub, transpose=True, group_size=64, bits=4)
                return nn.silu(g) * u

            def _fus():
                return bm.basert_fused_gate_up_silu_4bit(x, gw, gs, gb, uw, us, ub, group_size=64)

            yr = _ref()
            yf = _fus()
            mx.eval(yr, yf)
            cos = _cosine(yr, yf)
            max_err = float(mx.max(mx.abs(yr.astype(mx.float32) - yf.astype(mx.float32))).item())

            # Warmup + pipelined timing (eliminates Python/MLX per-call overhead)
            mx.eval(_ref(), _fus())
            mx.synchronize()
            t0 = time.perf_counter()
            outs = [_ref() for _ in range(N_REP)]
            mx.eval(*outs)
            mx.synchronize()
            ref_us = (time.perf_counter() - t0) / N_REP * 1e6

            t0 = time.perf_counter()
            outs = [_fus() for _ in range(N_REP)]
            mx.eval(*outs)
            mx.synchronize()
            fus_us = (time.perf_counter() - t0) / N_REP * 1e6

            row = {
                "shape_model": name,
                "K": K,
                "N": N,
                "M": M,
                "stock_mlx_us": round(ref_us, 2),
                "basert_nax_us": round(fus_us, 2),
                "speedup": round(ref_us / max(1e-9, fus_us), 3),
                "cosine": round(cos, 6),
                "max_abs_err": round(max_err, 5),
            }
            isolated.append(row)
            print(
                f"  Isolated {name:20s} M={M:3d}: stock={ref_us:6.1f}us -> BaseRT={fus_us:6.1f}us "
                f"({row['speedup']:.2f}x) | cos={cos:.6f}",
                flush=True,
            )

    # Full routed 128-expert SwitchGLU (Qwen3-30B-A3B & Qwen3-235B-A22B shapes)
    routed = []
    for name, E, K, N, top_k in [
        ("Qwen3-30B-A3B-4bit", 128, 2048, 768, 8),
        ("Qwen3-235B-A22B-4bit", 128, 4096, 1536, 8),
    ]:
        sw = SwitchGLU(K, N, E)
        sw.gate_proj = QuantizedSwitchLinear(K, N, E, bias=False, group_size=64, bits=4)
        sw.up_proj = QuantizedSwitchLinear(K, N, E, bias=False, group_size=64, bits=4)
        sw.down_proj = QuantizedSwitchLinear(N, K, E, bias=False, group_size=64, bits=4)
        mx.eval(sw.parameters())
        bsw = bm.BaseRTSwitchGLU(sw, min_routed_m=128)
        for M_tok in (128, 512, 2048):
            x = (mx.random.normal((1, M_tok, K)) * 0.2).astype(mx.float16)
            idx = mx.random.randint(0, E, (1, M_tok, top_k)).astype(mx.uint32)
            mx.eval(x, idx)
            yr = sw(x, idx)
            yn = bsw(x, idx)
            mx.eval(yr, yn)
            cos = _cosine(yr, yn)
            max_err = float(mx.max(mx.abs(yr.astype(mx.float32) - yn.astype(mx.float32))).item())

            n_it = 8
            mx.eval(sw(x, idx), bsw(x, idx))
            mx.synchronize()
            t0 = time.perf_counter()
            outs = [sw(x, idx) for _ in range(n_it)]
            mx.eval(*outs)
            mx.synchronize()
            tr_ms = (time.perf_counter() - t0) / n_it * 1000.0

            t0 = time.perf_counter()
            outs = [bsw(x, idx) for _ in range(n_it)]
            mx.eval(*outs)
            mx.synchronize()
            tn_ms = (time.perf_counter() - t0) / n_it * 1000.0

            row = {
                "shape_model": name,
                "E": E,
                "top_k": top_k,
                "M_tok": M_tok,
                "M_routed": M_tok * top_k,
                "stock_switchglu_ms": round(tr_ms, 3),
                "basert_switchglu_ms": round(tn_ms, 3),
                "speedup": round(tr_ms / max(1e-9, tn_ms), 3),
                "cosine": round(cos, 6),
                "max_abs_err": round(max_err, 5),
            }
            routed.append(row)
            print(
                f"  Routed 128E {name:20s} M_tok={M_tok:4d}: stock={tr_ms:6.2f}ms -> BaseRT={tn_ms:6.2f}ms "
                f"({row['speedup']:.2f}x) | err={max_err:.5f}",
                flush=True,
            )
        del sw, bsw
        _free_all()

    e2e: dict[str, Any] = {}
    q30_path = MODELS_CACHE / "Qwen3-30B-A3B-4bit"
    if run_e2e and q30_path.exists():
        print("  End-to-end Qwen3-30B-A3B-4bit Prefill (L=512, L=2048) & B=32 Serving...", flush=True)
        model, _ = load(str(q30_path))
        mx.eval(model.parameters())

        def _measure_e2e(tag: str) -> dict[str, Any]:
            res = {}
            for label, bsz, seq_l in [("prefill_512", 1, 512), ("prefill_2048", 1, 2048), ("batch32_len64", 32, 64)]:
                toks = mx.random.randint(10, 10000, (bsz, seq_l)).astype(mx.int32)
                mx.eval(toks)
                # Warmup
                logits = model(toks)
                mx.eval(logits)
                mx.synchronize()
                n_runs = 3
                t0 = time.perf_counter()
                for _ in range(n_runs):
                    logits = model(toks)
                    mx.eval(logits)
                mx.synchronize()
                dt = (time.perf_counter() - t0) / n_runs
                tps = (bsz * seq_l) / dt
                res[label] = {"ms": round(dt * 1000.0, 2), "tok_per_sec": round(tps, 1)}
                print(f"    [{tag:6s}] {label:14s}: {dt*1000:7.2f} ms | {tps:7.1f} tok/s", flush=True)
            return res

        e2e["before_stock_mlx"] = _measure_e2e("BEFORE")
        n_patched = bm.patch_moe_with_basert(model, min_routed_m=128)
        e2e["patched_layers"] = n_patched
        e2e["after_basert_metal4"] = _measure_e2e("AFTER")
        e2e["speedup"] = {
            k: round(
                e2e["after_basert_metal4"][k]["tok_per_sec"]
                / max(1e-9, e2e["before_stock_mlx"][k]["tok_per_sec"]),
                3,
            )
            for k in e2e["before_stock_mlx"]
        }
        del model
        _free_all()

    return {"isolated_experts": isolated, "routed_128e_switchglu": routed, "e2e_qwen3_30b_a3b": e2e}


def _bench_polar_model(model_name: str, prompt_len: int = 2048, decode_steps: int = 64) -> dict[str, Any]:
    path = MODELS_CACHE / model_name
    if not path.exists():
        return {"skipped": f"not cached: {model_name}"}
    print(f"  Loading {model_name} for DoubleKV PolarQuant vs FP16 KV benchmark (L={prompt_len})...", flush=True)
    model, _ = load(str(path))
    mx.eval(model.parameters())
    n_layers = len(model.model.layers)
    attn0 = model.model.layers[0].self_attn
    h_kv = int(attn0.n_kv_heads)
    head_dim = int(getattr(attn0, "head_dim", None) or (model.args.hidden_size // int(attn0.n_heads)))

    prompt = mx.random.randint(100, 10000, (1, prompt_len)).astype(mx.int32)
    mx.eval(prompt)

    # 1. Baseline FP16 KVCache
    fp16_caches = make_prompt_cache(model)
    logits = model(prompt, cache=fp16_caches)
    mx.eval(logits)
    mx.synchronize()
    next_tok = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    # Warmup 4 decode steps
    for _ in range(4):
        logits = model(next_tok, cache=fp16_caches)
        next_tok = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(next_tok)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(decode_steps):
        logits = model(next_tok, cache=fp16_caches)
        next_tok = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(next_tok)
    mx.synchronize()
    fp16_dt = time.perf_counter() - t0
    fp16_tps = decode_steps / fp16_dt

    # Capture real layer-0 K/V activations to measure exact PolarQuant cosine/RMSE on real model KV!
    real_k0 = fp16_caches[0].keys[:, :, :prompt_len, :]
    real_v0 = fp16_caches[0].values[:, :, :prompt_len, :]
    mx.eval(real_k0, real_v0)
    kp0, km0 = bm.polarquant_compress_metal(real_k0)
    vp0, vm0 = bm.polarquant_compress_metal(real_v0)
    kd0 = bm.polarquant_dequant_metal(kp0, km0, out_dtype=real_k0.dtype)
    vd0 = bm.polarquant_dequant_metal(vp0, vm0, out_dtype=real_v0.dtype)
    mx.eval(kd0, vd0)
    real_k_cos = _cosine(real_k0, kd0)
    real_v_cos = _cosine(real_v0, vd0)
    real_k_rmse = float(mx.sqrt(mx.mean((real_k0.astype(mx.float32) - kd0.astype(mx.float32)) ** 2)).item())
    real_v_rmse = float(mx.sqrt(mx.mean((real_v0.astype(mx.float32) - vd0.astype(mx.float32)) ** 2)).item())

    del fp16_caches, real_k0, real_v0, kp0, km0, vp0, vm0, kd0, vd0
    _free_all()

    # 2. DoubleKV Single-Pass Metal PolarQuantKVCache
    n_patched = bm.patch_attention_with_polarquant(model)
    pq_caches = [bm.PolarQuantKVCache(head_dim=head_dim, step=256) for _ in range(n_layers)]
    logits = model(prompt, cache=pq_caches)
    mx.eval(logits)
    mx.synchronize()
    next_tok = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    for _ in range(4):
        logits = model(next_tok, cache=pq_caches)
        next_tok = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(next_tok)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(decode_steps):
        logits = model(next_tok, cache=pq_caches)
        next_tok = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(next_tok)
    mx.synchronize()
    pq_dt = time.perf_counter() - t0
    pq_tps = decode_steps / pq_dt

    comp_ratio = pq_caches[0].compression_ratio
    # Exact KV GiB at 64K and 128K context
    fp16_64k_gib = n_layers * 2 * h_kv * 65536 * head_dim * 2 / (1024**3)
    pq_64k_gib = n_layers * 2 * h_kv * 65536 * 68 / (1024**3)
    fp16_128k_gib = fp16_64k_gib * 2.0
    pq_128k_gib = pq_64k_gib * 2.0

    res = {
        "model": model_name,
        "layers": n_layers,
        "patched_layers": n_patched,
        "n_kv_heads": h_kv,
        "head_dim": head_dim,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "compression_ratio": round(comp_ratio, 3),
        "bytes_per_vec_fp16": 256,
        "bytes_per_vec_polarquant": 68,
        "real_kv_k_cosine": round(real_k_cos, 5),
        "real_kv_v_cosine": round(real_v_cos, 5),
        "real_kv_k_rmse": round(real_k_rmse, 5),
        "real_kv_v_rmse": round(real_v_rmse, 5),
        "fp16_decode_tok_per_sec": round(fp16_tps, 2),
        "polarquant_decode_tok_per_sec": round(pq_tps, 2),
        "decode_speed_ratio": round(pq_tps / max(1e-9, fp16_tps), 3),
        "kv_64k_fp16_gib": round(fp16_64k_gib, 2),
        "kv_64k_polarquant_gib": round(pq_64k_gib, 2),
        "kv_128k_fp16_gib": round(fp16_128k_gib, 2),
        "kv_128k_polarquant_gib": round(pq_128k_gib, 2),
    }
    print(
        f"  {model_name}: {comp_ratio:.3f}x KV compression | "
        f"K_cos={real_k_cos:.5f} V_cos={real_v_cos:.5f} | "
        f"FP16={fp16_tps:.1f} tok/s vs PolarQuant={pq_tps:.1f} tok/s ({res['decode_speed_ratio']:.2f}x) | "
        f"128K KV: {fp16_128k_gib:.2f} -> {pq_128k_gib:.2f} GiB",
        flush=True,
    )
    del model, pq_caches
    _free_all()
    return res


def bench_polar_suite(include_70b: bool = False) -> dict[str, Any]:
    print("=== [Track 2B] DoubleKV Single-Pass Metal PolarQuant KV Cache Benchmark ===", flush=True)
    out: dict[str, Any] = {}
    out["qwen25_7b_L2048"] = _bench_polar_model("Qwen2.5-7B-Instruct-4bit", prompt_len=2048, decode_steps=64)
    out["qwen25_7b_L8192"] = _bench_polar_model("Qwen2.5-7B-Instruct-4bit", prompt_len=8192, decode_steps=64)
    if include_70b:
        out["llama33_70b_L2048"] = _bench_polar_model("Llama-3.3-70B-Instruct-4bit", prompt_len=2048, decode_steps=32)
    return out


def bench_ddp_fused_suite(bucket_mib: float = 32.0, lora_steps: int = 12, native_steps: int = 16) -> dict[str, Any]:
    print("=== [Track 2C] Live 2-Node 3x TB5 Overlapped DDP + Metal 4 Fused Kernels ===", flush=True)
    sync_files_to_studio2()

    # 1. Single-node fused Metal 4 baseline
    print("  [1/2] Single-Node Fused Metal 4 (Qwen2.5-7B LoRA r=64 + SiliconNativeLM FullParam)...", flush=True)
    p1 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "distributed_trainer.py"),
            "--worker-mode", "single",
            "--workloads", "lora7b,native",
            "--fused-metal4",
            "--lora-steps", str(lora_steps),
            "--native-steps", str(native_steps),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    r1 = _parse_tagged(p1.stdout, "DDP_TRAIN_JSON:")
    if 0 not in r1:
        raise RuntimeError(f"1-node fused failed:\n{p1.stdout[-3000:]}\n{p1.stderr[-3000:]}")
    s1 = r1[0]
    for wk in ("lora_7b", "native_fullparam"):
        v = s1[wk]
        print(
            f"    1N Fused {wk:16s}: {v['cluster_train_tok_per_sec']:7.1f} tok/s | "
            f"{v['node_tflops']:5.2f} TFLOPS | {v['node_gpu_watts']}W",
            flush=True,
        )

    # 2. Live 2-node 3x TB5 OverlappedBucketDDP + Fused Metal 4
    print(f"  [2/2] 2-Node 3x TB5 Overlapped DDP + Fused Metal 4 (bucket={bucket_mib} MiB)...", flush=True)
    p2 = _launch_2node(
        [
            "distributed_trainer.py",
            "--worker-mode", "ddp2",
            "--ddp-impl", "overlap",
            "--bucket-mib", str(bucket_mib),
            "--workloads", "lora7b,native",
            "--fused-metal4",
            "--lora-steps", str(lora_steps),
            "--native-steps", str(native_steps),
        ],
        port=33110,
        timeout=1800,
    )
    r2 = _parse_tagged(p2.stdout, "DDP_TRAIN_JSON:")
    if 0 not in r2 or 1 not in r2:
        raise RuntimeError(f"2-node fused DDP failed:\n{p2.stdout[-3000:]}\n{p2.stderr[-4000:]}")

    v310_baseline = {
        "lora_7b": {"cluster_train_tok_per_sec": 1636.2, "cluster_tflops": 51.05, "cluster_nax_util_pct": 41.9},
        "native_fullparam": {"cluster_train_tok_per_sec": 28332.8, "cluster_tflops": 53.99, "scaling_efficiency_pct": 95.9},
    }

    two_node = {}
    for wk in ("lora_7b", "native_fullparam"):
        v0 = r2[0][wk]
        v1 = r2[1][wk]
        sv = s1[wk]
        ctflops = round(v0["node_tflops"] + v1["node_tflops"], 2)
        cwatts = round(v0["node_gpu_watts"] + v1["node_gpu_watts"], 2)
        sc = v0["cluster_train_tok_per_sec"] / max(1e-9, sv["cluster_train_tok_per_sec"])
        eff = round(50.0 * sc, 1)
        base_tps = v310_baseline[wk]["cluster_train_tok_per_sec"]
        gain_pct = round(100.0 * (v0["cluster_train_tok_per_sec"] / base_tps - 1.0), 1)
        two_node[wk] = {
            **v0,
            "single_node_fused_tok_per_sec": sv["cluster_train_tok_per_sec"],
            "scaling_factor_2n": round(sc, 3),
            "scaling_efficiency_pct": eff,
            "cluster_tflops": ctflops,
            "cluster_nax_util_pct": round(100.0 * ctflops / 121.84, 1),
            "cluster_gpu_watts": cwatts,
            "v310_baseline_tok_per_sec": base_tps,
            "gain_vs_v310_pct": gain_pct,
            "rank1": {
                k: v1.get(k)
                for k in (
                    "cluster_train_tok_per_sec",
                    "node_tflops",
                    "node_gpu_watts",
                    "rdma_effective_gbs",
                    "mean_rdma_exposed_ms",
                    "max_rdma_exposed_ms",
                    "dvfs_safe_lt_6ms",
                    "loss_end",
                )
            },
        }
        print(
            f"    2N Fused {wk:16s}: {v0['cluster_train_tok_per_sec']:7.1f} tok/s ({gain_pct:+.1f}% vs v3.1.0!) | "
            f"{ctflops:5.2f} TFLOPS ({two_node[wk]['cluster_nax_util_pct']:.1f}% NAX) | "
            f"scale={eff:.1f}% | RDMA={v0.get('rdma_effective_gbs')} GB/s | "
            f"exposed={v0.get('mean_rdma_exposed_ms')}ms (max {v0.get('max_rdma_exposed_ms')}ms, <6ms={v0.get('dvfs_safe_lt_6ms')}) | "
            f"{cwatts:.1f}W",
            flush=True,
        )

    return {
        "bucket_mib": bucket_mib,
        "v310_baseline": v310_baseline,
        "single_node_fused": {k: s1[k] for k in ("lora_7b", "native_fullparam")},
        "two_node_fused_3xtb5": two_node,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="moe,polar,ddp", help="comma list of: moe,polar,ddp")
    ap.add_argument("--no-e2e-moe", action="store_true")
    ap.add_argument("--include-70b-polar", action="store_true")
    ap.add_argument("--bucket-mib", type=float, default=32.0)
    ap.add_argument("--lora-steps", type=int, default=12)
    ap.add_argument("--native-steps", type=int, default=16)
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    rep = _load_report()
    if "moe" in suites:
        rep["basert_metal4_moe"] = bench_moe_suite(run_e2e=(not args.no_e2e_moe))
        _save_report(rep)
    if "polar" in suites:
        rep["doublekv_polarquant"] = bench_polar_suite(include_70b=args.include_70b_polar)
        _save_report(rep)
    if "ddp" in suites:
        rep["fused_metal4_2node_ddp"] = bench_ddp_fused_suite(
            bucket_mib=args.bucket_mib,
            lora_steps=args.lora_steps,
            native_steps=args.native_steps,
        )
        _save_report(rep)
    print(f"Saved {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
