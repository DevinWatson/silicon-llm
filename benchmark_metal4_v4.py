"""Head-to-Head Benchmark: Framework-Free Pure Metal 4 (`libmetal4_v4.dylib`) vs MLX vs NativeSiliconEngine.

Benchmarks BOTH:
  1. Isolated Metal 4 NAX kernels (`dense_qmm4`, `fused_gate_up_silu4`, `flash_attn_m4`) vs stock MLX
  2. Full end-to-end real-weight model prefill (`L = 128, 512, 1024, 2048`) on:
     - `Llama-3.2-1B-Instruct-4bit` (16L)
     - `Qwen2.5-7B-Instruct-4bit` (28L)
     comparing:
     - Direct Metal 4 `libmetal4_v4.dylib` (1 MTLCommandBuffer, 0 MLX!)
     - Stock `mlx-lm`
     - C++20 `NativeSiliconEngine`

Measures exact wall-clock ms, prefill tok/s, achieved NAX TFLOPS (% of 62.9 TFLOPS 1N peak),
speedup vs MLX, and `libIOReport` GPU Watts / mJ per 1K tokens.
Saves results to `results/metal4_v4_report.json`.
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np

from cpp_engine import NativeSiliconEngine
from metal4_v4_runtime import Metal4V4Runtime

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "metal4_v4_report.json"
def _detect_peak_nax_tflops() -> float:
    try:
        name = str(mx.device_info().get("device_name", "")).lower()
    except Exception:
        name = ""
    if "a18 pro" in name or "a18" in name:
        return 1.51  # Empirically measured Apple A18 Pro (5-core Metal 4 GPU, MacBook Neo) FP16 peak
    if "m5 pro" in name:
        return 29.96  # Empirically measured Apple M5 Pro (20-core NAX) 1-node FP16 peak
    if "m5 ultra" in name:
        return 125.8
    if "m4 max" in name:
        return 54.6
    return 62.9  # Apple M5 Max (40-core NAX) 1-node FP16 peak


M5_MAX_PEAK_TFLOPS = _detect_peak_nax_tflops()


def _models_root() -> Path:
    env = os.environ.get("SILICON_LLM_MODELS_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "huggingface" / "silicon_llm_models"


def _free() -> None:
    gc.collect()
    mx.clear_cache()


class Telemetry:
    """Zero-sudo libIOReport GPU power wrapper."""

    def __init__(self) -> None:
        self._lib = None
        self._ctx = None
        p = ROOT / "native" / "libioreport_telemetry.dylib"
        try:
            lib = ctypes.CDLL(str(p))
            lib.silicon_telemetry_create.restype = ctypes.c_void_p
            lib.silicon_telemetry_begin.argtypes = [ctypes.c_void_p]
            lib.silicon_telemetry_end_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            lib.silicon_telemetry_end_json.restype = ctypes.c_int
            lib.silicon_telemetry_destroy.argtypes = [ctypes.c_void_p]
            self._ctx = lib.silicon_telemetry_create()
            self._lib = lib if self._ctx else None
        except OSError:
            self._lib = None

    def begin(self) -> None:
        if self._lib:
            self._lib.silicon_telemetry_begin(self._ctx)

    def end(self) -> float:
        if not self._lib:
            return float("nan")
        buf = ctypes.create_string_buffer(65536)
        n = self._lib.silicon_telemetry_end_json(self._ctx, buf, 65536)
        if n > 0:
            d = json.loads(buf.value.decode("utf-8"))
            return float(d.get("gpu_watts", float("nan")))
        return float("nan")

    def close(self) -> None:
        if self._lib and self._ctx:
            self._lib.silicon_telemetry_destroy(self._ctx)
            self._ctx = None


def _prefill_flops(cfg: dict[str, Any], L: int) -> float:
    n_layers = int(cfg["num_hidden_layers"])
    D = int(cfg["hidden_size"])
    I = int(cfg["intermediate_size"])
    H = int(cfg["num_attention_heads"])
    HKV = int(cfg["num_key_value_heads"])
    HD = int(cfg.get("head_dim") or (D // H))
    q_dim = H * HD
    kv_dim = HKV * HD
    V = int(cfg["vocab_size"])

    # Linear projections per layer: Q, K, V, O, gate, up, down
    # Each [L, K] x [N, K]^T = 2 * L * N * K FLOPs
    lin_per_layer = 2.0 * L * (
        D * q_dim + 2.0 * D * kv_dim + q_dim * D + 3.0 * D * I
    )
    # Causal SDPA per layer: QK^T + PV on lower triangle = 0.5 * 4 * L^2 * H * HD = 2 * L^2 * H * HD
    attn_per_layer = 2.0 * (L ** 2) * H * HD
    lm_head_last = 2.0 * D * V
    return n_layers * (lin_per_layer + attn_per_layer) + lm_head_last


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def bench_isolated_kernels(rt: Metal4V4Runtime) -> dict[str, Any]:
    print("\n=== 1. Isolated Metal 4 NAX Kernel Microbenchmarks ===")
    rng = np.random.default_rng(2026)
    out: dict[str, Any] = {"dense_qmm4": [], "fused_gate_up_silu4": [], "flash_attn_m4": []}

    # 1a. Dense 4-bit QMM
    for M, N, K in [(128, 3584, 3584), (512, 3584, 3584), (1024, 3584, 3584), (512, 18944, 3584)]:
        x_np = rng.standard_normal((M, K)).astype(np.float16) * np.float16(0.2)
        w_q, s_q, b_q = mx.quantize(
            mx.array(rng.standard_normal((N, K)).astype(np.float16) * np.float16(0.15)),
            group_size=64, bits=4,
        )
        mx.eval(w_q, s_q, b_q)
        x_mx = mx.array(x_np)
        mx.eval(x_mx)

        iters = 30 if M <= 512 else 15
        warmup = 5
        for _ in range(warmup):
            mx.eval(mx.quantized_matmul(x_mx, w_q, s_q, b_q, transpose=True, group_size=64, bits=4))
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(mx.quantized_matmul(x_mx, w_q, s_q, b_q, transpose=True, group_size=64, bits=4))
        mx.synchronize()
        mlx_sec = (time.perf_counter() - t0) / iters

        _, m4_sec = rt.dense_qmm4(
            x_np,
            np.array(w_q, dtype=np.uint32),
            np.array(s_q, dtype=np.float16),
            np.array(b_q, dtype=np.float16),
            iters=iters, warmup=warmup,
        )
        flops = 2.0 * M * N * K
        m4_tflops = flops / m4_sec / 1e12
        mlx_tflops = flops / mlx_sec / 1e12
        row = {
            "M": M, "N": N, "K": K,
            "metal4_ms": round(m4_sec * 1e3, 3),
            "mlx_ms": round(mlx_sec * 1e3, 3),
            "speedup_vs_mlx": round(mlx_sec / m4_sec, 3),
            "metal4_tflops": round(m4_tflops, 2),
            "metal4_pct_peak": round(100.0 * m4_tflops / M5_MAX_PEAK_TFLOPS, 1),
            "mlx_tflops": round(mlx_tflops, 2),
        }
        out["dense_qmm4"].append(row)
        print(
            f"  dense_qmm4 ({M:4d}x{N:5d}x{K:4d}): M4={row['metal4_ms']:6.3f}ms ({row['metal4_tflops']:5.2f} TF, {row['metal4_pct_peak']:4.1f}%) "
            f"vs MLX={row['mlx_ms']:6.3f}ms ({row['mlx_tflops']:5.2f} TF) -> {row['speedup_vs_mlx']:.2f}x"
        )
    _free()

    # 1b. Fused Single-Dispatch gate_up + SiLU
    for M, N, K in [(128, 8192, 2048), (512, 8192, 2048), (512, 18944, 3584), (1024, 18944, 3584)]:
        x_np = rng.standard_normal((M, K)).astype(np.float16) * np.float16(0.2)
        gw, gs, gb = mx.quantize(mx.array(rng.standard_normal((N, K)).astype(np.float16) * np.float16(0.15)), group_size=64, bits=4)
        uw, us, ub = mx.quantize(mx.array(rng.standard_normal((N, K)).astype(np.float16) * np.float16(0.15)), group_size=64, bits=4)
        mx.eval(gw, gs, gb, uw, us, ub)
        x_mx = mx.array(x_np)
        mx.eval(x_mx)

        iters = 20 if M <= 512 else 10
        warmup = 4
        for _ in range(warmup):
            g = mx.quantized_matmul(x_mx, gw, gs, gb, transpose=True, group_size=64, bits=4)
            u = mx.quantized_matmul(x_mx, uw, us, ub, transpose=True, group_size=64, bits=4)
            mx.eval(nn.silu(g) * u)
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            g = mx.quantized_matmul(x_mx, gw, gs, gb, transpose=True, group_size=64, bits=4)
            u = mx.quantized_matmul(x_mx, uw, us, ub, transpose=True, group_size=64, bits=4)
            mx.eval(nn.silu(g) * u)
        mx.synchronize()
        mlx_sec = (time.perf_counter() - t0) / iters

        _, m4_sec = rt.fused_gate_up_silu4(
            x_np,
            np.array(gw, dtype=np.uint32), np.array(gs, dtype=np.float16), np.array(gb, dtype=np.float16),
            np.array(uw, dtype=np.uint32), np.array(us, dtype=np.float16), np.array(ub, dtype=np.float16),
            iters=iters, warmup=warmup,
        )
        flops = 4.0 * M * N * K
        m4_tflops = flops / m4_sec / 1e12
        mlx_tflops = flops / mlx_sec / 1e12
        row = {
            "M": M, "N": N, "K": K,
            "metal4_ms": round(m4_sec * 1e3, 3),
            "mlx_ms": round(mlx_sec * 1e3, 3),
            "speedup_vs_mlx": round(mlx_sec / m4_sec, 3),
            "metal4_tflops": round(m4_tflops, 2),
            "metal4_pct_peak": round(100.0 * m4_tflops / M5_MAX_PEAK_TFLOPS, 1),
            "mlx_tflops": round(mlx_tflops, 2),
        }
        out["fused_gate_up_silu4"].append(row)
        print(
            f"  fused_gate_up ({M:4d}x{N:5d}x{K:4d}): M4={row['metal4_ms']:6.3f}ms ({row['metal4_tflops']:5.2f} TF, {row['metal4_pct_peak']:4.1f}%) "
            f"vs MLX={row['mlx_ms']:6.3f}ms ({row['mlx_tflops']:5.2f} TF) -> {row['speedup_vs_mlx']:.2f}x"
        )
    _free()

    # 1c. Metal 4 NAX FlashAttention
    for label, H, HKV, D in [("Llama-1B", 32, 8, 64), ("Qwen-7B", 28, 4, 128)]:
        for L in [128, 512, 1024, 2048]:
            q_np = rng.standard_normal((L, H, D)).astype(np.float16) * np.float16(0.2)
            k_np = rng.standard_normal((L, HKV, D)).astype(np.float16) * np.float16(0.2)
            v_np = rng.standard_normal((L, HKV, D)).astype(np.float16) * np.float16(0.2)
            scale = float(1.0 / np.sqrt(float(D)))

            q_mx = mx.array(q_np).transpose(1, 0, 2)[None, ...]
            k_mx = mx.array(k_np).transpose(1, 0, 2)[None, ...]
            v_mx = mx.array(v_np).transpose(1, 0, 2)[None, ...]
            mx.eval(q_mx, k_mx, v_mx)

            iters = 20 if L <= 1024 else 10
            warmup = 4
            for _ in range(warmup):
                mx.eval(mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale, mask="causal"))
            mx.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale, mask="causal"))
            mx.synchronize()
            mlx_sec = (time.perf_counter() - t0) / iters

            _, m4_sec = rt.flash_attn_m4(q_np, k_np, v_np, scale=scale, iters=iters, warmup=warmup)
            flops = 2.0 * (L ** 2) * H * D  # causal lower-triangle FLOPs
            m4_tflops = flops / m4_sec / 1e12
            mlx_tflops = flops / mlx_sec / 1e12
            row = {
                "config": label, "L": L, "H": H, "HKV": HKV, "D": D,
                "metal4_ms": round(m4_sec * 1e3, 3),
                "mlx_ms": round(mlx_sec * 1e3, 3),
                "speedup_vs_mlx": round(mlx_sec / m4_sec, 3),
                "metal4_tflops": round(m4_tflops, 2),
                "metal4_pct_peak": round(100.0 * m4_tflops / M5_MAX_PEAK_TFLOPS, 1),
                "mlx_tflops": round(mlx_tflops, 2),
            }
            out["flash_attn_m4"].append(row)
            print(
                f"  flash_attn {label:8s} L={L:4d}: M4={row['metal4_ms']:6.3f}ms ({row['metal4_tflops']:5.2f} TF, {row['metal4_pct_peak']:4.1f}%) "
                f"vs MLX={row['mlx_ms']:6.3f}ms ({row['mlx_tflops']:5.2f} TF) -> {row['speedup_vs_mlx']:.2f}x"
            )
    _free()
    return out


def bench_model_prefill(
    rt: Metal4V4Runtime,
    tel: Telemetry,
    model_name: str,
    seq_lens: list[int],
) -> dict[str, Any]:
    model_dir = _models_root() / model_name
    assert model_dir.exists(), f"Model directory not found: {model_dir}"
    cfg = json.loads((model_dir / "config.json").read_text())
    print(f"\n=== 2. End-to-End Real-Weight Model Prefill: {model_name} ({cfg['num_hidden_layers']}L) ===")

    # Load MLX model + tokenizer
    mlx_model, tokenizer = mlx_lm.load(str(model_dir))
    base_prompt = (
        "Apple Silicon unified memory enables zero-copy execution across CPU, GPU, and Neural Engine. "
        "Metal 4 introduces cooperative tensors and mpp::tensor_ops::matmul2d directly targeting M5 Neural Accelerators. "
    )
    base_toks = tokenizer.encode(base_prompt)
    while len(base_toks) < max(seq_lens) + 16:
        base_toks = base_toks + base_toks[1:]

    # 2a. Load Direct Metal 4 model (0 MLX in execution!)
    t_load0 = time.perf_counter()
    m4_model = rt.load_model(model_dir)
    m4_load_sec = time.perf_counter() - t_load0

    # Parity check at L=128
    toks_128 = base_toks[:128]
    ref_128 = mlx_model(mx.array([toks_128], dtype=mx.int32))[0, -1, :]
    mx.eval(ref_128)
    ref_128_np = np.array(ref_128, dtype=np.float32)
    got_128_np, _ = m4_model.prefill(toks_128, iters=1, warmup=1)
    parity = {
        "L": 128,
        "cosine": round(_cos(got_128_np, ref_128_np), 6),
        "mean_abs_err": round(float(np.mean(np.abs(got_128_np - ref_128_np))), 5),
        "max_abs_err": round(float(np.max(np.abs(got_128_np - ref_128_np))), 5),
        "metal4_argmax": int(np.argmax(got_128_np)),
        "mlx_argmax": int(np.argmax(ref_128_np)),
        "argmax_match": bool(int(np.argmax(got_128_np)) == int(np.argmax(ref_128_np))),
    }
    print(
        f"  [Parity L=128] cos={parity['cosine']:.6f}, mean_err={parity['mean_abs_err']:.5f}, "
        f"argmax={parity['metal4_argmax']} vs mlx={parity['mlx_argmax']} (match={parity['argmax_match']})"
    )

    # Benchmark Direct Metal 4 across all seq_lens
    m4_results: dict[int, dict[str, Any]] = {}
    for L in seq_lens:
        toks = base_toks[:L]
        iters = 10 if (L <= 512 and cfg["num_hidden_layers"] <= 16) else (5 if L <= 1024 else 3)
        warmup = 2
        # Warmup outside telemetry window
        m4_model.prefill(toks, iters=1, warmup=warmup)
        tel.begin()
        _, avg_sec = m4_model.prefill(toks, iters=iters, warmup=0)
        watts = tel.end()

        flops = _prefill_flops(cfg, L)
        tflops = flops / avg_sec / 1e12
        tok_s = L / avg_sec
        mj_per_1k = (watts * avg_sec * 1e3) * (1000.0 / L) if not np.isnan(watts) else float("nan")
        m4_results[L] = {
            "ms": round(avg_sec * 1e3, 2),
            "prefill_tok_s": round(tok_s, 1),
            "tflops": round(tflops, 2),
            "pct_peak": round(100.0 * tflops / M5_MAX_PEAK_TFLOPS, 1),
            "gpu_watts": round(watts, 2) if not np.isnan(watts) else None,
            "mj_per_1k_tok": round(mj_per_1k, 2) if not np.isnan(mj_per_1k) else None,
        }
    m4_model.close()
    _free()

    # 2b. Benchmark Stock mlx-lm across all seq_lens
    mlx_results: dict[int, dict[str, Any]] = {}
    for L in seq_lens:
        toks = base_toks[:L]
        x_ids = mx.array([toks], dtype=mx.int32)
        iters = 10 if (L <= 512 and cfg["num_hidden_layers"] <= 16) else (5 if L <= 1024 else 3)
        warmup = 2
        for _ in range(warmup):
            out_m = mlx_model(x_ids)[:, -1, :]
            mx.eval(out_m)
        mx.synchronize()

        tel.begin()
        t0 = time.perf_counter()
        for _ in range(iters):
            out_m = mlx_model(x_ids)[:, -1, :]
            mx.eval(out_m)
        mx.synchronize()
        avg_sec = (time.perf_counter() - t0) / iters
        watts = tel.end()

        flops = _prefill_flops(cfg, L)
        tflops = flops / avg_sec / 1e12
        tok_s = L / avg_sec
        mj_per_1k = (watts * avg_sec * 1e3) * (1000.0 / L) if not np.isnan(watts) else float("nan")
        mlx_results[L] = {
            "ms": round(avg_sec * 1e3, 2),
            "prefill_tok_s": round(tok_s, 1),
            "tflops": round(tflops, 2),
            "pct_peak": round(100.0 * tflops / M5_MAX_PEAK_TFLOPS, 1),
            "gpu_watts": round(watts, 2) if not np.isnan(watts) else None,
            "mj_per_1k_tok": round(mj_per_1k, 2) if not np.isnan(mj_per_1k) else None,
        }

    # 2c. Benchmark C++20 NativeSiliconEngine across all seq_lens
    cpp_results: dict[int, dict[str, Any]] = {}
    try:
        cpp_engine = NativeSiliconEngine(mlx_model)
        for L in seq_lens:
            toks = base_toks[:L]
            iters = 5 if L <= 1024 else 3
            # Warmup
            cpp_engine.generate_greedy_b1(toks, max_new_tokens=1)
            tel.begin()
            secs = []
            for _ in range(iters):
                _, st = cpp_engine.generate_greedy_b1(toks, max_new_tokens=1)
                secs.append(float(st["prefill_seconds"]))
            watts = tel.end()
            avg_sec = float(np.mean(secs))
            flops = _prefill_flops(cfg, L)
            tflops = flops / avg_sec / 1e12
            tok_s = L / avg_sec
            mj_per_1k = (watts * avg_sec * 1e3) * (1000.0 / L) if not np.isnan(watts) else float("nan")
            cpp_results[L] = {
                "ms": round(avg_sec * 1e3, 2),
                "prefill_tok_s": round(tok_s, 1),
                "tflops": round(tflops, 2),
                "pct_peak": round(100.0 * tflops / M5_MAX_PEAK_TFLOPS, 1),
                "gpu_watts": round(watts, 2) if not np.isnan(watts) else None,
                "mj_per_1k_tok": round(mj_per_1k, 2) if not np.isnan(mj_per_1k) else None,
            }
        del cpp_engine
    except Exception as exc:
        print(f"  [WARN] NativeSiliconEngine benchmark failed for {model_name}: {exc}")

    del mlx_model, tokenizer
    _free()

    # Combine table
    rows = []
    for L in seq_lens:
        m4 = m4_results[L]
        ml = mlx_results[L]
        cp = cpp_results.get(L)
        sp_mlx = round(ml["ms"] / m4["ms"], 3) if m4["ms"] > 0 else None
        sp_cpp = round(cp["ms"] / m4["ms"], 3) if (cp and m4["ms"] > 0) else None
        rows.append({
            "L": L,
            "metal4_v4": m4,
            "stock_mlx": ml,
            "native_silicon_engine": cp,
            "metal4_vs_mlx_speedup": sp_mlx,
            "metal4_vs_cpp_engine_speedup": sp_cpp,
        })
        cp_str = f" | C++Engine={cp['ms']:6.2f}ms ({cp['prefill_tok_s']:7.1f} tok/s)" if cp else ""
        print(
            f"  L={L:4d}: M4={m4['ms']:6.2f}ms ({m4['prefill_tok_s']:7.1f} tok/s, {m4['tflops']:5.2f} TF, {m4['gpu_watts']}W, {m4['mj_per_1k_tok']}mJ/1k) "
            f"| MLX={ml['ms']:6.2f}ms ({ml['prefill_tok_s']:7.1f} tok/s, {ml['tflops']:5.2f} TF, {ml['gpu_watts']}W)"
            f"{cp_str} -> M4/MLX={sp_mlx:.2f}x"
        )

    return {
        "model": model_name,
        "layers": cfg["num_hidden_layers"],
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "metal4_load_sec": round(m4_load_sec, 3),
        "parity_L128": parity,
        "prefill": rows,
    }


def _save_report(report: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))


def main() -> None:
    rt = Metal4V4Runtime()
    tel = Telemetry()
    report: dict[str, Any] = {
        "meta": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": rt.device_name,
            "mlx_device": mx.device_info().get("device_name"),
            "architecture": mx.device_info().get("architecture"),
            "mlx_version": mx.__version__,
            "peak_fp16_tflops_1n": M5_MAX_PEAK_TFLOPS,
            "runtime": "native/libmetal4_v4.dylib (Pure C++20/ObjC++ Metal 4 MPP matmul2d, 1 MTLCommandBuffer, 0 MLX)",
        },
        "isolated_kernels": {},
        "models": {},
    }

    report["isolated_kernels"] = bench_isolated_kernels(rt)
    _save_report(report)

    seq_lens = [128, 512, 1024, 2048]
    for model_name in ["Llama-3.2-1B-Instruct-4bit", "Qwen2.5-7B-Instruct-4bit"]:
        report["models"][model_name] = bench_model_prefill(rt, tel, model_name, seq_lens)
        _save_report(report)

    tel.close()
    rt.close()
    print(f"\nSaved full benchmark report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
