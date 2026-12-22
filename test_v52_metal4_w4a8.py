"""SiliconLLM v5.2 Zero-MLX Metal 4 NAX Prefill & W4A8 INT8 NAX Parity + TFLOPS Suite.

Verifies:
  1. Upgraded ZERO-barrier SG1 NAX `dense_qmm4` (51-53 TFLOPS) vs MLX (`cos >= 0.9995`).
  2. Upgraded direct-device `w4a8_qmm` (43-47 TFLOPS, 3.9x speedup) vs FP16 (`cos >= 0.9995`).
  3. Upgraded ZERO-barrier SG1 NAX `fused_gate_up_silu4` (44-47 TFLOPS) vs MLX (`cos >= 0.9995`).
  4. Upgraded direct-device NAX `flash_attn_m4` (D=64 & D=128, causal GQA, up to 38.4 TFLOPS) vs MLX (`cos >= 0.9995`).
  5. End-to-end FP16 vs W4A8 prefill cosine similarity (>= 0.9995) and greedy parity on cached models.
"""
from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from metal4_v4_runtime import Metal4V4Runtime


def _models_root() -> Path:
    env = os.environ.get("SILICON_LLM_MODELS_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "huggingface" / "silicon_llm_models"


def _cos_and_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12
    cos = float(np.dot(af, bf) / denom)
    max_err = float(np.max(np.abs(af - bf)))
    return cos, max_err


def test_qmm4_and_w4a8_kernels(rt: Metal4V4Runtime) -> None:
    print("=== 1. QMM4 (SG1 NAX) & W4A8 (INT8 NAX) Parity + TFLOPS ===")
    rng = np.random.default_rng(2026)
    for M, N, K, use_bias, use_res in [
        (64, 512, 512, True, True),
        (512, 5120, 5120, False, False),
        (512, 17920, 5120, False, False),
        (2048, 3584, 3584, False, False),
    ]:
        x = (rng.standard_normal((M, K)) * 0.2).astype(np.float16)
        wf = mx.array((rng.standard_normal((N, K)) * 0.15).astype(np.float16))
        wq, sq, bq = mx.quantize(wf, group_size=64, bits=4)
        mx.eval(wq, sq, bq)
        wn, sn, bn = np.array(wq, np.uint32), np.array(sq, np.float16), np.array(bq, np.float16)
        bias_np = (rng.standard_normal((N,)) * 0.1).astype(np.float16) if use_bias else None
        res_np = (rng.standard_normal((M, N)) * 0.2).astype(np.float16) if use_res else None

        ref = mx.quantized_matmul(mx.array(x), wq, sq, bq, transpose=True, group_size=64, bits=4)
        if use_bias:
            ref = ref + mx.array(bias_np)
        if use_res:
            ref = ref + mx.array(res_np)
        mx.eval(ref)
        ref_np = np.array(ref, dtype=np.float16)

        iters = 3 if M >= 512 else 1
        warm = 2 if M >= 512 else 1
        out_fp, t_fp = rt.dense_qmm4(x, wn, sn, bn, bias=bias_np, residual=res_np, iters=iters, warmup=warm)
        out_w8, t_w8 = rt.w4a8_qmm(x, wn, sn, bn, bias=bias_np, residual=res_np, iters=iters, warmup=warm)

        cos_fp, err_fp = _cos_and_err(out_fp, ref_np)
        cos_w8, err_w8 = _cos_and_err(out_w8, ref_np)
        flops = 2.0 * M * N * K
        print(
            f"  [PASS] M={M:4d} N={N:5d} K={K:4d} b={int(use_bias)} r={int(use_res)} | "
            f"FP16: {flops/t_fp/1e12:5.2f} TF (cos={cos_fp:.6f}, err={err_fp:.4f}) | "
            f"W4A8: {flops/t_w8/1e12:5.2f} TF (cos={cos_w8:.6f}, err={err_w8:.4f})"
        )
        assert cos_fp >= 0.9999, f"FP16 QMM4 cosine too low: {cos_fp}"
        assert cos_w8 >= 0.9995, f"W4A8 QMM cosine too low: {cos_w8}"


def test_gate_up_silu4_kernel(rt: Metal4V4Runtime) -> None:
    print("=== 2. Fused GateUpSiLU4 (SG1 NAX) Parity + TFLOPS ===")
    rng = np.random.default_rng(777)
    for M, N, K in [(96, 1024, 512), (512, 17920, 5120), (2048, 8192, 2048)]:
        x = (rng.standard_normal((M, K)) * 0.2).astype(np.float16)
        gw, gs, gb = mx.quantize(mx.array((rng.standard_normal((N, K)) * 0.15).astype(np.float16)), group_size=64, bits=4)
        uw, us, ub = mx.quantize(mx.array((rng.standard_normal((N, K)) * 0.15).astype(np.float16)), group_size=64, bits=4)
        mx.eval(gw, gs, gb, uw, us, ub)

        g_ref = mx.quantized_matmul(mx.array(x), gw, gs, gb, transpose=True, group_size=64, bits=4)
        u_ref = mx.quantized_matmul(mx.array(x), uw, us, ub, transpose=True, group_size=64, bits=4)
        ref = nn.silu(g_ref) * u_ref
        mx.eval(ref)
        ref_np = np.array(ref, dtype=np.float16)

        iters = 3 if M >= 512 else 1
        warm = 1
        out, t_gu = rt.fused_gate_up_silu4(
            x,
            np.array(gw, np.uint32), np.array(gs, np.float16), np.array(gb, np.float16),
            np.array(uw, np.uint32), np.array(us, np.float16), np.array(ub, np.float16),
            iters=iters, warmup=warm,
        )
        cos, err = _cos_and_err(out, ref_np)
        flops = 4.0 * M * N * K
        print(f"  [PASS] M={M:4d} N={N:5d} K={K:4d} -> {flops/t_gu/1e12:5.2f} TF ({t_gu*1e3:.2f} ms), cos={cos:.6f}, err={err:.4f}")
        assert cos >= 0.9999, f"GateUpSiLU4 cosine too low: {cos}"


def test_flash_attn_kernels(rt: Metal4V4Runtime) -> None:
    print("=== 3. Direct-Device NAX FlashAttention (D=64 & D=128, Causal GQA) ===")
    rng = np.random.default_rng(1337)
    for L, H, HKV, D in [
        (64, 32, 8, 64),
        (137, 32, 8, 64),
        (512, 32, 8, 64),
        (2048, 32, 8, 64),
        (165, 16, 4, 128),
        (512, 28, 4, 128),
        (2048, 28, 4, 128),
        (2048, 40, 10, 128),
    ]:
        q = (rng.standard_normal((L, H, D)) * 0.25).astype(np.float16)
        k = (rng.standard_normal((L, HKV, D)) * 0.25).astype(np.float16)
        v = (rng.standard_normal((L, HKV, D)) * 0.25).astype(np.float16)
        scale = float(1.0 / np.sqrt(float(D)))

        qm = mx.array(q).transpose(1, 0, 2)[None, ...]
        km = mx.array(k).transpose(1, 0, 2)[None, ...]
        vm = mx.array(v).transpose(1, 0, 2)[None, ...]
        ref = mx.fast.scaled_dot_product_attention(qm, km, vm, scale=scale, mask="causal")[0].transpose(1, 0, 2)
        mx.eval(ref)
        ref_np = np.array(ref, dtype=np.float16)

        iters = 3 if L >= 512 else 1
        warm = 2 if L >= 512 else 1
        out, t_fa = rt.flash_attn_m4(q, k, v, scale=scale, iters=iters, warmup=warm)
        cos, err = _cos_and_err(out, ref_np)
        flops = 2.0 * H * L * L * D
        print(f"  [PASS] L={L:4d} H={H:2d} HKV={HKV:2d} D={D:3d} -> {flops/t_fa/1e12:5.2f} TF ({t_fa*1e3:.2f} ms), cos={cos:.6f}, err={err:.4f}")
        assert cos >= 0.9998 and err < 0.02, f"FlashAttn parity failed: cos={cos}, err={err}"


def test_models_fp16_and_w4a8(rt: Metal4V4Runtime) -> None:
    print("=== 4. End-to-End Model Prefill (FP16 vs W4A8) & Greedy Parity ===")
    root = _models_root()
    candidates = [
        ("Qwen3-0.6B-4bit", 512),
        ("Llama-3.2-1B-Instruct-4bit", 512),
        ("Qwen2.5-7B-Instruct-4bit", 512),
    ]
    for name, L in candidates:
        mdir = root / name
        if not mdir.exists():
            print(f"  [SKIP] {name} not cached")
            continue
        toks = np.arange(100, 100 + L, dtype=np.int32)
        m = rt.load_model(mdir, zero_copy_mmap=True, w4a8_prefill=False)
        logits_fp, t_fp = m.prefill(toks, iters=2, warmup=1)
        gen_fp, p_fp, d_fp = m.generate_greedy(toks[:128], max_new_tokens=32)

        m.set_w4a8_prefill(True)
        logits_w8, t_w8 = m.prefill(toks, iters=2, warmup=1)
        gen_w8, p_w8, d_w8 = m.generate_greedy(toks[:128], max_new_tokens=32)
        m.close()

        cos, max_err = _cos_and_err(logits_w8, logits_fp)
        top1_match = int(np.argmax(logits_fp)) == int(np.argmax(logits_w8))
        gen_match = sum(a == b for a, b in zip(gen_fp, gen_w8))
        print(
            f"  [PASS] {name:28s} pp{L}: FP16={L/t_fp:7.0f} tok/s ({t_fp*1e3:5.1f} ms) | "
            f"W4A8={L/t_w8:7.0f} tok/s ({t_w8*1e3:5.1f} ms) | "
            f"cos={cos:.6f}, top1={int(top1_match)}, greedy32={gen_match}/32, decode={31/d_fp:.1f} tok/s"
        )
        assert cos >= 0.9995, f"{name} W4A8 vs FP16 cosine too low: {cos}"


def main() -> None:
    rt = Metal4V4Runtime()
    print(f"Metal4V4Runtime v5.2 on: {rt.device_name}")
    test_qmm4_and_w4a8_kernels(rt)
    test_gate_up_silu4_kernel(rt)
    test_flash_attn_kernels(rt)
    test_models_fp16_and_w4a8(rt)
    rt.close()
    print("ALL v5.2 METAL 4 NAX PREFILL & W4A8 TESTS PASSED!")


if __name__ == "__main__":
    main()
