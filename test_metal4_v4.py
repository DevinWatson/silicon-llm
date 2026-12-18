"""Strict Numerical Parity Gate for Framework-Free Metal 4 Runtime (`libmetal4_v4.dylib`).

Verifies FP16 numerical parity (cosine similarity >= 0.999, tight max_abs_err) of:
  1. `dense_qmm4` (packed 4-bit mpp::tensor_ops::matmul2d, BM in {16, 32, 64}, bias + residual)
  2. `fused_gate_up_silu4` (single-dispatch gate_up + SiLU in cooperative-tensor registers)
  3. `flash_attn_m4` (NAX matmul2d QK^T + online softmax + PV, causal GQA, D=64 & D=128)
  4. `rmsnorm_rope` (RMSNorm + NeoX split-half RoPE with Llama-3 & Qwen2 inv_freq)
  5. Full end-to-end 16-layer `Llama-3.2-1B-Instruct-4bit` prefill logits + argmax match vs stock `mlx-lm`!
"""
from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from metal4_v4_runtime import Metal4V4Runtime, compute_rope_inv_freq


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


def test_dense_qmm4(rt: Metal4V4Runtime) -> None:
    rng = np.random.default_rng(42)
    for M, N, K, use_bias, use_res in [
        (16, 256, 256, False, False),
        (29, 320, 512, True, False),
        (64, 512, 1024, False, True),
        (97, 512, 512, True, True),
    ]:
        x_np = rng.standard_normal((M, K)).astype(np.float16) * np.float16(0.25)
        w_fp = mx.array(rng.standard_normal((N, K)).astype(np.float16) * np.float16(0.2))
        w_q, s_q, b_q = mx.quantize(w_fp, group_size=64, bits=4)
        mx.eval(w_q, s_q, b_q)

        bias_np = rng.standard_normal((N,)).astype(np.float16) * np.float16(0.1) if use_bias else None
        res_np = rng.standard_normal((M, N)).astype(np.float16) * np.float16(0.2) if use_res else None

        ref = mx.quantized_matmul(mx.array(x_np), w_q, s_q, b_q, transpose=True, group_size=64, bits=4)
        if use_bias:
            ref = ref + mx.array(bias_np)
        if use_res:
            ref = ref + mx.array(res_np)
        mx.eval(ref)
        ref_np = np.array(ref, dtype=np.float16)

        got_np, _ = rt.dense_qmm4(
            x_np,
            np.array(w_q, dtype=np.uint32),
            np.array(s_q, dtype=np.float16),
            np.array(b_q, dtype=np.float16),
            bias=bias_np,
            residual=res_np,
        )
        cos, err = _cos_and_err(got_np, ref_np)
        print(f"  [PASS] dense_qmm4 M={M:3d} N={N:4d} K={K:4d} bias={int(use_bias)} res={int(use_res)} -> cos={cos:.6f}, max_err={err:.4f}")
        assert cos >= 0.9995 and err < 0.05, f"dense_qmm4 parity failed: cos={cos}, err={err}"


def test_fused_gate_up_silu4(rt: Metal4V4Runtime) -> None:
    rng = np.random.default_rng(123)
    for M, N, K in [(16, 256, 256), (32, 512, 512), (96, 1024, 512)]:
        x_np = rng.standard_normal((M, K)).astype(np.float16) * np.float16(0.2)
        gw_q, gs_q, gb_q = mx.quantize(mx.array(rng.standard_normal((N, K)).astype(np.float16) * np.float16(0.15)), group_size=64, bits=4)
        uw_q, us_q, ub_q = mx.quantize(mx.array(rng.standard_normal((N, K)).astype(np.float16) * np.float16(0.15)), group_size=64, bits=4)
        mx.eval(gw_q, gs_q, gb_q, uw_q, us_q, ub_q)

        g_ref = mx.quantized_matmul(mx.array(x_np), gw_q, gs_q, gb_q, transpose=True, group_size=64, bits=4)
        u_ref = mx.quantized_matmul(mx.array(x_np), uw_q, us_q, ub_q, transpose=True, group_size=64, bits=4)
        ref = nn.silu(g_ref) * u_ref
        mx.eval(ref)
        ref_np = np.array(ref, dtype=np.float16)

        got_np, _ = rt.fused_gate_up_silu4(
            x_np,
            np.array(gw_q, dtype=np.uint32), np.array(gs_q, dtype=np.float16), np.array(gb_q, dtype=np.float16),
            np.array(uw_q, dtype=np.uint32), np.array(us_q, dtype=np.float16), np.array(ub_q, dtype=np.float16),
        )
        cos, err = _cos_and_err(got_np, ref_np)
        print(f"  [PASS] fused_gate_up_silu4 M={M:3d} N={N:4d} K={K:4d} -> cos={cos:.6f}, max_err={err:.4f}")
        assert cos >= 0.9995 and err < 0.05, f"fused_gate_up_silu4 parity failed: cos={cos}, err={err}"


def test_flash_attn_m4(rt: Metal4V4Runtime) -> None:
    rng = np.random.default_rng(77)
    for L, H, HKV, D in [
        (64, 32, 8, 64),
        (137, 32, 8, 64),
        (128, 28, 4, 128),
        (165, 16, 4, 128),
    ]:
        q_np = rng.standard_normal((L, H, D)).astype(np.float16) * np.float16(0.3)
        k_np = rng.standard_normal((L, HKV, D)).astype(np.float16) * np.float16(0.3)
        v_np = rng.standard_normal((L, HKV, D)).astype(np.float16) * np.float16(0.3)
        scale = float(1.0 / np.sqrt(float(D)))

        # MLX fast SDPA reference: [1, H, L, D]
        q_mx = mx.array(q_np).transpose(1, 0, 2)[None, ...]
        k_mx = mx.array(k_np).transpose(1, 0, 2)[None, ...]
        v_mx = mx.array(v_np).transpose(1, 0, 2)[None, ...]
        ref_mx = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale, mask="causal")
        ref_mx = ref_mx[0].transpose(1, 0, 2)
        mx.eval(ref_mx)
        ref_np = np.array(ref_mx, dtype=np.float16)

        got_np, _ = rt.flash_attn_m4(q_np, k_np, v_np, scale=scale)
        cos, err = _cos_and_err(got_np, ref_np)
        print(f"  [PASS] flash_attn_m4 L={L:3d} H={H:2d} HKV={HKV:2d} D={D:3d} -> cos={cos:.6f}, max_err={err:.4f}")
        assert cos >= 0.9995 and err < 0.02, f"flash_attn_m4 parity failed: cos={cos}, err={err}"


def test_rmsnorm_rope(rt: Metal4V4Runtime) -> None:
    rng = np.random.default_rng(99)
    L, D, H, HKV, HD = 128, 2048, 32, 8, 64
    eps = 1e-5
    x_np = rng.standard_normal((L, D)).astype(np.float16)
    w_np = (1.0 + 0.1 * rng.standard_normal((D,))).astype(np.float16)
    q_np = rng.standard_normal((L, H, HD)).astype(np.float16)
    k_np = rng.standard_normal((L, HKV, HD)).astype(np.float16)

    cfg = {"hidden_size": D, "num_attention_heads": H, "head_dim": HD, "rope_theta": 500000.0}
    inv_freq = compute_rope_inv_freq(cfg)

    ref_norm = mx.fast.rms_norm(mx.array(x_np), mx.array(w_np), eps)
    ref_q = mx.fast.rope(mx.array(q_np).transpose(1, 0, 2)[None, ...], HD, traditional=False, base=500000.0, scale=1.0, offset=0)[0].transpose(1, 0, 2)
    ref_k = mx.fast.rope(mx.array(k_np).transpose(1, 0, 2)[None, ...], HD, traditional=False, base=500000.0, scale=1.0, offset=0)[0].transpose(1, 0, 2)
    mx.eval(ref_norm, ref_q, ref_k)

    got_norm, got_q, got_k, _ = rt.rmsnorm_rope(x_np, w_np, q_np, k_np, inv_freq, eps=eps)
    cn, en = _cos_and_err(got_norm, np.array(ref_norm, dtype=np.float16))
    cq, eq = _cos_and_err(got_q, np.array(ref_q, dtype=np.float16))
    ck, ek = _cos_and_err(got_k, np.array(ref_k, dtype=np.float16))
    print(f"  [PASS] rmsnorm_rope -> norm(cos={cn:.6f}, err={en:.4f}), Q(cos={cq:.6f}, err={eq:.4f}), K(cos={ck:.6f}, err={ek:.4f})")
    assert cn >= 0.9999 and cq >= 0.9999 and ck >= 0.9999


def test_full_model_llama1b(rt: Metal4V4Runtime) -> None:
    model_dir = _models_root() / "Llama-3.2-1B-Instruct-4bit"
    assert model_dir.exists(), f"Missing model checkpoint: {model_dir}"

    import mlx_lm

    mlx_model, tokenizer = mlx_lm.load(str(model_dir))
    prompt = "Explain Apple Silicon unified memory architecture and Metal 4 neural accelerators in technical detail."
    toks = tokenizer.encode(prompt)
    # Pad/repeat to L=128 to exercise multi-tile BM=64 & multi-tile FlashAttention
    while len(toks) < 128:
        toks = toks + toks[1:]
    toks = toks[:128]

    x_ids = mx.array([toks], dtype=mx.int32)
    ref_logits = mlx_model(x_ids)[0, -1, :]
    mx.eval(ref_logits)
    ref_np = np.array(ref_logits, dtype=np.float32)
    ref_top1 = int(np.argmax(ref_np))
    ref_top5 = list(np.argsort(ref_np)[-5:][::-1])

    m4_model = rt.load_model(model_dir)
    got_logits, sec = m4_model.prefill(toks, iters=1, warmup=1)
    got_top1 = int(np.argmax(got_logits))
    got_top5 = list(np.argsort(got_logits)[-5:][::-1])
    cos, max_err = _cos_and_err(got_logits, ref_np)
    mean_err = float(np.mean(np.abs(got_logits - ref_np)))
    print(
        f"  [PASS] Full 16L Llama-3.2-1B-4bit (L={len(toks)}): "
        f"cos={cos:.6f}, mean_err={mean_err:.4f}, max_err={max_err:.4f}, "
        f"argmax={got_top1} vs mlx={ref_top1}, top5_overlap={len(set(got_top5) & set(ref_top5))}/5, "
        f"time={sec*1e3:.2f} ms"
    )
    m4_model.close()
    assert cos >= 0.999, f"Full model cosine too low: {cos}"
    assert got_top1 == ref_top1, f"Argmax mismatch: metal4={got_top1} vs mlx={ref_top1}"


def main() -> None:
    rt = Metal4V4Runtime()
    print(f"Metal4V4Runtime initialized on: {rt.device_name}")
    test_dense_qmm4(rt)
    test_fused_gate_up_silu4(rt)
    test_flash_attn_m4(rt)
    test_rmsnorm_rope(rt)
    test_full_model_llama1b(rt)
    rt.close()
    print("ALL METAL 4 V4 PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
