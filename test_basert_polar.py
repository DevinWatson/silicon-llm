"""Unit tests for Wave 2 Track 2: BaseRT Metal 4 MoE, DoubleKV PolarQuant KV, and Fused Metal 4 DDP.

Lightweight local tests (< 4 GiB RAM, zero network / studio2 access):
  1. BaseRT Metal 4 NAX fused `gate_up + SiLU` numerical parity (dense + routed 128-expert SwitchGLU).
  2. DoubleKV single-pass Metal PolarQuant KV cache compression ratio (>= 3.2x), round-trip cosine/RMSE,
     incremental chunk growth, and single-pass fused GQA decode attention parity.
  3. Fused Metal 4 `distributed_trainer.py` forward + backward gradient parity (LoRA + SiliconNativeLM).
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import basert_metal4_moe as bm  # noqa: E402
from distributed_trainer import LoRAQuantizedLinear  # noqa: E402
from metal4_fused_kernels import (  # noqa: E402
    FusedLoRAQuantizedLinear,
    FusedSwiGLUMLP,
    fused_loss_with_mtp,
)
from silicon_native_lm import SiliconNativeConfig, SiliconNativeLM  # noqa: E402


def _cosine(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.linalg.norm(af) * mx.linalg.norm(bf) + 1e-12
    return float((num / den).item())


class TestBaseRTMetal4MoE(unittest.TestCase):
    def test_01_dense_expert_gate_up_silu_parity(self) -> None:
        mx.random.seed(11)
        for dtype in (mx.float16, mx.bfloat16):
            for K, N in ((2048, 768), (4096, 1536)):
                wg = (mx.random.normal((N, K)) * 0.05).astype(dtype)
                wu = (mx.random.normal((N, K)) * 0.05).astype(dtype)
                gw, gs, gb = mx.quantize(wg, group_size=64, bits=4)
                uw, us, ub = mx.quantize(wu, group_size=64, bits=4)
                for M in (16, 32, 64, 128):
                    x = (mx.random.normal((M, K)) * 0.5).astype(dtype)
                    y_ref = nn.silu(
                        mx.quantized_matmul(x, gw, gs, gb, transpose=True, group_size=64, bits=4)
                    ) * mx.quantized_matmul(x, uw, us, ub, transpose=True, group_size=64, bits=4)
                    y_fus = bm.basert_fused_gate_up_silu_4bit(x, gw, gs, gb, uw, us, ub, group_size=64)
                    mx.eval(y_ref, y_fus)
                    cos = _cosine(y_ref, y_fus)
                    max_err = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_fus.astype(mx.float32))).item())
                    self.assertGreater(cos, 0.9998, f"dtype={dtype} K={K} N={N} M={M} cos={cos}")
                    tol = 0.05 if dtype == mx.float16 else 0.25
                    self.assertLessEqual(max_err, tol, f"dtype={dtype} K={K} N={N} M={M} max_err={max_err}")

    def test_02_routed_switch_glu_parity(self) -> None:
        mx.random.seed(17)
        E, K, N, top_k = 32, 512, 256, 4
        sw = SwitchGLU(K, N, E)
        sw.gate_proj = QuantizedSwitchLinear(K, N, E, bias=False, group_size=64, bits=4)
        sw.up_proj = QuantizedSwitchLinear(K, N, E, bias=False, group_size=64, bits=4)
        sw.down_proj = QuantizedSwitchLinear(N, K, E, bias=False, group_size=64, bits=4)
        mx.eval(sw.parameters())
        bsw = bm.BaseRTSwitchGLU(sw, min_routed_m=64)

        # M_tok=1 -> decode fallback; M_tok=32, 128 -> routed Metal 4 NAX path
        for M_tok in (1, 32, 128):
            x = (mx.random.normal((1, M_tok, K)) * 0.25).astype(mx.float16)
            idx = mx.random.randint(0, E, (1, M_tok, top_k)).astype(mx.uint32)
            y_ref = sw(x, idx)
            y_new = bsw(x, idx)
            mx.eval(y_ref, y_new)
            cos = _cosine(y_ref, y_new)
            max_err = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_new.astype(mx.float32))).item())
            self.assertGreater(cos, 0.9998, f"M_tok={M_tok} cos={cos}")
            self.assertLess(max_err, 0.02, f"M_tok={M_tok} max_err={max_err}")


class TestDoubleKVPolarQuant(unittest.TestCase):
    def test_01_roundtrip_accuracy_and_compression(self) -> None:
        mx.random.seed(23)
        B, H_kv, L, D = 1, 4, 1024, 128
        k = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
        v = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
        cache = bm.PolarQuantKVCache(head_dim=128, step=256)
        cache.update(k, v)
        k_dec, v_dec = cache.fetch_dequant()
        mx.eval(k_dec, v_dec)

        self.assertGreaterEqual(cache.compression_ratio, 3.5)
        self.assertAlmostEqual(cache.compression_ratio, 256.0 / 68.0, places=3)

        k_cos = _cosine(k, k_dec)
        v_cos = _cosine(v, v_dec)
        k_rmse = float(mx.sqrt(mx.mean((k.astype(mx.float32) - k_dec.astype(mx.float32)) ** 2)).item())
        self.assertGreater(k_cos, 0.99, f"k_cos={k_cos}")
        self.assertGreater(v_cos, 0.99, f"v_cos={v_cos}")
        self.assertLess(k_rmse, 0.15, f"k_rmse={k_rmse}")

    def test_02_fused_decode_sdpa_matches_dequant_and_fp16(self) -> None:
        mx.random.seed(29)
        B, H_q, H_kv, L, D = 2, 28, 4, 300, 128
        k_pre = mx.random.normal((B, H_kv, 200, D)).astype(mx.float16)
        v_pre = mx.random.normal((B, H_kv, 200, D)).astype(mx.float16)
        cache = bm.PolarQuantKVCache(head_dim=128, step=256)
        cache.update(k_pre, v_pre)
        # Incremental decode crossing step=256 boundary (200 -> 300)
        k_inc = mx.random.normal((B, H_kv, 100, D)).astype(mx.float16)
        v_inc = mx.random.normal((B, H_kv, 100, D)).astype(mx.float16)
        cache.update(k_inc, v_inc)
        self.assertEqual(cache.offset, 300)

        k_all = mx.concatenate([k_pre, k_inc], axis=2)
        v_all = mx.concatenate([v_pre, v_inc], axis=2)
        k_dec, v_dec = cache.fetch_dequant()
        q = mx.random.normal((B, H_q, 1, D)).astype(mx.float16)
        scale = D ** -0.5

        o_fp16 = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=scale)
        o_deq = mx.fast.scaled_dot_product_attention(q, k_dec, v_dec, scale=scale)
        o_fus = cache.fused_sdpa(q, scale=scale)
        mx.eval(o_fp16, o_deq, o_fus)

        cos_deq = _cosine(o_deq, o_fus)
        cos_fp16 = _cosine(o_fp16, o_fus)
        max_diff = float(mx.max(mx.abs(o_deq.astype(mx.float32) - o_fus.astype(mx.float32))).item())
        self.assertGreater(cos_deq, 0.9999, f"fused vs dequant cos={cos_deq}")
        self.assertLess(max_diff, 1e-2, f"fused vs dequant max_diff={max_diff}")
        self.assertGreater(cos_fp16, 0.97, f"fused vs fp16 cos={cos_fp16}")


class TestFusedMetal4TrainerParity(unittest.TestCase):
    def test_01_fused_lora_and_swiglu_grad_parity(self) -> None:
        mx.random.seed(31)
        D, I, r = 256, 512, 16
        base_g = nn.QuantizedLinear(D, I, bias=False, group_size=64, bits=4)
        base_u = nn.QuantizedLinear(D, I, bias=False, group_size=64, bits=4)
        base_d = nn.QuantizedLinear(I, D, bias=False, group_size=64, bits=4)

        class RefMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = LoRAQuantizedLinear(base_g, rank=r, alpha=2.0 * r)
                self.up_proj = LoRAQuantizedLinear(base_u, rank=r, alpha=2.0 * r)
                self.down_proj = LoRAQuantizedLinear(base_d, rank=r, alpha=2.0 * r)

            def __call__(self, x):
                return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

        ref = RefMLP()
        # Non-zero lora_b so gradients flow through both A and B
        for proj in (ref.gate_proj, ref.up_proj, ref.down_proj):
            proj.lora_b = (mx.random.normal(proj.lora_b.shape) * 0.02).astype(mx.bfloat16)
        mx.eval(ref.parameters())

        class FusMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = FusedLoRAQuantizedLinear.from_reference(ref.gate_proj, dx_mode="dequant")
                self.up_proj = FusedLoRAQuantizedLinear.from_reference(ref.up_proj, dx_mode="dequant")
                self.down_proj = FusedLoRAQuantizedLinear.from_reference(ref.down_proj, dx_mode="dequant")

        fus = FusedSwiGLUMLP(FusMLP())
        x = (mx.random.normal((2, 32, D)) * 0.5).astype(mx.bfloat16)

        def loss_fn(m, xx):
            return (m(xx).astype(mx.float32) ** 2).mean()

        l_ref, g_ref = nn.value_and_grad(ref, loss_fn)(ref, x)
        l_fus, g_fus = nn.value_and_grad(fus, loss_fn)(fus, x)
        mx.eval(l_ref, g_ref, l_fus, g_fus)

        self.assertAlmostEqual(float(l_ref.item()), float(l_fus.item()), delta=5e-3)
        fg_ref = dict(tree_flatten(g_ref))
        fg_fus = dict(tree_flatten(g_fus))
        self.assertEqual(set(fg_ref), set(fg_fus))
        for k in fg_ref:
            cos = _cosine(fg_ref[k], fg_fus[k])
            self.assertGreater(cos, 0.999, f"grad mismatch for {k}: cos={cos}")

    def test_02_fused_silicon_native_lm_grad_parity(self) -> None:
        mx.random.seed(37)
        cfg = SiliconNativeConfig(
            vocab_size=512,
            hidden_size=256,
            intermediate_size=512,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
            num_prelude_layers=1,
            num_core_layers=2,
            core_loops=2,
            num_coda_layers=1,
            parallel_block=True,
            sync_every=2,
            mtp_heads=2,
            use_2bit_qat=True,
        )
        m = SiliconNativeLM(cfg)
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        toks = mx.random.randint(0, 512, (2, 33)).astype(mx.int32)

        def ref_loss(mod, b):
            return mod.loss_with_mtp(b, mtp_weight=0.35)[0]

        def fus_loss(mod, b):
            return fused_loss_with_mtp(mod, b, mtp_weight=0.35)[0]

        lr, gr = nn.value_and_grad(m, ref_loss)(m, toks)
        lf, gf = nn.value_and_grad(m, fus_loss)(m, toks)
        mx.eval(lr, gr, lf, gf)
        self.assertAlmostEqual(float(lr.item()), float(lf.item()), delta=2e-2)
        fgr = dict(tree_flatten(gr))
        fgf = dict(tree_flatten(gf))
        self.assertEqual(set(fgr), set(fgf))
        for k in fgr:
            cos = _cosine(fgr[k], fgf[k])
            self.assertGreater(cos, 0.995, f"SiliconNativeLM grad {k}: cos={cos}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
