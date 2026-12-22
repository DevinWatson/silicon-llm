"""Automated verification suite for SiliconLLM v5.3.0 hardware & compiler breakthroughs:
  1. `_set_module_call` dynamic subclass dunder dispatch (`1 + w` CenteredRMSNorm parity & `isinstance` preservation)
  2. `_SiliconFusedMultiLinear` (2..5-way sibling QMM fusion) & `_normalize_bf16_affine_scales` (`f32 -> bf16` scale parity)
  3. `BaseRTSwitchGLU` `GeGLU` + `group_size=128` (`Gemma-4-26B-A4B`) parity vs reference `SwitchGLU`
  4. `SiliconUniversalCompiler.generate_greedy` Prefix-Gated Triggered-Lookahead (`RotatingKVCache` O(1) trim & Hybrid `ArraysCache` zero-copy snapshot bit-exact greedy parity vs `L=1`)
  5. Native zero-proxy `_SiliconGGUFZayaTransformer` (`arch == "zaya1"`) causal prefill vs token-by-token cache decode parity
  6. `ContinuousBatchScheduler` `C=1` work-conserving `_single_caches` (`[KVCache]`) + dynamic `C=1 -> C=2` batch promotion parity
  7. Zero-MLX Metal 4 (`libmetal4_v4.dylib`) Multi-Query Split-KV Triggered-Lookahead bit-exact greedy parity vs pure `L=1`
"""
from __future__ import annotations

import os
from pathlib import Path
import time
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class _DummyCenteredRMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = mx.random.normal((dims,)).astype(mx.bfloat16) * 0.1
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        wf = 1.0 + self.weight.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps) * wf
        return y.astype(x.dtype)


class CenteredRMSNorm(_DummyCenteredRMSNorm):
    pass


class _GeGLU(nn.Module):
    def __call__(self, x_up: mx.array, x_gate: mx.array) -> mx.array:
        return nn.gelu_approx(x_gate) * x_up


class _SyntheticHybridRecurrentLM(nn.Module):
    """2-layer hybrid (`ArraysCache` recurrent + `RotatingKVCache` sliding window) test model."""

    def __init__(self, vocab_size: int = 128, dims: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dims)
        self.qkv = nn.Linear(dims, 3 * dims, bias=False)
        self.rec_proj = nn.Linear(dims, dims, bias=False)
        self.lm_head = nn.Linear(dims, vocab_size, bias=False)
        self._silicon_bind_stats = {"total_bound_ops": 1}

    def make_cache(self):
        from mlx_lm.models.cache import ArraysCache, RotatingKVCache

        return [ArraysCache(size=1), RotatingKVCache(max_size=64, keep=4)]

    def __call__(self, inputs: mx.array, cache=None) -> mx.array:
        h = self.embed(inputs)
        B, S, D = h.shape
        if cache is not None:
            rec_c, kv_c = cache[0], cache[1]
            st = rec_c[0] if rec_c[0] is not None else mx.zeros((B, 1, D), dtype=h.dtype)
            outs = []
            for t in range(S):
                xt = self.rec_proj(h[:, t : t + 1, :])
                st = 0.5 * st + xt
                outs.append(st)
            rec_c[0] = st
            h = h + mx.concatenate(outs, axis=1)

            qkv = self.qkv(h)
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = q.reshape(B, 2, S, D // 2)
            k = k.reshape(B, 2, S, D // 2)
            v = v.reshape(B, 2, S, D // 2)
            k_all, v_all = kv_c.update_and_fetch(k, v)
            mask = "causal" if S > 1 else None
            attn = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=(D // 2) ** -0.5, mask=mask)
            h = h + attn.transpose(0, 2, 1, 3).reshape(B, S, D)
        return self.lm_head(h)


class TestV53Breakthroughs(unittest.TestCase):
    def test_01_set_module_call_and_centered_rmsnorm_parity(self) -> None:
        from compiler.mlx_tracer import _bind_fast_norm_module

        mx.random.seed(7)
        mod = CenteredRMSNorm(128, eps=1e-6)
        x = mx.random.normal((2, 5, 128)).astype(mx.bfloat16)
        ref = mod(x)
        mx.eval(ref)

        stats = {"compiled_norms": 0}
        ok = _bind_fast_norm_module(mod, stats)
        self.assertTrue(ok)
        self.assertEqual(stats["compiled_norms"], 1)
        self.assertIsInstance(mod, CenteredRMSNorm)

        out = mod(x)
        mx.eval(out)
        rf = ref.astype(mx.float32)
        of = out.astype(mx.float32)
        diff = float(mx.max(mx.abs(rf - of)).item())
        cos = float((mx.sum(rf * of) / (mx.sqrt(mx.sum(rf * rf)) * mx.sqrt(mx.sum(of * of)))).item())
        self.assertLessEqual(diff, 4e-2)  # <= 1 bf16 ULP
        self.assertGreater(cos, 0.99999)

    def test_02_fused_multilinear_and_bf16_scale_normalization(self) -> None:
        from compiler.mlx_tracer import _fuse_sibling_qlinears, _normalize_bf16_affine_scales

        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = nn.RMSNorm(128)
                self.norm.weight = self.norm.weight.astype(mx.bfloat16)
                self.p0 = nn.Linear(128, 64, bias=False)
                self.p1 = nn.Linear(128, 32, bias=False)
                self.p2 = nn.Linear(128, 32, bias=False)
                self.p3 = nn.Linear(128, 16, bias=False)

        mx.random.seed(11)
        blk = _Block()
        nn.quantize(blk, group_size=64, bits=4)
        for name in ("p0", "p1", "p2", "p3"):
            ql = getattr(blk, name)
            ql.scales = ql.scales.astype(mx.float32)
            ql.biases = ql.biases.astype(mx.float32)
        mx.eval(blk.parameters())

        x = mx.random.normal((1, 3, 128)).astype(mx.bfloat16)
        refs = [getattr(blk, f"p{i}")(x) for i in range(4)]
        mx.eval(refs)

        changed = _normalize_bf16_affine_scales(blk)
        self.assertEqual(changed, 4)
        self.assertEqual(blk.p0.scales.dtype, mx.bfloat16)
        self.assertTrue(_fuse_sibling_qlinears(blk, ("p0", "p1", "p2", "p3")))

        outs = [getattr(blk, f"p{i}")(x) for i in range(4)]
        mx.eval(outs)
        for r, o in zip(refs, outs):
            self.assertEqual(o.dtype, mx.bfloat16)
            err = float(mx.max(mx.abs(r.astype(mx.float32) - o.astype(mx.float32))).item())
            self.assertLessEqual(err, 4e-2)

    def test_03_basert_switch_glu_geglu_gs128_parity(self) -> None:
        from basert_metal4_moe import BaseRTSwitchGLU
        from mlx_lm.models.switch_layers import SwitchGLU

        mx.random.seed(19)
        sw = SwitchGLU(256, 128, 8, activation=_GeGLU())
        nn.quantize(sw, group_size=128, bits=4)
        mx.eval(sw.parameters())

        x = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
        inds = mx.array([[[1, 5], [3, 0]]], dtype=mx.int32)
        ref = sw(x, inds)
        mx.eval(ref)

        brt = BaseRTSwitchGLU(sw, mode="hybrid", free_orig_gate_up=False)
        out = brt(x, inds)
        mx.eval(out)
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - out.astype(mx.float32))).item())
        self.assertLess(err, 4e-2)

    def test_04_triggered_lookahead_hybrid_and_rotating_kv_exact_parity(self) -> None:
        from compiler.mlx_tracer import SiliconUniversalCompiler

        mx.random.seed(23)
        model = _SyntheticHybridRecurrentLM(vocab_size=64, dims=64)
        mx.eval(model.parameters())
        comp = SiliconUniversalCompiler()

        unit = [3, 7, 11, 15, 19, 23, 27, 31]
        prompt = unit * 16
        res_la = comp.generate_greedy(model, prompt, max_new_tokens=32)

        cache_ref = model.make_cache()
        logits = model(mx.array([prompt], dtype=mx.int32), cache=cache_ref)
        t0 = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        ref_ids = [t0]
        for _ in range(31):
            logits = model(mx.array([[ref_ids[-1]]], dtype=mx.int32), cache=cache_ref)
            ref_ids.append(int(mx.argmax(logits[:, -1, :], axis=-1).item()))

        self.assertEqual(res_la["generated_ids"], ref_ids)

    def test_05_native_zero_proxy_zaya1_transformer_cache_parity(self) -> None:
        from compiler.mlx_tracer import _SiliconGGUFZayaTransformer
        from mlx_lm.models.switch_layers import SwitchLinear

        mx.random.seed(41)
        zaya = _SiliconGGUFZayaTransformer(
            vocab_size=128,
            hidden_size=128,
            num_layers=3,
            num_heads=4,
            num_kv_heads=1,
            head_dim=32,
            value_dim=64,
            rope_dim=16,
            rope_theta=10000.0,
            rms_norm_eps=1e-6,
            num_experts=4,
            moe_intermediate_size=64,
            router_hidden_size=32,
        )
        for ly in zaya.layers:
            ly.mlp.gate_up_exps = SwitchLinear(128, 128, 4, bias=False)
            ly.mlp.down_exps = SwitchLinear(64, 128, 4, bias=False)
        mx.eval(zaya.parameters())

        seq = mx.array([[5, 12, 19, 27, 33, 44]], dtype=mx.int32)
        full_logits = zaya(seq, cache=None)
        mx.eval(full_logits)

        cache = zaya.make_cache()
        _ = zaya(seq[:, :4], cache=cache)
        _ = zaya(seq[:, 4:5], cache=cache)
        step_last = zaya(seq[:, 5:6], cache=cache)
        mx.eval(step_last)

        max_err = float(mx.max(mx.abs(full_logits[:, 5:6, :].astype(mx.float32) - step_last.astype(mx.float32))).item())
        self.assertLess(max_err, 5e-2)

    def test_06_continuous_batch_c1_single_cache_and_promotion(self) -> None:
        from checkpoint import load_silicon_checkpoint
        from continuous_batcher import ContinuousBatchScheduler
        from mlx_lm.models.cache import KVCache

        cache_root = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
        cand = next(
            (p for p in (cache_root / "Llama-3.2-1B-Instruct-4bit", cache_root / "Qwen3-0.6B-4bit") if p.exists()),
            None,
        )
        if cand is None:
            self.skipTest("No local small MLX checkpoint cached for C=1 -> C=2 scheduler parity test")

        model, tok, _ = load_silicon_checkpoint(str(cand))
        p0 = tok.encode("Explain Apple Silicon unified memory in one sentence:")
        p1 = tok.encode("List three benefits of hardware RDMA:")

        sched = ContinuousBatchScheduler(model, eos_ids=set(), max_batch_size=4, prefix_cache_mb=64.0, kv_quant="none")

        def _ref_b1(pids: list[int], n: int) -> list[int]:
            layers = getattr(getattr(model, "model", model), "layers", [])
            cs = [KVCache() for _ in layers]
            lg = model(mx.array([pids], dtype=mx.int32), cache=cs)
            t = int(mx.argmax(lg[0, -1]).item())
            out = [t]
            for _ in range(n - 1):
                lg = model(mx.array([[t]], dtype=mx.int32), cache=cs)
                t = int(mx.argmax(lg[0, -1]).item())
                out.append(t)
            return out

        ref0 = _ref_b1(p0, 12)
        ref1 = _ref_b1(p1, 10)
        try:
            # Pure C=1 fast-path (`_single_caches`)
            r_c1 = sched.submit(p0, max_tokens=12).result(timeout=30)
            self.assertEqual(r_c1.generated_ids, ref0)
            # Dynamic C=1 -> C=2 mid-flight promotion
            f0 = sched.submit(p0, max_tokens=12)
            time.sleep(0.004)
            f1 = sched.submit(p1, max_tokens=10)
            self.assertEqual(f0.result(timeout=30).generated_ids, ref0)
            self.assertEqual(f1.result(timeout=30).generated_ids, ref1)
        finally:
            sched.close()

    def test_07_metal4_zero_mlx_lookahead_exact_greedy_parity(self) -> None:
        from metal4_v4_runtime import Metal4V4Runtime

        mdir = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / "Qwen3-0.6B-4bit"
        if not mdir.exists():
            self.skipTest("Qwen3-0.6B-4bit not cached locally")

        rt = Metal4V4Runtime()
        model = rt.load_model(mdir, zero_copy_mmap=True, w4a8_prefill=False)
        try:
            unit = np.array([151644, 872, 198, 3838, 374, 279, 6864, 315, 4128, 30, 151645, 198], dtype=np.int32)
            prompt = np.tile(unit, 8)
            os.environ["SILICON_M4_NO_LOOKAHEAD"] = "1"
            g_l1, _, _ = model.generate_greedy(prompt, max_new_tokens=48)
            os.environ.pop("SILICON_M4_NO_LOOKAHEAD", None)
            os.environ["SILICON_M4_FORCE_LOOKAHEAD"] = "1"
            g_la, _, _ = model.generate_greedy(prompt, max_new_tokens=48)
            os.environ.pop("SILICON_M4_FORCE_LOOKAHEAD", None)
            self.assertEqual(list(map(int, g_l1)), list(map(int, g_la)))
        finally:
            os.environ.pop("SILICON_M4_NO_LOOKAHEAD", None)
            os.environ.pop("SILICON_M4_FORCE_LOOKAHEAD", None)
            model.close()
            rt.close()


if __name__ == "__main__":
    unittest.main()
