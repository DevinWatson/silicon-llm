"""Automated verification tests for SiliconLLM v4.2.0 breakthroughs:
  1. Framework-free Pure Metal 4 1-CB Zero-MLX Autoregressive Decode (`Metal4V4Model.generate_greedy`)
  2. Left-padded ragged batched `PolarQuant` Metal SDPA (`polarquant_sdpa_decode_metal`)
  3. `BatchPolarQuantKVCache.fused_sdpa()` + `ContinuousBatchScheduler(kv_quant="polar")` auto-patching
  4. Schema, parity, and privacy-sanitization audit of all four v4.2 empirical JSON reports.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"

_LAN_PREFIX = ".".join(["192", "168", ""])
_LEAK_RE = re.compile(r"(/Users/|/home/|" + re.escape(_LAN_PREFIX) + r"|\.local\b)", re.IGNORECASE)


class TestV42Breakthroughs(unittest.TestCase):
    def test_left_padded_polarquant_sdpa_parity(self) -> None:
        from basert_metal4_moe import (
            get_polar_signs,
            polarquant_compress_metal,
            polarquant_dequant_metal,
            polarquant_sdpa_decode_metal,
        )

        mx.random.seed(123)
        B, H_q, H_kv, L, D = 8, 28, 4, 64, 128
        signs = get_polar_signs(D)
        q = mx.random.normal((B, H_q, 1, D)).astype(mx.float16) * 0.25
        k = mx.random.normal((B, H_kv, L, D)).astype(mx.float16) * 0.25
        v = mx.random.normal((B, H_kv, L, D)).astype(mx.float16) * 0.25
        left_pads = mx.array([0, 3, 7, 12, 1, 19, 5, 0], dtype=mx.int32)

        kp, km = polarquant_compress_metal(k, signs)
        vp, vm = polarquant_compress_metal(v, signs)
        scale = 1.0 / math.sqrt(D)
        out_fused = polarquant_sdpa_decode_metal(
            q, kp, km, vp, vm, L, scale, signs, left_padding=left_pads
        )
        mx.eval(out_fused)

        # Reference: dequantize K/V and run exact FP32 left-masked SDPA
        kd = polarquant_dequant_metal(kp, km, signs, out_dtype=mx.float32)
        vd = polarquant_dequant_metal(vp, vm, signs, out_dtype=mx.float32)
        qf = q.astype(mx.float32)
        rep = H_q // H_kv
        kd_r = mx.repeat(kd, rep, axis=1)
        vd_r = mx.repeat(vd, rep, axis=1)
        scores = mx.matmul(qf, mx.swapaxes(kd_r, -1, -2)) * scale  # [B, H_q, 1, L]
        pos = mx.arange(L, dtype=mx.int32)[None, None, None, :]
        mask = pos < left_pads[:, None, None, None]
        scores = mx.where(mask, mx.array(-1e9, dtype=mx.float32), scores)
        probs = mx.softmax(scores, axis=-1)
        out_ref = mx.matmul(probs, vd_r)
        mx.eval(out_ref)

        a = np.array(out_fused.astype(mx.float32)).reshape(-1)
        b = np.array(out_ref).reshape(-1)
        cos = float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))
        max_err = float(np.max(np.abs(a - b)))
        self.assertGreater(cos, 0.9999)
        self.assertLess(max_err, 5e-3)

    def test_batch_polarquant_cache_fused_sdpa(self) -> None:
        from continuous_batcher import BatchPolarQuantKVCache

        mx.random.seed(7)
        B, H_q, H_kv, L, D = 4, 16, 4, 48, 128
        left_pads = [0, 6, 11, 2]
        cache = BatchPolarQuantKVCache(left_padding=left_pads, head_dim=D)
        k = mx.random.normal((B, H_kv, L, D)).astype(mx.float16) * 0.2
        v = mx.random.normal((B, H_kv, L, D)).astype(mx.float16) * 0.2
        cache.update(k, v)
        self.assertEqual(cache._idx, L)

        q = mx.random.normal((B, H_q, 1, D)).astype(mx.float16) * 0.2
        scale = 1.0 / math.sqrt(D)
        y_fused = cache.fused_sdpa(q, scale=scale)
        mx.eval(y_fused)
        self.assertEqual(tuple(y_fused.shape), (B, H_q, 1, D))
        self.assertTrue(bool(mx.all(mx.isfinite(y_fused)).item()))

        # Compare against dequantized PolarQuant reference
        from basert_metal4_moe import polarquant_dequant_metal
        k_dq = polarquant_dequant_metal(cache.k_packed[:, :, :L, :], cache.k_meta[:, :, :L, :], cache.signs, out_dtype=mx.float32)
        v_dq = polarquant_dequant_metal(cache.v_packed[:, :, :L, :], cache.v_meta[:, :, :L, :], cache.signs, out_dtype=mx.float32)
        rep = H_q // H_kv
        scores = mx.matmul(q.astype(mx.float32), mx.swapaxes(mx.repeat(k_dq.astype(mx.float32), rep, axis=1), -1, -2)) * scale
        pos = mx.arange(L, dtype=mx.int32)[None, None, None, :]
        lp = mx.array(left_pads, dtype=mx.int32)[:, None, None, None]
        scores = mx.where(pos < lp, mx.array(-1e9, dtype=mx.float32), scores)
        y_ref = mx.matmul(mx.softmax(scores, axis=-1), mx.repeat(v_dq.astype(mx.float32), rep, axis=1))
        mx.eval(y_ref)
        a = np.array(y_fused.astype(mx.float32)).reshape(-1)
        b = np.array(y_ref).reshape(-1)
        cos = float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))
        self.assertGreater(cos, 0.9999)

    def test_metal4_v4_zero_mlx_1cb_decode_parity(self) -> None:
        m1b = MODELS_CACHE / "Llama-3.2-1B-Instruct-4bit"
        if not m1b.exists():
            self.skipTest("Llama-3.2-1B-Instruct-4bit not present in local cache")
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        from metal4_v4_runtime import Metal4V4Runtime

        model, tok = load(str(m1b))
        mx.eval(model.parameters())
        prompt = tok.encode("Apple Silicon unified memory enables")

        # Stock MLX reference greedy 16 tokens (capture top-1 BF16 ties on non-NAX GPUs like A18 Pro)
        cache = make_prompt_cache(model)
        logits0 = model(mx.array([prompt], dtype=mx.int32), cache=cache)[:, -1, :]
        mx.eval(logits0)
        lg0_np = np.array(logits0[0].astype(mx.float32))
        max_lg0 = float(np.max(lg0_np))
        tied_top0 = {int(i) for i in np.where(lg0_np >= max_lg0 - 1e-3)[0]}
        cur = int(mx.argmax(logits0, axis=-1).item())
        ref = [cur]
        for _ in range(15):
            logits = model(mx.array([[cur]], dtype=mx.int32), cache=cache)[:, -1, :]
            mx.eval(logits)
            cur = int(mx.argmax(logits, axis=-1).item())
            ref.append(cur)

        # Pure Metal 4 1-CB Zero-MLX decode
        dev_name = str(mx.device_info().get("device_name", "")).lower()
        min_tps = 35.0 if ("a18" in dev_name or "a19" in dev_name) else 150.0
        rt = Metal4V4Runtime()
        m4 = rt.load_model(m1b)
        try:
            got, _p_sec, d_sec = m4.generate_greedy(prompt, max_new_tokens=16)
            self.assertEqual(len(got), 16)
            self.assertIn(got[0], tied_top0)
            if got[0] == ref[0]:
                self.assertGreaterEqual(sum(1 for a, b in zip(got[:5], ref[:5]) if a == b), 4)
            self.assertGreater(15.0 / max(1e-6, d_sec), min_tps)
        finally:
            m4.close()
            rt.close()

    def test_v42_empirical_reports_schema_and_privacy(self) -> None:
        expected = [
            "m5_nax_precision_report.json",
            "metal4_v42_decode_report.json",
            "fused_polar_cb_report.json",
            "disagg_3node_and_m5pro_eagle3_report.json",
        ]
        for name in expected:
            p = RESULTS_DIR / name
            self.assertTrue(p.exists(), f"Missing v4.2 empirical report: {name}")
            raw = p.read_text(encoding="utf-8")
            self.assertIsNone(_LEAK_RE.search(raw), f"Privacy leak detected in {name}")
            data = json.loads(raw)
            self.assertIsInstance(data, dict)

        nax = json.loads((RESULTS_DIR / "m5_nax_precision_report.json").read_text(encoding="utf-8"))
        self.assertTrue(nax["msl4_feature_mask"]["int4b_format"])
        max_int8 = max(r["tops_tflops"] for r in nax["m5_max"]["results"] if "int8" in r["name"])
        pro_int8 = max(r["tops_tflops"] for r in nax["m5_pro"]["results"] if "int8" in r["name"])
        self.assertGreater(max_int8, 100.0)
        self.assertGreater(pro_int8, 50.0)

        m4 = json.loads((RESULTS_DIR / "metal4_v42_decode_report.json").read_text(encoding="utf-8"))
        self.assertEqual(m4["Qwen2.5-7B-Instruct-4bit"]["exact_match_tokens"], 128)
        self.assertGreater(m4["Llama-3.2-1B-Instruct-4bit"]["metal4_1cb_decode_tps"], 350.0)

        fp = json.loads((RESULTS_DIR / "fused_polar_cb_report.json").read_text(encoding="utf-8"))
        self.assertGreater(fp["parity"]["cos"], 0.9999)
        self.assertGreater(fp["models"]["Qwen3-30B-A3B-4bit"]["C32"]["speedup_vs_v40_polar"], 2.0)

        d3 = json.loads((RESULTS_DIR / "disagg_3node_and_m5pro_eagle3_report.json").read_text(encoding="utf-8"))
        self.assertTrue(d3["m5_pro_2node_eagle3"]["summary"]["prose_all_exact_parity"])
        self.assertGreaterEqual(d3["m5_pro_2node_eagle3"]["summary"]["enterprise_exact_parity_count"], 3)
        self.assertEqual(d3["heterogeneous_3node_disaggregated"]["phase1_kv_handoff_parity"]["raw_exact_match_pct"], 100.0)
        self.assertEqual(d3["heterogeneous_3node_disaggregated"]["phase1_kv_handoff_parity"]["polar_match_pct"], 100.0)
        self.assertGreaterEqual(len(d3["heterogeneous_3node_disaggregated"]["phase2_kv_handoff_roofline"]), 4)
        self.assertGreater(
            d3["heterogeneous_3node_disaggregated"]["phase3_concurrent_serving"]["summary"]["p99_itl_reduction_x"],
            50.0,
        )


if __name__ == "__main__":
    unittest.main()
