"""Automated Verification Suite for SiliconLLM v3.3.0 Polish:
  1. Dynamic Hybrid BaseRTSwitchGLU (zero-extra-RAM concatenated GateUp NAX + fused_swiglu)
     and parallel O(log M) GPU tile-table builder exact parity.
  2. Production `server.py` `--kv-quant polar` (`DoubleKV` 3.765x single-pass Metal PolarQuant KV)
     live OpenAI HTTP `/v1/chat/completions`, `/health`, `/v1/silicon/telemetry`, and headers.
  3. `128K`-context `Llama-3.3-70B` PolarQuant KV footprint accounting (`40.00 GiB -> 10.62 GiB`).
"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.request

import mlx.core as mx
import mlx.nn as nn

from basert_metal4_moe import BaseRTSwitchGLU, PolarQuantKVCache, _build_expert_tile_table_gpu
from server import SiliconInferenceRuntime, create_http_server


class _TinySwitchLinear(nn.Module):
    def __init__(self, n_exp: int, in_dim: int, out_dim: int, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.mode = "affine"
        w = mx.random.normal((n_exp, out_dim, in_dim)).astype(mx.float16) * 0.05
        wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits)
        self.weight = wq
        self.scales = sc
        self.biases = bi

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        return mx.gather_qmm(
            x, self.weight, self.scales, self.biases,
            rhs_indices=indices, transpose=True,
            group_size=self.group_size, bits=self.bits,
            sorted_indices=sorted_indices,
        )


class _TinySwitchGLU(nn.Module):
    def __init__(self, n_exp: int = 16, d_model: int = 256, d_inter: int = 128) -> None:
        super().__init__()
        self.gate_proj = _TinySwitchLinear(n_exp, d_model, d_inter)
        self.up_proj = _TinySwitchLinear(n_exp, d_model, d_inter)
        self.down_proj = _TinySwitchLinear(n_exp, d_inter, d_model)
        self.activation = lambda g, u: nn.silu(g) * u

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_e = mx.expand_dims(x, (-2, -3))
        do_sort = int(indices.size) >= 64
        if do_sort:
            order = mx.argsort(indices.reshape(-1))
            inv = mx.argsort(order)
            x_s = x_e.flatten(0, -3)[order // int(indices.shape[-1])]
            idx_s = indices.reshape(-1)[order]
        else:
            x_s = x_e
            idx_s = indices
        g = self.gate_proj(x_s, idx_s, sorted_indices=do_sort)
        u = self.up_proj(x_s, idx_s, sorted_indices=do_sort)
        out = self.down_proj(self.activation(g, u), idx_s, sorted_indices=do_sort)
        if do_sort:
            return out[inv].reshape(*indices.shape, -1)
        return out.squeeze(-2)


class TestV33Polish(unittest.TestCase):
    def test_01_hybrid_basert_switch_glu_l1_and_skewed_batch_parity(self) -> None:
        mx.random.seed(123)
        orig = _TinySwitchGLU(n_exp=16, d_model=256, d_inter=128)
        hyb = BaseRTSwitchGLU(orig, mode="hybrid", free_orig_gate_up=False)

        # Case A: L=1 decode (do_sort=False)
        x1 = mx.random.normal((1, 1, 256)).astype(mx.float16) * 0.2
        i1 = mx.array([[[0, 3, 7, 12]]], dtype=mx.uint32)
        y_ref1 = orig(x1, i1)
        y_hyb1 = hyb(x1, i1)
        mx.eval(y_ref1, y_hyb1)
        self.assertEqual(y_ref1.shape, y_hyb1.shape)
        self.assertLess(float(mx.max(mx.abs(y_ref1 - y_hyb1)).item()), 2e-2)

        # Case B: Skewed real-router batch (M_routed = 256)
        x2 = mx.random.normal((1, 64, 256)).astype(mx.float16) * 0.2
        skew = [0] * 140 + [1] * 60 + [2] * 30 + [5, 5, 7, 9, 11, 11, 14, 15] * 3 + [3, 4]
        i2 = mx.array(skew[:256], dtype=mx.uint32).reshape(1, 64, 4)
        y_ref2 = orig(x2, i2)
        y_hyb2 = hyb(x2, i2)
        mx.eval(y_ref2, y_hyb2)
        self.assertEqual(y_ref2.shape, y_hyb2.shape)
        self.assertLess(float(mx.max(mx.abs(y_ref2 - y_hyb2)).item()), 2e-2)

        # Parallel O(log M) GPU tile table builder exactness check
        sorted_e = mx.sort(i2.reshape(-1))
        tm, _ = _build_expert_tile_table_gpu(sorted_e, n_experts=16, bm=32)
        mx.eval(tm)
        total_rows = int(tm.reshape(-1, 3)[:, 2].sum().item())
        self.assertEqual(total_rows, 256)

    def test_02_server_polarquant_kv_http_end_to_end(self) -> None:
        # Use cached Qwen2.5-7B-Instruct-4bit (head_dim=128 -> exact PolarQuant support)
        from pathlib import Path

        m7b = Path.home() / ".cache/huggingface/silicon_llm_models/Qwen2.5-7B-Instruct-4bit"
        if not m7b.exists():
            self.skipTest("Qwen2.5-7B-Instruct-4bit not cached locally")
        rt = SiliconInferenceRuntime(
            str(m7b),
            kv_quant="polar",
            dvfs_keepalive=False,
        )
        srv = create_http_server(rt, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health["kv_quant"], "polar")
                self.assertAlmostEqual(float(health["kv_compression_ratio"]), 3.765, places=2)

            req_body = json.dumps({
                "messages": [{"role": "user", "content": "Reply with one sentence defining unified memory."}],
                "max_tokens": 20,
                "kv_quant": "polar",
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                self.assertEqual(r.headers.get("X-Apple-Silicon-KV-Quant"), "polar")
                self.assertAlmostEqual(float(r.headers.get("X-Apple-Silicon-KV-Compression", "1.0")), 3.765, places=2)
                body = json.loads(r.read().decode("utf-8"))
                self.assertTrue(len(body["choices"][0]["message"]["content"].strip()) > 0)
                self.assertAlmostEqual(float(body["apple_silicon_telemetry"]["kv_compression_ratio"]), 3.765, places=2)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.close()

    def test_03_polarquant_128k_llama70b_compression_accounting(self) -> None:
        # 80 layers, H_kv = 8, head_dim = 128, seq_len = 131,072
        c = PolarQuantKVCache(head_dim=128, step=256)
        k = mx.random.normal((1, 8, 512, 128)).astype(mx.float16)
        v = mx.random.normal((1, 8, 512, 128)).astype(mx.float16)
        c.update(k, v)
        mx.eval(c.k_packed, c.v_packed)
        self.assertAlmostEqual(c.compression_ratio, 256.0 / 68.0, places=3)
        fp16_128k_gib = (80 * 2 * 8 * 131072 * 128 * 2) / (1024.0 ** 3)
        polar_128k_gib = fp16_128k_gib / c.compression_ratio
        self.assertAlmostEqual(fp16_128k_gib, 40.0, places=2)
        self.assertAlmostEqual(polar_128k_gib, 10.625, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
