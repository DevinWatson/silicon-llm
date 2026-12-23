"""Automated Test Suite for SiliconLLM v5.4 LiteRT & macOS 27 CoreAI Ports.

Verifies:
  1. `SiliconStaticRingKVCache`: pre-allocated circular ringbuffer KV cache with `S = 1..5`
     in-place writes, wraparound, `O(1)` zero-copy `trim()`, and `fetch_window_for_query()`.
  2. `SiliconHostMappedPLE`: POSIX `mmap` (`MADV_RANDOM`) `262,144`-vocab Per-Layer Embedding
     offload (`1,260.0 MiB` removed from `model.parameters()` / wired GPU memory) with bit-exact
     `0.0` numerical equivalence against `mlx.nn.QuantizedEmbedding`.
  3. `SiliconGemma4MTPDrafter` + KV-shared prefill row pruning (`gemma4-assistant` Q4_0 Metal QMM
     drafter sharing target KV caches with 0 extra KV bytes, `mean_accept_len > 1.8`).
  4. `CoreAIAuthoringCompiler` + `CoreAIZeroCopyANERunner` + `PowerGearRouter`: macOS 27
     `CoreAI.framework` multi-function weight-shared `.aimodel` (`prefill_64` + `decode_1` +
     `verify_2`), persistent `AIModelCache` + `bookmarkData` warm specialization (`< 50 ms`),
     and zero-copy `MTLBuffer` <-> `ComputeStream` 16-core ANE execution (`0` Metal dispatches).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from compiler.gemma4_mtp import resolve_gemma4_mtp_gguf
from compiler.host_mapped_ple import SiliconHostMappedPLE, SiliconStaticRingKVCache
from compiler.mlx_tracer import SiliconUniversalCompiler
from coreai_ane_engine import (
    CoreAIAuthoringCompiler,
    CoreAITransformerConfig,
    CoreAIZeroCopyANERunner,
    is_coreai_ane_available,
)
from power_gear_router import PowerGearRouter, probe_coreai_ane_support

GEMMA4_E2B_DIR = Path.home() / ".cache" / "huggingface" / "competitor_bench_models" / "mlx" / "gemma4-e2b"


class TestSiliconV54LiteRTPorts(unittest.TestCase):
    def test_static_ring_kv_cache_wraparound_multitoken_and_o1_trim(self) -> None:
        from mlx_lm.layers.attention import create_causal_mask, scaled_dot_product_attention

        w_sz = 16
        ring = SiliconStaticRingKVCache(max_size=w_sz, keep=0, spec_pad=16)
        k_hist: list[mx.array] = []
        v_hist: list[mx.array] = []
        mx.random.seed(202612)

        schedule = [
            (12, 0),
            (3, 1),
            (4, 2),
            (1, 0),
            (3, 0),
            (4, 3),
            (2, 0),
            (5, 2),
            (1, 0),
            (4, 0),
            (24, 0),
            (3, 2),
            (4, 1),
            (2, 0),
        ]
        for step_idx, (s_len, trim_n) in enumerate(schedule):
            q = mx.random.normal((1, 4, s_len, 64)).astype(mx.float16)
            k = mx.random.normal((1, 2, s_len, 64)).astype(mx.float16)
            v = mx.random.normal((1, 2, s_len, 64)).astype(mx.float16)

            m_ring = ring.make_mask(s_len, window_size=w_sz)
            kr, vr = ring.update_and_fetch(k, v)
            out_ring = scaled_dot_product_attention(q, kr, vr, cache=ring, scale=0.125, mask=m_ring)

            p_off = len(k_hist)
            for i in range(s_len):
                k_hist.append(k[:, :, i : i + 1, :])
                v_hist.append(v[:, :, i : i + 1, :])
            k_all = mx.concatenate(k_hist, axis=2)
            v_all = mx.concatenate(v_hist, axis=2)
            m_ref = create_causal_mask(s_len, p_off, window_size=w_sz)
            out_ref = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=0.125, mask=m_ref)
            mx.eval(out_ring, out_ref)

            max_err = float(mx.max(mx.abs(out_ring - out_ref)).item())
            self.assertLess(max_err, 2e-3, f"Ringbuffer step {step_idx} mismatch: {max_err}")
            self.assertEqual(int(ring.keys.shape[2]), w_sz + 16)

            # Verify query-only window view for MTP drafter
            kw, vw, mw = ring.fetch_window_for_query(w_sz)
            q1 = mx.random.normal((1, 4, 1, 64)).astype(mx.float16)
            out_qw = mx.fast.scaled_dot_product_attention(q1, kw, vw, scale=0.125, mask=mw)
            s_w = max(0, len(k_hist) - w_sz)
            out_qw_ref = mx.fast.scaled_dot_product_attention(
                q1, k_all[:, :, s_w:, :], v_all[:, :, s_w:, :], scale=0.125
            )
            mx.eval(out_qw, out_qw_ref)
            err_w = float(mx.max(mx.abs(out_qw - out_qw_ref)).item())
            self.assertLess(err_w, 2e-3, f"Query window step {step_idx} mismatch: {err_w}")

            if trim_n > 0:
                self.assertTrue(ring.is_trimmable())
                trimmed = ring.trim(trim_n)
                self.assertEqual(trimmed, trim_n)
                k_hist = k_hist[:-trim_n]
                v_hist = v_hist[:-trim_n]

    def test_host_mapped_ple_synthetic_and_live_checkpoint(self) -> None:
        # 1. Synthetic quantized safetensors shard test (always runs even without external cache)
        vocab, dim, gs, bits = 512, 256, 64, 4
        mx.random.seed(7)
        raw_f = mx.random.normal((vocab, dim)).astype(mx.bfloat16)
        wq, sq, bq = mx.quantize(raw_f, group_size=gs, bits=bits)
        mx.eval(wq, sq, bq)

        qemb = nn.QuantizedEmbedding(vocab, dim, group_size=gs, bits=bits)
        qemb.weight, qemb.scales, qemb.biases = wq, sq, bq

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            sf_path = tdir / "model.safetensors"
            mx.save_safetensors(
                str(sf_path),
                {
                    "language_model.model.embed_tokens_per_layer.weight": wq,
                    "language_model.model.embed_tokens_per_layer.scales": sq,
                    "language_model.model.embed_tokens_per_layer.biases": bq,
                },
            )
            mapped = SiliconHostMappedPLE.from_model_dir(tdir, existing_emb=qemb)
            self.assertIsNotNone(mapped)
            assert mapped is not None
            self.assertEqual(len(tree_flatten(mapped.parameters())), 0)
            self.assertEqual(mapped.offloaded_bytes, int(wq.nbytes + sq.nbytes + bq.nbytes))

            ids = mx.array([[0, 17, 129, 333, 511]], dtype=mx.int32)
            out_mmap = mapped(ids)
            out_ref = qemb(ids)
            mx.eval(out_mmap, out_ref)
            diff = float(mx.max(mx.abs(out_mmap.astype(mx.float32) - out_ref.astype(mx.float32))).item())
            self.assertEqual(diff, 0.0)
            mapped.close()

        # 2. Live Gemma-4-E2B 1,260 MiB PLE shard verification if staged
        if GEMMA4_E2B_DIR.exists():
            live_ple = SiliconHostMappedPLE.from_model_dir(GEMMA4_E2B_DIR)
            self.assertIsNotNone(live_ple)
            assert live_ple is not None
            self.assertEqual(live_ple.num_embeddings, 262144)
            self.assertEqual(round(live_ple.offloaded_bytes / (1024.0 * 1024.0), 1), 1260.0)
            y = live_ple(mx.array([[2, 105, 99999, 262143]], dtype=mx.int32))
            mx.eval(y)
            self.assertEqual(tuple(y.shape), (1, 4, 35 * 256))
            live_ple.close()

    def test_gemma4_mtp_drafter_and_kv_shared_prefill_pruning(self) -> None:
        if not GEMMA4_E2B_DIR.exists():
            self.skipTest("Gemma-4-E2B MLX checkpoint not staged locally")
        mtp_path = resolve_gemma4_mtp_gguf(GEMMA4_E2B_DIR, num_hidden_layers=35)
        self.assertIsNotNone(mtp_path)

        comp = SiliconUniversalCompiler()
        model, tok, _ = comp.load_checkpoint_text_only(GEMMA4_E2B_DIR)
        ir = comp.compile_mlx_dir(GEMMA4_E2B_DIR)
        stats = comp.compile_and_bind(model, ir)
        self.assertEqual(stats["gemma4_mtp_drafter_bound"], 1)
        self.assertEqual(stats["static_ring_kv_bound"], 1)

        # Verify KV-shared prefill row pruning exactness: L=48 single pass (pruned at layer 15) vs 3x16 unpruned chunks
        ids48 = list(tok.encode("Apple Silicon M5 Max Unified Memory Architecture and Metal 4 Neural Engine benchmark verification test suite!"))
        ids48 = (ids48 * 4)[:48]

        c_pruned = model.make_cache()
        logits_pruned = model(mx.array([ids48], dtype=mx.int32), cache=c_pruned)
        top_pruned = int(mx.argmax(logits_pruned[:, -1, :], axis=-1).item())

        c_unpruned = model.make_cache()
        _ = model(mx.array([ids48[:16]], dtype=mx.int32), cache=c_unpruned)
        _ = model(mx.array([ids48[16:32]], dtype=mx.int32), cache=c_unpruned)
        logits_unpruned = model(mx.array([ids48[32:48]], dtype=mx.int32), cache=c_unpruned)
        top_unpruned = int(mx.argmax(logits_unpruned[:, -1, :], axis=-1).item())
        self.assertEqual(top_pruned, top_unpruned)

        # Verify live MTP generation acceptance & speed
        res = comp.generate_greedy(model, ids48, max_new_tokens=64)
        self.assertEqual(res["generated_tokens"], 64)
        self.assertGreater(res.get("mtp_attempts", 0), 0)
        self.assertGreater(res.get("mean_accept_len", 1.0), 1.8)

    def test_coreai_multifunction_aimodel_persistent_cache_and_zerocopy_ane(self) -> None:
        if not is_coreai_ane_available():
            self.skipTest("macOS 27 CoreAI.framework ANE bridge not available on this host")

        probe = probe_coreai_ane_support()
        self.assertTrue(probe["available"])
        plan = PowerGearRouter().select_gear("eco")
        self.assertEqual(plan.compute_units, "CoreAINeuralEngine")
        self.assertFalse(plan.metal_dispatches_allowed)

        cfg = CoreAITransformerConfig(
            hidden_size=256,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
            intermediate_size=512,
            max_seq_len=256,
            prefill_block_size=64,
            verify_len=2,
        )
        weights = CoreAIAuthoringCompiler.create_random_weights(cfg, seed=99)
        rng = np.random.default_rng(1234)
        x64 = (rng.standard_normal((1, 64, 256)) * 0.25).astype(np.float16)

        with tempfile.TemporaryDirectory() as td:
            ap = Path(td) / "silicon_v54_ane_test.aimodel"
            c_rep = CoreAIAuthoringCompiler.compile_multi_function_aimodel(cfg, weights, ap)
            self.assertGreaterEqual(c_rep["weight_sharing_ratio"], 2.8)
            self.assertEqual(c_rep["unique_dense_resources"] * 3, c_rep["total_resource_refs"])

            runner_cold = CoreAIZeroCopyANERunner(ap, compute_unit="ane")
            h_ane, _, _ = runner_cold.run_prefill(cfg, x64)
            h_ref, _, _ = CoreAIAuthoringCompiler.numpy_reference_forward(cfg, weights, x64)
            cos = float(
                np.sum(h_ane.astype(np.float64) * h_ref.astype(np.float64))
                / (np.linalg.norm(h_ane.astype(np.float64)) * np.linalg.norm(h_ref.astype(np.float64)))
            )
            self.assertGreater(cos, 0.999)

            sess = runner_cold.run_stateful_session(cfg, x64, decode_steps=32, use_verify_2=True)
            self.assertEqual(sess["metal_gpu_dispatches"], 0)
            self.assertEqual(sess["decoded_tokens"], 32)
            self.assertGreater(sess["decode_tok_s"], 500.0)
            runner_cold.close()

            # Reload from persistent AIModelCache / bookmarkData (< 50 ms)
            runner_warm = CoreAIZeroCopyANERunner(ap, compute_unit="ane")
            self.assertTrue(runner_warm.loaded_from_cache)
            self.assertLess(runner_warm.load_ms, 50.0)
            runner_warm.close()


if __name__ == "__main__":
    unittest.main()
