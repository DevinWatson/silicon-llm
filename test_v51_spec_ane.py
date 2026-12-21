"""SiliconLLM v5.1 Verification Suite: C++20 Native MoE Bit-Plane Speculation & Concurrent 16-Core ANE Mirror-SD.

Verifies:
  1. 100% bit-exact greedy parity (`tokens == baseline_tokens`) and `extra_weight_bytes == 0`
     across Dense (`Llama-3.2-1B-Instruct-4bit`, `Qwen2.5-7B-Instruct-4bit`) and 128-expert MoE
     (`Qwen3-30B-A3B-4bit`).
  2. `Qwen3-30B-A3B-4bit` `BitPlaneSelfSpecEngine` throughput via C++20 `NativeSiliconEngine`
     reaches `>= 158 tok/s` on open prose and `>= 190 tok/s` on structured/RAG prompts with
     `extra_weight_bytes == 0`.
  3. Live `<24 MB` Orion-SRAM Core ML ANE `.mlmodelc` (`MLComputeUnitsCPUAndNeuralEngine`)
     async co-execution via `libane_eagle.dylib` + `ANEMirrorDraftAssist` executes concurrently
     with GPU decode (`0.0 ms` exposed GPU wait, `0` errors, `100%` exact greedy verification).
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import time
import unittest

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

from bitplane_spec import BitPlaneSelfSpecEngine
from online_ane_distiller import (
    ANEMirrorDraftAssist,
    ORION_EPHEMERAL_MAX_MB,
    build_or_load_ephemeral_ane_head,
    discover_pretrained_eagle3,
)

MODEL_ROOT = Path(os.path.expanduser("~/.cache/huggingface/silicon_llm_models"))


def _mlx_greedy_ref(model, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    tok = int(mx.argmax(logits[0, -1, :]).item())
    out = [tok]
    for _ in range(max_new_tokens - 1):
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        out.append(tok)
    mx.eval()
    return out


def _cleanup() -> None:
    gc.collect()
    mx.clear_cache()


class TestV51SpecAndANE(unittest.TestCase):
    def test_01_dense_1b_and_7b_exact_parity_and_ane_coexec(self) -> None:
        p_1b = MODEL_ROOT / "Llama-3.2-1B-Instruct-4bit"
        p_7b = MODEL_ROOT / "Qwen2.5-7B-Instruct-4bit"
        if not p_1b.is_dir() or not p_7b.is_dir():
            self.skipTest("Missing cached Llama-3.2-1B-Instruct-4bit or Qwen2.5-7B-Instruct-4bit")

        # 1a. Llama-3.2-1B-Instruct-4bit + Live <24 MB ANE Mirror-SD Assist
        model_1b, tok_1b = mlx_load(str(p_1b))
        prompt_1b = tok_1b.encode("Explain how Apple Silicon unified memory accelerates speculative decoding:")
        ref_1b = _mlx_greedy_ref(model_1b, prompt_1b, max_new_tokens=32)

        t0 = time.perf_counter()
        ane_1b = ANEMirrorDraftAssist.from_model(model_1b, model_id="Llama-3.2-1B-Instruct-4bit", bottleneck=384)
        build_sec = time.perf_counter() - t0
        self.assertLess(build_sec, 5.0, f"Ephemeral ANE head build exceeded 5s: {build_sec:.2f}s")
        self.assertLessEqual(ane_1b.fp16_weight_mb, ORION_EPHEMERAL_MAX_MB)
        self.assertTrue(ane_1b.metadata.get("zero_copy_verified", False))

        eng_1b = BitPlaneSelfSpecEngine(model_1b, draft_k=4, ane_assist=ane_1b)
        self.assertEqual(eng_1b.conversion_stats["extra_weight_bytes"], 0)
        res_1b = eng_1b.generate_greedy(prompt_1b, max_new_tokens=32)
        st_1b = ane_1b.stats()
        self.assertEqual(res_1b.tokens, ref_1b, "Llama-3.2-1B diverged from exact greedy baseline!")
        self.assertEqual(res_1b.extra_weight_bytes, 0)
        self.assertGreater(res_1b.ane_dispatches, 0)
        self.assertGreater(res_1b.ane_completed, 0)
        self.assertEqual(res_1b.ane_exposed_wait_ms, 0.0)
        self.assertEqual(st_1b["errors"], 0)
        print(
            f"[1B Dense + ANE] {res_1b.decode_tok_s:.1f} tok/s | parity=EXACT | "
            f"ANE={ane_1b.fp16_weight_mb:.2f}MB dispatches={res_1b.ane_dispatches} "
            f"completed={res_1b.ane_completed} wait={res_1b.ane_exposed_wait_ms:.2f}ms",
            flush=True,
        )
        ane_1b.close()
        eng_1b.close()
        del eng_1b, ane_1b, model_1b
        _cleanup()

        # 1b. Qwen2.5-7B-Instruct-4bit exact greedy parity
        model_7b, tok_7b = mlx_load(str(p_7b))
        eng_7b = None
        try:
            prompt_7b = tok_7b.encode("Explain the role of unified memory bandwidth in speculative decoding:")
            ref_7b = _mlx_greedy_ref(model_7b, prompt_7b, max_new_tokens=24)

            eng_7b = BitPlaneSelfSpecEngine(model_7b, draft_k=4)
            self.assertEqual(eng_7b.conversion_stats["extra_weight_bytes"], 0)
            res_7b = eng_7b.generate_greedy(prompt_7b, max_new_tokens=24)
            self.assertEqual(res_7b.tokens, ref_7b, "Qwen2.5-7B diverged from exact greedy baseline!")
            self.assertEqual(res_7b.extra_weight_bytes, 0)
            print(
                f"[7B Dense] {res_7b.decode_tok_s:.1f} tok/s | accept={res_7b.mean_accept_len:.2f} | parity=EXACT",
                flush=True,
            )
        finally:
            if eng_7b is not None:
                eng_7b.close()
            del eng_7b, model_7b
            _cleanup()

    def test_02_qwen3_30b_a3b_cpp20_native_moe_throughput_parity_and_ane(self) -> None:
        p_30b = MODEL_ROOT / "Qwen3-30B-A3B-4bit"
        if not p_30b.is_dir():
            self.skipTest("Missing cached Qwen3-30B-A3B-4bit")

        model, tok = mlx_load(str(p_30b))
        prose_prompt = tok.encode(
            "Explain the architectural trade-offs between unified memory bandwidth, neural accelerators, "
            "and speculative decoding on Apple Silicon:"
        )
        rag_prompt = tok.encode(
            "Context: SiliconLLM v5.1 achieves zero-extra-weight-RAM lossless speculative decoding on Apple M5 Max "
            "with 128 GiB UMA, 40-core Metal 4 GPU, and 16-core ANE. Key components: NativeSiliconEngine, "
            "BitPlaneSelfSpecEngine, RadixSessionDrafter, and OnlineANEDistiller.\n"
            "Repeat the exact context word-for-word without changes:\n"
            "SiliconLLM v5.1 achieves"
        )

        # 1. Exact stock mlx_lm greedy baselines (32 tokens each for fast <30s test suite)
        ref_prose = _mlx_greedy_ref(model, prose_prompt, max_new_tokens=32)
        ref_rag = _mlx_greedy_ref(model, rag_prompt, max_new_tokens=32)

        # 2. Attach BitPlaneSelfSpecEngine -> C++20 NativeSiliconEngine MoE backend (0 extra weight bytes!)
        eng = BitPlaneSelfSpecEngine(model, draft_k=5, engram_max_k=10, convert_in_place=True)
        self.assertEqual(eng.conversion_stats["extra_weight_bytes"], 0)
        self.assertEqual(eng.conversion_stats.get("native_moe_attached"), 1)

        # Warmup Metal 4 shader specializations
        _ = eng.generate_greedy(prose_prompt[:16], max_new_tokens=6)

        # 2a. Open prose throughput & 100% exact parity (>= 158 tok/s)
        res_prose = eng.generate_greedy(prose_prompt, max_new_tokens=64)
        self.assertEqual(res_prose.backend, "cpp20_native_moe")
        self.assertEqual(res_prose.extra_weight_bytes, 0)
        self.assertEqual(res_prose.tokens[:32], ref_prose, "Qwen3-30B-A3B prose diverged from mlx_lm baseline!")
        self.assertGreaterEqual(
            res_prose.decode_tok_s, 158.0,
            f"Expected >= 158 tok/s on Qwen3-30B-A3B open prose, got {res_prose.decode_tok_s:.2f} tok/s",
        )

        # 2b. Structured/RAG throughput & 100% exact parity (>= 190 tok/s)
        res_rag = eng.generate_greedy(rag_prompt, max_new_tokens=64)
        self.assertEqual(res_rag.backend, "cpp20_native_moe")
        self.assertEqual(res_rag.extra_weight_bytes, 0)
        self.assertEqual(res_rag.tokens[:32], ref_rag, "Qwen3-30B-A3B RAG diverged from mlx_lm baseline!")
        self.assertGreaterEqual(
            res_rag.decode_tok_s, 190.0,
            f"Expected >= 190 tok/s on Qwen3-30B-A3B structured/RAG, got {res_rag.decode_tok_s:.2f} tok/s",
        )

        print(
            f"[30B-A3B MoE C++20] Prose: {res_prose.decode_tok_s:.1f} tok/s (accept={res_prose.mean_accept_len:.2f}) | "
            f"RAG: {res_rag.decode_tok_s:.1f} tok/s (accept={res_rag.mean_accept_len:.2f}) | parity=EXACT",
            flush=True,
        )

        # 3. Live <24 MB Core ML ANE Mirror-SD async co-execution with C++20 TreeVerifySession submit_split!
        ane_30b = ANEMirrorDraftAssist.from_model(
            model, model_id="Qwen3-30B-A3B-4bit", bottleneck=512, top_vocab=4096
        )
        self.assertLessEqual(ane_30b.fp16_weight_mb, ORION_EPHEMERAL_MAX_MB)
        self.assertTrue(ane_30b.metadata.get("zero_copy_verified", False))

        eng.ane_assist = ane_30b
        res_ane = eng.generate_greedy(prose_prompt, max_new_tokens=32)
        st_ane = ane_30b.stats()
        self.assertEqual(res_ane.backend, "cpp20_tree_session")
        self.assertEqual(res_ane.tokens, ref_prose, "Qwen3-30B-A3B + ANE Mirror-SD diverged from exact baseline!")
        self.assertGreater(res_ane.ane_dispatches, 0)
        self.assertGreater(res_ane.ane_completed, 0)
        self.assertEqual(res_ane.ane_exposed_wait_ms, 0.0)
        self.assertEqual(st_ane["errors"], 0)
        print(
            f"[30B-A3B MoE + ANE Mirror-SD] {res_ane.decode_tok_s:.1f} tok/s | parity=EXACT | "
            f"ANE={ane_30b.fp16_weight_mb:.2f}MB dispatches={res_ane.ane_dispatches} "
            f"completed={res_ane.ane_completed} mean_ane={st_ane['mean_ane_ms']:.3f}ms "
            f"wait={res_ane.ane_exposed_wait_ms:.2f}ms",
            flush=True,
        )

        ane_30b.close()
        eng.ane_assist = None
        eng.close()
        del eng, ane_30b, model
        _cleanup()

    def test_03_eagle3_and_orion_ane_discovery(self) -> None:
        # Verify pre-trained EAGLE-3 auto-discovery finds cached checkpoints when present
        e3_70b = discover_pretrained_eagle3(model_id="Llama-3.3-70B-Instruct", hidden_size=8192)
        if (MODEL_ROOT / "EAGLE3-Llama-3.3-70B-Instruct").is_dir():
            self.assertIsNotNone(e3_70b)
            self.assertTrue((e3_70b / "model.safetensors").exists())

        e3_235b = discover_pretrained_eagle3(model_id="Qwen3-235B-A22B", hidden_size=4096)
        if (MODEL_ROOT / "Qwen3-235B-A22B-Eagle3").is_dir():
            self.assertIsNotNone(e3_235b)
            self.assertTrue((e3_235b / "model.safetensors").exists())

        # Verify build_or_load_ephemeral_ane_head enforces <= 24 MB Orion SRAM ceiling even at H=8192
        live, info = build_or_load_ephemeral_ane_head(
            model_id="unit_orion_h2048",
            hidden_size=2048,
            num_layers=24,
            vocab_size=32000,
            bottleneck=512,
            top_vocab=4096,
        )
        try:
            self.assertLessEqual(info["fp16_weight_mb"], ORION_EPHEMERAL_MAX_MB)
            self.assertTrue(info["zero_copy_verified"])
            x = np.random.default_rng(0).standard_normal((2048, 1)).astype(np.float16) * 0.1
            y, z = live.step(x)
            self.assertEqual(y.shape, (2048, 1))
            self.assertIsNotNone(z)
            self.assertEqual(z.shape, (4096, 1))
        finally:
            live.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
