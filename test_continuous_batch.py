"""Automated Verification Suite for Production Continuous Batching + Radix Prefix Cache + PolarQuant KV.

Tests:
  1. `RadixPrefixCache` edge-splitting, exact longest-prefix matching, strict LRU eviction
     bounded by `max_mb`, and `3.765x` DoubleKV PolarQuant compressed prefix mode.
  2. `BatchPolarQuantKVCache` batched `merge` / `extend` / `filter` / `extract` / `make_mask`
     and `3.765x` compression accounting.
  3. 100% exact greedy token parity: `ContinuousBatchScheduler` with `B=4` staggered prompt
     lengths, staggered arrivals, and staggered retirements vs single-stream `B=1` decode,
     plus exact parity on `RadixPrefixCache` hits.
  4. End-to-end concurrent multi-client HTTP test against `server.py` with
     `continuous_batching=True`, verifying `X-Apple-Silicon-Continuous-Batch`,
     `X-Apple-Silicon-Active-Batch`, `X-Apple-Silicon-Prefix-Cache-Hit-Pct`, and
     `/v1/silicon/telemetry` scheduler metrics.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from urllib.request import ProxyHandler, Request, build_opener

import mlx.core as mx
from mlx_lm.models.cache import KVCache

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checkpoint import load_silicon_checkpoint
from continuous_batcher import (
    BatchPolarQuantKVCache,
    ContinuousBatchScheduler,
    RadixPrefixCache,
)
from server import SiliconInferenceRuntime, create_http_server


def _resolve_small_test_model() -> str:
    cache = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
    for cand in (
        cache / "Llama-3.2-1B-Instruct-4bit",
        cache / "Qwen3-0.6B-4bit",
        cache / "Qwen2.5-0.5B-Instruct-4bit",
    ):
        if cand.exists():
            return str(cand)
    return "mlx-community/Llama-3.2-1B-Instruct-4bit"


def _greedy_b1_reference(model, prompt_ids: list[int], max_tokens: int, eos_ids: set[int]) -> list[int]:
    layers = getattr(getattr(model, "model", model), "layers", [])
    caches = [KVCache() for _ in layers]
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=caches)
    tok = int(mx.argmax(logits[0, -1]).item())
    out = [tok]
    for _ in range(max(0, max_tokens - 1)):
        if tok in eos_ids:
            break
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=caches)
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
    return out


class TestContinuousBatching(unittest.TestCase):
    def test_01_radix_prefix_cache_exact_split_lru_and_polar(self) -> None:
        mx.random.seed(42)
        # 2 layers, H_kv=2, D=128, FP16 -> each token = 2 * 2 * 2 * 128 * 2 = 2048 bytes (2 KiB)
        def _fake_kv(length: int, seed_offset: int) -> list[tuple[mx.array, mx.array]]:
            mx.random.seed(seed_offset)
            return [
                (
                    mx.random.normal((1, 2, length, 128)).astype(mx.float16),
                    mx.random.normal((1, 2, length, 128)).astype(mx.float16),
                )
                for _ in range(2)
            ]

        # Budget: 20 tokens = 40 KiB = 0.0390625 MiB -> use 0.045 MiB (~23 tokens)
        cache = RadixPrefixCache(max_mb=0.045, kv_quant="none", head_dim=128)

        seq_a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        kv_a = _fake_kv(len(seq_a), 100)
        cache.insert(seq_a, kv_a)

        # Insert seq_b sharing prefix [1..6] -> triggers Patricia edge split at length 6
        seq_b = [1, 2, 3, 4, 5, 6, 20, 21, 22, 23]
        kv_b = _fake_kv(len(seq_b), 200)
        # Copy shared prefix KV so we verify exactness
        for l_idx in range(2):
            kv_b[l_idx] = (
                mx.concatenate([kv_a[l_idx][0][:, :, :6, :], kv_b[l_idx][0][:, :, 6:, :]], axis=2),
                mx.concatenate([kv_a[l_idx][1][:, :, :6, :], kv_b[l_idx][1][:, :, 6:, :]], axis=2),
            )
        cache.insert(seq_b, kv_b)

        # Match seq_c sharing [1..6, 20, 21] + new token 99
        matched, pref = cache.match_prefix([1, 2, 3, 4, 5, 6, 20, 21, 99], leave_one_token=True)
        self.assertEqual(matched, 8)
        assert pref is not None
        for l_idx in range(2):
            self.assertEqual(pref[l_idx].offset, 8)
            diff_k = float(mx.max(mx.abs(pref[l_idx].keys - kv_b[l_idx][0][:, :, :8, :])).item())
            diff_v = float(mx.max(mx.abs(pref[l_idx].values - kv_b[l_idx][1][:, :, :8, :])).item())
            self.assertEqual(diff_k, 0.0)
            self.assertEqual(diff_v, 0.0)

        # Touch seq_a so seq_b's suffix becomes LRU, then insert seq_d (12 tokens) -> triggers LRU eviction
        m_a, _ = cache.match_prefix(seq_a, leave_one_token=False)
        self.assertEqual(m_a, 10)
        seq_d = [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61]
        cache.insert(seq_d, _fake_kv(len(seq_d), 300))
        snap = cache.snapshot()
        self.assertLessEqual(snap["current_bytes"], cache.max_bytes)
        self.assertGreaterEqual(snap["evictions"], 1)

        # PolarQuant compressed RadixPrefixCache mode (3.765x compression)
        pcache = RadixPrefixCache(max_mb=1.0, kv_quant="polar", head_dim=128)
        pcache.insert(seq_a, kv_a)
        psnap = pcache.snapshot()
        self.assertEqual(psnap["kv_quant"], "polar")
        self.assertAlmostEqual(psnap["compression_ratio"], 3.765, places=2)
        # 2 layers * 2 (K,V) * 2 heads * 10 tokens * 68 bytes = 5440 bytes
        self.assertEqual(psnap["current_bytes"], 2 * 2 * 2 * 10 * 68)
        pm, ppref = pcache.match_prefix(seq_a + [99], leave_one_token=True)
        self.assertEqual(pm, 10)
        assert ppref is not None
        self.assertEqual(ppref[0].keys.shape, (1, 2, 10, 128))

    def test_02_batch_polarquant_kv_cache_ops(self) -> None:
        mx.random.seed(7)
        c1, c2 = KVCache(), KVCache()
        c1.update_and_fetch(
            mx.random.normal((1, 4, 12, 128)).astype(mx.float16),
            mx.random.normal((1, 4, 12, 128)).astype(mx.float16),
        )
        c2.update_and_fetch(
            mx.random.normal((1, 4, 20, 128)).astype(mx.float16),
            mx.random.normal((1, 4, 20, 128)).astype(mx.float16),
        )
        bc = BatchPolarQuantKVCache.merge([c1, c2])
        self.assertEqual(bc.size(), 20)
        self.assertEqual(bc.left_padding.tolist(), [8, 0])
        self.assertEqual(bc.offset.tolist(), [12, 20])
        self.assertAlmostEqual(bc.compression_ratio, 3.765, places=2)

        # Decode 1 step
        k_out, v_out = bc.update_and_fetch(
            mx.random.normal((2, 4, 1, 128)).astype(mx.float16),
            mx.random.normal((2, 4, 1, 128)).astype(mx.float16),
        )
        self.assertEqual(k_out.shape, (2, 4, 21, 128))
        self.assertEqual(bc.offset.tolist(), [13, 21])

        # Extend with a 3rd sequence of length 6
        c3 = KVCache()
        c3.update_and_fetch(
            mx.random.normal((1, 4, 6, 128)).astype(mx.float16),
            mx.random.normal((1, 4, 6, 128)).astype(mx.float16),
        )
        bc.extend(BatchPolarQuantKVCache.merge([c3]))
        self.assertEqual(bc.offset.tolist(), [13, 21, 6])
        self.assertEqual(bc.left_padding.tolist(), [8, 0, 15])

        # Filter out sequence 1 (longest) -> min_left_pad (8) shifts left
        bc.filter(mx.array([0, 2], dtype=mx.int32))
        self.assertEqual(bc.offset.tolist(), [13, 6])
        self.assertEqual(bc.left_padding.tolist(), [0, 7])
        self.assertEqual(bc.size(), 13)

        ext = bc.extract(1)
        self.assertEqual(ext.offset, 6)
        self.assertEqual(ext.keys.shape, (1, 4, 6, 128))

    def test_03_exact_greedy_token_parity_staggered_b4_and_prefix_cache(self) -> None:
        model_id = _resolve_small_test_model()
        model, tokenizer, _ = load_silicon_checkpoint(model_id)
        eos_ids: set[int] = set(getattr(tokenizer, "eos_token_ids", []) or [])
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(tokenizer.eos_token_id))

        # 4 prompts with deliberately staggered lengths
        sys_prefix = (
            "You are a concise Apple Silicon systems engineer. "
            "Unified memory lets the CPU, GPU, and Neural Engine share tensors with zero PCIe copies. "
        )
        texts = [
            "Hello! Count from 1 to 5:",
            sys_prefix + "Explain unified memory in one sentence.",
            sys_prefix + "What is Metal 4 NAX? Answer briefly.",
            sys_prefix + "Why does continuous batching improve throughput over serialized serving? Give two short points.",
        ]
        prompts = [tokenizer.encode(t) for t in texts]
        max_lens = [16, 24, 12, 20]

        # 1. Ground-truth single-stream B=1 greedy decode
        refs = [_greedy_b1_reference(model, p, ml, eos_ids) for p, ml in zip(prompts, max_lens)]

        # 2. ContinuousBatchScheduler with staggered arrivals & staggered lengths/retirements
        sched = ContinuousBatchScheduler(
            model,
            eos_ids=eos_ids,
            max_batch_size=8,
            prefix_cache_mb=256.0,
            kv_quant="none",
        )
        try:
            f0 = sched.submit(prompts[0], max_tokens=max_lens[0])
            f1 = sched.submit(prompts[1], max_tokens=max_lens[1])
            time.sleep(0.015)  # mid-decode staggered arrival!
            f2 = sched.submit(prompts[2], max_tokens=max_lens[2])
            time.sleep(0.015)  # second staggered arrival!
            f3 = sched.submit(prompts[3], max_tokens=max_lens[3])

            results = [f.result(timeout=60) for f in (f0, f1, f2, f3)]
            for i, (ref_ids, res) in enumerate(zip(refs, results)):
                self.assertEqual(
                    res.generated_ids,
                    ref_ids,
                    f"Greedy parity mismatch on prompt {i} (len={len(prompts[i])}): "
                    f"got {res.generated_ids} != ref {ref_ids}",
                )

            # Prompts 2 & 3 share sys_prefix with Prompt 1 -> must hit RadixPrefixCache!
            self.assertGreater(results[2].prefix_matched_tokens, 10)
            self.assertGreater(results[3].prefix_matched_tokens, 10)
            snap = sched.snapshot()
            self.assertGreaterEqual(snap["peak_batch_size"], 2)
            self.assertGreater(snap["prefix_cache"]["hit_rate_pct"], 0.0)
        finally:
            sched.close()

    def test_04_end_to_end_concurrent_http_server_continuous_batching(self) -> None:
        model_id = _resolve_small_test_model()
        runtime = SiliconInferenceRuntime(
            model_id,
            continuous_batching=True,
            max_batch_size=8,
            prefix_cache_mb=256.0,
            dvfs_keepalive=True,
            dvfs_interval_ms=4.0,
        )
        srv = create_http_server(runtime, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        opener = build_opener(ProxyHandler({}))
        base = f"http://127.0.0.1:{port}"
        try:
            with opener.open(f"{base}/health", timeout=10) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertTrue(health["continuous_batching"])
                self.assertTrue(health["continuous_batcher"]["enabled"])

            shared_sys = (
                "You are SiliconLLM, a local Apple Silicon inference assistant running on unified memory. "
                "Always reply concisely in one short sentence."
            )
            questions = [
                "What is unified memory?",
                "What is continuous batching?",
                "What is a radix prefix cache?",
                "What is Metal 4 NAX?",
                "What is PolarQuant KV compression?",
                "What is DVFS keepalive?",
            ]

            def _send(q: str) -> tuple[dict[str, str], dict]:
                body = json.dumps({
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": shared_sys},
                        {"role": "user", "content": q},
                    ],
                    "max_tokens": 16,
                }).encode("utf-8")
                req = Request(
                    f"{base}/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=60) as resp:
                    hdrs = dict(resp.headers.items())
                    data = json.loads(resp.read().decode("utf-8"))
                    return hdrs, data

            with ThreadPoolExecutor(max_workers=6) as pool:
                outs = list(pool.map(_send, questions))

            hit_pcts = []
            active_batches = []
            for hdrs, data in outs:
                self.assertEqual(hdrs.get("X-Apple-Silicon-Continuous-Batch"), "true")
                ab = int(hdrs.get("X-Apple-Silicon-Active-Batch", "0"))
                hp = float(hdrs.get("X-Apple-Silicon-Prefix-Cache-Hit-Pct", "0"))
                active_batches.append(ab)
                hit_pcts.append(hp)
                self.assertGreaterEqual(ab, 1)
                self.assertTrue(len(data["choices"][0]["message"]["content"]) > 0)
                self.assertTrue(data["apple_silicon_telemetry"]["continuous_batching"])

            # At least 4 of 6 concurrent requests should have hit the shared system prompt prefix
            self.assertGreaterEqual(sum(1 for h in hit_pcts if h > 20.0), 4)
            self.assertGreaterEqual(max(active_batches), 2)

            with opener.open(f"{base}/v1/silicon/telemetry", timeout=10) as r:
                tel = json.loads(r.read().decode("utf-8"))
                self.assertTrue(tel["continuous_batching"])
                cb = tel["continuous_batcher"]
                self.assertGreaterEqual(cb["total_requests"], 6)
                self.assertGreaterEqual(cb["peak_batch_size"], 2)
                self.assertGreater(cb["prefix_cache"]["hit_rate_pct"], 0.0)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
