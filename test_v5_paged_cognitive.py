"""SiliconLLM v5.0 Track B Verification Suite — Paged-Radix KV, Continuous Batcher, Cognitive APIs.

Tests:
  1. Native C++20 `PagedRadixPool` (`native/libgrammar_spec.dylib`): atomic `ref_count`,
     16-token page allocation, O(1) radix prefix pinning & LRU eviction, and zero-copy
     Copy-on-Write `kv_fork(16)` (both exact page-boundary 0-copy and partial-tail lazy CoW).
  2. `PagedRadixKVCache`: FP16 and `3.765x` PolarQuant single-pass Metal Paged SDPA parity
     (`cos > 0.9999`) + exact greedy token parity vs stock `B=1` `KVCache`.
  3. High-Throughput `ContinuousBatchScheduler`: batched suffix prefill + chunked prefill +
     `mx.async_eval` decode pipelining exact greedy parity + `BaseRTSwitchGLU` auto-patching parity.
  4. Phase 5.1 — Iso-Latency CoW `kv_fork` `parallel_solve` + all 4 pluggable verifiers
     (`json_schema`, `python_ast_pytest`, `sql_sqlite_explain`, `majority_consensus`) +
     early pruning + HTTP `/v1/silicon/parallel_solve` + OpenAI `n=4` + MCP `parallel_reason`.
  5. Phase 5.2 — Native C++20 `GrammarDFA` (`native/libgrammar_spec.dylib`): JSON Schema & EBNF
     compilation against real BPE vocabulary, allowed-token bitmasks, multi-token forced
     `grammar_jump_ahead()` chains (`4-24` tokens, 0 draft compute), and live schema-valid decode.
  6. Phase 5.3 — Persistent `<5 ms` `mmap` `PolarQuant` & `FP16` `.skv` Cartridges + `StateCell128`
     Fact Bank (`memory/cartridge_store.py`): bit-exact KV reload, `<5 ms` reload latency,
     O(1) `StateCell128` symbol lookups, 100% exact greedy continuation parity, and MCP
     `cartridge_save` / `cartridge_load`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from urllib.request import ProxyHandler, Request, build_opener

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache
from mlx_lm.models.switch_layers import SwitchGLU
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checkpoint import load_silicon_checkpoint
from continuous_batcher import (
    ContinuousBatchScheduler,
    GrammarDFA,
    NativePagedRadixPool,
    PagedRadixKVCache,
    ParallelCandidate,
    RadixPrefixCache,
    paged_polarquant_sdpa_decode_metal,
    paged_sdpa_decode_metal,
    score_parallel_candidates,
    should_prune_json_prefix,
    should_prune_python_prefix,
    should_prune_sql_prefix,
    verify_candidate,
)
from mcp_server import SiliconMCPServer
from memory.cartridge_store import CartridgeStore, StateCell128Bank, codec_mix64, hash_symbol_64
from server import SiliconInferenceRuntime, create_http_server


def _resolve_fast_test_model() -> str:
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


class TestV5PagedCognitive(unittest.TestCase):
    _shared_model = None
    _shared_tokenizer = None
    _shared_model_id: str = ""
    _shared_eos: set[int] = set()

    @classmethod
    def setUpClass(cls) -> None:
        cls._shared_model_id = _resolve_fast_test_model()
        cls._shared_model, cls._shared_tokenizer, _ = load_silicon_checkpoint(cls._shared_model_id)
        eos: set[int] = set(getattr(cls._shared_tokenizer, "eos_token_ids", []) or [])
        if getattr(cls._shared_tokenizer, "eos_token_id", None) is not None:
            eos.add(int(cls._shared_tokenizer.eos_token_id))
        cls._shared_eos = eos

    # ------------------------------------------------------------------
    # 1. Native C++20 PagedRadixPool Refcounting, Radix Pinning & CoW Fork(16)
    # ------------------------------------------------------------------
    def test_01_native_paged_radix_pool_refcount_cow_fork16_and_lru(self) -> None:
        pool = NativePagedRadixPool(num_pages=64)
        try:
            # Case A: Exact 16-token page boundary (32 tokens = 2 full pages -> 0 CoW copies on fork!)
            s_parent = pool.allocate_seq()
            cops, wslots = pool.reserve_append(s_parent, 32)
            self.assertEqual(len(cops), 0)
            self.assertEqual(len(wslots), 2)
            parent_pages = pool.get_seq_pages(s_parent)
            self.assertEqual(len(parent_pages), 2)
            for pid in parent_pages:
                self.assertEqual(pool.get_page_refcount(pid), 1)

            # Pin 32-token prefix -> refcount bumps to 2 (active seq + radix pin), 0 copies!
            prefix_toks = list(range(100, 132))
            pinned = pool.pin_prefix(s_parent, prefix_toks)
            self.assertEqual(pinned, 2)
            for pid in parent_pages:
                self.assertEqual(pool.get_page_refcount(pid), 2)
                self.assertEqual(pool.get_page_pincount(pid), 1)

            # O(1) CoW kv_fork(16) -> 0 new pages allocated, refcount += 16 (now 18)!
            used_before = pool.stats()["used_pages"]
            children = pool.kv_fork(s_parent, 16)
            self.assertEqual(len(children), 16)
            self.assertEqual(pool.stats()["used_pages"], used_before)
            for pid in parent_pages:
                self.assertEqual(pool.get_page_refcount(pid), 18)

            # Each of the 16 children appends 1 token at boundary 32 -> 0 CoW copies!
            for cid in children:
                c_ops, w_ops = pool.reserve_append(cid, 1)
                self.assertEqual(len(c_ops), 0)
                self.assertEqual(len(w_ops), 1)
                self.assertEqual(pool.seq_len(cid), 33)
                # All children still share exact same 2 prefix physical pages!
                self.assertEqual(pool.get_seq_pages(cid)[:2], parent_pages)

            bt, lens, max_p = pool.get_block_table(children)
            self.assertEqual(bt.shape, (16, 3))
            self.assertEqual(max_p, 3)
            self.assertTrue(np.all(lens == 33))
            # Column 0 and 1 identical across all 16 children; column 2 has 16 distinct pages!
            self.assertEqual(len(set(bt[:, 0].tolist())), 1)
            self.assertEqual(len(set(bt[:, 1].tolist())), 1)
            self.assertEqual(len(set(bt[:, 2].tolist())), 16)

            for cid in children:
                pool.free_seq(cid)
            pool.free_seq(s_parent)
            # Prefix pages remain pinned in radix index with refcount == 1
            for pid in parent_pages:
                self.assertEqual(pool.get_page_refcount(pid), 1)

            # Match & attach pinned prefix onto a brand new sequence (0 copies!)
            s_hit = pool.allocate_seq()
            matched_pages = pool.match_prefix_pages(prefix_toks + [999], leave_one_token=True)
            self.assertEqual(matched_pages, parent_pages)
            attached_len = pool.attach_prefix_pages(s_hit, matched_pages)
            self.assertEqual(attached_len, 32)
            self.assertEqual(pool.get_page_refcount(parent_pages[0]), 2)
            pool.free_seq(s_hit)

            # Case B: Partial tail page (22 tokens = 1 full page + 6 tokens in page 2)
            s_part = pool.allocate_seq()
            pool.reserve_append(s_part, 22)
            part_pages = pool.get_seq_pages(s_part)
            self.assertEqual(len(part_pages), 2)
            fork4 = pool.kv_fork(s_part, 4)
            # Append 1 token on child 0 -> ONLY tail page copied via CoW; full page 0 untouched!
            c_ops, _ = pool.reserve_append(fork4[0], 1)
            self.assertEqual(len(c_ops), 1)
            self.assertEqual(c_ops[0][0], part_pages[1])  # src = shared partial tail
            self.assertEqual(c_ops[0][2], 6)              # 6 valid tokens copied
            self.assertEqual(pool.get_seq_pages(fork4[0])[0], part_pages[0])  # prefix page 0 STILL shared!
            for cid in fork4:
                pool.free_seq(cid)
            pool.free_seq(s_part)

            # LRU eviction reclaims pinned leaf pages when requested
            ev = pool.evict_lru(2)
            self.assertEqual(ev, 2)
            self.assertEqual(pool.stats()["free_pages"], 64)
        finally:
            pool.close()

    # ------------------------------------------------------------------
    # 2. Metal Paged SDPA Parity (FP16 & PolarQuant 3.765x) + Greedy Parity
    # ------------------------------------------------------------------
    def test_02_paged_sdpa_metal_fp16_and_polarquant_parity(self) -> None:
        from basert_metal4_moe import get_polar_signs, polarquant_compress_metal, polarquant_dequant_metal

        mx.random.seed(99)
        B, H_q, H_kv, D = 4, 16, 4, 128
        P = 32
        seq_lens_py = [16, 23, 37, 48]
        max_pages = 3
        k_slab = mx.random.normal((P, H_kv, 16, D)).astype(mx.float16) * 0.2
        v_slab = mx.random.normal((P, H_kv, 16, D)).astype(mx.float16) * 0.2
        # Deliberately non-contiguous physical pages with shared page 5 at logical page 0!
        bt_py = [
            [5, 0, 0],
            [5, 11, 0],
            [5, 19, 2],
            [5, 7, 29],
        ]
        bt = mx.array(bt_py, dtype=mx.int32)
        seq_lens = mx.array(seq_lens_py, dtype=mx.int32)
        q = mx.random.normal((B, H_q, 1, D)).astype(mx.float16) * 0.2
        scale = 1.0 / math.sqrt(D)

        # FP16 Paged SDPA vs exact FP32 reference
        out_fp = paged_sdpa_decode_metal(q, k_slab, v_slab, bt, seq_lens, scale)
        mx.eval(out_fp)

        rep = H_q // H_kv
        for b in range(B):
            sl = seq_lens_py[b]
            n_p = (sl + 15) // 16
            pages_b = mx.array(bt_py[b][:n_p], dtype=mx.int32)
            kb = k_slab[pages_b].transpose(1, 0, 2, 3).reshape(1, H_kv, -1, D)[:, :, :sl, :].astype(mx.float32)
            vb = v_slab[pages_b].transpose(1, 0, 2, 3).reshape(1, H_kv, -1, D)[:, :, :sl, :].astype(mx.float32)
            qb = q[b : b + 1].astype(mx.float32)
            sc = mx.matmul(qb, mx.swapaxes(mx.repeat(kb, rep, axis=1), -1, -2)) * scale
            ref = mx.matmul(mx.softmax(sc, axis=-1), mx.repeat(vb, rep, axis=1))
            mx.eval(ref)
            a = np.array(out_fp[b : b + 1].astype(mx.float32)).reshape(-1)
            r = np.array(ref).reshape(-1)
            cos = float(np.dot(a, r) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(r)))
            self.assertGreater(cos, 0.9999)

        # PolarQuant 3.765x Paged SDPA vs dequantized PolarQuant FP32 reference
        signs = get_polar_signs(128)
        kp_slab, km_slab = polarquant_compress_metal(k_slab, signs)
        vp_slab, vm_slab = polarquant_compress_metal(v_slab, signs)
        out_pq = paged_polarquant_sdpa_decode_metal(q, kp_slab, km_slab, vp_slab, vm_slab, bt, seq_lens, scale, signs)
        mx.eval(out_pq)

        kd_slab = polarquant_dequant_metal(kp_slab, km_slab, signs, out_dtype=mx.float32)
        vd_slab = polarquant_dequant_metal(vp_slab, vm_slab, signs, out_dtype=mx.float32)
        for b in range(B):
            sl = seq_lens_py[b]
            n_p = (sl + 15) // 16
            pages_b = mx.array(bt_py[b][:n_p], dtype=mx.int32)
            kb = kd_slab[pages_b].transpose(1, 0, 2, 3).reshape(1, H_kv, -1, D)[:, :, :sl, :]
            vb = vd_slab[pages_b].transpose(1, 0, 2, 3).reshape(1, H_kv, -1, D)[:, :, :sl, :]
            qb = q[b : b + 1].astype(mx.float32)
            sc = mx.matmul(qb, mx.swapaxes(mx.repeat(kb, rep, axis=1), -1, -2)) * scale
            ref = mx.matmul(mx.softmax(sc, axis=-1), mx.repeat(vb, rep, axis=1))
            mx.eval(ref)
            a = np.array(out_pq[b : b + 1].astype(mx.float32)).reshape(-1)
            r = np.array(ref).reshape(-1)
            cos = float(np.dot(a, r) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(r)))
            self.assertGreater(cos, 0.9999)

    # ------------------------------------------------------------------
    # 3. High-Throughput ContinuousBatchScheduler + BaseRTSwitchGLU Parity
    # ------------------------------------------------------------------
    def test_03_continuous_batcher_batched_chunked_async_and_basert_moe_parity(self) -> None:
        model = self._shared_model
        tok = self._shared_tokenizer
        eos = self._shared_eos

        shared = (
            "Apple Silicon M5 Max unifies CPU, 40-core Metal 4 GPU with NAX, and 16-core Neural Engine "
            "over 546 GB/s coherent memory bandwidth with zero PCIe transfers. "
        )
        prompts = [
            tok.encode(shared + "Explain unified memory in 10 words."),
            tok.encode(shared + "What is Metal 4 NAX?"),
            tok.encode(shared + "Why does paged KV save RAM?"),
            tok.encode("Long independent prompt: " + "SiliconLLM runs fast locally. " * 6 + "Summarize:"),
        ]
        max_lens = [14, 18, 12, 14]
        refs = [_greedy_b1_reference(model, p, ml, eos) for p, ml in zip(prompts, max_lens)]

        # Small prefill_chunk_size=24 forces chunked prefill on prompt 3 while batch-prefilling prompts 0..2!
        sched = ContinuousBatchScheduler(
            model,
            eos_ids=eos,
            max_batch_size=8,
            prefix_cache_mb=128.0,
            prefill_chunk_size=24,
            batched_prefill=True,
            async_eval_pipeline=True,
        )
        try:
            futs = [sched.submit(p, max_tokens=ml) for p, ml in zip(prompts, max_lens)]
            results = [f.result(timeout=60) for f in futs]
            for i, (ref_ids, res) in enumerate(zip(refs, results)):
                self.assertEqual(res.generated_ids, ref_ids, f"Parity mismatch on prompt {i}")
            snap = sched.snapshot()
            self.assertTrue(snap["batched_prefill_enabled"])
            self.assertTrue(snap["async_eval_pipeline_enabled"])
            self.assertGreaterEqual(snap["total_prefill_chunks"], 1)
        finally:
            sched.close()

        # Verify BaseRTSwitchGLU auto-patching exact parity on a 4-bit SwitchGLU MoE block!
        mx.random.seed(11)
        sw = SwitchGLU(input_dims=128, hidden_dims=128, num_experts=8, bias=False)
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())

        class _FakeMoELayer(nn.Module):
            def __init__(self, switch_mlp):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.switch_mlp = switch_mlp

        class _FakeMoEModel(nn.Module):
            def __init__(self, switch_mlp):
                super().__init__()
                self.layers = [_FakeMoELayer(switch_mlp)]

            def __call__(self, x):
                return x

        x = mx.random.normal((16, 1, 128)).astype(mx.float16) * 0.25
        idx = mx.random.randint(0, 8, shape=(16, 2))
        y_ref = sw(x, idx)
        mx.eval(y_ref)

        from basert_metal4_moe import patch_moe_with_basert

        fake_model = _FakeMoEModel(sw)
        n_patched = patch_moe_with_basert(fake_model, mode="hybrid", free_orig_gate_up=True)
        self.assertEqual(n_patched, 1)
        y_basert = fake_model.layers[0].mlp.switch_mlp(x, idx)
        mx.eval(y_basert)
        max_diff = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_basert.astype(mx.float32))).item())
        self.assertLess(max_diff, 5e-3)

    # ------------------------------------------------------------------
    # 4. Phase 5.1 — All 4 Pluggable Verifiers, CoW kv_fork parallel_solve, HTTP & MCP
    # ------------------------------------------------------------------
    def test_04_pluggable_verifiers_and_early_pruning(self) -> None:
        # 1. json_schema
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer", "minimum": 0}, "status": {"type": "string", "enum": ["ok", "err"]}},
            "required": ["answer", "status"],
        }
        ok_j = verify_candidate("json_schema", '{"answer": 42, "status": "ok"}', {"schema": schema})
        bad_j = verify_candidate("json_schema", '{"answer": -5, "status": "nope"}', {"schema": schema})
        self.assertTrue(ok_j.passed)
        self.assertEqual(ok_j.score, 1.0)
        self.assertFalse(bad_j.passed)
        self.assertTrue(should_prune_json_prefix("Sure! Here is a poem about cats", {"schema": schema}))
        self.assertFalse(should_prune_json_prefix('{"answer": 42, "sta', {"schema": schema}))

        # 2. python_ast_pytest (AST + sandboxed test execution)
        good_py = "```python\ndef add_two(a, b):\n    return a + b\n```"
        bad_py = "```python\ndef add_two(a, b)\n    return a + b\n```"
        wrong_py = "```python\ndef add_two(a, b):\n    return a - b\n```"
        cfg_py = {"test_code": "assert add_two(2, 3) == 5\nassert add_two(-1, 1) == 0"}
        self.assertTrue(verify_candidate("python_ast_pytest", good_py, cfg_py).passed)
        self.assertFalse(verify_candidate("python_ast_pytest", bad_py, cfg_py).passed)
        self.assertFalse(verify_candidate("python_ast_pytest", wrong_py, cfg_py).passed)
        self.assertTrue(should_prune_python_prefix(bad_py))
        self.assertFalse(should_prune_python_prefix(good_py))

        # 3. sql_sqlite_explain (in-memory SQLite EXPLAIN QUERY PLAN)
        cfg_sql = {"schema_sql": "CREATE TABLE users(id INT PRIMARY KEY, name TEXT, score INT);"}
        good_sql = "```sql\nSELECT name FROM users WHERE score > 10 ORDER BY score DESC;\n```"
        bad_sql = "```sql\nSELECT nonexistent_col FROM missing_table WHERE;\n```"
        ok_s = verify_candidate("sql_sqlite_explain", good_sql, cfg_sql)
        bad_s = verify_candidate("sql_sqlite_explain", bad_sql, cfg_sql)
        self.assertTrue(ok_s.passed)
        self.assertGreater(len(ok_s.detail["query_plan"]), 0)
        self.assertFalse(bad_s.passed)
        self.assertTrue(should_prune_sql_prefix(bad_sql, cfg_sql))

        # 4. majority_consensus
        cands = [
            ParallelCandidate(0, [1], "Final answer: 19", 0.0, False, False, "stop", -0.2),
            ParallelCandidate(1, [2], "Final answer: 42", 0.0, False, False, "stop", -0.5),
            ParallelCandidate(2, [3], r"Therefore \boxed{42}", 0.0, False, False, "stop", -0.4),
            ParallelCandidate(3, [4], "Answer: 42.", 0.0, False, False, "stop", -0.3),
        ]
        best_i = score_parallel_candidates("majority_consensus", cands)
        self.assertIn(best_i, (1, 2, 3))
        self.assertAlmostEqual(cands[best_i].score, 0.75, places=3)

    def test_05_cow_kv_fork_parallel_solve_greedy_parity_http_and_mcp(self) -> None:
        model = self._shared_model
        tok = self._shared_tokenizer
        eos = self._shared_eos

        prompt_text = "Apple Silicon unified memory architecture allows CPU and GPU to share"
        prompt_ids = tok.encode(prompt_text)
        ref_greedy = _greedy_b1_reference(model, prompt_ids, 14, eos)

        sched = ContinuousBatchScheduler(model, eos_ids=eos, max_batch_size=8, prefix_cache_mb=64.0)
        try:
            # CoW kv_fork(k=8) with branch 0 greedy -> branch 0 must match exact B=1 greedy reference!
            ps = sched.parallel_solve(
                prompt_ids,
                k=8,
                max_tokens=14,
                temperature=0.7,
                verifier="majority_consensus",
                tokenizer=tok,
                include_greedy_branch=True,
            )
            self.assertEqual(ps.k, 8)
            self.assertEqual(len(ps.candidates), 8)
            self.assertGreater(ps.cow_pages_shared, 0)
            self.assertGreater(ps.effective_tok_per_sec, 0.0)
            ref_clean = [t for t in ref_greedy if t not in eos]
            self.assertEqual(ps.candidates[0].tokens, ref_clean)
        finally:
            sched.close()

        # End-to-end HTTP `/v1/silicon/parallel_solve` & OpenAI `n=4` on `/v1/chat/completions`
        rt = SiliconInferenceRuntime(self._shared_model_id, continuous_batching=True, max_batch_size=8, dvfs_keepalive=False)
        srv = create_http_server(rt, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        opener = build_opener(ProxyHandler({}))
        base = f"http://127.0.0.1:{port}"
        try:
            ps_body = json.dumps({
                "messages": [{"role": "user", "content": "Reply with valid JSON {\"ok\": true}."}],
                "k": 4,
                "max_tokens": 16,
                "temperature": 0.6,
                "verifier": "json_schema",
                "verifier_config": {"schema": {"type": "object"}},
            }).encode("utf-8")
            req = Request(f"{base}/v1/silicon/parallel_solve", data=ps_body, headers={"Content-Type": "application/json"}, method="POST")
            with opener.open(req, timeout=60) as r:
                self.assertEqual(r.headers.get("X-Apple-Silicon-Parallel-K"), "4")
                self.assertGreater(int(r.headers.get("X-Apple-Silicon-CoW-Pages-Shared", "0")), 0)
                data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(data["object"], "silicon.parallel_solve")
                self.assertEqual(len(data["candidates"]), 4)
                self.assertIn("best_choice", data)

            # OpenAI `n=4` routed through CoW kv_fork!
            cc_body = json.dumps({
                "model": self._shared_model_id,
                "messages": [{"role": "user", "content": "Say hi in 3 words."}],
                "max_tokens": 10,
                "n": 4,
                "temperature": 0.6,
            }).encode("utf-8")
            req_n = Request(f"{base}/v1/chat/completions", data=cc_body, headers={"Content-Type": "application/json"}, method="POST")
            with opener.open(req_n, timeout=60) as r:
                data_n = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(data_n["choices"]), 4)
                self.assertEqual([c["index"] for c in data_n["choices"]], [0, 1, 2, 3])
                self.assertEqual(data_n["apple_silicon_telemetry"]["parallel_k"], 4)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.close()

        # MCP Server v5 cognitive tools (`parallel_reason`, `cartridge_save`, `cartridge_load`)
        mcp = SiliconMCPServer(default_model=self._shared_model_id, include_cognitive_tools=True)
        try:
            tl = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            assert tl is not None
            names = {t["name"] for t in tl["result"]["tools"]}
            self.assertTrue({"parallel_reason", "cartridge_save", "cartridge_load"}.issubset(names))

            pr = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "parallel_reason",
                    "arguments": {"prompt": "What is 2 + 2?", "k": 4, "max_tokens": 10, "verifier": "majority_consensus"},
                },
            })
            assert pr is not None
            pr_obj = json.loads(pr["result"]["content"][0]["text"])
            self.assertEqual(len(pr_obj["candidates"]), 4)
            self.assertIn("best_text", pr_obj)

            with tempfile.TemporaryDirectory(prefix="skv_mcp_test_") as td:
                sv = mcp.handle_rpc({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "cartridge_save",
                        "arguments": {
                            "name": "repo_brief",
                            "text": "def compute_nax_tflops(cores):\n    return cores * 2.8\n",
                            "cartridge_dir": td,
                        },
                    },
                })
                assert sv is not None
                sv_obj = json.loads(sv["result"]["content"][0]["text"])
                self.assertEqual(sv_obj["status"], "saved")
                self.assertGreaterEqual(sv_obj["num_facts"], 1)

                ld = mcp.handle_rpc({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "cartridge_load",
                        "arguments": {
                            "name": "repo_brief",
                            "query_symbol": "compute_nax_tflops",
                            "cartridge_dir": td,
                        },
                    },
                })
                assert ld is not None
                ld_obj = json.loads(ld["result"]["content"][0]["text"])
                self.assertEqual(ld_obj["status"], "loaded")
                self.assertLess(ld_obj["load_ms"], 15.0)
                self.assertIsNotNone(ld_obj.get("fact_lookup"))
                self.assertEqual(ld_obj["fact_lookup"]["symbol"], "compute_nax_tflops")
        finally:
            mcp.close()

    # ------------------------------------------------------------------
    # 5. Phase 5.2 — Native C++20 GrammarDFA Jump-Ahead on Real JSON Schema & EBNF
    # ------------------------------------------------------------------
    def test_06_grammar_dfa_jump_ahead_real_json_schema_and_ebnf(self) -> None:
        tok = self._shared_tokenizer
        model = self._shared_model

        schema = {
            "type": "object",
            "properties": {
                "protocol_version": {"const": "silicon-v5"},
                "verification_status": {"type": "string", "enum": ["verified", "failed"]},
                "confidence_score": {"type": "integer"},
                "summary_note": {"type": "string"},
            },
            "required": ["protocol_version", "verification_status", "confidence_score", "summary_note"],
        }
        dfa = GrammarDFA.from_json_schema(schema, tok)
        try:
            st = dfa.start_state
            self.assertGreater(dfa.num_states, 20)

            # Start state MUST have a long zero-entropy forced prefix covering:
            # `{"protocol_version": "silicon-v5", "verification_status": "`!
            forced_str = dfa.forced_text(st)
            self.assertEqual(forced_str, '{"protocol_version": "silicon-v5", "verification_status": "')

            jumped_ids, next_st = dfa.jump_ahead(st, max_jump=24)
            self.assertGreaterEqual(len(jumped_ids), 8, f"Expected >= 8 forced jump tokens, got {len(jumped_ids)}")
            self.assertLessEqual(len(jumped_ids), 24)
            self.assertEqual(tok.decode(jumped_ids), forced_str)

            # Verify every single jumped token was strictly allowed by allowed_mask along the path!
            cur = st
            for tid in jumped_ids:
                words, cnt = dfa.allowed_mask(cur)
                self.assertGreater(cnt, 0)
                is_set = bool((int(words[tid >> 6]) >> (tid & 63)) & 1)
                self.assertTrue(is_set, f"Jumped token {tid} not set in allowed_mask at state {cur}")
                cur = dfa.advance_token(cur, tid)
                self.assertGreaterEqual(cur, 0)
            self.assertEqual(cur, next_st)

            # Live constrained jump-ahead decode on real model -> guaranteed schema-valid JSON!
            prompt_ids = tok.encode("Return the JSON verification report for SiliconLLM:")
            out = dfa.generate_jump_ahead(model, prompt_ids, max_tokens=64, max_jump=24)
            self.assertGreaterEqual(out["jumped_tokens"], 12)
            self.assertGreater(out["tokens_per_forward"], 1.2)
            if out["accepted"]:
                ver = verify_candidate("json_schema", out["text"], {"schema": schema})
                self.assertTrue(ver.passed, f"Schema validation failed on: {out['text']!r} ({ver.detail})")
        finally:
            dfa.close()

        # EBNF structural template test
        ebnf = '"SELECT " <ident> " FROM " <ident> " ORDER BY " <ident> " " ("ASC" | "DESC") ";"'
        edfa = GrammarDFA.from_ebnf(ebnf, tok)
        try:
            self.assertEqual(edfa.forced_text(edfa.start_state), "SELECT ")
            j_ids, s1 = edfa.jump_ahead(edfa.start_state, max_jump=16)
            self.assertGreaterEqual(len(j_ids), 1)
            self.assertEqual(tok.decode(j_ids), "SELECT ")
            s2 = edfa.advance_bytes(s1, "score")
            self.assertGreaterEqual(s2, 0)
            s3 = edfa.advance_bytes(s2, " ")
            self.assertEqual(edfa.forced_text(s3), "FROM ")
        finally:
            edfa.close()

    # ------------------------------------------------------------------
    # 6. Phase 5.3 — Persistent <5 ms mmap PolarQuant & FP16 Cartridges + StateCell128
    # ------------------------------------------------------------------
    def test_07_mmap_cartridge_sub5ms_reload_statecell128_and_exact_greedy_parity(self) -> None:
        # 6a. StateCell128 deterministic SplitMix64 & exact 128-byte binary layout check
        self.assertEqual(codec_mix64(0x123456789ABCDEF0), codec_mix64(0x123456789ABCDEF0))
        self.assertNotEqual(hash_symbol_64("PagedRadixPool"), hash_symbol_64("GrammarDFA"))
        bank = StateCell128Bank(num_slots=32)
        self.assertTrue(bank.insert_symbol("PagedRadixPool", fact_idx=0, token_start=10, token_len=16, value_preview="16-token CoW pool"))
        hit = bank.lookup_symbol("PagedRadixPool")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit["fact_idx"], 0)
        self.assertEqual(hit["value_preview"], "16-token CoW pool")
        self.assertIsNone(bank.lookup_symbol("DoesNotExist"))

        with tempfile.TemporaryDirectory(prefix="skv_cart_test_") as td:
            store = CartridgeStore(td)

            # 6b. PolarQuant 3.765x RadixPrefixCache subtree save & <5 ms mmap reload with bit-exact parity
            mx.random.seed(2026)
            pcache_src = RadixPrefixCache(max_mb=64.0, kv_quant="polar", head_dim=128)
            seq1 = list(range(10, 138))           # 128 tokens
            seq2 = list(range(10, 74)) + list(range(500, 564))  # shares 64-tok prefix -> split tree!
            kv1 = [(mx.random.normal((1, 4, 128, 128)).astype(mx.float16), mx.random.normal((1, 4, 128, 128)).astype(mx.float16)) for _ in range(4)]
            kv2 = [
                (
                    mx.concatenate([kv1[l][0][:, :, :64, :], mx.random.normal((1, 4, 64, 128)).astype(mx.float16)], axis=2),
                    mx.concatenate([kv1[l][1][:, :, :64, :], mx.random.normal((1, 4, 64, 128)).astype(mx.float16)], axis=2),
                )
                for l in range(4)
            ]
            pcache_src.insert(seq1, kv1)
            pcache_src.insert(seq2, kv2)

            facts = [
                {"symbol": "kv_compression", "value": "3.765x PolarQuant"},
                {"symbol": "page_size", "value": "16 tokens"},
            ]
            sres = store.save_radix_cache("polar_subtree", pcache_src, model_id="synthetic-128", facts=facts)
            self.assertEqual(sres.kv_quant, "polar")
            self.assertEqual(sres.num_nodes, 3)  # root split + 2 branches!

            pcache_dst = RadixPrefixCache(max_mb=64.0, kv_quant="polar", head_dim=128)
            lres = store.load_into_radix_cache("polar_subtree", pcache_dst)
            try:
                self.assertLess(lres.load_ms, 5.0, f"Expected <5 ms PolarQuant cartridge reload, got {lres.load_ms:.2f} ms")
                self.assertEqual(lres.kv_quant, "polar")
                self.assertEqual(lres.num_nodes, 3)
                # O(1) StateCell128 lookup off mmap
                f_hit = lres.cartridge.query_fact("kv_compression")
                self.assertIsNotNone(f_hit)
                assert f_hit is not None
                self.assertEqual(f_hit["value"], "3.765x PolarQuant")

                # Bit-exact raw PolarQuant KV tensor parity across both branches!
                for seq in (seq1, seq2):
                    m_src, r_src = pcache_src.match_prefix_raw(seq, leave_one_token=False, record_stats=False)
                    m_dst, r_dst = pcache_dst.match_prefix_raw(seq, leave_one_token=False, record_stats=False)
                    self.assertEqual(m_src, len(seq))
                    self.assertEqual(m_dst, len(seq))
                    assert r_src is not None and r_dst is not None
                    for l_idx in range(4):
                        for t_idx in range(4):  # kp, km, vp, vm
                            diff = float(mx.max(mx.abs(r_src[l_idx][t_idx].astype(mx.float32) - r_dst[l_idx][t_idx].astype(mx.float32))).item())
                            self.assertEqual(diff, 0.0)
            finally:
                lres.cartridge.close()

            # 6c. Live LLM FP16 cartridge save & <5 ms mmap reload with 100% EXACT greedy continuation parity!
            model = self._shared_model
            tok = self._shared_tokenizer
            eos = self._shared_eos
            doc_prefix = (
                "SiliconLLM Architecture Specification: Unified Memory allows zero-copy mmap cartridges "
                "with 128-byte aligned StateCell128 symbol tables and 16-token CoW pages. "
            )
            question = "Based on the specification, what aligns StateCell128?"
            prefix_ids = tok.encode(doc_prefix)
            full_prompt = tok.encode(doc_prefix + question)
            # Ensure exact prefix token alignment
            common_prefix_len = 0
            while common_prefix_len < min(len(prefix_ids), len(full_prompt) - 1) and prefix_ids[common_prefix_len] == full_prompt[common_prefix_len]:
                common_prefix_len += 1
            exact_prefix = full_prompt[:common_prefix_len]

            # Ground-truth live cold prefill + 16 greedy tokens
            ref_tokens = _greedy_b1_reference(model, full_prompt, 16, eos)

            # Prefill ONLY exact_prefix once, insert into RadixPrefixCache, save .skv cartridge
            layers = getattr(getattr(model, "model", model), "layers", [])
            pre_caches = [KVCache() for _ in layers]
            out_pre = model(mx.array([exact_prefix], dtype=mx.int32), cache=pre_caches)
            mx.eval(out_pre)
            pre_kvs = [(c.keys[..., : c.offset, :], c.values[..., : c.offset, :]) for c in pre_caches]

            live_src = RadixPrefixCache(max_mb=128.0, kv_quant="none", head_dim=int(pre_kvs[0][0].shape[-1]))
            live_src.insert(exact_prefix, pre_kvs)
            store.save_radix_cache(
                "live_spec_doc",
                live_src,
                model_id=self._shared_model_id,
                facts=[{"symbol": "StateCell128", "value": "128-byte aligned"}],
            )

            # Reload into a brand-new empty RadixPrefixCache and verify <5 ms + 100% exact greedy parity!
            live_dst = RadixPrefixCache(max_mb=128.0, kv_quant="none", head_dim=int(pre_kvs[0][0].shape[-1]))
            loaded_live = store.load_into_radix_cache("live_spec_doc", live_dst)
            try:
                self.assertLess(loaded_live.load_ms, 5.0, f"Expected <5 ms live cartridge reload, got {loaded_live.load_ms:.2f} ms")
                matched_n, restored_caches = live_dst.match_prefix(full_prompt, leave_one_token=True)
                self.assertEqual(matched_n, len(exact_prefix))
                assert restored_caches is not None

                # Continue strictly from restored cartridge KV (0 recompute on prefix!)
                suffix_ids = full_prompt[matched_n:]
                logits = model(mx.array([suffix_ids], dtype=mx.int32), cache=restored_caches)
                cur_tok = int(mx.argmax(logits[0, -1]).item())
                got_tokens = [cur_tok]
                for _ in range(15):
                    if cur_tok in eos:
                        break
                    logits = model(mx.array([[cur_tok]], dtype=mx.int32), cache=restored_caches)
                    cur_tok = int(mx.argmax(logits[0, -1]).item())
                    got_tokens.append(cur_tok)
                self.assertEqual(got_tokens, ref_tokens)
            finally:
                loaded_live.cartridge.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
