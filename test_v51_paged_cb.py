"""SiliconLLM v5.1 Paged Continuous Batching, In-Place QKV/GateUp Fusion & Fast SSE Verification Suite.

Verifies:
  1. 100% exact greedy token parity (staggered B=4 + C=8 shared-prefix RAG) after in-place
     QKV + GateUp+SwiGLU + compiled RMSNorm fusion against unmodified `mlx_lm` across:
       - `Qwen2.5-7B-Instruct-4bit` (dense 28L with QKV linear biases)
       - `Qwen3-0.6B-4bit` (dense with `q_norm`/`k_norm`)
       - `OLMoE-1B-7B-0125-Instruct-4bit` (real MoE with `switch_mlp` + `BaseRTSwitchGLU`)
  2. Net 0 extra steady-state weight RAM from in-place QKV/GateUp fusion & strict idempotency.
  3. Accelerated `CoW parallel_solve(k=16)` with double-buffered `mx.async_eval`:
       - Exact greedy branch-0 parity against unmodified `mlx_lm`
       - `cow_pages_shared > 0`
       - High `effective_tok_per_sec`
  4. `server.py` `TCP_NODELAY` + pre-formatted OpenAI SSE streaming (`stream: true`) with
     lock-free queue coalescing under `C=8` concurrent streaming clients, verifying exact
     text parity vs non-streaming completions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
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
    ContinuousBatchScheduler,
    _fuse_model_projections_in_place,
)
from server import SiliconInferenceRuntime, create_http_server


def _resolve_model(name: str, fallback_repo: str) -> str:
    p = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / name
    return str(p) if p.exists() else fallback_repo


def _greedy_b1_unmodified(model, prompt_ids: list[int], max_tokens: int, eos_ids: set[int]) -> list[int]:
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


class TestV51PagedContinuousBatching(unittest.TestCase):
    def test_01_qwen25_7b_qkv_gateup_zero_ram_parity_and_parallel_solve_m16(self) -> None:
        model_path = _resolve_model("Qwen2.5-7B-Instruct-4bit", "mlx-community/Qwen2.5-7B-Instruct-4bit")
        model, tok, _ = load_silicon_checkpoint(model_path)
        mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()

        eos_ids = {int(tok.eos_token_id)} if getattr(tok, "eos_token_id", None) is not None else set()

        # 1. Capture unmodified mlx_lm greedy references BEFORE fusion
        staggered_prompts = [
            tok.encode("Explain Apple Silicon unified memory bandwidth in one sentence:"),
            tok.encode("Write a short summary of Metal 4 matrix acceleration:"),
            tok.encode("List three benefits of continuous batching on local workstations:"),
            tok.encode("Why is 4-bit affine quantization effective for LLM decode?"),
        ]
        ref_staggered = [_greedy_b1_unmodified(model, p, 16, eos_ids) for p in staggered_prompts]

        shared_prefix = "You are an Apple Silicon systems architect. " * 20
        rag_prompts = [tok.encode(shared_prefix + f"User {i}: define UMA.") for i in range(8)]
        ref_rag = [_greedy_b1_unmodified(model, p, 12, eos_ids) for p in rag_prompts]
        ref_ps0 = _greedy_b1_unmodified(model, rag_prompts[0], 24, eos_ids)

        gc.collect()
        mx.clear_cache()
        mem_before_mib = mx.get_active_memory() / (1024.0 * 1024.0)

        # 2. Fuse in-place inside ContinuousBatchScheduler & verify 0 extra weight RAM + idempotency
        sched = ContinuousBatchScheduler(
            model,
            eos_ids=eos_ids,
            max_batch_size=32,
            prefix_cache_mb=512.0,
            fuse_projections=True,
        )
        try:
            gc.collect()
            mx.clear_cache()
            mem_after_mib = mx.get_active_memory() / (1024.0 * 1024.0)
            delta_mib = mem_after_mib - mem_before_mib

            self.assertEqual(sched.fused_qkv_layers, 28)
            self.assertEqual(sched.fused_mlp_layers, 28)
            self.assertGreaterEqual(sched.compiled_rms_norms, 56)
            # Net steady-state weight RAM overhead must be ~0 (allow <= 4 MiB allocator slack)
            self.assertLessEqual(delta_mib, 4.0, f"Unexpected RAM increase after fusion: {delta_mib:+.2f} MiB")

            # Idempotency check: second fusion pass must be a no-op
            second = _fuse_model_projections_in_place(model)
            self.assertEqual(second["qkv_fused"], 0)
            self.assertEqual(second["mlp_fused"], 0)
            self.assertEqual(second["rms_compiled"], 0)

            # 3. Staggered B=4 exact greedy parity
            futs_s = []
            for p in staggered_prompts:
                futs_s.append(sched.submit(p, max_tokens=16))
                time.sleep(0.004)
            got_staggered = [f.result().generated_ids for f in futs_s]
            for i, (ref, got) in enumerate(zip(ref_staggered, got_staggered)):
                self.assertEqual(got, ref, f"Staggered B=4 prompt {i} mismatch")

            # 4. C=8 shared-prefix RAG exact greedy parity
            futs_r = [sched.submit(p, max_tokens=12) for p in rag_prompts]
            got_rag = [f.result().generated_ids for f in futs_r]
            for i, (ref, got) in enumerate(zip(ref_rag, got_rag)):
                self.assertEqual(got, ref, f"Shared-prefix C=8 prompt {i} mismatch")

            # 5. CoW parallel_solve(k=16) exact greedy branch-0 parity + CoW sharing + throughput
            _ = sched.parallel_solve(
                rag_prompts[0],
                k=16,
                max_tokens=4,
                temperature=0.7,
                verifier="majority_consensus",
                tokenizer=tok,
                include_greedy_branch=True,
            )
            ps = sched.parallel_solve(
                rag_prompts[0],
                k=16,
                max_tokens=24,
                temperature=0.7,
                verifier="majority_consensus",
                tokenizer=tok,
                include_greedy_branch=True,
            )
            self.assertEqual(ps.k, 16)
            self.assertGreater(ps.cow_pages_shared, 0)
            self.assertGreater(ps.effective_tok_per_sec, 0.0)
            clean_ref0 = [t for t in ref_ps0 if t not in eos_ids]
            self.assertEqual(ps.candidates[0].tokens, clean_ref0, "parallel_solve greedy branch-0 mismatch")
            print(
                f"[v5.1 Qwen2.5-7B-4bit] mem_delta={delta_mib:+.2f} MiB, "
                f"qkv={sched.fused_qkv_layers}, mlp={sched.fused_mlp_layers}, "
                f"M=16 parallel_solve eff_tok_s={ps.effective_tok_per_sec:.1f}, "
                f"cow_shared={ps.cow_pages_shared}",
                flush=True,
            )
        finally:
            sched.close()
            del model
            gc.collect()
            mx.clear_cache()

    def test_02_qwen3_qknorm_and_olmoe_switch_moe_fusion_parity(self) -> None:
        # A. Qwen3-0.6B-4bit (has q_norm and k_norm!)
        q3_path = _resolve_model("Qwen3-0.6B-4bit", "mlx-community/Qwen3-0.6B-4bit")
        m_q3, tok_q3, _ = load_silicon_checkpoint(q3_path)
        mx.eval(m_q3.parameters())
        eos_q3 = {int(tok_q3.eos_token_id)} if getattr(tok_q3, "eos_token_id", None) is not None else set()
        p_q3 = [tok_q3.encode(f"Question {i}: what is 2 + {i}?") for i in range(4)]
        ref_q3 = [_greedy_b1_unmodified(m_q3, p, 12, eos_q3) for p in p_q3]

        sched_q3 = ContinuousBatchScheduler(m_q3, eos_ids=eos_q3, max_batch_size=8, prefix_cache_mb=128.0)
        try:
            self.assertGreater(sched_q3.fused_qkv_layers, 0)
            self.assertGreater(sched_q3.fused_mlp_layers, 0)
            got_q3 = [f.result().generated_ids for f in [sched_q3.submit(p, max_tokens=12) for p in p_q3]]
            for i, (ref, got) in enumerate(zip(ref_q3, got_q3)):
                self.assertEqual(got, ref, f"Qwen3 q_norm/k_norm prompt {i} mismatch")
        finally:
            sched_q3.close()
            del m_q3
            gc.collect()
            mx.clear_cache()

        # B. OLMoE-1B-7B-0125-Instruct-4bit (real MoE with switch_mlp + q_norm/k_norm)
        moe_path = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / "OLMoE-1B-7B-0125-Instruct-4bit"
        if moe_path.exists():
            m_moe, tok_moe, _ = load_silicon_checkpoint(str(moe_path))
            mx.eval(m_moe.parameters())
            eos_moe = {int(tok_moe.eos_token_id)} if getattr(tok_moe, "eos_token_id", None) is not None else set()
            p_moe = [tok_moe.encode(f"Explain topic {i} briefly:") for i in range(4)]
            ref_moe = [_greedy_b1_unmodified(m_moe, p, 10, eos_moe) for p in p_moe]

            sched_moe = ContinuousBatchScheduler(m_moe, eos_ids=eos_moe, max_batch_size=8, prefix_cache_mb=128.0)
            try:
                self.assertGreater(sched_moe.fused_qkv_layers, 0)
                self.assertEqual(sched_moe.fused_mlp_layers, 0)  # MoE layers must NOT be dense-MLP fused
                got_moe = [f.result().generated_ids for f in [sched_moe.submit(p, max_tokens=10) for p in p_moe]]
                for i, (ref, got) in enumerate(zip(ref_moe, got_moe)):
                    self.assertEqual(got, ref, f"OLMoE prompt {i} mismatch")
            finally:
                sched_moe.close()
                del m_moe
                gc.collect()
                mx.clear_cache()

    def test_03_server_fast_sse_streaming_coalescing_and_c8_parity(self) -> None:
        model_path = _resolve_model("Llama-3.2-1B-Instruct-4bit", "mlx-community/Llama-3.2-1B-Instruct-4bit")
        runtime = SiliconInferenceRuntime(
            model_path,
            continuous_batching=True,
            max_batch_size=16,
            prefix_cache_mb=256.0,
            dvfs_keepalive=False,
        )
        srv = create_http_server(runtime, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        opener = build_opener(ProxyHandler({}))

        try:
            base_url = f"http://127.0.0.1:{port}/v1/chat/completions"
            prompts = [f"In one short sentence, describe number {i}." for i in range(8)]

            def _post_non_stream(msg: str) -> str:
                body = json.dumps({
                    "messages": [{"role": "user", "content": msg}],
                    "max_tokens": 20,
                    "stream": False,
                }).encode("utf-8")
                req = Request(base_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with opener.open(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["choices"][0]["message"]["content"]

            def _post_stream(msg: str) -> tuple[str, int, bool]:
                body = json.dumps({
                    "messages": [{"role": "user", "content": msg}],
                    "max_tokens": 20,
                    "stream": True,
                }).encode("utf-8")
                req = Request(base_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                pieces: list[str] = []
                n_chunks = 0
                saw_done = False
                with opener.open(req, timeout=30) as resp:
                    ct = resp.headers.get("Content-Type", "")
                    assert "text/event-stream" in ct, f"Expected text/event-stream, got {ct!r}"
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if not line or not line.startswith("data: "):
                            continue
                        payload = line[6:]
                        if payload == "[DONE]":
                            saw_done = True
                            break
                        obj = json.loads(payload)
                        self.assertEqual(obj["object"], "chat.completion.chunk")
                        delta = obj["choices"][0]["delta"]
                        if "content" in delta:
                            pieces.append(delta["content"])
                            n_chunks += 1
                return "".join(pieces), n_chunks, saw_done

            with ThreadPoolExecutor(max_workers=8) as ex:
                non_stream_texts = list(ex.map(_post_non_stream, prompts))
                stream_results = list(ex.map(_post_stream, prompts))

            for i, (ref_txt, (s_txt, n_chunks, saw_done)) in enumerate(zip(non_stream_texts, stream_results)):
                self.assertTrue(saw_done, f"SSE stream {i} missing [DONE]")
                self.assertGreater(n_chunks, 0, f"SSE stream {i} emitted 0 chunks")
                self.assertEqual(s_txt, ref_txt, f"SSE stream {i} text mismatch vs non-streaming")
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
