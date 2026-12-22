"""SiliconLLM v5.2 Verification Suite:
  1. 4-Node `Asym-TP=4` Lossless Speculative Decoding (`AsymTPSpeculativeEngine`):
       - `broadcast_int32` synchronizes draft chains across all 4 ranks even when rank-local
         draft models differ (M5 Max vs M5 Pro FP tie-breaking immunity).
       - KV cache `trim()` rewinds rejected draft positions accurately across multi-sweep
         generation and achieves 100% bit-exact token-for-token greedy parity with `L=1`.
       - Both `mode="replicated_draft_lm"` (with zero-redundant-prefill KV rollback) and
         `mode="engram"` (`RadixSessionDrafter`, including `zero_broadcast_engram=True`
         with 0 broadcast calls and `adaptive_k=True` rolling 4-sweep EMA in `K in 0..7`).
       - `SiliconMeshGroup` loopback pre-allocated batched `[1, M, D]` (`M=6`, `D=8192`)
         staging buffers and `broadcast_int32` adaptive-K packets.
  2. `shard_moe_asym_ep` on Mixed MLA (`qkv_a_proj`/`q_b_proj`) + `qkv_proj` +
     `MoEGate` tuple router + `shared_experts.gate_up_proj` + VLM `language_model` wrapper
     (`hydra-1-flash` / `Glm5Next` architecture).
  3. `benchmarks/multinode_head_to_head.py` CLI filtering (`--models`, `--engines`),
     `PY_MLX_LATEST` auto-selection, and draft model resolution.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import threading
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmarks"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from cluster_mesh import (  # noqa: E402
    DTYPE_BFLOAT16,
    DTYPE_FLOAT16,
    DTYPE_INT32,
    SiliconMeshGroup,
)
from tp_sharding import (  # noqa: E402
    AsymEPMoEMLP,
    AsymFusedAttention,
    AsymTPSpeculativeEngine,
    _SpecKVCache,
    shard_model_asym_tp,
    shard_moe_asym_ep,
)


class _InProcessMeshHub:
    """Thread-safe 4-rank collective hub for deterministic multi-rank unit testing."""

    def __init__(self, world_size: int) -> None:
        self.world_size = int(world_size)
        self._barrier = threading.Barrier(self.world_size)
        self._slots: list[np.ndarray | None] = [None] * self.world_size
        self._result: np.ndarray | None = None
        self.all_sum_calls = 0
        self.broadcast_calls = 0
        self._lock = threading.Lock()

    def make_rank_group(self, rank: int) -> "_InProcessRankGroup":
        return _InProcessRankGroup(self, rank)

    def all_sum_np(self, rank: int, arr: np.ndarray) -> np.ndarray:
        self._slots[rank] = arr
        idx = self._barrier.wait()
        if idx == 0:
            with self._lock:
                self.all_sum_calls += 1
            if arr.dtype == np.uint16:
                f32 = sum((s.astype(np.uint32) << 16).view(np.float32) for s in self._slots)
                u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32).astype(np.uint64)
                lsb = (u >> 16) & 1
                self._result = ((u + 0x7FFF + lsb) >> 16).astype(np.uint16).reshape(arr.shape)
            else:
                acc = np.zeros_like(arr, dtype=np.float32 if arr.dtype == np.float16 else arr.dtype)
                for s in self._slots:
                    acc = acc + s.astype(acc.dtype)
                self._result = acc.astype(arr.dtype)
        self._barrier.wait()
        assert self._result is not None
        return self._result.copy()

    def broadcast_int32(self, rank: int, arr: np.ndarray, root: int = 0) -> np.ndarray:
        if rank == root:
            self._slots[0] = np.ascontiguousarray(arr, dtype=np.int32).copy()
        idx = self._barrier.wait()
        if idx == 0:
            with self._lock:
                self.broadcast_calls += 1
            self._result = self._slots[0]
        self._barrier.wait()
        assert self._result is not None
        return self._result.copy()


class _InProcessRankGroup:
    def __init__(self, hub: _InProcessMeshHub, rank: int) -> None:
        self._hub = hub
        self._rank = int(rank)

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._hub.world_size

    def all_sum_mlx(self, x: mx.array) -> mx.array:
        x_c = mx.contiguous(x)
        mx.eval(x_c)
        if x_c.dtype == mx.bfloat16:
            np_in = np.asarray(mx.view(x_c, mx.uint16), dtype=np.uint16)
            np_out = self._hub.all_sum_np(self._rank, np_in)
            return mx.view(mx.array(np_out), mx.bfloat16).reshape(x.shape)
        np_in = np.asarray(x_c)
        np_out = self._hub.all_sum_np(self._rank, np_in)
        return mx.array(np_out, dtype=x.dtype).reshape(x.shape)

    def broadcast_int32(self, values, root: int = 0) -> np.ndarray:
        arr = np.ascontiguousarray(values, dtype=np.int32).reshape(-1)
        return self._hub.broadcast_int32(self._rank, arr, root=root)

    def __call__(self, x: mx.array) -> mx.array:
        return self.all_sum_mlx(x)


# =============================================================================
# Synthetic Toy Models (Dense GQA + Hydra-1-Flash MLA/QKV/SharedExperts MoE)
# =============================================================================

class _ToyQAttn(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.QuantizedLinear(hidden, n_heads * head_dim, bias=False, group_size=64, bits=4)
        self.k_proj = nn.QuantizedLinear(hidden, n_kv_heads * head_dim, bias=False, group_size=64, bits=4)
        self.v_proj = nn.QuantizedLinear(hidden, n_kv_heads * head_dim, bias=False, group_size=64, bits=4)
        self.o_proj = nn.QuantizedLinear(n_heads * head_dim, hidden, bias=False, group_size=64, bits=4)
        self.rope = nn.RoPE(head_dim, traditional=False)

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q)
            k = self.rope(k)
        eff_mask = "causal" if (mask is None and L > 1) else mask
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out)


class _ToyQSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.QuantizedLinear(hidden, inter, bias=False, group_size=64, bits=4)
        self.up_proj = nn.QuantizedLinear(hidden, inter, bias=False, group_size=64, bits=4)
        self.down_proj = nn.QuantizedLinear(inter, hidden, bias=False, group_size=64, bits=4)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyDenseLM(nn.Module):
    def __init__(self, hidden=256, inter=512, n_layers=2, n_heads=16, n_kv_heads=8, head_dim=32, vocab=512):
        super().__init__()

        class _Args:
            tie_word_embeddings = False

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = nn.RMSNorm(hidden)
                self.self_attn = _ToyQAttn(hidden, n_heads, n_kv_heads, head_dim)
                self.post_attention_layernorm = nn.RMSNorm(hidden)
                self.mlp = _ToyQSwiGLU(hidden, inter)

        class _Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                self.layers = [_Block() for _ in range(n_layers)]
                self.norm = nn.RMSNorm(hidden)

        self.args = _Args()
        self.model = _Inner()
        self.lm_head = nn.QuantizedLinear(hidden, vocab, bias=False, group_size=64, bits=4)

    def __call__(self, toks: mx.array, cache=None) -> mx.array:
        h = self.model.embed_tokens(toks).astype(mx.float16)
        for idx, ly in enumerate(self.model.layers):
            c = cache[idx] if cache is not None else None
            h = h + ly.self_attn(ly.input_layernorm(h), cache=c)
            h = h + ly.mlp(ly.post_attention_layernorm(h))
        return self.lm_head(self.model.norm(h))


class _ToyHydraMLAAttn(nn.Module):
    """Mimics Glm5Next / DeepSeek MLA attention (`qkv_a_proj`, `q_b_proj`, `num_heads`, no `n_kv_heads`)."""

    def __init__(self, hidden: int, num_heads: int = 8, q_lora: int = 64, kv_lora: int = 64, head_dim: int = 32):
        super().__init__()
        self.num_heads = num_heads
        self.q_lora_rank = q_lora
        self.kv_lora_rank = kv_lora
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.qkv_a_proj = nn.Linear(hidden, q_lora + kv_lora, bias=False)
        self.q_b_proj = nn.Linear(q_lora, num_heads * head_dim, bias=False)
        self.kv_b_proj = nn.Linear(kv_lora, 2 * num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        B, L, _ = x.shape
        qkv_a = self.qkv_a_proj(x)
        q_lat, kv_lat = mx.split(qkv_a, [self.q_lora_rank], axis=-1)
        q = self.q_b_proj(q_lat).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        kv = self.kv_b_proj(kv_lat).reshape(B, L, self.num_heads, 2 * self.head_dim)
        k, v = mx.split(kv, 2, axis=-1)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        eff_mask = "causal" if (mask is None and L > 1) else mask
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim))


class _ToyFusedQKVAttn(nn.Module):
    """Mimics standard GQA block with fused `qkv_proj`."""

    def __init__(self, hidden: int, n_heads: int = 8, n_kv_heads: int = 4, head_dim: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_dim = n_heads * head_dim
        self.kv_dim = n_kv_heads * head_dim
        self.qkv_proj = nn.QuantizedLinear(hidden, self.q_dim + 2 * self.kv_dim, bias=False, group_size=64, bits=4)
        self.o_proj = nn.QuantizedLinear(self.q_dim, hidden, bias=False, group_size=64, bits=4)
        self.rope = nn.RoPE(head_dim, traditional=False)

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        B, L, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = mx.split(qkv, [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = self.rope(q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3))
        k = self.rope(k.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3))
        v = v.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        eff_mask = "causal" if (mask is None and L > 1) else mask
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, self.q_dim))


class _ToySharedGateUpMLP(nn.Module):
    """Mimics `shared_experts` using fused `gate_up_proj` + `down_proj` (as in hydra-1-flash)."""

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_up_proj = nn.QuantizedLinear(hidden, 2 * inter, bias=False, group_size=64, bits=4)
        self.down_proj = nn.QuantizedLinear(inter, hidden, bias=False, group_size=64, bits=4)

    def __call__(self, x: mx.array) -> mx.array:
        gu = self.gate_up_proj(x)
        g, u = mx.split(gu, 2, axis=-1)
        return self.down_proj(nn.silu(g) * u)


class _ToyMoEGateTuple(nn.Module):
    """Mimics DeepSeekV32 / GlmMoeDsa `MoEGate` returning `(inds, scores)` tuple."""

    def __init__(self, hidden: int, num_experts: int, top_k: int):
        super().__init__()
        self.weight = mx.random.normal((num_experts, hidden)).astype(mx.float16) * (hidden ** -0.5)
        self.top_k = top_k

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = x @ self.weight.T
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        inds = mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(probs, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        return inds, scores


class _ToyQSwitchLinear(nn.Module):
    def __init__(self, num_experts: int, out_dim: int, in_dim: int):
        super().__init__()
        self.bits = 4
        self.group_size = 64
        self.mode = "affine"
        w = (mx.random.normal((num_experts, out_dim, in_dim)) * (in_dim ** -0.5)).astype(mx.float16)
        self.weight, self.scales, self.biases = mx.quantize(w, group_size=64, bits=4)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return mx.gather_qmm(
            x, self.weight, self.scales, self.biases,
            rhs_indices=indices, transpose=True, group_size=64, bits=4,
        )


class _ToyQSwitchGLU(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = _ToyQSwitchLinear(num_experts, inter, hidden)
        self.up_proj = _ToyQSwitchLinear(num_experts, inter, hidden)
        self.down_proj = _ToyQSwitchLinear(num_experts, hidden, inter)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_exp = mx.expand_dims(x, (-2, -3))
        g = self.gate_proj(x_exp, indices)
        u = self.up_proj(x_exp, indices)
        return self.down_proj(nn.silu(g) * u, indices).squeeze(-2)


class _ToyHydraMoEBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int = 32, top_k: int = 4):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = _ToyMoEGateTuple(hidden, num_experts, top_k)
        self.switch_mlp = _ToyQSwitchGLU(num_experts, hidden, inter)
        self.shared_experts = _ToySharedGateUpMLP(hidden, inter)

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self.gate(x)
        y = self.switch_mlp(x, inds)
        y = mx.sum(y * mx.expand_dims(scores, -1).astype(y.dtype), axis=-2)
        return y + self.shared_experts(x)


class _ToyHydraConditionalLM(nn.Module):
    """Mimics `Glm5NextForConditionalGeneration` (`hydra-1-flash`): mixed MLA + QKV + MoE + shared_experts."""

    def __init__(self, hidden: int = 256, inter: int = 256, num_experts: int = 32, top_k: int = 4, vocab: int = 512):
        super().__init__()

        class _Args:
            tie_word_embeddings = False

        class _Layer(nn.Module):
            def __init__(self, use_mla: bool, use_moe: bool):
                super().__init__()
                self.input_layernorm = nn.RMSNorm(hidden)
                self.self_attn = _ToyHydraMLAAttn(hidden) if use_mla else _ToyFusedQKVAttn(hidden)
                self.post_attention_layernorm = nn.RMSNorm(hidden)
                self.mlp = (
                    _ToyHydraMoEBlock(hidden, inter, num_experts=num_experts, top_k=top_k)
                    if use_moe
                    else _ToySharedGateUpMLP(hidden, inter)
                )

        class _TextInner(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                # Layer 0: MLA + dense replace; Layer 1: MLA + MoE; Layer 2: GQA qkv_proj + MoE
                self.layers = [
                    _Layer(use_mla=True, use_moe=False),
                    _Layer(use_mla=True, use_moe=True),
                    _Layer(use_mla=False, use_moe=True),
                ]
                self.norm = nn.RMSNorm(hidden)

        class _LangModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.args = _Args()
                self.model = _TextInner()
                self.lm_head = nn.QuantizedLinear(hidden, vocab, bias=False, group_size=64, bits=4)

            def __call__(self, toks: mx.array) -> mx.array:
                h = self.model.embed_tokens(toks).astype(mx.float16)
                for ly in self.model.layers:
                    h = h + ly.self_attn(ly.input_layernorm(h))
                    h = h + ly.mlp(ly.post_attention_layernorm(h))
                return self.lm_head(self.model.norm(h))

        self.language_model = _LangModel()

    def __call__(self, toks: mx.array) -> mx.array:
        return self.language_model(toks)


def _greedy_reference_l1(model: nn.Module, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    caches = [_SpecKVCache() for _ in range(len(model.model.layers))]
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=caches)
    tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    out = [tok]
    for _ in range(max_new_tokens - 1):
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=caches)
        tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        out.append(tok)
    return out


# =============================================================================
# 1. 4-Node Asym-TP=4 Speculative Decoding Tests
# =============================================================================

class TestV52AsymTP4Speculative(unittest.TestCase):
    def test_01_broadcast_syncs_divergent_rank_local_draft_models_exact_parity(self) -> None:
        """Even if every rank holds a DIFFERENT local draft model, broadcast_int32 guarantees
        all 4 ranks verify identical chains, rewind KV accurately, and match L=1 bit-for-bit."""
        mx.random.seed(5201)
        target_full = _ToyDenseLM()
        mx.eval(target_full.parameters())

        prompt = [5, 11, 23, 47, 5, 11, 23, 47, 99, 102]
        max_new = 24
        ref_tokens = _greedy_reference_l1(target_full, prompt, max_new)

        bw_ratio = [546.0, 546.0, 273.0, 273.0]
        hub = _InProcessMeshHub(4)
        shards = [copy.deepcopy(target_full) for _ in range(4)]
        for r in range(4):
            shard_model_asym_tp(shards[r], bw_ratio, rank=r, group=hub.make_rank_group(r), shard_lm_head=True)

        # Deliberately give each rank a DIFFERENT random draft model to force frequent rejections + KV trim!
        rank_drafts = []
        for r in range(4):
            mx.random.seed(6000 + r)
            dm = _ToyDenseLM(n_layers=1)
            mx.eval(dm.parameters())
            rank_drafts.append(dm)

        outs: list[list[int]] = [[] for _ in range(4)]
        stats: list[dict] = [{} for _ in range(4)]

        def _worker(r: int) -> None:
            eng = AsymTPSpeculativeEngine(
                shards[r],
                rank=r,
                world_size=4,
                mesh_group=hub.make_rank_group(r),
                draft_model=rank_drafts[r],
                draft_k=5,
                mode="replicated_draft_lm",
                adaptive_k=True,
                max_draft_k=7,
            )
            outs[r], stats[r] = eng.generate(prompt, max_new_tokens=max_new)

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for r in range(4):
            self.assertEqual(outs[r], ref_tokens, f"Rank {r} diverged from L=1 greedy under mismatched draft LMs")
            self.assertEqual(stats[r]["draft_mode"], "replicated_draft_lm")
            self.assertTrue(stats[r]["adaptive_k"])
            self.assertLessEqual(stats[r]["final_draft_k"], 7)
            self.assertGreaterEqual(stats[r]["final_draft_k"], 0)
        self.assertGreater(hub.broadcast_calls, 0)

    def test_02_ideal_draft_lm_zero_redundant_prefill_kv_commit(self) -> None:
        """Ideal draft LM achieves full K+1 acceptance (bonus token path) with exact L=1 parity."""
        mx.random.seed(5202)
        target_full = _ToyDenseLM()
        mx.eval(target_full.parameters())

        prompt = [3, 14, 15, 92, 65, 35, 89, 79]
        max_new = 22
        ref_tokens = _greedy_reference_l1(target_full, prompt, max_new)

        bw_ratio = [3.0, 3.0, 1.0, 1.0]
        hub = _InProcessMeshHub(4)
        shards = [copy.deepcopy(target_full) for _ in range(4)]
        for r in range(4):
            shard_model_asym_tp(shards[r], bw_ratio, rank=r, group=hub.make_rank_group(r), shard_lm_head=True)
        draft_ideal = copy.deepcopy(target_full)

        outs: list[list[int]] = [[] for _ in range(4)]
        stats: list[dict] = [{} for _ in range(4)]

        def _worker_r0_draft(r: int) -> None:
            eng = AsymTPSpeculativeEngine(
                shards[r],
                rank=r,
                world_size=4,
                mesh_group=hub.make_rank_group(r),
                draft_model=draft_ideal if r == 0 else None,
                draft_k=5,
                adaptive_k=True,
                max_draft_k=7,
                zero_broadcast_engram=False,
            )
            outs[r], stats[r] = eng.generate(prompt, max_new_tokens=max_new)

        threads = [threading.Thread(target=_worker_r0_draft, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for r in range(4):
            self.assertEqual(outs[r], ref_tokens, f"Rank {r} diverged from L=1 greedy")
        self.assertGreaterEqual(stats[0]["tokens_per_sweep"], 4.5)

    def test_03_zero_broadcast_engram_mode_exact_parity_and_zero_broadcasts(self) -> None:
        """All 4 ranks run deterministic RadixSessionDrafter locally with ZERO broadcast_int32 calls."""
        mx.random.seed(5203)
        target_full = _ToyDenseLM()
        mx.eval(target_full.parameters())

        prompt = [10, 20, 30, 40, 10, 20, 30, 40, 10, 20]
        max_new = 18
        ref_tokens = _greedy_reference_l1(target_full, prompt, max_new)

        bw_ratio = [3.0, 3.0, 1.0, 1.0]
        hub = _InProcessMeshHub(4)
        shards = [copy.deepcopy(target_full) for _ in range(4)]
        for r in range(4):
            shard_model_asym_tp(shards[r], bw_ratio, rank=r, group=hub.make_rank_group(r), shard_lm_head=True)

        outs: list[list[int]] = [[] for _ in range(4)]
        stats: list[dict] = [{} for _ in range(4)]

        def _worker(r: int) -> None:
            eng = AsymTPSpeculativeEngine(
                shards[r],
                rank=r,
                world_size=4,
                mesh_group=hub.make_rank_group(r),
                draft_model=None,
                draft_k=5,
                mode="engram",
                adaptive_k=True,
                max_draft_k=7,
                zero_broadcast_engram=True,
            )
            outs[r], stats[r] = eng.generate(prompt, max_new_tokens=max_new)

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(hub.broadcast_calls, 0, "Expected ZERO broadcast_int32 calls in zero_broadcast_engram mode")
        for r in range(4):
            self.assertEqual(outs[r], ref_tokens, f"Zero-broadcast engram rank {r} diverged from L=1")
            self.assertTrue(stats[r]["zero_broadcast_engram"])
            self.assertIn(stats[r]["draft_mode"], ("engram", "ngram"))

    def test_04_silicon_mesh_group_loopback_batched_staging_buffers(self) -> None:
        """Verify SiliconMeshGroup pre-allocates batched [1, M, D] (M=6, D=8192) staging buffers."""
        cfg = {
            "topology": "hierarchical_4n",
            "loopback": True,
            "tiers": [[0, 1], [2, 3]],
            "cross_tier_pairs": [[0, 2], [1, 3]],
        }
        with SiliconMeshGroup(rank=0, world_size=4, mesh_config=cfg) as grp:
            self.assertIn((6 * 8192, DTYPE_BFLOAT16), grp._staging_out)
            self.assertIn((6 * 8192, DTYPE_FLOAT16), grp._staging_out)
            self.assertIn((9, DTYPE_INT32), grp._staging_out)

            x = mx.random.normal((1, 6, 8192), dtype=mx.bfloat16)
            mx.eval(x)
            buf_id_before = id(grp._staging_out[(6 * 8192, DTYPE_BFLOAT16)])
            y = grp.all_sum_mlx(x)
            mx.eval(y)
            self.assertEqual(buf_id_before, id(grp._staging_out[(6 * 8192, DTYPE_BFLOAT16)]))
            self.assertTrue(bool(mx.array_equal(x, y).item()))

            pkt = np.array([5, 101, 202, 303, 404, 505, 606, 0, 0], dtype=np.int32)
            out_pkt = grp.broadcast_int32(pkt, root=0)
            self.assertTrue(np.array_equal(pkt, out_pkt))


# =============================================================================
# 2. Hydra-1-Flash (Mixed MLA + QKV + MoEGate + shared_experts.gate_up_proj) Asym-EP
# =============================================================================

class TestV52HydraAsymEP(unittest.TestCase):
    def test_01_shard_moe_asym_ep_hydra_mixed_mla_qkv_shared_experts_2n_and_4n(self) -> None:
        mx.random.seed(5210)
        model_full = _ToyHydraConditionalLM(hidden=256, inter=256, num_experts=32, top_k=4, vocab=512)
        mx.eval(model_full.parameters())

        toks = mx.array([[4, 17, 63, 128, 250, 9]], dtype=mx.int32)
        logits_ref = model_full(toks)
        mx.eval(logits_ref)

        # Test 2-Node (1:1, e.g. 2n_m5_max_1xtb5) and 4-Node (3:3:1:1, e.g. 4n_mega_352g)
        for world_size, ratios, expected_experts in [
            (2, [1.0, 1.0], [16, 16]),
            (4, [3.0, 3.0, 1.0, 1.0], [12, 12, 4, 4]),
        ]:
            hub = _InProcessMeshHub(world_size)
            shards = [copy.deepcopy(model_full) for _ in range(world_size)]
            plans = [
                shard_moe_asym_ep(
                    shards[r],
                    rank=r,
                    world_size=world_size,
                    ratios=ratios,
                    mesh_group=hub.make_rank_group(r),
                    shard_attention_tp=True,  # Must skip MLA layers and only shard GQA layer 2!
                    shard_lm_head=False,
                )
                for r in range(world_size)
            ]

            self.assertEqual(plans[0].expert_counts_per_rank, expected_experts)
            for r in range(world_size):
                layers = shards[r].language_model.model.layers
                # Layer 0 & 1 are MLA -> preserved untouched (not converted to AsymFusedAttention)
                self.assertIsInstance(layers[0].self_attn, _ToyHydraMLAAttn)
                self.assertIsInstance(layers[1].self_attn, _ToyHydraMLAAttn)
                # Layer 2 is standard GQA qkv_proj -> converted to AsymFusedAttention!
                self.assertIsInstance(layers[2].self_attn, AsymFusedAttention)
                # MoE layers 1 & 2 -> AsymEPMoEMLP with shared_experts ONLY on rank 0
                for ly_idx in (1, 2):
                    self.assertIsInstance(layers[ly_idx].mlp, AsymEPMoEMLP)
                    self.assertEqual(layers[ly_idx].mlp.switch_mlp.num_local_experts, expected_experts[r])
                    if r == 0:
                        self.assertTrue(hasattr(layers[ly_idx].mlp, "shared_experts"))
                    else:
                        self.assertFalse(hasattr(layers[ly_idx].mlp, "shared_experts"))

            rank_logits: list[mx.array | None] = [None] * world_size

            def _worker(r: int) -> None:
                y = shards[r](toks)
                mx.eval(y)
                rank_logits[r] = y

            threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            for r in range(world_size):
                y_r = rank_logits[r]
                assert y_r is not None
                max_err = float(mx.max(mx.abs(logits_ref.astype(mx.float32) - y_r.astype(mx.float32))).item())
                self.assertLess(max_err, 1e-2, f"Hydra Asym-EP W={world_size} rank {r} max_err={max_err}")
                self.assertEqual(mx.argmax(logits_ref, axis=-1).tolist(), mx.argmax(y_r, axis=-1).tolist())


# =============================================================================
# 3. Benchmark CLI Filtering & PY_MLX_LATEST Auto-Selection
# =============================================================================

class TestV52MultinodeCLIFiltering(unittest.TestCase):
    def test_01_filter_helpers_and_mlx_latest_selection(self) -> None:
        import multinode_head_to_head as mh2h

        self.assertEqual(
            mh2h._resolve_filtered_list(["qwen3-30b-a3b", "llama33-70b"], None),
            ["qwen3-30b-a3b", "llama33-70b"],
        )
        self.assertEqual(
            mh2h._resolve_filtered_list(["qwen3-30b-a3b", "llama33-70b"], ["hydra-1-flash"], allow_extra=True),
            ["hydra-1-flash"],
        )
        self.assertEqual(
            mh2h._resolve_filtered_list(
                ["siliconllm_v5_asym_tp4", "siliconllm_v52_asym_tp4_spec"],
                ["siliconllm_v52_asym_tp4_spec"],
            ),
            ["siliconllm_v52_asym_tp4_spec"],
        )

        py_std, _ = mh2h._select_python_and_launch("llama33-70b")
        self.assertEqual(py_std, mh2h.PY_SILICON)

        py_hydra, _ = mh2h._select_python_and_launch("hydra-1-flash")
        if Path(mh2h.PY_MLX_VLM).exists():
            self.assertEqual(py_hydra, mh2h.PY_MLX_VLM)
        elif Path(mh2h.PY_MLX_LATEST).exists():
            self.assertEqual(py_hydra, mh2h.PY_MLX_LATEST)
        else:
            self.assertEqual(py_hydra, mh2h.PY_SILICON)

        py_ds, _ = mh2h._select_python_and_launch("deepseek-v41-flash")
        if Path(mh2h.PY_MLX_LATEST).exists():
            self.assertEqual(py_ds, mh2h.PY_MLX_LATEST)
        else:
            self.assertEqual(py_ds, mh2h.PY_SILICON)


if __name__ == "__main__":
    unittest.main(verbosity=2)
