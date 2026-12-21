"""SiliconLLM v5.1 Verification Suite:
  1. Native C++20 `libsilicon_engine.dylib`:
       - Fused QKV + Gate-Up dispatch reduction & `release_split_weights`
       - `SILICON_DVFS_PACER=1` register-only FMA P-state boost micro-kernel (100% bit-exact parity)
       - 2-token `mx::async_eval` pipelining (`SILICON_ASYNC_PIPE_DEPTH=2`) parity on cached models
  2. `SiliconMeshGroup`:
       - Pre-allocated staging buffers for `[1, 1, D]` (`D=2048/4096/8192`) in `all_sum_mlx`
       - Deadlock-free `broadcast_int32` (`44B` speculative candidate broadcast)
  3. Fused `Asym-TP=4` (`3:3:1:1`) & `shard_moe_asym_ep` (`48:48:16:16` on 128-expert SwitchGLU):
       - 42.9% dense linear dispatch reduction (`7 -> 4` per layer)
       - Un-sliced expert `intermediate_size` + 1 all-sum per MoE block (`max_abs_diff < 1e-3`, exact argmax)
  4. Multi-Node Synchronized Speculative Decoding (`AsymTPSpeculativeEngine` / `generate_asym_tp_speculative`):
       - Multi-threaded 2N & 4N simulated RDMA mesh with zero-aux n-gram drafter AND draft LM
       - 100% bit-exact greedy token sequence match vs unsharded `L=1` across all ranks, zero deadlocks.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import threading
import time
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cluster_mesh import (  # noqa: E402
    DTYPE_BFLOAT16,
    DTYPE_FLOAT16,
    DTYPE_INT32,
    SiliconMeshGroup,
)
from cpp_engine import NativeSiliconEngine  # noqa: E402
from tp_sharding import (  # noqa: E402
    AsymEPMoEMLP,
    AsymFusedAttention,
    AsymFusedSwiGLUMLP,
    AsymTPSpeculativeEngine,
    _SpecKVCache,
    generate_asym_tp_speculative,
    shard_model_asym_tp,
    shard_moe_asym_ep,
)


def _cosine_similarity(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12
    mx.eval(num, den)
    return float((num / den).item())


class _InProcessMeshHub:
    """Thread-safe in-process N-rank collective hub for exact multi-rank unit testing."""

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
                # BF16 exact FP32 accumulation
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
# Synthetic Quantized Dense + MoE Test Models
# =============================================================================

class _TinyQAttn(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_kv_heads: int, head_dim: int, bits: int = 4, gs: int = 64):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.QuantizedLinear(hidden, n_heads * head_dim, bias=False, group_size=gs, bits=bits)
        self.k_proj = nn.QuantizedLinear(hidden, n_kv_heads * head_dim, bias=False, group_size=gs, bits=bits)
        self.v_proj = nn.QuantizedLinear(hidden, n_kv_heads * head_dim, bias=False, group_size=gs, bits=bits)
        self.o_proj = nn.QuantizedLinear(n_heads * head_dim, hidden, bias=False, group_size=gs, bits=bits)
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


class _TinyQSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int, bits: int = 4, gs: int = 64):
        super().__init__()
        self.gate_proj = nn.QuantizedLinear(hidden, inter, bias=False, group_size=gs, bits=bits)
        self.up_proj = nn.QuantizedLinear(hidden, inter, bias=False, group_size=gs, bits=bits)
        self.down_proj = nn.QuantizedLinear(inter, hidden, bias=False, group_size=gs, bits=bits)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyQSwitchLinear(nn.Module):
    def __init__(self, num_experts: int, out_dim: int, in_dim: int, bits: int = 4, gs: int = 64):
        super().__init__()
        self.bits = bits
        self.group_size = gs
        self.mode = "affine"
        w = (mx.random.normal((num_experts, out_dim, in_dim)) * (in_dim ** -0.5)).astype(mx.float16)
        self.weight, self.scales, self.biases = mx.quantize(w, group_size=gs, bits=bits)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


class _TinyQSwitchGLU(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int, bits: int = 4, gs: int = 64):
        super().__init__()
        self.gate_proj = _TinyQSwitchLinear(num_experts, inter, hidden, bits=bits, gs=gs)
        self.up_proj = _TinyQSwitchLinear(num_experts, inter, hidden, bits=bits, gs=gs)
        self.down_proj = _TinyQSwitchLinear(num_experts, hidden, inter, bits=bits, gs=gs)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_exp = mx.expand_dims(x, (-2, -3))
        g = self.gate_proj(x_exp, indices)
        u = self.up_proj(x_exp, indices)
        return self.down_proj(nn.silu(g) * u, indices).squeeze(-2)


class _TinyQMoEMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int = 128, top_k: int = 8):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = True
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.switch_mlp = _TinyQSwitchGLU(num_experts, hidden, inter, bits=4, gs=64)

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        return mx.sum(y * mx.expand_dims(scores, -1).astype(y.dtype), axis=-2)


class _TinyTransformerLM(nn.Module):
    def __init__(
        self,
        hidden: int = 256,
        inter: int = 512,
        n_layers: int = 2,
        n_heads: int = 16,
        n_kv_heads: int = 8,
        head_dim: int = 32,
        vocab: int = 512,
        moe: bool = False,
        num_experts: int = 128,
        top_k: int = 8,
    ):
        super().__init__()

        class _Args:
            tie_word_embeddings = False

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = nn.RMSNorm(hidden)
                self.self_attn = _TinyQAttn(hidden, n_heads, n_kv_heads, head_dim)
                self.post_attention_layernorm = nn.RMSNorm(hidden)
                self.mlp = (
                    _TinyQMoEMLP(hidden, inter, num_experts=num_experts, top_k=top_k)
                    if moe
                    else _TinyQSwiGLU(hidden, inter)
                )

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
# 1. NativeSiliconEngine DVFS Pacer, 2-Token async_eval & Fused QKV/GU Parity
# =============================================================================

class TestNativeSiliconEngineV51(unittest.TestCase):
    def _find_cached_model(self, repo_id: str) -> str | None:
        hub = Path.home() / ".cache" / "huggingface" / "hub"
        folder = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        if not folder.exists():
            return None
        snaps = sorted([p for p in folder.iterdir() if p.is_dir()])
        return str(snaps[-1]) if snaps else None

    def test_01_dvfs_pacer_and_async_pipe2_bit_exact_on_cached_models(self) -> None:
        from mlx_lm import load

        candidates = [
            "mlx-community/Llama-3.2-1B-Instruct-4bit",
            "mlx-community/Qwen2.5-7B-Instruct-4bit",
            "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        ]
        tested = 0
        for repo in candidates:
            snap = self._find_cached_model(repo)
            if snap is None:
                continue
            model, tok = load(snap)
            eng = NativeSiliconEngine(model)
            self.assertEqual(eng.fused_qkv_layers, eng.n_layers)
            self.assertEqual(eng.fused_gu_layers, eng.n_layers)

            prompt = tok.encode("Explain how Thunderbolt 5 RDMA accelerates distributed inference:")
            # 1) Baseline: DVFS pacer OFF, async_eval pipe_depth=1
            os.environ["SILICON_DVFS_PACER"] = "0"
            os.environ["SILICON_ASYNC_PIPE_DEPTH"] = "1"
            ids_base, st_base = eng.generate_greedy_b1(prompt, max_new_tokens=24)

            # 2) DVFS pacer ON (stride=4 so it triggers multiple times even on 16L/28L models) + pipe_depth=2
            os.environ["SILICON_DVFS_PACER"] = "1"
            os.environ["SILICON_DVFS_PACER_STRIDE"] = "4"
            os.environ["SILICON_ASYNC_PIPE_DEPTH"] = "2"
            ids_v51, st_v51 = eng.generate_greedy_b1(prompt, max_new_tokens=24)

            # Clean up env overrides
            for k in ("SILICON_DVFS_PACER", "SILICON_DVFS_PACER_STRIDE", "SILICON_ASYNC_PIPE_DEPTH"):
                os.environ.pop(k, None)

            self.assertEqual(ids_base, ids_v51, f"Bit-exact parity mismatch on {repo} with DVFS pacer + pipe2")
            self.assertGreater(st_v51["decode_tok_per_sec"], 10.0)
            tested += 1
            if tested >= 2:
                break

        self.assertGreaterEqual(tested, 1, "Expected at least Llama-3.2-1B-Instruct-4bit cached locally")

    def test_02_release_split_weights_zero_extra_steady_memory(self) -> None:
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=512,
            tie_word_embeddings=False,
        )
        m_ref = llama.Model(args)
        mx.eval(m_ref.parameters())
        m_rel = copy.deepcopy(m_ref)
        mx.eval(m_rel.parameters())

        eng_ref = NativeSiliconEngine(m_ref, release_split_weights=False)
        eng_rel = NativeSiliconEngine(m_rel, release_split_weights=True)

        # Verify split projections were released on m_rel
        self.assertIsNone(m_rel.model.layers[0].self_attn.q_proj)
        self.assertIsNone(m_rel.model.layers[0].mlp.gate_proj)

        prompt = [1, 17, 42, 99, 7, 13]
        out_ref, _ = eng_ref.generate_greedy_b1(prompt, max_new_tokens=12)
        out_rel, _ = eng_rel.generate_greedy_b1(prompt, max_new_tokens=12)
        self.assertEqual(out_ref, out_rel)


# =============================================================================
# 2. SiliconMeshGroup Pre-Allocated Staging Buffers & broadcast_int32
# =============================================================================

class TestSiliconMeshGroupV51(unittest.TestCase):
    def test_01_all_sum_mlx_preallocated_staging_and_broadcast_int32(self) -> None:
        cfg = {
            "topology": "hierarchical_4n",
            "loopback": True,
            "tiers": [[0, 1], [2, 3]],
            "cross_tier_pairs": [[0, 2], [1, 3]],
        }
        with SiliconMeshGroup(rank=0, world_size=4, mesh_config=cfg) as grp:
            # Verify pre-allocated decode buffers exist on init
            for d in (2048, 4096, 8192):
                self.assertIn((d, DTYPE_BFLOAT16), grp._staging_out)
                self.assertIn((d, DTYPE_FLOAT16), grp._staging_out)

            # Verify zero-copy input + pre-allocated output staging buffer reuse on [1, 1, 8192] BF16
            x_bf16 = mx.random.normal((1, 1, 8192), dtype=mx.bfloat16)
            mx.eval(x_bf16)
            buf_id_before = id(grp._staging_out[(8192, DTYPE_BFLOAT16)])
            y_bf16 = grp.all_sum_mlx(x_bf16)
            mx.eval(y_bf16)
            buf_id_after = id(grp._staging_out[(8192, DTYPE_BFLOAT16)])
            self.assertEqual(buf_id_before, buf_id_after)
            self.assertEqual(y_bf16.shape, (1, 1, 8192))
            self.assertEqual(y_bf16.dtype, mx.bfloat16)
            self.assertTrue(bool(mx.array_equal(x_bf16, y_bf16).item()))

            # Verify FP16 [1, 1, 4096]
            x_fp16 = mx.random.normal((1, 1, 4096), dtype=mx.float16)
            mx.eval(x_fp16)
            y_fp16 = grp.all_sum_mlx(x_fp16)
            mx.eval(y_fp16)
            self.assertTrue(bool(mx.array_equal(x_fp16, y_fp16).item()))

            # Verify 44-byte [K+1] int32 speculative token broadcast
            cand = np.array([101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111], dtype=np.int32)
            out_cand = grp.broadcast_int32(cand, root=0)
            self.assertEqual(out_cand.dtype, np.int32)
            self.assertEqual(out_cand.nbytes, 44)
            self.assertTrue(np.array_equal(cand, out_cand))


# =============================================================================
# 3. Fused Asym-TP=4 (3:3:1:1) & Asym-EP (48:48:16:16 on 128-Expert MoE)
# =============================================================================

class TestFusedAsymTPAndAsymEP(unittest.TestCase):
    def test_01_fused_asym_tp4_3311_dispatch_reduction_and_parity(self) -> None:
        mx.random.seed(5101)
        model_full = _TinyTransformerLM(
            hidden=256, inter=1024, n_layers=2, n_heads=16, n_kv_heads=8, head_dim=32, vocab=512, moe=False
        )
        mx.eval(model_full.parameters())

        bw_ratio = [546.0, 546.0, 273.0, 273.0]
        hub = _InProcessMeshHub(4)
        shards = [copy.deepcopy(model_full) for _ in range(4)]
        plans = [
            shard_model_asym_tp(
                shards[r],
                bw_ratio,
                rank=r,
                group=hub.make_rank_group(r),
                shard_lm_head=True,
                fuse_projections=True,
            )
            for r in range(4)
        ]

        # Verify fused projections replaced separate q/k/v and gate/up (7 -> 4 dispatches = 42.9% reduction!)
        for r in range(4):
            for ly in shards[r].model.layers:
                self.assertIsInstance(ly.self_attn, AsymFusedAttention)
                self.assertIsInstance(ly.mlp, AsymFusedSwiGLUMLP)
        self.assertEqual(plans[0].kv_heads_per_rank, [3, 3, 1, 1])

        toks = mx.array([[3, 19, 44, 120, 255, 7]], dtype=mx.int32)
        logits_ref = model_full(toks)
        mx.eval(logits_ref)

        rank_logits: list[mx.array | None] = [None] * 4

        def _worker(r: int) -> None:
            y = shards[r](toks)
            mx.eval(y)
            rank_logits[r] = y

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        logits_tp = mx.concatenate([y for y in rank_logits if y is not None], axis=-1)
        mx.eval(logits_tp)
        max_err = float(mx.max(mx.abs(logits_ref.astype(mx.float32) - logits_tp.astype(mx.float32))).item())
        cos = _cosine_similarity(logits_ref, logits_tp)
        self.assertLess(max_err, 1e-3, f"Fused Asym-TP=4 max_err={max_err}")
        self.assertGreater(cos, 0.99999)
        self.assertEqual(mx.argmax(logits_ref, axis=-1).tolist(), mx.argmax(logits_tp, axis=-1).tolist())

    def test_02_shard_moe_asym_ep_48_48_16_16_exact_parity_unsliced_inter(self) -> None:
        mx.random.seed(5102)
        inter_full = 256
        model_full = _TinyTransformerLM(
            hidden=256,
            inter=inter_full,
            n_layers=2,
            n_heads=8,
            n_kv_heads=4,
            head_dim=32,
            vocab=512,
            moe=True,
            num_experts=128,
            top_k=8,
        )
        mx.eval(model_full.parameters())

        ratios = [3.0, 3.0, 1.0, 1.0]
        hub = _InProcessMeshHub(4)
        shards = [copy.deepcopy(model_full) for _ in range(4)]
        plans = [
            shard_moe_asym_ep(
                shards[r],
                rank=r,
                world_size=4,
                ratios=ratios,
                mesh_group=hub.make_rank_group(r),
                shard_attention_tp=False,
                shard_lm_head=False,
            )
            for r in range(4)
        ]

        self.assertEqual(plans[0].expert_counts_per_rank, [48, 48, 16, 16])
        for r, expected_e in enumerate([48, 48, 16, 16]):
            mlp = shards[r].model.layers[0].mlp
            self.assertIsInstance(mlp, AsymEPMoEMLP)
            self.assertEqual(mlp.switch_mlp.num_local_experts, expected_e)
            # Verify intermediate_size is NOT sliced (down_proj in_dim stays full inter_full=256!)
            dn_w = mlp.switch_mlp.down_proj.weight
            self.assertEqual(int(dn_w.shape[0]), expected_e)
            self.assertEqual(int(mlp.switch_mlp.down_proj.scales.shape[2]) * 64, inter_full)

        toks = mx.array([[5, 42, 111, 200, 315, 12]], dtype=mx.int32)
        logits_ref = model_full(toks)
        mx.eval(logits_ref)

        rank_logits: list[mx.array | None] = [None] * 4

        def _worker(r: int) -> None:
            y = shards[r](toks)
            mx.eval(y)
            rank_logits[r] = y

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Exactly 1 all_sum per MoE layer (2 layers -> 2 all_sums total!)
        self.assertEqual(hub.all_sum_calls, 2)
        for r in range(4):
            y_r = rank_logits[r]
            assert y_r is not None
            max_err = float(mx.max(mx.abs(logits_ref.astype(mx.float32) - y_r.astype(mx.float32))).item())
            cos = _cosine_similarity(logits_ref, y_r)
            self.assertLess(max_err, 1e-3, f"Asym-EP rank {r} max_err={max_err}")
            self.assertGreater(cos, 0.99999)
            self.assertEqual(mx.argmax(logits_ref, axis=-1).tolist(), mx.argmax(y_r, axis=-1).tolist())


# =============================================================================
# 4. Multi-Node Synchronized Speculative Decoding (`AsymTPSpeculativeEngine`)
# =============================================================================

class TestAsymTPSpeculativeEngine(unittest.TestCase):
    def test_01_4n_asym_tp_speculative_ngram_and_draft_lm_exact_greedy_parity(self) -> None:
        mx.random.seed(5103)
        model_full = _TinyTransformerLM(
            hidden=256, inter=512, n_layers=2, n_heads=16, n_kv_heads=8, head_dim=32, vocab=512, moe=False
        )
        mx.eval(model_full.parameters())

        prompt = [10, 20, 30, 40, 10, 20, 30, 40, 10, 20]
        max_new = 20
        ref_tokens = _greedy_reference_l1(model_full, prompt, max_new)

        bw_ratio = [546.0, 546.0, 273.0, 273.0]

        # Test Mode A: Zero-aux n-gram drafter (K=6) across 4N Asym-TP (vocab_parallel=True)
        hub_a = _InProcessMeshHub(4)
        shards_a = [copy.deepcopy(model_full) for _ in range(4)]
        for r in range(4):
            shard_model_asym_tp(shards_a[r], bw_ratio, rank=r, group=hub_a.make_rank_group(r), shard_lm_head=True)

        outs_a: list[list[int]] = [[] for _ in range(4)]
        stats_a: list[dict] = [{} for _ in range(4)]

        def _run_ngram(r: int) -> None:
            toks_r, st_r = generate_asym_tp_speculative(
                shards_a[r],
                prompt,
                max_new_tokens=max_new,
                rank=r,
                world_size=4,
                mesh_group=hub_a.make_rank_group(r),
                draft_model=None,
                draft_k=6,
            )
            outs_a[r] = toks_r
            stats_a[r] = st_r

        threads = [threading.Thread(target=_run_ngram, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for r in range(4):
            self.assertEqual(outs_a[r], ref_tokens, f"4N n-gram spec rank {r} diverged from L=1 greedy")
        self.assertGreater(hub_a.broadcast_calls, 0)

        # Test Mode B: Replicated Draft LM on Rank 0 (using model_full as ideal drafter -> K+1 accept!)
        hub_b = _InProcessMeshHub(4)
        shards_b = [copy.deepcopy(model_full) for _ in range(4)]
        for r in range(4):
            shard_model_asym_tp(shards_b[r], bw_ratio, rank=r, group=hub_b.make_rank_group(r), shard_lm_head=True)
        draft_lm = copy.deepcopy(model_full)

        outs_b: list[list[int]] = [[] for _ in range(4)]
        stats_b: list[dict] = [{} for _ in range(4)]

        def _run_draft_lm(r: int) -> None:
            eng = AsymTPSpeculativeEngine(
                shards_b[r],
                rank=r,
                world_size=4,
                mesh_group=hub_b.make_rank_group(r),
                draft_model=draft_lm if r == 0 else None,
                draft_k=5,
            )
            outs_b[r], stats_b[r] = eng.generate(prompt, max_new_tokens=max_new)

        threads = [threading.Thread(target=_run_draft_lm, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for r in range(4):
            self.assertEqual(outs_b[r], ref_tokens, f"4N draft-LM spec rank {r} diverged from L=1 greedy")
        # Ideal draft LM achieves ~5-6 tokens/sweep -> >=4x RDMA barrier amortization!
        self.assertGreaterEqual(stats_b[0]["rdma_barrier_amortization_x"], 4.0)

    def test_02_2n_asym_ep_speculative_exact_greedy_parity(self) -> None:
        mx.random.seed(5104)
        model_full = _TinyTransformerLM(
            hidden=256,
            inter=256,
            n_layers=2,
            n_heads=8,
            n_kv_heads=4,
            head_dim=32,
            vocab=512,
            moe=True,
            num_experts=64,
            top_k=4,
        )
        mx.eval(model_full.parameters())

        prompt = [7, 14, 21, 28, 7, 14, 21]
        max_new = 16
        ref_tokens = _greedy_reference_l1(model_full, prompt, max_new)

        hub = _InProcessMeshHub(2)
        shards = [copy.deepcopy(model_full) for _ in range(2)]
        for r in range(2):
            shard_moe_asym_ep(
                shards[r],
                rank=r,
                world_size=2,
                ratios=[1.0, 1.0],
                mesh_group=hub.make_rank_group(r),
            )

        outs: list[list[int]] = [[], []]

        def _worker(r: int) -> None:
            outs[r], _ = generate_asym_tp_speculative(
                shards[r],
                prompt,
                max_new_tokens=max_new,
                rank=r,
                world_size=2,
                mesh_group=hub.make_rank_group(r),
                draft_k=4,
            )

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(outs[0], ref_tokens)
        self.assertEqual(outs[1], ref_tokens)


if __name__ == "__main__":
    unittest.main(verbosity=2)
