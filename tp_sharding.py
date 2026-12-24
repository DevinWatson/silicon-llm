"""In-memory Tensor-Parallel (TP=2..W) model sharding for SiliconLLM & NativeSiliconEngine.

Supports exact mathematical TP sharding across:
  - Dense BF16/FP16 (`nn.Linear`) and Stock 4-bit Affine (`nn.QuantizedLinear`)
  - 2/3-Bit Hadamard-GPTQ (`HadamardAttention`, `HadamardSwiGLUMLP`, `HadamardQuantizedLinear`)
  - Sparse MoE (`SwitchGLU` / `QuantizedSwitchLinear` & `HadamardMoEMLP`, 64/128+ experts)
  - Hybrid O(1)-State `GatedDeltaNetAttention` (fused or unfused QKV + `gates_proj` head-block sharding)
  - Vocab-Parallel `lm_head` row sharding (`[V_local, H]`) for 64-byte `all_gather` exact global argmax

Block-Diagonal FWHT Commutativity:
  - Whenever `pick_fwht_block(full_dim) == pick_fwht_block(full_dim // world_size)` (e.g. Qwen2.5-7B
    `o_proj` 3584->1792 & `down_proj` 18944->9472, Llama-3.3-70B `o_proj` 8192->4096 & `down_proj`
    28672->14336, Qwen3-30B-A3B `o_proj` 4096->2048), the split point falls on an exact FWHT block
    boundary so packed `uint32` weights, scales, biases, and signs are sliced with ZERO math!
  - Whenever `pick_fwht_block(full_dim) != pick_fwht_block(local_dim)` (e.g. Qwen3-30B-A3B
    `HadamardMoEMLP` `inter_dim` 768->384 where `256 -> 128`, or Qwen2.5-1.5B `inter_dim` 8960->4480),
    `tp_sharding` automatically un-rotates with `B_full`, slices the local columns, re-rotates with
    `B_local`, and re-quantizes so local FWHT + `all_sum` remains mathematically exact.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Sequence
import mlx.core as mx
import mlx.nn as nn
import numpy as np

try:
    from hadamard_metal import (
        HadamardAttention,
        HadamardMoEMLP,
        HadamardQuantizedLinear,
        HadamardSwiGLUMLP,
        _quantize_gaussian_rotated,
        fwht256_metal,
        pick_fwht_block,
    )
    from hybrid_deltanet import GatedDeltaNetAttention
except ImportError:
    from silicon_llm.hadamard_metal import (
        HadamardAttention,
        HadamardMoEMLP,
        HadamardQuantizedLinear,
        HadamardSwiGLUMLP,
        _quantize_gaussian_rotated,
        fwht256_metal,
        pick_fwht_block,
    )
    from silicon_llm.hybrid_deltanet import GatedDeltaNetAttention


def _is_quantized_proj(proj: Any) -> bool:
    return (
        isinstance(proj, (nn.QuantizedLinear, HadamardQuantizedLinear))
        or (hasattr(proj, "scales") and hasattr(proj, "biases") and proj.weight.dtype == mx.uint32)
    )


def _row_shard_linear(proj: Any, start: int, end: int) -> None:
    """Slice output dimension (axis 0) of a 2D linear or quantized linear layer in-place."""
    proj.weight = mx.contiguous(proj.weight[start:end, :])
    if _is_quantized_proj(proj):
        proj.scales = mx.contiguous(proj.scales[start:end, :])
        proj.biases = mx.contiguous(proj.biases[start:end, :])
    if getattr(proj, "bias", None) is not None:
        proj.bias = mx.contiguous(proj.bias[start:end])
    if hasattr(proj, "out_dims"):
        proj.out_dims = end - start


def _row_shard_concat_blocks(proj: Any, ranges: list[tuple[int, int]]) -> None:
    """Slice multiple disjoint output row ranges along axis 0 and concatenate them."""
    proj.weight = mx.contiguous(mx.concatenate([proj.weight[s:e, :] for s, e in ranges], axis=0))
    if _is_quantized_proj(proj):
        proj.scales = mx.contiguous(mx.concatenate([proj.scales[s:e, :] for s, e in ranges], axis=0))
        proj.biases = mx.contiguous(mx.concatenate([proj.biases[s:e, :] for s, e in ranges], axis=0))
    if getattr(proj, "bias", None) is not None:
        proj.bias = mx.contiguous(mx.concatenate([proj.bias[s:e] for s, e in ranges], axis=0))
    if hasattr(proj, "out_dims"):
        proj.out_dims = sum(e - s for s, e in ranges)


def _col_shard_linear(
    proj: Any,
    rank: int,
    world_size: int,
    full_in_dim: int | None = None,
) -> None:
    """Slice input dimension (axis 1) of a 2D linear / quantized / Hadamard linear layer in-place."""
    is_had = isinstance(proj, HadamardQuantizedLinear)
    is_q = _is_quantized_proj(proj)

    if full_in_dim is None:
        if is_q:
            full_in_dim = int(proj.scales.shape[1]) * int(proj.group_size)
        else:
            full_in_dim = int(proj.weight.shape[1])

    assert full_in_dim % world_size == 0, f"Input dim {full_in_dim} not divisible by TP={world_size}"
    local_in_dim = full_in_dim // world_size
    c_start = rank * local_in_dim
    c_end = c_start + local_in_dim

    if is_had:
        blk_full = pick_fwht_block(full_in_dim)
        blk_local = pick_fwht_block(local_in_dim)
        s_full = proj.signs
        s_local = mx.contiguous(s_full[c_start:c_end])
        if blk_full == blk_local:
            # Exact block-boundary split: zero-math packed uint32 + scales/biases slicing!
            bits = int(proj.bits)
            gs = int(proj.group_size)
            assert (local_in_dim * bits) % 32 == 0, (
                f"Local packed dim ({local_in_dim}*{bits}) not a multiple of 32"
            )
            assert local_in_dim % gs == 0, f"Local dim {local_in_dim} not divisible by group_size {gs}"
            w_cols = (local_in_dim * bits) // 32
            s_cols = local_in_dim // gs
            ws = rank * w_cols
            ss = rank * s_cols
            proj.weight = mx.contiguous(proj.weight[:, ws : ws + w_cols])
            proj.scales = mx.contiguous(proj.scales[:, ss : ss + s_cols])
            proj.biases = mx.contiguous(proj.biases[:, ss : ss + s_cols])
            proj.signs = s_local
        else:
            # Split cuts across a B_full Hadamard block (e.g. 768->384 or 8960->4480):
            # Undo B_full rotation, slice local columns, re-rotate with B_local, and re-quantize.
            bits = int(proj.bits)
            gs = int(proj.group_size)
            w_rot_fp = mx.dequantize(proj.weight, proj.scales, proj.biases, gs, bits)
            w_fp = fwht256_metal(w_rot_fp, mx.ones_like(s_full)) * s_full
            w_fp_loc = mx.contiguous(w_fp[:, c_start:c_end])
            w_rot_loc = fwht256_metal(w_fp_loc, s_local)
            proj.weight, proj.scales, proj.biases = _quantize_gaussian_rotated(
                w_rot_loc, bits=bits, group_size=gs
            )
            proj.signs = s_local
    elif is_q:
        bits = int(proj.bits)
        gs = int(proj.group_size)
        assert (local_in_dim * bits) % 32 == 0, (
            f"Local packed dim ({local_in_dim}*{bits}) not a multiple of 32"
        )
        assert local_in_dim % gs == 0, f"Local dim {local_in_dim} not divisible by group_size {gs}"
        w_cols = (local_in_dim * bits) // 32
        s_cols = local_in_dim // gs
        ws = rank * w_cols
        ss = rank * s_cols
        proj.weight = mx.contiguous(proj.weight[:, ws : ws + w_cols])
        proj.scales = mx.contiguous(proj.scales[:, ss : ss + s_cols])
        proj.biases = mx.contiguous(proj.biases[:, ss : ss + s_cols])
    else:
        proj.weight = mx.contiguous(proj.weight[:, c_start:c_end])

    # Avoid double-counting output bias across TP ranks after all_sum
    if rank > 0 and getattr(proj, "bias", None) is not None:
        proj.bias = None
        if hasattr(proj, "has_bias"):
            proj.has_bias = False


def _shard_attention(attn: nn.Module, rank: int, world_size: int) -> None:
    n_heads = int(attn.n_heads)
    n_kv_heads = int(attn.n_kv_heads)
    assert n_heads % world_size == 0, f"n_heads={n_heads} not divisible by TP={world_size}"
    assert n_kv_heads % world_size == 0, f"n_kv_heads={n_kv_heads} not divisible by TP={world_size}"

    h_q_loc = n_heads // world_size
    h_kv_loc = n_kv_heads // world_size
    head_dim = int(getattr(attn, "head_dim", int(round(float(attn.scale) ** -2))))
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q_loc = h_q_loc * head_dim
    kv_loc = h_kv_loc * head_dim

    # 1. Row-shard QKV
    if getattr(attn, "qkv_proj", None) is not None:
        q_st = rank * q_loc
        k_st = q_dim + rank * kv_loc
        v_st = q_dim + kv_dim + rank * kv_loc
        _row_shard_concat_blocks(
            attn.qkv_proj,
            [(q_st, q_st + q_loc), (k_st, k_st + kv_loc), (v_st, v_st + kv_loc)],
        )
    else:
        _row_shard_linear(attn.q_proj, rank * q_loc, (rank + 1) * q_loc)
        _row_shard_linear(attn.k_proj, rank * kv_loc, (rank + 1) * kv_loc)
        _row_shard_linear(attn.v_proj, rank * kv_loc, (rank + 1) * kv_loc)

    # 2. Row-shard GatedDeltaNet gates_proj ([alpha(H_KV), beta(H_KV), mem_gate(H_Q)])
    if isinstance(attn, GatedDeltaNetAttention):
        a_st = rank * h_kv_loc
        b_st = n_kv_heads + rank * h_kv_loc
        m_st = 2 * n_kv_heads + rank * h_q_loc
        _row_shard_concat_blocks(
            attn.gates_proj,
            [(a_st, a_st + h_kv_loc), (b_st, b_st + h_kv_loc), (m_st, m_st + h_q_loc)],
        )

    # 3. Full-vector QK-Norm (mode==2, e.g. OLMoE); per-head QK-Norm (mode==1, Qwen3) stays unchanged!
    if getattr(attn, "qk_norm_mode", 0) == 2:
        if getattr(attn, "q_norm_w", None) is not None:
            attn.q_norm_w = mx.contiguous(attn.q_norm_w[rank * q_loc : (rank + 1) * q_loc])
        if getattr(attn, "k_norm_w", None) is not None:
            attn.k_norm_w = mx.contiguous(attn.k_norm_w[rank * kv_loc : (rank + 1) * kv_loc])
    else:
        qn = getattr(attn, "q_norm", None)
        kn = getattr(attn, "k_norm", None)
        if qn is not None and hasattr(qn, "weight") and int(qn.weight.shape[0]) == q_dim:
            qn.weight = mx.contiguous(qn.weight[rank * q_loc : (rank + 1) * q_loc])
        if kn is not None and hasattr(kn, "weight") and int(kn.weight.shape[0]) == kv_dim:
            kn.weight = mx.contiguous(kn.weight[rank * kv_loc : (rank + 1) * kv_loc])

    # 4. Column-shard o_proj
    _col_shard_linear(attn.o_proj, rank, world_size, full_in_dim=q_dim)

    # 5. Update local head counts
    attn.n_heads = h_q_loc
    attn.n_kv_heads = h_kv_loc
    if hasattr(attn, "q_dim"):
        attn.q_dim = q_loc
    if hasattr(attn, "kv_dim"):
        attn.kv_dim = kv_loc


def _shard_mlp(mlp: nn.Module, rank: int, world_size: int) -> None:
    if isinstance(mlp, HadamardMoEMLP):
        inter_full = int(mlp.inter_dim)
        assert inter_full % world_size == 0, f"MoE inter_dim={inter_full} not divisible by TP={world_size}"
        inter_loc = inter_full // world_size
        g_st = rank * inter_loc
        u_st = inter_full + rank * inter_loc

        # Row-shard fused gate_up experts along axis 1: [E, 2*inter, cols]
        mlp.gu_weight = mx.contiguous(
            mx.concatenate(
                [mlp.gu_weight[:, g_st : g_st + inter_loc, :], mlp.gu_weight[:, u_st : u_st + inter_loc, :]],
                axis=1,
            )
        )
        mlp.gu_scales = mx.contiguous(
            mx.concatenate(
                [mlp.gu_scales[:, g_st : g_st + inter_loc, :], mlp.gu_scales[:, u_st : u_st + inter_loc, :]],
                axis=1,
            )
        )
        mlp.gu_biases = mx.contiguous(
            mx.concatenate(
                [mlp.gu_biases[:, g_st : g_st + inter_loc, :], mlp.gu_biases[:, u_st : u_st + inter_loc, :]],
                axis=1,
            )
        )

        # Column-shard down experts along axis 2: [E, H, cols]
        bits = int(mlp.bits)
        gs = int(mlp.group_size)
        blk_full = pick_fwht_block(inter_full)
        blk_local = pick_fwht_block(inter_loc)
        s_full = mlp.s_mid
        s_local = mx.contiguous(s_full[g_st : g_st + inter_loc])
        if blk_full == blk_local:
            w_cols = (inter_loc * bits) // 32
            s_cols = inter_loc // gs
            ws = rank * w_cols
            ss = rank * s_cols
            mlp.down_weight = mx.contiguous(mlp.down_weight[:, :, ws : ws + w_cols])
            mlp.down_scales = mx.contiguous(mlp.down_scales[:, :, ss : ss + s_cols])
            mlp.down_biases = mx.contiguous(mlp.down_biases[:, :, ss : ss + s_cols])
        else:
            # e.g. Qwen3-30B-A3B inter_dim=768->384 (FWHT-256 -> FWHT-128)
            w_rot_fp = mx.dequantize(mlp.down_weight, mlp.down_scales, mlp.down_biases, gs, bits)
            w_fp = fwht256_metal(w_rot_fp, mx.ones_like(s_full)) * s_full
            w_fp_loc = mx.contiguous(w_fp[:, :, g_st : g_st + inter_loc])
            w_rot_loc = fwht256_metal(w_fp_loc, s_local)
            mlp.down_weight, mlp.down_scales, mlp.down_biases = _quantize_gaussian_rotated(
                w_rot_loc, bits=bits, group_size=gs
            )
        mlp.s_mid = s_local
        mlp.inter_dim = inter_loc
        # router_w_rot and router_bias stay replicated on every rank!
        return

    if hasattr(mlp, "switch_mlp") and hasattr(mlp, "gate"):
        sw = mlp.switch_mlp
        gp, up, dp = sw.gate_proj, sw.up_proj, sw.down_proj
        inter_full = int(gp.weight.shape[1])
        assert inter_full % world_size == 0, f"SwitchGLU inter_dim={inter_full} not divisible by TP={world_size}"
        inter_loc = inter_full // world_size
        st = rank * inter_loc
        en = st + inter_loc

        is_q = hasattr(gp, "scales") and gp.weight.dtype == mx.uint32
        for proj in (gp, up):
            proj.weight = mx.contiguous(proj.weight[:, st:en, :])
            if is_q:
                proj.scales = mx.contiguous(proj.scales[:, st:en, :])
                proj.biases = mx.contiguous(proj.biases[:, st:en, :])
            if getattr(proj, "bias", None) is not None:
                proj.bias = mx.contiguous(proj.bias[:, st:en])

        if is_q:
            bits = int(dp.bits)
            gs = int(dp.group_size)
            assert (inter_loc * bits) % 32 == 0 and inter_loc % gs == 0
            w_cols = (inter_loc * bits) // 32
            s_cols = inter_loc // gs
            ws = rank * w_cols
            ss = rank * s_cols
            dp.weight = mx.contiguous(dp.weight[:, :, ws : ws + w_cols])
            dp.scales = mx.contiguous(dp.scales[:, :, ss : ss + s_cols])
            dp.biases = mx.contiguous(dp.biases[:, :, ss : ss + s_cols])
        else:
            dp.weight = mx.contiguous(dp.weight[:, :, st:en])

        if rank > 0 and getattr(dp, "bias", None) is not None:
            dp.bias = None
        # mlp.gate stays replicated on every rank!
        return

    if isinstance(mlp, HadamardSwiGLUMLP):
        inter_full = int(mlp.inter_dim)
        assert inter_full % world_size == 0, f"inter_dim={inter_full} not divisible by TP={world_size}"
        inter_loc = inter_full // world_size
        g_st = rank * inter_loc
        u_st = inter_full + rank * inter_loc

        _row_shard_concat_blocks(
            mlp.gate_up_proj,
            [(g_st, g_st + inter_loc), (u_st, u_st + inter_loc)],
        )
        _col_shard_linear(mlp.down_proj, rank, world_size, full_in_dim=inter_full)
        mlp.s_mid = mlp.down_proj.signs
        mlp.inter_dim = inter_loc
        return

    # Standard dense SwiGLU MLP (nn.Linear or nn.QuantizedLinear)
    inter_full = int(mlp.gate_proj.weight.shape[0])
    assert inter_full % world_size == 0, f"inter_dim={inter_full} not divisible by TP={world_size}"
    inter_loc = inter_full // world_size
    st = rank * inter_loc
    en = st + inter_loc
    _row_shard_linear(mlp.gate_proj, st, en)
    _row_shard_linear(mlp.up_proj, st, en)
    _col_shard_linear(mlp.down_proj, rank, world_size, full_in_dim=inter_full)


def compute_vocab_slice(vocab_size: int, rank: int, world_size: int) -> tuple[int, int]:
    """Return `(vocab_offset, vocab_local)` partitioning `[0, vocab_size)` across `world_size` ranks."""
    if world_size <= 1:
        return 0, vocab_size
    base = vocab_size // world_size
    rem = vocab_size % world_size
    v_start = rank * base + min(rank, rem)
    v_local = base + (1 if rank < rem else 0)
    return v_start, v_local


def shard_model_tp(
    model: nn.Module,
    rank: int,
    world_size: int = 2,
    shard_lm_head: bool = True,
) -> dict[str, Any]:
    """Shard `model` in-place for Tensor Parallelism across `world_size` ranks.

    Returns a metadata dict with keys:
      `tp_rank`, `tp_world_size`, `vocab_offset`, `vocab_local`, `vocab_parallel_lm_head`.
    Also attaches `_tp_*` attributes onto `model` so `NativeSiliconEngine` auto-detects them.
    """
    vocab_size = int(model.model.embed_tokens.weight.shape[0])
    if world_size <= 1:
        meta = {
            "tp_rank": 0,
            "tp_world_size": 1,
            "vocab_offset": 0,
            "vocab_local": vocab_size,
            "vocab_parallel_lm_head": False,
        }
        model._tp_rank = 0
        model._tp_world_size = 1
        model._tp_vocab_offset = 0
        model._tp_vocab_local = vocab_size
        model._tp_vocab_parallel = False
        return meta

    assert 0 <= rank < world_size, f"Invalid TP rank={rank} for world_size={world_size}"

    for ly in model.model.layers:
        _shard_attention(ly.self_attn, rank, world_size)
        _shard_mlp(ly.mlp, rank, world_size)
        # Materialize each sharded layer immediately to free full-width buffers on 70B/180B models
        mx.eval(ly.parameters())

    v_offset, v_local = compute_vocab_slice(vocab_size, rank, world_size)
    tie_emb = bool(getattr(model.args, "tie_word_embeddings", False))
    if shard_lm_head and not tie_emb and getattr(model, "lm_head", None) is not None:
        _row_shard_linear(model.lm_head, v_offset, v_offset + v_local)
        mx.eval(model.lm_head.parameters())

    meta = {
        "tp_rank": int(rank),
        "tp_world_size": int(world_size),
        "vocab_offset": int(v_offset),
        "vocab_local": int(v_local),
        "vocab_parallel_lm_head": bool(shard_lm_head),
    }
    model._tp_rank = int(rank)
    model._tp_world_size = int(world_size)
    model._tp_vocab_offset = int(v_offset)
    model._tp_vocab_local = int(v_local)
    model._tp_vocab_parallel = bool(shard_lm_head)
    return meta


# =============================================================================
# Phase 4.1: Bandwidth-Proportional Asymmetric TP=4 / EP Sharding
# =============================================================================

def _apportion_weighted(
    total: int,
    weights: Sequence[float],
    granularity: int = 1,
    min_per_rank: int = 0,
) -> list[int]:
    """Apportion `total` across ranks proportional to `weights` in exact `granularity` blocks.

    Uses Hamilton's largest-remainder method with deterministic tie-breaking by
    higher weight then lower rank index. Guarantees:
      - `sum(out) == total`
      - every element is a multiple of `granularity`
      - every element >= `min_per_rank * granularity`
    """
    w_len = len(weights)
    if w_len == 0:
        raise ValueError("weights must be non-empty")
    if total == 0:
        return [0] * w_len
    if granularity <= 0:
        raise ValueError(f"granularity must be > 0, got {granularity}")
    if total % granularity != 0:
        raise ValueError(f"total={total} is not divisible by granularity={granularity}")

    units = total // granularity
    if units < min_per_rank * w_len:
        raise ValueError(
            f"total={total} ({units} units of {granularity}) too small for "
            f"{w_len} ranks with min_per_rank={min_per_rank}"
        )

    w_pos = [max(0.0, float(x)) for x in weights]
    w_sum = sum(w_pos)
    if w_sum <= 0.0:
        w_pos = [1.0] * w_len
        w_sum = float(w_len)
    norm = [x / w_sum for x in w_pos]

    raw = [units * p for p in norm]
    alloc = [max(min_per_rank, int(x)) for x in raw]

    # Adjust if min_per_rank pushed sum above units.
    while sum(alloc) > units:
        # Remove 1 unit from rank with smallest fractional overshoot above min_per_rank.
        candidates = [i for i in range(w_len) if alloc[i] > min_per_rank]
        drop = min(candidates, key=lambda i: (raw[i] - alloc[i], -norm[i], -i))
        alloc[drop] -= 1

    # Distribute remaining units by largest fractional remainder (tie-break: higher weight, lower rank).
    rem_units = units - sum(alloc)
    if rem_units > 0:
        remainders = [(raw[i] - alloc[i], norm[i], -i, i) for i in range(w_len)]
        remainders.sort(reverse=True)
        for k in range(rem_units):
            alloc[remainders[k][3]] += 1

    return [a * granularity for a in alloc]


def _prefix_range(sizes: Sequence[int], rank: int) -> tuple[int, int]:
    start = sum(int(sizes[i]) for i in range(rank))
    return start, start + int(sizes[rank])


@dataclass
class AsymmetricTPPlan:
    """Bandwidth-proportional asymmetric sharding plan across heterogeneous nodes."""

    world_size: int
    rank: int
    weights_ratio: list[float]
    kv_heads_per_rank: list[int]
    q_heads_per_rank: list[int]
    ffn_dims_per_rank: list[int]
    expert_counts_per_rank: list[int]
    vocab_dims_per_rank: list[int]
    group_size: int = 64
    uma_constrained: bool = False

    def kv_head_range(self, rank: int | None = None) -> tuple[int, int]:
        r = self.rank if rank is None else int(rank)
        return _prefix_range(self.kv_heads_per_rank, r)

    def q_head_range(self, rank: int | None = None) -> tuple[int, int]:
        r = self.rank if rank is None else int(rank)
        return _prefix_range(self.q_heads_per_rank, r)

    def ffn_range(self, rank: int | None = None) -> tuple[int, int]:
        r = self.rank if rank is None else int(rank)
        return _prefix_range(self.ffn_dims_per_rank, r)

    def expert_range(self, rank: int | None = None) -> tuple[int, int]:
        r = self.rank if rank is None else int(rank)
        return _prefix_range(self.expert_counts_per_rank, r)

    def vocab_range(self, rank: int | None = None) -> tuple[int, int]:
        r = self.rank if rank is None else int(rank)
        return _prefix_range(self.vocab_dims_per_rank, r)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_asymmetric_tp_plan(
    weights_ratio: Sequence[float],
    rank: int = 0,
    *,
    n_heads: int = 64,
    n_kv_heads: int = 8,
    intermediate_size: int = 28672,
    num_experts: int = 0,
    vocab_size: int = 0,
    group_size: int = 64,
    uma_gib: Sequence[float] | None = None,
    model_size_gib: float = 0.0,
    uma_headroom_gib: float = 12.0,
) -> AsymmetricTPPlan:
    """Compute exact bandwidth-proportional asymmetric TP/EP splits across heterogeneous nodes.

    Examples on a 4-node heterogeneous fabric (`546 : 546 : 273 : 273 GB/s` = `2 : 2 : 1 : 1`):
      - 8-KV-head models (e.g. 70B / 235B): `3 : 3 : 1 : 1` KV heads & `24 : 24 : 8 : 8` Q heads.
      - 12-KV-head / 24-head models: exact `2 : 2 : 1 : 1` split (`4 : 4 : 2 : 2` / `8 : 8 : 4 : 4`).
      - FFN intermediate dims: aligned to exact `group_size=64` quantization boundaries.
      - 128-Expert MoEs: `42 / 42 / 22 / 22` by BW, shifting automatically to `48 / 48 / 16 / 16`
        when UMA-constrained (`model_size_gib > 192` GiB or smallest node exceeds 85% UMA).
    """
    world_size = len(weights_ratio)
    if world_size < 1:
        raise ValueError("weights_ratio must contain at least 1 entry")
    if not (0 <= rank < world_size):
        raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
    if n_kv_heads > 0 and n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}")

    w_list = [float(w) for w in weights_ratio]

    # 1. KV heads & GQA-proportional Q heads.
    if n_kv_heads >= world_size:
        gqa_ratio = n_heads // n_kv_heads
        kv_per_rank = _apportion_weighted(n_kv_heads, w_list, granularity=1, min_per_rank=1)
        q_per_rank = [kv * gqa_ratio for kv in kv_per_rank]
    elif n_kv_heads > 0:
        # Fewer KV heads than ranks: apportion Q heads directly (each rank gets >= 1 head).
        kv_per_rank = [n_kv_heads] * world_size
        q_per_rank = _apportion_weighted(n_heads, w_list, granularity=1, min_per_rank=1)
    else:
        kv_per_rank = [0] * world_size
        q_per_rank = [0] * world_size

    # 2. FFN intermediate dims strictly aligned to quantization `group_size` (64).
    if intermediate_size > 0:
        ffn_gran = group_size if (intermediate_size % group_size == 0) else 1
        min_groups = 1 if (intermediate_size // ffn_gran) >= world_size else 0
        ffn_per_rank = _apportion_weighted(
            intermediate_size, w_list, granularity=ffn_gran, min_per_rank=min_groups
        )
    else:
        ffn_per_rank = [0] * world_size

    # 3. MoE expert placement (BW-proportional vs UMA-constrained above 192 GiB).
    uma_constrained = False
    if num_experts > 0:
        eff_uma: list[float] | None = None
        if uma_gib is not None and len(uma_gib) == world_size:
            eff_uma = [float(u) for u in uma_gib]
            if model_size_gib > 0.0:
                w_sum = sum(w_list) or 1.0
                for r_i in range(world_size):
                    bw_share_gib = model_size_gib * (w_list[r_i] / w_sum)
                    if bw_share_gib > max(1.0, 0.85 * eff_uma[r_i] - 4.0):
                        uma_constrained = True
                        break
        if model_size_gib > 192.0:
            uma_constrained = True
            if eff_uma is None and world_size == 4:
                # Default asymmetric 352 GiB cluster profile (128 / 128 / 48 / 48 GiB).
                w_max = max(w_list) or 1.0
                eff_uma = [128.0 if (w / w_max) >= 0.75 else 48.0 for w in w_list]

        if uma_constrained and eff_uma is not None:
            # Subtract per-node wired/KV headroom so smaller-UMA nodes stay safely out of swap.
            usable_uma = [max(1.0, u - uma_headroom_gib) for u in eff_uma]
            exp_gran = 8 if (num_experts % 8 == 0 and num_experts >= 8 * world_size) else (
                2 if (num_experts % 2 == 0 and num_experts >= 2 * world_size) else 1
            )
            expert_per_rank = _apportion_weighted(
                num_experts, usable_uma, granularity=exp_gran, min_per_rank=1
            )
        else:
            exp_gran = 2 if (num_experts % 2 == 0 and num_experts >= 2 * world_size) else 1
            min_e = 1 if (num_experts // exp_gran) >= world_size else 0
            expert_per_rank = _apportion_weighted(
                num_experts, w_list, granularity=exp_gran, min_per_rank=min_e
            )
    else:
        expert_per_rank = [0] * world_size

    # 4. Vocab-parallel lm_head row split.
    if vocab_size > 0:
        vocab_per_rank = _apportion_weighted(vocab_size, w_list, granularity=1, min_per_rank=1)
    else:
        vocab_per_rank = [0] * world_size

    return AsymmetricTPPlan(
        world_size=world_size,
        rank=int(rank),
        weights_ratio=w_list,
        kv_heads_per_rank=kv_per_rank,
        q_heads_per_rank=q_per_rank,
        ffn_dims_per_rank=ffn_per_rank,
        expert_counts_per_rank=expert_per_rank,
        vocab_dims_per_rank=vocab_per_rank,
        group_size=int(group_size),
        uma_constrained=uma_constrained,
    )


def _apply_group_all_sum(x: mx.array, group: Any) -> mx.array:
    if group is None:
        return x
    if hasattr(group, "all_sum_mlx"):
        return group.all_sum_mlx(x)
    if callable(group):
        return group(x)
    return mx.distributed.all_sum(x, group=group)


class AsymColumnParallelLinear(nn.Module):
    """Column-parallel (output-row sharded) linear layer supporting dense & quantized MLX weights."""

    def __init__(
        self,
        weight: mx.array,
        *,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bias: mx.array | None = None,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
        row_start: int = 0,
        row_end: int = 0,
    ) -> None:
        super().__init__()
        self.weight = weight
        self._quantized = scales is not None
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.mode = str(mode)
        self.row_start = int(row_start)
        self.row_end = int(row_end or weight.shape[0])
        self.out_dims = int(weight.shape[0])
        if scales is not None:
            self.scales = scales
        if biases is not None:
            self.biases = biases
        if bias is not None:
            self.bias = bias

    @classmethod
    def from_linear(
        cls,
        proj: Any,
        row_start: int,
        row_end: int,
    ) -> "AsymColumnParallelLinear":
        is_q = _is_quantized_proj(proj)
        w = mx.contiguous(proj.weight[row_start:row_end, :])
        scales = mx.contiguous(proj.scales[row_start:row_end, :]) if is_q else None
        biases = (
            mx.contiguous(proj.biases[row_start:row_end, :])
            if (is_q and getattr(proj, "biases", None) is not None)
            else None
        )
        bias_attr = getattr(proj, "bias", None)
        bias = mx.contiguous(bias_attr[row_start:row_end]) if bias_attr is not None else None
        return cls(
            w,
            scales=scales,
            biases=biases,
            bias=bias,
            bits=int(getattr(proj, "bits", 4)),
            group_size=int(getattr(proj, "group_size", 64)),
            mode=str(getattr(proj, "mode", "affine")),
            row_start=row_start,
            row_end=row_end,
        )

    @classmethod
    def from_concat(
        cls,
        projs: Sequence[Any],
        row_ranges: Sequence[tuple[int, int]],
    ) -> "AsymColumnParallelLinear":
        """Slice each projection by `(row_start, row_end)` and concatenate along axis 0 into one fused matmul."""
        if len(projs) != len(row_ranges) or not projs:
            raise ValueError("projs and row_ranges must be non-empty and have equal length")
        is_q = _is_quantized_proj(projs[0])
        w = mx.contiguous(mx.concatenate([p.weight[s:e, :] for p, (s, e) in zip(projs, row_ranges)], axis=0))
        scales = (
            mx.contiguous(mx.concatenate([p.scales[s:e, :] for p, (s, e) in zip(projs, row_ranges)], axis=0))
            if is_q
            else None
        )
        has_q_biases = is_q and all(getattr(p, "biases", None) is not None for p in projs)
        biases = (
            mx.contiguous(mx.concatenate([p.biases[s:e, :] for p, (s, e) in zip(projs, row_ranges)], axis=0))
            if has_q_biases
            else None
        )
        raw_biases = [getattr(p, "bias", None) for p in projs]
        if any(b is not None for b in raw_biases):
            ref_dt = next(b.dtype for b in raw_biases if b is not None)
            b_parts = [
                b[s:e] if b is not None else mx.zeros((e - s,), dtype=ref_dt)
                for b, (s, e) in zip(raw_biases, row_ranges)
            ]
            bias = mx.contiguous(mx.concatenate(b_parts, axis=0))
        else:
            bias = None
        total_rows = int(w.shape[0])
        return cls(
            w,
            scales=scales,
            biases=biases,
            bias=bias,
            bits=int(getattr(projs[0], "bits", 4)),
            group_size=int(getattr(projs[0], "group_size", 64)),
            mode=str(getattr(projs[0], "mode", "affine")),
            row_start=0,
            row_end=total_rows,
        )

    def __call__(self, x: mx.array) -> mx.array:
        if self._quantized:
            y = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                getattr(self, "biases", None),
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        else:
            y = x @ self.weight.T
        if getattr(self, "bias", None) is not None:
            y = y + self.bias
        return y


class AsymRowParallelLinear(nn.Module):
    """Row-parallel (input-column sharded) linear layer sliced on exact `group_size` boundaries."""

    def __init__(
        self,
        weight: mx.array,
        *,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bias: mx.array | None = None,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
        col_start: int = 0,
        col_end: int = 0,
        group: Any = None,
    ) -> None:
        super().__init__()
        self.weight = weight
        self._quantized = scales is not None
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.mode = str(mode)
        self.col_start = int(col_start)
        self.col_end = int(col_end)
        self.out_dims = int(weight.shape[0])
        self._group = group
        if scales is not None:
            self.scales = scales
        if biases is not None:
            self.biases = biases
        if bias is not None:
            self.bias = bias

    @classmethod
    def from_linear(
        cls,
        proj: Any,
        col_start: int,
        col_end: int,
        *,
        rank: int = 0,
        group: Any = None,
    ) -> "AsymRowParallelLinear":
        local_in = col_end - col_start
        if local_in <= 0:
            raise ValueError(f"Invalid column range [{col_start}, {col_end})")
        is_q = _is_quantized_proj(proj)
        bits = int(getattr(proj, "bits", 4))
        gs = int(getattr(proj, "group_size", 64))
        mode = str(getattr(proj, "mode", "affine"))

        if is_q:
            if col_start % gs != 0 or col_end % gs != 0:
                raise ValueError(
                    f"Quantized column slice [{col_start}, {col_end}) must align to group_size={gs}"
                )
            if (col_start * bits) % 32 != 0 or (local_in * bits) % 32 != 0:
                raise ValueError(
                    f"Quantized column slice [{col_start}, {col_end}) * bits={bits} must align to 32-bit words"
                )
            w_st = (col_start * bits) // 32
            w_en = (col_end * bits) // 32
            s_st = col_start // gs
            s_en = col_end // gs
            w = mx.contiguous(proj.weight[:, w_st:w_en])
            scales = mx.contiguous(proj.scales[:, s_st:s_en])
            biases = (
                mx.contiguous(proj.biases[:, s_st:s_en])
                if getattr(proj, "biases", None) is not None
                else None
            )
        else:
            w = mx.contiguous(proj.weight[:, col_start:col_end])
            scales = None
            biases = None

        bias_attr = getattr(proj, "bias", None)
        bias = mx.contiguous(bias_attr) if (rank == 0 and bias_attr is not None) else None
        return cls(
            w,
            scales=scales,
            biases=biases,
            bias=bias,
            bits=bits,
            group_size=gs,
            mode=mode,
            col_start=col_start,
            col_end=col_end,
            group=group,
        )

    def __call__(self, x: mx.array) -> mx.array:
        if self._quantized:
            y = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                getattr(self, "biases", None),
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        else:
            y = x @ self.weight.T
        if getattr(self, "bias", None) is not None:
            y = y + self.bias
        return _apply_group_all_sum(y, self._group)


class _AsymSwitchLinearShard(nn.Module):
    """Expert-range sliced SwitchLinear / QuantizedSwitchLinear."""

    def __init__(
        self,
        weight: mx.array,
        *,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bias: mx.array | None = None,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
    ) -> None:
        super().__init__()
        self.weight = weight
        self._quantized = scales is not None
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.mode = str(mode)
        if scales is not None:
            self.scales = scales
        if biases is not None:
            self.biases = biases
        if bias is not None:
            self.bias = bias

    @classmethod
    def from_switch_linear(
        cls, proj: Any, expert_start: int, expert_end: int
    ) -> "_AsymSwitchLinearShard":
        is_q = hasattr(proj, "scales") and proj.weight.dtype == mx.uint32
        w = mx.contiguous(proj.weight[expert_start:expert_end])
        scales = mx.contiguous(proj.scales[expert_start:expert_end]) if is_q else None
        biases = (
            mx.contiguous(proj.biases[expert_start:expert_end])
            if (is_q and getattr(proj, "biases", None) is not None)
            else None
        )
        bias_attr = getattr(proj, "bias", None)
        bias = mx.contiguous(bias_attr[expert_start:expert_end]) if bias_attr is not None else None
        return cls(
            w,
            scales=scales,
            biases=biases,
            bias=bias,
            bits=int(getattr(proj, "bits", 4)),
            group_size=int(getattr(proj, "group_size", 64)),
            mode=str(getattr(proj, "mode", "affine")),
        )

    @classmethod
    def from_switch_concat(
        cls,
        projs: Sequence[Any],
        expert_start: int,
        expert_end: int,
    ) -> "_AsymSwitchLinearShard":
        """Slice `[expert_start:expert_end]` and fuse projections along axis 1 (`[E_loc, sum(out), in]`)."""
        is_q = hasattr(projs[0], "scales") and projs[0].weight.dtype == mx.uint32
        w = mx.contiguous(mx.concatenate([p.weight[expert_start:expert_end] for p in projs], axis=1))
        scales = (
            mx.contiguous(mx.concatenate([p.scales[expert_start:expert_end] for p in projs], axis=1))
            if is_q
            else None
        )
        has_q_biases = is_q and all(getattr(p, "biases", None) is not None for p in projs)
        biases = (
            mx.contiguous(mx.concatenate([p.biases[expert_start:expert_end] for p in projs], axis=1))
            if has_q_biases
            else None
        )
        raw_biases = [getattr(p, "bias", None) for p in projs]
        if any(b is not None for b in raw_biases):
            ref_dt = next(b.dtype for b in raw_biases if b is not None)
            e_cnt = expert_end - expert_start
            b_parts = [
                b[expert_start:expert_end]
                if b is not None
                else mx.zeros((e_cnt, int(p.weight.shape[1])), dtype=ref_dt)
                for p, b in zip(projs, raw_biases)
            ]
            bias = mx.contiguous(mx.concatenate(b_parts, axis=1))
        else:
            bias = None
        return cls(
            w,
            scales=scales,
            biases=biases,
            bias=bias,
            bits=int(getattr(projs[0], "bits", 4)),
            group_size=int(getattr(projs[0], "group_size", 64)),
            mode=str(getattr(projs[0], "mode", "affine")),
        )

    def __call__(
        self,
        x: mx.array,
        local_indices: mx.array,
        *,
        sorted_indices: bool = False,
    ) -> mx.array:
        if self._quantized:
            y = mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                getattr(self, "biases", None),
                rhs_indices=local_indices,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
                sorted_indices=sorted_indices,
            )
        else:
            y = mx.gather_mm(
                x,
                self.weight.swapaxes(-1, -2),
                rhs_indices=local_indices,
                sorted_indices=sorted_indices,
            )
        if getattr(self, "bias", None) is not None:
            y = y + mx.expand_dims(self.bias[local_indices], -2)
        return y


class AsymSwitchGLU(nn.Module):
    """Asymmetric Expert-Parallel (`EP`) SwitchGLU supporting quantized 4-bit & dense experts.

    Slices experts `[expert_start, expert_end)` (e.g. `42 / 42 / 22 / 22` or
    `48 / 48 / 16 / 16` across 4 asymmetric nodes) along axis 0 while preserving
    exact `mx.gather_qmm` / `mx.gather_mm` math. Summing outputs across all ranks
    matches the unsharded `SwitchGLU` forward pass bit-accurately.
    """

    def __init__(
        self,
        gate_proj: _AsymSwitchLinearShard | None,
        up_proj: _AsymSwitchLinearShard | None,
        down_proj: _AsymSwitchLinearShard,
        *,
        expert_start: int,
        expert_end: int,
        total_experts: int,
        activation: Callable[[mx.array, mx.array], mx.array] | None = None,
        group: Any = None,
        gate_up_proj: _AsymSwitchLinearShard | None = None,
    ) -> None:
        super().__init__()
        if gate_up_proj is not None:
            self.gate_up_proj = gate_up_proj
        else:
            self.gate_proj = gate_proj
            self.up_proj = up_proj
        self.down_proj = down_proj
        self.expert_start = int(expert_start)
        self.expert_end = int(expert_end)
        self.num_local_experts = int(expert_end - expert_start)
        self.total_experts = int(total_experts)
        self.activation = activation
        self._group = group

    @classmethod
    def from_switch_glu(
        cls,
        switch_mlp: Any,
        expert_start: int,
        expert_end: int,
        *,
        group: Any = None,
        fuse_gate_up: bool = True,
    ) -> "AsymSwitchGLU":
        has_prefused_gu = (
            getattr(switch_mlp, "gate_up_proj", None) is not None
            and getattr(switch_mlp, "gate_proj", None) is None
        )
        ref_proj = switch_mlp.gate_up_proj if has_prefused_gu else switch_mlp.gate_proj
        total_experts = int(ref_proj.weight.shape[0])
        if not (0 <= expert_start < expert_end <= total_experts):
            raise ValueError(
                f"Invalid expert range [{expert_start}, {expert_end}) for total_experts={total_experts}"
            )
        down_shard = _AsymSwitchLinearShard.from_switch_linear(
            switch_mlp.down_proj, expert_start, expert_end
        )
        if has_prefused_gu:
            gu_shard = _AsymSwitchLinearShard.from_switch_linear(
                switch_mlp.gate_up_proj, expert_start, expert_end
            )
            return cls(
                gate_proj=None,
                up_proj=None,
                down_proj=down_shard,
                expert_start=expert_start,
                expert_end=expert_end,
                total_experts=total_experts,
                activation=getattr(switch_mlp, "activation", None),
                group=group,
                gate_up_proj=gu_shard,
            )
        if fuse_gate_up:
            gu_shard = _AsymSwitchLinearShard.from_switch_concat(
                [switch_mlp.gate_proj, switch_mlp.up_proj], expert_start, expert_end
            )
            return cls(
                gate_proj=None,
                up_proj=None,
                down_proj=down_shard,
                expert_start=expert_start,
                expert_end=expert_end,
                total_experts=total_experts,
                activation=getattr(switch_mlp, "activation", None),
                group=group,
                gate_up_proj=gu_shard,
            )
        return cls(
            gate_proj=_AsymSwitchLinearShard.from_switch_linear(
                switch_mlp.gate_proj, expert_start, expert_end
            ),
            up_proj=_AsymSwitchLinearShard.from_switch_linear(
                switch_mlp.up_proj, expert_start, expert_end
            ),
            down_proj=down_shard,
            expert_start=expert_start,
            expert_end=expert_end,
            total_experts=total_experts,
            activation=getattr(switch_mlp, "activation", None),
            group=group,
        )

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
    ) -> mx.array:
        import os

        # Active-Expert Compaction + Sorted NAX `gather_qmm` fast-path for multi-rank Asym-EP:
        # Evaluates ONLY locally-owned routed assignments (skipping 100% of non-owned expert GEMVs
        # and sorting by local expert ID when M_act >= 16 so M5 NAX block-grouped GEMM triggers).
        orig_shape = x.shape[:-1]
        n_tok_est = int(np.prod(orig_shape)) if orig_shape else 1
        if (
            (n_tok_est >= 2 or (self.num_local_experts * 4 <= self.total_experts))
            and self.num_local_experts < self.total_experts
            and os.environ.get("SILICON_ASYM_EP_DENSE_MASK", "0") != "1"
        ):
            orig_shape = x.shape[:-1]
            d_dim = int(x.shape[-1])
            k_top = int(indices.shape[-1])
            n_tok = int(np.prod(orig_shape)) if orig_shape else 1
            x_flat = x.reshape(n_tok, d_dim)
            idx_flat = indices.reshape(n_tok * k_top)
            if scores is not None:
                sc_flat = scores.reshape(n_tok * k_top)
                mx.eval(x_flat, idx_flat, sc_flat)
            else:
                sc_flat = None
                mx.eval(x_flat, idx_flat)

            idx_np = np.asarray(idx_flat)
            active_pos = np.flatnonzero((idx_np >= self.expert_start) & (idx_np < self.expert_end))
            if active_pos.size == 0:
                z_sh = (*orig_shape, d_dim) if scores is not None else (*orig_shape, k_top, d_dim)
                return _apply_group_all_sum(mx.zeros(z_sh, dtype=x.dtype), self._group)

            loc_exp_np = (idx_np[active_pos] - self.expert_start).astype(np.uint32)
            tok_idx_np = (active_pos // k_top).astype(np.uint32)
            do_sort = bool(active_pos.size >= 16)
            if do_sort:
                order = np.argsort(loc_exp_np, kind="stable")
                loc_exp_np = loc_exp_np[order]
                tok_idx_np = tok_idx_np[order]
                active_pos = active_pos[order]

            tok_idx_mx = mx.array(tok_idx_np)
            rhs_idx_mx = mx.array(loc_exp_np)
            x_act = x_flat[tok_idx_mx][:, None, :]
            if getattr(self, "gate_up_proj", None) is not None:
                gu = self.gate_up_proj(x_act, rhs_idx_mx, sorted_indices=do_sort)
                x_gate, x_up = mx.split(gu, 2, axis=-1)
            else:
                x_up = self.up_proj(x_act, rhs_idx_mx, sorted_indices=do_sort)
                x_gate = self.gate_proj(x_act, rhs_idx_mx, sorted_indices=do_sort)
            if self.activation is not None:
                mid = self.activation(x_up, x_gate)
            else:
                mid = nn.silu(x_gate) * x_up
            y_act = self.down_proj(mid, rhs_idx_mx, sorted_indices=do_sort).squeeze(-2)

            if sc_flat is not None:
                w_act = sc_flat[mx.array(active_pos.astype(np.uint32))].astype(y_act.dtype)[:, None]
                out = mx.zeros((n_tok, d_dim), dtype=y_act.dtype).at[tok_idx_mx].add(y_act * w_act)
                return _apply_group_all_sum(out.reshape(*orig_shape, d_dim), self._group)

            pos_mx = mx.array(active_pos.astype(np.uint32))
            out = mx.zeros((n_tok * k_top, d_dim), dtype=y_act.dtype).at[pos_mx].add(y_act)
            return _apply_group_all_sum(out.reshape(*orig_shape, k_top, d_dim), self._group)

        # Fallback dense-mask path (world_size == 1 or explicit dense mask override):
        x_exp = mx.expand_dims(x, (-2, -3))
        local_mask = (indices >= self.expert_start) & (indices < self.expert_end)
        local_idx = mx.where(local_mask, indices - self.expert_start, mx.zeros_like(indices))

        if getattr(self, "gate_up_proj", None) is not None:
            gu = self.gate_up_proj(x_exp, local_idx)
            x_gate, x_up = mx.split(gu, 2, axis=-1)
        else:
            x_up = self.up_proj(x_exp, local_idx)
            x_gate = self.gate_proj(x_exp, local_idx)
        if self.activation is not None:
            mid = self.activation(x_up, x_gate)
        else:
            mid = nn.silu(x_gate) * x_up
        y = self.down_proj(mid, local_idx).squeeze(-2)

        # Mask out experts owned by other ranks so cross-rank sum is exact.
        y = mx.where(mx.expand_dims(local_mask, -1), y, mx.zeros_like(y))
        if scores is not None:
            y = mx.sum(y * mx.expand_dims(scores, -1).astype(y.dtype), axis=-2)
        return _apply_group_all_sum(y, self._group)


class AsymFusedAttention(nn.Module):
    """Fused `[W_q_local; W_k_local; W_v_local]` + Row-Parallel `o_proj` Attention for Asym-TP.

    Cuts attention linear GPU dispatches from 4 (`q, k, v, o`) down to 2 (`qkv, o`).
    """

    def __init__(
        self,
        qkv_proj: AsymColumnParallelLinear,
        o_proj: AsymRowParallelLinear,
        *,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        scale: float,
        rope: Any,
        q_norm: Any = None,
        k_norm: Any = None,
    ) -> None:
        super().__init__()
        self.qkv_proj = qkv_proj
        self.o_proj = o_proj
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.scale = float(scale)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.rope = rope
        if q_norm is not None:
            self.q_norm = q_norm
        if k_norm is not None:
            self.k_norm = k_norm

    @classmethod
    def from_attention(
        cls,
        attn: nn.Module,
        plan: AsymmetricTPPlan,
        rank: int,
        group: Any = None,
    ) -> "AsymFusedAttention":
        n_heads = int(attn.n_heads)
        n_kv_heads = int(attn.n_kv_heads)
        head_dim = int(getattr(attn, "head_dim", int(round(float(attn.scale) ** -2))))
        q_st_h, q_en_h = plan.q_head_range(rank)
        kv_st_h, kv_en_h = plan.kv_head_range(rank)
        q_st, q_en = q_st_h * head_dim, q_en_h * head_dim
        kv_st, kv_en = kv_st_h * head_dim, kv_en_h * head_dim
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim

        if getattr(attn, "qkv_proj", None) is not None:
            qkv_proj = AsymColumnParallelLinear.from_concat(
                [attn.qkv_proj, attn.qkv_proj, attn.qkv_proj],
                [
                    (q_st, q_en),
                    (q_dim + kv_st, q_dim + kv_en),
                    (q_dim + kv_dim + kv_st, q_dim + kv_dim + kv_en),
                ],
            )
        else:
            qkv_proj = AsymColumnParallelLinear.from_concat(
                [attn.q_proj, attn.k_proj, attn.v_proj],
                [(q_st, q_en), (kv_st, kv_en), (kv_st, kv_en)],
            )

        qn = getattr(attn, "q_norm", None)
        kn = getattr(attn, "k_norm", None)
        if qn is not None and hasattr(qn, "weight") and int(qn.weight.shape[0]) == q_dim:
            qn.weight = mx.contiguous(qn.weight[q_st:q_en])
        if kn is not None and hasattr(kn, "weight") and int(kn.weight.shape[0]) == kv_dim:
            kn.weight = mx.contiguous(kn.weight[kv_st:kv_en])

        o_proj = AsymRowParallelLinear.from_linear(
            attn.o_proj, q_st, q_en, rank=rank, group=group
        )
        return cls(
            qkv_proj=qkv_proj,
            o_proj=o_proj,
            n_heads=q_en_h - q_st_h,
            n_kv_heads=kv_en_h - kv_st_h,
            head_dim=head_dim,
            scale=float(attn.scale),
            rope=attn.rope,
            q_norm=qn,
            k_norm=kn,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Any = None,
    ) -> mx.array:
        B, L, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = mx.split(qkv, [self.q_dim, self.q_dim + self.kv_dim], axis=-1)

        qn = getattr(self, "q_norm", None)
        kn = getattr(self, "k_norm", None)
        if qn is not None and hasattr(qn, "weight") and int(qn.weight.shape[0]) == self.q_dim:
            q = qn(q)
        if kn is not None and hasattr(kn, "weight") and int(kn.weight.shape[0]) == self.kv_dim:
            k = kn(k)

        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if qn is not None and hasattr(qn, "weight") and int(qn.weight.shape[0]) == self.head_dim:
            q = qn(q)
        if kn is not None and hasattr(kn, "weight") and int(kn.weight.shape[0]) == self.head_dim:
            k = kn(k)

        if cache is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q)
            k = self.rope(k)

        eff_mask = "causal" if (mask is None and L > 1) else mask
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.q_dim)
        return self.o_proj(out)


class AsymFusedSwiGLUMLP(nn.Module):
    """Fused `[W_gate_local; W_up_local]` + Row-Parallel `down_proj` SwiGLU MLP for Asym-TP.

    Cuts dense MLP linear GPU dispatches from 3 (`gate, up, down`) down to 2 (`gate_up, down`).
    """

    def __init__(
        self,
        gate_up_proj: AsymColumnParallelLinear,
        down_proj: AsymRowParallelLinear,
        inter_dim: int,
    ) -> None:
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.inter_dim = int(inter_dim)

    @classmethod
    def from_mlp(
        cls,
        mlp: nn.Module,
        f_st: int,
        f_en: int,
        *,
        rank: int = 0,
        group: Any = None,
    ) -> "AsymFusedSwiGLUMLP":
        gu_proj = AsymColumnParallelLinear.from_concat(
            [mlp.gate_proj, mlp.up_proj],
            [(f_st, f_en), (f_st, f_en)],
        )
        dn_proj = AsymRowParallelLinear.from_linear(
            mlp.down_proj, f_st, f_en, rank=rank, group=group
        )
        return cls(gu_proj, dn_proj, inter_dim=f_en - f_st)

    def __call__(self, x: mx.array) -> mx.array:
        gu = self.gate_up_proj(x)
        g, u = mx.split(gu, 2, axis=-1)
        return self.down_proj(nn.silu(g) * u)


class AsymEPMoEMLP(nn.Module):
    """Asymmetric Expert-Parallel (`Asym-EP`) MoE block preserving full expert `intermediate_size`.

    Evaluates ONLY locally-owned routed experts `[expert_start, expert_end)` (plus optional
    `shared_experts` on rank 0) and performs ONE `all_sum` on `[B, L, D]` per MoE block,
    maintaining 100% mathematically exact parity to unsharded MoE while avoiding narrow-K DRAM collapse.
    """

    def __init__(
        self,
        gate: nn.Module,
        switch_mlp: AsymSwitchGLU,
        *,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool = True,
        rank: int = 0,
        shared_expert_rank: int = 0,
        shared_experts: nn.Module | None = None,
        group: Any = None,
        replicate_shared_overlap: bool = False,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.switch_mlp = switch_mlp
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.rank = int(rank)
        self.shared_expert_rank = int(shared_expert_rank)
        self._group = group
        self._replicate_shared_overlap = bool(replicate_shared_overlap and shared_experts is not None)
        if shared_experts is not None and (self._replicate_shared_overlap or self.rank == self.shared_expert_rank):
            self.shared_experts = shared_experts

    @classmethod
    def from_moe_mlp(
        cls,
        mlp: nn.Module,
        expert_start: int,
        expert_end: int,
        *,
        rank: int = 0,
        shared_expert_rank: int = 0,
        group: Any = None,
        fuse_gate_up: bool = True,
        replicate_shared_overlap: bool = False,
    ) -> "AsymEPMoEMLP":
        sw = mlp.switch_mlp
        ref_proj = (
            sw.gate_up_proj
            if (getattr(sw, "gate_up_proj", None) is not None and getattr(sw, "gate_proj", None) is None)
            else sw.gate_proj
        )
        num_experts = int(getattr(mlp, "num_experts", ref_proj.weight.shape[0]))
        top_k = int(getattr(mlp, "top_k", getattr(mlp, "num_experts_per_tok", 8)))
        norm_topk = bool(getattr(mlp, "norm_topk_prob", True))
        # Keep switch_mlp group=None so all_sum happens ONCE on the reduced [B, L, D] tensor!
        sw_shard = AsymSwitchGLU.from_switch_glu(
            sw,
            expert_start,
            expert_end,
            group=None,
            fuse_gate_up=fuse_gate_up,
        )
        shared = getattr(mlp, "shared_experts", None)
        return cls(
            gate=mlp.gate,
            switch_mlp=sw_shard,
            num_experts=num_experts,
            top_k=top_k,
            norm_topk_prob=norm_topk,
            rank=rank,
            shared_expert_rank=shared_expert_rank,
            shared_experts=shared,
            group=group,
            replicate_shared_overlap=replicate_shared_overlap,
        )

    def __call__(self, x: mx.array) -> mx.array:
        gate_out = self.gate(x)
        if isinstance(gate_out, tuple) and len(gate_out) == 2:
            # DeepSeek-V3/V32/V41 & GLM-5/GlmMoeDsa MoEGate returns (inds, scores) directly
            inds, scores = gate_out
        else:
            gates = mx.softmax(gate_out.astype(mx.float32), axis=-1)
            inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds, scores=scores)
        shared = getattr(self, "shared_experts", None)
        if self._replicate_shared_overlap and shared is not None:
            y_shared = shared(x)
            if self._group is not None and hasattr(self._group, "all_sum_overlapped_mlx"):
                y_sum, y_shared = self._group.all_sum_overlapped_mlx(y, overlap_gpu=y_shared)
                return y_sum + y_shared
            mx.async_eval(y_shared)
            return _apply_group_all_sum(y, self._group) + y_shared
        if shared is not None and self.rank == self.shared_expert_rank:
            y = y + shared(x)
        return _apply_group_all_sum(y, self._group)


def _asym_shard_attention(
    attn: nn.Module,
    plan: AsymmetricTPPlan,
    rank: int,
    group: Any = None,
) -> None:
    n_heads = int(attn.n_heads)
    n_kv_heads = int(attn.n_kv_heads)
    head_dim = int(getattr(attn, "head_dim", int(round(float(attn.scale) ** -2))))

    q_st_h, q_en_h = plan.q_head_range(rank)
    kv_st_h, kv_en_h = plan.kv_head_range(rank)
    q_st, q_en = q_st_h * head_dim, q_en_h * head_dim
    kv_st, kv_en = kv_st_h * head_dim, kv_en_h * head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    if getattr(attn, "qkv_proj", None) is not None:
        _row_shard_concat_blocks(
            attn.qkv_proj,
            [(q_st, q_en), (q_dim + kv_st, q_dim + kv_en), (q_dim + kv_dim + kv_st, q_dim + kv_dim + kv_en)],
        )
    else:
        attn.q_proj = AsymColumnParallelLinear.from_linear(attn.q_proj, q_st, q_en)
        attn.k_proj = AsymColumnParallelLinear.from_linear(attn.k_proj, kv_st, kv_en)
        attn.v_proj = AsymColumnParallelLinear.from_linear(attn.v_proj, kv_st, kv_en)

    # Full-vector QK-Norm slicing (per-head QK-Norm stays unchanged).
    qn = getattr(attn, "q_norm", None)
    kn = getattr(attn, "k_norm", None)
    if qn is not None and hasattr(qn, "weight") and int(qn.weight.shape[0]) == q_dim:
        qn.weight = mx.contiguous(qn.weight[q_st:q_en])
    if kn is not None and hasattr(kn, "weight") and int(kn.weight.shape[0]) == kv_dim:
        kn.weight = mx.contiguous(kn.weight[kv_st:kv_en])

    attn.o_proj = AsymRowParallelLinear.from_linear(
        attn.o_proj, q_st, q_en, rank=rank, group=group
    )
    attn.n_heads = q_en_h - q_st_h
    attn.n_kv_heads = kv_en_h - kv_st_h
    if hasattr(attn, "q_dim"):
        attn.q_dim = q_en - q_st
    if hasattr(attn, "kv_dim"):
        attn.kv_dim = kv_en - kv_st


def _asym_shard_mlp(
    mlp: nn.Module,
    plan: AsymmetricTPPlan,
    rank: int,
    group: Any = None,
) -> None:
    if hasattr(mlp, "switch_mlp") and hasattr(mlp, "gate"):
        e_st, e_en = plan.expert_range(rank)
        mlp.switch_mlp = AsymSwitchGLU.from_switch_glu(
            mlp.switch_mlp, e_st, e_en, group=group
        )
        return

    f_st, f_en = plan.ffn_range(rank)
    mlp.gate_proj = AsymColumnParallelLinear.from_linear(mlp.gate_proj, f_st, f_en)
    mlp.up_proj = AsymColumnParallelLinear.from_linear(mlp.up_proj, f_st, f_en)
    mlp.down_proj = AsymRowParallelLinear.from_linear(
        mlp.down_proj, f_st, f_en, rank=rank, group=group
    )


def shard_model_asym_tp(
    model: nn.Module,
    weights_ratio: Sequence[float],
    rank: int,
    group: Any = None,
    *,
    uma_gib: Sequence[float] | None = None,
    model_size_gib: float = 0.0,
    shard_lm_head: bool = True,
    fuse_projections: bool = True,
) -> AsymmetricTPPlan:
    """Shard `model` in-place using bandwidth-proportional `Asym-TP` + asymmetric `EP`.

    When `fuse_projections=True` (default), dense `[W_q_local; W_k_local; W_v_local]` and
    `[W_gate_local; W_up_local]` are fused per rank after sharding, cutting per-layer GPU
    linear dispatches by 42.9% (7 -> 4) for higher prefill & decode efficiency.
    """
    world_size = len(weights_ratio)
    layers = model.model.layers
    first_ly = layers[0]
    attn0 = first_ly.self_attn
    mlp0 = first_ly.mlp

    n_heads = int(attn0.n_heads)
    n_kv_heads = int(attn0.n_kv_heads)
    group_size = 64

    num_experts = 0
    intermediate_size = 0
    if hasattr(mlp0, "switch_mlp") and hasattr(mlp0, "gate"):
        num_experts = int(mlp0.switch_mlp.gate_proj.weight.shape[0])
        intermediate_size = int(mlp0.switch_mlp.gate_proj.weight.shape[1])
        group_size = int(getattr(mlp0.switch_mlp.gate_proj, "group_size", 64))
    else:
        intermediate_size = int(mlp0.gate_proj.weight.shape[0])
        group_size = int(getattr(mlp0.gate_proj, "group_size", 64))

    vocab_size = int(model.model.embed_tokens.weight.shape[0])
    plan = compute_asymmetric_tp_plan(
        weights_ratio,
        rank=rank,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        vocab_size=vocab_size,
        group_size=group_size,
        uma_gib=uma_gib,
        model_size_gib=model_size_gib,
    )

    if world_size <= 1:
        model._asym_tp_plan = plan
        return plan

    for ly in layers:
        if fuse_projections and not isinstance(ly.self_attn, GatedDeltaNetAttention):
            ly.self_attn = AsymFusedAttention.from_attention(ly.self_attn, plan, rank, group=group)
        else:
            _asym_shard_attention(ly.self_attn, plan, rank, group=group)

        if hasattr(ly.mlp, "switch_mlp") and hasattr(ly.mlp, "gate"):
            e_st, e_en = plan.expert_range(rank)
            ly.mlp = AsymEPMoEMLP.from_moe_mlp(
                ly.mlp, e_st, e_en, rank=rank, group=group, fuse_gate_up=fuse_projections
            )
        elif fuse_projections and hasattr(ly.mlp, "gate_proj") and hasattr(ly.mlp, "up_proj"):
            f_st, f_en = plan.ffn_range(rank)
            ly.mlp = AsymFusedSwiGLUMLP.from_mlp(ly.mlp, f_st, f_en, rank=rank, group=group)
        else:
            _asym_shard_mlp(ly.mlp, plan, rank, group=group)
        mx.eval(ly.parameters())

    tie_emb = bool(getattr(getattr(model, "args", None), "tie_word_embeddings", False))
    v_st, v_en = plan.vocab_range(rank)
    if shard_lm_head and not tie_emb and getattr(model, "lm_head", None) is not None:
        model.lm_head = AsymColumnParallelLinear.from_linear(model.lm_head, v_st, v_en)
        mx.eval(model.lm_head.parameters())

    model._asym_tp_plan = plan
    model._tp_rank = int(rank)
    model._tp_world_size = int(world_size)
    model._tp_vocab_offset = int(v_st)
    model._tp_vocab_local = int(v_en - v_st)
    model._tp_vocab_parallel = bool(shard_lm_head and not tie_emb)
    model._asym_fused_projections = bool(fuse_projections)
    if hasattr(model, "eval"):
        model.eval()
    return plan


def _is_standard_gqa_attention(attn: nn.Module) -> bool:
    """Return True if `attn` is a standard GQA/MHA block (not MLA `qkv_a_proj`/`q_a_proj` or DeltaNet)."""
    if isinstance(attn, GatedDeltaNetAttention):
        return False
    if any(hasattr(attn, a) for a in ("qkv_a_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa")):
        return False
    has_qkv = getattr(attn, "qkv_proj", None) is not None
    has_sep = all(getattr(attn, a, None) is not None for a in ("q_proj", "k_proj", "v_proj"))
    return (has_qkv or has_sep) and hasattr(attn, "n_heads") and hasattr(attn, "n_kv_heads")


def shard_moe_asym_ep(
    model: nn.Module,
    rank: int,
    world_size: int,
    ratios: Sequence[float] | None = None,
    mesh_group: Any = None,
    *,
    uma_gib: Sequence[float] | None = None,
    model_size_gib: float = 0.0,
    shard_attention_tp: bool = False,
    shard_lm_head: bool = False,
    fuse_gate_up: bool = True,
    replicate_shared_overlap: bool = False,
) -> AsymmetricTPPlan:
    """Shard MoE routed experts across `world_size` ranks proportional to `ratios` (`Asym-EP`).

    Partitions the `E` routed experts (e.g. `48 / 48 / 16 / 16` of `128` experts for
    `ratios=[3, 3, 1, 1]` or `64 / 64` for `ratios=[1, 1]`) WITHOUT slicing each expert's
    `intermediate_size`, keeping M5 DRAM bursts wide (`480+ GB/s`) and reducing via a single
    `mesh_group.all_sum_mlx` per MoE block with 100% mathematically exact parity.

    Handles mixed MLA (`qkv_a_proj`/`q_b_proj`) + GQA (`qkv_proj`) architectures, `MoEGate`
    tuple routers, `shared_experts` with `gate_up_proj`, and VLM `language_model` wrappers
    (e.g. `hydra-1-flash` / `Glm5Next`, `DeepSeek-V3/V4.1`).
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"Invalid rank={rank} for world_size={world_size}")

    w_ratios = list(ratios) if ratios is not None else [1.0] * world_size
    if len(w_ratios) != world_size:
        raise ValueError(f"len(ratios)={len(w_ratios)} != world_size={world_size}")

    lang_model = getattr(model, "language_model", model)
    inner = getattr(lang_model, "model", lang_model)
    layers = inner.layers
    gqa_attn = next((ly.self_attn for ly in layers if _is_standard_gqa_attention(ly.self_attn)), None)
    attn_ref = gqa_attn if gqa_attn is not None else layers[0].self_attn
    n_heads = int(getattr(attn_ref, "n_heads", getattr(attn_ref, "num_heads", 0)))
    n_kv_heads = int(getattr(attn_ref, "n_kv_heads", getattr(attn_ref, "num_key_value_heads", 0)))
    if n_kv_heads > 0 and n_heads > 0 and n_heads % n_kv_heads != 0:
        n_kv_heads = 0

    num_experts = 0
    inter_size = 0
    group_size = 64
    for ly in layers:
        if hasattr(ly.mlp, "switch_mlp") and hasattr(ly.mlp, "gate"):
            sw = ly.mlp.switch_mlp
            has_gu = getattr(sw, "gate_up_proj", None) is not None and getattr(sw, "gate_proj", None) is None
            gp = sw.gate_up_proj if has_gu else sw.gate_proj
            num_experts = int(gp.weight.shape[0])
            inter_size = int(gp.weight.shape[1] // 2) if has_gu else int(gp.weight.shape[1])
            group_size = int(getattr(gp, "group_size", 64))
            break
    if num_experts == 0:
        raise ValueError("shard_moe_asym_ep requires at least one MoE layer with `switch_mlp` and `gate`")

    vocab_size = int(inner.embed_tokens.weight.shape[0])
    plan = compute_asymmetric_tp_plan(
        w_ratios,
        rank=rank,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        intermediate_size=inter_size,
        num_experts=num_experts,
        vocab_size=vocab_size,
        group_size=group_size,
        uma_gib=uma_gib,
        model_size_gib=model_size_gib,
    )
    # Honor explicit integer-like ratios directly (e.g. [3, 3, 1, 1] -> [48, 48, 16, 16])
    # when not overridden by uma_constrained reallocation.
    if not plan.uma_constrained:
        exp_gran = 1
        plan.expert_counts_per_rank = _apportion_weighted(
            num_experts, w_ratios, granularity=exp_gran, min_per_rank=1 if num_experts >= world_size else 0
        )

    if world_size <= 1:
        model._asym_ep_plan = plan
        return plan

    import gc

    # Place shared_experts on the rank with strictly highest ratio (ties default to rank 0)
    shared_rank = max(range(world_size), key=lambda r_idx: (w_ratios[r_idx], -r_idx))
    e_st, e_en = plan.expert_range(rank)
    for idx, ly in enumerate(layers):
        if shard_attention_tp and _is_standard_gqa_attention(ly.self_attn):
            ly.self_attn = AsymFusedAttention.from_attention(ly.self_attn, plan, rank, group=mesh_group)
        if hasattr(ly.mlp, "switch_mlp") and hasattr(ly.mlp, "gate"):
            ly.mlp = AsymEPMoEMLP.from_moe_mlp(
                ly.mlp,
                e_st,
                e_en,
                rank=rank,
                shared_expert_rank=shared_rank,
                group=mesh_group,
                fuse_gate_up=fuse_gate_up,
                replicate_shared_overlap=replicate_shared_overlap,
            )
        mx.eval(ly.parameters())
        if (idx + 1) % 4 == 0:
            gc.collect()
            mx.clear_cache()
    gc.collect()
    mx.clear_cache()

    tie_emb = bool(getattr(getattr(lang_model, "args", None), "tie_word_embeddings", False))
    v_st, v_en = plan.vocab_range(rank)
    if shard_lm_head and not tie_emb and getattr(lang_model, "lm_head", None) is not None:
        lang_model.lm_head = AsymColumnParallelLinear.from_linear(lang_model.lm_head, v_st, v_en)
        mx.eval(lang_model.lm_head.parameters())

    model._asym_ep_plan = plan
    model._tp_rank = int(rank)
    model._tp_world_size = int(world_size)
    model._tp_vocab_offset = int(v_st if shard_lm_head and not tie_emb else 0)
    model._tp_vocab_local = int((v_en - v_st) if shard_lm_head and not tie_emb else vocab_size)
    model._tp_vocab_parallel = bool(shard_lm_head and not tie_emb)
    if hasattr(model, "eval"):
        model.eval()
    return plan


# =============================================================================
# Phase 5.1: Multi-Node Synchronized Speculative Decoding (`Asym-TP / Asym-EP`)
# =============================================================================

class _SpecKVCache:
    """Lightweight contiguous KV cache with O(1) rollback/trim for speculative verification."""

    def __init__(self, step: int = 256) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self._step = int(step)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        n_new = int(keys.shape[2])
        if self.keys is None or (prev + n_new) > int(self.keys.shape[2]):
            B, n_kv, _, D = keys.shape
            n_steps = (self._step + n_new - 1) // self._step
            k_shape = (B, n_kv, n_steps * self._step, D)
            v_shape = (B, n_kv, n_steps * self._step, int(values.shape[3]))
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev % self._step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += n_new
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def trim(self, n: int) -> int:
        n_trim = min(max(0, int(n)), self.offset)
        self.offset -= n_trim
        return n_trim


class _SessionNGramDrafter:
    """Zero-aux suffix-matching n-gram drafter (fast, deterministic, rank-0 only)."""

    def __init__(self, max_ngram: int = 4) -> None:
        self.max_ngram = int(max_ngram)
        self._history: list[int] = []
        self._tables: list[dict[tuple[int, ...], int]] = [{} for _ in range(self.max_ngram + 1)]

    def append(self, tokens: Sequence[int]) -> None:
        for t in tokens:
            ti = int(t)
            h_len = len(self._history)
            for n in range(1, min(self.max_ngram, h_len) + 1):
                key = tuple(self._history[-n:])
                self._tables[n][key] = ti
            self._history.append(ti)

    def draft(self, root_tok: int, k: int) -> list[int]:
        ctx = list(self._history[-(self.max_ngram) :])
        if not ctx or ctx[-1] != int(root_tok):
            ctx.append(int(root_tok))
        out: list[int] = []
        for _ in range(k):
            nxt: int | None = None
            for n in range(min(self.max_ngram, len(ctx)), 0, -1):
                cand = self._tables[n].get(tuple(ctx[-n:]))
                if cand is not None:
                    nxt = cand
                    break
            if nxt is None:
                nxt = ctx[-1]
            out.append(int(nxt))
            ctx.append(int(nxt))
        return out


class _HybridSuffixRecycleDrafter:
    """Deterministic zero-RAM `SuffixDecoding` (1..32-tok SAM) + `RadixSessionDrafter` + `<=2 MiB` `TokenRecyclingMatrix`."""

    def __init__(self, base_drafter: Any | None = None) -> None:
        from compiler.sota_spec_2026 import SuffixAutomatonDrafter, TokenRecyclingMatrix

        self.sam = SuffixAutomatonDrafter(max_window=8192)
        self.recycler = TokenRecyclingMatrix(vocab_size=262144)
        self.base = base_drafter
        self._prev_tok = -1

    def append_tokens(self, toks: Sequence[int]) -> None:
        t_list = [int(t) for t in toks]
        if not t_list:
            return
        self.sam.ingest(t_list)
        self._prev_tok = t_list[-2] if len(t_list) >= 2 else t_list[-1]
        if self.base is not None:
            if hasattr(self.base, "append_tokens"):
                self.base.append_tokens(t_list)
            elif hasattr(self.base, "append"):
                self.base.append(t_list)

    def record_verifier_transitions(self, cand_ids: Sequence[int], pred_ids: Sequence[int]) -> None:
        self.recycler.update_from_verification(
            [int(x) for x in cand_ids],
            [int(x) for x in pred_ids],
            prev_context_tok=self._prev_tok,
        )

    def draft(self, cur_tok: int, k: int) -> list[int]:
        if k <= 0:
            return []
        # 1. Longest suffix-automaton match (1..32 tokens, O(1) amortized)
        chain, _, _ = self.sam.draft(max_k=k, min_match_len=2)
        # 2. Fall back to RadixSessionDrafter if SAM match shorter than k
        if len(chain) < k and self.base is not None:
            seed = chain[-1] if chain else int(cur_tok)
            rem = k - len(chain)
            if hasattr(self.base, "draft_primary_chain"):
                more, _, _ = self.base.draft_primary_chain(seed, max_len=rem)
            else:
                more = self.base.draft(seed, rem)
            chain.extend(more[:rem])
        # 3. Fill any remaining tail slots from the <=2.00 MiB Verifier Token Recycling Matrix!
        if len(chain) < k:
            seed = chain[-1] if chain else int(cur_tok)
            prev_ctx = chain[-2] if len(chain) >= 2 else (int(cur_tok) if chain else self._prev_tok)
            rec = self.recycler.draft_chain(seed, prev_tok=prev_ctx, max_k=k - len(chain), min_conf=1)
            chain.extend(rec)
        if len(chain) < k:
            pad = chain[-1] if chain else int(cur_tok)
            chain.extend([pad] * (k - len(chain)))
        return chain[:k]

    def draft_confident(self, cur_tok: int, max_k: int = 4) -> list[int]:
        """Return 0..max_k genuinely high-confidence draft tokens (NO dummy padding for giant MoEs)."""
        if max_k <= 0:
            return []
        # 1. Exact suffix-automaton match (>=3-token suffix match in prompt/output history)
        chain, match_len, _ = self.sam.draft(max_k=max_k, min_match_len=3)
        # 2. High-confidence (>=2 verified hits) verifier token recycling tail
        if len(chain) < max_k:
            seed = chain[-1] if chain else int(cur_tok)
            prev_ctx = chain[-2] if len(chain) >= 2 else (int(cur_tok) if chain else self._prev_tok)
            rec = self.recycler.draft_chain(seed, prev_tok=prev_ctx, max_k=max_k - len(chain), min_conf=2)
            chain.extend(rec)
        return [int(t) for t in chain[:max_k]]

    def close(self) -> None:
        if self.base is not None and hasattr(self.base, "close"):
            self.base.close()


class AsymTPSpeculativeEngine:
    """Deadlock-free multi-node synchronized speculative decoding for 2N / 4N Asym-TP & Asym-EP.

    Supports two lossless drafting modes (100% bit-exact greedy target parity):
      - `mode="replicated_draft_lm"`: Fast local draft LM (e.g. `Llama-3.2-1B-Instruct-4bit`,
        `0.7 GiB`, `<1.8 ms/tok` local, ZERO RDMA) drafts `K` tokens on Rank 0 and broadcasts
        `[step_k, cur_tok, d_1..d_k]` (`<=36 bytes`) via `broadcast_int32` (`~15 us`), so
        cross-rank FP tie-breaking (M5 Max vs M5 Pro) can NEVER diverge.
      - `mode="engram"`: Zero-aux `<2 us` CPU P-core `RadixSessionDrafter` (`libuma_engram.dylib`,
        with automatic fallback to `_SessionNGramDrafter`). Supports `zero_broadcast_engram=True`
        where every rank deterministically drafts identical tokens from the shared accepted stream
        with ZERO `broadcast_int32` round-trips!

    Optional rolling 4-sweep wall-clock EMA adaptive `K` tuning (`K in 0..max_draft_k`) ensures
    speculation never regresses below `L=1` decode on uncompressible text.
    """

    def __init__(
        self,
        target_model: nn.Module,
        *,
        rank: int | None = None,
        world_size: int | None = None,
        mesh_group: Any = None,
        draft_model: nn.Module | None = None,
        draft_k: int = 5,
        mode: str = "auto",
        adaptive_k: bool = False,
        max_draft_k: int = 7,
        zero_broadcast_engram: bool = False,
    ) -> None:
        self.target_model = target_model
        self.rank = int(getattr(target_model, "_tp_rank", 0)) if rank is None else int(rank)
        self.world_size = (
            int(getattr(target_model, "_tp_world_size", 1))
            if world_size is None
            else int(world_size)
        )
        self.mesh_group = mesh_group
        self.draft_model = draft_model
        self.max_draft_k = max(1, min(16, int(max_draft_k)))
        self.draft_k = max(0, min(self.max_draft_k, int(draft_k)))
        self.adaptive_k = bool(adaptive_k)
        self.zero_broadcast_engram = bool(zero_broadcast_engram)
        self.vocab_parallel = bool(getattr(target_model, "_tp_vocab_parallel", False))
        self.vocab_offset = int(getattr(target_model, "_tp_vocab_offset", 0))

        req_mode = str(mode).lower()
        if req_mode == "auto":
            self.draft_mode = "replicated_draft_lm" if draft_model is not None else "engram"
        else:
            self.draft_mode = req_mode

    @staticmethod
    def _make_engram_drafter() -> tuple[Any, str]:
        """Instantiate deterministic `SuffixDecoding` + `RadixSessionDrafter` + `TokenRecyclingMatrix` (<2 us)."""
        base: Any = None
        try:
            try:
                from bitplane_spec import RadixSessionDrafter
            except ImportError:
                from silicon_llm.bitplane_spec import RadixSessionDrafter
            base = RadixSessionDrafter()
        except Exception:
            base = _SessionNGramDrafter(max_ngram=4)
        try:
            return _HybridSuffixRecycleDrafter(base), "suffix_engram_recycle"
        except Exception:
            return base, "engram"

    def _broadcast_int32(self, arr: np.ndarray, root: int = 0) -> np.ndarray:
        if self.world_size <= 1 or self.mesh_group is None:
            return arr.copy()
        if hasattr(self.mesh_group, "broadcast_int32"):
            return self.mesh_group.broadcast_int32(arr, root=root)
        # Fallback using all_sum_mlx on int32 tensor (rank == root sends arr, others send 0)
        send = mx.array(arr if self.rank == root else np.zeros_like(arr), dtype=mx.int32)
        res = _apply_group_all_sum(send, self.mesh_group)
        mx.eval(res)
        return np.asarray(res, dtype=np.int32).reshape(-1)

    def _global_argmax(self, logits_local: mx.array) -> list[int]:
        """Compute exact global greedy argmax across ranks (handles replicated & vocab-parallel lm_head)."""
        # logits_local: [1, M, V_local]
        if not self.vocab_parallel or self.world_size <= 1 or self.mesh_group is None:
            ids = mx.argmax(logits_local, axis=-1).reshape(-1)
            mx.eval(ids)
            return [int(x) for x in ids.tolist()]

        if hasattr(self.mesh_group, "global_argmax_vocab_parallel"):
            return list(self.mesh_group.global_argmax_vocab_parallel(logits_local, self.vocab_offset))

        # Generic deadlock-free fallback using all_sum_mlx:
        lf = logits_local.astype(mx.float32)
        loc_vals = mx.max(lf, axis=-1).reshape(-1)
        loc_idxs = (mx.argmax(lf, axis=-1).reshape(-1) + self.vocab_offset).astype(mx.int32)
        mx.eval(loc_vals, loc_idxs)
        m = int(loc_vals.shape[0])
        v_np = np.asarray(loc_vals, dtype=np.float32)
        i_np = np.asarray(loc_idxs, dtype=np.int32)

        vals_slot = np.zeros((self.world_size, m), dtype=np.float32)
        idxs_slot = np.zeros((self.world_size, m), dtype=np.int32)
        vals_slot[self.rank] = v_np
        idxs_slot[self.rank] = i_np

        all_vals = _apply_group_all_sum(mx.array(vals_slot), self.mesh_group)
        all_idxs = _apply_group_all_sum(mx.array(idxs_slot), self.mesh_group)
        mx.eval(all_vals, all_idxs)
        av_np = np.asarray(all_vals, dtype=np.float32)
        ai_np = np.asarray(all_idxs, dtype=np.int32)
        best_r = np.argmax(av_np, axis=0)
        return [int(ai_np[best_r[j], j]) for j in range(m)]

    @staticmethod
    def _forward_model(model: nn.Module, toks: mx.array, caches: list[Any]) -> mx.array:
        try:
            out = model(toks, cache=caches)
            return out.logits if hasattr(out, "logits") else out
        except TypeError:
            # Support minimal test models whose inner layers take (h, cache=...)
            h = model.model.embed_tokens(toks)
            for ly, c in zip(model.model.layers, caches):
                if hasattr(ly, "input_layernorm"):
                    h = h + ly.self_attn(ly.input_layernorm(h), cache=c)
                    h = h + ly.mlp(ly.post_attention_layernorm(h))
                else:
                    h = h + ly.self_attn(h, cache=c)
                    h = h + ly.mlp(h)
            if hasattr(model.model, "norm"):
                h = model.model.norm(h)
            return model.lm_head(h)

    def verify_step(self, cand_sync: np.ndarray, caches: list[Any]) -> list[int]:
        """Run one batched `[1, M]` verification pass across all ranks and return exact global argmax IDs."""
        m = int(cand_sync.size)
        cand_mx = mx.array(cand_sync.reshape(1, m), dtype=mx.int32)
        v_logits = self._forward_model(self.target_model, cand_mx, caches)
        return self._global_argmax(v_logits)

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 64,
        draft_k: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Run synchronized multi-node speculative decoding with 100% greedy target parity."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if max_new_tokens <= 0:
            return [], {"sweeps": 0, "tokens_per_sweep": 0.0, "total_generated_tokens": 0}

        init_k = self.draft_k if draft_k is None else max(0, min(self.max_draft_k, int(draft_k)))
        prompt_list = [int(t) for t in prompt_ids]
        n_layers = len(self.target_model.model.layers)
        t_caches = [_SpecKVCache() for _ in range(n_layers)]

        # 1. Prefill prompt on target model across all ranks
        t0 = time.perf_counter()
        p_arr = mx.array([prompt_list], dtype=mx.int32)
        p_logits = self._forward_model(self.target_model, p_arr, t_caches)
        first_tok = self._global_argmax(p_logits[:, -1:, :])[0]
        t_prefill = time.perf_counter() - t0

        generated: list[int] = [first_tok]
        if max_new_tokens == 1:
            return generated, {
                "prefill_seconds": t_prefill,
                "decode_seconds": 0.0,
                "decode_tok_per_sec": 0.0,
                "tokens_per_sweep": 1.0,
                "mean_accept_len": 1.0,
                "sweeps": 0,
                "draft_k": init_k,
                "final_draft_k": init_k,
                "draft_mode": self.draft_mode,
                "adaptive_k": self.adaptive_k,
                "total_generated_tokens": 1,
                "rdma_barrier_amortization_x": 1.0,
            }

        # 2. Initialize drafter (replicated draft LM on rank 0, or deterministic engram/ngram)
        use_draft_lm = self.draft_model is not None and self.draft_mode == "replicated_draft_lm"
        # Broadcast is ALWAYS enabled for draft LM (prevents FP divergence across M5 Max vs M5 Pro)
        # and optional for deterministic engram/ngram (zero_broadcast_engram=True skips broadcast!)
        use_broadcast = use_draft_lm or (not self.zero_broadcast_engram)
        resolved_mode = "replicated_draft_lm" if use_draft_lm else self.draft_mode

        engram_drafter: Any = None
        d_caches: list[_SpecKVCache] | None = None
        if use_draft_lm:
            if self.rank == 0:
                d_caches = [_SpecKVCache() for _ in range(len(self.draft_model.model.layers))]
                d_logits = self._forward_model(self.draft_model, p_arr, d_caches)
                mx.eval(d_logits)
        else:
            if (not use_broadcast) or self.rank == 0:
                engram_drafter, resolved_mode = self._make_engram_drafter()
                if hasattr(engram_drafter, "append_tokens"):
                    engram_drafter.append_tokens(prompt_list)
                    engram_drafter.append_tokens([first_tok])
                else:
                    engram_drafter.append(prompt_list)
                    engram_drafter.append([first_tok])

        cur_tok = first_tok
        cur_k = init_k
        sweeps = 0
        total_accepted = 0
        # Rolling 4-sweep EMA state for adaptive_k (alpha = 2 / (4 + 1) = 0.4)
        ema_alpha = 0.4
        ema_ms_per_tok: float | None = None
        best_l1_ms_per_tok: float | None = None
        ema_acc_ratio: float | None = None
        low_accept_streak = 0
        probe_cooldown = 0

        # Fixed packet size [step_k, cur_tok, d_1..d_max] when adaptive_k + broadcast is active
        pkt_len = self.max_draft_k + 2
        t_dec0 = time.perf_counter()

        try:
            while len(generated) < max_new_tokens:
                t_sw0 = time.perf_counter()
                rem = max_new_tokens - len(generated)
                step_k = min(cur_k, max(0, rem - 1)) if rem > 1 else 0

                # Step A: Draft `step_k` candidate tokens
                if use_broadcast:
                    if self.adaptive_k:
                        pkt = np.zeros(pkt_len, dtype=np.int32)
                        if self.rank == 0:
                            pkt[0] = step_k
                            pkt[1] = cur_tok
                            if step_k > 0:
                                drafted = self._draft_tokens_local(
                                    cur_tok, step_k, d_caches, engram_drafter
                                )
                                for di, dt_id in enumerate(drafted):
                                    pkt[2 + di] = dt_id
                        pkt_sync = self._broadcast_int32(pkt, root=0)
                        step_k = int(pkt_sync[0])
                        cand_sync = pkt_sync[1 : 2 + step_k]
                    else:
                        cand_np = np.zeros(step_k + 1, dtype=np.int32)
                        if self.rank == 0:
                            cand_np[0] = cur_tok
                            if step_k > 0:
                                drafted = self._draft_tokens_local(
                                    cur_tok, step_k, d_caches, engram_drafter
                                )
                                for di, dt_id in enumerate(drafted):
                                    cand_np[1 + di] = dt_id
                        cand_sync = self._broadcast_int32(cand_np, root=0)
                else:
                    # Zero-broadcast deterministic engram mode: every rank drafts identically in <2 us!
                    cand_np = np.zeros(step_k + 1, dtype=np.int32)
                    cand_np[0] = cur_tok
                    if step_k > 0:
                        drafted = self._draft_tokens_local(
                            cur_tok, step_k, None, engram_drafter
                        )
                        actual_k = len(drafted)
                        if actual_k < step_k:
                            step_k = actual_k
                            cand_np = cand_np[: step_k + 1]
                        for di, dt_id in enumerate(drafted):
                            cand_np[1 + di] = dt_id
                    cand_sync = cand_np

                m = int(cand_sync.size)

                # Step B: Single-pass M = step_k + 1 parallel verification on target across all ranks
                preds = self.verify_step(cand_sync, t_caches)
                if engram_drafter is not None and hasattr(engram_drafter, "record_verifier_transitions"):
                    engram_drafter.record_verifier_transitions([int(x) for x in cand_sync], preds)

                # Step C: Exact greedy acceptance walk (identical across all ranks)
                accepted: list[int] = []
                n_keep_kv = 0
                all_matched = True
                for j in range(step_k):
                    t_pred = preds[j]
                    accepted.append(t_pred)
                    n_keep_kv = j + 1
                    if t_pred != int(cand_sync[j + 1]):
                        all_matched = False
                        break
                if all_matched:
                    accepted.append(preds[step_k])
                    n_keep_kv = step_k + 1

                # Step D: Trim rejected KV cache slots in lockstep
                n_trim = m - n_keep_kv
                if n_trim > 0:
                    for tc in t_caches:
                        tc.trim(n_trim)

                # Step E: Synchronize drafter state with exact accepted tokens (zero redundant prefill!)
                if use_draft_lm and self.rank == 0 and d_caches is not None:
                    # During Step A, draft LM already processed `cand_sync[0 .. step_k - 1]` (`step_k` toks).
                    if step_k > 0:
                        if n_keep_kv <= step_k:
                            trim_d = step_k - n_keep_kv
                            if trim_d > 0:
                                for dc in d_caches:
                                    dc.trim(trim_d)
                        else:
                            # All `step_k` matched -> feed only the 1 bonus token `cand_sync[step_k]`
                            if len(generated) + len(accepted) < max_new_tokens:
                                _ = self._forward_model(
                                    self.draft_model,
                                    mx.array([[int(cand_sync[step_k])]], dtype=mx.int32),
                                    d_caches,
                                )
                    elif len(generated) + len(accepted) < max_new_tokens:
                        # step_k == 0 (L=1 fallback): feed `cand_sync[0]` so draft KV stays in lockstep
                        _ = self._forward_model(
                            self.draft_model,
                            mx.array([[int(cand_sync[0])]], dtype=mx.int32),
                            d_caches,
                        )
                elif engram_drafter is not None:
                    if hasattr(engram_drafter, "append_tokens"):
                        engram_drafter.append_tokens(accepted)
                    else:
                        engram_drafter.append(accepted)

                # Emit accepted tokens (clamped to max_new_tokens)
                take = min(len(accepted), max_new_tokens - len(generated))
                generated.extend(accepted[:take])
                cur_tok = accepted[-1]
                sweeps += 1
                total_accepted += take

                # Step F: Rolling 4-sweep EMA adaptive K tuning (K in 0..max_draft_k)
                if self.adaptive_k:
                    sw_ms = (time.perf_counter() - t_sw0) * 1000.0
                    ms_per_tok = sw_ms / max(1, len(accepted))
                    ema_ms_per_tok = (
                        ms_per_tok
                        if ema_ms_per_tok is None
                        else (ema_alpha * ms_per_tok + (1.0 - ema_alpha) * ema_ms_per_tok)
                    )
                    if step_k == 0:
                        best_l1_ms_per_tok = (
                            ms_per_tok
                            if best_l1_ms_per_tok is None
                            else min(best_l1_ms_per_tok, ms_per_tok)
                        )
                        probe_cooldown += 1
                        if probe_cooldown >= 6:
                            cur_k = min(2, self.max_draft_k)
                            probe_cooldown = 0
                            low_accept_streak = 0
                    else:
                        acc_ratio = float(len(accepted) - 1) / float(step_k)
                        ema_acc_ratio = (
                            acc_ratio
                            if ema_acc_ratio is None
                            else (ema_alpha * acc_ratio + (1.0 - ema_alpha) * ema_acc_ratio)
                        )
                        # Only rank 0 uses wall-clock ms_per_tok when broadcast is active;
                        # zero-broadcast engram uses purely deterministic ema_acc_ratio!
                        wall_regressed = (
                            use_broadcast
                            and self.rank == 0
                            and best_l1_ms_per_tok is not None
                            and ema_ms_per_tok > best_l1_ms_per_tok * 1.08
                        )
                        if (ema_acc_ratio < 0.15) or wall_regressed:
                            low_accept_streak += 1
                            if low_accept_streak >= 2:
                                cur_k = max(0, cur_k - 2)
                                low_accept_streak = 0
                        elif ema_acc_ratio >= 0.75 and len(accepted) >= step_k:
                            cur_k = min(self.max_draft_k, cur_k + 1)
                            low_accept_streak = 0
                        else:
                            low_accept_streak = 0
        finally:
            if engram_drafter is not None and hasattr(engram_drafter, "close"):
                try:
                    engram_drafter.close()
                except Exception:
                    pass

        t_dec = max(1e-6, time.perf_counter() - t_dec0)
        mean_acc = float(total_accepted) / max(1, sweeps)
        return generated, {
            "prefill_seconds": t_prefill,
            "decode_seconds": t_dec,
            "decode_tok_per_sec": float(total_accepted) / t_dec,
            "tokens_per_sweep": mean_acc,
            "mean_accept_len": mean_acc,
            "sweeps": sweeps,
            "draft_k": init_k,
            "final_draft_k": cur_k,
            "draft_mode": resolved_mode,
            "adaptive_k": self.adaptive_k,
            "zero_broadcast_engram": not use_broadcast,
            "total_generated_tokens": len(generated),
            "rdma_barrier_amortization_x": mean_acc,
        }

    def _draft_tokens_local(
        self,
        cur_tok: int,
        step_k: int,
        d_caches: list[_SpecKVCache] | None,
        engram_drafter: Any,
    ) -> list[int]:
        """Generate up to `step_k` draft tokens locally via draft LM or RadixSessionDrafter."""
        if self.draft_model is not None and d_caches is not None:
            out: list[int] = []
            d_cur = cur_tok
            for _ in range(step_k):
                dl = self._forward_model(
                    self.draft_model, mx.array([[d_cur]], dtype=mx.int32), d_caches
                )
                d_nxt = int(mx.argmax(dl[:, -1, :], axis=-1).item())
                out.append(d_nxt)
                d_cur = d_nxt
            return out
        if engram_drafter is not None:
            if hasattr(engram_drafter, "draft_primary_chain"):
                chain, _, _ = engram_drafter.draft_primary_chain(cur_tok, max_len=step_k)
                if len(chain) < step_k:
                    pad_tok = chain[-1] if chain else int(cur_tok)
                    chain.extend([pad_tok] * (step_k - len(chain)))
                return chain[:step_k]
            return engram_drafter.draft(cur_tok, step_k)
        return [int(cur_tok)] * step_k


def generate_asym_tp_speculative(
    target_model: nn.Module,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 64,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    mesh_group: Any = None,
    draft_model: nn.Module | None = None,
    draft_k: int = 6,
    mode: str = "auto",
    adaptive_k: bool = False,
    max_draft_k: int = 7,
    zero_broadcast_engram: bool = False,
) -> tuple[list[int], dict[str, Any]]:
    """Convenience entrypoint for multi-node synchronized speculative decoding (`Asym-TP` / `Asym-EP`)."""
    engine = AsymTPSpeculativeEngine(
        target_model,
        rank=rank,
        world_size=world_size,
        mesh_group=mesh_group,
        draft_model=draft_model,
        draft_k=draft_k,
        mode=mode,
        adaptive_k=adaptive_k,
        max_draft_k=max_draft_k,
        zero_broadcast_engram=zero_broadcast_engram,
    )
    return engine.generate(prompt_ids, max_new_tokens=max_new_tokens, draft_k=draft_k)
