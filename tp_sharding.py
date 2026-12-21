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
from typing import Any, Callable, Sequence
import mlx.core as mx
import mlx.nn as nn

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

    def __call__(self, x: mx.array, local_indices: mx.array) -> mx.array:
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
            )
        else:
            y = mx.gather_mm(
                x, self.weight.swapaxes(-1, -2), rhs_indices=local_indices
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
        gate_proj: _AsymSwitchLinearShard,
        up_proj: _AsymSwitchLinearShard,
        down_proj: _AsymSwitchLinearShard,
        *,
        expert_start: int,
        expert_end: int,
        total_experts: int,
        activation: Callable[[mx.array, mx.array], mx.array] | None = None,
        group: Any = None,
    ) -> None:
        super().__init__()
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
    ) -> "AsymSwitchGLU":
        total_experts = int(switch_mlp.gate_proj.weight.shape[0])
        if not (0 <= expert_start < expert_end <= total_experts):
            raise ValueError(
                f"Invalid expert range [{expert_start}, {expert_end}) for total_experts={total_experts}"
            )
        return cls(
            gate_proj=_AsymSwitchLinearShard.from_switch_linear(
                switch_mlp.gate_proj, expert_start, expert_end
            ),
            up_proj=_AsymSwitchLinearShard.from_switch_linear(
                switch_mlp.up_proj, expert_start, expert_end
            ),
            down_proj=_AsymSwitchLinearShard.from_switch_linear(
                switch_mlp.down_proj, expert_start, expert_end
            ),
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
        # Match mlx_lm.models.switch_layers.SwitchGLU input convention:
        #   x: [..., D], indices: [..., K] -> output: [..., K, D] (or [..., D] when scores given).
        x_exp = mx.expand_dims(x, (-2, -3))
        local_mask = (indices >= self.expert_start) & (indices < self.expert_end)
        local_idx = mx.where(local_mask, indices - self.expert_start, mx.zeros_like(indices))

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
) -> AsymmetricTPPlan:
    """Shard `model` in-place using bandwidth-proportional `Asym-TP` + asymmetric `EP`."""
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
        _asym_shard_attention(ly.self_attn, plan, rank, group=group)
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
    return plan
