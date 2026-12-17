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

from typing import Any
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
