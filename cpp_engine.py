"""Zero-Copy Python Binding to Native C++20 + Direct Metal 4 Engine (`libsilicon_engine.dylib`).

Eliminates 100% of Python / GIL / `pybind11` overhead from prefill and autoregressive decoding across:
  - Single-user (`B = 1`) Two-Tier Tree Speculative Decode & `async_eval` Greedy Decode
  - Multi-user (`B = 1..32`) Pure `NAX` Batched Decode (`draft_k = 1`) & Ragged Two-Tier UMA Speculative Decode (`draft_k >= 2`)
  - Arbitrary `config.json` model families (`Qwen2.5-0.5B/1.5B/3B/7B`, `Llama-3.2-1B/3B`, `Mistral`, etc.)
  - Dense BF16/FP16 (`quant_mode=0`), Stock 4-bit (`quant_mode=1`), and Hadamard 2/3-bit GPTQ + O(1) DeltaNet (`quant_mode=2`)
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
from typing import Any
import mlx.core as mx
import mlx.nn as nn
import numpy as np

try:
    from hadamard_metal import (
        FusedRMSNormFWHT,
        HadamardAttention,
        HadamardMoEMLP,
        HadamardQuantizedLinear,
        HadamardSwiGLUMLP,
        extract_qk_norm_info,
        extract_rope_inv_freq,
    )
    from hybrid_deltanet import GatedDeltaNetAttention
    from uma_coexec import get_cached_corpus_engram
except ImportError:
    from silicon_llm.hadamard_metal import (
        FusedRMSNormFWHT,
        HadamardAttention,
        HadamardMoEMLP,
        HadamardQuantizedLinear,
        HadamardSwiGLUMLP,
        extract_qk_norm_info,
        extract_rope_inv_freq,
    )
    from silicon_llm.hybrid_deltanet import GatedDeltaNetAttention
    from silicon_llm.uma_coexec import get_cached_corpus_engram


LIB_ENGINE_PATH = Path(__file__).resolve().parent / "native" / "libsilicon_engine.dylib"
_ENGINE_LIB = None


class _EngineConfigC(ct.Structure):
    _fields_ = [
        ("n_layers", ct.c_int),
        ("hidden_size", ct.c_int),
        ("intermediate_size", ct.c_int),
        ("n_heads", ct.c_int),
        ("n_kv_heads", ct.c_int),
        ("head_dim", ct.c_int),
        ("vocab_size", ct.c_int),
        ("dtype_code", ct.c_int),
        ("quant_mode", ct.c_int),
        ("trunk_bits", ct.c_int),
        ("group_size", ct.c_int),
        ("emb_quantized", ct.c_int),
        ("emb_bits", ct.c_int),
        ("emb_gs", ct.c_int),
        ("lm_quantized", ct.c_int),
        ("lm_bits", ct.c_int),
        ("lm_gs", ct.c_int),
        ("tie_word_embeddings", ct.c_int),
        ("eps_nano", ct.c_int),
        ("rms_eps", ct.c_float),
        ("attn_scale", ct.c_float),
        ("window_size", ct.c_int),
        ("n_sinks", ct.c_int),
        ("tp_rank", ct.c_int),
        ("tp_world_size", ct.c_int),
        ("vocab_offset", ct.c_int),
        ("vocab_local", ct.c_int),
        ("vocab_parallel_lm", ct.c_int),
        ("tp_group_ptr", ct.c_void_p),
    ]


class _RunStatsC(ct.Structure):
    _fields_ = [
        ("prefill_sec", ct.c_double),
        ("decode_sec", ct.c_double),
        ("aggregate_tps", ct.c_double),
        ("per_user_tps", ct.c_double),
        ("tokens_per_sweep", ct.c_double),
        ("active_kv_mib", ct.c_double),
        ("total_generated_tokens", ct.c_int),
        ("deep_sweeps", ct.c_int),
    ]


class _TreeSpecStatsC(ct.Structure):
    _fields_ = [
        ("draft_sec", ct.c_double),
        ("verify_sec", ct.c_double),
        ("mean_tree_nodes", ct.c_double),
        ("mean_tree_depth", ct.c_double),
        ("mean_draft_levels", ct.c_double),
        ("mean_accept_len", ct.c_double),
        ("sweeps", ct.c_int),
        ("max_tree_nodes_seen", ct.c_int),
        ("desync_sweeps", ct.c_int),
        ("branching_sweeps", ct.c_int),
    ]


def _get_engine_lib():
    global _ENGINE_LIB
    if _ENGINE_LIB is None:
        lib = ct.CDLL(str(LIB_ENGINE_PATH))
        lib.silicon_engine_create.argtypes = [ct.POINTER(_EngineConfigC)]
        lib.silicon_engine_create.restype = ct.c_void_p
        lib.silicon_engine_destroy.argtypes = [ct.c_void_p]
        lib.silicon_engine_destroy.restype = None

        lib.silicon_engine_set_globals.argtypes = [
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p, ct.c_int,
        ]
        lib.silicon_engine_set_globals.restype = None

        lib.silicon_engine_set_layer.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
        ]
        lib.silicon_engine_set_layer.restype = None

        lib.silicon_engine_set_layer_qk_norm.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p, ct.c_int,
        ]
        lib.silicon_engine_set_layer_qk_norm.restype = None

        lib.silicon_engine_set_layer_moe.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_void_p, ct.c_int,
            ct.c_void_p,
        ]
        lib.silicon_engine_set_layer_moe.restype = None

        lib.silicon_engine_generate_speculative_b1.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.POINTER(ct.c_int32),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_float,
            ct.POINTER(ct.c_int32),
            ct.POINTER(_RunStatsC),
        ]
        lib.silicon_engine_generate_speculative_b1.restype = ct.c_int

        lib.silicon_engine_generate_multi_user.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.POINTER(ct.c_int32),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_int32),
            ct.POINTER(_RunStatsC),
        ]
        lib.silicon_engine_generate_multi_user.restype = ct.c_int

        lib.silicon_engine_eval_perplexity.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_int32),
            ct.c_int,
            ct.c_int,
            ct.c_int,
        ]
        lib.silicon_engine_eval_perplexity.restype = ct.c_double

        lib.silicon_engine_generate_neural_spec_b1.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.POINTER(ct.c_int32),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_int32),
            ct.POINTER(_RunStatsC),
        ]
        lib.silicon_engine_generate_neural_spec_b1.restype = ct.c_int

        if hasattr(lib, "silicon_engine_generate_tree_spec_b1"):
            lib.silicon_engine_generate_tree_spec_b1.argtypes = [
                ct.c_void_p, ct.c_void_p,
                ct.POINTER(ct.c_int32), ct.c_int, ct.c_int,
                ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_float,
                ct.POINTER(ct.c_int32), ct.POINTER(_RunStatsC), ct.POINTER(_TreeSpecStatsC),
            ]
            lib.silicon_engine_generate_tree_spec_b1.restype = ct.c_int
            lib.silicon_tree_session_create.argtypes = [ct.c_void_p, ct.c_int]
            lib.silicon_tree_session_create.restype = ct.c_void_p
            lib.silicon_tree_session_destroy.argtypes = [ct.c_void_p]
            lib.silicon_tree_session_destroy.restype = None
            lib.silicon_tree_session_offset.argtypes = [ct.c_void_p]
            lib.silicon_tree_session_offset.restype = ct.c_int
            lib.silicon_tree_session_prefill.argtypes = [
                ct.c_void_p, ct.POINTER(ct.c_int32), ct.c_int, ct.POINTER(ct.c_float),
            ]
            lib.silicon_tree_session_prefill.restype = ct.c_int
            lib.silicon_tree_session_verify_submit.argtypes = [
                ct.c_void_p, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int32), ct.c_int,
            ]
            lib.silicon_tree_session_verify_submit.restype = ct.c_int
            lib.silicon_tree_session_verify_wait.argtypes = [
                ct.c_void_p, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int32), ct.POINTER(ct.c_float),
            ]
            lib.silicon_tree_session_verify_wait.restype = ct.c_int
        if hasattr(lib, "silicon_tree_session_set_aux_layers"):
            lib.silicon_tree_session_set_aux_layers.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int32), ct.c_int]
            lib.silicon_tree_session_set_aux_layers.restype = ct.c_int
            lib.silicon_tree_session_get_aux_hidden.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float)]
            lib.silicon_tree_session_get_aux_hidden.restype = ct.c_int
            lib.silicon_tree_session_get_aux_hidden_seq.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_int]
            lib.silicon_tree_session_get_aux_hidden_seq.restype = ct.c_int
            lib.silicon_tree_session_verify_submit_split.argtypes = [
                ct.c_void_p, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int32), ct.c_int, ct.c_int, ct.POINTER(ct.c_float),
            ]
            lib.silicon_tree_session_verify_submit_split.restype = ct.c_int
            lib.silicon_tree_causal_sdpa_bench.argtypes = [
                ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                ct.POINTER(ct.c_float), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
            ]
            lib.silicon_tree_causal_sdpa_bench.restype = ct.c_int
        _ENGINE_LIB = lib
    return _ENGINE_LIB


def optimal_batch_draft_k(
    batch_size: int,
    has_deltanet: bool = False,
    trunk_bits: int = 3,
    prompt_len: int = 64,
    num_experts: int = 0,
) -> int:
    """Select optimal multi-user speculative chain depth `K(B)` accounting for NAX `BM=32` tiles & MoE SLC/DRAM physics."""
    if num_experts >= 64:
        # Empirical M5 Max coupon-collector law:
        # - At >=3 bits (>=2.9 GiB), expert fanout across K>=2 misses SLC and amplifies DRAM reads -> K=1 wins!
        # - At 2 bits (~2.1 GiB), experts reuse M5 Max SLC -> B=1..2 speculation wins (395 -> 477 tok/s)!
        if trunk_bits == 2 and num_experts <= 64 and batch_size <= 2 and prompt_len < 1024:
            return 4 if batch_size == 1 else 2
        return 1
    if batch_size <= 1:
        return 7
    if prompt_len >= 1024 and not has_deltanet and batch_size >= 8:
        # At >=1K context on 28-layer Full-KV models with B>=8, K=1 preserves zero-mask hardware 2-pass Flash-Decoding
        return 1
    if batch_size == 2:
        return 5 if trunk_bits <= 3 else 4
    if batch_size == 4:
        return 4 if trunk_bits <= 3 else 3
    if batch_size == 8:
        return 3 if not has_deltanet else 2
    if batch_size == 16:
        # B=16 * K=2 = 32 rows -> fills 100% of Apple M5 NAX's BM=32 simdgroup_matrix tile!
        return 2 if trunk_bits <= 3 else 1
    return 1


class NativeSiliconEngine:
    """Zero-copy C++20 + Direct Metal 4 inference runner wrapping any MLX / SiliconLLM Transformer."""

    def __init__(
        self,
        model: nn.Module,
        *,
        tp_rank: int | None = None,
        tp_world_size: int | None = None,
        tp_group_ptr: Any | None = None,
        vocab_offset: int | None = None,
        vocab_local: int | None = None,
        vocab_parallel_lm: bool | None = None,
        release_split_weights: bool = False,
    ):
        self._lib = _get_engine_lib()
        self._model = model
        self._pinned: list[mx.array] = []
        self._tp_group_ref = tp_group_ptr
        self._ptr = ct.c_void_p(0)
        self._release_split_weights = bool(release_split_weights)
        self.fused_qkv_layers = 0
        self.fused_gu_layers = 0

        layers = model.model.layers
        n_layers = len(layers)
        l0 = layers[0]
        a0 = l0.self_attn

        n_heads = int(a0.n_heads)
        n_kv_heads = int(a0.n_kv_heads)
        scale = float(a0.scale)
        head_dim = int(getattr(a0, "head_dim", int(round(scale ** -2))))

        norm_dt = model.model.norm.weight.dtype
        if norm_dt == mx.bfloat16:
            dtype_code = 0
        elif norm_dt == mx.float16:
            dtype_code = 1
        else:
            dtype_code = 2

        hidden_size = int(model.model.norm.weight.shape[0])
        m0 = None
        for ly_cand in layers:
            m0 = ly_cand.mlp
            if isinstance(m0, HadamardMoEMLP) or (hasattr(m0, "switch_mlp") and hasattr(m0, "gate")):
                break

        self.num_experts = 0
        self.top_k = 0
        if isinstance(m0, HadamardMoEMLP):
            inter_size = int(m0.inter_dim)
            quant_mode = 2
            trunk_bits = int(m0.bits)
            group_size = int(m0.group_size)
            self.num_experts = int(m0.num_experts)
            self.top_k = int(m0.top_k)
        elif hasattr(m0, "switch_mlp") and hasattr(m0, "gate"):
            gp0 = m0.switch_mlp.gate_proj
            self.num_experts = int(m0.num_experts)
            self.top_k = int(m0.top_k)
            if hasattr(gp0, "scales") and gp0.weight.dtype == mx.uint32:
                inter_size = int(gp0.weight.shape[1])
                quant_mode = 1
                trunk_bits = int(gp0.bits)
                group_size = int(gp0.group_size)
            else:
                inter_size = int(gp0.weight.shape[1])
                quant_mode = 0
                trunk_bits = 16
                group_size = 64
        elif isinstance(m0, HadamardSwiGLUMLP):
            inter_size = int(m0.inter_dim)
            quant_mode = 2
            trunk_bits = int(m0.bits)
            group_size = int(m0.group_size)
        elif getattr(m0, "gate_up_proj", None) is not None:
            gu0 = m0.gate_up_proj
            inter_size = int(getattr(m0, "inter_dim", gu0.weight.shape[0] // 2))
            if isinstance(gu0, nn.QuantizedLinear) or (hasattr(gu0, "scales") and gu0.weight.dtype == mx.uint32):
                quant_mode = 1
                trunk_bits = int(gu0.bits)
                group_size = int(gu0.group_size)
            else:
                quant_mode = 0
                trunk_bits = 16
                group_size = 64
        elif isinstance(m0.gate_proj, nn.QuantizedLinear) or (hasattr(m0.gate_proj, "scales") and m0.gate_proj.weight.dtype == mx.uint32):
            inter_size = int(m0.gate_proj.weight.shape[0])
            quant_mode = 1
            trunk_bits = int(m0.gate_proj.bits)
            group_size = int(m0.gate_proj.group_size)
        else:
            inter_size = int(m0.gate_proj.weight.shape[0])
            quant_mode = 0
            trunk_bits = 16
            group_size = 64

        emb = model.model.embed_tokens
        emb_quant = 1 if isinstance(emb, nn.QuantizedEmbedding) else 0
        emb_bits = int(emb.bits) if emb_quant else 16
        emb_gs = int(emb.group_size) if emb_quant else 64
        vocab_size = int(emb.weight.shape[0])

        tie_emb = 1 if bool(getattr(model.args, "tie_word_embeddings", False)) else 0
        lm_quant = 0
        lm_bits = 16
        lm_gs = 64
        if not tie_emb:
            lm = model.lm_head
            if isinstance(lm, nn.QuantizedLinear) or (hasattr(lm, "scales") and lm.weight.dtype == mx.uint32):
                lm_quant = 1
                lm_bits = int(lm.bits)
                lm_gs = int(lm.group_size)

        rms_eps = float(getattr(model.model.norm, "eps", 1e-6))
        eps_nano = max(1, int(round(rms_eps * 1e9)))

        window_size = 64
        n_sinks = 4
        has_dn = False
        for ly in layers:
            if isinstance(ly.self_attn, GatedDeltaNetAttention):
                window_size = int(ly.self_attn.window_size)
                n_sinks = int(ly.self_attn.n_sinks)
                has_dn = True
                break

        # Resolve Tensor-Parallel configuration (auto-detected from `shard_model_tp` if omitted)
        resolved_tp_rank = int(getattr(model, "_tp_rank", 0)) if tp_rank is None else int(tp_rank)
        resolved_tp_world = int(getattr(model, "_tp_world_size", 1)) if tp_world_size is None else int(tp_world_size)
        resolved_v_off = int(getattr(model, "_tp_vocab_offset", 0)) if vocab_offset is None else int(vocab_offset)
        resolved_v_loc = int(getattr(model, "_tp_vocab_local", vocab_size)) if vocab_local is None else int(vocab_local)
        resolved_v_par = (
            bool(getattr(model, "_tp_vocab_parallel", False))
            if vocab_parallel_lm is None
            else bool(vocab_parallel_lm)
        )
        if resolved_tp_world <= 1:
            resolved_tp_rank = 0
            resolved_tp_world = 1
            resolved_v_off = 0
            resolved_v_loc = vocab_size
            resolved_v_par = False

        raw_group_ptr = ct.c_void_p(0)
        if tp_group_ptr is not None:
            if hasattr(tp_group_ptr, "handle"):
                h = tp_group_ptr.handle
                raw_group_ptr = h if isinstance(h, ct.c_void_p) else ct.c_void_p(int(h or 0))
            elif isinstance(tp_group_ptr, ct.c_void_p):
                raw_group_ptr = tp_group_ptr
            elif isinstance(tp_group_ptr, int):
                raw_group_ptr = ct.c_void_p(tp_group_ptr)

        self.has_deltanet = has_dn
        self.trunk_bits = trunk_bits
        self.quant_mode = quant_mode
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.intermediate_size = inter_size
        self.head_dim = head_dim
        self.tp_rank = resolved_tp_rank
        self.tp_world_size = resolved_tp_world
        self.vocab_parallel_lm = resolved_v_par

        cfg = _EngineConfigC(
            n_layers=n_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            vocab_size=vocab_size,
            dtype_code=dtype_code,
            quant_mode=quant_mode,
            trunk_bits=trunk_bits,
            group_size=group_size,
            emb_quantized=emb_quant,
            emb_bits=emb_bits,
            emb_gs=emb_gs,
            lm_quantized=lm_quant,
            lm_bits=lm_bits,
            lm_gs=lm_gs,
            tie_word_embeddings=tie_emb,
            eps_nano=eps_nano,
            rms_eps=rms_eps,
            attn_scale=scale,
            window_size=window_size,
            n_sinks=n_sinks,
            tp_rank=resolved_tp_rank,
            tp_world_size=resolved_tp_world,
            vocab_offset=resolved_v_off,
            vocab_local=resolved_v_loc,
            vocab_parallel_lm=1 if resolved_v_par else 0,
            tp_group_ptr=raw_group_ptr,
        )
        self._ptr = self._lib.silicon_engine_create(ct.byref(cfg))
        if not self._ptr:
            raise RuntimeError("silicon_engine_create returned null")

        inv_freq = extract_rope_inv_freq(a0.rope, head_dim)
        emb_w_p, emb_r, emb_c = self._pin_2d(emb.weight)
        emb_s_p, _, emb_sc = self._pin_2d(emb.scales) if emb_quant else (ct.c_void_p(0), 0, 0)
        emb_b_p, _, _ = self._pin_2d(emb.biases) if emb_quant else (ct.c_void_p(0), 0, 0)
        fn_p = self._pin_1d(model.model.norm.weight)

        lm_w_p, lm_r, lm_c = ct.c_void_p(0), 0, 0
        lm_s_p, lm_sc = ct.c_void_p(0), 0
        lm_b_p = ct.c_void_p(0)
        if not tie_emb:
            lm = model.lm_head
            lm_w_p, lm_r, lm_c = self._pin_2d(lm.weight)
            if lm_quant:
                lm_s_p, _, lm_sc = self._pin_2d(lm.scales)
                lm_b_p, _, _ = self._pin_2d(lm.biases)

        inv_p = self._pin_1d(inv_freq.astype(mx.float32))
        self._lib.silicon_engine_set_globals(
            self._ptr,
            emb_w_p, emb_r, emb_c,
            emb_s_p, emb_sc,
            emb_b_p,
            fn_p,
            lm_w_p, lm_r, lm_c,
            lm_s_p, lm_sc,
            lm_b_p,
            inv_p, head_dim // 2,
        )

        for idx, ly in enumerate(layers):
            self._register_layer(idx, ly)

    def _pin_raw(self, arr: mx.array) -> ct.c_void_p:
        c_arr = mx.contiguous(arr)
        mx.eval(c_arr)
        self._pinned.append(c_arr)
        u8 = mx.view(c_arr, mx.uint8)
        mv = memoryview(u8)
        return ct.c_void_p(ct.addressof(ct.c_uint8.from_buffer(mv)))

    def _pin_1d(self, arr: mx.array | None) -> ct.c_void_p:
        if arr is None:
            return ct.c_void_p(0)
        return self._pin_raw(arr)

    def _pin_2d(self, arr: mx.array | None, transpose_dense: bool = False) -> tuple[ct.c_void_p, int, int]:
        if arr is None:
            return ct.c_void_p(0), 0, 0
        t_arr = mx.transpose(arr) if transpose_dense else arr
        c_arr = mx.contiguous(t_arr)
        mx.eval(c_arr)
        self._pinned.append(c_arr)
        u8 = mx.view(c_arr, mx.uint8)
        mv = memoryview(u8)
        return ct.c_void_p(ct.addressof(ct.c_uint8.from_buffer(mv))), int(c_arr.shape[0]), int(c_arr.shape[1])

    def _extract_proj(self, proj: Any) -> tuple[ct.c_void_p, int, int, ct.c_void_p, int, ct.c_void_p, ct.c_void_p]:
        is_dense = self.quant_mode == 0
        w_p, wr, wc = self._pin_2d(proj.weight, transpose_dense=is_dense)
        if is_dense:
            s_p, sc, b_p = ct.c_void_p(0), 0, ct.c_void_p(0)
        else:
            s_p, _, sc = self._pin_2d(proj.scales)
            b_p, _, _ = self._pin_2d(proj.biases)
        has_b = getattr(proj, "has_bias", getattr(proj, "bias", None) is not None)
        bias_arr = proj.bias if (has_b and getattr(proj, "bias", None) is not None) else None
        bias_p = self._pin_1d(bias_arr)
        return w_p, wr, wc, s_p, sc, b_p, bias_p

    def _concat_projs(self, projs: list[Any]) -> tuple[ct.c_void_p, int, int, ct.c_void_p, int, ct.c_void_p, ct.c_void_p]:
        is_dense = self.quant_mode == 0
        w_cat = mx.concatenate([p.weight for p in projs], axis=0)
        w_p, wr, wc = self._pin_2d(w_cat, transpose_dense=is_dense)
        if is_dense:
            s_p, sc, b_p = ct.c_void_p(0), 0, ct.c_void_p(0)
        else:
            s_cat = mx.concatenate([p.scales for p in projs], axis=0)
            b_cat = mx.concatenate([p.biases for p in projs], axis=0)
            s_p, _, sc = self._pin_2d(s_cat)
            b_p, _, _ = self._pin_2d(b_cat)

        biases = [getattr(p, "bias", None) for p in projs]
        if all(b is not None for b in biases):
            bias_p = self._pin_1d(mx.concatenate(biases, axis=0))
        else:
            bias_p = ct.c_void_p(0)
        return w_p, wr, wc, s_p, sc, b_p, bias_p

    def _pin_3d(self, arr: mx.array | None, swap_last2: bool = False) -> tuple[ct.c_void_p, int, int, int]:
        if arr is None:
            return ct.c_void_p(0), 0, 0, 0
        t_arr = mx.swapaxes(arr, -1, -2) if swap_last2 else arr
        c_arr = mx.contiguous(t_arr)
        mx.eval(c_arr)
        self._pinned.append(c_arr)
        u8 = mx.view(c_arr, mx.uint8)
        mv = memoryview(u8)
        return (
            ct.c_void_p(ct.addressof(ct.c_uint8.from_buffer(mv))),
            int(c_arr.shape[0]),
            int(c_arr.shape[1]),
            int(c_arr.shape[2]),
        )

    def _register_layer(self, idx: int, ly: nn.Module) -> None:
        attn = ly.self_attn
        mlp = ly.mlp
        is_dn = 1 if isinstance(attn, GatedDeltaNetAttention) else 0
        is_had_moe = isinstance(mlp, HadamardMoEMLP)
        is_stock_moe = (not is_had_moe) and hasattr(mlp, "switch_mlp") and hasattr(mlp, "gate")

        in_norm = ly.input_layernorm
        in_norm_p = self._pin_1d(in_norm.w_signs if isinstance(in_norm, FusedRMSNormFWHT) else in_norm.weight)

        post_norm = ly.post_attention_layernorm
        post_norm_p = self._pin_1d(post_norm.w_signs if isinstance(post_norm, FusedRMSNormFWHT) else post_norm.weight)

        if getattr(attn, "qkv_proj", None) is not None:
            qkv_w_p, qkv_r, qkv_c, qkv_s_p, qkv_sc, qkv_b_p, qkv_bias_p = self._extract_proj(attn.qkv_proj)
            self.fused_qkv_layers += 1
        else:
            qkv_w_p, qkv_r, qkv_c, qkv_s_p, qkv_sc, qkv_b_p, qkv_bias_p = self._concat_projs(
                [attn.q_proj, attn.k_proj, attn.v_proj]
            )
            self.fused_qkv_layers += 1
            if self._release_split_weights:
                for _attr in ("q_proj", "k_proj", "v_proj"):
                    if hasattr(attn, _attr):
                        setattr(attn, _attr, None)

        o_w_p, o_r, o_c, o_s_p, o_sc, o_b_p, o_bias_p = self._extract_proj(attn.o_proj)
        o_in_dim = int(attn.n_heads) * self.head_dim
        o_signs_p = self._pin_1d(attn.o_proj.signs) if isinstance(attn.o_proj, HadamardQuantizedLinear) else ct.c_void_p(0)

        gates_wt_p, total_gates, gates_b_p = ct.c_void_p(0), 0, ct.c_void_p(0)
        if is_dn:
            gates_wt_p, _, total_gates = self._pin_2d(attn.gates_proj.weight, transpose_dense=True)
            gates_b_p = self._pin_1d(attn.gates_proj.bias)

        if is_had_moe or is_stock_moe:
            gu_w_p = gu_s_p = gu_b_p = s_mid_p = dn_w_p = dn_s_p = dn_b_p = ct.c_void_p(0)
            gu_r = gu_c = gu_sc = dn_r = dn_c = dn_sc = 0
        elif isinstance(mlp, HadamardSwiGLUMLP):
            gu_w_p, gu_r, gu_c, gu_s_p, gu_sc, gu_b_p, _ = self._extract_proj(mlp.gate_up_proj)
            s_mid_p = self._pin_1d(mlp.s_mid)
            dn_w_p, dn_r, dn_c, dn_s_p, dn_sc, dn_b_p, _ = self._extract_proj(mlp.down_proj)
            self.fused_gu_layers += 1
        elif getattr(mlp, "gate_up_proj", None) is not None:
            gu_w_p, gu_r, gu_c, gu_s_p, gu_sc, gu_b_p, _ = self._extract_proj(mlp.gate_up_proj)
            s_mid_p = ct.c_void_p(0)
            dn_w_p, dn_r, dn_c, dn_s_p, dn_sc, dn_b_p, _ = self._extract_proj(mlp.down_proj)
            self.fused_gu_layers += 1
        else:
            gu_w_p, gu_r, gu_c, gu_s_p, gu_sc, gu_b_p, _ = self._concat_projs([mlp.gate_proj, mlp.up_proj])
            s_mid_p = ct.c_void_p(0)
            dn_w_p, dn_r, dn_c, dn_s_p, dn_sc, dn_b_p, _ = self._extract_proj(mlp.down_proj)
            self.fused_gu_layers += 1
            if self._release_split_weights:
                for _attr in ("gate_proj", "up_proj"):
                    if hasattr(mlp, _attr):
                        setattr(mlp, _attr, None)

        self._lib.silicon_engine_set_layer(
            self._ptr,
            idx,
            is_dn,
            in_norm_p,
            qkv_w_p, qkv_r, qkv_c,
            qkv_s_p, qkv_sc,
            qkv_b_p,
            qkv_bias_p,
            o_w_p, o_r, o_c,
            o_s_p, o_sc,
            o_b_p,
            o_signs_p, o_in_dim,
            o_bias_p,
            gates_wt_p, total_gates,
            gates_b_p,
            post_norm_p,
            gu_w_p, gu_r, gu_c,
            gu_s_p, gu_sc,
            gu_b_p,
            s_mid_p,
            dn_w_p, dn_r, dn_c,
            dn_s_p, dn_sc,
            dn_b_p,
        )

        # Register optional QK-RMSNorm (per-head Qwen3/Qwen3-MoE or full-vector OLMoE)
        if hasattr(attn, "qk_norm_mode"):
            qk_mode = int(attn.qk_norm_mode)
            qw_arr = attn.q_norm_w
            kw_arr = attn.k_norm_w
            qk_eps_nano = int(attn.qk_eps_nano)
        else:
            qk_mode, qw_arr, kw_arr, qk_eps_nano = extract_qk_norm_info(attn, self.head_dim)
        if qk_mode != 0 and qw_arr is not None and kw_arr is not None:
            qw_p = self._pin_1d(qw_arr)
            kw_p = self._pin_1d(kw_arr)
            self._lib.silicon_engine_set_layer_qk_norm(
                self._ptr, idx, qk_mode, qk_eps_nano, qw_p, int(qw_arr.shape[0]), kw_p, int(kw_arr.shape[0])
            )

        # Register Sparse MoE (`SwitchGLU`) weights if MoE layer
        if is_had_moe:
            rw_p, r_r, r_c = self._pin_2d(mlp.router_w_rot, transpose_dense=True)
            rbias_p = self._pin_1d(mlp.router_bias)
            gu_ew_p, n_exp, gu_d1, gu_d2 = self._pin_3d(mlp.gu_weight)
            gu_es_p, _, _, gu_esc = self._pin_3d(mlp.gu_scales)
            gu_eb_p, _, _, _ = self._pin_3d(mlp.gu_biases)
            sm_p = self._pin_1d(mlp.s_mid)
            dn_ew_p, _, dn_d1, dn_d2 = self._pin_3d(mlp.down_weight)
            dn_es_p, _, _, dn_esc = self._pin_3d(mlp.down_scales)
            dn_eb_p, _, _, _ = self._pin_3d(mlp.down_biases)
            self._lib.silicon_engine_set_layer_moe(
                self._ptr,
                idx,
                n_exp,
                int(mlp.top_k),
                1 if mlp.norm_topk_prob else 0,
                int(mlp.inter_dim),
                0, 16, 64,
                rw_p, r_r, r_c,
                ct.c_void_p(0), 0,
                ct.c_void_p(0),
                rbias_p,
                gu_ew_p, gu_d1, gu_d2,
                gu_es_p, gu_esc,
                gu_eb_p,
                sm_p,
                dn_ew_p, dn_d1, dn_d2,
                dn_es_p, dn_esc,
                dn_eb_p,
            )
        elif is_stock_moe:
            n_exp = int(mlp.num_experts)
            tk = int(mlp.top_k)
            norm_tk = 1 if bool(getattr(mlp, "norm_topk_prob", False)) else 0
            gate_mod = mlp.gate
            if isinstance(gate_mod, nn.QuantizedLinear) or (hasattr(gate_mod, "scales") and gate_mod.weight.dtype == mx.uint32):
                rq = 1
                rbits = int(gate_mod.bits)
                rgs = int(gate_mod.group_size)
                rw_p, r_r, r_c = self._pin_2d(gate_mod.weight, transpose_dense=False)
                rs_p, _, r_sc = self._pin_2d(gate_mod.scales)
                rb_p, _, _ = self._pin_2d(gate_mod.biases)
            else:
                rq = 0
                rbits = 16
                rgs = 64
                rw_p, r_r, r_c = self._pin_2d(gate_mod.weight, transpose_dense=True)
                rs_p, r_sc, rb_p = ct.c_void_p(0), 0, ct.c_void_p(0)
            rbias_p = self._pin_1d(getattr(gate_mod, "bias", None))

            sw = mlp.switch_mlp
            gp, up, dp = sw.gate_proj, sw.up_proj, sw.down_proj
            is_dense = self.quant_mode == 0
            inter_moe = int(gp.weight.shape[1])
            w_gu_cat = mx.concatenate([gp.weight, up.weight], axis=1)
            gu_ew_p, _, gu_d1, gu_d2 = self._pin_3d(w_gu_cat, swap_last2=is_dense)
            del w_gu_cat
            if is_dense:
                gu_es_p, gu_esc, gu_eb_p = ct.c_void_p(0), 0, ct.c_void_p(0)
                dn_ew_p, _, dn_d1, dn_d2 = self._pin_3d(dp.weight, swap_last2=True)
                dn_es_p, dn_esc, dn_eb_p = ct.c_void_p(0), 0, ct.c_void_p(0)
            else:
                s_gu_cat = mx.concatenate([gp.scales, up.scales], axis=1)
                b_gu_cat = mx.concatenate([gp.biases, up.biases], axis=1)
                gu_es_p, _, _, gu_esc = self._pin_3d(s_gu_cat)
                gu_eb_p, _, _, _ = self._pin_3d(b_gu_cat)
                del s_gu_cat, b_gu_cat
                dn_ew_p, _, dn_d1, dn_d2 = self._pin_3d(dp.weight, swap_last2=False)
                dn_es_p, _, _, dn_esc = self._pin_3d(dp.scales)
                dn_eb_p, _, _, _ = self._pin_3d(dp.biases)

            self._lib.silicon_engine_set_layer_moe(
                self._ptr,
                idx,
                n_exp,
                tk,
                norm_tk,
                inter_moe,
                rq, rbits, rgs,
                rw_p, r_r, r_c,
                rs_p, r_sc,
                rb_p,
                rbias_p,
                gu_ew_p, gu_d1, gu_d2,
                gu_es_p, gu_esc,
                gu_eb_p,
                ct.c_void_p(0),
                dn_ew_p, dn_d1, dn_d2,
                dn_es_p, dn_esc,
                dn_eb_p,
            )

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.silicon_engine_destroy(ptr)
            self._ptr = None

    def warm(self, calibration_tokens: np.ndarray | None = None, warm_4k: bool = True, max_batch: int = 1) -> None:
        """Pre-warm C++20 Metal 4 shader specializations (linear + branching tree + 2-pass SDPA) outside timed runs."""
        syn68 = [13 + (i * 7 + (i // 5) * 3) % 29 for i in range(68)]
        _ = self.generate_greedy_b1(syn68, max_new_tokens=6)
        # Non-periodic synthetic sequences exercise both linear and branching tree topologies across L=2..8
        _ = self.generate_speculative_b1(syn68, max_new_tokens=24, calibration_tokens=calibration_tokens)
        syn72 = [101 + ((i * i + 3 * i) % 19) for i in range(72)]
        _ = self.generate_speculative_b1(syn72, max_new_tokens=24, calibration_tokens=calibration_tokens)
        if warm_4k:
            syn1152 = [19 + ((i * 5 + (i // 9)) % 23) for i in range(1152)]
            _ = self.generate_greedy_b1(syn1152, max_new_tokens=4)
            _ = self.generate_speculative_b1(syn1152, max_new_tokens=16, calibration_tokens=calibration_tokens)
        if max_batch > 1:
            for b in (2, 4, 8, 16, 32):
                if b <= max_batch:
                    pb = [[17 + ((i + u * 3) % 13) for i in range(68)] for u in range(b)]
                    _ = self.generate_multi_user(pb, max_new_tokens=4, draft_k=1)
                    kb = optimal_batch_draft_k(b, self.has_deltanet, self.trunk_bits, 68, self.num_experts)
                    if kb > 1:
                        _ = self.generate_multi_user(pb, max_new_tokens=8, draft_k=kb, calibration_tokens=calibration_tokens)
        mx.synchronize()

    @staticmethod
    def _stats_to_dict(st: _RunStatsC) -> dict[str, float]:
        return {
            "prefill_seconds": float(st.prefill_sec),
            "decode_seconds": float(st.decode_sec),
            "decode_tok_per_sec": float(st.aggregate_tps),
            "aggregate_tok_per_sec": float(st.aggregate_tps),
            "per_user_tok_per_sec": float(st.per_user_tps),
            "tokens_per_deep_sweep": float(st.tokens_per_sweep),
            "active_kv_mib": float(st.active_kv_mib),
            "total_generated_tokens": int(st.total_generated_tokens),
            "deep_sweeps": int(st.deep_sweeps),
        }

    def generate_speculative_b1(
        self,
        prompt_ids: list[int] | np.ndarray,
        max_new_tokens: int = 128,
        draft_k: int | None = None,
        max_tree_nodes: int | None = None,
        min_draft_prob: float | None = None,
        calibration_tokens: np.ndarray | None = None,
    ) -> tuple[list[int], dict[str, float]]:
        is_moe = self.num_experts >= 64
        if is_moe and (self.trunk_bits >= 3 or self.num_experts >= 128) and draft_k is None and max_tree_nodes is None:
            # 128-expert / >=3-bit MoEs gain +5..9% from mx::async_eval double-buffered L=1 pipelining vs sync tree probes
            return self.generate_greedy_b1(prompt_ids, max_new_tokens=max_new_tokens)
        dk = (5 if is_moe else 7) if draft_k is None else int(draft_k)
        mn = (6 if is_moe else 8) if max_tree_nodes is None else int(max_tree_nodes)
        mp = (0.11 if is_moe else 0.075) if min_draft_prob is None else float(min_draft_prob)
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        prior = get_cached_corpus_engram(calibration_tokens)
        prior_ptr = prior._ptr if prior is not None else ct.c_void_p(0)
        st = _RunStatsC()
        n = self._lib.silicon_engine_generate_speculative_b1(
            self._ptr,
            prior_ptr,
            p_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            len(p_arr),
            int(max_new_tokens),
            dk,
            mn,
            mp,
            out_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            ct.byref(st),
        )
        if n < 0:
            raise RuntimeError(f"silicon_engine_generate_speculative_b1 failed with {n}")
        return out_arr[:n].tolist(), self._stats_to_dict(st)

    def generate_greedy_b1(
        self,
        prompt_ids: list[int] | np.ndarray,
        max_new_tokens: int = 128,
    ) -> tuple[list[int], dict[str, float]]:
        outs, st = self.generate_multi_user([list(prompt_ids)], max_new_tokens=max_new_tokens, draft_k=1)
        return outs[0], st

    def generate_multi_user(
        self,
        prompts_batch: list[list[int]],
        max_new_tokens: int = 128,
        draft_k: int | None = None,
        calibration_tokens: np.ndarray | None = None,
    ) -> tuple[list[list[int]], dict[str, float]]:
        bsz = len(prompts_batch)
        assert bsz >= 1
        min_p = min(len(p) for p in prompts_batch)
        # Equalize prompt length cleanly if needed (truncate to common length so 0 padding distortion)
        p_mat = np.ascontiguousarray([p[:min_p] for p in prompts_batch], dtype=np.int32)
        out_mat = np.empty((bsz, max_new_tokens), dtype=np.int32)
        k_val = (
            optimal_batch_draft_k(bsz, self.has_deltanet, self.trunk_bits, min_p, self.num_experts)
            if draft_k is None
            else int(draft_k)
        )
        prior = get_cached_corpus_engram(calibration_tokens) if k_val > 1 else None
        prior_ptr = prior._ptr if prior is not None else ct.c_void_p(0)
        st = _RunStatsC()
        rc = self._lib.silicon_engine_generate_multi_user(
            self._ptr,
            prior_ptr,
            p_mat.ctypes.data_as(ct.POINTER(ct.c_int32)),
            bsz,
            min_p,
            int(max_new_tokens),
            k_val,
            out_mat.ctypes.data_as(ct.POINTER(ct.c_int32)),
            ct.byref(st),
        )
        if rc < 0:
            raise RuntimeError(f"silicon_engine_generate_multi_user failed with {rc}")
        d = self._stats_to_dict(st)
        d["batch_size"] = bsz
        d["draft_k"] = k_val
        return [out_mat[b].tolist() for b in range(bsz)], d

    def eval_perplexity(
        self,
        eval_tokens: list[int] | np.ndarray,
        seq_len: int = 256,
        n_chunks: int = 8,
    ) -> float:
        arr = np.ascontiguousarray(eval_tokens, dtype=np.int32)
        ppl = float(
            self._lib.silicon_engine_eval_perplexity(
                self._ptr,
                arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
                len(arr),
                int(seq_len),
                int(n_chunks),
            )
        )
        if ppl < 0.0:
            raise RuntimeError(f"silicon_engine_eval_perplexity failed with {ppl}")
        return ppl

    def generate_neural_spec_b1(
        self,
        draft_engine: "NativeSiliconEngine",
        prompt_ids: list[int] | np.ndarray,
        max_new_tokens: int = 128,
        draft_k: int = 5,
        adaptive_k: bool = True,
    ) -> tuple[list[int], dict[str, float]]:
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        st = _RunStatsC()
        n = self._lib.silicon_engine_generate_neural_spec_b1(
            self._ptr,
            draft_engine._ptr,
            p_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            len(p_arr),
            int(max_new_tokens),
            int(draft_k),
            1 if adaptive_k else 0,
            out_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            ct.byref(st),
        )
        if n < 0:
            raise RuntimeError(f"silicon_engine_generate_neural_spec_b1 failed with {n}")
        d = self._stats_to_dict(st)
        d["draft_k"] = int(draft_k)
        return out_arr[:n].tolist(), d

    def generate_tree_spec_b1(
        self,
        draft_engine: "NativeSiliconEngine",
        prompt_ids: list[int] | np.ndarray,
        max_new_tokens: int = 128,
        max_nodes: int = 32,
        max_depth: int = 12,
        branch: int = 4,
        width: int = 4,
        min_cum_prob: float = 0.0,
    ) -> tuple[list[int], dict[str, float]]:
        """Speculative TREE decode: replicated draft LM builds a dynamic top-`branch` tree (<= `max_nodes`,
        <= `max_depth`, `width` expanded nodes per level); the target verifies all M nodes in ONE sweep with an
        exact tree-causal mask and compacts the winning branch's KV (lossless greedy)."""
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        st = _RunStatsC()
        ts = _TreeSpecStatsC()
        n = self._lib.silicon_engine_generate_tree_spec_b1(
            self._ptr,
            draft_engine._ptr,
            p_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            len(p_arr),
            int(max_new_tokens),
            int(max_nodes),
            int(max_depth),
            int(branch),
            int(width),
            float(min_cum_prob),
            out_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            ct.byref(st),
            ct.byref(ts),
        )
        if n < 0:
            raise RuntimeError(f"silicon_engine_generate_tree_spec_b1 failed with {n}")
        d = self._stats_to_dict(st)
        d.update({
            "max_nodes": int(max_nodes),
            "max_depth": int(max_depth),
            "branch": int(branch),
            "width": int(width),
            "min_cum_prob": float(min_cum_prob),
            "draft_sec": float(ts.draft_sec),
            "verify_sec": float(ts.verify_sec),
            "mean_tree_nodes": float(ts.mean_tree_nodes),
            "mean_tree_depth": float(ts.mean_tree_depth),
            "mean_draft_levels": float(ts.mean_draft_levels),
            "mean_accept_len": float(ts.mean_accept_len),
            "tree_sweeps": int(ts.sweeps),
            "max_tree_nodes_seen": int(ts.max_tree_nodes_seen),
            "desync_sweeps": int(ts.desync_sweeps),
            "branching_sweeps": int(ts.branching_sweeps),
        })
        return out_arr[:n].tolist(), d

    def tree_session(self, max_ctx: int = 4096) -> "TreeVerifySession":
        return TreeVerifySession(self, max_ctx=max_ctx)


class TreeVerifySession:
    """Stateful target-side tree verifier (external drafter, e.g. async 16-Core ANE EAGLE head).

    `submit()` enqueues the Metal verification graph and returns immediately so the caller can overlap
    ANE drafting with GPU verification; `wait()` returns accepted greedy tokens (last = next root token),
    accepted node indices, and the final-normed hidden state (float32 [H]) at the last accepted node.
    """

    def __init__(self, engine: NativeSiliconEngine, max_ctx: int = 4096) -> None:
        self._eng = engine
        self._lib = engine._lib
        self.hidden_size = int(engine._model.model.norm.weight.shape[0])
        self._ptr = self._lib.silicon_tree_session_create(engine._ptr, int(max_ctx))
        if not self._ptr:
            raise RuntimeError("silicon_tree_session_create failed (DeltaNet models unsupported)")
        self._acc_toks = np.zeros(130, dtype=np.int32)
        self._acc_nodes = np.zeros(130, dtype=np.int32)
        self._h = np.zeros(self.hidden_size, dtype=np.float32)
        self._mid_h = np.zeros(self.hidden_size, dtype=np.float32)
        self._aux_layers: list[int] = []
        self._aux_h: np.ndarray | None = None
        self._toks = np.zeros(128, dtype=np.int32)
        self._pars = np.zeros(128, dtype=np.int32)

    def set_aux_layers(self, layers: list[int]) -> None:
        arr = np.ascontiguousarray(layers, dtype=np.int32)
        rc = self._lib.silicon_tree_session_set_aux_layers(
            self._ptr, arr.ctypes.data_as(ct.POINTER(ct.c_int32)), len(arr)
        )
        if rc != 0:
            raise RuntimeError(f"silicon_tree_session_set_aux_layers failed: {rc}")
        self._aux_layers = [int(x) for x in layers]
        self._aux_h = np.zeros((len(self._aux_layers), self.hidden_size), dtype=np.float32)

    def get_aux_hidden(self) -> np.ndarray:
        if not self._aux_layers or self._aux_h is None:
            raise RuntimeError("set_aux_layers() must be called before get_aux_hidden()")
        rc = self._lib.silicon_tree_session_get_aux_hidden(
            self._ptr, self._aux_h.ctypes.data_as(ct.POINTER(ct.c_float))
        )
        if rc != len(self._aux_layers):
            raise RuntimeError(f"silicon_tree_session_get_aux_hidden failed: {rc}")
        return self._aux_h.copy()

    def get_aux_hidden_seq(self, max_tokens: int) -> np.ndarray:
        """Return captured `[n_tok, n_aux, H]` float32 auxiliary hidden states from last prefill or verify."""
        if not self._aux_layers:
            raise RuntimeError("set_aux_layers() must be called before get_aux_hidden_seq()")
        buf = np.zeros((max_tokens, len(self._aux_layers), self.hidden_size), dtype=np.float32)
        n = self._lib.silicon_tree_session_get_aux_hidden_seq(
            self._ptr, buf.ctypes.data_as(ct.POINTER(ct.c_float)), int(max_tokens)
        )
        if n <= 0:
            raise RuntimeError(f"silicon_tree_session_get_aux_hidden_seq failed: {n}")
        return buf[:n]

    @property
    def offset(self) -> int:
        return int(self._lib.silicon_tree_session_offset(self._ptr))

    def prefill(self, ids: list[int] | np.ndarray) -> tuple[int, np.ndarray]:
        arr = np.ascontiguousarray(ids, dtype=np.int32)
        h = np.zeros(self.hidden_size, dtype=np.float32)
        nt = self._lib.silicon_tree_session_prefill(
            self._ptr, arr.ctypes.data_as(ct.POINTER(ct.c_int32)), len(arr), h.ctypes.data_as(ct.POINTER(ct.c_float))
        )
        if nt < 0:
            raise RuntimeError(f"silicon_tree_session_prefill failed: {nt}")
        return int(nt), h

    def submit(self, toks: list[int] | np.ndarray, parents: list[int] | np.ndarray) -> None:
        m = len(toks)
        if m < 1 or m > 128 or len(parents) != m:
            raise ValueError("tree must have 1..128 nodes with matching parents")
        self._toks[:m] = toks
        self._pars[:m] = parents
        rc = self._lib.silicon_tree_session_verify_submit(
            self._ptr,
            self._toks.ctypes.data_as(ct.POINTER(ct.c_int32)),
            self._pars.ctypes.data_as(ct.POINTER(ct.c_int32)),
            m,
        )
        if rc != 0:
            raise RuntimeError(f"silicon_tree_session_verify_submit failed: {rc}")

    def submit_split(self, toks: list[int] | np.ndarray, parents: list[int] | np.ndarray, split_layer: int) -> np.ndarray:
        """Apple Mirror-SD mid-layer early-exit submit: runs Layers [0..split_layer-1], returns root mid-layer
        hidden state (float32 [H]), and asynchronously launches Layers [split_layer..N-1] on GPU."""
        m = len(toks)
        if m < 1 or m > 128 or len(parents) != m:
            raise ValueError("tree must have 1..128 nodes with matching parents")
        self._toks[:m] = toks
        self._pars[:m] = parents
        rc = self._lib.silicon_tree_session_verify_submit_split(
            self._ptr,
            self._toks.ctypes.data_as(ct.POINTER(ct.c_int32)),
            self._pars.ctypes.data_as(ct.POINTER(ct.c_int32)),
            m,
            int(split_layer),
            self._mid_h.ctypes.data_as(ct.POINTER(ct.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"silicon_tree_session_verify_submit_split failed: {rc}")
        return self._mid_h.copy()

    def wait(self) -> tuple[list[int], list[int], np.ndarray]:
        m = self._lib.silicon_tree_session_verify_wait(
            self._ptr,
            self._acc_toks.ctypes.data_as(ct.POINTER(ct.c_int32)),
            self._acc_nodes.ctypes.data_as(ct.POINTER(ct.c_int32)),
            self._h.ctypes.data_as(ct.POINTER(ct.c_float)),
        )
        if m <= 0:
            raise RuntimeError(f"silicon_tree_session_verify_wait failed: {m}")
        return self._acc_toks[:m].tolist(), self._acc_nodes[:m].tolist(), self._h.copy()

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.silicon_tree_session_destroy(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()


def benchmark_tree_causal_sdpa(
    h_q: int = 32,
    h_kv: int = 4,
    head_dim: int = 128,
    past_len: int = 1024,
    M: int = 32,
    iters: int = 30,
) -> dict[str, float]:
    """Run exact parity + latency microbenchmark of custom Metal bitmask Tree-Causal FlashAttention vs MLX float-mask SDPA."""
    lib = _get_engine_lib()
    max_err = ct.c_float(0.0)
    flash_ms = ct.c_double(0.0)
    ref_ms = ct.c_double(0.0)
    rc = lib.silicon_tree_causal_sdpa_bench(
        int(h_q), int(h_kv), int(head_dim), int(past_len), int(M), int(iters),
        ct.byref(max_err), ct.byref(flash_ms), ct.byref(ref_ms),
    )
    if rc != 0:
        raise RuntimeError(f"silicon_tree_causal_sdpa_bench failed: {rc}")
    f_ms = float(flash_ms.value)
    r_ms = float(ref_ms.value)
    return {
        "h_q": int(h_q),
        "h_kv": int(h_kv),
        "head_dim": int(head_dim),
        "past_len": int(past_len),
        "M": int(M),
        "max_abs_err": float(max_err.value),
        "flash_ms": f_ms,
        "ref_ms": r_ms,
        "speedup_x": r_ms / max(1e-6, f_ms),
    }
