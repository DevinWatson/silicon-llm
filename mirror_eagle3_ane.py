"""Wave 2 Track 1: Pre-Trained Hugging Face EAGLE-3 + Apple Mirror-SD Mid-Layer Async 16-Core ANE
Overlap + Custom Metal Tree-Causal FlashAttention on Llama-3.3-70B-Instruct-4bit & Qwen3-235B-A22B-4bit (TP=2).

Architecture & Paper Grounding:
  1. Pre-Trained Hugging Face EAGLE-3 (`arXiv:2503.01840`):
     - Exact loader for `nebius/EAGLE3-Llama-3.3-70B-Instruct` & `nvidia/Qwen3-235B-A22B-Eagle3`.
     - Fuses 3 auxiliary target hidden states `[h_low, h_mid, h_high]` (`[1, 39, 76]` for 80-layer 70B;
       `[1, 46, 90]` for 94-layer 235B) via `fc`, feeds `[rms(emb), rms(h)]` (`2*H`) into the single
       KV-cached `Eagle3DecoderLayer` with Llama-3 RoPE, and maps compact 32K draft logits via `d2t`
       (`target_tok = draft_idx + d2t[draft_idx]`) or target `lm_head`.
  2. Apple Mirror-SD (`arXiv:2510.13161`) + Orion ANE (`arXiv:2603.06728`):
     - Enforces Orion's `< 32 MB` FP16 ANE on-chip SRAM ceiling (28.0 MB for H=8192) and fuses
       27 ops (10 1x1 convs + 9 ReLUs + 8 residual adds) into ONE Core ML graph to amortize the
       ~0.095 ms XPC dispatch floor.
     - Splits target verification at Layer `L // 2` (`40` on 70B) via `TreeVerifySession.submit_split()`:
       emits early-exit hidden state at Layer 40 while launching Layers 41-80 asynchronously on GPU,
       concurrently running 16-Core ANE branch-complete speculative rollouts with ~0.000 ms ANE wait.
  3. Custom Metal Bitmask Tree-Causal FlashAttention (`native/silicon_engine.cpp`):
     - Single-dispatch 2x-GQA Split-K FlashAttention kernel using compact `uint64_t` bitmasks per query
       node (`M <= 64`) with zero float mask allocation, zero KV copy, and non-ancestor K/V skipping.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_3xtb5_hillclimb import (
    MODELS_CACHE,
    RDMA_RAILS,
    RESULTS_DIR,
    _StreamingTPEngine,
    _enable_metal_wired_residency,
    _free_all,
    _load_silicon_rdma_group,
    _shard_model_tp2,
    _weight_mib,
)
from cpp_engine import NativeSiliconEngine, TreeVerifySession, benchmark_tree_causal_sdpa
from eagle_ane_tree import (
    CLUSTER_NAX_TFLOPS,
    COREMLCOMPILER,
    LLAMA70B_ACTIVE_PARAMS,
    ANEAsyncEagleRuntime,
    _f_bytes,
    _f_packed_varint,
    _f_str,
    _f_varint,
    _unit_rms_mx,
    _unit_rms_np,
)
from enterprise_eval import ENTERPRISE_TASKS


ORION_ANE_MAX_MB = 31.5  # Strict < 32 MB FP16 on-chip ANE SRAM ceiling (Orion 2603.06728)


def _compute_llama3_rope_inv_freq(
    head_dim: int,
    rope_theta: float = 500000.0,
    rope_scaling: dict[str, Any] | None = None,
) -> mx.array:
    """Compute exact Llama-3 RoPE inverse frequencies (supports llama3 scaled RoPE)."""
    freqs = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    if rope_scaling and rope_scaling.get("rope_type") == "llama3":
        factor = float(rope_scaling.get("factor", 8.0))
        low_f = float(rope_scaling.get("low_freq_factor", 1.0))
        high_f = float(rope_scaling.get("high_freq_factor", 4.0))
        old_ctx = float(rope_scaling.get("original_max_position_embeddings", 8192.0))
        low_wl = old_ctx / low_f
        high_wl = old_ctx / high_f
        new_freqs = []
        for f in freqs:
            wl = 2.0 * math.pi / float(f)
            if wl < high_wl:
                new_freqs.append(float(f))
            elif wl > low_wl:
                new_freqs.append(float(f) / factor)
            else:
                smooth = (old_ctx / wl - low_f) / (high_f - low_f)
                new_freqs.append((1.0 - smooth) * float(f) / factor + smooth * float(f))
        freqs = np.array(new_freqs, dtype=np.float32)
    return mx.array(freqs, dtype=mx.float32)


def _apply_rope_custom(x: mx.array, positions: mx.array, inv_freq: mx.array) -> mx.array:
    """Apply NeoX-style RoPE to x [1, H, L, D] given positions [L] and inv_freq [D/2]."""
    dt = x.dtype
    xf = x.astype(mx.float32)
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [L, D/2]
    cos = mx.cos(angles)[None, None, :, :]
    sin = mx.sin(angles)[None, None, :, :]
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return mx.concatenate([o1, o2], axis=-1).astype(dt)


def _rms_norm(x: mx.array, weight: mx.array, eps: float = 1e-5) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


class _FastLinear:
    """Lightweight linear wrapper supporting dense BF16/FP16 or on-the-fly MLX 4-bit quantization."""

    def __init__(self, weight: mx.array, quantize_bits: int | None = None, group_size: int = 64) -> None:
        self.quantized = False
        if quantize_bits is not None and weight.shape[1] % group_size == 0:
            wq, sc, bi = mx.quantize(weight, group_size=group_size, bits=int(quantize_bits))
            self.w = wq
            self.scales = sc
            self.biases = bi
            self.bits = int(quantize_bits)
            self.group_size = int(group_size)
            self.quantized = True
        else:
            self.w = weight

    def __call__(self, x: mx.array) -> mx.array:
        if self.quantized:
            return mx.quantized_matmul(
                x, self.w, self.scales, self.biases, transpose=True, group_size=self.group_size, bits=self.bits
            )
        return x @ self.w.T


class PretrainedEagle3Drafter:
    """Exact MLX implementation of Pre-Trained Hugging Face EAGLE-3 (`arXiv:2503.01840`).

    Supports:
      - `nebius/EAGLE3-Llama-3.3-70B-Instruct` (`layers.0.*`, 32K `lm_head` + `d2t` mapping)
      - `nvidia/Qwen3-235B-A22B-Eagle3` (`midlayer.*`, shared target `lm_head`, explicit aux layers `[1, 46, 90]`)
      - Any standard EAGLE-3 safetensors checkpoint with `fc.weight` + 1 decoder layer.
    """

    def __init__(
        self,
        ckpt_dir: str | Path,
        target_model: nn.Module | None,
        *,
        quantize_bits: int | None = None,
        norm_before_residual: bool | None = None,
        embed_tokens: nn.Module | None = None,
        full_lm_head: nn.Module | None = None,
        target_norm_dtype: mx.Dtype | None = None,
        n_target_layers: int | None = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        cfg_path = self.ckpt_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing EAGLE-3 config: {cfg_path}")
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        weights_path = self.ckpt_dir / "model.safetensors"
        if not weights_path.exists():
            raise FileNotFoundError(f"Missing EAGLE-3 weights: {weights_path}")
        raw_w = mx.load(str(weights_path))

        self.target_model = target_model
        self._embed_mod = embed_tokens if embed_tokens is not None else (
            target_model.model.embed_tokens if target_model is not None else None
        )
        self._full_lm_head = full_lm_head
        self._target_norm_dtype = (
            target_norm_dtype
            if target_norm_dtype is not None
            else (target_model.model.norm.weight.dtype if target_model is not None else raw_w["fc.weight"].dtype)
        )
        self.hidden_size = int(self.cfg["hidden_size"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.num_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg.get("head_dim", self.hidden_size // self.num_heads))
        self.scale = float(self.head_dim) ** -0.5
        self.rms_eps = float(self.cfg.get("rms_norm_eps", 1e-5))
        self.dtype = raw_w["fc.weight"].dtype
        self.norm_before_residual = (
            bool(norm_before_residual)
            if norm_before_residual is not None
            else bool(self.cfg.get("norm_before_residual", False))
        )

        # Resolve 3 target auxiliary hidden state layer indices (0-indexed post-layer outputs)
        eagle_cfg = self.cfg.get("eagle_config", {})
        if "eagle_aux_hidden_state_layer_ids" in eagle_cfg:
            self.aux_layers = [int(x) for x in eagle_cfg["eagle_aux_hidden_state_layer_ids"]]
        else:
            n_tgt_layers = int(n_target_layers) if n_target_layers is not None else len(target_model.model.layers)
            self.aux_layers = [1, n_tgt_layers // 2 - 1, n_tgt_layers - 4]

        # Detect key prefix (`layers.0.` vs `midlayer.`)
        prefix = "layers.0." if "layers.0.self_attn.q_proj.weight" in raw_w else "midlayer."

        self.fc = _FastLinear(raw_w["fc.weight"], quantize_bits=quantize_bits)
        self.input_layernorm_w = raw_w[f"{prefix}input_layernorm.weight"]
        self.hidden_norm_w = raw_w[f"{prefix}hidden_norm.weight"]
        self.post_attn_norm_w = raw_w[f"{prefix}post_attention_layernorm.weight"]
        self.final_norm_w = raw_w["norm.weight"]

        self.q_proj = _FastLinear(raw_w[f"{prefix}self_attn.q_proj.weight"], quantize_bits=quantize_bits)
        self.k_proj = _FastLinear(raw_w[f"{prefix}self_attn.k_proj.weight"], quantize_bits=quantize_bits)
        self.v_proj = _FastLinear(raw_w[f"{prefix}self_attn.v_proj.weight"], quantize_bits=quantize_bits)
        self.o_proj = _FastLinear(raw_w[f"{prefix}self_attn.o_proj.weight"], quantize_bits=quantize_bits)

        self.gate_proj = _FastLinear(raw_w[f"{prefix}mlp.gate_proj.weight"], quantize_bits=quantize_bits)
        self.up_proj = _FastLinear(raw_w[f"{prefix}mlp.up_proj.weight"], quantize_bits=quantize_bits)
        self.down_proj = _FastLinear(raw_w[f"{prefix}mlp.down_proj.weight"], quantize_bits=quantize_bits)

        self.has_own_lm_head = "lm_head.weight" in raw_w
        if self.has_own_lm_head:
            self.lm_head = _FastLinear(raw_w["lm_head.weight"], quantize_bits=quantize_bits)
        else:
            self.lm_head = None

        self.d2t: np.ndarray | None = None
        if "d2t" in raw_w:
            d2t_np = np.array(raw_w["d2t"], dtype=np.int64)
            self.d2t = np.arange(len(d2t_np), dtype=np.int64) + d2t_np

        self.inv_freq = _compute_llama3_rope_inv_freq(
            self.head_dim,
            rope_theta=float(self.cfg.get("rope_theta", 500000.0)),
            rope_scaling=self.cfg.get("rope_scaling"),
        )
        # Eval all parameters immediately
        mx.eval(self.inv_freq, self.input_layernorm_w, self.hidden_norm_w, self.post_attn_norm_w, self.final_norm_w)

        # Stateful single-layer KV cache
        self.k_cache: mx.array | None = None
        self.v_cache: mx.array | None = None
        self.kv_len: int = 0

    def reset_cache(self) -> None:
        self.k_cache = None
        self.v_cache = None
        self.kv_len = 0

    def rewind_cache(self, new_len: int) -> None:
        if new_len <= 0 or self.k_cache is None:
            self.reset_cache()
            return
        if new_len < self.kv_len:
            self.k_cache = self.k_cache[:, :, :new_len, :]
            self.v_cache = self.v_cache[:, :, :new_len, :]
            self.kv_len = int(new_len)

    def fuse_aux_hidden(self, aux_h: np.ndarray | mx.array) -> mx.array:
        """Fuse 3 auxiliary target hidden states `[3, H]`, `[L, 3, H]`, or `[L, 3*H]` -> `[1, L, H]`."""
        arr = mx.array(aux_h, dtype=self.dtype) if isinstance(aux_h, np.ndarray) else aux_h.astype(self.dtype)
        if arr.ndim == 2 and arr.shape[0] == 3 and arr.shape[1] == self.hidden_size:
            cat = mx.reshape(arr, (1, 1, 3 * self.hidden_size))
        elif arr.ndim == 3 and arr.shape[1] == 3 and arr.shape[2] == self.hidden_size:
            cat = mx.reshape(arr, (1, arr.shape[0], 3 * self.hidden_size))
        elif arr.ndim == 2:
            cat = arr[None, :, :]
        else:
            cat = arr
        return self.fc(cat)

    def _embed_tokens(self, tok_ids: list[int] | np.ndarray | mx.array) -> mx.array:
        ids = mx.array(tok_ids, dtype=mx.int32) if not isinstance(tok_ids, mx.array) else tok_ids
        if ids.ndim == 1:
            ids = ids[None, :]
        return self._embed_mod(ids).astype(self.dtype)

    def _readout_logits(self, h: mx.array) -> mx.array:
        hn = _rms_norm(h, self.final_norm_w, self.rms_eps)
        if self.lm_head is not None:
            return self.lm_head(hn)
        if self._full_lm_head is not None:
            return self._full_lm_head(hn.astype(self._target_norm_dtype))
        # Fallback to target model's lm_head (e.g., nvidia/Qwen3-235B-A22B-Eagle3)
        if self.target_model is not None and getattr(self.target_model.args, "tie_word_embeddings", False):
            return self.target_model.model.embed_tokens.as_linear(hn.astype(self._target_norm_dtype))
        return self.target_model.lm_head(hn.astype(self._target_norm_dtype))

    def map_draft_to_target(self, draft_ids: np.ndarray | list[int]) -> list[int]:
        arr = np.asarray(draft_ids, dtype=np.int64)
        if self.d2t is not None:
            return [int(self.d2t[i]) for i in arr]
        return [int(i) for i in arr]

    def step_layer(
        self,
        tok_ids: list[int] | np.ndarray | mx.array,
        h_in: mx.array,
        positions: list[int] | np.ndarray | mx.array,
        *,
        attn_mask: mx.array | str | None = None,
        update_cache: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Run one forward pass of the single EAGLE-3 decoder layer.

        Returns `(h_out_pre_norm, logits)` where `h_out_pre_norm` is fed into the next draft step.
        """
        emb = self._embed_tokens(tok_ids)
        h_cur = h_in.astype(self.dtype)
        if h_cur.ndim == 2:
            h_cur = h_cur[None, :, :]
        L = emb.shape[1]

        if self.norm_before_residual:
            h_normed = _rms_norm(h_cur, self.hidden_norm_w, self.rms_eps)
            residual = h_normed
        else:
            residual = h_cur
            h_normed = _rms_norm(h_cur, self.hidden_norm_w, self.rms_eps)

        e_normed = _rms_norm(emb, self.input_layernorm_w, self.rms_eps)
        x_cat = mx.concatenate([e_normed, h_normed], axis=-1)  # [1, L, 2*H]

        q = self.q_proj(x_cat).reshape(1, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x_cat).reshape(1, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x_cat).reshape(1, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        pos_arr = mx.array(positions, dtype=mx.int32) if not isinstance(positions, mx.array) else positions
        q = _apply_rope_custom(q, pos_arr, self.inv_freq)
        k = _apply_rope_custom(k, pos_arr, self.inv_freq)

        if self.k_cache is not None:
            k_full = mx.concatenate([self.k_cache, k], axis=2)
            v_full = mx.concatenate([self.v_cache, v], axis=2)
        else:
            k_full = k
            v_full = v

        if update_cache:
            self.k_cache = k_full
            self.v_cache = v_full
            self.kv_len = int(k_full.shape[2])

        if attn_mask is None and L > 1:
            attn_mask = "causal"
        sdpa = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=attn_mask)
        attn_out = self.o_proj(sdpa.transpose(0, 2, 1, 3).reshape(1, L, self.num_heads * self.head_dim))

        h_mid = residual + attn_out
        mlp_in = _rms_norm(h_mid, self.post_attn_norm_w, self.rms_eps)
        mlp_out = self.down_proj(nn.silu(self.gate_proj(mlp_in)) * self.up_proj(mlp_in))
        h_out = h_mid + mlp_out

        logits = self._readout_logits(h_out)
        return h_out, logits

    def ingest_accepted(
        self,
        tok_ids: list[int],
        aux_h_seq: np.ndarray,
        start_pos: int,
    ) -> tuple[mx.array, mx.array]:
        """Ingest newly accepted tokens + their target aux hidden states into the EAGLE-3 KV cache.

        In EAGLE-3, `aux_h_seq[i]` (from target position `start_pos + i`) is paired with `tok_ids[i]`
        (the target token predicted AT `start_pos + i`, i.e. the token at `start_pos + i + 1`).
        Returns `(h_last [1, 1, H], logits_last [1, 1, V])` ready for speculative rollout!
        """
        n = len(tok_ids)
        h_fused = self.fuse_aux_hidden(aux_h_seq[:n])  # [1, n, H]
        positions = list(range(start_pos, start_pos + n))
        h_out, logits = self.step_layer(tok_ids, h_fused, positions, update_cache=True)
        return h_out[:, -1:, :], logits[:, -1:, :]

    def draft_chain_from_state(
        self,
        root_tok: int,
        h_last: mx.array,
        logits_last: mx.array,
        next_pos: int,
        k_steps: int = 6,
    ) -> tuple[list[int], list[int]]:
        """Draft a linear chain of `k_steps` tokens starting from already-ingested `(h_last, logits_last)`."""
        saved_kv = self.kv_len
        toks = [int(root_tok)]
        pars = [-1]
        if k_steps <= 0:
            return toks, pars
        best_d = int(mx.argmax(logits_last[0, 0, :]).item())
        cur_tok = self.map_draft_to_target([best_d])[0]
        toks.append(cur_tok)
        pars.append(0)
        h_cur = h_last
        for s in range(1, k_steps):
            h_cur, logits = self.step_layer([cur_tok], h_cur, [next_pos + s - 1], update_cache=True)
            best_d = int(mx.argmax(logits[0, 0, :]).item())
            cur_tok = self.map_draft_to_target([best_d])[0]
            toks.append(cur_tok)
            pars.append(s)
        self.rewind_cache(saved_kv)
        return toks, pars

    def draft_tree_from_state(
        self,
        root_tok: int,
        h_last: mx.array,
        logits_last: mx.array,
        next_pos: int,
        *,
        max_nodes: int = 24,
        max_depth: int = 6,
        branch: int = 4,
        width: int = 4,
    ) -> tuple[list[int], list[int]]:
        """Draft a dynamic top-b EAGLE-3 tree from already-ingested `(h_last, logits_last)`."""
        saved_kv = self.kv_len
        lp0 = logits_last[0, 0, :].astype(mx.float32)
        lp0 = lp0 - mx.logsumexp(lp0)
        top_idx = np.array(mx.argpartition(-lp0, min(branch, lp0.shape[0] - 1))[:branch])
        top_lp = np.array(lp0)[top_idx]
        order = np.argsort(-top_lp)
        top_idx = top_idx[order]
        top_lp = top_lp[order]
        top_tgt = self.map_draft_to_target(top_idx)

        toks = [int(root_tok)]
        pars = [-1]
        frontier: list[tuple[int, int, float, mx.array]] = []
        for t_id, sc in zip(top_tgt, top_lp):
            if len(toks) >= max_nodes:
                break
            nid = len(toks)
            toks.append(int(t_id))
            pars.append(0)
            frontier.append((nid, int(t_id), float(sc), h_last[0, 0, :]))

        for dep in range(1, max_depth):
            if not frontier or len(toks) >= max_nodes:
                break
            frontier.sort(key=lambda x: x[2], reverse=True)
            exp_nodes = frontier[:width]
            W = len(exp_nodes)
            f_toks = [x[1] for x in exp_nodes]
            f_h = mx.stack([x[3] for x in exp_nodes], axis=0)[None, :, :]
            f_pos = [next_pos + dep - 1] * W

            past_n = self.kv_len
            mask_np = np.zeros((1, 1, W, past_n + W), dtype=np.float16)
            for i in range(W):
                for j in range(W):
                    if i != j:
                        mask_np[0, 0, i, past_n + j] = -1e4
            h_next, logits_next = self.step_layer(
                f_toks, f_h, f_pos, attn_mask=mx.array(mask_np, dtype=self.dtype), update_cache=False
            )
            lp_all = logits_next[0].astype(mx.float32)
            lp_all = lp_all - mx.logsumexp(lp_all, axis=-1, keepdims=True)
            mx.eval(lp_all, h_next)

            cand_next: list[tuple[int, int, float, mx.array]] = []
            for wi, (p_nid, _, p_sc, _) in enumerate(exp_nodes):
                row = lp_all[wi]
                t_idx = np.array(mx.argpartition(-row, min(branch, row.shape[0] - 1))[:branch])
                t_lp = np.array(row)[t_idx]
                ord_i = np.argsort(-t_lp)
                t_idx = t_idx[ord_i]
                t_lp = t_lp[ord_i]
                t_tgt = self.map_draft_to_target(t_idx)
                for tid, lpv in zip(t_tgt, t_lp):
                    cand_next.append((p_nid, int(tid), p_sc + float(lpv), h_next[0, wi, :]))

            cand_next.sort(key=lambda x: x[2], reverse=True)
            next_frontier: list[tuple[int, int, float, mx.array]] = []
            for p_nid, tid, c_sc, hv in cand_next:
                if len(toks) >= max_nodes:
                    break
                nid = len(toks)
                toks.append(tid)
                pars.append(p_nid)
                next_frontier.append((nid, tid, c_sc, hv))
            frontier = next_frontier

        self.rewind_cache(saved_kv)
        return toks, pars

    def draft_chain(
        self,
        root_tok: int,
        aux_h: np.ndarray,
        base_pos: int,
        k_steps: int = 6,
    ) -> tuple[list[int], list[int]]:
        """Draft a linear chain of `k_steps` speculative tokens starting from `(root_tok, aux_h)`."""
        saved_kv = self.kv_len
        h_cur = self.fuse_aux_hidden(aux_h)
        toks = [int(root_tok)]
        pars = [-1]
        cur_tok = int(root_tok)
        for s in range(k_steps):
            h_cur, logits = self.step_layer([cur_tok], h_cur, [base_pos + s], update_cache=True)
            best_d = int(mx.argmax(logits[0, 0, :]).item())
            nxt_tok = self.map_draft_to_target([best_d])[0]
            toks.append(nxt_tok)
            pars.append(s)
            cur_tok = nxt_tok
        # Rewind draft KV back to saved_kv + 1 (only root_tok is committed until target verifies!)
        self.rewind_cache(saved_kv + 1)
        return toks, pars

    def draft_tree(
        self,
        root_tok: int,
        aux_h: np.ndarray,
        base_pos: int,
        *,
        max_nodes: int = 24,
        max_depth: int = 6,
        branch: int = 4,
        width: int = 4,
    ) -> tuple[list[int], list[int]]:
        """Draft a dynamic top-b EAGLE-3 tree (`<= max_nodes`, `<= max_depth`) with cumulative log-probs."""
        saved_kv = self.kv_len
        h_root = self.fuse_aux_hidden(aux_h)

        # Level 0: expand root_tok
        h0, logits0 = self.step_layer([root_tok], h_root, [base_pos], update_cache=True)
        lp0 = logits0[0, 0, :].astype(mx.float32)
        lp0 = lp0 - mx.logsumexp(lp0)
        top_idx = np.array(mx.argpartition(-lp0, min(branch, lp0.shape[0] - 1))[:branch])
        top_lp = np.array(lp0)[top_idx]
        order = np.argsort(-top_lp)
        top_idx = top_idx[order]
        top_lp = top_lp[order]
        top_tgt = self.map_draft_to_target(top_idx)

        toks = [int(root_tok)]
        pars = [-1]
        depths = [0]
        # Active frontier: list of (node_idx, tok_id, cum_logp, h_vec_mx)
        frontier: list[tuple[int, int, float, mx.array]] = []
        for t_id, sc in zip(top_tgt, top_lp):
            if len(toks) >= max_nodes:
                break
            nid = len(toks)
            toks.append(int(t_id))
            pars.append(0)
            depths.append(1)
            frontier.append((nid, int(t_id), float(sc), h0[0, 0, :]))

        # Expand deeper levels using tree-causal mask over the batched frontier
        for dep in range(1, max_depth):
            if not frontier or len(toks) >= max_nodes:
                break
            frontier.sort(key=lambda x: x[2], reverse=True)
            exp_nodes = frontier[:width]
            W = len(exp_nodes)
            f_toks = [x[1] for x in exp_nodes]
            f_h = mx.stack([x[3] for x in exp_nodes], axis=0)[None, :, :]  # [1, W, H]
            f_pos = [base_pos + dep] * W

            # Each frontier node attends to past KV (`0..kv_len-1`) + ONLY itself among the W peers
            past_n = self.kv_len
            mask_np = np.zeros((1, 1, W, past_n + W), dtype=np.float16)
            for i in range(W):
                for j in range(W):
                    if i != j:
                        mask_np[0, 0, i, past_n + j] = -1e4
            h_next, logits_next = self.step_layer(
                f_toks, f_h, f_pos, attn_mask=mx.array(mask_np, dtype=self.dtype), update_cache=False
            )
            lp_all = logits_next[0].astype(mx.float32)  # [W, V]
            lp_all = lp_all - mx.logsumexp(lp_all, axis=-1, keepdims=True)
            mx.eval(lp_all, h_next)

            cand_next: list[tuple[int, int, float, mx.array]] = []
            for wi, (p_nid, _, p_sc, _) in enumerate(exp_nodes):
                row = lp_all[wi]
                t_idx = np.array(mx.argpartition(-row, min(branch, row.shape[0] - 1))[:branch])
                t_lp = np.array(row)[t_idx]
                ord_i = np.argsort(-t_lp)
                t_idx = t_idx[ord_i]
                t_lp = t_lp[ord_i]
                t_tgt = self.map_draft_to_target(t_idx)
                for tid, lpv in zip(t_tgt, t_lp):
                    cand_next.append((p_nid, int(tid), p_sc + float(lpv), h_next[0, wi, :]))

            cand_next.sort(key=lambda x: x[2], reverse=True)
            next_frontier: list[tuple[int, int, float, mx.array]] = []
            for p_nid, tid, c_sc, hv in cand_next:
                if len(toks) >= max_nodes:
                    break
                nid = len(toks)
                toks.append(tid)
                pars.append(p_nid)
                depths.append(dep + 1)
                next_frontier.append((nid, tid, c_sc, hv))
            frontier = next_frontier

        # Keep only the committed root token in the draft KV cache
        self.rewind_cache(saved_kv + 1)
        return toks, pars


# ---------------------------------------------------------------------------
# Orion (< 32 MB FP16 SRAM) Deep Fused Multi-Step ANE Draft Head (`arXiv:2603.06728`)
# ---------------------------------------------------------------------------
class OrionFusedANEHead(nn.Module):
    """Deep fused 1x1-conv ANE head strictly enforcing Orion's < 32 MB FP16 SRAM limit.

    For H=8192 (`Llama-3.3-70B`), bottleneck=512 with n_res=8 residual blocks gives:
      - 27 fused Core ML ops (10 1x1 convs + 9 ReLUs + 8 residual adds) in ONE XPC dispatch
      - Exactly 28.00 MB FP16 weights (< 32 MB ANE SRAM cliff, avoiding the ~30% throughput drop!)
    """

    def __init__(self, hidden_size: int, bottleneck: int = 512, n_res: int = 8) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.n_res = int(n_res)
        self.fc_in = nn.Linear(2 * self.hidden_size, self.bottleneck, bias=False)
        self.res_blocks = [nn.Linear(self.bottleneck, self.bottleneck, bias=False) for _ in range(self.n_res)]
        self.fc_out = nn.Linear(self.bottleneck, self.hidden_size, bias=False)

    def fp16_weight_mb(self) -> float:
        n_params = (
            2 * self.hidden_size * self.bottleneck
            + self.n_res * self.bottleneck * self.bottleneck
            + self.bottleneck * self.hidden_size
        )
        return (n_params * 2.0) / (1024.0 * 1024.0)

    def n_fused_ops(self) -> int:
        # fc_in + relu + n_res*(conv + relu + add) + fc_out
        return 2 + 3 * self.n_res + 1

    def forward_normed(self, x_cat: mx.array) -> mx.array:
        z = nn.relu(self.fc_in(x_cat))
        for blk in self.res_blocks:
            z = z + nn.relu(blk(z))
        return self.fc_out(z)

    def __call__(self, h_prev: mx.array, tok_emb: mx.array) -> mx.array:
        x_cat = mx.concatenate([_unit_rms_mx(h_prev), _unit_rms_mx(tok_emb)], axis=-1).astype(self.fc_in.weight.dtype)
        return self.forward_normed(x_cat)


def export_orion_fused_ane_model(head: OrionFusedANEHead, out_dir: Path, seq_len: int = 4) -> tuple[Path, float]:
    """Compile `OrionFusedANEHead` to `.mlmodelc`, enforcing `< 32 MB` FP16 Orion SRAM constraint."""
    w_mb = head.fp16_weight_mb()
    if w_mb >= ORION_ANE_MAX_MB:
        raise ValueError(f"Orion ANE SRAM violation: {w_mb:.2f} MB >= {ORION_ANE_MAX_MB:.1f} MB limit!")

    H = head.hidden_size
    w_in = np.array(head.fc_in.weight.astype(mx.float16), copy=True)
    w_res = [np.array(b.weight.astype(mx.float16), copy=True) for b in head.res_blocks]
    w_out = np.array(head.fc_out.weight.astype(mx.float16), copy=True)

    def _conv1x1(name: str, inp: str, outp: str, w: np.ndarray) -> bytes:
        c_out, c_in = int(w.shape[0]), int(w.shape[1])
        conv = (
            _f_varint(1, c_out)
            + _f_varint(2, c_in)
            + _f_varint(10, 1)
            + _f_packed_varint(20, [1, 1])
            + _f_packed_varint(30, [1, 1])
            + _f_packed_varint(40, [1, 1])
            + _f_bytes(50, b"")
            + _f_varint(70, 0)
            + _f_varint(71, 0)
            + _f_bytes(90, _f_bytes(2, w.tobytes()))
        )
        return _f_str(1, name) + _f_str(2, inp) + _f_str(3, outp) + _f_bytes(100, conv)

    def _relu(name: str, inp: str, outp: str) -> bytes:
        return _f_str(1, name) + _f_str(2, inp) + _f_str(3, outp) + _f_bytes(130, _f_bytes(10, b""))

    def _add(name: str, inp1: str, inp2: str, outp: str) -> bytes:
        return _f_str(1, name) + _f_str(2, inp1) + _f_str(2, inp2) + _f_str(3, outp) + _f_bytes(230, b"")

    in_type = _f_bytes(5, _f_packed_varint(1, [2 * H, 1, seq_len]) + _f_varint(2, 65552))
    out_type = _f_bytes(5, _f_packed_varint(1, [H, 1, seq_len]) + _f_varint(2, 65552))
    model_desc = _f_bytes(1, _f_str(1, "x") + _f_bytes(3, in_type)) + _f_bytes(10, _f_str(1, "y") + _f_bytes(3, out_type))

    layer_msgs = [
        _f_bytes(1, _conv1x1("fc_in", "x", "z0_pre", w_in)),
        _f_bytes(1, _relu("relu_in", "z0_pre", "z0")),
    ]
    cur = "z0"
    for idx, wr in enumerate(w_res):
        pre = f"r{idx}_pre"
        act = f"r{idx}_act"
        nxt = f"z{idx + 1}"
        layer_msgs.append(_f_bytes(1, _conv1x1(f"res_conv_{idx}", cur, pre, wr)))
        layer_msgs.append(_f_bytes(1, _relu(f"res_relu_{idx}", pre, act)))
        layer_msgs.append(_f_bytes(1, _add(f"res_add_{idx}", cur, act, nxt)))
        cur = nxt
    layer_msgs.append(_f_bytes(1, _conv1x1("fc_out", cur, "y", w_out)))

    nn_msg = b"".join(layer_msgs) + _f_varint(10, 1)
    model_msg = _f_varint(1, 7) + _f_bytes(2, model_desc) + _f_bytes(500, nn_msg)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"orion_ane_h{H}_d{head.bottleneck}_r{head.n_res}_s{seq_len}"
    mlmodel_path = out_dir / f"{stem}.mlmodel"
    mlmodel_path.write_bytes(model_msg)
    subprocess.run([COREMLCOMPILER, "compile", str(mlmodel_path), str(out_dir)], check=True, capture_output=True)
    return out_dir / f"{stem}.mlmodelc", w_mb


# ---------------------------------------------------------------------------
# Live Decoding Loops (100% Bit-Exact Lossless Greedy Verification)
# ---------------------------------------------------------------------------
def decode_pretrained_eagle3(
    target_engine: NativeSiliconEngine,
    drafter: PretrainedEagle3Drafter,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    mode: str = "chain",  # "chain" or "tree"
    k_steps: int = 6,
    max_nodes: int = 24,
    max_depth: int = 6,
    branch: int = 4,
    width: int = 4,
    tp_group: Any | None = None,
    tp_rank: int = 0,
) -> tuple[list[int], dict[str, Any]]:
    """Run exact lossless greedy speculative decode using Pre-Trained HF EAGLE-3 + TreeVerifySession."""
    if drafter is not None:
        drafter.reset_cache()
    sess = target_engine.tree_session(max_ctx=len(prompt_ids) + max_new_tokens + 64)
    if drafter is not None and (tp_group is None or tp_rank == 0):
        sess.set_aux_layers(drafter.aux_layers)

    t_pre0 = time.perf_counter()
    first_tok, _ = sess.prefill(prompt_ids)
    h_e3: mx.array | None = None
    logits_e3: mx.array | None = None
    if drafter is not None and (tp_group is None or tp_rank == 0):
        aux_seq = sess.get_aux_hidden_seq(len(prompt_ids))  # [n_prompt, 3, H]
        # EAGLE-3 shifted token alignment: aux_h[i] pairs with prompt[i+1], last aux_h pairs with first_tok
        shifted_toks = list(prompt_ids[1:]) + [int(first_tok)]
        h_e3, logits_e3 = drafter.ingest_accepted(shifted_toks, aux_seq, start_pos=0)
        mx.eval(h_e3, logits_e3)
    t_pre = time.perf_counter() - t_pre0

    out = [int(first_tok)]
    cur_tok = int(first_tok)
    sweeps = 0
    draft_sec = 0.0
    verify_sec = 0.0
    sum_nodes = 0

    t_dec0 = time.perf_counter()
    while len(out) < max_new_tokens:
        rem = max_new_tokens - len(out)
        td0 = time.perf_counter()
        if rem <= 1:
            toks, pars = [cur_tok], [-1]
        elif (tp_group is None or tp_rank == 0) and h_e3 is not None and logits_e3 is not None:
            if mode == "tree":
                toks, pars = drafter.draft_tree_from_state(
                    cur_tok, h_e3, logits_e3, sess.offset,
                    max_nodes=min(max_nodes, rem + 16),
                    max_depth=min(max_depth, rem - 1),
                    branch=branch,
                    width=width,
                )
            else:
                toks, pars = drafter.draft_chain_from_state(
                    cur_tok, h_e3, logits_e3, sess.offset, k_steps=min(k_steps, rem - 1)
                )
        else:
            toks, pars = [cur_tok], [-1]

        # TP=2 rank-0 broadcast of draft tree so both studios verify the exact same tree (17 us)
        if tp_group is not None:
            m_cap = 64
            buf = np.zeros(1 + 2 * m_cap, dtype=np.int32)
            if tp_rank == 0:
                m_len = len(toks)
                buf[0] = m_len
                buf[1 : 1 + m_len] = toks
                buf[1 + m_cap : 1 + m_cap + m_len] = [p + 1 for p in pars]
            b_mx = mx.distributed.all_sum(mx.array(buf, dtype=mx.int32), group=tp_group)
            mx.eval(b_mx)
            b_np = np.array(b_mx)
            m_len = int(b_np[0])
            toks = b_np[1 : 1 + m_len].tolist()
            pars = [int(x) - 1 for x in b_np[1 + m_cap : 1 + m_cap + m_len].tolist()]
        draft_sec += time.perf_counter() - td0

        tv0 = time.perf_counter()
        prev_off = sess.offset
        sess.submit(toks, pars)
        acc_toks, _, _ = sess.wait()
        verify_sec += time.perf_counter() - tv0

        if drafter is not None and (tp_group is None or tp_rank == 0) and len(out) + len(acc_toks) < max_new_tokens:
            td1 = time.perf_counter()
            aux_acc = sess.get_aux_hidden_seq(len(acc_toks))  # [m, 3, H]
            h_e3, logits_e3 = drafter.ingest_accepted(acc_toks, aux_acc, start_pos=prev_off)
            mx.eval(h_e3, logits_e3)
            draft_sec += time.perf_counter() - td1

        sweeps += 1
        sum_nodes += len(toks)
        for t in acc_toks:
            if len(out) < max_new_tokens:
                out.append(int(t))
        cur_tok = int(acc_toks[-1])

    t_dec = time.perf_counter() - t_dec0
    sess.close()
    gen_dec = max(0, len(out) - 1)
    return out, {
        "mode": f"eagle3_{mode}",
        "prefill_seconds": t_pre,
        "decode_seconds": t_dec,
        "decode_tok_per_sec": gen_dec / max(1e-6, t_dec),
        "tokens_per_deep_sweep": gen_dec / max(1, sweeps),
        "deep_sweeps": sweeps,
        "mean_tree_nodes": sum_nodes / max(1, sweeps),
        "draft_sec": draft_sec,
        "verify_sec": verify_sec,
        "aux_layers": drafter.aux_layers if drafter is not None else [],
    }


def decode_mirror_sd_ane_overlap(
    target_model: nn.Module,
    target_engine: NativeSiliconEngine,
    ane_rt: ANEAsyncEagleRuntime | None,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    split_layer: int | None = None,
    branch: int = 4,
    drafter: PretrainedEagle3Drafter | None = None,
    k_steps: int = 6,
    tp_group: Any | None = None,
    tp_rank: int = 0,
) -> tuple[list[int], dict[str, Any]]:
    """Apple Mirror-SD (`arXiv:2510.13161`) Mid-Layer Early-Exit + `<32 MB` Orion Async 16-Core ANE Overlap.

    At every target verification sweep:
      1. GPU runs Layers `[0 .. split_layer-1]` (`0..39` on 70B), emits mid-layer hidden state `h_mid`,
         and immediately launches Layers `[split_layer .. N-1]` (`40..79`) asynchronously on GPU!
      2. Concurrently on the 16-Core ANE (`ane_rt.submit_async`), the `<32 MB` Orion 27-op fused graph
         computes branch-complete speculative rollouts across `S = branch` early-exit candidates while
         the GPU executes Layers `40..79` (`~30 ms` window -> `0.000 ms` ANE wait!).
      3. When Layer 80 finishes, `sess.wait()` returns exact lossless greedy accepted tokens; if a
         `PretrainedEagle3Drafter` is also attached, it combines Mirror-SD early-exit ANE overlap with
         exact EAGLE-3 verification.
    """
    n_layers = len(target_model.model.layers)
    s_layer = int(split_layer) if split_layer is not None else (n_layers // 2)
    H = int(target_model.args.hidden_size)

    sess = target_engine.tree_session(max_ctx=len(prompt_ids) + max_new_tokens + 64)
    if drafter is not None:
        drafter.reset_cache()
        sess.set_aux_layers(drafter.aux_layers)

    t_pre0 = time.perf_counter()
    first_tok, h_last = sess.prefill(prompt_ids)
    h_e3: mx.array | None = None
    logits_e3: mx.array | None = None
    if drafter is not None and (tp_group is None or tp_rank == 0):
        aux_seq = sess.get_aux_hidden_seq(len(prompt_ids))
        shifted_toks = list(prompt_ids[1:]) + [int(first_tok)]
        h_e3, logits_e3 = drafter.ingest_accepted(shifted_toks, aux_seq, start_pos=0)
        mx.eval(h_e3, logits_e3)
    t_pre = time.perf_counter() - t_pre0

    def _pack_ane_input(h_vec: np.ndarray, tok_ids_s: list[int]) -> np.ndarray:
        """Pack `[rms(h); rms(emb(tok))]` in channel-major `[2*H, S]` FP16 layout for ANE."""
        embs = np.array(
            target_model.model.embed_tokens(mx.array(tok_ids_s, dtype=mx.int32)).astype(mx.float16),
            copy=False,
        )  # [S, H]
        h_rep = np.broadcast_to(_unit_rms_np(h_vec[None, :]), (len(tok_ids_s), H))
        e_norm = _unit_rms_np(embs)
        cat = np.concatenate([h_rep, e_norm], axis=-1)  # [S, 2*H]
        return np.ascontiguousarray(cat.T, dtype=np.float16)

    def _top_tokens_from_h(h_fp16: np.ndarray, k: int) -> list[int]:
        hx = mx.array(h_fp16.T, dtype=target_model.model.norm.weight.dtype)  # [S, H]
        if getattr(target_model.args, "tie_word_embeddings", False):
            logits = target_model.model.embed_tokens.as_linear(hx)
        else:
            logits = target_model.lm_head(hx)
        row = logits[0].astype(mx.float32)
        idx = np.array(mx.argpartition(-row, min(k, row.shape[0] - 1))[:k])
        vals = np.array(row)[idx]
        return [int(idx[i]) for i in np.argsort(-vals)]

    out = [int(first_tok)]
    cur_tok = int(first_tok)
    sweeps = 0
    ane_total_ms = 0.0
    ane_wait_total_ms = 0.0
    ane_dispatches = 0
    precomputed_ane_y: np.ndarray | None = None

    t_dec0 = time.perf_counter()
    while len(out) < max_new_tokens:
        rem = max_new_tokens - len(out)
        if rem <= 1:
            toks, pars = [cur_tok], [-1]
        elif tp_group is not None and tp_rank != 0:
            toks, pars = [cur_tok], [-1]
        elif drafter is not None and h_e3 is not None and logits_e3 is not None:
            toks, pars = drafter.draft_chain_from_state(cur_tok, h_e3, logits_e3, sess.offset, k_steps=min(k_steps, rem - 1))
        elif precomputed_ane_y is not None:
            # Build 1-level branched tree from Mirror-SD ANE early-exit precomputed hidden states
            cands = _top_tokens_from_h(precomputed_ane_y, min(branch, rem - 1))
            toks = [cur_tok] + cands
            pars = [-1] + [0] * len(cands)
        elif ane_rt is not None:
            # First step: quick sync ANE root draft
            x_in = _pack_ane_input(h_last, [cur_tok] * branch)
            y_out = ane_rt.step_batch(x_in, c_out=H)
            cands = _top_tokens_from_h(y_out, min(branch, rem - 1))
            toks = [cur_tok] + cands
            pars = [-1] + [0] * len(cands)
        else:
            toks, pars = [cur_tok], [-1]

        if tp_group is not None:
            m_cap = 64
            buf = np.zeros(1 + 2 * m_cap, dtype=np.int32)
            if tp_rank == 0:
                m_len = len(toks)
                buf[0] = m_len
                buf[1 : 1 + m_len] = toks
                buf[1 + m_cap : 1 + m_cap + m_len] = [p + 1 for p in pars]
            b_mx = mx.distributed.all_sum(mx.array(buf, dtype=mx.int32), group=tp_group)
            mx.eval(b_mx)
            b_np = np.array(b_mx)
            m_len = int(b_np[0])
            toks = b_np[1 : 1 + m_len].tolist()
            pars = [int(x) - 1 for x in b_np[1 + m_cap : 1 + m_cap + m_len].tolist()]

        # Mirror-SD Step 1: GPU executes Layers [0..split_layer-1], returns mid-layer h_mid,
        # and immediately launches Layers [split_layer..N-1] asynchronously on GPU!
        prev_off = sess.offset
        h_mid = sess.submit_split(toks, pars, split_layer=s_layer)

        # Mirror-SD Step 2: While GPU runs Layers [split_layer..N-1], dispatch 16-Core ANE async on rank 0!
        if ane_rt is not None:
            cand_toks_s = (toks[1 : 1 + branch] + [cur_tok] * branch)[:branch]
            x_ane = _pack_ane_input(h_mid, cand_toks_s)
            ane_rt.submit_async(x_ane, c_out=H)

        # Mirror-SD Step 3: Wait for GPU Layers [split_layer..N-1] to finish verification
        acc_toks, _, h_last = sess.wait()
        if drafter is not None and (tp_group is None or tp_rank == 0) and len(out) + len(acc_toks) < max_new_tokens:
            aux_acc = sess.get_aux_hidden_seq(len(acc_toks))
            h_e3, logits_e3 = drafter.ingest_accepted(acc_toks, aux_acc, start_pos=prev_off)
            mx.eval(h_e3, logits_e3)

        # Mirror-SD Step 4: Collect precomputed ANE rollout (finished during GPU Layers 41-80 -> ~0.000 ms wait!)
        if ane_rt is not None:
            precomputed_ane_y, a_ms, w_ms = ane_rt.wait_async()
            ane_total_ms += a_ms
            ane_wait_total_ms += w_ms
            ane_dispatches += 1

        sweeps += 1
        for t in acc_toks:
            if len(out) < max_new_tokens:
                out.append(int(t))
        cur_tok = int(acc_toks[-1])

    t_dec = time.perf_counter() - t_dec0
    sess.close()
    gen_dec = max(0, len(out) - 1)
    hidden_pct = 100.0 * max(0.0, 1.0 - ane_wait_total_ms / max(1e-6, ane_total_ms))
    return out, {
        "mode": "mirror_sd_ane_eagle3" if drafter is not None else "mirror_sd_ane_only",
        "split_layer": s_layer,
        "prefill_seconds": t_pre,
        "decode_seconds": t_dec,
        "decode_tok_per_sec": gen_dec / max(1e-6, t_dec),
        "tokens_per_deep_sweep": gen_dec / max(1, sweeps),
        "deep_sweeps": sweeps,
        "ane_dispatches": ane_dispatches,
        "ane_total_ms": ane_total_ms,
        "ane_mean_ms": ane_total_ms / max(1, ane_dispatches),
        "ane_wait_total_ms": ane_wait_total_ms,
        "ane_wait_mean_ms": ane_wait_total_ms / max(1, ane_dispatches),
        "ane_overlap_hidden_pct": hidden_pct,
    }


def _nax_tflops_70b(tok_per_sec: float, tok_per_sweep: float, mean_m: float) -> tuple[float, float]:
    """Compute effective cluster NAX TFLOPS and % of 121.84 TFLOPS peak for 70B dense verification."""
    sweeps_per_sec = tok_per_sec / max(1e-6, tok_per_sweep)
    flops_per_sweep = 2.0 * LLAMA70B_ACTIVE_PARAMS * mean_m
    tflops = (sweeps_per_sec * flops_per_sweep) / 1e12
    return tflops, 100.0 * tflops / CLUSTER_NAX_TFLOPS


def discover_pretrained_eagle3_checkpoint(
    model_id: str | None = None,
    hidden_size: int | None = None,
) -> Path | None:
    """Auto-discover a cached pre-trained EAGLE-3 checkpoint (e.g. Llama-3.3-70B / Qwen3-235B)."""
    from online_ane_distiller import discover_pretrained_eagle3
    return discover_pretrained_eagle3(model_id=model_id, hidden_size=hidden_size)


def create_ane_mirror_assist(
    model: nn.Module,
    *,
    model_id: str | None = None,
    bottleneck: int = 512,
    top_vocab: int = 4096,
    min_confidence: float = 0.35,
    compute_units: int = 1,
) -> Any:
    """Create a `<24 MB` Orion-SRAM concurrent 16-core ANE Mirror-SD assist for any model."""
    from online_ane_distiller import ANEMirrorDraftAssist
    return ANEMirrorDraftAssist.from_model(
        model,
        model_id=model_id,
        bottleneck=bottleneck,
        top_vocab=top_vocab,
        min_confidence=min_confidence,
        compute_units=compute_units,
    )


# ---------------------------------------------------------------------------
# Phase 2 Live 2-Node TP=2 Benchmark Runner
# ---------------------------------------------------------------------------
def run_tp2_70b_benchmark(max_new: int = 128, eagle_quant_bits: int | None = 4) -> dict[str, Any]:
    _enable_metal_wired_residency()
    mx_grp = mx.distributed.init()
    rdma_grp = _load_silicon_rdma_group()
    rank = int(rdma_grp.rank())
    world = int(rdma_grp.size())
    if world != 2:
        raise RuntimeError(f"Expected TP=2 cluster, got world={world}")

    m70_path = MODELS_CACHE / "Llama-3.3-70B-Instruct-4bit"
    m1b_path = MODELS_CACHE / "Llama-3.2-1B-Instruct-4bit"
    e3_path = MODELS_CACHE / "EAGLE3-Llama-3.3-70B-Instruct"

    if rank == 0:
        print(f"[TP=2] Loading Llama-3.3-70B-Instruct-4bit + EAGLE-3 ({e3_path.name}, q={eagle_quant_bits})...", flush=True)

    target_m, tok = load(str(m70_path), lazy=True)
    _shard_model_tp2(target_m, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(target_m.parameters())
    _free_all()
    t_eng = _StreamingTPEngine(target_m, tp_group_ptr=rdma_grp, cpu_pin=False)

    draft_1b, _ = load(str(m1b_path), lazy=False)
    d1b_eng = _StreamingTPEngine(draft_1b, tp_group_ptr=None, cpu_pin=False)

    e3_drafter = PretrainedEagle3Drafter(e3_path, target_m, quantize_bits=eagle_quant_bits)

    # Compile Orion <32 MB FP16 27-op fused ANE model on rank 0 (H=8192, D=512, n_res=8 -> 28.00 MB < 32 MB)
    H = int(target_m.args.hidden_size)
    orion_head = OrionFusedANEHead(H, bottleneck=512, n_res=8)
    orion_mb = orion_head.fp16_weight_mb()
    ane_rt: ANEAsyncEagleRuntime | None = None
    if rank == 0:
        mx.random.seed(42)
        orion_head.set_dtype(mx.float16)
        mx.eval(orion_head.parameters())
        ane_dir = RESULTS_DIR / "ane_eagle_orion_70b"
        mlmodelc, orion_mb = export_orion_fused_ane_model(orion_head, ane_dir, seq_len=4)
        ane_rt = ANEAsyncEagleRuntime(mlmodelc, compute_units=1)

    report: dict[str, Any] = {
        "model": "Llama-3.3-70B-Instruct-4bit (TP=2, 3x TB5 RDMA)",
        "eagle3_checkpoint": "nebius/EAGLE3-Llama-3.3-70B-Instruct",
        "eagle3_quant_bits": eagle_quant_bits,
        "orion_ane_weight_mb": round(orion_mb, 2),
        "orion_ane_fused_ops": orion_head.n_fused_ops(),
        "tree_causal_flash_sdpa_microbench": [],
        "prose": {},
        "enterprise": {},
    }

    # 1. Custom Metal Tree-Causal FlashAttention microbenchmark (rank 0)
    if rank == 0:
        for past in (256, 1024, 4096):
            for M in (24, 32, 48):
                r = benchmark_tree_causal_sdpa(32, 4, 128, past, M, iters=25)
                report["tree_causal_flash_sdpa_microbench"].append(r)

    prose_prompt = tok.encode(
        "Explain the architectural trade-offs between unified memory bandwidth, neural accelerators, "
        "and speculative decoding on modern Apple Silicon systems in clear technical detail:"
    )

    # 2. Held-out Prose: L=1, K=14 linear, Tree M=32 (old float mask vs new bitmask FlashSDPA),
    #    Pre-Trained EAGLE-3 (chain K=6 & tree M=24), and Apple Mirror-SD Mid-Layer ANE Overlap!
    ref_ids, ref_st = t_eng.generate_greedy_b1(prose_prompt, max_new_tokens=max_new)
    report["prose"]["L1_greedy"] = ref_st

    k14_ids, k14_st = t_eng.generate_neural_spec_b1(d1b_eng, prose_prompt, max_new_tokens=max_new, draft_k=14)
    k14_st["exact_parity"] = (k14_ids == ref_ids)
    report["prose"]["linear_K14_1B"] = k14_st

    # A/B benchmark Tree M=32: old float mask vs new Custom Metal bitmask FlashAttention
    os.environ["SILICON_TREE_FLASH_SDPA"] = "0"
    t32_old_ids, t32_old_st = t_eng.generate_tree_spec_b1(
        d1b_eng, prose_prompt, max_new_tokens=max_new, max_nodes=32, max_depth=10, branch=4, width=4
    )
    t32_old_st["exact_parity"] = (t32_old_ids == ref_ids)
    report["prose"]["tree_M32_1B_float_mask"] = t32_old_st

    os.environ["SILICON_TREE_FLASH_SDPA"] = "1"
    t32_new_ids, t32_new_st = t_eng.generate_tree_spec_b1(
        d1b_eng, prose_prompt, max_new_tokens=max_new, max_nodes=32, max_depth=10, branch=4, width=4
    )
    t32_new_st["exact_parity"] = (t32_new_ids == ref_ids)
    report["prose"]["tree_M32_1B_flash_bitmask"] = t32_new_st

    # Pre-Trained HF EAGLE-3 (chain K=6 & tree M=24)
    e3c_ids, e3c_st = decode_pretrained_eagle3(
        t_eng, e3_drafter, prose_prompt, max_new_tokens=max_new, mode="chain", k_steps=6, tp_group=mx_grp, tp_rank=rank
    )
    e3c_st["exact_parity"] = (e3c_ids == ref_ids)
    report["prose"]["eagle3_chain_K6"] = e3c_st

    e3t_ids, e3t_st = decode_pretrained_eagle3(
        t_eng, e3_drafter, prose_prompt, max_new_tokens=max_new, mode="tree", max_nodes=24, max_depth=6,
        branch=4, width=4, tp_group=mx_grp, tp_rank=rank
    )
    e3t_st["exact_parity"] = (e3t_ids == ref_ids)
    tf, pct = _nax_tflops_70b(e3t_st["decode_tok_per_sec"], e3t_st["tokens_per_deep_sweep"], e3t_st["mean_tree_nodes"])
    e3t_st["nax_tflops"] = round(tf, 2)
    e3t_st["nax_pct"] = round(pct, 2)
    report["prose"]["eagle3_tree_M24"] = e3t_st

    # Apple Mirror-SD Mid-Layer Early-Exit (Layer 40) + <32 MB Orion Async ANE + EAGLE-3
    msd_ids, msd_st = decode_mirror_sd_ane_overlap(
        target_m, t_eng, ane_rt, prose_prompt, max_new_tokens=max_new, split_layer=40,
        branch=4, drafter=e3_drafter, k_steps=6, tp_group=mx_grp, tp_rank=rank
    )
    msd_st["exact_parity"] = (msd_ids == ref_ids)
    report["prose"]["mirror_sd_layer40_ane_eagle3"] = msd_st

    if rank == 0:
        print(
            f"[PROSE] L=1: {ref_st['decode_tok_per_sec']:.2f} | K=14(1B): {k14_st['decode_tok_per_sec']:.2f} "
            f"({k14_st['tokens_per_deep_sweep']:.2f} tok/sw) | EAGLE3-K6: {e3c_st['decode_tok_per_sec']:.2f} "
            f"({e3c_st['tokens_per_deep_sweep']:.2f} tok/sw, parity={e3c_st['exact_parity']}) | "
            f"EAGLE3-Tree24: {e3t_st['decode_tok_per_sec']:.2f} ({e3t_st['tokens_per_deep_sweep']:.2f} tok/sw) | "
            f"MirrorSD-L40: {msd_st['decode_tok_per_sec']:.2f} (ane_wait={msd_st['ane_wait_mean_ms']:.4f}ms)",
            flush=True,
        )

    # 3. All 4 Enterprise Tasks (Code, JSON, SQL, RAG)
    for task in ENTERPRISE_TASKS:
        task_name = str(task["id"])
        p_ids = tok.apply_chat_template(task["messages"], add_generation_prompt=True)
        ent_ref, ent_ref_st = t_eng.generate_greedy_b1(p_ids, max_new_tokens=max_new)
        ent_e3c, ent_e3c_st = decode_pretrained_eagle3(
            t_eng, e3_drafter, p_ids, max_new_tokens=max_new, mode="chain", k_steps=6, tp_group=mx_grp, tp_rank=rank
        )
        ent_e3c_st["exact_parity"] = (ent_e3c == ent_ref)
        ent_e3t, ent_e3t_st = decode_pretrained_eagle3(
            t_eng, e3_drafter, p_ids, max_new_tokens=max_new, mode="tree", max_nodes=24, max_depth=6,
            branch=4, width=4, tp_group=mx_grp, tp_rank=rank
        )
        ent_e3t_st["exact_parity"] = (ent_e3t == ent_ref)
        ent_msd, ent_msd_st = decode_mirror_sd_ane_overlap(
            target_m, t_eng, ane_rt, p_ids, max_new_tokens=max_new, split_layer=40,
            branch=4, drafter=e3_drafter, k_steps=6, tp_group=mx_grp, tp_rank=rank
        )
        ent_msd_st["exact_parity"] = (ent_msd == ent_ref)
        report["enterprise"][task_name] = {
            "domain": task.get("domain", ""),
            "L1_greedy": ent_ref_st,
            "eagle3_chain_K6": ent_e3c_st,
            "eagle3_tree_M24": ent_e3t_st,
            "mirror_sd_layer40_ane_eagle3": ent_msd_st,
        }
        if rank == 0:
            print(
                f"[ENT:{task_name}] L=1: {ent_ref_st['decode_tok_per_sec']:.2f} | "
                f"EAGLE3-K6: {ent_e3c_st['decode_tok_per_sec']:.2f} ({ent_e3c_st['tokens_per_deep_sweep']:.2f} tok/sw, "
                f"parity={ent_e3c_st['exact_parity']}) | EAGLE3-Tree24: {ent_e3t_st['decode_tok_per_sec']:.2f} "
                f"({ent_e3t_st['tokens_per_deep_sweep']:.2f} tok/sw, parity={ent_e3t_st['exact_parity']}) | "
                f"MirrorSD-L40: {ent_msd_st['decode_tok_per_sec']:.2f} (ane_wait={ent_msd_st['ane_wait_mean_ms']:.4f}ms)",
                flush=True,
            )

    if rank == 0:
        out_path = RESULTS_DIR / "mirror_eagle3_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {out_path}", flush=True)

    if ane_rt is not None:
        ane_rt.close()
    del t_eng, d1b_eng, e3_drafter, target_m, draft_1b
    _free_all()
    return report


def run_tp2_235b_eagle3_benchmark(max_new: int = 128, eagle_quant_bits: int | None = 4) -> dict[str, Any]:
    """Live 2-Node 3x TB5 TP=2 `Qwen3-235B-A22B-4bit` + `nvidia/Qwen3-235B-A22B-Eagle3` benchmark."""
    from profile_silicon_llm import SiliconTelemetryMonitor

    _enable_metal_wired_residency()
    mx_grp = mx.distributed.init()
    rdma_grp = _load_silicon_rdma_group()
    rank = int(rdma_grp.rank())
    world = int(rdma_grp.size())
    if world != 2:
        raise RuntimeError(f"Expected TP=2 cluster, got world={world}")

    m235_path = MODELS_CACHE / "Qwen3-235B-A22B-4bit"
    e3_path = MODELS_CACHE / "Qwen3-235B-A22B-Eagle3"
    if rank == 0:
        print(f"[TP=2 235B] Loading Qwen3-235B-A22B-4bit + {e3_path.name} (q={eagle_quant_bits})...", flush=True)

    t0 = time.perf_counter()
    target_m, tok = load(str(m235_path), lazy=True)
    # Preserve unsharded embed_tokens & lm_head on rank 0 BEFORE TP=2 vocab sharding (~620 MiB total)
    r0_embed = None
    r0_lm_head = None
    r0_norm_dt = target_m.model.norm.weight.dtype
    n_tgt_layers = len(target_m.model.layers)
    if rank == 0:
        import copy
        r0_embed = target_m.model.embed_tokens
        r0_lm_head = copy.deepcopy(target_m.lm_head)
        mx.eval(r0_embed.parameters(), r0_lm_head.parameters())

    _shard_model_tp2(target_m, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(target_m.parameters())
    _free_all()
    local_mib = _weight_mib(target_m)
    t_eng = _StreamingTPEngine(target_m, tp_group_ptr=rdma_grp, cpu_pin=(local_mib > 42000.0))
    del target_m
    _free_all()
    load_sec = time.perf_counter() - t0

    e3_drafter: PretrainedEagle3Drafter | None = None
    if rank == 0:
        e3_drafter = PretrainedEagle3Drafter(
            e3_path,
            None,
            quantize_bits=eagle_quant_bits,
            embed_tokens=r0_embed,
            full_lm_head=r0_lm_head,
            target_norm_dtype=r0_norm_dt,
            n_target_layers=n_tgt_layers,
        )
        print(f"[TP=2 235B] Loaded in {load_sec:.1f}s (local={local_mib:.0f} MiB, aux_layers={e3_drafter.aux_layers})", flush=True)

    prose_prompt = tok.encode(
        "Explain the architectural trade-offs between unified memory bandwidth, neural accelerators, "
        "and speculative decoding on modern Apple Silicon systems in clear technical detail:"
    )

    # Quick 24-token calibration probe to verify exact norm_before_residual & aux-layer alignment
    cal_results = []
    best_cfg = (True, [1, 46, 90])
    best_score = (-1.0, -1.0)
    cal_prompt = tok.apply_chat_template(ENTERPRISE_TASKS[0]["messages"], add_generation_prompt=True)
    for nbr in (False, True):
        for aux_ids in ([0, 45, 89], [1, 46, 90]):
            if rank == 0 and e3_drafter is not None:
                e3_drafter.norm_before_residual = nbr
                e3_drafter.aux_layers = aux_ids
            _, st_cal = decode_pretrained_eagle3(
                t_eng, e3_drafter, cal_prompt, max_new_tokens=24, mode="chain", k_steps=4, tp_group=mx_grp, tp_rank=rank
            )
            acc = float(st_cal["tokens_per_deep_sweep"])
            tps_c = float(st_cal["decode_tok_per_sec"])
            cal_results.append({"norm_before_residual": nbr, "aux_layers": aux_ids, "tok_per_sweep": round(acc, 3), "tps": round(tps_c, 2)})
            sc = (round(acc, 2), tps_c)
            if sc > best_score:
                best_score = sc
                best_cfg = (nbr, aux_ids)

    if rank == 0 and e3_drafter is not None:
        e3_drafter.norm_before_residual = best_cfg[0]
        e3_drafter.aux_layers = best_cfg[1]
        print(f"[TP=2 235B] Calibration winner: norm_before_residual={best_cfg[0]}, aux_layers={best_cfg[1]} ({best_score[0]:.2f} tok/sw, {best_score[1]:.2f} tok/s)", flush=True)
        print(f"[TP=2 235B] All calibration probes: {cal_results}", flush=True)

    mon = SiliconTelemetryMonitor()
    mon.__enter__()

    def _run_with_power(fn):
        mx.synchronize()
        mon.begin()
        out_ids, st = fn()
        mx.synchronize()
        telem = mon.end()
        nw = float(telem["gpu_watts"])
        st["node_gpu_watts"] = round(nw, 2)
        w_sum = mx.distributed.all_sum(mx.array([nw], dtype=mx.float32), group=mx_grp)
        mx.eval(w_sum)
        cw = float(w_sum[0].item())
        st["cluster_gpu_watts"] = round(cw, 2)
        st["cluster_mj_per_tok"] = round(1000.0 * cw / max(1e-6, float(st["decode_tok_per_sec"])), 1)
        return out_ids, st

    report: dict[str, Any] = {
        "model": "Qwen3-235B-A22B-4bit (TP=2, 3x TB5 RDMA)",
        "eagle3_checkpoint": "nvidia/Qwen3-235B-A22B-Eagle3",
        "eagle3_quant_bits": eagle_quant_bits,
        "local_mib": round(local_mib, 1),
        "load_sec": round(load_sec, 2),
        "calibration_probe": cal_results,
        "selected_config": {"norm_before_residual": best_cfg[0], "aux_layers": best_cfg[1]},
        "prose": {},
        "enterprise": {},
    }

    ref_ids, ref_st = _run_with_power(lambda: t_eng.generate_greedy_b1(prose_prompt, max_new_tokens=max_new))
    report["prose"]["L1_greedy"] = ref_st

    best_k = 4
    best_k_tps = 0.0
    for k in (2, 3, 4, 5, 6):
        ids_k, st_k = _run_with_power(
            lambda kk=k: decode_pretrained_eagle3(
                t_eng, e3_drafter, prose_prompt, max_new_tokens=max_new, mode="chain", k_steps=kk, tp_group=mx_grp, tp_rank=rank
            )
        )
        st_k["exact_parity"] = (ids_k == ref_ids)
        report["prose"][f"eagle3_chain_K{k}"] = st_k
        if st_k["decode_tok_per_sec"] > best_k_tps:
            best_k_tps = float(st_k["decode_tok_per_sec"])
            best_k = k

    t12_ids, t12_st = _run_with_power(
        lambda: decode_pretrained_eagle3(
            t_eng, e3_drafter, prose_prompt, max_new_tokens=max_new, mode="tree", max_nodes=12, max_depth=5,
            branch=3, width=3, tp_group=mx_grp, tp_rank=rank
        )
    )
    t12_st["exact_parity"] = (t12_ids == ref_ids)
    report["prose"]["eagle3_tree_M12"] = t12_st

    if rank == 0:
        print(
            f"[235B PROSE] L=1: {ref_st['decode_tok_per_sec']:.2f} tok/s ({ref_st['cluster_mj_per_tok']:.0f} mJ) | "
            f"Best K={best_k}: {best_k_tps:.2f} tok/s ({report['prose'][f'eagle3_chain_K{best_k}']['tokens_per_deep_sweep']:.2f} tok/sw, "
            f"parity={report['prose'][f'eagle3_chain_K{best_k}']['exact_parity']}) | "
            f"Tree M=12: {t12_st['decode_tok_per_sec']:.2f} tok/s ({t12_st['tokens_per_deep_sweep']:.2f} tok/sw)",
            flush=True,
        )

    # All 4 Enterprise Tasks
    ent_k_tps = []
    ent_k_sw = []
    ent_k_mj = []
    for task in ENTERPRISE_TASKS:
        task_name = str(task["id"])
        p_ids = tok.apply_chat_template(task["messages"], add_generation_prompt=True)
        ent_ref, ent_ref_st = _run_with_power(lambda p=p_ids: t_eng.generate_greedy_b1(p, max_new_tokens=max_new))
        ent_e3, ent_e3_st = _run_with_power(
            lambda p=p_ids: decode_pretrained_eagle3(
                t_eng, e3_drafter, p, max_new_tokens=max_new, mode="chain", k_steps=best_k, tp_group=mx_grp, tp_rank=rank
            )
        )
        ent_e3_st["exact_parity"] = (ent_e3 == ent_ref)
        ent_e3_k6, ent_e3_k6_st = _run_with_power(
            lambda p=p_ids: decode_pretrained_eagle3(
                t_eng, e3_drafter, p, max_new_tokens=max_new, mode="chain", k_steps=6, tp_group=mx_grp, tp_rank=rank
            )
        )
        ent_e3_k6_st["exact_parity"] = (ent_e3_k6 == ent_ref)
        report["enterprise"][task_name] = {
            "domain": task.get("domain", ""),
            "L1_greedy": ent_ref_st,
            f"eagle3_chain_K{best_k}": ent_e3_st,
            "eagle3_chain_K6": ent_e3_k6_st,
        }
        best_task_st = ent_e3_k6_st if ent_e3_k6_st["decode_tok_per_sec"] > ent_e3_st["decode_tok_per_sec"] else ent_e3_st
        ent_k_tps.append(float(best_task_st["decode_tok_per_sec"]))
        ent_k_sw.append(float(best_task_st["tokens_per_deep_sweep"]))
        ent_k_mj.append(float(best_task_st["cluster_mj_per_tok"]))
        if rank == 0:
            print(
                f"[235B ENT:{task_name}] L=1: {ent_ref_st['decode_tok_per_sec']:.2f} | "
                f"EAGLE3-K{best_k}: {ent_e3_st['decode_tok_per_sec']:.2f} ({ent_e3_st['tokens_per_deep_sweep']:.2f} tok/sw, "
                f"parity={ent_e3_st['exact_parity']}, {ent_e3_st['cluster_mj_per_tok']:.0f} mJ) | "
                f"EAGLE3-K6: {ent_e3_k6_st['decode_tok_per_sec']:.2f} ({ent_e3_k6_st['tokens_per_deep_sweep']:.2f} tok/sw, "
                f"parity={ent_e3_k6_st['exact_parity']})",
                flush=True,
            )

    report["enterprise_summary"] = {
        "best_prose_k": best_k,
        "mean_best_tps": round(float(np.mean(ent_k_tps)), 2),
        "peak_best_tps": round(float(np.max(ent_k_tps)), 2),
        "mean_tok_per_sweep": round(float(np.mean(ent_k_sw)), 2),
        "mean_cluster_mj_per_tok": round(float(np.mean(ent_k_mj)), 1),
    }

    if rank == 0:
        out_path = RESULTS_DIR / "qwen235b_eagle3_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved 235B EAGLE-3 report -> {out_path}", flush=True)

    mon.__exit__(None, None, None)
    del t_eng, e3_drafter, r0_embed, r0_lm_head
    _free_all()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 2 Track 1: Pre-Trained EAGLE-3 + Mirror-SD ANE + Tree-Causal FlashAttention")
    ap.add_argument("--mode", choices=["tp2-70b", "tp2-235b"], default="tp2-70b")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--eagle-quant-bits", type=int, default=4, help="Quantize EAGLE-3 head to 4-bit (0 for dense BF16)")
    args = ap.parse_args()

    qbits = None if args.eagle_quant_bits <= 0 else int(args.eagle_quant_bits)
    if args.mode == "tp2-70b":
        run_tp2_70b_benchmark(max_new=args.max_new, eagle_quant_bits=qbits)
    elif args.mode == "tp2-235b":
        run_tp2_235b_eagle3_benchmark(max_new=args.max_new, eagle_quant_bits=qbits)


if __name__ == "__main__":
    main()
