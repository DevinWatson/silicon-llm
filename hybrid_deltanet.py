"""Pillar 3 (v3 Hill-Climbed): Fused Metal 4 Simdgroup O(1)-State Gated DeltaNet + Tree Speculation + Prefill Kernel.

Upgrades over v2:
  1. `fused_qkv_rope_split_metal` integration (`emit_q_raw=True`): fuses Q/K/V split, transpose,
     and per-node Tree/Linear RoPE into 1 single Metal dispatch per layer.
  2. Tree-aware `fused_deltanet_step_metal`: verifies arbitrary topological speculative token trees
     (`L = 1..16`, `s = (p < 0) ? state_in : state_steps[parent[u]]`) in ONE barrier-free Metal launch!
  3. `fused_deltanet_prefill_evict_metal`: single-dispatch Metal simdgroup kernel executing exact
     token-by-token sequential Delta-Rule eviction over 4K+ prefill chunks (replacing 504 Python loops!).
  4. Full multi-core C++20 Hadamard-Space GPTQ calibration support inside `fuse_hadamard_qkv`.
"""
from __future__ import annotations

import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
try:
    from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
except ImportError:
    from mlx_lm.layers.attention import scaled_dot_product_attention
    from mlx_lm.models.cache import create_attention_mask

try:
    from hadamard_metal import (
        HadamardQuantizedLinear,
        dequant_linear_weight,
        extract_qk_norm_info,
        extract_rope_inv_freq,
        fused_qkv_rope_split_metal,
        fwht256_metal,
        get_rope_inv_freq,
        linear_in_dim_and_dtype,
        make_rademacher_signs,
    )
except ImportError:
    from silicon_llm.hadamard_metal import (
        HadamardQuantizedLinear,
        dequant_linear_weight,
        extract_qk_norm_info,
        extract_rope_inv_freq,
        fused_qkv_rope_split_metal,
        fwht256_metal,
        get_rope_inv_freq,
        linear_in_dim_and_dtype,
        make_rademacher_signs,
    )

_FUSED_DELTANET_STEP_KERNEL = None
_FUSED_DELTANET_PREFILL_KERNEL = None
_DELTANET_META_CACHE: dict[tuple[int, int, int], mx.array] = {}
_LINEAR_WIN_MASK_CACHE: dict[tuple[int, int, int, int, Any], mx.array] = {}


def _get_cached_linear_win_mask(w_cur: int, l_tok: int, window_size: int, n_sinks: int, dtype) -> mx.array:
    key = (w_cur, l_tok, window_size, n_sinks, dtype)
    m = _LINEAR_WIN_MASK_CACHE.get(key)
    if m is None:
        w_full = w_cur + l_tok
        q_idx = np.arange(w_cur, w_full, dtype=np.int32)[:, None]
        k_idx = np.arange(w_full, dtype=np.int32)[None, :]
        n_slide = window_size - n_sinks
        valid = (k_idx <= q_idx) & ((k_idx < n_sinks) | ((q_idx - k_idx) < n_slide))
        m = mx.array(np.where(valid, 0.0, -1e4).astype(np.float32)).astype(dtype)[None, None, :, :]
        mx.eval(m)
        _LINEAR_WIN_MASK_CACHE[key] = m
    return m


def _get_deltanet_meta(l_tok: int, w_cur: int, w_full: int) -> mx.array:
    key = (l_tok, w_cur, w_full)
    arr = _DELTANET_META_CACHE.get(key)
    if arr is None:
        arr = mx.array([l_tok, w_cur, w_full, 0], dtype=mx.int32)
        mx.eval(arr)
        _DELTANET_META_CACHE[key] = arr
    return arr


def _get_fused_deltanet_step_kernel():
    global _FUSED_DELTANET_STEP_KERNEL
    if _FUSED_DELTANET_STEP_KERNEL is None:
        source = """
            // 1 simdgroup (32 threads) per (b, h_kv, j) column of S_t^T [B, H_KV, D_V=HEAD_DIM, D_K=HEAD_DIM]
            uint tid = thread_position_in_grid.x;
            uint b   = thread_position_in_grid.y;
            uint idx_hj = tid >> 5;
            uint lane = tid & 31u;
            constexpr uint D_U = uint(HEAD_DIM);
            constexpr uint VEC = D_U >> 5;
            if (idx_hj >= uint(H_KV) * D_U) return;

            uint h_kv = idx_hj / D_U;
            uint j = idx_hj % D_U;
            uint k_off_lane = lane * VEC;

            const uint l_tok   = uint(meta[0]);
            const uint w_cur   = uint(meta[1]);
            const uint w_full  = uint(meta[2]);
            const bool is_tree = (meta[3] != 0);

            const uint s_in_off = (b * uint(H_KV) * D_U + idx_hj) * D_U + k_off_lane;
            float s[VEC];
            #pragma unroll
            for (uint c = 0u; c < VEC; ++c) s[c] = state_in[s_in_off + c];

            constexpr uint G_STRIDE = 2u * uint(H_KV) + uint(H_Q);

            for (uint t = 0u; t < l_tok; ++t) {
                uint d_t = t;
                if (is_tree) {
                    int par = meta[4u + t];
                    d_t = uint(meta[4u + l_tok + t]);
                    if (par < 0) {
                        #pragma unroll
                        for (uint c = 0u; c < VEC; ++c) s[c] = state_in[s_in_off + c];
                    } else {
                        uint p_off = (((b * l_tok + uint(par)) * uint(H_KV) + h_kv) * D_U + j) * D_U + k_off_lane;
                        #pragma unroll
                        for (uint c = 0u; c < VEC; ++c) s[c] = state_steps[p_off + c];
                    }
                }

                uint g_base = (b * l_tok + t) * G_STRIDE;

                // 1. Evict oldest NON-SINK key/value from W-token micro-window into S_t
                if (w_cur + d_t >= uint(WIN_SIZE)) {
                    uint ev_idx = uint(N_SINKS) + (w_cur + d_t) - uint(WIN_SIZE);
                    uint kv_row_off = ((b * uint(H_KV) + h_kv) * w_full + ev_idx) * D_U;
                    uint k_off = kv_row_off + k_off_lane;

                    float pk[VEC];
                    float pk_sq = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        float rk = float(full_k[k_off + c]);
                        float pkv = (rk >= 0.0f) ? (rk + 1.0f) : metal::exp(rk);
                        pk[c] = pkv;
                        pk_sq += pkv * pkv;
                    }
                    float inv_nk = metal::rsqrt(simd_sum(pk_sq) + 1e-6f);
                    float dot_ps = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        pk[c] *= inv_nk;
                        dot_ps += pk[c] * s[c];
                    }

                    float alpha = 1.0f / (1.0f + metal::exp(-float(gate_logits[g_base + h_kv])));
                    float beta  = 1.0f / (1.0f + metal::exp(-float(gate_logits[g_base + uint(H_KV) + h_kv])));

                    float pred_v = simd_sum(dot_ps);
                    float v_ev = float(full_v[kv_row_off + j]);
                    float err = beta * (v_ev - pred_v);
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        s[c] = alpha * s[c] + err * pk[c];
                    }
                }

                // Snapshot post-node state S_u^T[b, t, h_kv, j, :] for tree children & O(1) rollback
                uint s_step_off = (((b * l_tok + t) * uint(H_KV) + h_kv) * D_U + j) * D_U + k_off_lane;
                #pragma unroll
                for (uint c = 0u; c < VEC; ++c) {
                    state_steps[s_step_off + c] = s[c];
                }

                // 2. Associative GQA query readout + local window fusion + transpose to [B, L_TOK, H_Q*D_U]
                #pragma unroll
                for (uint r = 0u; r < uint(REP); ++r) {
                    uint hq = h_kv * uint(REP) + r;
                    uint q_row_off = ((b * uint(H_Q) + hq) * l_tok + t) * D_U;
                    uint q_off = q_row_off + k_off_lane;

                    float pq[VEC];
                    float pq_sq = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        float rq = float(q_raw[q_off + c]);
                        float pqv = (rq >= 0.0f) ? (rq + 1.0f) : metal::exp(rq);
                        pq[c] = pqv;
                        pq_sq += pqv * pqv;
                    }
                    float inv_nq = metal::rsqrt(simd_sum(pq_sq) + 1e-6f);
                    float dot_qs = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        dot_qs += (pq[c] * inv_nq) * s[c];
                    }

                    float mem_val = simd_sum(dot_qs);
                    if (lane == 0u) {
                        float mg = 1.0f / (1.0f + metal::exp(-float(gate_logits[g_base + 2u * uint(H_KV) + hq])));
                        float loc_val = float(loc_out[q_row_off + j]);
                        combined_out[((b * l_tok + t) * uint(H_Q) + hq) * D_U + j] = T(loc_val + mg * mem_val);
                    }
                }
            }
        """
        _FUSED_DELTANET_STEP_KERNEL = mx.fast.metal_kernel(
            name="fused_deltanet_step_metal",
            input_names=["state_in", "q_raw", "full_k", "full_v", "gate_logits", "loc_out", "meta"],
            output_names=["combined_out", "state_steps"],
            source=source,
            ensure_row_contiguous=True,
        )
    return _FUSED_DELTANET_STEP_KERNEL


def _get_fused_deltanet_prefill_kernel():
    global _FUSED_DELTANET_PREFILL_KERNEL
    if _FUSED_DELTANET_PREFILL_KERNEL is None:
        source = """
            uint tid = thread_position_in_grid.x;
            uint b   = thread_position_in_grid.y;
            uint idx_hj = tid >> 5;
            uint lane = tid & 31u;
            constexpr uint D_U = uint(HEAD_DIM);
            constexpr uint VEC = D_U >> 5;
            if (idx_hj >= uint(H_KV) * D_U) return;

            uint h_kv = idx_hj / D_U;
            uint j = idx_hj % D_U;
            uint k_off_lane = lane * VEC;

            const uint s_off = (b * uint(H_KV) * D_U + idx_hj) * D_U + k_off_lane;
            float s[VEC];
            #pragma unroll
            for (uint c = 0u; c < VEC; ++c) s[c] = state_in[s_off + c];
            const uint n_ev = uint(n_ev_arr[0]);
            constexpr uint G_STRIDE = 2u * uint(H_KV) + uint(H_Q);

            for (uint t = 0u; t < n_ev; ++t) {
                uint kv_row_off = ((b * uint(H_KV) + h_kv) * n_ev + t) * D_U;
                uint k_off = kv_row_off + k_off_lane;
                float pk[VEC];
                float pk_sq = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < VEC; ++c) {
                    float rk = float(ev_k[k_off + c]);
                    float pkv = (rk >= 0.0f) ? (rk + 1.0f) : metal::exp(rk);
                    pk[c] = pkv;
                    pk_sq += pkv * pkv;
                }
                float inv_nk = metal::rsqrt(simd_sum(pk_sq) + 1e-6f);
                float dot_ps = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < VEC; ++c) {
                    pk[c] *= inv_nk;
                    dot_ps += pk[c] * s[c];
                }

                uint g_base = (b * n_ev + t) * G_STRIDE;
                float alpha = 1.0f / (1.0f + metal::exp(-float(ev_gates[g_base + h_kv])));
                float beta  = 1.0f / (1.0f + metal::exp(-float(ev_gates[g_base + uint(H_KV) + h_kv])));

                float pred_v = simd_sum(dot_ps);
                float v_val = float(ev_v[kv_row_off + j]);
                float err = beta * (v_val - pred_v);
                #pragma unroll
                for (uint c = 0u; c < VEC; ++c) {
                    s[c] = alpha * s[c] + err * pk[c];
                }
            }

            #pragma unroll
            for (uint c = 0u; c < VEC; ++c) {
                state_out[s_off + c] = s[c];
            }
        """
        _FUSED_DELTANET_PREFILL_KERNEL = mx.fast.metal_kernel(
            name="fused_deltanet_prefill_evict_metal",
            input_names=["state_in", "ev_k", "ev_v", "ev_gates", "n_ev_arr"],
            output_names=["state_out"],
            source=source,
            ensure_row_contiguous=True,
        )
    return _FUSED_DELTANET_PREFILL_KERNEL


def fused_deltanet_step_metal(
    state_s_t: mx.array,
    q_raw: mx.array,
    full_k: mx.array,
    full_v: mx.array,
    gate_logits: mx.array,
    loc_out: mx.array,
    w_cur: int,
    window_size: int,
    n_sinks: int = 4,
    tree_meta: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Single-dispatch Metal recurrent GatedDeltaNet step + GQA readout for B=1..32 and HEAD_DIM in {64,128,256}."""
    bsz, h_q, l_tok, head_dim = q_raw.shape
    h_kv = full_k.shape[1]
    w_full = full_k.shape[2]
    rep = h_q // h_kv
    n_sgs = h_kv * head_dim
    meta = tree_meta if tree_meta is not None else _get_deltanet_meta(l_tok, w_cur, w_full)
    step_shape = (l_tok, h_kv, head_dim, head_dim) if bsz == 1 else (bsz, l_tok, h_kv, head_dim, head_dim)

    ker = _get_fused_deltanet_step_kernel()
    combined_out, state_steps = ker(
        inputs=[state_s_t, q_raw, full_k, full_v, gate_logits, loc_out, meta],
        template=[
            ("T", loc_out.dtype),
            ("H_KV", h_kv),
            ("H_Q", h_q),
            ("REP", rep),
            ("HEAD_DIM", head_dim),
            ("WIN_SIZE", window_size),
            ("N_SINKS", n_sinks),
        ],
        grid=(n_sgs * 32, bsz, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(bsz, l_tok, h_q * head_dim), step_shape],
        output_dtypes=[loc_out.dtype, mx.float32],
    )
    return combined_out, state_steps


def fused_deltanet_prefill_evict_metal(
    state_s_t: mx.array,
    ev_k: mx.array,
    ev_v: mx.array,
    ev_gates: mx.array,
    h_q: int,
) -> mx.array:
    """Single-dispatch Metal exact sequential Delta-Rule eviction over B=1..32 and HEAD_DIM in {64,128,256}."""
    bsz, h_kv, n_ev, head_dim = ev_k.shape
    n_sgs = h_kv * head_dim
    n_ev_arr = mx.array([n_ev], dtype=mx.int32)
    ker = _get_fused_deltanet_prefill_kernel()
    return ker(
        inputs=[state_s_t, ev_k, ev_v, ev_gates, n_ev_arr],
        template=[("T", ev_k.dtype), ("H_KV", h_kv), ("H_Q", h_q), ("HEAD_DIM", head_dim)],
        grid=(n_sgs * 32, bsz, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(bsz, h_kv, head_dim, head_dim)],
        output_dtypes=[mx.float32],
    )[0]


def _phi_feature(x: mx.array) -> mx.array:
    pos = nn.elu(x.astype(mx.float32)) + 1.0
    norm = mx.sqrt(mx.sum(pos * pos, axis=-1, keepdims=True) + 1e-6)
    return (pos / norm).astype(x.dtype)


class DeltaNetHybridCache:
    """Constant-memory O(1) cache storing transposed Gated DeltaNet S_t^T + bounded W-token window.

    Supports both linear `.trim(n)` rollback AND direct `.commit_accepted_tree(acc_indices)` for
    branching speculative tree verification.
    """

    def __init__(
        self,
        n_kv_heads: int = 2,
        head_dim: int = 128,
        window_size: int = 64,
        n_sinks: int = 4,
        dtype=mx.bfloat16,
    ):
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.n_sinks = min(n_sinks, window_size // 4)
        self.dtype = dtype
        self.offset: int = 0
        self.state_s_t = mx.zeros((1, n_kv_heads, head_dim, head_dim), dtype=mx.float32)
        # Store pinned attention sinks (`<= n_sinks` tokens, immutable once full!) separately from `slide_k`
        # (`<= window_size - n_sinks` tokens) so sliding-window updates are O(1) zero-copy slice views!
        self.sink_k: mx.array | None = None
        self.sink_v: mx.array | None = None
        self.slide_k: mx.array | None = None
        self.slide_v: mx.array | None = None
        self._undo_batches: list[tuple[int, int, mx.array, mx.array, mx.array, mx.array, int]] = []
        self._pending_tree: tuple | None = None

    @property
    def win_k(self) -> mx.array | None:
        if self.sink_k is None:
            return None
        if self.slide_k is None:
            return self.sink_k
        return mx.concatenate([self.sink_k, self.slide_k], axis=2)

    @property
    def win_v(self) -> mx.array | None:
        if self.sink_v is None:
            return None
        if self.slide_v is None:
            return self.sink_v
        return mx.concatenate([self.sink_v, self.slide_v], axis=2)

    def current_window_len(self) -> int:
        n = 0 if self.sink_k is None else self.sink_k.shape[2]
        if self.slide_k is not None:
            n += self.slide_k.shape[2]
        return n

    def build_full_kv(self, k_new: mx.array, v_new: mx.array) -> tuple[int, mx.array, mx.array]:
        if self.sink_k is None:
            return 0, k_new, v_new
        if self.slide_k is None:
            return self.sink_k.shape[2], mx.concatenate([self.sink_k, k_new], axis=2), mx.concatenate([self.sink_v, v_new], axis=2)
        w_cur = self.sink_k.shape[2] + self.slide_k.shape[2]
        return (
            w_cur,
            mx.concatenate([self.sink_k, self.slide_k, k_new], axis=2),
            mx.concatenate([self.sink_v, self.slide_v, v_new], axis=2),
        )

    def _set_from_combined(self, fk: mx.array, fv: mx.array, end_len: int) -> None:
        if end_len <= 0:
            self.sink_k = self.sink_v = self.slide_k = self.slide_v = None
            return
        if self.n_sinks == 0:
            self.sink_k = fk[:, :, max(0, end_len - self.window_size) : end_len, :]
            self.sink_v = fv[:, :, max(0, end_len - self.window_size) : end_len, :]
            self.slide_k = self.slide_v = None
            return
        if end_len <= self.n_sinks:
            self.sink_k = fk[:, :, :end_len, :]
            self.sink_v = fv[:, :, :end_len, :]
            self.slide_k = self.slide_v = None
            return
        if self.sink_k is None or self.sink_k.shape[2] < self.n_sinks:
            self.sink_k = fk[:, :, : self.n_sinks, :]
            self.sink_v = fv[:, :, : self.n_sinks, :]
        n_slide = self.window_size - self.n_sinks
        sl_st = max(self.n_sinks, end_len - n_slide)
        self.slide_k = fk[:, :, sl_st:end_len, :]
        self.slide_v = fv[:, :, sl_st:end_len, :]

    def nbytes(self) -> int:
        b = self.state_s_t.astype(self.dtype).nbytes
        if self.sink_k is not None:
            b += self.sink_k.nbytes + self.sink_v.nbytes
        if self.slide_k is not None:
            b += self.slide_k.nbytes + self.slide_v.nbytes
        return int(b)

    def record_batch_update(
        self,
        l_tok: int,
        state_steps: mx.array,
        full_k: mx.array,
        full_v: mx.array,
        w_cur: int,
        save_undo: bool = True,
    ) -> None:
        if save_undo:
            self._undo_batches.append((self.offset, l_tok, self.state_s_t, state_steps, full_k, full_v, w_cur))
            if len(self._undo_batches) > 4:
                self._undo_batches.pop(0)

        self.state_s_t = state_steps if l_tok == 1 else state_steps[l_tok - 1 : l_tok]
        self._set_from_combined(full_k, full_v, w_cur + l_tok)
        self.offset += l_tok

    def stage_tree_sweep(
        self,
        state_steps: mx.array,
        k_rope_tree: mx.array,
        v_tree: mx.array,
    ) -> None:
        self._pending_tree = (
            self.offset,
            self.sink_k,
            self.sink_v,
            self.slide_k,
            self.slide_v,
            state_steps,
            k_rope_tree,
            v_tree,
        )

    def commit_accepted_tree(self, acc_indices: list[int]) -> None:
        assert self._pending_tree is not None
        off_0, sk_0, sv_0, slk_0, slv_0, state_steps, kr_tree, vr_tree = self._pending_tree
        self._pending_tree = None

        last_u = acc_indices[-1]
        self.state_s_t = state_steps[last_u : last_u + 1]
        m = len(acc_indices)
        if acc_indices == list(range(m)):
            # Primary path won (contiguous [0..m-1]) -> O(1) zero-copy slice view, ZERO mx.take!
            acc_k = kr_tree[:, :, :m, :]
            acc_v = vr_tree[:, :, :m, :]
        else:
            idx_mx = mx.array(acc_indices, dtype=mx.int32)
            acc_k = mx.take(kr_tree, idx_mx, axis=2)
            acc_v = mx.take(vr_tree, idx_mx, axis=2)

        n_slide = self.window_size - self.n_sinks
        if sk_0 is not None and sk_0.shape[2] == self.n_sinks and self.n_sinks > 0:
            self.sink_k, self.sink_v = sk_0, sv_0
            if slk_0 is None:
                cand_k, cand_v = acc_k, acc_v
            else:
                cand_k = mx.concatenate([slk_0, acc_k], axis=2)
                cand_v = mx.concatenate([slv_0, acc_v], axis=2)
            c_len = cand_k.shape[2]
            st = max(0, c_len - n_slide)
            self.slide_k = cand_k[:, :, st:c_len, :]
            self.slide_v = cand_v[:, :, st:c_len, :]
        else:
            parts_k = [p for p in (sk_0, slk_0, acc_k) if p is not None]
            parts_v = [p for p in (sv_0, slv_0, acc_v) if p is not None]
            fk = mx.concatenate(parts_k, axis=2) if len(parts_k) > 1 else parts_k[0]
            fv = mx.concatenate(parts_v, axis=2) if len(parts_v) > 1 else parts_v[0]
            self._set_from_combined(fk, fv, fk.shape[2])
        self.offset = off_0 + m

    def trim(self, n: int) -> int:
        """Exact O(1) rollback of `n` speculative draft tokens."""
        rem = n
        trimmed = 0
        while rem > 0 and self._undo_batches:
            off_0, l_tok, s_0, s_steps, fk, fv, w_cur = self._undo_batches.pop()
            if rem >= l_tok:
                self.offset = off_0
                self.state_s_t = s_0
                self._set_from_combined(fk, fv, w_cur)
                rem -= l_tok
                trimmed += l_tok
            else:
                keep = l_tok - rem
                end_k = w_cur + keep
                self.offset = off_0 + keep
                self.state_s_t = s_steps[keep - 1 : keep]
                self._set_from_combined(fk, fv, end_k)
                self._undo_batches.append((off_0, keep, s_0, s_steps[:keep], fk[:, :, :end_k, :], fv[:, :, :end_k, :], w_cur))
                trimmed += rem
                rem = 0
        return trimmed


class BatchDeltaNetHybridCache:
    """Multi-user (B=1..32) O(1)-memory Gated DeltaNet cache (`[B, H_KV, 128, 128]` state + `W=64` micro-window).

    Supports both `K=1` synchronous multi-user NAX decode and `K>1` ragged per-user speculative commits
    (`m_b in 1..K` accepted tokens per user) with zero holes and constant per-user memory.
    """

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int = 2,
        head_dim: int = 128,
        window_size: int = 64,
        n_sinks: int = 4,
        dtype=mx.bfloat16,
    ):
        self.batch_size = int(batch_size)
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.n_sinks = min(n_sinks, window_size // 4)
        self.dtype = dtype
        self.lengths: list[int] = [0] * self.batch_size
        self.batch_offsets = mx.zeros((self.batch_size,), dtype=mx.int32)
        self.state_s_t = mx.zeros((self.batch_size, n_kv_heads, head_dim, head_dim), dtype=mx.float32)
        self.sink_k: mx.array | None = None
        self.sink_v: mx.array | None = None
        self.slide_k: mx.array | None = None
        self.slide_v: mx.array | None = None
        self._pending_batch_spec: tuple | None = None
        self._b_arange = mx.arange(self.batch_size, dtype=mx.int32)
        self._slide_arange = mx.arange(max(1, self.window_size - self.n_sinks), dtype=mx.int32)[None, None, :, None]

    @property
    def is_empty(self) -> bool:
        return self.sink_k is None

    def current_window_len(self) -> int:
        n = 0 if self.sink_k is None else self.sink_k.shape[2]
        if self.slide_k is not None:
            n += self.slide_k.shape[2]
        return n

    def build_full_kv(self, k_new: mx.array, v_new: mx.array) -> tuple[int, mx.array, mx.array]:
        if self.sink_k is None:
            return 0, k_new, v_new
        if self.slide_k is None:
            return (
                self.sink_k.shape[2],
                mx.concatenate([self.sink_k, k_new], axis=2),
                mx.concatenate([self.sink_v, v_new], axis=2),
            )
        w_cur = self.sink_k.shape[2] + self.slide_k.shape[2]
        return (
            w_cur,
            mx.concatenate([self.sink_k, self.slide_k, k_new], axis=2),
            mx.concatenate([self.sink_v, self.slide_v, v_new], axis=2),
        )

    def _set_from_combined(self, fk: mx.array, fv: mx.array, end_len: int) -> None:
        if end_len <= 0:
            self.sink_k = self.sink_v = self.slide_k = self.slide_v = None
            return
        if self.n_sinks == 0:
            self.sink_k = fk[:, :, max(0, end_len - self.window_size) : end_len, :]
            self.sink_v = fv[:, :, max(0, end_len - self.window_size) : end_len, :]
            self.slide_k = self.slide_v = None
            return
        if end_len <= self.n_sinks:
            self.sink_k = fk[:, :, :end_len, :]
            self.sink_v = fv[:, :, :end_len, :]
            self.slide_k = self.slide_v = None
            return
        if self.sink_k is None or self.sink_k.shape[2] < self.n_sinks:
            self.sink_k = fk[:, :, : self.n_sinks, :]
            self.sink_v = fv[:, :, : self.n_sinks, :]
        n_slide = self.window_size - self.n_sinks
        sl_st = max(self.n_sinks, end_len - n_slide)
        self.slide_k = fk[:, :, sl_st:end_len, :]
        self.slide_v = fv[:, :, sl_st:end_len, :]

    def advance_uniform(self, l_tok: int) -> None:
        for i in range(self.batch_size):
            self.lengths[i] += l_tok
        self.batch_offsets = self.batch_offsets + l_tok

    def commit_uniform_step(self, l_tok: int, state_steps: mx.array, full_k: mx.array, full_v: mx.array, w_cur: int) -> None:
        if self.batch_size == 1:
            self.state_s_t = state_steps if l_tok == 1 else state_steps[l_tok - 1 : l_tok]
        else:
            self.state_s_t = state_steps[:, l_tok - 1]
        self._set_from_combined(full_k, full_v, w_cur + l_tok)
        self.advance_uniform(l_tok)

    def stage_batch_spec(self, state_steps: mx.array, k_rope: mx.array, v_raw: mx.array) -> None:
        self._pending_batch_spec = (state_steps, k_rope, v_raw)

    def commit_ragged_spec(self, accepted_counts: list[int], m_mx: mx.array, last_idx_mx: mx.array) -> None:
        assert self._pending_batch_spec is not None
        state_steps, k_rope, v_raw = self._pending_batch_spec
        self._pending_batch_spec = None

        if self.batch_size == 1:
            u = accepted_counts[0] - 1
            self.state_s_t = state_steps[u : u + 1]
        else:
            self.state_s_t = state_steps[self._b_arange, last_idx_mx]

        n_slide = self.window_size - self.n_sinks
        if self.slide_k is not None and self.slide_k.shape[2] == n_slide and self.n_sinks > 0:
            cand_k = mx.concatenate([self.slide_k, k_rope], axis=2)
            cand_v = mx.concatenate([self.slide_v, v_raw], axis=2)
            col_idx = m_mx[:, None, None, None] + self._slide_arange
            self.slide_k = mx.take_along_axis(cand_k, col_idx, axis=2)
            self.slide_v = mx.take_along_axis(cand_v, col_idx, axis=2)
        else:
            # Uniform fallback when window < W (caller uses K=1 until window fills)
            m0 = accepted_counts[0]
            w_cur, fk, fv = self.build_full_kv(k_rope[:, :, :m0, :], v_raw[:, :, :m0, :])
            self._set_from_combined(fk, fv, w_cur + m0)

        for i, m in enumerate(accepted_counts):
            self.lengths[i] += m
        self.batch_offsets = self.batch_offsets + m_mx

    def nbytes(self) -> int:
        b = self.state_s_t.astype(self.dtype).nbytes
        if self.sink_k is not None:
            b += self.sink_k.nbytes + self.sink_v.nbytes
        if self.slide_k is not None:
            b += self.slide_k.nbytes + self.slide_v.nbytes
        return int(b)


class GatedDeltaNetAttention(nn.Module):
    """Constant-memory O(1) Gated DeltaNet + Micro-Window replacement for full Attention."""

    def __init__(self, orig_attn: nn.Module, window_size: int = 64, n_sinks: int = 4):
        super().__init__()
        self.n_heads = orig_attn.n_heads
        self.n_kv_heads = orig_attn.n_kv_heads
        self.scale = orig_attn.scale
        self.window_size = window_size
        self.n_sinks = min(n_sinks, window_size // 4)

        self.q_proj = orig_attn.q_proj
        self.k_proj = orig_attn.k_proj
        self.v_proj = orig_attn.v_proj
        self.o_proj = orig_attn.o_proj
        self.rope = orig_attn.rope
        self.qkv_proj: HadamardQuantizedLinear | None = None
        self.input_prerotated: bool = False

        if hasattr(self.q_proj, "bias") and self.q_proj.bias is not None:
            dtype = self.q_proj.bias.dtype
        else:
            w_dt = self.q_proj.weight.dtype
            dtype = w_dt if w_dt in (mx.bfloat16, mx.float16, mx.float32) else mx.bfloat16
        self.head_dim = int(round(self.scale ** -2))
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        dim = self.q_dim
        self._dtype = dtype
        self.rope_base = float(getattr(self.rope, "base", 1000000.0))
        self.inv_freq = extract_rope_inv_freq(self.rope, self.head_dim)
        self.qk_norm_mode, qn_w, kn_w, self.qk_eps_nano = extract_qk_norm_info(orig_attn, self.head_dim)
        self.q_norm_w = qn_w
        self.k_norm_w = kn_w
        self._orig_q_norm = getattr(orig_attn, "q_norm", None)
        self._orig_k_norm = getattr(orig_attn, "k_norm", None)
        self.use_fused_rope = (
            self.head_dim in (64, 128, 256)
            and not bool(getattr(self.rope, "traditional", False))
        )
        self.proj_in_dim = (
            self.q_proj.scales.shape[1] * self.q_proj.group_size
            if isinstance(self.q_proj, nn.QuantizedLinear)
            else self.q_proj.weight.shape[1]
        )

        total_gates = 2 * self.n_kv_heads + self.n_heads
        self.gates_proj = nn.Linear(self.proj_in_dim, total_gates, bias=True)
        self.gates_proj.weight = mx.zeros_like(self.gates_proj.weight)
        b_dec = np.full((self.n_kv_heads,), 3.2, dtype=np.float32)
        b_bet = np.full((self.n_kv_heads,), -0.4, dtype=np.float32)
        b_mem = np.full((self.n_heads,), -1.2, dtype=np.float32)
        self.gates_proj.bias = mx.array(np.concatenate([b_dec, b_bet, b_mem]))
        self.gates_proj.set_dtype(dtype)

    def _compute_stateless_pre_oproj(self, x: mx.array, q_raw: mx.array, k_raw: mx.array, v_raw: mx.array) -> mx.array:
        B, L, _ = x.shape
        h_kv = self.n_kv_heads
        rep = self.n_heads // h_kv
        gate_logits = self.gates_proj(x)
        betas = mx.sigmoid(gate_logits[..., h_kv : 2 * h_kv].astype(mx.float32))
        mgate = mx.sigmoid(gate_logits[..., 2 * h_kv :]).transpose(0, 2, 1)[..., None]

        q_rope = self.rope(q_raw)
        k_rope = self.rope(k_raw)
        idx = mx.arange(L)
        diff = idx[:, None] - idx[None, :]
        n_slide = self.window_size - self.n_sinks
        valid_band = (diff >= 0) & ((idx[None, :] < self.n_sinks) | (diff < n_slide))
        band = mx.where(valid_band, 0.0, -1e4).astype(q_rope.dtype)
        local_out = scaled_dot_product_attention(q_rope, k_rope, v_raw, cache=None, scale=self.scale, mask=band)
        if L <= self.window_size:
            return local_out.transpose(0, 2, 1, 3).reshape(B, L, -1)

        phi_q = _phi_feature(q_raw).astype(mx.float32).reshape(B, h_kv, rep, L, self.head_dim)
        phi_k = _phi_feature(k_raw).astype(mx.float32)
        evicted_mask = (diff >= n_slide) & (idx[None, :] >= self.n_sinks)
        shift_mask = mx.where(evicted_mask, 1.0, 0.0).astype(mx.float32)
        pv_f = v_raw.astype(mx.float32) * betas.transpose(0, 2, 1)[..., None]
        sim = mx.maximum(0.0, mx.einsum("bgrld,bgmd->bgrlm", phi_q, phi_k)) * shift_mask[None, None, None, :, :]
        denom = mx.sum(sim, axis=-1, keepdims=True) + 1e-4
        mem_v = mx.einsum("bgrlm,bgmd->bgrld", sim / denom, pv_f).reshape(B, self.n_heads, L, self.head_dim)
        combined = local_out.astype(mx.float32) + mgate.astype(mx.float32) * mem_v
        return combined.astype(local_out.dtype).transpose(0, 2, 1, 3).reshape(B, L, -1)

    def fuse_hadamard_qkv(
        self,
        bits: int = 3,
        group_size: int = 64,
        seed: int = 1000,
        input_prerotated: bool = False,
        s_qkv: mx.array | None = None,
        calib_x_qkv_rot: mx.array | None = None,
        skeleton_only: bool = False,
    ) -> mx.array:
        """Fuse Q+K+V into 1 HadamardQuantizedLinear (with C++20 GPTQ if calibrated) & rotate `gates_proj`."""
        qb = getattr(self.q_proj, "bias", None)
        kb = getattr(self.k_proj, "bias", None)
        vb = getattr(self.v_proj, "bias", None)
        b_qkv = mx.concatenate([qb, kb, vb], axis=0) if (qb is not None and kb is not None and vb is not None) else None

        if skeleton_only:
            in_dim, dtype = linear_in_dim_and_dtype(self.q_proj)
            o_in_dim, _ = linear_in_dim_and_dtype(self.o_proj)
            o_out_dim = int(self.o_proj.weight.shape[0])
            if s_qkv is None:
                s_qkv = mx.zeros((in_dim,), dtype=dtype)
            s_o = mx.zeros((o_in_dim,), dtype=dtype)
            self.qkv_proj = HadamardQuantizedLinear(
                mx.zeros((self.q_dim + 2 * self.kv_dim, in_dim), dtype=dtype),
                b_qkv,
                bits=bits,
                group_size=group_size,
                signs=s_qkv,
                skeleton_only=True,
            )
            self.input_prerotated = input_prerotated
            self.o_proj = HadamardQuantizedLinear(
                mx.zeros((o_out_dim, o_in_dim), dtype=dtype),
                getattr(self.o_proj, "bias", None),
                bits=bits,
                group_size=group_size,
                signs=s_o,
                skeleton_only=True,
            )
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
            return s_qkv

        wq_fp = dequant_linear_weight(self.q_proj)
        wk_fp = dequant_linear_weight(self.k_proj)
        wv_fp = dequant_linear_weight(self.v_proj)
        wo_fp = dequant_linear_weight(self.o_proj)
        dtype = wq_fp.dtype
        in_dim = int(wq_fp.shape[1])
        if s_qkv is None:
            s_qkv = make_rademacher_signs(in_dim, seed=seed, dtype=dtype)
        s_o = make_rademacher_signs(int(wo_fp.shape[1]), seed=seed + 1, dtype=dtype)

        w_qkv = mx.concatenate([wq_fp, wk_fp, wv_fp], axis=0)
        del wq_fp, wk_fp, wv_fp

        self.qkv_proj = HadamardQuantizedLinear(
            w_qkv, b_qkv, bits=bits, group_size=group_size, signs=s_qkv, calib_x_rot=calib_x_qkv_rot
        )
        self.input_prerotated = input_prerotated
        if input_prerotated:
            self.gates_proj.weight = fwht256_metal(self.gates_proj.weight, s_qkv)
            mx.eval(self.gates_proj.weight)

        calib_a_mid_rot = None
        if calib_x_qkv_rot is not None:
            B, L, _ = calib_x_qkv_rot.shape
            qkv_out = self.qkv_proj.forward_prerotated(calib_x_qkv_rot)
            qe, ke = self.q_dim, self.q_dim + self.kv_dim
            qf = qkv_out[..., :qe]
            kf = qkv_out[..., qe:ke]
            if self.qk_norm_mode == 2:
                qf = self._orig_q_norm(qf)
                kf = self._orig_k_norm(kf)
            qr4 = qf.reshape(B, L, self.n_heads, self.head_dim)
            kr4 = kf.reshape(B, L, self.n_kv_heads, self.head_dim)
            if self.qk_norm_mode == 1:
                qr4 = self._orig_q_norm(qr4)
                kr4 = self._orig_k_norm(kr4)
            qr = qr4.transpose(0, 2, 1, 3)
            kr = kr4.transpose(0, 2, 1, 3)
            vr = qkv_out[..., ke:].reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            a_mid = self._compute_stateless_pre_oproj(calib_x_qkv_rot, qr, kr, vr)
            calib_a_mid_rot = fwht256_metal(a_mid, s_o)
            mx.eval(calib_a_mid_rot)

        self.o_proj = HadamardQuantizedLinear(
            wo_fp,
            getattr(self.o_proj, "bias", None),
            bits=bits,
            group_size=group_size,
            signs=s_o,
            calib_x_rot=calib_a_mid_rot,
        )
        del wo_fp

        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        return s_qkv

    def make_batch_cache(self, batch_size: int) -> BatchDeltaNetHybridCache:
        return BatchDeltaNetHybridCache(
            batch_size=batch_size,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            window_size=self.window_size,
            n_sinks=self.n_sinks,
            dtype=self._dtype,
        )

    def make_cache(self) -> DeltaNetHybridCache:
        return DeltaNetHybridCache(
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            window_size=self.window_size,
            n_sinks=self.n_sinks,
            dtype=self._dtype,
        )

    def _project_qkv_raw(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        B, L, _ = x.shape
        if self.qkv_proj is not None:
            qkv = self.qkv_proj.forward_prerotated(x) if self.input_prerotated else self.qkv_proj(x)
            q_end = self.q_dim
            k_end = self.q_dim + self.kv_dim
            qf = qkv[..., :q_end]
            kf = qkv[..., q_end:k_end]
            vf = qkv[..., k_end:]
        else:
            qf = self.q_proj(x)
            kf = self.k_proj(x)
            vf = self.v_proj(x)

        if self.qk_norm_mode == 2:
            qf = self._orig_q_norm(qf)
            kf = self._orig_k_norm(kf)
        qr4 = qf.reshape(B, L, self.n_heads, self.head_dim)
        kr4 = kf.reshape(B, L, self.n_kv_heads, self.head_dim)
        if self.qk_norm_mode == 1:
            qr4 = self._orig_q_norm(qr4)
            kr4 = self._orig_k_norm(kr4)
        q_raw = qr4.transpose(0, 2, 1, 3)
        k_raw = kr4.transpose(0, 2, 1, 3)
        v_raw = vf.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return q_raw, k_raw, v_raw

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: DeltaNetHybridCache | None = None,
        tree_pos_meta: mx.array | None = None,
        tree_dn_info: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        B, L, _ = x.shape
        gate_logits = self.gates_proj(x)

        # --- Case 3a (Multi-User Batch Hot Path): B >= 1 with BatchDeltaNetHybridCache & L <= 16 ---
        if isinstance(cache, BatchDeltaNetHybridCache) and L <= 16 and not (L > 1 and cache.is_empty):
            if self.qkv_proj is not None and self.use_fused_rope:
                qkv = self.qkv_proj.forward_prerotated(x) if self.input_prerotated else self.qkv_proj(x)
                q_rope, k_rope, v_raw, q_raw = fused_qkv_rope_split_metal(
                    qkv,
                    self.n_heads,
                    self.n_kv_heads,
                    self.inv_freq,
                    batch_offsets=cache.batch_offsets,
                    emit_q_raw=True,
                    qk_norm_mode=self.qk_norm_mode,
                    q_norm_w=self.q_norm_w,
                    k_norm_w=self.k_norm_w,
                    qk_eps_nano=self.qk_eps_nano,
                )
            else:
                q_raw, k_raw, v_raw = self._project_qkv_raw(x)
                q_rope = self.rope(q_raw, offset=cache.batch_offsets)
                k_rope = self.rope(k_raw, offset=cache.batch_offsets)

            w_cur, full_k, full_v = cache.build_full_kv(k_rope, v_raw)
            w_full = w_cur + L
            if L == 1:
                if w_full <= self.window_size:
                    att_k, att_v = full_k, full_v
                else:
                    n_slide = self.window_size - self.n_sinks
                    att_k = (
                        mx.concatenate([cache.sink_k, full_k[:, :, w_full - n_slide :, :]], axis=2)
                        if self.n_sinks > 0
                        else full_k[:, :, w_full - self.window_size :, :]
                    )
                    att_v = (
                        mx.concatenate([cache.sink_v, full_v[:, :, w_full - n_slide :, :]], axis=2)
                        if self.n_sinks > 0
                        else full_v[:, :, w_full - self.window_size :, :]
                    )
                loc_out = scaled_dot_product_attention(q_rope, att_k, att_v, cache=None, scale=self.scale, mask=None)
                combined_flat, state_steps = fused_deltanet_step_metal(
                    cache.state_s_t, q_raw, full_k, full_v, gate_logits, loc_out, w_cur=w_cur, window_size=self.window_size, n_sinks=self.n_sinks
                )
                cache.commit_uniform_step(1, state_steps, full_k, full_v, w_cur)
                return self.o_proj(combined_flat)

            win_mask = _get_cached_linear_win_mask(w_cur, L, self.window_size, self.n_sinks, q_rope.dtype)
            loc_out = scaled_dot_product_attention(q_rope, full_k, full_v, cache=None, scale=self.scale, mask=win_mask)
            combined_flat, state_steps = fused_deltanet_step_metal(
                cache.state_s_t, q_raw, full_k, full_v, gate_logits, loc_out, w_cur=w_cur, window_size=self.window_size, n_sinks=self.n_sinks
            )
            cache.stage_batch_spec(state_steps, k_rope, v_raw)
            return self.o_proj(combined_flat)

        # --- Case 3b (Single-User Hot Path): Fast Streaming Decode & Linear/Tree Speculative Verify (B==1, L <= 16) ---
        if cache is not None and B == 1 and L <= 16 and not (L > 1 and cache.offset == 0):
            if self.qkv_proj is not None and self.use_fused_rope:
                qkv = self.qkv_proj.forward_prerotated(x) if self.input_prerotated else self.qkv_proj(x)
                q_rope, k_rope, v_raw, q_raw = fused_qkv_rope_split_metal(
                    qkv,
                    self.n_heads,
                    self.n_kv_heads,
                    self.inv_freq,
                    start_offset=cache.offset,
                    tree_pos_meta=tree_pos_meta,
                    emit_q_raw=True,
                    qk_norm_mode=self.qk_norm_mode,
                    q_norm_w=self.q_norm_w,
                    k_norm_w=self.k_norm_w,
                    qk_eps_nano=self.qk_eps_nano,
                )
            else:
                q_raw, k_raw, v_raw = self._project_qkv_raw(x)
                q_rope = self.rope(q_raw, offset=cache.offset)
                k_rope = self.rope(k_raw, offset=cache.offset)

            w_cur, full_k, full_v = cache.build_full_kv(k_rope, v_raw)

            w_full = w_cur + L
            if tree_dn_info is not None:
                tree_win_mask, tree_meta = tree_dn_info
                loc_out = scaled_dot_product_attention(
                    q_rope, full_k, full_v, cache=None, scale=self.scale, mask=tree_win_mask
                )
                combined_flat, state_steps = fused_deltanet_step_metal(
                    cache.state_s_t,
                    q_raw,
                    full_k,
                    full_v,
                    gate_logits,
                    loc_out,
                    w_cur=w_cur,
                    window_size=self.window_size,
                    n_sinks=self.n_sinks,
                    tree_meta=tree_meta,
                )
                cache.stage_tree_sweep(state_steps, k_rope, v_raw)
                return self.o_proj(combined_flat)

            if L == 1:
                if w_full <= self.window_size:
                    att_k, att_v = full_k, full_v
                else:
                    n_slide = self.window_size - self.n_sinks
                    att_k = (
                        mx.concatenate([cache.sink_k, full_k[:, :, w_full - n_slide :, :]], axis=2)
                        if self.n_sinks > 0
                        else full_k[:, :, w_full - self.window_size :, :]
                    )
                    att_v = (
                        mx.concatenate([cache.sink_v, full_v[:, :, w_full - n_slide :, :]], axis=2)
                        if self.n_sinks > 0
                        else full_v[:, :, w_full - self.window_size :, :]
                    )
                loc_out = scaled_dot_product_attention(q_rope, att_k, att_v, cache=None, scale=self.scale, mask=None)
            else:
                win_mask = _get_cached_linear_win_mask(w_cur, L, self.window_size, self.n_sinks, q_rope.dtype)
                loc_out = scaled_dot_product_attention(q_rope, full_k, full_v, cache=None, scale=self.scale, mask=win_mask)

            combined_flat, state_steps = fused_deltanet_step_metal(
                cache.state_s_t,
                q_raw,
                full_k,
                full_v,
                gate_logits,
                loc_out,
                w_cur=w_cur,
                window_size=self.window_size,
                n_sinks=self.n_sinks,
            )
            cache.record_batch_update(L, state_steps, full_k, full_v, w_cur=w_cur, save_undo=(L > 1))
            return self.o_proj(combined_flat)

        q_raw, k_raw, v_raw = self._project_qkv_raw(x)
        h_kv = self.n_kv_heads
        rep = self.n_heads // h_kv
        mgate = mx.sigmoid(gate_logits[..., 2 * h_kv :]).transpose(0, 2, 1)[..., None]

        # --- Case 1: Stateless training / distillation call (cache is None) ---
        if cache is None:
            q_rope = mx.stop_gradient(self.rope(q_raw))
            k_rope = mx.stop_gradient(self.rope(k_raw))
            v_sg = mx.stop_gradient(v_raw)
            idx = mx.arange(L)
            diff = idx[:, None] - idx[None, :]
            n_slide = self.window_size - self.n_sinks
            valid_band = (diff >= 0) & ((idx[None, :] < self.n_sinks) | (diff < n_slide))
            band = mx.where(valid_band, 0.0, -1e4).astype(q_rope.dtype)
            local_out = scaled_dot_product_attention(q_rope, k_rope, v_sg, cache=None, scale=self.scale, mask=band)

            if L <= self.window_size:
                return self.o_proj(local_out.transpose(0, 2, 1, 3).reshape(B, L, -1))

            betas = mx.sigmoid(gate_logits[..., h_kv : 2 * h_kv].astype(mx.float32))
            phi_q = _phi_feature(mx.stop_gradient(q_raw))
            phi_k = _phi_feature(mx.stop_gradient(k_raw))
            evicted_mask = (diff >= n_slide) & (idx[None, :] >= self.n_sinks)
            shift_mask = mx.where(evicted_mask, 1.0, 0.0).astype(mx.float32)
            pk_f = phi_k.astype(mx.float32)
            pv_f = mx.stop_gradient(v_raw.astype(mx.float32)) * betas.transpose(0, 2, 1)[..., None]
            pq_grp = phi_q.astype(mx.float32).reshape(B, h_kv, rep, L, self.head_dim)
            sim = mx.maximum(0.0, mx.einsum("bgrld,bgmd->bgrlm", pq_grp, pk_f)) * shift_mask[None, None, None, :, :]
            denom = mx.sum(sim, axis=-1, keepdims=True) + 1e-4
            mem_v = mx.einsum("bgrlm,bgmd->bgrld", sim / denom, pv_f).reshape(B, self.n_heads, L, self.head_dim)
            combined = local_out.astype(mx.float32) + mgate.astype(mx.float32) * mem_v
            return self.o_proj(combined.astype(local_out.dtype).transpose(0, 2, 1, 3).reshape(B, L, -1))

        # --- Case 2: Large Prefill / Chunked Prefill (B >= 1) with Single-Dispatch Metal Eviction Kernel ---
        is_batch_cache = isinstance(cache, BatchDeltaNetHybridCache)
        rope_off = cache.batch_offsets if is_batch_cache else cache.offset
        q_rope = self.rope(q_raw, offset=rope_off)
        k_rope = self.rope(k_raw, offset=rope_off)

        if cache.sink_k is None:
            w_prev = 0
            cat_k = k_rope
            cat_v = v_raw
            causal_m = create_attention_mask(x, None)
            local_out = scaled_dot_product_attention(q_rope, cat_k, cat_v, cache=None, scale=self.scale, mask=causal_m)
        else:
            w_prev, cat_k, cat_v = cache.build_full_kv(k_rope, v_raw)
            q_pos = mx.arange(w_prev, w_prev + L)[:, None]
            k_pos = mx.arange(w_prev + L)[None, :]
            c_mask = mx.where(q_pos >= k_pos, mx.array(0.0, dtype=q_rope.dtype), mx.array(-1e4, dtype=q_rope.dtype))
            local_out = scaled_dot_product_attention(q_rope, cat_k, cat_v, cache=None, scale=self.scale, mask=c_mask)
            has_evicted_prior = (cache.lengths[0] > w_prev) if is_batch_cache else (cache.offset > w_prev)
            if has_evicted_prior:
                pqt = _phi_feature(q_raw).astype(mx.float32).reshape(B, h_kv, rep * L, self.head_dim)
                mem_chunk = (pqt @ mx.transpose(cache.state_s_t, (0, 1, 3, 2))).reshape(B, self.n_heads, L, self.head_dim)
                local_out = local_out + mgate * mem_chunk.astype(local_out.dtype)

        total_len = w_prev + L
        if total_len > self.window_size:
            n_evict = total_len - self.window_size
            ev_start = self.n_sinks
            ev_end = self.n_sinks + n_evict
            ev_k_slice = cat_k[:, :, ev_start:ev_end, :]
            ev_v_slice = cat_v[:, :, ev_start:ev_end, :]
            if w_prev > 0:
                g_pad = mx.broadcast_to(gate_logits[:, :1, :], (B, w_prev, gate_logits.shape[-1]))
                ev_gates = mx.concatenate([g_pad, gate_logits], axis=1)[:, ev_start:ev_end, :]
            else:
                ev_gates = gate_logits[:, ev_start:ev_end, :]

            cache.state_s_t = fused_deltanet_prefill_evict_metal(
                cache.state_s_t, ev_k_slice, ev_v_slice, ev_gates, self.n_heads
            )
        cache._set_from_combined(cat_k, cat_v, total_len)

        if is_batch_cache:
            cache.advance_uniform(L)
        else:
            cache.offset += L
        return self.o_proj(local_out.transpose(0, 2, 1, 3).reshape(B, L, -1))


    def precompute_distill_cache(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.Dtype]:
        """Precompute gate-invariant (local_f32, w_sim, v_f32, out_dtype) once before 65-step gate distillation."""
        B, L, _ = x.shape
        q_raw, k_raw, v_raw = self._project_qkv_raw(x)
        h_kv = self.n_kv_heads
        rep = self.n_heads // h_kv
        q_rope = self.rope(q_raw)
        k_rope = self.rope(k_raw)
        idx = mx.arange(L)
        diff = idx[:, None] - idx[None, :]
        n_slide = self.window_size - self.n_sinks
        valid_band = (diff >= 0) & ((idx[None, :] < self.n_sinks) | (diff < n_slide))
        band = mx.where(valid_band, 0.0, -1e4).astype(q_rope.dtype)
        local_out = scaled_dot_product_attention(q_rope, k_rope, v_raw, cache=None, scale=self.scale, mask=band)

        phi_q = _phi_feature(q_raw).astype(mx.float32).reshape(B, h_kv, rep, L, self.head_dim)
        phi_k = _phi_feature(k_raw).astype(mx.float32)
        evicted_mask = (diff >= n_slide) & (idx[None, :] >= self.n_sinks)
        shift_mask = mx.where(evicted_mask, 1.0, 0.0).astype(mx.float32)
        sim = mx.maximum(0.0, mx.einsum("bgrld,bgmd->bgrlm", phi_q, phi_k)) * shift_mask[None, None, None, :, :]
        w_sim = sim / (mx.sum(sim, axis=-1, keepdims=True) + 1e-4)
        local_f = local_out.astype(mx.float32)
        v_f = v_raw.astype(mx.float32)
        mx.eval(local_f, w_sim, v_f)
        return local_f, w_sim, v_f, local_out.dtype


def convert_to_hybrid_deltanet(
    model: nn.Module,
    anchor_every: int = 4,
    window_size: int = 64,
    calibration_tokens: np.ndarray | None = None,
    distill_steps: int = 65,
) -> dict[str, float | int]:
    """Convert non-anchor layers (e.g. 21/28 or 36/48 when anchor_every=4) into O(1)-state GatedDeltaNetAttention."""
    t0 = time.perf_counter()
    mx.random.seed(42)
    n_layers = len(model.model.layers)
    anchor_layers = {i for i in range(anchor_every - 1, n_layers, anchor_every)}
    anchor_layers.add(n_layers - 1)

    converted_indices = []
    distill_losses = []
    do_distill = calibration_tokens is not None and distill_steps > 0

    h = None
    mask = None
    if do_distill:
        seq_len = window_size * 3
        n_seqs = 12
        starts = np.linspace(0, max(1, len(calibration_tokens) - seq_len - 1), n_seqs, dtype=np.int32)
        tok_b = mx.array(np.stack([calibration_tokens[s : s + seq_len] for s in starts]), dtype=mx.int32)
        h = model.model.embed_tokens(tok_b)
        mask = create_attention_mask(h, None)
        mx.eval(h)

    for idx, layer in enumerate(model.model.layers):
        if do_distill:
            norm_x = layer.input_layernorm(h)
            attn_out = layer.self_attn(norm_x, mask, None)
            mx.eval(norm_x, attn_out)

            if idx not in anchor_layers:
                delta_attn = GatedDeltaNetAttention(layer.self_attn, window_size=window_size)
                B_c, L_c, _ = norm_x.shape
                h_kv = delta_attn.n_kv_heads
                orig_gate_dtype = delta_attn._dtype

                if L_c > window_size:
                    local_f, w_sim, v_f, loc_dt = delta_attn.precompute_distill_cache(norm_x)
                    target_tail = attn_out[:, window_size:, :].astype(mx.float32)
                    mx.eval(target_tail)

                    delta_attn.gates_proj.set_dtype(mx.float32)
                    delta_attn.freeze()
                    delta_attn.gates_proj.unfreeze()
                    opt = optim.Adam(learning_rate=8e-3, eps=1e-6)

                    def loss_fn(mod: GatedDeltaNetAttention):
                        gl = mod.gates_proj(norm_x)
                        betas = mx.sigmoid(gl[..., h_kv : 2 * h_kv].astype(mx.float32))
                        mgate = mx.sigmoid(gl[..., 2 * h_kv :]).transpose(0, 2, 1)[..., None].astype(mx.float32)
                        pv_f = v_f * betas.transpose(0, 2, 1)[..., None]
                        mem_v = mx.einsum("bgrlm,bgmd->bgrld", w_sim, pv_f).reshape(
                            B_c, mod.n_heads, L_c, mod.head_dim
                        )
                        comb = (local_f + mgate * mem_v).astype(loc_dt).transpose(0, 2, 1, 3).reshape(B_c, L_c, -1)
                        pred = mod.o_proj(comb)
                        diff = pred[:, window_size:, :].astype(mx.float32) - target_tail
                        return mx.mean(diff * diff)

                    vg = nn.value_and_grad(delta_attn, loss_fn)
                    last_l = 0.0
                    for _ in range(distill_steps):
                        lv, grads = vg(delta_attn)
                        opt.update(delta_attn, grads)
                        mx.eval(delta_attn.trainable_parameters(), opt.state, lv)
                        last_l = float(lv.item())
                    delta_attn.gates_proj.set_dtype(orig_gate_dtype)
                    mx.eval(delta_attn.gates_proj.parameters())
                    distill_losses.append(last_l)
                    del local_f, w_sim, v_f, target_tail, opt

                layer.self_attn = delta_attn
                converted_indices.append(idx)

            h = h + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            mx.eval(h)
            del norm_x, attn_out
            mx.clear_cache()
        else:
            if idx not in anchor_layers:
                layer.self_attn = GatedDeltaNetAttention(layer.self_attn, window_size=window_size)
                converted_indices.append(idx)

    return {
        "total_layers": n_layers,
        "converted_deltanet_layers": len(converted_indices),
        "retained_full_attn_layers": len(anchor_layers),
        "window_size": window_size,
        "mean_gate_distill_mse": float(np.mean(distill_losses)) if distill_losses else 0.0,
        "convert_seconds": time.perf_counter() - t0,
    }
