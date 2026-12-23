"""Host-Mapped Zero-Copy Per-Layer Embedding (PLE) & Static In-Place Ringbuffer KV Cache.

Ports two core memory/latency accelerators inspired by LiteRT-LM v0.21.0 into SiliconLLM's
native Metal execution runtime:

1. `SiliconStaticRingKVCache`:
   - Drop-in replacement for `mlx_lm.models.cache.RotatingKVCache` (`keep == 0`) with a
     pre-allocated `(B, H_kv, max_size + spec_pad, D)` static circular ringbuffer (`spec_pad = 16`).
   - Performs 100% in-place slice writes for BOTH single-token decode (`S = 1`) AND multi-token
     speculative / MTP verification (`S = 2..16`) with **zero `mx.concatenate` copies**.
   - Supports true `O(1)` zero-copy `trim(n_trim)` (`self.offset -= n_trim`) at arbitrary sequence
     lengths (`offset >> max_size`) without undo copies, mathematically guaranteed by the `spec_pad`
     ring guard band (`C = W + 16`).

2. `SiliconHostMappedPLE`:
   - Maps Gemma-4's massive `262,144`-vocab `embed_tokens_per_layer` (`1,260 MiB` on `Gemma-4-E2B`)
     directly from `.safetensors` via read-only POSIX `mmap` + `MADV_RANDOM` (`0` bytes of Metal
     wired GPU memory, demand-paged `~5 KiB/tok` UMA gathers).
"""
from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import struct
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
try:
    from mlx_lm.layers.attention import create_causal_mask
except ImportError:
    from mlx_lm.models.cache import create_causal_mask

# Cache compiled mask builders keyed by (cap, window_size, S) and (cap, keep, window_size, S)
_RING_MASK_KERNELS: dict[tuple[int, int, int], Callable[[mx.array], mx.array]] = {}
_SINK_RING_MASK_KERNELS: dict[tuple[int, int, int, int], Callable[[mx.array], mx.array]] = {}
_RING_QUERY_WINDOW_KERNELS: dict[tuple[int, int], Callable[[mx.array], mx.array]] = {}


def _get_sink_ring_mask_kernel(cap: int, keep: int, window_size: int, seq_len: int) -> Callable[[mx.array], mx.array]:
    key = (int(cap), int(keep), int(window_size), int(seq_len))
    fn = _SINK_RING_MASK_KERNELS.get(key)
    if fn is not None:
        return fn

    ring_len = int(cap - keep)
    sink_idx = mx.arange(keep, dtype=mx.int32)[None, :]  # [1, keep]
    r_idx = mx.arange(ring_len, dtype=mx.int32)[None, :]  # [1, ring_len]
    s_off = mx.arange(seq_len, dtype=mx.int32)[:, None]  # [S, 1]
    mx.eval(sink_idx, r_idx, s_off)
    k_val = int(keep)
    rl_val = int(ring_len)
    tail_w = max(1, int(window_size) - k_val)
    s_val = int(seq_len)

    @mx.compile
    def _build_sink_mask(p_scalar: mx.array) -> mx.array:
        q_pos = p_scalar + s_off  # [S, 1]
        n_end = p_scalar + s_val
        sink_valid = (sink_idx < n_end) & (q_pos >= sink_idx)  # [S, keep]
        ring_total = mx.maximum(n_end - k_val, 0)
        r_end = mx.remainder(ring_total, rl_val)
        base = ring_total - r_end
        r_ord = mx.where(r_idx < r_end, base + r_idx, (base - rl_val) + r_idx)
        k_pos_ring = k_val + r_ord
        ring_valid = (r_ord >= 0) & (q_pos >= k_pos_ring) & (q_pos < (k_pos_ring + tail_w))
        return mx.concatenate([sink_valid, ring_valid], axis=1)[None, None, :, :]

    _SINK_RING_MASK_KERNELS[key] = _build_sink_mask
    return _build_sink_mask


def _get_ring_mask_kernel(cap: int, window_size: int, seq_len: int) -> Callable[[mx.array], mx.array]:
    key = (int(cap), int(window_size), int(seq_len))
    fn = _RING_MASK_KERNELS.get(key)
    if fn is not None:
        return fn

    u_idx = mx.arange(cap, dtype=mx.int32)[None, :]  # [1, C]
    s_off = mx.arange(seq_len, dtype=mx.int32)[:, None]  # [S, 1]
    mx.eval(u_idx, s_off)
    c_val = int(cap)
    w_val = int(window_size)
    s_val = int(seq_len)

    @mx.compile
    def _build_mask(p_scalar: mx.array) -> mx.array:
        n_end = p_scalar + s_val
        r_end = mx.remainder(n_end, c_val)
        base = n_end - r_end
        k_pos = mx.where(u_idx < r_end, base + u_idx, (base - c_val) + u_idx)  # [1, C]
        q_pos = p_scalar + s_off  # [S, 1]
        valid = (k_pos >= 0) & (q_pos >= k_pos) & (q_pos < (k_pos + w_val))
        return valid[None, None, :, :]  # [1, 1, S, C]

    _RING_MASK_KERNELS[key] = _build_mask
    return _build_mask


def _get_ring_query_window_kernel(cap: int, window_size: int) -> Callable[[mx.array], mx.array]:
    """Build `[1, 1, 1, C]` mask selecting the latest `window_size` valid keys `[P - W, P - 1]`."""
    key = (int(cap), int(window_size))
    fn = _RING_QUERY_WINDOW_KERNELS.get(key)
    if fn is not None:
        return fn

    u_idx = mx.arange(cap, dtype=mx.int32)[None, :]  # [1, C]
    mx.eval(u_idx)
    c_val = int(cap)
    w_val = int(window_size)

    @mx.compile
    def _build_qmask(p_scalar: mx.array) -> mx.array:
        r_end = mx.remainder(p_scalar, c_val)
        base = p_scalar - r_end
        k_pos = mx.where(u_idx < r_end, base + u_idx, (base - c_val) + u_idx)  # [1, C]
        valid = (k_pos >= 0) & (k_pos < p_scalar) & (k_pos >= (p_scalar - w_val))
        return valid[None, None, :, :]  # [1, 1, 1, C]

    _RING_QUERY_WINDOW_KERNELS[key] = _build_qmask
    return _build_qmask


class SiliconStaticRingKVCache:
    """Zero-copy pre-allocated static circular ringbuffer KV cache (`O(1)` in-place `S=1..16`, `keep >= 0`, & `O(1)` trim)."""

    def __init__(self, max_size: int, keep: int = 0, spec_pad: int = 16) -> None:
        if keep < 0 or keep >= max_size:
            raise ValueError(f"SiliconStaticRingKVCache requires 0 <= keep < max_size, got keep={keep}, max_size={max_size}")
        self.max_size = int(max_size)
        self.keep = int(keep)
        self.spec_pad = max(8, int(spec_pad))
        self.cap = self.max_size + self.spec_pad
        self.ring_len = self.cap - self.keep
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self._idx: int = 0

    def _ensure_allocated(self, B: int, n_kv_heads: int, k_dim: int, v_dim: int, dtype: mx.Dtype) -> None:
        if self.keys is None:
            self.keys = mx.zeros((B, n_kv_heads, self.cap, k_dim), dtype=dtype)
            self.values = mx.zeros((B, n_kv_heads, self.cap, v_dim), dtype=dtype)

    def _write_ring_range(self, start_pos: int, k_slice: mx.array, v_slice: mx.array) -> None:
        """Write `S <= ring_len` tokens starting at global `start_pos` into sink+modulo-ring slots in-place."""
        assert self.keys is not None and self.values is not None
        S = int(k_slice.shape[2])
        if S <= 0:
            return
        if self.keep > 0:
            if start_pos < self.keep:
                n_sink = min(S, self.keep - start_pos)
                self.keys[..., start_pos : start_pos + n_sink, :] = k_slice[..., :n_sink, :]
                self.values[..., start_pos : start_pos + n_sink, :] = v_slice[..., :n_sink, :]
                if n_sink == S:
                    return
                start_pos += n_sink
                k_slice = k_slice[..., n_sink:, :]
                v_slice = v_slice[..., n_sink:, :]
                S -= n_sink
            r_off = int((start_pos - self.keep) % self.ring_len)
            s0 = self.keep + r_off
            if r_off + S <= self.ring_len:
                self.keys[..., s0 : s0 + S, :] = k_slice
                self.values[..., s0 : s0 + S, :] = v_slice
            else:
                first = self.ring_len - r_off
                rem = S - first
                self.keys[..., s0 : self.cap, :] = k_slice[..., :first, :]
                self.keys[..., self.keep : self.keep + rem, :] = k_slice[..., first:, :]
                self.values[..., s0 : self.cap, :] = v_slice[..., :first, :]
                self.values[..., self.keep : self.keep + rem, :] = v_slice[..., first:, :]
            return
        s0 = int(start_pos % self.cap)
        if s0 + S <= self.cap:
            self.keys[..., s0 : s0 + S, :] = k_slice
            self.values[..., s0 : s0 + S, :] = v_slice
        else:
            first = self.cap - s0
            rem = S - first
            self.keys[..., s0 : self.cap, :] = k_slice[..., :first, :]
            self.keys[..., :rem, :] = k_slice[..., first:, :]
            self.values[..., s0 : self.cap, :] = v_slice[..., :first, :]
            self.values[..., :rem, :] = v_slice[..., first:, :]

    def _extract_temporal_tail(self, count: int) -> tuple[mx.array, mx.array]:
        """Extract the latest `count` (`<= max_size`) keys/values `[offset - count .. offset - 1]` in temporal order."""
        assert self.keys is not None and self.values is not None
        if count <= 0:
            return self.keys[..., :0, :], self.values[..., :0, :]
        start_p = self.offset - count
        if self.offset <= self.cap and start_p >= 0:
            return self.keys[..., start_p : self.offset, :], self.values[..., start_p : self.offset, :]
        s0 = int(start_p % self.cap)
        if s0 + count <= self.cap:
            return self.keys[..., s0 : s0 + count, :], self.values[..., s0 : s0 + count, :]
        first = self.cap - s0
        rem = count - first
        k_cat = mx.concatenate([self.keys[..., s0 : self.cap, :], self.keys[..., :rem, :]], axis=2)
        v_cat = mx.concatenate([self.values[..., s0 : self.cap, :], self.values[..., :rem, :]], axis=2)
        return k_cat, v_cat

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        B, n_kv_heads, S, k_dim = keys.shape
        v_dim = int(values.shape[3])
        P = self.offset
        self._ensure_allocated(B, n_kv_heads, k_dim, v_dim, keys.dtype)
        assert self.keys is not None and self.values is not None

        # Regime 1: Large prefill chunk (S > spec_pad)
        if S > self.spec_pad:
            if P == 0:
                if S <= self.cap:
                    self._write_ring_range(0, keys, values)
                    self.offset = S
                    self._idx = S % self.cap
                    return self.keys[..., :S, :], self.values[..., :S, :]
                if self.keep > 0:
                    self._write_ring_range(0, keys[..., : self.keep, :], values[..., : self.keep, :])
                    tail_cap = self.max_size - self.keep
                    keep_n = min(S - self.keep, tail_cap)
                    if keep_n > 0:
                        p_tail = S - keep_n
                        self._write_ring_range(p_tail, keys[..., -keep_n:, :], values[..., -keep_n:, :])
                else:
                    keep_n = min(S, self.max_size)
                    p_tail = S - keep_n
                    self._write_ring_range(p_tail, keys[..., -keep_n:, :], values[..., -keep_n:, :])
                self.offset = S
                self._idx = S % self.cap
                return keys, values

            # Multi-chunk prefill (P > 0, S > spec_pad)
            prev_len = min(P, self.max_size)
            prev_k, prev_v = self._extract_temporal_tail(prev_len)
            cat_k = mx.concatenate([prev_k, keys], axis=2)
            cat_v = mx.concatenate([prev_v, values], axis=2)
            keep_n = min(P + S, self.max_size)
            p_tail = (P + S) - keep_n
            self._write_ring_range(p_tail, cat_k[..., -keep_n:, :], cat_v[..., -keep_n:, :])
            self.offset = P + S
            self._idx = self.offset % self.cap
            return cat_k, cat_v

        # Regime 2: Fast 100% static-shape in-place decode & speculative/MTP verification (1 <= S <= spec_pad)
        # Always returning fixed `[B, H_kv, cap, D]` eliminates both dynamic slice shapes `1..max_size`
        # AND the `@mx.compile` wraparound recompilation cliff when `offset` crosses `max_size`!
        self._write_ring_range(P, keys, values)
        self.offset = P + S
        self._idx = self.offset % self.cap
        return self.keys, self.values

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> mx.array | str | None:
        """Build mask BEFORE `update_and_fetch` (`self.offset == P`). Matches returned KV length identically."""
        P = self.offset
        w_eff = int(window_size or self.max_size)

        # Regime 1: Large prefill chunk (N > spec_pad)
        if N > self.spec_pad:
            if P == 0:
                if N == 1 and not return_array:
                    return None
                if N <= w_eff and not return_array:
                    return "causal"
                return create_causal_mask(N, 0, window_size=w_eff)
            prev_len = min(P, self.max_size)
            return create_causal_mask(N, prev_len, window_size=w_eff)

        # Regime 2: Steady-state static ringbuffer (`[1, 1, N, cap]` bool mask from token 0, 0 shape recompiles!)
        if self.keep > 0:
            sker = _get_sink_ring_mask_kernel(self.cap, self.keep, min(w_eff, self.max_size), N)
            return sker(mx.array(P, dtype=mx.int32))
        ker = _get_ring_mask_kernel(self.cap, min(w_eff, self.max_size), N)
        return ker(mx.array(P, dtype=mx.int32))

    def fetch_window_for_query(self, window_size: int | None = None) -> tuple[mx.array, mx.array, mx.array | None]:
        """Zero-copy static-shape KV + mask view for query-only `SiliconGemma4MTPDrafter` over `[offset - W .. offset - 1]`."""
        assert self.keys is not None and self.values is not None
        w_eff = min(int(window_size or self.max_size), self.max_size)
        qker = _get_ring_query_window_kernel(self.cap, w_eff)
        return self.keys, self.values, qker(mx.array(self.offset, dtype=mx.int32))

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        assert self.keys is not None and self.values is not None
        if self.offset <= self.max_size:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self._extract_temporal_tail(self.max_size)

    def size(self) -> int:
        return min(self.offset, self.max_size)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = max(0, min(self.offset, int(n), self.spec_pad - 1))
        self.offset -= n
        self._idx = self.offset % self.cap
        return n

    def empty(self) -> bool:
        return self.keys is None or self.offset == 0

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.keep, self.max_size, self._idx

    @state.setter
    def state(self, v) -> None:
        self.keys, self.values, self.offset, self.keep, self.max_size, self._idx = v
        self.cap = int(self.keys.shape[2]) if self.keys is not None else (self.max_size + self.spec_pad)


def patch_gemma4_static_ring_cache(model: Any, target_text_model: Any | None = None) -> bool:
    """Override `model.make_cache` on Gemma-4 models to construct `SiliconStaticRingKVCache` instead of `RotatingKVCache`."""
    from mlx_lm.models.cache import KVCache

    t_mod = target_text_model
    if t_mod is None:
        inner = getattr(model, "model", model)
        t_mod = getattr(inner, "language_model", inner)
    cfg = getattr(t_mod, "config", getattr(model, "args", None))
    if cfg is None or not hasattr(cfg, "num_hidden_layers") or not hasattr(cfg, "layer_types"):
        return False
    if getattr(model, "_silicon_static_ring_patched", False):
        return True

    n_layers = int(cfg.num_hidden_layers)
    n_kv_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    first_kv_shared = n_layers - n_kv_shared
    layer_types = list(cfg.layer_types)
    win_sz = int(getattr(cfg, "sliding_window", 512) or 512)

    def _fast_make_cache():
        caches: list[Any] = []
        for i in range(first_kv_shared):
            if layer_types[i] == "full_attention":
                kv = KVCache()
                kv.step = 4096
                caches.append(kv)
            else:
                caches.append(SiliconStaticRingKVCache(max_size=win_sz, keep=0, spec_pad=16))
        return caches

    model.make_cache = _fast_make_cache
    if t_mod is not model and hasattr(t_mod, "make_cache"):
        t_mod.make_cache = _fast_make_cache
    model._silicon_static_ring_patched = True
    return True


def patch_universal_static_ring_cache(model: Any, *, allow_sinks: bool = False) -> int:
    """Upgrade `RotatingKVCache` models (`gpt-oss-20b`, `gemma3`, SWA hybrids) to `SiliconStaticRingKVCache` and pre-size `KVCache.step=4096`."""
    if getattr(model, "_silicon_static_ring_patched", False):
        return 0
    from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache

    orig_make = getattr(model, "make_cache", None)
    try:
        probe = orig_make() if callable(orig_make) else make_prompt_cache(model)
    except Exception:
        return 0
    if not isinstance(probe, list) or not probe:
        return 0

    def _eligible_rot(c: Any) -> bool:
        if not isinstance(c, RotatingKVCache):
            return False
        ms = int(getattr(c, "max_size", 0) or 0)
        kp = int(getattr(c, "keep", 0) or 0)
        if ms <= 0 or kp < 0 or kp >= ms:
            return False
        return True if allow_sinks else (kp == 0)

    rot_slots = [i for i, c in enumerate(probe) if _eligible_rot(c)]
    has_plain_kv = any(isinstance(c, KVCache) for c in probe)
    if not rot_slots and not has_plain_kv:
        return 0

    n_probe_layers = len(probe)

    def _universal_ring_make_cache():
        raw = orig_make() if callable(orig_make) else [KVCache() for _ in range(n_probe_layers)]
        out: list[Any] = []
        for c in raw:
            if _eligible_rot(c):
                out.append(SiliconStaticRingKVCache(max_size=int(c.max_size), keep=int(getattr(c, "keep", 0) or 0), spec_pad=16))
            else:
                if isinstance(c, KVCache) and int(getattr(c, "step", 256) or 256) < 4096:
                    c.step = 4096
                out.append(c)
        return out

    model.make_cache = _universal_ring_make_cache
    model._silicon_static_ring_patched = True
    return len(rot_slots)


# ---------------------------------------------------------------------------
# Zero-Copy Host-Mapped `mmap` Per-Layer Embedding (`SiliconHostMappedPLE`)
# ---------------------------------------------------------------------------
_SAFETENSORS_DTYPE_INFO: dict[str, tuple[Any, mx.Dtype]] = {
    "U32": (np.uint32, mx.uint32),
    "BF16": (np.uint16, mx.bfloat16),
    "F16": (np.float16, mx.float16),
    "F32": (np.float32, mx.float32),
}

_PLE_KEY_PREFIXES = (
    "language_model.model.embed_tokens_per_layer",
    "model.language_model.embed_tokens_per_layer",
    "model.embed_tokens_per_layer",
    "embed_tokens_per_layer",
)


class SiliconHostMappedPLE(nn.Module):
    """Demand-paged POSIX `mmap` (`MADV_RANDOM`) Per-Layer Embedding with 0 bytes of wired Metal GPU memory."""

    def __init__(
        self,
        *,
        shard_path: Path,
        header: dict[str, Any],
        data_base_offset: int,
        prefix: str,
        group_size: int = 64,
        bits: int = 4,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_shard_path", shard_path)
        f_obj = shard_path.open("rb")
        mm = mmap.mmap(f_obj.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if hasattr(mmap, "MADV_RANDOM"):
                mm.madvise(mmap.MADV_RANDOM)
        except Exception:
            pass
        object.__setattr__(self, "_file", f_obj)
        object.__setattr__(self, "_mm", mm)

        w_meta = header[f"{prefix}.weight"]
        w_np_dt, _ = _SAFETENSORS_DTYPE_INFO[str(w_meta["dtype"])]
        w_s, _ = w_meta["data_offsets"]
        w_shape = tuple(int(x) for x in w_meta["shape"])
        w_view = np.ndarray(w_shape, dtype=w_np_dt, buffer=mm, offset=data_base_offset + int(w_s))
        object.__setattr__(self, "_w_view", w_view)
        object.__setattr__(self, "_w_raw_dtype", str(w_meta["dtype"]))

        sc_key = f"{prefix}.scales"
        bi_key = f"{prefix}.biases"
        is_quant = (sc_key in header) and (bi_key in header)
        object.__setattr__(self, "_is_quantized", is_quant)
        object.__setattr__(self, "_out_dtype", out_dtype)

        if is_quant:
            sc_meta = header[sc_key]
            bi_meta = header[bi_key]
            sc_np_dt, sc_mx_dt = _SAFETENSORS_DTYPE_INFO[str(sc_meta["dtype"])]
            bi_np_dt, bi_mx_dt = _SAFETENSORS_DTYPE_INFO[str(bi_meta["dtype"])]
            sc_s, _ = sc_meta["data_offsets"]
            bi_s, _ = bi_meta["data_offsets"]
            sc_shape = tuple(int(x) for x in sc_meta["shape"])
            bi_shape = tuple(int(x) for x in bi_meta["shape"])
            sc_view = np.ndarray(sc_shape, dtype=sc_np_dt, buffer=mm, offset=data_base_offset + int(sc_s))
            bi_view = np.ndarray(bi_shape, dtype=bi_np_dt, buffer=mm, offset=data_base_offset + int(bi_s))
            object.__setattr__(self, "_sc_view", sc_view)
            object.__setattr__(self, "_bi_view", bi_view)
            object.__setattr__(self, "_sc_raw_dtype", str(sc_meta["dtype"]))
            object.__setattr__(self, "_bi_raw_dtype", str(bi_meta["dtype"]))
            object.__setattr__(self, "_sc_mx_dtype", sc_mx_dt)
            object.__setattr__(self, "_bi_mx_dtype", bi_mx_dt)
            inferred_dim = (int(w_shape[1]) * 32) // int(bits)
            inferred_gs = inferred_dim // int(sc_shape[1]) if int(sc_shape[1]) > 0 else int(group_size)
            gs = int(inferred_gs)
            bt = int(bits)
            object.__setattr__(self, "group_size", gs)
            object.__setattr__(self, "bits", bt)
            object.__setattr__(self, "num_embeddings", int(w_shape[0]))
            object.__setattr__(self, "dims", inferred_dim)
            offloaded_bytes = int(w_view.nbytes + sc_view.nbytes + bi_view.nbytes)

            @mx.compile
            def _deq_fn(wq: mx.array, sq: mx.array, bq: mx.array) -> mx.array:
                return mx.dequantize(wq, scales=sq, biases=bq, group_size=gs, bits=bt).astype(out_dtype)

            object.__setattr__(self, "_deq_fn", _deq_fn)
        else:
            object.__setattr__(self, "num_embeddings", int(w_shape[0]))
            object.__setattr__(self, "dims", int(w_shape[1]))
            offloaded_bytes = int(w_view.nbytes)

        object.__setattr__(self, "offloaded_bytes", offloaded_bytes)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        existing_emb: Any = None,
    ) -> "SiliconHostMappedPLE | None":
        d = Path(model_dir)
        if not d.is_dir():
            return None

        idx_path = d / "model.safetensors.index.json"
        candidate_shards: list[Path] = []
        ple_bin = d / "ple_mmap.bin"
        if ple_bin.is_file():
            candidate_shards.append(ple_bin)
        if idx_path.exists():
            try:
                wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
                for k, sf in wmap.items():
                    if "embed_tokens_per_layer.weight" in k:
                        candidate_shards.append(d / sf)
            except Exception:
                pass
        if not candidate_shards:
            single = d / "model.safetensors"
            if single.exists():
                candidate_shards.append(single)
            else:
                candidate_shards.extend(sorted(d.glob("model*.safetensors")))

        bits = int(getattr(existing_emb, "bits", 4) or 4)
        gs = int(getattr(existing_emb, "group_size", 64) or 64)
        out_dt = mx.bfloat16
        if existing_emb is not None:
            sc_arr = getattr(existing_emb, "scales", None)
            w_arr = getattr(existing_emb, "weight", None)
            if sc_arr is not None and sc_arr.dtype in (mx.float16, mx.bfloat16):
                out_dt = sc_arr.dtype
            elif w_arr is not None and w_arr.dtype in (mx.float16, mx.bfloat16):
                out_dt = w_arr.dtype

        for sp in candidate_shards:
            if not sp.is_file():
                continue
            try:
                with sp.open("rb") as f:
                    raw_len = f.read(8)
                    if len(raw_len) < 8:
                        continue
                    hlen = struct.unpack("<Q", raw_len)[0]
                    hdr = json.loads(f.read(hlen))
                    base_off = 8 + int(hlen)
                matched_prefix: str | None = None
                for pref in _PLE_KEY_PREFIXES:
                    if f"{pref}.weight" in hdr:
                        matched_prefix = pref
                        break
                if matched_prefix is None:
                    continue
                shard_out_dt = out_dt
                if existing_emb is None:
                    dt_tag = str(hdr.get(f"{matched_prefix}.scales", hdr.get(f"{matched_prefix}.weight", {})).get("dtype", ""))
                    if dt_tag == "F16":
                        shard_out_dt = mx.float16
                return cls(
                    shard_path=sp,
                    header=hdr,
                    data_base_offset=base_off,
                    prefix=matched_prefix,
                    group_size=gs,
                    bits=bits,
                    out_dtype=shard_out_dt,
                )
            except Exception:
                continue
        return None

    def _to_mx_tensor(self, arr_np: np.ndarray, raw_dt: str, target_dt: mx.Dtype) -> mx.array:
        t = mx.array(np.ascontiguousarray(arr_np))
        if raw_dt == "BF16":
            return mx.view(t, mx.bfloat16)
        return t.astype(target_dt) if t.dtype != target_dt else t

    def _gather_numpy_rows(self, ids_np: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        w_rows = np.ascontiguousarray(self._w_view[ids_np])
        if self._is_quantized:
            sc_rows = np.ascontiguousarray(self._sc_view[ids_np])
            bi_rows = np.ascontiguousarray(self._bi_view[ids_np])
            return w_rows, sc_rows, bi_rows
        return w_rows, None, None

    def prefetch_async(self, ids_list: list[int] | np.ndarray) -> None:
        """Schedule asynchronous ARMv9 P-core `mmap` page gather ahead of GPU execution (`0.0 ms` GPU stall)."""
        from concurrent.futures import ThreadPoolExecutor

        pool = getattr(self, "_amx_pool", None)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="silicon_amx_ple")
            object.__setattr__(self, "_amx_pool", pool)
        arr = np.asarray(ids_list, dtype=np.int64)
        key = tuple(int(x) for x in arr.reshape(-1).tolist()) if arr.size <= 32 else None
        fut = pool.submit(self._gather_numpy_rows, arr)
        object.__setattr__(self, "_prefetched_ple", (key, arr.shape, fut))

    def __call__(self, input_ids: mx.array) -> mx.array:
        pf = getattr(self, "_prefetched_ple", None)
        ids_np = np.asarray(input_ids, dtype=np.int64)
        if pf is not None:
            object.__setattr__(self, "_prefetched_ple", None)
            pf_key, pf_shape, fut = pf
            cur_key = tuple(int(x) for x in ids_np.reshape(-1).tolist()) if ids_np.size <= 32 else None
            if pf_key is not None and pf_key == cur_key and pf_shape == ids_np.shape:
                w_rows, sc_rows, bi_rows = fut.result()
                if self._is_quantized:
                    wq = mx.array(w_rows)
                    sq = self._to_mx_tensor(sc_rows, self._sc_raw_dtype, self._sc_mx_dtype)
                    bq = self._to_mx_tensor(bi_rows, self._bi_raw_dtype, self._bi_mx_dtype)
                    return self._deq_fn(wq, sq, bq)
                return self._to_mx_tensor(w_rows, self._w_raw_dtype, self._out_dtype)

        w_rows, sc_rows, bi_rows = self._gather_numpy_rows(ids_np)
        if self._is_quantized:
            wq = mx.array(w_rows)
            sq = self._to_mx_tensor(sc_rows, self._sc_raw_dtype, self._sc_mx_dtype)
            bq = self._to_mx_tensor(bi_rows, self._bi_raw_dtype, self._bi_mx_dtype)
            return self._deq_fn(wq, sq, bq)
        return self._to_mx_tensor(w_rows, self._w_raw_dtype, self._out_dtype)

    def close(self) -> None:
        pool = getattr(self, "_amx_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=False)
            except Exception:
                pass
            object.__setattr__(self, "_amx_pool", None)
        mm = getattr(self, "_mm", None)
        f_obj = getattr(self, "_file", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            object.__setattr__(self, "_mm", None)
        if f_obj is not None:
            try:
                f_obj.close()
            except Exception:
                pass
            object.__setattr__(self, "_file", None)

    def __del__(self) -> None:
        self.close()


def _system_uma_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        return 0


def bind_host_mapped_ple(model: Any, model_dir: str | Path | None, *, force: bool = False) -> int:
    """Replace `embed_tokens_per_layer` on Gemma-4 models with zero-wired `SiliconHostMappedPLE`.

    Controlled by `SILICON_PLE_MODE=auto|mmap|gpu` (and `SILICON_PLE_MMAP=1` / `SILICON_DISABLE_PLE_MMAP=1`):
      - `mmap` (or `force=True` or `SILICON_PLE_MMAP=1`): always offloads PLE via `mmap` (`-1,260 MiB` wired GPU RAM).
      - `gpu` (or `SILICON_DISABLE_PLE_MMAP=1`): keeps PLE in GPU memory for 100% zero-sync GPU stream pipelining.
      - `auto` (default): offloads PLE via `mmap` automatically on `<= 24 GiB` edge/laptop UMA devices, and keeps
        zero-sync GPU PLE on `>= 32 GiB` workstation/studio UMA for maximum MTP & double-buffered decode throughput.
    """
    if not model_dir or os.environ.get("SILICON_DISABLE_PLE_MMAP", "0") == "1":
        return 0
    mode = os.environ.get("SILICON_PLE_MODE", "auto").strip().lower()
    if os.environ.get("SILICON_PLE_MMAP", "0") == "1":
        mode = "mmap"
    if not force:
        if mode == "gpu":
            return 0
        if mode == "auto":
            uma_b = _system_uma_bytes()
            if uma_b > 26 * (1024 ** 3):
                return 0
    inner = getattr(model, "model", model)
    target_m = getattr(inner, "language_model", inner)
    if target_m is None or not hasattr(target_m, "embed_tokens_per_layer"):
        return 0
    cur_ple = getattr(target_m, "embed_tokens_per_layer", None)
    if cur_ple is None:
        return 0
    if isinstance(cur_ple, SiliconHostMappedPLE):
        return int(cur_ple.offloaded_bytes)

    mapped = SiliconHostMappedPLE.from_model_dir(model_dir, existing_emb=cur_ple)
    if mapped is None:
        return 0
    target_m.embed_tokens_per_layer = mapped
    del cur_ple
    return int(mapped.offloaded_bytes)
