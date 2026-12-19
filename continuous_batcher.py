"""Production Multi-User Continuous Batching + Radix Prefix Cache + PolarQuant KV for Apple Silicon MLX.

Provides:
  1. `RadixPrefixCache`: Token-level compressed radix trie (Patricia tree) storing reusable
     per-layer KV tensors (`FP16/BF16` or `3.765x` DoubleKV `PolarQuant`) for shared system
     prompts, RAG documents, and multi-turn chat histories with strict LRU eviction bounded
     by `max_mb` (`--prefix-cache-mb`).
  2. `BatchPolarQuantKVCache`: Batched left-padded PolarQuant KV cache implementing the full
     `mlx_lm.models.cache.BatchKVCache` interface (`update_and_fetch`, `make_mask`, `filter`,
     `extend`, `extract`, `merge`) with exact attention masking and `3.765x` KV compression.
  3. `ContinuousBatchScheduler`: Iteration-level continuous batching engine for MLX-LM models
     with dynamic admission, exact left-padded batched decode (`B = 1..max_batch_size`),
     immediate per-sequence retirement (EOS or `max_tokens`), `RadixPrefixCache` integration,
     and `MiniMeshDVFSKeepalive` `< 6 ms` DVFS guard integration.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Iterable, Sequence

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache, create_causal_mask


def _infer_model_head_dim(model: Any) -> int:
    """Best-effort detection of attention `head_dim` from an MLX-LM model."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", [])
    if layers:
        attn = getattr(layers[0], "self_attn", None)
        if attn is not None:
            hd = getattr(attn, "head_dim", None)
            if hd is not None:
                return int(hd)
            args = getattr(model, "args", None)
            if args is not None:
                if getattr(args, "head_dim", None) is not None:
                    return int(args.head_dim)
                if getattr(args, "hidden_size", None) and getattr(args, "num_attention_heads", None):
                    return int(args.hidden_size) // int(args.num_attention_heads)
    return 0


def _longest_common_prefix(a: tuple[int, ...], b: Sequence[int], b_start: int, b_end: int) -> int:
    limit = min(len(a), b_end - b_start)
    i = 0
    while i < limit and a[i] == b[b_start + i]:
        i += 1
    return i


# ---------------------------------------------------------------------------
# 1. Batched DoubleKV PolarQuant KV Cache (3.765x compression, head_dim=128)
# ---------------------------------------------------------------------------
class BatchPolarQuantKVCache:
    """Left-padded batched PolarQuant KV cache (`3.765x` compression for `head_dim=128`).

    Drop-in batched equivalent of `mlx_lm.models.cache.BatchKVCache` storing compressed
    `(k_packed, k_meta, v_packed, v_meta)` buffers while preserving exact `left_padding`,
    per-sequence RoPE `offset`, `make_mask`, `filter`, `extend`, `extract`, and `merge`.
    """

    step: int = 256

    def __init__(self, left_padding: list[int], head_dim: int = 128) -> None:
        from basert_metal4_moe import get_polar_signs

        assert head_dim == 128, f"BatchPolarQuantKVCache requires head_dim=128 (got {head_dim})"
        self.head_dim = head_dim
        self.signs = get_polar_signs(head_dim)
        self.k_packed: mx.array | None = None
        self.k_meta: mx.array | None = None
        self.v_packed: mx.array | None = None
        self.v_meta: mx.array | None = None
        self._dtype: mx.Dtype = mx.float16
        self.left_padding = mx.array(left_padding, dtype=mx.int32)
        self.offset = mx.array([-int(l) for l in left_padding], dtype=mx.int32)
        self._idx: int = 0

    def update(self, keys: mx.array, values: mx.array) -> None:
        """Compress & append `[B, H_kv, L, 128]` into PolarQuant buffers without dequantizing."""
        from basert_metal4_moe import polarquant_compress_metal

        self._dtype = keys.dtype
        prev = self._idx
        l_new = int(keys.shape[2])
        if self.k_packed is None or (prev + l_new) > int(self.k_packed.shape[2]):
            bsz, h_kv, _, _ = keys.shape
            n_steps = (self.step + l_new - 1) // self.step
            add_len = n_steps * self.step
            kp_new = mx.zeros((bsz, h_kv, add_len, 32), dtype=mx.uint16)
            km_new = mx.zeros((bsz, h_kv, add_len, 2), dtype=mx.float16)
            vp_new = mx.zeros((bsz, h_kv, add_len, 32), dtype=mx.uint16)
            vm_new = mx.zeros((bsz, h_kv, add_len, 2), dtype=mx.float16)
            if self.k_packed is not None:
                if prev % self.step != 0:
                    self.k_packed = self.k_packed[..., :prev, :]
                    self.k_meta = self.k_meta[..., :prev, :]
                    self.v_packed = self.v_packed[..., :prev, :]
                    self.v_meta = self.v_meta[..., :prev, :]
                self.k_packed = mx.concatenate([self.k_packed, kp_new], axis=2)
                self.k_meta = mx.concatenate([self.k_meta, km_new], axis=2)
                self.v_packed = mx.concatenate([self.v_packed, vp_new], axis=2)
                self.v_meta = mx.concatenate([self.v_meta, vm_new], axis=2)
            else:
                self.k_packed, self.k_meta = kp_new, km_new
                self.v_packed, self.v_meta = vp_new, vm_new

        kp, km = polarquant_compress_metal(keys, self.signs)
        vp, vm = polarquant_compress_metal(values, self.signs)
        self.offset = self.offset + l_new
        self._idx += l_new
        self.k_packed[..., prev : self._idx, :] = kp
        self.k_meta[..., prev : self._idx, :] = km
        self.v_packed[..., prev : self._idx, :] = vp
        self.v_meta[..., prev : self._idx, :] = vm

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self.update(keys, values)
        return self.keys_and_values()

    def fused_sdpa(self, queries: mx.array, scale: float, mask: Any = None) -> mx.array:
        """Single-pass fused Metal PolarQuant decode attention (`L_q == 1`) honoring left_padding!"""
        from basert_metal4_moe import polarquant_sdpa_decode_metal

        assert self.k_packed is not None and self.k_meta is not None
        assert self.v_packed is not None and self.v_meta is not None
        if int(queries.shape[2]) == 1:
            return polarquant_sdpa_decode_metal(
                queries,
                self.k_packed,
                self.k_meta,
                self.v_packed,
                self.v_meta,
                self._idx,
                scale,
                self.signs,
                left_padding=self.left_padding,
            )
        k, v = self.keys_and_values()
        return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=mask)

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        from basert_metal4_moe import polarquant_dequant_metal

        assert self.k_packed is not None and self.k_meta is not None
        assert self.v_packed is not None and self.v_meta is not None
        k = polarquant_dequant_metal(
            self.k_packed[..., : self._idx, :],
            self.k_meta[..., : self._idx, :],
            self.signs,
            out_dtype=self._dtype,
        )
        v = polarquant_dequant_metal(
            self.v_packed[..., : self._idx, :],
            self.v_meta[..., : self._idx, :],
            self.signs,
            out_dtype=self._dtype,
        )
        return k, v

    def make_mask(self, N: int, return_array: bool = False, **kwargs: Any) -> mx.array:
        return create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )

    def filter(self, batch_indices: mx.array) -> None:
        if self.k_packed is not None:
            self.k_packed = self.k_packed[batch_indices]
            self.k_meta = self.k_meta[batch_indices]
            self.v_packed = self.v_packed[batch_indices]
            self.v_meta = self.v_meta[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]

        min_left_pad = min(self.left_padding.tolist())
        if min_left_pad > 0:
            if self.k_packed is not None:
                self.k_packed = self.k_packed[..., min_left_pad:, :]
                self.k_meta = self.k_meta[..., min_left_pad:, :]
                self.v_packed = self.v_packed[..., min_left_pad:, :]
                self.v_meta = self.v_meta[..., min_left_pad:, :]
            self._idx -= min_left_pad
            self.left_padding = self.left_padding - min_left_pad

    def extend(self, other: BatchPolarQuantKVCache) -> None:
        if self.k_packed is None and other.k_packed is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        L1 = int(self.k_packed.shape[2]) if self.k_packed is not None else 0
        L2 = int(other.k_packed.shape[2]) if other.k_packed is not None else 0
        ref = self.k_packed if self.k_packed is not None else other.k_packed
        assert ref is not None
        H = int(ref.shape[1])
        max_size = max(L1, L2)

        def _pad(c: BatchPolarQuantKVCache) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
            kp, km, vp, vm = c.k_packed, c.k_meta, c.v_packed, c.v_meta
            if kp is None:
                bc = int(c.offset.shape[0])
                kp = mx.zeros((bc, H, 0, 32), dtype=mx.uint16)
                km = mx.zeros((bc, H, 0, 2), dtype=mx.float16)
                vp = mx.zeros((bc, H, 0, 32), dtype=mx.uint16)
                vm = mx.zeros((bc, H, 0, 2), dtype=mx.float16)
            left = max_idx - c._idx
            right = max_size - int(kp.shape[2]) - left
            if right < 0:
                kp = kp[..., :right, :]
                km = km[..., :right, :]
                vp = vp[..., :right, :]
                vm = vm[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad_spec = [(0, 0), (0, 0), (left, right), (0, 0)]
                kp = mx.pad(kp, pad_spec)
                km = mx.pad(km, pad_spec)
                vp = mx.pad(vp, pad_spec)
                vm = mx.pad(vm, pad_spec)
            return kp, km, vp, vm, c.offset, c.left_padding + left

        p1 = _pad(self)
        p2 = _pad(other)
        self.k_packed = mx.concatenate([p1[0], p2[0]], axis=0)
        self.k_meta = mx.concatenate([p1[1], p2[1]], axis=0)
        self.v_packed = mx.concatenate([p1[2], p2[2]], axis=0)
        self.v_meta = mx.concatenate([p1[3], p2[3]], axis=0)
        self.offset = mx.concatenate([p1[4], p2[4]], axis=0)
        self.left_padding = mx.concatenate([p1[5], p2[5]], axis=0)
        self._idx = max_idx

    def extract(self, idx: int) -> KVCache:
        from basert_metal4_moe import polarquant_dequant_metal

        mx.eval(self.left_padding)
        padding = int(self.left_padding.tolist()[idx])
        assert self.k_packed is not None and self.k_meta is not None
        assert self.v_packed is not None and self.v_meta is not None
        kp = self.k_packed[idx : idx + 1, :, padding : self._idx, :]
        km = self.k_meta[idx : idx + 1, :, padding : self._idx, :]
        vp = self.v_packed[idx : idx + 1, :, padding : self._idx, :]
        vm = self.v_meta[idx : idx + 1, :, padding : self._idx, :]
        cache = KVCache()
        cache.keys = mx.contiguous(polarquant_dequant_metal(kp, km, self.signs, out_dtype=self._dtype))
        cache.values = mx.contiguous(polarquant_dequant_metal(vp, vm, self.signs, out_dtype=self._dtype))
        cache.offset = int(cache.keys.shape[2])
        return cache

    @classmethod
    def merge(cls, caches: list[KVCache]) -> BatchPolarQuantKVCache:
        from basert_metal4_moe import polarquant_compress_metal

        lengths = [int(c.size()) for c in caches]
        max_length = max(lengths)
        if max_length == 0:
            return cls([0] * len(caches))

        padding = [max_length - l for l in lengths]
        B = len(caches)
        first_non_empty = next(c for c in caches if c.keys is not None)
        H = int(first_non_empty.keys.shape[1])
        dt = first_non_empty.keys.dtype

        batch_cache = cls(padding, head_dim=128)
        batch_cache._dtype = dt
        kp = mx.zeros((B, H, max_length, 32), dtype=mx.uint16)
        km = mx.zeros((B, H, max_length, 2), dtype=mx.float16)
        vp = mx.zeros((B, H, max_length, 32), dtype=mx.uint16)
        vm = mx.zeros((B, H, max_length, 2), dtype=mx.float16)

        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None or c.offset == 0:
                continue
            c_kp, c_km = polarquant_compress_metal(c.keys[..., : c.offset, :], batch_cache.signs)
            c_vp, c_vm = polarquant_compress_metal(c.values[..., : c.offset, :], batch_cache.signs)
            kp[i : i + 1, :, p : p + c.offset, :] = c_kp
            km[i : i + 1, :, p : p + c.offset, :] = c_km
            vp[i : i + 1, :, p : p + c.offset, :] = c_vp
            vm[i : i + 1, :, p : p + c.offset, :] = c_vm

        batch_cache.k_packed = kp
        batch_cache.k_meta = km
        batch_cache.v_packed = vp
        batch_cache.v_meta = vm
        batch_cache.offset = batch_cache.offset + max_length
        batch_cache._idx = max_length
        return batch_cache

    def size(self) -> int:
        return self._idx

    def empty(self) -> bool:
        return self.k_packed is None

    @property
    def nbytes(self) -> int:
        if self.k_packed is None or self.k_meta is None or self.v_packed is None or self.v_meta is None:
            return 0
        return int(self.k_packed.nbytes + self.k_meta.nbytes + self.v_packed.nbytes + self.v_meta.nbytes)

    @property
    def compression_ratio(self) -> float:
        return 256.0 / 68.0


# ---------------------------------------------------------------------------
# 2. Token-Level Radix Prefix Cache (Patricia Trie + LRU Eviction + PolarQuant)
# ---------------------------------------------------------------------------
class _RadixNode:
    __slots__ = ("tokens", "parent", "children", "kv_layers", "nbytes", "last_access")

    def __init__(
        self,
        tokens: tuple[int, ...],
        parent: _RadixNode | None = None,
        kv_layers: list[Any] | None = None,
        nbytes: int = 0,
        last_access: int = 0,
    ) -> None:
        self.tokens: tuple[int, ...] = tokens
        self.parent: _RadixNode | None = parent
        self.children: dict[int, _RadixNode] = {}
        self.kv_layers: list[Any] | None = kv_layers
        self.nbytes: int = nbytes
        self.last_access: int = last_access


class RadixPrefixCache:
    """Token-level compressed Radix Trie (Patricia tree) KV prefix cache with LRU eviction.

    Stores reusable per-layer KV tensors (either exact `FP16/BF16` or `3.765x` DoubleKV
    `PolarQuant` when `kv_quant="polar"` and `head_dim == 128`) bounded strictly by `max_mb`.
    """

    def __init__(
        self,
        *,
        max_mb: float = 2048.0,
        kv_quant: str = "none",
        head_dim: int = 128,
    ) -> None:
        if kv_quant not in ("none", "polar"):
            raise ValueError(f"kv_quant must be 'none' or 'polar' (got {kv_quant!r})")
        self.max_mb = max(0.0, float(max_mb))
        self.max_bytes = int(self.max_mb * 1024.0 * 1024.0)
        self.head_dim = int(head_dim)
        self.use_polar = bool(kv_quant == "polar" and self.head_dim == 128)
        self.kv_quant = "polar" if self.use_polar else "none"
        self._signs = None
        if self.use_polar:
            from basert_metal4_moe import get_polar_signs

            self._signs = get_polar_signs(128)

        self._lock = threading.Lock()
        self._root = _RadixNode(tokens=(), parent=None, kv_layers=None, nbytes=0, last_access=0)
        self._clock: int = 0
        self._current_bytes: int = 0
        self._num_nodes: int = 0
        self._evictions: int = 0

        # Telemetry counters
        self._total_lookups: int = 0
        self._total_hits: int = 0
        self._total_prompt_tokens: int = 0
        self._total_cached_tokens: int = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _encode_slice(
        self,
        layer_kvs: list[tuple[mx.array, mx.array]],
        start: int,
        end: int,
    ) -> tuple[list[Any], int]:
        """Slice `[start:end]` per layer and optionally PolarQuant-compress."""
        encoded: list[Any] = []
        total_bytes = 0
        if self.use_polar:
            from basert_metal4_moe import polarquant_compress_metal

            for k, v in layer_kvs:
                ks = mx.contiguous(k[:, :, start:end, :])
                vs = mx.contiguous(v[:, :, start:end, :])
                kp, km = polarquant_compress_metal(ks, self._signs)
                vp, vm = polarquant_compress_metal(vs, self._signs)
                mx.eval(kp, km, vp, vm)
                encoded.append((kp, km, vp, vm, ks.dtype))
                total_bytes += int(kp.nbytes + km.nbytes + vp.nbytes + vm.nbytes)
        else:
            for k, v in layer_kvs:
                ks = mx.contiguous(k[:, :, start:end, :])
                vs = mx.contiguous(v[:, :, start:end, :])
                mx.eval(ks, vs)
                encoded.append((ks, vs))
                total_bytes += int(ks.nbytes + vs.nbytes)
        return encoded, total_bytes

    def _slice_stored(self, kv_layers: list[Any], start: int, end: int) -> tuple[list[Any], int]:
        """Slice an already-encoded node's `kv_layers` into `[start:end]`."""
        out: list[Any] = []
        total_bytes = 0
        if self.use_polar:
            for kp, km, vp, vm, dt in kv_layers:
                kps = mx.contiguous(kp[:, :, start:end, :])
                kms = mx.contiguous(km[:, :, start:end, :])
                vps = mx.contiguous(vp[:, :, start:end, :])
                vms = mx.contiguous(vm[:, :, start:end, :])
                out.append((kps, kms, vps, vms, dt))
                total_bytes += int(kps.nbytes + kms.nbytes + vps.nbytes + vms.nbytes)
        else:
            for k, v in kv_layers:
                ks = mx.contiguous(k[:, :, start:end, :])
                vs = mx.contiguous(v[:, :, start:end, :])
                out.append((ks, vs))
                total_bytes += int(ks.nbytes + vs.nbytes)
        return out, total_bytes

    def _decode_segment(self, kv_layers: list[Any], length: int) -> list[tuple[mx.array, mx.array]]:
        """Decode (or zero-copy slice) the first `length` tokens of a node's `kv_layers`."""
        out: list[tuple[mx.array, mx.array]] = []
        if self.use_polar:
            from basert_metal4_moe import polarquant_dequant_metal

            for kp, km, vp, vm, dt in kv_layers:
                k = polarquant_dequant_metal(kp[:, :, :length, :], km[:, :, :length, :], self._signs, out_dtype=dt)
                v = polarquant_dequant_metal(vp[:, :, :length, :], vm[:, :, :length, :], self._signs, out_dtype=dt)
                out.append((k, v))
        else:
            for k, v in kv_layers:
                if length == int(k.shape[2]):
                    out.append((k, v))
                else:
                    out.append((k[:, :, :length, :], v[:, :, :length, :]))
        return out

    def match_prefix(
        self,
        prompt_ids: Sequence[int],
        *,
        leave_one_token: bool = True,
        record_stats: bool = True,
    ) -> tuple[int, list[KVCache] | None]:
        """Find longest cached prefix of `prompt_ids` and return `(matched_len, prefix_caches)`.

        When `leave_one_token=True` (default for prefill), matches at most `len(prompt_ids) - 1`
        tokens so the final prompt token is always evaluated to produce exact next-token logits.
        Returned `KVCache` instances have exact length `matched_len` (no shared mutable buffers).
        """
        prompt_len = len(prompt_ids)
        max_match = max(0, prompt_len - 1) if leave_one_token else prompt_len

        with self._lock:
            if record_stats:
                self._total_lookups += 1
                self._total_prompt_tokens += prompt_len

            if self.max_bytes <= 0 or max_match <= 0:
                return 0, None

            node = self._root
            pos = 0
            segments: list[list[tuple[mx.array, mx.array]]] = []

            while pos < max_match:
                child = node.children.get(prompt_ids[pos])
                if child is None:
                    break
                common = _longest_common_prefix(child.tokens, prompt_ids, pos, max_match)
                if common == 0:
                    break
                child.last_access = self._tick()
                assert child.kv_layers is not None
                segments.append(self._decode_segment(child.kv_layers, common))
                pos += common
                if common < len(child.tokens):
                    break
                node = child

            if pos == 0:
                return 0, None

            if record_stats:
                self._total_hits += 1
                self._total_cached_tokens += pos

            n_layers = len(segments[0])
            caches: list[KVCache] = []
            for l_idx in range(n_layers):
                c = KVCache()
                if len(segments) == 1:
                    k_seg, v_seg = segments[0][l_idx]
                    # Exact-sized contiguous tensors so KVCache.update_and_fetch never mutates trie storage.
                    c.keys = mx.contiguous(k_seg)
                    c.values = mx.contiguous(v_seg)
                else:
                    c.keys = mx.concatenate([seg[l_idx][0] for seg in segments], axis=2)
                    c.values = mx.concatenate([seg[l_idx][1] for seg in segments], axis=2)
                c.offset = pos
                caches.append(c)
            return pos, caches

    def insert(
        self,
        token_ids: Sequence[int],
        layer_kvs: list[tuple[mx.array, mx.array]],
    ) -> int:
        """Insert `(token_ids, layer_kvs)` into the radix trie, splitting edges and LRU-evicting as needed.

        Returns the number of newly cached tokens inserted.
        """
        seq_len = len(token_ids)
        if self.max_bytes <= 0 or seq_len == 0 or not layer_kvs:
            return 0

        with self._lock:
            node = self._root
            pos = 0
            inserted_tokens = 0

            while pos < seq_len:
                first_tok = int(token_ids[pos])
                child = node.children.get(first_tok)
                if child is None:
                    encoded, nbytes = self._encode_slice(layer_kvs, pos, seq_len)
                    if nbytes > self.max_bytes:
                        # Single segment exceeds total cache budget; skip to stay strictly bounded.
                        return inserted_tokens
                    new_node = _RadixNode(
                        tokens=tuple(int(t) for t in token_ids[pos:seq_len]),
                        parent=node,
                        kv_layers=encoded,
                        nbytes=nbytes,
                        last_access=self._tick(),
                    )
                    node.children[first_tok] = new_node
                    self._current_bytes += nbytes
                    self._num_nodes += 1
                    inserted_tokens += seq_len - pos
                    self._evict_if_needed(protected=new_node)
                    break

                common = _longest_common_prefix(child.tokens, token_ids, pos, seq_len)
                if common == len(child.tokens):
                    child.last_access = self._tick()
                    pos += common
                    node = child
                    continue

                # Split `child` at `common`: `mid` holds `[:common]`, `child` keeps `[common:]`.
                assert child.kv_layers is not None
                mid_kv, mid_bytes = self._slice_stored(child.kv_layers, 0, common)
                rem_kv, rem_bytes = self._slice_stored(child.kv_layers, common, len(child.tokens))
                old_bytes = child.nbytes

                mid = _RadixNode(
                    tokens=child.tokens[:common],
                    parent=node,
                    kv_layers=mid_kv,
                    nbytes=mid_bytes,
                    last_access=self._tick(),
                )
                child.tokens = child.tokens[common:]
                child.kv_layers = rem_kv
                child.nbytes = rem_bytes
                child.parent = mid

                node.children[mid.tokens[0]] = mid
                mid.children[child.tokens[0]] = child
                self._current_bytes += (mid_bytes + rem_bytes) - old_bytes
                self._num_nodes += 1

                pos += common
                node = mid

            return inserted_tokens

    def _evict_if_needed(self, protected: _RadixNode | None = None) -> None:
        """Evict least-recently-used leaf nodes until `self._current_bytes <= self.max_bytes`."""
        while self._current_bytes > self.max_bytes:
            victim: _RadixNode | None = None
            stack = list(self._root.children.values())
            while stack:
                cur = stack.pop()
                if cur.children:
                    stack.extend(cur.children.values())
                else:
                    if cur is protected:
                        continue
                    if victim is None or cur.last_access < victim.last_access:
                        victim = cur
            if victim is None or victim.parent is None:
                break
            del victim.parent.children[victim.tokens[0]]
            victim.parent = None
            victim.kv_layers = None
            self._current_bytes = max(0, self._current_bytes - victim.nbytes)
            self._num_nodes = max(0, self._num_nodes - 1)
            self._evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._root.children.clear()
            self._current_bytes = 0
            self._num_nodes = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            hit_pct = (
                (100.0 * self._total_cached_tokens / float(self._total_prompt_tokens))
                if self._total_prompt_tokens > 0
                else 0.0
            )
            return {
                "enabled": self.max_bytes > 0,
                "kv_quant": self.kv_quant,
                "compression_ratio": round(256.0 / 68.0 if self.use_polar else 1.0, 3),
                "max_mb": round(self.max_mb, 2),
                "current_mb": round(self._current_bytes / (1024.0 * 1024.0), 3),
                "current_bytes": int(self._current_bytes),
                "num_nodes": int(self._num_nodes),
                "evictions": int(self._evictions),
                "total_lookups": int(self._total_lookups),
                "total_hits": int(self._total_hits),
                "total_prompt_tokens": int(self._total_prompt_tokens),
                "total_cached_tokens": int(self._total_cached_tokens),
                "hit_rate_pct": round(hit_pct, 2),
            }


# ---------------------------------------------------------------------------
# 3. Iteration-Level Continuous Batching Scheduler
# ---------------------------------------------------------------------------
@dataclass
class BatchRequestResult:
    """Completed generation result & per-request telemetry from `ContinuousBatchScheduler`."""

    generated_ids: list[int]
    finish_reason: str
    prompt_tokens: int
    prefix_matched_tokens: int
    prefix_cache_hit_pct: float
    ttft_seconds: float
    prefill_seconds: float
    decode_seconds: float
    total_seconds: float
    decode_tok_per_sec: float
    active_batch_size: int
    peak_batch_size: int
    active_kv_mib: float
    kv_quant: str
    kv_compression_ratio: float
    gpu_watts: float
    gpu_joules: float
    gpu_mj_per_token: float


@dataclass
class _ActiveRequest:
    request_id: int
    prompt_ids: list[int]
    max_tokens: int
    submit_ts: float
    future: Future[BatchRequestResult]
    prefix_matched_tokens: int = 0
    prefill_seconds: float = 0.0
    ttft_seconds: float = 0.0
    decode_start_ts: float = 0.0
    generated_ids: list[int] = field(default_factory=list)
    last_token: int = 0
    peak_batch_size: int = 1
    decode_steps: int = 0
    batch_size_sum: int = 0
    accum_joules: float = 0.0


class ContinuousBatchScheduler:
    """True iteration-level continuous batching engine for MLX-LM models.

    Features:
      - Async request admission (`submit(prompt_ids, max_tokens) -> Future[BatchRequestResult]`).
      - Zero-recompute shared-prefix prefill via `RadixPrefixCache` (FP16 or 3.765x PolarQuant).
      - Dynamic left-padded batched decode (`B = 1..max_batch_size`) using exact causal +
        left-padding attention masks (`BatchKVCache` or `BatchPolarQuantKVCache`) for 100%
        greedy token parity with single-stream `B=1` decode.
      - Immediate per-sequence retirement (EOS or `max_tokens`) and immediate admission of
        waiting requests on the very next iteration.
      - `MiniMeshDVFSKeepalive` integration via shared `gpu_lock` so bursty traffic stays
        strictly `< 6 ms` DVFS-warm.
    """

    def __init__(
        self,
        model: Any,
        eos_ids: Iterable[int] = (),
        *,
        max_batch_size: int = 32,
        prefix_cache_mb: float = 2048.0,
        kv_quant: str = "none",
        cache_completions: bool = True,
        gpu_lock: threading.Lock | None = None,
        dvfs_keepalive: Any | None = None,
        telemetry_monitor: Any | None = None,
    ) -> None:
        if kv_quant not in ("none", "polar"):
            raise ValueError(f"kv_quant must be 'none' or 'polar' (got {kv_quant!r})")
        self.model = model
        self.eos_ids: set[int] = {int(t) for t in eos_ids}
        self.max_batch_size = max(1, int(max_batch_size))
        self.cache_completions = bool(cache_completions)

        self._head_dim = _infer_model_head_dim(model)
        self.use_polar = bool(kv_quant == "polar" and self._head_dim == 128)
        self.kv_quant = "polar" if self.use_polar else "none"
        self.kv_compression_ratio = (256.0 / 68.0) if self.use_polar else 1.0
        if self.use_polar:
            from basert_metal4_moe import patch_attention_with_polarquant

            patch_attention_with_polarquant(self.model)

        self.prefix_cache = RadixPrefixCache(
            max_mb=prefix_cache_mb,
            kv_quant=self.kv_quant,
            head_dim=self._head_dim if self._head_dim > 0 else 128,
        )

        self._gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()
        self._dvfs = dvfs_keepalive
        self._monitor = telemetry_monitor

        self._queue_lock = threading.Lock()
        self._waiting: deque[_ActiveRequest] = deque()
        self._work_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._next_req_id = 0

        self._batch_caches: list[Any] | None = None
        self._active: list[_ActiveRequest] = []
        self._mon_window_open: bool = False
        self._mon_window_start: float = 0.0
        self._mon_sample_interval_s: float = 1.0

        # Live scheduler stats
        self._stats_lock = threading.Lock()
        self._active_batch_size: int = 0
        self._peak_batch_size: int = 0
        self._total_requests: int = 0
        self._total_decode_steps: int = 0
        self._total_generated_tokens: int = 0
        self._total_decode_seconds: float = 0.0
        self._last_step_agg_tps: float = 0.0
        self._last_gpu_watts: float = 0.0
        self._last_active_kv_mib: float = 0.0
        self._cumulative_gpu_joules: float = 0.0

        # Materialize all model parameters and lazy non-parameter buffers (e.g., RoPE `_freqs`)
        # on the creating thread before spawning the scheduler thread so no lazy graphs remain
        # bound to `Stream(gpu, 0)` on another thread.
        if hasattr(self.model, "parameters"):
            mx.eval(self.model.parameters())
        try:
            _warm = self.model(mx.array([[0]], dtype=mx.int32))
            mx.eval(_warm)
        except Exception:
            pass
        mx.synchronize()

        self._thread = threading.Thread(
            target=self._scheduler_loop,
            name="ContinuousBatchScheduler",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        prompt_ids: list[int],
        max_tokens: int = 256,
    ) -> Future[BatchRequestResult]:
        """Enqueue a prompt for continuous batched generation and return a `Future`."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        max_new = max(1, int(max_tokens))
        fut: Future[BatchRequestResult] = Future()
        with self._queue_lock:
            self._next_req_id += 1
            req = _ActiveRequest(
                request_id=self._next_req_id,
                prompt_ids=list(int(t) for t in prompt_ids),
                max_tokens=max_new,
                submit_ts=time.perf_counter(),
                future=fut,
            )
            self._waiting.append(req)
        if self._dvfs is not None:
            self._dvfs.notify_request_start()
        self._work_evt.set()
        return fut

    def _prefill_request(self, req: _ActiveRequest) -> tuple[list[KVCache], bool]:
        """Prefill a newly admitted request using `RadixPrefixCache`, returning `(caches, finished)`."""
        t0 = time.perf_counter()
        matched_len, prefix_caches = self.prefix_cache.match_prefix(
            req.prompt_ids, leave_one_token=True, record_stats=True
        )
        req.prefix_matched_tokens = matched_len
        suffix_ids = req.prompt_ids[matched_len:]

        layers = getattr(getattr(self.model, "model", self.model), "layers", [])
        if prefix_caches is not None:
            req_caches = prefix_caches
        else:
            req_caches = [KVCache() for _ in layers]

        x = mx.array([suffix_ids], dtype=mx.int32)
        logits = self.model(x, cache=req_caches)
        first_tok_arr = mx.argmax(logits[0, -1])
        mx.eval(first_tok_arr)
        first_tok = int(first_tok_arr.item())
        t1 = time.perf_counter()

        req.prefill_seconds = max(1e-6, t1 - t0)
        req.ttft_seconds = max(1e-6, t1 - req.submit_ts)
        req.decode_start_ts = t1
        req.generated_ids.append(first_tok)
        req.last_token = first_tok

        # Populate RadixPrefixCache immediately so concurrent requests in the same wave hit it!
        if self.prefix_cache.max_bytes > 0:
            prompt_kvs = [
                (c.keys[..., : c.offset, :], c.values[..., : c.offset, :])
                for c in req_caches
                if c.keys is not None and c.values is not None
            ]
            if len(prompt_kvs) == len(req_caches):
                self.prefix_cache.insert(req.prompt_ids, prompt_kvs)

        finished = (first_tok in self.eos_ids) or (len(req.generated_ids) >= req.max_tokens)
        return req_caches, finished

    def _make_batch_caches(self, req_caches_list: list[list[KVCache]]) -> list[Any]:
        n_layers = len(req_caches_list[0])
        cls = BatchPolarQuantKVCache if self.use_polar else BatchKVCache
        return [
            cls.merge([rc[l_idx] for rc in req_caches_list])
            for l_idx in range(n_layers)
        ]

    def _finish_request(
        self,
        req: _ActiveRequest,
        *,
        finish_reason: str,
        active_kv_mib: float,
        gpu_watts: float,
    ) -> None:
        now = time.perf_counter()
        total_s = max(1e-6, now - req.submit_ts)
        decode_tokens = max(0, len(req.generated_ids) - 1)
        decode_s = max(1e-6, now - req.decode_start_ts)
        decode_tps = (decode_tokens / decode_s) if decode_tokens > 0 else (1.0 / req.prefill_seconds)
        avg_bs = (
            max(1, int(round(req.batch_size_sum / float(req.decode_steps))))
            if req.decode_steps > 0
            else max(1, req.peak_batch_size)
        )
        hit_pct = (100.0 * req.prefix_matched_tokens / float(len(req.prompt_ids))) if req.prompt_ids else 0.0
        mj_per_tok = (req.accum_joules * 1000.0) / max(1, len(req.generated_ids))

        res = BatchRequestResult(
            generated_ids=list(req.generated_ids),
            finish_reason=finish_reason,
            prompt_tokens=len(req.prompt_ids),
            prefix_matched_tokens=req.prefix_matched_tokens,
            prefix_cache_hit_pct=round(hit_pct, 2),
            ttft_seconds=req.ttft_seconds,
            prefill_seconds=req.prefill_seconds,
            decode_seconds=decode_s,
            total_seconds=total_s,
            decode_tok_per_sec=decode_tps,
            active_batch_size=avg_bs,
            peak_batch_size=req.peak_batch_size,
            active_kv_mib=active_kv_mib,
            kv_quant=self.kv_quant,
            kv_compression_ratio=self.kv_compression_ratio,
            gpu_watts=gpu_watts,
            gpu_joules=req.accum_joules,
            gpu_mj_per_token=mj_per_tok,
        )
        if not req.future.done():
            req.future.set_result(res)
        with self._stats_lock:
            self._total_requests += 1

    def _current_kv_mib(self) -> float:
        if not self._batch_caches:
            return 0.0
        total_bytes = sum(int(getattr(c, "nbytes", 0)) for c in self._batch_caches)
        return total_bytes / (1024.0 * 1024.0)

    def _mon_begin_if_needed(self) -> None:
        if self._monitor is not None and not self._mon_window_open:
            self._monitor.begin()
            self._mon_window_open = True
            self._mon_window_start = time.perf_counter()

    def _mon_flush(self, *, force: bool = False) -> tuple[float, float]:
        """Flush IOReport telemetry window (only on wave end or >=1s interval to avoid 28ms/step overhead)."""
        if self._monitor is None or not self._mon_window_open:
            return 0.0, self._last_gpu_watts
        now = time.perf_counter()
        if not force and (now - self._mon_window_start) < self._mon_sample_interval_s:
            return 0.0, self._last_gpu_watts
        telem = self._monitor.end()
        self._mon_window_open = False
        j = float(telem.get("gpu_joules", 0.0))
        w = float(telem.get("gpu_watts", 0.0))
        with self._stats_lock:
            self._cumulative_gpu_joules += j
            if w > 0.0:
                self._last_gpu_watts = w
        return j, self._last_gpu_watts

    def _scheduler_loop(self) -> None:
        while not self._stop_evt.is_set():
            if not self._active:
                with self._queue_lock:
                    has_waiting = len(self._waiting) > 0
                if not has_waiting:
                    self._work_evt.wait(timeout=0.005)
                    self._work_evt.clear()
                    continue

            with self._gpu_lock:
                self._mon_begin_if_needed()

                # Phase A: Admit waiting requests up to max_batch_size
                admitted: list[_ActiveRequest] = []
                capacity = self.max_batch_size - len(self._active)
                if capacity > 0:
                    with self._queue_lock:
                        while capacity > 0 and self._waiting:
                            admitted.append(self._waiting.popleft())
                            capacity -= 1

                if admitted:
                    t_adm0 = time.perf_counter()
                    new_active_reqs: list[_ActiveRequest] = []
                    new_active_caches: list[list[KVCache]] = []
                    for req in admitted:
                        try:
                            req_caches, finished = self._prefill_request(req)
                        except Exception as exc:
                            if not req.future.done():
                                req.future.set_exception(exc)
                            continue
                        if finished:
                            kv_mib = sum(
                                int(c.keys.nbytes + c.values.nbytes)
                                for c in req_caches
                                if c.keys is not None and c.values is not None
                            ) / (1024.0 * 1024.0)
                            reason = "stop" if req.last_token in self.eos_ids else "length"
                            _, watts_now = self._mon_flush(force=not self._active and not new_active_reqs)
                            req.accum_joules += watts_now * req.prefill_seconds
                            self._finish_request(
                                req,
                                finish_reason=reason,
                                active_kv_mib=kv_mib,
                                gpu_watts=watts_now,
                            )
                        else:
                            new_active_reqs.append(req)
                            new_active_caches.append(req_caches)
                    adm_s = max(1e-6, time.perf_counter() - t_adm0)
                    if new_active_reqs:
                        est_share = (self._last_gpu_watts * adm_s) / float(len(new_active_reqs))
                        for r in new_active_reqs:
                            r.accum_joules += est_share
                        merged = self._make_batch_caches(new_active_caches)
                        if self._batch_caches is None:
                            self._batch_caches = merged
                        else:
                            for bc, nc in zip(self._batch_caches, merged):
                                bc.extend(nc)
                        self._active.extend(new_active_reqs)

                if not self._active:
                    self._mon_flush(force=True)
                    with self._stats_lock:
                        self._active_batch_size = 0
                        self._last_active_kv_mib = 0.0
                    if self._dvfs is not None:
                        self._dvfs.notify_request_end()
                    continue

                # Phase B: One iteration-level batched decode step across all active requests
                bsz = len(self._active)
                for req in self._active:
                    if bsz > req.peak_batch_size:
                        req.peak_batch_size = bsz
                    req.batch_size_sum += bsz
                    req.decode_steps += 1

                t_step0 = time.perf_counter()
                try:
                    next_tokens = mx.array([[r.last_token] for r in self._active], dtype=mx.int32)
                    logits = self.model(next_tokens, cache=self._batch_caches)
                    tok_arr = mx.argmax(logits[:, -1, :], axis=-1)
                    mx.eval(tok_arr)
                    tok_ids = tok_arr.tolist()
                except Exception as exc:
                    self._mon_flush(force=True)
                    for req in self._active:
                        if not req.future.done():
                            req.future.set_exception(exc)
                    self._active.clear()
                    self._batch_caches = None
                    continue
                t_step1 = time.perf_counter()
                step_s = max(1e-6, t_step1 - t_step0)

                _, step_watts = self._mon_flush(force=False)
                per_req_j = (step_watts * step_s) / float(bsz)
                kv_mib = self._current_kv_mib()

                with self._stats_lock:
                    self._active_batch_size = bsz
                    if bsz > self._peak_batch_size:
                        self._peak_batch_size = bsz
                    self._total_decode_steps += 1
                    self._total_generated_tokens += bsz
                    self._total_decode_seconds += step_s
                    self._last_step_agg_tps = bsz / step_s
                    self._last_active_kv_mib = kv_mib

                # Phase C: Immediate per-sequence retirement
                keep_indices: list[int] = []
                finished_entries: list[tuple[int, _ActiveRequest, str]] = []
                for idx, (req, tid) in enumerate(zip(self._active, tok_ids)):
                    tid_int = int(tid)
                    req.generated_ids.append(tid_int)
                    req.last_token = tid_int
                    req.accum_joules += per_req_j
                    is_eos = tid_int in self.eos_ids
                    is_max = len(req.generated_ids) >= req.max_tokens
                    if is_eos or is_max:
                        finished_entries.append((idx, req, "stop" if is_eos else "length"))
                    else:
                        keep_indices.append(idx)

                if finished_entries:
                    # Flush telemetry if batch is about to empty so even short waves report real GPU Watts
                    if not keep_indices:
                        wave_j, wave_w = self._mon_flush(force=True)
                        if wave_w > 0.0:
                            step_watts = wave_w
                            if wave_j > 0.0:
                                share_j = wave_j / float(len(finished_entries))
                                for _, req, _ in finished_entries:
                                    if req.accum_joules <= 0.0:
                                        req.accum_joules = share_j

                    # Optionally cache full prompt+completion for multi-turn chat reuse
                    if self.cache_completions and self.prefix_cache.max_bytes > 0 and self._batch_caches is not None:
                        for idx, req, _ in finished_entries:
                            cached_seq = req.prompt_ids + req.generated_ids[:-1]
                            if len(cached_seq) > len(req.prompt_ids):
                                extracted = [bc.extract(idx) for bc in self._batch_caches]
                                full_kvs = [
                                    (c.keys[..., : c.offset, :], c.values[..., : c.offset, :])
                                    for c in extracted
                                    if c.keys is not None and c.values is not None
                                ]
                                if len(full_kvs) == len(extracted) and int(full_kvs[0][0].shape[2]) == len(cached_seq):
                                    self.prefix_cache.insert(cached_seq, full_kvs)

                    for _, req, reason in finished_entries:
                        self._finish_request(
                            req,
                            finish_reason=reason,
                            active_kv_mib=kv_mib,
                            gpu_watts=step_watts,
                        )

                    if not keep_indices:
                        self._active.clear()
                        self._batch_caches = None
                        with self._stats_lock:
                            self._active_batch_size = 0
                            self._last_active_kv_mib = 0.0
                        if self._dvfs is not None:
                            self._dvfs.notify_request_end()
                    else:
                        keep_mx = mx.array(keep_indices, dtype=mx.int32)
                        assert self._batch_caches is not None
                        for bc in self._batch_caches:
                            bc.filter(keep_mx)
                        self._active = [self._active[i] for i in keep_indices]
                        with self._stats_lock:
                            self._active_batch_size = len(self._active)

    def snapshot(self) -> dict[str, Any]:
        with self._queue_lock:
            waiting = len(self._waiting)
        with self._stats_lock:
            avg_agg_tps = (
                self._total_generated_tokens / self._total_decode_seconds
                if self._total_decode_seconds > 0.0
                else 0.0
            )
            return {
                "enabled": True,
                "max_batch_size": self.max_batch_size,
                "active_batch_size": int(self._active_batch_size),
                "waiting_queue_size": int(waiting),
                "peak_batch_size": int(self._peak_batch_size),
                "total_requests": int(self._total_requests),
                "total_decode_steps": int(self._total_decode_steps),
                "total_generated_tokens": int(self._total_generated_tokens),
                "aggregate_decode_tps": round(avg_agg_tps, 2),
                "last_step_aggregate_tps": round(self._last_step_agg_tps, 2),
                "last_gpu_watts": round(self._last_gpu_watts, 2),
                "last_active_kv_mib": round(self._last_active_kv_mib, 2),
                "cumulative_gpu_joules": round(self._cumulative_gpu_joules, 4),
                "kv_quant": self.kv_quant,
                "kv_compression_ratio": round(self.kv_compression_ratio, 3),
                "prefix_cache": self.prefix_cache.snapshot(),
            }

    def close(self) -> None:
        self._stop_evt.set()
        self._work_evt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._queue_lock:
            while self._waiting:
                req = self._waiting.popleft()
                if not req.future.done():
                    req.future.set_exception(RuntimeError("ContinuousBatchScheduler closed"))
        self.prefix_cache.clear()
        self._batch_caches = None
        self._active.clear()
