"""Native Zero-Proxy Exotic & Multi-Shard GGUF Executors for SiliconLLM v5.6 (Track 5).

Eliminates the final `UNSUPPORTED_ARCH` entries in the 46-model Apple Silicon catalog:
  1. `MultiShardGGUFInspector`: Zero-copy POSIX `mmap` virtual inspector & slice-dequantizer across
     multi-shard GGUF v3 checkpoints (`*-00001-of-NNNNN.gguf .. *-NNNNN-of-NNNNN.gguf`).
  2. `Pack-of-Pups` (`arch='qwen4exp'`, `PTQ1_S` type `146` + `PTQ1_0` type `143`):
     - First native Apple Silicon / Metal execution of LoyalAI / Prism-ML `PTQ1_S` ternary-step MoE
       with `explicit-post` block-512 Walsh-Hadamard activation rotation (`mx.hadamard_transform`)
       and zero-copy on-demand `mmap` slice dequantization of the 160M-row (`20.5B`-entry) `PTQ1_0`
       PLE n-gram hash table (`0` wired GPU PLE bytes vs `40 GiB` FP16 expansion).
  3. `NemoChonk-Nano-95B-A7B-Preview` (`arch='nemochonk'` / `MistralLarge5`, 2-shard `49.6 GiB`):
     - Native 40-layer 3-stream Wide Residual (`shortcut_moe`) + 32 3-Householder GatedDeltaNet
       layers (mapped to 1 native Metal `gated_delta_update` kernel over `3*S` virtual Householder
       substeps) + 8 NoPE MQA Full-Attention layers + 4 Dense & 28 Latent-768 512-Expert Top-10
       `16.0`-tanh-clamped `ReLU^2` MoE layers.
     - Streams 512-expert `MXFP4` tensors in 32-expert slices (`<= 384 MiB` reusable buffer) into
       4-bit `QuantizedSwitchLinear` so peak RSS stays `~53.5 GiB` (`>26 GiB` below the `80 GiB` guard).
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes as ct
import gc
import math
from pathlib import Path
import re
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

try:
    from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
    from mlx_lm.layers.recurrent import create_ssm_mask, gated_delta_update, normalize_qk
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
except ImportError:
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask, scaled_dot_product_attention
    from mlx_lm.models.cache import ArraysCache, KVCache
    CacheList = tuple  # type: ignore[misc,assignment]
    try:
        from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
    except ImportError:
        gated_delta_update = None  # type: ignore[assignment]
        normalize_qk = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def discover_gguf_shards(gguf_path: str | Path) -> list[Path]:
    """Return all ordered GGUF shard paths `[shard_1, ..., shard_N]` for `gguf_path`."""
    p = Path(gguf_path)
    if p.is_dir():
        ggufs = sorted(p.rglob("*.gguf"))
        if not ggufs:
            raise FileNotFoundError(f"No .gguf file found under {p}")
        p = ggufs[0]
    m = _SHARD_RE.match(p.name)
    if not m:
        return [p]
    prefix, _, total_s = m.group(1), int(m.group(2)), int(m.group(3))
    shards: list[Path] = []
    for idx in range(1, total_s + 1):
        cand = p.parent / f"{prefix}-{idx:05d}-of-{total_s:05d}.gguf"
        if not cand.exists():
            raise FileNotFoundError(f"Missing GGUF shard {idx}/{total_s}: {cand}")
        shards.append(cand)
    return shards


def canonical_ggml_to_mlx_shape(dims: tuple[int, ...] | list[int], nd: int) -> tuple[int, ...]:
    """Convert column-major GGML dims `[ne0, ne1, ...]` to row-major MLX shape, stripping padded 1s."""
    eff_nd = max(1, int(nd))
    while eff_nd > 1 and int(dims[eff_nd - 1]) == 1:
        eff_nd -= 1
    return tuple(int(dims[i]) for i in range(eff_nd - 1, -1, -1))


class MultiShardGGUFInspector:
    """Zero-copy `mmap` inspector & slice-dequantizer spanning 1..N GGUF v3 shard files."""

    def __init__(self, gguf_path: str | Path) -> None:
        lib_path = ROOT / "native" / "libgguf_loader.dylib"
        if not lib_path.exists():
            raise FileNotFoundError(f"Missing {lib_path}")
        self._lib = ct.CDLL(str(lib_path))
        self._bind()
        self.shards = discover_gguf_shards(gguf_path)
        self.path = self.shards[0]
        self._handles: list[int] = []
        for sp in self.shards:
            h = self._lib.gguf_open(str(sp).encode("utf-8"))
            if not h:
                self.close()
                raise RuntimeError(f"libgguf_loader failed to open {sp}")
            self._handles.append(h)
        self._handle = self._handles[0]
        self._tensor_loc: dict[str, tuple[int, int]] = {}
        self._index_tensors()

    def _bind(self) -> None:
        L = self._lib
        L.gguf_open.argtypes = [ct.c_char_p]; L.gguf_open.restype = ct.c_void_p
        L.gguf_close.argtypes = [ct.c_void_p]; L.gguf_close.restype = None
        L.gguf_version.argtypes = [ct.c_void_p]; L.gguf_version.restype = ct.c_uint32
        L.gguf_tensor_count.argtypes = [ct.c_void_p]; L.gguf_tensor_count.restype = ct.c_int64
        L.gguf_kv_count.argtypes = [ct.c_void_p]; L.gguf_kv_count.restype = ct.c_int64
        L.gguf_get_kv_str.argtypes = [ct.c_void_p, ct.c_char_p]; L.gguf_get_kv_str.restype = ct.c_char_p
        L.gguf_get_kv_i64.argtypes = [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_int64)]; L.gguf_get_kv_i64.restype = ct.c_int
        L.gguf_get_kv_f64.argtypes = [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_double)]; L.gguf_get_kv_f64.restype = ct.c_int
        L.gguf_get_kv_array_len.argtypes = [ct.c_void_p, ct.c_char_p]; L.gguf_get_kv_array_len.restype = ct.c_int64
        L.gguf_copy_kv_i64_array.argtypes = [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_int64), ct.c_int64]
        L.gguf_copy_kv_i64_array.restype = ct.c_int64
        L.gguf_copy_kv_f64_array.argtypes = [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_double), ct.c_int64]
        L.gguf_copy_kv_f64_array.restype = ct.c_int64
        L.gguf_copy_kv_str_array_packed.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_uint64,
            ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ]
        L.gguf_copy_kv_str_array_packed.restype = ct.c_int64
        L.gguf_find_tensor.argtypes = [ct.c_void_p, ct.c_char_p]; L.gguf_find_tensor.restype = ct.c_int64
        L.gguf_get_tensor_info.argtypes = [
            ct.c_void_p, ct.c_int64,
            ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_int32), ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ]
        L.gguf_get_tensor_info.restype = ct.c_int
        L.gguf_dequantize_tensor_f16.argtypes = [ct.c_void_p, ct.c_int64, ct.POINTER(ct.c_uint16)]
        L.gguf_dequantize_tensor_f16.restype = ct.c_int
        L.gguf_dequantize_tensor_slice_f32.argtypes = [
            ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.POINTER(ct.c_float),
        ]
        L.gguf_dequantize_tensor_slice_f32.restype = ct.c_int

    def _index_tensors(self) -> None:
        nm = ct.c_char_p()
        nd = ct.c_uint32()
        dims = (ct.c_uint64 * 4)()
        tt = ct.c_int32()
        off = ct.c_uint64()
        nb = ct.c_uint64()
        for s_idx, h in enumerate(self._handles):
            nt = int(self._lib.gguf_tensor_count(h))
            for t_idx in range(nt):
                if self._lib.gguf_get_tensor_info(
                    h, t_idx, ct.byref(nm), ct.byref(nd), dims, ct.byref(tt), ct.byref(off), ct.byref(nb)
                ) == 0:
                    tname = nm.value.decode("utf-8", errors="replace")
                    self._tensor_loc[tname] = (s_idx, t_idx)

    def tensor_names(self) -> list[str]:
        return list(self._tensor_loc.keys())

    def has_tensor(self, name: str) -> bool:
        return name in self._tensor_loc

    def tensor_info(self, tensor_name: str) -> dict[str, Any]:
        loc = self._tensor_loc.get(tensor_name)
        if loc is None:
            raise KeyError(f"Tensor not found in GGUF shards: {tensor_name}")
        h = self._handles[loc[0]]
        nm = ct.c_char_p()
        nd = ct.c_uint32()
        dims = (ct.c_uint64 * 4)()
        tt = ct.c_int32()
        off = ct.c_uint64()
        nb = ct.c_uint64()
        rc = self._lib.gguf_get_tensor_info(
            h, loc[1], ct.byref(nm), ct.byref(nd), dims, ct.byref(tt), ct.byref(off), ct.byref(nb)
        )
        if rc != 0:
            raise RuntimeError(f"gguf_get_tensor_info failed for {tensor_name}: rc={rc}")
        raw_dims = tuple(int(dims[i]) for i in range(4))
        return {
            "shard_idx": loc[0],
            "tensor_idx": loc[1],
            "n_dims": int(nd.value),
            "ggml_dims": raw_dims[: int(nd.value)],
            "shape": canonical_ggml_to_mlx_shape(raw_dims, int(nd.value)),
            "ggml_type": int(tt.value),
            "n_bytes": int(nb.value),
        }

    def load_tensor_f16(self, tensor_name: str) -> np.ndarray:
        loc = self._tensor_loc.get(tensor_name)
        if loc is None:
            raise KeyError(f"Tensor not found in GGUF shards: {tensor_name}")
        info = self.tensor_info(tensor_name)
        arr = np.empty(info["shape"], dtype=np.float16)
        rc = int(self._lib.gguf_dequantize_tensor_f16(
            self._handles[loc[0]], loc[1], arr.ctypes.data_as(ct.POINTER(ct.c_uint16))
        ))
        if rc != 0:
            raise RuntimeError(f"gguf_dequantize_tensor_f16 failed for {tensor_name}: rc={rc}")
        return arr

    def dequantize_slice_f32(
        self,
        tensor_name: str,
        row_start: int,
        num_rows: int,
        out_buf: np.ndarray | None = None,
    ) -> np.ndarray:
        loc = self._tensor_loc.get(tensor_name)
        if loc is None:
            raise KeyError(f"Tensor not found in GGUF shards: {tensor_name}")
        info = self.tensor_info(tensor_name)
        row_elems = int(info["ggml_dims"][0])
        if out_buf is None:
            out_buf = np.empty((int(num_rows), row_elems), dtype=np.float32)
        rc = int(self._lib.gguf_dequantize_tensor_slice_f32(
            self._handles[loc[0]],
            loc[1],
            int(row_start),
            int(num_rows),
            out_buf.ctypes.data_as(ct.POINTER(ct.c_float)),
        ))
        if rc != 0:
            raise RuntimeError(
                f"gguf_dequantize_tensor_slice_f32 failed for {tensor_name}[{row_start}:{row_start+num_rows}]: rc={rc}"
            )
        return out_buf

    def kv_str(self, key: str, default: str | None = None) -> str | None:
        v = self._lib.gguf_get_kv_str(self._handle, key.encode("utf-8"))
        return v.decode("utf-8", errors="replace") if v else default

    def kv_i64(self, key: str, default: int = 0) -> int:
        out = ct.c_int64(0)
        rc = self._lib.gguf_get_kv_i64(self._handle, key.encode("utf-8"), ct.byref(out))
        return int(out.value) if rc == 0 else default

    def kv_f64(self, key: str, default: float = 0.0) -> float:
        out = ct.c_double(0.0)
        rc = self._lib.gguf_get_kv_f64(self._handle, key.encode("utf-8"), ct.byref(out))
        return float(out.value) if rc == 0 else default

    def kv_i64_array(self, key: str) -> list[int]:
        key_b = key.encode("utf-8")
        n = int(self._lib.gguf_get_kv_array_len(self._handle, key_b))
        if n <= 0:
            return []
        buf = (ct.c_int64 * n)()
        rc = int(self._lib.gguf_copy_kv_i64_array(self._handle, key_b, buf, n))
        return [int(buf[i]) for i in range(rc)] if rc > 0 else []

    def kv_f64_array(self, key: str) -> list[float]:
        key_b = key.encode("utf-8")
        n = int(self._lib.gguf_get_kv_array_len(self._handle, key_b))
        if n <= 0:
            return []
        buf = (ct.c_double * n)()
        rc = int(self._lib.gguf_copy_kv_f64_array(self._handle, key_b, buf, n))
        return [float(buf[i]) for i in range(rc)] if rc > 0 else []

    def kv_str_array(self, key: str) -> list[str]:
        key_b = key.encode("utf-8")
        n = int(self._lib.gguf_get_kv_array_len(self._handle, key_b))
        if n <= 0:
            return []
        total = int(self._lib.gguf_copy_kv_str_array_packed(self._handle, key_b, None, 0, None, None))
        if total < 0:
            return []
        buf = ct.create_string_buffer(max(1, total))
        offsets = (ct.c_uint64 * n)()
        lengths = (ct.c_uint64 * n)()
        rc = int(self._lib.gguf_copy_kv_str_array_packed(self._handle, key_b, buf, max(1, total), offsets, lengths))
        if rc < 0:
            return []
        raw = buf.raw
        return [raw[offsets[i] : offsets[i] + lengths[i]].decode("utf-8", errors="replace") for i in range(n)]

    def inspect(self) -> dict[str, Any]:
        arch = self.kv_str("general.architecture", "unknown") or "unknown"
        name = self.kv_str("general.name", self.path.stem) or self.path.stem
        type_hist: dict[int, int] = {}
        tensor_names = self.tensor_names()
        vocab_size = self.kv_i64(f"{arch}.vocab_size", 0)
        hidden_size = self.kv_i64(f"{arch}.embedding_length", 0)
        n_layers = self.kv_i64(f"{arch}.block_count", 0)
        n_heads = self.kv_i64(f"{arch}.attention.head_count", 0)
        n_kv_heads = self.kv_i64(f"{arch}.attention.head_count_kv", 0)
        if n_kv_heads <= 0:
            kv_arr = self.kv_i64_array(f"{arch}.attention.head_count_kv")
            nonzero_kv = [x for x in kv_arr if x > 0]
            n_kv_heads = nonzero_kv[0] if nonzero_kv else n_heads
        n_experts = self.kv_i64(f"{arch}.expert_count", 0)
        n_experts_used = self.kv_i64(f"{arch}.expert_used_count", 0)
        loop_count = self.kv_i64(f"{arch}.loop.count", self.kv_i64(f"{arch}.loopres.num_loops", 1))
        hadamard_block = self.kv_i64("prism.hadamard.block_size", 0)
        ssm_inner = self.kv_i64(f"{arch}.ssm.inner_size", 0)

        nm = ct.c_char_p()
        nd = ct.c_uint32()
        dims = (ct.c_uint64 * 4)()
        tt = ct.c_int32()
        off = ct.c_uint64()
        nb = ct.c_uint64()
        for h in self._handles:
            nt = int(self._lib.gguf_tensor_count(h))
            for i in range(nt):
                if self._lib.gguf_get_tensor_info(
                    h, i, ct.byref(nm), ct.byref(nd), dims, ct.byref(tt), ct.byref(off), ct.byref(nb)
                ) == 0:
                    tname = nm.value.decode("utf-8", errors="replace")
                    type_hist[int(tt.value)] = type_hist.get(int(tt.value), 0) + 1
                    if tname == "token_embd.weight" and nd.value >= 2:
                        hidden_size = hidden_size or int(dims[0])
                        vocab_size = vocab_size or int(dims[1])
                    elif tname == "output.weight" and nd.value >= 2 and vocab_size == 0:
                        vocab_size = int(dims[1])

        return {
            "path": str(self.path),
            "shard_count": len(self.shards),
            "version": int(self._lib.gguf_version(self._handle)),
            "arch": arch,
            "name": name,
            "tensor_count": len(tensor_names),
            "kv_count": int(self._lib.gguf_kv_count(self._handle)),
            "hidden_size": hidden_size,
            "num_layers": n_layers,
            "vocab_size": vocab_size,
            "num_heads": n_heads,
            "num_kv_heads": n_kv_heads,
            "num_experts": n_experts,
            "num_experts_used": n_experts_used,
            "loop_count": max(1, loop_count),
            "hadamard_block_size": hadamard_block,
            "ssm_inner_size": ssm_inner,
            "type_hist": type_hist,
            "has_loopres": any(t.startswith("loopres.") for t in tensor_names),
            "has_ssm": ssm_inner > 0 or any("ssm_" in t for t in tensor_names),
            "has_mla": any("kv_a_proj" in t or "attn_kv_a" in t for t in tensor_names),
            "has_ternary": any(t in (34, 35, 143, 144, 146) for t in type_hist),
        }

    def close(self) -> None:
        for h in getattr(self, "_handles", []):
            if h:
                self._lib.gguf_close(h)
        self._handles = []
        self._handle = None


def can_execute_exotic_gguf(info: dict[str, Any], tensor_names: set[str] | None = None) -> bool:
    """Return True if `info` matches our native `qwen4exp` (`PTQ1_S`) or `nemochonk` (`MistralLarge5`) executors."""
    arch = str(info.get("arch", "")).lower()
    if arch == "qwen4exp":
        if tensor_names is not None:
            return (
                ("token_embd.weight" in tensor_names)
                and ("output.weight" in tensor_names)
                and ("blk.0.hc_attn_down_inject.weight" in tensor_names)
                and ("blk.0.ffn_gate_exps.weight" in tensor_names)
            )
        return True
    if arch in ("nemochonk", "mistral_large5", "mistrallarge5"):
        if tensor_names is not None:
            return (
                ("token_embd.weight" in tensor_names)
                and ("output.weight" in tensor_names)
                and ("hc_head_read.weight" in tensor_names)
                and ("blk.0.hc_attn_mix.weight" in tensor_names)
            )
        return True
    return False


# ===========================================================================
# Shared Streaming Weight Quantization Helpers (< 80 GiB RSS Guard)
# ===========================================================================
def _make_quant_linear_from_f16(
    w_np_f16: np.ndarray,
    *,
    bias_np_f16: np.ndarray | None = None,
    quantize_bits: int = 4,
    group_size: int = 64,
) -> nn.Module:
    w = mx.array(w_np_f16)
    if w.ndim == 1:
        w = w[None, :]
    out_f, in_f = int(w.shape[0]), int(w.shape[1])
    has_b = bias_np_f16 is not None
    if quantize_bits in (4, 6, 8) and (in_f % group_size == 0) and out_f >= 16:
        wq, sc, bi = mx.quantize(w, group_size=group_size, bits=quantize_bits)
        lin = nn.QuantizedLinear(
            in_f, out_f, bias=has_b, group_size=group_size, bits=quantize_bits, mode="affine"
        )
        lin.weight = wq
        lin.scales = sc
        lin.biases = bi
        if has_b:
            lin.bias = mx.array(bias_np_f16)
            mx.eval(lin.weight, lin.scales, lin.biases, lin.bias)
        else:
            mx.eval(lin.weight, lin.scales, lin.biases)
        del w
        return lin
    lin_fp = nn.Linear(in_f, out_f, bias=has_b)
    lin_fp.weight = w
    if has_b:
        lin_fp.bias = mx.array(bias_np_f16)
        mx.eval(lin_fp.weight, lin_fp.bias)
    else:
        mx.eval(lin_fp.weight)
    return lin_fp


def _stream_3d_experts_to_qswitch(
    insp: MultiShardGGUFInspector,
    tensor_name: str,
    *,
    quantize_bits: int = 4,
    group_size: int = 64,
    expert_chunk: int = 32,
    expert_start: int = 0,
    expert_end: int | None = None,
) -> nn.Module:
    """Stream `[expert_start:expert_end, out_f, in_f]` GGUF tensor in `expert_chunk` slices -> `QuantizedSwitchLinear`.

    Peak transient buffer <= `expert_chunk * out_f * in_f * 4` bytes (`<= 384 MiB` on NemoChonk 95B!).
    """
    try:
        from mlx_lm.layers.moe import QuantizedSwitchLinear
    except ImportError:
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    tinfo = insp.tensor_info(tensor_name)
    num_experts, out_f, in_f = (int(x) for x in tinfo["shape"])
    e_start = max(0, min(int(expert_start), num_experts))
    e_end = num_experts if expert_end is None else max(e_start + 1, min(int(expert_end), num_experts))
    local_experts = e_end - e_start
    chunk_e = min(int(expert_chunk), local_experts)
    scratch_f32 = np.empty((chunk_e * out_f, in_f), dtype=np.float32)

    wq_parts: list[mx.array] = []
    sc_parts: list[mx.array] = []
    bi_parts: list[mx.array] = []

    for e0 in range(e_start, e_end, chunk_e):
        ne = min(chunk_e, e_end - e0)
        nrows = ne * out_f
        view = scratch_f32[:nrows]
        insp.dequantize_slice_f32(tensor_name, e0 * out_f, nrows, out_buf=view)
        w_chunk = mx.array(view.reshape(ne, out_f, in_f).astype(np.float16))
        wq_c, sc_c, bi_c = mx.quantize(w_chunk, group_size=group_size, bits=quantize_bits)
        mx.eval(wq_c, sc_c, bi_c)
        wq_parts.append(wq_c)
        sc_parts.append(sc_c)
        bi_parts.append(bi_c)
        del w_chunk

    del scratch_f32
    qsw = QuantizedSwitchLinear(
        in_f, out_f, local_experts, bias=False, group_size=group_size, bits=quantize_bits, mode="affine"
    )
    qsw.weight = mx.concatenate(wq_parts, axis=0)
    qsw.scales = mx.concatenate(sc_parts, axis=0)
    qsw.biases = mx.concatenate(bi_parts, axis=0)
    del wq_parts, sc_parts, bi_parts
    mx.eval(qsw.weight, qsw.scales, qsw.biases)
    return qsw


# ===========================================================================
# 1. Pack-of-Pups (`arch='qwen4exp'`, `PTQ1_S` + On-Demand `mmap` `PTQ1_0` PLE)
# ===========================================================================
@mx.compile
def _compiled_hadamard_post_512(x: mx.array, signs: mx.array) -> mx.array:
    orig_shape, orig_dtype = x.shape, x.dtype
    xf = x.astype(mx.float32).reshape(-1, 512)
    xh = mx.hadamard_transform(xf, scale=1.0 / math.sqrt(512.0)).reshape(orig_shape)
    return (xh * signs).astype(orig_dtype)


@mx.compile
def _compiled_split_swiglu_rot(gu: mx.array) -> mx.array:
    half = gu.shape[-1] // 2
    g = gu[..., :half]
    u = gu[..., half:]
    return nn.silu(g) * u


def _hadamard_explicit_post(x: mx.array, signs: mx.array, block: int = 512) -> mx.array:
    """Apply `explicit-post` normalized block-512 Walsh-Hadamard transform `(x @ H_block) * signs`."""
    if block == 512:
        return _compiled_hadamard_post_512(x, signs)
    orig_shape, orig_dtype = x.shape, x.dtype
    xf = x.astype(mx.float32).reshape(-1, block)
    xh = mx.hadamard_transform(xf, scale=1.0 / math.sqrt(block)).reshape(orig_shape)
    return (xh * signs).astype(orig_dtype)


class _HadamardRotatedSwitchGLU(nn.Module):
    """Fused `[gate; up]` `SwitchGLU` keeping `PTQ1_S` experts in rotated basis with compiled O(D) FWHT."""

    def __init__(
        self,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        down_proj: nn.Module,
        signs_in: mx.array,
        signs_mid: mx.array,
        block: int = 512,
    ) -> None:
        super().__init__()
        try:
            from mlx_lm.layers.moe import QuantizedSwitchLinear
        except ImportError:
            from mlx_lm.models.switch_layers import QuantizedSwitchLinear
        self.down_proj = down_proj
        self.signs_in = signs_in
        self.signs_mid = signs_mid
        self.block = int(block)
        if (
            isinstance(gate_proj, QuantizedSwitchLinear)
            and isinstance(up_proj, QuantizedSwitchLinear)
            and gate_proj.bits == up_proj.bits
            and gate_proj.group_size == up_proj.group_size
        ):
            n_exp = int(gate_proj.weight.shape[0])
            out_gu = int(gate_proj.weight.shape[1]) + int(up_proj.weight.shape[1])
            in_f = int(gate_proj.input_dims)
            gu = QuantizedSwitchLinear(
                in_f,
                out_gu,
                n_exp,
                bias=False,
                group_size=int(gate_proj.group_size),
                bits=int(gate_proj.bits),
                mode=getattr(gate_proj, "mode", "affine"),
            )
            gu.weight = mx.concatenate([gate_proj.weight, up_proj.weight], axis=1)
            gu.scales = mx.concatenate([gate_proj.scales, up_proj.scales], axis=1)
            gu.biases = mx.concatenate([gate_proj.biases, up_proj.biases], axis=1)
            mx.eval(gu.weight, gu.scales, gu.biases)
            self.gate_up_proj: nn.Module | None = gu
            self.gate_proj = None
            self.up_proj = None
        else:
            self.gate_up_proj = None
            self.gate_proj = gate_proj
            self.up_proj = up_proj

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_rot = _hadamard_explicit_post(x, self.signs_in, self.block)
        x_exp = mx.expand_dims(x_rot, (-2, -3))
        do_sort = indices.size >= 64
        idx = indices
        if do_sort:
            idx, x_exp, inv_order = self._gather_sort(x_exp, indices)
        if self.gate_up_proj is not None:
            gu = self.gate_up_proj(x_exp, idx, sorted_indices=do_sort)
            h_mid = _compiled_split_swiglu_rot(gu)
        else:
            assert self.gate_proj is not None and self.up_proj is not None
            g = self.gate_proj(x_exp, idx, sorted_indices=do_sort)
            u = self.up_proj(x_exp, idx, sorted_indices=do_sort)
            h_mid = nn.silu(g) * u
        h_mid_rot = _hadamard_explicit_post(h_mid, self.signs_mid, self.block)
        y = self.down_proj(h_mid_rot, idx, sorted_indices=do_sort)
        if do_sort:
            y = mx.take(y, inv_order, axis=0).reshape(*indices.shape, 1, -1)
        return y.squeeze(-2)

    @staticmethod
    def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        m = indices.shape[-1]
        flat_idx = indices.reshape(-1)
        order = mx.argsort(flat_idx)
        inv_order = mx.argsort(order)
        return (
            flat_idx[order],
            mx.take(mx.flatten(x, 0, -3), order // m, axis=0),
            inv_order,
        )


class _OnDemandGGUFNGramEmbedding(nn.Module):
    """Shared zero-copy on-demand `mmap` slice dequantizer for `per_layer_token_embd.weight` (`160M` rows).

    Shared across all 30 PLE layers and precomputed ONCE per forward pass before Layer 0:
      - Eliminates `30x` redundant `PTQ1_0` C++ dequantizations per token (`983,040 -> <=32,768` row lookups on `pp2048`)!
      - Eliminates all `30` mid-layer `mx.eval(history)` CPU-GPU synchronization stalls!
      - Uses a 65,536-row F16 host cache (`16 MiB` host RAM, `0` bytes wired Metal PLE table RAM, saving `40 GiB`).
    """

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        ngram_size: int,
        heads_per_ngram: int,
        head_dim: int,
        eos_token_id: int,
        mults: list[int],
        offsets: list[int],
        sizes: list[int],
    ) -> None:
        super().__init__()
        self._ple_insp = MultiShardGGUFInspector(gguf_path)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim = int(head_dim)
        self.eos_token_id = int(eos_token_id)
        self.head_vocab_sizes = [int(x) for x in sizes]
        self._mults_np = np.asarray(mults, dtype=np.uint64)
        self._offsets_np = np.asarray(offsets, dtype=np.int64)
        self._sizes_np = np.asarray(sizes, dtype=np.uint64)
        self._row_cache: dict[int, np.ndarray] = {}
        self._cache_cap = 65536
        self._tmp_row = np.empty((1, self.head_dim), dtype=np.float32)
        self._step_ids_ref: Any = None
        self._step_ple_mx: mx.array | None = None

    def _fetch_row_f16(self, global_row: int) -> np.ndarray:
        hit = self._row_cache.get(global_row)
        if hit is not None:
            return hit
        self._ple_insp.dequantize_slice_f32("per_layer_token_embd.weight", global_row, 1, out_buf=self._tmp_row)
        arr16 = self._tmp_row[0].astype(np.float16, copy=True)
        if len(self._row_cache) >= self._cache_cap:
            # Evict oldest quarter in O(N/4) using Python dict insertion order
            it = iter(self._row_cache)
            for _ in range(self._cache_cap >> 2):
                del self._row_cache[next(it)]
        self._row_cache[global_row] = arr16
        return arr16

    def _compute_from_hist_np(self, hist_np: np.ndarray) -> mx.array:
        n, eos = self.ngram_size, self.eos_token_id
        B, H_len = hist_np.shape
        S = H_len - (n - 1)

        toks = [hist_np[:, n - 1 :], hist_np[:, n - 2 : n - 2 + S]]
        for s in range(2, n):
            older = hist_np[:, n - 1 - s : n - 1 - s + S]
            toks.append(np.where(toks[-1] == eos, eos, older))

        mixed = toks[0].astype(np.uint64) * self._mults_np[0]
        head_rows: list[np.ndarray] = []
        for s in range(1, n):
            mixed = np.bitwise_xor(mixed, toks[s].astype(np.uint64) * self._mults_np[s])
            lo = (s - 1) * self.heads_per_ngram
            sz = self._sizes_np[lo : lo + self.heads_per_ngram]
            off = self._offsets_np[lo : lo + self.heads_per_ngram]
            rem = (mixed[..., None] % sz).astype(np.int64) + off
            head_rows.append(rem)
        global_rows = np.concatenate(head_rows, axis=-1)  # [B, S, 16]

        hd = self.head_dim
        nh = self.ngram_heads
        flat_rows = global_rows.reshape(-1)
        if flat_rows.size <= 32:
            out_flat = np.empty((flat_rows.size, hd), dtype=np.float16)
            for idx_r, r_id in enumerate(flat_rows.tolist()):
                out_flat[idx_r] = self._fetch_row_f16(int(r_id))
            return mx.array(out_flat.reshape(B, S, nh * hd))

        # Large prefill batch: deduplicate via np.unique so repeated n-grams dequantize ONCE!
        uniq_rows, inv_idx = np.unique(flat_rows, return_inverse=True)
        uniq_table = np.empty((uniq_rows.size, hd), dtype=np.float16)
        for u_i, r_id in enumerate(uniq_rows.tolist()):
            uniq_table[u_i] = self._fetch_row_f16(int(r_id))
        out_np = uniq_table[inv_idx].reshape(B, S, nh * hd)
        return mx.array(out_np)

    def prepare_forward(self, ids: mx.array, cache_list: Any | None, ple_layer_indices: list[int]) -> mx.array:
        """Precompute shared `[B, S, 2048]` PLE tensor ONCE before Layer 0 (`0` mid-layer `mx.eval` stalls!)."""
        n, eos = self.ngram_size, self.eos_token_id
        n_keep = n - 1
        ids_np = np.asarray(ids, dtype=np.int64)
        B = int(ids_np.shape[0])

        c0 = (
            cache_list[ple_layer_indices[0]]
            if (isinstance(cache_list, (list, tuple)) and ple_layer_indices and ple_layer_indices[0] < len(cache_list))
            else None
        )
        prev_np = getattr(c0, "_silicon_ple_prev_np", None) if c0 is not None else None
        if prev_np is None:
            if c0 is not None and c0[3] is not None:
                prev_np = np.asarray(c0[3] ^ eos, dtype=np.int64)
            else:
                prev_np = np.full((B, n_keep), eos, dtype=np.int64)

        hist_np = np.concatenate([prev_np, ids_np], axis=1)
        new_prev_np = np.ascontiguousarray(hist_np[:, -n_keep:])
        new_cache3_mx = mx.array((new_prev_np ^ eos).astype(np.int32))
        if isinstance(cache_list, (list, tuple)):
            for p_idx in ple_layer_indices:
                if p_idx < len(cache_list) and cache_list[p_idx] is not None:
                    ci = cache_list[p_idx]
                    ci[3] = new_cache3_mx
                    setattr(ci, "_silicon_ple_prev_np", new_prev_np)

        ple_mx = self._compute_from_hist_np(hist_np)
        self._step_ids_ref = ids
        self._step_ple_mx = ple_mx
        return ple_mx

    def clear_step_cache(self) -> None:
        self._step_ids_ref = None
        self._step_ple_mx = None

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        if self._step_ids_ref is ids and self._step_ple_mx is not None:
            return self._step_ple_mx

        from mlx_lm.models.qwen4_exp.layers import _keep_last

        n, eos = self.ngram_size, self.eos_token_id
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
        hist_np = np.asarray(history, dtype=np.int64)
        return self._compute_from_hist_np(hist_np)


def load_gguf_qwen4exp_ptq1s(
    gguf_path: str | Path,
    *,
    quantize_bits: int = 4,
    group_size: int = 64,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load `Pack-of-Pups-PTQ1_S.gguf` (`qwen4exp`) natively into `mlx_lm.models.qwen4_exp.Model`."""
    from mlx_lm.models.qwen4_exp.config import ModelArgs
    from mlx_lm.models.qwen4_exp.model import Model as Qwen4ExpMLXModel

    insp = MultiShardGGUFInspector(gguf_path)
    try:
        info = insp.inspect()
        arch = info["arch"]
        D = int(info["hidden_size"])
        L = int(info["num_layers"])
        V = int(info["vocab_size"])
        n_heads = int(info["num_heads"])
        n_kv_heads = int(info["num_kv_heads"])
        head_dim = int(insp.kv_i64(f"{arch}.attention.key_length", 256))
        rope_dim = int(insp.kv_i64(f"{arch}.rope.dimension_count", 64))
        rope_theta = float(insp.kv_f64(f"{arch}.rope.freq_base", 10_000_000.0))
        rms_eps = float(insp.kv_f64(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
        n_experts = int(info["num_experts"])
        top_k = int(info["num_experts_used"])
        moe_inter = int(insp.kv_i64(f"{arch}.expert_feed_forward_length", 512))
        shared_inter = int(insp.kv_i64(f"{arch}.expert_shared_feed_forward_length", 512))

        ssm_conv = int(insp.kv_i64(f"{arch}.ssm.conv_kernel", 4))
        ssm_state = int(insp.kv_i64(f"{arch}.ssm.state_size", 128))
        ssm_groups = int(insp.kv_i64(f"{arch}.ssm.group_count", 16))
        ssm_dt_rank = int(insp.kv_i64(f"{arch}.ssm.time_step_rank", 32))
        ssm_inner = int(insp.kv_i64(f"{arch}.ssm.inner_size", 4096))

        hc_count = int(insp.kv_i64(f"{arch}.hyper_connection.count", 4))
        hc_lowrank = int(insp.kv_i64(f"{arch}.hyper_connection.low_rank", 256))
        idx_heads = int(insp.kv_i64(f"{arch}.attention.indexer.head_count", 4))
        idx_dim = int(insp.kv_i64(f"{arch}.attention.indexer.key_length", 128))
        idx_budget = int(insp.kv_i64(f"{arch}.attention.indexer.top_k", 2048))
        comp_arr = [x for x in insp.kv_i64_array(f"{arch}.attention.compress_ratios") if x > 0]
        idx_compress = int(comp_arr[0]) if comp_arr else 4

        recr_arr = insp.kv_i64_array(f"{arch}.attention.recurrent_layers")
        if len(recr_arr) >= L:
            layer_types = ["linear_attention" if recr_arr[i] else "full_attention" for i in range(L)]
        else:
            interval = max(1, int(insp.kv_i64(f"{arch}.full_attention_interval", 4)))
            layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(L)]

        ple_layers_0idx = insp.kv_i64_array(f"{arch}.ple.layers")
        ngram_size = int(insp.kv_i64(f"{arch}.ple.ngram_size", 3))
        heads_per_ngram = int(insp.kv_i64(f"{arch}.ple.heads_per_ngram", 8))
        ple_conv_k = int(insp.kv_i64(f"{arch}.ple.conv_kernel", 4))
        ple_eos = int(insp.kv_i64(f"{arch}.ple.eos_token_id", 248044))
        ple_head_dim = int(insp.kv_i64(f"{arch}.embedding_length_per_layer_input", 128))
        ple_n_heads = (ngram_size - 1) * heads_per_ngram
        ple_embed_dim = ple_n_heads * ple_head_dim
        ple_mults = insp.kv_i64_array(f"{arch}.ple.layer_multipliers")
        ple_offsets = insp.kv_i64_array(f"{arch}.ple.head_offsets")
        ple_sizes = insp.kv_i64_array(f"{arch}.ple.head_vocab_sizes")

        # Parse Prism Hadamard explicit-post sign vectors
        had_block = int(insp.kv_i64("prism.hadamard.block_size", 512))
        sign_widths = insp.kv_i64_array("prism.hadamard.sign_widths")
        sign_values = insp.kv_i64_array("prism.hadamard.sign_values")
        signs_by_width: dict[int, mx.array] = {}
        cur_off = 0
        for w_sz in sign_widths:
            sv = np.asarray(sign_values[cur_off : cur_off + w_sz], dtype=np.float32)
            arr_s = mx.array(sv)
            mx.eval(arr_s)
            signs_by_width[int(w_sz)] = arr_s
            cur_off += w_sz

        text_cfg = {
            "hidden_size": D,
            "num_hidden_layers": L,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "vocab_size": V,
            "rms_norm_eps": rms_eps,
            "rope_parameters": {
                "rope_theta": rope_theta,
                "partial_rotary_factor": float(rope_dim) / float(head_dim),
            },
            "eos_token_id": ple_eos,
            "num_experts": n_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "linear_num_key_heads": ssm_groups,
            "linear_num_value_heads": ssm_dt_rank,
            "linear_key_head_dim": ssm_state,
            "linear_value_head_dim": ssm_inner // max(1, ssm_dt_rank),
            "linear_conv_kernel_dim": ssm_conv,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "indexer_n_heads": idx_heads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": idx_dim,
            "indexer_budget": idx_budget,
            "indexer_compress_ratio": idx_compress,
            "ngram_size": ngram_size,
            "heads_per_ngram": heads_per_ngram,
            "ngram_vocab_size_base": 16,  # Tiny init placeholder; replaced with on-demand mmap PLE!
            "ple_embed_dim": ple_embed_dim,
            "ple_layer_ids": [int(i) + 1 for i in ple_layers_0idx],
            "ple_conv_kernel_size": ple_conv_k,
            "layer_types": layer_types,
            "output_gate_type": "sigmoid",
            "hidden_act": "silu",
            "tie_word_embeddings": False,
        }
        margs = ModelArgs(model_type="qwen4_exp", text_config=text_cfg)
        model = Qwen4ExpMLXModel(margs)

        # Token embeddings & LM head
        emb_np = insp.load_tensor_f16("token_embd.weight")
        ewq, esc, ebi = mx.quantize(mx.array(emb_np), group_size=group_size, bits=quantize_bits)
        qemb = nn.QuantizedEmbedding(V, D, group_size=group_size, bits=quantize_bits, mode="affine")
        qemb.weight, qemb.scales, qemb.biases = ewq, esc, ebi
        mx.eval(qemb.weight, qemb.scales, qemb.biases)
        model.model.embed_tokens = qemb
        del emb_np

        model.lm_head = _make_quant_linear_from_f16(
            insp.load_tensor_f16("output.weight"), quantize_bits=quantize_bits, group_size=group_size
        )

        # Final Hyper-Connection mixer
        hcm = model.model.hyper_connection_mixer
        hcm.hc_norm.weight = mx.array(insp.load_tensor_f16("output_hc_norm.weight"))
        hcm.input_mix_weight_down = _make_quant_linear_from_f16(
            insp.load_tensor_f16("output_hc_down.weight"), quantize_bits=8, group_size=64
        )
        hcm.input_mix_weight_up = _make_quant_linear_from_f16(
            insp.load_tensor_f16("output_hc_up.weight"), quantize_bits=8, group_size=64
        )
        mx.eval(hcm.hc_norm.weight)

        key_dim = ssm_groups * ssm_state
        val_dim = ssm_inner
        conv_dim = 2 * key_dim + val_dim

        shared_ple_emb: _OnDemandGGUFNGramEmbedding | None = None
        ple_layer_indices: list[int] = []
        if any(model.model.layers[idx].ple is not None for idx in range(L)):
            shared_ple_emb = _OnDemandGGUFNGramEmbedding(
                insp.path,
                ngram_size=ngram_size,
                heads_per_ngram=heads_per_ngram,
                head_dim=ple_head_dim,
                eos_token_id=ple_eos,
                mults=ple_mults,
                offsets=ple_offsets,
                sizes=ple_sizes,
            )

        for i in range(L):
            ly = model.model.layers[i]

            # Attn & FFN Hyper-Connections (keep 260-row down_inject in FP16/FP32 for exact scatter gates)
            ly.attn_hyper_connection.hc_norm.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_attn_norm.weight"))
            ly.attn_hyper_connection.input_mix_weight_down.weight = mx.array(
                insp.load_tensor_f16(f"blk.{i}.hc_attn_down_inject.weight")
            )
            ly.attn_hyper_connection.input_mix_weight_up = _make_quant_linear_from_f16(
                insp.load_tensor_f16(f"blk.{i}.hc_attn_up.weight"), quantize_bits=8, group_size=64
            )

            ly.mlp_hyper_connection.hc_norm.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_ffn_norm.weight"))
            ly.mlp_hyper_connection.input_mix_weight_down.weight = mx.array(
                insp.load_tensor_f16(f"blk.{i}.hc_ffn_down_inject.weight")
            )
            ly.mlp_hyper_connection.input_mix_weight_up = _make_quant_linear_from_f16(
                insp.load_tensor_f16(f"blk.{i}.hc_ffn_up.weight"), quantize_bits=8, group_size=64
            )
            mx.eval(
                ly.attn_hyper_connection.hc_norm.weight,
                ly.attn_hyper_connection.input_mix_weight_down.weight,
                ly.mlp_hyper_connection.hc_norm.weight,
                ly.mlp_hyper_connection.input_mix_weight_down.weight,
            )

            if ly.ple is not None:
                assert shared_ple_emb is not None
                ly.ple.ple_embedding = shared_ple_emb
                ple_layer_indices.append(i)
                ly.ple.key_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.ple_key.weight"), quantize_bits=quantize_bits, group_size=group_size
                )
                ly.ple.value_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.ple_value.weight"), quantize_bits=quantize_bits, group_size=group_size
                )
                ly.ple.norm_key.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.ple_norm_key.weight"))
                ly.ple.norm_query.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.ple_norm_query.weight"))
                ly.ple.norm_conv.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.ple_norm_conv.weight"))
                ple_cw = mx.array(insp.load_tensor_f16(f"blk.{i}.ple_conv1d.weight"))
                ly.ple.conv1d.weight = ple_cw[..., None] if ple_cw.ndim == 2 else ple_cw
                mx.eval(
                    ly.ple.norm_key.weight,
                    ly.ple.norm_query.weight,
                    ly.ple.norm_conv.weight,
                    ly.ple.conv1d.weight,
                )

            if ly.layer_type == "linear_attention":
                gdn = ly.linear_attn
                rep_v = max(1, ssm_dt_rank // max(1, ssm_groups))
                dv_head = val_dim // max(1, ssm_dt_rank)

                def _unpermute_v_rows(arr_np: np.ndarray) -> np.ndarray:
                    if rep_v <= 1:
                        return arr_np
                    tail = arr_np.shape[1:]
                    return np.ascontiguousarray(
                        arr_np.reshape(rep_v, ssm_groups, -1, *tail).swapaxes(0, 1).reshape(arr_np.shape)
                    )

                qkv_z_np = insp.load_tensor_f16(f"blk.{i}.attn_qkv_gate.weight")
                qkv_np = qkv_z_np[:conv_dim].copy()
                if rep_v > 1:
                    qkv_np[2 * key_dim :] = _unpermute_v_rows(qkv_np[2 * key_dim :])
                z_np = _unpermute_v_rows(qkv_z_np[conv_dim:])
                gdn.in_proj_qkv = _make_quant_linear_from_f16(
                    qkv_np, quantize_bits=quantize_bits, group_size=group_size
                )
                gdn.in_proj_z = _make_quant_linear_from_f16(
                    z_np, quantize_bits=quantize_bits, group_size=group_size
                )
                del qkv_z_np, qkv_np, z_np

                ba_np = insp.load_tensor_f16(f"blk.{i}.ssm_beta_alpha.weight")
                gdn.in_proj_b.weight = mx.array(_unpermute_v_rows(ba_np[:ssm_dt_rank]))
                gdn.in_proj_a.weight = mx.array(_unpermute_v_rows(ba_np[ssm_dt_rank:]))
                del ba_np

                cw_np = insp.load_tensor_f16(f"blk.{i}.ssm_conv1d.weight").copy()
                if rep_v > 1:
                    cw_np[2 * key_dim :] = _unpermute_v_rows(cw_np[2 * key_dim :])
                cw = mx.array(cw_np)
                gdn.conv1d.weight = cw[..., None] if cw.ndim == 2 else cw
                ssm_a_np = _unpermute_v_rows(insp.load_tensor_f16(f"blk.{i}.ssm_a")[:, None]).squeeze(-1)
                ssm_a = mx.array(ssm_a_np).astype(mx.float32)
                gdn.A_log = mx.log(mx.maximum(-ssm_a, 1e-6))
                dt_b_np = _unpermute_v_rows(insp.load_tensor_f16(f"blk.{i}.ssm_dt.bias")[:, None]).squeeze(-1)
                gdn.dt_bias = mx.array(dt_b_np).astype(mx.float32)
                gdn.norm.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.ssm_norm.weight"))
                out_np = insp.load_tensor_f16(f"blk.{i}.ssm_out.weight")
                if rep_v > 1:
                    out_np = np.ascontiguousarray(
                        out_np.reshape(D, rep_v, ssm_groups, dv_head).swapaxes(1, 2).reshape(D, val_dim)
                    )
                gdn.out_proj = _make_quant_linear_from_f16(
                    out_np, quantize_bits=quantize_bits, group_size=group_size
                )
                del cw_np, out_np
                mx.eval(
                    gdn.in_proj_b.weight,
                    gdn.in_proj_a.weight,
                    gdn.conv1d.weight,
                    gdn.A_log,
                    gdn.dt_bias,
                    gdn.norm.weight,
                )
            else:
                att = ly.self_attn
                att.q_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.attn_q.weight"), quantize_bits=quantize_bits, group_size=group_size
                )
                att.k_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.attn_k.weight"), quantize_bits=quantize_bits, group_size=group_size
                )
                att.v_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.attn_v.weight"), quantize_bits=quantize_bits, group_size=group_size
                )
                att.o_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.attn_output.weight"),
                    quantize_bits=quantize_bits,
                    group_size=group_size,
                )
                att.q_norm.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.attn_q_norm.weight"))
                att.k_norm.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.attn_k_norm.weight"))

                iq_np = insp.load_tensor_f16(f"blk.{i}.indexer.q_proj.weight")
                ik_np = insp.load_tensor_f16(f"blk.{i}.indexer.k_proj.weight")
                att.indexer.index_qk_proj = _make_quant_linear_from_f16(
                    np.concatenate([iq_np, ik_np], axis=0), quantize_bits=8, group_size=64
                )
                del iq_np, ik_np
                att.indexer.q_layernorm.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.indexer.q_norm.weight"))
                att.indexer.k_layernorm.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.indexer.k_norm.weight"))
                mx.eval(
                    att.q_norm.weight,
                    att.k_norm.weight,
                    att.indexer.q_layernorm.weight,
                    att.indexer.k_layernorm.weight,
                )

            # MoE router + shared expert + Hadamard-rotated PTQ1_S 256-expert SwitchGLU
            moe = ly.mlp
            moe.gate.weight = mx.array(insp.load_tensor_f16(f"blk.{i}.ffn_gate_inp.weight")).astype(mx.float32)
            sh_gate_w = mx.array(insp.load_tensor_f16(f"blk.{i}.ffn_gate_inp_shexp.weight"))
            moe.shared_expert_gate.weight = sh_gate_w[None, :] if sh_gate_w.ndim == 1 else sh_gate_w
            moe.shared_expert.gate_proj = _make_quant_linear_from_f16(
                insp.load_tensor_f16(f"blk.{i}.ffn_gate_shexp.weight"),
                quantize_bits=quantize_bits,
                group_size=group_size,
            )
            moe.shared_expert.up_proj = _make_quant_linear_from_f16(
                insp.load_tensor_f16(f"blk.{i}.ffn_up_shexp.weight"),
                quantize_bits=quantize_bits,
                group_size=group_size,
            )
            moe.shared_expert.down_proj = _make_quant_linear_from_f16(
                insp.load_tensor_f16(f"blk.{i}.ffn_down_shexp.weight"),
                quantize_bits=quantize_bits,
                group_size=group_size,
            )

            q_gate = _stream_3d_experts_to_qswitch(
                insp, f"blk.{i}.ffn_gate_exps.weight", quantize_bits=quantize_bits, group_size=group_size, expert_chunk=64
            )
            q_up = _stream_3d_experts_to_qswitch(
                insp, f"blk.{i}.ffn_up_exps.weight", quantize_bits=quantize_bits, group_size=group_size, expert_chunk=64
            )
            q_down = _stream_3d_experts_to_qswitch(
                insp, f"blk.{i}.ffn_down_exps.weight", quantize_bits=quantize_bits, group_size=group_size, expert_chunk=64
            )
            moe.switch_mlp = _HadamardRotatedSwitchGLU(
                q_gate,
                q_up,
                q_down,
                signs_in=signs_by_width[D],
                signs_mid=signs_by_width[moe_inter],
                block=had_block,
            )
            mx.eval(moe.gate.weight, moe.shared_expert_gate.weight)
            if (i + 1) % 8 == 0:
                gc.collect()
                mx.clear_cache()

        model._silicon_disable_prelaunch_on_mmap_ple = True
        if shared_ple_emb is not None and ple_layer_indices:
            model._silicon_shared_ple_emb = shared_ple_emb
            model._silicon_ple_layer_indices = list(ple_layer_indices)

        def _q4exp_pf_last(x_in: mx.array, cache_in: Any, need_logits: bool) -> mx.array | None:
            if shared_ple_emb is not None and ple_layer_indices:
                shared_ple_emb.prepare_forward(x_in, cache_in, ple_layer_indices)
            try:
                h = model.model(x_in, cache=cache_in)
            finally:
                if shared_ple_emb is not None:
                    shared_ple_emb.clear_step_cache()
            if not need_logits:
                return None
            h_last = h[:, -1:, :]
            tie_q4 = bool(getattr(model.args, "tie_word_embeddings", getattr(model, "lm_head", None) is None))
            return model.model.embed_tokens.as_linear(h_last) if tie_q4 else model.lm_head(h_last)

        model._silicon_prefill_last_fn = _q4exp_pf_last
        gc.collect()
        mx.clear_cache()
        return model, {"loader": "libgguf_loader_ptq1s_qwen4exp", "ple_wired_mib": 0.0}
    finally:
        insp.close()


# ===========================================================================
# 2. NemoChonk-Nano-95B-A7B-Preview (`arch='nemochonk'` / `MistralLarge5`)
# ===========================================================================
@mx.compile
def _clamped_relu2_16(u: mx.array) -> mx.array:
    uf = 16.0 * mx.tanh(u.astype(mx.float32) * (1.0 / 16.0))
    r = mx.maximum(uf, 0.0)
    return (r * r).astype(u.dtype)


class _NemoChonkHouseholderGDN(nn.Module):
    """3-Householder Generalized Delta Product (`linear_num_householder=3`) on Metal `gated_delta_update`."""

    def __init__(
        self,
        *,
        hidden_size: int,
        n_heads: int = 24,
        dk: int = 128,
        dv: int = 64,
        n_householder: int = 3,
        conv_kernel: int = 4,
        rms_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.h = int(n_heads)
        self.dk = int(dk)
        self.dv = int(dv)
        self.r = int(n_householder)
        self.conv_kernel = int(conv_kernel)
        self.rms_eps = float(rms_eps)
        self.q_dim = self.h * self.dk
        self.k_dim = self.r * self.h * self.dk
        self.v_dim = self.r * self.h * self.dv
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.inner_dim = self.h * self.dv

        self.in_proj_qkv: nn.Module | None = None
        self.attn_gate: nn.Module | None = None
        self.ssm_beta: nn.Module | None = None
        self.ssm_alpha: nn.Module | None = None
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel, groups=self.conv_dim, padding=0, bias=False
        )
        self.A_log = mx.zeros((self.h,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.h,), dtype=mx.float32)
        self.ssm_norm = mx.ones((self.inner_dim,), dtype=mx.float16)
        self.out_proj: nn.Module | None = None

    def __call__(self, x: mx.array, mask: mx.array | None = None, cache: Any | None = None) -> mx.array:
        B, S, _ = x.shape
        qkv = self.in_proj_qkv(x)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)

        n_keep = self.conv_kernel - 1
        conv_state = (
            cache[0]
            if (cache is not None and cache[0] is not None)
            else mx.zeros((B, n_keep, self.conv_dim), dtype=x.dtype)
        )
        conv_in = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            cache[0] = mx.contiguous(conv_in[:, -n_keep:, :])
        mixed = nn.silu(self.conv1d(conv_in))

        q_raw, k_raw, v_raw = mx.split(mixed, [self.q_dim, self.q_dim + self.k_dim], axis=-1)
        q1 = q_raw.reshape(B, S, 1, self.h, self.dk)
        k3 = k_raw.reshape(B, S, self.r, self.h, self.dk)
        v3 = v_raw.reshape(B, S, self.r, self.h, self.dv)

        q1, k3 = normalize_qk(q1, k3, inv_scale=self.dk**-0.5, eps=1e-6)

        # Pad q with zeros on substeps 0..r-2 so readout occurs after the r-th Householder update
        q_pad = mx.concatenate([mx.zeros((B, S, self.r - 1, self.h, self.dk), dtype=q1.dtype), q1], axis=2)

        # Decay on substep 0; identity decay (g = 1.0 via softplus(-1e4) == 0) on substeps 1..r-1
        a0 = self.ssm_alpha(x).astype(mx.float32)[:, :, None, :]
        a_zero = mx.full((B, S, self.r - 1, self.h), -1e4, dtype=mx.float32)
        a3 = mx.concatenate([a0, a_zero], axis=2)

        b3 = self.ssm_beta(x).reshape(B, S, self.r, self.h)

        SR = S * self.r
        state = cache[1] if cache is not None else None
        mask_r = mx.repeat(mask, self.r, axis=1) if mask is not None else None

        out_r, state = gated_delta_update(
            q_pad.reshape(B, SR, self.h, self.dk),
            k3.reshape(B, SR, self.h, self.dk),
            v3.reshape(B, SR, self.h, self.dv),
            a=a3.reshape(B, SR, self.h),
            b=b3.reshape(B, SR, self.h),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state=state,
            mask=mask_r,
            use_kernel=True,
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)

        out = out_r[:, self.r - 1 :: self.r, :, :]  # [B, S, h, dv]
        gate = nn.silu(self.attn_gate(x)).reshape(B, S, self.h, self.dv)
        gated = mx.fast.rms_norm(out * gate, None, self.rms_eps).reshape(B, S, self.inner_dim)
        return self.out_proj(gated * self.ssm_norm.astype(gated.dtype))


class _NemoChonkNoPEMQA(nn.Module):
    """Fused-QKV NoPE Multi-Query Full Attention (`16` Q heads, `1` KV head, `head_dim=256`)."""

    def __init__(self, *, n_heads: int = 16, n_kv_heads: int = 1, head_dim: int = 256) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.scale = self.head_dim**-0.5
        self.qkv_proj: nn.Module | None = None
        self.o_proj: nn.Module | None = None

    def __call__(self, x: mx.array, mask: mx.array | str | None = None, cache: Any | None = None) -> mx.array:
        B, S, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = mx.split(qkv, [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, S, -1))


class _NemoChonkDenseMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up_proj: nn.Module | None = None
        self.down_proj: nn.Module | None = None

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_clamped_relu2_16(self.up_proj(x)))


class _NemoChonkLatentMoE(nn.Module):
    """Latent-768 512-Expert Top-10 Sigmoid + `exp_probs_b` + `16.0`-Clamped `ReLU^2` + Shared Expert."""

    def __init__(
        self,
        *,
        top_k: int = 10,
        routed_scale: float = 3.16,
        norm_topk: bool = True,
        rms_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.routed_scale = float(routed_scale)
        self.norm_topk = bool(norm_topk)
        self.rms_eps = float(rms_eps)
        self.gate_inp: nn.Module | None = None
        self.exp_probs_b = mx.zeros((512,), dtype=mx.float32)
        self.latent_down: nn.Module | None = None
        self.latent_up: nn.Module | None = None
        self.routed_norm = mx.ones((768,), dtype=mx.float16)
        self.up_exps: nn.Module | None = None
        self.down_exps: nn.Module | None = None
        self.shared_expert = _NemoChonkDenseMLP()
        self.expert_start: int = 0
        self.expert_end: int | None = None
        self.ep_group: Any = None

    def __call__(self, x_shared: mx.array, x_routed: mx.array) -> mx.array:
        scores = mx.sigmoid(self.gate_inp(x_routed.astype(mx.float32)))
        sel_scores = scores + self.exp_probs_b
        idx = mx.argpartition(-sel_scores, self.top_k - 1, axis=-1)[..., : self.top_k]
        idx = mx.stop_gradient(idx)
        w = mx.take_along_axis(scores, idx, axis=-1)
        if self.norm_topk:
            w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
        w = w * self.routed_scale

        lat = self.latent_down(x_routed)
        if self.ep_group is not None and self.expert_end is not None:
            orig_shape = lat.shape[:-1]
            lat_dim = int(lat.shape[-1])
            k_top = int(idx.shape[-1])
            n_tok = int(np.prod(orig_shape)) if orig_shape else 1
            if n_tok <= 8:
                # Zero-extra-CB decode/verify fast path: keep Attention+Router+RoutedMoE in ONE Metal Command Buffer!
                lat_exp = mx.expand_dims(lat, (-2, -3))
                owned = (idx >= self.expert_start) & (idx < self.expert_end)
                loc_idx = mx.where(owned, idx - self.expert_start, 0).astype(mx.uint32)
                h_e = _clamped_relu2_16(self.up_exps(lat_exp, loc_idx, sorted_indices=False))
                y_e = self.down_exps(h_e, loc_idx, sorted_indices=False).squeeze(-2)
                w_loc = mx.where(owned, w, 0.0)
                routed_lat_part = (y_e.astype(mx.float32) * w_loc[..., None]).sum(axis=-2).astype(x_routed.dtype)
            else:
                lat_flat = lat.reshape(n_tok, lat_dim)
                idx_flat = idx.reshape(n_tok * k_top)
                w_flat = w.reshape(n_tok * k_top)
                mx.eval(lat_flat, idx_flat, w_flat)

                idx_np = np.asarray(idx_flat)
                active_pos = np.flatnonzero((idx_np >= self.expert_start) & (idx_np < self.expert_end))
                if active_pos.size == 0:
                    routed_lat_part = mx.zeros((*orig_shape, lat_dim), dtype=x_routed.dtype)
                else:
                    loc_exp_np = (idx_np[active_pos] - self.expert_start).astype(np.uint32)
                    tok_idx_np = (active_pos // k_top).astype(np.uint32)
                    do_sort = bool(active_pos.size >= 16)
                    if do_sort:
                        order = np.argsort(loc_exp_np, kind="stable")
                        loc_exp_np = loc_exp_np[order]
                        tok_idx_np = tok_idx_np[order]
                        active_pos = active_pos[order]
                    tok_mx = mx.array(tok_idx_np)
                    rhs_mx = mx.array(loc_exp_np)
                    lat_act = lat_flat[tok_mx][:, None, :]
                    h_e = _clamped_relu2_16(self.up_exps(lat_act, rhs_mx, sorted_indices=do_sort))
                    y_e = self.down_exps(h_e, rhs_mx, sorted_indices=do_sort).squeeze(-2)
                    w_act = w_flat[mx.array(active_pos.astype(np.uint32))][:, None]
                    y_w = (y_e.astype(mx.float32) * w_act)
                    out_f32 = mx.zeros((n_tok, lat_dim), dtype=mx.float32).at[tok_mx].add(y_w)
                    routed_lat_part = out_f32.reshape(*orig_shape, lat_dim).astype(x_routed.dtype)

            # Overlap `shared_expert(x_shared)` on Metal 4 GPU concurrently with TB5 RDMA `all_sum`!
            y_shared = self.shared_expert(x_shared)
            if hasattr(self.ep_group, "all_sum_overlapped_mlx"):
                routed_lat, y_shared = self.ep_group.all_sum_overlapped_mlx(
                    routed_lat_part, overlap_gpu=y_shared
                )
            elif hasattr(self.ep_group, "all_sum_mlx"):
                mx.async_eval(y_shared)
                routed_lat = self.ep_group.all_sum_mlx(routed_lat_part)
            else:
                routed_lat = mx.distributed.all_sum(routed_lat_part, group=self.ep_group)
            routed_lat = mx.fast.rms_norm(routed_lat, self.routed_norm.astype(routed_lat.dtype), self.rms_eps)
            return y_shared + self.latent_up(routed_lat)
        else:
            lat_exp = mx.expand_dims(lat, (-2, -3))
            do_sort = idx.size >= 64
            s_idx = idx
            if do_sort:
                s_idx, lat_exp, inv_order = _HadamardRotatedSwitchGLU._gather_sort(lat_exp, idx)
            h_e = _clamped_relu2_16(self.up_exps(lat_exp, s_idx, sorted_indices=do_sort))
            y_e = self.down_exps(h_e, s_idx, sorted_indices=do_sort)
            if do_sort:
                y_e = mx.take(y_e, inv_order, axis=0).reshape(*idx.shape, 1, -1)
            y_e = y_e.squeeze(-2)
            routed_lat = (y_e * w[..., None]).sum(axis=-2).astype(x_routed.dtype)
            routed_lat = mx.fast.rms_norm(routed_lat, self.routed_norm.astype(routed_lat.dtype), self.rms_eps)
            return self.shared_expert(x_shared) + self.latent_up(routed_lat)


class _NemoChonkLayer(nn.Module):
    def __init__(self, *, is_recurrent: bool, ffn_kind: str, rms_eps: float = 1e-5) -> None:
        super().__init__()
        self.is_recurrent = bool(is_recurrent)
        self.ffn_kind = str(ffn_kind)  # "dense", "moe", or "none"
        self.rms_eps = float(rms_eps)

        self.hc_attn_read = mx.ones((3,), dtype=mx.float32)
        self.hc_attn_mix = mx.eye(3, dtype=mx.float32)
        self.hc_attn_write = mx.ones((3,), dtype=mx.float32)
        self.attn_norm = mx.ones((3072,), dtype=mx.float16)

        self.linear_attn: _NemoChonkHouseholderGDN | None = None
        self.self_attn: _NemoChonkNoPEMQA | None = None

        self.has_ffn = self.ffn_kind in ("dense", "moe")
        self.has_shortcut_moe = self.ffn_kind == "moe"
        if self.has_ffn:
            self.hc_ffn_read = mx.ones((3,), dtype=mx.float32)
            self.hc_ffn_mix = mx.eye(3, dtype=mx.float32)
            self.hc_ffn_write = mx.ones((3,), dtype=mx.float32)
            self.ffn_norm = mx.ones((3072,), dtype=mx.float16)
        if self.has_shortcut_moe:
            self.hc_moe_read = mx.ones((3,), dtype=mx.float32)
            self.ffn_pre_exp_norm = mx.ones((3072,), dtype=mx.float16)
            self.moe: _NemoChonkLatentMoE | None = None
        elif self.ffn_kind == "dense":
            self.mlp: _NemoChonkDenseMLP | None = None

    def _read_stream(self, streams: mx.array, r_vec: mx.array, norm_w: mx.array) -> mx.array:
        s_sum = (streams.astype(mx.float32) * r_vec).sum(axis=-1).astype(streams.dtype)
        return mx.fast.rms_norm(s_sum, norm_w.astype(streams.dtype), self.rms_eps)

    @staticmethod
    def _write_stream(streams: mx.array, mix_mat: mx.array, w_vec: mx.array, update: mx.array) -> mx.array:
        mixed = streams.astype(mx.float32) @ mix_mat.T
        added = update.astype(mx.float32)[..., None] * w_vec
        return (mixed + added).astype(streams.dtype)

    def __call__(
        self,
        streams: mx.array,
        *,
        attn_mask: mx.array | str | None,
        conv_mask: mx.array | None,
        cache: Any | None,
    ) -> mx.array:
        cur = self._read_stream(streams, self.hc_attn_read, self.attn_norm)
        # Crucial MistralLarge5 invariant: shortcut_moe reads streams BEFORE attn updates streams!
        shortcut = (
            self._read_stream(streams, self.hc_moe_read, self.ffn_pre_exp_norm)
            if self.has_shortcut_moe
            else None
        )

        if self.is_recurrent:
            attn_out = self.linear_attn(cur, mask=conv_mask, cache=cache)
        else:
            attn_out = self.self_attn(cur, mask=attn_mask, cache=cache)
        streams = self._write_stream(streams, self.hc_attn_mix, self.hc_attn_write, attn_out)

        if self.has_ffn:
            ffn_in = self._read_stream(streams, self.hc_ffn_read, self.ffn_norm)
            if self.has_shortcut_moe:
                ffn_out = self.moe(ffn_in, shortcut)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self._write_stream(streams, self.hc_ffn_mix, self.hc_ffn_write, ffn_out)
        return streams


class SiliconNemoChonkModel(nn.Module):
    """Native MLX `MistralLarge5` / `NemoChonk-Nano-95B-A7B` executor."""

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        n_streams: int,
        rms_eps: float,
        layer_is_recurrent: list[bool],
        layer_ffn_kinds: list[str],
    ) -> None:
        super().__init__()
        self.model_type = "nemochonk"
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.n_streams = int(n_streams)
        self.rms_eps = float(rms_eps)
        self.embed_tokens: nn.Module = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = [
            _NemoChonkLayer(
                is_recurrent=layer_is_recurrent[i],
                ffn_kind=layer_ffn_kinds[i],
                rms_eps=self.rms_eps,
            )
            for i in range(self.num_layers)
        ]
        self.hc_head_read = mx.ones((self.n_streams,), dtype=mx.float32)
        self.output_norm = mx.ones((self.hidden_size,), dtype=mx.float16)
        self.lm_head: nn.Module = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        self._first_attn = next((i for i, r in enumerate(layer_is_recurrent) if not r), 0)
        self._first_recr = next((i for i, r in enumerate(layer_is_recurrent) if r), 0)
        self._silicon_exotic_bound = True

    def make_cache(self) -> list[Any]:
        return [ArraysCache(2) if ly.is_recurrent else KVCache() for ly in self.layers]

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        x = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        attn_mask = create_attention_mask(x, cache=cache[self._first_attn])
        conv_mask = create_ssm_mask(x, cache=cache[self._first_recr])

        streams = mx.repeat(x[..., None], self.n_streams, axis=-1)
        for ly, c in zip(self.layers, cache):
            streams = ly(streams, attn_mask=attn_mask, conv_mask=conv_mask, cache=c)

        # Last-token slice before final head norm & 262K-row lm_head during prefill chunks (>32 tokens),
        # while preserving all M logits during M<=32 speculative verification!
        if streams.shape[1] > 32 and cache[0] is not None:
            streams = streams[:, -1:, :, :]

        final_h = (streams.astype(mx.float32) * self.hc_head_read).sum(axis=-1).astype(streams.dtype)
        final_h = mx.fast.rms_norm(final_h, self.output_norm.astype(streams.dtype), self.rms_eps)
        return self.lm_head(final_h)


def load_gguf_nemochonk(
    gguf_path: str | Path,
    *,
    quantize_bits: int = 4,
    group_size: int = 64,
    ep_expert_range: tuple[int, int] | None = None,
    ep_group: Any = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Stream 2-shard `NemoChonk-Nano-95B-A7B-Preview` (`49.6 GiB`) natively (`< 54 GiB` 1N or `< 23 GiB` 4N Asym-EP)."""
    insp = MultiShardGGUFInspector(gguf_path)
    try:
        info = insp.inspect()
        arch = info["arch"]
        D = int(info["hidden_size"])
        L = int(info["num_layers"])
        V = int(info["vocab_size"])
        n_heads = int(info["num_heads"])
        head_dim = int(insp.kv_i64(f"{arch}.attention.key_length", 256))
        rms_eps = float(insp.kv_f64(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
        n_streams = int(insp.kv_i64(f"{arch}.hyper_connection.count", 3))
        top_k = int(info["num_experts_used"] or 10)
        routed_scale = float(insp.kv_f64(f"{arch}.expert_weights_scale", 3.16))
        norm_topk = bool(insp.kv_i64(f"{arch}.expert_weights_norm", 1))
        ssm_groups = int(insp.kv_i64(f"{arch}.ssm.group_count", 24))
        ssm_state = int(insp.kv_i64(f"{arch}.ssm.state_size", 128))
        ssm_inner = int(insp.kv_i64(f"{arch}.ssm.inner_size", 1536))
        ssm_conv = int(insp.kv_i64(f"{arch}.ssm.conv_kernel", 4))

        kv_arr = insp.kv_i64_array(f"{arch}.attention.head_count_kv")
        ffn_arr = insp.kv_i64_array(f"{arch}.feed_forward_length")
        exp_ffn_arr = insp.kv_i64_array(f"{arch}.expert_feed_forward_length")

        layer_is_recr = [
            (kv_arr[i] == 0) if i < len(kv_arr) else (not insp.has_tensor(f"blk.{i}.attn_k.weight") or insp.tensor_info(f"blk.{i}.attn_k.weight")["shape"][0] > head_dim)
            for i in range(L)
        ]
        layer_ffn_kinds: list[str] = []
        for i in range(L):
            if (i < len(exp_ffn_arr) and exp_ffn_arr[i] > 0) or insp.has_tensor(f"blk.{i}.ffn_up_exps.weight"):
                layer_ffn_kinds.append("moe")
            elif (i < len(ffn_arr) and ffn_arr[i] > 0) or insp.has_tensor(f"blk.{i}.ffn_up.weight"):
                layer_ffn_kinds.append("dense")
            else:
                layer_ffn_kinds.append("none")

        model = SiliconNemoChonkModel(
            vocab_size=V,
            hidden_size=D,
            num_layers=L,
            n_streams=n_streams,
            rms_eps=rms_eps,
            layer_is_recurrent=layer_is_recr,
            layer_ffn_kinds=layer_ffn_kinds,
        )

        # Embeddings & Output Head (streamed & freed immediately)
        emb_np = insp.load_tensor_f16("token_embd.weight")
        ewq, esc, ebi = mx.quantize(mx.array(emb_np), group_size=group_size, bits=quantize_bits)
        qemb = nn.QuantizedEmbedding(V, D, group_size=group_size, bits=quantize_bits, mode="affine")
        qemb.weight, qemb.scales, qemb.biases = ewq, esc, ebi
        mx.eval(qemb.weight, qemb.scales, qemb.biases)
        model.embed_tokens = qemb
        del emb_np

        model.hc_head_read = mx.array(insp.load_tensor_f16("hc_head_read.weight")).reshape(-1).astype(mx.float32)
        model.output_norm = mx.array(insp.load_tensor_f16("output_norm.weight")).reshape(-1)
        model.lm_head = _make_quant_linear_from_f16(
            insp.load_tensor_f16("output.weight"), quantize_bits=quantize_bits, group_size=group_size
        )
        mx.eval(model.hc_head_read, model.output_norm)
        gc.collect()
        mx.clear_cache()

        for i in range(L):
            ly = model.layers[i]
            ly.hc_attn_read = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_attn_read.weight")).reshape(-1).astype(mx.float32)
            ly.hc_attn_mix = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_attn_mix.weight")).reshape(n_streams, n_streams).astype(mx.float32)
            ly.hc_attn_write = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_attn_write.weight")).reshape(-1).astype(mx.float32)
            ly.attn_norm = mx.array(insp.load_tensor_f16(f"blk.{i}.attn_norm.weight")).reshape(-1)

            if ly.is_recurrent:
                gdn = _NemoChonkHouseholderGDN(
                    hidden_size=D,
                    n_heads=ssm_groups,
                    dk=ssm_state,
                    dv=ssm_inner // max(1, ssm_groups),
                    n_householder=3,
                    conv_kernel=ssm_conv,
                    rms_eps=rms_eps,
                )
                wq = insp.load_tensor_f16(f"blk.{i}.attn_q.weight")
                wk = insp.load_tensor_f16(f"blk.{i}.attn_k.weight")
                wv = insp.load_tensor_f16(f"blk.{i}.attn_v.weight")
                gdn.in_proj_qkv = _make_quant_linear_from_f16(
                    np.concatenate([wq, wk, wv], axis=0), quantize_bits=quantize_bits, group_size=group_size
                )
                del wq, wk, wv
                gdn.attn_gate = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.attn_gate.weight"), quantize_bits=quantize_bits, group_size=group_size
                )
                gdn.ssm_beta = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.ssm_beta.weight"), quantize_bits=8, group_size=64
                )
                gdn.ssm_alpha = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.ssm_alpha.weight"), quantize_bits=8, group_size=64
                )
                cw = mx.array(insp.load_tensor_f16(f"blk.{i}.ssm_conv1d.weight"))
                gdn.conv1d.weight = cw[..., None] if cw.ndim == 2 else cw
                ssm_a_name = f"blk.{i}.ssm_a.weight" if insp.has_tensor(f"blk.{i}.ssm_a.weight") else f"blk.{i}.ssm_a"
                ssm_a = mx.array(insp.load_tensor_f16(ssm_a_name)).reshape(-1).astype(mx.float32)
                gdn.A_log = mx.log(mx.maximum(-ssm_a, 1e-6))
                gdn.dt_bias = mx.array(insp.load_tensor_f16(f"blk.{i}.ssm_dt.bias")).reshape(-1).astype(mx.float32)
                gdn.ssm_norm = mx.array(insp.load_tensor_f16(f"blk.{i}.ssm_norm.weight")).reshape(-1)
                gdn.out_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.attn_output.weight"),
                    quantize_bits=quantize_bits,
                    group_size=group_size,
                )
                mx.eval(gdn.conv1d.weight, gdn.A_log, gdn.dt_bias, gdn.ssm_norm)
                ly.linear_attn = gdn
            else:
                n_kv = int(kv_arr[i]) if (i < len(kv_arr) and kv_arr[i] > 0) else 1
                mqa = _NemoChonkNoPEMQA(n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
                wq = insp.load_tensor_f16(f"blk.{i}.attn_q.weight")
                wk = insp.load_tensor_f16(f"blk.{i}.attn_k.weight")
                wv = insp.load_tensor_f16(f"blk.{i}.attn_v.weight")
                mqa.qkv_proj = _make_quant_linear_from_f16(
                    np.concatenate([wq, wk, wv], axis=0), quantize_bits=quantize_bits, group_size=group_size
                )
                del wq, wk, wv
                mqa.o_proj = _make_quant_linear_from_f16(
                    insp.load_tensor_f16(f"blk.{i}.attn_output.weight"),
                    quantize_bits=quantize_bits,
                    group_size=group_size,
                )
                ly.self_attn = mqa

            if ly.has_ffn:
                ly.hc_ffn_read = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_ffn_read.weight")).reshape(-1).astype(mx.float32)
                ly.hc_ffn_mix = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_ffn_mix.weight")).reshape(n_streams, n_streams).astype(mx.float32)
                ly.hc_ffn_write = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_ffn_write.weight")).reshape(-1).astype(mx.float32)
                ly.ffn_norm = mx.array(insp.load_tensor_f16(f"blk.{i}.ffn_norm.weight")).reshape(-1)

                if ly.ffn_kind == "dense":
                    dmlp = _NemoChonkDenseMLP()
                    dmlp.up_proj = _make_quant_linear_from_f16(
                        insp.load_tensor_f16(f"blk.{i}.ffn_up.weight"),
                        quantize_bits=quantize_bits,
                        group_size=group_size,
                    )
                    dmlp.down_proj = _make_quant_linear_from_f16(
                        insp.load_tensor_f16(f"blk.{i}.ffn_down.weight"),
                        quantize_bits=quantize_bits,
                        group_size=group_size,
                    )
                    ly.mlp = dmlp
                elif ly.ffn_kind == "moe":
                    ly.hc_moe_read = mx.array(insp.load_tensor_f16(f"blk.{i}.hc_moe_read.weight")).reshape(-1).astype(mx.float32)
                    ly.ffn_pre_exp_norm = mx.array(insp.load_tensor_f16(f"blk.{i}.ffn_pre_exp_norm.weight")).reshape(-1)
                    moe = _NemoChonkLatentMoE(
                        top_k=top_k, routed_scale=routed_scale, norm_topk=norm_topk, rms_eps=rms_eps
                    )
                    gate_w = mx.array(insp.load_tensor_f16(f"blk.{i}.ffn_gate_inp.weight")).astype(mx.float32)
                    glin = nn.Linear(int(gate_w.shape[1]), int(gate_w.shape[0]), bias=False)
                    glin.weight = gate_w
                    moe.gate_inp = glin
                    moe.exp_probs_b = mx.array(insp.load_tensor_f16(f"blk.{i}.exp_probs_b.bias")).reshape(-1).astype(mx.float32)
                    moe.latent_down = _make_quant_linear_from_f16(
                        insp.load_tensor_f16(f"blk.{i}.ffn_latent_down.weight"), quantize_bits=8, group_size=64
                    )
                    moe.latent_up = _make_quant_linear_from_f16(
                        insp.load_tensor_f16(f"blk.{i}.ffn_latent_up.weight"), quantize_bits=8, group_size=64
                    )
                    moe.routed_norm = mx.array(insp.load_tensor_f16(f"blk.{i}.ffn_routed_norm.weight")).reshape(-1)
                    moe.shared_expert.up_proj = _make_quant_linear_from_f16(
                        insp.load_tensor_f16(f"blk.{i}.ffn_up_shexp.weight"),
                        quantize_bits=quantize_bits,
                        group_size=group_size,
                    )
                    moe.shared_expert.down_proj = _make_quant_linear_from_f16(
                        insp.load_tensor_f16(f"blk.{i}.ffn_down_shexp.weight"),
                        quantize_bits=quantize_bits,
                        group_size=group_size,
                    )
                    e_st = ep_expert_range[0] if ep_expert_range is not None else 0
                    e_en = ep_expert_range[1] if ep_expert_range is not None else None
                    moe.expert_start = int(e_st)
                    moe.expert_end = None if e_en is None else int(e_en)
                    moe.ep_group = ep_group
                    # Stream 512-expert MXFP4 tensors in 32-expert slices (only owned experts when Asym-EP active!)
                    moe.up_exps = _stream_3d_experts_to_qswitch(
                        insp,
                        f"blk.{i}.ffn_up_exps.weight",
                        quantize_bits=quantize_bits,
                        group_size=group_size,
                        expert_chunk=32,
                        expert_start=e_st,
                        expert_end=e_en,
                    )
                    moe.down_exps = _stream_3d_experts_to_qswitch(
                        insp,
                        f"blk.{i}.ffn_down_exps.weight",
                        quantize_bits=quantize_bits,
                        group_size=group_size,
                        expert_chunk=32,
                        expert_start=e_st,
                        expert_end=e_en,
                    )
                    mx.eval(
                        ly.hc_moe_read,
                        ly.ffn_pre_exp_norm,
                        moe.gate_inp.weight,
                        moe.exp_probs_b,
                        moe.routed_norm,
                    )
                    ly.moe = moe
                mx.eval(ly.hc_ffn_read, ly.hc_ffn_mix, ly.hc_ffn_write, ly.ffn_norm)

            mx.eval(ly.hc_attn_read, ly.hc_attn_mix, ly.hc_attn_write, ly.attn_norm)
            if (i + 1) % 2 == 0:
                gc.collect()
                mx.clear_cache()

        gc.collect()
        mx.clear_cache()
        return model, {"loader": "libgguf_loader_multishard_nemochonk", "shards": len(insp.shards)}
    finally:
        insp.close()


def load_exotic_gguf(
    gguf_path: str | Path,
    *,
    quantize_bits: int = 4,
    group_size: int = 64,
    ep_expert_range: tuple[int, int] | None = None,
    ep_group: Any = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Dispatch `qwen4exp` (`Pack-of-Pups`) or `nemochonk` (`MistralLarge5`) to its native executor."""
    insp = MultiShardGGUFInspector(gguf_path)
    try:
        arch = str(insp.inspect().get("arch", "")).lower()
    finally:
        insp.close()

    if arch == "qwen4exp":
        return load_gguf_qwen4exp_ptq1s(gguf_path, quantize_bits=quantize_bits, group_size=group_size)
    if arch in ("nemochonk", "mistral_large5", "mistrallarge5"):
        return load_gguf_nemochonk(
            gguf_path,
            quantize_bits=quantize_bits,
            group_size=group_size,
            ep_expert_range=ep_expert_range,
            ep_group=ep_group,
        )
    raise ValueError(f"Unsupported exotic GGUF arch: {arch}")
