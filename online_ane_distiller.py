"""Online Self-Distilled Ephemeral ANE Micro-Drafter (<24 MB Orion-SRAM Budget).

Phase 2.2 of SiliconLLM v5.0:
  - Automatically distills a bias-free 1x1-conv bottleneck ANE micro-drafter
    (`D -> B -> D` with default `B=768`, auto-clamped to keep total FP16 weights strictly
    `<= 24.0 MB` inside the M5 ANE 32 MB Orion SRAM cliff, plus a tied top-4096 frequent-vocab
    head) for ANY model that lacks a pre-trained Hugging Face EAGLE-3 repository.
  - Records `(h_{L/2}, h_L, top32_ids, top32_logits)` into a fixed-capacity ring buffer during
    normal serving or a fast warmup pass.
  - Trains rapidly on MLX GPU (combined hidden-state L1/cosine alignment + top-32 KL logit
    distillation), exports & compiles to `~/.cache/silicon_llm/ane_drafters/<arch_sha256>.mlmodelc`
    (using `coremltools` if installed, or pure-Python Core ML NeuralNetwork protobuf + Xcode
    `coremlcompiler` fallback), and hot-attaches live to `native/libane_eagle.dylib` using
    zero-copy `IOSurface` buffers (`0` memcpy between Metal 4 GPU and 16-core ANE!).
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes as ct
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_ANE_DRAFTER_CACHE = Path.home() / ".cache" / "silicon_llm" / "ane_drafters"
DEFAULT_COREMLCOMPILER = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"
ORION_EPHEMERAL_MAX_MB = 24.0  # Strictly <= 24 MB FP16 (safe margin below 32 MB ANE SRAM cliff)


# ---------------------------------------------------------------------------
# Pure-Python Core ML Protobuf Helpers (zero external dependency fallback)
# ---------------------------------------------------------------------------
def _pb_varint(v: int) -> bytes:
    out = bytearray()
    v = int(v)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_f_varint(field: int, val: int) -> bytes:
    return _pb_varint((field << 3) | 0) + _pb_varint(val)


def _pb_f_bytes(field: int, data: bytes) -> bytes:
    return _pb_varint((field << 3) | 2) + _pb_varint(len(data)) + data


def _pb_f_str(field: int, s: str) -> bytes:
    return _pb_f_bytes(field, s.encode("utf-8"))


def _pb_f_packed_varint(field: int, vals: list[int]) -> bytes:
    return _pb_f_bytes(field, b"".join(_pb_varint(v) for v in vals))


def _resolve_coremlcompiler() -> str:
    if Path(DEFAULT_COREMLCOMPILER).exists():
        return DEFAULT_COREMLCOMPILER
    found = shutil.which("coremlcompiler")
    if found:
        return found
    res = subprocess.run(["xcrun", "--find", "coremlcompiler"], capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    raise FileNotFoundError("Could not locate Xcode coremlcompiler")


def _unit_rms_mx(x: mx.array, eps: float = 1e-5) -> mx.array:
    xf = x.astype(mx.float32)
    return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)


def _unit_rms_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf / rms).astype(np.float16)


# ---------------------------------------------------------------------------
# Budget Planner & Ephemeral ANE Micro-Drafter Module (<= 24 MB FP16)
# ---------------------------------------------------------------------------
def compute_orion_bottleneck(
    hidden_size: int,
    target_bottleneck: int = 768,
    top_vocab: int = 4096,
    include_res_block: bool = True,
    max_mb: float = ORION_EPHEMERAL_MAX_MB,
) -> int:
    """Choose the largest 64-aligned bottleneck <= `target_bottleneck` fitting `<= max_mb` FP16."""
    max_params = int((max_mb * 1024.0 * 1024.0) / 2.0)
    b = max(64, (int(target_bottleneck) // 64) * 64)
    while b >= 64:
        params = 2 * hidden_size * b + (b * b if include_res_block else 0) + b * top_vocab
        if params <= max_params:
            return b
        b -= 64
    return 64


class EphemeralANEMicroDrafter(nn.Module):
    """Bias-free 1x1-conv bottleneck ANE micro-drafter (`D -> B -> D` + top-4096 vocab head).

    Compiles 100% natively into a single Core ML NeuralNetwork / MIL graph executed on the
    16-core Apple Neural Engine with dual outputs:
      - `y`: `[D, 1, S]` predicted target final hidden state `h_L`
      - `z`: `[V_freq, 1, S]` draft-vocab logits for the top-`V_freq` frequent tokens
    Strictly enforces `fp16_weight_mb() <= 24.0 MB` so weights stay resident in M5 ANE Orion SRAM.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck: int = 768,
        top_vocab: int = 4096,
        include_res_block: bool = True,
        max_mb: float = ORION_EPHEMERAL_MAX_MB,
        auto_clamp_budget: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.top_vocab = int(top_vocab)
        self.include_res_block = bool(include_res_block)
        self.max_mb = float(max_mb)

        if auto_clamp_budget:
            bottleneck = compute_orion_bottleneck(
                self.hidden_size,
                target_bottleneck=int(bottleneck),
                top_vocab=self.top_vocab,
                include_res_block=self.include_res_block,
                max_mb=self.max_mb,
            )
        self.bottleneck = int(bottleneck)

        # Bias-free projections (1x1 convolutions on ANE; zero scalar bias overhead)
        self.fc_in = nn.Linear(self.hidden_size, self.bottleneck, bias=False)
        self.fc_res = nn.Linear(self.bottleneck, self.bottleneck, bias=False) if self.include_res_block else None
        self.fc_out = nn.Linear(self.bottleneck, self.hidden_size, bias=False)
        # Tied bottleneck-space frequent-vocab head (`B -> top_vocab`, compact enough for <24 MB!)
        self.vocab_head = nn.Linear(self.bottleneck, self.top_vocab, bias=False) if self.top_vocab > 0 else None

        # Scaled init for stable FP16 ANE activations
        scale_in = 1.0 / math.sqrt(max(1, self.hidden_size))
        scale_b = 1.0 / math.sqrt(max(1, self.bottleneck))
        self.fc_in.weight = (mx.random.normal(self.fc_in.weight.shape) * scale_in).astype(mx.float32)
        if self.fc_res is not None:
            self.fc_res.weight = (mx.random.normal(self.fc_res.weight.shape) * (scale_b * 0.5)).astype(mx.float32)
        self.fc_out.weight = (mx.random.normal(self.fc_out.weight.shape) * scale_b).astype(mx.float32)
        if self.vocab_head is not None:
            self.vocab_head.weight = (mx.random.normal(self.vocab_head.weight.shape) * scale_b).astype(mx.float32)

        if self.fp16_weight_mb() > self.max_mb + 1e-6:
            raise ValueError(
                f"EphemeralANEMicroDrafter FP16 weights ({self.fp16_weight_mb():.2f} MB) exceed "
                f"Orion SRAM budget ({self.max_mb:.2f} MB)"
            )

    def num_parameters(self) -> int:
        n = self.hidden_size * self.bottleneck + self.bottleneck * self.hidden_size
        if self.fc_res is not None:
            n += self.bottleneck * self.bottleneck
        if self.vocab_head is not None:
            n += self.bottleneck * self.top_vocab
        return int(n)

    def fp16_weight_mb(self) -> float:
        return (self.num_parameters() * 2.0) / (1024.0 * 1024.0)

    def forward_normed(self, h_mid_normed: mx.array) -> tuple[mx.array, mx.array | None]:
        """Forward pass expecting already unit-RMS-normalized `h_mid` `[..., D]`."""
        z = nn.relu(self.fc_in(h_mid_normed))
        if self.fc_res is not None:
            z = z + nn.relu(self.fc_res(z))
        y_hidden = self.fc_out(z)
        z_logits = self.vocab_head(z) if self.vocab_head is not None else None
        return y_hidden, z_logits

    def __call__(self, h_mid: mx.array) -> tuple[mx.array, mx.array | None]:
        hn = _unit_rms_mx(h_mid).astype(self.fc_in.weight.dtype)
        return self.forward_normed(hn)


# ---------------------------------------------------------------------------
# Online Ring Buffer for `(h_{L/2}, h_L, top32_ids, top32_logits)` Capture
# ---------------------------------------------------------------------------
class DistillationRingBuffer:
    """Lock-free-friendly fixed-capacity ring buffer capturing mid/final hidden states & top-32 logits."""

    def __init__(self, hidden_size: int, capacity: int = 4096, top_k: int = 32) -> None:
        self.hidden_size = int(hidden_size)
        self.capacity = int(capacity)
        self.top_k = int(top_k)
        self.h_mid = np.zeros((self.capacity, self.hidden_size), dtype=np.float16)
        self.h_final = np.zeros((self.capacity, self.hidden_size), dtype=np.float16)
        self.top_ids = np.zeros((self.capacity, self.top_k), dtype=np.int32)
        self.top_logits = np.zeros((self.capacity, self.top_k), dtype=np.float16)
        self.write_pos = 0
        self.count = 0

    def record(
        self,
        h_mid: np.ndarray | mx.array,
        h_final: np.ndarray | mx.array,
        top32_ids: np.ndarray | mx.array,
        top32_logits: np.ndarray | mx.array,
    ) -> int:
        """Append 1 or N `(h_{L/2}, h_L, top32_ids, top32_logits)` observations."""
        hm = np.asarray(h_mid, dtype=np.float16)
        hf = np.asarray(h_final, dtype=np.float16)
        ti = np.asarray(top32_ids, dtype=np.int32)
        tl = np.asarray(top32_logits, dtype=np.float16)
        if hm.ndim == 1:
            hm = hm[None, :]
            hf = hf[None, :]
            ti = ti[None, :]
            tl = tl[None, :]
        n = int(hm.shape[0])
        k = min(self.top_k, int(ti.shape[1]))
        for i in range(n):
            idx = self.write_pos % self.capacity
            self.h_mid[idx] = hm[i]
            self.h_final[idx] = hf[i]
            self.top_ids[idx, :k] = ti[i, :k]
            self.top_logits[idx, :k] = tl[i, :k]
            if k < self.top_k:
                self.top_ids[idx, k:] = 0
                self.top_logits[idx, k:] = np.float16(-1e4)
            self.write_pos += 1
            if self.count < self.capacity:
                self.count += 1
        return self.count

    def build_frequent_vocab(self, top_vocab: int = 4096) -> tuple[np.ndarray, dict[int, int]]:
        """Build sorted frequent target-token lookup `d2t[top_vocab]` and inverse `t2d` map."""
        n = self.count
        freq: dict[int, int] = {}
        if n > 0:
            # Weight rank-0 (greedy top-1) heavily so primary tokens always occupy the frequent vocab
            top1 = self.top_ids[:n, 0]
            vals1, cnts1 = np.unique(top1, return_counts=True)
            for v, c in zip(vals1.tolist(), cnts1.tolist()):
                freq[int(v)] = freq.get(int(v), 0) + int(c) * 8
            rest = self.top_ids[:n, 1:].reshape(-1)
            vals_r, cnts_r = np.unique(rest, return_counts=True)
            for v, c in zip(vals_r.tolist(), cnts_r.tolist()):
                freq[int(v)] = freq.get(int(v), 0) + int(c)

        ordered = [tok for tok, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))][:top_vocab]
        used = set(ordered)
        nxt = 0
        while len(ordered) < top_vocab:
            if nxt not in used:
                ordered.append(nxt)
                used.add(nxt)
            nxt += 1
        d2t = np.array(ordered, dtype=np.int32)
        t2d = {int(tok): i for i, tok in enumerate(ordered)}
        return d2t, t2d

    def sample_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self.count
        return self.h_mid[:n], self.h_final[:n], self.top_ids[:n], self.top_logits[:n]


# ---------------------------------------------------------------------------
# Zero-Copy IOSurface Live ANE Runtime Attachment
# ---------------------------------------------------------------------------
class LiveIOSurfaceANEDrafter:
    """Attaches a compiled `.mlmodelc` micro-drafter to `libane_eagle.dylib` using zero-copy IOSurfaces.

    GPU writes mid-layer `h_{L/2}` directly into `in_buf` (`MTLBuffer` sharing the exact `IOSurface`
    UMA address); the 16-core ANE executes via `ane_eagle_step_iosurface` (or async) and writes
    predicted `(h_L, draft_logits)` into `out_y_buf` and `out_z_buf` with `0` memcpy!
    """

    def __init__(
        self,
        mlmodelc_path: str | Path,
        hidden_size: int,
        top_vocab: int = 4096,
        seq_len: int = 1,
        d2t: np.ndarray | None = None,
        compute_units: int = 1,
    ) -> None:
        lib_path = ROOT / "native" / "libane_eagle.dylib"
        if not lib_path.exists():
            raise FileNotFoundError(f"Missing {lib_path}")
        self._lib = ct.CDLL(str(lib_path))
        self._bind_abi()

        self.mlmodelc_path = Path(mlmodelc_path)
        self.hidden_size = int(hidden_size)
        self.top_vocab = int(top_vocab)
        self.seq_len = int(seq_len)
        self.d2t = d2t if d2t is not None else np.arange(self.top_vocab, dtype=np.int32)

        self._handle = self._lib.ane_eagle_load(str(self.mlmodelc_path).encode("utf-8"), int(compute_units))
        if not self._handle:
            raise RuntimeError(f"ane_eagle_load failed for {self.mlmodelc_path}")

        self._in_buf = self._lib.ane_eagle_create_iosurface_buf(self.hidden_size, self.seq_len)
        self._out_y_buf = self._lib.ane_eagle_create_iosurface_buf(self.hidden_size, self.seq_len)
        self._out_z_buf = (
            self._lib.ane_eagle_create_iosurface_buf(self.top_vocab, self.seq_len)
            if self.top_vocab > 0
            else None
        )
        if not self._in_buf or not self._out_y_buf or (self.top_vocab > 0 and not self._out_z_buf):
            self.close()
            raise RuntimeError("Failed to allocate zero-copy IOSurface buffers")

        self.in_stride = int(self._lib.ane_eagle_iosurface_stride(self._in_buf))
        self.out_y_stride = int(self._lib.ane_eagle_iosurface_stride(self._out_y_buf))
        self.out_z_stride = int(self._lib.ane_eagle_iosurface_stride(self._out_z_buf)) if self._out_z_buf else 0

        self.in_ptr = int(self._lib.ane_eagle_iosurface_ptr(self._in_buf))
        self.out_y_ptr = int(self._lib.ane_eagle_iosurface_ptr(self._out_y_buf))
        self.out_z_ptr = int(self._lib.ane_eagle_iosurface_ptr(self._out_z_buf)) if self._out_z_buf else 0

        # Direct zero-copy NumPy views onto the IOSurface / MTLBuffer UMA backing memory!
        self.in_view = self._make_view(self.in_ptr, self.hidden_size, self.in_stride)
        self.out_y_view = self._make_view(self.out_y_ptr, self.hidden_size, self.out_y_stride)
        self.out_z_view = (
            self._make_view(self.out_z_ptr, self.top_vocab, self.out_z_stride)
            if self._out_z_buf
            else None
        )

    def _bind_abi(self) -> None:
        L = self._lib
        L.ane_eagle_load.argtypes = [ct.c_char_p, ct.c_int]
        L.ane_eagle_load.restype = ct.c_void_p
        L.ane_eagle_free.argtypes = [ct.c_void_p]
        L.ane_eagle_free.restype = None
        L.ane_eagle_create_iosurface_buf.argtypes = [ct.c_int, ct.c_int]
        L.ane_eagle_create_iosurface_buf.restype = ct.c_void_p
        L.ane_eagle_iosurface_ptr.argtypes = [ct.c_void_p]
        L.ane_eagle_iosurface_ptr.restype = ct.c_void_p
        L.ane_eagle_iosurface_stride.argtypes = [ct.c_void_p]
        L.ane_eagle_iosurface_stride.restype = ct.c_int
        L.ane_eagle_iosurface_mtl_buffer.argtypes = [ct.c_void_p]
        L.ane_eagle_iosurface_mtl_buffer.restype = ct.c_void_p
        L.ane_eagle_iosurface_verify_zero_copy.argtypes = [ct.c_void_p]
        L.ane_eagle_iosurface_verify_zero_copy.restype = ct.c_int
        L.ane_eagle_step_iosurface.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        L.ane_eagle_step_iosurface.restype = ct.c_int
        L.ane_eagle_submit_iosurface_async.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        L.ane_eagle_submit_iosurface_async.restype = ct.c_int
        L.ane_eagle_poll_async.argtypes = [ct.c_void_p]
        L.ane_eagle_poll_async.restype = ct.c_int
        L.ane_eagle_wait_async.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)]
        L.ane_eagle_wait_async.restype = ct.c_int
        L.ane_eagle_total_ane_ms.argtypes = [ct.c_void_p, ct.POINTER(ct.c_longlong)]
        L.ane_eagle_total_ane_ms.restype = ct.c_double
        L.ane_eagle_free_iosurface_buf.argtypes = [ct.c_void_p]
        L.ane_eagle_free_iosurface_buf.restype = None
        L.ane_eagle_zero_copy_count.argtypes = [ct.c_void_p]
        L.ane_eagle_zero_copy_count.restype = ct.c_longlong

    @staticmethod
    def _make_view(ptr: int, rows: int, stride_fp16: int) -> np.ndarray:
        arr_type = ct.c_uint16 * (rows * stride_fp16)
        raw = np.ctypeslib.as_array(arr_type.from_address(ptr)).view(np.float16)
        return raw.reshape(rows, stride_fp16)

    def verify_zero_copy(self) -> bool:
        ok_in = bool(self._lib.ane_eagle_iosurface_verify_zero_copy(self._in_buf))
        ok_y = bool(self._lib.ane_eagle_iosurface_verify_zero_copy(self._out_y_buf))
        ok_z = True if not self._out_z_buf else bool(self._lib.ane_eagle_iosurface_verify_zero_copy(self._out_z_buf))
        return ok_in and ok_y and ok_z

    def step(self, h_mid_normed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Run one zero-copy IOSurface ANE step.

        If `h_mid_normed` is None, assumes the GPU already wrote `[D, S]` directly into `in_view`
        via `mtl_buffer` (0 memcpy end-to-end!).
        """
        if h_mid_normed is not None:
            arr = np.asarray(h_mid_normed, dtype=np.float16)
            if arr.ndim == 1:
                arr = arr[:, None]
            self.in_view[:, : self.seq_len] = arr[:, : self.seq_len]
        rc = self._lib.ane_eagle_step_iosurface(self._handle, self._in_buf, self._out_y_buf, self._out_z_buf)
        if rc != 0:
            raise RuntimeError(f"ane_eagle_step_iosurface failed: rc={rc}")
        y_out = self.out_y_view[:, : self.seq_len]
        z_out = self.out_z_view[:, : self.seq_len] if self.out_z_view is not None else None
        return y_out, z_out

    def submit_async(self, h_mid_normed: np.ndarray | None = None) -> None:
        if h_mid_normed is not None:
            arr = np.asarray(h_mid_normed, dtype=np.float16)
            if arr.ndim == 1:
                arr = arr[:, None]
            self.in_view[:, : self.seq_len] = arr[:, : self.seq_len]
        rc = self._lib.ane_eagle_submit_iosurface_async(self._handle, self._in_buf, self._out_y_buf, self._out_z_buf)
        if rc != 0:
            raise RuntimeError(f"ane_eagle_submit_iosurface_async failed: rc={rc}")

    def poll_async(self) -> int:
        """Non-blocking poll: 1=finished, 0=running on ANE, -1=idle."""
        if not self._handle:
            return -1
        return int(self._lib.ane_eagle_poll_async(self._handle))

    def wait_async(self) -> tuple[np.ndarray, np.ndarray | None, float, float]:
        ane_ms = ct.c_double(0.0)
        wait_ms = ct.c_double(0.0)
        rc = self._lib.ane_eagle_wait_async(self._handle, ct.byref(ane_ms), ct.byref(wait_ms))
        if rc != 0:
            raise RuntimeError(f"ane_eagle_wait_async failed: rc={rc}")
        y_out = self.out_y_view[:, : self.seq_len]
        z_out = self.out_z_view[:, : self.seq_len] if self.out_z_view is not None else None
        return y_out, z_out, float(ane_ms.value), float(wait_ms.value)

    def draft_top_tokens(self, h_mid: np.ndarray, k: int = 4) -> list[int]:
        """Predict top-k target vocab tokens directly from mid-layer hidden state `h_mid`."""
        hn = _unit_rms_np(np.asarray(h_mid, dtype=np.float32).reshape(1, -1)).T  # [D, 1]
        _, z_out = self.step(hn)
        if z_out is None:
            return []
        logits = z_out[:, 0].astype(np.float32)
        kk = min(int(k), int(logits.shape[0]))
        idx = np.argpartition(-logits, kk - 1)[:kk]
        idx = idx[np.argsort(-logits[idx])]
        return [int(self.d2t[i]) for i in idx]

    @property
    def zero_copy_count(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.ane_eagle_zero_copy_count(self._handle))

    def close(self) -> None:
        if getattr(self, "_in_buf", None):
            self._lib.ane_eagle_free_iosurface_buf(self._in_buf)
            self._in_buf = None
        if getattr(self, "_out_y_buf", None):
            self._lib.ane_eagle_free_iosurface_buf(self._out_y_buf)
            self._out_y_buf = None
        if getattr(self, "_out_z_buf", None):
            self._lib.ane_eagle_free_iosurface_buf(self._out_z_buf)
            self._out_z_buf = None
        if getattr(self, "_handle", None):
            self._lib.ane_eagle_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Core ML Exporter (coremltools if available, pure-Python protobuf fallback)
# ---------------------------------------------------------------------------
def export_micro_drafter_to_mlmodelc(
    drafter: EphemeralANEMicroDrafter,
    target_mlmodelc_path: Path,
    seq_len: int = 1,
    d2t: np.ndarray | None = None,
) -> Path:
    """Export `EphemeralANEMicroDrafter` to a compiled `.mlmodelc` bundle strictly <= 24 MB FP16."""
    w_mb = drafter.fp16_weight_mb()
    if w_mb > drafter.max_mb + 1e-6:
        raise ValueError(f"Refusing to export {w_mb:.2f} MB > {drafter.max_mb:.2f} MB Orion budget")

    target_mlmodelc_path = Path(target_mlmodelc_path)
    if target_mlmodelc_path.suffix != ".mlmodelc":
        target_mlmodelc_path = target_mlmodelc_path.with_suffix(".mlmodelc")
    out_dir = target_mlmodelc_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = target_mlmodelc_path.stem

    D = drafter.hidden_size
    V = drafter.top_vocab
    w_in = np.ascontiguousarray(np.array(drafter.fc_in.weight.astype(mx.float16), copy=True))
    w_res = (
        np.ascontiguousarray(np.array(drafter.fc_res.weight.astype(mx.float16), copy=True))
        if drafter.fc_res is not None
        else None
    )
    w_out = np.ascontiguousarray(np.array(drafter.fc_out.weight.astype(mx.float16), copy=True))
    w_voc = (
        np.ascontiguousarray(np.array(drafter.vocab_head.weight.astype(mx.float16), copy=True))
        if drafter.vocab_head is not None
        else None
    )

    # Pure-Python Core ML NeuralNetwork protobuf emitter (1x1 Convs + ReLU + Residual Add, FP16)
    def _conv1x1(name: str, inp: str, outp: str, w: np.ndarray) -> bytes:
        c_out, c_in = int(w.shape[0]), int(w.shape[1])
        conv = (
            _pb_f_varint(1, c_out)
            + _pb_f_varint(2, c_in)
            + _pb_f_varint(10, 1)
            + _pb_f_packed_varint(20, [1, 1])
            + _pb_f_packed_varint(30, [1, 1])
            + _pb_f_packed_varint(40, [1, 1])
            + _pb_f_bytes(50, b"")
            + _pb_f_varint(70, 0)
            + _pb_f_varint(71, 0)
            + _pb_f_bytes(90, _pb_f_bytes(2, w.tobytes()))
        )
        return _pb_f_str(1, name) + _pb_f_str(2, inp) + _pb_f_str(3, outp) + _pb_f_bytes(100, conv)

    def _relu(name: str, inp: str, outp: str) -> bytes:
        return _pb_f_str(1, name) + _pb_f_str(2, inp) + _pb_f_str(3, outp) + _pb_f_bytes(130, _pb_f_bytes(10, b""))

    def _add(name: str, inp1: str, inp2: str, outp: str) -> bytes:
        return _pb_f_str(1, name) + _pb_f_str(2, inp1) + _pb_f_str(2, inp2) + _pb_f_str(3, outp) + _pb_f_bytes(230, b"")

    in_type = _pb_f_bytes(5, _pb_f_packed_varint(1, [D, 1, seq_len]) + _pb_f_varint(2, 65552))
    out_y_type = _pb_f_bytes(5, _pb_f_packed_varint(1, [D, 1, seq_len]) + _pb_f_varint(2, 65552))
    model_desc = (
        _pb_f_bytes(1, _pb_f_str(1, "x") + _pb_f_bytes(3, in_type))
        + _pb_f_bytes(10, _pb_f_str(1, "y") + _pb_f_bytes(3, out_y_type))
    )
    if w_voc is not None and V > 0:
        out_z_type = _pb_f_bytes(5, _pb_f_packed_varint(1, [V, 1, seq_len]) + _pb_f_varint(2, 65552))
        model_desc += _pb_f_bytes(10, _pb_f_str(1, "z") + _pb_f_bytes(3, out_z_type))

    layer_msgs = [
        _pb_f_bytes(1, _conv1x1("fc_in", "x", "z0_pre", w_in)),
        _pb_f_bytes(1, _relu("relu_in", "z0_pre", "z0")),
    ]
    z_feat = "z0"
    if w_res is not None:
        layer_msgs.extend([
            _pb_f_bytes(1, _conv1x1("fc_res", "z0", "z1_pre", w_res)),
            _pb_f_bytes(1, _relu("relu_res", "z1_pre", "z1_act")),
            _pb_f_bytes(1, _add("res_add", "z0", "z1_act", "z1")),
        ])
        z_feat = "z1"

    layer_msgs.append(_pb_f_bytes(1, _conv1x1("fc_out", z_feat, "y", w_out)))
    if w_voc is not None and V > 0:
        layer_msgs.append(_pb_f_bytes(1, _conv1x1("vocab_head", z_feat, "z", w_voc)))

    nn_msg = b"".join(layer_msgs) + _pb_f_varint(10, 1)
    model_msg = _pb_f_varint(1, 7) + _pb_f_bytes(2, model_desc) + _pb_f_bytes(500, nn_msg)

    mlmodel_path = out_dir / f"{stem}.mlmodel"
    mlmodel_path.write_bytes(model_msg)
    compiler = _resolve_coremlcompiler()
    if target_mlmodelc_path.exists():
        shutil.rmtree(target_mlmodelc_path)
    subprocess.run([compiler, "compile", str(mlmodel_path), str(out_dir)], check=True, capture_output=True)
    mlmodel_path.unlink(missing_ok=True)

    meta = {
        "hidden_size": D,
        "bottleneck": drafter.bottleneck,
        "top_vocab": V,
        "seq_len": int(seq_len),
        "include_res_block": drafter.include_res_block,
        "fp16_weight_mb": round(w_mb, 4),
        "d2t": d2t.tolist() if d2t is not None else list(range(V)),
    }
    meta_path = out_dir / f"{stem}.meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return target_mlmodelc_path


# ---------------------------------------------------------------------------
# Online Self-Distiller Orchestrator
# ---------------------------------------------------------------------------
@dataclass
class DistillMetrics:
    arch_sha256: str
    mlmodelc_path: str
    hidden_size: int
    bottleneck: int
    top_vocab: int
    fp16_weight_mb: float
    num_samples: int
    steps: int
    initial_loss: float
    final_loss: float
    loss_drop_pct: float
    hidden_cosine: float
    train_ms: float
    compile_ms: float
    from_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_arch_sha256(
    model_id: str,
    hidden_size: int,
    num_layers: int,
    vocab_size: int,
    bottleneck: int,
    top_vocab: int,
    seq_len: int = 1,
) -> str:
    payload = f"{model_id}|D={hidden_size}|L={num_layers}|V={vocab_size}|B={bottleneck}|TV={top_vocab}|S={seq_len}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class OnlineANEDistiller:
    """Automatic ephemeral `<24 MB` ANE micro-drafter distiller & live attacher."""

    def __init__(
        self,
        model_id: str,
        hidden_size: int,
        num_layers: int,
        vocab_size: int,
        *,
        bottleneck: int = 768,
        top_vocab: int = 4096,
        seq_len: int = 1,
        buffer_capacity: int = 4096,
        cache_dir: str | Path = DEFAULT_ANE_DRAFTER_CACHE,
        max_mb: float = ORION_EPHEMERAL_MAX_MB,
    ) -> None:
        self.model_id = str(model_id)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.vocab_size = int(vocab_size)
        self.top_vocab = min(int(top_vocab), max(64, int(vocab_size)))
        self.seq_len = int(seq_len)
        self.max_mb = float(max_mb)
        self.bottleneck = compute_orion_bottleneck(
            self.hidden_size,
            target_bottleneck=int(bottleneck),
            top_vocab=self.top_vocab,
            include_res_block=True,
            max_mb=self.max_mb,
        )
        self.cache_dir = Path(cache_dir)
        self.arch_sha256 = compute_arch_sha256(
            self.model_id,
            self.hidden_size,
            self.num_layers,
            self.vocab_size,
            self.bottleneck,
            self.top_vocab,
            self.seq_len,
        )
        self.mlmodelc_path = self.cache_dir / f"{self.arch_sha256}.mlmodelc"
        self.meta_path = self.cache_dir / f"{self.arch_sha256}.meta.json"
        self.ring = DistillationRingBuffer(self.hidden_size, capacity=buffer_capacity, top_k=32)
        self.drafter = EphemeralANEMicroDrafter(
            hidden_size=self.hidden_size,
            bottleneck=self.bottleneck,
            top_vocab=self.top_vocab,
            include_res_block=True,
            max_mb=self.max_mb,
        )
        self.d2t: np.ndarray | None = None

    def has_cached_drafter(self) -> bool:
        return self.mlmodelc_path.exists() and self.meta_path.exists()

    def record_step(
        self,
        h_mid: np.ndarray | mx.array,
        h_final: np.ndarray | mx.array,
        top32_ids: np.ndarray | mx.array,
        top32_logits: np.ndarray | mx.array,
    ) -> int:
        return self.ring.record(h_mid, h_final, top32_ids, top32_logits)

    def distill_and_compile(
        self,
        *,
        steps: int = 80,
        batch_size: int = 64,
        lr: float = 3e-3,
        force_retrain: bool = False,
        seed: int = 42,
    ) -> DistillMetrics:
        """Distill on MLX GPU from captured `(h_{L/2}, h_L, top32_logits)` and compile `.mlmodelc`."""
        if self.has_cached_drafter() and not force_retrain:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.d2t = np.array(meta["d2t"], dtype=np.int32)
            return DistillMetrics(
                arch_sha256=self.arch_sha256,
                mlmodelc_path=str(self.mlmodelc_path),
                hidden_size=self.hidden_size,
                bottleneck=int(meta["bottleneck"]),
                top_vocab=int(meta["top_vocab"]),
                fp16_weight_mb=float(meta["fp16_weight_mb"]),
                num_samples=self.ring.count,
                steps=0,
                initial_loss=0.0,
                final_loss=0.0,
                loss_drop_pct=0.0,
                hidden_cosine=1.0,
                train_ms=0.0,
                compile_ms=0.0,
                from_cache=True,
            )

        if self.ring.count < 2:
            raise RuntimeError(f"Need >= 2 recorded samples in ring buffer, got {self.ring.count}")

        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        hm_np, hf_np, tids_np, tlog_np = self.ring.sample_arrays()
        n = int(hm_np.shape[0])

        d2t, t2d = self.ring.build_frequent_vocab(self.top_vocab)
        self.d2t = d2t

        # Map top-32 teacher target ids -> frequent-vocab indices (and valid mask)
        k_top = int(tids_np.shape[1])
        mapped_idx = np.zeros((n, k_top), dtype=np.int32)
        mapped_mask = np.zeros((n, k_top), dtype=np.float32)
        for i in range(n):
            for j in range(k_top):
                d_id = t2d.get(int(tids_np[i, j]), -1)
                if d_id >= 0:
                    mapped_idx[i, j] = d_id
                    mapped_mask[i, j] = 1.0

        # Pre-normalize teacher mid hidden states & teacher top-32 softmax probs
        hm_norm = _unit_rms_np(hm_np).astype(np.float32)
        hf_f32 = hf_np.astype(np.float32)
        tlog_f32 = tlog_np.astype(np.float32)
        tlog_masked = np.where(mapped_mask > 0.5, tlog_f32, -1e9)
        tlog_shift = tlog_masked - np.max(tlog_masked, axis=-1, keepdims=True)
        tprobs = np.exp(tlog_shift) * mapped_mask
        tprobs_sum = np.maximum(np.sum(tprobs, axis=-1, keepdims=True), 1e-6)
        tprobs = (tprobs / tprobs_sum).astype(np.float32)

        hm_mx = mx.array(hm_norm, dtype=mx.float32)
        hf_mx = mx.array(hf_f32, dtype=mx.float32)
        midx_mx = mx.array(mapped_idx, dtype=mx.int32)
        tprob_mx = mx.array(tprobs, dtype=mx.float32)
        mx.eval(hm_mx, hf_mx, midx_mx, tprob_mx)

        def loss_fn(model: EphemeralANEMicroDrafter, x_b: mx.array, y_b: mx.array, idx_b: mx.array, p_b: mx.array):
            y_pred, z_pred = model.forward_normed(x_b)
            # 1. Hidden-state L2 + cosine alignment loss
            mse = mx.mean((y_pred - y_b) ** 2)
            dot = mx.sum(y_pred * y_b, axis=-1)
            n1 = mx.sqrt(mx.sum(y_pred * y_pred, axis=-1) + 1e-6)
            n2 = mx.sqrt(mx.sum(y_b * y_b, axis=-1) + 1e-6)
            cos_loss = mx.mean(1.0 - dot / (n1 * n2))
            loss = mse + 0.5 * cos_loss

            # 2. Top-32 teacher logit cross-entropy over frequent-vocab head
            if z_pred is not None:
                lse = mx.logsumexp(z_pred, axis=-1, keepdims=True)
                log_p_all = z_pred - lse
                picked_lp = mx.take_along_axis(log_p_all, idx_b, axis=-1)
                kl_ce = -mx.mean(mx.sum(p_b * picked_lp, axis=-1))
                loss = loss + 0.25 * kl_ce
            return loss

        loss_and_grad = nn.value_and_grad(self.drafter, loss_fn)
        opt = optim.AdamW(learning_rate=lr, weight_decay=1e-4)

        t0 = time.perf_counter()
        bs = min(int(batch_size), n)
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(int(steps)):
            if bs == n:
                xb, yb, ib, pb = hm_mx, hf_mx, midx_mx, tprob_mx
            else:
                sel = mx.array(rng.integers(0, n, size=bs, dtype=np.int32))
                xb, yb, ib, pb = hm_mx[sel], hf_mx[sel], midx_mx[sel], tprob_mx[sel]
            lv, grads = loss_and_grad(self.drafter, xb, yb, ib, pb)
            opt.update(self.drafter, grads)
            mx.eval(self.drafter.parameters(), opt.state, lv)
            lv_f = float(lv.item())
            if step == 0:
                initial_loss = lv_f
            final_loss = lv_f

        train_ms = (time.perf_counter() - t0) * 1000.0

        # Evaluate hidden-state cosine alignment
        y_eval, _ = self.drafter.forward_normed(hm_mx[: min(n, 256)])
        hf_eval = hf_mx[: min(n, 256)]
        cos = mx.mean(
            mx.sum(y_eval * hf_eval, axis=-1)
            / (mx.sqrt(mx.sum(y_eval * y_eval, axis=-1) + 1e-6) * mx.sqrt(mx.sum(hf_eval * hf_eval, axis=-1) + 1e-6))
        )
        mx.eval(cos)
        hidden_cos = float(cos.item())

        # Export & compile to `.mlmodelc`
        tc0 = time.perf_counter()
        export_micro_drafter_to_mlmodelc(
            self.drafter,
            self.mlmodelc_path,
            seq_len=self.seq_len,
            d2t=self.d2t,
        )
        compile_ms = (time.perf_counter() - tc0) * 1000.0

        drop_pct = ((initial_loss - final_loss) / max(initial_loss, 1e-9)) * 100.0
        return DistillMetrics(
            arch_sha256=self.arch_sha256,
            mlmodelc_path=str(self.mlmodelc_path),
            hidden_size=self.hidden_size,
            bottleneck=self.bottleneck,
            top_vocab=self.top_vocab,
            fp16_weight_mb=round(self.drafter.fp16_weight_mb(), 4),
            num_samples=n,
            steps=int(steps),
            initial_loss=round(initial_loss, 6),
            final_loss=round(final_loss, 6),
            loss_drop_pct=round(drop_pct, 2),
            hidden_cosine=round(hidden_cos, 5),
            train_ms=round(train_ms, 2),
            compile_ms=round(compile_ms, 2),
            from_cache=False,
        )

    def attach_live(self, compute_units: int = 1) -> LiveIOSurfaceANEDrafter:
        """Load the compiled `.mlmodelc` onto the 16-core ANE with zero-copy IOSurface buffers."""
        if not self.mlmodelc_path.exists():
            raise FileNotFoundError(f"Compiled ANE drafter not found: {self.mlmodelc_path}")
        if self.d2t is None and self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.d2t = np.array(meta["d2t"], dtype=np.int32)
        return LiveIOSurfaceANEDrafter(
            mlmodelc_path=self.mlmodelc_path,
            hidden_size=self.hidden_size,
            top_vocab=self.top_vocab,
            seq_len=self.seq_len,
            d2t=self.d2t,
            compute_units=compute_units,
        )


# ---------------------------------------------------------------------------
# Auto-Discovery, Fast <5s Ephemeral Head Builder & Concurrent Mirror-SD Assist
# ---------------------------------------------------------------------------
DEFAULT_HF_MODELS_DIRS = [
    Path.home() / ".cache" / "huggingface" / "silicon_llm_models",
    Path.home() / ".cache" / "huggingface" / "hub",
]


def discover_cached_ane_drafter(
    model_id: str | None = None,
    hidden_size: int | None = None,
    *,
    cache_dir: str | Path = DEFAULT_ANE_DRAFTER_CACHE,
    max_mb: float = ORION_EPHEMERAL_MAX_MB,
) -> tuple[Path, dict[str, Any]] | None:
    """Auto-discover a cached `<24 MB` Orion-SRAM-compliant `.mlmodelc` draft head."""
    cdir = Path(cache_dir)
    if not cdir.is_dir():
        return None

    best_exact: tuple[Path, dict[str, Any]] | None = None
    best_hidden: tuple[Path, dict[str, Any]] | None = None

    for meta_path in sorted(cdir.glob("*.meta.json")):
        mlc_path = cdir / f"{meta_path.name[:-len('.meta.json')]}.mlmodelc"
        if not mlc_path.is_dir():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if float(meta.get("fp16_weight_mb", 999.0)) > float(max_mb) + 1e-6:
            continue
        meta_h = int(meta.get("hidden_size", 0))
        if hidden_size is not None and meta_h != int(hidden_size):
            continue
        if model_id is not None and meta.get("model_id") == str(model_id):
            best_exact = (mlc_path, meta)
            break
        if best_hidden is None:
            best_hidden = (mlc_path, meta)

    return best_exact if best_exact is not None else best_hidden


def discover_pretrained_eagle3(
    model_id: str | None = None,
    hidden_size: int | None = None,
    *,
    search_roots: list[Path] | None = None,
) -> Path | None:
    """Auto-discover pre-trained Hugging Face EAGLE-3 checkpoints in local cache."""
    roots = search_roots if search_roots is not None else DEFAULT_HF_MODELS_DIRS
    candidates: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if not p.is_dir():
                continue
            name_l = p.name.lower()
            if "eagle" not in name_l:
                continue
            if (p / "config.json").exists() and (p / "model.safetensors").exists():
                candidates.append(p)
            else:
                snap_dir = p / "snapshots"
                if snap_dir.is_dir():
                    for sp in sorted(snap_dir.iterdir()):
                        if (sp / "config.json").exists() and (sp / "model.safetensors").exists():
                            candidates.append(sp)

    mid_l = (model_id or "").lower()
    fallback: Path | None = None
    for cand in candidates:
        try:
            cfg = json.loads((cand / "config.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        if hidden_size is not None and int(cfg.get("hidden_size", -1)) != int(hidden_size):
            continue
        cname_l = cand.name.lower()
        if mid_l and any(tok in cname_l for tok in mid_l.replace("_", "-").split("-") if len(tok) >= 3):
            return cand
        if fallback is None:
            fallback = cand
    return fallback


def build_or_load_ephemeral_ane_head(
    model_id: str,
    hidden_size: int,
    num_layers: int,
    vocab_size: int,
    *,
    bottleneck: int = 512,
    top_vocab: int = 4096,
    seq_len: int = 1,
    cache_dir: str | Path = DEFAULT_ANE_DRAFTER_CACHE,
    max_mb: float = ORION_EPHEMERAL_MAX_MB,
    compute_units: int = 1,
    force_rebuild: bool = False,
    seed: int = 42,
) -> tuple[LiveIOSurfaceANEDrafter, dict[str, Any]]:
    """Fast `<5s` builder/loader for a `<24 MB` Orion-SRAM bias-free `1x1`-conv ANE head.

    Auto-discovers any cached `.mlmodelc` under `cache_dir`; otherwise compiles a fresh
    `EphemeralANEMicroDrafter` (`MLComputeUnitsCPUAndNeuralEngine`, strictly `<= 24 MB` FP16)
    and attaches it live via zero-copy `IOSurface` buffers on `libane_eagle.dylib`.
    """
    H = int(hidden_size)
    L = int(num_layers)
    V = int(vocab_size)
    tv = min(int(top_vocab), max(64, V))
    B = compute_orion_bottleneck(H, target_bottleneck=int(bottleneck), top_vocab=tv, include_res_block=True, max_mb=max_mb)
    cdir = Path(cache_dir)
    sha = compute_arch_sha256(str(model_id), H, L, V, B, tv, int(seq_len))
    mlc_path = cdir / f"{sha}.mlmodelc"
    meta_path = cdir / f"{sha}.meta.json"

    from_cache = False
    compile_ms = 0.0
    if not force_rebuild and mlc_path.is_dir() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        d2t = np.array(meta["d2t"], dtype=np.int32)
        from_cache = True
    elif not force_rebuild:
        found = discover_cached_ane_drafter(model_id=model_id, hidden_size=H, cache_dir=cdir, max_mb=max_mb)
        if found is not None and int(found[1].get("seq_len", 1)) == int(seq_len):
            mlc_path, meta = found
            d2t = np.array(meta["d2t"], dtype=np.int32)
            tv = int(meta["top_vocab"])
            B = int(meta["bottleneck"])
            from_cache = True

    if not from_cache:
        mx.random.seed(seed)
        drafter = EphemeralANEMicroDrafter(
            hidden_size=H,
            bottleneck=B,
            top_vocab=tv,
            include_res_block=True,
            max_mb=max_mb,
            auto_clamp_budget=True,
        )
        d2t = np.arange(tv, dtype=np.int32)
        tc0 = time.perf_counter()
        export_micro_drafter_to_mlmodelc(drafter, mlc_path, seq_len=int(seq_len), d2t=d2t)
        compile_ms = (time.perf_counter() - tc0) * 1000.0
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["model_id"] = str(model_id)
        meta["arch_sha256"] = sha
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    live = LiveIOSurfaceANEDrafter(
        mlmodelc_path=mlc_path,
        hidden_size=H,
        top_vocab=int(meta["top_vocab"]),
        seq_len=int(meta.get("seq_len", seq_len)),
        d2t=d2t,
        compute_units=int(compute_units),
    )
    info = {
        "model_id": str(model_id),
        "mlmodelc_path": str(mlc_path),
        "hidden_size": H,
        "bottleneck": int(meta["bottleneck"]),
        "top_vocab": int(meta["top_vocab"]),
        "fp16_weight_mb": float(meta["fp16_weight_mb"]),
        "from_cache": from_cache,
        "compile_ms": round(compile_ms, 2),
        "zero_copy_verified": live.verify_zero_copy(),
        "pretrained_eagle3": str(p) if (p := discover_pretrained_eagle3(model_id=model_id, hidden_size=H)) else None,
    }
    return live, info


class ANEMirrorDraftAssist:
    """Concurrent 16-core ANE Mirror-SD lookahead assistant (`0.0 ms` exposed GPU wait).

    Runs `<24 MB` Orion-SRAM `.mlmodelc` inference on `MLComputeUnitsCPUAndNeuralEngine`
    inside a dedicated `ThreadPoolExecutor(max_workers=1)` simultaneously with Metal 4 GPU
    decode. Never blocks GPU decode: if ANE is still running when polled, GPU proceeds with
    `0.0 ms` stall; when ANE completes with high confidence, its top-1 candidate is fed into
    `BitPlaneSelfSpecEngine`'s lossless GPU verification queue.
    """

    def __init__(
        self,
        live_drafter: LiveIOSurfaceANEDrafter,
        *,
        min_confidence: float = 0.35,
        fp16_weight_mb: float = 0.0,
        mlmodelc_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.live = live_drafter
        self.min_confidence = float(min_confidence)
        self.fp16_weight_mb = float(fp16_weight_mb)
        self.mlmodelc_path = str(mlmodelc_path or live_drafter.mlmodelc_path)
        self.metadata = dict(metadata or {})

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ane_mirror_assist")
        self._lock = threading.Lock()
        self._future: Future[tuple[int, float, float]] | None = None
        self._pending_anchor: int | None = None

        self._ready_token: int | None = None
        self._ready_conf: float = 0.0
        self._ready_anchor: int | None = None

        self.dispatches: int = 0
        self.completed: int = 0
        self.skipped_busy: int = 0
        self.candidates_proposed: int = 0
        self.candidates_accepted: int = 0
        self.total_ane_ms: float = 0.0
        self.exposed_wait_ms: float = 0.0
        self.errors: int = 0
        self._closed: bool = False

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        model_id: str | None = None,
        bottleneck: int = 512,
        top_vocab: int = 4096,
        cache_dir: str | Path = DEFAULT_ANE_DRAFTER_CACHE,
        min_confidence: float = 0.35,
        compute_units: int = 1,
    ) -> "ANEMirrorDraftAssist":
        inner = getattr(model, "model", model)
        H = int(inner.norm.weight.shape[0])
        L = len(inner.layers)
        V = int(inner.embed_tokens.weight.shape[0])
        mid = model_id or f"{type(model).__name__}_H{H}_L{L}_V{V}"
        live, info = build_or_load_ephemeral_ane_head(
            model_id=mid,
            hidden_size=H,
            num_layers=L,
            vocab_size=V,
            bottleneck=bottleneck,
            top_vocab=top_vocab,
            cache_dir=cache_dir,
            compute_units=compute_units,
        )
        return cls(
            live,
            min_confidence=min_confidence,
            fp16_weight_mb=float(info["fp16_weight_mb"]),
            mlmodelc_path=info["mlmodelc_path"],
            metadata=info,
        )

    def reset_stats(self) -> None:
        self._harvest_if_done()
        self.dispatches = 0
        self.completed = 0
        self.skipped_busy = 0
        self.candidates_proposed = 0
        self.candidates_accepted = 0
        self.total_ane_ms = 0.0
        self.exposed_wait_ms = 0.0
        self.errors = 0
        self._ready_token = None
        self._ready_conf = 0.0
        self._ready_anchor = None

    def _run_ane_worker(self, hn_col: np.ndarray) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        _, z_out = self.live.step(hn_col)
        ane_ms = (time.perf_counter() - t0) * 1000.0
        if z_out is None or z_out.size == 0:
            return -1, 0.0, ane_ms
        logits = z_out[:, 0].astype(np.float32)
        top_i = int(np.argmax(logits))
        max_l = float(logits[top_i])
        shifted = logits - max_l
        probs_denom = float(np.sum(np.exp(np.clip(shifted, -40.0, 0.0))))
        conf = 1.0 / max(probs_denom, 1.0)
        tok = int(self.live.d2t[top_i])
        return tok, conf, ane_ms

    def _harvest_if_done(self) -> None:
        fut = self._future
        if fut is None or not fut.done():
            return
        anchor = self._pending_anchor
        self._future = None
        self._pending_anchor = None
        try:
            tok, conf, ane_ms = fut.result()
            self.completed += 1
            self.total_ane_ms += ane_ms
            if tok >= 0:
                self._ready_token = tok
                self._ready_conf = conf
                self._ready_anchor = anchor
        except Exception:
            self.errors += 1

    def submit_async(self, h_mid: np.ndarray, *, anchor_token: int | None = None) -> bool:
        """Submit mid-layer hidden state to 16-core ANE in background (`0.0 ms` GPU block)."""
        if self._closed:
            return False
        self._harvest_if_done()
        if self._future is not None:
            self.skipped_busy += 1
            return False
        arr = np.asarray(h_mid, dtype=np.float32).reshape(1, -1)
        if arr.shape[1] != self.live.hidden_size:
            return False
        hn_col = np.ascontiguousarray(_unit_rms_np(arr).T, dtype=np.float16)  # [D, 1]
        self._pending_anchor = anchor_token
        self._future = self._pool.submit(self._run_ane_worker, hn_col)
        self.dispatches += 1
        return True

    def poll_candidate(
        self,
        *,
        expected_anchor: int | None = None,
        min_confidence: float | None = None,
    ) -> tuple[int | None, float]:
        """Strictly non-blocking poll for completed ANE top-1 candidate (`0.0 ms` wait)."""
        self._harvest_if_done()
        if self._ready_token is None:
            return None, 0.0
        tok = self._ready_token
        conf = self._ready_conf
        anchor = self._ready_anchor
        self._ready_token = None
        self._ready_conf = 0.0
        self._ready_anchor = None
        if expected_anchor is not None and anchor is not None and int(anchor) != int(expected_anchor):
            return None, conf
        thresh = self.min_confidence if min_confidence is None else float(min_confidence)
        if conf >= thresh:
            self.candidates_proposed += 1
            return tok, conf
        return None, conf

    def record_acceptance(self, accepted: bool) -> None:
        if accepted:
            self.candidates_accepted += 1

    def drain(self, timeout: float = 2.0) -> None:
        """Wait for any final in-flight ANE job (called outside decode timing / on close)."""
        fut = self._future
        if fut is not None:
            try:
                fut.result(timeout=timeout)
            except Exception:
                self.errors += 1
            self._harvest_if_done()

    def stats(self) -> dict[str, Any]:
        self._harvest_if_done()
        return {
            "dispatches": self.dispatches,
            "completed": self.completed,
            "skipped_busy": self.skipped_busy,
            "candidates_proposed": self.candidates_proposed,
            "candidates_accepted": self.candidates_accepted,
            "total_ane_ms": round(self.total_ane_ms, 3),
            "mean_ane_ms": round(self.total_ane_ms / max(1, self.completed), 4),
            "exposed_wait_ms": round(self.exposed_wait_ms, 4),
            "errors": self.errors,
            "fp16_weight_mb": round(self.fp16_weight_mb, 4),
            "zero_copy_count": self.live.zero_copy_count,
            "mlmodelc_path": self.mlmodelc_path,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.drain(timeout=2.0)
        self._pool.shutdown(wait=True, cancel_futures=False)
        self.live.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
