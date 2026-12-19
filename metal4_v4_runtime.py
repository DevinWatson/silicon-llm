"""Framework-Free Python ctypes Wrapper for Pure C++20 / Objective-C++ Metal 4 Runtime.

Wraps `native/libmetal4_v4.dylib` with ZERO MLX dependency in the execution loop
(and a pure-NumPy safetensors loader so even weight loading requires zero MLX).
"""
from __future__ import annotations

import ctypes as ct
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

LIB_PATH = Path(__file__).resolve().parent / "native" / "libmetal4_v4.dylib"


def _bf16_bytes_to_fp16(raw: memoryview, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float16)


def load_safetensors_numpy(model_dir: str | Path) -> dict[str, np.ndarray]:
    """Pure-NumPy safetensors loader (handles BF16 -> FP16, FP16, F32, U32, I32)."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = ["model.safetensors"]

    tensors: dict[str, np.ndarray] = {}
    dtype_map = {
        "U32": np.uint32,
        "I32": np.int32,
        "F16": np.float16,
        "F32": np.float32,
        "U8": np.uint8,
    }
    for fname in shard_files:
        fpath = root / fname
        data = fpath.read_bytes()
        mv = memoryview(data)
        header_len = struct.unpack("<Q", mv[:8])[0]
        header = json.loads(bytes(mv[8 : 8 + header_len]).decode("utf-8"))
        base = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            chunk = mv[base + start : base + end]
            if dt == "BF16":
                tensors[name] = np.ascontiguousarray(_bf16_bytes_to_fp16(chunk, shape))
            elif dt in dtype_map:
                tensors[name] = np.ascontiguousarray(
                    np.frombuffer(chunk, dtype=dtype_map[dt]).reshape(shape)
                )
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for {name}")
    return tensors


def compute_rope_inv_freq(cfg: dict[str, Any]) -> np.ndarray:
    """Compute RoPE inv_freq matching Hugging Face / mlx-lm (including Llama-3 scaling)."""
    head_dim = int(cfg.get("head_dim") or (int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])))
    theta = float(cfg.get("rope_theta", 10000.0))
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))

    rope_scaling = cfg.get("rope_scaling")
    if isinstance(rope_scaling, dict) and rope_scaling.get("rope_type") == "llama3":
        factor = float(rope_scaling["factor"])
        low_freq_factor = float(rope_scaling["low_freq_factor"])
        high_freq_factor = float(rope_scaling["high_freq_factor"])
        old_ctx = float(rope_scaling["original_max_position_embeddings"])
        low_wavelen = old_ctx / low_freq_factor
        high_wavelen = old_ctx / high_freq_factor
        wavelens = 2.0 * np.pi / inv_freq
        scaled = inv_freq.copy()
        for i, wl in enumerate(wavelens):
            if wl > low_wavelen:
                scaled[i] = inv_freq[i] / factor
            elif wl >= high_wavelen:
                smooth = (old_ctx / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
                scaled[i] = (1.0 - smooth) * inv_freq[i] / factor + smooth * inv_freq[i]
        inv_freq = scaled
    return np.ascontiguousarray(inv_freq.astype(np.float32))


def _ptr(arr: np.ndarray | None) -> ct.c_void_p:
    if arr is None:
        return ct.c_void_p(0)
    return ct.c_void_p(arr.ctypes.data)


class Metal4V4Runtime:
    """Direct Metal 4 NAX runtime backed by `native/libmetal4_v4.dylib`."""

    def __init__(self, lib_path: str | Path = LIB_PATH) -> None:
        lib = ct.CDLL(str(lib_path))
        lib.metal4_v4_create.restype = ct.c_void_p
        lib.metal4_v4_destroy.argtypes = [ct.c_void_p]
        lib.metal4_v4_device_name.argtypes = [ct.c_void_p]
        lib.metal4_v4_device_name.restype = ct.c_char_p

        lib.metal4_v4_run_dense_qmm4.argtypes = [
            ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32,
            ct.c_int, ct.c_int,
        ]
        lib.metal4_v4_run_dense_qmm4.restype = ct.c_double

        lib.metal4_v4_run_fused_gate_up_silu4.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32,
            ct.c_int, ct.c_int,
        ]
        lib.metal4_v4_run_fused_gate_up_silu4.restype = ct.c_double

        lib.metal4_v4_run_flash_attn.argtypes = [
            ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_float,
            ct.c_int, ct.c_int,
        ]
        lib.metal4_v4_run_flash_attn.restype = ct.c_double

        lib.metal4_v4_run_rmsnorm_rope.argtypes = [
            ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
            ct.c_float, ct.c_int, ct.c_int,
        ]
        lib.metal4_v4_run_rmsnorm_rope.restype = ct.c_double

        lib.metal4_v4_generate_greedy.argtypes = [
            ct.c_void_p,
            ct.c_void_p, ct.c_uint32, ct.c_uint32,
            ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ]
        lib.metal4_v4_generate_greedy.restype = ct.c_int

        lib.metal4_v4_model_create.argtypes = [
            ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32,
            ct.c_uint32, ct.c_uint32, ct.c_uint32,
            ct.c_uint32, ct.c_float, ct.c_int,
        ]
        lib.metal4_v4_model_create.restype = ct.c_void_p
        lib.metal4_v4_model_destroy.argtypes = [ct.c_void_p]

        lib.metal4_v4_model_set_globals.argtypes = [
            ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p,
        ]

        lib.metal4_v4_model_set_layer.argtypes = [
            ct.c_void_p, ct.c_uint32,
            ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ]

        lib.metal4_v4_forward_model_prefill.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_int, ct.c_int,
        ]
        lib.metal4_v4_forward_model_prefill.restype = ct.c_double

        self._lib = lib
        self._ctx = lib.metal4_v4_create()
        if not self._ctx:
            raise RuntimeError("Failed to initialize Metal4V4Runtime (metal4_v4_create returned NULL)")
        self.device_name: str = lib.metal4_v4_device_name(self._ctx).decode("utf-8")

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.metal4_v4_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()

    def dense_qmm4(
        self,
        x: np.ndarray,
        w: np.ndarray,
        s: np.ndarray,
        b: np.ndarray,
        bias: np.ndarray | None = None,
        residual: np.ndarray | None = None,
        iters: int = 1,
        warmup: int = 0,
    ) -> tuple[np.ndarray, float]:
        x = np.ascontiguousarray(x, dtype=np.float16)
        w = np.ascontiguousarray(w, dtype=np.uint32)
        s = np.ascontiguousarray(s, dtype=np.float16)
        b = np.ascontiguousarray(b, dtype=np.float16)
        bias_c = np.ascontiguousarray(bias, dtype=np.float16) if bias is not None else None
        res_c = np.ascontiguousarray(residual, dtype=np.float16) if residual is not None else None
        M, K = x.shape
        N = w.shape[0]
        out = np.empty((M, N), dtype=np.float16)
        sec = self._lib.metal4_v4_run_dense_qmm4(
            self._ctx, _ptr(x), _ptr(w), _ptr(s), _ptr(b),
            _ptr(bias_c), _ptr(res_c), _ptr(out),
            M, N, K, iters, warmup,
        )
        return out, float(sec)

    def fused_gate_up_silu4(
        self,
        x: np.ndarray,
        gw: np.ndarray, gs: np.ndarray, gb: np.ndarray,
        uw: np.ndarray, us: np.ndarray, ub: np.ndarray,
        iters: int = 1,
        warmup: int = 0,
    ) -> tuple[np.ndarray, float]:
        x = np.ascontiguousarray(x, dtype=np.float16)
        gw = np.ascontiguousarray(gw, dtype=np.uint32)
        gs = np.ascontiguousarray(gs, dtype=np.float16)
        gb = np.ascontiguousarray(gb, dtype=np.float16)
        uw = np.ascontiguousarray(uw, dtype=np.uint32)
        us = np.ascontiguousarray(us, dtype=np.float16)
        ub = np.ascontiguousarray(ub, dtype=np.float16)
        M, K = x.shape
        N = gw.shape[0]
        out = np.empty((M, N), dtype=np.float16)
        sec = self._lib.metal4_v4_run_fused_gate_up_silu4(
            self._ctx, _ptr(x),
            _ptr(gw), _ptr(gs), _ptr(gb),
            _ptr(uw), _ptr(us), _ptr(ub),
            _ptr(out), M, N, K, iters, warmup,
        )
        return out, float(sec)

    def flash_attn_m4(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        scale: float | None = None,
        iters: int = 1,
        warmup: int = 0,
    ) -> tuple[np.ndarray, float]:
        """q: [L, n_heads, D], k/v: [L, n_kv_heads, D] -> out: [L, n_heads, D]."""
        q = np.ascontiguousarray(q, dtype=np.float16)
        k = np.ascontiguousarray(k, dtype=np.float16)
        v = np.ascontiguousarray(v, dtype=np.float16)
        L, n_heads, head_dim = q.shape
        n_kv_heads = k.shape[1]
        sc = float(scale) if scale is not None else (1.0 / np.sqrt(float(head_dim)))
        out = np.empty_like(q)
        sec = self._lib.metal4_v4_run_flash_attn(
            self._ctx, _ptr(q), _ptr(k), _ptr(v), _ptr(out),
            L, n_heads, n_kv_heads, head_dim, sc, iters, warmup,
        )
        return out, float(sec)

    def rmsnorm_rope(
        self,
        x: np.ndarray,
        norm_w: np.ndarray,
        q: np.ndarray,
        k: np.ndarray,
        inv_freq: np.ndarray,
        eps: float = 1e-5,
        iters: int = 1,
        warmup: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        x = np.ascontiguousarray(x, dtype=np.float16)
        norm_w = np.ascontiguousarray(norm_w, dtype=np.float16)
        q_out = np.ascontiguousarray(q, dtype=np.float16).copy()
        k_out = np.ascontiguousarray(k, dtype=np.float16).copy()
        inv_f = np.ascontiguousarray(inv_freq, dtype=np.float32)
        L, D = x.shape
        n_heads, head_dim = q_out.shape[1], q_out.shape[2]
        n_kv_heads = k_out.shape[1]
        norm_out = np.empty_like(x)
        sec = self._lib.metal4_v4_run_rmsnorm_rope(
            self._ctx, _ptr(x), _ptr(norm_w), _ptr(norm_out),
            _ptr(q_out), _ptr(k_out), _ptr(inv_f),
            L, D, n_heads, n_kv_heads, head_dim, float(eps), iters, warmup,
        )
        return norm_out, q_out, k_out, float(sec)

    def load_model(self, model_dir: str | Path) -> "Metal4V4Model":
        return Metal4V4Model(self, model_dir)


class Metal4V4Model:
    """Full 4-bit transformer loaded into UMA MTLBuffers for single-CommandBuffer prefill."""

    def __init__(self, rt: Metal4V4Runtime, model_dir: str | Path) -> None:
        self.rt = rt
        self.model_dir = Path(model_dir)
        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.config = cfg

        self.n_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim") or (self.hidden_size // self.n_heads))
        self.vocab_size = int(cfg["vocab_size"])
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

        self._handle = rt._lib.metal4_v4_model_create(
            rt._ctx,
            self.n_layers,
            self.hidden_size,
            self.intermediate_size,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.vocab_size,
            self.rms_eps,
            1 if self.tie_word_embeddings else 0,
        )
        if not self._handle:
            raise RuntimeError("metal4_v4_model_create returned NULL")

        tensors = load_safetensors_numpy(self.model_dir)
        inv_freq = compute_rope_inv_freq(cfg)

        emb_w = tensors["model.embed_tokens.weight"]
        emb_s = tensors["model.embed_tokens.scales"]
        emb_b = tensors["model.embed_tokens.biases"]
        lm_w = None if self.tie_word_embeddings else tensors.get("lm_head.weight")
        lm_s = None if self.tie_word_embeddings else tensors.get("lm_head.scales")
        lm_b = None if self.tie_word_embeddings else tensors.get("lm_head.biases")
        final_norm = tensors["model.norm.weight"]

        rt._lib.metal4_v4_model_set_globals(
            self._handle,
            _ptr(emb_w), _ptr(emb_s), _ptr(emb_b),
            _ptr(lm_w), _ptr(lm_s), _ptr(lm_b),
            _ptr(final_norm), _ptr(inv_freq),
        )

        for i in range(self.n_layers):
            pfx = f"model.layers.{i}"
            rt._lib.metal4_v4_model_set_layer(
                self._handle, i,
                _ptr(tensors[f"{pfx}.input_layernorm.weight"]),
                _ptr(tensors[f"{pfx}.post_attention_layernorm.weight"]),
                _ptr(tensors[f"{pfx}.self_attn.q_proj.weight"]),
                _ptr(tensors[f"{pfx}.self_attn.q_proj.scales"]),
                _ptr(tensors[f"{pfx}.self_attn.q_proj.biases"]),
                _ptr(tensors.get(f"{pfx}.self_attn.q_proj.bias")),
                _ptr(tensors[f"{pfx}.self_attn.k_proj.weight"]),
                _ptr(tensors[f"{pfx}.self_attn.k_proj.scales"]),
                _ptr(tensors[f"{pfx}.self_attn.k_proj.biases"]),
                _ptr(tensors.get(f"{pfx}.self_attn.k_proj.bias")),
                _ptr(tensors[f"{pfx}.self_attn.v_proj.weight"]),
                _ptr(tensors[f"{pfx}.self_attn.v_proj.scales"]),
                _ptr(tensors[f"{pfx}.self_attn.v_proj.biases"]),
                _ptr(tensors.get(f"{pfx}.self_attn.v_proj.bias")),
                _ptr(tensors[f"{pfx}.self_attn.o_proj.weight"]),
                _ptr(tensors[f"{pfx}.self_attn.o_proj.scales"]),
                _ptr(tensors[f"{pfx}.self_attn.o_proj.biases"]),
                _ptr(tensors[f"{pfx}.mlp.gate_proj.weight"]),
                _ptr(tensors[f"{pfx}.mlp.gate_proj.scales"]),
                _ptr(tensors[f"{pfx}.mlp.gate_proj.biases"]),
                _ptr(tensors[f"{pfx}.mlp.up_proj.weight"]),
                _ptr(tensors[f"{pfx}.mlp.up_proj.scales"]),
                _ptr(tensors[f"{pfx}.mlp.up_proj.biases"]),
                _ptr(tensors[f"{pfx}.mlp.down_proj.weight"]),
                _ptr(tensors[f"{pfx}.mlp.down_proj.scales"]),
                _ptr(tensors[f"{pfx}.mlp.down_proj.biases"]),
            )
        # Drop temporary host NumPy dicts immediately (weights now live in UMA MTLBuffers)
        tensors.clear()

    def prefill(
        self,
        token_ids: np.ndarray | list[int],
        iters: int = 1,
        warmup: int = 0,
    ) -> tuple[np.ndarray, float]:
        """Run full-model prefill inside ONE MTLCommandBuffer. Returns (last_logits_f32, avg_sec)."""
        toks = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        logits = np.empty((self.vocab_size,), dtype=np.float32)
        sec = self.rt._lib.metal4_v4_forward_model_prefill(
            self._handle, _ptr(toks), int(toks.size), _ptr(logits), iters, warmup,
        )
        return logits, float(sec)

    def generate_greedy(
        self,
        token_ids: np.ndarray | list[int],
        max_new_tokens: int = 128,
    ) -> tuple[list[int], float, float]:
        """Zero-MLX Single-CommandBuffer autoregressive greedy generation!
        Returns (generated_token_ids, prefill_sec, decode_sec).
        """
        toks = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        out_ids = np.empty((max_new_tokens,), dtype=np.int32)
        p_sec = ct.c_double(0.0)
        d_sec = ct.c_double(0.0)
        rc = self.rt._lib.metal4_v4_generate_greedy(
            self._handle, _ptr(toks), int(toks.size), int(max_new_tokens),
            _ptr(out_ids), ct.byref(p_sec), ct.byref(d_sec),
        )
        if rc != 0:
            raise RuntimeError(f"metal4_v4_generate_greedy failed with rc={rc}")
        return out_ids.tolist(), float(p_sec.value), float(d_sec.value)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.rt._lib.metal4_v4_model_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
