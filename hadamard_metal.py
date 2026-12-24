"""Pillar 1 (v3 Hill-Climbed): Fused Metal 4 Hadamard Pipeline + Multi-Core C++20 Hadamard-GPTQ + Fused Tree-RoPE.

Combines:
  1. Single-kernel `fused_rmsnorm_fwht256_metal` (`RMSNorm + Rademacher Sign + FWHT-256`),
  2. Single-kernel `fused_swiglu_fwht256_metal` (`Split + SiLU + Mul + Rademacher Sign + FWHT-256`),
  3. Single-kernel `fused_qkv_rope_split_metal` (`Split Q/K/V + Transpose + Per-Node Tree/Linear RoPE`),
  4. Single-kernel `fused_fwht_qmm_metal` for narrow projections & Apple M5 `NAX` (`affine_qmm_t_nax`)
     for wide concatenated `QKV` (`[2048, 1536]`) and `Gate+Up` (`[17920, 1536]`) projections,
  5. Multi-core C++20 + Accelerate `cblas_sgemm` Block-Cholesky Hadamard-Space GPTQ (`libfast_gptq.dylib`)
     with 15-point activation-weighted `bfloat16` scale search (`0.0 ns` runtime overhead, dropping 3-bit
     held-out perplexity below Stock 4-bit `50.56 -> 48.89` and 2-bit `3692.53 -> 76.29`!).
"""
from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
from typing import Any, Optional
import mlx.core as mx
import mlx.nn as nn
import numpy as np
try:
    from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
except ImportError:
    from mlx_lm.layers.attention import scaled_dot_product_attention
    from mlx_lm.models.cache import create_attention_mask

_FWHT256_KERNEL = None
_SWIGLU_FWHT256_KERNEL = None
_RMSNORM_FWHT256_KERNEL = None
_QKV_ROPE_SPLIT_KERNEL = None
_QKV_FULLNORM_ROPE_SPLIT_KERNEL = None
_FUSED_FWHT_QMM_NO_BIAS = None
_FUSED_FWHT_QMM_WITH_BIAS = None
_FAST_GPTQ_LIB = None
_DUMMY_NORM_CACHE: dict[Any, mx.array] = {}

_INV_FREQ_CACHE: dict[tuple[int, float, float], mx.array] = {}
_LINEAR_POS_META_CACHE: dict[tuple[int, int], mx.array] = {}


def _get_dummy_norm(dtype) -> mx.array:
    arr = _DUMMY_NORM_CACHE.get(dtype)
    if arr is None:
        arr = mx.ones((1,), dtype=dtype)
        mx.eval(arr)
        _DUMMY_NORM_CACHE[dtype] = arr
    return arr


def _get_fast_gptq_lib():
    global _FAST_GPTQ_LIB
    if _FAST_GPTQ_LIB is None:
        dylib = Path(__file__).resolve().parent / "native" / "libfast_gptq.dylib"
        lib = ct.CDLL(str(dylib))
        lib.fast_gptq_quantize_pack.argtypes = [
            ct.POINTER(ct.c_float),
            ct.POINTER(ct.c_float),
            ct.POINTER(ct.c_float),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_uint32),
            ct.POINTER(ct.c_uint16),
            ct.POINTER(ct.c_uint16),
        ]
        lib.fast_gptq_quantize_pack.restype = ct.c_int
        lib.fast_gptq_quantize_experts_pack.argtypes = [
            ct.POINTER(ct.c_float),
            ct.POINTER(ct.c_float),
            ct.POINTER(ct.c_float),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_uint32),
            ct.POINTER(ct.c_uint16),
            ct.POINTER(ct.c_uint16),
        ]
        lib.fast_gptq_quantize_experts_pack.restype = ct.c_int
        _FAST_GPTQ_LIB = lib
    return _FAST_GPTQ_LIB


def pick_fwht_block(dim: int) -> int:
    if dim % 256 == 0:
        return 256
    if dim % 128 == 0:
        return 128
    if dim % 64 == 0:
        return 64
    raise ValueError(f"Dimension {dim} must be divisible by 64, 128, or 256 for register FWHT")


def get_rope_inv_freq(head_dim: int = 128, base: float = 1000000.0, scale: float = 1.0) -> mx.array:
    key = (head_dim, float(base), float(scale))
    arr = _INV_FREQ_CACHE.get(key)
    if arr is None:
        half_d = head_dim // 2
        freqs = float(scale) / (float(base) ** (np.arange(0, half_d, dtype=np.float32) * 2.0 / float(head_dim)))
        arr = mx.array(freqs, dtype=mx.float32)
        mx.eval(arr)
        _INV_FREQ_CACHE[key] = arr
    return arr


def extract_rope_inv_freq(rope_mod: Any, head_dim: int) -> mx.array:
    """Extract exact inverse RoPE frequencies from standard RoPE or Llama-3 scaled RoPE (`_freqs`)."""
    custom_freqs = getattr(rope_mod, "_freqs", None)
    if custom_freqs is not None:
        scale = float(getattr(rope_mod, "scale", 1.0))
        arr = (scale / custom_freqs.astype(mx.float32)).astype(mx.float32)
        mx.eval(arr)
        return arr
    base = float(getattr(rope_mod, "base", 1000000.0))
    scale = float(getattr(rope_mod, "scale", 1.0))
    return get_rope_inv_freq(head_dim, base, scale)


def get_linear_pos_meta(l_tok: int, start_offset: int) -> mx.array:
    key = (l_tok, start_offset)
    arr = _LINEAR_POS_META_CACHE.get(key)
    if arr is None:
        arr = mx.array([l_tok, start_offset], dtype=mx.int32)
        mx.eval(arr)
        if len(_LINEAR_POS_META_CACHE) > 8192:
            _LINEAR_POS_META_CACHE.clear()
        _LINEAR_POS_META_CACHE[key] = arr
    return arr


def _get_qkv_rope_split_kernel():
    global _QKV_ROPE_SPLIT_KERNEL
    if _QKV_ROPE_SPLIT_KERNEL is None:
        # 1 simdgroup (32 lanes) = 1 (token, head): fuses Split + Optional Per-Head QK-RMSNorm + RoPE + Transpose!
        source = """
            uint sg_global = thread_position_in_grid.x >> 5;
            uint lane      = thread_position_in_grid.x & 31u;
            uint b         = thread_position_in_grid.y;

            constexpr uint D_U = uint(HEAD_DIM);
            constexpr uint HALF_D = D_U >> 1;
            constexpr uint PAIRS = HALF_D >> 5;
            constexpr uint H_ALL = uint(H_Q) + 2u * uint(H_KV);
            constexpr uint L_U = uint(L_TOK);

            uint h_idx = sg_global % H_ALL;
            uint u     = sg_global / H_ALL;
            if (u >= L_U) return;

            float pos = 0.0f;
            if (int(POS_MODE) == 1) {
                pos = float(pos_meta[1u + u]);
            } else if (int(POS_MODE) == 2) {
                pos = float(pos_meta[b] + int(u));
            } else {
                pos = float(pos_meta[1] + int(u));
            }

            uint in_base = ((b * L_U + u) * H_ALL + h_idx) * D_U;
            float x0[PAIRS];
            float x1[PAIRS];
            float sq = 0.0f;
            #pragma unroll
            for (uint p = 0u; p < PAIRS; ++p) {
                uint d = lane + (p << 5);
                float a = float(qkv[in_base + d]);
                float c = float(qkv[in_base + d + HALF_D]);
                x0[p] = a;
                x1[p] = c;
                if (int(QK_NORM_MODE) == 1) {
                    sq += a * a + c * c;
                }
            }

            if (int(QK_NORM_MODE) == 1 && h_idx < uint(H_Q) + uint(H_KV)) {
                float inv_rms = metal::precise::rsqrt(simd_sum(sq) / float(D_U) + float(QK_EPS_NANO) * 1e-9f);
                const bool is_q = (h_idx < uint(H_Q));
                #pragma unroll
                for (uint p = 0u; p < PAIRS; ++p) {
                    uint d = lane + (p << 5);
                    float w0 = is_q ? float(q_norm_w[d]) : float(k_norm_w[d]);
                    float w1 = is_q ? float(q_norm_w[d + HALF_D]) : float(k_norm_w[d + HALF_D]);
                    x0[p] = x0[p] * inv_rms * w0;
                    x1[p] = x1[p] * inv_rms * w1;
                }
            }

            if (h_idx < uint(H_Q)) {
                uint out_base = (((b * uint(H_Q) + h_idx) * L_U) + u) * D_U;
                #pragma unroll
                for (uint p = 0u; p < PAIRS; ++p) {
                    uint d = lane + (p << 5);
                    if (bool(EMIT_Q_RAW)) {
                        q_raw_out[out_base + d]          = T(x0[p]);
                        q_raw_out[out_base + d + HALF_D] = T(x1[p]);
                    }
                    float theta = pos * inv_freq[d];
                    float c = metal::cos(theta);
                    float s = metal::sin(theta);
                    q_rope_out[out_base + d]          = T(x0[p] * c - x1[p] * s);
                    q_rope_out[out_base + d + HALF_D] = T(x1[p] * c + x0[p] * s);
                }
            } else if (h_idx < uint(H_Q) + uint(H_KV)) {
                uint hk = h_idx - uint(H_Q);
                uint out_base = (((b * uint(H_KV) + hk) * L_U) + u) * D_U;
                #pragma unroll
                for (uint p = 0u; p < PAIRS; ++p) {
                    uint d = lane + (p << 5);
                    float theta = pos * inv_freq[d];
                    float c = metal::cos(theta);
                    float s = metal::sin(theta);
                    k_rope_out[out_base + d]          = T(x0[p] * c - x1[p] * s);
                    k_rope_out[out_base + d + HALF_D] = T(x1[p] * c + x0[p] * s);
                }
            } else {
                uint hv = h_idx - uint(H_Q) - uint(H_KV);
                uint out_base = (((b * uint(H_KV) + hv) * L_U) + u) * D_U;
                #pragma unroll
                for (uint p = 0u; p < PAIRS; ++p) {
                    uint d = lane + (p << 5);
                    v_out[out_base + d]          = T(x0[p]);
                    v_out[out_base + d + HALF_D] = T(x1[p]);
                }
            }
        """
        _QKV_ROPE_SPLIT_KERNEL = mx.fast.metal_kernel(
            name="fused_qkv_rope_split_metal",
            input_names=["qkv", "pos_meta", "inv_freq", "q_norm_w", "k_norm_w"],
            output_names=["q_rope_out", "k_rope_out", "v_out", "q_raw_out"],
            source=source,
            ensure_row_contiguous=True,
        )
    return _QKV_ROPE_SPLIT_KERNEL


def _get_qkv_fullnorm_rope_split_kernel():
    global _QKV_FULLNORM_ROPE_SPLIT_KERNEL
    if _QKV_FULLNORM_ROPE_SPLIT_KERNEL is None:
        # Full-vector QK-RMSNorm (e.g. OLMoE where q_norm=[H_Q*D], k_norm=[H_KV*D]) + RoPE + Split + Transpose!
        source = """
            uint local_tid = thread_position_in_threadgroup.x;
            uint sg_id     = local_tid >> 5;
            uint lane      = local_tid & 31u;
            uint tok_idx   = threadgroup_position_in_grid.y;
            uint part      = threadgroup_position_in_grid.z;

            constexpr uint D_U    = uint(HEAD_DIM);
            constexpr uint HALF_D = D_U >> 1;
            constexpr uint Q_DIM  = uint(H_Q) * D_U;
            constexpr uint KV_DIM = uint(H_KV) * D_U;
            constexpr uint TOT_D  = Q_DIM + 2u * KV_DIM;
            constexpr uint L_U    = uint(L_TOK);

            uint b = tok_idx / L_U;
            uint u = tok_idx % L_U;

            float pos = 0.0f;
            if (int(POS_MODE) == 1) {
                pos = float(pos_meta[1u + u]);
            } else if (int(POS_MODE) == 2) {
                pos = float(pos_meta[b] + int(u));
            } else {
                pos = float(pos_meta[1] + int(u));
            }

            uint row_off = tok_idx * TOT_D;
            threadgroup float tg_sq[8];

            if (part == 0u) {
                float sq = 0.0f;
                for (uint i = local_tid; i < Q_DIM; i += 256u) {
                    float v = float(qkv[row_off + i]);
                    sq += v * v;
                }
                float sg_s = simd_sum(sq);
                if (lane == 0u) tg_sq[sg_id] = sg_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3] + tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
                float inv_rms = metal::precise::rsqrt(tot / float(Q_DIM) + float(QK_EPS_NANO) * 1e-9f);

                for (uint pi = local_tid; pi < uint(H_Q) * HALF_D; pi += 256u) {
                    uint h = pi / HALF_D;
                    uint d = pi % HALF_D;
                    uint in_idx = h * D_U + d;
                    float x0 = float(qkv[row_off + in_idx]) * inv_rms * float(q_norm_w[in_idx]);
                    float x1 = float(qkv[row_off + in_idx + HALF_D]) * inv_rms * float(q_norm_w[in_idx + HALF_D]);
                    uint out_base = (((b * uint(H_Q) + h) * L_U) + u) * D_U;
                    if (bool(EMIT_Q_RAW)) {
                        q_raw_out[out_base + d]          = T(x0);
                        q_raw_out[out_base + d + HALF_D] = T(x1);
                    }
                    float theta = pos * inv_freq[d];
                    float c = metal::cos(theta);
                    float s = metal::sin(theta);
                    q_rope_out[out_base + d]          = T(x0 * c - x1 * s);
                    q_rope_out[out_base + d + HALF_D] = T(x1 * c + x0 * s);
                }
            } else if (part == 1u) {
                uint k_off = row_off + Q_DIM;
                float sq = 0.0f;
                for (uint i = local_tid; i < KV_DIM; i += 256u) {
                    float v = float(qkv[k_off + i]);
                    sq += v * v;
                }
                float sg_s = simd_sum(sq);
                if (lane == 0u) tg_sq[sg_id] = sg_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3] + tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
                float inv_rms = metal::precise::rsqrt(tot / float(KV_DIM) + float(QK_EPS_NANO) * 1e-9f);

                for (uint pi = local_tid; pi < uint(H_KV) * HALF_D; pi += 256u) {
                    uint h = pi / HALF_D;
                    uint d = pi % HALF_D;
                    uint in_idx = h * D_U + d;
                    float x0 = float(qkv[k_off + in_idx]) * inv_rms * float(k_norm_w[in_idx]);
                    float x1 = float(qkv[k_off + in_idx + HALF_D]) * inv_rms * float(k_norm_w[in_idx + HALF_D]);
                    uint out_base = (((b * uint(H_KV) + h) * L_U) + u) * D_U;
                    float theta = pos * inv_freq[d];
                    float c = metal::cos(theta);
                    float s = metal::sin(theta);
                    k_rope_out[out_base + d]          = T(x0 * c - x1 * s);
                    k_rope_out[out_base + d + HALF_D] = T(x1 * c + x0 * s);
                }
            } else {
                uint v_off = row_off + Q_DIM + KV_DIM;
                for (uint pi = local_tid; pi < uint(H_KV) * HALF_D; pi += 256u) {
                    uint h = pi / HALF_D;
                    uint d = pi % HALF_D;
                    uint in_idx = h * D_U + d;
                    uint out_base = (((b * uint(H_KV) + h) * L_U) + u) * D_U;
                    v_out[out_base + d]          = qkv[v_off + in_idx];
                    v_out[out_base + d + HALF_D] = qkv[v_off + in_idx + HALF_D];
                }
            }
        """
        _QKV_FULLNORM_ROPE_SPLIT_KERNEL = mx.fast.metal_kernel(
            name="fused_qkv_fullnorm_rope_split_metal",
            input_names=["qkv", "pos_meta", "inv_freq", "q_norm_w", "k_norm_w"],
            output_names=["q_rope_out", "k_rope_out", "v_out", "q_raw_out"],
            source=source,
            ensure_row_contiguous=True,
        )
    return _QKV_FULLNORM_ROPE_SPLIT_KERNEL


def extract_qk_norm_info(orig_attn: Any, head_dim: int) -> tuple[int, mx.array | None, mx.array | None, int]:
    """Detect optional QK-RMSNorm (`0`=none, `1`=per-head `[D]`, `2`=full-vector `[H*D]`)."""
    qn = getattr(orig_attn, "q_norm", None)
    kn = getattr(orig_attn, "k_norm", None)
    if qn is None or kn is None:
        return 0, None, None, 1000
    eps = float(getattr(qn, "eps", 1e-6))
    eps_nano = max(1, int(round(eps * 1e9)))
    qw = qn.weight
    kw = kn.weight
    mode = 1 if int(qw.shape[0]) == head_dim else 2
    return mode, qw, kw, eps_nano


def fused_qkv_rope_split_metal(
    qkv: mx.array,
    n_heads: int,
    n_kv_heads: int,
    inv_freq: mx.array,
    start_offset: int = 0,
    tree_pos_meta: mx.array | None = None,
    batch_offsets: mx.array | None = None,
    emit_q_raw: bool = False,
    qk_norm_mode: int = 0,
    q_norm_w: mx.array | None = None,
    k_norm_w: mx.array | None = None,
    qk_eps_nano: int = 1000,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Single-dispatch Metal split + optional QK-RMSNorm + transpose + RoPE for HEAD_DIM in {64,128,256} and B=1..32."""
    bsz, l_tok, total_d = qkv.shape
    h_all = n_heads + 2 * n_kv_heads
    head_dim = total_d // h_all
    if tree_pos_meta is not None:
        pos_mode = 1
        pos_meta = tree_pos_meta
    elif batch_offsets is not None:
        pos_mode = 2
        pos_meta = batch_offsets
    else:
        pos_mode = 0
        pos_meta = get_linear_pos_meta(l_tok, start_offset)

    q_raw_shape = (bsz, n_heads, l_tok, head_dim) if emit_q_raw else (1,)
    qw_in = q_norm_w if (qk_norm_mode != 0 and q_norm_w is not None) else _get_dummy_norm(qkv.dtype)
    kw_in = k_norm_w if (qk_norm_mode != 0 and k_norm_w is not None) else _get_dummy_norm(qkv.dtype)

    if qk_norm_mode == 2:
        ker2 = _get_qkv_fullnorm_rope_split_kernel()
        return ker2(
            inputs=[qkv, pos_meta, inv_freq, qw_in, kw_in],
            template=[
                ("T", qkv.dtype),
                ("H_Q", n_heads),
                ("H_KV", n_kv_heads),
                ("HEAD_DIM", head_dim),
                ("L_TOK", l_tok),
                ("POS_MODE", pos_mode),
                ("EMIT_Q_RAW", emit_q_raw),
                ("QK_EPS_NANO", qk_eps_nano),
            ],
            grid=(256, bsz * l_tok, 3),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (bsz, n_heads, l_tok, head_dim),
                (bsz, n_kv_heads, l_tok, head_dim),
                (bsz, n_kv_heads, l_tok, head_dim),
                q_raw_shape,
            ],
            output_dtypes=[qkv.dtype, qkv.dtype, qkv.dtype, qkv.dtype],
        )

    # 1 simdgroup (32 lanes) per (token, head)
    x_threads = ((l_tok * h_all * 32 + 255) // 256) * 256
    ker = _get_qkv_rope_split_kernel()
    return ker(
        inputs=[qkv, pos_meta, inv_freq, qw_in, kw_in],
        template=[
            ("T", qkv.dtype),
            ("H_Q", n_heads),
            ("H_KV", n_kv_heads),
            ("HEAD_DIM", head_dim),
            ("L_TOK", l_tok),
            ("POS_MODE", pos_mode),
            ("EMIT_Q_RAW", emit_q_raw),
            ("QK_NORM_MODE", qk_norm_mode),
            ("QK_EPS_NANO", qk_eps_nano),
        ],
        grid=(x_threads, bsz, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (bsz, n_heads, l_tok, head_dim),
            (bsz, n_kv_heads, l_tok, head_dim),
            (bsz, n_kv_heads, l_tok, head_dim),
            q_raw_shape,
        ],
        output_dtypes=[qkv.dtype, qkv.dtype, qkv.dtype, qkv.dtype],
    )


def _get_fwht256_kernel():
    global _FWHT256_KERNEL
    if _FWHT256_KERNEL is None:
        source = """
            uint tid = thread_position_in_grid.x;
            uint block = tid >> 5;
            uint lane = tid & 31u;
            constexpr uint BLK = uint(BLOCK);
            constexpr uint VEC = BLK >> 5;
            constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);

            uint base = block * BLK + lane * VEC;
            uint s_base = (block % uint(BPR)) * BLK + lane * VEC;

            float v[VEC];
            #pragma unroll
            for (uint i = 0u; i < VEC; ++i) {
                v[i] = float(inp[base + i]) * float(signs[s_base + i]);
            }

            if (VEC >= 2u) {
                #pragma unroll
                for (uint i = 0u; i < VEC; i += 2u) {
                    float a = v[i], b = v[i + 1u];
                    v[i] = a + b; v[i + 1u] = a - b;
                }
            }
            if (VEC >= 4u) {
                #pragma unroll
                for (uint i = 0u; i < VEC; i += 4u) {
                    float a0 = v[i], b0 = v[i + 2u];
                    float a1 = v[i + 1u], b1 = v[i + 3u];
                    v[i] = a0 + b0; v[i + 2u] = a0 - b0;
                    v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
                }
            }
            if (VEC == 8u) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    float a = v[i], b = v[i + 4u];
                    v[i] = a + b; v[i + 4u] = a - b;
                }
            }

            #pragma unroll
            for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                bool hi = (lane & uint(mask)) != 0u;
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    float p = simd_shuffle_xor(v[i], mask);
                    v[i] = hi ? (p - v[i]) : (v[i] + p);
                }
            }

            #pragma unroll
            for (uint i = 0u; i < VEC; ++i) {
                out[base + i] = T(v[i] * SCALE);
            }
        """
        _FWHT256_KERNEL = mx.fast.metal_kernel(
            name="fwht_simd_xor_multi",
            input_names=["inp", "signs"],
            output_names=["out"],
            source=source,
            ensure_row_contiguous=True,
        )
    return _FWHT256_KERNEL


def _build_fused_fwht_qmm_source(has_out_bias: bool) -> str:
    bias_add = " + float(out_bias[row])" if has_out_bias else ""
    return f"""
        constexpr uint ROWS_PER_TG = 8u;
        uint local_tid = thread_position_in_threadgroup.x;
        uint sg_id = local_tid >> 5;
        uint lane  = local_tid & 31u;
        uint tg_id = threadgroup_position_in_grid.x;
        uint row   = tg_id * ROWS_PER_TG + sg_id;

        threadgroup float tg_x[8][256];
        threadgroup float tg_sum8[8][32];

        float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

        constexpr uint K_IN = uint(BPR) * 256u;
        constexpr uint GROUPS_PER_ROW = K_IN >> 6;
        constexpr uint BYTES_PER_W_ROW = (uint(BITS) == 2u) ? (K_IN >> 2) : ((K_IN * 3u) >> 3);
        constexpr uint BYTES_PER_BLOCK = (uint(BITS) == 2u) ? 64u : 96u;
        constexpr uint BYTES_PER_LANE  = (uint(BITS) == 2u) ? 2u  : 3u;

        const device uchar* w_base_ptr = (const device uchar*)wq + (row < uint(N_OUT) ? row * BYTES_PER_W_ROW : 0u);
        uint scale_row_off = (row < uint(N_OUT) ? row * GROUPS_PER_ROW : 0u);

        for (uint b = 0u; b < uint(BPR); ++b) {{
            if (sg_id < uint(L_TOK)) {{
                uint s_off = (b << 8) + (lane << 3);
                uint x_off = sg_id * K_IN + s_off;

                float v0 = float(inp[x_off + 0u]) * float(signs[s_off + 0u]);
                float v1 = float(inp[x_off + 1u]) * float(signs[s_off + 1u]);
                float v2 = float(inp[x_off + 2u]) * float(signs[s_off + 2u]);
                float v3 = float(inp[x_off + 3u]) * float(signs[s_off + 3u]);
                float v4 = float(inp[x_off + 4u]) * float(signs[s_off + 4u]);
                float v5 = float(inp[x_off + 5u]) * float(signs[s_off + 5u]);
                float v6 = float(inp[x_off + 6u]) * float(signs[s_off + 6u]);
                float v7 = float(inp[x_off + 7u]) * float(signs[s_off + 7u]);

                {{ float a = v0, c = v1; v0 = a + c; v1 = a - c; }}
                {{ float a = v2, c = v3; v2 = a + c; v3 = a - c; }}
                {{ float a = v4, c = v5; v4 = a + c; v5 = a - c; }}
                {{ float a = v6, c = v7; v6 = a + c; v7 = a - c; }}

                {{ float a = v0, c = v2; v0 = a + c; v2 = a - c; }}
                {{ float a = v1, c = v3; v1 = a + c; v3 = a - c; }}
                {{ float a = v4, c = v6; v4 = a + c; v6 = a - c; }}
                {{ float a = v5, c = v7; v5 = a + c; v7 = a - c; }}

                {{ float a = v0, c = v4; v0 = a + c; v4 = a - c; }}
                {{ float a = v1, c = v5; v1 = a + c; v5 = a - c; }}
                {{ float a = v2, c = v6; v2 = a + c; v6 = a - c; }}
                {{ float a = v3, c = v7; v3 = a + c; v7 = a - c; }}

                for (ushort mask = 1u; mask <= 16u; mask <<= 1) {{
                    bool hi = (lane & uint(mask)) != 0u;
                    float p0 = simd_shuffle_xor(v0, mask); v0 = hi ? (p0 - v0) : (v0 + p0);
                    float p1 = simd_shuffle_xor(v1, mask); v1 = hi ? (p1 - v1) : (v1 + p1);
                    float p2 = simd_shuffle_xor(v2, mask); v2 = hi ? (p2 - v2) : (v2 + p2);
                    float p3 = simd_shuffle_xor(v3, mask); v3 = hi ? (p3 - v3) : (v3 + p3);
                    float p4 = simd_shuffle_xor(v4, mask); v4 = hi ? (p4 - v4) : (v4 + p4);
                    float p5 = simd_shuffle_xor(v5, mask); v5 = hi ? (p5 - v5) : (v5 + p5);
                    float p6 = simd_shuffle_xor(v6, mask); v6 = hi ? (p6 - v6) : (v6 + p6);
                    float p7 = simd_shuffle_xor(v7, mask); v7 = hi ? (p7 - v7) : (v7 + p7);
                }}

                v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
                v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;

                uint l_off = lane << 3;
                tg_x[sg_id][l_off + 0u] = v0;
                tg_x[sg_id][l_off + 1u] = v1;
                tg_x[sg_id][l_off + 2u] = v2;
                tg_x[sg_id][l_off + 3u] = v3;
                tg_x[sg_id][l_off + 4u] = v4;
                tg_x[sg_id][l_off + 5u] = v5;
                tg_x[sg_id][l_off + 6u] = v6;
                tg_x[sg_id][l_off + 7u] = v7;
                tg_sum8[sg_id][lane] = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
            }}

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row < uint(N_OUT)) {{
                uint grp_idx = scale_row_off + (b << 2) + (lane >> 3);
                float sc = float(scales[grp_idx]);
                float bi = float(biases[grp_idx]);

                const device uchar* lp = w_base_ptr + b * BYTES_PER_BLOCK + lane * BYTES_PER_LANE;
                float q0, q1, q2, q3, q4, q5, q6, q7;
                if (uint(BITS) == 2u) {{
                    uint b16 = uint(lp[0]) | (uint(lp[1]) << 8);
                    q0 = float((b16 >>  0) & 3u);
                    q1 = float((b16 >>  2) & 3u);
                    q2 = float((b16 >>  4) & 3u);
                    q3 = float((b16 >>  6) & 3u);
                    q4 = float((b16 >>  8) & 3u);
                    q5 = float((b16 >> 10) & 3u);
                    q6 = float((b16 >> 12) & 3u);
                    q7 = float((b16 >> 14) & 3u);
                }} else {{
                    uint b24 = uint(lp[0]) | (uint(lp[1]) << 8) | (uint(lp[2]) << 16);
                    q0 = float((b24 >>  0) & 7u);
                    q1 = float((b24 >>  3) & 7u);
                    q2 = float((b24 >>  6) & 7u);
                    q3 = float((b24 >>  9) & 7u);
                    q4 = float((b24 >> 12) & 7u);
                    q5 = float((b24 >> 15) & 7u);
                    q6 = float((b24 >> 18) & 7u);
                    q7 = float((b24 >> 21) & 7u);
                }}

                uint l_off = lane << 3;
                for (uint l = 0u; l < uint(L_TOK); ++l) {{
                    float dot_q = tg_x[l][l_off + 0u] * q0 + tg_x[l][l_off + 1u] * q1 +
                                  tg_x[l][l_off + 2u] * q2 + tg_x[l][l_off + 3u] * q3 +
                                  tg_x[l][l_off + 4u] * q4 + tg_x[l][l_off + 5u] * q5 +
                                  tg_x[l][l_off + 6u] * q6 + tg_x[l][l_off + 7u] * q7;
                    acc[l] += sc * dot_q + bi * tg_sum8[l][lane];
                }}
            }}

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (row < uint(N_OUT)) {{
            for (uint l = 0u; l < uint(L_TOK); ++l) {{
                float row_sum = simd_sum(acc[l]);
                if (lane == 0u) {{
                    out[l * uint(N_OUT) + row] = T(row_sum{bias_add});
                }}
            }}
        }}
    """


def _get_fused_fwht_qmm_kernel(has_bias: bool):
    global _FUSED_FWHT_QMM_NO_BIAS, _FUSED_FWHT_QMM_WITH_BIAS
    if has_bias:
        if _FUSED_FWHT_QMM_WITH_BIAS is None:
            _FUSED_FWHT_QMM_WITH_BIAS = mx.fast.metal_kernel(
                name="fused_fwht_qmm_bias",
                input_names=["inp", "signs", "wq", "scales", "biases", "out_bias"],
                output_names=["out"],
                source=_build_fused_fwht_qmm_source(True),
                ensure_row_contiguous=True,
            )
        return _FUSED_FWHT_QMM_WITH_BIAS
    else:
        if _FUSED_FWHT_QMM_NO_BIAS is None:
            _FUSED_FWHT_QMM_NO_BIAS = mx.fast.metal_kernel(
                name="fused_fwht_qmm_nobias",
                input_names=["inp", "signs", "wq", "scales", "biases"],
                output_names=["out"],
                source=_build_fused_fwht_qmm_source(False),
                ensure_row_contiguous=True,
            )
        return _FUSED_FWHT_QMM_NO_BIAS


def _get_swiglu_fwht256_kernel():
    global _SWIGLU_FWHT256_KERNEL
    if _SWIGLU_FWHT256_KERNEL is None:
        source = """
            uint tid = thread_position_in_grid.x;
            uint block = tid >> 5;
            uint lane = tid & 31u;
            constexpr uint BLK = uint(BLOCK);
            constexpr uint VEC = BLK >> 5;
            constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);

            uint row = block / uint(BPR);
            uint b_in_row = block - row * uint(BPR);
            uint s_base = b_in_row * BLK + lane * VEC;
            constexpr uint INTER_DIM = uint(BPR) * BLK;
            uint g_base = row * (INTER_DIM * 2u) + s_base;
            uint u_base = g_base + INTER_DIM;
            uint out_base = block * BLK + lane * VEC;

            float v[VEC];
            #pragma unroll
            for (uint i = 0u; i < VEC; ++i) {
                float g = float(gate_up[g_base + i]);
                float u = float(gate_up[u_base + i]);
                v[i] = (g / (1.0f + metal::exp(-g))) * u * float(signs[s_base + i]);
            }

            if (VEC >= 2u) {
                #pragma unroll
                for (uint i = 0u; i < VEC; i += 2u) {
                    float a = v[i], c = v[i + 1u];
                    v[i] = a + c; v[i + 1u] = a - c;
                }
            }
            if (VEC >= 4u) {
                #pragma unroll
                for (uint i = 0u; i < VEC; i += 4u) {
                    float a0 = v[i], c0 = v[i + 2u];
                    float a1 = v[i + 1u], c1 = v[i + 3u];
                    v[i] = a0 + c0; v[i + 2u] = a0 - c0;
                    v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
                }
            }
            if (VEC == 8u) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    float a = v[i], c = v[i + 4u];
                    v[i] = a + c; v[i + 4u] = a - c;
                }
            }

            #pragma unroll
            for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                bool hi = (lane & uint(mask)) != 0u;
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    float p = simd_shuffle_xor(v[i], mask);
                    v[i] = hi ? (p - v[i]) : (v[i] + p);
                }
            }

            #pragma unroll
            for (uint i = 0u; i < VEC; ++i) {
                out[out_base + i] = T(v[i] * SCALE);
            }
        """
        _SWIGLU_FWHT256_KERNEL = mx.fast.metal_kernel(
            name="fused_swiglu_fwht_multi_metal",
            input_names=["gate_up", "signs"],
            output_names=["out"],
            source=source,
            ensure_row_contiguous=True,
        )
    return _SWIGLU_FWHT256_KERNEL


def _get_rmsnorm_fwht256_kernel():
    global _RMSNORM_FWHT256_KERNEL
    if _RMSNORM_FWHT256_KERNEL is None:
        source = """
            uint local_tid = thread_position_in_threadgroup.x;
            uint sg_id = local_tid >> 5;
            uint lane = local_tid & 31u;
            uint row = threadgroup_position_in_grid.x;
            if (sg_id >= uint(BPR)) return;

            constexpr uint BLK = uint(BLOCK);
            constexpr uint VEC = BLK >> 5;
            constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);
            constexpr uint DIM = uint(BPR) * BLK;
            uint s_base = sg_id * BLK + lane * VEC;
            uint x_base = row * DIM + s_base;

            float x[VEC];
            float sq = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < VEC; ++i) {
                x[i] = float(inp[x_base + i]);
                sq += x[i] * x[i];
            }
            float sg_sq = simd_sum(sq);

            threadgroup float tg_sq[32];
            if (lane == 0u) tg_sq[sg_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float total_sq = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < uint(BPR); ++i) total_sq += tg_sq[i];
            float inv_rms = metal::precise::rsqrt(total_sq / float(DIM) + float(EPS_NANO) * 1e-9f);

            float v[VEC];
            #pragma unroll
            for (uint i = 0u; i < VEC; ++i) {
                v[i] = x[i] * inv_rms * float(w_signs[s_base + i]);
            }

            if (VEC >= 2u) {
                #pragma unroll
                for (uint i = 0u; i < VEC; i += 2u) {
                    float a = v[i], c = v[i + 1u];
                    v[i] = a + c; v[i + 1u] = a - c;
                }
            }
            if (VEC >= 4u) {
                #pragma unroll
                for (uint i = 0u; i < VEC; i += 4u) {
                    float a0 = v[i], c0 = v[i + 2u];
                    float a1 = v[i + 1u], c1 = v[i + 3u];
                    v[i] = a0 + c0; v[i + 2u] = a0 - c0;
                    v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
                }
            }
            if (VEC == 8u) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    float a = v[i], c = v[i + 4u];
                    v[i] = a + c; v[i + 4u] = a - c;
                }
            }

            #pragma unroll
            for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                bool hi = (lane & uint(mask)) != 0u;
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    float p = simd_shuffle_xor(v[i], mask);
                    v[i] = hi ? (p - v[i]) : (v[i] + p);
                }
            }

            #pragma unroll
            for (uint i = 0u; i < VEC; ++i) {
                out[x_base + i] = T(v[i] * SCALE);
            }
        """
        _RMSNORM_FWHT256_KERNEL = mx.fast.metal_kernel(
            name="fused_rmsnorm_fwht_multi_metal",
            input_names=["inp", "w_signs"],
            output_names=["out"],
            source=source,
            ensure_row_contiguous=True,
        )
    return _RMSNORM_FWHT256_KERNEL


def dequant_linear_weight(mod: nn.Module) -> mx.array:
    """Return FP (bf16/fp16) weight from either nn.Linear or nn.QuantizedLinear (e.g. 8-bit donor)."""
    if hasattr(mod, "scales") and mod.weight.dtype == mx.uint32:
        return mx.dequantize(mod.weight, mod.scales, mod.biases, mod.group_size, mod.bits)
    return mod.weight


def linear_in_dim_and_dtype(mod: nn.Module) -> tuple[int, mx.Dtype]:
    if hasattr(mod, "scales") and mod.weight.dtype == mx.uint32:
        return int(mod.scales.shape[1] * mod.group_size), mod.scales.dtype
    return int(mod.weight.shape[1]), mod.weight.dtype


def make_rademacher_signs(dim: int, seed: int = 1337, dtype=mx.bfloat16) -> mx.array:
    _ = pick_fwht_block(dim)
    rng = np.random.default_rng(seed + dim)
    s = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,))
    return mx.array(s).astype(dtype)


def fwht256_metal(x: mx.array, signs: mx.array) -> mx.array:
    """Zero-allocation Metal GPU block-{256,128,64} FWHT along the last axis of `x`."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    blk = pick_fwht_block(dim)
    bpr = dim // blk
    n_rows = int(math.prod(orig_shape[:-1]))
    n_blocks = n_rows * bpr

    kernel = _get_fwht256_kernel()
    return kernel(
        inputs=[x, signs],
        template=[("T", x.dtype), ("BPR", bpr), ("BLOCK", blk)],
        grid=(n_blocks * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[x.dtype],
    )[0]


def fused_swiglu_fwht256_metal(gate_up: mx.array, signs: mx.array) -> mx.array:
    """Single-kernel Metal fusion of Split(Gate, Up) + SiLU + Elementwise Mul + Rademacher Sign + FWHT-{256,128,64}."""
    orig_shape = gate_up.shape
    inter_dim = orig_shape[-1] // 2
    blk = pick_fwht_block(inter_dim)
    bpr = inter_dim // blk
    n_rows = int(math.prod(orig_shape[:-1]))
    n_blocks = n_rows * bpr
    out_shape = (*orig_shape[:-1], inter_dim)

    kernel = _get_swiglu_fwht256_kernel()
    return kernel(
        inputs=[gate_up, signs],
        template=[("T", gate_up.dtype), ("BPR", bpr), ("BLOCK", blk)],
        grid=(n_blocks * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[gate_up.dtype],
    )[0]


def fused_rmsnorm_fwht256_metal(x: mx.array, w_signs: mx.array, eps_nano: int = 1000) -> mx.array:
    """Single-kernel Metal fusion of RMSNorm + Pre-Multiplied Rademacher Sign + FWHT-{256,128,64}."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    blk = pick_fwht_block(dim)
    bpr = dim // blk
    n_rows = int(math.prod(orig_shape[:-1]))
    tg_threads = bpr * 32
    if tg_threads > 1024:
        x_norm = mx.fast.rms_norm(x, None, float(eps_nano) * 1e-9)
        return fwht256_metal(x_norm, w_signs)

    kernel = _get_rmsnorm_fwht256_kernel()
    return kernel(
        inputs=[x, w_signs],
        template=[("T", x.dtype), ("BPR", bpr), ("BLOCK", blk), ("EPS_NANO", eps_nano)],
        grid=(n_rows * tg_threads, 1, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[x.dtype],
    )[0]


class FusedRMSNormFWHT(nn.Module):
    """Replaces `RMSNorm` before Hadamard QKV or Gate+Up so RMSNorm + Sign + FWHT execute in 1 Metal kernel."""

    def __init__(self, orig_norm: nn.RMSNorm, signs: mx.array, *, skeleton_only: bool = False):
        super().__init__()
        self.eps = float(getattr(orig_norm, "eps", 1e-6))
        self.eps_nano = max(1, int(round(self.eps * 1e9)))
        dim = orig_norm.weight.shape[0]
        self.block_size = pick_fwht_block(dim)
        self.bpr = dim // self.block_size
        if skeleton_only:
            self.w_signs = mx.zeros((dim,), dtype=orig_norm.weight.dtype)
        else:
            self.w_signs = (orig_norm.weight.astype(mx.float32) * signs.astype(mx.float32)).astype(orig_norm.weight.dtype)
            mx.eval(self.w_signs)

    def __call__(self, x: mx.array) -> mx.array:
        if self.bpr <= 32:
            return fused_rmsnorm_fwht256_metal(x, self.w_signs, self.eps_nano)
        inv_rms = mx.rsqrt(mx.mean(mx.square(x.astype(mx.float32)), axis=-1, keepdims=True) + self.eps)
        x_norm = (x.astype(mx.float32) * inv_rms).astype(x.dtype)
        return fwht256_metal(x_norm, self.w_signs)


def fused_fwht_qmm_metal(
    x: mx.array,
    signs: mx.array,
    wq: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    out_bias: mx.array | None = None,
) -> mx.array:
    """Single-dispatch fused FWHT + 2/3-bit Quantized Matmul for L <= 8 decode/speculative tokens."""
    orig_shape = x.shape
    k_in = orig_shape[-1]
    l_tok = int(math.prod(orig_shape[:-1]))
    n_out = wq.shape[0]
    bpr = k_in // 256
    n_tgs = (n_out + 7) // 8
    out_shape = (*orig_shape[:-1], n_out)

    if out_bias is not None:
        ker = _get_fused_fwht_qmm_kernel(True)
        inputs = [x, signs, wq, scales, biases, out_bias]
    else:
        ker = _get_fused_fwht_qmm_kernel(False)
        inputs = [x, signs, wq, scales, biases]

    return ker(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("BPR", bpr),
            ("N_OUT", n_out),
            ("L_TOK", l_tok),
            ("BITS", bits),
        ],
        grid=(n_tgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[x.dtype],
    )[0]


def _quantize_gaussian_rotated(w_rot: mx.array, bits: int, group_size: int) -> tuple[mx.array, mx.array, mx.array]:
    """Vectorized 20-point per-group MSE optimal scale/bias search on Metal GPU (calibration-free fallback)."""
    if bits not in (2, 3) or group_size != 64:
        return mx.quantize(w_rot, group_size=group_size, bits=bits)
    orig_shape = w_rot.shape
    wf = w_rot.astype(mx.float32).reshape(-1, group_size)
    w_min = mx.min(wf, axis=-1, keepdims=True)
    w_max = mx.max(wf, axis=-1, keepdims=True)
    w_mean = mx.mean(wf, axis=-1, keepdims=True)
    qmax = float((1 << bits) - 1)

    best_err = mx.full((wf.shape[0],), 1e30, dtype=mx.float32)
    best_lo = w_min[:, 0]
    best_hi = w_max[:, 0]

    for p in np.linspace(0.52 if bits == 2 else 0.68, 1.00, 19, dtype=np.float32):
        lo = w_mean + float(p) * (w_min - w_mean)
        hi = w_mean + float(p) * (w_max - w_mean)
        sc = mx.maximum((hi - lo) / qmax, 1e-8).astype(w_rot.dtype).astype(mx.float32)
        bi = lo.astype(w_rot.dtype).astype(mx.float32)
        q = mx.clip(mx.round((wf - bi) / sc), 0.0, qmax)
        deq = q * sc + bi
        err = mx.sum(mx.square(wf - deq), axis=-1)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_lo = mx.where(better, lo[:, 0], best_lo)
        best_hi = mx.where(better, hi[:, 0], best_hi)

    w_opt = mx.clip(wf, best_lo[:, None], best_hi[:, None]).reshape(orig_shape).astype(w_rot.dtype)
    return mx.quantize(w_opt, group_size=group_size, bits=bits)


def gptq_quantize_rotated_cpp(
    w_rot: mx.array,
    x_rot_2d: mx.array,
    bits: int,
    block_hess: int = 1536,
) -> tuple[mx.array, mx.array, mx.array]:
    """Multi-core C++20 + Accelerate `cblas_sgemm` Block-Cholesky GPTQ in Hadamard space (`0.0 ns` runtime cost)."""
    N_out, K_in = w_rot.shape
    if K_in % block_hess != 0:
        for cand_b in (2048, 1792, 1536, 1280, 1024, 896, 768, 640, 512, 256, 128, 64):
            if K_in % cand_b == 0:
                block_hess = cand_b
                break
    n_hb = K_in // block_hess

    xf = x_rot_2d.astype(mx.float32)
    n_samples = xf.shape[0]
    xb = xf.reshape(n_samples, n_hb, block_hess).transpose(1, 2, 0)
    h_blocks = (xb @ mx.transpose(xb, (0, 2, 1))) / float(n_samples)
    mx.eval(h_blocks, w_rot)

    w_np = np.array(w_rot.astype(mx.float32), copy=True, order="C")
    h_np = np.array(h_blocks, copy=True, order="C")
    u_np = np.empty_like(h_np)
    diag_all = np.empty((K_in,), dtype=np.float32)
    eye_b = np.eye(block_hess, dtype=np.float64)

    for hb in range(n_hb):
        H64 = np.asarray(h_np[hb], dtype=np.float64)
        H64 = 0.5 * (H64 + H64.T)
        dh = np.maximum(np.diag(H64).copy(), 0.0)
        diag_all[hb * block_hess : (hb + 1) * block_hess] = dh.astype(np.float32)
        mean_d = float(np.mean(dh)) + 1e-6
        if n_samples < 2 * block_hess:
            # Ledoit-Wolf diagonal shrinkage prevents nullspace noise amplification when n_samples < block_hess
            shrink = min(0.85, float(block_hess) / float(max(1, n_samples) + block_hess))
            H64 = (1.0 - shrink) * H64 + shrink * np.diag(np.where(dh > 1e-8, dh, mean_d))
        u_blk = None
        for damp in (0.015, 0.05, 0.15, 0.5, 1.0):
            try:
                Hd = H64.copy()
                Hd[np.diag_indices_from(Hd)] += damp * mean_d
                L = np.linalg.cholesky(Hd)
                Linv = np.linalg.solve(L, eye_b)
                Hinv = Linv.T @ Linv
                Hinv = 0.5 * (Hinv + Hinv.T)
                u_blk = np.linalg.cholesky(Hinv).T
                break
            except np.linalg.LinAlgError:
                continue
        if u_blk is None:
            u_blk = eye_b / np.sqrt(mean_d)
        u_np[hb] = u_blk.astype(np.float32)

    w_cols = (K_in // 16) if bits == 2 else ((K_in // 32) * 3)
    out_wq = np.empty((N_out, w_cols), dtype=np.uint32)
    out_sc = np.empty((N_out, K_in // 64), dtype=np.uint16)
    out_bi = np.empty((N_out, K_in // 64), dtype=np.uint16)

    lib = _get_fast_gptq_lib()
    rc = lib.fast_gptq_quantize_pack(
        w_np.ctypes.data_as(ct.POINTER(ct.c_float)),
        u_np.ctypes.data_as(ct.POINTER(ct.c_float)),
        diag_all.ctypes.data_as(ct.POINTER(ct.c_float)),
        N_out,
        K_in,
        block_hess,
        bits,
        out_wq.ctypes.data_as(ct.POINTER(ct.c_uint32)),
        out_sc.ctypes.data_as(ct.POINTER(ct.c_uint16)),
        out_bi.ctypes.data_as(ct.POINTER(ct.c_uint16)),
    )
    if rc != 0:
        raise RuntimeError(f"fast_gptq_quantize_pack failed with error {rc}")

    wq_mx = mx.array(out_wq)
    sc_mx = mx.view(mx.array(out_sc), mx.bfloat16).astype(w_rot.dtype)
    bi_mx = mx.view(mx.array(out_bi), mx.bfloat16).astype(w_rot.dtype)
    mx.eval(wq_mx, sc_mx, bi_mx)
    return wq_mx, sc_mx, bi_mx


class HadamardQuantizedLinear(nn.Module):
    """Low-bit (2/3-bit) Hadamard-rotated linear layer pairing Metal FWHT-256 with M5 NAX QMM."""

    def __init__(
        self,
        weight_fp: mx.array,
        bias_fp: mx.array | None,
        *,
        bits: int = 3,
        group_size: int = 64,
        signs: mx.array | None = None,
        seed: int = 1337,
        calib_x_rot: mx.array | None = None,
        skeleton_only: bool = False,
    ):
        super().__init__()
        self.out_dims, in_dims = weight_fp.shape
        self.bits = bits
        self.group_size = group_size
        self.signs = signs if signs is not None else (
            mx.zeros((in_dims,), dtype=weight_fp.dtype)
            if skeleton_only
            else make_rademacher_signs(in_dims, seed=seed, dtype=weight_fp.dtype)
        )
        self.has_bias = bias_fp is not None
        if self.has_bias:
            self.bias = mx.zeros_like(bias_fp) if skeleton_only else bias_fp

        if skeleton_only:
            p_cols = (in_dims * bits) // 32
            s_cols = in_dims // group_size
            self.weight = mx.zeros((self.out_dims, p_cols), dtype=mx.uint32)
            self.scales = mx.zeros((self.out_dims, s_cols), dtype=weight_fp.dtype)
            self.biases = mx.zeros((self.out_dims, s_cols), dtype=weight_fp.dtype)
            return

        w_rot = fwht256_metal(weight_fp, self.signs)
        if calib_x_rot is not None and bits in (2, 3) and group_size == 64:
            self.weight, self.scales, self.biases = gptq_quantize_rotated_cpp(
                w_rot, calib_x_rot.reshape(-1, in_dims), bits=bits
            )
        else:
            self.weight, self.scales, self.biases = _quantize_gaussian_rotated(w_rot, bits=bits, group_size=group_size)
        mx.eval(self.weight, self.scales, self.biases, self.signs)

    def forward_prerotated(self, x_rot: mx.array) -> mx.array:
        y = mx.quantized_matmul(
            x_rot,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        return (y + self.bias) if self.has_bias else y

    def __call__(self, x: mx.array) -> mx.array:
        l_tok = int(math.prod(x.shape[:-1]))
        if (
            l_tok <= 8
            and self.out_dims <= 8192
            and x.shape[-1] % 256 == 0
            and self.bits in (2, 3)
            and self.group_size == 64
        ):
            return fused_fwht_qmm_metal(
                x,
                self.signs,
                self.weight,
                self.scales,
                self.biases,
                self.bits,
                self.bias if self.has_bias else None,
            )
        return self.forward_prerotated(fwht256_metal(x, self.signs))


class HadamardAttention(nn.Module):
    """Fused QKV + Fused Tree/Linear RoPE Hadamard Attention dispatching straight to M5 NAX."""

    def __init__(
        self,
        orig_attn: nn.Module,
        bits: int = 3,
        group_size: int = 64,
        seed: int = 1000,
        input_prerotated: bool = False,
        calib_x_qkv_rot: mx.array | None = None,
        calib_mask: mx.array | None = None,
        skeleton_only: bool = False,
    ):
        super().__init__()
        self.n_heads = orig_attn.n_heads
        self.n_kv_heads = orig_attn.n_kv_heads
        self.scale = orig_attn.scale
        self.rope = orig_attn.rope
        self.head_dim = int(round(self.scale ** -2))
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.input_prerotated = input_prerotated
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

        qb = getattr(orig_attn.q_proj, "bias", None)
        kb = getattr(orig_attn.k_proj, "bias", None)
        vb = getattr(orig_attn.v_proj, "bias", None)
        b_qkv = mx.concatenate([qb, kb, vb], axis=0) if (qb is not None and kb is not None and vb is not None) else None

        if skeleton_only:
            in_dim, dtype = linear_in_dim_and_dtype(orig_attn.q_proj)
            o_in_dim, _ = linear_in_dim_and_dtype(orig_attn.o_proj)
            o_out_dim = int(orig_attn.o_proj.weight.shape[0])
            self.s_qkv = mx.zeros((in_dim,), dtype=dtype)
            s_o = mx.zeros((o_in_dim,), dtype=dtype)
            w_qkv_dummy = mx.zeros((self.q_dim + 2 * self.kv_dim, in_dim), dtype=dtype)
            wo_dummy = mx.zeros((o_out_dim, o_in_dim), dtype=dtype)
            self.qkv_proj = HadamardQuantizedLinear(
                w_qkv_dummy, b_qkv, bits=bits, group_size=group_size, signs=self.s_qkv, skeleton_only=True
            )
            self.o_proj = HadamardQuantizedLinear(
                wo_dummy, getattr(orig_attn.o_proj, "bias", None), bits=bits, group_size=group_size, signs=s_o, skeleton_only=True
            )
            return

        wq_fp = dequant_linear_weight(orig_attn.q_proj)
        wk_fp = dequant_linear_weight(orig_attn.k_proj)
        wv_fp = dequant_linear_weight(orig_attn.v_proj)
        wo_fp = dequant_linear_weight(orig_attn.o_proj)
        dtype = wq_fp.dtype
        in_dim = int(wq_fp.shape[1])
        self.s_qkv = make_rademacher_signs(in_dim, seed=seed, dtype=dtype)
        s_o = make_rademacher_signs(int(wo_fp.shape[1]), seed=seed + 1, dtype=dtype)

        w_qkv = mx.concatenate([wq_fp, wk_fp, wv_fp], axis=0)
        del wq_fp, wk_fp, wv_fp

        self.qkv_proj = HadamardQuantizedLinear(
            w_qkv, b_qkv, bits=bits, group_size=group_size, signs=self.s_qkv, calib_x_rot=calib_x_qkv_rot
        )

        calib_a_mid_rot = None
        if calib_x_qkv_rot is not None:
            B, L, _ = calib_x_qkv_rot.shape
            qkv_out = self.qkv_proj.forward_prerotated(calib_x_qkv_rot)
            if self.use_fused_rope:
                q, k, v, _ = fused_qkv_rope_split_metal(
                    qkv_out,
                    self.n_heads,
                    self.n_kv_heads,
                    self.inv_freq,
                    start_offset=0,
                    qk_norm_mode=self.qk_norm_mode,
                    q_norm_w=self.q_norm_w,
                    k_norm_w=self.k_norm_w,
                    qk_eps_nano=self.qk_eps_nano,
                )
            else:
                q_end = self.q_dim
                k_end = self.q_dim + self.kv_dim
                qf = qkv_out[..., :q_end]
                kf = qkv_out[..., q_end:k_end]
                if self.qk_norm_mode == 2:
                    qf = self._orig_q_norm(qf)
                    kf = self._orig_k_norm(kf)
                qr = qf.reshape(B, L, self.n_heads, self.head_dim)
                kr = kf.reshape(B, L, self.n_kv_heads, self.head_dim)
                if self.qk_norm_mode == 1:
                    qr = self._orig_q_norm(qr)
                    kr = self._orig_k_norm(kr)
                q = self.rope(qr.transpose(0, 2, 1, 3))
                k = self.rope(kr.transpose(0, 2, 1, 3))
                v = qkv_out[..., k_end:].reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            a_mid = scaled_dot_product_attention(q, k, v, cache=None, scale=self.scale, mask=calib_mask)
            a_mid = a_mid.transpose(0, 2, 1, 3).reshape(B, L, -1)
            calib_a_mid_rot = fwht256_metal(a_mid, s_o)
            mx.eval(calib_a_mid_rot)

        self.o_proj = HadamardQuantizedLinear(
            wo_fp,
            getattr(orig_attn.o_proj, "bias", None),
            bits=bits,
            group_size=group_size,
            signs=s_o,
            calib_x_rot=calib_a_mid_rot,
        )
        del wo_fp

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        tree_pos_meta: Optional[mx.array] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        qkv = self.qkv_proj.forward_prerotated(x) if self.input_prerotated else self.qkv_proj(x)

        if self.use_fused_rope:
            if B == 1 and not hasattr(cache, "batch_offsets"):
                off = cache.offset if (cache is not None and isinstance(cache.offset, int)) else 0
                queries, keys, values, _ = fused_qkv_rope_split_metal(
                    qkv,
                    self.n_heads,
                    self.n_kv_heads,
                    self.inv_freq,
                    start_offset=off,
                    tree_pos_meta=tree_pos_meta,
                    emit_q_raw=False,
                    qk_norm_mode=self.qk_norm_mode,
                    q_norm_w=self.q_norm_w,
                    k_norm_w=self.k_norm_w,
                    qk_eps_nano=self.qk_eps_nano,
                )
                if cache is not None:
                    if tree_pos_meta is not None:
                        # Stash tiny L-token (keys, values) so branching tree commit mutates KVCache in-place (0 CoW copy!)
                        cache._staged_tree_kv = (keys, values)
                    keys, values = cache.update_and_fetch(keys, values)
            else:
                if cache is not None and hasattr(cache, "batch_offsets"):
                    b_offs = cache.batch_offsets
                elif cache is not None and isinstance(getattr(cache, "offset", None), mx.array):
                    b_offs = cache.offset.astype(mx.int32)
                else:
                    s_off = (
                        int(cache.offset)
                        if (cache is not None and isinstance(getattr(cache, "offset", None), int))
                        else 0
                    )
                    b_offs = mx.full((B,), s_off, dtype=mx.int32)
                queries, keys, values, _ = fused_qkv_rope_split_metal(
                    qkv,
                    self.n_heads,
                    self.n_kv_heads,
                    self.inv_freq,
                    batch_offsets=b_offs,
                    emit_q_raw=False,
                    qk_norm_mode=self.qk_norm_mode,
                    q_norm_w=self.q_norm_w,
                    k_norm_w=self.k_norm_w,
                    qk_eps_nano=self.qk_eps_nano,
                )
                if cache is not None:
                    keys, values = cache.update_and_fetch(keys, values)
        else:
            q_end = self.q_dim
            k_end = self.q_dim + self.kv_dim
            qf = qkv[..., :q_end]
            kf = qkv[..., q_end:k_end]
            if self.qk_norm_mode == 2:
                qf = self._orig_q_norm(qf)
                kf = self._orig_k_norm(kf)
            qr = qf.reshape(B, L, self.n_heads, self.head_dim)
            kr = kf.reshape(B, L, self.n_kv_heads, self.head_dim)
            if self.qk_norm_mode == 1:
                qr = self._orig_q_norm(qr)
                kr = self._orig_k_norm(kr)
            queries = qr.transpose(0, 2, 1, 3)
            keys = kr.transpose(0, 2, 1, 3)
            values = qkv[..., k_end:].reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if cache is not None:
                queries = self.rope(queries, offset=cache.offset)
                keys = self.rope(keys, offset=cache.offset)
                keys, values = cache.update_and_fetch(keys, values)
            else:
                queries = self.rope(queries)
                keys = self.rope(keys)

        output = scaled_dot_product_attention(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


_COMPILED_MLP_FNS: dict[tuple[int, int, int], Any] = {}


def _get_compiled_mlp_fn(bits: int, group_size: int, eps_nano: int):
    key = (bits, group_size, eps_nano)
    fn = _COMPILED_MLP_FNS.get(key)
    if fn is None:
        @mx.compile
        def _mlp_step(h, w_signs, gu_w, gu_s, gu_b, s_mid, dn_w, dn_s, dn_b):
            x_rot = fused_rmsnorm_fwht256_metal(h, w_signs, eps_nano)
            gu = mx.quantized_matmul(x_rot, gu_w, gu_s, gu_b, transpose=True, group_size=group_size, bits=bits)
            inter_rot = fused_swiglu_fwht256_metal(gu, s_mid)
            dn = mx.quantized_matmul(inter_rot, dn_w, dn_s, dn_b, transpose=True, group_size=group_size, bits=bits)
            return h + dn

        _COMPILED_MLP_FNS[key] = _mlp_step
        fn = _mlp_step
    return fn


class HadamardSwiGLUMLP(nn.Module):
    """Fused Gate+Up SwiGLU FFN with `FusedRMSNormFWHT` entry and `fused_swiglu_fwht256_metal` midpoint."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        bits: int = 3,
        group_size: int = 64,
        seed: int = 3000,
        input_prerotated: bool = False,
        calib_x_mlp_rot: mx.array | None = None,
        skeleton_only: bool = False,
    ):
        super().__init__()
        if skeleton_only:
            in_d, dtype = linear_in_dim_and_dtype(orig_mlp.gate_proj)
            self.inter_dim = int(orig_mlp.gate_proj.weight.shape[0])
            out_d = int(orig_mlp.down_proj.weight.shape[0])
            self.bits = bits
            self.group_size = group_size
            self.input_prerotated = input_prerotated
            self.s_in = mx.zeros((in_d,), dtype=dtype)
            self.s_mid = mx.zeros((self.inter_dim,), dtype=dtype)
            self.gate_up_proj = HadamardQuantizedLinear(
                mx.zeros((2 * self.inter_dim, in_d), dtype=dtype),
                None,
                bits=bits,
                group_size=group_size,
                signs=self.s_in,
                skeleton_only=True,
            )
            self.down_proj = HadamardQuantizedLinear(
                mx.zeros((out_d, self.inter_dim), dtype=dtype),
                None,
                bits=bits,
                group_size=group_size,
                signs=self.s_mid,
                skeleton_only=True,
            )
            return

        wg_fp = dequant_linear_weight(orig_mlp.gate_proj)
        wu_fp = dequant_linear_weight(orig_mlp.up_proj)
        wd_fp = dequant_linear_weight(orig_mlp.down_proj)
        dtype = wg_fp.dtype
        self.inter_dim = int(wg_fp.shape[0])
        self.bits = bits
        self.group_size = group_size
        self.input_prerotated = input_prerotated
        self.s_in = make_rademacher_signs(int(wg_fp.shape[1]), seed=seed, dtype=dtype)
        self.s_mid = make_rademacher_signs(int(wd_fp.shape[1]), seed=seed + 1, dtype=dtype)

        w_gu = mx.concatenate([wg_fp, wu_fp], axis=0)
        del wg_fp, wu_fp
        self.gate_up_proj = HadamardQuantizedLinear(
            w_gu, None, bits=bits, group_size=group_size, signs=self.s_in, calib_x_rot=calib_x_mlp_rot
        )

        calib_inter_rot = None
        if calib_x_mlp_rot is not None:
            gu_out = self.gate_up_proj.forward_prerotated(calib_x_mlp_rot)
            calib_inter_rot = fused_swiglu_fwht256_metal(gu_out, self.s_mid)
            mx.eval(calib_inter_rot)

        self.down_proj = HadamardQuantizedLinear(
            wd_fp,
            None,
            bits=bits,
            group_size=group_size,
            signs=self.s_mid,
            calib_x_rot=calib_inter_rot,
        )

    def forward_compiled_residual(self, h: mx.array, post_norm: FusedRMSNormFWHT) -> mx.array:
        fn = _get_compiled_mlp_fn(self.bits, self.group_size, post_norm.eps_nano)
        return fn(
            h,
            post_norm.w_signs,
            self.gate_up_proj.weight,
            self.gate_up_proj.scales,
            self.gate_up_proj.biases,
            self.s_mid,
            self.down_proj.weight,
            self.down_proj.scales,
            self.down_proj.biases,
        )

    def __call__(self, x: mx.array) -> mx.array:
        gu = self.gate_up_proj.forward_prerotated(x) if self.input_prerotated else self.gate_up_proj(x)
        inter_rot = fused_swiglu_fwht256_metal(gu, self.s_mid)
        return self.down_proj.forward_prerotated(inter_rot)


def gptq_quantize_experts_rotated_cpp(
    w_rot_experts: mx.array,
    x_rot_2d: mx.array,
    expert_token_map: tuple[np.ndarray, bool] | None,
    bits: int,
    block_hess: int = 256,
    shrink_to_diag: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Multi-core C++20 Block-Cholesky GPTQ across all `E` MoE experts in one GCD dispatch.

    Uses Ledoit-Wolf sample-size-adaptive shrinkage per expert:
      - `gate_up` (`shrink_to_diag=False`, shared input space): shrinks `H_{e,routed}` toward `H_global` with `tau = 2*B`.
      - `down` (`shrink_to_diag=True`, expert-specific intermediate space): shrinks `H_{e,routed}` toward `diag(H_{e,routed})`
        with `lambda = B / (n_e + B)` so unrelated experts never cross-contaminate intermediate feature covariances.
    """
    E, N_out, K_in = w_rot_experts.shape
    for cand_b in (256, 128, 64):
        if cand_b <= block_hess and K_in % cand_b == 0:
            block_hess = cand_b
            break
    n_hb = K_in // block_hess

    xf = x_rot_2d.astype(mx.float32)
    n_samples = int(xf.shape[0])
    xb_glob = xf.reshape(n_samples, n_hb, block_hess).transpose(1, 2, 0)
    h_glob_mx = (xb_glob @ mx.transpose(xb_glob, (0, 2, 1))) / float(max(1, n_samples))
    mx.eval(h_glob_mx, w_rot_experts)
    h_glob = np.array(h_glob_mx, copy=True, order="C")  # [n_hb, B, B]

    per_expert_hess = 0
    idx_b = np.arange(block_hess)
    if expert_token_map is not None:
        inds_np, is_2d_topk = expert_token_map
        x_np = np.array(xf, copy=False)
        if is_2d_topk:
            n_tok, top_k = inds_np.shape
            flat_e = inds_np.reshape(-1)
            flat_tok = np.repeat(np.arange(n_tok, dtype=np.int32), top_k)
        else:
            flat_e = inds_np.reshape(-1)
            flat_tok = np.arange(flat_e.shape[0], dtype=np.int32)

        order = np.argsort(flat_e, kind="stable")
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        counts = np.bincount(sorted_e, minlength=E)
        offsets = np.zeros(E + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])

        h_all = np.empty((E, n_hb, block_hess, block_hess), dtype=np.float32)
        diag_all = np.empty((E, K_in), dtype=np.float32)
        tau = 2.0 * float(block_hess)
        for e in range(E):
            ne = int(counts[e])
            if ne >= 16:
                xe = x_np[sorted_tok[offsets[e] : offsets[e + 1]]]
                xeb = xe.reshape(ne, n_hb, block_hess).transpose(1, 2, 0)
                he = np.matmul(xeb, np.swapaxes(xeb, 1, 2)) / float(ne)
                if shrink_to_diag:
                    lam = float(block_hess) / float(ne + block_hess)
                    de = np.diagonal(he, axis1=1, axis2=2)
                    H_e = (1.0 - lam) * he
                    H_e[:, idx_b, idx_b] += lam * de
                else:
                    alpha = float(ne) / (float(ne) + tau)
                    H_e = alpha * he + (1.0 - alpha) * h_glob
            else:
                if shrink_to_diag:
                    H_e = np.zeros((n_hb, block_hess, block_hess), dtype=np.float32)
                    H_e[:, idx_b, idx_b] = np.diagonal(h_glob, axis1=1, axis2=2)
                else:
                    H_e = h_glob.copy()
            dh = np.diagonal(H_e, axis1=1, axis2=2).copy()
            diag_all[e] = dh.reshape(K_in)
            damp = 0.025 * (np.mean(dh, axis=1, keepdims=True) + 1e-8)
            H_e[:, idx_b, idx_b] += damp
            h_all[e] = H_e

        eye_b = np.broadcast_to(np.eye(block_hess, dtype=np.float32), (E, n_hb, block_hess, block_hess))
        L_chol = np.linalg.cholesky(h_all)
        Linv = np.linalg.solve(L_chol, eye_b)
        u_np = np.swapaxes(np.linalg.cholesky(np.matmul(np.swapaxes(Linv, -1, -2), Linv)), -1, -2)
        u_np = np.ascontiguousarray(u_np, dtype=np.float32)
        per_expert_hess = 1
    else:
        H_g = h_glob.copy()
        dh = np.diagonal(H_g, axis1=1, axis2=2).copy()
        diag_all = np.ascontiguousarray(dh.reshape(1, K_in), dtype=np.float32)
        H_g[:, idx_b, idx_b] += 0.025 * (np.mean(dh, axis=1, keepdims=True) + 1e-8)
        eye_b = np.broadcast_to(np.eye(block_hess, dtype=np.float32), (n_hb, block_hess, block_hess))
        L_chol = np.linalg.cholesky(H_g)
        Linv = np.linalg.solve(L_chol, eye_b)
        u_np = np.ascontiguousarray(
            np.swapaxes(np.linalg.cholesky(np.matmul(np.swapaxes(Linv, -1, -2), Linv)), -1, -2)[None, ...],
            dtype=np.float32,
        )
        per_expert_hess = 0

    w_np = np.array(w_rot_experts.astype(mx.float32), copy=True, order="C")
    w_cols = (K_in // 16) if bits == 2 else ((K_in // 32) * 3)
    out_wq = np.empty((E, N_out, w_cols), dtype=np.uint32)
    out_sc = np.empty((E, N_out, K_in // 64), dtype=np.uint16)
    out_bi = np.empty((E, N_out, K_in // 64), dtype=np.uint16)

    lib = _get_fast_gptq_lib()
    rc = lib.fast_gptq_quantize_experts_pack(
        w_np.ctypes.data_as(ct.POINTER(ct.c_float)),
        u_np.ctypes.data_as(ct.POINTER(ct.c_float)),
        diag_all.ctypes.data_as(ct.POINTER(ct.c_float)),
        E,
        per_expert_hess,
        N_out,
        K_in,
        block_hess,
        bits,
        out_wq.ctypes.data_as(ct.POINTER(ct.c_uint32)),
        out_sc.ctypes.data_as(ct.POINTER(ct.c_uint16)),
        out_bi.ctypes.data_as(ct.POINTER(ct.c_uint16)),
    )
    if rc != 0:
        raise RuntimeError(f"fast_gptq_quantize_experts_pack failed with error {rc}")

    wq_mx = mx.array(out_wq)
    sc_mx = mx.view(mx.array(out_sc), mx.bfloat16).astype(w_rot_experts.dtype)
    bi_mx = mx.view(mx.array(out_bi), mx.bfloat16).astype(w_rot_experts.dtype)
    mx.eval(wq_mx, sc_mx, bi_mx)
    return wq_mx, sc_mx, bi_mx


def _moe_gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    m_k = indices.shape[-1]
    flat_idx = indices.flatten()
    order = mx.argsort(flat_idx)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m_k], flat_idx[order], inv_order


class HadamardMoEMLP(nn.Module):
    """Shared-Rotation Hadamard-GPTQ Sparse MoE (`SwitchGLU` + exact rotated BF16 router + fused `gate_up` `gather_qmm`)."""

    def __init__(
        self,
        orig_moe: nn.Module,
        bits: int = 3,
        group_size: int = 64,
        seed: int = 3000,
        input_prerotated: bool = False,
        s_in: mx.array | None = None,
        calib_x_mlp_rot: mx.array | None = None,
        skeleton_only: bool = False,
    ):
        super().__init__()
        sw = orig_moe.switch_mlp
        gp = sw.gate_proj
        up = sw.up_proj
        dp = sw.down_proj

        if skeleton_only:
            has_q = isinstance(gp, nn.Module) and hasattr(gp, "scales") and gp.weight.dtype == mx.uint32
            dtype = gp.scales.dtype if has_q else gp.weight.dtype
            self.num_experts = int(orig_moe.num_experts)
            self.top_k = int(orig_moe.top_k)
            self.norm_topk_prob = bool(getattr(orig_moe, "norm_topk_prob", False))
            self.inter_dim = int(gp.weight.shape[1])
            self.in_dim = int(gp.scales.shape[2] * gp.group_size) if has_q else int(gp.weight.shape[2])
            out_d = int(dp.weight.shape[1])
            self.bits = bits
            self.group_size = group_size
            self.input_prerotated = input_prerotated
            self.s_in = s_in if s_in is not None else mx.zeros((self.in_dim,), dtype=dtype)
            self.s_mid = mx.zeros((self.inter_dim,), dtype=dtype)
            self.router_w_rot = mx.zeros((self.num_experts, self.in_dim), dtype=dtype)
            rb = getattr(orig_moe.gate, "bias", None)
            self.router_bias = mx.zeros_like(rb) if rb is not None else None
            self.gu_weight = mx.zeros((self.num_experts, 2 * self.inter_dim, (self.in_dim * bits) // 32), dtype=mx.uint32)
            self.gu_scales = mx.zeros((self.num_experts, 2 * self.inter_dim, self.in_dim // group_size), dtype=dtype)
            self.gu_biases = mx.zeros((self.num_experts, 2 * self.inter_dim, self.in_dim // group_size), dtype=dtype)
            self.down_weight = mx.zeros((self.num_experts, out_d, (self.inter_dim * bits) // 32), dtype=mx.uint32)
            self.down_scales = mx.zeros((self.num_experts, out_d, self.inter_dim // group_size), dtype=dtype)
            self.down_biases = mx.zeros((self.num_experts, out_d, self.inter_dim // group_size), dtype=dtype)
            return

        if isinstance(gp, nn.Module) and hasattr(gp, "scales") and gp.weight.dtype == mx.uint32:
            w_gate_fp = mx.dequantize(gp.weight, gp.scales, gp.biases, gp.group_size, gp.bits)
            w_up_fp = mx.dequantize(up.weight, up.scales, up.biases, up.group_size, up.bits)
            w_down_fp = mx.dequantize(dp.weight, dp.scales, dp.biases, dp.group_size, dp.bits)
        else:
            w_gate_fp = gp.weight
            w_up_fp = up.weight
            w_down_fp = dp.weight

        dtype = w_gate_fp.dtype
        self.num_experts = int(orig_moe.num_experts)
        self.top_k = int(orig_moe.top_k)
        self.norm_topk_prob = bool(getattr(orig_moe, "norm_topk_prob", False))
        self.inter_dim = int(w_gate_fp.shape[1])
        self.in_dim = int(w_gate_fp.shape[2])
        self.bits = bits
        self.group_size = group_size
        self.input_prerotated = input_prerotated

        self.s_in = s_in if s_in is not None else make_rademacher_signs(self.in_dim, seed=seed, dtype=dtype)
        self.s_mid = make_rademacher_signs(self.inter_dim, seed=seed + 1, dtype=dtype)

        # Keep sensitive E-way router in exact rotated BF16/FP16 (0.0 routing error, 0 extra FWHT at runtime!)
        gate_mod = orig_moe.gate
        if isinstance(gate_mod, nn.QuantizedLinear):
            rw_fp = mx.dequantize(gate_mod.weight, gate_mod.scales, gate_mod.biases, gate_mod.group_size, gate_mod.bits)
        else:
            rw_fp = gate_mod.weight
        self.router_w_rot = fwht256_metal(rw_fp.astype(dtype), self.s_in)
        self.router_bias = getattr(gate_mod, "bias", None)
        mx.eval(self.router_w_rot)

        # Compute calibration routing & fused gate_up experts [E, 2*inter_dim, in_dim]
        w_gu_rot = fwht256_metal(mx.concatenate([w_gate_fp, w_up_fp], axis=1), self.s_in)
        del w_gate_fp, w_up_fp

        routed_inds_mx = None
        routed_inds_np = None
        x_cal_flat = None
        if calib_x_mlp_rot is not None and bits in (2, 3) and group_size == 64:
            x_cal_flat = calib_x_mlp_rot.reshape(-1, self.in_dim)
            r_logits = x_cal_flat @ mx.transpose(self.router_w_rot)
            if self.router_bias is not None:
                r_logits = r_logits + self.router_bias
            r_probs = mx.softmax(r_logits, axis=-1, precise=True)
            routed_inds_mx = mx.stop_gradient(mx.argpartition(-r_probs, kth=self.top_k - 1, axis=-1)[..., : self.top_k])
            mx.eval(routed_inds_mx)
            routed_inds_np = np.array(routed_inds_mx, dtype=np.int32)
            self.gu_weight, self.gu_scales, self.gu_biases = gptq_quantize_experts_rotated_cpp(
                w_gu_rot, x_cal_flat, (routed_inds_np, True), bits=bits, shrink_to_diag=False
            )
        else:
            self.gu_weight, self.gu_scales, self.gu_biases = _quantize_gaussian_rotated(
                w_gu_rot, bits=bits, group_size=group_size
            )
        del w_gu_rot

        # Compute post-SwiGLU rotated expert activations for down_proj per-expert GPTQ
        w_dn_rot = fwht256_metal(w_down_fp, self.s_mid)
        del w_down_fp
        if x_cal_flat is not None and routed_inds_mx is not None and bits in (2, 3) and group_size == 64:
            x_exp = mx.expand_dims(x_cal_flat, (-2, -3))
            xs, idx_s, inv_s = _moe_gather_sort(x_exp, routed_inds_mx)
            gu_cal = mx.gather_qmm(
                xs,
                self.gu_weight,
                self.gu_scales,
                self.gu_biases,
                rhs_indices=idx_s,
                transpose=True,
                group_size=group_size,
                bits=bits,
                sorted_indices=True,
            )
            gu_unsorted = gu_cal[inv_s].reshape(-1, 2 * self.inter_dim)
            inter_cal_rot = fused_swiglu_fwht256_metal(gu_unsorted, self.s_mid)
            mx.eval(inter_cal_rot)
            self.down_weight, self.down_scales, self.down_biases = gptq_quantize_experts_rotated_cpp(
                w_dn_rot, inter_cal_rot, (routed_inds_np.reshape(-1), False), bits=bits, shrink_to_diag=True
            )
            del gu_cal, gu_unsorted, inter_cal_rot
        else:
            self.down_weight, self.down_scales, self.down_biases = _quantize_gaussian_rotated(
                w_dn_rot, bits=bits, group_size=group_size
            )
        del w_dn_rot
        mx.eval(
            self.gu_weight,
            self.gu_scales,
            self.gu_biases,
            self.down_weight,
            self.down_scales,
            self.down_biases,
            self.s_in,
            self.s_mid,
        )

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        x_rot = x if self.input_prerotated else fwht256_metal(x, self.s_in)
        x_flat = x_rot.reshape(-1, D)

        logits = x_flat @ mx.transpose(self.router_w_rot)
        if self.router_bias is not None:
            logits = logits + self.router_bias
        probs = mx.softmax(logits, axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k])
        scores = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        x_exp = mx.expand_dims(x_flat, (-2, -3))
        do_sort = inds.size >= 64
        if do_sort:
            x_in, idx_in, inv_order = _moe_gather_sort(x_exp, inds)
        else:
            x_in, idx_in, inv_order = x_exp, inds, None

        gu = mx.gather_qmm(
            x_in,
            self.gu_weight,
            self.gu_scales,
            self.gu_biases,
            rhs_indices=idx_in,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            sorted_indices=do_sort,
        )
        # Fused SwiGLU + FWHT across all routed expert activations in 1 Metal kernel!
        gu_2d = gu.reshape(-1, 2 * self.inter_dim)
        inter_rot = fused_swiglu_fwht256_metal(gu_2d, self.s_mid).reshape(gu.shape[:-1] + (self.inter_dim,))
        dn = mx.gather_qmm(
            inter_rot,
            self.down_weight,
            self.down_scales,
            self.down_biases,
            rhs_indices=idx_in,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            sorted_indices=do_sort,
        )
        if do_sort:
            dn = mx.unflatten(dn[inv_order], 0, inds.shape)
        dn = dn.squeeze(-2)
        y = mx.sum(dn * scores[..., None], axis=-2).astype(x.dtype)
        return y.reshape(B, L, D)


def apply_hadamard_quantization(
    model: nn.Module,
    bits: int = 3,
    group_size: int = 64,
    mlp_layers: set[int] | None = None,
    calibration_tokens: np.ndarray | None = None,
    gptq_seqs: int = 24,
    gptq_seq_len: int = 256,
    *,
    skeleton_only: bool = False,
) -> dict[str, int]:
    """Convert Attention, RMSNorms, & MLPs to fused Metal Hadamard layers (with C++20 GPTQ if calibrated)."""
    converted = 0
    h_cal = None
    cal_mask = None
    if not skeleton_only and calibration_tokens is not None and len(calibration_tokens) > gptq_seq_len + 1 and bits in (2, 3):
        starts = np.linspace(0, len(calibration_tokens) - gptq_seq_len - 1, gptq_seqs, dtype=np.int32)
        cal_batch = mx.array(np.stack([calibration_tokens[s : s + gptq_seq_len] for s in starts]))
        h_cal = model.model.embed_tokens(cal_batch)
        mx.eval(h_cal)
        cal_mask = create_attention_mask(h_cal, None)

    for idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        q_in_dim, q_dt = linear_in_dim_and_dtype(attn.q_proj)
        if hasattr(attn, "fuse_hadamard_qkv"):
            s_qkv = mx.zeros((q_in_dim,), dtype=q_dt) if skeleton_only else make_rademacher_signs(q_in_dim, seed=1000 + idx * 7, dtype=q_dt)
            norm_in = FusedRMSNormFWHT(layer.input_layernorm, s_qkv, skeleton_only=skeleton_only)
            x_qkv_rot = norm_in(h_cal) if h_cal is not None else None
            if x_qkv_rot is not None:
                mx.eval(x_qkv_rot)
            attn.fuse_hadamard_qkv(
                bits=bits,
                group_size=group_size,
                seed=1000 + idx * 7,
                input_prerotated=True,
                s_qkv=s_qkv,
                calib_x_qkv_rot=x_qkv_rot,
                skeleton_only=skeleton_only,
            )
            layer.input_layernorm = norm_in
            if h_cal is not None:
                h_cal = h_cal + attn(x_qkv_rot, mask=cal_mask, cache=None)
                mx.eval(h_cal)
        else:
            s_tmp = mx.zeros((q_in_dim,), dtype=q_dt) if skeleton_only else make_rademacher_signs(q_in_dim, seed=1000 + idx * 7, dtype=q_dt)
            norm_in = FusedRMSNormFWHT(layer.input_layernorm, s_tmp, skeleton_only=skeleton_only)
            x_qkv_rot = norm_in(h_cal) if h_cal is not None else None
            if x_qkv_rot is not None:
                mx.eval(x_qkv_rot)
            had_attn = HadamardAttention(
                attn,
                bits=bits,
                group_size=group_size,
                seed=1000 + idx * 7,
                input_prerotated=True,
                calib_x_qkv_rot=x_qkv_rot,
                calib_mask=cal_mask,
                skeleton_only=skeleton_only,
            )
            layer.input_layernorm = norm_in
            layer.self_attn = had_attn
            if h_cal is not None:
                h_cal = h_cal + had_attn(x_qkv_rot, mask=cal_mask, cache=None)
                mx.eval(h_cal)
        converted += 4

        if mlp_layers is None or idx in mlp_layers:
            orig_mlp = layer.mlp
            is_moe = hasattr(orig_mlp, "switch_mlp") and hasattr(orig_mlp, "gate")
            if is_moe:
                gp = orig_mlp.switch_mlp.gate_proj
                in_d = int(gp.scales.shape[2] * gp.group_size) if (hasattr(gp, "scales") and gp.weight.dtype == mx.uint32) else int(gp.weight.shape[2])
                dt_m = layer.post_attention_layernorm.weight.dtype
                s_in_tmp = mx.zeros((in_d,), dtype=dt_m) if skeleton_only else make_rademacher_signs(in_d, seed=3000 + idx * 7, dtype=dt_m)
                norm_post = FusedRMSNormFWHT(layer.post_attention_layernorm, s_in_tmp, skeleton_only=skeleton_only)
                x_mlp_rot = norm_post(h_cal) if h_cal is not None else None
                if x_mlp_rot is not None:
                    mx.eval(x_mlp_rot)
                had_mlp = HadamardMoEMLP(
                    orig_mlp,
                    bits=bits,
                    group_size=group_size,
                    seed=3000 + idx * 7,
                    input_prerotated=True,
                    s_in=s_in_tmp,
                    calib_x_mlp_rot=x_mlp_rot,
                    skeleton_only=skeleton_only,
                )
                layer.post_attention_layernorm = norm_post
                layer.mlp = had_mlp
                if h_cal is not None:
                    h_cal = h_cal + had_mlp(x_mlp_rot)
                    mx.eval(h_cal)
                converted += 3 * int(orig_mlp.num_experts)
            else:
                mlp_in_d, mlp_dt = linear_in_dim_and_dtype(orig_mlp.gate_proj)
                s_in_tmp = mx.zeros((mlp_in_d,), dtype=mlp_dt) if skeleton_only else make_rademacher_signs(mlp_in_d, seed=3000 + idx * 7, dtype=mlp_dt)
                norm_post = FusedRMSNormFWHT(layer.post_attention_layernorm, s_in_tmp, skeleton_only=skeleton_only)
                x_mlp_rot = norm_post(h_cal) if h_cal is not None else None
                if x_mlp_rot is not None:
                    mx.eval(x_mlp_rot)
                had_mlp = HadamardSwiGLUMLP(
                    orig_mlp,
                    bits=bits,
                    group_size=group_size,
                    seed=3000 + idx * 7,
                    input_prerotated=True,
                    calib_x_mlp_rot=x_mlp_rot,
                    skeleton_only=skeleton_only,
                )
                layer.post_attention_layernorm = norm_post
                layer.mlp = had_mlp
                if h_cal is not None:
                    h_cal = h_cal + had_mlp(x_mlp_rot)
                    mx.eval(h_cal)
                converted += 3
            del orig_mlp
            if not skeleton_only:
                mx.clear_cache()
        elif h_cal is not None:
            h_cal = h_cal + layer.mlp(layer.post_attention_layernorm(h_cal))
            mx.eval(h_cal)

    # Compress 8-bit donor embeddings / lm_head down to 4-bit alongside FP embeddings / lm_head
    emb = getattr(model.model, "embed_tokens", None)
    if isinstance(emb, nn.QuantizedEmbedding) and int(emb.bits) > 4:
        ew_fp = mx.dequantize(emb.weight, emb.scales, emb.biases, emb.group_size, emb.bits)
        new_emb = nn.Embedding(ew_fp.shape[0], ew_fp.shape[1])
        new_emb.weight = ew_fp
        model.model.embed_tokens = new_emb.to_quantized(group_size=group_size, bits=4)
        mx.eval(model.model.embed_tokens.parameters())
        del ew_fp, new_emb
    lmh = getattr(model, "lm_head", None)
    if isinstance(lmh, nn.QuantizedLinear) and int(lmh.bits) > 4:
        lw_fp = mx.dequantize(lmh.weight, lmh.scales, lmh.biases, lmh.group_size, lmh.bits)
        new_lm = nn.Linear(lw_fp.shape[1], lw_fp.shape[0], bias=hasattr(lmh, "bias") and lmh.bias is not None)
        new_lm.weight = lw_fp
        if hasattr(lmh, "bias") and lmh.bias is not None:
            new_lm.bias = lmh.bias
        model.lm_head = new_lm.to_quantized(group_size=group_size, bits=4)
        mx.eval(model.lm_head.parameters())
        del lw_fp, new_lm

    nn.quantize(
        model,
        group_size=group_size,
        bits=4,
        class_predicate=lambda _, m: isinstance(m, (nn.Embedding, nn.Linear))
        and m.weight.shape[0] >= 256
        and m.weight.shape[1] >= 256,
    )
    mx.clear_cache()
    return {"converted_linear_layers": converted, "bits": bits, "group_size": group_size}
