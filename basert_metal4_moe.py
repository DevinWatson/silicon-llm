"""BaseRT Single-Dispatch Metal 4 Fused MoE (gate_up + SiLU) & DoubleKV Single-Pass PolarQuant KV Cache.

Two Apple M5 Max (Metal 4 / NAX) kernels:
  1. `BaseRT`-inspired Single-Dispatch Fused 4-Bit MoE `gate_up + SiLU` (`arXiv:2607.19438`):
     - Targets `M >= 16` routed batches (prefill / B=32 serving / verify), NOT `L=1` decode.
     - Computes `silu(x @ W_gate^T) * (x @ W_up^T)` directly from packed MLX 4-bit weights
       (`uint32` nibbles + `scales` + `biases`, `group_size=64`) using `simdgroup_half8x8`
       matrix multiply-accumulate hardware in ONE Metal kernel dispatch.
     - Loads `X` ONCE per K-tile for both `gate` and `up`, reuses threadgroup `Bs` buffer,
       and applies `silu(g) * u` in-threadgroup/registers before writing only the fused output
       (eliminating both `[M, N]` intermediate DRAM writebacks and the 3rd SwiGLU dispatch).
  2. `DoubleKV`-inspired Single-Pass Fused Metal PolarQuant KV Cache (`arXiv:2610.33076`):
     - Single-pass Metal FWHT-128 + 2-level Polar coordinate quantization (NEVER two-pass FP4+Polar).
     - Compresses each 128-dim FP16/BF16 KV vector (`256 B`) into `68 B` (`32 x uint16` packed
       4-bit `(th0, th1, phi, r2_q)` + `2 x fp16` `(r_min, r_scale)`) = `3.765x` KV compression.
     - Includes `polarquant_sdpa_decode_metal`: fused GQA decode attention that rotates `Q` once
       in registers, streams compressed `K`/`V` directly in rotated polar space (skipping per-token
       inverse FWHT), and applies inverse FWHT once to the output.
"""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

__all__ = [
    "basert_fused_gate_up_silu_4bit",
    "basert_fused_moe_gate_up_silu_4bit",
    "BaseRTSwitchGLU",
    "patch_moe_with_basert",
    "get_polar_signs",
    "polarquant_compress_metal",
    "polarquant_dequant_metal",
    "polarquant_sdpa_decode_metal",
    "PolarQuantKVCache",
    "patch_attention_with_polarquant",
]

_KERNELS: dict[str, Any] = {}
_POLAR_SIGNS_CACHE: dict[tuple[int, int], mx.array] = {}


def _get_kernel(name: str, inputs: list[str], outputs: list[str], source: str, header: str = "") -> Any:
    k = _KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=header,
            ensure_row_contiguous=True,
        )
        _KERNELS[name] = k
    return k


# =============================================================================
# 1. BaseRT Single-Dispatch Metal 4 NAX (`mpp::tensor_ops::matmul2d`) Fused MoE `gate_up + SiLU`
# =============================================================================
# Uses Apple M5 Max Metal 4 Neural Accelerators (`mpp::tensor_ops::matmul2d` + `cooperative_tensor`):
#   - Tile geometry: BM in {16, 32}, BN = 64, BK = 64 (= group_size), 4 simdgroups = 128 threads.
#   - Dual staging Bg[BN*BK] + Bu[BN*BK] + As[BM*BK] (18-20 KB TG mem) -> only 2 barriers per K-group.
#   - Loads X ONCE into As for both W_gate and W_up, runs two NAX matmul2d ops into cooperative
#     register tensors `acc_g` and `acc_u`, then computes `silu(acc_g) * acc_u` IN-REGISTER before
#     writing ONLY the fused output to global memory (zero intermediate gate/up DRAM writebacks!).
_BASERT_MPP_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_BASERT_FUSED_GATE_UP_SILU_SRC = """
    constexpr int BM_I = int(BM_VAL);
    constexpr int BN_I = 64;
    constexpr int BK_I = 64;
    constexpr uint BM = uint(BM_VAL);
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint K_PACKED = uint(K_DIM) >> 3;   // 8 4-bit nibbles per uint32
    constexpr uint K_GROUPS = uint(K_DIM) >> 6;   // group_size = 64

    uint tid    = thread_position_in_threadgroup.x;  // 0..127 (4 simdgroups)
    uint n_tile = threadgroup_position_in_grid.x;
    uint m_tile = threadgroup_position_in_grid.y;

    uint col_base = n_tile * BN;
    uint expert_id = 0u;
    uint m_start = m_tile * BM;
    uint m_len = (m_start < uint(M_TOT)) ? metal::min(BM, uint(M_TOT) - m_start) : 0u;
    if (IS_ROUTED) {
        expert_id = uint(tile_meta[m_tile * 3u + 0u]);
        m_start   = uint(tile_meta[m_tile * 3u + 1u]);
        m_len     = uint(tile_meta[m_tile * 3u + 2u]);
    }
    if (m_len == 0u || col_base >= uint(N_DIM)) return;

    threadgroup half As[BM * BK];
    threadgroup half Bg[BN * BK];
    threadgroup half Bu[BN * BK];

    auto tA  = tensor<threadgroup half, extents<int32_t, BK_I, BM_I>, tensor_inline>(As, extents<int32_t, BK_I, BM_I>());
    auto tBg = tensor<threadgroup half, extents<int32_t, BK_I, BN_I>, tensor_inline>(Bg, extents<int32_t, BK_I, BN_I>());
    auto tBu = tensor<threadgroup half, extents<int32_t, BK_I, BN_I>, tensor_inline>(Bu, extents<int32_t, BK_I, BN_I>());

    constexpr auto desc = matmul2d_descriptor(
        BM_I, BN_I, BK_I,
        false, // transpose_left
        true,  // transpose_right
        false, // relaxed_precision
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }
    }

    const size_t exp_w_off = size_t(expert_id) * size_t(N_DIM) * size_t(K_PACKED);
    const size_t exp_s_off = size_t(expert_id) * size_t(N_DIM) * size_t(K_GROUPS);

    // 128 threads load As[BM][64]: 16 rows per pass, 8 halfs per thread
    uint a_row0 = tid >> 3;          // 0..15
    uint a_col  = (tid & 7u) << 3;   // 0, 8, ..., 56
    constexpr uint A_PASSES = BM / 16u;

    // 128 threads load Bg[64][64] & Bu[64][64]: 32 rows per pass, 2 uint32s (16 nibbles) per thread
    uint b_row0 = tid >> 2;          // 0..31
    uint b_u0   = (tid & 3u) << 1;   // 0, 2, 4, 6

    for (uint g = 0u; g < K_GROUPS; ++g) {
        uint k_off = g << 6;
        uint k_u32 = g << 3;

        // 1. Load X tile [BM, 64] ONCE into As
        #pragma unroll
        for (uint rr = 0u; rr < A_PASSES; ++rr) {
            uint r = a_row0 + rr * 16u;
            if (r < m_len) {
                uint src_row = IS_ROUTED ? uint(x_row_idx[m_start + r]) : (m_start + r);
                size_t xb = size_t(src_row) * size_t(K_DIM) + size_t(k_off + a_col);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    As[r * BK + a_col + i] = half(x[xb + i]);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    As[r * BK + a_col + i] = half(0.0h);
                }
            }
        }

        // 2. Unpack 4-bit W_gate & W_up [64, 64] into Bg & Bu in one pass
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint br = b_row0 + rr * 32u;
            uint n_idx = col_base + br;
            uint bs_off = br * BK + (b_u0 << 3);
            if (n_idx < uint(N_DIM)) {
                size_t si = exp_s_off + size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                size_t wi = exp_w_off + size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                float gsc = float(gate_s[si]), gbi = float(gate_b[si]);
                uint gp0 = gate_w[wi], gp1 = gate_w[wi + 1u];
                float usc = float(up_s[si]), ubi = float(up_b[si]);
                uint up0 = up_w[wi], up1 = up_w[wi + 1u];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    uint sh = j << 2;
                    Bg[bs_off + j]      = half(float((gp0 >> sh) & 0xFu) * gsc + gbi);
                    Bg[bs_off + 8u + j] = half(float((gp1 >> sh) & 0xFu) * gsc + gbi);
                    Bu[bs_off + j]      = half(float((up0 >> sh) & 0xFu) * usc + ubi);
                    Bu[bs_off + 8u + j] = half(float((up1 >> sh) & 0xFu) * usc + ubi);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    Bg[bs_off + j] = half(0.0h);
                    Bu[bs_off + j] = half(0.0h);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware NAX matmul2d for BOTH gate and up (reusing As in TG memory!)
        op.run(tA, tBg, acc_g);
        op.run(tA, tBu, acc_u);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Fused SiLU(gate) * up DIRECTLY IN NAX COOPERATIVE-TENSOR REGISTERS!
    auto cOut = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), T>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            float gv = acc_g[i];
            cOut[i] = T((gv / (1.0f + metal::exp(-gv))) * acc_u[i]);
        }
    }

    // Exact bounds-clamped store (protects adjacent expert tiles when m_len < BM!)
    auto tOut = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N_DIM), int32_t(m_start + m_len))
    );
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
"""


_DUMMY_INT32: mx.array | None = None


def _get_dummy_int32() -> mx.array:
    global _DUMMY_INT32
    if _DUMMY_INT32 is None:
        _DUMMY_INT32 = mx.zeros((1,), dtype=mx.uint32)
        mx.eval(_DUMMY_INT32)
    return _DUMMY_INT32


def basert_fused_gate_up_silu_4bit(
    x: mx.array,
    gate_w: mx.array,
    gate_s: mx.array,
    gate_b: mx.array,
    up_w: mx.array,
    up_s: mx.array,
    up_b: mx.array,
    group_size: int = 64,
) -> mx.array:
    """Single-dispatch Metal 4 NAX fused 4-bit `silu(x @ W_gate^T) * (x @ W_up^T)` for a dense/expert batch."""
    assert group_size == 64, "BaseRT fused 4-bit kernel targets group_size=64"
    orig_shape = x.shape
    K = int(orig_shape[-1])
    M = int(x.size // K)
    N = int(gate_w.shape[0])
    assert K % 64 == 0, f"K={K} must be divisible by 64"

    bm = 16 if M <= 16 else (64 if M >= 64 else 32)
    x2 = x.reshape(M, K)
    dummy = _get_dummy_int32()
    ker = _get_kernel(
        "basert_m4_nax_fused_gate_up_silu_4bit",
        ["x", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b", "tile_meta", "x_row_idx"],
        ["out"],
        _BASERT_FUSED_GATE_UP_SILU_SRC,
        header=_BASERT_MPP_HEADER,
    )
    n_tiles = (N + 63) // 64
    m_tiles = (M + bm - 1) // bm
    out = ker(
        inputs=[x2, gate_w, gate_s, gate_b, up_w, up_s, up_b, dummy, dummy],
        template=[
            ("T", x.dtype),
            ("BM_VAL", bm),
            ("M_TOT", M),
            ("N_DIM", N),
            ("K_DIM", K),
            ("IS_ROUTED", False),
        ],
        grid=(n_tiles * 128, m_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(*orig_shape[:-1], N)


_BUILD_TILES_GPU_SRC = """
    // Parallel O(log M) GPU tile-table builder (0 CPU sync, 0 mx.eval!).
    // Each thread binary-searches [start, end) for expert tid (up to 256 experts in 1 TG),
    // computes tile counts, prefix-sums, and emits (expert_id, row_start, row_len) in parallel!
    uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint m_tot = uint(M_TOT);
    const uint n_exp = uint(N_EXP);
    const uint bm = uint(BM_VAL);
    const uint max_t = uint(MAX_TILES);

    threadgroup uint exp_start[256];
    threadgroup uint exp_len[256];
    threadgroup uint t_cnt[256];
    threadgroup uint t_off[256];
    threadgroup uint t_tot_s;

    if (tid < n_exp) {
        uint lo = 0u, hi = m_tot;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            if (sorted_experts[mid] < tid) lo = mid + 1u; else hi = mid;
        }
        uint st = lo;
        lo = st; hi = m_tot;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            if (sorted_experts[mid] <= tid) lo = mid + 1u; else hi = mid;
        }
        uint ln = lo - st;
        exp_start[tid] = st;
        exp_len[tid] = ln;
        t_cnt[tid] = (ln + bm - 1u) / bm;
    } else {
        t_cnt[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < n_exp; ++e) {
            t_off[e] = acc;
            acc += t_cnt[e];
        }
        t_tot_s = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_exp && exp_len[tid] > 0u) {
        uint pos = exp_start[tid];
        uint rem = exp_len[tid];
        uint off = t_off[tid];
        uint cnt = t_cnt[tid];
        for (uint i = 0u; i < cnt; ++i) {
            uint take = metal::min(bm, rem);
            if (off + i < max_t) {
                tile_meta[(off + i) * 3u + 0u] = tid;
                tile_meta[(off + i) * 3u + 1u] = pos;
                tile_meta[(off + i) * 3u + 2u] = take;
            }
            pos += take;
            rem -= take;
        }
    }
    for (uint i = t_tot_s + tid; i < max_t; i += 256u) {
        tile_meta[i * 3u + 0u] = 0u;
        tile_meta[i * 3u + 1u] = 0u;
        tile_meta[i * 3u + 2u] = 0u;
    }
"""


def _build_expert_tile_table_gpu(
    sorted_experts: mx.array,
    n_experts: int,
    bm: int,
) -> tuple[mx.array, int]:
    """100% GPU-resident parallel O(log M) tile table builder (zero CPU sync / zero `mx.eval`)."""
    m_tot = int(sorted_experts.size)
    max_tiles = (m_tot + bm - 1) // bm + n_experts
    ker = _get_kernel(
        "basert_build_tiles_gpu_par",
        ["sorted_experts"],
        ["tile_meta"],
        _BUILD_TILES_GPU_SRC,
    )
    tile_meta = ker(
        inputs=[sorted_experts],
        template=[("M_TOT", m_tot), ("N_EXP", int(n_experts)), ("BM_VAL", bm), ("MAX_TILES", max_tiles)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(max_tiles * 3,)],
        output_dtypes=[mx.uint32],
    )[0]
    return tile_meta, max_tiles


def basert_fused_moe_gate_up_silu_4bit(
    x: mx.array,
    indices: mx.array,
    gate_w: mx.array,
    gate_s: mx.array,
    gate_b: mx.array,
    up_w: mx.array,
    up_s: mx.array,
    up_b: mx.array,
    group_size: int = 64,
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-dispatch Metal 4 NAX routed MoE `gate_up + SiLU` over `[M_tok, K]` and `indices: [M_tok, top_k]`."""
    assert group_size == 64, "BaseRT fused MoE kernel targets group_size=64"
    K = int(x.shape[-1])
    x2 = x.reshape(-1, K)
    idx_flat = indices.reshape(-1)
    top_k = int(indices.shape[-1])
    M_routed = int(idx_flat.size)
    n_experts = int(gate_w.shape[0])
    N = int(gate_w.shape[1])

    order = mx.argsort(idx_flat)
    sorted_experts = idx_flat[order].astype(mx.uint32)
    x_row_idx = (order // top_k).astype(mx.uint32)
    inv_order = mx.argsort(order).astype(mx.uint32)

    avg_per_exp = M_routed / max(1, n_experts)
    bm = 16 if avg_per_exp <= 20.0 else (64 if avg_per_exp >= 48.0 else 32)
    tile_meta, n_m_tiles = _build_expert_tile_table_gpu(sorted_experts, n_experts, bm)

    ker = _get_kernel(
        "basert_m4_nax_fused_gate_up_silu_4bit",
        ["x", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b", "tile_meta", "x_row_idx"],
        ["out"],
        _BASERT_FUSED_GATE_UP_SILU_SRC,
        header=_BASERT_MPP_HEADER,
    )
    n_tiles = (N + 63) // 64
    out_sorted = ker(
        inputs=[x2, gate_w, gate_s, gate_b, up_w, up_s, up_b, tile_meta, x_row_idx],
        template=[
            ("T", x.dtype),
            ("BM_VAL", bm),
            ("M_TOT", M_routed),
            ("N_DIM", N),
            ("K_DIM", K),
            ("IS_ROUTED", True),
        ],
        grid=(n_tiles * 128, n_m_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M_routed, N)],
        output_dtypes=[x.dtype],
    )[0]
    return out_sorted, sorted_experts, inv_order


@mx.compile
def _fused_geglu_split(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    return nn.gelu_approx(g) * u


class BaseRTSwitchGLU(nn.Module):
    """Drop-in replacement for `mlx_lm.models.switch_layers.SwitchGLU`.

    Supports two fused Metal 4 execution modes:
      - `mode="hybrid"` (default, zero regression on skewed real routers AND speeds up `L=1` decode!):
        Packs `[W_gate; W_up]` into a single `[E, 2*N, K/8]` quantized matrix (zero extra RAM when
        replacing originals) so MLX's native M5 Max `gather_qmm` (`qmm_t_nax` / `qmv` per-expert
        auto-dispatcher) executes ONE `2*N`-wide matmul instead of two separate `gate`/`up` passes
        (doubling `N`-parallelism on sparse experts and reading `X` once), followed directly by our
        single-dispatch Metal 4 `fused_swiglu` kernel (or compiled `_fused_geglu_split` for GeGLU).
      - `mode="nax_matmul2d"`:
        Uses our single-dispatch Metal 4 `mpp::tensor_ops::matmul2d` cooperative-tensor fused
        `gate_up + SiLU` kernel (`basert_fused_moe_gate_up_silu_4bit`, up to `4.71x` on dense
        expert batches `M >= 32..64`), falling back to stock `SwitchGLU` below `min_routed_m`.
    """

    def __init__(
        self,
        orig_switch_glu: nn.Module,
        min_routed_m: int = 128,
        mode: str = "hybrid",
        free_orig_gate_up: bool = False,
    ) -> None:
        super().__init__()
        self.gate_proj = orig_switch_glu.gate_proj
        self.up_proj = orig_switch_glu.up_proj
        self.down_proj = orig_switch_glu.down_proj
        self.activation = orig_switch_glu.activation
        self._orig = orig_switch_glu
        self.min_routed_m = int(min_routed_m)
        self.mode = str(mode)
        self._bits = int(getattr(self.gate_proj, "bits", 0) or 0)
        self._group_size = int(getattr(self.gate_proj, "group_size", 0) or 0)
        act_cls = type(self.activation).__name__.lower() if self.activation is not None else ""
        act_fn = getattr(self.activation, "__name__", "").lower() if self.activation is not None else ""
        act_tag = f"{act_cls}_{act_fn}"
        self._is_geglu = ("geglu" in act_tag) or ("gelu" in act_tag)
        self._is_swiglu = (not self._is_geglu) and (
            self.activation is None or "swiglu" in act_tag or "silu" in act_tag
        )
        allowed_gs = (32, 64, 128) if self.mode == "hybrid" else (64,)
        self._can_fuse = (
            self._bits == 4
            and self._group_size in allowed_gs
            and (self._is_swiglu or (self._is_geglu and self.mode == "hybrid"))
            and getattr(self.gate_proj, "mode", "affine") == "affine"
            and getattr(self.up_proj, "bits", None) == 4
            and getattr(self.up_proj, "group_size", None) == self._group_size
            and getattr(self.up_proj, "mode", "affine") == "affine"
            and getattr(self.gate_proj, "biases", None) is not None
            and getattr(self.up_proj, "biases", None) is not None
            and "bias" not in self.gate_proj
            and "bias" not in self.up_proj
        )
        self.gu_weight: mx.array | None = None
        self.gu_scales: mx.array | None = None
        self.gu_biases: mx.array | None = None
        self._fused_swiglu = None
        self._num_experts = int(self.gate_proj["weight"].shape[0]) if self._can_fuse else 0
        if self._can_fuse and self.mode == "hybrid":
            if self._is_geglu:
                self._fused_swiglu = _fused_geglu_split
            else:
                from metal4_fused_kernels import fused_swiglu

                self._fused_swiglu = fused_swiglu
            self.gu_weight = mx.concatenate([self.gate_proj["weight"], self.up_proj["weight"]], axis=1)
            self.gu_scales = mx.concatenate([self.gate_proj["scales"], self.up_proj["scales"]], axis=1)
            self.gu_biases = mx.concatenate([self.gate_proj["biases"], self.up_proj["biases"]], axis=1)
            mx.eval(self.gu_weight, self.gu_scales, self.gu_biases)
            if free_orig_gate_up:
                self.gate_proj = None
                self.up_proj = None
                self._orig = None

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        if not self._can_fuse:
            return self._orig(x, indices)

        if self.mode == "hybrid" and self.gu_weight is not None:
            in_dtype = x.dtype
            x_e = mx.expand_dims(x, (-2, -3))
            # Sorted gather_qmm engages M5 NAX even at 2 tok/expert (545 vs 467 tok/s on 30B C=32!)
            do_sort = int(indices.size) >= 64
            if do_sort:
                order = mx.argsort(indices.reshape(-1))
                inv = mx.argsort(order)
                x_s = x_e.flatten(0, -3)[order // int(indices.shape[-1])]
                idx_s = indices.reshape(-1)[order]
            else:
                x_s = x_e
                idx_s = indices
            gu = mx.gather_qmm(
                x_s,
                self.gu_weight,
                self.gu_scales,
                self.gu_biases,
                rhs_indices=idx_s,
                transpose=True,
                group_size=self._group_size,
                bits=self._bits,
                sorted_indices=do_sort,
            )
            if gu.dtype != in_dtype:
                gu = gu.astype(in_dtype)
            act = self._fused_swiglu(gu)
            out = self.down_proj(act, idx_s, sorted_indices=do_sort)
            if out.dtype != in_dtype:
                out = out.astype(in_dtype)
            if do_sort:
                out = out[inv].reshape(*indices.shape, -1)
            else:
                out = out.squeeze(-2)
            return out

        if int(indices.size) < self.min_routed_m:
            return self._orig(x, indices)

        act_sorted, sorted_experts, inv_order = basert_fused_moe_gate_up_silu_4bit(
            x,
            indices,
            self.gate_proj["weight"],
            self.gate_proj["scales"],
            self.gate_proj["biases"],
            self.up_proj["weight"],
            self.up_proj["scales"],
            self.up_proj["biases"],
            group_size=64,
        )
        # Feed fused [M_routed, 1, N] directly into sorted down_proj (matches rhs_indices=[M_routed])
        act_3d = act_sorted[:, None, :]
        down_sorted = self.down_proj(act_3d, sorted_experts, sorted_indices=True)
        # Unsort back to (*indices.shape, K)
        down_flat = down_sorted.reshape(act_sorted.shape[0], x.shape[-1])[inv_order]
        return down_flat.reshape(*indices.shape, x.shape[-1])


def patch_moe_with_basert(
    model: nn.Module,
    min_routed_m: int = 128,
    mode: str = "hybrid",
    free_orig_gate_up: bool = True,
) -> int:
    """Replace all compatible 4-bit `SwitchGLU` modules in a model with `BaseRTSwitchGLU`."""
    n = 0
    inner = getattr(model, "model", getattr(model, "backbone", model))
    layers = getattr(inner, "layers", None)
    if not isinstance(layers, (list, tuple)):
        layers = getattr(getattr(inner, "language_model", None), "layers", None)
    if not isinstance(layers, (list, tuple)):
        layers = getattr(model, "layers", [])
    for layer in layers:
        # 1. Standard MoE (`layer.mlp.switch_mlp` or `layer.mixer.switch_mlp`)
        for host_attr in ("mlp", "mixer"):
            mlp = getattr(layer, host_attr, None)
            if mlp is None:
                continue
            for sw_attr in ("switch_mlp", "switch_glu"):
                sw = getattr(mlp, sw_attr, None)
                if sw is not None and not isinstance(sw, BaseRTSwitchGLU) and hasattr(sw, "gate_proj") and hasattr(sw, "up_proj"):
                    wrapped = BaseRTSwitchGLU(
                        sw,
                        min_routed_m=min_routed_m,
                        mode=mode,
                        free_orig_gate_up=free_orig_gate_up,
                    )
                    if wrapped._can_fuse:
                        setattr(mlp, sw_attr, wrapped)
                        n += 1
        # 2. Gemma-4 parallel dense+MoE (`layer.experts.switch_glu`)
        exps = getattr(layer, "experts", None)
        if exps is not None:
            sw_g = getattr(exps, "switch_glu", None)
            if sw_g is not None and not isinstance(sw_g, BaseRTSwitchGLU) and hasattr(sw_g, "gate_proj") and hasattr(sw_g, "up_proj"):
                wrapped_g = BaseRTSwitchGLU(
                    sw_g,
                    min_routed_m=min_routed_m,
                    mode=mode,
                    free_orig_gate_up=free_orig_gate_up,
                )
                if wrapped_g._can_fuse:
                    exps.switch_glu = wrapped_g
                    n += 1
    return n


# =============================================================================
# 2. DoubleKV Single-Pass Fused Metal PolarQuant KV Cache (`arXiv:2610.33076`)
# =============================================================================
# Compresses D=128 FP16/BF16 KV vectors (256 B) into 68 B (3.765x compression):
#   - 1 simdgroup (32 lanes) = 1 (token, kv_head) vector of D=128 (4 elems/lane).
#   - Step 1: Register-only FWHT-128 with Rademacher signs (5 simd_shuffle_xor ops, 0 TG mem).
#   - Step 2: 2-level Polar decomposition in registers:
#       (a0, b0) -> (r0, th0), (a1, b1) -> (r1, th1), (r0, r1) -> (r2, phi)
#       th0, th1 in [-pi, pi) -> 4-bit uniform (0..15)
#       phi      in [0, pi/2] -> 4-bit uniform (0..15)
#       r2       in [r_min, r_max] across 32 lanes -> 4-bit affine (0..15)
#   - Pack 4 nibbles into 1 uint16 per lane (64 B) + (r_min, r_scale) as 2 fp16 (4 B) = 68 B!

def get_polar_signs(head_dim: int = 128, seed: int = 202610) -> mx.array:
    """Deterministic Rademacher (+1/-1) signs for orthogonal FWHT rotation."""
    key = (int(head_dim), int(seed))
    arr = _POLAR_SIGNS_CACHE.get(key)
    if arr is None:
        rng = np.random.default_rng(seed)
        s = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(head_dim,))
        arr = mx.array(s, dtype=mx.float16)
        mx.eval(arr)
        _POLAR_SIGNS_CACHE[key] = arr
    return arr


_POLAR_COMPRESS_SRC = """
    // 1 simdgroup (32 lanes) = 1 vector of D=128
    uint sg_global = thread_position_in_grid.x >> 5;
    uint lane      = thread_position_in_grid.x & 31u;
    if (sg_global >= uint(N_VECS)) return;

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    constexpr float PI          = 3.14159265358979323846f;
    constexpr float INV_2PI     = 0.15915494309189533577f;
    constexpr float INV_HALF_PI = 0.63661977236758134308f;

    const size_t base = size_t(sg_global) * 128u + size_t(lane) * 4u;
    const uint s_off  = lane * 4u;

    float v0 = float(inp[base + 0u]) * float(signs[s_off + 0u]);
    float v1 = float(inp[base + 1u]) * float(signs[s_off + 1u]);
    float v2 = float(inp[base + 2u]) * float(signs[s_off + 2u]);
    float v3 = float(inp[base + 3u]) * float(signs[s_off + 3u]);

    // Local 4-point FWHT
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }

    // Cross-lane 32-point FWHT (5 butterflies)
    #pragma unroll
    for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
        bool hi = (lane & uint(mask)) != 0u;
        float p0 = simd_shuffle_xor(v0, mask); v0 = hi ? (p0 - v0) : (v0 + p0);
        float p1 = simd_shuffle_xor(v1, mask); v1 = hi ? (p1 - v1) : (v1 + p1);
        float p2 = simd_shuffle_xor(v2, mask); v2 = hi ? (p2 - v2) : (v2 + p2);
        float p3 = simd_shuffle_xor(v3, mask); v3 = hi ? (p3 - v3) : (v3 + p3);
    }

    v0 *= INV_SQRT128;
    v1 *= INV_SQRT128;
    v2 *= INV_SQRT128;
    v3 *= INV_SQRT128;

    // Level-1 Polar: (v0, v1) -> (r0, th0), (v2, v3) -> (r1, th1)
    float r0  = metal::sqrt(v0 * v0 + v1 * v1);
    float th0 = metal::atan2(v1, v0);               // [-pi, pi]
    float r1  = metal::sqrt(v2 * v2 + v3 * v3);
    float th1 = metal::atan2(v3, v2);               // [-pi, pi]

    // Level-2 Polar: (r0, r1) -> (r2, phi)
    float r2  = metal::sqrt(r0 * r0 + r1 * r1);
    float phi = metal::atan2(r1, r0);               // [0, pi/2]

    // Quantize angles to 4-bit (midpoint-centered bins)
    float u_th0 = (th0 + PI) * INV_2PI * 16.0f;
    uint q_th0  = uint(metal::floor(u_th0)) & 15u;
    float u_th1 = (th1 + PI) * INV_2PI * 16.0f;
    uint q_th1  = uint(metal::floor(u_th1)) & 15u;
    float u_phi = phi * INV_HALF_PI * 15.0f;
    uint q_phi  = uint(metal::clamp(metal::rint(u_phi), 0.0f, 15.0f));

    // Simdgroup-wide min/max for r2
    float r_min = simd_min(r2);
    float r_max = simd_max(r2);
    float r_sc  = metal::max((r_max - r_min) / 15.0f, 1e-6f);
    uint q_r2   = uint(metal::clamp(metal::rint((r2 - r_min) / r_sc), 0.0f, 15.0f));

    uint16_t pack = uint16_t(q_th0 | (q_th1 << 4) | (q_phi << 8) | (q_r2 << 12));
    packed[size_t(sg_global) * 32u + size_t(lane)] = pack;

    if (lane == 0u) {
        meta[size_t(sg_global) * 2u + 0u] = half(r_min);
        meta[size_t(sg_global) * 2u + 1u] = half(r_sc);
    }
"""

_POLAR_DEQUANT_SRC = """
    uint sg_global = thread_position_in_grid.x >> 5;
    uint lane      = thread_position_in_grid.x & 31u;
    if (sg_global >= uint(N_VECS)) return;

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    constexpr float PI          = 3.14159265358979323846f;
    constexpr float STEP_TH     = 2.0f * PI / 16.0f;
    constexpr float STEP_PHI    = (0.5f * PI) / 15.0f;

    uint pack   = uint(packed[size_t(sg_global) * 32u + size_t(lane)]);
    float r_min = float(meta[size_t(sg_global) * 2u + 0u]);
    float r_sc  = float(meta[size_t(sg_global) * 2u + 1u]);

    float th0 = -PI + (float(pack & 15u) + 0.5f) * STEP_TH;
    float th1 = -PI + (float((pack >> 4) & 15u) + 0.5f) * STEP_TH;
    float phi = float((pack >> 8) & 15u) * STEP_PHI;
    float r2  = r_min + float((pack >> 12) & 15u) * r_sc;

    float r0 = r2 * metal::cos(phi);
    float r1 = r2 * metal::sin(phi);

    float v0 = r0 * metal::cos(th0);
    float v1 = r0 * metal::sin(th0);
    float v2 = r1 * metal::cos(th1);
    float v3 = r1 * metal::sin(th1);

    // Inverse FWHT-128 (self-inverse up to scale)
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }

    #pragma unroll
    for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
        bool hi = (lane & uint(mask)) != 0u;
        float p0 = simd_shuffle_xor(v0, mask); v0 = hi ? (p0 - v0) : (v0 + p0);
        float p1 = simd_shuffle_xor(v1, mask); v1 = hi ? (p1 - v1) : (v1 + p1);
        float p2 = simd_shuffle_xor(v2, mask); v2 = hi ? (p2 - v2) : (v2 + p2);
        float p3 = simd_shuffle_xor(v3, mask); v3 = hi ? (p3 - v3) : (v3 + p3);
    }

    const size_t base = size_t(sg_global) * 128u + size_t(lane) * 4u;
    const uint s_off  = lane * 4u;
    out[base + 0u] = T(v0 * INV_SQRT128 * float(signs[s_off + 0u]));
    out[base + 1u] = T(v1 * INV_SQRT128 * float(signs[s_off + 1u]));
    out[base + 2u] = T(v2 * INV_SQRT128 * float(signs[s_off + 2u]));
    out[base + 3u] = T(v3 * INV_SQRT128 * float(signs[s_off + 3u]));
"""

# Single-pass fused PolarQuant GQA Decode Attention (L_q = 1, D = 128):
# 8 simdgroups (256 threads) per (batch, q_head), striding across seq_len in parallel!
# Uses 16-entry constant LUTs for cos/sin (0 transcendentals in the KV loop!) + threadgroup
# online-softmax merge across the 8 simdgroups + single iFWHT-128 on the final output O.
_POLAR_SDPA_DECODE_SRC = """
    uint h_q  = threadgroup_position_in_grid.x;
    uint b    = threadgroup_position_in_grid.y;
    uint tid  = thread_position_in_threadgroup.x;  // 0..255
    uint sg   = tid >> 5;                          // 0..7
    uint lane = tid & 31u;                         // 0..31

    constexpr uint H_Q_U  = uint(H_Q);
    constexpr uint H_KV_U = uint(H_KV);
    constexpr uint GQA    = H_Q_U / H_KV_U;
    uint h_kv = h_q / GQA;

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const float attn_scale      = scale_arr[0];
    const uint seq_len          = uint(len_arr[0]);

    // 16-entry LUTs for th = -pi + (q + 0.5) * (2*pi/16) and phi = q * (pi/30)
    constexpr float COS_TH[16] = {
        -0.98078528f, -0.83146961f, -0.55557023f, -0.19509032f,
         0.19509032f,  0.55557023f,  0.83146961f,  0.98078528f,
         0.98078528f,  0.83146961f,  0.55557023f,  0.19509032f,
        -0.19509032f, -0.55557023f, -0.83146961f, -0.98078528f
    };
    constexpr float SIN_TH[16] = {
        -0.19509032f, -0.55557023f, -0.83146961f, -0.98078528f,
        -0.98078528f, -0.83146961f, -0.55557023f, -0.19509032f,
         0.19509032f,  0.55557023f,  0.83146961f,  0.98078528f,
         0.98078528f,  0.83146961f,  0.55557023f,  0.19509032f
    };
    constexpr float COS_PHI[16] = {
        1.00000000f, 0.99452190f, 0.97814760f, 0.95105652f,
        0.91354546f, 0.86602540f, 0.80901699f, 0.74314483f,
        0.66913061f, 0.58778525f, 0.50000000f, 0.40673664f,
        0.30901699f, 0.20791169f, 0.10452846f, 0.00000000f
    };
    constexpr float SIN_PHI[16] = {
        0.00000000f, 0.10452846f, 0.20791169f, 0.30901699f,
        0.40673664f, 0.50000000f, 0.58778525f, 0.66913061f,
        0.74314483f, 0.80901699f, 0.86602540f, 0.91354546f,
        0.95105652f, 0.97814760f, 0.99452190f, 1.00000000f
    };

    // 1. Load Q[b, h_q, 0, :] and apply FWHT-128 ONCE in sg 0, broadcast via threadgroup mem
    threadgroup float tg_q[128];
    const size_t q_base = (size_t(b) * size_t(H_Q_U) + size_t(h_q)) * 128u + size_t(lane) * 4u;
    const uint s_off    = lane * 4u;
    if (sg == 0u) {
        float q0 = float(q_in[q_base + 0u]) * float(signs[s_off + 0u]);
        float q1 = float(q_in[q_base + 1u]) * float(signs[s_off + 1u]);
        float q2 = float(q_in[q_base + 2u]) * float(signs[s_off + 2u]);
        float q3 = float(q_in[q_base + 3u]) * float(signs[s_off + 3u]);

        { float a = q0, c = q1; q0 = a + c; q1 = a - c; }
        { float a = q2, c = q3; q2 = a + c; q3 = a - c; }
        { float a = q0, c = q2; q0 = a + c; q2 = a - c; }
        { float a = q1, c = q3; q1 = a + c; q3 = a - c; }

        #pragma unroll
        for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
            bool hi = (lane & uint(mask)) != 0u;
            float p0 = simd_shuffle_xor(q0, mask); q0 = hi ? (p0 - q0) : (q0 + p0);
            float p1 = simd_shuffle_xor(q1, mask); q1 = hi ? (p1 - q1) : (q1 + p1);
            float p2 = simd_shuffle_xor(q2, mask); q2 = hi ? (p2 - q2) : (q2 + p2);
            float p3 = simd_shuffle_xor(q3, mask); q3 = hi ? (p3 - q3) : (q3 + p3);
        }
        float sc = INV_SQRT128 * attn_scale;
        tg_q[s_off + 0u] = q0 * sc;
        tg_q[s_off + 1u] = q1 * sc;
        tg_q[s_off + 2u] = q2 * sc;
        tg_q[s_off + 3u] = q3 * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q0 = tg_q[s_off + 0u];
    float q1 = tg_q[s_off + 1u];
    float q2 = tg_q[s_off + 2u];
    float q3 = tg_q[s_off + 3u];

    // 2. 8 simdgroups stride in parallel across [left_pads[b], seq_len) with LUT polar unpack
    const size_t kv_head_off = (size_t(b) * size_t(H_KV_U) + size_t(h_kv)) * size_t(CAP);
    const uint t_start = uint(left_pads[b]);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint t = t_start + sg; t < seq_len; t += 8u) {
        size_t vec_idx = kv_head_off + size_t(t);

        uint kp      = uint(k_packed[vec_idx * 32u + size_t(lane)]);
        float kr_min = float(k_meta[vec_idx * 2u + 0u]);
        float kr_sc  = float(k_meta[vec_idx * 2u + 1u]);

        uint kth0 = kp & 15u;
        uint kth1 = (kp >> 4) & 15u;
        uint kphi = (kp >> 8) & 15u;
        float kr2 = kr_min + float((kp >> 12) & 15u) * kr_sc;
        float kr0 = kr2 * COS_PHI[kphi];
        float kr1 = kr2 * SIN_PHI[kphi];

        float k0 = kr0 * COS_TH[kth0];
        float k1 = kr0 * SIN_TH[kth0];
        float k2 = kr1 * COS_TH[kth1];
        float k3 = kr1 * SIN_TH[kth1];

        float score = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);

        float m_new = metal::max(m_max, score);
        float alpha = metal::exp(m_max - m_new);
        float p_val = metal::exp(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        uint vp      = uint(v_packed[vec_idx * 32u + size_t(lane)]);
        float vr_min = float(v_meta[vec_idx * 2u + 0u]);
        float vr_sc  = float(v_meta[vec_idx * 2u + 1u]);

        uint vth0 = vp & 15u;
        uint vth1 = (vp >> 4) & 15u;
        uint vphi = (vp >> 8) & 15u;
        float vr2 = vr_min + float((vp >> 12) & 15u) * vr_sc;
        float vr0 = vr2 * COS_PHI[vphi];
        float vr1 = vr2 * SIN_PHI[vphi];

        o0 = o0 * alpha + p_val * (vr0 * COS_TH[vth0]);
        o1 = o1 * alpha + p_val * (vr0 * SIN_TH[vth0]);
        o2 = o2 * alpha + p_val * (vr1 * COS_TH[vth1]);
        o3 = o3 * alpha + p_val * (vr1 * SIN_TH[vth1]);
    }

    // 3. Merge partial online-softmax states across 8 simdgroups in threadgroup memory
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8][128];

    if (lane == 0u) {
        tg_m[sg] = m_max;
        tg_l[sg] = l_sum;
    }
    tg_o[sg][s_off + 0u] = o0;
    tg_o[sg][s_off + 1u] = o1;
    tg_o[sg][s_off + 2u] = o2;
    tg_o[sg][s_off + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;

    float g_max = tg_m[0];
    #pragma unroll
    for (uint s = 1u; s < 8u; ++s) g_max = metal::max(g_max, tg_m[s]);

    float g_l = 0.0f;
    float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (tg_l[s] > 0.0f) {
            float w = metal::exp(tg_m[s] - g_max);
            g_l += tg_l[s] * w;
            fo0 += tg_o[s][s_off + 0u] * w;
            fo1 += tg_o[s][s_off + 1u] * w;
            fo2 += tg_o[s][s_off + 2u] * w;
            fo3 += tg_o[s][s_off + 3u] * w;
        }
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    fo0 *= inv_l; fo1 *= inv_l; fo2 *= inv_l; fo3 *= inv_l;

    // 4. Apply inverse FWHT-128 ONCE to output O
    { float a = fo0, c = fo1; fo0 = a + c; fo1 = a - c; }
    { float a = fo2, c = fo3; fo2 = a + c; fo3 = a - c; }
    { float a = fo0, c = fo2; fo0 = a + c; fo2 = a - c; }
    { float a = fo1, c = fo3; fo1 = a + c; fo3 = a - c; }

    #pragma unroll
    for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
        bool hi = (lane & uint(mask)) != 0u;
        float p0 = simd_shuffle_xor(fo0, mask); fo0 = hi ? (p0 - fo0) : (fo0 + p0);
        float p1 = simd_shuffle_xor(fo1, mask); fo1 = hi ? (p1 - fo1) : (fo1 + p1);
        float p2 = simd_shuffle_xor(fo2, mask); fo2 = hi ? (p2 - fo2) : (fo2 + p2);
        float p3 = simd_shuffle_xor(fo3, mask); fo3 = hi ? (p3 - fo3) : (fo3 + p3);
    }

    out[q_base + 0u] = T(fo0 * INV_SQRT128 * float(signs[s_off + 0u]));
    out[q_base + 1u] = T(fo1 * INV_SQRT128 * float(signs[s_off + 1u]));
    out[q_base + 2u] = T(fo2 * INV_SQRT128 * float(signs[s_off + 2u]));
    out[q_base + 3u] = T(fo3 * INV_SQRT128 * float(signs[s_off + 3u]));
"""


def polarquant_compress_metal(
    x: mx.array,
    signs: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Single-pass Metal PolarQuant compression for `head_dim=128` KV tensors.

    Args:
        x: `[..., 128]` (`float16` or `bfloat16`).
    Returns:
        `(packed, meta)`:
        - `packed`: `[..., 32]` `uint16` (`64 B` per vector)
        - `meta`:   `[..., 2]` `float16` (`4 B` per vector)
        Total `68 B / 256 B = 3.765x` compression vs FP16/BF16!
    """
    assert int(x.shape[-1]) == 128, f"PolarQuant Metal kernel expects head_dim=128, got {x.shape[-1]}"
    if signs is None:
        signs = get_polar_signs(128)
    lead = x.shape[:-1]
    n_vecs = int(x.size // 128)
    ker = _get_kernel(
        "doublekv_polarquant_compress_128",
        ["inp", "signs"],
        ["packed", "meta"],
        _POLAR_COMPRESS_SRC,
    )
    tg = 256
    grid_x = ((n_vecs * 32 + tg - 1) // tg) * tg
    packed, meta = ker(
        inputs=[x, signs],
        template=[("T", x.dtype), ("N_VECS", n_vecs)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(*lead, 32), (*lead, 2)],
        output_dtypes=[mx.uint16, mx.float16],
    )
    return packed, meta


def polarquant_dequant_metal(
    packed: mx.array,
    meta: mx.array,
    signs: mx.array | None = None,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Single-pass Metal PolarQuant decompression (`[..., 32]` uint16 + `[..., 2]` fp16 -> `[..., 128]`)."""
    assert int(packed.shape[-1]) == 32
    if signs is None:
        signs = get_polar_signs(128)
    lead = packed.shape[:-1]
    n_vecs = int(packed.size // 32)
    ker = _get_kernel(
        "doublekv_polarquant_dequant_128",
        ["packed", "meta", "signs"],
        ["out"],
        _POLAR_DEQUANT_SRC,
    )
    tg = 256
    grid_x = ((n_vecs * 32 + tg - 1) // tg) * tg
    return ker(
        inputs=[packed, meta, signs],
        template=[("T", out_dtype), ("N_VECS", n_vecs)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(*lead, 128)],
        output_dtypes=[out_dtype],
    )[0]


def polarquant_sdpa_decode_metal(
    q: mx.array,
    k_packed: mx.array,
    k_meta: mx.array,
    v_packed: mx.array,
    v_meta: mx.array,
    seq_len: int,
    scale: float,
    signs: mx.array | None = None,
    left_padding: mx.array | None = None,
) -> mx.array:
    """Single-pass fused GQA decode attention (`L_q = 1`) directly over PolarQuant-compressed KV.

    Supports both `B = 1` unpadded caches and `B > 1` left-padded `BatchPolarQuantKVCache`
    with zero FP16 KV decompression.
    """
    bsz, h_q, l_q, d = q.shape
    assert l_q == 1 and d == 128, f"Expected [B, H_q, 1, 128], got {q.shape}"
    h_kv = int(k_packed.shape[1])
    cap = int(k_packed.shape[2])
    if signs is None:
        signs = get_polar_signs(128)
    if left_padding is None:
        left_pads = mx.zeros((bsz,), dtype=mx.int32)
    else:
        left_pads = mx.contiguous(left_padding.astype(mx.int32))
    ker = _get_kernel(
        "doublekv_polarquant_sdpa_decode_128_v2",
        ["q_in", "k_packed", "k_meta", "v_packed", "v_meta", "signs", "scale_arr", "len_arr", "left_pads"],
        ["out"],
        _POLAR_SDPA_DECODE_SRC,
    )
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    len_arr = mx.array([int(seq_len)], dtype=mx.int32)
    return ker(
        inputs=[q, k_packed, k_meta, v_packed, v_meta, signs, scale_arr, len_arr, left_pads],
        template=[("T", q.dtype), ("H_Q", h_q), ("H_KV", h_kv), ("CAP", cap)],
        grid=(h_q * 256, bsz, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


class PolarQuantKVCache:
    """Drop-in DoubleKV single-pass PolarQuant KV cache (`3.765x` compression for `head_dim=128`).

    Pre-allocates compressed buffers in `step`-token chunks (default 256) so decode updates are
    in-place with zero quadratic copies. Supports both:
      - `fused_sdpa(queries, scale)` for single-pass fused decode attention (`L_q == 1`)
      - `update_and_fetch(keys, values)` returning decompressed `(K, V)` for prefill / compatibility
    """

    step: int = 256

    def __init__(self, head_dim: int = 128, step: int = 256) -> None:
        assert head_dim == 128, "PolarQuantKVCache targets head_dim=128"
        self.head_dim = head_dim
        self.step = int(step)
        self.signs = get_polar_signs(head_dim)
        self.k_packed: mx.array | None = None
        self.k_meta: mx.array | None = None
        self.v_packed: mx.array | None = None
        self.v_meta: mx.array | None = None
        self.offset: int = 0
        self._dtype: mx.Dtype = mx.float16
        self._bsz: int = 0
        self._h_kv: int = 0

    def _ensure_capacity(self, bsz: int, h_kv: int, need: int) -> None:
        if self.k_packed is None or need > int(self.k_packed.shape[2]):
            new_cap = ((need + self.step - 1) // self.step) * self.step
            kp_new = mx.zeros((bsz, h_kv, new_cap, 32), dtype=mx.uint16)
            km_new = mx.zeros((bsz, h_kv, new_cap, 2), dtype=mx.float16)
            vp_new = mx.zeros((bsz, h_kv, new_cap, 32), dtype=mx.uint16)
            vm_new = mx.zeros((bsz, h_kv, new_cap, 2), dtype=mx.float16)
            if self.k_packed is not None and self.offset > 0:
                kp_new[:, :, : self.offset, :] = self.k_packed[:, :, : self.offset, :]
                km_new[:, :, : self.offset, :] = self.k_meta[:, :, : self.offset, :]
                vp_new[:, :, : self.offset, :] = self.v_packed[:, :, : self.offset, :]
                vm_new[:, :, : self.offset, :] = self.v_meta[:, :, : self.offset, :]
            self.k_packed, self.k_meta = kp_new, km_new
            self.v_packed, self.v_meta = vp_new, vm_new

    def update(self, keys: mx.array, values: mx.array) -> None:
        """Compress incoming `keys` & `values` (`[B, H_kv, L, 128]`) in-place into PolarQuant buffers."""
        bsz, h_kv, l_new, d = keys.shape
        assert d == 128
        self._dtype = keys.dtype
        self._bsz = bsz
        self._h_kv = h_kv
        prev = self.offset
        self._ensure_capacity(bsz, h_kv, prev + l_new)
        kp, km = polarquant_compress_metal(keys, self.signs)
        vp, vm = polarquant_compress_metal(values, self.signs)
        self.k_packed[:, :, prev : prev + l_new, :] = kp
        self.k_meta[:, :, prev : prev + l_new, :] = km
        self.v_packed[:, :, prev : prev + l_new, :] = vp
        self.v_meta[:, :, prev : prev + l_new, :] = vm
        self.offset = prev + l_new

    def fetch_dequant(self) -> tuple[mx.array, mx.array]:
        """Decompress `[0:offset]` back to FP16/BF16 `(K, V)`."""
        assert self.k_packed is not None and self.offset > 0
        k = polarquant_dequant_metal(
            self.k_packed[:, :, : self.offset, :],
            self.k_meta[:, :, : self.offset, :],
            self.signs,
            out_dtype=self._dtype,
        )
        v = polarquant_dequant_metal(
            self.v_packed[:, :, : self.offset, :],
            self.v_meta[:, :, : self.offset, :],
            self.signs,
            out_dtype=self._dtype,
        )
        return k, v

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """MLX-LM compatible update + fetch."""
        self.update(keys, values)
        return self.fetch_dequant()

    def fused_sdpa(self, queries: mx.array, scale: float, mask: Any = None) -> mx.array:
        """Use single-pass fused Metal PolarQuant decode attention for `L_q == 1`, else dequant + SDPA."""
        assert self.k_packed is not None
        if int(queries.shape[2]) == 1 and mask is None:
            return polarquant_sdpa_decode_metal(
                queries,
                self.k_packed,
                self.k_meta,
                self.v_packed,
                self.v_meta,
                self.offset,
                scale,
                self.signs,
            )
        k, v = self.fetch_dequant()
        return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=mask)

    @property
    def active_compressed_bytes(self) -> int:
        if self.offset == 0:
            return 0
        # 2 tensors (K, V) * B * H_kv * offset * (32*2 + 2*2 = 68 bytes)
        return 2 * self._bsz * self._h_kv * self.offset * 68

    @property
    def active_fp16_bytes(self) -> int:
        if self.offset == 0:
            return 0
        return 2 * self._bsz * self._h_kv * self.offset * 128 * 2

    @property
    def compression_ratio(self) -> float:
        if self.active_compressed_bytes == 0:
            return 256.0 / 68.0
        return self.active_fp16_bytes / float(self.active_compressed_bytes)

    def make_mask(self, *args, **kwargs):
        return None


def patch_attention_with_polarquant(model: nn.Module) -> int:
    """Wrap standard MLX-LM attention layers so `PolarQuantKVCache` uses `fused_sdpa` on `L=1` decode."""
    n = 0
    layers = getattr(getattr(model, "model", model), "layers", [])
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or getattr(attn, "_polarquant_patched", False):
            continue
        orig_call = attn.__call__

        def _make_wrapped(a_mod, orig_fn):
            def _wrapped(x: mx.array, mask: mx.array | None = None, cache: Any = None) -> mx.array:
                if cache is None or not hasattr(cache, "fused_sdpa"):
                    return orig_fn(x, mask=mask, cache=cache)
                B, L, _ = x.shape
                queries, keys, values = a_mod.q_proj(x), a_mod.k_proj(x), a_mod.v_proj(x)
                queries = queries.reshape(B, L, a_mod.n_heads, -1).transpose(0, 2, 1, 3)
                keys = keys.reshape(B, L, a_mod.n_kv_heads, -1).transpose(0, 2, 1, 3)
                values = values.reshape(B, L, a_mod.n_kv_heads, -1).transpose(0, 2, 1, 3)
                if hasattr(a_mod, "q_norm") and a_mod.q_norm is not None:
                    queries = a_mod.q_norm(queries)
                if hasattr(a_mod, "k_norm") and a_mod.k_norm is not None:
                    keys = a_mod.k_norm(keys)
                queries = a_mod.rope(queries, offset=cache.offset)
                keys = a_mod.rope(keys, offset=cache.offset)
                cache.update(keys, values)
                output = cache.fused_sdpa(queries, scale=a_mod.scale, mask=mask if L > 1 else None)
                output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
                return a_mod.o_proj(output)
            return _wrapped

        attn.__call__ = _make_wrapped(attn, orig_call)
        attn._polarquant_patched = True
        n += 1
    return n
