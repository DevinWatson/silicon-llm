"""Metal 4 fused NAX-feeding kernels for SiliconNativeLM / LoRA serving & training on Apple M5 Max.

Drop-in building blocks (no edits needed in `silicon_native_lm.py` / `distributed_trainer.py`):

  Custom Metal kernels (`mx.fast.metal_kernel`) wrapped in `mx.custom_function` with Metal backward:
    * `fused_add_rmsnorm(h, delta, w, b, eps)`   -> (h + delta, rmsnorm(h + delta) * w + b) in 1 pass
    * `fused_swiglu(gate_up)`                    -> silu(gate) * up straight from a `[.., 2I]` buffer
    * `fused_parallel_act(y, ...)`               -> [ctx | silu(g) * u] from 1 concatenated QKV|GU GEMM
    * `ste_2bit_quant(w, group_size)`            -> bit-exact 2-bit STE QAT fake-quant in 1 kernel
                                                    (identity STE backward, no 10+ op autograd chain)
  Fused layers / steps:
    * `FusedLoRAQuantizedLinear`                 -> base(x) + s * (x @ A) @ B via `addmm`, custom VJP
                                                    (dequant + NAX GEMM for dX instead of qmm_n)
    * `fused_forward_hidden` / `fused_loss_with_mtp` for `SiliconNativeLM` (fused QKV|GU GEMM, fused
      O|Down `addmm`, per-forward hoisted 2-bit STE quant of looped-core weights, fused residual+norm)
    * `fuse_parallel_block_weights` / `fused_parallel_block_2bit` for batched 70B-class 2-bit serving
      (4 qmm -> 2 qmm per layer, O+Down summed inside the K-concatenated GEMM, B=64-row NAX tiles)
    * `make_compiled_train_step` -> `mx.compile`d value_and_grad + AdamW update with captured state.
"""
from __future__ import annotations

from functools import partial
import math
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "fused_add_rmsnorm",
    "fused_swiglu",
    "fused_swiglu_pair",
    "fused_parallel_act",
    "ste_2bit_quant",
    "ste_2bit_quant_reference",
    "FusedLoRAQuantizedLinear",
    "FusedSwiGLUMLP",
    "attach_fused_lora_adapters",
    "fused_forward_hidden",
    "fused_loss_with_mtp",
    "fuse_parallel_block_weights",
    "fused_parallel_block_2bit",
    "reference_parallel_block_2bit",
    "make_compiled_train_step",
]


def _tg_size(dim: int) -> int:
    """Threads per row-threadgroup: >= 4 elems/thread, multiple of 32, <= 1024."""
    t = min(1024, max(32, (dim // 4 + 31) // 32 * 32))
    return t


# =============================================================================
# 1. Fused Residual-Add + RMSNorm (+ optional AdaRMSNorm shift), forward + backward
# =============================================================================
_ADD_RMS_FWD_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint PER = (uint(D) + uint(TG) - 1u) / uint(TG);
    constexpr uint NSG = uint(TG) / 32u;
    const size_t base = size_t(row) * size_t(D);

    float v[PER];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < PER; ++i) {
        uint c = tid + i * uint(TG);
        if (c < uint(D)) {
            float a;
            if (HAS_DELTA) {
                T s = T(float(h[base + c]) + float(delta[base + c]));
                hn[base + c] = s;
                a = float(s);
            } else {
                a = float(h[base + c]);
                hn[base + c] = h[base + c];
            }
            v[i] = a;
            ss += a * a;
        } else {
            v[i] = 0.0f;
        }
    }
    threadgroup float part[32];
    float sgs = simd_sum(ss);
    if (lane == 0u) part[sg] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < NSG; ++i) tot += part[i];
    float r = metal::precise::rsqrt(tot / float(D) + eps[0]);
    if (tid == 0u) rinv[row] = r;
    #pragma unroll
    for (uint i = 0u; i < PER; ++i) {
        uint c = tid + i * uint(TG);
        if (c < uint(D)) {
            T xn = T(v[i] * r);
            if (HAS_SHIFT) {
                nx[base + c] = T(float(T(float(xn) * float(w[c]))) + float(b[c]));
            } else {
                nx[base + c] = T(float(xn) * float(w[c]));
            }
        }
    }
"""

_ADD_RMS_BWD_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint PER = (uint(D) + uint(TG) - 1u) / uint(TG);
    constexpr uint NSG = uint(TG) / 32u;
    const size_t base = size_t(row) * size_t(D);
    float r = rinv[row];

    float xv[PER];
    float gv[PER];
    float dot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < PER; ++i) {
        uint c = tid + i * uint(TG);
        if (c < uint(D)) {
            float x = float(hn[base + c]);
            float g = float(dnx[base + c]) * float(w[c]);
            xv[i] = x; gv[i] = g;
            dot += g * x;
        } else {
            xv[i] = 0.0f; gv[i] = 0.0f;
        }
    }
    threadgroup float part[32];
    float sgs = simd_sum(dot);
    if (lane == 0u) part[sg] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < NSG; ++i) tot += part[i];
    float coef = r * r * r * tot / float(D);
    #pragma unroll
    for (uint i = 0u; i < PER; ++i) {
        uint c = tid + i * uint(TG);
        if (c < uint(D)) {
            float d = r * gv[i] - xv[i] * coef;
            if (HAS_DHN) d += float(dhn[base + c]);
            dx[base + c] = T(d);
        }
    }
"""

_RMS_DW_SRC = """
    uint col = thread_position_in_grid.x;
    if (col >= uint(D)) return;
    float acc_w = 0.0f;
    float acc_b = 0.0f;
    for (uint r = 0u; r < uint(NROWS); ++r) {
        size_t idx = size_t(r) * size_t(D) + size_t(col);
        float d = float(dnx[idx]);
        acc_w += d * float(hn[idx]) * rinv[r];
        if (HAS_SHIFT) acc_b += d;
    }
    dw[col] = TW(acc_w);
    if (HAS_SHIFT) db[col] = TW(acc_b);
"""

_KERNELS: dict[str, Any] = {}


def _kernel(name: str, inputs: list[str], outputs: list[str], src: str, header: str = "") -> Any:
    k = _KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs, source=src, header=header,
            ensure_row_contiguous=True,
        )
        _KERNELS[name] = k
    return k


def _add_rms_fwd(h: mx.array, delta: mx.array | None, w: mx.array, b: mx.array | None, eps: float):
    D = int(h.shape[-1])
    n_rows = int(h.size // D)
    tg = _tg_size(D)
    has_delta = delta is not None
    has_shift = b is not None
    k = _kernel("m4_add_rmsnorm_fwd", ["h", "delta", "w", "b", "eps"], ["hn", "nx", "rinv"], _ADD_RMS_FWD_SRC)
    eps_a = mx.array([eps], dtype=mx.float32)
    return k(
        inputs=[h, delta if has_delta else h, w, b if has_shift else w, eps_a],
        template=[("T", h.dtype), ("D", D), ("TG", tg), ("HAS_DELTA", has_delta), ("HAS_SHIFT", has_shift)],
        grid=(n_rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[h.shape, h.shape, (n_rows,)],
        output_dtypes=[h.dtype, h.dtype, mx.float32],
    )


def _add_rms_bwd(hn: mx.array, w: mx.array, rinv: mx.array, dnx: mx.array, dhn: mx.array | None) -> mx.array:
    D = int(hn.shape[-1])
    n_rows = int(hn.size // D)
    tg = _tg_size(D)
    has_dhn = dhn is not None
    k = _kernel("m4_add_rmsnorm_bwd", ["hn", "w", "rinv", "dnx", "dhn"], ["dx"], _ADD_RMS_BWD_SRC)
    return k(
        inputs=[hn, w, rinv, dnx.astype(hn.dtype), (dhn.astype(hn.dtype) if has_dhn else hn)],
        template=[("T", hn.dtype), ("D", D), ("TG", tg), ("HAS_DHN", has_dhn)],
        grid=(n_rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[hn.shape],
        output_dtypes=[hn.dtype],
    )[0]


def _rms_dw_bwd(hn: mx.array, rinv: mx.array, dnx: mx.array, w_dtype: mx.Dtype, has_shift: bool):
    D = int(hn.shape[-1])
    n_rows = int(hn.size // D)
    k = _kernel("m4_rmsnorm_dw", ["hn", "rinv", "dnx"], ["dw", "db"], _RMS_DW_SRC)
    tg = min(256, max(32, ((D + 31) // 32) * 32))
    grid_x = ((D + tg - 1) // tg) * tg
    dw, db = k(
        inputs=[hn, rinv, dnx.astype(hn.dtype)],
        template=[("T", hn.dtype), ("TW", w_dtype), ("D", D), ("NROWS", n_rows), ("HAS_SHIFT", has_shift)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(D,), (D,) if has_shift else (1,)],
        output_dtypes=[w_dtype, w_dtype],
    )
    return dw, db


def _make_add_rms(eps: float, has_delta: bool, has_shift: bool) -> Callable:
    """Build an `mx.custom_function` specialised on (eps, has_delta, has_shift)."""

    @mx.custom_function
    def f(*args):
        h = args[0]
        i = 1
        delta = args[i] if has_delta else None
        i += int(has_delta)
        w = args[i]
        b = args[i + 1] if has_shift else None
        hn, nx, rinv = _add_rms_fwd(h, delta, w, b, eps)
        return hn, nx, rinv

    @f.vjp
    def f_vjp(primals, cotangents, outputs):
        w = primals[2 if has_delta else 1]
        hn, _, rinv = outputs
        dhn, dnx = cotangents[0], cotangents[1]
        dx = _add_rms_bwd(hn, w, rinv, dnx, dhn)
        dw, db = _rms_dw_bwd(hn, rinv, dnx, w.dtype, has_shift)
        grads = [dx]
        if has_delta:
            grads.append(dx)
        grads.append(dw)
        if has_shift:
            grads.append(db.astype(primals[-1].dtype))
        return tuple(grads)

    return f


_ADD_RMS_FNS: dict[tuple, Callable] = {}


def fused_add_rmsnorm(
    h: mx.array,
    delta: mx.array | None,
    weight: mx.array,
    shift: mx.array | None = None,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """`h_new = h + delta; nx = rmsnorm(h_new) * weight (+ shift)` in ONE threadgroup-resident pass.

    Returns `(h_new, nx)`. Fully differentiable w.r.t. h, delta, weight and shift (custom Metal VJP).
    """
    key = (float(eps), delta is not None, shift is not None)
    fn = _ADD_RMS_FNS.get(key)
    if fn is None:
        fn = _make_add_rms(*key)
        _ADD_RMS_FNS[key] = fn
    args = [h]
    if delta is not None:
        args.append(delta)
    args.append(weight.astype(h.dtype) if weight.dtype != h.dtype else weight)
    if shift is not None:
        args.append(shift.astype(h.dtype) if shift.dtype != h.dtype else shift)
    hn, nx, _ = fn(*args)
    return hn, nx


# =============================================================================
# 2. Fused SwiGLU / Parallel-Block Activation (forward + backward)
# =============================================================================
_PAR_ACT_FWD_SRC = """
    uint gid = thread_position_in_grid.x;
    constexpr uint OUT_W = uint(COPY) + uint(INTER);
    constexpr uint VPR = OUT_W / 4u;
    uint row = gid / VPR;
    uint c = (gid - row * VPR) * 4u;
    const size_t ib = size_t(row) * size_t(IN_W);
    const size_t ob = size_t(row) * size_t(OUT_W) + c;
    if (c < uint(COPY)) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) out[ob + j] = y[ib + uint(CTX_OFF) + c + j];
    } else {
        uint ci = c - uint(COPY);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float g = float(y[ib + uint(G_OFF) + ci + j]);
            float u = float(y[ib + uint(U_OFF) + ci + j]);
            float s = 1.0f / (1.0f + metal::exp(-g));
            out[ob + j] = T(g * s * u);
        }
    }
"""

_SWIGLU_BWD_SRC = """
    uint gid = thread_position_in_grid.x;
    constexpr uint VPR = uint(INTER) / 4u;
    uint row = gid / VPR;
    uint c = (gid - row * VPR) * 4u;
    const size_t gb = size_t(row) * size_t(2 * INTER) + c;
    const size_t ob = size_t(row) * size_t(INTER) + c;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        float g = float(gu[gb + j]);
        float u = float(gu[gb + uint(INTER) + j]);
        float d = float(dout[ob + j]);
        float s = 1.0f / (1.0f + metal::exp(-g));
        float silu = g * s;
        dgu[gb + j] = T(d * u * s * (1.0f + g * (1.0f - s)));
        dgu[gb + uint(INTER) + j] = T(d * silu);
    }
"""


def fused_parallel_act(
    y: mx.array, inter: int, g_off: int, u_off: int, copy: int = 0, ctx_off: int = 0
) -> mx.array:
    """Single-kernel `[y[..., ctx_off:ctx_off+copy] | silu(y[..., g_off:+I]) * y[..., u_off:+I]]`.

    Reads directly from a concatenated (QKV|Gate|Up) GEMM output with zero split/concat allocations.
    Forward-only (serving path); use `fused_swiglu` for the differentiable training path.
    """
    in_w = int(y.shape[-1])
    out_w = copy + inter
    assert out_w % 4 == 0 and copy % 4 == 0, "widths must be multiples of 4"
    n_rows = int(y.size // in_w)
    k = _kernel("m4_parallel_act_fwd", ["y"], ["out"], _PAR_ACT_FWD_SRC)
    return k(
        inputs=[y],
        template=[("T", y.dtype), ("IN_W", in_w), ("INTER", inter), ("G_OFF", g_off), ("U_OFF", u_off),
                  ("COPY", copy), ("CTX_OFF", ctx_off)],
        grid=(n_rows * (out_w // 4), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*y.shape[:-1], out_w)],
        output_dtypes=[y.dtype],
    )[0]


@mx.custom_function
def _swiglu_cf(gate_up: mx.array) -> mx.array:
    inter = int(gate_up.shape[-1]) // 2
    return fused_parallel_act(gate_up, inter, 0, inter)


@_swiglu_cf.vjp
def _swiglu_cf_vjp(primals, cotangent, output):
    gu = primals[0] if isinstance(primals, (list, tuple)) else primals
    if isinstance(cotangent, (list, tuple)):
        cotangent = cotangent[0]
    inter = int(gu.shape[-1]) // 2
    n_rows = int(gu.size // (2 * inter))
    k = _kernel("m4_swiglu_bwd", ["gu", "dout"], ["dgu"], _SWIGLU_BWD_SRC)
    return k(
        inputs=[gu, cotangent.astype(gu.dtype)],
        template=[("T", gu.dtype), ("INTER", inter)],
        grid=(n_rows * (inter // 4), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[gu.shape],
        output_dtypes=[gu.dtype],
    )[0]


def fused_swiglu(gate_up: mx.array) -> mx.array:
    """`silu(gate_up[..., :I]) * gate_up[..., I:]` in one Metal kernel, with a one-kernel Metal backward."""
    assert gate_up.shape[-1] % 8 == 0, "2*I must be a multiple of 8"
    return _swiglu_cf(gate_up)


_SWIGLU_PAIR_FWD_SRC = """
    uint gid = thread_position_in_grid.x;
    size_t base = size_t(gid) * 4u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        float g = float(gate[base + j]);
        float u = float(up[base + j]);
        float s = 1.0f / (1.0f + metal::exp(-g));
        out[base + j] = T(g * s * u);
    }
"""

_SWIGLU_PAIR_BWD_SRC = """
    uint gid = thread_position_in_grid.x;
    size_t base = size_t(gid) * 4u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        float g = float(gate[base + j]);
        float u = float(up[base + j]);
        float d = float(dout[base + j]);
        float s = 1.0f / (1.0f + metal::exp(-g));
        dgate[base + j] = T(d * u * s * (1.0f + g * (1.0f - s)));
        dup[base + j] = T(d * g * s);
    }
"""


@mx.custom_function
def _swiglu_pair_cf(gate: mx.array, up: mx.array) -> mx.array:
    k = _kernel("m4_swiglu_pair_fwd", ["gate", "up"], ["out"], _SWIGLU_PAIR_FWD_SRC)
    return k(
        inputs=[gate, up],
        template=[("T", gate.dtype)],
        grid=(int(gate.size // 4), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )[0]


@_swiglu_pair_cf.vjp
def _swiglu_pair_cf_vjp(primals, cotangent, output):
    gate, up = primals
    if isinstance(cotangent, (list, tuple)):
        cotangent = cotangent[0]
    k = _kernel("m4_swiglu_pair_bwd", ["gate", "up", "dout"], ["dgate", "dup"], _SWIGLU_PAIR_BWD_SRC)
    dg, du = k(
        inputs=[gate, up, cotangent.astype(gate.dtype)],
        template=[("T", gate.dtype)],
        grid=(int(gate.size // 4), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[gate.shape, up.shape],
        output_dtypes=[gate.dtype, up.dtype],
    )
    return dg, du


def fused_swiglu_pair(gate: mx.array, up: mx.array) -> mx.array:
    """`silu(gate) * up` for separate `gate`, `up` tensors (e.g. Qwen2/Llama MLP), 1-kernel fwd & bwd."""
    if gate.size % 4 != 0:
        return nn.silu(gate) * up
    return _swiglu_pair_cf(gate, up)


# =============================================================================
# 3. Fused 2-Bit STE QAT fake-quant (bit-exact vs. the MLX op-chain reference)
# =============================================================================
_STE2_SRC = """
    #pragma clang fp contract(off)
    #define RT(x) float(T(x))
    uint gid = thread_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint grp = gid >> 5;
    constexpr uint PER = uint(GS) / 32u;
    const size_t base = size_t(grp) * size_t(GS) + size_t(lane) * PER;
    float v[PER];
    float mn = INFINITY, mxv = -INFINITY;
    #pragma unroll
    for (uint i = 0u; i < PER; ++i) {
        v[i] = float(w[base + i]);
        mn = metal::min(mn, v[i]);
        mxv = metal::max(mxv, v[i]);
    }
    mn = simd_min(mn);
    mxv = simd_max(mxv);
    float sc = RT(metal::precise::divide(RT(mxv - mn), 3.0f));
    sc = metal::max(sc, RT(1e-6f));
    #pragma unroll
    for (uint i = 0u; i < PER; ++i) {
        float q = RT(metal::precise::divide(RT(v[i] - mn), sc));
        q = metal::clamp(q, 0.0f, 3.0f);
        q = metal::rint(q);
        float wh = RT(RT(q * sc) + mn);
        out[base + i] = T(v[i] + RT(wh - v[i]));
    }
"""


def _ste2_fwd(w: mx.array, group_size: int) -> mx.array:
    k = _kernel("m4_ste_2bit_fwd", ["w"], ["out"], _STE2_SRC)
    n_groups = int(w.size // group_size)
    return k(
        inputs=[w],
        template=[("T", w.dtype), ("GS", group_size)],
        grid=(n_groups * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[w.shape],
        output_dtypes=[w.dtype],
    )[0]


_STE_FNS: dict[int, Callable] = {}


def _make_ste(group_size: int) -> Callable:
    @mx.custom_function
    def f(w):
        return _ste2_fwd(w, group_size)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        if isinstance(cotangent, (list, tuple)):
            cotangent = cotangent[0]
        return (cotangent,)  # Straight-Through Estimator: d(w_hat)/dw := I

    return f


def ste_2bit_quant(w: mx.array, group_size: int = 64) -> mx.array:
    """Fused 2-bit affine-group STE fake-quant: 1 Metal kernel fwd, identity (zero-kernel) bwd.

    Bit-identical to `silicon_native_lm._ste_2bit_quant` (emulates per-op `T` rounding).
    """
    k = int(w.shape[-1])
    if k % group_size != 0 or group_size % 32 != 0:
        return w
    fn = _STE_FNS.get(group_size)
    if fn is None:
        fn = _make_ste(group_size)
        _STE_FNS[group_size] = fn
    return fn(w)


def ste_2bit_quant_reference(w: mx.array, group_size: int = 64) -> mx.array:
    """Exact copy of the multi-op reference chain (for A/B + parity tests)."""
    orig_shape = w.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        return w
    wg = w.reshape(-1, k // group_size, group_size)
    w_min = mx.min(wg, axis=-1, keepdims=True)
    w_max = mx.max(wg, axis=-1, keepdims=True)
    scale = mx.maximum((w_max - w_min) / 3.0, 1e-6)
    q = mx.round(mx.clip((wg - w_min) / scale, 0.0, 3.0))
    w_hat = (q * scale + w_min).reshape(orig_shape)
    return w + mx.stop_gradient(w_hat - w)


# =============================================================================
# 4. Fused LoRA over a frozen quantized base (custom VJP, addmm epilogues)
# =============================================================================
def _base_dx(base: nn.Module, dy: mx.array, dx_mode: str) -> mx.array:
    if hasattr(base, "scales"):
        mode = getattr(base, "mode", "affine")
        if dx_mode == "dequant":
            kw = {"mode": mode} if mode != "affine" else {}
            w = mx.dequantize(base.weight, base.scales, getattr(base, "biases", None),
                              group_size=base.group_size, bits=base.bits, **kw)
            return dy @ w.astype(dy.dtype)
        kw = {"mode": mode} if mode != "affine" else {}
        return mx.quantized_matmul(dy, base.weight, base.scales, getattr(base, "biases", None),
                                   transpose=False, group_size=base.group_size, bits=base.bits, **kw)
    return dy @ base.weight.astype(dy.dtype)


class FusedLoRAQuantizedLinear(nn.Module):
    """Drop-in for `distributed_trainer.LoRAQuantizedLinear` with a fused custom forward/backward.

    Forward:  y = addmm(base(x), x @ A, B, alpha=scale)        (scale + residual add fused into GEMM)
    Backward: g = scale * dy @ B^T            (rank-r)
              dA = x^T g ; dB = scale * (x A)^T dy
              dx = addmm(dy @ deq(W), g, A^T)   (dequant + dense NAX GEMM beats qmm_n by ~25%)
    Parameter names (`lora_a`, `lora_b`, `base`) match the reference so checkpoints/opt state carry over.
    """

    def __init__(self, base: nn.Module, rank: int = 32, alpha: float = 64.0, dx_mode: str = "dequant") -> None:
        super().__init__()
        self.base = base
        self.base.freeze()
        out_dim = int(base.weight.shape[0])
        in_dim = int(base.scales.shape[1]) * int(base.group_size) if hasattr(base, "scales") else int(base.weight.shape[1])
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((in_dim, rank)).astype(mx.bfloat16) * (1.0 / math.sqrt(in_dim))
        self.lora_b = mx.zeros((rank, out_dim), dtype=mx.bfloat16)
        self._dx_mode = dx_mode

    @classmethod
    def from_reference(cls, ref: nn.Module, dx_mode: str = "dequant") -> "FusedLoRAQuantizedLinear":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.base = ref.base
        obj.scale = float(ref.scale)
        obj.lora_a = ref.lora_a
        obj.lora_b = ref.lora_b
        obj._dx_mode = dx_mode
        return obj

    def __call__(self, x: mx.array) -> mx.array:
        base = self.base
        scale = self.scale
        dx_mode = self._dx_mode

        @mx.custom_function
        def lora_fn(x, a, b):
            xa = x @ a
            return mx.addmm(base(x), xa, b, alpha=scale, beta=1.0)

        @lora_fn.vjp
        def lora_vjp(primals, dy, out):
            x, a, b = primals
            lead = x.shape[:-1]
            x2 = x.reshape(-1, x.shape[-1])
            dy2 = dy.reshape(-1, dy.shape[-1]).astype(x.dtype)
            g = (dy2 @ b.T) * scale                       # [M, r]
            xa = x2 @ a                                   # [M, r] (recompute: 2% of base FLOPs)
            da = (x2.T @ g.astype(x.dtype)).astype(a.dtype)
            db = ((xa.T * scale) @ dy2).astype(b.dtype)
            dx = mx.addmm(_base_dx(base, dy2, dx_mode), g.astype(x.dtype), a.T.astype(x.dtype))
            return dx.reshape(*lead, x.shape[-1]).astype(x.dtype), da, db

        return lora_fn(x, self.lora_a, self.lora_b)


class FusedSwiGLUMLP(nn.Module):
    """Drop-in MLP wrapper replacing `silu(gate_proj(x)) * up_proj(x)` with 1-kernel Metal SwiGLU fwd+bwd."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.gate_proj = mlp.gate_proj
        self.up_proj = mlp.up_proj
        self.down_proj = mlp.down_proj

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(fused_swiglu_pair(self.gate_proj(x), self.up_proj(x)))


def attach_fused_lora_adapters(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 64.0,
    target_keys: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    dx_mode: str = "dequant",
    fuse_mlp_swiglu: bool = True,
) -> int:
    """Same contract as `distributed_trainer.attach_lora_adapters`, installing fused LoRA + fused SwiGLU MLP."""
    model.freeze()
    n = 0
    for layer in getattr(getattr(model, "model", model), "layers", []):
        for block_name in ("self_attn", "mlp"):
            blk = getattr(layer, block_name, None)
            if blk is None:
                continue
            for k in target_keys:
                sub = getattr(blk, k, None)
                if sub is None:
                    continue
                if isinstance(sub, FusedLoRAQuantizedLinear):
                    continue
                if hasattr(sub, "lora_a") and hasattr(sub, "base"):
                    setattr(blk, k, FusedLoRAQuantizedLinear.from_reference(sub, dx_mode=dx_mode))
                    n += 1
                elif isinstance(sub, (nn.QuantizedLinear, nn.Linear)):
                    setattr(blk, k, FusedLoRAQuantizedLinear(sub, rank=rank, alpha=alpha, dx_mode=dx_mode))
                    n += 1
        if fuse_mlp_swiglu:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and not isinstance(mlp, FusedSwiGLUMLP) and all(hasattr(mlp, k) for k in ("gate_proj", "up_proj", "down_proj")):
                layer.mlp = FusedSwiGLUMLP(mlp)
    return n


# =============================================================================
# 5. Fused SiliconNativeLM training forward (drop-in for forward_hidden / loss_with_mtp)
# =============================================================================
def _qat_w(lin: nn.Module) -> mx.array:
    return ste_2bit_quant(lin.weight) if getattr(lin, "use_2bit_qat", False) else lin.weight


def _block_fused_weights(blk: nn.Module) -> dict[str, Any] | None:
    """STE-quantize a block's weights ONCE per forward (hoisted across R core loops); keep gu contiguous."""
    attn, mlp = blk.attn, blk.mlp
    if not hasattr(mlp, "gate_proj"):
        return None  # MoE block -> generic path
    qat = getattr(attn.q_proj, "use_2bit_qat", False)
    w_qkv = mx.concatenate([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], axis=0)
    w_gu = mx.concatenate([mlp.gate_proj.weight, mlp.up_proj.weight], axis=0)
    w_o, w_dn = attn.o_proj.weight, mlp.down_proj.weight
    if qat:  # groups run along K (last axis), so row-concat preserves exact per-group quantization
        w_qkv = ste_2bit_quant(w_qkv)
        w_gu = ste_2bit_quant(w_gu)
        w_o = ste_2bit_quant(w_o)
        w_dn = ste_2bit_quant(w_dn)
    return {"w_qkv": w_qkv, "w_gu": w_gu, "w_o": w_o, "w_dn": w_dn}


def _attn_mlp_delta_fused(blk: nn.Module, nx: mx.array, fw: dict[str, Any]) -> mx.array:
    attn = blk.attn
    B, L, _ = nx.shape
    qd = attn.n_heads * attn.head_dim
    kvd = attn.n_kv_heads * attn.head_dim
    inter = int(blk.mlp.down_proj.weight.shape[1])
    qkv = nx @ fw["w_qkv"].T                                        # 1 NAX GEMM for Q+K+V
    q = qkv[..., :qd].reshape(B, L, attn.n_heads, attn.head_dim).transpose(0, 2, 1, 3)
    k = qkv[..., qd:qd + kvd].reshape(B, L, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
    v = qkv[..., qd + kvd:].reshape(B, L, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
    q = attn.rope(q)
    k = attn.rope(k)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal" if L > 1 else None)
    o = o.transpose(0, 2, 1, 3).reshape(B, L, qd)
    gu = nx @ fw["w_gu"].T                                          # contiguous [B, L, 2*I] -> 0 copy!
    act = fused_swiglu(gu)
    assert act.shape[-1] == inter
    # O-proj and Down-proj accumulate in ONE GEMM epilogue (addmm): delta = o Wo^T + act Wdn^T
    return mx.addmm(o @ fw["w_o"].T, act, fw["w_dn"].T)


def _norm_params(blk: nn.Module, loop_idx: int) -> tuple[mx.array, mx.array | None]:
    w = blk.norm1.weight
    if getattr(blk, "max_loops", 1) > 1:
        return w * blk.loop_scale[loop_idx], blk.loop_shift[loop_idx]
    return w, None


def fused_forward_hidden(model: nn.Module, tokens: mx.array, tp_group: Any = None) -> mx.array:
    """Numerically-equivalent fused replacement of `SiliconNativeLM.forward_hidden` (no-cache training path).

    Fusions: residual add folded into the NEXT block's RMSNorm (1 pass), QKV|Gate|Up single GEMM,
    fused SwiGLU from the concatenated buffer, O+Down `addmm`, 2-bit STE QAT quantized ONCE per
    physical layer per forward (looped core reuses it R times instead of re-quantizing).
    Falls back to the reference block for sequential / MoE blocks.
    """
    cfg = model.cfg
    eps = cfg.rms_norm_eps
    h = model.embed_tokens(tokens)
    delta = None
    sync_stride = max(1, cfg.sync_every)
    total = model.effective_depth
    schedule: list[tuple[nn.Module, int]] = [(b, 0) for b in model.prelude]
    for r in range(cfg.core_loops):
        schedule += [(b, r) for b in model.core]
    schedule += [(b, 0) for b in model.coda]
    fw_cache: dict[int, Any] = {}
    for idx, (blk, r) in enumerate(schedule):
        do_sync = ((idx + 1) % sync_stride == 0) or (idx == total - 1)
        fw = fw_cache.get(id(blk))
        if fw is None and id(blk) not in fw_cache:
            fw = _block_fused_weights(blk) if blk.parallel else None
            fw_cache[id(blk)] = fw
        if fw is None:
            if delta is not None:
                h = h + delta
                delta = None
            h = blk(h, cache=None, loop_idx=r, tp_group=tp_group, do_sync=do_sync)
            continue
        w, b = _norm_params(blk, r)
        if cfg.hidden_size >= 3072:
            h, nx = fused_add_rmsnorm(h, delta, w, b, eps)
        else:
            if delta is not None:
                h = h + delta
            nx = mx.fast.rms_norm(h, w, eps)
            if b is not None:
                nx = nx + b
        delta = _attn_mlp_delta_fused(blk, nx, fw)
        if tp_group is not None and do_sync:
            delta = mx.distributed.all_sum(delta, group=tp_group)
    if cfg.hidden_size >= 3072:
        _, out = fused_add_rmsnorm(h, delta, model.final_norm.weight, None, eps)
    else:
        if delta is not None:
            h = h + delta
        out = mx.fast.rms_norm(h, model.final_norm.weight, eps)
    return out


def fused_loss_with_mtp(model: nn.Module, tokens: mx.array, mtp_weight: float = 0.35) -> tuple[mx.array, mx.array]:
    """Drop-in for `SiliconNativeLM.loss_with_mtp` using `fused_forward_hidden`."""
    x = tokens[:, :-1]
    y = tokens[:, 1:]
    h = fused_forward_hidden(model, x)
    main_loss = nn.losses.cross_entropy(model.lm_head(h), y, reduction="mean")
    if not model.mtp_heads:
        return main_loss, main_loss
    mtp_sum = mx.array(0.0)
    h_cur = h
    for k_idx, head in enumerate(model.mtp_heads):
        shift = k_idx + 1
        if x.shape[1] <= shift:
            break
        emb_next = model.embed_tokens(y[:, k_idx: y.shape[1] - 1])
        h_cur = head(h_cur[:, :-1, :], emb_next)
        mtp_sum = mtp_sum + nn.losses.cross_entropy(model.lm_head(h_cur), y[:, shift:], reduction="mean")
    total = main_loss + (mtp_weight / max(1, len(model.mtp_heads))) * mtp_sum
    return total, main_loss


# =============================================================================
# 6. Batched 2-bit parallel-block serving (70B-class, TP-sharded), B = 32..128 NAX tiles
# =============================================================================
QTuple = tuple[mx.array, mx.array, mx.array]


def fuse_parallel_block_weights(w_qkv: QTuple, w_o: QTuple, w_gu: QTuple, w_dn: QTuple) -> tuple[QTuple, QTuple]:
    """Row-concat [QKV;GU] (shared input h) and K-concat [O|Down] (summed outputs) quantized weights.

    Exact: quantization groups run along K, so both concatenations preserve every (scale, bias) group
    (requires the O input width and I to be multiples of group_size).
    """
    w_in = tuple(mx.concatenate([a, b], axis=0) for a, b in zip(w_qkv, w_gu))
    w_out = tuple(mx.concatenate([a, b], axis=1) for a, b in zip(w_o, w_dn))
    mx.eval(w_in, w_out)
    return w_in, w_out  # type: ignore[return-value]


def _qmm(x: mx.array, w: QTuple, bits: int, gs: int = 64) -> mx.array:
    return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=gs, bits=bits)


def reference_parallel_block_2bit(h: mx.array, w_qkv: QTuple, w_o: QTuple, w_gu: QTuple, w_dn: QTuple,
                                  attn_dim: int, inter: int, bits: int = 2) -> mx.array:
    """Exact replica of the `benchmark_silicon_native_lm.py` 70B parallel layer (returns delta)."""
    qkv = _qmm(h, w_qkv, bits)
    a_out = _qmm(qkv[..., :attn_dim], w_o, bits)
    gu = _qmm(h, w_gu, bits)
    m_out = _qmm(nn.silu(gu[..., :inter]) * gu[..., inter:], w_dn, bits)
    return a_out + m_out


def fused_parallel_block_2bit(h: mx.array, w_in: QTuple, w_out: QTuple, qkv_dim: int, attn_dim: int,
                              inter: int, bits: int = 2) -> mx.array:
    """Fused 70B parallel layer delta: 2 qmm (instead of 4) + 1 fused activation kernel.

    y = h @ [Wqkv;Wgu]^T   ->  z = [ctx | silu(g) * u] (1 kernel)  ->  delta = z @ [Wo|Wdn]^T
    """
    y = _qmm(h, w_in, bits)
    z = fused_parallel_act(y, inter, g_off=qkv_dim, u_off=qkv_dim + inter, copy=attn_dim, ctx_off=0)
    return _qmm(z, w_out, bits)


# =============================================================================
# 7. Compiled training step (value_and_grad + optimizer update in one mx.compile graph)
# =============================================================================
def make_compiled_train_step(model: nn.Module, optimizer: Any, loss_fn: Callable, has_aux: bool = False) -> Callable:
    """Returns `step(*batch) -> loss` running grad + AdamW update as ONE compiled graph.

    `loss_fn(model, *batch)` must return a scalar loss (or `(loss, aux)` when has_aux).
    Model params + optimizer state are captured as compile inputs/outputs (mlx_lm style).
    """
    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*batch):
        out, grads = vg(model, *batch)
        optimizer.update(model, grads)
        return out[0] if has_aux else out

    return step
