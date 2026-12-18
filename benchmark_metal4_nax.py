"""Metal 4 fused-kernel NAX A/B benchmark + surgical kernel bottleneck breakdown (Track 2).

Suites (`--suite`):
  micro       per-kernel fwd(+bwd) A/B vs. reference MLX ops                     (light, <2 GiB)
  breakdown   per-op ms breakdown of (a) 70B 2-bit B=32/64 layer, (b) Qwen2.5-7B LoRA layer step,
              (c) SiliconNativeLM 2-bit QAT step at real shapes                   (light, <4 GiB)
  qat_train   SiliconNativeLM full-param 2-bit QAT+MTP4 training A/B (trainer config)     [LOCK]
  lora7b      Qwen2.5-7B-Instruct-4bit LoRA r=64 training A/B (trainer config)            [LOCK]
  serve70b    SiliconNativeLM-70B 2-bit 80-layer parallel B=32/64/128 1-node A/B           [LOCK]
  serve70b_tp2  same, live 2-node 3x TB5 TP=2 (jaccl) A/B                                 [LOCK]
Results merge into `results/metal4_fused_nax_report.json`.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import metal4_fused_kernels as fk  # noqa: E402
from silicon_native_lm import SiliconNativeConfig, SiliconNativeLM  # noqa: E402

RESULTS_DIR = ROOT / "results"
REPORT = RESULTS_DIR / "metal4_fused_nax_report.json"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"
NAX_PEAK_NODE = 60.92
NAX_PEAK_CLUSTER = 121.84


# ----------------------------------------------------------------------------- utils
def _wired() -> None:
    max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
    if max_ws > 0 and hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(max_ws)


def _free() -> None:
    gc.collect()
    mx.clear_cache()


class Telemetry:
    """Minimal libIOReport GPU power wrapper (same dylib as profile_silicon_llm, no heavy imports)."""

    def __init__(self) -> None:
        self._lib = None
        self._ctx = None
        p = ROOT / "native" / "libioreport_telemetry.dylib"
        try:
            lib = ctypes.CDLL(str(p))
            lib.silicon_telemetry_create.restype = ctypes.c_void_p
            lib.silicon_telemetry_begin.argtypes = [ctypes.c_void_p]
            lib.silicon_telemetry_end_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            lib.silicon_telemetry_end_json.restype = ctypes.c_int
            lib.silicon_telemetry_destroy.argtypes = [ctypes.c_void_p]
            self._ctx = lib.silicon_telemetry_create()
            self._lib = lib if self._ctx else None
        except OSError:
            self._lib = None

    def begin(self) -> None:
        mx.reset_peak_memory()
        if self._lib:
            self._lib.silicon_telemetry_begin(self._ctx)

    def end(self) -> dict:
        out = {"gpu_watts": float("nan"), "mlx_peak_gib": mx.get_peak_memory() / 2**30}
        if self._lib:
            buf = ctypes.create_string_buffer(65536)
            n = self._lib.silicon_telemetry_end_json(self._ctx, buf, 65536)
            if n > 0:
                d = json.loads(buf.value.decode("utf-8"))
                out["gpu_watts"] = float(d.get("gpu_watts", float("nan")))
        return out

    def close(self) -> None:
        if self._lib and self._ctx:
            self._lib.silicon_telemetry_destroy(self._ctx)
            self._ctx = None


def _bench(fn: Callable[[], Any], iters: int = 20, warmup: int = 3) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


def _save(section: str, payload: Any) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    rep.setdefault("meta", {})
    rep["meta"].update({
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": mx.device_info().get("device_name"),
        "architecture": mx.device_info().get("architecture"),
        "mlx_version": mx.__version__,
        "nax_peak_tflops_node": NAX_PEAK_NODE,
        "nax_peak_tflops_cluster": NAX_PEAK_CLUSTER,
    })
    rep[section] = payload
    REPORT.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[saved {section} -> {REPORT.relative_to(ROOT)}]", flush=True)


def _vg_time(f: Callable, args: list[mx.array], argnums: tuple[int, ...], ct: mx.array | None = None) -> tuple[float, float]:
    """(fwd ms, fwd+bwd ms) of f(*args) using value_and_grad so stop_gradient forward paths aren't DCE'd."""
    out = f(*args)
    if ct is None:
        ct = mx.random.normal(out.shape).astype(out.dtype)
        mx.eval(ct)
    loss = lambda *a: mx.sum((f(*a) * ct).astype(mx.float32))
    vg = mx.value_and_grad(loss, argnums=argnums)
    return _bench(lambda: f(*args)) * 1e3, _bench(lambda: vg(*args)) * 1e3


# ============================================================================= micro
def run_micro() -> dict:
    rows = {}
    dt = mx.bfloat16
    # (1) residual add + RMSNorm at 70B (H=8192, M=64), 7B (H=3584, M=2048), QAT (H=1280, M=4096)
    for label, M, D in (("70B_H8192_M64", 64, 8192), ("Qwen7B_H3584_M2048", 2048, 3584), ("QAT_H1280_M4096", 4096, 1280)):
        h = mx.random.normal((M, D)).astype(dt)
        d = mx.random.normal((M, D)).astype(dt)
        w = mx.ones((D,), dtype=dt)
        mx.eval(h, d, w)

        def ref(h, d, w):
            hn = h + d
            return hn + mx.fast.rms_norm(hn, w, 1e-6)

        def fus(h, d, w):
            hn, nx = fk.fused_add_rmsnorm(h, d, w, None, 1e-6)
            return hn + nx

        rf, rb = _vg_time(ref, [h, d, w], (0, 1, 2))
        ff, fb = _vg_time(fus, [h, d, w], (0, 1, 2))
        rows[f"add_rmsnorm_{label}"] = {"ref_fwd_ms": round(rf, 4), "fused_fwd_ms": round(ff, 4),
                                        "ref_fwdbwd_ms": round(rb, 4), "fused_fwdbwd_ms": round(fb, 4),
                                        "speedup_fwdbwd": round(rb / fb, 3)}
    # (2) SwiGLU from concatenated gate_up
    for label, M, I in (("70B_I14336_M64", 64, 14336), ("Qwen7B_I18944_M2048", 2048, 18944), ("QAT_I3584_M4096", 4096, 3584)):
        gu = mx.random.normal((M, 2 * I)).astype(dt)
        mx.eval(gu)
        ref = lambda x: nn.silu(x[..., :I]) * x[..., I:]
        rf, rb = _vg_time(ref, [gu], (0,))
        ff, fb = _vg_time(fk.fused_swiglu, [gu], (0,))
        rc = mx.compile(ref)
        rcf, rcb = _vg_time(rc, [gu], (0,))
        rows[f"swiglu_{label}"] = {"ref_fwd_ms": round(rf, 4), "ref_compiled_fwd_ms": round(rcf, 4), "fused_fwd_ms": round(ff, 4),
                                   "ref_fwdbwd_ms": round(rb, 4), "ref_compiled_fwdbwd_ms": round(rcb, 4),
                                   "fused_fwdbwd_ms": round(fb, 4), "speedup_fwdbwd_vs_eager": round(rb / fb, 3),
                                   "speedup_fwdbwd_vs_compiled": round(rcb / fb, 3)}
    # (3) 2-bit STE QAT fake-quant on the trainer's SiliconNativeLM-350M block weights
    for label, N, K in (("QAT_gate_3584x1280", 3584, 1280), ("QAT_down_1280x3584", 1280, 3584), ("QAT_W_in_8960x1280", 8960, 1280)):
        w = (mx.random.normal((N, K)) * 0.02).astype(dt)
        mx.eval(w)
        rf, rb = _vg_time(fk.ste_2bit_quant_reference, [w], (0,))
        rcomp = mx.compile(fk.ste_2bit_quant_reference)
        rcf, rcb = _vg_time(rcomp, [w], (0,))
        ff, fb = _vg_time(fk.ste_2bit_quant, [w], (0,))
        rows[f"ste2bit_{label}"] = {"ref_fwd_ms": round(rf, 4), "ref_compiled_fwd_ms": round(rcf, 4), "fused_fwd_ms": round(ff, 4),
                                    "ref_fwdbwd_ms": round(rb, 4), "ref_compiled_fwdbwd_ms": round(rcb, 4), "fused_fwdbwd_ms": round(fb, 4),
                                    "speedup_fwdbwd_vs_eager": round(rb / fb, 3), "speedup_fwdbwd_vs_compiled": round(rcb / fb, 3)}
    # (4) LoRA r=64 over 4-bit base at Qwen2.5-7B shapes, M=2048
    for label, N, K in (("q_proj_3584x3584", 3584, 3584), ("gate_proj_18944x3584", 18944, 3584), ("down_proj_3584x18944", 3584, 18944)):
        lin = nn.Linear(K, N, bias=False)
        lin.set_dtype(dt)
        base = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
        del lin
        ref = ReferenceLoRAQuantizedLinear(base, rank=64, alpha=128.0)
        ref.lora_b = (mx.random.normal(ref.lora_b.shape) * 0.01).astype(dt)
        fus = fk.FusedLoRAQuantizedLinear.from_reference(ref)
        x = mx.random.normal((4, 512, K)).astype(dt)
        ct = mx.random.normal((4, 512, N)).astype(dt)
        mx.eval(base.parameters(), ref.lora_a, ref.lora_b, x, ct)

        def mk(mod):
            def loss(m, x):
                return mx.sum((m(x) * ct).astype(mx.float32))
            vg = nn.value_and_grad(mod, loss)
            gx = mx.grad(lambda x: loss(mod, x))
            return lambda: (vg(mod, x), gx(x))

        flops = 2 * 2048 * N * K * 2 + 3 * 2 * 2048 * 64 * (N + K)  # fwd + dX through base + LoRA
        tr = _bench(mk(ref), iters=10)
        tf = _bench(mk(fus), iters=10)
        rows[f"lora_r64_{label}_M2048"] = {"ref_fwdbwd_ms": round(tr * 1e3, 3), "fused_fwdbwd_ms": round(tf * 1e3, 3),
                                          "speedup": round(tr / tf, 3), "ref_tflops": round(flops / tr / 1e12, 2),
                                          "fused_tflops": round(flops / tf / 1e12, 2)}
        del base, ref, fus
        _free()
    for k, v in rows.items():
        print(f"  {k:42s} {v}", flush=True)
    return rows


class ReferenceLoRAQuantizedLinear(nn.Module):
    """Verbatim replica of `distributed_trainer.LoRAQuantizedLinear` (baseline arm; avoids its SSH-probing imports)."""

    def __init__(self, base: nn.Module, rank: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        self.base.freeze()
        out_dim = int(base.weight.shape[0])
        in_dim = int(base.scales.shape[1]) * int(base.group_size) if hasattr(base, "scales") else int(base.weight.shape[1])
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((in_dim, rank)).astype(mx.bfloat16) * (1.0 / math.sqrt(in_dim))
        self.lora_b = mx.zeros((rank, out_dim), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return self.base(x) + self.scale * ((x @ self.lora_a) @ self.lora_b)


def attach_reference_lora(model: nn.Module, rank: int, alpha: float) -> int:
    model.freeze()
    n = 0
    for layer in getattr(getattr(model, "model", model), "layers", []):
        for bn in ("self_attn", "mlp"):
            blk = getattr(layer, bn, None)
            if blk is None:
                continue
            for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                sub = getattr(blk, k, None)
                if sub is not None and isinstance(sub, (nn.QuantizedLinear, nn.Linear)):
                    setattr(blk, k, ReferenceLoRAQuantizedLinear(sub, rank=rank, alpha=alpha))
                    n += 1
    return n


# ============================================================================= breakdown
def _qrand(n: int, k: int, bits: int, zero: bool = False) -> tuple[mx.array, mx.array, mx.array]:
    if zero:  # identical init to benchmark_silicon_native_lm._make_qlinear
        wq = mx.zeros((n, k * bits // 32), dtype=mx.uint32)
        sc = mx.ones((n, k // 64), dtype=mx.bfloat16) * 0.01
        bi = mx.zeros((n, k // 64), dtype=mx.bfloat16)
    else:
        wq, sc, bi = mx.quantize((mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16), group_size=64, bits=bits)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def _breakdown_70b() -> dict:
    H, I, QKV, ATT = 8192, 14336, 5120, 4096
    w_qkv, w_o, w_gu, w_dn = _qrand(QKV, H, 2, True), _qrand(H, ATT, 2, True), _qrand(2 * I, H, 2, True), _qrand(H, I, 2, True)
    q = lambda x, w: mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=2)
    out = {}
    for B in (32, 64, 128):
        h = (mx.random.normal((B, 1, H)) * 0.01).astype(mx.bfloat16)
        qkv = q(h, w_qkv)
        gu = q(h, w_gu)
        act = nn.silu(gu[..., :I]) * gu[..., I:]
        mx.eval(qkv, gu, act)
        comp = {
            "qmm_qkv": _bench(lambda: q(h, w_qkv), 50),
            "qmm_o": _bench(lambda: q(qkv[..., :ATT], w_o), 50),
            "qmm_gate_up": _bench(lambda: q(h, w_gu), 50),
            "swiglu_eager": _bench(lambda: nn.silu(gu[..., :I]) * gu[..., I:], 50),
            "qmm_down": _bench(lambda: q(act, w_dn), 50),
            "residual_add": _bench(lambda: h + (qkv[..., :H] if QKV >= H else h), 50),
        }
        tot = sum(comp.values())
        out[f"B{B}"] = {
            "per_layer_ms": {k: round(v * 1e3, 4) for k, v in comp.items()},
            "pct": {k: round(100 * v / tot, 1) for k, v in comp.items()},
            "x80_layers_ms": round(80 * tot * 1e3, 2),
        }
    return out


def _breakdown_lora7b() -> dict:
    H, I, NH, NKV, HD, M, V = 3584, 18944, 28, 4, 128, 2048, 152064
    dt = mx.bfloat16
    B, L = 4, 512

    def mklora(n, k, bias=False):
        lin = nn.Linear(k, n, bias=bias)
        lin.set_dtype(dt)
        m = ReferenceLoRAQuantizedLinear(nn.QuantizedLinear.from_linear(lin, 64, 4), 64, 128.0)
        mx.eval(m.parameters())
        return m

    comps: dict[str, float] = {}
    x = mx.random.normal((B, L, H)).astype(dt)
    for name, n, k, bias in (("lora_qkv_proj", (NH + 2 * NKV) * HD, H, True), ("lora_o_proj", H, NH * HD, False),
                             ("lora_gate_up_proj", 2 * I, H, False), ("lora_down_proj", H, I, False)):
        # time as separate q/k/v and gate/up modules (exactly like mlx_lm Qwen2)
        parts = {"lora_qkv_proj": [(NH * HD, H), (NKV * HD, H), (NKV * HD, H)],
                 "lora_gate_up_proj": [(I, H), (I, H)]}.get(name, [(n, k)])
        t = 0.0
        for (pn, pk) in parts:
            m = mklora(pn, pk, bias)
            xi = mx.random.normal((B, L, pk)).astype(dt)
            ct = mx.random.normal((B, L, pn)).astype(dt)
            mx.eval(xi, ct)

            def loss(mm, xx):
                return mx.sum((mm(xx) * ct).astype(mx.float32))
            vg = nn.value_and_grad(m, loss)
            gx = mx.grad(lambda xx: loss(m, xx))
            t += _bench(lambda: (vg(m, xi), gx(xi)), 8)
            del m
            _free()
        comps[name] = t
    w = mx.ones((H,), dtype=dt)
    _, comps["rmsnorm_x2"] = _vg_time(lambda a, ww: mx.fast.rms_norm(a, ww, 1e-6), [x, w], (0, 1))
    comps["rmsnorm_x2"] *= 2 / 1e3
    qh = mx.random.normal((B, NH, L, HD)).astype(dt)
    kh = mx.random.normal((B, NKV, L, HD)).astype(dt)
    vh = mx.random.normal((B, NKV, L, HD)).astype(dt)
    mx.eval(qh, kh, vh)
    rope = lambda a: mx.fast.rope(a, HD, traditional=False, base=1e6, scale=1.0, offset=0)
    _, t_rope = _vg_time(lambda a, b: rope(a) + 0 * mx.sum(rope(b)), [qh, kh], (0, 1))
    comps["rope_qk"] = t_rope / 1e3
    _, t_sdpa = _vg_time(lambda a, b, c: mx.fast.scaled_dot_product_attention(a, b, c, scale=HD ** -0.5, mask="causal"), [qh, kh, vh], (0, 1, 2))
    comps["sdpa_causal"] = t_sdpa / 1e3
    gu = mx.random.normal((B, L, 2 * I)).astype(dt)
    mx.eval(gu)
    g_, u_ = gu[..., :I], gu[..., I:]
    _, t_sw = _vg_time(lambda a, b: nn.silu(a) * b, [g_, u_], (0, 1))
    comps["swiglu"] = t_sw / 1e3
    _, t_res = _vg_time(lambda a, b: a + b, [x, x], (0, 1))
    comps["residual_add_x2"] = 2 * t_res / 1e3
    per_layer = dict(comps)
    # once-per-step: lm_head (4-bit, tied-or-not) + CE over 152k vocab, AdamW over LoRA params (~80.7M)
    lin = nn.Linear(H, V, bias=False)
    lin.set_dtype(dt)
    head = nn.QuantizedLinear.from_linear(lin, 64, 4)
    del lin
    mx.eval(head.parameters())
    tgt = mx.random.randint(0, V, (B, L)).astype(mx.int32)
    lm_loss = lambda a: nn.losses.cross_entropy(head(a), tgt, reduction="mean")
    t_lm = _bench(lambda: mx.grad(lm_loss)(x), 5)
    del head
    _free()
    n_lora = 28 * 64 * (H + (NH + 2 * NKV) * HD + H * 2 + H + NH * HD + 2 * (H + I) + I + H)
    params = {"p": mx.zeros((n_lora,), dtype=dt)}
    grads = {"p": (mx.random.normal((n_lora,)) * 1e-3).astype(dt)}
    opt = optim.AdamW(learning_rate=2e-4, weight_decay=0.01)
    opt.init(params)
    mx.eval(params, opt.state)

    def adam():
        nonlocal params
        params = opt.apply_gradients(grads, params)
        return params["p"]
    t_adam = _bench(adam, 10)
    step = {f"{k}_x28": v * 28 for k, v in per_layer.items()}
    step["lm_head_cross_entropy_152k"] = t_lm
    step["adamw_lora_params"] = t_adam
    tot = sum(step.values())
    return {"shape": {"B": B, "L": L, "layers": 28, "rank": 64},
            "step_ms": {k: round(v * 1e3, 2) for k, v in step.items()},
            "pct": {k: round(100 * v / tot, 1) for k, v in step.items()},
            "sum_isolated_step_ms": round(tot * 1e3, 1),
            "note": "isolated per-op fwd+bwd timings x28 layers; real step adds launch/sync overhead"}


def _qat_cfg() -> SiliconNativeConfig:
    return SiliconNativeConfig(vocab_size=32000, hidden_size=1280, intermediate_size=3584, num_heads=20, num_kv_heads=4,
                               head_dim=64, num_prelude_layers=2, num_core_layers=4, core_loops=2, num_coda_layers=2,
                               parallel_block=True, sync_every=2, mtp_heads=4, use_2bit_qat=True)


def _breakdown_qat(bsz: int = 8, seq: int = 512) -> dict:
    cfg = _qat_cfg()
    H, I, NH, NKV, HD, V = 1280, 3584, 20, 4, 64, 32000
    dt = mx.bfloat16
    M = bsz * seq
    eff = cfg.num_prelude_layers + cfg.num_core_layers * cfg.core_loops + cfg.num_coda_layers  # 12
    x = mx.random.normal((bsz, seq, H)).astype(dt)
    mx.eval(x)
    comps: dict[str, float] = {}
    shapes = [(NH * HD, H), (NKV * HD, H), (NKV * HD, H), (H, NH * HD), (I, H), (I, H), (H, I)]
    t_gemm = 0.0
    t_ste_ref = 0.0
    t_ste_fused = 0.0
    for (n, k) in shapes:
        w = (mx.random.normal((n, k)) * 0.02).astype(dt)
        xi = mx.random.normal((bsz, seq, k)).astype(dt)
        mx.eval(w, xi)
        _, tg = _vg_time(lambda a, ww: a @ ww.T, [xi, w], (0, 1))
        t_gemm += tg / 1e3
        _, ts = _vg_time(fk.ste_2bit_quant_reference, [w], (0,))
        _, tf = _vg_time(fk.ste_2bit_quant, [w], (0,))
        t_ste_ref += ts / 1e3
        t_ste_fused += tf / 1e3
    comps["gemm_dense_bf16_7_linears"] = t_gemm
    comps["ste_2bit_qat_quant_7_linears(ref)"] = t_ste_ref
    w = mx.ones((H,), dtype=dt)
    _, t = _vg_time(lambda a, ww: mx.fast.rms_norm(a, ww, 1e-6) * ww + ww, [x, w], (0, 1))
    comps["rmsnorm_adaln"] = t / 1e3
    qh = mx.random.normal((bsz, NH, seq, HD)).astype(dt)
    kh = mx.random.normal((bsz, NKV, seq, HD)).astype(dt)
    vh = mx.random.normal((bsz, NKV, seq, HD)).astype(dt)
    mx.eval(qh, kh, vh)
    rope = nn.RoPE(HD, traditional=False, base=cfg.rope_theta)
    _, t = _vg_time(lambda a, b: rope(a) + 0 * mx.sum(rope(b)), [qh, kh], (0, 1))
    comps["rope_qk"] = t / 1e3
    _, t = _vg_time(lambda a, b, c: mx.fast.scaled_dot_product_attention(a, b, c, scale=HD ** -0.5, mask="causal"), [qh, kh, vh], (0, 1, 2))
    comps["sdpa_causal"] = t / 1e3
    g_ = mx.random.normal((bsz, seq, I)).astype(dt)
    mx.eval(g_)
    _, t = _vg_time(lambda a, b: nn.silu(a) * b, [g_, g_], (0, 1))
    comps["swiglu"] = t / 1e3
    _, t = _vg_time(lambda a, b: a + b, [x, x], (0, 1))
    comps["residual_add"] = t / 1e3
    step = {f"{k}_x{eff}": v * eff for k, v in comps.items()}
    # once per step: 5x (lm_head GEMM + CE over 32k vocab) [main + MTP-4], MTP projections, AdamW
    head = (mx.random.normal((V, H)) * 0.02).astype(dt)
    tgt = mx.random.randint(0, V, (bsz, seq)).astype(mx.int32)
    mx.eval(head, tgt)
    lm = lambda a, hw: nn.losses.cross_entropy(a @ hw.T, tgt, reduction="mean")
    t_lm = _bench(lambda: mx.grad(lm, argnums=(0, 1))(x, head), 5)
    step["lm_head_cross_entropy_32k_x5"] = 5 * t_lm
    model = SiliconNativeLM(cfg)
    model.set_dtype(dt)
    params = model.trainable_parameters()
    n_params = sum(int(v.size) for _, v in tree_flatten(params))
    grads = {"p": (mx.random.normal((n_params,)) * 1e-3).astype(dt)}
    flat = {"p": mx.zeros((n_params,), dtype=dt)}
    del model, params
    opt = optim.AdamW(learning_rate=3e-4)
    opt.init(flat)
    mx.eval(flat, opt.state, grads)

    def adam():
        nonlocal flat
        flat = opt.apply_gradients(grads, flat)
        return flat["p"]
    step["adamw_full_params"] = _bench(adam, 10)
    tot = sum(step.values())
    return {"shape": {"B": bsz, "L": seq, "effective_depth": eff, "params_m": round(n_params / 1e6, 2)},
            "step_ms": {k: round(v * 1e3, 2) for k, v in step.items()},
            "pct": {k: round(100 * v / tot, 1) for k, v in step.items()},
            "ste_2bit_fused_7_linears_xeff_ms": round(t_ste_fused * eff * 1e3, 2),
            "sum_isolated_step_ms": round(tot * 1e3, 1)}


def run_breakdown() -> dict:
    out = {}
    print("  (a) SiliconNativeLM-70B 2-bit parallel layer (per-node TP=2 shard)", flush=True)
    out["serve70b_layer"] = _breakdown_70b()
    print(json.dumps(out["serve70b_layer"], indent=1), flush=True)
    _free()
    print("  (b) Qwen2.5-7B LoRA r=64 step (B=4, L=512)", flush=True)
    out["lora7b_step"] = _breakdown_lora7b()
    print(json.dumps(out["lora7b_step"], indent=1), flush=True)
    _free()
    print("  (c) SiliconNativeLM 2-bit QAT + MTP-4 step (B=8, L=512)", flush=True)
    out["qat_step"] = _breakdown_qat()
    print(json.dumps(out["qat_step"], indent=1), flush=True)
    return out


# ============================================================================= qat_train
def run_qat_train(bsz: int = 8, seq: int = 512, steps: int = 8) -> dict:
    _wired()
    cfg = _qat_cfg()
    arms = {}
    tel = Telemetry()
    for arm in ("baseline_eager_ref", "ref_compiled", "fused_compiled"):
        mx.random.seed(0)
        model = SiliconNativeLM(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        n_params = sum(int(v.size) for _, v in tree_flatten(model.parameters()))
        opt = optim.AdamW(learning_rate=3e-4)
        if arm == "baseline_eager_ref":
            vg = nn.value_and_grad(model, lambda m, b: m.loss_with_mtp(b, mtp_weight=0.35)[0])

            def step(b):
                l, g = vg(model, b)
                mx.eval(l, g)
                opt.update(model, g)
                return l
        else:
            lf = (lambda m, b: m.loss_with_mtp(b, mtp_weight=0.35)[0]) if arm == "ref_compiled" else \
                 (lambda m, b: fk.fused_loss_with_mtp(m, b, mtp_weight=0.35)[0])
            step = fk.make_compiled_train_step(model, opt, lf)
        rng = np.random.default_rng(0)
        batches = [mx.array(rng.integers(0, 32000, (bsz, seq + 1)), dtype=mx.int32) for _ in range(steps + 2)]
        for b in batches[:2]:
            l = step(b)
            mx.eval(model.parameters(), opt.state, l)
        mx.synchronize()
        tel.begin()
        t0 = time.perf_counter()
        losses = []
        for b in batches[2:]:
            l = step(b)
            mx.eval(model.parameters(), opt.state, l)
            losses.append(float(l.item()))
        mx.synchronize()
        dt = time.perf_counter() - t0
        t = tel.end()
        toks = steps * bsz * seq
        eff_params = n_params + (4 * (4 * 1280 * 1280 + 3 * 1280 * 3584))  # identical to distributed_trainer
        tfl = 6.0 * eff_params * toks / dt / 1e12
        tps = toks / dt
        arms[arm] = {"tok_per_sec": round(tps, 1), "node_tflops": round(tfl, 2), "nax_util_pct": round(100 * tfl / NAX_PEAK_NODE, 1),
                     "step_ms": round(1e3 * dt / steps, 1), "gpu_watts": round(t["gpu_watts"], 2),
                     "mj_per_tok": round(1e3 * t["gpu_watts"] / tps, 3), "peak_gib": round(t["mlx_peak_gib"], 2),
                     "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4)}
        print(f"  [{arm:20s}] {arms[arm]}", flush=True)
        del model, opt, step
        _free()
    tel.close()
    base = arms["baseline_eager_ref"]["tok_per_sec"]
    for a in arms.values():
        a["speedup_vs_baseline"] = round(a["tok_per_sec"] / base, 3)
    return {"config": {"B": bsz, "L": seq, "steps": steps, "model": "SiliconNativeLM-FullParam-2BitQAT-MTP4 (trainer cfg_big)"},
            "arms": arms}


# ============================================================================= lora7b
def run_lora7b(bsz: int = 4, seq: int = 512, steps: int = 12, arms_sel: str = "all") -> dict:
    from mlx_lm import load
    _wired()
    path = MODELS_CACHE / "Qwen2.5-7B-Instruct-4bit"
    text = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")[:250_000]
    tel = Telemetry()
    arms = {}
    plan = [("baseline_eager_ref", bsz, seq), ("ref_compiled", bsz, seq), ("fused_compiled", bsz, seq),
            ("fused_compiled_B8", 8, seq)]
    if arms_sel != "all":
        plan = [p for p in plan if p[0] in arms_sel.split(",")]
    for arm, b_, s_ in plan:
        mx.random.seed(0)
        model, tok = load(str(path))
        ids = np.array(tok.encode(text), dtype=np.int32)
        if arm == "baseline_eager_ref" or arm == "ref_compiled":
            attach_reference_lora(model, 64, 128.0)
        else:
            attach_reference_lora(model, 64, 128.0)
            fk.attach_fused_lora_adapters(model, 64, 128.0)
        mx.eval(model.parameters())
        opt = optim.AdamW(learning_rate=2e-4, weight_decay=0.01)
        lf = lambda m, x, y: nn.losses.cross_entropy(m(x), y, reduction="mean")
        if arm == "baseline_eager_ref":
            vg = nn.value_and_grad(model, lf)

            def step(x, y):
                l, g = vg(model, x, y)
                mx.eval(l, g)
                opt.update(model, g)
                return l
        else:
            step = fk.make_compiled_train_step(model, opt, lf)
        rng = np.random.default_rng(100)

        def nb():
            st = rng.integers(0, len(ids) - s_ - 2, size=b_)
            mat = np.stack([ids[s: s + s_ + 1] for s in st])
            return mx.array(mat[:, :-1]), mx.array(mat[:, 1:])
        for _ in range(2):
            l = step(*nb())
            mx.eval(model.parameters(), opt.state, l)
        mx.synchronize()
        tel.begin()
        t0 = time.perf_counter()
        losses = []
        for _ in range(steps):
            l = step(*nb())
            mx.eval(model.parameters(), opt.state, l)
            losses.append(float(l.item()))
        mx.synchronize()
        dt = time.perf_counter() - t0
        t = tel.end()
        toks = steps * b_ * s_
        tfl = 4.1 * 7.61e9 * toks / dt / 1e12  # identical FLOP model to distributed_trainer
        tps = toks / dt
        arms[arm] = {"B": b_, "L": s_, "tok_per_sec": round(tps, 1), "node_tflops": round(tfl, 2),
                     "nax_util_pct": round(100 * tfl / NAX_PEAK_NODE, 1), "step_ms": round(1e3 * dt / steps, 1),
                     "gpu_watts": round(t["gpu_watts"], 2), "mj_per_tok": round(1e3 * t["gpu_watts"] / tps, 3),
                     "peak_gib": round(t["mlx_peak_gib"], 2), "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4)}
        print(f"  [{arm:20s}] {arms[arm]}", flush=True)
        del model, opt, step
        _free()
    tel.close()
    if "baseline_eager_ref" in arms:
        base = arms["baseline_eager_ref"]["tok_per_sec"]
        for a in arms.values():
            a["speedup_vs_baseline"] = round(a["tok_per_sec"] / base, 3)
    return {"config": {"model": path.name, "rank": 64, "alpha": 128.0, "steps": steps}, "arms": arms}


# ============================================================================= serve70b
H70, I70, QKV70, ATT70, NL70 = 8192, 14336, 5120, 4096, 80


def _build_70b(n_layers: int) -> list:
    return [(_qrand(QKV70, H70, 2, True), _qrand(H70, ATT70, 2, True), _qrand(2 * I70, H70, 2, True), _qrand(H70, I70, 2, True))
            for _ in range(n_layers)]


def _serve70b_arms(layers: list, fused: list, batches: tuple[int, ...], group: Any, sync_every: int = 2,
                   tel: Telemetry | None = None) -> dict:
    n = len(layers)
    params_node = n * (H70 * QKV70 + ATT70 * H70 + 3 * H70 * I70)
    world = group.size() if group is not None else 1

    def base_step(x):
        h = x
        for idx, (wq, wo, wgu, wdn) in enumerate(layers):
            delta = fk.reference_parallel_block_2bit(h, wq, wo, wgu, wdn, ATT70, I70)
            if group is not None and (((idx + 1) % sync_every == 0) or idx == n - 1):
                delta = mx.distributed.all_sum(delta, group=group)
            h = h + delta
        return h

    def fused_step(x):
        h = x
        for idx, (w_in, w_out) in enumerate(fused):
            delta = fk.fused_parallel_block_2bit(h, w_in, w_out, QKV70, ATT70, I70)
            if group is not None and (((idx + 1) % sync_every == 0) or idx == n - 1):
                delta = mx.distributed.all_sum(delta, group=group)
            h = h + delta
        return h

    def barrier():
        if group is not None:
            mx.eval(mx.distributed.all_sum(mx.array(1.0), group=group, stream=mx.cpu))

    rows = {}
    for B in batches:
        x = (mx.random.normal((B, 1, H70)) * 0.01).astype(mx.bfloat16)
        mx.eval(x)
        for arm, fn in (("baseline", base_step), ("fused", fused_step)):
            mx.eval(fn(x))
            barrier()
            mx.synchronize()
            if tel:
                tel.begin()
            it = 10
            t0 = time.perf_counter()
            for _ in range(it):
                mx.eval(fn(x))
            mx.synchronize()
            dt = (time.perf_counter() - t0) / it
            t = tel.end() if tel else {"gpu_watts": float("nan")}
            node_tfl = 2.0 * params_node * B / dt / 1e12
            rows[f"B{B}_{arm}"] = {"sweep_ms": round(dt * 1e3, 2), "tok_per_sec": round(B / dt, 1),
                                   "node_tflops": round(node_tfl, 2), "node_nax_util_pct": round(100 * node_tfl / NAX_PEAK_NODE, 1),
                                   "cluster_tflops": round(node_tfl * world, 2),
                                   "cluster_nax_util_pct": round(100 * node_tfl * world / (NAX_PEAK_NODE * world), 1),
                                   "node_gpu_watts": round(t["gpu_watts"], 2)}
            barrier()
    return rows


def run_serve70b(n_layers: int = NL70, batches: tuple[int, ...] = (32, 64, 128)) -> dict:
    _wired()
    layers = _build_70b(n_layers)
    fused = [fk.fuse_parallel_block_weights(*l) for l in layers]
    tel = Telemetry()
    rows = _serve70b_arms(layers, fused, batches, None, tel=tel)
    tel.close()
    for k, v in rows.items():
        v["mj_per_tok_node"] = round(1e3 * v["node_gpu_watts"] / v["tok_per_sec"], 2)
        print(f"  {k:14s} {v}", flush=True)
    w_gib = sum(a.nbytes + b.nbytes + c.nbytes for l in layers for (a, b, c) in l) / 2**30
    return {"layers": n_layers, "per_node_weight_gib": round(w_gib, 2), "note": "1 node running one TP=2 shard (no RDMA)",
            "runs": rows}


def _serve70b_tp2_worker() -> None:
    _wired()
    grp = mx.distributed.init(strict=True, backend="jaccl")
    layers = _build_70b(NL70)
    fused = [fk.fuse_parallel_block_weights(*l) for l in layers]
    tel = Telemetry()
    rows = _serve70b_arms(layers, fused, (32, 64, 128), grp, tel=tel)
    tel.close()
    print("M4NAX_TP2_JSON:" + json.dumps({"rank": grp.rank(), "runs": rows}), flush=True)


def run_serve70b_tp2() -> dict:
    from benchmark_3xtb5_hillclimb import RDMA_RAILS, STUDIO1_LAN_IP, STUDIO2_LAN_IP, STUDIO2_SSH
    for f in (Path(__file__).resolve(), ROOT / "metal4_fused_kernels.py", ROOT / "silicon_native_lm.py"):
        subprocess.run(["scp", "-q", str(f), f"{STUDIO2_SSH}:~/Desktop/appleai/silicon_llm/{f.name}"], check=True)
    hf = {"backend": "jaccl", "envs": ["MLX_METAL_FAST_SYNCH=1", "SILICON_RDMA_DEVICES=" + ",".join(RDMA_RAILS)],
          "hosts": [{"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, RDMA_RAILS]},
                    {"ssh": STUDIO2_SSH, "ips": [STUDIO2_LAN_IP], "rdma": [RDMA_RAILS, None]}]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(hf, f)
        hf_path = f.name
    launch = str(Path(sys.executable).parent / "mlx.launch")
    try:
        p = subprocess.run([launch, "--hostfile", hf_path, "--starting-port", "32950", "--cwd", str(ROOT), "--python",
                            sys.executable, "--", Path(__file__).name, "--worker-serve70b-tp2"],
                           check=True, capture_output=True, text=True)
    finally:
        Path(hf_path).unlink(missing_ok=True)
    ranks = {}
    for line in p.stdout.splitlines():
        if line.startswith("M4NAX_TP2_JSON:"):
            o = json.loads(line.split(":", 1)[1])
            ranks[int(o["rank"])] = o
    if 0 not in ranks or 1 not in ranks:
        raise RuntimeError(f"missing ranks\n{p.stdout}\n{p.stderr}")
    rows = {}
    for k, r0 in ranks[0]["runs"].items():
        r1 = ranks[1]["runs"][k]
        cw = round(r0["node_gpu_watts"] + r1["node_gpu_watts"], 2)
        rows[k] = {**r0, "cluster_gpu_watts": cw, "cluster_mj_per_tok": round(1e3 * cw / r0["tok_per_sec"], 2)}
        print(f"  {k:14s} {rows[k]}", flush=True)
    return {"layers": NL70, "fabric": "2-node 3x TB5 jaccl TP=2, Sync-Every-2", "runs": rows}


# ============================================================================= main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="micro",
                    choices=["micro", "breakdown", "qat_train", "lora7b", "serve70b", "serve70b_tp2"])
    ap.add_argument("--worker-serve70b-tp2", action="store_true")
    ap.add_argument("--layers", type=int, default=NL70)
    ap.add_argument("--bsz", type=int, default=0)
    ap.add_argument("--arms", default="all")
    ap.add_argument("--section", default="")
    args = ap.parse_args()
    if args.worker_serve70b_tp2:
        _serve70b_tp2_worker()
        return
    print(f"=== metal4 NAX suite: {args.suite} ===", flush=True)
    if args.suite == "micro":
        _save(args.section or "micro_kernels", run_micro())
    elif args.suite == "breakdown":
        _save(args.section or "bottleneck_breakdown", run_breakdown())
    elif args.suite == "qat_train":
        _save(args.section or "qat_train_1node", run_qat_train(bsz=args.bsz or 8))
    elif args.suite == "lora7b":
        _save(args.section or "lora7b_1node", run_lora7b(arms_sel=args.arms))
    elif args.suite == "serve70b":
        _save(args.section or "serve70b_1node", run_serve70b(n_layers=args.layers))
    elif args.suite == "serve70b_tp2":
        _save(args.section or "serve70b_tp2", run_serve70b_tp2())


if __name__ == "__main__":
    main()
