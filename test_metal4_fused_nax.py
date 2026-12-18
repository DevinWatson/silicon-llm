"""Forward + backward numerical parity of every Metal 4 fused kernel vs. reference MLX (<2 GiB, ~seconds).

Run: python test_metal4_fused_nax.py      (or: python -m pytest -q test_metal4_fused_nax.py)
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn

try:
    import pytest
except ImportError:  # minimal shim: parametrize + plain-python runner (see __main__)
    class _Mark:
        @staticmethod
        def parametrize(names, values):
            def deco(fn):
                fn.__dict__.setdefault("_params", []).insert(0, (names, values))
                return fn
            return deco

    class pytest:  # type: ignore[no-redef]
        mark = _Mark()

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import metal4_fused_kernels as fk  # noqa: E402
from silicon_native_lm import SiliconNativeConfig, SiliconNativeLM, _ste_2bit_quant  # noqa: E402


def _rel(a: mx.array, b: mx.array) -> float:
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    return float(mx.max(mx.abs(a - b)) / (mx.max(mx.abs(b)) + 1e-12))


TOL = {mx.float32: 2e-5, mx.bfloat16: 2e-2, mx.float16: 4e-3}


# ----------------------------------------------------------------------------- RMSNorm + residual
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("D", [64, 384, 1280, 4100, 8192])
@pytest.mark.parametrize("with_delta,with_shift", [(True, False), (True, True), (False, False)])
def test_fused_add_rmsnorm_fwd_bwd(dtype, D, with_delta, with_shift):
    mx.random.seed(D)
    h = mx.random.normal((3, 7, D)).astype(dtype)
    d = (mx.random.normal((3, 7, D)) * 0.5).astype(dtype)
    w = (1.0 + 0.1 * mx.random.normal((D,))).astype(dtype)
    b = (0.1 * mx.random.normal((D,))).astype(dtype)
    eps = 1e-6
    c_h = mx.random.normal((3, 7, D)).astype(dtype)
    c_n = mx.random.normal((3, 7, D)).astype(dtype)

    def ref(h, d, w, b):
        hn = h + d if with_delta else h
        nx = mx.fast.rms_norm(hn, w, eps)
        if with_shift:
            nx = nx + b
        return mx.sum((hn * c_h).astype(mx.float32)) + mx.sum((nx * c_n).astype(mx.float32)), (hn, nx)

    def fused(h, d, w, b):
        hn, nx = fk.fused_add_rmsnorm(h, d if with_delta else None, w, b if with_shift else None, eps)
        return mx.sum((hn * c_h).astype(mx.float32)) + mx.sum((nx * c_n).astype(mx.float32)), (hn, nx)

    vr, gr = mx.value_and_grad(lambda *a: ref(*a)[0], argnums=(0, 1, 2, 3))(h, d, w, b)
    vf, gf = mx.value_and_grad(lambda *a: fused(*a)[0], argnums=(0, 1, 2, 3))(h, d, w, b)
    _, (hr, nr) = ref(h, d, w, b)
    _, (hf, nf) = fused(h, d, w, b)
    tol = TOL[dtype]
    assert _rel(hf, hr) == 0.0
    assert _rel(nf, nr) < tol
    assert _rel(gf[0], gr[0]) < tol * 2
    if with_delta:
        assert _rel(gf[1], gr[1]) < tol * 2
    assert _rel(gf[2], gr[2]) < tol * 2
    if with_shift:
        assert _rel(gf[3], gr[3]) < tol * 2


# ----------------------------------------------------------------------------- SwiGLU
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("inter", [8, 1024, 3584])
def test_fused_swiglu_fwd_bwd(dtype, inter):
    mx.random.seed(inter)
    gu = (2.0 * mx.random.normal((2, 5, 2 * inter))).astype(dtype)
    ct = mx.random.normal((2, 5, inter)).astype(dtype)

    def ref(gu):
        return nn.silu(gu[..., :inter]) * gu[..., inter:]

    out_r, out_f = ref(gu), fk.fused_swiglu(gu)
    assert _rel(out_f, out_r) < TOL[dtype]
    gr = mx.grad(lambda x: mx.sum((ref(x) * ct).astype(mx.float32)))(gu)
    gf = mx.grad(lambda x: mx.sum((fk.fused_swiglu(x) * ct).astype(mx.float32)))(gu)
    assert _rel(gf, gr) < TOL[dtype] * 2


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("inter", [8, 1024, 3584])
def test_fused_swiglu_pair_fwd_bwd(dtype, inter):
    mx.random.seed(inter + 1)
    g = (2.0 * mx.random.normal((2, 5, inter))).astype(dtype)
    u = (2.0 * mx.random.normal((2, 5, inter))).astype(dtype)
    ct = mx.random.normal((2, 5, inter)).astype(dtype)
    out_r, out_f = nn.silu(g) * u, fk.fused_swiglu_pair(g, u)
    assert _rel(out_f, out_r) < TOL[dtype]
    gr = mx.grad(lambda a, b: mx.sum((nn.silu(a) * b * ct).astype(mx.float32)), argnums=(0, 1))(g, u)
    gf = mx.grad(lambda a, b: mx.sum((fk.fused_swiglu_pair(a, b) * ct).astype(mx.float32)), argnums=(0, 1))(g, u)
    assert _rel(gf[0], gr[0]) < TOL[dtype] * 2
    assert _rel(gf[1], gr[1]) < TOL[dtype] * 2


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_fused_parallel_act(dtype):
    qkv, attn, inter = 160, 128, 256
    y = mx.random.normal((4, 1, qkv + 2 * inter)).astype(dtype)
    ref = mx.concatenate([y[..., :attn], nn.silu(y[..., qkv:qkv + inter]) * y[..., qkv + inter:]], axis=-1)
    out = fk.fused_parallel_act(y, inter, g_off=qkv, u_off=qkv + inter, copy=attn, ctx_off=0)
    assert out.shape == ref.shape
    assert _rel(out, ref) < TOL[dtype]


# ----------------------------------------------------------------------------- 2-bit STE QAT
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shape", [(64, 64), (384, 1024), (1280, 3584), (3, 7, 128)])
def test_ste_2bit_bit_exact_fwd_and_identity_bwd(dtype, shape):
    mx.random.seed(sum(shape))
    w = (mx.random.normal(shape) * 0.05).astype(dtype)
    ref = _ste_2bit_quant(w)
    out = fk.ste_2bit_quant(w)
    mism = int(mx.sum(ref != out).item())
    if dtype == mx.float16:
        # MLX evaluates fp16 op chains in native half arithmetic: 1-2 ulp drift; rint() ties may flip a
        # level on a vanishing fraction of elements
        flips = int(mx.sum(mx.abs(out - ref).astype(mx.float32) > 1e-3).item())
        assert flips <= max(2, int(5e-4 * w.size)), flips
    else:
        assert mism == 0, mism  # fp32 + bf16: bit-exact vs. the 12-op reference chain
    ct = mx.random.normal(shape).astype(dtype)
    gr = mx.grad(lambda x: mx.sum((_ste_2bit_quant(x) * ct).astype(mx.float32)))(w)
    gf = mx.grad(lambda x: mx.sum((fk.ste_2bit_quant(x) * ct).astype(mx.float32)))(w)
    assert _rel(gf, gr) == 0.0


def test_ste_2bit_levels():
    w = mx.random.normal((32, 128))
    out = fk.ste_2bit_quant(w).reshape(32, 2, 64)
    for r in range(4):
        assert len(set(out[r, 0].tolist())) <= 4


# ----------------------------------------------------------------------------- Fused LoRA
class _RefLoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.base.freeze()
        out_dim = int(base.weight.shape[0])
        in_dim = int(base.scales.shape[1]) * int(base.group_size)
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((in_dim, rank)).astype(mx.bfloat16) * (1.0 / math.sqrt(in_dim))
        self.lora_b = (mx.random.normal((rank, out_dim)) * 0.02).astype(mx.bfloat16)

    def __call__(self, x):
        return self.base(x) + self.scale * ((x @ self.lora_a) @ self.lora_b)


@pytest.mark.parametrize("dx_mode", ["dequant", "qmm"])
@pytest.mark.parametrize("bias", [False, True])
def test_fused_lora_fwd_bwd(dx_mode, bias):
    mx.random.seed(7)
    lin = nn.Linear(512, 384, bias=bias)
    lin.set_dtype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    ref = _RefLoRA(q, rank=16, alpha=32.0)
    fused = fk.FusedLoRAQuantizedLinear.from_reference(ref, dx_mode=dx_mode)
    x = mx.random.normal((2, 9, 512)).astype(mx.bfloat16)
    ct = mx.random.normal((2, 9, 384)).astype(mx.bfloat16)
    assert _rel(fused(x), ref(x)) < 2e-2

    def loss(m, x):
        return mx.sum((m(x) * ct).astype(mx.float32))

    (lr, gr) = nn.value_and_grad(ref, loss)(ref, x)
    (lf, gf) = nn.value_and_grad(fused, loss)(fused, x)
    assert abs(float(lr) - float(lf)) / abs(float(lr)) < 2e-2
    assert _rel(gf["lora_a"], gr["lora_a"]) < 3e-2
    assert _rel(gf["lora_b"], gr["lora_b"]) < 3e-2
    dxr = mx.grad(lambda x: loss(ref, x))(x)
    dxf = mx.grad(lambda x: loss(fused, x))(x)
    assert _rel(dxf, dxr) < 3e-2


def test_attach_fused_lora_counts():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.QuantizedLinear.from_linear(nn.Linear(128, 128), group_size=64, bits=4)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Layer(), Layer()]

    m = M()
    assert fk.attach_fused_lora_adapters(m, rank=8, alpha=16.0) == 2
    assert isinstance(m.layers[0].self_attn.q_proj, fk.FusedLoRAQuantizedLinear)


# ----------------------------------------------------------------------------- SiliconNativeLM fused forward
@pytest.mark.parametrize("qat", [False, True])
def test_fused_silicon_native_loss_and_grads(qat):
    mx.random.seed(3)
    cfg = SiliconNativeConfig(
        vocab_size=512, hidden_size=256, intermediate_size=512, num_heads=4, num_kv_heads=2, head_dim=64,
        num_prelude_layers=1, num_core_layers=2, core_loops=3, num_coda_layers=1,
        parallel_block=True, sync_every=2, mtp_heads=2, use_2bit_qat=qat,
    )
    model = SiliconNativeLM(cfg)
    # make loop scale/shift non-trivial so the AdaRMSNorm fusion is exercised
    for blk in model.core:
        blk.loop_scale = 1.0 + 0.1 * mx.random.normal(blk.loop_scale.shape)
        blk.loop_shift = 0.05 * mx.random.normal(blk.loop_shift.shape)
    mx.eval(model.parameters())
    toks = mx.random.randint(0, 512, (2, 33)).astype(mx.int32)

    def ref_loss(m, t):
        return m.loss_with_mtp(t)[0]

    def fused_loss(m, t):
        return fk.fused_loss_with_mtp(m, t)[0]

    lr, gr = nn.value_and_grad(model, ref_loss)(model, toks)
    lf, gf = nn.value_and_grad(model, fused_loss)(model, toks)
    assert abs(float(lr) - float(lf)) < 1e-3 * abs(float(lr)), (float(lr), float(lf))
    from mlx.utils import tree_flatten
    fr, ff = dict(tree_flatten(gr)), dict(tree_flatten(gf))
    assert fr.keys() == ff.keys()
    worst = max(_rel(ff[k], fr[k]) for k in fr if float(mx.max(mx.abs(fr[k]))) > 0)
    assert worst < 5e-3, worst
    # hidden states match too
    h_r = model.forward_hidden(toks)
    h_f = fk.fused_forward_hidden(model, toks)
    # M5 NAX fp32 GEMMs carry ~7e-4 relative error themselves (vs float64); fused GEMM shapes differ
    assert _rel(h_f, h_r) < 2e-3


def test_fused_silicon_native_bf16_close():
    mx.random.seed(5)
    cfg = SiliconNativeConfig(
        vocab_size=512, hidden_size=256, intermediate_size=512, num_heads=4, num_kv_heads=2, head_dim=64,
        num_prelude_layers=1, num_core_layers=1, core_loops=2, num_coda_layers=1, mtp_heads=1, use_2bit_qat=True,
    )
    model = SiliconNativeLM(cfg)
    model.set_dtype(mx.bfloat16)
    toks = mx.random.randint(0, 512, (2, 17)).astype(mx.int32)
    lr = float(model.loss_with_mtp(toks)[0])
    lf = float(fk.fused_loss_with_mtp(model, toks)[0])
    assert abs(lr - lf) < 2e-2 * abs(lr)


# ----------------------------------------------------------------------------- 70B parallel block
def test_fused_parallel_block_2bit_matches_reference():
    mx.random.seed(11)
    H, QKV, ATT, I = 512, 384, 256, 768
    def q(n, k):
        w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
        return mx.quantize(w, group_size=64, bits=2)
    w_qkv, w_o, w_gu, w_dn = q(QKV, H), q(H, ATT), q(2 * I, H), q(H, I)
    w_in, w_out = fk.fuse_parallel_block_weights(w_qkv, w_o, w_gu, w_dn)
    h = mx.random.normal((32, 1, H)).astype(mx.bfloat16)
    r = fk.reference_parallel_block_2bit(h, w_qkv, w_o, w_gu, w_dn, ATT, I)
    f = fk.fused_parallel_block_2bit(h, w_in, w_out, QKV, ATT, I)
    assert _rel(f, r) < 3e-2


# ----------------------------------------------------------------------------- compiled step
def test_compiled_train_step_matches_eager():
    import mlx.optimizers as optim
    mx.random.seed(1)
    cfg = SiliconNativeConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_heads=2, num_kv_heads=1,
                              head_dim=64, num_prelude_layers=1, num_core_layers=1, core_loops=2, num_coda_layers=1,
                              mtp_heads=1, use_2bit_qat=True)
    m1 = SiliconNativeLM(cfg)
    mx.eval(m1.parameters())
    m2 = SiliconNativeLM(cfg)
    m2.update(m1.parameters())
    toks = mx.random.randint(0, 256, (2, 17)).astype(mx.int32)
    o1, o2 = optim.AdamW(learning_rate=1e-3), optim.AdamW(learning_rate=1e-3)
    vg = nn.value_and_grad(m1, lambda m, t: m.loss_with_mtp(t)[0])
    step = fk.make_compiled_train_step(m2, o2, lambda m, t: fk.fused_loss_with_mtp(m, t)[0])
    for _ in range(3):
        l1, g = vg(m1, toks)
        o1.update(m1, g)
        mx.eval(m1.parameters(), o1.state)
        l2 = step(toks)
        mx.eval(l2, m2.parameters(), o2.state)
        assert abs(float(l1) - float(l2)) < 2e-3 * abs(float(l1))


def _expand(fn):
    import itertools
    params = getattr(fn, "_params", None) or getattr(getattr(fn, "pytestmark", None), "args", None)
    marks = getattr(fn, "pytestmark", [])
    plist = getattr(fn, "_params", None)
    if plist is None:
        plist = [(m.args[0], m.args[1]) for m in marks if getattr(m, "name", "") == "parametrize"]
    if not plist:
        yield {}, fn.__name__
        return
    axes = []
    for names, values in plist:
        names = [n.strip() for n in names.split(",")]
        axes.append([dict(zip(names, v if len(names) > 1 else (v,))) for v in values])
    for combo in itertools.product(*axes):
        kw = {}
        for c in combo:
            kw.update(c)
        yield kw, f"{fn.__name__}[{','.join(str(v) for v in kw.values())}]"


if __name__ == "__main__":
    import time
    import traceback
    t0 = time.perf_counter()
    n_ok = n_fail = 0
    for name, fn in list(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        for kw, label in _expand(fn):
            try:
                fn(**kw)
                n_ok += 1
            except Exception:
                n_fail += 1
                print(f"FAIL {label}")
                traceback.print_exc()
    print(f"{n_ok} passed, {n_fail} failed in {time.perf_counter() - t0:.1f}s")
    sys.exit(1 if n_fail else 0)
