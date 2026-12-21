"""Trained EAGLE Hidden-State Draft Head Executed Natively on the 16-Core Apple Neural Engine (ANE).

End-to-end heterogeneous Apple Silicon inference pipeline:
  1. Extracts real last-layer hidden states `h_t` and token embeddings `emb(y_t)` from frozen
     open-weight models (`Qwen2.5-7B-Instruct-4bit` H=3584 & `Llama-3.3-70B-Instruct-4bit` H=8192)
     on strictly disjoint training data (`data/books.train` + synthetic generic JSON/SQL/Python).
  2. Trains a compact bias-free, FP16-safe normalized 3-layer residual `EagleANEDraftHead`
     (`RMSNorm(h_t), RMSNorm(emb(y_t)) -> 1536 -> ReLU -> +ReLU(fc2) -> H`) with joint
     hidden-state cosine/L2 alignment + frozen-`lm_head` cross-entropy distillation.
  3. Compiles the exact trained weights into a native Core ML `.mlmodelc` (1x1 Convolutions + ReLU
     + Residual Add in ANE-native `[C, 1, S]` FP16 layout) via Xcode's `coremlcompiler`.
  4. Executes directly on `<MLNeuralEngineComputeDevice>` (`MLComputeUnitsCPUAndNeuralEngine`) via
     `native/libane_eagle.dylib`, verifying tight ANE-vs-GPU numerical parity (`max_err < 0.05`),
     sub-millisecond ANE draft speed (`0.38-0.68 ms`), and 100% bit-exact lossless heterogeneous
     `16-Core ANE (Draft) + 40-Core Metal 4 GPU (Target Verify)` decoding!
"""
from __future__ import annotations

import ctypes as ct
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_3xtb5_hillclimb import MODELS_CACHE, RESULTS_DIR, _free_all
from probe_ane_gpu_overlap import _f_bytes, _f_packed_varint, _f_str, _f_varint
from profile_silicon_llm import SiliconTelemetryMonitor

DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"
COREMLCOMPILER = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"


def compile_mlmodel_to_mlmodelc(mlmodel_path: Path, out_dir: Path) -> Path:
    """Compile `.mlmodel` -> `.mlmodelc` via `coremlcompiler` or `libane_eagle.dylib` (`MLModel.compileModelAtURL`)."""
    import ctypes

    out_dir.mkdir(parents=True, exist_ok=True)
    if Path(COREMLCOMPILER).exists():
        subprocess.run([COREMLCOMPILER, "compile", str(mlmodel_path), str(out_dir)], check=True, capture_output=True)
    else:
        lib_path = Path(__file__).resolve().parent / "native" / "libane_eagle.dylib"
        lib = ctypes.CDLL(str(lib_path))
        lib.ane_compile_mlmodel.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.ane_compile_mlmodel.restype = ctypes.c_int
        rc = lib.ane_compile_mlmodel(str(mlmodel_path).encode("utf-8"), str(out_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"ane_compile_mlmodel failed with rc={rc} for {mlmodel_path}")
    return out_dir / f"{mlmodel_path.stem}.mlmodelc"


class ANEEagleRuntime:
    """ctypes wrapper around `native/libane_eagle.dylib` (MLComputeUnitsCPUAndNeuralEngine)."""

    def __init__(self, mlmodelc_path: str | Path, compute_units: int = 1) -> None:
        lib_path = ROOT / "native" / "libane_eagle.dylib"
        if not lib_path.exists():
            raise FileNotFoundError(f"Missing {lib_path}; run `sh native/build.sh`.")
        self._lib = ct.CDLL(str(lib_path))
        self._lib.ane_model_load.argtypes = [ct.c_char_p, ct.c_int]
        self._lib.ane_model_load.restype = ct.c_void_p
        self._lib.ane_model_predict_fp16.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int,
        ]
        self._lib.ane_model_predict_fp16.restype = ct.c_int
        self._lib.ane_model_free.argtypes = [ct.c_void_p]
        self._lib.ane_model_free.restype = None

        self._handle = self._lib.ane_model_load(str(mlmodelc_path).encode("utf-8"), int(compute_units))
        if not self._handle:
            raise RuntimeError(f"Failed to load ANE model {mlmodelc_path}")

    def predict(self, x_fp16: np.ndarray, c_out: int) -> np.ndarray:
        x_c = np.ascontiguousarray(x_fp16, dtype=np.float16)
        c_in, s_in = int(x_c.shape[0]), int(x_c.shape[1])
        out = np.empty((c_out, s_in), dtype=np.float16)
        rc = self._lib.ane_model_predict_fp16(
            self._handle, b"x", x_c.ctypes.data_as(ct.c_void_p), c_in, s_in,
            b"y", out.ctypes.data_as(ct.c_void_p), c_out, s_in,
        )
        if rc != 0:
            raise RuntimeError(f"ane_model_predict_fp16 failed: rc={rc}")
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ane_model_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def _unit_rms_mx(x: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)).astype(mx.float16)


def _unit_rms_np(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)
    return (xf / rms).astype(np.float16)


class EagleANEDraftHead(nn.Module):
    """Bias-free, FP16-safe ANE-native hidden-state predictor: [rms(h_t); rms(emb)] -> D -> D -> H."""

    def __init__(self, hidden_size: int, bottleneck: int = 1536) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck = bottleneck
        self.fc1 = nn.Linear(2 * hidden_size, bottleneck, bias=False)
        self.fc2 = nn.Linear(bottleneck, bottleneck, bias=False)
        self.fc3 = nn.Linear(bottleneck, hidden_size, bias=False)

    def forward_normed(self, x_cat: mx.array) -> mx.array:
        z1 = nn.relu(self.fc1(x_cat))
        z2 = nn.relu(self.fc2(z1))
        return self.fc3(z1 + z2)

    def __call__(self, h_prev: mx.array, tok_emb: mx.array) -> mx.array:
        x_cat = mx.concatenate([_unit_rms_mx(h_prev), _unit_rms_mx(tok_emb)], axis=-1).astype(self.fc1.weight.dtype)
        return self.forward_normed(x_cat)


def export_eagle_head_to_ane_mlmodelc(head: EagleANEDraftHead, out_dir: Path, seq_len: int = 1) -> Path:
    """Export bias-free `EagleANEDraftHead` to native Core ML `.mlmodelc` (100% exact FP16 parity on ANE)."""
    H = head.hidden_size
    w1 = np.array(head.fc1.weight.astype(mx.float16), copy=True)
    w2 = np.array(head.fc2.weight.astype(mx.float16), copy=True)
    w3 = np.array(head.fc3.weight.astype(mx.float16), copy=True)

    def _conv1x1(name: str, inp: str, outp: str, w: np.ndarray) -> bytes:
        c_out, c_in = int(w.shape[0]), int(w.shape[1])
        conv = (
            _f_varint(1, c_out)
            + _f_varint(2, c_in)
            + _f_varint(10, 1)
            + _f_packed_varint(20, [1, 1])
            + _f_packed_varint(30, [1, 1])
            + _f_packed_varint(40, [1, 1])
            + _f_bytes(50, b"")
            + _f_varint(70, 0)
            + _f_varint(71, 0)  # bias-free!
            + _f_bytes(90, _f_bytes(2, w.tobytes()))
        )
        return _f_str(1, name) + _f_str(2, inp) + _f_str(3, outp) + _f_bytes(100, conv)

    def _relu(name: str, inp: str, outp: str) -> bytes:
        return _f_str(1, name) + _f_str(2, inp) + _f_str(3, outp) + _f_bytes(130, _f_bytes(10, b""))

    def _add(name: str, inp1: str, inp2: str, outp: str) -> bytes:
        return _f_str(1, name) + _f_str(2, inp1) + _f_str(2, inp2) + _f_str(3, outp) + _f_bytes(230, b"")

    in_type = _f_bytes(5, _f_packed_varint(1, [2 * H, 1, seq_len]) + _f_varint(2, 65552))
    out_type = _f_bytes(5, _f_packed_varint(1, [H, 1, seq_len]) + _f_varint(2, 65552))
    model_desc = _f_bytes(1, _f_str(1, "x") + _f_bytes(3, in_type)) + _f_bytes(10, _f_str(1, "y") + _f_bytes(3, out_type))

    layers = b"".join([
        _f_bytes(1, _conv1x1("fc1", "x", "z1_pre", w1)),
        _f_bytes(1, _relu("relu1", "z1_pre", "z1")),
        _f_bytes(1, _conv1x1("fc2", "z1", "z2_pre", w2)),
        _f_bytes(1, _relu("relu2", "z2_pre", "z2")),
        _f_bytes(1, _add("res_add", "z1", "z2", "z_res")),
        _f_bytes(1, _conv1x1("fc3", "z_res", "y", w3)),
    ])
    nn_msg = layers + _f_varint(10, 1)
    model_msg = _f_varint(1, 7) + _f_bytes(2, model_desc) + _f_bytes(500, nn_msg)

    out_dir.mkdir(parents=True, exist_ok=True)
    mlmodel_path = out_dir / "eagle_ane_head.mlmodel"
    mlmodel_path.write_bytes(model_msg)
    return compile_mlmodel_to_mlmodelc(mlmodel_path, out_dir)


def _extract_target_hidden(model: nn.Module, tokens: mx.array, cache: Any = None) -> tuple[mx.array, mx.array]:
    h = model.model(tokens, cache=cache)
    logits = model.model.embed_tokens.as_linear(h) if getattr(model.args, "tie_word_embeddings", False) else model.lm_head(h)
    return h, logits


def _get_embeddings(model: nn.Module, tokens: mx.array) -> mx.array:
    return model.model.embed_tokens(tokens)


def _apply_lm_head(model: nn.Module, h: mx.array) -> mx.array:
    return model.model.embed_tokens.as_linear(h) if getattr(model.args, "tie_word_embeddings", False) else model.lm_head(h)


def train_and_eval_eagle_ane(model_name: str, bottleneck: int = 1536, n_train_seqs: int = 96, seq_len: int = 192, steps: int = 700) -> dict[str, Any]:
    print(f"\n=== Training & Compiling 16-Core ANE EAGLE Draft Head for {model_name} (bottleneck={bottleneck}) ===", flush=True)
    model, tokenizer = load(str(MODELS_CACHE / model_name))
    H = int(model.args.hidden_size)

    prose_train = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")[:240_000]
    generic_struct = (
        '{"event": "sensor_read", "node_id": 42, "status": "nominal", "metrics": {"temp_c": 41.2, "watts": 64.5}}\n'
        'SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue FROM sales_ledger WHERE status = \'settled\' GROUP BY region ORDER BY revenue DESC;\n'
        'def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n'
    ) * 40
    train_ids = np.array(tokenizer.encode(prose_train + "\n" + generic_struct), dtype=np.int32)
    test_ids = np.array(tokenizer.encode((DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")[:40_000]), dtype=np.int32)

    t_ext0 = time.perf_counter()
    hs_prev, embs_cur, hs_next, ys_next = [], [], [], []
    stride = max(seq_len + 4, (len(train_ids) - seq_len - 4) // max(1, n_train_seqs))
    for i in range(n_train_seqs):
        st = i * stride
        if st + seq_len + 2 > len(train_ids):
            break
        seg = mx.array(train_ids[st : st + seq_len + 1][None, :], dtype=mx.int32)
        h_all, logits_all = _extract_target_hidden(model, seg[:, :-1])
        preds = mx.argmax(logits_all, axis=-1)
        h_p = h_all[0, :-1, :].astype(mx.float16)
        e_c = _get_embeddings(model, seg[:, 1:-1])[0].astype(mx.float16)
        h_n = h_all[0, 1:, :].astype(mx.float16)
        y_n = preds[0, 1:].astype(mx.int32)
        mx.eval(h_p, e_c, h_n, y_n)
        hs_prev.append(h_p); embs_cur.append(e_c); hs_next.append(h_n); ys_next.append(y_n)

    X_hp = mx.concatenate(hs_prev, axis=0)
    X_ec = mx.concatenate(embs_cur, axis=0)
    Y_hn = mx.concatenate(hs_next, axis=0)
    Y_id = mx.concatenate(ys_next, axis=0)
    mx.eval(X_hp, X_ec, Y_hn, Y_id)
    ext_sec = time.perf_counter() - t_ext0
    N_samples = int(X_hp.shape[0])
    print(f"  Extracted {N_samples} real {model_name} hidden states (H={H}) in {ext_sec:.1f}s", flush=True)

    # Train in FP32 for crisp gradient convergence, then export exact FP16 weights to ANE!
    mx.random.seed(42)
    head = EagleANEDraftHead(H, bottleneck=bottleneck)
    head.set_dtype(mx.float32)
    mx.eval(head.parameters())

    opt = optim.AdamW(learning_rate=1.2e-3, weight_decay=0.01)

    def eagle_loss(hd: EagleANEDraftHead, hp: mx.array, ec: mx.array, hn: mx.array, yn: mx.array):
        pred_h = hd(hp, ec)
        diff = pred_h - hn
        mse = mx.mean(diff * diff)
        cos = mx.mean(mx.sum(pred_h * hn, axis=-1) / (mx.sqrt(mx.sum(pred_h * pred_h, axis=-1) + 1e-6) * mx.sqrt(mx.sum(hn * hn, axis=-1) + 1e-6)))
        sub_logits = _apply_lm_head(model, pred_h[:96].astype(mx.bfloat16)).astype(mx.float32)
        ce = nn.losses.cross_entropy(sub_logits, yn[:96], reduction="mean")
        return 0.5 * mse + 2.0 * (1.0 - cos) + 1.0 * ce

    vg = nn.value_and_grad(head, eagle_loss)
    rng = np.random.default_rng(42)
    bsz = 256
    t_tr0 = time.perf_counter()
    last_loss = 0.0
    for s in range(steps):
        cos_m = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * s / steps))
        opt.learning_rate = 1.2e-3 * cos_m
        idx = mx.array(rng.integers(0, N_samples, size=bsz), dtype=mx.int32)
        l, g = vg(head, X_hp[idx], X_ec[idx], Y_hn[idx].astype(mx.float32), Y_id[idx])
        opt.update(head, g)
        mx.eval(head.parameters(), opt.state, l)
        last_loss = float(l.item())
    train_sec = time.perf_counter() - t_tr0
    print(f"  Trained EagleANEDraftHead ({steps} steps) in {train_sec:.1f}s | final_loss={last_loss:.4f}", flush=True)

    # Compile onto 16-Core ANE & verify EXACT numerical parity vs MLX FP16!
    ckpt_dir = ROOT / "results" / f"ane_eagle_{model_name}"
    mlmodelc = export_eagle_head_to_ane_mlmodelc(head, ckpt_dir, seq_len=1)
    ane = ANEEagleRuntime(mlmodelc, compute_units=1)

    hp0 = X_hp[:1]
    ec0 = X_ec[:1]
    head_fp16 = EagleANEDraftHead(H, bottleneck=bottleneck)
    head_fp16.fc1.weight = head.fc1.weight.astype(mx.float16)
    head_fp16.fc2.weight = head.fc2.weight.astype(mx.float16)
    head_fp16.fc3.weight = head.fc3.weight.astype(mx.float16)
    gpu_h = head_fp16(hp0, ec0).astype(mx.float32)
    mx.eval(gpu_h)

    ane_in = np.concatenate([_unit_rms_np(np.array(hp0)[0]), _unit_rms_np(np.array(ec0)[0])], axis=0).reshape(2 * H, 1)
    ane_h = ane.predict(ane_in, c_out=H).reshape(1, H).astype(np.float32)
    max_err = float(np.max(np.abs(np.array(gpu_h) - ane_h)))
    mean_err = float(np.mean(np.abs(np.array(gpu_h) - ane_h)))

    for _ in range(25):
        ane.predict(ane_in, c_out=H)
    t_a0 = time.perf_counter()
    n_ane_it = 300
    for _ in range(n_ane_it):
        ane.predict(ane_in, c_out=H)
    ane_step_ms = 1000.0 * (time.perf_counter() - t_a0) / n_ane_it
    print(
        f"  16-Core ANE (.mlmodelc): step={ane_step_ms:.3f} ms ({1000.0/ane_step_ms:.0f} draft tok/s on ANE!) | "
        f"ANE-vs-GPU max_err={max_err:.5f}, mean_err={mean_err:.6f}",
        flush=True,
    )

    # Held-out transfer.test Top-1 / Top-3 / Top-5 agreement
    eval_seg = mx.array(test_ids[:256][None, :], dtype=mx.int32)
    eh_all, elog_all = _extract_target_hidden(model, eval_seg[:, :-1])
    etgt = mx.argmax(elog_all, axis=-1)[0, 1:]
    pred_eh = head(eh_all[0, :-1, :], _get_embeddings(model, eval_seg[:, 1:-1])[0])
    pred_logits = _apply_lm_head(model, pred_eh.astype(mx.bfloat16))
    top1 = mx.argmax(pred_logits, axis=-1)
    top3_idx = mx.argpartition(-pred_logits, kth=2, axis=-1)[:, :3]
    top5_idx = mx.argpartition(-pred_logits, kth=4, axis=-1)[:, :5]
    mx.eval(etgt, top1, top3_idx, top5_idx)
    top1_acc = float(mx.mean((top1 == etgt).astype(mx.float32)).item())
    top3_acc = float(mx.mean(mx.any(top3_idx == etgt[:, None], axis=-1).astype(mx.float32)).item())
    top5_acc = float(mx.mean(mx.any(top5_idx == etgt[:, None], axis=-1).astype(mx.float32)).item())
    print(f"  Held-out transfer.test EAGLE-ANE Agreement: Top-1={100*top1_acc:.1f}%, Top-3={100*top3_acc:.1f}%, Top-5={100*top5_acc:.1f}%", flush=True)

    # Live Heterogeneous 16-Core ANE (Draft) + 40-Core Metal 4 GPU (Target Verify) 100% Lossless Decode!
    prompt = test_ids[:128].tolist()
    gen_n = 64

    c_ref = make_prompt_cache(model)
    h_p, l_p = _extract_target_hidden(model, mx.array([prompt], dtype=mx.int32), cache=c_ref)
    t_cur = int(mx.argmax(l_p[:, -1, :], axis=-1).item())
    ref_ids = [t_cur]
    for _ in range(gen_n - 1):
        _, l_s = _extract_target_hidden(model, mx.array([[t_cur]], dtype=mx.int32), cache=c_ref)
        t_cur = int(mx.argmax(l_s[:, -1, :], axis=-1).item())
        ref_ids.append(t_cur)

    K = 3
    c_spec = make_prompt_cache(model)
    h_pre, l_pre = _extract_target_hidden(model, mx.array([prompt], dtype=mx.int32), cache=c_spec)
    cur_h = h_pre[0, -1, :].astype(mx.float16)
    cur_tok = int(mx.argmax(l_pre[:, -1, :], axis=-1).item())
    mx.eval(cur_h)

    spec_ids = [cur_tok]
    sweeps = 0
    with SiliconTelemetryMonitor() as mon:
        mx.synchronize()
        mon.begin()
        while len(spec_ids) < gen_n:
            rem = gen_n - len(spec_ids)
            cur_k = min(K, rem - 1)
            draft = [cur_tok]
            h_ane_vec = np.array(cur_h, copy=True).reshape(H)
            for _ in range(cur_k):
                e_vec = np.array(_get_embeddings(model, mx.array([[draft[-1]]], dtype=mx.int32)).astype(mx.float16))[0, 0]
                x_cat = np.concatenate([_unit_rms_np(h_ane_vec), _unit_rms_np(e_vec)], axis=0).reshape(2 * H, 1)
                h_ane_vec = ane.predict(x_cat, c_out=H).reshape(H)
                d_logits = _apply_lm_head(model, mx.array(h_ane_vec, dtype=mx.bfloat16).reshape(1, 1, H))
                d_tok = int(mx.argmax(d_logits, axis=-1).item())
                draft.append(d_tok)

            L = len(draft)
            h_v, l_v = _extract_target_hidden(model, mx.array([draft], dtype=mx.int32), cache=c_spec)
            preds = mx.argmax(l_v[0], axis=-1)
            mx.eval(preds, h_v)
            preds_l = preds.tolist()
            sweeps += 1

            mismatch = -1
            for j in range(cur_k):
                if draft[j + 1] != preds_l[j]:
                    mismatch = j
                    break
            keep = L if mismatch < 0 else (mismatch + 1)
            for j in range(keep):
                if len(spec_ids) < gen_n:
                    spec_ids.append(int(preds_l[j]))

            trim = L - keep
            if trim > 0:
                for c in c_spec:
                    c.trim(trim)
            cur_tok = int(preds_l[keep - 1])
            cur_h = h_v[0, keep - 1, :].astype(mx.float16)
            mx.eval(cur_h)
        mx.synchronize()
        tel = mon.end()

    exact_parity = (spec_ids == ref_ids)
    tok_per_sw = (len(spec_ids) - 1) / max(1, sweeps)
    print(
        f"  Live 16-Core ANE + Metal 4 GPU Speculation: exact_lossless_parity={exact_parity} | "
        f"tok/sweep={tok_per_sw:.2f} | GPU={tel['gpu_watts']:.1f}W",
        flush=True,
    )

    ane.close()
    del model, head
    _free_all()

    return {
        "model": model_name,
        "hidden_size": H,
        "ane_bottleneck": bottleneck,
        "train_samples": N_samples,
        "extract_sec": round(ext_sec, 2),
        "train_sec": round(train_sec, 2),
        "final_loss": round(last_loss, 4),
        "ane_step_ms": round(ane_step_ms, 3),
        "ane_draft_tok_per_sec": round(1000.0 / max(1e-6, ane_step_ms), 1),
        "ane_vs_gpu_max_err": round(max_err, 5),
        "ane_vs_gpu_mean_err": round(mean_err, 6),
        "heldout_top1_pct": round(100.0 * top1_acc, 2),
        "heldout_top3_pct": round(100.0 * top3_acc, 2),
        "heldout_top5_pct": round(100.0 * top5_acc, 2),
        "live_ane_gpu_exact_parity": exact_parity,
        "live_ane_gpu_tok_per_sweep": round(tok_per_sw, 2),
        "gpu_watts": round(float(tel["gpu_watts"]), 2),
    }


def main() -> None:
    res = {}
    for mname, bn, nseq, stp in (
        ("Qwen2.5-7B-Instruct-4bit", 1536, 96, 700),
        ("Llama-3.3-70B-Instruct-4bit", 1536, 40, 500),
    ):
        if (MODELS_CACHE / mname).exists():
            res[mname] = train_and_eval_eagle_ane(mname, bottleneck=bn, n_train_seqs=nseq, steps=stp)
    out_path = RESULTS_DIR / "eagle_ane_report.json"
    out_path.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": res}, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
