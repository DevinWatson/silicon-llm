"""Lightweight unit tests for SiliconNativeLM v2 Compute-Optimal QAT, 2-bit baking, export & cold reload.

Runs locally in <15s and <2 GiB RAM without touching studio2 or the 2-node cluster.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import metal4_fused_kernels as m4  # noqa: E402
from silicon_native_v2 import SiliconNativeLMv2  # noqa: E402
from train_native_v2_checkpoint import (  # noqa: E402
    bake_to_quantized_2bit,
    benchmark_decode_modes,
    default_150m_config,
    enable_metal4_fused_v2,
    eval_heldout_bpe,
    export_checkpoint,
    load_exported_checkpoint,
    model_param_stats,
    pack_ste_2bit,
    tiny_v2_config,
    train_native_v2,
)


def _synthetic_corpus(vocab_size: int = 512, n_train: int = 4096, n_val: int = 1024) -> dict:
    """Deterministic synthetic token stream with repeating patterns for LoopFill/MTP testing."""
    rng = np.random.default_rng(7)
    motif = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32)
    train = rng.integers(2, vocab_size, size=n_train, dtype=np.int32)
    val = rng.integers(2, vocab_size, size=n_val, dtype=np.int32)
    for i in range(0, n_train - len(motif), 32):
        train[i : i + len(motif)] = motif
    for i in range(0, n_val - len(motif), 32):
        val[i : i + len(motif)] = motif
    c2b = np.array([-1, -2] + list(range(vocab_size - 2)), dtype=np.int64)
    return {"train": train, "val": val, "compact_to_bpe": c2b, "stats": {"vocab_size": vocab_size}}


def test_150m_config_budget() -> None:
    cfg = default_150m_config(16384)
    m = SiliconNativeLMv2(cfg)
    st = model_param_stats(m)
    assert 85.0 <= st["physical_params_m"] <= 105.0, st
    assert 140.0 <= st["effective_params_m"] <= 165.0, st
    assert st["core_2bit_est_mb"] < 28.0, st
    assert st["slc_resident_28mb"] is True, st
    assert st["num_tracks"] == 2 and st["pt_sync_depth"] == 4, st
    assert st["rdma_barrier_reduction_x"] >= 6.0, st


def test_pack_ste_2bit_matches_metal4_ste() -> None:
    mx.random.seed(123)
    w = (mx.random.normal((128, 128)) * 0.08).astype(mx.bfloat16)
    w_ste = m4.ste_2bit_quant(w, 64)
    wq, sc, bi = pack_ste_2bit(w, 64)
    w_deq = mx.dequantize(wq, sc, bi, group_size=64, bits=2, dtype=mx.bfloat16)
    mx.eval(w_ste, w_deq)
    max_diff = float(mx.max(mx.abs(w_ste.astype(mx.float32) - w_deq.astype(mx.float32))).item())
    assert max_diff < 2e-3, f"2-bit STE pack mismatch: {max_diff}"

    x = (mx.random.normal((2, 8, 128)) * 0.2).astype(mx.bfloat16)
    y_ste = x @ w_ste.T
    y_qmm = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=2)
    mx.eval(y_ste, y_qmm)
    ydiff = float(mx.max(mx.abs(y_ste.astype(mx.float32) - y_qmm.astype(mx.float32))).item())
    assert ydiff < 5e-3, f"quantized_matmul mismatch vs STE: {ydiff}"


def test_tiny_qat_bake_export_reload_and_loopfill_parity() -> None:
    corpus = _synthetic_corpus(vocab_size=512, n_train=4096, n_val=1024)
    cfg = tiny_v2_config(vocab_size=512)

    with tempfile.TemporaryDirectory() as td:
        export_dir = Path(td) / "exported_tiny_v2"
        res = train_native_v2(
            corpus,
            cfg=cfg,
            steps=16,
            batch_per_node=4,
            seq_len=64,
            peak_lr=2e-3,
            qat_fraction=0.25,
            eval_windows=8,
            world_size=1,
            rank=0,
            export_dir=export_dir,
            decode_tokens=20,
            seed=11,
            use_telemetry=False,
        )

        # Verify Compute-Optimal QAT schedule ran 75% BF16 -> 25% 2-bit STE QAT
        assert res["qat_schedule"]["qat_start_step"] == 12, res["qat_schedule"]
        assert res["baked_2bit_linears"] > 0
        assert res["metal4_fused"]["fused_swiglu_layers"] > 0
        assert res["decode_benchmark"]["all_mtp4_exact_parity"] is True
        assert res["decode_benchmark"]["all_loopfill_mtp4_exact_parity"] is True

        # Verify exported HF-ready artifacts exist
        for fn in ("model.safetensors", "config.json", "vocab_map.json", "README.md"):
            assert (export_dir / fn).exists(), f"Missing {fn}"

        # Verify cold reload metrics
        exp = res["checkpoint_export"]
        assert exp["cold_reload_sec"] < 0.5, exp
        assert exp["ppl_exact_match"] is True, exp
        assert exp["reloaded_loopfill_mtp4_exact_parity"] is True, exp
        assert exp["reloaded_mtp4_exact_parity"] is True, exp

        # Explicit logit-level equality check on a second cold reload
        m1, c2b1, _, _ = load_exported_checkpoint(export_dir)
        m2, c2b2, _, _ = load_exported_checkpoint(export_dir)
        assert np.array_equal(c2b1, c2b2)
        assert any(isinstance(sub, nn.QuantizedLinear) and sub.bits == 2 for _, sub in m1.named_modules())

        inp = mx.array([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=mx.int32)
        l1, l2 = m1(inp), m2(inp)
        mx.eval(l1, l2)
        assert float(mx.max(mx.abs(l1 - l2)).item()) == 0.0

        # Direct LoopFill + MTP-4 bit-exact parity check on reloaded model
        dec = benchmark_decode_modes(m1, [[10, 20, 30, 40, 50, 60, 70, 80]], max_new_tokens=16)
        assert dec["all_mtp4_exact_parity"] is True
        assert dec["all_loopfill_mtp4_exact_parity"] is True


def test_no_hardcoded_user_or_lan_ips() -> None:
    forbidden = [re.compile("/" + "Users/" + "devin"), re.compile(r"\b192\.168\.\d+\.\d+\b")]
    for fname in ("train_native_v2_checkpoint.py", "test_native_v2_checkpoint.py"):
        txt = (ROOT / fname).read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat.search(txt) is None, f"Forbidden pattern {pat.pattern} found in {fname}"


if __name__ == "__main__":
    test_150m_config_budget()
    test_pack_ste_2bit_matches_metal4_ste()
    test_tiny_qat_bake_export_reload_and_loopfill_parity()
    test_no_hardcoded_user_or_lan_ips()
    print("ALL test_native_v2_checkpoint.py TESTS PASSED!", flush=True)
