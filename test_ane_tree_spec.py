"""Lightweight unit tests for Track 1: Async 16-Core ANE Bridge + Speculative Tree Verification.

Runs strictly under <2 GiB UMA and <15s locally (Phase 1 safe):
  1. Legacy + Async + Batched (S=4) `libane_eagle.dylib` C ABI & ANE-vs-GPU FP16 parity
  2. True concurrent async GCD ANE execution (`ane_wait_ms < ane_ms`)
  3. `generate_tree_spec_b1` (M=24, 32, 48) 100% bit-exact lossless greedy parity & KV compaction
  4. `TreeVerifySession` hand-crafted branching tree + non-contiguous KV gather/scatter parity
  5. End-to-end `decode_ane_tree_overlap` (async ANE + Metal 4 GPU) 100% lossless greedy parity
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import sys
import time

import mlx.core as mx
from mlx_lm import load
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_3xtb5_hillclimb import MODELS_CACHE, RESULTS_DIR, _free_all
from cpp_engine import NativeSiliconEngine
from eagle_ane_tree import (
    ANEAsyncEagleRuntime,
    EagleANETreeHead,
    decode_ane_tree_overlap,
    export_eagle_tree_head_to_ane,
)


def test_ane_bridge_sync_batch_async() -> None:
    print("[1/4] Testing libane_eagle.dylib (legacy + S=1 + S=4 batch + async GCD overlap)...", flush=True)
    H, D = 256, 128
    mx.random.seed(123)
    head = EagleANETreeHead(H, bottleneck=D)
    head.set_dtype(mx.float16)
    mx.eval(head.parameters())

    out_dir = RESULTS_DIR / "ane_eagle_unit_test"
    ml_s1 = export_eagle_tree_head_to_ane(head, out_dir, seq_len=1)
    ml_s4 = export_eagle_tree_head_to_ane(head, out_dir, seq_len=4)

    # 1a. Legacy C ABI backward compatibility
    lib = ct.CDLL(str(ROOT / "native" / "libane_eagle.dylib"))
    lib.ane_model_load.argtypes = [ct.c_char_p, ct.c_int]
    lib.ane_model_load.restype = ct.c_void_p
    lib.ane_model_predict_fp16.argtypes = [
        ct.c_void_p, ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int,
        ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int,
    ]
    lib.ane_model_predict_fp16.restype = ct.c_int
    lib.ane_model_free.argtypes = [ct.c_void_p]
    lib.ane_model_free.restype = None

    rng = np.random.default_rng(9)
    x1 = rng.standard_normal((2 * H, 1)).astype(np.float16)
    y_leg = np.empty((H, 1), dtype=np.float16)
    h_leg = lib.ane_model_load(str(ml_s1).encode("utf-8"), 1)
    assert h_leg, "legacy ane_model_load failed"
    rc = lib.ane_model_predict_fp16(
        h_leg, b"x", x1.ctypes.data_as(ct.c_void_p), 2 * H, 1,
        b"y", y_leg.ctypes.data_as(ct.c_void_p), H, 1,
    )
    assert rc == 0, f"legacy predict failed: rc={rc}"
    lib.ane_model_free(h_leg)

    # 1b. Batched S=4 ANE vs MLX FP16 parity
    ane1 = ANEAsyncEagleRuntime(ml_s1, compute_units=1)
    ane4 = ANEAsyncEagleRuntime(ml_s4, compute_units=1)
    y_new1 = ane1.step_batch(x1, c_out=H)
    assert np.array_equal(y_leg, y_new1), "legacy ABI and eagle ABI must be bit-identical"

    x4 = rng.standard_normal((2 * H, 4)).astype(np.float16)
    y4_sync = ane4.step_batch(x4, c_out=H)
    gpu4 = head.forward_normed(mx.array(x4.T, dtype=mx.float16)).astype(mx.float32)
    mx.eval(gpu4)
    max_err = float(np.max(np.abs(np.array(gpu4) - y4_sync.T.astype(np.float32))))
    assert max_err < 0.05, f"ANE vs GPU FP16 error too large: {max_err}"

    # 1c. True non-blocking async execution on GCD worker queue
    for _ in range(5):
        ane4.step_batch(x4, c_out=H)
    ane4.submit_async(x4, c_out=H)
    time.sleep(0.005)  # simulate concurrent GPU work
    y4_async, ane_ms, wait_ms = ane4.wait_async()
    assert np.array_equal(y4_sync, y4_async), "async ANE output must match sync bit-for-bit"
    assert wait_ms < 1.0, f"expected near-zero wait after 5ms overlap, got wait_ms={wait_ms:.3f}"
    print(f"  PASS: max_err={max_err:.5f}, async ane_ms={ane_ms:.3f}ms, wait_ms={wait_ms:.4f}ms", flush=True)
    ane1.close()
    ane4.close()


def test_tree_spec_and_session_parity() -> None:
    print("[2/4] Loading Llama-3.2-1B-Instruct-4bit (~680 MB) for tree parity tests...", flush=True)
    m_path = MODELS_CACHE / "Llama-3.2-1B-Instruct-4bit"
    if not m_path.exists():
        raise FileNotFoundError(f"Missing {m_path}")
    target_m, tok = load(str(m_path))
    draft_m, _ = load(str(m_path))
    # Perturb draft slightly so branches diverge and force non-contiguous KV compaction
    mx.random.seed(0)
    for ly in draft_m.model.layers:
        dp = ly.mlp.down_proj
        dp.scales = (dp.scales * (1.0 + 0.08 * mx.random.normal(dp.scales.shape))).astype(dp.scales.dtype)
    mx.eval(draft_m.parameters())

    eng = NativeSiliconEngine(target_m)
    deng = NativeSiliconEngine(draft_m)
    prompt = tok.encode("Explain how speculative tree decoding preserves exact greedy output across branched drafts:")
    ref_ids, _ = eng.generate_greedy_b1(prompt, max_new_tokens=64)

    # 2. C++ generate_tree_spec_b1 at M=24, 32, 48
    for (M, D, b, w) in ((24, 8, 4, 4), (32, 10, 4, 4), (48, 12, 4, 6)):
        ids, st = eng.generate_tree_spec_b1(
            deng, prompt, max_new_tokens=64, max_nodes=M, max_depth=D, branch=b, width=w
        )
        assert ids == ref_ids, f"Tree M={M} diverged from L=1 greedy!"
        assert st["branching_sweeps"] > 0, f"Expected branching sweeps for M={M}"
        assert st["max_tree_nodes_seen"] >= M - 2, f"Expected ~{M} nodes, saw {st['max_tree_nodes_seen']}"
        print(
            f"  PASS tree M={M}: exact_parity=True | {st['tokens_per_deep_sweep']:.2f} tok/sw | "
            f"mean_nodes={st['mean_tree_nodes']:.1f} | branching={st['branching_sweeps']}/{st['tree_sweeps']}",
            flush=True,
        )

    # 3. Hand-crafted non-contiguous branching tree via TreeVerifySession
    print("[3/4] Testing TreeVerifySession non-contiguous winning branch KV compaction...", flush=True)
    sess = eng.tree_session(max_ctx=512)
    cur, _ = sess.prefill(prompt)
    out = [cur]
    idx = 0
    while len(out) < 40:
        # Place the true next token on a non-contiguous right branch (node 3 -> node 6) to stress gather/scatter!
        t1 = ref_ids[idx + 1] if idx + 1 < len(ref_ids) else 10
        t2 = ref_ids[idx + 2] if idx + 2 < len(ref_ids) else 11
        toks = [cur, (t1 + 7) % 1000, (t1 + 13) % 1000, t1, 5, 6, t2]
        pars = [-1, 0, 0, 0, 1, 2, 3]
        sess.submit(toks, pars)
        acc_toks, acc_nodes, _ = sess.wait()
        assert acc_nodes[0] == 0
        if idx + 1 < len(ref_ids):
            assert 3 in acc_nodes, f"Expected right-branch node 3 accepted, got {acc_nodes}"
        for t in acc_toks:
            if len(out) < 40:
                out.append(t)
        idx += len(acc_toks)
        cur = acc_toks[-1]
    sess.close()
    assert out == ref_ids[:40], "TreeVerifySession non-contiguous compaction diverged from L=1!"
    print("  PASS: TreeVerifySession non-contiguous right-branch compaction 100% bit-exact!", flush=True)

    # 4. End-to-end live Async ANE + Metal 4 GPU overlap on Llama-3.2-1B
    print("[4/4] Testing end-to-end decode_ane_tree_overlap (async ANE + Metal 4 GPU)...", flush=True)
    H = int(target_m.args.hidden_size)
    mx.random.seed(7)
    tiny_head = EagleANETreeHead(H, bottleneck=256)
    tiny_head.set_dtype(mx.float16)
    mx.eval(tiny_head.parameters())
    ckpt_dir = RESULTS_DIR / "ane_eagle_unit_test_1b"
    ane_s1 = ANEAsyncEagleRuntime(export_eagle_tree_head_to_ane(tiny_head, ckpt_dir, seq_len=1), compute_units=1)
    ane_s4 = ANEAsyncEagleRuntime(export_eagle_tree_head_to_ane(tiny_head, ckpt_dir, seq_len=4), compute_units=1)

    seq_ids, seq_st = decode_ane_tree_overlap(
        target_m, eng, ane_s1, ane_s4, prompt, max_new_tokens=32, branch=4, depth=2, async_overlap=False
    )
    ov_ids, ov_st = decode_ane_tree_overlap(
        target_m, eng, ane_s1, ane_s4, prompt, max_new_tokens=32, branch=4, depth=2, async_overlap=True
    )
    assert seq_ids == ref_ids[:32], "Sequential ANE tree decode diverged from L=1!"
    assert ov_ids == ref_ids[:32], "Async-overlapped ANE tree decode diverged from L=1!"
    assert ov_st["ane_async_ms"] > 0.0, "Expected async ANE dispatches"
    print(
        f"  PASS ANE+GPU overlap: exact_parity=True | ane_async_ms={ov_st['ane_async_ms']:.2f}ms | "
        f"ane_wait_ms={ov_st['ane_wait_ms']:.3f}ms | hidden={ov_st['ane_overlap_hidden_pct']:.1f}%",
        flush=True,
    )
    ane_s1.close()
    ane_s4.close()
    del eng, deng, target_m, draft_m
    _free_all()


if __name__ == "__main__":
    test_ane_bridge_sync_batch_async()
    test_tree_spec_and_session_parity()
    print("\nALL TRACK 1 UNIT TESTS PASSED (100% bit-exact lossless parity)!", flush=True)
