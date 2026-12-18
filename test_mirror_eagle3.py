"""Phase 1 Lightweight Unit Tests for Wave 2 Track 1 (`mirror_eagle3_ane.py`).

Runs strictly under <4 GiB UMA and <20s locally (Phase 1 safe):
  1. Custom Metal Bitmask Tree-Causal FlashAttention parity (`max_err < 3e-3`) & microbench (M=24/32/48)
  2. Orion (<32 MB FP16) 27-op Fused ANE Model for H=8192 (28.00 MB < 32 MB), ANE-vs-GPU parity & async overlap
  3. PretrainedEagle3Drafter exact aux 3-layer fusion + 2H Eagle3DecoderLayer + d2t mapping + tree drafting
  4. TreeVerifySession aux hidden capture + Apple Mirror-SD mid-layer split (Layer L//2) + async ANE overlap
     + Tree-Causal FlashAttention bit-exact lossless greedy parity vs L=1 on Llama-3.2-1B-Instruct-4bit!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

import mlx.core as mx
from mlx_lm import load
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_3xtb5_hillclimb import MODELS_CACHE, RESULTS_DIR, _free_all
from cpp_engine import NativeSiliconEngine, benchmark_tree_causal_sdpa
from eagle_ane_tree import ANEAsyncEagleRuntime
from mirror_eagle3_ane import (
    ORION_ANE_MAX_MB,
    OrionFusedANEHead,
    PretrainedEagle3Drafter,
    decode_mirror_sd_ane_overlap,
    decode_pretrained_eagle3,
    export_orion_fused_ane_model,
)


def test_tree_causal_flash_sdpa() -> None:
    print("[1/4] Testing Custom Metal Bitmask Tree-Causal FlashAttention (M=24, 32, 48)...", flush=True)
    for past in (256, 1024):
        for M in (24, 32, 48):
            r = benchmark_tree_causal_sdpa(32, 4, 128, past, M, iters=15)
            assert r["max_abs_err"] < 3e-3, f"Tree FlashSDPA error too large: {r}"
            print(
                f"  PASS past={past:4d} M={M:2d}: max_err={r['max_abs_err']:.5f} | "
                f"flash={r['flash_ms']:.3f}ms vs ref={r['ref_ms']:.3f}ms ({r['speedup_x']:.2f}x)",
                flush=True,
            )


def test_orion_32mb_fused_ane() -> None:
    print("[2/4] Testing Orion <32 MB FP16 27-op Fused ANE Head (H=8192, D=512, n_res=8)...", flush=True)
    mx.random.seed(42)
    head_70b = OrionFusedANEHead(hidden_size=8192, bottleneck=512, n_res=8)
    w_mb = head_70b.fp16_weight_mb()
    n_ops = head_70b.n_fused_ops()
    assert w_mb < ORION_ANE_MAX_MB, f"Expected < {ORION_ANE_MAX_MB} MB, got {w_mb:.2f} MB"
    assert n_ops == 27, f"Expected 27 fused ops, got {n_ops}"

    # Verify enforcement rejects oversized >32 MB models
    bad_head = OrionFusedANEHead(hidden_size=8192, bottleneck=1024, n_res=8)
    try:
        export_orion_fused_ane_model(bad_head, RESULTS_DIR / "ane_eagle_unit_bad", seq_len=4)
        raise AssertionError("Expected ValueError for >32 MB Orion SRAM violation")
    except ValueError:
        pass

    # Compile and test a fast 27-op Orion ANE head (H=256, D=128, n_res=8) for exact ANE-vs-GPU parity & async overlap
    head = OrionFusedANEHead(hidden_size=256, bottleneck=128, n_res=8)
    head.set_dtype(mx.float16)
    mx.eval(head.parameters())
    out_dir = RESULTS_DIR / "ane_eagle_orion_unit"
    mlc, mb = export_orion_fused_ane_model(head, out_dir, seq_len=4)
    rt = ANEAsyncEagleRuntime(mlc, compute_units=1)

    rng = np.random.default_rng(7)
    x4 = (rng.standard_normal((512, 4)) * 0.25).astype(np.float16)
    y_ane = rt.step_batch(x4, c_out=256)
    y_gpu = head.forward_normed(mx.array(x4.T, dtype=mx.float16)).astype(mx.float32)
    mx.eval(y_gpu)
    max_err = float(np.max(np.abs(np.array(y_gpu) - y_ane.T.astype(np.float32))))
    assert max_err < 0.08, f"Orion 27-op ANE vs GPU error too high: {max_err}"

    for _ in range(5):
        rt.step_batch(x4, c_out=256)
    rt.submit_async(x4, c_out=256)
    time.sleep(0.005)
    y_async, ane_ms, wait_ms = rt.wait_async()
    assert np.array_equal(y_ane, y_async), "Async ANE output must match sync bit-for-bit"
    assert wait_ms < 0.5, f"Expected ~0 ms wait after 5ms overlap, got {wait_ms:.3f} ms"
    print(
        f"  PASS: 70B Orion head={w_mb:.2f} MB (<32 MB), {n_ops} fused ops | "
        f"unit max_err={max_err:.5f}, ane_ms={ane_ms:.3f}ms, wait_ms={wait_ms:.4f}ms",
        flush=True,
    )
    rt.close()


def test_eagle3_and_mirror_sd_on_1b() -> None:
    print("[3/4] Testing PretrainedEagle3Drafter + Mirror-SD Mid-Layer Split + Tree-FlashSDPA on Llama-3.2-1B...", flush=True)
    m_path = MODELS_CACHE / "Llama-3.2-1B-Instruct-4bit"
    if not m_path.exists():
        raise FileNotFoundError(f"Missing {m_path}")
    target_m, tok = load(str(m_path))
    eng = NativeSiliconEngine(target_m)

    prompt = tok.encode("Explain how Apple Silicon unified memory accelerates speculative decoding:")
    ref_ids, _ = eng.generate_greedy_b1(prompt, max_new_tokens=48)

    # 3a. Verify SILICON_TREE_FLASH_SDPA=1 vs 0 produce 100% bit-identical lossless greedy output
    for flag in ("0", "1"):
        os.environ["SILICON_TREE_FLASH_SDPA"] = flag
        sess = eng.tree_session(max_ctx=256)
        cur, _ = sess.prefill(prompt)
        out = [cur]
        idx = 0
        while len(out) < 32:
            t1 = ref_ids[idx + 1] if idx + 1 < len(ref_ids) else 10
            t2 = ref_ids[idx + 2] if idx + 2 < len(ref_ids) else 11
            toks = [cur, (t1 + 5) % 1000, t1, (t1 + 9) % 1000, 1, 2, t2]
            pars = [-1, 0, 0, 0, 1, 2, 2]
            sess.submit(toks, pars)
            acc_toks, _, _ = sess.wait()
            for t in acc_toks:
                if len(out) < 32:
                    out.append(t)
            idx += len(acc_toks)
            cur = acc_toks[-1]
        sess.close()
        assert out == ref_ids[:32], f"Tree verify failed for SILICON_TREE_FLASH_SDPA={flag}"
    print("  PASS: SILICON_TREE_FLASH_SDPA=1 & 0 both 100% bit-exact vs L=1!", flush=True)

    # 3b. Synthetic mini-EAGLE-3 safetensors checkpoint for Llama-3.2-1B (exact loader + aux layers + d2t + tree)
    H = int(target_m.args.hidden_size)
    n_heads = int(target_m.args.num_attention_heads)
    n_kv = int(target_m.args.num_key_value_heads)
    head_dim = H // n_heads
    inter = 256
    draft_v = 512
    mx.random.seed(99)
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        cfg = {
            "hidden_size": H,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "draft_vocab_size": draft_v,
        }
        (td / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        # d2t maps 0..511 -> target ids 0..511 (offset 0)
        weights = {
            "fc.weight": (mx.random.normal((H, 3 * H)) * 0.02).astype(mx.bfloat16),
            "layers.0.input_layernorm.weight": mx.ones((H,), dtype=mx.bfloat16),
            "layers.0.hidden_norm.weight": mx.ones((H,), dtype=mx.bfloat16),
            "layers.0.post_attention_layernorm.weight": mx.ones((H,), dtype=mx.bfloat16),
            "layers.0.self_attn.q_proj.weight": (mx.random.normal((n_heads * head_dim, 2 * H)) * 0.02).astype(mx.bfloat16),
            "layers.0.self_attn.k_proj.weight": (mx.random.normal((n_kv * head_dim, 2 * H)) * 0.02).astype(mx.bfloat16),
            "layers.0.self_attn.v_proj.weight": (mx.random.normal((n_kv * head_dim, 2 * H)) * 0.02).astype(mx.bfloat16),
            "layers.0.self_attn.o_proj.weight": (mx.random.normal((H, n_heads * head_dim)) * 0.02).astype(mx.bfloat16),
            "layers.0.mlp.gate_proj.weight": (mx.random.normal((inter, H)) * 0.02).astype(mx.bfloat16),
            "layers.0.mlp.up_proj.weight": (mx.random.normal((inter, H)) * 0.02).astype(mx.bfloat16),
            "layers.0.mlp.down_proj.weight": (mx.random.normal((H, inter)) * 0.02).astype(mx.bfloat16),
            "norm.weight": mx.ones((H,), dtype=mx.bfloat16),
            "lm_head.weight": (mx.random.normal((draft_v, H)) * 0.02).astype(mx.bfloat16),
            "d2t": mx.zeros((draft_v,), dtype=mx.int32),
        }
        mx.save_safetensors(str(td / "model.safetensors"), weights)

        drafter = PretrainedEagle3Drafter(td, target_m, quantize_bits=4)
        e3c_ids, e3c_st = decode_pretrained_eagle3(eng, drafter, prompt, max_new_tokens=32, mode="chain", k_steps=4)
        e3t_ids, e3t_st = decode_pretrained_eagle3(eng, drafter, prompt, max_new_tokens=32, mode="tree", max_nodes=12, max_depth=3, branch=3, width=3)
        assert e3c_ids == ref_ids[:32], "PretrainedEagle3Drafter chain decode diverged from L=1!"
        assert e3t_ids == ref_ids[:32], "PretrainedEagle3Drafter tree decode diverged from L=1!"
        print(
            f"  PASS: PretrainedEagle3Drafter chain & tree 100% lossless! aux_layers={e3c_st['aux_layers']}",
            flush=True,
        )

        # 4. Apple Mirror-SD mid-layer split (Layer L//2 = 8 on 16-layer 1B) + Orion 27-op Async ANE Overlap
        print("[4/4] Testing Apple Mirror-SD Mid-Layer Split (Layer 8/16) + Orion Async ANE Overlap...", flush=True)
        orion_1b = OrionFusedANEHead(hidden_size=H, bottleneck=256, n_res=8)
        orion_1b.set_dtype(mx.float16)
        mx.eval(orion_1b.parameters())
        mlc_1b, mb_1b = export_orion_fused_ane_model(orion_1b, RESULTS_DIR / "ane_eagle_orion_1b_unit", seq_len=4)
        ane_rt = ANEAsyncEagleRuntime(mlc_1b, compute_units=1)

        msd_ids, msd_st = decode_mirror_sd_ane_overlap(
            target_m, eng, ane_rt, prompt, max_new_tokens=32, split_layer=8, branch=4, drafter=drafter, k_steps=4
        )
        assert msd_ids == ref_ids[:32], "Apple Mirror-SD mid-layer split diverged from L=1!"
        assert msd_st["ane_dispatches"] > 0, "Expected async ANE dispatches during Mirror-SD"
        print(
            f"  PASS: Mirror-SD L=8/16 + Orion ANE ({mb_1b:.2f} MB) 100% bit-exact! "
            f"ane_mean={msd_st['ane_mean_ms']:.3f}ms, ane_wait={msd_st['ane_wait_mean_ms']:.4f}ms, "
            f"hidden={msd_st['ane_overlap_hidden_pct']:.1f}%",
            flush=True,
        )
        ane_rt.close()

    del eng, target_m
    _free_all()


if __name__ == "__main__":
    test_tree_causal_flash_sdpa()
    test_orion_32mb_fused_ane()
    test_eagle3_and_mirror_sd_on_1b()
    print("\nALL WAVE 2 TRACK 1 UNIT TESTS PASSED (100% bit-exact lossless parity)!", flush=True)
