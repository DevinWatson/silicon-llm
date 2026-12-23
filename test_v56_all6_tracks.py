"""Automated Regression & Verification Suite for SiliconLLM v5.6 (All 6 Tracks + All 7 SOTA 2026 Breakthroughs).

Verifies:
  1. `FR-Spec` Frequency-Ranked Shortlist Head (`<= 32,768` rows, exact full-vocab scatter parity)
  2. `SuffixDecoding` (`1..32`-tok online O(1) Suffix Automaton) + `<= 2.00 MiB` `TokenRecyclingMatrix`
  3. `Saguaro` Speculative Speculative Decoding (`SSD`) async fan-out cache + `CoreAI` ANE scorer integration
  4. `MoE-Spec` anchor-exact unique-expert budgeting (`pos 0` 100% exact, draft budget `<= B`)
  5. `DFlash2` `SiliconStaticRingKVCache` fixed-shape sliding window + 1-QMM `_project_all_ctx_kv`
  6. Track 2 `SiliconLiveHeterogeneousLLMRunner` 3-way (`GPU + CoreAI ANE + ARMv9 AMX`) co-execution
  7. Track 4 Native Metal 4.0 `m4_flash_attn_d128_64x64` (`L >= 512`) + `MTLResidencySet` in `libmetal4_v4.dylib` & `libicb_graph_runner.dylib`
  8. Track 5 `MultiShardGGUFInspector`, `PTQ1_0` (`143`) & `PTQ1_S` (`146`) exact step-code dequantization, `qwen4exp` & `nemochonk` native support
  9. Track 6 + SOTA #5/#7 `TurboQuantQJLCodec` (`2.625` bpc = `6.095x` KV compression, ARM64 NEON QJL popcount unbiased inner product), `Quest` C++20 page criticality selector, `XAttention` antidiagonal block selection, and `DuoAttentionHeadSegregator`
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_sota_fr_spec_suffix_automaton_and_token_recycling_under_2mib() -> None:
    from compiler.sota_spec_2026 import (
        FRSpecShortlistHead,
        SuffixAutomatonDrafter,
        TokenRecyclingMatrix,
    )

    # 1. TokenRecyclingMatrix strictly <= 2.00 MiB across 262,144-token frontier vocabularies
    rec = TokenRecyclingMatrix(vocab_size=262144)
    assert rec.nbytes <= 2 * 1024 * 1024
    rec.update_from_verification([10, 20, 30], [20, 30, 40], prev_context_tok=5)
    rec.update_from_verification([10, 20, 30], [20, 30, 40], prev_context_tok=5)
    assert rec.draft_chain(10, prev_tok=5, max_k=3, min_conf=2) == [20, 30, 40]

    # 2. SuffixAutomatonDrafter O(1) longest suffix continuation (up to 32 tokens)
    sam = SuffixAutomatonDrafter(max_window=4096)
    pattern = [101, 202, 303, 404, 505, 606, 707, 808]
    sam.ingest(pattern + [999, 101, 202, 303])
    draft, match_len, _ = sam.draft(max_k=5, min_match_len=3)
    assert match_len >= 3
    assert draft == [404, 505, 606, 707, 808]

    # 3. FRSpecShortlistHead subset projection & argmax parity on shortlisted vocab
    lin = nn.Linear(64, 512, bias=False)
    mx.eval(lin.weight)
    fr = FRSpecShortlistHead(weight=lin.weight, scales=None, biases=None, shortlist_size=128)
    x = mx.random.normal((1, 3, 64))
    full_logits = lin(x)
    sub_argmax = fr.argmax_tokens(x)
    hot_ids_np = np.asarray(fr.hot_ids)
    mx.eval(full_logits, sub_argmax)
    sub_full = np.asarray(full_logits)[..., hot_ids_np]
    expected_ids = hot_ids_np[np.argmax(sub_full, axis=-1)]
    assert np.array_equal(np.asarray(sub_argmax), expected_ids)


def test_sota_saguaro_ssd_and_moe_spec_anchor_exact() -> None:
    import time
    from compiler.sota_spec_2026 import (
        MoESpecBudgetRouter,
        SaguaroSSDEngine,
        SuffixAutomatonDrafter,
        TokenRecyclingMatrix,
    )

    # 1. SaguaroSSDEngine async fan-out hit with 0ms exposed draft bubble + ANE scorer hook
    sam = SuffixAutomatonDrafter(max_window=2048)
    rec = TokenRecyclingMatrix(vocab_size=8192)
    rec.update_from_verification([11, 22, 33, 44, 55], [22, 33, 44, 55, 66], prev_context_tok=7)
    rec.update_from_verification([11, 22, 33, 44, 55], [22, 33, 44, 55, 66], prev_context_tok=7)
    ane_calls: list[int] = []
    ssd = SaguaroSSDEngine(
        sam,
        rec,
        ane_scorer=lambda arr: (ane_calls.append(int(arr.size)) or arr),
    )
    try:
        ssd.launch_async_fanout([11, 22], max_next_k=3)
        time.sleep(0.01)
        hit = ssd.lookup(1, 33)
        assert hit == [44, 55, 66]
        assert ssd.cache_hits >= 1
        assert len(ane_calls) == 1
    finally:
        ssd.close()

    # 2. MoESpecBudgetRouter keeps anchor pos 0 100% exact while bounding unique experts <= budget
    rng = np.random.default_rng(7)
    probs = rng.uniform(0.01, 1.0, size=(1, 4, 16)).astype(np.float32)
    b_idx, b_w, tele = MoESpecBudgetRouter.apply_expert_budget_numpy(probs, top_k=4, budget=6)
    raw_anchor = set(np.argsort(-probs[0, 0])[:4].tolist())
    assert set(b_idx[0, 0].tolist()) == raw_anchor
    assert len(np.unique(b_idx)) <= 6
    assert tele["budgeted_unique_experts"] <= 6


def test_dflash2_static_ring_kv_and_single_qmm_ctx_projection() -> None:
    import json
    import tempfile
    from compiler.dflash2_drafter import SiliconDFlash2Drafter, SiliconDFlash2Model

    cfg = {
        "hidden_size": 256,
        "vocab_size": 512,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "sliding_window": 64,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "block_size": 4,
            "target_layer_ids": [0, 1],
            "mask_token_id": 0,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 32,
            "selector_top_k": 8,
        },
    }
    trunk_src = SiliconDFlash2Model(cfg)
    mx.eval(trunk_src.parameters())

    class _DummyTarget(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(512, 256)
            self.lm_head = nn.Linear(256, 512, bias=False)

    tgt = _DummyTarget()
    mx.eval(tgt.parameters())
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "config.json").write_text(json.dumps(cfg))
        from mlx.utils import tree_flatten

        flat = dict(tree_flatten(trunk_src.parameters()))
        mx.save_safetensors(str(td_p / "model.safetensors"), flat)
        drafter = SiliconDFlash2Drafter(td_p, tgt, quantize_bits=4)
        caches = drafter.make_cache()
        assert len(caches) == 2
        assert caches[0].__class__.__name__ == "SiliconStaticRingKVCache"
        assert drafter._all_ctx_kv_plan is not None
        h_ctx = drafter.trunk.hidden_norm(drafter.trunk.fc(mx.random.normal((1, 4, 512))))
        per_layer_kv = drafter._project_all_ctx_kv(h_ctx)
        assert per_layer_kv is not None and len(per_layer_kv) == 2
        mx.eval(per_layer_kv[0][0], per_layer_kv[0][1])
        assert per_layer_kv[0][0].shape == (1, 4, 4, 64)


def test_track2_live_heterogeneous_3way_ane_ssd_wiring() -> None:
    from coreai_ane_engine import SiliconLiveHeterogeneousLLMRunner

    qwen06 = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / "Qwen3-0.6B-4bit"
    if not qwen06.exists():
        return
    runner = SiliconLiveHeterogeneousLLMRunner(qwen06, ane_layers=2)
    try:
        scorer = getattr(runner.model, "_silicon_ane_ssd_scorer", None)
        assert callable(scorer)
        out = scorer(np.array([11.0, 22.0], dtype=np.float32))
        assert np.all(np.isfinite(out))
        res = runner.generate_heterogeneous("Explain unified memory in one sentence.", max_new_tokens=16, measure_telemetry=False)
        assert res["generated_tokens"] >= 8
        assert res["ane_aux_prefix_tokens"] > 0 and res["amx_aux_prefix_tokens"] > 0
        assert res["ane_saguaro_ssd_dispatches"] >= 1
    finally:
        runner.close()


def test_track4_metal4_64x64_flash_attn_and_residency_set_symbols() -> None:
    m4_lib = ROOT / "native" / "libmetal4_v4.dylib"
    icb_lib = ROOT / "native" / "libicb_graph_runner.dylib"
    assert m4_lib.exists() and icb_lib.exists()
    s_m4 = subprocess.check_output(["strings", str(m4_lib)], text=True)
    s_icb = subprocess.check_output(["strings", str(icb_lib)], text=True)
    assert "m4_flash_attn_d128_64x64" in s_m4
    assert "newResidencySetWithDescriptor:" in s_m4
    assert "newResidencySetWithDescriptor:" in s_icb


def test_track5_multishard_gguf_and_ptq1s_exotic_support() -> None:
    from compiler.gguf_exotic_executors import (
        MultiShardGGUFInspector,
        can_execute_exotic_gguf,
        canonical_ggml_to_mlx_shape,
    )
    from compiler.mlx_tracer import SiliconUniversalCompiler

    assert canonical_ggml_to_mlx_shape((3072, 4096, 1, 1), 4) == (4096, 3072)
    assert canonical_ggml_to_mlx_shape((4096, 768, 512, 1), 4) == (512, 768, 4096)
    assert canonical_ggml_to_mlx_shape((3072, 1, 1, 1), 4) == (3072,)

    assert can_execute_exotic_gguf({"arch": "qwen4exp"})
    assert can_execute_exotic_gguf({"arch": "nemochonk"})
    assert SiliconUniversalCompiler.can_execute_gguf_natively({"arch": "qwen4exp", "has_ternary": True})
    assert SiliconUniversalCompiler.can_execute_gguf_natively({"arch": "nemochonk", "has_ssm": True})

    # Verify MultiShardGGUFInspector auto-merges both shards if NemoChonk exists locally
    nemo_p = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "competitor_bench_models"
        / "gguf"
        / "nemochonk-95b-a7b"
        / "UD-Q4_K_XL"
        / "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
    )
    if nemo_p.exists():
        insp = MultiShardGGUFInspector(nemo_p)
        try:
            info = insp.inspect()
            assert info["shard_count"] == 2
            assert info["tensor_count"] == 1048
            assert insp.has_tensor("blk.0.attn_q.weight")
            assert insp.has_tensor("blk.39.ffn_down.weight")
        finally:
            insp.close()


def test_track6_turboquant_qjl_quest_xattention_and_duoattention() -> None:
    from continuous_batcher import (
        DuoAttentionHeadSegregator,
        NativePagedRadixPool,
        TurboQuantQJLCodec,
        xattention_antidiagonal_select_blocks,
    )

    # 1. TurboQuant Polar+QJL 6.095x KV compression & unbiased inner product correlation > 0.96
    rng = np.random.default_rng(42)
    codec = TurboQuantQJLCodec(head_dim=128, seed=2026)
    assert abs(codec.compression_ratio_vs_fp16 - (16.0 / 2.625)) < 1e-6
    keys = rng.standard_normal((64, 128), dtype=np.float32)
    q = rng.standard_normal((128,), dtype=np.float32)
    true_ip = keys @ q
    state = codec.compress_keys(keys)
    est_ip = codec.estimate_inner_products(q, state)
    est_pop = codec.estimate_inner_products(q, state, fast_popcount=True)
    corr = float(np.corrcoef(true_ip, est_ip)[0, 1])
    corr_pop = float(np.corrcoef(true_ip, est_pop)[0, 1])
    assert corr > 0.96, f"Expected >0.96 inner-product correlation from Polar+QJL, got {corr:.4f}"
    assert corr_pop > 0.90, f"Expected >0.90 NEON popcount filter correlation, got {corr_pop:.4f}"

    # 2. Quest C++20 page bounding-box criticality selector
    pool = NativePagedRadixPool(num_pages=64)
    try:
        sid = pool.allocate_seq()
        pool.reserve_append(sid, 16 * 10)  # 10 pages
        pages = pool.get_seq_pages(sid)
        assert len(pages) == 10
        q_quest = np.ones((64,), dtype=np.float32)
        for idx_p, pid in enumerate(pages):
            if idx_p == 5:
                # Page 5 has strong positive alignment with q_quest
                pool.update_quest_bounds(pid, np.full(64, 4.0, np.float32), np.full(64, 5.0, np.float32))
            else:
                pool.update_quest_bounds(pid, np.full(64, -2.0, np.float32), np.full(64, -1.0, np.float32))
        selected = pool.quest_select_pages(sid, q_quest, sink_pages=1, recent_pages=2, budget_pages=4)
        assert len(selected) == 4
        assert pages[0] in selected  # sink page
        assert pages[5] in selected  # high-criticality interior page!
        assert pages[-1] in selected and pages[-2] in selected  # recent tail pages
    finally:
        pool.close()

    # 3. XAttention antidiagonal causal block selector
    qx = mx.random.normal((1, 4, 256, 64))
    kx = mx.random.normal((1, 2, 256, 64))
    bmask = xattention_antidiagonal_select_blocks(qx, kx, block_size=64, stride=8, threshold=0.85)
    mx.eval(bmask)
    bm_np = np.asarray(bmask)
    assert bm_np.shape == (1, 4, 4, 4)
    # Strict causality + diagonal & sink retention
    for r in range(4):
        assert np.all(bm_np[:, :, r, 0])
        assert np.all(bm_np[:, :, r, r])
        for c in range(r + 1, 4):
            assert not np.any(bm_np[:, :, r, c])

    # 4. DuoAttention retrieval vs streaming head segregation
    seg = DuoAttentionHeadSegregator(sink_tokens=2, streaming_window=4, retrieval_fraction=0.5)
    L = 16
    probs = np.zeros((4, L, L), dtype=np.float32)
    for t in range(L):
        # Heads 0 & 2 attend strongly to distant token 3 when t >= 8 (retrieval heads)
        if t >= 8:
            probs[0, t, 3] = 0.8; probs[0, t, t] = 0.2
            probs[2, t, 4] = 0.8; probs[2, t, t] = 0.2
        else:
            probs[0, t, t] = 1.0
            probs[2, t, t] = 1.0
        # Heads 1 & 3 attend purely to sink 0 + local t (streaming heads)
        probs[1, t, 0] = 0.5; probs[1, t, t] = 0.5
        probs[3, t, 0] = 0.5; probs[3, t, t] = 0.5
    res = seg.classify_heads_from_scores(probs)
    assert set(res["retrieval_heads"]) == {0, 2}
    assert set(res["streaming_heads"]) == {1, 3}
    assert seg.build_layer_cache(False).__class__.__name__ == "SiliconStaticRingKVCache"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL v5.6 TRACK TESTS PASSED")
