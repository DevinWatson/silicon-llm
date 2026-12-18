"""Unit tests for SiliconNativeLM v2 (Parallel Track PT D=4, LoopFill, Compute-Optimal QAT, LGlobal MoE)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon_native_v2 import (  # noqa: E402
    ComputeOptimalQATSchedule,
    QATLinearV2,
    SiliconNativeLMv2,
    SiliconNativeV2Config,
    bake_qat_weights_v2,
    compute_coactivation_metrics,
    compute_moe_balance_loss,
    rdma_barriers_v2,
    set_model_qat,
)


def _tiny_v2_cfg(**overrides) -> SiliconNativeV2Config:
    kw = dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_prelude_layers=4,
        num_core_layers=4,
        core_loops=3,
        num_coda_layers=4,
        num_tracks=2,
        pt_sync_depth=4,
        mtp_heads=4,
        use_2bit_qat=False,
        use_coarse_moe=False,
    )
    kw.update(overrides)
    return SiliconNativeV2Config(**kw)


def test_parallel_track_d4_barrier_count_and_gradient_flow() -> None:
    """Prove PT D=4 barrier count (2L -> L/D = 8x reduction) and full gradient flow."""
    cfg = _tiny_v2_cfg(num_prelude_layers=4, num_core_layers=4, core_loops=3, num_coda_layers=4, pt_sync_depth=4)
    # Effective depth = 4 + 4*3 + 4 = 20 layers -> Standard Sequential = 40 barriers, PT D=4 = 5 barriers (8x fewer!)
    assert cfg.effective_depth == 20
    assert rdma_barriers_v2(cfg) == 5
    assert (2 * cfg.effective_depth) / rdma_barriers_v2(cfg) == 8.0

    # Check 80-layer 70B scale: D=4 -> 20 barriers (8x fewer vs 160), D=8 -> 10 barriers (16x fewer vs 160)
    cfg_70b_d4 = SiliconNativeV2Config(num_prelude_layers=80, num_core_layers=0, core_loops=1, num_coda_layers=0, pt_sync_depth=4)
    cfg_70b_d8 = SiliconNativeV2Config(num_prelude_layers=80, num_core_layers=0, core_loops=1, num_coda_layers=0, pt_sync_depth=8)
    assert rdma_barriers_v2(cfg_70b_d4) == 20
    assert rdma_barriers_v2(cfg_70b_d8) == 10

    mx.random.seed(42)
    model = SiliconNativeLMv2(cfg)
    mx.eval(model.parameters())

    # Runtime barrier counter must match rdma_barriers_v2(cfg) exactly
    counter = [0]
    x = mx.array([[1, 5, 12, 33, 7, 9, 2, 14]], dtype=mx.int32)
    h = model.forward_hidden(x, barrier_counter=counter)
    mx.eval(h)
    assert h.shape == (1, 8, cfg.hidden_size)
    assert counter[0] == rdma_barriers_v2(cfg) == 5

    # Gradient flow through all tracks, sync projections, and looped core AdaRMSNorm
    def loss_fn(m, toks):
        tot, _, _ = m.loss_with_mtp_and_moe(toks, mtp_weight=0.35, shallow_exit_weight=0.1)
        return tot

    tokens = mx.random.randint(0, cfg.vocab_size, (2, 17), dtype=mx.int32)
    loss, grads = nn.value_and_grad(model, loss_fn)(model, tokens)
    mx.eval(loss, grads)
    assert math.isfinite(float(loss.item()))

    flat_grads = dict(tree_flatten(grads))
    # Verify key PT sync and core loop parameters receive non-zero gradients
    sync_grad_norms = [float(mx.sum(mx.abs(v)).item()) for k, v in flat_grads.items() if "sync_" in k]
    loop_grad_norms = [float(mx.sum(mx.abs(v)).item()) for k, v in flat_grads.items() if "loop_" in k]
    assert sync_grad_norms and all(g > 0.0 for g in sync_grad_norms), sync_grad_norms
    assert loop_grad_norms and any(g > 0.0 for g in loop_grad_norms), loop_grad_norms


def test_loopfill_100pct_bit_exact_lossless_parity() -> None:
    """Prove training-free LoopFill and hybrid LoopFill+MTP match full R=3 greedy decode bit-for-bit."""
    cfg = _tiny_v2_cfg(num_prelude_layers=2, num_core_layers=4, core_loops=3, num_coda_layers=2, pt_sync_depth=4)
    mx.random.seed(123)
    model = SiliconNativeLMv2(cfg)
    mx.eval(model.parameters())

    # Test on both random prompt and structured repeating prompt (triggers suffix drafts)
    prompts = [
        [3, 17, 42, 8, 19, 55, 11, 27, 3, 17, 42, 8],
        [10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40],
    ]
    for p in prompts:
        ref_toks, _ = model.generate_greedy(p, max_new_tokens=32)
        lf_pure_toks, lf_pure_st = model.generate_loopfill(p, max_new_tokens=32, max_draft=6, use_mtp_fallback=False)
        lf_hyb_toks, lf_hyb_st = model.generate_loopfill(p, max_new_tokens=32, max_draft=6, use_mtp_fallback=True)
        mtp_toks, _ = model.generate_native_mtp(p, max_new_tokens=32)

        assert lf_pure_toks == ref_toks, f"Pure LoopFill diverged from greedy: {lf_pure_toks} != {ref_toks}"
        assert lf_hyb_toks == ref_toks, f"Hybrid LoopFill diverged from greedy: {lf_hyb_toks} != {ref_toks}"
        assert mtp_toks == ref_toks, f"Native MTP diverged from greedy: {mtp_toks} != {ref_toks}"
        assert lf_pure_st["sweeps"] <= len(ref_toks) - 1
        assert lf_hyb_st["sweeps"] <= len(ref_toks) - 1


def test_compute_optimal_qat_schedule_and_baking() -> None:
    """Verify Compute-Optimal QAT TPPB scaling, phase transition, cooldown LR, and 2-bit baking parity."""
    sched_small = ComputeOptimalQATSchedule(total_steps=400, total_tokens=4_000_000, param_bytes_2bit=4_000_000, peak_lr=2e-3)
    sched_large = ComputeOptimalQATSchedule(total_steps=400, total_tokens=400_000_000, param_bytes_2bit=4_000_000, peak_lr=2e-3)

    # Higher tokens-per-parameter-byte -> larger QAT fraction
    assert sched_large.tokens_per_param_byte > sched_small.tokens_per_param_byte
    assert sched_large.qat_fraction > sched_small.qat_fraction
    assert 0.15 <= sched_small.qat_fraction <= 0.55
    assert 0.15 <= sched_large.qat_fraction <= 0.55

    # Warmup increases LR, BF16 phase has qat_enabled == False, cooldown has qat_enabled == True & decreasing LR
    assert sched_small.lr_at(0) < sched_small.lr_at(sched_small.warmup_steps)
    assert not sched_small.qat_enabled(0)
    assert not sched_small.qat_enabled(sched_small.qat_start_step - 1)
    assert sched_small.qat_enabled(sched_small.qat_start_step)
    assert sched_small.lr_at(sched_small.qat_start_step) > sched_small.lr_at(sched_small.total_steps)

    # Model QAT toggle & bit-exact weight baking
    cfg = _tiny_v2_cfg(use_2bit_qat=False)
    mx.random.seed(7)
    model = SiliconNativeLMv2(cfg)
    mx.eval(model.parameters())

    n_on = set_model_qat(model, True)
    assert n_on > 0
    x = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    y_qat = model(x)
    mx.eval(y_qat)

    n_baked = bake_qat_weights_v2(model)
    assert n_baked == n_on
    y_baked = model(x)
    mx.eval(y_baked)

    max_diff = float(mx.max(mx.abs(y_qat - y_baked)).item())
    assert max_diff < 1e-5, f"Baked 2-bit weights differed from STE QAT forward by {max_diff}"


def test_lglobal_expert_coactivation_metrics_and_moe_grad() -> None:
    """Verify LGlobal vs LMicro loss, coactivation metric math, and MoE gradient flow."""
    # 1. Exact coactivation metric math on synthetic routing traces
    # High coactivation: every token in a sequence selects the exact same top-2 experts [3, 7]
    high_coact = mx.array(np.tile(np.array([3, 7], dtype=np.int32), (2, 16, 1)))
    m_high = compute_coactivation_metrics([high_coact], sweep_lengths=(1, 4, 8, 12))
    assert m_high["consecutive_coactivation_pct"] == 100.0
    assert m_high["unique_experts_per_sweep"]["L=8"] == 2.0
    assert m_high["unique_experts_per_sweep"]["L=12"] == 2.0

    # Zero coactivation: consecutive tokens cycle disjoint pairs (0,1), (2,3), (4,5), (6,7), ...
    disjoint = np.zeros((1, 16, 2), dtype=np.int32)
    for t in range(16):
        disjoint[0, t, 0] = (2 * t) % 16
        disjoint[0, t, 1] = (2 * t + 1) % 16
    m_low = compute_coactivation_metrics([mx.array(disjoint)], sweep_lengths=(1, 4, 8, 12))
    assert m_low["consecutive_coactivation_pct"] == 0.0
    assert m_low["unique_experts_per_sweep"]["L=8"] == 16.0

    # 2. LGlobal vs LMicro loss & end-to-end MoE gradient flow
    cfg = _tiny_v2_cfg(
        use_coarse_moe=True,
        num_experts=8,
        top_k=2,
        moe_inter_dim=128,
        moe_shared_dim=128,
        moe_balance_mode="global",
        num_prelude_layers=2,
        num_core_layers=2,
        core_loops=2,
        num_coda_layers=0,
        pt_sync_depth=2,
    )
    mx.random.seed(19)
    model = SiliconNativeLMv2(cfg)
    mx.eval(model.parameters())

    tokens = mx.random.randint(0, cfg.vocab_size, (2, 17), dtype=mx.int32)

    def loss_fn(m, toks):
        tot, _, _ = m.loss_with_mtp_and_moe(toks, mtp_weight=0.2)
        return tot

    loss, grads = nn.value_and_grad(model, loss_fn)(model, tokens)
    mx.eval(loss, grads)
    assert math.isfinite(float(loss.item()))
    flat_g = dict(tree_flatten(grads))
    router_grads = [float(mx.sum(mx.abs(v)).item()) for k, v in flat_g.items() if "router" in k]
    assert router_grads and all(g > 0.0 for g in router_grads), router_grads

    # Verify inds_sink captures expert routing indices for coactivation measurement
    inds_sink: list[mx.array] = []
    _ = model.forward_hidden(tokens[:, :-1], inds_sink=inds_sink)
    mx.eval(*inds_sink)
    assert len(inds_sink) > 0
    metrics = compute_coactivation_metrics(inds_sink, sweep_lengths=(1, 4, 8, 12))
    assert 0.0 <= metrics["consecutive_coactivation_pct"] <= 100.0
    assert metrics["unique_experts_per_sweep"]["L=8"] >= 2.0

    # Direct check of LGlobal vs LMicro loss function
    probs = mx.softmax(mx.random.normal((2, 16, 8)), axis=-1)
    inds = mx.argpartition(-probs, kth=1, axis=-1)[..., :2]
    lg = compute_moe_balance_loss(probs, inds, 8, mode="global", coact_weight=0.05)
    lm = compute_moe_balance_loss(probs, inds, 8, mode="micro", coact_weight=0.0)
    mx.eval(lg, lm)
    assert float(lg.item()) > 0.0 and float(lm.item()) > 0.0


if __name__ == "__main__":
    tests = [
        test_parallel_track_d4_barrier_count_and_gradient_flow,
        test_loopfill_100pct_bit_exact_lossless_parity,
        test_compute_optimal_qat_schedule_and_baking,
        test_lglobal_expert_coactivation_metrics_and_moe_grad,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED", flush=True)
