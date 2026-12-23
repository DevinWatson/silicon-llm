"""Automated Verification Suite for SiliconLLM v5.5 Physical Roofline & 4-Subsystem Concurrent Duty Cycle.

Verifies:
  1. `libioreport_telemetry.dylib` + `IOReportMonitor`: unprivileged `PMP0/AMCC` DRAM read/write/total/peak-bin
     bandwidth (GB/s), `AFR` fabric GB/s, `SOC-NI` ANE fabric GB/s, `GPU Stats` `FENDER` %, `PMU_RC` lost-perf
     reasons, spill buffer hits, and `CPU Stats` (`PCPU`/`MCPU`) active cluster residencies.
  2. `roofline_headroom_audit.py`: safetensors header algorithmic minimum byte accounting (`Bytes_min(L)`),
     theoretical SoC spec detection, and empirical DRAM/TFLOPS ceiling calibration.
  3. Static-from-Token-0 `SiliconStaticRingKVCache` + `patch_universal_static_ring_cache`: constant
     `[B, H_kv, max_size + spec_pad, D]` KV tensor shape from token 0 through prefill, single-token decode,
     multi-token verify, and wraparound (`0` shape reallocations).
  4. `qwen4_metal4_kernels.py` + `dflash2_drafter.py`: single-launch multi-row `silicon_qwen4_gdn_step`
     (`S = 4` vs 4x `S = 1`), `silicon_qwen4_gdn_replay_state` (`keeps = 0..4`), and 2-launch fused
     `SiliconFusedHCPlan` (`Write + Grouped-RMSNorm + Down/Inject -> Act + Up + 4-Stream Mix`) numerical parity.
  5. `Eco` Gear 16-Core ANE (`run_siliconllm_eco_ane`): batched zero-Metal-dispatch ANE prefill (`> 2,000 tok/s`)
     and `> 75 tok/s` ANE decode when `Llama-3.2-1B` ANEMLL bundle is staged locally.
  6. `SiliconHeterogeneousSymbiosisEngine` (`create_turbo_heterogeneous_engine`): simultaneous 3-way co-execution
     across 40-Core Metal 4 NAX GPU + 16-Core macOS 27 `CoreAI` ANE (`0` Metal GPU dispatches) + 16-Core ARMv9
     AMX/NEON CPU (`Accelerate` BLAS), achieving additive throughput (`speedup_vs_solo_gpu > 1.03`) and high
     concurrent isochronous duty cycle across all subsystems.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmarks"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from compiler.dflash2_drafter import _create_block_causal_mask, resolve_dflash2_dir
from compiler.host_mapped_ple import SiliconStaticRingKVCache, patch_universal_static_ring_cache
from compiler.qwen4_metal4_kernels import (
    SiliconFusedHCPlan,
    silicon_qwen4_gdn_replay_state,
    silicon_qwen4_gdn_step,
    try_build_hc_plan,
)
from coreai_ane_engine import SiliconHeterogeneousSymbiosisEngine, is_coreai_ane_available
from engine_adapters import run_siliconllm_eco_ane
from head_to_head_suite import ALL_CATALOG, resolve_local_assets
from power_gear_router import create_turbo_heterogeneous_engine
from roofline_headroom_audit import (
    calibrate_empirical_ceilings,
    compute_algorithmic_model_bytes,
    detect_theoretical_specs,
)
from telemetry_wrap import IOReportMonitor


class TestSiliconV55RooflineAndHeterogeneousDuty(unittest.TestCase):
    def test_ioreport_pmp0_amcc_dram_and_4subsystem_counters(self) -> None:
        bufs = [mx.ones((16 * 1024 * 1024,), dtype=mx.float32) * float(i + 1) for i in range(8)]
        mx.eval(*bufs)

        with IOReportMonitor() as mon:
            mon.begin()
            acc = mx.zeros((1,), dtype=mx.float32)
            for _ in range(6):
                for b in bufs:
                    acc = acc + mx.sum(b)
                mx.eval(acc)
            tel = mon.end(generated_tokens=48)

        del bufs
        mx.clear_cache()

        self.assertGreater(float(tel.get("dram_read_gbps", 0.0)), 20.0, f"Expected PMP0 AMCC RD > 20 GB/s: {tel}")
        self.assertGreater(float(tel.get("dram_total_gbps", 0.0)), 20.0, f"Expected PMP0 AMCC Total > 20 GB/s: {tel}")
        self.assertGreaterEqual(float(tel.get("dram_peak_bin_gbps", 0.0)), 64.0)
        self.assertGreaterEqual(float(tel.get("afr_total_gbps", 0.0)), 0.0)
        self.assertGreater(float(tel.get("gpu_active_residency_pct", 0.0)), 10.0)
        self.assertGreaterEqual(float(tel.get("gpu_fender_active_pct", 0.0)), 0.0)
        self.assertIsInstance(tel.get("gpu_lost_perf_reasons_pct"), dict)
        self.assertEqual(int(tel.get("gpu_spill_buffer_hits", 0)), 0)
        self.assertIn("ane_fabric_gbps", tel)
        self.assertIn("ane_interrupts_delta", tel)
        cpu_clusters = tel.get("cpu_cluster_active_pct") or {}
        self.assertIsInstance(cpu_clusters, dict)
        self.assertTrue(any("CPU" in k for k in cpu_clusters), f"Missing CPU cluster stats: {cpu_clusters}")

    def test_roofline_safetensors_algorithmic_bytes_and_calibration(self) -> None:
        specs = detect_theoretical_specs({"chip": "Apple M5 Max", "gpu_cores": 40})
        self.assertEqual(specs["theoretical_dram_gbps"], 614.0)

        ceilings = calibrate_empirical_ceilings()
        self.assertGreater(float(ceilings["empirical_dcs_dram_gbps"]), 150.0)
        self.assertGreater(float(ceilings["empirical_fp16_tflops"]), 5.0)

        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            (mdir / "config.json").write_text(
                json.dumps(
                    {
                        "num_hidden_layers": 4,
                        "num_attention_heads": 8,
                        "num_key_value_heads": 2,
                        "head_dim": 64,
                        "hidden_size": 512,
                        "sliding_window": 128,
                        "num_local_experts": 8,
                        "num_experts_per_tok": 2,
                    }
                ),
                encoding="utf-8",
            )
            mx.save_safetensors(
                str(mdir / "model.safetensors"),
                {
                    "model.embed_tokens.weight": mx.zeros((1024, 512), dtype=mx.float16),
                    "model.embed_tokens_per_layer.weight": mx.zeros((2048, 256), dtype=mx.float16),
                    "model.layers.0.self_attn.q_proj.weight": mx.zeros((512, 512), dtype=mx.float16),
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight": mx.zeros((8, 256, 512), dtype=mx.float16),
                    "vision_tower.patch_embed.weight": mx.zeros((256, 256), dtype=mx.float16),
                },
            )
            alg1 = compute_algorithmic_model_bytes(mdir, seq_len=256, verify_batch_len=1)
            alg4 = compute_algorithmic_model_bytes(mdir, seq_len=256, verify_batch_len=4)
            self.assertGreater(alg1["vision_audio_skipped_bytes"], 0)
            self.assertGreater(alg1["ple_total_bytes"], alg1["ple_active_step_bytes"])
            self.assertGreater(alg4["moe_expert_active_bytes"], alg1["moe_expert_active_bytes"])
            self.assertLess(alg1["moe_expert_active_bytes"], alg1["moe_expert_total_bytes"])

    def test_static_from_token_0_ring_kv_cache_and_universal_patch(self) -> None:
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        ring = SiliconStaticRingKVCache(max_size=32, keep=0, spec_pad=16)
        expected_cap = 48
        mx.random.seed(55)

        # From token 0 (S=1, S=4, wraparound across 60 tokens), shape MUST remain constant `[1, 2, 48, 64]`
        for s_len in (1, 1, 4, 1, 3, 8, 16, 16, 4, 1, 4, 1):
            m = ring.make_mask(s_len, window_size=32)
            self.assertEqual(tuple(m.shape), (1, 1, s_len, expected_cap))
            k = mx.random.normal((1, 2, s_len, 64)).astype(mx.float16)
            v = mx.random.normal((1, 2, s_len, 64)).astype(mx.float16)
            kr, vr = ring.update_and_fetch(k, v)
            self.assertEqual(tuple(kr.shape), (1, 2, expected_cap, 64))
            self.assertEqual(tuple(vr.shape), (1, 2, expected_cap, 64))

        class _DummySWAModel:
            def make_cache(self):
                return [
                    RotatingKVCache(max_size=128, keep=0),
                    KVCache(),
                    RotatingKVCache(max_size=128, keep=0),
                    RotatingKVCache(max_size=128, keep=4),  # keep != 0 must remain untouched
                ]

        dummy = _DummySWAModel()
        upgraded = patch_universal_static_ring_cache(dummy)
        self.assertEqual(upgraded, 2)
        caches = dummy.make_cache()
        self.assertIsInstance(caches[0], SiliconStaticRingKVCache)
        self.assertIsInstance(caches[1], KVCache)
        self.assertIsInstance(caches[2], SiliconStaticRingKVCache)
        self.assertIsInstance(caches[3], RotatingKVCache)

    def test_qwen4_metal4_fused_gdn_replay_and_hyper_connection_parity(self) -> None:
        mx.random.seed(2027)
        hk, hv, dk, dv = 4, 8, 128, 128
        c_dim = 2 * hk * dk + hv * dv
        p_dim = c_dim + hv * dv + 2 * hv
        dt = mx.bfloat16

        proj4 = (mx.random.normal((1, 4, p_dim)) * 0.15).astype(dt)
        conv_init = (mx.random.normal((1, 3, c_dim)) * 0.1).astype(dt)
        conv_w = (mx.random.normal((c_dim, 4)) * 0.2).astype(dt)
        q_scale = mx.array([dk**-0.5], dtype=mx.float32)
        a_log = (mx.random.normal((hv,)) * 0.1).astype(mx.float32)
        dt_bias = (mx.random.normal((hv,)) * 0.1).astype(dt)
        state0 = (mx.random.normal((1, hv, dv, dk)) * 0.05).astype(mx.float32)
        norm_w = mx.ones((dv,), dtype=dt)
        eps_arr = mx.array([1e-6], dtype=mx.float32)
        mx.eval(proj4, conv_init, conv_w, q_scale, a_log, dt_bias, state0, norm_w, eps_arr)

        # 1. Single-launch S=4 fused GDN step vs 4 sequential S=1 launches
        conv4, _win4, state4, out4 = silicon_qwen4_gdn_step(
            proj4, conv_init, conv_w, q_scale, a_log, dt_bias, state0, norm_w, eps_arr,
            hk=hk, hv=hv, dk=dk, dv=dv,
        )
        mx.eval(conv4, state4, out4)

        c_seq = conv_init
        s_seq = state0
        seq_states = [state0]
        seq_outs = []
        for t in range(4):
            c_seq, _, s_seq, o_t = silicon_qwen4_gdn_step(
                proj4[:, t : t + 1, :], c_seq, conv_w, q_scale, a_log, dt_bias, s_seq, norm_w, eps_arr,
                hk=hk, hv=hv, dk=dk, dv=dv,
            )
            mx.eval(c_seq, s_seq, o_t)
            seq_states.append(s_seq)
            seq_outs.append(o_t)
        out_seq = mx.concatenate(seq_outs, axis=1)
        mx.eval(out_seq)

        self.assertLess(float(mx.max(mx.abs(out4.astype(mx.float32) - out_seq.astype(mx.float32))).item()), 5e-3)
        self.assertLess(float(mx.max(mx.abs(state4 - s_seq)).item()), 1e-4)
        self.assertLess(float(mx.max(mx.abs(conv4.astype(mx.float32) - c_seq.astype(mx.float32))).item()), 1e-3)

        # 2. Speculative state replay for keeps = 0, 2, 4
        for k_keep in (0, 2, 4):
            rep_s = silicon_qwen4_gdn_replay_state(
                proj4, conv_init, conv_w, q_scale, a_log, dt_bias, state0, state4,
                mx.array([k_keep], dtype=mx.int32),
                hk=hk, hv=hv, dk=dk, dv=dv,
            )
            mx.eval(rep_s)
            err_rep = float(mx.max(mx.abs(rep_s - seq_states[k_keep])).item())
            self.assertLess(err_rep, 1e-4, f"Replay mismatch at keeps={k_keep}: {err_rep}")

        # 3. Fused 2-launch Hyper-Connection (`SiliconFusedHCPlan`) numerical parity
        H = 512
        HC = 4
        K = HC * H
        R = 128

        class _DummyNorm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = (mx.random.normal((K,)) * 0.1).astype(mx.float32)
                self.eps = 1e-6

        class _DummyHC(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.hc_count = HC
                self.hidden_size = H
                self.hc_norm = _DummyNorm()
                ld = nn.Linear(K, R, bias=False)
                li = nn.Linear(K, HC, bias=False)
                lu = nn.Linear(R, K, bias=False)
                ld.weight = (mx.random.normal((R, K)) * 0.05).astype(dt)
                li.weight = (mx.random.normal((HC, K)) * 0.05).astype(dt)
                lu.weight = (mx.random.normal((K, R)) * 0.05).astype(dt)
                self.input_mix_weight_down = nn.QuantizedLinear.from_linear(ld, group_size=64, bits=4)
                self.block_inject_weight = nn.QuantizedLinear.from_linear(li, group_size=64, bits=4)
                self.input_mix_weight_up = nn.QuantizedLinear.from_linear(lu, group_size=64, bits=4)

        hc_mod = _DummyHC()
        mx.eval(hc_mod.parameters())
        plan = try_build_hc_plan(hc_mod)
        self.assertIsNotNone(plan)
        assert isinstance(plan, SiliconFusedHCPlan)
        self.assertTrue(plan.can_fuse_rows(1))
        self.assertTrue(plan.can_fuse_rows(4))

        x_in = (mx.random.normal((1, 3, K)) * 0.4).astype(dt)
        br = (mx.random.normal((1, 3, H)) * 0.2).astype(dt)
        gw = mx.sigmoid(mx.random.normal((1, 3, HC))).astype(dt) * 2.0
        mx.eval(x_in, br, gw)

        mixed_f, upd_f, inj_f = plan.forward(x_in, pending_write=(br, gw))
        mx.eval(mixed_f, upd_f, inj_f)

        # Reference 4-stream write + grouped RMSNorm(1+w) + quantized down/inject/up + mix
        x4 = x_in.reshape(1, 3, HC, H).astype(mx.float32) + (
            br[:, :, None, :].astype(mx.float32) * gw[:, :, :, None].astype(mx.float32)
        ).astype(dt).astype(mx.float32)
        upd_ref = x4.astype(dt).reshape(1, 3, K)
        w4 = hc_mod.hc_norm.weight.astype(dt).astype(mx.float32).reshape(1, 1, HC, H)
        inv = mx.rsqrt(mx.mean(x4 * x4, axis=-1, keepdims=True) + 1e-6)
        xn = (x4 * inv * (1.0 + w4)).astype(dt).reshape(1, 3, K)
        d_val = hc_mod.input_mix_weight_down(xn).astype(mx.float32) / float(HC)
        acts = (d_val * mx.sigmoid(d_val)).astype(dt)
        inj_ref = (2.0 * mx.sigmoid(hc_mod.block_inject_weight(xn).astype(mx.float32) / float(HC))).astype(dt)
        gates = mx.sigmoid(hc_mod.input_mix_weight_up(acts).astype(mx.float32)).reshape(1, 3, HC, H)
        mixed_ref = (mx.sum(gates * xn.reshape(1, 3, HC, H).astype(mx.float32), axis=2) / float(HC)).astype(dt)
        mx.eval(upd_ref, mixed_ref, inj_ref)

        self.assertLess(float(mx.max(mx.abs(upd_f.astype(mx.float32) - upd_ref.astype(mx.float32))).item()), 1e-2)
        self.assertLess(float(mx.max(mx.abs(mixed_f.astype(mx.float32) - mixed_ref.astype(mx.float32))).item()), 2e-2)
        assert inj_f is not None
        self.assertLess(float(mx.max(mx.abs(inj_f.astype(mx.float32) - inj_ref.astype(mx.float32))).item()), 2e-2)

        # 4. DFlash2 causal mask & local resolver sanity check
        bm = _create_block_causal_mask(4, offset=8)
        mx.eval(bm)
        self.assertEqual(tuple(bm.shape), (4, 12))
        _ = resolve_dflash2_dir(ROOT, model_type="qwen4_exp")

    def test_eco_ane_batched_zero_metal_prefill_and_fabric_bw(self) -> None:
        spec = next((m for m in ALL_CATALOG if m["id"] == "llama32-1b"), None)
        if spec is None:
            self.skipTest("llama32-1b not in catalog")
        assets = resolve_local_assets(spec)
        if not assets.get("anemll"):
            self.skipTest("Llama-3.2-1B ANEMLL Core ML bundle not staged locally")

        recs = run_siliconllm_eco_ane("1n_m5_max", spec, assets["anemll"], max_new_tokens=32)
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertEqual(r["status"], "PASS", f"Eco ANE failed: {r}")
        self.assertGreater(float(r["prefill_tok_s"]), 2000.0, f"Expected batched ANE prefill > 2,000 tok/s: {r}")
        self.assertGreater(float(r["decode_tok_s"]), 75.0, f"Expected ANE decode > 75 tok/s: {r}")
        self.assertLess(float(r.get("gpu_watts", 0.0)), 2.0, f"Expected ~0 W GPU during pure ANE run: {r}")

    def test_heterogeneous_3way_gpu_ane_amx_concurrent_symbiosis(self) -> None:
        if not is_coreai_ane_available():
            self.skipTest("macOS 27 CoreAI.framework ANE bridge not available on this host")

        eng = create_turbo_heterogeneous_engine()
        self.assertIsInstance(eng, SiliconHeterogeneousSymbiosisEngine)
        try:
            rep = eng.run_heterogeneous_duty_benchmark(total_tokens=32768, rounds=12)
        finally:
            eng.close()

        het = rep["heterogeneous_3way"]
        part = het["partition_total"]
        norms = het["output_norms"]

        self.assertTrue(het["ane_zero_metal_dispatches"])
        self.assertGreater(int(part["gpu_tokens"]), 0)
        self.assertGreater(int(part["ane_tokens"]), 0)
        self.assertGreater(int(part["amx_tokens"]), 0)
        self.assertGreaterEqual(float(het["isochronous_sync_pct"]), 90.0, f"Low isochronous sync: {rep}")
        self.assertGreaterEqual(float(het["gpu_active_pct"]), 88.0, f"Low concurrent GPU duty: {rep}")
        self.assertGreater(float(het["ane_fabric_gbps"]), 20.0, f"Expected live CoreAI ANE SOC-NI traffic: {rep}")
        self.assertGreaterEqual(float(het["pcpu_active_pct"]), 80.0, f"Expected live ARMv9 AMX PCPU duty: {rep}")
        self.assertGreater(float(rep["speedup_vs_solo_gpu"]), 1.03, f"Expected additive speedup > 1.03x: {rep}")
        for k in ("gpu_mean", "ane_mean", "amx_mean"):
            self.assertGreater(float(norms[k]), 0.0)
            self.assertLess(float(norms[k]), 1e4)


if __name__ == "__main__":
    unittest.main()
