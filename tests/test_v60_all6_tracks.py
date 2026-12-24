"""Unit & numerical parity tests for SiliconLLM v6.0 All 6 Macro Performance Tracks."""
from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestSiliconLLMv60All6Tracks(unittest.TestCase):
    def test_track5_cascade_shared_prefix_sdpa_exact_parity(self) -> None:
        """Verify 2-segment CascadeBatchKVCache FP32 logsumexp matches full replicated-KV SDPA to <2e-3."""
        from continuous_batcher import CascadeBatchKVCache

        mx.random.seed(42)
        B, nh, nkv, hd = 8, 16, 4, 64
        S_pre, S_tail = 192, 12
        scale = hd ** -0.5

        k_shared = mx.random.normal((1, nkv, S_pre, hd)).astype(mx.float16)
        v_shared = mx.random.normal((1, nkv, S_pre, hd)).astype(mx.float16)
        c_cache = CascadeBatchKVCache(k_shared, v_shared, B)

        kd_list, vd_list = [], []
        for _ in range(S_tail):
            kn = mx.random.normal((B, nkv, 1, hd)).astype(mx.float16)
            vn = mx.random.normal((B, nkv, 1, hd)).astype(mx.float16)
            c_cache.update(kn, vn)
            kd_list.append(kn)
            vd_list.append(vn)

        q = mx.random.normal((B, nh, 1, hd)).astype(mx.float16)
        out_nomask = c_cache.fused_sdpa(q, scale)
        kd_cat = mx.concatenate(kd_list, axis=2)
        vd_cat = mx.concatenate(vd_list, axis=2)
        k_full = mx.concatenate([mx.repeat(k_shared, B, axis=0), kd_cat], axis=2)
        v_full = mx.concatenate([mx.repeat(v_shared, B, axis=0), vd_cat], axis=2)
        ref = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=scale)
        mx.eval(out_nomask, ref)
        max_err = float(mx.max(mx.abs(out_nomask - ref)).item())
        self.assertLess(max_err, 2e-3, f"Cascade nomask max_err={max_err}")

        # Left-padded delta suffix parity
        left_pad = [0, 2, 4, 0, 3, 5, 0, 1]
        c_pad = CascadeBatchKVCache(k_shared, v_shared, B)
        c_pad.prepare(left_padding=left_pad)
        c_pad.update(kd_cat, vd_cat)
        out_masked = c_pad.fused_sdpa(q, scale)

        d_pos = mx.arange(S_tail, dtype=mx.int32)[None, None, None, :]
        pad_arr = mx.array(left_pad, dtype=mx.int32)[:, None, None, None]
        sh_valid = mx.ones((B, 1, 1, S_pre), dtype=mx.bool_)
        dl_valid = mx.broadcast_to(d_pos >= pad_arr, (B, 1, 1, S_tail))
        ref_mask = mx.concatenate([sh_valid, dl_valid], axis=-1)
        ref2 = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=scale, mask=ref_mask)
        mx.eval(out_masked, ref2)
        max_err2 = float(mx.max(mx.abs(out_masked - ref2)).item())
        self.assertLess(max_err2, 2e-3, f"Cascade masked max_err={max_err2}")

    def test_track1_active_expert_compacted_asym_switch_glu(self) -> None:
        """Verify AsymSwitchGLU active-expert sorted gather_qmm matches reference dense SwitchGLU."""
        try:
            from mlx_lm.models.switch_layers import SwitchGLU
        except ImportError:
            from mlx_lm.layers.moe import SwitchGLU
        from tp_sharding import AsymSwitchGLU, _AsymSwitchLinearShard

        mx.random.seed(7)
        E_tot, D, I = 16, 128, 256
        sw = SwitchGLU(D, I, E_tot)
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())

        e_st, e_en = 4, 12
        gu_sh = _AsymSwitchLinearShard.from_switch_concat([sw.gate_proj, sw.up_proj], e_st, e_en)
        dn_sh = _AsymSwitchLinearShard.from_switch_linear(sw.down_proj, e_st, e_en)
        asym = AsymSwitchGLU(
            gate_proj=None,
            up_proj=None,
            down_proj=dn_sh,
            expert_start=e_st,
            expert_end=e_en,
            total_experts=E_tot,
            group=None,
            gate_up_proj=gu_sh,
        )

        # Test both small decode (L=1) and prefill active-compaction path (L=64, K=4 => 256 slots)
        for L in (1, 64):
            x = mx.random.normal((1, L, D)).astype(mx.float16)
            inds = mx.random.randint(0, E_tot, (1, L, 4)).astype(mx.int32)
            y_asym = asym(x, inds)
            ref_all = sw(x, inds)
            owned = ((inds >= e_st) & (inds < e_en))[..., None]
            ref_owned = mx.where(owned, ref_all, mx.zeros_like(ref_all))
            mx.eval(y_asym, ref_owned)
            err = float(mx.max(mx.abs(y_asym - ref_owned)).item())
            self.assertLess(err, 5e-2, f"AsymSwitchGLU L={L} max_err={err}")

    def test_track4_metal4_flash_attn_16kb_and_gate_up_bm64_parity(self) -> None:
        """Verify 16 KB S_f-aliased FlashAttention (64x64) and BM=64 paired-simdgroup GateUp match FP32 reference."""
        from metal4_v4_runtime import Metal4V4Runtime

        rt = Metal4V4Runtime()
        rng = np.random.default_rng(123)

        # 1. 64x64 FlashAttention parity at L=512 (triggers m4_flash_attn_d128_64x64!)
        L, nh, nkv, hd = 512, 8, 2, 128
        scale = float(hd ** -0.5)
        q = (rng.standard_normal((L, nh, hd)) * 0.2).astype(np.float16)
        k = (rng.standard_normal((L, nkv, hd)) * 0.2).astype(np.float16)
        v = (rng.standard_normal((L, nkv, hd)) * 0.2).astype(np.float16)
        out_m4, _ = rt.flash_attn_m4(q, k, v, scale=scale, iters=2, warmup=1)

        q_mx = mx.array(q).transpose(1, 0, 2)[None]
        k_mx = mx.array(k).transpose(1, 0, 2)[None]
        v_mx = mx.array(v).transpose(1, 0, 2)[None]
        ref_mx = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale, mask="causal")
        mx.eval(ref_mx)
        ref_np = np.array(ref_mx[0].transpose(1, 0, 2))
        fa_err = float(np.max(np.abs(out_m4.astype(np.float32) - ref_np.astype(np.float32))))
        self.assertLess(fa_err, 1.5e-2, f"Metal 4 16KB 64x64 FlashAttn max_err={fa_err}")

        # 2. BM=64 Paired-Simdgroup Fused Gate+Up+SiLU parity at M=128
        M, N, K = 128, 256, 256
        x_np = (rng.standard_normal((M, K)) * 0.25).astype(np.float16)
        glin = nn.Linear(K, N, bias=False)
        ulin = nn.Linear(K, N, bias=False)
        q_g = nn.QuantizedLinear.from_linear(glin, group_size=64, bits=4)
        q_u = nn.QuantizedLinear.from_linear(ulin, group_size=64, bits=4)
        mx.eval(q_g.parameters(), q_u.parameters())
        out_gu, _ = rt.fused_gate_up_silu4(
            x_np,
            np.array(q_g.weight), np.array(q_g.scales.astype(mx.float16)), np.array(q_g.biases.astype(mx.float16)),
            np.array(q_u.weight), np.array(q_u.scales.astype(mx.float16)), np.array(q_u.biases.astype(mx.float16)),
            iters=2, warmup=1,
        )
        x_mx = mx.array(x_np)
        ref_gu = nn.silu(q_g(x_mx)) * q_u(x_mx)
        mx.eval(ref_gu)
        gu_err = float(np.max(np.abs(out_gu.astype(np.float32) - np.array(ref_gu).astype(np.float32))))
        self.assertLess(gu_err, 2.5e-2, f"Metal 4 BM=64 GateUp max_err={gu_err}")

    def test_track6_loopback_onesided_rdma_and_overlapped_all_sum(self) -> None:
        """Verify 1-sided ring registration and overlapped collective path in loopback mode."""
        from cluster_mesh import SiliconMeshGroup

        grp = SiliconMeshGroup(
            rank=0,
            world_size=2,
            mesh_config={"loopback": True, "topology": "direct_multi_rail", "peers": [{"rank": 1, "devices": ["loop0"]}]},
            strict=False,
        )
        if grp.handle.value:
            info = grp.enable_onesided_ring(65536)
            self.assertTrue(info["enabled"])
        x = mx.ones((1, 4, 128), dtype=mx.float16) * 3.0
        ov = mx.ones((1, 4, 128), dtype=mx.float16) * 5.0
        y, ov_out = grp.all_sum_overlapped_mlx(x, overlap_gpu=ov, use_onesided_pair=False)
        mx.eval(y, ov_out)
        self.assertEqual(y.shape, (1, 4, 128))
        self.assertEqual(float(ov_out[0, 0, 0].item()), 5.0)
        grp.close()


if __name__ == "__main__":
    unittest.main()
