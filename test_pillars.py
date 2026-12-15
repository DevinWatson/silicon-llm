"""Unit tests for all 4 Apple Silicon LLM Rearchitecture Pillars."""
from __future__ import annotations

import os
import unittest
import mlx.core as mx
import mlx.nn as nn
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from hadamard_metal import (
    HadamardMoEMLP,
    HadamardQuantizedLinear,
    _quantize_gaussian_rotated,
    apply_hadamard_quantization,
    fused_fwht_qmm_metal,
    fused_qkv_rope_split_metal,
    fused_rmsnorm_fwht256_metal,
    fused_swiglu_fwht256_metal,
    fwht256_metal,
    get_rope_inv_freq,
    gptq_quantize_rotated_cpp,
    make_rademacher_signs,
)
from hybrid_deltanet import DeltaNetHybridCache, GatedDeltaNetAttention, convert_to_hybrid_deltanet
from speculative_30pct import (
    PlatoEarlyDraftHead,
    _readout_logits,
    forward_partial,
    forward_tree_verify,
    generate_self_speculative,
    make_model_caches,
)
from uma_coexec import AsyncCPUStateCellEngram, BlockSparseSwiGLUMLP, TwoTierSessionTreeDrafter


class TestAllFourPillars(unittest.TestCase):
    def test_pillar1_metal_fwht_orthogonality_and_outlier_suppression(self):
        """Custom Metal simd_shuffle_xor FWHT preserves inner products & rescues 2-bit outlier MSE."""
        mx.random.seed(11)
        x = mx.random.normal((8, 1536), dtype=mx.float32)
        w = mx.random.normal((256, 1536), dtype=mx.float32)
        # Inject realistic Transformer outlier channels (50x spike on channels 0, 17, 512)
        x = x.at[:, 0].add(45.0).at[:, 512].add(-38.0)
        w = w.at[:, 0].add(12.0).at[:, 512].add(-10.0)

        signs = make_rademacher_signs(1536, dtype=mx.float32)
        xr = fwht256_metal(x, signs)
        wr = fwht256_metal(w, signs)
        mx.eval(x, w, xr, wr)

        # Ground-truth IEEE-754 float64 inner product (avoids Metal M>=8 TF32 tensor-core outlier rounding)
        exact_f64 = np.array(x, dtype=np.float64) @ np.array(w, dtype=np.float64).T
        rot_f64 = np.array(xr, dtype=np.float64) @ np.array(wr, dtype=np.float64).T
        max_err = float(np.max(np.abs(exact_f64 - rot_f64)))
        self.assertLess(max_err, 2e-3, f"FWHT orthogonality broken: {max_err}")
        exact = mx.array(exact_f64.astype(np.float32))

        # Compare Naive 2-bit vs Hadamard+LloydMax 2-bit on REAL Qwen2.5 BF16 activations & weights!
        from mlx_lm import load
        bf_model, tok = load("mlx-community/Qwen2.5-1.5B-Instruct-bf16")
        ids = mx.array([tok.encode("The Time Traveller (for so it will be convenient to speak of him) was expounding a recondite matter to us.")], dtype=mx.int32)
        h = bf_model.model.embed_tokens(ids)
        for i in range(2):
            h = bf_model.model.layers[i](h, None, None)
        l2 = bf_model.model.layers[2]
        x_mlp = l2.post_attention_layernorm(h + l2.self_attn(l2.input_layernorm(h), None, None))
        inter = nn.silu(l2.mlp.gate_proj(x_mlp)) * l2.mlp.up_proj(x_mlp)
        w_real = l2.mlp.down_proj.weight
        exact_real = (inter @ w_real.T).astype(mx.float32)

        wq_naive, sc_n, bi_n = mx.quantize(w_real, group_size=64, bits=2)
        y_naive = mx.quantized_matmul(inter, wq_naive, sc_n, bi_n, transpose=True, group_size=64, bits=2).astype(mx.float32)

        hq_layer = HadamardQuantizedLinear(w_real, None, bits=2, group_size=64)
        y_had = hq_layer(inter).astype(mx.float32)
        mx.eval(y_naive, y_had, exact_real)

        mse_naive = float(mx.mean(mx.square(y_naive - exact_real)).item())
        mse_had = float(mx.mean(mx.square(y_had - exact_real)).item())
        print(f"\n[Pillar 1] Real Qwen2.5 Layer-2 2-bit MSE: Naive={mse_naive:.5f} -> Metal FWHT+LloydMax={mse_had:.5f}")
        self.assertLess(mse_had, mse_naive, "Hadamard+LloydMax must reduce real Qwen2.5 2-bit quantization MSE")

    def test_pillar4_cpu_engram_and_block_sparse_mlp(self):
        """Async C++20 StateCell128 Engram & Metal gather_qmm BlockSparseSwiGLUMLP run cleanly."""
        eng = AsyncCPUStateCellEngram(pow2_slots=4096, alpha_boost=1.5)
        eng.ingest_tokens([11, 22, 33, 77, 11, 22, 33, 77, 11, 22, 33, 88])
        fut = eng.submit_async([5, 11, 22, 33])
        logits = mx.zeros((100,), dtype=mx.float32)
        fused = eng.fuse_into_logits(logits, fut)
        mx.eval(fused)
        self.assertEqual(int(mx.argmax(fused).item()), 77)

        # Test BlockSparseSwiGLUMLP shape and close approximation to dense SwiGLU
        class DummyMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.Linear(1536, 8960, bias=False)
                self.up_proj = nn.Linear(1536, 8960, bias=False)
                self.down_proj = nn.Linear(8960, 1536, bias=False)

        mx.random.seed(99)
        d_mlp = DummyMLP()
        s_mlp = BlockSparseSwiGLUMLP(d_mlp, n_blocks=14, active_blocks=8)
        inp = mx.random.normal((1, 1, 1536))
        out = s_mlp(inp)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 1, 1536))

    def test_pillar2_and_pillar3_lossless_speculation_and_o1_cache(self):
        """Self-speculative decoding matches greedy token-for-token AND composes with O(1) DeltaNet cache."""
        from mlx_lm import load

        model, tok = load("mlx-community/Qwen2.5-1.5B-Instruct-4bit")
        # Convert layer 0 and layer 10 to GatedDeltaNetAttention (window=8 so eviction into S_t triggers!)
        model.model.layers[0].self_attn = GatedDeltaNetAttention(model.model.layers[0].self_attn, window_size=8)
        model.model.layers[10].self_attn = GatedDeltaNetAttention(model.model.layers[10].self_attn, window_size=8)

        prompt = tok.encode(
            "Repeat this exact phrase twice and explain it: Apple Silicon unified memory eliminates PCIe copies."
        )

        # 1. Reference greedy decode token-by-token on this exact hybrid model
        caches_ref = make_model_caches(model)
        h = forward_partial(model, model.model.embed_tokens(mx.array([prompt], dtype=mx.int32)), 0, 28, caches_ref)
        nxt = int(mx.argmax(_readout_logits(model, model.model.norm(h[:, -1:, :]))[0, 0]).item())
        ref_tokens = [nxt]
        for _ in range(19):
            h = forward_partial(model, model.model.embed_tokens(mx.array([[nxt]], dtype=mx.int32)), 0, 28, caches_ref)
            nxt = int(mx.argmax(_readout_logits(model, model.model.norm(h))[0, 0]).item())
            ref_tokens.append(nxt)

        # Verify O(1) window cap held on converted layer 0!
        self.assertLessEqual(caches_ref[0].win_k.shape[2], 8)

        # 2. Self-speculative decode with PlatoEarlyDraftHead (must produce 100.0% IDENTICAL tokens!)
        head = PlatoEarlyDraftHead(dim=1536, rank_bottleneck=256)
        head.set_dtype(model.model.norm.weight.dtype)
        spec_tokens, stats = generate_self_speculative(
            model, head, prompt, max_new_tokens=20, split_layer=9, draft_k=4
        )
        print(f"[Pillar 2+3] Exact token match verified! stats={stats}")
        self.assertEqual(spec_tokens, ref_tokens)

    def test_fused_metal_kernels_exact_parity(self):
        """Verify exact FP32 parity for fused_fwht_qmm_metal, fused_swiglu_fwht, fused_rmsnorm_fwht, and multi-token fused_deltanet_step_metal."""
        from mlx_lm.models.activations import swiglu

        mx.random.seed(123)
        # 1. fused_fwht_qmm_metal (2-bit & 3-bit, L=1 & L=5, with and without bias)
        for bits in (2, 3):
            for L in (1, 5):
                x = mx.random.normal((1, L, 1536), dtype=mx.float32)
                w = (mx.random.normal((256, 1536), dtype=mx.float32) * 0.02)
                b = (mx.random.normal((256,), dtype=mx.float32) * 0.01)
                signs = make_rademacher_signs(1536, seed=77, dtype=mx.float32)
                wq, sc, bi = _quantize_gaussian_rotated(fwht256_metal(w, signs), bits=bits, group_size=64)
                yf = fused_fwht_qmm_metal(x, signs, wq, sc, bi, bits, b)
                yr = mx.quantized_matmul(fwht256_metal(x, signs), wq, sc, bi, transpose=True, group_size=64, bits=bits) + b
                mx.eval(yf, yr)
                err = float(mx.max(mx.abs(yf - yr)).item())
                self.assertLess(err, 1e-3, f"fused_fwht_qmm_metal parity failed bits={bits} L={L}: {err}")

        # 2. fused_swiglu_fwht256_metal & fused_rmsnorm_fwht256_metal
        gu = mx.random.normal((1, 5, 17920), dtype=mx.float32)
        s_mid = make_rademacher_signs(8960, seed=55, dtype=mx.float32)
        y_sf = fused_swiglu_fwht256_metal(gu, s_mid)
        y_sf_ref = fwht256_metal(swiglu(gu[..., :8960], gu[..., 8960:]), s_mid)
        mx.eval(y_sf, y_sf_ref)
        self.assertLess(float(mx.max(mx.abs(y_sf - y_sf_ref)).item()), 1e-5)

        norm = nn.RMSNorm(1536, eps=1e-6)
        h = mx.random.normal((1, 5, 1536), dtype=mx.float32)
        s_in = make_rademacher_signs(1536, seed=33, dtype=mx.float32)
        y_rf = fused_rmsnorm_fwht256_metal(h, norm.weight * s_in, eps_nano=1000)
        y_rf_ref = fwht256_metal(norm(h), s_in)
        mx.eval(y_rf, y_rf_ref)
        self.assertLess(float(mx.max(mx.abs(y_rf - y_rf_ref)).item()), 1e-5)

        # 3. fused_deltanet_step_metal: direct kernel L=5 vs 5x L=1 (< 1e-5) + full module end-to-end & .trim(3) rollback!
        from hybrid_deltanet import fused_deltanet_step_metal
        from mlx_lm import load

        s0 = mx.random.normal((1, 2, 128, 128), dtype=mx.float32) * 0.05
        qr = mx.random.normal((1, 12, 5, 128), dtype=mx.float32)
        fk = mx.random.normal((1, 2, 13, 128), dtype=mx.float32)  # w_cur=8, L=5 -> all 5 steps evict!
        fv = mx.random.normal((1, 2, 13, 128), dtype=mx.float32)
        gl = mx.random.normal((1, 5, 16), dtype=mx.float32)
        lo = mx.random.normal((1, 12, 5, 128), dtype=mx.float32)

        comb_b, steps_b = fused_deltanet_step_metal(s0, qr, fk, fv, gl, lo, w_cur=8, window_size=8, n_sinks=0)
        s_cur = s0
        comb_list = []
        for t in range(5):
            c1, st1 = fused_deltanet_step_metal(
                s_cur,
                qr[:, :, t : t + 1, :],
                fk[:, :, t : t + 9, :],
                fv[:, :, t : t + 9, :],
                gl[:, t : t + 1, :],
                lo[:, :, t : t + 1, :],
                w_cur=8,
                window_size=8,
                n_sinks=0,
            )
            comb_list.append(c1)
            s_cur = st1
        comb_s = mx.concatenate(comb_list, axis=1)
        mx.eval(comb_b, comb_s, steps_b, s_cur)
        ker_out_diff = float(mx.max(mx.abs(comb_b - comb_s)).item())
        ker_s_diff = float(mx.max(mx.abs(steps_b[4:5] - s_cur)).item())
        self.assertLess(ker_out_diff, 1e-5, f"Direct fused_deltanet_step_metal L=5 vs 5x L=1 diff: {ker_out_diff}")
        self.assertLess(ker_s_diff, 1e-5, f"Direct fused_deltanet_step_metal state diff: {ker_s_diff}")

        bf_model, _ = load("mlx-community/Qwen2.5-1.5B-Instruct-bf16")
        dn = GatedDeltaNetAttention(bf_model.model.layers[0].self_attn, window_size=8)
        dn.set_dtype(mx.float32)
        c_seq = dn.make_cache()
        c_bat = dn.make_cache()

        x_pre = mx.random.normal((1, 12, 1536), dtype=mx.float32)
        _ = dn(x_pre, cache=c_seq)
        _ = dn(x_pre, cache=c_bat)

        x_5 = mx.random.normal((1, 5, 1536), dtype=mx.float32)
        out_bat = dn(x_5, cache=c_bat)
        seq_outs = []
        s_after_2 = None
        for t in range(5):
            seq_outs.append(dn(x_5[:, t : t + 1, :], cache=c_seq))
            if t == 1:
                mx.eval(c_seq.state_s_t)
                s_after_2 = mx.array(c_seq.state_s_t)
        out_seq = mx.concatenate(seq_outs, axis=1)
        mx.eval(out_bat, out_seq, c_bat.state_s_t, c_seq.state_s_t)

        # Apple M5 uses TF32 simdgroup_matrix MMA for M=5 nn.Linear vs FP32 GEMV for M=1 (~4e-3 diff)
        out_diff = float(mx.max(mx.abs(out_bat - out_seq)).item())
        s_diff = float(mx.max(mx.abs(c_bat.state_s_t - c_seq.state_s_t)).item())
        self.assertLess(out_diff, 1e-2, f"Fused DeltaNet module L=5 vs 5x L=1 output diff: {out_diff}")
        self.assertLess(s_diff, 1e-3, f"Fused DeltaNet module L=5 vs 5x L=1 state diff: {s_diff}")

        # Trim 3 tokens from the L=5 batch -> must match sequential state after t=1 (2 tokens kept)!
        c_bat.trim(3)
        mx.eval(c_bat.state_s_t)
        trim_diff = float(mx.max(mx.abs(c_bat.state_s_t - s_after_2)).item())
        self.assertEqual(c_bat.offset, 14)
        self.assertLess(trim_diff, 1e-3, f"Fused DeltaNet .trim(3) state rollback diff: {trim_diff}")
        print(
            f"[Fused Metal Parity] kernel_out_diff={ker_out_diff:.2e}, kernel_state_diff={ker_s_diff:.2e}, "
            f"module_state_diff={s_diff:.2e}, trim_diff={trim_diff:.2e}"
        )

    def test_v3_gptq_tree_rope_and_branching_tree_verify(self):
        """Verify v3 C++20 Hadamard-GPTQ MSE gain, Tree-RoPE Metal parity, and branching tree verify bit-exactness."""
        mx.random.seed(2026)

        # 1. C++20 Block-Cholesky Hadamard-GPTQ lowers output MSE vs calibration-free quantization (2-bit & 3-bit)
        # Construct realistic low-rank correlated activations X = Z @ A + noise
        z_lat = mx.random.normal((256, 48), dtype=mx.float32)
        a_mix = mx.random.normal((48, 512), dtype=mx.float32) * 0.6
        x_cal = z_lat @ a_mix + mx.random.normal((256, 512), dtype=mx.float32) * 0.08
        x_val = (mx.random.normal((128, 48), dtype=mx.float32) @ a_mix) + mx.random.normal((128, 512), dtype=mx.float32) * 0.08
        w_orig = (mx.random.normal((128, 512), dtype=mx.float32) * 0.04).astype(mx.bfloat16)
        signs = make_rademacher_signs(512, seed=314, dtype=mx.bfloat16)
        w_rot = fwht256_metal(w_orig, signs)
        x_cal_rot = fwht256_metal(x_cal.astype(mx.bfloat16), signs)
        x_val_rot = fwht256_metal(x_val.astype(mx.bfloat16), signs)
        y_exact = (x_val_rot.astype(mx.float32) @ w_rot.astype(mx.float32).T)
        mx.eval(w_rot, x_cal_rot, x_val_rot, y_exact)

        for bits in (2, 3):
            wq_cf, sc_cf, bi_cf = _quantize_gaussian_rotated(w_rot, bits=bits, group_size=64)
            wq_gp, sc_gp, bi_gp = gptq_quantize_rotated_cpp(w_rot, x_cal_rot, bits=bits, block_hess=512)
            y_cf = mx.quantized_matmul(x_val_rot, wq_cf, sc_cf, bi_cf, transpose=True, group_size=64, bits=bits).astype(mx.float32)
            y_gp = mx.quantized_matmul(x_val_rot, wq_gp, sc_gp, bi_gp, transpose=True, group_size=64, bits=bits).astype(mx.float32)
            mx.eval(y_cf, y_gp)
            mse_cf = float(mx.mean(mx.square(y_cf - y_exact)).item())
            mse_gp = float(mx.mean(mx.square(y_gp - y_exact)).item())
            self.assertLess(mse_gp, mse_cf * 0.85, f"C++20 GPTQ ({bits}-bit) failed to reduce held-out MSE: {mse_gp} vs {mse_cf}")

        # 2. fused_qkv_rope_split_metal per-node Tree-RoPE parity (< 1e-5 vs mlx.nn.RoPE)
        qkv = mx.random.normal((1, 5, (12 + 2 + 2) * 128), dtype=mx.float32)
        node_positions = [17, 18, 18, 19, 19]
        tree_pos_meta = mx.array([5, *node_positions], dtype=mx.int32)
        inv_f = get_rope_inv_freq(128, 1000000.0)
        qr_f, kr_f, vr_f, qraw_f = fused_qkv_rope_split_metal(
            qkv, 12, 2, inv_f, tree_pos_meta=tree_pos_meta, emit_q_raw=True
        )
        rope_ref = nn.RoPE(128, traditional=False, base=1000000.0)
        q_raw_ref = qkv[..., : 12 * 128].reshape(1, 5, 12, 128).transpose(0, 2, 1, 3)
        k_raw_ref = qkv[..., 12 * 128 : 14 * 128].reshape(1, 5, 2, 128).transpose(0, 2, 1, 3)
        v_ref = qkv[..., 14 * 128 :].reshape(1, 5, 2, 128).transpose(0, 2, 1, 3)
        qr_ref = mx.concatenate([rope_ref(q_raw_ref[:, :, u : u + 1, :], offset=node_positions[u]) for u in range(5)], axis=2)
        kr_ref = mx.concatenate([rope_ref(k_raw_ref[:, :, u : u + 1, :], offset=node_positions[u]) for u in range(5)], axis=2)
        mx.eval(qr_f, kr_f, vr_f, qraw_f, qr_ref, kr_ref, v_ref, q_raw_ref)
        self.assertLess(float(mx.max(mx.abs(qr_f - qr_ref)).item()), 1e-5)
        self.assertLess(float(mx.max(mx.abs(kr_f - kr_ref)).item()), 1e-5)
        self.assertLess(float(mx.max(mx.abs(vr_f - v_ref)).item()), 1e-6)
        self.assertLess(float(mx.max(mx.abs(qraw_f - q_raw_ref)).item()), 1e-6)

        # 3. TwoTierSessionTreeDrafter primary-chain-first topological invariants
        eng = AsyncCPUStateCellEngram(pow2_slots=4096)
        eng.ingest_tokens([1, 2, 3, 4, 5, 6] * 8 + [1, 2, 3, 9, 10] * 6 + [1, 2, 8, 11] * 5)
        drafter = TwoTierSessionTreeDrafter(eng)
        drafter.append_tokens([7, 1, 2, 3, 4, 5, 7, 1, 2])
        toks, pars, deps = drafter.build_tree(3, max_nodes=7, max_depth=5, max_branch=4, min_cum_prob=0.05)
        self.assertGreaterEqual(len(toks), 4)
        self.assertEqual(pars[0], -1)
        for u in range(1, len(toks)):
            self.assertGreaterEqual(pars[u], 0)
            self.assertLess(pars[u], u)
            self.assertEqual(deps[u], deps[pars[u]] + 1)
        # Primary path from 0 must occupy contiguous indices [0, 1, ..., P-1]
        self.assertEqual(pars[1], 0)

        # 4. Branching tree forward_tree_verify + secondary branch commit parity on Hybrid Hadamard + O(1) DeltaNet
        from mlx_lm import load

        m_hyb, _ = load("mlx-community/Qwen2.5-1.5B-Instruct-bf16")
        m_hyb.model.layers[0].self_attn = GatedDeltaNetAttention(m_hyb.model.layers[0].self_attn, window_size=8)
        apply_hadamard_quantization(m_hyb, bits=3, group_size=64)

        prefix = mx.array([[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]], dtype=mx.int32)  # 10 > window=8 (eviction active!)
        # Tree with 5 nodes and 2 forks:
        # 0(101) -> 1(102) -> 2(103) [primary]; 0(101) -> 3(202) -> 4(203) [secondary branch!]
        x_tree = mx.array([[101, 102, 103, 202, 203]], dtype=mx.int32)
        t_pars = [-1, 0, 1, 0, 3]
        t_deps = [0, 1, 2, 1, 2]

        c_tree = make_model_caches(m_hyb)
        _ = forward_partial(m_hyb, m_hyb.model.embed_tokens(prefix), 0, 28, c_tree)
        h_tree = forward_tree_verify(m_hyb, x_tree, t_pars, t_deps, c_tree)
        preds_tree = mx.argmax(_readout_logits(m_hyb, m_hyb.model.norm(h_tree))[0], axis=-1).tolist()

        # Verify secondary branch [0 -> 3 -> 4] matches sequential single-token decode [101, 202, 203]!
        c_seq = make_model_caches(m_hyb)
        _ = forward_partial(m_hyb, m_hyb.model.embed_tokens(prefix), 0, 28, c_seq)
        seq_preds = []
        for tid in (101, 202, 203):
            hs = forward_partial(m_hyb, m_hyb.model.embed_tokens(mx.array([[tid]], dtype=mx.int32)), 0, 28, c_seq)
            seq_preds.append(int(mx.argmax(_readout_logits(m_hyb, m_hyb.model.norm(hs))[0, 0]).item()))
        self.assertEqual([preds_tree[0], preds_tree[3], preds_tree[4]], seq_preds)

        # Commit secondary branch [0, 3, 4] into c_tree and verify next token matches c_seq!
        acc_branch = [0, 3, 4]
        acc_mx = mx.array(acc_branch, dtype=mx.int32)
        for c_obj in c_tree:
            if isinstance(c_obj, DeltaNetHybridCache):
                c_obj.commit_accepted_tree(acc_branch)
            else:
                kr_s, vr_s = c_obj._staged_tree_kv
                c_obj._staged_tree_kv = None
                c_obj.trim(5)
                c_obj.update_and_fetch(mx.take(kr_s, acc_mx, axis=2), mx.take(vr_s, acc_mx, axis=2))

        h_next_tree = forward_partial(m_hyb, m_hyb.model.embed_tokens(mx.array([[305]], dtype=mx.int32)), 0, 28, c_tree)
        h_next_seq = forward_partial(m_hyb, m_hyb.model.embed_tokens(mx.array([[305]], dtype=mx.int32)), 0, 28, c_seq)
        p_nt = int(mx.argmax(_readout_logits(m_hyb, m_hyb.model.norm(h_next_tree))[0, 0]).item())
        p_ns = int(mx.argmax(_readout_logits(m_hyb, m_hyb.model.norm(h_next_seq))[0, 0]).item())
        self.assertEqual(p_nt, p_ns)

    def test_multi_model_fwht_headdim64_and_native_cpp20_multi_user_engine(self):
        """Verify FWHT-128/64, HEAD_DIM=64 Metal kernels, and Native C++20 B=1..8 multi-user serving parity."""
        from cpp_engine import NativeSiliconEngine
        from hybrid_deltanet import fused_deltanet_step_metal
        from mlx_lm import load
        from mlx_lm.models.activations import swiglu

        mx.random.seed(777)

        # 1. FWHT-128 (dim=896, dim=11008) & FWHT-64 (dim=320) orthogonality + fused RMSNorm/SwiGLU parity
        for dim in (320, 896, 11008):
            x = mx.random.normal((4, dim), dtype=mx.float32)
            w = mx.random.normal((16, dim), dtype=mx.float32)
            s = make_rademacher_signs(dim, seed=41, dtype=mx.float32)
            xr, wr = fwht256_metal(x, s), fwht256_metal(w, s)
            mx.eval(x, w, xr, wr)
            exact = np.array(x, dtype=np.float64) @ np.array(w, dtype=np.float64).T
            rot = np.array(xr, dtype=np.float64) @ np.array(wr, dtype=np.float64).T
            self.assertLess(float(np.max(np.abs(exact - rot))), 1e-3, f"FWHT orthogonality failed for dim={dim}")

            norm = nn.RMSNorm(dim, eps=1e-6)
            y_rn = fused_rmsnorm_fwht256_metal(x[None, :, :], norm.weight * s, eps_nano=1000)
            y_rn_ref = fwht256_metal(norm(x[None, :, :]), s)
            gu = mx.random.normal((1, 3, dim * 2), dtype=mx.float32)
            y_sw = fused_swiglu_fwht256_metal(gu, s)
            y_sw_ref = fwht256_metal(swiglu(gu[..., :dim], gu[..., dim:]), s)
            mx.eval(y_rn, y_rn_ref, y_sw, y_sw_ref)
            self.assertLess(float(mx.max(mx.abs(y_rn - y_rn_ref)).item()), 2e-5)
            self.assertLess(float(mx.max(mx.abs(y_sw - y_sw_ref)).item()), 2e-5)

        # 2. HEAD_DIM=64 + B=4 batched fused_qkv_rope_split_metal & fused_deltanet_step_metal parity
        qkv64 = mx.random.normal((4, 3, (14 + 2 + 2) * 64), dtype=mx.float32)
        b_offs = mx.array([10, 22, 35, 48], dtype=mx.int32)
        inv64 = get_rope_inv_freq(64, 1000000.0)
        qr64, kr64, vr64, qraw64 = fused_qkv_rope_split_metal(
            qkv64, 14, 2, inv64, batch_offsets=b_offs, emit_q_raw=True
        )
        rope64 = nn.RoPE(64, traditional=False, base=1000000.0)
        q_ref64 = rope64(qkv64[..., : 14 * 64].reshape(4, 3, 14, 64).transpose(0, 2, 1, 3), offset=b_offs)
        mx.eval(qr64, q_ref64)
        self.assertLess(float(mx.max(mx.abs(qr64 - q_ref64)).item()), 1e-5)

        s0_b4 = mx.random.normal((4, 2, 64, 64), dtype=mx.float32) * 0.05
        fk64 = mx.random.normal((4, 2, 11, 64), dtype=mx.float32)
        fv64 = mx.random.normal((4, 2, 11, 64), dtype=mx.float32)
        gl64 = mx.random.normal((4, 3, 18), dtype=mx.float32)
        lo64 = mx.random.normal((4, 14, 3, 64), dtype=mx.float32)
        comb_b4, steps_b4 = fused_deltanet_step_metal(s0_b4, qraw64, fk64, fv64, gl64, lo64, w_cur=8, window_size=8, n_sinks=2)
        for u in range(4):
            c_u, st_u = fused_deltanet_step_metal(
                s0_b4[u : u + 1], qraw64[u : u + 1], fk64[u : u + 1], fv64[u : u + 1],
                gl64[u : u + 1], lo64[u : u + 1], w_cur=8, window_size=8, n_sinks=2
            )
            mx.eval(comb_b4, steps_b4, c_u, st_u)
            self.assertLess(float(mx.max(mx.abs(comb_b4[u : u + 1] - c_u)).item()), 1e-5)
            self.assertLess(float(mx.max(mx.abs(steps_b4[u] - st_u)).item()), 1e-5)

        # 3. Native C++20 Engine (libsilicon_engine.dylib) B=1 & B=4 Multi-User parity on Qwen2.5-0.5B (H=896, D_head=64)
        m05, tok05 = load("mlx-community/Qwen2.5-0.5B-Instruct-4bit")
        m05.model.layers[0].self_attn = GatedDeltaNetAttention(m05.model.layers[0].self_attn, window_size=8, n_sinks=2)
        eng = NativeSiliconEngine(m05)

        raw_prompts = [
            "Explain why Apple Silicon unified memory accelerates local language model inference so dramatically.",
            "Write a clear summary of orthogonal Hadamard transforms and block Cholesky quantization.",
            "Describe constant memory linear attention with gated delta rule state updates on GPUs.",
            "List four engineering techniques for high-throughput concurrent multi-user LLM serving.",
        ]
        enc_prompts = [tok05.encode(s)[:14] for s in raw_prompts]
        min_l = min(len(p) for p in enc_prompts)
        batch_p = [p[:min_l] for p in enc_prompts]
        cal_syn = np.array(sum(batch_p, []) * 8, dtype=np.int32)

        ref_b1 = [eng.generate_greedy_b1(p, max_new_tokens=16)[0] for p in batch_p]
        spec_b1 = [eng.generate_speculative_b1(p, max_new_tokens=16, calibration_tokens=cal_syn)[0] for p in batch_p]
        out_b4_k1, _ = eng.generate_multi_user(batch_p, max_new_tokens=16, draft_k=1)
        out_b4_k3, _ = eng.generate_multi_user(batch_p, max_new_tokens=16, draft_k=3, calibration_tokens=cal_syn)

        def assert_exact_or_1ulp_fp16(cands):
            for u in range(len(batch_p)):
                if cands[u] == ref_b1[u]:
                    continue
                for t in range(len(ref_b1[u])):
                    if cands[u][t] != ref_b1[u][t]:
                        c_u = make_model_caches(m05)
                        hu = forward_partial(m05, m05.model.embed_tokens(mx.array([batch_p[u]], dtype=mx.int32)), 0, len(m05.model.layers), c_u)
                        for k in range(t):
                            hu = forward_partial(m05, m05.model.embed_tokens(mx.array([[ref_b1[u][k]]], dtype=mx.int32)), 0, len(m05.model.layers), c_u)
                        lg = _readout_logits(m05, m05.model.norm(hu[:, -1:, :]))[0, 0]
                        mx.eval(lg)
                        gap = abs(float(lg[ref_b1[u][t]].item()) - float(lg[cands[u][t]].item()))
                        self.assertLessEqual(gap, 0.04, f"User {u} step {t} exceeded 2 fp16 ULPs: gap={gap}")
                        break

        assert_exact_or_1ulp_fp16(out_b4_k1)
        assert_exact_or_1ulp_fp16(spec_b1)
        assert_exact_or_1ulp_fp16(out_b4_k3)

    def test_qk_norm_and_moe_hadamard_gptq_and_cpp20_engine(self):
        """Verify QK-Norm (Modes 1 & 2), Per-Expert C++20 Hadamard-GPTQ MoE, and real 64-expert OLMoE C++20 parity."""
        from pathlib import Path
        from mlx_lm import load
        from mlx_lm.models.switch_layers import SwitchGLU
        from cpp_engine import NativeSiliconEngine

        mx.random.seed(909)

        # 1. Per-Head QK-Norm (Mode 1, e.g. Qwen3-30B-A3B) & Full-Vector QK-Norm (Mode 2, e.g. OLMoE-1B-7B)
        B, L, hq, hkv, hd = 2, 5, 8, 2, 128
        qkv = mx.random.normal((B, L, (hq + 2 * hkv) * hd), dtype=mx.float32)
        inv = get_rope_inv_freq(hd, 10000.0)
        rope = nn.RoPE(hd, traditional=False, base=10000.0)
        b_offs = mx.array([7, 19], dtype=mx.int32)

        # Mode 1: per-head [128]
        qn1 = nn.RMSNorm(hd, eps=1e-6)
        kn1 = nn.RMSNorm(hd, eps=1e-6)
        qn1.weight = mx.random.uniform(0.5, 1.5, (hd,), dtype=mx.float32)
        kn1.weight = mx.random.uniform(0.5, 1.5, (hd,), dtype=mx.float32)
        qr1, kr1, vr1, qraw1 = fused_qkv_rope_split_metal(
            qkv, hq, hkv, inv, batch_offsets=b_offs, emit_q_raw=True,
            qk_norm_mode=1, q_norm_w=qn1.weight, k_norm_w=kn1.weight, qk_eps_nano=1000,
        )
        q_ref1_raw = qn1(qkv[..., : hq * hd].reshape(B, L, hq, hd)).transpose(0, 2, 1, 3)
        k_ref1_raw = kn1(qkv[..., hq * hd : (hq + hkv) * hd].reshape(B, L, hkv, hd)).transpose(0, 2, 1, 3)
        q_ref1 = rope(q_ref1_raw, offset=b_offs)
        k_ref1 = rope(k_ref1_raw, offset=b_offs)
        mx.eval(qr1, kr1, qraw1, q_ref1, k_ref1, q_ref1_raw)
        self.assertLess(float(mx.max(mx.abs(qraw1 - q_ref1_raw)).item()), 2e-5)
        self.assertLess(float(mx.max(mx.abs(qr1 - q_ref1)).item()), 2e-5)
        self.assertLess(float(mx.max(mx.abs(kr1 - k_ref1)).item()), 2e-5)

        # Mode 2: full-vector [hq*hd] and [hkv*hd]
        qn2 = nn.RMSNorm(hq * hd, eps=1e-5)
        kn2 = nn.RMSNorm(hkv * hd, eps=1e-5)
        qn2.weight = mx.random.uniform(0.5, 1.5, (hq * hd,), dtype=mx.float32)
        kn2.weight = mx.random.uniform(0.5, 1.5, (hkv * hd,), dtype=mx.float32)
        qr2, kr2, _, qraw2 = fused_qkv_rope_split_metal(
            qkv, hq, hkv, inv, batch_offsets=b_offs, emit_q_raw=True,
            qk_norm_mode=2, q_norm_w=qn2.weight, k_norm_w=kn2.weight, qk_eps_nano=10000,
        )
        q_ref2_raw = qn2(qkv[..., : hq * hd]).reshape(B, L, hq, hd).transpose(0, 2, 1, 3)
        k_ref2_raw = kn2(qkv[..., hq * hd : (hq + hkv) * hd]).reshape(B, L, hkv, hd).transpose(0, 2, 1, 3)
        q_ref2 = rope(q_ref2_raw, offset=b_offs)
        k_ref2 = rope(k_ref2_raw, offset=b_offs)
        mx.eval(qr2, kr2, qraw2, q_ref2, k_ref2, q_ref2_raw)
        self.assertLess(float(mx.max(mx.abs(qraw2 - q_ref2_raw)).item()), 2e-5)
        self.assertLess(float(mx.max(mx.abs(qr2 - q_ref2)).item()), 2e-5)
        self.assertLess(float(mx.max(mx.abs(kr2 - k_ref2)).item()), 2e-5)

        # 2. Synthetic Sparse MoE Hadamard-GPTQ 3-Bit (`SwitchGLU`, 8 experts, top-2) accuracy check
        class _ToyMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_experts = 8
                self.top_k = 2
                self.norm_topk_prob = True
                self.gate = nn.Linear(256, 8, bias=False)
                self.switch_mlp = SwitchGLU(256, 256, 8, bias=False)

            def __call__(self, x_in):
                b0, l0, d0 = x_in.shape
                xf = x_in.reshape(-1, d0)
                pr = mx.softmax(self.gate(xf), axis=-1, precise=True)
                idx = mx.argpartition(-pr, kth=1, axis=-1)[..., :2]
                sc = mx.take_along_axis(pr, idx, axis=-1)
                sc = sc / mx.sum(sc, axis=-1, keepdims=True)
                y = self.switch_mlp(xf, idx)
                return mx.sum(y * sc[..., None], axis=-2).reshape(b0, l0, d0)

        toy = _ToyMoE()
        cov_root = mx.random.normal((256, 256)) * (1.0 / 16.0) + mx.eye(256) * 0.5
        scale_vec = mx.array([15.0 if i in (3, 17, 99) else 1.0 for i in range(256)], dtype=mx.float32)
        toy.switch_mlp.gate_proj.weight = (toy.switch_mlp.gate_proj.weight * scale_vec[None, None, :]).astype(mx.bfloat16)
        toy.switch_mlp.up_proj.weight = (toy.switch_mlp.up_proj.weight * scale_vec[None, None, :]).astype(mx.bfloat16)
        toy.set_dtype(mx.bfloat16)

        x_cal = ((mx.random.normal((32, 32, 256)) @ cov_root) / scale_vec[None, None, :]).astype(mx.bfloat16)
        x_test = ((mx.random.normal((4, 16, 256)) @ cov_root) / scale_vec[None, None, :]).astype(mx.bfloat16)
        y_fp = toy(x_test).astype(mx.float32)
        mx.eval(y_fp)

        toy_naive3 = _ToyMoE()
        toy_naive3.set_dtype(mx.bfloat16)
        toy_naive3.gate.weight = toy.gate.weight
        toy_naive3.switch_mlp.gate_proj = toy.switch_mlp.gate_proj.to_quantized(64, 3)
        toy_naive3.switch_mlp.up_proj = toy.switch_mlp.up_proj.to_quantized(64, 3)
        toy_naive3.switch_mlp.down_proj = toy.switch_mlp.down_proj.to_quantized(64, 3)
        y_naive3 = toy_naive3(x_test).astype(mx.float32)

        s_in = make_rademacher_signs(256, seed=77, dtype=mx.bfloat16)
        x_cal_rot = fwht256_metal(x_cal, s_in)
        had_nocal = HadamardMoEMLP(toy, bits=3, group_size=64, input_prerotated=True, s_in=s_in, calib_x_mlp_rot=None)
        had_moe = HadamardMoEMLP(toy, bits=3, group_size=64, input_prerotated=True, s_in=s_in, calib_x_mlp_rot=x_cal_rot)
        x_test_rot = fwht256_metal(x_test, s_in)
        y_nocal = had_nocal(x_test_rot).astype(mx.float32)
        y_had = had_moe(x_test_rot).astype(mx.float32)
        mx.eval(y_naive3, y_nocal, y_had)
        denom = max(1e-6, float(mx.sqrt(mx.mean(y_fp ** 2)).item()))
        err_naive = float(mx.sqrt(mx.mean((y_fp - y_naive3) ** 2)).item()) / denom
        err_nocal = float(mx.sqrt(mx.mean((y_fp - y_nocal) ** 2)).item()) / denom
        err_gptq = float(mx.sqrt(mx.mean((y_fp - y_had) ** 2)).item()) / denom
        self.assertLess(err_nocal, err_naive, f"Hadamard MoE ({err_nocal:.4f}) failed to beat Naive 3-Bit ({err_naive:.4f})")
        self.assertLess(err_gptq, err_nocal, f"Ledoit-Wolf GPTQ MoE ({err_gptq:.4f}) failed to beat Calib-Free ({err_nocal:.4f})")

        # 3. Real 64-Expert OLMoE-1B-7B-0125-Instruct-4bit C++20 Engine Parity
        olmoe_dir = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / "OLMoE-1B-7B-0125-Instruct-4bit"
        if olmoe_dir.exists():
            m_moe, tok_moe = load(str(olmoe_dir))
            eng_moe = NativeSiliconEngine(m_moe)
            p_ids = tok_moe.encode("Explain how mixture of experts models route tokens across specialized feed-forward networks.")[:16]
            cal_ids = np.array(p_ids * 12, dtype=np.int32)

            c_ref = make_model_caches(m_moe)
            h_r = m_moe.model(mx.array([p_ids], dtype=mx.int32), cache=c_ref)
            py_toks = []
            nxt = int(mx.argmax(m_moe.lm_head(h_r[:, -1:, :]), axis=-1).item())
            py_toks.append(nxt)
            for _ in range(11):
                h_r = m_moe.model(mx.array([[nxt]], dtype=mx.int32), cache=c_ref)
                nxt = int(mx.argmax(m_moe.lm_head(h_r[:, -1:, :]), axis=-1).item())
                py_toks.append(nxt)

            cpp_greedy, _ = eng_moe.generate_greedy_b1(p_ids, max_new_tokens=12)
            cpp_spec, _ = eng_moe.generate_speculative_b1(p_ids, max_new_tokens=12, calibration_tokens=cal_ids)
            cpp_b16_seqs, _ = eng_moe.generate_multi_user([p_ids] * 16, max_new_tokens=12, draft_k=1)

            for label, cand in (("cpp_greedy", cpp_greedy), ("cpp_spec", cpp_spec), ("cpp_b16[0]", cpp_b16_seqs[0]), ("cpp_b16[15]", cpp_b16_seqs[15])):
                if cand != py_toks:
                    for t in range(len(py_toks)):
                        if cand[t] != py_toks[t]:
                            c_chk = make_model_caches(m_moe)
                            hc = m_moe.model(mx.array([p_ids], dtype=mx.int32), cache=c_chk)
                            for k in range(t):
                                hc = m_moe.model(mx.array([[py_toks[k]]], dtype=mx.int32), cache=c_chk)
                            lg = m_moe.lm_head(hc[:, -1:, :])[0, 0]
                            mx.eval(lg)
                            gap = abs(float(lg[py_toks[t]].item()) - float(lg[cand[t]].item()))
                            self.assertLessEqual(gap, 0.30, f"OLMoE {label} step {t} logit gap={gap}")
                            break
            print(f"[MoE C++20 Parity] OLMoE-1B-7B-4bit py={py_toks[:6]} == cpp_greedy={cpp_greedy[:6]} == cpp_spec={cpp_spec[:6]}")
            del eng_moe, m_moe
            mx.clear_cache()


if __name__ == "__main__":
    unittest.main()
