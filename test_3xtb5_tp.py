"""Automated Verification Suite for 3x 80 Gbps (240 Gbps) Thunderbolt 5 RDMA & C++20 TP=2.

Verifies:
  1. 1x / 2x / 3x Thunderbolt 5 RDMA cable bonding sizing advisor (`cli.py`, `mcp_server.py`) & link auto-detection
  2. `tp_sharding.py` `TP=2` mathematical equivalence vs unsharded `TP=1` across:
       - Dense BF16 Attention + SwiGLU MLP
       - Dense 3-Bit Hadamard-GPTQ (`HadamardQuantizedLinear` / `HadamardSwiGLUMLP`)
       - Sparse MoE (`SwitchGLU` / `HadamardMoEMLP`)
       - `GatedDeltaNetAttention` (3:1 O(1) hybrid attention)
       - Vocab-Parallel Argmax (`lm_head` row-sharded global argmax)
  3. `Silicon3RailRDMA` (`silicon_rdma.py`) collective parity (`all_sum` / `all_gather` BF16 & FP32)
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli import detect_tb5_rdma_links, recommend_apple_silicon_sizing
from hadamard_metal import (
    HadamardMoEMLP,
    HadamardQuantizedLinear,
    HadamardSwiGLUMLP,
)
from hybrid_deltanet import DeltaNetHybridCache, GatedDeltaNetAttention
from mcp_server import SiliconMCPServer
import silicon_rdma
from tp_sharding import _row_shard_linear, _shard_attention, _shard_mlp, compute_vocab_slice


class TestTB5SizingAdvisor(unittest.TestCase):
    def test_01_tb5_cable_bonding_1x_2x_3x_scaling(self) -> None:
        r1 = recommend_apple_silicon_sizing(
            model_params_b=70.6, concurrent_users=8, context_length=32768, preset="fast", tb5_cables=1
        )
        r2 = recommend_apple_silicon_sizing(
            model_params_b=70.6, concurrent_users=8, context_length=32768, preset="fast", tb5_cables=2
        )
        r3 = recommend_apple_silicon_sizing(
            model_params_b=70.6, concurrent_users=8, context_length=32768, preset="fast", tb5_cables=3
        )
        self.assertGreaterEqual(r1["recommended_nodes"], 2)
        self.assertEqual(r1["tb5_cables_per_pair"], 1)
        self.assertEqual(r1["tb5_fabric_gbps"], 80)
        self.assertEqual(r2["tb5_cables_per_pair"], 2)
        self.assertEqual(r2["tb5_fabric_gbps"], 160)
        self.assertEqual(r3["tb5_cables_per_pair"], 3)
        self.assertEqual(r3["tb5_fabric_gbps"], 240)
        self.assertEqual(r3["tb5_cables_source"], "explicit")
        self.assertLess(r1["tp_decode_scaling_factor"], r2["tp_decode_scaling_factor"])
        self.assertLess(r2["tp_decode_scaling_factor"], r3["tp_decode_scaling_factor"])
        self.assertLess(r1["estimated_prefill_tok_per_sec"], r2["estimated_prefill_tok_per_sec"])
        self.assertLess(r2["estimated_prefill_tok_per_sec"], r3["estimated_prefill_tok_per_sec"])

    def test_02_tb5_invalid_cable_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            recommend_apple_silicon_sizing(model_params_b=70.6, concurrent_users=8, tb5_cables=4)
        with self.assertRaises(ValueError):
            recommend_apple_silicon_sizing(model_params_b=70.6, concurrent_users=8, tb5_cables=0)

    def test_03_tb5_auto_detect_and_cli_subcommand(self) -> None:
        links = detect_tb5_rdma_links()
        self.assertIn("active_rdma_devices", links)
        self.assertIn("active_tb5_cables", links)
        self.assertEqual(links["aggregate_fabric_gbps"], links["active_tb5_cables"] * 80)

        out = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "cli.py"),
                "sizing",
                "--params-b",
                "70.6",
                "--users",
                "8",
                "--context",
                "32768",
                "--preset",
                "fast",
                "--tb5-cables",
                "3",
            ],
            text=True,
        )
        parsed = json.loads(out)
        self.assertEqual(parsed["tb5_cables_per_pair"], 3)
        self.assertEqual(parsed["tb5_fabric_gbps"], 240)

    def test_04_mcp_sizing_and_hardware_status_tb5_fields(self) -> None:
        srv = SiliconMCPServer()
        try:
            sz_resp = srv.handle_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "recommend_apple_silicon_sizing",
                        "arguments": {
                            "model_params_b": 70.6,
                            "concurrent_users": 8,
                            "context_length": 32768,
                            "preset": "fast",
                            "tb5_cables": 2,
                        },
                    },
                }
            )
            assert sz_resp is not None
            sz = json.loads(sz_resp["result"]["content"][0]["text"])
            self.assertEqual(sz["tb5_cables_per_pair"], 2)
            self.assertEqual(sz["tb5_fabric_gbps"], 160)

            hw_resp = srv.handle_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "get_silicon_hardware_status", "arguments": {}},
                }
            )
            assert hw_resp is not None
            hw = json.loads(hw_resp["result"]["content"][0]["text"])
            self.assertIn("active_tb5_cables", hw)
            self.assertIn("tb5_aggregate_fabric_gbps", hw)
        finally:
            srv.close()


class _TinyAttention(nn.Module):
    def __init__(self, hidden: int = 512, n_heads: int = 8, n_kv_heads: int = 4, head_dim: int = 64):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.rope = nn.RoPE(head_dim, traditional=False)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q)
        k = self.rope(k)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden: int = 512, inter: int = 1024):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinySwitchLinear(nn.Module):
    def __init__(self, n_experts: int, out_dim: int, in_dim: int):
        super().__init__()
        self.weight = mx.random.normal((n_experts, out_dim, in_dim), dtype=mx.bfloat16) * 0.05

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: [N, 1, in_dim] or [N, K, in_dim], indices: [N, K]
        return mx.gather_mm(x, self.weight.swapaxes(-1, -2), rhs_indices=indices)


class _TinySwitchMoEMLP(nn.Module):
    def __init__(self, hidden: int = 512, inter: int = 512, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.num_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden, n_experts, bias=False)

        class _Switch(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = _TinySwitchLinear(n_experts, inter, hidden)
                self.up_proj = _TinySwitchLinear(n_experts, inter, hidden)
                self.down_proj = _TinySwitchLinear(n_experts, hidden, inter)

        self.switch_mlp = _Switch()

    def __call__(self, x: mx.array) -> mx.array:
        B, L, H = x.shape
        x_flat = x.reshape(B * L, H)
        gates = mx.softmax(self.gate(x_flat).astype(mx.float32), axis=-1)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[:, -self.top_k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        x_exp = x_flat[:, None, None, :]
        g = self.switch_mlp.gate_proj(x_exp, inds)
        u = self.switch_mlp.up_proj(x_exp, inds)
        mid = nn.silu(g) * u
        y = self.switch_mlp.down_proj(mid, inds).squeeze(-2)
        out = mx.sum(y * scores[..., None].astype(y.dtype), axis=1)
        return out.reshape(B, L, H)


class TestTP2MathematicalEquivalence(unittest.TestCase):
    def test_01_dense_bf16_attention_and_swiglu_tp2_equivalence(self) -> None:
        mx.random.seed(42)
        x = mx.random.normal((1, 8, 512), dtype=mx.bfloat16)

        attn_full = _TinyAttention(512, 8, 4, 64)
        attn_full.set_dtype(mx.bfloat16)
        attn_r0 = copy.deepcopy(attn_full)
        attn_r1 = copy.deepcopy(attn_full)
        _shard_attention(attn_r0, rank=0, world_size=2)
        _shard_attention(attn_r1, rank=1, world_size=2)

        y_ref = attn_full(x).astype(mx.float32)
        y_tp2 = (attn_r0(x) + attn_r1(x)).astype(mx.float32)
        mx.eval(y_ref, y_tp2)
        max_diff = float(mx.max(mx.abs(y_ref - y_tp2)).item())
        self.assertLess(max_diff, 2e-2, f"BF16 Attention TP=2 max diff too large: {max_diff}")

        mlp_full = _TinySwiGLUMLP(512, 1024)
        mlp_full.set_dtype(mx.bfloat16)
        mlp_r0 = copy.deepcopy(mlp_full)
        mlp_r1 = copy.deepcopy(mlp_full)
        _shard_mlp(mlp_r0, rank=0, world_size=2)
        _shard_mlp(mlp_r1, rank=1, world_size=2)

        m_ref = mlp_full(x).astype(mx.float32)
        m_tp2 = (mlp_r0(x) + mlp_r1(x)).astype(mx.float32)
        mx.eval(m_ref, m_tp2)
        mlp_diff = float(mx.max(mx.abs(m_ref - m_tp2)).item())
        self.assertLess(mlp_diff, 2e-2, f"BF16 SwiGLU TP=2 max diff too large: {mlp_diff}")

    def test_02_dense_3bit_hadamard_swiglu_tp2_equivalence(self) -> None:
        mx.random.seed(43)
        x = mx.random.normal((1, 8, 512), dtype=mx.bfloat16)
        # inter=1024 -> local=512 (both divisible by FWHT-256 -> exact zero-math slice!)
        donor_mlp = _TinySwiGLUMLP(512, 1024)
        donor_mlp.set_dtype(mx.bfloat16)
        had_full = HadamardSwiGLUMLP(donor_mlp, bits=3, group_size=64)
        had_r0 = copy.deepcopy(had_full)
        had_r1 = copy.deepcopy(had_full)
        _shard_mlp(had_r0, rank=0, world_size=2)
        _shard_mlp(had_r1, rank=1, world_size=2)

        y_ref = had_full(x).astype(mx.float32)
        y_tp2 = (had_r0(x) + had_r1(x)).astype(mx.float32)
        mx.eval(y_ref, y_tp2)
        max_diff = float(mx.max(mx.abs(y_ref - y_tp2)).item())
        self.assertLess(max_diff, 2e-2, f"3-bit HadamardSwiGLUMLP TP=2 max diff too large: {max_diff}")

    def test_03_sparse_moe_switchglu_and_hadamard_moe_tp2_equivalence(self) -> None:
        mx.random.seed(44)
        x = mx.random.normal((1, 4, 512), dtype=mx.bfloat16)

        # Standard SwitchGLU MoE
        moe_full = _TinySwitchMoEMLP(hidden=512, inter=512, n_experts=8, top_k=2)
        moe_full.gate.set_dtype(mx.bfloat16)
        moe_r0 = copy.deepcopy(moe_full)
        moe_r1 = copy.deepcopy(moe_full)
        _shard_mlp(moe_r0, rank=0, world_size=2)
        _shard_mlp(moe_r1, rank=1, world_size=2)

        y_ref = moe_full(x).astype(mx.float32)
        y_tp2 = (moe_r0(x) + moe_r1(x)).astype(mx.float32)
        mx.eval(y_ref, y_tp2)
        moe_diff = float(mx.max(mx.abs(y_ref - y_tp2)).item())
        self.assertLess(moe_diff, 2e-2, f"SwitchGLU MoE TP=2 max diff too large: {moe_diff}")

        # 3-Bit HadamardMoEMLP with inter=768 -> 384 (exercises FWHT-256 -> FWHT-128 re-rotation!)
        moe_768 = _TinySwitchMoEMLP(hidden=512, inter=768, n_experts=8, top_k=2)
        moe_768.gate.set_dtype(mx.bfloat16)
        hmoe_full = HadamardMoEMLP(moe_768, bits=3, group_size=64)
        hmoe_r0 = copy.deepcopy(hmoe_full)
        hmoe_r1 = copy.deepcopy(hmoe_full)
        _shard_mlp(hmoe_r0, rank=0, world_size=2)
        _shard_mlp(hmoe_r1, rank=1, world_size=2)

        self.assertEqual(hmoe_r0.inter_dim, 384)
        self.assertEqual(hmoe_r1.inter_dim, 384)
        hy_ref = hmoe_full(x).astype(mx.float32)
        hy_tp2 = (hmoe_r0(x) + hmoe_r1(x)).astype(mx.float32)
        mx.eval(hy_ref, hy_tp2)
        # Re-quantized after 256->128 rotation: verify high cosine similarity (>0.96)
        cos = float(
            (mx.sum(hy_ref * hy_tp2) / (mx.sqrt(mx.sum(hy_ref * hy_ref)) * mx.sqrt(mx.sum(hy_tp2 * hy_tp2)) + 1e-8)).item()
        )
        self.assertGreater(cos, 0.95, f"HadamardMoEMLP 768->384 TP=2 cosine similarity too low: {cos:.4f}")

    def test_04_gated_deltanet_attention_tp2_equivalence(self) -> None:
        mx.random.seed(45)
        x = mx.random.normal((1, 12, 512), dtype=mx.bfloat16)
        base_attn = _TinyAttention(512, 8, 4, 64)
        base_attn.set_dtype(mx.bfloat16)
        dn_full = GatedDeltaNetAttention(base_attn, window_size=8)
        dn_r0 = GatedDeltaNetAttention(copy.deepcopy(base_attn), window_size=8)
        dn_r1 = GatedDeltaNetAttention(copy.deepcopy(base_attn), window_size=8)
        dn_r0.update(dn_full.parameters())
        dn_r1.update(dn_full.parameters())
        _shard_attention(dn_r0, rank=0, world_size=2)
        _shard_attention(dn_r1, rank=1, world_size=2)

        c_full = DeltaNetHybridCache(window_size=8)
        c_r0 = DeltaNetHybridCache(window_size=8)
        c_r1 = DeltaNetHybridCache(window_size=8)

        y_ref = dn_full(x, mask=None, cache=c_full).astype(mx.float32)
        y_tp2 = (dn_r0(x, mask=None, cache=c_r0) + dn_r1(x, mask=None, cache=c_r1)).astype(mx.float32)
        mx.eval(y_ref, y_tp2)
        max_diff = float(mx.max(mx.abs(y_ref - y_tp2)).item())
        self.assertLess(max_diff, 3e-2, f"GatedDeltaNetAttention TP=2 max diff too large: {max_diff}")

    def test_05_vocab_parallel_argmax_exact_equivalence(self) -> None:
        mx.random.seed(46)
        vocab = 152064
        hidden = 512
        x = mx.random.normal((1, 8, hidden), dtype=mx.bfloat16)
        lm_full = nn.Linear(hidden, vocab, bias=False)
        lm_full.set_dtype(mx.bfloat16)

        v0_off, v0_len = compute_vocab_slice(vocab, rank=0, world_size=2)
        v1_off, v1_len = compute_vocab_slice(vocab, rank=1, world_size=2)
        self.assertEqual(v0_off, 0)
        self.assertEqual(v0_len + v1_len, vocab)
        self.assertEqual(v1_off, v0_len)

        lm_r0 = copy.deepcopy(lm_full)
        lm_r1 = copy.deepcopy(lm_full)
        _row_shard_linear(lm_r0, v0_off, v0_off + v0_len)
        _row_shard_linear(lm_r1, v1_off, v1_off + v1_len)

        ref_ids = mx.argmax(lm_full(x), axis=-1)

        l0 = lm_r0(x).astype(mx.float32)
        l1 = lm_r1(x).astype(mx.float32)
        val0 = mx.max(l0, axis=-1)
        idx0 = mx.argmax(l0, axis=-1) + v0_off
        val1 = mx.max(l1, axis=-1)
        idx1 = mx.argmax(l1, axis=-1) + v1_off
        tp2_ids = mx.where(val1 > val0, idx1, idx0)

        mx.eval(ref_ids, tp2_ids)
        self.assertEqual(ref_ids.tolist(), tp2_ids.tolist())

    def test_06_vocab_parallel_logsumexp_and_cpp_perplexity_parity(self) -> None:
        import numpy as np
        from mlx_lm.models import llama
        from benchmark_all import eval_perplexity
        from cpp_engine import NativeSiliconEngine

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=1024,
            tie_word_embeddings=False,
        )
        m = llama.Model(args)
        mx.eval(m.parameters())
        toks = np.random.RandomState(7).randint(0, 1024, size=320, dtype=np.int32)
        py_ppl = eval_perplexity(m, toks, seq_len=64, n_chunks=4)
        eng = NativeSiliconEngine(m)
        cpp_ppl = eng.eval_perplexity(toks, seq_len=64, n_chunks=4)
        self.assertLess(abs(py_ppl - cpp_ppl) / py_ppl, 1e-3)
        # Also verify adaptive speculative decode maintains bit-exact greedy parity on repeated & random prompts
        rep_prompt = [10, 20, 30, 40, 10, 20, 30, 40, 10, 20]
        g_ids, _ = eng.generate_greedy_b1(rep_prompt, max_new_tokens=16)
        s_ids, _ = eng.generate_speculative_b1(rep_prompt, max_new_tokens=16, calibration_tokens=toks)
        self.assertEqual(g_ids, s_ids)


class TestSilicon3RailRDMA(unittest.TestCase):
    def test_01_silicon_rdma_dylib_and_c_abi_symbols(self) -> None:
        lib = silicon_rdma._load_lib()
        required_symbols = (
            "silicon_rdma_init_group",
            "silicon_rdma_init_group_ex",
            "silicon_rdma_rank",
            "silicon_rdma_size",
            "silicon_rdma_num_rails",
            "silicon_rdma_free_group",
            "silicon_rdma_configure",
            "silicon_rdma_all_sum_raw",
            "silicon_rdma_all_gather_raw",
            "silicon_rdma_bench_mlx_all_sum_us",
            "silicon_rdma_verify_mlx_all_sum",
            "silicon_rdma_verify_mlx_all_gather",
            "silicon_rdma_barrier",
        )
        for sym in required_symbols:
            self.assertTrue(hasattr(lib, sym), f"Missing C ABI symbol in libsilicon_rdma.dylib: {sym}")

    def test_02_two_node_3rail_collective_parity(self) -> None:
        if os.environ.get("SILICON_RUN_2NODE_RDMA_TESTS", "0") != "1":
            self.skipTest("Set SILICON_RUN_2NODE_RDMA_TESTS=1 to run live 2-node 3x TB5 RDMA collective parity")
        peer_host = os.environ.get("SILICON_RDMA_PEER_HOST", "studio2")

        def _get_ip(cmd: str) -> str:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""

        coord_ip = os.environ.get("SILICON_RDMA_COORD_IP") or _get_ip("ipconfig getifaddr en0 || ipconfig getifaddr en1") or "127.0.0.1"
        peer_ip = (
            os.environ.get("SILICON_RDMA_PEER_IP")
            or _get_ip(f"ssh -o BatchMode=yes -o ConnectTimeout=3 {peer_host} 'ipconfig getifaddr en0 || ipconfig getifaddr en1'")
            or peer_host
        )
        devices = [d.strip() for d in os.environ.get("SILICON_RDMA_DEVICES", "rdma_en9,rdma_en3,rdma_en4").split(",") if d.strip()]
        mlx_launch = str(Path(sys.executable).parent / "mlx.launch")

        hostfile_payload = [
            {"ssh": "127.0.0.1", "ips": [coord_ip], "rdma": [None, devices]},
            {"ssh": peer_host, "ips": [peer_ip], "rdma": [devices, None]},
        ]
        with tempfile.NamedTemporaryFile("w", suffix="_3xtb5_hosts.json", delete=False) as tf:
            json.dump(hostfile_payload, tf)
            hostfile_path = tf.name
        try:
            res = subprocess.run(
                [
                    mlx_launch,
                    "--backend",
                    "jaccl",
                    "--hostfile",
                    hostfile_path,
                    "--starting-port",
                    "32700",
                    "--",
                    sys.executable,
                    str(ROOT / "silicon_rdma.py"),
                    "--verify",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(res.returncode, 0, f"2-node 3-rail RDMA verify failed:\n{res.stdout}\n{res.stderr}")
            self.assertIn("[PASS]", res.stdout)
        finally:
            try:
                os.unlink(hostfile_path)
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
