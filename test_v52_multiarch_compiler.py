"""Test suite for SiliconLLM v5.2 Multi-Arch Native MLX/GGUF & Nemotron-H Compiler."""
from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.graph_ir import IROp, SiliconGraphIR
from compiler.mlx_tracer import (
    GGUFInspector,
    SiliconUniversalCompiler,
    _SiliconBienenelfe1ForCausalLM,
    _SiliconCompiledNemotronMLP,
    _SiliconCompiledSwitchMLPReLU2,
    _SiliconGGUFTransformer,
    _SiliconMiniCPM5MoEForCausalLM,
    _import_switch_layers,
)


def _cosine_sim(a: mx.array, b: mx.array) -> float:
    af = np.asarray(a.astype(mx.float32)).reshape(-1)
    bf = np.asarray(b.astype(mx.float32)).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


class TestV52MultiArchCompiler(unittest.TestCase):
    def test_01_wired_limit_stream_context_and_restore(self) -> None:
        comp = SiliconUniversalCompiler()
        self.assertIsNotNone(comp._gen_stream)

        # Verify normal enter/exit restores wired limit cleanly
        orig_limit = None
        if mx.metal.is_available() and hasattr(mx, "set_wired_limit"):
            orig_limit = int(mx.set_wired_limit(0))
            mx.set_wired_limit(orig_limit)

        with comp._silicon_wired_stream_context() as st:
            self.assertEqual(st, comp._gen_stream)
            a = mx.ones((4, 4), dtype=mx.float16) + mx.ones((4, 4), dtype=mx.float16)
            mx.eval(a)
            self.assertEqual(float(a[0, 0].item()), 2.0)

        if orig_limit is not None:
            after_limit = int(mx.set_wired_limit(orig_limit))
            mx.set_wired_limit(orig_limit)
            self.assertEqual(after_limit, orig_limit)

        # Verify exception path also restores wired limit cleanly
        with self.assertRaises(RuntimeError):
            with comp._silicon_wired_stream_context():
                raise RuntimeError("intentional_unwind_check")

        if orig_limit is not None:
            after_exc_limit = int(mx.set_wired_limit(orig_limit))
            mx.set_wired_limit(orig_limit)
            self.assertEqual(after_exc_limit, orig_limit)

    def test_02_nemotron_h_switch_mlp_relu2_compiled_parity(self) -> None:
        try:
            from mlx_lm.layers.moe import SwitchMLP
        except ImportError:
            from mlx_lm.models.switch_layers import SwitchMLP

        mx.random.seed(123)
        D, I, E, top_k = 128, 128, 8, 2

        class _MockNemotronMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.up_proj = nn.QuantizedLinear.from_linear(nn.Linear(D, I, bias=False), group_size=64, bits=4)
                self.down_proj = nn.QuantizedLinear.from_linear(nn.Linear(I, D, bias=False), group_size=64, bits=4)

            def __call__(self, x: mx.array) -> mx.array:
                return self.down_proj(nn.relu2(self.up_proj(x)))

        class _MockNemotronMoE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.switch_mlp = SwitchMLP(D, I, E, activation=nn.ReLU2())
                nn.quantize(self.switch_mlp, group_size=64, bits=4)
                self.shared_experts = _MockNemotronMLP()

            def __call__(self, x: mx.array, inds: mx.array) -> mx.array:
                y = self.switch_mlp(x, inds).mean(axis=-2)
                return y + self.shared_experts(x)

        class _MockBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = nn.RMSNorm(D)
                self.mixer = _MockNemotronMoE()

        class _MockNemotronModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.args = SimpleNamespace(model_type="nemotron_h")
                self.backbone = SimpleNamespace(layers=[_MockBlock()], norm_f=nn.RMSNorm(D))

        m = _MockNemotronModel()
        mx.eval(m.parameters())

        # Reference outputs for decode (L=1, unsorted) and prefill (L=40, sorted since 40*2=80 >= 64)
        x_dec = mx.random.normal((1, 1, D)).astype(mx.float16)
        inds_dec = mx.array([[[0, 3]]], dtype=mx.uint32)
        ref_dec = m.backbone.layers[0].mixer(x_dec, inds_dec)

        x_pre = mx.random.normal((1, 40, D)).astype(mx.float16)
        inds_pre = mx.random.randint(0, E, shape=(1, 40, top_k)).astype(mx.uint32)
        ref_pre = m.backbone.layers[0].mixer(x_pre, inds_pre)
        mx.eval(ref_dec, ref_pre)

        comp = SiliconUniversalCompiler()
        ir = SiliconGraphIR("nemotron-mock", "nemotron_h", "mlx_module", D, 1, 256)
        ir.add_node(IROp.OP_MOE_SWITCH, "moe", inputs=["x"], outputs=["y"])
        ir.validate()
        stats = comp.compile_and_bind(m, ir)

        self.assertEqual(stats["compiled_switch_mlp_relu2"], 1)
        self.assertIsInstance(m.backbone.layers[0].mixer.switch_mlp, _SiliconCompiledSwitchMLPReLU2)
        self.assertIsInstance(m.backbone.layers[0].mixer.shared_experts, _SiliconCompiledNemotronMLP)

        out_dec = m.backbone.layers[0].mixer(x_dec, inds_dec)
        out_pre = m.backbone.layers[0].mixer(x_pre, inds_pre)
        mx.eval(out_dec, out_pre)

        self.assertGreaterEqual(_cosine_sim(ref_dec, out_dec), 0.99999)
        self.assertGreaterEqual(_cosine_sim(ref_pre, out_pre), 0.99999)

    def test_03_bienenelfe1_synthetic_bind_parity_and_generate(self) -> None:
        mx.random.seed(21)
        cfg = {
            "model_type": "bienenelfe1",
            "vocab_size": 128,
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 2000.0,
            "sliding_window": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "norm_topk_prob": False,
            "tie_word_embeddings": False,
        }
        model = _SiliconBienenelfe1ForCausalLM(cfg)
        nn.quantize(
            model,
            group_size=64,
            bits=4,
            mode="affine",
            class_predicate=lambda p, m: hasattr(m, "to_quantized") and not p.endswith(".gate"),
        )
        mx.eval(model.parameters())

        inp = mx.array([[1, 5, 9, 12]], dtype=mx.int32)
        ref_logits = model(inp)
        mx.eval(ref_logits)

        comp = SiliconUniversalCompiler()
        ir = comp.compile_mlx_module(model, model_id="bienenelfe1-synth")
        stats = comp.compile_and_bind(model, ir)
        self.assertEqual(stats["fused_qkv_patched"], 2)
        self.assertGreaterEqual(stats["compiled_norms"], 9)

        bound_logits = model(inp)
        mx.eval(bound_logits)
        self.assertGreaterEqual(_cosine_sim(ref_logits, bound_logits), 0.9999)

        out = comp.generate_greedy(model, [1, 5, 9, 12], max_new_tokens=6)
        self.assertEqual(out["generated_tokens"], 6)
        self.assertEqual(out["prefill_forward_passes"], 1)

    def test_04_minicpm5_moe_synthetic_bind_parity_and_generate(self) -> None:
        mx.random.seed(33)
        cfg = {
            "model_type": "minicpm5_moe",
            "vocab_size": 128,
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000.0,
            "moe_intermediate_size": 128,
            "n_routed_experts": 8,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": True,
            "norm_topk_prob": True,
            "tie_word_embeddings": False,
        }
        model = _SiliconMiniCPM5MoEForCausalLM(cfg)
        nn.quantize(
            model,
            group_size=128,
            bits=4,
            mode="affine",
            class_predicate=lambda p, m: (
                hasattr(m, "to_quantized")
                and not p.endswith(".gate")
                and p not in ("model.embed_tokens", "lm_head")
            ),
        )
        mx.eval(model.parameters())

        inp = mx.array([[2, 4, 6, 8]], dtype=mx.int32)
        ref_logits = model(inp)
        mx.eval(ref_logits)

        comp = SiliconUniversalCompiler()
        ir = comp.compile_mlx_module(model, model_id="minicpm5-synth")
        stats = comp.compile_and_bind(model, ir)
        self.assertEqual(stats["fused_qkv_patched"], 2)
        self.assertEqual(stats["fused_dense_mlp_patched"], 2)

        bound_logits = model(inp)
        mx.eval(bound_logits)
        self.assertGreaterEqual(_cosine_sim(ref_logits, bound_logits), 0.9999)

        out = comp.generate_greedy(model, [2, 4, 6, 8], max_new_tokens=6)
        self.assertEqual(out["generated_tokens"], 6)
        self.assertEqual(out["prefill_forward_passes"], 1)

    def test_05_can_execute_gguf_natively_policy(self) -> None:
        comp = SiliconUniversalCompiler()
        # Synthetic policy matrix
        self.assertTrue(comp.can_execute_gguf_natively({"arch": "llama", "num_experts": 0, "has_ssm": False}))
        self.assertTrue(comp.can_execute_gguf_natively({"arch": "flint", "num_experts": 256, "has_ssm": False}))
        self.assertTrue(comp.can_execute_gguf_natively({"arch": "qwen35", "num_experts": 0, "has_ssm": True}))
        self.assertTrue(comp.can_execute_gguf_natively({"arch": "zaya1", "name": "Zaya1.5 Diffusion", "num_experts": 16, "has_ssm": True}))
        self.assertFalse(comp.can_execute_gguf_natively({"arch": "llama", "has_ternary": True}))
        self.assertFalse(comp.can_execute_gguf_natively({"arch": "deepseek2", "has_mla": True}))
        self.assertFalse(comp.can_execute_gguf_natively({"arch": "mamba2", "has_ssm": True}))

        # Verify against real cached GGUF headers (0-RAM header inspection!)
        gguf_root = pathlib.Path.home() / ".cache/huggingface/competitor_bench_models/gguf"
        checks = [
            ("qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf", True),
            ("flint/Flint-v1.1-Q4_K_M.gguf", True),
            ("smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf", True),
            ("zaya15-8b-diffusion/Zaya1.5-8B-Diffusion-Q4_K_M.gguf", True),
        ]
        for rel, expected in checks:
            gp = gguf_root / rel
            if gp.exists():
                ins = GGUFInspector(gp)
                try:
                    info = ins.inspect()
                    tnames = set(ins.tensor_names())
                finally:
                    ins.close()
                self.assertEqual(comp.can_execute_gguf_natively(info, tnames), expected, msg=f"Mismatch on {rel}")
                self.assertEqual(comp.can_execute_gguf_natively(info), expected, msg=f"Info-only mismatch on {rel}")

    def test_06_gguf_hybrid_gdn_and_moe_with_sinks_execution(self) -> None:
        mx.random.seed(55)
        SwitchGLU, _, _ = _import_switch_layers()

        # 2-layer hybrid GGUF Transformer: layer 0 = GatedDeltaNet + dense MLP, layer 1 = Gated-Q Sinks Attn + MoE
        model = _SiliconGGUFTransformer(
            vocab_size=128,
            hidden_size=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            rope_dim=16,
            intermediate_size=128,
            rope_theta=10000.0,
            rms_norm_eps=1e-6,
            arch="qwen35",
            layer_is_ssm=[True, False],
            layer_is_moe=[False, True],
            num_experts=4,
            num_experts_used=2,
            moe_intermediate_size=64,
            expert_gating_func=2,
            expert_weights_norm=True,
            ssm_conv_kernel=4,
            ssm_state_size=32,
            ssm_group_count=2,
            ssm_time_step_rank=4,
            ssm_inner_size=128,
        )
        # Wire layer 1 gated-Q, sinks, and 4-expert SwitchGLU
        ly1 = model.model.layers[1]
        ly1.self_attn.gated_q = True
        ly1.self_attn.q_proj = nn.Linear(128, 2 * 4 * 32, bias=False)
        ly1.self_attn.sinks = mx.zeros((4,), dtype=mx.float16)
        ly1.mlp.switch_mlp = SwitchGLU(128, 64, 4)
        nn.quantize(
            model,
            group_size=64,
            bits=4,
            mode="affine",
            class_predicate=lambda p, m: (
                hasattr(m, "to_quantized")
                and not p.endswith(".gate")
                and not p.endswith(".in_proj_a")
                and not p.endswith(".in_proj_b")
            ),
        )
        mx.eval(model.parameters())

        comp = SiliconUniversalCompiler()
        ir = comp.compile_mlx_module(model, model_id="gguf-hybrid-synth")
        stats = comp.compile_and_bind(model, ir)
        self.assertGreater(stats["total_bound_ops"], 0)

        out = comp.generate_greedy(model, [3, 7, 11, 15], max_new_tokens=6)
        self.assertEqual(out["generated_tokens"], 6)
        self.assertEqual(out["prefill_forward_passes"], 1)


if __name__ == "__main__":
    unittest.main()
