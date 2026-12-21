"""Test suite for SiliconLLM v5.1 Universal Compiler, Text-Only VLM Loader, Fused QKV, Phi-4, LoopRes, Mamba-2 & Native Zero-Proxy GGUF."""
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
    GGUFTokenizer,
    SiliconUniversalCompiler,
    _SiliconFusedPhiGateUpMLP,
    _SiliconFusedQKV,
    _SiliconLoopResAdapter,
    _bind_loopres_adapters,
    _bind_mamba2_fast_path,
    _is_non_language_key,
    _strip_non_language_submodules,
)


def _cosine_sim(a: mx.array, b: mx.array) -> float:
    af = np.asarray(a.astype(mx.float32)).reshape(-1)
    bf = np.asarray(b.astype(mx.float32)).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


class _DummyCountingModel(nn.Module):
    """Records exact chunk lengths passed to __call__ during generate_greedy."""

    def __init__(self, vocab: int = 64) -> None:
        super().__init__()
        self.vocab = vocab
        self.embed = nn.Embedding(vocab, 16)
        self.call_lens: list[int] = []

    def make_cache(self):
        return []

    def __call__(self, inputs: mx.array, cache=None) -> mx.array:
        B, L = inputs.shape
        self.call_lens.append(int(L))
        # Deterministic logits picking token (last_input + 1) % vocab
        nxt = (inputs[:, -1:] + 1) % self.vocab
        logits = mx.zeros((B, L, self.vocab), dtype=mx.float32)
        oh = mx.eye(self.vocab, dtype=mx.float32)[nxt]  # [B, 1, V]
        return logits + oh


class TestV51UniversalCompiler(unittest.TestCase):
    def test_01_single_pass_prefill_pp512_pp2048_and_clean_chunking(self) -> None:
        comp = SiliconUniversalCompiler()
        ir = SiliconGraphIR("dummy", "llama", "mlx_module", 16, 1, 64)
        ir.add_node(IROp.OP_EMBED, "emb", inputs=["tokens"], outputs=["logits"])
        ir.validate()

        # 1. pp512 (513 tokens) -> MUST execute in ONE single forward pass (not 3!)
        m512 = _DummyCountingModel()
        comp.compile_and_bind(m512, ir)
        res512 = comp.generate_greedy(m512, list(range(513)), max_new_tokens=4)
        self.assertEqual(res512["prefill_forward_passes"], 1)
        self.assertEqual(m512.call_lens[0], 513)
        self.assertEqual(res512["generated_tokens"], 4)

        # 2. pp2048 (2048 tokens) -> MUST execute in ONE single forward pass
        m2048 = _DummyCountingModel()
        comp.compile_and_bind(m2048, ir)
        res2048 = comp.generate_greedy(m2048, list(range(2048)), max_new_tokens=3)
        self.assertEqual(res2048["prefill_forward_passes"], 1)
        self.assertEqual(m2048.call_lens[0], 2048)

        # 3. 2049 tokens with prefill_chunk_size=2048 -> 2 chunks, final chunk >= 64 (never 1-token straggler!)
        m2049 = _DummyCountingModel()
        comp.compile_and_bind(m2049, ir)
        res2049 = comp.generate_greedy(m2049, list(range(2049)), max_new_tokens=2, prefill_chunk_size=2048)
        self.assertEqual(res2049["prefill_forward_passes"], 2)
        self.assertEqual(m2049.call_lens[:2], [1985, 64])
        self.assertGreaterEqual(m2049.call_lens[1], 64)

    def test_02_fused_qkv_exact_parity_4bit_and_8bit(self) -> None:
        mx.random.seed(42)
        for bits in (4, 8):
            for with_bias in (False, True):
                D, q_dim, kv_dim = 256, 256, 64
                q_lin = nn.Linear(D, q_dim, bias=with_bias)
                k_lin = nn.Linear(D, kv_dim, bias=with_bias)
                v_lin = nn.Linear(D, kv_dim, bias=with_bias)
                qp = nn.QuantizedLinear.from_linear(q_lin, group_size=64, bits=bits)
                kp = nn.QuantizedLinear.from_linear(k_lin, group_size=64, bits=bits)
                vp = nn.QuantizedLinear.from_linear(v_lin, group_size=64, bits=bits)
                mx.eval(qp.parameters(), kp.parameters(), vp.parameters())

                x = mx.random.normal((1, 5, D)).astype(mx.float16)
                q_ref, k_ref, v_ref = qp(x), kp(x), vp(x)
                mx.eval(q_ref, k_ref, v_ref)

                orig_bytes = sum(
                    p.nbytes for m in (qp, kp, vp) for p in (m.weight, m.scales, m.biases)
                )
                fused = _SiliconFusedQKV(qp, kp, vp)
                fused_bytes = fused.qkv_weight.nbytes + fused.qkv_scales.nbytes + fused.qkv_biases.nbytes
                self.assertEqual(fused_bytes, orig_bytes)

                # Test via proxy slices (mimicking Attention.__call__)
                q_out = fused.get_slice(x, 0)
                k_out = fused.get_slice(x, 1)
                v_out = fused.get_slice(x, 2)
                mx.eval(q_out, k_out, v_out)

                self.assertGreaterEqual(_cosine_sim(q_ref, q_out), 0.99999)
                self.assertGreaterEqual(_cosine_sim(k_ref, k_out), 0.99999)
                self.assertGreaterEqual(_cosine_sim(v_ref, v_out), 0.99999)
                # Cache must be cleared after v_proj slice
                self.assertIsNone(fused._cache_x)

    def test_03_phi4_fused_gate_up_swiglu_parity(self) -> None:
        mx.random.seed(7)
        D, I = 256, 512

        class _MockPhiMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj = nn.QuantizedLinear.from_linear(nn.Linear(D, 2 * I, bias=False), group_size=64, bits=4)
                self.down_proj = nn.QuantizedLinear.from_linear(nn.Linear(I, D, bias=False), group_size=64, bits=4)

            def __call__(self, x: mx.array) -> mx.array:
                gu = self.gate_up_proj(x)
                g, u = mx.split(gu, 2, axis=-1)
                return self.down_proj(nn.silu(g) * u)

        class _MockPhiLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_layernorm = nn.RMSNorm(D)
                self.mlp = _MockPhiMLP()

        class _MockPhiModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.args = SimpleNamespace(model_type="phi3", hidden_act="silu")
                self.model = SimpleNamespace(layers=[_MockPhiLayer()], norm=nn.RMSNorm(D))

        m = _MockPhiModel()
        x = mx.random.normal((1, 4, D)).astype(mx.float16)
        ref = m.model.layers[0].mlp(x)
        mx.eval(ref)

        comp = SiliconUniversalCompiler()
        ir = SiliconGraphIR("phi4-mock", "phi3", "mlx_module", D, 1, 1000, metadata={"hidden_act": "silu"})
        ir.add_node(IROp.OP_SWIGLU, "mlp", inputs=["x"], outputs=["y"])
        ir.validate()
        stats = comp.compile_and_bind(m, ir)
        self.assertEqual(stats["fused_dense_mlp_patched"], 1)
        self.assertIsInstance(m.model.layers[0].mlp, _SiliconFusedPhiGateUpMLP)

        out = m.model.layers[0].mlp(x)
        mx.eval(out)
        self.assertGreaterEqual(_cosine_sim(ref, out), 0.99999)

    def test_04_loopres_adapter_binding_and_parity(self) -> None:
        mx.random.seed(11)
        D, rank = 128, 32

        class _IdLayer(nn.Module):
            def __call__(self, x: mx.array) -> mx.array:
                return x * 1.0

        layers = [_IdLayer() for _ in range(8)]
        a_q = mx.random.normal((rank, D)).astype(mx.float32) * 0.05
        b_q = mx.random.normal((D, rank)).astype(mx.float32) * 0.05
        lr_weights = {
            "language_model.model.loopres.A_q.0": a_q,
            "language_model.model.loopres.B_q.0": b_q,
            "language_model.model.loopres.A_q.1": a_q,
            "language_model.model.loopres.B_q.1": b_q,
        }
        lr_cfg = {"loop_start": 2, "loop_end": 6, "pass_gate_init": 0.1}
        bound = _bind_loopres_adapters(layers, lr_weights, lr_cfg)
        self.assertEqual(bound, 2)
        self.assertIsInstance(layers[2]._silicon_loopres_adapter, _SiliconLoopResAdapter)

        h = mx.random.normal((1, 3, D)).astype(mx.bfloat16)
        out = layers[2](h)
        ref = h + (0.1 * ((h @ a_q.T.astype(mx.bfloat16)) @ b_q.T.astype(mx.bfloat16))).astype(h.dtype)
        mx.eval(out, ref)
        self.assertGreaterEqual(_cosine_sim(ref, out), 0.99999)

    def test_05_mamba2_compiled_fast_path_parity(self) -> None:
        from mlx_lm.models.cache import ArraysCache
        try:
            from mlx_lm.models.nemotron_h.config import ModelArgs
            from mlx_lm.models.nemotron_h.layers import NemotronHMamba2Mixer
        except ImportError:
            from mlx_lm.models.nemotron_h import ModelArgs, NemotronHMamba2Mixer

        mx.random.seed(19)
        args = ModelArgs(
            model_type="nemotron_h",
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            max_position_embeddings=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_bias=False,
            mlp_bias=False,
            use_bias=False,
            mamba_num_heads=4,
            mamba_head_dim=32,
            mamba_proj_bias=False,
            ssm_state_size=16,
            conv_kernel=4,
            n_groups=2,
            time_step_limit=(0.0, float("inf")),
            use_conv_bias=True,
            layer_norm_epsilon=1e-5,
            hybrid_override_pattern=["M", "*"],
        )
        m_ref = NemotronHMamba2Mixer(args)
        m_fast = NemotronHMamba2Mixer(args)
        m_fast.update(m_ref.parameters())
        mx.eval(m_ref.parameters(), m_fast.parameters())

        self.assertTrue(_bind_mamba2_fast_path(m_fast))

        c_ref = ArraysCache(size=2)
        c_fast = ArraysCache(size=2)
        x_prefill = mx.random.normal((1, 6, 128)).astype(mx.float16)
        y_ref_p = m_ref(x_prefill, mask=None, cache=c_ref)
        y_fast_p = m_fast(x_prefill, mask=None, cache=c_fast)
        mx.eval(y_ref_p, y_fast_p)
        self.assertGreaterEqual(_cosine_sim(y_ref_p, y_fast_p), 0.99999)

        # Decode steps (L == 1 exercises compiled conv1d+SiLU fast-path + compiled MambaRMSNormGated!)
        for _ in range(3):
            x_dec = mx.random.normal((1, 1, 128)).astype(mx.float16)
            y_ref_d = m_ref(x_dec, mask=None, cache=c_ref)
            y_fast_d = m_fast(x_dec, mask=None, cache=c_fast)
            mx.eval(y_ref_d, y_fast_d)
            self.assertGreaterEqual(_cosine_sim(y_ref_d, y_fast_d), 0.99999)

    def test_06_text_only_vlm_stripping_unit(self) -> None:
        self.assertTrue(_is_non_language_key("model.vision_tower.encoder.layers.0.weight"))
        self.assertTrue(_is_non_language_key("vision_tower.patch_embedder.weight"))
        self.assertTrue(_is_non_language_key("audio_tower.layers.0.weight"))
        self.assertTrue(_is_non_language_key("multi_modal_projector.linear.weight"))
        self.assertTrue(_is_non_language_key("embed_vision.embedding_projection.weight"))
        self.assertFalse(_is_non_language_key("model.layers.0.self_attn.q_proj.weight"))
        self.assertFalse(_is_non_language_key("language_model.model.layers.0.mlp.gate_proj.weight"))

        class _MockVLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_tower = nn.Linear(16, 16)
                self.audio_tower = nn.Linear(16, 16)
                self.language_model = nn.Linear(16, 16)

        vlm = _MockVLM()
        lm, stripped = _strip_non_language_submodules(vlm)
        self.assertGreaterEqual(stripped, 1)
        self.assertIs(lm, vlm.language_model)

    def test_07_native_zero_proxy_gguf_load_and_generate(self) -> None:
        comp = SiliconUniversalCompiler()
        gguf_root = pathlib.Path.home() / ".cache/huggingface/competitor_bench_models/gguf"

        # 7a. Qwen3-0.6B-Q4_K_M.gguf (tests mx.load + QK-norm + GGUFTokenizer + FusedQKV + FusedGateUpMLP)
        q3_gguf = gguf_root / "qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf"
        if q3_gguf.exists():
            model, tok, ir, stats = comp.load_and_bind_gguf(q3_gguf, quantize_bits=4, group_size=64)
            self.assertIsInstance(tok, GGUFTokenizer)
            self.assertGreater(stats["fused_qkv_patched"], 0)
            self.assertGreater(stats["fused_dense_mlp_patched"], 0)
            p_ids = tok.encode("The capital of France is")
            self.assertGreater(len(p_ids), 2)
            out = comp.generate_greedy(model, p_ids, max_new_tokens=8, eos_token_ids=tok.eos_token_ids)
            self.assertEqual(out["prefill_forward_passes"], 1)
            self.assertGreater(out["generated_tokens"], 0)
            text = tok.decode(out["generated_ids"])
            self.assertGreater(len(text.strip()), 5)
            self.assertTrue(any(w in text.lower() for w in ("paris", "located", "the", "france", "city")))

        # 7b. Nanbeige4.3-3B-Q4_K_M.gguf (tests native C++20 NEON libgguf_loader.dylib fallback for Q5_K!)
        nb_gguf = gguf_root / "nanbeige43-3b/Nanbeige4.3-3B-Q4_K_M.gguf"
        if nb_gguf.exists():
            model, tok, ir, stats = comp.load_and_bind_gguf(nb_gguf, quantize_bits=4, group_size=64)
            self.assertEqual(stats["gguf_load_backend"], "libgguf_loader_neon")
            self.assertEqual(stats["fused_qkv_patched"], 22)
            self.assertEqual(stats["fused_dense_mlp_patched"], 22)
            p_ids = tok.encode("2 + 2 =")
            out = comp.generate_greedy(model, p_ids, max_new_tokens=8, eos_token_ids=tok.eos_token_ids)
            self.assertEqual(out["prefill_forward_passes"], 1)
            self.assertGreater(out["decode_tok_s"], 10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
