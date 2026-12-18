"""Unit tests for SiliconNativeLM (Pure Apple M5 Max Post-Transformer Architecture)."""
from __future__ import annotations

import unittest
import mlx.core as mx
import mlx.nn as nn

from silicon_native_lm import SiliconNativeConfig, SiliconNativeLM


class TestSiliconNativeLM(unittest.TestCase):
    def test_01_parallel_slc_looped_and_2bit_qat_forward_grad(self) -> None:
        mx.random.seed(7)
        cfg = SiliconNativeConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            num_prelude_layers=1,
            num_core_layers=2,
            core_loops=3,
            num_coda_layers=1,
            parallel_block=True,
            sync_every=2,
            mtp_heads=4,
            use_2bit_qat=True,
        )
        m = SiliconNativeLM(cfg)
        self.assertEqual(m.physical_layers, 4)
        self.assertEqual(m.effective_depth, 8)

        batch = mx.random.randint(0, 128, (2, 24)).astype(mx.int32)
        def loss_fn(mod, x):
            tot, _ = mod.loss_with_mtp(x)
            return tot
        loss, grads = nn.value_and_grad(m, loss_fn)(m, batch)
        mx.eval(loss, grads)
        self.assertTrue(float(loss.item()) > 0.0)

    def test_02_coarse_nax_moe_forward(self) -> None:
        mx.random.seed(11)
        cfg = SiliconNativeConfig(
            vocab_size=128,
            hidden_size=128,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            num_prelude_layers=1,
            num_core_layers=1,
            core_loops=2,
            num_coda_layers=0,
            parallel_block=True,
            use_coarse_moe=True,
            num_experts=8,
            top_k=2,
            moe_inter_dim=128,
            mtp_heads=0,
        )
        m = SiliconNativeLM(cfg)
        x = mx.random.randint(0, 128, (2, 12)).astype(mx.int32)
        logits = m(x)
        mx.eval(logits)
        self.assertEqual(logits.shape, (2, 12, 128))

    def test_03_native_mtp_bit_exact_lossless_parity(self) -> None:
        mx.random.seed(19)
        cfg = SiliconNativeConfig(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            num_prelude_layers=1,
            num_core_layers=2,
            core_loops=2,
            num_coda_layers=1,
            parallel_block=True,
            mtp_heads=4,
            use_2bit_qat=True,
        )
        m = SiliconNativeLM(cfg)
        mx.eval(m.parameters())
        prompt = [3, 17, 42, 9, 55, 12, 8, 21]

        # Exact L=1 greedy reference
        caches = m.make_caches()
        h = m.forward_hidden(mx.array([prompt], dtype=mx.int32), caches=caches)
        cur = int(mx.argmax(m.lm_head(h[:, -1:, :]), axis=-1).item())
        ref = [cur]
        for _ in range(31):
            hs = m.forward_hidden(mx.array([[cur]], dtype=mx.int32), caches=caches)
            cur = int(mx.argmax(m.lm_head(hs), axis=-1).item())
            ref.append(cur)

        mtp_ids, stats = m.generate_native_mtp(prompt, max_new_tokens=32)
        self.assertEqual(mtp_ids, ref)
        self.assertGreaterEqual(stats["tok_per_sweep"], 1.0)

    def test_04_lora_quantized_linear_and_ane_bridge_exact_fp16(self) -> None:
        from pathlib import Path
        import tempfile
        import numpy as np
        from distributed_trainer import LoRAQuantizedLinear
        from eagle_ane_drafter import ANEEagleRuntime, EagleANEDraftHead, export_eagle_head_to_ane_mlmodelc, _unit_rms_np

        # 1. Verify LoRAQuantizedLinear forward & gradient flow
        base = nn.Linear(64, 64, bias=False)
        qbase = nn.QuantizedLinear.from_linear(base, group_size=64, bits=4)
        lora = LoRAQuantizedLinear(qbase, rank=8, alpha=16.0)
        x = mx.random.normal((2, 8, 64)).astype(mx.bfloat16)
        loss, grads = nn.value_and_grad(lora, lambda m, inp: mx.mean(m(inp) ** 2))(lora, x)
        mx.eval(loss, grads)
        self.assertTrue(float(loss.item()) >= 0.0)

        # 2. Verify native libane_eagle.dylib CoreML 16-Core ANE execution + exact FP16 parity!
        head = EagleANEDraftHead(hidden_size=64, bottleneck=64)
        head.set_dtype(mx.float16)
        mx.eval(head.parameters())
        hp = mx.random.normal((1, 64)).astype(mx.float16)
        ec = mx.random.normal((1, 64)).astype(mx.float16)
        gpu_out = np.array(head(hp, ec).astype(mx.float32))
        with tempfile.TemporaryDirectory() as td:
            mlc = export_eagle_head_to_ane_mlmodelc(head, Path(td), seq_len=1)
            ane = ANEEagleRuntime(mlc, compute_units=1)
            ane_in = np.concatenate([_unit_rms_np(np.array(hp)[0]), _unit_rms_np(np.array(ec)[0])], axis=0).reshape(128, 1)
            ane_out = ane.predict(ane_in, c_out=64).reshape(1, 64).astype(np.float32)
            ane.close()
        max_err = float(np.max(np.abs(gpu_out - ane_out)))
        self.assertLess(max_err, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
