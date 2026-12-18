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


if __name__ == "__main__":
    unittest.main(verbosity=2)
