"""Correctness gate for the v3.1 pipelined/async 3x TB5 bulk BF16 all-reduce + overlapped DDP.

Local (always run, < 30 s):
  * ABI: every legacy `libsilicon_rdma.dylib` symbol + the new bulk/async symbols.
  * NEON BF16 bulk kernel is bit-exact vs an independent numpy RNE reference
    (random mixed-magnitude data, RNE ties, signed zeros, inf, subnormals, odd tails,
    fused scales 1.0 / 0.5 / 0.25 and a non power-of-two scale).
  * Async ABI error handling on a NULL group.
  * `OverlappedBucketDDP` bucket planning + zero-copy pointer aliasing + unpack round-trip
    (with a local mock transport that drives the real NEON kernel through raw pointers).
  * Compiled (mx.compile) AdamW update == eager AdamW update.

Live 2-node (set SILICON_RUN_2NODE_RDMA_TESTS=1, requires the exclusive cluster lock):
  * `silicon_rdma.py --verify --bulk-verify` over mlx.launch: legacy bit-exact gate PLUS
    new bulk sync / async fused-scale / async in-place / 6-bucket FIFO parity vs the
    synchronous reference (`<= 1 ULP`, expected 0).
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import silicon_rdma  # noqa: E402

LEGACY_SYMBOLS = (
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
NEW_SYMBOLS = (
    "silicon_rdma_all_sum_bf16",
    "silicon_rdma_all_sum_bf16_submit",
    "silicon_rdma_all_sum_bf16_wait",
    "silicon_rdma_all_sum_bf16_test",
    "silicon_rdma_async_drain",
    "silicon_rdma_async_stats",
    "silicon_rdma_configure_bulk",
    "silicon_rdma_reduce_bf16_local",
    "silicon_rdma_bulk_features",
)


def _ref_sum_bits(a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """Independent reference: float64 sum is exact for two bf16 values -> round to f32 -> scale -> RNE bf16."""
    fa = (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    fb = (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        s32 = (fa + fb).astype(np.float32)
        if scale != 1.0:
            s32 = (s32 * np.float32(scale)).astype(np.float32)
    u = s32.view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    r[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return r


class TestBulkABI(unittest.TestCase):
    def test_01_legacy_and_new_symbols(self) -> None:
        lib = silicon_rdma._load_lib()
        for sym in LEGACY_SYMBOLS + NEW_SYMBOLS:
            self.assertTrue(hasattr(lib, sym), f"missing symbol {sym}")
        self.assertTrue(silicon_rdma.has_bulk_async(lib))
        feats = lib.silicon_rdma_bulk_features()
        self.assertEqual(feats & 3, 3)

    def test_02_null_group_errors(self) -> None:
        lib = silicon_rdma._load_lib()
        buf = np.zeros(16, dtype=np.uint16)
        p = ctypes.c_void_p(buf.ctypes.data)
        self.assertLess(lib.silicon_rdma_all_sum_bf16(None, p, p, 16, 1.0), 0)
        self.assertLess(lib.silicon_rdma_all_sum_bf16_submit(None, p, p, 16, 1.0), 0)
        self.assertLess(lib.silicon_rdma_all_sum_bf16_wait(None, 1), 0)
        self.assertLess(lib.silicon_rdma_all_sum_bf16_test(None, 1), 0)
        self.assertLess(lib.silicon_rdma_async_drain(None), 0)
        lib.silicon_rdma_configure_bulk(None, 65536)  # no-op, must not crash
        self.assertEqual(lib.silicon_rdma_all_sum_raw(None, p, p, 16, 1), -1)


class TestNeonBF16Kernel(unittest.TestCase):
    def _check(self, a: np.ndarray, b: np.ndarray, scale: float) -> None:
        out = np.empty_like(a)
        silicon_rdma.reduce_bf16_local(a, b, out, a.size, scale)
        ref = _ref_sum_bits(a, b, scale)
        bad = np.nonzero(out != ref)[0]
        self.assertEqual(bad.size, 0, f"scale={scale} n={a.size} first mismatches idx={bad[:5]} got={out[bad[:5]]} ref={ref[bad[:5]]}")

    def test_01_random_mixed_magnitude_bit_exact(self) -> None:
        for n in (1, 7, 8, 31, 32, 33, 1000, 65_537, 3_000_001):
            a = silicon_rdma._rank_bf16_data(0, n, 5)
            b = silicon_rdma._rank_bf16_data(1, n, 5)
            for scale in (1.0, 0.5, 0.25, 0.3):
                self._check(a, b, scale)

    def test_02_edge_cases_ties_zero_inf_subnormal(self) -> None:
        vals = np.array([
            0x0000, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x007F, 0x0080,
            0x7F7F, 0xFF7F, 0x3F81, 0x3B80, 0x4000, 0xC000, 0x3C00, 0x3F7F, 0x0040, 0x8040,
        ], dtype=np.uint16)
        a = np.repeat(vals, vals.size)
        b = np.tile(vals, vals.size)
        # drop inf + -inf combos (NaN payload is implementation-defined; checked separately)
        keep = ~(((a == 0x7F80) & (b == 0xFF80)) | ((a == 0xFF80) & (b == 0x7F80)))
        a, b = np.ascontiguousarray(a[keep]), np.ascontiguousarray(b[keep])
        for scale in (1.0, 0.5):
            self._check(a, b, scale)
        # RNE tie cases: 1.0 + 2^-8 (exact tie between 1.0 and 1.0078125) -> even (1.0)
        x = np.full(64, 0x3F80, dtype=np.uint16)
        y = np.full(64, 0x3B80, dtype=np.uint16)  # 2^-8
        self._check(x, y, 1.0)

    def test_03_inf_minus_inf_is_nan(self) -> None:
        a = np.full(40, 0x7F80, dtype=np.uint16)
        b = np.full(40, 0xFF80, dtype=np.uint16)
        out = np.empty_like(a)
        silicon_rdma.reduce_bf16_local(a, b, out, a.size, 1.0)
        self.assertTrue(np.all(((out & 0x7F80) == 0x7F80) & ((out & 0x7F) != 0)))

    def test_04_matches_mlx_bf16_add(self) -> None:
        import mlx.core as mx

        n = 1 << 18
        a = silicon_rdma._rank_bf16_data(0, n, 9)
        b = silicon_rdma._rank_bf16_data(1, n, 9)
        ma = mx.array(a).view(mx.bfloat16)
        mb = mx.array(b).view(mx.bfloat16)
        ref = np.array(((ma + mb) * 0.5).view(mx.uint16))
        out = np.empty_like(a)
        silicon_rdma.reduce_bf16_local(a, b, out, n, 0.5)
        self.assertTrue(np.array_equal(out, ref))


class _MockBulkGroup:
    """Local stand-in for SiliconRDMAGroup: emulates a 2-rank all_sum where both ranks hold
    identical gradients, by running the REAL native NEON kernel on the raw pointers
    (out = bf16((g + g) * 0.5) == g exactly).  Exercises the zero-copy pointer path."""

    def __init__(self) -> None:
        self.lib = silicon_rdma._load_lib()
        self.calls = []
        self._busy = 0.0
        self._bytes = 0
        self._next = 1

    def submit_bf16_ptr(self, in_ptr: int, out_ptr: int, n: int, scale: float) -> int:
        self.lib.silicon_rdma_reduce_bf16_local(ctypes.c_void_p(in_ptr), ctypes.c_void_p(in_ptr), ctypes.c_void_p(out_ptr), n, scale)
        self.calls.append((in_ptr, out_ptr, n, scale))
        self._bytes += 2 * n
        t = self._next
        self._next += 1
        return t

    def wait(self, ticket: int) -> None:
        assert 0 < ticket < self._next

    def async_stats(self):
        return self._busy, self._bytes, len(self.calls)


class TestOverlappedDDP(unittest.TestCase):
    def test_01_bucket_plan_and_roundtrip(self) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten

        from distributed_trainer import OverlappedBucketDDP

        mx.random.seed(0)
        params = {
            "embed": mx.zeros((3000, 256), dtype=mx.bfloat16),
            "layers": [{"w": mx.zeros((512, 513), dtype=mx.bfloat16), "b": mx.zeros((513,), dtype=mx.float32)} for _ in range(6)],
            "head": mx.zeros((256, 4001), dtype=mx.bfloat16),
        }
        grads = {
            "embed": (mx.random.normal((3000, 256)) * 1e-3).astype(mx.bfloat16),
            "layers": [{"w": mx.random.normal((512, 513)).astype(mx.bfloat16), "b": mx.random.normal((513,)).astype(mx.bfloat16).astype(mx.float32)} for _ in range(6)],
            "head": (mx.random.normal((256, 4001)) * 10).astype(mx.bfloat16),
        }
        mock = _MockBulkGroup()
        ddp = OverlappedBucketDDP(params, mock, world_size=2, bucket_mib=1.0)
        total = sum(int(v.size) for _, v in tree_flatten(params))
        self.assertEqual(sum(ddp.bucket_elems), total)
        self.assertGreater(ddp.num_buckets, 2)
        # reverse (backward) order: first bucket starts with the LAST parameter
        self.assertEqual(ddp.buckets[0][0][0], tree_flatten(params)[-1][0])
        for _ in range(2):  # 2 steps -> persistent buffers reused
            red, st = ddp.sync(grads, extra_eval=[mx.array(1.0)])
            fg = dict(tree_flatten(grads))
            fr = dict(tree_flatten(red))
            self.assertEqual(set(fg), set(fr))
            for k in fg:
                self.assertEqual(fr[k].dtype, fg[k].dtype, k)
                self.assertEqual(fr[k].shape, fg[k].shape, k)
                self.assertTrue(mx.array_equal(fr[k], fg[k]).item(), k)
            self.assertEqual(st["bytes"], 2 * total)
        # out pointers are persistent across steps (no per-step allocation)
        outs = {c[1] for c in mock.calls}
        self.assertEqual(len(outs), ddp.num_buckets)
        self.assertTrue(all(abs(c[3] - 0.5) < 1e-12 for c in mock.calls))

    def test_02_compiled_adamw_matches_eager(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        from distributed_trainer import _make_update_fn

        def build():
            mx.random.seed(3)
            m = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 32))
            m.set_dtype(mx.float32)
            mx.eval(m.parameters())
            return m

        x = mx.random.normal((16, 64))
        y = mx.random.normal((16, 32))

        def loss_fn(m, xx, yy):
            return ((m(xx) - yy) ** 2).mean()

        res = []
        for compiled in (False, True):
            m = build()
            opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
            upd = _make_update_fn(m, opt, compiled)
            vg = nn.value_and_grad(m, loss_fn)
            for _ in range(5):
                _, g = vg(m, x, y)
                upd(g)
                mx.eval(m.parameters(), opt.state)
            res.append(dict(tree_flatten(m.parameters())))
        for k in res[0]:
            self.assertTrue(mx.allclose(res[0][k], res[1][k], atol=1e-6, rtol=1e-5).item(), k)


class TestLive2NodeBulk(unittest.TestCase):
    def test_01_two_node_bulk_async_parity(self) -> None:
        if os.environ.get("SILICON_RUN_2NODE_RDMA_TESTS", "0") != "1":
            self.skipTest("Set SILICON_RUN_2NODE_RDMA_TESTS=1 (with cluster lock) for live 2-node bulk/async parity")
        from distributed_trainer import _launch_2node, _parse_tagged, sync_files_to_studio2

        sync_files_to_studio2()
        p = _launch_2node(["silicon_rdma.py", "--verify", "--bulk-verify"], 33050, timeout=900)
        ranks = _parse_tagged(p.stdout, "BULK_VERIFY_JSON:")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertIn("[PASS] Bit-exact all_sum", p.stdout)
        self.assertEqual(set(ranks), {0, 1})
        for r in ranks.values():
            self.assertTrue(r["ok"], json.dumps(r)[:2000])
            self.assertLessEqual(r["multi_bucket_fifo_max_ulp"], 1)
            for c in r["cases"]:
                self.assertLessEqual(c["bulk_sync_vs_ref_ulp"], 1)
                self.assertLessEqual(c["async_scale0p5_vs_exact_ulp"], 1)
                self.assertLessEqual(c["async_inplace_vs_ref_ulp"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
