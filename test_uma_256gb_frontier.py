"""Fast (<10 s) local unit tests for Track 4: 256 GiB UMA frontier accounting, telemetry, BPE SiliconNativeLM."""
from __future__ import annotations

from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import math
import unittest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark_uma_256gb as uma  # noqa: E402
import train_silicon_native_bpe as bpe  # noqa: E402
from silicon_native_lm import SiliconNativeLM  # noqa: E402

GIB = 1024 ** 3


def approx(a: float, b: float, abs_tol: float = 1e-6) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=abs_tol)


# ----------------------------------------------------------------------------- frontier accounting
def test_671b_coarse_moe_param_accounting():
    s = uma.SNLM_671B_COARSE_MOE
    assert s.num_experts == 32 and s.top_k == 1 and s.parallel_block and s.sync_every == 2
    assert 668e9 <= s.total_params() <= 675e9
    assert 35e9 <= s.active_params() <= 39e9
    assert approx(s.bits_per_weight, 2.5)          # 2-bit codes + bf16 scale/bias per 64
    assert s.rdma_collectives_per_sweep() == 31             # ceil(61 / 2)


def test_671b_memory_plan_fits_two_128gib_studios():
    s, b, c = uma.SYNTH_PLANS["snlm671b"]
    p = s.plan(b * c)
    assert 190 <= p["weights_total_gib"] <= 200
    assert p["planned_node_gib"] <= uma.PER_NODE_PLAN_CAP_GIB < uma.PER_NODE_WIRED_CAP_GIB
    assert p["planned_cluster_uma_pct"] >= 78.0
    # per-node shard dims are valid MLX quantization shapes
    d = s.local_dims(2)
    assert d["expert_inter_local"] % s.group_size == 0 and d["shared_inter_local"] % s.group_size == 0
    assert s.kv_bytes_per_token_node(2) == 61 * 2 * 4 * 128 * 2


def test_405b_dense_accounting_and_plan():
    s, b, c = uma.SYNTH_PLANS["llama405b"]
    assert 404e9 <= s.total_params() <= 407e9
    assert s.active_params() == s.total_params()
    assert s.rdma_collectives_per_sweep() == 252
    p = s.plan(b * c)
    assert 198 <= p["weights_total_gib"] <= 203
    assert p["within_node_cap"] and p["planned_cluster_uma_pct"] >= 78.0


def test_qbytes_matches_mlx_quantize():
    w = mx.random.normal((256, 512))
    for bits, gs in ((4, 128), (2, 64), (4, 64)):
        q, s, bi = mx.quantize(w, group_size=gs, bits=bits)
        real = q.nbytes + s.astype(mx.bfloat16).nbytes + bi.astype(mx.bfloat16).nbytes
        assert uma.qbytes(256, 512, bits, gs) == real


def test_active_bytes_moe_scales_with_distinct_experts():
    s = uma.SNLM_671B_COARSE_MOE
    one = s.active_weight_bytes_node(2, distinct_experts=1)
    all32 = s.active_weight_bytes_node(2, distinct_experts=32)
    assert one < all32 <= s.weight_bytes_node(2)


def test_synthetic_worker_smoke_same_code_path():
    out = uma._synthetic_worker(["snlm671b"], iters=1, smoke=True)
    m = out["models"]["snlm671b"]
    assert set(m["runs"]) == {"L1_B1", "MTP12_verify_L13_B1", "Batched_B16", "Batched_B32"}
    assert all(r["finite_output"] for r in m["runs"].values())
    assert approx(m["measured_weight_gib_node"], m["plan"]["weights_node_gib"], abs_tol=0.01)


# ----------------------------------------------------------------------------- telemetry helpers
VM_STAT_SAMPLE = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                  1900205.
Pages active:                                 674854.
Pages inactive:                              4940690.
Pages speculative:                             28872.
Pages wired down:                             742286.
Pages purgeable:                               33561.
Pages occupied by compressor:                  12000.
Pageins:                                    1234567.
Pageouts:                                     16787.
Swapins:                                        100.
Swapouts:                                       200.
"""


def test_parse_vm_stat_and_available():
    vm = uma.parse_vm_stat(VM_STAT_SAMPLE)
    assert vm["page_size"] == 16384 and vm["wired"] == 742286 and vm["swapouts"] == 200
    assert vm["compressor"] == 12000 and vm["pageouts"] == 16787
    avail = uma.available_gib(vm)
    assert approx(avail, (1900205 + 4940690 + 28872 + 33561) * 16384 / GIB)


def test_parse_swapusage_units():
    sw = uma.parse_swapusage("vm.swapusage: total = 2.00G  used = 512.00K  free = 2047.50M  (encrypted)")
    assert approx(sw["total_mib"], 2048.0)
    assert approx(sw["used_mib"], 0.5)
    assert approx(sw["free_mib"], 2047.5)


def test_swap_delta_thrash_verdict():
    a = {"swapouts": 10, "swapins": 5, "pageouts": 0, "swap_used_mib": 100.0}
    ok = uma.swap_delta(a, {"swapouts": 12, "swapins": 5, "pageouts": 3, "swap_used_mib": 100.0})
    assert not ok["swap_thrashing"] and ok["swapouts_delta_pages"] == 2
    bad = uma.swap_delta(a, {"swapouts": 10 + uma.SWAP_THRASH_PAGES + 1, "swapins": 5, "pageouts": 0, "swap_used_mib": 300.0})
    assert bad["swap_thrashing"] and approx(bad["swap_used_delta_mib"], 200.0)


def test_sample_memory_live():
    s = uma.sample_memory("t")
    for k in ("mlx_active_gib", "mlx_peak_gib", "os_wired_gib", "swap_used_mib", "swapouts"):
        assert k in s
    assert s["os_wired_gib"] > 0


# ----------------------------------------------------------------------------- BPE SiliconNativeLM
def test_compact_bpe_vocab_roundtrip():
    train = [np.array([5, 5, 5, 7, 7, 9, 11], dtype=np.int64)]
    v = bpe.CompactBPEVocab.build(train, vocab_size=4)   # <unk>, <doc>, 5, 7
    enc = v.encode([5, 7, 9, 123])
    assert enc.tolist() == [2, 3, bpe.UNK_ID, bpe.UNK_ID]
    assert v.decode_to_bpe([2, 3, 0, 1]) == [5, 7]


def test_heldout_split_is_document_level_and_stable():
    assert bpe.is_heldout("books.train#heldout") and not bpe.is_heldout("books.train#train")
    names = [f"pkg/file_{i}.py" for i in range(400)]
    frac = np.mean([bpe.is_heldout(n) for n in names])
    assert 0.02 < frac < 0.10
    assert [bpe.is_heldout(n) for n in names] == [bpe.is_heldout(n) for n in names]


def test_full_configs_param_budget_and_slc_core():
    nat = SiliconNativeLM(bpe.native_config(16384))
    base = SiliconNativeLM(bpe.baseline_config(16384))
    pn, pb = bpe.param_report(nat), bpe.param_report(base)
    assert 60 <= pn["effective_params_m"] <= 150
    assert 24 <= pn["core_bf16_mb"] <= 32                         # ~28 MB SLC-resident looped core
    assert abs(pb["physical_params_m"] - pn["effective_params_m"]) / pn["effective_params_m"] < 0.1
    assert pn["effective_depth"] == pb["effective_depth"] == 16
    assert pb["tp2_rdma_collectives_per_forward"] == 4 * pn["tp2_rdma_collectives_per_forward"] == 32


def test_bpe_native_forward_backward_tiny():
    mx.random.seed(0)
    m = SiliconNativeLM(bpe.tiny_config(True, 512))
    toks = mx.random.randint(0, 512, (2, 33)).astype(mx.int32)

    def lf(mod, b):
        tot, main = mod.loss_with_mtp(b)
        return tot, main

    (tot, main), g = nn.value_and_grad(m, lf)(m, toks)
    mx.eval(tot, g)
    assert np.isfinite(float(tot.item())) and float(tot.item()) >= float(main.item())
    gnorm = sum(float(mx.sum(v * v).item()) for _, v in bpe.tree_flatten(g))
    assert gnorm > 0
    # STE: core (looped) weights and MTP heads receive gradient
    assert float(mx.abs(g["core"][0]["mlp"]["up_proj"]["weight"]).sum().item()) > 0
    assert float(mx.abs(g["mtp_heads"][0]["proj"]["weight"]).sum().item()) > 0


def test_lossless_mtp4_parity_after_bake():
    mx.random.seed(1)
    m = SiliconNativeLM(bpe.tiny_config(True, 512))
    mx.eval(m.parameters())
    ref_logits = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
    n = bpe.bake_qat_weights(m)
    assert n > 0
    baked_logits = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
    assert float(mx.max(mx.abs(ref_logits - baked_logits)).item()) < 1e-3
    r = bpe.mtp_parity(m, [5, 9, 17, 33, 2, 8], 24)
    assert r["exact_lossless_parity"], r
    assert r["mtp_tok_per_sweep"] >= 1.0


def test_allreduce_grads_singleton_identity():
    g = {"a": mx.ones((3, 2)), "b": {"c": mx.arange(4).astype(mx.float32)}}
    grp = mx.distributed.init()
    out, dt, nbytes = bpe.allreduce_grads(g, grp, 1)
    assert nbytes == (6 + 4) * 4
    assert mx.array_equal(out["b"]["c"], g["b"]["c"]).item()


class TestUMA256GBFrontier(unittest.TestCase):
    pass


for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        setattr(TestUMA256GBFrontier, _name, (lambda f: lambda self: f())(_fn))


if __name__ == "__main__":
    unittest.main(verbosity=2)
