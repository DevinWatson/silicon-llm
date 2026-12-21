"""Strictly-local Verification Suite for SiliconLLM v5.0 Phase 4:
4-Node Asymmetric RDMA Fabric & >500 GB Metal MTLIOCommandQueue NVMe Streamer.

Verifies locally on a single Mac (zero multi-node launches required):
  1. `native/libsilicon_rdma.dylib` ABI backwards compatibility + Phase 4.1 N-node
     mesh & one-sided `IBV_WR_RDMA_WRITE` symbols + live `silicon_rdma_probe_local_ports`
     Thunderbolt 5 RDMA port discovery + loopback one-sided RDMA ring transfer.
  2. 4-node hierarchical `all_sum` local reduction bit-exact parity (`0 ULP` BF16/FP16/FP32/INT32).
  3. `Asym-TP=4` (`3:3:1:1` & `2:2:1:1` quantized 4-bit linear + GQA attention + SwiGLU +
     128-expert `42/42/22/22` & `48/48/16/16` quantized `AsymSwitchGLU`) exact mathematical
     parity against unsharded MLX forward pass (`max_abs_err < 1e-3`, `cos > 0.99999`, exact argmax).
  4. Live Apple Metal `MTLIOCommandQueue` (`native/libnvme_streamer.dylib`) streaming real
     binary expert blobs from NVMe into Metal `MTLBuffer`s with bit-exact SHA-256 verification,
     double-buffered async prefetch overlap, LFU cache hit/eviction accounting, and 0 swapouts.
  5. `SpecMD` 3-layer-ahead router prefetch hit-rate & drift calibration + `MultiNodeSSDPartitionPlanner`
     (>500 GB checkpoints) + `ClusterMeshDiscovery` (<2s topology solver) + `ClusterPolarKVDirectory`.
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cluster_mesh  # noqa: E402
from cluster_mesh import (  # noqa: E402
    ClusterMeshDiscovery,
    ClusterPolarKVDirectory,
    DTYPE_BFLOAT16,
    DTYPE_FLOAT16,
    DTYPE_FLOAT32,
    DTYPE_INT32,
    SiliconMeshGroup,
    mesh_reduce_local,
    probe_local_rdma_ports,
)
import silicon_rdma  # noqa: E402
from specmd_prefetcher import (  # noqa: E402
    ExpertBlobLocation,
    MultiNodeSSDPartitionPlanner,
    NvmeExpertStreamer,
    SpecMDPrefetcher,
    get_vm_swapouts,
)
from tp_sharding import (  # noqa: E402
    AsymColumnParallelLinear,
    AsymRowParallelLinear,
    AsymSwitchGLU,
    compute_asymmetric_tp_plan,
    shard_model_asym_tp,
)


def _bf16_from_f32(arr: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)


def _f32_from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _bf16_add_ref(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _bf16_from_f32(_f32_from_bf16(a) + _f32_from_bf16(b))


def _cosine_similarity(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12
    mx.eval(num, den)
    return float((num / den).item())


# =============================================================================
# 1. RDMA Port Probing, ABI Compatibility, Loopback Mesh & Hierarchical Parity
# =============================================================================

class TestPhase41RDMAMeshAndProbe(unittest.TestCase):
    def test_01_all_legacy_and_phase4_symbols_present(self) -> None:
        lib = silicon_rdma._load_lib()
        legacy_symbols = (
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
        phase4_symbols = (
            "silicon_rdma_probe_local_ports",
            "silicon_rdma_init_mesh",
            "silicon_rdma_mesh_all_sum_raw",
            "silicon_rdma_register_ring_mr",
            "silicon_rdma_get_mr_rkey",
            "silicon_rdma_put_async",
            "silicon_rdma_put_wait",
            "silicon_rdma_mesh_reduce_local",
        )
        for sym in legacy_symbols + phase4_symbols:
            self.assertTrue(hasattr(lib, sym), f"Missing C ABI symbol: {sym}")

        feats = lib.silicon_rdma_bulk_features()
        self.assertEqual(feats & (1 | 2 | 8 | 16), (1 | 2 | 8 | 16))

    def test_02_probe_local_tb5_rdma_ports(self) -> None:
        info = probe_local_rdma_ports()
        self.assertIn("librdma_available", info)
        self.assertIn("ports", info)
        self.assertIn("active_count", info)
        self.assertTrue(info["librdma_available"], "Expected /usr/lib/librdma.dylib to be available on macOS")
        self.assertGreaterEqual(info["port_count"], 1, "Expected at least 1 local rdma_* port")
        self.assertGreaterEqual(info["active_count"], 1, "Expected at least 1 active TB5 RDMA port")
        for port in info["ports"]:
            self.assertTrue(port["name"].startswith("rdma_"))
            self.assertIn(port["state"], ("NOP", "DOWN", "INIT", "ARMED", "ACTIVE", "ACTIVE_DEFER"))
            self.assertIn("gid", port)
            self.assertIn("lid", port)
            if port["active"]:
                self.assertGreaterEqual(port["est_gbps"], 40.0)
                self.assertEqual(port["active_mtu"], 4096)

    def test_03_hierarchical_4n_all_sum_bit_exact_0_ulp(self) -> None:
        rng = np.random.default_rng(2026)
        sizes = (1, 7, 16, 33, 255, 4096, 65537)

        for n in sizes:
            # 1) BF16 hierarchical 4N: ((r0 + r1) + (r2 + r3)) — 0 ULP exact match
            f32_ranks = [
                (rng.standard_normal(n) * np.exp2(rng.integers(-6, 6, size=n))).astype(np.float32)
                for _ in range(4)
            ]
            bf16_ranks = [_bf16_from_f32(x) for x in f32_ranks]
            out_bf16 = np.empty(n, dtype=np.uint16)
            mesh_reduce_local(bf16_ranks, out_bf16, dtype_code=DTYPE_BFLOAT16, hierarchical=True)
            ref_bf16 = _bf16_add_ref(
                _bf16_add_ref(bf16_ranks[0], bf16_ranks[1]),
                _bf16_add_ref(bf16_ranks[2], bf16_ranks[3]),
            )
            self.assertTrue(
                np.array_equal(out_bf16, ref_bf16),
                f"BF16 4N hierarchical mismatch at n={n}",
            )

            # 2) FP32 hierarchical 4N — 0 ULP bit-exact
            out_f32 = np.empty(n, dtype=np.float32)
            mesh_reduce_local(f32_ranks, out_f32, dtype_code=DTYPE_FLOAT32, hierarchical=True)
            ref_f32 = (f32_ranks[0] + f32_ranks[1]) + (f32_ranks[2] + f32_ranks[3])
            self.assertTrue(
                np.array_equal(out_f32.view(np.uint32), ref_f32.view(np.uint32)),
                f"FP32 4N hierarchical mismatch at n={n}",
            )

            # 3) FP16 hierarchical 4N — 0 ULP bit-exact
            fp16_ranks = [np.clip(x, -100.0, 100.0).astype(np.float16) for x in f32_ranks]
            out_f16 = np.empty(n, dtype=np.float16)
            mesh_reduce_local(fp16_ranks, out_f16, dtype_code=DTYPE_FLOAT16, hierarchical=True)
            ref_f16 = (fp16_ranks[0] + fp16_ranks[1]) + (fp16_ranks[2] + fp16_ranks[3])
            self.assertTrue(
                np.array_equal(out_f16.view(np.uint16), ref_f16.view(np.uint16)),
                f"FP16 4N hierarchical mismatch at n={n}",
            )

            # 4) INT32 sequential ring reduction (3N & 4N)
            i32_ranks = [rng.integers(-10000, 10000, size=n, dtype=np.int32) for _ in range(4)]
            out_i32 = np.empty(n, dtype=np.int32)
            mesh_reduce_local(i32_ranks, out_i32, dtype_code=DTYPE_INT32, hierarchical=False)
            ref_i32 = i32_ranks[0] + i32_ranks[1] + i32_ranks[2] + i32_ranks[3]
            self.assertTrue(np.array_equal(out_i32, ref_i32), f"INT32 ring mismatch at n={n}")

    def test_04_loopback_mesh_and_one_sided_rdma_write_ring(self) -> None:
        cfg = {
            "topology": "hierarchical_4n",
            "loopback": True,
            "tiers": [[0, 1], [2, 3]],
            "cross_tier_pairs": [[0, 2], [1, 3]],
        }
        with SiliconMeshGroup(rank=0, world_size=4, mesh_config=cfg) as grp:
            self.assertEqual(grp.rank(), 0)
            self.assertEqual(grp.size(), 4)
            self.assertGreaterEqual(grp.num_rails(), 1)

            # Register a 64 KiB UMA ring buffer and issue async one-sided RDMA writes
            ring_src = np.arange(16384, dtype=np.uint32)
            remote_dst = np.zeros(16384, dtype=np.uint32)
            grp.register_ring_mr(ring_src.ctypes.data, ring_src.nbytes)

            rkey_peer1 = grp.get_mr_rkey(peer_rank=1)
            rkey_peer2 = grp.get_mr_rkey(peer_rank=2)
            self.assertGreater(rkey_peer1, 0)
            self.assertGreater(rkey_peer2, 0)
            self.assertNotEqual(rkey_peer1, rkey_peer2)

            # Put two non-overlapping slices via one-sided put_async + put_wait
            t1 = grp.put_async(
                peer_rank=1,
                local_off=0,
                remote_addr=remote_dst.ctypes.data,
                remote_rkey=rkey_peer1,
                n_bytes=4096 * 4,
            )
            t2 = grp.put_async(
                peer_rank=2,
                local_off=8192 * 4,
                remote_addr=remote_dst.ctypes.data + 8192 * 4,
                remote_rkey=rkey_peer2,
                n_bytes=4096 * 4,
            )
            grp.put_wait(t1)
            grp.put_wait(t2)

            self.assertTrue(np.array_equal(remote_dst[:4096], ring_src[:4096]))
            self.assertTrue(np.array_equal(remote_dst[8192:12288], ring_src[8192:12288]))
            self.assertTrue(np.all(remote_dst[4096:8192] == 0))

            # Loopback all_sum_raw copies cleanly without crash
            a = np.linspace(-2.0, 2.0, 1024, dtype=np.float32)
            b = np.zeros_like(a)
            grp.all_sum_raw(a.ctypes.data, b.ctypes.data, a.size, DTYPE_FLOAT32)
            self.assertTrue(np.array_equal(a, b))
            grp.barrier()


# =============================================================================
# 2. ClusterMeshDiscovery (<2s Auto-Discovery) & ClusterPolarKVDirectory
# =============================================================================

class TestClusterMeshDiscoveryAndPolarKV(unittest.TestCase):
    def test_01_local_probe_and_sub_2s_mdns_discovery(self) -> None:
        disc = ClusterMeshDiscovery()
        t0 = time.perf_counter()
        cap = disc.probe_local_node(node_id="local-node-0")
        probe_sec = time.perf_counter() - t0
        self.assertLess(probe_sec, 1.5)
        self.assertGreater(cap.uma_gib, 8.0)
        self.assertGreater(cap.gpu_cores, 0)
        self.assertGreater(cap.dram_bw_gbs, 50.0)
        self.assertGreaterEqual(len(cap.active_rdma_ports), 1)

        # Bounded mDNS discovery strictly < 2.0s
        t1 = time.perf_counter()
        topo = disc.discover_mesh(timeout_sec=0.5, include_local=True)
        elapsed = time.perf_counter() - t1
        self.assertLess(elapsed, 2.0, f"mDNS discovery took {elapsed:.2f}s (>= 2.0s budget)")
        self.assertGreaterEqual(topo.world_size, 1)
        self.assertEqual(topo.discovery_source, "mdns")

    def test_02_asymmetric_4n_3n_2n_topology_solver(self) -> None:
        disc = ClusterMeshDiscovery()

        # 4-node asymmetric 352 GiB / 1,626 GB/s cluster (generic logical names)
        hostfile_4n = [
            {
                "node_id": "tier1-node-b",
                "host": "node-3.local",
                "chip": "Apple M5 Pro",
                "uma_gib": 48.0,
                "gpu_cores": 20,
                "ane_cores": 16,
                "dram_bw_gbs": 273.0,
                "nvme_read_gbs": 12.5,
                "rdma_links": {
                    "tier1-node-a": ["rdma_p0", "rdma_p1"],
                    "tier0-node-b": ["rdma_p2"],
                },
            },
            {
                "node_id": "tier0-node-a",
                "host": "node-0.local",
                "chip": "Apple M5 Max",
                "uma_gib": 128.0,
                "gpu_cores": 40,
                "ane_cores": 16,
                "dram_bw_gbs": 546.0,
                "nvme_read_gbs": 13.5,
                "rdma_links": {
                    "tier0-node-b": ["rdma_p0", "rdma_p1", "rdma_p2"],
                    "tier1-node-a": ["rdma_p3"],
                },
            },
            {
                "node_id": "tier1-node-a",
                "host": "node-2.local",
                "chip": "Apple M5 Pro",
                "uma_gib": 48.0,
                "gpu_cores": 20,
                "ane_cores": 16,
                "dram_bw_gbs": 273.0,
                "nvme_read_gbs": 12.5,
                "rdma_links": {
                    "tier1-node-b": ["rdma_p0", "rdma_p1"],
                    "tier0-node-a": ["rdma_p2"],
                },
            },
            {
                "node_id": "tier0-node-b",
                "host": "node-1.local",
                "chip": "Apple M5 Max",
                "uma_gib": 128.0,
                "gpu_cores": 40,
                "ane_cores": 16,
                "dram_bw_gbs": 546.0,
                "nvme_read_gbs": 13.5,
                "rdma_links": {
                    "tier0-node-a": ["rdma_p0", "rdma_p1", "rdma_p2"],
                    "tier1-node-b": ["rdma_p3"],
                },
            },
        ]

        topo = disc.discover_mesh(hostfile=hostfile_4n)
        self.assertEqual(topo.world_size, 4)
        self.assertAlmostEqual(topo.aggregate_uma_gib, 352.0, places=1)
        self.assertAlmostEqual(topo.aggregate_dram_bw_gbs, 1638.0, places=1)
        self.assertEqual(topo.aggregate_gpu_cores, 120)
        self.assertEqual(topo.aggregate_ane_cores, 64)

        plan = disc.solve_asymmetric_plan(topo)
        self.assertEqual(plan.collective_strategy, "hierarchical_4n")
        self.assertEqual(plan.tiers, [[0, 1], [2, 3]])
        self.assertEqual(len(plan.cross_tier_pairs), 2)
        self.assertLess(plan.estimated_all_sum_8kb_us, 25.0)
        self.assertEqual(len(plan.per_rank_mesh_json), 4)
        # Verify deterministic ranking put 546 GB/s nodes at ranks 0, 1 and 273 GB/s at ranks 2, 3
        self.assertEqual([n.dram_bw_gbs for n in plan.ranked_nodes], [546.0, 546.0, 273.0, 273.0])

        # Verify 3-node triangle solves to ring and 2-node solves to direct_multi_rail
        topo_3n = disc.discover_mesh(hostfile=hostfile_4n[:3])
        plan_3n = disc.solve_asymmetric_plan(topo_3n)
        self.assertIn(plan_3n.collective_strategy, ("ring", "tree"))
        topo_2n = disc.discover_mesh(hostfile=hostfile_4n[:2])
        plan_2n = disc.solve_asymmetric_plan(topo_2n)
        self.assertEqual(plan_2n.collective_strategy, "direct_multi_rail")

    def test_03_polar_kv_directory_rdma_pull_vs_prefill(self) -> None:
        kv_dir = ClusterPolarKVDirectory(compression_ratio=3.765, default_link_gbps=80.0)
        # 4K-token PolarQuant KV slab (~107 MB for a 30B/48L 4-KV-head MoE -> ~12.2 ms over 80 Gbps TB5)
        slab_bytes = kv_dir.estimate_polar_kv_bytes(
            n_tokens=4096, n_layers=48, n_kv_heads=4, head_dim=128
        )
        kv_dir.register_slab(
            prefix_hash="sha256:repo_prefix_4k",
            rank=0,
            n_tokens=4096,
            n_bytes=slab_bytes,
            remote_addr=0x7000_0000_0000,
            remote_rkey=0xABCDEF01,
            n_layers=48,
            n_kv_heads=4,
            head_dim=128,
        )

        # Same rank -> instant local hit
        d_local = kv_dir.decide_pull_or_prefill("sha256:repo_prefix_4k", requester_rank=0)
        self.assertEqual(d_local.action, "local_hit")
        self.assertEqual(d_local.estimated_pull_ms, 0.0)

        # Remote rank -> one-sided RDMA pull (~12-16 ms vs ~1,638 ms prefill -> >100x faster!)
        d_remote = kv_dir.decide_pull_or_prefill(
            "sha256:repo_prefix_4k", requester_rank=2, prefill_tok_per_sec=2500.0
        )
        self.assertEqual(d_remote.action, "rdma_pull")
        self.assertEqual(d_remote.source_rank, 0)
        self.assertEqual(d_remote.remote_rkey, 0xABCDEF01)
        self.assertLess(d_remote.estimated_pull_ms, 18.0)
        self.assertGreater(d_remote.speedup, 100.0)

        # Missing prefix -> local prefill
        d_miss = kv_dir.decide_pull_or_prefill("sha256:unknown", requester_rank=1, n_tokens=512)
        self.assertEqual(d_miss.action, "local_prefill")


# =============================================================================
# 3. Bandwidth-Proportional Asym-TP=4 Sharding Exact MLX Parity
# =============================================================================

class _TinyQuantizedAttention(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_kv_heads: int, head_dim: int, bits: int = 4, group_size: int = 64):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.QuantizedLinear(hidden, n_heads * head_dim, bias=False, group_size=group_size, bits=bits)
        self.k_proj = nn.QuantizedLinear(hidden, n_kv_heads * head_dim, bias=False, group_size=group_size, bits=bits)
        self.v_proj = nn.QuantizedLinear(hidden, n_kv_heads * head_dim, bias=False, group_size=group_size, bits=bits)
        self.o_proj = nn.QuantizedLinear(n_heads * head_dim, hidden, bias=False, group_size=group_size, bits=bits)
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


class _TinyQuantizedSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int, bits: int = 4, group_size: int = 64):
        super().__init__()
        self.gate_proj = nn.QuantizedLinear(hidden, inter, bias=False, group_size=group_size, bits=bits)
        self.up_proj = nn.QuantizedLinear(hidden, inter, bias=False, group_size=group_size, bits=bits)
        self.down_proj = nn.QuantizedLinear(inter, hidden, bias=False, group_size=group_size, bits=bits)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyQuantizedSwitchLinear(nn.Module):
    def __init__(self, num_experts: int, out_dim: int, in_dim: int, bits: int = 4, group_size: int = 64):
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.mode = "affine"
        w = (mx.random.normal((num_experts, out_dim, in_dim)) * (in_dim ** -0.5)).astype(mx.float16)
        self.weight, self.scales, self.biases = mx.quantize(w, group_size=group_size, bits=bits)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


class _TinyQuantizedSwitchGLU(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int, bits: int = 4, group_size: int = 64):
        super().__init__()
        self.gate_proj = _TinyQuantizedSwitchLinear(num_experts, inter, hidden, bits=bits, group_size=group_size)
        self.up_proj = _TinyQuantizedSwitchLinear(num_experts, inter, hidden, bits=bits, group_size=group_size)
        self.down_proj = _TinyQuantizedSwitchLinear(num_experts, hidden, inter, bits=bits, group_size=group_size)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_exp = mx.expand_dims(x, (-2, -3))
        g = self.gate_proj(x_exp, indices)
        u = self.up_proj(x_exp, indices)
        return self.down_proj(nn.silu(g) * u, indices).squeeze(-2)


class _TinyQuantizedMoEMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int = 128, top_k: int = 8):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.switch_mlp = _TinyQuantizedSwitchGLU(num_experts, hidden, inter, bits=4, group_size=64)

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        return mx.sum(y * mx.expand_dims(scores, -1).astype(y.dtype), axis=-2)


class _TinyAsymModel(nn.Module):
    def __init__(self, hidden: int, inter: int, n_heads: int, n_kv_heads: int, head_dim: int, vocab: int, moe: bool = False):
        super().__init__()

        class _Args:
            tie_word_embeddings = False

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _TinyQuantizedAttention(hidden, n_heads, n_kv_heads, head_dim)
                self.mlp = _TinyQuantizedMoEMLP(hidden, inter, num_experts=128, top_k=8) if moe else _TinyQuantizedSwiGLU(hidden, inter)

        class _Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                self.layers = [_Block()]

        self.args = _Args()
        self.model = _Inner()
        self.lm_head = nn.QuantizedLinear(hidden, vocab, bias=False, group_size=64, bits=4)


class TestAsymmetricTP4Sharding(unittest.TestCase):
    def test_01_plan_ratios_8kv_12kv_128expert_bw_and_uma(self) -> None:
        bw_4n = [546.0, 546.0, 273.0, 273.0]

        # 8-KV-head 70B/235B -> 3:3:1:1 KV heads, 24:24:8:8 Q heads, 64-aligned FFN
        p_70b = compute_asymmetric_tp_plan(
            bw_4n, n_heads=64, n_kv_heads=8, intermediate_size=28672, group_size=64
        )
        self.assertEqual(p_70b.kv_heads_per_rank, [3, 3, 1, 1])
        self.assertEqual(p_70b.q_heads_per_rank, [24, 24, 8, 8])
        self.assertEqual(sum(p_70b.ffn_dims_per_rank), 28672)
        for d in p_70b.ffn_dims_per_rank:
            self.assertEqual(d % 64, 0)

        # 12-KV-head model -> exact 2:2:1:1 split
        p_12 = compute_asymmetric_tp_plan(
            bw_4n, n_heads=24, n_kv_heads=12, intermediate_size=12288, group_size=64
        )
        self.assertEqual(p_12.kv_heads_per_rank, [4, 4, 2, 2])
        self.assertEqual(p_12.q_heads_per_rank, [8, 8, 4, 4])
        self.assertEqual(p_12.ffn_dims_per_rank, [4096, 4096, 2048, 2048])

        # 128-Expert MoE by BW -> 42 / 42 / 22 / 22
        p_moe_bw = compute_asymmetric_tp_plan(
            bw_4n,
            n_heads=32,
            n_kv_heads=8,
            intermediate_size=1536,
            num_experts=128,
            uma_gib=[128.0, 128.0, 48.0, 48.0],
            model_size_gib=120.0,
        )
        self.assertFalse(p_moe_bw.uma_constrained)
        self.assertEqual(p_moe_bw.expert_counts_per_rank, [42, 42, 22, 22])

        # 128-Expert MoE UMA-constrained (>192 GiB) -> 48 / 48 / 16 / 16
        p_moe_uma = compute_asymmetric_tp_plan(
            bw_4n,
            n_heads=64,
            n_kv_heads=8,
            intermediate_size=1536,
            num_experts=128,
            uma_gib=[128.0, 128.0, 48.0, 48.0],
            model_size_gib=250.0,
        )
        self.assertTrue(p_moe_uma.uma_constrained)
        self.assertEqual(p_moe_uma.expert_counts_per_rank, [48, 48, 16, 16])

    def test_02_quantized_4bit_linear_3311_and_2211_exact_parity(self) -> None:
        mx.random.seed(101)
        x = mx.random.normal((2, 6, 512), dtype=mx.float16)

        for splits in ([192, 192, 64, 64], [256, 256, 128, 128]):
            inter = sum(splits)
            w_up = nn.QuantizedLinear(512, inter, bias=True, group_size=64, bits=4)
            w_down = nn.QuantizedLinear(inter, 512, bias=True, group_size=64, bits=4)
            mx.eval(w_up.parameters(), w_down.parameters())

            y_ref = w_down(nn.silu(w_up(x)))

            partials = []
            off = 0
            for r, dim in enumerate(splits):
                col = AsymColumnParallelLinear.from_linear(w_up, off, off + dim)
                row = AsymRowParallelLinear.from_linear(w_down, off, off + dim, rank=r)
                partials.append(row(nn.silu(col(x))))
                off += dim

            y_asym = partials[0] + partials[1] + partials[2] + partials[3]
            mx.eval(y_ref, y_asym)

            max_err = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_asym.astype(mx.float32))).item())
            cos = _cosine_similarity(y_ref, y_asym)
            self.assertLess(max_err, 1e-3, f"Asym quantized linear splits={splits} max_err={max_err}")
            self.assertGreater(cos, 0.99999, f"Asym quantized linear splits={splits} cos={cos}")

    def test_03_quantized_4bit_attention_3311_and_full_model_argmax_parity(self) -> None:
        mx.random.seed(202)
        hidden = 512
        # 8 KV heads, 64 Q heads (head_dim=64 -> q_dim=4096, kv_dim=512), FFN=1536 -> exact 3:3:1:1 / 2:2:1:1
        model_full = _TinyAsymModel(
            hidden=hidden, inter=1536, n_heads=64, n_kv_heads=8, head_dim=64, vocab=512, moe=False
        )
        mx.eval(model_full.parameters())

        bw_ratio = [546.0, 546.0, 273.0, 273.0]
        shards = [copy.deepcopy(model_full) for _ in range(4)]
        plans = [shard_model_asym_tp(shards[r], bw_ratio, rank=r, shard_lm_head=True) for r in range(4)]

        self.assertEqual([s.model.layers[0].self_attn.n_kv_heads for s in shards], [3, 3, 1, 1])
        self.assertEqual([s.model.layers[0].self_attn.n_heads for s in shards], [24, 24, 8, 8])

        toks = mx.array([[1, 17, 42, 99, 128, 255]])
        h0 = model_full.model.embed_tokens(toks).astype(mx.float16)

        # Reference unsharded block + lm_head
        ly_ref = model_full.model.layers[0]
        h_attn_ref = h0 + ly_ref.self_attn(h0)
        h_out_ref = h_attn_ref + ly_ref.mlp(h_attn_ref)
        logits_ref = model_full.lm_head(h_out_ref)

        # Simulated 4-node Asym-TP forward with all_sum after attn & mlp + vocab-parallel lm_head concat
        attn_sum = sum(shards[r].model.layers[0].self_attn(h0) for r in range(4))
        h_attn_tp = h0 + attn_sum
        mlp_sum = sum(shards[r].model.layers[0].mlp(h_attn_tp) for r in range(4))
        h_out_tp = h_attn_tp + mlp_sum
        logits_tp = mx.concatenate([shards[r].lm_head(h_out_tp) for r in range(4)], axis=-1)

        mx.eval(h_out_ref, h_out_tp, logits_ref, logits_tp)

        max_err = float(mx.max(mx.abs(h_out_ref.astype(mx.float32) - h_out_tp.astype(mx.float32))).item())
        cos = _cosine_similarity(h_out_ref, h_out_tp)
        self.assertLess(max_err, 1e-3, f"Asym-TP=4 attention+MLP max_err={max_err}")
        self.assertGreater(cos, 0.99999, f"Asym-TP=4 attention+MLP cos={cos}")

        ref_argmax = mx.argmax(logits_ref, axis=-1).tolist()
        tp_argmax = mx.argmax(logits_tp, axis=-1).tolist()
        self.assertEqual(ref_argmax, tp_argmax, "Asym-TP=4 argmax mismatch vs unsharded reference")
        self.assertEqual(plans[0].kv_heads_per_rank, [3, 3, 1, 1])

    def test_04_quantized_4bit_128expert_moe_42_42_22_22_and_48_48_16_16_parity(self) -> None:
        mx.random.seed(303)
        x = mx.random.normal((1, 8, 256), dtype=mx.float16)
        moe_full = _TinyQuantizedMoEMLP(hidden=256, inter=256, num_experts=128, top_k=8)
        mx.eval(moe_full.parameters())
        y_ref = moe_full(x)

        for expert_splits in ([42, 42, 22, 22], [48, 48, 16, 16]):
            gates = mx.softmax(moe_full.gate(x).astype(mx.float32), axis=-1)
            inds = mx.argpartition(gates, kth=-8, axis=-1)[..., -8:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

            partials = []
            off = 0
            for cnt in expert_splits:
                shard_sw = AsymSwitchGLU.from_switch_glu(moe_full.switch_mlp, off, off + cnt)
                partials.append(shard_sw(x, inds, scores=scores))
                off += cnt

            y_ep = partials[0] + partials[1] + partials[2] + partials[3]
            mx.eval(y_ref, y_ep)

            max_err = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_ep.astype(mx.float32))).item())
            cos = _cosine_similarity(y_ref, y_ep)
            self.assertLess(max_err, 1e-3, f"128E AsymSwitchGLU {expert_splits} max_err={max_err}")
            self.assertGreater(cos, 0.99999, f"128E AsymSwitchGLU {expert_splits} cos={cos}")


# =============================================================================
# 4. Live Metal MTLIOCommandQueue NVMe Streamer (Bit-Exact SHA-256, LFU, 0 Swap)
# =============================================================================

class TestMTLIOCommandQueueNvmeStreamer(unittest.TestCase):
    def test_01_live_mtlio_streaming_sha256_overlap_lfu_and_zero_swapouts(self) -> None:
        blob_bytes = 512 * 1024  # 512 KiB per expert blob
        num_experts = 12
        rng = np.random.default_rng(777)

        ref_hashes: dict[int, str] = {}
        with tempfile.TemporaryDirectory() as td:
            shard_path = Path(td) / "experts_shard.bin"
            with open(shard_path, "wb") as f:
                for eid in range(num_experts):
                    payload = rng.bytes(blob_bytes)
                    ref_hashes[eid] = hashlib.sha256(payload).hexdigest()
                    f.write(payload)

            swap_before = get_vm_swapouts()
            # Budget holds 4 experts (2 MiB) -> forces real LFU eviction across 12 experts + double-buffered staging
            with NvmeExpertStreamer(
                uma_budget_bytes=4 * blob_bytes,
                staging_slot_bytes=blob_bytes,
                num_staging_slots=4,
            ) as streamer:
                fid = streamer.register_file(shard_path)
                st0 = streamer.stats()
                self.assertEqual(st0["metal_io_active"], 1, "Expected live Metal MTLIOCommandQueue")
                self.assertEqual(st0["staging_slots"], 4)

                # Phase A: Double-buffered overlapped async prefetch of 4 hot experts [0..3]
                hot_tickets = [
                    (eid, streamer.prefetch_async(0, eid, fid, eid * blob_bytes, blob_bytes))
                    for eid in range(4)
                ]
                for eid, tid in hot_tickets:
                    streamer.wait(tid)
                    data = streamer.read_bytes(tid)
                    self.assertEqual(len(data), blob_bytes)
                    self.assertEqual(hashlib.sha256(data).hexdigest(), ref_hashes[eid])
                    self.assertNotEqual(streamer.get_mtl_buffer(tid), 0)
                    streamer.release_ticket(tid)

                # Warm frequency on hot experts [0, 1] so LFU retains them over [2, 3]
                for _ in range(4):
                    for eid in (0, 1):
                        tid = streamer.prefetch_async(0, eid, fid, eid * blob_bytes, blob_bytes)
                        self.assertEqual(hashlib.sha256(streamer.read_bytes(tid)).hexdigest(), ref_hashes[eid])
                        streamer.release_ticket(tid)

                # Phase B: Stream cold tail experts [4..11] in overlapped pairs -> verifies LFU eviction + SHA-256
                for pair_start in range(4, num_experts, 2):
                    t_a = streamer.prefetch_async(0, pair_start, fid, pair_start * blob_bytes, blob_bytes)
                    t_b = streamer.prefetch_async(0, pair_start + 1, fid, (pair_start + 1) * blob_bytes, blob_bytes)
                    for eid, tid in ((pair_start, t_a), (pair_start + 1, t_b)):
                        streamer.wait(tid)
                        got = streamer.read_bytes(tid)
                        self.assertEqual(hashlib.sha256(got).hexdigest(), ref_hashes[eid])
                        streamer.release_ticket(tid)

                # Hot experts 0 and 1 must STILL be resident in LFU cache!
                self.assertTrue(streamer.is_cached(0, 0), "Hot expert 0 should remain in LFU cache")
                self.assertTrue(streamer.is_cached(0, 1), "Hot expert 1 should remain in LFU cache")

                st = streamer.stats()
                self.assertGreaterEqual(st["cache_hits"], 8)
                self.assertGreaterEqual(st["evictions"], 8)
                self.assertLessEqual(st["cached_bytes"], st["uma_budget_bytes"])
                self.assertEqual(st["bytes_streamed"], num_experts * blob_bytes)

            swap_after = get_vm_swapouts()
            self.assertEqual(
                swap_after - swap_before,
                0,
                f"Expected 0 macOS swapouts during MTLIO streaming, got {swap_after - swap_before}",
            )


# =============================================================================
# 5. SpecMD 3-Layer-Ahead Router Lookahead & >500 GB Multi-Node SSD Planner
# =============================================================================

class TestSpecMDPrefetcherAndSSDPlanner(unittest.TestCase):
    def test_01_specmd_3layer_lookahead_hit_rate_and_bit_exact_data(self) -> None:
        rng = np.random.default_rng(909)
        n_layers = 12
        n_experts = 32
        hidden_dim = 64
        top_k = 4
        blob_bytes = 64 * 1024  # 64 KiB per expert blob

        # Create router weights with Zipf-like bias skew (hot experts + residual-driven cold tail)
        zipf_bias = np.array([2.4 / ((i + 1) ** 0.7) for i in range(n_experts)], dtype=np.float32)
        router_w = {
            ly: (rng.standard_normal((n_experts, hidden_dim)).astype(np.float32) * 0.25)
            for ly in range(n_layers)
        }
        router_b = {ly: zipf_bias.copy() for ly in range(n_layers)}

        # Generate realistic transformer residual trajectories: h_{l+1} = h_l + small_drift
        n_steps = 20
        trajectories = np.zeros((n_steps, n_layers, hidden_dim), dtype=np.float32)
        for s in range(n_steps):
            h = rng.standard_normal(hidden_dim).astype(np.float32)
            for ly in range(n_layers):
                trajectories[s, ly] = h
                h = 0.96 * h + rng.standard_normal(hidden_dim).astype(np.float32) * 0.08

        ref_hashes: dict[tuple[int, int], str] = {}
        with tempfile.TemporaryDirectory() as td:
            shard_path = Path(td) / "moe_layers.bin"
            catalog: dict[tuple[int, int], ExpertBlobLocation] = {}
            offset = 0
            with open(shard_path, "wb") as f:
                for ly in range(n_layers):
                    for eid in range(n_experts):
                        raw = rng.bytes(blob_bytes)
                        ref_hashes[(ly, eid)] = hashlib.sha256(raw).hexdigest()
                        f.write(raw)
                        catalog[(ly, eid)] = ExpertBlobLocation(ly, eid, 1, offset, blob_bytes)
                        offset += blob_bytes

            # Budget fits 50% of experts across layers -> forces cold-tail NVMe streaming
            budget_bytes = (n_layers * n_experts // 2) * blob_bytes
            with NvmeExpertStreamer(
                uma_budget_bytes=budget_bytes,
                staging_slot_bytes=blob_bytes,
                num_staging_slots=4,
            ) as streamer:
                fid = streamer.register_file(shard_path)
                catalog = {
                    k: ExpertBlobLocation(v.layer_idx, v.expert_id, fid, v.file_offset, v.n_bytes)
                    for k, v in catalog.items()
                }
                prefetcher = SpecMDPrefetcher(
                    streamer=streamer,
                    router_weights=router_w,
                    router_biases=router_b,
                    expert_catalog=catalog,
                    lookahead_layers=3,
                    top_k_active=top_k,
                    top_k_prefetch=6,
                )

                # Calibrate 3-layer residual drift on first 8 trajectories
                for ly in range(n_layers - 3):
                    prefetcher.calibrate_drift(
                        ly, ly + 3, trajectories[:8, ly], trajectories[:8, ly + 3]
                    )

                # Execute steps 8..19 with 3-layer SpecMD lookahead + verify bit-exact SHA-256 on every expert!
                for s in range(8, n_steps):
                    prefetcher.prefetch_initial_layers(trajectories[s, 0])
                    for ly in range(n_layers):
                        h_l = trajectories[s, ly]
                        # Trigger 3-layer-ahead async MTLIOCommandQueue prefetch for layer l+3
                        prefetcher.prefetch_ahead(ly, h_l)

                        # Actual router selects top_k experts at layer ly
                        logits = h_l @ router_w[ly].T + router_b[ly]
                        actual_ids = np.argsort(logits)[-top_k:][::-1].tolist()
                        acq = prefetcher.acquire_layer_experts(ly, actual_ids)
                        for eid, item in acq.items():
                            got = ctypes.string_at(item.ptr, item.n_bytes)
                            self.assertEqual(hashlib.sha256(got).hexdigest(), ref_hashes[(ly, eid)])
                        prefetcher.release_acquired(acq)

                m = prefetcher.metrics()
                self.assertGreater(m["specmd_prefetch_hits"], 0)
                self.assertGreater(m["uma_cache_hits"], 0)
                self.assertGreater(
                    m["effective_hit_rate"],
                    0.85,
                    f"Expected combined UMA+SpecMD hit rate > 85%, got {m['effective_hit_rate']:.3f}",
                )

    def test_02_multinode_ssd_partition_planner_over_500gb(self) -> None:
        nodes_4n = [
            {"node_id": "node-0", "uma_gib": 128.0, "nvme_read_gbs": 13.5},
            {"node_id": "node-1", "uma_gib": 128.0, "nvme_read_gbs": 13.5},
            {"node_id": "node-2", "uma_gib": 48.0, "nvme_read_gbs": 12.5},
            {"node_id": "node-3", "uma_gib": 48.0, "nvme_read_gbs": 12.5},
        ]
        planner = MultiNodeSSDPartitionPlanner(uma_budget_fraction=0.82, lookahead_layers=3)

        for model_name, expected_experts in (
            ("DeepSeek-V4.1-FP8", 256),
            ("Inkling-2-Small-MXFP8", 128),
        ):
            plan = planner.plan(model_name, nodes_4n)
            self.assertGreater(plan.total_size_gb, 500.0)
            self.assertAlmostEqual(plan.cluster_uma_gib, 352.0, places=1)
            self.assertAlmostEqual(plan.cluster_uma_budget_gib, 352.0 * 0.82, places=1)
            self.assertGreaterEqual(plan.aggregate_nvme_read_gbs, 50.0)
            self.assertEqual(sum(p.num_local_experts for p in plan.partitions), expected_experts)
            self.assertGreaterEqual(plan.estimated_lfu_hit_rate, 0.70)
            self.assertTrue(
                plan.dma_fully_hidden_by_specmd,
                f"{model_name}: cold DMA {plan.estimated_nvme_dma_ms_per_layer:.2f}ms "
                f"exceeded 3-layer SpecMD window {plan.estimated_3layer_compute_window_ms:.2f}ms",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
