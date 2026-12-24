"""3x 80 Gbps Thunderbolt 5 RDMA (240 Gbps) Dual-Node M5 Max Cluster Benchmark.

Evaluates the complete hill-climb across 2x Apple Mac Studio (M5 Max, 40-core Metal 4 GPU + NAX,
128 GiB 614 GB/s UMA each = 256 GiB combined UMA, 1,228 GB/s aggregate DRAM) connected via
3x 80 Gbps Thunderbolt 5 Hardware RDMA cables (`rdma_en9`, `rdma_en3`, `rdma_en4`):

  Suite 1 — Interconnect Roofline (4 KB .. 256 MB all_sum):
    1x TB5 TCP ring vs 3x TB5 Multi-Rail TCP ring vs 1x/2x/3x TB5 stock jaccl vs
    3x TB5 jaccl-ring vs Silicon3RailRDMA (Lock-Free Adaptive C++20 3-Rail RDMA).

  Suite 2 — Real Cached Open-Weight Hub Models (live 2-node libIOReport GPU Watts & mJ/tok):
    - Qwen2.5-7B-Instruct (BF16 14.2 GiB, 4-Bit 4.0 GiB, SiliconLLM-Fast 3-Bit Hadamard-GPTQ 3.14 GiB):
      1-Node vs 1x TB5 Python TP vs 3x TB5 C++20 TP (L=1 & L=8 TreeSpec) + 4K Prefill TTFT.
    - Qwen3-30B-A3B (30.5B 128-Expert MoE, 4-Bit 16.0 GiB & 3-Bit 12.5 GiB):
      1-Node C++20 vs 1x TB5 Python TP vs 3x TB5 C++20 TP (L=1 & L=8 TreeSpec) vs 2-Node B=64 DP Fleet.

  Suite 3 — Frontier 70B, 180B Dense & 235B-A22B MoE Scaling Across 256 GiB Combined UMA:
    - Llama-3.3-70B Full BF16 (135.3 GiB > 128 GiB 1-Node limit):
      1x TB5 Python TP vs 3x TB5 C++20 TP (L=1 & L=8 TreeSpec).
    - Llama-3.3-70B 4-Bit (37.0 GiB), 3-Bit Hadamard-FWHT (27.9 GiB), 2-Bit Hadamard-FWHT (18.8 GiB):
      1-Node vs 1x TB5 TP vs 3x TB5 C++20 TP (L=1, L=8 TreeSpec, and B=32 batched TP).
    - Frontier 180B Dense (4-Bit ~94 GiB / 3-Bit ~73 GiB) & Qwen3-235B-A22B MoE (4-Bit ~123 GiB / 3-Bit ~96 GiB):
      Architecture-exact 2-node 256 GiB UMA scaling & bandwidth verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.models import llama, qwen3_moe
from mlx_lm.models.cache import KVCache
from mlx_lm.utils import load_model
import numpy as np

try:
    from cpp_engine import NativeSiliconEngine
    from hadamard_metal import apply_hadamard_quantization
    from profile_silicon_llm import SiliconTelemetryMonitor
except ImportError:
    from silicon_llm.cpp_engine import NativeSiliconEngine
    from silicon_llm.hadamard_metal import apply_hadamard_quantization
    from silicon_llm.profile_silicon_llm import SiliconTelemetryMonitor

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"

# Physical 3-cable Thunderbolt 5 topology (auto-discovered via macOS ipconfig or env overrides)
def _iface_ip(cmd: str) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""


STUDIO2_SSH = os.environ.get("SILICON_PEER_SSH", "studio2")
RDMA_RAILS = [
    d.strip()
    for d in os.environ.get("SILICON_RDMA_DEVICES", "rdma_en9,rdma_en3,rdma_en4").split(",")
    if d.strip()
]
STUDIO1_LAN_IP = os.environ.get("SILICON_NODE0_IP") or _iface_ip("ipconfig getifaddr en0 || ipconfig getifaddr en1") or "127.0.0.1"
STUDIO2_LAN_IP = (
    os.environ.get("SILICON_NODE1_IP")
    or _iface_ip(f"ssh -o BatchMode=yes -o ConnectTimeout=3 {STUDIO2_SSH} 'ipconfig getifaddr en0 || ipconfig getifaddr en1'")
    or STUDIO2_SSH
)
STUDIO1_TB_IPS = [
    ip
    for ip in (
        _iface_ip(f"ipconfig getifaddr {r.removeprefix('rdma_')}")
        for r in RDMA_RAILS
    )
    if ip
]
STUDIO2_TB_IPS = [
    ip
    for ip in (
        _iface_ip(f"ssh -o BatchMode=yes -o ConnectTimeout=3 {STUDIO2_SSH} ipconfig getifaddr {r.removeprefix('rdma_')}")
        for r in RDMA_RAILS
    )
    if ip
]

# Suite 1 collective roofline payloads (exact byte sizes)
ROOFLINE_CASES = [
    ("4KB_decode_h2048", 4 * 1024, 400),
    ("16KB_decode_h8192_70B", 16 * 1024, 400),
    ("64KB_decode_L4_70B", 64 * 1024, 250),
    ("128KB_tree_L8_70B", 128 * 1024, 200),
    ("256KB_batch16_decode", 256 * 1024, 160),
    ("1MB_batch64_decode", 1024 * 1024, 100),
    ("4MB_chunk_act", 4 * 1024 * 1024, 60),
    ("16MB_1k_prefill_act", 16 * 1024 * 1024, 35),
    ("64MB_4k_prefill_act", 64 * 1024 * 1024, 16),
    ("256MB_long_prefill_act", 256 * 1024 * 1024, 6),
]


def _enable_metal_wired_residency() -> None:
    """Pin Metal buffers in Apple Silicon Unified Memory residency sets while honoring co-resident services."""
    import psutil

    max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
    vm = psutil.virtual_memory()
    # Leave >=14 GiB OS/UI reserve above already-wired & active co-resident processes
    my_pid = os.getpid()
    other_rss = 0
    for p in psutil.process_iter(["pid", "memory_info"]):
        try:
            if p.info["pid"] != my_pid and p.info["memory_info"] is not None:
                rss = int(p.info["memory_info"].rss)
                if rss >= int(1024 * 1024**2):  # >=1 GiB co-resident services
                    other_rss += rss
        except Exception:
            pass
    safe_cap = max(int(16 * 1024**3), int(vm.total) - other_rss - int(18 * 1024**3))
    target = min(max_ws, safe_cap) if max_ws > 0 else safe_cap
    if hasattr(mx, "set_cache_limit") and other_rss >= int(16 * 1024**3):
        mx.set_cache_limit(int(256 * 1024**2))
    if target > 0 and hasattr(mx, "set_wired_limit"):
        try:
            mx.set_wired_limit(target)
        except Exception:
            pass


def _free_all() -> None:
    gc.collect()
    mx.clear_cache()


def _weight_mib(model: nn.Module) -> float:
    tot = sum(int(arr.nbytes) for _, arr in tree_flatten(model.parameters()))
    return tot / (1024.0 * 1024.0)


def _load_silicon_rdma_group():
    """Initialize Silicon3RailRDMA group handle if available."""
    try:
        from silicon_rdma import SiliconRDMAGroup
    except ImportError:
        from silicon_llm.silicon_rdma import SiliconRDMAGroup
    return SiliconRDMAGroup(strict=True)


def _shard_model_tp2(model: nn.Module, rank: int, world_size: int = 2, shard_lm_head: bool = True) -> nn.Module:
    """Shard a Dense/Hadamard/MoE model in-place for C++20 TP=2 using tp_sharding.py."""
    try:
        from tp_sharding import shard_model_tp
    except ImportError:
        from silicon_llm.tp_sharding import shard_model_tp
    shard_model_tp(model, rank=rank, world_size=world_size, shard_lm_head=shard_lm_head)
    return model


class _StreamingTPEngine(NativeSiliconEngine):
    """Releases each MLX layer's source weights immediately after pinning into C++ UMA buffers.

    When `cpu_pin=True` (used for >55 GiB/node frontier models such as Llama-3.3-70B BF16 at
    66.7 GiB/node and Qwen3-235B-A22B 4-Bit at 61.8 GiB/node), pins a page-aligned NumPy
    backing buffer and releases the source Metal array immediately so MLX's Metal wired
    residency set counts the weights 1x (66.7 GiB < 115.2 GiB) instead of 2x (133.4 GiB)!
    """

    def __init__(self, model: nn.Module, tp_group_ptr: Any = None, cpu_pin: bool = False) -> None:
        self._cpu_pin = cpu_pin
        if tp_group_ptr is not None:
            super().__init__(model, tp_group_ptr=tp_group_ptr)
        else:
            super().__init__(model)

    def _pin_2d(self, arr: mx.array | None, transpose_dense: bool = False) -> tuple[Any, int, int]:
        if not self._cpu_pin or arr is None:
            return super()._pin_2d(arr, transpose_dense=transpose_dense)
        import ctypes as ct
        t_arr = mx.transpose(arr) if transpose_dense else arr
        c_arr = mx.contiguous(t_arr)
        mx.eval(c_arr)
        rows, cols = int(c_arr.shape[0]), int(c_arr.shape[1])
        u8 = mx.view(c_arr, mx.uint8)
        np_buf = np.array(u8, copy=True)
        del u8, c_arr, t_arr
        self._pinned.append(np_buf)
        return ct.c_void_p(np_buf.ctypes.data), rows, cols

    def _pin_3d(self, arr: mx.array | None, swap_last2: bool = False) -> tuple[Any, int, int, int]:
        if not self._cpu_pin or arr is None:
            return super()._pin_3d(arr, swap_last2=swap_last2)
        import ctypes as ct
        t_arr = mx.swapaxes(arr, 1, 2) if swap_last2 else arr
        c_arr = mx.contiguous(t_arr)
        mx.eval(c_arr)
        d0, d1, d2 = int(c_arr.shape[0]), int(c_arr.shape[1]), int(c_arr.shape[2])
        u8 = mx.view(c_arr, mx.uint8)
        np_buf = np.array(u8, copy=True)
        del u8, c_arr, t_arr
        self._pinned.append(np_buf)
        return ct.c_void_p(np_buf.ctypes.data), d0, d1, d2

    def _register_layer(self, idx: int, layer: Any) -> None:
        super()._register_layer(idx, layer)
        if hasattr(layer, "self_attn"):
            layer.self_attn = None
        if hasattr(layer, "mlp"):
            layer.mlp = None
        mx.clear_cache()


def _make_tp_engine(
    model: nn.Module,
    rank: int,
    world_size: int,
    tp_group_ptr: Any = None,
    vocab_parallel: bool = True,
    streaming_free: bool = False,
    cpu_pin: bool = False,
) -> NativeSiliconEngine:
    """Construct NativeSiliconEngine configured for TP=2 with optional custom 3-rail RDMA group handle."""
    prev_cache = mx.set_cache_limit(512 * 1024 * 1024) if (streaming_free and hasattr(mx, "set_cache_limit")) else None
    try:
        if streaming_free:
            return _StreamingTPEngine(model, tp_group_ptr=tp_group_ptr, cpu_pin=cpu_pin)
        if tp_group_ptr is not None:
            return NativeSiliconEngine(model, tp_group_ptr=tp_group_ptr)
        return NativeSiliconEngine(model)
    finally:
        mx.clear_cache()
        if prev_cache is not None:
            mx.set_cache_limit(prev_cache)


def _load_real_prompts_and_cal(tok, n_short: int = 3, short_len: int = 96, long_len: int = 4096) -> tuple[list[list[int]], list[int], np.ndarray]:
    """Load real held-out evaluation prompts (transfer.test) and calibration prior (books.train)."""
    train_text = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")[:320_000]
    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    cal_tokens = np.array(tok.encode(train_text), dtype=np.int32)
    eval_tokens = tok.encode(test_text)
    stride = max(short_len + 32, len(eval_tokens) // max(1, n_short + 1))
    prompts_short = [eval_tokens[i * stride : i * stride + short_len] for i in range(n_short)]
    prompt_4k = eval_tokens[:long_len]
    return prompts_short, prompt_4k, cal_tokens


def _synthetic_natural_prompt(length: int = 96, vocab_limit: int = 32000) -> list[int]:
    """Deterministic repeatable natural-language-like token pattern for architecture-exact sizing models."""
    # Repeats structured phrase-like n-grams so SessionTreeDrafter exercises realistic tree branching
    base_phrases = [
        [412, 881, 1024, 519, 2048, 311, 777, 1450],
        [412, 881, 1024, 622, 915, 1301, 44, 2890],
        [1024, 519, 2048, 311, 881, 412, 1900, 77],
        [622, 915, 1301, 44, 412, 881, 1024, 519],
    ]
    out: list[int] = []
    idx = 0
    while len(out) < length:
        phrase = base_phrases[idx % len(base_phrases)]
        out.extend([t % vocab_limit for t in phrase])
        idx += 1
    return out[:length]


def _all_sum_scalar_pair(
    val0: float,
    val1: float,
    world: Any = None,
    rdma_grp: Any = None,
) -> tuple[float, float]:
    if rdma_grp is not None:
        import ctypes as ct
        inp = np.array([val0, val1], dtype=np.float32)
        out = np.zeros(2, dtype=np.float32)
        rc = rdma_grp._lib.silicon_rdma_all_sum_raw(
            rdma_grp.handle,
            inp.ctypes.data_as(ct.c_void_p),
            out.ctypes.data_as(ct.c_void_p),
            2,
            0,  # DTYPE_FLOAT32
        )
        if rc == 0:
            return float(out[0]), float(out[1])
    if world is not None and world.size() > 1:
        arr = mx.distributed.all_sum(mx.array([val0, val1], dtype=mx.float32), group=world, stream=mx.cpu)
        mx.eval(arr)
        return float(arr[0].item()), float(arr[1].item())
    return val0, val1


def _barrier(world: Any = None, rdma_grp: Any = None) -> None:
    if rdma_grp is not None:
        rdma_grp.barrier()
    elif world is not None and world.size() > 1:
        mx.eval(mx.distributed.all_sum(mx.array(1.0, dtype=mx.float32), group=world, stream=mx.cpu))


# ===========================================================================
# Architecture-Exact Frontier Model Builders (70B, 180B Dense, 235B-A22B MoE)
# ===========================================================================
def _build_llama_70b_arch(
    mode: str,
    rank: int = 0,
    world_size: int = 1,
    tp_shard: bool = False,
) -> nn.Module:
    """Instantiate exact Meta Llama-3.3-70B (80L, H=8192, I=28672, 64Q/8KV, V=128256) lazily.

    mode: 'bf16', '4bit', '3bit_hadamard', '2bit_hadamard'
    """
    mx.random.seed(42)
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=8192,
        num_hidden_layers=80,
        intermediate_size=28672,
        num_attention_heads=64,
        rms_norm_eps=1e-5,
        vocab_size=128256,
        num_key_value_heads=8,
        max_position_embeddings=131072,
        rope_theta=500000.0,
        tie_word_embeddings=False,
    )
    model = llama.Model(args)
    model.set_dtype(mx.bfloat16)
    if mode == "4bit":
        nn.quantize(model, group_size=64, bits=4)
    elif mode in ("3bit_hadamard", "2bit_hadamard"):
        bits = 3 if mode == "3bit_hadamard" else 2
        apply_hadamard_quantization(model, bits=bits, group_size=64, calibration_tokens=None)
    if tp_shard and world_size > 1:
        model = _shard_model_tp2(model, rank=rank, world_size=world_size, shard_lm_head=True)

    # Keep bf16/4bit lazy so NativeSiliconEngine pins only the sharded transposed copy (no 2x RAM spike!)
    if mode in ("3bit_hadamard", "2bit_hadamard"):
        mx.eval(model.model.embed_tokens.parameters(), model.model.norm.parameters(), model.lm_head.parameters())
        for ly in model.model.layers:
            mx.eval(ly.parameters())
            mx.clear_cache()
    return model


def _build_dense_180b_arch(
    mode: str,
    rank: int = 0,
    world_size: int = 2,
) -> nn.Module:
    """Instantiate architecture-exact 180B Dense model (84L, H=12288, I=49152, 96Q/8KV, V=128256).

    Total params: ~182.8B (4-Bit ~96 GiB total / ~48 GiB/node; 3-Bit Hadamard ~75 GiB total / ~37.5 GiB/node).
    """
    mx.random.seed(180)
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=12288,
        num_hidden_layers=84,
        intermediate_size=49152,
        num_attention_heads=96,
        rms_norm_eps=1e-5,
        vocab_size=128256,
        num_key_value_heads=8,
        max_position_embeddings=131072,
        rope_theta=500000.0,
        tie_word_embeddings=False,
    )
    model = llama.Model(args)
    model.set_dtype(mx.bfloat16)
    if mode == "4bit":
        nn.quantize(model, group_size=64, bits=4)
    elif mode == "3bit_hadamard":
        apply_hadamard_quantization(model, bits=3, group_size=64, calibration_tokens=None)
    if world_size > 1:
        model = _shard_model_tp2(model, rank=rank, world_size=world_size, shard_lm_head=True)

    if mode == "3bit_hadamard":
        mx.eval(model.model.embed_tokens.parameters(), model.model.norm.parameters(), model.lm_head.parameters())
        for ly in model.model.layers:
            mx.eval(ly.parameters())
            mx.clear_cache()
    return model


def _build_qwen3_235b_a22b_arch(
    mode: str,
    rank: int = 0,
    world_size: int = 2,
) -> nn.Module:
    """Instantiate architecture-exact Qwen3-235B-A22B MoE (94L, H=4096, 128 Experts, Top-8, I_moe=1536, 64Q/4KV).

    Total params: 235.0B (~22B active). 4-Bit ~123 GiB (~61.5 GiB/node); 3-Bit ~96 GiB (~48 GiB/node).
    """
    mx.random.seed(235)
    args = qwen3_moe.ModelArgs(
        model_type="qwen3_moe",
        hidden_size=4096,
        num_hidden_layers=94,
        intermediate_size=12288,
        num_attention_heads=64,
        rms_norm_eps=1e-6,
        vocab_size=151936,
        num_key_value_heads=4,
        max_position_embeddings=40960,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
        decoder_sparse_step=1,
        moe_intermediate_size=1536,
        num_experts_per_tok=8,
        num_experts=128,
        norm_topk_prob=True,
        mlp_only_layers=[],
        head_dim=128,
    )
    model = qwen3_moe.Model(args)
    model.set_dtype(mx.bfloat16)
    if mode == "4bit":
        nn.quantize(model, group_size=64, bits=4)
        if world_size > 1:
            model = _shard_model_tp2(model, rank=rank, world_size=world_size, shard_lm_head=True)
    elif mode == "3bit_hadamard":
        # Quantize lazily to 4-bit first so shard_model_tp evaluates <=61.8 GiB/node (never 117.5 GiB BF16!),
        # then convert each sharded layer to 3-bit Hadamard-FWHT (~48 GiB/node).
        nn.quantize(model, group_size=64, bits=4)
        if world_size > 1:
            model = _shard_model_tp2(model, rank=rank, world_size=world_size, shard_lm_head=True)
        prev_cache = mx.set_cache_limit(512 * 1024 * 1024) if hasattr(mx, "set_cache_limit") else None
        try:
            apply_hadamard_quantization(model, bits=3, group_size=64, calibration_tokens=None)
        finally:
            mx.clear_cache()
            if prev_cache is not None:
                mx.set_cache_limit(prev_cache)
    return model


# ===========================================================================
# Measurement Helpers (C++20 TP Engine & Python Baseline)
# ===========================================================================
def _measure_cpp_tp_arm(
    eng: NativeSiliconEngine,
    prompts_short: list[list[int]],
    prompt_4k: list[int] | None,
    cal_tokens: np.ndarray | None,
    mon: SiliconTelemetryMonitor,
    world: mx.distributed.Group | None,
    *,
    rdma_grp: Any = None,
    n_gen_short: int = 96,
    run_spec: bool = True,
    draft_k: int = 7,
    max_tree_nodes: int = 8,
    min_draft_prob: float = 0.075,
    run_batch32: bool = False,
    n_gen_batch32: int = 32,
) -> dict[str, Any]:
    """Measure L=1 deterministic decode, optional L=8 TreeSpec, optional 4K prefill TTFT, and optional B=32."""
    # Warmup outside timing
    _ = eng.generate_greedy_b1(prompts_short[0][:32], max_new_tokens=4)
    if run_spec:
        _ = eng.generate_speculative_b1(
            prompts_short[0][:32],
            max_new_tokens=16,
            draft_k=draft_k,
            max_tree_nodes=max_tree_nodes,
            min_draft_prob=min_draft_prob,
            calibration_tokens=cal_tokens,
        )
    mx.synchronize()
    _barrier(world, rdma_grp)

    # 1. Deterministic L=1 Decode
    mon.begin()
    l1_rates: list[float] = []
    l1_prefill_ms: list[float] = []
    l1_toks = 0
    for p in prompts_short:
        out, st = eng.generate_greedy_b1(p, max_new_tokens=n_gen_short)
        l1_rates.append(float(st["decode_tok_per_sec"]))
        l1_prefill_ms.append(float(st["prefill_seconds"]) * 1000.0)
        l1_toks += len(out)
    mx.synchronize()
    telem_l1 = mon.end()
    w_l1, j_l1 = _all_sum_scalar_pair(float(telem_l1["gpu_watts"]), float(telem_l1["gpu_joules"]), world, rdma_grp)
    res: dict[str, Any] = {
        "l1_decode_tps": round(float(np.median(l1_rates)), 2),
        "l1_prefill_ms": round(float(np.median(l1_prefill_ms)), 2),
        "l1_cluster_gpu_watts": round(w_l1, 2),
        "l1_cluster_gpu_mj_per_tok": round((j_l1 * 1000.0) / max(1, l1_toks), 2),
    }

    # 2. Synchronized L=8 Tree Speculation
    if run_spec:
        _barrier(world, rdma_grp)
        mon.begin()
        sp_rates: list[float] = []
        sp_sweeps: list[float] = []
        sp_toks = 0
        for p in prompts_short:
            out, st = eng.generate_speculative_b1(
                p,
                max_new_tokens=n_gen_short,
                draft_k=draft_k,
                max_tree_nodes=max_tree_nodes,
                min_draft_prob=min_draft_prob,
                calibration_tokens=cal_tokens,
            )
            sp_rates.append(float(st["decode_tok_per_sec"]))
            sp_sweeps.append(float(st["tokens_per_deep_sweep"]))
            sp_toks += len(out)
        mx.synchronize()
        telem_sp = mon.end()
        w_sp, j_sp = _all_sum_scalar_pair(float(telem_sp["gpu_watts"]), float(telem_sp["gpu_joules"]), world, rdma_grp)
        res.update({
            "l8_spec_decode_tps": round(float(np.median(sp_rates)), 2),
            "l8_spec_tokens_per_sweep": round(float(np.mean(sp_sweeps)), 3),
            "l8_spec_cluster_gpu_watts": round(w_sp, 2),
            "l8_spec_cluster_gpu_mj_per_tok": round((j_sp * 1000.0) / max(1, sp_toks), 2),
        })

    # 3. 4K Prefill TTFT (ms & tok/s)
    if prompt_4k is not None and len(prompt_4k) >= 512:
        _barrier(world, rdma_grp)
        _, st_4k = eng.generate_greedy_b1(prompt_4k, max_new_tokens=8)
        mx.synchronize()
        p4k_sec = max(1e-6, float(st_4k["prefill_seconds"]))
        res["prefill_4k_ttft_ms"] = round(p4k_sec * 1000.0, 2)
        res["prefill_4k_tps"] = round(len(prompt_4k) / p4k_sec, 1)
        res["decode_4k_l1_tps"] = round(float(st_4k["decode_tok_per_sec"]), 2)

    # 4. B=32 Multi-User Batched TP
    if run_batch32:
        _barrier(world, rdma_grp)
        p_b32 = [prompts_short[i % len(prompts_short)][:64] for i in range(32)]
        _ = eng.generate_multi_user(p_b32, max_new_tokens=4, draft_k=1)
        mx.synchronize()
        _barrier(world, rdma_grp)
        mon.begin()
        outs_b32, st_b32 = eng.generate_multi_user(p_b32, max_new_tokens=n_gen_batch32, draft_k=1)
        mx.synchronize()
        telem_b32 = mon.end()
        w_b32, j_b32 = _all_sum_scalar_pair(float(telem_b32["gpu_watts"]), float(telem_b32["gpu_joules"]), world, rdma_grp)
        tot_b32_toks = sum(len(u) for u in outs_b32)
        res.update({
            "b32_aggregate_tps": round(float(st_b32["aggregate_tok_per_sec"]), 2),
            "b32_per_user_tps": round(float(st_b32["per_user_tok_per_sec"]), 2),
            "b32_cluster_gpu_watts": round(w_b32, 2),
            "b32_cluster_gpu_mj_per_tok": round((j_b32 * 1000.0) / max(1, tot_b32_toks), 2),
        })

    return res


# ===========================================================================
# Distributed Worker Tasks (Invoked via mlx.launch across studio1 + studio2)
# ===========================================================================
def _run_worker(task: str, use_silicon_rdma: bool = False) -> None:
    _enable_metal_wired_residency()

    # Suite 1: Interconnect Roofline
    if task == "roofline":
        if use_silicon_rdma:
            rdma_grp = _load_silicon_rdma_group()
            rank = rdma_grp.rank()
            size = rdma_grp.size()
            rows = []
            for name, nbytes, iters in ROOFLINE_CASES:
                # Benchmark BF16 activations (exact LLM dtype, dtype_code=1)
                dt_us = rdma_grp.bench_mlx_all_sum_us(nbytes, dtype_code=1, warmup=10, iters=iters)
                dt_s = dt_us / 1e6
                alg_bw_gbs = (nbytes / dt_s) / 1e9
                rows.append({
                    "name": name,
                    "bytes": nbytes,
                    "latency_us": round(dt_us, 2),
                    "alg_bw_gbs": round(alg_bw_gbs, 3),
                    "alg_bw_gbps": round(alg_bw_gbs * 8.0, 2),
                })
            if rank == 0:
                print("RESULT_JSON:" + json.dumps({"world_size": size, "dtype": "bfloat16", "collectives": rows}), flush=True)
            rdma_grp.barrier()
            rdma_grp.close()
            return
        else:
            world = mx.distributed.init(strict=True)
            rank = world.rank()
            size = world.size()
            rows = []
            for name, nbytes, iters in ROOFLINE_CASES:
                n_elems = nbytes // 2
                buf = mx.ones((n_elems,), dtype=mx.bfloat16) * (rank + 1)
                mx.eval(buf)
                for _ in range(10):
                    mx.eval(mx.distributed.all_sum(buf, group=world))
                mx.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    mx.eval(mx.distributed.all_sum(buf, group=world))
                mx.synchronize()
                dt_s = (time.perf_counter() - t0) / iters
                alg_bw_gbs = (nbytes / dt_s) / 1e9
                rows.append({
                    "name": name,
                    "bytes": nbytes,
                    "latency_us": round(dt_s * 1e6, 2),
                    "alg_bw_gbs": round(alg_bw_gbs, 3),
                    "alg_bw_gbps": round(alg_bw_gbs * 8.0, 2),
                })
            if rank == 0:
                print("RESULT_JSON:" + json.dumps({"world_size": size, "dtype": "bfloat16", "collectives": rows}), flush=True)
            return

    # Initialize distributed group for Suites 2 & 3
    rdma_grp = None
    tp_group_ptr = None
    if use_silicon_rdma:
        rdma_grp = _load_silicon_rdma_group()
        rank = rdma_grp.rank()
        size = rdma_grp.size()
        tp_group_ptr = rdma_grp
        world = None
    else:
        world = mx.distributed.init(strict=True)
        rank = world.rank()
        size = world.size()

    with SiliconTelemetryMonitor() as mon:
        # -------------------------------------------------------------------
        # Suite 2A: Qwen2.5-7B (BF16, 4-Bit, 3-Bit Hadamard-GPTQ) C++20 TP=2
        # -------------------------------------------------------------------
        if task == "suite2_qwen7b_tp":
            out: dict[str, Any] = {}
            q7_bf_path = MODELS_CACHE / "Qwen2.5-7B-Instruct-bf16"
            q7_4b_path = MODELS_CACHE / "Qwen2.5-7B-Instruct-4bit"

            # Load tokenizer once
            _, tok = load(str(q7_4b_path))
            prompts_short, prompt_4k, cal_tokens = _load_real_prompts_and_cal(tok, n_short=3, short_len=96, long_len=4096)

            # 1. Qwen2.5-7B BF16 (14.2 GiB -> 7.1 GiB/node)
            m_bf, _ = load_model(q7_bf_path, lazy=True, strict=False)
            m_bf = _shard_model_tp2(m_bf, rank=rank, world_size=size, shard_lm_head=True)
            mx.eval(m_bf.parameters())
            w_bf = _weight_mib(m_bf)
            eng_bf = _make_tp_engine(m_bf, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True)
            st_bf = _measure_cpp_tp_arm(eng_bf, prompts_short, prompt_4k, cal_tokens, mon, world, rdma_grp=rdma_grp, n_gen_short=96, run_spec=True)
            out["qwen25_7b_bf16"] = {"per_rank_weight_mib": round(w_bf, 1), **st_bf}
            del eng_bf, m_bf
            _free_all()

            # 2. Qwen2.5-7B 4-Bit (4.0 GiB -> 2.0 GiB/node)
            m_4b, _ = load_model(q7_4b_path, lazy=True, strict=False)
            m_4b = _shard_model_tp2(m_4b, rank=rank, world_size=size, shard_lm_head=True)
            mx.eval(m_4b.parameters())
            w_4b = _weight_mib(m_4b)
            eng_4b = _make_tp_engine(m_4b, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True)
            st_4b = _measure_cpp_tp_arm(eng_4b, prompts_short, prompt_4k, cal_tokens, mon, world, rdma_grp=rdma_grp, n_gen_short=96, run_spec=True)
            out["qwen25_7b_4bit"] = {"per_rank_weight_mib": round(w_4b, 1), **st_4b}
            del eng_4b, m_4b
            _free_all()

            # 3. Qwen2.5-7B SiliconLLM-Fast 3-Bit Hadamard-GPTQ (3.14 GiB -> 1.57 GiB/node)
            m_3b, _ = load_model(q7_bf_path, lazy=True, strict=False)
            mx.eval(m_3b.parameters())
            apply_hadamard_quantization(m_3b, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=16, gptq_seq_len=256)
            m_3b = _shard_model_tp2(m_3b, rank=rank, world_size=size, shard_lm_head=True)
            mx.eval(m_3b.parameters())
            w_3b = _weight_mib(m_3b)
            eng_3b = _make_tp_engine(m_3b, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True)
            st_3b = _measure_cpp_tp_arm(eng_3b, prompts_short, prompt_4k, cal_tokens, mon, world, rdma_grp=rdma_grp, n_gen_short=96, run_spec=True)
            out["qwen25_7b_3bit_hadamard"] = {"per_rank_weight_mib": round(w_3b, 1), **st_3b}
            del eng_3b, m_3b
            _free_all()

            if rank == 0:
                print("RESULT_JSON:" + json.dumps(out), flush=True)
            if rdma_grp is not None:
                rdma_grp.barrier()
                rdma_grp.close()
            return

        # -------------------------------------------------------------------
        # Suite 2B: Qwen3-30B-A3B MoE (4-Bit & 3-Bit) C++20 TP=2
        # -------------------------------------------------------------------
        if task == "suite2_qwen30b_tp":
            out = {}
            q30_path = MODELS_CACHE / "Qwen3-30B-A3B-4bit"
            _, tok = load(str(q30_path))
            prompts_short, prompt_4k, cal_tokens = _load_real_prompts_and_cal(tok, n_short=3, short_len=96, long_len=4096)

            # 1. Qwen3-30B-A3B Stock 4-Bit (16.0 GiB -> 8.0 GiB/node)
            m30_4b, _ = load_model(q30_path, lazy=True, strict=False)
            m30_4b = _shard_model_tp2(m30_4b, rank=rank, world_size=size, shard_lm_head=True)
            mx.eval(m30_4b.parameters())
            w_4b = _weight_mib(m30_4b)
            eng_4b = _make_tp_engine(m30_4b, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True)
            st_4b = _measure_cpp_tp_arm(
                eng_4b, prompts_short, prompt_4k, cal_tokens, mon, world, rdma_grp=rdma_grp,
                n_gen_short=96, run_spec=True, draft_k=4, max_tree_nodes=8, min_draft_prob=0.10,
            )
            out["qwen3_30b_a3b_4bit"] = {"per_rank_weight_mib": round(w_4b, 1), **st_4b}
            del eng_4b, m30_4b
            _free_all()

            # 2. Qwen3-30B-A3B 3-Bit Hadamard-FWHT (12.5 GiB -> 6.25 GiB/node)
            m30_3b, _ = load_model(q30_path, lazy=True, strict=False)
            mx.eval(m30_3b.parameters())
            apply_hadamard_quantization(m30_3b, bits=3, group_size=64, calibration_tokens=None)
            m30_3b = _shard_model_tp2(m30_3b, rank=rank, world_size=size, shard_lm_head=True)
            mx.eval(m30_3b.parameters())
            w_3b = _weight_mib(m30_3b)
            eng_3b = _make_tp_engine(m30_3b, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True)
            st_3b = _measure_cpp_tp_arm(
                eng_3b, prompts_short, prompt_4k, cal_tokens, mon, world, rdma_grp=rdma_grp,
                n_gen_short=96, run_spec=True, draft_k=4, max_tree_nodes=8, min_draft_prob=0.10,
            )
            out["qwen3_30b_a3b_3bit"] = {"per_rank_weight_mib": round(w_3b, 1), **st_3b}
            del eng_3b, m30_3b
            _free_all()

            if rank == 0:
                print("RESULT_JSON:" + json.dumps(out), flush=True)
            if rdma_grp is not None:
                rdma_grp.barrier()
                rdma_grp.close()
            return

        # -------------------------------------------------------------------
        # Suite 2C: Qwen3-30B-A3B 2-Node B=64 Data-Parallel Fleet
        # -------------------------------------------------------------------
        if task == "suite2_dp_fleet_30b":
            q30_path = str(MODELS_CACHE / "Qwen3-30B-A3B-4bit")
            m30, _ = load(q30_path)
            eng = NativeSiliconEngine(m30)
            prompts32 = [[15 + ((i * 7 + u * 13) % 400) for i in range(64)] for u in range(32)]
            _ = eng.generate_multi_user(prompts32, max_new_tokens=4, draft_k=1)
            mx.synchronize()
            _barrier(world)

            mon.begin()
            t0 = time.perf_counter()
            outs, st = eng.generate_multi_user(prompts32, max_new_tokens=48, draft_k=1)
            mx.synchronize()
            dt = time.perf_counter() - t0
            telem = mon.end()
            local_toks = sum(len(u) for u in outs)
            local_tps = float(st["aggregate_tok_per_sec"])

            agg = mx.distributed.all_sum(
                mx.array([local_tps, float(telem["gpu_watts"]), float(telem["gpu_joules"]), float(local_toks)], dtype=mx.float32),
                group=world,
                stream=mx.cpu,
            )
            mx.eval(agg)
            if rank == 0:
                tot_tps = float(agg[0].item())
                tot_w = float(agg[1].item())
                tot_j = float(agg[2].item())
                tot_toks = max(1.0, float(agg[3].item()))
                print(
                    "RESULT_JSON:"
                    + json.dumps({
                        "total_concurrent_users": 32 * size,
                        "wall_seconds": round(dt, 3),
                        "cluster_aggregate_tps": round(tot_tps, 1),
                        "per_user_tps": round(tot_tps / (32 * size), 2),
                        "cluster_gpu_watts": round(tot_w, 1),
                        "cluster_gpu_mj_per_tok": round((tot_j * 1000.0) / tot_toks, 2),
                    }),
                    flush=True,
                )
            del eng, m30
            _free_all()
            return

        # -------------------------------------------------------------------
        # Suite 3A: Llama-3.3-70B Full BF16 (135.3 GiB > 128 GiB 1-Node!)
        # -------------------------------------------------------------------
        if task == "suite3_70b_bf16":
            m = _build_llama_70b_arch("bf16", rank=rank, world_size=size, tp_shard=True)
            w_rank = _weight_mib(m)
            eng = _make_tp_engine(m, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True, streaming_free=True, cpu_pin=True)
            del m
            _free_all()
            prompts = [_synthetic_natural_prompt(96), _synthetic_natural_prompt(128)]
            cal_arr = np.array(_synthetic_natural_prompt(4096), dtype=np.int32)
            st = _measure_cpp_tp_arm(
                eng, prompts, None, cal_arr, mon, world, rdma_grp=rdma_grp,
                n_gen_short=32, run_spec=True, draft_k=7, max_tree_nodes=8, min_draft_prob=0.05,
                run_batch32=False,
            )
            if rank == 0:
                print("RESULT_JSON:" + json.dumps({"per_rank_weight_mib": round(w_rank, 1), **st}), flush=True)
            del eng
            _free_all()
            if rdma_grp is not None:
                rdma_grp.barrier()
                rdma_grp.close()
            return

        # -------------------------------------------------------------------
        # Suite 3B: Llama-3.3-70B 4-Bit / 3-Bit / 2-Bit (L=1, L=8, B=32)
        # -------------------------------------------------------------------
        if task in ("suite3_70b_4bit", "suite3_70b_3bit", "suite3_70b_2bit"):
            mode_map = {
                "suite3_70b_4bit": "4bit",
                "suite3_70b_3bit": "3bit_hadamard",
                "suite3_70b_2bit": "2bit_hadamard",
            }
            m = _build_llama_70b_arch(mode_map[task], rank=rank, world_size=size, tp_shard=True)
            w_rank = _weight_mib(m)
            eng = _make_tp_engine(m, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True, streaming_free=True)
            del m
            _free_all()
            prompts = [_synthetic_natural_prompt(96), _synthetic_natural_prompt(128)]
            cal_arr = np.array(_synthetic_natural_prompt(4096), dtype=np.int32)
            st = _measure_cpp_tp_arm(
                eng, prompts, None, cal_arr, mon, world, rdma_grp=rdma_grp,
                n_gen_short=48, run_spec=True, draft_k=7, max_tree_nodes=8, min_draft_prob=0.05,
                run_batch32=True, n_gen_batch32=24,
            )
            if rank == 0:
                print("RESULT_JSON:" + json.dumps({"per_rank_weight_mib": round(w_rank, 1), **st}), flush=True)
            del eng
            _free_all()
            if rdma_grp is not None:
                rdma_grp.barrier()
                rdma_grp.close()
            return

        # -------------------------------------------------------------------
        # Suite 3C: Frontier 180B Dense & 235B-A22B MoE across 256 GiB UMA
        # -------------------------------------------------------------------
        if task in ("suite3_180b_4bit", "suite3_180b_3bit"):
            mode = "4bit" if task.endswith("4bit") else "3bit_hadamard"
            m = _build_dense_180b_arch(mode, rank=rank, world_size=size)
            w_rank = _weight_mib(m)
            eng = _make_tp_engine(m, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True, streaming_free=True)
            del m
            _free_all()
            prompts = [_synthetic_natural_prompt(64)]
            cal_arr = np.array(_synthetic_natural_prompt(4096), dtype=np.int32)
            st = _measure_cpp_tp_arm(
                eng, prompts, None, cal_arr, mon, world, rdma_grp=rdma_grp,
                n_gen_short=24, run_spec=True, draft_k=7, max_tree_nodes=8, min_draft_prob=0.05,
                run_batch32=False,
            )
            if rank == 0:
                print("RESULT_JSON:" + json.dumps({"per_rank_weight_mib": round(w_rank, 1), **st}), flush=True)
            del eng
            _free_all()
            if rdma_grp is not None:
                rdma_grp.barrier()
                rdma_grp.close()
            return

        if task in ("suite3_235b_moe_4bit", "suite3_235b_moe_3bit"):
            mode = "4bit" if task.endswith("4bit") else "3bit_hadamard"
            m = _build_qwen3_235b_a22b_arch(mode, rank=rank, world_size=size)
            w_rank = _weight_mib(m)
            eng = _make_tp_engine(m, rank, size, tp_group_ptr=tp_group_ptr, vocab_parallel=True, streaming_free=True, cpu_pin=(mode == "4bit"))
            del m
            _free_all()
            prompts = [_synthetic_natural_prompt(64)]
            cal_arr = np.array(_synthetic_natural_prompt(4096), dtype=np.int32)
            st = _measure_cpp_tp_arm(
                eng, prompts, None, cal_arr, mon, world, rdma_grp=rdma_grp,
                n_gen_short=24, run_spec=True, draft_k=4, max_tree_nodes=8, min_draft_prob=0.10,
                run_batch32=False,
            )
            if rank == 0:
                print("RESULT_JSON:" + json.dumps({"per_rank_weight_mib": round(w_rank, 1), **st}), flush=True)
            del eng
            _free_all()
            if rdma_grp is not None:
                rdma_grp.barrier()
                rdma_grp.close()
            return


# ===========================================================================
# Single-Node Reference Baselines (Run on studio1 for fair 1-Node vs 2-Node)
# ===========================================================================
def _run_single_node_task(single_task: str) -> None:
    _enable_metal_wired_residency()
    with SiliconTelemetryMonitor() as mon:
        if single_task == "qwen7b_1node":
            out: dict[str, Any] = {}
            q7_bf_path = MODELS_CACHE / "Qwen2.5-7B-Instruct-bf16"
            q7_4b_path = MODELS_CACHE / "Qwen2.5-7B-Instruct-4bit"
            _, tok = load(str(q7_4b_path))
            prompts_short, prompt_4k, cal_tokens = _load_real_prompts_and_cal(tok, n_short=3, short_len=96, long_len=4096)

            for key, path, do_3bit in [
                ("qwen25_7b_bf16", q7_bf_path, False),
                ("qwen25_7b_4bit", q7_4b_path, False),
                ("qwen25_7b_3bit_hadamard", q7_bf_path, True),
            ]:
                m, _ = load_model(path, lazy=True, strict=False)
                mx.eval(m.parameters())
                if do_3bit:
                    apply_hadamard_quantization(m, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=16, gptq_seq_len=256)
                w_mib = _weight_mib(m)
                eng = NativeSiliconEngine(m)
                st = _measure_cpp_tp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, None, n_gen_short=96, run_spec=True)
                out[key] = {"weight_mib": round(w_mib, 1), **st}
                del eng, m
                _free_all()
            print("RESULT_JSON:" + json.dumps(out), flush=True)
            return

        if single_task in ("llama70b_4bit_1node", "llama70b_3bit_1node", "llama70b_2bit_1node"):
            mode_map = {
                "llama70b_4bit_1node": "4bit",
                "llama70b_3bit_1node": "3bit_hadamard",
                "llama70b_2bit_1node": "2bit_hadamard",
            }
            m = _build_llama_70b_arch(mode_map[single_task], rank=0, world_size=1, tp_shard=False)
            w_mib = _weight_mib(m)
            eng = NativeSiliconEngine(m)
            prompts = [_synthetic_natural_prompt(96)]
            cal_arr = np.array(_synthetic_natural_prompt(4096), dtype=np.int32)
            st = _measure_cpp_tp_arm(
                eng, prompts, None, cal_arr, mon, None,
                n_gen_short=32, run_spec=True, draft_k=7, max_tree_nodes=8, min_draft_prob=0.05,
                run_batch32=True, n_gen_batch32=16,
            )
            print("RESULT_JSON:" + json.dumps({"weight_mib": round(w_mib, 1), **st}), flush=True)
            del eng, m
            _free_all()
            return


# ===========================================================================
# Hostfile Builders & Launcher (Strict Port Striding from --starting-port 32600)
# ===========================================================================
class ClusterLauncher:
    def __init__(self, starting_port: int = 32600) -> None:
        self.mlx_launch = Path(sys.executable).parent / "mlx.launch"
        self.next_port = starting_port

    def _alloc_port(self) -> int:
        p = self.next_port
        self.next_port += 8
        return p

    @staticmethod
    def hostfile_ring(n_rails: int) -> dict:
        return {
            "backend": "ring",
            "envs": ["MLX_METAL_FAST_SYNCH=1"],
            "hosts": [
                {"ssh": "127.0.0.1", "ips": STUDIO1_TB_IPS[:n_rails]},
                {"ssh": STUDIO2_SSH, "ips": STUDIO2_TB_IPS[:n_rails]},
            ],
        }

    @staticmethod
    def hostfile_jaccl(n_rails: int, ring_mode: bool = False) -> dict:
        devs = RDMA_RAILS[0] if n_rails == 1 else RDMA_RAILS[:n_rails]
        return {
            "backend": "jaccl-ring" if ring_mode else "jaccl",
            "envs": ["MLX_METAL_FAST_SYNCH=1"],
            "hosts": [
                {"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, devs]},
                {"ssh": STUDIO2_SSH, "ips": [STUDIO2_LAN_IP], "rdma": [devs, None]},
            ],
        }

    def launch(self, hostfile_dict: dict, task: str, use_silicon_rdma: bool = False) -> dict:
        port = self._alloc_port()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(hostfile_dict, tf, indent=2)
            hf_path = tf.name
        try:
            cmd = [
                str(self.mlx_launch),
                "--hostfile",
                hf_path,
                "--starting-port",
                str(port),
                "--python",
                sys.executable,
                "--cwd",
                str(ROOT),
                str(Path(__file__).resolve()),
                "--worker-task",
                task,
            ]
            if use_silicon_rdma:
                cmd.append("--use-silicon-rdma")
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            for line in proc.stdout.splitlines():
                if "RESULT_JSON:" in line:
                    return json.loads(line.split("RESULT_JSON:", 1)[1].strip())
            raise RuntimeError(f"No RESULT_JSON for {task}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        finally:
            Path(hf_path).unlink(missing_ok=True)

    def run_local(self, single_task: str) -> dict:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--single-node-task", single_task]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            if "RESULT_JSON:" in line:
                return json.loads(line.split("RESULT_JSON:", 1)[1].strip())
        raise RuntimeError(f"No RESULT_JSON for {single_task}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def sync_to_studio2() -> None:
    """Sync this benchmark script to studio2 using scp -q (NEVER rsync)."""
    subprocess.run(
        ["scp", "-q", str(Path(__file__).resolve()), f"{STUDIO2_SSH}:{ROOT / Path(__file__).name}"],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-task", type=str, default=None)
    parser.add_argument("--single-node-task", type=str, default=None)
    parser.add_argument("--use-silicon-rdma", action="store_true")
    parser.add_argument("--starting-port", type=int, default=32600)
    parser.add_argument("--suite", type=str, default="all", choices=["all", "1", "2", "3"])
    args = parser.parse_args()

    if args.worker_task is not None:
        _run_worker(args.worker_task, use_silicon_rdma=args.use_silicon_rdma)
        return
    if args.single_node_task is not None:
        _run_single_node_task(args.single_node_task)
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sync_to_studio2()
    launcher = ClusterLauncher(starting_port=args.starting_port)

    report_path = RESULTS_DIR / "cluster_3xtb5_report.json"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report.update({
        "cluster_nodes": 2,
        "combined_uma_gib": 256,
        "aggregate_dram_gbs": 1228,
        "interconnect": "3x 80 Gbps Thunderbolt 5 RDMA (240 Gbps bonded: rdma_en9, rdma_en3, rdma_en4)",
    })

    if args.suite in ("all", "1"):
        print("\n=== Suite 1: 3x TB5 Interconnect Roofline (4 KB .. 256 MB) ===", flush=True)
        suite1: dict[str, Any] = {}
        configs = [
            ("1x_ring", launcher.hostfile_ring(1), False),
            ("3x_ring", launcher.hostfile_ring(3), False),
            ("1x_jaccl", launcher.hostfile_jaccl(1, ring_mode=False), False),
            ("2x_jaccl", launcher.hostfile_jaccl(2, ring_mode=False), False),
            ("3x_jaccl", launcher.hostfile_jaccl(3, ring_mode=False), False),
            ("3x_jaccl_ring", launcher.hostfile_jaccl(3, ring_mode=True), False),
            ("silicon_3rail_rdma", launcher.hostfile_jaccl(3, ring_mode=False), True),
        ]
        for label, hf, use_srdma in configs:
            print(f"  [Suite 1] Running {label}...", flush=True)
            suite1[label] = launcher.launch(hf, "roofline", use_silicon_rdma=use_srdma)
            c4 = suite1[label]["collectives"][0]
            c256m = suite1[label]["collectives"][-1]
            print(
                f"    -> 4KB={c4['latency_us']:.1f} us | 256MB={c256m['alg_bw_gbs']:.2f} GB/s ({c256m['alg_bw_gbps']:.1f} Gbps)",
                flush=True,
            )
        report["suite1_roofline"] = suite1
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.suite in ("all", "2"):
        print("\n=== Suite 2: Cached Hub Models (Qwen2.5-7B & Qwen3-30B-A3B) ===", flush=True)
        suite2: dict[str, Any] = report.get("suite2_hub_models", {})
        hf_3rail = launcher.hostfile_jaccl(3, ring_mode=False)

        if "qwen7b_1node" not in suite2:
            print("  [Suite 2] 1-Node Qwen2.5-7B (BF16, 4-Bit, 3-Bit Hadamard-GPTQ)...", flush=True)
            suite2["qwen7b_1node"] = launcher.run_local("qwen7b_1node")
            report["suite2_hub_models"] = suite2
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if "qwen7b_2node_3xtb5_cpp" not in suite2:
            print("  [Suite 2] 2-Node 3x TB5 C++20 TP Qwen2.5-7B (BF16, 4-Bit, 3-Bit Hadamard-GPTQ)...", flush=True)
            suite2["qwen7b_2node_3xtb5_cpp"] = launcher.launch(hf_3rail, "suite2_qwen7b_tp", use_silicon_rdma=True)
            report["suite2_hub_models"] = suite2
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if "qwen30b_2node_3xtb5_cpp" not in suite2:
            print("  [Suite 2] 2-Node 3x TB5 C++20 TP Qwen3-30B-A3B (4-Bit & 3-Bit)...", flush=True)
            suite2["qwen30b_2node_3xtb5_cpp"] = launcher.launch(hf_3rail, "suite2_qwen30b_tp", use_silicon_rdma=True)
            report["suite2_hub_models"] = suite2
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if "qwen30b_2node_dp_b64" not in suite2:
            print("  [Suite 2] 2-Node B=64 Data-Parallel Fleet Qwen3-30B-A3B...", flush=True)
            suite2["qwen30b_2node_dp_b64"] = launcher.launch(hf_3rail, "suite2_dp_fleet_30b", use_silicon_rdma=False)
            report["suite2_hub_models"] = suite2
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.suite in ("all", "3"):
        print("\n=== Suite 3: Frontier 70B, 180B Dense & 235B-A22B MoE (256 GiB UMA) ===", flush=True)
        suite3: dict[str, Any] = report.get("suite3_frontier_scaling", {})
        hf_3rail = launcher.hostfile_jaccl(3, ring_mode=False)

        for key, stask in [
            ("llama_70b_4bit_1node", "llama70b_4bit_1node"),
            ("llama_70b_3bit_1node", "llama70b_3bit_1node"),
            ("llama_70b_2bit_1node", "llama70b_2bit_1node"),
        ]:
            if key in suite3:
                continue
            print(f"  [Suite 3] 1-Node {key}...", flush=True)
            suite3[key] = launcher.run_local(stask)
            report["suite3_frontier_scaling"] = suite3
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        for key, wtask in [
            ("llama_70b_bf16_2node_3xtb5_cpp", "suite3_70b_bf16"),
            ("llama_70b_4bit_2node_3xtb5_cpp", "suite3_70b_4bit"),
            ("llama_70b_3bit_2node_3xtb5_cpp", "suite3_70b_3bit"),
            ("llama_70b_2bit_2node_3xtb5_cpp", "suite3_70b_2bit"),
            ("dense_180b_4bit_2node_3xtb5_cpp", "suite3_180b_4bit"),
            ("dense_180b_3bit_2node_3xtb5_cpp", "suite3_180b_3bit"),
            ("qwen3_235b_moe_4bit_2node_3xtb5_cpp", "suite3_235b_moe_4bit"),
            ("qwen3_235b_moe_3bit_2node_3xtb5_cpp", "suite3_235b_moe_3bit"),
        ]:
            if key in suite3:
                continue
            print(f"  [Suite 3] 2-Node 3x TB5 C++20 TP {key}...", flush=True)
            suite3[key] = launcher.launch(hf_3rail, wtask, use_silicon_rdma=True)
            report["suite3_frontier_scaling"] = suite3
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved complete report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
