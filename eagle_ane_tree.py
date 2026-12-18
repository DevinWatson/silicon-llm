"""Async 16-Core ANE EAGLE-3 Tree Drafter & Speculative Tree Verification (M=24..64) Benchmark.

Track 1 of the Apple M5 Max 100% Silicon Utilization Push:
  1. `ANEAsyncEagleRuntime`: ctypes wrapper around `native/libane_eagle.dylib` supporting
     synchronous S=1 (`ane_eagle_step_fp16`), batched S>1 tree-level (`ane_eagle_step_batch_fp16`),
     and non-blocking GCD-thread async (`ane_eagle_submit_async` / `ane_eagle_wait_async`)
     execution directly on `<MLNeuralEngineComputeDevice>`.
  2. `EagleANETreeHead`: upgraded 2-residual-block bias-free FP16-safe ANE-native EAGLE-3 head
     trained on a multi-domain corpus (English prose + Python + JSON + SQL + real target rollouts)
     with 2-step unrolled hidden-state alignment + top-k KL / cross-entropy logit distillation,
     compiled via `coremlcompiler` to both `S=1` and batched `S=4` `.mlmodelc` bundles.
  3. Live **Async 16-Core ANE + Metal 4 GPU Overlap** tree decoding (`decode_ane_tree_overlap`)
     backed by `TreeVerifySession` (exact tree-causal mask + greedy walk + KV compaction) with
     100% bit-exact lossless parity against `L=1` target decode.
  4. Live **2-Node 3x TB5 TP=2 Speculative Tree Verification** (`M=24..48`) on
     `Llama-3.3-70B-Instruct-4bit` + `Llama-3.2-1B-Instruct-4bit` comparing `L=1`, linear `K=14`,
     and branched tree `M=24, 32, 48` on held-out prose and all 4 Enterprise tasks.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_3xtb5_hillclimb import (
    MODELS_CACHE,
    RDMA_RAILS,
    RESULTS_DIR,
    STUDIO1_LAN_IP,
    STUDIO2_LAN_IP,
    STUDIO2_SSH,
    _StreamingTPEngine,
    _enable_metal_wired_residency,
    _free_all,
    _load_silicon_rdma_group,
    _shard_model_tp2,
    _weight_mib,
)
from cpp_engine import NativeSiliconEngine, TreeVerifySession
from enterprise_eval import ENTERPRISE_TASKS
from profile_silicon_llm import SiliconTelemetryMonitor


def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _f_varint(field: int, val: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(val)


def _f_bytes(field: int, data: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(data)) + data


def _f_str(field: int, s: str) -> bytes:
    return _f_bytes(field, s.encode("utf-8"))


def _f_packed_varint(field: int, vals: list[int]) -> bytes:
    return _f_bytes(field, b"".join(_varint(v) for v in vals))

DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"
COREMLCOMPILER = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"
CLUSTER_NAX_TFLOPS = 121.84
NODE_NAX_TFLOPS = 60.92
LLAMA70B_ACTIVE_PARAMS = 70.55e9


def _unit_rms_mx(x: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)).astype(mx.float16)


def _unit_rms_np(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)
    return (xf / rms).astype(np.float16)


class ANEAsyncEagleRuntime:
    """ctypes wrapper around `native/libane_eagle.dylib` with sync S=1, batched S>1, and async GCD APIs."""

    def __init__(self, mlmodelc_path: str | Path, compute_units: int = 1) -> None:
        lib_path = ROOT / "native" / "libane_eagle.dylib"
        if not lib_path.exists():
            raise FileNotFoundError(f"Missing {lib_path}")
        self._lib = ct.CDLL(str(lib_path))
        self._lib.ane_eagle_load.argtypes = [ct.c_char_p, ct.c_int]
        self._lib.ane_eagle_load.restype = ct.c_void_p
        self._lib.ane_eagle_free.argtypes = [ct.c_void_p]
        self._lib.ane_eagle_free.restype = None

        self._lib.ane_eagle_step_fp16.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
        ]
        self._lib.ane_eagle_step_fp16.restype = ct.c_int

        self._lib.ane_eagle_step_batch_fp16.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
        ]
        self._lib.ane_eagle_step_batch_fp16.restype = ct.c_int

        self._lib.ane_eagle_submit_async.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
        ]
        self._lib.ane_eagle_submit_async.restype = ct.c_int

        self._lib.ane_eagle_poll_async.argtypes = [ct.c_void_p]
        self._lib.ane_eagle_poll_async.restype = ct.c_int

        self._lib.ane_eagle_wait_async.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ]
        self._lib.ane_eagle_wait_async.restype = ct.c_int

        self._lib.ane_eagle_total_ane_ms.argtypes = [ct.c_void_p, ct.POINTER(ct.c_longlong)]
        self._lib.ane_eagle_total_ane_ms.restype = ct.c_double

        self._handle = self._lib.ane_eagle_load(str(mlmodelc_path).encode("utf-8"), int(compute_units))
        if not self._handle:
            raise RuntimeError(f"Failed to load ANE model {mlmodelc_path}")
        self._async_y: np.ndarray | None = None
        self.total_wait_ms = 0.0
        self.total_async_ane_ms = 0.0
        self.n_async_calls = 0

    def step_batch(self, x_fp16: np.ndarray, c_out: int) -> np.ndarray:
        """Synchronous ANE execution for S>=1 candidates in channel-major [C_in, S] FP16 layout."""
        x_c = np.ascontiguousarray(x_fp16, dtype=np.float16)
        c_in, s_in = int(x_c.shape[0]), int(x_c.shape[1])
        out = np.empty((c_out, s_in), dtype=np.float16)
        rc = self._lib.ane_eagle_step_batch_fp16(
            self._handle,
            x_c.ctypes.data_as(ct.c_void_p), c_in, s_in,
            out.ctypes.data_as(ct.c_void_p), c_out,
            None, 0,
        )
        if rc != 0:
            raise RuntimeError(f"ane_eagle_step_batch_fp16 failed: rc={rc}")
        return out

    def predict(self, x_fp16: np.ndarray, c_out: int) -> np.ndarray:
        return self.step_batch(x_fp16, c_out)

    def submit_async(self, x_fp16: np.ndarray, c_out: int) -> None:
        """Non-blocking ANE dispatch on dedicated QOS_CLASS_USER_INTERACTIVE GCD queue."""
        x_c = np.ascontiguousarray(x_fp16, dtype=np.float16)
        c_in, s_in = int(x_c.shape[0]), int(x_c.shape[1])
        out = np.empty((c_out, s_in), dtype=np.float16)
        self._async_y = out
        rc = self._lib.ane_eagle_submit_async(
            self._handle,
            x_c.ctypes.data_as(ct.c_void_p), c_in, s_in,
            out.ctypes.data_as(ct.c_void_p), c_out,
            None, 0,
        )
        if rc != 0:
            self._async_y = None
            raise RuntimeError(f"ane_eagle_submit_async failed: rc={rc}")

    def poll_async(self) -> int:
        return int(self._lib.ane_eagle_poll_async(self._handle))

    def wait_async(self) -> tuple[np.ndarray, float, float]:
        """Wait for the in-flight ANE job; returns (output_fp16, ane_ms, wait_ms)."""
        ane_ms = ct.c_double(0.0)
        wait_ms = ct.c_double(0.0)
        rc = self._lib.ane_eagle_wait_async(self._handle, ct.byref(ane_ms), ct.byref(wait_ms))
        out = self._async_y
        self._async_y = None
        if rc != 0 or out is None:
            raise RuntimeError(f"ane_eagle_wait_async failed: rc={rc}")
        self.total_async_ane_ms += float(ane_ms.value)
        self.total_wait_ms += float(wait_ms.value)
        self.n_async_calls += 1
        return out, float(ane_ms.value), float(wait_ms.value)

    def total_ane_stats(self) -> tuple[float, int]:
        cnt = ct.c_longlong(0)
        ms = float(self._lib.ane_eagle_total_ane_ms(self._handle, ct.byref(cnt)))
        return ms, int(cnt.value)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ane_eagle_free(self._handle)
            self._handle = None
            self._async_y = None

    def __del__(self) -> None:
        self.close()


class EagleANETreeHead(nn.Module):
    """2-residual-block bias-free FP16-safe ANE-native EAGLE-3 head.

    Maps `[rms(h_t); rms(emb(y_t))]` (`2*H`) -> `D` -> `+ReLU(fc2)` -> `+ReLU(fc2b)` -> `H`.
    Compiles 100% natively to Core ML 1x1 Convolutions + ReLU + Residual Add on 16-Core ANE
    for both `S=1` (root step) and `S>1` (batched tree-level candidates in ONE ANE dispatch).
    """

    def __init__(self, hidden_size: int, bottleneck: int = 1536) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.fc1 = nn.Linear(2 * self.hidden_size, self.bottleneck, bias=False)
        self.fc2 = nn.Linear(self.bottleneck, self.bottleneck, bias=False)
        self.fc2b = nn.Linear(self.bottleneck, self.bottleneck, bias=False)
        self.fc3 = nn.Linear(self.bottleneck, self.hidden_size, bias=False)

    def forward_normed(self, x_cat: mx.array) -> mx.array:
        z1 = nn.relu(self.fc1(x_cat))
        z2 = z1 + nn.relu(self.fc2(z1))
        z3 = z2 + nn.relu(self.fc2b(z2))
        return self.fc3(z3)

    def __call__(self, h_prev: mx.array, tok_emb: mx.array) -> mx.array:
        x_cat = mx.concatenate([_unit_rms_mx(h_prev), _unit_rms_mx(tok_emb)], axis=-1).astype(self.fc1.weight.dtype)
        return self.forward_normed(x_cat)


def export_eagle_tree_head_to_ane(head: EagleANETreeHead, out_dir: Path, seq_len: int = 1) -> Path:
    """Compile `EagleANETreeHead` weights into native Core ML `.mlmodelc` for `[2*H, 1, seq_len]` FP16."""
    H = head.hidden_size
    w1 = np.array(head.fc1.weight.astype(mx.float16), copy=True)
    w2 = np.array(head.fc2.weight.astype(mx.float16), copy=True)
    w2b = np.array(head.fc2b.weight.astype(mx.float16), copy=True)
    w3 = np.array(head.fc3.weight.astype(mx.float16), copy=True)

    def _conv1x1(name: str, inp: str, outp: str, w: np.ndarray) -> bytes:
        c_out, c_in = int(w.shape[0]), int(w.shape[1])
        conv = (
            _f_varint(1, c_out)
            + _f_varint(2, c_in)
            + _f_varint(10, 1)
            + _f_packed_varint(20, [1, 1])
            + _f_packed_varint(30, [1, 1])
            + _f_packed_varint(40, [1, 1])
            + _f_bytes(50, b"")
            + _f_varint(70, 0)
            + _f_varint(71, 0)
            + _f_bytes(90, _f_bytes(2, w.tobytes()))
        )
        return _f_str(1, name) + _f_str(2, inp) + _f_str(3, outp) + _f_bytes(100, conv)

    def _relu(name: str, inp: str, outp: str) -> bytes:
        return _f_str(1, name) + _f_str(2, inp) + _f_str(3, outp) + _f_bytes(130, _f_bytes(10, b""))

    def _add(name: str, inp1: str, inp2: str, outp: str) -> bytes:
        return _f_str(1, name) + _f_str(2, inp1) + _f_str(2, inp2) + _f_str(3, outp) + _f_bytes(230, b"")

    in_type = _f_bytes(5, _f_packed_varint(1, [2 * H, 1, seq_len]) + _f_varint(2, 65552))
    out_type = _f_bytes(5, _f_packed_varint(1, [H, 1, seq_len]) + _f_varint(2, 65552))
    model_desc = _f_bytes(1, _f_str(1, "x") + _f_bytes(3, in_type)) + _f_bytes(10, _f_str(1, "y") + _f_bytes(3, out_type))

    layers = b"".join([
        _f_bytes(1, _conv1x1("fc1", "x", "z1_pre", w1)),
        _f_bytes(1, _relu("relu1", "z1_pre", "z1")),
        _f_bytes(1, _conv1x1("fc2", "z1", "z2_pre", w2)),
        _f_bytes(1, _relu("relu2", "z2_pre", "z2_act")),
        _f_bytes(1, _add("res1", "z1", "z2_act", "z2")),
        _f_bytes(1, _conv1x1("fc2b", "z2", "z3_pre", w2b)),
        _f_bytes(1, _relu("relu2b", "z3_pre", "z3_act")),
        _f_bytes(1, _add("res2", "z2", "z3_act", "z3")),
        _f_bytes(1, _conv1x1("fc3", "z3", "y", w3)),
    ])
    nn_msg = layers + _f_varint(10, 1)
    model_msg = _f_varint(1, 7) + _f_bytes(2, model_desc) + _f_bytes(500, nn_msg)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eagle_ane_tree_s{seq_len}"
    mlmodel_path = out_dir / f"{stem}.mlmodel"
    mlmodel_path.write_bytes(model_msg)
    subprocess.run([COREMLCOMPILER, "compile", str(mlmodel_path), str(out_dir)], check=True, capture_output=True)
    return out_dir / f"{stem}.mlmodelc"


def _extract_target_hidden(model: nn.Module, tokens: mx.array, cache: Any = None) -> tuple[mx.array, mx.array]:
    h = model.model(tokens, cache=cache)
    logits = model.model.embed_tokens.as_linear(h) if getattr(model.args, "tie_word_embeddings", False) else model.lm_head(h)
    return h, logits


def _get_embeddings(model: nn.Module, tokens: mx.array) -> mx.array:
    return model.model.embed_tokens(tokens)


def _apply_lm_head(model: nn.Module, h: mx.array) -> mx.array:
    return model.model.embed_tokens.as_linear(h) if getattr(model.args, "tie_word_embeddings", False) else model.lm_head(h)


def _build_multidomain_corpus() -> str:
    """Strictly disjoint multi-domain training corpus: English prose + Python + JSON + SQL."""
    parts: list[str] = []
    books = DATA_DIR / "books.train"
    if books.exists():
        parts.append(books.read_text(encoding="utf-8", errors="ignore")[:320_000])

    py_block = (
        "def merge_sort(items):\n"
        "    if len(items) <= 1:\n"
        "        return items\n"
        "    mid = len(items) // 2\n"
        "    left = merge_sort(items[:mid])\n"
        "    right = merge_sort(items[mid:])\n"
        "    out, i, j = [], 0, 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] <= right[j]:\n"
        "            out.append(left[i]); i += 1\n"
        "        else:\n"
        "            out.append(right[j]); j += 1\n"
        "    return out + left[i:] + right[j:]\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.data = {}\n"
        "    def get(self, key: str):\n"
        "        if key not in self.data:\n"
        "            return None\n"
        "        val = self.data.pop(key)\n"
        "        self.data[key] = val\n"
        "        return val\n"
        "    def put(self, key: str, value) -> None:\n"
        "        if key in self.data:\n"
        "            self.data.pop(key)\n"
        "        elif len(self.data) >= self.capacity:\n"
        "            self.data.pop(next(iter(self.data)))\n"
        "        self.data[key] = value\n\n"
    )
    json_block = (
        '{"service": "telemetry-ingest", "region": "us-west-2", "status": "healthy", '
        '"nodes": [{"id": "n01", "cpu_pct": 42.5, "mem_gib": 68.2, "ok": true}, '
        '{"id": "n02", "cpu_pct": 51.1, "mem_gib": 74.0, "ok": true}], '
        '"summary": {"total_rps": 14820, "p99_ms": 11.4, "errors": 0}}\n'
        '{"order_id": "ORD-98412", "customer": {"tier": "enterprise", "active": true}, '
        '"items": [{"sku": "A100", "qty": 4, "unit_usd": 125.0}, {"sku": "B204", "qty": 2, "unit_usd": 89.5}], '
        '"currency": "USD", "settled": true}\n'
    )
    sql_block = (
        "WITH daily_totals AS (\n"
        "    SELECT account_id, DATE(created_at) AS day, COUNT(*) AS tx_cnt, SUM(amount_cents) AS gross_cents\n"
        "    FROM ledger_entries\n"
        "    WHERE status = 'posted' AND created_at >= CURRENT_DATE - INTERVAL '30 days'\n"
        "    GROUP BY account_id, DATE(created_at)\n"
        ")\n"
        "SELECT a.region, COUNT(DISTINCT d.account_id) AS active_accounts, SUM(d.gross_cents) / 100.0 AS gross_usd\n"
        "FROM daily_totals d\n"
        "JOIN accounts a ON a.id = d.account_id\n"
        "GROUP BY a.region\n"
        "ORDER BY gross_usd DESC\n"
        "LIMIT 20;\n\n"
    )
    parts.append((py_block + json_block + sql_block) * 32)
    return "\n".join(parts)


def _generate_teacher_rollouts(
    engine: NativeSiliconEngine,
    tokenizer: Any,
    n_rollouts: int = 8,
    max_new: int = 96,
) -> list[list[int]]:
    """Collect real on-policy greedy rollouts from the target model across 4 domains."""
    seeds = [
        "Explain how virtual memory page tables translate virtual addresses to physical frames:",
        "Write a concise Python function to compute the shortest path in a weighted graph using Dijkstra's algorithm:\n```python\n",
        'Return a JSON object describing a distributed cluster inventory with fields "cluster", "nodes", and "status":\n{',
        "Write a PostgreSQL query using a window function to rank monthly product sales by category:\nSELECT",
        "Summarize the differences between optimistic concurrency control and two-phase locking in databases:",
        "Implement a thread-safe bounded ring buffer in Python with push and pop methods:\n```python\n",
        '{"api_version": "2.1", "endpoint": "/v2/metrics", "payload": {',
        "SELECT customer_id, department, AVG(latency_ms) OVER (PARTITION BY department ORDER BY ts) AS rolling_avg FROM",
    ][:n_rollouts]
    rollouts: list[list[int]] = []
    for s in seeds:
        p = tokenizer.encode(s)
        gen, _ = engine.generate_greedy_b1(p, max_new_tokens=max_new)
        rollouts.append(p + gen)
    return rollouts


def train_eagle_ane_tree_head(
    model: nn.Module,
    engine: NativeSiliconEngine,
    tokenizer: Any,
    model_name: str,
    *,
    bottleneck: int = 1536,
    n_corpus_seqs: int = 112,
    seq_len: int = 192,
    n_rollouts: int = 8,
    steps: int = 900,
    top_k_kl: int = 16,
) -> tuple[EagleANETreeHead, dict[str, Any]]:
    """Train 2-step unrolled EAGLE-3 head with top-k KL + CE + hidden alignment on multi-domain + rollout data."""
    H = int(model.args.hidden_size)
    t_ext0 = time.perf_counter()

    corpus_ids = np.array(tokenizer.encode(_build_multidomain_corpus()), dtype=np.int32)
    rollout_seqs = _generate_teacher_rollouts(engine, tokenizer, n_rollouts=n_rollouts, max_new=96)

    # Collect consecutive triples (h_t, emb_{t+1}, h_{t+1}, emb_{t+2}, h_{t+2}, topk_idx, topk_prob, y1, y2)
    hp_l, e1_l, h1_l, e2_l, h2_l, y1_l, y2_l, tki_l, tkp_l = [], [], [], [], [], [], [], [], []

    def _harvest(seq_arr: np.ndarray) -> None:
        if len(seq_arr) < 8:
            return
        seg = mx.array(seq_arr[None, :], dtype=mx.int32)
        h_all, logits_all = _extract_target_hidden(model, seg[:, :-1])
        # Positions 0..T-3 predict t+1 and t+2
        T = int(h_all.shape[1]) - 2
        if T <= 0:
            return
        h_p = h_all[0, :T, :].astype(mx.float16)
        e_1 = _get_embeddings(model, seg[:, 1 : T + 1])[0].astype(mx.float16)
        h_1 = h_all[0, 1 : T + 1, :].astype(mx.float16)
        e_2 = _get_embeddings(model, seg[:, 2 : T + 2])[0].astype(mx.float16)
        h_2 = h_all[0, 2 : T + 2, :].astype(mx.float16)

        l1 = logits_all[0, 1 : T + 1, :].astype(mx.float32)
        y_1 = mx.argmax(l1, axis=-1).astype(mx.int32)
        y_2 = mx.argmax(logits_all[0, 2 : T + 2, :], axis=-1).astype(mx.int32)

        # Top-K teacher distribution for KL distillation
        part = mx.argpartition(-l1, kth=top_k_kl - 1, axis=-1)[:, :top_k_kl]
        vals = mx.take_along_axis(l1, part, axis=-1)
        probs = mx.softmax(vals, axis=-1).astype(mx.float16)
        tk_i = part.astype(mx.int32)

        mx.eval(h_p, e_1, h_1, e_2, h_2, y_1, y_2, tk_i, probs)
        hp_l.append(h_p); e1_l.append(e_1); h1_l.append(h_1)
        e2_l.append(e_2); h2_l.append(h_2); y1_l.append(y_1); y2_l.append(y_2)
        tki_l.append(tk_i); tkp_l.append(probs)

    stride = max(seq_len + 4, (len(corpus_ids) - seq_len - 4) // max(1, n_corpus_seqs))
    for i in range(n_corpus_seqs):
        st = i * stride
        if st + seq_len + 2 > len(corpus_ids):
            break
        _harvest(corpus_ids[st : st + seq_len + 2])
    for rseq in rollout_seqs:
        _harvest(np.array(rseq, dtype=np.int32))

    X_hp = mx.concatenate(hp_l, axis=0)
    X_e1 = mx.concatenate(e1_l, axis=0)
    Y_h1 = mx.concatenate(h1_l, axis=0)
    X_e2 = mx.concatenate(e2_l, axis=0)
    Y_h2 = mx.concatenate(h2_l, axis=0)
    Y_1 = mx.concatenate(y1_l, axis=0)
    Y_2 = mx.concatenate(y2_l, axis=0)
    TK_i = mx.concatenate(tki_l, axis=0)
    TK_p = mx.concatenate(tkp_l, axis=0)
    mx.eval(X_hp, X_e1, Y_h1, X_e2, Y_h2, Y_1, Y_2, TK_i, TK_p)
    ext_sec = time.perf_counter() - t_ext0
    N_samples = int(X_hp.shape[0])

    mx.random.seed(42)
    head = EagleANETreeHead(H, bottleneck=bottleneck)
    head.set_dtype(mx.float32)
    mx.eval(head.parameters())

    opt = optim.AdamW(learning_rate=1.4e-3, weight_decay=0.01)

    def _cos_loss(a: mx.array, b: mx.array) -> mx.array:
        c = mx.sum(a * b, axis=-1) / (
            mx.sqrt(mx.sum(a * a, axis=-1) + 1e-6) * mx.sqrt(mx.sum(b * b, axis=-1) + 1e-6)
        )
        return 1.0 - mx.mean(c)

    def eagle3_loss(
        hd: EagleANETreeHead,
        hp: mx.array, e1: mx.array, h1: mx.array,
        e2: mx.array, h2: mx.array, y1: mx.array, y2: mx.array,
        tki: mx.array, tkp: mx.array,
    ) -> mx.array:
        # Step 1 prediction
        p1 = hd(hp, e1)
        mse1 = mx.mean((p1 - h1) ** 2)
        cos1 = _cos_loss(p1, h1)

        # Step 2 unrolled prediction (feeds own predicted hidden state p1 -> fixes rollout exposure bias!)
        p2 = hd(p1, e2)
        mse2 = mx.mean((p2 - h2) ** 2)
        cos2 = _cos_loss(p2, h2)

        # Frozen lm_head distillation on sub-batch: Top-K KL + hard CE (step 1 & step 2)
        sub = 64
        log1 = _apply_lm_head(model, p1[:sub].astype(mx.bfloat16)).astype(mx.float32)
        lse1 = mx.logsumexp(log1, axis=-1, keepdims=True)
        logp1 = log1 - lse1
        gathered = mx.take_along_axis(logp1, tki[:sub], axis=-1)
        kl1 = -mx.mean(mx.sum(tkp[:sub].astype(mx.float32) * gathered, axis=-1))
        ce1 = nn.losses.cross_entropy(log1, y1[:sub], reduction="mean")

        log2 = _apply_lm_head(model, p2[:32].astype(mx.bfloat16)).astype(mx.float32)
        ce2 = nn.losses.cross_entropy(log2, y2[:32], reduction="mean")

        return 0.4 * mse1 + 1.8 * cos1 + 0.25 * mse2 + 1.0 * cos2 + 0.65 * kl1 + 0.55 * ce1 + 0.35 * ce2

    vg = nn.value_and_grad(head, eagle3_loss)
    rng = np.random.default_rng(42)
    bsz = 256
    t_tr0 = time.perf_counter()
    last_loss = 0.0
    for s in range(steps):
        cos_m = 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * s / steps))
        opt.learning_rate = 1.4e-3 * cos_m
        idx = mx.array(rng.integers(0, N_samples, size=bsz), dtype=mx.int32)
        loss, grad = vg(
            head,
            X_hp[idx], X_e1[idx], Y_h1[idx].astype(mx.float32),
            X_e2[idx], Y_h2[idx].astype(mx.float32),
            Y_1[idx], Y_2[idx], TK_i[idx], TK_p[idx],
        )
        opt.update(head, grad)
        mx.eval(head.parameters(), opt.state, loss)
        last_loss = float(loss.item())
    train_sec = time.perf_counter() - t_tr0

    # Held-out transfer.test evaluation
    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")[:40_000]
    test_ids = np.array(tokenizer.encode(test_text), dtype=np.int32)
    eval_seg = mx.array(test_ids[:256][None, :], dtype=mx.int32)
    eh_all, elog_all = _extract_target_hidden(model, eval_seg[:, :-1])
    etgt = mx.argmax(elog_all, axis=-1)[0, 1:]
    pred_eh = head(eh_all[0, :-1, :], _get_embeddings(model, eval_seg[:, 1:-1])[0])
    pred_logits = _apply_lm_head(model, pred_eh.astype(mx.bfloat16))
    top1 = mx.argmax(pred_logits, axis=-1)
    top3_idx = mx.argpartition(-pred_logits, kth=2, axis=-1)[:, :3]
    top5_idx = mx.argpartition(-pred_logits, kth=4, axis=-1)[:, :5]
    mx.eval(etgt, top1, top3_idx, top5_idx)

    info = {
        "model": model_name,
        "hidden_size": H,
        "bottleneck": bottleneck,
        "train_samples": N_samples,
        "n_rollouts": len(rollout_seqs),
        "extract_sec": round(ext_sec, 2),
        "train_sec": round(train_sec, 2),
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "heldout_top1_pct": round(100.0 * float(mx.mean((top1 == etgt).astype(mx.float32)).item()), 2),
        "heldout_top3_pct": round(100.0 * float(mx.mean(mx.any(top3_idx == etgt[:, None], axis=-1).astype(mx.float32)).item()), 2),
        "heldout_top5_pct": round(100.0 * float(mx.mean(mx.any(top5_idx == etgt[:, None], axis=-1).astype(mx.float32)).item()), 2),
    }
    return head, info


def decode_ane_tree_overlap(
    model: nn.Module,
    engine: NativeSiliconEngine,
    ane_s1: ANEAsyncEagleRuntime,
    ane_batch: ANEAsyncEagleRuntime,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 64,
    branch: int = 4,
    depth: int = 2,
    async_overlap: bool = True,
) -> tuple[list[int], dict[str, Any]]:
    """Live 16-Core ANE EAGLE-3 Tree Drafting + Metal 4 GPU Tree Verification (100% lossless greedy).

    Tree structure per sweep (for `branch=4, depth=2`):
      - Node 0: root (`cur_tok`, parent -1)
      - Nodes 1..branch: top-`branch` predictions from ANE(`cur_h`, `emb(cur_tok)`) (parent 0)
      - Nodes (1+branch)..(1+branch+branch*2): depth-2 children from ONE batched `S=branch` ANE
        dispatch evaluating all `branch` level-1 candidates simultaneously!
    When `async_overlap=True`, immediately after `session.submit(toks, pars)` enqueues the Metal 4 GPU
    target verification sweep, we submit a batched `S=branch` speculative ANE pre-draft via
    `ane_batch.submit_async(...)` for the top-`branch` tree nodes so 16-Core ANE executes *simultaneously*
    with the 40-Core Metal 4 GPU. On `session.wait()`, if the winning node+token matches a pre-drafted
    slot, its ANE hidden state is ready at `~0.00 ms` wait!
    """
    H = int(model.args.hidden_size)
    sess = engine.tree_session(max_ctx=len(prompt_ids) + max_new_tokens + 64)
    try:
        cur_tok, cur_h_f32 = sess.prefill(prompt_ids)
        out_ids = [cur_tok]
        sweeps = 0
        ane_sync_ms = 0.0
        ane_async_ms = 0.0
        ane_wait_ms = 0.0
        pre_hits = 0
        pre_total = 0
        total_nodes = 0

        # Pre-drafted cache from overlapped async ANE call: maps (node_idx, tok_id) -> h_ane_fp16 [H]
        cached_h: dict[int, np.ndarray] = {}
        cached_toks: list[int] = []

        def _emb_np(tok_list: list[int]) -> np.ndarray:
            e = _get_embeddings(model, mx.array([tok_list], dtype=mx.int32)).astype(mx.float16)
            mx.eval(e)
            return np.array(e[0], copy=False)  # [N, H]

        def _topk_from_h(h_mat_fp16: np.ndarray, k: int) -> list[list[int]]:
            # h_mat_fp16: [N, H]
            hm = mx.array(h_mat_fp16, dtype=mx.bfloat16)[None, :, :]
            lg = _apply_lm_head(model, hm)[0]  # [N, V]
            part = mx.argpartition(-lg, kth=k - 1, axis=-1)[:, :k]
            vals = mx.take_along_axis(lg, part, axis=-1)
            mx.eval(part, vals)
            p_np = np.array(part, copy=False)
            v_np = np.array(vals.astype(mx.float32), copy=False)
            res = []
            for i in range(p_np.shape[0]):
                ord_i = np.argsort(-v_np[i])
                res.append([int(p_np[i, j]) for j in ord_i])
            return res

        t0 = time.perf_counter()
        while len(out_ids) < max_new_tokens:
            rem = max_new_tokens - len(out_ids)
            if rem <= 1:
                sess.submit([cur_tok], [-1])
                acc_toks, _, cur_h_f32 = sess.wait()
                out_ids.append(acc_toks[0])
                cur_tok = acc_toks[0]
                sweeps += 1
                total_nodes += 1
                break

            # Step 1: get ANE hidden state for root (cur_h, cur_tok) — reuse async pre-draft on hit!
            h1_vec: np.ndarray | None = None
            if cur_tok in cached_h:
                h1_vec = cached_h[cur_tok]
                pre_hits += 1
            else:
                e0 = _emb_np([cur_tok])[0]
                x1 = np.concatenate([_unit_rms_np(cur_h_f32), _unit_rms_np(e0)], axis=0).reshape(2 * H, 1)
                ts0 = time.perf_counter()
                h1_vec = ane_s1.step_batch(x1, c_out=H).reshape(H)
                ane_sync_ms += 1000.0 * (time.perf_counter() - ts0)
            cached_h.clear()

            # Level-1 top-`branch` children
            lvl1_toks = _topk_from_h(h1_vec[None, :], branch)[0]
            toks = [cur_tok] + lvl1_toks
            pars = [-1] + [0] * branch

            # Level-2 batched `S=branch` ANE dispatch (1 ANE call for all `branch` candidates!)
            h_lvl2_mat: np.ndarray | None = None
            e1_norm: np.ndarray | None = None
            if depth >= 2 and rem >= 3:
                e1_mat = _emb_np(lvl1_toks)  # [branch, H]
                h1_norm = _unit_rms_np(h1_vec)
                e1_norm = _unit_rms_np(e1_mat)  # [branch, H]
                x_b = np.empty((2 * H, branch), dtype=np.float16)
                for b in range(branch):
                    x_b[:H, b] = h1_norm
                    x_b[H:, b] = e1_norm[b]
                ts1 = time.perf_counter()
                h_lvl2_mat = ane_batch.step_batch(x_b, c_out=H).T  # [branch, H]
                ane_sync_ms += 1000.0 * (time.perf_counter() - ts1)
                c2_k = 2
                lvl2_lists = _topk_from_h(h_lvl2_mat, c2_k)
                for b in range(branch):
                    for tok2 in lvl2_lists[b]:
                        toks.append(tok2)
                        pars.append(1 + b)

            # Pre-pack async ANE input BEFORE submitting GPU work so ZERO MLX ops touch the GPU stream
            # between `sess.submit()` and `ane_batch.submit_async()` (true concurrent ANE + Metal 4 GPU!).
            x_pre: np.ndarray | None = None
            if async_overlap and len(out_ids) + 2 < max_new_tokens:
                if e1_norm is None:
                    e1_norm = _unit_rms_np(_emb_np(lvl1_toks))
                x_pre = np.empty((2 * H, branch), dtype=np.float16)
                h_base_norm = _unit_rms_np(h1_vec)
                for b in range(branch):
                    x_pre[:H, b] = h_base_norm if h_lvl2_mat is None else _unit_rms_np(h_lvl2_mat[b])
                    x_pre[H:, b] = e1_norm[b]

            # Submit target Metal 4 GPU tree verification (non-blocking mx::async_eval!)
            sess.submit(toks, pars)
            total_nodes += len(toks)

            # TRUE ASYNC 16-CORE ANE + METAL 4 GPU OVERLAP:
            # Immediately dispatch batched `S=branch` ANE pre-drafting on dedicated GCD worker thread
            # while the 40-Core Metal 4 GPU is actively verifying `toks`!
            did_async = False
            if x_pre is not None:
                ane_batch.submit_async(x_pre, c_out=H)
                cached_toks = lvl1_toks[:branch]
                did_async = True
                pre_total += 1

            # Wait for Metal 4 GPU target verification
            acc_toks, _, cur_h_f32 = sess.wait()
            sweeps += 1

            # Collect overlapped ANE result (ane_wait_ms ~ 0.00 ms when ANE finished during GPU verify!)
            if did_async:
                pre_out, a_ms, w_ms = ane_batch.wait_async()
                ane_async_ms += a_ms
                ane_wait_ms += w_ms
                pre_mat = pre_out.T  # [branch, H]
                for b, pt in enumerate(cached_toks):
                    cached_h[pt] = pre_mat[b].copy()

            for t in acc_toks:
                if len(out_ids) < max_new_tokens:
                    out_ids.append(t)
            cur_tok = acc_toks[-1]

        dec_sec = time.perf_counter() - t0
        dec_toks = max(0, len(out_ids) - 1)
        stats = {
            "decode_sec": round(dec_sec, 4),
            "tps": round(dec_toks / max(1e-6, dec_sec), 2),
            "tok_per_sweep": round(dec_toks / max(1, sweeps), 2),
            "sweeps": sweeps,
            "mean_tree_nodes": round(total_nodes / max(1, sweeps), 2),
            "ane_sync_ms": round(ane_sync_ms, 2),
            "ane_async_ms": round(ane_async_ms, 2),
            "ane_wait_ms": round(ane_wait_ms, 3),
            "ane_wait_ms_per_sweep": round(ane_wait_ms / max(1, pre_total), 4),
            "ane_overlap_hidden_pct": round(
                100.0 * max(0.0, ane_async_ms - ane_wait_ms) / max(1e-6, ane_async_ms), 2
            ) if ane_async_ms > 0 else 0.0,
            "pre_draft_hits": pre_hits,
            "pre_draft_total": pre_total,
        }
        return out_ids, stats
    finally:
        sess.close()


def benchmark_ane_overlap_model(
    model_name: str,
    *,
    bottleneck: int = 1536,
    n_corpus_seqs: int = 112,
    steps: int = 900,
    gen_len: int = 64,
    branch: int = 4,
) -> dict[str, Any]:
    """End-to-end train + compile + benchmark live async 16-Core ANE + Metal 4 GPU overlap."""
    print(f"\n=== [ANE+GPU Overlap] {model_name} (bottleneck={bottleneck}, branch={branch}) ===", flush=True)
    model, tokenizer = load(str(MODELS_CACHE / model_name))
    H = int(model.args.hidden_size)
    engine = NativeSiliconEngine(model)

    head, train_info = train_eagle_ane_tree_head(
        model, engine, tokenizer, model_name,
        bottleneck=bottleneck, n_corpus_seqs=n_corpus_seqs, steps=steps,
    )
    print(
        f"  Trained EAGLE-3 ANE head ({train_info['train_samples']} samples, {steps} steps in {train_info['train_sec']}s) | "
        f"Held-out Top-1={train_info['heldout_top1_pct']}%, Top-3={train_info['heldout_top3_pct']}%, Top-5={train_info['heldout_top5_pct']}%",
        flush=True,
    )

    ckpt_dir = RESULTS_DIR / f"ane_eagle_{model_name}"
    ml_s1 = export_eagle_tree_head_to_ane(head, ckpt_dir, seq_len=1)
    ml_sb = export_eagle_tree_head_to_ane(head, ckpt_dir, seq_len=branch)
    ane_s1 = ANEAsyncEagleRuntime(ml_s1, compute_units=1)
    ane_sb = ANEAsyncEagleRuntime(ml_sb, compute_units=1)

    # Verify ANE-vs-GPU FP16 parity & measure S=1 vs S=branch ANE latency
    rng = np.random.default_rng(7)
    x_s1 = rng.standard_normal((2 * H, 1)).astype(np.float16)
    x_sb = rng.standard_normal((2 * H, branch)).astype(np.float16)
    head_fp16 = EagleANETreeHead(H, bottleneck=bottleneck)
    head_fp16.fc1.weight = head.fc1.weight.astype(mx.float16)
    head_fp16.fc2.weight = head.fc2.weight.astype(mx.float16)
    head_fp16.fc2b.weight = head.fc2b.weight.astype(mx.float16)
    head_fp16.fc3.weight = head.fc3.weight.astype(mx.float16)
    gpu_sb = head_fp16.forward_normed(mx.array(x_sb.T, dtype=mx.float16)).astype(mx.float32)
    mx.eval(gpu_sb)
    ane_out_sb = ane_sb.step_batch(x_sb, c_out=H).T.astype(np.float32)
    max_err = float(np.max(np.abs(np.array(gpu_sb) - ane_out_sb)))
    mean_err = float(np.mean(np.abs(np.array(gpu_sb) - ane_out_sb)))

    for _ in range(20):
        ane_s1.step_batch(x_s1, c_out=H)
        ane_sb.step_batch(x_sb, c_out=H)
    t_s1 = time.perf_counter()
    for _ in range(200):
        ane_s1.step_batch(x_s1, c_out=H)
    s1_ms = 1000.0 * (time.perf_counter() - t_s1) / 200
    t_sb = time.perf_counter()
    for _ in range(200):
        ane_sb.step_batch(x_sb, c_out=H)
    sb_ms = 1000.0 * (time.perf_counter() - t_sb) / 200
    print(
        f"  16-Core ANE: S=1={s1_ms:.3f} ms ({1000.0/s1_ms:.0f} draft tok/s) | "
        f"S={branch} batch={sb_ms:.3f} ms ({1000.0*branch/sb_ms:.0f} cand/s) | "
        f"ANE-vs-GPU max_err={max_err:.5f}, mean_err={mean_err:.6f}",
        flush=True,
    )

    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")[:40_000]
    prompt = tokenizer.encode(test_text)[:128]

    # Reference L=1 greedy target decode
    engine.generate_greedy_b1(prompt[:64], max_new_tokens=8)
    with SiliconTelemetryMonitor() as mon:
        mx.synchronize()
        mon.begin()
        ref_ids, ref_st = engine.generate_greedy_b1(prompt, max_new_tokens=gen_len)
        mx.synchronize()
        ref_tel = mon.end()

        # Sequential ANE tree decode
        mx.synchronize()
        mon.begin()
        seq_ids, seq_st = decode_ane_tree_overlap(
            model, engine, ane_s1, ane_sb, prompt,
            max_new_tokens=gen_len, branch=branch, depth=2, async_overlap=False,
        )
        mx.synchronize()
        seq_tel = mon.end()

        # Live Async-Overlapped 16-Core ANE + Metal 4 GPU tree decode
        mx.synchronize()
        mon.begin()
        ov_ids, ov_st = decode_ane_tree_overlap(
            model, engine, ane_s1, ane_sb, prompt,
            max_new_tokens=gen_len, branch=branch, depth=2, async_overlap=True,
        )
        mx.synchronize()
        ov_tel = mon.end()

    seq_parity = (seq_ids == ref_ids)
    ov_parity = (ov_ids == ref_ids)
    overlap_speedup = round(ov_st["tps"] / max(1e-6, seq_st["tps"]), 3)
    print(
        f"  L=1={ref_st['decode_tok_per_sec']:.2f} tok/s ({ref_tel['gpu_watts']:.1f}W) | "
        f"ANE-Seq={seq_st['tps']:.2f} tok/s (parity={seq_parity}, {seq_st['tok_per_sweep']:.2f} tok/sw) | "
        f"ANE-AsyncOverlap={ov_st['tps']:.2f} tok/s (parity={ov_parity}, {ov_st['tok_per_sweep']:.2f} tok/sw, "
        f"ane_wait={ov_st['ane_wait_ms_per_sweep']:.3f} ms/sw, hidden={ov_st['ane_overlap_hidden_pct']:.1f}%, "
        f"speedup_vs_seq={overlap_speedup:.3f}x, GPU={ov_tel['gpu_watts']:.1f}W)",
        flush=True,
    )

    ane_s1.close()
    ane_sb.close()
    del engine, model, head, head_fp16
    _free_all()

    return {
        "training": train_info,
        "ane_kernel": {
            "s1_ms": round(s1_ms, 3),
            "s1_draft_tok_per_sec": round(1000.0 / max(1e-6, s1_ms), 1),
            "s_batch": branch,
            "s_batch_ms": round(sb_ms, 3),
            "s_batch_cand_per_sec": round(1000.0 * branch / max(1e-6, sb_ms), 1),
            "ane_vs_gpu_max_err": round(max_err, 5),
            "ane_vs_gpu_mean_err": round(mean_err, 6),
        },
        "l1_baseline": {
            "tps": round(float(ref_st["decode_tok_per_sec"]), 2),
            "gpu_watts": round(float(ref_tel.get("gpu_watts", 0.0)), 2),
        },
        "ane_tree_sequential": {
            **seq_st,
            "exact_parity": seq_parity,
            "gpu_watts": round(float(seq_tel.get("gpu_watts", 0.0)), 2),
        },
        "ane_tree_async_overlap": {
            **ov_st,
            "exact_parity": ov_parity,
            "overlap_speedup_vs_seq": overlap_speedup,
            "speedup_vs_l1": round(ov_st["tps"] / max(1e-6, float(ref_st["decode_tok_per_sec"])), 3),
            "gpu_watts": round(float(ov_tel.get("gpu_watts", 0.0)), 2),
        },
    }


def _nax_metrics(tps: float, mean_nodes: float, sweeps: int, decode_sec: float, active_params: float) -> dict[str, float]:
    eff_tflops = (2.0 * active_params * tps) / 1e12
    hw_tflops = (2.0 * active_params * mean_nodes * sweeps / max(1e-6, decode_sec)) / 1e12
    return {
        "effective_nax_tflops": round(eff_tflops, 2),
        "effective_nax_pct": round(100.0 * eff_tflops / CLUSTER_NAX_TFLOPS, 2),
        "hardware_nax_tflops": round(hw_tflops, 2),
        "hardware_nax_pct": round(100.0 * hw_tflops / CLUSTER_NAX_TFLOPS, 2),
    }


def _tp2_tree_worker(target_name: str, draft_name: str, linear_k: int, tree_configs: list[tuple[int, int, int, int]]) -> None:
    """2-Node 3x TB5 TP=2 worker comparing L=1, linear K=14, and branched Tree M=24..48."""
    _enable_metal_wired_residency()
    rdma_grp = _load_silicon_rdma_group()
    rank = rdma_grp.rank()

    t0 = time.perf_counter()
    model, tokenizer = load(str(MODELS_CACHE / target_name), lazy=True)
    _shard_model_tp2(model, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(model.parameters())
    _free_all()
    local_mib = _weight_mib(model)
    eng = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=(local_mib > 42000.0))
    del model
    _free_all()

    d_model, _ = load(str(MODELS_CACHE / draft_name), lazy=False)
    draft_mib = _weight_mib(d_model)
    draft_eng = _StreamingTPEngine(d_model, tp_group_ptr=None, cpu_pin=False)
    del d_model
    _free_all()
    load_sec = time.perf_counter() - t0

    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    prompt_256 = tokenizer.encode(test_text)[:256]
    gen_len = 128

    # Warmup
    eng.generate_greedy_b1(prompt_256[:64], max_new_tokens=16)
    draft_eng.generate_greedy_b1(prompt_256[:64], max_new_tokens=16)
    rdma_grp.barrier()

    out: dict[str, Any] = {
        "rank": rank,
        "target": target_name,
        "draft": draft_name,
        "local_mib": round(local_mib, 1),
        "draft_mib": round(draft_mib, 1),
        "load_sec": round(load_sec, 2),
    }

    with SiliconTelemetryMonitor() as mon:
        # 1. Baseline L=1 greedy
        rdma_grp.barrier(); mx.synchronize(); mon.begin()
        ids_l1, st_l1 = eng.generate_greedy_b1(prompt_256, max_new_tokens=gen_len)
        mx.synchronize(); tel_l1 = mon.end()
        l1_tps = float(st_l1["decode_tok_per_sec"])
        out["prose_l1"] = {
            "tps": round(l1_tps, 2),
            "decode_sec": round(float(st_l1["decode_seconds"]), 4),
            "gpu_watts": round(float(tel_l1.get("gpu_watts", 0.0)), 2),
            **_nax_metrics(l1_tps, 1.0, int(st_l1["deep_sweeps"]), float(st_l1["decode_seconds"]), LLAMA70B_ACTIVE_PARAMS),
        }

        # 2. Linear K=14 neural spec baseline on prose
        eng.generate_neural_spec_b1(draft_eng, prompt_256[:64], max_new_tokens=16, draft_k=linear_k, adaptive_k=False)
        rdma_grp.barrier(); mx.synchronize(); mon.begin()
        ids_lin, st_lin = eng.generate_neural_spec_b1(
            draft_eng, prompt_256, max_new_tokens=gen_len, draft_k=linear_k, adaptive_k=False
        )
        mx.synchronize(); tel_lin = mon.end()
        lin_tps = float(st_lin["decode_tok_per_sec"])
        out["prose_linear"] = {
            "k": linear_k,
            "tps": round(lin_tps, 2),
            "tok_per_sweep": round(float(st_lin["tokens_per_deep_sweep"]), 2),
            "sweeps": int(st_lin["deep_sweeps"]),
            "decode_sec": round(float(st_lin["decode_seconds"]), 4),
            "exact_parity": (ids_lin == ids_l1),
            "first_diff": next((i for i, (a, b) in enumerate(zip(ids_l1, ids_lin)) if a != b), -1),
            "gpu_watts": round(float(tel_lin.get("gpu_watts", 0.0)), 2),
            **_nax_metrics(lin_tps, float(linear_k + 1), int(st_lin["deep_sweeps"]), float(st_lin["decode_seconds"]), LLAMA70B_ACTIVE_PARAMS),
        }

        # 3. Branched Tree Speculation sweep on prose (M=24, 32, 48)
        prose_trees = []
        best_cfg = tree_configs[0]
        best_tps = 0.0
        for (M, D, br, wd) in tree_configs:
            eng.generate_tree_spec_b1(draft_eng, prompt_256[:64], max_new_tokens=16, max_nodes=M, max_depth=D, branch=br, width=wd)
            rdma_grp.barrier(); mx.synchronize(); mon.begin()
            ids_t, st_t = eng.generate_tree_spec_b1(
                draft_eng, prompt_256, max_new_tokens=gen_len,
                max_nodes=M, max_depth=D, branch=br, width=wd, min_cum_prob=0.0,
            )
            mx.synchronize(); tel_t = mon.end()
            tps = float(st_t["decode_tok_per_sec"])
            exact = (ids_t == ids_l1)
            if exact and tps > best_tps:
                best_tps = tps
                best_cfg = (M, D, br, wd)
            prose_trees.append({
                "M": M, "D": D, "branch": br, "width": wd,
                "tps": round(tps, 2),
                "speedup_vs_l1": round(tps / max(1e-6, l1_tps), 2),
                "tok_per_sweep": round(float(st_t["tokens_per_deep_sweep"]), 2),
                "sweeps": int(st_t["deep_sweeps"]),
                "mean_tree_nodes": round(float(st_t["mean_tree_nodes"]), 2),
                "mean_tree_depth": round(float(st_t["mean_tree_depth"]), 2),
                "draft_sec": round(float(st_t["draft_sec"]), 4),
                "verify_sec": round(float(st_t["verify_sec"]), 4),
                "decode_sec": round(float(st_t["decode_seconds"]), 4),
                "branching_sweeps": int(st_t["branching_sweeps"]),
                "desync_sweeps": int(st_t["desync_sweeps"]),
                "exact_parity": exact,
                "first_diff": next((i for i, (a, b) in enumerate(zip(ids_l1, ids_t)) if a != b), -1),
                "gpu_watts": round(float(tel_t.get("gpu_watts", 0.0)), 2),
                **_nax_metrics(tps, float(st_t["mean_tree_nodes"]), int(st_t["deep_sweeps"]), float(st_t["decode_seconds"]), LLAMA70B_ACTIVE_PARAMS),
            })
        out["prose_trees"] = prose_trees

        # 4. All 4 Enterprise tasks: L=1 reference + Linear K=14 + Tree M=24, 32, 48
        eos_ids: set[int] = set(getattr(tokenizer, "eos_token_ids", []) or [])
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(tokenizer.eos_token_id))
        for stop_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            try:
                enc_s = tokenizer.encode(stop_tok, add_special_tokens=False)
                if len(enc_s) == 1:
                    eos_ids.add(int(enc_s[0]))
            except Exception:
                pass

        def _eval_text(ids: list[int], verifier) -> tuple[bool, float]:
            trimmed = []
            for tid in ids:
                if tid in eos_ids:
                    break
                trimmed.append(tid)
            passed, score = verifier(tokenizer.decode(trimmed))
            return bool(passed), round(float(score), 3)

        ent_prompts = []
        for task in ENTERPRISE_TASKS:
            try:
                rendered = tokenizer.apply_chat_template(
                    task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    task["messages"], tokenize=False, add_generation_prompt=True
                )
            ent_prompts.append((task, tokenizer.encode(rendered)))

        # Reference L=1 on enterprise tasks for 100% exact parity check
        ent_refs: dict[str, list[int]] = {}
        for task, p_ids in ent_prompts:
            rdma_grp.barrier(); mx.synchronize()
            r_ids, _ = eng.generate_greedy_b1(p_ids, max_new_tokens=task["max_tokens"])
            ent_refs[task["id"]] = r_ids

        # Linear K=14 on enterprise
        ent_linear = []
        for task, p_ids in ent_prompts:
            rdma_grp.barrier(); mx.synchronize(); mon.begin()
            e_ids, e_st = eng.generate_neural_spec_b1(
                draft_eng, p_ids, max_new_tokens=task["max_tokens"], draft_k=linear_k, adaptive_k=False
            )
            mx.synchronize(); e_tel = mon.end()
            passed, score = _eval_text(e_ids, task["verifier"])
            tps = float(e_st["decode_tok_per_sec"])
            ent_linear.append({
                "id": task["id"], "passed": passed, "score": score,
                "exact_parity": (e_ids == ent_refs[task["id"]]),
                "tps": round(tps, 2),
                "tok_per_sweep": round(float(e_st["tokens_per_deep_sweep"]), 2),
                "sweeps": int(e_st["deep_sweeps"]),
                "decode_sec": round(float(e_st["decode_seconds"]), 4),
                "gpu_watts": round(float(e_tel.get("gpu_watts", 0.0)), 2),
                **_nax_metrics(tps, float(linear_k + 1), int(e_st["deep_sweeps"]), float(e_st["decode_seconds"]), LLAMA70B_ACTIVE_PARAMS),
            })
        out["enterprise_linear"] = ent_linear

        # Tree configs on enterprise
        ent_trees: dict[str, list[dict[str, Any]]] = {}
        for (M, D, br, wd) in tree_configs:
            key = f"M{M}_D{D}_b{br}_w{wd}"
            rows = []
            for task, p_ids in ent_prompts:
                rdma_grp.barrier(); mx.synchronize(); mon.begin()
                e_ids, e_st = eng.generate_tree_spec_b1(
                    draft_eng, p_ids, max_new_tokens=task["max_tokens"],
                    max_nodes=M, max_depth=D, branch=br, width=wd, min_cum_prob=0.0,
                )
                mx.synchronize(); e_tel = mon.end()
                passed, score = _eval_text(e_ids, task["verifier"])
                tps = float(e_st["decode_tok_per_sec"])
                rows.append({
                    "id": task["id"], "passed": passed, "score": score,
                    "exact_parity": (e_ids == ent_refs[task["id"]]),
                    "tps": round(tps, 2),
                    "tok_per_sweep": round(float(e_st["tokens_per_deep_sweep"]), 2),
                    "sweeps": int(e_st["deep_sweeps"]),
                    "mean_tree_nodes": round(float(e_st["mean_tree_nodes"]), 2),
                    "mean_tree_depth": round(float(e_st["mean_tree_depth"]), 2),
                    "draft_sec": round(float(e_st["draft_sec"]), 4),
                    "verify_sec": round(float(e_st["verify_sec"]), 4),
                    "decode_sec": round(float(e_st["decode_seconds"]), 4),
                    "gpu_watts": round(float(e_tel.get("gpu_watts", 0.0)), 2),
                    **_nax_metrics(tps, float(e_st["mean_tree_nodes"]), int(e_st["deep_sweeps"]), float(e_st["decode_seconds"]), LLAMA70B_ACTIVE_PARAMS),
                })
            ent_trees[key] = rows
        out["enterprise_trees"] = ent_trees

    rdma_grp.barrier()
    print("ANE_TREE_RANK_JSON:" + json.dumps(out), flush=True)
    rdma_grp.close()


def _sync_files_to_studio2() -> None:
    """Copy ONLY Track 1 owned files & dylibs cleanly to studio2 via `scp -q` (never rsync)."""
    remote_root = f"{STUDIO2_SSH}:~/Desktop/appleai/silicon_llm"
    for rel in (
        "native/libsilicon_engine.dylib",
        "native/libane_eagle.dylib",
        "cpp_engine.py",
        "eagle_ane_tree.py",
    ):
        src = ROOT / rel
        if src.exists():
            subprocess.run(["scp", "-q", str(src), f"{remote_root}/{rel}"], check=True)


def launch_tp2_tree_benchmark(
    target_name: str = "Llama-3.3-70B-Instruct-4bit",
    draft_name: str = "Llama-3.2-1B-Instruct-4bit",
    linear_k: int = 14,
    tree_configs: list[tuple[int, int, int, int]] | None = None,
    port: int = 32910,
) -> dict[str, Any]:
    """Launch 2-node 3x TB5 TP=2 speculative tree benchmark and combine 2-node telemetry."""
    if tree_configs is None:
        tree_configs = [(24, 14, 2, 2), (32, 16, 3, 2), (48, 18, 3, 3)]
    _sync_files_to_studio2()
    mlx_launch = str(Path(sys.executable).parent / "mlx.launch")
    hostfile = {
        "backend": "jaccl",
        "envs": [
            "MLX_METAL_FAST_SYNCH=1",
            f"SILICON_RDMA_DEVICES={','.join(RDMA_RAILS)}",
        ],
        "hosts": [
            {"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, RDMA_RAILS]},
            {"ssh": STUDIO2_SSH, "ips": [STUDIO2_LAN_IP], "rdma": [RDMA_RAILS, None]},
        ],
    }
    cfg_str = ";".join(f"{M},{D},{b},{w}" for (M, D, b, w) in tree_configs)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as hf:
        json.dump(hostfile, hf)
        hf_path = hf.name
    try:
        cmd = [
            mlx_launch,
            "--hostfile", hf_path,
            "--starting-port", str(port),
            "--cwd", str(ROOT),
            "--python", sys.executable,
            "--",
            str(Path(__file__).name),
            "--worker-tp2",
            "--target", target_name,
            "--draft", draft_name,
            "--linear-k", str(linear_k),
            "--tree-configs", cfg_str,
        ]
        p = subprocess.run(cmd, check=True, capture_output=True, text=True)
        ranks: dict[int, dict[str, Any]] = {}
        for line in p.stdout.splitlines():
            if line.startswith("ANE_TREE_RANK_JSON:"):
                obj = json.loads(line.split("ANE_TREE_RANK_JSON:", 1)[1])
                ranks[int(obj["rank"])] = obj
        if 0 not in ranks or 1 not in ranks:
            raise RuntimeError(f"Missing rank outputs:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
        r0, r1 = ranks[0], ranks[1]

        def _combine_power(a: dict[str, Any], b: dict[str, Any]) -> None:
            cw = round(float(a["gpu_watts"]) + float(b["gpu_watts"]), 2)
            a["cluster_gpu_watts"] = cw
            a["cluster_mj_per_tok"] = round(1000.0 * cw / max(1e-6, float(a["tps"])), 1)

        _combine_power(r0["prose_l1"], r1["prose_l1"])
        _combine_power(r0["prose_linear"], r1["prose_linear"])
        for a, b in zip(r0["prose_trees"], r1["prose_trees"]):
            _combine_power(a, b)
        for a, b in zip(r0["enterprise_linear"], r1["enterprise_linear"]):
            _combine_power(a, b)
        for k in r0["enterprise_trees"]:
            for a, b in zip(r0["enterprise_trees"][k], r1["enterprise_trees"][k]):
                _combine_power(a, b)
        return r0
    finally:
        Path(hf_path).unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-tp2", action="store_true")
    ap.add_argument("--mode", type=str, default="all", choices=["all", "tree_tp2", "ane_overlap"])
    ap.add_argument("--target", type=str, default="Llama-3.3-70B-Instruct-4bit")
    ap.add_argument("--draft", type=str, default="Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--linear-k", type=int, default=14)
    ap.add_argument("--tree-configs", type=str, default="24,14,2,2;32,16,3,2;48,18,3,3")
    ap.add_argument("--port", type=int, default=32910)
    args = ap.parse_args()

    if args.worker_tp2:
        cfgs = [tuple(int(x) for x in s.split(",")) for s in args.tree_configs.split(";") if s.strip()]
        _tp2_tree_worker(args.target, args.draft, args.linear_k, cfgs)  # type: ignore[arg-type]
        return

    report_path = RESULTS_DIR / "ane_tree_spec_report.json"
    report: dict[str, Any] = {}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["hardware"] = "2x Apple Mac Studio (M5 Max, 256 GiB UMA, 3x 80 Gbps TB5 RDMA, 2x 16-Core ANE)"

    if args.mode in ("all", "tree_tp2"):
        cfgs = [tuple(int(x) for x in s.split(",")) for s in args.tree_configs.split(";") if s.strip()]
        print(f"\n=== Launching 2-Node 3x TB5 TP=2 Speculative Tree Benchmark ({args.target}) ===", flush=True)
        report["llama70b_tp2_tree_spec"] = launch_tp2_tree_benchmark(
            target_name=args.target, draft_name=args.draft, linear_k=args.linear_k,
            tree_configs=cfgs, port=args.port,  # type: ignore[arg-type]
        )

    if args.mode in ("all", "ane_overlap"):
        ane_res: dict[str, Any] = {}
        for mname, bn, nseq, stp in (
            ("Qwen2.5-7B-Instruct-4bit", 1536, 112, 900),
            ("Llama-3.3-70B-Instruct-4bit", 1536, 48, 600),
        ):
            if (MODELS_CACHE / mname).exists():
                ane_res[mname] = benchmark_ane_overlap_model(
                    mname, bottleneck=bn, n_corpus_seqs=nseq, steps=stp, gen_len=64, branch=4
                )
        report["ane_gpu_overlap"] = ane_res

    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {report_path}", flush=True)


if __name__ == "__main__":
    main()
