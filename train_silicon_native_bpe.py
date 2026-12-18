"""Co-Designed Real-BPE SiliconNativeLM: 2-Node 3x TB5 RDMA From-Scratch Pre-Training vs Standard Transformer.

- Real BPE: Qwen3 byte-level BPE tokenizer (from the cached `Qwen3-0.6B-4bit` checkpoint) with a compact
  frequency-mapped vocabulary (top-16382 train BPE tokens + <unk> + <doc>), coverage reported on held-out data.
- Corpus: `data/books.train` (English) + every `.py`/`.md` file of the workspace (Python code + docs),
  de-duplicated; held-out split = last 5% of books.train + ~5% of files chosen by stable hash (whole-document split).
- Arms (identical token stream, optimizer, schedule, steps, global batch):
    * SiliconNativeLM: Parallel Attn+FFN, Sync-Every-2, 2 prelude + 4-layer looped core (R=3, ~27 MB bf16
      = SLC-resident) + 2 coda, native 2-bit STE QAT, native MTP-4 heads (16 effective layers).
    * Standard sequential pre-norm Transformer with 16 unique layers (physical params ~= SiliconNativeLM effective).
- 2-node DDP over live 3x TB5 RDMA (MLX `jaccl` backend): ONE bucketed all_sum of all gradients per step.
- Reports held-out BPE PPL, train tok/s, 2-node scaling efficiency (vs 1-node), live TP=2 decode-step RDMA collective
  count/latency for both block designs, and lossless native MTP-4 self-speculative decode (tok/s + parity + samples).

Usage:
  python train_silicon_native_bpe.py                 # full: 1-node scaling ref + 2-node DDP (needs cluster lock)
  python train_silicon_native_bpe.py --mode local    # quick 1-node run (small steps) for smoke testing
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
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
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon_native_lm import QATLinear, SiliconNativeConfig, SiliconNativeLM, _ste_2bit_quant  # noqa: E402

DATA_DIR = ROOT / "data"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
TOKENIZER_DIR = MODELS_CACHE / "Qwen3-0.6B-4bit"
RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "uma_256gb_frontier_report.json"

UNK_ID, DOC_ID = 0, 1
SKIP_DIRS = {".venv", "venv", "node_modules", ".git", "site-packages", "__pycache__", ".mypy_cache", "build", "dist"}


# =============================================================================
# 1. Corpus + real BPE with compact frequency-mapped vocab
# =============================================================================
def collect_documents(workspace: Path | None = None, max_file_bytes: int = 400_000,
                      max_total_bytes: int = 14_000_000) -> list[tuple[str, str]]:
    """English books + workspace Python/Markdown files as (relative_name, text), deduped by content hash."""
    workspace = workspace or ROOT.parent
    docs: list[tuple[str, str]] = []
    books = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")
    cut = int(len(books) * 0.95)
    docs.append(("books.train#train", books[:cut]))
    docs.append(("books.train#heldout", books[cut:]))
    seen: set[str] = set()
    total = len(books)
    files = []
    for dirpath, dirnames, filenames in os.walk(workspace):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            if fn.endswith((".py", ".md")):
                files.append(Path(dirpath) / fn)
    for f in files:
        try:
            if f.stat().st_size > max_file_bytes or f.stat().st_size < 64:
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        h = hashlib.sha1(txt.encode("utf-8", errors="ignore")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        docs.append((str(f.relative_to(workspace)), txt))
        total += len(txt)
        if total >= max_total_bytes:
            break
    return docs


def is_heldout(name: str, val_mod: int = 20) -> bool:
    if name.startswith("books.train#"):
        return name.endswith("#heldout")
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % val_mod == 0


def load_bpe_tokenizer(path: Path = TOKENIZER_DIR):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path))


class CompactBPEVocab:
    """Maps a full BPE vocabulary (151K Qwen3) onto the top-(V-2) most frequent train tokens."""

    def __init__(self, compact_to_bpe: np.ndarray) -> None:
        self.compact_to_bpe = compact_to_bpe.astype(np.int64)
        self.size = int(len(compact_to_bpe))
        self._lut: dict[int, int] = {int(t): i for i, t in enumerate(compact_to_bpe) if i >= 2}

    @classmethod
    def build(cls, train_bpe_ids: list[np.ndarray], vocab_size: int) -> "CompactBPEVocab":
        cnt: Counter = Counter()
        for arr in train_bpe_ids:
            cnt.update(arr.tolist())
        top = [t for t, _ in cnt.most_common(vocab_size - 2)]
        c2b = np.array([-1, -2] + top, dtype=np.int64)
        return cls(c2b)

    def encode(self, bpe_ids: np.ndarray | list[int]) -> np.ndarray:
        return np.array([self._lut.get(int(t), UNK_ID) for t in bpe_ids], dtype=np.int32)

    def decode_to_bpe(self, ids: list[int]) -> list[int]:
        return [int(self.compact_to_bpe[i]) for i in ids if i >= 2]


def build_corpus_arrays(vocab_size: int = 16384, workspace: Path | None = None) -> dict[str, Any]:
    tok = load_bpe_tokenizer()
    docs = collect_documents(workspace)
    train_bpe, val_bpe = [], []
    n_train_bytes = n_val_bytes = 0
    for name, txt in docs:
        ids = np.array(tok.encode(txt, add_special_tokens=False), dtype=np.int64)
        if is_heldout(name):
            val_bpe.append(ids); n_val_bytes += len(txt.encode("utf-8", errors="ignore"))
        else:
            train_bpe.append(ids); n_train_bytes += len(txt.encode("utf-8", errors="ignore"))
    vocab = CompactBPEVocab.build(train_bpe, vocab_size)

    def join(arrs):
        parts = []
        for a in arrs:
            parts.append(vocab.encode(a))
            parts.append(np.array([DOC_ID], dtype=np.int32))
        return np.concatenate(parts).astype(np.int32)

    train = join(train_bpe)
    val = join(val_bpe)
    n_val_bpe = sum(len(a) for a in val_bpe)
    stats = {
        "n_docs": len(docs),
        "n_val_docs": sum(1 for n, _ in docs if is_heldout(n)),
        "train_bytes": n_train_bytes,
        "val_bytes": n_val_bytes,
        "train_tokens": int(len(train)),
        "val_tokens": int(len(val)),
        "full_bpe_vocab": int(len(tok)),
        "compact_vocab": vocab.size,
        "val_bpe_coverage_pct": round(100.0 * float(np.mean(val != UNK_ID)), 3),
        "train_bpe_coverage_pct": round(100.0 * float(np.mean(train != UNK_ID)), 3),
        "val_bytes_per_token": round(n_val_bytes / max(1, n_val_bpe), 3),
    }
    return {"train": train, "val": val, "compact_to_bpe": vocab.compact_to_bpe, "stats": stats}


def save_corpus(path: Path, c: dict[str, Any]) -> None:
    np.savez(path, train=c["train"], val=c["val"], compact_to_bpe=c["compact_to_bpe"],
             stats=np.frombuffer(json.dumps(c["stats"]).encode(), dtype=np.uint8))


def load_corpus(path: Path) -> dict[str, Any]:
    z = np.load(path)
    return {"train": z["train"], "val": z["val"], "compact_to_bpe": z["compact_to_bpe"],
            "stats": json.loads(bytes(z["stats"]).decode())}


# =============================================================================
# 2. Model configurations
# =============================================================================
def native_config(vocab: int = 16384, tp_world_size: int = 1, heads: int = 8, kv: int = 2) -> SiliconNativeConfig:
    return SiliconNativeConfig(
        vocab_size=vocab, hidden_size=512, intermediate_size=1792, num_heads=heads, num_kv_heads=kv, head_dim=64,
        num_prelude_layers=2, num_core_layers=4, core_loops=3, num_coda_layers=2,
        parallel_block=True, sync_every=2, mtp_heads=4, use_2bit_qat=True, tp_world_size=tp_world_size,
    )


def baseline_config(vocab: int = 16384, tp_world_size: int = 1, heads: int = 8, kv: int = 2) -> SiliconNativeConfig:
    return SiliconNativeConfig(
        vocab_size=vocab, hidden_size=512, intermediate_size=1792, num_heads=heads, num_kv_heads=kv, head_dim=64,
        num_prelude_layers=16, num_core_layers=0, core_loops=1, num_coda_layers=0,
        parallel_block=False, sync_every=1, mtp_heads=0, use_2bit_qat=False, tp_world_size=tp_world_size,
    )


def tiny_config(native: bool, vocab: int = 512) -> SiliconNativeConfig:
    base = dict(vocab_size=vocab, hidden_size=128, intermediate_size=256, num_heads=2, num_kv_heads=1, head_dim=64)
    if native:
        return SiliconNativeConfig(**base, num_prelude_layers=1, num_core_layers=2, core_loops=3, num_coda_layers=1,
                                   parallel_block=True, sync_every=2, mtp_heads=4, use_2bit_qat=True)
    return SiliconNativeConfig(**base, num_prelude_layers=8, num_core_layers=0, core_loops=1, num_coda_layers=0,
                               parallel_block=False, sync_every=1, mtp_heads=0, use_2bit_qat=False)


def param_report(model: SiliconNativeLM) -> dict[str, Any]:
    cfg = model.cfg
    n_total = sum(int(v.size) for _, v in tree_flatten(model.parameters()))
    core = sum(int(v.size) for blk in model.core for _, v in tree_flatten(blk.parameters()))
    blocks = sum(int(v.size) for blk in list(model.prelude) + list(model.core) + list(model.coda)
                 for _, v in tree_flatten(blk.parameters()))
    effective = n_total + core * (cfg.core_loops - 1)
    return {
        "physical_params_m": round(n_total / 1e6, 2),
        "effective_params_m": round(effective / 1e6, 2),
        "block_params_m": round(blocks / 1e6, 2),
        "core_params_m": round(core / 1e6, 2),
        "core_bf16_mb": round(core * 2 / 1e6, 2),
        "core_2bit_mb": round(core * 2.5 / 8 / 1e6, 2),
        "physical_layers": model.physical_layers,
        "effective_depth": model.effective_depth,
        "tp2_rdma_collectives_per_forward": rdma_collectives_per_forward(cfg),
    }


def rdma_collectives_per_forward(cfg: SiliconNativeConfig) -> int:
    depth = cfg.num_prelude_layers + cfg.num_core_layers * cfg.core_loops + cfg.num_coda_layers
    if cfg.parallel_block:
        stride = max(1, cfg.sync_every)
        return sum(1 for i in range(depth) if ((i + 1) % stride == 0) or i == depth - 1)
    return 2 * depth


# =============================================================================
# 3. Decode utilities: baked 2-bit weights, greedy, lossless MTP parity
# =============================================================================
def bake_qat_weights(model: SiliconNativeLM) -> int:
    """Replace every QAT weight by its exact 2-bit dequantized value (inference == QAT forward)."""
    n = 0
    for _, m in model.named_modules():
        if isinstance(m, QATLinear) and m.use_2bit_qat:
            m.weight = _ste_2bit_quant(m.weight)
            m.use_2bit_qat = False
            n += 1
    mx.eval(model.parameters())
    return n


def greedy_decode(model: SiliconNativeLM, prompt_ids: list[int], max_new_tokens: int) -> tuple[list[int], dict[str, float]]:
    caches = model.make_caches()
    t0 = time.perf_counter()
    h = model.forward_hidden(mx.array([prompt_ids], dtype=mx.int32), caches=caches)
    tok = int(mx.argmax(model.lm_head(h[:, -1:, :]), axis=-1).item())
    t_pre = time.perf_counter() - t0
    out = [tok]
    t1 = time.perf_counter()
    while len(out) < max_new_tokens:
        h = model.forward_hidden(mx.array([[out[-1]]], dtype=mx.int32), caches=caches)
        out.append(int(mx.argmax(model.lm_head(h), axis=-1).item()))
    dt = time.perf_counter() - t1
    return out, {"prefill_sec": round(t_pre, 4), "decode_sec": round(dt, 4),
                 "decode_tps": round((len(out) - 1) / max(1e-6, dt), 2)}


def mtp_parity(model: SiliconNativeLM, prompt_ids: list[int], max_new_tokens: int) -> dict[str, Any]:
    ref, st_g = greedy_decode(model, prompt_ids, max_new_tokens)
    mtp, st_m = model.generate_native_mtp(prompt_ids, max_new_tokens=max_new_tokens)
    match = next((i for i, (a, b) in enumerate(zip(ref, mtp)) if a != b), min(len(ref), len(mtp)))
    return {
        "greedy_tokens": ref, "mtp_tokens": mtp,
        "exact_lossless_parity": bool(ref == mtp),
        "prefix_match_tokens": int(match),
        "greedy_decode_tps": st_g["decode_tps"],
        "mtp_decode_tps": st_m["decode_tps"],
        "mtp_tok_per_sweep": st_m["tok_per_sweep"],
        "mtp_speedup": round(st_m["decode_tps"] / max(1e-6, st_g["decode_tps"]), 3),
    }


# =============================================================================
# 4. Training (1-node or 2-node DDP over jaccl / 3x TB5 RDMA)
# =============================================================================
def allreduce_grads(grads: Any, group: Any, world: int) -> tuple[Any, float, int]:
    flat = tree_flatten(grads)
    keys = [k for k, _ in flat]
    shapes = [v.shape for _, v in flat]
    sizes = [int(v.size) for _, v in flat]
    packed = mx.concatenate([v.reshape(-1).astype(mx.float32) for _, v in flat])
    mx.eval(packed)
    t0 = time.perf_counter()
    red = mx.distributed.all_sum(packed, group=group) * (1.0 / world)
    mx.eval(red)
    dt = time.perf_counter() - t0
    out, off = [], 0
    for k, sh, sz in zip(keys, shapes, sizes):
        out.append((k, red[off : off + sz].reshape(sh)))
        off += sz
    return tree_unflatten(out), dt, int(packed.nbytes)


def eval_heldout(model: SiliconNativeLM, val: np.ndarray, seq: int, max_windows: int, group: Any, rank: int,
                 world: int, batch: int = 16) -> dict[str, float]:
    n_win = min(max_windows, (len(val) - 1) // seq)
    idx = list(range(rank, n_win, world))
    nll = 0.0
    cnt = 0
    for i in range(0, len(idx), batch):
        rows = [val[j * seq : j * seq + seq + 1] for j in idx[i : i + batch]]
        arr = mx.array(np.stack(rows))
        logits = model(arr[:, :-1])
        l = nn.losses.cross_entropy(logits.astype(mx.float32), arr[:, 1:], reduction="sum")
        nll += float(l.item())
        cnt += int(arr[:, 1:].size)
    tot = mx.array([nll, float(cnt)])
    if group is not None and world > 1:
        tot = mx.distributed.all_sum(tot, group=group, stream=mx.cpu)
    nll_s, cnt_s = (float(x) for x in tot.tolist())
    mean = nll_s / max(1.0, cnt_s)
    return {"heldout_nll": round(mean, 4), "heldout_ppl": round(math.exp(mean), 3), "heldout_tokens": int(cnt_s)}


def train_arm(arm: str, corpus: dict[str, Any], steps: int, batch: int, seq: int, lr: float, group: Any,
              rank: int, world: int, eval_windows: int, seed: int = 0, tiny: bool = False,
              decode_tokens: int = 96) -> dict[str, Any]:
    V = int(len(corpus["compact_to_bpe"]))
    cfg = tiny_config(arm == "native", V) if tiny else (native_config(V) if arm == "native" else baseline_config(V))
    mx.random.seed(seed)  # identical init on every rank
    model = SiliconNativeLM(cfg)
    mx.eval(model.parameters())
    prep = param_report(model)

    warm = max(1, min(50, steps // 10))
    sched = optim.join_schedules(
        [optim.linear_schedule(lr * 0.01, lr, warm), optim.cosine_decay(lr, max(1, steps - warm), lr * 0.1)], [warm])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.1, betas=[0.9, 0.95])

    def loss_fn(m, b):
        tot, main = m.loss_with_mtp(b, mtp_weight=0.35)
        return tot, main

    vg = nn.value_and_grad(model, loss_fn)
    train = corpus["train"]
    rng = np.random.default_rng(1000 + seed * 7919 + rank)  # same stream for both arms, rank-disjoint

    def batch_np():
        st = rng.integers(0, len(train) - seq - 2, size=batch)
        return np.stack([train[s : s + seq + 1] for s in st])

    def step(b):
        (tot, main), g = vg(model, mx.array(b))
        mx.eval(tot, main, g)
        sync, nbytes = 0.0, 0
        if world > 1:
            g, sync, nbytes = allreduce_grads(g, group, world)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
        return float(main.item()), sync, nbytes

    step(batch_np())  # warmup / compile (counted in tokens? no: excluded from timing, included in budget)
    if group is not None and world > 1:
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=group, stream=mx.cpu))
    losses, syncs = [], []
    nbytes = 0
    t0 = time.perf_counter()
    for i in range(steps - 1):
        l, s, nb = step(batch_np())
        losses.append(l); syncs.append(s); nbytes = nb
        if rank == 0 and (i % 50 == 0 or i == steps - 2):
            print(f"    [{arm}] step {i + 2}/{steps} loss={l:.4f}", flush=True)
    mx.synchronize()
    train_sec = time.perf_counter() - t0
    toks_node = (steps - 1) * batch * seq
    ev = eval_heldout(model, corpus["val"], seq, eval_windows, group, rank, world)

    res: dict[str, Any] = {
        "arm": arm, **prep,
        "world_size": world, "steps": steps, "batch_per_node": batch, "seq_len": seq,
        "global_batch_tokens": batch * seq * world,
        "total_train_tokens": steps * batch * seq * world,
        "train_sec_timed": round(train_sec, 2),
        "node_train_tok_per_sec": round(toks_node / train_sec, 1),
        "cluster_train_tok_per_sec": round(toks_node * world / train_sec, 1),
        "grad_bucket_mib": round(nbytes / 2 ** 20, 2),
        "mean_allreduce_ms": round(1000.0 * float(np.mean(syncs)), 3) if world > 1 else 0.0,
        "allreduce_pct_of_step": round(100.0 * sum(syncs) / max(1e-9, train_sec), 2) if world > 1 else 0.0,
        "train_loss_first": round(losses[0], 4) if losses else None,
        "train_loss_last20_mean": round(float(np.mean(losses[-20:])), 4) if losses else None,
        **ev,
    }
    # Decode on every rank (identical replicas after DDP) -> no idle-rank RDMA waits
    if arm == "native":
        n_baked = bake_qat_weights(model)
        res["baked_2bit_qat_linears"] = n_baked
        prompts = _decode_prompts(corpus)
        rows = []
        for p in prompts:
            r = mtp_parity(model, p, decode_tokens)
            rows.append(r)
        res["mtp4_decode"] = {
            "prompts": len(rows),
            "all_exact_lossless": all(r["exact_lossless_parity"] for r in rows),
            "min_prefix_match": min(r["prefix_match_tokens"] for r in rows),
            "mean_greedy_tps": round(float(np.mean([r["greedy_decode_tps"] for r in rows])), 2),
            "mean_mtp_tps": round(float(np.mean([r["mtp_decode_tps"] for r in rows])), 2),
            "mean_tok_per_sweep": round(float(np.mean([r["mtp_tok_per_sweep"] for r in rows])), 3),
            "rows": rows,
        }
        res["mtp4_decode"]["speedup"] = round(res["mtp4_decode"]["mean_mtp_tps"] / max(1e-6, res["mtp4_decode"]["mean_greedy_tps"]), 3)
    else:
        prompts = _decode_prompts(corpus)
        g_rows = [greedy_decode(model, p, decode_tokens) for p in prompts]
        res["greedy_decode"] = {"mean_tps": round(float(np.mean([s["decode_tps"] for _, s in g_rows])), 2),
                                "rows": [{"greedy_tokens": t} for t, _ in g_rows]}
    del model, opt
    mx.clear_cache()
    return res


def _decode_prompts(corpus: dict[str, Any], n: int = 3, length: int = 48) -> list[list[int]]:
    val = corpus["val"]
    rng = np.random.default_rng(99)
    out = []
    for s in rng.integers(0, len(val) - length - 1, size=n):
        out.append([int(t) for t in val[s : s + length]])
    return out


def tp2_barrier_bench(group: Any, rank: int, V: int, ctx: int = 256, steps: int = 48) -> dict[str, Any]:
    """Live TP=2 decode-step latency (random weights) for both block designs + RDMA collective counts."""
    out = {}
    for arm, mk in (("native_parallel_sync2", native_config), ("baseline_sequential", baseline_config)):
        cfg = mk(V, tp_world_size=2)
        cfg.mtp_heads = 0
        cfg.use_2bit_qat = False
        mx.random.seed(5 + rank)
        m = SiliconNativeLM(cfg)
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        caches = m.make_caches()
        mx.eval(m.forward_hidden(mx.zeros((1, ctx), dtype=mx.int32), caches=caches, tp_group=group))
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=group, stream=mx.cpu))
        tok = mx.array([[3]], dtype=mx.int32)
        for _ in range(4):
            mx.eval(m.forward_hidden(tok, caches=caches, tp_group=group))
        t0 = time.perf_counter()
        for _ in range(steps):
            mx.eval(m.forward_hidden(tok, caches=caches, tp_group=group))
        dt = (time.perf_counter() - t0) / steps
        out[arm] = {"decode_step_ms": round(dt * 1000.0, 3), "rdma_collectives_per_step": rdma_collectives_per_forward(cfg),
                    "effective_depth": m.effective_depth}
        del m, caches
        mx.clear_cache()
    a, b = out["native_parallel_sync2"], out["baseline_sequential"]
    out["collective_reduction_x"] = round(b["rdma_collectives_per_step"] / a["rdma_collectives_per_step"], 2)
    out["step_latency_speedup_x"] = round(b["decode_step_ms"] / max(1e-9, a["decode_step_ms"]), 3)
    return out


def worker(corpus_path: str, mode: str, steps: int, batch: int, seq: int, lr: float, eval_windows: int,
           arms: list[str]) -> dict[str, Any]:
    corpus = load_corpus(Path(corpus_path))
    if mode == "ddp":
        group = mx.distributed.init(strict=True, backend="jaccl")
        rank, world = group.rank(), group.size()
    else:
        group, rank, world = None, 0, 1
    out: dict[str, Any] = {"rank": rank, "mode": mode, "corpus": corpus["stats"], "arms": {}}
    for arm in arms:
        out["arms"][arm] = train_arm(arm, corpus, steps, batch, seq, lr, group, rank, world, eval_windows)
    if mode == "ddp":
        out["tp2_barrier_bench"] = tp2_barrier_bench(group, rank, int(len(corpus["compact_to_bpe"])))
        mx.eval(mx.distributed.all_sum(mx.array(1.0), group=group, stream=mx.cpu))
    print("BPE_TRAIN_JSON:" + json.dumps(out), flush=True)
    return out


# =============================================================================
# 5. Orchestration
# =============================================================================
def _decode_samples(rank0: dict[str, Any], compact_to_bpe: np.ndarray) -> dict[str, Any]:
    tok = load_bpe_tokenizer()
    vocab = CompactBPEVocab(compact_to_bpe)
    corpus_prompts = None
    samples = {}
    nat = rank0["arms"].get("native", {}).get("mtp4_decode")
    if nat:
        samples["native_mtp4"] = [tok.decode(vocab.decode_to_bpe(r["mtp_tokens"])) for r in nat["rows"]]
    base = rank0["arms"].get("baseline", {}).get("greedy_decode")
    if base:
        samples["baseline_greedy"] = [tok.decode(vocab.decode_to_bpe(r["greedy_tokens"])) for r in base["rows"]]
    return samples


def _strip_tokens(arm: dict[str, Any]) -> dict[str, Any]:
    a = json.loads(json.dumps(arm))
    for k in ("mtp4_decode", "greedy_decode"):
        if k in a:
            for r in a[k]["rows"]:
                r.pop("greedy_tokens", None); r.pop("mtp_tokens", None)
    return a


def run_full(steps: int, batch: int, seq: int, lr: float, eval_windows: int, single_steps: int) -> dict[str, Any]:
    from benchmark_uma_256gb import launch_2node

    from benchmark_3xtb5_hillclimb import STUDIO2_SSH

    corpus = build_corpus_arrays()
    tmp = Path("/tmp/snlm_bpe_corpus.npz")
    save_corpus(tmp, corpus)
    subprocess.run(["scp", "-q", str(tmp), f"{STUDIO2_SSH}:{tmp}"], check=True)
    print(f"[bpe] corpus: {corpus['stats']}", flush=True)

    # 1-node reference throughput (same per-node batch) for scaling efficiency
    single = worker(str(tmp), "single", single_steps, batch, seq, lr, 64, ["native", "baseline"])
    # 2-node DDP over 3x TB5 (jaccl RDMA)
    ranks = launch_2node(["train_silicon_native_bpe.py", "--worker", "--corpus", str(tmp), "--steps", str(steps),
                          "--batch", str(batch), "--seq", str(seq), "--lr", str(lr), "--eval-windows", str(eval_windows)],
                         port=33490, prefix="BPE_TRAIN_JSON:", extra_files=[Path(__file__).resolve()])
    r0 = ranks[0]
    arms = {}
    for arm, a in r0["arms"].items():
        s = single["arms"][arm]
        scale = a["cluster_train_tok_per_sec"] / max(1e-9, s["node_train_tok_per_sec"])
        arms[arm] = {**_strip_tokens(a), "single_node_tok_per_sec": s["node_train_tok_per_sec"],
                     "scaling_factor_2n": round(scale, 3), "scaling_efficiency_pct": round(50.0 * scale, 1),
                     "rank1_heldout_ppl": ranks[1]["arms"][arm]["heldout_ppl"]}
    payload = {
        "corpus": r0["corpus"],
        "tokenizer": "Qwen3 byte-level BPE (Qwen3-0.6B-4bit tokenizer) + compact frequency-mapped vocab",
        "fabric": "2x M5 Max, MLX jaccl RDMA over 3x Thunderbolt 5",
        "arms": arms,
        "native_vs_baseline_ppl_ratio": round(arms["native"]["heldout_ppl"] / arms["baseline"]["heldout_ppl"], 3),
        "native_vs_baseline_train_tps_ratio": round(arms["native"]["cluster_train_tok_per_sec"] / arms["baseline"]["cluster_train_tok_per_sec"], 3),
        "tp2_barrier_bench": r0.get("tp2_barrier_bench"),
        "samples": _decode_samples(r0, corpus["compact_to_bpe"]),
        "single_node_reference": {k: {kk: v[kk] for kk in ("node_train_tok_per_sec", "heldout_ppl", "steps")} for k, v in single["arms"].items()},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    rep["bpe_silicon_native_2node_pretraining"] = payload
    rep["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    REPORT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    tmp.unlink(missing_ok=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["full", "local"])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--single-steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-windows", type=int, default=256)
    ap.add_argument("--arms", default="native,baseline")
    args = ap.parse_args()
    if args.worker:
        worker(args.corpus, "ddp", args.steps, args.batch, args.seq, args.lr, args.eval_windows, args.arms.split(","))
        return
    if args.mode == "local":
        corpus = build_corpus_arrays()
        tmp = Path(tempfile.gettempdir()) / "snlm_bpe_corpus_local.npz"
        save_corpus(tmp, corpus)
        print(json.dumps(corpus["stats"]), flush=True)
        out = worker(str(tmp), "single", args.steps, args.batch, args.seq, args.lr, args.eval_windows, args.arms.split(","))
        print(json.dumps(_decode_samples(out, corpus["compact_to_bpe"]), indent=1)[:3000])
        return
    run_full(args.steps, args.batch, args.seq, args.lr, args.eval_windows, args.single_steps)


if __name__ == "__main__":
    main()
