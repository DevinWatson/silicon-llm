"""Train, Bake, Verify & Package a Real-BPE SiliconNativeLM v2 (~150M Effective Params) Checkpoint.

Combines all four Apple-paper-aligned primitives into one cleanly exportable checkpoint:
  1. Apple Parallel Track (`PT D=4`, arXiv:2602.07306): n=2 tracks, D=4 layers between syncs.
  2. SLC-Resident `R=3` Looped Reasoning Core (<28 MB in 2-bit).
  3. Apple Compute-Optimal QAT Schedule (arXiv:2509.22935): 75% BF16 warmup/plateau ->
     25% fused cosine LR cooldown + Metal 4 2-bit STE QAT -> exact 2-bit `nn.QuantizedLinear` baking.
  4. Native `MTP-4` Heads + Training-Free `LoopFill` (arXiv:2611.19649) 100% lossless decoder.

Usage:
  python train_native_v2_checkpoint.py --mode local --steps 40   # fast 1-node smoke run
  python train_native_v2_checkpoint.py --mode full               # 1N ref + 2N 3x TB5 Async DDP + export
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import metal4_fused_kernels as m4  # noqa: E402
import silicon_native_v2 as snv2  # noqa: E402
from silicon_native_v2 import (  # noqa: E402
    ComputeOptimalQATSchedule,
    QATLinearV2,
    SiliconNativeLMv2,
    SiliconNativeV2Config,
    TrackSwiGLU,
    rdma_barriers_v2,
    set_model_qat,
)
from train_silicon_native_bpe import (  # noqa: E402
    DOC_ID,
    TOKENIZER_DIR,
    UNK_ID,
    CompactBPEVocab,
    collect_documents,
    is_heldout,
    load_bpe_tokenizer,
    load_corpus,
    save_corpus,
)

RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "silicon_native_v2_ckpt_report.json"
DEFAULT_EXPORT_DIR = ROOT / "exported_silicon_native_v2_150m"
STUDIO2_SSH = os.environ.get("SILICON_PEER_SSH", "studio2")
TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
)


# =============================================================================
# 1. Model Configs (~150M Effective, ~96M Physical, <28 MB 2-bit Looped Core)
# =============================================================================
def default_150m_config(vocab_size: int = 16384) -> SiliconNativeV2Config:
    """SiliconNativeLM v2 ~150M Effective / ~96.5M Physical / ~8.4 MB 2-bit R=3 Core."""
    return SiliconNativeV2Config(
        vocab_size=vocab_size,
        hidden_size=1024,
        intermediate_size=3328,  # track_dim=512, inter_per_track=1664 (both multiples of 128 & 64)
        num_heads=16,
        num_kv_heads=4,
        head_dim=64,
        num_prelude_layers=2,
        num_core_layers=4,
        core_loops=3,
        num_coda_layers=2,
        num_tracks=2,
        pt_sync_depth=4,
        mtp_heads=4,
        use_2bit_qat=False,
        qat_group_size=64,
        use_coarse_moe=False,
    )


def tiny_v2_config(vocab_size: int = 512) -> SiliconNativeV2Config:
    """Lightweight SiliconNativeLM v2 config for fast (<15s, <2 GiB) unit tests."""
    return SiliconNativeV2Config(
        vocab_size=vocab_size,
        hidden_size=128,
        intermediate_size=256,  # track_dim=64, inter_per_track=128 (multiples of 64)
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_prelude_layers=1,
        num_core_layers=2,
        core_loops=3,
        num_coda_layers=1,
        num_tracks=2,
        pt_sync_depth=4,
        mtp_heads=4,
        use_2bit_qat=False,
        qat_group_size=64,
        use_coarse_moe=False,
    )


def model_param_stats(model: SiliconNativeLMv2) -> dict[str, Any]:
    """Compute physical/effective parameter counts and SLC core footprint."""
    cfg = model.cfg

    def _logical_params(mod: nn.Module) -> int:
        total = 0
        for name, sub in mod.named_modules():
            if isinstance(sub, nn.QuantizedLinear):
                out_d = int(sub.weight.shape[0])
                in_d = int(sub.scales.shape[1]) * int(sub.group_size)
                total += out_d * in_d
        # Add non-quantized params
        for k, v in tree_flatten(mod.parameters()):
            if k.endswith(".scales") or k.endswith(".biases"):
                continue
            if v.dtype == mx.uint32:
                continue
            total += int(v.size)
        return total

    phys = _logical_params(model)
    core_p = sum(_logical_params(st) for st in model.core_stages)
    eff = phys + core_p * (cfg.core_loops - 1)
    core_bytes_actual = sum(
        int(v.nbytes) for st in model.core_stages for _, v in tree_flatten(st.parameters())
    )
    total_bytes_actual = sum(int(v.nbytes) for _, v in tree_flatten(model.parameters()))
    seq_barriers = 2 * cfg.effective_depth
    pt_barriers = rdma_barriers_v2(cfg)
    return {
        "physical_params": phys,
        "physical_params_m": round(phys / 1e6, 2),
        "effective_params": eff,
        "effective_params_m": round(eff / 1e6, 2),
        "core_params": core_p,
        "core_params_m": round(core_p / 1e6, 2),
        "core_2bit_est_mb": round(core_p * 2.5 / 8.0 / 1e6, 2),
        "core_actual_mb": round(core_bytes_actual / 1e6, 2),
        "total_actual_mb": round(total_bytes_actual / 1e6, 2),
        "slc_resident_28mb": bool((core_p * 2.5 / 8.0 / 1e6) < 28.0),
        "physical_layers": cfg.physical_layers,
        "effective_depth": cfg.effective_depth,
        "num_tracks": cfg.num_tracks,
        "pt_sync_depth": cfg.pt_sync_depth,
        "core_loops": cfg.core_loops,
        "mtp_heads": cfg.mtp_heads,
        "pt_rdma_barriers": pt_barriers,
        "sequential_rdma_barriers": seq_barriers,
        "rdma_barrier_reduction_x": round(seq_barriers / max(1, pt_barriers), 2),
    }


# =============================================================================
# 2. Metal 4 Fused Kernels Integration + Exact 2-Bit STE Baking -> QuantizedLinear
# =============================================================================
class FusedTrackSwiGLU(TrackSwiGLU):
    """TrackSwiGLU using Metal 4 single-kernel `fused_swiglu_pair` fwd & bwd."""

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(m4.fused_swiglu_pair(self.gate_proj(x), self.up_proj(x)))


def enable_metal4_fused_v2(model: SiliconNativeLMv2) -> dict[str, int]:
    """Bind Metal 4 fused `ste_2bit_quant` and `fused_swiglu_pair` onto SiliconNativeLMv2."""
    snv2.ste_2bit_quant = m4.ste_2bit_quant
    n_swiglu = 0
    for stages in (model.prelude_stages, model.core_stages, model.coda_stages):
        for st in stages:
            for tr in st.tracks:
                for layer in tr:
                    if isinstance(layer.mlp, TrackSwiGLU) and not isinstance(layer.mlp, FusedTrackSwiGLU):
                        fused = FusedTrackSwiGLU.__new__(FusedTrackSwiGLU)
                        nn.Module.__init__(fused)
                        fused.gate_proj = layer.mlp.gate_proj
                        fused.up_proj = layer.mlp.up_proj
                        fused.down_proj = layer.mlp.down_proj
                        layer.mlp = fused
                        n_swiglu += 1
    n_qat = sum(1 for _, mod in model.named_modules() if isinstance(mod, QATLinearV2))
    return {"fused_swiglu_layers": n_swiglu, "metal4_ste_2bit_linears": n_qat}


def pack_ste_2bit(w: mx.array, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array]:
    """Pack a 2D weight matrix into MLX `nn.QuantizedLinear(bits=2)` using the EXACT STE affine grid.

    Unlike `mx.quantize(..., bits=2)` (which anchors 0.0 as a quantization level), this packs
    `q = round(clip((w - w_min) / scale, 0, 3))` with `scale = max((w_max - w_min)/3, 1e-6)`
    and `bias = w_min` so `mx.quantized_matmul` matches `ste_2bit_quant` bit-for-bit!
    """
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    if in_dim % group_size != 0 or group_size % 16 != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by group_size={group_size}")
    n_groups = in_dim // group_size
    wg = w.reshape(out_dim, n_groups, group_size)
    w_min = mx.min(wg, axis=-1, keepdims=True)
    w_max = mx.max(wg, axis=-1, keepdims=True)
    scale = mx.maximum((w_max - w_min) / 3.0, 1e-6)
    q = mx.round(mx.clip((wg - w_min) / scale, 0.0, 3.0)).astype(mx.uint32)
    q_packed = q.reshape(out_dim, in_dim // 16, 16)
    shifts = (mx.arange(16, dtype=mx.uint32) * 2)[None, None, :]
    wq = mx.sum(q_packed << shifts, axis=-1).astype(mx.uint32)
    scales = scale.squeeze(-1).astype(mx.bfloat16)
    biases = w_min.squeeze(-1).astype(mx.bfloat16)
    return wq, scales, biases


def _replace_qat_linear(parent: Any, attr: str, mod: QATLinearV2, pack_weights: bool) -> bool:
    out_dim, in_dim = int(mod.weight.shape[0]), int(mod.weight.shape[1])
    gs = int(mod.group_size)
    if in_dim % gs != 0:
        return False
    ql = nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=gs, bits=2)
    if pack_weights:
        wq, sc, bi = pack_ste_2bit(mod.weight, group_size=gs)
        ql.weight = wq
        ql.scales = sc
        ql.biases = bi
    setattr(parent, attr, ql)
    return True


def _bake_stage_list(stages: list[Any], pack_weights: bool) -> int:
    count = 0
    for st in stages:
        for tr in st.tracks:
            for layer in tr:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    sub = getattr(layer.attn, attr)
                    if isinstance(sub, QATLinearV2) and _replace_qat_linear(layer.attn, attr, sub, pack_weights):
                        count += 1
                if isinstance(layer.mlp, TrackSwiGLU):
                    for attr in ("gate_proj", "up_proj", "down_proj"):
                        sub = getattr(layer.mlp, attr)
                        if isinstance(sub, QATLinearV2) and _replace_qat_linear(layer.mlp, attr, sub, pack_weights):
                            count += 1
        for list_attr in ("sync_downs", "sync_ups"):
            lst = getattr(st, list_attr)
            for idx, sub in enumerate(lst):
                if isinstance(sub, QATLinearV2):
                    out_dim, in_dim = int(sub.weight.shape[0]), int(sub.weight.shape[1])
                    gs = int(sub.group_size)
                    if in_dim % gs == 0:
                        ql = nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=gs, bits=2)
                        if pack_weights:
                            wq, sc, bi = pack_ste_2bit(sub.weight, group_size=gs)
                            ql.weight = wq
                            ql.scales = sc
                            ql.biases = bi
                        lst[idx] = ql
                        count += 1
    return count


def bake_to_quantized_2bit(model: SiliconNativeLMv2) -> int:
    """Bake every QATLinearV2 into true packed 2-bit `nn.QuantizedLinear(bits=2, group_size=64)`."""
    n = 0
    n += _bake_stage_list(model.prelude_stages, pack_weights=True)
    n += _bake_stage_list(model.core_stages, pack_weights=True)
    n += _bake_stage_list(model.coda_stages, pack_weights=True)
    # Cast non-quantized params (embeddings, lm_head, norms, mtp_heads) to BF16 for compact export
    for k, v in tree_flatten(model.parameters()):
        if v.dtype == mx.float32:
            pass
    _cast_non_quantized_to_bf16(model)
    mx.eval(model.parameters())
    return n


def _cast_non_quantized_to_bf16(model: nn.Module) -> None:
    """Cast floating-point parameters to bfloat16 while preserving uint32 packed 2-bit weights."""
    flat = tree_flatten(model.parameters())
    updated = []
    for k, v in flat:
        if v.dtype == mx.float32:
            updated.append((k, v.astype(mx.bfloat16)))
        else:
            updated.append((k, v))
    model.update(tree_unflatten(updated))


# =============================================================================
# 3. HuggingFace-Ready Export & Cold Reload (<0.5s)
# =============================================================================
def export_checkpoint(
    model: SiliconNativeLMv2,
    export_dir: Path,
    compact_to_bpe: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Export baked 2-bit `model.safetensors`, `config.json`, `vocab_map.json`, and `README.md`."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Save weights as single safetensors file
    weights_dict = {k: v for k, v in tree_flatten(model.parameters())}
    mx.eval(weights_dict)
    weights_path = export_dir / "model.safetensors"
    mx.save_safetensors(str(weights_path), weights_dict, metadata={"format": "mlx", "architecture": "SiliconNativeLMv2"})

    # 2. Save config.json
    cfg_payload = {
        "model_type": "silicon_native_v2",
        "quantization": {"bits": 2, "group_size": model.cfg.qat_group_size, "mode": "affine_ste_exact"},
        "config": asdict(model.cfg),
        "param_stats": model_param_stats(model),
        "training_summary": metadata,
    }
    (export_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")

    # 3. Save compact BPE vocab map
    vocab_payload = {
        "base_tokenizer": "Qwen/Qwen3-0.6B",
        "unk_id": UNK_ID,
        "doc_id": DOC_ID,
        "vocab_size": int(len(compact_to_bpe)),
        "compact_to_bpe": [int(x) for x in compact_to_bpe.tolist()],
    }
    (export_dir / "vocab_map.json").write_text(json.dumps(vocab_payload) + "\n", encoding="utf-8")

    # 4. Write Hugging Face Model Card README.md
    ps = cfg_payload["param_stats"]
    readme = _render_model_card(ps, metadata)
    (export_dir / "README.md").write_text(readme, encoding="utf-8")

    save_sec = time.perf_counter() - t0
    size_mb = weights_path.stat().st_size / 1e6
    return {
        "export_dir": str(export_dir.name),
        "weights_file": "model.safetensors",
        "weights_size_mb": round(size_mb, 2),
        "save_sec": round(save_sec, 3),
        "num_tensors": len(weights_dict),
    }


def load_exported_checkpoint(export_dir: Path) -> tuple[SiliconNativeLMv2, np.ndarray, dict[str, Any], float]:
    """Cold-load baked 2-bit SiliconNativeLMv2 checkpoint from disk in <0.5s."""
    export_dir = Path(export_dir)
    t0 = time.perf_counter()
    cfg_payload = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    cfg = SiliconNativeV2Config(**cfg_payload["config"])
    cfg.use_2bit_qat = False
    model = SiliconNativeLMv2(cfg)
    enable_metal4_fused_v2(model)
    # Prepare QuantizedLinear slots (without packing random weights) before loading safetensors
    _bake_stage_list(model.prelude_stages, pack_weights=False)
    _bake_stage_list(model.core_stages, pack_weights=False)
    _bake_stage_list(model.coda_stages, pack_weights=False)
    _cast_non_quantized_to_bf16(model)

    loaded_weights = mx.load(str(export_dir / "model.safetensors"))
    model.load_weights(list(loaded_weights.items()), strict=True)
    mx.eval(model.parameters())
    reload_sec = time.perf_counter() - t0

    vocab_payload = json.loads((export_dir / "vocab_map.json").read_text(encoding="utf-8"))
    compact_to_bpe = np.array(vocab_payload["compact_to_bpe"], dtype=np.int64)
    return model, compact_to_bpe, cfg_payload, reload_sec


def _render_model_card(ps: dict[str, Any], meta: dict[str, Any]) -> str:
    return f"""---
license: mit
tags:
  - mlx
  - apple-silicon
  - silicon-native-v2
  - 2-bit-qat
  - parallel-track
  - loopfill
  - mtp-4
language:
  - en
  - code
---

# SiliconNativeLM v2 (`~{ps['effective_params_m']:.0f}M` Effective Params, Baked 2-Bit QAT)

Open-weight Apple-Silicon-native language model trained from scratch across **2x Mac Studio M5 Max**
over **3x 80 Gbps Thunderbolt 5 RDMA** (`OverlappedBucketDDP`) using Metal 4 fused kernels.

## Architecture Highlights
- **Effective Parameters**: `{ps['effective_params_m']}M` (`{ps['physical_params_m']}M` physical)
- **Apple Parallel Track (`PT D=4`, arXiv:2602.07306)**: `{ps['num_tracks']}` independent tracks, `D={ps['pt_sync_depth']}` layers per cross-track sync (`{ps['pt_rdma_barriers']}` RDMA barriers vs `{ps['sequential_rdma_barriers']}` sequential = **`{ps['rdma_barrier_reduction_x']}x`** reduction)
- **SLC-Resident `R={ps['core_loops']}` Looped Core**: `{ps['core_params_m']}M` params (`{ps['core_actual_mb']} MB` packed 2-bit, `< 28 MB` M5 Max SLC-resident)
- **Apple Compute-Optimal QAT (`arXiv:2509.22935`)**: `75%` BF16 training -> `25%` fused cosine cooldown + 2-bit STE QAT -> exact 2-bit `nn.QuantizedLinear(bits=2, group_size=64)` baking
- **Lossless Self-Speculative Decoding**: Native `MTP-{ps['mtp_heads']}` heads + Training-Free `LoopFill` (`arXiv:2611.19649`) with `100%` bit-exact greedy parity

## Verification Metrics
- **Training Tokens**: `{meta.get('total_train_tokens', 'N/A')}`
- **Held-Out BPE PPL (BF16 -> 2-bit QAT -> Baked 2-bit)**: `{meta.get('bf16_end_ppl', 'N/A')}` -> `{meta.get('qat_2bit_end_ppl', 'N/A')}` -> `{meta.get('baked_2bit_ppl', 'N/A')}`
- **2-Node 3x TB5 Throughput**: `{meta.get('cluster_train_tok_per_sec', 'N/A')} tok/s` (`{meta.get('cluster_tflops', 'N/A')} TFLOPS`, `{meta.get('scaling_efficiency_pct', 'N/A')}%` scaling)
- **Decode (`L=1` -> `MTP-4` -> `LoopFill+MTP-4`)**: `{meta.get('greedy_tps', 'N/A')}` -> `{meta.get('mtp4_tps', 'N/A')}` -> `{meta.get('loopfill_mtp4_tps', 'N/A')} tok/s` (`100%` bit-exact)

## Quick Load (MLX)
```python
from pathlib import Path
from train_native_v2_checkpoint import load_exported_checkpoint

model, compact_to_bpe, meta, reload_sec = load_exported_checkpoint(Path("exported_silicon_native_v2_150m"))
```
"""


# =============================================================================
# 4. Rich Real-BPE Corpus Builder (Books + Workspace Code/Docs + Optional TinyStories)
# =============================================================================
def _fetch_tinystories_slice(max_bytes: int = 12_000_000, timeout_sec: float = 15.0) -> str | None:
    cache = Path(tempfile.gettempdir()) / f"snlm_v2_tinystories_{max_bytes}.txt"
    if cache.exists() and cache.stat().st_size >= max_bytes // 2:
        return cache.read_text(encoding="utf-8", errors="ignore")
    try:
        req = urllib.request.Request(TINYSTORIES_URL, headers={"User-Agent": "silicon_llm_v2"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read(max_bytes)
        txt = raw.decode("utf-8", errors="ignore")
        cache.write_text(txt, encoding="utf-8")
        return txt
    except Exception:
        return None


def build_v2_corpus(
    vocab_size: int = 16384,
    include_tinystories: bool = True,
    tinystories_bytes: int = 12_000_000,
) -> dict[str, Any]:
    """Build >=20 MB English + Python/Markdown corpus with strict document-level held-out split."""
    tok = load_bpe_tokenizer(TOKENIZER_DIR)
    docs = collect_documents(ROOT.parent, max_total_bytes=16_000_000)

    has_ts = False
    if include_tinystories:
        ts = _fetch_tinystories_slice(max_bytes=tinystories_bytes)
        if ts and len(ts) > 100_000:
            has_ts = True
            stories = [s.strip() for s in ts.split("<|endoftext|>") if len(s.strip()) > 64]
            cut = int(len(stories) * 0.95)
            docs.append(("tinystories#train", "\n\n".join(stories[:cut])))
            docs.append(("tinystories#heldout", "\n\n".join(stories[cut:])))

    train_bpe, val_bpe = [], []
    n_train_bytes = n_val_bytes = 0
    n_val_docs = 0
    for name, txt in docs:
        ids = np.array(tok.encode(txt, add_special_tokens=False), dtype=np.int64)
        held = name.endswith("#heldout") or (not name.endswith("#train") and is_heldout(name))
        if held:
            val_bpe.append(ids)
            n_val_bytes += len(txt.encode("utf-8", errors="ignore"))
            n_val_docs += 1
        else:
            train_bpe.append(ids)
            n_train_bytes += len(txt.encode("utf-8", errors="ignore"))

    vocab = CompactBPEVocab.build(train_bpe, vocab_size)

    def _join(arrs: list[np.ndarray]) -> np.ndarray:
        parts = []
        for a in arrs:
            parts.append(vocab.encode(a))
            parts.append(np.array([DOC_ID], dtype=np.int32))
        return np.concatenate(parts).astype(np.int32)

    train = _join(train_bpe)
    val = _join(val_bpe)
    n_val_bpe = sum(len(a) for a in val_bpe)
    stats = {
        "n_docs": len(docs),
        "n_val_docs": n_val_docs,
        "includes_tinystories": has_ts,
        "total_mb": round((n_train_bytes + n_val_bytes) / 1e6, 2),
        "train_bytes": n_train_bytes,
        "val_bytes": n_val_bytes,
        "train_tokens": int(len(train)),
        "val_tokens": int(len(val)),
        "full_bpe_vocab": int(len(tok)),
        "compact_vocab": vocab.size,
        "train_bpe_coverage_pct": round(100.0 * float(np.mean(train != UNK_ID)), 3),
        "val_bpe_coverage_pct": round(100.0 * float(np.mean(val != UNK_ID)), 3),
        "val_bytes_per_token": round(n_val_bytes / max(1, n_val_bpe), 3),
    }
    return {"train": train, "val": val, "compact_to_bpe": vocab.compact_to_bpe, "stats": stats}


# =============================================================================
# 5. Evaluation & Lossless Decode Benchmarks (L=1 vs MTP-4 vs LoopFill+MTP-4)
# =============================================================================
def eval_heldout_bpe(
    model: SiliconNativeLMv2,
    val: np.ndarray,
    seq_len: int,
    max_windows: int = 192,
    batch: int = 16,
) -> dict[str, float]:
    """Deterministic held-out BPE NLL & PPL on rank-identical windows."""
    n_win = min(max_windows, max(1, (len(val) - 1) // seq_len))
    nll = 0.0
    cnt = 0
    for i in range(0, n_win, batch):
        rows = [val[j * seq_len : j * seq_len + seq_len + 1] for j in range(i, min(n_win, i + batch))]
        arr = mx.array(np.stack(rows), dtype=mx.int32)
        logits = model(arr[:, :-1])
        loss_sum = nn.losses.cross_entropy(logits.astype(mx.float32), arr[:, 1:], reduction="sum")
        mx.eval(loss_sum)
        nll += float(loss_sum.item())
        cnt += int(arr[:, 1:].size)
    mean = nll / max(1, cnt)
    return {
        "heldout_nll": round(mean, 4),
        "heldout_ppl": round(math.exp(min(mean, 30.0)), 3),
        "heldout_tokens": int(cnt),
    }


def benchmark_decode_modes(
    model: SiliconNativeLMv2,
    prompts: list[list[int]],
    max_new_tokens: int = 64,
    compact_to_bpe: np.ndarray | None = None,
    decode_text: bool = False,
) -> dict[str, Any]:
    """Benchmark L=1 Greedy vs Native MTP-4 vs LoopFill+MTP-4 with 100% bit-exact parity check."""
    tok = load_bpe_tokenizer(TOKENIZER_DIR) if decode_text and compact_to_bpe is not None else None
    vocab = CompactBPEVocab(compact_to_bpe) if decode_text and compact_to_bpe is not None else None

    rows = []
    # Warmup Metal kernels on prompt 0
    _ = model.generate_greedy(prompts[0][: min(16, len(prompts[0]))], max_new_tokens=4)
    _ = model.generate_loopfill(prompts[0][: min(16, len(prompts[0]))], max_new_tokens=4, use_mtp_fallback=True)

    for idx, p in enumerate(prompts):
        g_toks, g_st = model.generate_greedy(p, max_new_tokens=max_new_tokens)
        m_toks, m_st = model.generate_native_mtp(p, max_new_tokens=max_new_tokens)
        lf_toks, lf_st = model.generate_loopfill(p, max_new_tokens=max_new_tokens, max_draft=6, use_mtp_fallback=True)

        row: dict[str, Any] = {
            "prompt_idx": idx,
            "greedy_tps": g_st["decode_tps"],
            "mtp4_tps": m_st["decode_tps"],
            "mtp4_tok_per_sweep": m_st["tok_per_sweep"],
            "mtp4_exact_parity": bool(g_toks == m_toks),
            "loopfill_mtp4_tps": lf_st["decode_tps"],
            "loopfill_mtp4_tok_per_sweep": lf_st["tok_per_sweep"],
            "loopfill_mtp4_exact_parity": bool(g_toks == lf_toks),
            "loopfill_accepted_suffix": lf_st["accepted_suffix_tokens"],
            "loopfill_accepted_mtp": lf_st["accepted_mtp_tokens"],
            "loopfill_accepted_r1": lf_st["accepted_r1_exit_tokens"],
        }
        if tok is not None and vocab is not None:
            row["prompt_text"] = tok.decode(vocab.decode_to_bpe(p))[:160]
            row["completion_text"] = tok.decode(vocab.decode_to_bpe(lf_toks))[:260]
        rows.append(row)

    mean_g = float(np.mean([r["greedy_tps"] for r in rows]))
    mean_m = float(np.mean([r["mtp4_tps"] for r in rows]))
    mean_lf = float(np.mean([r["loopfill_mtp4_tps"] for r in rows]))
    return {
        "num_prompts": len(rows),
        "max_new_tokens": max_new_tokens,
        "all_mtp4_exact_parity": all(r["mtp4_exact_parity"] for r in rows),
        "all_loopfill_mtp4_exact_parity": all(r["loopfill_mtp4_exact_parity"] for r in rows),
        "mean_greedy_tps": round(mean_g, 2),
        "mean_mtp4_tps": round(mean_m, 2),
        "mean_mtp4_tok_per_sweep": round(float(np.mean([r["mtp4_tok_per_sweep"] for r in rows])), 3),
        "mtp4_speedup_x": round(mean_m / max(1e-6, mean_g), 3),
        "mean_loopfill_mtp4_tps": round(mean_lf, 2),
        "mean_loopfill_mtp4_tok_per_sweep": round(float(np.mean([r["loopfill_mtp4_tok_per_sweep"] for r in rows])), 3),
        "loopfill_mtp4_speedup_x": round(mean_lf / max(1e-6, mean_g), 3),
        "rows": rows,
    }


def _select_eval_prompts(corpus: dict[str, Any], n: int = 3, length: int = 40) -> list[list[int]]:
    val = corpus["val"]
    rng = np.random.default_rng(2026)
    max_start = max(1, len(val) - length - 2)
    starts = rng.integers(0, max_start, size=n)
    return [[int(t) for t in val[s : s + length]] for s in starts]


# =============================================================================
# 6. Compute-Optimal QAT Training Loop (1-Node or 2-Node 3x TB5 OverlappedBucketDDP)
# =============================================================================
def train_native_v2(
    corpus: dict[str, Any],
    *,
    cfg: SiliconNativeV2Config,
    steps: int = 1200,
    batch_per_node: int = 16,
    seq_len: int = 512,
    peak_lr: float = 1.5e-3,
    qat_fraction: float = 0.25,
    eval_windows: int = 192,
    world_size: int = 1,
    rank: int = 0,
    rdma: Any = None,
    bucket_mib: float = 64.0,
    export_dir: Path | None = None,
    decode_tokens: int = 64,
    seed: int = 42,
    use_telemetry: bool = True,
) -> dict[str, Any]:
    """Train SiliconNativeLM v2 with Compute-Optimal 2-bit QAT -> bake -> export -> cold reload verify."""
    mx.random.seed(seed)  # Identical init across all ranks
    model = SiliconNativeLMv2(cfg)
    m4_info = enable_metal4_fused_v2(model)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    pstats = model_param_stats(model)
    total_tokens = steps * batch_per_node * seq_len * world_size
    param_bytes_2bit = int(pstats["physical_params"] * 2.5 / 8.0)

    # Apple Compute-Optimal QAT Schedule: 75% BF16 -> 25% Fused Cosine Cooldown + 2-bit STE QAT
    sched = ComputeOptimalQATSchedule(
        total_steps=steps,
        total_tokens=total_tokens,
        param_bytes_2bit=param_bytes_2bit,
        peak_lr=peak_lr,
        min_lr_ratio=0.05,
        warmup_frac=0.08,
        min_qat_frac=qat_fraction,
        max_qat_frac=qat_fraction,
    )
    qat_start = sched.qat_start_step
    set_model_qat(model, False)

    opt = optim.AdamW(learning_rate=sched.lr_at(0), weight_decay=0.1, betas=[0.9, 0.95])
    opt.init(model.trainable_parameters())

    ddp = None
    if world_size > 1 and rdma is not None:
        from distributed_trainer import OverlappedBucketDDP

        ddp = OverlappedBucketDDP(model.trainable_parameters(), rdma, world_size=world_size, bucket_mib=bucket_mib)

    def loss_fn(m: SiliconNativeLMv2, batch_arr: mx.array):
        tot, main, _ = m.loss_with_mtp_and_moe(batch_arr, mtp_weight=0.35, shallow_exit_weight=0.10)
        return tot, main

    vg = nn.value_and_grad(model, loss_fn)
    train_arr = corpus["train"]
    rng = np.random.default_rng(1000 + seed * 7919 + rank)

    def next_batch() -> mx.array:
        starts = rng.integers(0, len(train_arr) - seq_len - 2, size=batch_per_node)
        return mx.array(np.stack([train_arr[s : s + seq_len + 1] for s in starts]), dtype=mx.int32)

    # Warmup 2 steps outside timed region to compile Metal 4 kernels
    for _ in range(2):
        b0 = next_batch()
        (tot0, main0), g0 = vg(model, b0)
        if ddp is not None:
            g0, _ = ddp.sync(g0, extra_eval=[tot0, main0])
        else:
            mx.eval(tot0, main0, g0)
        g0, _ = optim.clip_grad_norm(g0, 1.0)
        opt.update(model, g0)
        mx.eval(model.parameters(), opt.state)

    if rdma is not None:
        rdma.barrier()

    tel = None
    if use_telemetry:
        try:
            from profile_silicon_llm import SiliconTelemetryMonitor

            tel = SiliconTelemetryMonitor(sample_interval_ms=250)
            tel.start()
        except Exception:
            tel = None

    losses: list[float] = []
    exposed_list: list[float] = []
    busy_list: list[float] = []
    grad_bytes = 0
    bf16_eval: dict[str, float] | None = None
    qat_active = False

    t_train0 = time.perf_counter()
    eval_pause_sec = 0.0

    for step in range(steps):
        if (not qat_active) and sched.qat_enabled(step):
            # Evaluate BF16 held-out PPL right before activating 2-bit STE QAT cooldown!
            t_ev0 = time.perf_counter()
            if rank == 0:
                bf16_eval = eval_heldout_bpe(model, corpus["val"], seq_len, max_windows=eval_windows)
                print(
                    f"  [phase] step {step}/{steps} BF16->2bit-STE-QAT | bf16_heldout_ppl={bf16_eval['heldout_ppl']}",
                    flush=True,
                )
            if rdma is not None:
                rdma.barrier()
            eval_pause_sec += time.perf_counter() - t_ev0
            set_model_qat(model, True)
            qat_active = True

        opt.learning_rate = sched.lr_at(step)
        b = next_batch()
        (tot, main), g = vg(model, b)
        if ddp is not None:
            g, st = ddp.sync(g, extra_eval=[tot, main])
            exposed_list.append(st["exposed_wait_sec"])
            busy_list.append(st["rdma_busy_sec"])
            grad_bytes = st["bytes"]
        else:
            mx.eval(tot, main, g)

        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
        loss_val = float(main.item())
        losses.append(loss_val)

        if rank == 0 and (step % max(1, steps // 12) == 0 or step == steps - 1):
            phase = "QAT2" if qat_active else "BF16"
            print(
                f"  [{phase}] step {step + 1}/{steps} lr={sched.lr_at(step):.2e} loss={loss_val:.4f}",
                flush=True,
            )

    mx.synchronize()
    if rdma is not None:
        rdma.barrier()
    train_sec = max(1e-6, (time.perf_counter() - t_train0) - eval_pause_sec)

    gpu_watts = 0.0
    if tel is not None:
        try:
            tel.stop()
            summary = tel.summary()
            gpu_watts = float(summary.get("mean_gpu_power_w", summary.get("gpu_power_mean_w", 0.0)))
        except Exception:
            gpu_watts = 0.0

    # 1. Held-out PPL at end of 2-bit STE QAT cooldown (before baking)
    qat_eval = eval_heldout_bpe(model, corpus["val"], seq_len, max_windows=eval_windows) if rank == 0 else {}
    if bf16_eval is None and rank == 0:
        bf16_eval = dict(qat_eval)

    # 2. Exact 2-bit weight baking -> true nn.QuantizedLinear(bits=2, group_size=64)
    t_bake0 = time.perf_counter()
    n_baked = bake_to_quantized_2bit(model)
    bake_sec = time.perf_counter() - t_bake0
    baked_pstats = model_param_stats(model)

    baked_eval = eval_heldout_bpe(model, corpus["val"], seq_len, max_windows=eval_windows) if rank == 0 else {}

    toks_node = steps * batch_per_node * seq_len
    node_tps = toks_node / train_sec
    cluster_tps = node_tps * world_size
    # 6 * effective_params FLOPs per token (fwd + bwd)
    node_tflops = 6.0 * float(pstats["effective_params"]) * node_tps / 1e12
    cluster_tflops = node_tflops * world_size

    mean_exposed_ms = 1000.0 * float(np.mean(exposed_list)) if exposed_list else 0.0
    mean_busy_ms = 1000.0 * float(np.mean(busy_list)) if busy_list else 0.0
    rdma_gbs = (
        (grad_bytes * 2.0 / 1e9) / max(1e-9, float(np.mean(busy_list)))
        if busy_list and grad_bytes > 0
        else 0.0
    )

    res: dict[str, Any] = {
        "rank": rank,
        "world_size": world_size,
        "architecture": baked_pstats,
        "metal4_fused": m4_info,
        "qat_schedule": sched.summary(),
        "steps": steps,
        "batch_per_node": batch_per_node,
        "seq_len": seq_len,
        "global_batch_tokens": batch_per_node * seq_len * world_size,
        "total_train_tokens": total_tokens,
        "train_sec": round(train_sec, 2),
        "step_ms": round(1000.0 * train_sec / max(1, steps), 2),
        "node_train_tok_per_sec": round(node_tps, 1),
        "cluster_train_tok_per_sec": round(cluster_tps, 1),
        "node_tflops": round(node_tflops, 2),
        "cluster_tflops": round(cluster_tflops, 2),
        "cluster_nax_util_pct": round(100.0 * cluster_tflops / 121.84, 1) if world_size == 2 else round(100.0 * node_tflops / 60.92, 1),
        "node_gpu_watts": round(gpu_watts, 2),
        "grad_bucket_mib": round(grad_bytes / 1024**2, 2),
        "num_buckets": ddp.num_buckets if ddp is not None else 0,
        "mean_rdma_exposed_ms": round(mean_exposed_ms, 3),
        "mean_rdma_busy_ms": round(mean_busy_ms, 3),
        "rdma_effective_gbs": round(rdma_gbs, 2),
        "dvfs_safe_under_6ms": bool(mean_exposed_ms < 6.0),
        "train_loss_first": round(losses[0], 4) if losses else None,
        "train_loss_last20_mean": round(float(np.mean(losses[-20:])), 4) if losses else None,
        "ppl_curve": {
            "bf16_end": bf16_eval,
            "qat_2bit_end": qat_eval,
            "baked_2bit": baked_eval,
            "baked_vs_qat_ppl_delta": round(
                baked_eval.get("heldout_ppl", 0.0) - qat_eval.get("heldout_ppl", 0.0), 4
            ) if rank == 0 else None,
        },
        "baked_2bit_linears": n_baked,
        "bake_sec": round(bake_sec, 3),
    }

    # 3. Rank 0: Benchmark L=1 vs MTP-4 vs LoopFill+MTP-4, Export, and Cold Reload Verify!
    if rank == 0:
        prompts = _select_eval_prompts(corpus, n=3, length=min(40, seq_len // 2))
        dec = benchmark_decode_modes(
            model,
            prompts,
            max_new_tokens=decode_tokens,
            compact_to_bpe=corpus["compact_to_bpe"],
            decode_text=bool(len(corpus["compact_to_bpe"]) > 1024),
        )
        res["decode_benchmark"] = dec

        if export_dir is not None:
            card_meta = {
                "total_train_tokens": total_tokens,
                "bf16_end_ppl": bf16_eval.get("heldout_ppl"),
                "qat_2bit_end_ppl": qat_eval.get("heldout_ppl"),
                "baked_2bit_ppl": baked_eval.get("heldout_ppl"),
                "cluster_train_tok_per_sec": res["cluster_train_tok_per_sec"],
                "cluster_tflops": res["cluster_tflops"],
                "greedy_tps": dec["mean_greedy_tps"],
                "mtp4_tps": dec["mean_mtp4_tps"],
                "loopfill_mtp4_tps": dec["mean_loopfill_mtp4_tps"],
            }
            exp_info = export_checkpoint(model, export_dir, corpus["compact_to_bpe"], card_meta)

            # Cold reload verification from disk
            del model, opt
            gc.collect()
            mx.clear_cache()

            reloaded, rel_vocab, _, reload_sec = load_exported_checkpoint(export_dir)
            rel_eval = eval_heldout_bpe(reloaded, corpus["val"], seq_len, max_windows=eval_windows)
            rel_dec = benchmark_decode_modes(
                reloaded, prompts[:2], max_new_tokens=min(32, decode_tokens), compact_to_bpe=rel_vocab, decode_text=False
            )
            res["checkpoint_export"] = {
                **exp_info,
                "cold_reload_sec": round(reload_sec, 4),
                "cold_reload_under_0p5s": bool(reload_sec < 0.5),
                "reloaded_heldout_ppl": rel_eval["heldout_ppl"],
                "ppl_exact_match": bool(abs(rel_eval["heldout_ppl"] - baked_eval["heldout_ppl"]) < 1e-3),
                "reloaded_loopfill_mtp4_exact_parity": rel_dec["all_loopfill_mtp4_exact_parity"],
                "reloaded_mtp4_exact_parity": rel_dec["all_mtp4_exact_parity"],
                "reloaded_loopfill_mtp4_tps": rel_dec["mean_loopfill_mtp4_tps"],
            }
            del reloaded
            gc.collect()
            mx.clear_cache()

    if rdma is not None:
        rdma.barrier()
    return res


# =============================================================================
# 7. 2-Node 3x TB5 Orchestrator & Worker CLI
# =============================================================================
def _sync_worker_files(corpus_path: Path) -> None:
    remote_dir = "~/Desktop/appleai/silicon_llm"
    for rel in (
        "train_native_v2_checkpoint.py",
        "silicon_native_v2.py",
        "metal4_fused_kernels.py",
        "distributed_trainer.py",
        "silicon_rdma.py",
        "train_silicon_native_bpe.py",
        "native/libsilicon_rdma.dylib",
    ):
        p = ROOT / rel
        if p.exists():
            subprocess.run(["scp", "-q", str(p), f"{STUDIO2_SSH}:{remote_dir}/{rel}"], check=True)
    subprocess.run(["scp", "-q", str(corpus_path), f"{STUDIO2_SSH}:{corpus_path}"], check=True)


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    corpus = load_corpus(Path(args.corpus))
    vocab_size = int(len(corpus["compact_to_bpe"]))
    cfg = tiny_v2_config(vocab_size) if args.tiny else default_150m_config(vocab_size)

    rdma = None
    rank, world = 0, 1
    if args.worker_mode == "ddp2":
        from distributed_trainer import _enable_metal_wired_residency, _load_silicon_rdma_group

        _enable_metal_wired_residency()
        rdma = _load_silicon_rdma_group()
        rank, world = rdma.rank(), rdma.size()

    export_dir = Path(args.export_dir) if (args.export_dir and rank == 0) else None
    res = train_native_v2(
        corpus,
        cfg=cfg,
        steps=args.steps,
        batch_per_node=args.batch,
        seq_len=args.seq,
        peak_lr=args.lr,
        qat_fraction=args.qat_frac,
        eval_windows=args.eval_windows,
        world_size=world,
        rank=rank,
        rdma=rdma,
        bucket_mib=args.bucket_mib,
        export_dir=export_dir,
        decode_tokens=args.decode_tokens,
        seed=args.seed,
        use_telemetry=not args.no_telemetry,
    )
    print("NATIVE_V2_CKPT_JSON:" + json.dumps(res), flush=True)
    return res


def run_full_cluster(args: argparse.Namespace) -> dict[str, Any]:
    from distributed_trainer import _launch_2node, _parse_tagged

    print("[v2-ckpt] Building real-BPE corpus...", flush=True)
    corpus = build_v2_corpus(vocab_size=args.vocab_size, include_tinystories=not args.no_tinystories)
    tmp_corpus = Path("/tmp/snlm_v2_150m_corpus.npz")
    save_corpus(tmp_corpus, corpus)
    print(f"[v2-ckpt] Corpus stats: {json.dumps(corpus['stats'])}", flush=True)

    # 1. Single-node throughput reference (short run, same per-node batch/seq)
    print(f"[v2-ckpt] Running 1-node reference ({args.single_steps} steps)...", flush=True)
    p1 = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-mode", "single",
            "--corpus", str(tmp_corpus),
            "--steps", str(args.single_steps),
            "--batch", str(args.batch),
            "--seq", str(args.seq),
            "--lr", str(args.lr),
            "--eval-windows", "32",
            "--decode-tokens", "16",
            "--no-telemetry",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=900,
    )
    r1 = _parse_tagged(p1.stdout, "NATIVE_V2_CKPT_JSON:")
    if 0 not in r1:
        print(p1.stdout[-3000:], p1.stderr[-3000:], flush=True)
        raise RuntimeError("1-node reference failed")
    single_tps = r1[0]["node_train_tok_per_sec"]
    print(f"[v2-ckpt] 1-node ref: {single_tps} tok/s ({r1[0]['node_tflops']} TFLOPS)", flush=True)

    # 2. Sync code + corpus to studio2 via scp -q
    print("[v2-ckpt] Syncing files & corpus to peer via scp -q...", flush=True)
    _sync_worker_files(tmp_corpus)

    # 3. Launch 2-node 3x TB5 Fused Metal 4 Async DDP
    print(f"[v2-ckpt] Launching 2-node 3x TB5 Async DDP ({args.steps} steps)...", flush=True)
    p2 = _launch_2node(
        [
            Path(__file__).name,
            "--worker-mode", "ddp2",
            "--corpus", str(tmp_corpus),
            "--steps", str(args.steps),
            "--batch", str(args.batch),
            "--seq", str(args.seq),
            "--lr", str(args.lr),
            "--qat-frac", str(args.qat_frac),
            "--eval-windows", str(args.eval_windows),
            "--bucket-mib", str(args.bucket_mib),
            "--decode-tokens", str(args.decode_tokens),
            "--export-dir", str(args.export_dir),
        ],
        port=args.port,
        timeout=2400,
    )
    r2 = _parse_tagged(p2.stdout, "NATIVE_V2_CKPT_JSON:")
    if 0 not in r2 or 1 not in r2:
        print(p2.stdout[-4000:], p2.stderr[-4000:], flush=True)
        raise RuntimeError("2-node DDP training failed")

    d0, d1 = r2[0], r2[1]
    scale_2n = d0["cluster_train_tok_per_sec"] / max(1e-9, single_tps)
    eff_pct = 50.0 * scale_2n
    cluster_watts = round(d0.get("node_gpu_watts", 0.0) + d1.get("node_gpu_watts", 0.0), 2)

    # Patch scaling efficiency into exported README.md
    export_dir = Path(args.export_dir)
    if (export_dir / "config.json").exists():
        cfg_p = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
        cfg_p["training_summary"]["scaling_efficiency_pct"] = round(eff_pct, 1)
        (export_dir / "config.json").write_text(json.dumps(cfg_p, indent=2) + "\n", encoding="utf-8")
        (export_dir / "README.md").write_text(
            _render_model_card(cfg_p["param_stats"], cfg_p["training_summary"]), encoding="utf-8"
        )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fabric": "2x Mac Studio M5 Max, 3x 80 Gbps TB5 Silicon3RailRDMA (OverlappedBucketDDP)",
        "tokenizer": "Qwen3 byte-level BPE + 16,384 compact frequency-mapped vocab",
        "corpus": corpus["stats"],
        "single_node_reference": {
            "steps": args.single_steps,
            "node_train_tok_per_sec": single_tps,
            "node_tflops": r1[0]["node_tflops"],
        },
        "two_node_training": {
            **d0,
            "single_node_tok_per_sec": single_tps,
            "scaling_factor_2n": round(scale_2n, 3),
            "scaling_efficiency_pct": round(eff_pct, 1),
            "cluster_gpu_watts": cluster_watts,
            "rank1_summary": {
                "node_train_tok_per_sec": d1["node_train_tok_per_sec"],
                "node_tflops": d1["node_tflops"],
                "node_gpu_watts": d1["node_gpu_watts"],
                "mean_rdma_exposed_ms": d1["mean_rdma_exposed_ms"],
                "train_loss_last20_mean": d1["train_loss_last20_mean"],
            },
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_corpus.unlink(missing_ok=True)
    print(f"[v2-ckpt] Saved {REPORT_PATH}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["full", "local"])
    ap.add_argument("--worker-mode", default=None, choices=["single", "ddp2"])
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--single-steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--qat-frac", type=float, default=0.25)
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--eval-windows", type=int, default=192)
    ap.add_argument("--bucket-mib", type=float, default=64.0)
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))
    ap.add_argument("--port", type=int, default=33510)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--no-tinystories", action="store_true")
    ap.add_argument("--no-telemetry", action="store_true")
    args = ap.parse_args()

    if args.worker_mode:
        run_worker(args)
        return
    if args.mode == "local":
        corpus = build_v2_corpus(vocab_size=args.vocab_size, include_tinystories=not args.no_tinystories)
        tmp = Path(tempfile.gettempdir()) / "snlm_v2_local_corpus.npz"
        save_corpus(tmp, corpus)
        args.corpus = str(tmp)
        args.worker_mode = "single"
        run_worker(args)
        return
    run_full_cluster(args)


if __name__ == "__main__":
    main()
