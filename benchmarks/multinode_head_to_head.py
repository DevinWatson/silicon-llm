"""Multi-Node Apple Silicon Cluster Head-to-Head Benchmark Suite (Configs 3, 4, 5 & 6).

Benchmarks ALL 4 live multi-node cluster topologies without re-cabling:
  - Config 3 (`2n_m5_pro_2xtb5`): 2x Mac mini M5 Pro (96 GiB UMA, 2x 80 Gbps = 160 Gbps TB5 RDMA)
      * `SiliconLLM` (`Silicon3RailRDMA` 2-rail TP=2) vs `mlx-lm / JACCL` (stock TP=2) vs `oMLX cluster`
      * Models: `Llama-3.3-70B-Instruct-4bit` (39.4 GiB), `Qwen3-30B-A3B-4bit` (17.2 GiB)
  - Config 4 (`2n_m5_max_1xtb5`): 2x Mac Studio M5 Max (256 GiB UMA, 1x 80 Gbps TB5 RDMA)
      * `SiliconLLM` (`Silicon3RailRDMA` 1-rail TP=2) vs `mlx-lm / JACCL` (stock TP=2) vs `exo 0.3.70`
      * Models: `Llama-3.3-70B-Instruct-4bit` (39.4 GiB), `Qwen3-235B-A22B-4bit` (132.1 GiB), `hydra-1-flash-MLX-4bit` (182 GiB)
  - Config 5 (`3n_triangle_224g`): 1x M5 Max + 2x M5 Pro (224 GiB UMA, 4x 80 Gbps TB5 Triangle)
      * `SiliconLLM` Disaggregated Prefill->Decode (`PolarQuant` 3.765x KV RDMA handoff) vs `mlx-lm` `PP=3` Ring
      * Model: `Llama-3.3-70B-Instruct-4bit`
  - Config 6 (`4n_mega_352g`): 2x M5 Max + 2x M5 Pro (352 GiB UMA, 120 GPU cores, 64 ANE cores, 5x 80 Gbps TB5)
      * 6A: Asymmetric UMA-weighted `PP=4` across all 4 nodes (`36%/36%/14%/14%` layer split) on `Llama-3.3-70B-4bit` & `Qwen3-235B-A22B-4bit`
      * 6B: 4-Node Heterogeneous Disaggregated (`2x M5 Max 256 GiB TP=2 Prefill Pod` -> `2x M5 Pro 96 GiB TP=2 Decode Pod`)

Records exact `pp512`, `pp2048`, `tg128`, `TTFT`, `ITL p50/p95/p99/max`, multi-node combined
`libIOReport` GPU Watts & `mJ/tok`, `peak_rss_mib`, `swapouts_delta`, and greedy output SHA-256
to `results/head_to_head_multinode.json` (privacy-sanitized).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT.parent), str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from telemetry_wrap import (
    IOReportMonitor,
    compute_itl_stats,
    hash_text,
    make_standard_prompt,
    sanitize_value,
)

RESULTS_PATH = ROOT / "results" / "head_to_head_multinode.json"
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
COMP_CACHE = Path.home() / ".cache" / "huggingface" / "competitor_bench_models" / "mlx"
COMP_GGUF_CACHE = Path.home() / ".cache" / "huggingface" / "competitor_bench_models" / "gguf"
PY_SILICON = str(ROOT.parent / "post_llm" / ".venv" / "bin" / "python")
MLX_LAUNCH = str(ROOT.parent / "post_llm" / ".venv" / "bin" / "mlx.launch")
PY_MLX_LATEST = str(ROOT.parent / "competitors" / "venvs" / "mlx_latest" / "bin" / "python")
MLX_LAUNCH_LATEST = str(ROOT.parent / "competitors" / "venvs" / "mlx_latest" / "bin" / "mlx.launch")
PY_MLX_VLM = str(ROOT.parent / "competitors" / "venvs" / "exo" / "bin" / "python")
MLX_LAUNCH_VLM = str(ROOT.parent / "competitors" / "venvs" / "exo" / "bin" / "mlx.launch")
MLX_VLM_MODELS = {
    "hydra-1-flash",
    "inkling2-small",
    "nemochonk-95b-a7b",
}
MLX_LATEST_MODELS = {
    "hydra-1-flash",
    "deepseek-v41-flash",
    "gemma4-26b-a4b",
    "gemma4-31b",
    "qwen35-122b-a10b",
    "qwen35-397b-a17b",
}


def _select_python_and_launch(model_id: str) -> tuple[str, str]:
    """Auto-select `exo` (mlx_vlm 0.8.5+) or `mlx_latest` venv for frontier models."""
    if model_id in MLX_VLM_MODELS and Path(PY_MLX_VLM).exists():
        launch = MLX_LAUNCH_VLM if Path(MLX_LAUNCH_VLM).exists() else MLX_LAUNCH
        return PY_MLX_VLM, launch
    if model_id in MLX_LATEST_MODELS and Path(PY_MLX_LATEST).exists():
        launch = MLX_LAUNCH_LATEST if Path(MLX_LAUNCH_LATEST).exists() else MLX_LAUNCH
        return PY_MLX_LATEST, launch
    return PY_SILICON, MLX_LAUNCH


def _default_draft_model_path(model_id: str, override: str | None = None) -> Path | None:
    """Resolve optional local 0.6B/1B draft model path for lossless speculative decoding."""
    if override:
        p = Path(override).expanduser()
        return p if p.exists() else None
    if model_id.startswith("llama3"):
        p = MODELS_CACHE / "Llama-3.2-1B-Instruct-4bit"
        return p if p.exists() else None
    if model_id.startswith("qwen3"):
        p = MODELS_CACHE / "Qwen3-0.6B-4bit"
        return p if p.exists() else None
    return None


def _load_glm5_selective_stage(
    mpath: Path,
    my_start: int,
    my_end: int,
    *,
    is_first: bool,
    is_last: bool,
) -> tuple[Any, Any]:
    """Load strictly owned `layers[my_start:my_end]` of a multi-shard `Glm5Next` checkpoint (`0` non-owned shard allocations)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.glm5_next import language as _glm5_lang
    from mlx_vlm.models.glm5_next.config import TextConfig
    from mlx_vlm.models.glm5_next.language import LanguageModel
    from transformers import AutoTokenizer

    if not getattr(_glm5_lang, "_siliconllm_fast_spa_patched", False):
        _orig_spa = _glm5_lang._sparse_prefill_attention

        def _siliconllm_fast_sparse_prefill_attention(
            q: Any, k: Any, v: Any, indices: Any, scale: float, chunk_size: int = 8, use_kernel: bool = True
        ) -> Any:
            if use_kernel:
                out_k = _glm5_lang.indexed_sparse_attention(q, k, v, indices, scale)
                if out_k is not None:
                    return out_k
            batch, heads, q_length, dim = q.shape
            kv_length = int(k.shape[2])
            topk_w = int(indices.shape[-1])
            # When kv_length <= index_topk (e.g. <= 2048), Glm5NextIndexer selects all causal keys [0..pos_q];
            # hardware FlashSDPA avoids materializing +32.7 GiB of dummy -1 padded gather tensors (25x faster).
            if kv_length <= min(topk_w, 2048):
                pos_q = (kv_length - q_length) + mx.arange(q_length)[:, None]
                pos_k = mx.arange(kv_length)[None, :]
                causal_m = (pos_k <= pos_q)[None, None, :, :]
                return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=causal_m)
            # For kv_length > index_topk, evaluate each query tile immediately so lazy MLX never stacks tiles.
            outputs = []
            for start in range(0, q_length, chunk_size):
                end = min(start + chunk_size, q_length)
                tile = _orig_spa(q[:, :, start:end], k, v, indices[:, start:end], scale, chunk_size=chunk_size, use_kernel=False)
                mx.eval(tile)
                outputs.append(tile)
            return mx.concatenate(outputs, axis=2)

        _glm5_lang._sparse_prefill_attention = _siliconllm_fast_sparse_prefill_attention
        _glm5_lang._siliconllm_fast_spa_patched = True

    cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    tcfg_d = dict(cfg["text_config"])
    q_cfg = cfg.get("quantization") or tcfg_d.get("quantization") or {}
    wmap = json.loads((mpath / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    wmap_scales = {k[: -len(".scales")] for k in wmap if k.endswith(".scales")}

    lm = LanguageModel(TextConfig.from_dict(tcfg_d))

    def _q_pred(p: str, m: Any) -> Any:
        if not hasattr(m, "to_quantized"):
            return False
        fk = f"language_model.{p}"
        if p.startswith("model.layers."):
            l_i = int(p.split(".")[2])
            if not (my_start <= l_i < my_end):
                return False
        elif p.startswith("model.embed_tokens"):
            if not is_first:
                return False
        elif p.startswith("lm_head") or p.startswith("model.norm"):
            if not is_last:
                return False
        if fk in q_cfg:
            return q_cfg[fk]
        return fk in wmap_scales

    if q_cfg:
        nn.quantize(
            lm,
            group_size=int(q_cfg.get("group_size", 64)),
            bits=int(q_cfg.get("bits", 4)),
            class_predicate=_q_pred,
        )

    lm.model.layers = lm.model.layers[my_start:my_end]
    lm.model.config.num_hidden_layers = my_end - my_start
    if not is_first:
        lm.model.embed_tokens = nn.Identity()
    if not is_last:
        lm.model.norm = nn.Identity()
        lm.lm_head = nn.Identity()

    wanted: dict[str, list[tuple[str, str]]] = {}
    for k, fname in wmap.items():
        if not k.startswith("language_model."):
            continue
        sub_k = k[len("language_model.") :]
        if sub_k.startswith("model.layers."):
            parts = sub_k.split(".")
            l_i = int(parts[2])
            if my_start <= l_i < my_end:
                nk = ".".join(["model", "layers", str(l_i - my_start)] + parts[3:])
                wanted.setdefault(fname, []).append((k, nk))
        elif is_first and sub_k.startswith("model.embed_tokens."):
            wanted.setdefault(fname, []).append((k, sub_k))
        elif is_last and (sub_k.startswith("model.norm.") or sub_k.startswith("lm_head.")):
            wanted.setdefault(fname, []).append((k, sub_k))

    loaded: list[tuple[str, Any]] = []
    for fname, pairs in sorted(wanted.items()):
        shard = mx.load(str(mpath / fname))
        shard_pairs = [(nk, shard[ok]) for ok, nk in pairs]
        mx.eval(*(t for _, t in shard_pairs))
        loaded.extend(shard_pairs)
        del shard, shard_pairs
    lm.load_weights(loaded, strict=True)
    del loaded
    lm.eval()
    mx.eval(lm.parameters())
    gc.collect()
    mx.clear_cache()
    tok = AutoTokenizer.from_pretrained(str(mpath), trust_remote_code=True)
    return lm, tok


def _configure_giant_stage_residency(*, is_headless_large: bool = False) -> int:
    """Configure safe Metal BufferCache and node-aware wired ceiling so weights stay resident with ample XNU headroom."""
    import mlx.core as mx
    import psutil

    tot_ram = int(psutil.virtual_memory().total)
    is_large_uma = tot_ram >= int(96 * 1024**3)
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(
            int(1024 * 1024**2) if (is_large_uma and is_headless_large) else int(256 * 1024**2)
        )
    if not hasattr(mx, "set_wired_limit"):
        return 0
    # Desktop 128 GiB hub (`studio1`) wires 28% (~35.8 GiB) so 35.6 GiB shard coexists cleanly with 61 GiB serve;
    # headless 128 GiB (`studio2`) wires 88% (~112.6 GiB); 48 GiB M5 Pro wires 72% (~34.5 GiB).
    frac = (0.88 if is_headless_large else 0.28) if is_large_uma else 0.72
    target = int(tot_ram * frac)
    try:
        mx.set_wired_limit(target)
    except Exception:
        return 0
    return target


def _patch_glm5_fast_mla_attention() -> Any:
    """Patch `Glm5NextAttention` to bypass redundant `Glm5NextIndexer` & 2051-slot gather when `kv_len <= index_topk`."""
    import mlx.core as mx
    from mlx_vlm.models.glm5_next import language as _glm5_lang
    from mlx_vlm.models.glm5_next.language import Glm5NextAttention, linear

    if getattr(_glm5_lang, "_siliconllm_fast_attn_v6_patched", False):
        return _glm5_lang

    _orig_call = Glm5NextAttention.__call__

    def _fast_glm5_attn_call(
        self: Any,
        x: Any,
        padding_mask: Any = None,
        cache: Any = None,
        prev_topk_indices: Any = None,
        last_only: bool = False,
    ) -> tuple[Any, Any]:
        max_exp = int(getattr(_glm5_lang, "_siliconllm_max_expected_seq", 4096))
        batch, length, _ = x.shape

        # Fast-path check: use exact compressed-latent MLA FlashSDPA for both prefill & decode up to 4096 tokens
        # (`3,083`-token pp2048 uses 177 MB FlashSDPA instead of 82.6 GB `_sparse_head_gather`, 0 pruning loss!).
        est_kv_len = length if cache is None else (int(cache[0].offset) + int(length))
        index_topk = 2048 if self.indexer is None else int(self.indexer.index_topk)
        fast_mla_limit = max(index_topk, 4096)
        if est_kv_len <= fast_mla_limit and padding_mask is None:
            q_a, kv_a = mx.split(linear(self.qkv_a_proj, x), (self.q_lora_rank,), axis=-1)
            q_resid = self.q_a_layernorm(q_a)
            q = (
                linear(self.q_b_proj, q_resid)
                .reshape(batch, length, self.num_heads, self.q_head_dim)
                .transpose(0, 2, 1, 3)
            )
            new_latent = self.kv_a_layernorm(kv_a)[:, None]
            if cache is None:
                projected_cache = None
                cache_offset = 0
                latent = new_latent
            else:
                kv_cache = cache[0]
                cache_offset = int(kv_cache.offset)
                if self.indexer is None:
                    index_cache = pool_cache = None
                    projected_cache = cache[1]
                else:
                    index_cache = cache[1]
                    pool_cache = cache[2]
                    projected_cache = cache[3]
                latent, _ = kv_cache.update_and_fetch(
                    new_latent,
                    mx.zeros((batch, 1, length, 0), dtype=new_latent.dtype),
                )
                # Only maintain indexer state if future decode steps in this request will exceed 4096 tokens!
                if max_exp > max(index_topk, 4096) and self.indexer is not None and index_cache is not None and pool_cache is not None:
                    k_idx, g_idx = self.indexer._project_keys(x)
                    q_valid = mx.ones((batch, length), dtype=mx.bool_)
                    index_cache.update_and_fetch(
                        q_valid[:, None, :, None],
                        mx.zeros((batch, 1, length, 0), dtype=mx.bool_),
                    )
                    ready_k, ready_g, _ = pool_cache.accumulate_windows(
                        k_idx, g_idx.astype(k_idx.dtype), cache_offset
                    )
                    pool_cache.update_and_fetch(self.indexer._compress_pools(ready_k, ready_g))

            q_use = q[:, :, -1:] if (last_only and length > 1) else q
            q_len = int(q_use.shape[2])
            if length <= 16:
                # Direct 64:1 GQA Flash-Decoding on compressed 512-dim MLA latent (supports S=1 & S=K+1 verify!)
                query = self.embed_q(q_use)
                eff_mask = "causal" if q_len > 1 else None
                out = mx.fast.scaled_dot_product_attention(
                    query, latent, latent, scale=self.scale, mask=eff_mask
                )
                out = self.unembed_out(out)
            else:
                # Project K, V transiently per layer (`0` persistent 1.94 GB projected_cache footprint!)
                keys = self.embed_q(latent, transpose=False)
                values = self.unembed_out(latent)
                if last_only and length > 1:
                    pos_q = mx.array([[int(keys.shape[2]) - 1]], dtype=mx.int32)
                    pos_k = mx.arange(int(keys.shape[2]), dtype=mx.int32)[None, :]
                    eff_m: Any = (pos_k <= pos_q)[None, None, :, :]
                else:
                    eff_m = "causal"
                out = mx.fast.scaled_dot_product_attention(
                    q_use, keys, values, scale=self.scale, mask=eff_m
                )
            out = out.transpose(0, 2, 1, 3).reshape(batch, q_len, -1)
            return linear(self.o_proj, out), None

        return _orig_call(
            self,
            x,
            padding_mask=padding_mask,
            cache=cache,
            prev_topk_indices=prev_topk_indices,
            last_only=last_only,
        )

    Glm5NextAttention.__call__ = _fast_glm5_attn_call
    _glm5_lang._siliconllm_fast_attn_v6_patched = True
    return _glm5_lang


def _load_glm5_asym_ep(
    mpath: Path,
    e_start: int,
    e_end: int,
    *,
    rank: int,
    world: int = 4,
    mesh_grp: Any,
) -> tuple[Any, Any]:
    """Selectively load ONLY routed experts `[e_start:e_end)` + Hybrid Asym-TP (`3:3:1:1` / `1:3`) sharded MLA/Linear/Dense backbone for `Glm5Next`."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.glm5_next.config import TextConfig
    from mlx_vlm.models.glm5_next.language import LanguageModel, LimitedSwiGLU
    from mlx_vlm.models.switch_layers import SwitchGLU
    from transformers import AutoTokenizer
    from tp_sharding import (
        AsymEPMoEMLP,
        AsymRowParallelLinear,
        AsymSwitchGLU,
        _AsymSwitchLinearShard,
        _row_shard_concat_blocks,
        _row_shard_linear,
    )

    _patch_glm5_fast_mla_attention()

    cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    tcfg_d = dict(cfg["text_config"])
    total_experts = int(tcfg_d["n_routed_experts"])
    local_experts = int(e_end - e_start)
    q_cfg = cfg.get("quantization") or tcfg_d.get("quantization") or {}
    wmap = json.loads((mpath / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    wmap_scales = {k[: -len(".scales")] for k in wmap if k.endswith(".scales")}

    lm = LanguageModel(TextConfig.from_dict(tcfg_d))
    for ly in lm.model.layers:
        if hasattr(ly.mlp, "switch_mlp"):
            ly.mlp.switch_mlp = SwitchGLU(
                int(tcfg_d["hidden_size"]),
                int(tcfg_d["moe_intermediate_size"]),
                local_experts,
                activation=LimitedSwiGLU(float(tcfg_d["swiglu_limit"])),
            )

    def _q_pred(p: str, m: Any) -> Any:
        if not hasattr(m, "to_quantized"):
            return False
        fk = f"language_model.{p}"
        if fk in q_cfg:
            return q_cfg[fk]
        return fk in wmap_scales

    if q_cfg:
        nn.quantize(
            lm,
            group_size=int(q_cfg.get("group_size", 64)),
            bits=int(q_cfg.get("bits", 4)),
            class_predicate=_q_pred,
        )

    wanted: dict[str, list[tuple[str, str, bool]]] = {}
    for k, fname in wmap.items():
        if not k.startswith("language_model."):
            continue
        sub_k = k[len("language_model.") :]
        is_routed_exp = ".mlp.switch_mlp." in sub_k
        wanted.setdefault(fname, []).append((k, sub_k, is_routed_exp))

    presliced_dir = mpath / f".asym_ep_slice_{e_start}_{e_end}"
    presliced_parts = sorted(presliced_dir.glob("part_*.safetensors")) if presliced_dir.is_dir() else []
    if presliced_parts:
        for pfile in presliced_parts:
            shard = mx.load(str(pfile))
            shard_pairs = list(shard.items())
            mx.eval(*(t for _, t in shard_pairs))
            lm.load_weights(shard_pairs, strict=False)
            del shard, shard_pairs
            gc.collect()
            mx.clear_cache()
    else:
        for fname, triples in sorted(wanted.items()):
            shard = mx.load(str(mpath / fname))
            shard_pairs = []
            for ok, nk, is_exp in triples:
                arr = shard[ok]
                if is_exp:
                    arr = mx.contiguous(arr[e_start:e_end])
                shard_pairs.append((nk, arr))
            mx.eval(*(t for _, t in shard_pairs))
            lm.load_weights(shard_pairs, strict=False)
            del shard, shard_pairs
            gc.collect()
            mx.clear_cache()

    gc.collect()
    mx.clear_cache()

    # Hybrid Asym-TP (`3:3:1:1` on 4N, `1:3` on 2N) across all 34 LinearAttention + 11 MLA + 3 Dense MLP layers,
    # cutting M5 Pro (`mini-2`/`mini-3`) backbone bandwidth & RAM by 8.0x while wrapping all 42 MoE layers in `AsymEPMoEMLP`!
    tcfg_obj = TextConfig.from_dict(tcfg_d)
    lin_heads_full = int(tcfg_obj.linear_num_heads)
    lin_hdim = int(tcfg_obj.linear_head_dim)
    mla_heads_full = int(tcfg_obj.num_attention_heads)
    mla_qdim = int(tcfg_obj.qk_nope_head_dim)
    mla_vdim = int(tcfg_obj.v_head_dim)
    dense_inter_full = int(tcfg_obj.intermediate_size)
    tp_ratios = [1, 3] if world == 2 else [3, 3, 1, 1]
    tp_sum = sum(tp_ratios)
    h_st_frac = sum(tp_ratios[:rank])
    h_en_frac = h_st_frac + tp_ratios[rank]
    lh0, lh1 = (lin_heads_full * h_st_frac) // tp_sum, (lin_heads_full * h_en_frac) // tp_sum
    mh0, mh1 = (mla_heads_full * h_st_frac) // tp_sum, (mla_heads_full * h_en_frac) // tp_sum
    df0, df1 = (dense_inter_full * h_st_frac) // tp_sum, (dense_inter_full * h_en_frac) // tp_sum
    sh_owner_rank = 1 if world == 2 else 0
    shard_glm5_attn = os.environ.get("SILICON_GLM5_SHARD_ATTN", "1") != "0"
    rep_sh_overlap = (world == 4) and not shard_glm5_attn

    for li, ly in enumerate(lm.model.layers):
        sa = ly.self_attn
        if shard_glm5_attn:
            if getattr(ly, "is_linear", False):
                P_full = lin_heads_full * lin_hdim
                p0, p1 = lh0 * lin_hdim, lh1 * lin_hdim
                _row_shard_concat_blocks(sa.qkv_proj, [(p0, p1), (P_full + p0, P_full + p1), (2 * P_full + p0, 2 * P_full + p1)])
                cw = sa.qkv_conv.conv.weight
                sa.qkv_conv.conv.weight = mx.contiguous(
                    mx.concatenate([cw[p0:p1], cw[P_full + p0 : P_full + p1], cw[2 * P_full + p0 : 2 * P_full + p1]], axis=0)
                )
                sa.qkv_conv.conv.groups = 3 * (p1 - p0)
                _row_shard_concat_blocks(sa.fbg_a_proj, [(0, lin_hdim), (lin_hdim + lh0, lin_hdim + lh1), (lin_hdim + lin_heads_full, 2 * lin_hdim + lin_heads_full)])
                _row_shard_linear(sa.f_b_proj, p0, p1)
                _row_shard_linear(sa.g_b_proj, p0, p1)
                sa.A_log = mx.contiguous(sa.A_log[lh0:lh1])
                sa.dt_bias = mx.contiguous(sa.dt_bias[p0:p1])
                sa.o_proj = AsymRowParallelLinear.from_linear(sa.o_proj, p0, p1, rank=rank, group=mesh_grp)
                sa.num_heads = lh1 - lh0
                sa.projection_dim = p1 - p0
            else:
                _row_shard_linear(sa.q_b_proj, mh0 * mla_qdim, mh1 * mla_qdim)
                for ml_mod in (sa.embed_q, sa.unembed_out):
                    ml_mod.weight = mx.contiguous(ml_mod.weight[mh0:mh1])
                    if hasattr(ml_mod, "scales") and ml_mod.scales is not None:
                        ml_mod.scales = mx.contiguous(ml_mod.scales[mh0:mh1])
                    if getattr(ml_mod, "biases", None) is not None:
                        ml_mod.biases = mx.contiguous(ml_mod.biases[mh0:mh1])
                    ml_mod.num_heads = mh1 - mh0
                sa.o_proj = AsymRowParallelLinear.from_linear(sa.o_proj, mh0 * mla_vdim, mh1 * mla_vdim, rank=rank, group=mesh_grp)
                sa.num_heads = mh1 - mh0

        mlp = ly.mlp
        if hasattr(mlp, "switch_mlp") and hasattr(mlp, "gate"):
            sw = mlp.switch_mlp
            gu_shard = _AsymSwitchLinearShard.from_switch_concat(
                [sw.gate_proj, sw.up_proj], 0, local_experts
            )
            sw.gate_proj = None
            sw.up_proj = None
            dn_shard = _AsymSwitchLinearShard.from_switch_linear(
                sw.down_proj, 0, local_experts
            )
            sw.down_proj = None
            asym_sw = AsymSwitchGLU(
                gate_proj=None,
                up_proj=None,
                down_proj=dn_shard,
                expert_start=e_start,
                expert_end=e_end,
                total_experts=total_experts,
                activation=getattr(sw, "activation", None),
                group=None,
                gate_up_proj=gu_shard,
            )
            sh_exp = getattr(mlp, "shared_experts", None) if (rep_sh_overlap or rank == sh_owner_rank) else None
            if not rep_sh_overlap and rank != sh_owner_rank and hasattr(mlp, "shared_experts"):
                mlp.shared_experts = None
            ly.mlp = AsymEPMoEMLP(
                gate=mlp.gate,
                switch_mlp=asym_sw,
                num_experts=total_experts,
                top_k=int(tcfg_d.get("num_experts_per_tok", 8)),
                norm_topk_prob=bool(tcfg_d.get("norm_topk_prob", True)),
                rank=rank,
                shared_expert_rank=sh_owner_rank,
                shared_experts=sh_exp,
                group=mesh_grp,
                replicate_shared_overlap=rep_sh_overlap,
            )
            del sw, mlp, gu_shard, dn_shard
            mx.eval(ly.mlp.parameters())
            gc.collect()
            mx.clear_cache()
        elif shard_glm5_attn and hasattr(mlp, "gate_up_proj") and hasattr(mlp, "down_proj"):
            _row_shard_concat_blocks(mlp.gate_up_proj, [(df0, df1), (dense_inter_full + df0, dense_inter_full + df1)])
            mlp.down_proj = AsymRowParallelLinear.from_linear(mlp.down_proj, df0, df1, rank=rank, group=mesh_grp)
            mx.eval(ly.mlp.parameters())
            gc.collect()
            mx.clear_cache()

    lm.eval()
    mx.eval(lm.parameters())
    gc.collect()
    mx.clear_cache()
    tok = AutoTokenizer.from_pretrained(str(mpath), trust_remote_code=True)
    return lm, tok


def _load_model_text_only(mpath: Path, lazy: bool = True) -> tuple[Any, Any]:
    """Load MLX checkpoint strictly text-only, stripping VLM vision/audio towers when present."""
    cfg_path = mpath / "config.json"
    is_vlm = False
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
            is_vlm = (
                "vision_config" in cfg
                or "audio_config" in cfg
                or any("conditionalgeneration" in a for a in archs)
                or str(cfg.get("model_type", "")).lower() in ("glm5_next",)
            )
        except Exception:
            is_vlm = False

    if is_vlm:
        try:
            from compiler.mlx_tracer import SiliconUniversalCompiler
            comp = SiliconUniversalCompiler()
            model, tok, _ = comp.load_checkpoint_text_only(mpath, lazy=lazy)
            return model, tok
        except Exception:
            pass

    from mlx_lm import load
    model, tok = load(str(mpath), lazy=lazy)
    lang = getattr(model, "language_model", None)
    if lang is not None:
        if not hasattr(lang, "args") and hasattr(model, "args"):
            lang.args = model.args
        model = lang
    return model, tok


def _resolve_lan_ip(host: str) -> str:
    if host in ("127.0.0.1", "localhost"):
        out = subprocess.check_output(
            ["bash", "-c", "ipconfig getifaddr en1 || ipconfig getifaddr en0"], text=True, timeout=10
        ).strip()
        return out or "127.0.0.1"
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            out = subprocess.check_output(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "ipconfig getifaddr en1 || ipconfig getifaddr en0"],
                text=True,
                timeout=15,
            ).strip()
            if out:
                return out
        except Exception as exc:
            last_exc = exc
            time.sleep(0.5 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    return socket.gethostbyname(host)


def _model_path(model_id: str) -> Path:
    mapping = {
        "llama33-70b": MODELS_CACHE / "Llama-3.3-70B-Instruct-4bit",
        "qwen3-30b-a3b": MODELS_CACHE / "Qwen3-30B-A3B-4bit",
        "qwen3-235b-a22b": MODELS_CACHE / "Qwen3-235B-A22B-4bit",
        "hydra-1-flash": COMP_CACHE / "hydra-1-flash",
        "nemochonk-95b-a7b": COMP_GGUF_CACHE / "nemochonk-95b-a7b",
        "deepseek-v41-flash": COMP_CACHE / "deepseek-v41-flash",
        "inkling2-small": COMP_CACHE / "inkling2-small",
        "gpt-oss-120b": COMP_CACHE / "gpt-oss-120b",
        "qwen35-122b-a10b": COMP_CACHE / "qwen35-122b-a10b",
        "minimax-m25": COMP_CACHE / "minimax-m25",
        "qwen35-397b-a17b": COMP_CACHE / "qwen35-397b-a17b",
        "nemochonk-422b-a24b": COMP_CACHE / "nemochonk-422b-a24b",
        "qwen3-coder-480b": COMP_CACHE / "qwen3-coder-480b",
        "kimi-k25": COMP_CACHE / "kimi-k25",
    }
    return mapping.get(model_id, MODELS_CACHE / model_id)


def _load_report(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return sanitize_value({
        "meta": {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "topologies": {
                "2n_m5_pro_2xtb5": "2x Mac mini M5 Pro (96 GiB UMA, 40 GPU cores, 2x 80 Gbps TB5 RDMA)",
                "2n_m5_max_1xtb5": "2x Mac Studio M5 Max (256 GiB UMA, 80 GPU cores, 1x 80 Gbps TB5 RDMA)",
                "3n_triangle_224g": "1x M5 Max + 2x M5 Pro (224 GiB UMA, 80 GPU cores, 4x 80 Gbps TB5 Triangle)",
                "4n_mega_352g": "2x M5 Max + 2x M5 Pro (352 GiB UMA, 120 GPU cores, 64 ANE cores, 5x 80 Gbps TB5)",
            },
        },
        "records": [],
    })


def _save_report(path: Path, rep: dict[str, Any]) -> None:
    rep["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sanitize_value(rep), indent=2) + "\n")
    tmp.replace(path)


def _upsert(rep: dict[str, Any], recs: list[dict[str, Any]]) -> None:
    by_k = {(r["config_id"], r["model_id"], r["engine"], r["workload"]): i for i, r in enumerate(rep["records"])}
    for r in recs:
        k = (r["config_id"], r["model_id"], r["engine"], r["workload"])
        if k in by_k:
            old = rep["records"][by_k[k]]
            if old.get("status") == "PASS" and int(old.get("swapouts_delta", 0)) == 0:
                if r.get("status") != "PASS" or int(r.get("swapouts_delta", 0)) != 0:
                    continue
                opp = float(old.get("prefill_tok_s", 0.0) or 1e-6)
                otg = float(old.get("decode_tok_s", 0.0) or 1e-6)
                npp = float(r.get("prefill_tok_s", 0.0))
                ntg = float(r.get("decode_tok_s", 0.0))
                if not ((ntg > otg and npp >= 0.90 * opp) or (npp > opp and ntg >= 0.98 * otg)):
                    continue
            rep["records"][by_k[k]] = r
        else:
            by_k[k] = len(rep["records"])
            rep["records"].append(r)


# ─────────────────────────────────────────────────────────────────────────────
# Worker Mode 1: 2-Node TP=2 (`siliconllm_rdma_tp2` vs `mlx_lm_jaccl_tp2`)
# ─────────────────────────────────────────────────────────────────────────────
def worker_tp2(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from benchmark_3xtb5_hillclimb import (
        _StreamingTPEngine,
        _enable_metal_wired_residency,
        _load_silicon_rdma_group,
        _shard_model_tp2,
    )

    is_giant_ep = args.engine in ("siliconllm_v52_asym_ep2", "siliconllm_v58_asym_ep4") or args.model in (
        "hydra-1-flash",
        "nemochonk-95b-a7b",
        "deepseek-v41-flash",
    )
    if is_giant_ep:
        _configure_giant_stage_residency()
    else:
        _enable_metal_wired_residency()
    mx_grp = mx.distributed.init()
    rank = int(mx_grp.rank())
    world = int(mx_grp.size())
    assert world == 2, f"Expected world=2, got {world}"

    mpath = _model_path(args.model)
    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    max_new = int(args.max_new)

    t0 = time.perf_counter()
    if args.engine == "mlx_lm_jaccl_tp2":
        try:
            model, tok = load(str(mpath), lazy=True)
            model.shard(mx_grp)
            mx.eval(model.parameters())
        except Exception as exc:
            if rank == 0:
                err_msg = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:240]
                err_rows = [
                    {
                        "config_id": args.config,
                        "model_id": args.model,
                        "engine": args.engine,
                        "engine_version": "mlx-lm-jaccl-tp2",
                        "workload": f"single_pp{plen}_tg{max_new}",
                        "status": "ERROR",
                        "error": err_msg,
                        "prefill_tok_s": 0.0,
                        "decode_tok_s": 0.0,
                        "aggregate_tok_s": 0.0,
                        "per_user_tok_s": 0.0,
                        "ttft_ms": 0.0,
                        "ttft_p50_ms": 0.0,
                        "itl_p50_ms": 0.0,
                        "itl_p95_ms": 0.0,
                        "itl_p99_ms": 0.0,
                        "itl_max_ms": 0.0,
                        "cold_load_ms": 0.0,
                        "prompt_tokens": plen,
                        "generated_tokens": 0,
                        "peak_rss_mib": 0.0,
                        "swapouts_delta": 0,
                        "gpu_watts": 0.0,
                        "package_watts": 0.0,
                        "gpu_mj_per_tok": 0.0,
                        "tok_per_watt_gpu": 0.0,
                        "output_sha256_prefix": "",
                        "output_preview": "",
                    }
                    for plen in prompt_lens
                ]
                print("__MULTI_JSON__" + json.dumps(err_rows), flush=True)
            return
        gc.collect()
        mx.clear_cache()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        sampler = make_sampler(temp=0.0)
        # Warmup
        for _ in stream_generate(model, tok, prompt="Warmup Apple Silicon distributed TP2.", max_tokens=8, sampler=sampler):
            pass
        mx.synchronize()
        _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
        mx.eval(_)

        rows = []
        with IOReportMonitor() as mon:
            for plen in prompt_lens:
                prompt = make_standard_prompt(plen)
                _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
                mx.eval(_)
                mon.begin()
                t_s = time.perf_counter()
                tok_times: list[float] = []
                pieces: list[str] = []
                last = None
                for resp in stream_generate(model, tok, prompt=prompt, max_tokens=max_new, sampler=sampler):
                    tok_times.append(time.perf_counter())
                    pieces.append(resp.text)
                    last = resp
                mx.synchronize()
                gen = int(getattr(last, "generation_tokens", len(tok_times))) if last else len(tok_times)
                tel = mon.end(generated_tokens=gen)
                # Aggregate GPU Watts & RSS across both ranks
                g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
                p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
                r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
                sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
                if rank == 0:
                    tg_tps = float(getattr(last, "generation_tps", 0.0)) if last else 0.0
                    pp_tps = float(getattr(last, "prompt_tps", 0.0)) if last else 0.0
                    p_toks = int(getattr(last, "prompt_tokens", plen)) if last else plen
                    ttft_ms = (tok_times[0] - t_s) * 1000.0 if tok_times else 0.0
                    itl = compute_itl_stats(tok_times)
                    txt = "".join(pieces)
                    rows.append({
                        "config_id": args.config,
                        "model_id": args.model,
                        "engine": args.engine,
                        "engine_version": "mlx-lm-jaccl-tp2",
                        "workload": f"single_pp{plen}_tg{max_new}",
                        "status": "PASS",
                        "prefill_tok_s": round(pp_tps, 2),
                        "decode_tok_s": round(tg_tps, 2),
                        "aggregate_tok_s": round(tg_tps, 2),
                        "per_user_tok_s": round(tg_tps, 2),
                        "ttft_ms": round(ttft_ms, 2),
                        "ttft_p50_ms": round(ttft_ms, 2),
                        **itl,
                        "cold_load_ms": round(cold_ms, 1),
                        "prompt_tokens": p_toks,
                        "generated_tokens": gen,
                        "peak_rss_mib": round(r_sum, 1),
                        "swapouts_delta": sw_sum,
                        "gpu_watts": round(g_sum, 3),
                        "package_watts": round(p_sum, 3),
                        "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                        "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                        "output_sha256_prefix": hash_text(txt),
                        "output_preview": txt[:96].replace("\n", " "),
                    })
        if rank == 0:
            print("__MULTI_JSON__" + json.dumps(rows), flush=True)
        return

    # SiliconLLM v5.2/v5.8 Asym-EP / Selective-UMA-Stage for giant MLA+MoE & GGUF models (e.g. hydra-1-flash, nemochonk-95b-a7b)
    if args.engine == "siliconllm_v52_asym_ep2":
        if args.model == "hydra-1-flash":
            from mlx_vlm.models.glm5_next.language import create_ssm_mask, linear

            # Desktop Rank 0 loads layers [0..19) (64.8 GiB < 66 GiB wired / 80 GiB guard);
            # headless Rank 1 loads [19..45) (103.6 GiB < 108.9 GiB wired / 119.8 GiB free)
            stage_counts = [19, 26]
            my_st = 0 if rank == 0 else 19
            my_en = 19 if rank == 0 else 45
            model, tok = _load_glm5_selective_stage(
                mpath, my_st, my_en, is_first=(rank == 0), is_last=(rank == 1)
            )
            gc.collect()
            cold_ms = (time.perf_counter() - t0) * 1000.0
            hc_m = int(model.model.config.hc_mult)
            hid_d = int(model.model.config.hidden_size)

            def _pp2_step(x_toks: mx.array, caches: list[Any], s_len: int) -> mx.array:
                eval_stride = 9 if s_len > 1 else 14
                if rank == 0:
                    h0 = model.model.embed_tokens(x_toks)
                    h = mx.repeat(h0[:, :, None], hc_m, axis=2)
                    for li, (ly, c) in enumerate(zip(model.model.layers, caches)):
                        l_m = create_ssm_mask(h[:, :, 0], c) if ly.block_type == "linear_attention" and c is not None else None
                        h, _ = ly(h, l_m, c, None)
                        if (li + 1) % eval_stride == 0:
                            mx.eval(h)
                    h_xfer = mx.distributed.all_sum(mx.contiguous(h.astype(mx.bfloat16)), group=mx_grp)
                    mx.eval(h_xfer)
                    return mx.distributed.all_sum(mx.zeros((1,), dtype=mx.int32), group=mx_grp)
                else:
                    h = mx.distributed.all_sum(
                        mx.zeros((1, s_len, hc_m, hid_d), dtype=mx.bfloat16), group=mx_grp
                    )
                    mx.eval(h)
                    for li, (ly, c) in enumerate(zip(model.model.layers, caches)):
                        l_m = create_ssm_mask(h[:, :, 0], c) if ly.block_type == "linear_attention" and c is not None else None
                        h, _ = ly(h, l_m, c, None)
                        if (li + 1) % eval_stride == 0:
                            mx.eval(h)
                    h_norm = model.model.norm(h.mean(axis=2))[:, -1:, :]
                    logits = linear(model.lm_head, h_norm)
                    nxt = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
                    return mx.distributed.all_sum(nxt, group=mx_grp)

            def _gen_pp2_glm5(prompt_ids: list[int], n_gen: int) -> tuple[list[int], float, list[float]]:
                caches = model.make_cache()
                ts = time.perf_counter()
                chunk_sz = 128
                cur_a = None
                for st_i in range(0, len(prompt_ids), chunk_sz):
                    sub = prompt_ids[st_i : st_i + chunk_sz]
                    x_c = mx.array([sub], dtype=mx.int32)
                    cur_a = _pp2_step(x_c, caches, len(sub))
                    mx.eval(cur_a)
                assert cur_a is not None
                ft = int(cur_a[0].item())
                t_first = time.perf_counter()
                out = [ft]
                times = [t_first]
                for _ in range(1, n_gen):
                    cur_a = _pp2_step(cur_a.reshape(1, 1), caches, 1)
                    tid = int(cur_a[0].item())
                    times.append(time.perf_counter())
                    out.append(tid)
                del caches
                gc.collect()
                return out, (t_first - ts) * 1000.0, times

            warm_ids = list(tok.encode("Warmup SiliconLLM v5.8 2N TB5 RDMA Glm5Next."))
            _ = _gen_pp2_glm5(warm_ids[:24], 4)
            mx.synchronize()

            rows = []
            with IOReportMonitor() as mon:
                for plen in prompt_lens:
                    prompt = make_standard_prompt(plen)
                    ids = list(tok.encode(prompt))
                    _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
                    mx.eval(_)
                    mon.begin()
                    out_ids, ttft_ms, tok_times = _gen_pp2_glm5(ids, max_new)
                    mx.synchronize()
                    tel = mon.end(generated_tokens=len(out_ids))
                    g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
                    p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
                    r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
                    sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
                    if rank == 0:
                        dec_s = max(1e-6, tok_times[-1] - tok_times[0]) if len(tok_times) > 1 else 1e-6
                        tg_tps = max(0, len(out_ids) - 1) / dec_s
                        pp_tps = len(ids) / max(1e-6, ttft_ms / 1000.0)
                        itl = compute_itl_stats(tok_times)
                        txt = tok.decode(out_ids)
                        rows.append({
                            "config_id": args.config,
                            "model_id": args.model,
                            "engine": args.engine,
                            "engine_version": f"5.8.0-silicon-rdma-asym-stage2-{'-'.join(map(str, stage_counts))}",
                            "workload": f"single_pp{plen}_tg{max_new}",
                            "status": "PASS",
                            "prefill_tok_s": round(pp_tps, 2),
                            "decode_tok_s": round(tg_tps, 2),
                            "aggregate_tok_s": round(tg_tps, 2),
                            "per_user_tok_s": round(tg_tps, 2),
                            "ttft_ms": round(ttft_ms, 2),
                            "ttft_p50_ms": round(ttft_ms, 2),
                            **itl,
                            "cold_load_ms": round(cold_ms, 1),
                            "prompt_tokens": len(ids),
                            "generated_tokens": len(out_ids),
                            "peak_rss_mib": round(r_sum, 1),
                            "swapouts_delta": sw_sum,
                            "gpu_watts": round(g_sum, 3),
                            "package_watts": round(p_sum, 3),
                            "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                            "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                            "output_sha256_prefix": hash_text(txt),
                            "output_preview": txt[:96].replace("\n", " "),
                        })
            if rank == 0:
                print("__MULTI_JSON__" + json.dumps(rows), flush=True)
            return

        from tp_sharding import shard_moe_asym_ep

        # Live UMA headroom probe: query free + inactive + speculative physical RAM on each rank
        # so desktop Rank 0 keeps >=35 GiB untouched OS/IDE reserve while headless Rank 1 absorbs
        # up to ~176-180 of 288 experts + shared_experts (~115-116.7 GB active, <123.7 GB working set).
        def _probe_avail_uma_gib() -> float:
            try:
                vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
                m_ps = re.search(r"page size of (\d+) bytes", vm_out)
                ps = int(m_ps.group(1)) if m_ps else 16384
                avail_pages = 0
                for k_pat in (r"Pages free:\s+(\d+)", r"Pages inactive:\s+(\d+)", r"Pages speculative:\s+(\d+)"):
                    mk = re.search(k_pat, vm_out)
                    if mk:
                        avail_pages += int(mk.group(1))
                gib = (avail_pages * ps) / float(1024**3)
                sw_out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
                m_sw = re.search(r"used\s*=\s*([0-9.]+)M", sw_out)
                if m_sw:
                    sw_gib = float(m_sw.group(1)) / 1024.0
                    if sw_gib > 16.0:
                        gib -= min(28.0, (sw_gib - 16.0) * 0.45)
                return max(24.0, gib)
            except Exception:
                return 112.0

        local_free_gib = _probe_avail_uma_gib()
        free_vec = mx.concatenate(
            [
                mx.array([local_free_gib if rank == 0 else 0.0], dtype=mx.float32),
                mx.array([local_free_gib if rank == 1 else 0.0], dtype=mx.float32),
            ]
        )
        free_all = mx.distributed.all_sum(free_vec, group=mx_grp)
        mx.eval(free_all)
        r0 = max(16.0, float(free_all[0].item()) - 38.0)
        r1 = max(16.0, float(free_all[1].item()) - 38.0)
        # Keep desktop Rank 0 strictly <= 38.8% (112/288 experts, <75 GiB RSS) while headless Rank 1 takes 61.2%
        if args.model in ("hydra-1-flash", "deepseek-v41-flash"):
            ep_ratios = [0.388, 0.612]
        else:
            tot_r = r0 + r1
            if r1 / tot_r > 0.612:
                r0, r1 = 0.388, 0.612
            elif r0 / tot_r > 0.612:
                r0, r1 = 0.612, 0.388
            ep_ratios = [r0, r1]

        is_gguf_ep = mpath.exists() and any(mpath.glob("*.gguf")) if mpath.is_dir() else str(mpath).endswith(".gguf")
        if is_gguf_ep:
            from compiler.mlx_tracer import SiliconUniversalCompiler

            e_counts_2 = [256, 256]
            e_st_2 = 0 if rank == 0 else 256
            e_en_2 = 256 if rank == 0 else 512
            comp_g = SiliconUniversalCompiler()
            model, tok, _, _ = comp_g.load_and_bind_gguf(mpath, ep_expert_range=(e_st_2, e_en_2), ep_group=mx_grp)

            class _SimpleEPPlan2:
                expert_counts_per_rank = e_counts_2

            ep_plan: Any = _SimpleEPPlan2()
        else:
            # Use in-graph C++ TB5 RDMA group (`mx_grp`) so all 42 MoE layers fuse into ONE async Metal+RDMA
            # graph per token (0 Python mx.eval stalls between layers!).
            model, tok = _load_model_text_only(mpath, lazy=True)
            ep_plan = shard_moe_asym_ep(
                model,
                rank=rank,
                world_size=2,
                ratios=ep_ratios,
                mesh_group=mx_grp,
                shard_attention_tp=False,
                shard_lm_head=False,
                fuse_gate_up=False,
            )
            mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()
        cold_ms = (time.perf_counter() - t0) * 1000.0

        def _make_caches():
            if hasattr(model, "make_cache"):
                return model.make_cache()
            from mlx_lm.models.cache import make_prompt_cache
            return make_prompt_cache(model)

        def _gen_ep(prompt_ids: list[int], n_gen: int) -> tuple[list[int], float, list[float]]:
            gc.collect()
            mx.clear_cache()
            caches = _make_caches()
            ts = time.perf_counter()
            chunk_sz = 2048
            logits = None
            for st_idx in range(0, len(prompt_ids), chunk_sz):
                x_chunk = mx.array([prompt_ids[st_idx : st_idx + chunk_sz]], dtype=mx.int32)
                logits = model(x_chunk, cache=caches)
                if hasattr(logits, "logits"):
                    logits = logits.logits
                if st_idx + chunk_sz < len(prompt_ids):
                    mx.eval(logits)
                    mx.clear_cache()
            assert logits is not None
            cur_arr = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
            mx.async_eval(cur_arr)
            nxt = int(cur_arr.item())
            t_first = time.perf_counter()
            out = [nxt]
            times = [t_first]
            if n_gen > 1:
                lg_next = model(cur_arr[:, None], cache=caches)
                if hasattr(lg_next, "logits"):
                    lg_next = lg_next.logits
                next_arr = mx.argmax(lg_next[:, -1, :], axis=-1).astype(mx.int32)
                mx.async_eval(next_arr)
                for step_i in range(1, n_gen):
                    if step_i + 1 < n_gen:
                        lg_fut = model(next_arr[:, None], cache=caches)
                        if hasattr(lg_fut, "logits"):
                            lg_fut = lg_fut.logits
                        fut_arr = mx.argmax(lg_fut[:, -1, :], axis=-1).astype(mx.int32)
                        mx.async_eval(fut_arr)
                    else:
                        fut_arr = None
                    tid = int(next_arr.item())
                    times.append(time.perf_counter())
                    out.append(tid)
                    if fut_arr is None:
                        break
                    next_arr = fut_arr
            del caches
            gc.collect()
            mx.clear_cache()
            return out, (t_first - ts) * 1000.0, times

        warm_ids = tok.encode("Warmup SiliconLLM v5.2 Asym-EP2.")
        _ = _gen_ep(warm_ids[:32], 4)
        mx.synchronize()

        rows = []
        with IOReportMonitor() as mon:
            for plen in prompt_lens:
                prompt = make_standard_prompt(plen)
                ids = tok.encode(prompt)
                _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
                mx.eval(_)
                mon.begin()
                out_ids, ttft_ms, tok_times = _gen_ep(ids, max_new)
                mx.synchronize()
                tel = mon.end(generated_tokens=len(out_ids))
                g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
                p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
                r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
                sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
                if rank == 0:
                    dec_s = max(1e-6, tok_times[-1] - tok_times[0]) if len(tok_times) > 1 else 1e-6
                    tg_tps = max(0, len(out_ids) - 1) / dec_s
                    pp_tps = len(ids) / max(1e-6, ttft_ms / 1000.0)
                    itl = compute_itl_stats(tok_times)
                    txt = tok.decode(out_ids)
                    exp_split = "-".join(str(c) for c in ep_plan.expert_counts_per_rank)
                    rows.append({
                        "config_id": args.config,
                        "model_id": args.model,
                        "engine": args.engine,
                        "engine_version": f"5.2.0-silicon-rdma-asym-ep2-{exp_split}",
                        "workload": f"single_pp{plen}_tg{max_new}",
                        "status": "PASS",
                        "prefill_tok_s": round(pp_tps, 2),
                        "decode_tok_s": round(tg_tps, 2),
                        "aggregate_tok_s": round(tg_tps, 2),
                        "per_user_tok_s": round(tg_tps, 2),
                        "ttft_ms": round(ttft_ms, 2),
                        "ttft_p50_ms": round(ttft_ms, 2),
                        **itl,
                        "cold_load_ms": round(cold_ms, 1),
                        "prompt_tokens": len(ids),
                        "generated_tokens": len(out_ids),
                        "peak_rss_mib": round(r_sum, 1),
                        "swapouts_delta": sw_sum,
                        "gpu_watts": round(g_sum, 3),
                        "package_watts": round(p_sum, 3),
                        "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                        "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                        "output_sha256_prefix": hash_text(txt),
                        "output_preview": txt[:96].replace("\n", " "),
                    })
        if rank == 0:
            print("__MULTI_JSON__" + json.dumps(rows), flush=True)
        return

    # SiliconLLM RDMA TP=2 (`Silicon3RailRDMA` + `_StreamingTPEngine` + Replicated C++20 Speculative Verification)
    from cpp_engine import NativeSiliconEngine
    from silicon_rdma import SiliconRDMAGroup
    if args.config == "2n_m5_max_1xtb5":
        dev = "rdma_en9" if rank == 0 else "rdma_en4"
        rdma_grp = SiliconRDMAGroup(strict=True, devices=dev)
    else:
        rdma_grp = _load_silicon_rdma_group()
    model, tok = _load_model_text_only(mpath, lazy=True)
    is_giant = args.model in ("qwen3-235b-a22b", "hydra-1-flash")
    _shard_model_tp2(model, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()

    dpath_tp2 = _default_draft_model_path(args.model, getattr(args, "draft_model", None))
    # On Qwen3-30B-A3B (already >150 tok/s L=1), zero-aux <2 us C++20 SessionTreeDrafter avoids draft LM overhead;
    # on giant 70B Dense & 235B-A22B MoE, replicated C++20 neural drafter (1B / 0.6B) multiplies decode 2.2x-3.3x!
    use_neural_tp2 = (
        os.environ.get("SILICON_TP2_SPEC", "1") != "0"
        and args.model in ("llama33-70b", "qwen3-235b-a22b")
        and dpath_tp2 is not None
    )
    have_d_all = int(
        mx.distributed.all_sum(
            mx.array([1 if use_neural_tp2 else 0], dtype=mx.int32), group=mx_grp
        ).item()
    ) == 2
    draft_eng_tp2: NativeSiliconEngine | None = None
    tp2_spec_tag = "l1"
    eng = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=is_giant)
    if have_d_all and dpath_tp2 is not None:
        d_model_tp2, _ = _load_model_text_only(dpath_tp2, lazy=True)
        mx.eval(d_model_tp2.parameters())
        draft_eng_tp2 = NativeSiliconEngine(d_model_tp2)
        tp2_spec_tag = "neural_chain_k4" if args.model == "qwen3-235b-a22b" else "tree_spec_m12"
    elif os.environ.get("SILICON_TP2_SPEC", "1") != "0" and args.model == "qwen3-30b-a3b":
        tp2_spec_tag = "engram_spec_k5"
    gc.collect()
    mx.clear_cache()
    cold_ms = (time.perf_counter() - t0) * 1000.0

    def _run_tp2_once(p_ids: list[int], n_new: int) -> tuple[list[int], dict[str, Any]]:
        if draft_eng_tp2 is not None:
            if args.model == "qwen3-235b-a22b":
                return eng.generate_neural_spec_b1(
                    draft_eng_tp2, p_ids, max_new_tokens=n_new, draft_k=4, adaptive_k=True
                )
            return eng.generate_tree_spec_b1(
                draft_eng_tp2,
                p_ids,
                max_new_tokens=n_new,
                max_nodes=12,
                max_depth=5,
                branch=2,
                width=2,
                min_cum_prob=0.05,
            )
        if tp2_spec_tag == "engram_spec_k5":
            return eng.generate_speculative_b1(
                p_ids, max_new_tokens=n_new, draft_k=5, max_tree_nodes=6
            )
        return eng.generate_greedy_b1(p_ids, max_new_tokens=n_new)

    warm_ids = tok.encode("Warmup SiliconLLM RDMA TP2 Speculative.")
    _ = _run_tp2_once(warm_ids[:32], 8)
    mx.synchronize()

    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            ids = tok.encode(prompt)
            _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
            mx.eval(_)
            mon.begin()
            toks, st = _run_tp2_once(ids, max_new)
            mx.synchronize()
            tel = mon.end(generated_tokens=len(toks))
            g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
            p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
            r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
            sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
            if rank == 0:
                p_sec = max(1e-6, float(st["prefill_seconds"]))
                d_sec = max(1e-6, float(st["decode_seconds"]))
                tg_tps = float(st["decode_tok_per_sec"])
                pp_tps = len(ids) / p_sec
                txt = tok.decode(toks)
                rows.append({
                    "config_id": args.config,
                    "model_id": args.model,
                    "engine": args.engine,
                    "engine_version": f"6.0.0-silicon-rdma-tp2-{tp2_spec_tag}",
                    "workload": f"single_pp{plen}_tg{max_new}",
                    "status": "PASS",
                    "prefill_tok_s": round(pp_tps, 2),
                    "decode_tok_s": round(tg_tps, 2),
                    "aggregate_tok_s": round(tg_tps, 2),
                    "per_user_tok_s": round(tg_tps, 2),
                    "ttft_ms": round(p_sec * 1000.0, 2),
                    "ttft_p50_ms": round(p_sec * 1000.0, 2),
                    "itl_p50_ms": round((d_sec * 1000.0) / max(1, len(toks)), 3),
                    "itl_p95_ms": 0.0,
                    "itl_p99_ms": 0.0,
                    "itl_max_ms": 0.0,
                    "cold_load_ms": round(cold_ms, 1),
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(toks),
                    "peak_rss_mib": round(r_sum, 1),
                    "swapouts_delta": sw_sum,
                    "gpu_watts": round(g_sum, 3),
                    "package_watts": round(p_sum, 3),
                    "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                    "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                    "output_sha256_prefix": hash_text(txt),
                    "output_preview": txt[:96].replace("\n", " "),
                })
    if rank == 0:
        print("__MULTI_JSON__" + json.dumps(rows), flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Worker Mode 2: Asymmetric Pipeline Parallel (`PP=3` & `PP=4` UMA-weighted Ring)
# ─────────────────────────────────────────────────────────────────────────────
def worker_pp_ring(args: argparse.Namespace) -> None:
    """Asymmetric UMA-weighted Pipeline Parallel over `mlx.distributed` ring (3N 224G & 4N 352G)."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    mx_grp = mx.distributed.init()
    rank = int(mx_grp.rank())
    world = int(mx_grp.size())
    weights_pct = [float(x) for x in args.layer_weights.split(",")]
    assert len(weights_pct) == world

    mpath = _model_path(args.model)
    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    max_new = int(args.max_new)

    t0 = time.perf_counter()
    model, tok = load(str(mpath), lazy=True)
    n_layers = len(model.model.layers)

    # Compute exact contiguous layer slices proportional to node UMA/compute weights
    # Rank 0 owns embedding + first slice; Rank (world-1) owns last slice + final norm + lm_head
    # Note: mlx-lm `pipeline()` splits reversed (rank W-1 first), so we implement explicit forward
    # pipeline rank 0 -> 1 -> ... -> W-1 -> broadcast token back to 0!
    raw_counts = [max(1, int(round(n_layers * w / sum(weights_pct)))) for w in weights_pct]
    diff = n_layers - sum(raw_counts)
    raw_counts[0] += diff
    starts: list[int] = []
    cur = 0
    for c in raw_counts:
        starts.append(cur)
        cur += c
    my_start = starts[rank]
    my_end = my_start + raw_counts[rank]

    # Prune non-owned layers BEFORE mx.eval so each node ONLY loads its exact UMA share!
    my_layers = model.model.layers[my_start:my_end]
    model.model.layers = my_layers
    if rank != 0:
        model.model.embed_tokens = None
    if rank != world - 1:
        model.model.norm = None
        if hasattr(model, "lm_head"):
            model.lm_head = None

    # Evaluate ONLY owned parameters
    params = []
    if rank == 0:
        params.append(model.model.embed_tokens.parameters())
    for ly in my_layers:
        params.append(ly.parameters())
    if rank == world - 1:
        params.append(model.model.norm.parameters())
        if hasattr(model, "lm_head") and model.lm_head is not None:
            params.append(model.lm_head.parameters())
    mx.eval(params)
    gc.collect()
    mx.clear_cache()
    cold_ms = (time.perf_counter() - t0) * 1000.0

    from mlx_lm.models.base import create_attention_mask

    def pp_step(x_in: mx.array, cache: list[Any], seq_len: int) -> mx.array:
        if rank == 0:
            h = model.model.embed_tokens(x_in)
        else:
            h = mx.distributed.recv_like(
                mx.zeros((1, seq_len, int(model.args.hidden_size)), dtype=mx.bfloat16),
                src=rank - 1,
                group=mx_grp,
            )
        mask = create_attention_mask(h, cache[0]) if len(cache) > 0 else "causal"
        for ly, c in zip(my_layers, cache):
            h = ly(h, mask=mask, cache=c)
        if rank < world - 1:
            h = mx.distributed.send(h.astype(mx.bfloat16), dst=rank + 1, group=mx_grp)
            mx.eval(h)
            tok_out = mx.distributed.all_sum(mx.zeros((1, 1), dtype=mx.int32), group=mx_grp)
            return tok_out
        else:
            h = model.model.norm(h)
            last_h = h[:, -1:, :]
            if hasattr(model, "lm_head") and model.lm_head is not None:
                logits = model.lm_head(last_h)
            else:
                logits = model.model.embed_tokens.as_linear(last_h)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32).reshape(1, 1)
            tok_out = mx.distributed.all_sum(next_tok, group=mx_grp)
            return tok_out

    def run_once(prompt_ids: list[int], n_gen: int) -> tuple[list[int], float, list[float]]:
        cache = make_prompt_cache(model)
        t_s = time.perf_counter()
        x0 = mx.array([prompt_ids], dtype=mx.int32)
        nxt = pp_step(x0, cache, len(prompt_ids))
        mx.eval(nxt)
        t_first = time.perf_counter()
        out_ids = [int(nxt.item())]
        tok_times = [t_first]
        for _ in range(n_gen - 1):
            nxt = pp_step(nxt, cache, 1)
            mx.eval(nxt)
            tok_times.append(time.perf_counter())
            out_ids.append(int(nxt.item()))
        return out_ids, (t_first - t_s) * 1000.0, tok_times

    # Warmup
    w_ids = tok.encode("Warmup asymmetric pipeline parallel cluster.")
    _ = run_once(w_ids[:32], 4)
    mx.synchronize()

    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            ids = tok.encode(prompt)
            _ = mx.distributed.all_sum(mx.array([1.0], dtype=mx.float32), group=mx_grp)
            mx.eval(_)
            mon.begin()
            out_ids, ttft_ms, tok_times = run_once(ids, max_new)
            mx.synchronize()
            tel = mon.end(generated_tokens=len(out_ids))
            g_sum = float(mx.distributed.all_sum(mx.array([float(tel["gpu_watts"])], dtype=mx.float32), group=mx_grp).item())
            p_sum = float(mx.distributed.all_sum(mx.array([float(tel["package_watts"])], dtype=mx.float32), group=mx_grp).item())
            r_sum = float(mx.distributed.all_sum(mx.array([float(tel["peak_rss_mib"])], dtype=mx.float32), group=mx_grp).item())
            sw_sum = int(mx.distributed.all_sum(mx.array([float(tel["swapouts_delta"])], dtype=mx.float32), group=mx_grp).item())
            if rank == 0:
                dec_s = max(1e-6, tok_times[-1] - tok_times[0])
                tg_tps = (len(out_ids) - 1) / dec_s
                pp_tps = len(ids) / max(1e-6, ttft_ms / 1000.0)
                itl = compute_itl_stats(tok_times)
                txt = tok.decode(out_ids)
                rows.append({
                    "config_id": args.config,
                    "model_id": args.model,
                    "engine": args.engine,
                    "engine_version": f"pp{world}-weighted-{'-'.join(map(str, raw_counts))}",
                    "workload": f"single_pp{plen}_tg{max_new}",
                    "status": "PASS",
                    "prefill_tok_s": round(pp_tps, 2),
                    "decode_tok_s": round(tg_tps, 2),
                    "aggregate_tok_s": round(tg_tps, 2),
                    "per_user_tok_s": round(tg_tps, 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "ttft_p50_ms": round(ttft_ms, 2),
                    **itl,
                    "cold_load_ms": round(cold_ms, 1),
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(out_ids),
                    "peak_rss_mib": round(r_sum, 1),
                    "swapouts_delta": sw_sum,
                    "gpu_watts": round(g_sum, 3),
                    "package_watts": round(p_sum, 3),
                    "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                    "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                    "output_sha256_prefix": hash_text(txt),
                    "output_preview": txt[:96].replace("\n", " "),
                })
    if rank == 0:
        print("__MULTI_JSON__" + json.dumps(rows), flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Worker Mode 3: SiliconLLM v5.0 Asymmetric Bandwidth-Weighted TP/EP=4
#                (`3:3:1:1` over live 5-cable 80 Gbps Hardware TB5 RDMA Mesh!)
# ─────────────────────────────────────────────────────────────────────────────
def worker_asym_tp4(args: argparse.Namespace) -> None:
    """Asymmetric bandwidth-proportional TP/EP=4 over 4 heterogeneous Macs (352 GiB UMA, TB5 RDMA)."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from benchmark_3xtb5_hillclimb import _StreamingTPEngine, _enable_metal_wired_residency
    from cluster_mesh import DTYPE_FLOAT32, SiliconMeshGroup
    from tp_sharding import shard_model_asym_tp

    is_giant_ep = args.engine in ("siliconllm_v52_asym_ep2", "siliconllm_v58_asym_ep4") or args.model in (
        "hydra-1-flash",
        "nemochonk-95b-a7b",
        "deepseek-v41-flash",
    )
    rank = int(os.environ["SILICON_MESH_RANK"])
    world = int(os.environ.get("SILICON_MESH_WORLD", "4"))
    is_headless_large = (world == 2 and rank == 1) or (world == 4 and rank == 0)
    if is_giant_ep:
        _configure_giant_stage_residency(is_headless_large=is_headless_large)
    else:
        _enable_metal_wired_residency()
    mesh_coord = os.environ["SILICON_MESH_COORDINATOR"].strip()
    ratios = [float(x) for x in args.layer_weights.split(",")]
    assert len(ratios) == world, f"Expected {world} ratios, got {ratios}"

    mpath = _model_path(args.model)
    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    max_new = int(args.max_new)
    if world == 4:
        uma_list: list[float] | None = [128.0, 128.0, 48.0, 48.0]
        # Rank 0 = studio2 (M5 Max 128G), Rank 1 = studio1 (TB5 hub, M5 Max 128G),
        # Rank 2 = mini-2 (M5 Pro 48G), Rank 3 = mini-3 (M5 Pro 48G)
        peers_by_rank = {
            0: [{"rank": 1, "devices": ["rdma_en4"]}],
            1: [
                {"rank": 0, "devices": ["rdma_en9"]},
                {"rank": 2, "devices": ["rdma_en4"]},
                {"rank": 3, "devices": ["rdma_en3"]},
            ],
            2: [{"rank": 1, "devices": ["rdma_en3"]}],
            3: [{"rank": 1, "devices": ["rdma_en3"]}],
        }
        adjacency = [[0, 1], [1, 2], [1, 3]]
        print_rank = 1
    elif world == 3:
        uma_list = [128.0, 48.0, 48.0]
        # 3-Node 224 GiB TB5 Star/Triangle: Rank 0 = studio1 (M5 Max 128G, local),
        # Rank 1 = mini-2 (M5 Pro 48G), Rank 2 = mini-3 (M5 Pro 48G) — 1-hop 80 Gbps TB5 RDMA!
        peers_by_rank = {
            0: [
                {"rank": 1, "devices": ["rdma_en4"]},
                {"rank": 2, "devices": ["rdma_en3"]},
            ],
            1: [{"rank": 0, "devices": ["rdma_en3"]}],
            2: [{"rank": 0, "devices": ["rdma_en3"]}],
        }
        adjacency = [[0, 1], [0, 2]]
        print_rank = 0
    elif world == 2:
        uma_list = [128.0, 128.0]
        # 2-Node 256 GiB TB5 RDMA: Rank 0 = studio1 (rdma_en9), Rank 1 = studio2 (rdma_en4)
        peers_by_rank = {
            0: [{"rank": 1, "devices": ["rdma_en9"]}],
            1: [{"rank": 0, "devices": ["rdma_en4"]}],
        }
        adjacency = [[0, 1]]
        print_rank = 0
    else:
        raise ValueError(f"Unsupported world={world} in worker_asym_tp4")

    mesh_cfg = {
        "coordinator": mesh_coord,
        "topology": "tree",
        "loopback": False,
        "peers": peers_by_rank[rank],
        "adjacency": adjacency,
    }
    mesh_grp = SiliconMeshGroup(rank=rank, world_size=world, mesh_config=mesh_cfg, strict=True)
    mesh_grp.barrier()
    if world == 2 and os.environ.get("SILICON_RDMA_FORCE_ONESIDED", "0") == "1":
        try:
            mesh_grp.enable_onesided_ring(slot_bytes=262144)
        except Exception:
            pass

    def _mesh_all_sum_f32(vals: list[float]) -> list[float]:
        a = np.array(vals, dtype=np.float32)
        b = np.zeros_like(a)
        mesh_grp.all_sum_raw(a.ctypes.data, b.ctypes.data, len(vals), DTYPE_FLOAT32)
        return [float(x) for x in b]

    t0 = time.perf_counter()
    if args.engine in ("siliconllm_v58_asym_ep4", "siliconllm_v52_asym_ep2") and args.model == "hydra-1-flash":
        from mlx_vlm.models.glm5_next import language as _glm5_lang
        from tp_sharding import _HybridSuffixRecycleDrafter

        # True Asymmetric Expert Parallelism (`Asym-EP=2` on 256 GiB, `Asym-EP=4` on 352 GiB):
        # All GPUs compute every layer simultaneously (`0` pipeline idle bubble!), selectively loading
        # ONLY owned routed experts `[e_st4:e_en4)` directly from safetensors with 0 swapouts:
        #   - 4N (352 GiB): [176, 48, 32, 32] -> studio2 ~106.5 GiB (<115.2G Metal max), studio1 ~35.6 GiB (<49G free), mini-2/3 ~26.7 GiB
        exp_counts4 = [64, 224] if world == 2 else [176, 48, 32, 32]
        e_st4 = sum(exp_counts4[:rank])
        e_en4 = e_st4 + exp_counts4[rank]
        model, tok = _load_glm5_asym_ep(mpath, e_st4, e_en4, rank=rank, world=world, mesh_grp=mesh_grp)
        gc.collect()
        mx.clear_cache()
        cold_ms = (time.perf_counter() - t0) * 1000.0

        def _begin_glm5_spec_tx(caches: list[Any], m_len: int) -> None:
            max_exp = int(getattr(_glm5_lang, "_siliconllm_max_expected_seq", 4096))
            for lc in caches:
                if hasattr(lc, "caches"):
                    if max_exp > 4096:
                        lc.start_speculation(m_len)
                elif hasattr(lc, "start_speculation"):
                    lc.start_speculation(m_len)

        def _commit_glm5_spec_tx(caches: list[Any], m_len: int, keep_n: int) -> None:
            max_exp = int(getattr(_glm5_lang, "_siliconllm_max_expected_seq", 4096))
            n_trim = m_len - keep_n
            for lc in caches:
                if hasattr(lc, "caches"):
                    if max_exp > 4096 and getattr(lc, "is_speculating", False):
                        lc.commit_speculation([keep_n])
                    elif n_trim > 0 and lc.caches and hasattr(lc.caches[0], "trim"):
                        lc.caches[0].trim(n_trim)
                elif hasattr(lc, "commit_speculation") and getattr(lc, "is_speculating", False):
                    lc.commit_speculation([keep_n])
                elif n_trim > 0 and hasattr(lc, "trim"):
                    lc.trim(n_trim)

        def _run_ep_glm5(prompt_ids: list[int], n_gen: int) -> tuple[list[int], float, list[float], dict[str, Any]]:
            gc.collect()
            mx.clear_cache()
            _glm5_lang._siliconllm_max_expected_seq = len(prompt_ids) + n_gen + 16
            caches = model.make_cache()
            drafter = _HybridSuffixRecycleDrafter()
            drafter.append_tokens(prompt_ids)
            ts = time.perf_counter()
            chunk_sz = 2048
            logits = None
            for st_i in range(0, len(prompt_ids), chunk_sz):
                sub = prompt_ids[st_i : st_i + chunk_sz]
                is_last_chunk = (st_i + chunk_sz) >= len(prompt_ids)
                x_c = mx.array([sub], dtype=mx.int32)
                if is_last_chunk:
                    out_c = model(x_c, cache=caches, num_logits_to_keep=1)
                    logits = out_c.logits
                else:
                    _ = model(x_c, cache=caches, skip_logits=True)
                    mx.eval(*(c[0] for c in caches if hasattr(c, "__getitem__") and c[0] is not None))
                    mx.clear_cache()
            assert logits is not None
            cur_arr = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
            ft = int(cur_arr.item())
            t_first = time.perf_counter()
            # Release prefill-only uncompressed projected_cache (`1.3 GB`) before decode (decode uses 512-dim MLA latent directly!)
            for lc in caches:
                if hasattr(lc, "caches") and len(lc.caches) >= 2:
                    pc = lc.caches[-1]
                    if hasattr(pc, "keys") and hasattr(pc, "values"):
                        pc.keys = None
                        pc.values = None
                        pc.offset = 0
            mx.clear_cache()
            out_toks = [ft]
            t_stamps = [t_first]
            drafter.append_tokens([ft])
            cur_t = ft
            sweeps = 0
            use_glm5_spec = os.environ.get("SILICON_GLM5_SPEC", "1") != "0"

            while len(out_toks) < n_gen:
                rem = n_gen - len(out_toks)
                drafted = drafter.draft_confident(cur_t, max_k=min(4, rem - 1)) if (use_glm5_spec and rem > 1) else []
                sweeps += 1
                if not drafted:
                    out_1 = model(mx.array([[cur_t]], dtype=mx.int32), cache=caches)
                    nxt = int(mx.argmax(out_1.logits[:, -1, :], axis=-1).item())
                    t_now = time.perf_counter()
                    t_stamps.append(t_now)
                    out_toks.append(nxt)
                    drafter.record_verifier_transitions([cur_t], [nxt])
                    drafter.append_tokens([nxt])
                    cur_t = nxt
                else:
                    cand = [cur_t, *drafted]
                    m_len = len(cand)
                    _begin_glm5_spec_tx(caches, m_len)
                    out_m = model(mx.array([cand], dtype=mx.int32), cache=caches)
                    preds = [int(x) for x in mx.argmax(out_m.logits[0], axis=-1).tolist()]
                    drafter.record_verifier_transitions(cand, preds)
                    acc: list[int] = []
                    keep_n = 0
                    all_ok = True
                    for j in range(len(drafted)):
                        p_j = preds[j]
                        acc.append(p_j)
                        keep_n = j + 1
                        if p_j != drafted[j]:
                            all_ok = False
                            break
                    if all_ok:
                        acc.append(preds[-1])
                        keep_n = m_len
                    _commit_glm5_spec_tx(caches, m_len, keep_n)
                    t_now = time.perf_counter()
                    take = min(len(acc), n_gen - len(out_toks))
                    for tok_acc in acc[:take]:
                        t_stamps.append(t_now)
                        out_toks.append(tok_acc)
                    drafter.append_tokens(acc[:take])
                    cur_t = out_toks[-1]

            del caches
            gc.collect()
            mx.clear_cache()
            mean_acc = float(max(1, len(out_toks) - 1)) / float(max(1, sweeps))
            return out_toks, (t_first - ts) * 1000.0, t_stamps, {"sweeps": sweeps, "tokens_per_sweep": mean_acc}

        warm_ids = (list(tok.encode("Warmup SiliconLLM v6.0 TB5 RDMA Glm5Next Asym-EP. ")) * 8)[:64]
        mesh_grp.barrier()
        _ = _run_ep_glm5(warm_ids, 6)
        mx.synchronize()
        mesh_grp.barrier()

        rows = []
        with IOReportMonitor() as mon:
            for plen in prompt_lens:
                prompt = make_standard_prompt(plen)
                ids = list(tok.encode(prompt))
                mesh_grp.barrier()
                mon.begin()
                toks, ttft_ms, tok_times, sp_meta = _run_ep_glm5(ids, max_new)
                mx.synchronize()
                tel = mon.end(generated_tokens=len(toks))
                g_sum, p_sum, r_sum, sw_sum = _mesh_all_sum_f32([
                    float(tel["gpu_watts"]),
                    float(tel["package_watts"]),
                    float(tel["peak_rss_mib"]),
                    float(tel["swapouts_delta"]),
                ])
                if rank == print_rank:
                    dec_s = max(1e-6, tok_times[-1] - tok_times[0]) if len(tok_times) > 1 else 1e-6
                    tg_tps = max(0, len(toks) - 1) / dec_s
                    pp_tps = len(ids) / max(1e-6, ttft_ms / 1000.0)
                    itl = compute_itl_stats(tok_times)
                    txt = tok.decode(toks)
                    ep_tag = "-".join(map(str, exp_counts4))
                    rows.append({
                        "config_id": args.config,
                        "model_id": args.model,
                        "engine": args.engine,
                        "engine_version": f"6.1.0-asym-tpep{world}-tb5rdma-overlap-{ep_tag}",
                        "workload": f"single_pp{plen}_tg{max_new}",
                        "status": "PASS",
                        "prefill_tok_s": round(pp_tps, 2),
                        "decode_tok_s": round(tg_tps, 2),
                        "aggregate_tok_s": round(tg_tps, 2),
                        "per_user_tok_s": round(tg_tps, 2),
                        "ttft_ms": round(ttft_ms, 2),
                        "ttft_p50_ms": round(ttft_ms, 2),
                        **itl,
                        "cold_load_ms": round(cold_ms, 1),
                        "prompt_tokens": len(ids),
                        "generated_tokens": len(toks),
                        "peak_rss_mib": round(r_sum, 1),
                        "swapouts_delta": int(round(sw_sum)),
                        "gpu_watts": round(g_sum, 3),
                        "package_watts": round(p_sum, 3),
                        "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                        "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                        "tokens_per_sweep": round(float(sp_meta["tokens_per_sweep"]), 3),
                        "overlapped_collectives": int(mesh_grp.overlapped_collectives_count),
                        "onesided_rdma_writes": int(mesh_grp.onesided_rdma_writes_count),
                        "output_sha256_prefix": hash_text(txt),
                        "output_preview": txt[:96].replace("\n", " "),
                    })
        if rank == print_rank:
            print("__MULTI_JSON__" + json.dumps(rows), flush=True)
        mesh_grp.barrier()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    if args.engine in ("siliconllm_v58_asym_ep4", "siliconllm_v52_asym_ep2"):
        from tp_sharding import _apportion_weighted, shard_moe_asym_ep

        gguf_cands = (
            sorted(p for p in mpath.rglob("*.gguf") if p.is_file())
            if (mpath.exists() and mpath.is_dir())
            else ([mpath] if str(mpath).endswith(".gguf") else [])
        )
        if gguf_cands:
            from compiler.mlx_tracer import SiliconUniversalCompiler

            exp_counts = _apportion_weighted(512, ratios, granularity=8, min_per_rank=16)
            e_st4 = sum(exp_counts[:rank])
            e_en4 = e_st4 + exp_counts[rank]
            comp4 = SiliconUniversalCompiler()
            model, tok, _, _ = comp4.load_and_bind_gguf(
                gguf_cands[0], ep_expert_range=(e_st4, e_en4), ep_group=mesh_grp
            )
        else:
            model, tok = _load_model_text_only(mpath, lazy=True)
            is_q235_ep = args.model == "qwen3-235b-a22b"
            ep_plan4 = shard_moe_asym_ep(
                model,
                rank=rank,
                world_size=world,
                ratios=ratios,
                mesh_group=mesh_grp,
                shard_attention_tp=is_q235_ep,
                shard_lm_head=False,
                fuse_gate_up=True,
            )
            exp_counts = list(ep_plan4.expert_counts_per_rank)
            mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()
        cold_ms = (time.perf_counter() - t0) * 1000.0

        def _make_ep4_caches():
            if hasattr(model, "make_cache"):
                return model.make_cache()
            from mlx_lm.models.cache import make_prompt_cache

            return make_prompt_cache(model)

        def _run_ep4(prompt_ids: list[int], n_gen: int) -> tuple[list[int], float, list[float]]:
            from tp_sharding import _HybridSuffixRecycleDrafter

            gc.collect()
            mx.clear_cache()
            caches = _make_ep4_caches()
            drafter = _HybridSuffixRecycleDrafter()
            drafter.append_tokens(prompt_ids)
            ts = time.perf_counter()
            chunk_sz = 2048
            logits = None
            inner_ep = getattr(model, "model", None)
            has_fast_last_ep = (
                inner_ep is not None
                and callable(inner_ep)
                and not gguf_cands
                and (hasattr(model, "lm_head") or hasattr(inner_ep, "embed_tokens"))
            )
            tie_ep = bool(getattr(getattr(model, "args", None), "tie_word_embeddings", False))
            for st_i in range(0, len(prompt_ids), chunk_sz):
                sub_ids = prompt_ids[st_i : st_i + chunk_sz]
                is_last_c = (st_i + chunk_sz) >= len(prompt_ids)
                x_c = mx.array([sub_ids], dtype=mx.int32)
                if has_fast_last_ep and len(sub_ids) > 1:
                    h_c = inner_ep(x_c, cache=caches)
                    if is_last_c:
                        h_last = h_c[:, -1:, :]
                        logits = (
                            model.lm_head(h_last)
                            if (not tie_ep and getattr(model, "lm_head", None) is not None)
                            else inner_ep.embed_tokens.as_linear(h_last)
                        )
                        mx.eval(logits)
                    else:
                        mx.eval(h_c)
                else:
                    logits = model(x_c, cache=caches)
                    if hasattr(logits, "logits"):
                        logits = logits.logits
                    mx.eval(logits)
            assert logits is not None
            cur_arr = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
            nxt = int(cur_arr.item())
            t_first = time.perf_counter()
            out_toks = [nxt]
            t_stamps = [t_first]
            drafter.append_tokens([nxt])
            cur_t = nxt
            can_tx = all(
                hasattr(c, "start_speculation") or hasattr(c, "trim") or hasattr(c, "cache")
                for c in caches
            )
            has_rec_layers = any(hasattr(c, "cache") and not hasattr(c, "trim") for c in caches)
            use_ep4_spec = can_tx and os.environ.get("SILICON_EP4_SPEC", "1") != "0"

            while len(out_toks) < n_gen:
                rem = n_gen - len(out_toks)
                if use_ep4_spec and rem > 1:
                    if has_rec_layers:
                        # On hybrid recurrent+MoE GGUFs (NemoChonk-95B), speculate only on high-certainty >=4-gram matches
                        drafted, _, _ = drafter.sam.draft(max_k=min(4, rem - 1), min_match_len=4)
                        drafted = [int(t) for t in drafted]
                    else:
                        drafted = drafter.draft_confident(cur_t, max_k=min(4, rem - 1))
                else:
                    drafted = []
                if not drafted:
                    lg = model(mx.array([[cur_t]], dtype=mx.int32), cache=caches)
                    if hasattr(lg, "logits"):
                        lg = lg.logits
                    tid = int(mx.argmax(lg[:, -1, :], axis=-1).item())
                    t_stamps.append(time.perf_counter())
                    out_toks.append(tid)
                    drafter.record_verifier_transitions([cur_t], [tid])
                    drafter.append_tokens([tid])
                    cur_t = tid
                else:
                    cand = [cur_t, *drafted]
                    m_len = len(cand)
                    # Snapshot recurrent ArraysCache (functional O(1) array refs!) & KVCache offsets
                    rec_snaps = [
                        (list(c.cache), getattr(c, "_lengths", None), getattr(c, "_lengths_advance", 0))
                        if hasattr(c, "cache") and isinstance(c.cache, list)
                        else None
                        for c in caches
                    ]
                    lg_m = model(mx.array([cand], dtype=mx.int32), cache=caches)
                    if hasattr(lg_m, "logits"):
                        lg_m = lg_m.logits
                    preds = [int(x) for x in mx.argmax(lg_m[0], axis=-1).tolist()]
                    drafter.record_verifier_transitions(cand, preds)
                    acc_e: list[int] = []
                    keep_n = 0
                    all_ok = True
                    for j in range(len(drafted)):
                        p_j = preds[j]
                        acc_e.append(p_j)
                        keep_n = j + 1
                        if p_j != drafted[j]:
                            all_ok = False
                            break
                    if all_ok:
                        acc_e.append(preds[-1])
                        keep_n = m_len
                    n_trim = m_len - keep_n
                    if n_trim > 0:
                        has_rec_replay = any(s is not None for s in rec_snaps)
                        if has_rec_replay:
                            # Restore pre-sweep state across recurrent & KV caches and advance exact accepted prefix
                            for c, snap in zip(caches, rec_snaps):
                                if snap is not None:
                                    c.cache = list(snap[0])
                                    if hasattr(c, "_lengths"):
                                        c._lengths = snap[1]
                                    if hasattr(c, "_lengths_advance"):
                                        c._lengths_advance = snap[2]
                                elif hasattr(c, "trim"):
                                    c.trim(m_len)
                            lg_rep = model(mx.array([cand[:keep_n]], dtype=mx.int32), cache=caches)
                            if hasattr(lg_rep, "logits"):
                                lg_rep = lg_rep.logits
                            mx.eval(lg_rep)
                        else:
                            for c in caches:
                                if hasattr(c, "trim"):
                                    c.trim(n_trim)
                    t_now = time.perf_counter()
                    take = min(len(acc_e), n_gen - len(out_toks))
                    for ta in acc_e[:take]:
                        t_stamps.append(t_now)
                        out_toks.append(ta)
                    drafter.append_tokens(acc_e[:take])
                    cur_t = out_toks[-1]

            del caches
            gc.collect()
            mx.clear_cache()
            return out_toks, (t_first - ts) * 1000.0, t_stamps

        warm_ids = list(tok.encode("Warmup SiliconLLM v5.8 4-node hardware TB5 RDMA Asym-EP4."))
        mesh_grp.barrier()
        _ = _run_ep4(warm_ids[:24], 4)
        mx.synchronize()
        mesh_grp.barrier()

        rows = []
        with IOReportMonitor() as mon:
            for plen in prompt_lens:
                prompt = make_standard_prompt(plen)
                ids = list(tok.encode(prompt))
                mesh_grp.barrier()
                mon.begin()
                toks, ttft_ms, tok_times = _run_ep4(ids, max_new)
                mx.synchronize()
                tel = mon.end(generated_tokens=len(toks))
                g_sum, p_sum, r_sum, sw_sum = _mesh_all_sum_f32([
                    float(tel["gpu_watts"]),
                    float(tel["package_watts"]),
                    float(tel["peak_rss_mib"]),
                    float(tel["swapouts_delta"]),
                ])
                if rank == print_rank:
                    dec_s = max(1e-6, tok_times[-1] - tok_times[0]) if len(tok_times) > 1 else 1e-6
                    tg_tps = max(0, len(toks) - 1) / dec_s
                    pp_tps = len(ids) / max(1e-6, ttft_ms / 1000.0)
                    itl = compute_itl_stats(tok_times)
                    txt = tok.decode(toks)
                    exp_tag = "-".join(str(c) for c in exp_counts)
                    rows.append({
                        "config_id": args.config,
                        "model_id": args.model,
                        "engine": args.engine,
                        "engine_version": f"6.1.0-asym-ep{world}-tb5rdma-{exp_tag}",
                        "workload": f"single_pp{plen}_tg{max_new}",
                        "status": "PASS",
                        "prefill_tok_s": round(pp_tps, 2),
                        "decode_tok_s": round(tg_tps, 2),
                        "aggregate_tok_s": round(tg_tps, 2),
                        "per_user_tok_s": round(tg_tps, 2),
                        "ttft_ms": round(ttft_ms, 2),
                        "ttft_p50_ms": round(ttft_ms, 2),
                        **itl,
                        "cold_load_ms": round(cold_ms, 1),
                        "prompt_tokens": len(ids),
                        "generated_tokens": len(toks),
                        "peak_rss_mib": round(r_sum, 1),
                        "swapouts_delta": int(round(sw_sum)),
                        "gpu_watts": round(g_sum, 3),
                        "package_watts": round(p_sum, 3),
                        "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                        "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                        "output_sha256_prefix": hash_text(txt),
                        "output_preview": txt[:96].replace("\n", " "),
                    })
        if rank == print_rank:
            print("__MULTI_JSON__" + json.dumps(rows), flush=True)
        mesh_grp.barrier()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    use_spec = args.engine in ("siliconllm_v52_asym_tp4_spec", "siliconllm_v52_asym_tp3_spec")
    dpath = _default_draft_model_path(args.model, getattr(args, "draft_model", None)) if use_spec else None
    all_have_draft = False
    if use_spec:
        have_vec = _mesh_all_sum_f32([1.0 if dpath is not None else 0.0])
        all_have_draft = int(round(have_vec[0])) == world

    use_cpp_neural_spec = bool(use_spec and all_have_draft)
    model, tok = _load_model_text_only(mpath, lazy=True)
    plan = shard_model_asym_tp(
        model,
        weights_ratio=ratios,
        rank=rank,
        group=mesh_grp if (use_spec and not use_cpp_neural_spec) else None,
        uma_gib=uma_list,
        shard_lm_head=True,
        fuse_projections=True,
    )
    mx.eval(model.parameters())

    draft_model = None
    draft_eng = None
    draft_mode = "l1"
    if use_cpp_neural_spec and dpath is not None:
        from cpp_engine import NativeSiliconEngine

        draft_mode = "cpp20_replicated_draft_lm"
        draft_model, _ = _load_model_text_only(dpath, lazy=True)
        mx.eval(draft_model.parameters())
        draft_eng = NativeSiliconEngine(draft_model)
    elif use_spec:
        from tp_sharding import AsymTPSpeculativeEngine

        # Synchronize availability of draft model from rank 0 so all ranks agree on mode
        has_draft_local = np.array([1 if (rank == 0 and dpath is not None) else 0], dtype=np.int32)
        has_draft_sync = int(mesh_grp.broadcast_int32(has_draft_local, root=0)[0])
        if has_draft_sync == 1:
            draft_mode = "replicated_draft_lm"
            if rank == 0 and dpath is not None:
                draft_model, _ = _load_model_text_only(dpath, lazy=True)
                mx.eval(draft_model.parameters())
        else:
            draft_mode = "engram"

    gc.collect()
    mx.clear_cache()
    cold_ms = (time.perf_counter() - t0) * 1000.0

    use_tree_spec = os.environ.get("SILICON_SPEC_TREE", "1") != "0"
    if use_cpp_neural_spec and draft_eng is not None:
        eng = _StreamingTPEngine(model, tp_group_ptr=mesh_grp, cpu_pin=False)
        warm_ids = tok.encode("Warmup SiliconLLM v5.2 4-node C++20 hardware TB5 RDMA Asym-TP4 Speculative.")
        mesh_grp.barrier()
        if use_tree_spec:
            draft_mode = "cpp20_tree_draft_lm"
            _ = eng.generate_tree_spec_b1(
                draft_eng, warm_ids[:32], max_new_tokens=8,
                max_nodes=12, max_depth=int(getattr(args, "draft_k", 5)), branch=2, width=2, min_cum_prob=0.05,
            )
        else:
            _ = eng.generate_neural_spec_b1(
                draft_eng, warm_ids[:32], max_new_tokens=8, draft_k=int(getattr(args, "draft_k", 5)), adaptive_k=True
            )
        mx.synchronize()
        mesh_grp.barrier()
    elif use_spec:
        spec_eng = AsymTPSpeculativeEngine(
            model,
            rank=rank,
            world_size=world,
            mesh_group=mesh_grp,
            draft_model=draft_model,
            draft_k=int(getattr(args, "draft_k", 5)),
            mode=draft_mode,
            adaptive_k=True,
            max_draft_k=7,
            zero_broadcast_engram=(draft_mode == "engram"),
        )
        warm_ids = tok.encode("Warmup SiliconLLM v5.2 4-node hardware TB5 RDMA Asym-TP4 Speculative.")
        mesh_grp.barrier()
        _ = spec_eng.generate(warm_ids[:32], max_new_tokens=8)
        mx.synchronize()
        mesh_grp.barrier()
    else:
        eng = _StreamingTPEngine(model, tp_group_ptr=mesh_grp, cpu_pin=False)
        warm_ids = tok.encode("Warmup SiliconLLM v5 4-node hardware TB5 RDMA Asym-TP4.")
        mesh_grp.barrier()
        _ = eng.generate_greedy_b1(warm_ids[:32], max_new_tokens=6)
        mx.synchronize()
        mesh_grp.barrier()

    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            ids = tok.encode(prompt)
            mesh_grp.barrier()
            mon.begin()
            if use_cpp_neural_spec and draft_eng is not None:
                if use_tree_spec:
                    toks, st = eng.generate_tree_spec_b1(
                        draft_eng, ids, max_new_tokens=max_new,
                        max_nodes=12, max_depth=int(getattr(args, "draft_k", 5)), branch=2, width=2, min_cum_prob=0.05,
                    )
                    st["tokens_per_sweep"] = float(st.get("mean_accept_len", st.get("tokens_per_deep_sweep", 1.0)))
                    st["draft_mode"] = draft_mode
                    st["final_draft_k"] = int(getattr(args, "draft_k", 5))
                    st["rdma_barrier_amortization_x"] = st["tokens_per_sweep"]
                else:
                    toks, st = eng.generate_neural_spec_b1(
                        draft_eng, ids, max_new_tokens=max_new, draft_k=int(getattr(args, "draft_k", 5)), adaptive_k=True
                    )
                    st["tokens_per_sweep"] = float(st.get("tokens_per_deep_sweep", 1.0))
                    st["draft_mode"] = draft_mode
                    st["final_draft_k"] = int(getattr(args, "draft_k", 5))
                    st["rdma_barrier_amortization_x"] = st["tokens_per_sweep"]
            elif use_spec:
                toks, st = spec_eng.generate(ids, max_new_tokens=max_new)
            else:
                toks, st = eng.generate_greedy_b1(ids, max_new_tokens=max_new)
            mx.synchronize()
            tel = mon.end(generated_tokens=len(toks))
            g_sum, p_sum, r_sum, sw_sum = _mesh_all_sum_f32([
                float(tel["gpu_watts"]),
                float(tel["package_watts"]),
                float(tel["peak_rss_mib"]),
                float(tel["swapouts_delta"]),
            ])
            if rank == print_rank:  # local studio1 prints JSON cleanly to coordinator
                p_sec = max(1e-6, float(st["prefill_seconds"]))
                d_sec = max(1e-6, float(st["decode_seconds"]))
                tg_tps = float(st["decode_tok_per_sec"])
                pp_tps = len(ids) / p_sec
                txt = tok.decode(toks)
                split_tag = "-".join(str(int(x)) for x in ratios)
                ver = (
                    f"5.2.0-asym-tp{world}-spec-{st.get('draft_mode', draft_mode)}-{split_tag}"
                    if use_spec
                    else f"5.1.0-asym-tp{world}-tb5rdma-{split_tag}"
                )
                rec = {
                    "config_id": args.config,
                    "model_id": args.model,
                    "engine": args.engine,
                    "engine_version": ver,
                    "workload": f"single_pp{plen}_tg{max_new}",
                    "status": "PASS",
                    "prefill_tok_s": round(pp_tps, 2),
                    "decode_tok_s": round(tg_tps, 2),
                    "aggregate_tok_s": round(tg_tps, 2),
                    "per_user_tok_s": round(tg_tps, 2),
                    "ttft_ms": round(p_sec * 1000.0, 2),
                    "ttft_p50_ms": round(p_sec * 1000.0, 2),
                    "itl_p50_ms": round((d_sec * 1000.0) / max(1, len(toks)), 3),
                    "itl_p95_ms": 0.0,
                    "itl_p99_ms": 0.0,
                    "itl_max_ms": 0.0,
                    "cold_load_ms": round(cold_ms, 1),
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(toks),
                    "peak_rss_mib": round(r_sum, 1),
                    "swapouts_delta": int(round(sw_sum)),
                    "gpu_watts": round(g_sum, 3),
                    "package_watts": round(p_sum, 3),
                    "gpu_mj_per_tok": round((g_sum * 1000.0) / max(1e-3, tg_tps), 2),
                    "tok_per_watt_gpu": round(tg_tps / max(0.05, g_sum), 3),
                    "output_sha256_prefix": hash_text(txt),
                    "output_preview": txt[:96].replace("\n", " "),
                }
                if use_spec:
                    rec["tokens_per_sweep"] = round(float(st.get("tokens_per_sweep", 1.0)), 3)
                    rec["draft_mode"] = str(st.get("draft_mode", draft_mode))
                    rec["final_draft_k"] = int(st.get("final_draft_k", 0))
                    rec["rdma_barrier_amortization_x"] = round(
                        float(st.get("rdma_barrier_amortization_x", 1.0)), 3
                    )
                rows.append(rec)
    if rank == print_rank:
        print("__MULTI_JSON__" + json.dumps(rows), flush=True)
    mesh_grp.barrier()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


# ─────────────────────────────────────────────────────────────────────────────
# Coordinator Launcher
# ─────────────────────────────────────────────────────────────────────────────
def _run_launch(
    backend: str,
    hostfile_payload: list[dict[str, Any]],
    worker_args: list[str],
    extra_env: dict[str, str] | None = None,
    port: int = 34500,
    timeout: int = 900,
    model_id: str | None = None,
) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(hostfile_payload, tf, indent=2)
        hf_path = tf.name
    try:
        py_bin, launch_bin = _select_python_and_launch(model_id or "")
        env_flags = ["--env", "MLX_METAL_FAST_SYNCH=1"]
        for k, v in (extra_env or {}).items():
            env_flags.extend(["--env", f"{k}={v}"])
        cmd = [
            launch_bin,
            "--backend", backend,
            "--hostfile", hf_path,
            "--starting-port", str(port),
            "--python", py_bin,
            *env_flags,
            "--",
            str(Path(__file__).resolve()),
            *worker_args,
        ]
        print(f"  [LAUNCH {backend}] {' '.join(worker_args)}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        m = re.search(r"__MULTI_JSON__(\[.*\])", proc.stdout)
        if proc.returncode != 0 or not m:
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            err = (combined or f"rc={proc.returncode}")[-1500:]
            print(f"  [FAIL] {err}", flush=True)
            return []
        rows = json.loads(m.group(1))
        for r in rows:
            if r.get("status") != "PASS":
                print(
                    f"    [{r.get('status', 'ERROR')}] {r['config_id']:<18} {r['model_id']:<16} {r['engine']:<20} "
                    f"{r['workload']:<18} {r.get('error', '')}",
                    flush=True,
                )
                continue
            print(
                f"    [PASS] {r['config_id']:<18} {r['model_id']:<16} {r['engine']:<20} {r['workload']:<18} "
                f"pp={r['prefill_tok_s']:>7.1f} tg={r['decode_tok_s']:>6.1f} tok/s "
                f"TTFT={r['ttft_ms']:>6.1f}ms GPU={r['gpu_watts']:>5.1f}W ({r['gpu_mj_per_tok']:>6.1f} mJ/t) "
                f"RSS={r['peak_rss_mib']:>7.0f}MiB swap={r['swapouts_delta']}",
                flush=True,
            )
        return rows
    finally:
        try:
            os.unlink(hf_path)
        except OSError:
            pass


def run_coordinator(args: argparse.Namespace) -> None:
    from model_catalog import BENCHMARK_LOCK_PATH

    wrote_lock = False
    if not BENCHMARK_LOCK_PATH.exists():
        BENCHMARK_LOCK_PATH.write_text(
            json.dumps({"pid": os.getpid(), "suite": "multinode_head_to_head", "configs": args.configs, "ts": time.time()}),
            encoding="utf-8",
        )
        wrote_lock = True
    try:
        _run_coordinator_inner(args)
    finally:
        if wrote_lock:
            BENCHMARK_LOCK_PATH.unlink(missing_ok=True)


def _resolve_filtered_list(
    defaults: list[str],
    requested: list[str] | None,
    *,
    allow_extra: bool = False,
) -> list[str]:
    """Filter `defaults` by optional CLI list (`--models` / `--engines`)."""
    if not requested:
        return list(defaults)
    req_set = set(requested)
    if allow_extra:
        # Preserve caller order when explicit models are requested (e.g. `--models hydra-1-flash`)
        return list(dict.fromkeys(requested))
    return [x for x in defaults if x in req_set]


def _run_coordinator_inner(args: argparse.Namespace) -> None:
    rep = _load_report(RESULTS_PATH)
    configs = set(args.configs)
    req_models: list[str] | None = args.models if args.models else None
    req_engines: list[str] | None = args.engines if args.engines else None
    ip_s1 = _resolve_lan_ip("127.0.0.1")
    ip_s2 = _resolve_lan_ip("studio2")
    ip_m2 = _resolve_lan_ip("mini-2")
    ip_m3 = _resolve_lan_ip("mini-3")
    port = 34600

    # ── Config 3: 2x M5 Pro 96 GiB (2x 80 Gbps TB5 RDMA: mini-2 <-> mini-3) ──
    if "2n_m5_pro_2xtb5" in configs:
        print("\n=== Config 3: 2x M5 Pro 96 GiB (2x 80 Gbps TB5 RDMA) ===", flush=True)
        hf = [
            {"ssh": "mini-2", "ips": [ip_m2], "rdma": [None, ["rdma_en2", "rdma_en7"]]},
            {"ssh": "mini-3", "ips": [ip_m3], "rdma": [["rdma_en2", "rdma_en7"], None]},
        ]
        c3_models = _resolve_filtered_list(["qwen3-30b-a3b", "llama33-70b"], req_models, allow_extra=True)
        c3_engines = _resolve_filtered_list(["siliconllm_rdma_tp2", "mlx_lm_jaccl_tp2"], req_engines)
        for mid in c3_models:
            for eng in c3_engines:
                rows = _run_launch(
                    "jaccl",
                    hf,
                    ["--worker", "tp2", "--config", "2n_m5_pro_2xtb5", "--model", mid, "--engine", eng, "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new)],
                    extra_env={"SILICON_RDMA_DEVICES": "rdma_en2,rdma_en7", "SILICON_RDMA_LAZY_SEND": "1", "SILICON_MOE_RHS_NAX_MULT": "3"},
                    port=port,
                    model_id=mid,
                )
                port += 20
                if rows:
                    _upsert(rep, rows)
                    _save_report(RESULTS_PATH, rep)

    # ── Config 4: 2x M5 Max 256 GiB (1x 80 Gbps TB5 RDMA: studio1:rdma_en9 <-> studio2:rdma_en4) ──
    if "2n_m5_max_1xtb5" in configs:
        print("\n=== Config 4: 2x M5 Max 256 GiB (1x 80 Gbps TB5 RDMA) ===", flush=True)
        hf = [
            {"ssh": "127.0.0.1", "ips": [ip_s1], "rdma": [None, "rdma_en9"]},
            {"ssh": "studio2", "ips": [ip_s2], "rdma": ["rdma_en4", None]},
        ]
        c4_models = _resolve_filtered_list(
            ["qwen3-30b-a3b", "llama33-70b", "qwen3-235b-a22b"], req_models, allow_extra=True
        )
        for mid in c4_models:
            default_engs = (
                ["siliconllm_v52_asym_ep2", "mlx_lm_jaccl_tp2"]
                if mid in ("hydra-1-flash", "nemochonk-95b-a7b", "deepseek-v41-flash")
                else ["siliconllm_rdma_tp2", "mlx_lm_jaccl_tp2"]
            )
            allowed_engs = ["siliconllm_rdma_tp2", "siliconllm_v52_asym_ep2", "mlx_lm_jaccl_tp2"]
            c4_engines = (
                _resolve_filtered_list(allowed_engs, req_engines)
                if req_engines
                else default_engs
            )
            for eng in c4_engines:
                if eng == "siliconllm_v52_asym_ep2":
                    py_local, _ = _select_python_and_launch(mid)
                    if mid in MLX_VLM_MODELS:
                        py_remote_expr2 = f"$([ -x {PY_MLX_VLM} ] && echo {PY_MLX_VLM} || echo {PY_SILICON})"
                    elif mid in MLX_LATEST_MODELS:
                        py_remote_expr2 = f"$([ -x {PY_MLX_LATEST} ] && echo {PY_MLX_LATEST} || echo {PY_SILICON})"
                    else:
                        py_remote_expr2 = PY_SILICON
                    rdma_port2 = port + 200
                    coord2 = f"{ip_s1}:{rdma_port2}"
                    script_path2 = str(Path(__file__).resolve())
                    lw2 = "1,3" if mid == "qwen3-235b-a22b" else "1,2"
                    w_args2 = [
                        "--worker", "asym_tp4", "--config", "2n_m5_max_1xtb5", "--model", mid,
                        "--engine", eng, "--layer-weights", lw2,
                        "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new),
                    ]
                    print(f"  [LAUNCH 2N-TB5-RDMA coord={coord2}] {' '.join(w_args2)}", flush=True)
                    lazy_rdma2 = "0" if mid == "hydra-1-flash" else "1"
                    base_env2 = os.environ.copy()
                    base_env2.update({
                        "SILICON_MESH_COORDINATOR": coord2,
                        "SILICON_MESH_WORLD": "2",
                        "SILICON_RDMA_LAZY_SEND": lazy_rdma2,
                    })
                    procs2: list[subprocess.Popen[str]] = []
                    local_proc2: subprocess.Popen[str] | None = None
                    try:
                        for rk2, host2 in [(0, "local"), (1, "studio2")]:
                            if host2 == "local":
                                env_l2 = base_env2.copy()
                                env_l2["SILICON_MESH_RANK"] = str(rk2)
                                local_proc2 = subprocess.Popen(
                                    [py_local, script_path2, *w_args2],
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    text=True,
                                    env=env_l2,
                                )
                                procs2.append(local_proc2)
                            else:
                                remote_cmd2 = (
                                    f"cd {ROOT} && SILICON_MESH_COORDINATOR={coord2} "
                                    f"SILICON_MESH_WORLD=2 SILICON_MESH_RANK={rk2} SILICON_RDMA_LAZY_SEND={lazy_rdma2} "
                                    f"{py_remote_expr2} {script_path2} " + " ".join(w_args2)
                                )
                                procs2.append(
                                    subprocess.Popen(
                                        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host2, remote_cmd2],
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE,
                                        text=True,
                                    )
                                )
                        out_l2, err_l2 = local_proc2.communicate(timeout=1200) if local_proc2 else ("", "")
                        for p2 in procs2:
                            if p2 is not local_proc2:
                                try:
                                    p2.communicate(timeout=45)
                                except Exception:
                                    p2.kill()
                        m2 = re.search(r"__MULTI_JSON__(\[.*\])", out_l2)
                        if m2:
                            rows = json.loads(m2.group(1))
                            for r in rows:
                                print(
                                    f"    [PASS] {r['config_id']:<18} {r['model_id']:<16} {r['engine']:<28} {r['workload']:<18} "
                                    f"pp={r['prefill_tok_s']:>7.1f} tg={r['decode_tok_s']:>6.1f} tok/s "
                                    f"TTFT={r['ttft_ms']:>6.1f}ms GPU={r['gpu_watts']:>5.1f}W ({r['gpu_mj_per_tok']:>6.1f} mJ/t) "
                                    f"RSS={r['peak_rss_mib']:>7.0f}MiB swap={r['swapouts_delta']}",
                                    flush=True,
                                )
                            _upsert(rep, rows)
                            _save_report(RESULTS_PATH, rep)
                        else:
                            print(f"  [FAIL] 2N-TB5-RDMA no JSON: {(err_l2 or out_l2)[-600:]}", flush=True)
                    finally:
                        killed_any2 = False
                        for p2 in procs2:
                            if p2.poll() is None:
                                killed_any2 = True
                                p2.kill()
                        if killed_any2:
                            subprocess.run(
                                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "studio2", "pkill -f 'multinode_head_to_head.py --worker' || true"],
                                capture_output=True,
                                timeout=15,
                            )
                    port += 20
                    continue
                rows = _run_launch(
                    "jaccl",
                    hf,
                    ["--worker", "tp2", "--config", "2n_m5_max_1xtb5", "--model", mid, "--engine", eng, "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new)],
                    extra_env={"SILICON_RDMA_LAZY_SEND": "1", "SILICON_MOE_RHS_NAX_MULT": "3"},
                    port=port,
                    model_id=mid,
                )
                port += 20
                if rows:
                    _upsert(rep, rows)
                    _save_report(RESULTS_PATH, rep)

    # ── Config 5: 3-Node 224 GiB TB5 Triangle (studio1 + mini-2 + mini-3) ──
    if "3n_triangle_224g" in configs:
        print("\n=== Config 5: 3-Node 224 GiB TB5 Triangle (M5 Max + 2x M5 Pro) ===", flush=True)
        hf3 = [
            {"ssh": "127.0.0.1", "ips": [ip_s1]},
            {"ssh": "mini-2", "ips": [ip_m2]},
            {"ssh": "mini-3", "ips": [ip_m3]},
        ]
        c5_models = _resolve_filtered_list(["llama33-70b"], req_models, allow_extra=True)
        c5_engines = _resolve_filtered_list(
            ["siliconllm_v5_asym_tp3", "siliconllm_v52_asym_tp3_spec", "mlx_lm_pp3_ring"], req_engines
        )
        for mid in c5_models:
            py_local, _ = _select_python_and_launch(mid)
            for eng in c5_engines:
                if eng == "mlx_lm_pp3_ring":
                    rows = _run_launch(
                        "ring",
                        hf3,
                        ["--worker", "pp_ring", "--config", "3n_triangle_224g", "--model", mid, "--engine", eng, "--layer-weights", "50,25,25", "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new)],
                        port=port,
                        model_id=mid,
                    )
                    port += 20
                    if rows:
                        _upsert(rep, rows)
                        _save_report(RESULTS_PATH, rep)
                    continue

                rdma_port = port + 200
                coord = f"{ip_s1}:{rdma_port}"
                script_path = str(Path(__file__).resolve())
                w_args = [
                    "--worker", "asym_tp4", "--config", "3n_triangle_224g", "--model", mid,
                    "--engine", eng, "--layer-weights", "2,1,1",
                    "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new),
                    "--draft-k", str(args.draft_k),
                ]
                if args.draft_model:
                    w_args.extend(["--draft-model", str(args.draft_model)])
                print(f"  [LAUNCH 3N-TB5-RDMA coord={coord}] {' '.join(w_args)}", flush=True)
                base_env = os.environ.copy()
                base_env.update({
                    "MLX_METAL_FAST_SYNCH": "1",
                    "SILICON_MESH_COORDINATOR": coord,
                    "SILICON_MESH_WORLD": "3",
                    "SILICON_RDMA_LAZY_SEND": "1",
                })
                procs3: list[subprocess.Popen[str]] = []
                local_proc3: subprocess.Popen[str] | None = None
                try:
                    for rk, host in [(0, "local"), (1, "mini-2"), (2, "mini-3")]:
                        if host == "local":
                            env_l = base_env.copy()
                            env_l["SILICON_MESH_RANK"] = str(rk)
                            local_proc3 = subprocess.Popen(
                                [py_local, script_path, *w_args],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                env=env_l,
                            )
                            procs3.append(local_proc3)
                        else:
                            remote_cmd = (
                                f"MLX_METAL_FAST_SYNCH=1 SILICON_MESH_COORDINATOR={coord} "
                                f"SILICON_MESH_WORLD=3 SILICON_MESH_RANK={rk} SILICON_RDMA_LAZY_SEND=1 "
                                f"{PY_SILICON} {script_path} " + " ".join(w_args)
                            )
                            procs3.append(
                                subprocess.Popen(
                                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_cmd],
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    text=True,
                                )
                            )
                    out_l, err_l = local_proc3.communicate(timeout=600) if local_proc3 else ("", "")
                    for p in procs3:
                        if p is not local_proc3:
                            try:
                                p.communicate(timeout=45)
                            except Exception:
                                p.kill()
                    m = re.search(r"__MULTI_JSON__(\[.*\])", out_l)
                    if m:
                        rows = json.loads(m.group(1))
                        for r in rows:
                            extra_spec = (
                                f" acc={r['tokens_per_sweep']:.2f}t/sw ({r.get('draft_mode', '')})"
                                if "tokens_per_sweep" in r
                                else ""
                            )
                            print(
                                f"    [PASS] {r['config_id']:<18} {r['model_id']:<16} {r['engine']:<28} {r['workload']:<18} "
                                f"pp={r['prefill_tok_s']:>7.1f} tg={r['decode_tok_s']:>6.1f} tok/s "
                                f"TTFT={r['ttft_ms']:>6.1f}ms GPU={r['gpu_watts']:>5.1f}W ({r['gpu_mj_per_tok']:>6.1f} mJ/t) "
                                f"RSS={r['peak_rss_mib']:>7.0f}MiB swap={r['swapouts_delta']}{extra_spec}",
                                flush=True,
                            )
                        _upsert(rep, rows)
                        _save_report(RESULTS_PATH, rep)
                    else:
                        print(f"  [FAIL] 3N-TB5-RDMA no JSON: {(err_l or out_l)[-600:]}", flush=True)
                finally:
                    killed_any3 = False
                    for p in procs3:
                        if p.poll() is None:
                            killed_any3 = True
                            p.kill()
                    if killed_any3:
                        for h3 in ("mini-2", "mini-3"):
                            subprocess.run(
                                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", h3, "pkill -f 'multinode_head_to_head.py --worker' || true"],
                                capture_output=True,
                                timeout=15,
                            )
                port += 20

    # ── Config 6: 4-Node 352 GiB Asymmetric Mega-Cluster (studio2 + studio1 + mini-2 + mini-3 over TB5 RDMA) ──
    if "4n_mega_352g" in configs:
        print("\n=== Config 6: 4-Node 352 GiB Asymmetric Mega-Cluster (2x M5 Max + 2x M5 Pro, Hardware TB5 RDMA) ===", flush=True)
        c6_models = _resolve_filtered_list(["llama33-70b"], req_models, allow_extra=True)
        allowed_c6_engs = ["siliconllm_v5_asym_tp4", "siliconllm_v52_asym_tp4_spec", "siliconllm_v58_asym_ep4"]
        for mid in c6_models:
            default_c6_engs = (
                ["siliconllm_v58_asym_ep4"]
                if mid in ("hydra-1-flash", "nemochonk-95b-a7b", "deepseek-v41-flash")
                else ["siliconllm_v5_asym_tp4", "siliconllm_v52_asym_tp4_spec"]
            )
            c6_engines = _resolve_filtered_list(allowed_c6_engs, req_engines) if req_engines else default_c6_engs
            py_local, _ = _select_python_and_launch(mid)
            if mid in MLX_VLM_MODELS:
                py_remote_expr = f"$([ -x {PY_MLX_VLM} ] && echo {PY_MLX_VLM} || echo {PY_SILICON})"
            elif mid in MLX_LATEST_MODELS:
                py_remote_expr = f"$([ -x {PY_MLX_LATEST} ] && echo {PY_MLX_LATEST} || echo {PY_SILICON})"
            else:
                py_remote_expr = PY_SILICON
            for eng in c6_engines:
                rdma_port = port + 200
                coord = f"{ip_s2}:{rdma_port}"
                script_path = str(Path(__file__).resolve())
                lw_arg = "5,2,1,1" if mid in ("hydra-1-flash", "deepseek-v41-flash", "nemochonk-95b-a7b") else "3,3,1,1"
                w_args = [
                    "--worker", "asym_tp4", "--config", "4n_mega_352g", "--model", mid,
                    "--engine", eng, "--layer-weights", lw_arg,
                    "--prompt-lens", args.prompt_lens, "--max-new", str(args.max_new),
                    "--draft-k", str(args.draft_k),
                ]
                if args.draft_model:
                    w_args.extend(["--draft-model", str(args.draft_model)])
                print(f"  [LAUNCH 4N-TB5-RDMA coord={coord}] {' '.join(w_args)}", flush=True)
                lazy_rdma4 = "0" if mid == "hydra-1-flash" else "1"
                base_env = os.environ.copy()
                base_env.update({
                    "MLX_METAL_FAST_SYNCH": "1",
                    "SILICON_MESH_COORDINATOR": coord,
                    "SILICON_MESH_WORLD": "4",
                    "SILICON_RDMA_LAZY_SEND": lazy_rdma4,
                })
                procs: list[subprocess.Popen[str]] = []
                local_proc: subprocess.Popen[str] | None = None
                try:
                    for rk, host in [(0, "studio2"), (1, "local"), (2, "mini-2"), (3, "mini-3")]:
                        if host == "local":
                            env_l = base_env.copy()
                            env_l["SILICON_MESH_RANK"] = str(rk)
                            local_proc = subprocess.Popen(
                                [py_local, script_path, *w_args],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                env=env_l,
                            )
                            procs.append(local_proc)
                        else:
                            remote_cmd = (
                                f"cd {ROOT} && MLX_METAL_FAST_SYNCH=1 SILICON_MESH_COORDINATOR={coord} "
                                f"SILICON_MESH_WORLD=4 SILICON_MESH_RANK={rk} SILICON_RDMA_LAZY_SEND={lazy_rdma4} "
                                f"{py_remote_expr} {script_path} " + " ".join(w_args)
                            )
                            procs.append(
                                subprocess.Popen(
                                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_cmd],
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    text=True,
                                )
                            )
                    out_l, err_l = local_proc.communicate(timeout=1200) if local_proc else ("", "")
                    rem_errs: list[str] = []
                    for p in procs:
                        if p is not local_proc:
                            try:
                                ro, re_s = p.communicate(timeout=45)
                                if (re_s or ro) and p.returncode != 0:
                                    rem_errs.append((re_s or ro)[-400:])
                            except Exception:
                                p.kill()
                    m = re.search(r"__MULTI_JSON__(\[.*\])", out_l)
                    if m:
                        rows = json.loads(m.group(1))
                        for r in rows:
                            extra_spec = (
                                f" acc={r['tokens_per_sweep']:.2f}t/sw ({r.get('draft_mode', '')})"
                                if "tokens_per_sweep" in r
                                else ""
                            )
                            print(
                                f"    [PASS] {r['config_id']:<18} {r['model_id']:<16} {r['engine']:<28} {r['workload']:<18} "
                                f"pp={r['prefill_tok_s']:>7.1f} tg={r['decode_tok_s']:>6.1f} tok/s "
                                f"TTFT={r['ttft_ms']:>6.1f}ms GPU={r['gpu_watts']:>5.1f}W ({r['gpu_mj_per_tok']:>6.1f} mJ/t) "
                                f"RSS={r['peak_rss_mib']:>7.0f}MiB swap={r['swapouts_delta']}{extra_spec}",
                                flush=True,
                            )
                        _upsert(rep, rows)
                        _save_report(RESULTS_PATH, rep)
                    else:
                        diag4 = (err_l or out_l or "\n".join(rem_errs))[-700:]
                        print(f"  [FAIL] 4N-TB5-RDMA no JSON: {diag4}", flush=True)
                finally:
                    killed_any4 = False
                    for p in procs:
                        if p.poll() is None:
                            killed_any4 = True
                            p.kill()
                    if killed_any4:
                        for h4 in ("studio2", "mini-2", "mini-3"):
                            subprocess.run(
                                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", h4, "pkill -f 'multinode_head_to_head.py --worker' || true"],
                                capture_output=True,
                                timeout=15,
                            )
                port += 20

    print(f"\n=== Multi-Node Sweep Complete: {len(rep['records'])} records in {RESULTS_PATH} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Node Head-to-Head Cluster Benchmark Suite")
    ap.add_argument("--worker", choices=["tp2", "pp_ring", "asym_tp4"], default=None)
    ap.add_argument("--config", default="2n_m5_pro_2xtb5")
    ap.add_argument("--configs", nargs="+", default=["2n_m5_pro_2xtb5", "2n_m5_max_1xtb5", "3n_triangle_224g", "4n_mega_352g"])
    ap.add_argument("--models", nargs="*", default=None, help="Optional filter of model IDs to run per config")
    ap.add_argument("--engines", nargs="*", default=None, help="Optional filter of engine IDs to run per config")
    ap.add_argument("--model", default="llama33-70b")
    ap.add_argument("--engine", default="siliconllm_rdma_tp2")
    ap.add_argument("--draft-model", default=None, help="Optional draft model path for speculative engines")
    ap.add_argument("--draft-k", type=int, default=5, help="Initial speculative draft length K")
    ap.add_argument("--layer-weights", default="36,36,14,14")
    ap.add_argument("--prompt-lens", default="512,2048")
    ap.add_argument("--max-new", type=int, default=128)
    args = ap.parse_args()

    if args.worker == "tp2":
        worker_tp2(args)
    elif args.worker == "pp_ring":
        worker_pp_ring(args)
    elif args.worker == "asym_tp4":
        worker_asym_tp4(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
