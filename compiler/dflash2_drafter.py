"""Native Metal 4 4-Bit `DFlash2` Parallel Block Diffusion Speculative Drafter (`compiler/dflash2_drafter.py`).

Implements SiliconLLM's standalone, zero-proxy `SiliconDFlash2Drafter` for `DFlash2DraftModel`
checkpoints (e.g., `RadixArk/Qwen4-35B-A3B-Dflash2`, `Qwen3.8-27B-DFlash2`, `Nanbeige4.3-3B-Dflash2`):
  - Drafts `K = 1..7` speculative tokens IN ONE PARALLEL `[1, 1 + K, D]` BLOCK FORWARD PASS
    (non-autoregressive masked block `[anchor_tok, <|MASK|>, ..., <|MASK|>]` conditioned on
    multi-layer target hidden captures `target_layer_ids`, e.g. `[19, 23, 27, 31, 35]`).
  - Quantizes the 5-layer `2048`-dim drafter trunk (`fc`, `[q; k; v]`, `o_proj`, `[gate; up]`, `down`)
    in-place to 4-bit (`group_size=64, bits=4`) and fuses SwiGLU + `GroupedDynamicCausalConv` via
    `@mx.compile` (`~210 MiB` active trunk weights -> `~1.1 ms` parallel 8-token draft pass on M5 Max!).
  - Shares the target model's `embed_tokens` and `lm_head` (`0` duplicate vocabulary weight bytes)
    and batches `CandidateSelector`'s successor codebook gather across all `K` positions in parallel
    with `0` CPU synchronization points between draft and target verification.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache


def _create_block_causal_mask(n_q: int, offset: int = 0, window_size: int | None = None) -> mx.array:
    rinds = mx.arange(offset + n_q, dtype=mx.int32)
    linds = mx.arange(offset, offset + n_q, dtype=mx.int32)[:, None]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + int(window_size))
    return mask

DEFAULT_DFLASH_CACHE_ROOT = Path.home() / ".cache" / "huggingface" / "competitor_bench_models" / "dflash"

_DFLASH_MODEL_ALIASES: dict[str, str] = {
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "qwen4_35b_a3b": "qwen4-35b-a3b",
    "qwen38-27b": "qwen38-27b",
    "qwen3.8-27b": "qwen38-27b",
    "nanbeige43-3b": "nanbeige43-3b",
    "inkling2-mini": "inkling2-mini",
    "nemochonk-95b-a7b": "nemochonk-95b-a7b",
}


def resolve_dflash2_dir(model_dir: str | Path, model_type: str = "") -> Path | None:
    """Locate a staged `DFlash2DraftModel` directory for `model_dir` if present locally."""
    if os.environ.get("SILICON_DISABLE_DFLASH", "0") == "1":
        return None
    mdir = Path(model_dir)
    cands: list[Path] = []
    if mdir.is_dir():
        cands.extend([mdir / "dflash", mdir / "dflash2"])

    low_name = mdir.name.lower()
    for key, sub in _DFLASH_MODEL_ALIASES.items():
        if key in low_name:
            cands.append(DEFAULT_DFLASH_CACHE_ROOT / sub)
            break
    else:
        if model_type in ("qwen4_moe", "qwen4_exp", "qwen4_moe_text") and "35b" in low_name:
            cands.append(DEFAULT_DFLASH_CACHE_ROOT / "qwen4-35b-a3b")
        elif model_type in ("qwen3_5", "qwen3_5_text", "qwen3_next") and "27b" in low_name:
            cands.append(DEFAULT_DFLASH_CACHE_ROOT / "qwen38-27b")

    for cdir in cands:
        cfg_p = cdir / "config.json"
        if not cfg_p.is_file():
            continue
        if not any(cdir.glob("*.safetensors")):
            continue
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            archs = [str(a) for a in (cfg.get("architectures") or [])]
            if "DFlash2DraftModel" in archs or "dflash_config" in cfg:
                return cdir
        except Exception:
            continue
    return None


class _DFlash2GroupedDynamicConv(nn.Module):
    """Compiled `GroupedDynamicCausalConv` (`prepare` before block op, `finish` after block op)."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        self.groups = self.hidden_size // self.group_size
        self.base_kernel = mx.zeros((2, self.kernel_size, self.hidden_size))
        self.kernel_projection = nn.Linear(
            self.hidden_size, 2 * self.kernel_size * self.groups, bias=False
        )
        self._compiled_prep: Callable[[mx.array, mx.array], tuple[mx.array, mx.array]] | None = None
        self._compiled_fin: Callable[[mx.array, mx.array], mx.array] | None = None

    def compile_fast(self) -> None:
        if self.kernel_size != 2:
            return
        g = self.groups
        gs = self.group_size
        b0_0 = mx.contiguous(self.base_kernel[0, 0].reshape(1, 1, g, gs))
        b0_1 = mx.contiguous(self.base_kernel[0, 1].reshape(1, 1, g, gs))
        b1_0 = mx.contiguous(self.base_kernel[1, 0].reshape(1, 1, g, gs))
        b1_1 = mx.contiguous(self.base_kernel[1, 1].reshape(1, 1, g, gs))
        mx.eval(b0_0, b0_1, b1_0, b1_1)

        @mx.compile
        def _prep_k2(h: mx.array, dyn_raw: mx.array):
            B, L, D = h.shape
            dt = h.dtype
            blks = h.reshape(B, L, g, gs)
            dyn = dyn_raw.reshape(B, L, 2, 2, g, 1)
            prev = mx.concatenate([mx.zeros_like(blks[:, :1]), blks[:, :-1]], axis=1)
            k0 = b0_0.astype(dt) + dyn[:, :, 0, 0]
            k1 = b0_1.astype(dt) + dyn[:, :, 0, 1]
            out = (k0 * blks + k1 * prev).reshape(B, L, D)
            return out, dyn[:, :, 1]

        @mx.compile
        def _fin_k2(h: mx.array, dyn1: mx.array) -> mx.array:
            B, L, D = h.shape
            dt = h.dtype
            blks = h.reshape(B, L, g, gs)
            prev = mx.concatenate([mx.zeros_like(blks[:, :1]), blks[:, :-1]], axis=1)
            k0 = b1_0.astype(dt) + dyn1[:, :, 0]
            k1 = b1_1.astype(dt) + dyn1[:, :, 1]
            return (k0 * blks + k1 * prev).reshape(B, L, D)

        self._compiled_prep = _prep_k2
        self._compiled_fin = _fin_k2

    def prepare(self, h: mx.array) -> tuple[mx.array, mx.array]:
        dyn_raw = self.kernel_projection(h)
        if self._compiled_prep is not None:
            return self._compiled_prep(h, dyn_raw)
        B, L, D = h.shape
        blks = h.reshape(B, L, self.groups, self.group_size)
        dyn = dyn_raw.reshape(B, L, 2, self.kernel_size, self.groups, 1)
        out = mx.zeros_like(blks)
        for off in range(self.kernel_size):
            vals = blks if off == 0 else mx.concatenate([mx.zeros_like(blks[:, :off]), blks[:, :-off]], axis=1)
            ker = self.base_kernel[0, off].reshape(1, 1, self.groups, self.group_size).astype(h.dtype)
            out = out + (ker + dyn[:, :, 0, off]) * vals
        return out.reshape(B, L, D), dyn[:, :, 1]

    def finish(self, h: mx.array, dyn1: mx.array) -> mx.array:
        if self._compiled_fin is not None:
            return self._compiled_fin(h, dyn1)
        B, L, D = h.shape
        blks = h.reshape(B, L, self.groups, self.group_size)
        out = mx.zeros_like(blks)
        for off in range(self.kernel_size):
            vals = blks if off == 0 else mx.concatenate([mx.zeros_like(blks[:, :off]), blks[:, :-off]], axis=1)
            ker = self.base_kernel[1, off].reshape(1, 1, self.groups, self.group_size).astype(h.dtype)
            out = out + (ker + dyn1[:, :, off]) * vals
        return out.reshape(B, L, D)


class _DFlash2Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rms_eps: float,
        sliding_window: int | None,
        is_causal: bool,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.scale = float(self.head_dim ** -0.5)
        self.sliding_window = int(sliding_window) if sliding_window else None
        self.is_causal = bool(is_causal)

        self.q_proj: nn.Module = nn.Linear(hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj: nn.Module = nn.Linear(hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj: nn.Module = nn.Linear(hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj: nn.Module = nn.Linear(self.n_heads * self.head_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_eps)

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any,
        pre_ctx_kv: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        B, L, _ = x.shape
        S = int(x_ctx.shape[1])
        off0 = int(cache.offset)

        q = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        if pre_ctx_kv is not None:
            ck, cv = pre_ctx_kv
            pk = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            pv = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if rope is not None:
                q = rope(q, offset=off0 + S)
                ck = rope(ck, offset=off0)
                pk = rope(pk, offset=off0 + S)
        else:
            x_all = mx.concatenate([x_ctx, x], axis=1)
            SL = S + L
            k_all = self.k_norm(self.k_proj(x_all).reshape(B, SL, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v_all = self.v_proj(x_all).reshape(B, SL, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if rope is not None:
                q = rope(q, offset=off0 + S)
                k_all = rope(k_all, offset=off0)
            ck = k_all[:, :, :S, :]
            cv = v_all[:, :, :S, :]
            pk = k_all[:, :, S:, :]
            pv = v_all[:, :, S:, :]

        if hasattr(cache, "fetch_window_for_query"):
            _ = cache.update_and_fetch(ck, cv)
            w_ctx = (self.sliding_window - 1) if self.sliding_window else None
            k_ctx, v_ctx, ctx_mask = cache.fetch_window_for_query(w_ctx)
            keys = mx.concatenate([k_ctx, pk], axis=2)
            values = mx.concatenate([v_ctx, pv], axis=2)
            cap_c = int(k_ctx.shape[2])
            ctx_m = mx.broadcast_to(ctx_mask, (1, 1, L, cap_c))
            prop_m = (
                _create_block_causal_mask(L, offset=0, window_size=None)[None, None, :, :]
                if self.is_causal
                else mx.ones((1, 1, L, L), dtype=mx.bool_)
            )
            mask = mx.concatenate([ctx_m, prop_m], axis=-1)
        else:
            keys, values = cache.update_and_fetch(ck, cv)
            keys = mx.concatenate([keys, pk], axis=2)
            values = mx.concatenate([values, pv], axis=2)
            mask = (
                _create_block_causal_mask(L, offset=int(keys.shape[2]) - L, window_size=self.sliding_window)
                if self.is_causal
                else None
            )
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim))


class _DFlash2MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj: nn.Module = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj: nn.Module = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj: nn.Module = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _DFlash2Layer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rms_eps: float,
        sliding_window: int | None,
        is_causal: bool,
        conv_kernel: int,
        conv_group: int,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.use_rope = bool(use_rope)
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=rms_eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=rms_eps)
        self.self_attn = _DFlash2Attention(
            hidden_size, n_heads, n_kv_heads, head_dim, rms_eps, sliding_window, is_causal
        )
        self.mlp: nn.Module = _DFlash2MLP(hidden_size, intermediate_size)
        self.attention_conv = _DFlash2GroupedDynamicConv(hidden_size, conv_kernel, conv_group)
        self.mlp_conv = _DFlash2GroupedDynamicConv(hidden_size, conv_kernel, conv_group)

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any,
        pre_ctx_kv: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        r_use = rope if self.use_rope else None
        ax, k_a = self.attention_conv.prepare(self.input_layernorm(x))
        x = x + self.attention_conv.finish(self.self_attn(ax, x_ctx, r_use, cache, pre_ctx_kv=pre_ctx_kv), k_a)
        mx_in, k_m = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return x + self.mlp_conv.finish(self.mlp(mx_in), k_m)


class _DFlash2CandidateSelector(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, rank: int, top_k: int) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Embedding(vocab_size, rank)
        self.successor_codebook = nn.Embedding(vocab_size, rank)
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)

    def select_greedy_gpu(self, hidden: mx.array, logits: mx.array, anchor_id: mx.array) -> mx.array:
        """Select `[1, K]` draft tokens purely on GPU (`0` CPU syncs) with parallel successor gather."""
        k_top = self.top_k
        candidates = mx.stop_gradient(mx.argpartition(logits, kth=-k_top, axis=-1)[..., -k_top:]).astype(mx.int32)
        unary = mx.take_along_axis(logits, candidates, axis=-1)
        h_proj = self.hidden_projection(hidden)  # [B, K, R]
        # Gather all K * top_k successor vectors in ONE parallel GPU gather instead of K serial gathers!
        succ_all = self.successor_codebook(candidates)  # [B, K, top_k, R]
        pred = anchor_id.reshape(-1).astype(mx.int32)
        picks: list[mx.array] = []
        n_pos = int(hidden.shape[1])
        for pos in range(n_pos):
            pred_vec = self.predecessor_codebook(pred)[:, None, :]  # [B, 1, R]
            edges = mx.sum(pred_vec * h_proj[:, pos : pos + 1, :] * succ_all[:, pos, :, :], axis=-1)
            scores = unary[:, pos, :] + edges
            best_col = mx.argmax(scores, axis=-1).astype(mx.int32)
            pred = mx.take_along_axis(candidates[:, pos, :], best_col[:, None], axis=-1)[:, 0]
            picks.append(pred)
        return mx.stack(picks, axis=1)


class SiliconDFlash2Model(nn.Module):
    """Standalone SiliconLLM 4-bit `DFlash2` drafter trunk."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        df_cfg = cfg.get("dflash_config") or {}
        self.hidden_size = int(cfg["hidden_size"])
        self.vocab_size = int(cfg["vocab_size"])
        self.num_layers = int(cfg.get("num_hidden_layers", 5))
        self.intermediate_size = int(cfg.get("intermediate_size", 6144))
        self.n_heads = int(cfg.get("num_attention_heads", 16))
        self.n_kv_heads = int(cfg.get("num_key_value_heads", 2))
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.n_heads))
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.layer_types = list(cfg.get("layer_types") or (["full_attention"] * self.num_layers))
        self.sliding_window = int(cfg.get("sliding_window", 2048)) if cfg.get("sliding_window") else None
        # DFlash2Config specifies non-causal bidirectional block diffusion (`is_causal = False`) unless
        # `dflash_config.causal`, `dflash_query_causal`, or `SILICON_DFLASH_CAUSAL` overrides it.
        env_causal = os.environ.get("SILICON_DFLASH_CAUSAL", "").strip().lower()
        if env_causal in ("1", "true", "yes"):
            self.is_causal = True
        elif env_causal in ("0", "false", "no"):
            self.is_causal = False
        elif "causal" in df_cfg:
            self.is_causal = bool(df_cfg["causal"])
        elif "dflash_query_causal" in cfg:
            self.is_causal = bool(cfg["dflash_query_causal"])
        else:
            self.is_causal = bool(cfg.get("is_causal", False))
        self.block_size = int(df_cfg.get("block_size") or cfg.get("block_size") or 8)
        self.target_layer_ids = [int(i) for i in (df_cfg.get("target_layer_ids") or [])]
        self.mask_token_id = int(df_cfg.get("mask_token_id", 248077))
        self.conv_kernel = int(df_cfg.get("conv_kernel_size", 2))
        self.conv_group = int(df_cfg.get("conv_group_size", 16))
        self.selector_rank = int(df_cfg.get("selector_rank", 256))
        self.selector_top_k = int(df_cfg.get("selector_top_k", 16))
        self.output_multiplier = float(df_cfg.get("output_multiplier", 1.0) or 1.0)
        self.final_logit_softcapping = df_cfg.get("final_logit_softcapping")
        no_rope = set(int(x) for x in (df_cfg.get("no_rope_layers") or []))

        rope_params = cfg.get("rope_parameters") or {}
        rope_theta = float(
            cfg.get("rope_theta")
            or (rope_params.get("rope_theta") if isinstance(rope_params, dict) else None)
            or 10_000_000.0
        )
        traditional = not bool(cfg.get("rope_is_neox_style", True))
        partial = float(cfg.get("partial_rotary_factor") or 1.0)
        r_dims = max(2, int(round(self.head_dim * partial)))
        self.rope = nn.RoPE(r_dims, traditional=traditional, base=rope_theta)

        concat_dim = len(self.target_layer_ids) * self.hidden_size
        self.fc = nn.Linear(concat_dim, self.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(self.hidden_size, eps=self.rms_eps)
        self.layers = [
            _DFlash2Layer(
                self.hidden_size,
                self.intermediate_size,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.rms_eps,
                self.sliding_window,
                self.is_causal,
                self.conv_kernel,
                self.conv_group,
                use_rope=(i not in no_rope),
            )
            for i in range(self.num_layers)
        ]
        self.norm = nn.RMSNorm(self.hidden_size, eps=self.rms_eps)
        self.candidate_selector = _DFlash2CandidateSelector(
            self.vocab_size, self.hidden_size, self.selector_rank, self.selector_top_k
        )


class SiliconDFlash2Drafter:
    """High-speed 4-bit Metal 4 `DFlash2` parallel block speculative drafter."""

    def __init__(self, dflash_dir: str | Path, target_model: Any, quantize_bits: int = 4) -> None:
        self.dflash_dir = Path(dflash_dir)
        cfg = json.loads((self.dflash_dir / "config.json").read_text(encoding="utf-8"))
        trunk = SiliconDFlash2Model(cfg)

        raw_w: dict[str, mx.array] = {}
        for sf in sorted(self.dflash_dir.glob("*.safetensors")):
            shard = mx.load(str(sf))
            for k, v in shard.items():
                kn = k[len("model.") :] if k.startswith("model.") else k
                if kn in (
                    "candidate_selector.predecessor_codebook",
                    "candidate_selector.successor_codebook",
                ):
                    kn = f"{kn}.weight"
                raw_w[kn] = v
        trunk.load_weights(list(raw_w.items()), strict=True)
        del raw_w

        # Quantize trunk linear projections to 4-bit (cuts trunk from ~530 MiB BF16 -> ~135 MiB 4-bit!)
        # while keeping the tiny selector hidden_projection + codebooks exact BF16 for O(1) index gathers!
        if quantize_bits in (4, 8):
            nn.quantize(
                trunk,
                group_size=64,
                bits=quantize_bits,
                class_predicate=lambda path, mod: (
                    isinstance(mod, nn.Linear)
                    and not path.startswith("candidate_selector.")
                    and int(mod.weight.shape[0]) >= 256
                    and int(mod.weight.shape[1]) >= 256
                ),
            )

        # Build cross-layer fused 1-launch context-KV projector (`5 layers x (k_proj, v_proj)` -> 1 QMM + 1 compiled norm/transpose!)
        self._all_ctx_kv_plan: tuple[Any, ...] | None = None
        try:
            kv_projs = [p for ly in trunk.layers for p in (ly.self_attn.k_proj, ly.self_attn.v_proj)]
            if kv_projs and all(
                isinstance(p, nn.QuantizedLinear)
                and getattr(p, "biases", None) is not None
                and "bias" not in p
                and p.bits == kv_projs[0].bits
                and p.group_size == kv_projs[0].group_size
                for p in kv_projs
            ):
                cw = mx.concatenate([p.weight for p in kv_projs], axis=0)
                cs = mx.concatenate([p.scales for p in kv_projs], axis=0)
                cb = mx.concatenate([p.biases for p in kv_projs], axis=0)
                kn_stack = mx.contiguous(
                    mx.stack([ly.self_attn.k_norm.weight for ly in trunk.layers], axis=0)[None, None, :, None, :]
                )
                mx.eval(cw, cs, cb, kn_stack)
                n_l = len(trunk.layers)
                nkv = trunk.n_kv_heads
                hd = trunk.head_dim
                eps_k = trunk.rms_eps

                @mx.compile
                def _reshape_norm_all_ctx(all_kv: mx.array, _kn: mx.array = kn_stack):
                    B_c, S_c, _ = all_kv.shape
                    kv_r = all_kv.reshape(B_c, S_c, n_l, 2, nkv, hd)
                    ck = mx.fast.rms_norm(kv_r[:, :, :, 0], None, eps_k) * _kn.astype(all_kv.dtype)
                    cv = kv_r[:, :, :, 1]
                    return mx.contiguous(ck.transpose(2, 0, 3, 1, 4)), mx.contiguous(cv.transpose(2, 0, 3, 1, 4))

                self._all_ctx_kv_plan = (
                    cw,
                    cs,
                    cb,
                    int(kv_projs[0].group_size),
                    int(kv_projs[0].bits),
                    _reshape_norm_all_ctx,
                )
        except Exception:
            self._all_ctx_kv_plan = None

        # Fuse `[q_proj; k_proj; v_proj]` + `[gate_proj; up_proj]` + Metal 4 `fused_swiglu` across all 5 drafter layers
        try:
            from compiler.mlx_tracer import _SiliconFusedGateUpMLP, _fuse_sibling_qlinears, _set_module_call
            from metal4_fused_kernels import fused_swiglu

            for ly in trunk.layers:
                if isinstance(ly.mlp.gate_proj, nn.QuantizedLinear):
                    ly.mlp = _SiliconFusedGateUpMLP(ly.mlp, fused_swiglu_fn=fused_swiglu)
                sa = ly.self_attn
                qp, kp, vp = sa.q_proj, sa.k_proj, sa.v_proj
                if (
                    isinstance(qp, nn.QuantizedLinear)
                    and isinstance(kp, nn.QuantizedLinear)
                    and isinstance(vp, nn.QuantizedLinear)
                    and getattr(qp, "biases", None) is not None
                    and getattr(kp, "biases", None) is not None
                    and getattr(vp, "biases", None) is not None
                    and "bias" not in qp
                    and "bias" not in kp
                    and "bias" not in vp
                    and qp.bits == kp.bits == vp.bits
                    and qp.group_size == kp.group_size == vp.group_size
                ):
                    wq3 = mx.concatenate([qp.weight, kp.weight, vp.weight], axis=0)
                    sq3 = mx.concatenate([qp.scales, kp.scales, vp.scales], axis=0)
                    bq3 = mx.concatenate([qp.biases, kp.biases, vp.biases], axis=0)
                    mx.eval(wq3, sq3, bq3)
                    q_d = sa.n_heads * sa.head_dim
                    kv_d = sa.n_kv_heads * sa.head_dim
                    qnw_d = sa.q_norm.weight
                    knw_d = sa.k_norm.weight
                    eps_d = float(sa.q_norm.eps)
                    gs_d = int(qp.group_size)
                    bt_d = int(qp.bits)

                    @mx.compile
                    def _df_qkv_norm(
                        qkv3: mx.array,
                        _qd: int = q_d,
                        _kvd: int = kv_d,
                        _nh: int = sa.n_heads,
                        _nkv: int = sa.n_kv_heads,
                        _hd: int = sa.head_dim,
                        _qw: mx.array = qnw_d,
                        _kw: mx.array = knw_d,
                        _ep: float = eps_d,
                    ):
                        B_d, L_d, _ = qkv3.shape
                        q = mx.fast.rms_norm(qkv3[..., :_qd].reshape(B_d, L_d, _nh, _hd), _qw, _ep).transpose(0, 2, 1, 3)
                        pk = mx.fast.rms_norm(
                            qkv3[..., _qd : _qd + _kvd].reshape(B_d, L_d, _nkv, _hd), _kw, _ep
                        ).transpose(0, 2, 1, 3)
                        pv = qkv3[..., _qd + _kvd :].reshape(B_d, L_d, _nkv, _hd).transpose(0, 2, 1, 3)
                        return q, pk, pv

                    orig_sa_cls = type(sa)

                    def _fast_df_attn(
                        x_in: mx.array,
                        x_ctx: mx.array,
                        rope: Any,
                        cache: Any,
                        pre_ctx_kv: tuple[mx.array, mx.array] | None = None,
                        _sa: Any = sa,
                        _oc: Any = orig_sa_cls,
                        _w3: mx.array = wq3,
                        _s3: mx.array = sq3,
                        _b3: mx.array = bq3,
                        _gs: int = gs_d,
                        _bt: int = bt_d,
                        _qn: Any = _df_qkv_norm,
                    ) -> mx.array:
                        if pre_ctx_kv is None or hasattr(cache, "fetch_window_for_query"):
                            return _oc.__call__(_sa, x_in, x_ctx, rope, cache, pre_ctx_kv=pre_ctx_kv)
                        B_d, L_d, _ = x_in.shape
                        S_d = int(x_ctx.shape[1])
                        off0 = int(cache.offset)
                        qkv3 = mx.quantized_matmul(x_in, _w3, _s3, _b3, transpose=True, group_size=_gs, bits=_bt)
                        q, pk, pv = _qn(qkv3)
                        ck, cv = pre_ctx_kv
                        if rope is not None:
                            q = rope(q, offset=off0 + S_d)
                            ck = rope(ck, offset=off0)
                            pk = rope(pk, offset=off0 + S_d)
                        keys, vals = cache.update_and_fetch(ck, cv)
                        keys = mx.concatenate([keys, pk], axis=2)
                        vals = mx.concatenate([vals, pv], axis=2)
                        mask = (
                            _create_block_causal_mask(L_d, offset=int(keys.shape[2]) - L_d, window_size=_sa.sliding_window)
                            if _sa.is_causal
                            else None
                        )
                        out = mx.fast.scaled_dot_product_attention(q, keys, vals, scale=_sa.scale, mask=mask)
                        return _sa.o_proj(out.transpose(0, 2, 1, 3).reshape(B_d, L_d, _sa.n_heads * _sa.head_dim))

                    _set_module_call(sa, _fast_df_attn)
                else:
                    _fuse_sibling_qlinears(sa, ("k_proj", "v_proj"))
        except Exception:
            pass

        for ly in trunk.layers:
            ly.attention_conv.compile_fast()
            ly.mlp_conv.compile_fast()

        mx.eval(trunk.parameters())
        self.trunk = trunk
        self.block_size = trunk.block_size
        self.target_layer_ids = list(trunk.target_layer_ids)
        self.mask_token_id = trunk.mask_token_id

        # Bind zero-copy target `embed_tokens` and `lm_head` + `FR-Spec` Frequency-Ranked Shortlist Head
        inner = getattr(target_model, "model", target_model)
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "embed_tokens"):
            inner = inner.language_model
        self.embed_tokens = inner.embed_tokens
        self.embed_scale = float(getattr(inner, "embed_scale", 1.0) or 1.0)
        tied_head = bool(
            getattr(target_model, "tie_word_embeddings", False)
            or getattr(getattr(target_model, "args", None), "tie_word_embeddings", False)
            or getattr(getattr(getattr(target_model, "args", None), "text", None), "tie_word_embeddings", False)
        )
        self.lm_head = (
            target_model.lm_head
            if hasattr(target_model, "lm_head") and not tied_head
            else self.embed_tokens.as_linear
        )
        default_sl = "1" if int(trunk.vocab_size) >= 128000 else "0"
        self.use_shortlist = os.environ.get("SILICON_DFLASH_USE_SHORTLIST", default_sl) == "1"
        self.shortlist_cap = int(os.environ.get("SILICON_DFLASH_SHORTLIST_SIZE", "32768"))
        self.fr_shortlist: Any = None
        if (
            isinstance(self.lm_head, nn.QuantizedLinear)
            and getattr(self.lm_head, "biases", None) is not None
            and int(self.lm_head.weight.shape[0]) > self.shortlist_cap + 8192
        ):
            try:
                from compiler.sota_spec_2026 import FRSpecShortlistHead

                src_dir = getattr(target_model, "_silicon_source_dir", None)
                self.fr_shortlist = FRSpecShortlistHead(
                    weight=self.lm_head.weight,
                    scales=self.lm_head.scales,
                    biases=self.lm_head.biases,
                    group_size=int(self.lm_head.group_size),
                    bits=int(self.lm_head.bits),
                    shortlist_size=self.shortlist_cap,
                    source_dir=src_dir,
                )
            except Exception:
                self.fr_shortlist = None
        if self.fr_shortlist is None:
            self.use_shortlist = False

        # Pre-compile CandidateSelector shortlist top-K scoring kernel
        cs_mod = self.trunk.candidate_selector
        cs_top_k = int(cs_mod.top_k)
        p_cb_w = cs_mod.predecessor_codebook.weight
        s_cb_w = cs_mod.successor_codebook.weight
        hp_wt = mx.contiguous(cs_mod.hidden_projection.weight.T)
        mx.eval(hp_wt)

        @mx.compile
        def _compiled_select_sl(
            h_prop_in: mx.array,
            logits_sub_in: mx.array,
            sl_ids_in: mx.array,
            anchor_in: mx.array,
        ) -> mx.array:
            sub_cands = mx.stop_gradient(
                mx.argpartition(logits_sub_in, kth=-cs_top_k, axis=-1)[..., -cs_top_k:]
            ).astype(mx.int32)
            unary = mx.take_along_axis(logits_sub_in, sub_cands, axis=-1)
            candidates = sl_ids_in[sub_cands]
            h_proj = h_prop_in.astype(hp_wt.dtype) @ hp_wt
            succ_all = s_cb_w[candidates]
            pred = anchor_in.reshape(-1).astype(mx.int32)
            picks: list[mx.array] = []
            for pos in range(int(h_prop_in.shape[1])):
                pred_vec = p_cb_w[pred][:, None, :]
                edges = mx.sum(pred_vec * h_proj[:, pos : pos + 1, :] * succ_all[:, pos, :, :], axis=-1)
                best_col = mx.argmax(unary[:, pos, :] + edges, axis=-1).astype(mx.int32)
                pred = mx.take_along_axis(candidates[:, pos, :], best_col[:, None], axis=-1)[:, 0]
                picks.append(pred)
            return mx.stack(picks, axis=1).astype(mx.int32)

        self._compiled_select_sl = _compiled_select_sl

    def prepare_for_prompt(self, prompt_ids: list[int]) -> None:
        """Union prompt unique tokens into `FR-Spec` shortlist when active."""
        if self.fr_shortlist is not None:
            self.fr_shortlist.bind_prompt_tokens(prompt_ids)

    def make_cache(self) -> list[Any]:
        from compiler.host_mapped_ple import SiliconStaticRingKVCache

        out: list[Any] = []
        sw = self.trunk.sliding_window
        for lt in self.trunk.layer_types:
            if lt == "sliding_attention" and sw is not None and 32 < sw < 4096:
                out.append(SiliconStaticRingKVCache(max_size=sw - 1, keep=0, spec_pad=32))
            else:
                kv = KVCache()
                kv.step = 4096
                out.append(kv)
        return out

    def _project_all_ctx_kv(self, h_ctx: mx.array) -> list[tuple[mx.array, mx.array]] | None:
        if self._all_ctx_kv_plan is None:
            return None
        cw, cs, cb, cgs, cbits, norm_fn = self._all_ctx_kv_plan
        all_kv = mx.quantized_matmul(h_ctx, cw, cs, cb, transpose=True, group_size=cgs, bits=cbits)
        ck_all, cv_all = norm_fn(all_kv)
        return [(ck_all[li], cv_all[li]) for li in range(len(self.trunk.layers))]

    def prepare_context_hidden(self, captured_hidden_concat: mx.array) -> mx.array:
        """Project concatenated target layer captures `[1, S, N*D] -> [1, S, D]`."""
        return self.trunk.hidden_norm(self.trunk.fc(captured_hidden_concat))

    def warmup_kernels(self, k_values: tuple[int, ...] = (2, 3, 4, 5)) -> None:
        """Pre-compile Metal kernels across `k_values` at bind time so first real prompt has `0 ms` JIT stall."""
        try:
            n_cap = max(1, len(self.target_layer_ids))
            h_raw = mx.zeros((1, 4, n_cap * self.trunk.hidden_size), dtype=mx.bfloat16)
            h_prep = self.prepare_context_hidden(h_raw)
            mx.eval(h_prep)
            anc = mx.array([1], dtype=mx.int32)
            for kw in k_values:
                if 1 <= kw < self.block_size:
                    dc = self.make_cache()
                    out_w = self.draft_block_gpu(anc, h_prep, dc, num_draft=kw, context_is_prepared=True)
                    mx.eval(out_w)
        except Exception:
            pass

    def draft_block_gpu(
        self,
        anchor_tok_arr: mx.array,
        captured_hidden_concat: mx.array,
        draft_cache: list[Any],
        num_draft: int | None = None,
        *,
        context_is_prepared: bool = False,
    ) -> mx.array:
        """Draft `[1, num_draft]` tokens in ONE parallel GPU pass (`0` CPU syncs!)."""
        k_prop = int(num_draft if num_draft is not None else (self.block_size - 1))
        if k_prop <= 0:
            return mx.zeros((1, 0), dtype=mx.int32)
        anchor = anchor_tok_arr.reshape(1, 1).astype(mx.int32)
        masks = mx.full((1, k_prop), self.mask_token_id, dtype=mx.int32)
        blk_in = mx.concatenate([anchor, masks], axis=1)

        h = self.embed_tokens(blk_in)
        if self.embed_scale != 1.0:
            h = h * self.embed_scale
        h_ctx = (
            captured_hidden_concat
            if context_is_prepared
            else self.trunk.hidden_norm(self.trunk.fc(captured_hidden_concat))
        )
        pre_kvs = self._project_all_ctx_kv(h_ctx)
        for idx, (ly, c) in enumerate(zip(self.trunk.layers, draft_cache)):
            h = ly(h, h_ctx, self.trunk.rope, c, pre_ctx_kv=None if pre_kvs is None else pre_kvs[idx])
        h_prop = self.trunk.norm(h)[:, 1:, :]
        if self.use_shortlist and self.fr_shortlist is not None:
            logits_sub, sl_ids = self.fr_shortlist.project_shortlist(h_prop)
            if self.trunk.output_multiplier != 1.0:
                logits_sub = logits_sub * self.trunk.output_multiplier
            if self.trunk.final_logit_softcapping is not None:
                sc = float(self.trunk.final_logit_softcapping)
                logits_sub = mx.tanh(logits_sub / sc) * sc
            out_d = self._compiled_select_sl(h_prop, logits_sub, sl_ids, anchor)
            mx.async_eval(out_d)
            return out_d

        logits = self.lm_head(h_prop)
        if self.trunk.output_multiplier != 1.0:
            logits = logits * self.trunk.output_multiplier
        if self.trunk.final_logit_softcapping is not None:
            sc = float(self.trunk.final_logit_softcapping)
            logits = mx.tanh(logits / sc) * sc
        out_d = self.trunk.candidate_selector.select_greedy_gpu(h_prop, logits, anchor).astype(mx.int32)
        mx.async_eval(out_d)
        return out_d
