"""Pillar 2 (v3 Hill-Climbed): Lossless Parallel Metal NAX Tree Speculative Decoding + Two-Tier UMA Drafter.

Upgrades over v2:
  1. Two-Tier C++20 `SessionTreeDrafter` (`libuma_engram.dylib`): combines an O(1)-chained 14..2-gram
     live session suffix index (zero cross-call leakage, curing 4K-context corpus drowning!) with a
     read-only `StateCell128` 5/4/3/2-gram corpus backoff table to draft an adaptive `L_tree`-node
     speculative candidate tree in ~2.5 microseconds on ARMv9 CPU.
  2. Lossless Parallel Metal 4 `NAX` Tree-Causal Verification: verifies all branching paths of the
     `L_tree`-node candidate tree in ONE single `[1, L_tree]` forward pass across both full-attention
     (`HadamardAttention` / `mlx_lm.Attention`) and O(1)-state `GatedDeltaNetAttention` layers,
     walking the verified greedy path and compacting only accepted nodes into the KV / DeltaNet caches.
  3. Closed-Form *Plato's Key* Orthogonal Procrustes Early-Exit Head (0 gradient steps).
"""
from __future__ import annotations

import time
import mlx.core as mx
import mlx.nn as nn
import numpy as np
try:
    from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
except ImportError:
    from mlx_lm.layers.attention import scaled_dot_product_attention
    from mlx_lm.models.cache import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache

try:
    from hadamard_metal import extract_rope_inv_freq, fused_qkv_rope_split_metal, get_rope_inv_freq
    from hybrid_deltanet import DeltaNetHybridCache
    from uma_coexec import (
        AsyncCPUStateCellEngram,
        TwoTierSessionTreeDrafter,
        get_cached_corpus_engram,
    )
except ImportError:
    from silicon_llm.hadamard_metal import extract_rope_inv_freq, fused_qkv_rope_split_metal, get_rope_inv_freq
    from silicon_llm.hybrid_deltanet import DeltaNetHybridCache
    from silicon_llm.uma_coexec import (
        AsyncCPUStateCellEngram,
        TwoTierSessionTreeDrafter,
        get_cached_corpus_engram,
    )


class PlatoEarlyDraftHead(nn.Module):
    """Plato's Key closed-form orthogonal Procrustes map on RMSNormed intermediate hidden states."""

    def __init__(self, dim: int = 1536, rank_bottleneck: int = 256):
        super().__init__()
        self.dim = dim
        self.procrustes = nn.Linear(dim, dim, bias=True)

    def init_procrustes_closed_form(self, h_early_normed_np: np.ndarray, h_final_normed_np: np.ndarray) -> float:
        mu_a = h_early_normed_np.mean(axis=0, keepdims=True)
        mu_b = h_final_normed_np.mean(axis=0, keepdims=True)
        za = h_early_normed_np - mu_a
        zb = h_final_normed_np - mu_b

        norm_a = float(np.linalg.norm(za, ord="fro")) + 1e-8
        norm_b = float(np.linalg.norm(zb, ord="fro")) + 1e-8
        scale = norm_b / norm_a

        u, _, vt = np.linalg.svd(zb.T @ za, full_matrices=False)
        r_mat = (u @ vt) * scale
        bias = (mu_b[0] - (mu_a[0] @ r_mat.T)).astype(np.float32)

        dtype = self.procrustes.weight.dtype
        self.procrustes.weight = mx.array(r_mat.astype(np.float32)).astype(dtype)
        self.procrustes.bias = mx.array(bias).astype(dtype)
        mx.eval(self.procrustes.weight, self.procrustes.bias)

        pred = (h_early_normed_np @ r_mat.T) + bias[None, :]
        cos = np.sum(pred * h_final_normed_np, axis=-1) / (
            np.linalg.norm(pred, axis=-1) * np.linalg.norm(h_final_normed_np, axis=-1) + 1e-8
        )
        return float(np.mean(cos))

    def __call__(self, h_early_normed: mx.array) -> mx.array:
        return self.procrustes(h_early_normed)


def _readout_logits(model: nn.Module, normed_h: mx.array) -> mx.array:
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(normed_h)
    return model.lm_head(normed_h)


def _get_compiled_readout_argmax(model: nn.Module):
    fn = getattr(model, "_compiled_readout_argmax_fn", None)
    if fn is None:
        @mx.compile
        def _fn(h: mx.array) -> mx.array:
            return mx.argmax(_readout_logits(model, model.model.norm(h))[0], axis=-1)

        model._compiled_readout_argmax_fn = _fn
        fn = _fn
    return fn


_TREE_TOPOLOGY_CACHE: dict[tuple, tuple] = {}


def _get_cached_tree_masks(
    parents_tup: tuple[int, ...],
    depths_tup: tuple[int, ...],
    dtype,
    dn_key: tuple[int, int, int] | None,
):
    key = (parents_tup, dtype, dn_key)
    hit = _TREE_TOPOLOGY_CACHE.get(key)
    if hit is not None:
        return hit

    L = len(parents_tup)
    anc = np.zeros((L, L), dtype=np.bool_)
    for u in range(L):
        anc[u, u] = True
        p = parents_tup[u]
        if p >= 0:
            anc[u] |= anc[p]
    anc_mask_mx = mx.array(np.where(anc, 0.0, -1e4).astype(np.float32)).astype(dtype)

    tree_dn_info = None
    if dn_key is not None:
        w_cur, window_size, n_sinks = dn_key
        n_slide = window_size - n_sinks
        if w_cur > 0:
            k_arr = np.arange(w_cur, dtype=np.int32)[None, :]
            d_arr = np.array(depths_tup, dtype=np.int32)[:, None]
            valid_pre = (k_arr < n_sinks) | (((w_cur + d_arr) - k_arr) < n_slide)
            full_valid = np.concatenate([valid_pre, anc], axis=1)
        else:
            full_valid = anc
        dn_win_mask = mx.array(np.where(full_valid, 0.0, -1e4).astype(np.float32)).astype(dtype)[None, None, :, :]
        dn_meta = mx.array([L, w_cur, w_cur + L, 1, *parents_tup, *depths_tup], dtype=mx.int32)
        mx.eval(dn_win_mask, dn_meta)
        tree_dn_info = (dn_win_mask, dn_meta)

    mx.eval(anc_mask_mx)
    res = (anc_mask_mx, tree_dn_info)
    if len(_TREE_TOPOLOGY_CACHE) > 2048:
        _TREE_TOPOLOGY_CACHE.clear()
    _TREE_TOPOLOGY_CACHE[key] = res
    return res


def forward_partial(
    model: nn.Module,
    h: mx.array,
    start_layer: int,
    end_layer: int,
    caches: list,
) -> mx.array:
    ref_cache = caches[start_layer]
    for idx in range(start_layer, end_layer):
        if hasattr(caches[idx], "keys"):
            ref_cache = caches[idx]
            break
    mask = create_attention_mask(h, ref_cache)
    layers = model.model.layers
    for idx in range(start_layer, end_layer):
        h = layers[idx](h, mask, caches[idx])
    return h


def forward_tree_verify(
    model: nn.Module,
    x_tree: mx.array,
    parents: list[int],
    depths: list[int],
    caches: list,
) -> mx.array:
    """Parallel single-sweep forward pass over a branching speculative token tree `[1, L]`."""
    L = len(parents)
    h = model.model.embed_tokens(x_tree)
    dtype = h.dtype

    t_prev = caches[0].offset
    dn_sample: DeltaNetHybridCache | None = None
    for c_obj in caches:
        if hasattr(c_obj, "keys"):
            t_prev = c_obj.offset
        elif isinstance(c_obj, DeltaNetHybridCache) and dn_sample is None:
            dn_sample = c_obj

    dn_key = None
    if dn_sample is not None:
        w_cur = dn_sample.current_window_len()
        dn_key = (w_cur, dn_sample.window_size, dn_sample.n_sinks)

    anc_mask_mx, tree_dn_info = _get_cached_tree_masks(tuple(parents), tuple(depths), dtype, dn_key)

    if t_prev > 0:
        z_buf = getattr(model, "_zero_tree_mask_buf", None)
        if z_buf is None or z_buf.shape[1] < t_prev or z_buf.dtype != dtype:
            cap = max(8192, t_prev + 1024)
            z_buf = mx.zeros((32, cap), dtype=dtype)
            mx.eval(z_buf)
            model._zero_tree_mask_buf = z_buf
        tree_full_mask = mx.concatenate([z_buf[:L, :t_prev], anc_mask_mx], axis=1)[None, None, :, :]
    else:
        tree_full_mask = anc_mask_mx[None, None, :, :]

    tree_pos_meta = mx.array([L, *[t_prev + d for d in depths]], dtype=mx.int32)

    for idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        c_obj = caches[idx]
        nx = layer.input_layernorm(h)

        if isinstance(c_obj, DeltaNetHybridCache):
            r = attn(nx, mask=None, cache=c_obj, tree_pos_meta=tree_pos_meta, tree_dn_info=tree_dn_info)
        elif hasattr(attn, "use_fused_rope"):
            r = attn(nx, mask=tree_full_mask, cache=c_obj, tree_pos_meta=tree_pos_meta)
        else:
            qkv = mx.concatenate([attn.q_proj(nx), attn.k_proj(nx), attn.v_proj(nx)], axis=-1)
            hd = int(round(attn.scale ** -2))
            inv_f = extract_rope_inv_freq(attn.rope, hd)
            qr, kr, vr, _ = fused_qkv_rope_split_metal(
                qkv, attn.n_heads, attn.n_kv_heads, inv_f, tree_pos_meta=tree_pos_meta, emit_q_raw=False
            )
            c_obj._staged_tree_kv = (kr, vr)
            kr, vr = c_obj.update_and_fetch(kr, vr)
            out_a = scaled_dot_product_attention(qr, kr, vr, cache=c_obj, scale=attn.scale, mask=tree_full_mask)
            r = attn.o_proj(out_a.transpose(0, 2, 1, 3).reshape(1, L, -1))

        h = h + r
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return h


def train_plato_draft_head(
    model: nn.Module,
    calibration_tokens: np.ndarray,
    split_layer: int = 22,
    seq_len: int = 128,
    n_seqs: int = 24,
) -> tuple[PlatoEarlyDraftHead, dict[str, float]]:
    """Fit closed-form Plato's Key Procrustes map on RMSNormed non-BOS hidden states (0 grad steps!)."""
    t0 = time.perf_counter()
    dim = model.args.hidden_size
    model_dtype = model.model.norm.weight.dtype
    head = PlatoEarlyDraftHead(dim=dim)

    max_start = len(calibration_tokens) - seq_len - 1
    starts = np.linspace(0, max(1, max_start), n_seqs, dtype=np.int32)
    seqs = np.stack([calibration_tokens[s : s + seq_len] for s in starts], axis=0)

    he_list, hf_list = [], []
    for i in range(0, n_seqs, 8):
        tok_b = mx.array(seqs[i : i + 8], dtype=mx.int32)
        h = model.model.embed_tokens(tok_b)
        mask = create_attention_mask(h, None)
        for l_idx in range(split_layer):
            h = model.model.layers[l_idx](h, mask, None)
        he = model.model.norm(h)[:, 1:, :]
        for l_idx in range(split_layer, len(model.model.layers)):
            h = model.model.layers[l_idx](h, mask, None)
        hf = model.model.norm(h)[:, 1:, :]
        mx.eval(he, hf)
        he_list.append(he.reshape(-1, dim))
        hf_list.append(hf.reshape(-1, dim))

    he_all = mx.concatenate(he_list, axis=0)
    hf_all = mx.concatenate(hf_list, axis=0)
    mx.eval(he_all, hf_all)

    cos_sim = head.init_procrustes_closed_form(
        np.array(he_all.astype(mx.float32)),
        np.array(hf_all.astype(mx.float32)),
    )
    head.set_dtype(model_dtype)

    sample = mx.array(np.arange(min(512, he_all.shape[0])), dtype=mx.int32)
    t_top = mx.argmax(_readout_logits(model, hf_all[sample]), axis=-1)
    d_top = mx.argmax(_readout_logits(model, head(he_all[sample])), axis=-1)
    raw_top = mx.argmax(_readout_logits(model, he_all[sample]), axis=-1)
    mx.eval(t_top, d_top, raw_top)
    procrustes_acc = float(mx.mean((t_top == d_top).astype(mx.float32)).item())
    logit_lens_acc = float(mx.mean((t_top == raw_top).astype(mx.float32)).item())

    return head, {
        "procrustes_cosine": cos_sim,
        "logit_lens_top1": logit_lens_acc,
        "procrustes_top1": procrustes_acc,
        "fit_seconds": time.perf_counter() - t0,
    }


def make_model_caches(model: nn.Module) -> list:
    caches = []
    proto_kv = make_prompt_cache(model)
    for idx, layer in enumerate(model.model.layers):
        if hasattr(layer.self_attn, "make_cache"):
            caches.append(layer.self_attn.make_cache())
        else:
            caches.append(proto_kv[idx])
    return caches


def warm_speculative_jit(model: nn.Module, max_tree_nodes: int = 10) -> None:
    """Pre-warm MLX Metal & @mx.compile shaders across linear L=1..N, tree L=3..N, and K>=1024 2-pass SDPA."""
    n_layers = len(model.model.layers)
    readout_argmax = _get_compiled_readout_argmax(model)
    # 1. Short-context linear + branching tree shapes L=1..max_tree_nodes (using synthetic constant IDs)
    for w_len in range(1, max_tree_nodes + 1):
        cw = make_model_caches(model)
        x_syn = mx.full((1, 68), 13, dtype=mx.int32)
        mx.eval(forward_partial(model, model.model.embed_tokens(x_syn), 0, n_layers, cw))
        xb = mx.full((1, w_len), 17, dtype=mx.int32)
        hb = forward_partial(model, model.model.embed_tokens(xb), 0, n_layers, cw)
        mx.eval(readout_argmax(hb))
        if w_len >= 3:
            pars = [-1, 0] + [i // 2 for i in range(1, w_len - 1)]
            deps = [0] * w_len
            for u in range(1, w_len):
                deps[u] = deps[pars[u]] + 1
            ht = forward_tree_verify(model, xb, pars, deps, cw)
            mx.eval(readout_argmax(ht))
            # Also warm tree commit / mx.take / trim slice paths so zero Metal JIT happens during timed decode!
            acc_demo = [0, w_len - 1]
            acc_mx = mx.array(acc_demo, dtype=mx.int32)
            for c_obj in cw:
                if isinstance(c_obj, DeltaNetHybridCache):
                    c_obj.commit_accepted_tree(acc_demo)
                    mx.eval(c_obj.state_s_t)
                else:
                    staged = getattr(c_obj, "_staged_tree_kv", None)
                    c_obj._staged_tree_kv = None
                    if staged is not None:
                        kr_s, vr_s = staged
                        c_obj.trim(w_len)
                        k_f, v_f = c_obj.update_and_fetch(mx.take(kr_s, acc_mx, axis=2), mx.take(vr_s, acc_mx, axis=2))
                        mx.eval(k_f, v_f)

    # 2. Long-context K>=1024 2-pass Flash-Decoding SDPA shapes
    cw_long = make_model_caches(model)
    for _ in range(2):
        mx.eval(forward_partial(model, model.model.embed_tokens(mx.full((1, 576), 19, dtype=mx.int32)), 0, n_layers, cw_long))
    for w_len in (1, 2, 4, 6, 8):
        if w_len <= max_tree_nodes:
            xb = mx.full((1, w_len), 23, dtype=mx.int32)
            mx.eval(readout_argmax(forward_partial(model, model.model.embed_tokens(xb), 0, n_layers, cw_long)))
            if w_len >= 3:
                pars = [-1, 0] + [i // 2 for i in range(1, w_len - 1)]
                deps = [0] * w_len
                for u in range(1, w_len):
                    deps[u] = deps[pars[u]] + 1
                mx.eval(readout_argmax(forward_tree_verify(model, xb, pars, deps, cw_long)))
    mx.synchronize()


def generate_self_speculative(
    model: nn.Module,
    draft_head: PlatoEarlyDraftHead | None,
    prompt_ids: list[int],
    max_new_tokens: int = 128,
    split_layer: int = 22,
    draft_k: int = 7,
    calibration_tokens: np.ndarray | None = None,
    min_draft_prob: float = 0.075,
    max_tree_nodes: int = 8,
) -> tuple[list[int], dict[str, float]]:
    """100% lossless speculative greedy decoding via Two-Tier C++20 Tree Drafter + Parallel Metal NAX Verify."""
    n_layers = len(model.model.layers)
    caches = make_model_caches(model)

    # Immutable read-only corpus StateCell128 table + fresh isolated per-call session suffix index (0 leakage!)
    corpus_prior = get_cached_corpus_engram(calibration_tokens)
    tree_drafter = TwoTierSessionTreeDrafter(corpus_prior)
    tree_drafter.append_tokens(prompt_ids)

    t_start = time.perf_counter()
    # Chunked prefill for long prompts (>= 1024 tokens) so peak activation memory stays low & fast!
    if len(prompt_ids) > 1024:
        chunk_sz = 512
        h = None
        for st in range(0, len(prompt_ids), chunk_sz):
            xp = mx.array([prompt_ids[st : st + chunk_sz]], dtype=mx.int32)
            h = forward_partial(model, model.model.embed_tokens(xp), 0, n_layers, caches)
            mx.eval(h)
    else:
        x_prompt = mx.array([prompt_ids], dtype=mx.int32)
        h = forward_partial(model, model.model.embed_tokens(x_prompt), 0, n_layers, caches)

    readout_argmax = _get_compiled_readout_argmax(model)
    next_tok_arr = readout_argmax(h[:, -1:, :])
    mx.eval(next_tok_arr)
    next_tok = int(next_tok_arr[0].item())
    t_prefill = time.perf_counter() - t_start

    generated: list[int] = [next_tok]
    tree_drafter.append_single(next_tok)
    has_deltanet = any(isinstance(c_obj, DeltaNetHybridCache) for c_obj in caches)
    ref_offset_cache = caches[-1]
    for c_obj in caches:
        if hasattr(c_obj, "keys"):
            ref_offset_cache = c_obj
            break

    draft_depth_opportunities = 0
    draft_accepted = 0
    deep_sweeps = 0

    t_decode_start = time.perf_counter()
    while len(generated) < max_new_tokens:
        rem = max_new_tokens - len(generated)
        d_max = min(draft_k, rem - 1) if rem > 1 else 0
        cur_ctx = ref_offset_cache.offset
        long_ctx = cur_ctx >= 1024
        if long_ctx and not has_deltanet:
            # On 28-layer Full-KV models at >=1K context, linear causal speculation (`max_branch=1`)
            # preserves MLX's hardware `mask="causal"` Flash-Decoding (avoiding 28x [L, 4104] float masks!)
            eff_max_nodes = max_tree_nodes
            step_max_branch = 1
            step_branch_prob = min_draft_prob
        elif long_ctx and has_deltanet:
            eff_max_nodes = max_tree_nodes
            step_max_branch = 4
            step_branch_prob = max(min_draft_prob, 0.135)
        else:
            eff_max_nodes = max_tree_nodes
            step_max_branch = 4
            step_branch_prob = min_draft_prob

        node_budget = min(eff_max_nodes, 1 + (rem - 1) * 2) if d_max > 0 else 1

        if node_budget <= 1:
            tokens, parents, depths = [next_tok], [-1], [0]
        else:
            tokens, parents, depths = tree_drafter.build_tree(
                next_tok,
                max_nodes=node_budget,
                max_depth=d_max,
                max_branch=step_max_branch,
                min_cum_prob=min_draft_prob,
                min_branch_prob=step_branch_prob,
            )

        L = len(tokens)
        if L == 1:
            xt = mx.array([[next_tok]], dtype=mx.int32)
            hf = forward_partial(model, model.model.embed_tokens(xt), 0, n_layers, caches)
            nxt = int(readout_argmax(hf)[0].item())
            generated.append(nxt)
            tree_drafter.append_single(nxt)
            next_tok = nxt
            deep_sweeps += 1
            continue

        is_branching = any(parents[u] != u - 1 for u in range(1, L))
        max_tree_depth = max(depths)
        draft_depth_opportunities += max_tree_depth

        x_batch = mx.array([tokens], dtype=mx.int32)

        if not is_branching:
            # Fast linear chain path (0 tree mask overhead!)
            hf_batch = forward_partial(model, model.model.embed_tokens(x_batch), 0, n_layers, caches)
            preds = readout_argmax(hf_batch).tolist()
            deep_sweeps += 1

            mismatch_at = None
            for j in range(L - 1):
                if tokens[j + 1] != preds[j]:
                    mismatch_at = j
                    break

            if mismatch_at is None:
                accepted_tokens = preds[:L]
                draft_accepted += L - 1
                trim_n = 0
            else:
                accepted_tokens = preds[: mismatch_at + 1]
                draft_accepted += mismatch_at
                trim_n = (L - 1) - mismatch_at

            if trim_n > 0:
                for c_obj in caches:
                    c_obj.trim(trim_n)
        else:
            # Parallel branching tree verification path!
            hf_tree = forward_tree_verify(model, x_batch, parents, depths, caches)
            preds = readout_argmax(hf_tree).tolist()
            deep_sweeps += 1

            acc_nodes = [0]
            accepted_tokens = []
            cur = 0
            while True:
                target_tok = int(preds[cur])
                accepted_tokens.append(target_tok)
                matched_child = -1
                for v in range(cur + 1, L):
                    if parents[v] == cur and tokens[v] == target_tok:
                        matched_child = v
                        break
                if matched_child < 0:
                    break
                acc_nodes.append(matched_child)
                cur = matched_child

            m = len(acc_nodes)
            draft_accepted += m - 1
            need_gather = acc_nodes != list(range(m))
            acc_idx_mx = mx.array(acc_nodes, dtype=mx.int32) if need_gather else None

            for c_obj in caches:
                if isinstance(c_obj, DeltaNetHybridCache):
                    c_obj.commit_accepted_tree(acc_nodes)
                else:
                    staged = getattr(c_obj, "_staged_tree_kv", None)
                    c_obj._staged_tree_kv = None
                    if need_gather and staged is not None:
                        # Roll back L tree slots and write ONLY m accepted tokens in-place (refcount==1, ZERO 4K CoW copy!)
                        kr_s, vr_s = staged
                        c_obj.trim(L)
                        c_obj.update_and_fetch(
                            mx.take(kr_s, acc_idx_mx, axis=2),
                            mx.take(vr_s, acc_idx_mx, axis=2),
                        )
                    elif L - m > 0:
                        c_obj.trim(L - m)

        take_toks = accepted_tokens[: max_new_tokens - len(generated)]
        generated.extend(int(t) for t in take_toks)
        tree_drafter.append_tokens(take_toks)
        next_tok = generated[-1]

    decode_sec = time.perf_counter() - t_decode_start
    decode_tokens = len(generated) - 1
    return generated, {
        "prefill_seconds": t_prefill,
        "decode_seconds": decode_sec,
        "decode_tok_per_sec": decode_tokens / max(1e-6, decode_sec),
        "draft_acceptance_rate": draft_accepted / max(1, draft_depth_opportunities),
        "tokens_per_deep_sweep": decode_tokens / max(1, deep_sweeps),
        "deep_sweeps": deep_sweeps,
    }
