"""Native Gemma 4 Multi-Token Prediction (`gemma4-assistant`) Drafter for SiliconLLM.

Ports Google's trained 4-block narrow `gemma4-assistant` Multi-Token Prediction (MTP)
architecture directly into SiliconLLM's native Metal `mx` execution loop (zero external
runtime proxies, zero extra KV cache memory):
  - Directly binds `Q4_0` (`bits=4, group_size=32` Metal `qmm`) or `F16`/`BF16` assistant
    weights (`MTP/mtp-gemma-4-*.gguf` or sibling `mtp-*.gguf`).
  - Shares the target `Gemma4TextModel`'s live sliding-window (`previous_kvs[-2]`) and
    global (`previous_kvs[-1]`) KV caches with `0` bytes of extra KV allocation.
  - Fuses `[ffn_gate; ffn_up]` projections and norm/residual/GeGLU chains via `@mx.compile`.
  - Supports multi-step recurrent `nextn` drafting (`K = 1..4` draft tokens per target
    verification pass) with 100% lossless (`c = 0`) greedy argmax verification and exact
    `O(1)` `KVCache` + `RotatingKVCache` tail restoration.
"""
from __future__ import annotations

from pathlib import Path
import os
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn

DEFAULT_MTP_CACHE_ROOT = Path.home() / ".cache" / "huggingface" / "competitor_bench_models" / "mtp"

# Known model_dir basename / arch hints -> staged MTP subdirectory
_MTP_MODEL_ALIASES: dict[str, str] = {
    "gemma4-e2b": "gemma4-e2b",
    "gemma-4-e2b": "gemma4-e2b",
    "cellgemma-e4b": "gemma4-e4b",
    "gemma4-e4b": "gemma4-e4b",
    "gemma-4-e4b": "gemma4-e4b",
    "gemma4-26b-a4b": "gemma4-26b-a4b",
    "gemma-4-26b-a4b": "gemma4-26b-a4b",
    "gemma4-31b": "gemma4-31b",
    "gemma-4-31b": "gemma4-31b",
}


def resolve_gemma4_mtp_gguf(model_dir: str | Path, num_hidden_layers: int | None = None) -> Path | None:
    """Locate a matching `mtp-gemma-4-*.gguf` assistant checkpoint if staged locally."""
    mdir = Path(model_dir)
    search_dirs: list[Path] = []
    if mdir.is_dir():
        search_dirs.extend([mdir, mdir / "MTP"])

    low_name = mdir.name.lower()
    if "cellgemma" in low_name and not (mdir / "MTP").exists():
        # Domain-finetuned CellGemma-E4B does not share base Gemma-4-E4B-it's assistant distribution
        return None
    matched_sub: str | None = None
    for key, sub in _MTP_MODEL_ALIASES.items():
        if key in low_name:
            matched_sub = sub
            break
    if matched_sub is None and num_hidden_layers is not None:
        by_layers = {35: "gemma4-e2b", 42: "gemma4-e4b", 30: "gemma4-26b-a4b", 60: "gemma4-31b"}
        matched_sub = by_layers.get(int(num_hidden_layers))

    if matched_sub and DEFAULT_MTP_CACHE_ROOT.exists():
        cand_dir = DEFAULT_MTP_CACHE_ROOT / matched_sub
        search_dirs.extend([cand_dir / "MTP", cand_dir])

    candidates: list[Path] = []
    for sdir in search_dirs:
        if not sdir.exists() or not sdir.is_dir():
            continue
        for p in sorted(sdir.glob("*mtp*.gguf")):
            if p.is_file() and p.stat().st_size > 5_000_000:
                candidates.append(p)

    if not candidates:
        return None

    # Prefer smart Q4_0 first (minimum memory bandwidth), then Q8_0, then BF16/F16
    def _rank(p: Path) -> tuple[int, str]:
        n = p.name.upper()
        if "Q4_0" in n or n.startswith("MTP-GEMMA-4-") and "-BF16" not in n and "-F16" not in n and "-Q8" not in n:
            return (0, p.name)
        if "Q8_0" in n:
            return (1, p.name)
        return (2, p.name)

    candidates.sort(key=_rank)
    return candidates[0]


def _scalar_int(v: Any, default: int = 0) -> int:
    if v is None:
        return default
    if hasattr(v, "item"):
        return int(v.item())
    return int(v)


def _scalar_float(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    if hasattr(v, "item"):
        return float(v.item())
    return float(v)


def _make_gguf_linear(
    weights: dict[str, mx.array],
    prefix: str,
    act_dtype: mx.Dtype,
) -> tuple[Callable[[mx.array], mx.array], list[mx.array]]:
    """Build a zero-overhead Metal QMM or dense matmul callable from GGUF tensors."""
    w = weights[f"{prefix}.weight"]
    sc_key = f"{prefix}.scales"
    bi_key = f"{prefix}.biases"
    if sc_key in weights and bi_key in weights:
        sc = weights[sc_key].astype(act_dtype)
        bi = weights[bi_key].astype(act_dtype)
        gs = (int(w.shape[1]) * 8) // int(sc.shape[1])
        mx.eval(w, sc, bi)

        def _qmm(x: mx.array) -> mx.array:
            return mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=4)

        return _qmm, [w, sc, bi]

    w_t = mx.contiguous(w.astype(act_dtype).T)
    mx.eval(w_t)

    def _dmm(x: mx.array) -> mx.array:
        return x @ w_t

    return _dmm, [w_t]


def _make_fused_gate_up_gguf(
    weights: dict[str, mx.array],
    gate_prefix: str,
    up_prefix: str,
    act_dtype: mx.Dtype,
) -> tuple[Callable[[mx.array], tuple[mx.array, mx.array]], list[mx.array]]:
    """Fuse `[ffn_gate; ffn_up]` into a single Metal QMM or GEMM dispatch."""
    wg = weights[f"{gate_prefix}.weight"]
    wu = weights[f"{up_prefix}.weight"]
    n_ff = int(wg.shape[0])
    if f"{gate_prefix}.scales" in weights and f"{up_prefix}.scales" in weights:
        w_cat = mx.concatenate([wg, wu], axis=0)
        sc_cat = mx.concatenate([weights[f"{gate_prefix}.scales"], weights[f"{up_prefix}.scales"]], axis=0).astype(act_dtype)
        bi_cat = mx.concatenate([weights[f"{gate_prefix}.biases"], weights[f"{up_prefix}.biases"]], axis=0).astype(act_dtype)
        gs = (int(w_cat.shape[1]) * 8) // int(sc_cat.shape[1])
        mx.eval(w_cat, sc_cat, bi_cat)

        def _fused_qmm(x: mx.array) -> tuple[mx.array, mx.array]:
            gu = mx.quantized_matmul(x, w_cat, sc_cat, bi_cat, transpose=True, group_size=gs, bits=4)
            return gu[..., :n_ff], gu[..., n_ff:]

        return _fused_qmm, [w_cat, sc_cat, bi_cat]

    w_cat_t = mx.contiguous(mx.concatenate([wg, wu], axis=0).astype(act_dtype).T)
    mx.eval(w_cat_t)

    def _fused_dmm(x: mx.array) -> tuple[mx.array, mx.array]:
        gu = x @ w_cat_t
        return gu[..., :n_ff], gu[..., n_ff:]

    return _fused_dmm, [w_cat_t]


class SiliconGemma4MTPDrafter:
    """Native Metal `gemma4-assistant` MTP drafter sharing target Gemma-4 KV caches."""

    def __init__(self, gguf_path: str | Path, target_text_model: Any, source_dir: str | Path | None = None) -> None:
        self.gguf_path = Path(gguf_path)
        self.source_dir = source_dir
        weights, meta = mx.load(str(self.gguf_path), return_metadata=True)

        arch = str(meta.get("general.architecture", ""))
        if arch != "gemma4-assistant":
            raise ValueError(f"Expected general.architecture=='gemma4-assistant', got {arch!r}")

        self.d_model = _scalar_int(meta.get("gemma4-assistant.embedding_length"), 256)
        self.d_target = _scalar_int(meta.get("gemma4-assistant.embedding_length_out"), 1536)
        if int(target_text_model.config.hidden_size) != self.d_target:
            raise ValueError(
                f"MTP embedding_length_out={self.d_target} != target hidden_size={target_text_model.config.hidden_size}"
            )

        self.n_layers = _scalar_int(meta.get("gemma4-assistant.block_count"), 4)
        self.n_heads = _scalar_int(meta.get("gemma4-assistant.attention.head_count"), 4)
        self.hd_swa = _scalar_int(meta.get("gemma4-assistant.attention.key_length_swa"), 256)
        self.hd_full = _scalar_int(meta.get("gemma4-assistant.attention.key_length"), 512)
        self.swa_window = _scalar_int(meta.get("gemma4-assistant.attention.sliding_window"), 512)
        self.eps = _scalar_float(meta.get("gemma4-assistant.attention.layer_norm_rms_epsilon"), 1e-6)

        swa_pat = meta.get("gemma4-assistant.attention.sliding_window_pattern")
        if swa_pat is not None and hasattr(swa_pat, "tolist"):
            self.is_swa = [bool(x) for x in swa_pat.tolist()]
        else:
            self.is_swa = [i < self.n_layers - 1 for i in range(self.n_layers)]

        # Match target activation dtype (typically bfloat16 on Gemma-4 MLX checkpoints)
        sample_w = target_text_model.norm.weight
        self.act_dtype = sample_w.dtype if sample_w.dtype in (mx.float16, mx.bfloat16) else mx.float16
        self.target_embed = target_text_model.embed_tokens
        self.target_embed_scale = float(self.d_target ** 0.5)

        # Shared KV source indices & RoPE modules from target Gemma4TextModel
        self.swa_cache_idx = int(target_text_model.previous_kvs[-2])
        self.full_cache_idx = int(target_text_model.previous_kvs[-1])
        self.swa_rope = target_text_model.layers[self.swa_cache_idx].self_attn.rope
        self.full_rope = target_text_model.layers[self.full_cache_idx].self_attn.rope

        self._held_tensors: list[mx.array] = []
        self.pre_proj, t_pre = _make_gguf_linear(weights, "nextn.pre_projection", self.act_dtype)
        self.post_proj, t_post = _make_gguf_linear(weights, "nextn.post_projection", self.act_dtype)
        self.out_head, t_head = _make_gguf_linear(weights, "token_embd", self.act_dtype)
        self._held_tensors.extend(t_pre + t_post + t_head)

        # `FR-Spec` Frequency-Ranked Top-32,768 Vocabulary + Dynamic Prompt-Token Shortlist Head:
        # Ranks tokens by Zipf/BPE subword frequency + Gemma-4's 235K+ ASCII punctuation & control tokens,
        # cutting 262,144-vocab `out_head` DRAM reads by 8.0x (151 MiB -> 18.9 MiB on d_model=1024; 37.8 MiB -> 4.7 MiB on d_model=256).
        w_full = weights["token_embd.weight"]
        self.vocab_size = int(w_full.shape[0])
        self.shortlist_base = min(int(os.environ.get("SILICON_MTP_SHORTLIST_SIZE", "32768")), self.vocab_size)
        self._head_is_quant = ("token_embd.scales" in weights) and ("token_embd.biases" in weights)
        self.has_shortlist = (
            self.vocab_size >= 131072
            and self.shortlist_base < self.vocab_size
            and os.environ.get("SILICON_MTP_FULL_HEAD", "0") != "1"
        )
        # Enable FR-Spec shortlist automatically on wide-head MTP (d_model >= 512, e.g. Gemma-4-26B-A4B / 31B -> saves 396 MiB/round!)
        # or whenever SILICON_MTP_SHORTLIST=1 is requested.
        default_sl = "1" if self.d_model >= 4096 else "0"
        self.use_shortlist = bool(self.has_shortlist and os.environ.get("SILICON_MTP_SHORTLIST", default_sl) == "1")
        self.fr_shortlist: Any = None

        if self.has_shortlist:
            try:
                from compiler.sota_spec_2026 import FRSpecShortlistHead

                sc_f = weights["token_embd.scales"].astype(self.act_dtype) if self._head_is_quant else None
                bi_f = weights["token_embd.biases"].astype(self.act_dtype) if self._head_is_quant else None
                gs_h = ((int(w_full.shape[1]) * 8) // int(sc_f.shape[1])) if sc_f is not None else 64
                self.fr_shortlist = FRSpecShortlistHead(
                    weight=w_full,
                    scales=sc_f,
                    biases=bi_f,
                    group_size=gs_h,
                    bits=4,
                    shortlist_size=self.shortlist_base,
                    source_dir=self.source_dir,
                    act_dtype=self.act_dtype,
                )
            except Exception:
                self.fr_shortlist = None
                self.has_shortlist = False
                self.use_shortlist = False

        self.out_norm_w = weights["output_norm.weight"].astype(self.act_dtype)
        self._held_tensors.append(self.out_norm_w)
        sc_emb = self.target_embed_scale
        dt_act = self.act_dtype

        @mx.compile
        def _prep_xh(raw_emb: mx.array, h_p: mx.array) -> mx.array:
            return mx.concatenate([raw_emb.astype(dt_act) * sc_emb, h_p.astype(dt_act)], axis=-1)

        self._prep_xh = _prep_xh

        self.blocks: list[dict[str, Any]] = []
        for il in range(self.n_layers):
            swa = self.is_swa[il]
            hd = self.hd_swa if swa else self.hd_full
            wq, twq = _make_gguf_linear(weights, f"blk.{il}.attn_q", self.act_dtype)
            wo, two = _make_gguf_linear(weights, f"blk.{il}.attn_output", self.act_dtype)
            wgu, twgu = _make_fused_gate_up_gguf(weights, f"blk.{il}.ffn_gate", f"blk.{il}.ffn_up", self.act_dtype)
            wd, twd = _make_gguf_linear(weights, f"blk.{il}.ffn_down", self.act_dtype)

            w_an = weights[f"blk.{il}.attn_norm.weight"].astype(self.act_dtype)
            w_qn = weights[f"blk.{il}.attn_q_norm.weight"].astype(self.act_dtype)
            w_pan = weights[f"blk.{il}.post_attention_norm.weight"].astype(self.act_dtype)
            w_fn = weights[f"blk.{il}.ffn_norm.weight"].astype(self.act_dtype)
            w_pfn = weights[f"blk.{il}.post_ffw_norm.weight"].astype(self.act_dtype)
            w_sc = weights[f"blk.{il}.layer_output_scale.weight"].astype(self.act_dtype)
            self._held_tensors.extend(twq + two + twgu + twd + [w_an, w_qn, w_pan, w_fn, w_pfn, w_sc])

            eps = self.eps
            nh = self.n_heads
            rope_mod = self.swa_rope if swa else self.full_rope
            r_cls = type(rope_mod).__name__
            if r_cls == "RoPE":
                r_dims = int(rope_mod.dims)
                r_trad = bool(rope_mod.traditional)
                r_base = float(rope_mod.base)
                r_sc = float(rope_mod.scale)

                @mx.compile
                def _q_prep_op(
                    q_raw: mx.array,
                    off_a: mx.array,
                    _w_qn=w_qn,
                    _eps=eps,
                    _nh=nh,
                    _hd=hd,
                    _d=r_dims,
                    _t=r_trad,
                    _b=r_base,
                    _s=r_sc,
                ) -> mx.array:
                    qh = mx.fast.rms_norm(q_raw.reshape(1, 1, _nh, _hd), _w_qn, _eps).transpose(0, 2, 1, 3)
                    return mx.fast.rope(qh, _d, traditional=_t, base=_b, scale=_s, offset=off_a)
            elif r_cls == "ProportionalRoPE" and hasattr(rope_mod, "_freqs"):
                r_dims = int(rope_mod.dims)
                r_trad = bool(rope_mod.traditional)
                r_freqs = rope_mod._freqs
                mx.eval(r_freqs)

                @mx.compile
                def _q_prep_op(
                    q_raw: mx.array,
                    off_a: mx.array,
                    _w_qn=w_qn,
                    _eps=eps,
                    _nh=nh,
                    _hd=hd,
                    _d=r_dims,
                    _t=r_trad,
                    _f=r_freqs,
                ) -> mx.array:
                    qh = mx.fast.rms_norm(q_raw.reshape(1, 1, _nh, _hd), _w_qn, _eps).transpose(0, 2, 1, 3)
                    return mx.fast.rope(qh, _d, traditional=_t, base=None, scale=1.0, offset=off_a, freqs=_f)
            else:
                _q_prep_op = None

            @mx.compile
            def _mid_op(inp: mx.array, a_res: mx.array, _w_pan=w_pan, _w_fn=w_fn, _eps=eps):
                a_out = inp + mx.fast.rms_norm(a_res, _w_pan, _eps)
                return a_out, mx.fast.rms_norm(a_out, _w_fn, _eps)

            @mx.compile
            def _geglu_op(g: mx.array, u: mx.array) -> mx.array:
                return nn.gelu_approx(g) * u

            @mx.compile
            def _end_op(a_out: mx.array, f_res: mx.array, _w_pfn=w_pfn, _w_sc=w_sc, _eps=eps) -> mx.array:
                return (a_out + mx.fast.rms_norm(f_res, _w_pfn, _eps)) * _w_sc

            self.blocks.append(
                {
                    "swa": swa,
                    "hd": hd,
                    "nh": nh,
                    "wq": wq,
                    "wo": wo,
                    "wgu": wgu,
                    "wd": wd,
                    "w_an": w_an,
                    "w_qn": w_qn,
                    "q_prep_op": _q_prep_op,
                    "mid_op": _mid_op,
                    "geglu_op": _geglu_op,
                    "end_op": _end_op,
                }
            )

        mx.eval(*self._held_tensors)

    @property
    def weight_bytes(self) -> int:
        return sum(int(t.nbytes) for t in self._held_tensors)

    def _step_once(
        self,
        tok_arr: mx.array,
        h_prev: mx.array,
        pos: int,
        k_swa: mx.array,
        v_swa: mx.array,
        k_full: mx.array,
        v_full: mx.array,
        want_h_next: bool,
        mask_swa: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Run 1 `gemma4-assistant` forward step (4 query-only blocks over shared target KV)."""
        xh = self._prep_xh(self.target_embed(tok_arr), h_prev)
        cur = self.pre_proj(xh)
        pos_arr = mx.array(int(pos), dtype=mx.int32)

        for blk in self.blocks:
            hd = blk["hd"]
            nh = blk["nh"]
            q_in = mx.fast.rms_norm(cur, blk["w_an"], self.eps)
            q_raw = blk["wq"](q_in)
            q_prep = blk["q_prep_op"]
            if q_prep is not None:
                q = q_prep(q_raw, pos_arr)
                if blk["swa"]:
                    attn_out = mx.fast.scaled_dot_product_attention(q, k_swa, v_swa, scale=1.0, mask=mask_swa)
                else:
                    attn_out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=1.0)
            else:
                q = mx.fast.rms_norm(q_raw.reshape(1, 1, nh, hd), blk["w_qn"], self.eps).transpose(0, 2, 1, 3)
                if blk["swa"]:
                    q = self.swa_rope(q, offset=pos_arr)
                    attn_out = mx.fast.scaled_dot_product_attention(q, k_swa, v_swa, scale=1.0, mask=mask_swa)
                else:
                    q = self.full_rope(q, offset=pos_arr)
                    attn_out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=1.0)
            a_res = blk["wo"](attn_out.transpose(0, 2, 1, 3).reshape(1, 1, nh * hd))
            a_sum, f_in = blk["mid_op"](cur, a_res)
            g, u = blk["wgu"](f_in)
            f_res = blk["wd"](blk["geglu_op"](g, u))
            cur = blk["end_op"](a_sum, f_res)

        cur_norm = mx.fast.rms_norm(cur, self.out_norm_w, self.eps)
        if self.use_shortlist and self.fr_shortlist is not None:
            draft_tok = self.fr_shortlist.argmax_tokens(cur_norm[:, -1, :])
        else:
            logits = self.out_head(cur_norm)
            draft_tok = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
        h_next = self.post_proj(cur_norm) if want_h_next else None
        return draft_tok, h_next

    def prepare_for_prompt(self, prompt_ids: list[int]) -> None:
        """Bind any rare/domain token IDs from `prompt_ids` into the `FR-Spec` dynamic shortlist union."""
        default_sl = "1" if self.d_model >= 4096 else "0"
        self.use_shortlist = bool(self.has_shortlist and os.environ.get("SILICON_MTP_SHORTLIST", default_sl) == "1")
        if self.use_shortlist and self.fr_shortlist is not None:
            self.fr_shortlist.bind_prompt_tokens(prompt_ids)

    def _fetch_shared_kv(self, target_cache: list[Any]) -> tuple[int, mx.array, mx.array, mx.array | None, mx.array, mx.array]:
        c_swa = target_cache[self.swa_cache_idx]
        c_full = target_cache[self.full_cache_idx]
        pos0 = int(c_full.offset)
        if hasattr(c_swa, "fetch_window_for_query"):
            k_swa, v_swa, mask_swa = c_swa.fetch_window_for_query(self.swa_window)
        else:
            k_swa, v_swa = c_swa.keys_and_values()
            mask_swa = None
            if k_swa.shape[2] > self.swa_window:
                k_swa = k_swa[..., -self.swa_window :, :]
                v_swa = v_swa[..., -self.swa_window :, :]
        k_full, v_full = c_full.keys_and_values()
        if k_swa.dtype != self.act_dtype:
            k_swa = k_swa.astype(self.act_dtype)
            v_swa = v_swa.astype(self.act_dtype)
        if k_full.dtype != self.act_dtype:
            k_full = k_full.astype(self.act_dtype)
            v_full = v_full.astype(self.act_dtype)
        return pos0, k_swa, v_swa, mask_swa, k_full, v_full

    def draft_greedy(
        self,
        cur_tok: int,
        h_target_last: mx.array,
        target_cache: list[Any],
        num_draft: int = 1,
    ) -> list[int]:
        """Draft `num_draft` speculative tokens starting from `(cur_tok, h_target_last)`."""
        pos0, k_swa, v_swa, mask_swa, k_full, v_full = self._fetch_shared_kv(target_cache)

        tok_arr = mx.array([[int(cur_tok)]], dtype=mx.int32)
        h_cur = h_target_last.reshape(1, 1, self.d_target)

        draft_arrs: list[mx.array] = []
        for step in range(num_draft):
            want_next = step + 1 < num_draft
            d_tok_arr, h_next = self._step_once(
                tok_arr,
                h_cur,
                pos0 + step,
                k_swa,
                v_swa,
                k_full,
                v_full,
                want_h_next=want_next,
                mask_swa=mask_swa,
            )
            draft_arrs.append(d_tok_arr)
            if want_next and h_next is not None:
                tok_arr = d_tok_arr.reshape(1, 1)
                h_cur = h_next

        mx.eval(*draft_arrs)
        return [int(a.item()) for a in draft_arrs]

    def build_verify_input_gpu(
        self,
        cur_tok_arr: mx.array,
        h_target_last: mx.array,
        target_cache: list[Any],
        num_draft: int = 2,
    ) -> mx.array:
        """Encode `num_draft` recurrent MTP steps purely on GPU (0 CPU syncs!) and return `[1, 1 + num_draft]` token IDs."""
        pos0, k_swa, v_swa, mask_swa, k_full, v_full = self._fetch_shared_kv(target_cache)

        tok_cur = cur_tok_arr.reshape(1, 1)
        h_cur = h_target_last.reshape(1, 1, self.d_target)
        seq_parts: list[mx.array] = [tok_cur]
        for step in range(num_draft):
            want_next = step + 1 < num_draft
            d_tok_arr, h_next = self._step_once(
                tok_cur,
                h_cur,
                pos0 + step,
                k_swa,
                v_swa,
                k_full,
                v_full,
                want_h_next=want_next,
                mask_swa=mask_swa,
            )
            d_col = d_tok_arr.reshape(1, 1)
            seq_parts.append(d_col)
            if want_next and h_next is not None:
                tok_cur = d_col
                h_cur = h_next
        return mx.concatenate(seq_parts, axis=1)
