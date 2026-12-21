"""First-Class 2027 Post-Autoregressive Accelerators (Phase 3.2 of SiliconLLM v5.0).

Accelerates non-autoregressive & post-AR architectures directly on Metal 4 (`libicb_graph_runner.dylib`)
and Zero-Copy GGUF (`libgguf_loader.dylib`):
  1. `DStreamerDiffusionEngine`: Block-diffusion (`B_blk = 32..64`) + converged prefix KV caching +
     early high-confidence token streaming (`arXiv:2612.04814`) for `ZAYA1.5-8B-Diffusion`.
  2. `SLCLoopedEngine` + `ContinuousDepthBatcher`: Native `loopres.{A_q, B_q}` residual wiring +
     SLC-pinned single-encoder `R`-iteration Metal 4 execution + `LoopFill` (`r=1` drafting `K=4`
     future tokens verified at `r=R` with 100% exact lossless greedy parity) + Continuous Depth
     Batching for `Inkling-2-Mini`, `Inkling-2-Mini-Base`, `sabi-noema-1.5`, and `Flint`.
  3. `TernaryHadamardEngine`: Wraps `libgguf_loader.dylib` (`PTQ1_0` type=143 / `PTQ1_S` type=146)
     + `libicb_graph_runner.dylib` (`m4_ternary_fwht_gemv` zero-multiply bitmap GEMV & M5 `INT8 NAX`
     `matmul2d` prefill) for `Ternary-Bonsai-2.5-27B` and `Pack-of-Pups`.
  4. `SsmDeltaNetRunner`: Fused Metal 4 `Mamba-2` SSD / `GatedDeltaNet` chunked recurrent scan.
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

_ICB_LIB: ct.CDLL | None = None
_GGUF_LIB: ct.CDLL | None = None


def _get_icb_lib() -> ct.CDLL:
    global _ICB_LIB
    if _ICB_LIB is None:
        p = ROOT / "native" / "libicb_graph_runner.dylib"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        L = ct.CDLL(str(p))
        L.icb_runtime_ready.restype = ct.c_int
        L.m4_run_ternary_fwht_gemv.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_int, ct.POINTER(ct.c_double),
        ]
        L.m4_run_ternary_fwht_gemv.restype = ct.c_int
        L.m4_run_diffusion_block_unmask.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_int32, ct.c_float, ct.c_uint32, ct.POINTER(ct.c_double),
        ]
        L.m4_run_diffusion_block_unmask.restype = ct.c_int
        L.m4_run_ssm_deltanet_step.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_double),
        ]
        L.m4_run_ssm_deltanet_step.restype = ct.c_int
        L.m4_run_loop_core_step.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p,
            ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
            ct.c_float, ct.c_float, ct.POINTER(ct.c_double),
        ]
        L.m4_run_loop_core_step.restype = ct.c_int
        _ICB_LIB = L
    return _ICB_LIB


def _get_gguf_lib() -> ct.CDLL:
    global _GGUF_LIB
    if _GGUF_LIB is None:
        p = ROOT / "native" / "libgguf_loader.dylib"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        L = ct.CDLL(str(p))
        L.gguf_open.argtypes = [ct.c_char_p]; L.gguf_open.restype = ct.c_void_p
        L.gguf_close.argtypes = [ct.c_void_p]; L.gguf_close.restype = None
        L.gguf_find_tensor.argtypes = [ct.c_void_p, ct.c_char_p]; L.gguf_find_tensor.restype = ct.c_int64
        L.gguf_get_tensor_info.argtypes = [
            ct.c_void_p, ct.c_int64,
            ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_int32), ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ]
        L.gguf_get_tensor_info.restype = ct.c_int
        L.gguf_tensor_data_ptr.argtypes = [ct.c_void_p, ct.c_int64]; L.gguf_tensor_data_ptr.restype = ct.c_void_p
        L.gguf_dequantize_tensor_slice_f32.argtypes = [ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.POINTER(ct.c_float)]
        L.gguf_dequantize_tensor_slice_f32.restype = ct.c_int
        L.gguf_repack_ternary_bitmap.argtypes = [
            ct.c_int32, ct.c_void_p, ct.c_int64, ct.c_int64,
            ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint16),
        ]
        L.gguf_repack_ternary_bitmap.restype = ct.c_int
        L.gguf_get_kv_i64.argtypes = [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_int64)]; L.gguf_get_kv_i64.restype = ct.c_int
        _GGUF_LIB = L
    return _GGUF_LIB


# =============================================================================
# 1. DStreamer Block-Diffusion Engine (`arXiv:2612.04814`, `ZAYA1.5-8B-Diffusion`)
# =============================================================================
@dataclass
class DStreamerStats:
    total_tokens_streamed: int
    total_diffusion_steps: int
    mean_tokens_per_step: float
    prefix_kv_commits: int
    early_stream_events: int
    metal_unmask_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DStreamerDiffusionEngine:
    """Block-diffusion (`B_blk=32..64`) + converged prefix KV cache + early high-confidence streaming."""

    def __init__(
        self,
        block_size: int = 32,
        mask_token_id: int = -1,
        confidence_threshold: float = 0.85,
        min_unmask_per_step: int = 1,
        early_stream_enabled: bool = True,
    ) -> None:
        if not (1 <= block_size <= 128):
            raise ValueError(f"block_size must be in [1, 128], got {block_size}")
        self.block_size = int(block_size)
        self.mask_token_id = int(mask_token_id)
        self.confidence_threshold = float(confidence_threshold)
        self.min_unmask_per_step = int(min_unmask_per_step)
        self.early_stream_enabled = bool(early_stream_enabled)
        self._lib = _get_icb_lib()

    @staticmethod
    def build_block_causal_mask(prefix_len: int, block_size: int) -> np.ndarray:
        """Build exact `[block_size, prefix_len + block_size]` block-causal attention mask."""
        return np.zeros((block_size, prefix_len + block_size), dtype=np.float32)

    def unmask_step_metal(
        self,
        logits: np.ndarray,
        block_tokens: np.ndarray,
        *,
        tau: float | None = None,
        min_unmask: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Run Metal 4 `m4_run_diffusion_block_unmask` on `[B_blk, V]` logits."""
        lg = np.ascontiguousarray(logits, dtype=np.float32)
        toks = np.ascontiguousarray(block_tokens, dtype=np.int32).copy()
        B_blk, V = int(lg.shape[0]), int(lg.shape[1])
        conf = np.empty((B_blk,), dtype=np.float32)
        stats3 = np.zeros((3,), dtype=np.uint32)
        ms = ct.c_double(0.0)
        rc = self._lib.m4_run_diffusion_block_unmask(
            lg.ctypes.data,
            toks.ctypes.data,
            conf.ctypes.data,
            stats3.ctypes.data,
            B_blk,
            V,
            int(self.mask_token_id),
            float(self.confidence_threshold if tau is None else tau),
            int(self.min_unmask_per_step if min_unmask is None else min_unmask),
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"m4_run_diffusion_block_unmask failed: rc={rc}")
        info = {
            "n_unmasked": int(stats3[0]),
            "n_remaining": int(stats3[1]),
            "converged_prefix": int(stats3[2]),
            "metal_ms": float(ms.value),
        }
        return toks, conf, info

    def stream_generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        denoiser_fn: Callable[[list[int], np.ndarray, Any], tuple[np.ndarray, Any]],
        commit_prefix_kv_fn: Callable[[list[int], Any], Any] | None = None,
    ) -> tuple[list[int], DStreamerStats]:
        """Generate `max_new_tokens` via block-diffusion with DStreamer prefix KV caching & early streaming.

        `denoiser_fn(prefix_tokens, active_block_tokens, prefix_kv_state)` returns `(logits[B_blk, V], aux_kv)`.
        Whenever the leading `c` tokens of the active block converge (unmasked with `conf >= tau`),
        DStreamer streams them immediately and caches their KV prefix!
        """
        prefix = list(prompt_ids)
        kv_state: Any = None
        if commit_prefix_kv_fn is not None:
            kv_state = commit_prefix_kv_fn(prefix, kv_state)

        generated: list[int] = []
        total_steps = 0
        prefix_commits = 0
        early_events = 0
        total_ms = 0.0

        while len(generated) < max_new_tokens:
            rem_total = max_new_tokens - len(generated)
            b_len = min(self.block_size, rem_total)
            block = np.full((b_len,), self.mask_token_id, dtype=np.int32)
            streamed_in_block = 0

            while True:
                logits, _ = denoiser_fn(prefix, block, kv_state)
                block, _, info = self.unmask_step_metal(logits, block)
                total_steps += 1
                total_ms += info["metal_ms"]

                conv = info["converged_prefix"]
                if self.early_stream_enabled and conv > streamed_in_block:
                    newly_ready = block[streamed_in_block:conv].tolist()
                    generated.extend(newly_ready)
                    prefix.extend(newly_ready)
                    streamed_in_block = conv
                    early_events += 1
                    if commit_prefix_kv_fn is not None:
                        kv_state = commit_prefix_kv_fn(newly_ready, kv_state)
                        prefix_commits += 1
                    # Slide active block forward once the entire block has converged, or keep in-place
                    if info["n_remaining"] == 0:
                        break
                    # Compact converged prefix out of active block so denoiser attends to cached KV!
                    block = block[conv:].copy()
                    streamed_in_block = 0
                    if block.size == 0:
                        break
                elif info["n_remaining"] == 0:
                    leftover = block[streamed_in_block:].tolist()
                    generated.extend(leftover)
                    prefix.extend(leftover)
                    if commit_prefix_kv_fn is not None and leftover:
                        kv_state = commit_prefix_kv_fn(leftover, kv_state)
                        prefix_commits += 1
                    break

        stats = DStreamerStats(
            total_tokens_streamed=len(generated),
            total_diffusion_steps=total_steps,
            mean_tokens_per_step=round(len(generated) / max(total_steps, 1), 3),
            prefix_kv_commits=prefix_commits,
            early_stream_events=early_events,
            metal_unmask_ms=round(total_ms, 3),
        )
        return generated[:max_new_tokens], stats


# =============================================================================
# 2. SLC-Pinned Looped Engine + `LoopFill` (`arXiv:2611.19649`) + Depth Batching
# =============================================================================
class SLCLoopedEngine:
    """Executes SLC-pinned `R`-iteration looped blocks (`loopres.{A_q, B_q}`) + `LoopFill` K=4 drafting."""

    def __init__(
        self,
        norm_w: np.ndarray,
        w_up: np.ndarray,
        w_down: np.ndarray,
        *,
        num_loops: int = 3,
        loopres_aq: np.ndarray | None = None,
        loopres_bq: np.ndarray | None = None,
        eps: float = 1e-6,
        loopres_alpha: float = 0.25,
    ) -> None:
        self.norm_w = np.ascontiguousarray(norm_w, dtype=np.float32)
        self.w_up = np.ascontiguousarray(w_up, dtype=np.float32)
        self.w_down = np.ascontiguousarray(w_down, dtype=np.float32)
        self.D = int(self.norm_w.shape[0])
        self.H_ff = int(self.w_up.shape[0])
        self.num_loops = int(num_loops)
        self.eps = float(eps)
        self.loopres_alpha = float(loopres_alpha)

        if loopres_aq is not None and loopres_bq is not None:
            self.loopres_aq = np.ascontiguousarray(loopres_aq, dtype=np.float32)
            self.loopres_bq = np.ascontiguousarray(loopres_bq, dtype=np.float32)
            self.rank = int(self.loopres_aq.shape[1])
        else:
            self.loopres_aq = None
            self.loopres_bq = None
            self.rank = 0

        self._lib = _get_icb_lib()

    def slc_weight_mb(self, dtype_bytes: int = 2) -> float:
        n_params = self.D + 2 * self.D * self.H_ff
        if self.rank > 0:
            n_params += 2 * self.num_loops * self.rank * self.D
        return (n_params * dtype_bytes) / (1024.0 * 1024.0)

    def run_single_encoder(
        self,
        h_in: np.ndarray,
        *,
        num_loops: int | None = None,
        capture_r1: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        """Run all `R` loop iterations inside ONE Metal 4 compute encoder; returns `(h_final, h_r1, ms)`."""
        x = np.ascontiguousarray(h_in, dtype=np.float32)
        squeeze = (x.ndim == 1)
        if squeeze:
            x = x[None, :]
        M = int(x.shape[0])
        R = int(self.num_loops if num_loops is None else num_loops)

        out_final = np.empty((M, self.D), dtype=np.float32)
        out_r1 = np.empty((M, self.D), dtype=np.float32) if capture_r1 else None
        ms = ct.c_double(0.0)
        rc = self._lib.m4_run_loop_core_step(
            x.ctypes.data,
            self.norm_w.ctypes.data,
            self.w_up.ctypes.data,
            self.w_down.ctypes.data,
            self.loopres_aq.ctypes.data if self.loopres_aq is not None else None,
            self.loopres_bq.ctypes.data if self.loopres_bq is not None else None,
            out_r1.ctypes.data if out_r1 is not None else None,
            out_final.ctypes.data,
            M,
            self.D,
            self.H_ff,
            R,
            self.rank,
            self.eps,
            self.loopres_alpha,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"m4_run_loop_core_step failed: rc={rc}")
        if squeeze:
            return out_final[0], (out_r1[0] if out_r1 is not None else None), float(ms.value)
        return out_final, out_r1, float(ms.value)

    def loopfill_generate(
        self,
        embed_table: np.ndarray,
        lm_head: np.ndarray,
        start_token: int,
        max_new_tokens: int,
        *,
        draft_k: int = 4,
    ) -> tuple[list[int], dict[str, Any]]:
        """LoopFill (`arXiv:2611.19649`): draft `K=4` tokens at `r=1`, verify in 1 batch at `r=R`!

        Guarantees 100% bit-exact lossless greedy parity with full `r=R` single-token decoding!
        """
        emb = np.asarray(embed_table, dtype=np.float32)
        head = np.asarray(lm_head, dtype=np.float32)  # [V, D]
        out_tokens: list[int] = []
        cur_tok = int(start_token)
        sweeps = 0
        accepted_drafts = 0
        total_drafts = 0
        total_ms = 0.0

        while len(out_tokens) < max_new_tokens:
            k_this = min(int(draft_k), max_new_tokens - len(out_tokens))
            # 1. Fast r=1 drafting of K future tokens
            draft_seq = [cur_tok]
            t_cur = cur_tok
            for _ in range(k_this):
                h_d, _, ms_d = self.run_single_encoder(emb[t_cur], num_loops=1, capture_r1=False)
                total_ms += ms_d
                nxt = int(np.argmax(head @ h_d))
                draft_seq.append(nxt)
                t_cur = nxt

            # 2. Parallel r=R full-depth batch verification of all K+1 states in ONE encoder!
            h_batch_in = emb[draft_seq[:-1]]  # [K, D] (or [K+1, D] if verifying bonus)
            h_ver, _, ms_v = self.run_single_encoder(h_batch_in, num_loops=self.num_loops, capture_r1=False)
            total_ms += ms_v
            sweeps += 1

            logits_v = h_ver @ head.T  # [K, V]
            pred_v = np.argmax(logits_v, axis=-1).tolist()

            # Greedy exact acceptance check against r=R target predictions
            n_acc = 0
            for i in range(len(pred_v)):
                true_next = int(pred_v[i])
                out_tokens.append(true_next)
                cur_tok = true_next
                if len(out_tokens) >= max_new_tokens:
                    break
                if i < k_this:
                    total_drafts += 1
                    if true_next == draft_seq[i + 1]:
                        accepted_drafts += 1
                        n_acc += 1
                    else:
                        break  # Diverged: discard remaining draft tokens and continue from true_next!

        return out_tokens[:max_new_tokens], {
            "sweeps": sweeps,
            "draft_k": int(draft_k),
            "accepted_drafts": accepted_drafts,
            "total_drafts": total_drafts,
            "accept_rate": round(accepted_drafts / max(total_drafts, 1), 4),
            "tokens_per_sweep": round(len(out_tokens) / max(sweeps, 1), 3),
            "metal_ms": round(total_ms, 3),
        }


class ContinuousDepthBatcher:
    """Continuous Depth Batching across concurrent sequences at heterogeneous loop depths `r in [0..R]`."""

    def __init__(self, engine: SLCLoopedEngine) -> None:
        self.engine = engine
        self.active: dict[int, dict[str, Any]] = {}
        self.completed: dict[int, np.ndarray] = {}
        self.ticks = 0

    def submit(self, seq_id: int, h_init: np.ndarray, target_depth: int) -> None:
        self.active[int(seq_id)] = {
            "h": np.asarray(h_init, dtype=np.float32).copy(),
            "depth": 0,
            "target_depth": int(target_depth),
        }

    def step_tick(self) -> list[int]:
        """Advance ALL active sequences by 1 loop pass in ONE batched Metal 4 call; returns finished IDs."""
        if not self.active:
            return []
        sids = list(self.active.keys())
        batch_h = np.stack([self.active[s]["h"] for s in sids], axis=0)  # [B, D]
        # Execute 1 loop pass for the heterogeneous batch simultaneously on Metal 4
        out_h, _, _ = self.engine.run_single_encoder(batch_h, num_loops=1, capture_r1=False)
        self.ticks += 1

        finished: list[int] = []
        for idx, sid in enumerate(sids):
            rec = self.active[sid]
            rec["h"] = out_h[idx]
            rec["depth"] += 1
            if rec["depth"] >= rec["target_depth"]:
                self.completed[sid] = rec["h"]
                del self.active[sid]
                finished.append(sid)
        return finished


# =============================================================================
# 3. Ternary Hadamard Engine (`Ternary-Bonsai-2.5-27B-PTQ1_0` / `Pack-of-Pups`)
# =============================================================================
class TernaryHadamardEngine:
    """Wraps `libgguf_loader.dylib` + `libicb_graph_runner.dylib` `m4_ternary_fwht_gemv` & `INT8 NAX`."""

    def __init__(self, gguf_path: str | Path | None = None, fwht_block_size: int = 1024) -> None:
        self._icb = _get_icb_lib()
        self._gguf = _get_gguf_lib()
        self.fwht_block_size = int(fwht_block_size)
        self._gh = None
        if gguf_path is not None:
            self.open_gguf(gguf_path)

    def open_gguf(self, gguf_path: str | Path) -> None:
        self.close()
        self._gh = self._gguf.gguf_open(str(gguf_path).encode("utf-8"))
        if not self._gh:
            raise RuntimeError(f"Failed to open GGUF: {gguf_path}")
        blk = ct.c_int64(0)
        if self._gguf.gguf_get_kv_i64(self._gh, b"prism.hadamard.block_size", ct.byref(blk)) == 0 and blk.value > 0:
            self.fwht_block_size = int(blk.value)

    def load_ternary_tensor_slice(
        self,
        tensor_name: str,
        num_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Repack a real GGUF PTQ1_0 (143) / PTQ1_S (146) tensor directly from mmap into GPU bitmaps."""
        if not self._gh:
            raise RuntimeError("No GGUF file opened")
        tidx = int(self._gguf.gguf_find_tensor(self._gh, tensor_name.encode("utf-8")))
        if tidx < 0:
            raise KeyError(f"Tensor not found in GGUF: {tensor_name}")
        nm = ct.c_char_p()
        nd = ct.c_uint32()
        dims = (ct.c_uint64 * 4)()
        tt = ct.c_int32()
        off = ct.c_uint64()
        nb = ct.c_uint64()
        self._gguf.gguf_get_tensor_info(
            self._gh, tidx, ct.byref(nm), ct.byref(nd), dims, ct.byref(tt), ct.byref(off), ct.byref(nb)
        )
        cols = int(dims[0])
        total_rows = int(dims[1]) if nd.value >= 2 else 1
        rows = total_rows if num_rows is None else min(int(num_rows), total_rows)
        ptr = self._gguf.gguf_tensor_data_ptr(self._gh, tidx)
        if not ptr:
            raise RuntimeError(f"Null mmap pointer for {tensor_name}")

        pos_mask = np.empty((rows, cols // 32), dtype=np.uint32)
        neg_mask = np.empty((rows, cols // 32), dtype=np.uint32)
        scales = np.empty((rows, cols // 128), dtype=np.float16)
        rc = self._gguf.gguf_repack_ternary_bitmap(
            int(tt.value),
            ptr,
            rows,
            cols,
            pos_mask.ctypes.data_as(ct.POINTER(ct.c_uint32)),
            neg_mask.ctypes.data_as(ct.POINTER(ct.c_uint32)),
            scales.ctypes.data_as(ct.POINTER(ct.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"gguf_repack_ternary_bitmap failed for {tensor_name} (type={tt.value}): rc={rc}")
        return pos_mask, neg_mask, scales, rows, cols

    def linear(
        self,
        x: np.ndarray,
        pos_mask: np.ndarray,
        neg_mask: np.ndarray,
        scales_fp16: np.ndarray,
        *,
        signs: np.ndarray | None = None,
        fwht_block_size: int | None = None,
        use_nax_int8: bool | None = None,
    ) -> tuple[np.ndarray, float]:
        """Run Metal 4 FWHT + 2-bit zero-multiply ternary GEMV (or INT8 NAX prefill for M >= 16)."""
        xf = np.ascontiguousarray(x, dtype=np.float32)
        squeeze = (xf.ndim == 1)
        if squeeze:
            xf = xf[None, :]
        pm = np.ascontiguousarray(pos_mask, dtype=np.uint32)
        nm = np.ascontiguousarray(neg_mask, dtype=np.uint32)
        sc = np.ascontiguousarray(scales_fp16, dtype=np.float16)
        sf = np.ascontiguousarray(signs, dtype=np.float32) if signs is not None else None

        M, K = int(xf.shape[0]), int(xf.shape[1])
        N = int(pm.shape[0])
        blk = int(self.fwht_block_size if fwht_block_size is None else fwht_block_size)
        nax = (M >= 16) if use_nax_int8 is None else bool(use_nax_int8)

        y = np.empty((M, N), dtype=np.float32)
        ms = ct.c_double(0.0)
        rc = self._icb.m4_run_ternary_fwht_gemv(
            xf.ctypes.data,
            sf.ctypes.data if sf is not None else None,
            pm.ctypes.data,
            nm.ctypes.data,
            sc.ctypes.data,
            y.ctypes.data,
            M,
            N,
            K,
            blk,
            1 if nax else 0,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"m4_run_ternary_fwht_gemv failed: rc={rc}")
        return (y[0] if squeeze else y), float(ms.value)

    def close(self) -> None:
        if getattr(self, "_gh", None):
            self._gguf.gguf_close(self._gh)
            self._gh = None

    def __del__(self) -> None:
        self.close()


# =============================================================================
# 4. Fused Mamba-2 SSD / GatedDeltaNet Metal 4 Chunked Recurrent Scan Runner
# =============================================================================
class SsmDeltaNetRunner:
    """Runs fused Mamba-2 SSD (`mode=1`) / GatedDeltaNet (`mode=0`) scans on Metal 4."""

    def __init__(self) -> None:
        self._icb = _get_icb_lib()

    def scan(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
        state: np.ndarray,
        *,
        mode: str = "deltanet",
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run chunked recurrent scan `[B, T, H, D_k/D_v]` in ONE Metal 4 dispatch."""
        qf = np.ascontiguousarray(q, dtype=np.float32)
        kf = np.ascontiguousarray(k, dtype=np.float32)
        vf = np.ascontiguousarray(v, dtype=np.float32)
        af = np.ascontiguousarray(alpha, dtype=np.float32)
        bf = np.ascontiguousarray(beta, dtype=np.float32)
        sf = np.ascontiguousarray(state, dtype=np.float32).copy()

        B, T, H, D_k = [int(d) for d in qf.shape]
        D_v = int(vf.shape[-1])
        out = np.empty((B, T, H, D_v), dtype=np.float32)
        mode_id = 0 if mode.lower() in ("deltanet", "gated_deltanet") else 1
        ms = ct.c_double(0.0)
        rc = self._icb.m4_run_ssm_deltanet_step(
            qf.ctypes.data,
            kf.ctypes.data,
            vf.ctypes.data,
            af.ctypes.data,
            bf.ctypes.data,
            sf.ctypes.data,
            out.ctypes.data,
            B,
            T,
            H,
            D_k,
            D_v,
            mode_id,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"m4_run_ssm_deltanet_step failed: rc={rc}")
        return out, sf, float(ms.value)
