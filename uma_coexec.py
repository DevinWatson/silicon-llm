"""Pillar 4: Heterogeneous CPU + Metal GPU Unified-Memory Co-Execution.

Combines two Apple Silicon UMA optimizations:
  1. C++20 `StateCell128` O(1) Multi-Order Engram Memory (`libuma_engram.dylib`) running
     asynchronously on ARMv9 CPU cores *concurrently* with Metal GPU forward passes!
  2. Block-Sparse Contextual SwiGLU FFN (`BlockSparseMLP`): divides the 8,960-wide FFN into
     28 blocks of 320 channels, uses a tiny low-rank router / gate-norm screen to execute
     `up_proj` + `down_proj` only on the top-K active SwiGLU blocks per token!
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes as c
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np

LIB_PATH = Path(__file__).resolve().parent / "native" / "libuma_engram.dylib"
_lib = None


def _get_lib():
    global _lib
    if _lib is None:
        lib = c.CDLL(str(LIB_PATH))
        lib.engram_create.argtypes = [c.c_uint32]
        lib.engram_create.restype = c.c_void_p
        lib.engram_destroy.argtypes = [c.c_void_p]
        lib.engram_destroy.restype = None
        lib.engram_ingest.argtypes = [c.c_void_p, c.POINTER(c.c_int32), c.c_int]
        lib.engram_ingest.restype = None
        lib.engram_query.argtypes = [
            c.c_void_p,
            c.POINTER(c.c_int32),
            c.c_int,
            c.POINTER(c.c_int32),
            c.POINTER(c.c_float),
        ]
        lib.engram_query.restype = c.c_int
        lib.engram_bytes.argtypes = [c.c_void_p]
        lib.engram_bytes.restype = c.c_int
        lib.engram_occupied.argtypes = [c.c_void_p]
        lib.engram_occupied.restype = c.c_int

        lib.drafter_create.argtypes = [c.c_void_p]
        lib.drafter_create.restype = c.c_void_p
        lib.drafter_destroy.argtypes = [c.c_void_p]
        lib.drafter_destroy.restype = None
        lib.drafter_reset_session.argtypes = [c.c_void_p]
        lib.drafter_reset_session.restype = None
        lib.drafter_append_tokens.argtypes = [c.c_void_p, c.POINTER(c.c_int32), c.c_int]
        lib.drafter_append_tokens.restype = None
        lib.drafter_build_tree.argtypes = [
            c.c_void_p,
            c.c_int32,
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_float,
            c.c_float,
            c.POINTER(c.c_int32),
            c.POINTER(c.c_int32),
            c.POINTER(c.c_int32),
        ]
        lib.drafter_build_tree.restype = c.c_int
        lib.drafter_build_batch_chains.argtypes = [
            c.POINTER(c.c_void_p),
            c.POINTER(c.c_int32),
            c.c_int,
            c.c_int,
            c.POINTER(c.c_int32),
        ]
        lib.drafter_build_batch_chains.restype = None
        _lib = lib
    return _lib


class AsyncCPUStateCellEngram:
    """Zero-copy C++20 StateCell128 Engram bank queried on ARMv9 CPU concurrently with Metal GPU."""

    def __init__(self, pow2_slots: int = 65536, alpha_boost: float = 1.35):
        self._lib = _get_lib()
        self._ptr = self._lib.engram_create(int(pow2_slots))
        self.alpha_boost = alpha_boost
        self._pool = ThreadPoolExecutor(max_workers=1)

    def __del__(self):
        pool = getattr(self, "_pool", None)
        if pool:
            pool.shutdown(wait=False)
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.engram_destroy(ptr)
            self._ptr = None

    def ingest_tokens(self, token_ids: list[int] | np.ndarray) -> None:
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        self._lib.engram_ingest(self._ptr, arr.ctypes.data_as(c.POINTER(c.c_int32)), len(arr))

    def query_sync(self, prefix_tokens: list[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(prefix_tokens[-4:], dtype=np.int32)
        ids = np.zeros(8, dtype=np.int32)
        probs = np.zeros(8, dtype=np.float32)
        n = self._lib.engram_query(
            self._ptr,
            arr.ctypes.data_as(c.POINTER(c.c_int32)),
            len(arr),
            ids.ctypes.data_as(c.POINTER(c.c_int32)),
            probs.ctypes.data_as(c.POINTER(c.c_float)),
        )
        return ids[:n], probs[:n]

    def submit_async(self, prefix_tokens: list[int] | np.ndarray) -> Future:
        """Launch O(1) StateCell128 hash lookup on ARMv9 CPU while Metal GPU computes layers!"""
        return self._pool.submit(self.query_sync, prefix_tokens)

    def fuse_into_logits(self, logits_1d: mx.array, fut: Future) -> mx.array:
        """Collect async CPU result and blend sparse O(1) factual log-prior boost into final logits."""
        ids, probs = fut.result()
        if len(ids) == 0 or float(probs[0]) < 0.05:
            return logits_1d
        # Sparse scatter-add on top-8 hits only (no 151,936-element dense CPU->GPU upload!)
        idx_mx = mx.array(ids, dtype=mx.int32)
        boost_mx = mx.array(self.alpha_boost * np.log1p(probs * 6.0), dtype=logits_1d.dtype)
        return logits_1d.at[idx_mx].add(boost_mx)

    def stats(self) -> dict[str, int]:
        return {
            "table_bytes": int(self._lib.engram_bytes(self._ptr)),
            "occupied_cells": int(self._lib.engram_occupied(self._ptr)),
        }


_CORPUS_PRIOR_CACHE: dict[tuple[int, int, int], AsyncCPUStateCellEngram] = {}


def get_cached_corpus_engram(calibration_tokens: np.ndarray | None) -> AsyncCPUStateCellEngram | None:
    """Return an immutable read-only StateCell128 corpus prior table (never mutated by prompts/sessions!)."""
    if calibration_tokens is None or len(calibration_tokens) == 0:
        return None
    key = (int(len(calibration_tokens)), int(calibration_tokens[0]), int(calibration_tokens[-1]))
    eng = _CORPUS_PRIOR_CACHE.get(key)
    if eng is None:
        eng = AsyncCPUStateCellEngram(pow2_slots=262144)
        eng.ingest_tokens(calibration_tokens)
        _CORPUS_PRIOR_CACHE[key] = eng
    return eng


class TwoTierSessionTreeDrafter:
    """Zero-leakage Two-Tier Live-Session Suffix (14..2-gram) + StateCell128 Corpus Speculative Tree Drafter."""

    def __init__(self, corpus_prior: AsyncCPUStateCellEngram | None = None):
        self._lib = _get_lib()
        prior_ptr = corpus_prior._ptr if corpus_prior is not None else c.c_void_p(0)
        self._ptr = self._lib.drafter_create(prior_ptr)
        # Pre-allocate reusable output buffers so build_tree allocates zero NumPy arrays per decode sweep!
        self._tok_buf = np.empty(32, dtype=np.int32)
        self._par_buf = np.empty(32, dtype=np.int32)
        self._dep_buf = np.empty(32, dtype=np.int32)
        self._tok_ptr = self._tok_buf.ctypes.data_as(c.POINTER(c.c_int32))
        self._par_ptr = self._par_buf.ctypes.data_as(c.POINTER(c.c_int32))
        self._dep_ptr = self._dep_buf.ctypes.data_as(c.POINTER(c.c_int32))

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.drafter_destroy(ptr)
            self._ptr = None

    def reset_session(self) -> None:
        self._lib.drafter_reset_session(self._ptr)

    def append_tokens(self, token_ids: list[int] | np.ndarray) -> None:
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        if len(arr) > 0:
            self._lib.drafter_append_tokens(self._ptr, arr.ctypes.data_as(c.POINTER(c.c_int32)), len(arr))

    def append_single(self, tok: int) -> None:
        val = c.c_int32(int(tok))
        self._lib.drafter_append_tokens(self._ptr, c.byref(val), 1)

    def build_tree(
        self,
        root_tok: int,
        max_nodes: int = 8,
        max_depth: int = 6,
        max_branch: int = 4,
        min_cum_prob: float = 0.075,
        min_branch_prob: float | None = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Build primary-chain-first topological speculative candidate tree `(tokens, parents, depths)` in ~2 us."""
        bp = float(min_cum_prob if min_branch_prob is None else min_branch_prob)
        n = self._lib.drafter_build_tree(
            self._ptr,
            int(root_tok),
            int(max_nodes),
            int(max_depth),
            int(max_branch),
            float(min_cum_prob),
            bp,
            self._tok_ptr,
            self._par_ptr,
            self._dep_ptr,
        )
        return (
            self._tok_buf[:n].tolist(),
            self._par_buf[:n].tolist(),
            self._dep_buf[:n].tolist(),
        )


class BatchTwoTierDrafter:
    """Isolated per-user C++20 `SessionTreeDrafter[B]` drafting `[B, K]` multi-user chains in 1 native call."""

    def __init__(self, batch_size: int, corpus_prior: AsyncCPUStateCellEngram | None = None):
        self._lib = _get_lib()
        self.batch_size = int(batch_size)
        self.drafters = [TwoTierSessionTreeDrafter(corpus_prior) for _ in range(self.batch_size)]
        self._ptr_arr = (c.c_void_p * self.batch_size)(*(d._ptr for d in self.drafters))
        self._root_buf = np.empty(self.batch_size, dtype=np.int32)
        self._out_buf = np.empty((self.batch_size, 16), dtype=np.int32)

    def ingest_prompts(self, prompts_batch: list[list[int]]) -> None:
        assert len(prompts_batch) == self.batch_size
        for b, p in enumerate(prompts_batch):
            self.drafters[b].reset_session()
            self.drafters[b].append_tokens(p)

    def append_single_per_user(self, toks_b: list[int]) -> None:
        for b, t in enumerate(toks_b):
            self.drafters[b].append_single(int(t))

    def append_accepted_per_user(self, accepted_per_user: list[list[int]]) -> None:
        for b, seq in enumerate(accepted_per_user):
            if seq:
                self.drafters[b].append_tokens(seq)

    def build_batch_chains(self, root_toks: list[int], chain_len: int) -> np.ndarray:
        assert chain_len <= 16
        self._root_buf[:] = root_toks
        out_view = np.ascontiguousarray(self._out_buf[:, :chain_len])
        self._lib.drafter_build_batch_chains(
            self._ptr_arr,
            self._root_buf.ctypes.data_as(c.POINTER(c.c_int32)),
            self.batch_size,
            int(chain_len),
            out_view.ctypes.data_as(c.POINTER(c.c_int32)),
        )
        return out_view


class BlockSparseSwiGLUMLP(nn.Module):
    """Contextual Block-Sparse FFN: splits 8960 SwiGLU channels into B blocks and executes top-K active blocks.

    During single-token decode (B*L == 1), evaluating `gate_proj` or a lightweight block norm
    lets `up_proj` and `down_proj` skip inactive expert blocks—turning a dense MLP into a
    zero-training-cost fine-grained MoE!
    """

    def __init__(self, orig_mlp: nn.Module, n_blocks: int = 14, active_blocks: int = 8, bits: int = 4):
        super().__init__()
        self.n_blocks = n_blocks
        self.active_blocks = active_blocks
        self.bits = bits
        self.orig_mlp = orig_mlp

        # Dequantize if needed so we can slice clean contiguous expert blocks and re-quantize per-block!
        def _get_fp_weight(layer):
            if isinstance(layer, nn.QuantizedLinear):
                return mx.dequantize(
                    layer.weight, layer.scales, layer.biases, group_size=layer.group_size, bits=layer.bits
                )
            if hasattr(layer, "scales"):
                # HadamardQuantizedLinear fallback not used directly here
                raise TypeError("Apply BlockSparseSwiGLUMLP before Hadamard quantization or on clean blocks")
            return layer.weight

        w_gate = _get_fp_weight(orig_mlp.gate_proj)  # [8960, 1536]
        w_up = _get_fp_weight(orig_mlp.up_proj)      # [8960, 1536]
        w_down = _get_fp_weight(orig_mlp.down_proj)  # [1536, 8960]

        inter_dim, hidden_dim = w_gate.shape
        assert inter_dim % n_blocks == 0
        self.block_dim = inter_dim // n_blocks  # 8960 // 14 = 640 (exact multiple of 64!)

        # Build a tiny rank-free block-importance router from L2-normalized block centroid directions
        # Router score [n_blocks, 1536] estimates which blocks have highest |gate_proj(x)| energy!
        router_w = []
        self.up_blocks = []
        self.down_t_blocks = []
        self.gate_blocks = []

        for b in range(n_blocks):
            s = b * self.block_dim
            e = s + self.block_dim
            wg_b = w_gate[s:e]
            wu_b = w_up[s:e]
            wd_b = w_down[:, s:e]  # [1536, block_dim]

            # First singular vector / mean absolute row energy proxy for fast routing
            r_vec = mx.mean(mx.abs(wg_b.astype(mx.float32)), axis=0)
            r_vec = (r_vec / mx.sqrt(mx.sum(r_vec * r_vec) + 1e-8)).astype(w_gate.dtype)
            router_w.append(r_vec)

            # Quantize stacked experts cleanly at 4-bit for mx.gather_qmm!
            self.gate_blocks.append(wg_b)
            self.up_blocks.append(wu_b)
            self.down_t_blocks.append(wd_b)

        # Stack into 3D expert tensors [n_blocks, out_dim, in_dim] and quantize for hardware `mx.gather_qmm`!
        g_stack = mx.stack(self.gate_blocks, axis=0)      # [E, 640, 1536]
        u_stack = mx.stack(self.up_blocks, axis=0)        # [E, 640, 1536]
        d_stack = mx.stack(self.down_t_blocks, axis=0)    # [E, 1536, 640]

        self.gq_w, self.gq_s, self.gq_b = mx.quantize(g_stack, group_size=64, bits=bits)
        self.uq_w, self.uq_s, self.uq_b = mx.quantize(u_stack, group_size=64, bits=bits)
        self.dq_w, self.dq_s, self.dq_b = mx.quantize(d_stack, group_size=64, bits=bits)

        # Calibrate router via linear regression on synthetic Gaussian hidden probes to predict exact block SwiGLU norms!
        probes = mx.random.normal((512, hidden_dim)).astype(w_gate.dtype)
        full_act = nn.silu(probes @ w_gate.T) * (probes @ w_up.T)  # [512, 8960]
        block_norms = mx.sqrt(
            mx.mean(
                mx.square(full_act.astype(mx.float32).reshape(512, n_blocks, self.block_dim)),
                axis=-1,
            ) + 1e-8
        )  # [512, n_blocks]
        # Least-squares linear router |x| -> block_norms
        abs_p = mx.abs(probes.astype(mx.float32))
        xtx = abs_p.T @ abs_p + 25.0 * mx.eye(hidden_dim)
        w_ls = mx.linalg.solve(xtx, abs_p.T @ block_norms, stream=mx.cpu)  # [1536, n_blocks]
        self.router = mx.array(w_ls.T).astype(w_gate.dtype)  # [n_blocks, 1536]

        del self.gate_blocks, self.up_blocks, self.down_t_blocks, self.orig_mlp
        mx.eval(
            self.gq_w, self.gq_s, self.gq_b,
            self.uq_w, self.uq_s, self.uq_b,
            self.dq_w, self.dq_s, self.dq_b,
            self.router,
        )

    def __call__(self, x: mx.array) -> mx.array:
        # Score blocks and select top-K active blocks per token using Metal `mx.gather_qmm`!
        scores = mx.abs(x) @ self.router.T  # [B, L, E]
        top_idx = mx.argpartition(-scores, kth=self.active_blocks - 1, axis=-1)[..., : self.active_blocks]

        # x_exp: [B, L, 1, 1, D] for mx.gather_qmm
        x_exp = x[..., None, None, :]
        g = mx.gather_qmm(
            x_exp, self.gq_w, self.gq_s, self.gq_b, rhs_indices=top_idx, transpose=True, group_size=64, bits=self.bits
        )  # [B, L, K, 1, 640]
        u = mx.gather_qmm(
            x_exp, self.uq_w, self.uq_s, self.uq_b, rhs_indices=top_idx, transpose=True, group_size=64, bits=self.bits
        )  # [B, L, K, 1, 640]
        act = nn.silu(g) * u
        out_k = mx.gather_qmm(
            act, self.dq_w, self.dq_s, self.dq_b, rhs_indices=top_idx, transpose=True, group_size=64, bits=self.bits
        )  # [B, L, K, 1, 1536]
        return mx.sum(out_k.squeeze(-2), axis=-2)
