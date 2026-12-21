"""Phase 4.2: Predictive 3-Tier (SLC <-> UMA <-> Gen5 NVMe) Out-of-Core MoE Streamer & SpecMD Prefetcher.

Provides:
  1. `NvmeExpertStreamer`:
       Python ctypes binding to `native/libnvme_streamer.dylib` backed by Apple's
       hardware Metal `MTLIOCommandQueue` (`loadBuffer:offset:size:sourceHandle:sourceHandleOffset:`),
       double-buffered `MTLBuffer` staging ring, LFU hot-expert UMA cache pool, and
       `0` macOS swap thrashing (`F_NOCACHE` + bounded UMA budget).
  2. `SpecMDPrefetcher`:
       Apple `SpecMD` (`arXiv:2602.03921`) 3-layer-ahead router lookahead projecting
       layer `l` residual hidden state onto layer `l + 3` router gates to enqueue
       async `MTLIOCommandQueue` DMA prefetches for cold tail experts 3 layers early.
  3. `MultiNodeSSDPartitionPlanner`:
       3-tier (`SLC <-> UMA <-> Gen5 NVMe`) partition & UMA residency planner for
       `>500 GB` frontier MoE checkpoints (e.g. `DeepSeek-V4.1-FP8` 510.3 GB,
       `Inkling-2-Small-MXFP8` 622.8 GB, `Inkling-2-Small-oQ4e` 341.5 GB) across
       asymmetric multi-Mac clusters.
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_NVME_DYLIB_PATH = _NATIVE_DIR / "libnvme_streamer.dylib"


def make_expert_key(layer_idx: int, expert_id: int) -> int:
    """Pack `(layer_idx, expert_id)` into a unique 64-bit cache key."""
    return ((int(layer_idx) & 0xFFFFFFFF) << 32) | (int(expert_id) & 0xFFFFFFFF)


class _NvmeStreamerStatsC(ctypes.Structure):
    _fields_ = [
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("bytes_streamed", ctypes.c_uint64),
        ("dma_ops", ctypes.c_uint64),
        ("inflight_ops", ctypes.c_uint64),
        ("cached_experts", ctypes.c_uint64),
        ("cached_bytes", ctypes.c_uint64),
        ("uma_budget_bytes", ctypes.c_uint64),
        ("staging_slots", ctypes.c_uint64),
        ("total_wait_us", ctypes.c_double),
        ("total_dma_us", ctypes.c_double),
        ("avg_bw_gbs", ctypes.c_double),
        ("metal_io_active", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


_CACHED_NVME_LIB: ctypes.CDLL | None = None


def _load_nvme_lib() -> ctypes.CDLL:
    global _CACHED_NVME_LIB
    if _CACHED_NVME_LIB is not None:
        return _CACHED_NVME_LIB
    if not _NVME_DYLIB_PATH.exists():
        raise FileNotFoundError(
            f"libnvme_streamer.dylib not found at {_NVME_DYLIB_PATH}. "
            "Compile native/nvme_expert_streamer.mm first."
        )
    lib = ctypes.CDLL(str(_NVME_DYLIB_PATH))

    lib.nvme_streamer_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
    lib.nvme_streamer_create.restype = ctypes.c_void_p

    lib.nvme_streamer_destroy.argtypes = [ctypes.c_void_p]
    lib.nvme_streamer_destroy.restype = None

    lib.nvme_streamer_register_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvme_streamer_register_file.restype = ctypes.c_int

    lib.nvme_streamer_prefetch_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_size_t,
    ]
    lib.nvme_streamer_prefetch_async.restype = ctypes.c_longlong

    lib.nvme_streamer_poll.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
    lib.nvme_streamer_poll.restype = ctypes.c_int

    lib.nvme_streamer_wait.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
    lib.nvme_streamer_wait.restype = ctypes.c_int

    lib.nvme_streamer_get_buffer_ptr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.nvme_streamer_get_buffer_ptr.restype = ctypes.c_void_p

    lib.nvme_streamer_get_mtl_buffer.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
    lib.nvme_streamer_get_mtl_buffer.restype = ctypes.c_void_p

    lib.nvme_streamer_release_ticket.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
    lib.nvme_streamer_release_ticket.restype = None

    lib.nvme_streamer_pin_expert.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    lib.nvme_streamer_pin_expert.restype = ctypes.c_int

    lib.nvme_streamer_is_cached.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nvme_streamer_is_cached.restype = ctypes.c_int

    lib.nvme_streamer_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmeStreamerStatsC)]
    lib.nvme_streamer_stats.restype = ctypes.c_int

    lib.nvme_streamer_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.nvme_streamer_stats_json.restype = ctypes.c_int

    lib.nvme_streamer_get_vm_swapouts.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    lib.nvme_streamer_get_vm_swapouts.restype = ctypes.c_int

    _CACHED_NVME_LIB = lib
    return lib


def get_vm_swapouts() -> int:
    """Query macOS Mach VM cumulative `swapouts` counter (`vm_stat`) via `host_statistics64`."""
    lib = _load_nvme_lib()
    val = ctypes.c_uint64(0)
    rc = int(lib.nvme_streamer_get_vm_swapouts(ctypes.byref(val)))
    if rc != 0:
        raise RuntimeError(f"nvme_streamer_get_vm_swapouts failed: rc={rc}")
    return int(val.value)


class NvmeExpertStreamer:
    """Hardware Metal `MTLIOCommandQueue` async NVMe-to-MTLBuffer expert streamer."""

    def __init__(
        self,
        uma_budget_bytes: int,
        staging_slot_bytes: int = 8 * 1024 * 1024,
        num_staging_slots: int = 4,
    ) -> None:
        self._lib = _load_nvme_lib()
        raw = self._lib.nvme_streamer_create(
            int(uma_budget_bytes),
            int(staging_slot_bytes),
            int(num_staging_slots),
        )
        if not raw:
            raise RuntimeError("Failed to initialize native Metal MTLIOCommandQueue NvmeExpertStreamer")
        self._handle = ctypes.c_void_p(raw)

    def register_file(self, file_path: str | Path) -> int:
        fid = int(
            self._lib.nvme_streamer_register_file(
                self._handle, str(file_path).encode("utf-8")
            )
        )
        if fid < 0:
            raise RuntimeError(f"nvme_streamer_register_file({file_path}) failed: rc={fid}")
        return fid

    def prefetch_key_async(
        self,
        expert_key: int,
        file_id: int,
        file_offset: int,
        n_bytes: int,
    ) -> int:
        ticket = int(
            self._lib.nvme_streamer_prefetch_async(
                self._handle,
                int(expert_key),
                int(file_id),
                int(file_offset),
                int(n_bytes),
            )
        )
        if ticket <= 0:
            raise RuntimeError(
                f"nvme_streamer_prefetch_async(key={expert_key}, off={file_offset}, bytes={n_bytes}) failed: rc={ticket}"
            )
        return ticket

    def prefetch_async(
        self,
        layer_idx: int,
        expert_id: int,
        file_id: int,
        file_offset: int,
        n_bytes: int,
    ) -> int:
        return self.prefetch_key_async(
            make_expert_key(layer_idx, expert_id), file_id, file_offset, n_bytes
        )

    def poll(self, ticket: int) -> bool:
        rc = int(self._lib.nvme_streamer_poll(self._handle, int(ticket)))
        if rc < 0:
            raise RuntimeError(f"nvme_streamer_poll({ticket}) failed: rc={rc}")
        return rc == 1

    def wait(self, ticket: int) -> None:
        rc = int(self._lib.nvme_streamer_wait(self._handle, int(ticket)))
        if rc != 0:
            raise RuntimeError(f"nvme_streamer_wait({ticket}) failed: rc={rc}")

    def get_buffer_ptr(self, ticket: int) -> tuple[int, int]:
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.nvme_streamer_get_buffer_ptr(
            self._handle, int(ticket), ctypes.byref(out_len)
        )
        if not ptr:
            raise RuntimeError(f"nvme_streamer_get_buffer_ptr({ticket}) returned NULL")
        return int(ptr), int(out_len.value)

    def get_mtl_buffer(self, ticket: int) -> int:
        ptr = self._lib.nvme_streamer_get_mtl_buffer(self._handle, int(ticket))
        if not ptr:
            raise RuntimeError(f"nvme_streamer_get_mtl_buffer({ticket}) returned NULL")
        return int(ptr)

    def read_bytes(self, ticket: int) -> bytes:
        ptr, n_bytes = self.get_buffer_ptr(ticket)
        return ctypes.string_at(ptr, n_bytes)

    def release_ticket(self, ticket: int) -> None:
        self._lib.nvme_streamer_release_ticket(self._handle, int(ticket))

    def pin_expert(self, layer_idx: int, expert_id: int, pin: bool = True) -> None:
        rc = int(
            self._lib.nvme_streamer_pin_expert(
                self._handle, make_expert_key(layer_idx, expert_id), 1 if pin else 0
            )
        )
        if rc != 0:
            raise RuntimeError(f"nvme_streamer_pin_expert failed: rc={rc}")

    def is_cached_key(self, expert_key: int) -> bool:
        return int(self._lib.nvme_streamer_is_cached(self._handle, int(expert_key))) == 1

    def is_cached(self, layer_idx: int, expert_id: int) -> bool:
        return self.is_cached_key(make_expert_key(layer_idx, expert_id))

    def stats(self) -> dict[str, Any]:
        buf = ctypes.create_string_buffer(2048)
        rc = int(self._lib.nvme_streamer_stats_json(self._handle, buf, len(buf)))
        if rc < 0:
            raise RuntimeError("nvme_streamer_stats_json failed")
        return json.loads(buf.value.decode("utf-8"))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.nvme_streamer_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> "NvmeExpertStreamer":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# =============================================================================
# Apple SpecMD (arXiv:2602.03921) 3-Layer-Ahead Router Lookahead Prefetcher
# =============================================================================

@dataclass(frozen=True)
class ExpertBlobLocation:
    layer_idx: int
    expert_id: int
    file_id: int
    file_offset: int
    n_bytes: int


@dataclass
class AcquiredExpert:
    layer_idx: int
    expert_id: int
    ticket: int
    ptr: int
    n_bytes: int
    source: str  # "uma_cache" | "specmd_prefetch" | "demand_nvme"


class SpecMDPrefetcher:
    """3-layer-ahead router lookahead (`SpecMD`, arXiv:2602.03921) driving `MTLIOCommandQueue`.

    At layer `l`, projects residual hidden state `h_l` onto layer `l + lookahead`
    router gates (with optional online ridge-calibrated residual drift matrix) to
    predict cold tail experts 3 layers ahead and enqueue async `MTLIOCommandQueue`
    DMA transfers into `NvmeExpertStreamer` so cold experts land in UMA `MTLBuffer`
    slots before layer `l + 3` executes.
    """

    def __init__(
        self,
        streamer: NvmeExpertStreamer,
        router_weights: dict[int, np.ndarray],
        expert_catalog: dict[tuple[int, int], ExpertBlobLocation],
        *,
        router_biases: dict[int, np.ndarray] | None = None,
        lookahead_layers: int = 3,
        top_k_active: int = 8,
        top_k_prefetch: int = 10,
    ) -> None:
        self.streamer = streamer
        self.router_weights: dict[int, np.ndarray] = {
            int(k): np.ascontiguousarray(v, dtype=np.float32)
            for k, v in router_weights.items()
        }
        self.router_biases: dict[int, np.ndarray] = {
            int(k): np.ascontiguousarray(v, dtype=np.float32)
            for k, v in (router_biases or {}).items()
        }
        self.expert_catalog = dict(expert_catalog)
        self.lookahead_layers = max(1, int(lookahead_layers))
        self.top_k_active = max(1, int(top_k_active))
        self.top_k_prefetch = max(self.top_k_active, int(top_k_prefetch))

        # Optional learned residual drift matrices: (src_layer, dst_layer) -> [D, D]
        self._drift_proj: dict[tuple[int, int], np.ndarray] = {}
        # Active prefetched tickets indexed by (layer_idx, expert_id) -> ticket_id
        self._inflight_prefetches: dict[tuple[int, int], int] = {}

        # Telemetry counters
        self.total_expert_requests = 0
        self.uma_cache_hits = 0
        self.specmd_prefetch_hits = 0
        self.demand_nvme_misses = 0
        self.prefetches_issued = 0
        self.prefetches_unused = 0

    def calibrate_drift(
        self,
        src_layer: int,
        dst_layer: int,
        h_src: np.ndarray,
        h_dst: np.ndarray,
        ridge: float = 1e-1,
    ) -> np.ndarray:
        """Fit a residual-centered ridge drift projection `W = I + dW` such that `h_src @ W ~= h_dst`.

        Shrinking `dW -> 0` (so `W -> I` in unobserved subspaces) guarantees drift calibration
        never degrades below direct residual projection even with few calibration samples.
        """
        x = np.asarray(h_src, dtype=np.float32)
        y = np.asarray(h_dst, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if y.ndim == 1:
            y = y[None, :]
        d = x.shape[1]
        eye = np.eye(d, dtype=np.float32)
        delta_y = y - x
        xtx = x.T @ x + float(ridge) * eye
        dw = np.linalg.solve(xtx, x.T @ delta_y).astype(np.float32)
        w = (eye + dw).astype(np.float32)
        self._drift_proj[(int(src_layer), int(dst_layer))] = w
        return w

    def predict_for_layer(
        self,
        dst_layer: int,
        hidden_state: np.ndarray,
        *,
        src_layer: int | None = None,
        top_k: int | None = None,
    ) -> list[int]:
        """Project `hidden_state` onto `dst_layer` router gates and return top-k predicted experts."""
        dst = int(dst_layer)
        if dst not in self.router_weights:
            return []

        h = np.asarray(hidden_state, dtype=np.float32)
        if h.ndim == 1:
            h = h[None, :]
        elif h.ndim > 2:
            h = h.reshape(-1, h.shape[-1])

        drift = self._drift_proj.get((int(src_layer), dst)) if src_layer is not None else None
        h_proj = (h @ drift) if drift is not None else h

        w_gate = self.router_weights[dst]  # [num_experts, D]
        logits = h_proj @ w_gate.T  # [B, num_experts]
        if dst in self.router_biases:
            logits = logits + self.router_biases[dst][None, :]

        scores = np.max(logits, axis=0)
        k = min(int(top_k or self.top_k_prefetch), int(scores.shape[0]))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [int(i) for i in top_idx]

    def predict_experts(
        self,
        src_layer: int,
        hidden_state: np.ndarray,
        top_k: int | None = None,
    ) -> tuple[int, list[int]]:
        """Project `h_{src_layer}` onto layer `src_layer + lookahead` router gate logits."""
        dst_layer = int(src_layer) + self.lookahead_layers
        return dst_layer, self.predict_for_layer(
            dst_layer, hidden_state, src_layer=src_layer, top_k=top_k
        )

    def _enqueue_for_layer(self, dst_layer: int, predicted: Sequence[int]) -> list[int]:
        enqueued: list[int] = []
        for eid in predicted:
            key_pair = (int(dst_layer), int(eid))
            if key_pair in self._inflight_prefetches:
                continue
            if self.streamer.is_cached(dst_layer, eid):
                continue
            blob = self.expert_catalog.get(key_pair)
            if blob is None:
                continue
            ticket = self.streamer.prefetch_async(
                dst_layer, eid, blob.file_id, blob.file_offset, blob.n_bytes
            )
            self._inflight_prefetches[key_pair] = ticket
            self.prefetches_issued += 1
            enqueued.append(int(eid))
        return enqueued

    def prefetch_initial_layers(
        self,
        embed_hidden: np.ndarray,
        top_k: int | None = None,
    ) -> dict[int, list[int]]:
        """Prefetch initial layers `0 .. lookahead_layers-1` directly from the token embedding."""
        out: dict[int, list[int]] = {}
        for dst in range(self.lookahead_layers):
            if dst in self.router_weights:
                preds = self.predict_for_layer(dst, embed_hidden, src_layer=0, top_k=top_k)
                out[dst] = self._enqueue_for_layer(dst, preds)
        return out

    def prefetch_ahead(
        self,
        src_layer: int,
        hidden_state: np.ndarray,
        top_k: int | None = None,
    ) -> list[int]:
        """Predict layer `l + lookahead` experts and enqueue async `MTLIOCommandQueue` DMAs for cold ones."""
        dst_layer, predicted = self.predict_experts(src_layer, hidden_state, top_k=top_k)
        return self._enqueue_for_layer(dst_layer, predicted)

    def acquire_layer_experts(
        self,
        layer_idx: int,
        actual_expert_ids: Sequence[int],
    ) -> dict[int, AcquiredExpert]:
        """Acquire all routed experts for `layer_idx`, harvesting SpecMD prefetches & LFU cache hits."""
        ly = int(layer_idx)
        actual_set = [int(e) for e in actual_expert_ids]
        acquired: dict[int, AcquiredExpert] = {}

        for eid in actual_set:
            self.total_expert_requests += 1
            key_pair = (ly, eid)
            blob = self.expert_catalog.get(key_pair)
            if blob is None:
                raise KeyError(f"Expert ({ly}, {eid}) missing from ExpertBlobLocation catalog")

            if key_pair in self._inflight_prefetches:
                ticket = self._inflight_prefetches.pop(key_pair)
                self.streamer.wait(ticket)
                ptr, n_bytes = self.streamer.get_buffer_ptr(ticket)
                self.specmd_prefetch_hits += 1
                acquired[eid] = AcquiredExpert(
                    layer_idx=ly,
                    expert_id=eid,
                    ticket=ticket,
                    ptr=ptr,
                    n_bytes=n_bytes,
                    source="specmd_prefetch",
                )
            elif self.streamer.is_cached(ly, eid):
                ticket = self.streamer.prefetch_async(
                    ly, eid, blob.file_id, blob.file_offset, blob.n_bytes
                )
                ptr, n_bytes = self.streamer.get_buffer_ptr(ticket)
                self.uma_cache_hits += 1
                acquired[eid] = AcquiredExpert(
                    layer_idx=ly,
                    expert_id=eid,
                    ticket=ticket,
                    ptr=ptr,
                    n_bytes=n_bytes,
                    source="uma_cache",
                )
            else:
                ticket = self.streamer.prefetch_async(
                    ly, eid, blob.file_id, blob.file_offset, blob.n_bytes
                )
                self.streamer.wait(ticket)
                ptr, n_bytes = self.streamer.get_buffer_ptr(ticket)
                self.demand_nvme_misses += 1
                acquired[eid] = AcquiredExpert(
                    layer_idx=ly,
                    expert_id=eid,
                    ticket=ticket,
                    ptr=ptr,
                    n_bytes=n_bytes,
                    source="demand_nvme",
                )

        # Release any unused prefetches targeted at this layer (now past).
        stale_keys = [k for k in self._inflight_prefetches if k[0] == ly]
        for sk in stale_keys:
            ticket = self._inflight_prefetches.pop(sk)
            self.streamer.wait(ticket)
            self.streamer.release_ticket(ticket)
            self.prefetches_unused += 1

        return acquired

    def release_acquired(self, acquired: dict[int, AcquiredExpert]) -> None:
        for item in acquired.values():
            self.streamer.release_ticket(item.ticket)

    def metrics(self) -> dict[str, Any]:
        tot = max(1, self.total_expert_requests)
        cold_tot = max(1, self.specmd_prefetch_hits + self.demand_nvme_misses)
        return {
            "total_expert_requests": self.total_expert_requests,
            "uma_cache_hits": self.uma_cache_hits,
            "specmd_prefetch_hits": self.specmd_prefetch_hits,
            "demand_nvme_misses": self.demand_nvme_misses,
            "prefetches_issued": self.prefetches_issued,
            "prefetches_unused": self.prefetches_unused,
            "uma_hit_rate": self.uma_cache_hits / tot,
            "cold_prefetch_recall": self.specmd_prefetch_hits / cold_tot,
            "effective_hit_rate": (self.uma_cache_hits + self.specmd_prefetch_hits) / tot,
            "streamer_stats": self.streamer.stats(),
        }


# =============================================================================
# Multi-Node >500 GB NVMe SSD Partition Planner (3-Tier SLC <-> UMA <-> NVMe)
# =============================================================================

@dataclass(frozen=True)
class CheckpointProfile:
    name: str
    total_size_gb: float
    num_layers: int
    num_experts: int
    top_k: int
    non_expert_gib: float
    zipf_alpha: float = 1.18


FRONTIER_CHECKPOINT_PROFILES: dict[str, CheckpointProfile] = {
    "DeepSeek-V4.1-FP8": CheckpointProfile(
        name="DeepSeek-V4.1-FP8",
        total_size_gb=510.3,
        num_layers=61,
        num_experts=256,
        top_k=8,
        non_expert_gib=24.0,
        zipf_alpha=1.22,
    ),
    "Inkling-2-Small-MXFP8": CheckpointProfile(
        name="Inkling-2-Small-MXFP8",
        total_size_gb=622.8,
        num_layers=48,
        num_experts=128,
        top_k=8,
        non_expert_gib=18.5,
        zipf_alpha=1.18,
    ),
    "Inkling-2-Small-oQ4e": CheckpointProfile(
        name="Inkling-2-Small-oQ4e",
        total_size_gb=341.5,
        num_layers=48,
        num_experts=128,
        top_k=8,
        non_expert_gib=14.0,
        zipf_alpha=1.18,
    ),
}


@dataclass
class NodeSSDPartition:
    rank: int
    node_id: str
    uma_gib: float
    uma_budget_gib: float
    nvme_read_gbs: float
    expert_start: int
    expert_end: int
    num_local_experts: int
    ssd_footprint_gb: float
    resident_hot_experts_per_layer: int
    cold_experts_per_layer: int


@dataclass
class MultiNodeStreamingPlan:
    model_name: str
    total_size_gb: float
    cluster_uma_gib: float
    cluster_uma_budget_gib: float
    uma_budget_fraction: float
    aggregate_nvme_read_gbs: float
    expert_blob_mb: float
    resident_expert_fraction: float
    estimated_lfu_hit_rate: float
    estimated_cold_mb_per_layer_step: float
    estimated_nvme_dma_ms_per_layer: float
    estimated_3layer_compute_window_ms: float
    dma_fully_hidden_by_specmd: bool
    partitions: list[NodeSSDPartition] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "partitions"},
            "partitions": [asdict(p) for p in self.partitions],
        }


def _zipf_top_mass(n: int, k: int, alpha: float) -> float:
    """Fraction of routing probability mass captured by the top `k` of `n` Zipf(alpha) experts."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return 1.0
    ranks = np.arange(1, n + 1, dtype=np.float64)
    w = np.power(ranks, -float(alpha))
    return float(np.sum(w[:k]) / np.sum(w))


class MultiNodeSSDPartitionPlanner:
    """Partitions >500 GB MoE checkpoints across N Macs' internal Gen5 NVMe SSDs + 82% UMA pool."""

    def __init__(
        self,
        uma_budget_fraction: float = 0.82,
        lookahead_layers: int = 3,
    ) -> None:
        self.uma_budget_fraction = float(uma_budget_fraction)
        self.lookahead_layers = max(1, int(lookahead_layers))

    def plan(
        self,
        profile: str | CheckpointProfile,
        nodes: Sequence[dict[str, Any]],
        *,
        compute_ms_per_layer: float = 1.2,
    ) -> MultiNodeStreamingPlan:
        """Compute static NVMe partition + 82% UMA hot-expert cache + SpecMD overlap budget."""
        prof = (
            FRONTIER_CHECKPOINT_PROFILES[profile]
            if isinstance(profile, str)
            else profile
        )
        if not nodes:
            raise ValueError("nodes must be non-empty")

        n_nodes = len(nodes)
        uma_list = [float(nd["uma_gib"]) for nd in nodes]
        nvme_list = [float(nd.get("nvme_read_gbs", 12.5)) for nd in nodes]
        ids = [str(nd.get("node_id", f"node-{i}")) for i, nd in enumerate(nodes)]

        cluster_uma_gib = sum(uma_list)
        cluster_budget_gib = cluster_uma_gib * self.uma_budget_fraction
        agg_nvme_gbs = sum(nvme_list)

        total_gib = prof.total_size_gb * (1e9 / float(1024 ** 3))
        expert_total_gib = max(1.0, total_gib - prof.non_expert_gib)
        total_expert_blobs = prof.num_layers * prof.num_experts
        expert_blob_gib = expert_total_gib / float(total_expert_blobs)
        expert_blob_mb = expert_blob_gib * 1024.0

        # Partition experts across cluster SSDs proportional to usable UMA + NVMe BW.
        score_w = [
            0.65 * (u / cluster_uma_gib) + 0.35 * (nv / agg_nvme_gbs)
            for u, nv in zip(uma_list, nvme_list)
        ]
        raw_e = [prof.num_experts * w for w in score_w]
        counts = [max(1, int(x)) for x in raw_e]
        while sum(counts) > prof.num_experts:
            idx = max(range(n_nodes), key=lambda i: counts[i])
            counts[idx] -= 1
        rem = prof.num_experts - sum(counts)
        if rem > 0:
            order = sorted(range(n_nodes), key=lambda i: -(raw_e[i] - counts[i]))
            for k in range(rem):
                counts[order[k]] += 1

        # Compute per-node UMA hot-expert residency within 82% UMA budget.
        partitions: list[NodeSSDPartition] = []
        non_expert_per_node = prof.non_expert_gib / float(n_nodes)
        cur = 0
        total_hot_experts = 0
        for r in range(n_nodes):
            cnt = counts[r]
            node_budget_gib = uma_list[r] * self.uma_budget_fraction
            avail_for_experts_gib = max(0.0, node_budget_gib - non_expert_per_node)
            hot_per_layer = min(
                cnt,
                int(avail_for_experts_gib // (prof.num_layers * expert_blob_gib)),
            )
            total_hot_experts += hot_per_layer
            ssd_gb = prof.total_size_gb * (cnt / float(prof.num_experts))
            partitions.append(
                NodeSSDPartition(
                    rank=r,
                    node_id=ids[r],
                    uma_gib=uma_list[r],
                    uma_budget_gib=round(node_budget_gib, 2),
                    nvme_read_gbs=nvme_list[r],
                    expert_start=cur,
                    expert_end=cur + cnt,
                    num_local_experts=cnt,
                    ssd_footprint_gb=round(ssd_gb, 2),
                    resident_hot_experts_per_layer=hot_per_layer,
                    cold_experts_per_layer=cnt - hot_per_layer,
                )
            )
            cur += cnt

        resident_frac = min(1.0, total_hot_experts / float(prof.num_experts))
        lfu_hit_rate = _zipf_top_mass(prof.num_experts, total_hot_experts, prof.zipf_alpha)
        expected_cold_per_layer = prof.top_k * (1.0 - lfu_hit_rate)
        cold_mb_per_layer = expected_cold_per_layer * expert_blob_mb
        # Parallel aggregate NVMe read across all nodes (85% sustained efficiency).
        eff_nvme_mb_per_ms = (agg_nvme_gbs * 0.85)  # GB/s == MB/ms
        nvme_dma_ms = cold_mb_per_layer / max(0.1, eff_nvme_mb_per_ms)
        lookahead_window_ms = float(self.lookahead_layers) * float(compute_ms_per_layer)

        return MultiNodeStreamingPlan(
            model_name=prof.name,
            total_size_gb=prof.total_size_gb,
            cluster_uma_gib=round(cluster_uma_gib, 2),
            cluster_uma_budget_gib=round(cluster_budget_gib, 2),
            uma_budget_fraction=self.uma_budget_fraction,
            aggregate_nvme_read_gbs=round(agg_nvme_gbs, 2),
            expert_blob_mb=round(expert_blob_mb, 3),
            resident_expert_fraction=round(resident_frac, 4),
            estimated_lfu_hit_rate=round(lfu_hit_rate, 4),
            estimated_cold_mb_per_layer_step=round(cold_mb_per_layer, 3),
            estimated_nvme_dma_ms_per_layer=round(nvme_dma_ms, 3),
            estimated_3layer_compute_window_ms=round(lookahead_window_ms, 3),
            dma_fully_hidden_by_specmd=(nvme_dma_ms <= lookahead_window_ms),
            partitions=partitions,
        )
