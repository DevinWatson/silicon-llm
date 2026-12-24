"""Phase 4.1: Fluid N-Node Thunderbolt 5 RDMA Auto-Discovery, Topology Solver & Global PolarQuant KV Directory.

Provides:
  1. `probe_local_rdma_ports()`:
       Dynamic `ibv_query_port` / `ibv_query_gid` probe through `native/libsilicon_rdma.dylib`
       with zero hardcoded port names.
  2. `SiliconMeshGroup`:
       Python ctypes wrapper around the generalized N-node RDMA mesh and one-sided
       `IBV_WR_RDMA_WRITE` ring-buffer C ABI (`silicon_rdma_init_mesh`,
       `silicon_rdma_mesh_all_sum_raw`, `silicon_rdma_register_ring_mr`,
       `silicon_rdma_get_mr_rkey`, `silicon_rdma_put_async`, `silicon_rdma_put_wait`,
       `silicon_rdma_mesh_reduce_local`).
  3. `ClusterMeshDiscovery`:
       Sub-2-second Bonjour / mDNS (`_siliconllm._tcp` via macOS `dns-sd`) +
       `silicon_rdma_probe_local_ports()` + local `sysctl`/`ioreg` hardware capability
       discovery, plus deterministic offline/explicit-SSH hostfile ingestion and
       minimum-latency collective & asymmetric sharding schedule solver.
  4. `ClusterPolarKVDirectory`:
       Cluster-wide radix prefix hash directory for `PolarQuant` (`3.765x`) compressed
       KV cache slabs, deciding between local hit, one-sided RDMA pull (~15 ms for 4K
       tokens over 80 Gbps TB5), and local prefill.
"""
from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import time
from typing import Any, Sequence

import numpy as np

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_RDMA_DYLIB_PATH = _NATIVE_DIR / "libsilicon_rdma.dylib"

DTYPE_FLOAT32 = 0
DTYPE_BFLOAT16 = 1
DTYPE_FLOAT16 = 2
DTYPE_INT32 = 3

MDNS_SERVICE_TYPE = "_siliconllm._tcp"
POLARQUANT_DEFAULT_COMPRESSION = 3.765


# =============================================================================
# Native `libsilicon_rdma.dylib` Phase 4.1 C ABI Bindings
# =============================================================================

_CACHED_RDMA_LIB: ctypes.CDLL | None = None


def _load_rdma_lib() -> ctypes.CDLL:
    global _CACHED_RDMA_LIB
    if _CACHED_RDMA_LIB is not None:
        return _CACHED_RDMA_LIB
    if not _RDMA_DYLIB_PATH.exists():
        raise FileNotFoundError(
            f"libsilicon_rdma.dylib not found at {_RDMA_DYLIB_PATH}. Recompile native/silicon_rdma.cpp."
        )
    lib = ctypes.CDLL(str(_RDMA_DYLIB_PATH))

    lib.silicon_rdma_probe_local_ports.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.silicon_rdma_probe_local_ports.restype = ctypes.c_int

    lib.silicon_rdma_init_mesh.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.silicon_rdma_init_mesh.restype = ctypes.c_void_p

    lib.silicon_rdma_rank.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_rank.restype = ctypes.c_int

    lib.silicon_rdma_size.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_size.restype = ctypes.c_int

    lib.silicon_rdma_num_rails.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_num_rails.restype = ctypes.c_int

    lib.silicon_rdma_free_group.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_free_group.restype = None

    lib.silicon_rdma_barrier.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_barrier.restype = None

    lib.silicon_rdma_mesh_all_sum_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.silicon_rdma_mesh_all_sum_raw.restype = ctypes.c_int

    lib.silicon_rdma_register_ring_mr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.silicon_rdma_register_ring_mr.restype = ctypes.c_int

    lib.silicon_rdma_get_mr_rkey.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.silicon_rdma_get_mr_rkey.restype = ctypes.c_uint32

    lib.silicon_rdma_put_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_size_t,
    ]
    lib.silicon_rdma_put_async.restype = ctypes.c_longlong

    lib.silicon_rdma_put_wait.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
    lib.silicon_rdma_put_wait.restype = ctypes.c_int

    lib.silicon_rdma_mesh_reduce_local.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.silicon_rdma_mesh_reduce_local.restype = ctypes.c_int

    _CACHED_RDMA_LIB = lib
    return lib


def probe_local_rdma_ports() -> dict[str, Any]:
    """Query all local Thunderbolt 5 RDMA ports dynamically via `ibv_query_port`."""
    lib = _load_rdma_lib()
    buf_len = 16384
    buf = ctypes.create_string_buffer(buf_len)
    needed = int(lib.silicon_rdma_probe_local_ports(buf, buf_len))
    if needed < 0:
        return {
            "librdma_available": False,
            "port_count": 0,
            "active_count": 0,
            "aggregate_gbps": 0.0,
            "ports": [],
        }
    if needed >= buf_len:
        buf = ctypes.create_string_buffer(needed + 16)
        needed = int(lib.silicon_rdma_probe_local_ports(buf, len(buf)))
        if needed < 0:
            raise RuntimeError("silicon_rdma_probe_local_ports failed after buffer growth")
    return json.loads(buf.value.decode("utf-8"))


def mesh_reduce_local(
    inputs: Sequence[Any],
    output: Any,
    dtype_code: int = DTYPE_BFLOAT16,
    hierarchical: bool = True,
) -> None:
    """Run local N-node hierarchical or ring reduction through native NEON kernels."""
    lib = _load_rdma_lib()
    w = len(inputs)
    if w < 1:
        raise ValueError("inputs must be non-empty")
    ptr_arr = (ctypes.c_void_p * w)(*[ctypes.c_void_p(int(x.ctypes.data)) for x in inputs])
    n_elems = int(output.size)
    rc = int(
        lib.silicon_rdma_mesh_reduce_local(
            ptr_arr,
            ctypes.c_void_p(int(output.ctypes.data)),
            w,
            n_elems,
            int(dtype_code),
            1 if hierarchical else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"silicon_rdma_mesh_reduce_local failed with rc={rc}")


class SiliconMeshGroup:
    """Python wrapper around an N-node `SiliconMeshGroupImpl` + one-sided RDMA_WRITE ring."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        mesh_config: dict[str, Any] | str,
        strict: bool = True,
    ) -> None:
        self._lib = _load_rdma_lib()
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._staging_out: dict[tuple[int, int], np.ndarray] = {}
        self._zero_i32_cache: dict[int, np.ndarray] = {}
        self._onesided_ring_raw: np.ndarray | None = None
        self._onesided_ring_addr: int = 0
        self._onesided_slot_bytes: int = 0
        self._peer_ring_addrs: dict[int, int] = {}
        self._peer_ring_rkeys: dict[int, int] = {}
        self._onesided_seq: int = 0
        self._onesided_hw_verified: bool = bool(
            isinstance(mesh_config, dict) and mesh_config.get("loopback", False)
        ) or (os.environ.get("SILICON_RDMA_FORCE_ONESIDED", "0") == "1")
        self.overlapped_collectives_count: int = 0
        self.onesided_rdma_writes_count: int = 0
        payload = mesh_config if isinstance(mesh_config, str) else json.dumps(mesh_config)
        raw = self._lib.silicon_rdma_init_mesh(
            self._rank,
            self._world_size,
            payload.encode("utf-8"),
            1 if strict else 0,
        )
        if not raw:
            if strict:
                raise RuntimeError("Failed to initialize SiliconMeshGroup")
            self._handle = ctypes.c_void_p(0)
        else:
            self._handle = ctypes.c_void_p(raw)
        # Pre-allocate pinned staging buffers for common [1, 1, D] decode and
        # [1, M, D] (M=2,4,6,8) speculative verification hidden shapes (BF16/FP16)
        # plus small int32 speculative candidate broadcasts (including adaptive_k packets).
        for d in (2048, 4096, 8192):
            self._staging_out[(d, DTYPE_BFLOAT16)] = np.empty(d, dtype=np.uint16)
            self._staging_out[(d, DTYPE_FLOAT16)] = np.empty(d, dtype=np.float16)
        for m in (2, 4, 6, 8):
            for d in (4096, 8192):
                self._staging_out[(m * d, DTYPE_BFLOAT16)] = np.empty(m * d, dtype=np.uint16)
                self._staging_out[(m * d, DTYPE_FLOAT16)] = np.empty(m * d, dtype=np.float16)
        for k in (1, 5, 6, 7, 8, 9, 11, 16):
            self._staging_out[(k, DTYPE_INT32)] = np.empty(k, dtype=np.int32)
            self._zero_i32_cache[k] = np.zeros(k, dtype=np.int32)

    def _get_staging_buf(self, n_elems: int, dtype_code: int, np_dtype: Any) -> np.ndarray:
        key = (n_elems, dtype_code)
        buf = self._staging_out.get(key)
        if buf is None:
            if len(self._staging_out) >= 64:
                self._staging_out.clear()
            buf = np.empty(n_elems, dtype=np_dtype)
            self._staging_out[key] = buf
        return buf

    def _get_zero_i32_buf(self, n_elems: int) -> np.ndarray:
        buf = self._zero_i32_cache.get(n_elems)
        if buf is None:
            if len(self._zero_i32_cache) >= 32:
                self._zero_i32_cache.clear()
            buf = np.zeros(n_elems, dtype=np.int32)
            self._zero_i32_cache[n_elems] = buf
        return buf

    @property
    def handle(self) -> ctypes.c_void_p:
        return self._handle

    def rank(self) -> int:
        return int(self._lib.silicon_rdma_rank(self._handle))

    def size(self) -> int:
        return int(self._lib.silicon_rdma_size(self._handle))

    def num_rails(self) -> int:
        return int(self._lib.silicon_rdma_num_rails(self._handle))

    def barrier(self) -> None:
        self._lib.silicon_rdma_barrier(self._handle)

    def all_sum_raw(
        self,
        in_ptr: int,
        out_ptr: int,
        n_elems: int,
        dtype_code: int = DTYPE_BFLOAT16,
    ) -> None:
        rc = int(
            self._lib.silicon_rdma_mesh_all_sum_raw(
                self._handle,
                ctypes.c_void_p(int(in_ptr)),
                ctypes.c_void_p(int(out_ptr)),
                int(n_elems),
                int(dtype_code),
            )
        )
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_mesh_all_sum_raw failed: rc={rc}")

    def all_sum_mlx(self, x: Any) -> Any:
        """Zero-input-copy MLX all_sum over TB5 RDMA using pre-allocated staging buffers."""
        if not getattr(self, "_handle", None) or not self._handle.value or self._world_size <= 1:
            return x
        import mlx.core as mx

        dt = x.dtype
        if dt == mx.bfloat16:
            dtype_code, np_dtype = DTYPE_BFLOAT16, np.uint16
        elif dt == mx.float16:
            dtype_code, np_dtype = DTYPE_FLOAT16, np.float16
        elif dt == mx.float32:
            dtype_code, np_dtype = DTYPE_FLOAT32, np.float32
        elif dt == mx.int32:
            dtype_code, np_dtype = DTYPE_INT32, np.int32
        else:
            # Fallback: cast to float32, reduce, cast back
            y_f32 = self.all_sum_mlx(x.astype(mx.float32))
            return y_f32.astype(dt)

        x_c = mx.contiguous(x)
        mx.eval(x_c)
        n_elems = int(x_c.size)
        if n_elems == 0:
            return x_c

        # Read UMA pointer directly without intermediate NumPy copy
        u8 = mx.view(x_c, mx.uint8)
        mv = memoryview(u8)
        in_ptr = ctypes.addressof(ctypes.c_uint8.from_buffer(mv))
        out_np = self._get_staging_buf(n_elems, dtype_code, np_dtype)
        self.all_sum_raw(in_ptr, int(out_np.ctypes.data), n_elems, dtype_code)

        if dtype_code == DTYPE_BFLOAT16:
            return mx.view(mx.array(out_np), mx.bfloat16).reshape(x.shape)
        return mx.array(out_np).reshape(x.shape)

    def broadcast_int32(
        self,
        values: Sequence[int] | np.ndarray,
        root: int = 0,
    ) -> np.ndarray:
        """Deadlock-free int32 broadcast (e.g. [K+1] speculative token IDs = 44B) via RDMA all_sum."""
        arr = np.ascontiguousarray(values, dtype=np.int32).reshape(-1)
        n = int(arr.size)
        if n == 0 or not getattr(self, "_handle", None) or not self._handle.value or self._world_size <= 1:
            return arr.copy()
        send_buf = arr if self._rank == int(root) else self._get_zero_i32_buf(n)
        out_buf = self._get_staging_buf(n, DTYPE_INT32, np.int32)
        self.all_sum_raw(int(send_buf.ctypes.data), int(out_buf.ctypes.data), n, DTYPE_INT32)
        return out_buf.copy()

    def __call__(self, x: Any) -> Any:
        return self.all_sum_mlx(x)

    def register_ring_mr(self, addr: int, n_bytes: int) -> None:
        rc = int(
            self._lib.silicon_rdma_register_ring_mr(
                self._handle, ctypes.c_void_p(int(addr)), int(n_bytes)
            )
        )
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_register_ring_mr failed: rc={rc}")

    def get_mr_rkey(self, peer_rank: int) -> int:
        return int(self._lib.silicon_rdma_get_mr_rkey(self._handle, int(peer_rank)))

    def put_async(
        self,
        peer_rank: int,
        local_off: int,
        remote_addr: int,
        remote_rkey: int,
        n_bytes: int,
    ) -> int:
        ticket = int(
            self._lib.silicon_rdma_put_async(
                self._handle,
                int(peer_rank),
                int(local_off),
                int(remote_addr),
                int(remote_rkey),
                int(n_bytes),
            )
        )
        if ticket <= 0:
            raise RuntimeError(f"silicon_rdma_put_async failed: rc={ticket}")
        return ticket

    def put_wait(self, ticket: int) -> None:
        rc = int(self._lib.silicon_rdma_put_wait(self._handle, int(ticket)))
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_put_wait({ticket}) failed: rc={rc}")

    def enable_onesided_ring(self, slot_bytes: int = 262144) -> dict[str, Any]:
        """Register a 16 KB page-aligned UMA RDMA ring MR and exchange `(base_addr, rkey)` across peers."""
        if not getattr(self, "_handle", None) or not self._handle.value or self._world_size <= 1:
            return {"enabled": False, "reason": "single_rank"}
        page_sz = 16384
        aligned_slot = ((max(4096, int(slot_bytes)) + page_sz - 1) // page_sz) * page_sz
        n_slots = 2 * self._world_size  # [send_0..W-1, recv_0..W-1]
        total_bytes = n_slots * aligned_slot
        raw = np.zeros(total_bytes + page_sz, dtype=np.uint8)
        raw_ptr = int(raw.ctypes.data)
        mis = raw_ptr % page_sz
        off = (page_sz - mis) if mis else 0
        base_addr = raw_ptr + off
        self.register_ring_mr(base_addr, total_bytes)
        self._onesided_ring_raw = raw
        self._onesided_ring_addr = base_addr
        self._onesided_slot_bytes = aligned_slot

        # Exchange 64-bit virtual ring base addresses AND per-peer MR rkeys across all ranks:
        #   addr_in[my_rank, 0..1]     = my 64-bit virtual ring base_addr (lo32, hi32)
        #   addr_in[my_rank, 2 + peer] = my local MR rkey registered on the PD facing `peer`
        # Thus `addr_out[pr, 2 + self._rank]` is peer `pr`'s remote rkey for `self._rank`!
        addr_in = np.zeros((self._world_size, 2 + self._world_size), dtype=np.int32)
        lo32 = base_addr & 0xFFFFFFFF
        hi32 = (base_addr >> 32) & 0xFFFFFFFF
        addr_in[self._rank, 0] = np.uint32(lo32).view(np.int32)
        addr_in[self._rank, 1] = np.uint32(hi32).view(np.int32)
        for pr in range(self._world_size):
            if pr != self._rank:
                my_rk = int(self.get_mr_rkey(pr)) & 0xFFFFFFFF
                addr_in[self._rank, 2 + pr] = np.uint32(my_rk).view(np.int32)
        addr_out = np.zeros_like(addr_in)
        self.all_sum_raw(int(addr_in.ctypes.data), int(addr_out.ctypes.data), addr_in.size, DTYPE_INT32)
        self._peer_ring_addrs.clear()
        self._peer_ring_rkeys.clear()
        for pr in range(self._world_size):
            u_lo = int(np.int32(addr_out[pr, 0]).view(np.uint32))
            u_hi = int(np.int32(addr_out[pr, 1]).view(np.uint32))
            self._peer_ring_addrs[pr] = (u_hi << 32) | u_lo
            if pr != self._rank:
                peer_rk = int(np.int32(addr_out[pr, 2 + self._rank]).view(np.uint32))
                if peer_rk != 0:
                    self._peer_ring_rkeys[pr] = peer_rk
        self.barrier()
        return {
            "enabled": True,
            "base_addr": base_addr,
            "slot_bytes": aligned_slot,
            "connected_rkey_peers": sorted(self._peer_ring_rkeys.keys()),
        }

    def onesided_exchange_pair_raw(self, peer_rank: int, payload_u8: np.ndarray) -> np.ndarray:
        """Push `payload_u8` via 1-sided `IBV_WR_RDMA_WRITE` into `peer_rank`'s UMA ring slot and poll sequence trailer."""
        n_bytes = int(payload_u8.nbytes)
        slot_sz = self._onesided_slot_bytes
        if slot_sz <= 0 or (n_bytes + 16) > slot_sz:
            raise ValueError(f"1-sided payload {n_bytes}B exceeds registered ring slot {slot_sz}B")
        rkey = self._peer_ring_rkeys.get(int(peer_rank), 0)
        rbase = self._peer_ring_addrs.get(int(peer_rank), 0)
        if rkey == 0 or rbase == 0:
            raise RuntimeError(f"Peer {peer_rank} lacks direct 1-sided RDMA ring rkey")

        self._onesided_seq += 1
        seq = int(self._onesided_seq)
        # Layout in ring: send slot `peer_rank` = [0..W-1], recv slot `from_rank` = [W + from_rank]
        send_off = int(peer_rank) * slot_sz
        remote_recv_off = (self._world_size + self._rank) * slot_sz
        local_recv_off = (self._world_size + int(peer_rank)) * slot_sz
        xfer_bytes = ((n_bytes + 7) // 8) * 8 + 8  # 8-byte aligned payload + 8-byte sequence trailer

        # Copy payload + sequence trailer into registered send slot
        send_ptr = self._onesided_ring_addr + send_off
        ctypes.memmove(send_ptr, int(payload_u8.ctypes.data), n_bytes)
        seq_c = ctypes.c_uint64.from_address(send_ptr + xfer_bytes - 8)
        seq_c.value = seq

        ticket = self.put_async(
            int(peer_rank),
            send_off,
            rbase + remote_recv_off,
            rkey,
            xfer_bytes,
        )
        self.onesided_rdma_writes_count += 1
        self.put_wait(ticket)

        # Poll local recv slot sequence trailer written directly by peer's TB5 DMA engine
        recv_ptr = self._onesided_ring_addr + local_recv_off
        recv_seq_c = ctypes.c_uint64.from_address(recv_ptr + xfer_bytes - 8)
        t_deadline = time.perf_counter() + 5.0
        while int(recv_seq_c.value) < seq:
            if time.perf_counter() > t_deadline:
                raise TimeoutError(f"1-sided RDMA_WRITE recv timeout waiting for seq={seq} from rank {peer_rank}")

        out = np.empty(n_bytes, dtype=np.uint8)
        ctypes.memmove(int(out.ctypes.data), recv_ptr, n_bytes)
        return out

    def all_sum_overlapped_mlx(
        self,
        x: Any,
        overlap_gpu: Any | None = None,
        *,
        use_onesided_pair: bool = True,
    ) -> tuple[Any, Any]:
        """Overlap Metal 4 GPU execution of `overlap_gpu` with TB5 RDMA `all_sum` (1-sided RDMA_WRITE or mesh tree)."""
        import mlx.core as mx

        if not getattr(self, "_handle", None) or not self._handle.value or self._world_size <= 1:
            if overlap_gpu is not None:
                mx.async_eval(overlap_gpu)
            return x, overlap_gpu

        dt = x.dtype
        if dt == mx.bfloat16:
            dtype_code, np_dtype = DTYPE_BFLOAT16, np.uint16
        elif dt == mx.float16:
            dtype_code, np_dtype = DTYPE_FLOAT16, np.float16
        elif dt == mx.float32:
            dtype_code, np_dtype = DTYPE_FLOAT32, np.float32
        elif dt == mx.int32:
            dtype_code, np_dtype = DTYPE_INT32, np.int32
        else:
            y_sum, ov = self.all_sum_overlapped_mlx(
                x.astype(mx.float32), overlap_gpu=overlap_gpu, use_onesided_pair=use_onesided_pair
            )
            return y_sum.astype(dt), ov

        # 1. Materialize x_c so its UMA pointer is ready for RDMA DMA
        x_c = mx.contiguous(x)
        mx.eval(x_c)
        # 2. Enqueue independent GPU work (`overlap_gpu`, e.g. shared_experts) onto Metal 4 command queue
        #    BEFORE entering the blocking TB5 RDMA transfer so GPU & RDMA run 100% concurrently!
        if overlap_gpu is not None:
            mx.async_eval(overlap_gpu)
            self.overlapped_collectives_count += 1

        n_elems = int(x_c.size)
        if n_elems == 0:
            return x_c, overlap_gpu

        u8 = mx.view(x_c, mx.uint8)
        mv = memoryview(u8)
        in_ptr = ctypes.addressof(ctypes.c_uint8.from_buffer(mv))
        n_bytes = int(u8.size)
        out_np = self._get_staging_buf(n_elems, dtype_code, np_dtype)

        peer_2n = 1 - self._rank
        can_onesided = (
            use_onesided_pair
            and self._onesided_hw_verified
            and self._world_size == 2
            and self._onesided_slot_bytes >= (n_bytes + 16)
            and self._peer_ring_rkeys.get(peer_2n, 0) != 0
        )
        if can_onesided:
            loc_u8 = np.ctypeslib.as_array(ctypes.cast(in_ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(n_bytes,))
            peer_u8 = self.onesided_exchange_pair_raw(peer_2n, loc_u8)
            loc_typed = loc_u8.view(np_dtype)
            peer_typed = peer_u8.view(np_dtype)
            inputs = [loc_typed, peer_typed] if self._rank == 0 else [peer_typed, loc_typed]
            mesh_reduce_local(inputs, out_np, dtype_code=dtype_code, hierarchical=True)
        else:
            self.all_sum_raw(in_ptr, int(out_np.ctypes.data), n_elems, dtype_code)

        if dtype_code == DTYPE_BFLOAT16:
            y_red = mx.view(mx.array(out_np), mx.bfloat16).reshape(x.shape)
        else:
            y_red = mx.array(out_np).reshape(x.shape)
        return y_red, overlap_gpu

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.silicon_rdma_free_group(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> "SiliconMeshGroup":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# =============================================================================
# Hardware Capability Probing (macOS sysctl + ioreg + RDMA ports)
# =============================================================================

def _run_cmd_stdout(cmd: list[str], timeout: float = 1.5) -> str:
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except Exception:
        return ""


def _estimate_apple_silicon_specs(brand: str, uma_gib: float) -> tuple[float, int, float]:
    """Estimate (dram_bw_gbs, ane_cores, nvme_read_gbs) from Apple Silicon chip string."""
    b = brand.upper()
    ane_cores = 32 if "ULTRA" in b else 16
    nvme_gbs = 13.0 if ("M5" in b or "M4" in b) else 7.0

    if "M5" in b:
        if "ULTRA" in b:
            return 1092.0, 32, 13.5
        if "MAX" in b:
            return 546.0, 16, 13.5
        if "PRO" in b:
            return 273.0, 16, 12.5
        return 153.6, 16, 10.0
    if "M4" in b:
        if "ULTRA" in b:
            return 819.0, 32, 12.5
        if "MAX" in b:
            return 546.0 if uma_gib >= 48.0 else 410.0, 16, 12.5
        if "PRO" in b:
            return 273.0, 16, 11.5
        return 120.0, 16, 7.5
    if "M3" in b:
        if "ULTRA" in b:
            return 800.0, 32, 8.0
        if "MAX" in b:
            return 400.0 if uma_gib >= 48.0 else 300.0, 16, 7.5
        if "PRO" in b:
            return 150.0, 16, 7.0
        return 100.0, 16, 6.0
    if "M2" in b:
        if "ULTRA" in b:
            return 800.0, 32, 7.0
        if "MAX" in b:
            return 400.0, 16, 7.0
        if "PRO" in b:
            return 200.0, 16, 6.5
        return 100.0, 16, 5.5
    if "M1" in b:
        if "ULTRA" in b:
            return 800.0, 32, 6.5
        if "MAX" in b:
            return 400.0, 16, 6.5
        if "PRO" in b:
            return 200.0, 16, 6.0
        return 68.25, 16, 5.0
    return 200.0, ane_cores, nvme_gbs


def _detect_gpu_cores(brand: str) -> int:
    out = _run_cmd_stdout(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], timeout=1.0)
    m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
    if m:
        return int(m.group(1))
    b = brand.upper()
    if "ULTRA" in b:
        return 80
    if "MAX" in b:
        return 40
    if "PRO" in b:
        return 20
    return 10


# =============================================================================
# Cluster Topology & Execution Plan Dataclasses
# =============================================================================

@dataclass
class NodeCapability:
    node_id: str
    host: str
    port: int = 29500
    chip: str = "Apple Silicon"
    uma_gib: float = 64.0
    gpu_cores: int = 20
    ane_cores: int = 16
    dram_bw_gbs: float = 273.0
    nvme_read_gbs: float = 12.5
    rdma_ports: list[dict[str, Any]] = field(default_factory=list)
    active_rdma_ports: list[str] = field(default_factory=list)
    rdma_links: dict[str, list[str]] = field(default_factory=dict)

    def to_txt_records(self) -> list[str]:
        ports_csv = ",".join(self.active_rdma_ports[:6])
        return [
            f"id={self.node_id}",
            f"chip={self.chip.replace(' ', '_')}",
            f"uma={self.uma_gib:.1f}",
            f"gpu={self.gpu_cores}",
            f"ane={self.ane_cores}",
            f"bw={self.dram_bw_gbs:.1f}",
            f"nvme={self.nvme_read_gbs:.1f}",
            f"rdma={ports_csv}",
        ]


@dataclass
class FabricEdge:
    rank_a: int
    rank_b: int
    rails: int
    devices_a: list[str]
    devices_b: list[str]
    link_gbps: float


@dataclass
class ClusterTopology:
    nodes: list[NodeCapability]
    edges: list[FabricEdge]
    discovery_source: str
    discovery_elapsed_sec: float

    @property
    def world_size(self) -> int:
        return len(self.nodes)

    @property
    def aggregate_uma_gib(self) -> float:
        return sum(n.uma_gib for n in self.nodes)

    @property
    def aggregate_dram_bw_gbs(self) -> float:
        return sum(n.dram_bw_gbs for n in self.nodes)

    @property
    def aggregate_gpu_cores(self) -> int:
        return sum(n.gpu_cores for n in self.nodes)

    @property
    def aggregate_ane_cores(self) -> int:
        return sum(n.ane_cores for n in self.nodes)

    @property
    def aggregate_nvme_gbs(self) -> float:
        return sum(n.nvme_read_gbs for n in self.nodes)


@dataclass
class MeshExecutionPlan:
    world_size: int
    ranked_nodes: list[NodeCapability]
    collective_strategy: str
    tiers: list[list[int]]
    cross_tier_pairs: list[list[int]]
    spanning_tree_edges: list[tuple[int, int]]
    ring_order: list[int]
    bw_ratios: list[float]
    uma_ratios: list[float]
    estimated_all_sum_8kb_us: float
    estimated_all_sum_1mb_us: float
    aggregate_uma_gib: float
    aggregate_dram_bw_gbs: float
    aggregate_gpu_cores: int
    aggregate_ane_cores: int
    aggregate_nvme_gbs: float
    per_rank_mesh_json: dict[int, dict[str, Any]]
    fabric_edges: list[FabricEdge] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "collective_strategy": self.collective_strategy,
            "tiers": self.tiers,
            "cross_tier_pairs": self.cross_tier_pairs,
            "spanning_tree_edges": [list(e) for e in self.spanning_tree_edges],
            "ring_order": self.ring_order,
            "bw_ratios": self.bw_ratios,
            "uma_ratios": self.uma_ratios,
            "estimated_all_sum_8kb_us": round(self.estimated_all_sum_8kb_us, 2),
            "estimated_all_sum_1mb_us": round(self.estimated_all_sum_1mb_us, 2),
            "aggregate_uma_gib": round(self.aggregate_uma_gib, 1),
            "aggregate_dram_bw_gbs": round(self.aggregate_dram_bw_gbs, 1),
            "aggregate_gpu_cores": self.aggregate_gpu_cores,
            "aggregate_ane_cores": self.aggregate_ane_cores,
            "aggregate_nvme_gbs": round(self.aggregate_nvme_gbs, 1),
            "nodes": [asdict(n) for n in self.ranked_nodes],
            "fabric_edges": [asdict(e) for e in self.fabric_edges],
            "per_rank_mesh_json": {str(k): v for k, v in self.per_rank_mesh_json.items()},
        }


# =============================================================================
# ClusterMeshDiscovery (<2s Bonjour + ibv_query_port + Offline Hostfile Mode)
# =============================================================================

class ClusterMeshDiscovery:
    """Zero-config Bonjour (`_siliconllm._tcp`) + RDMA port discovery & topology solver."""

    def __init__(
        self,
        service_type: str = MDNS_SERVICE_TYPE,
        domain: str = "local",
        control_port: int = 29500,
    ) -> None:
        self.service_type = service_type
        self.domain = domain
        self.control_port = int(control_port)
        self._adv_proc: subprocess.Popen[str] | None = None

    def probe_local_node(
        self,
        node_id: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> NodeCapability:
        """Probe local Mac hardware specs + active TB5 RDMA ports via `ibv_query_port`."""
        brand = _run_cmd_stdout(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "Apple Silicon"
        mem_raw = _run_cmd_stdout(["sysctl", "-n", "hw.memsize"])
        uma_gib = (int(mem_raw) / float(1024 ** 3)) if mem_raw.isdigit() else 64.0
        dram_bw_gbs, ane_cores, nvme_gbs = _estimate_apple_silicon_specs(brand, uma_gib)
        gpu_cores = _detect_gpu_cores(brand)

        try:
            rdma_probe = probe_local_rdma_ports()
        except Exception:
            rdma_probe = {"ports": [], "active_count": 0}
        ports = list(rdma_probe.get("ports", []))
        active_ports = [str(p["name"]) for p in ports if p.get("active")]

        resolved_id = node_id or f"node-{socket.gethostname().split('.')[0]}"
        resolved_host = host or "127.0.0.1"
        return NodeCapability(
            node_id=resolved_id,
            host=resolved_host,
            port=int(port or self.control_port),
            chip=brand,
            uma_gib=round(uma_gib, 2),
            gpu_cores=int(gpu_cores),
            ane_cores=int(ane_cores),
            dram_bw_gbs=round(dram_bw_gbs, 2),
            nvme_read_gbs=round(nvme_gbs, 2),
            rdma_ports=ports,
            active_rdma_ports=active_ports,
        )

    def advertise_service(
        self,
        capability: NodeCapability | None = None,
        service_name: str | None = None,
    ) -> bool:
        """Advertise this node over macOS Bonjour/mDNS (`dns-sd -R`)."""
        self.stop_advertising()
        cap = capability or self.probe_local_node()
        name = service_name or cap.node_id
        cmd = [
            "dns-sd",
            "-R",
            name,
            self.service_type,
            self.domain,
            str(cap.port),
            *cap.to_txt_records(),
        ]
        try:
            self._adv_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            return True
        except Exception:
            self._adv_proc = None
            return False

    def stop_advertising(self) -> None:
        if self._adv_proc is not None:
            try:
                self._adv_proc.terminate()
                self._adv_proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._adv_proc.kill()
                except Exception:
                    pass
            self._adv_proc = None

    def _browse_mdns_instances(self, browse_timeout_sec: float) -> list[str]:
        """Run a strictly time-bounded `dns-sd -B` browse for `_siliconllm._tcp` peers."""
        instances: list[str] = []
        seen: set[str] = set()
        try:
            proc = subprocess.Popen(
                ["dns-sd", "-B", self.service_type, self.domain],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except Exception:
            return instances

        try:
            stdout, _ = proc.communicate(timeout=max(0.15, browse_timeout_sec))
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                stdout, _ = proc.communicate(timeout=0.25)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, _ = proc.communicate()

        for line in (stdout or "").splitlines():
            if "Add" in line and self.service_type in line:
                parts = line.split(self.service_type)
                if len(parts) >= 2:
                    inst = parts[-1].strip()
                    if inst and inst not in seen:
                        seen.add(inst)
                        instances.append(inst)
        return instances

    def _lookup_mdns_instance(
        self, instance_name: str, lookup_timeout_sec: float
    ) -> NodeCapability | None:
        """Resolve one mDNS service instance TXT record & host:port via `dns-sd -L`."""
        try:
            proc = subprocess.Popen(
                ["dns-sd", "-L", instance_name, self.service_type, self.domain],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except Exception:
            return None

        try:
            stdout, _ = proc.communicate(timeout=max(0.15, lookup_timeout_sec))
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                stdout, _ = proc.communicate(timeout=0.2)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, _ = proc.communicate()

        text = stdout or ""
        m_hp = re.search(r"can be reached at\s+([^\s:]+):(\d+)", text)
        if not m_hp:
            return None
        host = m_hp.group(1).rstrip(".")
        port = int(m_hp.group(2))

        kv: dict[str, str] = {}
        for tok in re.findall(r"([a-zA-Z0-9_]+)=([^\s]+)", text):
            kv[tok[0]] = tok[1]

        rdma_list = [p for p in kv.get("rdma", "").split(",") if p.startswith("rdma_")]
        return NodeCapability(
            node_id=kv.get("id", instance_name),
            host=host,
            port=port,
            chip=kv.get("chip", "Apple_Silicon").replace("_", " "),
            uma_gib=float(kv.get("uma", "64.0")),
            gpu_cores=int(float(kv.get("gpu", "20"))),
            ane_cores=int(float(kv.get("ane", "16"))),
            dram_bw_gbs=float(kv.get("bw", "273.0")),
            nvme_read_gbs=float(kv.get("nvme", "12.5")),
            active_rdma_ports=rdma_list,
        )

    def _parse_hostfile(
        self, hostfile: str | Path | Sequence[dict[str, Any]]
    ) -> tuple[list[NodeCapability], list[FabricEdge]]:
        if isinstance(hostfile, (str, Path)):
            raw = json.loads(Path(hostfile).read_text(encoding="utf-8"))
        else:
            raw = list(hostfile)

        if isinstance(raw, dict):
            node_entries = list(raw.get("nodes", []))
            edge_entries = list(raw.get("edges", []))
        else:
            node_entries = list(raw)
            edge_entries = []

        nodes: list[NodeCapability] = []
        for idx, entry in enumerate(node_entries):
            nid = str(entry.get("node_id") or entry.get("name") or f"node-{idx}")
            host = str(entry.get("host") or entry.get("ssh") or (entry.get("ips") or [f"node-{idx}.local"])[0])
            chip = str(entry.get("chip") or "Apple M5 Max")
            uma = float(entry.get("uma_gib", 128.0))
            est_bw, est_ane, est_nvme = _estimate_apple_silicon_specs(chip, uma)
            bw = float(entry.get("dram_bw_gbs", est_bw))
            gpu = int(entry.get("gpu_cores", 40 if bw >= 400.0 else 20))
            ane = int(entry.get("ane_cores", est_ane))
            nvme = float(entry.get("nvme_read_gbs", est_nvme))
            port = int(entry.get("port", self.control_port))

            active_ports: list[str] = list(entry.get("active_rdma_ports", []))
            rdma_links: dict[str, list[str]] = {}
            raw_links = entry.get("rdma_links")
            if isinstance(raw_links, dict):
                for peer_key, devs in raw_links.items():
                    dev_list = [devs] if isinstance(devs, str) else list(devs or [])
                    rdma_links[str(peer_key)] = dev_list
                    for d in dev_list:
                        if d not in active_ports:
                            active_ports.append(d)
            # Also support JACCL hostfile-style "rdma": [None, ["rdma_..."], ...]
            raw_rdma_row = entry.get("rdma")
            if isinstance(raw_rdma_row, list):
                for peer_idx, cell in enumerate(raw_rdma_row):
                    if cell is None or peer_idx == idx:
                        continue
                    dev_list = [cell] if isinstance(cell, str) else list(cell)
                    if dev_list:
                        rdma_links[str(peer_idx)] = dev_list
                        for d in dev_list:
                            if d not in active_ports:
                                active_ports.append(d)

            nodes.append(
                NodeCapability(
                    node_id=nid,
                    host=host,
                    port=port,
                    chip=chip,
                    uma_gib=uma,
                    gpu_cores=gpu,
                    ane_cores=ane,
                    dram_bw_gbs=bw,
                    nvme_read_gbs=nvme,
                    active_rdma_ports=active_ports,
                    rdma_links=rdma_links,
                )
            )

        edges: list[FabricEdge] = []
        seen_pairs: set[tuple[int, int]] = set()
        for e in edge_entries:
            a, b = int(e["rank_a"]), int(e["rank_b"])
            if a == b:
                continue
            lo, hi = (a, b) if a < b else (b, a)
            if (lo, hi) in seen_pairs:
                continue
            seen_pairs.add((lo, hi))
            devs_a = list(e.get("devices_a", []))
            devs_b = list(e.get("devices_b", []))
            rails = int(e.get("rails", max(len(devs_a), len(devs_b), 1)))
            gbps = float(e.get("link_gbps", rails * 80.0))
            edges.append(
                FabricEdge(
                    rank_a=lo,
                    rank_b=hi,
                    rails=rails,
                    devices_a=devs_a if a == lo else devs_b,
                    devices_b=devs_b if a == lo else devs_a,
                    link_gbps=gbps,
                )
            )
        return nodes, edges

    def discover_mesh(
        self,
        timeout_sec: float = 1.2,
        hostfile: str | Path | Sequence[dict[str, Any]] | None = None,
        include_local: bool = True,
    ) -> ClusterTopology:
        """Discover cluster nodes via offline hostfile or bounded (<2s) Bonjour mDNS."""
        t0 = time.perf_counter()

        if hostfile is not None:
            nodes, explicit_edges = self._parse_hostfile(hostfile)
            edges = explicit_edges or self._infer_edges(nodes)
            return ClusterTopology(
                nodes=nodes,
                edges=edges,
                discovery_source="hostfile",
                discovery_elapsed_sec=time.perf_counter() - t0,
            )

        # Strictly enforce <2.0s budget for zero-config mDNS discovery.
        budget = min(max(0.25, float(timeout_sec)), 1.75)
        nodes: list[NodeCapability] = []
        seen_ids: set[str] = set()

        if include_local:
            local_cap = self.probe_local_node()
            nodes.append(local_cap)
            seen_ids.add(local_cap.node_id)

        browse_budget = max(0.2, min(0.7, budget * 0.55))
        instances = self._browse_mdns_instances(browse_budget)

        remaining = budget - (time.perf_counter() - t0)
        if instances and remaining > 0.15:
            per_lookup = max(0.15, min(0.4, remaining / max(1, len(instances))))
            for inst in instances:
                if (time.perf_counter() - t0) >= budget:
                    break
                cap = self._lookup_mdns_instance(inst, per_lookup)
                if cap is not None and cap.node_id not in seen_ids:
                    seen_ids.add(cap.node_id)
                    nodes.append(cap)

        edges = self._infer_edges(nodes)
        return ClusterTopology(
            nodes=nodes,
            edges=edges,
            discovery_source="mdns",
            discovery_elapsed_sec=time.perf_counter() - t0,
        )

    @staticmethod
    def _infer_edges(nodes: Sequence[NodeCapability]) -> list[FabricEdge]:
        """Infer RDMA fabric edges from explicit `rdma_links` or active TB5 ports."""
        n = len(nodes)
        if n <= 1:
            return []

        id_to_idx = {node.node_id: i for i, node in enumerate(nodes)}
        edges: list[FabricEdge] = []
        seen: set[tuple[int, int]] = set()

        # 1. Explicit peer links from hostfile / probe matrix.
        for i, node in enumerate(nodes):
            for peer_key, devs_i in node.rdma_links.items():
                if not devs_i:
                    continue
                if peer_key.isdigit():
                    j = int(peer_key)
                elif peer_key in id_to_idx:
                    j = id_to_idx[peer_key]
                else:
                    continue
                if j == i or j < 0 or j >= n:
                    continue
                lo, hi = (i, j) if i < j else (j, i)
                if (lo, hi) in seen:
                    continue
                seen.add((lo, hi))
                other = nodes[j]
                devs_j = (
                    other.rdma_links.get(str(i))
                    or other.rdma_links.get(node.node_id)
                    or other.active_rdma_ports[: len(devs_i)]
                    or [f"rdma_port{k}" for k in range(len(devs_i))]
                )
                rails = min(len(devs_i), len(devs_j)) if devs_j else len(devs_i)
                rails = max(1, min(rails, 4))
                da = devs_i[:rails] if i == lo else devs_j[:rails]
                db = devs_j[:rails] if i == lo else devs_i[:rails]
                edges.append(
                    FabricEdge(
                        rank_a=lo,
                        rank_b=hi,
                        rails=rails,
                        devices_a=da,
                        devices_b=db,
                        link_gbps=rails * 80.0,
                    )
                )

        if edges:
            return edges

        # 2. If no explicit peer map was supplied, synthesize standard TB5 cabling
        #    from available active port counts (ring + high-BW intra-tier bonding).
        used_ports: list[int] = [0] * n

        def take_ports(idx: int, count: int) -> list[str]:
            avail = nodes[idx].active_rdma_ports
            start = used_ports[idx]
            picked = avail[start : start + count]
            while len(picked) < count:
                picked.append(f"rdma_auto_{len(picked) + start}")
            used_ports[idx] += len(picked)
            return picked

        if n == 2:
            rails = max(1, min(len(nodes[0].active_rdma_ports) or 1, len(nodes[1].active_rdma_ports) or 1, 3))
            edges.append(
                FabricEdge(
                    rank_a=0,
                    rank_b=1,
                    rails=rails,
                    devices_a=take_ports(0, rails),
                    devices_b=take_ports(1, rails),
                    link_gbps=rails * 80.0,
                )
            )
        elif n == 4:
            # Typical 4N tiered TB5 topology: intra-tier (0-1, 2-3) + cross-tier (0-2, 1-3).
            pair_specs = [
                (0, 1, 2 if len(nodes[0].active_rdma_ports) >= 3 else 1),
                (2, 3, 2 if len(nodes[2].active_rdma_ports) >= 3 else 1),
                (0, 2, 1),
                (1, 3, 1),
            ]
            for a, b, r in pair_specs:
                edges.append(
                    FabricEdge(
                        rank_a=a,
                        rank_b=b,
                        rails=r,
                        devices_a=take_ports(a, r),
                        devices_b=take_ports(b, r),
                        link_gbps=r * 80.0,
                    )
                )
        else:
            for i in range(n):
                j = (i + 1) % n
                lo, hi = (i, j) if i < j else (j, i)
                if (lo, hi) not in seen:
                    seen.add((lo, hi))
                    edges.append(
                        FabricEdge(
                            rank_a=lo,
                            rank_b=hi,
                            rails=1,
                            devices_a=take_ports(lo, 1),
                            devices_b=take_ports(hi, 1),
                            link_gbps=80.0,
                        )
                    )
        return edges

    def solve_asymmetric_plan(
        self,
        topology: ClusterTopology,
        model_config: dict[str, Any] | None = None,
        coordinator_port: int | None = None,
    ) -> MeshExecutionPlan:
        """Solve deterministic rank ordering, minimum-latency collective schedule, and mesh JSON."""
        n = topology.world_size
        if n == 0:
            raise ValueError("Cannot solve mesh plan for empty ClusterTopology")

        # Rank nodes deterministically: highest DRAM BW, then UMA GiB, then node_id.
        order = sorted(
            range(n),
            key=lambda i: (-topology.nodes[i].dram_bw_gbs, -topology.nodes[i].uma_gib, topology.nodes[i].node_id),
        )
        old_to_new = {old_i: new_r for new_r, old_i in enumerate(order)}
        ranked_nodes = [topology.nodes[old_i] for old_i in order]

        # Remap fabric edges to new rank indices.
        remapped_edges: list[FabricEdge] = []
        edge_map: dict[tuple[int, int], FabricEdge] = {}
        for e in topology.edges:
            na = old_to_new[e.rank_a]
            nb = old_to_new[e.rank_b]
            if na < nb:
                re_edge = FabricEdge(na, nb, e.rails, list(e.devices_a), list(e.devices_b), e.link_gbps)
            else:
                re_edge = FabricEdge(nb, na, e.rails, list(e.devices_b), list(e.devices_a), e.link_gbps)
            remapped_edges.append(re_edge)
            edge_map[(re_edge.rank_a, re_edge.rank_b)] = re_edge

        # Adjacency list sorted by highest link bandwidth first (for minimum-latency tree).
        adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for e in remapped_edges:
            adj[e.rank_a].append((e.rank_b, e.link_gbps))
            adj[e.rank_b].append((e.rank_a, e.link_gbps))
        for r in range(n):
            adj[r].sort(key=lambda t: (-t[1], t[0]))

        # Compute BFS spanning tree rooted at rank 0.
        visited = [False] * n
        visited[0] = True
        q: deque[int] = deque([0])
        spanning_tree_edges: list[tuple[int, int]] = []
        while q:
            u = q.popleft()
            for v, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    spanning_tree_edges.append((u, v))
                    q.append(v)

        # Check Hamiltonian ring 0 -> 1 -> ... -> n-1 -> 0 (or greedy cycle).
        ring_order: list[int] = []
        if n >= 3:
            canonical_ok = all(
                (min(i, (i + 1) % n), max(i, (i + 1) % n)) in edge_map for i in range(n)
            )
            if canonical_ok:
                ring_order = list(range(n))

        # Select minimum-latency collective strategy.
        tiers: list[list[int]] = []
        cross_tier_pairs: list[list[int]] = []
        if n == 1:
            strategy = "single_node"
            est_8kb_us = 0.0
            est_1mb_us = 0.0
        elif n == 2:
            strategy = "direct_multi_rail"
            e01 = edge_map.get((0, 1))
            gbps = e01.link_gbps if e01 else 80.0
            eff_gbs = (gbps / 8.0) * 0.88
            est_8kb_us = 5.5 + (8192.0 / (eff_gbs * 1e9)) * 1e6
            est_1mb_us = 12.0 + (1048576.0 / (eff_gbs * 1e9)) * 1e6
        elif n == 4 and (0, 1) in edge_map and (2, 3) in edge_map:
            tiers = [[0, 1], [2, 3]]
            for u, v in ((0, 2), (1, 3), (0, 3), (1, 2)):
                if (u, v) in edge_map:
                    if not any(u in p or v in p for p in cross_tier_pairs):
                        cross_tier_pairs.append([u, v])
            if cross_tier_pairs:
                strategy = "hierarchical_4n"
                intra_gbps = min(edge_map[(0, 1)].link_gbps, edge_map[(2, 3)].link_gbps)
                cross_gbps = min(edge_map[(min(a, b), max(a, b))].link_gbps for a, b in cross_tier_pairs)
                intra_gbs = (intra_gbps / 8.0) * 0.88
                cross_gbs = (cross_gbps / 8.0) * 0.88
                hops = 2 if len(cross_tier_pairs) == 2 else 3
                # 2-step hierarchical: intra-tier (~9 us) + cross-tier (~11-13 us) = ~21-22 us @ 8 KB!
                est_8kb_us = (
                    (7.5 + (8192.0 / (intra_gbs * 1e9)) * 1e6)
                    + (9.5 + (8192.0 / (cross_gbs * 1e9)) * 1e6)
                    + (0.0 if hops == 2 else 6.0)
                )
                est_1mb_us = (
                    (14.0 + (1048576.0 / (intra_gbs * 1e9)) * 1e6)
                    + (14.0 + (1048576.0 / (cross_gbs * 1e9)) * 1e6)
                    + (0.0 if hops == 2 else (1048576.0 / (intra_gbs * 1e9)) * 1e6)
                )
            else:
                strategy = "tree"
                est_8kb_us = 35.0
                est_1mb_us = 320.0
        elif ring_order:
            strategy = "ring"
            min_gbps = min(e.link_gbps for e in remapped_edges) if remapped_edges else 80.0
            eff_gbs = (min_gbps / 8.0) * 0.88
            est_8kb_us = (n - 1) * 9.5 + 2.0 * ((n - 1) / n) * (8192.0 / (eff_gbs * 1e9)) * 1e6
            est_1mb_us = (n - 1) * 14.0 + 2.0 * ((n - 1) / n) * (1048576.0 / (eff_gbs * 1e9)) * 1e6
        else:
            strategy = "tree"
            min_gbps = min(e.link_gbps for e in remapped_edges) if remapped_edges else 80.0
            eff_gbs = (min_gbps / 8.0) * 0.88
            depth = max(1, int(math.ceil(math.log2(n))))
            est_8kb_us = 2.0 * depth * (8.5 + (8192.0 / (eff_gbs * 1e9)) * 1e6)
            est_1mb_us = 2.0 * depth * (14.0 + (1048576.0 / (eff_gbs * 1e9)) * 1e6)

        # Normalized BW & UMA ratios.
        total_bw = sum(nd.dram_bw_gbs for nd in ranked_nodes) or 1.0
        total_uma = sum(nd.uma_gib for nd in ranked_nodes) or 1.0
        bw_ratios = [round(nd.dram_bw_gbs / total_bw, 6) for nd in ranked_nodes]
        uma_ratios = [round(nd.uma_gib / total_uma, 6) for nd in ranked_nodes]

        # Build per-rank `mesh_json` payloads consumed directly by `silicon_rdma_init_mesh`.
        coord_port = int(coordinator_port or ranked_nodes[0].port or self.control_port)
        coordinator = f"{ranked_nodes[0].host}:{coord_port}"
        adjacency = [[e.rank_a, e.rank_b] for e in remapped_edges]

        per_rank_mesh_json: dict[int, dict[str, Any]] = {}
        for r in range(n):
            peer_entries: list[dict[str, Any]] = []
            for e in remapped_edges:
                if e.rank_a == r:
                    peer_entries.append({"rank": e.rank_b, "devices": list(e.devices_a)})
                elif e.rank_b == r:
                    peer_entries.append({"rank": e.rank_a, "devices": list(e.devices_b)})
            peer_entries.sort(key=lambda p: p["rank"])
            per_rank_mesh_json[r] = {
                "coordinator": coordinator,
                "topology": strategy if strategy != "single_node" else "auto",
                "loopback": False,
                "peers": peer_entries,
                "adjacency": adjacency,
                "tiers": tiers,
                "cross_tier_pairs": cross_tier_pairs,
            }

        return MeshExecutionPlan(
            world_size=n,
            ranked_nodes=ranked_nodes,
            collective_strategy=strategy,
            tiers=tiers,
            cross_tier_pairs=cross_tier_pairs,
            spanning_tree_edges=spanning_tree_edges,
            ring_order=ring_order,
            bw_ratios=bw_ratios,
            uma_ratios=uma_ratios,
            estimated_all_sum_8kb_us=est_8kb_us,
            estimated_all_sum_1mb_us=est_1mb_us,
            aggregate_uma_gib=sum(nd.uma_gib for nd in ranked_nodes),
            aggregate_dram_bw_gbs=sum(nd.dram_bw_gbs for nd in ranked_nodes),
            aggregate_gpu_cores=sum(nd.gpu_cores for nd in ranked_nodes),
            aggregate_ane_cores=sum(nd.ane_cores for nd in ranked_nodes),
            aggregate_nvme_gbs=sum(nd.nvme_read_gbs for nd in ranked_nodes),
            per_rank_mesh_json=per_rank_mesh_json,
            fabric_edges=remapped_edges,
        )

    def __enter__(self) -> "ClusterMeshDiscovery":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop_advertising()


# =============================================================================
# Cluster-Wide RDMA-Paged PolarQuant KV Cache Directory
# =============================================================================

@dataclass
class KVSlabLocation:
    prefix_hash: str
    rank: int
    n_tokens: int
    n_bytes: int
    remote_addr: int = 0
    remote_rkey: int = 0
    n_layers: int = 0
    n_kv_heads: int = 0
    head_dim: int = 128
    compression_ratio: float = POLARQUANT_DEFAULT_COMPRESSION
    created_ts: float = field(default_factory=time.time)
    last_access_ts: float = field(default_factory=time.time)
    access_count: int = 1


@dataclass
class KVTransferDecision:
    action: str  # "local_hit" | "rdma_pull" | "local_prefill"
    prefix_hash: str
    requester_rank: int
    source_rank: int
    n_tokens: int
    n_bytes: int
    estimated_pull_ms: float
    estimated_prefill_ms: float
    speedup: float
    remote_addr: int = 0
    remote_rkey: int = 0


class ClusterPolarKVDirectory:
    """Global cluster directory for PolarQuant (`3.765x`) compressed KV cache slabs.

    Tracks which rank holds each radix prefix hash and decides whether pulling the
    compressed KV slab over one-sided RDMA (`~15 ms` for 4K tokens over 80 Gbps TB5)
    beats recomputing prefill locally.
    """

    def __init__(
        self,
        compression_ratio: float = POLARQUANT_DEFAULT_COMPRESSION,
        default_link_gbps: float = 80.0,
        wire_efficiency: float = 0.88,
        rdma_setup_us: float = 8.0,
    ) -> None:
        self.compression_ratio = float(compression_ratio)
        self.default_link_gbps = float(default_link_gbps)
        self.wire_efficiency = float(wire_efficiency)
        self.rdma_setup_us = float(rdma_setup_us)
        self._slabs: dict[str, dict[int, KVSlabLocation]] = {}

    @staticmethod
    def estimate_polar_kv_bytes(
        n_tokens: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int = 128,
        fp16_bytes: int = 2,
        compression_ratio: float = POLARQUANT_DEFAULT_COMPRESSION,
    ) -> int:
        """Compute PolarQuant compressed KV slab size in bytes (K + V across all layers)."""
        raw_bytes = int(n_tokens) * int(n_layers) * int(n_kv_heads) * int(head_dim) * 2 * int(fp16_bytes)
        return max(64, int(math.ceil(raw_bytes / float(compression_ratio))))

    def register_slab(
        self,
        prefix_hash: str,
        rank: int,
        n_tokens: int,
        n_bytes: int,
        remote_addr: int = 0,
        remote_rkey: int = 0,
        n_layers: int = 0,
        n_kv_heads: int = 0,
        head_dim: int = 128,
        compression_ratio: float | None = None,
    ) -> KVSlabLocation:
        loc = KVSlabLocation(
            prefix_hash=str(prefix_hash),
            rank=int(rank),
            n_tokens=int(n_tokens),
            n_bytes=int(n_bytes),
            remote_addr=int(remote_addr),
            remote_rkey=int(remote_rkey),
            n_layers=int(n_layers),
            n_kv_heads=int(n_kv_heads),
            head_dim=int(head_dim),
            compression_ratio=float(compression_ratio or self.compression_ratio),
        )
        self._slabs.setdefault(loc.prefix_hash, {})[loc.rank] = loc
        return loc

    def lookup(
        self,
        prefix_hash: str,
        preferred_rank: int | None = None,
    ) -> KVSlabLocation | None:
        holders = self._slabs.get(str(prefix_hash))
        if not holders:
            return None
        if preferred_rank is not None and int(preferred_rank) in holders:
            loc = holders[int(preferred_rank)]
        else:
            # Prefer most recently accessed / lowest rank deterministically.
            loc = sorted(holders.values(), key=lambda s: (-s.last_access_ts, s.rank))[0]
        loc.last_access_ts = time.time()
        loc.access_count += 1
        return loc

    def evict(self, prefix_hash: str, rank: int | None = None) -> int:
        holders = self._slabs.get(str(prefix_hash))
        if not holders:
            return 0
        if rank is None:
            removed = len(holders)
            del self._slabs[str(prefix_hash)]
            return removed
        if int(rank) in holders:
            del holders[int(rank)]
            if not holders:
                del self._slabs[str(prefix_hash)]
            return 1
        return 0

    def estimate_rdma_pull_ms(
        self,
        n_bytes: int,
        link_gbps: float | None = None,
        wire_efficiency: float | None = None,
        setup_us: float | None = None,
    ) -> float:
        gbps = float(link_gbps if link_gbps is not None else self.default_link_gbps)
        eff = float(wire_efficiency if wire_efficiency is not None else self.wire_efficiency)
        setup = float(setup_us if setup_us is not None else self.rdma_setup_us)
        net_bytes_per_sec = max(1.0, (gbps * 1e9 / 8.0) * eff)
        return (setup / 1000.0) + (float(n_bytes) / net_bytes_per_sec) * 1000.0

    @staticmethod
    def estimate_local_prefill_ms(
        n_tokens: int,
        prefill_tok_per_sec: float = 2500.0,
    ) -> float:
        if n_tokens <= 0:
            return 0.0
        return (float(n_tokens) / max(1.0, float(prefill_tok_per_sec))) * 1000.0

    def decide_pull_or_prefill(
        self,
        prefix_hash: str,
        requester_rank: int,
        n_tokens: int = 0,
        link_gbps: float | None = None,
        prefill_tok_per_sec: float = 2500.0,
        min_speedup: float = 1.25,
    ) -> KVTransferDecision:
        """Choose between local cache hit, one-sided RDMA pull, or local prefill."""
        holders = self._slabs.get(str(prefix_hash))
        req = int(requester_rank)

        if not holders:
            pf_ms = self.estimate_local_prefill_ms(n_tokens, prefill_tok_per_sec)
            return KVTransferDecision(
                action="local_prefill",
                prefix_hash=str(prefix_hash),
                requester_rank=req,
                source_rank=req,
                n_tokens=int(n_tokens),
                n_bytes=0,
                estimated_pull_ms=float("inf"),
                estimated_prefill_ms=pf_ms,
                speedup=1.0,
            )

        if req in holders:
            loc = holders[req]
            loc.last_access_ts = time.time()
            loc.access_count += 1
            pf_ms = self.estimate_local_prefill_ms(loc.n_tokens, prefill_tok_per_sec)
            return KVTransferDecision(
                action="local_hit",
                prefix_hash=loc.prefix_hash,
                requester_rank=req,
                source_rank=req,
                n_tokens=loc.n_tokens,
                n_bytes=loc.n_bytes,
                estimated_pull_ms=0.0,
                estimated_prefill_ms=pf_ms,
                speedup=float("inf") if pf_ms > 0 else 1.0,
                remote_addr=loc.remote_addr,
                remote_rkey=loc.remote_rkey,
            )

        # Pick best remote holder (preferring registered remote_addr/rkey).
        best = sorted(
            holders.values(),
            key=lambda s: (0 if (s.remote_addr and s.remote_rkey) else 1, -s.last_access_ts, s.rank),
        )[0]
        pull_ms = self.estimate_rdma_pull_ms(best.n_bytes, link_gbps=link_gbps)
        pf_ms = self.estimate_local_prefill_ms(best.n_tokens, prefill_tok_per_sec)
        speedup = (pf_ms / pull_ms) if pull_ms > 0 else 1.0
        action = "rdma_pull" if speedup >= float(min_speedup) else "local_prefill"
        return KVTransferDecision(
            action=action,
            prefix_hash=best.prefix_hash,
            requester_rank=req,
            source_rank=best.rank,
            n_tokens=best.n_tokens,
            n_bytes=best.n_bytes,
            estimated_pull_ms=pull_ms,
            estimated_prefill_ms=pf_ms,
            speedup=speedup,
            remote_addr=best.remote_addr,
            remote_rkey=best.remote_rkey,
        )

    def stats(self) -> dict[str, Any]:
        total_slabs = sum(len(v) for v in self._slabs.values())
        total_bytes = sum(loc.n_bytes for v in self._slabs.values() for loc in v.values())
        per_rank_bytes: dict[int, int] = {}
        for holders in self._slabs.values():
            for r, loc in holders.items():
                per_rank_bytes[r] = per_rank_bytes.get(r, 0) + loc.n_bytes
        return {
            "unique_prefixes": len(self._slabs),
            "total_slabs": total_slabs,
            "total_bytes": total_bytes,
            "per_rank_bytes": per_rank_bytes,
            "compression_ratio": self.compression_ratio,
        }
