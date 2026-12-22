"""Lock-Free 3-Rail Thunderbolt 5 RDMA MLX Distributed Group (`libsilicon_rdma.dylib`).

Exposes `SiliconRDMAGroup` with `.handle` (`ctypes.c_void_p`) pointing to a
heap-allocated `mlx::core::distributed::Group` backed by `Silicon3RailGroupImpl`.
Can be passed directly into `NativeSiliconEngine` (`libsilicon_engine.dylib`) or
used standalone for collective verification and benchmarking.
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
import time
from typing import Any

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_DYLIB_PATH = _NATIVE_DIR / "libsilicon_rdma.dylib"

DTYPE_FLOAT32 = 0
DTYPE_BFLOAT16 = 1
DTYPE_FLOAT16 = 2
DTYPE_INT32 = 3

DTYPE_ITEMSIZE = {
    DTYPE_FLOAT32: 4,
    DTYPE_BFLOAT16: 2,
    DTYPE_FLOAT16: 2,
    DTYPE_INT32: 4,
}


def _load_lib() -> ctypes.CDLL:
    if not _DYLIB_PATH.exists():
        raise FileNotFoundError(
            f"libsilicon_rdma.dylib not found at {_DYLIB_PATH}. Run `sh native/build.sh`."
        )
    lib = ctypes.CDLL(str(_DYLIB_PATH))

    lib.silicon_rdma_init_group.argtypes = [ctypes.c_int]
    lib.silicon_rdma_init_group.restype = ctypes.c_void_p

    lib.silicon_rdma_init_group_ex.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.silicon_rdma_init_group_ex.restype = ctypes.c_void_p

    lib.silicon_rdma_rank.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_rank.restype = ctypes.c_int

    lib.silicon_rdma_size.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_size.restype = ctypes.c_int

    lib.silicon_rdma_num_rails.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_num_rails.restype = ctypes.c_int

    lib.silicon_rdma_free_group.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_free_group.restype = None

    lib.silicon_rdma_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.silicon_rdma_configure.restype = None

    lib.silicon_rdma_all_sum_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.silicon_rdma_all_sum_raw.restype = ctypes.c_int

    lib.silicon_rdma_all_gather_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.silicon_rdma_all_gather_raw.restype = ctypes.c_int

    lib.silicon_rdma_bench_mlx_all_sum_us.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.silicon_rdma_bench_mlx_all_sum_us.restype = ctypes.c_double

    lib.silicon_rdma_verify_mlx_all_sum.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.silicon_rdma_verify_mlx_all_sum.restype = ctypes.c_double

    lib.silicon_rdma_verify_mlx_all_gather.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.silicon_rdma_verify_mlx_all_gather.restype = ctypes.c_int

    lib.silicon_rdma_barrier.argtypes = [ctypes.c_void_p]
    lib.silicon_rdma_barrier.restype = None

    # v3.1 bulk BF16 gradient all-reduce + async worker ABI (optional on old dylibs)
    if hasattr(lib, "silicon_rdma_all_sum_bf16_submit"):
        lib.silicon_rdma_all_sum_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float,
        ]
        lib.silicon_rdma_all_sum_bf16.restype = ctypes.c_int
        lib.silicon_rdma_all_sum_bf16_submit.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float,
        ]
        lib.silicon_rdma_all_sum_bf16_submit.restype = ctypes.c_longlong
        lib.silicon_rdma_all_sum_bf16_wait.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        lib.silicon_rdma_all_sum_bf16_wait.restype = ctypes.c_int
        lib.silicon_rdma_all_sum_bf16_test.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        lib.silicon_rdma_all_sum_bf16_test.restype = ctypes.c_int
        lib.silicon_rdma_async_drain.argtypes = [ctypes.c_void_p]
        lib.silicon_rdma_async_drain.restype = ctypes.c_int
        lib.silicon_rdma_configure_bulk.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.silicon_rdma_configure_bulk.restype = None
        lib.silicon_rdma_reduce_bf16_local.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float,
        ]
        lib.silicon_rdma_reduce_bf16_local.restype = None
        lib.silicon_rdma_bulk_features.argtypes = []
        lib.silicon_rdma_bulk_features.restype = ctypes.c_int
        lib.silicon_rdma_async_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_longlong),
        ]
        lib.silicon_rdma_async_stats.restype = None

    return lib


def has_bulk_async(lib: ctypes.CDLL | None = None) -> bool:
    lib = lib or _load_lib()
    return hasattr(lib, "silicon_rdma_all_sum_bf16_submit")


def mx_buffer_ptr(arr: Any) -> tuple[int, Any]:
    """Return (data pointer, keepalive) for an evaluated, contiguous 2-byte MLX array.

    Uses a zero-copy `uint16` view + buffer protocol, so the pointer aliases the
    live Metal/UMA buffer (writable from C).  The keepalive object must be held
    for as long as the pointer is used.
    """
    import mlx.core as mx
    import numpy as np

    v = arr.view(mx.uint16) if arr.dtype != mx.uint16 else arr
    mx.eval(v)
    npv = np.asarray(memoryview(v))
    if not npv.flags.c_contiguous:
        raise ValueError("mx_buffer_ptr requires a contiguous array")
    return int(npv.ctypes.data), (v, npv)


def reduce_bf16_local(a: Any, b: Any, out: Any, n_elems: int, scale: float = 1.0) -> None:
    """Run the native NEON BF16 bulk-reduction kernel on raw numpy uint16 buffers."""
    lib = _load_lib()
    lib.silicon_rdma_reduce_bf16_local(
        ctypes.c_void_p(a.ctypes.data), ctypes.c_void_p(b.ctypes.data),
        ctypes.c_void_p(out.ctypes.data), int(n_elems), float(scale),
    )


class SiliconRDMAGroup:
    """Python wrapper around the native 3-Rail Thunderbolt 5 RDMA MLX Group."""

    def __init__(
        self,
        strict: bool = True,
        rank: int | None = None,
        coordinator: str | None = None,
        devices: list[str] | str | None = None,
    ) -> None:
        self._lib = _load_lib()
        if rank is None and coordinator is None and devices is None:
            raw = self._lib.silicon_rdma_init_group(1 if strict else 0)
        else:
            dev_csv = (
                ",".join(devices)
                if isinstance(devices, (list, tuple))
                else (devices or "")
            )
            raw = self._lib.silicon_rdma_init_group_ex(
                1 if strict else 0,
                -1 if rank is None else int(rank),
                coordinator.encode("utf-8") if coordinator else None,
                dev_csv.encode("utf-8") if dev_csv else None,
            )
        if not raw:
            if strict:
                raise RuntimeError("Failed to initialize SiliconRDMAGroup")
            self._handle = ctypes.c_void_p(0)
        else:
            self._handle = ctypes.c_void_p(raw)
        self._staging_out: dict[tuple[int, int], Any] = {}

    @property
    def handle(self) -> ctypes.c_void_p:
        """Opaque `mlx::core::distributed::Group*` handle for C++ interop."""
        return self._handle

    @property
    def handle_int(self) -> int:
        return int(self._handle.value or 0)

    def rank(self) -> int:
        return int(self._lib.silicon_rdma_rank(self._handle))

    def size(self) -> int:
        return int(self._lib.silicon_rdma_size(self._handle))

    def num_rails(self) -> int:
        return int(self._lib.silicon_rdma_num_rails(self._handle))

    def configure(
        self,
        regime1_max_bytes: int = 16 * 1024,
        regime2_max_bytes: int = 256 * 1024,
        chunk_bytes: int = 256 * 1024,
        zero_copy: bool = False,
    ) -> None:
        self._lib.silicon_rdma_configure(
            self._handle,
            int(regime1_max_bytes),
            int(regime2_max_bytes),
            int(chunk_bytes),
            1 if zero_copy else 0,
        )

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
            self._lib.silicon_rdma_all_sum_raw(
                self._handle,
                ctypes.c_void_p(int(in_ptr)),
                ctypes.c_void_p(int(out_ptr)),
                int(n_elems),
                int(dtype_code),
            )
        )
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_all_sum_raw failed: rc={rc}")

    def all_sum_mlx(self, x: Any) -> Any:
        """Zero-input-copy MLX all_sum over 3-Rail TB5 RDMA using pre-allocated staging buffers."""
        if not getattr(self, "_handle", None) or not self._handle.value:
            return x
        import mlx.core as mx
        import numpy as np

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
            return self.all_sum_mlx(x.astype(mx.float32)).astype(dt)

        x_c = mx.contiguous(x)
        mx.eval(x_c)
        n_elems = int(x_c.size)
        if n_elems == 0:
            return x_c

        u8 = mx.view(x_c, mx.uint8)
        mv = memoryview(u8)
        in_ptr = ctypes.addressof(ctypes.c_uint8.from_buffer(mv))
        key = (n_elems, dtype_code)
        out_np = self._staging_out.get(key)
        if out_np is None:
            if len(self._staging_out) >= 64:
                self._staging_out.clear()
            out_np = np.empty(n_elems, dtype=np_dtype)
            self._staging_out[key] = out_np
        self.all_sum_raw(in_ptr, int(out_np.ctypes.data), n_elems, dtype_code)
        if dtype_code == DTYPE_BFLOAT16:
            return mx.view(mx.array(out_np), mx.bfloat16).reshape(x.shape)
        return mx.array(out_np).reshape(x.shape)

    # ------------------------------------------------------------------
    # v3.1 bulk BF16 gradient all-reduce (pipelined 3-rail + async worker)
    # ------------------------------------------------------------------
    def configure_bulk(self, chunk_bytes: int = 0) -> None:
        self._lib.silicon_rdma_configure_bulk(self._handle, int(chunk_bytes))

    def all_sum_bf16_ptr(self, in_ptr: int, out_ptr: int, n_elems: int, scale: float = 1.0) -> None:
        rc = self._lib.silicon_rdma_all_sum_bf16(
            self._handle, ctypes.c_void_p(in_ptr), ctypes.c_void_p(out_ptr), int(n_elems), float(scale)
        )
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_all_sum_bf16 failed: {rc}")

    def submit_bf16_ptr(self, in_ptr: int, out_ptr: int, n_elems: int, scale: float = 1.0) -> int:
        t = int(self._lib.silicon_rdma_all_sum_bf16_submit(
            self._handle, ctypes.c_void_p(in_ptr), ctypes.c_void_p(out_ptr), int(n_elems), float(scale)
        ))
        if t <= 0:
            raise RuntimeError(f"silicon_rdma_all_sum_bf16_submit failed: {t}")
        return t

    def wait(self, ticket: int) -> None:
        rc = self._lib.silicon_rdma_all_sum_bf16_wait(self._handle, int(ticket))
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_all_sum_bf16_wait({ticket}) failed: {rc}")

    def test(self, ticket: int) -> bool:
        rc = self._lib.silicon_rdma_all_sum_bf16_test(self._handle, int(ticket))
        if rc < 0:
            raise RuntimeError(f"silicon_rdma_all_sum_bf16_test({ticket}) failed: {rc}")
        return rc == 1

    def drain(self) -> None:
        rc = self._lib.silicon_rdma_async_drain(self._handle)
        if rc != 0:
            raise RuntimeError(f"silicon_rdma_async_drain failed: {rc}")

    def async_stats(self) -> tuple[float, int, int]:
        """Cumulative (worker busy seconds, bytes reduced, jobs) of the async RDMA worker."""
        b = ctypes.c_double(0.0)
        n = ctypes.c_ulonglong(0)
        j = ctypes.c_longlong(0)
        self._lib.silicon_rdma_async_stats(self._handle, ctypes.byref(b), ctypes.byref(n), ctypes.byref(j))
        return float(b.value), int(n.value), int(j.value)

    def all_sum_bf16_mx_async(self, x: Any, out: Any, scale: float = 1.0) -> tuple[int, Any]:
        """Submit async all-sum of evaluated BF16 MLX array `x` into evaluated BF16 MLX array `out`.

        Returns (ticket, keepalive).  Hold keepalive until `wait(ticket)` returns.
        """
        in_ptr, k_in = mx_buffer_ptr(x)
        out_ptr, k_out = mx_buffer_ptr(out)
        n = int(x.size)
        if int(out.size) < n:
            raise ValueError("output buffer too small")
        return self.submit_bf16_ptr(in_ptr, out_ptr, n, scale), (k_in, k_out)

    def bench_mlx_all_sum_us(
        self,
        n_bytes: int,
        dtype_code: int = DTYPE_BFLOAT16,
        warmup: int = 10,
        iters: int = 50,
    ) -> float:
        itemsize = DTYPE_ITEMSIZE[dtype_code]
        n_elems = max(1, n_bytes // itemsize)
        return float(
            self._lib.silicon_rdma_bench_mlx_all_sum_us(
                self._handle, n_elems, dtype_code, warmup, iters
            )
        )

    def verify_mlx_all_sum(
        self, n_bytes: int, dtype_code: int = DTYPE_BFLOAT16
    ) -> float:
        itemsize = DTYPE_ITEMSIZE[dtype_code]
        n_elems = max(1, n_bytes // itemsize)
        return float(
            self._lib.silicon_rdma_verify_mlx_all_sum(
                self._handle, n_elems, dtype_code
            )
        )

    def verify_mlx_all_gather(
        self, n_bytes: int, dtype_code: int = DTYPE_BFLOAT16
    ) -> int:
        itemsize = DTYPE_ITEMSIZE[dtype_code]
        n_elems = max(1, n_bytes // itemsize)
        return int(
            self._lib.silicon_rdma_verify_mlx_all_gather(
                self._handle, n_elems, dtype_code
            )
        )

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.silicon_rdma_free_group(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _fmt_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n // (1024 * 1024)}MB"
    if n >= 1024:
        return f"{n // 1024}KB"
    return f"{n}B"


def _bf16_bits_from_f32(f: Any) -> Any:
    """float32 numpy -> bf16 bit pattern (uint16) with round-to-nearest-even."""
    import numpy as np

    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    r = ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)
    return r


def _f32_from_bf16_bits(b: Any) -> Any:
    import numpy as np

    return (b.astype(np.uint32) << 16).view(np.float32)


def _rank_bf16_data(rank: int, n: int, tag: int) -> Any:
    import numpy as np

    rng = np.random.default_rng(1_000_003 * (rank + 1) + 7919 * tag + n)
    # Mixed magnitudes (incl. large exponent gaps) to exercise RNE rounding
    f = rng.standard_normal(n, dtype=np.float32) * np.exp2(rng.integers(-12, 12, size=n)).astype(np.float32)
    return _bf16_bits_from_f32(f)


def _expected_sum_bits(a: Any, b: Any, scale: float) -> Any:
    import numpy as np

    s = _f32_from_bf16_bits(a) + _f32_from_bf16_bits(b)
    if scale != 1.0:
        s = s * np.float32(scale)
    return _bf16_bits_from_f32(s)


def _ulp_diff(x: Any, y: Any) -> int:
    import numpy as np

    xi = x.astype(np.int32)
    yi = y.astype(np.int32)
    # map sign-magnitude to monotonic ints
    xm = np.where(xi & 0x8000, 0x8000 - (xi & 0x7FFF), 0x8000 + xi)
    ym = np.where(yi & 0x8000, 0x8000 - (yi & 0x7FFF), 0x8000 + yi)
    return int(np.max(np.abs(xm - ym))) if x.size else 0


def bulk_verify(grp: SiliconRDMAGroup) -> bool:
    """2-node parity gate: new pipelined/async bulk BF16 all-sum vs synchronous reference."""
    import numpy as np

    rank = grp.rank()
    peer = 1 - rank
    lib = grp._lib
    sizes = [
        1, 7, 2048, 8192 + 3, 150_001, 524_288, 2_000_003,
        16 * 1024 * 1024 + 11, 64 * 1024 * 1024 + 5,
        int(308.0 * 1024 * 1024) // 2, int(451.3 * 1024 * 1024) // 2,
    ]
    results = []
    all_ok = True
    for tag, n in enumerate(sizes):
        a = _rank_bf16_data(rank, n, tag)
        b = _rank_bf16_data(peer, n, tag)
        exp1 = _expected_sum_bits(a, b, 1.0) if rank == 0 else _expected_sum_bits(b, a, 1.0)
        exp_half = _expected_sum_bits(a, b, 0.5) if rank == 0 else _expected_sum_bits(b, a, 0.5)

        # (1) synchronous reference: existing Regime 1/2/3 all_sum_raw
        ref = np.empty_like(a)
        rc = lib.silicon_rdma_all_sum_raw(grp.handle, ctypes.c_void_p(a.ctypes.data), ctypes.c_void_p(ref.ctypes.data), n, DTYPE_BFLOAT16)
        assert rc == 0, rc
        # (2) new synchronous pipelined bulk (scale = 1)
        out_sync = np.empty_like(a)
        grp.all_sum_bf16_ptr(a.ctypes.data, out_sync.ctypes.data, n, 1.0)
        # (3) async fused-scale (0.5 = DDP mean) + (4) async in-place, both in flight together
        out_async = np.empty_like(a)
        inplace = a.copy()
        t1 = grp.submit_bf16_ptr(a.ctypes.data, out_async.ctypes.data, n, 0.5)
        t2 = grp.submit_bf16_ptr(inplace.ctypes.data, inplace.ctypes.data, n, 1.0)
        grp.wait(t2)
        grp.wait(t1)

        ulp_ref_vs_exact = _ulp_diff(ref, exp1)
        ulp_sync = _ulp_diff(out_sync, ref)
        ulp_async_half = _ulp_diff(out_async, exp_half)
        ulp_async_vs_ref_half = _ulp_diff(out_async, _expected_sum_bits(ref, np.zeros_like(ref), 0.5))
        ulp_inplace = _ulp_diff(inplace, ref)
        bit_exact = (ulp_sync == 0 and ulp_async_half == 0 and ulp_inplace == 0 and ulp_async_vs_ref_half == 0)
        ok = max(ulp_sync, ulp_async_half, ulp_inplace, ulp_async_vs_ref_half) <= 1
        all_ok = all_ok and ok
        results.append({
            "n_elems": n,
            "mib": round(2 * n / 1048576, 3),
            "ref_vs_exact_ulp": ulp_ref_vs_exact,
            "bulk_sync_vs_ref_ulp": ulp_sync,
            "async_scale0p5_vs_exact_ulp": ulp_async_half,
            "async_scale0p5_vs_ref_x0p5_ulp": ulp_async_vs_ref_half,
            "async_inplace_vs_ref_ulp": ulp_inplace,
            "bit_exact": bit_exact,
        })
    # (5) multi-bucket FIFO: 6 buckets in flight at once vs per-bucket reference
    n_b = [3_000_001, 12_582_912, 1_000, 40_000_000, 524_289, 8_388_608]
    ins = [_rank_bf16_data(rank, n, 100 + i) for i, n in enumerate(n_b)]
    outs = [np.empty_like(x) for x in ins]
    tickets = [grp.submit_bf16_ptr(x.ctypes.data, o.ctypes.data, x.size, 0.5) for x, o in zip(ins, outs)]
    for t in reversed(tickets):
        grp.wait(t)
    mb_ulp = 0
    for i, n in enumerate(n_b):
        pb = _rank_bf16_data(peer, n, 100 + i)
        e = _expected_sum_bits(ins[i], pb, 0.5) if rank == 0 else _expected_sum_bits(pb, ins[i], 0.5)
        mb_ulp = max(mb_ulp, _ulp_diff(outs[i], e))
    all_ok = all_ok and mb_ulp <= 1
    grp.barrier()
    payload = {"rank": rank, "ok": all_ok, "multi_bucket_fifo_max_ulp": mb_ulp, "cases": results}
    print("BULK_VERIFY_JSON:" + json.dumps(payload), flush=True)
    if rank == 0:
        print("[PASS]" if all_ok else "[FAIL]", "bulk/async BF16 all_sum parity", flush=True)
    return all_ok


def bulk_bench(grp: SiliconRDMAGroup, sizes_mib: list[float], iters: int = 8) -> dict:
    """Old (v3.0.0 trainer path / raw Regime 3) vs new (pipelined bulk + async) BF16 sweep."""
    import mlx.core as mx
    import numpy as np

    rank = grp.rank()
    lib = grp._lib
    n_rails = grp.num_rails()
    wire = {1: 9.29, 2: 18.60, 3: 27.71}.get(n_rails, round(9.24 * n_rails, 2))
    rows = []

    def timed(fn, n_iter: int) -> float:
        ts = []
        for _ in range(2):
            grp.barrier()
            fn()
        for _ in range(n_iter):
            grp.barrier()
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        ts.sort()
        return ts[len(ts) // 2]

    for mib in sizes_mib:
        n = int(mib * 1048576) // 2
        n_bytes = 2 * n
        packed = (mx.random.normal((n,)) * 1e-2).astype(mx.bfloat16)
        mx.eval(packed)

        # OLD-A: exact v3.0.0 distributed_trainer.all_reduce_grads_bucketed RDMA region
        def old_trainer_path():
            np_in = np.array(packed.view(mx.uint16), copy=False)
            np_in = np.ascontiguousarray(np_in)
            np_out = np.empty_like(np_in)
            rc = lib.silicon_rdma_all_sum_raw(grp.handle, np_in.ctypes.data_as(ctypes.c_void_p), np_out.ctypes.data_as(ctypes.c_void_p), n, DTYPE_BFLOAT16)
            assert rc == 0
            red = mx.array(np_out).view(mx.bfloat16) * 0.5
            mx.eval(red)

        # OLD-B: raw Regime 3 sync all_sum on warm preallocated buffers (C-level ceiling of old path)
        a_np = np.asarray(memoryview(packed.view(mx.uint16)))
        o_np = np.empty_like(a_np)
        o_np[:] = 0

        def old_raw_prealloc():
            rc = lib.silicon_rdma_all_sum_raw(grp.handle, ctypes.c_void_p(a_np.ctypes.data), ctypes.c_void_p(o_np.ctypes.data), n, DTYPE_BFLOAT16)
            assert rc == 0

        # NEW: pipelined bulk BF16 with fused 0.5 scale straight into a persistent MLX buffer
        out_mx = mx.zeros((n,), dtype=mx.bfloat16)
        mx.eval(out_mx)
        in_ptr, k1 = mx_buffer_ptr(packed)
        out_ptr, k2 = mx_buffer_ptr(out_mx)

        def new_bulk_sync():
            grp.all_sum_bf16_ptr(in_ptr, out_ptr, n, 0.5)

        def new_async_submit_wait():
            grp.wait(grp.submit_bf16_ptr(in_ptr, out_ptr, n, 0.5))

        # NEW async 4-bucket pipeline (DDP bucketing): 4 submits back-to-back, then wait
        q = n // 4
        q -= q % 32
        bounds = [(i * q, (q if i < 3 else n - 3 * q)) for i in range(4)]

        def new_async_4bucket():
            ts = [grp.submit_bf16_ptr(in_ptr + 2 * o, out_ptr + 2 * o, c, 0.5) for o, c in bounds]
            for t in ts:
                grp.wait(t)

        n_it = iters if mib <= 160 else max(4, iters // 2)
        res = {"size_mib": round(mib, 2), "bytes": n_bytes}
        for name, fn in (
            ("old_v300_trainer_path", old_trainer_path),
            ("old_regime3_raw_prealloc", old_raw_prealloc),
            ("new_bulk_sync_fused_scale", new_bulk_sync),
            ("new_async_submit_wait", new_async_submit_wait),
            ("new_async_4bucket", new_async_4bucket),
        ):
            sec = timed(fn, n_it)
            gbs = n_bytes / sec / 1e9
            res[name] = {
                "ms": round(sec * 1e3, 3),
                "gbs": round(gbs, 2),
                "pct_of_wire": round(100 * gbs / wire, 1),
                "pct_of_27p71_wire": round(100 * gbs / 27.71, 1),
            }
        # correctness spot-check of the persistent MLX output buffer
        grp.all_sum_bf16_ptr(in_ptr, out_ptr, n, 0.5)
        ref = (mx.array(o_np).view(mx.bfloat16) * 0.5)
        res["new_vs_old_max_abs_diff"] = float(mx.max(mx.abs(out_mx.astype(mx.float32) - ref.astype(mx.float32))).item())
        rows.append(res)
        if rank == 0:
            print(
                f"{mib:7.1f} MiB | old trainer {res['old_v300_trainer_path']['gbs']:6.2f} | old raw {res['old_regime3_raw_prealloc']['gbs']:6.2f} | "
                f"new sync {res['new_bulk_sync_fused_scale']['gbs']:6.2f} | async {res['new_async_submit_wait']['gbs']:6.2f} | "
                f"async4 {res['new_async_4bucket']['gbs']:6.2f} GB/s | diff={res['new_vs_old_max_abs_diff']}",
                flush=True,
            )
        del k1, k2, packed, out_mx
    payload = {"rank": rank, "num_rails": n_rails, "wire_ceiling_gbs": wire, "rows": rows}
    print("BULK_BENCH_JSON:" + json.dumps(payload), flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Silicon 3-Rail RDMA verify & benchmark")
    ap.add_argument("--verify", action="store_true", help="Run bit-exactness verification")
    ap.add_argument("--bench", action="store_true", help="Run latency/bandwidth sweep")
    ap.add_argument("--dtype", choices=["bf16", "fp32", "fp16"], default="bf16")
    ap.add_argument("--r1-max", type=int, default=16 * 1024)
    ap.add_argument("--r2-max", type=int, default=256 * 1024)
    ap.add_argument("--chunk", type=int, default=256 * 1024)
    ap.add_argument("--zero-copy", action="store_true")
    ap.add_argument("--devices", type=str, default=None)
    ap.add_argument("--bulk-verify", action="store_true", help="2-node bulk/async BF16 parity gate")
    ap.add_argument("--bulk-bench", action="store_true", help="2-node bulk BF16 old-vs-new sweep")
    ap.add_argument("--bulk-chunk", type=int, default=0, help="bulk path chunk bytes (0 = default)")
    ap.add_argument("--bulk-sizes-mib", type=str, default="32,128,308,451.3")
    ap.add_argument("--bulk-iters", type=int, default=8)
    args = ap.parse_args()

    dtype_map = {
        "fp32": DTYPE_FLOAT32,
        "bf16": DTYPE_BFLOAT16,
        "fp16": DTYPE_FLOAT16,
    }
    dtype_code = dtype_map[args.dtype]

    grp = SiliconRDMAGroup(strict=True, devices=args.devices)
    grp.configure(
        regime1_max_bytes=args.r1_max,
        regime2_max_bytes=args.r2_max,
        chunk_bytes=args.chunk,
        zero_copy=args.zero_copy,
    )
    rank = grp.rank()

    if rank == 0:
        print(
            f"[silicon_rdma] rank={rank}/{grp.size()} rails={grp.num_rails()} "
            f"r1_max={_fmt_size(args.r1_max)} r2_max={_fmt_size(args.r2_max)} "
            f"chunk={_fmt_size(args.chunk)} zc={int(args.zero_copy)} dtype={args.dtype}",
            flush=True,
        )

    sizes = [
        4 * 1024,
        16 * 1024,
        24 * 1024,
        32 * 1024,
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1 * 1024 * 1024,
        4 * 1024 * 1024,
        16 * 1024 * 1024,
        64 * 1024 * 1024,
        256 * 1024 * 1024,
    ]

    if args.verify:
        for dt_name, dt_code in [("bf16", DTYPE_BFLOAT16), ("fp32", DTYPE_FLOAT32)]:
            for sz in [
                4 * 1024,
                16 * 1024,
                64 * 1024,
                256 * 1024,
                1024 * 1024,
                16 * 1024 * 1024,
                68 * 1024 * 1024,
            ]:
                err = grp.verify_mlx_all_sum(sz, dt_code)
                ag_rc = grp.verify_mlx_all_gather(sz, dt_code)
                if err != 0.0 or ag_rc != 0:
                    print(
                        f"[FAIL] rank={rank} {dt_name} {_fmt_size(sz)}: all_sum_err={err}, ag_rc={ag_rc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    grp.close()
                    return 1
        if rank == 0:
            print("[PASS] Bit-exact all_sum & all_gather parity across BF16 & FP32 (4KB..68MB, all 4 regimes)!", flush=True)

    if args.bench:
        if rank == 0:
            print(f"{'Size':>8} | {'Median (us)':>12} | {'AlgBW (GB/s)':>12} | {'Wire (Gbps)':>12}", flush=True)
            print("-" * 54, flush=True)
        for sz in sizes:
            if sz <= 256 * 1024:
                warmup, iters = 30, 150
            elif sz <= 4 * 1024 * 1024:
                warmup, iters = 15, 60
            elif sz <= 64 * 1024 * 1024:
                warmup, iters = 5, 20
            else:
                warmup, iters = 3, 10
            us = grp.bench_mlx_all_sum_us(sz, dtype_code, warmup=warmup, iters=iters)
            gbps = (sz / 1e9) / (us / 1e6) if us > 0 else 0.0
            wire_gbps = gbps * 8.0
            if rank == 0:
                print(
                    f"{_fmt_size(sz):>8} | {us:12.2f} | {gbps:12.2f} | {wire_gbps:12.2f}",
                    flush=True,
                )

    if args.bulk_chunk:
        grp.configure_bulk(args.bulk_chunk)
    if args.bulk_verify:
        ok = bulk_verify(grp)
        if not ok:
            grp.close()
            return 1
    if args.bulk_bench:
        sizes_mib = [float(s) for s in args.bulk_sizes_mib.split(",") if s.strip()]
        bulk_bench(grp, sizes_mib, iters=args.bulk_iters)

    grp.barrier()
    grp.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
