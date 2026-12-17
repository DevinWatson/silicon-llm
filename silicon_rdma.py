"""Lock-Free 3-Rail Thunderbolt 5 RDMA MLX Distributed Group (`libsilicon_rdma.dylib`).

Exposes `SiliconRDMAGroup` with `.handle` (`ctypes.c_void_p`) pointing to a
heap-allocated `mlx::core::distributed::Group` backed by `Silicon3RailGroupImpl`.
Can be passed directly into `NativeSiliconEngine` (`libsilicon_engine.dylib`) or
used standalone for collective verification and benchmarking.
"""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import sys
import time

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

    return lib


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

    grp.barrier()
    grp.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
