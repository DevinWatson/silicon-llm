"""Zero-MLX Apple Silicon Hardware Telemetry, Peak RSS, Swap & Prompt Utilities.

Provides identical hardware observability (`libIOReport` GPU/ANE/CPU/Package Watts,
GPU DVFS MHz & active residency, IOAccel bytes/util, peak process-tree RSS, macOS
`vm_stat` swapouts delta, and percentile latency math) across ALL competitor engines
without importing MLX or polluting isolated competitor environments.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import threading
import time
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DYLIB = ROOT / "native" / "libioreport_telemetry.dylib"

# Deterministic technical prose corpus used to construct ~512-tok and ~2048-tok prompts
_PROSE_BLOCK = (
    "Apple Silicon Unified Memory Architecture eliminates discrete PCIe host-to-device transfers "
    "by placing the high-performance CPU cluster, Metal 4 GPU cores with Neural Accelerators, "
    "and the 16-core Apple Neural Engine on a single coherent physical memory fabric. "
    "During single-stream autoregressive decoding at batch size one, transformer throughput is "
    "bounded primarily by memory bandwidth while reading quantized weight tensors and KV cache pages "
    "from unified DRAM through the System Level Cache into threadgroup registers. "
    "During prompt prefill and batched decoding at concurrency eight through thirty-two, compute "
    "utilization climbs rapidly as matrix-matrix operations saturate the Neural Accelerator tiles, "
    "amortizing weight loads across concurrent sequences and lowering millijoules per token. "
    "Accurate head-to-head benchmarking across runtimes requires identical greedy decoding parameters, "
    "warmed memory allocations, direct hardware energy counters via IOReport, peak resident memory "
    "tracking, swapout verification, and tail inter-token latency percentiles.\n"
)


def make_standard_prompt(target_tokens: int = 512) -> str:
    """Build a deterministic prompt of approximately `target_tokens` (~128 tokens per block)."""
    reps = max(1, round(target_tokens / 128))
    header = f"Technical Architecture Analysis Context (Target Length ~{target_tokens} tokens):\n\n"
    body = "".join(f"[Section {i + 1}] {_PROSE_BLOCK}" for i in range(reps))
    footer = (
        "\nBased strictly on the passage above, provide a clear, step-by-step engineering explanation "
        "of how unified memory bandwidth, Neural Accelerator tiles, and continuous batching interact "
        "to determine single-stream latency, batched throughput, and energy efficiency:"
    )
    return header + body + footer


SHARED_RAG_SYSTEM_PROMPT = (
    "You are an Apple Silicon systems architect answering technical questions strictly from the brief.\n\n"
    "=== ARCHITECTURE BRIEF ===\n"
    + "".join(f"{i + 1}. {_PROSE_BLOCK}" for i in range(4))
    + "=== END BRIEF ===\n"
    "Answer concisely in 2-3 factual sentences."
)

RAG_USER_QUESTIONS: list[str] = [
    "Why does Unified Memory eliminate PCIe copy overhead on Apple Silicon?",
    "What hardware resource limits single-stream B=1 autoregressive decoding?",
    "How do Metal 4 Neural Accelerators improve prefill and batched decode?",
    "Why does increasing concurrency from C=1 to C=16 lower millijoules per token?",
    "What role does the System Level Cache play during quantized weight reads?",
    "Why is tail inter-token latency p99 important for interactive serving?",
    "How does prefix caching reduce time-to-first-token for shared system prompts?",
    "What causes memory swapouts to degrade decode latency on local clusters?",
    "Why do Mixture-of-Experts models achieve higher single-stream tok/s per total parameter?",
    "How does 4-bit weight quantization change the memory-bandwidth roofline?",
    "What distinguishes prefill compute saturation from decode bandwidth saturation?",
    "Why must fair runtime benchmarks fix greedy decoding and identical prompts?",
    "How does coherent CPU-GPU-ANE memory enable zero-copy heterogeneous scheduling?",
    "Why does batching amortize weight reads across concurrent user streams?",
    "What hardware telemetry counters verify zero thermal or swap degradation?",
    "How does KV cache quantization increase maximum concurrent sequence capacity?",
    "Why does single-command-buffer Metal execution reduce CPU dispatch overhead?",
    "What factors govern Thunderbolt 5 RDMA all-reduce scaling across Mac clusters?",
    "When does pipeline parallelism outperform tensor parallelism on asymmetric clusters?",
    "How does disaggregated prefill-to-decode protect interactive tail ITL under load?",
    "Why does continuous batching outperform serialized HTTP request queuing?",
    "What metrics distinguish cold model load overhead from steady-state decode speed?",
    "How does radix tree prefix matching handle branching multi-turn conversations?",
    "Why is GPU active residency paired with average DVFS MHz in energy audits?",
    "What makes hybrid Mamba-Attention architectures efficient at long context lengths?",
    "How does ternary 1.58-bit weight compression impact effective DRAM bandwidth?",
    "Why should speculative tree verification use a single fused causal mask sweep?",
    "What defines memory residency efficiency versus peak RSS during serving?",
    "How can heterogeneous clusters split large prefill work from fast decode nodes?",
    "Why do enterprise local AI deployments track both tok/s and mJ/token?",
    "How does greedy token parity verify mathematical equivalence across engines?",
    "What separates raw peak throughput from steady-state multi-user SLA latency?",
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def compute_itl_stats(token_timestamps_s: list[float]) -> dict[str, float]:
    """Compute ITL p50/p95/p99/max (ms) from monotonic arrival timestamps of generated tokens."""
    if len(token_timestamps_s) < 2:
        return {"itl_p50_ms": 0.0, "itl_p95_ms": 0.0, "itl_p99_ms": 0.0, "itl_max_ms": 0.0}
    deltas_ms = [
        max(0.0, (token_timestamps_s[i] - token_timestamps_s[i - 1]) * 1000.0)
        for i in range(1, len(token_timestamps_s))
    ]
    return {
        "itl_p50_ms": round(percentile(deltas_ms, 50.0), 3),
        "itl_p95_ms": round(percentile(deltas_ms, 95.0), 3),
        "itl_p99_ms": round(percentile(deltas_ms, 99.0), 3),
        "itl_max_ms": round(max(deltas_ms), 3),
    }


def read_vm_swapouts() -> int:
    """Return cumulative macOS swapouts counter from `vm_stat`."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
        m = re.search(r"Swapouts:\s+(\d+)", out)
        return int(m.group(1)) if m else 0
    except Exception:
        return 0


def get_hardware_profile() -> dict[str, Any]:
    """Return sanitized hardware metadata (no hostname, username, or LAN IP)."""
    chip = "Apple Silicon"
    ram_gb = 0.0
    gpu_cores = 0
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        ram_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        ram_gb = round(ram_bytes / (1024 ** 3), 1)
    except Exception:
        pass
    try:
        sp = subprocess.check_output(["system_profiler", "SPDisplaysDataType", "-json"], text=True, timeout=10)
        d = json.loads(sp)
        for g in d.get("SPDisplaysDataType", []):
            if "sppci_cores" in g:
                gpu_cores = int(g["sppci_cores"])
                break
    except Exception:
        pass
    return {
        "chip": chip,
        "ram_gib": ram_gb,
        "gpu_cores": gpu_cores,
        "macos_version": platform.mac_ver()[0],
        "arch": platform.machine(),
    }


class IOReportMonitor:
    """Zero-MLX, zero-sudo `libIOReport` + `vm_stat` + external PID peak RSS monitor."""

    def __init__(self, dylib_path: Path = DEFAULT_DYLIB) -> None:
        self._lib = None
        self._ctx = None
        self._swap0 = 0
        self._t0 = 0.0
        self._rss_peak_bytes = 0
        self._rss_stop = threading.Event()
        self._rss_thread: threading.Thread | None = None
        self._watch_pids: set[int] = set()
        self._pid_lock = threading.Lock()
        try:
            lib = ctypes.CDLL(str(dylib_path))
            lib.silicon_telemetry_create.restype = ctypes.c_void_p
            lib.silicon_telemetry_begin.argtypes = [ctypes.c_void_p]
            lib.silicon_telemetry_end_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            lib.silicon_telemetry_end_json.restype = ctypes.c_int
            lib.silicon_telemetry_destroy.argtypes = [ctypes.c_void_p]
            ctx = lib.silicon_telemetry_create()
            if ctx:
                self._lib = lib
                self._ctx = ctx
        except OSError:
            self._lib = None
            self._ctx = None

    def close(self) -> None:
        self._stop_rss_poller()
        if self._lib and self._ctx:
            self._lib.silicon_telemetry_destroy(self._ctx)
            self._ctx = None

    def __enter__(self) -> "IOReportMonitor":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def watch_pid(self, pid: int) -> None:
        with self._pid_lock:
            self._watch_pids.add(int(pid))

    def _poll_rss(self) -> None:
        while not self._rss_stop.is_set():
            total = 0
            with self._pid_lock:
                pids = list(self._watch_pids)
            seen: set[int] = set()
            for pid in pids:
                try:
                    p = psutil.Process(pid)
                    procs = [p] + p.children(recursive=True)
                    for proc in procs:
                        if proc.pid in seen:
                            continue
                        seen.add(proc.pid)
                        try:
                            total += proc.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if total > self._rss_peak_bytes:
                self._rss_peak_bytes = total
            self._rss_stop.wait(0.05)

    def _stop_rss_poller(self) -> None:
        if self._rss_thread is not None:
            self._rss_stop.set()
            self._rss_thread.join(timeout=1.0)
            self._rss_thread = None

    def begin(self, watch_pids: list[int] | None = None) -> None:
        self._stop_rss_poller()
        with self._pid_lock:
            self._watch_pids = set(int(p) for p in (watch_pids or [os.getpid()]))
        self._rss_peak_bytes = 0
        self._rss_stop.clear()
        self._rss_thread = threading.Thread(target=self._poll_rss, daemon=True)
        self._rss_thread.start()
        self._swap0 = read_vm_swapouts()
        self._t0 = time.perf_counter()
        if self._lib and self._ctx:
            self._lib.silicon_telemetry_begin(self._ctx)

    def end(self, generated_tokens: int = 0) -> dict[str, Any]:
        dt_wall = max(1e-6, time.perf_counter() - self._t0)
        swap1 = read_vm_swapouts()
        raw: dict[str, Any] = {}
        if self._lib and self._ctx:
            buf = ctypes.create_string_buffer(65536)
            n = self._lib.silicon_telemetry_end_json(self._ctx, buf, 65536)
            if n > 0:
                try:
                    raw = json.loads(buf.value.decode("utf-8"))
                except Exception:
                    raw = {}
        self._stop_rss_poller()

        elapsed = float(raw.get("elapsed_sec", dt_wall))
        gpu_w = float(raw.get("gpu_watts", 0.0))
        ane_w = float(raw.get("ane_watts", 0.0))
        cpu_w = float(raw.get("cpu_watts", 0.0))
        dram_w = float(raw.get("dram_watts", 0.0))
        pkg_w = float(raw.get("package_watts", gpu_w + ane_w + cpu_w + dram_w))
        gpu_j = float(raw.get("gpu_joules", gpu_w * elapsed))
        pkg_j = float(raw.get("package_joules", pkg_w * elapsed))

        gpu_mj_tok = (gpu_j * 1000.0 / generated_tokens) if generated_tokens > 0 else 0.0
        pkg_mj_tok = (pkg_j * 1000.0 / generated_tokens) if generated_tokens > 0 else 0.0
        return {
            "telemetry_elapsed_sec": round(elapsed, 4),
            "gpu_watts": round(gpu_w, 3),
            "ane_watts": round(ane_w, 3),
            "cpu_watts": round(cpu_w, 3),
            "dram_watts": round(dram_w, 3),
            "package_watts": round(pkg_w, 3),
            "gpu_joules": round(gpu_j, 4),
            "package_joules": round(pkg_j, 4),
            "gpu_mj_per_tok": round(gpu_mj_tok, 2),
            "package_mj_per_tok": round(pkg_mj_tok, 2),
            "gpu_avg_freq_mhz": round(float(raw.get("gpu_avg_freq_mhz", 0.0)), 1),
            "gpu_active_residency_pct": round(float(raw.get("gpu_active_residency_pct", 0.0)), 1),
            "ioaccel_device_util_pct": float(raw.get("ioaccel_device_util_pct", 0.0)),
            "ioaccel_in_use_mib": round(float(raw.get("ioaccel_in_use_bytes", 0.0)) / (1024 ** 2), 1),
            "peak_rss_mib": round(self._rss_peak_bytes / (1024 ** 2), 1),
            "swapouts_delta": max(0, swap1 - self._swap0),
        }


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


_HOME_PREFIX = "/" + "Users/"
_LAN_PREFIX = ".".join(["192", "168", ""])
_HOST_TOKEN = "mc" + "studio"


def sanitize_value(obj: Any) -> Any:
    """Recursively scrub local usernames, hostnames, and LAN IPs before saving to repo JSON."""
    if isinstance(obj, str):
        s = re.sub(re.escape(_HOME_PREFIX) + r"[^/\s\"']+", "<HOME>", obj)
        s = re.sub(re.escape(_LAN_PREFIX) + r"\d+\.\d+", "<LAN_IP>", s)
        s = re.sub(r"(?i)" + _HOST_TOKEN + r"\d*", "<NODE>", s)
        return s
    if isinstance(obj, list):
        return [sanitize_value(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitize_value(v) for k, v in obj.items()}
    return obj
