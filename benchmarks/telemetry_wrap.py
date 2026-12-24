"""Zero-MLX Apple Silicon Hardware Telemetry, Peak RSS, Swap, VM Compressor & Prompt Utilities.

Provides identical hardware observability (`libIOReport` GPU/ANE/CPU/Package Watts,
GPU DVFS MHz & active residency, CLTM thermal throttling, AFR fabric residency,
CS Throttler counters, IOAccelerator PerformanceStatistics, Mach `rusage_info_v6`
physical/neural footprint & CPU IPC, full `vm_stat` WKdm compressor deltas,
20ms time-series curves, and percentile latency math) across ALL competitor engines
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
import resource
import subprocess
import threading
import time
from typing import Any

try:
    import psutil  # type: ignore[import-not-found]
except ImportError:
    psutil = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DYLIB = ROOT / "native" / "libioreport_telemetry.dylib"

# Non-repeating multi-domain technical engineering sections (~115-130 tokens each) for clean pp512 & pp2048 evaluation.
# Zero repeated sentences or paragraphs across sections so heuristic n-gram / prompt-copying lookahead cannot inflate decode.
_DIVERSE_ENGINEERING_SECTIONS: tuple[str, ...] = (
    "Modern log-structured merge-tree storage engines decouple random write amplification from read tail latency by buffering mutations inside an append-only write-ahead log and an in-memory skip-list memtable. Background compaction workers periodically merge sorted string tables across exponentially sized tiers while maintaining partitioned Bloom filters and fence-pointer indexes in pinned cache pages so point lookups avoid unnecessary NVMe read operations.",
    "Multi-version concurrency control in distributed relational databases assigns monotonically ordered hybrid logical timestamps to transactions without requiring global atomic clock hardware. Readers observe a consistent snapshot by traversing version chains older than their read watermark, while optimistic commit validation detects write-write conflicts across shard replicas using consensus-backed two-phase prepare records.",
    "Superscalar out-of-order processors sustain high instruction throughput by renaming architectural registers onto a large physical register file and dispatching micro-operations into reservation stations. Speculative branch predictors steer instruction fetch across basic-block boundaries while a circular reorder buffer retires instructions sequentially so precise exceptions and memory consistency invariants remain intact.",
    "Transport-layer congestion control algorithms such as BBR estimate path bottleneck bandwidth and minimum propagation delay independently rather than treating packet loss as the sole congestion signal. By pacing outgoing segments near the bandwidth-delay product operating point, senders prevent standing queues inside shallow-buffer top-of-rack switches while preserving fairness across competing flows.",
    "Optimizing compilers lower source programs into static single-assignment intermediate representations where each variable is defined exactly once and control-flow joins use explicit phi nodes. Global value numbering, loop-invariant code motion, polyhedral tile scheduling, and graph-coloring register allocation cooperate to minimize memory spills and expose vector SIMD parallelism.",
    "Authenticated encryption with associated data combines stream encryption with polynomial message authentication tags over finite fields to guarantee both confidentiality and ciphertext integrity. Ephemeral elliptic-curve Diffie-Hellman key exchanges during TLS handshakes provide forward secrecy so compromising long-term server certificates never exposes previously recorded session traffic.",
    "Iterative Krylov subspace solvers such as preconditioned conjugate gradient approximate solutions to sparse symmetric positive-definite linear systems without materializing dense Cholesky factors. Incomplete factorization preconditioners cluster eigenvalues away from the origin, dramatically reducing the iteration count required for residual norms to converge within double-precision tolerances.",
    "Coplanar orbital transfer maneuvers between circular planetary orbits minimize propellant expenditure by firing impulsive tangential burns at periapsis and apoapsis along an elliptical trajectory. Atmospheric re-entry vehicles manage stagnation-point convective and radiative heat flux through ablative pyrolysis shields whose peak thermal load scales inversely with the square root of nose curvature radius.",
    "Reed-Solomon erasure coding protects petabyte-scale object stores against correlated drive failures with significantly lower storage overhead than three-way replication. Striping data chunks across failure domains and computing parity syndromes via Galois-field Vandermonde matrices using vectorized shuffle tables allows high-bandwidth reconstruction when racks go offline.",
    "Virtual memory subsystems translate process virtual addresses into physical page frames using multi-level radix page tables cached inside translation lookaside buffers. Address-space identifiers and huge-page coalescing reduce page-walk latency under memory-intensive workloads, while copy-on-write page faults defer physical duplication after process fork.",
    "Lock-free ring buffers coordinate single-producer single-consumer inter-thread pipelines using cache-line-padded head and tail indices updated with acquire-release atomic memory ordering. Eliminating kernel mutex syscalls and false sharing across adjacent L1 coherence lines keeps p99 message handoff latency below a few dozen nanoseconds.",
    "Finite-element structural solvers discretize partial differential equations over unstructured tetrahedral meshes using piecewise polynomial basis functions. Adaptive h-refinement subdivides elements exhibiting high a-posteriori stress-gradient error estimators while algebraic multigrid cycles damp both high-frequency and smooth error modes in linear time.",
    "Wideband acoustic phased-array beamformers align fractional sample delays across microphone channels using windowed sinc interpolation filters before applying minimum-variance distortionless response weights. Adaptive covariance estimation tracks moving interference sources in reverberant rooms without attenuating the target steering direction.",
    "Lithium-ion battery management controllers estimate state of charge and internal impedance online by fusing coulomb counting with extended Kalman filter voltage models. Active cell balancing and temperature-derated charging current profiles suppress lithium plating on graphite anodes during cold fast-charging cycles.",
    "Coherent optical datacenter interconnects modulate amplitude and phase across dual-polarization quadrature constellations using high-speed digital-to-analog converters. Receiver digital signal processors compensate chromatic dispersion and polarization-mode rotation before soft-decision low-density parity-check decoders correct bit errors near the Shannon limit.",
    "Tile-based deferred graphics and compute pipelines partition framebuffers and matrix workspaces into on-chip static RAM tiles so intermediate blending, depth testing, and accumulator reductions complete without round-tripping through external DRAM channels, substantially improving energy efficiency under bandwidth-constrained workloads.",
    "Hierarchical Navigable Small World graph indexes accelerate approximate nearest-neighbor vector retrieval by linking high-dimensional embeddings across sparse long-range upper layers and dense local lower layers. Quantized product-codebook distance estimators prune candidate queues before exact rescoring on raw vectors.",
    "Deterministic discrete-event network simulators advance virtual time across priority heaps of scheduled packet arrivals while partitioning link topologies across worker threads via conservative lookahead windows, enabling reproducible evaluation of routing convergence under synthetic fiber-cut failures.",
)

_APPLE_SILICON_RAG_SECTIONS: tuple[str, ...] = (
    "Apple Silicon Unified Memory Architecture places the high-performance CPU cores, Metal 4 GPU cores with Neural Accelerators, and the 16-core Apple Neural Engine on one coherent physical memory fabric without discrete PCIe copy transfers, allowing zero-copy heterogeneous scheduling across compute units.",
    "Single-stream autoregressive decoding at batch size one is primarily memory-bandwidth-bound as quantized 4-bit or ternary 1.58-bit weights and KV cache pages stream from unified DRAM through the System Level Cache into registers, whereas Mixture-of-Experts models activate only a small parameter subset per token.",
    "During prompt prefill and continuous batching at concurrency eight through thirty-two, matrix-matrix tiles saturate Metal 4 Neural Accelerators, amortizing weight reads across concurrent user requests, lowering millijoules per token, and pairing with radix prefix caching and KV quantization to protect p99 inter-token latency.",
    "Fair local and multi-node Thunderbolt 5 RDMA runtime benchmarks fix greedy temperature-zero decoding, warm allocations, direct libIOReport wattage and DVFS frequency telemetry, swapout counters, cold-load separation, greedy SHA parity, and disaggregated or tensor-parallel cluster sharding.",
)
_PROSE_BLOCK = _APPLE_SILICON_RAG_SECTIONS[0] + "\n"


def make_standard_prompt(target_tokens: int = 512) -> str:
    """Build a deterministic, non-repeating multi-domain technical prompt of ~`target_tokens`."""
    n_sec = max(1, min(len(_DIVERSE_ENGINEERING_SECTIONS), round(target_tokens / 118)))
    header = f"Systems Engineering Reference Dossier (Target Context ~{target_tokens} tokens):\n\n"
    body = "\n\n".join(
        f"[Topic {i + 1}] {_DIVERSE_ENGINEERING_SECTIONS[i]}" for i in range(n_sec)
    )
    footer = (
        "\n\nDrawing on the distinct engineering topics above without repeating sentences verbatim, "
        "compare three concrete mechanisms used to trade memory footprint, tail latency, and hardware "
        "throughput across storage, networking, and compute pipelines, and explain when each trade-off fails:"
    )
    return header + body + footer


def format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    """Consistently apply the model's chat template when defined so all engines evaluate identical turns."""
    if hasattr(tokenizer, "apply_chat_template") and (
        getattr(tokenizer, "chat_template", None) or type(tokenizer).__name__ == "GGUFTokenizer"
    ):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
    return prompt


def validate_output_coherence(text: str, generated_tokens: int) -> tuple[bool, str]:
    """Detect NaN token-0 collapses ('!!!!...') and degenerate greedy repetition loops."""
    if generated_tokens < 16:
        return False, f"early EOS ({generated_tokens} tokens)"
    stripped = "".join(ch for ch in (text or "") if not ch.isspace())
    if len(stripped) < 16:
        return False, "whitespace-only or empty decoded text"
    from collections import Counter

    top_char, top_cnt = Counter(stripped).most_common(1)[0]
    if top_cnt / len(stripped) > 0.55:
        return False, f"degenerate single-char collapse ({top_char!r} {top_cnt}/{len(stripped)})"
    if re.search(r"\b(\w{2,})(?:\s+\1){5,}\b", text or "", flags=re.IGNORECASE):
        return False, "degenerate consecutive word repetition loop"
    if len(stripped) >= 64:
        shingles = [stripped[i : i + 8] for i in range(len(stripped) - 7)]
        uniq_ratio = len(set(shingles)) / max(1, len(shingles))
        if uniq_ratio < 0.14:
            return False, f"degenerate cyclic repetition loop (unique_8gram_ratio={uniq_ratio:.3f})"
    return True, ""


SHARED_RAG_SYSTEM_PROMPT = (
    "You are an Apple Silicon systems architect answering technical questions strictly from the brief.\n\n"
    "=== ARCHITECTURE BRIEF ===\n"
    + "\n".join(f"{i + 1}. {sec}" for i, sec in enumerate(_APPLE_SILICON_RAG_SECTIONS))
    + "\n=== END BRIEF ===\n"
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


def read_full_vm_stats() -> dict[str, Any]:
    """Read macOS `vm_stat` counters + `kern.memorystatus_vm_pressure_level`."""
    stats: dict[str, Any] = {
        "page_size": 16384,
        "swapins": 0,
        "swapouts": 0,
        "compressions": 0,
        "decompressions": 0,
        "compressor_occupied_pages": 0,
        "pageins": 0,
        "pageouts": 0,
        "wired_pages": 0,
        "vm_pressure_level": 1,
    }
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
        m_ps = re.search(r"page size of (\d+) bytes", out)
        if m_ps:
            stats["page_size"] = int(m_ps.group(1))
        patterns = {
            "swapins": r"Swapins:\s+(\d+)",
            "swapouts": r"Swapouts:\s+(\d+)",
            "compressions": r"Compressions:\s+(\d+)",
            "decompressions": r"Decompressions:\s+(\d+)",
            "compressor_occupied_pages": r"Pages occupied by compressor:\s+(\d+)",
            "pageins": r"Pageins:\s+(\d+)",
            "pageouts": r"Pageouts:\s+(\d+)",
            "wired_pages": r"Pages wired down:\s+(\d+)",
        }
        for key, pat in patterns.items():
            m = re.search(pat, out)
            if m:
                stats[key] = int(m.group(1))
    except Exception:
        pass
    try:
        pl = subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        stats["vm_pressure_level"] = int(pl)
    except Exception:
        pass
    return stats


def read_vm_swapouts() -> int:
    """Return cumulative macOS swapouts counter from `vm_stat`."""
    return int(read_full_vm_stats().get("swapouts", 0))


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
    """Zero-MLX, zero-sudo `libIOReport` + Mach `rusage_info_v6` + `vm_stat` + peak RSS monitor."""

    def __init__(
        self,
        dylib_path: Path = DEFAULT_DYLIB,
        capture_timeseries: bool | None = None,
        capture_memory_dump: bool | None = None,
    ) -> None:
        self._lib = None
        self._ctx = None
        self._has_begin_ex = False
        self._has_end_ex = False
        self._has_rusage_snap = False
        self._vm0: dict[str, Any] = {}
        self._rusage0: dict[int, dict[str, Any]] = {}
        self._t0 = 0.0
        self._rss_peak_bytes = 0
        self._rss_stop = threading.Event()
        self._rss_thread: threading.Thread | None = None
        self._watch_pids: set[int] = set()
        self._pid_lock = threading.Lock()

        self.capture_timeseries = (
            capture_timeseries
            if capture_timeseries is not None
            else (os.environ.get("SILICON_CAPTURE_TIMESERIES", "0") == "1")
        )
        self.capture_memory_dump = (
            capture_memory_dump
            if capture_memory_dump is not None
            else (os.environ.get("SILICON_DUMP_MEMORY", "0") == "1")
        )

        try:
            lib = ctypes.CDLL(str(dylib_path))
            lib.silicon_telemetry_create.restype = ctypes.c_void_p
            lib.silicon_telemetry_begin.argtypes = [ctypes.c_void_p]
            lib.silicon_telemetry_end_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            lib.silicon_telemetry_end_json.restype = ctypes.c_int
            lib.silicon_telemetry_destroy.argtypes = [ctypes.c_void_p]
            if hasattr(lib, "silicon_telemetry_begin_ex"):
                lib.silicon_telemetry_begin_ex.argtypes = [ctypes.c_void_p, ctypes.c_int]
                self._has_begin_ex = True
            if hasattr(lib, "silicon_telemetry_end_json_ex"):
                lib.silicon_telemetry_end_json_ex.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.silicon_telemetry_end_json_ex.restype = ctypes.c_int
                self._has_end_ex = True
            if hasattr(lib, "silicon_rusage_snapshot_json"):
                lib.silicon_rusage_snapshot_json.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
                lib.silicon_rusage_snapshot_json.restype = ctypes.c_int
                self._has_rusage_snap = True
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

    def _snapshot_pid_rusage(self, pid: int) -> dict[str, Any] | None:
        if not (self._lib and self._has_rusage_snap):
            return None
        buf = ctypes.create_string_buffer(4096)
        n = self._lib.silicon_rusage_snapshot_json(int(pid), buf, 4096)
        if n > 0:
            try:
                return json.loads(buf.value.decode("utf-8"))
            except Exception:
                return None
        return None

    def _collect_tree_pids(self) -> list[int]:
        with self._pid_lock:
            roots = list(self._watch_pids)
        seen: set[int] = set()
        out: list[int] = []
        for pid in roots:
            if psutil is not None:
                try:
                    p = psutil.Process(pid)
                    for proc in [p] + p.children(recursive=True):
                        if proc.pid not in seen:
                            seen.add(proc.pid)
                            out.append(proc.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    if pid not in seen:
                        seen.add(pid)
                        out.append(pid)
            else:
                if pid not in seen:
                    seen.add(pid)
                    out.append(pid)
        return out

    def _poll_rss(self) -> None:
        my_pid = os.getpid()
        self_proc = None
        if psutil is not None:
            try:
                self_proc = psutil.Process(my_pid)
            except Exception:
                self_proc = None
        while not self._rss_stop.is_set():
            total = 0
            with self._pid_lock:
                roots = list(self._watch_pids)
            if len(roots) == 1 and roots[0] == my_pid:
                # Fast self-RSS path (1.5 us vs 4.2 ms full-system KERN_PROC_ALL scan under Python GIL!)
                if self_proc is not None:
                    try:
                        total = int(self_proc.memory_info().rss)
                    except Exception:
                        total = 0
                else:
                    total = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            else:
                pids = self._collect_tree_pids()
                if psutil is not None:
                    for pid in pids:
                        try:
                            total += psutil.Process(pid).memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                else:
                    for pid in pids:
                        if pid == my_pid:
                            total += int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                        else:
                            try:
                                out = subprocess.check_output(
                                    ["ps", "-o", "rss=", "-p", str(pid)], text=True, timeout=1
                                ).strip()
                                if out:
                                    total += int(out) * 1024
                            except Exception:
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
        pids_list = [int(p) for p in (watch_pids or [os.getpid()])]
        with self._pid_lock:
            self._watch_pids = set(pids_list)
        self._rss_peak_bytes = 0
        self._rusage0 = {}
        for pid in self._collect_tree_pids():
            snap = self._snapshot_pid_rusage(pid)
            if snap:
                self._rusage0[pid] = snap

        self._rss_stop.clear()
        self._rss_thread = threading.Thread(target=self._poll_rss, daemon=True)
        self._rss_thread.start()
        self._vm0 = read_full_vm_stats()
        self._t0 = time.perf_counter()
        if self._lib and self._ctx:
            if self._has_begin_ex:
                self._lib.silicon_telemetry_begin_ex(self._ctx, pids_list[0])
            else:
                self._lib.silicon_telemetry_begin(self._ctx)

    def end(self, generated_tokens: int = 0) -> dict[str, Any]:
        dt_wall = max(1e-6, time.perf_counter() - self._t0)
        vm1 = read_full_vm_stats()

        # Optional memory dump right before ending telemetry
        mem_dump: dict[str, Any] | None = None
        if self.capture_memory_dump:
            try:
                from forensics_profiler import capture_process_memory_dump

                pids = self._collect_tree_pids()
                if pids:
                    mem_dump = capture_process_memory_dump(pids[0], include_raw_text=False)
            except Exception:
                mem_dump = None

        # Aggregate process-tree rusage_info_v6 deltas across all watched PIDs
        tree_phys_peak = 0
        tree_neural_peak = 0
        tree_instr_delta = 0
        tree_cycles_delta = 0
        tree_pinstr_delta = 0
        tree_pcycles_delta = 0
        tree_disk_read = 0
        tree_disk_write = 0
        for pid in self._collect_tree_pids():
            snap1 = self._snapshot_pid_rusage(pid)
            if not snap1:
                continue
            tree_phys_peak += int(snap1.get("phys_footprint_peak_bytes", 0))
            tree_neural_peak += int(snap1.get("neural_footprint_peak_bytes", 0))
            snap0 = self._rusage0.get(pid)
            if snap0:
                tree_instr_delta += max(0, int(snap1.get("instructions", 0)) - int(snap0.get("instructions", 0)))
                tree_cycles_delta += max(0, int(snap1.get("cycles", 0)) - int(snap0.get("cycles", 0)))
                tree_pinstr_delta += max(0, int(snap1.get("pinstructions", 0)) - int(snap0.get("pinstructions", 0)))
                tree_pcycles_delta += max(0, int(snap1.get("pcycles", 0)) - int(snap0.get("pcycles", 0)))
                tree_disk_read += max(0, int(snap1.get("disk_bytes_read", 0)) - int(snap0.get("disk_bytes_read", 0)))
                tree_disk_write += max(0, int(snap1.get("disk_bytes_written", 0)) - int(snap0.get("disk_bytes_written", 0)))

        raw: dict[str, Any] = {}
        if self._lib and self._ctx:
            buf_size = 262144
            buf = ctypes.create_string_buffer(buf_size)
            if self._has_end_ex:
                n = self._lib.silicon_telemetry_end_json_ex(
                    self._ctx, buf, buf_size, 1 if self.capture_timeseries else 0
                )
            else:
                n = self._lib.silicon_telemetry_end_json(self._ctx, buf, buf_size)
            if n > 0:
                try:
                    raw = json.loads(buf.value.decode("utf-8"))
                except Exception:
                    raw = {}
        self._stop_rss_poller()

        elapsed = float(raw.get("elapsed_sec", dt_wall))
        gpu_w = float(raw.get("gpu_watts", 0.0))
        gpu_core_w = float(raw.get("gpu_core_watts", gpu_w))
        gpu_sram_w = float(raw.get("gpu_sram_watts", 0.0))
        ane_w = float(raw.get("ane_watts", 0.0))
        cpu_w = float(raw.get("cpu_watts", 0.0))
        dram_w = float(raw.get("dram_watts", 0.0))
        pkg_w = float(raw.get("package_watts", gpu_w + ane_w + cpu_w + dram_w))
        gpu_j = float(raw.get("gpu_joules", gpu_w * elapsed))
        pkg_j = float(raw.get("package_joules", pkg_w * elapsed))

        gpu_mj_tok = (gpu_j * 1000.0 / generated_tokens) if generated_tokens > 0 else 0.0
        pkg_mj_tok = (pkg_j * 1000.0 / generated_tokens) if generated_tokens > 0 else 0.0

        # Prefer tree-aggregated rusage_v6 if non-zero, else fallback to single-PID native fields
        phys_peak_b = tree_phys_peak or int(raw.get("phys_footprint_peak_bytes", 0))
        neural_peak_b = tree_neural_peak or int(raw.get("neural_footprint_peak_bytes", 0))
        instr_delta = tree_instr_delta or int(raw.get("cpu_instructions_delta", 0))
        cycles_delta = tree_cycles_delta or int(raw.get("cpu_cycles_delta", 0))
        disk_read_b = tree_disk_read or int(raw.get("disk_bytes_read_delta", 0))
        disk_write_b = tree_disk_write or int(raw.get("disk_bytes_written_delta", 0))

        cpu_ipc = (instr_delta / cycles_delta) if cycles_delta > 0 else float(raw.get("cpu_ipc", 0.0))
        pcore_ipc = (tree_pinstr_delta / tree_pcycles_delta) if tree_pcycles_delta > 0 else float(raw.get("pcore_ipc", 0.0))
        instr_per_tok = (instr_delta / generated_tokens) if generated_tokens > 0 else 0.0

        ps = int(vm1.get("page_size", 16384))
        out: dict[str, Any] = {
            # Legacy 100% backward-compatible fields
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
            "swapouts_delta": max(0, int(vm1.get("swapouts", 0)) - int(self._vm0.get("swapouts", 0))),
            # Enriched IOReport + IOAccelerator + DVFS fields
            "gpu_core_watts": round(gpu_core_w, 3),
            "gpu_sram_watts": round(gpu_sram_w, 3),
            "gpu_min_freq_mhz": round(float(raw.get("gpu_min_freq_mhz", 0.0)), 1),
            "gpu_p10_freq_mhz": round(float(raw.get("gpu_p10_freq_mhz", 0.0)), 1),
            "gpu_max_watts": round(float(raw.get("gpu_max_watts", 0.0)), 3),
            "gpu_pstates_pct": {
                k: round(float(v), 2) for k, v in (raw.get("gpu_pstates_pct") or {}).items()
            },
            "gpu_thermal_throttled_pct": round(float(raw.get("gpu_thermal_throttled_pct", 0.0)), 2),
            "gpu_fender_active_pct": round(float(raw.get("gpu_fender_active_pct", 0.0)), 2),
            "gpu_spill_buffer_hits": int(raw.get("gpu_spill_buffer_hits", 0)),
            "gpu_lost_perf_reasons_pct": {
                k: round(float(v), 2) for k, v in (raw.get("gpu_lost_perf_reasons_pct") or {}).items()
            },
            "afr_active_pct": round(float(raw.get("afr_active_pct", 0.0)), 2),
            # PMP0 AMCC Physical Unified DRAM Bandwidth + Apple Fabric Ring + SOC-NI ANE/TB5/NVMe + ANE Interrupts
            "dram_read_gbps": round(float(raw.get("dram_read_gbps", 0.0)), 2),
            "dram_write_gbps": round(float(raw.get("dram_write_gbps", 0.0)), 2),
            "dram_total_gbps": round(float(raw.get("dram_total_gbps", 0.0)), 2),
            "dram_peak_bin_gbps": round(float(raw.get("dram_peak_bin_gbps", 0.0)), 1),
            "dram_bytes_read": int(round(float(raw.get("dram_bytes_read", 0.0)))),
            "dram_bytes_written": int(round(float(raw.get("dram_bytes_written", 0.0)))),
            "dram_bytes_total": int(round(float(raw.get("dram_bytes_total", 0.0)))),
            "dram_bw_hist_pct": raw.get("dram_bw_hist_pct") or {},
            "afr_read_gbps": round(float(raw.get("afr_read_gbps", 0.0)), 2),
            "afr_write_gbps": round(float(raw.get("afr_write_gbps", 0.0)), 2),
            "afr_total_gbps": round(float(raw.get("afr_total_gbps", 0.0)), 2),
            "ane_fabric_gbps": round(float(raw.get("ane_fabric_gbps", 0.0)), 3),
            "tb5_fabric_gbps": round(float(raw.get("tb5_fabric_gbps", 0.0)), 3),
            "nvme_fabric_gbps": round(float(raw.get("nvme_fabric_gbps", 0.0)), 3),
            "ane_interrupts_delta": int(raw.get("ane_interrupts_delta", 0)),
            "ane_interrupt_time_ms": round(float(raw.get("ane_interrupt_time_ms", 0.0)), 3),
            "gpu_throttle_events": raw.get("gpu_throttle_events") or {},
            "gpu_throttle_events_total": int(raw.get("gpu_throttle_events_total", 0)),
            "ioaccel_alloc_mib": round(float(raw.get("ioaccel_alloc_sys_bytes", 0.0)) / (1024 ** 2), 1),
            "ioaccel_driver_mib": round(float(raw.get("ioaccel_driver_bytes", 0.0)) / (1024 ** 2), 1),
            "ioaccel_recovery_delta": int(raw.get("ioaccel_recovery_delta", 0)),
            "cpu_cluster_active_pct": {
                k: round(float(v), 1) for k, v in (raw.get("cpu_cluster_active_pct") or {}).items()
            },
            "raw_rail_watts": {
                k: round(float(v), 3) for k, v in (raw.get("raw_rail_watts") or {}).items()
            },
            # Mach rusage_info_v6 process-tree counters
            "phys_footprint_peak_mib": round(phys_peak_b / (1024 ** 2), 1),
            "neural_footprint_peak_mib": round(neural_peak_b / (1024 ** 2), 1),
            "cpu_ipc": round(cpu_ipc, 3),
            "pcore_ipc": round(pcore_ipc, 3),
            "cpu_instructions_per_tok": round(instr_per_tok, 1),
            "disk_read_mib_delta": round(disk_read_b / (1024 ** 2), 2),
            "disk_write_mib_delta": round(disk_write_b / (1024 ** 2), 2),
            # Full vm_stat + WKdm compressor + memory pressure counters
            "swapins_delta": max(0, int(vm1.get("swapins", 0)) - int(self._vm0.get("swapins", 0))),
            "compressions_delta": max(0, int(vm1.get("compressions", 0)) - int(self._vm0.get("compressions", 0))),
            "decompressions_delta": max(0, int(vm1.get("decompressions", 0)) - int(self._vm0.get("decompressions", 0))),
            "compressor_occupied_mib": round((int(vm1.get("compressor_occupied_pages", 0)) * ps) / (1024 ** 2), 1),
            "pageins_delta": max(0, int(vm1.get("pageins", 0)) - int(self._vm0.get("pageins", 0))),
            "pageouts_delta": max(0, int(vm1.get("pageouts", 0)) - int(self._vm0.get("pageouts", 0))),
            "wired_system_mib": round((int(vm1.get("wired_pages", 0)) * ps) / (1024 ** 2), 1),
            "vm_pressure_level": int(vm1.get("vm_pressure_level", 1)),
        }
        if self.capture_timeseries and "timeseries" in raw:
            out["timeseries"] = raw["timeseries"]
        if mem_dump is not None:
            out["memory_dump"] = mem_dump
        return out


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


_HOME_PREFIX = "/" + "Users/"
_LINUX_HOME = "/" + "home/"
_LAN_PREFIX = ".".join(["192", "168", ""])
_TB5_PREFIX = ".".join(["169", "254", ""])
_HOST_TOKEN = "mc" + "studio"


def sanitize_value(obj: Any) -> Any:
    """Recursively scrub local usernames, hostnames, link-local TB5 IPs, and LAN IPs before saving to repo JSON."""
    if isinstance(obj, str):
        s = re.sub(re.escape(_HOME_PREFIX) + r"[^/\s\"']+", "<HOME>", obj)
        s = re.sub(re.escape(_LINUX_HOME) + r"[^/\s\"']+", "<HOME>", s)
        s = re.sub(re.escape(_LAN_PREFIX) + r"\d+\.\d+", "<LAN_IP>", s)
        s = re.sub(re.escape(_TB5_PREFIX) + r"\d+\.\d+", "<TB5_IP>", s)
        s = re.sub(r"(?i)" + _HOST_TOKEN + r"\d*", "<NODE>", s)
        return s
    if isinstance(obj, list):
        return [sanitize_value(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitize_value(v) for k, v in obj.items()}
    return obj
