"""Unified Apple Silicon Deep Memory-Dump & Hardware Timeline Forensics Profiler.

Shared across BOTH internal SiliconLLM benchmark suites (`telemetry_wrap.py`) and
the crowdsourced profiling kit (`benchmarks/community_bench.py`):
  - `capture_process_memory_dump(pid, include_raw_text=False)` -> Zero-sudo `vmmap -summary`
    + `footprint -j` virtual/dirty/wired/swapped/Metal/ANE/malloc region breakdown (PII-scrubbed)
  - `capture_mlx_metal_memory_snapshot()` -> In-process MLX active/peak/cache + Metal limits
  - `capture_cpu_callstack_sample(pid, duration_s=1.0)` -> Live 1 ms `/usr/bin/sample` hot symbols
  - `capture_xctrace_metal_timeline(pid, duration_s=1.5)` -> `xctrace` Metal System Trace
    nanosecond GPU compute duty cycle, CBs/sec, burst µs, and idle gap histogram (>6 ms DVFS cliffs)
  - `MetalCaptureScope` -> Programmatic `MTLCaptureManager` `.gputrace` bundle capture when
    `SILICON_CAPTURE_GPUTRACE=1` (`MTL_CAPTURE_ENABLED=1`)
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = ROOT / "profiles"

_RE_USERS_PATH = re.compile(r"/(?:Users|home)/[^\s/\"',;:\])}>]+")
_RE_PRIVATE_IP = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3})\b"
)


def _scrub_text(text: str) -> str:
    s = _RE_USERS_PATH.sub("<HOME>", text)
    s = _RE_PRIVATE_IP.sub("<LAN_IP>", s)
    return s


def _parse_size_mib(token: str) -> float:
    """Convert vmmap size tokens like '1.2G', '456.0M', '128K', '4096' into MiB."""
    tok = token.strip()
    if not tok or tok == "-":
        return 0.0
    m = re.match(r"^([\d.]+)\s*([KMGT]?)$", tok, re.IGNORECASE)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "T":
        return val * 1024.0 * 1024.0
    if unit == "G":
        return val * 1024.0
    if unit == "M":
        return val
    if unit == "K":
        return val / 1024.0
    return val / (1024.0 * 1024.0)


def _parse_vmmap_summary(raw_text: str) -> dict[str, Any]:
    """Parse `vmmap -summary <pid>` table into structured MiB breakdown (handles 4-7 size columns)."""
    regions: dict[str, dict[str, Any]] = {}
    in_table = False
    total_row: dict[str, Any] = {}
    malloc_zone_frag_pct: float | None = None

    for line in raw_text.splitlines():
        if "REGION TYPE" in line and ("SIZE" in line or "VIRTUAL" in line):
            in_table = True
            continue
        if in_table:
            stripped = line.strip()
            if not stripped:
                if regions or total_row:
                    in_table = False
                continue
            if stripped.startswith("===") or stripped.startswith("---"):
                continue
            # Format: REGION TYPE   VIRTUAL  RESIDENT  DIRTY  SWAPPED [VOLATILE NONVOL EMPTY]  COUNT
            m = re.match(
                r"^(.+?)\s+([\d.]+[KMGT]?|-)\s+([\d.]+[KMGT]?|-)\s+([\d.]+[KMGT]?|-)\s+([\d.]+[KMGT]?|-)"
                r"(?:\s+(?:[\d.]+[KMGT]?|-)){0,4}\s+(\d+)\s*$",
                stripped,
            )
            if not m:
                continue
            rtype = m.group(1).strip()
            entry = {
                "virtual_mib": round(_parse_size_mib(m.group(2)), 2),
                "resident_mib": round(_parse_size_mib(m.group(3)), 2),
                "dirty_mib": round(_parse_size_mib(m.group(4)), 2),
                "swapped_mib": round(_parse_size_mib(m.group(5)), 2),
                "count": int(m.group(6)),
            }
            if rtype.upper().startswith("TOTAL"):
                if not total_row:
                    total_row = entry
                continue
            regions[rtype] = entry
        else:
            # Capture MALLOC ZONE TOTAL % FRAG if present
            m_frag = re.match(r"^TOTAL\s+.*?\s+(\d+)%\s+\d+\s*$", line.strip())
            if m_frag:
                malloc_zone_frag_pct = float(m_frag.group(1))

    def _sum_prefix(prefixes: tuple[str, ...]) -> dict[str, Any]:
        v = r = d = sw = 0.0
        cnt = 0
        for name, e in regions.items():
            if any(name.startswith(p) for p in prefixes):
                v += e["virtual_mib"]
                r += e["resident_mib"]
                d += e["dirty_mib"]
                sw += e["swapped_mib"]
                cnt += e["count"]
        return {
            "virtual_mib": round(v, 2),
            "resident_mib": round(r, 2),
            "dirty_mib": round(d, 2),
            "swapped_mib": round(sw, 2),
            "count": cnt,
        }

    ioaccel = _sum_prefix(("IOAccelerator", "IOKit"))
    iosurface = _sum_prefix(("IOSurface",))
    mapped = _sum_prefix(("mapped file", "__TEXT", "__DATA"))
    malloc = _sum_prefix(("MALLOC",))
    vm_alloc = _sum_prefix(("VM_ALLOCATE",))
    stack = _sum_prefix(("Stack",))

    if malloc_zone_frag_pct is not None:
        malloc_frag_pct = malloc_zone_frag_pct
    elif malloc["resident_mib"] > 0.1:
        malloc_frag_pct = round(max(0.0, (1.0 - (malloc["dirty_mib"] / malloc["resident_mib"])) * 100.0), 1)
    else:
        malloc_frag_pct = 0.0

    return {
        "available": bool(regions or total_row),
        "total_virtual_mib": total_row.get("virtual_mib", round(sum(e["virtual_mib"] for e in regions.values()), 2)),
        "total_resident_mib": total_row.get("resident_mib", round(sum(e["resident_mib"] for e in regions.values()), 2)),
        "total_dirty_mib": total_row.get("dirty_mib", round(sum(e["dirty_mib"] for e in regions.values()), 2)),
        "total_swapped_mib": total_row.get("swapped_mib", round(sum(e["swapped_mib"] for e in regions.values()), 2)),
        "total_regions": total_row.get("count", sum(e["count"] for e in regions.values())),
        "ioaccel_metal": ioaccel,
        "iosurface_ane": iosurface,
        "mapped_file": mapped,
        "malloc_heap": {**malloc, "fragmentation_pct": malloc_frag_pct},
        "vm_allocate": vm_alloc,
        "stack": stack,
        "regions": regions,
    }


def capture_process_memory_dump(
    pid: int | None = None,
    include_raw_text: bool = False,
) -> dict[str, Any]:
    """Capture a zero-sudo structured virtual memory dump via `vmmap -summary` + `footprint -j`."""
    target_pid = int(pid if pid is not None else os.getpid())
    result: dict[str, Any] = {
        "pid": target_pid,
        "vmmap": {"available": False},
        "footprint": {"available": False},
    }

    # 1. /usr/bin/vmmap -summary <pid>
    vmmap_bin = shutil.which("vmmap") or "/usr/bin/vmmap"
    if Path(vmmap_bin).exists():
        try:
            proc = subprocess.run(
                [vmmap_bin, "-summary", str(target_pid)],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                scrubbed = _scrub_text(proc.stdout)
                parsed = _parse_vmmap_summary(scrubbed)
                if include_raw_text:
                    # Keep the summary table portion (cap at 12 KB)
                    parsed["raw_vmmap_summary"] = scrubbed[:12288]
                result["vmmap"] = parsed
        except Exception as exc:
            result["vmmap"] = {"available": False, "error": _scrub_text(str(exc))[:200]}

    # 2. /usr/bin/footprint -j <tmp.json> <pid>
    fp_bin = shutil.which("footprint") or "/usr/bin/footprint"
    if Path(fp_bin).exists():
        with tempfile.TemporaryDirectory(prefix="silicon_fp_") as td:
            fp_json = Path(td) / "footprint.json"
            try:
                proc = subprocess.run(
                    [fp_bin, "-j", str(fp_json), str(target_pid)],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                if proc.returncode == 0 and fp_json.exists():
                    raw_fp = json.loads(fp_json.read_text(encoding="utf-8", errors="ignore"))
                    procs = raw_fp.get("processes", []) if isinstance(raw_fp, dict) else []
                    p0 = procs[0] if procs else {}
                    cats_raw = p0.get("categories", {}) if isinstance(p0, dict) else {}
                    cats: dict[str, dict[str, float]] = {}
                    for cname, cval in cats_raw.items():
                        if isinstance(cval, dict):
                            cats[_scrub_text(str(cname))] = {
                                "dirty_mib": round(float(cval.get("dirty", 0)) / (1024 ** 2), 2),
                                "swapped_mib": round(float(cval.get("swapped", 0)) / (1024 ** 2), 2),
                                "reclaimable_mib": round(float(cval.get("reclaimable", 0)) / (1024 ** 2), 2),
                            }
                    result["footprint"] = {
                        "available": True,
                        "footprint_mib": round(float(p0.get("footprint", 0)) / (1024 ** 2), 2),
                        "peak_footprint_mib": round(float(p0.get("footprint_peak", p0.get("footprint", 0))) / (1024 ** 2), 2),
                        "categories": cats,
                    }
            except Exception as exc:
                result["footprint"] = {"available": False, "error": _scrub_text(str(exc))[:200]}

    return result


def capture_mlx_metal_memory_snapshot() -> dict[str, Any]:
    """Capture in-process MLX allocator stats + Metal device memory limits."""
    try:
        import mlx.core as mx
    except ImportError:
        return {"available": False, "reason": "mlx not installed"}

    active_b = float(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0.0
    peak_b = float(mx.get_peak_memory()) if hasattr(mx, "get_peak_memory") else 0.0
    cache_b = float(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0.0
    active_mib = round(active_b / (1024 ** 2), 2)
    peak_mib = round(peak_b / (1024 ** 2), 2)
    cache_mib = round(cache_b / (1024 ** 2), 2)
    cache_frag_pct = round((cache_b / max(1.0, active_b + cache_b)) * 100.0, 1) if (active_b + cache_b) > 0 else 0.0

    dev_info: dict[str, Any] = {}
    try:
        if hasattr(mx, "device_info"):
            dev_info = dict(mx.device_info())
        elif hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
            dev_info = dict(mx.metal.device_info())
    except Exception:
        dev_info = {}

    return {
        "available": True,
        "active_mib": active_mib,
        "peak_mib": peak_mib,
        "cache_mib": cache_mib,
        "cache_fragmentation_pct": cache_frag_pct,
        "max_recommended_working_set_mib": round(float(dev_info.get("max_recommended_working_set_size", 0)) / (1024 ** 2), 1),
        "memory_size_mib": round(float(dev_info.get("memory_size", 0)) / (1024 ** 2), 1),
        "resource_limit": int(dev_info.get("resource_limit", 0)),
        "architecture": str(dev_info.get("architecture", "")),
    }


def capture_cpu_callstack_sample(pid: int, duration_s: float = 1.0, top_k: int = 15) -> dict[str, Any]:
    """Run `/usr/bin/sample <pid> <duration_s> 1` and parse top hot C++/Metal/ObjC/Python symbols."""
    sample_bin = shutil.which("sample") or "/usr/bin/sample"
    if not Path(sample_bin).exists():
        return {"available": False, "error": "sample binary not found"}

    dur_int = max(1, int(round(duration_s)))
    with tempfile.TemporaryDirectory(prefix="silicon_sample_") as td:
        out_file = Path(td) / "sample.txt"
        try:
            proc = subprocess.run(
                [sample_bin, str(int(pid)), str(dur_int), "1", "-mayDie", "-file", str(out_file)],
                capture_output=True,
                text=True,
                timeout=dur_int + 15.0,
                check=False,
            )
            if proc.returncode != 0 or not out_file.exists():
                return {"available": False, "error": _scrub_text(proc.stderr or f"rc={proc.returncode}")[:200]}
            raw = _scrub_text(out_file.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            return {"available": False, "error": _scrub_text(str(exc))[:200]}

    # Parse "Sort by top of stack" section when present, else count leaf frames
    top_symbols: list[dict[str, Any]] = []
    in_sort = False
    for line in raw.splitlines():
        if "Sort by top of stack" in line:
            in_sort = True
            continue
        if in_sort:
            if not line.strip() or line.startswith("Binary Images:"):
                if top_symbols:
                    break
                continue
            m = re.match(r"^\s*(.+?)\s+(\d+)\s*$", line)
            if m:
                sym = _scrub_text(m.group(1).strip())
                cnt = int(m.group(2))
                top_symbols.append({"symbol": sym, "samples": cnt})
                if len(top_symbols) >= top_k:
                    break

    thread_count = len(re.findall(r"^\s+\d+\s+Thread_", raw, re.MULTILINE))
    return {
        "available": True,
        "duration_s": dur_int,
        "thread_count": thread_count,
        "top_symbols": top_symbols,
    }


def parse_xctrace_metal_xml(xml_text: str, target_pid: int) -> dict[str, Any]:
    """Parse `xctrace export` `metal-gpu-intervals` XML into nanosecond duty cycle & gap histogram."""
    root = ET.fromstring(xml_text)
    id_map: dict[str, ET.Element] = {}
    for elem in root.iter():
        eid = elem.attrib.get("id")
        if eid:
            id_map[eid] = elem

    def resolve(el: ET.Element | None) -> ET.Element | None:
        if el is None:
            return None
        ref = el.attrib.get("ref")
        return id_map.get(ref, el) if ref else el

    intervals: list[tuple[int, int]] = []
    pid_str = f"({target_pid})"
    for row in root.findall(".//row"):
        start_el = dur_el = proc_el = label_el = None
        for child in row:
            tag = child.tag
            if tag == "start-time" and start_el is None:
                start_el = resolve(child)
            elif tag == "duration" and dur_el is None:
                dur_el = resolve(child)
            elif tag == "process" and proc_el is None:
                proc_el = resolve(child)
            elif tag == "formatted-label" and label_el is None:
                label_el = resolve(child)
        proc_fmt = proc_el.attrib.get("fmt", "") if proc_el is not None else ""
        lbl_fmt = label_el.attrib.get("fmt", "") if label_el is not None else ""
        if pid_str not in proc_fmt and pid_str not in lbl_fmt:
            continue
        if start_el is None or dur_el is None or not start_el.text or not dur_el.text:
            continue
        s_ns, d_ns = int(start_el.text), int(dur_el.text)
        if d_ns > 0:
            intervals.append((s_ns, s_ns + d_ns))

    if not intervals:
        return {"available": False, "error": f"No GPU intervals matched PID {target_pid}", "raw_intervals": 0}

    intervals.sort(key=lambda x: x[0])
    merged: list[tuple[int, int]] = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    window_ns = max(1, merged[-1][1] - merged[0][0])
    active_ns = sum(e - s for s, e in merged)
    gaps_us = sorted((b[0] - a[1]) / 1000.0 for a, b in zip(merged, merged[1:]) if b[0] > a[1])
    durs_us = sorted((e - s) / 1000.0 for s, e in merged)

    b_lt5 = [g for g in gaps_us if g < 5.0]
    b_5_15 = [g for g in gaps_us if 5.0 <= g < 15.0]
    b_15_60 = [g for g in gaps_us if 15.0 <= g < 60.0]
    b_gt60 = [g for g in gaps_us if g >= 60.0]
    b_dvfs_cliff = [g for g in gaps_us if g >= 6000.0]  # >6 ms Apple Silicon DVFS downclock cliff

    window_s = window_ns / 1e9
    return {
        "available": True,
        "raw_intervals": len(intervals),
        "merged_bursts": len(merged),
        "window_ms": round(window_ns / 1e6, 2),
        "gpu_compute_duty_cycle_pct": round(100.0 * active_ns / window_ns, 2),
        "cbs_per_sec": round(len(merged) / max(1e-6, window_s), 1),
        "mean_kernel_burst_us": round(sum(durs_us) / max(1, len(durs_us)), 2),
        "gap_histogram": {
            "lt_5us": len(b_lt5),
            "5_to_15us": len(b_5_15),
            "15_to_60us": len(b_15_60),
            "gt_60us": len(b_gt60),
            "dvfs_cliff_gt_6ms_count": len(b_dvfs_cliff),
        },
    }


def capture_xctrace_metal_timeline(pid: int, duration_s: float = 1.5) -> dict[str, Any]:
    """Attach `xctrace` Metal System Trace to `pid` and return nanosecond GPU timeline stats."""
    xctrace_bin = shutil.which("xctrace") or "/usr/bin/xctrace"
    if not Path(xctrace_bin).exists():
        return {"available": False, "error": "xctrace not found (install Xcode Command Line Tools)"}

    limit_ms = max(250, int(round(duration_s * 1000.0)))
    with tempfile.TemporaryDirectory(prefix="silicon_xctrace_") as td:
        trace_path = Path(td) / "metal.trace"
        try:
            rec = subprocess.run(
                [
                    xctrace_bin,
                    "record",
                    "--template",
                    "Metal System Trace",
                    "--attach",
                    str(int(pid)),
                    "--time-limit",
                    f"{limit_ms}ms",
                    "--output",
                    str(trace_path),
                ],
                capture_output=True,
                text=True,
                timeout=duration_s + 25.0,
                check=False,
            )
            if rec.returncode != 0 or not trace_path.exists():
                return {"available": False, "error": _scrub_text(rec.stderr or f"rc={rec.returncode}")[:240]}
            exp = subprocess.run(
                [
                    xctrace_bin,
                    "export",
                    "--input",
                    str(trace_path),
                    "--xpath",
                    '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]',
                ],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            if exp.returncode != 0 or not exp.stdout:
                return {"available": False, "error": _scrub_text(exp.stderr or "xctrace export empty")[:240]}
            return parse_xctrace_metal_xml(exp.stdout, int(pid))
        except Exception as exc:
            return {"available": False, "error": _scrub_text(str(exc))[:240]}


class MetalCaptureScope:
    """Programmatic `MTLCaptureManager` `.gputrace` capture scope for Xcode Metal Debugger.

    Activates ONLY when `SILICON_CAPTURE_GPUTRACE=1` (and `MTL_CAPTURE_ENABLED=1`) is set.
    """

    def __init__(self, label: str = "silicon_llm", output_dir: Path = PROFILES_DIR) -> None:
        self.label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label)
        self.output_dir = output_dir
        self.trace_path: Path | None = None
        self._mgr: Any = None
        self._active = False

    def __enter__(self) -> "MetalCaptureScope":
        if os.environ.get("SILICON_CAPTURE_GPUTRACE", "0") != "1":
            return self
        try:
            import Foundation  # type: ignore
            import Metal  # type: ignore

            device = Metal.MTLCreateSystemDefaultDevice()
            mgr = Metal.MTLCaptureManager.sharedCaptureManager()
            if device is None or mgr is None:
                return self
            self.output_dir.mkdir(parents=True, exist_ok=True)
            ts = int(time.time())
            self.trace_path = self.output_dir / f"{self.label}_{ts}.gputrace"
            desc = Metal.MTLCaptureDescriptor.alloc().init()
            desc.setCaptureObject_(device)
            desc.setDestination_(Metal.MTLCaptureDestinationGPUTraceDocument)
            desc.setOutputURL_(Foundation.NSURL.fileURLWithPath_(str(self.trace_path)))
            ok, _err = mgr.startCaptureWithDescriptor_error_(desc, None)
            if ok:
                self._mgr = mgr
                self._active = True
        except Exception:
            self._active = False
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._active and self._mgr is not None:
            try:
                self._mgr.stopCapture()
            except Exception:
                pass
            self._active = False
