#!/usr/bin/env python3
"""SiliconLLM Crowdsourced Apple Silicon & Cluster Benchmark + Profiling Kit.

Runs a 5-stage diagnostic benchmark on any Apple Silicon Mac (M1..M5 Base/Pro/Max/Ultra,
8 GiB - 512 GiB UMA) or multi-Mac cluster (TB4/TB5 IP, TB5 RDMA, Ethernet):
  Stage A: Deep Hardware & OS Capability Fingerprint (100% PII-Sanitized)
  Stage B: <3s Empirical Silicon Roofline Micro-Profiler (DRAM, SLC, FP16/4-bit, DVFS, IOReport)
  Stage C: RAM-Safe Auto-Tiered Model Matrix & Actionable Bottleneck Diagnostics
  Stage D: Strict Zero-PII Scrubber, Regex Audit & Bundle Output (.json + .md)
  Stage E: One-Command GitHub Issue & Pull Request Submission
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlencode
import uuid

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
NATIVE_DIR = ROOT / "native"
DEFAULT_SUBMISSIONS_DIR = ROOT / "community_results" / "submissions"
GITHUB_REPO = "DevinWatson/silicon-llm"
SCHEMA_VERSION = "1.0"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from telemetry_wrap import (  # noqa: E402
    IOReportMonitor,
    RAG_USER_QUESTIONS,
    SHARED_RAG_SYSTEM_PROMPT,
    compute_itl_stats,
    hash_text,
    make_standard_prompt,
    percentile,
)

# ─────────────────────────────────────────────────────────────────────────────
# Model Catalog (Ungated Public MLX 4-Bit Checkpoints)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "Qwen3-0.6B-4bit": {
        "id": "Qwen3-0.6B-4bit",
        "repo_id": "mlx-community/Qwen3-0.6B-4bit",
        "arch": "dense_gqa",
        "active_params_b": 0.60,
        "total_params_b": 0.60,
        "active_weight_gb": 0.38,
        "total_weight_gb": 0.38,
        "metal4_supported": True,
        "min_ram_gib": 8.0,
    },
    "Llama-3.2-1B-Instruct-4bit": {
        "id": "Llama-3.2-1B-Instruct-4bit",
        "repo_id": "mlx-community/Llama-3.2-1B-Instruct-4bit",
        "arch": "dense_gqa",
        "active_params_b": 1.24,
        "total_params_b": 1.24,
        "active_weight_gb": 0.72,
        "total_weight_gb": 0.72,
        "metal4_supported": True,
        "min_ram_gib": 8.0,
    },
    "Qwen2.5-7B-Instruct-4bit": {
        "id": "Qwen2.5-7B-Instruct-4bit",
        "repo_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "arch": "dense_gqa",
        "active_params_b": 7.62,
        "total_params_b": 7.62,
        "active_weight_gb": 4.30,
        "total_weight_gb": 4.30,
        "metal4_supported": True,
        "min_ram_gib": 16.0,
    },
    "Qwen3-30B-A3B-4bit": {
        "id": "Qwen3-30B-A3B-4bit",
        "repo_id": "mlx-community/Qwen3-30B-A3B-4bit",
        "arch": "moe_128e",
        "active_params_b": 3.30,
        "total_params_b": 30.50,
        "active_weight_gb": 1.95,
        "total_weight_gb": 16.20,
        "metal4_supported": False,
        "min_ram_gib": 32.0,
    },
    "Llama-3.3-70B-Instruct-4bit": {
        "id": "Llama-3.3-70B-Instruct-4bit",
        "repo_id": "mlx-community/Llama-3.3-70B-Instruct-4bit",
        "arch": "dense_gqa",
        "active_params_b": 70.60,
        "total_params_b": 70.60,
        "active_weight_gb": 37.00,
        "total_weight_gb": 37.00,
        "metal4_supported": False,
        "min_ram_gib": 64.0,
    },
}

_LOCAL_CACHE_ROOTS = [
    Path.home() / ".cache" / "huggingface" / "silicon_llm_models",
    Path.home() / ".cache" / "huggingface" / "competitor_bench_models",
]


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.check_output(
            cmd,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        ).strip()
    except Exception:
        return ""


def _sysctl_str(key: str) -> str:
    return _run_cmd(["sysctl", "-n", key], timeout=3.0)


def _sysctl_int(key: str, default: int = 0) -> int:
    val = _sysctl_str(key)
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _parse_chip_identity(brand: str) -> tuple[str, str, str]:
    """Return (chip_family, chip_tier, chip_slug) e.g. ('M5', 'Max', 'm5-max')."""
    m_fam = re.search(r"\b(M\d+)\b", brand, re.IGNORECASE)
    family = m_fam.group(1).upper() if m_fam else "Unknown"
    m_tier = re.search(r"\b(Ultra|Max|Pro)\b", brand, re.IGNORECASE)
    tier = m_tier.group(1).capitalize() if m_tier else "Base"
    slug_parts = [family.lower()]
    if tier != "Base":
        slug_parts.append(tier.lower())
    else:
        slug_parts.append("base")
    slug = re.sub(r"[^a-z0-9-]+", "-", "-".join(slug_parts)).strip("-") or "apple-silicon"
    return family, tier, slug


# ─────────────────────────────────────────────────────────────────────────────
# Stage A — Deep Hardware & OS Capability Fingerprint (100% PII-Sanitized)
# ─────────────────────────────────────────────────────────────────────────────
def _detect_power_and_thermal() -> dict[str, Any]:
    power_source = "Unknown"
    battery_pct: int | None = None
    batt = _run_cmd(["pmset", "-g", "batt"], timeout=3.0)
    if "AC Power" in batt:
        power_source = "AC"
    elif "Battery Power" in batt:
        power_source = "Battery"
    m_pct = re.search(r"(\d+)%", batt)
    if m_pct:
        battery_pct = int(m_pct.group(1))

    therm = _run_cmd(["pmset", "-g", "therm"], timeout=3.0)
    cpu_speed_limit = 100
    m_spd = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
    if m_spd:
        cpu_speed_limit = int(m_spd.group(1))

    thermal_state = "nominal"
    try:
        import Foundation  # type: ignore

        st_val = int(Foundation.NSProcessInfo.processInfo().thermalState())
        thermal_map = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}
        thermal_state = thermal_map.get(st_val, "nominal")
    except Exception:
        if cpu_speed_limit < 70:
            thermal_state = "serious"
        elif cpu_speed_limit < 95:
            thermal_state = "fair"

    return {
        "power_source": power_source,
        "battery_pct": battery_pct,
        "cpu_speed_limit_pct": cpu_speed_limit,
        "thermal_state": thermal_state,
    }


def _detect_native_dylibs() -> dict[str, Any]:
    caps: dict[str, Any] = {}
    env_caps = os.environ.get("SILICON_BUILD_CAPS_JSON", "").strip()
    if env_caps:
        try:
            parsed = json.loads(env_caps)
            if isinstance(parsed, dict):
                caps.update(parsed)
        except Exception:
            pass
    for name in (
        "libioreport_telemetry",
        "libuma_engram",
        "libfast_gptq",
        "libsilicon_engine",
        "libane_eagle",
        "libbitplane_spec",
        "libmetal4_v4",
        "libsilicon_rdma",
    ):
        if name not in caps:
            caps[name] = (NATIVE_DIR / f"{name}.dylib").exists()
    return caps


def collect_hardware_fingerprint() -> dict[str, Any]:
    """Collect deep, 100% PII-sanitized Apple Silicon hardware & toolchain capabilities."""
    brand = _sysctl_str("machdep.cpu.brand_string") or "Apple Silicon"
    family, tier, slug = _parse_chip_identity(brand)

    mem_bytes = _sysctl_int("hw.memsize", 0)
    ram_gib = round(mem_bytes / (1024 ** 3), 1) if mem_bytes > 0 else 0.0
    wired_limit_mb = _sysctl_int("iogpu.wired_limit_mb", 0)

    p_cores = _sysctl_int("hw.perflevel0.physicalcpu", 0)
    e_cores = _sysctl_int("hw.perflevel1.physicalcpu", 0)
    total_cpu = _sysctl_int("hw.physicalcpu", p_cores + e_cores)
    l1d_bytes = _sysctl_int("hw.perflevel0.l1dcachesize", _sysctl_int("hw.l1dcachesize", 0))
    l2_bytes = _sysctl_int("hw.perflevel0.l2cachesize", _sysctl_int("hw.l2cachesize", 0))

    gpu_cores = 0
    metal_family = "Unknown"
    sp_raw = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout=10.0)
    if sp_raw:
        try:
            sp_data = json.loads(sp_raw)
            for disp in sp_data.get("SPDisplaysDataType", []):
                if "sppci_cores" in disp and gpu_cores == 0:
                    gpu_cores = int(disp["sppci_cores"])
                if "spdisplays_mtlgpufamilysupport" in disp:
                    metal_family = str(disp["spdisplays_mtlgpufamilysupport"])
        except Exception:
            pass

    macos_ver = _run_cmd(["sw_vers", "-productVersion"]) or platform.mac_ver()[0]
    macos_build = _run_cmd(["sw_vers", "-buildVersion"])

    clang_ver = (_run_cmd(["clang++", "--version"]).splitlines() or [""])[0]
    metal_ver = (_run_cmd(["xcrun", "-sdk", "macosx", "metal", "--version"]).splitlines() or [""])[0]

    mlx_version = "not_installed"
    mlx_lm_version = "not_installed"
    mlx_gpu_arch = ""
    try:
        import mlx.core as mx

        mlx_version = str(getattr(mx, "__version__", "unknown"))
        if hasattr(mx, "device_info"):
            info = mx.device_info()
            mlx_gpu_arch = str(info.get("architecture", ""))
        elif hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
            info = mx.metal.device_info()
            mlx_gpu_arch = str(info.get("architecture", ""))
    except Exception:
        pass
    try:
        import mlx_lm

        mlx_lm_version = str(getattr(mlx_lm, "__version__", "unknown"))
    except Exception:
        pass

    native_caps = _detect_native_dylibs()
    # Metal 4 / NAX availability: M5+ or macOS >= 26 with libmetal4_v4 built
    macos_major = 0
    try:
        macos_major = int(macos_ver.split(".")[0])
    except Exception:
        pass
    has_metal4 = bool(native_caps.get("libmetal4_v4", False)) or ("Metal 4" in metal_family) or (macos_major >= 26)
    has_nax = family in ("M5", "M6", "M7") or ("g17" in mlx_gpu_arch.lower())
    ane_cores = 32 if tier == "Ultra" else (16 if platform.machine() == "arm64" else 0)

    pwr = _detect_power_and_thermal()

    return {
        "chip_brand": brand,
        "chip_family": family,
        "chip_tier": tier,
        "chip_slug": slug,
        "arch": platform.machine(),
        "ram_gib": ram_gib,
        "wired_limit_mb": wired_limit_mb,
        "cpu_physical_cores": total_cpu,
        "cpu_p_cores": p_cores,
        "cpu_e_cores": e_cores,
        "l1d_cache_kib": round(l1d_bytes / 1024.0, 1) if l1d_bytes else 0.0,
        "l2_cache_mib": round(l2_bytes / (1024.0 ** 2), 2) if l2_bytes else 0.0,
        "gpu_cores": gpu_cores,
        "metal_gpu_family": metal_family,
        "mlx_gpu_arch": mlx_gpu_arch,
        "metal4_available": has_metal4,
        "nax_available": has_nax,
        "ane_present": ane_cores > 0,
        "ane_cores_est": ane_cores,
        "macos_version": macos_ver,
        "macos_build": macos_build,
        "clang_version": clang_ver,
        "metal_compiler_version": metal_ver,
        "mlx_version": mlx_version,
        "mlx_lm_version": mlx_lm_version,
        "python_version": platform.python_version(),
        "power_source": pwr["power_source"],
        "battery_pct": pwr["battery_pct"],
        "cpu_speed_limit_pct": pwr["cpu_speed_limit_pct"],
        "thermal_state": pwr["thermal_state"],
        "native_build_caps": native_caps,
    }


def probe_cluster_nodes(peers: list[str], local_hw: dict[str, Any]) -> dict[str, Any]:
    """Probe SSH peers and return a 100% anonymized multi-Mac cluster topology."""
    nodes: list[dict[str, Any]] = [
        {
            "node_id": "node_0",
            "role": "coordinator",
            "chip_brand": local_hw["chip_brand"],
            "chip_family": local_hw["chip_family"],
            "ram_gib": local_hw["ram_gib"],
            "gpu_cores": local_hw["gpu_cores"],
            "macos_version": local_hw["macos_version"],
            "reachable": True,
        }
    ]

    # Detect local TB5 RDMA devices
    ibv_out = _run_cmd(["ibv_devices"], timeout=3.0)
    rdma_devs = re.findall(r"\b(rdma_en\d+)\b", ibv_out)
    tb_bridge = "Thunderbolt" in _run_cmd(["networksetup", "-listallhardwareports"], timeout=3.0)

    links: list[dict[str, Any]] = []
    for idx, peer in enumerate(peers, start=1):
        node_id = f"node_{idx}"
        remote_cmd = (
            "sysctl -n machdep.cpu.brand_string; "
            "sysctl -n hw.memsize; "
            "sw_vers -productVersion; "
            "ibv_devices 2>/dev/null | grep -c rdma_en || echo 0"
        )
        out = _run_cmd(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no", peer, remote_cmd],
            timeout=10.0,
        )
        if not out:
            nodes.append({"node_id": node_id, "role": "worker", "reachable": False})
            continue
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        r_brand = lines[0] if len(lines) > 0 else "Apple Silicon"
        r_mem = int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else 0
        r_macos = lines[2] if len(lines) > 2 else ""
        r_rdma_cnt = int(lines[3]) if len(lines) > 3 and lines[3].isdigit() else 0
        r_fam, _, _ = _parse_chip_identity(r_brand)
        nodes.append(
            {
                "node_id": node_id,
                "role": "worker",
                "chip_brand": r_brand,
                "chip_family": r_fam,
                "ram_gib": round(r_mem / (1024 ** 3), 1) if r_mem else 0.0,
                "macos_version": r_macos,
                "rdma_devices_count": r_rdma_cnt,
                "reachable": True,
            }
        )

        # Measure ping latency (us)
        ping_us = 0.0
        ping_out = _run_cmd(["ping", "-c", "3", "-W", "1000", peer], timeout=6.0)
        m_ping = re.search(r"=\s*[\d.]+/([\d.]+)/", ping_out)
        if m_ping:
            ping_us = round(float(m_ping.group(1)) * 1000.0, 1)

        # Measure quick 16 MiB SSH/socket pipe throughput (GB/s)
        bw_gbs = 0.0
        try:
            t0 = time.perf_counter()
            p = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", peer, "cat > /dev/null"],
                input=b"\x00" * (16 * 1024 * 1024),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15.0,
                check=False,
            )
            dt = max(1e-6, time.perf_counter() - t0)
            if p.returncode == 0:
                bw_gbs = round((16.0 / 1024.0) / dt, 3)
        except Exception:
            pass

        if rdma_devs and r_rdma_cnt > 0:
            link_type = "Thunderbolt 5 RDMA"
        elif tb_bridge and ping_us > 0 and ping_us < 600.0:
            link_type = "Thunderbolt IP Bridge"
        else:
            link_type = "LAN Ethernet"

        links.append(
            {
                "src": "node_0",
                "dst": node_id,
                "link_type": link_type,
                "ping_latency_us": ping_us,
                "measured_socket_bw_gbs": bw_gbs,
            }
        )

    total_ram = round(sum(float(n.get("ram_gib", 0.0)) for n in nodes), 1)
    primary_link = links[0]["link_type"] if links else "Single-Node UMA"
    return {
        "node_count": len(nodes),
        "total_cluster_ram_gib": total_ram,
        "primary_link_type": primary_link,
        "nodes": nodes,
        "links": links,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage B — <3s Empirical Silicon Roofline Micro-Profiler
# ─────────────────────────────────────────────────────────────────────────────
def run_silicon_microprofile(ram_gib: float = 32.0) -> dict[str, Any]:
    """Measure empirical DRAM BW, SLC BW, FP16/4-bit TFLOPS, dispatch floor, DVFS wake & IOReport."""
    t_start = time.perf_counter()
    try:
        import mlx.core as mx
    except ImportError:
        return {
            "available": False,
            "reason": "mlx not installed in current Python environment",
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        }

    # 0. Idle IOReport baseline (0.20s)
    ioreport_available = (NATIVE_DIR / "libioreport_telemetry.dylib").exists()
    idle_tel: dict[str, Any] = {}
    with IOReportMonitor() as mon:
        mon.begin()
        time.sleep(0.20)
        idle_tel = mon.end(generated_tokens=0)

    # 1. Empirical DRAM Streaming Bandwidth (128-192 MB outside SLC)
    dram_mb = 128 if ram_gib <= 12.0 else 192
    n_dram = (dram_mb * 1024 * 1024) // 4  # float32 elements
    x_dram = mx.ones((n_dram,), dtype=mx.float32)
    mx.eval(x_dram)
    # Warmup
    y_dram = x_dram + 1.0
    mx.eval(y_dram)
    dram_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        y_dram = x_dram + 1.0
        mx.eval(y_dram)
        dram_times.append(max(1e-6, time.perf_counter() - t0))
    dram_bytes_moved = float(n_dram * 4 * 2)  # 1 read + 1 write
    dram_bw_gbs = round((dram_bytes_moved / min(dram_times)) / 1e9, 2)
    del x_dram, y_dram

    # 2. Empirical SLC Hot Working-Set Bandwidth (8 MB resident in SLC, batched to amortize dispatch)
    slc_mb = 8
    n_slc = (slc_mb * 1024 * 1024) // 4
    x_slc = mx.ones((n_slc,), dtype=mx.float32)
    mx.eval(x_slc)
    slc_chain = 16
    y_slc = x_slc
    for _ in range(4):
        y_slc = y_slc + 1.0
    mx.eval(y_slc)
    slc_times: list[float] = []
    for _ in range(4):
        t0 = time.perf_counter()
        y_slc = x_slc
        for _ in range(slc_chain):
            y_slc = y_slc + 1.0
        mx.eval(y_slc)
        slc_times.append(max(1e-6, time.perf_counter() - t0))
    slc_bytes_moved = float(n_slc * 4 * 2 * slc_chain)
    slc_bw_gbs = round((slc_bytes_moved / min(slc_times)) / 1e9, 2)
    slc_multiplier = round(slc_bw_gbs / max(1e-6, dram_bw_gbs), 2)
    del x_slc, y_slc

    # 3. Empirical Peak FP16 GEMM TFLOPS + 4-Bit quantized_matmul TFLOPS + Load IOReport
    dim = 2048 if ram_gib <= 12.0 else 4096
    a16 = mx.random.normal((dim, dim)).astype(mx.float16)
    b16 = mx.random.normal((dim, dim)).astype(mx.float16)
    mx.eval(a16, b16)
    c16 = a16 @ b16
    mx.eval(c16)

    fp16_times: list[float] = []
    with IOReportMonitor() as mon:
        mon.begin()
        for _ in range(6):
            t0 = time.perf_counter()
            c16 = a16 @ b16
            mx.eval(c16)
            fp16_times.append(max(1e-6, time.perf_counter() - t0))
        load_tel = mon.end(generated_tokens=0)

    flops = 2.0 * dim * dim * dim
    fp16_tflops = round((flops / min(fp16_times)) / 1e12, 2)
    del c16

    # 4-bit quantized_matmul TFLOPS
    q4_tflops = 0.0
    try:
        qw, scales, biases = mx.quantize(b16, group_size=64, bits=4)
        mx.eval(qw, scales, biases)
        cq = mx.quantized_matmul(a16, qw, scales, biases, transpose=True, group_size=64, bits=4)
        mx.eval(cq)
        q4_times: list[float] = []
        for _ in range(4):
            t0 = time.perf_counter()
            cq = mx.quantized_matmul(a16, qw, scales, biases, transpose=True, group_size=64, bits=4)
            mx.eval(cq)
            q4_times.append(max(1e-6, time.perf_counter() - t0))
        q4_tflops = round((flops / min(q4_times)) / 1e12, 2)
        del qw, scales, biases, cq
    except Exception:
        q4_tflops = 0.0
    del a16, b16

    ridge_point = round((fp16_tflops * 1000.0) / max(1e-6, dram_bw_gbs), 2)

    # 4. Metal Dispatch Floor (us/dispatch) & DVFS Idle Wake Latency (us)
    tiny = mx.array([1.0], dtype=mx.float32)
    mx.eval(tiny)
    disp_iters = 80
    t0 = time.perf_counter()
    for _ in range(disp_iters):
        tiny = tiny + 1.0
        mx.eval(tiny)
    dispatch_floor_us = round(((time.perf_counter() - t0) * 1e6) / disp_iters, 2)

    # DVFS wake latency: 1024x1024 FP16 GEMM hot (0ms sleep) vs after 10ms idle sleep
    a_sm = mx.ones((1024, 1024), dtype=mx.float16)
    b_sm = mx.ones((1024, 1024), dtype=mx.float16)
    mx.eval(a_sm, b_sm)
    for _ in range(3):
        mx.eval(a_sm @ b_sm)
    hot_us_list: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        mx.eval(a_sm @ b_sm)
        hot_us_list.append((time.perf_counter() - t0) * 1e6)
    hot_med_us = percentile(hot_us_list, 50.0)

    cold_us_list: list[float] = []
    for _ in range(3):
        time.sleep(0.010)
        t0 = time.perf_counter()
        mx.eval(a_sm @ b_sm)
        cold_us_list.append((time.perf_counter() - t0) * 1e6)
    cold_med_us = percentile(cold_us_list, 50.0)
    dvfs_wake_us = round(max(0.0, cold_med_us - hot_med_us), 1)
    del a_sm, b_sm, tiny

    return {
        "available": True,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "dram_streaming_bw_gbs": dram_bw_gbs,
        "dram_buffer_mb": dram_mb,
        "slc_hot_bw_gbs": slc_bw_gbs,
        "slc_multiplier": slc_multiplier,
        "fp16_gemm_tflops": fp16_tflops,
        "q4_matmul_tflops": q4_tflops,
        "gemm_dim": dim,
        "empirical_ridge_point_flops_per_byte": ridge_point,
        "metal_dispatch_floor_us": dispatch_floor_us,
        "dvfs_idle_wake_us": dvfs_wake_us,
        "ioreport_available": ioreport_available,
        "idle_gpu_watts": float(idle_tel.get("gpu_watts", 0.0)),
        "idle_ane_watts": float(idle_tel.get("ane_watts", 0.0)),
        "idle_cpu_watts": float(idle_tel.get("cpu_watts", 0.0)),
        "idle_package_watts": float(idle_tel.get("package_watts", 0.0)),
        "load_gpu_watts": float(load_tel.get("gpu_watts", 0.0)),
        "load_ane_watts": float(load_tel.get("ane_watts", 0.0)),
        "load_cpu_watts": float(load_tel.get("cpu_watts", 0.0)),
        "load_package_watts": float(load_tel.get("package_watts", 0.0)),
        "peak_gpu_mhz": float(load_tel.get("gpu_avg_freq_mhz", 0.0)),
        "load_gpu_active_residency_pct": float(load_tel.get("gpu_active_residency_pct", 0.0)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage C — RAM-Safe Auto-Tiered Model Matrix & Diagnostic Profiling
# ─────────────────────────────────────────────────────────────────────────────
def select_model_tier(
    ram_gib: float,
    quick: bool = False,
    full: bool = False,
    tier_override: str = "auto",
    has_cluster: bool = False,
) -> dict[str, Any]:
    """Select RAM-safe model list, prompt lengths, and RAG concurrencies."""
    if tier_override != "auto":
        tier = tier_override
    elif quick:
        tier = "tiny"
    elif has_cluster or ram_gib >= 64.0:
        tier = "large"
    elif ram_gib >= 32.0:
        tier = "medium"
    elif ram_gib >= 16.0:
        tier = "small"
    else:
        tier = "tiny"

    models = ["Qwen3-0.6B-4bit", "Llama-3.2-1B-Instruct-4bit"]
    rag_concurrencies: list[int] = []
    if tier in ("small", "medium", "large"):
        models.append("Qwen2.5-7B-Instruct-4bit")
        rag_concurrencies = [1, 8]
    if tier in ("medium", "large"):
        models.append("Qwen3-30B-A3B-4bit")
        rag_concurrencies = [1, 8, 16]
    if tier == "large":
        rag_concurrencies = [1, 8, 16, 32]
        if full and (ram_gib >= 64.0 or has_cluster):
            models.append("Llama-3.3-70B-Instruct-4bit")

    prompt_lengths = [512] if quick else [512, 2048]
    max_new_tokens = 64 if quick else 128
    return {
        "tier": tier,
        "models": models,
        "prompt_lengths": prompt_lengths,
        "max_new_tokens": max_new_tokens,
        "rag_concurrencies": [] if quick else rag_concurrencies,
    }


def resolve_model_path(model_spec: str, allow_download: bool = True) -> tuple[Path | None, dict[str, Any]]:
    """Resolve a catalog ID, Hugging Face repo ID, or local path to a local checkpoint directory."""
    p = Path(model_spec).expanduser()
    if p.exists() and p.is_dir():
        meta = MODEL_CATALOG.get(
            p.name,
            {
                "id": p.name,
                "repo_id": p.name,
                "arch": "unknown",
                "active_params_b": 1.0,
                "total_params_b": 1.0,
                "active_weight_gb": 0.6,
                "total_weight_gb": 0.6,
                "metal4_supported": True,
                "min_ram_gib": 8.0,
            },
        )
        return p, meta

    meta = MODEL_CATALOG.get(model_spec)
    if meta is None:
        short = model_spec.split("/")[-1]
        meta = MODEL_CATALOG.get(
            short,
            {
                "id": short,
                "repo_id": model_spec,
                "arch": "unknown",
                "active_params_b": 1.0,
                "total_params_b": 1.0,
                "active_weight_gb": 0.6,
                "total_weight_gb": 0.6,
                "metal4_supported": True,
                "min_ram_gib": 8.0,
            },
        )

    short_id = meta["id"]
    for cache_root in _LOCAL_CACHE_ROOTS:
        cand = cache_root / short_id
        if cand.exists() and (cand / "config.json").exists():
            return cand, meta

    if not allow_download:
        return None, meta

    try:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=meta["repo_id"])
        return Path(local_dir), meta
    except Exception:
        return None, meta


def diagnose_bottleneck(record: dict[str, Any]) -> str:
    """Classify the primary hardware/software bottleneck for a benchmark record."""
    if int(record.get("ioaccel_recovery_delta", 0)) > 0:
        return f"IOACCEL_RECOVERY_DETECTED ({record['ioaccel_recovery_delta']} resets)"
    cltm = float(record.get("gpu_thermal_throttled_pct", 0.0))
    if cltm > 2.0:
        return f"CLTM_THERMAL_THROTTLE ({cltm:.1f}%)"
    if int(record.get("swapouts_delta", 0)) > 0:
        return f"SWAP_PRESSURE ({record['swapouts_delta']} swapouts)"
    comp = int(record.get("compressions_delta", 0))
    decomp = int(record.get("decompressions_delta", 0))
    if comp > 500 or decomp > 500:
        return f"WKDM_MEMORY_COMPRESSION_ACTIVE ({comp}/{decomp} pages)"
    disk_r = float(record.get("disk_read_mib_delta", 0.0))
    if disk_r > 64.0:
        return f"COLD_DISK_PAGEIN ({disk_r:.1f} MiB read)"
    mlx_mem = record.get("mlx_memory") or {}
    if float(mlx_mem.get("cache_fragmentation_pct", 0.0)) > 45.0 and float(mlx_mem.get("cache_mib", 0.0)) > 256.0:
        return f"METAL_CACHE_FRAGMENTATION ({mlx_mem['cache_fragmentation_pct']:.0f}% cache)"
    dvfs_ret = float(record.get("dvfs_clock_retention_pct", 0.0))
    if 0.0 < dvfs_ret < 85.0:
        return f"DVFS_THROTTLED ({dvfs_ret:.0f}% clock)"
    residency = float(record.get("gpu_active_residency_pct", 0.0))
    if 0.0 < residency < 90.0:
        return f"DISPATCH_GAP_LOW_RESIDENCY ({residency:.0f}%)"
    dram_pct = float(record.get("dram_roofline_pct", 0.0))
    comp_pct = float(record.get("compute_roofline_pct", 0.0))
    if dram_pct >= 80.0:
        return f"DRAM_ROOFLINE_BOUND ({dram_pct:.0f}%)"
    if 0.0 < comp_pct < 60.0 and 0.0 < dram_pct < 60.0:
        return f"PREFILL_COMPUTE_GAP ({comp_pct:.0f}%)"
    if dram_pct > 0.0:
        return f"MEMORY_EFFICIENCY_GAP ({dram_pct:.0f}%)"
    return "UNCLASSIFIED"


def compute_diagnostics(
    record: dict[str, Any],
    model_meta: dict[str, Any],
    microprofile: dict[str, Any],
) -> dict[str, Any]:
    """Attach empirical roofline percentages and bottleneck diagnosis to a benchmark record."""
    rec = dict(record)
    dec_tps = float(rec.get("decode_tok_s", 0.0))
    pp_tps = float(rec.get("prefill_tok_s", 0.0))
    active_wt_gb = float(model_meta.get("active_weight_gb", 0.0))
    active_params_b = float(model_meta.get("active_params_b", 0.0))

    emp_dram = float(microprofile.get("dram_streaming_bw_gbs", 0.0))
    emp_fp16 = float(microprofile.get("fp16_gemm_tflops", 0.0))
    peak_mhz = float(microprofile.get("peak_gpu_mhz", 0.0))

    achieved_dram = round(active_wt_gb * dec_tps, 2) if (active_wt_gb > 0 and dec_tps > 0) else 0.0
    dram_pct = round((achieved_dram / emp_dram) * 100.0, 1) if (emp_dram > 0 and achieved_dram > 0) else 0.0

    achieved_tf = round((2.0 * active_params_b * 1e9 * pp_tps) / 1e12, 2) if (active_params_b > 0 and pp_tps > 0) else 0.0
    comp_pct = round((achieved_tf / emp_fp16) * 100.0, 1) if (emp_fp16 > 0 and achieved_tf > 0) else 0.0

    avg_mhz = float(rec.get("gpu_avg_freq_mhz", 0.0))
    dvfs_ret = round((avg_mhz / peak_mhz) * 100.0, 1) if (peak_mhz > 0 and avg_mhz > 0) else 0.0

    rec["achieved_dram_bw_gbs"] = achieved_dram
    rec["dram_roofline_pct"] = dram_pct
    rec["achieved_prefill_tflops"] = achieved_tf
    rec["compute_roofline_pct"] = comp_pct
    rec["dvfs_clock_retention_pct"] = dvfs_ret
    rec["bottleneck_diagnosis"] = diagnose_bottleneck(rec) if rec.get("status") == "PASS" else rec.get("status", "ERROR")
    return rec


def _run_engine_subprocess(
    engine: str,
    model_meta: dict[str, Any],
    model_dir: Path,
    prompt_lengths: list[int],
    max_new_tokens: int,
    py_bin: str,
    dump_memory: bool = False,
    deep_profile: bool = False,
) -> list[dict[str, Any]]:
    """Run one engine mode in an isolated subprocess with uniform IOReport + forensics telemetry."""
    if engine == "mlx_lm":
        script = r"""
import json, os, sys, time
from pathlib import Path
import mlx.core as mx
import mlx_lm
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text
from forensics_profiler import capture_mlx_metal_memory_snapshot, capture_process_memory_dump

model_dir, plens, max_new = sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
dump_mem = (os.environ.get("SILICON_DUMP_MEMORY", "0") == "1")
cap_ts = (os.environ.get("SILICON_CAPTURE_TIMESERIES", "0") == "1")
t0 = time.perf_counter()
model, tok = load(model_dir)
cold_ms = (time.perf_counter() - t0) * 1000.0
sampler = make_sampler(temp=0.0)
for _ in stream_generate(model, tok, prompt="Warmup Apple Silicon test.", max_tokens=4, sampler=sampler):
    pass
mx.synchronize()

rows = []
with IOReportMonitor(capture_timeseries=cap_ts) as mon:
    for plen in plens:
        prompt = make_standard_prompt(plen)
        mx.synchronize()
        mon.begin()
        t_req = time.perf_counter()
        tok_times, pieces, last_resp = [], [], None
        for r in stream_generate(model, tok, prompt=prompt, max_tokens=max_new, sampler=sampler):
            tok_times.append(time.perf_counter())
            pieces.append(r.text)
            last_resp = r
        mx.synchronize()
        gen_toks = int(getattr(last_resp, "generation_tokens", len(tok_times))) if last_resp else len(tok_times)
        tel = mon.end(generated_tokens=gen_toks)
        mlx_mem = capture_mlx_metal_memory_snapshot()
        mem_dump = capture_process_memory_dump(os.getpid(), include_raw_text=dump_mem)
        ttft_ms = (tok_times[0] - t_req) * 1000.0 if tok_times else 0.0
        txt = "".join(pieces)
        rows.append({
            "prompt_target": plen,
            "prompt_tokens": int(getattr(last_resp, "prompt_tokens", 0)) if last_resp else 0,
            "generated_tokens": gen_toks,
            "prefill_tok_s": round(float(getattr(last_resp, "prompt_tps", 0.0)), 2) if last_resp else 0.0,
            "decode_tok_s": round(float(getattr(last_resp, "generation_tps", 0.0)), 2) if last_resp else 0.0,
            "ttft_ms": round(ttft_ms, 2),
            "itl": compute_itl_stats(tok_times),
            "cold_load_ms": round(cold_ms, 1),
            "output_sha256_prefix": hash_text(txt),
            "tel": tel,
            "mlx_memory": mlx_mem,
            "memory_dump": mem_dump,
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "version": getattr(mlx_lm, "__version__", "unknown"), "rows": rows}))
"""
    elif engine == "siliconllm_metal4":
        script = r"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from transformers import AutoTokenizer
from metal4_v4_runtime import Metal4V4Runtime
from telemetry_wrap import IOReportMonitor, make_standard_prompt, hash_text

model_dir, plens, max_new = sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(model_dir)
rt = Metal4V4Runtime()
m4 = rt.load_model(model_dir)
cold_ms = (time.perf_counter() - t0) * 1000.0
_ = m4.generate_greedy(tok.encode("Warmup Metal 4 test.")[:32], max_new_tokens=4)

rows = []
with IOReportMonitor() as mon:
    for plen in plens:
        ids = tok.encode(make_standard_prompt(plen))
        mon.begin()
        out_ids, p_sec, d_sec = m4.generate_greedy(ids, max_new_tokens=max_new)
        tel = mon.end(generated_tokens=len(out_ids))
        p_sec, d_sec = max(1e-6, p_sec), max(1e-6, d_sec)
        n_dec = max(1, len(out_ids) - 1) if len(out_ids) > 1 else len(out_ids)
        itl_ms = round((d_sec * 1000.0) / n_dec, 3)
        txt = tok.decode(out_ids)
        rows.append({
            "prompt_target": plen,
            "prompt_tokens": len(ids),
            "generated_tokens": len(out_ids),
            "prefill_tok_s": round(len(ids) / p_sec, 2),
            "decode_tok_s": round(n_dec / d_sec, 2),
            "ttft_ms": round(p_sec * 1000.0, 2),
            "itl": {"itl_p50_ms": itl_ms, "itl_p95_ms": itl_ms, "itl_p99_ms": itl_ms, "itl_max_ms": itl_ms},
            "cold_load_ms": round(cold_ms, 1),
            "output_sha256_prefix": hash_text(txt),
            "tel": tel,
        })
m4.close()
print("__JSON_RESULT__" + json.dumps({"ok": True, "version": "5.1-metal4", "rows": rows}))
"""
    elif engine == "siliconllm_cpp":
        script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from cpp_engine import NativeSiliconEngine
from telemetry_wrap import IOReportMonitor, make_standard_prompt, hash_text
from forensics_profiler import capture_mlx_metal_memory_snapshot

model_dir, plens, max_new = sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
t0 = time.perf_counter()
model, tok = load(model_dir)
eng = NativeSiliconEngine(model)
cold_ms = (time.perf_counter() - t0) * 1000.0
w_ids = tok.encode("Warmup SiliconLLM C++ engine test.")
if len(w_ids) < 16:
    w_ids = w_ids * 4
_ = eng.generate_greedy_b1(w_ids[:32], max_new_tokens=4)
mx.synchronize()

rows = []
with IOReportMonitor() as mon:
    for plen in plens:
        ids = tok.encode(make_standard_prompt(plen))
        mx.synchronize()
        mon.begin()
        toks, st = eng.generate_greedy_b1(ids, max_new_tokens=max_new)
        mx.synchronize()
        tel = mon.end(generated_tokens=len(toks))
        p_sec = max(1e-6, float(st["prefill_seconds"]))
        d_sec = max(1e-6, float(st["decode_seconds"]))
        itl_ms = round((d_sec * 1000.0) / max(1, len(toks)), 3)
        txt = tok.decode(toks)
        rows.append({
            "prompt_target": plen,
            "prompt_tokens": len(ids),
            "generated_tokens": len(toks),
            "prefill_tok_s": round(len(ids) / p_sec, 2),
            "decode_tok_s": round(float(st["decode_tok_per_sec"]), 2),
            "ttft_ms": round(p_sec * 1000.0, 2),
            "itl": {"itl_p50_ms": itl_ms, "itl_p95_ms": itl_ms, "itl_p99_ms": itl_ms, "itl_max_ms": itl_ms},
            "cold_load_ms": round(cold_ms, 1),
            "output_sha256_prefix": hash_text(txt),
            "tel": tel,
            "mlx_memory": capture_mlx_metal_memory_snapshot(),
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "version": "5.1-cpp", "rows": rows}))
"""
    elif engine == "siliconllm_selfspec":
        script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from bitplane_spec import BitPlaneSelfSpecEngine
from telemetry_wrap import IOReportMonitor, make_standard_prompt, hash_text
from forensics_profiler import capture_mlx_metal_memory_snapshot

model_dir, plens, max_new = sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
t0 = time.perf_counter()
model, tok = load(model_dir)
eng = BitPlaneSelfSpecEngine(model, draft_k=5, moe_draft_topk=2, convert_in_place=True)
cold_ms = (time.perf_counter() - t0) * 1000.0
w_ids = tok.encode("Warmup SiliconLLM self-spec test.")
if len(w_ids) < 16:
    w_ids = w_ids * 4
_ = eng.generate_greedy(w_ids[:32], max_new_tokens=8)
mx.synchronize()

rows = []
with IOReportMonitor() as mon:
    for plen in plens:
        ids = tok.encode(make_standard_prompt(plen))
        mx.synchronize()
        mon.begin()
        res = eng.generate_greedy(ids, max_new_tokens=max_new)
        mx.synchronize()
        tel = mon.end(generated_tokens=len(res.tokens))
        p_sec, d_sec = max(1e-6, float(res.prefill_sec)), max(1e-6, float(res.decode_sec))
        itl_ms = round((d_sec * 1000.0) / max(1, len(res.tokens) - 1), 3)
        txt = tok.decode(res.tokens)
        rows.append({
            "prompt_target": plen,
            "prompt_tokens": len(ids),
            "generated_tokens": len(res.tokens),
            "prefill_tok_s": round(len(ids) / p_sec, 2),
            "decode_tok_s": round(float(res.decode_tok_s), 2),
            "ttft_ms": round(p_sec * 1000.0, 2),
            "itl": {"itl_p50_ms": itl_ms, "itl_p95_ms": itl_ms, "itl_p99_ms": itl_ms, "itl_max_ms": itl_ms},
            "cold_load_ms": round(cold_ms, 1),
            "output_sha256_prefix": hash_text(txt),
            "tel": tel,
            "mlx_memory": capture_mlx_metal_memory_snapshot(),
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "version": "5.1-selfspec", "rows": rows}))
"""
    elif engine == "siliconllm_universal":
        script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from compiler.mlx_tracer import SiliconUniversalCompiler
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text
from forensics_profiler import capture_mlx_metal_memory_snapshot

model_dir, plens, max_new = sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
comp = SiliconUniversalCompiler()
ir = comp.compile_mlx_dir(model_dir)
t0 = time.perf_counter()
model, tok = load(model_dir)
comp.compile_and_bind(model, ir)
cold_ms = (time.perf_counter() - t0) * 1000.0
_ = comp.generate_greedy(model, list(tok.encode("Warmup universal bound test.")), max_new_tokens=4)
mx.synchronize()

rows = []
with IOReportMonitor() as mon:
    for plen in plens:
        ids = list(tok.encode(make_standard_prompt(plen)))
        mx.synchronize()
        mon.begin()
        res = comp.generate_greedy(model, ids, max_new_tokens=max_new)
        tel = mon.end(generated_tokens=res["generated_tokens"])
        txt = tok.decode(res["generated_ids"])
        rows.append({
            "prompt_target": plen,
            "prompt_tokens": res["prompt_tokens"],
            "generated_tokens": res["generated_tokens"],
            "prefill_tok_s": res["prefill_tok_s"],
            "decode_tok_s": res["decode_tok_s"],
            "ttft_ms": res["ttft_ms"],
            "itl": compute_itl_stats(res["tok_times"]),
            "cold_load_ms": round(cold_ms, 1),
            "output_sha256_prefix": hash_text(txt),
            "tel": tel,
            "mlx_memory": capture_mlx_metal_memory_snapshot(),
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "version": "5.1-universal", "rows": rows}))
"""
    else:
        return []

    records: list[dict[str, Any]] = []
    sub_env = os.environ.copy()
    if dump_memory or deep_profile:
        sub_env["SILICON_DUMP_MEMORY"] = "1"
        sub_env["SILICON_CAPTURE_TIMESERIES"] = "1"
    deep_artifacts: dict[str, Any] = {}
    try:
        if deep_profile:
            from forensics_profiler import capture_cpu_callstack_sample, capture_xctrace_metal_timeline

            p_sub = subprocess.Popen(
                [py_bin, "-c", script, str(ROOT), str(model_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=sub_env,
            )
            time.sleep(0.5)
            if p_sub.poll() is None:
                deep_artifacts["cpu_callstack_sample"] = capture_cpu_callstack_sample(p_sub.pid, duration_s=1.0)
            if p_sub.poll() is None:
                deep_artifacts["xctrace_metal_timeline"] = capture_xctrace_metal_timeline(p_sub.pid, duration_s=1.5)
            stdout_s, stderr_s = p_sub.communicate(timeout=420)
            proc = subprocess.CompletedProcess(p_sub.args, p_sub.returncode, stdout_s, stderr_s)
        else:
            proc = subprocess.run(
                [py_bin, "-c", script, str(ROOT), str(model_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
                capture_output=True,
                text=True,
                timeout=420,
                env=sub_env,
            )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-300:]
            for plen in prompt_lengths:
                records.append(
                    {
                        "model_id": model_meta["id"],
                        "engine": engine,
                        "engine_version": "unknown",
                        "workload": f"single_pp{plen}_tg{max_new_tokens}",
                        "status": "ERROR",
                        "error_note": err,
                    }
                )
            return records
        payload = json.loads(m.group(1))
        ver = str(payload.get("version", "unknown"))
        for row in payload["rows"]:
            tel = row.get("tel", {})
            itl = row.get("itl", {})
            dec_tps = float(row.get("decode_tok_s", 0.0))
            gpu_w = float(tel.get("gpu_watts", 0.0))
            pkg_w = float(tel.get("package_watts", 0.0))
            gpu_mj = float(tel.get("gpu_mj_per_tok", 0.0))
            pkg_mj = float(tel.get("package_mj_per_tok", 0.0))
            if gpu_mj <= 0.0 and gpu_w > 0.05 and dec_tps > 0.0:
                gpu_mj = round((gpu_w * 1000.0) / dec_tps, 2)
            if pkg_mj <= 0.0 and pkg_w > 0.05 and dec_tps > 0.0:
                pkg_mj = round((pkg_w * 1000.0) / dec_tps, 2)
            rec_obj: dict[str, Any] = {
                "model_id": model_meta["id"],
                "engine": engine,
                "engine_version": ver,
                "workload": f"single_pp{row['prompt_target']}_tg{max_new_tokens}",
                "status": "PASS",
                "prefill_tok_s": float(row.get("prefill_tok_s", 0.0)),
                "decode_tok_s": dec_tps,
                "ttft_ms": float(row.get("ttft_ms", 0.0)),
                "itl_p50_ms": float(itl.get("itl_p50_ms", 0.0)),
                "itl_p95_ms": float(itl.get("itl_p95_ms", 0.0)),
                "itl_p99_ms": float(itl.get("itl_p99_ms", 0.0)),
                "itl_max_ms": float(itl.get("itl_max_ms", 0.0)),
                "cold_load_ms": float(row.get("cold_load_ms", 0.0)),
                "prompt_tokens": int(row.get("prompt_tokens", 0)),
                "generated_tokens": int(row.get("generated_tokens", 0)),
                "output_sha256_prefix": str(row.get("output_sha256_prefix", "")),
                "gpu_watts": gpu_w,
                "gpu_core_watts": float(tel.get("gpu_core_watts", gpu_w)),
                "gpu_sram_watts": float(tel.get("gpu_sram_watts", 0.0)),
                "ane_watts": float(tel.get("ane_watts", 0.0)),
                "cpu_watts": float(tel.get("cpu_watts", 0.0)),
                "dram_watts": float(tel.get("dram_watts", 0.0)),
                "package_watts": pkg_w,
                "gpu_mj_per_tok": gpu_mj,
                "package_mj_per_tok": pkg_mj,
                "gpu_avg_freq_mhz": float(tel.get("gpu_avg_freq_mhz", 0.0)),
                "gpu_min_freq_mhz": float(tel.get("gpu_min_freq_mhz", 0.0)),
                "gpu_p10_freq_mhz": float(tel.get("gpu_p10_freq_mhz", 0.0)),
                "gpu_max_watts": float(tel.get("gpu_max_watts", 0.0)),
                "gpu_active_residency_pct": float(tel.get("gpu_active_residency_pct", 0.0)),
                "gpu_pstates_pct": tel.get("gpu_pstates_pct", {}),
                "gpu_thermal_throttled_pct": float(tel.get("gpu_thermal_throttled_pct", 0.0)),
                "afr_active_pct": float(tel.get("afr_active_pct", 0.0)),
                "gpu_throttle_events": tel.get("gpu_throttle_events", {}),
                "ioaccel_alloc_mib": float(tel.get("ioaccel_alloc_mib", 0.0)),
                "ioaccel_in_use_mib": float(tel.get("ioaccel_in_use_mib", 0.0)),
                "ioaccel_driver_mib": float(tel.get("ioaccel_driver_mib", 0.0)),
                "ioaccel_recovery_delta": int(tel.get("ioaccel_recovery_delta", 0)),
                "cpu_cluster_active_pct": tel.get("cpu_cluster_active_pct", {}),
                "raw_rail_watts": tel.get("raw_rail_watts", {}),
                "phys_footprint_peak_mib": float(tel.get("phys_footprint_peak_mib", 0.0)),
                "neural_footprint_peak_mib": float(tel.get("neural_footprint_peak_mib", 0.0)),
                "cpu_ipc": float(tel.get("cpu_ipc", 0.0)),
                "pcore_ipc": float(tel.get("pcore_ipc", 0.0)),
                "cpu_instructions_per_tok": float(tel.get("cpu_instructions_per_tok", 0.0)),
                "disk_read_mib_delta": float(tel.get("disk_read_mib_delta", 0.0)),
                "disk_write_mib_delta": float(tel.get("disk_write_mib_delta", 0.0)),
                "peak_rss_mib": float(tel.get("peak_rss_mib", 0.0)),
                "swapins_delta": int(tel.get("swapins_delta", 0)),
                "swapouts_delta": int(tel.get("swapouts_delta", 0)),
                "compressions_delta": int(tel.get("compressions_delta", 0)),
                "decompressions_delta": int(tel.get("decompressions_delta", 0)),
                "compressor_occupied_mib": float(tel.get("compressor_occupied_mib", 0.0)),
                "vm_pressure_level": int(tel.get("vm_pressure_level", 1)),
            }
            mlx_m = row.get("mlx_memory") or tel.get("mlx_memory")
            if mlx_m:
                rec_obj["mlx_memory"] = mlx_m
            mem_d = row.get("memory_dump") or tel.get("memory_dump")
            if mem_d:
                rec_obj["memory_dump"] = mem_d
            if (dump_memory or deep_profile) and tel.get("timeseries"):
                rec_obj["timeseries"] = tel["timeseries"]
            if deep_artifacts:
                rec_obj["deep_profile"] = deep_artifacts
            records.append(rec_obj)
    except Exception as exc:
        for plen in prompt_lengths:
            records.append(
                {
                    "model_id": model_meta["id"],
                    "engine": engine,
                    "engine_version": "unknown",
                    "workload": f"single_pp{plen}_tg{max_new_tokens}",
                    "status": "ERROR",
                    "error_note": str(exc)[:300],
                }
            )
    return records


def _probe_installed_competitors() -> list[dict[str, Any]]:
    """Detect optional installed competitors (`ollama`, `llama-bench`, `litert-lm`) on PATH or sibling venvs."""
    found: list[dict[str, Any]] = []
    litert_venv_bin = ROOT.parent / "competitors" / "venvs" / "litert_lm" / "bin" / "litert-lm"
    probes: list[tuple[str, str | None, list[str]]] = [
        ("ollama", shutil.which("ollama"), ["ollama", "--version"]),
        ("llama-bench", shutil.which("llama-bench"), ["llama-bench", "--version"]),
        (
            "litert-lm",
            shutil.which("litert-lm") or (str(litert_venv_bin) if litert_venv_bin.exists() else None),
            [shutil.which("litert-lm") or str(litert_venv_bin), "--version"],
        ),
    ]
    for name, bin_path, ver_cmd in probes:
        if bin_path:
            ver = (_run_cmd(ver_cmd, timeout=3.0).splitlines() or ["installed"])[0]
            found.append({"tool": name, "available": True, "version": ver})
    return found


def select_available_engines(
    hw: dict[str, Any],
    model_meta: dict[str, Any],
    quick: bool = False,
    engines_override: list[str] | None = None,
) -> list[str]:
    """Return the list of SiliconLLM + baseline engines applicable for this hardware & model."""
    if engines_override:
        return engines_override
    caps = hw.get("native_build_caps", {})
    engines: list[str] = []
    if caps.get("libmetal4_v4") and model_meta.get("metal4_supported", False):
        engines.append("siliconllm_metal4")
    if caps.get("libsilicon_engine"):
        engines.append("siliconllm_cpp")
    if not quick and (ROOT / "bitplane_spec.py").exists():
        engines.append("siliconllm_selfspec")
    if not quick and (ROOT / "compiler" / "mlx_tracer.py").exists():
        engines.append("siliconllm_universal")
    engines.append("mlx_lm")
    return engines


# ─────────────────────────────────────────────────────────────────────────────
# Stage D — Strict Zero-PII Scrubber, Regex Audit & Bundle Output
# ─────────────────────────────────────────────────────────────────────────────
_RE_USERS_PATH = re.compile(r"/(?:Users|home)/[^\s/\"',;:\])}>]+")
_RE_PRIVATE_IP = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3})\b"
)
_RE_MAC_ADDR = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")
_RE_SERIAL_KV = re.compile(r"(?i)(serial(?:\s*number)?|IOPlatformSerialNumber)\s*[:=]\s*['\"]?[A-Z0-9]{8,14}['\"]?")


def _get_local_pii_tokens() -> dict[str, Any]:
    """Collect local sensitive tokens (username, hostname, hardware serial) for scrubbing/auditing."""
    username = ""
    try:
        username = getpass.getuser()
    except Exception:
        pass
    hostname = ""
    try:
        hostname = socket.gethostname()
    except Exception:
        pass
    short_host = hostname.split(".")[0] if hostname else ""
    serial = ""
    ioreg_out = _run_cmd(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], timeout=2.0)
    m_ser = re.search(r'"IOPlatformSerialNumber"\s*=\s*"([^"]+)"', ioreg_out)
    if m_ser:
        serial = m_ser.group(1).strip()
    return {
        "username": username,
        "hostname": hostname,
        "short_host": short_host,
        "serial": serial,
    }


def scrub_pii(
    obj: Any,
    peer_hosts: list[str] | None = None,
    pii_tokens: dict[str, Any] | None = None,
) -> Any:
    """Recursively scrub OS usernames, hostnames, home paths, private IPs, MACs, and serials."""
    tokens = pii_tokens if pii_tokens is not None else _get_local_pii_tokens()
    if isinstance(obj, str):
        s = _RE_USERS_PATH.sub("<HOME>", obj)
        s = _RE_PRIVATE_IP.sub("<LAN_IP>", s)
        s = _RE_MAC_ADDR.sub("<MAC_ADDR>", s)
        s = _RE_SERIAL_KV.sub(r"\1: <SERIAL>", s)

        if peer_hosts:
            for idx, peer in enumerate(peer_hosts, start=1):
                if peer:
                    s = re.sub(re.escape(peer), f"node_{idx}", s, flags=re.IGNORECASE)

        serial = tokens.get("serial") or ""
        if len(serial) >= 8:
            s = s.replace(serial, "<SERIAL>")

        for host_tok in (tokens.get("hostname") or "", tokens.get("short_host") or ""):
            if len(host_tok) >= 3 and host_tok.lower() not in ("localhost", "apple", "mac"):
                s = re.sub(r"(?i)\b" + re.escape(host_tok) + r"\b", "<HOST>", s)

        user = tokens.get("username") or ""
        if len(user) >= 3 and user.lower() not in ("root", "user", "admin", "runner"):
            s = re.sub(r"(?i)\b" + re.escape(user) + r"\b", "<USER>", s)
        return s
    if isinstance(obj, list):
        return [scrub_pii(v, peer_hosts=peer_hosts, pii_tokens=tokens) for v in obj]
    if isinstance(obj, dict):
        return {k: scrub_pii(v, peer_hosts=peer_hosts, pii_tokens=tokens) for k, v in obj.items()}
    return obj


def audit_pii(
    text: str,
    peer_hosts: list[str] | None = None,
    pii_tokens: dict[str, Any] | None = None,
) -> list[str]:
    """Return a list of PII leak findings in `text`. Empty list means 100% clean."""
    tokens = pii_tokens if pii_tokens is not None else _get_local_pii_tokens()
    violations: list[str] = []

    if _RE_USERS_PATH.search(text):
        violations.append("Found unredacted /Users/<name> or /home/<name> path")
    if _RE_PRIVATE_IP.search(text):
        violations.append("Found unredacted private/LAN/link-local IPv4 address")
    if _RE_MAC_ADDR.search(text):
        violations.append("Found unredacted hardware MAC address")
    if _RE_SERIAL_KV.search(text):
        violations.append("Found unredacted hardware serial key-value pair")

    serial = tokens.get("serial") or ""
    if len(serial) >= 8 and serial in text:
        violations.append("Found local Apple hardware serial number")

    user = tokens.get("username") or ""
    if len(user) >= 3 and user.lower() not in ("root", "user", "admin", "runner"):
        if re.search(r"(?i)\b" + re.escape(user) + r"\b", text):
            violations.append("Found local OS username")

    for host_tok in (tokens.get("hostname") or "", tokens.get("short_host") or ""):
        if len(host_tok) >= 3 and host_tok.lower() not in ("localhost", "apple", "mac"):
            if re.search(r"(?i)\b" + re.escape(host_tok) + r"\b", text):
                violations.append("Found local machine hostname")

    for peer in peer_hosts or []:
        if peer and re.search(re.escape(peer), text, flags=re.IGNORECASE):
            violations.append("Found unredacted cluster peer hostname/IP")
    return violations


def render_markdown_report(bundle: dict[str, Any]) -> str:
    """Render a concise, GitHub-Issue-ready Markdown report with embedded JSON."""
    hw = bundle["hardware"]
    mp = bundle["microprofile"]
    cluster = bundle["cluster"]
    results = bundle.get("results", [])

    lines: list[str] = [
        f"## SiliconLLM Community Benchmark — {hw['chip_brand']} ({hw['ram_gib']} GiB, {cluster['node_count']}N)",
        "",
        "### Hardware & Toolchain",
        f"- **Chip:** `{hw['chip_brand']}` (`{hw['cpu_p_cores']}P+{hw['cpu_e_cores']}E` CPU, `{hw['gpu_cores']}`-core GPU, `{hw['ane_cores_est']}`-core ANE)",
        f"- **Unified Memory:** `{hw['ram_gib']} GiB` (wired limit `{hw['wired_limit_mb']} MiB`)",
        f"- **OS / Toolchain:** macOS `{hw['macos_version']}` (`{hw['macos_build']}`) · MLX `{hw['mlx_version']}` · Metal 4: `{hw['metal4_available']}` · NAX: `{hw['nax_available']}`",
        f"- **Power / Thermal:** `{hw['power_source']}` · Thermal `{hw['thermal_state']}` (`CPU_Speed_Limit={hw['cpu_speed_limit_pct']}%`)",
        f"- **Cluster Topology:** `{cluster['node_count']}N` (`{cluster['total_cluster_ram_gib']} GiB` total, `{cluster['primary_link_type']}`)",
        "",
    ]

    if mp.get("available"):
        lines.extend(
            [
                "### Empirical Silicon Roofline Micro-Profile",
                "| Metric | Measured Value |",
                "|---|---:|",
                f"| DRAM Streaming Bandwidth (`{mp['dram_buffer_mb']} MB`) | **{mp['dram_streaming_bw_gbs']} GB/s** |",
                f"| SLC Hot Bandwidth (`8 MB`) | **{mp['slc_hot_bw_gbs']} GB/s** (`{mp['slc_multiplier']}x` DRAM) |",
                f"| Peak FP16 GEMM (`{mp['gemm_dim']}³`) | **{mp['fp16_gemm_tflops']} TFLOPS** |",
                f"| Peak 4-Bit `quantized_matmul` | **{mp['q4_matmul_tflops']} TFLOPS** |",
                f"| Empirical Ridge Point | **{mp['empirical_ridge_point_flops_per_byte']} FLOPs/byte** |",
                f"| Metal Dispatch Floor / DVFS Wake (`10ms`) | `{mp['metal_dispatch_floor_us']} µs` / `{mp['dvfs_idle_wake_us']} µs` |",
                f"| IOReport Idle → Load GPU Power / Peak MHz | `{mp['idle_gpu_watts']} W → {mp['load_gpu_watts']} W` @ `{mp['peak_gpu_mhz']} MHz` |",
                "",
            ]
        )

    lines.extend(
        [
            "### Benchmark Results & Bottleneck Diagnosis",
            "| Model | Engine | Workload | Decode tok/s | Prefill tok/s | DRAM Roofline % | mJ/tok (GPU) | Swap | SHA256 | Diagnosis |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    if results:
        for r in results:
            if r.get("status") != "PASS":
                lines.append(
                    f"| `{r.get('model_id')}` | `{r.get('engine')}` | `{r.get('workload')}` | — | — | — | — | — | — | `{r.get('status')}` |"
                )
            else:
                lines.append(
                    f"| `{r['model_id']}` | `{r['engine']}` | `{r['workload']}` "
                    f"| **{r['decode_tok_s']:.1f}** | {r['prefill_tok_s']:.1f} "
                    f"| {r['dram_roofline_pct']:.1f}% | {r['gpu_mj_per_tok']:.1f} "
                    f"| {r['swapouts_delta']} | `{r['output_sha256_prefix'][:8]}` "
                    f"| `{r['bottleneck_diagnosis']}` |"
                )
    else:
        lines.append("| *(dry-run / no models executed)* | — | — | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "<details>",
            "<summary>Full Sanitized JSON Telemetry (Zero-PII Verified)</summary>",
            "",
            "```json",
            json.dumps(bundle, indent=2),
            "```",
            "</details>",
            "",
        ]
    )
    return "\n".join(lines)


def write_submission_bundle(
    bundle: dict[str, Any],
    submissions_dir: Path = DEFAULT_SUBMISSIONS_DIR,
    peer_hosts: list[str] | None = None,
) -> tuple[Path, Path]:
    """Scrub PII, run strict audit (aborting on any leak), and write .json + .md files."""
    pii_tokens = _get_local_pii_tokens()
    clean_bundle = scrub_pii(bundle, peer_hosts=peer_hosts, pii_tokens=pii_tokens)
    json_text = json.dumps(clean_bundle, indent=2) + "\n"
    md_text = render_markdown_report(clean_bundle)

    violations = audit_pii(json_text, peer_hosts=peer_hosts, pii_tokens=pii_tokens)
    violations.extend(audit_pii(md_text, peer_hosts=peer_hosts, pii_tokens=pii_tokens))
    if violations:
        uniq = sorted(set(violations))
        raise RuntimeError(f"Zero-PII audit FAILED — aborting submission: {'; '.join(uniq)}")

    submissions_dir.mkdir(parents=True, exist_ok=True)
    hw = clean_bundle["hardware"]
    nodes = clean_bundle["cluster"]["node_count"]
    ram_int = int(round(float(hw.get("ram_gib", 0.0))))
    utc_date = datetime.now(timezone.utc).strftime("%Y%m%d")
    short_id = clean_bundle.get("submission_id", uuid.uuid4().hex[:8])[:8]
    stem = f"{hw['chip_slug']}_{ram_int}g_{nodes}n_{utc_date}_{short_id}"

    json_path = submissions_dir / f"{stem}.json"
    md_path = submissions_dir / f"{stem}.md"
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path


# ─────────────────────────────────────────────────────────────────────────────
# Stage E — One-Command GitHub Issue & PR Submission
# ─────────────────────────────────────────────────────────────────────────────
def _top_highlight(bundle: dict[str, Any]) -> str:
    passed = [r for r in bundle.get("results", []) if r.get("status") == "PASS"]
    if passed:
        best = max(passed, key=lambda r: float(r.get("decode_tok_s", 0.0)))
        return f"{best['model_id']} {best['decode_tok_s']:.1f} tok/s ({best['engine']})"
    mp = bundle.get("microprofile", {})
    if mp.get("available"):
        return f"{mp['dram_streaming_bw_gbs']} GB/s DRAM, {mp['fp16_gemm_tflops']} TF FP16"
    return "Hardware Profile"


def submit_github_issue(bundle: dict[str, Any], md_path: Path, open_browser: bool = False) -> dict[str, Any]:
    """Submit sanitized report via `gh issue create`, or copy to clipboard & print pre-populated URL."""
    hw = bundle["hardware"]
    nodes = bundle["cluster"]["node_count"]
    ram_int = int(round(float(hw.get("ram_gib", 0.0))))
    title = f"[Community Benchmark] {hw['chip_brand']} ({ram_int} GiB, {nodes}N) — {_top_highlight(bundle)}"

    if shutil.which("gh"):
        auth = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True, check=False)
        if auth.returncode == 0:
            cmd = [
                "gh", "issue", "create",
                "--repo", GITHUB_REPO,
                "--title", title,
                "--label", "community-benchmark",
                "--body-file", str(md_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                # Retry without --label if contributor lacks label permission
                cmd_no_lbl = [
                    "gh", "issue", "create",
                    "--repo", GITHUB_REPO,
                    "--title", title,
                    "--body-file", str(md_path),
                ]
                res = subprocess.run(cmd_no_lbl, capture_output=True, text=True, check=False)
            if res.returncode == 0:
                url = res.stdout.strip().splitlines()[-1]
                print(f"[submit-issue] Created GitHub Issue: {url}")
                return {"submitted": True, "method": "gh_cli", "url": url}

    # Fallback: pbcopy + pre-populated GitHub New Issue URL
    md_content = md_path.read_text(encoding="utf-8")
    copied = False
    if shutil.which("pbcopy"):
        p = subprocess.run(["pbcopy"], input=md_content, text=True, check=False)
        copied = p.returncode == 0

    params = urlencode(
        {
            "template": "apple_silicon_benchmark.yml",
            "title": title,
            "chip_cluster": f"{hw['chip_brand']} ({nodes}N)",
            "uma_gib": f"{ram_int} GiB",
            "macos_version": f"macOS {hw['macos_version']} ({hw['macos_build']})",
        }
    )
    issue_url = f"https://github.com/{GITHUB_REPO}/issues/new?{params}"
    print(f"[submit-issue] Sanitized Markdown report saved to: {md_path}")
    if copied:
        print("[submit-issue] Report copied to macOS clipboard via pbcopy — paste directly into the Issue form.")
    print(f"[submit-issue] Open this URL to submit: {issue_url}")
    if open_browser and shutil.which("open"):
        subprocess.run(["open", issue_url], check=False)
    return {"submitted": False, "method": "manual_url", "url": issue_url, "copied_to_clipboard": copied}


def submit_github_pr(bundle: dict[str, Any], json_path: Path, md_path: Path) -> dict[str, Any]:
    """Create a clean git branch, stage ONLY the sanitized bundle, and open a PR via `gh`."""
    hw = bundle["hardware"]
    short_id = bundle.get("submission_id", "bench")[:8]
    branch = f"community-bench/{hw['chip_slug']}-{short_id}"
    nodes = bundle["cluster"]["node_count"]
    ram_int = int(round(float(hw.get("ram_gib", 0.0))))
    title = f"[Community Benchmark] {hw['chip_brand']} ({ram_int} GiB, {nodes}N)"

    if not shutil.which("gh"):
        print("[submit-pr] `gh` CLI not found. Manual PR commands:")
        print(f"  git checkout -b {branch}")
        print(f"  git add {json_path} {md_path}")
        print(f"  git commit -m \"{title}\"")
        print(f"  git push -u origin {branch}")
        return {"submitted": False, "method": "manual_git", "branch": branch}

    subprocess.run(["git", "-C", str(ROOT), "checkout", "-b", branch], check=True)
    subprocess.run(["git", "-C", str(ROOT), "add", str(json_path), str(md_path)], check=True)
    subprocess.run(["git", "-C", str(ROOT), "commit", "-m", title], check=True)
    subprocess.run(["gh", "repo", "fork", "--remote", "--clone=false"], cwd=str(ROOT), check=False)
    subprocess.run(["git", "-C", str(ROOT), "push", "-u", "origin", branch], check=True)
    pr = subprocess.run(
        [
            "gh", "pr", "create",
            "--repo", GITHUB_REPO,
            "--title", title,
            "--body-file", str(md_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if pr.returncode == 0:
        url = pr.stdout.strip().splitlines()[-1]
        print(f"[submit-pr] Created Pull Request: {url}")
        return {"submitted": True, "method": "gh_pr", "url": url, "branch": branch}
    print(f"[submit-pr] Branch pushed ({branch}), but `gh pr create` returned: {pr.stderr.strip()}")
    return {"submitted": False, "method": "gh_push_only", "branch": branch}


# ─────────────────────────────────────────────────────────────────────────────
# Main CLI Entrypoint
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SiliconLLM Crowdsourced Apple Silicon & Cluster Benchmark Kit")
    p.add_argument("--quick", action="store_true", help="Fast tiny-tier benchmark (~60s)")
    p.add_argument("--full", action="store_true", help="Include 70B on >=64 GiB Macs or clusters")
    p.add_argument("--tier", choices=["auto", "tiny", "small", "medium", "large"], default="auto")
    p.add_argument("--models", type=str, default="", help="Comma-separated model IDs or local paths")
    p.add_argument("--engines", type=str, default="", help="Comma-separated engine modes to run")
    p.add_argument("--cluster", type=str, default="", help="Comma-separated SSH peer hostnames/IPs")
    p.add_argument("--compare-installed", action="store_true", help="Probe installed ollama / llama-bench")
    p.add_argument("--dump-memory", action="store_true", help="Save full sanitized vmmap/footprint dumps & 20ms timeseries")
    p.add_argument("--deep-profile", action="store_true", help="Include --dump-memory + live 1ms CPU sample & xctrace Metal trace")
    p.add_argument("--submit-issue", action="store_true", help="Submit sanitized report as a GitHub Issue")
    p.add_argument("--submit-pr", action="store_true", help="Submit sanitized report as a GitHub PR")
    p.add_argument("--open-browser", action="store_true", help="Open GitHub Issue URL in browser if gh absent")
    p.add_argument("--dry-run", action="store_true", help="Fingerprint & plan only; do not run models")
    p.add_argument("--no-build", action="store_true", help="Accepted for wrapper compatibility")
    p.add_argument("--skip-microprofile", action="store_true", help="Skip Stage B micro-profiler")
    p.add_argument("--max-new-tokens", type=int, default=0, help="Override generated tokens per prompt")
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_SUBMISSIONS_DIR))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    submission_id = uuid.uuid4().hex[:8]
    peer_hosts = [h.strip() for h in args.cluster.split(",") if h.strip()]

    print("[Stage A] Collecting Apple Silicon hardware & toolchain fingerprint...")
    hw = collect_hardware_fingerprint()
    cluster = (
        probe_cluster_nodes(peer_hosts, hw)
        if peer_hosts
        else {
            "node_count": 1,
            "total_cluster_ram_gib": hw["ram_gib"],
            "primary_link_type": "Single-Node UMA",
            "nodes": [
                {
                    "node_id": "node_0",
                    "role": "coordinator",
                    "chip_brand": hw["chip_brand"],
                    "chip_family": hw["chip_family"],
                    "ram_gib": hw["ram_gib"],
                    "gpu_cores": hw["gpu_cores"],
                    "macos_version": hw["macos_version"],
                    "reachable": True,
                }
            ],
            "links": [],
        }
    )

    plan = select_model_tier(
        ram_gib=cluster["total_cluster_ram_gib"],
        quick=args.quick,
        full=args.full,
        tier_override=args.tier,
        has_cluster=bool(peer_hosts),
    )
    if args.models:
        plan["models"] = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.max_new_tokens > 0:
        plan["max_new_tokens"] = args.max_new_tokens
    engines_override = [e.strip() for e in args.engines.split(",") if e.strip()] or None

    print(
        f"  Chip: {hw['chip_brand']} | UMA: {hw['ram_gib']} GiB | "
        f"Tier: {plan['tier']} | Models: {', '.join(plan['models'])}"
    )

    if args.dry_run:
        mp = {"available": False, "reason": "skipped in --dry-run"}
        bundle = {
            "schema_version": SCHEMA_VERSION,
            "submission_id": submission_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "dry_run",
            "hardware": hw,
            "cluster": cluster,
            "microprofile": mp,
            "plan": plan,
            "installed_competitors": _probe_installed_competitors() if args.compare_installed else [],
            "results": [],
        }
        clean = scrub_pii(bundle, peer_hosts=peer_hosts)
        print(json.dumps(clean, indent=2))
        return 0

    print("[Stage B] Running <3s Empirical Silicon Roofline Micro-Profiler...")
    mp = (
        {"available": False, "reason": "skipped via --skip-microprofile"}
        if args.skip_microprofile
        else run_silicon_microprofile(ram_gib=hw["ram_gib"])
    )
    if mp.get("available"):
        print(
            f"  DRAM: {mp['dram_streaming_bw_gbs']} GB/s | SLC: {mp['slc_hot_bw_gbs']} GB/s ({mp['slc_multiplier']}x) | "
            f"FP16: {mp['fp16_gemm_tflops']} TF | Q4: {mp['q4_matmul_tflops']} TF | "
            f"Ridge: {mp['empirical_ridge_point_flops_per_byte']} FLOPs/B | "
            f"Dispatch: {mp['metal_dispatch_floor_us']} us | Wake: {mp['dvfs_idle_wake_us']} us"
        )

    print("[Stage C] Executing RAM-Safe Auto-Tiered Model Matrix...")
    results: list[dict[str, Any]] = []
    for model_spec in plan["models"]:
        model_dir, meta = resolve_model_path(model_spec, allow_download=True)
        if model_dir is None:
            results.append(
                {
                    "model_id": meta["id"],
                    "engine": "all",
                    "workload": "resolve",
                    "status": "SKIPPED",
                    "error_note": f"Could not resolve or download {model_spec}",
                }
            )
            continue
        engines = select_available_engines(hw, meta, quick=args.quick, engines_override=engines_override)
        for eng in engines:
            print(f"  Running {meta['id']} on {eng} (prompts={plan['prompt_lengths']}, max_new={plan['max_new_tokens']})...")
            recs = _run_engine_subprocess(
                engine=eng,
                model_meta=meta,
                model_dir=model_dir,
                prompt_lengths=plan["prompt_lengths"],
                max_new_tokens=plan["max_new_tokens"],
                py_bin=sys.executable,
                dump_memory=args.dump_memory,
                deep_profile=args.deep_profile,
            )
            for rec in recs:
                diag = compute_diagnostics(rec, meta, mp)
                results.append(diag)
                if diag.get("status") == "PASS":
                    print(
                        f"    -> {diag['workload']}: {diag['decode_tok_s']:.1f} tok/s decode, "
                        f"{diag['prefill_tok_s']:.1f} tok/s prefill, "
                        f"DRAM {diag['dram_roofline_pct']:.1f}%, {diag['bottleneck_diagnosis']}"
                    )

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "submission_id": submission_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if args.quick else ("full" if args.full else "auto"),
        "hardware": hw,
        "cluster": cluster,
        "microprofile": mp,
        "plan": plan,
        "installed_competitors": _probe_installed_competitors() if args.compare_installed else [],
        "results": results,
    }

    print("[Stage D] Running Strict Zero-PII Audit & Writing Bundle...")
    json_path, md_path = write_submission_bundle(
        bundle,
        submissions_dir=Path(args.output_dir),
        peer_hosts=peer_hosts,
    )
    print(f"  [PASS] Zero-PII audit passed.")
    print(f"  JSON: {json_path}")
    print(f"  MD:   {md_path}")

    if args.submit_issue:
        print("[Stage E] Submitting GitHub Issue...")
        submit_github_issue(bundle, md_path, open_browser=args.open_browser)
    if args.submit_pr:
        print("[Stage E] Submitting GitHub Pull Request...")
        submit_github_pr(bundle, json_path, md_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
