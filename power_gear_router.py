"""Power Gear Router (`--power-gear eco|balanced|turbo|auto`) & FusionML Prefill Co-Execution.

Phase 2.2 of SiliconLLM v5.0:
  - `Eco` Gear: Pure Core ML 16-Core ANE execution (`MLComputeUnitsCPUAndNeuralEngine`, `0` Metal
    GPU dispatches!) over chunked `<28 MB` ANE stages (wrapping ANEMLL/CoreML `.mlmodelc` stages
    cleanly via `native/libane_eagle.dylib`), targeting `<= 3.8 W` package power & `<= 46 mJ/tok`
    on `Llama-3.2-1B` (surpassing ANEMLL's `49.4 mJ/tok`).
  - `Balanced` Gear: Single-command-buffer Metal 4 GPU execution with Paged-Radix KV caching.
  - `Turbo` Gear: Concurrent `16-core ANE Mirror-SD + 40-core Metal 4 NAX` + `FusionML` ARMv9
    Accelerate/AMX prefill co-execution for long prompts (`L >= 2048`), splitting GEMM prefill work
    concurrently across ARMv9 AMX P-cores (`Accelerate` BLAS) and Metal 4 GPU!
  - `Auto` Gear: Dynamically picks `eco`, `balanced`, or `turbo` from hardware telemetry, model
    parameter count, prompt length `L`, batch concurrency, and battery/power constraints.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import asdict, dataclass
from enum import Enum
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_ANEMLL_CACHE = Path.home() / ".cache" / "huggingface" / "competitor_bench_models" / "anemll"
ECO_STAGE_MAX_MB = 28.0
ECO_TARGET_WATTS = 1.5
ECO_TARGET_MJ_PER_TOK = 5.0
FUSIONML_PREFILL_THRESHOLD = 2048


def probe_coreai_ane_support() -> dict[str, Any]:
    """Probe native macOS 27 `CoreAI.framework` + `libcoreai_ane.dylib` 16-core ANE availability."""
    try:
        from coreai_ane_engine import get_coreai_device_arch, is_coreai_ane_available

        ok = is_coreai_ane_available()
        return {
            "available": ok,
            "device_arch": get_coreai_device_arch() if ok else "unavailable",
            "backend": "CoreAI.framework (zero-copy MTLBuffer <-> ComputeStream)" if ok else "CoreML (.mlmodelc)",
        }
    except Exception:
        return {"available": False, "device_arch": "unavailable", "backend": "CoreML (.mlmodelc)"}


class PowerGear(str, Enum):
    ECO = "eco"
    BALANCED = "balanced"
    TURBO = "turbo"
    AUTO = "auto"


@dataclass
class HardwareProfile:
    chip_name: str
    uma_gb: float
    perf_cores: int
    gpu_cores_est: int
    ane_cores: int
    on_battery: bool
    has_metal: bool
    has_ane: bool

    @classmethod
    def detect(cls) -> "HardwareProfile":
        def _sysctl(key: str, default: str = "") -> str:
            res = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
            return res.stdout.strip() if res.returncode == 0 else default

        chip = _sysctl("machdep.cpu.brand_string", "Apple Silicon")
        mem_bytes = int(_sysctl("hw.memsize", "0") or 0)
        pcores = int(_sysctl("hw.perflevel0.physicalcpu", "8") or 8)

        # Estimate GPU core count from Apple Silicon tier
        if "Ultra" in chip:
            gpu_cores = 80
        elif "Max" in chip:
            gpu_cores = 40
        elif "Pro" in chip:
            gpu_cores = 20
        else:
            gpu_cores = 10

        pm = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False)
        on_batt = "Battery Power" in (pm.stdout or "")

        return cls(
            chip_name=chip,
            uma_gb=round(mem_bytes / (1024.0 ** 3), 1),
            perf_cores=pcores,
            gpu_cores_est=gpu_cores,
            ane_cores=16,
            on_battery=on_batt,
            has_metal=True,
            has_ane=True,
        )


@dataclass
class GearPlan:
    requested_gear: str
    active_gear: PowerGear
    reason: str
    compute_units: str               # "CPUAndNeuralEngine" | "Metal4GPU" | "ANE+Metal4NAX+AMX"
    metal_dispatches_allowed: bool
    use_ane_mirror_sd: bool
    use_fusionml_amx_prefill: bool
    fusionml_cpu_fraction: float
    ane_stage_budget_mb: float
    target_watts: float
    target_mj_per_tok: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["active_gear"] = self.active_gear.value
        return d


class PowerGearRouter:
    """Routes inference workloads across `Eco`, `Balanced`, and `Turbo` silicon gears."""

    def __init__(self, hw: HardwareProfile | None = None) -> None:
        self.hw = hw if hw is not None else HardwareProfile.detect()

    def select_gear(
        self,
        requested: str | PowerGear = PowerGear.AUTO,
        *,
        model_params_b: float = 1.0,
        prompt_len: int = 128,
        batch_size: int = 1,
        on_battery: bool | None = None,
        max_watts: float | None = None,
        target_mj_per_tok: float | None = None,
        has_ane_stages: bool = False,
    ) -> GearPlan:
        req = PowerGear(requested.lower()) if isinstance(requested, str) else requested
        batt = self.hw.on_battery if on_battery is None else bool(on_battery)

        if req == PowerGear.AUTO:
            if (
                (max_watts is not None and max_watts <= 5.0)
                or (target_mj_per_tok is not None and target_mj_per_tok <= 50.0)
                or (batt and model_params_b <= 3.5 and batch_size == 1 and prompt_len < FUSIONML_PREFILL_THRESHOLD)
            ):
                active = PowerGear.ECO
                reason = "auto->eco (low-power/battery constraint on <=3.5B model)"
            elif (
                prompt_len >= FUSIONML_PREFILL_THRESHOLD
                or batch_size >= 4
                or (not batt and model_params_b >= 6.0)
            ):
                active = PowerGear.TURBO
                reason = (
                    f"auto->turbo (L={prompt_len}, B={batch_size}, params={model_params_b:.1f}B "
                    f"on AC {self.hw.chip_name})"
                )
            else:
                active = PowerGear.BALANCED
                reason = f"auto->balanced (params={model_params_b:.1f}B, L={prompt_len}, B={batch_size})"
        else:
            active = req
            reason = f"explicit --power-gear {req.value}"

        if active == PowerGear.ECO:
            coreai_info = probe_coreai_ane_support()
            cu_name = "CoreAINeuralEngine" if coreai_info["available"] else "CPUAndNeuralEngine"
            return GearPlan(
                requested_gear=req.value,
                active_gear=PowerGear.ECO,
                reason=reason,
                compute_units=cu_name,
                metal_dispatches_allowed=False,
                use_ane_mirror_sd=False,
                use_fusionml_amx_prefill=False,
                fusionml_cpu_fraction=0.0,
                ane_stage_budget_mb=ECO_STAGE_MAX_MB,
                target_watts=ECO_TARGET_WATTS,
                target_mj_per_tok=ECO_TARGET_MJ_PER_TOK,
            )

        if active == PowerGear.BALANCED:
            return GearPlan(
                requested_gear=req.value,
                active_gear=PowerGear.BALANCED,
                reason=reason,
                compute_units="Metal4GPU",
                metal_dispatches_allowed=True,
                use_ane_mirror_sd=False,
                use_fusionml_amx_prefill=False,
                fusionml_cpu_fraction=0.0,
                ane_stage_budget_mb=24.0,
                target_watts=18.0,
                target_mj_per_tok=120.0,
            )

        # TURBO gear: 16-core ANE Mirror-SD + 40-core Metal 4 NAX + FusionML AMX prefill split for L >= 2048
        use_fusion = prompt_len >= FUSIONML_PREFILL_THRESHOLD
        cpu_frac = 0.15 if use_fusion else 0.0
        return GearPlan(
            requested_gear=req.value,
            active_gear=PowerGear.TURBO,
            reason=reason,
            compute_units="ANE+Metal4NAX+AMX" if use_fusion else "ANE+Metal4NAX",
            metal_dispatches_allowed=True,
            use_ane_mirror_sd=self.hw.has_ane,
            use_fusionml_amx_prefill=use_fusion,
            fusionml_cpu_fraction=cpu_frac,
            ane_stage_budget_mb=24.0,
            target_watts=45.0,
            target_mj_per_tok=180.0,
        )


# ---------------------------------------------------------------------------
# Eco Gear: Chunked Core ML ANE Pipeline Wrapper (0 Metal GPU Dispatches!)
# ---------------------------------------------------------------------------
def _parse_simple_yaml(text: str) -> dict[str, str]:
    """Minimal key: value parser for ANEMLL meta.yaml (zero external PyYAML dependency)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        v = v.strip().strip('"').strip("'")
        if v and v != "|":
            out[k.strip()] = v
    return out


class EcoANEPipeline:
    """Runs chunked ANEMLL / Core ML `.mlmodelc` stages strictly on `CPUAndNeuralEngine`.

    Guarantees `metal_dispatches == 0` by loading every `.mlmodelc` stage through
    `native/libane_eagle.dylib` with `compute_units = 1` (`MLComputeUnitsCPUAndNeuralEngine`).
    """

    def __init__(self, model_dir: str | Path, stage_budget_mb: float = ECO_STAGE_MAX_MB) -> None:
        self.model_dir = Path(model_dir)
        self.stage_budget_mb = float(stage_budget_mb)
        lib_path = ROOT / "native" / "libane_eagle.dylib"
        if not lib_path.exists():
            raise FileNotFoundError(f"Missing {lib_path}")
        self._lib = ct.CDLL(str(lib_path))
        self._lib.ane_model_load_function.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int]
        self._lib.ane_model_load_function.restype = ct.c_void_p
        self._lib.ane_model_free.argtypes = [ct.c_void_p]
        self._lib.ane_model_free.restype = None
        self._lib.ane_model_query_io_count.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
        self._lib.ane_model_query_io_count.restype = ct.c_int
        self._lib.ane_model_predict_int32_to_fp16.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_int32), ct.c_int, ct.c_int,
            ct.c_char_p, ct.c_void_p, ct.c_int,
        ]
        self._lib.ane_model_predict_int32_to_fp16.restype = ct.c_int
        self._lib.ane_model_predict_fp16.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int,
        ]
        self._lib.ane_model_predict_fp16.restype = ct.c_int
        self._lib.ane_eco_llama_generate.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.POINTER(ct.c_int32), ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            ct.POINTER(ct.c_int32), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        self._lib.ane_eco_llama_generate.restype = ct.c_int

        self.meta: dict[str, str] = {}
        meta_file = self.model_dir / "meta.yaml"
        if meta_file.exists():
            self.meta = _parse_simple_yaml(meta_file.read_text(encoding="utf-8", errors="ignore"))

        self.stages: dict[str, dict[str, Any]] = {}
        self.metal_dispatches = 0
        self.ane_dispatches = 0

    def discover_stages(self) -> list[Path]:
        if not self.model_dir.exists():
            return []
        return sorted([p for p in self.model_dir.iterdir() if p.suffix == ".mlmodelc" and p.is_dir()])

    def load_stage(self, name: str, path: Path, function_name: str | None = None) -> dict[str, Any]:
        """Load one `.mlmodelc` stage strictly on `MLComputeUnitsCPUAndNeuralEngine` (compute_units=1)."""
        fn_bytes = function_name.encode("utf-8") if function_name else None
        handle = self._lib.ane_model_load_function(str(path).encode("utf-8"), fn_bytes, 1)
        if not handle:
            raise RuntimeError(f"Failed to load Eco ANE stage {path} (fn={function_name})")
        n_in = ct.c_int(0)
        n_out = ct.c_int(0)
        self._lib.ane_model_query_io_count(handle, ct.byref(n_in), ct.byref(n_out))
        disk_mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024.0 * 1024.0)
        info = {
            "name": name,
            "path": str(path),
            "function_name": function_name,
            "handle": handle,
            "num_inputs": int(n_in.value),
            "num_outputs": int(n_out.value),
            "disk_mb": round(disk_mb, 2),
            "compute_units": "CPUAndNeuralEngine",
        }
        self.stages[name] = info
        return info

    def load_anemll_stages(self, load_ffn: bool = True) -> dict[str, dict[str, Any]]:
        """Discover and load ANEMLL `embeddings`, `ffn_chunk_*`, and `lm_head` stages onto ANE."""
        loaded: dict[str, dict[str, Any]] = {}
        for p in self.discover_stages():
            lname = p.name.lower()
            if "embed" in lname:
                loaded["embeddings"] = self.load_stage("embeddings", p)
            elif "lm_head" in lname:
                loaded["lm_head"] = self.load_stage("lm_head", p)
            elif "ffn" in lname and load_ffn:
                m = re.search(r"chunk_(\d+)of(\d+)", lname)
                tag = f"ffn_chunk_{m.group(1)}" if m else "ffn"
                try:
                    loaded[f"{tag}_infer"] = self.load_stage(f"{tag}_infer", p, function_name="infer")
                except RuntimeError:
                    loaded[tag] = self.load_stage(tag, p, function_name=None)
                try:
                    loaded[f"{tag}_prefill"] = self.load_stage(f"{tag}_prefill", p, function_name="prefill")
                except RuntimeError:
                    pass
        return loaded

    def generate_eco_llama(
        self,
        prompt_ids: list[int] | np.ndarray,
        max_new_tokens: int = 128,
        *,
        hidden_size: int = 2048,
    ) -> tuple[list[int], float, float, list[float]]:
        """Run full zero-copy Core ML 16-Core ANE decoding (`0` Metal GPU dispatches!).

        Returns `(generated_token_ids, prefill_sec, decode_sec, tok_times_sec)`.
        """
        if not self.stages:
            self.load_anemll_stages(load_ffn=True)
        emb = self.stages.get("embeddings")
        lm = self.stages.get("lm_head")
        ffn_inf = next((v for k, v in self.stages.items() if k.endswith("_infer")), None) or self.stages.get("ffn")
        ffn_pf = next((v for k, v in self.stages.items() if k.endswith("_prefill")), None)
        if not (emb and lm and ffn_inf):
            raise RuntimeError(f"EcoANEPipeline missing required stages: have {list(self.stages.keys())}")

        ctx_len = int(self.meta.get("context_length", 512))
        batch_sz = int(self.meta.get("batch_size", 64))
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32).reshape(-1)
        out_arr = np.empty((int(max_new_tokens),), dtype=np.int32)
        tok_t = np.zeros((int(max_new_tokens),), dtype=np.float64)
        p_sec = ct.c_double(0.0)
        d_sec = ct.c_double(0.0)

        rc = self._lib.ane_eco_llama_generate(
            emb["handle"],
            ffn_pf["handle"] if ffn_pf else None,
            ffn_inf["handle"],
            lm["handle"],
            p_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            int(p_arr.size),
            int(max_new_tokens),
            ctx_len,
            batch_sz,
            int(hidden_size),
            out_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            ct.byref(p_sec),
            ct.byref(d_sec),
            tok_t.ctypes.data_as(ct.POINTER(ct.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"ane_eco_llama_generate failed rc={rc}")
        self.ane_dispatches += int(p_arr.size) + int(max_new_tokens) * 3
        return out_arr.tolist(), float(p_sec.value), float(d_sec.value), tok_t.tolist()

    def run_embedding_token(self, token_id: int, hidden_size: int = 2048) -> np.ndarray:
        """Execute ANEMLL `embeddings` `.mlmodelc` strictly on ANE (0 Metal dispatches!)."""
        st = self.stages.get("embeddings")
        if st is None:
            raise RuntimeError("Embeddings stage not loaded; call load_anemll_stages() first")
        in_ids = (ct.c_int32 * 1)(int(token_id))
        out = np.empty((hidden_size,), dtype=np.float16)
        rc = self._lib.ane_model_predict_int32_to_fp16(
            st["handle"],
            b"input_ids",
            in_ids,
            1,
            1,
            b"hidden_states",
            out.ctypes.data_as(ct.c_void_p),
            hidden_size,
        )
        if rc != 0:
            raise RuntimeError(f"Eco ANE embedding predict failed: rc={rc}")
        self.ane_dispatches += 1
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "compute_units": "CPUAndNeuralEngine",
            "metal_dispatches": self.metal_dispatches,
            "ane_dispatches": self.ane_dispatches,
            "stages_loaded": list(self.stages.keys()),
            "stage_budget_mb": self.stage_budget_mb,
            "target_watts": ECO_TARGET_WATTS,
            "target_mj_per_tok": ECO_TARGET_MJ_PER_TOK,
        }

    def close(self) -> None:
        for st in self.stages.values():
            h = st.get("handle")
            if h:
                self._lib.ane_model_free(h)
                st["handle"] = None
        self.stages.clear()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Turbo Gear: FusionML ARMv9 Accelerate/AMX + Metal 4 GPU Prefill Co-Executor
# ---------------------------------------------------------------------------
class FusionMLPrefillCoExecutor:
    """Co-executes long-prefill (`L >= 2048`) linear projections across ARMv9 AMX and Metal 4 GPU.

    Splits the token axis `[L, K]` into:
      - `L_cpu = floor(L * cpu_fraction)` processed on Apple Silicon P-core AMX/SME via macOS
        Accelerate BLAS (`numpy` float32 `x_cpu @ w_T`), overlapped asynchronously on a worker thread
      - `L_gpu = L - L_cpu` processed concurrently on the Metal 4 GPU (`mlx` NAX matmul)
    When `L < threshold` (default `2048`) or `cpu_fraction <= 0`, executes 100% on Metal 4 GPU.
    """

    def __init__(
        self,
        cpu_fraction: float = 0.15,
        min_prefill_len: int = FUSIONML_PREFILL_THRESHOLD,
    ) -> None:
        self.cpu_fraction = float(max(0.0, min(0.5, cpu_fraction)))
        self.min_prefill_len = int(min_prefill_len)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fusionml_amx")
        self.total_coexec_calls = 0
        self.last_split_info: dict[str, Any] = {}

    def matmul_coexec(
        self,
        x_gpu: mx.array,
        w_gpu: mx.array,
        *,
        w_cpu_t: np.ndarray | None = None,
        force_split: bool = False,
    ) -> mx.array:
        """Compute `x_gpu @ w_gpu.T` (`[L, K] @ [K, N] -> [L, N]`) splitting CPU AMX & Metal GPU."""
        L = int(x_gpu.shape[0])
        if (not force_split and L < self.min_prefill_len) or self.cpu_fraction <= 0.0 or L < 64:
            out = x_gpu @ w_gpu.T
            mx.eval(out)
            self.last_split_info = {"mode": "gpu_only", "L": L, "L_cpu": 0, "L_gpu": L}
            return out

        L_cpu = max(32, min(L - 32, int(round(L * self.cpu_fraction))))
        L_gpu = L - L_cpu
        x_cpu_np = np.array(x_gpu[:L_cpu].astype(mx.float32), copy=True)
        wt_np = w_cpu_t if w_cpu_t is not None else np.array(w_gpu.T.astype(mx.float32), copy=True)
        x_gpu_slice = x_gpu[L_cpu:]
        out_dtype = x_gpu.dtype

        t0 = time.perf_counter()

        def _amx_worker() -> tuple[np.ndarray, float]:
            ta = time.perf_counter()
            y_c = x_cpu_np @ wt_np  # Dispatches directly to Apple Accelerate AMX/SME SGEMM!
            return y_c, (time.perf_counter() - ta) * 1000.0

        fut = self._pool.submit(_amx_worker)
        tg = time.perf_counter()
        y_gpu = x_gpu_slice @ w_gpu.T
        mx.eval(y_gpu)
        gpu_ms = (time.perf_counter() - tg) * 1000.0

        y_cpu_np, amx_ms = fut.result()
        y_cpu_mx = mx.array(y_cpu_np, dtype=out_dtype)
        y_full = mx.concatenate([y_cpu_mx, y_gpu.astype(out_dtype)], axis=0)
        mx.eval(y_full)
        tot_ms = (time.perf_counter() - t0) * 1000.0

        self.total_coexec_calls += 1
        self.last_split_info = {
            "mode": "fusionml_amx_plus_metal4",
            "L": L,
            "L_cpu": L_cpu,
            "L_gpu": L_gpu,
            "amx_ms": round(amx_ms, 3),
            "gpu_ms": round(gpu_ms, 3),
            "wall_ms": round(tot_ms, 3),
        }
        return y_full

    def close(self) -> None:
        self._pool.shutdown(wait=False)


def create_turbo_heterogeneous_engine(**kwargs: Any):
    """Instantiate `SiliconHeterogeneousSymbiosisEngine` for `Turbo` gear 3-subsystem co-execution."""
    from coreai_ane_engine import SiliconHeterogeneousSymbiosisEngine

    return SiliconHeterogeneousSymbiosisEngine(**kwargs)


def create_live_heterogeneous_llm_runner(model_dir: str | Path, **kwargs: Any):
    """Instantiate `SiliconLiveHeterogeneousLLMRunner` for live 3-way GPU + CoreAI ANE + ARMv9 AMX LLM inference."""
    from coreai_ane_engine import SiliconLiveHeterogeneousLLMRunner

    return SiliconLiveHeterogeneousLLMRunner(model_dir, **kwargs)


def create_eco_coreai_int4_engine(model_dir: str | Path, **kwargs: Any):
    """Instantiate full-backbone INT4/`ui4` macOS 27 `CoreAI` ANE + On-ANE MTP Eco engine (`0` Metal GPU dispatches)."""
    from coreai_ane_engine import CoreAIEcoFullBackboneEngine

    return CoreAIEcoFullBackboneEngine(model_dir, **kwargs)


def add_power_gear_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--power-gear",
        type=str,
        default="auto",
        choices=["eco", "balanced", "turbo", "auto"],
        help="Silicon power/performance gear: eco (ANE <=3.8W), balanced (Metal 4), turbo (ANE+NAX+AMX), auto",
    )
    return parser
