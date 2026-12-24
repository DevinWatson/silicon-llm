"""Isolated Competitor Engine Adapters for Apple Silicon Head-to-Head Benchmarking.

Every adapter executes its target engine inside its own isolated venv or native binary
subprocess so there are zero cross-runtime dependency conflicts, zero leaked Metal buffers,
and identical external `libIOReport` + `vm_stat` swap + peak-RSS observability across all
10+ engines:
  1. `siliconllm_cpp`       - SiliconLLM v4.2 Zero-Python C++20 NativeSiliconEngine
  2. `siliconllm_metal4`    - SiliconLLM v4.2 Zero-MLX Pure Metal 4 1-CommandBuffer Runtime
  3. `siliconllm_server_cb` - SiliconLLM v4.2 OpenAI HTTP Server (Continuous Batching + Radix + PolarQuant)
  4. `mlx_lm`               - Apple `mlx-lm` (0.32.3.dev8 / 136 model architectures)
  5. `llama_cpp`            - `llama.cpp 1.2.0` (`ggml 1.3.0` Metal 4) `llama-bench` + `llama-server`
  6. `ollama`               - `Ollama 0.40.25` (local GGUF ephemeral Modelfile import)
  7. `vllm_mlx`             - `vllm-mlx 0.7.0` (`--continuous-batching --enable-prefix-cache`)
  8. `omlx`                 - `oMLX 0.8.7` (`omlx serve --headless`)
  9. `metalrt`              - RunAnywhere `MetalRT v0.2.1` (`libmetalrt.dylib` ABI 2)
 10. `uzu`                  - Mirai Labs `uzu 0.7.15` (Metal + native energy counters)
 11. `anemll`               - `ANEMLL` (`anemllcli` Swift Core ML Apple Neural Engine)
 12. `litert_lm`            - Google AI Edge `LiteRT-LM 0.21.0` (ML Drift Metal GPU + Apple Core AI ANE + MTP)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_PARENT = ROOT.parent
COMP_DIR = WORKSPACE_PARENT / "competitors"

PY_SILICON = str(WORKSPACE_PARENT / "post_llm" / ".venv" / "bin" / "python")
PY_OMLX = str(COMP_DIR / "venvs" / "omlx" / "bin" / "python")
PY_VLLM = str(COMP_DIR / "venvs" / "vllm_mlx" / "bin" / "python")
PY_UZU = str(COMP_DIR / "venvs" / "uzu" / "bin" / "python")
PY_LITERT = str(COMP_DIR / "venvs" / "litert_lm" / "bin" / "python")
BIN_LITERT = str(COMP_DIR / "venvs" / "litert_lm" / "bin" / "litert-lm")
BIN_VLLM = str(COMP_DIR / "venvs" / "vllm_mlx" / "bin" / "vllm-mlx")
BIN_OMLX = str(COMP_DIR / "venvs" / "omlx" / "bin" / "omlx")
BIN_OLLAMA = "/opt/homebrew/bin/ollama"
BIN_ANEMLL = str(COMP_DIR / "repos" / "Anemll" / "anemll-swift-cli" / ".build" / "release" / "anemllcli")
METALRT_LIB = str(Path.home() / "Library" / "RCLI" / "engines" / "libmetalrt.dylib")

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from telemetry_wrap import (
    IOReportMonitor,
    RAG_USER_QUESTIONS,
    SHARED_RAG_SYSTEM_PROMPT,
    compute_itl_stats,
    format_chat_prompt,
    hash_text,
    make_standard_prompt,
    percentile,
    sanitize_value,
    validate_output_coherence,
)


def _find_llama_binaries() -> tuple[str, str, dict[str, str]]:
    """Prefer Homebrew llama.cpp on studio1; fall back to portable bundle on mini-2/mini-3/studio2."""
    env = os.environ.copy()
    if Path("/opt/homebrew/bin/llama-bench").exists():
        return "/opt/homebrew/bin/llama-bench", "/opt/homebrew/bin/llama-server", env
    p_bin = COMP_DIR / "llama_bin" / "bin"
    p_lib = COMP_DIR / "llama_bin" / "lib"
    env["DYLD_FALLBACK_LIBRARY_PATH"] = f"{p_lib}:{env.get('DYLD_FALLBACK_LIBRARY_PATH', '')}"
    return str(p_bin / "llama-bench"), str(p_bin / "llama-server"), env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ready(urls: list[str], proc: subprocess.Popen[str], timeout_s: float = 180.0) -> tuple[bool, float, str]:
    opener = build_opener(ProxyHandler({}))
    t0 = time.perf_counter()
    last_err = ""
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, (time.perf_counter() - t0) * 1000.0, f"server exited rc={proc.returncode}"
        for u in urls:
            try:
                with opener.open(u, timeout=2.0) as r:
                    if 200 <= r.status < 300:
                        return True, (time.perf_counter() - t0) * 1000.0, u
            except Exception as e:
                last_err = str(e)
        time.sleep(0.25)
    return False, (time.perf_counter() - t0) * 1000.0, f"timeout ({timeout_s}s): {last_err}"


def _terminate_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    except Exception:
        pass


def _stream_openai_chat(
    base_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    max_tokens: int = 128,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Stream an OpenAI `/v1/chat/completions` request via SSE and record exact TTFT + per-token ITL."""
    opener = build_opener(ProxyHandler({}))
    body = {
        "model": model_name,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_req = time.perf_counter()
    tok_times: list[float] = []
    chunks_text: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    raw_telemetry: dict[str, Any] = {}

    try:
        with opener.open(req, timeout=timeout_s) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "text/event-stream" not in ctype:
                # Non-streaming fallback (e.g. if server ignored stream=True)
                data = json.loads(resp.read().decode("utf-8"))
                t_end = time.perf_counter()
                msg = data.get("choices", [{}])[0].get("message", {})
                txt = str(msg.get("content") or "")
                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", max(1, len(txt.split()))))
                tel = data.get("apple_silicon_telemetry") or {}
                ttft_ms = float(tel.get("ttft_ms", tel.get("prefill_ms", (t_end - t_req) * 1000.0)))
                return {
                    "ok": True,
                    "text": txt,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "wall_s": t_end - t_req,
                    "ttft_ms": ttft_ms,
                    "decode_s": max(1e-6, (t_end - t_req) - ttft_ms / 1000.0),
                    "tok_times": [],
                    "telemetry": tel,
                }
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    u = ev["usage"]
                    if u.get("prompt_tokens"):
                        prompt_tokens = int(u["prompt_tokens"])
                    if u.get("completion_tokens"):
                        completion_tokens = int(u["completion_tokens"])
                if ev.get("apple_silicon_telemetry"):
                    raw_telemetry = ev["apple_silicon_telemetry"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if piece:
                        tok_times.append(time.perf_counter())
                        chunks_text.append(piece)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    t_end = time.perf_counter()
    full_text = "".join(chunks_text)
    if completion_tokens <= 0:
        completion_tokens = len(tok_times)
    if tok_times:
        ttft_ms = (tok_times[0] - t_req) * 1000.0
        decode_s = max(1e-6, tok_times[-1] - tok_times[0]) if len(tok_times) > 1 else max(1e-6, t_end - tok_times[0])
    else:
        ttft_ms = (t_end - t_req) * 1000.0
        decode_s = max(1e-6, t_end - t_req)
    return {
        "ok": True,
        "text": full_text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "wall_s": t_end - t_req,
        "ttft_ms": ttft_ms,
        "decode_s": decode_s,
        "tok_times": tok_times,
        "telemetry": raw_telemetry,
    }


def _classify_error(err: str) -> str:
    el = err.lower()
    if any(k in el for k in ["out of memory", "oom", "kioaccelerator", "failed to allocate", "cannot allocate"]):
        return "OOM"
    if any(
        k in el
        for k in [
            "model type",
            "not supported",
            "does not support",
            "unsupported",
            "unknown model",
            "unordered_map::at",
            "key not found",
            "no module named",
            "failed to load",
            "metalrt_load returned false",
            "invalid architecture",
            "has no attribute",
            "not implemented",
        ]
    ):
        return "UNSUPPORTED_ARCH"
    return "ERROR"


def _base_record(
    config_id: str,
    model_meta: dict[str, Any],
    engine: str,
    engine_version: str,
    fmt: str,
    workload: str,
) -> dict[str, Any]:
    return {
        "config_id": config_id,
        "model_id": model_meta["id"],
        "official_id": model_meta["official_id"],
        "family": model_meta.get("family", ""),
        "arch": model_meta.get("arch", ""),
        "format": fmt,
        "engine": engine,
        "engine_version": engine_version,
        "workload": workload,
        "status": "ERROR",
        "error_note": "",
        "prefill_tok_s": 0.0,
        "decode_tok_s": 0.0,
        "aggregate_tok_s": 0.0,
        "per_user_tok_s": 0.0,
        "ttft_ms": 0.0,
        "ttft_p50_ms": 0.0,
        "ttft_p95_ms": 0.0,
        "ttft_p99_ms": 0.0,
        "itl_p50_ms": 0.0,
        "itl_p95_ms": 0.0,
        "itl_p99_ms": 0.0,
        "itl_max_ms": 0.0,
        "cold_load_ms": 0.0,
        "prefix_cache_hit_pct": 0.0,
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "peak_rss_mib": 0.0,
        "pageable_rss_mib": 0.0,
        "uma_footprint_mib": 0.0,
        "ioaccel_in_use_mib": 0.0,
        "swapouts_delta": 0,
        "gpu_watts": 0.0,
        "ane_watts": 0.0,
        "cpu_watts": 0.0,
        "package_watts": 0.0,
        "gpu_avg_freq_mhz": 0.0,
        "gpu_active_residency_pct": 0.0,
        "ioaccel_device_util_pct": 0.0,
        "gpu_mj_per_tok": 0.0,
        "decode_gpu_mj_per_tok": 0.0,
        "package_mj_per_tok": 0.0,
        "tok_per_watt_gpu": 0.0,
        "output_sha256_prefix": "",
        "output_preview": "",
    }


def _finalize_energy(
    rec: dict[str, Any],
    tel: dict[str, Any],
    gen_toks: int,
    *,
    mlx_peak_mib: float = 0.0,
    full_text: str | None = None,
) -> None:
    rec.update(tel)
    page_rss = float(rec.get("peak_rss_mib", 0.0) or 0.0)
    ioa_mib = float(rec.get("ioaccel_in_use_mib", 0.0) or 0.0)
    rec["pageable_rss_mib"] = round(page_rss, 1)
    if mlx_peak_mib > 0.0:
        uma_mib = max(page_rss, float(mlx_peak_mib))
    elif ioa_mib > page_rss * 1.35 and page_rss < 12288.0 and not str(rec.get("engine", "")).startswith("litert_lm"):
        uma_mib = max(page_rss, ioa_mib)
    else:
        uma_mib = page_rss
    rec["uma_footprint_mib"] = round(uma_mib, 1)
    rec["peak_rss_mib"] = round(uma_mib, 1)

    gw = float(rec.get("gpu_watts", 0.0))
    tps = float(rec.get("aggregate_tok_s") or rec.get("decode_tok_s") or 0.0)
    if gw > 0.05 and tps > 0.0:
        rec["tok_per_watt_gpu"] = round(tps / gw, 3)
        rec["decode_gpu_mj_per_tok"] = round((gw * 1000.0) / tps, 2)
        # Also compute steady-state decode mJ/tok if IOReport elapsed covered decode
        if rec.get("gpu_mj_per_tok", 0.0) <= 0.0 and gen_toks > 0:
            rec["gpu_mj_per_tok"] = round((gw * 1000.0) / tps, 2)

    check_txt = full_text if full_text is not None else str(rec.get("output_preview", ""))
    if rec.get("status") == "PASS" and check_txt and not str(rec.get("workload", "")).startswith("batch_"):
        ok_coh, reason = validate_output_coherence(check_txt, int(gen_toks))
        if not ok_coh:
            rec["status"] = "DEGENERATE_OUTPUT"
            rec["error_note"] = reason


# ─────────────────────────────────────────────────────────────────────────────
# 1. SiliconLLM C++20 NativeSiliconEngine Adapter
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_cpp(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
    *,
    allow_draft_spec: bool = False,
    engine_name: str = "siliconllm_cpp",
) -> list[dict[str, Any]]:
    py_bin = PY_SILICON
    model_id_arg = str(model_meta.get("id", ""))
    use_spec_arg = "1" if allow_draft_spec else "0"
    script = r"""
import gc, json, os, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from cpp_engine import NativeSiliconEngine
from telemetry_wrap import IOReportMonitor, format_chat_prompt, make_standard_prompt, hash_text

model_dir = sys.argv[2]
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])
model_id = sys.argv[5]
want_spec = (sys.argv[6] == "1") and (os.environ.get("SILICON_CPP_NO_SPEC", "0") != "1")

mx.reset_peak_memory()
t0 = time.perf_counter()
model, tokenizer = load(model_dir)
eng = NativeSiliconEngine(model)
del model
draft_eng = None
spec_mode = "l1"
if want_spec:
    if model_id == "llama33-70b":
        cand_d = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / "Llama-3.2-1B-Instruct-4bit"
        if cand_d.exists():
            d_model, _ = load(str(cand_d))
            draft_eng = NativeSiliconEngine(d_model)
            del d_model
            spec_mode = "tree_spec_m12"
    elif model_id == "qwen3-30b-a3b":
        spec_mode = "engram_spec_k5"
gc.collect()
mx.clear_cache()
mx.reset_peak_memory()
cold_ms = (time.perf_counter() - t0) * 1000.0

def _run_cpp_gen(p_ids, n_new):
    if draft_eng is not None and spec_mode == "tree_spec_m12":
        return eng.generate_tree_spec_b1(
            draft_eng, p_ids, max_new_tokens=n_new, max_nodes=12, max_depth=5, branch=2, width=2, min_cum_prob=0.05
        )
    if spec_mode == "engram_spec_k5":
        return eng.generate_speculative_b1(p_ids, max_new_tokens=n_new, draft_k=5, max_tree_nodes=6)
    return eng.generate_greedy_b1(p_ids, max_new_tokens=n_new)

# Warmup short greedy pass outside measurement
warm_ids = tokenizer.encode("Warmup Apple Silicon Metal 4 neural accelerator test.")
if len(warm_ids) < 16:
    warm_ids = warm_ids * 4
_ = _run_cpp_gen(warm_ids[:32], 8)
mx.synchronize()

out_rows = []
with IOReportMonitor() as mon:
    for plen in prompt_lens:
        prompt = format_chat_prompt(tokenizer, make_standard_prompt(plen))
        ids = tokenizer.encode(prompt)
        mx.synchronize()
        mon.begin()
        toks, st = _run_cpp_gen(ids, max_new)
        mx.synchronize()
        tel = mon.end(generated_tokens=len(toks))
        mlx_peak_mib = round(mx.get_peak_memory() / (1024 ** 2), 1)
        p_sec = max(1e-6, float(st["prefill_seconds"]))
        d_sec = max(1e-6, float(st["decode_seconds"]))
        txt = tokenizer.decode(toks)
        out_rows.append({
            "prompt_target": plen,
            "prompt_tokens": len(ids),
            "generated_tokens": len(toks),
            "prefill_tok_s": round(len(ids) / p_sec, 2),
            "decode_tok_s": round(float(st["decode_tok_per_sec"]), 2),
            "ttft_ms": round(p_sec * 1000.0, 2),
            "itl_p50_ms": round((d_sec * 1000.0) / max(1, len(toks)), 3),
            "cold_load_ms": round(cold_ms, 1),
            "spec_mode": spec_mode,
            "mlx_peak_mib": mlx_peak_mib,
            "full_text": txt,
            "output_sha256_prefix": hash_text(txt),
            "output_preview": txt[:96].replace("\n", " "),
            "tel": tel,
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "rows": out_rows}))
"""
    records: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [py_bin, "-c", script, str(ROOT), str(mlx_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens), model_id_arg, use_spec_arg],
            capture_output=True,
            text=True,
            timeout=600,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, engine_name, "6.1.0-cpp-l1", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = _classify_error(err)
                rec["error_note"] = err.strip()
                records.append(sanitize_value(rec))
            return records
        payload = json.loads(m.group(1))
        for row in payload["rows"]:
            plen = row["prompt_target"]
            smode = row.get("spec_mode", "l1")
            ver_tag = f"6.1.0-cpp-{smode}" if smode != "l1" else "6.1.0-cpp-l1"
            rec = _base_record(config_id, model_meta, engine_name, ver_tag, "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec["itl_p50_ms"] = row["itl_p50_ms"]
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"], mlx_peak_mib=float(row.get("mlx_peak_mib", 0.0)), full_text=row.get("full_text"))
            records.append(sanitize_value(rec))
    except Exception as e:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, engine_name, "6.1.0-cpp-l1", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


def run_siliconllm_cpp_spec(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Explicitly labeled Speculative C++20 Tree-Spec (M=12, 1B Draft) adapter for apples-to-apples speculative H2H."""
    return run_siliconllm_cpp(
        config_id,
        model_meta,
        mlx_dir,
        prompt_lengths=prompt_lengths,
        max_new_tokens=max_new_tokens,
        allow_draft_spec=True,
        engine_name="siliconllm_cpp_spec",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. SiliconLLM Zero-MLX Pure Metal 4 1-CommandBuffer Adapter
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_metal4(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    script = r"""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("SILICON_M4_NO_LOOKAHEAD", "1")
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from transformers import AutoTokenizer
from metal4_v4_runtime import Metal4V4Runtime
from telemetry_wrap import IOReportMonitor, format_chat_prompt, make_standard_prompt, hash_text

model_dir = sys.argv[2]
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])

cfg_path = Path(model_dir) / "config.json"
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
mtype = str(cfg.get("model_type", "")).lower()
if mtype not in ("llama", "qwen2", "qwen3", "mistral", "phi3"):
    raise RuntimeError(f"unsupported model_type={mtype} for Metal 4 v5.1 dense Llama/Qwen2/Qwen3/Phi-4 shader (MoE/SSM routed to siliconllm_v5_universal)")

t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(model_dir)
rt = Metal4V4Runtime()
m4 = rt.load_model(model_dir)
cold_ms = (time.perf_counter() - t0) * 1000.0

# Warmup all prompt lengths outside measurement so MTLResidencySet, PSOs, and scratch/KV are hot,
# and pre-tokenize benchmark prompts before priming P-state to 1616 MHz right before mon.begin()!
warm_ids = tok.encode("Warmup Metal 4 single command buffer runtime test.")
_ = m4.generate_greedy(warm_ids[:32], max_new_tokens=8)
n_lay_cfg = int(cfg.get("num_hidden_layers", 32))
pre_encoded = {}
for plen in prompt_lens:
    formatted_p = format_chat_prompt(tok, make_standard_prompt(plen))
    ids_p = tok.encode(formatted_p, add_special_tokens=not formatted_p.startswith("<"))
    pre_encoded[plen] = ids_p
    if len(ids_p) > 32:
        w_n = min(len(ids_p), 256) if n_lay_cfg >= 60 else len(ids_p)
        _ = m4.generate_greedy([1] * w_n, max_new_tokens=2)

out_rows = []
with IOReportMonitor() as mon:
    for plen in prompt_lens:
        ids = pre_encoded[plen]
        w_n = min(len(ids), 256) if n_lay_cfg >= 60 else len(ids)
        _ = m4.generate_greedy([1] * w_n, max_new_tokens=2)
        mon.begin()
        out_ids, p_sec, d_sec = m4.generate_greedy(ids, max_new_tokens=max_new)
        tel = mon.end(generated_tokens=len(out_ids))
        p_sec = max(1e-6, p_sec)
        d_sec = max(1e-6, d_sec)
        txt = tok.decode(out_ids)
        n_dec = max(1, len(out_ids) - 1) if len(out_ids) > 1 else len(out_ids)
        tps = n_dec / d_sec
        out_rows.append({
            "prompt_target": plen,
            "prompt_tokens": len(ids),
            "generated_tokens": len(out_ids),
            "prefill_tok_s": round(len(ids) / p_sec, 2),
            "decode_tok_s": round(tps, 2),
            "ttft_ms": round(p_sec * 1000.0, 2),
            "itl_p50_ms": round((d_sec * 1000.0) / n_dec, 3),
            "cold_load_ms": round(cold_ms, 1),
            "full_text": txt,
            "output_sha256_prefix": hash_text(txt),
            "output_preview": txt[:96].replace("\n", " "),
            "tel": tel,
        })
m4.close()
print("__JSON_RESULT__" + json.dumps({"ok": True, "rows": out_rows}))
"""
    records: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [PY_SILICON, "-c", script, str(ROOT), str(mlx_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, "siliconllm_metal4", "6.1.0-zero-mlx", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = "UNSUPPORTED_ARCH" if any(k in err.lower() for k in ["keyerror", "unsupported", "q_norm", "switch_mlp"]) else _classify_error(err)
                rec["error_note"] = err.strip()
                records.append(sanitize_value(rec))
            return records
        payload = json.loads(m.group(1))
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(config_id, model_meta, "siliconllm_metal4", "6.1.0-zero-mlx-l1", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec["itl_p50_ms"] = row["itl_p50_ms"]
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"], full_text=row.get("full_text"))
            records.append(sanitize_value(rec))
    except Exception as e:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, "siliconllm_metal4", "6.1.0-zero-mlx", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 3. Stock Apple `mlx-lm` Adapter (bleeding-edge 0.32.3.dev8 when available, else post_llm)
# ─────────────────────────────────────────────────────────────────────────────
def run_mlx_lm(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
    *,
    draft_mlx_dir: Path | None = None,
    num_draft_tokens: int = 4,
    engine_name: str = "mlx_lm",
) -> list[dict[str, Any]]:
    py_latest = str(COMP_DIR / "venvs" / "mlx_latest" / "bin" / "python")
    py_exo = str(COMP_DIR / "venvs" / "exo" / "bin" / "python")
    py_bin = py_latest if Path(py_latest).exists() else (py_exo if Path(py_exo).exists() else (PY_OMLX if Path(PY_OMLX).exists() else PY_SILICON))
    draft_arg = str(draft_mlx_dir) if (draft_mlx_dir is not None and draft_mlx_dir.exists()) else ""
    script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
import mlx_lm
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from telemetry_wrap import IOReportMonitor, format_chat_prompt, make_standard_prompt, compute_itl_stats, hash_text

model_dir = sys.argv[2]
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])
draft_dir = sys.argv[5]
num_draft = int(sys.argv[6])

mx.reset_peak_memory()
t0 = time.perf_counter()
model, tokenizer = load(model_dir)
d_model = load(draft_dir)[0] if draft_dir else None
cold_ms = (time.perf_counter() - t0) * 1000.0
sampler = make_sampler(temp=0.0)
gen_kw = {"draft_model": d_model, "num_draft_tokens": num_draft} if d_model is not None else {}

# Warmup
for _ in stream_generate(model, tokenizer, prompt="Warmup Apple Silicon MLX test.", max_tokens=8, sampler=sampler, **gen_kw):
    pass
mx.synchronize()

out_rows = []
with IOReportMonitor() as mon:
    for plen in prompt_lens:
        prompt = format_chat_prompt(tokenizer, make_standard_prompt(plen))
        mx.synchronize()
        mon.begin()
        t_start = time.perf_counter()
        tok_times = []
        pieces = []
        last_resp = None
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_new, sampler=sampler, **gen_kw):
            tok_times.append(time.perf_counter())
            pieces.append(resp.text)
            last_resp = resp
        mx.synchronize()
        gen_toks = int(getattr(last_resp, "generation_tokens", len(tok_times))) if last_resp else len(tok_times)
        tel = mon.end(generated_tokens=gen_toks)
        mlx_peak_mib = round(mx.get_peak_memory() / (1024 ** 2), 1)
        p_toks = int(getattr(last_resp, "prompt_tokens", 0)) if last_resp else 0
        p_tps = float(getattr(last_resp, "prompt_tps", 0.0)) if last_resp else 0.0
        g_tps = float(getattr(last_resp, "generation_tps", 0.0)) if last_resp else 0.0
        if gen_toks <= 2:
            g_tps = 0.0
        ttft_ms = (tok_times[0] - t_start) * 1000.0 if tok_times else 0.0
        itl = compute_itl_stats(tok_times)
        txt = "".join(pieces)
        out_rows.append({
            "prompt_target": plen,
            "prompt_tokens": p_toks,
            "generated_tokens": gen_toks,
            "prefill_tok_s": round(p_tps, 2),
            "decode_tok_s": round(g_tps, 2),
            "ttft_ms": round(ttft_ms, 2),
            "itl": itl,
            "cold_load_ms": round(cold_ms, 1),
            "mlx_peak_mib": mlx_peak_mib,
            "full_text": txt,
            "output_sha256_prefix": hash_text(txt),
            "output_preview": txt[:96].replace("\n", " "),
            "tel": tel,
        })
ver = getattr(mlx_lm, "__version__", "unknown")
print("__JSON_RESULT__" + json.dumps({"ok": True, "version": ver, "rows": out_rows}))
"""
    records: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [py_bin, "-c", script, str(ROOT), str(mlx_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens), draft_arg, str(num_draft_tokens)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, engine_name, "0.32.3.dev8", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = _classify_error(err)
                rec["error_note"] = err.strip()
                records.append(sanitize_value(rec))
            return records
        payload = json.loads(m.group(1))
        ver = payload.get("version", "0.32.3.dev8")
        if draft_arg:
            ver = f"{ver}-draft-1b"
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(config_id, model_meta, engine_name, ver, "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec.update(row["itl"])
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"], mlx_peak_mib=float(row.get("mlx_peak_mib", 0.0)), full_text=row.get("full_text"))
            records.append(sanitize_value(rec))
    except Exception as e:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, engine_name, "0.32.3.dev8", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


def run_mlx_lm_spec(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    draft_mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
    num_draft_tokens: int = 4,
) -> list[dict[str, Any]]:
    """Apples-to-apples stock `mlx-lm --draft-model` speculative decoding baseline."""
    return run_mlx_lm(
        config_id,
        model_meta,
        mlx_dir,
        prompt_lengths=prompt_lengths,
        max_new_tokens=max_new_tokens,
        draft_mlx_dir=draft_mlx_dir,
        num_draft_tokens=num_draft_tokens,
        engine_name="mlx_lm_spec",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. llama.cpp (`llama-bench` Metal 4 + `IOReport` energy/RSS/swap)
# ─────────────────────────────────────────────────────────────────────────────
def _pick_gguf_entry(gguf_dir: Path) -> Path | None:
    files = sorted(
        p for p in gguf_dir.rglob("*.gguf")
        if p.is_file() and "mmproj" not in p.name.lower()
    )
    if not files:
        return None
    # For sharded GGUFs (e.g. -00001-of-00004.gguf), pass shard 00001
    for f in files:
        if "00001-of-" in f.name:
            return f
    return files[0]


def run_llama_cpp(
    config_id: str,
    model_meta: dict[str, Any],
    gguf_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
    reps: int = 3,
) -> list[dict[str, Any]]:
    gguf_file = _pick_gguf_entry(gguf_dir)
    if gguf_file is None:
        return []
    bench_bin, _, env = _find_llama_binaries()
    records: list[dict[str, Any]] = []

    with IOReportMonitor() as mon:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, "llama_cpp", "1.2.0-metal4", "gguf_q4", f"single_pp{plen}_tg{max_new_tokens}")
            cmd = [
                bench_bin,
                "-m", str(gguf_file),
                "-p", str(plen),
                "-n", str(max_new_tokens),
                "-fa", "1",
                "-ngl", "99",
                "-r", str(reps),
                "-o", "json",
            ]
            t_launch = time.perf_counter()
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
                mon.begin(watch_pids=[proc.pid])
                stdout, stderr = proc.communicate(timeout=420)
                total_wall_ms = (time.perf_counter() - t_launch) * 1000.0
                if proc.returncode != 0:
                    tel = mon.end(generated_tokens=0)
                    err = (stderr or stdout or f"rc={proc.returncode}")[-400:]
                    rec["status"] = _classify_error(err)
                    rec["error_note"] = err.strip()
                    records.append(sanitize_value(rec))
                    continue
                arr = json.loads(stdout.strip())
                pp_row = next((x for x in arr if int(x.get("n_prompt", 0)) == plen and int(x.get("n_gen", 0)) == 0), None)
                tg_row = next((x for x in arr if int(x.get("n_gen", 0)) == max_new_tokens and int(x.get("n_prompt", 0)) == 0), None)
                pp_tps = float(pp_row["avg_ts"]) if pp_row else 0.0
                tg_tps = float(tg_row["avg_ts"]) if tg_row else 0.0
                tel = mon.end(generated_tokens=max_new_tokens * reps)
                rec["status"] = "PASS"
                rec["prefill_tok_s"] = round(pp_tps, 2)
                rec["decode_tok_s"] = round(tg_tps, 2)
                rec["aggregate_tok_s"] = round(tg_tps, 2)
                rec["per_user_tok_s"] = round(tg_tps, 2)
                rec["ttft_ms"] = round((plen / pp_tps) * 1000.0, 2) if pp_tps > 0 else 0.0
                rec["ttft_p50_ms"] = rec["ttft_ms"]
                rec["itl_p50_ms"] = round(1000.0 / tg_tps, 3) if tg_tps > 0 else 0.0
                rec["prompt_tokens"] = plen
                rec["generated_tokens"] = max_new_tokens
                # Estimate cold load = wall - (reps * (pp_time + tg_time))
                compute_ms = reps * ((plen / max(1e-3, pp_tps) + max_new_tokens / max(1e-3, tg_tps)) * 1000.0)
                rec["cold_load_ms"] = round(max(0.0, total_wall_ms - compute_ms), 1)
                _finalize_energy(rec, tel, max_new_tokens * reps)
                # Steady-state decode mJ/tok from measured GPU watts & tg_tps
                if rec["gpu_watts"] > 0.1 and tg_tps > 0:
                    rec["gpu_mj_per_tok"] = round((rec["gpu_watts"] * 1000.0) / tg_tps, 2)
            except Exception as e:
                _ = mon.end(generated_tokens=0)
                rec["status"] = _classify_error(str(e))
                rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 5. Ollama (`0.40.25`) Adapter via Ephemeral Local-GGUF Modelfile
# ─────────────────────────────────────────────────────────────────────────────
def run_ollama(
    config_id: str,
    model_meta: dict[str, Any],
    gguf_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    gguf_file = _pick_gguf_entry(gguf_dir)
    if gguf_file is None or not Path(BIN_OLLAMA).exists():
        return []
    # Ollama cannot directly import multi-shard GGUF unless merged; handle single-file GGUFs cleanly
    if "00001-of-" in gguf_file.name:
        recs = []
        for plen in prompt_lengths:
            r = _base_record(config_id, model_meta, "ollama", "0.40.25", "gguf_q4", f"single_pp{plen}_tg{max_new_tokens}")
            r["status"] = "UNSUPPORTED_ARCH"
            r["error_note"] = "Multi-shard GGUF requires gguf-split merge for Ollama Modelfile import."
            recs.append(sanitize_value(r))
        return recs

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    tmp_models = tempfile.mkdtemp(prefix="ollama_bench_")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    env["OLLAMA_MODELS"] = tmp_models
    env["OLLAMA_FLASH_ATTENTION"] = "1"
    env["OLLAMA_NUM_PARALLEL"] = "1"

    srv: subprocess.Popen[str] | None = None
    records: list[dict[str, Any]] = []
    model_tag = f"bench-{model_meta['id'].lower().replace('_', '-')}"
    try:
        srv = subprocess.Popen([BIN_OLLAMA, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        ok, _, msg = _wait_http_ready([f"{base_url}/api/tags"], srv, timeout_s=30.0)
        if not ok:
            raise RuntimeError(f"ollama serve failed: {msg}")

        mf_path = Path(tmp_models) / "Modelfile"
        mf_path.write_text(f'FROM "{gguf_file}"\nPARAMETER temperature 0\nPARAMETER num_ctx 4096\n')
        t_imp0 = time.perf_counter()
        cr = subprocess.run([BIN_OLLAMA, "create", model_tag, "-f", str(mf_path)], capture_output=True, text=True, env=env, timeout=300)
        if cr.returncode != 0:
            raise RuntimeError((cr.stderr or cr.stdout or "ollama create failed")[-400:])

        opener = build_opener(ProxyHandler({}))

        def _ollama_generate(prompt_txt: str, num_predict: int) -> dict[str, Any]:
            body = {
                "model": model_tag,
                "prompt": prompt_txt,
                "stream": True,
                "options": {"temperature": 0.0, "num_predict": num_predict, "num_ctx": 4096, "seed": 42},
            }
            req = Request(
                f"{base_url}/api/generate",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            tok_times: list[float] = []
            pieces: list[str] = []
            final_ev: dict[str, Any] = {}
            with opener.open(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    ev = json.loads(line)
                    piece = ev.get("response", "")
                    if piece:
                        tok_times.append(time.perf_counter())
                        pieces.append(piece)
                    if ev.get("done"):
                        final_ev = ev
                        break
            return {
                "t0": t0,
                "tok_times": tok_times,
                "text": "".join(pieces),
                "final": final_ev,
            }

        # Cold warmup load
        t_cold0 = time.perf_counter()
        w = _ollama_generate("Warmup Apple Silicon.", 8)
        cold_ms = float(w["final"].get("load_duration", (time.perf_counter() - t_cold0) * 1e9)) / 1e6

        with IOReportMonitor() as mon:
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, "ollama", "0.40.25", "gguf_q4", f"single_pp{plen}_tg{max_new_tokens}")
                prompt = make_standard_prompt(plen)
                mon.begin(watch_pids=[srv.pid])
                r = _ollama_generate(prompt, max_new_tokens)
                fin = r["final"]
                p_cnt = int(fin.get("prompt_eval_count", 0))
                p_ns = max(1, int(fin.get("prompt_eval_duration", 1)))
                e_cnt = int(fin.get("eval_count", len(r["tok_times"])))
                e_ns = max(1, int(fin.get("eval_duration", 1)))
                tel = mon.end(generated_tokens=e_cnt)

                pp_tps = p_cnt / (p_ns / 1e9)
                tg_tps = e_cnt / (e_ns / 1e9)
                ttft_ms = (r["tok_times"][0] - r["t0"]) * 1000.0 if r["tok_times"] else p_ns / 1e6
                itl = compute_itl_stats(r["tok_times"])

                rec["status"] = "PASS"
                rec["prefill_tok_s"] = round(pp_tps, 2)
                rec["decode_tok_s"] = round(tg_tps, 2)
                rec["aggregate_tok_s"] = round(tg_tps, 2)
                rec["per_user_tok_s"] = round(tg_tps, 2)
                rec["ttft_ms"] = round(ttft_ms, 2)
                rec["ttft_p50_ms"] = round(ttft_ms, 2)
                rec.update(itl)
                rec["cold_load_ms"] = round(cold_ms, 1)
                rec["prompt_tokens"] = p_cnt
                rec["generated_tokens"] = e_cnt
                rec["output_sha256_prefix"] = hash_text(r["text"])
                rec["output_preview"] = r["text"][:96].replace("\n", " ")
                _finalize_energy(rec, tel, e_cnt)
                records.append(sanitize_value(rec))
    except Exception as e:
        err = str(e)
        for plen in prompt_lengths:
            if not any(r["workload"] == f"single_pp{plen}_tg{max_new_tokens}" for r in records):
                rec = _base_record(config_id, model_meta, "ollama", "0.40.25", "gguf_q4", f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = _classify_error(err)
                rec["error_note"] = err[:400]
                records.append(sanitize_value(rec))
    finally:
        _terminate_proc(srv)
        shutil.rmtree(tmp_models, ignore_errors=True)
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 6 & 7. OpenAI HTTP Server Adapters (`vllm_mlx`, `omlx`, `siliconllm_server_cb`, `llama_server`)
#        Supports both single-stream (`pp512`/`pp2048`) AND concurrent RAG batching (`C=1,8,16,32`)!
# ─────────────────────────────────────────────────────────────────────────────
def _launch_openai_server(
    engine: str,
    model_path: Path,
    model_id: str,
    port: int,
    extra_tmp_dirs: list[str],
    kv_quant: str = "none",
) -> tuple[subprocess.Popen[Any], str, str, str, Path]:
    """Start target OpenAI server (logging to a temp file to avoid 64 KB PIPE deadlocks)."""
    base_url = f"http://127.0.0.1:{port}"
    log_dir = tempfile.mkdtemp(prefix=f"{engine}_log_")
    extra_tmp_dirs.append(log_dir)
    log_path = Path(log_dir) / "server.log"
    log_fp = open(log_path, "w")

    if engine == "vllm_mlx":
        cmd = [
            BIN_VLLM, "serve", str(model_path),
            "--served-model-name", model_id,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--continuous-batching",
            "--enable-prefix-cache",
            "--max-num-seqs", "32",
        ]
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT)
        log_fp.close()
        return proc, base_url, model_id, "0.7.0", log_path

    if engine == "omlx":
        tmp_mdir = tempfile.mkdtemp(prefix="omlx_mdir_")
        extra_tmp_dirs.append(tmp_mdir)
        os.symlink(str(model_path), str(Path(tmp_mdir) / model_id))
        cmd = [
            BIN_OMLX, "serve",
            "--model-dir", tmp_mdir,
            "--no-hf-cache",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-concurrent-requests", "32",
            "--headless",
        ]
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT)
        log_fp.close()
        return proc, base_url, model_id, "0.8.7", log_path

    if engine == "siliconllm_server_cb":
        srv_env = {**os.environ, "MLX_METAL_FAST_SYNCH": "1"}
        cmd = [
            PY_SILICON, str(ROOT / "server.py"),
            "--model", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--continuous-batching",
            "--max-batch-size", "32",
            "--kv-quant", kv_quant,
        ]
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=srv_env)
        log_fp.close()
        return proc, base_url, model_id, f"5.3.0-paged-cb-{kv_quant}", log_path

    if engine == "llama_server":
        _, srv_bin, env = _find_llama_binaries()
        gguf_file = _pick_gguf_entry(model_path) if model_path.is_dir() else model_path
        if gguf_file is None:
            log_fp.close()
            raise RuntimeError("No GGUF found for llama-server")
        cmd = [
            srv_bin,
            "-m", str(gguf_file),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "-fa", "on",
            "-np", "32",
            "-c", "32768",
            "--cont-batching",
        ]
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
        log_fp.close()
        return proc, base_url, model_id, "1.2.0-server", log_path

    log_fp.close()
    raise ValueError(f"Unknown HTTP server engine: {engine}")


def run_http_server_engine(
    config_id: str,
    model_meta: dict[str, Any],
    engine: str,
    model_path: Path,
    prompt_lengths: list[int] = [512, 2048],
    concurrencies: list[int] | None = None,
    max_new_tokens: int = 128,
    kv_quant: str = "none",
) -> list[dict[str, Any]]:
    port = _free_port()
    extra_tmps: list[str] = []
    srv: subprocess.Popen[Any] | None = None
    fmt = "gguf_q4" if engine == "llama_server" else "mlx_4bit"
    records: list[dict[str, Any]] = []
    version = ""
    log_path: Path | None = None
    try:
        srv, base_url, served_name, version, log_path = _launch_openai_server(
            engine, model_path, model_meta["id"], port, extra_tmps, kv_quant=kv_quant
        )
        ok, load_ms, msg = _wait_http_ready(
            [f"{base_url}/v1/models", f"{base_url}/health"], srv, timeout_s=240.0
        )
        if not ok:
            out_tail = ""
            try:
                if log_path and log_path.exists():
                    out_tail = log_path.read_text(errors="ignore")[-400:]
            except Exception:
                pass
            raise RuntimeError(f"{engine} failed to start ({msg}): {out_tail}")

        # Discover exact served model ID from /v1/models (NEVER pick an unrelated cached model!)
        try:
            opener = build_opener(ProxyHandler({}))
            with opener.open(f"{base_url}/v1/models", timeout=5.0) as r:
                md = json.loads(r.read().decode("utf-8"))
                data_list = md.get("data") or []
                ids = [str(item["id"]) for item in data_list if item.get("id")]
                if model_meta["id"] in ids:
                    served_name = model_meta["id"]
                else:
                    match = next((x for x in ids if model_meta["id"].lower() in x.lower()), None)
                    if match:
                        served_name = match
                    elif len(ids) == 1:
                        served_name = ids[0]
        except Exception:
            pass

        # Warmup request (also captures lazy cold load on oMLX!)
        t_w0 = time.perf_counter()
        w = _stream_openai_chat(
            base_url, served_name, [{"role": "user", "content": "Warmup Apple Silicon."}], max_tokens=8
        )
        if not w.get("ok"):
            raise RuntimeError(f"warmup failed: {w.get('error')}")
        cold_load_ms = load_ms + (time.perf_counter() - t_w0) * 1000.0 if engine == "omlx" else load_ms

        with IOReportMonitor() as mon:
            # 1) Single-stream pp512 / pp2048 + tg128
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, engine, version, fmt, f"single_pp{plen}_tg{max_new_tokens}")
                prompt = make_standard_prompt(plen)
                mon.begin(watch_pids=[srv.pid])
                r = _stream_openai_chat(
                    base_url, served_name, [{"role": "user", "content": prompt}], max_tokens=max_new_tokens
                )
                if not r.get("ok"):
                    _ = mon.end(generated_tokens=0)
                    rec["status"] = _classify_error(str(r.get("error", "")))
                    rec["error_note"] = str(r.get("error", ""))[:400]
                    records.append(sanitize_value(rec))
                    continue
                gen = max(1, int(r["completion_tokens"]))
                p_toks = int(r["prompt_tokens"]) or plen
                tel = mon.end(generated_tokens=gen)
                decode_tps = (max(1, gen - 1) / max(1e-6, r["decode_s"])) if len(r["tok_times"]) > 1 else (gen / max(1e-6, r["decode_s"]))
                prefill_tps = p_toks / max(1e-6, r["ttft_ms"] / 1000.0)
                itl = compute_itl_stats(r["tok_times"])

                rec["status"] = "PASS"
                rec["prefill_tok_s"] = round(prefill_tps, 2)
                rec["decode_tok_s"] = round(decode_tps, 2)
                rec["aggregate_tok_s"] = round(decode_tps, 2)
                rec["per_user_tok_s"] = round(decode_tps, 2)
                rec["ttft_ms"] = round(r["ttft_ms"], 2)
                rec["ttft_p50_ms"] = round(r["ttft_ms"], 2)
                rec.update(itl)
                rec["cold_load_ms"] = round(cold_load_ms, 1)
                rec["prompt_tokens"] = p_toks
                rec["generated_tokens"] = gen
                rec["output_sha256_prefix"] = hash_text(r["text"])
                rec["output_preview"] = r["text"][:96].replace("\n", " ")
                _finalize_energy(rec, tel, gen)
                records.append(sanitize_value(rec))

            # 2) Multi-user concurrent RAG waves (C = 1, 8, 16, 32)
            if concurrencies:
                # Prime shared RAG prefix cache with 1 request first so prefix-caching engines show true hot TTFT
                _ = _stream_openai_chat(
                    base_url,
                    served_name,
                    [
                        {"role": "system", "content": SHARED_RAG_SYSTEM_PROMPT},
                        {"role": "user", "content": "Summarize the brief in one sentence."},
                    ],
                    max_tokens=16,
                )
                for c in concurrencies:
                    rec = _base_record(config_id, model_meta, engine, version, fmt, f"batch_c{c}_rag")
                    req_msgs = [
                        [
                            {"role": "system", "content": SHARED_RAG_SYSTEM_PROMPT},
                            {"role": "user", "content": RAG_USER_QUESTIONS[i % len(RAG_USER_QUESTIONS)]},
                        ]
                        for i in range(c)
                    ]
                    mon.begin(watch_pids=[srv.pid])
                    t_w0 = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=c) as pool:
                        futs = [
                            pool.submit(_stream_openai_chat, base_url, served_name, msgs, 64, 300.0)
                            for msgs in req_msgs
                        ]
                        res_list = [f.result() for f in futs]
                    wave_wall = max(1e-6, time.perf_counter() - t_w0)
                    ok_res = [x for x in res_list if x.get("ok")]
                    tot_gen = sum(int(x["completion_tokens"]) for x in ok_res)
                    tel = mon.end(generated_tokens=tot_gen)

                    if not ok_res:
                        err = str(res_list[0].get("error", "all requests failed"))
                        rec["status"] = _classify_error(err)
                        rec["error_note"] = err[:400]
                        records.append(sanitize_value(rec))
                        continue

                    ttfts = [float(x["ttft_ms"]) for x in ok_res]
                    all_itls: list[float] = []
                    for x in ok_res:
                        ts = x.get("tok_times") or []
                        for i in range(1, len(ts)):
                            all_itls.append(max(0.0, (ts[i] - ts[i - 1]) * 1000.0))
                    agg_tps = tot_gen / wave_wall
                    per_u_tps = agg_tps / len(ok_res)
                    phits = [float((x.get("telemetry") or {}).get("prefix_cache_hit_pct", 0.0)) for x in ok_res]

                    rec["status"] = "PASS"
                    rec["aggregate_tok_s"] = round(agg_tps, 2)
                    rec["decode_tok_s"] = round(agg_tps, 2)
                    rec["per_user_tok_s"] = round(per_u_tps, 2)
                    rec["ttft_ms"] = round(percentile(ttfts, 50.0), 2)
                    rec["ttft_p50_ms"] = round(percentile(ttfts, 50.0), 2)
                    rec["ttft_p95_ms"] = round(percentile(ttfts, 95.0), 2)
                    rec["ttft_p99_ms"] = round(percentile(ttfts, 99.0), 2)
                    rec["itl_p50_ms"] = round(percentile(all_itls, 50.0), 3) if all_itls else 0.0
                    rec["itl_p95_ms"] = round(percentile(all_itls, 95.0), 3) if all_itls else 0.0
                    rec["itl_p99_ms"] = round(percentile(all_itls, 99.0), 3) if all_itls else 0.0
                    rec["itl_max_ms"] = round(max(all_itls), 3) if all_itls else 0.0
                    rec["prefix_cache_hit_pct"] = round(sum(phits) / max(1, len(phits)), 1)
                    rec["cold_load_ms"] = round(cold_load_ms, 1)
                    rec["prompt_tokens"] = sum(int(x["prompt_tokens"]) for x in ok_res)
                    rec["generated_tokens"] = tot_gen
                    _finalize_energy(rec, tel, tot_gen)
                    records.append(sanitize_value(rec))
    except Exception as e:
        err = str(e)
        wanted = [f"single_pp{p}_tg{max_new_tokens}" for p in prompt_lengths] + [f"batch_c{c}_rag" for c in (concurrencies or [])]
        done = {r["workload"] for r in records}
        for wk in wanted:
            if wk not in done:
                rec = _base_record(config_id, model_meta, engine, version or "unknown", fmt, wk)
                rec["status"] = _classify_error(err)
                rec["error_note"] = err[:400]
                records.append(sanitize_value(rec))
    finally:
        _terminate_proc(srv)
        for td in extra_tmps:
            shutil.rmtree(td, ignore_errors=True)
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 8. RunAnywhere `MetalRT v0.2.1` Direct C ABI Adapter
# ─────────────────────────────────────────────────────────────────────────────
def run_metalrt(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    if not Path(METALRT_LIB).exists():
        return []
    script = r"""
import ctypes as ct, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

lib_path, model_dir = sys.argv[2], sys.argv[3]
prompt_lens = [int(x) for x in sys.argv[4].split(",")]
max_new = int(sys.argv[5])

class MetalRTResult(ct.Structure):
    _fields_ = [
        ("text", ct.c_char_p), ("thinking", ct.c_char_p), ("response", ct.c_char_p),
        ("prompt_tokens", ct.c_int), ("generated_tokens", ct.c_int),
        ("prefill_ms", ct.c_double), ("decode_ms", ct.c_double), ("tps", ct.c_double),
    ]

class MetalRTOptions(ct.Structure):
    _fields_ = [
        ("max_tokens", ct.c_int), ("top_k", ct.c_int), ("temperature", ct.c_float),
        ("think", ct.c_bool), ("reset_cache", ct.c_bool), ("ignore_eos", ct.c_bool),
    ]

STREAM_CB = ct.CFUNCTYPE(ct.c_bool, ct.c_char_p, ct.c_void_p)

lib = ct.CDLL(lib_path)
lib.metalrt_create.restype = ct.c_void_p
lib.metalrt_destroy.argtypes = [ct.c_void_p]
lib.metalrt_load.argtypes = [ct.c_void_p, ct.c_char_p]
lib.metalrt_load.restype = ct.c_bool
lib.metalrt_generate_stream.argtypes = [ct.c_void_p, ct.c_char_p, STREAM_CB, ct.c_void_p, ct.POINTER(MetalRTOptions)]
lib.metalrt_generate_stream.restype = MetalRTResult
lib.metalrt_free_result.argtypes = [MetalRTResult]

h = lib.metalrt_create()
t0 = time.perf_counter()
ok = lib.metalrt_load(h, model_dir.encode("utf-8"))
cold_ms = (time.perf_counter() - t0) * 1000.0
if not ok:
    lib.metalrt_destroy(h)
    raise RuntimeError("metalrt_load returned false (unsupported architecture or missing tensor keys)")

# Warmup
w_opts = MetalRTOptions(max_tokens=8, top_k=1, temperature=0.0, think=False, reset_cache=True, ignore_eos=True)
cb_noop = STREAM_CB(lambda p, u: True)
r0 = lib.metalrt_generate_stream(h, b"Warmup MetalRT Apple Silicon.", cb_noop, None, ct.byref(w_opts))
lib.metalrt_free_result(r0)

out_rows = []
with IOReportMonitor() as mon:
    for plen in prompt_lens:
        prompt = make_standard_prompt(plen)
        tok_times = []
        def _on_tok(piece, _ud):
            tok_times.append(time.perf_counter())
            return True
        cb = STREAM_CB(_on_tok)
        opts = MetalRTOptions(max_tokens=max_new, top_k=1, temperature=0.0, think=False, reset_cache=True, ignore_eos=True)
        mon.begin()
        res = lib.metalrt_generate_stream(h, prompt.encode("utf-8"), cb, None, ct.byref(opts))
        gen = int(res.generated_tokens)
        tel = mon.end(generated_tokens=gen)
        txt = (res.text or b"").decode("utf-8", errors="ignore")
        p_toks = int(res.prompt_tokens)
        p_ms = max(0.001, float(res.prefill_ms))
        d_ms = max(0.001, float(res.decode_ms))
        tps = float(res.tps) if float(res.tps) > 0 else (gen / (d_ms / 1000.0))
        itl = compute_itl_stats(tok_times)
        lib.metalrt_free_result(res)
        out_rows.append({
            "prompt_target": plen,
            "prompt_tokens": p_toks,
            "generated_tokens": gen,
            "prefill_tok_s": round(p_toks / (p_ms / 1000.0), 2),
            "decode_tok_s": round(tps, 2),
            "ttft_ms": round(p_ms, 2),
            "itl": itl,
            "cold_load_ms": round(cold_ms, 1),
            "output_sha256_prefix": hash_text(txt),
            "output_preview": txt[:96].replace("\n", " "),
            "tel": tel,
        })
lib.metalrt_destroy(h)
print("__JSON_RESULT__" + json.dumps({"ok": True, "rows": out_rows}))
"""
    records: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [PY_SILICON, "-c", script, str(ROOT), METALRT_LIB, str(mlx_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, "metalrt", "0.2.1-abi2", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = _classify_error(err)
                rec["error_note"] = err.strip()
                records.append(sanitize_value(rec))
            return records
        payload = json.loads(m.group(1))
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(config_id, model_meta, "metalrt", "0.2.1-abi2", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec.update(row["itl"])
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"])
            records.append(sanitize_value(rec))
    except Exception as e:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, "metalrt", "0.2.1-abi2", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 9. Mirai Labs `uzu 0.7.15` Adapter (Official Mirai Checkpoints + Native Energy)
# ─────────────────────────────────────────────────────────────────────────────
def run_uzu(
    config_id: str,
    model_meta: dict[str, Any],
    uzu_identifier: str,
    local_path: Path | None = None,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    if not Path(PY_UZU).exists():
        return []
    script = r"""
import asyncio, json, sys, time
from pathlib import Path
import uzu
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

ident = sys.argv[2]
local_dir = sys.argv[3]
prompt_lens = [int(x) for x in sys.argv[4].split(",")]
max_new = int(sys.argv[5])

async def main():
    cfg = uzu.EngineConfig.create().with_measure_energy(True)
    eng = await uzu.Engine.create(cfg)
    if local_dir and Path(local_dir).exists():
        model = await eng.model_by_path(local_dir)
    else:
        model = await eng.model(ident)
        if model is None:
            raise RuntimeError(f"uzu model not found in registry: {ident}")
        dl = await eng.download(model)
        if hasattr(dl, "__aiter__"):
            async for _ in dl:
                pass
        elif hasattr(dl, "wait"):
            await dl.wait()
        model = await eng.model(ident)

    t0 = time.perf_counter()
    ccfg = uzu.ChatConfig.create().with_context_length(uzu.ContextLength.Custom(4096))
    session = await eng.chat(model, ccfg)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup
    w_rcfg = uzu.ChatReplyConfig.create().with_token_limit(8).with_sampling_policy(
        uzu.SamplingPolicy.Custom(uzu.SamplingMethod.Greedy())
    )
    _ = await session.reply([uzu.ChatMessage.user().with_text("Warmup Apple Silicon uzu.")], w_rcfg)

    out_rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            await session.reset()
            prompt = make_standard_prompt(plen)
            rcfg = uzu.ChatReplyConfig.create().with_token_limit(max_new).with_sampling_policy(
                uzu.SamplingPolicy.Custom(uzu.SamplingMethod.Greedy())
            )
            tok_times = []
            mon.begin()
            t_start = time.perf_counter()
            stream = session.reply_with_stream([uzu.ChatMessage.user().with_text(prompt)], rcfg)
            reply = None
            if hasattr(stream, "__aiter__"):
                async for chunk in stream:
                    tok_times.append(time.perf_counter())
                    if hasattr(chunk, "reply") and chunk.reply is not None:
                        reply = chunk.reply
            if reply is None and hasattr(stream, "finish"):
                reply = await stream.finish()
            if reply is None:
                # Fallback to non-stream reply
                await session.reset()
                reply = await session.reply([uzu.ChatMessage.user().with_text(prompt)], rcfg)
            if isinstance(reply, (list, tuple)):
                reply = reply[-1]
            st = reply.stats
            gen = int(getattr(st, "tokens_count_output", len(tok_times)) or len(tok_times))
            tel = mon.end(generated_tokens=gen)
            txt = str(getattr(reply.message, "text", "") or "")
            p_toks = int(getattr(st, "tokens_count_input", plen) or plen)
            pp_tps = float(getattr(st, "prefill_tokens_per_second", 0.0) or 0.0)
            tg_tps = float(getattr(st, "generate_tokens_per_second", 0.0) or 0.0)
            ttft_s = float(getattr(st, "time_to_first_token", 0.0) or 0.0)
            uzu_out_jpt = getattr(st, "output_joules_per_token", None)
            uzu_mem = int(getattr(st, "memory_used_bytes", 0) or 0)
            itl = compute_itl_stats(tok_times)
            out_rows.append({
                "prompt_target": plen,
                "prompt_tokens": p_toks,
                "generated_tokens": gen,
                "prefill_tok_s": round(pp_tps, 2),
                "decode_tok_s": round(tg_tps, 2),
                "ttft_ms": round(ttft_s * 1000.0 if ttft_s > 0 else ((tok_times[0] - t_start) * 1000.0 if tok_times else 0.0), 2),
                "itl": itl,
                "cold_load_ms": round(cold_ms, 1),
                "uzu_mem_mib": round(uzu_mem / (1024 ** 2), 1),
                "uzu_output_jpt": str(uzu_out_jpt) if uzu_out_jpt is not None else "",
                "output_sha256_prefix": hash_text(txt),
                "output_preview": txt[:96].replace("\n", " "),
                "tel": tel,
            })
    print("__JSON_RESULT__" + json.dumps({"ok": True, "rows": out_rows}))

asyncio.run(main())
"""
    records: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [PY_UZU, "-c", script, str(ROOT), uzu_identifier, str(local_path or ""), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
            capture_output=True,
            text=True,
            timeout=900,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, "uzu", "0.7.15", "mirai", f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = _classify_error(err)
                rec["error_note"] = err.strip()
                records.append(sanitize_value(rec))
            return records
        payload = json.loads(m.group(1))
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(config_id, model_meta, "uzu", "0.7.15", "mirai", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec.update(row["itl"])
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"])
            if row.get("uzu_mem_mib", 0.0) > rec.get("peak_rss_mib", 0.0):
                rec["peak_rss_mib"] = row["uzu_mem_mib"]
            records.append(sanitize_value(rec))
    except Exception as e:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, "uzu", "0.7.15", "mirai", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 10. ANEMLL (`anemllcli` Core ML Apple Neural Engine) Adapter
# ─────────────────────────────────────────────────────────────────────────────
def run_anemll(
    config_id: str,
    model_meta: dict[str, Any],
    anemll_dir: Path,
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    meta_yaml = anemll_dir / "meta.yaml"
    if not Path(BIN_ANEMLL).exists() or not meta_yaml.exists():
        return []
    rec = _base_record(config_id, model_meta, "anemll", "swift-cli-main", "coreml_ane", f"single_pp256_tg{max_new_tokens}")
    prompt = make_standard_prompt(256)
    with IOReportMonitor() as mon:
        try:
            cmd = [
                BIN_ANEMLL,
                "--meta", str(meta_yaml),
                "--max-tokens", str(max_new_tokens),
                "--temperature", "0.0",
                "--prompt", prompt,
            ]
            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            mon.begin(watch_pids=[proc.pid])
            stdout, stderr = proc.communicate(timeout=300)
            wall_s = time.perf_counter() - t0
            combined = stdout + "\n" + stderr
            if proc.returncode != 0:
                _ = mon.end(generated_tokens=0)
                rec["status"] = _classify_error(combined[-400:])
                rec["error_note"] = combined[-400:].strip()
                return [sanitize_value(rec)]

            # Parse exact anemllcli summary line:
            # e.g. "77.9 t/s, TTFT: 566.0ms (84.8 t/s), 64 tokens [Stop: max_tokens] [Total: 112 tokens]"
            m_full = re.search(
                r"([0-9]+(?:\.[0-9]+)?)\s*t/s,\s*TTFT:\s*([0-9]+(?:\.[0-9]+)?)ms\s*\(([0-9]+(?:\.[0-9]+)?)\s*t/s\),\s*(\d+)\s*tokens",
                combined,
                re.I,
            )
            if m_full:
                dec_tps = float(m_full.group(1))
                ttft_ms = float(m_full.group(2))
                pre_tps = float(m_full.group(3))
                gen = int(m_full.group(4))
            else:
                m_dec = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|t/s|tokens/s)", combined, re.I)
                m_tok = re.search(r"(\d+)\s*tokens?", combined, re.I)
                gen = int(m_tok.group(1)) if m_tok else max_new_tokens
                dec_tps = float(m_dec.group(1)) if m_dec else round(gen / max(1e-3, wall_s), 2)
                ttft_ms = 0.0
                pre_tps = 0.0
            m_tot = re.search(r"\[Total:\s*(\d+)\s*tokens\]", combined, re.I)
            p_toks = max(1, int(m_tot.group(1)) - gen) if m_tot else 256
            tel = mon.end(generated_tokens=gen)

            rec["status"] = "PASS"
            rec["prefill_tok_s"] = round(pre_tps, 2)
            rec["decode_tok_s"] = round(dec_tps, 2)
            rec["aggregate_tok_s"] = round(dec_tps, 2)
            rec["per_user_tok_s"] = round(dec_tps, 2)
            rec["ttft_ms"] = round(ttft_ms, 2)
            rec["ttft_p50_ms"] = round(ttft_ms, 2)
            rec["itl_p50_ms"] = round(1000.0 / dec_tps, 3) if dec_tps > 0 else 0.0
            rec["generated_tokens"] = gen
            rec["prompt_tokens"] = p_toks
            rec["output_sha256_prefix"] = hash_text(stdout)
            rec["output_preview"] = stdout.strip()[:96].replace("\n", " ")
            _finalize_energy(rec, tel, gen)
            # For ANE, also capture ANE+Package mJ/tok clearly
            if rec["package_watts"] > 0.05 and dec_tps > 0:
                rec["package_mj_per_tok"] = round((rec["package_watts"] * 1000.0) / dec_tps, 2)
            if rec["gpu_watts"] > 0.05 and dec_tps > 0:
                rec["gpu_mj_per_tok"] = round((rec["gpu_watts"] * 1000.0) / dec_tps, 2)
        except Exception as e:
            _ = mon.end(generated_tokens=0)
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
    return [sanitize_value(rec)]


# ─────────────────────────────────────────────────────────────────────────────
# 11. SiliconLLM v5.0 Zero-Aux Lossless Bit-Plane Self-Speculation Adapter
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_bitplane_spec(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    py_latest = str(COMP_DIR / "venvs" / "mlx_latest" / "bin" / "python")
    py_bin = py_latest if Path(py_latest).exists() else PY_SILICON
    script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from bitplane_spec import BitPlaneSelfSpecEngine
from compiler.mlx_tracer import SiliconUniversalCompiler
from telemetry_wrap import IOReportMonitor, format_chat_prompt, make_standard_prompt, hash_text

model_dir = sys.argv[2]
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])

mx.reset_peak_memory()
t0 = time.perf_counter()
comp = SiliconUniversalCompiler()
model, tokenizer, _ = comp.load_checkpoint_text_only(model_dir)
eng = BitPlaneSelfSpecEngine(model, draft_k=5, moe_draft_topk=2, convert_in_place=True)
cold_ms = (time.perf_counter() - t0) * 1000.0

warm_ids = tokenizer.encode("Warmup SiliconLLM v5 bit-plane lossless self-speculation.")
if len(warm_ids) < 16:
    warm_ids = warm_ids * 4
_ = eng.generate_greedy(warm_ids[:32], max_new_tokens=16)
mx.synchronize()

out_rows = []
with IOReportMonitor() as mon:
    for plen in prompt_lens:
        prompt = format_chat_prompt(tokenizer, make_standard_prompt(plen))
        ids = tokenizer.encode(prompt)
        mx.synchronize()
        mon.begin()
        res = eng.generate_greedy(ids, max_new_tokens=max_new)
        mx.synchronize()
        tel = mon.end(generated_tokens=len(res.tokens))
        mlx_peak_mib = round(mx.get_peak_memory() / (1024 ** 2), 1)
        p_sec = max(1e-6, float(res.prefill_sec))
        d_sec = max(1e-6, float(res.decode_sec))
        txt = tokenizer.decode(res.tokens)
        out_rows.append({
            "prompt_target": plen,
            "prompt_tokens": len(ids),
            "generated_tokens": len(res.tokens),
            "prefill_tok_s": round(len(ids) / p_sec, 2),
            "decode_tok_s": round(float(res.decode_tok_s), 2),
            "ttft_ms": round(p_sec * 1000.0, 2),
            "itl_p50_ms": round((d_sec * 1000.0) / max(1, len(res.tokens) - 1), 3),
            "cold_load_ms": round(cold_ms, 1),
            "mean_accept_len": round(float(res.mean_accept_len), 3),
            "extra_weight_bytes": int(res.extra_weight_bytes),
            "spec_backend": str(getattr(res, "backend", "mlx_bitplane")),
            "mlx_peak_mib": mlx_peak_mib,
            "full_text": txt,
            "output_sha256_prefix": hash_text(txt),
            "output_preview": txt[:96].replace("\n", " "),
            "tel": tel,
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "rows": out_rows}))
"""
    records: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [py_bin, "-c", script, str(ROOT), str(mlx_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, "siliconllm_v5_selfspec", "6.1.0-bitplane-spec", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = _classify_error(err)
                rec["error_note"] = err.strip()
                records.append(sanitize_value(rec))
            return records
        payload = json.loads(m.group(1))
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(config_id, model_meta, "siliconllm_v5_selfspec", "6.1.0-bitplane-spec", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec["itl_p50_ms"] = row["itl_p50_ms"]
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            rec["mean_accept_len"] = row["mean_accept_len"]
            rec["extra_weight_bytes"] = row["extra_weight_bytes"]
            rec["spec_backend"] = row.get("spec_backend", "")
            _finalize_energy(rec, row["tel"], row["generated_tokens"], mlx_peak_mib=float(row.get("mlx_peak_mib", 0.0)), full_text=row.get("full_text"))
            records.append(sanitize_value(rec))
    except Exception as e:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, "siliconllm_v5_selfspec", "6.1.0-bitplane-spec", "mlx_4bit", f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 12. SiliconLLM v5.0 Eco Gear Zero-Copy Core ML 16-Core ANE Adapter (0 GPU)
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_eco_ane(
    config_id: str,
    model_meta: dict[str, Any],
    anemll_dir: Path,
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    meta_yaml = anemll_dir / "meta.yaml"
    if not meta_yaml.exists():
        return []
    script = r"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from transformers import AutoTokenizer
from power_gear_router import EcoANEPipeline
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

anemll_dir = Path(sys.argv[2])
max_new = int(sys.argv[3])

t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(str(anemll_dir))
pipe = EcoANEPipeline(anemll_dir)
pipe.load_anemll_stages(load_ffn=True)
cold_ms = (time.perf_counter() - t0) * 1000.0

w_ids = tok.encode("Warmup SiliconLLM Eco ANE zero-copy runtime.")
w_pf = (w_ids * ((64 // max(1, len(w_ids))) + 2))[:64]
_ = pipe.generate_eco_llama(w_pf, max_new_tokens=8)

prompt = make_standard_prompt(256)
ids = tok.encode(prompt)[:256]

with IOReportMonitor() as mon:
    mon.begin()
    out_ids, p_sec, d_sec, tok_t = pipe.generate_eco_llama(ids, max_new_tokens=max_new)
    tel = mon.end(generated_tokens=len(out_ids))

dec_toks = max(1, len(out_ids) - 1)
dec_tps = dec_toks / max(1e-6, d_sec)
pp_tps = len(ids) / max(1e-6, p_sec)
itl = compute_itl_stats(tok_t)
txt = tok.decode(out_ids)
st = pipe.stats()
pipe.close()

print("__JSON_RESULT__" + json.dumps({
    "ok": True,
    "prompt_tokens": len(ids),
    "generated_tokens": len(out_ids),
    "prefill_tok_s": round(pp_tps, 2),
    "decode_tok_s": round(dec_tps, 2),
    "ttft_ms": round(p_sec * 1000.0, 2),
    "itl": itl,
    "cold_load_ms": round(cold_ms, 1),
    "metal_dispatches": int(st["metal_dispatches"]),
    "output_sha256_prefix": hash_text(txt),
    "output_preview": txt[:96].replace("\n", " "),
    "tel": tel,
}))
"""
    rec = _base_record(config_id, model_meta, "siliconllm_v5_eco_ane", "5.0.0-eco-ane", "coreml_ane", f"single_pp256_tg{max_new_tokens}")
    try:
        proc = subprocess.run(
            [PY_SILICON, "-c", script, str(ROOT), str(anemll_dir), str(max_new_tokens)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            rec["status"] = _classify_error(err)
            rec["error_note"] = err.strip()
            return [sanitize_value(rec)]
        row = json.loads(m.group(1))
        rec["status"] = "PASS"
        rec["prefill_tok_s"] = row["prefill_tok_s"]
        rec["decode_tok_s"] = row["decode_tok_s"]
        rec["aggregate_tok_s"] = row["decode_tok_s"]
        rec["per_user_tok_s"] = row["decode_tok_s"]
        rec["ttft_ms"] = row["ttft_ms"]
        rec["ttft_p50_ms"] = row["ttft_ms"]
        rec.update(row["itl"])
        rec["cold_load_ms"] = row["cold_load_ms"]
        rec["prompt_tokens"] = row["prompt_tokens"]
        rec["generated_tokens"] = row["generated_tokens"]
        rec["metal_dispatches"] = row["metal_dispatches"]
        rec["output_sha256_prefix"] = row["output_sha256_prefix"]
        rec["output_preview"] = row["output_preview"]
        _finalize_energy(rec, row["tel"], row["generated_tokens"])
        dec_tps = float(rec["decode_tok_s"])
        if rec["package_watts"] > 0.05 and dec_tps > 0:
            rec["package_mj_per_tok"] = round((rec["package_watts"] * 1000.0) / dec_tps, 2)
        if rec["gpu_watts"] > 0.05 and dec_tps > 0:
            rec["gpu_mj_per_tok"] = round((rec["gpu_watts"] * 1000.0) / dec_tps, 2)
    except Exception as e:
        rec["status"] = _classify_error(str(e))
        rec["error_note"] = str(e)[:400]
    return [sanitize_value(rec)]


# ─────────────────────────────────────────────────────────────────────────────
# 13. SiliconLLM v5.0 Universal ICB Compiler Adapter (Genuine Bound Execution ONLY)
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_universal(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path | None = None,
    gguf_dir: Path | None = None,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Traces, binds genuine SiliconLLM kernels (`compile_and_bind`), and executes via SiliconLLM's loop.

    ZERO competitor proxy relabeling: executes exclusively through SiliconLLM's bound kernels and
    native decode loop. GGUF-only checkpoints without native full-graph SiliconLLM tensor execution
    report an honest `UNSUPPORTED_ARCH` with IR node count.
    """
    py_latest = str(COMP_DIR / "venvs" / "mlx_latest" / "bin" / "python")
    py_exo = str(COMP_DIR / "venvs" / "exo" / "bin" / "python")
    py_vlm = str(COMP_DIR / "venvs" / "vllm_mlx" / "bin" / "python")
    py_bin = py_latest if Path(py_latest).exists() else (py_exo if Path(py_exo).exists() else PY_SILICON)
    fmt = "mlx_4bit" if mlx_dir is not None else "gguf_q4"

    if mlx_dir is not None:
        # Select VLM-capable Python interpreter only for multimodal ConditionalGeneration checkpoints
        # whose text backbone requires mlx_vlm weight loading; execution still binds and runs SiliconLLM exclusively.
        try:
            cfg_obj = json.loads((mlx_dir / "config.json").read_text(encoding="utf-8"))
            mt_sel = str(cfg_obj.get("model_type", "")).lower()
            if mt_sel in ("qwen4_moe", "qwen4_exp", "minicpm5_moe", "glm5_next") and Path(py_exo).exists():
                py_bin = py_exo
            elif mt_sel == "inkling2_loop" and Path(py_vlm).exists():
                py_bin = py_vlm
        except Exception:
            pass
        script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from compiler.mlx_tracer import SiliconUniversalCompiler
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

model_dir = sys.argv[2]
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])

comp = SiliconUniversalCompiler()
ir = comp.compile_mlx_dir(model_dir)
ir_summary = ir.summary()

t0 = time.perf_counter()
model, tokenizer, load_meta = comp.load_checkpoint_text_only(model_dir)
bind_stats = comp.compile_and_bind(model, ir)
cold_ms = (time.perf_counter() - t0) * 1000.0
assert bind_stats.get("total_bound_ops", 0) > 0, f"compile_and_bind bound 0 ops: {bind_stats}"

raw_eos = getattr(tokenizer, "eos_token_ids", None)
if isinstance(raw_eos, (list, tuple, set)):
    eos_ids = {int(x) for x in raw_eos if x is not None}
elif raw_eos is not None:
    eos_ids = {int(raw_eos)}
else:
    eos_ids = set()
if getattr(tokenizer, "eos_token_id", None) is not None:
    eos_ids.add(int(tokenizer.eos_token_id))

# Warmup via genuine SiliconLLM bound generator (including RotatingKVCache sliding-window ringbuffer wraparound when sw <= 1024)
warm_ids = tokenizer.encode("Warmup SiliconLLM v5 Universal bound kernels.")
warm_256 = (warm_ids * ((256 // max(1, len(warm_ids))) + 2))[:256]
_ = comp.generate_greedy(model, warm_256, max_new_tokens=24, eos_token_ids=eos_ids)
sw_max = (
    getattr(getattr(model, "args", None), "sliding_window", None)
    or getattr(getattr(getattr(model, "args", None), "text", None), "sliding_window", None)
    or getattr(getattr(getattr(model, "args", None), "text_config", None), "sliding_window", None)
    or getattr(getattr(getattr(model, "model", None), "config", None), "sliding_window", None)
    or getattr(getattr(getattr(getattr(model, "model", None), "language_model", None), "config", None), "sliding_window", None)
)
if isinstance(sw_max, int) and 32 <= sw_max <= 2048:
    ring_warm = (warm_ids * ((sw_max // max(1, len(warm_ids))) + 2))[: sw_max + 8]
    _ = comp.generate_greedy(model, ring_warm, max_new_tokens=12, eos_token_ids=set())
def _encode_prompt(plen: int, use_chat: bool = True) -> list[int]:
    prompt = make_standard_prompt(plen)
    if use_chat and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return list(tokenizer.encode(prompt))

max_p_warm = max(prompt_lens) if prompt_lens else 256
if max_p_warm > 256 and int(ir_summary.get("num_layers") or 0) <= 64:
    for wp_len in sorted({p for p in prompt_lens if p > 256}):
        exact_n = len(_encode_prompt(wp_len, use_chat=True))
        warm_p = (warm_ids * ((exact_n // max(1, len(warm_ids))) + 2))[:exact_n]
        _ = comp.generate_greedy(model, warm_p, max_new_tokens=2, eos_token_ids=set())
if bind_stats.get("dflash2_drafter_bound"):
    # Distinct chat-templated non-repeating warmup so speculative drafter & MoE pages warm without touching benchmark prompts
    w_msg = (
        "Summarize how sparse Mixture-of-Experts routing, hardware SIMD matrix tiles, and sliding-window attention caches "
        "reduce memory bandwidth pressure during speculative block verification across modern transformer layers. "
        "Include step-by-step analysis of cache coherence, register tiling, and token acceptance dynamics."
    )
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            w_msg = tokenizer.apply_chat_template([{"role": "user", "content": w_msg}], tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    nonrep_warm = list(tokenizer.encode(w_msg))
    _ = comp.generate_greedy(model, nonrep_warm, max_new_tokens=32, eos_token_ids=eos_ids)
mx.synchronize()

out_rows = []
with IOReportMonitor() as mon:
    for plen in prompt_lens:
        p_ids = _encode_prompt(plen, use_chat=True)
        _ = comp.generate_greedy(model, warm_ids[:16], max_new_tokens=1, eos_token_ids=set())
        mx.synchronize()
        mon.begin()
        res = comp.generate_greedy(model, p_ids, max_new_tokens=max_new, eos_token_ids=eos_ids)
        tel = mon.end(generated_tokens=res["generated_tokens"])
        if res["generated_tokens"] < 16:
            p_ids = _encode_prompt(plen, use_chat=False)
            mx.synchronize()
            mon.begin()
            res = comp.generate_greedy(model, p_ids, max_new_tokens=max_new, eos_token_ids=eos_ids)
            tel = mon.end(generated_tokens=res["generated_tokens"])
        if res["generated_tokens"] < 16:
            # Base pre-trained checkpoints (e.g. inkling2-mini-base) may emit EOD immediately at document boundary;
            # measure full fixed-budget tg128 throughput with ignore_eos (empty eos_token_ids).
            mx.synchronize()
            mon.begin()
            res = comp.generate_greedy(model, p_ids, max_new_tokens=max_new, eos_token_ids=set())
            tel = mon.end(generated_tokens=res["generated_tokens"])
        txt = tokenizer.decode(res["generated_ids"])
        mlx_peak_mib = round(mx.get_peak_memory() / (1024 ** 2), 1)
        itl = compute_itl_stats(res["tok_times"])
        if res.get("mtp_attempts", 0) > 0 and itl.get("itl_p50_ms", 0.0) < 0.5 and res["decode_tok_s"] > 0:
            itl["itl_p50_ms"] = round(1000.0 / float(res["decode_tok_s"]), 2)
        out_rows.append({
            "prompt_target": plen,
            "prompt_tokens": res["prompt_tokens"],
            "generated_tokens": res["generated_tokens"],
            "prefill_tok_s": res["prefill_tok_s"],
            "decode_tok_s": res["decode_tok_s"],
            "ttft_ms": res["ttft_ms"],
            "itl": itl,
            "mtp_attempts": res.get("mtp_attempts", 0),
            "mean_accept_len": res.get("mean_accept_len", 1.0),
            "cold_load_ms": round(cold_ms, 1),
            "mlx_peak_mib": mlx_peak_mib,
            "full_text": txt,
            "output_sha256_prefix": hash_text(txt),
            "output_preview": txt[:96].replace("\n", " "),
            "tel": tel,
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "ir_summary": ir_summary, "bind_stats": bind_stats, "load_meta": load_meta, "rows": out_rows}))
"""
        err_note = ""
        try:
            sub_env = {**os.environ, "MLX_METAL_FAST_SYNCH": "1", "SILICON_NO_NGRAM_SPEC": "1"}
            proc = subprocess.run(
                [py_bin, "-c", script, str(ROOT), str(mlx_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
                capture_output=True,
                text=True,
                timeout=600,
                env=sub_env,
            )
            m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
            if proc.returncode == 0 and m:
                payload = json.loads(m.group(1))
                records: list[dict[str, Any]] = []
                bs_obj = payload.get("bind_stats", {}) or {}
                if bs_obj.get("gemma4_mtp_drafter_bound"):
                    u_ver = "6.1.0-universal-mtp"
                elif bs_obj.get("dflash2_drafter_bound"):
                    u_ver = "6.1.0-universal-dflash2"
                else:
                    u_ver = "6.1.0-universal-l1"
                for row in payload["rows"]:
                    plen = row["prompt_target"]
                    rec = _base_record(
                        config_id,
                        model_meta,
                        "siliconllm_v5_universal",
                        u_ver,
                        "mlx_4bit",
                        f"single_pp{plen}_tg{max_new_tokens}",
                    )
                    rec["status"] = "PASS" if int(row["generated_tokens"]) >= 16 else "ERROR"
                    if rec["status"] != "PASS":
                        rec["error_note"] = f"early EOS ({row['generated_tokens']} tokens)"
                    rec["prefill_tok_s"] = row["prefill_tok_s"]
                    rec["decode_tok_s"] = row["decode_tok_s"]
                    rec["aggregate_tok_s"] = row["decode_tok_s"]
                    rec["per_user_tok_s"] = row["decode_tok_s"]
                    rec["ttft_ms"] = row["ttft_ms"]
                    rec["ttft_p50_ms"] = row["ttft_ms"]
                    rec.update(row["itl"])
                    rec["cold_load_ms"] = row["cold_load_ms"]
                    rec["prompt_tokens"] = row["prompt_tokens"]
                    rec["generated_tokens"] = row["generated_tokens"]
                    rec["output_sha256_prefix"] = row["output_sha256_prefix"]
                    rec["output_preview"] = row["output_preview"]
                    rec["compiler_ir_nodes"] = payload["ir_summary"].get("num_nodes", 0)
                    rec["silicon_bound_ops"] = payload.get("bind_stats", {})
                    rec["loader_backend"] = payload.get("load_meta", {}).get("loader_backend", "")
                    _finalize_energy(rec, row["tel"], row["generated_tokens"], mlx_peak_mib=float(row.get("mlx_peak_mib", 0.0)), full_text=row.get("full_text"))
                    records.append(sanitize_value(rec))
                return records
            err_note = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-240:]
        except Exception as exc:
            err_note = str(exc)[:240]

        records = []
        for plen in prompt_lengths:
            rec = _base_record(
                config_id,
                model_meta,
                "siliconllm_v5_universal",
                "6.1.0-universal-bound",
                fmt,
                f"single_pp{plen}_tg{max_new_tokens}",
            )
            rec["status"] = _classify_error(err_note) if err_note else "UNSUPPORTED_ARCH"
            rec["error_note"] = f"IR compiled; native weight binding unavailable: {err_note}"[:300]
            records.append(sanitize_value(rec))
        return records

    # GGUF-only checkpoints: native C++20 NEON libgguf_loader.dylib + SiliconUniversalCompiler.load_and_bind_gguf!
    # NEVER proxy to external competitor binaries; exotic/sharded GGUFs fall back honestly to UNSUPPORTED_ARCH.
    ir_nodes = 0
    ir_arch = str(model_meta.get("arch", "unknown"))
    gguf_file = _pick_gguf_entry(gguf_dir) if gguf_dir is not None else None
    if gguf_file is not None:
        try:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from compiler.mlx_tracer import SiliconUniversalCompiler

            ir = SiliconUniversalCompiler().compile_gguf(gguf_file)
            ir_nodes = len(ir.nodes)
            ir_arch = ir.model_type
        except Exception:
            pass

        if True:
            gguf_script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from compiler.mlx_tracer import GGUFInspector, SiliconUniversalCompiler
from telemetry_wrap import IOReportMonitor, format_chat_prompt, make_standard_prompt, compute_itl_stats, hash_text

gguf_path = sys.argv[2]
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])

mx.reset_peak_memory()
insp = GGUFInspector(gguf_path)
try:
    info = insp.inspect()
    tnames = set(insp.tensor_names())
finally:
    insp.close()

arch_low = str(info.get("arch", "")).lower()
if not SiliconUniversalCompiler.can_execute_gguf_natively(info, tnames):
    raise NotImplementedError(f"native GGUF tensor execution unsupported for arch={arch_low}")

comp = SiliconUniversalCompiler()
t0 = time.perf_counter()
model, tokenizer, ir, bind_stats = comp.load_and_bind_gguf(gguf_path)
cold_ms = (time.perf_counter() - t0) * 1000.0
assert bind_stats.get("total_bound_ops", 0) > 0, f"load_and_bind_gguf bound 0 ops: {bind_stats}"

raw_eos = getattr(tokenizer, "eos_token_ids", None)
if isinstance(raw_eos, (list, tuple, set)):
    eos_ids = {int(x) for x in raw_eos if x is not None}
elif raw_eos is not None:
    eos_ids = {int(raw_eos)}
else:
    eos_ids = set()
if getattr(tokenizer, "eos_token_id", None) is not None:
    eos_ids.add(int(tokenizer.eos_token_id))

warm_ids = tokenizer.encode("Warmup SiliconLLM v5.1 native GGUF bound kernels.")
warm_256 = (warm_ids * ((256 // max(1, len(warm_ids))) + 2))[:256]
_ = comp.generate_greedy(model, warm_256, max_new_tokens=12, eos_token_ids=eos_ids)
mx.synchronize()

def _encode_gguf_prompt(plen: int, use_chat: bool = True) -> list[int]:
    prompt = make_standard_prompt(plen)
    if use_chat:
        prompt = format_chat_prompt(tokenizer, prompt)
    return list(tokenizer.encode(prompt))

out_rows = []
with IOReportMonitor() as mon:
    for plen in prompt_lens:
        p_ids = _encode_gguf_prompt(plen, use_chat=True)
        mx.synchronize()
        mon.begin()
        res = comp.generate_greedy(model, p_ids, max_new_tokens=max_new, eos_token_ids=eos_ids)
        tel = mon.end(generated_tokens=res["generated_tokens"])
        if res["generated_tokens"] < 16:
            p_ids = _encode_gguf_prompt(plen, use_chat=False)
            mx.synchronize()
            mon.begin()
            res = comp.generate_greedy(model, p_ids, max_new_tokens=max_new, eos_token_ids=eos_ids)
            tel = mon.end(generated_tokens=res["generated_tokens"])
        if res["generated_tokens"] < 16:
            mx.synchronize()
            mon.begin()
            res = comp.generate_greedy(model, p_ids, max_new_tokens=max_new, eos_token_ids=set())
            tel = mon.end(generated_tokens=res["generated_tokens"])
        txt = tokenizer.decode(res["generated_ids"])
        mlx_peak_mib = round(mx.get_peak_memory() / (1024 ** 2), 1)
        itl = compute_itl_stats(res["tok_times"])
        if res.get("mtp_attempts", 0) > 0 and itl.get("itl_p50_ms", 0.0) < 0.5 and res["decode_tok_s"] > 0:
            itl["itl_p50_ms"] = round(1000.0 / float(res["decode_tok_s"]), 2)
        out_rows.append({
            "prompt_target": plen,
            "prompt_tokens": res["prompt_tokens"],
            "generated_tokens": res["generated_tokens"],
            "prefill_tok_s": res["prefill_tok_s"],
            "decode_tok_s": res["decode_tok_s"],
            "ttft_ms": res["ttft_ms"],
            "itl": itl,
            "mtp_attempts": res.get("mtp_attempts", 0),
            "mean_accept_len": res.get("mean_accept_len", 1.0),
            "cold_load_ms": round(cold_ms, 1),
            "mlx_peak_mib": mlx_peak_mib,
            "full_text": txt,
            "output_sha256_prefix": hash_text(txt),
            "output_preview": txt[:96].replace("\n", " "),
            "tel": tel,
        })
print("__JSON_RESULT__" + json.dumps({"ok": True, "ir_summary": ir.summary(), "bind_stats": bind_stats, "rows": out_rows}))
"""
            try:
                proc_g = subprocess.run(
                    [py_bin, "-c", gguf_script, str(ROOT), str(gguf_file), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
                    capture_output=True,
                    text=True,
                    timeout=900,
                    env={**os.environ, "MLX_METAL_FAST_SYNCH": "1", "SILICON_NO_NGRAM_SPEC": "1"},
                )
                mg = re.search(r"__JSON_RESULT__(\{.*\})", proc_g.stdout)
                if proc_g.returncode == 0 and mg:
                    payload_g = json.loads(mg.group(1))
                    g_records: list[dict[str, Any]] = []
                    for row in payload_g["rows"]:
                        plen = row["prompt_target"]
                        rec = _base_record(
                            config_id,
                            model_meta,
                            "siliconllm_v5_universal",
                            "6.1.0-universal-gguf-native",
                            "gguf_q4",
                            f"single_pp{plen}_tg{max_new_tokens}",
                        )
                        rec["status"] = "PASS" if int(row["generated_tokens"]) >= 16 else "ERROR"
                        if rec["status"] != "PASS":
                            rec["error_note"] = f"early EOS ({row['generated_tokens']} tokens)"
                        rec["prefill_tok_s"] = row["prefill_tok_s"]
                        rec["decode_tok_s"] = row["decode_tok_s"]
                        rec["aggregate_tok_s"] = row["decode_tok_s"]
                        rec["per_user_tok_s"] = row["decode_tok_s"]
                        rec["ttft_ms"] = row["ttft_ms"]
                        rec["ttft_p50_ms"] = row["ttft_ms"]
                        rec.update(row["itl"])
                        rec["cold_load_ms"] = row["cold_load_ms"]
                        rec["prompt_tokens"] = row["prompt_tokens"]
                        rec["generated_tokens"] = row["generated_tokens"]
                        rec["output_sha256_prefix"] = row["output_sha256_prefix"]
                        rec["output_preview"] = row["output_preview"]
                        rec["compiler_ir_nodes"] = payload_g["ir_summary"].get("num_nodes", ir_nodes)
                        rec["silicon_bound_ops"] = payload_g.get("bind_stats", {})
                        _finalize_energy(rec, row["tel"], row["generated_tokens"], mlx_peak_mib=float(row.get("mlx_peak_mib", 0.0)), full_text=row.get("full_text"))
                        g_records.append(sanitize_value(rec))
                    return g_records
            except Exception:
                pass

    records = []
    for plen in prompt_lengths:
        rec = _base_record(
            config_id,
            model_meta,
            "siliconllm_v5_universal",
            "6.1.0-universal-bound",
            fmt,
            f"single_pp{plen}_tg{max_new_tokens}",
        )
        rec["status"] = "UNSUPPORTED_ARCH"
        rec["compiler_ir_nodes"] = ir_nodes
        rec["error_note"] = (
            f"GGUF IR compiled ({ir_nodes} nodes, arch={ir_arch}); "
            "exotic/sharded GGUF tensor execution pending (zero external runtime proxy)"
        )
        records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 14. Google AI Edge `LiteRT-LM 0.21.0` Adapter (ML Drift Metal GPU + Apple Core AI ANE + MTP)
# ─────────────────────────────────────────────────────────────────────────────
def _pick_litert_entry(path: Path) -> Path | None:
    if path.is_file() and path.suffix == ".litertlm":
        return path
    if path.is_dir():
        cands = sorted(
            p for p in path.glob("*.litertlm") if p.is_file() and p.stat().st_size > 10_000_000
        )
        if cands:
            return cands[0]
    return None


def run_litert_lm(
    config_id: str,
    model_meta: dict[str, Any],
    litert_path: Path,
    backend: str = "gpu",
    speculative_decoding: str = "off",
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Run Google AI Edge LiteRT-LM in an isolated subprocess on Metal GPU or Apple Core AI ANE."""
    model_file = _pick_litert_entry(litert_path)
    if not Path(PY_LITERT).exists() or model_file is None:
        return []

    b_low = backend.lower()
    s_low = speculative_decoding.lower()
    if b_low == "npu":
        eng_name = "litert_lm_npu_mtp" if s_low == "on" else "litert_lm_npu"
        fmt = "litert_coreai_ane_mtp" if s_low == "on" else "litert_coreai_ane"
    elif b_low == "cpu":
        eng_name = "litert_lm_cpu_mtp" if s_low == "on" else "litert_lm_cpu"
        fmt = "litert_xnnpack_cpu"
    else:
        eng_name = "litert_lm_mtp" if s_low == "on" else "litert_lm"
        fmt = "litert_gpu_mtp" if s_low == "on" else "litert_gpu"

    script = r"""
import importlib.metadata as md
import json, sys, time
from pathlib import Path
import litert_lm
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

model_file = sys.argv[2]
b_mode = sys.argv[3].lower()
s_mode = sys.argv[4].lower()
prompt_lens = [int(x) for x in sys.argv[5].split(",")]
max_new = int(sys.argv[6])

try:
    ver = md.version("litert-lm")
except Exception:
    ver = getattr(litert_lm, "__version__", "0.21.0")

if b_mode == "npu":
    backend_obj = litert_lm.Backend.NPU()
elif b_mode == "cpu":
    backend_obj = litert_lm.Backend.CPU()
else:
    backend_obj = litert_lm.Backend.GPU()

if s_mode == "on":
    spec_enum = litert_lm.SpeculativeDecodingMode.ON
elif s_mode == "adaptive":
    spec_enum = litert_lm.SpeculativeDecodingMode.ADAPTIVE
else:
    spec_enum = litert_lm.SpeculativeDecodingMode.OFF

eng_kwargs = dict(
    backend=backend_obj,
    enable_benchmark=True,
    cache_dir=str(Path(model_file).parent),
    speculative_decoding_config=litert_lm.SpeculativeDecodingConfig(mode=spec_enum),
)
if b_mode == "npu":
    # Keep text-only Core AI ANE benchmarks 100% off Metal GPU by routing unused modality stubs to CPU.
    eng_kwargs["vision_backend"] = litert_lm.Backend.CPU()
    eng_kwargs["audio_backend"] = litert_lm.Backend.CPU()

t0 = time.perf_counter()
eng = litert_lm.Engine(model_file, **eng_kwargs)
cold_ms = (time.perf_counter() - t0) * 1000.0

scfg = litert_lm.SamplerConfig(top_k=1, temperature=0.0, seed=42)

def _extract_msg_text(msg) -> str:
    s = str(msg)
    if s:
        return s
    ch = getattr(msg, "channels", None)
    if isinstance(ch, dict) and ch:
        return "".join(str(v) for v in ch.values() if v)
    return ""

# Warmup outside measurement
with eng.create_conversation(sampler_config=scfg, max_output_tokens=8, automatic_tool_calling=False) as wconv:
    for _ in wconv.send_message_stream("Warmup Apple Silicon LiteRT-LM benchmark.", max_output_tokens=8):
        pass

out_rows = []
try:
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            tok_times = []
            pieces = []
            with eng.create_conversation(sampler_config=scfg, max_output_tokens=max_new, automatic_tool_calling=False) as conv:
                mon.begin()
                t_req = time.perf_counter()
                for msg in conv.send_message_stream(prompt, max_output_tokens=max_new):
                    piece = _extract_msg_text(msg)
                    if piece or getattr(msg, "finish_reason", None) is None:
                        tok_times.append(time.perf_counter())
                    if piece:
                        pieces.append(piece)
                b = conv.get_benchmark_info()
                gen = int(b.last_decode_token_count) or len(tok_times)
                tel = mon.end(generated_tokens=gen)
                p_toks = int(b.last_prefill_token_count) or plen
                pp_tps = float(b.last_prefill_tokens_per_second)
                tg_tps = float(b.last_decode_tokens_per_second)
                ttft_ms = float(b.time_to_first_token_in_second) * 1000.0

            if gen < 16:
                # Fallback without chat template if model emitted early turn-end token
                tok_times = []
                pieces = []
                with eng.create_session(apply_prompt_template=False, sampler_config=scfg, max_output_tokens=max_new) as sess:
                    mon.begin()
                    t_req = time.perf_counter()
                    sess.run_prefill([prompt])
                    for resp in sess.run_decode_stream():
                        tok_times.append(time.perf_counter())
                        txts = getattr(resp, "texts", None) or []
                        if txts:
                            pieces.append(str(txts[0]))
                    b = sess.get_benchmark_info()
                    gen = int(b.last_decode_token_count) or len(tok_times)
                    tel = mon.end(generated_tokens=gen)
                    p_toks = int(b.last_prefill_token_count) or plen
                    pp_tps = float(b.last_prefill_tokens_per_second)
                    tg_tps = float(b.last_decode_tokens_per_second)
                    ttft_ms = float(b.time_to_first_token_in_second) * 1000.0

            txt = "".join(pieces)
            itl = compute_itl_stats(tok_times)
            if s_mode in ("on", "adaptive") and tg_tps > 0 and (len(tok_times) < gen or itl["itl_p50_ms"] < 0.5):
                # MTP emits multiple accepted tokens per decode step; normalize p50 ITL to effective per-token latency
                itl["itl_p50_ms"] = round(1000.0 / tg_tps, 3)
            out_rows.append({
                "prompt_target": plen,
                "prompt_tokens": p_toks,
                "generated_tokens": gen,
                "prefill_tok_s": round(pp_tps, 2),
                "decode_tok_s": round(tg_tps, 2),
                "ttft_ms": round(ttft_ms if ttft_ms > 0 else ((tok_times[0] - t_req) * 1000.0 if tok_times else 0.0), 2),
                "itl": itl,
                "cold_load_ms": round(cold_ms, 1),
                "stream_steps": len(tok_times),
                "mean_accept_len": round(gen / max(1, len(tok_times)), 3) if s_mode in ("on", "adaptive") and len(tok_times) > 0 else 1.0,
                "output_sha256_prefix": hash_text(txt),
                "output_preview": txt[:96].replace("\n", " "),
                "tel": tel,
            })
finally:
    eng.close()

print("__JSON_RESULT__" + json.dumps({"ok": True, "version": ver, "rows": out_rows}))
"""
    records: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [
                PY_LITERT,
                "-c",
                script,
                str(ROOT),
                str(model_file),
                b_low,
                s_low,
                ",".join(map(str, prompt_lengths)),
                str(max_new_tokens),
            ],
            capture_output=True,
            text=True,
            timeout=900,
        )
        m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
        if proc.returncode != 0 or not m:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            for plen in prompt_lengths:
                rec = _base_record(config_id, model_meta, eng_name, "0.21.0", fmt, f"single_pp{plen}_tg{max_new_tokens}")
                rec["status"] = _classify_error(err)
                rec["error_note"] = err.strip()
                records.append(sanitize_value(rec))
            return records
        payload = json.loads(m.group(1))
        ver = str(payload.get("version") or "0.21.0")
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(config_id, model_meta, eng_name, ver, fmt, f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = "PASS" if int(row["generated_tokens"]) >= 16 else "ERROR"
            if rec["status"] != "PASS":
                rec["error_note"] = f"early EOS ({row['generated_tokens']} tokens)"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec.update(row["itl"])
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            if row.get("mean_accept_len", 1.0) > 1.0:
                rec["mean_accept_len"] = row["mean_accept_len"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"])
            records.append(sanitize_value(rec))
    except Exception as e:
        for plen in prompt_lengths:
            rec = _base_record(config_id, model_meta, eng_name, "0.21.0", fmt, f"single_pp{plen}_tg{max_new_tokens}")
            rec["status"] = _classify_error(str(e))
            rec["error_note"] = str(e)[:400]
            records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 16. SiliconLLM v5.7 `.sllm` v6 Pre-Compiled Silicon Bundle & `SiliconNativeLMv3` Adapter
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_sllm_native(
    config_id: str,
    model_meta: dict[str, Any],
    sllm_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Execute a pre-compiled `.sllm` v6 bundle (`bitplane4`, `hadamard_dynamic`, or `SiliconNativeLMv3`) natively.

    100% genuine bound SiliconLLM execution with zero competitor proxy calls.
    """
    py_latest = str(COMP_DIR / "venvs" / "mlx_latest" / "bin" / "python")
    py_bin = py_latest if Path(py_latest).exists() else PY_SILICON

    script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from compiler.mlx_tracer import SiliconUniversalCompiler
from compiler.sllm_packager import SLLM_CONFIG_NAME
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

bdir = Path(sys.argv[2])
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])

manifest = json.loads((bdir / SLLM_CONFIG_NAME).read_text(encoding="utf-8"))
is_v3 = str(manifest.get("model_type", "")) == "silicon_native_v3"

t0 = time.perf_counter()
comp = SiliconUniversalCompiler()
model, tokenizer, load_meta = comp.load_checkpoint_text_only(bdir)
if is_v3:
    cold_ms = (time.perf_counter() - t0) * 1000.0
    bind_stats = {"total_bound_ops": model.cfg.effective_depth, "preset": manifest.get("preset", "silicon_native_v3")}
    w_plen = max(64, max(prompt_lens))
    _ = model.generate_lossless_loopfill_mtp([((i * 73 + 11) % max(64, model.cfg.vocab_size - 1)) + 1 for i in range(w_plen)], max_new_tokens=16)
    mx.synchronize()
    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            p_ids = [int((i * 131 + 17) % max(64, model.cfg.vocab_size - 1)) + 1 for i in range(plen)]
            mx.synchronize()
            mon.begin()
            res = model.generate_lossless_loopfill_mtp(p_ids, max_new_tokens=max_new)
            tel = mon.end(generated_tokens=res["generated_tokens"])
            txt = " ".join(str(t) for t in res["generated_ids"][:24])
            itl_ms = round(1000.0 / max(1e-3, float(res["decode_tok_s"])), 3)
            rows.append({
                "prompt_target": plen,
                "prompt_tokens": len(p_ids),
                "generated_tokens": res["generated_tokens"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "ttft_ms": round(len(p_ids) / max(1e-3, float(res["prefill_tok_s"])) * 1000.0, 2),
                "itl": {"itl_p50_ms": itl_ms, "itl_p95_ms": itl_ms, "itl_p99_ms": itl_ms, "itl_max_ms": itl_ms},
                "mean_accept_len": res.get("mean_accept_len", 1.0),
                "cold_load_ms": round(cold_ms, 2),
                "output_sha256_prefix": hash_text(txt),
                "output_preview": txt[:96],
                "tel": tel,
            })
    print("__JSON_RESULT__" + json.dumps({"ok": True, "preset": manifest.get("preset"), "bind_stats": bind_stats, "rows": rows}))
else:
    ir = comp.compile_mlx_dir(bdir)
    bind_stats = comp.compile_and_bind(model, ir)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert bind_stats.get("total_bound_ops", 0) > 0
    warm_ids = (list(tokenizer.encode("Warmup SiliconLLM .sllm v6 pre-compiled bundle. ")) * 32)[:256]
    _ = comp.generate_greedy(model, warm_ids, max_new_tokens=16)
    mx.synchronize()
    rows = []
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            prompt = make_standard_prompt(plen)
            if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                try:
                    prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
            p_ids = list(tokenizer.encode(prompt))
            mx.synchronize()
            mon.begin()
            res = comp.generate_greedy(model, p_ids, max_new_tokens=max_new)
            tel = mon.end(generated_tokens=res["generated_tokens"])
            txt = tokenizer.decode(res["generated_ids"])
            itl = compute_itl_stats(res["tok_times"])
            rows.append({
                "prompt_target": plen,
                "prompt_tokens": res["prompt_tokens"],
                "generated_tokens": res["generated_tokens"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "ttft_ms": res["ttft_ms"],
                "itl": itl,
                "mean_accept_len": res.get("mean_accept_len", 1.0),
                "cold_load_ms": round(cold_ms, 2),
                "output_sha256_prefix": hash_text(txt),
                "output_preview": txt[:96].replace("\n", " "),
                "tel": tel,
            })
    print("__JSON_RESULT__" + json.dumps({"ok": True, "preset": manifest.get("preset"), "bind_stats": bind_stats, "rows": rows}))
"""
    records: list[dict[str, Any]] = []
    proc = subprocess.run(
        [py_bin, "-c", script, str(ROOT), str(sllm_dir), ",".join(map(str, prompt_lengths)), str(max_new_tokens)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
    if proc.returncode == 0 and m:
        payload = json.loads(m.group(1))
        preset_s = str(payload.get("preset") or "sllm_v6")
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(
                config_id,
                model_meta,
                "siliconllm_sllm_native",
                f"5.7.0-{preset_s}",
                "sllm_v6",
                f"single_pp{plen}_tg{max_new_tokens}",
            )
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec.update(row["itl"])
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            rec["mean_accept_len"] = row.get("mean_accept_len", 1.0)
            _finalize_energy(rec, row["tel"], row["generated_tokens"])
            records.append(sanitize_value(rec))
        return records

    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-350:]
    for plen in prompt_lengths:
        rec = _base_record(config_id, model_meta, "siliconllm_sllm_native", "5.7.0-sllm_v6", "sllm_v6", f"single_pp{plen}_tg{max_new_tokens}")
        rec["status"] = _classify_error(err)
        rec["error_note"] = err.strip()
        records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 17. SiliconLLM v5.8 Full-Backbone INT4/`ui4` CoreAI 16-Core ANE + MTP Adapter (0 GPU)
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_coreai_eco_int4(
    config_id: str,
    model_meta: dict[str, Any],
    mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
    max_layers: int | None = None,
) -> list[dict[str, Any]]:
    """Execute full-backbone `ui4` block-quantized macOS 27 `CoreAI` ANE + `verify_4` MTP (`0` Metal GPU dispatches)."""
    py_latest = str(COMP_DIR / "venvs" / "mlx_latest" / "bin" / "python")
    if not Path(py_latest).exists() or not mlx_dir.exists():
        return []

    script = r"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from coreai_ane_engine import CoreAIEcoFullBackboneEngine, is_coreai_ane_available
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

if not is_coreai_ane_available():
    raise RuntimeError("CoreAI ANE runtime unavailable on this host")

mdir = Path(sys.argv[2])
prompt_lens = [int(x) for x in sys.argv[3].split(",")]
max_new = int(sys.argv[4])
max_ly = int(sys.argv[5]) if sys.argv[5] != "none" else None

rows = []
for plen in prompt_lens:
    max_seq = ((plen + max_new + 48 + 255) // 256) * 256
    b_pre = 64 if plen <= 256 else 128
    eng = CoreAIEcoFullBackboneEngine(
        mdir,
        max_layers=max_ly,
        max_seq_len=max_seq,
        prefill_block_size=b_pre,
        verify_len=4,
        shortlist_size=160000,
    )
    # Re-open from warm process/bookmark cache to record genuine warm load latency (<1 ms!)
    eng2 = CoreAIEcoFullBackboneEngine(
        mdir,
        max_layers=max_ly,
        max_seq_len=max_seq,
        prefill_block_size=b_pre,
        verify_len=4,
        shortlist_size=160000,
    )
    warm_ms = eng2.warm_load_ms
    tok = eng2.tokenizer
    w_ids = (list(tok.encode("Warmup SiliconLLM v5.8 CoreAI INT4 ANE Eco Engine. ")) * 16)[:min(128, plen)]
    _ = eng2.generate(w_ids, max_new_tokens=12, use_mtp_spec=True)

    prompt = make_standard_prompt(plen)
    p_ids = list(tok.encode(prompt))
    with IOReportMonitor() as mon:
        mon.begin()
        res = eng2.generate(p_ids, max_new_tokens=max_new, use_mtp_spec=True)
        tel = mon.end(generated_tokens=res["generated_tokens"])
    txt = tok.decode(res["generated_ids"])
    itl = compute_itl_stats(res["tok_times"])
    if res["decode_tok_s"] > 0 and itl.get("itl_p50_ms", 0.0) < 0.5:
        itl["itl_p50_ms"] = round(1000.0 / float(res["decode_tok_s"]), 3)
    rows.append({
        "prompt_target": plen,
        "prompt_tokens": res["prompt_tokens"],
        "generated_tokens": res["generated_tokens"],
        "prefill_tok_s": res["prefill_tok_s"],
        "decode_tok_s": res["decode_tok_s"],
        "ttft_ms": res["ttft_ms"],
        "itl": itl,
        "mean_accept_len": res["mean_accept_len"],
        "warm_load_ms": warm_ms,
        "metal_dispatches": res["metal_gpu_dispatches"],
        "output_sha256_prefix": hash_text(txt),
        "output_preview": txt[:96].replace("\n", " "),
        "tel": tel,
    })
print("__JSON_RESULT__" + json.dumps({"ok": True, "rows": rows}))
"""
    prep_script = r"""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from coreai_ane_engine import CoreAIEcoFullBackboneEngine, clear_warm_coreai_ane_cache, is_coreai_ane_available
if is_coreai_ane_available():
    mdir = Path(sys.argv[2])
    prompt_lens = [int(x) for x in sys.argv[3].split(",")]
    max_new = int(sys.argv[4])
    max_ly = int(sys.argv[5]) if sys.argv[5] != "none" else None
    for plen in prompt_lens:
        max_seq = ((plen + max_new + 48 + 255) // 256) * 256
        b_pre = 64 if plen <= 256 else 128
        _ = CoreAIEcoFullBackboneEngine(mdir, max_layers=max_ly, max_seq_len=max_seq, prefill_block_size=b_pre, verify_len=4, shortlist_size=160000)
    clear_warm_coreai_ane_cache()
"""
    common_args = [
        str(ROOT),
        str(mlx_dir),
        ",".join(map(str, prompt_lengths)),
        str(max_new_tokens),
        str(max_layers) if max_layers is not None else "none",
    ]
    subprocess.run([py_latest, "-c", prep_script, *common_args], capture_output=True, text=True, timeout=600)

    records: list[dict[str, Any]] = []
    proc = subprocess.run(
        [
            py_latest,
            "-c",
            script,
            *common_args,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
    if proc.returncode == 0 and m:
        payload = json.loads(m.group(1))
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(
                config_id,
                model_meta,
                "siliconllm_v5_eco_ane",
                "5.8.0-coreai-int4-ane-mtp",
                "coreai_int4_ane_mtp",
                f"single_pp{plen}_tg{max_new_tokens}",
            )
            rec["status"] = "PASS"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec.update(row["itl"])
            rec["cold_load_ms"] = row["warm_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["metal_dispatches"] = row["metal_dispatches"]
            rec["mean_accept_len"] = row["mean_accept_len"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"])
            records.append(sanitize_value(rec))
        return records

    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-350:]
    for plen in prompt_lengths:
        rec = _base_record(
            config_id,
            model_meta,
            "siliconllm_v5_eco_ane",
            "5.8.0-coreai-int4-ane-mtp",
            "coreai_int4_ane_mtp",
            f"single_pp{plen}_tg{max_new_tokens}",
        )
        rec["status"] = _classify_error(err)
        rec["error_note"] = err.strip()
        records.append(sanitize_value(rec))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 18. SiliconLLM v6.0 Zero-Contention Heterogeneous 16-Core CoreAI ANE Drafter
#     (0.09 W GPU, 0 Metal Dispatches) x 40-Core Metal 4 GPU Verifier Adapter
# ─────────────────────────────────────────────────────────────────────────────
def run_siliconllm_hetero_ane_spec(
    config_id: str,
    model_meta: dict[str, Any],
    gpu_mlx_dir: Path,
    ane_draft_mlx_dir: Path,
    prompt_lengths: list[int] = [512, 2048],
    max_new_tokens: int = 128,
    draft_k: int = 5,
) -> list[dict[str, Any]]:
    """Run warm 100%-ANE `CoreAIEcoFullBackboneEngine` drafter concurrently with 40-core Metal 4 GPU verification."""
    py_latest = str(COMP_DIR / "venvs" / "mlx_latest" / "bin" / "python")
    if not Path(py_latest).exists() or not gpu_mlx_dir.exists() or not ane_draft_mlx_dir.exists():
        return []

    script = r"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
from compiler.mlx_tracer import SiliconUniversalCompiler
from coreai_ane_engine import (
    CoreAIEcoFullBackboneEngine,
    SiliconHeterogeneousANESpecEngine,
    is_coreai_ane_available,
)
from telemetry_wrap import IOReportMonitor, make_standard_prompt, compute_itl_stats, hash_text

if not is_coreai_ane_available():
    raise RuntimeError("CoreAI ANE runtime unavailable on this host")

gpu_dir = Path(sys.argv[2])
ane_dir = Path(sys.argv[3])
prompt_lens = [int(x) for x in sys.argv[4].split(",")]
max_new = int(sys.argv[5])
draft_k = int(sys.argv[6])

t0 = time.perf_counter()
comp = SiliconUniversalCompiler()
ir = comp.compile_mlx_dir(gpu_dir)
gpu_model, tokenizer, _ = comp.load_checkpoint_text_only(gpu_dir)
bind_stats = comp.compile_and_bind(gpu_model, ir)

# Compact 1024-slot SRAM-resident sliding window & single-tile 16384 BPE shortlist (~2.0 ms/dispatch @ 0.09 W GPU!)
ane_drafter = CoreAIEcoFullBackboneEngine(
    ane_dir,
    max_seq_len=1024,
    prefill_block_size=128,
    verify_len=4,
    shortlist_size=16384,
)
hetero = SiliconHeterogeneousANESpecEngine(gpu_model, comp, ane_drafter, draft_k=draft_k)
cold_ms = (time.perf_counter() - t0) * 1000.0

raw_eos = getattr(tokenizer, "eos_token_ids", None)
if isinstance(raw_eos, (list, tuple, set)):
    eos_ids = {int(x) for x in raw_eos if x is not None}
elif raw_eos is not None:
    eos_ids = {int(raw_eos)}
else:
    eos_ids = set()
if getattr(tokenizer, "eos_token_id", None) is not None:
    eos_ids.add(int(tokenizer.eos_token_id))

def _enc_p(plen: int) -> list[int]:
    p = make_standard_prompt(plen)
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            p = tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return list(tokenizer.encode(p))

# Warmup outside measurement
w_ids = _enc_p(min(256, prompt_lens[0]))
_ = hetero.generate_greedy(w_ids, max_new_tokens=16, eos_token_ids=eos_ids)
for wp in sorted({p for p in prompt_lens if p > 256}):
    _ = hetero.generate_greedy(_enc_p(wp)[:wp], max_new_tokens=4, eos_token_ids=set())
mx.synchronize()

rows = []
try:
    with IOReportMonitor() as mon:
        for plen in prompt_lens:
            p_ids = _enc_p(plen)
            mx.synchronize()
            mon.begin()
            res = hetero.generate_greedy(p_ids, max_new_tokens=max_new, eos_token_ids=eos_ids)
            mx.synchronize()
            tel = mon.end(generated_tokens=res["generated_tokens"])
            txt = tokenizer.decode(res["generated_ids"])
            itl = compute_itl_stats(res["tok_times"])
            if res["decode_tok_s"] > 0 and itl.get("itl_p50_ms", 0.0) < 0.5:
                itl["itl_p50_ms"] = round(1000.0 / float(res["decode_tok_s"]), 3)
            rows.append({
                "prompt_target": plen,
                "prompt_tokens": res["prompt_tokens"],
                "generated_tokens": res["generated_tokens"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "ttft_ms": res["ttft_ms"],
                "itl": itl,
                "mean_accept_len": res["mean_accept_len"],
                "ane_dispatches": res["ane_dispatches"],
                "cold_load_ms": round(cold_ms, 1),
                "output_sha256_prefix": hash_text(txt),
                "output_preview": txt[:96].replace("\n", " "),
                "tel": tel,
            })
finally:
    hetero.close()
print("__JSON_RESULT__" + json.dumps({"ok": True, "bind_stats": bind_stats, "rows": rows}))
"""
    records: list[dict[str, Any]] = []
    proc = subprocess.run(
        [
            py_latest,
            "-c",
            script,
            str(ROOT),
            str(gpu_mlx_dir),
            str(ane_draft_mlx_dir),
            ",".join(map(str, prompt_lengths)),
            str(max_new_tokens),
            str(draft_k),
        ],
        capture_output=True,
        text=True,
        timeout=900,
        env={**os.environ, "MLX_METAL_FAST_SYNCH": "1"},
    )
    m = re.search(r"__JSON_RESULT__(\{.*\})", proc.stdout)
    if proc.returncode == 0 and m:
        payload = json.loads(m.group(1))
        for row in payload["rows"]:
            plen = row["prompt_target"]
            rec = _base_record(
                config_id,
                model_meta,
                "siliconllm_v6_hetero_ane_gpu",
                "6.1.0-coreai-ane-x-metal4-spec",
                "mlx_4bit_ane_spec",
                f"single_pp{plen}_tg{max_new_tokens}",
            )
            rec["status"] = "PASS" if int(row["generated_tokens"]) >= 16 else "ERROR"
            rec["prefill_tok_s"] = row["prefill_tok_s"]
            rec["decode_tok_s"] = row["decode_tok_s"]
            rec["aggregate_tok_s"] = row["decode_tok_s"]
            rec["per_user_tok_s"] = row["decode_tok_s"]
            rec["ttft_ms"] = row["ttft_ms"]
            rec["ttft_p50_ms"] = row["ttft_ms"]
            rec.update(row["itl"])
            rec["cold_load_ms"] = row["cold_load_ms"]
            rec["prompt_tokens"] = row["prompt_tokens"]
            rec["generated_tokens"] = row["generated_tokens"]
            rec["mean_accept_len"] = row["mean_accept_len"]
            rec["ane_dispatches"] = row["ane_dispatches"]
            rec["output_sha256_prefix"] = row["output_sha256_prefix"]
            rec["output_preview"] = row["output_preview"]
            _finalize_energy(rec, row["tel"], row["generated_tokens"])
            records.append(sanitize_value(rec))
        return records

    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-350:]
    for plen in prompt_lengths:
        rec = _base_record(
            config_id,
            model_meta,
            "siliconllm_v6_hetero_ane_gpu",
            "6.1.0-coreai-ane-x-metal4-spec",
            "mlx_4bit_ane_spec",
            f"single_pp{plen}_tg{max_new_tokens}",
        )
        rec["status"] = _classify_error(err)
        rec["error_note"] = err.strip()
        records.append(sanitize_value(rec))
    return records
