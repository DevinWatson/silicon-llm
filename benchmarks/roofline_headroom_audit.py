"""Apple Silicon Physical Roofline, PMP0/AMCC Memory-Traffic Inflation & 4-Subsystem Duty-Cycle Auditor.

Answers the fundamental systems engineering question for any model in the catalog:
    "How close are we to 100% physical hardware limits across every subsystem (GPU, ANE, CPU, DRAM),
     and where is every single microsecond or megabyte of remaining headroom hiding?"

Combines:
1. Live empirical hardware ceiling calibration (`PMP0 DCS AMCC` & `AFR AMCC` GB/s + Metal 4 NAX TFLOPS).
2. Exact safetensors header algorithmic minimum byte accounting (`Bytes_min(L)`) separating active backbone
   weights, expected unique MoE experts for batch `L`, external `mmap` PLE vs active PLE rows, tied/untied
   `lm_head`, KV cache (including sliding-window ring caps & Gemma 4 KV sharing), and MTP drafter weights.
3. Isolated child-process `IOReportMonitor` hardware windows for Prefill (`pp512`) and Decode (`tg128`), capturing:
   - `40-Core Metal 4 GPU`: `GPUPH` active residency %, DVFS MHz, Watts, `PMU_RC` stall reasons, spill hits
   - `PMP0 / AMCC Unified Memory Controller`: `DCS AMCC RD/WR/Total/Peak-Bin GB/s`, `AFR AMCC GB/s`,
     idle-subtracted physical bytes/token, and Memory Traffic Inflation Ratio `rho_mem = Bytes_phys / Bytes_min`
   - `16-Core CoreAI ANE`: `ANE Watts`, `ane0`/`dart-ane0` hardware interrupt counts & MATU ms, `SOC-NI ANE GB/s`
   - `16-Core ARMv9 CPU`: `ECPU/MCPU/PCPU` cluster active duty-cycle %, CPU Watts, IPC, instructions/token
4. Sub-layer micro-waterfall (`Backbone+PLE`, `Target LM Head`, `MTP/Speculative Drafter`,
   and `Host Loop / Async Bubble`) to pinpoint exact reclaimable latency.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from head_to_head_suite import ALL_CATALOG, resolve_local_assets  # noqa: E402
from telemetry_wrap import (  # noqa: E402
    IOReportMonitor,
    get_hardware_profile,
    make_standard_prompt,
    sanitize_value,
)

COMP_DIR = ROOT.parent / "competitors"
PY_LATEST = COMP_DIR / "venvs" / "mlx_latest" / "bin" / "python"
PY_EXO = COMP_DIR / "venvs" / "exo" / "bin" / "python"
PY_VLM = COMP_DIR / "venvs" / "vllm_mlx" / "bin" / "python"


def detect_theoretical_specs(hw: dict[str, Any]) -> dict[str, float]:
    """Return physical spec ceilings for the detected Apple Silicon SoC."""
    chip = str(hw.get("chip", "")).upper()
    gpu_cores = int(hw.get("gpu_cores", 0) or 40)
    if "M5 MAX" in chip:
        bw_gbps = 614.0 if gpu_cores >= 38 else 460.0
    elif "M5 PRO" in chip:
        bw_gbps = 307.0
    elif "M5" in chip:
        bw_gbps = 153.6
    elif "M4 MAX" in chip:
        bw_gbps = 546.0 if gpu_cores >= 38 else 410.0
    elif "M4 PRO" in chip:
        bw_gbps = 273.0
    elif "M3 MAX" in chip:
        bw_gbps = 400.0 if gpu_cores >= 38 else 300.0
    elif "M2 ULTRA" in chip or "M1 ULTRA" in chip:
        bw_gbps = 800.0
    else:
        bw_gbps = max(150.0, gpu_cores * 15.35)
    return {
        "theoretical_dram_gbps": bw_gbps,
        "gpu_cores": float(gpu_cores),
    }


def calibrate_empirical_ceilings() -> dict[str, Any]:
    """Measure idle AMCC background floor, empirical streaming DRAM GB/s, and Metal 4 matmul TFLOPS."""
    import mlx.core as mx

    hw = get_hardware_profile()
    specs = detect_theoretical_specs(hw)

    with IOReportMonitor() as mon_idle:
        mon_idle.begin()
        time.sleep(0.25)
        idle_tel = mon_idle.end(0)

    bufs = [mx.ones((64 * 1024 * 1024,), dtype=mx.float32) * float(i + 1) for i in range(8)]
    mx.eval(*bufs)
    mx.eval(*[mx.sum(b) for b in bufs])

    iters = 8
    bytes_payload = iters * 8 * 256 * 1024 * 1024
    with IOReportMonitor() as mon_bw:
        mon_bw.begin()
        t0 = time.perf_counter()
        for _ in range(iters):
            sums = [mx.sum(b) for b in bufs]
            mx.eval(*sums)
        dt_bw = max(1e-6, time.perf_counter() - t0)
        bw_tel = mon_bw.end(0)
    del bufs
    mx.clear_cache()

    emp_payload_gbps = (bytes_payload / dt_bw) / 1e9

    n = 4096
    a = mx.ones((n, n), dtype=mx.float16)
    bs_mm = [mx.ones((n, n), dtype=mx.float16) * float(1.0 + 0.01 * i) for i in range(6)]
    mx.eval(a, *bs_mm)
    mx.eval(a @ bs_mm[0])
    mm_iters = 2
    t0 = time.perf_counter()
    for _ in range(mm_iters):
        cs = [a @ bm for bm in bs_mm]
        mx.eval(*cs)
    dt_mm = max(1e-6, time.perf_counter() - t0)
    fp16_tflops = (mm_iters * len(bs_mm) * 2.0 * (n ** 3) / dt_mm) / 1e12
    del a, bs_mm, cs
    mx.clear_cache()

    return {
        "hardware": hw,
        "theoretical_dram_gbps": specs["theoretical_dram_gbps"],
        "idle_dcs_dram_gbps": idle_tel.get("dram_total_gbps", 0.0),
        "idle_afr_dram_gbps": idle_tel.get("afr_total_gbps", 0.0),
        "empirical_payload_read_gbps": round(emp_payload_gbps, 1),
        "empirical_dcs_dram_gbps": bw_tel.get("dram_total_gbps", 0.0),
        "empirical_dcs_peak_bin_gbps": bw_tel.get("dram_peak_bin_gbps", 0.0),
        "empirical_afr_dram_gbps": bw_tel.get("afr_total_gbps", 0.0),
        "empirical_fp16_tflops": round(fp16_tflops, 2),
        "calibration_gpu_duty_pct": bw_tel.get("gpu_active_residency_pct", 0.0),
        "calibration_gpu_watts": bw_tel.get("gpu_watts", 0.0),
    }


_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def read_safetensors_headers(model_dir: Path) -> dict[str, tuple[str, list[int], int]]:
    """Read tensor `(dtype, shape, nbytes)` from safetensors headers in <5ms without loading weights."""
    tensors: dict[str, tuple[str, list[int], int]] = {}
    for st in sorted(model_dir.glob("*.safetensors")):
        try:
            with st.open("rb") as f:
                hdr_len_raw = f.read(8)
                if len(hdr_len_raw) < 8:
                    continue
                hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            for k, meta in hdr.items():
                if k == "__metadata__" or not isinstance(meta, dict):
                    continue
                offs = meta.get("data_offsets")
                shape = [int(x) for x in (meta.get("shape") or [])]
                dt = str(meta.get("dtype", "U32"))
                if isinstance(offs, list) and len(offs) == 2:
                    nbytes = int(offs[1]) - int(offs[0])
                else:
                    el = 1
                    for s in shape:
                        el *= s
                    nbytes = el * _DTYPE_BYTES.get(dt, 2)
                tensors[k] = (dt, shape, nbytes)
        except Exception:
            continue
    return tensors


def _pick_gguf_file(gguf_dir: Path | None) -> Path | None:
    if gguf_dir is None or not gguf_dir.exists():
        return None
    if gguf_dir.is_file() and gguf_dir.suffix == ".gguf":
        return gguf_dir
    cands = sorted(
        p for p in gguf_dir.rglob("*.gguf")
        if p.is_file() and "mmproj" not in p.name.lower() and p.stat().st_size > 10_000_000
    )
    return cands[0] if cands else None


def compute_algorithmic_model_bytes(
    model_path: Path,
    seq_len: int = 576,
    verify_batch_len: int = 1,
    mtp_gguf_bytes: int = 0,
    mtp_steps: int = 0,
) -> dict[str, Any]:
    """Compute exact algorithmic minimum DRAM bytes per forward pass (`L=1` or `L=verify_batch_len`)."""
    if model_path.is_file() and model_path.suffix == ".gguf":
        fsize = model_path.stat().st_size
        name_l = model_path.name.lower()
        active_frac = 0.22 if ("zaya" in name_l or "a1b" in name_l or "a3b" in name_l) else 1.0
        active_w = int(fsize * active_frac)
        return {
            "format": "gguf",
            "total_checkpoint_bytes": fsize,
            "vision_audio_skipped_bytes": 0,
            "ple_total_bytes": 0,
            "ple_active_step_bytes": 0,
            "embed_head_active_bytes": 0,
            "dense_backbone_bytes": active_w,
            "moe_expert_total_bytes": fsize - active_w,
            "moe_expert_active_bytes": 0,
            "in_checkpoint_mtp_bytes": 0,
            "kv_cache_step_bytes": 16 * 1024 * 1024,
            "mtp_drafter_step_bytes": 0,
            "algorithmic_min_step_bytes": active_w + 16 * 1024 * 1024,
            "num_experts": 16 if "zaya" in name_l else 1,
            "top_k": 2 if "zaya" in name_l else 1,
            "num_layers": 32,
            "unique_kv_layers": 32,
        }

    cfg_path = model_path / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    tcfg = cfg.get("text_config") or cfg

    num_experts = int(
        tcfg.get("num_local_experts")
        or tcfg.get("num_experts")
        or tcfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or 1
    )
    top_k = int(
        tcfg.get("num_experts_per_tok")
        or tcfg.get("top_k_experts")
        or tcfg.get("moe_k")
        or cfg.get("num_experts_per_tok")
        or (1 if num_experts <= 1 else 2)
    )
    num_layers = int(tcfg.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 32)
    num_kv_shared = int(tcfg.get("num_kv_shared_layers") or 0)
    unique_kv_layers = max(1, num_layers - num_kv_shared)
    num_kv_heads = int(tcfg.get("num_key_value_heads") or tcfg.get("num_attention_heads") or 8)
    head_dim = int(
        tcfg.get("head_dim")
        or (int(tcfg.get("hidden_size", 2048)) // max(1, int(tcfg.get("num_attention_heads", 16))))
    )
    swa = tcfg.get("sliding_window")
    layer_types = tcfg.get("layer_types") or []

    kv_bytes = 0
    if layer_types and isinstance(layer_types, list):
        counted = 0
        for lt in layer_types[:unique_kv_layers]:
            lt_s = str(lt).lower()
            if "sliding" in lt_s and swa:
                kv_bytes += min(seq_len, int(swa)) * num_kv_heads * head_dim * 4
                counted += 1
            elif "attention" in lt_s or "full" in lt_s:
                kv_bytes += seq_len * num_kv_heads * head_dim * 4
                counted += 1
            else:
                kv_bytes += 262144
                counted += 1
        if counted == 0:
            kv_bytes = unique_kv_layers * seq_len * num_kv_heads * head_dim * 4
    else:
        eff_seq = min(seq_len, int(swa)) if swa else seq_len
        kv_bytes = unique_kv_layers * eff_seq * num_kv_heads * head_dim * 4

    tensors = read_safetensors_headers(model_path)
    total_bytes = 0
    vision_audio_bytes = 0
    ple_total_bytes = 0
    ple_active_rows_bytes = 0
    embed_bytes = 0
    lm_head_bytes = 0
    moe_expert_total_bytes = 0
    dense_backbone_bytes = 0
    in_ckpt_mtp_bytes = 0

    for k, (_dt, shape, nb) in tensors.items():
        total_bytes += nb
        kl = k.lower()
        if any(kl.startswith(p) for p in ("vision_tower.", "audio_tower.", "embed_vision.", "embed_audio.", "multi_modal_projector.")):
            vision_audio_bytes += nb
            continue
        if kl.startswith("mtp.") or ".mtp." in kl:
            in_ckpt_mtp_bytes += nb
            continue
        if "embed_tokens_per_layer." in kl or ".ple.ple_embedding." in kl or ".ple_embedding." in kl:
            ple_total_bytes += nb
            if shape and shape[0] >= 1024:
                row_bytes = max(64, nb // shape[0])
                ple_active_rows_bytes += row_bytes * verify_batch_len
            continue
        if kl.endswith("embed_tokens.weight") or kl.endswith("embed_tokens.scales") or kl.endswith("embed_tokens.biases"):
            embed_bytes += nb
            continue
        if "lm_head." in kl:
            lm_head_bytes += nb
            continue
        is_routed_expert = (
            num_experts > 1
            and (
                ".switch_mlp." in kl
                or ".experts." in kl
                or (shape and shape[0] == num_experts and len(shape) >= 3)
            )
            and "shared_expert" not in kl
        )
        if is_routed_expert:
            moe_expert_total_bytes += nb
        else:
            dense_backbone_bytes += nb

    head_active_bytes = lm_head_bytes if lm_head_bytes > 0 else embed_bytes

    if num_experts > 1 and moe_expert_total_bytes > 0:
        miss_prob = max(0.0, float(num_experts - min(num_experts, top_k)) / float(num_experts))
        unique_frac = 1.0 - (miss_prob ** max(1, verify_batch_len))
        moe_active_bytes = int(moe_expert_total_bytes * unique_frac)
    else:
        moe_active_bytes = moe_expert_total_bytes

    mtp_step_bytes = int(mtp_gguf_bytes) if (mtp_gguf_bytes > 0 and mtp_steps > 0) else 0
    alg_min_step = (
        dense_backbone_bytes
        + moe_active_bytes
        + head_active_bytes
        + ple_active_rows_bytes
        + kv_bytes
        + mtp_step_bytes
    )

    return {
        "format": "mlx_safetensors",
        "total_checkpoint_bytes": total_bytes,
        "vision_audio_skipped_bytes": vision_audio_bytes,
        "ple_total_bytes": ple_total_bytes,
        "ple_active_step_bytes": ple_active_rows_bytes,
        "embed_head_active_bytes": head_active_bytes,
        "dense_backbone_bytes": dense_backbone_bytes,
        "moe_expert_total_bytes": moe_expert_total_bytes,
        "moe_expert_active_bytes": moe_active_bytes,
        "in_checkpoint_mtp_bytes": in_ckpt_mtp_bytes,
        "kv_cache_step_bytes": kv_bytes,
        "mtp_drafter_step_bytes": mtp_step_bytes,
        "algorithmic_min_step_bytes": alg_min_step,
        "num_experts": num_experts,
        "top_k": top_k,
        "num_layers": num_layers,
        "unique_kv_layers": unique_kv_layers,
    }


def _audit_worker_in_process(
    model_id: str,
    ceilings: dict[str, Any],
    prompt_tokens: int,
    gen_tokens: int,
) -> dict[str, Any]:
    """Execute inside an isolated child process so Peak RSS & Metal caches are 100% clean."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from compiler.mlx_tracer import SiliconUniversalCompiler

    entry = next((m for m in ALL_CATALOG if m["id"] == model_id), None)
    if entry is None:
        return {"model_id": model_id, "status": "UNKNOWN_MODEL"}

    assets = resolve_local_assets(entry)
    mlx_dir = assets.get("mlx")
    gguf_file = _pick_gguf_file(assets.get("gguf")) if mlx_dir is None else None
    if mlx_dir is None and gguf_file is None:
        return {"model_id": model_id, "status": "SKIPPED_NOT_STAGED"}

    comp = SiliconUniversalCompiler()
    t_load0 = time.perf_counter()
    if mlx_dir is not None:
        model_path = mlx_dir
        ir = comp.compile_mlx_dir(str(mlx_dir))
        model, tokenizer, load_meta = comp.load_checkpoint_text_only(str(mlx_dir))
        bind_stats = comp.compile_and_bind(model, ir)
    else:
        assert gguf_file is not None
        model_path = gguf_file
        model, tokenizer, ir, bind_stats = comp.load_and_bind_gguf(str(gguf_file))
        load_meta = {"backend": "gguf_native"}
    cold_load_ms = (time.perf_counter() - t_load0) * 1000.0

    raw_eos = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(raw_eos, (list, tuple, set)):
        eos_ids = {int(x) for x in raw_eos if x is not None}
    elif raw_eos is not None:
        eos_ids = {int(raw_eos)}
    else:
        eos_ids = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    def _enc(plen: int, use_chat: bool = True) -> list[int]:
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

    # Warmup (256 tokens so chunked prefill + sorted M>=64 gather_qmm + multi-k MTP/DFlash2 shaders are warm)
    warm_ids = _enc(256, use_chat=True)[:256]
    _ = comp.generate_greedy(model, warm_ids, max_new_tokens=16, eos_token_ids=eos_ids)
    mx.synchronize()

    p_ids = _enc(prompt_tokens, use_chat=True)

    # ── Phase A: Isolated Prefill Window (`pp512`) ──
    cache_pp = model.make_cache() if hasattr(model, "make_cache") else make_prompt_cache(model)
    x_pp = mx.array([p_ids], dtype=mx.int32)
    mx.eval(x_pp)
    with IOReportMonitor() as mon_pp:
        mon_pp.begin()
        t_pp0 = time.perf_counter()
        logits_pp = model(x_pp, cache=cache_pp)
        mx.eval(logits_pp)
        dt_pp = max(1e-6, time.perf_counter() - t_pp0)
        tel_pp = mon_pp.end(len(p_ids))
    pp_iso_tok_s = len(p_ids) / dt_pp
    del cache_pp, logits_pp
    mx.synchronize()

    # ── Phase B: End-to-End `generate_greedy` (`pp512 + tg128`) ──
    with IOReportMonitor() as mon_e2e:
        mon_e2e.begin()
        res_e2e = comp.generate_greedy(model, p_ids, max_new_tokens=gen_tokens, eos_token_ids=eos_ids)
        tel_e2e = mon_e2e.end(int(res_e2e["generated_tokens"]))
    if int(res_e2e["generated_tokens"]) < 16:
        p_ids_raw = _enc(prompt_tokens, use_chat=False)
        with IOReportMonitor() as mon_e2e2:
            mon_e2e2.begin()
            res_e2e = comp.generate_greedy(model, p_ids_raw, max_new_tokens=gen_tokens, eos_token_ids=set())
            tel_e2e = mon_e2e2.end(int(res_e2e["generated_tokens"]))

    # ── Phase C: Pure Decode-Dominated Telemetry Window (`short_pp32 + tg128`) ──
    short_p = p_ids[:32]
    tg_tokens_target = max(128, gen_tokens)
    with IOReportMonitor() as mon_tg:
        mon_tg.begin()
        res_tg = comp.generate_greedy(model, short_p, max_new_tokens=tg_tokens_target, eos_token_ids=set())
        actual_tg_toks = max(1, int(res_tg["generated_tokens"]))
        tel_tg = mon_tg.end(actual_tg_toks)

    # ── Phase D: Sub-Layer Micro-Waterfall ──
    mtp_drafter = getattr(model, "_silicon_mtp_drafter", None)
    mtp_k = (4 if int(getattr(mtp_drafter, "d_model", 256)) <= 256 else 3) if mtp_drafter is not None else 0
    verify_L = (mtp_k + 1) if mtp_k > 0 else 1
    waterfall_ms: dict[str, Any] = {
        "mtp_active": bool(mtp_drafter is not None and mtp_k > 0),
        "mtp_k": mtp_k,
        "mtp_shortlist_active": bool(getattr(mtp_drafter, "use_shortlist", False)) if mtp_drafter is not None else False,
        "mean_accept_len": float(res_e2e.get("mean_accept_len", 1.0)),
    }
    try:
        cache_wf = model.make_cache() if hasattr(model, "make_cache") else make_prompt_cache(model)
        _ = model(mx.array([p_ids[:64]], dtype=mx.int32), cache=cache_wf)
        mx.eval(_)
        x_step = mx.array([[100] * verify_L], dtype=mx.int32)
        mx.eval(x_step)
        n_rep = 8

        if mtp_drafter is not None and getattr(model, "_silicon_last_h_norm", None) is not None:
            t0 = time.perf_counter()
            for _ in range(n_rep):
                lg = model(x_step, cache=cache_wf)
                hb = model._silicon_last_h_norm
                mx.eval(lg, hb)
                for c in cache_wf:
                    if c is not None and hasattr(c, "trim"):
                        c.trim(verify_L)
            target_fwd_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

            h_last = hb[:, -1:, :]
            tok_1 = mx.array([[100]], dtype=mx.int32)
            mx.eval(h_last, tok_1)
            t0 = time.perf_counter()
            for _ in range(n_rep):
                v_seq = mtp_drafter.build_verify_input_gpu(tok_1, h_last, cache_wf, num_draft=mtp_k)
                mx.eval(v_seq)
            drafter_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

            mean_acc = max(1.0, float(res_e2e.get("mean_accept_len", 1.0)))
            wall_step_ms = (mean_acc * 1000.0) / max(1e-3, float(res_e2e["decode_tok_s"]))
            gpu_sum_ms = target_fwd_ms + drafter_ms
            waterfall_ms.update({
                "verify_batch_L": verify_L,
                "target_verify_ms": round(target_fwd_ms, 3),
                "mtp_drafter_ms": round(drafter_ms, 3),
                "gpu_kernels_sum_ms": round(gpu_sum_ms, 3),
                "wall_step_ms": round(wall_step_ms, 3),
                "host_loop_bubble_ms": round(max(0.0, wall_step_ms - gpu_sum_ms), 3),
            })
        else:
            can_trim = all((c is None or hasattr(c, "trim")) for c in cache_wf)
            t0 = time.perf_counter()
            for _ in range(n_rep):
                lg = model(x_step, cache=cache_wf)
                mx.eval(lg)
                if can_trim:
                    for c in cache_wf:
                        if c is not None and hasattr(c, "trim"):
                            c.trim(1)
            fwd_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
            wall_tok_ms = 1000.0 / max(1e-3, float(res_e2e["decode_tok_s"]))
            waterfall_ms.update({
                "verify_batch_L": 1,
                "full_forward_step_ms": round(fwd_ms, 3),
                "wall_per_tok_ms": round(wall_tok_ms, 3),
                "host_loop_bubble_ms": round(max(0.0, wall_tok_ms - fwd_ms), 3),
            })
    except Exception as exc:
        waterfall_ms["waterfall_error"] = str(exc)

    mtp_gguf_bytes = 0
    if mtp_drafter is not None and getattr(mtp_drafter, "gguf_path", None):
        gp = Path(mtp_drafter.gguf_path)
        if gp.exists():
            mtp_gguf_bytes = gp.stat().st_size

    alg = compute_algorithmic_model_bytes(
        model_path,
        seq_len=len(p_ids) + gen_tokens // 2,
        verify_batch_len=verify_L,
        mtp_gguf_bytes=mtp_gguf_bytes,
        mtp_steps=mtp_k,
    )
    alg_l1 = compute_algorithmic_model_bytes(
        model_path,
        seq_len=len(p_ids) + gen_tokens // 2,
        verify_batch_len=1,
    )

    theo_bw = float(ceilings.get("theoretical_dram_gbps", 614.0))
    emp_bw = float(ceilings.get("empirical_dcs_dram_gbps", 506.0))
    idle_dcs = float(ceilings.get("idle_dcs_dram_gbps", 0.0))
    idle_afr = float(ceilings.get("idle_afr_dram_gbps", 0.0))

    l1_roofline_tok_s = (theo_bw * 1e9) / max(1, alg_l1["algorithmic_min_step_bytes"])
    decode_tok_s = float(res_e2e["decode_tok_s"])
    prefill_tok_s = float(res_e2e["prefill_tok_s"])

    raw_dcs_tg = float(tel_tg.get("dram_total_gbps", 0.0))
    net_dcs_tg = max(0.0, raw_dcs_tg - idle_dcs)
    raw_afr_tg = float(tel_tg.get("afr_total_gbps", 0.0))
    net_afr_tg = max(0.0, raw_afr_tg - idle_afr)

    tg_elapsed = float(tel_tg.get("telemetry_elapsed_sec", 1.0))
    phys_dcs_bytes_per_tok = (net_dcs_tg * 1e9 * tg_elapsed) / max(1, actual_tg_toks)
    rho_mem_vs_l1 = phys_dcs_bytes_per_tok / max(1, alg_l1["algorithmic_min_step_bytes"])

    return {
        "model_id": model_id,
        "status": "OK",
        "model_path": str(model_path),
        "cold_load_ms": round(cold_load_ms, 1),
        "bind_stats": bind_stats,
        "load_meta": load_meta,
        "prefill_tok_s": round(prefill_tok_s, 1),
        "prefill_isolated_tok_s": round(pp_iso_tok_s, 1),
        "decode_tok_s": round(decode_tok_s, 1),
        "tg_audit_tok_s": round(float(res_tg["decode_tok_s"]), 1),
        "non_spec_L1_theo_ceiling_tok_s": round(l1_roofline_tok_s, 1),
        "pct_of_L1_theo_ceiling": round(decode_tok_s / max(1e-6, l1_roofline_tok_s) * 100.0, 1),
        "algorithmic_bytes": alg,
        "waterfall_ms": waterfall_ms,
        "prefill_duty": {
            "gpu_active_pct": tel_pp.get("gpu_active_residency_pct", 0.0),
            "gpu_fender_pct": tel_pp.get("gpu_fender_active_pct", 0.0),
            "gpu_avg_mhz": tel_pp.get("gpu_avg_freq_mhz", 0.0),
            "gpu_watts": tel_pp.get("gpu_watts", 0.0),
            "dram_dcs_total_gbps": tel_pp.get("dram_total_gbps", 0.0),
            "dram_dcs_peak_bin_gbps": tel_pp.get("dram_peak_bin_gbps", 0.0),
            "dram_pct_of_614gbps": round(float(tel_pp.get("dram_total_gbps", 0.0)) / theo_bw * 100.0, 1),
            "ane_watts": tel_pp.get("ane_watts", 0.0),
            "ane_interrupts": tel_pp.get("ane_interrupts_delta", 0),
            "cpu_watts": tel_pp.get("cpu_watts", 0.0),
            "cpu_cluster_active_pct": tel_pp.get("cpu_cluster_active_pct", {}),
            "gpu_spill_hits": tel_pp.get("gpu_spill_buffer_hits", 0),
            "gpu_lost_perf_reasons_pct": tel_pp.get("gpu_lost_perf_reasons_pct", {}),
        },
        "decode_duty": {
            "gpu_active_pct": tel_tg.get("gpu_active_residency_pct", 0.0),
            "gpu_fender_pct": tel_tg.get("gpu_fender_active_pct", 0.0),
            "gpu_avg_mhz": tel_tg.get("gpu_avg_freq_mhz", 0.0),
            "gpu_watts": tel_tg.get("gpu_watts", 0.0),
            "package_mj_per_tok": tel_e2e.get("package_mj_per_tok", 0.0),
            "dram_dcs_read_gbps": tel_tg.get("dram_read_gbps", 0.0),
            "dram_dcs_write_gbps": tel_tg.get("dram_write_gbps", 0.0),
            "dram_dcs_total_gbps": raw_dcs_tg,
            "dram_dcs_net_gbps": round(net_dcs_tg, 1),
            "dram_dcs_peak_bin_gbps": tel_tg.get("dram_peak_bin_gbps", 0.0),
            "dram_afr_total_gbps": raw_afr_tg,
            "dram_afr_net_gbps": round(net_afr_tg, 1),
            "dram_pct_of_614gbps": round(raw_dcs_tg / theo_bw * 100.0, 1),
            "dram_pct_of_emp_ceiling": round(raw_dcs_tg / max(1.0, emp_bw) * 100.0, 1),
            "phys_dcs_mib_per_tok": round(phys_dcs_bytes_per_tok / (1024 ** 2), 2),
            "alg_min_L1_mib_per_tok": round(alg_l1["algorithmic_min_step_bytes"] / (1024 ** 2), 2),
            "rho_mem_vs_L1": round(rho_mem_vs_l1, 3),
            "dram_bw_hist_pct": tel_tg.get("dram_bw_hist_pct", {}),
            "ane_watts": tel_tg.get("ane_watts", 0.0),
            "ane_interrupts": tel_tg.get("ane_interrupts_delta", 0),
            "ane_fabric_gbps": tel_tg.get("ane_fabric_gbps", 0.0),
            "cpu_watts": tel_tg.get("cpu_watts", 0.0),
            "cpu_ipc": tel_tg.get("cpu_ipc", 0.0),
            "cpu_instructions_per_tok": tel_tg.get("cpu_instructions_per_tok", 0.0),
            "cpu_cluster_active_pct": tel_tg.get("cpu_cluster_active_pct", {}),
            "peak_rss_mib": tel_e2e.get("peak_rss_mib", 0.0),
            "phys_footprint_peak_mib": tel_e2e.get("phys_footprint_peak_mib", 0.0),
            "gpu_spill_hits": tel_tg.get("gpu_spill_buffer_hits", 0),
            "gpu_lost_perf_reasons_pct": tel_tg.get("gpu_lost_perf_reasons_pct", {}),
        },
    }


def _select_python_for_model(model_id: str) -> str:
    entry = next((m for m in ALL_CATALOG if m["id"] == model_id), None)
    if entry is not None:
        assets = resolve_local_assets(entry)
        mlx_dir = assets.get("mlx")
        if mlx_dir is not None and (mlx_dir / "config.json").exists():
            try:
                cfg = json.loads((mlx_dir / "config.json").read_text())
                mt = str(cfg.get("model_type", "")).lower()
                if mt in ("qwen4_moe", "qwen4_exp", "minicpm5_moe", "glm5_next") and PY_EXO.exists():
                    return str(PY_EXO)
                if mt == "inkling2_loop" and PY_VLM.exists():
                    return str(PY_VLM)
            except Exception:
                pass
    return str(PY_LATEST) if PY_LATEST.exists() else sys.executable


def audit_single_model(
    model_id: str,
    ceilings: dict[str, Any],
    prompt_tokens: int = 512,
    gen_tokens: int = 128,
) -> dict[str, Any]:
    """Spawn an isolated Python subprocess per model so Peak RSS & Metal buffers are 100% clean."""
    py_bin = _select_python_for_model(model_id)
    cmd = [
        py_bin,
        str(Path(__file__).resolve()),
        "--worker-model",
        model_id,
        "--ceilings-json",
        json.dumps(ceilings),
        "--prompt-tokens",
        str(prompt_tokens),
        "--gen-tokens",
        str(gen_tokens),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    m = re.search(r"__AUDIT_JSON__(\{.*\})", proc.stdout)
    if proc.returncode != 0 or not m:
        err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-500:]
        return {"model_id": model_id, "status": "ERROR", "error": err.strip()}
    return json.loads(m.group(1))


def format_summary_table(report: dict[str, Any]) -> str:
    c = report["ceilings"]
    lines = [
        f"=== Hardware Roofline & 4-Subsystem Duty-Cycle Audit ({c['hardware']['chip']}) ===",
        f"Spec DRAM: {c['theoretical_dram_gbps']:.0f} GB/s | Empirical DCS DRAM: {c['empirical_dcs_dram_gbps']:.1f} GB/s "
        f"(Peak Bin {c['empirical_dcs_peak_bin_gbps']:.0f} GB/s, AFR {c['empirical_afr_dram_gbps']:.1f} GB/s) | "
        f"FP16 Matmul: {c['empirical_fp16_tflops']:.1f} TFLOPS",
        "-" * 136,
        f"{'Model':<22} {'PP tok/s':>9} {'TG tok/s':>9} {'L1 Ceil':>8} {'%L1Ceil':>8} "
        f"{'GPU%':>6} {'DCS GB/s':>9} {'PkBin':>6} {'%614':>6} {'rho_m':>6} {'RSS MiB':>8} {'mJ/tok':>7}",
        "-" * 136,
    ]
    for m in report.get("models", []):
        if m.get("status") != "OK":
            lines.append(f"{m['model_id']:<22} {m.get('status', 'SKIP')}: {m.get('error', '')[:80]}")
            continue
        dd = m["decode_duty"]
        lines.append(
            f"{m['model_id']:<22} "
            f"{m['prefill_tok_s']:>9.1f} "
            f"{m['decode_tok_s']:>9.1f} "
            f"{m['non_spec_L1_theo_ceiling_tok_s']:>8.1f} "
            f"{m['pct_of_L1_theo_ceiling']:>7.1f}% "
            f"{dd['gpu_active_pct']:>5.1f}% "
            f"{dd['dram_dcs_total_gbps']:>9.1f} "
            f"{dd['dram_dcs_peak_bin_gbps']:>6.0f} "
            f"{dd['dram_pct_of_614gbps']:>5.1f}% "
            f"{dd['rho_mem_vs_L1']:>6.2f} "
            f"{dd['peak_rss_mib']:>8.1f} "
            f"{dd['package_mj_per_tok']:>7.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Apple Silicon Physical Roofline & 4-Subsystem Duty-Cycle Auditor")
    ap.add_argument(
        "--models",
        default="gemma4-e2b,gemma4-26b-a4b,cellgemma-e4b,qwen4-35b-a3b,zaya15-8b-diffusion,nemotron-cascade-30b",
        help="Comma-separated model IDs from model_catalog.py",
    )
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--out", default=str(ROOT / "results" / "roofline_headroom_audit_m5_max.json"))
    ap.add_argument("--worker-model", default="")
    ap.add_argument("--ceilings-json", default="")
    args = ap.parse_args()

    if args.worker_model:
        ceilings = json.loads(args.ceilings_json)
        res = _audit_worker_in_process(args.worker_model, ceilings, args.prompt_tokens, args.gen_tokens)
        print("__AUDIT_JSON__" + json.dumps(res), flush=True)
        return

    ceilings = calibrate_empirical_ceilings()
    model_ids = [x.strip() for x in args.models.split(",") if x.strip()]
    results = []
    for mid in model_ids:
        print(f"[roofline-audit] Auditing {mid} ...", flush=True)
        res = audit_single_model(mid, ceilings, prompt_tokens=args.prompt_tokens, gen_tokens=args.gen_tokens)
        results.append(res)
        if res.get("status") == "OK":
            dd = res["decode_duty"]
            wf = res.get("waterfall_ms", {})
            print(
                f"  -> {mid}: PP={res['prefill_tok_s']:.1f} tok/s (GPU {res['prefill_duty']['gpu_active_pct']:.1f}%) | "
                f"TG={res['decode_tok_s']:.1f} tok/s ({res['pct_of_L1_theo_ceiling']:.1f}% of L=1 614GB/s ceiling) | "
                f"GPU={dd['gpu_active_pct']:.1f}% | DCS={dd['dram_dcs_total_gbps']:.1f} GB/s (peak {dd['dram_dcs_peak_bin_gbps']:.0f} GB/s) | "
                f"rho_mem={dd['rho_mem_vs_L1']:.2f} | RSS={dd['peak_rss_mib']:.1f} MiB | waterfall={wf}",
                flush=True,
            )
        else:
            print(f"  -> {mid}: {res.get('status')} {res.get('error', '')[:200]}", flush=True)

    payload = sanitize_value(
        {
            "generated_at_epoch": round(time.time(), 2),
            "ceilings": ceilings,
            "models": results,
        }
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print("\n" + format_summary_table(payload), flush=True)


if __name__ == "__main__":
    main()
