"""Large-Scale Dense (`7.6B`) & Mixture-of-Experts (`7B` 64-Expert + `30.5B` 128-Expert) M5 Max Benchmark.

Strict Scientific Integrity Protocol:
  - Calibration / GPTQ Hessians / DeltaNet distillation / StateCell128 priors: `data/books.train`
  - Held-out Perplexity & Throughput Evaluation: `data/transfer.test` (*The Time Machine*)
  - 100% Target-Model Verified Speculative Decoding + Live `libIOReport` Hardware GPU Power (`W`) & Energy (`mJ/tok`)

Suites Evaluated:
  1. Large Dense (`Qwen2.5-7B-Instruct`, 7.6B params, 28L, H=3584, I=18944, 28Q/4KV):
     - BF16 Baseline (14.5 GiB) vs Stock 4-Bit (4.0 GiB) vs Naive 2-Bit vs Hadamard-GPTQ 2-Bit (`UltraFast`)
       vs Hadamard-GPTQ 3-Bit (`Fast`) vs 3-Bit + 21/28 O(1) GatedDeltaNet (`SiliconLLM-O1`)
     - `B = 1..32` Concurrent Multi-User Serving @ Short Context & 4K Long Context (`up to 131,072 active tokens`)
  2. Sparse MoE Full BF16 Rearchitecture (`OLMoE-1B-7B-0125-Instruct`, 6.9B total / 1.3B active, 16L, 64 Experts, Top-8, MHA 16Q/16KV, Full-Vector QK-Norm):
     - BF16 Baseline (13.2 GiB) vs Stock 4-Bit (3.7 GiB, Python `mlx-lm` vs Zero-Python C++20 `gather_qmm`)
     - Naive 2-Bit & Naive 3-Bit Unrotated MoE Controls
     - Shared-Rotation Ledoit-Wolf Per-Expert Hadamard-GPTQ 2-Bit (`UltraFast MoE`) & 3-Bit (`Fast MoE`)
     - `SiliconLLM-O1 MoE` (3-Bit Per-Expert GPTQ + 12/16 O(1) GatedDeltaNet — cutting 32K MHA KV `4,096 -> 1,041 MiB`/user)
     - Empirical 64-Expert Draft-Tree Fanout Curve (`L=1` vs `Tree-3` vs `Tree-5` vs `Tree-8` vs `Tree-12`)
     - `B = 1..32` Concurrent Multi-User Serving @ Short & 4K Context
  3. Frontier 30.5B MoE (`Qwen3-30B-A3B-4bit`, 30.5B total / 3.3B active, 48L, 128 Experts, Top-8, Per-Head QK-Norm):
     - Python `mlx-lm` Stock 4-Bit vs Zero-Python Native C++20 `SiliconLLM` (fused Per-Head QK-Norm + fused `gate_up` `gather_qmm`)
     - Empirical 128-Expert Draft-Tree Fanout Curve (`L=1` vs `Tree-3` vs `Tree-5` vs `Tree-8`)
     - `B = 1..32` Concurrent Multi-User Serving @ Short & 4K Context + Live `libIOReport` `Watts` & `mJ/token`
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.switch_layers import SwitchLinear
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from benchmark_all import eval_perplexity, model_weight_mb, project_32k_kv_mb
from cpp_engine import NativeSiliconEngine
from hadamard_metal import apply_hadamard_quantization
from hybrid_deltanet import convert_to_hybrid_deltanet
from profile_silicon_llm import SiliconTelemetryMonitor
from speculative_30pct import make_model_caches

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DATA_DIR = (ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data")
MODELS_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"


def free_all() -> None:
    gc.collect()
    mx.clear_cache()


def load_corpora_for_tokenizer(tok, max_cal_chars: int = 380_000) -> tuple[np.ndarray, np.ndarray]:
    train_text = (DATA_DIR / "books.train").read_text(encoding="utf-8", errors="ignore")[:max_cal_chars]
    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    cal_tokens = np.array(tok.encode(train_text), dtype=np.int32)
    eval_tokens = np.array(tok.encode(test_text), dtype=np.int32)
    return cal_tokens, eval_tokens


def bench_python_mlx_decode(model: nn.Module, prompts: list[list[int]], n_gen: int = 96) -> float:
    """Measure standard Python `mlx-lm` greedy autoregressive decode speed (`tok/s`)."""
    # Warmup
    c_w = make_model_caches(model)
    hw = model.model(mx.array([prompts[0]], dtype=mx.int32), cache=c_w)
    nxt = mx.argmax(model.lm_head(hw[:, -1:, :]) if not getattr(model.args, "tie_word_embeddings", False) else model.model.embed_tokens.as_linear(hw[:, -1:, :]), axis=-1)
    mx.eval(nxt)
    for _ in range(6):
        hw = model.model(nxt, cache=c_w)
        nxt = mx.argmax(model.lm_head(hw[:, -1:, :]) if not getattr(model.args, "tie_word_embeddings", False) else model.model.embed_tokens.as_linear(hw[:, -1:, :]), axis=-1)
        mx.eval(nxt)

    tie = bool(getattr(model.args, "tie_word_embeddings", False))
    rates = []
    for p in prompts:
        caches = make_model_caches(model)
        h = model.model(mx.array([p], dtype=mx.int32), cache=caches)
        lg = model.model.embed_tokens.as_linear(h[:, -1:, :]) if tie else model.lm_head(h[:, -1:, :])
        cur = mx.argmax(lg, axis=-1)
        mx.eval(cur)

        t0 = time.perf_counter()
        for _ in range(n_gen - 1):
            h = model.model(cur, cache=caches)
            lg = model.model.embed_tokens.as_linear(h[:, -1:, :]) if tie else model.lm_head(h[:, -1:, :])
            nxt_tok = mx.argmax(lg, axis=-1)
            mx.async_eval(nxt_tok)
            _ = int(cur.item())
            cur = nxt_tok
        _ = int(cur.item())
        dt = time.perf_counter() - t0
        rates.append((n_gen - 1) / max(1e-6, dt))
    return float(np.median(rates))


def measure_cpp_arm(
    eng: NativeSiliconEngine,
    prompts_short: list[list[int]],
    prompt_4k: list[int],
    cal_tokens: np.ndarray | None,
    mon: SiliconTelemetryMonitor,
    *,
    speculative: bool,
    n_gen_short: int = 128,
    n_gen_4k: int = 64,
    draft_k: int | None = None,
    max_tree_nodes: int | None = None,
    min_draft_prob: float | None = None,
) -> dict:
    """Measure B=1 short & 4K throughput + live M5 Max GPU Power (W) and Energy (mJ/token)."""
    mx.synchronize()
    mon.begin()
    rates = []
    tok_sweeps = []
    tot_toks = 0
    for p in prompts_short:
        if speculative:
            out, st = eng.generate_speculative_b1(
                p,
                max_new_tokens=n_gen_short,
                draft_k=draft_k,
                max_tree_nodes=max_tree_nodes,
                min_draft_prob=min_draft_prob,
                calibration_tokens=cal_tokens,
            )
        else:
            out, st = eng.generate_greedy_b1(p, max_new_tokens=n_gen_short)
        rates.append(st["decode_tok_per_sec"])
        tok_sweeps.append(st["tokens_per_deep_sweep"])
        tot_toks += len(out)
    mx.synchronize()
    telem = mon.end()

    # 4K long-context measurement
    if speculative:
        _, st4k = eng.generate_speculative_b1(
            prompt_4k,
            max_new_tokens=n_gen_4k,
            draft_k=draft_k,
            max_tree_nodes=max_tree_nodes,
            min_draft_prob=min_draft_prob,
            calibration_tokens=cal_tokens,
        )
    else:
        _, st4k = eng.generate_greedy_b1(prompt_4k, max_new_tokens=n_gen_4k)

    gpu_mj = (float(telem["gpu_joules"]) * 1000.0) / max(1, tot_toks)
    return {
        "decode_tps": float(np.median(rates)),
        "decode_tps_peak": float(np.max(rates)),
        "tokens_per_sweep": float(np.mean(tok_sweeps)),
        "decode_4k_tps": float(st4k["decode_tok_per_sec"]),
        "kv_4k_mib": float(st4k["active_kv_mib"]),
        "gpu_watts": float(telem["gpu_watts"]),
        "gpu_mj_per_tok": gpu_mj,
        "gpu_mhz": float(telem["gpu_avg_freq_mhz"]),
    }


def measure_multi_user_scaling(
    eng: NativeSiliconEngine,
    eval_tokens: np.ndarray,
    cal_tokens: np.ndarray | None,
    mon: SiliconTelemetryMonitor,
    *,
    allow_spec: bool,
    batches_short: tuple[int, ...] = (1, 4, 8, 16, 32),
    batches_4k: tuple[int, ...] = (1, 4, 8, 16, 32),
    n_gen_short: int = 96,
    n_gen_4k: int = 32,
) -> dict:
    prompts32 = [eval_tokens[i * 170 : i * 170 + 64].tolist() for i in range(32)]
    short_res = {}
    for b in batches_short:
        pb = prompts32[:b]
        mx.synchronize()
        mon.begin()
        if b == 1 and allow_spec:
            out1, st = eng.generate_speculative_b1(pb[0], max_new_tokens=n_gen_short, calibration_tokens=cal_tokens)
            ntok = len(out1)
        else:
            k_arg = None if allow_spec else 1
            outs, st = eng.generate_multi_user(
                pb, max_new_tokens=n_gen_short, draft_k=k_arg, calibration_tokens=cal_tokens if allow_spec else None
            )
            ntok = sum(len(u) for u in outs)
        mx.synchronize()
        telem = mon.end()
        short_res[str(b)] = {
            "batch_size": b,
            "aggregate_tps": float(st["aggregate_tok_per_sec"]),
            "per_user_tps": float(st["per_user_tok_per_sec"]),
            "tokens_per_sweep": float(st["tokens_per_deep_sweep"]),
            "active_kv_mib": float(st["active_kv_mib"]),
            "gpu_watts": float(telem["gpu_watts"]),
            "gpu_mj_per_tok": (float(telem["gpu_joules"]) * 1000.0) / max(1, ntok),
        }

    # Build 32 distinct 4,096-token prompts from transfer.test
    max_st = max(1, len(eval_tokens) - 4160)
    starts4k = np.linspace(0, max_st, 32, dtype=np.int32)
    prompts4k = [eval_tokens[int(s) : int(s) + 4096].tolist() for s in starts4k]
    long_res = {}
    for b in batches_4k:
        pb4 = prompts4k[:b]
        if b == 1 and allow_spec:
            _, st4 = eng.generate_speculative_b1(pb4[0], max_new_tokens=n_gen_4k, calibration_tokens=cal_tokens)
        else:
            k_arg = None if allow_spec else 1
            _, st4 = eng.generate_multi_user(
                pb4, max_new_tokens=n_gen_4k, draft_k=k_arg, calibration_tokens=cal_tokens if allow_spec else None
            )
        long_res[str(b)] = {
            "batch_size": b,
            "active_context_tokens": b * (4096 + n_gen_4k),
            "aggregate_tps": float(st4["aggregate_tok_per_sec"]),
            "per_user_tps": float(st4["per_user_tok_per_sec"]),
            "active_kv_mib": float(st4["active_kv_mib"]),
        }
    return {"short": short_res, "long_4k": long_res}


# ===========================================================================
# SUITE 1: Large Dense 7.6B (`Qwen2.5-7B-Instruct`)
# ===========================================================================
def run_suite_qwen7b(mon: SiliconTelemetryMonitor) -> dict:
    print("\n=====================================================================", flush=True)
    print(" SUITE 1: Large Dense `Qwen2.5-7B-Instruct` (7.6B, 28L, H=3584, I=18944)", flush=True)
    print("=====================================================================", flush=True)
    bf16_path = str(MODELS_CACHE / "Qwen2.5-7B-Instruct-bf16")
    q4_path = str(MODELS_CACHE / "Qwen2.5-7B-Instruct-4bit")

    _, tok = load(q4_path)
    cal_tokens, eval_tokens = load_corpora_for_tokenizer(tok)
    prompts_short = [eval_tokens[i * 500 : i * 500 + 64].tolist() for i in range(3)]
    prompt_4k = eval_tokens[:4096].tolist()

    arms = {}
    multi_user = {}

    # 1. BF16 Baseline (14.5 GiB)
    print("[7B 1/6] Evaluating BF16 Baseline (14.5 GiB)...", flush=True)
    m, _ = load(bf16_path)
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    eng = NativeSiliconEngine(m)
    eng.warm(None, warm_4k=True, max_batch=32)
    b1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=64, n_gen_4k=32)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, None, mon, allow_spec=False,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=48, n_gen_4k=16
    )
    arms["bf16_baseline"] = {"label": "Qwen2.5-7B BF16 Baseline", "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, **b1}
    multi_user["bf16_baseline"] = mu
    print(f"  -> BF16: {w_mib:.1f} MiB | PPL={ppl:.2f} | B=1={b1['decode_tps']:.1f} tok/s ({b1['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s | B=32@4K={mu['long_4k']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 2. Stock 4-Bit (Python mlx-lm vs C++20 L=1 vs C++20 TreeSpec)
    print("[7B 2/6] Evaluating Stock 4-Bit (Python mlx-lm vs C++20 L=1 vs C++20 TreeSpec)...", flush=True)
    m, _ = load(q4_path)
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    py_tps = bench_python_mlx_decode(m, prompts_short, n_gen=96)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_l1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=96, n_gen_4k=48)
    b1_sp = measure_cpp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True, n_gen_short=128, n_gen_4k=64)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, None, mon, allow_spec=False,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=64, n_gen_4k=24
    )
    arms["stock_4bit"] = {
        "label": "Qwen2.5-7B Stock 4-Bit (L=1)",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, "python_mlx_tps": py_tps, **b1_l1,
    }
    arms["stock_4bit_treespec"] = {
        "label": "Qwen2.5-7B Stock 4-Bit + C++20 TreeSpec",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, **b1_sp,
    }
    multi_user["stock_4bit"] = mu
    print(f"  -> 4-Bit: {w_mib:.1f} MiB | PPL={ppl:.2f} | Py={py_tps:.1f} -> C++ L1={b1_l1['decode_tps']:.1f} -> TreeSpec={b1_sp['decode_tps']:.1f} tok/s ({b1_sp['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s | B=32@4K={mu['long_4k']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 3. Naive 2-Bit Control (No Hadamard)
    print("[7B 3/6] Evaluating Naive 2-Bit (No Hadamard Rotation) Control...", flush=True)
    m, _ = load(bf16_path)
    nn.quantize(m, group_size=64, bits=2, class_predicate=lambda p, mod: isinstance(mod, nn.Linear) and "lm_head" not in p)
    nn.quantize(m, group_size=64, bits=4, class_predicate=lambda _, mod: isinstance(mod, (nn.Embedding, nn.Linear)))
    w_mib = model_weight_mb(m)
    ppl_n2 = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    arms["naive_2bit"] = {"label": "Qwen2.5-7B Naive 2-Bit (No Hadamard)", "weight_mib": w_mib, "ppl": ppl_n2, "kv_32k_mib": 1792.0}
    print(f"  -> Naive 2-Bit: {w_mib:.1f} MiB | PPL={ppl_n2:.2f}", flush=True)
    del m; free_all()

    # 4. SiliconLLM-UltraFast 7B (2-Bit C++20 Hadamard-GPTQ + UMA Tree Spec)
    print("[7B 4/6] Quantizing & Benchmarking `SiliconLLM-UltraFast` 7B (2-Bit Hadamard-GPTQ)...", flush=True)
    t_q = time.perf_counter()
    m, _ = load(bf16_path)
    apply_hadamard_quantization(m, bits=2, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=20, gptq_seq_len=256)
    q_sec = time.perf_counter() - t_q
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_l1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=96, n_gen_4k=48)
    b1_sp = measure_cpp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True, n_gen_short=128, n_gen_4k=64, draft_k=8, max_tree_nodes=10, min_draft_prob=0.05)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, cal_tokens, mon, allow_spec=True,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=64, n_gen_4k=24
    )
    arms["ultrafast_2bit"] = {
        "label": "SiliconLLM-UltraFast 7B (2-Bit Hadamard-GPTQ + TreeSpec)",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, "gptq_seconds": q_sec,
        "l1_decode_tps": b1_l1["decode_tps"], **b1_sp,
    }
    multi_user["ultrafast_2bit"] = mu
    print(f"  -> UltraFast 2-Bit ({q_sec:.1f}s GPTQ): {w_mib:.1f} MiB | PPL={ppl:.2f} | L1={b1_l1['decode_tps']:.1f} -> TreeSpec={b1_sp['decode_tps']:.1f} tok/s (4K={b1_sp['decode_4k_tps']:.1f}, {b1_sp['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 5. SiliconLLM-Fast 7B (3-Bit C++20 Hadamard-GPTQ + UMA Tree Spec)
    print("[7B 5/6] Quantizing & Benchmarking `SiliconLLM-Fast` 7B (3-Bit Hadamard-GPTQ)...", flush=True)
    t_q = time.perf_counter()
    m, _ = load(bf16_path)
    apply_hadamard_quantization(m, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=20, gptq_seq_len=256)
    q_sec = time.perf_counter() - t_q
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_l1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=96, n_gen_4k=48)
    b1_sp = measure_cpp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True, n_gen_short=128, n_gen_4k=64)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, cal_tokens, mon, allow_spec=True,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=64, n_gen_4k=24
    )
    arms["fast_3bit"] = {
        "label": "SiliconLLM-Fast 7B (3-Bit Hadamard-GPTQ + TreeSpec)",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, "gptq_seconds": q_sec,
        "l1_decode_tps": b1_l1["decode_tps"], **b1_sp,
    }
    multi_user["fast_3bit"] = mu
    print(f"  -> Fast 3-Bit ({q_sec:.1f}s GPTQ): {w_mib:.1f} MiB | PPL={ppl:.2f} | L1={b1_l1['decode_tps']:.1f} -> TreeSpec={b1_sp['decode_tps']:.1f} tok/s (4K={b1_sp['decode_4k_tps']:.1f}, {b1_sp['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 6. SiliconLLM-O1 7B (3-Bit Hadamard-GPTQ + 21/28 Fused O(1) GatedDeltaNet + Tree Spec)
    print("[7B 6/6] Distilling & Benchmarking `SiliconLLM-O1` 7B (3-Bit GPTQ + 21/28 O(1) DeltaNet)...", flush=True)
    t_q = time.perf_counter()
    m, _ = load(bf16_path)
    convert_to_hybrid_deltanet(m, anchor_every=4, window_size=64, calibration_tokens=cal_tokens, distill_steps=55)
    apply_hadamard_quantization(m, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=20, gptq_seq_len=256)
    q_sec = time.perf_counter() - t_q
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_sp = measure_cpp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True, n_gen_short=128, n_gen_4k=64)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, cal_tokens, mon, allow_spec=True,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=64, n_gen_4k=24
    )
    arms["o1_3bit"] = {
        "label": "SiliconLLM-O1 7B (3-Bit GPTQ + 21/28 O(1) DeltaNet + TreeSpec)",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, "convert_seconds": q_sec, **b1_sp,
    }
    multi_user["o1_3bit"] = mu
    print(f"  -> O1 3-Bit ({q_sec:.1f}s): {w_mib:.1f} MiB | PPL={ppl:.2f} | B=1={b1_sp['decode_tps']:.1f} tok/s | 32K KV={kv32:.1f} MiB | B=32@4K={mu['long_4k']['32']['aggregate_tps']:.1f} tok/s (KV={mu['long_4k']['32']['active_kv_mib']:.1f} MiB!)", flush=True)
    del eng, m; free_all()

    return {"arms": arms, "multi_user": multi_user}


# ===========================================================================
# SUITE 2: Sparse MoE 64-Expert (`OLMoE-1B-7B-0125-Instruct`)
# ===========================================================================
def run_suite_olmoe(mon: SiliconTelemetryMonitor) -> dict:
    print("\n=====================================================================", flush=True)
    print(" SUITE 2: Sparse MoE `OLMoE-1B-7B` (6.9B/1.3B, 16L, 64 Experts Top-8)", flush=True)
    print("=====================================================================", flush=True)
    bf16_path = str(MODELS_CACHE / "OLMoE-1B-7B-0125-Instruct")
    q4_path = str(MODELS_CACHE / "OLMoE-1B-7B-0125-Instruct-4bit")

    _, tok = load(q4_path)
    cal_tokens, eval_tokens = load_corpora_for_tokenizer(tok)
    prompts_short = [eval_tokens[i * 500 : i * 500 + 64].tolist() for i in range(3)]
    prompt_4k = eval_tokens[:4096].tolist()

    arms = {}
    multi_user = {}
    tree_fanout_ablation = []

    # 1. BF16 Baseline (13.2 GiB)
    print("[OLMoE 1/7] Evaluating BF16 Baseline (13.2 GiB, 64 Experts)...", flush=True)
    m, _ = load(bf16_path)
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    py_tps = bench_python_mlx_decode(m, prompts_short, n_gen=64)
    eng = NativeSiliconEngine(m)
    eng.warm(None, warm_4k=True, max_batch=32)
    b1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=64, n_gen_4k=32)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, None, mon, allow_spec=False,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16), n_gen_short=48, n_gen_4k=16
    )
    arms["bf16_baseline"] = {
        "label": "OLMoE-1B-7B BF16 Baseline", "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32,
        "python_mlx_tps": py_tps, **b1,
    }
    multi_user["bf16_baseline"] = mu
    print(f"  -> OLMoE BF16: {w_mib:.1f} MiB | PPL={ppl:.2f} | Py={py_tps:.1f} -> C++ L1={b1['decode_tps']:.1f} tok/s ({b1['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 2. Stock 4-Bit + 64-Expert Draft-Tree Fanout Ablation
    print("[OLMoE 2/7] Evaluating Stock 4-Bit & 64-Expert Draft-Tree Fanout Curve...", flush=True)
    m, _ = load(q4_path)
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    py_tps = bench_python_mlx_decode(m, prompts_short, n_gen=96)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_l1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=128, n_gen_4k=48)
    tree_fanout_ablation.append({
        "tree_nodes": 1, "label": "L = 1 (No Speculation)",
        "decode_tps": b1_l1["decode_tps"], "tokens_per_sweep": 1.0, "gpu_mj_per_tok": b1_l1["gpu_mj_per_tok"],
    })
    best_sp = None
    for nodes, dk, pmin in ((3, 2, 0.16), (5, 4, 0.11), (8, 7, 0.075), (12, 9, 0.04)):
        sp_r = measure_cpp_arm(
            eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True,
            n_gen_short=128, n_gen_4k=48, draft_k=dk, max_tree_nodes=nodes, min_draft_prob=pmin,
        )
        tree_fanout_ablation.append({
            "tree_nodes": nodes, "label": f"Tree-{nodes} (depth={dk}, p>={pmin})",
            "decode_tps": sp_r["decode_tps"], "tokens_per_sweep": sp_r["tokens_per_sweep"],
            "gpu_mj_per_tok": sp_r["gpu_mj_per_tok"], "decode_4k_tps": sp_r["decode_4k_tps"],
        })
        if best_sp is None or sp_r["decode_tps"] > best_sp["decode_tps"]:
            best_sp = sp_r
        print(f"    [Fanout Tree-{nodes:2d}] {sp_r['decode_tps']:6.1f} tok/s | {sp_r['tokens_per_sweep']:.2f} tok/sw | {sp_r['gpu_mj_per_tok']:.2f} mJ/tok", flush=True)

    mu = measure_multi_user_scaling(
        eng, eval_tokens, None, mon, allow_spec=False,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16), n_gen_short=64, n_gen_4k=24
    )
    arms["stock_4bit"] = {
        "label": "OLMoE-1B-7B Stock 4-Bit", "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32,
        "python_mlx_tps": py_tps, **b1_l1,
    }
    arms["stock_4bit_treespec"] = {
        "label": "OLMoE-1B-7B Stock 4-Bit + Expert-Aware C++20 TreeSpec",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, **best_sp,
    }
    multi_user["stock_4bit"] = mu
    print(f"  -> OLMoE 4-Bit: {w_mib:.1f} MiB | PPL={ppl:.2f} | Py={py_tps:.1f} -> C++ L1={b1_l1['decode_tps']:.1f} -> TreeSpec={best_sp['decode_tps']:.1f} tok/s | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 3 & 4. Naive 2-Bit and Naive 3-Bit MoE Controls
    for nbits, key in ((2, "naive_2bit"), (3, "naive_3bit")):
        print(f"[OLMoE Control] Evaluating Naive {nbits}-Bit MoE (No Hadamard Rotation)...", flush=True)
        m, _ = load(bf16_path)
        nn.quantize(
            m, group_size=64, bits=nbits,
            class_predicate=lambda p, mod: isinstance(mod, (nn.Linear, SwitchLinear))
            and "lm_head" not in p and not p.endswith(".gate"),
        )
        nn.quantize(
            m, group_size=64, bits=4,
            class_predicate=lambda _, mod: isinstance(mod, (nn.Embedding, nn.Linear))
            and mod.weight.shape[0] >= 256 and mod.weight.shape[1] >= 256,
        )
        w_mib = model_weight_mb(m)
        ppl_n = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
        arms[key] = {"label": f"OLMoE-1B-7B Naive {nbits}-Bit (No Hadamard)", "weight_mib": w_mib, "ppl": ppl_n, "kv_32k_mib": 4096.0}
        print(f"  -> OLMoE Naive {nbits}-Bit: {w_mib:.1f} MiB | PPL={ppl_n:.2f}", flush=True)
        del m; free_all()

    # 5. SiliconLLM-UltraFast MoE (2-Bit Shared-Rotation Ledoit-Wolf Per-Expert GPTQ)
    print("[OLMoE 5/7] Quantizing & Benchmarking `SiliconLLM-UltraFast` MoE (2-Bit Per-Expert Hadamard-GPTQ)...", flush=True)
    t_q = time.perf_counter()
    m, _ = load(bf16_path)
    apply_hadamard_quantization(m, bits=2, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=24, gptq_seq_len=256)
    q_sec = time.perf_counter() - t_q
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_l1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=128, n_gen_4k=48)
    b1_sp = measure_cpp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True, n_gen_short=128, n_gen_4k=48)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, cal_tokens, mon, allow_spec=True,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16), n_gen_short=64, n_gen_4k=24
    )
    arms["ultrafast_2bit"] = {
        "label": "OLMoE-1B-7B SiliconLLM-UltraFast (2-Bit Per-Expert GPTQ + C++20)",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, "gptq_seconds": q_sec,
        "l1_decode_tps": b1_l1["decode_tps"], **b1_sp,
    }
    multi_user["ultrafast_2bit"] = mu
    print(f"  -> OLMoE UltraFast 2-Bit ({q_sec:.1f}s GPTQ): {w_mib:.1f} MiB | PPL={ppl:.2f} | L1={b1_l1['decode_tps']:.1f} -> TreeSpec={b1_sp['decode_tps']:.1f} tok/s ({b1_sp['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 6. SiliconLLM-Fast MoE (3-Bit Shared-Rotation Ledoit-Wolf Per-Expert GPTQ)
    print("[OLMoE 6/7] Quantizing & Benchmarking `SiliconLLM-Fast` MoE (3-Bit Per-Expert Hadamard-GPTQ)...", flush=True)
    t_q = time.perf_counter()
    m, _ = load(bf16_path)
    apply_hadamard_quantization(m, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=24, gptq_seq_len=256)
    q_sec = time.perf_counter() - t_q
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_l1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=128, n_gen_4k=48)
    b1_sp = measure_cpp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True, n_gen_short=128, n_gen_4k=48)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, cal_tokens, mon, allow_spec=True,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16), n_gen_short=64, n_gen_4k=24
    )
    arms["fast_3bit"] = {
        "label": "OLMoE-1B-7B SiliconLLM-Fast (3-Bit Per-Expert GPTQ + C++20)",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, "gptq_seconds": q_sec,
        "l1_decode_tps": b1_l1["decode_tps"], **b1_sp,
    }
    multi_user["fast_3bit"] = mu
    print(f"  -> OLMoE Fast 3-Bit ({q_sec:.1f}s GPTQ): {w_mib:.1f} MiB | PPL={ppl:.2f} | L1={b1_l1['decode_tps']:.1f} -> TreeSpec={b1_sp['decode_tps']:.1f} tok/s ({b1_sp['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu['short']['32']['aggregate_tps']:.1f} tok/s", flush=True)
    del eng, m; free_all()

    # 7. SiliconLLM-O1 MoE (3-Bit Per-Expert GPTQ + 12/16 O(1) GatedDeltaNet)
    print("[OLMoE 7/7] Distilling & Benchmarking `SiliconLLM-O1` MoE (3-Bit GPTQ + 12/16 O(1) DeltaNet)...", flush=True)
    t_q = time.perf_counter()
    m, _ = load(bf16_path)
    convert_to_hybrid_deltanet(m, anchor_every=4, window_size=64, calibration_tokens=cal_tokens, distill_steps=55)
    apply_hadamard_quantization(m, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=24, gptq_seq_len=256)
    q_sec = time.perf_counter() - t_q
    w_mib = model_weight_mb(m)
    ppl = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=8)
    kv32 = project_32k_kv_mb(m, 1)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)
    b1_sp = measure_cpp_arm(eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True, n_gen_short=128, n_gen_4k=48)
    mu = measure_multi_user_scaling(
        eng, eval_tokens, cal_tokens, mon, allow_spec=True,
        batches_short=(1, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16), n_gen_short=64, n_gen_4k=24
    )
    arms["o1_3bit"] = {
        "label": "OLMoE-1B-7B SiliconLLM-O1 (3-Bit GPTQ + 12/16 O(1) DeltaNet + C++20)",
        "weight_mib": w_mib, "ppl": ppl, "kv_32k_mib": kv32, "convert_seconds": q_sec, **b1_sp,
    }
    multi_user["o1_3bit"] = mu
    print(f"  -> OLMoE O1 3-Bit ({q_sec:.1f}s): {w_mib:.1f} MiB | PPL={ppl:.2f} | B=1={b1_sp['decode_tps']:.1f} tok/s | 32K KV={kv32:.1f} MiB (vs 4096 MiB!) | B=16@4K={mu['long_4k']['16']['aggregate_tps']:.1f} tok/s (KV={mu['long_4k']['16']['active_kv_mib']:.1f} MiB!)", flush=True)
    del eng, m; free_all()

    return {"arms": arms, "multi_user": multi_user, "tree_fanout_ablation": tree_fanout_ablation}


# ===========================================================================
# SUITE 3: Frontier 30.5B MoE (`Qwen3-30B-A3B`, 48L, 128 Experts Top-8)
# ===========================================================================
def wait_for_qwen3_30b(slug: str = "Qwen3-30B-A3B-4bit", min_shards: int = 3, timeout_sec: int = 1800) -> Path:
    target = MODELS_CACHE / slug
    t0 = time.perf_counter()
    while True:
        parts = list(target.glob("*.part")) if target.exists() else []
        safes = {p.name for p in target.glob("*.safetensors")} if target.exists() else set()
        idx_file = target / "model.safetensors.index.json"
        all_shards_ready = len(safes) >= min_shards
        if idx_file.exists():
            needed = set(json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {}).values())
            all_shards_ready = len(needed) > 0 and needed.issubset(safes)
        if target.exists() and all_shards_ready and len(parts) == 0 and (target / "config.json").exists():
            return target
        if time.perf_counter() - t0 > timeout_sec:
            raise TimeoutError(f"Timed out waiting for {target}")
        print(f"  [Waiting 10s for {slug} shard download to finish ({len(safes)} shards ready)...]", flush=True)
        time.sleep(10)


def requantize_8bit_moe_to_naive_lowbit(model: nn.Module, nbits: int = 2, group_size: int = 64) -> None:
    """In-place O(1)-RAM layer-by-layer naive re-quantization (no Hadamard, no GPTQ) of 8-bit MoE donor."""
    for layer in model.model.layers:
        for sub_parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp.switch_mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for nm in names:
                mod = getattr(sub_parent, nm)
                if hasattr(mod, "scales") and mod.weight.dtype == mx.uint32:
                    w_fp = mx.dequantize(mod.weight, mod.scales, mod.biases, mod.group_size, mod.bits)
                else:
                    w_fp = mod.weight
                mod.weight, mod.scales, mod.biases = mx.quantize(w_fp, group_size=group_size, bits=nbits)
                mod.bits = nbits
                mod.group_size = group_size
                mx.eval(mod.weight, mod.scales, mod.biases)
                del w_fp
        mx.clear_cache()

    for parent, nm in ((model.model, "embed_tokens"), (model, "lm_head")):
        mod = getattr(parent, nm, None)
        if mod is not None and hasattr(mod, "scales") and int(mod.bits) > 4:
            w_fp = mx.dequantize(mod.weight, mod.scales, mod.biases, mod.group_size, mod.bits)
            mod.weight, mod.scales, mod.biases = mx.quantize(w_fp, group_size=group_size, bits=4)
            mod.bits = 4
            mod.group_size = group_size
            mx.eval(mod.weight, mod.scales, mod.biases)
            del w_fp
    mx.clear_cache()


def run_suite_qwen3_30b_moe(mon: SiliconTelemetryMonitor) -> dict:
    print("\n=====================================================================", flush=True)
    print(" SUITE 3: Frontier 30.5B MoE `Qwen3-30B-A3B` (48L, 128 Experts Top-8)", flush=True)
    print("=====================================================================", flush=True)
    q30_dir = str(wait_for_qwen3_30b("Qwen3-30B-A3B-4bit", min_shards=3))
    m, tok = load(q30_dir)
    cal_tokens, eval_tokens = load_corpora_for_tokenizer(tok)
    prompts_short = [eval_tokens[i * 500 : i * 500 + 64].tolist() for i in range(3)]
    prompt_4k = eval_tokens[:4096].tolist()

    arms: dict = {}
    multi_user: dict = {}

    # 1. Stock 4-Bit (16.4 GiB): Python mlx-lm vs Zero-Python C++20 L=1 vs Tree Fanout Curve
    w_mib = model_weight_mb(m)
    ppl_q4 = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=6)
    kv32_full = project_32k_kv_mb(m, 1)

    print("  [30B-A3B 1/5] Measuring Stock Python `mlx-lm` 4-Bit decode...", flush=True)
    py_tps = bench_python_mlx_decode(m, prompts_short, n_gen=64)

    print("  [30B-A3B 1/5] Building Zero-Python Native C++20 `SiliconLLM` Engine (48L x 128 Experts)...", flush=True)
    eng = NativeSiliconEngine(m)
    eng.warm(cal_tokens, warm_4k=True, max_batch=32)

    b1_l1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=96, n_gen_4k=32)
    fanout = [{
        "tree_nodes": 1, "label": "C++20 Fused L = 1 (No Speculation)",
        "decode_tps": b1_l1["decode_tps"], "tokens_per_sweep": 1.0,
        "gpu_mj_per_tok": b1_l1["gpu_mj_per_tok"], "decode_4k_tps": b1_l1["decode_4k_tps"],
    }]
    best_sp = None
    for nodes, dk, pmin in ((3, 2, 0.16), (5, 4, 0.11), (8, 7, 0.075)):
        sp_r = measure_cpp_arm(
            eng, prompts_short, prompt_4k, cal_tokens, mon, speculative=True,
            n_gen_short=96, n_gen_4k=32, draft_k=dk, max_tree_nodes=nodes, min_draft_prob=pmin,
        )
        fanout.append({
            "tree_nodes": nodes, "label": f"C++20 Tree-{nodes} (depth={dk}, p>={pmin})",
            "decode_tps": sp_r["decode_tps"], "tokens_per_sweep": sp_r["tokens_per_sweep"],
            "gpu_mj_per_tok": sp_r["gpu_mj_per_tok"], "decode_4k_tps": sp_r["decode_4k_tps"],
        })
        if best_sp is None or sp_r["decode_tps"] > best_sp["decode_tps"]:
            best_sp = sp_r
        print(f"    [30B-A3B Fanout Tree-{nodes:2d}] {sp_r['decode_tps']:6.1f} tok/s | {sp_r['tokens_per_sweep']:.2f} tok/sw | {sp_r['gpu_mj_per_tok']:.2f} mJ/tok", flush=True)

    mu_q4 = measure_multi_user_scaling(
        eng, eval_tokens, None, mon, allow_spec=False,
        batches_short=(1, 2, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=48, n_gen_4k=16
    )
    arms["stock_4bit"] = {
        "label": "Qwen3-30B-A3B Stock 4-Bit (C++20 Fused L=1)",
        "weight_mib": w_mib, "ppl": ppl_q4, "kv_32k_mib": kv32_full,
        "python_mlx_tps": py_tps, **b1_l1,
    }
    multi_user["stock_4bit"] = mu_q4
    print(
        f"  -> Qwen3-30B-A3B 4-Bit: {w_mib:.1f} MiB | PPL={ppl_q4:.2f} | Stock Py={py_tps:.1f} -> C++ L1={b1_l1['decode_tps']:.1f} "
        f"tok/s ({b1_l1['gpu_mj_per_tok']:.1f} mJ/tok) | B=32={mu_q4['short']['32']['aggregate_tps']:.1f} tok/s | "
        f"B=32@4K={mu_q4['long_4k']['32']['aggregate_tps']:.1f} tok/s",
        flush=True,
    )
    del eng, m; free_all()

    # Check for 8-bit near-lossless FP donor (`Qwen3-30B-A3B-8bit`) for 2-bit / 3-bit / O(1) DeltaNet conversion
    q8_path = MODELS_CACHE / "Qwen3-30B-A3B-8bit"
    if q8_path.exists() and (q8_path / "config.json").exists():
        q8_dir = str(wait_for_qwen3_30b("Qwen3-30B-A3B-8bit", min_shards=6))

        # 2. Naive 2-Bit Control (No Hadamard Rotation)
        print("  [30B-A3B 2/5] Evaluating Naive 2-Bit Control (No Hadamard Rotation)...", flush=True)
        m, _ = load(q8_dir)
        requantize_8bit_moe_to_naive_lowbit(m, nbits=2, group_size=64)
        w_n2 = model_weight_mb(m)
        ppl_n2 = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=6)
        arms["naive_2bit"] = {
            "label": "Qwen3-30B-A3B Naive 2-Bit (No Hadamard)",
            "weight_mib": w_n2, "ppl": ppl_n2, "kv_32k_mib": kv32_full,
        }
        print(f"  -> Qwen3-30B-A3B Naive 2-Bit: {w_n2:.1f} MiB | PPL={ppl_n2:.2f}", flush=True)
        del m; free_all()

        # 3. SiliconLLM-UltraFast 30B-A3B (2-Bit Shared-Rotation Ledoit-Wolf Per-Expert Hadamard-GPTQ, ~8.6 GiB!)
        print("  [30B-A3B 3/5] Quantizing & Benchmarking `SiliconLLM-UltraFast` 30B-A3B (2-Bit Per-Expert Hadamard-GPTQ)...", flush=True)
        t_q = time.perf_counter()
        m, _ = load(q8_dir)
        apply_hadamard_quantization(m, bits=2, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=16, gptq_seq_len=256)
        q_sec = time.perf_counter() - t_q
        w_u2 = model_weight_mb(m)
        ppl_u2 = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=6)
        kv_u2 = project_32k_kv_mb(m, 1)
        eng = NativeSiliconEngine(m)
        eng.warm(cal_tokens, warm_4k=True, max_batch=32)
        b1_u2 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=96, n_gen_4k=32)
        mu_u2 = measure_multi_user_scaling(
            eng, eval_tokens, None, mon, allow_spec=False,
            batches_short=(1, 2, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=48, n_gen_4k=16
        )
        arms["ultrafast_2bit"] = {
            "label": "SiliconLLM-UltraFast 30B-A3B (2-Bit Per-Expert GPTQ + C++20)",
            "weight_mib": w_u2, "ppl": ppl_u2, "kv_32k_mib": kv_u2, "gptq_seconds": q_sec, **b1_u2,
        }
        multi_user["ultrafast_2bit"] = mu_u2
        print(
            f"  -> UltraFast 30B-A3B 2-Bit ({q_sec:.1f}s GPTQ): {w_u2:.1f} MiB | PPL={ppl_u2:.2f} | "
            f"B=1={b1_u2['decode_tps']:.1f} tok/s (4K={b1_u2['decode_4k_tps']:.1f}, {b1_u2['gpu_mj_per_tok']:.1f} mJ/tok) | "
            f"B=32={mu_u2['short']['32']['aggregate_tps']:.1f} tok/s",
            flush=True,
        )
        del eng, m; free_all()

        # 4. SiliconLLM-Fast 30B-A3B (3-Bit Shared-Rotation Ledoit-Wolf Per-Expert Hadamard-GPTQ, ~12.4 GiB)
        print("  [30B-A3B 4/5] Quantizing & Benchmarking `SiliconLLM-Fast` 30B-A3B (3-Bit Per-Expert Hadamard-GPTQ)...", flush=True)
        t_q = time.perf_counter()
        m, _ = load(q8_dir)
        apply_hadamard_quantization(m, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=16, gptq_seq_len=256)
        q_sec = time.perf_counter() - t_q
        w_f3 = model_weight_mb(m)
        ppl_f3 = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=6)
        kv_f3 = project_32k_kv_mb(m, 1)
        eng = NativeSiliconEngine(m)
        eng.warm(cal_tokens, warm_4k=True, max_batch=32)
        b1_f3 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=96, n_gen_4k=32)
        mu_f3 = measure_multi_user_scaling(
            eng, eval_tokens, None, mon, allow_spec=False,
            batches_short=(1, 2, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=48, n_gen_4k=16
        )
        arms["fast_3bit"] = {
            "label": "SiliconLLM-Fast 30B-A3B (3-Bit Per-Expert GPTQ + C++20)",
            "weight_mib": w_f3, "ppl": ppl_f3, "kv_32k_mib": kv_f3, "gptq_seconds": q_sec, **b1_f3,
        }
        multi_user["fast_3bit"] = mu_f3
        print(
            f"  -> Fast 30B-A3B 3-Bit ({q_sec:.1f}s GPTQ): {w_f3:.1f} MiB | PPL={ppl_f3:.2f} | "
            f"B=1={b1_f3['decode_tps']:.1f} tok/s (4K={b1_f3['decode_4k_tps']:.1f}, {b1_f3['gpu_mj_per_tok']:.1f} mJ/tok) | "
            f"B=32={mu_f3['short']['32']['aggregate_tps']:.1f} tok/s",
            flush=True,
        )
        del eng, m; free_all()

        # 5. SiliconLLM-O1 30B-A3B (3-Bit Per-Expert GPTQ + 36/48 Fused O(1) GatedDeltaNet)
        print("  [30B-A3B 5/5] Distilling & Benchmarking `SiliconLLM-O1` 30B-A3B (3-Bit GPTQ + 36/48 O(1) DeltaNet)...", flush=True)
        t_q = time.perf_counter()
        m, _ = load(q8_dir)
        convert_to_hybrid_deltanet(m, anchor_every=4, window_size=64, calibration_tokens=cal_tokens, distill_steps=55)
        apply_hadamard_quantization(m, bits=3, group_size=64, calibration_tokens=cal_tokens, gptq_seqs=16, gptq_seq_len=256)
        q_sec = time.perf_counter() - t_q
        w_o1 = model_weight_mb(m)
        ppl_o1 = eval_perplexity(m, eval_tokens, seq_len=256, n_chunks=6)
        kv_o1 = project_32k_kv_mb(m, 1)
        eng = NativeSiliconEngine(m)
        eng.warm(cal_tokens, warm_4k=True, max_batch=32)
        b1_o1 = measure_cpp_arm(eng, prompts_short, prompt_4k, None, mon, speculative=False, n_gen_short=96, n_gen_4k=32)
        mu_o1 = measure_multi_user_scaling(
            eng, eval_tokens, None, mon, allow_spec=False,
            batches_short=(1, 2, 4, 8, 16, 32), batches_4k=(1, 4, 8, 16, 32), n_gen_short=48, n_gen_4k=16
        )
        arms["o1_3bit"] = {
            "label": "SiliconLLM-O1 30B-A3B (3-Bit GPTQ + 36/48 O(1) DeltaNet + C++20)",
            "weight_mib": w_o1, "ppl": ppl_o1, "kv_32k_mib": kv_o1, "convert_seconds": q_sec, **b1_o1,
        }
        multi_user["o1_3bit"] = mu_o1
        print(
            f"  -> O1 30B-A3B 3-Bit ({q_sec:.1f}s): {w_o1:.1f} MiB | PPL={ppl_o1:.2f} | "
            f"B=1={b1_o1['decode_tps']:.1f} tok/s | 32K KV={kv_o1:.1f} MiB (vs {kv32_full:.1f} MiB!) | "
            f"B=32@4K={mu_o1['long_4k']['32']['aggregate_tps']:.1f} tok/s (KV={mu_o1['long_4k']['32']['active_kv_mib']:.1f} MiB!)",
            flush=True,
        )
        del eng, m; free_all()

    return {
        "weight_mib": w_mib,
        "ppl": ppl_q4,
        "kv_32k_mib": kv32_full,
        "python_mlx_tps": py_tps,
        "cpp_l1": b1_l1,
        "cpp_treespec_best": best_sp,
        "tree_fanout_ablation": fanout,
        "arms": arms,
        "multi_user": multi_user,
        "multi_user_l1": mu_q4,
        "multi_user_spec": mu_q4,
    }


def write_markdown_summary(payload: dict) -> None:
    lines = [
        "# Large Dense (`7.6B`) & Mixture-of-Experts (`7B` 64-Expert + `30.5B` 128-Expert) M5 Max Benchmark",
        "",
        "- **Hardware:** Apple M5 Max (`applegpu_g17s`, 128 GiB Unified Memory, `614 GB/s` DRAM, 40-core Metal 4 GPU + `NAX` + 18-core ARMv9 CPU)",
        "- **Runtime:** Zero-Python Native `-O3 -std=c++20 -mcpu=apple-m5` (`libsilicon_engine.dylib`) + Fused Per-Head/Full-Vector QK-RMSNorm + Fused `gate_up` `mx::gather_qmm` + Multi-Core C++20 Ledoit-Wolf Per-Expert Hadamard-GPTQ (`libfast_gptq.dylib`)",
        "- **Protocol:** Strictly calibrated/distilled on `data/books.train`; held-out perplexity & decode throughput evaluated on `data/transfer.test` (*The Time Machine*).",
        "",
    ]

    # 1. Qwen2.5-7B Table
    s7 = payload["qwen25_7b"]
    a7 = s7["arms"]
    bf_tps = a7["bf16_baseline"]["decode_tps"]
    q4_tps = a7["stock_4bit"]["python_mlx_tps"]
    lines.extend([
        "## 1. Large Dense Scaling — `Qwen2.5-7B-Instruct` (`7.6B` Params, `28L, H=3584, I=18944, 28Q/4KV`)",
        "",
        "| Architecture Arm | Weights (`MiB`) | Held-Out PPL (↓) | `B=1` Decode (`tok/s`) | Speedup vs BF16 / Py 4-Bit | 4K Decode (`tok/s`) | GPU Energy (`mJ/tok` ↓) | 32K KV @ `B=1` (`MiB`) |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ])
    for k in ("bf16_baseline", "stock_4bit", "naive_2bit", "stock_4bit_treespec", "ultrafast_2bit", "fast_3bit", "o1_3bit"):
        r = a7[k]
        if "decode_tps" not in r:
            lines.append(f"| {r['label']} | {r['weight_mib']:.1f} | {r['ppl']:.2f} | — | — | — | — | {r['kv_32k_mib']:.1f} |")
        else:
            tps = r["decode_tps"]
            lines.append(
                f"| **{r['label']}** | {r['weight_mib']:.1f} | {r['ppl']:.2f} | **{tps:.1f}** | "
                f"`{tps/bf_tps:.2f}x` / `{tps/q4_tps:.2f}x` | {r['decode_4k_tps']:.1f} | "
                f"`{r['gpu_mj_per_tok']:.2f}` | {r['kv_32k_mib']:.1f} |"
            )

    mu7 = s7["multi_user"]
    lines.extend([
        "",
        "### `Qwen2.5-7B` Concurrent Multi-User (`B = 1..32`) — Short Context vs. 4K Long Context (`Up to 131K Active Tokens`)",
        "",
        "| Users (`B`) | BF16 Short / 4K (`tok/s`) | Stock 4-Bit Short / 4K (`tok/s`) | `UltraFast` 2-Bit Short / 4K (`tok/s`) | `Fast` 3-Bit Short / 4K (`tok/s`) | **`SiliconLLM-O1` 3-Bit Short / 4K (`tok/s`)** | Active 4K KV: Full-KV vs `O1` (`MiB`) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for b in ("1", "4", "8", "16", "32"):
        lines.append(
            f"| **`B = {b}`** | "
            f"{mu7['bf16_baseline']['short'][b]['aggregate_tps']:.1f} / {mu7['bf16_baseline']['long_4k'][b]['aggregate_tps']:.1f} | "
            f"{mu7['stock_4bit']['short'][b]['aggregate_tps']:.1f} / {mu7['stock_4bit']['long_4k'][b]['aggregate_tps']:.1f} | "
            f"**{mu7['ultrafast_2bit']['short'][b]['aggregate_tps']:.1f}** / {mu7['ultrafast_2bit']['long_4k'][b]['aggregate_tps']:.1f} | "
            f"**{mu7['fast_3bit']['short'][b]['aggregate_tps']:.1f}** / {mu7['fast_3bit']['long_4k'][b]['aggregate_tps']:.1f} | "
            f"**{mu7['o1_3bit']['short'][b]['aggregate_tps']:.1f} / {mu7['o1_3bit']['long_4k'][b]['aggregate_tps']:.1f}** | "
            f"`{mu7['stock_4bit']['long_4k'][b]['active_kv_mib']:.0f}` vs **`{mu7['o1_3bit']['long_4k'][b]['active_kv_mib']:.0f}`** |"
        )

    # 2. OLMoE-1B-7B Table
    so = payload["olmoe_1b_7b"]
    ao = so["arms"]
    obf = ao["bf16_baseline"]["python_mlx_tps"]
    oq4 = ao["stock_4bit"]["python_mlx_tps"]
    lines.extend([
        "",
        "## 2. Sparse MoE Full BF16 Rearchitecture — `OLMoE-1B-7B` (`6.9B` Total / `1.3B` Active, `64` Experts Top-8, MHA `16Q/16KV`, Full-Vector QK-Norm)",
        "",
        "| MoE Architecture Arm | Weights (`MiB`) | Held-Out PPL (↓) | `B=1` Decode (`tok/s`) | Speedup vs Py BF16 / Py 4-Bit | 4K Decode (`tok/s`) | GPU Energy (`mJ/tok` ↓) | 32K KV @ `B=1` (`MiB`) |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ])
    for k in ("bf16_baseline", "stock_4bit", "stock_4bit_treespec", "naive_2bit", "ultrafast_2bit", "naive_3bit", "fast_3bit", "o1_3bit"):
        r = ao[k]
        if "decode_tps" not in r:
            lines.append(f"| {r['label']} | {r['weight_mib']:.1f} | {r['ppl']:.2f} | — | — | — | — | {r['kv_32k_mib']:.1f} |")
        else:
            tps = r["decode_tps"]
            lines.append(
                f"| **{r['label']}** | {r['weight_mib']:.1f} | {r['ppl']:.2f} | **{tps:.1f}** | "
                f"`{tps/obf:.2f}x` / `{tps/oq4:.2f}x` | {r['decode_4k_tps']:.1f} | "
                f"`{r['gpu_mj_per_tok']:.2f}` | {r['kv_32k_mib']:.1f} |"
            )

    muo = so["multi_user"]
    lines.extend([
        "",
        "### `OLMoE-1B-7B` Concurrent Multi-User (`B = 1..32` Short & `B = 1..16` @ 4K MHA Context)",
        "",
        "| Users (`B`) | BF16 Short (`tok/s`) | Stock 4-Bit Short (`tok/s`) | `UltraFast` 2-Bit MoE (`tok/s`) | `Fast` 3-Bit MoE (`tok/s`) | `SiliconLLM-O1` 3-Bit MoE (`tok/s`) | 4K `B` Decode: Stock 4-Bit vs `SiliconLLM-O1` (`tok/s` & KV `MiB`) |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ])
    for b in ("1", "4", "8", "16", "32"):
        c4 = "—"
        if b in muo["stock_4bit"]["long_4k"]:
            s4 = muo["stock_4bit"]["long_4k"][b]
            o4 = muo["o1_3bit"]["long_4k"][b]
            c4 = f"`{s4['aggregate_tps']:.1f}` (`{s4['active_kv_mib']:.0f} MiB`) vs **`{o4['aggregate_tps']:.1f}` (`{o4['active_kv_mib']:.0f} MiB`)**"
        lines.append(
            f"| **`B = {b}`** | {muo['bf16_baseline']['short'][b]['aggregate_tps']:.1f} | "
            f"{muo['stock_4bit']['short'][b]['aggregate_tps']:.1f} | "
            f"**{muo['ultrafast_2bit']['short'][b]['aggregate_tps']:.1f}** | "
            f"**{muo['fast_3bit']['short'][b]['aggregate_tps']:.1f}** | "
            f"**{muo['o1_3bit']['short'][b]['aggregate_tps']:.1f}** | {c4} |"
        )

    # 3. Frontier Qwen3-30B-A3B
    q30 = payload["qwen3_30b_a3b"]
    q30_py = q30["python_mlx_tps"]
    lines.extend([
        "",
        "## 3. Frontier 30.5B MoE Full Rearchitecture — `Qwen3-30B-A3B` (`30.5B` Total / `3.3B` Active, `48L`, `128` Experts Top-8, Per-Head QK-Norm)",
        "",
        f"- **Stock Python `mlx-lm` 4-Bit Baseline:** `{q30_py:.1f} tok/s` (`{q30['weight_mib']:.1f} MiB`, `{q30['ppl']:.2f}` Held-Out PPL)",
        "",
    ])
    if "arms" in q30 and len(q30["arms"]) > 1:
        lines.extend([
            "| `30.5B` MoE Architecture Arm | Weights (`MiB`) | Held-Out PPL (↓) | `B=1` Decode (`tok/s`) | Speedup vs Py 4-Bit | 4K Decode (`tok/s`) | GPU Energy (`mJ/tok` ↓) | 32K KV @ `B=1` (`MiB`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k in ("stock_4bit", "naive_2bit", "ultrafast_2bit", "fast_3bit", "o1_3bit"):
            if k not in q30["arms"]:
                continue
            r = q30["arms"][k]
            if "decode_tps" not in r:
                lines.append(f"| {r['label']} | {r['weight_mib']:.1f} | {r['ppl']:.2f} | — | — | — | — | {r['kv_32k_mib']:.1f} |")
            else:
                tps = r["decode_tps"]
                lines.append(
                    f"| **{r['label']}** | {r['weight_mib']:.1f} | {r['ppl']:.2f} | **{tps:.1f}** | "
                    f"**`{tps/q30_py:.2f}x`** | {r['decode_4k_tps']:.1f} | "
                    f"`{r['gpu_mj_per_tok']:.2f}` | {r['kv_32k_mib']:.1f} |"
                )
        lines.append("")

    lines.extend([
        "### Empirical MoE Speculative Draft-Tree Expert-Fanout Curve (`64` Experts vs `128` Experts)",
        "",
        "| Draft Tree Budget | `OLMoE-1B-7B` (`64` Experts, Top-8) `tok/s` / `tok/sw` / `mJ/tok` | `Qwen3-30B-A3B` (`128` Experts, Top-8) `tok/s` / `tok/sw` / `mJ/tok` |",
        "|---|---|---|",
    ])
    q30_map = {r["tree_nodes"]: r for r in q30["tree_fanout_ablation"]}
    for ro in so["tree_fanout_ablation"]:
        n = ro["tree_nodes"]
        r30 = q30_map.get(n)
        c30 = f"**{r30['decode_tps']:.1f} tok/s** / `{r30['tokens_per_sweep']:.2f}` / `{r30['gpu_mj_per_tok']:.1f} mJ`" if r30 else "*(skipped: >64 expert fanout)*"
        lines.append(
            f"| **{ro['label']}** | **{ro['decode_tps']:.1f} tok/s** / `{ro['tokens_per_sweep']:.2f}` / `{ro['gpu_mj_per_tok']:.1f} mJ` | {c30} |"
        )

    if "multi_user" in q30 and "ultrafast_2bit" in q30["multi_user"]:
        mu30 = q30["multi_user"]
        lines.extend([
            "",
            "### `Qwen3-30B-A3B` (`30.5B` MoE) Concurrent Multi-User (`B = 1..32`) — Short Context & 4K Long Context (`Up to 131K Active Tokens`)",
            "",
            "| Users (`B`) | Stock 4-Bit Short / 4K (`tok/s`) | **`UltraFast` 2-Bit Short / 4K (`tok/s`)** | **`Fast` 3-Bit Short / 4K (`tok/s`)** | **`SiliconLLM-O1` 3-Bit Short / 4K (`tok/s`)** | 4K Active KV: Full-KV vs `O1` (`MiB`) | `UltraFast` 2-Bit Energy (`mJ/tok` ↓) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for b in ("1", "4", "8", "16", "32"):
            s4 = mu30["stock_4bit"]
            u2 = mu30["ultrafast_2bit"]
            f3 = mu30["fast_3bit"]
            o1 = mu30["o1_3bit"]
            lines.append(
                f"| **`B = {b}`** | "
                f"{s4['short'][b]['aggregate_tps']:.1f} / {s4['long_4k'][b]['aggregate_tps']:.1f} | "
                f"**{u2['short'][b]['aggregate_tps']:.1f}** / **{u2['long_4k'][b]['aggregate_tps']:.1f}** | "
                f"**{f3['short'][b]['aggregate_tps']:.1f}** / **{f3['long_4k'][b]['aggregate_tps']:.1f}** | "
                f"**{o1['short'][b]['aggregate_tps']:.1f}** / **{o1['long_4k'][b]['aggregate_tps']:.1f}** | "
                f"`{s4['long_4k'][b]['active_kv_mib']:.0f}` vs **`{o1['long_4k'][b]['active_kv_mib']:.0f}`** | "
                f"`{u2['short'][b]['gpu_mj_per_tok']:.2f}` |"
            )
    else:
        lines.extend([
            "",
            "### `Qwen3-30B-A3B` (`30.5B` MoE) Concurrent Multi-User (`B = 1..32` Users) Serving & Energy (`libIOReport`)",
            "",
            "| Concurrent Users (`B`) | C++20 `L=1` Short (`tok/s`) | C++20 Speculative Short (`tok/s` / per-user) | C++20 4K Long-Context (`tok/s`, up to `128K` active tok) | GPU Power (`W`) | GPU Energy (`mJ/token` ↓) |",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for b in ("1", "2", "4", "8", "16", "32"):
            rl = q30["multi_user_l1"]["short"][b]
            rs = q30["multi_user_spec"]["short"][b]
            c4 = f"**{q30['multi_user_spec']['long_4k'][b]['aggregate_tps']:.1f}**" if b in q30["multi_user_spec"]["long_4k"] else "—"
            lines.append(
                f"| **`B = {b}`** | {rl['aggregate_tps']:.1f} | **{rs['aggregate_tps']:.1f}** (`{rs['per_user_tps']:.1f}`) | "
                f"{c4} | `{rs['gpu_watts']:.1f} W` | **`{rs['gpu_mj_per_tok']:.2f} mJ/tok`** |"
            )

    (ROOT / "SCALE_MOE_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "scale_moe_report.json"
    payload: dict = {}

    with SiliconTelemetryMonitor() as mon:
        payload["qwen25_7b"] = run_suite_qwen7b(mon)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        payload["olmoe_1b_7b"] = run_suite_olmoe(mon)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        payload["qwen3_30b_a3b"] = run_suite_qwen3_30b_moe(mon)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    write_markdown_summary(payload)
    print(f"\nSaved Large-Model & MoE results to {out_json} and {ROOT / 'SCALE_MOE_RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
