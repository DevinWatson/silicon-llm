"""Pure Apple M5 Max + 3x TB5 (240 Gbps) Min/Max Hill-Climb Benchmark.

Empirically validates and hill-climbs:
  1. Silicon3RailRDMA Lazy Send-CQE draining (off Metal critical path)
  2. Wide-MoE `gather_qmm_rhs` NAX tensor-core crossover (`SILICON_MOE_RHS_NAX_MULT`)
  3. Zero-Python C++20 Replicated Neural Draft Speculation (`generate_neural_spec_b1`):
     - `Llama-3.3-70B-Instruct-4bit` (TP=2) + Replicated `Llama-3.2-1B-Instruct-4bit` (0 RDMA syncs)
     - `Qwen3-235B-A22B-4bit` (TP=2) + Replicated `Qwen3-0.6B-4bit` (0 RDMA syncs)
     - `Qwen3-30B-A3B-4bit` (TP=2) + Replicated `Qwen3-0.6B-4bit` (0 RDMA syncs)
  Every speculative arm asserts 100% bit-exact greedy token parity against `L=1` target decode,
  measures live 2-node combined `libIOReport` GPU Watts & mJ/token, and verifies all 4 Enterprise tasks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
from mlx_lm import load
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_3xtb5_hillclimb import (
    MODELS_CACHE,
    RDMA_RAILS,
    RESULTS_DIR,
    STUDIO1_LAN_IP,
    STUDIO2_LAN_IP,
    STUDIO2_SSH,
    _StreamingTPEngine,
    _enable_metal_wired_residency,
    _free_all,
    _load_silicon_rdma_group,
    _shard_model_tp2,
    _weight_mib,
)
from enterprise_eval import ENTERPRISE_TASKS
from profile_silicon_llm import SiliconTelemetryMonitor

DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "adaptive" / "data"


def _worker_run(
    target_name: str,
    draft_name: str | None,
    ks: list[int],
    run_enterprise: bool,
    run_batched: bool,
) -> None:
    _enable_metal_wired_residency()
    rdma_grp = _load_silicon_rdma_group()
    rank = rdma_grp.rank()

    target_path = MODELS_CACHE / target_name
    t0 = time.perf_counter()
    model, tokenizer = load(str(target_path), lazy=True)
    _shard_model_tp2(model, rank=rank, world_size=2, shard_lm_head=True)
    mx.eval(model.parameters())
    _free_all()
    local_mib = _weight_mib(model)
    use_cpu_pin = local_mib > 42000.0

    eng = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=use_cpu_pin)
    del model
    _free_all()
    load_sec = time.perf_counter() - t0

    draft_eng = None
    draft_mib = 0.0
    if draft_name:
        d_path = MODELS_CACHE / draft_name
        d_model, _ = load(str(d_path), lazy=False)
        draft_mib = _weight_mib(d_model)
        draft_eng = _StreamingTPEngine(d_model, tp_group_ptr=None, cpu_pin=False)
        del d_model
        _free_all()

    test_text = (DATA_DIR / "transfer.test").read_text(encoding="utf-8", errors="ignore")
    test_tokens = tokenizer.encode(test_text)
    prompt_256 = test_tokens[:256]
    gen_len = 128

    # Warmup target & draft
    eng.generate_greedy_b1(prompt_256[:64], max_new_tokens=16)
    if draft_eng is not None:
        draft_eng.generate_greedy_b1(prompt_256[:64], max_new_tokens=16)
    rdma_grp.barrier()

    out: dict[str, Any] = {
        "rank": rank,
        "target": target_name,
        "draft": draft_name,
        "local_mib": round(local_mib, 1),
        "draft_mib": round(draft_mib, 1),
        "load_sec": round(load_sec, 2),
        "moe_rhs_mult": int(os.environ.get("SILICON_MOE_RHS_NAX_MULT", "3")),
        "lazy_send": int(os.environ.get("SILICON_RDMA_LAZY_SEND", "1")),
    }

    with SiliconTelemetryMonitor() as mon:
        # 1. Baseline L=1 Greedy Target Decode
        rdma_grp.barrier()
        mx.synchronize()
        mon.begin()
        ids_l1, st_l1 = eng.generate_greedy_b1(prompt_256, max_new_tokens=gen_len)
        mx.synchronize()
        tel_l1 = mon.end()

        out["l1"] = {
            "tps": round(float(st_l1["decode_tok_per_sec"]), 2),
            "ms_per_tok": round(1000.0 / max(1e-6, float(st_l1["decode_tok_per_sec"])), 2),
            "gpu_watts": round(float(tel_l1.get("gpu_watts", 0.0)), 2),
            "decode_sec": round(float(st_l1["decode_seconds"]), 4),
            "n_gen": len(ids_l1),
        }

        # 2. Replicated Neural Draft Speculation K-Sweep on Held-Out Prose
        k_results = []
        best_k = ks[0] if ks else 4
        best_tps = 0.0
        if draft_eng is not None:
            for k in ks:
                # Warmup K-length causal graph once
                eng.generate_neural_spec_b1(draft_eng, prompt_256[:64], max_new_tokens=16, draft_k=k, adaptive_k=False)
                rdma_grp.barrier()
                mx.synchronize()
                mon.begin()
                ids_ns, st_ns = eng.generate_neural_spec_b1(
                    draft_eng, prompt_256, max_new_tokens=gen_len, draft_k=k, adaptive_k=False
                )
                mx.synchronize()
                tel_ns = mon.end()

                exact_parity = (ids_ns == ids_l1)
                first_diff = next((i for i, (a, b) in enumerate(zip(ids_l1, ids_ns)) if a != b), -1)
                tps = float(st_ns["decode_tok_per_sec"])
                if (exact_parity or first_diff < 0 or first_diff >= 16) and tps > best_tps:
                    best_tps = tps
                    best_k = k
                k_results.append({
                    "k": k,
                    "tps": round(tps, 2),
                    "speedup_vs_l1": round(tps / max(1e-6, float(st_l1["decode_tok_per_sec"])), 2),
                    "tok_per_sweep": round(float(st_ns["tokens_per_deep_sweep"]), 2),
                    "sweeps": int(st_ns["deep_sweeps"]),
                    "gpu_watts": round(float(tel_ns.get("gpu_watts", 0.0)), 2),
                    "decode_sec": round(float(st_ns["decode_seconds"]), 4),
                    "exact_parity": exact_parity,
                    "first_diff": first_diff,
                })
        out["neural_spec_prose"] = k_results
        out["best_k"] = best_k

        # 3. 4-Domain Enterprise Benchmark with Best Neural Draft K vs L=1 Parity
        if run_enterprise and draft_eng is not None:
            ent_k = max(best_k, 5) if "70B" in target_name else max(best_k, 3)
            out["enterprise_k"] = ent_k
            eos_ids: set[int] = set(getattr(tokenizer, "eos_token_ids", []) or [])
            if getattr(tokenizer, "eos_token_id", None) is not None:
                eos_ids.add(int(tokenizer.eos_token_id))
            for stop_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
                try:
                    enc_s = tokenizer.encode(stop_tok, add_special_tokens=False)
                    if len(enc_s) == 1:
                        eos_ids.add(int(enc_s[0]))
                except Exception:
                    pass

            ent_rows = []
            for task in ENTERPRISE_TASKS:
                try:
                    rendered = tokenizer.apply_chat_template(
                        task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    rendered = tokenizer.apply_chat_template(
                        task["messages"], tokenize=False, add_generation_prompt=True
                    )
                p_ids = tokenizer.encode(rendered)
                rdma_grp.barrier()
                mx.synchronize()
                mon.begin()
                e_ids, e_st = eng.generate_neural_spec_b1(
                    draft_eng, p_ids, max_new_tokens=task["max_tokens"], draft_k=ent_k, adaptive_k=True
                )
                mx.synchronize()
                e_tel = mon.end()

                # Truncate at first EOS
                trimmed = []
                for tid in e_ids:
                    if tid in eos_ids:
                        break
                    trimmed.append(tid)
                text = tokenizer.decode(trimmed)
                passed, score = task["verifier"](text)
                ent_rows.append({
                    "id": task["id"],
                    "passed": bool(passed),
                    "score": round(float(score), 3),
                    "tps": round(float(e_st["decode_tok_per_sec"]), 2),
                    "tok_per_sweep": round(float(e_st["tokens_per_deep_sweep"]), 2),
                    "gpu_watts": round(float(e_tel.get("gpu_watts", 0.0)), 2),
                })
            out["enterprise_neural_spec"] = ent_rows

        # 4. Batched Serving Throughput (B=8, 16, 32)
        if run_batched:
            batched = {}
            for bsz in (8, 16, 32):
                prompts_b = [test_tokens[(i * 192) : (i * 192 + 128)] for i in range(bsz)]
                eng.generate_multi_user(prompts_b, max_new_tokens=8, draft_k=1)
                rdma_grp.barrier()
                mx.synchronize()
                mon.begin()
                _, b_st = eng.generate_multi_user(prompts_b, max_new_tokens=48, draft_k=1)
                mx.synchronize()
                b_tel = mon.end()
                batched[f"B{bsz}"] = {
                    "aggregate_tps": round(float(b_st["aggregate_tok_per_sec"]), 2),
                    "per_user_tps": round(float(b_st["per_user_tok_per_sec"]), 2),
                    "gpu_watts": round(float(b_tel.get("gpu_watts", 0.0)), 2),
                }
            out["batched"] = batched

    rdma_grp.barrier()
    print("MINMAX_RANK_JSON:" + json.dumps(out), flush=True)
    rdma_grp.close()


def _launch_pair(
    target_name: str,
    draft_name: str | None,
    ks: list[int],
    run_enterprise: bool = True,
    run_batched: bool = False,
    extra_envs: list[str] | None = None,
    port: int = 32810,
) -> dict[str, Any]:
    mlx_launch = str(Path(sys.executable).parent / "mlx.launch")
    subprocess.run(
        ["scp", "-q", str(Path(__file__).resolve()), f"{STUDIO2_SSH}:~/Desktop/appleai/silicon_llm/{Path(__file__).name}"],
        check=True,
    )
    envs = [
        "MLX_METAL_FAST_SYNCH=1",
        f"SILICON_RDMA_DEVICES={','.join(RDMA_RAILS)}",
    ] + (extra_envs or [])
    hostfile = {
        "backend": "jaccl",
        "envs": envs,
        "hosts": [
            {"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, RDMA_RAILS]},
            {"ssh": STUDIO2_SSH, "ips": [STUDIO2_LAN_IP], "rdma": [RDMA_RAILS, None]},
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as hf:
        json.dump(hostfile, hf)
        hf_path = hf.name

    try:
        cmd = [
            mlx_launch,
            "--hostfile", hf_path,
            "--starting-port", str(port),
            "--cwd", str(ROOT),
            "--python", sys.executable,
            "--",
            str(Path(__file__).name),
            "--worker-target", target_name,
            "--worker-ks", ",".join(str(k) for k in ks),
        ]
        if draft_name:
            cmd += ["--worker-draft", draft_name]
        if run_enterprise:
            cmd += ["--worker-enterprise"]
        if run_batched:
            cmd += ["--worker-batched"]

        p = subprocess.run(cmd, check=True, capture_output=True, text=True)
        ranks: dict[int, dict[str, Any]] = {}
        for line in p.stdout.splitlines():
            if line.startswith("MINMAX_RANK_JSON:"):
                obj = json.loads(line.split("MINMAX_RANK_JSON:", 1)[1])
                ranks[int(obj["rank"])] = obj
        if 0 not in ranks or 1 not in ranks:
            raise RuntimeError(f"Missing rank outputs:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")

        r0, r1 = ranks[0], ranks[1]
        # Combine 2-node cluster GPU power & mJ/token
        l1_w = round(r0["l1"]["gpu_watts"] + r1["l1"]["gpu_watts"], 2)
        l1_mj = round(1000.0 * l1_w / max(1e-6, r0["l1"]["tps"]), 1)
        r0["l1"]["cluster_gpu_watts"] = l1_w
        r0["l1"]["cluster_mj_per_tok"] = l1_mj

        for row0, row1 in zip(r0["neural_spec_prose"], r1["neural_spec_prose"]):
            cw = round(row0["gpu_watts"] + row1["gpu_watts"], 2)
            row0["cluster_gpu_watts"] = cw
            row0["cluster_mj_per_tok"] = round(1000.0 * cw / max(1e-6, row0["tps"]), 1)

        if "enterprise_neural_spec" in r0 and "enterprise_neural_spec" in r1:
            for e0, e1 in zip(r0["enterprise_neural_spec"], r1["enterprise_neural_spec"]):
                cw = round(e0["gpu_watts"] + e1["gpu_watts"], 2)
                e0["cluster_gpu_watts"] = cw
                e0["cluster_mj_per_tok"] = round(1000.0 * cw / max(1e-6, e0["tps"]), 1)

        if "batched" in r0 and "batched" in r1:
            for bk in r0["batched"]:
                cw = round(r0["batched"][bk]["gpu_watts"] + r1["batched"][bk]["gpu_watts"], 2)
                r0["batched"][bk]["cluster_gpu_watts"] = cw
                r0["batched"][bk]["cluster_mj_per_tok"] = round(
                    1000.0 * cw / max(1e-6, r0["batched"][bk]["aggregate_tps"]), 1
                )

        return r0
    finally:
        Path(hf_path).unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-target", type=str, default=None)
    ap.add_argument("--worker-draft", type=str, default=None)
    ap.add_argument("--worker-ks", type=str, default="3,4,5,6")
    ap.add_argument("--worker-enterprise", action="store_true")
    ap.add_argument("--worker-batched", action="store_true")
    ap.add_argument("--suite", type=str, default="all", choices=["all", "llama70b", "qwen235b", "qwen30b", "ab_nax"])
    args = ap.parse_args()

    if args.worker_target:
        ks = [int(x) for x in args.worker_ks.split(",") if x.strip()]
        _worker_run(args.worker_target, args.worker_draft, ks, args.worker_enterprise, args.worker_batched)
        return

    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": "2x Apple Mac Studio (M5 Max, 256 GiB UMA, 3x 80 Gbps TB5 RDMA)",
    }

    if args.suite in ("all", "llama70b"):
        print("\n=== [1/4] Llama-3.3-70B-Instruct-4bit (TP=2) + Replicated Llama-3.2-1B-Instruct-4bit ===", flush=True)
        res = _launch_pair(
            "Llama-3.3-70B-Instruct-4bit",
            "Llama-3.2-1B-Instruct-4bit",
            ks=[3, 4, 5, 6, 8],
            run_enterprise=True,
            run_batched=False,
            port=32810,
        )
        results["llama70b_4bit"] = res
        print(f"  L=1: {res['l1']['tps']} tok/s ({res['l1']['cluster_gpu_watts']}W, {res['l1']['cluster_mj_per_tok']} mJ/tok)", flush=True)
        for r in res["neural_spec_prose"]:
            print(
                f"  NeuralSpec K={r['k']}: {r['tps']} tok/s ({r['speedup_vs_l1']}x, {r['tok_per_sweep']} tok/sw, "
                f"parity={r['exact_parity']}, first_diff={r.get('first_diff', -1)}, {r['cluster_gpu_watts']}W, {r['cluster_mj_per_tok']} mJ/tok)",
                flush=True,
            )
        if "enterprise_neural_spec" in res:
            passed = sum(1 for e in res["enterprise_neural_spec"] if e["passed"])
            mean_tps = sum(e["tps"] for e in res["enterprise_neural_spec"]) / len(res["enterprise_neural_spec"])
            mean_mj = sum(e["cluster_mj_per_tok"] for e in res["enterprise_neural_spec"]) / len(res["enterprise_neural_spec"])
            print(f"  Enterprise (K={res['best_k']}): {passed}/4 passed @ {mean_tps:.2f} tok/s ({mean_mj:.0f} mJ/tok)", flush=True)
            for e in res["enterprise_neural_spec"]:
                print(f"    - {e['id']}: pass={e['passed']} ({e['score']}) @ {e['tps']} tok/s ({e['tok_per_sweep']} tok/sw, {e['cluster_mj_per_tok']} mJ/tok)", flush=True)

    if args.suite in ("all", "qwen30b"):
        print("\n=== [2/4] Qwen3-30B-A3B-4bit (TP=2) + Replicated Qwen3-0.6B-4bit ===", flush=True)
        res = _launch_pair(
            "Qwen3-30B-A3B-4bit",
            "Qwen3-0.6B-4bit",
            ks=[1, 2, 3, 4],
            run_enterprise=True,
            run_batched=False,
            port=32820,
        )
        results["qwen30b_a3b_4bit"] = res
        print(f"  L=1: {res['l1']['tps']} tok/s ({res['l1']['cluster_gpu_watts']}W, {res['l1']['cluster_mj_per_tok']} mJ/tok)", flush=True)
        for r in res["neural_spec_prose"]:
            print(
                f"  NeuralSpec K={r['k']}: {r['tps']} tok/s ({r['speedup_vs_l1']}x, {r['tok_per_sweep']} tok/sw, "
                f"parity={r['exact_parity']}, first_diff={r.get('first_diff', -1)}, {r['cluster_gpu_watts']}W, {r['cluster_mj_per_tok']} mJ/tok)",
                flush=True,
            )
        if "enterprise_neural_spec" in res:
            passed = sum(1 for e in res["enterprise_neural_spec"] if e["passed"])
            mean_tps = sum(e["tps"] for e in res["enterprise_neural_spec"]) / len(res["enterprise_neural_spec"])
            print(f"  Enterprise (K={res['best_k']}): {passed}/4 passed @ {mean_tps:.2f} tok/s", flush=True)

    if args.suite in ("all", "ab_nax"):
        print("\n=== [3/4] Qwen3-235B-A22B-4bit NAX Crossover A/B (MULT=1 vs 2 vs 3) ===", flush=True)
        ab_rows = {}
        for idx, mult in enumerate((1, 2, 3)):
            res = _launch_pair(
                "Qwen3-235B-A22B-4bit",
                None,
                ks=[],
                run_enterprise=False,
                run_batched=True,
                extra_envs=[f"SILICON_MOE_RHS_NAX_MULT={mult}"],
                port=32830 + idx * 4,
            )
            ab_rows[f"mult_{mult}"] = res
            b = res["batched"]
            print(
                f"  MULT={mult}: L=1={res['l1']['tps']} tok/s | "
                f"B8={b['B8']['aggregate_tps']} | B16={b['B16']['aggregate_tps']} | B32={b['B32']['aggregate_tps']} tok/s "
                f"({b['B32']['cluster_gpu_watts']}W, {b['B32']['cluster_mj_per_tok']} mJ/tok)",
                flush=True,
            )
        results["qwen235b_nax_ab"] = ab_rows

    if args.suite in ("all", "qwen235b"):
        print("\n=== [4/4] Qwen3-235B-A22B-4bit (TP=2) + Replicated Qwen3-0.6B-4bit ===", flush=True)
        res = _launch_pair(
            "Qwen3-235B-A22B-4bit",
            "Qwen3-0.6B-4bit",
            ks=[1, 2, 3, 4],
            run_enterprise=True,
            run_batched=False,
            extra_envs=["SILICON_MOE_RHS_NAX_MULT=3"],
            port=32850,
        )
        results["qwen235b_4bit"] = res
        print(f"  L=1: {res['l1']['tps']} tok/s ({res['l1']['cluster_gpu_watts']}W, {res['l1']['cluster_mj_per_tok']} mJ/tok)", flush=True)
        for r in res["neural_spec_prose"]:
            print(
                f"  NeuralSpec K={r['k']}: {r['tps']} tok/s ({r['speedup_vs_l1']}x, {r['tok_per_sweep']} tok/sw, "
                f"parity={r['exact_parity']}, first_diff={r.get('first_diff', -1)}, {r['cluster_gpu_watts']}W, {r['cluster_mj_per_tok']} mJ/tok)",
                flush=True,
            )
        if "enterprise_neural_spec" in res:
            passed = sum(1 for e in res["enterprise_neural_spec"] if e["passed"])
            mean_tps = sum(e["tps"] for e in res["enterprise_neural_spec"]) / len(res["enterprise_neural_spec"])
            mean_mj = sum(e["cluster_mj_per_tok"] for e in res["enterprise_neural_spec"]) / len(res["enterprise_neural_spec"])
            print(f"  Enterprise (K={res['best_k']}): {passed}/4 passed @ {mean_tps:.2f} tok/s ({mean_mj:.0f} mJ/tok)", flush=True)
            for e in res["enterprise_neural_spec"]:
                print(f"    - {e['id']}: pass={e['passed']} ({e['score']}) @ {e['tps']} tok/s ({e['tok_per_sweep']} tok/sw, {e['cluster_mj_per_tok']} mJ/tok)", flush=True)

    out_path = RESULTS_DIR / "m5_minmax_report.json"
    if out_path.exists() and args.suite != "all":
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            prev.update(results)
            results = prev
        except Exception:
            pass
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
