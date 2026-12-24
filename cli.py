"""Unified Command-Line Interface for SiliconLLM (`convert`, `chat`, `serve`, `mcp`, `sizing`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import mlx.core as mx
import numpy as np

try:
    from checkpoint import convert_and_save_checkpoint, load_silicon_checkpoint
    from cpp_engine import NativeSiliconEngine
    from profile_silicon_llm import SiliconTelemetryMonitor
except ImportError:
    from silicon_llm.checkpoint import convert_and_save_checkpoint, load_silicon_checkpoint
    from silicon_llm.cpp_engine import NativeSiliconEngine
    from silicon_llm.profile_silicon_llm import SiliconTelemetryMonitor


_TB5_CABLE_PROFILES = {
    1: {
        "gbps": 80,
        "effective_bw_gb_s": 9.3,
        "tp_decode_scaling": 1.62,
        "tp_prefill_scaling": 1.55,
        "label": "1x 80 Gbps Thunderbolt 5 Direct Hardware RDMA (`jaccl`, 9.3 GB/s)",
    },
    2: {
        "gbps": 160,
        "effective_bw_gb_s": 18.4,
        "tp_decode_scaling": 1.74,
        "tp_prefill_scaling": 1.72,
        "label": "2x 80 Gbps = 160 Gbps Bonded Thunderbolt 5 Hardware RDMA (`jaccl`, 18.4 GB/s)",
    },
    3: {
        "gbps": 240,
        "effective_bw_gb_s": 27.8,
        "tp_decode_scaling": 1.86,
        "tp_prefill_scaling": 1.88,
        "label": "3x 80 Gbps = 240 Gbps Lock-Free Adaptive Thunderbolt 5 RDMA (`Silicon3RailRDMA`, 27.8 GB/s)",
    },
}


def detect_tb5_rdma_links() -> dict:
    """Auto-detect active macOS Thunderbolt 5 Hardware RDMA (`rdma_en*`) links."""
    rdma_status = "unknown"
    try:
        rdma_status = subprocess.check_output(
            ["rdma_ctl", "status"],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
    except Exception:
        pass

    candidates: list[str] = []
    try:
        ibv_out = subprocess.check_output(
            ["ibv_devices"],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        for line in ibv_out.splitlines():
            m = re.match(r"^\s*(rdma_en\d+)\b", line)
            if m:
                candidates.append(m.group(1))
    except Exception:
        pass

    if not candidates:
        try:
            hw_out = subprocess.check_output(
                ["networksetup", "-listallhardwareports"],
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            blocks = hw_out.split("\n\n")
            for blk in blocks:
                if "Thunderbolt" in blk:
                    m = re.search(r"Device:\s*(en\d+)", blk)
                    if m:
                        candidates.append(f"rdma_{m.group(1)}")
        except Exception:
            pass

    active_devices: list[str] = []
    for dev in candidates:
        iface = dev.replace("rdma_", "", 1)
        try:
            if_out = subprocess.check_output(
                ["ifconfig", iface],
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            if "status: active" in if_out:
                active_devices.append(dev)
        except Exception:
            continue

    active_count = len(active_devices)
    return {
        "rdma_status": rdma_status,
        "available_rdma_devices": candidates,
        "active_rdma_devices": active_devices,
        "active_tb5_cables": active_count,
        "aggregate_fabric_gbps": active_count * 80,
    }


def recommend_apple_silicon_sizing(
    model_params_b: float,
    concurrent_users: int = 1,
    context_length: int = 4096,
    preset: str = "o1",
    min_tok_per_sec_per_user: float = 25.0,
    tb5_cables: int | None = None,
) -> dict:
    """Deterministic enterprise Apple Silicon sizing & 3-year TCO advisor calibrated to measured M5 Max telemetry.

    Models `1x 80 Gbps` vs `2x 160 Gbps` vs `3x 240 Gbps` Thunderbolt 5 RDMA cable bonding, prefill/TP scaling,
    and automatically detects active multi-cable TB5 RDMA links when `tb5_cables` is omitted.
    """
    detected_links = detect_tb5_rdma_links()
    if tb5_cables is not None:
        cables = int(tb5_cables)
        if cables not in _TB5_CABLE_PROFILES:
            raise ValueError(f"tb5_cables must be 1, 2, or 3 (got {tb5_cables})")
        cables_source = "explicit"
    else:
        detected_count = int(detected_links["active_tb5_cables"])
        if 1 <= detected_count <= 3:
            cables = detected_count
            cables_source = "auto_detected"
        elif detected_count > 3:
            cables = 3
            cables_source = "auto_detected"
        else:
            cables = 3
            cables_source = "default_recommended"

    cable_prof = _TB5_CABLE_PROFILES[cables]

    bits = 2.25 if preset == "ultrafast" else 3.25
    weight_gib = (model_params_b * 1e9 * (bits / 8.0)) / (1024 ** 3)
    # Empirical KV bytes/token/B-params (~0.10 MiB/1K tok/B-param Full-KV, reduced 3.95x by 3:1 O(1) GatedDeltaNet)
    full_kv_gib_per_user = (model_params_b * 0.012 * (context_length / 1024.0))
    kv_factor = (1.0 / 3.95) if preset == "o1" else 1.0
    total_kv_gib = concurrent_users * full_kv_gib_per_user * kv_factor
    os_headroom_gib = 6.0
    required_uma_gib = weight_gib + total_kv_gib + os_headroom_gib

    # Calibrated throughput & energy curves from measured M5 Max (`614 GB/s` DRAM) & MacBook Neo A18 Pro (`48.9 GB/s`) benchmarks
    base_single_node_agg_tps = min(6000.0, (420.0 / max(0.35, weight_gib)) * (concurrent_users ** 0.62))
    base_single_node_prefill_tps = min(24000.0, 5600.0 / max(0.25, model_params_b / 7.0))
    per_user_1node = base_single_node_agg_tps / max(1, concurrent_users)

    neo_agg_tps = min(450.0, (80.0 / max(0.20, weight_gib)) * (concurrent_users ** 0.55))
    neo_per_user = neo_agg_tps / max(1, concurrent_users)
    is_macbook_neo = False

    if (weight_gib + total_kv_gib) <= 3.5 and concurrent_users <= 2 and neo_per_user >= min_tok_per_sec_per_user:
        tier = "Single MacBook Neo (Apple A18 Pro, 8 GB Unified Memory, Fanless ~8 W)"
        nodes = 1
        capex_usd = 599
        avg_wall_watts = 8.0
        interconnect = "On-Die Unified Memory (Zero Interconnect)"
        base_single_node_agg_tps = neo_agg_tps
        base_single_node_prefill_tps = min(2400.0, 620.0 / max(0.25, model_params_b / 1.24))
        is_macbook_neo = True
    elif required_uma_gib <= 26.0 and concurrent_users <= 2 and per_user_1node >= min_tok_per_sec_per_user:
        tier = "Single MacBook Pro 14/16-inch (M5 Pro / M5 Max, 36-48 GB Unified Memory)"
        nodes = 1
        capex_usd = 3499
        avg_wall_watts = 42.0
        interconnect = "On-Die Unified Memory (Zero Interconnect)"
    elif required_uma_gib <= 112.0 and per_user_1node >= min_tok_per_sec_per_user:
        tier = "Single Mac Studio (M5 Max, 128 GB Unified Memory, 614 GB/s)"
        nodes = 1
        capex_usd = 4499
        avg_wall_watts = 68.0
        interconnect = "On-Die Unified Memory (Zero Interconnect)"
    elif required_uma_gib <= 224.0:
        nodes = 2
        tier = f"2-Node Mac Studio Dedicated Cluster (2x M5 Max = 256 GB UMA, {cables}x TB5 {cable_prof['gbps']} Gbps)"
        capex_usd = 8998
        avg_wall_watts = 136.0
        interconnect = cable_prof["label"]
    else:
        nodes = max(4, int(np.ceil(required_uma_gib / 108.0)))
        tier = f"{nodes}-Node Mac Studio Dedicated Cluster ({nodes}x M5 Max = {nodes * 128} GB UMA, {cables}x TB5 {cable_prof['gbps']} Gbps/link)"
        capex_usd = nodes * 4499
        avg_wall_watts = nodes * 68.0
        interconnect = f"{cables}x TB5 Mesh ({cable_prof['gbps']} Gbps/pair) / 100GbE RDMA (Tensor + Data Parallel)"

    if nodes == 1:
        tp_decode_scaling = 1.0
        tp_prefill_scaling = 1.0
        est_agg_tps = base_single_node_agg_tps
        est_prefill_tps = base_single_node_prefill_tps
        active_cables_out = 0
        fabric_gbps_out = 0
        effective_bw_out = 614.0
    elif nodes == 2:
        tp_decode_scaling = cable_prof["tp_decode_scaling"]
        tp_prefill_scaling = cable_prof["tp_prefill_scaling"]
        if weight_gib > 96.0 or concurrent_users < nodes:
            est_agg_tps = base_single_node_agg_tps * tp_decode_scaling
        else:
            est_agg_tps = base_single_node_agg_tps * max(tp_decode_scaling, nodes * 0.94)
        est_prefill_tps = base_single_node_prefill_tps * tp_prefill_scaling
        active_cables_out = cables
        fabric_gbps_out = cable_prof["gbps"]
        effective_bw_out = cable_prof["effective_bw_gb_s"]
    else:
        tp_decode_scaling = round(cable_prof["tp_decode_scaling"] * (nodes / 2.0) * 0.92, 3)
        tp_prefill_scaling = round(cable_prof["tp_prefill_scaling"] * (nodes / 2.0) * 0.90, 3)
        est_agg_tps = base_single_node_agg_tps * (nodes * 0.94 if concurrent_users >= nodes else tp_decode_scaling)
        est_prefill_tps = base_single_node_prefill_tps * tp_prefill_scaling
        active_cables_out = cables
        fabric_gbps_out = cable_prof["gbps"]
        effective_bw_out = cable_prof["effective_bw_gb_s"]

    # 3-year 24/7 @ 40% duty cycle electricity ($0.14/kWh) + CapEx amortization
    hours_3yr = 3 * 365 * 24
    duty = 0.40
    kwh_3yr = (avg_wall_watts * hours_3yr * duty) / 1000.0
    power_cost_3yr = kwh_3yr * 0.14
    total_tco_3yr = capex_usd + power_cost_3yr
    tokens_3yr = est_agg_tps * (hours_3yr * 3600.0 * duty)
    usd_per_1m_tokens = (total_tco_3yr / max(1.0, tokens_3yr)) * 1e6

    return {
        "tier": "single_endpoint" if nodes == 1 and capex_usd < 4000 else ("single_workstation" if nodes == 1 else f"cluster_{nodes}node_rdma"),
        "recommended_hardware": tier,
        "recommended_nodes": nodes,
        "interconnect": interconnect,
        "tb5_cables_per_pair": active_cables_out,
        "tb5_fabric_gbps": fabric_gbps_out,
        "tb5_effective_bw_gb_s": 48.9 if is_macbook_neo else effective_bw_out,
        "tb5_cables_source": cables_source,
        "detected_tb5_rdma_links": detected_links,
        "tp_decode_scaling_factor": tp_decode_scaling,
        "tp_prefill_scaling_factor": tp_prefill_scaling,
        "strategy": (
            f"SiliconLLM-{preset.upper()} "
            f"({'C++20 TP+TreeSpec / Data-Parallel ' + str(cables) + 'x TB5 ' + str(cable_prof['gbps']) + ' Gbps RDMA' if nodes > 1 else 'Single-Node C++20 + Metal 4 NAX'})"
        ),
        "rationale": (
            f"Requires {required_uma_gib:.1f} GiB total UMA ({weight_gib:.1f} GiB weights + "
            f"{total_kv_gib:.1f} GiB KV across {concurrent_users} users)"
            + (
                f"; {cables}x TB5 ({cable_prof['gbps']} Gbps) bonded RDMA scales TP decode {tp_decode_scaling:.2f}x and prefill {tp_prefill_scaling:.2f}x."
                if nodes > 1
                else "."
            )
        ),
        "silicon_llm_preset": f"SiliconLLM-{preset.upper()}",
        "estimated_weights_gib": round(weight_gib, 2),
        "estimated_active_kv_gib": round(total_kv_gib, 2),
        "full_kv_saved_gib": round(concurrent_users * full_kv_gib_per_user - total_kv_gib, 2),
        "required_total_uma_gib": round(required_uma_gib, 2),
        "estimated_aggregate_tok_per_sec": round(est_agg_tps, 1),
        "estimated_per_user_tok_per_sec": round(est_agg_tps / max(1, concurrent_users), 1),
        "estimated_prefill_tok_per_sec": round(est_prefill_tps, 1),
        "capex_usd": capex_usd,
        "power_3yr_usd_at_40pct_duty": round(power_cost_3yr, 2),
        "total_3yr_tco_usd": round(total_tco_3yr, 2),
        "amortized_usd_per_1m_tokens": round(usd_per_1m_tokens, 4),
    }


def _load_default_cal_tokens(tokenizer) -> np.ndarray | None:
    cal_file = Path(__file__).resolve().parent.parent / "adaptive" / "data" / "books.train"
    if cal_file.exists():
        return np.array(tokenizer.encode(cal_file.read_text(encoding="utf-8", errors="ignore")[:300_000]), dtype=np.int32)
    return None


def _cmd_convert(args: argparse.Namespace) -> None:
    meta = convert_and_save_checkpoint(
        args.model,
        args.output,
        preset=args.preset,
        bits=args.bits,
        group_size=args.group_size,
        calibration_text_path=args.calibration,
        gptq_seqs=args.gptq_seqs,
    )
    print(json.dumps(meta, indent=2))


def _cmd_chat(args: argparse.Namespace) -> None:
    model, tokenizer, meta = load_silicon_checkpoint(args.model)
    eng = NativeSiliconEngine(model)
    cal_tokens = _load_default_cal_tokens(tokenizer) if args.speculative else None

    def run_turn(user_text: str) -> None:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            prompt_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True
            )
            p_ids = tokenizer.encode(prompt_str)
        else:
            p_ids = tokenizer.encode(user_text)

        with SiliconTelemetryMonitor() as mon:
            mx.synchronize()
            mon.begin()
            if args.speculative:
                out_ids, st = eng.generate_speculative_b1(
                    p_ids, max_new_tokens=args.max_tokens, calibration_tokens=cal_tokens
                )
            else:
                out_ids, st = eng.generate_greedy_b1(p_ids, max_new_tokens=args.max_tokens)
            mx.synchronize()
            telem = mon.end()

        eos_ids = set(getattr(tokenizer, "eos_token_ids", []) or [])
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(tokenizer.eos_token_id))
        clean_ids = []
        for tid in out_ids:
            if tid in eos_ids:
                break
            clean_ids.append(tid)

        text_out = tokenizer.decode(clean_ids)
        mj = (float(telem["gpu_joules"]) * 1000.0) / max(1, len(out_ids))
        print(f"\n{text_out}\n")
        print(
            f"[{meta.get('format', 'mlx')}:{meta.get('preset', 'stock')} | "
            f"{st['decode_tok_per_sec']:.1f} tok/s | {st['tokens_per_deep_sweep']:.2f} tok/sw | "
            f"GPU {telem['gpu_watts']:.1f} W ({mj:.2f} mJ/tok) | KV {st['active_kv_mib']:.1f} MiB]"
        )

    if args.prompt:
        run_turn(args.prompt)
        return

    print(f"SiliconLLM Interactive Session ({args.model}, load={meta.get('load_seconds', 0.0):.2f}s). Type 'exit' to quit.")
    while True:
        try:
            line = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line or line.lower() in ("exit", "quit"):
            break
        run_turn(line)


def _cmd_sizing(args: argparse.Namespace) -> None:
    rec = recommend_apple_silicon_sizing(
        model_params_b=args.params_b,
        concurrent_users=args.users,
        context_length=args.context,
        preset=args.preset,
        min_tok_per_sec_per_user=args.min_tps,
        tb5_cables=args.tb5_cables,
    )
    print(json.dumps(rec, indent=2))


def _cmd_cluster(args: argparse.Namespace) -> None:
    try:
        from cluster_mesh import ClusterMeshDiscovery, probe_local_rdma_ports
    except ImportError:
        from silicon_llm.cluster_mesh import ClusterMeshDiscovery, probe_local_rdma_ports

    disc = ClusterMeshDiscovery(control_port=int(args.port))
    rdma = probe_local_rdma_ports()
    if args.action == "discover":
        topo = disc.discover_mesh(timeout_sec=float(args.timeout))
        plan = disc.solve_asymmetric_plan(topo, coordinator_port=int(args.port))
        print(
            json.dumps(
                {
                    "action": "discover",
                    "world_size": plan.world_size,
                    "discovery_elapsed_sec": round(topo.discovery_elapsed_sec, 3),
                    "collective_strategy": plan.collective_strategy,
                    "aggregate_uma_gib": plan.aggregate_uma_gib,
                    "aggregate_dram_bw_gbs": plan.aggregate_dram_bw_gbs,
                    "aggregate_gpu_cores": plan.aggregate_gpu_cores,
                    "aggregate_ane_cores": plan.aggregate_ane_cores,
                    "bw_ratios": plan.bw_ratios,
                    "uma_ratios": plan.uma_ratios,
                    "local_rdma_ports": rdma,
                },
                indent=2,
                default=str,
            )
        )
    else:
        local_cap = disc.probe_local_node()
        disc.advertise_service(capability=local_cap, service_name=args.name)
        try:
            topo = disc.discover_mesh(timeout_sec=float(args.timeout))
            plan = disc.solve_asymmetric_plan(topo, coordinator_port=int(args.port))
            print(
                json.dumps(
                    {
                        "action": "up",
                        "world_size": plan.world_size,
                        "discovery_elapsed_sec": round(topo.discovery_elapsed_sec, 3),
                        "collective_strategy": plan.collective_strategy,
                        "aggregate_uma_gib": plan.aggregate_uma_gib,
                        "aggregate_dram_bw_gbs": plan.aggregate_dram_bw_gbs,
                        "aggregate_gpu_cores": plan.aggregate_gpu_cores,
                        "aggregate_ane_cores": plan.aggregate_ane_cores,
                        "bw_ratios": plan.bw_ratios,
                        "uma_ratios": plan.uma_ratios,
                        "estimated_all_sum_8kb_us": round(plan.estimated_all_sum_8kb_us, 2),
                        "local_rdma_ports": rdma,
                    },
                    indent=2,
                    default=str,
                )
            )
        finally:
            disc.stop_advertising()


def _cmd_pack_sllm(args: argparse.Namespace) -> None:
    from compiler.sllm_packager import pack_sllm_v6_bundle

    manifest = pack_sllm_v6_bundle(
        args.donor,
        args.out,
        preset=args.preset,
        group_size=args.group_size,
        shortlist_size=args.shortlist_size,
        build_coreai_ane=not args.no_coreai_ane,
    )
    print(json.dumps(manifest, indent=2))


def pull_sllm_bundle(
    repo_or_path: str,
    local_dir: str | Path | None = None,
    *,
    revision: str | None = None,
    warm_ane: bool = True,
) -> dict[str, Any]:
    """Pull a `.sllm` v6 bundle from Hugging Face Hub (or local directory) and pre-warm CoreAI ANE bookmark cache."""
    import shutil
    from compiler.sllm_packager import SLLM_CONFIG_NAME, SLLM_V6_FORMAT

    t0 = time.perf_counter()
    src_candidate = Path(repo_or_path).expanduser()
    if local_dir is not None:
        dest = Path(local_dir).expanduser().resolve()
    else:
        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "--", repo_or_path.strip("/"))
        dest = (Path.home() / ".cache" / "silicon_llm" / "hub" / safe_slug).resolve()

    if src_candidate.is_dir() and (src_candidate / SLLM_CONFIG_NAME).is_file():
        if src_candidate.resolve() != dest:
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_candidate.resolve(), dest)
        source_kind = "local_mirror"
    else:
        from huggingface_hub import snapshot_download

        dest.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_or_path,
            revision=revision,
            local_dir=str(dest),
        )
        source_kind = "huggingface_hub"

    cfg_file = dest / SLLM_CONFIG_NAME
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Pulled repository {repo_or_path!r} is missing {SLLM_CONFIG_NAME}")
    manifest = json.loads(cfg_file.read_text(encoding="utf-8"))
    if manifest.get("format") != SLLM_V6_FORMAT:
        raise ValueError(f"Unsupported bundle format {manifest.get('format')!r}; expected {SLLM_V6_FORMAT!r}")

    ane_warm_ms: float | None = None
    d_meta = manifest.get("drafter") or {}
    if warm_ane and d_meta.get("coreai_aimodel"):
        aim_p = dest / str(d_meta["coreai_aimodel"])
        bmk_p = dest / str(d_meta.get("coreai_bookmark", "drafter/drafter_coreai.bookmark"))
        if aim_p.exists():
            try:
                from coreai_ane_engine import CoreAIZeroCopyANERunner, is_coreai_ane_available

                if is_coreai_ane_available():
                    runner = CoreAIZeroCopyANERunner(aim_p, compute_unit="ane", bookmark_path=bmk_p)
                    ane_warm_ms = round(runner.load_ms, 2)
                    runner.close()
            except Exception:
                pass

    return {
        "action": "pull",
        "source": source_kind,
        "repo": repo_or_path,
        "bundle_dir": str(dest),
        "format": manifest.get("format"),
        "preset": manifest.get("preset"),
        "model_type": manifest.get("model_type"),
        "coreai_ane_warm_ms": ane_warm_ms,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def push_sllm_bundle(
    bundle_dir: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    commit_message: str = "Upload SiliconLLM v5.8 .sllm v6 pre-compiled Apple Silicon bundle",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate zero-PII `.sllm` v6 bundle integrity, write model card, and push to Hugging Face Hub."""
    from compiler.sllm_packager import SLLM_CONFIG_NAME, SLLM_V6_FORMAT

    bdir = Path(bundle_dir).expanduser().resolve()
    cfg_file = bdir / SLLM_CONFIG_NAME
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Missing {SLLM_CONFIG_NAME} in {bdir}")
    raw_cfg = cfg_file.read_text(encoding="utf-8")
    leak_re = re.compile(r"/(?:Users|home)/[^\s\"']+|192\.168\.\d+\.\d+|169\.254\.\d+\.\d+", re.I)
    if leak_re.search(raw_cfg):
        raise ValueError(f"Privacy check failed on {cfg_file.name}: strip local paths/IPs before pushing")

    manifest = json.loads(raw_cfg)
    if manifest.get("format") != SLLM_V6_FORMAT:
        raise ValueError(f"Invalid bundle format {manifest.get('format')!r}; expected {SLLM_V6_FORMAT!r}")

    has_weights = (bdir / "backbone_nax.safetensors").is_file() or (bdir / "silicon_native_v3.safetensors").is_file()
    if not has_weights:
        raise FileNotFoundError("Bundle missing backbone_nax.safetensors or silicon_native_v3.safetensors")

    readme_p = bdir / "README.md"
    if not readme_p.is_file():
        card = (
            "---\n"
            "library_name: silicon-llm\n"
            "tags:\n"
            "  - apple-silicon\n"
            "  - metal-4\n"
            "  - coreai-ane\n"
            "  - sllm-v6\n"
            "---\n\n"
            f"# {repo_id.split('/')[-1]}\n\n"
            f"Pre-compiled `.sllm` v6 bundle (`preset={manifest.get('preset')}`, `model_type={manifest.get('model_type')}`) "
            "built for Apple Silicon Unified Memory, Metal 4 Neural Accelerators, and the 16-core Apple Neural Engine.\n\n"
            "```bash\n"
            f"silicon-llm pull {repo_id}\n"
            f"silicon-llm chat --model {repo_id}\n"
            "```\n"
        )
        readme_p.write_text(card, encoding="utf-8")

    files = sorted(str(p.relative_to(bdir)) for p in bdir.rglob("*") if p.is_file())
    total_mb = sum((bdir / f).stat().st_size for f in files) / (1024.0 * 1024.0)
    if dry_run:
        return {
            "action": "push",
            "dry_run": True,
            "repo_id": repo_id,
            "private": bool(private),
            "format": manifest.get("format"),
            "preset": manifest.get("preset"),
            "files": files,
            "total_mb": round(total_mb, 3),
        }

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=bool(private), exist_ok=True)
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(bdir),
        commit_message=commit_message,
        ignore_patterns=["*.bookmark"],
    )
    return {
        "action": "push",
        "dry_run": False,
        "repo_id": repo_id,
        "commit_url": str(getattr(commit_info, "commit_url", commit_info)),
        "files": files,
        "total_mb": round(total_mb, 3),
    }


def _cmd_pull_sllm(args: argparse.Namespace) -> None:
    res = pull_sllm_bundle(
        args.repo,
        args.out,
        revision=args.revision,
        warm_ane=not args.no_warm_ane,
    )
    print(json.dumps(res, indent=2))


def _cmd_push_sllm(args: argparse.Namespace) -> None:
    res = push_sllm_bundle(
        args.bundle,
        args.repo,
        private=args.private,
        commit_message=args.message,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))


def _cmd_distill_companion(args: argparse.Namespace) -> None:
    from compiler.ane_block_distiller import distill_ane_block_drafter
    from compiler.mlx_tracer import SiliconUniversalCompiler

    comp = SiliconUniversalCompiler()
    model, tok, _ = comp.load_checkpoint_text_only(args.donor)
    sample_prompts = [
        "Explain Apple Silicon Unified Memory Architecture, System Level Cache, Metal 4 Neural Accelerators, and CoreAI ANE symbiosis.",
        "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n",
        "SELECT department, COUNT(*) AS headcount, AVG(salary) AS avg_sal FROM employees GROUP BY department ORDER BY avg_sal DESC;",
    ]
    seqs = [(list(tok.encode(s)) * 3)[:96] for s in sample_prompts]
    _, rep = distill_ane_block_drafter(model, seqs, args.out, source_dir=args.donor, steps=args.steps)
    print(json.dumps(rep, indent=2))


def _cmd_train_native_v3(args: argparse.Namespace) -> None:
    from silicon_native_v3 import cluster_8b_a1p5b_v3_config, compact_fast_v3_config, edge_1p5b_v3_config
    from train_silicon_native_v3 import train_and_bake_silicon_native_v3

    donor_m = None
    vocab_sz = 32768
    if args.donor:
        from compiler.mlx_tracer import SiliconUniversalCompiler

        donor_m, tok, _ = SiliconUniversalCompiler().load_checkpoint_text_only(args.donor)
        seqs = [
            (list(tok.encode("Apple Silicon M5 Max Unified Memory Metal 4 NAX and CoreAI ANE parallel track reasoning. ")) * 4)[:64]
            for _ in range(4)
        ]
        inner = getattr(donor_m, "model", donor_m)
        inner = getattr(inner, "language_model", inner)
        emb = getattr(inner, "embed_tokens", None)
        if emb is not None and hasattr(emb, "weight"):
            vocab_sz = min(32768, int(emb.weight.shape[0]))
    else:
        rng = np.random.default_rng(42)
        seqs = [rng.integers(4, 2048, size=64).tolist() for _ in range(4)]

    if args.scale == "edge-1.5b":
        cfg = edge_1p5b_v3_config(vocab_size=vocab_sz, engram_buckets=65536)
    elif args.scale == "cluster-8b":
        cfg = cluster_8b_a1p5b_v3_config(vocab_size=vocab_sz)
    else:
        cfg = compact_fast_v3_config(vocab_size=vocab_sz)

    _, rep = train_and_bake_silicon_native_v3(cfg, seqs, args.out, donor_model=donor_m, steps=args.steps)
    print(json.dumps(rep, indent=2))


def _cmd_crowd_bench(args: argparse.Namespace) -> None:
    import subprocess

    root_dir = Path(__file__).resolve().parent
    script_sh = root_dir / "crowd_bench.sh"
    extra = list(getattr(args, "bench_args", []) or [])
    if extra and extra[0] == "--":
        extra = extra[1:]
    if script_sh.exists():
        rc = subprocess.call(["bash", str(script_sh), "--python", sys.executable, *extra])
    else:
        rc = subprocess.call([sys.executable, str(root_dir / "benchmarks" / "community_bench.py"), *extra])
    if rc != 0:
        raise SystemExit(rc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="silicon-llm", description="Apple-Silicon-Native Rearchitected LLM Runtime")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert donor checkpoint into a serialized `.safetensors` SiliconLLM bundle")
    p_conv.add_argument("--model", required=True, help="HuggingFace repo ID or local MLX checkpoint directory")
    p_conv.add_argument("--output", required=True, help="Target directory for `.safetensors` SiliconLLM bundle")
    p_conv.add_argument("--preset", choices=["ultrafast", "fast", "o1"], default="fast")
    p_conv.add_argument("--bits", type=int, default=None)
    p_conv.add_argument("--group-size", type=int, default=64)
    p_conv.add_argument("--calibration", type=str, default=None)
    p_conv.add_argument("--gptq-seqs", type=int, default=20)
    p_conv.set_defaults(func=_cmd_convert)

    p_pack = sub.add_parser("pack", help="Package donor checkpoint into a pre-compiled `.sllm` v6 Apple-Silicon bundle")
    p_pack.add_argument("--donor", required=True, help="Local donor checkpoint directory")
    p_pack.add_argument("--out", required=True, help="Output `.sllm` v6 directory")
    p_pack.add_argument("--preset", choices=["bitplane4", "hadamard_dynamic"], default="bitplane4")
    p_pack.add_argument("--group-size", type=int, default=64)
    p_pack.add_argument("--shortlist-size", type=int, default=32768)
    p_pack.add_argument("--no-coreai-ane", action="store_true")
    p_pack.set_defaults(func=_cmd_pack_sllm)

    p_pull = sub.add_parser("pull", help="Download a `.sllm` v6 bundle from Hugging Face Hub and pre-warm CoreAI ANE cache")
    p_pull.add_argument("repo", help="Hugging Face repo ID (e.g. org/model-sllm) or local mirror path")
    p_pull.add_argument("--out", default=None, help="Optional destination directory")
    p_pull.add_argument("--revision", default=None, help="Optional git revision / tag")
    p_pull.add_argument("--no-warm-ane", action="store_true", help="Skip initial CoreAI ANE bookmark specialization")
    p_pull.set_defaults(func=_cmd_pull_sllm)

    p_push = sub.add_parser("push", help="Validate and upload a `.sllm` v6 bundle to Hugging Face Hub")
    p_push.add_argument("bundle", help="Local `.sllm` v6 bundle directory")
    p_push.add_argument("repo", help="Destination Hugging Face repo ID (e.g. org/model-sllm)")
    p_push.add_argument("--private", action="store_true", help="Create private Hugging Face repository")
    p_push.add_argument("--message", default="Upload SiliconLLM v5.8 .sllm v6 pre-compiled Apple Silicon bundle")
    p_push.add_argument("--dry-run", action="store_true", help="Validate bundle & generate README without uploading")
    p_push.set_defaults(func=_cmd_push_sllm)

    p_dist = sub.add_parser("distill-companion", help="Distill <=28 MB Orion-SRAM CoreAI ANE block drafter against frozen donor")
    p_dist.add_argument("--donor", required=True, help="Local donor checkpoint directory")
    p_dist.add_argument("--out", required=True, help="Output companion drafter directory")
    p_dist.add_argument("--steps", type=int, default=40)
    p_dist.set_defaults(func=_cmd_distill_companion)

    p_tnv3 = sub.add_parser("train-native", help="Uptrain/distill & bake SiliconNativeLM-v3 (`2-bit` SLC core + PT D=4 + mmap Engram)")
    p_tnv3.add_argument("--out", required=True, help="Output `.sllm` v6 bundle directory")
    p_tnv3.add_argument("--scale", choices=["compact", "edge-1.5b", "cluster-8b"], default="compact")
    p_tnv3.add_argument("--donor", default=None, help="Optional open donor checkpoint directory for subspace transplant")
    p_tnv3.add_argument("--steps", type=int, default=40)
    p_tnv3.set_defaults(func=_cmd_train_native_v3)

    p_chat = sub.add_parser("chat", help="Run zero-Python C++20 inference with live `libIOReport` mJ/token telemetry")
    p_chat.add_argument("--model", required=True, help="SiliconLLM `.safetensors` directory or MLX repo/path")
    p_chat.add_argument("--prompt", type=str, default=None, help="One-shot prompt (omit for interactive REPL)")
    p_chat.add_argument("--max-tokens", type=int, default=192)
    p_chat.add_argument("--speculative", action=argparse.BooleanOptionalAction, default=True)
    p_chat.add_argument(
        "--power-gear",
        choices=["eco", "balanced", "turbo", "auto"],
        default="auto",
        help="v5.0 silicon power gear: eco (ANE <=3.8W), balanced (Metal 4), turbo (ANE+NAX+AMX), auto",
    )
    p_chat.set_defaults(func=_cmd_chat)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible `/v1/chat/completions` HTTP server with telemetry")
    p_srv.add_argument("--model", required=True)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--tp2", action="store_true", help="Serve across 2x Mac Studio over 3x TB5 (240 Gbps) Silicon3RailRDMA")
    p_srv.add_argument("--peer", default=None, help="Peer Mac Studio SSH alias for --tp2 (default: studio2)")
    p_srv.add_argument(
        "--power-gear",
        choices=["eco", "balanced", "turbo", "auto"],
        default="auto",
        help="v5.0 silicon power gear: eco (ANE <=3.8W), balanced (Metal 4), turbo (ANE+NAX+AMX), auto",
    )

    p_mcp = sub.add_parser("mcp", help="Start JSON-RPC 2.0 `stdio` Model Context Protocol (MCP) server")
    p_mcp.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")

    p_clu = sub.add_parser("cluster", help="Zero-configuration N-node Thunderbolt 5 RDMA mesh discovery & bringup")
    p_clu.add_argument("action", choices=["up", "discover"], default="discover", nargs="?")
    p_clu.add_argument("--name", default="silicon-node", help="Bonjour/mDNS service instance name")
    p_clu.add_argument("--port", type=int, default=34500, help="Coordinator control port")
    p_clu.add_argument("--timeout", type=float, default=1.5, help="mDNS discovery window in seconds")
    p_clu.set_defaults(func=_cmd_cluster)

    p_sz = sub.add_parser("sizing", help="Enterprise Apple Silicon Dedicated AI Hardware Sizing & 3-Year TCO Advisor")
    p_sz.add_argument("--params-b", type=float, default=30.5, help="Model total parameters in billions (e.g. 7.6, 30.5, 70.0)")
    p_sz.add_argument("--users", type=int, default=16, help="Concurrent active users")
    p_sz.add_argument("--context", type=int, default=32768, help="Context window tokens per user")
    p_sz.add_argument("--preset", choices=["ultrafast", "fast", "o1"], default="o1")
    p_sz.add_argument("--min-tps", type=float, default=25.0)
    p_sz.add_argument(
        "--tb5-cables",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Thunderbolt 5 RDMA cables per node pair (1=80 Gbps, 2=160 Gbps, 3=240 Gbps; auto-detects active links if omitted)",
    )
    p_sz.set_defaults(func=_cmd_sizing)

    p_cb = sub.add_parser(
        "crowd-bench",
        add_help=False,
        help="Run crowdsourced Apple Silicon & cluster benchmark + omni-telemetry forensics kit (./crowd_bench.sh)",
    )
    p_cb.set_defaults(func=_cmd_crowd_bench)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args, unknown_args = parser.parse_known_args(argv)
    if args.cmd == "crowd-bench":
        args.bench_args = unknown_args
    elif unknown_args:
        parser.error(f"unrecognized arguments: {' '.join(unknown_args)}")
    if args.cmd == "serve":
        try:
            from server import launch_tp2_http_server, run_http_server
        except ImportError:
            from silicon_llm.server import launch_tp2_http_server, run_http_server
        if getattr(args, "tp2", False):
            launch_tp2_http_server(args.model, host=args.host, port=args.port, peer_ssh=args.peer)
        else:
            run_http_server(args.model, host=args.host, port=args.port)
    elif args.cmd == "mcp":
        try:
            from mcp_server import run_mcp_stdio_server
        except ImportError:
            from silicon_llm.mcp_server import run_mcp_stdio_server
        run_mcp_stdio_server(default_model=args.model)
    else:
        args.func(args)


if __name__ == "__main__":
    main()
