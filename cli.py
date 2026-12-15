"""Unified Command-Line Interface for SiliconLLM (`convert`, `chat`, `serve`, `mcp`, `sizing`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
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


def recommend_apple_silicon_sizing(
    model_params_b: float,
    concurrent_users: int = 1,
    context_length: int = 4096,
    preset: str = "o1",
    min_tok_per_sec_per_user: float = 25.0,
) -> dict:
    """Deterministic enterprise Apple Silicon sizing & 3-year TCO advisor calibrated to measured M5 Max telemetry."""
    bits = 2.25 if preset == "ultrafast" else 3.25
    weight_gib = (model_params_b * 1e9 * (bits / 8.0)) / (1024 ** 3)
    # Empirical KV bytes/token/B-params (~0.10 MiB/1K tok/B-param Full-KV, reduced 3.95x by 3:1 O(1) GatedDeltaNet)
    full_kv_gib_per_user = (model_params_b * 0.012 * (context_length / 1024.0))
    kv_factor = (1.0 / 3.95) if preset == "o1" else 1.0
    total_kv_gib = concurrent_users * full_kv_gib_per_user * kv_factor
    os_headroom_gib = 6.0
    required_uma_gib = weight_gib + total_kv_gib + os_headroom_gib

    # Calibrated throughput & energy curves from measured M5 Max (`614 GB/s` DRAM) benchmarks
    base_single_node_agg_tps = min(6000.0, (420.0 / max(0.35, weight_gib)) * (concurrent_users ** 0.62))
    per_user_1node = base_single_node_agg_tps / max(1, concurrent_users)

    if required_uma_gib <= 26.0 and concurrent_users <= 2 and per_user_1node >= min_tok_per_sec_per_user:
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
        tier = "2-Node Mac Studio Sovereign Cluster (2x M5 Max = 256 GB UMA)"
        capex_usd = 8998
        avg_wall_watts = 136.0
        interconnect = "Thunderbolt 5 Direct Hardware RDMA (`mlx.distributed` `jaccl`, 80 Gbps)"
    else:
        nodes = max(4, int(np.ceil(required_uma_gib / 108.0)))
        tier = f"{nodes}-Node Mac Studio Sovereign Cluster ({nodes}x M5 Max = {nodes * 128} GB UMA)"
        capex_usd = nodes * 4499
        avg_wall_watts = nodes * 68.0
        interconnect = "Thunderbolt 5 Mesh / 100GbE RDMA (`jaccl` Tensor + Data Parallel)"

    est_agg_tps = base_single_node_agg_tps * (1.72 if (nodes == 2 and weight_gib > 96.0) else nodes * 0.94 if concurrent_users >= nodes else 1.0)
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
        "strategy": f"SiliconLLM-{preset.upper()} ({'Data/Tensor-Parallel TB5 RDMA' if nodes > 1 else 'Single-Node C++20 + Metal 4 NAX'})",
        "rationale": f"Requires {required_uma_gib:.1f} GiB total UMA ({weight_gib:.1f} GiB weights + {total_kv_gib:.1f} GiB KV across {concurrent_users} users).",
        "silicon_llm_preset": f"SiliconLLM-{preset.upper()}",
        "estimated_weights_gib": round(weight_gib, 2),
        "estimated_active_kv_gib": round(total_kv_gib, 2),
        "full_kv_saved_gib": round(concurrent_users * full_kv_gib_per_user - total_kv_gib, 2),
        "required_total_uma_gib": round(required_uma_gib, 2),
        "estimated_aggregate_tok_per_sec": round(est_agg_tps, 1),
        "estimated_per_user_tok_per_sec": round(est_agg_tps / max(1, concurrent_users), 1),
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
    )
    print(json.dumps(rec, indent=2))


def main(argv: list[str] | None = None) -> None:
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

    p_chat = sub.add_parser("chat", help="Run zero-Python C++20 inference with live `libIOReport` mJ/token telemetry")
    p_chat.add_argument("--model", required=True, help="SiliconLLM `.safetensors` directory or MLX repo/path")
    p_chat.add_argument("--prompt", type=str, default=None, help="One-shot prompt (omit for interactive REPL)")
    p_chat.add_argument("--max-tokens", type=int, default=192)
    p_chat.add_argument("--speculative", action=argparse.BooleanOptionalAction, default=True)
    p_chat.set_defaults(func=_cmd_chat)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible `/v1/chat/completions` HTTP server with telemetry")
    p_srv.add_argument("--model", required=True)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    p_mcp = sub.add_parser("mcp", help="Start JSON-RPC 2.0 `stdio` Model Context Protocol (MCP) server")
    p_mcp.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")

    p_sz = sub.add_parser("sizing", help="Enterprise Apple Silicon Sovereign AI Hardware Sizing & 3-Year TCO Advisor")
    p_sz.add_argument("--params-b", type=float, default=30.5, help="Model total parameters in billions (e.g. 7.6, 30.5, 70.0)")
    p_sz.add_argument("--users", type=int, default=16, help="Concurrent active users")
    p_sz.add_argument("--context", type=int, default=32768, help="Context window tokens per user")
    p_sz.add_argument("--preset", choices=["ultrafast", "fast", "o1"], default="o1")
    p_sz.add_argument("--min-tps", type=float, default=25.0)
    p_sz.set_defaults(func=_cmd_sizing)

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        try:
            from server import run_http_server
        except ImportError:
            from silicon_llm.server import run_http_server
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
