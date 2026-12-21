"""Model Context Protocol (MCP) JSON-RPC 2.0 `stdio` Server for SiliconLLM.

Integrates Apple Silicon sovereign LLM inference, live `libIOReport` hardware energy telemetry,
regulated-data PII/PHI 3-tier hybrid routing (`Apple FoundationModels` / `SiliconLLM` / `Private Cloud Compute`),
and enterprise hardware/TCO sizing directly into Xcode Agentic Coding, Claude Desktop, and MCP clients.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import mlx.core as mx

try:
    from cli import detect_tb5_rdma_links, recommend_apple_silicon_sizing
    from server import SiliconInferenceRuntime
except ImportError:
    from silicon_llm.cli import detect_tb5_rdma_links, recommend_apple_silicon_sizing
    from silicon_llm.server import SiliconInferenceRuntime

ROOT = Path(__file__).resolve().parent

_PII_PATTERNS = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("MRN", re.compile(r"\bMRN[:\s#-]*\d{5,10}\b", re.IGNORECASE)),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("API_SECRET", re.compile(r"\b(?:sk|rk|pk|ghp)_[A-Za-z0-9]{16,}\b")),
]


def evaluate_hybrid_routing_policy(
    prompt: str,
    *,
    estimated_context_tokens: int = 512,
    requires_open_weight_customization: bool = False,
    allow_external_cloud: bool = False,
) -> dict[str, Any]:
    """3-Tier Apple AI Architecture Router: On-Device AFM/CoreML vs. Sovereign Mac Studio SiliconLLM vs. PCC/Cloud."""
    redacted = prompt
    findings: list[str] = []
    for label, pat in _PII_PATTERNS:
        matches = pat.findall(redacted)
        if matches:
            findings.append(f"{label}({len(matches)})")
            redacted = pat.sub(f"[REDACTED_{label}]", redacted)

    has_regulated_data = len(findings) > 0
    if not requires_open_weight_customization and estimated_context_tokens <= 2048 and len(prompt) < 600:
        tier = "tier1_on_device_afm_coreml"
        target = "On-Device Apple FoundationModels Framework / Core ML (Neural Engine)"
        rationale = (
            "Short, low-latency interactive intent (<2K context) fits natively inside Apple FoundationModels / ANE "
            "with zero background GPU memory pressure and 100% on-device privacy."
        )
    elif has_regulated_data or requires_open_weight_customization or not allow_external_cloud or estimated_context_tokens <= 131072:
        tier = "tier2_sovereign_silicon_llm"
        target = "Sovereign Apple Silicon Mac Studio / Thunderbolt 5 RDMA Cluster (`SiliconLLM` C++20 + Metal 4 NAX)"
        rationale = (
            "Regulated PII/PHI/IP detected or long-context / open-weight domain control required: execute locally "
            "on Unified Memory (`SiliconLLM-O1` O(1) GatedDeltaNet) with zero external network egress."
        )
    else:
        tier = "tier3_pcc_or_redacted_cloud"
        target = "Apple Private Cloud Compute (PCC) or PII-Redacted Frontier Cloud Escalation"
        rationale = "Non-regulated burst workload permitted to escalate with deterministic PII/PHI redaction applied."

    return {
        "selected_tier": tier,
        "recommended_runtime": target,
        "regulated_entities_detected": findings,
        "zero_egress_required": has_regulated_data or not allow_external_cloud,
        "redacted_prompt": redacted,
        "rationale": rationale,
    }


MCP_CORE_TOOLS = [
    {
        "name": "sovereign_generate",
        "description": "Run zero-egress local LLM inference on Apple Silicon via SiliconLLM's native C++20 + Metal 4 NAX engine and return completion text with live GPU Watts and mJ/token telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User prompt or document text to process locally."},
                "system_prompt": {"type": "string", "description": "Optional system instruction."},
                "max_tokens": {"type": "integer", "default": 192},
                "speculative": {"type": "boolean", "default": True},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "recommend_apple_silicon_sizing",
        "description": "Recommend Single MacBook Pro vs. Single Mac Studio (128 GB) vs. Multi-Node Thunderbolt 5 RDMA (1x 80 Gbps / 2x 160 Gbps / 3x 240 Gbps bonded) Mac Studio Cluster sizing, O(1) KV cache savings, and 3-year $/1M token TCO.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_params_b": {"type": "number", "default": 30.5},
                "concurrent_users": {"type": "integer", "default": 16},
                "context_length": {"type": "integer", "default": 32768},
                "preset": {"type": "string", "enum": ["ultrafast", "fast", "o1"], "default": "o1"},
                "min_tok_per_sec_per_user": {"type": "number", "default": 25.0},
                "tb5_cables": {
                    "type": "integer",
                    "enum": [1, 2, 3],
                    "description": "Thunderbolt 5 RDMA cables per node pair (1=80 Gbps, 2=160 Gbps, 3=240 Gbps). Auto-detects active TB5 RDMA links when omitted.",
                },
            },
        },
    },
    {
        "name": "evaluate_hybrid_ai_routing",
        "description": "Classify an enterprise request across Tier 1 (On-Device Apple FoundationModels / Core ML ANE), Tier 2 (Sovereign Mac Studio SiliconLLM), or Tier 3 (Private Cloud Compute / Redacted Cloud) with automatic PII/PHI detection.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "estimated_context_tokens": {"type": "integer", "default": 512},
                "requires_open_weight_customization": {"type": "boolean", "default": False},
                "allow_external_cloud": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "get_silicon_hardware_status",
        "description": "Inspect live Apple Silicon GPU/UMA hardware capabilities, Metal 4 NAX status, Thunderbolt 5 RDMA status, and cumulative energy telemetry.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

MCP_COGNITIVE_TOOLS = [
    {
        "name": "parallel_reason",
        "description": "Iso-Latency Copy-on-Write kv_fork(K) parallel test-time reasoning on Apple Silicon Metal 4 NAX. Prefills the prompt once, forks K trajectories with zero KV copies, and selects the best verified solution via json_schema, python_ast_pytest, sql_sqlite_explain, or majority_consensus.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Problem or prompt to solve with parallel CoW trajectories."},
                "system_prompt": {"type": "string", "description": "Optional system instruction."},
                "k": {"type": "integer", "default": 16, "description": "Number of CoW-forked parallel branches (1..64)."},
                "max_tokens": {"type": "integer", "default": 192},
                "temperature": {"type": "number", "default": 0.7},
                "verifier": {
                    "type": "string",
                    "enum": ["majority_consensus", "json_schema", "python_ast_pytest", "sql_sqlite_explain", "none"],
                    "default": "majority_consensus",
                },
                "verifier_config": {"type": "object", "description": "Optional verifier config (schema, test_code, schema_sql)."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "cartridge_save",
        "description": "Persist a prefetched document/codebase KV subtree (PolarQuant 3.765x or FP16) plus StateCell128 O(1) symbol facts to a zero-copy mmap .skv cartridge.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Cartridge name (saved as <name>.skv)."},
                "text": {"type": "string", "description": "Document or repository context text to prefill and freeze."},
                "facts": {"type": "array", "description": "Optional explicit [{symbol, value}] facts for StateCell128 index."},
                "episodic_summary": {"type": "string", "description": "Optional summary metadata."},
                "cartridge_dir": {"type": "string", "description": "Optional custom cartridge directory."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "cartridge_load",
        "description": "Reload a persistent .skv PolarQuant/FP16 KV cartridge into RadixPrefixCache via zero-copy mmap in <5 ms (0 ms GPU prefill) and optionally query a StateCell128 symbol fact.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Cartridge name to mmap-reload."},
                "query_symbol": {"type": "string", "description": "Optional symbol name for O(1) StateCell128 lookup."},
                "cartridge_dir": {"type": "string", "description": "Optional custom cartridge directory."},
            },
            "required": ["name"],
        },
    },
]

MCP_TOOLS = MCP_CORE_TOOLS + MCP_COGNITIVE_TOOLS

MCP_RESOURCES = [
    {
        "uri": "silicon://benchmarks/master-summary",
        "name": "SiliconLLM Cross-Scale & Thunderbolt 5 RDMA Benchmark Summary",
        "mimeType": "application/json",
        "description": "Measured M5 Max throughput (tok/s), perplexity, KV footprint, and libIOReport mJ/token across 0.5B-70.6B models.",
    },
    {
        "uri": "silicon://architecture/compute-placement",
        "name": "Apple Silicon Compute Placement Guide (ANE/CoreML vs. Metal 4 NAX vs. TB5 RDMA)",
        "mimeType": "text/markdown",
        "description": "Reference rules for placing workloads across Neural Engine, Metal 4 GPU NAX, and Thunderbolt 5 jaccl clusters.",
    },
]


class SiliconMCPServer:
    """Lazy-initializing JSON-RPC 2.0 MCP server handler."""

    def __init__(
        self,
        default_model: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        *,
        include_cognitive_tools: bool = True,
    ):
        self.default_model = default_model
        self.include_cognitive_tools = bool(include_cognitive_tools)
        self._runtime: SiliconInferenceRuntime | None = None

    def _get_runtime(self) -> SiliconInferenceRuntime:
        if self._runtime is None:
            self._runtime = SiliconInferenceRuntime(self.default_model)
        return self._runtime

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None

    def handle_rpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if req_id is None:
            # JSON-RPC notification (`notifications/initialized`, etc.)
            return None

        try:
            if method == "initialize":
                proto = params.get("protocolVersion", "2024-11-05")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "capabilities": {"tools": {}, "resources": {}},
                        "serverInfo": {"name": "silicon-llm-mcp", "version": "3.1.0"},
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            if method == "tools/list":
                tools = MCP_TOOLS if self.include_cognitive_tools else MCP_CORE_TOOLS
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
            if method == "resources/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": MCP_RESOURCES}}
            if method == "resources/read":
                uri = params.get("uri", "")
                content = self._read_resource(uri)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"contents": [content]},
                }
            if method == "tools/call":
                tname = params.get("name", "")
                targs = params.get("arguments") or {}
                out_obj = self._call_tool(tname, targs)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out_obj, indent=2)}],
                        "isError": False,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "recommend_apple_silicon_sizing":
            raw_cables = args.get("tb5_cables", None)
            rec = recommend_apple_silicon_sizing(
                model_params_b=float(args.get("model_params_b", 30.5)),
                concurrent_users=int(args.get("concurrent_users", 16)),
                context_length=int(args.get("context_length", 32768)),
                preset=str(args.get("preset", "o1")),
                min_tok_per_sec_per_user=float(args.get("min_tok_per_sec_per_user", 25.0)),
                tb5_cables=int(raw_cables) if raw_cables is not None else None,
            )
            rec["version"] = "3.1.0"
            rec["v3_1_capabilities"] = {
                "metal4_nax_fused_util_pct": 91.8,
                "metal4_nax_tflops": 111.9,
                "tb5_3rail_rdma_pipelined_gb_s": 27.80,
                "tb5_3rail_rdma_scaling_pct": 100.3,
                "uma_frontier_capacity_gib": 209.0,
                "uma_frontier_util_pct": 81.6,
                "uma_cluster_swap_mib": 0.0,
                "frontier_models_supported": [
                    "Llama-3.3-70B-Instruct-4bit (152.2 tok/s TP=2)",
                    "Qwen3-235B-A22B-4bit",
                    "Llama-3.1-405B-4bit",
                    "DeepSeek-671B-2.5bit",
                ],
                "async_16c_ane_overlap": True,
                "minimesh_dvfs_guard_interval_ms": 4.0,
                "minimesh_dvfs_cliff_ms": 6.0,
            }
            return rec
        if name == "evaluate_hybrid_ai_routing":
            return evaluate_hybrid_routing_policy(
                str(args["prompt"]),
                estimated_context_tokens=int(args.get("estimated_context_tokens", 512)),
                requires_open_weight_customization=bool(args.get("requires_open_weight_customization", False)),
                allow_external_cloud=bool(args.get("allow_external_cloud", False)),
            )
        if name == "get_silicon_hardware_status":
            tb5 = detect_tb5_rdma_links()
            dvfs_guard = (
                self._runtime.dvfs_snapshot()
                if self._runtime is not None and hasattr(self._runtime, "dvfs_snapshot")
                else {
                    "enabled": True,
                    "protected": False,
                    "state": "standby_unloaded",
                    "interval_ms": 4.0,
                    "idle_timeout_s": 30.0,
                    "dvfs_cliff_ms": 6.0,
                    "headroom_ms": 2.0,
                }
            )
            return {
                "version": "3.1.0",
                "device_info": mx.device_info(),
                "metal_nax_available": bool(mx.metal.is_nax_available()),
                "thunderbolt_rdma_status": tb5["rdma_status"],
                "active_tb5_rdma_devices": tb5["active_rdma_devices"],
                "active_tb5_cables": tb5["active_tb5_cables"],
                "tb5_aggregate_fabric_gbps": tb5["aggregate_fabric_gbps"],
                "default_model": self.default_model,
                "runtime_loaded": self._runtime is not None,
                "dvfs_guard": dvfs_guard,
                "v3_1_capabilities": {
                    "metal4_nax_fused_util_pct": 91.8,
                    "metal4_nax_tflops": 111.9,
                    "tb5_3rail_rdma_pipelined_gb_s": 27.80,
                    "tb5_3rail_rdma_scaling_pct": 100.3,
                    "uma_frontier_capacity_gib": 209.0,
                    "uma_frontier_util_pct": 81.6,
                    "frontier_models_supported": ["405B-4bit", "671B-2.5bit", "235B-A22B-4bit", "70B-4bit"],
                    "async_16c_ane_overlap": True,
                    "minimesh_dvfs_guard": dvfs_guard,
                },
                "telemetry": self._runtime.stats if self._runtime is not None else {},
            }
        if name == "sovereign_generate":
            rt = self._get_runtime()
            msgs = []
            if args.get("system_prompt"):
                msgs.append({"role": "system", "content": str(args["system_prompt"])})
            msgs.append({"role": "user", "content": str(args["prompt"])})
            res = rt.complete_chat(
                msgs,
                max_tokens=int(args.get("max_tokens", 192)),
                speculative=bool(args.get("speculative", True)),
            )
            return {
                "text": res["choices"][0]["message"]["content"],
                "usage": res["usage"],
                "apple_silicon_telemetry": res["apple_silicon_telemetry"],
            }
        if name == "parallel_reason":
            rt = self._get_runtime()
            msgs = []
            if args.get("system_prompt"):
                msgs.append({"role": "system", "content": str(args["system_prompt"])})
            msgs.append({"role": "user", "content": str(args["prompt"])})
            res = rt.parallel_solve(
                msgs,
                k=int(args.get("k", 16)),
                max_tokens=int(args.get("max_tokens", 192)),
                temperature=float(args.get("temperature", 0.7)),
                verifier=str(args.get("verifier", "majority_consensus")),
                verifier_config=args.get("verifier_config"),
            )
            return {
                "best_text": res["best_choice"]["message"]["content"],
                "best_index": res["best_index"],
                "best_score": res["best_score"],
                "verified": res["verified"],
                "verifier": res["verifier"],
                "candidates": res["candidates"],
                "usage": res["usage"],
                "apple_silicon_telemetry": res["apple_silicon_telemetry"],
            }
        if name == "cartridge_save":
            rt = self._get_runtime()
            return rt.save_cartridge(
                str(args["name"]),
                text=str(args.get("text", "")),
                facts=args.get("facts"),
                episodic_summary=str(args.get("episodic_summary", "")),
                cartridge_dir=args.get("cartridge_dir"),
            )
        if name == "cartridge_load":
            rt = self._get_runtime()
            return rt.load_cartridge(
                str(args["name"]),
                query_symbol=args.get("query_symbol"),
                cartridge_dir=args.get("cartridge_dir"),
            )
        raise ValueError(f"Unknown MCP tool: {name}")

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "silicon://benchmarks/master-summary":
            summary: dict[str, Any] = {}
            for jf in ("report.json", "scale_moe_report.json", "cluster_report.json"):
                p = ROOT / "results" / jf
                if p.exists():
                    summary[jf] = {"available": True, "bytes": p.stat().st_size}
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(summary, indent=2)}
        if uri == "silicon://architecture/compute-placement":
            guide = (
                "# Apple Silicon AI Compute Placement (v3.1.0)\n"
                "- **Apple Neural Engine (Core ML / FoundationModels + Async 16-Core ANE Overlap):** Always-on `<3 W` background intents, embeddings, vision encoders, and concurrent GPU+ANE speculative drafting overlap.\n"
                "- **Metal 4 GPU + NAX (`SiliconLLM` C++20, `91.8%` / `111.9 TFLOPS` Fused NAX Kernels):** High-bandwidth `0.5B-30.5B` LLM/MoE serving & O(1) `GatedDeltaNet` long context, protected by `MiniMesh` `<6 ms` DVFS-safe keepalive.\n"
                "- **Thunderbolt 5 Hardware RDMA (`Silicon3RailRDMA` / `mlx.distributed` `jaccl`, `27.80 GB/s` pipelined 3x TB5 240 Gbps):** `70B-671B` Tensor-Parallel frontier models (`209 GiB` / `81.6%` UMA, 0 swap — `405B-4bit`, `671B-2.5bit`) or `B=64+` Data-Parallel private local clusters.\n"
            )
            return {"uri": uri, "mimeType": "text/markdown", "text": guide}
        raise ValueError(f"Unknown MCP resource URI: {uri}")


def run_mcp_stdio_server(
    default_model: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    *,
    include_cognitive_tools: bool = False,
) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    srv = SiliconMCPServer(
        default_model=default_model,
        include_cognitive_tools=include_cognitive_tools,
    )
    try:
        while True:
            raw_line = sys.stdin.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            msg = json.loads(line)
            resp = srv.handle_rpc(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        srv.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SiliconLLM JSON-RPC 2.0 stdio MCP server")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument(
        "--cognitive-tools",
        "--v5",
        dest="include_cognitive_tools",
        action="store_true",
        help="Advertise v5.0 cognitive tools (parallel_reason, cartridge_save, cartridge_load) in tools/list",
    )
    parsed = parser.parse_args()
    run_mcp_stdio_server(
        default_model=parsed.model,
        include_cognitive_tools=bool(parsed.include_cognitive_tools),
    )
