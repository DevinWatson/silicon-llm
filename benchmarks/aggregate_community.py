#!/usr/bin/env python3
"""Maintainer Triage, CI Validator, Bottleneck Miner & Community Leaderboard Builder.

Zero external dependencies (stdlib only) so it runs cleanly in GitHub Actions (`ubuntu-latest`)
and on any Apple Silicon Mac:
  - Scans `community_results/submissions/*.json`
  - Extracts fenced ```json blocks from GitHub Issue Markdown bodies (`--from-issue-md`)
  - Validates Schema v1 + strict Zero-PII / IP / Path / MAC / Serial compliance (`--validate-only`)
  - Verifies cross-chip (M1..M5) SHA-256 greedy parity
  - Mines Top Optimization Opportunities (low DRAM roofline, DVFS throttling, low GPU residency,
    or cases where stock `mlx_lm` beat `SiliconLLM`)
  - Generates `community_results/LEADERBOARD.md`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUBMISSIONS_DIR = ROOT / "community_results" / "submissions"
DEFAULT_LEADERBOARD_PATH = ROOT / "community_results" / "LEADERBOARD.md"

_RE_USERS_PATH = re.compile(r"/(?:Users|home)/[^\s/\"',;:\])}>]+")
_RE_PRIVATE_IP = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3})\b"
)
_RE_MAC_ADDR = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")
_RE_SERIAL_KV = re.compile(r"(?i)(serial(?:\s*number)?|IOPlatformSerialNumber)\s*[:=]\s*['\"]?[A-Z0-9]{8,14}['\"]?")
_RE_JSON_FENCE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_from_issue_md(md_text: str) -> list[dict[str, Any]]:
    """Extract all valid JSON submission blocks from a GitHub Issue Markdown body."""
    extracted: list[dict[str, Any]] = []
    for match in _RE_JSON_FENCE.finditer(md_text):
        raw = match.group(1)
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "hardware" in obj and "results" in obj:
                extracted.append(obj)
        except json.JSONDecodeError:
            continue
    return extracted


def validate_submission(bundle: dict[str, Any], raw_text: str | None = None) -> list[str]:
    """Validate Schema v1 fields and strict zero-PII compliance. Returns list of errors."""
    errors: list[str] = []
    if not isinstance(bundle, dict):
        return ["Top-level JSON must be an object"]

    if str(bundle.get("schema_version", "")) != "1.0":
        errors.append(f"Unsupported or missing schema_version: {bundle.get('schema_version')!r} (expected '1.0')")

    for key in ("submission_id", "timestamp_utc", "hardware", "cluster", "microprofile", "results"):
        if key not in bundle:
            errors.append(f"Missing required top-level key: {key}")

    hw = bundle.get("hardware")
    if isinstance(hw, dict):
        for hkey in ("chip_brand", "chip_family", "ram_gib", "macos_version"):
            if hkey not in hw:
                errors.append(f"Missing required hardware.{hkey}")
    else:
        errors.append("hardware must be a JSON object")

    cluster = bundle.get("cluster")
    if isinstance(cluster, dict):
        if int(cluster.get("node_count", 0)) < 1:
            errors.append("cluster.node_count must be >= 1")
    else:
        errors.append("cluster must be a JSON object")

    if not isinstance(bundle.get("results"), list):
        errors.append("results must be a JSON list")

    text = raw_text if raw_text is not None else json.dumps(bundle)
    if _RE_USERS_PATH.search(text):
        errors.append("PII violation: found unredacted /Users/<name> or /home/<name> path")
    if _RE_PRIVATE_IP.search(text):
        errors.append("PII violation: found unredacted private/LAN/link-local IPv4 address")
    if _RE_MAC_ADDR.search(text):
        errors.append("PII violation: found unredacted MAC address")
    if _RE_SERIAL_KV.search(text):
        errors.append("PII violation: found unredacted hardware serial")
    return errors


def check_cross_chip_parity(submissions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Verify greedy SHA-256 parity across chips for identical (model_id, workload, engine)."""
    groups: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for sub in submissions:
        chip = sub.get("hardware", {}).get("chip_brand", "Unknown")
        for r in sub.get("results", []):
            if r.get("status") != "PASS":
                continue
            sha = str(r.get("output_sha256_prefix", "")).strip()
            if not sha:
                continue
            key = (str(r.get("model_id", "")), str(r.get("workload", "")))
            groups[key][sha].append(f"{chip} ({r.get('engine')})")

    report: list[dict[str, Any]] = []
    for (model_id, workload), sha_map in sorted(groups.items()):
        report.append(
            {
                "model_id": model_id,
                "workload": workload,
                "unique_hashes": len(sha_map),
                "parity_ok": len(sha_map) == 1,
                "hashes": {h: sorted(set(v)) for h, v in sha_map.items()},
            }
        )
    return report


def mine_optimization_opportunities(submissions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify high-leverage optimization opportunities across all community submissions."""
    opps: list[dict[str, Any]] = []

    for sub in submissions:
        hw = sub.get("hardware", {})
        chip = f"{hw.get('chip_brand', 'Unknown')} ({hw.get('ram_gib', 0)} GiB)"
        results = [r for r in sub.get("results", []) if r.get("status") == "PASS"]

        # Group by (model_id, workload) to compare SiliconLLM vs mlx_lm
        by_mw: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in results:
            by_mw[(str(r.get("model_id")), str(r.get("workload")))].append(r)

            dram_pct = float(r.get("dram_roofline_pct", 0.0))
            dvfs_pct = float(r.get("dvfs_clock_retention_pct", 0.0))
            res_pct = float(r.get("gpu_active_residency_pct", 0.0))
            cltm_pct = float(r.get("gpu_thermal_throttled_pct", 0.0))
            comp_d = int(r.get("compressions_delta", 0))
            decomp_d = int(r.get("decompressions_delta", 0))
            disk_r = float(r.get("disk_read_mib_delta", 0.0))
            recov = int(r.get("ioaccel_recovery_delta", 0))
            mlx_mem = r.get("mlx_memory") or {}
            cache_frag = float(mlx_mem.get("cache_fragmentation_pct", 0.0))
            cache_mib = float(mlx_mem.get("cache_mib", 0.0))

            if recov > 0:
                opps.append(
                    {
                        "category": "IOACCEL_RECOVERY_DETECTED",
                        "severity": "HIGH",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"IOAccelerator recoveryCount increased by {recov} (GPU command buffer hang/reset)",
                    }
                )
            if cltm_pct > 2.0:
                opps.append(
                    {
                        "category": "CLTM_THERMAL_THROTTLE",
                        "severity": "HIGH",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"GPU CLTM thermal throttling active for {cltm_pct:.1f}% of run",
                    }
                )
            if comp_d > 500 or decomp_d > 500:
                opps.append(
                    {
                        "category": "WKDM_MEMORY_COMPRESSION_ACTIVE",
                        "severity": "HIGH",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"WKdm compressor active ({comp_d} compressions, {decomp_d} decompressions) stealing DRAM BW",
                    }
                )
            if disk_r > 64.0:
                opps.append(
                    {
                        "category": "COLD_DISK_PAGEIN",
                        "severity": "MEDIUM",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"Cold NVMe page-in during timed run ({disk_r:.1f} MiB read)",
                    }
                )
            if cache_frag > 45.0 and cache_mib > 256.0:
                opps.append(
                    {
                        "category": "METAL_CACHE_FRAGMENTATION",
                        "severity": "MEDIUM",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"MLX Metal cache bloat ({cache_mib:.1f} MiB, {cache_frag:.1f}% of active+cache)",
                    }
                )

            if 0.0 < dram_pct < 75.0:
                opps.append(
                    {
                        "category": "LOW_DRAM_ROOFLINE",
                        "severity": "HIGH" if dram_pct < 55.0 else "MEDIUM",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"DRAM roofline at {dram_pct:.1f}% (<75% target; {r.get('decode_tok_s', 0):.1f} tok/s)",
                    }
                )
            if 0.0 < dvfs_pct < 88.0:
                opps.append(
                    {
                        "category": "DVFS_THROTTLING",
                        "severity": "HIGH",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"GPU DVFS clock retention at {dvfs_pct:.1f}% (<88% target)",
                    }
                )
            if 0.0 < res_pct < 92.0:
                opps.append(
                    {
                        "category": "LOW_GPU_RESIDENCY",
                        "severity": "MEDIUM",
                        "chip": chip,
                        "model_id": r["model_id"],
                        "engine": r["engine"],
                        "workload": r["workload"],
                        "detail": f"GPU active residency at {res_pct:.1f}% (<92% target — dispatch gap)",
                    }
                )

        for (model_id, workload), rows in by_mw.items():
            mlx_rows = [r for r in rows if r.get("engine") == "mlx_lm"]
            si_rows = [r for r in rows if str(r.get("engine", "")).startswith("siliconllm_")]
            if mlx_rows and si_rows:
                mlx_best = max(float(r.get("decode_tok_s", 0.0)) for r in mlx_rows)
                si_best_row = max(si_rows, key=lambda r: float(r.get("decode_tok_s", 0.0)))
                si_best = float(si_best_row.get("decode_tok_s", 0.0))
                if mlx_best > si_best * 1.01:
                    gap_pct = ((mlx_best - si_best) / max(1e-6, mlx_best)) * 100.0
                    opps.append(
                        {
                            "category": "MLX_LM_FASTER_THAN_SILICONLLM",
                            "severity": "HIGH",
                            "chip": chip,
                            "model_id": model_id,
                            "engine": si_best_row["engine"],
                            "workload": workload,
                            "detail": f"stock mlx_lm ({mlx_best:.1f} tok/s) beat best SiliconLLM ({si_best:.1f} tok/s, -{gap_pct:.1f}%)",
                        }
                    )
    return opps


def render_leaderboard(
    submissions: list[dict[str, Any]],
    parity: list[dict[str, Any]],
    opportunities: list[dict[str, Any]],
) -> str:
    """Render community_results/LEADERBOARD.md."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# SiliconLLM Apple Silicon Community Leaderboard & Optimization Radar",
        "",
        f"> Auto-generated by `benchmarks/aggregate_community.py` · `{len(submissions)}` verified submissions · Updated `{now}`",
        "",
        "## 1. Empirical Apple Silicon Roofline Matrix",
        "",
        "| Chip / Cluster | UMA (GiB) | macOS | DRAM BW (GB/s) | SLC BW (GB/s) | FP16 (TF) | Q4 (TF) | Ridge (F/B) | Dispatch (µs) | Load GPU (W) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if submissions:
        for sub in sorted(
            submissions,
            key=lambda s: float(s.get("microprofile", {}).get("dram_streaming_bw_gbs", 0.0)),
            reverse=True,
        ):
            hw = sub["hardware"]
            cl = sub["cluster"]
            mp = sub.get("microprofile", {})
            label = f"`{hw['chip_brand']}` ({cl['node_count']}N)"
            if mp.get("available"):
                lines.append(
                    f"| {label} | {cl['total_cluster_ram_gib']} | {hw['macos_version']} "
                    f"| **{mp.get('dram_streaming_bw_gbs', 0)}** | {mp.get('slc_hot_bw_gbs', 0)} ({mp.get('slc_multiplier', 0)}x) "
                    f"| {mp.get('fp16_gemm_tflops', 0)} | {mp.get('q4_matmul_tflops', 0)} "
                    f"| {mp.get('empirical_ridge_point_flops_per_byte', 0)} "
                    f"| {mp.get('metal_dispatch_floor_us', 0)} | {mp.get('load_gpu_watts', 0)} |"
                )
            else:
                lines.append(f"| {label} | {cl['total_cluster_ram_gib']} | {hw['macos_version']} | — | — | — | — | — | — | — |")
    else:
        lines.append("| *(No submissions yet — run `./crowd_bench.sh --submit-pr` to be first!)* | — | — | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## 2. Top Decode Throughput by Chip & Model",
            "",
            "| Chip | Model | Engine | Workload | Decode tok/s | Prefill tok/s | DRAM Roofline % | mJ/tok (GPU) | Diagnosis |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    perf_rows: list[tuple[float, str]] = []
    for sub in submissions:
        chip = sub["hardware"]["chip_brand"]
        for r in sub.get("results", []):
            if r.get("status") != "PASS":
                continue
            dec = float(r.get("decode_tok_s", 0.0))
            perf_rows.append(
                (
                    dec,
                    f"| `{chip}` | `{r['model_id']}` | `{r['engine']}` | `{r['workload']}` "
                    f"| **{dec:.1f}** | {float(r.get('prefill_tok_s', 0.0)):.1f} "
                    f"| {float(r.get('dram_roofline_pct', 0.0)):.1f}% "
                    f"| {float(r.get('gpu_mj_per_tok', 0.0)):.1f} "
                    f"| `{r.get('bottleneck_diagnosis', '')}` |",
                )
            )
    if perf_rows:
        for _, row_md in sorted(perf_rows, key=lambda x: x[0], reverse=True):
            lines.append(row_md)
    else:
        lines.append("| *(No benchmark rows yet)* | — | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## 3. Top Optimization Opportunities (Maintainer Triage)",
            "",
        ]
    )
    if opportunities:
        lines.extend(
            [
                "| Severity | Category | Chip | Model | Engine | Detail |",
                "|---|---|---|---|---|---|",
            ]
        )
        for opp in opportunities:
            lines.append(
                f"| **{opp['severity']}** | `{opp['category']}` | `{opp['chip']}` "
                f"| `{opp['model_id']}` | `{opp['engine']}` | {opp['detail']} |"
            )
    else:
        lines.append("- No optimization gaps flagged across current submissions.")

    lines.extend(
        [
            "",
            "## 4. Cross-Chip Greedy SHA-256 Parity Audit",
            "",
        ]
    )
    if parity:
        lines.extend(["| Model | Workload | Unique Hashes | Parity |", "|---|---|---:|---|"])
        for p in parity:
            status = "PASS (Bit-Exact)" if p["parity_ok"] else "DIVERGENCE"
            lines.append(f"| `{p['model_id']}` | `{p['workload']}` | {p['unique_hashes']} | **{status}** |")
    else:
        lines.append("- No SHA-256 hashes recorded yet.")

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate & aggregate SiliconLLM community benchmark submissions")
    p.add_argument("--submissions-dir", type=str, default=str(DEFAULT_SUBMISSIONS_DIR))
    p.add_argument("--from-issue-md", type=str, default="", help="Optional GitHub Issue Markdown file to parse")
    p.add_argument("--output", type=str, default=str(DEFAULT_LEADERBOARD_PATH))
    p.add_argument("--validate-only", action="store_true", help="Validate schema & zero-PII only (CI mode)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sub_dir = Path(args.submissions_dir)

    submissions: list[dict[str, Any]] = []
    all_errors: list[str] = []

    if sub_dir.exists():
        for jpath in sorted(sub_dir.glob("*.json")):
            raw = jpath.read_text(encoding="utf-8")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                all_errors.append(f"{jpath.name}: invalid JSON ({exc})")
                continue
            errs = validate_submission(data, raw_text=raw)
            if errs:
                for e in errs:
                    all_errors.append(f"{jpath.name}: {e}")
            else:
                submissions.append(data)

    if args.from_issue_md:
        issue_path = Path(args.from_issue_md)
        if not issue_path.exists():
            print(f"[ERROR] Issue Markdown file not found: {issue_path}", file=sys.stderr)
            return 1
        md_text = issue_path.read_text(encoding="utf-8")
        extracted = extract_json_from_issue_md(md_text)
        if not extracted:
            all_errors.append(f"{issue_path.name}: no valid ```json submission blocks found")
        for idx, data in enumerate(extracted):
            errs = validate_submission(data)
            if errs:
                for e in errs:
                    all_errors.append(f"{issue_path.name}[{idx}]: {e}")
            else:
                submissions.append(data)

    if all_errors:
        print(f"[FAIL] Found {len(all_errors)} validation error(s):", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[OK] Validated {len(submissions)} community submission(s) with 0 schema/PII errors.")
    if args.validate_only:
        return 0

    parity = check_cross_chip_parity(submissions)
    opps = mine_optimization_opportunities(submissions)
    lb_md = render_leaderboard(submissions, parity, opps)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(lb_md, encoding="utf-8")
    print(f"[OK] Wrote leaderboard to {out_path} ({len(opps)} optimization opportunity/ies flagged).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
