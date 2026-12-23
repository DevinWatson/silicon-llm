"""Unit & Integration Tests for the SiliconLLM Crowdsourced Benchmark & Profiling Kit."""
from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import aggregate_community as agg  # noqa: E402
import community_bench as cb  # noqa: E402
import forensics_profiler as fp  # noqa: E402
import telemetry_wrap as tw  # noqa: E402


class TestCommunityBench(unittest.TestCase):
    def test_hardware_fingerprint_and_microprofile_live(self) -> None:
        hw = cb.collect_hardware_fingerprint()
        self.assertIn("chip_brand", hw)
        self.assertIn("chip_family", hw)
        self.assertIn("chip_slug", hw)
        self.assertGreater(hw["ram_gib"], 0.0)
        self.assertEqual(hw["arch"], "arm64")
        self.assertIn("native_build_caps", hw)

        mp = cb.run_silicon_microprofile(ram_gib=hw["ram_gib"])
        self.assertTrue(mp["available"], f"Microprofile unavailable: {mp}")
        self.assertGreater(mp["dram_streaming_bw_gbs"], 10.0)
        self.assertGreater(mp["slc_hot_bw_gbs"], 10.0)
        self.assertGreater(mp["fp16_gemm_tflops"], 0.5)
        self.assertGreater(mp["empirical_ridge_point_flops_per_byte"], 0.0)
        self.assertGreater(mp["metal_dispatch_floor_us"], 0.0)
        self.assertGreaterEqual(mp["dvfs_idle_wake_us"], 0.0)
        self.assertLess(mp["elapsed_sec"], 10.0)

    def test_strict_pii_scrubber_and_auditor(self) -> None:
        user = getpass.getuser()
        host = socket.gethostname()
        fake_tokens = {
            "username": user,
            "hostname": host,
            "short_host": host.split(".")[0],
            "serial": "C02FAKE12345",
        }
        dirty = {
            "path": f"/Users/{user}/Desktop/secret_project",
            "host_note": f"Ran on {host} with peer mini2.local",
            "ips": "192.168.1.42 and 10.0.4.99 and 169.254.12.34",
            "mac": "aa:bb:cc:dd:ee:ff",
            "serial": "IOPlatformSerialNumber = C02FAKE12345",
            "clean_chip": "Apple M5 Max",
        }
        raw_dirty = json.dumps(dirty)
        dirty_violations = cb.audit_pii(raw_dirty, peer_hosts=["mini2.local"], pii_tokens=fake_tokens)
        self.assertGreaterEqual(len(dirty_violations), 5)

        cleaned = cb.scrub_pii(dirty, peer_hosts=["mini2.local"], pii_tokens=fake_tokens)
        raw_clean = json.dumps(cleaned)
        clean_violations = cb.audit_pii(raw_clean, peer_hosts=["mini2.local"], pii_tokens=fake_tokens)
        self.assertEqual(clean_violations, [], f"Unexpected PII remaining: {clean_violations} in {raw_clean}")
        self.assertIn("<HOME>", cleaned["path"])
        self.assertIn("node_1", cleaned["host_note"])
        self.assertNotIn("192.168.1.42", cleaned["ips"])
        self.assertNotIn("10.0.4.99", cleaned["ips"])
        self.assertNotIn("169.254.12.34", cleaned["ips"])
        self.assertNotIn("aa:bb:cc:dd:ee:ff", cleaned["mac"])
        self.assertNotIn("C02FAKE12345", cleaned["serial"])
        self.assertEqual(cleaned["clean_chip"], "Apple M5 Max")

    def test_bottleneck_classifier(self) -> None:
        self.assertTrue(
            cb.diagnose_bottleneck({"swapouts_delta": 12, "dram_roofline_pct": 90.0}).startswith("SWAP_PRESSURE")
        )
        self.assertTrue(
            cb.diagnose_bottleneck({"swapouts_delta": 0, "dvfs_clock_retention_pct": 76.0}).startswith("DVFS_THROTTLED")
        )
        self.assertTrue(
            cb.diagnose_bottleneck(
                {"swapouts_delta": 0, "dvfs_clock_retention_pct": 98.0, "gpu_active_residency_pct": 84.0}
            ).startswith("DISPATCH_GAP_LOW_RESIDENCY")
        )
        self.assertTrue(
            cb.diagnose_bottleneck(
                {
                    "swapouts_delta": 0,
                    "dvfs_clock_retention_pct": 99.0,
                    "gpu_active_residency_pct": 97.0,
                    "dram_roofline_pct": 91.2,
                }
            ).startswith("DRAM_ROOFLINE_BOUND")
        )
        self.assertTrue(
            cb.diagnose_bottleneck(
                {
                    "swapouts_delta": 0,
                    "dvfs_clock_retention_pct": 99.0,
                    "gpu_active_residency_pct": 97.0,
                    "dram_roofline_pct": 45.0,
                    "compute_roofline_pct": 52.0,
                }
            ).startswith("PREFILL_COMPUTE_GAP")
        )
        self.assertTrue(
            cb.diagnose_bottleneck({"ioaccel_recovery_delta": 1}).startswith("IOACCEL_RECOVERY_DETECTED")
        )
        self.assertTrue(
            cb.diagnose_bottleneck({"gpu_thermal_throttled_pct": 8.5}).startswith("CLTM_THERMAL_THROTTLE")
        )
        self.assertTrue(
            cb.diagnose_bottleneck({"compressions_delta": 1200, "swapouts_delta": 0}).startswith(
                "WKDM_MEMORY_COMPRESSION_ACTIVE"
            )
        )
        self.assertTrue(
            cb.diagnose_bottleneck({"disk_read_mib_delta": 128.0}).startswith("COLD_DISK_PAGEIN")
        )
        self.assertTrue(
            cb.diagnose_bottleneck(
                {"mlx_memory": {"cache_fragmentation_pct": 60.0, "cache_mib": 512.0}}
            ).startswith("METAL_CACHE_FRAGMENTATION")
        )

    def test_expanded_ioreport_rusage_vmstat_and_timeseries(self) -> None:
        vm = tw.read_full_vm_stats()
        self.assertIn("compressions", vm)
        self.assertIn("decompressions", vm)
        self.assertIn("compressor_occupied_pages", vm)
        self.assertIn("vm_pressure_level", vm)

        with tw.IOReportMonitor(capture_timeseries=True) as mon:
            mon.begin([os.getpid()])
            # Small busy work so rusage_v6 instructions/cycles & 20ms timeseries populate
            acc = sum(i * i for i in range(50000))
            self.assertGreater(acc, 0)
            time.sleep(0.08)
            tel = mon.end(generated_tokens=16)

        # Legacy keys preserved
        for k in (
            "gpu_watts",
            "ane_watts",
            "cpu_watts",
            "dram_watts",
            "package_watts",
            "gpu_avg_freq_mhz",
            "gpu_active_residency_pct",
            "ioaccel_in_use_mib",
            "peak_rss_mib",
            "swapouts_delta",
        ):
            self.assertIn(k, tel)

        # New enriched counters
        for k in (
            "gpu_core_watts",
            "gpu_sram_watts",
            "gpu_min_freq_mhz",
            "gpu_p10_freq_mhz",
            "gpu_max_watts",
            "gpu_pstates_pct",
            "gpu_thermal_throttled_pct",
            "afr_active_pct",
            "ioaccel_alloc_mib",
            "ioaccel_driver_mib",
            "ioaccel_recovery_delta",
            "cpu_cluster_active_pct",
            "raw_rail_watts",
            "phys_footprint_peak_mib",
            "neural_footprint_peak_mib",
            "cpu_ipc",
            "pcore_ipc",
            "disk_read_mib_delta",
            "compressions_delta",
            "decompressions_delta",
            "compressor_occupied_mib",
            "vm_pressure_level",
            "timeseries",
        ):
            self.assertIn(k, tel, f"Missing enriched telemetry key: {k}")

        self.assertGreater(tel["phys_footprint_peak_mib"], 0.0)
        self.assertGreater(tel["cpu_ipc"], 0.0)
        self.assertGreaterEqual(len(tel["timeseries"]), 2)
        self.assertIn("t_ms", tel["timeseries"][0])
        self.assertIn("gpu_w", tel["timeseries"][0])

    def test_forensics_memory_dump_mlx_snapshot_and_xctrace_parser(self) -> None:
        dump = fp.capture_process_memory_dump(os.getpid(), include_raw_text=True)
        self.assertEqual(dump["pid"], os.getpid())
        self.assertTrue(dump["vmmap"]["available"], f"vmmap failed: {dump}")
        self.assertGreater(dump["vmmap"]["total_regions"], 0)
        self.assertGreater(dump["vmmap"]["total_virtual_mib"], 0.0)
        # Verify zero /Users/<name> leaks in raw vmmap text
        raw_txt = dump["vmmap"].get("raw_vmmap_summary", "")
        self.assertNotRegex(raw_txt, r"/Users/[^/\s]+")

        mlx_snap = fp.capture_mlx_metal_memory_snapshot()
        self.assertTrue(mlx_snap["available"])
        self.assertGreater(mlx_snap["memory_size_mib"], 0.0)
        self.assertIn("active_mib", mlx_snap)
        self.assertIn("peak_mib", mlx_snap)
        self.assertIn("cache_mib", mlx_snap)

        # Synthetic xctrace XML parser verification (including >6ms DVFS cliff detection)
        sample_xml = """<trace-query-result><node><row>
          <start-time>1000000</start-time><duration>500000</duration>
          <process fmt="python (4242)"/><formatted-label fmt="Compute (4242)"/>
        </row><row>
          <start-time>1503000</start-time><duration>400000</duration>
          <process fmt="python (4242)"/><formatted-label fmt="Compute (4242)"/>
        </row><row>
          <start-time>9000000</start-time><duration>600000</duration>
          <process fmt="python (4242)"/><formatted-label fmt="Compute (4242)"/>
        </row></node></trace-query-result>"""
        xt = fp.parse_xctrace_metal_xml(sample_xml, 4242)
        self.assertTrue(xt["available"])
        self.assertEqual(xt["merged_bursts"], 3)
        self.assertEqual(xt["gap_histogram"]["lt_5us"], 1)
        self.assertEqual(xt["gap_histogram"]["dvfs_cliff_gt_6ms_count"], 1)

    def test_auto_tier_selection(self) -> None:
        self.assertEqual(cb.select_model_tier(8.0)["tier"], "tiny")
        self.assertEqual(cb.select_model_tier(16.0)["tier"], "small")
        self.assertEqual(cb.select_model_tier(36.0)["tier"], "medium")
        self.assertEqual(cb.select_model_tier(128.0)["tier"], "large")
        self.assertIn("Llama-3.3-70B-Instruct-4bit", cb.select_model_tier(128.0, full=True)["models"])
        self.assertEqual(cb.select_model_tier(128.0, quick=True)["tier"], "tiny")

    def test_crowd_bench_sh_dry_run(self) -> None:
        sh_path = ROOT / "crowd_bench.sh"
        self.assertTrue(sh_path.exists())
        proc = subprocess.run(
            [str(sh_path), "--dry-run", "--python", sys.executable],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"crowd_bench.sh --dry-run failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn('"schema_version": "1.0"', proc.stdout)

    def test_live_quick_single_model_and_aggregator(self) -> None:
        cached_model = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / "Qwen3-0.6B-4bit"
        if not cached_model.exists():
            self.skipTest(f"Cached model not found: {cached_model}")

        with tempfile.TemporaryDirectory(prefix="silicon_crowd_test_") as tmp:
            tmp_dir = Path(tmp)
            rc = cb.main(
                [
                    "--quick",
                    "--no-build",
                    "--dump-memory",
                    "--models",
                    str(cached_model),
                    "--engines",
                    "mlx_lm",
                    "--max-new-tokens",
                    "16",
                    "--output-dir",
                    str(tmp_dir),
                ]
            )
            self.assertEqual(rc, 0)

            json_files = list(tmp_dir.glob("*.json"))
            md_files = list(tmp_dir.glob("*.md"))
            self.assertEqual(len(json_files), 1)
            self.assertEqual(len(md_files), 1)

            data = json.loads(json_files[0].read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], "1.0")
            self.assertTrue(data["microprofile"]["available"])
            passed = [r for r in data["results"] if r.get("status") == "PASS"]
            self.assertGreaterEqual(len(passed), 1)
            self.assertGreater(passed[0]["decode_tok_s"], 10.0)
            self.assertTrue(passed[0]["output_sha256_prefix"])
            self.assertIn("mlx_memory", passed[0])
            self.assertIn("memory_dump", passed[0])
            self.assertIn("phys_footprint_peak_mib", passed[0])
            self.assertIn("compressions_delta", passed[0])
            self.assertIn("timeseries", passed[0])

            # Validate via aggregate_community.py --validate-only
            val_rc = agg.main(["--validate-only", "--submissions-dir", str(tmp_dir)])
            self.assertEqual(val_rc, 0)

            # Test Issue-body JSON extraction & leaderboard generation
            lb_path = tmp_dir / "LEADERBOARD.md"
            issue_rc = agg.main(
                [
                    "--submissions-dir",
                    str(tmp_dir / "empty_sub"),
                    "--from-issue-md",
                    str(md_files[0]),
                    "--output",
                    str(lb_path),
                ]
            )
            self.assertEqual(issue_rc, 0)
            self.assertTrue(lb_path.exists())
            lb_text = lb_path.read_text(encoding="utf-8")
            self.assertIn("Empirical Apple Silicon Roofline Matrix", lb_text)
            self.assertIn("Qwen3-0.6B-4bit", lb_text)

    def test_aggregator_rejects_pii_and_mines_opportunities(self) -> None:
        bad_bundle = {
            "schema_version": "1.0",
            "submission_id": "deadbeef",
            "timestamp_utc": "2026-12-21T00:00:00Z",
            "hardware": {
                "chip_brand": "Apple M2 Pro",
                "chip_family": "M2",
                "ram_gib": 32.0,
                "macos_version": "15.4",
                "note": "/Users/alice/secret 192.168.1.5",
            },
            "cluster": {"node_count": 1, "total_cluster_ram_gib": 32.0},
            "microprofile": {"available": True},
            "results": [],
        }
        errs = agg.validate_submission(bad_bundle)
        self.assertGreaterEqual(len(errs), 2)

        good_sub = {
            "schema_version": "1.0",
            "submission_id": "12345678",
            "timestamp_utc": "2026-12-21T00:00:00Z",
            "hardware": {"chip_brand": "Apple M3 Max", "chip_family": "M3", "ram_gib": 64.0, "macos_version": "15.4"},
            "cluster": {"node_count": 1, "total_cluster_ram_gib": 64.0},
            "microprofile": {"available": True},
            "results": [
                {
                    "model_id": "Qwen2.5-7B-Instruct-4bit",
                    "engine": "siliconllm_cpp",
                    "workload": "single_pp512_tg128",
                    "status": "PASS",
                    "decode_tok_s": 70.0,
                    "dram_roofline_pct": 62.0,
                    "dvfs_clock_retention_pct": 82.0,
                    "gpu_active_residency_pct": 88.0,
                    "output_sha256_prefix": "abcdef0123456789",
                },
                {
                    "model_id": "Qwen2.5-7B-Instruct-4bit",
                    "engine": "mlx_lm",
                    "workload": "single_pp512_tg128",
                    "status": "PASS",
                    "decode_tok_s": 80.0,
                    "dram_roofline_pct": 78.0,
                    "dvfs_clock_retention_pct": 95.0,
                    "gpu_active_residency_pct": 96.0,
                    "output_sha256_prefix": "abcdef0123456789",
                },
            ],
        }
        opps = agg.mine_optimization_opportunities([good_sub])
        cats = {o["category"] for o in opps}
        self.assertIn("LOW_DRAM_ROOFLINE", cats)
        self.assertIn("DVFS_THROTTLING", cats)
        self.assertIn("LOW_GPU_RESIDENCY", cats)
        self.assertIn("MLX_LM_FASTER_THAN_SILICONLLM", cats)

        parity = agg.check_cross_chip_parity([good_sub])
        self.assertEqual(len(parity), 1)
        self.assertTrue(parity[0]["parity_ok"])

    def test_installed_competitors_probe_detects_litert_lm_zero_pii(self) -> None:
        found = cb._probe_installed_competitors()
        tools = {entry["tool"]: entry for entry in found}
        litert_bin = ROOT.parent / "competitors" / "venvs" / "litert_lm" / "bin" / "litert-lm"
        if litert_bin.exists():
            self.assertIn("litert-lm", tools)
            self.assertTrue(tools["litert-lm"]["available"])
            self.assertIn("0.", tools["litert-lm"]["version"])
        self.assertEqual(cb.audit_pii(json.dumps(found)), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
