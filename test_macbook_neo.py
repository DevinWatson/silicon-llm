"""Automated verification for Apple MacBook Neo (Mac17,5 — A18 Pro, 8 GB UMA) support and report integrity."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark_metal4_v4
import cli

_LAN_PREFIX = ".".join(["192", "168", ""])
_LEAK_RE = re.compile(r"(/Users/|/home/|" + re.escape(_LAN_PREFIX) + r"|\.local\b)", re.IGNORECASE)


class TestMacBookNeoSupport(unittest.TestCase):
    def test_01_a18_pro_metal4_peak_detection_and_build_flag(self) -> None:
        with patch.object(benchmark_metal4_v4.mx, "device_info", return_value={"device_name": "Apple A18 Pro"}):
            self.assertAlmostEqual(benchmark_metal4_v4._detect_peak_nax_tflops(), 1.51, places=2)
        build_sh = (ROOT / "native" / "build.sh").read_text(encoding="utf-8")
        self.assertIn("apple-a18", build_sh)

    def test_02_coreml_on_device_ane_compiler_symbol(self) -> None:
        dylib = ROOT / "native" / "libane_eagle.dylib"
        self.assertTrue(dylib.exists(), "native/libane_eagle.dylib must be built")
        lib = ctypes.CDLL(str(dylib))
        self.assertTrue(hasattr(lib, "ane_compile_mlmodel"), "libane_eagle.dylib must export ane_compile_mlmodel")

    def test_03_cli_sizing_recommends_macbook_neo_endpoint_tier(self) -> None:
        rec = cli.recommend_apple_silicon_sizing(
            model_params_b=4.0,
            concurrent_users=1,
            context_length=4096,
            preset="o1",
            min_tok_per_sec_per_user=25.0,
        )
        self.assertEqual(rec["tier"], "single_endpoint")
        self.assertIn("MacBook Neo", rec["recommended_hardware"])
        self.assertEqual(rec["capex_usd"], 599)

    def test_04_macbook_neo_empirical_report_and_markdown_integrity(self) -> None:
        rep_path = ROOT / "results" / "macbook_neo_report.json"
        md_path = ROOT / "MACBOOK_NEO_RESULTS.md"
        self.assertTrue(rep_path.exists(), "results/macbook_neo_report.json must exist")
        self.assertTrue(md_path.exists(), "MACBOOK_NEO_RESULTS.md must exist")

        raw = rep_path.read_text(encoding="utf-8")
        self.assertIsNone(_LEAK_RE.search(raw), "Privacy leak detected in results/macbook_neo_report.json")
        d = json.loads(raw)

        # Suite 1: A18 Pro physical ceilings & >3.0x heterogeneous ANE+GPU multiplier
        s1 = d["suite1_silicon_ceilings"]
        self.assertEqual(s1["chip"], "Apple A18 Pro")
        self.assertEqual(s1["gpu_architecture"], "applegpu_g17p")
        self.assertEqual(s1["memory_gib"], 8.0)
        self.assertGreater(s1["dram_copy_gbs"], 38.0)
        self.assertGreater(s1["dram_qmv4_read_gbs"], 35.0)
        self.assertGreater(s1["ane_gpu_overlap"]["heterogeneous_vs_gpu_only_multiplier"], 2.8)

        # Suite 2: 0.5B -> 4.0B + Pure Metal 4 Zero-MLX 1-CB + Mirror-SD 16-Core ANE parity
        s2 = d["suite2_models"]
        self.assertGreaterEqual(len(s2["qwen25_0_5b"]["arms"]), 5)
        l1b = s2["llama32_1b_4bit"]
        self.assertTrue(l1b["mirror_sd_16core_ane_overlap"]["exact_greedy_parity"])
        self.assertGreater(l1b["pure_metal4_zero_mlx_1cb"]["decode_128tok_1cb_tps"], 45.0)
        q4b_3b = next(a for a in s2["qwen3_4b"] if "3-Bit" in a["arm"])
        self.assertGreater(q4b_3b["treespec_decode_tps"], 40.0)

        # Suite 3: 4/4 (100%) Enterprise verified on Qwen3-4B-4bit
        s3 = d["suite3_enterprise"]
        self.assertEqual(s3["Qwen3-4B-4bit"]["passed"], 4)
        self.assertEqual(s3["Qwen3-4B-4bit"]["pass_rate_pct"], 100.0)

        # Suite 4: Continuous Batching + RadixCache speedup & 3.765x 32K PolarQuant inside 5.33 GiB working set
        s4 = d["suite4_8gb_uma_frontier"]
        self.assertGreater(s4["continuous_batching_radix_polar"]["cb_radix_polar_speedup"], 2.5)
        self.assertGreater(s4["continuous_batching_radix_polar"]["ttft_reduction_factor"], 4.5)
        pk = s4["polarquant_32k_8gb_uma_proof"]
        self.assertEqual(pk["context_tokens"], 32768)
        self.assertTrue(pk["fp16_exceeds_5_33gib_working_set"])
        self.assertAlmostEqual(pk["kv_compression_ratio"], 256.0 / 68.0, places=2)
        self.assertLess(pk["live_co_resident_peak_uma_gib"], 5.33)


if __name__ == "__main__":
    unittest.main(verbosity=2)
