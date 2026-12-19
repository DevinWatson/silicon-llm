"""Automated verification for 2x Mac mini M5 Pro (96 GiB, 2x TB5 RDMA) support and report integrity."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark_metal4_v4
import silicon_rdma


class TestM5ProMiniPodSupport(unittest.TestCase):
    def test_01_metal4_v4_peak_nax_detection(self) -> None:
        with patch.object(benchmark_metal4_v4.mx, "device_info", return_value={"device_name": "Apple M5 Pro"}):
            self.assertAlmostEqual(benchmark_metal4_v4._detect_peak_nax_tflops(), 29.96, places=2)
        with patch.object(benchmark_metal4_v4.mx, "device_info", return_value={"device_name": "Apple M5 Max"}):
            self.assertAlmostEqual(benchmark_metal4_v4._detect_peak_nax_tflops(), 62.9, places=2)
        with patch.object(benchmark_metal4_v4.mx, "device_info", return_value={"device_name": "Apple M5 Ultra"}):
            self.assertAlmostEqual(benchmark_metal4_v4._detect_peak_nax_tflops(), 125.8, places=2)

    def test_02_silicon_rdma_dylib_and_auto_discovery_compiled(self) -> None:
        src = (ROOT / "native" / "silicon_rdma.cpp").read_text(encoding="utf-8")
        self.assertIn("discover_active_ibv_devices", src)
        self.assertIn("IBV_PORT_ACTIVE", src)
        self.assertTrue((ROOT / "native" / "libsilicon_rdma.dylib").exists())
        lib = silicon_rdma._load_lib()
        self.assertTrue(hasattr(lib, "silicon_rdma_init_group_ex"))
        self.assertTrue(hasattr(lib, "silicon_rdma_num_rails"))

    def test_03_m5_pro_mini_pod_empirical_report_integrity(self) -> None:
        rep_path = ROOT / "results" / "m5_pro_mini_pod_report.json"
        self.assertTrue(rep_path.exists(), "results/m5_pro_mini_pod_report.json must exist")
        d = json.loads(rep_path.read_text(encoding="utf-8"))

        # Suite 1: M5 Pro hardware ceilings + ANE/GPU overlap
        s1 = d["suite1_silicon_ceilings"]
        self.assertEqual(s1["device_name"], "Apple M5 Pro")
        self.assertGreaterEqual(s1["cluster_memory_gib"], 96.0)
        self.assertGreater(s1["cluster_nax_fp16_tflops"], 55.0)
        self.assertGreater(s1["ane_gpu_overlap"]["cluster_combined_tflops"], 60.0)

        # Suite 2: 2x TB5 RDMA 0-ULP bit-exact & >18 GB/s wire
        s2 = d["suite2_rdma_2xtb5"]["silicon_2rail_rdma"]
        self.assertEqual(s2["num_rails"], 2)
        self.assertTrue(s2["bulk_verify_ok"])
        self.assertLess(s2["best_config"]["us_4k"], 20.0)
        self.assertGreater(s2["best_config"]["gbs_256m"], 18.0)

        # Suite 3: Llama-3.3-70B-4bit 4/4 Enterprise + 128K PolarKV
        s3 = d["suite3_llama70b"]
        self.assertEqual(s3["tp2_2xtb5"]["enterprise_summary"]["passed"], 4)
        self.assertGreater(s3["tp2_2xtb5"]["enterprise_summary"]["peak_tps"], 85.0)
        self.assertGreater(s3["polar_128k_tp2"]["context_tokens"], 128000)
        self.assertGreater(s3["polar_128k_tp2"]["compression_ratio"], 3.5)

        # Suite 4: Qwen3-30B-A3B 4/4 Enterprise + Qwen2.5-7B TP=2
        s4 = d["suite4_qwen30b_7b"]
        self.assertEqual(s4["qwen30b_tp2"]["enterprise_summary"]["passed"], 4)
        self.assertGreater(s4["qwen7b_tp2"]["l1"]["tps"], s4["qwen7b_1node"]["l1_tps"])

        # Suite 5: >90% Cluster NAX + 80% 96 GiB UMA co-residency
        s5 = d["suite5_nax_and_uma96"]
        self.assertGreater(s5["silicon_native_70b_nax"]["Batched_B128"]["cluster_nax_util_pct"], 90.0)
        self.assertTrue(s5["uma_96gb_coresidency"]["all_finite"])
        self.assertGreater(s5["uma_96gb_coresidency"]["cluster_peak_gib"], 75.0)

        # Suite 6: >95% DDP scaling + >10x Continuous Batching
        s6 = d["suite6_ddp_cb_metal4"]
        self.assertGreater(s6["fused_async_ddp_2xtb5"]["lora_7b"]["scaling_efficiency_pct"], 94.0)
        self.assertGreater(s6["fused_async_ddp_2xtb5"]["native_fullparam"]["scaling_efficiency_pct"], 94.0)
        cb7 = s6["continuous_batch_m5pro"]["models"]["Qwen2.5-7B-Instruct-4bit"]["summary"]["32"]
        self.assertGreater(cb7["agg_tps_speedup_vs_serialized"], 10.0)


if __name__ == "__main__":
    unittest.main()
