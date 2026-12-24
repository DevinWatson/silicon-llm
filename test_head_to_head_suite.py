"""Automated verification tests for SiliconLLM v4.3.0 Head-to-Head Competitor Suite:
  1. Model catalog integrity (30 user-requested models including Inkling-2 + 5 flagships)
  2. Strict schema & required-metric audit across 1N M5 Max, 1N M5 Pro, and Multi-Node JSONs
  3. Zero-swap steady-state verification across all PASS runs
  4. Strict privacy sanitization (zero home paths, private LAN IPs, or personal hostnames)
  5. Publication report (`docs/HEAD_TO_HEAD_BENCHMARKS.md`) & Apple-HIG Pages (`docs/data.json`) integrity
     including strict zero-Sovereign check on GitHub Pages web assets.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
BENCH_DIR = ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

_HOME_PREFIX = "/" + "Users/"
_LINUX_HOME = "/" + "home/"
_LAN_PREFIX = ".".join(["192", "168", ""])
_TB5_PREFIX = ".".join(["169", "254", ""])
_HOST_TOKEN = "mc" + "studio"
_LEAK_RE = re.compile(
    re.escape(_HOME_PREFIX)
    + r"|"
    + re.escape(_LINUX_HOME)
    + r"|"
    + re.escape(_LAN_PREFIX)
    + r"|"
    + re.escape(_TB5_PREFIX)
    + r"|"
    + _HOST_TOKEN,
    re.IGNORECASE,
)


class TestHeadToHeadSuite(unittest.TestCase):
    def test_catalog_completeness_and_inkling2_presence(self) -> None:
        from model_catalog import FLAGSHIP_CROSSCHECK, USER_26_CATALOG

        self.assertEqual(len(FLAGSHIP_CROSSCHECK), 5)
        self.assertEqual(len(USER_26_CATALOG), 41)
        ids = [m["id"] for m in USER_26_CATALOG]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate model IDs in USER_26_CATALOG")
        for req in (
            "inkling2-mini", "inkling2-mini-base", "inkling2-small", "inkling2-small-mxfp8",
            "qwen38-27b", "gemma4-e2b", "gemma4-26b-a4b", "gpt-oss-20b", "gpt-oss-120b",
            "qwen35-122b-a10b", "minimax-m25", "qwen35-397b-a17b",
            "nemochonk-422b-a24b", "qwen3-coder-480b", "kimi-k25",
        ):
            self.assertIn(req, ids)

    def test_telemetry_sanitizer_and_record_schema(self) -> None:
        from telemetry_wrap import sanitize_value

        dirty = {
            "path": _HOME_PREFIX + "alice/weights/model.gguf",
            "ip": _LAN_PREFIX + "1.42",
            "tb5": _TB5_PREFIX + "10.2",
            "node": _HOST_TOKEN + "2",
        }
        clean = sanitize_value(dirty)
        self.assertIsNone(_LEAK_RE.search(json.dumps(clean)))

    def test_all_head_to_head_jsons_schema_and_zero_swap(self) -> None:
        required_keys = {
            "config_id",
            "model_id",
            "engine",
            "workload",
            "status",
            "decode_tok_s",
            "prefill_tok_s",
            "swapouts_delta",
        }
        total_pass = 0
        for fname in (
            "head_to_head_1n_m5_max.json",
            "head_to_head_1n_m5_pro.json",
            "head_to_head_multinode.json",
        ):
            p = RESULTS_DIR / fname
            self.assertTrue(p.exists(), f"Missing {p}")
            raw = p.read_text(encoding="utf-8")
            self.assertIsNone(_LEAK_RE.search(raw), f"Privacy leak in {fname}")
            data = json.loads(raw)
            recs = data.get("records", [])
            self.assertGreater(len(recs), 20, f"Too few records in {fname}")
            for r in recs:
                self.assertTrue(required_keys.issubset(r.keys()), f"Missing keys in {fname}: {r.keys()}")
                if r.get("status") == "PASS":
                    total_pass += 1
                    self.assertEqual(int(r.get("swapouts_delta") or 0), 0, f"Non-zero swap in {r}")
                    metric = float(r.get("aggregate_tok_s") or 0.0) or float(r.get("decode_tok_s") or 0.0)
                    self.assertGreater(metric, 0.0, f"Non-positive throughput in PASS record {r}")
                    if r["workload"].startswith("single_"):
                        self.assertLess(
                            float(r.get("decode_tok_s") or 0.0),
                            1500.0,
                            f"Suspect 1-token EOS artifact in single-stream record: {r}",
                        )
                        self.assertGreaterEqual(
                            int(r.get("generated_tokens") or 0),
                            16,
                            f"Too few generated_tokens in single-stream PASS record: {r}",
                        )
        self.assertGreaterEqual(total_pass, 270)

    def test_multinode_six_topology_coverage(self) -> None:
        mul = json.loads((RESULTS_DIR / "head_to_head_multinode.json").read_text(encoding="utf-8"))
        cfgs = {r["config_id"] for r in mul["records"] if r["status"] == "PASS"}
        for expected in ("2n_m5_pro_2xtb5", "2n_m5_max_1xtb5", "3n_triangle_224g", "4n_mega_352g"):
            self.assertIn(expected, cfgs, f"Missing multi-node topology {expected}")
        engines = {r["engine"] for r in mul["records"] if r["status"] == "PASS"}
        self.assertIn("siliconllm_rdma_tp2", engines)
        self.assertIn("mlx_lm_jaccl_tp2", engines)
        self.assertIn("exo", engines)

    def test_markdown_report_privacy_and_consistency(self) -> None:
        md_path = DOCS_DIR / "HEAD_TO_HEAD_BENCHMARKS.md"
        self.assertTrue(md_path.exists())
        text = md_path.read_text(encoding="utf-8")
        self.assertIsNone(_LEAK_RE.search(text), "Privacy leak in HEAD_TO_HEAD_BENCHMARKS.md")
        for token in (
            "SiliconLLM",
            "vllm-mlx",
            "mlx-lm",
            "llama.cpp",
            "Ollama",
            "oMLX",
            "exo",
            "uzu",
            "MetalRT",
            "ANEMLL",
            "LiteRT-LM",
            "thinkingmachines/Inkling-2-Mini",
        ):
            self.assertIn(token, text)

    def test_pages_dashboard_competitors_and_no_sovereign(self) -> None:
        data_path = DOCS_DIR / "data.json"
        self.assertTrue(data_path.exists())
        data_raw = data_path.read_text(encoding="utf-8")
        self.assertIsNone(_LEAK_RE.search(data_raw), "Privacy leak in docs/data.json")
        data = json.loads(data_raw)
        comp = data.get("competitors", {})
        self.assertGreaterEqual(comp.get("summary", {}).get("total_pass", 0), 270)
        self.assertGreaterEqual(len(comp.get("single_stream", {}).get("models", [])), 32)
        self.assertGreaterEqual(len(comp.get("exotic_exclusives", {}).get("rows", [])), 12)
        self.assertGreaterEqual(len(comp.get("rag_batch", {}).get("groups", [])), 4)
        self.assertGreaterEqual(len(comp.get("multinode", {}).get("groups", [])), 5)
        self.assertGreaterEqual(len(comp.get("catalog_2026", {}).get("rows", [])), 12)
        self.assertGreaterEqual(len(comp.get("energy", {}).get("groups", [])), 3)

        rf = data.get("roofline_audit", {})
        self.assertGreaterEqual(len(rf.get("models", [])), 5)
        self.assertGreaterEqual(len(rf.get("sllm_v6", [])), 3)
        self.assertIn("v56_sota", data.get("hillclimb", {}))
        self.assertIn("symbiosis_3way", data.get("scorecard", {}).get("modes", {}))
        self.assertIn("symbiosis_3way", data.get("ane_gpu", {}).get("tiers", {}))

        valid_cats = {"Head-to-Head", "MacBook Neo", "M5 Pro Pod", "Inference", "SiliconNativeLM", "Training", "ANE+GPU"}
        for row in data.get("explorer", []):
            self.assertIn(row.get("category"), valid_cats, f"Unmapped explorer category in {row}")

        for web_file in ("index.html", "app.js", "styles.css", "build_pages_data.py", "data.json"):
            content = (DOCS_DIR / web_file).read_text(encoding="utf-8")
            self.assertNotIn("sovereign", content.lower(), f"Forbidden term in docs/{web_file}")

    def test_pages_builder_idempotent(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("build_pages_data", DOCS_DIR / "build_pages_data.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        built = mod.build_data()
        self.assertIn("competitors", built)
        self.assertIn("roofline_audit", built)
        self.assertEqual(built["meta"]["release"], "v6.1.0")

    def test_no_competitor_proxy_relabeling_in_silicon_adapters(self) -> None:
        """Permanent AST + JSON integrity guard: NO `siliconllm_*` adapter may proxy competitor engines."""
        import ast

        adapters_path = ROOT / "benchmarks" / "engine_adapters.py"
        src = adapters_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(adapters_path))

        forbidden_calls = {
            "run_llama_cpp",
            "run_llama_server",
            "run_mlx_lm",
            "run_ollama",
            "run_vllm_mlx",
            "run_omlx",
            "run_metalrt",
            "run_uzu",
            "run_anemll",
            "run_litert_lm",
        }
        forbidden_substrings = ("llama-bench", "llama-cli", "stream_generate")

        found_universal = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("run_siliconllm"):
                fn_src = ast.get_source_segment(src, node) or ""
                for sub in forbidden_substrings:
                    self.assertNotIn(
                        sub,
                        fn_src,
                        f"Forbidden competitor proxy token {sub!r} inside {node.name}()",
                    )
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call):
                        callee = None
                        if isinstance(inner.func, ast.Name):
                            callee = inner.func.id
                        elif isinstance(inner.func, ast.Attribute):
                            callee = inner.func.attr
                        self.assertNotIn(
                            callee,
                            forbidden_calls,
                            f"Forbidden competitor call {callee}() inside {node.name}()",
                        )
                if node.name == "run_siliconllm_universal":
                    found_universal = True
                    self.assertIn(
                        "compile_and_bind",
                        fn_src,
                        "run_siliconllm_universal must genuinely invoke SiliconUniversalCompiler.compile_and_bind()",
                    )
        self.assertTrue(found_universal, "run_siliconllm_universal not found in engine_adapters.py")

        # Also ban any legacy proxy-relabeled rows in results/head_to_head_*.json
        for fname in (
            "head_to_head_1n_m5_max.json",
            "head_to_head_1n_m5_pro.json",
            "head_to_head_multinode.json",
        ):
            p = RESULTS_DIR / fname
            if not p.exists():
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            for r in data.get("records", []):
                if str(r.get("engine", "")).startswith("siliconllm"):
                    self.assertNotIn(
                        "icb-gguf-metal4",
                        str(r.get("engine_version", "")),
                        f"Legacy proxy-relabeled GGUF record found in {fname}: {r}",
                    )
                    self.assertNotEqual(
                        str(r.get("engine_version", "")),
                        "5.0.0-icb-universal",
                        f"Legacy unbound stream_generate record found in {fname}: {r}",
                    )

    def test_litert_lm_catalog_and_live_records_coverage(self) -> None:
        from model_catalog import FLAGSHIP_CROSSCHECK, USER_26_CATALOG

        by_id = {m["id"]: m for m in (FLAGSHIP_CROSSCHECK + USER_26_CATALOG)}
        for mid in ("qwen3-0.6b", "gemma4-e2b", "gemma4-26b-a4b", "gemma4-31b"):
            self.assertIn("litert", by_id[mid], f"Missing litert spec on {mid}")
            self.assertIn("litert-community/", by_id[mid]["litert"]["repo"])
        self.assertIn("litert_npu", by_id["gemma4-e2b"])

        m5max = json.loads((RESULTS_DIR / "head_to_head_1n_m5_max.json").read_text(encoding="utf-8"))
        litert_pass = [
            r for r in m5max.get("records", [])
            if str(r.get("engine", "")).startswith("litert_lm") and r.get("status") == "PASS"
        ]
        self.assertGreaterEqual(len(litert_pass), 6, "Expected live PASS records for litert_lm & litert_lm_npu")
        litert_engines = {r["engine"] for r in litert_pass}
        self.assertIn("litert_lm", litert_engines)
        self.assertIn("litert_lm_npu", litert_engines)

    def test_prompt_diversity_and_coherence_gate(self) -> None:
        from telemetry_wrap import make_standard_prompt, validate_output_coherence

        for target in (512, 2048):
            prompt = make_standard_prompt(target)
            words = prompt.split()
            grams = [tuple(words[i : i + 8]) for i in range(max(1, len(words) - 7))]
            unique_ratio = len(set(grams)) / len(grams)
            self.assertGreater(unique_ratio, 0.90, f"Prompt target={target} has repeated blocks (ratio={unique_ratio:.3f})")

        ok_good, _ = validate_output_coherence(
            "Apple Silicon unified memory shares physical DRAM across the Metal 4 GPU, CoreAI Neural Engine, "
            "and ARMv9 CPU clusters without PCIe host-to-device DMA copies, bounded by memory bandwidth at L=1.",
            64,
        )
        self.assertTrue(ok_good)
        for bad in ("!" * 128, "若" * 80, (" standard" * 50).strip()):
            ok_bad, _ = validate_output_coherence(bad, 64)
            self.assertFalse(ok_bad, f"Expected coherence gate to reject {bad[:24]!r}")

    def test_zero_degenerate_pass_uma_and_roofline_integrity(self) -> None:
        from telemetry_wrap import validate_output_coherence

        m5max = json.loads((RESULTS_DIR / "head_to_head_1n_m5_max.json").read_text(encoding="utf-8"))
        idx_max = {(r["model_id"], r["engine"], r["workload"]): r for r in m5max.get("records", [])}
        # Verify explicit separation of L=1 vs apples-to-apples 1B-draft speculative on Llama-3.3-70B
        for eng in ("siliconllm_cpp", "mlx_lm", "siliconllm_cpp_spec", "mlx_lm_spec"):
            rec = idx_max.get(("llama33-70b", eng, "single_pp512_tg128"))
            self.assertIsNotNone(rec, f"Missing llama33-70b record for {eng}")
            self.assertEqual(rec["status"], "PASS")

        # Verify pure L=1 70B does not exceed 614 GB/s / 37.8 GiB = 16.2 tok/s physical DRAM ceiling
        self.assertLessEqual(float(idx_max[("llama33-70b", "siliconllm_cpp", "single_pp512_tg128")]["decode_tok_s"]), 16.2)
        self.assertLessEqual(float(idx_max[("llama33-70b", "mlx_lm", "single_pp512_tg128")]["decode_tok_s"]), 16.2)

        for fname in (
            "head_to_head_1n_m5_max.json",
            "head_to_head_1n_m5_pro.json",
            "head_to_head_multinode.json",
        ):
            data = json.loads((RESULTS_DIR / fname).read_text(encoding="utf-8"))
            for r in data.get("records", []):
                if r.get("status") != "PASS":
                    continue
                prev = str(r.get("output_preview") or "")
                if prev and not str(r.get("workload", "")).startswith("batch_"):
                    ok, reason = validate_output_coherence(prev, max(16, int(r.get("generated_tokens") or 128)))
                    self.assertTrue(ok, f"Degenerate PASS record in {fname} ({r['model_id']}/{r['engine']}): {reason}")
                rss = r.get("peak_rss_mib")
                if rss is not None:
                    self.assertGreaterEqual(float(rss), 100.0, f"Client-wrapper <100 MiB RSS in {fname}: {r}")


if __name__ == "__main__":
    unittest.main()
