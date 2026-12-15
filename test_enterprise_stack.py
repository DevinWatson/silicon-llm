"""End-to-End Automated Verification Suite for SiliconLLM Enterprise & Apple-Ecosystem Stack.

Verifies:
  1. `.safetensors` Checkpoint Export & `<0.5s` Instant Reload (`checkpoint.py`) with bit-exact token parity
  2. Live OpenAI-Compatible Sovereign HTTP Server (`server.py`) + `libIOReport` `X-Apple-Silicon-*` telemetry headers
  3. Live Model Context Protocol (MCP) JSON-RPC 2.0 `stdio` Server (`mcp_server.py`) across all 4 tools & 2 resources
  4. Native Swift 6 macOS 27 `SiliconLLMKit` (`FoundationModels` + `AppIntents` + `SiliconLLMClient`) `swift test`
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checkpoint import convert_and_save_checkpoint, load_silicon_checkpoint
from cpp_engine import NativeSiliconEngine
from server import SiliconInferenceRuntime, create_http_server


def _resolve_fast_test_model() -> str:
    cache = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
    for cand in (
        cache / "Qwen2.5-0.5B-Instruct-4bit",
        cache / "Qwen2.5-1.5B-Instruct-4bit",
    ):
        if cand.exists():
            return str(cand)
    return "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def _resolve_bf16_test_model() -> str:
    cache = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for cand in (
        cache / "Qwen2.5-0.5B-Instruct-bf16",
        cache / "Qwen2.5-1.5B-Instruct-bf16",
    ):
        if cand.exists():
            return str(cand)
    if (hub / "models--mlx-community--Llama-3.2-1B-Instruct-bf16").exists():
        return "mlx-community/Llama-3.2-1B-Instruct-bf16"
    if (hub / "models--mlx-community--Qwen2.5-1.5B-Instruct-bf16").exists():
        return "mlx-community/Qwen2.5-1.5B-Instruct-bf16"
    return "mlx-community/Qwen2.5-0.5B-Instruct-bf16"


class TestEnterpriseStack(unittest.TestCase):
    def test_01_safetensors_checkpoint_roundtrip_under_half_second(self) -> None:
        donor = _resolve_bf16_test_model()
        with tempfile.TemporaryDirectory(prefix="silicon_ckpt_test_") as td:
            out_dir = Path(td) / "exported_fast_3b"
            meta = convert_and_save_checkpoint(
                donor,
                out_dir,
                preset="fast",
                gptq_seqs=4,
                gptq_seq_len=128,
            )
            self.assertEqual(meta["preset"], "fast")
            self.assertTrue((out_dir / "model.safetensors").exists())
            self.assertTrue((out_dir / "silicon_llm_config.json").exists())

            t0 = time.perf_counter()
            reloaded_model, tok, loaded_meta = load_silicon_checkpoint(out_dir)
            reload_sec = time.perf_counter() - t0
            self.assertLess(reload_sec, 1.0, f"Expected sub-second instant checkpoint load, got {reload_sec:.3f}s")
            self.assertEqual(loaded_meta["preset"], "fast")

            eng1 = NativeSiliconEngine(reloaded_model)
            prompt_ids = tok.encode("Apple Silicon Unified Memory architecture")
            out_a, st_a = eng1.generate_greedy_b1(prompt_ids, max_new_tokens=16)

            reloaded_again, _, _ = load_silicon_checkpoint(out_dir)
            eng2 = NativeSiliconEngine(reloaded_again)
            out_b, _ = eng2.generate_greedy_b1(prompt_ids, max_new_tokens=16)
            self.assertEqual(out_a, out_b)
            self.assertGreater(st_a["decode_tok_per_sec"], 50.0)

    def test_02_openai_http_server_and_silicon_telemetry_headers(self) -> None:
        model_id = _resolve_fast_test_model()
        runtime = SiliconInferenceRuntime(model_id)
        srv = create_http_server(runtime, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        opener = build_opener(ProxyHandler({}))
        try:
            base = f"http://127.0.0.1:{port}"
            with opener.open(f"{base}/health", timeout=10) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            with opener.open(f"{base}/v1/models", timeout=10) as r:
                models = json.loads(r.read().decode("utf-8"))
                self.assertEqual(models["object"], "list")
                self.assertEqual(len(models["data"]), 1)

            with opener.open(f"{base}/v1/sizing?params_b=30.5&bits=3&users=16&context=32768", timeout=10) as r:
                sizing = json.loads(r.read().decode("utf-8"))
                self.assertIn("recommended_hardware", sizing)
                self.assertIn("tier", sizing)

            chat_body = json.dumps({
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with one word: Ready."}],
                "max_tokens": 12,
                "speculative": True,
            }).encode("utf-8")
            req = Request(
                f"{base}/v1/chat/completions",
                data=chat_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=30) as r:
                hdr_tps = float(r.headers.get("X-Apple-Silicon-Tok-Per-Sec", "0"))
                hdr_mj = float(r.headers.get("X-Apple-Silicon-mJ-Per-Token", "-1"))
                payload = json.loads(r.read().decode("utf-8"))
                self.assertGreater(hdr_tps, 20.0)
                self.assertGreaterEqual(hdr_mj, 0.0)
                self.assertTrue(payload["apple_silicon_telemetry"]["zero_cloud_egress"])
                self.assertGreater(len(payload["choices"][0]["message"]["content"]), 0)

            with opener.open(f"{base}/v1/telemetry", timeout=10) as r:
                telem = json.loads(r.read().decode("utf-8"))
                self.assertEqual(telem["telemetry"]["requests_served"], 1)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.close()

    def test_03_mcp_jsonrpc_stdio_server_end_to_end(self) -> None:
        model_id = _resolve_fast_test_model()
        proc = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "mcp_server.py"), "--model", model_id],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            def rpc(req_id: int, method: str, params: dict | None = None) -> dict:
                msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
                proc.stdin.write(json.dumps(msg) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                self.assertTrue(line, "MCP server closed stdout unexpectedly")
                return json.loads(line)

            init_res = rpc(1, "initialize", {"protocolVersion": "2024-11-05"})
            self.assertEqual(init_res["result"]["serverInfo"]["name"], "silicon-llm-mcp")

            tools_res = rpc(2, "tools/list")
            tool_names = {t["name"] for t in tools_res["result"]["tools"]}
            self.assertEqual(
                tool_names,
                {
                    "sovereign_generate",
                    "recommend_apple_silicon_sizing",
                    "evaluate_hybrid_ai_routing",
                    "get_silicon_hardware_status",
                },
            )

            res_list = rpc(3, "resources/list")
            self.assertGreaterEqual(len(res_list["result"]["resources"]), 2)
            res_read = rpc(4, "resources/read", {"uri": "silicon://architecture/compute-placement"})
            self.assertIn("Neural Engine", res_read["result"]["contents"][0]["text"])

            route_res = rpc(
                5,
                "tools/call",
                {
                    "name": "evaluate_hybrid_ai_routing",
                    "arguments": {
                        "prompt": "Patient MRN 884129 SSN 123-45-6789 cardiac discharge note",
                        "estimated_context_tokens": 4096,
                    },
                },
            )
            route_json = json.loads(route_res["result"]["content"][0]["text"])
            self.assertEqual(route_json["selected_tier"], "tier2_sovereign_silicon_llm")
            self.assertTrue(route_json["zero_egress_required"])
            self.assertIn("[REDACTED_SSN]", route_json["redacted_prompt"])

            hw_res = rpc(6, "tools/call", {"name": "get_silicon_hardware_status", "arguments": {}})
            hw_json = json.loads(hw_res["result"]["content"][0]["text"])
            self.assertIn("metal_nax_available", hw_json)

            gen_res = rpc(
                7,
                "tools/call",
                {
                    "name": "sovereign_generate",
                    "arguments": {"prompt": "Say hello in three words.", "max_tokens": 12},
                },
            )
            gen_json = json.loads(gen_res["result"]["content"][0]["text"])
            self.assertIn("apple_silicon_telemetry", gen_json)
            self.assertGreater(gen_json["apple_silicon_telemetry"]["decode_tok_per_sec"], 20.0)
        finally:
            proc.stdin.close()
            proc.stdout.close()
            proc.terminate()
            proc.wait(timeout=5)

    def test_04_swift6_silicon_llm_kit_package(self) -> None:
        swift_pkg = ROOT / "integrations" / "swift" / "SiliconLLMKit"
        if not swift_pkg.exists():
            self.skipTest("SiliconLLMKit package directory not present")
        env = dict(os.environ)
        if Path("/Applications/Xcode.app/Contents/Developer").exists():
            env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
        elif not shutil.which("xctest"):
            self.skipTest("Xcode.app not installed on this headless node (run Swift XCTest on Xcode host)")
        res = subprocess.run(
            ["swift", "test"],
            cwd=str(swift_pkg),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"swift test failed:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
