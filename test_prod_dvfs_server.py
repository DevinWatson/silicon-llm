"""Automated Verification Suite for SiliconLLM v3.1.0 Production Serving, MiniMesh DVFS Guard, MCP & SwiftUI Cockpit.

Tests:
  1. `MiniMeshDVFSKeepalive` lifecycle: `< 6 ms` active guard pulses, idle auto-pause (`~0 W` standby), and resume.
  2. `server.py` v3.1.0 endpoints (`/health`, `/v1/silicon/telemetry`, `/v1/chat/completions`), new `X-Apple-Silicon-*`
     headers (`NAX-Util-Pct`, `DVFS-Protected`, `UMA-Active-GiB`, `Cluster-Swap-MiB`, `RDMA-Mode`), and `--spec-mode linear|tree`.
  3. `mcp_server.py` JSON-RPC 2.0 `v3.1.0` capability reporting (`get_silicon_hardware_status`, `recommend_apple_silicon_sizing`).
  4. Native Swift 6 `SiliconLLMKit` + `SiliconBriefingCockpit` (`swift build && swift test --quiet`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import unittest
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp_server import SiliconMCPServer
from server import MiniMeshDVFSKeepalive, SiliconInferenceRuntime, create_http_server


def _resolve_fast_test_model() -> str:
    cache = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"
    for cand in (
        cache / "Qwen2.5-0.5B-Instruct-4bit",
        cache / "Qwen2.5-1.5B-Instruct-4bit",
    ):
        if cand.exists():
            return str(cand)
    return "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


class TestProdDVFSServer(unittest.TestCase):
    def test_01_minimesh_dvfs_keepalive_lifecycle_and_idle_autopause(self) -> None:
        gpu_lock = threading.Lock()
        guard = MiniMeshDVFSKeepalive(
            gpu_lock,
            enabled=True,
            interval_ms=4.0,
            idle_timeout_s=0.18,
        )
        try:
            time.sleep(0.06)
            snap_active = guard.snapshot()
            self.assertTrue(snap_active["enabled"])
            self.assertTrue(snap_active["protected"])
            self.assertEqual(snap_active["state"], "active_guard")
            self.assertLess(snap_active["interval_ms"], 6.0)
            self.assertGreater(snap_active["pulses_sent"], 0)

            # Wait past idle_timeout_s so keepalive auto-pauses for ~0W standby
            time.sleep(0.24)
            snap_paused = guard.snapshot()
            self.assertEqual(snap_paused["state"], "paused_idle")
            self.assertFalse(snap_paused["protected"])
            pulses_at_pause = snap_paused["pulses_sent"]

            time.sleep(0.08)
            snap_still_paused = guard.snapshot()
            self.assertEqual(snap_still_paused["pulses_sent"], pulses_at_pause)

            # New request wakes guard back into active_guard
            guard.notify_request_start()
            guard.notify_request_end()
            time.sleep(0.05)
            snap_resumed = guard.snapshot()
            self.assertEqual(snap_resumed["state"], "active_guard")
            self.assertTrue(snap_resumed["protected"])
            self.assertGreater(snap_resumed["pulses_sent"], pulses_at_pause)
        finally:
            guard.close()

        snap_closed = guard.snapshot()
        self.assertEqual(snap_closed["state"], "disabled")

    def test_02_server_v31_telemetry_headers_and_spec_modes(self) -> None:
        model_id = _resolve_fast_test_model()
        runtime = SiliconInferenceRuntime(
            model_id,
            spec_mode="linear",
            dvfs_keepalive=True,
            dvfs_interval_ms=4.0,
            dvfs_idle_timeout_s=30.0,
        )
        srv = create_http_server(runtime, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        opener = build_opener(ProxyHandler({}))
        try:
            base = f"http://127.0.0.1:{port}"
            time.sleep(0.03)

            with opener.open(f"{base}/health", timeout=10) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertIn(health["version"], ("3.1.0", "3.2.0", "3.3.0", "4.0.0"))
                self.assertTrue(health["dvfs_keepalive"]["enabled"])

            with opener.open(f"{base}/v1/silicon/telemetry", timeout=10) as r:
                stel = json.loads(r.read().decode("utf-8"))
                self.assertIn(stel["version"], ("3.1.0", "3.2.0", "3.3.0", "4.0.0"))
                self.assertIn("dvfs_keepalive", stel)
                self.assertTrue(stel["dvfs_keepalive"]["protected"])
                self.assertIn("uma_active_gib", stel)
                self.assertIn("cluster_swap_mib", stel)
                self.assertIn("rdma_mode", stel)

            chat_body = json.dumps({
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with one word: Ready."}],
                "max_tokens": 12,
                "speculative": True,
                "spec_mode": "tree",
            }).encode("utf-8")
            req = Request(
                f"{base}/v1/chat/completions",
                data=chat_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=30) as r:
                self.assertGreater(float(r.headers.get("X-Apple-Silicon-Tok-Per-Sec", "0")), 20.0)
                self.assertGreaterEqual(float(r.headers.get("X-Apple-Silicon-NAX-Util-Pct", "-1")), 0.0)
                self.assertEqual(r.headers.get("X-Apple-Silicon-DVFS-Protected"), "true")
                self.assertGreater(float(r.headers.get("X-Apple-Silicon-UMA-Active-GiB", "0")), 0.0)
                self.assertGreaterEqual(float(r.headers.get("X-Apple-Silicon-Cluster-Swap-MiB", "-1")), 0.0)
                self.assertEqual(r.headers.get("X-Apple-Silicon-RDMA-Mode"), "single-node-uma")
                payload = json.loads(r.read().decode("utf-8"))
                self.assertEqual(payload["apple_silicon_telemetry"]["spec_mode"], "tree")
                self.assertTrue(payload["apple_silicon_telemetry"]["dvfs_protected"])

            # Verify tree spec dispatch wiring when draft_engine is attached
            called = {"tree": False}
            orig_tree = runtime.engine.generate_tree_spec_b1

            def _spy_tree(draft_eng, prompt_ids, max_new_tokens=128, **kw):
                called["tree"] = True
                return runtime.engine.generate_greedy_b1(prompt_ids, max_new_tokens=max_new_tokens)

            runtime.draft_engine = runtime.engine
            runtime.engine.generate_tree_spec_b1 = _spy_tree  # type: ignore[method-assign]
            try:
                runtime.complete_chat(
                    [{"role": "user", "content": "Hi"}],
                    max_tokens=4,
                    speculative=True,
                    spec_mode="tree",
                )
                self.assertTrue(called["tree"], "Expected spec_mode='tree' to invoke generate_tree_spec_b1")
            finally:
                runtime.engine.generate_tree_spec_b1 = orig_tree  # type: ignore[method-assign]
                runtime.draft_engine = None
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.close()

    def test_03_mcp_server_v31_capabilities(self) -> None:
        mcp = SiliconMCPServer(default_model=_resolve_fast_test_model())
        try:
            hw_resp = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_silicon_hardware_status", "arguments": {}},
            })
            assert hw_resp is not None
            hw = json.loads(hw_resp["result"]["content"][0]["text"])
            self.assertEqual(hw["version"], "3.1.0")
            caps = hw["v3_1_capabilities"]
            self.assertAlmostEqual(caps["metal4_nax_fused_util_pct"], 91.8, places=1)
            self.assertAlmostEqual(caps["tb5_3rail_rdma_pipelined_gb_s"], 27.80, places=2)
            self.assertAlmostEqual(caps["uma_frontier_capacity_gib"], 209.0, places=1)
            self.assertAlmostEqual(caps["uma_frontier_util_pct"], 81.6, places=1)
            self.assertTrue(caps["async_16c_ane_overlap"])
            self.assertIn("minimesh_dvfs_guard", caps)

            sz_resp = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "recommend_apple_silicon_sizing",
                    "arguments": {"model_params_b": 405.0, "concurrent_users": 4, "context_length": 32768},
                },
            })
            assert sz_resp is not None
            sz = json.loads(sz_resp["result"]["content"][0]["text"])
            self.assertEqual(sz["version"], "3.1.0")
            self.assertIn("recommended_hardware", sz)
            self.assertIn("v3_1_capabilities", sz)
            joined_models = " ".join(sz["v3_1_capabilities"]["frontier_models_supported"])
            self.assertIn("405B-4bit", joined_models)
            self.assertIn("671B-2.5bit", joined_models)
        finally:
            mcp.close()

    def test_04_swift_cockpit_build_and_tests(self) -> None:
        swift_pkg = ROOT / "integrations" / "swift" / "SiliconLLMKit"
        env = dict(os.environ)
        if Path("/Applications/Xcode.app/Contents/Developer").exists():
            env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
        elif not shutil.which("xctest"):
            self.skipTest("Xcode.app not installed on this host")

        build_res = subprocess.run(
            ["swift", "build"],
            cwd=str(swift_pkg),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(build_res.returncode, 0, f"swift build failed:\n{build_res.stdout}\n{build_res.stderr}")

        test_res = subprocess.run(
            ["swift", "test", "--quiet"],
            cwd=str(swift_pkg),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(test_res.returncode, 0, f"swift test failed:\n{test_res.stdout}\n{test_res.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
