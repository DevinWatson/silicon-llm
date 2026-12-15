"""OpenAI-Compatible Sovereign HTTP Server (`/v1/chat/completions`) with Live `libIOReport` Silicon Telemetry.

Wraps Zero-Python C++20 `NativeSiliconEngine` + `SiliconTelemetryMonitor` in a zero-dependency HTTP server
that works out-of-the-box with OpenAI SDKs, Swift `URLSession` (`SiliconLLMKit`), LangChain, and Xcode tools,
surfacing live Apple Silicon `tok/s`, `GPU Watts`, `mJ/token`, and active KV `MiB` on every response.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid
import mlx.core as mx
import numpy as np

try:
    from checkpoint import load_silicon_checkpoint
    from cli import recommend_apple_silicon_sizing
    from cpp_engine import NativeSiliconEngine
    from profile_silicon_llm import SiliconTelemetryMonitor
except ImportError:
    from silicon_llm.checkpoint import load_silicon_checkpoint
    from silicon_llm.cli import recommend_apple_silicon_sizing
    from silicon_llm.cpp_engine import NativeSiliconEngine
    from silicon_llm.profile_silicon_llm import SiliconTelemetryMonitor


class SiliconInferenceRuntime:
    """Thread-safe C++20 inference & live hardware telemetry runtime."""

    def __init__(self, model_path_or_repo: str):
        self.model_id = str(model_path_or_repo)
        self.model, self.tokenizer, self.meta = load_silicon_checkpoint(self.model_id)
        self.engine = NativeSiliconEngine(self.model)
        self._lock = threading.Lock()
        self._monitor = SiliconTelemetryMonitor()
        self._monitor.__enter__()

        cal_file = (Path(__file__).resolve().parent / "data" if (Path(__file__).resolve().parent / "data").exists() else Path(__file__).resolve().parent.parent / "adaptive" / "data") / "books.train"
        self.cal_tokens = (
            np.array(self.tokenizer.encode(cal_file.read_text(encoding="utf-8", errors="ignore")[:280_000]), dtype=np.int32)
            if cal_file.exists()
            else None
        )

        self.eos_ids: set[int] = set(getattr(self.tokenizer, "eos_token_ids", []) or [])
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        for stop_tok in ("<|im_end|>", "<|endoftext|>"):
            try:
                enc_stop = self.tokenizer.encode(stop_tok, add_special_tokens=False)
                if len(enc_stop) == 1:
                    self.eos_ids.add(int(enc_stop[0]))
            except Exception:
                pass

        self.stats = {
            "requests_served": 0,
            "cumulative_prompt_tokens": 0,
            "cumulative_completion_tokens": 0,
            "cumulative_gpu_joules": 0.0,
            "last_decode_tps": 0.0,
            "last_gpu_watts": 0.0,
            "last_gpu_mj_per_tok": 0.0,
            "last_active_kv_mib": 0.0,
        }

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.__exit__(None, None, None)
            self._monitor = None

    def complete_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        speculative: bool = True,
    ) -> dict[str, Any]:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                rendered = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            prompt_ids = self.tokenizer.encode(rendered)
        else:
            joined = "\n".join(f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in messages) + "\nASSISTANT:"
            prompt_ids = self.tokenizer.encode(joined)

        max_new = max(1, min(int(max_tokens), 2048))
        with self._lock:
            mx.synchronize()
            self._monitor.begin()
            if speculative:
                raw_ids, st = self.engine.generate_speculative_b1(
                    prompt_ids, max_new_tokens=max_new, calibration_tokens=self.cal_tokens
                )
            else:
                raw_ids, st = self.engine.generate_greedy_b1(prompt_ids, max_new_tokens=max_new)
            mx.synchronize()
            telem = self._monitor.end()

            clean_ids = []
            finish_reason = "length"
            for tid in raw_ids:
                if tid in self.eos_ids:
                    finish_reason = "stop"
                    break
                clean_ids.append(tid)

            text = self.tokenizer.decode(clean_ids)
            joules = float(telem["gpu_joules"])
            watts = float(telem["gpu_watts"])
            mj_tok = (joules * 1000.0) / max(1, len(raw_ids))
            tps = float(st["decode_tok_per_sec"])
            kv_mib = float(st["active_kv_mib"])

            self.stats["requests_served"] += 1
            self.stats["cumulative_prompt_tokens"] += len(prompt_ids)
            self.stats["cumulative_completion_tokens"] += len(clean_ids)
            self.stats["cumulative_gpu_joules"] += joules
            self.stats["last_decode_tps"] = round(tps, 2)
            self.stats["last_gpu_watts"] = round(watts, 2)
            self.stats["last_gpu_mj_per_tok"] = round(mj_tok, 2)
            self.stats["last_active_kv_mib"] = round(kv_mib, 2)

            prefill_s = max(1e-6, float(st["prefill_seconds"]))
            active_mem_mib = float(mx.get_active_memory()) / (1024.0 * 1024.0)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(clean_ids),
                "total_tokens": len(prompt_ids) + len(clean_ids),
            },
            "apple_silicon_telemetry": {
                "engine": "SiliconLLM Native C++20 + Metal 4 NAX",
                "preset": self.meta.get("preset", "stock"),
                "decode_tok_per_sec": round(tps, 2),
                "decode_tok_s": round(tps, 2),
                "tokens_per_sweep": round(float(st["tokens_per_deep_sweep"]), 2),
                "prefill_ms": round(prefill_s * 1000.0, 2),
                "ttft_ms": round(prefill_s * 1000.0, 2),
                "prefill_tok_s": round(len(prompt_ids) / prefill_s, 1),
                "gpu_watts": round(watts, 2),
                "gpu_mj_per_token": round(mj_tok, 2),
                "mj_per_token": round(mj_tok, 2),
                "active_kv_mib": round(kv_mib, 2),
                "kv_cache_mib": round(kv_mib, 2),
                "active_mem_mib": round(active_mem_mib, 2),
                "zero_cloud_egress": True,
            },
        }


def create_http_server(runtime: SiliconInferenceRuntime, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            body = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": runtime.model_id,
                    "meta": runtime.meta,
                    "device": mx.device_info(),
                    "nax_available": bool(mx.metal.is_nax_available()),
                })
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": runtime.model_id, "object": "model", "owned_by": "silicon-llm-sovereign"}],
                })
            elif self.path == "/v1/telemetry":
                self._send_json(200, {"device": mx.device_info(), "telemetry": runtime.stats})
            elif self.path.startswith("/v1/sizing"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                bits = int(qs.get("bits", ["3"])[0])
                preset = "ultrafast" if bits <= 2 else "fast"
                rec = recommend_apple_silicon_sizing(
                    model_params_b=float(qs.get("params_b", ["30.5"])[0]),
                    concurrent_users=int(qs.get("users", ["16"])[0]),
                    context_length=int(qs.get("context", ["32768"])[0]),
                    preset=preset,
                )
                self._send_json(200, rec)
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/v1/sizing":
                rec = recommend_apple_silicon_sizing(
                    model_params_b=float(req.get("model_params_b", 30.5)),
                    concurrent_users=int(req.get("concurrent_users", 16)),
                    context_length=int(req.get("context_length", 32768)),
                    preset=str(req.get("preset", "o1")),
                    min_tok_per_sec_per_user=float(req.get("min_tok_per_sec_per_user", 25.0)),
                )
                self._send_json(200, rec)
                return

            if self.path == "/v1/chat/completions":
                messages = req.get("messages") or [{"role": "user", "content": str(req.get("prompt", ""))}]
                max_tokens = int(req.get("max_tokens", 256))
                speculative = bool(req.get("speculative", True))
                resp = runtime.complete_chat(messages, max_tokens=max_tokens, speculative=speculative)
                tel = resp["apple_silicon_telemetry"]
                headers = {
                    "X-Apple-Silicon-Engine": str(tel["engine"]),
                    "X-Apple-Silicon-Tok-Per-Sec": str(tel["decode_tok_per_sec"]),
                    "X-Apple-Silicon-GPU-Watts": str(tel["gpu_watts"]),
                    "X-Apple-Silicon-GPU-mJ-Per-Tok": str(tel["gpu_mj_per_token"]),
                    "X-Apple-Silicon-mJ-Per-Token": str(tel["mj_per_token"]),
                    "X-Apple-Silicon-Active-KV-MiB": str(tel["active_kv_mib"]),
                    "X-Apple-Silicon-KV-Cache-MiB": str(tel["kv_cache_mib"]),
                }
                self._send_json(200, resp, extra_headers=headers)
                return

            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

    return ThreadingHTTPServer((host, port), Handler)


def run_http_server(model_path_or_repo: str, host: str = "127.0.0.1", port: int = 8080) -> None:
    runtime = SiliconInferenceRuntime(model_path_or_repo)
    srv = create_http_server(runtime, host=host, port=port)
    actual_port = srv.server_address[1]
    print(f"SiliconLLM Sovereign OpenAI Server listening on http://{host}:{actual_port}/v1 (model={model_path_or_repo})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        runtime.close()
