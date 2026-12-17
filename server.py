"""OpenAI-Compatible Sovereign HTTP Server (`/v1/chat/completions`) with Live `libIOReport` Silicon Telemetry.

Wraps Zero-Python C++20 `NativeSiliconEngine` + `SiliconTelemetryMonitor` in a zero-dependency HTTP server
that works out-of-the-box with OpenAI SDKs, Swift `URLSession` (`SiliconLLMKit`), LangChain, and Xcode tools,
surfacing live Apple Silicon `tok/s`, `GPU Watts`, `mJ/token`, and active KV `MiB` on every response.
"""
from __future__ import annotations

import argparse
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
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
        self.draft_engine = None
        self.draft_k = 8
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
            if speculative and self.draft_engine is not None:
                raw_ids, st = self.engine.generate_neural_spec_b1(
                    self.draft_engine, prompt_ids, max_new_tokens=max_new, draft_k=self.draft_k, adaptive_k=True
                )
            elif speculative:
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
                    "tp_world_size": int(getattr(runtime, "tp_world_size", 1)),
                    "rdma_fabric": getattr(runtime, "rdma_fabric", "Single-Node UMA"),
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


# ---------------------------------------------------------------------------
# Dual-Node 3x 80 Gbps (240 Gbps) Thunderbolt 5 RDMA TP=2 Distributed Server
# ---------------------------------------------------------------------------
def _resolve_model_path(model_path_or_repo: str) -> str:
    p = Path(model_path_or_repo).expanduser()
    if p.exists():
        return str(p)
    cached = Path.home() / ".cache" / "huggingface" / "silicon_llm_models" / model_path_or_repo
    if cached.exists():
        return str(cached)
    return model_path_or_repo


class DistributedTP2Runtime:
    """Rank-0 HTTP-facing runtime coordinating lockstep 2-node 3x TB5 Silicon3RailRDMA TP=2 inference."""

    def __init__(
        self,
        model_path_or_repo: str,
        rdma_grp: Any,
        peer_conn: socket.socket,
        *,
        draft_model: str | None = None,
        draft_k: int = 8,
    ) -> None:
        from benchmark_3xtb5_hillclimb import _StreamingTPEngine, _enable_metal_wired_residency, _shard_model_tp2, _weight_mib

        _enable_metal_wired_residency()
        self.model_id = str(model_path_or_repo)
        self.draft_model_id = str(draft_model) if draft_model else None
        self.draft_k = int(draft_k)
        self.tp_world_size = 2
        self.rdma_fabric = "3x 80 Gbps Thunderbolt 5 Silicon3RailRDMA (240 Gbps)"
        self._rdma_grp = rdma_grp
        self._peer_conn = peer_conn
        self._peer_rfile = peer_conn.makefile("r", encoding="utf-8")
        self._lock = threading.Lock()

        resolved = _resolve_model_path(self.model_id)
        model, self.tokenizer, self.meta = load_silicon_checkpoint(resolved, lazy=True)
        _shard_model_tp2(model, rank=0, world_size=2, shard_lm_head=True)
        mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()

        local_mib = _weight_mib(model)
        use_cpu_pin = local_mib > 42000.0
        self.meta = {
            **self.meta,
            "tp_world_size": 2,
            "per_node_weight_mib": round(local_mib, 1),
            "cpu_pin_1x_residency": use_cpu_pin,
            "draft_model": self.draft_model_id,
            "draft_k": self.draft_k if self.draft_model_id else None,
        }
        self.engine = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=use_cpu_pin)
        del model
        gc.collect()
        mx.clear_cache()

        self.draft_engine = None
        if self.draft_model_id:
            d_resolved = _resolve_model_path(self.draft_model_id)
            d_model, _, _ = load_silicon_checkpoint(d_resolved, lazy=False)
            self.draft_engine = _StreamingTPEngine(d_model, tp_group_ptr=None, cpu_pin=False)
            del d_model
            gc.collect()
            mx.clear_cache()

        cal_file = (
            Path(__file__).resolve().parent / "data"
            if (Path(__file__).resolve().parent / "data").exists()
            else Path(__file__).resolve().parent.parent / "adaptive" / "data"
        ) / "books.train"
        self.cal_tokens = (
            np.array(self.tokenizer.encode(cal_file.read_text(encoding="utf-8", errors="ignore")[:280_000]), dtype=np.int32)
            if cal_file.exists()
            else None
        )
        self.engine.warm(self.cal_tokens, warm_4k=False, max_batch=1)
        rdma_grp.barrier()

        self._monitor = SiliconTelemetryMonitor()
        self._monitor.__enter__()

        self.eos_ids: set[int] = set(getattr(self.tokenizer, "eos_token_ids", []) or [])
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        for stop_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            try:
                enc_stop = self.tokenizer.encode(stop_tok, add_special_tokens=False)
                if len(enc_stop) == 1:
                    self.eos_ids.add(int(enc_stop[0]))
            except Exception:
                pass

        self.stats = {
            "tp_world_size": 2,
            "rdma_fabric": self.rdma_fabric,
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
        try:
            self._peer_conn.sendall((json.dumps({"cmd": "shutdown"}) + "\n").encode("utf-8"))
        except Exception:
            pass
        try:
            self._peer_rfile.close()
            self._peer_conn.close()
        except Exception:
            pass
        if self._monitor is not None:
            self._monitor.__exit__(None, None, None)
            self._monitor = None
        try:
            self._rdma_grp.close()
        except Exception:
            pass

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
            cmd = {"cmd": "chat", "prompt_ids": prompt_ids, "max_tokens": max_new, "speculative": speculative}
            self._peer_conn.sendall((json.dumps(cmd) + "\n").encode("utf-8"))
            self._rdma_grp.barrier()

            mx.synchronize()
            self._monitor.begin()
            if speculative and self.draft_engine is not None:
                raw_ids, st = self.engine.generate_neural_spec_b1(
                    self.draft_engine, prompt_ids, max_new_tokens=max_new, draft_k=self.draft_k, adaptive_k=True
                )
            elif speculative:
                raw_ids, st = self.engine.generate_speculative_b1(
                    prompt_ids, max_new_tokens=max_new, calibration_tokens=self.cal_tokens
                )
            else:
                raw_ids, st = self.engine.generate_greedy_b1(prompt_ids, max_new_tokens=max_new)
            mx.synchronize()
            t0 = self._monitor.end()

            peer_line = self._peer_rfile.readline()
            t1 = json.loads(peer_line) if peer_line else {"gpu_watts": 0.0, "gpu_joules": 0.0}

            clean_ids = []
            finish_reason = "length"
            for tid in raw_ids:
                if tid in self.eos_ids:
                    finish_reason = "stop"
                    break
                clean_ids.append(tid)

            text = self.tokenizer.decode(clean_ids)
            joules = float(t0["gpu_joules"]) + float(t1.get("gpu_joules", 0.0))
            watts = float(t0["gpu_watts"]) + float(t1.get("gpu_watts", 0.0))
            mj_tok = (joules * 1000.0) / max(1, len(raw_ids))
            tps = float(st["decode_tok_per_sec"])
            kv_mib = float(st["active_kv_mib"]) * 2.0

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
                "engine": "SiliconLLM C++20 TP=2 + 3x TB5 Silicon3RailRDMA (240 Gbps)",
                "preset": self.meta.get("preset", "tp2-3xtb5"),
                "tp_world_size": 2,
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


def run_tp2_worker(
    model_path_or_repo: str,
    host: str,
    port: int,
    coord_ip: str,
    ctrl_port: int,
    draft_model: str | None = None,
    draft_k: int = 8,
) -> None:
    import signal
    from benchmark_3xtb5_hillclimb import _StreamingTPEngine, _enable_metal_wired_residency, _load_silicon_rdma_group, _shard_model_tp2, _weight_mib

    rdma_grp = _load_silicon_rdma_group()
    rank = rdma_grp.rank()

    if rank == 0:
        lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lsock.bind(("0.0.0.0", ctrl_port))
        lsock.listen(1)
        rdma_grp.barrier()
        peer_conn, _ = lsock.accept()
        lsock.close()
        runtime = DistributedTP2Runtime(
            model_path_or_repo, rdma_grp, peer_conn, draft_model=draft_model, draft_k=draft_k
        )
        srv = create_http_server(runtime, host=host, port=port)
        actual_port = srv.server_address[1]

        def _handle_sigterm(signum: int, frame: Any) -> None:
            threading.Thread(target=srv.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        draft_suffix = f", draft={draft_model} K={draft_k}" if draft_model else ""
        print(
            f"SiliconLLM 2-Node 3x TB5 (240 Gbps) Sovereign OpenAI Server listening on "
            f"http://{host}:{actual_port}/v1 (model={model_path_or_repo}, TP=2{draft_suffix})",
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            runtime.close()
    else:
        _enable_metal_wired_residency()
        rdma_grp.barrier()
        sock = socket.create_connection((coord_ip, ctrl_port), timeout=30.0)
        sock.settimeout(None)
        rfile = sock.makefile("r", encoding="utf-8")

        resolved = _resolve_model_path(model_path_or_repo)
        model, tokenizer, _ = load_silicon_checkpoint(resolved, lazy=True)
        _shard_model_tp2(model, rank=1, world_size=2, shard_lm_head=True)
        mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()

        local_mib = _weight_mib(model)
        eng = _StreamingTPEngine(model, tp_group_ptr=rdma_grp, cpu_pin=(local_mib > 42000.0))
        del model
        gc.collect()
        mx.clear_cache()

        draft_eng = None
        if draft_model:
            d_resolved = _resolve_model_path(draft_model)
            d_model, _, _ = load_silicon_checkpoint(d_resolved, lazy=False)
            draft_eng = _StreamingTPEngine(d_model, tp_group_ptr=None, cpu_pin=False)
            del d_model
            gc.collect()
            mx.clear_cache()

        cal_file = (
            Path(__file__).resolve().parent / "data"
            if (Path(__file__).resolve().parent / "data").exists()
            else Path(__file__).resolve().parent.parent / "adaptive" / "data"
        ) / "books.train"
        cal_tokens = (
            np.array(tokenizer.encode(cal_file.read_text(encoding="utf-8", errors="ignore")[:280_000]), dtype=np.int32)
            if cal_file.exists()
            else None
        )
        eng.warm(cal_tokens, warm_4k=False, max_batch=1)
        rdma_grp.barrier()

        with SiliconTelemetryMonitor() as mon:
            while True:
                line = rfile.readline()
                if not line:
                    break
                msg = json.loads(line)
                if msg.get("cmd") == "shutdown":
                    break
                if msg.get("cmd") == "chat":
                    rdma_grp.barrier()
                    mx.synchronize()
                    mon.begin()
                    if msg.get("speculative", True) and draft_eng is not None:
                        eng.generate_neural_spec_b1(
                            draft_eng, msg["prompt_ids"], max_new_tokens=int(msg["max_tokens"]), draft_k=int(draft_k), adaptive_k=True
                        )
                    elif msg.get("speculative", True):
                        eng.generate_speculative_b1(
                            msg["prompt_ids"], max_new_tokens=int(msg["max_tokens"]), calibration_tokens=cal_tokens
                        )
                    else:
                        eng.generate_greedy_b1(msg["prompt_ids"], max_new_tokens=int(msg["max_tokens"]))
                    mx.synchronize()
                    t1 = mon.end()
                    sock.sendall((json.dumps({"gpu_watts": float(t1["gpu_watts"]), "gpu_joules": float(t1["gpu_joules"])}) + "\n").encode("utf-8"))
        rfile.close()
        sock.close()
        rdma_grp.close()


def launch_tp2_http_server(
    model_path_or_repo: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    peer_ssh: str | None = None,
    draft_model: str | None = None,
    draft_k: int = 8,
) -> None:
    from benchmark_3xtb5_hillclimb import RDMA_RAILS, STUDIO1_LAN_IP, STUDIO2_LAN_IP, STUDIO2_SSH

    peer = peer_ssh or STUDIO2_SSH
    ctrl_port = port + 1
    root = Path(__file__).resolve().parent
    mlx_launch = str(Path(sys.executable).parent / "mlx.launch")
    subprocess.run(["scp", "-q", str(Path(__file__).resolve()), f"{peer}:~/Desktop/appleai/silicon_llm/server.py"], check=True)
    subprocess.run(["scp", "-q", str(root / "checkpoint.py"), f"{peer}:~/Desktop/appleai/silicon_llm/checkpoint.py"], check=True)

    hostfile = {
        "backend": "jaccl",
        "envs": [
            "MLX_METAL_FAST_SYNCH=1",
            f"SILICON_RDMA_DEVICES={','.join(RDMA_RAILS)}",
        ],
        "hosts": [
            {"ssh": "127.0.0.1", "ips": [STUDIO1_LAN_IP], "rdma": [None, RDMA_RAILS]},
            {"ssh": peer, "ips": [STUDIO2_LAN_IP], "rdma": [RDMA_RAILS, None]},
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir="/tmp", delete=False) as hf:
        json.dump(hostfile, hf)
        hf_path = hf.name

    try:
        cmd = [
            mlx_launch,
            "--hostfile",
            hf_path,
            "--starting-port",
            "32810",
            "--cwd",
            str(root),
            "--python",
            sys.executable,
            "--",
            "server.py",
            "--tp2-worker",
            "--model",
            model_path_or_repo,
            "--host",
            host,
            "--port",
            str(port),
            "--coord-ip",
            STUDIO1_LAN_IP,
            "--ctrl-port",
            str(ctrl_port),
            "--draft-k",
            str(draft_k),
        ]
        if draft_model:
            cmd += ["--draft-model", draft_model]
        subprocess.run(cmd, check=True)
    finally:
        Path(hf_path).unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SiliconLLM Sovereign OpenAI HTTP Server (1-Node or 2-Node 3x TB5 TP=2)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft-model", default=None, help="Optional tiny replicated neural draft model (0 RDMA syncs in TP=2)")
    ap.add_argument("--draft-k", type=int, default=8, help="Draft depth K for neural speculation (default: 8)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--tp2", action="store_true", help="Launch across 2 Mac Studios via 3x TB5 Silicon3RailRDMA")
    ap.add_argument("--peer", default=None, help="SSH alias for peer Mac Studio (default: studio2)")
    ap.add_argument("--tp2-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--coord-ip", default="127.0.0.1", help=argparse.SUPPRESS)
    ap.add_argument("--ctrl-port", type=int, default=8081, help=argparse.SUPPRESS)
    ns = ap.parse_args()

    if ns.tp2_worker:
        run_tp2_worker(ns.model, ns.host, ns.port, ns.coord_ip, ns.ctrl_port, draft_model=ns.draft_model, draft_k=ns.draft_k)
    elif ns.tp2:
        launch_tp2_http_server(
            ns.model, host=ns.host, port=ns.port, peer_ssh=ns.peer, draft_model=ns.draft_model, draft_k=ns.draft_k
        )
    else:
        run_http_server(ns.model, host=ns.host, port=ns.port)
