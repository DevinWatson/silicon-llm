"""Empirical Apple Silicon Compute-Placement Benchmark (`Core ML ANE` vs `Core ML GPU` vs `CPU` vs `Metal 4 NAX`).

Builds a dependency-free Core ML `specificationVersion=3` NeuralNetwork `.mlmodel` using Apple's
`ml-ane-transformers` `1x1 Convolution` `(C, 1, S)` layout (`6-layer 2048->2048` projection stack = `48.0 MiB` FP16 weights),
compiles it via Apple's native `coremlcompiler`, and executes `MLModel.prediction` in Swift across:
  1. `MLComputeUnits.cpuOnly`            (ARMv9 CPU / AMX)
  2. `MLComputeUnits.cpuAndGPU`          (Core ML Metal FP16)
  3. `MLComputeUnits.cpuAndNeuralEngine` (16-Core Apple Neural Engine / ANE)
alongside `SiliconLLM` Metal 4 `NAX` (`BF16` and `3-Bit` Fused `qmv`/`qmm`) at `S=1` (`B=1` token decode) and
`S=64` (dense prefill / batch embedding), capturing live post-warmup `libIOReport` `ANE W`, `GPU W`, and `CPU W`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any
import mlx.core as mx
import numpy as np

try:
    from profile_silicon_llm import SiliconTelemetryMonitor
except ImportError:
    from silicon_llm.profile_silicon_llm import SiliconTelemetryMonitor

ROOT = Path(__file__).resolve().parent
DYLIB_PATH = ROOT / "native" / "libioreport_telemetry.dylib"


def _varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_num: int, wire_type: int) -> bytes:
    return _varint((field_num << 3) | wire_type)


def _bytes_field(field_num: int, payload: bytes) -> bytes:
    return _tag(field_num, 2) + _varint(len(payload)) + payload


def _str_field(field_num: int, text: str) -> bytes:
    return _bytes_field(field_num, text.encode("utf-8"))


def _uint_field(field_num: int, val: int) -> bytes:
    return _tag(field_num, 0) + _varint(val)


def _tensor_feature_desc(name: str, shape: list[int]) -> bytes:
    packed_shape = b"".join(_varint(d) for d in shape)
    arr_type = _bytes_field(1, packed_shape) + _uint_field(2, 65568)
    feat_type = _bytes_field(5, arr_type)
    return _str_field(1, name) + _bytes_field(3, feat_type)


def _conv1x1_fp16_layer(name: str, inp: str, out: str, c_in: int, c_out: int, fp16_bytes: bytes) -> bytes:
    weights = _bytes_field(2, fp16_bytes)
    conv = (
        _uint_field(1, c_out)
        + _uint_field(2, c_in)
        + _uint_field(3, 1)
        + _uint_field(20, 1)
        + _uint_field(20, 1)
        + _bytes_field(50, b"")
        + _bytes_field(90, weights)
    )
    return _str_field(1, name) + _str_field(2, inp) + _str_field(3, out) + _bytes_field(100, conv)


def build_ane_stack_mlmodel(path: Path, dim: int = 2048, num_layers: int = 6, seq_len: int = 1) -> None:
    rng = np.random.default_rng(42)
    desc = (
        _bytes_field(1, _tensor_feature_desc("x", [dim, 1, seq_len]))
        + _bytes_field(10, _tensor_feature_desc("y", [dim, 1, seq_len]))
    )
    layers_bin = bytearray()
    prev = "x"
    for i in range(num_layers):
        nxt = "y" if i == num_layers - 1 else f"h{i}"
        w = (rng.standard_normal((dim, dim), dtype=np.float32) * 0.02).astype(np.float16).tobytes()
        layers_bin += _bytes_field(1, _conv1x1_fp16_layer(f"proj_{i}", prev, nxt, dim, dim, w))
        prev = nxt
    model_bin = _uint_field(1, 3) + _bytes_field(2, desc) + _bytes_field(500, bytes(layers_bin))
    path.write_bytes(model_bin)


SWIFT_RUNNER = r"""
import CoreML
import Darwin
import Foundation

typealias CreateFn = @convention(c) () -> UnsafeMutableRawPointer?
typealias BeginFn = @convention(c) (UnsafeMutableRawPointer?) -> Void
typealias EndFn = @convention(c) (UnsafeMutableRawPointer?, UnsafeMutablePointer<CChar>?, Int32) -> Int32
typealias DestroyFn = @convention(c) (UnsafeMutableRawPointer?) -> Void

let args = CommandLine.arguments
let dylibPath = args[1]
let modelPath = URL(fileURLWithPath: args[2])
let unitName = args[3]
let dim = Int(args[4])!
let seqLen = Int(args[5])!
let warmup = Int(args[6])!
let iters = Int(args[7])!

let handle = dlopen(dylibPath, RTLD_NOW)!
let createTelem = unsafeBitCast(dlsym(handle, "silicon_telemetry_create"), to: CreateFn.self)
let beginTelem = unsafeBitCast(dlsym(handle, "silicon_telemetry_begin"), to: BeginFn.self)
let endTelem = unsafeBitCast(dlsym(handle, "silicon_telemetry_end_json"), to: EndFn.self)
let destroyTelem = unsafeBitCast(dlsym(handle, "silicon_telemetry_destroy"), to: DestroyFn.self)

let cfg = MLModelConfiguration()
switch unitName {
case "ane": cfg.computeUnits = .cpuAndNeuralEngine
case "gpu": cfg.computeUnits = .cpuAndGPU
default:    cfg.computeUnits = .cpuOnly
}

let model = try MLModel(contentsOf: modelPath, configuration: cfg)
let arr = try MLMultiArray(shape: [NSNumber(value: dim), 1, NSNumber(value: seqLen)], dataType: .float32)
let ptr = arr.dataPointer.bindMemory(to: Float32.self, capacity: dim * seqLen)
for i in 0..<(dim * seqLen) { ptr[i] = Float32((i % 17) - 8) * 0.05 }
let provider = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: arr)])

for _ in 0..<warmup {
    _ = try model.prediction(from: provider)
}

let ctx = createTelem()
beginTelem(ctx)
let t0 = CFAbsoluteTimeGetCurrent()
for _ in 0..<iters {
    _ = try model.prediction(from: provider)
}
let elapsed = CFAbsoluteTimeGetCurrent() - t0
var buf = [CChar](repeating: 0, count: 65536)
_ = endTelem(ctx, &buf, 65536)
destroyTelem(ctx)
let telemStr = String(cString: buf)
print(String(format: "{\"elapsed_s\": %.6f, \"iters\": %d, \"telemetry\": %@}", elapsed, iters, telemStr))
"""


def run_placement_benchmark(dim: int = 2048, num_layers: int = 6) -> dict[str, Any]:
    compiler = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"
    if not Path(compiler).exists():
        found = shutil.which("coremlcompiler")
        if not found:
            raise RuntimeError("coremlcompiler not found")
        compiler = found

    env = dict(os.environ)
    if Path("/Applications/Xcode.app/Contents/Developer").exists():
        env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"

    results: list[dict[str, Any]] = []
    weights_fp16_mib = (num_layers * dim * dim * 2) / (1024.0 * 1024.0)

    with tempfile.TemporaryDirectory(prefix="silicon_ane_") as td, SiliconTelemetryMonitor() as mon:
        td_path = Path(td)
        swift_src = td_path / "runner.swift"
        swift_bin = td_path / "runner"
        swift_src.write_text(SWIFT_RUNNER, encoding="utf-8")
        subprocess.run(["swiftc", "-O", str(swift_src), "-o", str(swift_bin)], check=True, env=env)

        for seq_len, regime, iters in [
            (1, "B=1 Autoregressive Token Decode (Memory-Bandwidth Bound)", 400),
            (64, "S=64 Dense Prefill / Embedding Batch (Compute-Throughput Bound)", 220),
        ]:
            mlmodel_path = td_path / f"stack_s{seq_len}.mlmodel"
            compiled_dir = td_path / f"compiled_s{seq_len}"
            compiled_dir.mkdir(exist_ok=True)
            build_ane_stack_mlmodel(mlmodel_path, dim=dim, num_layers=num_layers, seq_len=seq_len)
            subprocess.run([compiler, "compile", str(mlmodel_path), str(compiled_dir)], check=True, env=env, capture_output=True)
            mlmodelc = next(compiled_dir.glob("*.mlmodelc"))

            for unit_key, unit_label in [
                ("cpu", "Core ML `.cpuOnly` (ARMv9 AMX / BNNS)"),
                ("gpu", "Core ML `.cpuAndGPU` (Core ML Metal FP16)"),
                ("ane", "Core ML `.cpuAndNeuralEngine` (16-Core ANE FP16)"),
            ]:
                proc = subprocess.run(
                    [str(swift_bin), str(DYLIB_PATH), str(mlmodelc), unit_key, str(dim), str(seq_len), "25", str(iters)],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                out = json.loads(proc.stdout.strip().splitlines()[-1])
                telem = out["telemetry"]
                elapsed_s = float(out["elapsed_s"])
                ms_per_step = (elapsed_s * 1000.0) / iters
                tok_per_s = (seq_len * iters) / elapsed_s
                ane_w = float(telem.get("ane_watts", 0.0))
                gpu_w = float(telem.get("gpu_watts", 0.0))
                cpu_w = float(telem.get("cpu_watts", 0.0))
                active_w = ane_w + gpu_w + cpu_w
                mj_per_tok = (active_w * elapsed_s * 1000.0) / (seq_len * iters)
                results.append({
                    "seq_len": seq_len,
                    "regime": regime,
                    "backend": unit_label,
                    "weights_mib": round(weights_fp16_mib, 1),
                    "ms_per_step": round(ms_per_step, 3),
                    "tokens_per_sec": round(tok_per_s, 1),
                    "ane_watts": round(ane_w, 2),
                    "gpu_watts": round(gpu_w, 2),
                    "cpu_watts": round(cpu_w, 2),
                    "soc_mj_per_tok": round(mj_per_tok, 3),
                })

            ws_bf16 = [mx.random.normal((dim, dim)).astype(mx.bfloat16) * 0.02 for _ in range(num_layers)]
            ws_q3 = [mx.quantize(w, group_size=64, bits=3) for w in ws_bf16]
            x_mx = mx.random.normal((seq_len, dim)).astype(mx.bfloat16)
            mx.eval(x_mx, *ws_bf16, *[t for q in ws_q3 for t in q])

            for mlx_label, is_q3, w_mib in [
                ("`SiliconLLM` Metal 4 `NAX` (`BF16`)", False, weights_fp16_mib),
                ("`SiliconLLM` Metal 4 `NAX` (`3-Bit` Fused `qmv`/`qmm`)", True, weights_fp16_mib * (3.5 / 16.0)),
            ]:
                def _run_once():
                    h = x_mx
                    if is_q3:
                        for qw, qs, qb in ws_q3:
                            h = mx.quantized_matmul(h, qw, qs, qb, transpose=True, group_size=64, bits=3)
                    else:
                        for w in ws_bf16:
                            h = h @ w.T
                    return h

                for _ in range(25):
                    mx.eval(_run_once())
                mx.synchronize()
                real_iters = iters * 4
                mon.begin()
                t0 = time.perf_counter()
                for _ in range(real_iters):
                    mx.eval(_run_once())
                mx.synchronize()
                dt = time.perf_counter() - t0
                telem = mon.end()
                ms_per_step = (dt * 1000.0) / real_iters
                tok_per_s = (seq_len * real_iters) / dt
                ane_w = float(telem.get("ane_watts", 0.0))
                gpu_w = float(telem.get("gpu_watts", 0.0))
                cpu_w = float(telem.get("cpu_watts", 0.0))
                mj_per_tok = ((ane_w + gpu_w + cpu_w) * dt * 1000.0) / (seq_len * real_iters)
                results.append({
                    "seq_len": seq_len,
                    "regime": regime,
                    "backend": mlx_label,
                    "weights_mib": round(w_mib, 1),
                    "ms_per_step": round(ms_per_step, 3),
                    "tokens_per_sec": round(tok_per_s, 1),
                    "ane_watts": round(ane_w, 2),
                    "gpu_watts": round(gpu_w, 2),
                    "cpu_watts": round(cpu_w, 2),
                    "soc_mj_per_tok": round(mj_per_tok, 3),
                })

    out_path = ROOT / "results" / "compute_placement_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"dim": dim, "num_layers": num_layers, "weights_fp16_mib": round(weights_fp16_mib, 1), "placements": results}
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    rep = run_placement_benchmark()
    for row in rep["placements"]:
        print(
            f"[S={row['seq_len']:2d}] {row['backend']:54s} | {row['ms_per_step']:7.3f} ms | "
            f"{row['tokens_per_sec']:9.1f} tok/s | ANE={row['ane_watts']:5.2f}W GPU={row['gpu_watts']:5.2f}W CPU={row['cpu_watts']:5.2f}W | "
            f"{row['soc_mj_per_tok']:6.3f} mJ/tok"
        )
