# `SiliconLLM` — Local Open-Weight LLM Runtime & Hybrid Enterprise Reference Stack for Apple Silicon

> **Architecture Split (2026 Release):**
> - **Zero-Python Inference Runtime (`native/libsilicon_engine.dylib`, `native/libfast_gptq.dylib`):** Native **C++20 + custom Metal 4 + Hardware `NAX`** decode loop, fused `FWHT`/`GatedDeltaNet` shaders, and ARMv9 UMA speculative tree drafter with zero Python dispatch during token generation.
> - **Python Tooling & Evaluation Layer (top-level `.py` files):** Offline `.safetensors` quantization/conversion, reproducible benchmark harnesses, OpenAI-compatible HTTP (`server.py`), and JSON-RPC 2.0 `stdio` MCP (`mcp_server.py`) servers.
> - **Native Swift 6 Integration (`integrations/swift/SiliconLLMKit`):** `FoundationModels` + `PrivateCloudCompute` + `AppIntents` hybrid router and PII/PHI redaction kit.
>
> **Reference Hardware:** Apple M5 Max (`128 GiB` UMA, `40-core` GPU, `16-core` ANE, macOS 27.2) & Dual-Node `2x` Mac Studio M5 Max (`256 GiB` UMA) over `80 Gbps` Thunderbolt 5 Hardware RDMA (`jaccl`). Portable build supports `M1–M5` Macs on macOS 15+.

---

## Executive Highlights (Empirically Verified on Apple M5 Max & Dual-Node TB5 RDMA Cluster)

- **`1,738 tok/s` (`1B`), `1,314 tok/s` (`1.5B`), `349.4 tok/s` (`7.6B` Dense), & `202.1 tok/s` (`30.5B` 128-Expert MoE) on a Single Mac:** Up to **`11.9x` faster** than `BF16` and **`58%` lower `mJ/token`** (`26.90` $\to$ **`11.15 mJ/token`** via live `libIOReport` hardware energy counters), with **3-bit Hadamard-GPTQ beating stock 4-bit perplexity** across dense and MoE models (`48.38` vs `50.56` on `Qwen2.5-1.5B`; `46.75` vs `48.01` on `OLMoE-1B-7B`).
- **`11,745 tok/s` (`0.5B`), `3,646 tok/s` (`1.5B` @ `B=32x4K`), & `1,427.8 tok/s` (`30.5B` MoE @ `B=64` Fleet):** Continuous multi-user serving with **`74.7%` smaller 32K KV cache** (`3,072 MiB` $\to$ **`777 MiB`** on `Qwen3-30B-A3B` via 3:1 `O(1)` `GatedDeltaNet`).
- **Dual-Node `80 Gbps` Thunderbolt 5 Hardware RDMA (`jaccl`, `256 GiB` Combined UMA):** `22.4 µs` small-collective RDMA latency (**`6.87x` faster** than TCP `ring` over the same TB5 cable) and `8.82 GB/s` (`70.6 Gbps`) payload bandwidth — accelerating `Llama-3.3-70B` 4-bit single-stream decode by **`+47%` (`13.7` $\to$ `20.2 tok/s`)** and unlocking **`135.3 GiB` `Llama-3.3-70B` Full `BF16` (`6.33 tok/s`)** beyond a single Mac's `128 GiB` physical ceiling.
- **Full Apple Platform & Enterprise Stack:**
  - **Instant `<0.2s` `.safetensors` Checkpoint Reload** (`191 ms` cold load on `7.6B` 3-bit) & portable `M1–M5` C++20/Metal build (`silicon-llm convert | chat | serve | mcp | sizing`).
  - **OpenAI-Compatible HTTP Server (`server.py`) & JSON-RPC 2.0 `stdio` MCP Server (`mcp_server.py`)** streaming live `X-Apple-Silicon-Tok-Per-Sec`, `GPU Watts`, and `mJ/token` headers to Xcode Agentic Coding, Claude Desktop, and enterprise apps.
  - **Native Swift 6 Package (`integrations/swift/SiliconLLMKit`)** uniting **Tier 1 On-Device Apple Foundation Models (`SystemLanguageModel.default`)**, **Tier 2 Sovereign `SiliconLLM`**, and **Tier 3 Apple Private Cloud Compute (`PrivateCloudComputeLanguageModel()`)** with zero-latency HIPAA/FINRA PII/PHI redaction and Siri / Shortcuts **`AppIntents`**.
  - **3-Year Local TCO of `$0.070 / 1M` Tokens (`33-Day` Payback vs. Frontier Cloud APIs, `<$0.009 / 1M` Tokens Electricity; break-even crossover vs. tier-matched `$0.21/1M` APIs explicitly mapped below `~12–15%` utilization).**

---

## System Architecture: Co-Executing Every Silicon Block on Apple Unified Memory

```mermaid
flowchart TB
    subgraph Apps["Enterprise Applications & Developer Tooling (macOS 27 / iOS 27)"]
        SwiftPkg["Swift 6 SiliconLLMKit\n(AppIntents + Siri / Shortcuts)"]
        MCPClient["Xcode Agentic Coding / MCP Clients\n(JSON-RPC 2.0 stdio)"]
        OpenAISDK["OpenAI Python / TypeScript SDKs\n(POST /v1/chat/completions)"]
    end

    SwiftPkg --> Router["3-Tier Enterprise HybridAIRouter\n(HIPAA MRN / SSN / Secret Guard + Context Sizer)"]
    MCPClient --> Router

    Router -->|"Tier 1: Short (<2K) Non-Regulated"| AFM["Apple FoundationModels.framework\nSystemLanguageModel.default (16-Core ANE • 0.18 mJ/tok)"]
    Router -->|"Tier 3: Attested Burst (PII Redacted)"| PCC["Apple Private Cloud Compute\nPrivateCloudComputeLanguageModel()"]
    Router -->|"Tier 2: Regulated PHI/FINRA, SQL/Code,\nCustom 7B-70B, or 32K-128K RAG"| Engine["Sovereign SiliconLLM C++20 Engine\n(Zero External Egress)"]
    OpenAISDK --> Engine

    subgraph SiliconNode["Apple Silicon Unified Memory Node / Dual-Node TB5 RDMA Pod"]
        CPU["18-Core ARMv9 CPU (L1d/SLC)\nSessionTreeDrafter + StateCell128\n(0.40-1.19 µs 8-Node Speculative Tree)"]
        GPU["40-Core Metal 4 GPU + Hardware NAX\n• Fused RMSNorm/SwiGLU + Simdgroup FWHT\n• 2/3-Bit Hadamard-Cholesky GPTQ in affine_qmm_t_nax\n• Fused 3:1 O(1) GatedDeltaNet + Counting-Sort MoE"]
        Telem["libIOReport Hardware Telemetry\n(20 ms Anti-Wrap nJ Integrator -> W & mJ/tok)"]
        CPU <-->|"Zero-Copy Pointer Share\n(614 GB/s UMA)"| GPU
        GPU --- Telem
    end

    Engine --> SiliconNode
    SiliconNode <-->|"80 Gbps Thunderbolt 5 Hardware RDMA\n(jaccl over rdma_en9 • 22.4 µs all_sum)"| PeerNode["Peer Mac Studio M5 Max\n(256-512 GiB Combined Sovereign UMA)"]
```

---

## Four Core Silicon-Co-Designed Architecture Pillars

1. **Pillar 1 — Metal Simdgroup Fast Walsh-Hadamard Transform (FWHT) + Multi-Core C++20 Block-Cholesky GPTQ ([hadamard_metal.py](hadamard_metal.py), [native/fast_gptq.cpp](native/fast_gptq.cpp)):**
   Eliminates activation/weight outliers via zero-barrier register-only `simd_shuffle_xor` `FWHT-{256,128,64}` fused directly into `RMSNorm`, `SwiGLU`, and multi-head `BHLD->BHDL` attention output transpose (`cpp_transpose_bhld_fwht_multi`), paired with Accelerate + Grand Central Dispatch Block-Cholesky Hessian GPTQ packed directly into MLX's native `affine_qmm_t_nax` tensor-core layout (`0.0 ns` dequantization overhead).
2. **Pillar 2 — Lossless Two-Tier UMA CPU/GPU Co-Executed Tree Speculation ([native/uma_engram.cpp](native/uma_engram.cpp), [native/state_cell.h](native/state_cell.h)):**
   Exploits Unified Memory zero-copy visibility: an L1d-resident C++20 `SessionTreeDrafter` on ARMv9 P-cores drafts an 8-token prefix tree in `1.19 µs` (combining a live O(1) `14..2`-gram prompt/session suffix index with a `StateCell128` corpus backoff table), which the Metal 4 `NAX` GPU verifies in a single parallel tree-causal `L = 8` matrix pass (**100% lossless target distribution**, `1.7–6.1` verified tokens/sweep).
3. **Pillar 3 — 3:1 Hybrid `O(1)`-State `GatedDeltaNet` + `W = 64` Pinned-Sink Micro-Window ([hybrid_deltanet.py](hybrid_deltanet.py)):**
   Replaces `75%` of quadratic attention layers (`21/28` on `7B`, `36/48` on `30.5B`) with constant-memory recurrent associative state (`S_t = alpha_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`) plus `4` attention sinks and `60` local tokens inside custom single-dispatch Metal kernels, shrinking `32K` KV caches by **`3.95x`** (`3,072` $\to$ `777 MiB`).
4. **Pillar 4 — Zero-Python C++20 Graph Runner + Counting-Sort `NAX` MoE Dispatch ([native/silicon_engine.cpp](native/silicon_engine.cpp), [cpp_engine.py](cpp_engine.py)):**
   Eliminates Python interpreter dispatch from the decode loop (`0.7 µs` inter-command-buffer GPU gap under `QOS_CLASS_USER_INTERACTIVE`) and introduces a `12 µs` GPU expert counting sort (`cpp_moe_counting_sort`) that unlocks MLX's `gather_qmm_rhs` `NAX` tensor-core path (`2.41x` faster `B = 32` MoE serving).

---

## Quickstart (`M1 / M2 / M3 / M4 / M5` Mac, macOS 15+)

### 1. Build Native C++20 / Metal / `libIOReport` Libraries, Install CLI & Reproduce Main Benchmarks
```sh
git clone https://github.com/DevinWatson/silicon-llm.git
cd silicon-llm
sh native/build.sh          # Auto-detects M1..M5 -mcpu & builds native/*.dylib
pip install -e .            # Installs `silicon-llm` CLI & Python tooling

# Reproduce single-node 0.5B-1.5B headline throughput & energy numbers (-> results/report.json & RESULTS.md)
python benchmark_all.py

# Reproduce 7.6B dense, 6.9B 64-expert MoE, and 30.5B 128-expert MoE benchmarks (-> results/scale_moe_report.json)
python benchmark_scale_moe.py

# Optional: 4-domain enterprise eval & Core ML ANE vs. Metal 4 placement benchmarks
python enterprise_eval.py
python coreml_placement_bench.py
```

### 2. Convert Any Open-Weight Donor Once $\to$ Reload in `<0.2s` Forever
```sh
# One-time Hadamard-Cholesky 3-bit GPTQ conversion (~26s on 7B) -> standard .safetensors
silicon-llm convert \
  --model mlx-community/Qwen2.5-7B-Instruct-bf16 \
  --output ./checkpoints/qwen2.5-7b-silicon-fast-3bit \
  --preset fast

# Interactive chat (191 ms cold load, ~349 tok/s on M5 Max, live W & mJ/tok telemetry)
silicon-llm chat --model ./checkpoints/qwen2.5-7b-silicon-fast-3bit
```

### 3. Serve OpenAI-Compatible HTTP API, Xcode/Claude MCP Server, or Hardware Sizer
```sh
# OpenAI-compatible /v1/chat/completions with X-Apple-Silicon-Tok-Per-Sec & mJ/tok headers
silicon-llm serve --model ./checkpoints/qwen2.5-7b-silicon-fast-3bit --port 8080

# JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for Xcode Agentic Coding & Claude Desktop
silicon-llm mcp --model ./checkpoints/qwen2.5-7b-silicon-fast-3bit

# Instant Single-Node vs. Thunderbolt 5 RDMA Cluster & 3-Year TCO Advisor
silicon-llm sizing --params-b 70.6 --users 16 --context 32768 --preset fast
```

### 4. Build & Test Native Swift 6 `FoundationModels` + `AppIntents` Package
```sh
cd integrations/swift/SiliconLLMKit
swift test
swift run silicon-hybrid-demo
```

---

## Master Empirical Results

### 1. Single-Node Cross-Scale Performance & Energy (`0.5B` $\to$ `30.5B` on `1x` M5 Max `128 GiB`)

| Model Family & Scale | Architecture | Stock `4-Bit` (`B=1` / `B=32`) | **`SiliconLLM-UltraFast` 2-Bit** | **`SiliconLLM-Fast` 3-Bit (`PPL` vs 4-Bit)** | **`SiliconLLM-O1` (3-Bit + 75% `O(1)` KV)** |
|---|---|---:|---:|---:|---:|
| **`Qwen2.5-0.5B`** (`0.5B` Dense) | 24L GQA | `667` / `8,139 tok/s` | **`1,472` / `11,745 tok/s`** | **`1,394 tok/s`** (`5.71x` BF16) | **`1,170 tok/s`** (`2,487` @ `B=16x4K`) |
| **`Llama-3.2-1B`** (`1.24B` Dense) | 16L GQA | `647` / `5,155 tok/s` | **`1,738` / `7,160 tok/s`** (`11.9x` BF16) | **`1,558 tok/s`** | **`1,419 tok/s`** (`3,395` @ `B=16x4K`) |
| **`Qwen2.5-1.5B`** (`1.54B` Dense) | 28L GQA | `484` / `4,007 tok/s` (`26.9 mJ`) | **`1,314 tok/s`** (`1,204` @ 4K, **`10.2 mJ`**) | **`1,202.9 tok/s`** (**`48.38` < `50.56` PPL**, **`11.15 mJ`**) | **`1,012.9 tok/s`** (**`3,646 tok/s`** @ `B=32x4K`, `4.0x` KV cut) |
| **`Qwen2.5-7B`** (`7.6B` Dense) | 28L GQA | `121` / `1,093 tok/s` (`298 mJ`) | **`381.9 tok/s`** (`11.4x` BF16, `1.97 GiB`) | **`349.4 tok/s`** (`30.40` PPL, `312.4` @ 4K) | **`312.2 tok/s`** (**`1,405 tok/s`** @ `B=32x4K`, `369 MiB` 32K KV) |
| **`OLMoE-1B-7B`** (`6.9B`, `64` Exp) | `8/64` MoE | `337` / `1,546 tok/s` | **`772.9` / `3,380 tok/s`** (`6.10x` BF16) | **`544.4 tok/s`** (**`46.75` < `48.01` PPL**) | **`450.2 tok/s`** (`939.2 tok/s` @ `B=16x4K`) |
| **`Qwen3-30B-A3B`** (`30.5B`, `128` Exp) | `8/128` MoE | `157.4` $\to$ `192.3` (`766` @ `B=32`) | **`202.1 tok/s`** (`9.05 GiB`, `36.90` vs `78.4` Naive PPL) | **`195.2 tok/s`** (`12.53 GiB`, `23.03` PPL) | **`539.8 tok/s` @ `B=32x4K`** (**`777 MiB` vs `3,072 MiB` 32K KV**) |

### 2. Dual-Node `80 Gbps` Thunderbolt 5 Hardware RDMA (`jaccl` vs. TCP `ring`, `256 GiB` UMA)

| Workload / Collective | `1x` M5 Max (`128 GiB`) | `2x` M5 Max TCP (`ring`) | **`2x` M5 Max TB5 RDMA (`jaccl`)** | Architectural Takeaway |
|---|---:|---:|---:|---|
| **`4 KB` `all_sum` Latency** / **`64 MB` Bandwidth** | Local UMA | `154.2 µs` / `4.95 GB/s` | **`22.4 µs` (`6.87x`)** / **`8.82 GB/s` (`70.6 Gbps`)** | Hardware RDMA eliminates kernel TCP socket overhead |
| **`Qwen2.5-7B` Full `BF16` (`14.2 GiB`, TP)** | `33.4 tok/s` | `38.7 tok/s` | **`53.2 tok/s` (`1.59x` speedup)** | Pools `1.23 TB/s` combined DRAM bandwidth |
| **`Qwen3-30B-A3B` `4-Bit` (`B=1` vs `B=64` Fleet)** | **`192.3 tok/s` (`B=1`)** / `766` (`B=32`) | `51.9 tok/s` (TP) | **`1,427.8 tok/s` (`B=64` DP, `127.3 mJ/tok`)** | Run sparse MoEs **Data-Parallel (`1.86x` fleet)**, not TP |
| **`Llama-3.3-70B` `4-Bit` (`37.0 GiB`, TP)** | `13.7 tok/s` | `14.0 tok/s` | **`20.2 tok/s` (`+47%` speedup)** | TCP stalls on `160` syncs/tok; RDMA scales cleanly |
| **`Llama-3.3-70B` Full `BF16` (`135.3 GiB`, TP)** | `OOM` (`>128 GiB`) | — | **`6.33 tok/s`** (`67.7 GiB`/node, wired Metal) | Unlocks `>128 GiB` sovereign models on desk-quiet Macs |

### 3. Apple Silicon Compute Placement (`Core ML ANE` vs. `Core ML GPU` vs. `Metal 4 NAX`)

- **Fixed-Shape Encoders / Prefill (`S = 64`, `6x 2048x2048`):** **Core ML `.cpuAndNeuralEngine` (`125,884 tok/s`, `0.182 mJ/tok`)** beats Core ML GPU (`74,342 tok/s`, `0.543 mJ/tok`) by **`1.69x` speed and `2.98x` energy efficiency** while leaving the Metal GPU free.
- **Autoregressive Token Decode (`S = 1`):** **`SiliconLLM` Metal 4 `NAX` `3-Bit` (`4,826 tok/s`, `5.59 mJ/tok`)** beats 16-core ANE FP16 (`2,138 tok/s`, `10.92 mJ/tok`) by **`2.26x` speed and `1.95x` lower energy/token**.

---

## Documentation & Deep-Dive Reports

- **[RESULTS.md](RESULTS.md)** — Full `0.5B–1.5B` dense single-stream, `B = 1..32` batched, 4K long-context, and ablation tables (`results/report.json`).
- **[SCALE_MOE_RESULTS.md](SCALE_MOE_RESULTS.md)** — `7.6B` dense (`Qwen2.5-7B`), `6.9B` 64-expert MoE (`OLMoE-1B-7B`), and `30.5B` 128-expert frontier MoE (`Qwen3-30B-A3B`) benchmarks (`results/scale_moe_report.json`).
- **[CLUSTER_SIZING.md](CLUSTER_SIZING.md)** — Single-Node (`128 GiB`) vs. Dual-Node Thunderbolt 5 Hardware RDMA (`jaccl`) vs. TCP (`ring`) sovereign cluster benchmarks up to `135.3 GiB` `70B` `BF16` (`results/cluster_report.json`).
- **[ENTERPRISE_BENCHMARKS.md](ENTERPRISE_BENCHMARKS.md)** — Programmatically verified HIPAA JSON, `sqlite3` Financial SQL, Python `exec`, Governance RAG, and Core ML `ANE` vs. Metal 4 `NAX` compute-placement benchmarks (`results/enterprise_report.json`).
- **[PROFILING.md](PROFILING.md)** — 5-Layer M5 Max hardware observability audit (`libIOReport` joules/DVFS, `.gputrace`, `xctrace`, CPU flamegraphs).
- **[docs/ENTERPRISE_SIZING_AND_TCO.md](docs/ENTERPRISE_SIZING_AND_TCO.md)** — 3-Tier Apple Enterprise Reference Architecture, SLA Hardware Sizing Matrix, Regulated Industry Playbooks (`HIPAA` / `FINRA` / `FERPA` / `FedRAMP`), and 3-Year `$0.070 / 1M` Token TCO Model.
- **[HILLCLIMB.md](HILLCLIMB.md)** — Chronological engineering log across 15 hardware-profiled optimization climbs.

---

## Running the Verification Suite

```sh
# 1. Core mathematical & lossless tree-speculation pillar tests
python -m unittest test_pillars.py -v

# 2. End-to-end enterprise stack tests (.safetensors <0.5s reload, OpenAI HTTP server, MCP stdio server, Swift 6 XCTest)
python -m unittest test_enterprise_stack.py -v
```

## License

MIT — see [LICENSE](LICENSE).
