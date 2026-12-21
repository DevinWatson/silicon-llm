# `SiliconLLM` on MacBook Neo (`Mac17,5` — Apple A18 Pro, `8 GB` Unified Memory)

- **Hardware:** Apple **MacBook Neo** (`Mac17,5`) · **Apple A18 Pro** (`6`-Core CPU: `2P + 4E`, `5`-Core Metal 4 GPU `applegpu_g17p`, `16`-Core Apple Neural Engine, **`8 GiB` Unified Memory**, `5.33 GiB` Metal working set)
- **OS & Runtime:** macOS `27.0` · Zero-Python C++20 `-O3 -mcpu=apple-a18` (`libsilicon_engine.dylib`), Framework-Free Pure Metal 4 (`libmetal4_v4.dylib`, Zero MLX), On-Device CoreML ANE Bridge (`libane_eagle.dylib`), & Live `libIOReport` Telemetry (`libioreport_telemetry.dylib`)
- **Empirical Artifact:** [`results/macbook_neo_report.json`](results/macbook_neo_report.json)

---

## 1. Apple A18 Pro (`applegpu_g17p`, Fanless Laptop) Silicon Ceilings & Asymmetric ANE+GPU Co-Execution

| Hardware Subsystem / Metric | Empirical Measurement | Architectural Note |
|---|---:|---|
| **DRAM `float32` Copy Bandwidth** | **`48.86 GB/s`** | Fanless entry-tier Apple Silicon UMA (`0` swapouts) |
| **Real `4-Bit QMV` Weight-Streaming Bandwidth** | **`45.82 GB/s`** @ **`3.28 W`** | **`71.51 pJ/byte`** real decode weight read efficiency |
| **On-Die SLC Bandwidth (`1 MB` $\to$ `8 MB` $\to$ `24 MB`)** | **`7.2 / 24.4 / 32.0 GB/s`** | Reveals A18 Pro SLC residency cliff across `1..24 MB` |
| **5-Core Metal 4 GPU `FP16` GEMM Ceiling** | **`1.51 TFLOPS`** @ **`7.5 W`** | `1357.0 MHz` sustained (`0.201 TFLOPS/W`) |
| **16-Core ANE Solo `FP16` (`1x1 Conv` `.mlprogram`)** | **`4.89 TFLOPS`** (`0.038 W` GPU rail) | **`3.24x` higher FP16 TFLOPS than the 5-core GPU!** |
| **Concurrent `16-Core ANE` + `5-Core Metal 4 GPU`** | **`4.64 TFLOPS`** (`3.08x` GPU-only) | **`91.8%` GPU + `66.6%` ANE retention** simultaneously |

> **Key Silicon Discovery on MacBook Neo:** Unlike M5 Max (`40-core` GPU `62.9 TF` > `16-core` ANE), MacBook Neo pairs a **5-core `applegpu_g17p` Metal 4 GPU (`1.51 TF` at `~7.5 W`)** with Apple's **full 16-Core Neural Engine (`4.89 TF` measured FP16)** — making heterogeneous ANE+GPU co-execution (`Mirror-SD` / `Orion` ANE heads + Metal 4 GPU verification) deliver **`3.08x`** the compute of GPU-only execution!

---

## 2. Single-Node Model Matrix (`0.5B` $\to$ `4.0B` Dense) — Throughput, Perplexity & `libIOReport` Millijoules/Token

| Model & Architecture Arm | Weights (`MiB`) | Held-Out PPL ($\downarrow$) | `L=1` Decode (`tok/s`) | **`TreeSpec` Decode (`tok/s`)** | `tok/sw` | GPU Power (`W`) | **Energy (`mJ/tok` $\downarrow$)** | Peak Batched (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-0.5B BF16 Baseline** | `942.3` | `64.31` | `49.62` | **`49.62`** | `1.0` | `3.09` | **`62.36`** | `500.2` (`B=16`) |
| **Qwen2.5-0.5B Stock 4-Bit + C++20 TreeSpec** | `265.1` | `78.63` | `148.41` | **`236.68`** | `2.31` | `3.71` | **`15.67`** | `737.9` (`B=16`) |
| **Qwen2.5-0.5B SiliconLLM-Fast (3-Bit Hadamard-GPTQ + TreeSpec)** | `223.1` | `76.29` | `171.66` | **`286.74`** | `3.34` | `4.28` | **`14.94`** | `587.9` (`B=16`) |
| **Qwen2.5-0.5B SiliconLLM-UltraFast (2-Bit Hadamard-GPTQ + TreeSpec)** | `180.5` | `142.73` | `184.97` | **`397.25`** | `4.38` | `4.28` | **`10.77`** | `665.2` (`B=16`) |
| **Qwen2.5-0.5B SiliconLLM-O1 (3-Bit GPTQ + 18/24 O(1) DeltaNet + TreeSpec)** | `223.6` | `77.49` | `159.95` | **`254.41`** | `3.02` | `3.92` | **`15.41`** | `505.7` (`B=16`) |
| **Qwen3-0.6B 4-Bit (C++20 + TreeSpec)** | `319.8` | `107.75` | `128.53` | **`232.68`** | `3.02` | `3.93` | **`16.91`** | `671.6` (`B=16`) |
| **Qwen3-0.6B 3-Bit (C++20 + TreeSpec)** | `248.8` | `241.04` | `142.09` | **`322.5`** | `4.23` | `4.18` | **`12.95`** | `448.7` (`B=16`) |
| **Llama-3.2-1B-Instruct-4bit (C++20 + TreeSpec)** | `663.0` | `66.88` | `65.83` | **`156.23`** | `3.26` | `3.88` | **`24.82`** | `347.4` (`B=16`) |
| **Qwen3-4B 4-Bit (C++20 + TreeSpec)** | `2158.1` | `55.56` | `15.55` | **`17.41`** | `1.32` | `3.13` | **`180.02`** | `40.1` (`B=4`) |
| **Qwen3-4B 3-Bit (C++20 + TreeSpec)** | `1678.6` | `75.74` | `24.29` | **`49.32`** | `3.28` | `4.08` | **`82.73`** | `63.0` (`B=4`) |

### Framework-Free Pure Metal 4 (`libmetal4_v4.dylib`, Zero MLX, Single `MTLCommandBuffer`) & `Mirror-SD` 16-Core ANE on `Llama-3.2-1B-4bit`

- **Zero-MLX Single-`MTLCommandBuffer` 128-Token Autoregressive Decode:** **`63.9 tok/s`** @ **`3.21 W` (`50.17 mJ/tok`)** vs Stock Python `mlx-lm` **`70.28 tok/s`** (`0.909x`), with Pure Metal 4 `mpp::tensor_ops::matmul2d` prefill hitting **`602.2 tok/s`** (`L=512`) and **`575.1 tok/s`** (`L=1024`).
- **Apple `Mirror-SD` Mid-Layer (`8/16`) Split + Orion `16-Core ANE` (`3.5 MB`) Overlap:** **`100%` bit-exact greedy parity (`exact_greedy_parity = True`)** with **`0.755 ms`** ANE step latency and **`0.3715 ms` (`50.77%` hidden)** exposed GPU wait.

---

## 3. Programmatically Verified 4-Task Enterprise Suite on Fanless `8 GB` MacBook Neo (`Qwen3-4B`)

| Model | Task | Verified | Score | `L=1` (`tok/s`) | **`TreeSpec` (`tok/s`)** | Speedup | `tok/sw` | GPU `W` | **`mJ/tok`** |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B-4bit` | Healthcare (HIPAA) Structured JSON | **PASS** | `1.00` | `15.77` | **`19.25`** | **`1.22x`** | `1.45` | `3.37` | **`174.9`** |
| `Qwen3-4B-4bit` | Financial Analytics Executable SQL | **PASS** | `1.00` | `15.75` | **`14.5`** | **`0.92x`** | `1.2` | `3.07` | **`211.5`** |
| `Qwen3-4B-4bit` | Software Engineering Code Synthesis | **PASS** | `1.00` | `15.36` | **`15.84`** | **`1.03x`** | `1.24` | `3.15` | **`198.7`** |
| `Qwen3-4B-4bit` | Long-Context Governance Policy RAG | **PASS** | `0.75` | `13.42` | **`21.29`** | **`1.59x`** | `1.75` | `4.03` | **`189.1`** |
| **`Qwen3-4B-4bit` Mean / Total** | **4 Regulated Enterprise Suites** | **`4/4` (`100.0%`)** | — | `15.07` | **`17.72`** | **`1.18x`** | — | — | **`193.6`** |
| `Qwen3-4B-3bit` | Healthcare (HIPAA) Structured JSON | **PASS** | `1.00` | `23.37` | **`29.33`** | **`1.26x`** | `1.9` | `4.24` | **`144.7`** |
| `Qwen3-4B-3bit` | Financial Analytics Executable SQL | **FAIL** | `0.00` | `24.46` | **`30.45`** | **`1.25x`** | `2.01` | `4.09` | **`134.2`** |
| `Qwen3-4B-3bit` | Software Engineering Code Synthesis | **PASS** | `1.00` | `22.14` | **`32.01`** | **`1.45x`** | `2.08` | `3.7` | **`115.6`** |
| `Qwen3-4B-3bit` | Long-Context Governance Policy RAG | **PASS** | `1.00` | `21.3` | **`38.21`** | **`1.79x`** | `2.52` | `4.59` | **`120.2`** |
| **`Qwen3-4B-3bit` Mean / Total** | **4 Regulated Enterprise Suites** | **`3/4` (`75.0%`)** | — | `22.81` | **`32.5`** | **`1.42x`** | — | — | **`128.7`** |

---

## 4. Breaking the `8 GB` Laptop Memory Wall: Continuous Batching + `RadixPrefixCache` + `32K` `PolarQuant` KV

1. **`C = 4` Shared-RAG Multi-Agent Serving (`Qwen3-4B-3bit` inside `8 GB` UMA):** Iteration-level `ContinuousBatchScheduler` + `RadixPrefixCache` + `PolarQuant` KV boosted aggregate throughput **`4.13x`** (`8.15` $\to$ **`33.71 tok/s`**) while collapsing median TTFT **`6.9x`** (`3694.1 ms` $\to$ **`535.7 ms`**) at **`137.5 mJ/tok`** (`4.64 W`).
2. **Live `32,768`-Token (`32K`) Context Co-Resident with `Qwen3-4B` in `8 GB` Unified Memory (`2.99 GiB` / `5.33 GiB` Metal Working Set):**
   - Standard FP16 `32K` KV on `Qwen3-4B` (`36L`, `8` KV heads, `D=128`) requires **`4608.0 MiB` (`4.50 GiB`)** — combined with `1678.6 MiB` weights (`6.14 GiB`), it **exceeds MacBook Neo's `5.33 GiB` Metal working set** and triggers macOS swap thrashing.
   - Single-pass `DoubleKV PolarQuant` (`3.765x` compression) shrinks `32K` KV to **`1224.0 MiB` (`1.20 GiB`, saving `3.3 GiB`)**, keeping live co-resident `weights + 32K KV` at **`2.99 GiB` active / `2.99 GiB` peak Metal UMA** (`2888` VM swapouts during 32K allocation & decode) and **`11.29 ms`** full 36-layer `32K` fused Metal SDPA latency (`88.55 tok/s` attention ceiling @ `4.3 W`).
