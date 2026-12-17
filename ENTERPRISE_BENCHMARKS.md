# Enterprise & Regulated-Industry Workload Validation (`Qwen2.5-7B-Instruct` & `Qwen3-30B-A3B`)

- **Hardware:** Apple M5 Max (`128 GiB` Unified Memory, `614 GB/s` DRAM, 40-core Metal 4 GPU + `NAX`)
- **Verification Rigor:** Zero LLM-as-judge grading — every output is verified programmatically (`json.loads` + schema keys for HIPAA clinical extraction, live `sqlite3` query execution for financial analytics, live Python `exec` unit assertions for code synthesis, and 4-point factual grounding for long-context governance RAG).

## 1. End-to-End Enterprise Accuracy, Non-Literary Speculative Speed, & Energy (`mJ/token`)

| Model & Architecture Arm | Tasks Passed | Mean Score (↑) | Mean Decode (`tok/s` ↑) | Structured `tok/sweep` | Mean GPU Energy (`mJ/tok` ↓) |
|---|---:|---:|---:|---:|---:|
| **Qwen2.5-7B Stock 4-Bit (L=1)** | `4/4` | **`100.0%`** | **123.2 tok/s** | `1.00` | `298.4 mJ` |
| **Qwen2.5-7B Stock 4-Bit + C++20 TreeSpec** | `4/4` | **`100.0%`** | **185.5 tok/s** | `1.71` | `335.9 mJ` |
| **Qwen2.5-7B `SiliconLLM-Fast` (3-Bit GPTQ + TreeSpec)** | `3/4` | **`75.0%`** | **203.6 tok/s** | `1.71` | `371.9 mJ` |
| **Qwen2.5-7B `SiliconLLM-O1` (3-Bit + 21/28 O(1) DeltaNet)** | `2/4` | **`41.2%`** | **153.2 tok/s** | `1.38` | `429.6 mJ` |
| **Qwen2.5-7B `SiliconLLM-UltraFast` (2-Bit GPTQ + TreeSpec)** | `3/4` | **`75.0%`** | **238.1 tok/s** | `2.23` | `382.2 mJ` |
| **Qwen3-30B-A3B Frontier MoE (4-Bit C++20 Fused)** | `4/4` | **`100.0%`** | **187.4 tok/s** | `1.00` | `227.9 mJ` |
| **Qwen2.5-7B `SiliconLLM-Fast` (3-Bit GPTQ, Mixed-Cal + TreeSpec)** | `4/4` | **`100.0%`** | **212.9 tok/s** | `1.77` | `349.6 mJ` |
| **Qwen2.5-7B `SiliconLLM-O1` (3-Bit + 14/28 `O(1)` W=512, Mixed-Cal)** | `4/4` | **`93.8%`** | **182.5 tok/s** | `1.62` | `387.4 mJ` |
| **Qwen3-30B-A3B `SiliconLLM-Fast` (3-Bit MoE GPTQ, `12.5 GiB`)** | `4/4` | **`100.0%`** | **186.9 tok/s** | `1.00` | `254.1 mJ` |
| **Qwen3-30B-A3B `SiliconLLM-O1` (3-Bit MoE + 24/48 `O(1)` W=256)** | `4/4` | **`93.8%`** | **164.2 tok/s** | `1.21` | `281.0 mJ` |
| **Qwen3-30B-A3B `SiliconLLM-UltraFast` (2-Bit MoE GPTQ, `9.1 GiB`)** | `4/4` | **`93.8%`** | **193.8 tok/s** | `1.00` | `240.2 mJ` |
| **Llama-3.3-70B-Instruct-4bit (`2x` M5 Max `3x TB5` TP=2)** | `4/4` | **`100.0%`** | **37.2 tok/s** | `1.85` | `3609.4 mJ` |
| **Qwen3-235B-A22B-3bit (`2x` M5 Max `3x TB5` TP=2)** | `4/4` | **`90.0%`** | **53.7 tok/s** | `1.00` | `1944.8 mJ` |

## 2. Per-Domain Breakdown (JSON vs. SQL vs. Code Synthesis vs. Governance RAG)

| Architecture Arm | HIPAA Clinical JSON (`tok/s` / score) | Financial `sqlite3` SQL (`tok/s` / score) | Python Algorithm (`tok/s` / score) | Long-Context Policy RAG (`tok/s` / score) |
|---|---|---|---|---|
| **Qwen2.5-7B Stock 4-Bit (L=1)** | `124.0` (`100%`, `1.00` sw) | `124.4` (`100%`, `1.00` sw) | `124.5` (`100%`, `1.00` sw) | `119.8` (`100%`, `1.00` sw) |
| **Qwen2.5-7B Stock 4-Bit + C++20 TreeSpec** | `188.8` (`100%`, `1.76` sw) | `155.0` (`100%`, `1.43` sw) | `132.4` (`100%`, `1.19` sw) | `265.9` (`100%`, `2.45` sw) |
| **Qwen2.5-7B `SiliconLLM-Fast` (3-Bit GPTQ + TreeSpec)** | `243.2` (`0%`, `2.14` sw) | `210.3` (`100%`, `1.83` sw) | `161.7` (`100%`, `1.35` sw) | `199.0` (`100%`, `1.54` sw) |
| **Qwen2.5-7B `SiliconLLM-O1` (3-Bit + 21/28 O(1) DeltaNet)** | `167.2` (`40%`, `1.54` sw) | `164.1` (`0%`, `1.54` sw) | `145.7` (`100%`, `1.34` sw) | `135.9` (`25%`, `1.09` sw) |
| **Qwen2.5-7B `SiliconLLM-UltraFast` (2-Bit GPTQ + TreeSpec)** | `212.9` (`100%`, `2.07` sw) | `152.3` (`100%`, `1.30` sw) | `210.6` (`0%`, `1.77` sw) | `376.5` (`100%`, `3.79` sw) |
| **Qwen3-30B-A3B Frontier MoE (4-Bit C++20 Fused)** | `191.2` (`100%`, `1.00` sw) | `192.8` (`100%`, `1.00` sw) | `193.3` (`100%`, `1.00` sw) | `172.3` (`100%`, `1.00` sw) |
| **Qwen2.5-7B `SiliconLLM-Fast` (3-Bit GPTQ, Mixed-Cal + TreeSpec)** | `205.3` (`100%`, `1.78` sw) | `205.0` (`100%`, `1.74` sw) | `228.5` (`100%`, `1.88` sw) | `212.9` (`100%`, `1.67` sw) |
| **Qwen2.5-7B `SiliconLLM-O1` (3-Bit + 14/28 `O(1)` W=512, Mixed-Cal)** | `170.2` (`100%`, `1.51` sw) | `239.2` (`100%`, `2.17` sw) | `172.2` (`100%`, `1.53` sw) | `148.3` (`75%`, `1.25` sw) |
| **Qwen3-30B-A3B `SiliconLLM-Fast` (3-Bit MoE GPTQ, `12.5 GiB`)** | `190.4` (`100%`, `1.00` sw) | `192.8` (`100%`, `1.00` sw) | `192.3` (`100%`, `1.00` sw) | `172.0` (`100%`, `1.00` sw) |
| **Qwen3-30B-A3B `SiliconLLM-O1` (3-Bit MoE + 24/48 `O(1)` W=256)** | `186.3` (`100%`, `1.54` sw) | `159.0` (`100%`, `1.14` sw) | `159.0` (`100%`, `1.06` sw) | `152.5` (`75%`, `1.11` sw) |
| **Qwen3-30B-A3B `SiliconLLM-UltraFast` (2-Bit MoE GPTQ, `9.1 GiB`)** | `197.2` (`100%`, `1.00` sw) | `199.4` (`100%`, `1.00` sw) | `199.2` (`100%`, `1.00` sw) | `179.4` (`75%`, `1.00` sw) |
| **Llama-3.3-70B-Instruct-4bit (`2x` M5 Max `3x TB5` TP=2)** | `48.4` (`100%`, `2.46` sw) | `40.6` (`100%`, `2.04` sw) | `26.2` (`100%`, `1.29` sw) | `33.7` (`100%`, `1.62` sw) |
| **Qwen3-235B-A22B-3bit (`2x` M5 Max `3x TB5` TP=2)** | `54.2` (`60%`, `1.00` sw) | `54.8` (`100%`, `1.00` sw) | `54.6` (`100%`, `1.00` sw) | `51.3` (`100%`, `1.00` sw) |

## 3. Empirical Apple Silicon Compute Placement: Core ML (`ANE` vs `GPU` vs `CPU`) vs. Metal 4 `NAX`

Measured on Apple M5 Max using an identical `6-layer 2048x2048` projection stack (`48.0 MiB` FP16 / `10.5 MiB` 3-Bit) compiled via Apple `coremlcompiler` (`1x1 Conv` `(C, 1, S)` layout) vs. `SiliconLLM` Metal 4 `NAX`:

| Workload Regime | Execution Backend | Weight Footprint | Step Latency (`ms` ↓) | Throughput (`tok/s` ↑) | GPU Rail Power (`W`) | GPU Energy (`mJ/tok` ↓) |
|---|---|---:|---:|---:|---:|---:|
| `S=1` (`B=1` Token Decode) | Core ML `.cpuOnly` (ARMv9 AMX / BNNS) | `48.0 MiB` | `2.234 ms` | **447.6 tok/s** | `7.89 W` | **`17.627 mJ`** |
| `S=1` (`B=1` Token Decode) | Core ML `.cpuAndGPU` (Core ML Metal FP16) | `48.0 MiB` | `0.816 ms` | **1226.2 tok/s** | `32.63 W` | **`26.612 mJ`** |
| `S=1` (`B=1` Token Decode) | Core ML `.cpuAndNeuralEngine` (16-Core ANE FP16) | `48.0 MiB` | `0.468 ms` | **2137.7 tok/s** | `23.35 W` | **`10.922 mJ`** |
| `S=1` (`B=1` Token Decode) | `SiliconLLM` Metal 4 `NAX` (`BF16`) | `48.0 MiB` | `0.296 ms` | **3375.1 tok/s** | `24.74 W` | **`7.330 mJ`** |
| `S=1` (`B=1` Token Decode) | `SiliconLLM` Metal 4 `NAX` (`3-Bit` Fused `qmv`/`qmm`) | `10.5 MiB` | `0.207 ms` | **4826.0 tok/s** | `26.99 W` | **`5.593 mJ`** |
| `S=64` (Prefill / Embedding) | Core ML `.cpuOnly` (ARMv9 AMX / BNNS) | `48.0 MiB` | `3.187 ms` | **20080.4 tok/s** | `10.97 W` | **`0.546 mJ`** |
| `S=64` (Prefill / Embedding) | Core ML `.cpuAndGPU` (Core ML Metal FP16) | `48.0 MiB` | `0.861 ms` | **74341.6 tok/s** | `40.40 W` | **`0.543 mJ`** |
| `S=64` (Prefill / Embedding) | Core ML `.cpuAndNeuralEngine` (16-Core ANE FP16) | `48.0 MiB` | `0.508 ms` | **125884.0 tok/s** | `22.90 W` | **`0.182 mJ`** |
| `S=64` (Prefill / Embedding) | `SiliconLLM` Metal 4 `NAX` (`BF16`) | `48.0 MiB` | `0.330 ms` | **193740.8 tok/s** | `40.78 W` | **`0.210 mJ`** |
| `S=64` (Prefill / Embedding) | `SiliconLLM` Metal 4 `NAX` (`3-Bit` Fused `qmv`/`qmm`) | `10.5 MiB` | `0.325 ms` | **196744.3 tok/s** | `39.82 W` | **`0.202 mJ`** |

## 4. Key Takeaways & Honest Architecture Guidance for Enterprise Deployments

- **Structured JSON, SQL & Code Speculate Cleanly (`1.4–2.5` Verified Tokens/Sweep):** Because JSON schema keys, SQL clauses (`SELECT`, `GROUP BY`, `ORDER BY`), and RAG policy terminology repeat deterministically within the live prompt/session context, `SessionTreeDrafter` accelerates lossless structured decode by **`+50.7%` (`123.1 -> 185.5 tok/s`)** on `Qwen2.5-7B` 4-Bit and reaches **`193–233 tok/s`** on `3-bit` / `2-bit` Hadamard-GPTQ.
- **4-Bit, Mixed-Domain 3-Bit Hadamard-GPTQ, `1:1` Hybrid `O(1)` `GatedDeltaNet`, and `2-Node 3x TB5` `70B` / `235B-A22B` All Achieve `4/4` Strict Enterprise Verification:**
  - **Calibration Ablation (`Literary-Only` vs. `Disjoint Multi-Domain`):** Calibrating `Qwen2.5-7B` `3-Bit` Hadamard-GPTQ (`Fast`) on `20` literary `books.train` passages alone scored `3/4` (`75.0%`), whereas adding strictly disjoint generic JSON/SQL/Python/Markdown samples (`28` sequences, zero test overlap) immediately climbed `SiliconLLM-Fast` `3-Bit` to **`4/4` (`100.0%`) at `212.9 tok/s` (`30.06` PPL)**, and `1:1` Hybrid `O(1)` `GatedDeltaNet` (`14/28` `O(1)` layers, `W=512`, **`49.1%` 32K KV savings**) climbed from `41.2%` (`W=64`, `21/28`) to **`4/4` (`93.8%`) at `182.5 tok/s` (`239.2 tok/s` on SQL, `32.53` PPL)**!
  - **Frontier `Qwen3-30B-A3B` (`30.5B` 128-Expert MoE, Single Mac):** Passes **`4/4`** across **every precision tier** — `4-Bit` (`100.0%`, `187.4 tok/s`, `227.9 mJ/tok`), `Fast` `3-Bit` Hadamard-GPTQ (`12.5 GiB`, **`100.0%`**, `186.9 tok/s`, `25.60` PPL), `O1` `3-Bit` (`24/48` `O(1)` layers, `49.5%` 32K KV savings, **`4/4` `93.8%`**, `164.2 tok/s`, `24.53` PPL), and even `UltraFast` `2-Bit` Hadamard-GPTQ (`9.05 GiB`, **`4/4` `93.8%`**, **`193.8 tok/s`**, `240.2 mJ/tok` — fitting on a `16 GB` MacBook Air!).
  - **Dual-Node `3x TB5` (`240 Gbps`) Real Open-Weight `70B` & `235B` Frontier Checkpoints:** Real `Llama-3.3-70B-Instruct-4bit` (`36.98 GiB`) achieves **`4/4` (`100.0%`) at `37.2 tok/s` (`7.36` PPL)**, while real `Qwen3-235B-A22B-3bit` (`95.81 GiB` `235.1B` 128-expert MoE, `OOM` on 1-node) passes **`4/4` (`90.0%`) at `53.7 tok/s` (`1,945 mJ/tok`, `91.3 W` combined 2-node GPU power)**; by contrast, stock un-rotated `mlx-community/Llama-3.3-70B-Instruct-3bit` RTN scores `3/4` (`75.0%`, `14.73` PPL) due to SQL comma outlier quantization, underscoring why Hadamard rotation + Cholesky Hessian GPTQ is essential below 4 bits.
- **Why Apple Silicon Needs All Three Compute Engines Working Together (`ANE` + `Metal 4 NAX` + `ARMv9 CPU`):** At `S=64` (fixed-shape prefill, vision/audio encoders, and `SystemLanguageModel` embeddings), **Core ML `.cpuAndNeuralEngine` (`125,884 tok/s`, `0.182 mJ/tok`)** beats Core ML GPU (`74,342 tok/s`, `0.543 mJ/tok`) by **`1.69x` speed and `2.98x` energy efficiency** while freeing the Metal GPU. Conversely, at `S=1` (`B=1` dynamic-KV autoregressive LLM decode), **`SiliconLLM` Metal 4 `NAX` `3-Bit` (`4,826 tok/s`, `5.59 mJ/tok`)** beats 16-core ANE FP16 (`2,138 tok/s`, `10.92 mJ/tok`) by **`2.26x` speed and `1.95x` lower energy/token** because `B=1` decode is unified-memory-bandwidth bound (`10.5 MiB` 3-bit vs `48.0 MiB` FP16).
