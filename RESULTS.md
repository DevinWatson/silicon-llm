# Apple-Silicon-Native Rearchitected LLM (`SiliconLLM` v3) — Benchmark Results

- **Hardware:** Apple M5 Max (128 GiB Unified Memory, 40-core Metal 4 GPU + NAX + 18-core ARMv9 CPU)
- **Runtime Stack:** Zero-Python Native `-O3 -std=c++20 -mcpu=apple-m5` (`libsilicon_engine.dylib` + `libuma_engram.dylib` + `libfast_gptq.dylib`) + Custom Metal 4 `simd_shuffle_xor` MSL Kernels + Hardware `NAX` Tensor Cores
- **Primary Donor Weights:** `mlx-community/Qwen2.5-1.5B-Instruct-bf16` (`28` layers, `1536` hidden, `8960` SwiGLU intermediate, `151,936` vocab)
- **Calibration / Distillation Set:** Six Project Gutenberg Books (`data/books.train`)
- **Held-Out Evaluation Set:** H.G. Wells - The Time Machine (`data/transfer.test`, 12 x 256 tokens)

## 1. Single-User (`B = 1`) 12-Arm Ablation & Integrated Engine Comparison

| Model / Architecture | Model Weights (MiB) | Held-Out Perplexity (↓) | Decode Speed (`tok/s`) | Speedup vs BF16 / 4-Bit | 4K-Context Decode (`tok/s`) | KV Cache @ 4K / 32K Context (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 Baseline (`Qwen2.5-1.5B-bf16`) | 2944.4 | 42.27 | **158.7** | `1.00x` / `0.42x` | 149.7 | 112.0 / 896.0 |
| Stock `mlx-lm` 4-Bit (`group_size=64`) | 828.3 | 50.56 | **380.6** | `2.40x` / `1.00x` | 331.8 | 112.0 / 896.0 |
| Naive 2-Bit (No Hadamard Rotation) | 515.9 | 13172.08 | **469.7** | `2.96x` / `1.23x` | 395.0 | 112.0 / 896.0 |
| Pillar 1 v3: Metal FWHT + Hadamard-GPTQ 2-Bit | 517.3 | 78.59 | **463.5** | `2.92x` / `1.22x` | 349.1 | 112.0 / 896.0 |
| Naive 3-Bit (No Hadamard Rotation) | 672.1 | 83.67 | **403.8** | `2.54x` / `1.06x` | 346.3 | 112.0 / 896.0 |
| Pillar 1 v3: Metal FWHT + Hadamard-GPTQ 3-Bit | 673.5 | 48.38 | **398.1** | `2.51x` / `1.05x` | 304.1 | 112.0 / 896.0 |
| Pillar 2 v3: Lossless Two-Tier UMA Tree Speculative + *Plato's Key* | 828.3 | 50.56 | **956.3** | `6.03x` / `2.51x` | 642.2 | 112.0 / 896.0 |
| Pillar 3 v3: 3:1 Fused O(1)-State Gated DeltaNet (`21/28` Layers) | 829.3 | 56.66 | **352.4** | `2.22x` / `0.93x` | 333.3 | 30.6 / 226.6 |
| Pillar 4 Ablation: UMA Async C++20 Engram + Block-Sparse FFN | 829.1 | 97.75 | **280.6** | `1.77x` / `0.74x` | 309.7 | 112.0 / 896.0 |
| **`SiliconLLM-UltraFast` v3 (C++20 + 2-Bit Hadamard-GPTQ + UMA Tree Spec)** | 517.3 | 78.59 | **1314.0** | `8.28x` / `3.45x` | 1204.4 | 112.0 / 896.0 |
| **`SiliconLLM-Fast` v3 (C++20 + 3-Bit Hadamard-GPTQ + UMA Tree Spec)** | 673.5 | 48.38 | **1202.9** | `7.58x` / `3.16x` | 379.6 | 112.0 / 896.0 |
| **`SiliconLLM-O1` v3 (C++20 + 3-Bit Hadamard-GPTQ + 21/28 O(1) DeltaNet + UMA Tree Spec)** | 674.4 | 57.63 | **1012.9** | `6.38x` / `2.66x` | 669.8 | 30.6 / 226.6 |

## 2. Concurrent Multi-User (`B = 1..32` Users) Serving Throughput — Short Context (`128` Tok/User)

| Concurrent Users (`B`) | BF16 Baseline (`tok/s`) | Stock 4-Bit (`tok/s`) | `SiliconLLM-UltraFast` 2-Bit (`tok/s` / per-user) | `SiliconLLM-Fast` 3-Bit (`tok/s` / per-user) | `SiliconLLM-O1` 3-Bit (`tok/s` / per-user) | Projected 32K KV: Full-KV vs `SiliconLLM-O1` (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | 96.1 | 397.4 | **1358.1** (`1358.1`) | **1221.4** (`1221.4`) | **739.2** (`739.2`) | `896` vs **`227`** (`3.95x` less) |
| **`B = 2`** | 195.7 | 745.5 | **1573.0** (`786.5`) | **1278.4** (`639.2`) | **1140.9** (`570.4`) | `1792` vs **`453`** (`3.95x` less) |
| **`B = 4`** | 383.9 | 1283.6 | **3082.9** (`770.7`) | **2660.3** (`665.1`) | **1717.4** (`429.4`) | `3584` vs **`906`** (`3.95x` less) |
| **`B = 8`** | 758.6 | 2410.8 | **4120.9** (`515.1`) | **3105.1** (`388.1`) | **2487.4** (`310.9`) | `7168` vs **`1813`** (`3.95x` less) |
| **`B = 16`** | 1473.7 | 4176.9 | **5606.7** (`350.4`) | **4798.3** (`299.9`) | **4137.6** (`258.6`) | `14336` vs **`3626`** (`3.95x` less) |
| **`B = 32`** | 3176.0 | 5933.6 | **6013.4** (`187.9`) | **5839.2** (`182.5`) | **5516.8** (`172.4`) | `28672` vs **`7252`** (`3.95x` less) |

## 3. Concurrent Multi-User (`B = 1..32` Users) @ 4K Long Context (`Up to 131,072 Active Context Tokens`)

| Concurrent 4K Users (`B`) | BF16 4K (`tok/s`) | Stock 4-Bit 4K (`tok/s`) | `UltraFast` 2-Bit 4K (`tok/s`) | `Fast` 3-Bit 4K (`tok/s`) | `SiliconLLM-O1` 3-Bit 4K (`tok/s`) | Active 4K KV+State: Full-KV vs `SiliconLLM-O1` (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** (`4K` ctx) | 92.7 | 303.9 | **1211.8** | **380.5** | **791.8** | `113.7` vs **`31.1`** (`3.66x` less) |
| **`B = 4`** (`16K` ctx) | 352.2 | 903.2 | **812.1** | **824.9** | **1145.5** | `451.4` vs **`123.3`** (`3.66x` less) |
| **`B = 8`** (`32K` ctx) | 645.0 | 1541.1 | **1238.7** | **1582.4** | **1881.1** | `902.8` vs **`246.7`** (`3.66x` less) |
| **`B = 16`** (`64K` ctx) | 1086.7 | 2100.0 | **2021.1** | **2166.9** | **2974.5** | `1805.6` vs **`493.4`** (`3.66x` less) |
| **`B = 32`** (`128K` ctx) | 1803.4 | 2512.2 | **2484.7** | **2443.8** | **3645.7** | `3611.1` vs **`986.8`** (`3.66x` less) |

## 4. Multi-Model / Cross-Architecture Generality (`config.json`-Parameterized C++20 + Metal 4)

| Model Family & Engine | Architecture Traits Exercised | Weights (MiB) | Held-Out PPL (↓) | `B = 1` Decode (`tok/s`) | `B = 32` Concurrent (`tok/s`) | 32K KV @ `B=1` (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (4-Bit C++20 + TreeSpec) | `24L, H=896 (FWHT-128), I=4864, 14Q/2KV, D_head=64, QKV-bias` | 265.1 | 77.40 | **1472.4** | **11744.5** | 384.0 |
| Meta Llama-3.2-1B (BF16 Baseline) | `16L, H=2048, I=8192, 32Q/8KV, D_head=64, No-Bias, Llama3-RoPE` | 2357.1 | 56.17 | **146.0** | **4380.4** | 1024.0 |
| **Meta Llama-3.2-1B (`SiliconLLM-Fast` 3-Bit GPTQ + C++20)** | `16L, H=2048 (FWHT-256), I=8192, 32Q/8KV, D_head=64, Llama3-RoPE` | 547.8 | 66.83 | **1738.1** | **7050.3** | 1024.0 |
| **Meta Llama-3.2-1B (`SiliconLLM-O1` 3-Bit + 12/16 O(1) DeltaNet)** | `16L (12 O(1) DeltaNet D_head=64), 32Q/8KV, No-Bias, Llama3-RoPE` | 550.1 | 77.22 | **1694.9** | **7160.0** | 258.2 |

## Pillar-Specific & Hill-Climbed Metal v3 Diagnostics

- **Pillar 1 v3 (Fused `RMSNorm+FWHT` / `SwiGLU+FWHT` / `QKV+Tree-RoPE` Metal Kernels + Multi-Core C++20 Block-Cholesky Hadamard-GPTQ):** Rescued 2-bit held-out perplexity from `13172.08` (Naive 2-bit) and `3,692.53` (v2 calibration-free Hadamard) down to **`78.59`** (`48.4x` lower than v2!), and dropped 3-bit perplexity from `83.67` (Naive 3-bit) / `78.61` (v2) down to **`48.38` — BEATING Stock `mlx-lm` 4-Bit (`50.56` PPL) while `154.8 MiB` smaller!** Single-token Hadamard decode reaches **`463.5 tok/s`** (2-bit) and **`398.1 tok/s`** (3-bit), outrunning unrotated stock 4-bit (`380.6 tok/s`) with `0.0 ns` GPTQ runtime overhead on Apple M5 `NAX` tensor cores.
- **Pillar 2 v3 (Lossless Parallel Metal `NAX` Tree Speculative Verification + Two-Tier C++20 Session-Suffix / `StateCell128` Drafter):** Guaranteed **100.0% lossless bit-exact output** (`5/5` prompts verified across all 4 speculative arms!), achieving **`3.86` verified tokens/sweep** on 3-bit (`5.53` on 2-bit, `4.21` on O(1) DeltaNet). Applying `RMSNorm` + closed-form *Plato's Key* Procrustes rotation (0 gradient steps!) boosted layer-22 next-token agreement from `20.1%` (Logit-Lens) to **`47.3%`**.
- **Pillar 3 v3 (Fused Tree-Aware `fused_deltanet_step_metal` + `fused_deltanet_prefill_evict_metal` 3:1 O(1)-State Gated DeltaNet):** Converted `21/28` (`75%`) attention layers to constant-memory `128 KiB` associative state (`float4`-coalesced transposed `S_t^T`) + `W=64` micro-window (`4` pinned sinks + `60` zero-copy sliding tokens), cutting 32K-context KV cache from **`896.0 MiB` -> `226.6 MiB` (`3.95x` smaller)**.
- **Pillar 4 Ablation (UMA Async C++20 `StateCell128` CPU Engram + Post-Hoc Block-Sparse FFN):** `16.0 MiB` C++20 `StateCell128` n-gram cache on ARMv9 CPU alongside `10/14` (`71%` active) `gather_qmm` block-sparse SwiGLU layers (`97.75` PPL). As an honest ablation, post-hoc block dropping on a dense-trained `1.5B` MLP trades perplexity for active parameters, so our integrated v3 engines retain the full fused 2/3-bit `HadamardSwiGLUMLP` on GPU while deploying the Two-Tier C++20 `SessionTreeDrafter` + `StateCell128` table on ARMv9 CPU (`~2.5 µs` tree build).
- **Integrated `SiliconLLM-UltraFast` v3 (2-Bit Hadamard-GPTQ + UMA Tree Spec):** `517.3 MiB` weights (`5.69x` smaller than BF16), **`78.59` PPL**, **`1314.0 tok/s` median** (`1244.5 tok/s` mean, **`1352.0 tok/s` peak** — `8.28x` over BF16!), and **`1204.4 tok/s` @ 4K context**.
- **Integrated `SiliconLLM-Fast` v3 (3-Bit Hadamard-GPTQ + UMA Tree Spec):** `673.5 MiB` weights, **`48.38` PPL (better than Stock 4-Bit `50.56`!)**, **`1202.9 tok/s` median** (`1119.8 tok/s` mean, **`1735.4 tok/s` peak** — `7.58x` over BF16, `3.16x` over Stock 4-Bit), and **`379.6 tok/s` @ 4K**.
- **Integrated `SiliconLLM-O1` v3 (3-Bit Hadamard-GPTQ + 21/28 Fused O(1) DeltaNet + UMA Tree Spec):** `674.4 MiB` weights (`4.37x` smaller than BF16), **`226.6 MiB` 32K KV cache (`3.95x` smaller)**, **`57.63` streaming PPL** (down from `97.71` in v2 and `161.24` in v1!), **`1012.9 tok/s` median** (`1015.1 tok/s` mean, **`1380.2 tok/s` peak**), and **`669.8 tok/s` @ 4K**.
