# Large Dense (`7.6B`) & Mixture-of-Experts (`7B` 64-Expert + `30.5B` 128-Expert) M5 Max Benchmark

- **Hardware:** Apple M5 Max (`applegpu_g17s`, 128 GiB Unified Memory, `614 GB/s` DRAM, 40-core Metal 4 GPU + `NAX` + 18-core ARMv9 CPU)
- **Runtime:** Zero-Python Native `-O3 -std=c++20 -mcpu=apple-m5` (`libsilicon_engine.dylib`) + Fused Per-Head/Full-Vector QK-RMSNorm + Fused `gate_up` `mx::gather_qmm` + Multi-Core C++20 Ledoit-Wolf Per-Expert Hadamard-GPTQ (`libfast_gptq.dylib`)
- **Protocol:** Strictly calibrated/distilled on `data/books.train`; held-out perplexity & decode throughput evaluated on `data/transfer.test` (*The Time Machine*).

## 1. Large Dense Scaling — `Qwen2.5-7B-Instruct` (`7.6B` Params, `28L, H=3584, I=18944, 28Q/4KV`)

| Architecture Arm | Weights (`MiB`) | Held-Out PPL (↓) | `B=1` Decode (`tok/s`) | Speedup vs BF16 / Py 4-Bit | 4K Decode (`tok/s`) | GPU Energy (`mJ/tok` ↓) | 32K KV @ `B=1` (`MiB`) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Qwen2.5-7B BF16 Baseline** | 14525.6 | 26.05 | **33.4** | `1.00x` / `0.27x` | 32.7 | `421.04` | 1792.0 |
| **Qwen2.5-7B Stock 4-Bit (L=1)** | 4085.8 | 29.00 | **124.0** | `3.71x` / `1.01x` | 116.2 | `229.93` | 1792.0 |
| Qwen2.5-7B Naive 2-Bit (No Hadamard) | 2530.0 | 2021.37 | — | — | — | — | 1792.0 |
| **Qwen2.5-7B Stock 4-Bit + C++20 TreeSpec** | 4085.8 | 29.00 | **262.9** | `7.87x` / `2.15x` | 126.0 | `216.68` | 1792.0 |
| **SiliconLLM-UltraFast 7B (2-Bit Hadamard-GPTQ + TreeSpec)** | 2533.0 | 39.72 | **285.5** | `8.55x` / `2.33x` | 164.8 | `349.38` | 1792.0 |
| **SiliconLLM-Fast 7B (3-Bit Hadamard-GPTQ + TreeSpec)** | 3310.9 | 30.40 | **349.4** | `10.46x` / `2.86x` | 312.4 | `198.20` | 1792.0 |
| **SiliconLLM-O1 7B (3-Bit GPTQ + 21/28 O(1) DeltaNet + TreeSpec)** | 3315.9 | 32.90 | **289.2** | `8.66x` / `2.36x` | 126.1 | `231.93` | 453.2 |

### `Qwen2.5-7B` Concurrent Multi-User (`B = 1..32`) — Short Context vs. 4K Long Context (`Up to 131K Active Tokens`)

| Users (`B`) | BF16 Short / 4K (`tok/s`) | Stock 4-Bit Short / 4K (`tok/s`) | `UltraFast` 2-Bit Short / 4K (`tok/s`) | `Fast` 3-Bit Short / 4K (`tok/s`) | **`SiliconLLM-O1` 3-Bit Short / 4K (`tok/s`)** | Active 4K KV: Full-KV vs `O1` (`MiB`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | 33.4 / 32.7 | 124.5 / 116.0 | **194.2** / 141.7 | **195.2** / 157.6 | **185.2 / 116.0** | `225` vs **`62`** |
| **`B = 4`** | 118.5 / 111.3 | 422.8 / 345.7 | **806.8** / 251.8 | **1001.4** / 334.3 | **572.5 / 330.5** | `901` vs **`246`** |
| **`B = 8`** | 235.5 / 208.4 | 818.5 / 575.2 | **1110.6** / 467.2 | **997.2** / 633.0 | **936.1 / 647.1** | `1802` vs **`493`** |
| **`B = 16`** | 465.0 / 358.2 | 1493.8 / 825.3 | **1696.1** / 827.5 | **1426.3** / 911.4 | **1199.2 / 844.3** | `3604` vs **`986`** |
| **`B = 32`** | 948.8 / 588.7 | 2175.4 / 1000.1 | **2297.0** / 1032.7 | **2162.8** / 1004.3 | **1953.5 / 1405.3** | `7208` vs **`1970`** |

## 2. Sparse MoE Full BF16 Rearchitecture — `OLMoE-1B-7B` (`6.9B` Total / `1.3B` Active, `64` Experts Top-8, MHA `16Q/16KV`, Full-Vector QK-Norm)

| MoE Architecture Arm | Weights (`MiB`) | Held-Out PPL (↓) | `B=1` Decode (`tok/s`) | Speedup vs Py BF16 / Py 4-Bit | 4K Decode (`tok/s`) | GPU Energy (`mJ/tok` ↓) | 32K KV @ `B=1` (`MiB`) |
|---|---:|---:|---:|---|---:|---:|---:|
| **OLMoE-1B-7B BF16 Baseline** | 13197.3 | 45.75 | **186.0** | `0.97x` / `0.39x` | 157.4 | `91.39` | 4096.0 |
| **OLMoE-1B-7B Stock 4-Bit** | 3711.9 | 48.01 | **531.3** | `2.76x` / `1.11x` | 339.5 | `64.68` | 4096.0 |
| **OLMoE-1B-7B Stock 4-Bit + Expert-Aware C++20 TreeSpec** | 3711.9 | 48.01 | **422.3** | `2.20x` / `0.88x` | 287.0 | `86.54` | 4096.0 |
| OLMoE-1B-7B Naive 2-Bit (No Hadamard) | 2114.8 | 146.73 | — | — | — | — | 4096.0 |
| **OLMoE-1B-7B SiliconLLM-UltraFast (2-Bit Per-Expert GPTQ + C++20)** | 2115.1 | 52.72 | **772.9** | `4.02x` / `1.61x` | 324.7 | `78.08` | 4096.0 |
| OLMoE-1B-7B Naive 3-Bit (No Hadamard) | 2914.8 | 50.31 | — | — | — | — | 4096.0 |
| **OLMoE-1B-7B SiliconLLM-Fast (3-Bit Per-Expert GPTQ + C++20)** | 2915.1 | 46.75 | **544.4** | `2.83x` / `1.14x` | 349.0 | `73.78` | 4096.0 |
| **OLMoE-1B-7B SiliconLLM-O1 (3-Bit GPTQ + 12/16 O(1) DeltaNet + C++20)** | 2917.3 | 50.82 | **476.7** | `2.48x` / `1.00x` | 408.3 | `76.65` | 1036.0 |

### `OLMoE-1B-7B` Concurrent Multi-User (`B = 1..32` Short & `B = 1..16` @ 4K MHA Context)

| Users (`B`) | BF16 Short (`tok/s`) | Stock 4-Bit Short (`tok/s`) | `UltraFast` 2-Bit MoE (`tok/s`) | `Fast` 3-Bit MoE (`tok/s`) | `SiliconLLM-O1` 3-Bit MoE (`tok/s`) | 4K `B` Decode: Stock 4-Bit vs `SiliconLLM-O1` (`tok/s` & KV `MiB`) |
|---:|---:|---:|---:|---:|---:|---|
| **`B = 1`** | 186.0 | 534.7 | **542.7** | **545.3** | **475.9** | `338.9` (`515 MiB`) vs **`391.2` (`141 MiB`)** |
| **`B = 4`** | 285.3 | 957.6 | **1210.7** | **1022.9** | **891.3** | `492.2` (`2060 MiB`) vs **`659.1` (`563 MiB`)** |
| **`B = 8`** | 449.1 | 1351.0 | **1637.6** | **1385.5** | **1216.6** | `588.5` (`4119 MiB`) vs **`826.5` (`1126 MiB`)** |
| **`B = 16`** | 638.2 | 1740.5 | **2008.6** | **1715.3** | **1502.5** | `624.3` (`8238 MiB`) vs **`939.2` (`2252 MiB`)** |
| **`B = 32`** | 1287.6 | 2880.1 | **3380.3** | **2952.7** | **2419.6** | — |

## 3. Frontier 30.5B MoE Full Rearchitecture — `Qwen3-30B-A3B` (`30.5B` Total / `3.3B` Active, `48L`, `128` Experts Top-8, Per-Head QK-Norm)

- **Stock Python `mlx-lm` 4-Bit Baseline:** `157.4 tok/s` (`16379.0 MiB`, `21.60` Held-Out PPL)

| `30.5B` MoE Architecture Arm | Weights (`MiB`) | Held-Out PPL (↓) | `B=1` Decode (`tok/s`) | Speedup vs Py 4-Bit | 4K Decode (`tok/s`) | GPU Energy (`mJ/tok` ↓) | 32K KV @ `B=1` (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-30B-A3B Stock 4-Bit (C++20 Fused L=1)** | 16379.0 | 21.60 | **192.3** | **`1.22x`** | 157.1 | `187.30` | 3072.0 |
| Qwen3-30B-A3B Naive 2-Bit (No Hadamard) | 9257.0 | 78.43 | — | — | — | — | 3072.0 |
| **SiliconLLM-UltraFast 30B-A3B (2-Bit Per-Expert GPTQ + C++20)** | 9269.3 | 36.90 | **202.1** | **`1.28x`** | 164.3 | `199.33` | 3072.0 |
| **SiliconLLM-Fast 30B-A3B (3-Bit Per-Expert GPTQ + C++20)** | 12833.3 | 23.03 | **195.2** | **`1.24x`** | 157.7 | `211.82` | 3072.0 |
| **SiliconLLM-O1 30B-A3B (3-Bit GPTQ + 36/48 O(1) DeltaNet + C++20)** | 12838.8 | 27.57 | **171.8** | **`1.09x`** | 158.9 | `218.21` | 777.0 |

### Empirical MoE Speculative Draft-Tree Expert-Fanout Curve (`64` Experts vs `128` Experts)

| Draft Tree Budget | `OLMoE-1B-7B` (`64` Experts, Top-8) `tok/s` / `tok/sw` / `mJ/tok` | `Qwen3-30B-A3B` (`128` Experts, Top-8) `tok/s` / `tok/sw` / `mJ/tok` |
|---|---|---|
| **L = 1 (No Speculation)** | **531.3 tok/s** / `1.00` / `64.7 mJ` | **192.3 tok/s** / `1.00` / `187.3 mJ` |
| **Tree-3 (depth=2, p>=0.16)** | **422.3 tok/s** / `1.11` / `86.5 mJ` | **162.9 tok/s** / `1.28` / `227.2 mJ` |
| **Tree-5 (depth=4, p>=0.11)** | **382.6 tok/s** / `1.12` / `108.9 mJ` | **141.6 tok/s** / `1.37` / `268.7 mJ` |
| **Tree-8 (depth=7, p>=0.075)** | **350.1 tok/s** / `1.14` / `127.3 mJ` | **133.8 tok/s** / `1.45` / `299.4 mJ` |
| **Tree-12 (depth=9, p>=0.04)** | **272.5 tok/s** / `1.16` / `191.6 mJ` | *(skipped: >64 expert fanout)* |

### `Qwen3-30B-A3B` (`30.5B` MoE) Concurrent Multi-User (`B = 1..32`) — Short Context & 4K Long Context (`Up to 131K Active Tokens`)

| Users (`B`) | Stock 4-Bit Short / 4K (`tok/s`) | **`UltraFast` 2-Bit Short / 4K (`tok/s`)** | **`Fast` 3-Bit Short / 4K (`tok/s`)** | **`SiliconLLM-O1` 3-Bit Short / 4K (`tok/s`)** | 4K Active KV: Full-KV vs `O1` (`MiB`) | `UltraFast` 2-Bit Energy (`mJ/tok` ↓) |
|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | 192.6 / 156.6 | **202.2** / **163.8** | **194.9** / **158.1** | **171.3** / **154.5** | `385` vs **`105`** | `220.32` |
| **`B = 4`** | 374.9 / 283.3 | **350.8** / **263.0** | **358.6** / **271.3** | **325.9** / **287.0** | `1542` vs **`421`** | `181.11` |
| **`B = 8`** | 529.2 / 366.8 | **474.2** / **335.0** | **519.5** / **356.5** | **471.5** / **397.6** | `3083` vs **`843`** | `149.80` |
| **`B = 16`** | 671.4 / 419.2 | **577.7** / **379.0** | **649.4** / **406.3** | **602.4** / **483.1** | `6166` vs **`1686`** | `137.27` |
| **`B = 32`** | 766.0 / 425.9 | **645.7** / **394.4** | **735.7** / **430.7** | **691.0** / **539.8** | `12333` vs **`3371`** | `133.86` |
