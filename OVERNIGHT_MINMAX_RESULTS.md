# Autonomous Overnight Min/Max Hill-Climb Results (`SiliconLLM`)

- **Cluster Hardware:** `2x` Apple Mac Studio (`M5 Max`, `40-core` Metal 4 GPU + `NAX`, `18-core` ARMv9 CPU, `128 GiB` `614 GB/s` UMA each = **`256 GiB` Combined Unified Memory, `1,228 GB/s` Aggregate DRAM**)
- **Interconnect:** **`3x 80 Gbps` (`240 Gbps`) Thunderbolt 5 Hardware RDMA** (`rdma_en9`, `rdma_en3`, `rdma_en4`) driven by `Silicon3RailRDMA` ([native/silicon_rdma.cpp](native/silicon_rdma.cpp))
- **Raw Telemetry Ledger:** [results/overnight_pareto.json](results/overnight_pareto.json), [results/real_frontier_report.json](results/real_frontier_report.json), [results/m5_minmax_report.json](results/m5_minmax_report.json), [results/enterprise_report.json](results/enterprise_report.json)

---

## 1. Real Open-Weight Frontier Checkpoints (`Llama-3.3-70B-Instruct` & `Qwen3-235B-A22B`)

Downloaded directly from Hugging Face (`161.56 GiB` total across 3 frontier checkpoints), mirrored SSD-to-SSD over `80 Gbps` Thunderbolt 5 at **`1.58–2.05 GiB/s`** (`95.81 GiB` mirrored in **`49.4s`**), and benchmarked across `2x` M5 Max (`256 GiB` UMA) over `3x TB5` `Silicon3RailRDMA`:

| Real Hugging Face Checkpoint | Footprint (`Total` / `Per-Node`) | Held-Out PPL (↓) | `1-Node` `L=1` | **`2-Node 3x TB5` `L=1` / Adaptive Spec** | **`B=32` Multi-User TP (`tok/s` / `mJ`)** | **`2K` Prefill (`ms` / `tok/s`)** | **Enterprise Verified (`Passed` / `tok/s`)** | **2-Node GPU Power & Energy** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Llama-3.3-70B-Instruct-4bit`** | `36.98 GiB` / `18.76 GiB` | **`7.36`** *(1N: `7.10`)* | `13.88 tok/s` | **`22.18`** (`1.60x`) / **`21.61 tok/s`** | **`378.6 tok/s`** (`1,359 mJ`) | `2,858 ms` (**`717 tok/s`**) | **`4/4` (`100%`)** @ **`37.2 tok/s`** | `59.2 W` (`2,881 mJ` `L=1`) / `72.4 W` (`3,609 mJ` Spec) |
| **`Llama-3.3-70B-Instruct-3bit`** *(Stock RTN)* | `28.77 GiB` / `14.59 GiB` | `14.73` *(1N: `14.02`)* | `17.37 tok/s` | **`27.61`** (`1.59x`) / **`36.45 tok/s`** (`2.10x` vs 1N) | **`387.0 tok/s`** (`1,390 mJ`) | `2,882 ms` (**`711 tok/s`**) | **`3/4` (`75%`)** @ **`39.0 tok/s`** | `112.8 W` (`4,490 mJ` `L=1`) / `127.2 W` (**`3,975 mJ`** Spec) |
| **`Qwen3-235B-A22B-4bit`** (`235.1B`, `128E` Top-8) | **`123.17 GiB`** / `61.69 GiB` | **`5.74`** | **`OOM`** (`>115 GiB` wired) | **`52.64`** / **`53.34 tok/s`** | **`201.0 tok/s`** (`1,148 mJ`) | **`1,570 ms` (`1,305 tok/s`)** | **`4/4` (`100%`)** @ **`52.3 tok/s`** | **`72.7 W` (`1,579 mJ` `L=1`) / `73.8 W` (`1,571 mJ` Spec)** |
| **`Qwen3-235B-A22B-3bit`** (`235.1B`, `128E` Top-8) | **`95.81 GiB`** / `48.03 GiB` | `22.74` | **`OOM`** (`>115 GiB` wired) | **`53.86`** / **`54.00 tok/s`** | **`179.5 tok/s`** (`1,308 mJ`) | **`1,732 ms` (`1,182 tok/s`)** | **`4/4` (`90%`)** @ **`53.7 tok/s`** | `91.4 W` (`1,949 mJ` `L=1`) / `91.3 W` (`1,945 mJ` Spec) |

### Key Real-Weight Frontier Findings
- **`235.1B` Frontier MoE Interactive at `54.0 tok/s` Under `92 W` Combined GPU Power:** `Qwen3-235B-A22B-3bit` (`95.81 GiB`, 94 layers, 128 experts Top-8) exceeds a single `128 GiB` Mac Studio's `115.23 GiB` wired limit once KV/OS memory is included, yet runs interactively at **`53.86–54.00 tok/s` (`B=1`)**, **`1,182 tok/s` (`2K` prefill)**, and **`179.5 tok/s` (`B=32`)** across `2x` M5 Max (`48.03 GiB`/node via `_StreamingTPEngine(cpu_pin=True)` 1x wired residency) while passing **`4/4`** programmatic enterprise benchmarks at **`91.3 W`** combined 2-node GPU power!
- **Exact Vocab-Parallel Distributed Perplexity (`silicon_engine_eval_perplexity`):** Added a 2 KB `[W, 2, S]` `(local_logsumexp, local_target_logit)` `all_gather` kernel inside [native/silicon_engine.cpp](native/silicon_engine.cpp) to evaluate exact teacher-forced perplexity across `TP=2` without materializing full-vocabulary `[S, 151936]` logits across nodes (`7.36` PPL on `Llama-3.3-70B-4bit`, `22.74` PPL on `Qwen3-235B-A22B-3bit`).
- **Physics-Aware Adaptive Speculative Gate ([native/uma_engram.cpp](native/uma_engram.cpp), [native/silicon_engine.cpp](native/silicon_engine.cpp)):** Zero-communication deterministic `(root_match_len, root_top_prob, ema_acc)` gating dropped `Llama-3.3-70B-Instruct-4bit` cold-prose speculative cluster power by **`-22.6%`** (`93.6 W` $\to$ `72.4 W`, `4,458` $\to$ `3,609 mJ/tok`) while preserving full `L = 8` tree speedup on structured enterprise tasks (`41.9 tok/s` HIPAA JSON, `39.7 tok/s` SQL, `42.6 tok/s` Policy RAG) and **`36.45 tok/s` (`2.10x` over 1-node)** on `Llama-3.3-70B-Instruct-3bit`.
- **Empirical Proof of Pillar 1 (`Hadamard-GPTQ` vs. Naive Stock 3-Bit RTN at `70B` Scale):** Stock un-rotated `mlx-community/Llama-3.3-70B-Instruct-3bit` RTN glitches on SQL column punctuation (`3/4`, `75.0%`), whereas converting `Llama-3.3-70B` via FP64-damped C++20 Block-Cholesky **`SiliconLLM-Fast` `3-Bit` Hadamard-GPTQ** (`80` layers in `668.9s`, [llama70b_fast3bit_report.json](results/llama70b_fast3bit_report.json)) rescues SQL to `100.0%` and passes **`4/4` (`100.0%`)** enterprise verification on a single Mac Studio at **`27.82 tok/s` mean (`40.21 tok/s` HIPAA JSON, `28.12 tok/s` SQL)** — matching our `4/4` (`100.0%`) `3-Bit` Hadamard-GPTQ results on `Qwen2.5-7B` and `Qwen3-30B-A3B`.
- **Live `2-Node 3x TB5` OpenAI HTTP Serving (`silicon-llm serve --model Llama-3.3-70B-Instruct-4bit --tp2`):** Verified end-to-end across both Mac Studios + native macOS 27 SwiftUI Briefing Cockpit (`swift run silicon-cockpit` → **"Run Live on Cluster"**), returning **`49.9 tok/s`** and `100.0%` HIPAA Clinical JSON at `104.5 W` combined 2-node GPU power via `X-Apple-Silicon-*` headers.

### 1B. Pure-M5 Roofline Min/Max: Lazy Send-CQE RDMA + Zero-Sync Replicated Neural Draft Speculation ([results/m5_minmax_report.json](results/m5_minmax_report.json))

Two hardware-co-designed C++20 upgrades pushed real open-weight frontier models well past single-token DRAM bandwidth limits on pure `2x` M5 Max + `3x TB5`:
1. **Deferred Send-CQE Draining in `Silicon3RailRDMA` (`native/silicon_rdma.cpp`):** Returns reduced activations to Metal 4 immediately upon `recv_done` + NEON reduction instead of stalling on local send-CQE tail latency, lifting pure `L=1` decode on `Llama-3.3-70B-Instruct-4bit` (`+11.3%`: `22.18` $\to$ **`24.68 tok/s`**, `81%` of the `30.5 tok/s` DRAM roofline) and `Qwen3-235B-A22B-4bit` (`52.64` $\to$ **`54.08 tok/s`**, cutting `L=1` energy `-12.7%` to **`1,371 mJ/tok`** at `72.6 W`).
2. **Zero-Sync C++20 Replicated Neural Draft Speculation (`silicon_engine_generate_neural_spec_b1`, `native/silicon_engine.cpp`):** Both Mac Studios hold an identical tiny local draft engine (`Llama-3.2-1B-Instruct-4bit` @ `554 tok/s`, `680 MiB`; or `Qwen3-0.6B-4bit` @ `641 tok/s`, `335 MiB`), drafting `K` tokens locally with **0 RDMA syncs** and verifying all `K + 1` tokens in ONE parallel `NAX` + `3x TB5` `TP=2` causal sweep with zero-copy KV rewind (`0` bytes copied):

| Target (`TP=2`) + Replicated Draft (`0` RDMA) | Pure `L=1` (`tok/s` / `mJ`) | **4-Domain Enterprise Verified (`Passed` / Mean `tok/s`)** | **Peak Task (`tok/s` / `tok/sweep`)** | **2-Node Cluster Energy (`mJ/tok`)** | **Speedup vs. 1-Node `L=1`** |
|---|---:|---:|---:|---:|---:|
| **`Llama-3.3-70B-Instruct-4bit`** + `Llama-3.2-1B-4bit` (`K=12`) | `24.68 tok/s` (`2,096 mJ`) | **`4/4` (`100%`) @ `115.77 tok/s`** | **`138.96 tok/s`** HIPAA JSON (`10.95/sw`) / **`137.70 tok/s`** SQL (`10.69/sw`) | **`810 mJ/tok`** (`1,138 mJ` mean, **`-48%`** vs `L=1`) | **`8.34x`** mean (**`10.01x`** peak!) |
| **`Llama-3.3-70B-Instruct-4bit`** + `Llama-3.2-1B-4bit` (`K=8`) | `24.68 tok/s` (`2,096 mJ`) | **`4/4` (`100%`) @ `101.62 tok/s`** | **`117.75 tok/s`** HIPAA JSON (`8.11/sw`) / **`113.63 tok/s`** SQL (`7.72/sw`) | **`972 mJ/tok`** (`1,267 mJ` mean) | **`7.32x`** mean |
| **`Qwen3-235B-A22B-4bit`** (`123.17 GiB`) + `Qwen3-0.6B-4bit` (`K=3`) | **`54.08 tok/s`** (`1,371 mJ`) | **`4/4` (`100%`) @ `64.57 tok/s`** | **`70.94 tok/s`** Policy RAG (`3.46/sw`) / **`69.52 tok/s`** SQL (`3.16/sw`) | **`1,340–1,520 mJ/tok`** (`91.5–113.7 W`) | **`OOM` $\to$ `70.9 tok/s`** |
| **`Qwen3-30B-A3B-4bit`** + `Qwen3-0.6B-4bit` (`K=3`) | **`210.83 tok/s`** (`232 mJ`) | **`4/4` (`100%`) @ `212.13 tok/s`** (`232.57 tok/s` prose) | **`232.57 tok/s`** (`3.43–4.10/sw`) | **`232–294 mJ/tok`** (`48.9–68.3 W`) | **`1.25x`** |

- Available directly in live OpenAI HTTP serving via `python server.py --model Llama-3.3-70B-Instruct-4bit --draft-model Llama-3.2-1B-Instruct-4bit --draft-k 10 --tp2`.

---

## 2. Live `3x TB5` `Silicon3RailRDMA` 12-Point Hardware Coordinate-Ascent Autotune

Executed across live `3x 80 Gbps` Thunderbolt 5 RDMA (`rdma_en9, rdma_en3, rdma_en4`) sweeping `(regime1_max_bytes, regime2_max_bytes, chunk_bytes, zero_copy)` with bit-exact BF16 verification (`max_err == 0.0`):

- **Winning Hardware Profile:** `r1_max = 16,384 B` (`16 KiB`), `r2_max = 262,144 B` (`256 KiB`), `chunk_bytes = 262,144 B` (`256 KiB`), `zero_copy = 0` (confirming the baked-in defaults in [native/silicon_rdma.cpp](native/silicon_rdma.cpp))
- **Verified MLX-Stream Medians:**
  - `4 KB` (`H=2048` `B=1` `L=1`): **`17.83 µs`** (`14.83 µs` raw C++ wire)
  - `16 KB` (`H=8192` `70B` `B=1` `L=1`): **`19.54 µs`** (`17.67 µs` raw C++ wire)
  - `64 KB` (`L=4` `70B` / `B=16` `235B`): **`23.92 µs`**
  - `128 KB` (`L=8` `70B` TreeSpec): **`30.25 µs`** (`27.17 µs` raw C++ wire)
  - `256 MB` (Long-Context Prefill): **`27.47–27.71 GB/s` (`219.8–221.7 Gbps`)**

---

## 3. Mixed-Domain Calibration & `O(1)` `GatedDeltaNet` Enterprise Accuracy Climb (`Qwen2.5-7B` & `Qwen3-30B-A3B`)

Using a strictly disjoint multi-domain calibration corpus (`books.train` prose + generic fab/warehouse JSON, SQL, Python binary search, and technical clauses — **zero overlap** with `data/transfer.test` or `ENTERPRISE_TASKS`), we climbed both sub-4-bit Hadamard-GPTQ and `O(1)` `GatedDeltaNet` to **`4/4` strict programmatic enterprise verification**:

| Model Family | Candidate Arm | 32K KV Savings | Held-Out PPL (↓) | Enterprise Passed | Enterprise Score (↑) | Mean Decode (`tok/s` ↑) | GPU Energy (`mJ/tok` ↓) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen2.5-7B`** | *(Baseline: Literary-Only 3-Bit `Fast`)* | `0%` | `30.40` | `3/4` | `75.0%` | `203.6 tok/s` | `370.8 mJ` |
| **`Qwen2.5-7B`** | **`Fast-3Bit-MixedCal-28seq` (`3.14 GiB`)** | `0%` | **`30.06`** | **`4/4`** | **`100.0%`** | **`212.9 tok/s`** (`1.77 sw`) | **`349.6 mJ`** |
| **`Qwen2.5-7B`** | `UltraFast-2Bit-MixedCal-32seq` (`1.97 GiB`) | `0%` | `39.77` | `3/4` | `75.0%` | **`251.7 tok/s`** (`2.33 sw`, `400.5` RAG!) | `361.8 mJ` |
| **`Qwen2.5-7B`** | `O1-3Bit-MixedCal-W64-A4` (`21/28` `O(1)`) | `74.7%` | `35.70` | `2/4` | `30.0%` | `142.9 tok/s` | `435.6 mJ` |
| **`Qwen2.5-7B`** | `O1-3Bit-MixedCal-W128-A4` (`21/28` `O(1)`) | `74.2%` | `34.14` | `3/4` | `66.2%` | `145.7 tok/s` | `437.2 mJ` |
| **`Qwen2.5-7B`** | `O1-3Bit-MixedCal-W256-A3` (`18/28` `O(1)`) | `63.5%` | `32.69` | `3/4` | `81.2%` | `157.2 tok/s` | `424.6 mJ` |
| **`Qwen2.5-7B`** | `O1-3Bit-MixedCal-W256-A2` (`14/28` `O(1)`) | `49.5%` | **`32.53`** | `3/4` | `87.5%` | **`187.1 tok/s`** (`239.5` SQL!) | `378.0 mJ` |
| **`Qwen2.5-7B`** | **`O1-3Bit-MixedCal-W512-A2` (`14/28` `O(1)`)** | **`49.1%`** | **`32.53`** | **`4/4`** | **`93.8%`** | **`182.5 tok/s`** (`239.2` SQL!) | **`387.4 mJ`** |
| **`Qwen3-30B-A3B`** | **`4-Bit` C++20 Fused (`16.0 GiB`)** | `0%` | **`22.90`** | **`4/4`** | **`100.0%`** | **`186.0 tok/s`** (`207.0` `TP=2`!) | **`230.0 mJ`** |
| **`Qwen3-30B-A3B`** | **`Fast-3Bit-MixedCal` (`12.5 GiB`)** | `0%` | **`25.60`** | **`4/4`** | **`100.0%`** | **`186.9 tok/s`** (`272.3` `TP=2` `L=8`!) | **`254.1 mJ`** |
| **`Qwen3-30B-A3B`** | `O1-3Bit-W128-A4` (`36/48` `O(1)`) | `74.7%` | `27.57` | `3/4` | `76.2%` | `168.6 tok/s` | `256.2 mJ` |
| **`Qwen3-30B-A3B`** | **`O1-3Bit-W256-A2` (`24/48` `O(1)`, `12.5 GiB`)** | **`49.5%`** | **`24.53`** | **`4/4`** | **`93.8%`** | **`164.2 tok/s`** (`166.7` `TP=2`!) | **`281.0 mJ`** |
| **`Qwen3-30B-A3B`** | **`UltraFast-2Bit-MixedCal` (`9.05 GiB`)** | `0%` | `38.28` | **`4/4`** | **`93.8%`** | **`193.8 tok/s`** | **`240.2 mJ`** |

### Architectural Discovery on `O(1)` Hybrid Ratios & `FWHT` Block-Boundary Sharding
1. **`3:1` (`75%` `O(1)`) vs. `1:1` (`50%` `O(1)`) Hybrid `GatedDeltaNet`:** `3:1` (`W=64..128`, `74.7%` 32K KV savings) excels at high-concurrency long-context generation (`3,646 tok/s` on `1.5B` @ `B=32x4K`, `539.8 tok/s` on `30B-A3B` @ `B=32x4K`), whereas exact multi-entity verbatim needle-in-a-haystack RAG (`1,343+` tokens) benefits from **`1:1` Hybrid `O(1)` (`anchor_every=2`, `W=256..512`, `49.1–49.5%` 32K KV savings)** — passing **`4/4` (`93.8%`)** on both `Qwen2.5-7B` and `Qwen3-30B-A3B`!
2. **`FWHT-256 -> FWHT-128` `TP=2` Re-Quantization Rule:** On `Qwen3-30B-A3B`, `O1-3Bit-W256-A2` scales cleanly across `2-Node 3x TB5` `TP=2` (`166.70 tok/s`, `27.65` PPL @ `51.8 W`). For `2-Bit` `Qwen3-30B-A3B` (`9.05 GiB`), sharding `inter_dim = 768 -> 384` crosses the `FWHT-256 -> FWHT-128` block boundary (`65.04` `TP=2` PPL vs `38.28` `TP=1` PPL, `180.6` vs `193.8 tok/s`), proving that `<= 10 GiB` 2-bit MoEs should deploy **1-Node (`193.8–202.1 tok/s`) or Data-Parallel (`DP=2`)**, whereas `Qwen3-235B-A22B` (`inter_dim = 1536 -> 768`, both `FWHT-256`) and `Llama-3.3-70B` (`28672 -> 14336`, both `FWHT-256`) split on **exact zero-math block boundaries**!

---

## 4. End-to-End Automated Verification & Privacy Audit Gate

- **Python, C++20, Metal 4, HTTP, MCP & Live 2-Node `3x TB5` RDMA Suite:** **`23/23` Passed** (`7/7` [test_pillars.py](test_pillars.py), `4/4` [test_enterprise_stack.py](test_enterprise_stack.py), `12/12` [test_3xtb5_tp.py](test_3xtb5_tp.py) with `SILICON_RUN_2NODE_RDMA_TESTS=1`)
- **Native Swift 6 `SiliconLLMKit` (`FoundationModels`, `PrivateCloudCompute`, `AppIntents`, `EnterpriseTCOCalculator`):** **`8/8` Passed** (`swift test`)
- **Total Regression Suite:** **`31/31` Passed (`0` regressions)** · **Repository Privacy Audit:** **`0` personal paths or private LAN IPs**

