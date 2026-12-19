# Pure Apple M5 Max Silicon Utilization, `xctrace` GPU Forensics, & `SiliconNativeLM` Architecture

- **Cluster Hardware:** `2x` Apple Mac Studio (`Apple M5 Max`, `applegpu_g17s`, `40-core` Metal 4 GPU + `NAX`, `16-core` ANE, `18-core` ARMv9 CPU [6 Super + 12 Performance], `128 GiB` UMA each = **`256 GiB` Combined UMA**)
- **Interconnect:** **`3x 80 Gbps` (`240 Gbps`) Thunderbolt 5 Hardware RDMA** (`Silicon3RailRDMA`, `14.8–19.5 µs` `4–16 KB` `all_sum`, `27.71 GB/s` wire)
- **Measured Raw M5 Max Silicon Constants (Per Node / 2-Node Cluster):**
  - Usable Metal DRAM Streaming BW: **`527–536 GB/s`** / **`~1,070 GB/s`**
  - System Level Cache (`SLC`, `28 MB` working set): **`853.9 GB/s`** (`1.62x` faster than DRAM) / **`~1,708 GB/s`**
  - Peak Metal 4 `NAX` 4-Bit / FP16 Tensor Compute: **`60.92–62.91 TFLOPS`** / **`121.84–125.82 TFLOPS`** (`115 FLOPs/byte` ridge point!)
  - Concurrent 16-Core ANE + 40-Core Metal 4 GPU ([probe_ane_gpu_overlap.py](probe_ane_gpu_overlap.py), [results/ane_gpu_overlap.json](results/ane_gpu_overlap.json)): **`+7.14 TFLOPS`** ANE (`0.601 ms` per 8-layer `2048x2048` `1x1`-conv stack at `S=64`) simultaneously with **`61.64 TFLOPS`** Metal 4 GPU (**`98.0%` GPU retention, `112.3%` ANE retention, `68.78 TFLOPS`/node = `137.56 TFLOPS` combined, `2.03x` wall-clock overlap**)
  - CPU ARMv9 SME / Accelerate FP32 GEMM (`2048^3`): **`1.72 TFLOPS`** single-cluster

---

## 1. `xctrace Metal System Trace` Forensics & Level 1 Runtime Surgery ([profile_metal_trace.py](profile_metal_trace.py))

Attaching Xcode Instruments' `Metal System Trace` (`metal-gpu-intervals`) to live steady-state `2-Node 3x TB5` `TP=2` decode bursts ([results/metal_trace_forensics.json](results/metal_trace_forensics.json)) and running half-width no-RDMA isolation exposed three exact microsecond bottlenecks:

1. **Zero RDMA Tax on `70B`, Only `9.9%` on `235B`:**
   - `Llama-3.3-70B-Instruct-4bit`: Half-width no-RDMA `24.43 tok/s` (`40.94 ms`) vs. Live 2-Node `TP=2` **`24.68 tok/s` (`40.52 ms`)** → **`0.0%` RDMA tax** (`92.8%` of usable Metal DRAM bandwidth already saturated!).
   - `Qwen3-235B-A22B-4bit`: Half-width no-RDMA `60.04 tok/s` (`16.66 ms`) vs. Live 2-Node `TP=2` **`54.08 tok/s` (`18.49 ms`)** → `188` RDMA barriers cost only **`1.84 ms/tok` (`9.76 µs/all_sum`, `9.9%`)**.
2. **Cold-DRAM Narrow-`K` MoE Bandwidth Collapse (`214 GB/s` on `235B` `down_proj`):**
   - On `Qwen3-235B-A22B-4bit` (`TP=2`, `128` experts × `94` layers = `12,032` scattered matrices), `down_proj` (`8 × 4096 × 768`) dropped MLX's `gather_qmm + combine` to **`66.12 µs` (`214.2 GB/s`)** — less than half of M5 Max DRAM bandwidth.
   - **Fix ([native/silicon_engine.cpp](native/silicon_engine.cpp)):** Custom 128B-coalesced zero-shmem Metal 4 shader `cpp_moe_down_combine_qmv4` fused with MLX's `552 GB/s` wide-`K` `gate_up`, beating MLX `gather_qmm + combine` by **`1.70x`** in cold-DRAM isolation (`38.99 µs` / `363.2 GB/s` vs `66.12 µs` / `214.2 GB/s`), slashing live `Qwen3-235B-A22B-4bit` GPU energy by **`-20.5%`** (`1,571` → **`1,249.5 mJ/tok`** `L=1`; `1,263 mJ/tok` HIPAA JSON @ **`67.43 tok/s`**, `+18.8%` speedup!).
3. **Inter-Model Draft↔Verify Stalls (`~0.85–1.15 ms`) & Synchronous `K`-Step Drafting:**
   - **Fix ([native/silicon_engine.cpp](native/silicon_engine.cpp)):** `mx::async_eval` GPU-chained `K`-step replicated neural drafting + **`17 µs` (`56 B`) GPU-graph Rank-0 broadcast** (`0` CPU-GPU stalls inside drafting, `100%` deadlock-free across ranks):
     - **`Llama-3.3-70B-Instruct-4bit` (`TP=2`) + `Llama-3.2-1B-Instruct-4bit` (`K=14`):** **`4/4` (`100%`) Enterprise @ `121.00 tok/s` mean and `152.15 tok/s` peak** (`HIPAA JSON`: `12.17 tok/sw`, **`726 mJ/tok`**, `110.5 W` combined — **`10.96x` faster than 1-node `13.88 tok/s`!**).
     - **`Qwen3-30B-A3B-4bit` (`TP=2`) + `Qwen3-0.6B-4bit` (`K=3`):** **`243.70 tok/s`** (`1.21x` over `L=1`, `210–294 mJ/tok`).

---

## 2. Level 2: `SiliconNativeLM` — Pure M5 Max Post-Transformer Architecture ([silicon_native_lm.py](silicon_native_lm.py))

Standard NVIDIA-designed LLMs leave **`97–98%` of M5 Max `NAX` compute, `100%` of the 32-core ANE, and `100%` of the `854 GB/s` SLC idle** at `B=1`. `SiliconNativeLM` co-designs the neural architecture around M5 Max's measured hardware constants:
1. **Parallel Attention + FFN (`h + Attn(nx) + MLP(nx)`) + Decoupled `Sync-Every-2` Dual-Branch `TP=2`:** Cuts TB5 RDMA barriers by **`4x–8x`** (`160 → 20–40` on `70B`, `188 → 30` on `235B`).
2. **SLC-Resident Looped Reasoning Core (`R=3` w/ `AdaRMSNorm`):** Reuses core layers inside the `854 GB/s` SLC for `3x` effective depth at `0` extra DRAM reads.
3. **Native Multi-Token Prediction (`MTP-K`, `K=4..15`):** Predicts and verifies `L=13..16` tokens directly from the trunk hidden state — hitting M5 Max's **`M=16` Hardware `NAX` Tensor-Core cliff (`37–45 TFLOPS`)** with **0 external draft model**.
4. **Coarse `NAX`-Aligned MoE (`32` Wide Experts `inter=6144` Top-2 + Dense Shared Expert):** `4x` wider per-node experts (`3072` vs `768`) eliminate 128-expert cold-DRAM collapse.
5. **Native `2-Bit` STE QAT + `3:1` `O(1)` Recurrent Hybrid + Concurrent 16-Core ANE Execution.**

### Proof A: Real End-to-End M5 Max Training & Held-Out `data/transfer.test` Ablation ([results/silicon_native_lm_report.json](results/silicon_native_lm_report.json))

| Model Architecture (All 6 Physical Trunk Layers, Trained on `data/books.train`) | Effective Depth | Params | `TP=2` RDMA Syncs/Step | Held-Out BPB (↓) | Held-Out Byte PPL (↓) | Native `MTP-4` Self-Spec |
|---|---:|---:|---:|---:|---:|---|
| `A1_Standard_Transformer` *(Sequential Attn→FFN)* | `6L` | `9.64M` | `12` | `3.5091` | `11.385` | — |
| **`A2_Parallel_SyncEvery2`** *(Parallel + `Sync-Every-2`)* | `6L` | `9.64M` | **`3` (`4x` fewer)** | **`3.0986`** | **`8.566`** | — |
| **`A3_SLC_Looped_R3_Parallel`** *(SLC Looped `R=3`, `0` extra weights)* | **`10L`** | `9.64M` | `5` | `3.1545` | `8.904` | — |
| **`A4_SiliconNativeLM_Full_MTP4_2BitQAT`** *(Native `2-Bit` QAT + `MTP-4`)* | **`10L`** | `10.82M` | **`5`** | **`3.1962`** | **`9.165`** *(beats FP32 Std!)* | **`3.96 tok/sw`, `exact=True`** |

### Proof B: Frontier-Scale Live `2-Node 3x TB5` Raw Silicon Utilization Scorecard

| Frontier Architecture (`2x` M5 Max + `3x TB5` RDMA) | Footprint / Node | RDMA Barriers | Effective `tok/s` | DRAM BW / Node (`%` Usable) | **Cluster `NAX` TFLOPS (`%` Peak)** | Cluster Power & Energy |
|---|---:|---:|---:|---:|---:|---:|
| *Standard `Llama-3.3-70B-Instruct-4bit` (`L=1`)* | `18.76 GiB` | `160` | `24.68 tok/s` | `497 GB/s` (`92.8%`) | `3.5 TFLOPS` (**`2.9%`**) | `51.7 W` (`2,096 mJ/tok`) |
| **Level 1: Real `Llama-3.3-70B-4bit` + `async_eval` `1B` (`K=14`)** | `19.4 GiB` | `161` | **`121.0–152.2 tok/s`** | `~430 GB/s` (`~80%`) | `21.5 TFLOPS` (**`17.6%`**) | `110.5 W` (**`726–1,047 mJ/tok`**) |
| **Level 2: `SiliconNativeLM-70B` (`2-Bit` Parallel `L=1` `Sync-4`)** | **`9.09 GiB`** | **`20` (`8x` fewer)** | **`46.0 tok/s`** | `491.7 GB/s` (`91.9%`) | `6.3 TFLOPS` (`5.2%`) | `115.1 W` (`2,505 mJ/tok`) |
| **Level 2: `SiliconNativeLM-70B` (`MTP-15` `L=16` `NAX` Tile)** | **`9.09 GiB`** | **`40` (`4x` fewer)** | **`236.2 tok/s`** | `219.7 GB/s` (`41.1%`) | **`45.0 TFLOPS` (`36.9%` — `12.7x`!)** | `132.0 W` (**`558.6 mJ/tok`**) |
| **Level 2: `SiliconNativeLM-70B` (`B=32` Batched Fleet)** | **`9.09 GiB`** | **`40`** | **`531.5 tok/s`** | `177.7 GB/s` (`33.2%`) | **`72.8 TFLOPS` (`59.7%`!)** | `156.5 W` (**`294.4 mJ/tok`**) |
| *Standard `Qwen3-235B-A22B-4bit` (`128E` Top-8, `L=1`)* | `61.69 GiB` (`5.64` act) | `188` | `54.08 tok/s` | `328 GB/s` (`61.2%`) | `2.4 TFLOPS` (**`2.0%`**) | `65.2 W` (**`1,250 mJ/tok`**) |
| **Level 2: `SiliconNativeLM-235B` (`229.5B/25.7B` Coarse `32E` `L=1`)** | **`33.4 GiB`** (`3.74` act) | **`30` (`6.3x` fewer)** | **`92.51 tok/s`** | `371.1 GB/s` (`69.4%`) | `4.8 TFLOPS` (`3.9%`) | `89.2 W` (**`964.3 mJ/tok`**) |
| **Level 2: `SiliconNativeLM-235B` (`MTP-12` `L=13` Block-Coherent)** | **`33.4 GiB`** | **`30`** | **`163.71 tok/s`** | `77.2 GB/s` (`14.4%`) | **`12.9 TFLOPS` (`10.6%` — `5.3x`!)** | `163.1 W` (**`996.0 mJ/tok`**) |
| **Level 2: `SiliconNativeLM-235B` (`B=32` Batched Fleet)** | **`33.4 GiB`** | **`30`** | **`234.10 tok/s`** | `262.3 GB/s` (`49.0%`) | `12.0 TFLOPS` (`9.9%`) | `147.8 W` (**`631.5 mJ/tok`**) |

---

## 3. Sovereign `2-Node 3x TB5` Distributed Training, Live `16-Core ANE` EAGLE Bridge, & Real BPE `SiliconNativeLM-Chat`

1. **2-Node `3x 80 Gbps` (`240 Gbps`) Thunderbolt 5 Sovereign Distributed Trainer ([distributed_trainer.py](distributed_trainer.py), [results/distributed_training_report.json](results/distributed_training_report.json)):**
   - Uses contiguous flat-buffer bucketed BF16 gradient `all_sum` over live `Silicon3RailRDMA`:
     - **Enterprise LoRA Fine-Tuning (`Qwen2.5-7B-4bit`, `rank=64`, `308.0 MiB` gradient bucket):** `820.5` (1N) → **`1,644.4 tok/s` (`2.00x` = `100.2%` linear scaling!)**, **`51.3 TFLOPS` cluster `NAX`**, **`18.87 GB/s`** sustained `3x TB5` sync (`17.11 ms` = **`0.7%`** of step time) at `132.2 W`.
     - **Full-Parameter `SiliconNativeLM` (`2-Bit` QAT + `R=2` Looped Core + `MTP-4`, `451.3 MiB` bucket):** `13,754.5` (1N) → **`24,625.0 tok/s` (`1.79x` = `89.5%` scaling)**, **`46.9 TFLOPS`**, **`17.45 GB/s`** sustained `3x TB5` sync (`27.11 ms`) at `128.3 W`.
2. **Native Objective-C++ Core ML `16-Core ANE` Bridge & Trained EAGLE Draft Heads ([native/ane_bridge.mm](native/ane_bridge.mm), [eagle_ane_drafter.py](eagle_ane_drafter.py), [results/eagle_ane_report.json](results/eagle_ane_report.json)):**
   - Compiles trained bias-free FP16-normalized EAGLE hidden-state draft heads directly via `coremlcompiler` onto `<MLNeuralEngineComputeDevice>` (`MLComputeUnitsCPUAndNeuralEngine`, respecting 32/64B ANE DMA channel strides):
     - **`Qwen2.5-7B-Instruct-4bit` (`H=3584`):** **`0.396 ms/step` (`2,528 draft tok/s` on ANE!)**, ANE-vs-GPU `mean_err = 0.000075` (`max_err = 0.01562`), live `16-Core ANE + Metal 4 GPU` `exact_lossless_parity = True` (`1.12 tok/sw`, `42.6 W`).
     - **`Llama-3.3-70B-Instruct-4bit` (`H=8192`):** **`0.692 ms/step` (`1,445 draft tok/s` on ANE!)**, ANE-vs-GPU `mean_err = 0.000067` (`max_err = 0.01562`), live `16-Core ANE + Metal 4 GPU` `exact_lossless_parity = True` (`1.12 tok/sw`, `60.8 W`).
3. **Real BPE Chat-Ready Self-Speculative `SiliconNativeLM-Chat` ([distill_silicon_native_chat.py](distill_silicon_native_chat.py), [results/silicon_native_chat_report.json](results/silicon_native_chat_report.json)):**
   - Attaches a 1-Layer Context-Aware Parallel Attn+SwiGLU EAGLE/MTP-4 head to `Qwen3-0.6B-4bit` (`0.00` PPL degradation, `31.9%` Top-3 held-out agreement in `10.1s` of training), generating fluent English, Python (`def is_prime(n)`), and JSON at **`209.5 tok/s`** with `exact_lossless_parity = True` and zero external draft model.

---

## 4. `v3.1.0` Pure-Silicon Utilization Push (Pushing Every M5 Max Subsystem Toward Physical Ceilings)

| Subsystem | `v3.0.0` Baseline | **`v3.1.0` Achieved** | % of Physical Ceiling | Verified Proof |
|---|---:|---:|---:|---|
| **Metal DRAM BW (Dense)** | `497 GB/s/n` (`92.8%`) | **`512.4 GB/s/n`** (`Llama-405B-4bit`) | **`95.6%`** | [results/uma_256gb_frontier_report.json](results/uma_256gb_frontier_report.json) |
| **Cluster `NAX` Compute (`B=64/128`)** | `72.8 TFLOPS` (`59.7%`) | **`100.69` (`B=64`) / `111.85 TFLOPS` (`B=128`)** (`58.65` 1N = `96.3%`!) | **`91.8%`** | [metal4_fused_kernels.py](metal4_fused_kernels.py) · [results/metal4_fused_nax_report.json](results/metal4_fused_nax_report.json) |
| **`B=1` Real `70B` Hardware `NAX`** | `21.5 TFLOPS` (`17.6%`) | **`60.03 TFLOPS`** (`Tree M=48`, `+11.8%` on RAG @ `84.48 tok/s`) | **`49.3%`** | [eagle_ane_tree.py](eagle_ane_tree.py) · [results/ane_tree_spec_report.json](results/ane_tree_spec_report.json) |
| **`3x TB5` Bulk `BF16` RDMA Wire** | `17.61 GB/s` (`63.5%`) | **`27.80 GB/s`** (`0 ULP` bit-exact; DDP stall `7.49% → 1.18%` `<6 ms` DVFS cliff) | **`100.3%`** | [native/silicon_rdma.cpp](native/silicon_rdma.cpp) · [results/rdma_async_ddp_report.json](results/rdma_async_ddp_report.json) |
| **2-Node DDP Scaling & `70B` QLoRA** | `89.5%` (`24,625 tok/s`) | **`95.9%` (`28,332.8 tok/s`)** + **`70B` QLoRA (`155 tok/s`, `0.005%` RDMA)** | **`95.9–103.8%`** | [distributed_trainer.py](distributed_trainer.py) |
| **16-Core ANE Async Overlap (`S=4`)** | Sequential (`1.12 tok/sw`) | **`0.000 ms/sw` wait (`100.0%` hidden)** · **`9,504` (`7B`) / `5,521` (`70B`) cand/s** | **`100%` overlap** | [native/ane_bridge.mm](native/ane_bridge.mm) |
| **Combined `256 GiB` UMA Residency** | `126 GiB` (`49.2%`) | **`208.96 GiB` (`405B`) / `207.79 GiB` (`671B`) / `197.01 GiB` live `235B+70B`** | **`81.6%` (`0` swap)** | [benchmark_uma_256gb.py](benchmark_uma_256gb.py) |
| **Real-BPE `SiliconNativeLM` Training** | Byte-level `10M` 1N | **`27.82` vs `35.10` PPL (`-20.7%`)**, `97.0%` 2N scaling, `823.4 tok/s` exact `MTP-4` | **`4.0×` fewer syncs** | [train_silicon_native_bpe.py](train_silicon_native_bpe.py) |

---

## 5. `v3.2.0` Wave 2 Breakthroughs (Aligned With Apple ML Research & M5 Silicon Papers)

1. **Pre-Trained HF `EAGLE-3` + Apple `Mirror-SD` Layer-40 Overlap + `<32 MB` `Orion` ANE + Metal Bitmask Tree FlashAttention ([mirror_eagle3_ane.py](mirror_eagle3_ane.py), [results/mirror_eagle3_report.json](results/mirror_eagle3_report.json)):**
   - Real pre-trained `nebius/EAGLE3-Llama-3.3-70B-Instruct` on live `TP=2` `Llama-3.3-70B-4bit`: **`+70.6%` faster prose (`32.48 tok/s`, `exact_parity=True`)**, **`+269%` higher Enterprise acceptance (`4.58–5.08 tok/sw`, `82.98 tok/s` HIPAA JSON / `82.21 tok/s` Python)**.
   - Apple `Mirror-SD` Layer-40/80 early-exit overlapped with a **`28.0 MB` (`<32 MB` Orion SRAM cliff, 27 fused ops)** 16-Core ANE graph: **`ane_wait = 0.000065 ms` (`99.99%` hidden)**, `<0.6%` split overhead, `exact_parity=True`.
   - Custom Metal bitmask Tree-Causal FlashAttention (`cpp_tree_causal_sdpa`, `M <= 64`, 0 float mask): up to **`2.06×`** standalone speedup, **`54.06 tok/s`** live `TP=2` `70B` `Tree M=32` (`5.29 tok/sw`, `exact_parity=True`).
2. **Combined Fused Metal 4 `3× TB5` Async DDP + `BaseRT` Metal 4 `matmul2d` MoE + `DoubleKV` PolarQuant ([basert_metal4_moe.py](basert_metal4_moe.py), [distributed_trainer.py](distributed_trainer.py), [results/basert_polar_report.json](results/basert_polar_report.json)):**
   - Live 2-node `Qwen2.5-7B-4bit` LoRA DDP: **`2,000.8 tok/s` (`+22.3%`, `62.41 TFLOPS`, `99.3%` scaling, `0.68 ms` `<6 ms` DVFS-safe wait)**; full-param `SiliconNativeLM`: **`31,747.3 tok/s` (`+12.1%`, `60.49 TFLOPS`, `96.8%` scaling, `3.10 ms` DVFS-safe wait)**.
   - Metal 4 `mpp::tensor_ops::matmul2d` cooperative-tensor fused MoE `gate_up+SiLU` (`cos=1.000000`): **`4.71×`** faster on `30B M=64` (`244 → 51.8 µs`), **`2.13×`** on `235B M=32`, **`1.33×`** on full routed 128E `BaseRTSwitchGLU`.
   - Single-pass `DoubleKV` PolarQuant KV cache: **`3.765×` KV compression** (`70B` `128K` KV `40.0 → 10.6 GiB`, `cos=0.9928`, **`93%`** FP16 decode speed).
3. **`SiliconNativeLM v2` (`PT D=4/8` + `LoopFill` + Compute-Optimal QAT + `LGlobal` MoE) & `212.04 GiB` (`82.8%`) Real-Weight UMA ([silicon_native_v2.py](silicon_native_v2.py), [benchmark_frontier_v2.py](benchmark_frontier_v2.py), [results/frontier_v2_report.json](results/frontier_v2_report.json)):**
   - Apple Compute-Optimal QAT: **`-17.06%` held-out BPE PPL** (`31.05` vs `37.43` Step-0 QAT, exact baked 2-bit match); training-free `LoopFill + MTP-4`: **`739.2 tok/s` (`1,052` peak, `2.06×` vs `L=1`, `100%` exact)**; `LGlobal` Expert Coactivation: **`+20.3%` relative coactivation** (`20.77%` vs `17.26%`); `PT D=8`: **`16×` fewer RDMA barriers** (`160 → 10`); `v2-671B-PT-D4`: **`97.8–272.4 tok/s`** (`16` syncs, `0` swapouts).
   - Live real open-weight `Qwen3-235B-4bit + Llama-3.3-70B-4bit + Qwen3-30B-8bit` (`192.75 GiB` real weights + `B=16×2K` KV): **`212.04 GiB` peak (`82.8%` of `256 GiB` UMA, `0` swap thrashing)**.
4. **Production `server.py`, `mcp_server.py`, & SwiftUI Cockpit (`MiniMesh` DVFS Guard) ([server.py](server.py), [results/prod_dvfs_report.json](results/prod_dvfs_report.json)):**
   - Added `MiniMeshDVFSKeepalive` (`1.063×` P95 TTFT at `100 ms` gaps, `1.189 W` active / `0.854 W` auto-pause standby; reproduced M5 Max `1,000 ms` Stage-2 DVFS cliff `28.9 → 39.4 ms`), `--spec-mode linear|tree`, `/v1/silicon/telemetry`, and upgraded SwiftUI Local AI Cockpit.
5. **`v3.3.0` Engineering Polish ([results/qwen235b_eagle3_report.json](results/qwen235b_eagle3_report.json), [results/v33_polish_report.json](results/v33_polish_report.json)):**
   - **Live 2-Node `Qwen3-235B-A22B-4bit` + `nvidia/Qwen3-235B-A22B-Eagle3`:** Beat `L=1` (`49.6–53.4 tok/s`) on `4/4` Enterprise tasks up to **`62.31 tok/s` HIPAA JSON (`+17.7%`, `2.40 tok/sw` at `K=2`, `3.10 tok/sw` at `K=6`)**, empirically confirming why fine-grained `128E` MoE expert-union blowup peaks at small `K=2` without `LGlobal` Expert Coactivation.
   - **Dynamic Hybrid `BaseRTSwitchGLU` (`basert_metal4_moe.py`):** Parallel O(log M) GPU tile builder + zero-extra-RAM concatenated `GateUp` `gather_qmm` + `fused_swiglu` eliminated Wave 2's skewed-router regression on 48L `Qwen3-30B-A3B-4bit` (`1.066×` `prefill_128`, `1.024×` `batch32_len64` @ `6,527 tok/s`, `1.033×` `L=1` exact parity).
   - **Live `128K`-Context `Llama-3.3-70B-4bit` PolarQuant KV + `server.py` Integration:** Wired `--kv-quant polar` and `--eagle3-model` into `server.py`; verified full `131,058`-token `Llama-3.3-70B-4bit` live decode inside **`10.622 GiB` KV (`46.97 GiB` total active UMA vs `39.99 GiB` FP16 KV = `29.37 GiB` saved, `3.765×` compression)**.

---

## 6. `v4.0.0` Wave 3 Breakthroughs (Production Serving, Real Trained `150M` Checkpoint & Pure Metal 4 Runtime)

1. **Iteration-Level Continuous Batching + `RadixPrefixCache` + `PolarQuant` KV in `server.py` ([continuous_batcher.py](continuous_batcher.py), [server.py](server.py), [results/continuous_batch_report.json](results/continuous_batch_report.json)):**
   - Built a compressed Patricia-trie `RadixPrefixCache` (exact edge-splitting, LRU leaf eviction bounded by `--prefix-cache-mb`, optional `3.765×` `DoubleKV` PolarQuant storage), `BatchPolarQuantKVCache`, and `ContinuousBatchScheduler` integrated directly into `server.py` (`--continuous-batching`, `--max-batch-size 32`, `ThreadingHTTPServer.request_queue_size = 128`, `100%` exact greedy parity on staggered `B=4`).
   - **`Qwen2.5-7B-Instruct-4bit` (`C=32`, ~480-tok shared RAG):** **`861.5 tok/s` aggregate** (**`10.47×`** vs `82.3 tok/s` serialized, `33.5 tok/s/user`), `P50/P95 TTFT = 187.0 / 514.1 ms` (**`13.94×` lower P50 TTFT** vs cold), `97.9%` prefix hit, **`64.9 mJ/tok`** (**`8.41×` lower energy/tok**); `CB-Polar C=32` sustains `356.3 tok/s` (`4.33×`) inside `374.2 MiB` KV (`3.765×` compressed).
   - **`Qwen3-30B-A3B-4bit` MoE (`C=32`):** **`371.1 tok/s` aggregate** (**`3.62×`** vs `102.5 tok/s` serialized), `P50 TTFT = 199.8 ms` (**`11.06×` lower** vs cold), `97.6%` prefix hit, **`164.2 mJ/tok`** (**`2.86×` lower energy/tok**).
2. **Real Trained `150M` Real-BPE `SiliconNativeLM v2` Checkpoint Over Live 2-Node `3× TB5` Fused Metal 4 DDP ([train_native_v2_checkpoint.py](train_native_v2_checkpoint.py), [results/silicon_native_v2_ckpt_report.json](results/silicon_native_v2_ckpt_report.json)):**
   - Trained a real `150.05M`-effective-param (`96.51M` physical, `16,384` Qwen3 BPE vocab, `PT D=4` `6.4×` fewer RDMA syncs, **`8.42 MB` packed 2-bit `R=3` SLC-resident core**, `MTP-4` + `LoopFill`) checkpoint for `1,200` steps (`19.66M` real tokens, `7.05 min`) across live 2-node `3× TB5` `OverlappedBucketDDP`: **`46,461.3 tok/s` (`2.013× = 100.6%` scaling efficiency, `41.83 TFLOPS`, `2.147 ms` DVFS-safe exposed RDMA stall, `44.14 GB/s` bidirectional BW)**.
   - Compute-Optimal 2-bit QAT (`75%` BF16 → `25%` cosine cooldown + 2-bit STE QAT → exact 2-bit `nn.QuantizedLinear` bake in `11 ms`): held-out BPE PPL **`21.957` → `18.442` → `18.440` (`-0.002` bake delta)**.
   - Exported ready-to-publish HF bundle (`exported_silicon_native_v2_150m/`, `101.06 MB` `model.safetensors`, gitignored): cold reload in **`19.8 ms`** with exact `18.440` PPL and **`1,098.67 tok/s`** `LoopFill + MTP-4` decode (`860.2 tok/s` `MTP-4` = `2.24×` vs `384.4 tok/s` `L=1`; up to `5.73 tok/sweep` on code).
3. **Framework-Free Pure C++20 / Objective-C++ Metal 4 `MPP matmul2d` Runtime ([native/metal4_v4_runtime.mm](native/metal4_v4_runtime.mm), [metal4_v4_runtime.py](metal4_v4_runtime.py), [results/metal4_v4_report.json](results/metal4_v4_report.json)):**
   - Talks directly to `MTLDevice` → `MTLCommandQueue` → **ONE single `MTLCommandBuffer` & `MTLComputeCommandEncoder`** (`MTLLanguageVersion4_0`, `#include <metal_tensor>`, `mpp::tensor_ops::matmul2d`) with **ZERO MLX dependency** at load or execution time.
   - Full-model exact prefill parity: 16L `Llama-3.2-1B-Instruct-4bit` (**`cos = 1.000000`**, exact argmax) and 28L `Qwen2.5-7B-Instruct-4bit` (**`cos = 0.999999`**, exact argmax).
   - Beats stock MLX **`2.04×`** on `128×3584×3584` 4-bit QMM, **`1.67×`** at `512×3584×3584`, **`1.60×`** at `1024×3584×3584`, and **`1.13×`** on `128×8192×2048` fused `gate_up+SiLU`; reaches **`42.53 TFLOPS` (`67.6%` peak)** isolated and **`38.60 TFLOPS` (`61.4%` peak)** full-model 28L prefill (`18,103.6 tok/s` on 1B `L=1024` with lower energy `4,587` vs `4,793 mJ/1k` than MLX; `2,911.4 tok/s` on 7B `L=1024`). On huge `512×18944` projections and `L=2048` attention, MLX's double-buffered NAX (`54.9 TF` / `37.4 TF` SDPA) remains `1.2–1.4×` faster, pinpointing exact double-buffering headroom for `v4.1`.

---

## 7. `v4.1.0` Dual Mac mini M5 Pro (`96 GiB`, `2× 80 Gbps` TB5 RDMA) vs. Dual Mac Studio M5 Max (`256 GiB`, `3× 80 Gbps` TB5 RDMA)

| Metric / Workload | **`2× Mac mini M5 Pro`** (`96 GiB`, `40` GPU cores, `2× TB5`) | **`2× Mac Studio M5 Max`** (`256 GiB`, `80` GPU cores, `3× TB5`) | Key Finding |
|---|---:|---:|---|
| **`4 KB` `all_sum` / Bulk `BF16` Wire** | **`15.75 µs` / `18.59 GB/s` (`99.9%` wire)** | **`14.83 µs` / `27.80 GB/s` (`100.3%` wire)** | Dynamic `ibv_query_port` auto-discovery saturates both `2×` & `3×` TB5 (`0 ULP`) |
| **`Llama-3.3-70B-4bit` (`1N → 2N L=1`)** | `1.75` → **`13.78 tok/s` (`7.87×`, `34.9 W`)** | `13.88` → **`24.68 tok/s` (`1.78×`, `53.3 W`)** | 2× M5 Pro Minis rescue `70B` from UMA starvation to match `1×` M5 Max Studio |
| **`Llama-3.3-70B-4bit` `K=14` Enterprise (`4/4`)** | **`97.55` peak / `72.62` mean (`513.7 mJ/tok`!)** | **`152.15` peak / `121.00` mean (`726.5 mJ/tok`)** | **2× M5 Pro beats Dual M5 Max on energy/token (`-29.3%` `mJ/tok`)!** |
| **`Llama-3.3-70B` Live `128K` PolarQuant KV** | **`2.97 tok/s`** (`10.46 GiB` KV, `24.3 GiB`/mini) | **`2.75 tok/s`** (`10.62 GiB` KV, 1-node) | `3.82×` KV cut unlocks `128K` `70B` comfortably inside `48 GiB`/mini |
| **`Qwen3-30B-A3B-4bit` (`TP=2 L=1` / `B=32`)** | **`170.7` (`184.3 mJ`)** / **`582.6 tok/s`** | **`210.8` (`210.4 mJ`)** / **`1,484` (`DP B=64`)** | Lower `mJ/tok` (`184.3` vs `210.4`) on M5 Pro at `31.5 W` combined |
| **`Qwen2.5-7B-4bit` `CB-Radix C=32` (1N)** | **`537.8 tok/s` (`11.38×`, `60.7 mJ/tok`)** | **`861.5 tok/s` (`10.47×`, `64.9 mJ/tok`)** | `18.86×` lower P50 TTFT & lower energy/tok than M5 Max |
| **`SiliconNativeLM-70B` `B=128` Cluster `NAX`** | **`422.8 tok/s` (`56.75 TF` = `95.6%` NAX, `243.7 mJ`)** | **`817.0 tok/s` (`111.85 TF` = `91.8%` NAX, `269.6 mJ`)** | Higher `NAX` utilization % & lower `mJ/tok` on M5 Pro pod (`103 W` total) |
| **2-Node Fused Async DDP (`NativeLM` / `LoRA`)** | **`98.3%` (`15,226`) / `96.9%` (`932 tok/s`)** | **`96.8%` (`31,747`) / `99.3%` (`2,001 tok/s`)** | Near-perfect linear scaling over `2× TB5` at `54–59 W` combined |
| **Real Open-Weight Combined UMA Peak** | **`76.94 GiB` (`80.1%` of `96 GiB`, `70B+30B-8b+7B`)** | **`212.04 GiB` (`82.8%` of `256 GiB`, `235B+70B+30B-8b`)** | Both pods exceed `80%` real-weight UMA utilization cleanly |
| **Pure Metal 4 MPP `1B L=512` (Zero MLX)** | **`8,428.4 tok/s` (`1.002×` MLX E2E, `73.1%` iso)** | **`16,410.8 tok/s` (`0.79–0.84×` MLX E2E, `67.6%` iso)** | Direct Metal 4 runtime beats stock MLX end-to-end on M5 Pro 20-core GPU |

---

## 8. `v4.2.0` Breakthroughs: `105 TOPS` `INT8` `NAX`, Zero-MLX 1-CB Decode, Fused `CB-Polar`, & Live 3-Node (`224 GiB`) Disaggregated TB5 Serving

1. **Apple M5 (`applegpu_g17s`) MSL 4.0 `matmul2d` `NAX` Precision Roofline ([results/m5_nax_precision_report.json](results/m5_nax_precision_report.json)):**
   - Live `M=N=K=4096` MSL 4.0 `mpp::tensor_ops::matmul2d` sweeps on M5 Max (`40c`) and M5 Pro (`20c`) prove **`INT8 × INT8 → INT32` runs at ~`2×` FP16 throughput**: **`104.97 TOPS`** on M5 Max (`1.82×` FP16 `57.82 TF`; `210 TOPS` dual Studio) and **`56.92 TOPS`** on M5 Pro (`2.00×` FP16 `28.51 TF`; `114 TOPS` dual Minis), while `BF16→FP32` reaches `45.61 / 26.97 TF` and `FP32` `14.68 / 7.78 TF`.
   - Compiler feature-mask inspection (`0x2`) confirms M5 enables `INT4B/UINT4B`, whereas `FP8 (E4M3/E5M2)`, `FP4 (E2M1)`, `INT2B`, and `UE8M0` multiplane block scales in macOS 27.2 headers are forward-looking stubs for future Apple Silicon generations.
2. **Framework-Free Pure Metal 4 Zero-MLX 1-`MTLCommandBuffer` Autoregressive Decode ([native/metal4_v4_runtime.mm](native/metal4_v4_runtime.mm), [results/metal4_v42_decode_report.json](results/metal4_v42_decode_report.json)):**
   - Added persistent GPU KV cache, 4-SG strided online-softmax GQA decode, on-GPU argmax, and vectorized 128-bit `uint4` + 2-row/SG `half4` inner-FMA `m4_qmv4` kernels inside `metal4_v4_generate_greedy` — executing **all `128` autoregressive tokens inside ONE single `MTLCommandBuffer` & `MTLComputeCommandEncoder` with ZERO MLX**:
     - `Llama-3.2-1B-Instruct-4bit`: `287.5` → **`400.19 tok/s` (`+39.2%`, `0.965×` stock MLX `414.71`, `64.8 mJ/tok`)**.
     - `Qwen2.5-7B-Instruct-4bit`: `68.5` → **`92.92 tok/s` (`+35.6%`, `0.983×` stock MLX `94.54`, `128/128` BIT-EXACT greedy parity, `first_diff = -1`)**.
   - *Occupancy Law Validated:* Expanding `m4_dense_qmm4` to `BM=128` + `16 KB` double-buffered `Bs[2]` halved threadgroup occupancy on M5 Max (`42.53 → 35.79 TF`, `38.6 → 29.4 TF` 7B prefill), so prefill stays at the occupancy-optimal `BM=64` (`8 KB` `Bs`) configuration (`12.55 ms` 16L `L=128`).
3. **Single-Pass Left-Padded Fused Batched `PolarQuant` Metal SDPA ([basert_metal4_moe.py](basert_metal4_moe.py), [continuous_batcher.py](continuous_batcher.py), [results/fused_polar_cb_report.json](results/fused_polar_cb_report.json)):**
   - Added `left_pads[b]` ragged sequence support to `doublekv_polarquant_sdpa_decode_128_v2` (`B=8` parity `cos = 1.000000`, `max_err = 0.00006`) and auto-patched `ContinuousBatchScheduler(kv_quant="polar")`.
   - Lifted live `C=32` `CB-Polar` throughput on `Qwen3-30B-A3B-4bit` by **`2.43×`** (`87.7` → **`212.78 tok/s`**, `225.7 mJ/tok`, `48.0 W`, `696.5 MiB` KV); `Qwen2.5-7B-Instruct-4bit` runs **`322.13 tok/s`** in `406.3 MiB` KV (`39.6 W`, `122.9 mJ/tok`).
4. **Live `EAGLE-3` on `2×` M5 Pro & Heterogeneous 3-Node (`224 GiB`) Disaggregated Prefill → Decode over Live `80 Gbps` TB5 RDMA Triangle ([benchmark_3node_disagg_and_eagle3.py](benchmark_3node_disagg_and_eagle3.py), [results/disagg_3node_and_m5pro_eagle3_report.json](results/disagg_3node_and_m5pro_eagle3_report.json)):**
   - **`2×` Mac mini M5 Pro `EAGLE-3` (`Llama-3.3-70B-4bit`):** Open prose `13.87` → **`20.39 tok/s` (`+47.0%`, exact parity)**; `Tree M=24` hits **`24.12 TF` (`40.25%` cluster NAX)**; Enterprise **`49.17 tok/s` HIPAA / `42.44` mean (`4.47 tok/sw`, `1,456 mJ/tok`)**.
   - **Heterogeneous 3-Node (`224 GiB`) Disaggregated Serving (`Mac Studio M5 Max` Prefill → `80 Gbps` TB5 RDMA → `2× Mac mini M5 Pro` Isolated `160 Gbps` `TP=2` Decode Pod):**
     - **Zero-Prefill `L=1024` KV Handoff Parity:** Raw BF16 KV (`320 MiB`, `38.6 ms`) achieved **`16/16` (`100%`) BIT-EXACT tokens**; `3.765×` `PolarQuant` KV (`85 MiB`, `4.82 ms` compress + `10.32 ms` wire) ALSO achieved **`16/16` (`100%`) exact tokens (`cos = 0.99787`)** with ZERO decompression and ZERO prefill on the Minis.
     - **KV Migration Roofline (`L=1K → 16K`):** `1K`: `37.5 → 19.8 ms` (`1.90×` E2E); `2K`: `74.8 → 37.1 ms` (`2.02×` E2E); `4K` (`1,280 → 340 MiB`): `146.0 → 63.6 ms` (`3.74×` wire / `2.30×` E2E — `0.59%` of Studio `4K` prefill!); `16K` (`5,120 → 1,360 MiB`): `593.9 → 176.3 ms` (**`3.85×` wire / `3.37×` E2E**).
     - **Concurrent Zero-Interference Proof:** Under continuous `Studio M5 Max` `4K` prefill waves (`371.9 tok/s`, `115.5 W`), `2×` M5 Pro decode held **`13.59 vs 13.66 tok/s` (`0.51%` delta)** with **`p99 ITL = 74.03 ms` vs `4,635.95 ms` colocated (`62.6×` reduction)** and **`max ITL = 74.04 ms` vs `12,401.88 ms` (`167.5×` reduction)** at `145.5 W` total 3-node cluster GPU power.
