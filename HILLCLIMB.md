# `SiliconLLM` v3 — Apple M5 Max End-to-End Hill-Climbing Engineering Log

- **Hardware Target:** Dual Apple M5 Max (`applegpu_g17s`, 128 GiB Unified Memory each = `256 GiB` combined UMA, `1,228 GB/s` aggregate DRAM, 40-core Metal 4 GPU with hardware `NAX` Neural Accelerators + 18-core ARMv9 CPU; `node1` + `node2` bonded via **3x `80 Gbps` Thunderbolt 5 RDMA cables = `240 Gbps` fabric**)
- **Toolchain:** macOS `27.2.1`, `clang++ -O3 -std=c++20 -mcpu=apple-m5`, Apple Accelerate `cblas_sgemm`, Grand Central Dispatch, Metal 4 MSL (`simd_shuffle_xor`, `affine_qmm_t_nax`, `gather_qmm_rhs`), `xcrun xctrace`, and zero-`sudo` `20 ms`-threaded `libIOReport.dylib`
- **Scientific Integrity Protocol:** All GPTQ Hessians, `(scale, bias)` search, `GatedDeltaNet` gate distillation, and `StateCell128` n-gram priors strictly use `data/books.train`. All perplexity and throughput benchmarks strictly use held-out `data/transfer.test` (*The Time Machine*) with fresh per-run state and 100% target-model speculative verification.

---

## 1. Before-vs-After Progression Summary (`Qwen2.5-1.5B` Primary Donor)

| Metric / Operating Point | `BF16` Baseline | Stock `mlx-lm` 4-Bit | `SiliconLLM` v1 (Initial) | `SiliconLLM` v2 (Pre-Climb) | **`SiliconLLM` v3 (Final Hill-Climbed)** | Net Gain (v3 vs `BF16` / Stock `4-Bit`) |
|---|---:|---:|---:|---:|---:|---|
| **2-Bit Weights & Held-Out PPL (↓)** | `2944.4 MiB` / `42.27` | `828.3 MiB` / `50.56` | `515.9 MiB` / `13,172.08` *(Naive)* | `517.3 MiB` / `3,692.53` | **`517.3 MiB` / `78.59`** | **`5.69x` smaller, `47.0x` lower PPL vs v2** |
| **3-Bit Weights & Held-Out PPL (↓)** | `2944.4 MiB` / `42.27` | `828.3 MiB` / `50.56` | `672.1 MiB` / `83.67` *(Naive)* | `673.5 MiB` / `78.61` | **`673.5 MiB` / `48.38`** | **Beats Stock 4-Bit PPL (`-2.18`) & `154.8 MiB` smaller** |
| **O(1) Hybrid 3-Bit Streaming PPL (↓)** | `42.27` | `50.56` | `161.24` | `97.71` | **`57.63`** | **`-103.61` PPL vs v1 (`-40.08` vs v2)** |
| **`B = 1` Short Decode (`tok/s` ↑)** | `158.7` | `380.6` | `472.0` | `842.1` | **`1,314.0` (`2b`) / `1,202.9` (`3b`) / `1,012.9` (`O1`)** | **`8.28x` (`2b`) / `7.58x` (`3b`) / `6.38x` (`O1`) over BF16** |
| **`B = 1` 4K-Context Decode (`tok/s` ↑)** | `149.7` | `331.8` | `184.0` | `557.5` (`3b`) / `227.7` (`O1`) | **`1,204.4` (`2b`) / `379.6` (`3b`) / `669.8` (`O1`)** | **`8.05x` (`2b`) / `4.47x` (`O1`) over BF16 @ 4K** |
| **`B = 32` Short Concurrent (`tok/s` ↑)** | `3,176.0` | `5,933.6` | *N/A (`B=1` only)* | *N/A (`B=1` only)* | **`6,013.4` (`2b`) / `5,839.2` (`3b`) / `5,516.8` (`O1`)** | **`O1` saves `21.4 GiB` of 32K KV (`7.25` vs `28.67 GiB`)** |
| **`B = 32` 4K Concurrent (`131K` Active Tok)** | `1,803.4` | `2,512.2` | *N/A* | *N/A* | **`3,645.7 tok/s` (`SiliconLLM-O1`)** | **`+45.1%` faster than Stock 4-Bit & `3.66x` less KV (`987` vs `3,611 MiB`)** |
| **32K KV+State Footprint @ `B = 1` (↓)** | `896.0 MiB` | `896.0 MiB` | `226.6 MiB` | `226.6 MiB` | **`226.6 MiB` (`SiliconLLM-O1`)** | **`3.95x` smaller (`669.4 MiB` saved/user)** |
| **GPU Energy (`mJ/token` ↓, `libIOReport`)** | `63.56 mJ/tok` | `73.08 mJ/tok` | — | `39.02 mJ/tok` (`B=1`) | **`26.96 mJ/tok` (`B=1`) $\to$ `11.15 mJ/tok` (`B=32`)** | **`2.71x` lower @ `B=1`, `6.55x` lower @ `B=32` vs 4-Bit** |
| **`xctrace` Inter-Command-Buffer Gap (↓)** | — | — | — | `5.8 µs` *(Python loop)* | **`0.7 µs` *(Zero-Python C++20 engine)* ** | **`8.3x` tighter Metal submission queue** |

---

## 2. Iteration-by-Iteration Hill-Climb Record (`Climbs 1–22`)

### Climb 1 — Multi-Core C++20 Hadamard-Space Block-Cholesky GPTQ (`native/fast_gptq.cpp`)
- **Bottleneck:** Calibration-free Gaussian clipping (`z_clip`) in rotated Hadamard space left correlated quantization errors across `256`-wide Walsh-Hadamard blocks (`3,692.53` 2-bit PPL, `78.61` 3-bit PPL).
- **Intervention:** Implemented layer-sequential Hadamard-space Block-Cholesky GPTQ + 15-point activation-weighted `bfloat16` `(scale, bias)` search in multi-core C++20 (`libfast_gptq.dylib`, Grand Central Dispatch + Apple Accelerate `cblas_sgemm`), packing bitstreams straight into MLX's native `affine_qmm_t_nax` layout (`0.0 ns` runtime overhead).
- **Result:** 3-bit held-out PPL plunged `78.61` $\to$ **`48.38`** (beating Stock 4-Bit `50.56` while `154.8 MiB` smaller); 2-bit held-out PPL plunged `3,692.53` $\to$ **`78.59`** (`47.0x` reduction).

### Climb 2 — Fused Metal `QKV+Tree-RoPE` + Single-Dispatch `fused_deltanet_prefill_evict_metal` + Streaming Gate Distillation
- **Intervention:** Built `fused_qkv_rope_split_metal` (`10.12 µs` for an 8-node tree, `4.41x` kernel speedup), `fused_deltanet_prefill_evict_metal` (`15.87 µs` vs `1,186.1 µs`, **`74.75x` speedup**), wired C++20 Hadamard-GPTQ into `fuse_hadamard_qkv`, and added `precompute_distill_cache` streaming `O(1)`-RAM distillation (`15x` faster, `2.4s` for `21/28` layers).
- **Result:** `SiliconLLM-O1` streaming 3-bit PPL dropped from `97.71` $\to$ **`57.63`**.

### Climbs 3 & 4 — Two-Tier C++20 `SessionTreeDrafter` + Parallel Metal `NAX` Tree Speculation (`native/uma_engram.cpp`)
- **Intervention:** Built `SessionTreeDrafter` in C++20 (`1.13 µs` per 8-node tree in ARMv9 L1d cache): O(1)-chained `14..2`-gram live session suffix index blended with `StateCell128` 5/4/3/2-gram corpus backoff, primary-chain-first topological ordering, and parallel tree-causal verification across Full-KV SDPA and `GatedDeltaNet`.
- **Result:** Lossless verified tokens/sweep climbed to **`3.86–4.21`** on 3-bit and **`5.53`** on 2-bit, pushing all three `Qwen2.5-1.5B` arms past **`1,012.9–1,314.0 tok/s` median (`1,735.4 tok/s` peak)**.

### Climb 5 — Zero-Copy-on-Write `_staged_tree_kv` Commit & `@mx.compile` A/B Audit
- **Intervention:** Replaced CoW `KVCache` fancy-indexing with `trim(L) + update_and_fetch` (`refcount == 1` preserved) and reverted Python `@mx.compile` in favor of compiled C++20 graph construction.

### Climb 6 — Multi-Model / Cross-Architecture Dynamic Generalization
- **Intervention:** Generalized all FWHT, RMSNorm+FWHT, SwiGLU+FWHT, QKV+RoPE, and `GatedDeltaNet` kernels to `BLOCK in {256, 128, 64}`, `HEAD_DIM in {64, 128, 256}`, QKV bias / no-bias, tied / untied embeddings, and standard + Llama-3 scaled RoPE.
- **Result:** Zero-code-change execution on **`Qwen2.5-0.5B`** (**`1,472.4 tok/s` @ `B=1`, `11,744.5 tok/s` @ `B=32`**) and **Meta `Llama-3.2-1B`** (**`1,738.1 tok/s` = `11.90x` over BF16 @ `B=1`, `7,160.0 tok/s` @ `B=32`**).

### Climb 7 — Zero-Python Native C++20 + Direct Metal 4 Engine (`native/silicon_engine.cpp`)
- **Intervention:** Built `libsilicon_engine.dylib` (`-O3 -std=c++20 -mcpu=apple-m5`, `QOS_CLASS_USER_INTERACTIVE`), wrapping MLX Unified Memory buffers zero-copy and linking directly against `libmlx.dylib` + `libuma_engram.dylib`.
- **Result:** Cut `xctrace` inter-command-buffer GPU idle gap from `5.8 µs` $\to$ **`0.7 µs`**.

### Climb 8 — `B = 1..32` Concurrent Multi-User Serving + Zero-Copy Ragged Batched Speculation
- **Intervention:** Added `mx::async_eval`-pipelined `B = 1..32` `NAX` batched serving (`K = 1`) plus Zero-Copy Ragged Batched Speculation (`K = 2..5` for `B = 2..16`) via `valid_slots` (`1` byte/slot, `0` KV bytes moved on ragged acceptance).
- **Result:** Scales `1.5B` to **`6,013.4 tok/s` @ `B = 32` short** (`11.15 mJ/tok`) and **`3,645.7 tok/s` @ `B = 32` $\times$ 4K (`+45.1%` over Stock 4-Bit `2,512.2 tok/s` in `3.66x` less KV)**.

### Climb 9 — Hardware Trace Audit: `#pragma unroll` Vector Register Promotion & `20 ms` Threaded `IOReport` Accumulator
- **Intervention:** Added `#pragma unroll` across all generalized MSL loops (`0` register spills across `27` compiled `applegpu_g17s` shaders) and upgraded `native/ioreport_telemetry.mm` with a `20 ms` background `std::thread` delta accumulator so `60–80 W` multi-second runs never wrap the `53.7 ms` (`2^32 nJ`) 32-bit hardware energy counter.

### Climbs 10 & 11 — Large-Dense (`7.6B`) & Sparse MoE (`64`-Expert `7B` + `128`-Expert `30.5B`) Support
- **Intervention:** Fused Per-Head (`QK_NORM_MODE=1`) and Full-Vector (`QK_NORM_MODE=2`) QK-RMSNorm into `cpp_qkv_rope_split`; built multi-core C++20 `fast_gptq_quantize_experts_pack` with Shared-Rotation exact `bf16` router + Ledoit-Wolf shrinkage (`gate_up` toward $H_{\text{global}}$, `down` toward $\text{diag}(H_{e,\text{routed}})$); and derived the Apple M5 Max SLC-vs-DRAM MoE speculation policy (`Tree-5` for `<= 2.1 GiB` 2-bit 64-expert MoE; `L = 1` for `>= 2.9 GiB` / `128`-expert MoE).

### Climbs 12, 13 & 14 — Headless Thunderbolt 5 `node2` Offload + Deep Residual/Router/Counting-Sort/Combine Metal 4 Fusions
- **Bottleneck:** Across `48`-layer `128`-expert `Qwen3-30B-A3B` and `16`-layer `64`-expert `OLMoE-1B-7B`, unfused residual adds, MoE router softmax + `argpartition` + `take_along_axis` + top-$k$ renormalization (`8` dispatches/layer), `2 x mx::argsort` + `2 x mx::take` (`6` dispatches + `2` `[B*8, D]` copies/layer at `B >= 8`), post-SDPA `[B, H, L, D] -> [B, L, H*D]` `copy_g_nd` transposes, and final-layer `RMSNorm` generated `~1,150` extra small Metal dispatches per token.
- **Interventions (`native/silicon_engine.cpp`):**
  1. **`cpp_residual_rmsnorm_fwht_multi`:** Fuses `h + attn_out` + `post_norm` (+ optional `FWHT`) and `h + mlp_out` + next-layer `in_norm` (or final-layer `*final_norm_w` with `WRITE_H=0, DO_FWHT=0`, eliminating `readout_argmax`'s standalone `rms_norm`).
  2. **`cpp_moe_router_topk`:** Single zero-barrier register simdgroup kernel fusing optional router bias + FP32 `simd_max`/`simd_sum` Softmax + iterative `simd_max`/`simd_min` Top-$k$ + optional Top-$k$ renormalization (`8 -> 1` kernel/layer).
  3. **`cpp_moe_counting_sort` + Exact NAX `gather_qmm_rhs` Crossover + `cpp_moe_combine_residual_rmsnorm_fwht`:** Replaces `2 x mx::argsort` + `floor_divide` + post-down `mx::take` with one `256`-thread shared-memory counting sort (`O(N + E)`), dispatches block-grouped `gather_qmm_rhs` NAX when routed density `total_assign / E >= 3` (`566.4 µs` vs `732.7 µs`, `+29.4%`) and zero-copy `lhs_indices = tok_gather` when `< 3`, and gathers directly via `inv_order` inside fused Top-$k$ weighted combine + residual + next-layer `RMSNorm` + `FWHT`.
  4. **`cpp_transpose_bhld_fwht_multi`:** Fuses `[B, H_Q, L, D] -> [B, L, H_Q*D]` SDPA transpose directly into Rademacher sign + `FWHT` for `L > 1` sweeps.
- **Result on Dedicated Headless `node2`:**
  - **`Qwen2.5-7B-Instruct` (`7.6B` Dense):** `SiliconLLM-Fast` 3-Bit (`30.40` PPL) surged to **`349.4 tok/s` (`10.46x` over BF16 `33.4 tok/s`, `312.4 tok/s` @ 4K, `198.20 mJ/tok`)**; `UltraFast` 2-Bit (`39.72` PPL) hit **`285.5 tok/s` (`B=1`) / `2,297.0 tok/s` (`B=32`)**; `SiliconLLM-O1` 7B hit **`1,405.3 tok/s` @ `B=32` $\times$ 4K (`+40.5%` over Stock 4-Bit)**.
  - **`OLMoE-1B-7B` (`64` Experts):** `UltraFast` 2-Bit (`2.1 GiB`, `52.72` PPL) jumped `476.8` $\to$ **`772.9 tok/s` (`B=1`, `+62.1%`)** and `2,470.3` $\to$ **`3,380.3 tok/s` (`B=32`)**; `Fast` 3-Bit (**`46.75` PPL beating Stock 4-Bit `48.01`!**) jumped `356.2` $\to$ **`544.4 tok/s` (`73.78 mJ/tok`)** and **`2,952.7 tok/s` (`B=32`)**; `SiliconLLM-O1` MoE hit **`476.7 tok/s` (`B=1`, `408.3 tok/s` @ 4K)** and **`939.2 tok/s` @ `B=16` $\times$ 4K (`+50.4%` over Stock 4-Bit)**.

### Climb 15 — Frontier `30.5B` `Qwen3-30B-A3B` Full 2-Bit / 3-Bit Per-Expert Hadamard-GPTQ & `36/48` O(1) `GatedDeltaNet` Rearchitecture
- **Intervention:** Added `O(1)`-RAM layer-by-layer donor dequantization + Ledoit-Wolf Per-Expert Hadamard-GPTQ across all `48 x 128 = 6,144` experts (`18,432` expert matrices) and `36/48` streaming `GatedDeltaNet` gate distillations on `mlx-community/Qwen3-30B-A3B-8bit` (`~168s` full `30.5B` GPTQ conversion on `node2`).
- **Measured `30.5B` Results (`SCALE_MOE_RESULTS.md`):**
  - **Stock 4-Bit (`16,379 MiB`, `21.60` PPL):** Stock Python `mlx-lm` `157.4 tok/s` $\to$ **C++20 Fused `L=1` = `192.3 tok/s` (`+22.2%`, `341 GB/s` = `55.5%` of physical DRAM roofline, `187.30 mJ/tok`)**, **`766.0 tok/s` (`B=32`)**.
  - **`SiliconLLM-UltraFast 30B-A3B` (`2-Bit` Per-Expert GPTQ, `9,269.3 MiB` = `9.05 GiB`):** Rescued 2-bit PPL from `78.43` (Naive 2-Bit) $\to$ **`36.90` PPL (`2.13x` lower)** and crossed **`202.1 tok/s` (`B=1`, `164.3 tok/s` @ 4K, `133.86 mJ/tok` @ `B=32`)** — running a `30.5B` frontier MoE above `200 tok/s` in `9.05 GiB` (fitting a `16 GB` MacBook Air!).
  - **`SiliconLLM-Fast 30B-A3B` (`3-Bit` Per-Expert GPTQ, `12,833.3 MiB` = `12.53 GiB`):** **`23.03` PPL** (within `1.43` of 4-Bit while `3.46 GiB` smaller) at **`195.2 tok/s` (`B=1`)** and **`735.7 tok/s` (`B=32`)**.
  - **`SiliconLLM-O1 30B-A3B` (`3-Bit` Per-Expert GPTQ + `36/48` O(1) `GatedDeltaNet`, `12,838.8 MiB`):** **`27.57` PPL**, cut `32K` KV cache `3.95x` from `3,072.0` $\to$ **`777.0 MiB`/user (`73.4 GiB` saved @ `B=32`)**, and reached **`539.8 tok/s` @ `B=32` $\times$ 4K (`131K` active tokens — `+26.7%` faster than Stock 4-Bit `425.9 tok/s` in `3,371` vs `12,333 MiB` KV)**.

### Climb 16 — Lock-Free 4-Regime Adaptive C++20 `3x TB5` (`240 Gbps`) RDMA Engine (`native/silicon_rdma.cpp`, `silicon_rdma.py`)
- **Bottleneck:** Stock Apple `JACCL` scales `256 MB` bandwidth across 3 bonded Thunderbolt 5 cables (`rdma_en9`, `rdma_en3`, `rdma_en4`) to `25.35 GB/s` (`3x_jaccl`) / `27.28 GB/s` (`3x_jaccl_ring`), but **regresses small-message `4 KB` `all_sum` latency from `24.2 µs` (`1x_jaccl`) $\to$ `37.0 µs` (`3x_jaccl`) / `43.0 µs` (`3x_jaccl_ring`)** due to `jaccl::ThreadPool` mutex/condvar `ulock_wake` transitions, `local_staging` triple copies, and 2-hop rings.
- **Intervention:** Built `Silicon3RailGroupImpl : public mlx::core::distributed::detail::GroupImpl` (`libsilicon_rdma.dylib`) with persistent pre-posted receive rings (respecting Apple `librdma.dylib`'s exact `recv_sge.length == send_sge.length` rule and `2 MiB`/QP posted-recv budget), ARMv8.6-a native `__bf16`/NEON SIMD reductions, optional zero-copy UMA `ibv_reg_mr`, and 4 payload-adaptive regimes: `<=16 KB` 1-rail zero-staging fast path, `16–256 KB` lock-free single-thread 3-rail 1-hop full-duplex striping overlapping SIMD reduction with peer DMA, `256 KB–64 MB` GCD 3-core `PIPELINE=4` x `64 KB`, and `>64 MB` GCD 3-core `PIPELINE=4` x `256 KB`.
- **Measured Result (`studio1 <-> studio2`, bit-exact BF16/FP32 `all_sum` & `all_gather`, `4 KB .. 256 MB`):**
  - **`4 KB`:** **`14.83 µs`** C++ wire (`32.5 µs` MLX stream) — **`1.63x` faster** than `1x_jaccl`, **`2.50x` faster** than `3x_jaccl`, **`2.90x` faster** than `3x_jaccl_ring`.
  - **`16 KB` / `64 KB` / `128 KB` (`L=8` 70B TreeSpec) / `256 KB`:** **`17.67` / `20.96` / `27.17` / `35.38 µs`** C++ wire (`30.1` / `40.0 µs` MLX stream at `16`/`128 KB`).
  - **`1 MB` / `64 MB` / `256 MB`:** **`65.58 µs` (`15.99 GB/s`, `2.71x`)** / **`26.75–27.43 GB/s`** / **`27.69–27.71 GB/s` (`221.7 Gbps`, `99.4%` of 3x wire speed, `2.98x` vs `1x_jaccl`, `4.51x` vs `1x_ring`)**.

### Climb 17 — Zero-Python C++20 `TP=2` Engine + Block-Diagonal FWHT Commutativity + `64`-Byte Vocab-Parallel Argmax (`tp_sharding.py`, `native/silicon_engine.cpp`)
- **Bottleneck:** Previous 2-node Tensor Parallelism fell back to Python `mlx_lm` TP, losing C++20 command-buffer fusion, 2/3-bit Hadamard-GPTQ, `3:1 O(1)` `GatedDeltaNet`, and transferring full `[L, 152064]` logits.
- **Intervention:** Implemented `shard_model_tp()` across Dense BF16/4-bit, 2/3-bit Hadamard-GPTQ (zero-math block-boundary slicing when `B_full == B_local`, automatic `FWHT-256 -> FWHT-128` re-rotation when e.g. `768 -> 384`), `SwitchGLU` / `HadamardMoEMLP` (replicated router + intermediate-sharded experts with `DO_RESIDUAL=0` fused combine so every layer needs only **`2` `all_sum`s**), `GatedDeltaNetAttention`, and **Vocab-Parallel Argmax** (row-sharded `lm_head` + single `8*B*L`-byte `all_gather`: `8 B` at `L=1`, `64 B` at `L=8`, cutting `lm_head` DRAM read `2x`). Wired directly to `SiliconRDMAGroup.handle` (`void*`) in `NativeSiliconEngine`.
- **Measured Result (`48/48` bit-exact `TP=1 == TP=2`):**
  - **`Qwen2.5-7B` (`BF16` / `4-Bit` / `3-Bit` Hadamard):** `L=1` scaled to **`51.67` (`1.68x`) / `181.97` (`1.55x`) / `200.90 tok/s` (`1.46x`)**; `4K` prefill accelerated **`1.59–1.64x`** (`6,117–6,457 tok/s`).
  - **`Qwen3-30B-A3B` (`128`-Expert MoE):** `4-Bit` `TP=2` `L=1` hit **`207.02 tok/s`** (**beating 1-node `192.3 tok/s`** and **`2.19x` faster** than Python TP `94.5 tok/s`, `4K` prefill `7,003 tok/s`); `B=64` Data-Parallel fleet hit **`1,484.3 tok/s` (`121.8 mJ/tok` @ `160.9 W`)**.

### Climb 18 — Synchronized Zero-Communication `L = 8` Distributed Tree Speculation over `3x TB5`
- **Intervention:** Executed deterministic ARMv9 L1d `SessionTreeDrafter` identically on Rank 0 and Rank 1 (`0` bytes draft sync), verified all `8` tree nodes in one parallel `NAX` + `3x TB5` `all_sum` sweep (`[1, 8, H]` = `56–128 KB` hitting Regime 2 `20.96–27.17 µs` 3-rail striping!), and committed identical global argmax tokens via `64`-byte Vocab-Parallel `all_gather`.
- **Measured Result (`data/transfer.test`, `48/48` bit-exact `L=1 == L=8`):**
  - **`Qwen2.5-7B`:** `BF16` **`74.56 tok/s`** (`2.42x` vs 1N, `464 mJ/tok`); `4-Bit` **`351.11 tok/s`** (`295 mJ/tok`, `+33.6%` over `1x jaccl` `268.65 tok/s`); `3-Bit` **`213.53 tok/s`**.
  - **`Qwen3-30B-A3B` `3-Bit` Hadamard:** **`272.33 tok/s`** (`2.67 tok/sw`, `283 mJ/tok`).
  - **`Llama-3.3-70B`:** Full `BF16` (`133.4 GiB`) **`20.43 tok/s`** (`5.70 tok/s` `L=1`, `11.5–16.1 tok/s` @ `2.5–3.5 tok/sw`); `4-Bit` (`37.0 GiB`) **`23.81 tok/s` (`L=1`, `1.83x`) / `49.69 tok/s` (`L=8`) / `396.18 tok/s` (`B=32`)**; `3-Bit` (`29.0 GiB`) **`29.23 tok/s` (`L=1`) / `111.97 tok/s` (`L=8`; `59–82 tok/s` @ `2.5–3.5`) / `412.89 tok/s` (`B=32`)**; `2-Bit` (`21.0 GiB`) **`38.33` / `73.89` / `430.08 tok/s` (`B=32`)**.

### Climb 19 — Frontier `180B` Dense & `235B-A22B` MoE (`256 GiB` UMA) + Resolving `newBufferWithBytesNoCopy` Wired-Residency Double-Counting
- **Bottleneck:** Above `58 GiB`/node (`Qwen3-235B-A22B` `4-Bit` `123.5 GiB` = `61.8 GiB`/rank), wrapping MLX `mx.array` buffers with `newBufferWithBytesNoCopy` double-counted Metal wired residency (`2 x 61.8 = 123.6 GiB > 115.2 GiB` wired limit), throttling GPU power to `8–11 W` (`2.20 tok/s`).
- **Intervention:** Host-backed `wrap_uma_ptr` via `cpu_pin=True` to restore exact `1x` wired Metal residency across `>58 GiB`/rank checkpoints.
- **Measured Result:**
  - **`Qwen3-235B-A22B` MoE (`94L, 128E, Top-8`):** `4-Bit` (`123.5 GiB`, OOM on 1N) jumped **`24.1x`** from `2.20` $\to$ **`52.96 tok/s` (`L=1`, `71.1 W`, `1,598 mJ/tok`)** and **`81.70 tok/s` (`L=8`)**; `3-Bit` Hadamard (`96.4 GiB`) reached **`53.58 tok/s` (`L=1`) / `76.19 tok/s` (`L=8`, `84.3 ms` TTFT)**.
  - **`180B` Dense (`84L, H=12288`):** `4-Bit` (`96.6 GiB`) hit **`9.88 tok/s` (`L=1`, `955 GB/s` eff. DRAM) / `33.81 tok/s` (`L=8`)**; `3-Bit` (`75.7 GiB`) hit **`12.39 tok/s` (`L=1`, `938 GB/s` eff. DRAM) / `25.34 tok/s` (`L=8`)**.

### Climb 20 — Real Open-Weight Frontier `70B` & `235.1B` Validation + Exact Vocab-Parallel Distributed `logsumexp` Perplexity (`benchmark_real_frontier_tp2.py`, `native/silicon_engine.cpp`)
- **Intervention:** Downloaded & mirrored `161.56 GiB` of real open-weight Hugging Face frontier checkpoints across `80 Gbps` TB5 (`1.58–2.05 GiB/s`: `95.81 GiB` `Qwen3-235B-A22B-3bit` mirrored in `49.4s`), and implemented `silicon_engine_eval_perplexity` in C++20 using a `2 KB` `[W, 2, S]` `(local_logsumexp, local_target_logit)` `all_gather` so exact teacher-forced perplexity runs across `TP=2` in `1x` wired residency without gathering full `[S, 151936]` logits.
- **Measured Real-Weight Results (`results/real_frontier_report.json`, `CLUSTER_SIZING.md` Section 3B):**
  - **`Qwen3-235B-A22B-3bit` (`95.81 GiB` real `235.1B` 128-Expert Frontier MoE, `OOM` on 1-node):** **`53.86 tok/s` (`L=1`) / `54.00 tok/s` (`AdaptiveSpec`)**, **`1,182 tok/s` `2K` prefill (`1,732 ms`)**, **`179.5 tok/s` (`B=32` TP)**, **`22.74` held-out PPL**, and **`4/4` (`90.0%`) programmatic enterprise verification at `53.7 tok/s`** — drawing only **`91.3 W` combined 2-node GPU power (`1,945 mJ/tok`)**!
  - **`Llama-3.3-70B-Instruct-4bit` (`36.98 GiB`):** `13.88` (1N) $\to$ **`22.18 tok/s` (`L=1`, `1.60x`)**, **`378.6 tok/s` (`B=32` TP)**, **`717 tok/s` `2K` prefill**, **`7.36` held-out PPL**, and **`4/4` (`100.0%`) enterprise verification at `37.2 tok/s`** (`41.9–42.6 tok/s` on HIPAA JSON & Policy RAG).
  - **`Llama-3.3-70B-Instruct-3bit` (`28.77 GiB` stock RTN):** `17.37` (1N) $\to$ **`27.61 tok/s` (`L=1`) / `36.45 tok/s` (`AdaptiveSpec`, `2.10x` vs 1N)**, **`387.0 tok/s` (`B=32` TP)**, `14.73` PPL (`3/4` enterprise due to un-rotated stock RTN SQL comma outliers).

### Climb 21 — Physics-Aware Adaptive Speculative Gate & Live `3x TB5` 12-Point `Silicon3RailRDMA` Coordinate Ascent (`native/uma_engram.cpp`, `native/silicon_engine.cpp`, `overnight_minmax.py`)
- **Bottleneck:** Forcing `L = 8` tree verification sweeps on cold high-entropy literary prose (`1.02–1.08 tok/sweep` on `70B`) burned `+55%` extra GPU dynamic watts (`93.6 W` vs `58.1 W`) with zero net speedup, while `128`-expert MoEs fan out Top-8 expert DRAM reads (`~24–45` experts vs `8` at `L=1`) whenever `root_match_len < 5`.
- **Intervention:** Added `drafter_probe_root` (`0.2 µs` in ARMv9 L1d) and a zero-communication deterministic `(root_match_len, root_top_prob, ema_acc)` gate in `silicon_engine_generate_speculative_b1` (100% lockstep across `TP=2` ranks with `0` extra RDMA packets), plus ran a 12-point live hardware coordinate-ascent sweep over `(r1_max, r2_max, chunk_bytes, zero_copy)` confirming `17.83 µs` @ `4 KB`, `19.54 µs` @ `16 KB`, `23.92 µs` @ `64 KB`, `30.25 µs` @ `128 KB`, and `27.47 GB/s` (`219.8 Gbps`) @ `256 MB` on MLX streams.
- **Measured Result:** Slashed `Llama-3.3-70B-4bit` cold-prose speculative cluster watts by **`-22.6%`** (`93.6 W -> 72.4 W`, `4,458 -> 3,609 mJ/tok`) while preserving `100%` of `L = 8` speedup on structured enterprise tasks and `Qwen2.5-7B` (`351.1 tok/s`).

### Climb 22 — Disjoint Multi-Domain Calibration & `1:1` Hybrid `O(1)` `GatedDeltaNet` Climb to `4/4` Enterprise Verification (`overnight_minmax.py`, `ENTERPRISE_BENCHMARKS.md`)
- **Bottleneck:** Literary-only (`books.train`) calibration left `Qwen2.5-7B` `SiliconLLM-Fast` `3-Bit` at `3/4` (`75.0%`) and `3:1` `W=64` `SiliconLLM-O1` at `1/4` (`41.2%`) on strict enterprise JSON/SQL/Python/1.3K-token needle-in-a-haystack RAG verification.
- **Intervention:** Constructed a strictly disjoint multi-domain calibration set (zero overlap with `transfer.test` or `ENTERPRISE_TASKS`) and swept `O(1)` `GatedDeltaNet` window sizes (`W in {64, 128, 256, 512}`) and anchor ratios (`anchor_every in {4, 3, 2}`).
- **Measured Result (`OVERNIGHT_MINMAX_RESULTS.md`):**
  - **`Qwen2.5-7B` `SiliconLLM-Fast` `3-Bit` (`3.14 GiB`):** Climbed `75.0%` $\to$ **`4/4` (`100.0%`) at `212.9 tok/s` (`30.06` PPL, `349.6 mJ/tok`)**.
  - **`Qwen2.5-7B` `SiliconLLM-O1` `3-Bit` (`14/28` `O(1)`, `W=512`, `49.1%` 32K KV cut):** Climbed monotonically `30.0% -> 66.2% -> 81.2% -> 87.5% ->` **`4/4` (`93.8%`) at `182.5 tok/s` (`239.2 tok/s` on SQL, `32.53` PPL)**!
  - **`Qwen3-30B-A3B` (`30.5B` 128-Expert MoE):** Achieved **`4/4`** across every tier — `Fast` `3-Bit` (`12.5 GiB`, **`100.0%`**, `186.9 tok/s`, `25.60` PPL), `O1` `3-Bit` (`24/48` `O(1)`, `W=256`, `49.5%` 32K KV cut, **`4/4` `93.8%`**, `164.2 tok/s` 1N / **`166.7 tok/s` `TP=2`**, `24.53` PPL), and `UltraFast` `2-Bit` (`9.05 GiB`, **`4/4` `93.8%`**, **`193.8 tok/s`**, `240.2 mJ/tok`).
