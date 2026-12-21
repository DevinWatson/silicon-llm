# `SiliconLLM v5.0` Master Implementation Plan — *Project "Unified Organism"*

> **Handoff Target:** Active Engineering Session `a7ce03ff-29d3-4366-a3a7-0ee341b8a1ad`  
> **Objective:** Unify `SiliconLLM`'s native subsystems into a single heterogeneous compiler and cognitive serving engine that decisively beats **all 10 competing runtimes** (`mlx-lm`, `llama.cpp`, `Ollama`, `vllm-mlx`, `oMLX`, `exo`, `uzu`, `MetalRT`, `ANEMLL`) across **every single-node, multi-user `C=32`, 30-model 2026 architecture, 4-node `352 GiB` cluster, out-of-core `>500 GB`, and agentic reasoning benchmark**.

---

## 0. Non-Negotiable Scientific & Engineering Invariants

1. **Strict Apples-to-Apples Integrity:** All head-to-head greedy rows (`temperature=0.0`) must preserve **100% lossless target-distribution / greedy parity** against the stock checkpoint (verified via token/hash checks and `generated_tokens >= 16` guards in `test_head_to_head_suite.py`). Lossy/re-quantized presets (`3-Bit FWHT`, `2-Bit QAT`, `O1 DeltaNet`) must be reported in explicitly labeled rows alongside stock `4-bit` lossless rows—never conflated.
2. **Uniform Hardware Telemetry:** Keep external `benchmarks/telemetry_wrap.py` (`libIOReport` GPU/ANE/CPU/Package Watts, `mJ/tok`, GPU DVFS MHz, `50 ms` process-tree peak RSS, `vm_stat` swapouts delta) identical across all runtimes.
3. **Zero Regression on Existing `195/195` Tests:** Every phase must compile cleanly via `native/build.sh` across `studio1`, `studio2`, `mini-2`, and `mini-3` and pass all existing + newly added unit tests before advancing.
4. **Live Asset Awareness:** Background downloader (`benchmarks/model_catalog.py`) has already completed `muse-glimmer-30b` (MLX), `inkling2-mini` (MLX+GGUF), `inkling2-mini-base` (MLX+GGUF), `minicpm5-15b-a25b` (MLX+GGUF), and `pack-of-pups` (GGUF) in `~/.cache/huggingface/competitor_bench_models`, with Wave 2 (`flint`, `nemotron-lightning-30b`, `qwen4-35b-a3b`, `nemotron-cascade-30b`, `nemochonk-95b-a7b`) actively completing. Harvest them immediately once Phase 3 lands.

---

## 1. Target End-State Architecture (`v5.0` Unified Stack)

```mermaid
flowchart TB
    subgraph Frontends["1. Unified Ingress & Cognitive Primitives"]
        CLI["silicon-llm CLI & H2H Adapters"]
        HTTP["OpenAI + /v1/silicon/parallel_solve HTTP Server"]
        MCP["Xcode / Agentic MCP Server (kv_fork & Cartridge APIs)"]
        Swift["Swift 6 SiliconLLMKit + AppIntents"]
    end

    subgraph Compiler["2. Trace-Once Symbolic Graph Compiler (0 UNSUPPORTED_ARCH)"]
        Loaders["Zero-Copy mmap Safetensors + Native GGUF Loader (Q4_K, IQ1_M, MXFP8, PTQ1_0 Ternary)"]
        Tracer["Symbolic MLX-LM (137+ Archs) & GGUF Subgraph Matcher"]
        IR["SiliconGraphIR (14 Canonical Metal 4 Primitives + Compiled Fallback Bridge)"]
    end

    subgraph Scheduler["3. Native C++20 Paged-Radix Continuous Scheduler"]
        Radix["Zero-Copy Paged RadixPrefixCache (BF16 & 3.765x PolarQuant 16-Tok Pages)"]
        Fork["Iso-Latency CoW kv_fork(16) + Grammar Jump-Ahead Automaton"]
        Cartridge["Persistent NVMe mmap PolarQuant Cartridges + StateCell128 Fact Bank"]
    end

    subgraph Organs["4. Four-Organ Heterogeneous M5 Execution Engine"]
        CPU["ARMv9 P-Cores + L1d/SLC: Radix Suffix TreeDrafter (<2 us) + FusionML Long-Prefill Split"]
        ANE["16-Core ANE (<28 MB Orion IOSurface): Mirror-SD EAGLE-3 + Online Self-Distilled Drafter + Eco <45 mJ/t Mode"]
        NAX["40c/20c Metal 4 GPU (1-ICB): Split-KV FlashDecode + Fused QKV/GateUp + 105 TOPS W4A8 INT8 NAX + Bit-Plane Self-Spec"]
        NVMe["MTLIOCommandQueue + SpecMD 3-Layer Router Lookahead (>500 GB Out-of-Core MoE Streaming)"]
    end

    subgraph Mesh["5. Fluid N-Node Thunderbolt 5 RDMA Fabric (352 GiB / 1,626 GB/s)"]
        AutoMesh["<2s Bonjour + ibv_query_port Cable Graph Auto-Solver"]
        AsymTP["Bandwidth-Matched 2:2:1:1 Asym-TP/EP + One-Sided RDMA_WRITE MoE Dispatch (<8 us)"]
        GlobalKV["Cluster-Wide RDMA-Paged PolarQuant KV Directory (~15 ms 4K Pull)"]
    end

    Frontends --> Compiler --> Scheduler --> Organs <--> Mesh
```

---

## 2. Six Dependency-Ordered Implementation Phases

### Phase 1: Unify the Native Metal 4 Core & Sweep Tactical Gaps (`1N` & `C=32`)
**Goal:** Eliminate the split between `native/metal4_v4_runtime.mm`, `native/silicon_engine.cpp`, and `continuous_batcher.py` so `SiliconLLM` takes undisputed **#1** on sub-1B (`uzu`), `8B L=1` (`MetalRT`), `@2K–128K` decode scaling, and `30B MoE C=32` (`vllm-mlx`).

#### 1.1 Zero-Copy `mmap` + `MTLResidencySet` + Fused `QKV`/`GateUp` + `Split-KV` FlashDecoding
- **Files to Edit:** `native/metal4_v4_runtime.mm`, `metal4_v4_runtime.py`, `native/silicon_engine.cpp`.
- **Exact Changes:**
  1. **Eliminate `2×` RSS Bloat in `libmetal4_v4.dylib`:** Replace `alloc_copy` in `metal4_v4_model_set_globals` / `metal4_v4_model_set_layer` with page-aligned (`16,384 B`) `.safetensors` `mmap` views wrapped via `[device newBufferWithBytesNoCopy:ptr length:aligned_len options:MTLResourceStorageModeShared deallocator:nil]` registered into a persistent Metal 4 `MTLResidencySet` (`[queue addResidencySet:resSet]`). Drops 7B RSS from `8,382 MiB` → `~4,340 MiB`.
  2. **Eliminate `@2K` Decode Collapse (`m4_flash_decode_split_kv`):** Replace single-TG-per-head `pso_gqa_decode` (which launches only `n_heads` TGs and scans `0..pos` serially) with a **2-stage `Split-KV` FlashDecoding** shader:
     - Choose `kv_splits = clamp(next_pow2(ceil(160.0 / n_heads)), 1, 32)` when `seq_len >= 256` so M5 Max's 40 GPU cores always receive `>= 160` active threadgroups even on `n_kv_heads = 2..8` models (`Qwen3-0.6B`, `Qwen2.5-7B`, `Llama-3.1-8B`).
     - Stage 1 computes strided `(max_i, sum_i, O_i)` in FP32 registers (`float4` / `half4` vectorized KV loads, optional `PolarQuant` inline decode); Stage 2 fuses log-sum-exp reduction directly into `o_proj` input or a `<3 µs` combine dispatch.
  3. **Add Per-Head `QK-RMSNorm` & Generalized RoPE (`Qwen3`, `Gemma-4`, `Llama-3.1`):** Fuse optional per-head `q_norm` / `k_norm` directly inside `encode_rope_qk` so `Qwen3-0.6B..32B` run natively in the 1-CB `libmetal4_v4` path.
  4. **Surpass `MetalRT` (`100.0 tok/s`) on `Llama-3.1-8B` Pure `L=1`:**
     - Add `m4_rmsnorm_qmv4_qkv_fused` (computes `RMSNorm` inverse-RMS once into `threadgroup float`, then dispatches `Q`, `K`, and `V` output rows in one grid without writing/re-reading `buf_norm` 3×) and `m4_rmsnorm_gate_up_silu_qmv4` (fuses post-attn `RMSNorm` + `gate` + `up` + `SiLU`). Cuts per-layer dispatches from `10` → `5` (`160` fewer barriers/token on 32L 8B).

#### 1.2 Native C++20 Paged-Radix Continuous Batcher + `105 TOPS` `W4A8 INT8 NAX`
- **Files to Create / Edit:** `native/paged_radix_kv.h`, `native/silicon_engine.cpp`, `continuous_batcher.py`, `server.py`, `basert_metal4_moe.py`.
- **Exact Changes:**
  1. **Zero-Copy Paged KV Pool (`page_size = 16` tokens):** Replace `BatchKVCache`'s left-padded `mx.concatenate` reallocations with a pre-allocated slab pool `[num_pages, n_kv_heads, 16, head_dim]` (supporting both `FP16/BF16` and `3.765×` `PolarQuant` slabs) indexed by `block_table[B, max_pages_per_seq]` and `seq_lens[B]`. `RadixPrefixCache` nodes simply pin `page_id` arrays with atomic `ref_count` (`O(1)` admission, `0` tensor copies, `0` left-pad wasted FLOPs!).
  2. **Route `ContinuousBatchScheduler` Through C++20 Fused MoE & Dense Kernels:** Bind `ContinuousBatchScheduler._step_batch` directly to `libsilicon_engine.dylib`'s `cpp_moe_router_topk` + `cpp_moe_counting_sort` + `BaseRTSwitchGLU` + `cpp_moe_down_combine_qmv4` and chunked prefill (`chunk_size = 512` interleaved with active decode slots so new arrivals never spike active decode ITL).
  3. **Wire M5's `105 TOPS` `INT8 × INT8 → INT32` `NAX` Kernel Into `M ≥ 32` Prefill & `C=32` Batching:**
     - In `m4_w4a8_int8_nax_qmm` (MSL 4.0 `mpp::tensor_ops::matmul2d` with `int8_t` operands and `int32_t` cooperative accumulator, proven at `104.97 TOPS` on M5 Max / `56.92 TOPS` on M5 Pro in `results/m5_nax_precision_report.json`):
       - Epilogue of `RMSNorm` (optionally after `simd_shuffle_xor` `FWHT-64` rotation) emits per-64-group `int8` activations `x_q` + `half` scale `s_x` and `half` group sum `sum_x`.
       - Kernel unpacks 4-bit weights `u4 ∈ [0..15]` to signed `int8` (`int8(u4) - 8`) in threadgroup SRAM, runs `105 TOPS` `INT8` `matmul2d`, and rescales each `K=64` group tile:
         `acc_f32 += (acc_i32 * s_x * s_w) + (b_w + 8 * s_w) * sum_x`.
       - Validate `cos >= 0.9998` and greedy parity on `pp512`/`pp2048` and `C=32`.

- **Phase 1 Acceptance Gates:**
  - `Llama-3.1-8B-4bit` (`1N M5 Max`, pure `L=1`): **`>= 102.5 tok/s`** (beats `MetalRT` `100.0`), `pp2048 >= 3,800 tok/s`, RSS `<= 4.8 GiB`.
  - `Qwen3-0.6B-4bit` (`1N M5 Max`): `tg128 @2K >= 455 tok/s` & `pp2048 >= 41,000 tok/s` (beats `uzu` `444.0` / `40,570`).
  - `Qwen2.5-7B-4bit` (`libmetal4_v4`): `tg128 @2K` climbs from `17.6` → **`>= 95 tok/s`**, RSS drops from `8.38` → **`<= 4.5 GiB`**.
  - `Qwen3-30B-A3B-4bit` `C=32` Shared-Prefix RAG: climbs from `319.8` → **`>= 520 tok/s`** (`TTFT <= 250 ms`, decisively beating `vllm-mlx`'s `385.2 tok/s`).

---

### Phase 2: Universal Zero-Aux Self-Speculation & 4-Organ Heterogeneous Symbiosis
**Goal:** Break the `1 op/byte` physical DRAM ceiling on **100% of stock Hugging Face checkpoints** with **zero required external draft models, zero extra weight RAM, and 100% bit-exact lossless output**, while capturing the `<49 mJ/tok` ultra-low-power ANE crown from `ANEMLL`.

#### 2.1 Zero-Extra-RAM Bit-Plane (`2+2` Bit) & `Top-2` MoE Lossless Self-Speculation
- **Files to Create / Edit:** `native/bitplane_self_spec.mm`, `native/silicon_engine.cpp`, `native/uma_engram.cpp`.
- **Exact Mechanism:**
  1. **Load-Time Lossless Bit-Plane Swizzle (`0` extra bytes):** Split every 4-bit weight matrix `W4` (`uint32` holding 8 nibbles) in-place into two contiguous half-sized buffers: `W_msb` (`2 bits/weight`: `(w >> 2) & 0x3`) and `W_lsb` (`2 bits/weight`: `w & 0x3`), sharing `(scales, biases)`. Note that `W4 = 4 * W_msb + W_lsb`, with unbiased MSB expectation `4 * W_msb + 1.5` during fast drafting:
     - **Fast Draft Kernel (`m4_qmv2_msb`):** Reads **only `W_msb` (`50%` DRAM bytes!)** using `(4 * msb + 1.5f) * s_w + b_w`.
     - **Exact Verify Kernel (`m4_nax_qmm4_bitplane`, `M = 8..32`):** Reads both `W_msb` and `W_lsb`, reconstructs `(msb << 2) | lsb` losslessly in registers, and verifies the speculative tree via bitmask `cpp_tree_causal_sdpa` (`100%` bit-exact greedy match to stock 4-bit!).
  2. **MoE `Top-2 × MSB` Self-Draft (`12.5%` Active Bytes/Step):** For any `Top-k` (`k >= 6`) MoE (`Qwen3-30B-A3B`, `235B`, `MiniCPM5`, `Qwen4-35B`, `DeepSeek-V4.1`), draft `K=5..8` tokens routing only the **top-2 renormalized experts on `W_msb`** (`(2/8) * (1/2) = 12.5%` bytes/token!), then verify all `K+1` candidates in one parallel `Top-k` full-4-bit `NAX` pass.
  3. **Radix-Global Suffix & Grammar Tree Drafter (`Tier 0`, `<2 µs` CPU P-core):** Upgrade `SessionTreeDrafter` in `native/uma_engram.cpp` so `UmaEngramTable` indexes **all active pages in `RadixPrefixCache`** (shared RAG docs, codebase files, multi-turn history) concurrently on P-cores while the GPU runs. When `best_match_len >= 3`, draft an `M=12..16` suffix tree in `1.5 µs` (`0` GPU draft cost!).

#### 2.2 Online Self-Distilled Ephemeral ANE Micro-Drafters & `Eco / Balanced / Turbo` Gears
- **Files to Create / Edit:** `native/ane_bridge.mm`, `online_ane_distiller.py`, `mirror_eagle3_ane.py`, `power_gear_router.py`.
- **Exact Mechanism:**
  1. **Zero-Copy `IOSurface` ANE Pipeline:** Upgrade `copy_in`/`copy_out` in `native/ane_bridge.mm` to bind `IOSurface`-backed `MLMultiArray` shared directly with `MTLBuffer` (`[device newBufferWithIOSurface:]`) so mid-layer GPU `Mirror-SD` hidden states (`Layer L/2`) hand off to the 16-core ANE with **`0` `memcpy`**.
  2. **Automatic Ephemeral ANE Micro-Drafter (`<24 MB` Orion SRAM):** When loading any model that lacks a pre-trained Hugging Face `EAGLE-3` repo, check `~/.cache/silicon_llm/ane_drafters/<arch_sha256>.mlmodelc`. If absent, asynchronously record `(h_{L/2}, h_L, top32_logits)` ring buffers during normal serving (or a 15-second `--warmup-distill` pass) and distill a bias-free `1×1`-conv bottleneck EAGLE head (`D -> 768 -> D` + tied top-4096 frequent-vocab head, strictly `<= 24 MB` FP16 so it stays inside the `32 MB` ANE SRAM cliff!), compile via `MLModel.compileModel`, and hot-attach to `Mirror-SD` live.
  3. **`Eco` ANE Gear (`<45 mJ/tok` Edge Mode) + `FusionML` Long-Prefill Split:**
     - Add `--power-gear eco|balanced|turbo` (auto-selectable): in `eco` mode on `<= 3B` models, execute chunked `<28 MB` Core ML ANE pipeline stages with `0` Metal dispatches (`<= 3.8 W` package, beating `ANEMLL`'s `49.4 mJ/tok` on `Llama-3.2-1B`); in `turbo` mode, run concurrent `16-core ANE Mirror-SD + 40-core Metal 4 NAX` + `FusionML` ARMv9 AMX/SME prefill co-execution for `L >= 2048`.

- **Phase 2 Acceptance Gates:**
  - `100%` exact greedy token parity (`SHA-256` identical to `L=1` stock 4-bit) verified across `Llama-3.1-8B`, `Qwen2.5-7B`, `Qwen3-30B-A3B`, and `Llama-3.3-70B`.
  - `Qwen3-30B-A3B-4bit` (`1N M5 Max`, `B=1` lossless self-spec): **`>= 260 tok/s`** (`2.0×–2.5×` over `llama.cpp` / `mlx-lm`).
  - `Llama-3.1-8B-4bit` (`1N M5 Max`, `B=1` lossless self-spec): **`>= 175 tok/s`** (`+75%` over `MetalRT`'s `100.0 tok/s`).
  - `Llama-3.2-1B` (`Eco` ANE gear): **`<= 46 mJ/tok`** (surpassing `ANEMLL` `49.4 mJ/tok`).

---

### Phase 3: Trace-Once → Metal 4 `ICB` Graph Compiler & 2027 Post-AR Zoo
**Goal:** Eliminate **all 66 `UNSUPPORTED_ARCH` skips** in `docs/HEAD_TO_HEAD_BENCHMARKS.md`, run all 137+ `mlx-lm` architectures and bleeding-edge GGUFs at native C++20/Metal 4 speed, and turn Diffusion, Looped, Ternary, and Hybrid Mamba-MoE models into `SiliconLLM`'s biggest wins.

#### 3.1 Declarative `SiliconGraphIR` + `mlx-lm` / GGUF Lowering Compiler
- **Files to Create / Edit:** `compiler/graph_ir.py`, `compiler/mlx_tracer.py`, `native/gguf_loader.cpp`, `native/icb_graph_runner.mm`, `benchmarks/engine_adapters.py`.
- **Exact Changes:**
  1. **Unified Zero-Copy Safetensors + GGUF Loader (`native/gguf_loader.cpp`):** Directly `mmap` GGUF v3 files (`Q4_K_M`, `Q8_0`, `IQ4_XS`, `UD-IQ1_M`, `MXFP8`, **plus Prism custom `ggml_type = 146` `PTQ1_0` / `PQ2_0` Hadamard 1.58-bit/2-bit**) into Metal 4 buffers—allowing `SiliconLLM` to ingest GGUF-only releases (`ZAYA1.5-8B-Diffusion`, `Pack-of-Pups`, `SmolSwarm-9B`, `Nanbeige4.3-3B`, `Ternary-Bonsai-PTQ1_0`) without external conversion!
  2. **Symbolic Block-Graph Lowering (`137+` Architectures → `14` Metal 4 Primitives):**
     - Instantiate any model via `mlx_lm` (using latest `mlx-lm >= 0.32.3` model definitions) or GGUF tensor map, trace 1 dry-run layer stack, and fuse matched motifs into `icb_graph_runner.mm` ops:
       - `OP_EMBED` (standard, tied, scaled `sqrt(D)` Gemma, Per-Layer Embedding `PLE`)
       - `OP_NORM_PROJ` (`RMSNorm` / `(1+w)` Gemma RMSNorm / `LayerNorm` + optional `FWHT` + `Q4/Q8/Ternary/W4A8_NAX` projection)
       - `OP_ROPE_QKNORM` (Standard, Llama-3, Yarn, Proportional, Partial-Rotary + per-head/full `QK-Norm`)
       - `OP_ATTN_PAGED` (`Split-KV` GQA/MQA, Sliding-Window / Interleaved Local-Global `Gemma-4`, Attention Softcapping, `MLA` Latent Absorption `DeepSeek-V4/V4.1`)
       - `OP_SSM_DELTANET` (Fused Metal 4 `Mamba-2` SSD / `GatedDeltaNet` chunked scan + `O(1)` recurrent state slot in Paged-Radix scheduler)
       - `OP_MOE_SWITCH` (`Softmax` or `Sigmoid+Bias` DeepSeek routing + `CountingSort` + `BaseRTSwitchGLU` + Shared Expert fusion)
       - `OP_LOOP_CORE` (SLC-pinned `R`-iteration recurrent block with `AdaRMSNorm` / `loopres` LoRA residuals)
       - `OP_DIFFUSION_STEP` (Bidirectional / block-causal `M=32..128` parallel denoiser + confidence unmasking)
     - **Zero-Failure Contract:** Any unrecognized custom leaf module wraps into a compiled C++ `mx::compile` opaque subgraph node inside `icb_graph_runner.mm`, guaranteeing **`0` `UNSUPPORTED_ARCH` errors** on Day-0 Hugging Face releases.

#### 3.2 First-Class Post-Autoregressive Accelerators
- **Discrete Diffusion + Apple `DStreamer` (`ZAYA1.5-8B-Diffusion`, `arXiv:2612.04814`):** Run block-diffusion steps (`B_blk = 32..64` tokens simultaneously) on **`105 TOPS` `W4A8 INT8 NAX`**, caching converged prefix KV blocks and streaming high-confidence tokens early (`target >= 280 tok/s` vs `llama.cpp` `113.6 tok/s`).
- **SLC-Pinned Looped LMs + `LoopFill` (`Inkling-2-Mini`, `Inkling-2-Mini-Base`, `sabi-noema-1.5` `loopres`, `Flint`):** Wire `loopres.{A_q, B_q}` residuals natively; pin looped weight tiles `<= 28 MB` in M5 SLC; use iteration `r=1` hidden states to draft `K=4` future tokens (`LoopFill`, `arXiv:2611.19649`) pipelined against `r=R` full-depth verification on `NAX`, plus Continuous Depth Batching for multi-user serving.
- **Native `PTQ1_0` / Hadamard Ternary Kernel (`Ternary-Bonsai-2.5-27B`):** Pair register `simd_shuffle_xor` `FWHT` with a 2-bit ternary `{-1, 0, +1}` bitmap dot-product shader (`popcount` / `simd_sum` zero-multiply GEMV + `INT8 NAX` prefill) targeting **`>= 70 tok/s`** on `27B` (`~2×` `mlx-lm`'s `37.1 tok/s`).

- **Phase 3 Acceptance Gates:**
  - **`0` `UNSUPPORTED_ARCH` failures** across all ready models in the 30-model catalog (`Phi-4`, `Gemma-4-31B`, `CellGemma-E4B`, `MiniCPM5-15B-A2.5B`, `Bienenelfe-Mini`, `ZAYA1.5-8B-Diffusion`, `sabi-noema-1.5`, `Ternary-Bonsai-27B`, `Muse-Glimmer-30B`, `Inkling-2-Mini`, `Inkling-2-Mini-Base`, `Nemotron-3.5`, `Qwen4-35B`, `Flint`, `NemoChonk-95B`).
  - Beat the current best competitor throughput on **at least 90% of the 30-model catalog**, including `>= 2×` leads on `ZAYA1.5-8B-Diffusion`, `Ternary-Bonsai-27B`, and `sabi-noema-1.5` / `Inkling-2-Mini`.

---

### Phase 4: Fluid 4-Node (`352 GiB`) Asymmetric RDMA Fabric & Out-of-Core `>500 GB` Streaming
**Goal:** Turn the 4-Mac Thunderbolt 5 mesh (`studio1`, `studio2`, `mini-2`, `mini-3` = `352 GiB` UMA, `120` GPU cores, `64` ANE cores, `1,626 GB/s` aggregate DRAM BW) into **one single asymmetric virtual chip** that self-discovers in `<2s`, destroys `exo` and `JACCL` on 3N/4N, and streams `500–650 GB` models (`DeepSeek-V4.1-FP8`, `Inkling-2-Small-MXFP8`) smoothly from NVMe.

#### 4.1 Generalize `libsilicon_rdma.dylib` to $N$-Node Mesh + `<2s` Auto-Discovery + `2:2:1:1` `Asym-TP/EP`
- **Files to Create / Edit:** `native/silicon_rdma.h`, `native/silicon_rdma.cpp`, `cluster_mesh.py`, `tp_sharding.py`, `benchmarks/multinode_head_to_head.py`.
- **Exact Changes:**
  1. **Zero-Config Bonjour + `ibv_query_port` Topology Solver (`silicon-llm cluster up`):** Broadcast node capabilities (`UMA GiB`, measured DRAM `GB/s`, GPU/ANE cores, active `rdma_en*` GIDs/LIDs) via mDNS (`_siliconllm._tcp`), establish QPs across all active TB5 cables in **`<2.0s`**, and auto-compute the minimum-latency spanning/ring/rail collective schedule.
  2. **Bandwidth-Proportional `Asym-TP=4` (`2 : 2 : 1 : 1` / `3 : 3 : 1 : 1` Sharding):**
     - Replace `PP=4` (`3.6 tok/s`) on `Config 6` (`4n_mega_352g`): shard KV heads (`3 / 3 / 1 / 1` for 8-KV-head `Llama-3.3-70B` & `Qwen3-235B`, or `2 : 2 : 1 : 1` for 12/16/32-head models), FFN intermediate dims, and MoE experts (`42 / 42 / 22 / 22` of 128 experts, or `48 / 48 / 16 / 16` when UMA-constrained above `192 GiB`) across `studio1`, `studio2`, `mini-2`, `mini-3`.
     - Execute hierarchical lock-free 2-step RDMA `all_sum` (`mini-2 <-> mini-3` over `2× TB5` concurrently with `studio1 <-> studio2`, then cross-tier reduce in `~22 µs`) so **all `1,626 GB/s` of DRAM bandwidth fire in parallel on every token**!
  3. **One-Sided `IBV_WR_RDMA_WRITE` MoE Expert Dispatch + Cluster-Wide RDMA `PolarQuant` KV Pool:**
     - Add `silicon_rdma_put_async(group, peer_rank, local_off, remote_off, bytes)` using pre-registered `ibv_reg_mr` GPU/UMA ring buffers: enables `<8 µs` direct token dispatch for `EP=4` MoEs and allows any node's `ContinuousBatchScheduler` to pull a cached `PolarQuant` KV prefix from any peer Mac's RAM (`~15 ms` for `4K` tokens, `0` prefill!).

#### 4.2 Predictive 3-Tier `SLC ↔ UMA ↔ Gen5 NVMe` Out-of-Core MoE Streamer (`>500 GB` Models)
- **Files to Create / Edit:** `native/nvme_expert_streamer.mm`, `specmd_prefetcher.py`.
- **Exact Mechanism:**
  - When a checkpoint exceeds cluster UMA (`DeepSeek-V4.1-Flash` full `510.3 GB`, `Inkling-2-Small-MXFP8` `622.8 GB`, `Inkling-2-Small-oQ4e` `341.5 GB`):
    1. Partition static expert files across the 4 Macs' internal NVMe SSDs (`~12–14 GB/s` per Mac = **`~50+ GB/s` aggregate NVMe read BW**).
    2. Wire attention, routers, shared experts, and an LFU-pinned hot-expert cache filling `82%` of the `352 GiB` cluster UMA (`~288 GiB` resident -> `85–93%` expert cache hit rate!).
    3. Run **Apple `SpecMD` (`arXiv:2602.03921`) 3-layer-ahead router lookahead** (projecting layer `l` residual onto layer `l+3` router gates on ANE/GPU) and issue hardware async DMA via Metal `MTLIOCommandQueue` (`[ioCmdBuffer loadBuffer:slot offset:0 size:bytes sourceHandle:fh sourceHandleOffset:off]`) so cold tail experts land in double-buffered `MTLBuffer` staging slots *before* layer `l+3` executes!

- **Phase 4 Acceptance Gates:**
  - `Config 6 (4N 352 GiB)` `Llama-3.3-70B-4bit`: jumps from `3.6 tok/s` (`PP=4`) → **`>= 30 tok/s` pure `L=1`** (`4.1×` faster than `exo`'s `7.3 tok/s`) and **`>= 130 tok/s` w/ `EAGLE-3` / Self-Spec**.
  - Live `4N 352 GiB` PASS runs on `DeepSeek-V4.1-Flash` (`250.4 GB` `UD-IQ1_M` in-UMA **and** `510.3 GB` `FP8` via `MTLIOCommandQueue` NVMe streaming), `Hydra-1-Flash` (`182 GB`), and `Inkling-2-Small` (`178.6 GB` / `341.5 GB` / `622.8 GB` out-of-core) with `0` macOS swap thrashing.

---

### Phase 5: Cognitive & Test-Time Compute Primitives (*Changing the Benchmark Game*)
**Goal:** Move the finish line from raw `tok/s` to **Verified Solutions / Second** and **Zero-Prefill Persistent Memory**—capabilities no competing engine possesses.

1. **Iso-Latency Copy-on-Write `kv_fork(K)` & `/v1/silicon/parallel_solve` (`M=16` Free NAX Shelf):**
   - Expose `engine.kv_fork(parent_seq_id, k=16)` in C++20 Paged-Radix KV (`O(1)` page-table clone, `0` bytes copied) and execute all 16 divergent rollouts using a **shared-prefix + batched-suffix `M=16` `NAX` tile** (reading model weights from DRAM **once** per step across all 16 branches!).
   - Attach inline pluggable verifiers (`json_schema`, `python_ast_pytest`, `sql_sqlite_explain`, `majority_consensus`, or ANE reward scorer) that prune failing trajectories mid-generation and stream the highest-scoring verified answer via OpenAI `n=16` / `/v1/silicon/parallel_solve` and `mcp_server.py` (`parallel_reason`).
2. **Zero-Entropy Speculative Grammar Jump-Ahead (`native/grammar_spec.cpp`):**
   - Compile JSON Schema / EBNF constraints into token-level DFA masks; whenever the DFA has a deterministic multi-token forced path (keys, punctuation, closing tags, boilerplate keywords), append those `4–24` forced tokens directly onto the speculative verify tree (`0` draft compute, instant `NAX` batch verification!).
3. **Persistent `mmap` `PolarQuant` KV Cartridges + Idle-ANE `StateCell128` Fact Bank (`memory/cartridge_store.py`):**
   - Serialize any `RadixPrefixCache` subtree (`PolarQuant` `3.765×` pages + `EpiCache` episodic summaries + `native/state_cell.h` `StateCell128` O(1) symbol hashes) to `~/.cache/silicon_llm/cartridges/<repo_or_doc>.skv`. Reloading a `128K`-token codebase cartridge via `mmap` takes **`<5 ms` (`0.0 ms` GPU prefill TTFT)** across restarts, while an optional background ANE watcher incrementally updates changed file pages at `<4 W`.

- **Phase 5 Acceptance Gates:**
  - `kv_fork(16)` on `Qwen2.5-7B` / `Llama-3.1-8B` achieves **`>= 1,100 effective tok/s`** (`>= 70%` of single-stream `L=1` step rate across 16 parallel branches simultaneously) and solves structured coding/SQL/JSON benchmarks at `70B+` pass@1 accuracy in `<1.5s`.
  - `32K`-token `PolarQuant` cartridge reload TTFT: **`<= 15 ms`** (vs `8,000+ ms` cold prefill on competitors) with `100%` exact greedy continuation parity.

---

### Phase 6: Master Head-to-Head Re-Sweep, Dashboard Update & Release `v5.0.0`
1. Re-run `benchmarks/head_to_head_suite.py` and `benchmarks/multinode_head_to_head.py` across all **35 catalog entries** (5 flagships + 30 user/frontier models) and all **6+ hardware topologies** (`1N Max`, `1N Pro`, `2N Pro 2×TB5`, `2N Max 1×TB5 & 3×TB5`, `3N Disagg Triangle`, `4N 352 GiB Asym-TP & Disagg`).
2. Add **Section 9 (`Iso-Latency M=16 Verified Reasoning & Persistent Cartridge TTFT`)** and **Section 10 (`Out-of-Core >500 GB Frontier MoE Streaming`)** to `docs/HEAD_TO_HEAD_BENCHMARKS.md`.
3. Regenerate `docs/data.json` via `docs/build_pages_data.py`, verify the interactive Apple-HIG GitHub Pages dashboard, run full `pytest` suite (`250+` tests passing), and tag `v5.0.0`.

---

## 3. Recommended Parallel Execution Topology (For `/swarm` or Subagent Delegation in Session `a7ce03ff`)

| Worker Track | Owned Files | Immediate Deliverable |
|---|---|---|
| **Track A — Metal 4 Core & Self-Spec** | `native/metal4_v4_runtime.mm`, `native/bitplane_self_spec.mm`, `native/uma_engram.cpp` | `mmap` zero-copy, `Split-KV` FlashDecode, fused `QKV`/`GateUp`, `W4A8 INT8 NAX`, `2+2` Bit-Plane & `Top-2` MoE lossless self-spec |
| **Track B — Paged-Radix Server & Cognitive APIs** | `native/paged_radix_kv.h`, `continuous_batcher.py`, `server.py`, `native/grammar_spec.cpp`, `memory/cartridge_store.py` | C++20 Paged-Radix `C=32` MoE/Dense batcher, `kv_fork(16)` `/v1/silicon/parallel_solve`, grammar jump-ahead, `<5 ms` `PolarQuant` cartridges |
| **Track C — Trace-Once `ICB` Compiler & ANE Gears** | `compiler/mlx_tracer.py`, `native/gguf_loader.cpp`, `native/icb_graph_runner.mm`, `native/ane_bridge.mm`, `online_ane_distiller.py` | `137+` `mlx-lm` + GGUF (`PTQ1_0`) lowering, Diffusion (`DStreamer`), SLC-Looped (`LoopFill`), Mamba-2/MLA, `IOSurface` ANE + `<45 mJ/t` `Eco` gear |
| **Track D — 4-Node Asymmetric RDMA & NVMe Streamer** | `native/silicon_rdma.cpp`, `cluster_mesh.py`, `native/nvme_expert_streamer.mm`, `benchmarks/multinode_head_to_head.py` | `<2s` Bonjour+RDMA auto-mesh, `2:2:1:1` `Asym-TP=4` (`1,626 GB/s`), one-sided `RDMA_WRITE` MoE + global KV pool, `MTLIOCommandQueue` `>500 GB` streaming |
