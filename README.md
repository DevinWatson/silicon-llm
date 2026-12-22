# `SiliconLLM` — Local Open-Weight LLM Runtime & Hybrid Enterprise Reference Stack for Apple Silicon

> **Live Interactive Benchmarks:** **[Apple-HIG Performance Dashboard (GitHub Pages)](https://devinwatson.github.io/silicon-llm/)** · **[Head-to-Head vs. 10 Competitors](docs/HEAD_TO_HEAD_BENCHMARKS.md)** · **[MacBook Neo (A18 Pro, 8 GiB)](MACBOOK_NEO_RESULTS.md)** · **[v5.0 Master Plan](docs/V5_MASTER_PLAN.md)** · **[Release `v5.3.0`](https://github.com/DevinWatson/silicon-llm/releases/tag/v5.3.0)** · **`280+` Automated Tests Passing**
>
> **Architecture Split (`v5.0.0` "Project Unified Organism"):**
> - **12 Native C++20 / ObjC++ / Metal 4 / RDMA / Core ML Dylibs (`native/*.dylib`, `-mcpu=apple-m5`):** Framework-free Zero-MLX Metal 4 `1-CB` runtime (`libmetal4_v4.dylib`: **`646.0 tok/s`** `Qwen3-0.6B`, **`504.3 tok/s`** `Llama-3.2-1B`, **`105.8 tok/s`** `Qwen2.5-7B`, **`101.1 / 98.9 tok/s`** `Llama-3/3.1-8B`), C++20 fused engine + coalesced paged Radix KV pool (`libsilicon_engine.dylib`: **`1,051.4 tok/s`** `7B` / **`843.9 tok/s`** `8B` / **`457.3 tok/s`** `30B MoE` `C=32` RAG), Zero-Copy Core ML **Eco ANE** C++20 loop (`libane_eagle.dylib`: **`88.6 tok/s @ 3.5 W`**, **`39.4 mJ/tok`**, `0` Metal GPU dispatches), **Zero-RAM Bit-Plane Self-Speculation** (`libbitplane_spec.dylib`: **`130.2 tok/s`** `Llama-3.1-8B`, **`111.8 tok/s`** `7B`), Universal **Metal ICB Graph Runner & Post-AR GGUF Loader** (`libicb_graph_runner.dylib`, `libgguf_loader.dylib`), **4-Node Hardware TB5 RDMA `SiliconMeshGroup`** (`libsilicon_rdma.dylib`: **`43.7 µs`** 16 KB BF16 all-sum), **Metal `MTLIOCommandQueue` Direct NVMe Streamer** (`libnvme_streamer.dylib`: **`35.49 GB/s`** SSD→GPU), **C++20 `GrammarDFA`** (`libgrammar_spec.dylib`), `libfast_gptq.dylib`, `libuma_engram.dylib`, and `libioreport_telemetry.dylib`.
> - **Python Tooling, Cognitive Serving & Evaluation Layer:** OpenAI-compatible HTTP server (`server.py`, `/v1/silicon/parallel_solve` CoW `kv_fork(M)`), persistent `PolarQuant` `.skv` Cartridges + `StateCell128`, Universal 2027 Bound IR Compiler (`28/28` local models compiled to IR, genuine bound MLX execution, AST-guarded zero proxy relabeling), `--power-gear eco|balanced|turbo|auto`, `silicon-llm cluster discover|up`, reproducible 1N–4N competitor harnesses, and JSON-RPC 2.0 `stdio` MCP (`mcp_server.py`).
> - **Native Swift 6 Integration (`integrations/swift/SiliconLLMKit`):** `FoundationModels` + `PrivateCloudCompute` + `AppIntents` hybrid router, PII/PHI redaction kit, and executive TCO/sizing tools.
>
> **Reference Hardware:** **Entry-Tier Fanless MacBook Neo (`$599`, `Mac17,5`, Apple A18 Pro: `6-core` CPU, `5-core` Metal 4 GPU `applegpu_g17p`, `16-core` ANE, `8 GiB` UMA)**, Apple M5 Max (`128 GiB` UMA, `40-core` GPU, `16-core` ANE), Dual-Node `2x` Mac Studio M5 Max (`256 GiB` UMA, `3x 80 Gbps = 240 Gbps` TB5 RDMA), Dual-Node `2x` Mac mini M5 Pro (`96 GiB` UMA, `2x 20-core` GPU, `2x 80 Gbps = 160 Gbps` TB5 RDMA), Heterogeneous 3-Node TB5 Triangle (`224 GiB`), & **4-Node M5 Mega-Cluster (`352 GiB` Combined UMA, `120` GPU / `64` ANE cores, `5x 80 Gbps` TB5 RDMA Mesh running live `Asym-TP=4` `3:3:1:1` @ `27.1 tok/s`)**. Portable build supports `A18/A19` & `M1–M5` Macs on macOS 15+.

![SiliconLLM Apple Enterprise Sovereign AI Briefing Cockpit](docs/assets/sovereign_ai_cockpit.jpg)

---

## Executive Highlights (Empirically Verified on Apple M5 Max & Dual-Node TB5 RDMA Cluster)

- **`1,738 tok/s` (`1B`), `1,314 tok/s` (`1.5B`), `349.4 tok/s` (`7.6B` Dense), & `202.1 tok/s` (`30.5B` 128-Expert MoE) on a Single Mac:** Up to **`11.9x` faster** than `BF16` and **`58%` lower `mJ/token`** (`26.90` $\to$ **`11.15 mJ/token`** via live `libIOReport` hardware energy counters), with **3-bit Hadamard-GPTQ beating stock 4-bit perplexity** across dense and MoE models (`48.38` vs `50.56` on `Qwen2.5-1.5B`; `46.75` vs `48.01` on `OLMoE-1B-7B`).
- **`11,745 tok/s` (`0.5B`), `3,646 tok/s` (`1.5B` @ `B=32x4K`), & `1,427.8 tok/s` (`30.5B` MoE @ `B=64` Fleet):** Continuous multi-user serving with **`74.7%` smaller 32K KV cache** (`3,072 MiB` $\to$ **`777 MiB`** on `Qwen3-30B-A3B` via 3:1 `O(1)` `GatedDeltaNet`).
- **Dual-Node `3x 80 Gbps` (`240 Gbps`) Thunderbolt 5 Lock-Free Adaptive Hardware RDMA (`Silicon3RailRDMA`, `256 GiB` Combined UMA) + Zero-Sync Replicated Neural Draft Speculation:** **`14.83 µs`** C++ wire `4 KB` `all_sum` latency (**`1.63x` faster** than `1x jaccl`, **`2.50x` faster** than stock `3x jaccl`), deferred send-CQE draining, **`27.17 µs`** @ `128 KB`, and **`27.71 GB/s` (`221.7 Gbps`, `99.4%` of 3x wire speed)** @ `256 MB` — verified on **real Hugging Face open-weight frontier checkpoints**:
  - **`Llama-3.3-70B-Instruct-4bit` (`36.98 GiB`, `7.36` PPL) + `mx::async_eval` GPU-Chained Replicated `Llama-3.2-1B-Instruct-4bit` (`K=14`):** **`121.00 tok/s` mean (`152.15 tok/s` HIPAA JSON @ `726 mJ/tok`, `137.70 tok/s` Financial SQL, `107.15 tok/s` Python Algo, `79.26 tok/s` Policy RAG)** with **`4/4` (`100%`)** programmatic enterprise verification (`110.5 W` combined 2-node GPU, **`8.7x–10.96x` faster than 1-node `13.88 tok/s`!**), `24.68 tok/s` pure `L=1` (`92.8%` usable DRAM roofline, `0.0%` RDMA tax), and `378.6 tok/s` (`B=32`).
  - **`Qwen3-235B-A22B-4bit` (`123.17 GiB` real `235.1B` 128-Expert MoE, `OOM` on 1-node, `5.74` PPL) + Custom Metal 4 `moe_down_combine_qmv4` + Replicated `Qwen3-0.6B-4bit`:** **`65.25 tok/s` mean (`70.94 tok/s` Policy RAG, `69.05 tok/s` SQL, `67.43 tok/s` HIPAA JSON @ `1,263 mJ/tok`)** with **`4/4` (`100%`)** enterprise verification, **`54.08 tok/s` pure `L=1` (`-20.5%` lower energy to `1,249.5 mJ/tok` at `65.2 W`)**, `1,305 tok/s` (`2K` prefill), and `201.0 tok/s` (`B=32`).
  - **`Qwen3-30B-A3B-4bit` (`16.0 GiB`, `TP=2`) + Replicated `Qwen3-0.6B-4bit`:** **`210.83 tok/s`** pure `L=1` (`210.4 mJ/tok`), **`243.70 tok/s`** neural-spec prose (`1.21x`), and `4/4` (`100%`) enterprise.
- **Pure M5-Max-Native Post-Transformer Architecture, `v3.1.0` 100% Silicon Utilization Push (`91.8%` `NAX`, `100.3%` `3x TB5` Wire, `81.6%` `256 GiB` UMA, `100%` Async ANE Overlap) ([M5_SILICON_NATIVE_ARCHITECTURE.md](M5_SILICON_NATIVE_ARCHITECTURE.md), [metal4_fused_kernels.py](metal4_fused_kernels.py), [distributed_trainer.py](distributed_trainer.py), [eagle_ane_tree.py](eagle_ane_tree.py), [benchmark_uma_256gb.py](benchmark_uma_256gb.py), [train_silicon_native_bpe.py](train_silicon_native_bpe.py)):**
  - **Custom Metal 4 Fused `NAX` Kernels (`metal4_fused_kernels.py`, `67/67` fwd+bwd parity):** Pushed live 2-node `3x TB5` `TP=2` `SiliconNativeLM-70B` to **`817.0 tok/s` / `111.85 TFLOPS` (`91.8%` of physical cluster `NAX` peak; `96.3%` single-node!)** at `B=128` (`735.5 tok/s` / `100.69 TFLOPS` = `82.6%` `NAX` @ `266.9 mJ/tok` at `B=64`), and boosted 1-node training **`+25–29%`** (`1,059.6 tok/s` / `33.06 TFLOPS` on `Qwen2.5-7B-4bit` LoRA `r=64`, `17,221.2 tok/s` on full-param 2-bit QAT).
  - **Pipelined Async `3x 80 Gbps` TB5 RDMA + Overlapped Multi-Bucket DDP (`native/silicon_rdma.cpp`, `distributed_trainer.py`, `0 ULP` bit-exact):** Pushed bulk `BF16` `all_sum` (`451.3 MiB`) from `17.61` $\to$ **`27.80 GB/s` (`100.3%` of measured wire ceiling)**; lifted full-param `SiliconNativeLM` 2-node DDP to **`28,332.8 tok/s` (`1.917x = 95.9%` scaling, `53.99 TFLOPS`)** while crushing exposed RDMA stalls from **`7.49%` $\to$ `1.18%` (`3.40 ms` — strictly below Apple Silicon's `6–7 ms` GPU DVFS cliff!)**; and ran live 2-node **`Llama-3.3-70B-Instruct-4bit` QLoRA** (`207.1M` trainable, `395 MiB`) at **`155.0 tok/s` / `44.53 TFLOPS`** with **`0.005%` (`0.615 ms`)** exposed RDMA (`98.1%` overlapped).
  - **Async 16-Core ANE Bridge (`S=4` Batched) + C++20 `M=24..48` Speculative Tree Verification (`native/ane_bridge.mm`, `native/silicon_engine.cpp`, `eagle_ane_tree.py`):** Verified **`2.03x` concurrent GPU+ANE overlap (`137.56 TFLOPS` cluster)**, **`9,504 cand/s` (`7B`) / `5,521 cand/s` (`70B`)** `S=4` batched ANE throughput (`3.86–3.99x`), **`0.000 ms/sweep` (`100.0%` hidden)** live async ANE+GPU overlap (`exact_parity = True`), and C++20 `M=24..48` tree verification lifting `B=1` `Llama-3.3-70B-4bit` `NAX` compute to **`49.3%` (`60.03 TFLOPS`)**, beating Linear `K=14` by **`+11.8%`** on `regulated_policy_rag` (`84.48` vs `75.54 tok/s`, up to `15.44 tok/sw`).
  - **Wave 2 (`v3.2.0`) Research Breakthroughs ([mirror_eagle3_ane.py](mirror_eagle3_ane.py), [basert_metal4_moe.py](basert_metal4_moe.py), [silicon_native_v2.py](silicon_native_v2.py), [server.py](server.py)):**
    - **Pre-Trained HF `EAGLE-3` + Apple `Mirror-SD` Layer-40 ANE Overlap + Bitmask Tree FlashAttention:** `nebius/EAGLE3-Llama-3.3-70B-Instruct` lifted open prose **`+70.6%`** (`19.04` $\to$ **`32.48 tok/s`**, `exact_parity = True`) and Enterprise acceptance **`+269%`** (`1.24` $\to$ **`4.58–5.08 tok/sw`**, `82.98 tok/s` HIPAA JSON); Layer-40 `Mirror-SD` + `28.0 MB` (`<32 MB` Orion cliff, 27 fused ops) 16-Core ANE achieved **`99.99%` hidden wait (`0.000065 ms`)**; custom Metal bitmask Tree-Causal SDPA (`cpp_tree_causal_sdpa`) hit **`2.06x`** standalone & `54.06 tok/s` live `Tree M=32` (`exact_parity = True`).
    - **Combined Fused Metal 4 + `3x TB5` Async DDP + `BaseRT` Metal 4 `matmul2d` MoE + `DoubleKV` PolarQuant:** Pushed live 2-node `Qwen2.5-7B-4bit` LoRA DDP to **`2,000.8 tok/s` / `62.41 TFLOPS` (`99.3%` scaling, `0.68 ms` `<6 ms` DVFS-safe)** and full-param `SiliconNativeLM` to **`31,747.3 tok/s` / `60.49 TFLOPS` (`96.8%`)**; Metal 4 `mpp::tensor_ops::matmul2d` fused MoE `gate_up+SiLU` hit **`4.71x`** (`30B M=64`) / **`2.13x`** (`235B M=32`, `cos=1.000000`); single-pass `DoubleKV` PolarQuant achieved **`3.765x` KV compression** (`128K` `70B` KV `40.0` $\to$ `10.6 GiB`, `93%` FP16 speed).
    - **`SiliconNativeLM v2` (`PT D=4/8` + `LoopFill` + Compute-Optimal QAT + `LGlobal` MoE) & `212.04 GiB` (`82.8%`) Real-Weight UMA:** Compute-Optimal QAT cut held-out BPE PPL **`-17.06%`** (`31.05` vs `37.43`); training-free `LoopFill + MTP-4` hit **`739.2 tok/s` (`1,052` peak, `2.06x` vs `L=1`, `100%` exact)**; `LGlobal` boosted consecutive-token expert coactivation **`+20.3%`**; `Parallel Track D=8` cut `70B` RDMA syncs **`16x`** (`160` $\to$ `10`); and live `235B + 70B + 30B-8bit` real weights + `B=16x2K` KV reached **`212.04 GiB` peak (`82.8%` UMA, `0` thrashing)**.
    - **Production `server.py` + `mcp_server.py` + SwiftUI Cockpit (`v3.3.0` Polish):** Wired `--kv-quant polar` (`DoubleKV` `3.765x` PolarQuant KV — verified live **`131K` (`128K`) context on `Llama-3.3-70B-4bit` in `10.62 GiB` KV / `46.97 GiB` total UMA** vs `40.00 GiB` FP16 KV, saving `29.37 GiB`!), `--eagle3-model` (`nvidia/Qwen3-235B-A22B-Eagle3` beat `L=1` on `4/4` Enterprise tasks up to **`62.31 tok/s`**, `+17.7%`, `3.10 tok/sw`), hybrid concatenated `GateUp` `BaseRTSwitchGLU` (`1.066x` `prefill_128`, `1.024x` `batch32_len64` @ `6,527 tok/s`, `1.033x` `L=1` exact on 48L `Qwen3-30B-A3B`), `MiniMeshDVFSKeepalive`, and updated SwiftUI Cockpit.
  - **Wave 3 (`v4.0.0`) Production Serving, Trained `150M` Native Checkpoint & Pure Metal 4 Runtime ([continuous_batcher.py](continuous_batcher.py), [train_native_v2_checkpoint.py](train_native_v2_checkpoint.py), [native/metal4_v4_runtime.mm](native/metal4_v4_runtime.mm), [metal4_v4_runtime.py](metal4_v4_runtime.py)):**
    - **Iteration-Level Continuous Batching + `RadixPrefixCache` + `PolarQuant` KV (`server.py --continuous-batching`):** Compressed Patricia-trie prefix reuse (`--prefix-cache-mb`) + dynamic admission/retirement (`100%` exact greedy parity) boosted `Qwen2.5-7B-Instruct-4bit` (`C=32` shared RAG) to **`861.5 tok/s` aggregate (`10.47x` vs `82.3 tok/s` serialized)**, **`13.94x` lower P50 TTFT (`187.0` vs `2,606 ms`, `97.9%` prefix hit)**, and **`8.41x` lower energy (`64.9` vs `545.6 mJ/tok`)** (`356.3 tok/s` = `4.33x` with `3.765x` PolarQuant KV); boosted `Qwen3-30B-A3B-4bit` (`C=32`) to **`371.1 tok/s` (`3.62x`, `11.06x` lower P50 TTFT, `164.2 mJ/tok`)**.
    - **Real Trained `150M` Real-BPE `SiliconNativeLM v2` Checkpoint (`train_native_v2_checkpoint.py`):** Trained `150.05M` effective (`96.51M` physical, `16,384` Qwen3 BPE, `PT D=4` `6.4x` fewer barriers, **`8.42 MB` packed 2-bit `R=3` SLC-resident core**) across live 2-node `3x TB5` Fused Metal 4 Async DDP (`1,200` steps / `19.66M` tokens in `7.05 min`) at **`46,461.3 tok/s` (`100.6%` scaling, `41.83 TFLOPS`, `2.147 ms` DVFS-safe stall)**; Compute-Optimal 2-bit QAT drove held-out BPE PPL **`21.957` $\to$ `18.442` $\to$ `18.440` baked 2-bit** (`-0.002` delta); HF-ready export cold-reloads in **`19.8 ms`** at **`1,098.67 tok/s`** (`LoopFill + MTP-4`, up to `5.73 tok/sweep` on code).
    - **Framework-Free Pure C++20 / Objective-C++ Metal 4 `MPP matmul2d` Runtime (`native/libmetal4_v4.dylib`, Zero MLX):** Directly drives `MTLDevice` $\to$ **ONE single `MTLCommandBuffer` & `MTLComputeCommandEncoder`** (`MTLLanguageVersion4_0` `mpp::tensor_ops::matmul2d`) for full 16L `Llama-3.2-1B-4bit` (`cos=1.000000`, exact argmax) and 28L `Qwen2.5-7B-4bit` (`cos=0.999999`, exact argmax) prefill; beats stock MLX **`2.04x`** on `128x3584` 4-bit QMM, **`1.67x`** at `512x3584`, **`1.13x`** on `128x8192` fused `gate_up+SiLU`, hitting **`42.53 TFLOPS` (`67.6%` peak)** isolated and **`18,103.6 tok/s`** (1B `L=1024`, lower `mJ/1k` than MLX) / **`2,911.4 tok/s` (`38.60 TFLOPS`)** (7B `L=1024`) end-to-end.
  - **`v4.1.0` Dual-Node `2x` Mac mini M5 Pro (`96 GiB` Combined UMA, `2x 80 Gbps = 160 Gbps` TB5 RDMA) Min/Max Pod ([benchmark_m5_pro_mini_pod.py](benchmark_m5_pro_mini_pod.py), [results/m5_pro_mini_pod_report.json](results/m5_pro_mini_pod_report.json)):**
    - **Auto-Discovered `2x TB5` Lock-Free RDMA (`native/silicon_rdma.cpp`):** Added dynamic `dlopen(librdma.dylib)` `ibv_query_port` active-port discovery for any `1x/2x/3x` TB5 Mac; crushed `4 KB` `all_sum` latency from `44.8 µs` (`2x jaccl`) $\to$ **`15.75 µs`** (`2.84x` faster) while saturating **`18.59 GB/s` (`148.7 Gbps`, `99.9%` of 2-cable TB5 wire, `0 ULP` bit-exact)**.
    - **Real `Llama-3.3-70B-Instruct-4bit` (`37 GiB`) — Unusable on 1 Mini $\to$ Production Enterprise on 2 Minis:** Single `48 GiB` Mini (`37 / 40 GiB` wired) starves at `1.75 tok/s`; `2x` M5 Pro `TP=2` (`18.5 GiB`/mini) hits **`13.78 tok/s` `L=1` (`7.87x`, matching 1x M5 Max Studio at `34.9 W`)**, **`97.55 tok/s` HIPAA JSON peak / `72.62 tok/s` mean (`4/4` `100%` Enterprise, `513.7 mJ/tok` — LOWER energy/token than Dual M5 Max Studios' `726.5 mJ/tok`!)**, **`198.51 tok/s` (`B=32` @ `56.3 W`)**, and **live `129K` (`128K`) PolarQuant KV decode at `2.97 tok/s`** inside `10.46 GiB` cluster KV (`24.3 GiB`/mini total).
    - **Peak Utilization, Training, Continuous Batching & Pure Metal 4 on M5 Pro:** Hit **`95.6%` Cluster `NAX` (`56.75 / 59.93 TF`, `422.8 tok/s` `B=128` @ `243.7 mJ/tok`)**, **`80.1%` of `96 GiB` UMA** (`76.94 GiB` live `70B-4b + 30B-8b + 7B-4b` co-residency), **`64.17 TF` concurrent ANE+GPU (`1.75x` overlap)**, **`98.3%` NativeLM / `96.9%` LoRA 2-node Fused Async DDP scaling** (`15,226` / `932 tok/s` @ `54–59 W`), **`537.75 tok/s` (`11.38x`, `18.86x` lower P50 TTFT, `60.7 mJ/tok`)** `Qwen2.5-7B` Continuous Batching + Radix Cache (`C=32`), and **`1.002x` stock MLX end-to-end** on Zero-MLX Pure Metal 4 `Llama-3.2-1B` `L=512` (`8,428 tok/s`; `1.25x` isolated QMM).
  - **`v4.2.0` M5 `INT8` `NAX` Roofline (`105 TOPS`), Zero-MLX 1-CB Decode (`400.2 tok/s`), `2.43x` Fused `CB-Polar`, `2x` M5 Pro `EAGLE-3`, & 3-Node (`224 GiB`) Disaggregated TB5 Serving ([benchmark_3node_disagg_and_eagle3.py](benchmark_3node_disagg_and_eagle3.py), [native/metal4_v4_runtime.mm](native/metal4_v4_runtime.mm), [basert_metal4_moe.py](basert_metal4_moe.py), [results/disagg_3node_and_m5pro_eagle3_report.json](results/disagg_3node_and_m5pro_eagle3_report.json)):**
    - **Apple M5 (`applegpu_g17s`) MSL 4.0 `matmul2d` `NAX` Precision Roofline (`results/m5_nax_precision_report.json`):** Empirically measured live `INT8 × INT8 → INT32` hitting **`104.97 TOPS`** on M5 Max (**`1.82x` FP16**; `210 TOPS` dual Studio) and **`56.92 TOPS`** on M5 Pro (**`2.00x` FP16**; `114 TOPS` dual Minis), alongside compiler feature-mask probing confirming `INT4B` hardware support while `FP8/FP4/INT2B` remain macOS 27.2 header stubs for future silicon.
    - **Framework-Free Zero-MLX Single-`MTLCommandBuffer` Autoregressive Decode (`native/metal4_v4_runtime.mm`, `results/metal4_v42_decode_report.json`):** Added persistent GPU KV cache, 4-SG online-softmax GQA decode, on-GPU argmax, and vectorized 128-bit `uint4` + 2-row/SG `half4` FMA `m4_qmv4` kernels — executing **all `128` tokens in ONE `MTLCommandBuffer` with zero MLX** at **`400.2 tok/s` (`+39.2%`, `0.965x` stock MLX, `64.8 mJ/tok`)** on `Llama-3.2-1B-4bit` and **`92.9 tok/s` (`+35.6%`, `0.983x` stock MLX, `128/128` BIT-EXACT greedy parity)** on `Qwen2.5-7B-4bit`.
    - **Single-Pass Left-Padded Fused Batched `PolarQuant` Metal SDPA (`basert_metal4_moe.py`, `continuous_batcher.py`, `results/fused_polar_cb_report.json`):** Verified ragged `B=8` left-padded parity (`cos = 1.000000`, `max_err = 0.00006`) and lifted live `C=32` `CB-Polar` serving on `Qwen3-30B-A3B-4bit` **`2.43x`** (`87.7` $\to$ **`212.8 tok/s`**, `225.7 mJ/tok`, `48.0 W`, `696.5 MiB` KV).
    - **Live `EAGLE-3` on `2x` Mac mini M5 Pro (`TP=2`, `2x TB5`) & Heterogeneous 3-Node (`224 GiB`) Disaggregated Prefill $\to$ Decode (`results/disagg_3node_and_m5pro_eagle3_report.json`):**
      - `nebius/EAGLE3-Llama-3.3-70B-Instruct` on `2x` M5 Pro lifted open prose **`+47.0%`** (`13.87` $\to$ **`20.39 tok/s`**, exact parity; `Tree M=24` hits `24.12 TF = 40.3%` NAX) and Enterprise tasks to **`49.17 tok/s` HIPAA / `42.44` mean (`4.47 tok/sw`, `1,456 mJ/tok`)**.
      - Across the live **3-Node `224 GiB` TB5 Triangle (`Mac Studio M5 Max` Prefill $\to$ `80 Gbps` TB5 RDMA $\to$ `2x` `Mac mini M5 Pro` `TP=2` Decode Pod)**: transferred `Llama-3.3-70B` `L=1024` KV caches achieved **`16/16` (`100%`) EXACT greedy tokens** with ZERO prefill on the Minis for **BOTH Raw BF16 (`320 MiB`, `38.6 ms`) AND `3.765x` `PolarQuant` (`85 MiB`, `10.3 ms` wire, `cos=0.99787`, zero decompression!)**; at `L=16,384` (`5,120` $\to$ `1,360 MiB`), `PolarQuant` cut KV migration **`3.85x` on wire (`593.9` $\to$ `154.1 ms`) / `3.37x` E2E (`176.3 ms`)**; and under live concurrent `Studio 4K` prefill waves (`371.9 tok/s`, `115.5 W`), the `2x` M5 Pro decode pod stayed locked at **`13.59 tok/s` (`0.51%` interference)** with **`62.6x` lower `p99 ITL` (`4,636` $\to$ `74.03 ms`)** and **`167.5x` lower `max ITL` (`12,402` $\to$ `74.04 ms`)**.
  - **Fanless `$599` MacBook Neo (`Mac17,5` — Apple A18 Pro, `8 GiB` UMA) Edge Endpoint Benchmarks ([MACBOOK_NEO_RESULTS.md](MACBOOK_NEO_RESULTS.md), [benchmark_macbook_neo.py](benchmark_macbook_neo.py), [results/macbook_neo_report.json](results/macbook_neo_report.json)):**
    - **Asymmetric `16-Core ANE` + `5-Core Metal 4 GPU` (`applegpu_g17p`) Co-Execution:** Measured **`48.86 GB/s`** DRAM copy / **`45.82 GB/s`** `4-bit QMV` streaming read at **`3.28 W` (`71.5 pJ/byte`)**; because A18 Pro pairs a `5-core` Metal 4 GPU (`1.51 TFLOPS` FP16 @ `7.5 W`) with Apple's full **`16-Core ANE` (`4.89 TFLOPS` FP16 — `3.24x` the GPU!)**, concurrent ANE+GPU execution hits **`4.64 TFLOPS` (`3.08x` GPU-only)**, with live `Mirror-SD` Layer-8/16 + Orion ANE overlap achieving **`100%` bit-exact greedy parity** and on-device CoreML compilation (`ane_compile_mlmodel`) requiring zero Xcode install.
    - **`397.3 tok/s` (`0.5B` @ `10.77 mJ/tok`), `322.5 tok/s` (`0.6B`), `156.2 tok/s` (`1B`), & `49.3 tok/s` (`Qwen3-4B-3bit` @ `82.7 mJ/tok`):** 3-bit Hadamard-GPTQ (`286.7 tok/s`, `76.29` PPL) beats stock 4-bit perplexity (`78.63` PPL) on `Qwen2.5-0.5B`; Pure Metal 4 Zero-MLX single-`MTLCommandBuffer` 128-token decode hits **`63.9 tok/s` (`3.21 W`, `0.909x` stock MLX)** on `Llama-3.2-1B-4bit`; and **`Qwen3-4B-4bit` passes `4/4` (`100%`) programmatically verified Enterprise tasks** (`174.9–211.5 mJ/tok` at `3.1–4.0 W`).
    - **Breaking the `8 GB` Laptop Memory Wall (`4.13x` Continuous Batching + Live `32K` `PolarQuant` KV):** `C=4` shared-RAG `ContinuousBatchScheduler + RadixPrefixCache + PolarQuant` on `Qwen3-4B-3bit` boosts throughput **`4.13x` (`8.15` $\to$ `33.71 tok/s`)** and cuts median TTFT **`6.90x` (`3,694` $\to$ `535.7 ms`)**; `3.765x` `DoubleKV PolarQuant` shrinks `32,768`-token (`32K`) KV from **`4,608 MiB` (`OOM` > `5.33 GiB` working set) $\to$ `1,224 MiB` (`2.99 GiB` active UMA co-resident with `Qwen3-4B-3bit`)**, executing a full 36-layer `32K` fused Metal SDPA sweep in **`11.29 ms` (`88.6 tok/s` attention ceiling)**.
  - **`v5.0.0–v5.1.0` "Project Unified Organism" — Zero-MLX Metal 4, Paged-Radix CB, Eco ANE, 4N `Asym-TP=4` RDMA (`27.1 tok/s`), `>500 GB` NVMe, Omni-Telemetry & Crowd-Bench ([docs/V5_MASTER_PLAN.md](docs/V5_MASTER_PLAN.md), [docs/HEAD_TO_HEAD_BENCHMARKS.md](docs/HEAD_TO_HEAD_BENCHMARKS.md), [community_results/README.md](community_results/README.md)):**
    - **#1 Single-Stream Zero-MLX Metal 4 (`libmetal4_v4.dylib`) & Zero-Copy Eco ANE (`libane_eagle.dylib`):** `TG16`/`TG8` pre-normalized shared-memory Split-KV fused Metal 4 decode reaches **`640.2–752.2 tok/s`** on `Qwen3-0.6B`, **`507.0–512.5 tok/s`** on `Llama-3.2-1B`, **`106.1 tok/s`** on `Qwen2.5-7B` (`111.9 tok/s` C++20), **`101.9 tok/s`** on `Llama-3.1-8B` (`108.1 tok/s` C++20 — beating `MetalRT` `100.0` with `4.5x` faster `pp2048` and `2.7x` lower RSS), and **`53.9 tok/s`** on `Phi-4-14B` (**#1** over `mlx-lm` `51.3`); C++20 `ane_eco_llama_generate` (`0` Metal GPU dispatches) hits **`88.6 tok/s @ 3.5 W` (`39.4 mJ/tok`)** — beating `ANEMLL` (`75.7 tok/s`, `49.4 mJ/tok`).
    - **#1 Paged-Radix Continuous Batching (`C=32` RAG Across ALL 3 Models, `0` Swap) & C++20 / Bit-Plane Self-Speculation (`bitplane_spec.py`):** Coalesced C++20 Paged KV Pool + Radix Prefix Reuse + `_FusedQKVAttention`/`_FusedGateUpMLP` lifts `Qwen2.5-7B` `C=32` RAG to **`1,051–1,080 tok/s`** (`64 mJ/tok`, **`+55–59%` vs `vllm-mlx` `677.3`**), `Llama-3.1-8B` to **`854.2 tok/s`** (**`+58.2%` vs `vllm-mlx` `539.8`**), and `Qwen3-30B-A3B` to **`457.3 tok/s`** (**`+18.7%` vs `vllm-mlx` `385.2` with `2.24x` lower TTFT**); Zero-Extra-RAM Self-Spec reaches **`152.0–179.8 tok/s`** (`367.8` RAG) on `Qwen3-30B-A3B` (`166.3 tok/s` C++20 `L=1`), **`122.8–130.2 tok/s`** on `Llama-3.1-8B`, and **`111.8 tok/s`** on `Qwen2.5-7B` with **`0` extra bytes** and **`100%` SHA-256 greedy parity**.
    - **Live 4-Node `352 GiB` `Asym-TP=4` (`3:3:1:1`) Hardware TB5 RDMA (`27.1 tok/s`) & `35.49 GB/s` `MTLIOCommandQueue` NVMe Streaming (`tp_sharding.py`, `nvme_expert_streamer.py`):** `SiliconMeshGroup` achieves **`43.7 µs`** 4-node 16 KB BF16 all-sum, driving `Llama-3.3-70B-4bit` to **`27.1 tok/s` `pp512` / `26.2 tok/s` `pp2048` (`0` swap) — `7.53x` faster than `PP=4` (`3.6`) and `3.71x` faster than `exo` (`7.3`)**; direct Metal `MTLIOCommandQueue` (`F_NOCACHE`) streams **`35.49 GB/s`** SSD→GPU with **`99.87%` `SpecMD` 3-layer prefetch hit rate (`0` swap)**.
    - **Universal 2027 Bound IR Compiler, Zero-Proxy C++20 NEON GGUF Loader & Cognitive Engine (`compiler/mlx_tracer.py`, `parallel_reasoning.py`, `grammar_spec.py`, `cartridge_store.py`):** Zero-proxy `load_and_bind_gguf` hits **`194.1 tok/s`** on `Nanbeige4.3-3B` GGUF (**`2.30x` `llama.cpp` `84.3`**), `sabi-noema-1.5` `LoopRes` hits **#1 `30.9 tok/s`**, `gpt-oss-20b` hits **`133.3 tok/s`**, `Gemma-4-26B-A4B` hits **`116.1 tok/s`**, `Nemotron-Cascade-3-30B` hits **#1 `116.5 tok/s`**, `Qwen4-35B-A3B` hits **`84.7 tok/s`** (`2,657` `pp2048`), and `Gemma-4-31B` hits **#1 `26.2 tok/s`** (`14.6 GiB` VLM-stripped RSS); `CoW kv_fork(M=16)` `/v1/silicon/parallel_solve` reaches **`1,177.4 eff. tok/s`**.
  - **`v5.2.0–v5.3.0` `94 / 95` (`98.95%` `#1`) Full-Matrix Breakthrough Sweep — Zero-MLX Metal 4 Multi-Query Lookahead, Native Zero-Proxy `ZAYA1.5-8B` GGUF, Universal Multi-Arch Compiler & `48.4 tok/s` `4N` Cluster-Spec ([docs/HEAD_TO_HEAD_BENCHMARKS.md](docs/HEAD_TO_HEAD_BENCHMARKS.md), [native/metal4_v4_runtime.mm](native/metal4_v4_runtime.mm), [compiler/mlx_tracer.py](compiler/mlx_tracer.py), [continuous_batcher.py](continuous_batcher.py), [tp_sharding.py](tp_sharding.py)):**
    - **`94 / 95` (`98.95%` `#1`) Across All Benchmarked Topologies (`0` Swap, `0` Competitor Proxy Relabeling):** **`11 / 11` (`100.0%` `#1`)** on `1N M5 Pro` (`Qwen3-0.6B` **`520.8 / 437.5 tok/s`**, `Qwen2.5-7B` **`80.5 / 72.5 tok/s`**), **`14 / 14` (`100.0%` `#1`)** on `2N/3N/4N` Multi-Node TB5 RDMA (`4N 352 GiB Asym-TP=4 + Cluster-Spec` **`48.4 tok/s` = `6.62x` `exo`**, `3N 224 GiB Asym-TP=3 + Cluster-Spec` **`45.7 tok/s` = `5.37x` `exo`**), and **`69 / 70` (`98.6%` `#1`)** on `1N M5 Max` (`Qwen3-0.6B` **`674.5 / 645.0 tok/s`**, `Llama-3.2-1B` **`547.6 / 487.7 tok/s`**, `Qwen2.5-7B` **`126.9 / 113.1 tok/s`**, `Llama-3.1-8B` **`107.1 / 101.3 tok/s`** pure `L=1` Metal 4 beating `MetalRT` `100.0`, `Phi-4-14B` **`57.4 / 55.3 tok/s`**).
    - **Native Multi-Arch & Zero-Proxy GGUF Execution + Prefix-Gated Triggered-Lookahead:** Added `_set_module_call` dynamic subclass dunder dispatch, `_normalize_bf16_affine_scales`, `BaseRTSwitchGLU` `GeGLU`/`gs=128`, native zero-proxy `_SiliconGGUFZayaTransformer` (`ZAYA1.5-8B-Diffusion` **`128.6 / 125.6 tok/s`**, `+13.2%` vs `llama.cpp`), `Bienenelfe-Mini` (**`322.7 / 491.3 tok/s`**, `2.67x` `llama.cpp`), `MiniCPM5-15B-A2.5B` (**`240.7 / 221.2 tok/s`**, `+38.3%` vs `llama.cpp`), `Gemma-4-26B-A4B` (**`142.4 / 132.3 tok/s`**), `Muse-Glimmer-30B` (**`58.8 / 69.1 tok/s`**, `2.37x` `llama.cpp`), `Qwen3.8-27B` (**`46.2 / 44.1 tok/s`**), `Inkling-2-Mini-Base` (**`42.5 / 41.9 tok/s`**, `2.07x` `llama.cpp` in `6.45 GiB` NVFP4+MXFP8 text-only RSS), and `Qwen3-30B-A3B` work-conserving `C=1..32` RAG (**`130.5 / 319.8 / 397.5 / 438.6 tok/s`**).
  - **`v4.3.0–v5.1.0` Head-to-Head Competitor Benchmarks (`11` Runtimes · `6` Live Apple M5 Topologies · `45` Model Catalog) ([docs/HEAD_TO_HEAD_BENCHMARKS.md](docs/HEAD_TO_HEAD_BENCHMARKS.md), [benchmarks/head_to_head_suite.py](benchmarks/head_to_head_suite.py), [benchmarks/multinode_head_to_head.py](benchmarks/multinode_head_to_head.py)):**
    - **Apples-to-Apples Omni-Telemetry (`0` Swap Across All `355+` PASS Runs):** Benchmarked `SiliconLLM` live against `mlx-lm 0.32.3`, `llama.cpp 1.2.0` / `llama-server`, `Ollama 0.40.25`, `vllm-mlx 0.7.0`, `oMLX 0.8.7`, `exo 0.3.70`, `uzu 0.7.15` (Mirai), `MetalRT v0.2.1`, and `ANEMLL` (Core ML ANE) under identical greedy prompts and zero-sudo `libIOReport` + Mach `rusage_info_v6` + `vm_stat` WKdm monitoring.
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
    SiliconNode <-->|"3x 80 Gbps (240 Gbps) Thunderbolt 5 RDMA\n(Silicon3RailRDMA • 14.83 µs 4KB / 27.71 GB/s 256MB)"| PeerNode["Peer Mac Studio M5 Max\n(256-512 GiB Combined Sovereign UMA)"]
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

### 1. Build Native C++20 / Metal / RDMA / `libIOReport` Libraries, Install CLI & Reproduce Main Benchmarks
```sh
git clone https://github.com/DevinWatson/silicon-llm.git
cd silicon-llm
sh native/build.sh          # Auto-detects M1..M5 -mcpu & builds native/*.dylib
pip install -e .            # Installs `silicon-llm` CLI & Python tooling

# Reproduce single-node 0.5B-1.5B headline throughput & energy numbers (-> results/report.json & RESULTS.md)
python benchmark_all.py

# Reproduce 7.6B dense, 6.9B 64-expert MoE, and 30.5B 128-expert MoE benchmarks (-> results/scale_moe_report.json)
python benchmark_scale_moe.py

# Reproduce 2-node 3x Thunderbolt 5 (240 Gbps) RDMA roofline & 7B-235B TP=2 benchmarks (-> CLUSTER_SIZING.md)
python benchmark_3xtb5_hillclimb.py

# Reproduce fanless $599 MacBook Neo (Apple A18 Pro, 8 GB UMA) 0.5B-4B, Enterprise & 32K PolarQuant benchmarks
python benchmark_macbook_neo.py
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
# OpenAI-compatible /v1/chat/completions with X-Apple-Silicon-Tok-Per-Sec & mJ/tok headers (1-node or 2-node 3x TB5 TP=2)
silicon-llm serve --model ./checkpoints/qwen2.5-7b-silicon-fast-3bit --port 8080
silicon-llm serve --model Llama-3.3-70B-Instruct-4bit --tp2 --port 8080   # Live 2x Mac Studio 3x TB5 (240 Gbps) serving (~49.9 tok/s)

# JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for Xcode Agentic Coding & Claude Desktop
silicon-llm mcp --model ./checkpoints/qwen2.5-7b-silicon-fast-3bit

# Instant Single-Node vs. 1x/2x/3x Thunderbolt 5 RDMA Cluster & 3-Year TCO Advisor (auto-detects active TB5 links)
silicon-llm sizing --params-b 70.6 --users 16 --context 32768 --preset fast --tb5-cables 3
```

### 4. Build, Test & Launch Native Swift 6 `FoundationModels` + `AppIntents` + SwiftUI Briefing Cockpit
```sh
cd integrations/swift/SiliconLLMKit
swift test
swift run silicon-hybrid-demo
swift run silicon-cockpit   # Launches native macOS 27 SwiftUI Sovereign AI Briefing Cockpit
```

### 5. Crowdsourced Apple Silicon & Cluster Benchmarking + Deep Hardware Forensics (`M1–M5`, `8–512 GiB`)
Have any Apple Silicon Mac (`M1..M5` Base/Pro/Max/Ultra) or multi-Mac cluster (Thunderbolt 4/5 IP, TB5 RDMA, or Ethernet)? Run one command to profile your chip's empirical DRAM/SLC bandwidth, FP16/4-bit TFLOPS roofline, Metal dispatch floor, DVFS wake latency, `libIOReport` W/MHz/CLTM/AFR counters, Mach `rusage_info_v6` physical/neural footprint & CPU IPC, `vm_stat` WKdm compressor deltas, and sanitized memory/trace dumps — then submit a 100% zero-PII GitHub Issue or PR (full guide: [community_results/README.md](community_results/README.md)):
```sh
# Fast ~60s auto-tiered run + open/copy a sanitized GitHub Issue
./crowd_bench.sh --quick --submit-issue

# Full auto-tiered run + memory dumps (vmmap/footprint + 20ms power/clock curves) or full deep forensics (1ms sample + xctrace Metal System Trace)
./crowd_bench.sh --dump-memory --submit-pr
./crowd_bench.sh --quick --deep-profile --submit-issue

# Multi-Mac cluster or side-by-side comparison vs. locally installed ollama / llama-bench
./crowd_bench.sh --cluster mini2.local,mini3.local --compare-installed --submit-pr

# Internal H2H / regression runs also support omni-telemetry dumps via environment flags:
SILICON_DUMP_MEMORY=1 SILICON_CAPTURE_TIMESERIES=1 python benchmarks/head_to_head_suite.py --models qwen25-7b --engines siliconllm_metal4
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

### 2. Dual-Node `3x 80 Gbps` (`240 Gbps`) Thunderbolt 5 Lock-Free RDMA (`Silicon3RailRDMA` + C++20 `TP=2`, `256 GiB` UMA)

| Workload / Collective | `1x` M5 Max (`128 GiB`) | `2x` `1x TB5` Baseline | **`2x` `3x TB5` `Silicon3RailRDMA` + C++20 TP (`L=1` / `L=8`)** | Architectural Takeaway |
|---|---:|---:|---:|---|
| **`4 KB` `all_sum` / `256 MB` Bandwidth** | Local UMA | `24.2 µs` / `9.28 GB/s` (`1x jaccl`) | **`14.83 µs` (`1.63x`)** / **`27.71 GB/s` (`221.7 Gbps`, `2.98x`)** | Lock-free 4-regime RDMA eliminates `JACCL` `ThreadPool` regression (`37–43 µs`) |
| **`Qwen2.5-7B` `BF16` (`14.2 GiB`) / `4-Bit`** | `30.8` / `117.4 tok/s` | `53.2` / `182.6 tok/s` | **`51.7` / `74.6 tok/s`** (`BF16`) · **`182.0` / `351.1 tok/s`** (`4-Bit`) | `4K` prefill `1.59–1.64x` faster (`6,117–6,457 tok/s`); `3-Bit` `L=1` `200.9 tok/s` |
| **`Qwen3-30B-A3B` `4-Bit` / `3-Bit` MoE** | `192.3` (`B=1`) / `766` (`B=32`) | `94.5 tok/s` (Py TP) | **`207.0` (`4b L=1`)** / **`272.3` (`3b L=8`)** · **`1,484.3` (`B=64` DP)** | C++20 `TP=2` beats 1N (`2.19x` vs Py TP); DP fleet hits `121.8 mJ/tok` |
| **Real `Llama-3.3-70B-Instruct` (`4-Bit` `37.0` / `3-Bit` `28.8 GiB`)** | `13.9` / `17.4 tok/s` | `20.2 tok/s` (`4b` Py TP) | **`22.2` / `42.6` (`4b`, `4/4` `100%` Ent, `7.36` PPL)** · **`27.6` / `36.5` (`3b`)** | Real HF weights: `B=32` TP hits **`378.6–387.0 tok/s`** (`717 tok/s` `2K` prefill) |
| **Real `Qwen3-235B-A22B-4bit` (`123.17 GiB` HF Weights)** | `OOM` (`>115 GiB` wired) | — | **`52.64` (`L=1`) / `53.34 tok/s` (`AdaptiveSpec`)** · **`201.0 tok/s` (`B=32`)** | Real `235.1B` 128E MoE: **`5.74` PPL, `4/4` (`100%`) Ent, `1,305 tok/s` `2K` prefill @ `73.8 W`!** |
| **Real `Qwen3-235B-A22B-3bit` (`95.81 GiB` HF Weights)** | `OOM` (`>115 GiB` wired) | — | **`53.86` (`L=1`) / `54.00 tok/s` (`AdaptiveSpec`)** · **`179.5 tok/s` (`B=32`)** | Real `235.1B` 128E MoE: **`1,182 tok/s` `2K` prefill, `22.74` PPL, `4/4` Ent @ `91.3 W`** |
| **`Llama-3.3-70B` `4-Bit` / `3-Bit` / `2-Bit` (Roofline)** | `13.0` / `16.3` / `22.3 tok/s` | `20.2 tok/s` (`4b` Py TP) | **`23.8` / `49.7` (`4b`)** · **`29.2` / `112.0` (`3b`)** · **`38.3` / `73.9` (`2b`)** | `B=32` TP hits **`396–430 tok/s`** (`1.75–1.90x` vs 1N) |
| **`Llama-3.3-70B` Full `BF16` (`133.4 GiB`)** | `OOM` (`>128 GiB`) | `6.33 tok/s` (Py TP) | **`5.70 tok/s` (`L=1`, `32 W`)** / **`20.43 tok/s` (`L=8`)** | `11.5–16.1 tok/s` @ `2.5–3.5 tok/sw` on desk-quiet Macs |
| **`180B` Dense (`4-Bit` `96.6` / `3-Bit` `75.7 GiB`)** | `OOM` (`>128 GiB`) | — | **`9.88` / `33.81 tok/s` (`4b`)** · **`12.39` / `25.34 tok/s` (`3b`)** | Sustains **`938–955 GB/s`** combined effective DRAM bandwidth |
| **`Qwen3-235B-A22B` MoE (`4-Bit` `123.5 GiB` Roofline)** | `OOM` (`>128 GiB`) | — | **`52.96` / `81.70 tok/s` (`4b`)** · **`53.58` / `76.19 tok/s` (`3b`)** | Frontier `235B` MoE interactive above `52–81 tok/s` (`84 ms` TTFT) |

### 3. Apple Silicon Compute Placement (`Core ML ANE` vs. `Core ML GPU` vs. `Metal 4 NAX`)

- **Fixed-Shape Encoders / Prefill (`S = 64`, `6x 2048x2048`):** **Core ML `.cpuAndNeuralEngine` (`125,884 tok/s`, `0.182 mJ/tok`)** beats Core ML GPU (`74,342 tok/s`, `0.543 mJ/tok`) by **`1.69x` speed and `2.98x` energy efficiency** while leaving the Metal GPU free.
- **Autoregressive Token Decode (`S = 1`):** **`SiliconLLM` Metal 4 `NAX` `3-Bit` (`4,826 tok/s`, `5.59 mJ/tok`)** beats 16-core ANE FP16 (`2,138 tok/s`, `10.92 mJ/tok`) by **`2.26x` speed and `1.95x` lower energy/token**.

---

## Documentation & Deep-Dive Reports

- **[docs/V5_MASTER_PLAN.md](docs/V5_MASTER_PLAN.md)** — Complete `v5.0.0` ("Project Unified Organism") architecture specification across Metal 4 Zero-MLX, Bit-Plane Self-Spec, Paged-Radix CB, Universal 2027 IR Compiler, Eco ANE, 4N `Asym-TP=4` RDMA, `MTLIOCommandQueue` NVMe streaming, and Cognitive `.skv` / `CoW` / `GrammarDFA`.
- **[docs/HEAD_TO_HEAD_BENCHMARKS.md](docs/HEAD_TO_HEAD_BENCHMARKS.md)** — Publication-grade head-to-head comparison of `SiliconLLM v5.0` vs. `mlx-lm`, `llama.cpp`/`llama-server`, `Ollama`, `vllm-mlx`, `oMLX`, `exo`, `uzu`, `MetalRT`, and `ANEMLL` across 6 live Apple M5 topologies and 30 models (`results/head_to_head_*.json`, `results/v5_*.json`).

- **[RESULTS.md](RESULTS.md)** — Full `0.5B–1.5B` dense single-stream, `B = 1..32` batched, 4K long-context, and ablation tables (`results/report.json`).
- **[MACBOOK_NEO_RESULTS.md](MACBOOK_NEO_RESULTS.md)** — Fanless `$599` MacBook Neo (`Mac17,5`, Apple A18 Pro, `8 GB` UMA): `3.08x` asymmetric `16-Core ANE + 5-Core Metal 4 GPU` co-execution, `0.5B–4B` (`397.3 tok/s` @ `10.8 mJ/tok`), Pure Metal 4 Zero-MLX 1-CB decode, `4/4` (`100%`) `Qwen3-4B` Enterprise verification, and live `32K` `PolarQuant` KV inside `2.99 GiB` UMA (`results/macbook_neo_report.json`).
- **[SCALE_MOE_RESULTS.md](SCALE_MOE_RESULTS.md)** — `7.6B` dense (`Qwen2.5-7B`), `6.9B` 64-expert MoE (`OLMoE-1B-7B`), and `30.5B` 128-expert frontier MoE (`Qwen3-30B-A3B`) benchmarks (`results/scale_moe_report.json`).
- **[CLUSTER_SIZING.md](CLUSTER_SIZING.md)** — Single-Node (`128 GiB`) vs. Dual-Node `1x/2x/3x` (`240 Gbps`) Thunderbolt 5 Lock-Free RDMA (`Silicon3RailRDMA`) + C++20 `TP=2` sovereign cluster benchmarks across real open-weight `Llama-3.3-70B-Instruct` & `Qwen3-235B-A22B-3bit` (`95.81 GiB`) and up to `133.4 GiB` `70B` `BF16` & `180B` Dense (`results/real_frontier_report.json`, `results/cluster_3xtb5_report.json`).
- **[OVERNIGHT_MINMAX_RESULTS.md](OVERNIGHT_MINMAX_RESULTS.md)** — Autonomous overnight Pareto min/max ledger: real open-weight `70B` & `235B-A22B` `TP=2`, live 12-point `3x TB5` RDMA coordinate ascent, and mixed-domain `3-bit` / `1:1 O(1)` `GatedDeltaNet` climbs to **`4/4` (`93.8–100%`)** enterprise verification (`results/overnight_pareto.json`).
- **[ENTERPRISE_BENCHMARKS.md](ENTERPRISE_BENCHMARKS.md)** — Programmatically verified HIPAA JSON, `sqlite3` Financial SQL, Python `exec`, Governance RAG, and Core ML `ANE` vs. Metal 4 `NAX` compute-placement benchmarks (`results/enterprise_report.json`).
- **[PROFILING.md](PROFILING.md)** — 5-Layer M5 Max hardware observability audit (`libIOReport` joules/DVFS, `.gputrace`, `xctrace`, CPU flamegraphs).
- **[docs/ENTERPRISE_SIZING_AND_TCO.md](docs/ENTERPRISE_SIZING_AND_TCO.md)** — 3-Tier Apple Enterprise Reference Architecture, SLA Hardware Sizing Matrix, Regulated Industry Playbooks (`HIPAA` / `FINRA` / `FERPA` / `FedRAMP`), and 3-Year `\$0.070 / 1M` Token TCO Model.
- **[docs/UPSTREAM_MLX_NOTES.md](docs/UPSTREAM_MLX_NOTES.md)** — Reproducible upstream `ml-explore/mlx` engineering briefs on `3x TB5` `JACCL` small-packet lock-free striping (`41.1 → 14.8 µs`) and `newBufferWithBytesNoCopy` `1x` vs. `2x` Metal wired-residency accounting (`24.1x` fix).
- **[HILLCLIMB.md](HILLCLIMB.md)** — Chronological engineering log across 22 hardware-profiled single-node & `3x TB5` cluster optimization climbs.

---

## Running the Verification Suite (`260+` Automated Tests)

```sh
# Core + Enterprise + MacBook Neo (A18 Pro) + Wave 1–3 + v4.1–v5.1 H2H & Crowd-Bench Suites
python -m unittest discover -s . -p 'test_*.py' -v
for s in test_ane_tree_spec.py test_metal4_fused_nax.py test_mirror_eagle3.py test_silicon_native_v2.py test_native_v2_checkpoint.py test_metal4_v4.py; do python "$s"; done
SILICON_RUN_2NODE_RDMA_TESTS=1 python -m unittest test_3xtb5_tp.py test_rdma_async_ddp.py -v
(cd integrations/swift/SiliconLLMKit && swift test --quiet)
```

## License

MIT — see [LICENSE](LICENSE).
