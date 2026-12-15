# Apple M5 Max (`applegpu_g17s`) Hardware & Metal 4 Profiling Report — `SiliconLLM` v3 (Hill-Climbed)

- **Device:** `Apple M5 Max` (`applegpu_g17s`, `NAX=True`, `128 GiB` Unified Memory, `614 GB/s` peak DRAM bandwidth)
- **OS & Toolchain:** macOS `27.2.1 (26B131)` + Xcode Instruments `27.2 (27B52)` + `libIOReport.dylib` zero-`sudo` hardware energy & DVFS counters

## 1. Custom Metal 4 & UMA C++20 Micro-Kernel Roofline Audit

| Kernel / Operation | Fused Latency (`µs`) | Unfused Baseline (`µs`) | Fusion Speedup | Achieved Effective Bandwidth (`GB/s`) | Residency Regime |
|---|---:|---:|---:|---:|---|
| `fused_rmsnorm_fwht256_metal (L=5, D=1536)` | **18.53** | 20.66 | **`1.11x`** | `1.8 GB/s` | Unified Memory / SLC |
| `fused_swiglu_fwht256_metal (L=5, 17920->8960)` | **12.91** | 15.85 | **`1.23x`** | `22.2 GB/s` | Unified Memory / SLC |
| `fused_fwht_qmm_metal (L=5, 1536->256, 3-bit)` | **11.06** | 10.32 | **`0.93x`** | `17.2 GB/s` | Unified Memory / SLC |
| `fused_deltanet_step_metal (L=5, 2x128x128 O(1) + 12 GQA)` | **17.58** | 287.03 | **`16.33x`** | `47.7 GB/s` | Unified Memory / SLC |
| `fused_qkv_rope_split_metal (L=8 tree, 12Q+2KV)` | **10.16** | 44.48 | **`4.38x`** | `6.4 GB/s` | Unified Memory / SLC |
| `fused_deltanet_prefill_evict_metal (64 evicted tokens)` | **16.91** | 1164.37 | **`68.86x`** | `19.5 GB/s` | Unified Memory / SLC |
| `C++20 TwoTierSessionTreeDrafter (build_tree, 8-node tree)` | **1.16** | 1.16 | **`1.00x`** | `3.5 GB/s` | ARMv9 L1d Cache (`StateCell128`) |

## 2. Live `libIOReport` Silicon Power, Energy (`mJ/token`), DVFS Clock & Bandwidth Roofline

| Architecture Arm | Decode (`tok/s`) | Tok / GPU Sweep | GPU Power (`W`) | GPU Energy (`mJ/tok` ↓) | Active GPU Clock (`MHz`) | GPU Active (`%`) | Physical Weight BW (`GB/s` / `%` Roofline) | Effective Equiv. BW (`GB/s`) | Peak Metal VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | **157.3** | `1.00` | `9.9 W` | **`62.86`** | `1452 MHz` | `99.9%` | `485.3` (`79.0%`) | **`485.7 GB/s`** | `3834.2` |
| Stock MLX 4-Bit | **379.9** | `1.00` | `27.4 W` | **`73.05`** | `1618 MHz` | `99.5%` | `328.1` (`53.4%`) | **`330.0 GB/s`** | `1849.7` |
| Pillar 1 v3: Fused FWHT + GPTQ 2-Bit | **458.3** | `1.00` | `32.4 W` | **`71.50`** | `1617 MHz` | `99.8%` | `247.1` (`40.2%`) | **`248.6 GB/s`** | `1629.4` |
| SiliconLLM-UltraFast v3 (2-Bit GPTQ + UMA Tree Spec) | **1455.1** | `6.68` | `47.7 W` | **`36.37`** | `1618 MHz` | `96.1%` | `114.2` (`18.6%`) | **`789.3 GB/s`** | `2154.7` |
| Pillar 1 v3: Fused FWHT + GPTQ 3-Bit | **392.1** | `1.00` | `32.3 W` | **`83.87`** | `1618 MHz` | `99.3%` | `275.3` (`44.8%`) | **`276.9 GB/s`** | `1783.5` |
| SiliconLLM-Fast v3 (3-Bit GPTQ + UMA Tree Spec) | **1575.2** | `4.52` | `39.6 W` | **`32.09`** | `1620 MHz` | `98.3%` | `200.1` (`32.6%`) | **`1112.4 GB/s`** | `2471.9` |
| SiliconLLM-O1 v3 (C++20 + 3-Bit GPTQ + 21/28 O(1) DeltaNet + Tree Spec) | **1388.3** | `5.22` | `34.6 W` | **`29.29`** | `1619 MHz` | `99.2%` | `164.4` (`26.8%`) | **`981.7 GB/s`** | `2472.7` |

### Multi-User (`B = 1..32` Concurrent Users) Power & Energy Amortization (`libIOReport`)

| Engine | Concurrent Users (`B`) | Aggregate (`tok/s`) | Per-User (`tok/s`) | GPU Power (`W`) | GPU Energy (`mJ/token` ↓) | Active GPU Clock (`MHz`) |
|---|---:|---:|---:|---:|---:|---:|
| Stock MLX 4-Bit (C++20 NAX) | **`B = 1`** | **392.6** | `392.6` | `27.6 W` | **`73.26 mJ/tok`** | `1617 MHz` |
| Stock MLX 4-Bit (C++20 NAX) | **`B = 4`** | **1234.3** | `308.6` | `41.7 W` | **`35.78 mJ/tok`** | `1619 MHz` |
| Stock MLX 4-Bit (C++20 NAX) | **`B = 8`** | **2260.6** | `282.6` | `42.4 W` | **`19.91 mJ/tok`** | `1620 MHz` |
| Stock MLX 4-Bit (C++20 NAX) | **`B = 16`** | **3800.9** | `237.6` | `42.9 W` | **`12.47 mJ/tok`** | `1618 MHz` |
| Stock MLX 4-Bit (C++20 NAX) | **`B = 32`** | **6120.2** | `191.3` | `59.3 W` | **`10.86 mJ/tok`** | `1618 MHz` |
| SiliconLLM-UltraFast v3 (2-Bit) | **`B = 1`** | **1479.4** | `1479.4` | `47.8 W` | **`36.06 mJ/tok`** | `1618 MHz` |
| SiliconLLM-UltraFast v3 (2-Bit) | **`B = 4`** | **3288.6** | `822.2` | `42.4 W` | **`14.34 mJ/tok`** | `1619 MHz` |
| SiliconLLM-UltraFast v3 (2-Bit) | **`B = 8`** | **4253.2** | `531.7` | `54.9 W` | **`14.11 mJ/tok`** | `1619 MHz` |
| SiliconLLM-UltraFast v3 (2-Bit) | **`B = 16`** | **5627.3** | `351.7` | `57.0 W` | **`11.39 mJ/tok`** | `1618 MHz` |
| SiliconLLM-UltraFast v3 (2-Bit) | **`B = 32`** | **5603.3** | `175.1` | `55.8 W` | **`11.15 mJ/tok`** | `1618 MHz` |
| SiliconLLM-Fast v3 (3-Bit) | **`B = 1`** | **1577.8** | `1577.8` | `36.7 W` | **`26.90 mJ/tok`** | `1616 MHz` |
| SiliconLLM-Fast v3 (3-Bit) | **`B = 4`** | **2911.3** | `727.8` | `44.5 W` | **`16.49 mJ/tok`** | `1619 MHz` |
| SiliconLLM-Fast v3 (3-Bit) | **`B = 8`** | **3077.7** | `384.7` | `52.2 W` | **`17.73 mJ/tok`** | `1620 MHz` |
| SiliconLLM-Fast v3 (3-Bit) | **`B = 16`** | **4709.6** | `294.4` | `54.6 W` | **`12.56 mJ/tok`** | `1618 MHz` |
| SiliconLLM-Fast v3 (3-Bit) | **`B = 32`** | **5816.7** | `181.8` | `59.1 W` | **`11.37 mJ/tok`** | `1618 MHz` |
| SiliconLLM-O1 v3 (3-Bit + O(1) DeltaNet) | **`B = 1`** | **955.4** | `955.4` | `33.3 W` | **`37.98 mJ/tok`** | `1619 MHz` |
| SiliconLLM-O1 v3 (3-Bit + O(1) DeltaNet) | **`B = 4`** | **2357.3** | `589.3` | `41.8 W` | **`18.70 mJ/tok`** | `1619 MHz` |
| SiliconLLM-O1 v3 (3-Bit + O(1) DeltaNet) | **`B = 8`** | **2972.7** | `371.6` | `42.8 W` | **`15.50 mJ/tok`** | `1619 MHz` |
| SiliconLLM-O1 v3 (3-Bit + O(1) DeltaNet) | **`B = 16`** | **4054.8** | `253.4` | `51.6 W` | **`13.80 mJ/tok`** | `1619 MHz` |
| SiliconLLM-O1 v3 (3-Bit + O(1) DeltaNet) | **`B = 32`** | **5489.4** | `171.5` | `58.1 W` | **`11.89 mJ/tok`** | `1618 MHz` |

## 3. `xctrace` Metal System Trace Hardware Audit (`SiliconLLM-O1` v3)

- **Trace Bundle:** `profiles/silicon_llm_o1_metal.trace` (double-click to open in `Instruments.app`)
- **Compute Command Buffers / Encoders Captured:** `5518` command buffers / `3` Metal compute encoders
- **Steady-State Decode Command-Buffer GPU Execution:** **`233.4 µs`** median (`418.3 µs` p95)
- **Median Metal Compute Encoder Duration:** **`265.12 µs`**
- **CPU $\to$ GPU Hardware Submission Latency:** **`800.2 µs`** median
- **Inter-Command-Buffer GPU Idle Gap:** **`0.7 µs`** median (`78.6%` steady compute duty cycle)
- **Compiler Register Spill Audit (`graphics-compiler-spill-events`):** **`8582` spill events (`284368` spilled bytes)** across all `158` compiled `applegpu_g17s` compute shaders!

### Compiled `applegpu_g17s` Machine-Code Binary Sizes (`PC End - PC Start`)

| Compiled Metal 4 Compute Shader | `applegpu_g17s` Instruction Size (Bytes) |
|---|---:|
| `affine_qmm_t_nax_bfloat16_t_gs_64_b_3_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1` | `6,524 B` |
| `affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_3_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1` | `6,258 B` |
| `affine_qmv_bfloat16_t_gs_64_b_3_hgs_0_batch_0_pr_0_r_4` | `8,910 B` |
| `affine_qmv_fast_bfloat16_t_gs_64_b_3_hgs_0_batch_0_pr_0_r_4` | `6,670 B` |
| `affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4` | `5,304 B` |
| `affine_qmv_nax_bfloat16_t_gs_64_b_3_wk_8_bn_32` | `7,514 B` |
| `affine_qmv_nax_bfloat16_t_gs_64_b_4_wk_8_bn_32` | `7,218 B` |
| `affine_qmv_wide_bfloat16_t_gs_64_b_3_nv_2_kl_8_batch_0` | `2,086 B` |
| `affine_qmv_wide_bfloat16_t_gs_64_b_3_nv_3_kl_8_batch_0` | `1,726 B` |
| `affine_qmv_wide_bfloat16_t_gs_64_b_3_nv_4_kl_8_batch_0` | `1,968 B` |
| `affine_qmv_wide_bfloat16_t_gs_64_b_3_nv_5_kl_8_batch_0` | `2,204 B` |
| `affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_2_kl_8_batch_0` | `1,854 B` |
| `affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_3_kl_8_batch_0` | `1,582 B` |
| `custom_kernel_cpp_deltanet_prefill_bfloat16_t_2_12_128_float_bfloat16_t_bfloat16_t_bfloat16_t_int32_tc_float` | `1,032 B` |
| `custom_kernel_cpp_deltanet_step_bfloat16_t_2_12_6_128_64_4_float_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_bfloat16_t_float` | `5,332 B` |
| `custom_kernel_cpp_deltanet_step_bfloat16_t_2_12_6_128_64_4_float_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_tc_bfloat16_t_float` | `5,332 B` |
| `custom_kernel_cpp_fwht_simd_xor_multi_bfloat16_t_6_256_bfloat16_t_bfloat16_t_bfloat16_t` | `1,450 B` |
| `custom_kernel_cpp_qkv_rope_split_bfloat16_t_12_2_128_0_f_bfloat16_t_int32_tc_float_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t` | `1,086 B` |
| `custom_kernel_cpp_qkv_rope_split_bfloat16_t_12_2_128_0_t_bfloat16_t_int32_tc_float_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t` | `1,092 B` |
| `custom_kernel_cpp_qkv_rope_split_bfloat16_t_12_2_128_1_f_bfloat16_t_int32_t_float_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t` | `1,074 B` |

## 4. Saved Interactive Profiling Artifacts

- **Instruments Metal System Trace:** `profiles/silicon_llm_o1_metal.trace` (`open "profiles/silicon_llm_o1_metal.trace"`) 
- **Xcode Metal Debugger Capture (`SiliconLLM-Fast` v3 `L=8` tree sweep):** `profiles/silicon_llm_fast_sweep.gputrace` (`1703.39 MiB`)
- **Xcode Metal Debugger Capture (`SiliconLLM-O1` v3 `L=8` tree sweep):** `profiles/silicon_llm_o1_sweep.gputrace` (`1764.86 MiB`)
- **Host CPU Call-Stack Flamegraph (`pyinstrument`):** `profiles/cpu_flamegraph.html`
- **Perfetto Microsecond Timeline (`viztracer`):** `profiles/timeline_perfetto.json` (open in https://ui.perfetto.dev)

### Host Python / C++ Call-Stack Breakdown (`pyinstrument` Top Summary)

```text

  _     ._   __/__   _ _  _  _ _/_   Recorded: 11:07:08  Samples:  316
 /_//_/// /_\ / //_// / //_'/ //     Duration: 0.738     CPU time: 0.458
/   _/                      v5.1.4

Profile at profile_silicon_llm.py:918

0.7381 record_host_cpu_profiles  profile_silicon_llm.py:907
`- 0.7381 generate_self_speculative  speculative_30pct.py:349
   |- 0.6581 [self]  speculative_30pct.py
   |- 0.0555 forward_partial  speculative_30pct.py:143
   |  `- 0.0545 TransformerBlock.__call__  mlx_lm/models/qwen2.py:112
   |     |- 0.0300 GatedDeltaNetAttention.__call__  hybrid_deltanet.py:875
   |     |- 0.0075 HadamardSwiGLUMLP.__call__  hadamard_metal.py:1412
   |     `- 0.0075 FusedRMSNormFWHT.__call__  hadamard_metal.py:936
   `- 0.0245 forward_tree_verify  speculative_30pct.py:162
      `- 0.0105 GatedDeltaNetAttention.__call__  hybrid_deltanet.py:875

```
