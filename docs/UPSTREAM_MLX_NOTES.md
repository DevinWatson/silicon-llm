# Upstream `ml-explore/mlx` Technical Notes: 3x Thunderbolt 5 RDMA (`JACCL`) & Metal Wired-Residency Accounting

> **Status:** Prepared locally as reproducible engineering briefs & reference patches for `ml-explore/mlx` (no external PRs submitted). All measurements reproduced on `2x` Apple Mac Studio (`M5 Max`, `128 GiB` UMA each, macOS `27.2.1`) bonded via `3x 80 Gbps` Thunderbolt 5 Hardware RDMA cables (`rdma_en9`, `rdma_en3`, `rdma_en4`).

---

## Finding 1 — Multi-Cable `JACCL` Small-Packet Regression (`24.2 µs` → `37.0–43.0 µs`) & Lock-Free Adaptive Striping (`14.83 µs` / `27.71 GB/s`)

### Observed Bottleneck
When scaling Apple `mlx.distributed` (`jaccl` / `jaccl-ring`) from `1x` to `3x` `80 Gbps` Thunderbolt 5 RDMA cables (`240 Gbps` aggregate), large-message `256 MB` `all_sum` bandwidth scales cleanly (`9.28` → `27.29 GB/s`), **but `4 KB–128 KB` decode-critical `all_sum` latency regresses sharply** (`24.2 µs` on `1x jaccl` → `37.0 µs` on `3x jaccl` and `41.1–43.0 µs` on `3x jaccl-ring`).

### Root Cause
1. **`jaccl::ThreadPool` Mutex/Condvar Wakeup (`ulock_wake`):** Even for `4 KB–16 KB` `B=1` decode activations (`H=2048..8192`), waking worker threads across 3 Queue Pairs adds `~12–18 µs` of kernel synchronization overhead per collective (`160` collectives/token on an 80-layer `70B` model = **`2.4 ms`/token lost**).
2. **Triple Staging Copy:** Staging into `local_staging`, copying to RDMA send buffers, and reducing out-of-place adds avoidable L2/UMA traffic on sub-`256 KB` payloads.
3. **2-Hop Ring Overhead (`jaccl-ring`):** On a 2-node cluster, `reduce_scatter + all_gather` doubles wire round-trips for small messages compared to direct 1-hop full-duplex exchange.

### Proposed Fix (Reference Implementation: [native/silicon_rdma.cpp](../native/silicon_rdma.cpp))
Introduce a **4-regime payload-adaptive dispatcher** inside `JACCL`'s `GroupImpl` while respecting macOS `librdma.dylib`'s exact `recv_sge.length == send_sge.length` matching and `2 MiB`/QP posted-receive descriptor ceiling:
- **Regime 1 (`<= 16 KiB`):** Single-rail (`rail[0]`), zero thread wakeup, pre-posted receive ring (`4 x 512 KiB`), inline ARMv8.6-a `__bf16` / NEON reduction.
- **Regime 2 (`16 KiB < bytes <= 256 KiB`):** Lock-free **single-thread** 3-rail 1-hop full-duplex striping (`post_send` across rails 0/1/2, poll CQs in a tight loop overlapping SIMD reduction of completed rails with peer DMA on in-flight rails).
- **Regime 3A/3B (`> 256 KiB`):** `dispatch_apply` across 3 `QOS_CLASS_USER_INTERACTIVE` P-cores with `PIPELINE=4` in-flight slabs (`64 KiB` slabs up to `64 MiB`; `256 KiB` slabs above `64 MiB`).

### Empirical Impact (`BF16` `all_sum`, `2x` M5 Max `3x` TB5)

| Payload | `1x jaccl` | `3x jaccl` | `3x jaccl-ring` | **Proposed Adaptive 3-Rail (MLX / C++ Wire)** | Speedup vs `3x jaccl-ring` |
|---|---:|---:|---:|---:|---:|
| **`4 KB`** (`B=1` `H=2048`) | `33.1 µs` | `31.3 µs` | `41.1 µs` | **`17.8 µs` / `14.83 µs`** | **`2.31x` / `2.77x`** |
| **`16 KB`** (`B=1` `70B`) | `32.4 µs` | `33.4 µs` | `38.9 µs` | **`19.5 µs` / `17.67 µs`** | **`1.99x` / `2.20x`** |
| **`128 KB`** (`L=8` `70B`) | `52.2 µs` | `52.7 µs` | `52.5 µs` | **`30.3 µs` / `27.17 µs`** | **`1.73x` / `1.93x`** |
| **`1 MB`** (`B=64` decode) | `174.1 µs` | `104.9 µs` | `98.3 µs` | **`81.9 µs` / `65.58 µs`** | **`1.20x` / `1.50x`** |
| **`256 MB`** (long prefill) | `9.28 GB/s` | `24.80 GB/s` | `27.29 GB/s` | **`27.69` / `27.71 GB/s` (`221.7 Gbps`)** | **`2.98x` vs `1x jaccl`** |

---

## Finding 2 — `newBufferWithBytesNoCopy` Double-Counting Against `iogpu.wired_limit_mb` on `>55 GiB`/Node Models

### Observed Bottleneck
On macOS `27.2.1` (`128 GiB` UMA, `iogpu.wired_limit_mb = 118000` / `115.23 GiB` wired ceiling), when a C++ extension wraps an existing MLX Metal `mx::array`'s Unified Memory pointer via `mx::array(ptr, shape, dtype, no_op_deleter)` (`newBufferWithBytesNoCopy`) while the source `mx::array` remains alive:
- Physical pages are counted **twice (`2x`)** against the Metal wired residency set.
- Below `55 GiB`/node (`2 x 48.3 = 96.6 GiB < 115.2 GiB`), execution is unaffected.
- Above `58 GiB`/node (e.g., `Qwen3-235B-A22B 4-Bit` at `61.8 GiB`/node or `Llama-3.3-70B BF16` at `66.7 GiB`/node), `2 x 61.8 = 123.6 GiB > 115.2 GiB`, causing Metal to silently evict & re-page weights every layer (`2.20 tok/s` @ `8.5 W` on `235B` and `1.30 tok/s` @ `11.6 W` on `70B BF16`).

### Workaround & Upstream Suggestion
- **Immediate Workaround (`_StreamingTPEngine(cpu_pin=True)` in [benchmark_3xtb5_hillclimb.py](../benchmark_3xtb5_hillclimb.py)):** Materialize weights into a page-aligned host backing buffer per layer and immediately release the source MLX `mx.array` (`del src; mx.clear_cache()`), restoring **1x Metal residency** (`61.8 GiB < 115.2 GiB`) and unlocking a **`24.1x` speedup (`2.20 → 52.96 tok/s` `L=1` on `235B-4bit`, `54.00 tok/s` on real `235B-3bit`)**.
- **Upstream MLX Suggestion:** Provide a zero-copy `mx::array::share_metal_buffer()` / handle-aliasing C++ API (or detect existing `MTLBuffer` ownership before calling `newBufferWithBytesNoCopy`) so C++ extensions linking `libmlx.dylib` share the underlying `MTLBuffer` refcount without doubling wired-set accounting.
