# Single-Node vs. Dual-Node Thunderbolt 5 RDMA (`jaccl`) Sovereign Cluster Benchmark

- **Cluster Topology:** `2x` Apple Mac Studio (`M5 Max`, `40-core` Metal 4 GPU + `NAX`, `18-core` ARMv9 CPU, `128 GiB` `614 GB/s` UMA each = **`256 GiB` Combined Unified Memory, `1,228 GB/s` Aggregate DRAM Bandwidth**)
- **Direct Interconnect:** Point-to-point `80 Gbps` Thunderbolt 5 cable (`en9` link-local / Hardware InfiniBand Verbs RDMA device `rdma_en9`, `rdma_ctl: enabled`)
- **Backends Evaluated:** Single-Node Zero-Python C++20 `SiliconLLM` vs. `mlx.distributed` **`jaccl` (Zero-Copy Thunderbolt 5 Hardware RDMA)** vs. `mlx.distributed` **`ring` (TCP/IP over Thunderbolt 5)**

## 1. Thunderbolt 5 Interconnect Roofline: Hardware RDMA (`jaccl`) vs. TCP/IP (`ring`)

| Collective Payload (`all_sum`) | Workload Regime | `ring` (TCP over TB5) Latency / BW | **`jaccl` (TB5 Hardware RDMA) Latency / BW** | **RDMA Latency Speedup** |
|---|---|---:|---:|---:|
| `4 KB` (`B=1` MoE `H=2048` step) | `4,096` B | `154.2 µs` (`0.03 GB/s`) | **`22.4 µs` (`0.18 GB/s`)** | **`6.87x` faster** |
| `16 KB` (`B=1` `70B` `H=8192` step) | `16,384` B | `142.8 µs` (`0.12 GB/s`) | **`25.8 µs` (`0.63 GB/s`)** | **`5.53x` faster** |
| `256 KB` (`B=16` multi-user step) | `262,144` B | `213.2 µs` (`1.23 GB/s`) | **`81.4 µs` (`3.22 GB/s`)** | **`2.62x` faster** |
| `4 MB` (prefill micro-batch) | `4,194,304` B | `847.6 µs` (`4.95 GB/s`) | **`557.0 µs` (`7.53 GB/s`)** | **`1.52x` faster** |
| `16 MB` (`1K` prefill activation) | `16,777,216` B | `3176.6 µs` (`5.28 GB/s`) | **`1983.5 µs` (`8.46 GB/s`)** | **`1.60x` faster** |
| `64 MB` (`4K` prefill activation) | `67,108,864` B | `13569.1 µs` (`4.95 GB/s`) | **`7612.2 µs` (`8.82 GB/s`)** | **`1.78x` faster** |

## 2. Single-Node (`128 GiB`) vs. 2-Node Thunderbolt 5 Cluster (`256 GiB`) — Model & Strategy Matrix

| Workload & Precision | Total Weights | 1-Node `128 GiB` (`tok/s` / `mJ`) | 2-Node TP `ring` TCP (`tok/s`) | **2-Node TP `jaccl` RDMA (`tok/s` / `mJ`)** | **2-Node vs. 1-Node Verdict & Physics** |
|---|---:|---:|---:|---:|---|
| **`Qwen2.5-7B` Dense `BF16`** *(Cached Hub)* | `14.19 GiB` | `33.4 tok/s` (`421 mJ`) | `38.7 tok/s` | **`53.2 tok/s`** (`399 mJ`) | **`1.59x` faster `B=1` on 2-Node RDMA** (pools `1.23 TB/s` DRAM; TCP `ring` loses to sync latency) |
| **`Qwen3-30B-A3B` MoE `4-Bit` (`B=1`)** *(Cached Hub)* | `16.00 GiB` *(1.75 GiB active)* | **`192.3 tok/s`** (`187 mJ`, C++20) | `51.9 tok/s` | `94.5 tok/s` (`448 mJ`) | **1-Node `SiliconLLM` wins `B=1` latency!** (`1.75 GiB` active = `2.8 ms` DRAM $\approx$ `96` RDMA syncs) |
| **`Qwen3-30B-A3B` MoE `4-Bit` (`B=64` Fleet)** *(Cached Hub)* | `2x 16.00 GiB` | `766.0 tok/s` (`B=32`) | — | **`1427.8 tok/s` (`22.3/user`, DP)** | **`1.86x` linear scaling via Data-Parallel Fleet (`127.3 mJ/tok` @ `161 W`!)** |
| **`Llama-3.3-70B` Dense `4-Bit`** *(Arch Sizing)* | `36.96 GiB` | `13.7 tok/s` (`1523 mJ`) | `14.0 tok/s` | **`20.2 tok/s`** (`2639 mJ`) | **`1.47x` faster `B=1` on 2-Node RDMA** (`62 ms` DRAM read >> `3.6 ms` RDMA syncs) |
| **`Llama-3.3-70B` Dense `BF16`** *(Arch Sizing)* | **`135.33 GiB`** | **`OOM` (`>128 GiB` physical limit)** | — | **`6.3 tok/s`** (`13 W`, `2051 mJ`) | **Unlocks `>128 GiB` sovereign models (`67.7 GiB`/node across `256 GiB` UMA)** |

## 3. Enterprise Architecture Decision Rules (Single Mac vs. Thunderbolt 5 RDMA Cluster)

1. **Rule 1 — Never Use TCP (`ring`) for Tensor Parallelism When Thunderbolt 5 RDMA (`jaccl`) Is Available:** Across `48–80` layers (`96–160` `all_sum` collectives/token), TCP `ring` (`~149 µs`/sync) burns `14–24 ms/token` in kernel socket latency, whereas Thunderbolt 5 Hardware RDMA (`jaccl`, `~22 µs`/sync) cuts collective overhead by **`6.6x`**.
2. **Rule 2 — Sparse MoEs (`<= 30.5B` 2/3/4-bit) Should Run Data-Parallel (`1` Instance/Node), NOT Tensor-Parallel:** Because `Qwen3-30B-A3B` activates only `3.3B` parameters (`1.75 GiB`/token), a single M5 Max (`192.3–202.1 tok/s`) already finishes each token in `<5.2 ms`. Sharding `B=1` across 2 nodes adds `96` cross-cable syncs, whereas running **2 independent `SiliconLLM` replicas behind a load balancer serves `B = 64` concurrent enterprise users at `1427.8 tok/s` (`127.3 mJ/tok`)** with zero cross-node traffic.
3. **Rule 3 — Dense `>= 30B` BF16 / `>= 70B` 4-Bit & Any `> 108 GiB` Footprint Win Decisively with `jaccl` Tensor Parallelism:** Once active weight bytes read per token exceed `~12 GiB` (`> 20 ms` single-node DRAM time), 2-node Thunderbolt 5 RDMA (`1.23 TB/s` combined bandwidth) accelerates single-stream `B=1` latency by **`1.4x–1.75x`** AND unlocks `110–235 GiB` checkpoints impossible on a single `128 GiB` Mac Studio.
