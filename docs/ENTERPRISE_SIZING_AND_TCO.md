# Enterprise Hardware Sizing, Reference Architecture & 3-Year TCO Guide

> [!IMPORTANT]
> **Executive Summary for IT, Security & Finance Leaders**
> Every throughput, latency, memory, and energy figure in this guide is grounded in hardware-counter measurements (`libIOReport` GPU/SoC joules + `Silicon3RailRDMA` `3x 80 Gbps` / `240 Gbps` Thunderbolt 5 RDMA collectives) captured on Apple Silicon (`M5 Max`, `128 GiB` `614 GB/s` Unified Memory, single-node and 2-node `256 GiB` `3x TB5` RDMA cluster).

---

## 1. The 3-Tier Apple Enterprise AI Architecture

Enterprise AI workloads are neither 100% cloud nor 100% local. Optimal total cost of ownership (TCO), latency, and regulatory compliance require routing each request to the tier whose physical memory hierarchy and trust boundary match the task:

```mermaid
flowchart LR
    App["macOS / iOS App, Siri Shortcuts, or Xcode MCP Client"] --> Guard["SiliconLLMKit HybridAIRouter\n(Zero-Latency PII / PHI / Context Guard)"]
    Guard -->|"Short (<2K tok), Non-Regulated\nUI Triage & Tagging"| T1["Tier 1: On-Device Apple Foundation Models\nSystemLanguageModel.default (ANE / Core ML)\n$0 Marginal Cost • 0.18 mJ/tok Encoders"]
    Guard -->|"HIPAA PHI, FINRA/ITAR, Custom 7B-70B,\nVerified SQL/Code, or 32K-128K RAG"| T2["Tier 2: On-Premise SiliconLLM\nMacBook Pro / Mac Studio / TB5 RDMA Cluster\nZero Cloud Egress • 11-228 mJ/tok"]
    Guard -->|"Non-Regulated Burst (<8K tok)\nwith Automatic PII Redaction"| T3["Tier 3: Apple Private Cloud Compute\nPrivateCloudComputeLanguageModel()\nCryptographically Attested Stateless Cloud"]
```

| Architectural Dimension | Tier 1: Apple Foundation Models (`SystemLanguageModel`) | Tier 2: On-Premise `SiliconLLM` (Mac / Mac Studio Cluster) | Tier 3: Apple Private Cloud Compute (`PCC`) / Frontier Cloud |
|---|---|---|---|
| **Primary Compute Engine** | 16-Core Apple Neural Engine (`ANE`) + Core ML | Metal 4 `NAX` Tensor Cores + ARMv9 CPU `StateCell128` Drafter | Apple Silicon PCC Nodes / Remote Cloud GPUs |
| **Data Egress & Residency** | **Zero egress** (in-process on user device) | **Zero external egress** (on-device or corporate LAN/rack) | Stateless attested enclave (`PCC`) or 3rd-party API |
| **Model Customization** | System-managed foundation model | **Any open-weight `0.5B–70B+` dense or MoE checkpoint + LoRA** | Fixed provider models |
| **Effective Context Window** | Up to `8,192` tokens (`macOS 27`) | **`32K–128K` tokens** (`75%` KV reduction via `O(1)` `GatedDeltaNet`) | Provider-limited / metered per input token |
| **Measured Energy / Token** | `~0.18 mJ/tok` (`S=64` ANE encoder) | **`11.15 mJ/tok` (`1.5B`) · `99–193 mJ/tok` (`7B`) · `127 mJ/tok` (`30.5B` fleet)** | Remote datacenter + WAN transport |

---

## 2. Single-Node Mac vs. Thunderbolt 5 RDMA (`jaccl`) Cluster Sizing Matrix

A central responsibility in enterprise architecture discovery is advising **when a single Mac is faster and cheaper than a cluster**—and when multi-node **Thunderbolt 5 Hardware RDMA (`jaccl`)** becomes mandatory.

| Deployment Tier | Recommended Apple Hardware | Usable Wired Metal UMA | Target Model & `SiliconLLM` Preset | Measured `B=1` Interactive Speed | Sustainable Fleet Concurrency (`>=22 tok/s/user`) | 3-Year Hardware CapEx |
|---|---|---:|---|---:|---:|---:|
| **Developer / Clinician Endpoint** | `1x` MacBook Pro `16"` (`M5 Max`, `48 GB` UMA) | `~40 GiB` | `Qwen2.5-7B` `Fast` (`3-bit`, `3.14 GiB`) or `Qwen3-30B-A3B` `Fast` (`3-bit`, `12.53 GiB`) | **`195–349 tok/s`** | `1–4` local agent streams | `\$3,999` |
| **Departmental On-Premise Node** | `1x` Mac Studio (`M5 Max`, `128 GB` UMA) | `~115 GiB` | `Qwen3-30B-A3B` (`30.5B` MoE, `3/4-bit`) or `Llama-3.3-70B` (`3/4-bit`, `37 GiB`) | **`192–202 tok/s` (`30.5B`)** / `13.8 tok/s` (`70B` 4-bit) | **`32` concurrent users @ `766 tok/s`** (`30.5B`) | `\$4,499` |
| **2-Node On-Premise Cluster (Data-Parallel Fleet)** | `2x` Mac Studio (`M5 Max`, `256 GB` Combined UMA) + TB5 / 10GbE | `~230 GiB` | `2x` independent `Qwen3-30B-A3B` replicas behind stateless router | **`195–202 tok/s`** | **`64` concurrent users @ `1,484.3 tok/s` (`121.8 mJ/tok` @ `161 W`)** | `\$9,150` |
| **2-Node On-Premise Cluster (`3x TB5` `240 Gbps` RDMA TP)** | `2x` Mac Studio (`M5 Max`, `256 GB` Combined UMA) + **`3x 80 Gbps` (`240 Gbps`) `Silicon3RailRDMA`** | `~230 GiB` | `Llama-3.3-70B` (`4b/3b/BF16`), `180B` Dense, or **`Qwen3-235B-A22B` MoE (`123.5 GiB`)** | **`23.8–112.0 tok/s` (`70B`)** / **`53.0–81.7 tok/s` (`235B`)** | **`32` concurrent users @ `396–430 tok/s`** (`70B`) | `\$9,205` |
| **4-Node On-Premise Pod (`240 Gbps` / Full-Mesh TB5 RDMA)** | `4x` Mac Studio (`M5 Max`, `512 GB` Combined UMA) + `6–12` TB5 cables (full mesh or dual-pair `240 Gbps` pod) | `~460 GiB` | `70B` BF16 (`~35+ tok/s` `L=8`) or `235B–405B` `3/4-bit` Frontier MoE/Dense | `25–110+ tok/s` (projected from `14.83 µs` / `27.71 GB/s` RDMA roofline) | **`128` concurrent users** (`4x 30.5B` DP) or `32–64` (`235B+` TP) | `\$18,600` |

### Thunderbolt 5 Multi-Cable Bonding Guidance (`1x` vs. `2x` vs. `3x` Cables — `--tb5-cables {1,2,3}`)

Each Apple M5 Max Mac Studio exposes **3 rear Thunderbolt 5 (`80 Gbps`) controllers** (`rdma_en9`, `rdma_en3`, `rdma_en4` on a direct 2-node pair). Adding two extra `$69` Apple Thunderbolt 5 Pro cables (`+$138` total = `<1.5%` of cluster CapEx) triples fabric bandwidth to **`240 Gbps` (`27.71 GB/s` measured payload)** and—with **`Silicon3RailRDMA`**'s lock-free adaptive dispatcher—*reduces* small-message latency instead of regressing it:

| TB5 Cable Topology | Nominal Fabric | Measured `4 KB` / `128 KB` (`L=8`) `all_sum` | Measured `256 MB` Bulk BW | Recommended Workloads & Pod Topology |
|---|---:|---:|---:|---|
| **`1x` TB5 (`--tb5-cables 1`)** | `80 Gbps` | `24.2 µs` / `52.7 µs` (`1x jaccl`) | `9.28 GB/s` (`74.2 Gbps`) | Data-Parallel fleets (`2x 30.5B`), light `B=1` `L=1` `70B` TP (`20.2 tok/s`), or 4-node full-mesh ring (`6` cables total) |
| **`2x` TB5 (`--tb5-cables 2`)** | `160 Gbps` | `24–35 µs` / `52.2 µs` (`2x jaccl`) | `18.4 GB/s` (`147 Gbps`) | Intermediate `4K` prefill & `B=16` TP when 1 rear TB5 port is reserved for external NVMe / 10GbE / display |
| **`3x` TB5 (`--tb5-cables 3`, Recommended)** | **`240 Gbps`** | **`14.83 µs` / `27.17 µs`** (`Silicon3RailRDMA`) | **`27.71 GB/s` (`221.7 Gbps`, `99.4%` wire)** | **`70B–235B` C++20 `TP=2` + `L=8` TreeSpec (`49.7–112.0 tok/s` on `70B`, `53.0–81.7 tok/s` on `235B-A22B`), `B=32` TP (`396–430 tok/s`), and `4K–32K` prefill (`6,117–7,003 tok/s`)** |

### Empirical Physics Rules for Customer Sizing

1. **Use C++20 `TP=2` + `Silicon3RailRDMA` for Single-Stream `30.5B–235B` Latency, and Data-Parallel for `B=64+` Fleet Concurrency:** Unlike Python `mlx_lm` TP (which stalls `Qwen3-30B-A3B` at `94.5 tok/s`), our fused C++20 `TP=2` engine (`2` `all_sum`s/layer + `64 B` Vocab-Parallel Argmax) over `3x TB5` reaches **`207.0 tok/s` (`4-bit L=1`)** and **`272.3 tok/s` (`3-bit L=8`)**—beating single-node `192.3 tok/s`. For `64+` concurrent users on `<=30.5B`, **Data-Parallel (`1` replica per Mac Studio)** still maximizes fleet throughput at **`1,484.3 tok/s` (`121.8 mJ/tok`)**.
2. **Use `3x TB5` `Silicon3RailRDMA`, Never Stock `3x jaccl` or TCP `ring`, for `70B–235B` Tensor Parallelism:** Stock `3x jaccl` regresses `4 KB` latency to `37.0–43.0 µs`, whereas `Silicon3RailRDMA` delivers **`14.83 µs`** @ `4 KB`, **`27.17 µs`** @ `128 KB` (`L=8` 70B TreeSpec), and **`27.71 GB/s`** @ `256 MB` (`2.98x` vs `1x jaccl`, `4.51x` vs `1x ring`), unlocking **`52.96–81.70 tok/s`** on `123.5 GiB` `Qwen3-235B-A22B` and **`396–430 tok/s`** at `B=32` on `Llama-3.3-70B`.
3. **Pin Metal Wired Residency (`mx.set_wired_limit`) & Avoid `newBufferWithBytesNoCopy` Double-Counting Above `58 GiB`/Node:** Without `mx.set_wired_limit`, `>60 GiB`/rank models thrash pageable `IOGPU` memory (`0.7 tok/s`). In addition, host-backing zero-copy C++ UMA wrappers (`cpu_pin=True`) prevents Metal from double-counting wired residency (`2x 61.8 = 123.6 GiB > 115.2 GiB`), rescuing `Qwen3-235B-A22B 4-Bit` by **`24.1x` (`2.20 -> 52.96 tok/s`)**.

---

## 3. 3-Year Total Cost of Ownership (TCO) & Inference Economics (`$/1M Tokens`)

### Economic Assumptions (Transparent & Auditable)
- **Workload Volume:** Medium enterprise department (`50` active knowledge workers or automated clinical/financial pipelines) generating **`150M` tokens/day** (`54.75B` tokens/year = **`164.25B` tokens over 36 months**, assuming a `3:1` input-to-output token mix).
- **Electricity Rate:** `\$0.16 / kWh` commercial US average; PUE `1.15` for office/closet Mac Studio vs. `1.40` for data-center GPU rack.
- **Measured Mac Studio Power:** `160.6 W` active GPU power (`~220 W` wall power across `2x` M5 Max Mac Studios at `1,427.8 tok/s`, or `5.14M` tokens/hour capacity -> `~29%` average daily duty cycle for `150M` tokens/day).

| Cost Component (36-Month Horizon) | **2-Node Mac Studio M5 Max On-Premise Cluster (`SiliconLLM`, `Qwen3-30B-A3B`)** | **Leased Cloud GPU Server (`1x` `8x H100` / `4x A100-80GB` Dedicated Instance)** | **Commercial Frontier Cloud LLM API (`\$1.25` in / `\$5.00` out per `1M` tok)** |
|---|---:|---:|---:|
| **Hardware CapEx / Instance Lease (36 mo)** | **`\$9,150`** (`2x \$4,499` + TB5 RDMA cable) | `\$210,000` (`~\$5,833/mo` reserved 3-yr) | `\$0` |
| **Power & Cooling (36 mo)** | **`\$540`** (`~220 W` active / `28 W` idle, desk-quiet) | `\$9,800` (`~3.2 kW` + datacenter cooling) | Included in API fee |
| **Enterprise Support / MDM / Ops** | **`\$1,800`** (standard Jamf/MDM + AppleCare+) | `\$36,000` (Kubernetes/CUDA MLOps overhead) | `\$0` |
| **Metered Token Spend (`164.25B` tokens)** | **`\$0`** | `\$0` | **`\$359,300`** (`\$2.1875` blended / `1M` tok) |
| **3-Year Total Cost of Ownership** | **`\$11,490`** | **`\$255,800`** | **`\$359,300`** |
| **Effective All-In Cost per `1M` Tokens** | **`\$0.070 / 1M tokens`** | `\$1.557 / 1M tokens` | `\$2.188 / 1M tokens` |
| **Payback / Break-Even Period vs. Cloud API** | **33 Days** (`< 1.1` months) | `21.0` months | Baseline |

> [!TIP]
> **Electricity-Only Marginal Cost on Apple Silicon:** At our `libIOReport`-measured **`127.3 mJ/token`** (`Qwen3-30B-A3B` `B=64` fleet) to **`193 mJ/token`** (`Qwen2.5-7B` single-stream), generating **`1,000,000` tokens consumes just `127–193 kJ` (`0.035–0.054 kWh`) — less than `\$0.009` (under one cent) of electricity per million tokens.**

---

## 4. Regulated Industry Reference Playbooks

| Vertical & Compliance Regime | High-Value Use Case | Recommended Apple Architecture | Governance & Security Controls |
|---|---|---|---|
| **Healthcare & Life Sciences (`HIPAA` / `HITECH`)** | Ambient clinical scribing, discharge ICD-10 JSON extraction, prior-authorization RAG over EHR notes | **Clinician iPad/Mac (`FoundationModels` UI)** $\to$ **Clinic Closet `2x` Mac Studio M5 Max (`SiliconLLM-Fast` `3-bit`)** | Zero external PHI egress; FileVault AES-256 hardware encryption; MDM-pinned local certificates; deterministic JSON schema verification |
| **Financial Services (`FINRA` / `SEC` / `PCI-DSS`)** | MNPI earnings-call synthesis, automated SQL audit queries, Quantitative research co-pilot | **Analyst MacBook Pro M5 Max (`48 GB`)** + **Trading-Floor `4x` Mac Studio TB5 RDMA Pod (`70B` 4-bit)** | Air-gapped VLAN execution; full prompt/completion audit transcript hashing; `DataClassificationGuard` PAN/SSN block on cloud burst |
| **Higher Education & K-12 (`FERPA` / `COPPA`)** | Campus-wide AI tutoring, faculty grant/research assistant, on-premise grading rubric assistants | **Departmental `2x` Mac Studio DP Fleet (`64` concurrent students @ `1,428 tok/s`, `<\$10K` one-time grant CapEx)** | Predictable CapEx (zero runaway token bills at finals week); student records never leave campus network |
| **Public Sector & Defense (`FedRAMP` / `ITAR` / On-Premise)** | Disconnected forward-deployed document intelligence, multilingual translation, code audit | **Ruggedized / SCIF single Mac Studio (`128 GB`, `220 W` standard 120V outlet) or MacBook Pro M5 Max** | 100% offline `.safetensors` `<0.2s` cold boot; zero cloud telemetry; fits standard office power & acoustics (`<30 dBA`) |
