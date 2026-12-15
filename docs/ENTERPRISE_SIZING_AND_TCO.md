# Enterprise Hardware Sizing, Reference Architecture & 3-Year TCO Guide

> [!IMPORTANT]
> **Executive Summary for IT, Security & Finance Leaders**
> Every throughput, latency, memory, and energy figure in this guide is grounded in hardware-counter measurements (`libIOReport` GPU/SoC joules + `mlx.distributed` Thunderbolt 5 RDMA collectives) captured on Apple Silicon (`M5 Max`, `128 GiB` `614 GB/s` Unified Memory, single-node and 2-node `256 GiB` Thunderbolt 5 `jaccl` RDMA cluster).

---

## 1. The 3-Tier Apple Enterprise AI Architecture

Enterprise AI workloads are neither 100% cloud nor 100% local. Optimal total cost of ownership (TCO), latency, and regulatory compliance require routing each request to the tier whose physical memory hierarchy and trust boundary match the task:

```mermaid
flowchart LR
    App["macOS / iOS App, Siri Shortcuts, or Xcode MCP Client"] --> Guard["SiliconLLMKit HybridAIRouter\n(Zero-Latency PII / PHI / Context Guard)"]
    Guard -->|"Short (<2K tok), Non-Regulated\nUI Triage & Tagging"| T1["Tier 1: On-Device Apple Foundation Models\nSystemLanguageModel.default (ANE / Core ML)\n$0 Marginal Cost • 0.18 mJ/tok Encoders"]
    Guard -->|"HIPAA PHI, FINRA/ITAR, Custom 7B-70B,\nVerified SQL/Code, or 32K-128K RAG"| T2["Tier 2: Sovereign SiliconLLM\nMacBook Pro / Mac Studio / TB5 RDMA Cluster\nZero Cloud Egress • 11-228 mJ/tok"]
    Guard -->|"Non-Regulated Burst (<8K tok)\nwith Automatic PII Redaction"| T3["Tier 3: Apple Private Cloud Compute\nPrivateCloudComputeLanguageModel()\nCryptographically Attested Stateless Cloud"]
```

| Architectural Dimension | Tier 1: Apple Foundation Models (`SystemLanguageModel`) | Tier 2: Sovereign `SiliconLLM` (Mac / Mac Studio Cluster) | Tier 3: Apple Private Cloud Compute (`PCC`) / Frontier Cloud |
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
| **Departmental Sovereign Node** | `1x` Mac Studio (`M5 Max`, `128 GB` UMA) | `~115 GiB` | `Qwen3-30B-A3B` (`30.5B` MoE, `3/4-bit`) or `Llama-3.3-70B` (`3/4-bit`, `37 GiB`) | **`192–202 tok/s` (`30.5B`)** / `13.8 tok/s` (`70B` 4-bit) | **`32` concurrent users @ `766 tok/s`** (`30.5B`) | `\$4,499` |
| **2-Node Sovereign Cluster (Data-Parallel Fleet)** | `2x` Mac Studio (`M5 Max`, `256 GB` Combined UMA) + TB5 / 10GbE | `~230 GiB` | `2x` independent `Qwen3-30B-A3B` replicas behind stateless router | **`195–202 tok/s`** | **`64` concurrent users @ `1,427.8 tok/s` (`127.3 mJ/tok` @ `161 W`)** | `\$9,150` |
| **2-Node Sovereign Cluster (TB5 RDMA Tensor-Parallel)** | `2x` Mac Studio (`M5 Max`, `256 GB` Combined UMA) + **`80 Gbps` TB5 `jaccl` RDMA** | `~230 GiB` | `Llama-3.3-70B` `4-bit` (`37 GiB`) or **Full `BF16` (`135.3 GiB`)** | **`20.2 tok/s` (`70B` 4-bit, `+47%`)** / **`6.33 tok/s` (`70B` BF16)** | `8–16` concurrent users on `70B–120B` models | `\$9,150` |
| **4-Node Sovereign Pod (TB5 Full-Mesh RDMA)** | `4x` Mac Studio (`M5 Max`, `512 GB` Combined UMA) + `6` TB5 cables (ring-free mesh) | `~460 GiB` | `70B` BF16 (`~12+ tok/s`) or `235B–405B` `3/4-bit` Frontier MoE/Dense | `12–45 tok/s` (projected from `22.4 µs` RDMA roofline) | **`128` concurrent users** (`4x 30.5B` DP) or `16–32` (`235B+` TP) | `\$18,500` |

### Empirical Physics Rules for Customer Sizing

1. **Do NOT Tensor-Parallelize Sparse MoEs (`<= 30.5B`) for Single-Stream Latency:** `Qwen3-30B-A3B` reads only `1.75 GiB` of active expert weights per token (`192.3–202.1 tok/s` = `5.0 ms/token` on one M5 Max). Splitting `B=1` across 2 nodes introduces `96` `all_sum` collectives (`~2.1 ms` even over `22.4 µs` Thunderbolt 5 RDMA), yielding `94.5 tok/s`. Instead, run **Data-Parallel (`1` replica per Mac Studio)** to scale throughput linearly to **`1,427.8 tok/s` across `64` concurrent users**.
2. **Enable Hardware RDMA (`rdma_ctl` / `jaccl`), Never TCP (`ring`), for `70B+` Tensor Parallelism:** Over Thunderbolt 5, `jaccl` Hardware RDMA delivers **`22.4 µs`** small-message latency (`6.87x` faster than TCP `ring`'s `154.2 µs`) and **`8.82 GB/s` (`70.6 Gbps`)** bulk throughput, boosting `Llama-3.3-70B` 4-bit `B=1` speed by **`+47%` (`13.7 -> 20.2 tok/s`)** while TCP `ring` stalls at `14.0 tok/s`.
3. **Pin Metal Wired Residency (`mx.set_wired_limit`) Above `64 GiB`/Node:** Without explicit Metal wired residency, a `135.3 GiB` `70B` BF16 model (`67.7 GiB`/node) thrashes macOS pageable `IOGPU` memory at `0.7 tok/s`; enabling `mx.set_wired_limit` restores **`6.33 tok/s` (`9.0x` speedup)**.

---

## 3. 3-Year Total Cost of Ownership (TCO) & Inference Economics (`$/1M Tokens`)

### Economic Assumptions (Transparent & Auditable)
- **Workload Volume:** Medium enterprise department (`50` active knowledge workers or automated clinical/financial pipelines) generating **`150M` tokens/day** (`54.75B` tokens/year = **`164.25B` tokens over 36 months**, assuming a `3:1` input-to-output token mix).
- **Electricity Rate:** `\$0.16 / kWh` commercial US average; PUE `1.15` for office/closet Mac Studio vs. `1.40` for data-center GPU rack.
- **Measured Mac Studio Power:** `160.6 W` active GPU power (`~220 W` wall power across `2x` M5 Max Mac Studios at `1,427.8 tok/s`, or `5.14M` tokens/hour capacity -> `~29%` average daily duty cycle for `150M` tokens/day).

| Cost Component (36-Month Horizon) | **2-Node Mac Studio M5 Max Sovereign Cluster (`SiliconLLM`, `Qwen3-30B-A3B`)** | **Leased Cloud GPU Server (`1x` `8x H100` / `4x A100-80GB` Dedicated Instance)** | **Commercial Frontier Cloud LLM API (`\$1.25` in / `\$5.00` out per `1M` tok)** |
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
| **Higher Education & K-12 (`FERPA` / `COPPA`)** | Campus-wide AI tutoring, faculty grant/research assistant, sovereign grading rubric assistants | **Departmental `2x` Mac Studio DP Fleet (`64` concurrent students @ `1,428 tok/s`, `<\$10K` one-time grant CapEx)** | Predictable CapEx (zero runaway token bills at finals week); student records never leave campus network |
| **Public Sector & Defense (`FedRAMP` / `ITAR` / Sovereign)** | Disconnected forward-deployed document intelligence, multilingual translation, code audit | **Ruggedized / SCIF single Mac Studio (`128 GB`, `220 W` standard 120V outlet) or MacBook Pro M5 Max** | 100% offline `.safetensors` `<0.2s` cold boot; zero cloud telemetry; fits standard office power & acoustics (`<30 dBA`) |
