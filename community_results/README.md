# SiliconLLM Crowdsourced Apple Silicon & Cluster Benchmarks

Help optimize **SiliconLLM** for every Apple Silicon chip (`M1 / M2 / M3 / M4 / M5` — Base, Pro, Max, Ultra, `8 GiB` to `512 GiB` UMA) and multi-Mac cluster (Thunderbolt 4/5 IP, Thunderbolt 5 RDMA, or 1G/10G Ethernet)!

Running one command profiles your Mac's empirical DRAM & SLC bandwidth, FP16/4-bit compute roofline, Metal dispatch floor, DVFS wake latency, `libIOReport` energy/W/MHz telemetry, and auto-tiered LLM throughput — then scrubs 100% of PII before generating a ready-to-submit GitHub Issue or Pull Request.

---

## 30-Second Quickstart

### 1. Clone the repository
```sh
git clone https://github.com/DevinWatson/silicon-llm.git
cd silicon-llm
```

### 2. Run ONE command

**Fast 60-second run + submit via GitHub Issue:**
```sh
./crowd_bench.sh --quick --submit-issue
```

**Full auto-tiered run (adapts automatically to your Mac's RAM) + submit via GitHub Issue or PR:**
```sh
./crowd_bench.sh --submit-issue
# or open a Pull Request directly into community_results/submissions/:
./crowd_bench.sh --submit-pr
```

**Compare against locally installed `ollama` or `llama-bench`:**
```sh
./crowd_bench.sh --compare-installed --submit-issue
```

**Capture full sanitized `vmmap`/`footprint` memory dumps & `20 ms` power/clock time-series:**
```sh
./crowd_bench.sh --quick --dump-memory --submit-issue
```

**Deep Forensics Profile (adds live 1 ms CPU `sample` hot symbols + `xctrace` Metal System Trace):**
```sh
./crowd_bench.sh --quick --deep-profile --submit-issue
```

**Multi-Mac Cluster (Thunderbolt 4/5 IP, TB5 RDMA, or LAN Ethernet):**
```sh
./crowd_bench.sh --cluster mini2.local,mini3.local --submit-pr
```

**Preview your hardware fingerprint & planned model matrix without running models:**
```sh
./crowd_bench.sh --dry-run
```

> **Tip:** If you have the GitHub CLI (`gh`) installed and logged in, `--submit-issue` and `--submit-pr` submit automatically. If not, `--submit-issue` copies the sanitized Markdown report to your clipboard (`pbcopy`) and prints (or with `--open-browser`, opens) a pre-populated GitHub Issue URL.

---

## Auto-Tiered RAM-Safe Model Matrix

`crowd_bench.sh` automatically selects ungated public MLX 4-bit checkpoints sized safely for your Mac's Unified Memory (never triggering swap):

| Tier | UMA Range | Models & Workloads |
|---|---|---|
| `tiny` | `<= 12 GiB` (or `--quick`) | `Qwen3-0.6B-4bit`, `Llama-3.2-1B-Instruct-4bit` |
| `small` | `16 – 28 GiB` | `tiny` + `Qwen2.5-7B-Instruct-4bit` + `C=1,8` Paged-Radix RAG |
| `medium` | `32 – 56 GiB` | `small` + `Qwen3-30B-A3B-4bit` MoE + `C=1,8,16` Paged-Radix RAG |
| `large` | `>= 64 GiB` (or `--cluster`) | `medium` + `C=32` RAG (and `Llama-3.3-70B-Instruct-4bit` when `--full`) |

---

## What Metrics Are Collected?

1. **Hardware & Toolchain Fingerprint (100% Sanitized):**
   - Chip model (`M1..M5` Base/Pro/Max/Ultra), P-core & E-core counts, L1d/L2 cache sizes, GPU core count, Metal GPU family & Metal 4 / NAX support, ANE presence, macOS version/build, Clang/Metal toolchain version, MLX version, total UMA GiB, `iogpu.wired_limit_mb`, AC vs Battery power state, thermal state, and native `.dylib` build flags.
2. **Empirical Silicon Roofline Micro-Profile (`<3s`):**
   - Empirical DRAM streaming bandwidth (`GB/s`)
   - Empirical SLC hot working-set bandwidth (`GB/s`) & SLC multiplier
   - Empirical FP16 GEMM & 4-bit `quantized_matmul` peak TFLOPS -> chip Ridge Point (`FLOPs/byte`)
   - Metal dispatch floor (`µs/dispatch`) & DVFS idle wake latency (`µs`, 10 ms vs 0 ms sleep)
   - Idle vs Load `libIOReport` GPU / ANE / CPU / Package Watts & Peak GPU MHz
3. **Model Throughput, Deep Hardware Telemetry, Memory Dumps & Actionable Bottleneck Diagnosis:**
   - Prefill & decode `tok/s`, `TTFT`, `ITL p50/p95/p99/max`, `peak_rss_mib`, `swapouts_delta`, `gpu_watts`, `gpu_mj_per_tok`, `package_mj_per_tok`, and `output_sha256_prefix` (cross-chip M1–M5 bit-exactness).
   - Expanded zero-sudo `libIOReport` channels: `GPU_CLTM` thermal throttle `%`, `AFR` Apple Fabric Ring `%`, `gpu_pstates_pct`, `gpu_min_freq_mhz` / `gpu_p10_freq_mhz`, `CS Throttler` counters, `IOAccelerator` `alloc`/`in_use`/`driver`/`recoveryCount`, and `CPU Stats` per-cluster residency.
   - Mach `rusage_info_v6` (`phys_footprint_peak_mib`, `neural_footprint_peak_mib`, `cpu_ipc`, `pcore_ipc`, `disk_read_mib_delta`), full `vm_stat` WKdm compressor deltas (`compressions_delta`/`decompressions_delta`), MLX Metal allocator snapshot (`active/peak/cache MiB`), and sanitized `vmmap -summary` / `footprint` region breakdown.
   - Automatic roofline & forensics tags: `DRAM_ROOFLINE_BOUND`, `DVFS_THROTTLED`, `DISPATCH_GAP_LOW_RESIDENCY`, `SWAP_PRESSURE`, `WKDM_MEMORY_COMPRESSION_ACTIVE`, `CLTM_THERMAL_THROTTLE`, `COLD_DISK_PAGEIN`, `METAL_CACHE_FRAGMENTATION`, `IOACCEL_RECOVERY_DETECTED`, `PREFILL_COMPUTE_GAP`.

---

## Zero-PII Privacy Guarantee

Before writing any `.json` or `.md` report or submitting an Issue/PR, `benchmarks/community_bench.py` runs both a recursive scrubber and a strict post-scrub regex audit that **aborts submission** if any of the following are detected:
- Your macOS username (`getpass.getuser()`) or `/Users/<username>` home paths
- Your machine hostname (`socket.gethostname()`) or cluster peer hostnames (rewritten to `node_0`, `node_1`, ...)
- Private/LAN/link-local IPv4 addresses (`192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`, `169.254.x.x`)
- Hardware MAC addresses or Apple hardware serial numbers

Every PR touching `community_results/submissions/` is also automatically checked by `.github/workflows/validate_community_bench.yml`.

---

## Maintainer Aggregation & Leaderboard

To validate all submissions, mine top optimization opportunities across chips, and regenerate `community_results/LEADERBOARD.md`:
```sh
python3 benchmarks/aggregate_community.py
# Or ingest a JSON block directly from a downloaded GitHub Issue body:
python3 benchmarks/aggregate_community.py --from-issue-md issue_body.md
# CI validation mode (schema + zero-PII audit only):
python3 benchmarks/aggregate_community.py --validate-only
```
