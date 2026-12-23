"""Canonical 26-Model Competitor Head-to-Head Catalog & Resumable Downloader.

Maps every one of the 26 user-requested Hugging Face models (plus existing SiliconLLM
flagship baselines) to exact, verified, ungated MLX 4-bit, GGUF Q4_K_M/UD-Q4/Ternary,
and Mirai (`uzu`) checkpoints so all 10 engines benchmark apples-to-apples on identical
hardware with full provenance and zero repo bloat.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

CACHE_ROOT = Path.home() / ".cache" / "huggingface" / "competitor_bench_models"
EXISTING_CACHE = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"

# Exact manifest of all 26 user-requested models + 2 explicitly documented blocked repos
USER_26_CATALOG: list[dict[str, Any]] = [
    # ── Tier 1: Core Dense / Small / Mid / MoE / Hybrid / Ternary / Diffusion (1N M5 Max, 1N M5 Pro, 2x Pro, 2x Max) ──
    {
        "id": "llama3-8b",
        "official_id": "meta-llama/Meta-Llama-3-8B-Instruct",
        "access": "ungated_mirror",
        "access_note": "Official Meta repo requires manual HF gate; using public ungated 4-bit MLX & Q4_K_M GGUF mirrors.",
        "tier": "core",
        "family": "dense_8b",
        "arch": "llama",
        "mlx": {"repo": "mlx-community/Meta-Llama-3-8B-Instruct-4bit", "est_gb": 5.3},
        "gguf": {"repo": "MaziyarPanahi/Meta-Llama-3-8B-Instruct-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 4.9},
        "ollama_tag": "llama3:8b",
    },
    {
        "id": "llama31-8b",
        "official_id": "meta-llama/Llama-3.1-8B-Instruct",
        "access": "ungated_mirror",
        "access_note": "Official Meta repo requires manual HF gate; using public ungated 4-bit MLX & Q4_K_M GGUF mirrors.",
        "tier": "core",
        "family": "dense_8b",
        "arch": "llama",
        "mlx": {"repo": "mlx-community/Llama-3.1-8B-Instruct-4bit", "est_gb": 4.5},
        "gguf": {"repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 4.9},
        "ollama_tag": "llama3.1:8b",
    },
    {
        "id": "phi4-14b",
        "official_id": "microsoft/phi-4",
        "access": "public",
        "tier": "core",
        "family": "dense_14b",
        "arch": "phi3",
        "mlx": {"repo": "mlx-community/phi-4-4bit", "est_gb": 8.3},
        "gguf": {"repo": "bartowski/phi-4-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 9.1},
        "ollama_tag": "phi4:14b",
    },
    {
        "id": "nanbeige43-3b",
        "official_id": "Nanbeige/Nanbeige4.3-3B",
        "access": "public",
        "tier": "core",
        "family": "dense_3b",
        "arch": "nanbeige",
        "mlx": {"convert_from": "Nanbeige/Nanbeige4.3-3B", "bits": 4, "est_gb": 2.2},
        "gguf": {"repo": "Nanbeige/Nanbeige4.3-3B-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf", "*Q8_0.gguf"], "est_gb": 2.8},
    },
    {
        "id": "loyal-6gb",
        "official_id": "LoyalAI/loyal-6gb",
        "access": "public",
        "tier": "core",
        "family": "small_custom",
        "arch": "custom_gguf",
        "mlx": {"repo": "netprojects/Loyal-6GB-MLX", "est_gb": 8.3},
        "gguf": {"repo": "LoyalAI/loyal-6gb", "patterns": ["loyal-6gb.gguf"], "est_gb": 6.2},
    },
    {
        "id": "cellgemma-e4b",
        "official_id": "google/cellgemma-e4b",
        "access": "public",
        "tier": "core",
        "family": "dense_bio_gemma4",
        "arch": "gemma4_text",
        "mlx": {"repo": "galinilin/cellgemma-e4b-MLX-8bit", "est_gb": 8.2},
        "gguf": {"repo": "galinilin/cellgemma-e4b-GGUF", "patterns": ["*Q4_K_M.gguf", "*Q8_0.gguf"], "est_gb": 8.6},
        "mtp": {"repo": "unsloth/gemma-4-E4B-it-qat-GGUF", "patterns": ["MTP/mtp-gemma-4-E4B-it-Q4_0.gguf"], "est_gb": 0.06},
    },
    {
        "id": "gemma4-e2b",
        "official_id": "google/gemma-4-E2B-it",
        "access": "public",
        "tier": "core",
        "family": "edge_multimodal_2b",
        "arch": "gemma4",
        "mlx": {"repo": "mlx-community/gemma-4-e2b-it-4bit", "est_gb": 3.55},
        "gguf": {"repo": "unsloth/gemma-4-E2B-it-qat-GGUF", "patterns": ["gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf"], "est_gb": 2.62},
        "mtp": {"repo": "unsloth/gemma-4-E2B-it-qat-GGUF", "patterns": ["MTP/mtp-gemma-4-E2B-it-Q4_0.gguf"], "est_gb": 0.06},
        "litert": {"repo": "litert-community/gemma-4-E2B-it-litert-lm", "patterns": ["gemma-4-E2B-it-gpu.litertlm"], "est_gb": 2.39},
        "litert_npu": {"repo": "litert-community/gemma-4-E2B-it-litert-lm", "patterns": ["gemma-4-E2B-it_coreai_4k.litertlm"], "est_gb": 3.19},
    },
    {
        "id": "smolswarm-9b",
        "official_id": "HuggingFaceSwarms/SmolSwarm-9B",
        "access": "public",
        "tier": "core",
        "family": "dense_9b",
        "arch": "qwen3_5",
        "mlx": {"convert_from": "HuggingFaceSwarms/SmolSwarm-9B", "bits": 4, "est_gb": 5.5},
        "gguf": {"repo": "HuggingFaceSwarms/SmolSwarm-9B-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf"], "est_gb": 5.7},
    },
    {
        "id": "bienenelfe-mini",
        "official_id": "Aleph-Alpha/Bienenelfe-Mini",
        "access": "public",
        "tier": "core",
        "family": "dense_6b",
        "arch": "bienenelfe1",
        "mlx": {"repo": "tobiasoberrauch/bienenelfe-mini-mlx-q4", "est_gb": 6.8},
        "gguf": {"repo": "Aleph-Alpha/Bienenelfe-Mini-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf", "*.gguf"], "est_gb": 8.0},
    },
    {
        "id": "zaya15-8b-diffusion",
        "official_id": "Zyphra/ZAYA1.5-8B-Diffusion",
        "access": "public",
        "access_note": "Discrete Diffusion LM (non-autoregressive architecture).",
        "tier": "core",
        "family": "diffusion_8b",
        "arch": "zaya",
        "mlx": None,
        "gguf": {"repo": "Zyphra/ZAYA1.5-8B-Diffusion-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf", "*.gguf"], "est_gb": 5.6},
    },
    {
        "id": "relic-y2k-20b",
        "official_id": "GeneralReasoning/Relic-Y2K-20B-Chat",
        "access": "public",
        "tier": "core",
        "family": "dense_20b",
        "arch": "qwen3",
        "mlx": {"repo": "mlx-community/Relic-Y2K-20B-Chat-4bit", "est_gb": 11.5},
        "gguf": {"repo": "ngxson/Relic-Y2K-20B-Chat-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf"], "est_gb": 15.0},
    },
    {
        "id": "sabi-noema-15",
        "official_id": "sabicap/sabi-noema-1.5",
        "access": "public",
        "tier": "core",
        "family": "dense_27b",
        "arch": "qwen3_5",
        "mlx": {"repo": "MrKingLollipop/Sabi-Noema-1.5-MLX-4bit", "est_gb": 15.2},
        "gguf": {"repo": "sabicap/sabi-noema-1.5-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf"], "est_gb": 16.6},
    },
    {
        "id": "ternary-bonsai-27b",
        "official_id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "access": "public",
        "tier": "core",
        "family": "ternary_27b",
        "arch": "prism_hadamard_qwen35",
        "mlx": {"repo": "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit", "est_gb": 8.9},
        "gguf": {"repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "patterns": ["Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "Ternary-Bonsai-2.5-27B-PQ2_0.gguf"], "est_gb": 6.0},
    },
    {
        "id": "gemma4-31b",
        "official_id": "google/gemma-4-31B-it",
        "access": "public",
        "tier": "core",
        "family": "dense_31b",
        "arch": "gemma4",
        "mlx": {"repo": "lmstudio-community/gemma-4-31B-it-MLX-4bit", "est_gb": 18.4},
        "gguf": {"repo": "unsloth/gemma-4-31B-it-GGUF", "patterns": ["*UD-Q4_K_XL.gguf", "*Q4_K_M.gguf"], "est_gb": 18.3},
        "mtp": {"repo": "unsloth/gemma-4-31B-it-qat-GGUF", "patterns": ["MTP/mtp-gemma-4-31B-it-Q4_0.gguf"], "est_gb": 0.27},
        "litert": {"repo": "litert-community/gemma-4-31B-it-litert-lm", "patterns": ["gemma-4-31B-it-gpu.litertlm"], "est_gb": 20.13},
    },
    {
        "id": "minicpm5-15b-a25b",
        "official_id": "openbmb/MiniCPM5-15B-A2.5B",
        "access": "public",
        "tier": "core",
        "family": "moe_15b",
        "arch": "minicpm5_moe",
        "mlx": {"repo": "openbmb/MiniCPM5-15B-A2.5B-MLX", "est_gb": 9.2},
        "gguf": {"repo": "openbmb/MiniCPM5-15B-A2.5B-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf", "*.gguf"], "est_gb": 9.1},
    },
    {
        "id": "pack-of-pups",
        "official_id": "LoyalAI/Pack-of-Pups",
        "access": "public",
        "tier": "core",
        "family": "moe_small",
        "arch": "qwen4_moe",
        "mlx": None,
        "gguf": {"repo": "mehmetmilly/Pack-of-Pups-Mac-GGUF", "patterns": ["*Q4_K_M.gguf", "*Q4*.gguf", "*.gguf"], "est_gb": 17.1},
    },
    {
        "id": "muse-glimmer-30b",
        "official_id": "meta-models/Muse-Glimmer-1.5-30B",
        "access": "public",
        "tier": "core",
        "family": "moe_30b",
        "arch": "muse_glimmer",
        "mlx": {"repo": "lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit", "est_gb": 17.4},
        "gguf": {"repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF", "patterns": ["Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"], "est_gb": 15.7},
        "mirai": {"repo": "trymirai/Muse-Glimmer-30B-M", "est_gb": 18.0},
    },
    {
        "id": "nemotron-cascade-30b",
        "official_id": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        "access": "public",
        "tier": "core",
        "family": "hybrid_moe_30b",
        "arch": "nemotron_h",
        "mlx": {"repo": "dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-8bit", "est_gb": 33.6},
        "gguf": {"repo": "Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF", "patterns": ["*Q4_K_M.gguf", "*Q4*.gguf", "*.gguf"], "est_gb": 24.5},
    },
    {
        "id": "nemotron-lightning-30b",
        "official_id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "access": "public",
        "tier": "core",
        "family": "hybrid_moe_30b",
        "arch": "nemotron_h",
        "mlx": {"repo": "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit", "est_gb": 18.5},
        "gguf": {"repo": "ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf"], "est_gb": 18.9},
    },
    {
        "id": "qwen4-35b-a3b",
        "official_id": "Qwen/Qwen4-35B-A3B",
        "access": "public",
        "tier": "core",
        "family": "moe_35b",
        "arch": "qwen4_moe",
        "mlx": {"repo": "mlx-community/Qwen4-35B-A3B-4bit", "est_gb": 32.2},
        "gguf": {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "patterns": ["UD-Q4_K_M/*.gguf"], "est_gb": 35.2},
        "mirai": {"repo": "trymirai/Qwen4-35B-A3B-M", "est_gb": 22.0},
    },
    {
        "id": "flint",
        "official_id": "RecursiveSI/flint",
        "access": "public",
        "tier": "core",
        "family": "dense_40b",
        "arch": "flint",
        "mlx": None,
        "gguf": {"repo": "ggml-org/Flint-v1.1-GGUF", "patterns": ["*Q4_K_M.gguf", "*q4_k_m.gguf"], "est_gb": 23.4},
        "mirai": {"repo": "trymirai/Flint-S", "est_gb": 16.0},
    },
    {
        "id": "nemochonk-95b-a7b",
        "official_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "access": "public",
        "tier": "core",
        "family": "frontier_moe_95b",
        "arch": "mistral4",
        "mlx": {"repo": "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp", "est_gb": 58.5},
        "gguf": {"repo": "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "patterns": ["UD-Q4_K_XL/*.gguf"], "est_gb": 53.4},
    },
    # ── Wave 3 Community & Frontier MLX Additions (Single-Node 128 GiB -> 4N 352 GiB -> >500 GB NVMe) ──
    {
        "id": "qwen38-27b",
        "official_id": "Qwen/Qwen3.8-27B",
        "access": "public",
        "tier": "core",
        "family": "dense_27b",
        "arch": "qwen3_5",
        "mlx": {"repo": "mlx-community/Qwen3.8-27B-4bit", "est_gb": 16.1},
        "gguf": None,
    },
    {
        "id": "gemma4-26b-a4b",
        "official_id": "google/gemma-4-26B-A4B-it",
        "access": "public",
        "tier": "core",
        "family": "moe_26b",
        "arch": "gemma4",
        "mlx": {"repo": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit", "est_gb": 15.7},
        "gguf": None,
        "mtp": {"repo": "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "patterns": ["MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf"], "est_gb": 0.25},
        "litert": {"repo": "litert-community/gemma-4-26B-A4B-it-litert-lm", "patterns": ["gemma-4-26B-A4B-it-gpu.litertlm"], "est_gb": 16.66},
    },
    {
        "id": "gpt-oss-20b",
        "official_id": "openai/gpt-oss-20b",
        "access": "public",
        "tier": "core",
        "family": "moe_20b_mxfp4",
        "arch": "gpt_oss",
        "mlx": {"repo": "mlx-community/gpt-oss-20b-MXFP4-Q8", "est_gb": 12.1},
        "gguf": None,
    },
    {
        "id": "qwen35-122b-a10b",
        "official_id": "Qwen/Qwen3.5-122B-A10B",
        "access": "public",
        "tier": "core",
        "family": "moe_122b_hybrid",
        "arch": "qwen3_5_moe",
        "mlx": {"repo": "mlx-community/Qwen3.5-122B-A10B-4bit", "est_gb": 69.6},
        "gguf": None,
    },
    {
        "id": "gpt-oss-120b",
        "official_id": "openai/gpt-oss-120b",
        "access": "public",
        "tier": "core",
        "family": "moe_120b_mxfp4",
        "arch": "gpt_oss",
        "mlx": {"repo": "lmstudio-community/gpt-oss-120b-MLX-8bit", "est_gb": 124.2},
        "gguf": None,
    },
    # ── Thinking Machines Inkling-2 Collection (4 models: 2 Core Loop + 2 Frontier MoE) ──
    {
        "id": "inkling2-mini",
        "official_id": "thinkingmachines/Inkling-2-Mini",
        "access": "public",
        "tier": "core",
        "family": "loop_moe_mini",
        "arch": "inkling2_loop",
        "mlx": {"repo": "lmstudio-community/Inkling-2-Mini-MLX-4bit", "est_gb": 17.3},
        "gguf": {"repo": "unsloth/Inkling-2-Mini-GGUF", "patterns": ["Inkling-2-Mini-UD-Q4_K_M.gguf"], "est_gb": 16.6},
    },
    {
        "id": "inkling2-mini-base",
        "official_id": "thinkingmachines/Inkling-2-Mini-Base",
        "access": "public",
        "tier": "core",
        "family": "loop_moe_mini",
        "arch": "inkling2_loop",
        "mlx": {"repo": "pratikgx/Inkling-2-Mini-Base-MLX-4bit", "est_gb": 17.3},
        "gguf": {"repo": "bartowski/Inkling-2-Mini-Base-GGUF", "patterns": ["*Q4_K_M.gguf", "*IQ4_XS.gguf"], "est_gb": 15.1},
    },
    # ── Tier 2: Multi-Node Cluster Frontier Giants (2x M5 Max 256 GiB & 4-Node 352 GiB) ──
    {
        "id": "inkling2-small",
        "official_id": "thinkingmachines/Inkling-2-Small",
        "access": "public",
        "access_note": "Official weights are 393.5 GB (exceeds 352 GiB 4-node UMA); using mlx-community/Inkling-2-Small-oQ4e (318.1 GiB, shardable) & Unsloth UD-IQ1_M GGUF (178.6 GB) to fit live 4-node cluster.",
        "tier": "frontier",
        "family": "frontier_inkling2_small",
        "arch": "inkling2",
        "mlx": {"repo": "mlx-community/Inkling-2-Small-oQ4e", "est_gb": 341.5},
        "gguf": {"repo": "unsloth/Inkling-2-Small-GGUF", "patterns": ["UD-IQ1_M/*.gguf"], "est_gb": 178.6},
    },
    {
        "id": "inkling2-small-mxfp8",
        "official_id": "thinkingmachines/Inkling-2-Small-MXFP8",
        "access": "exceeds_cluster_uma",
        "access_note": "Raw MXFP8 weights are 622.83 GB, exceeding total 352 GiB 4-node Apple M5 cluster UMA; no smaller MXFP8 quant exists (covered via Inkling-2-Small UD-IQ1_M).",
        "tier": "frontier_raw",
        "family": "frontier_inkling2_mxfp8",
        "arch": "inkling2",
        "mlx": None,
        "gguf": None,
    },
    {
        "id": "hydra-1-flash",
        "official_id": "perplexity-ai/hydra-1-flash",
        "access": "public",
        "tier": "frontier",
        "family": "frontier_moe_300b",
        "arch": "glm5_next",
        "mlx": {"repo": "Xylolabs/hydra-1-flash-MLX-4bit", "est_gb": 182.0},
        "gguf": {"repo": "Xylolabs/hydra-1-flash-GGUF", "patterns": ["IQ4_XS/*.gguf"], "est_gb": 153.7},
    },
    {
        "id": "deepseek-v41-flash",
        "official_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "access": "public",
        "access_note": "Official FP8 weights are 510.3 GB (exceeds 352 GiB 4-node RAM); using 201.4 GiB MLX-256GB (core affine weights, engram tables skipped) & Unsloth UD-IQ1_M (250.4 GB) to fit live 2x Max / 4-node 352 GiB UMA.",
        "tier": "frontier",
        "family": "frontier_moe_500b",
        "arch": "deepseek_v41",
        "mlx": {"repo": "botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB", "ignore_patterns": ["engram/*", "engram/**"], "est_gb": 216.3},
        "gguf": {"repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "patterns": ["UD-IQ1_M/*.gguf"], "est_gb": 250.4},
    },
    {
        "id": "intellect-4",
        "official_id": "PrimeIntellect/INTELLECT-4",
        "access": "public_no_quant",
        "access_note": "296.3 GB raw deepseek_v4 repo; no public MLX 4-bit or GGUF quant uploaded yet.",
        "tier": "frontier_raw",
        "family": "frontier_moe_300b",
        "arch": "deepseek_v4",
        "mlx": None,
        "gguf": None,
    },
    {
        "id": "minimax-m25",
        "official_id": "MiniMaxAI/MiniMax-M2.5",
        "access": "public",
        "tier": "frontier",
        "family": "frontier_moe_minimax",
        "arch": "minimax_m2",
        "mlx": {"repo": "lmstudio-community/MiniMax-M2.5-MLX-4bit", "est_gb": 128.6},
        "gguf": None,
    },
    {
        "id": "qwen35-397b-a17b",
        "official_id": "Qwen/Qwen3.5-397B-A17B",
        "access": "public",
        "tier": "frontier",
        "family": "frontier_moe_397b",
        "arch": "qwen3_5_moe",
        "mlx": {"repo": "mlx-community/Qwen3.5-397B-A17B-nvfp4", "est_gb": 223.0},
        "gguf": None,
    },
    {
        "id": "nemochonk-422b-a24b",
        "official_id": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "access": "public",
        "tier": "frontier",
        "family": "frontier_moe_422b",
        "arch": "mistral_large5",
        "mlx": {"repo": "mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp", "est_gb": 242.9},
        "gguf": None,
    },
    {
        "id": "qwen3-coder-480b",
        "official_id": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
        "access": "public",
        "tier": "frontier",
        "family": "frontier_moe_480b",
        "arch": "qwen3_moe",
        "mlx": {"repo": "lmstudio-community/Qwen3-Coder-480B-A35B-Instruct-MLX-4bit", "est_gb": 270.2},
        "gguf": None,
    },
    {
        "id": "kimi-k25",
        "official_id": "moonshotai/Kimi-K2.5",
        "access": "public",
        "access_note": "612.5 GiB frontier MoE exceeding 352 GiB 4-node UMA — primary live weight target for MTLIOCommandQueue + SpecMD 3-tier NVMe streaming.",
        "tier": "frontier",
        "family": "frontier_moe_kimi",
        "arch": "kimi_k25",
        "mlx": {"repo": "mlx-community/Kimi-K2.5", "est_gb": 657.7},
        "gguf": None,
    },
    # ── Explicitly Documented Blocked / Empty Models (2 of 26) ──
    {
        "id": "olmo-72b-a4b",
        "official_id": "allenai/Olmo-Research-Preview-72B-A4B-Base",
        "access": "blocked_gated",
        "access_note": "Manual Hugging Face gate (145.2 GB); no public ungated MLX or GGUF mirror.",
        "tier": "blocked",
        "family": "moe_72b",
        "arch": "olmo3moe",
        "mlx": None,
        "gguf": None,
    },
    {
        "id": "viridian-1-8b",
        "official_id": "ai-forever/Viridian-1-8B-Preview",
        "access": "blocked_empty",
        "access_note": "0.00 GB weights in Hugging Face repo (contains only README.md, datamix.md, logo.png).",
        "tier": "blocked",
        "family": "empty",
        "arch": "none",
        "mlx": None,
        "gguf": None,
    },
]

# Existing cached SiliconLLM flagship models + matching GGUFs for direct apples-to-apples cross-engine checks
FLAGSHIP_CROSSCHECK: list[dict[str, Any]] = [
    {
        "id": "qwen3-0.6b",
        "official_id": "Qwen/Qwen3-0.6B",
        "tier": "flagship",
        "family": "dense_0.6b",
        "arch": "qwen3",
        "mlx_local": str(EXISTING_CACHE / "Qwen3-0.6B-4bit"),
        "gguf": {"repo": "unsloth/Qwen3-0.6B-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 0.4},
        "litert": {"repo": "litert-community/Qwen3-0.6B", "patterns": ["Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm"], "est_gb": 0.34},
    },
    {
        "id": "llama32-1b",
        "official_id": "meta-llama/Llama-3.2-1B-Instruct",
        "tier": "flagship",
        "family": "dense_1b",
        "arch": "llama",
        "mlx_local": str(EXISTING_CACHE / "Llama-3.2-1B-Instruct-4bit"),
        "gguf": {"repo": "bartowski/Llama-3.2-1B-Instruct-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 0.8},
    },
    {
        "id": "qwen25-7b",
        "official_id": "Qwen/Qwen2.5-7B-Instruct",
        "tier": "flagship",
        "family": "dense_7b",
        "arch": "qwen2",
        "mlx_local": str(EXISTING_CACHE / "Qwen2.5-7B-Instruct-4bit"),
        "gguf": {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 4.7},
    },
    {
        "id": "qwen3-30b-a3b",
        "official_id": "Qwen/Qwen3-30B-A3B",
        "tier": "flagship",
        "family": "moe_30b",
        "arch": "qwen3_moe",
        "mlx_local": str(EXISTING_CACHE / "Qwen3-30B-A3B-4bit"),
        "gguf": {"repo": "unsloth/Qwen3-30B-A3B-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 18.6},
    },
    {
        "id": "llama33-70b",
        "official_id": "meta-llama/Llama-3.3-70B-Instruct",
        "tier": "flagship",
        "family": "dense_70b",
        "arch": "llama",
        "mlx_local": str(EXISTING_CACHE / "Llama-3.3-70B-Instruct-4bit"),
        "gguf": {"repo": "bartowski/Llama-3.3-70B-Instruct-GGUF", "patterns": ["*Q4_K_M.gguf"], "est_gb": 42.5},
    },
]


BENCHMARK_LOCK_PATH = Path("/tmp/silicon_benchmark_active.lock")


def _load_hf_token_from_dotenv() -> bool:
    """Safely load HF_TOKEN from environment or ~/.env into os.environ without ever printing its value."""
    if os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])
        return True
    for cand in (Path.home() / ".env", Path(__file__).resolve().parent.parent / ".env"):
        if not cand.exists():
            continue
        try:
            for raw_line in cand.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if line.startswith("HF_TOKEN=") or line.startswith("HUGGING_FACE_HUB_TOKEN="):
                    val = line.split("=", 1)[1].strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1]
                    if val:
                        os.environ["HF_TOKEN"] = val
                        os.environ["HUGGING_FACE_HUB_TOKEN"] = val
                        return True
        except Exception:
            pass
    for tok_file in (Path.home() / ".cache" / "huggingface" / "token", Path.home() / ".huggingface" / "token"):
        if tok_file.exists():
            try:
                val = tok_file.read_text(encoding="utf-8").strip()
                if val:
                    os.environ["HF_TOKEN"] = val
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = val
                    return True
            except Exception:
                pass
    return False


def wait_while_benchmark_active(poll_sec: float = 10.0) -> None:
    """Cooperative pause: yield between downloads/TB5 transfers whenever an H2H benchmark lock is active."""
    logged = False
    while BENCHMARK_LOCK_PATH.exists():
        try:
            meta = json.loads(BENCHMARK_LOCK_PATH.read_text(encoding="utf-8"))
            pid = int(meta.get("pid", 0))
            if pid > 0:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    BENCHMARK_LOCK_PATH.unlink(missing_ok=True)
                    break
        except Exception:
            pass
        if not logged:
            print(f"[PAUSE] Yielding download/staging while benchmark lock {BENCHMARK_LOCK_PATH} is active...", flush=True)
            logged = True
        time.sleep(poll_sec)
    if logged:
        print("[RESUME] Benchmark lock cleared; resuming download/staging.", flush=True)


def _download_one_repo(
    repo: str,
    local_dir: Path,
    allow_patterns: list[str] | None = None,
    extra_ignores: list[str] | None = None,
) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    has_tok = _load_hf_token_from_dotenv()
    token_val = os.environ.get("HF_TOKEN") or None
    wait_while_benchmark_active()
    local_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    # If multiple preference patterns exist, pick first matching pattern via HfApi so we don't download duplicates
    chosen_patterns = allow_patterns
    if allow_patterns and len(allow_patterns) > 1:
        import fnmatch
        from huggingface_hub import HfApi
        files = HfApi(token=token_val).list_repo_files(repo)
        matched_pat = None
        for pat in allow_patterns:
            hits = [f for f in files if fnmatch.fnmatch(f, pat) and "mmproj" not in f.lower()]
            if hits:
                # Pick exact matched filenames (or all shards of first match)
                matched_pat = hits if "/" in pat else [sorted(hits)[0]]
                break
        if matched_pat:
            chosen_patterns = matched_pat
    ignores = ["*.md", "*.png", "*.jpg", "original/*", "*mmproj*"]
    if extra_ignores:
        ignores.extend(extra_ignores)
    path = snapshot_download(
        repo_id=repo,
        local_dir=str(local_dir),
        allow_patterns=chosen_patterns,
        ignore_patterns=ignores,
        token=token_val,
    )
    dt = time.perf_counter() - t0
    tot_bytes = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    return {"repo": repo, "local_dir": str(path), "gb": round(tot_bytes / 1e9, 2), "sec": round(dt, 1), "hf_authenticated": has_tok}


def download_tier(
    tiers: list[str],
    formats: list[str],
    ids: list[str] | None = None,
    max_workers: int = 3,
    dest_root: Path | None = None,
) -> list[dict[str, Any]]:
    root = dest_root or CACHE_ROOT
    items = [m for m in (FLAGSHIP_CROSSCHECK + USER_26_CATALOG) if m["tier"] in tiers]
    if ids:
        order = {mid: i for i, mid in enumerate(ids)}
        items = sorted([m for m in items if m["id"] in order], key=lambda m: order[m["id"]])

    jobs: list[tuple[str, str, str, Path, list[str] | None, list[str] | None]] = []
    for m in items:
        mid = m["id"]
        if "mlx" in formats and m.get("mlx") and m["mlx"].get("repo"):
            jobs.append((mid, "mlx", m["mlx"]["repo"], root / "mlx" / mid, None, m["mlx"].get("ignore_patterns")))
        if "gguf" in formats and m.get("gguf") and m["gguf"].get("repo"):
            jobs.append((mid, "gguf", m["gguf"]["repo"], root / "gguf" / mid, m["gguf"].get("patterns"), m["gguf"].get("ignore_patterns")))
        if "mirai" in formats and m.get("mirai") and m["mirai"].get("repo"):
            jobs.append((mid, "mirai", m["mirai"]["repo"], root / "mirai" / mid, None, m["mirai"].get("ignore_patterns")))
        if "litert" in formats and m.get("litert") and m["litert"].get("repo"):
            jobs.append((mid, "litert", m["litert"]["repo"], root / "litert" / mid, m["litert"].get("patterns"), m["litert"].get("ignore_patterns")))
        if "litert" in formats and m.get("litert_npu") and m["litert_npu"].get("repo"):
            jobs.append((mid, "litert_npu", m["litert_npu"]["repo"], root / "litert" / f"{mid}-npu", m["litert_npu"].get("patterns"), m["litert_npu"].get("ignore_patterns")))
        if "mtp" in formats and m.get("mtp") and m["mtp"].get("repo"):
            jobs.append((mid, "mtp", m["mtp"]["repo"], root / "mtp" / mid, m["mtp"].get("patterns"), m["mtp"].get("ignore_patterns")))

    print(f"Queued {len(jobs)} downloads into {root} (workers={max_workers})...", flush=True)
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {
            ex.submit(_download_one_repo, repo, ldir, pats, igns): (mid, fmt, repo)
            for mid, fmt, repo, ldir, pats, igns in jobs
        }
        for fut in as_completed(futs):
            mid, fmt, repo = futs[fut]
            try:
                r = fut.result()
                r.update({"id": mid, "format": fmt, "status": "OK"})
                print(f"  [OK]   {mid:<24} ({fmt:<5}) {r['gb']:>6.2f} GB in {r['sec']:>5.1f}s <- {repo}", flush=True)
            except Exception as e:
                r = {"id": mid, "format": fmt, "repo": repo, "status": f"ERR:{e}"}
                print(f"  [FAIL] {mid:<24} ({fmt:<5}) {repo}: {e}", flush=True)
            results.append(r)

    idx_path = CACHE_ROOT / "download_index.json"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    for r in results:
        prev[f"{r['id']}::{r['format']}"] = r
    idx_path.write_text(json.dumps(prev, indent=2) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Competitor Head-to-Head Model Catalog & Downloader")
    ap.add_argument("--tiers", nargs="+", default=["flagship", "core"], choices=["flagship", "core", "frontier"])
    ap.add_argument("--formats", nargs="+", default=["mlx", "gguf", "mirai", "litert", "mtp"], choices=["mlx", "gguf", "mirai", "litert", "mtp"])
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dest-root", type=str, default=None, help="Optional override download directory")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        items = [m for m in (FLAGSHIP_CROSSCHECK + USER_26_CATALOG) if m["tier"] in args.tiers]
        if args.ids:
            items = [m for m in items if m["id"] in set(args.ids)]
        tot = 0.0
        for m in items:
            for fmt in args.formats:
                spec = m.get(fmt)
                if spec and spec.get("repo"):
                    tot += float(spec.get("est_gb", 0.0))
                    print(f"{m['tier']:<9} {m['id']:<24} {fmt:<5} {spec['est_gb']:>6.1f} GB  {spec['repo']}")
        print(f"\nEstimated total download: {tot:.1f} GB")
        return

    download_tier(
        args.tiers,
        args.formats,
        args.ids,
        max_workers=args.workers,
        dest_root=Path(args.dest_root) if args.dest_root else None,
    )


if __name__ == "__main__":
    main()
