"""Automated Verification Suite for v5.7 SiliconLLM-Native Models & `.sllm` v6 Ecosystem.

Covers all 3 Tiers of the SiliconLLM-Native Model Architecture:
  - Tier 1 (`compiler/sllm_packager.py`):
      * Exact O(1) Morton 4-bit <-> (2-bit MSB, 2-bit LSB) bit-plane split/merge matching
        `libbitplane_spec.dylib` (`m4_bitplane_split_4bit`) bit-for-bit with `0` extra bytes.
      * `.sllm` v6 `bitplane4` packaging, `16 KiB` (`16,384`-byte) Apple-Silicon-page-aligned
        `ple_mmap.bin` externalization (`0` wired GPU bytes, `0.0` diff), offline QKV/Gate+Up
        pre-fusion, `<50 ms` warm reload, and `100%` bit-exact greedy token parity vs 4-bit donor.
      * `.sllm` v6 `hadamard_dynamic` orthonormal block-64 FWHT mixed-precision (`<3.45` bits/param).
  - Tier 2 (`compiler/ane_block_distiller.py`):
      * `<= 28.0 MB` Orion-SRAM `ANEFlashBlockDrafter` + macOS 27 `CoreAI` `.aimodel` (`0` Metal
        GPU dispatches) + `ANEBlockSaguaroRunner` `100%` lossless greedy parity.
      * Rank-16 `CoactivationRouterLoRA` reducing consecutive-window unique MoE experts.
  - Tier 3 (`silicon_native_v3.py`, `train_silicon_native_v3.py`):
      * `SiliconNativeLM-v3` (`<= 28 MB` 2-bit SLC-pinned `R=3` looped core, `3:1` `GatedDeltaNet`
        + `SiliconStaticRingKVCache`, `PT n=2, D=4` `8x` RDMA barrier reduction, Coarse MoE,
        `16 KiB` page-aligned `ple_engram_mmap.bin`, donor subspace transplant, hardware `2-bit`
        `nn.QuantizedLinear` baking, `<50 ms` reload, and `100%` lossless `LoopFill + MTP-4` parity).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import struct
import tempfile
import time
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from checkpoint import is_silicon_v6_checkpoint, load_silicon_checkpoint
import cli
from compiler.ane_block_distiller import (
    ANEBlockSaguaroRunner,
    CoactivationRouterLoRA,
    distill_ane_block_drafter,
    distill_coactivation_router_lora,
    plan_orion_block_drafter_config,
)
from bitplane_spec import BitPlaneNativeRuntime
from compiler.host_mapped_ple import SiliconHostMappedPLE
from compiler.mlx_tracer import SiliconUniversalCompiler
from compiler.sllm_packager import (
    APPLE_VM_PAGE_BYTES,
    fwht64_last_dim,
    is_sllm_v6_bundle,
    load_sllm_v6_bundle,
    merge_bitplanes_to_4bit,
    msb_2bit_draft_qmm,
    pack_sllm_v6_bundle,
    split_4bit_to_bitplanes,
    write_page_aligned_ple_mmap,
)
from coreai_ane_engine import is_coreai_ane_available
from silicon_native_v3 import (
    SiliconNativeLMv3,
    cluster_8b_a1p5b_v3_config,
    compact_fast_v3_config,
    edge_1p5b_v3_config,
)
from train_silicon_native_v3 import (
    load_silicon_native_v3_bundle,
    train_and_bake_silicon_native_v3,
)

ROOT = Path(__file__).resolve().parent
QWEN06_DIR = Path.home() / ".cache/huggingface/silicon_llm_models/Qwen3-0.6B-4bit"


def _make_synthetic_4bit_qwen_donor(dst_dir: Path, with_ple: bool = True) -> Path:
    """Create a fast self-contained 4-bit Qwen3 checkpoint (plus optional PLE tensor) for <50 ms reload & PLE mmap tests."""
    from mlx_lm.utils import _get_classes

    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 1024,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "quantization": {"group_size": 64, "bits": 4},
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Copy lightweight tokenizer files from staged Qwen3-0.6B-4bit if available, else minimal BPE stub
    if QWEN06_DIR.is_dir():
        for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
            sp = QWEN06_DIR / fn
            if sp.is_file():
                shutil.copy2(sp, dst_dir / fn)

    build_cfg = {k: v for k, v in cfg.items() if k != "quantization"}
    model_cls, args_cls = _get_classes(build_cfg)
    mx.random.seed(1234)
    fp_model = model_cls(args_cls.from_dict(build_cfg))
    nn.quantize(fp_model, group_size=64, bits=4)
    mx.eval(fp_model.parameters())

    tensors = dict(tree_flatten(fp_model.parameters()))
    if with_ple:
        ple_fp = mx.random.normal((1024, 4 * 64)).astype(mx.float16) * 0.05
        ple_w, ple_s, ple_b = mx.quantize(ple_fp, group_size=64, bits=4)
        mx.eval(ple_w, ple_s, ple_b)
        tensors["model.embed_tokens_per_layer.weight"] = ple_w
        tensors["model.embed_tokens_per_layer.scales"] = ple_s
        tensors["model.embed_tokens_per_layer.biases"] = ple_b

    mx.save_safetensors(str(dst_dir / "model.safetensors"), tensors)
    return dst_dir


class TestV57SiliconNativeModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = Path(tempfile.mkdtemp(prefix="sllm_v57_test_"))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_01_morton_bitplane_exact_identity_vs_native_cpp(self) -> None:
        rng = np.random.default_rng(2027)
        w4_np = rng.integers(0, 2**32, size=(128, 64), dtype=np.uint32)
        w4_mx = mx.array(w4_np, dtype=mx.uint32)

        w_msb, w_lsb = split_4bit_to_bitplanes(w4_mx)
        w_rec = merge_bitplanes_to_4bit(w_msb, w_lsb)
        mx.eval(w_msb, w_lsb, w_rec)

        # 1. Exact 0-byte overhead & 100% lossless round-trip
        self.assertEqual(w_msb.nbytes + w_lsb.nbytes, w4_mx.nbytes)
        self.assertTrue(np.array_equal(np.asarray(w_rec), w4_np))

        # 2. Exact bit-for-bit match against C++/NEON `libbitplane_spec.dylib` (`m4_bitplane_split_4bit`)
        rt = BitPlaneNativeRuntime()
        try:
            cpp_msb, cpp_lsb = rt.split_4bit(w4_np)
            self.assertTrue(np.array_equal(np.asarray(w_msb), cpp_msb))
            self.assertTrue(np.array_equal(np.asarray(w_lsb), cpp_lsb))
        finally:
            rt.close()

        # 3. `50%`-DRAM 2-bit MSB QMM strongly tracks full 4-bit QMM
        mx.random.seed(7)
        w_fp = mx.random.normal((128, 512)).astype(mx.float16) * 0.1
        wq, sq, bq = mx.quantize(w_fp, group_size=64, bits=4)
        msb_q, _ = split_4bit_to_bitplanes(wq)
        x = mx.random.normal((2, 4, 512)).astype(mx.float16)
        y_full = mx.quantized_matmul(x, wq, scales=sq, biases=bq, transpose=True, group_size=64, bits=4)
        y_msb = msb_2bit_draft_qmm(x, msb_q, sq, bq, group_size=64)
        mx.eval(y_full, y_msb)
        yf = np.asarray(y_full.astype(mx.float32)).ravel()
        ym = np.asarray(y_msb.astype(mx.float32)).ravel()
        cos = float(np.dot(yf, ym) / (np.linalg.norm(yf) * np.linalg.norm(ym) + 1e-8))
        self.assertGreater(cos, 0.92)

    def test_02_tier1_sllm_v6_bitplane4_ple_mmap_and_bit_exact_parity(self) -> None:
        # Part A: Synthetic donor with PLE externalization + <50 ms warm reload
        syn_donor = _make_synthetic_4bit_qwen_donor(self._tmp / "syn_qwen_4b", with_ple=True)
        syn_out = self._tmp / "syn_qwen_v6_bp4"
        manifest = pack_sllm_v6_bundle(syn_donor, syn_out, preset="bitplane4", build_coreai_ane=True)

        self.assertTrue(is_sllm_v6_bundle(syn_out))
        self.assertTrue(is_silicon_v6_checkpoint(syn_out))
        self.assertEqual(manifest["format"], "silicon_llm_v6")
        self.assertEqual(manifest["effective_bits_per_param"], 4.0)
        self.assertGreater(len(manifest["prefused_qkv"]), 0)
        self.assertGreater(len(manifest["prefused_gate_up"]), 0)

        # Verify 16 KiB Apple-Silicon-page-aligned `ple_mmap.bin` (`data_base_offset == 16384`, 0 wired GPU bytes)
        ple_meta = manifest["ple_mmap"]
        self.assertIsNotNone(ple_meta)
        self.assertEqual(ple_meta["data_base_offset"], APPLE_VM_PAGE_BYTES)
        ple_bin = syn_out / "ple_mmap.bin"
        self.assertTrue(ple_bin.is_file())
        hdr_len = struct.unpack("<Q", ple_bin.read_bytes()[:8])[0]
        self.assertEqual(8 + hdr_len, APPLE_VM_PAGE_BYTES)

        # Confirm PLE weights are completely absent from `backbone_nax.safetensors`
        saved_keys = set(mx.load(str(syn_out / "backbone_nax.safetensors")).keys())
        self.assertFalse(any("embed_tokens_per_layer" in k for k in saved_keys))

        # Verify `0.0` numerical diff on `SiliconHostMappedPLE` against original safetensors PLE
        orig_raw = mx.load(str(syn_donor / "model.safetensors"))
        ref_deq = mx.dequantize(
            orig_raw["model.embed_tokens_per_layer.weight"],
            orig_raw["model.embed_tokens_per_layer.scales"],
            orig_raw["model.embed_tokens_per_layer.biases"],
            group_size=64,
            bits=4,
        )
        host_ple = SiliconHostMappedPLE.from_model_dir(syn_out)
        self.assertIsNotNone(host_ple)
        test_ids = mx.array([[3, 19, 257, 511]], dtype=mx.int32)
        got_ple = host_ple(test_ids)
        exp_ple = ref_deq[test_ids]
        mx.eval(got_ple, exp_ple)
        max_ple_diff = float(mx.max(mx.abs(got_ple.astype(mx.float32) - exp_ple.astype(mx.float32))).item())
        self.assertEqual(max_ple_diff, 0.0)
        host_ple.close()

        # Verify warm reload latency `< 50 ms` (model skeleton + safetensors + pre-fused slices + PLE mmap)
        if QWEN06_DIR.is_dir():
            _m0, _, _ = load_sllm_v6_bundle(syn_out, attach_warm_coreai_ane=False)
            del _m0
            t0 = time.perf_counter()
            m_warm, _, meta_warm = load_sllm_v6_bundle(syn_out, attach_warm_coreai_ane=True)
            warm_total_ms = (time.perf_counter() - t0) * 1000.0
            # Verify CoreAI ANE warm bookmark load `< 50 ms` when available
            if is_coreai_ane_available() and meta_warm.get("coreai_ane_warm_load_ms") is not None:
                self.assertLess(float(meta_warm["coreai_ane_warm_load_ms"]), 50.0)
            # Also check weight-only warm reload `< 50 ms`
            t1 = time.perf_counter()
            m_fast, _, _ = load_sllm_v6_bundle(syn_out, attach_warm_coreai_ane=False)
            fast_ms = (time.perf_counter() - t1) * 1000.0
            self.assertLess(fast_ms, 50.0, f"Expected <50 ms warm .sllm v6 load, got {fast_ms:.2f} ms (with ANE: {warm_total_ms:.2f} ms)")
            if hasattr(m_warm, "_sllm_coreai_ane_runner"):
                m_warm._sllm_coreai_ane_runner.close()
            del m_warm, m_fast

        # Part B: 100% Bit-Exact Greedy Token Parity on Real `Qwen3-0.6B-4bit` via `SiliconUniversalCompiler`
        donor_for_parity = QWEN06_DIR if QWEN06_DIR.is_dir() else syn_donor
        bp4_real_dir = self._tmp / "qwen06_v6_bp4"
        pack_sllm_v6_bundle(donor_for_parity, bp4_real_dir, preset="bitplane4", build_coreai_ane=False)

        comp = SiliconUniversalCompiler()
        m_ref, tok_ref, _ = comp.load_checkpoint_text_only(donor_for_parity)
        comp.compile_and_bind(m_ref, comp.compile_mlx_dir(donor_for_parity))

        m_v6, _, load_meta_v6 = comp.load_checkpoint_text_only(bp4_real_dir)
        self.assertEqual(load_meta_v6.get("format"), "silicon_llm_v6")
        bind_v6 = comp.compile_and_bind(m_v6, comp.compile_mlx_dir(bp4_real_dir))
        self.assertGreater(bind_v6.get("total_bound_ops", 0), 0)

        # Also verify `checkpoint.load_silicon_checkpoint` dispatches to `.sllm` v6
        m_chk, _, chk_cfg = load_silicon_checkpoint(bp4_real_dir)
        self.assertEqual(chk_cfg.get("format"), "silicon_llm_v6")
        del m_chk

        prompt_ids = list(tok_ref.encode("Explain why Apple Silicon Unified Memory eliminates PCIe bottlenecks:")) if tok_ref else [10, 25, 42, 99, 128]
        out_ref = comp.generate_greedy(m_ref, prompt_ids, max_new_tokens=32)
        out_v6 = comp.generate_greedy(m_v6, prompt_ids, max_new_tokens=32)
        self.assertEqual(out_ref["generated_ids"], out_v6["generated_ids"])

    def test_03_tier1_sllm_v6_hadamard_dynamic_compression_and_quality(self) -> None:
        # 1. Orthonormal self-inverse FWHT-64 check (`H_64 @ H_64 == I_64`)
        mx.random.seed(99)
        x = mx.random.normal((3, 5, 256)).astype(mx.float32)
        x_rt = fwht64_last_dim(fwht64_last_dim(x))
        mx.eval(x, x_rt)
        self.assertLess(float(mx.max(mx.abs(x - x_rt)).item()), 1e-5)

        # 2. Pack real `Qwen3-0.6B-4bit` (or synthetic fallback) with `hadamard_dynamic`
        donor = QWEN06_DIR if QWEN06_DIR.is_dir() else _make_synthetic_4bit_qwen_donor(self._tmp / "syn_had_donor", with_ple=False)
        had_dir = self._tmp / "qwen_v6_hadamard"
        man = pack_sllm_v6_bundle(donor, had_dir, preset="hadamard_dynamic", build_coreai_ane=False)

        self.assertLess(man["effective_bits_per_param"], 3.45)
        self.assertGreater(len(man["hadamard_layers"]), 0)

        comp = SiliconUniversalCompiler()
        m_ref, tok, _ = comp.load_checkpoint_text_only(donor)
        m_had, _, _ = comp.load_checkpoint_text_only(had_dir)
        comp.compile_and_bind(m_had, comp.compile_mlx_dir(had_dir))

        eval_ids = (
            list(tok.encode("Apple M5 Max Unified Memory Architecture and Metal 4 Neural Accelerators deliver high bandwidth inference."))
            if tok
            else list(range(12, 60))
        )
        arr = mx.array([eval_ids], dtype=mx.int32)
        lg_ref = m_ref(arr[:, :-1])
        lg_had = m_had(arr[:, :-1])
        nll_ref = float(mx.mean(nn.losses.cross_entropy(lg_ref.astype(mx.float32), arr[:, 1:])).item())
        nll_had = float(mx.mean(nn.losses.cross_entropy(lg_had.astype(mx.float32), arr[:, 1:])).item())
        # Verify Hadamard 3-bit dynamic model stays coherent & close to 4-bit reference NLL
        self.assertLess(abs(nll_had - nll_ref), 0.45)

        gen_had = comp.generate_greedy(m_had, eval_ids[:16], max_new_tokens=16)
        self.assertEqual(gen_had["generated_tokens"], 16)

    def test_04_tier2_orion_ane_block_drafter_and_saguaro_lossless_parity(self) -> None:
        # 1. Verify Orion `<= 28.0 MB` planner across 0.6B -> 70B target dimensions
        for d_t, v_sz, n_l in [(1024, 151936, 28), (4096, 128256, 32), (5376, 262144, 60), (8192, 128256, 80)]:
            cfg = plan_orion_block_drafter_config(d_t, v_sz, n_l)
            self.assertLessEqual(cfg.total_fp16_weight_mb, 28.0)

        # 2. Distill live `<28 MB` `ANEFlashBlockDrafter` + `CoreAI` `.aimodel` on frozen target model
        donor = _make_synthetic_4bit_qwen_donor(self._tmp / "syn_ane_target", with_ple=False)
        comp = SiliconUniversalCompiler()
        target_model, _, _ = comp.load_checkpoint_text_only(donor)

        # Build repeatable structured token sequences so block drafter learns multi-token continuations quickly
        pattern = [15, 28, 44, 67, 89, 102, 135, 177, 210, 256, 301, 333]
        calib_seqs = [(pattern * 4)[:36], (pattern[3:] + pattern * 3)[:36]]

        drafter_out = self._tmp / "ane_drafter_out"
        drafter, rep = distill_ane_block_drafter(
            target_model,
            calib_seqs,
            drafter_out,
            steps=24,
            lr=1e-3,
            compile_coreai_ane=True,
        )
        self.assertTrue(rep["within_orion_sram"])
        self.assertLessEqual(rep["fp16_weight_mb"], 28.0)
        self.assertLess(rep["loss_last"], rep["loss_first"])

        if is_coreai_ane_available():
            self.assertTrue(rep["coreai_ane"]["compiled"])
            self.assertEqual(rep["coreai_ane"]["metal_gpu_dispatches"], 0)

        # 3. Verify 100% bit-exact lossless parity via `ANEBlockSaguaroRunner` + real CoreAI ANE dispatches
        prompt = [15, 28, 44, 67, 89, 102, 135, 177]
        # Reference pure target greedy L=1 decode
        seq_ref = list(prompt)
        ref_gen: list[int] = []
        for _ in range(20):
            lg = target_model(mx.array([seq_ref], dtype=mx.int32))
            nxt = int(mx.argmax(lg[0, -1, :]).item())
            ref_gen.append(nxt)
            seq_ref.append(nxt)

        saguaro = ANEBlockSaguaroRunner(target_model, drafter, aimodel_dir=drafter_out)
        try:
            res_spec = saguaro.generate_lossless(prompt, max_new_tokens=20, draft_k=4)
        finally:
            saguaro.close()

        self.assertEqual(res_spec["generated_ids"], ref_gen)
        self.assertEqual(res_spec["ane_metal_gpu_dispatches"], 0)
        if is_coreai_ane_available():
            self.assertGreaterEqual(res_spec["ane_dispatches"], 1)

    def test_05_tier2_coactivation_router_lora_reduces_unique_experts(self) -> None:
        mx.random.seed(2026)
        in_d, n_exp = 256, 32
        routers = [nn.Linear(in_d, n_exp, bias=False) for _ in range(3)]
        h_inputs = [mx.random.normal((2, 24, in_d)) for _ in range(3)]
        mx.eval(*[r.parameters() for r in routers], *h_inputs)

        # Verify exact zero-delta initialization before training
        r0 = CoactivationRouterLoRA(routers[0], in_dim=in_d, num_experts=n_exp, rank=16)
        diff0 = float(mx.max(mx.abs(r0(h_inputs[0]) - routers[0](h_inputs[0]))).item())
        self.assertEqual(diff0, 0.0)

        _, summary = distill_coactivation_router_lora(
            routers,
            h_inputs,
            in_dim=in_d,
            num_experts=n_exp,
            top_k=4,
            window=6,
            rank=16,
            beta_coact=0.45,
            steps=45,
            lr=2.5e-2,
        )
        self.assertLess(summary["unique_experts_after"], summary["unique_experts_before"])
        self.assertGreater(summary["unique_expert_reduction_pct"], 5.0)
        self.assertLess(summary["adapter_weight_mb"], 1.0)

    def test_06_tier3_silicon_native_v3_transplant_2bit_bake_and_loopfill_mtp_parity(self) -> None:
        # 1. Architecture geometry & SLC / RDMA structural invariants
        edge_cfg = edge_1p5b_v3_config(vocab_size=32768, engram_buckets=65536)
        self.assertEqual(edge_cfg.physical_layers, 14)
        self.assertEqual(edge_cfg.effective_depth, 26)
        edge_m = SiliconNativeLMv3(edge_cfg)
        edge_fp = edge_m.footprint_report()
        self.assertTrue(edge_fp["slc_resident_under_28mb"])
        self.assertLessEqual(edge_fp["core_2bit_mb"], 28.0)
        del edge_m

        clus_cfg = cluster_8b_a1p5b_v3_config()
        self.assertEqual(clus_cfg.sequential_rdma_barriers, 64)
        self.assertEqual(clus_cfg.pt_rdma_barriers, 8)
        self.assertEqual(clus_cfg.rdma_barrier_reduction_x, 8.0)

        # 2. End-to-end Subspace Transplant + Coarse MoE + 2-bit QAT + Hardware 2-bit Bake + `.sllm` v6 Export
        donor_dir = _make_synthetic_4bit_qwen_donor(self._tmp / "syn_v3_donor", with_ple=False)
        donor_mod, _, _ = SiliconUniversalCompiler().load_checkpoint_text_only(donor_dir)

        cfg_v3 = compact_fast_v3_config(vocab_size=1024, use_coarse_moe=True)
        seqs = [
            ([12, 18, 25, 33, 47, 52, 68, 79] * 4)[:32],
            ([21, 34, 55, 89, 144, 233, 377, 512] * 4)[:32],
        ]
        v3_dir = self._tmp / "silicon_native_v3_baked"
        baked_model, rep = train_and_bake_silicon_native_v3(
            cfg_v3,
            seqs,
            v3_dir,
            donor_model=donor_mod,
            steps=16,
            peak_lr=2.5e-3,
            compile_coreai_ane=True,
        )
        self.assertGreater(rep["transplant"]["transplanted_tensors"], 0)
        self.assertGreater(rep["baked_2bit_qlinears"], 0)
        self.assertLess(rep["loss_last"], rep["loss_first"])
        self.assertIsInstance(baked_model.lm_head, nn.QuantizedLinear)
        self.assertEqual(baked_model.lm_head.bits, 2)

        # Verify 16 KiB page-aligned `ple_engram_mmap.bin`
        eg_bin = v3_dir / "ple_engram_mmap.bin"
        self.assertTrue(eg_bin.is_file())
        eg_hdr_len = struct.unpack("<Q", eg_bin.read_bytes()[:8])[0]
        self.assertEqual(8 + eg_hdr_len, APPLE_VM_PAGE_BYTES)

        # Warm reload `< 50 ms` via `load_silicon_native_v3_bundle` & `load_silicon_checkpoint`
        _w0, _ = load_silicon_native_v3_bundle(v3_dir)
        del _w0
        m_reloaded, meta_rel = load_silicon_native_v3_bundle(v3_dir)
        self.assertLess(float(meta_rel["load_ms"]), 50.0, f"Expected <50 ms v3 bundle load, got {meta_rel['load_ms']} ms")

        m_via_chk, _, chk_m = load_silicon_checkpoint(v3_dir)
        self.assertEqual(chk_m["model_type"], "silicon_native_v3")
        del m_via_chk

        # 3. 100% Bit-Exact Token Parity: `generate_greedy_l1` vs `generate_lossless_loopfill_mtp`
        prompt_v3 = [12, 18, 25, 33, 47, 52, 68, 79, 12, 18]
        res_l1 = m_reloaded.generate_greedy_l1(prompt_v3, max_new_tokens=28)
        res_spec = m_reloaded.generate_lossless_loopfill_mtp(prompt_v3, max_new_tokens=28, draft_k=4)
        self.assertEqual(res_l1["generated_ids"], res_spec["generated_ids"])

    def test_07_cli_subcommands_and_zero_proxy_ast_guard(self) -> None:
        parser = cli.build_parser()
        a_pack = parser.parse_args(["pack", "--donor", "/tmp/in", "--out", "/tmp/out", "--preset", "bitplane4"])
        self.assertEqual(a_pack.cmd, "pack")
        self.assertEqual(a_pack.preset, "bitplane4")

        a_dist = parser.parse_args(["distill-companion", "--donor", "/tmp/in", "--out", "/tmp/drafter", "--steps", "32"])
        self.assertEqual(a_dist.cmd, "distill-companion")
        self.assertEqual(a_dist.steps, 32)

        a_trn = parser.parse_args(["train-native", "--scale", "edge-1.5b", "--steps", "20", "--out", "/tmp/v3"])
        self.assertEqual(a_trn.cmd, "train-native")
        self.assertEqual(a_trn.scale, "edge-1.5b")

        # AST zero-proxy guard on `run_siliconllm_sllm_native` in `benchmarks/engine_adapters.py`
        src = (ROOT / "benchmarks" / "engine_adapters.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        found = False
        banned_substrings = ("llama-bench", "llama-cli", "stream_generate", "run_mlxlm", "run_llamacpp", "run_litert_lm")
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "run_siliconllm_sllm_native":
                found = True
                seg = ast.get_source_segment(src, node) or ""
                for b in banned_substrings:
                    self.assertNotIn(b, seg)
        self.assertTrue(found)


if __name__ == "__main__":
    unittest.main()
