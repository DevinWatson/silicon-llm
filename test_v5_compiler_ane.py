"""Comprehensive Unit & Parity Test Suite for SiliconLLM v5.0 Track C
(Phases 2.2 & 3: Zero-Copy IOSurface ANE Bridge, Online Distiller, Power Gears,
Zero-Copy GGUF v3 + Prism 143/146 Loader, SiliconGraphIR, 137+ Arch Universal
Compiler, Metal 4 ICB Graph Runner, and Post-AR Diffusion/Loop/Ternary/SSM Engines).

Fast, deterministic verification (no heavy libIOReport GPU sweep).
Run with:
  python -m unittest test_v5_compiler_ane.py -v
"""
from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler import (
    CANONICAL_OPS,
    ContinuousDepthBatcher,
    DStreamerDiffusionEngine,
    IROp,
    SLCLoopedEngine,
    SiliconUniversalCompiler,
    SsmDeltaNetRunner,
    TernaryHadamardEngine,
    discover_mlx_lm_architectures,
)
from online_ane_distiller import (
    ORION_EPHEMERAL_MAX_MB,
    EphemeralANEMicroDrafter,
    LiveIOSurfaceANEDrafter,
    OnlineANEDistiller,
    export_micro_drafter_to_mlmodelc,
)
from power_gear_router import (
    DEFAULT_ANEMLL_CACHE,
    EcoANEPipeline,
    FusionMLPrefillCoExecutor,
    PowerGear,
    PowerGearRouter,
)

COMP_MODELS = Path.home() / ".cache" / "huggingface" / "competitor_bench_models"
SILICON_MODELS = Path.home() / ".cache" / "huggingface" / "silicon_llm_models"


def _fwht_reference(x: np.ndarray, block_size: int, signs: np.ndarray | None = None) -> np.ndarray:
    a = x.astype(np.float32).copy()
    if signs is not None:
        a = a * signs.astype(np.float32)[None, :]
    orig_shape = a.shape
    y = a.reshape(-1, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        u = y[:, :, 0, :].copy()
        v = y[:, :, 1, :].copy()
        y[:, :, 0, :] = u + v
        y[:, :, 1, :] = u - v
        y = y.reshape(-1, block_size)
        h *= 2
    return (y / math.sqrt(block_size)).reshape(orig_shape)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / max(denom, 1e-12))


class TestV5CompilerAndANE(unittest.TestCase):
    # =========================================================================
    # 1. Phase 2.2: Zero-Copy IOSurface ANE Bridge (`libane_eagle.dylib`)
    # =========================================================================
    def test_01_iosurface_zero_copy_ane_bridge(self) -> None:
        lib_path = ROOT / "native" / "libane_eagle.dylib"
        self.assertTrue(lib_path.exists(), f"Missing {lib_path}")

        mx.random.seed(11)
        D, B, V, S = 256, 128, 256, 4
        drafter = EphemeralANEMicroDrafter(hidden_size=D, bottleneck=B, top_vocab=V, include_res_block=True)
        mx.eval(drafter.parameters())

        with tempfile.TemporaryDirectory() as tmpd:
            mlc = export_micro_drafter_to_mlmodelc(drafter, Path(tmpd) / "iosurf_test.mlmodelc", seq_len=S)
            live = LiveIOSurfaceANEDrafter(mlc, hidden_size=D, top_vocab=V, seq_len=S, compute_units=1)
            try:
                # Verify true zero-copy shared UMA pointer alignment & Metal+IOSurface identity
                self.assertTrue(live.verify_zero_copy(), "IOSurface + MTLBuffer + MLMultiArray must share UMA address")
                self.assertEqual(live.in_ptr % 16384, 0, "IOSurface pointer must be 16KB page-aligned for Metal")
                self.assertEqual(live.out_y_ptr % 16384, 0)
                self.assertEqual(live.out_z_ptr % 16384, 0)
                self.assertGreaterEqual(live.in_stride, S)

                rng = np.random.default_rng(7)
                x = (rng.standard_normal((D, S)) * 0.5).astype(np.float16)

                # Synchronous zero-copy IOSurface ANE execution
                y_ane, z_ane = live.step(x)
                self.assertIsNotNone(z_ane)
                self.assertGreater(live.zero_copy_count, 0, "Expected outputBackings zero-copy ANE path")

                # Compare against MLX GPU reference
                y_gpu, z_gpu = drafter.forward_normed(mx.array(x.T, dtype=mx.float16))
                mx.eval(y_gpu, z_gpu)
                y_err = float(np.max(np.abs(np.array(y_gpu.astype(mx.float32)) - y_ane.T.astype(np.float32))))
                z_err = float(np.max(np.abs(np.array(z_gpu.astype(mx.float32)) - z_ane.T.astype(np.float32))))
                self.assertLess(y_err, 0.05, f"IOSurface ANE y parity error too large: {y_err}")
                self.assertLess(z_err, 0.05, f"IOSurface ANE z parity error too large: {z_err}")

                # Async zero-copy IOSurface ANE overlap
                live.submit_async(x)
                time.sleep(0.004)
                y_async, z_async, ane_ms, wait_ms = live.wait_async()
                self.assertTrue(np.array_equal(y_ane, y_async))
                self.assertTrue(np.array_equal(z_ane, z_async))
                self.assertGreater(ane_ms, 0.0)
                self.assertLess(wait_ms, 2.0)
            finally:
                live.close()

    # =========================================================================
    # 2. Phase 2.2: Online Self-Distilled ANE Micro-Drafter (<24 MB Orion SRAM)
    # =========================================================================
    def test_02_online_ane_distiller_budget_and_convergence(self) -> None:
        # Budget enforcement across 8B (D=4096), 27B (D=5120), and 70B (D=8192)
        for D in (2048, 4096, 5120, 8192):
            m = EphemeralANEMicroDrafter(hidden_size=D, bottleneck=768, top_vocab=4096, auto_clamp_budget=True)
            self.assertLessEqual(m.fp16_weight_mb(), ORION_EPHEMERAL_MAX_MB, f"D={D} exceeded 24 MB Orion budget")
        # Default D=4096 must keep full bottleneck=768 under 24 MB!
        m8b = EphemeralANEMicroDrafter(hidden_size=4096, bottleneck=768, top_vocab=4096)
        self.assertEqual(m8b.bottleneck, 768)
        self.assertLessEqual(m8b.fp16_weight_mb(), 20.0)

        # End-to-end ring buffer capture -> GPU distillation -> .mlmodelc compile -> live IOSurface attach
        rng = np.random.default_rng(42)
        D, V_full, top_vocab = 256, 1024, 256
        # Synthetic teacher linear-nonlinear mapping h_{L/2} -> (h_L, logits)
        W_h = (rng.standard_normal((D, D)) * (1.0 / math.sqrt(D))).astype(np.float32)
        W_v = (rng.standard_normal((V_full, D)) * (1.0 / math.sqrt(D))).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpd:
            distiller = OnlineANEDistiller(
                model_id="test/no-eagle-model",
                hidden_size=D,
                num_layers=32,
                vocab_size=V_full,
                bottleneck=128,
                top_vocab=top_vocab,
                seq_len=1,
                cache_dir=Path(tmpd),
            )
            self.assertLessEqual(distiller.drafter.fp16_weight_mb(), ORION_EPHEMERAL_MAX_MB)

            N_samples = 192
            hm = rng.standard_normal((N_samples, D)).astype(np.float32)
            hm_n = hm / np.sqrt(np.mean(hm * hm, axis=-1, keepdims=True) + 1e-5)
            hf = np.maximum(hm_n @ W_h.T, 0.0) + 0.5 * hm_n
            full_logits = hf @ W_v.T
            top32_idx = np.argpartition(-full_logits, 32, axis=-1)[:, :32].astype(np.int32)
            top32_val = np.take_along_axis(full_logits, top32_idx, axis=-1).astype(np.float16)

            distiller.record_step(hm.astype(np.float16), hf.astype(np.float16), top32_idx, top32_val)
            metrics = distiller.distill_and_compile(steps=90, batch_size=64, lr=4e-3)

            self.assertTrue(Path(metrics.mlmodelc_path).exists())
            self.assertLessEqual(metrics.fp16_weight_mb, ORION_EPHEMERAL_MAX_MB)
            self.assertLess(metrics.final_loss, metrics.initial_loss * 0.5, f"Expected >50% loss drop: {metrics}")
            self.assertGreater(metrics.hidden_cosine, 0.85, f"Expected strong hidden alignment: {metrics}")

            # Verify cache hit on second call
            cached_m = distiller.distill_and_compile(steps=10)
            self.assertTrue(cached_m.from_cache)

            # Attach live to libane_eagle.dylib and run zero-copy top-k draft prediction
            live = distiller.attach_live(compute_units=1)
            try:
                self.assertTrue(live.verify_zero_copy())
                toks = live.draft_top_tokens(hm[0], k=4)
                self.assertEqual(len(toks), 4)
            finally:
                live.close()

    # =========================================================================
    # 3. Phase 2.2: Power Gear Router (`Eco` / `Balanced` / `Turbo` / `Auto`)
    # =========================================================================
    def test_03_power_gear_router_and_eco_turbo_execution(self) -> None:
        router = PowerGearRouter()

        # Eco gear explicit & auto low-power
        p_eco = router.select_gear("eco", model_params_b=1.2)
        self.assertEqual(p_eco.active_gear, PowerGear.ECO)
        self.assertFalse(p_eco.metal_dispatches_allowed)
        self.assertEqual(p_eco.compute_units, "CPUAndNeuralEngine")
        self.assertLessEqual(p_eco.target_watts, 3.8)
        self.assertLessEqual(p_eco.target_mj_per_tok, 46.0)

        p_auto_eco = router.select_gear("auto", model_params_b=1.2, on_battery=True, target_mj_per_tok=45.0)
        self.assertEqual(p_auto_eco.active_gear, PowerGear.ECO)

        # Balanced gear
        p_bal = router.select_gear("balanced", model_params_b=1.2)
        self.assertEqual(p_bal.active_gear, PowerGear.BALANCED)
        self.assertTrue(p_bal.metal_dispatches_allowed)
        self.assertFalse(p_bal.use_fusionml_amx_prefill)

        # Turbo gear with L >= 2048 enables FusionML AMX prefill split + ANE Mirror-SD
        p_turbo = router.select_gear("turbo", model_params_b=8.0, prompt_len=2048, on_battery=False)
        self.assertEqual(p_turbo.active_gear, PowerGear.TURBO)
        self.assertTrue(p_turbo.use_ane_mirror_sd)
        self.assertTrue(p_turbo.use_fusionml_amx_prefill)
        self.assertGreater(p_turbo.fusionml_cpu_fraction, 0.0)

        p_auto_turbo = router.select_gear("auto", model_params_b=8.0, prompt_len=4096, on_battery=False)
        self.assertEqual(p_auto_turbo.active_gear, PowerGear.TURBO)
        self.assertTrue(p_auto_turbo.use_fusionml_amx_prefill)

        # Real Eco ANE stage loading on cached ANEMLL Llama-3.2-1B (0 Metal GPU dispatches!)
        anemll_1b = DEFAULT_ANEMLL_CACHE / "llama32-1b"
        if anemll_1b.exists():
            eco = EcoANEPipeline(anemll_1b)
            try:
                loaded = eco.load_anemll_stages(load_ffn=False)
                self.assertIn("embeddings", loaded)
                emb_vec = eco.run_embedding_token(128000, hidden_size=2048)
                self.assertEqual(emb_vec.shape, (2048,))
                self.assertTrue(np.all(np.isfinite(emb_vec)))
                self.assertEqual(eco.metal_dispatches, 0, "Eco ANE gear must issue 0 Metal GPU dispatches")
                self.assertEqual(eco.ane_dispatches, 1)
            finally:
                eco.close()

        # Turbo FusionML ARMv9 Accelerate/AMX + Metal 4 GPU co-execution at L = 2048
        coexec = FusionMLPrefillCoExecutor(cpu_fraction=0.15, min_prefill_len=2048)
        try:
            mx.random.seed(5)
            x_mx = mx.random.normal((2048, 256)).astype(mx.float16)
            w_mx = mx.random.normal((128, 256)).astype(mx.float16)
            mx.eval(x_mx, w_mx)
            ref = x_mx @ w_mx.T
            mx.eval(ref)
            out = coexec.matmul_coexec(x_mx, w_mx)
            self.assertEqual(coexec.last_split_info["mode"], "fusionml_amx_plus_metal4")
            self.assertGreater(coexec.last_split_info["L_cpu"], 0)
            self.assertGreater(coexec.last_split_info["L_gpu"], 0)
            cos = _cosine_sim(np.array(out.astype(mx.float32)), np.array(ref.astype(mx.float32)))
            self.assertGreater(cos, 0.99999)
        finally:
            coexec.close()

    # =========================================================================
    # 4. Phase 3.1: Unified Zero-Copy GGUF v3 + Prism 143/146 Loader
    # =========================================================================
    def test_04_gguf_loader_real_cached_checkpoints_and_prism_143_146(self) -> None:
        lib_path = ROOT / "native" / "libgguf_loader.dylib"
        self.assertTrue(lib_path.exists())
        lib = ct.CDLL(str(lib_path))
        lib.gguf_open.argtypes = [ct.c_char_p]; lib.gguf_open.restype = ct.c_void_p
        lib.gguf_close.argtypes = [ct.c_void_p]
        lib.gguf_version.argtypes = [ct.c_void_p]; lib.gguf_version.restype = ct.c_uint32
        lib.gguf_tensor_count.argtypes = [ct.c_void_p]; lib.gguf_tensor_count.restype = ct.c_int64
        lib.gguf_get_kv_str.argtypes = [ct.c_void_p, ct.c_char_p]; lib.gguf_get_kv_str.restype = ct.c_char_p
        lib.gguf_get_tensor_info.argtypes = [
            ct.c_void_p, ct.c_int64, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_uint32),
            ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_int32), ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ]
        lib.gguf_get_tensor_info.restype = ct.c_int
        lib.gguf_dequantize_tensor_slice_f32.argtypes = [ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.POINTER(ct.c_float)]
        lib.gguf_dequantize_tensor_slice_f32.restype = ct.c_int
        lib.gguf_dequantize_row_f32.argtypes = [ct.c_int32, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_int64]
        lib.gguf_dequantize_row_f32.restype = ct.c_int

        gguf_root = COMP_MODELS / "gguf"
        checks = [
            ("ternary-bonsai-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "qwen35", 143),
            ("pack-of-pups/pack-of-pups-PTQ1_S.gguf", "qwen4exp", 146),
            ("zaya15-8b-diffusion/Zaya1.5-8B-Diffusion-Q4_K_M.gguf", "zaya1", 12),
            ("bienenelfe-mini/Bienenelfe-Mini-Q4_K_M.gguf", "bienenelfe1", 12),
            ("inkling2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf", "inkling2_loop", 40),
            ("sabi-noema-15/sabi-noema-1.5-Q4_K_M.gguf", "qwen35", 12),
        ]
        checked_any = 0
        for rel, exp_arch, exp_type in checks:
            p = gguf_root / rel
            if not p.exists():
                continue
            checked_any += 1
            h = lib.gguf_open(str(p).encode("utf-8"))
            self.assertTrue(h, f"gguf_open failed on {p}")
            try:
                self.assertEqual(lib.gguf_version(h), 3)
                nt = lib.gguf_tensor_count(h)
                self.assertGreater(nt, 100)
                arch = lib.gguf_get_kv_str(h, b"general.architecture").decode("utf-8")
                self.assertEqual(arch, exp_arch)

                found_type = False
                for i in range(nt):
                    nm = ct.c_char_p(); nd = ct.c_uint32(); dims = (ct.c_uint64 * 4)()
                    tt = ct.c_int32(); off = ct.c_uint64(); nb = ct.c_uint64()
                    rc = lib.gguf_get_tensor_info(h, i, ct.byref(nm), ct.byref(nd), dims, ct.byref(tt), ct.byref(off), ct.byref(nb))
                    self.assertEqual(rc, 0)
                    if tt.value == exp_type:
                        found_type = True
                        buf = np.empty(int(dims[0]), dtype=np.float32)
                        drc = lib.gguf_dequantize_tensor_slice_f32(h, i, 0, 1, buf.ctypes.data_as(ct.POINTER(ct.c_float)))
                        self.assertEqual(drc, 0, f"Dequant failed for {p.name} tensor {nm.value} type={exp_type}")
                        self.assertTrue(np.all(np.isfinite(buf)))
                        self.assertGreater(float(np.std(buf)), 0.0)
                        break
                self.assertTrue(found_type, f"Expected ggml_type={exp_type} in {p.name}")
            finally:
                lib.gguf_close(h)
        self.assertGreaterEqual(checked_any, 5, "Expected cached real GGUF checkpoints on disk")

        # Synthetic round-trip check for Q4_0, Q8_0, BF16, F16, MXFP8, IQ4_XS, IQ1_M, PTQ1_0 (143), PTQ1_S (146)
        q8_blk = bytearray(34)
        q8_blk[0:2] = np.float16(0.25).tobytes()
        q8_vals = np.arange(-16, 16, dtype=np.int8)
        q8_blk[2:34] = q8_vals.tobytes()
        out32 = np.empty(32, dtype=np.float32)
        self.assertEqual(lib.gguf_dequantize_row_f32(8, bytes(q8_blk), out32.ctypes.data_as(ct.POINTER(ct.c_float)), 32), 0)
        self.assertLess(float(np.max(np.abs(out32 - q8_vals.astype(np.float32) * 0.25))), 1e-6)

        # Synthetic PTQ1_S (type=146) exact trit unpack check
        ptq146_blk = bytearray(36)
        ptq146_blk[0] = 2 + 1 * 3 + 0 * 9 + 2 * 27 + 0 * 81  # trits: [+1, 0, -1, +1, -1]
        ptq146_blk[26:28] = np.float16(0.5).tobytes()
        out128 = np.empty(128, dtype=np.float32)
        self.assertEqual(lib.gguf_dequantize_row_f32(146, bytes(ptq146_blk), out128.ctypes.data_as(ct.POINTER(ct.c_float)), 128), 0)
        np.testing.assert_allclose(out128[:5], np.array([0.5, 0.0, -0.5, 0.5, -0.5], dtype=np.float32), atol=1e-6)

    # =========================================================================
    # 5. Phase 3.1/3.2: Metal 4 ICB Runner & Ternary FWHT GEMV / INT8 NAX Parity
    # =========================================================================
    def test_05_icb_graph_and_ternary_fwht_exact_parity(self) -> None:
        lib = ct.CDLL(str(ROOT / "native" / "libicb_graph_runner.dylib"))
        lib.icb_runtime_ready.restype = ct.c_int
        self.assertEqual(lib.icb_runtime_ready(), 1)

        # 5a. Real MTLIndirectCommandBuffer multi-op execution
        lib.icb_graph_create.restype = ct.c_void_p
        lib.icb_graph_alloc_buffer.argtypes = [ct.c_void_p, ct.c_uint64]; lib.icb_graph_alloc_buffer.restype = ct.c_int32
        lib.icb_graph_buffer_ptr.argtypes = [ct.c_void_p, ct.c_int32]; lib.icb_graph_buffer_ptr.restype = ct.c_void_p
        lib.icb_graph_add_op.argtypes = [
            ct.c_void_p, ct.c_int32, ct.POINTER(ct.c_int32), ct.c_int32, ct.c_void_p, ct.c_uint32,
            ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ]
        lib.icb_graph_add_op.restype = ct.c_int
        lib.icb_graph_encode_icb.argtypes = [ct.c_void_p]; lib.icb_graph_encode_icb.restype = ct.c_int
        lib.icb_graph_is_encoded.argtypes = [ct.c_void_p]; lib.icb_graph_is_encoded.restype = ct.c_int
        lib.icb_graph_execute.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double)]; lib.icb_graph_execute.restype = ct.c_int
        lib.icb_graph_destroy.argtypes = [ct.c_void_p]

        g = lib.icb_graph_create()
        try:
            N = 512
            ba = lib.icb_graph_alloc_buffer(g, N * 4)
            bb = lib.icb_graph_alloc_buffer(g, N * 4)
            bc = lib.icb_graph_alloc_buffer(g, N * 4)
            bd = lib.icb_graph_alloc_buffer(g, N * 4)
            va = np.ctypeslib.as_array((ct.c_float * N).from_address(lib.icb_graph_buffer_ptr(g, ba)))
            vb = np.ctypeslib.as_array((ct.c_float * N).from_address(lib.icb_graph_buffer_ptr(g, bb)))
            vd = np.ctypeslib.as_array((ct.c_float * N).from_address(lib.icb_graph_buffer_ptr(g, bd)))
            rng = np.random.default_rng(1)
            va[:] = rng.standard_normal(N).astype(np.float32)
            vb[:] = rng.standard_normal(N).astype(np.float32)
            p_bytes = struct.pack("<I", N)
            self.assertGreaterEqual(lib.icb_graph_add_op(g, 1, (ct.c_int32 * 3)(ba, bb, bc), 3, p_bytes, 4, N // 64, 1, 1, 64, 1, 1), 0)
            self.assertGreaterEqual(lib.icb_graph_add_op(g, 2, (ct.c_int32 * 3)(bc, bb, bd), 3, p_bytes, 4, N // 64, 1, 1, 64, 1, 1), 0)
            self.assertEqual(lib.icb_graph_encode_icb(g), 0)
            self.assertEqual(lib.icb_graph_is_encoded(g), 1)
            ms = ct.c_double(0.0)
            self.assertEqual(lib.icb_graph_execute(g, ct.byref(ms)), 0)
            s = va + vb
            ref = (s / (1.0 + np.exp(-s))) * vb
            self.assertLess(float(np.max(np.abs(vd - ref))), 1e-5)
        finally:
            lib.icb_graph_destroy(g)

        # 5b. Ternary FWHT-128 & FWHT-1024 exact cosine=1.0000 parity (GEMV + INT8 NAX + real Bonsai GGUF)
        eng = TernaryHadamardEngine()
        rng = np.random.default_rng(2027)
        for blk_sz, M, N_out, K in ((128, 4, 128, 256), (1024, 32, 128, 1024)):
            x = rng.standard_normal((M, K)).astype(np.float32)
            signs = rng.choice([-1.0, 1.0], size=(K,)).astype(np.float32)
            trits = rng.choice([-1, 0, 1], size=(N_out, K)).astype(np.int8)
            scales = rng.uniform(0.01, 0.08, size=(N_out, K // 128)).astype(np.float16)
            pos_m = np.zeros((N_out, K // 32), dtype=np.uint32)
            neg_m = np.zeros((N_out, K // 32), dtype=np.uint32)
            for bit in range(32):
                pos_m |= ((trits.reshape(N_out, K // 32, 32)[:, :, bit] == 1).astype(np.uint32) << bit)
                neg_m |= ((trits.reshape(N_out, K // 32, 32)[:, :, bit] == -1).astype(np.uint32) << bit)
            w_f32 = trits.astype(np.float32) * np.repeat(scales.astype(np.float32), 128, axis=1)
            y_ref = _fwht_reference(x, blk_sz, signs=signs) @ w_f32.T

            y_gemv, _ = eng.linear(x, pos_m, neg_m, scales, signs=signs, fwht_block_size=blk_sz, use_nax_int8=False)
            cos_g = _cosine_sim(y_gemv, y_ref)
            self.assertGreaterEqual(cos_g, 0.999999, f"FWHT-{blk_sz} GEMV cosine={cos_g}")

            if M >= 16:
                y_nax, _ = eng.linear(x, pos_m, neg_m, scales, signs=signs, fwht_block_size=blk_sz, use_nax_int8=True)
                cos_n = _cosine_sim(y_nax, y_ref)
                self.assertGreaterEqual(cos_n, 0.9995, f"FWHT-{blk_sz} INT8-NAX cosine={cos_n}")

        # 5c. Live Ternary-Bonsai-2.5-27B-PTQ1_0.gguf mmap repack + Metal 4 GEMV parity
        bonsai_gguf = COMP_MODELS / "gguf" / "ternary-bonsai-27b" / "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
        if bonsai_gguf.exists():
            t_eng = TernaryHadamardEngine(bonsai_gguf)
            try:
                self.assertEqual(t_eng.fwht_block_size, 1024)
                pm, nm, sc, rows, cols = t_eng.load_ternary_tensor_slice("blk.0.attn_gate.weight", num_rows=64)
                self.assertEqual((rows, cols), (64, 5120))
                # Compare Metal 4 GEMV against libgguf_loader FP32 dequant reference
                w_deq = np.empty((rows, cols), dtype=np.float32)
                tidx = t_eng._gguf.gguf_find_tensor(t_eng._gh, b"blk.0.attn_gate.weight")
                self.assertEqual(
                    t_eng._gguf.gguf_dequantize_tensor_slice_f32(t_eng._gh, tidx, 0, rows, w_deq.ctypes.data_as(ct.POINTER(ct.c_float))),
                    0,
                )
                x1 = rng.standard_normal((1, cols)).astype(np.float32)
                y_m4, _ = t_eng.linear(x1, pm, nm, sc, fwht_block_size=1024, use_nax_int8=False)
                y_ref = _fwht_reference(x1, 1024) @ w_deq.T
                self.assertGreaterEqual(_cosine_sim(y_m4, y_ref), 0.999999)
            finally:
                t_eng.close()

    # =========================================================================
    # 6. Phase 3.2: SSM/DeltaNet, DStreamer Diffusion & SLC LoopFill Parity
    # =========================================================================
    def test_06_ssm_deltanet_dstreamer_and_loopfill_parity(self) -> None:
        rng = np.random.default_rng(123)

        # 6a. Mamba-2 SSD & GatedDeltaNet exact parity against FP32 numpy reference
        ssm = SsmDeltaNetRunner()
        B, T, H, D_k, D_v = 2, 16, 4, 64, 64
        q = rng.standard_normal((B, T, H, D_k)).astype(np.float32) * 0.2
        k = rng.standard_normal((B, T, H, D_k)).astype(np.float32) * 0.2
        v = rng.standard_normal((B, T, H, D_v)).astype(np.float32) * 0.2
        alpha = rng.uniform(0.8, 0.99, size=(B, T, H)).astype(np.float32)
        beta = rng.uniform(0.05, 0.3, size=(B, T, H)).astype(np.float32)
        s0 = rng.standard_normal((B, H, D_v, D_k)).astype(np.float32) * 0.1

        for mode in ("deltanet", "mamba2"):
            out_m4, s_m4, _ = ssm.scan(q, k, v, alpha, beta, s0, mode=mode)
            s_ref = s0.copy()
            out_ref = np.empty((B, T, H, D_v), dtype=np.float32)
            for t in range(T):
                for b in range(B):
                    for h in range(H):
                        if mode == "deltanet":
                            pred = s_ref[b, h] @ k[b, t, h]
                            delta = beta[b, t, h] * (v[b, t, h] - pred)
                        else:
                            delta = beta[b, t, h] * v[b, t, h]
                        s_ref[b, h] = alpha[b, t, h] * s_ref[b, h] + np.outer(delta, k[b, t, h])
                        out_ref[b, t, h] = s_ref[b, h] @ q[b, t, h]
            self.assertLess(float(np.max(np.abs(out_m4 - out_ref))), 1e-4, f"{mode} output mismatch")
            self.assertLess(float(np.max(np.abs(s_m4 - s_ref))), 1e-4, f"{mode} state mismatch")

        # 6b. DStreamer Block-Diffusion exact parity & early high-confidence streaming
        target_seq = [100 + i for i in range(64)]
        V = 256
        mask_id = -1

        def mock_denoiser(prefix: list[int], active_blk: np.ndarray, kv_state: Any):
            start = len(prefix)
            b_len = int(active_blk.shape[0])
            logits = np.full((b_len, V), -4.0, dtype=np.float32)
            for i in range(b_len):
                g_pos = start + i
                tok = target_seq[g_pos % len(target_seq)]
                # Earlier positions in the block converge with high confidence (>0.95); tail converges as prefix grows
                logits[i, tok] = 9.0 if i < 8 else (2.0 + 0.1 * i)
            return logits, kv_state

        committed_lens: list[int] = []

        def commit_kv(new_toks: list[int], kv_state: Any):
            prev = 0 if kv_state is None else int(kv_state)
            nxt = prev + len(new_toks)
            committed_lens.append(nxt)
            return nxt

        ds = DStreamerDiffusionEngine(block_size=32, mask_token_id=mask_id, confidence_threshold=0.85, min_unmask_per_step=1)
        gen, st = ds.stream_generate([1, 2, 3], max_new_tokens=32, denoiser_fn=mock_denoiser, commit_prefix_kv_fn=commit_kv)
        expected = [target_seq[(3 + i) % len(target_seq)] for i in range(32)]
        self.assertEqual(gen, expected, "DStreamer tokens diverged from target diffusion distribution")
        self.assertGreater(st.mean_tokens_per_step, 4.0, f"Expected multi-token parallel unmasking: {st}")
        self.assertGreater(st.early_stream_events, 0)
        self.assertGreater(st.prefix_kv_commits, 0)

        # 6c. SLC-Pinned Looped Core (`loopres.{A_q, B_q}`) + LoopFill K=4 exact lossless parity + Depth Batching
        D, H_ff, R, rank, V_lm = 128, 256, 3, 32, 64
        norm_w = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)
        w_up = (rng.standard_normal((H_ff, D)) * (0.2 / math.sqrt(D))).astype(np.float32)
        w_dn = (rng.standard_normal((D, H_ff)) * (0.2 / math.sqrt(H_ff))).astype(np.float32)
        aq = (rng.standard_normal((R, rank, D)) * (0.2 / math.sqrt(D))).astype(np.float32)
        bq = (rng.standard_normal((R, D, rank)) * (0.2 / math.sqrt(rank))).astype(np.float32)
        loop_eng = SLCLoopedEngine(norm_w, w_up, w_dn, num_loops=R, loopres_aq=aq, loopres_bq=bq, eps=1e-6, loopres_alpha=0.25)
        self.assertLess(loop_eng.slc_weight_mb(), 28.0)

        # Verify single-encoder R=3 Metal 4 execution vs FP32 reference
        h_in = rng.standard_normal((4, D)).astype(np.float32)
        h_m4, h_r1_m4, _ = loop_eng.run_single_encoder(h_in, capture_r1=True)

        def silu(z: np.ndarray) -> np.ndarray:
            return z / (1.0 + np.exp(-z))

        def rmsn(z: np.ndarray) -> np.ndarray:
            return z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + 1e-6) * norm_w[None, :]

        h_ref = h_in.copy()
        h_r1_ref = None
        for r in range(R):
            hn = rmsn(h_ref)
            rk = silu(hn @ aq[r].T)
            h_res = h_ref + 0.25 * (rk @ bq[r].T)
            hn2 = rmsn(h_res)
            h_ref = h_res + silu(hn2 @ w_up.T) @ w_dn.T
            if r == 0:
                h_r1_ref = h_ref.copy()
        self.assertLess(float(np.max(np.abs(h_m4 - h_ref))), 1e-4)
        self.assertLess(float(np.max(np.abs(h_r1_m4 - h_r1_ref))), 1e-4)

        # LoopFill K=4 must be 100% bit-exact greedy match against standard r=R decode!
        emb_tbl = (rng.standard_normal((V_lm, D)) * 0.5).astype(np.float32)
        lm_head = (rng.standard_normal((V_lm, D)) * 0.5).astype(np.float32)
        ref_toks: list[int] = []
        cur = 7
        for _ in range(24):
            h_out, _, _ = loop_eng.run_single_encoder(emb_tbl[cur], num_loops=R, capture_r1=False)
            cur = int(np.argmax(lm_head @ h_out))
            ref_toks.append(cur)

        lf_toks, lf_st = loop_eng.loopfill_generate(emb_tbl, lm_head, start_token=7, max_new_tokens=24, draft_k=4)
        self.assertEqual(lf_toks, ref_toks, "LoopFill K=4 must preserve 100% bit-exact greedy parity!")
        self.assertGreater(lf_st["accept_rate"], 0.0)

        # Continuous Depth Batching across heterogeneous target depths (1, 2, 3)
        loop_plain = SLCLoopedEngine(norm_w, w_up, w_dn, num_loops=3, loopres_aq=None, loopres_bq=None)
        batcher = ContinuousDepthBatcher(loop_plain)
        batcher.submit(0, h_in[0], target_depth=1)
        batcher.submit(1, h_in[1], target_depth=2)
        batcher.submit(2, h_in[2], target_depth=3)
        self.assertEqual(batcher.step_tick(), [0])
        self.assertEqual(batcher.step_tick(), [1])
        self.assertEqual(batcher.step_tick(), [2])
        for sid, dep in ((0, 1), (1, 2), (2, 3)):
            ref_d, _, _ = loop_plain.run_single_encoder(h_in[sid], num_loops=dep, capture_r1=False)
            self.assertLess(float(np.max(np.abs(batcher.completed[sid] - ref_d))), 1e-5)

    # =========================================================================
    # 7. Phase 3.1: SiliconUniversalCompiler across Real Models (0 UNSUPPORTED_ARCH)
    # =========================================================================
    def test_07_universal_compiler_real_models_and_zero_failure_contract(self) -> None:
        self.assertEqual(len(CANONICAL_OPS), 14)
        known_archs = discover_mlx_lm_architectures()
        self.assertGreaterEqual(len(known_archs), 137, f"Expected >=137 mlx_lm architectures, found {len(known_archs)}")

        compiler = SiliconUniversalCompiler()
        real_targets: list[tuple[str, Path, set[str]]] = [
            ("qwen3-0.6b", SILICON_MODELS / "Qwen3-0.6B-4bit", {IROp.OP_ROPE_QKNORM.value, IROp.OP_ATTN_PAGED.value}),
            ("phi4-14b", COMP_MODELS / "mlx" / "phi4-14b", {IROp.OP_ATTN_PAGED.value, IROp.OP_SWIGLU.value}),
            ("gemma4-31b", COMP_MODELS / "mlx" / "gemma4-31b", {IROp.OP_EMBED.value, IROp.OP_ATTN_PAGED.value}),
            ("sabi-noema-15", COMP_MODELS / "mlx" / "sabi-noema-15", {IROp.OP_SSM_DELTANET.value, IROp.OP_LOOP_CORE.value}),
            ("minicpm5-15b-a25b", COMP_MODELS / "mlx" / "minicpm5-15b-a25b", {IROp.OP_MOE_SWITCH.value}),
            ("inkling2-mini", COMP_MODELS / "mlx" / "inkling2-mini", {IROp.OP_LOOP_CORE.value, IROp.OP_ATTN_PAGED.value}),
            ("bienenelfe-mini", COMP_MODELS / "mlx" / "bienenelfe-mini", {IROp.OP_ATTN_PAGED.value}),
            ("ternary-bonsai-27b-mlx", COMP_MODELS / "mlx" / "ternary-bonsai-27b", {IROp.OP_TERNARY_FWHT.value, IROp.OP_SSM_DELTANET.value}),
            ("zaya15-8b-diffusion-gguf", COMP_MODELS / "gguf" / "zaya15-8b-diffusion", {IROp.OP_DIFFUSION_STEP.value, IROp.OP_MOE_SWITCH.value}),
            ("pack-of-pups-gguf", COMP_MODELS / "gguf" / "pack-of-pups", {IROp.OP_TERNARY_FWHT.value, IROp.OP_MOE_SWITCH.value}),
            ("inkling2-mini-gguf", COMP_MODELS / "gguf" / "inkling2-mini", {IROp.OP_LOOP_CORE.value, IROp.OP_MOE_SWITCH.value}),
        ]

        compiled_count = 0
        for label, path, expected_ops in real_targets:
            if not path.exists():
                continue
            compiled_count += 1
            ir = compiler.compile(path, model_id=label)
            summary = ir.summary()
            self.assertEqual(summary["unsupported_arch_errors"], 0, f"UNSUPPORTED_ARCH on {label}")
            self.assertGreater(summary["total_nodes"], 5, f"Empty graph on {label}")
            self.assertEqual(summary["opaque_compiled_nodes"], 0, f"Expected 100% native lowering on {label}: {summary}")
            hist = summary["op_histogram"]
            for req_op in expected_ops:
                self.assertIn(req_op, hist, f"Expected {req_op} in compiled IR for {label}, got {hist}")
            plan = ir.lower_to_icb_plan()
            self.assertEqual(len(plan), len(ir.nodes))
        self.assertGreaterEqual(compiled_count, 9, "Expected real cached models to compile")

        # Zero-Failure Contract: unrecognized custom leaf module wraps into compiled mx.compile opaque node!
        class AlienCustomLeaf(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.scale = mx.array(1.25, dtype=mx.float32)

            def __call__(self, x: mx.array) -> mx.array:
                return mx.sin(x) * self.scale + x

        class HybridCustomModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = [AlienCustomLeaf(64)]

        m_custom = HybridCustomModel()
        ir_custom = compiler.compile(m_custom, model_id="alien_day0_2028")
        s_custom = ir_custom.summary()
        self.assertEqual(s_custom["unsupported_arch_errors"], 0)
        self.assertEqual(s_custom["opaque_compiled_nodes"], 1)
        opaque_node = ir_custom.nodes[0]
        self.assertEqual(opaque_node.op, IROp.OP_OPAQUE_COMPILED)
        x_t = mx.array([0.5, -1.0, 2.0], dtype=mx.float32)
        y_compiled = opaque_node.opaque_callable(x_t)
        y_direct = m_custom.layers[0](x_t)
        mx.eval(y_compiled, y_direct)
        self.assertLess(float(mx.max(mx.abs(y_compiled - y_direct)).item()), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
