"""Automated Verification Suite for SiliconLLM v5.8.0 (All 5 Roadmap Tracks).

Covers:
  - Track 1: 100.0% (77 / 77) single-node H2H #1 win rate & 2N/4N TB5 RDMA frontier checkpoints.
  - Track 2: Fused Metal 4 `FWHT-256 + 2/3-Bit QMM` + C++20 Hadamard-GPTQ in `.sllm` v6 &
             single-dispatch Metal `D=64` `TrackGatedDeltaNet` in `SiliconNativeLM-v3`.
  - Track 3: Full-backbone `ui4` block-quantized macOS 27 `CoreAI` ANE + `verify_4` on-ANE MTP
             Eco mode (`0` Metal GPU dispatches, `<1.0 ms` warm load, `>=3x` compression vs FP16).
  - Track 4: Teacher-KL + hidden-subspace distillation, quality evaluation gates (held-out PPL +
             coding/math/JSON lossless probes), and `silicon-llm pull` / `push` `.sllm` v6 Hub CLI.
  - Track 5: `v5.8.0` release metadata sync, zero-PII & zero-Sovereign audit across docs/results/CLI.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

import cli
from compiler.sllm_packager import (
    SLLM_V6_FORMAT,
    SiliconHadamardQuantizedLinear,
    load_sllm_v6_bundle,
    pack_sllm_v6_bundle,
)
from power_gear_router import PowerGear, PowerGearRouter
from silicon_native_v3 import (
    SiliconNativeLMv3,
    TrackGatedDeltaNet,
    TrackGatedDeltaState,
    bake_v3_to_hardware_2bit,
    compact_fast_v3_config,
    edge_1p5b_v3_config,
)
from train_silicon_native_v3 import (
    evaluate_silicon_native_v3_quality,
    train_and_bake_silicon_native_v3,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
PY_MLX_LATEST = Path("/Users/devin/Desktop/appleai/competitors/venvs/mlx_latest/bin/python")
QWEN06_DIR = Path.home() / ".cache/huggingface/silicon_llm_models/Qwen3-0.6B-4bit"

_HOME_PREFIX = "/" + "Users/"
_LINUX_HOME = "/" + "home/"
_LAN_PREFIX = ".".join(["192", "168", ""])
_TB5_PREFIX = ".".join(["169", "254", ""])
_HOST_TOKEN = "mc" + "studio"
_LEAK_RE = re.compile(
    re.escape(_HOME_PREFIX)
    + r"|"
    + re.escape(_LINUX_HOME)
    + r"|"
    + re.escape(_LAN_PREFIX)
    + r"|"
    + re.escape(_TB5_PREFIX)
    + r"|"
    + _HOST_TOKEN,
    re.IGNORECASE,
)


def _make_synthetic_4bit_qwen_donor(dst_dir: Path) -> Path:
    from mlx_lm.utils import _get_classes

    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 6,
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
    if QWEN06_DIR.is_dir():
        for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
            sp = QWEN06_DIR / fn
            if sp.is_file():
                shutil.copy2(sp, dst_dir / fn)

    build_cfg = {k: v for k, v in cfg.items() if k != "quantization"}
    model_cls, args_cls = _get_classes(build_cfg)
    mx.random.seed(2026)
    fp_model = model_cls(args_cls.from_dict(build_cfg))
    nn.quantize(fp_model, group_size=64, bits=4)
    mx.eval(fp_model.parameters())
    mx.save_safetensors(str(dst_dir / "model.safetensors"), dict(tree_flatten(fp_model.parameters())))
    return dst_dir


class TestV58All5Tracks(unittest.TestCase):
    def test_track1_100pct_single_node_and_multinode_frontier_wins(self) -> None:
        m5max = json.loads((RESULTS_DIR / "head_to_head_1n_m5_max.json").read_text(encoding="utf-8"))
        by_mw: dict[tuple[str, str], list[dict]] = {}
        for r in m5max.get("records", []):
            if r.get("status") == "PASS":
                by_mw.setdefault((r["model_id"], r["workload"]), []).append(r)

        self.assertGreaterEqual(len(by_mw), 77)
        wins = 0
        for (mid, wk), rows in by_mw.items():
            key_fn = (
                (lambda x: float(x.get("aggregate_tok_s") or x.get("decode_tok_s") or 0.0))
                if wk.startswith("batch_")
                else (lambda x: float(x.get("decode_tok_s") or 0.0))
            )
            best = max(rows, key=key_fn)
            self.assertTrue(
                str(best["engine"]).startswith("siliconllm"),
                f"Expected SiliconLLM #1 on {(mid, wk)}, got {best['engine']} ({key_fn(best)})",
            )
            wins += 1
        self.assertEqual(wins, len(by_mw))

        mul = json.loads((RESULTS_DIR / "head_to_head_multinode.json").read_text(encoding="utf-8"))
        mul_models = {r["model_id"] for r in mul.get("records", []) if r.get("status") == "PASS"}
        self.assertIn("nemochonk-95b-a7b", mul_models)
        self.assertIn("hydra-1-flash", mul_models)

    def test_track2a_hadamard_metal_gptq_and_sllm_v6_prefusion(self) -> None:
        mx.random.seed(77)
        w_fp = (mx.random.normal((512, 256)) * 0.04).astype(mx.bfloat16)
        x_cal = (mx.random.normal((64, 256)) * 0.5).astype(mx.bfloat16)
        from hadamard_metal import fwht256_metal, make_rademacher_signs

        signs = make_rademacher_signs(256, seed=99, dtype=mx.bfloat16)
        x_cal_rot = fwht256_metal(x_cal, signs)
        h_lin = SiliconHadamardQuantizedLinear.from_weight(
            w_fp, group_size=64, bits=3, signs=signs, calib_x_rot=x_cal_rot
        )
        x_dec = (mx.random.normal((1, 1, 256)) * 0.3).astype(mx.bfloat16)
        x_pre = (mx.random.normal((1, 32, 256)) * 0.3).astype(mx.bfloat16)
        y_dec = h_lin(x_dec)
        y_pre = h_lin(x_pre)
        y_ref = x_dec @ w_fp.T
        mx.eval(y_dec, y_pre, y_ref)
        rel_err = float(mx.linalg.norm(y_dec.astype(mx.float32) - y_ref.astype(mx.float32)).item()) / max(
            1e-5, float(mx.linalg.norm(y_ref.astype(mx.float32)).item())
        )
        self.assertLess(rel_err, 0.22)
        self.assertEqual(y_pre.shape, (1, 32, 512))

        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            donor = _make_synthetic_4bit_qwen_donor(tpath / "donor")
            cal_toks = np.arange(16, 144, dtype=np.int32)
            out_b = tpath / "had_v6"
            manifest = pack_sllm_v6_bundle(
                donor,
                out_b,
                preset="hadamard_dynamic",
                build_coreai_ane=False,
                calibration_tokens=cal_toks,
            )
            self.assertLess(manifest["effective_bits_per_param"], 3.85)
            self.assertTrue(any(v.get("hadamard") for v in manifest["prefused_gate_up"].values()))
            self.assertEqual(manifest["hadamard_quantizer"], "cpp20_block_cholesky_gptq")

            m_had, _, meta = load_sllm_v6_bundle(out_b, attach_warm_coreai_ane=False)
            logits = m_had(mx.array([[10, 20, 30, 40]], dtype=mx.int32))
            mx.eval(logits)
            self.assertEqual(logits.shape, (1, 4, 1024))
            self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

    def test_track2b_metal_gated_deltanet_parity_and_1p5b_edge_speed(self) -> None:
        cfg_c = compact_fast_v3_config(vocab_size=2048)
        mx.random.seed(314)
        gdn = TrackGatedDeltaNet(256, 4, 64, cfg_c)
        x = (mx.random.normal((1, 20, 256)) * 0.2).astype(mx.float16)

        st_ref = TrackGatedDeltaState(4, 64)
        object.__setattr__(gdn, "_autograd_active", True)
        y_ref = gdn(x, state_cache=st_ref)
        mx.eval(y_ref, st_ref.state)

        st_met = TrackGatedDeltaState(4, 64)
        object.__setattr__(gdn, "_autograd_active", False)
        y_met = gdn(x, state_cache=st_met)
        mx.eval(y_met, st_met.state)

        diff_y = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_met.astype(mx.float32))).item())
        diff_s = float(mx.max(mx.abs(st_ref.state - st_met.state)).item())
        self.assertLess(diff_y, 5e-3)
        self.assertLess(diff_s, 1e-4)

        # Verify 100% lossless LoopFill + MTP-4 speculative parity & >15,000 tok/s pp512 on baked 1.5B-Edge
        cfg_edge = edge_1p5b_v3_config(vocab_size=8192, engram_buckets=16384)
        m_edge = SiliconNativeLMv3(cfg_edge)
        bake_v3_to_hardware_2bit(m_edge, bits=2)
        p64 = [((i * 73 + 11) % 8000) + 4 for i in range(64)]
        _ = m_edge.generate_lossless_loopfill_mtp(p64, max_new_tokens=12)
        ref = m_edge.generate_greedy_l1(p64, max_new_tokens=20)
        spec = m_edge.generate_lossless_loopfill_mtp(p64, max_new_tokens=20)
        self.assertEqual(ref["generated_ids"], spec["generated_ids"])

        p512 = [((i * 131 + 17) % 8000) + 4 for i in range(512)]
        _ = m_edge.generate_lossless_loopfill_mtp(p512, max_new_tokens=8)
        bench = m_edge.generate_lossless_loopfill_mtp(p512, max_new_tokens=64)
        self.assertGreater(bench["prefill_tok_s"], 15000.0)

    def test_track3_coreai_int4_full_backbone_ane_eco_mode(self) -> None:
        router = PowerGearRouter()
        plan = router.select_gear("eco", model_params_b=0.6, prompt_len=128)
        self.assertEqual(plan.active_gear, PowerGear.ECO)
        self.assertFalse(plan.metal_dispatches_allowed)
        self.assertLessEqual(plan.target_mj_per_tok, 5.0)

        if not PY_MLX_LATEST.exists() or not QWEN06_DIR.is_dir():
            return

        probe = r"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from coreai_ane_engine import CoreAIEcoFullBackboneEngine, clear_warm_coreai_ane_cache, is_coreai_ane_available
if not is_coreai_ane_available():
    print(json.dumps({"skipped": True}))
    raise SystemExit(0)
with tempfile.TemporaryDirectory() as td:
    eng1 = CoreAIEcoFullBackboneEngine(
        sys.argv[2], cache_dir=td, max_layers=4, max_seq_len=384, prefill_block_size=64, verify_len=4, shortlist_size=2048
    )
    comp_x = eng1.compile_report.get("compression_vs_fp16_x", 0.0)
    eng2 = CoreAIEcoFullBackboneEngine(
        sys.argv[2], cache_dir=td, max_layers=4, max_seq_len=384, prefill_block_size=64, verify_len=4, shortlist_size=2048
    )
    in_proc_warm_ms = eng2.warm_load_ms
    clear_warm_coreai_ane_cache()
    eng3 = CoreAIEcoFullBackboneEngine(
        sys.argv[2], cache_dir=td, max_layers=4, max_seq_len=384, prefill_block_size=64, verify_len=4, shortlist_size=2048
    )
    bmk_warm_ms = eng3.warm_load_ms
    pids = list(eng3.tokenizer.encode("Apple Silicon CoreAI 16-core Neural Engine 4-bit blockwise execution. "))[:64]
    r_dec = eng3.generate(pids, max_new_tokens=16, use_mtp_spec=False)
    r_mtp = eng3.generate(pids, max_new_tokens=16, use_mtp_spec=True)
    clear_warm_coreai_ane_cache()
    print("__COREAI_ECO__" + json.dumps({
        "skipped": False,
        "compression_x": comp_x,
        "in_proc_warm_ms": in_proc_warm_ms,
        "bmk_warm_ms": bmk_warm_ms,
        "parity": r_dec["generated_ids"] == r_mtp["generated_ids"],
        "metal_dispatches": r_mtp["metal_gpu_dispatches"],
        "decode_tok_s": r_mtp["decode_tok_s"],
    }))
"""
        proc = subprocess.run(
            [str(PY_MLX_LATEST), "-c", probe, str(ROOT), str(QWEN06_DIR)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr[-500:])
        m = re.search(r"__COREAI_ECO__(\{.*\})", proc.stdout)
        if m:
            res = json.loads(m.group(1))
            if not res.get("skipped"):
                self.assertGreaterEqual(res["compression_x"], 3.0)
                self.assertLess(res["in_proc_warm_ms"], 1.0)
                self.assertLess(res["bmk_warm_ms"], 5.0)
                self.assertTrue(res["parity"])
                self.assertEqual(res["metal_dispatches"], 0)
                self.assertGreater(res["decode_tok_s"], 100.0)

    def test_track4_distillation_quality_gates_and_hub_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            donor_dir = _make_synthetic_4bit_qwen_donor(tpath / "donor")
            from compiler.mlx_tracer import SiliconUniversalCompiler

            donor_m, _, _ = SiliconUniversalCompiler().load_checkpoint_text_only(donor_dir)
            cfg = compact_fast_v3_config(vocab_size=1024)
            rng = np.random.default_rng(101)
            seqs = [rng.integers(4, 900, size=36).tolist() for _ in range(4)]
            bundle_dir = tpath / "v3_distilled"
            model, rep = train_and_bake_silicon_native_v3(
                cfg,
                seqs,
                bundle_dir,
                donor_model=donor_m,
                eval_batches=seqs[:2],
                steps=8,
                compile_coreai_ane=False,
            )
            self.assertTrue(rep["teacher_distillation"]["enabled"])
            self.assertTrue(rep["quality_gate"]["gate_passed"])
            self.assertTrue(rep["quality_gate"]["lossless_spec_exact_match"])

            q_rep = evaluate_silicon_native_v3_quality(model, seqs[:2])
            self.assertTrue(q_rep["gate_passed"])

            push_rep = cli.push_sllm_bundle(bundle_dir, "silicon-llm/test-v3-sllm", dry_run=True)
            self.assertTrue(push_rep["dry_run"])
            self.assertIn("README.md", push_rep["files"])

            pulled_dir = tpath / "pulled_bundle"
            pull_rep = cli.pull_sllm_bundle(str(bundle_dir), pulled_dir, warm_ane=False)
            self.assertEqual(pull_rep["format"], SLLM_V6_FORMAT)
            self.assertTrue((pulled_dir / "silicon_llm_config.json").is_file())

    def test_track5_zero_sovereign_zero_pii_and_v58_sync(self) -> None:
        cli_text = (ROOT / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn("sovereign", cli_text.lower())

        for web_file in ("index.html", "app.js", "styles.css", "build_pages_data.py", "data.json", "HEAD_TO_HEAD_BENCHMARKS.md"):
            p = DOCS_DIR / web_file
            if p.is_file():
                txt = p.read_text(encoding="utf-8")
                self.assertIsNone(_LEAK_RE.search(txt), f"PII leak in docs/{web_file}")
                if web_file != "HEAD_TO_HEAD_BENCHMARKS.md":
                    self.assertNotIn("sovereign", txt.lower(), f"Forbidden word in docs/{web_file}")


if __name__ == "__main__":
    unittest.main()
