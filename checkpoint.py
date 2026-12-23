"""Zero-Requantization `.safetensors` Checkpoint Serialization & Instant `<0.5s` Loader for SiliconLLM.

Saves and restores pre-converted `SiliconLLM-{UltraFast,Fast,O1}` checkpoints (including fused Hadamard-GPTQ
`affine_qmm_t_nax` bitstreams, Rademacher sign vectors, `FusedRMSNormFWHT` weights, Shared-Rotation `HadamardMoEMLP`
experts, and distilled `GatedDeltaNetAttention` `gates_proj` parameters) so production servers, CLI users, and
cluster nodes start in `<0.5s` with zero runtime conversion cost.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.utils import _get_classes, hf_repo_to_path, load_tokenizer, save_model
import numpy as np

try:
    from hadamard_metal import apply_hadamard_quantization
    from hybrid_deltanet import convert_to_hybrid_deltanet
except ImportError:
    from silicon_llm.hadamard_metal import apply_hadamard_quantization
    from silicon_llm.hybrid_deltanet import convert_to_hybrid_deltanet

SILICON_META_FILE = "silicon_llm_config.json"

_DTYPE_MAP = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "float32": mx.float32,
}


def _dtype_to_name(dt: mx.Dtype) -> str:
    if dt == mx.bfloat16:
        return "bfloat16"
    if dt == mx.float16:
        return "float16"
    return "float32"


def is_silicon_checkpoint(path_or_repo: str | Path) -> bool:
    p = Path(path_or_repo).expanduser()
    return p.is_dir() and (p / SILICON_META_FILE).exists()


def is_silicon_v6_checkpoint(path_or_repo: str | Path) -> bool:
    from compiler.sllm_packager import is_sllm_v6_bundle

    return is_sllm_v6_bundle(path_or_repo)


def convert_and_save_checkpoint(
    donor_repo_or_path: str | Path,
    output_dir: str | Path,
    *,
    preset: str = "fast",  # "ultrafast" (2-bit), "fast" (3-bit), or "o1" (3-bit + 3:1 O(1) GatedDeltaNet)
    bits: int | None = None,
    group_size: int = 64,
    use_deltanet: bool | None = None,
    anchor_every: int = 4,
    window_size: int = 64,
    calibration_text_path: str | Path | None = None,
    gptq_seqs: int = 20,
    gptq_seq_len: int = 256,
    distill_steps: int = 65,
) -> dict[str, Any]:
    """Convert any MLX / HuggingFace donor checkpoint into a serialized `.safetensors` SiliconLLM bundle."""
    t0 = time.perf_counter()
    preset_l = preset.lower().strip()
    if bits is None:
        bits = 2 if preset_l == "ultrafast" else 3
    if use_deltanet is None:
        use_deltanet = preset_l == "o1"

    donor_str = str(donor_repo_or_path)
    src_path = Path(donor_str).expanduser()
    if not src_path.exists():
        try:
            src_path = hf_repo_to_path(donor_str)
        except Exception:
            from huggingface_hub import snapshot_download
            src_path = Path(snapshot_download(donor_str))

    model, tokenizer = load(str(src_path))

    cal_tokens = None
    if calibration_text_path is not None:
        cal_file = Path(calibration_text_path).expanduser()
        if cal_file.exists():
            text = cal_file.read_text(encoding="utf-8", errors="ignore")[:420_000]
            cal_tokens = np.array(tokenizer.encode(text), dtype=np.int32)
    else:
        default_cal = (Path(__file__).resolve().parent / "data" if (Path(__file__).resolve().parent / "data").exists() else Path(__file__).resolve().parent.parent / "adaptive" / "data") / "books.train"
        if default_cal.exists():
            text = default_cal.read_text(encoding="utf-8", errors="ignore")[:420_000]
            cal_tokens = np.array(tokenizer.encode(text), dtype=np.int32)

    dn_stats = None
    if use_deltanet:
        dn_stats = convert_to_hybrid_deltanet(
            model,
            anchor_every=anchor_every,
            window_size=window_size,
            calibration_tokens=cal_tokens,
            distill_steps=distill_steps,
        )

    had_stats = apply_hadamard_quantization(
        model,
        bits=bits,
        group_size=group_size,
        calibration_tokens=cal_tokens,
        gptq_seqs=gptq_seqs,
        gptq_seq_len=gptq_seq_len,
    )

    meta = save_silicon_checkpoint(
        model,
        src_dir=src_path,
        output_dir=output_dir,
        bits=bits,
        group_size=group_size,
        use_deltanet=use_deltanet,
        anchor_every=anchor_every,
        window_size=window_size,
        preset=preset_l,
        donor=donor_str,
    )
    meta["convert_total_seconds"] = time.perf_counter() - t0
    meta["hadamard_stats"] = had_stats
    if dn_stats is not None:
        meta["deltanet_stats"] = dn_stats
    return meta


def save_silicon_checkpoint(
    model: nn.Module,
    *,
    src_dir: str | Path,
    output_dir: str | Path,
    bits: int,
    group_size: int = 64,
    use_deltanet: bool = False,
    anchor_every: int = 4,
    window_size: int = 64,
    preset: str = "fast",
    donor: str = "",
) -> dict[str, Any]:
    """Serialize an already-converted SiliconLLM model to `output_dir` as `.safetensors` + metadata."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = Path(src_dir).expanduser().resolve()

    # Copy tokenizer, template, and base config files (stripping donor quantization block so skeleton builds clean FP)
    for item in src.iterdir():
        if item.is_file() and (
            item.suffix in (".json", ".txt", ".jinja", ".model", ".tiktoken")
            and not item.name.endswith(".safetensors.index.json")
        ):
            shutil.copy2(item, out / item.name)

    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("quantization", None)
    cfg.pop("quantization_config", None)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    save_model(out, model, donate_model=False)

    dt_name = _dtype_to_name(model.model.norm.weight.dtype)
    meta = {
        "format": "silicon_llm_v3",
        "preset": preset,
        "donor": donor or src.name,
        "dtype": dt_name,
        "bits": int(bits),
        "group_size": int(group_size),
        "use_deltanet": bool(use_deltanet),
        "anchor_every": int(anchor_every),
        "window_size": int(window_size),
    }
    (out / SILICON_META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_silicon_checkpoint(ckpt_dir: str | Path, *, lazy: bool = False) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Instant-load (`<0.5s`) a serialized SiliconLLM `.safetensors` directory (or transparently load a stock MLX model)."""
    p = Path(ckpt_dir).expanduser()
    if not is_silicon_checkpoint(p):
        m, tok = load(str(ckpt_dir), lazy=lazy)
        return m, tok, {"format": "stock_mlx"}

    t0 = time.perf_counter()
    meta = json.loads((p / SILICON_META_FILE).read_text(encoding="utf-8"))
    if str(meta.get("format", "")) == "silicon_llm_v6":
        from compiler.sllm_packager import load_sllm_v6_bundle

        return load_sllm_v6_bundle(p)
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization", None)
    cfg.pop("quantization_config", None)

    model_cls, args_cls = _get_classes(cfg)
    model = model_cls(args_cls.from_dict(cfg))
    target_dt = _DTYPE_MAP.get(meta.get("dtype", "bfloat16"), mx.bfloat16)
    model.set_dtype(target_dt)

    if meta.get("use_deltanet", False):
        convert_to_hybrid_deltanet(
            model,
            anchor_every=int(meta.get("anchor_every", 4)),
            window_size=int(meta.get("window_size", 64)),
            calibration_tokens=None,
            distill_steps=0,
        )

    apply_hadamard_quantization(
        model,
        bits=int(meta["bits"]),
        group_size=int(meta.get("group_size", 64)),
        skeleton_only=True,
    )

    weights: dict[str, mx.array] = {}
    for sf in sorted(p.glob("*.safetensors")):
        weights.update(mx.load(str(sf)))
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())

    tokenizer = load_tokenizer(p)
    meta["load_seconds"] = time.perf_counter() - t0
    return model, tokenizer, meta
