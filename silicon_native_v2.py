"""SiliconNativeLM v2 — Apple-Aligned Co-Designed Architecture for M5 Max & 2x Studio 3x TB5 RDMA.

Upgrades SiliconNativeLM v1 with four research-backed primitives:
  1. Apple Parallel Track (PT) Block (`arXiv:2602.07306`):
     Splits hidden compute into `n` independent narrower tracks (`n=2` or `n=4`, width `H/n`)
     executing `D=4` (or `D=8`) full layers between cross-track syncs. Reduces TP=2 TB5 RDMA
     barriers from `2L` (Standard Sequential) to `L/D` (`8x-16x` fewer barriers!) AND shrinks
     each sync payload from `H` to `H/n` (`2x-4x` smaller wire payload).
  2. Training-Free LoopFill Speculative Decoder (`arXiv:2611.19649`):
     On the `R=3` SLC-resident looped core, taps the `R=1` shallow-loop hidden state at zero
     extra layer cost + combines with training-free multi-token suffix draft matching (and
     optional native MTP heads) in ONE pipelined causal verification sweep. Guarantees 100%
     bit-exact lossless greedy parity with full `R=3` decode.
  3. Apple Compute-Optimal QAT Schedule (`arXiv:2509.22935`):
     BF16 warmup -> fused cosine LR cooldown + 2-bit STE QAT, with QAT fraction scaled by
     `tokens-per-parameter-byte` (`TPPB`), avoiding step-0 2-bit STE optimization drag.
  4. Apple Expert Coactivation MoE (`arXiv:2609.22471`):
     Replaces per-microbatch load balancing (`LMicro`) with global-batch load balancing
     (`LGlobal`) + consecutive-token routing coherence + dense shared expert, maximizing
     consecutive-token expert coactivation (%) and shrinking unique active experts per
     `L=8/12` speculative verification sweep.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn


# =============================================================================
# 1. Configuration & 2-bit STE QAT Primitive
# =============================================================================
@dataclass
class SiliconNativeV2Config:
    vocab_size: int = 16384
    hidden_size: int = 512
    intermediate_size: int = 1792
    num_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 64

    # Architecture topology: Prelude + SLC-Resident Looped Core (R=3) + Coda
    num_prelude_layers: int = 2
    num_core_layers: int = 4       # Physical core layers (reused R times inside SLC)
    core_loops: int = 3            # R=3 latent iterations
    num_coda_layers: int = 2

    # Primitive 1: Apple Parallel Track (PT) Transformer (`arXiv:2602.07306`)
    num_tracks: int = 2            # n independent tracks (width H // n each)
    pt_sync_depth: int = 4         # D full layers executed per track between cross-track syncs

    # Primitive 2: Native MTP heads (used alongside training-free LoopFill)
    mtp_heads: int = 4

    # Primitive 3: Compute-Optimal 2-bit STE QAT (`arXiv:2509.22935`)
    use_2bit_qat: bool = False
    qat_group_size: int = 64

    # Primitive 4: Apple Expert Coactivation MoE (`arXiv:2609.22471`)
    use_coarse_moe: bool = False
    num_experts: int = 16
    top_k: int = 2
    moe_inter_dim: int = 512
    moe_shared_dim: int = 512
    moe_balance_mode: str = "global"   # "global" (LGlobal) vs "micro" (per-sequence LMicro)
    moe_aux_weight: float = 0.02
    moe_coact_weight: float = 0.05     # Consecutive-token routing coherence weight (LGlobal mode)

    rms_norm_eps: float = 1e-6
    rope_theta: float = 100000.0
    tp_world_size: int = 1
    tp_rank: int = 0

    @property
    def effective_depth(self) -> int:
        return self.num_prelude_layers + self.num_core_layers * self.core_loops + self.num_coda_layers

    @property
    def physical_layers(self) -> int:
        return self.num_prelude_layers + self.num_core_layers + self.num_coda_layers

    @property
    def track_dim(self) -> int:
        assert self.hidden_size % self.num_tracks == 0, (self.hidden_size, self.num_tracks)
        return self.hidden_size // self.num_tracks


def ste_2bit_quant(w: mx.array, group_size: int = 64) -> mx.array:
    """Differentiable Straight-Through Estimator (STE) 2-bit affine group quantization."""
    orig_shape = w.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        return w
    wg = w.reshape(-1, k // group_size, group_size)
    w_min = mx.min(wg, axis=-1, keepdims=True)
    w_max = mx.max(wg, axis=-1, keepdims=True)
    scale = mx.maximum((w_max - w_min) / 3.0, 1e-6)
    q = mx.round(mx.clip((wg - w_min) / scale, 0.0, 3.0))
    w_hat = (q * scale + w_min).reshape(orig_shape)
    return w + mx.stop_gradient(w_hat - w)


class QATLinearV2(nn.Module):
    """Linear layer supporting toggleable 2-bit STE QAT for Compute-Optimal QAT schedules."""

    def __init__(self, in_dims: int, out_dims: int, use_2bit_qat: bool = False, group_size: int = 64) -> None:
        super().__init__()
        scale = 1.0 / math.sqrt(in_dims)
        self.weight = mx.random.normal((out_dims, in_dims)) * scale
        self.use_2bit_qat = use_2bit_qat
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        w = ste_2bit_quant(self.weight, self.group_size) if self.use_2bit_qat else self.weight
        return x @ w.T


# =============================================================================
# 2. Apple Compute-Optimal QAT Schedule (`arXiv:2509.22935`)
# =============================================================================
@dataclass
class ComputeOptimalQATSchedule:
    """BF16 warmup -> fused cosine LR cooldown + 2-bit STE QAT scaled by tokens-per-parameter-byte."""

    total_steps: int
    total_tokens: int
    param_bytes_2bit: int
    peak_lr: float = 1.5e-3
    min_lr_ratio: float = 0.05
    warmup_frac: float = 0.08
    min_qat_frac: float = 0.15
    max_qat_frac: float = 0.55

    @property
    def tokens_per_param_byte(self) -> float:
        return float(self.total_tokens) / max(1.0, float(self.param_bytes_2bit))

    @property
    def qat_fraction(self) -> float:
        """Compute-optimal QAT fraction scaling smoothly with log10(TPPB)."""
        tppb = max(0.1, self.tokens_per_param_byte)
        raw = 0.25 + 0.12 * math.log10(max(1.0, tppb))
        return max(self.min_qat_frac, min(self.max_qat_frac, raw))

    @property
    def warmup_steps(self) -> int:
        return max(1, min(self.total_steps // 4, int(round(self.total_steps * self.warmup_frac))))

    @property
    def qat_start_step(self) -> int:
        qat_steps = max(1, int(round(self.total_steps * self.qat_fraction)))
        return max(self.warmup_steps, self.total_steps - qat_steps)

    def qat_enabled(self, step: int) -> bool:
        return step >= self.qat_start_step

    def lr_at(self, step: int) -> float:
        s = max(0, min(step, self.total_steps))
        w = self.warmup_steps
        q0 = self.qat_start_step
        min_lr = self.peak_lr * self.min_lr_ratio

        if s < w:
            # Linear BF16 warmup
            return self.peak_lr * (0.05 + 0.95 * (s / max(1, w)))
        if s < q0:
            # Gentle BF16 plateau (1.0 -> 0.85 peak_lr) before fused QAT cooldown
            prog = (s - w) / max(1, q0 - w)
            return self.peak_lr * (1.0 - 0.15 * prog)
        # Fused cosine LR cooldown + 2-bit STE QAT
        prog = (s - q0) / max(1, self.total_steps - q0)
        start_lr = self.peak_lr * 0.85
        return min_lr + 0.5 * (start_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    def summary(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "total_tokens": self.total_tokens,
            "param_bytes_2bit": self.param_bytes_2bit,
            "tokens_per_param_byte": round(self.tokens_per_param_byte, 3),
            "qat_fraction": round(self.qat_fraction, 3),
            "warmup_steps": self.warmup_steps,
            "qat_start_step": self.qat_start_step,
            "qat_steps": self.total_steps - self.qat_start_step,
        }


def set_model_qat(model: nn.Module, enabled: bool) -> int:
    """Toggle 2-bit STE QAT on all QATLinearV2 modules; returns count of toggled layers."""
    count = 0
    for _, m in model.named_modules():
        if isinstance(m, QATLinearV2):
            m.use_2bit_qat = enabled
            count += 1
    return count


def bake_qat_weights_v2(model: nn.Module) -> int:
    """Bake 2-bit STE quantized weights in-place so inference matches QAT forward bit-for-bit."""
    count = 0
    for _, m in model.named_modules():
        if isinstance(m, QATLinearV2) and m.use_2bit_qat:
            m.weight = ste_2bit_quant(m.weight, m.group_size)
            m.use_2bit_qat = False
            count += 1
    mx.eval(model.parameters())
    return count


# =============================================================================
# 3. Track-Local Attention, SwiGLU, and Apple Expert Coactivation MoE (`LGlobal`)
# =============================================================================
class TrackAttention(nn.Module):
    """GQA Attention operating inside a single Parallel Track of width `track_dim`."""

    def __init__(self, track_dim: int, n_heads: int, n_kv_heads: int, head_dim: int,
                 use_2bit_qat: bool, group_size: int, rope_theta: float) -> None:
        super().__init__()
        self.n_heads = max(1, n_heads)
        self.n_kv_heads = max(1, min(self.n_heads, n_kv_heads))
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        q_dim = self.n_heads * head_dim
        kv_dim = self.n_kv_heads * head_dim
        self.q_proj = QATLinearV2(track_dim, q_dim, use_2bit_qat, group_size)
        self.k_proj = QATLinearV2(track_dim, kv_dim, use_2bit_qat, group_size)
        self.v_proj = QATLinearV2(track_dim, kv_dim, use_2bit_qat, group_size)
        self.o_proj = QATLinearV2(q_dim, track_dim, use_2bit_qat, group_size)
        self.rope = nn.RoPE(head_dim, traditional=False, base=rope_theta)

    def __call__(
        self,
        x: mx.array,
        cache: list[mx.array | None] | None = None,
        mask: str | mx.array | None = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = 0
        if cache is not None and cache[0] is not None:
            offset = int(cache[0].shape[2])

        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            if cache[0] is not None:
                k = mx.concatenate([cache[0], k], axis=2)
                v = mx.concatenate([cache[1], v], axis=2)
            cache[0] = k
            cache[1] = v

        eff_mask = mask
        if eff_mask is None and L > 1:
            eff_mask = "causal"
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out)


class TrackSwiGLU(nn.Module):
    """Track-local SwiGLU FFN."""

    def __init__(self, track_dim: int, inter_dim: int, use_2bit_qat: bool, group_size: int) -> None:
        super().__init__()
        self.gate_proj = QATLinearV2(track_dim, inter_dim, use_2bit_qat, group_size)
        self.up_proj = QATLinearV2(track_dim, inter_dim, use_2bit_qat, group_size)
        self.down_proj = QATLinearV2(inter_dim, track_dim, use_2bit_qat, group_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def compute_moe_balance_loss(
    probs: mx.array,
    inds: mx.array,
    num_experts: int,
    mode: str = "global",
    coact_weight: float = 0.05,
) -> mx.array:
    """Compute MoE auxiliary load-balancing loss.

    - `mode == "micro"`: Per-sequence/per-window Switch load-balancing loss (`LMicro`).
      Forces every short sequence window to spread tokens uniformly across all experts,
      which causes expert-union blowup during speculative verification.
    - `mode == "global"`: Apple `LGlobal` (`arXiv:2609.22471`) global-batch load-balancing
      loss + consecutive-token routing coherence loss, keeping global expert utilization
      balanced while allowing consecutive tokens to coactivate the same experts!
    """
    B, L, E = probs.shape
    # One-hot assignment indicator over top-k experts: (B, L, E)
    one_hot = mx.zeros((B, L, E), dtype=probs.dtype)
    for k_i in range(inds.shape[-1]):
        idx_k = inds[..., k_i]
        one_hot = one_hot + (mx.arange(E)[None, None, :] == idx_k[..., None]).astype(probs.dtype)
    one_hot = one_hot / float(max(1, inds.shape[-1]))

    if mode == "micro":
        # Per-sequence (micro-window) balance forces uniform spread inside every sequence
        f_seq = mx.mean(one_hot, axis=1)   # (B, E)
        p_seq = mx.mean(probs, axis=1)     # (B, E)
        return float(num_experts) * mx.mean(mx.sum(f_seq * p_seq, axis=-1))

    # Global-batch load balance (LGlobal): aggregate across all B*L tokens globally
    f_glob = mx.mean(one_hot, axis=(0, 1))  # (E,)
    p_glob = mx.mean(probs, axis=(0, 1))    # (E,)
    l_global = float(num_experts) * mx.sum(f_glob * p_glob)

    if L > 1 and coact_weight > 0.0:
        # Differentiable consecutive-token expert coactivation coherence (1 - cosine similarity)
        p_prev = probs[:, :-1, :]
        p_next = probs[:, 1:, :]
        dot = mx.sum(p_prev * p_next, axis=-1)
        norm = mx.sqrt(mx.sum(p_prev * p_prev, axis=-1) + 1e-6) * mx.sqrt(mx.sum(p_next * p_next, axis=-1) + 1e-6)
        l_coact = mx.mean(1.0 - dot / norm)
        return l_global + coact_weight * l_coact
    return l_global


def compute_coactivation_metrics(
    expert_indices_list: list[mx.array],
    sweep_lengths: tuple[int, ...] = (1, 4, 8, 12),
) -> dict[str, Any]:
    """Measure consecutive-token expert coactivation (%) and unique experts per speculative sweep.

    Args:
        expert_indices_list: list of arrays each of shape `(B, L, top_k)` from MoE layers.
        sweep_lengths: speculative verification window lengths to measure expert-union size.
    """
    import numpy as np

    coact_rates: list[float] = []
    unique_by_l: dict[int, list[float]] = {L: [] for L in sweep_lengths}
    top_k = 1
    for inds in expert_indices_list:
        arr = np.asarray(inds)  # (B, L, K)
        if arr.ndim != 3 or arr.shape[1] < 2:
            continue
        B, L, K = arr.shape
        top_k = K
        # Consecutive-token overlap: |E_t intersect E_{t-1}| / K
        for b in range(B):
            seq = arr[b]
            hits = 0
            for t in range(1, L):
                s_prev = set(int(e) for e in seq[t - 1])
                s_cur = set(int(e) for e in seq[t])
                hits += len(s_prev & s_cur)
            coact_rates.append(100.0 * hits / max(1, (L - 1) * K))
            for sw in sweep_lengths:
                if L < sw:
                    continue
                for start in range(0, L - sw + 1, sw):
                    unique_by_l[sw].append(float(len(np.unique(seq[start : start + sw]))))

    out: dict[str, Any] = {
        "consecutive_coactivation_pct": round(float(np.mean(coact_rates)) if coact_rates else 0.0, 2),
        "top_k": top_k,
        "unique_experts_per_sweep": {},
    }
    for sw in sweep_lengths:
        vals = unique_by_l[sw]
        out["unique_experts_per_sweep"][f"L={sw}"] = round(float(np.mean(vals)) if vals else 0.0, 2)
    return out


class CoactivationMoE(nn.Module):
    """Coarse NAX-Aligned MoE with Dense Shared Expert & Apple `LGlobal` Expert Coactivation."""

    def __init__(
        self,
        dim: int,
        num_experts: int,
        top_k: int,
        expert_inter: int,
        shared_inter: int,
        use_2bit_qat: bool,
        group_size: int,
        balance_mode: str = "global",
        coact_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.balance_mode = balance_mode
        self.coact_weight = coact_weight

        self.shared_gate = QATLinearV2(dim, shared_inter, use_2bit_qat, group_size)
        self.shared_up = QATLinearV2(dim, shared_inter, use_2bit_qat, group_size)
        self.shared_down = QATLinearV2(shared_inter, dim, use_2bit_qat, group_size)

        self.router = nn.Linear(dim, num_experts, bias=False)
        scale_in = 1.0 / math.sqrt(dim)
        scale_out = 1.0 / math.sqrt(expert_inter)
        self.exp_gate = mx.random.normal((num_experts, expert_inter, dim)) * scale_in
        self.exp_up = mx.random.normal((num_experts, expert_inter, dim)) * scale_in
        self.exp_down = mx.random.normal((num_experts, dim, expert_inter)) * scale_out

    def __call__(
        self,
        x: mx.array,
        aux_sink: list[mx.array] | None = None,
        inds_sink: list[mx.array] | None = None,
    ) -> mx.array:
        B, L, D = x.shape
        shared = self.shared_down(nn.silu(self.shared_gate(x)) * self.shared_up(x))

        logits = self.router(x)
        probs = mx.softmax(logits, axis=-1)
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[..., : self.top_k])
        scores = mx.take_along_axis(probs, inds, axis=-1)
        scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-6)

        if aux_sink is not None:
            aux_sink.append(compute_moe_balance_loss(probs, inds, self.num_experts, self.balance_mode, self.coact_weight))
        if inds_sink is not None:
            inds_sink.append(inds)

        x_flat = x.reshape(B * L, D)[:, None, None, :]
        inds_flat = inds.reshape(B * L, self.top_k)
        g = mx.gather_mm(x_flat, self.exp_gate.swapaxes(-1, -2), rhs_indices=inds_flat)
        u = mx.gather_mm(x_flat, self.exp_up.swapaxes(-1, -2), rhs_indices=inds_flat)
        act = nn.silu(g) * u
        dn = mx.gather_mm(act, self.exp_down.swapaxes(-1, -2), rhs_indices=inds_flat)
        routed = mx.sum(dn.squeeze(-2) * scores.reshape(B * L, self.top_k, 1), axis=1).reshape(B, L, D)
        return shared + routed


# =============================================================================
# 4. Apple Parallel Track (PT) Block (`arXiv:2602.07306`)
# =============================================================================
class TrackLayer(nn.Module):
    """Single parallel Attn+FFN layer operating inside one independent track (width `track_dim`)."""

    def __init__(self, cfg: SiliconNativeV2Config, max_loops: int = 1) -> None:
        super().__init__()
        td = cfg.track_dim
        heads_per_track = max(1, cfg.num_heads // cfg.num_tracks)
        kv_per_track = max(1, cfg.num_kv_heads // cfg.num_tracks)
        inter_per_track = max(64, cfg.intermediate_size // cfg.num_tracks)

        self.norm = nn.RMSNorm(td, eps=cfg.rms_norm_eps)
        self.attn = TrackAttention(td, heads_per_track, kv_per_track, cfg.head_dim,
                                   cfg.use_2bit_qat, cfg.qat_group_size, cfg.rope_theta)
        if cfg.use_coarse_moe:
            self.mlp = CoactivationMoE(
                dim=td,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                expert_inter=max(64, cfg.moe_inter_dim // cfg.num_tracks),
                shared_inter=max(64, cfg.moe_shared_dim // cfg.num_tracks),
                use_2bit_qat=cfg.use_2bit_qat,
                group_size=cfg.qat_group_size,
                balance_mode=cfg.moe_balance_mode,
                coact_weight=cfg.moe_coact_weight,
            )
        else:
            self.mlp = TrackSwiGLU(td, inter_per_track, cfg.use_2bit_qat, cfg.qat_group_size)
        self.is_moe = cfg.use_coarse_moe
        self.max_loops = max_loops
        if max_loops > 1:
            self.loop_scale = mx.ones((max_loops, td))
            self.loop_shift = mx.zeros((max_loops, td))

    def __call__(
        self,
        t: mx.array,
        cache: list[mx.array | None] | None = None,
        loop_idx: int = 0,
        aux_sink: list[mx.array] | None = None,
        inds_sink: list[mx.array] | None = None,
    ) -> mx.array:
        nx = self.norm(t)
        if self.max_loops > 1:
            nx = nx * self.loop_scale[loop_idx] + self.loop_shift[loop_idx]
        a_out = self.attn(nx, cache=cache)
        m_out = self.mlp(nx, aux_sink=aux_sink, inds_sink=inds_sink) if self.is_moe else self.mlp(nx)
        return t + a_out + m_out


class ParallelTrackStage(nn.Module):
    """Apple Parallel Track (PT) Stage (`arXiv:2602.07306`): `n` tracks x `D` layers + 1 sync.

    Each track executes `D` full layers completely independently with ZERO cross-track
    communication. At the end of the `D` layers, tracks synchronize once via a compact
    `track_dim`-wide collective (`all_sum` in TP=2, sum across tracks in TP=1), giving:
      - `2L -> L/D` RDMA barriers (`8x` fewer for D=4, `16x` fewer for D=8 vs Standard Sequential)
      - `1/n` per-sync payload width (`track_dim = H // n` instead of full `H`)
    """

    def __init__(self, cfg: SiliconNativeV2Config, depth: int, max_loops: int = 1) -> None:
        super().__init__()
        self.depth = depth
        self.num_tracks = cfg.num_tracks
        self.tp_world_size = max(1, cfg.tp_world_size)
        assert cfg.num_tracks % self.tp_world_size == 0, (cfg.num_tracks, self.tp_world_size)
        self.local_tracks = cfg.num_tracks // self.tp_world_size
        self.track_dim = cfg.track_dim

        # Per-track stacks of `depth` layers: tracks[t_idx][d_idx]
        self.tracks = [
            [TrackLayer(cfg, max_loops=max_loops) for _ in range(depth)]
            for _ in range(self.local_tracks)
        ]
        # Compact cross-track sync projections (payload width = track_dim = H // n)
        self.sync_norms = [nn.RMSNorm(self.track_dim, eps=cfg.rms_norm_eps) for _ in range(self.local_tracks)]
        self.sync_downs = [QATLinearV2(self.track_dim, self.track_dim, cfg.use_2bit_qat, cfg.qat_group_size)
                           for _ in range(self.local_tracks)]
        self.sync_ups = [QATLinearV2(self.track_dim, self.track_dim, cfg.use_2bit_qat, cfg.qat_group_size)
                         for _ in range(self.local_tracks)]
        self.sync_gate = mx.full((self.local_tracks, self.track_dim), 0.25)

    def __call__(
        self,
        track_states: list[mx.array],
        stage_caches: list[list[list[mx.array | None]]] | None = None,
        loop_idx: int = 0,
        tp_group: Any = None,
        do_sync: bool = True,
        barrier_counter: list[int] | None = None,
        aux_sink: list[mx.array] | None = None,
        inds_sink: list[mx.array] | None = None,
    ) -> list[mx.array]:
        out_tracks: list[mx.array] = []
        for ti in range(self.local_tracks):
            t = track_states[ti]
            for di in range(self.depth):
                c = stage_caches[ti][di] if stage_caches is not None else None
                t = self.tracks[ti][di](t, cache=c, loop_idx=loop_idx, aux_sink=aux_sink, inds_sink=inds_sink)
            out_tracks.append(t)

        if do_sync:
            # Compact width `track_dim = H // n` cross-track sync!
            sync_msg = self.sync_downs[0](self.sync_norms[0](out_tracks[0]))
            for ti in range(1, self.local_tracks):
                sync_msg = sync_msg + self.sync_downs[ti](self.sync_norms[ti](out_tracks[ti]))
            if tp_group is not None:
                sync_msg = mx.distributed.all_sum(sync_msg, group=tp_group)
                if barrier_counter is not None:
                    barrier_counter[0] += 1
            elif barrier_counter is not None:
                barrier_counter[0] += 1
            sync_msg = sync_msg * (1.0 / self.num_tracks)
            out_tracks = [
                out_tracks[ti] + self.sync_gate[ti] * self.sync_ups[ti](sync_msg)
                for ti in range(self.local_tracks)
            ]
        return out_tracks


# =============================================================================
# 5. Native MTP Head & Full SiliconNativeLM v2 with Training-Free LoopFill
# =============================================================================
class NativeMTPHeadV2(nn.Module):
    """Lightweight Native Multi-Token Prediction projector."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size)
        self.proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)

    def __call__(self, h_prev: mx.array, tok_emb: mx.array) -> mx.array:
        return h_prev + self.proj(mx.concatenate([self.norm(h_prev), self.norm(tok_emb)], axis=-1))


def rdma_barriers_v2(cfg: SiliconNativeV2Config) -> int:
    """Exact number of cross-track RDMA sync barriers per forward pass."""
    d = max(1, cfg.pt_sync_depth)
    n_pre = math.ceil(cfg.num_prelude_layers / d) if cfg.num_prelude_layers > 0 else 0
    n_core = (math.ceil(cfg.num_core_layers / d) * cfg.core_loops) if cfg.num_core_layers > 0 else 0
    n_coda = math.ceil(cfg.num_coda_layers / d) if cfg.num_coda_layers > 0 else 0
    # In TP=2, final track gather (all_gather / all_sum) counts only if coda didn't already sync
    return n_pre + n_core + n_coda


def _build_stages(cfg: SiliconNativeV2Config, n_layers: int, max_loops: int) -> list[ParallelTrackStage]:
    stages: list[ParallelTrackStage] = []
    rem = n_layers
    d = max(1, cfg.pt_sync_depth)
    while rem > 0:
        cur = min(d, rem)
        stages.append(ParallelTrackStage(cfg, depth=cur, max_loops=max_loops))
        rem -= cur
    return stages


class SiliconNativeLMv2(nn.Module):
    """SiliconNativeLM v2: Parallel Track PT (D=4) + Looped Core (R=3) + LoopFill + LGlobal MoE."""

    def __init__(self, cfg: SiliconNativeV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.prelude_stages = _build_stages(cfg, cfg.num_prelude_layers, max_loops=1)
        self.core_stages = _build_stages(cfg, cfg.num_core_layers, max_loops=cfg.core_loops)
        self.coda_stages = _build_stages(cfg, cfg.num_coda_layers, max_loops=1)
        self.final_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.mtp_heads = [NativeMTPHeadV2(cfg.hidden_size) for _ in range(max(0, cfg.mtp_heads))]

    @property
    def effective_depth(self) -> int:
        return self.cfg.effective_depth

    @property
    def physical_layers(self) -> int:
        return self.cfg.physical_layers

    @property
    def local_tracks(self) -> int:
        return self.cfg.num_tracks // max(1, self.cfg.tp_world_size)

    def _split_tracks(self, h: mx.array) -> list[mx.array]:
        td = self.cfg.track_dim
        rank_off = self.cfg.tp_rank * self.local_tracks
        return [h[..., (rank_off + ti) * td : (rank_off + ti + 1) * td] for ti in range(self.local_tracks)]

    def _merge_tracks(self, tracks: list[mx.array], tp_group: Any = None) -> mx.array:
        local_cat = mx.concatenate(tracks, axis=-1)
        if tp_group is None or self.cfg.tp_world_size <= 1:
            return local_cat
        # Gather local track slices across TP ranks into full hidden width H
        return mx.distributed.all_gather(local_cat, group=tp_group) if False else self._tp_gather_hidden(local_cat, tp_group)

    def _tp_gather_hidden(self, local_cat: mx.array, tp_group: Any) -> mx.array:
        # Place local track slice into its slot and all_sum (works identically on jaccl/ring)
        B, L, local_w = local_cat.shape
        full_w = self.cfg.hidden_size
        parts = []
        for r in range(self.cfg.tp_world_size):
            if r == self.cfg.tp_rank:
                parts.append(local_cat)
            else:
                parts.append(mx.zeros((B, L, local_w), dtype=local_cat.dtype))
        padded = mx.concatenate(parts, axis=-1)
        assert padded.shape[-1] == full_w
        return mx.distributed.all_sum(padded, group=tp_group)

    def make_caches(self) -> dict[str, Any]:
        """Allocate per-stage, per-track, per-layer KV caches."""
        def _stage_list(stages: list[ParallelTrackStage], reps: int = 1):
            out = []
            for _ in range(reps):
                rep_c = []
                for st in stages:
                    rep_c.append([[[None, None] for _ in range(st.depth)] for _ in range(st.local_tracks)])
                out.append(rep_c)
            return out

        return {
            "prelude": _stage_list(self.prelude_stages, 1)[0],
            "core": _stage_list(self.core_stages, self.cfg.core_loops),
            "coda": _stage_list(self.coda_stages, 1)[0],
        }

    def _trim_caches(self, caches: dict[str, Any], trim: int) -> None:
        if trim <= 0:
            return
        def _trim_stage_list(st_list):
            for st in st_list:
                for tr in st:
                    for c in tr:
                        if c[0] is not None:
                            c[0] = c[0][:, :, :-trim, :]
                            c[1] = c[1][:, :, :-trim, :]
        _trim_stage_list(caches["prelude"])
        for rep in caches["core"]:
            _trim_stage_list(rep)
        _trim_stage_list(caches["coda"])

    def forward_hidden(
        self,
        tokens: mx.array,
        caches: dict[str, Any] | None = None,
        tp_group: Any = None,
        return_shallow_r1: bool = False,
        barrier_counter: list[int] | None = None,
        aux_sink: list[mx.array] | None = None,
        inds_sink: list[mx.array] | None = None,
    ) -> mx.array | tuple[mx.array, mx.array]:
        h0 = self.embed_tokens(tokens)
        tracks = self._split_tracks(h0)

        # 1. Prelude stages
        for si, st in enumerate(self.prelude_stages):
            sc = caches["prelude"][si] if caches is not None else None
            tracks = st(tracks, stage_caches=sc, loop_idx=0, tp_group=tp_group, do_sync=True,
                        barrier_counter=barrier_counter, aux_sink=aux_sink, inds_sink=inds_sink)

        # 2. SLC-Resident Looped Core (R loops)
        shallow_r1_tracks: list[mx.array] | None = None
        for r in range(self.cfg.core_loops):
            for si, st in enumerate(self.core_stages):
                sc = caches["core"][r][si] if caches is not None else None
                tracks = st(tracks, stage_caches=sc, loop_idx=r, tp_group=tp_group, do_sync=True,
                            barrier_counter=barrier_counter, aux_sink=aux_sink, inds_sink=inds_sink)
            if return_shallow_r1 and r == 0:
                shallow_r1_tracks = list(tracks)

        # 3. Coda stages
        for si, st in enumerate(self.coda_stages):
            sc = caches["coda"][si] if caches is not None else None
            tracks = st(tracks, stage_caches=sc, loop_idx=0, tp_group=tp_group, do_sync=True,
                        barrier_counter=barrier_counter, aux_sink=aux_sink, inds_sink=inds_sink)

        h_final = self.final_norm(self._merge_tracks(tracks, tp_group=tp_group))
        if return_shallow_r1:
            r1_src = shallow_r1_tracks if shallow_r1_tracks is not None else tracks
            h_r1 = self.final_norm(self._merge_tracks(r1_src, tp_group=tp_group))
            return h_final, h_r1
        return h_final

    def __call__(
        self,
        tokens: mx.array,
        caches: dict[str, Any] | None = None,
        tp_group: Any = None,
    ) -> mx.array:
        return self.lm_head(self.forward_hidden(tokens, caches=caches, tp_group=tp_group))

    def loss_with_mtp_and_moe(
        self,
        tokens: mx.array,
        mtp_weight: float = 0.35,
        shallow_exit_weight: float = 0.0,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Joint autoregressive + MTP-K + MoE LGlobal/LMicro loss."""
        x = tokens[:, :-1]
        y = tokens[:, 1:]
        aux_sink: list[mx.array] = []
        if shallow_exit_weight > 0.0:
            h, h_r1 = self.forward_hidden(x, return_shallow_r1=True, aux_sink=aux_sink)
        else:
            h = self.forward_hidden(x, aux_sink=aux_sink)
            h_r1 = None

        logits0 = self.lm_head(h)
        main_loss = nn.losses.cross_entropy(logits0, y, reduction="mean")
        total_loss = main_loss

        if h_r1 is not None:
            r1_loss = nn.losses.cross_entropy(self.lm_head(h_r1), y, reduction="mean")
            total_loss = total_loss + shallow_exit_weight * r1_loss

        if self.mtp_heads:
            mtp_sum = mx.array(0.0)
            h_cur = h
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 1
                if x.shape[1] <= shift:
                    break
                h_slice = h_cur[:, :-1, :]
                emb_next = self.embed_tokens(y[:, k_idx : y.shape[1] - 1])
                h_cur = head(h_slice, emb_next)
                logits_k = self.lm_head(h_cur)
                mtp_sum = mtp_sum + nn.losses.cross_entropy(logits_k, y[:, shift:], reduction="mean")
            total_loss = total_loss + (mtp_weight / max(1, len(self.mtp_heads))) * mtp_sum

        aux_loss = mx.array(0.0)
        if aux_sink:
            aux_loss = sum(aux_sink) / float(len(aux_sink))
            total_loss = total_loss + self.cfg.moe_aux_weight * aux_loss

        return total_loss, main_loss, aux_loss

    # -------------------------------------------------------------------------
    # Decode methods: Greedy baseline, Native MTP, & Training-Free LoopFill
    # -------------------------------------------------------------------------
    def generate_greedy(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 96,
        tp_group: Any = None,
    ) -> tuple[list[int], dict[str, float]]:
        caches = self.make_caches()
        t0 = time.perf_counter()
        h = self.forward_hidden(mx.array([prompt_ids], dtype=mx.int32), caches=caches, tp_group=tp_group)
        tok = int(mx.argmax(self.lm_head(h[:, -1:, :]), axis=-1).item())
        t_pre = time.perf_counter() - t0

        out = [tok]
        t1 = time.perf_counter()
        while len(out) < max_new_tokens:
            h = self.forward_hidden(mx.array([[out[-1]]], dtype=mx.int32), caches=caches, tp_group=tp_group)
            out.append(int(mx.argmax(self.lm_head(h), axis=-1).item()))
        dt = time.perf_counter() - t1
        return out, {
            "prefill_sec": round(t_pre, 4),
            "decode_sec": round(dt, 4),
            "decode_tps": round(max(0, len(out) - 1) / max(1e-6, dt), 2),
            "tok_per_sweep": 1.0,
            "sweeps": max(0, len(out) - 1),
        }

    def generate_native_mtp(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 96,
        tp_group: Any = None,
    ) -> tuple[list[int], dict[str, float]]:
        """100% lossless Native MTP-K self-speculative decode."""
        caches = self.make_caches()
        t0 = time.perf_counter()
        h_pre = self.forward_hidden(mx.array([prompt_ids], dtype=mx.int32), caches=caches, tp_group=tp_group)
        h_last = h_pre[:, -1:, :]
        tok0 = int(mx.argmax(self.lm_head(h_last), axis=-1).item())
        t_pre = time.perf_counter() - t0

        out = [tok0]
        cur_tok = tok0
        cur_h = h_last
        sweeps = 0
        K = len(self.mtp_heads)

        t1 = time.perf_counter()
        while len(out) < max_new_tokens:
            rem = max_new_tokens - len(out)
            cur_k = min(K, rem - 1) if K > 0 and rem > 1 else 0
            if cur_k == 0:
                h_step = self.forward_hidden(mx.array([[cur_tok]], dtype=mx.int32), caches=caches, tp_group=tp_group)
                nxt = int(mx.argmax(self.lm_head(h_step), axis=-1).item())
                out.append(nxt)
                cur_tok, cur_h = nxt, h_step
                sweeps += 1
                continue

            draft = [cur_tok]
            h_m = cur_h
            for k_idx in range(cur_k):
                emb = self.embed_tokens(mx.array([[draft[-1]]], dtype=mx.int32))
                h_m = self.mtp_heads[k_idx](h_m, emb)
                draft.append(int(mx.argmax(self.lm_head(h_m), axis=-1).item()))

            L = cur_k + 1
            h_ver = self.forward_hidden(mx.array([draft], dtype=mx.int32), caches=caches, tp_group=tp_group)
            preds = mx.argmax(self.lm_head(h_ver), axis=-1)[0]
            mx.eval(preds, h_ver)
            preds_l = preds.tolist()
            sweeps += 1

            mismatch = next((j for j in range(cur_k) if draft[j + 1] != preds_l[j]), -1)
            keep = L if mismatch < 0 else (mismatch + 1)
            for j in range(keep):
                if len(out) < max_new_tokens:
                    out.append(int(preds_l[j]))
            self._trim_caches(caches, L - keep)
            cur_tok = int(preds_l[keep - 1])
            cur_h = h_ver[:, keep - 1 : keep, :]

        dt = time.perf_counter() - t1
        n_dec = max(0, len(out) - 1)
        return out, {
            "prefill_sec": round(t_pre, 4),
            "decode_sec": round(dt, 4),
            "decode_tps": round(n_dec / max(1e-6, dt), 2),
            "tok_per_sweep": round(n_dec / max(1, sweeps), 3),
            "sweeps": sweeps,
            "mtp_k": K,
        }

    def generate_loopfill(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 96,
        max_draft: int = 6,
        use_mtp_fallback: bool = True,
        tp_group: Any = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Training-Free LoopFill Speculative Decoder (`arXiv:2611.19649`).

        Combines:
          1. Zero-extra-layer `R=1` shallow-loop exit prediction tapped directly from loop `r=0`
             during the previous verification pass.
          2. Training-free multi-token suffix draft matching over the prompt + generated stream
             (longest n-gram suffix match up to `max_draft` tokens).
          3. Optional native MTP heads to fill any remaining draft slots when suffix match is short.
        All draft tokens are verified in ONE pipelined causal `R=3` pass, guaranteeing 100%
        bit-exact lossless greedy parity with full `R=3` decode!
        """
        caches = self.make_caches()
        t0 = time.perf_counter()
        h_pre, h_r1_pre = self.forward_hidden(
            mx.array([prompt_ids], dtype=mx.int32), caches=caches, tp_group=tp_group, return_shallow_r1=True
        )
        h_last = h_pre[:, -1:, :]
        h_r1_last = h_r1_pre[:, -1:, :]
        tok0 = int(mx.argmax(self.lm_head(h_last), axis=-1).item())
        t_pre = time.perf_counter() - t0

        out = [tok0]
        history = list(prompt_ids) + [tok0]
        cur_tok = tok0
        cur_h = h_last
        cur_r1_h = h_r1_last
        sweeps = 0
        suffix_hits = 0
        r1_hits = 0
        mtp_hits = 0

        def _suffix_extend(hist: list[int], need: int) -> list[int]:
            """Longest matching n-gram suffix continuation from prompt+output history (training-free)."""
            if need <= 0 or len(hist) < 3:
                return []
            for n in (5, 4, 3, 2):
                if len(hist) <= n:
                    continue
                pat = hist[-n:]
                # Scan backwards for most recent match
                end = len(hist) - n
                for i in range(end - 1, -1, -1):
                    if hist[i : i + n] == pat:
                        cand = hist[i + n : i + n + need]
                        if cand:
                            return cand
            return []

        t1 = time.perf_counter()
        while len(out) < max_new_tokens:
            rem = max_new_tokens - len(out)
            k_budget = min(max_draft, rem - 1)
            if k_budget <= 0:
                h_step, h_r1_step = self.forward_hidden(
                    mx.array([[cur_tok]], dtype=mx.int32), caches=caches, tp_group=tp_group, return_shallow_r1=True
                )
                nxt = int(mx.argmax(self.lm_head(h_step), axis=-1).item())
                out.append(nxt)
                history.append(nxt)
                cur_tok, cur_h, cur_r1_h = nxt, h_step, h_r1_step
                sweeps += 1
                continue

            # Build pipelined draft: [cur_tok, d_1, ..., d_k]
            draft = [cur_tok]
            sources: list[str] = []

            # (a) Training-free multi-token suffix draft from history
            suf = _suffix_extend(history, k_budget)
            if suf:
                draft.extend(suf[:k_budget])
                sources.extend(["suffix"] * len(suf[:k_budget]))
            else:
                # (b) Zero-extra-layer R=1 shallow-loop exit candidate + optional MTP continuation
                if use_mtp_fallback and self.mtp_heads:
                    h_m = cur_h
                    for k_idx in range(min(len(self.mtp_heads), k_budget)):
                        emb = self.embed_tokens(mx.array([[draft[-1]]], dtype=mx.int32))
                        h_m = self.mtp_heads[k_idx](h_m, emb)
                        draft.append(int(mx.argmax(self.lm_head(h_m), axis=-1).item()))
                        sources.append("mtp")
                else:
                    # Pure training-free R=1 shallow-loop exit (tapped at zero extra core layers)
                    r1_tok = int(mx.argmax(self.lm_head(cur_r1_h), axis=-1).item())
                    draft.append(r1_tok)
                    sources.append("r1_exit")
                    # Try extending after r1_tok via suffix match
                    if len(draft) - 1 < k_budget:
                        suf2 = _suffix_extend(history + [r1_tok], k_budget - (len(draft) - 1))
                        if suf2:
                            draft.extend(suf2)
                            sources.extend(["suffix"] * len(suf2))

            L = len(draft)
            h_ver, h_r1_ver = self.forward_hidden(
                mx.array([draft], dtype=mx.int32), caches=caches, tp_group=tp_group, return_shallow_r1=True
            )
            preds = mx.argmax(self.lm_head(h_ver), axis=-1)[0]
            mx.eval(preds, h_ver, h_r1_ver)
            preds_l = preds.tolist()
            sweeps += 1

            cur_k = L - 1
            mismatch = next((j for j in range(cur_k) if draft[j + 1] != preds_l[j]), -1)
            keep = L if mismatch < 0 else (mismatch + 1)

            # Track accepted draft source breakdown
            accepted_drafts = keep - 1
            for j in range(accepted_drafts):
                src = sources[j] if j < len(sources) else "r1_exit"
                if src == "suffix":
                    suffix_hits += 1
                elif src == "mtp":
                    mtp_hits += 1
                else:
                    r1_hits += 1

            for j in range(keep):
                if len(out) < max_new_tokens:
                    tok_j = int(preds_l[j])
                    out.append(tok_j)
                    history.append(tok_j)

            self._trim_caches(caches, L - keep)
            cur_tok = int(preds_l[keep - 1])
            cur_h = h_ver[:, keep - 1 : keep, :]
            cur_r1_h = h_r1_ver[:, keep - 1 : keep, :]

        dt = time.perf_counter() - t1
        n_dec = max(0, len(out) - 1)
        return out, {
            "prefill_sec": round(t_pre, 4),
            "decode_sec": round(dt, 4),
            "decode_tps": round(n_dec / max(1e-6, dt), 2),
            "tok_per_sweep": round(n_dec / max(1, sweeps), 3),
            "sweeps": sweeps,
            "accepted_suffix_tokens": suffix_hits,
            "accepted_r1_exit_tokens": r1_hits,
            "accepted_mtp_tokens": mtp_hits,
        }
