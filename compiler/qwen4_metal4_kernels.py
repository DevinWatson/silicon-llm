"""Fused Metal 4 `GatedDeltaNet` & `Hyper-Connection` Kernels for Qwen4-MoE / Qwen4-Exp (`compiler/qwen4_metal4_kernels.py`).

Eliminates the two primary tiny-kernel dispatch & DRAM-write bottlenecks on 40-layer hybrid
`GatedDeltaNet + QSA + Hyper-Connection + SparseMoE` architectures (`Qwen4-35B-A3B`):

1. **Single-Launch Multi-Row `GatedDeltaNet` Step + Deferred Speculative Rollback**:
   - Fuses stacked `[qkv | z | b | a]` prework (`4-tap causal conv1d + SiLU + L2 QK-norm + softplus/exp gates`),
     `[48, 128, 128]` register-resident DeltaNet state recurrence, and `RMSNorm * SiLU(z)` output gating into
     ONE single Metal compute kernel per layer (`1 <= S <= 16` rows).
   - Eliminates `(S - 1) * 3.15 MiB * 30 = ~283 MiB` of per-round intermediate recurrent state DRAM writes during
     `DFlash2` speculative verification via O(1) full-accept commit and fast state-only partial-accept replay.

2. **Two-Launch Fused `Hyper-Connection` (`Write + Grouped-RMSNorm + Down/Inject` -> `Act + Up + Stream-Mix`)**:
   - Folds the previous branch's gated residual injection (`h + branch * inj_w`) directly into the next
     Hyper-Connection's 4-stream grouped `RMSNorm(1 + w)` in threadgroup SRAM, followed immediately by 4-bit
     quantized `down` + `inject` SIMD dot-products and fused `silu(down/4) -> up -> 4-stream shuffle mix`.
   - Cuts `81` Hyper-Connection blocks per step from `~567` Metal dispatches down to `162`.

Portions of the Metal shader arithmetic follow Apple MLX (`quantized.h`, MIT License), `ddalcu/mlx-serve`
(`src/transformer.zig`, MIT License), and Apache-2.0 reference kernels for bit-exact BF16/FP16 parity.
"""
from __future__ import annotations

import functools
from typing import Any

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# 1. Fused Metal 4 Qwen4 GatedDeltaNet Kernel (Decode S=1 & Verify 1 <= S <= 16)
# ---------------------------------------------------------------------------
_GDN_HEADER = r"""
    template <typename T>
    inline float silicon_l2_row_sum(T partial) {
        if constexpr (metal::is_same_v<T, half>) {
            return float(simd_sum(partial));
        } else {
            float tv = float(partial);
            tv += simd_shuffle_xor(tv, short(16));
            tv += simd_shuffle_xor(tv, short(8));
            tv += simd_shuffle_xor(tv, short(4));
            tv += simd_shuffle_xor(tv, short(2));
            tv += simd_shuffle_xor(tv, short(1));
            return tv;
        }
    }

    inline float silicon_log1p(float x) {
        float xp1 = 1.0f + x;
        if (xp1 == metal::numeric_limits<float>::max()) {
            return metal::numeric_limits<float>::max();
        }
        if (xp1 == 1.0f) {
            return x;
        }
        return x * (metal::log(xp1) / (xp1 - 1.0f));
    }

    template <typename T>
    inline T silicon_softplus(T x) {
        const T neg_abs = -metal::abs(x);
        const T positive = metal::max(x, T(0));
        if constexpr (metal::is_same_v<T, half>) {
            return T(float(positive) + silicon_log1p(float(metal::exp(neg_abs))));
        } else {
            const T exp_term = T(metal::precise::exp(float(neg_abs)));
            const T log_term = T(silicon_log1p(float(exp_term)));
            return T(float(positive) + float(log_term));
        }
    }
"""

_GDN_PREAMBLE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.z / uint(HV);
    const uint hv = threadgroup_position_in_grid.z % uint(HV);
    const uint hk = hv / uint(HV / HK);
    constexpr uint simdgroups = uint(DV) / 8;
    constexpr uint z_off = uint(C);
    constexpr uint b_off = z_off + uint(HV) * uint(DV);
    constexpr uint a_off = b_off + uint(HV);
    constexpr uint P = a_off + uint(HV);
    proj += b * uint(S) * P;
    conv_state += b * 3 * uint(C);
    threadgroup T tq[S * DK];
    threadgroup T tk[S * DK];
    threadgroup T tv[S * DV];
    threadgroup float tg_g[S];
    threadgroup T tg_beta[S];

    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;
    const uint head_state_offset =
        uint((int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane);
    const uint state_offset = b * uint(HV * DV * DK) + head_state_offset;
"""

_GDN_PREWORK_AND_RECURRENCE = r"""
    for (uint task = sg; task < 3 * __STEPS__; task += simdgroups) {
        const uint t = task / 3;
        const bool is_q = task % 3 == 0;
        const bool is_k = task % 3 == 1;
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * uint(DK)
                           : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                                   : 2 * uint(HK) * uint(DK) + head * uint(DV));
        const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

        T activated[4];
        T l2acc = T(0);
        for (uint i = 0; i < 4; ++i) {
            uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            for (uint tap = 0; tap < 3; ++tap) {
                const uint src = t + tap;
                const T xv = src < 3 ? conv_state[src * uint(C) + channel]
                                     : proj[(src - 3) * P + channel];
                acc += float(xv) * float(conv_w[channel * 4 + tap]);
            }
            const T x_t = proj[t * P + channel];
            acc += float(x_t) * float(conv_w[channel * 4 + 3]);
            const T conv = T(acc);
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
            activated[i] = act;
            const T sqv = T(float(act) * float(act));
            l2acc = T(float(l2acc) + float(sqv));
__CONV_WRITE__
        }

        if (is_q || is_k) {
            float tv_sum = silicon_l2_row_sum(l2acc);
            const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
            const T inv = T(metal::precise::rsqrt(float(eps_l2)));
            for (uint i = 0; i < 4; ++i) {
                const T l2 = T(float(activated[i]) * float(inv));
                if (is_q) {
                    tq[t * DK + lane * 4 + i] = T(float(l2) * float(q_scale[0]));
                } else {
                    tk[t * DK + lane * 4 + i] = l2;
                }
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                tv[t * DV + lane * 4 + i] = activated[i];
            }
        }
    }
    if (sg == simdgroups - 1 && lane < __STEPS__) {
        const uint t = lane;
        const uint head = hv;
        const T bv = proj[t * P + b_off + head];
        const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
        tg_beta[t] = T((bv < T(0)) ? by : 1 - by);

        const T apd = T(float(proj[t * P + a_off + head]) + float(dt_bias[head]));
        const T sp = silicon_softplus(apd);
        float ea = metal::precise::exp(float(A_log[head]));
        tg_g[t] = metal::precise::exp(-(ea * float(sp)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < __STEPS__; ++t) {
        float gt = static_cast<float>(tg_g[t]);
        const threadgroup T* q_ = tq + t * DK + lane_in_row * values_per_lane;
        const threadgroup T* k_ = tk + t * DK + lane_in_row * values_per_lane;

        float part[partials_per_lane];
        for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int e = pb * 4 + i;
                state[e] = state[e] * gt;
                acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
        }
        float kv_mem =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        auto delta =
            (static_cast<float>(tv[t * DV + dv_idx]) - kv_mem) *
            static_cast<float>(tg_beta[t]);

        for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int e = pb * 4 + i;
                state[e] = state[e] + static_cast<float>(k_[e]) * delta;
                acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
        }
__ROW_OUT__
    }
    for (int i = 0; i < values_per_lane; ++i) {
        state_out[state_offset + i] = static_cast<float>(state[i]);
    }
"""

_GDN_CONV_WRITE = r"""            if (write_conv) {
                window[(3 + t) * uint(C) + channel] = x_t;
                if (t == 0) {
                    for (uint row = 0; row < 3; ++row) {
                        window[row * uint(C) + channel] = conv_state[row * uint(C) + channel];
                        const uint src = uint(S) + row;
                        conv_out[row * uint(C) + channel] = src < 3
                            ? conv_state[src * uint(C) + channel]
                            : proj[(src - 3) * P + channel];
                    }
                }
            }"""

_GDN_ROW_OUT = r"""        float row_out =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        row_out += simd_shuffle_xor(row_out, 1);
        row_out += simd_shuffle_xor(row_out, 2);
        if (lane_in_row == 0) {
            ty[t * DV + dv_idx] = static_cast<T>(row_out);
        }"""

_GDN_STEP_SOURCE = (
    _GDN_PREAMBLE
    + r"""
    conv_out += b * 3 * uint(C);
    window += b * (3 + uint(S)) * uint(C);
    out += b * uint(S) * uint(HV) * uint(DV);
    threadgroup T ty[S * DV];

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
        state[i] = static_cast<float>(state_in[state_offset + i]);
    }
"""
    + _GDN_PREWORK_AND_RECURRENCE.replace("__STEPS__", "uint(S)")
    .replace("__CONV_WRITE__", _GDN_CONV_WRITE)
    .replace("__ROW_OUT__", _GDN_ROW_OUT)
    + r"""
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < uint(S)) {
        const uint t = sg;
        uint base = (t * uint(HV) + hv) * uint(DV) + lane * 4;
        uint z_base = t * P + z_off + hv * uint(DV) + lane * 4;
        float xs[4];
        float sumsq = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            xs[i] = float(ty[t * DV + lane * 4 + i]);
            sumsq += xs[i] * xs[i];
        }
        sumsq = simd_sum(sumsq);
        float inv = metal::precise::rsqrt(sumsq / float(DV) + float(eps[0]));
        for (uint i = 0; i < 4; ++i) {
            const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
            float zv = float(proj[z_base + i]);
            float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
            float sig = zv < 0.0f ? sy : 1.0f - sy;
            float g_out = GATE_SILU ? (zv * sig) : sig;
            out[base + i] = T(float(normed) * g_out);
        }
    }
"""
)

_GDN_REPLAY_SOURCE = (
    _GDN_PREAMBLE
    + r"""
    const uint keep = uint(clamp(keeps[b], 0, S));
    if (keep == 0) {
        for (int i = 0; i < values_per_lane; ++i) {
            state_out[state_offset + i] = state_in[state_offset + i];
        }
        return;
    }
    if (keep == uint(S)) {
        for (int i = 0; i < values_per_lane; ++i) {
            state_out[state_offset + i] = state_final[state_offset + i];
        }
        return;
    }

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
        state[i] = static_cast<float>(state_in[state_offset + i]);
    }
"""
    + _GDN_PREWORK_AND_RECURRENCE.replace("__STEPS__", "keep")
    .replace("__CONV_WRITE__", "")
    .replace("__ROW_OUT__", "")
)

_GDN_STEP_KERNEL: Any = None
_GDN_REPLAY_KERNEL: Any = None


def _get_gdn_step_kernel():
    global _GDN_STEP_KERNEL
    if _GDN_STEP_KERNEL is None:
        _GDN_STEP_KERNEL = mx.fast.metal_kernel(
            name="silicon_qwen4_gdn_step_fused",
            input_names=[
                "proj",
                "conv_state",
                "conv_w",
                "q_scale",
                "A_log",
                "dt_bias",
                "state_in",
                "norm_w",
                "eps",
            ],
            output_names=["conv_out", "window", "state_out", "out"],
            header=_GDN_HEADER,
            source=_GDN_STEP_SOURCE,
        )
    return _GDN_STEP_KERNEL


def _get_gdn_replay_kernel():
    global _GDN_REPLAY_KERNEL
    if _GDN_REPLAY_KERNEL is None:
        _GDN_REPLAY_KERNEL = mx.fast.metal_kernel(
            name="silicon_qwen4_gdn_state_replay",
            input_names=[
                "proj",
                "conv_state",
                "conv_w",
                "q_scale",
                "A_log",
                "dt_bias",
                "state_in",
                "state_final",
                "keeps",
            ],
            output_names=["state_out"],
            header=_GDN_HEADER,
            source=_GDN_REPLAY_SOURCE,
        )
    return _GDN_REPLAY_KERNEL


def silicon_qwen4_gdn_step(
    proj: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    q_scale_arr: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    state_in: mx.array,
    norm_w: mx.array,
    eps_arr: mx.array,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    gate_silu: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Run `1 <= S <= 16` Qwen4/Qwen3.5 GDN steps in ONE Metal launch (returns conv_out, window, state_out, gated_out)."""
    batch, steps, _ = proj.shape
    c_dim = int(conv_state.shape[-1])
    rows = dv // 8
    conv_out, window, state_out, out = _get_gdn_step_kernel()(
        inputs=[proj, conv_state, conv_w, q_scale_arr, a_log, dt_bias, state_in, norm_w, eps_arr],
        template=[
            ("T", proj.dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("C", c_dim),
            ("S", steps),
            ("GATE_SILU", 1 if gate_silu else 0),
        ],
        grid=(32, rows, hv * batch),
        threadgroup=(32, rows, 1),
        output_shapes=[
            (batch, 3, c_dim),
            (batch, 3 + steps, c_dim),
            (batch, hv, dv, dk),
            (batch, steps, hv * dv),
        ],
        output_dtypes=[proj.dtype, proj.dtype, state_in.dtype, proj.dtype],
    )
    return conv_out, window, state_out, out


def silicon_qwen4_gdn_replay_state(
    proj: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    q_scale_arr: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    state_in: mx.array,
    state_final: mx.array,
    keeps_arr: mx.array,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
) -> mx.array:
    """Recompute exact `[B, HV, DV, DK]` recurrent state after `keeps` accepted tokens (`1 <= keeps < S`)."""
    batch, steps, _ = proj.shape
    c_dim = int(conv_state.shape[-1])
    rows = dv // 8
    return _get_gdn_replay_kernel()(
        inputs=[proj, conv_state, conv_w, q_scale_arr, a_log, dt_bias, state_in, state_final, keeps_arr],
        template=[
            ("T", proj.dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("C", c_dim),
            ("S", steps),
        ],
        grid=(32, rows, hv * batch),
        threadgroup=(32, rows, 1),
        output_shapes=[(batch, hv, dv, dk)],
        output_dtypes=[state_in.dtype],
    )[0]


# ---------------------------------------------------------------------------
# 2. Fused Metal 4 Two-Launch Hyper-Connection Kernels (`NDN/NDNW` + `U2`)
# ---------------------------------------------------------------------------
_HC_HEADER = r"""
using namespace metal;

template <int bits>
inline constexpr short hc_pack_factor() {
    return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
}

template <int bits>
inline constexpr short hc_bytes_per_pack() {
    constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
    return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
}

template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}

template <int N, int bits>
inline float hc_qdot(
    const device uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (bits == 4) {
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < N / 4; ++i) {
            accum +=
                (xt[4 * i] * (ws[i] & 0x000f)
                 + xt[4 * i + 1] * (ws[i] & 0x00f0)
                 + xt[4 * i + 2] * (ws[i] & 0x0f00)
                 + xt[4 * i + 3] * (ws[i] & 0xf000));
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            accum += w[i] * xt[i];
        }
    }
    return scale * accum + sum * bias;
}
"""

_HC_NDN_TEMPLATE = r"""
    const uint gy = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = gy & 3;
    const uint g = gy >> 2;
    constexpr int PER = (H + 255) / 256;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int PR = R + HC;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    threadgroup T xs[H];
    threadgroup float npart[8];
    float v[PER];
    T y_mine = T(0.0f);
    T n_mine = T(0.0f);
    const size_t base = (size_t)row * K + (size_t)s * H;
    const device T* wp = w + (size_t)s * H;
    float wv[PER];
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        wv[i] = (k < H) ? float(wp[k]) : 0.0f;
    }
    const float e = eps[0];
    float ss = 0.0f;
    // __LOAD__
    ss = simd_sum(ss);
    if (lane == 0) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + e);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) {
            const T y = T(v[i] * inv * (1.0f + wv[i]));
            xs[k] = y;
            if (i == int(g)) n_mine = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool down_tg = g < NDG;
    const int ks = int(s);
    device float* pp = parts + ((size_t)row * KS + ks) * PR;
    if (down_tg) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
        const device uint8_t* wq = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result[RPS] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
        }
        for (int r = 0; r < RPS; ++r) {
            float v_sum = simd_sum(result[r]);
            if (lane == 0) pp[out_row + r] = v_sum;
        }
    } else if (INJ != 0 && int(sg) < HC) {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_I / VPT;
        const int r = int(sg);
        const device uint8_t* wq = (const device uint8_t*)inject_w
            + r * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result = 0.0f;
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
        }
        float v_sum = simd_sum(result);
        if (lane == 0) pp[R + r] = v_sum;
    }
    if (int(g) < PER && int(t) + int(g) * 256 < H) {
        const size_t at = base + int(t) + int(g) * 256;
        xn[at] = n_mine;
        // __WRITE__
    }
"""

_HC_LOAD_PLAIN = r"""
    const device T* xp_in = x + base;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp_in[k]) : 0.0f;
        ss += v[i] * v[i];
    }
"""

_HC_LOAD_WRITE = r"""
    const device T* bq = branch + (size_t)row * H;
    const float g_s = float(gate[(size_t)row * HC + s]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bq[k]) * g_s)));
            if (i == int(g)) y_mine = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
"""

_HC_NDN_SOURCE = _HC_NDN_TEMPLATE.replace("    // __LOAD__", _HC_LOAD_PLAIN).replace("        // __WRITE__", "")
_HC_NDNW_SOURCE = _HC_NDN_TEMPLATE.replace("    // __LOAD__", _HC_LOAD_WRITE).replace(
    "        // __WRITE__", "        y_out[at] = y_mine;"
)

_HC_UP_MIX_SOURCE = r"""
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    constexpr int NC = R / CH;
    constexpr int NCP = NC + 1;
    constexpr int HB = NO / HC;
    constexpr int JS = TGS / NC;
    constexpr int KS = 4;
    constexpr int PR = R + HC;
    threadgroup T acts[R];
    threadgroup float q[NO * NCP];
    const uint t = thread_index_in_threadgroup;
    const int r = threadgroup_position_in_grid.z;
    const int h0 = int(threadgroup_position_in_grid.y) * HB;
    const int s = int(t & 3);
    const int h = h0 + int(t >> 2);
    const int n = s * H + h;
    const float xnv = int(t) < NO ? float(xn[(size_t)r * K + n]) : 0.0f;
    const device float* pp = parts + (size_t)r * KS * PR;
    for (int i = int(t); i < R; i += TGS) {
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        acts[i] = T(v / (1.0f + metal::exp(-v)));
    }
    const bool inj_thread = INJ != 0 && threadgroup_position_in_grid.y == 0 && int(t) < HC;
    T injv = T(0.0f);
    if (inj_thread) {
        const int i = R + int(t);
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        injv = T(2.0f / (1.0f + metal::exp(-v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int c = int(t) % NC;
        const int gq = c / CPG;
        const int e = c * CH;
        float xv[CH];
        float sum = hc_load_vector_tg<T, CH, BITS_U>(acts + e, xv);
        for (int j = int(t) / NC; j < NO; j += JS) {
            const int nj = (j / HB) * H + h0 + j % HB;
            const device uint8_t* w = (const device uint8_t*)up_w + (size_t)nj * ROW_BYTES;
            const float sc = float(up_s[(size_t)nj * GROUPS_R + gq]);
            const float bi = float(up_b[(size_t)nj * GROUPS_R + gq]);
            q[j * NCP + c] = hc_qdot<CH, BITS_U>(w + e * BP / PF, xv, sc, bi, sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) >= NO) return;
    const threadgroup float* qp = q + (s * HB + int(t >> 2)) * NCP;
    float acc = 0.0f;
    for (int c = 0; c < NC; ++c) {
        acc += qp[c];
    }
    float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * xnv;
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) mixed[(size_t)r * H + h] = T(v / float(HC));
    if (inj_thread) inj[(size_t)r * HC + int(t)] = injv;
"""

_HC_KERNELS: dict[str, Any] = {}


def _get_hc_kernel(name: str, input_names: list[str], output_names: list[str], source: str):
    k = _HC_KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=_HC_HEADER,
            source=source,
            ensure_row_contiguous=True,
        )
        _HC_KERNELS[name] = k
    return k


@functools.lru_cache(maxsize=None)
def _is_m5_max_class() -> bool:
    try:
        return str(mx.device_info().get("architecture", "")).endswith("s")
    except Exception:
        return False


class SiliconFusedHCPlan:
    """Pre-resolved zero-overhead 2-launch Metal plan for a `Qwen4ExpGatedResidual` block."""

    def __init__(self, hc_mod: Any, down_mod: Any, inj_mod: Any | None, up_mod: Any, dtype: mx.Dtype) -> None:
        self.hc = int(hc_mod.hc_count)
        self.hidden = int(hc_mod.hidden_size)
        self.width = self.hc * self.hidden
        self.lowrank = int(down_mod.weight.shape[0])
        self.has_inj = inj_mod is not None
        self.dtype = dtype
        w_raw = hc_mod.hc_norm.weight
        self.norm_w = mx.contiguous(w_raw.astype(dtype)) if w_raw.dtype != dtype else w_raw
        self.eps_arr = mx.array([float(hc_mod.hc_norm.eps)], dtype=mx.float32)
        mx.eval(self.norm_w, self.eps_arr)

        self.down_w = down_mod.weight
        self.down_s = down_mod.scales
        self.down_b = down_mod.biases
        self.bits_d = int(down_mod.bits)
        self.gs_d = int(down_mod.group_size)

        im = inj_mod if inj_mod is not None else down_mod
        self.inj_w = im.weight
        self.inj_s = im.scales
        self.inj_b = im.biases
        self.bits_i = int(im.bits)
        self.gs_i = int(im.group_size)

        self.up_w = up_mod.weight
        self.up_s = up_mod.scales
        self.up_b = up_mod.biases
        self.bits_u = int(up_mod.bits)
        self.gs_u = int(up_mod.group_size)
        pf_u = 32 // self.bits_u
        self.up_chunks = self.lowrank // (2 * pf_u)
        self.up_threads = self.up_chunks * (320 // self.up_chunks)

    def can_fuse_rows(self, rows: int) -> bool:
        if rows < 1 or rows > 16 or self.hc != 4:
            return False
        rps = (1 if rows == 1 else (2 if rows < 4 else 4)) if _is_m5_max_class() else (1 if rows <= 2 else 2)
        ndg = self.lowrank // (8 * rps) + int(self.has_inj)
        outputs = 128 if (rows > 1 and _is_m5_max_class()) else 32
        return (
            self.lowrank % (8 * rps) == 0
            and -(-self.hidden // 256) <= ndg
            and self.hidden * 2 + 32 <= 32768
            and self.lowrank * 2 + outputs * (self.up_chunks + 1) * 4 <= 32768
            and self.up_chunks <= 320
        )

    def forward(
        self,
        hyper_in: mx.array,
        pending_write: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Run fused (optional residual write) + grouped RMSNorm + Down/Inject + Up/Mix in 2 Metal launches.

        Returns `(mixed [B, L, H], updated_hyper [B, L, K], inj_w [B, L, HC] or None)`.
        """
        orig_lead = hyper_in.shape[:-1]
        rows = int(hyper_in.shape[0] * hyper_in.shape[1])
        flat_x = hyper_in.reshape(rows, self.width)
        rps = (1 if rows == 1 else (2 if rows < 4 else 4)) if _is_m5_max_class() else (1 if rows <= 2 else 2)
        ndg = self.lowrank // (8 * rps) + int(self.has_inj)
        outputs = 128 if (rows > 1 and _is_m5_max_class()) else 32

        ndn_tmpl = [
            ("T", self.dtype),
            ("BITS_D", self.bits_d),
            ("BITS_I", self.bits_i),
            ("GS_D", self.gs_d),
            ("GS_I", self.gs_i),
            ("K", self.width),
            ("H", self.hidden),
            ("R", self.lowrank),
            ("HC", self.hc),
            ("INJ", 1 if self.has_inj else 0),
            ("RPS", rps),
        ]
        base_inputs = [
            self.norm_w,
            self.eps_arr,
            self.down_w,
            self.down_s,
            self.down_b,
            self.inj_w,
            self.inj_s,
            self.inj_b,
        ]
        base_names = ["w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"]

        if pending_write is None:
            k_ndn = _get_hc_kernel(
                "silicon_qwen4_hc_ndn",
                ["x", *base_names],
                ["xn", "parts"],
                _HC_NDN_SOURCE,
            )
            normed, parts = k_ndn(
                inputs=[flat_x, *base_inputs],
                template=ndn_tmpl,
                grid=(256, self.hc * ndg, rows),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, self.width), (rows, self.hc, self.lowrank + self.hc)],
                output_dtypes=[self.dtype, mx.float32],
            )
            updated_h = hyper_in
        else:
            br, gw = pending_write
            k_ndnw = _get_hc_kernel(
                "silicon_qwen4_hc_ndnw",
                ["x", "branch", "gate", *base_names],
                ["y_out", "xn", "parts"],
                _HC_NDNW_SOURCE,
            )
            written, normed, parts = k_ndnw(
                inputs=[flat_x, br.reshape(rows, self.hidden), gw.reshape(rows, self.hc), *base_inputs],
                template=ndn_tmpl,
                grid=(256, self.hc * ndg, rows),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, self.width), (rows, self.width), (rows, self.hc, self.lowrank + self.hc)],
                output_dtypes=[self.dtype, self.dtype, mx.float32],
            )
            updated_h = written.reshape(*orig_lead, self.width)

        k_up = _get_hc_kernel(
            "silicon_qwen4_hc_up_mix",
            ["xn", "parts", "up_w", "up_s", "up_b"],
            ["mixed", "inj"],
            _HC_UP_MIX_SOURCE,
        )
        mixed_flat, inj_flat = k_up(
            inputs=[normed, parts, self.up_w, self.up_s, self.up_b],
            template=[
                ("T", self.dtype),
                ("BITS_U", self.bits_u),
                ("GS_U", self.gs_u),
                ("K", self.width),
                ("R", self.lowrank),
                ("HC", self.hc),
                ("H", self.hidden),
                ("INJ", 1 if self.has_inj else 0),
                ("NO", outputs),
                ("TGS", self.up_threads),
            ],
            grid=(self.up_threads, self.width // outputs, rows),
            threadgroup=(self.up_threads, 1, 1),
            output_shapes=[(rows, self.hidden), (rows, self.hc)],
            output_dtypes=[self.dtype, self.dtype],
        )
        mixed = mixed_flat.reshape(*orig_lead, self.hidden)
        inj_out = inj_flat.reshape(*orig_lead, self.hc) if self.has_inj else None
        return mixed, updated_h, inj_out


def try_build_hc_plan(hc_mod: Any) -> SiliconFusedHCPlan | None:
    """Build a `SiliconFusedHCPlan` for `hc_mod` if its weights are 4-bit/8-bit affine BF16/FP16."""
    if hc_mod is None:
        return None
    norm = getattr(hc_mod, "hc_norm", None)
    if norm is None or not hasattr(norm, "weight"):
        return None
    up_m = getattr(hc_mod, "input_mix_weight_up", None)
    dt = getattr(up_m, "scales", getattr(norm, "weight", None)).dtype if up_m is not None else norm.weight.dtype
    if dt not in (mx.bfloat16, mx.float16):
        return None
    hc = int(getattr(hc_mod, "hc_count", 0))
    hidden = int(getattr(hc_mod, "hidden_size", 0))
    if hc != 4 or hidden <= 0 or hidden % 64 != 0:
        return None
    if norm.weight.shape != (hc * hidden,):
        return None

    # Support both unfused QuantizedLinear and _FusedMultiSlice over _SiliconFusedMultiLinear
    down_m = getattr(hc_mod, "input_mix_weight_down", None)
    inj_m = getattr(hc_mod, "block_inject_weight", None) if "block_inject_weight" in hc_mod else None

    class _QView:
        def __init__(self, w, s, b, bits, gs):
            self.weight = w
            self.scales = s
            self.biases = b
            self.bits = bits
            self.group_size = gs

    def _extract_q(mod: Any) -> Any:
        if isinstance(mod, nn.QuantizedLinear):
            if (
                getattr(mod, "bits", 0) in (4, 8)
                and getattr(mod, "group_size", 0) in (32, 64)
                and getattr(mod, "mode", "affine") == "affine"
                and "bias" not in mod
                and getattr(mod, "biases", None) is not None
                and mod.scales.dtype == dt
                and mod.biases.dtype == dt
            ):
                return mod
            return None
        fused = getattr(mod, "_fused", None)
        idx = getattr(mod, "_idx", None)
        if fused is not None and idx is not None and hasattr(fused, "fused_weight") and "fused_bias" not in fused:
            if fused._bits in (4, 8) and fused._group_size in (32, 64) and fused.fused_scales.dtype == dt:
                bounds = [0, *fused._split_indices, int(fused.fused_weight.shape[0])]
                lo, hi = bounds[idx], bounds[idx + 1]
                w_s = mx.contiguous(fused.fused_weight[lo:hi])
                s_s = mx.contiguous(fused.fused_scales[lo:hi])
                b_s = mx.contiguous(fused.fused_biases[lo:hi])
                mx.eval(w_s, s_s, b_s)
                return _QView(w_s, s_s, b_s, fused._bits, fused._group_size)
        return None

    dq = _extract_q(down_m)
    uq = _extract_q(up_m)
    iq = _extract_q(inj_m) if inj_m is not None else None
    if dq is None or uq is None or (inj_m is not None and iq is None):
        return None
    if int(dq.weight.shape[0]) % 64 != 0:
        return None
    try:
        plan = SiliconFusedHCPlan(hc_mod, dq, iq, uq, dt)
        # Validate once on a tiny 1-row input so any Metal compile mismatch falls back cleanly
        x_t = mx.zeros((1, 1, hc * hidden), dtype=dt)
        m_t, h_t, i_t = plan.forward(x_t, None)
        mx.eval(m_t, h_t)
        if i_t is not None:
            mx.eval(i_t)
        return plan
    except Exception:
        return None
