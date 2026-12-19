// Framework-Free Pure C++20 / Objective-C++ Metal 4 MPP matmul2d Runtime
// Inspired by BaseRT (arXiv:2607.19438) for Apple M5 Max (applegpu_g17s / Metal 4 NAX).
//
// ZERO MLX dependency in execution! Talks directly to MTLDevice -> MTLCommandQueue
// -> single MTLCommandBuffer -> single MTLComputeCommandEncoder for full-model prefill.
//
// Compile atomically:
//   clang++ -O3 -std=c++20 -fobjc-arc -shared -framework Foundation -framework Metal \
//     native/metal4_v4_runtime.mm -o native/libmetal4_v4.dylib.tmp \
//     && mv native/libmetal4_v4.dylib.tmp native/libmetal4_v4.dylib

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// =============================================================================
// Embedded Metal 4 Shading Language (MSL 4.0) Kernel Library
// Uses #include <metal_tensor> + <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// =============================================================================
static const char* kMetal4KernelSource = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// -----------------------------------------------------------------------------
// Parameter structs (passed via setBytes)
// -----------------------------------------------------------------------------
struct Qmm4Params {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint has_residual;
};

struct GateUpParams {
    uint M;
    uint N;
    uint K;
};

struct FlashAttnParams {
    uint L;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
};

struct RmsNormParams {
    uint M;
    uint D;
    float eps;
};

struct RopeParams {
    uint L;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos_offset;
};

struct EmbedParams {
    uint L;
    uint D;
};

struct Qmv4Params {
    uint N;
    uint K;
};

// -----------------------------------------------------------------------------
// 1. Packed 4-Bit Dense mpp::tensor_ops::matmul2d (group_size = 64)
//    Y[M, N] = X[M, K] @ dequant(W[N, K/8], S[N, K/64], B[N, K/64])^T
//              (+ optional bias[N]) (+ optional residual[M, N])
//    Templated over BM in {16, 32, 64}, BN = 64, BK = 64, 4 simdgroups (128 thr).
// -----------------------------------------------------------------------------
template <uint BM_U>
static inline void dense_qmm4_impl(
    device const half*   x,
    device const uint*   w,
    device const half*   scales,
    device const half*   biases,
    device const half*   opt_bias,
    device const half*   opt_res,
    device half*         out,
    constant Qmm4Params& p,
    threadgroup half*    Bs,
    uint                 tid,
    uint2                tgpig
) {
    constexpr int BM_I = int(BM_U);
    constexpr int BN_I = 64;
    constexpr int BK_I = 64;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    const uint col_base = tgpig.x * BN;
    const uint m_start  = tgpig.y * BM_U;
    if (m_start >= M || col_base >= N) return;
    const uint m_len = min(BM_U, M - m_start);

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, BK_I, BN_I>, tensor_inline>(
        Bs, extents<int32_t, BK_I, BN_I>());

    constexpr auto desc = matmul2d_descriptor(
        BM_I, BN_I, BK_I,
        false, // transpose_left
        true,  // transpose_right
        false, // relaxed_precision
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }

    // 128 threads unpack Bs[64][64] (8 KB for max M5 occupancy)
    const uint b_row0 = tid >> 2;         // 0..31
    const uint b_u0   = (tid & 3u) << 1;  // 0, 2, 4, 6

    for (uint g = 0u; g < K_GROUPS; ++g) {
        const uint k_off = g << 6;
        const uint k_u32 = g << 3;
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint br = b_row0 + rr * 32u;
            const uint n_idx = col_base + br;
            const uint bs_off = br * BK + (b_u0 << 3);
            threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + bs_off);
            if (n_idx < N) {
                const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                const half4 sc = half4(scales[si]);
                const half4 bi = half4(biases[si]);
                const uint2 pk = *reinterpret_cast<const device uint2*>(w + wi);
                const uint p0 = pk.x;
                const uint p1 = pk.y;
                Bs4[0] = fma(half4(half(p0 & 0xFu), half((p0 >> 4) & 0xFu), half((p0 >> 8) & 0xFu), half((p0 >> 12) & 0xFu)), sc, bi);
                Bs4[1] = fma(half4(half((p0 >> 16) & 0xFu), half((p0 >> 20) & 0xFu), half((p0 >> 24) & 0xFu), half((p0 >> 28) & 0xFu)), sc, bi);
                Bs4[2] = fma(half4(half(p1 & 0xFu), half((p1 >> 4) & 0xFu), half((p1 >> 8) & 0xFu), half((p1 >> 12) & 0xFu)), sc, bi);
                Bs4[3] = fma(half4(half((p1 >> 16) & 0xFu), half((p1 >> 20) & 0xFu), half((p1 >> 24) & 0xFu), half((p1 >> 28) & 0xFu)), sc, bi);
            } else {
                Bs4[0] = half4(0.0h); Bs4[1] = half4(0.0h);
                Bs4[2] = half4(0.0h); Bs4[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int32_t(k_off), int32_t(m_start));
        op.run(sX, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            cOut[i] = half(acc[i]);
        }
    }

    if (p.has_bias == 0u && p.has_residual == 0u) {
        auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
        auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
        cOut.store(sOut);
    } else {
        // Reuse Bs (8 KB) as output staging to apply bias and/or residual cleanly
        auto tStage = tensor<threadgroup half, extents<int32_t, BN_I, BM_I>, tensor_inline>(
            Bs, extents<int32_t, BN_I, BM_I>());
        cOut.store(tStage);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_row0 = tid >> 3;
        const uint a_col  = (tid & 7u) << 3;
        constexpr uint A_PASSES = BM_U / 16u;
        #pragma unroll
        for (uint rr = 0u; rr < A_PASSES; ++rr) {
            const uint r = a_row0 + rr * 16u;
            if (r < m_len) {
                const uint row_idx = m_start + r;
                const size_t base = size_t(row_idx) * size_t(N) + size_t(col_base + a_col);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const uint c = col_base + a_col + i;
                    if (c < N) {
                        float v = float(Bs[r * BN + a_col + i]);
                        if (p.has_bias)     v += float(opt_bias[c]);
                        if (p.has_residual) v += float(opt_res[base + i]);
                        out[base + i] = half(v);
                    }
                }
            }
        }
    }
}

kernel void m4_dense_qmm4_bm16(
    device const half*   x        [[buffer(0)]],
    device const uint*   w        [[buffer(1)]],
    device const half*   scales   [[buffer(2)]],
    device const half*   biases   [[buffer(3)]],
    device const half*   opt_bias [[buffer(4)]],
    device const half*   opt_res  [[buffer(5)]],
    device half*         out      [[buffer(6)]],
    constant Qmm4Params& p        [[buffer(7)]],
    uint3                tid3     [[thread_position_in_threadgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[64u * 64u];
    dense_qmm4_impl<16u>(x, w, scales, biases, opt_bias, opt_res, out, p, Bs, tid3.x, tgpig3.xy);
}

kernel void m4_dense_qmm4_bm32(
    device const half*   x        [[buffer(0)]],
    device const uint*   w        [[buffer(1)]],
    device const half*   scales   [[buffer(2)]],
    device const half*   biases   [[buffer(3)]],
    device const half*   opt_bias [[buffer(4)]],
    device const half*   opt_res  [[buffer(5)]],
    device half*         out      [[buffer(6)]],
    constant Qmm4Params& p        [[buffer(7)]],
    uint3                tid3     [[thread_position_in_threadgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[64u * 64u];
    dense_qmm4_impl<32u>(x, w, scales, biases, opt_bias, opt_res, out, p, Bs, tid3.x, tgpig3.xy);
}

kernel void m4_dense_qmm4_bm64(
    device const half*   x        [[buffer(0)]],
    device const uint*   w        [[buffer(1)]],
    device const half*   scales   [[buffer(2)]],
    device const half*   biases   [[buffer(3)]],
    device const half*   opt_bias [[buffer(4)]],
    device const half*   opt_res  [[buffer(5)]],
    device half*         out      [[buffer(6)]],
    constant Qmm4Params& p        [[buffer(7)]],
    uint3                tid3     [[thread_position_in_threadgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[64u * 64u];
    dense_qmm4_impl<64u>(x, w, scales, biases, opt_bias, opt_res, out, p, Bs, tid3.x, tgpig3.xy);
}

kernel void m4_dense_qmm4_bm128(
    device const half*   x        [[buffer(0)]],
    device const uint*   w        [[buffer(1)]],
    device const half*   scales   [[buffer(2)]],
    device const half*   biases   [[buffer(3)]],
    device const half*   opt_bias [[buffer(4)]],
    device const half*   opt_res  [[buffer(5)]],
    device half*         out      [[buffer(6)]],
    constant Qmm4Params& p        [[buffer(7)]],
    uint3                tid3     [[thread_position_in_threadgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[2u * 64u * 64u];
    dense_qmm4_impl<128u>(x, w, scales, biases, opt_bias, opt_res, out, p, Bs, tid3.x, tgpig3.xy);
}

// -----------------------------------------------------------------------------
// 2. Fused Single-Dispatch Metal 4 gate_up + SiLU (cooperative-tensor registers)
//    Y[M, N] = silu(X @ W_gate^T) * (X @ W_up^T)
// -----------------------------------------------------------------------------
template <uint BM_U>
static inline void fused_gate_up_silu4_impl(
    device const half*     x,
    device const uint*     gate_w,
    device const half*     gate_s,
    device const half*     gate_b,
    device const uint*     up_w,
    device const half*     up_s,
    device const half*     up_b,
    device half*           out,
    constant GateUpParams& p,
    threadgroup half*      Bg,
    threadgroup half*      Bu,
    uint                   tid,
    uint2                  tgpig
) {
    constexpr int BM_I = int(BM_U);
    constexpr int BN_I = 64;
    constexpr int BK_I = 64;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    const uint col_base = tgpig.x * BN;
    const uint m_start  = tgpig.y * BM_U;
    if (m_start >= M || col_base >= N) return;
    const uint m_len = min(BM_U, M - m_start);

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tBg = tensor<threadgroup half, extents<int32_t, BK_I, BN_I>, tensor_inline>(
        Bg, extents<int32_t, BK_I, BN_I>());
    auto tBu = tensor<threadgroup half, extents<int32_t, BK_I, BN_I>, tensor_inline>(
        Bu, extents<int32_t, BK_I, BN_I>());

    constexpr auto desc = matmul2d_descriptor(
        BM_I, BN_I, BK_I,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tBg), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }
    }

    const uint b_row0 = tid >> 2;
    const uint b_u0   = (tid & 3u) << 1;

    for (uint g = 0u; g < K_GROUPS; ++g) {
        const uint k_off = g << 6;
        const uint k_u32 = g << 3;

        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint br = b_row0 + rr * 32u;
            const uint n_idx = col_base + br;
            const uint bs_off = br * BK + (b_u0 << 3);
            threadgroup half4* Bg4 = reinterpret_cast<threadgroup half4*>(Bg + bs_off);
            threadgroup half4* Bu4 = reinterpret_cast<threadgroup half4*>(Bu + bs_off);
            if (n_idx < N) {
                const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                const half4 gsc = half4(gate_s[si]), gbi = half4(gate_b[si]);
                const uint2 gpk = *reinterpret_cast<const device uint2*>(gate_w + wi);
                const half4 usc = half4(up_s[si]), ubi = half4(up_b[si]);
                const uint2 upk = *reinterpret_cast<const device uint2*>(up_w + wi);
                Bg4[0] = fma(half4(half(gpk.x & 0xFu), half((gpk.x >> 4) & 0xFu), half((gpk.x >> 8) & 0xFu), half((gpk.x >> 12) & 0xFu)), gsc, gbi);
                Bg4[1] = fma(half4(half((gpk.x >> 16) & 0xFu), half((gpk.x >> 20) & 0xFu), half((gpk.x >> 24) & 0xFu), half((gpk.x >> 28) & 0xFu)), gsc, gbi);
                Bg4[2] = fma(half4(half(gpk.y & 0xFu), half((gpk.y >> 4) & 0xFu), half((gpk.y >> 8) & 0xFu), half((gpk.y >> 12) & 0xFu)), gsc, gbi);
                Bg4[3] = fma(half4(half((gpk.y >> 16) & 0xFu), half((gpk.y >> 20) & 0xFu), half((gpk.y >> 24) & 0xFu), half((gpk.y >> 28) & 0xFu)), gsc, gbi);
                Bu4[0] = fma(half4(half(upk.x & 0xFu), half((upk.x >> 4) & 0xFu), half((upk.x >> 8) & 0xFu), half((upk.x >> 12) & 0xFu)), usc, ubi);
                Bu4[1] = fma(half4(half((upk.x >> 16) & 0xFu), half((upk.x >> 20) & 0xFu), half((upk.x >> 24) & 0xFu), half((upk.x >> 28) & 0xFu)), usc, ubi);
                Bu4[2] = fma(half4(half(upk.y & 0xFu), half((upk.y >> 4) & 0xFu), half((upk.y >> 8) & 0xFu), half((upk.y >> 12) & 0xFu)), usc, ubi);
                Bu4[3] = fma(half4(half((upk.y >> 16) & 0xFu), half((upk.y >> 20) & 0xFu), half((upk.y >> 24) & 0xFu), half((upk.y >> 28) & 0xFu)), usc, ubi);
            } else {
                Bg4[0] = half4(0.0h); Bg4[1] = half4(0.0h); Bg4[2] = half4(0.0h); Bg4[3] = half4(0.0h);
                Bu4[0] = half4(0.0h); Bu4[1] = half4(0.0h); Bu4[2] = half4(0.0h); Bu4[3] = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int32_t(k_off), int32_t(m_start));
        op.run(sX, tBg, acc_g);
        op.run(sX, tBu, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tBg), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            const float gv = acc_g[i];
            cOut[i] = half((gv / (1.0f + metal::exp(-gv))) * acc_u[i]);
        }
    }

    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

kernel void m4_fused_gate_up_silu4_bm16(
    device const half*     x      [[buffer(0)]],
    device const uint*     gate_w [[buffer(1)]],
    device const half*     gate_s [[buffer(2)]],
    device const half*     gate_b [[buffer(3)]],
    device const uint*     up_w   [[buffer(4)]],
    device const half*     up_s   [[buffer(5)]],
    device const half*     up_b   [[buffer(6)]],
    device half*           out    [[buffer(7)]],
    constant GateUpParams& p      [[buffer(8)]],
    uint3                  tid3   [[thread_position_in_threadgroup]],
    uint3                  tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bg[64u * 64u];
    threadgroup half Bu[64u * 64u];
    fused_gate_up_silu4_impl<16u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, p, Bg, Bu, tid3.x, tgpig3.xy);
}

kernel void m4_fused_gate_up_silu4_bm32(
    device const half*     x      [[buffer(0)]],
    device const uint*     gate_w [[buffer(1)]],
    device const half*     gate_s [[buffer(2)]],
    device const half*     gate_b [[buffer(3)]],
    device const uint*     up_w   [[buffer(4)]],
    device const half*     up_s   [[buffer(5)]],
    device const half*     up_b   [[buffer(6)]],
    device half*           out    [[buffer(7)]],
    constant GateUpParams& p      [[buffer(8)]],
    uint3                  tid3   [[thread_position_in_threadgroup]],
    uint3                  tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bg[64u * 64u];
    threadgroup half Bu[64u * 64u];
    fused_gate_up_silu4_impl<32u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, p, Bg, Bu, tid3.x, tgpig3.xy);
}

kernel void m4_fused_gate_up_silu4_bm64(
    device const half*     x      [[buffer(0)]],
    device const uint*     gate_w [[buffer(1)]],
    device const half*     gate_s [[buffer(2)]],
    device const half*     gate_b [[buffer(3)]],
    device const uint*     up_w   [[buffer(4)]],
    device const half*     up_s   [[buffer(5)]],
    device const half*     up_b   [[buffer(6)]],
    device half*           out    [[buffer(7)]],
    constant GateUpParams& p      [[buffer(8)]],
    uint3                  tid3   [[thread_position_in_threadgroup]],
    uint3                  tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bg[64u * 64u];
    threadgroup half Bu[64u * 64u];
    fused_gate_up_silu4_impl<64u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, p, Bg, Bu, tid3.x, tgpig3.xy);
}

kernel void m4_fused_gate_up_silu4_bm128(
    device const half*     x      [[buffer(0)]],
    device const uint*     gate_w [[buffer(1)]],
    device const half*     gate_s [[buffer(2)]],
    device const half*     gate_b [[buffer(3)]],
    device const uint*     up_w   [[buffer(4)]],
    device const half*     up_s   [[buffer(5)]],
    device const half*     up_b   [[buffer(6)]],
    device half*           out    [[buffer(7)]],
    constant GateUpParams& p      [[buffer(8)]],
    uint3                  tid3   [[thread_position_in_threadgroup]],
    uint3                  tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bg[64u * 64u];
    threadgroup half Bu[64u * 64u];
    fused_gate_up_silu4_impl<128u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, p, Bg, Bu, tid3.x, tgpig3.xy);
}

// -----------------------------------------------------------------------------
// 3. Metal 4 MPP matmul2d FlashAttention (Prefill QK^T + Online Softmax + PV)
//    Layout: Q[L, n_heads * D], K[L, n_kv_heads * D], V[L, n_kv_heads * D]
//            Out[L, n_heads * D] (directly feeds o_proj with ZERO transpose!)
//    Causal GQA, D in {64, 128}, BQ = 32, BKV = 32, 4 simdgroups (128 threads).
//    Both QK^T and PV execute on hardware NAX via mpp::tensor_ops::matmul2d!
// -----------------------------------------------------------------------------
template <uint HEAD_DIM>
static inline void flash_attn_m4_impl(
    device const half*        Q,
    device const half*        K,
    device const half*        V,
    device half*              Out,
    constant FlashAttnParams& p,
    threadgroup half*         Qs,
    threadgroup half*         KVs,
    threadgroup float*        scratch_f,
    threadgroup half*         Ps,
    threadgroup float*        alpha_s,
    threadgroup float*        l_s,
    uint                      tid,
    uint                      simd_id,
    uint                      lane_id,
    uint2                     tgpig
) {
    constexpr uint BQ  = 32u;
    constexpr uint BKV = 32u;
    constexpr uint D_BLKS = HEAD_DIM / 64u;  // 1 for D=64, 2 for D=128

    const uint q_start = tgpig.x * BQ;
    const uint head    = tgpig.y;
    const uint L       = p.L;
    if (q_start >= L || head >= p.n_heads) return;

    const uint gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint kv_head   = head / gqa_ratio;
    const uint q_stride  = p.n_heads * HEAD_DIM;
    const uint kv_stride = p.n_kv_heads * HEAD_DIM;
    const uint q_h_off   = head * HEAD_DIM;
    const uint kv_h_off  = kv_head * HEAD_DIM;

    // Load Q tile [32, HEAD_DIM] once
    // 128 threads: 32 rows * (HEAD_DIM/4) chunks
    {
        const uint elems_per_thr = (BQ * HEAD_DIM) / 128u; // 16 for D=64, 32 for D=128
        const uint row_per_thr_group = HEAD_DIM / elems_per_thr; // 4
        const uint qr = tid / row_per_thr_group;
        const uint qc = (tid % row_per_thr_group) * elems_per_thr;
        const uint q_pos = q_start + qr;
        if (q_pos < L) {
            const size_t base = size_t(q_pos) * size_t(q_stride) + size_t(q_h_off + qc);
            #pragma unroll
            for (uint i = 0u; i < elems_per_thr; ++i) {
                Qs[qr * HEAD_DIM + qc + i] = Q[base + i];
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < elems_per_thr; ++i) {
                Qs[qr * HEAD_DIM + qc + i] = half(0.0h);
            }
        }
    }

    // Per-simdgroup online softmax state: 4 simdgroups, each owns 8 query rows
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    // Per-thread register accumulator for O[32, HEAD_DIM]:
    // Thread `tid` owns row `o_r = tid / 4` (0..31) and columns `o_c0 + 0..(HEAD_DIM/4 - 1)`
    constexpr uint O_COLS_PER_THR = HEAD_DIM / 4u; // 16 for D=64, 32 for D=128
    const uint o_r  = tid >> 2;                    // 0..31
    const uint o_c0 = (tid & 3u) * O_COLS_PER_THR; // 0, 16, 32, 48 (D=64) or 0, 32, 64, 96 (D=128)
    float O_reg[O_COLS_PER_THR];
    #pragma unroll
    for (uint i = 0u; i < O_COLS_PER_THR; ++i) {
        O_reg[i] = 0.0f;
    }

    // NAX matmul2d descriptors
    // QK^T: [32, 64] x [32, 64]^T -> [32, 32] (accumulated over D_BLKS)
    constexpr auto qk_desc = matmul2d_descriptor(
        32, 32, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;

    // PV: [32, 32] x [32, 64] -> [32, 64]
    constexpr auto pv_desc = matmul2d_descriptor(
        32, 64, 32,
        false, false, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto tP  = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
        Ps, extents<int32_t, 32, 32>());
    auto tS  = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
        scratch_f, extents<int32_t, 32, 32>());
    auto tPV = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(
        scratch_f, extents<int32_t, 64, 32>());

    // Causal upper bound: only visit KV tiles up to q_start + BQ - 1
    const uint kv_limit = min(L, q_start + BQ);
    const uint n_kv_tiles = (kv_limit + BKV - 1u) / BKV;

    const uint elems_per_thr = (BKV * HEAD_DIM) / 128u;
    const uint kv_r = tid >> 2;
    const uint kv_c = (tid & 3u) * elems_per_thr;

    for (uint kvt = 0u; kvt < n_kv_tiles; ++kvt) {
        const uint kv_start = kvt * BKV;

        // 1. Load K tile [32, HEAD_DIM] into KVs
        {
            const uint k_pos = kv_start + kv_r;
            if (k_pos < L) {
                const size_t base = size_t(k_pos) * size_t(kv_stride) + size_t(kv_h_off + kv_c);
                #pragma unroll
                for (uint i = 0u; i < elems_per_thr; ++i) {
                    KVs[kv_r * HEAD_DIM + kv_c + i] = K[base + i];
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < elems_per_thr; ++i) {
                    KVs[kv_r * HEAD_DIM + kv_c + i] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QK^T via NAX matmul2d (strided over D_BLKS = 1 or 2)
        auto acc_S = qk_op.template get_destination_cooperative_tensor<
            tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>,
            tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>,
            float
        >();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_S.get_capacity(); ++i) {
            if (acc_S.is_valid_element(i)) acc_S[i] = 0.0f;
        }

        if (D_BLKS == 1u) {
            auto tQ0 = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
                Qs, extents<int32_t, 64, 32>());
            auto tK0 = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
                KVs, extents<int32_t, 64, 32>());
            qk_op.run(tQ0, tK0, acc_S);
        } else {
            // D = 128: Qs and KVs have row stride 128, slice two [32, 64] tiles
            auto tQ_full = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(
                Qs, extents<int32_t, 128, 32>());
            auto tK_full = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(
                KVs, extents<int32_t, 128, 32>());
            auto sQ0 = tQ_full.slice(0, 0);
            auto sK0 = tK_full.slice(0, 0);
            auto sQ1 = tQ_full.slice(64, 0);
            auto sK1 = tK_full.slice(64, 0);
            qk_op.run(sQ0, sK0, acc_S);
            qk_op.run(sQ1, sK1, acc_S);
        }
        acc_S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online Softmax in SIMD registers: each simdgroup handles 8 rows,
        //    32 lanes = 32 KV columns!
        const uint k_pos = kv_start + lane_id;
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint r = simd_id * 8u + rr;
            const uint q_pos = q_start + r;
            const bool valid = (q_pos < L) && (k_pos < L) && (k_pos <= q_pos);
            const float s_val = valid ? (scratch_f[r * 32u + lane_id] * p.scale) : -INFINITY;

            const float row_max = simd_max(s_val);
            const float prev_m  = m_row[rr];
            const float new_m   = max(prev_m, row_max);
            const float alpha   = (prev_m == -INFINITY) ? 0.0f : metal::exp(prev_m - new_m);
            const float p_val   = (valid && new_m > -INFINITY) ? metal::exp(s_val - new_m) : 0.0f;
            const float row_sum = simd_sum(p_val);

            m_row[rr] = new_m;
            l_row[rr] = l_row[rr] * alpha + row_sum;
            Ps[r * 32u + lane_id] = half(p_val);
            if (lane_id == 0u) {
                alpha_s[r] = alpha;
                l_s[r]     = l_row[rr];
            }
        }

        // 4. Load V tile [32, HEAD_DIM] into KVs (reusing KVs after QK^T!)
        {
            const uint v_pos = kv_start + kv_r;
            if (v_pos < L) {
                const size_t base = size_t(v_pos) * size_t(kv_stride) + size_t(kv_h_off + kv_c);
                #pragma unroll
                for (uint i = 0u; i < elems_per_thr; ++i) {
                    KVs[kv_r * HEAD_DIM + kv_c + i] = V[base + i];
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < elems_per_thr; ++i) {
                    KVs[kv_r * HEAD_DIM + kv_c + i] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. PV via NAX matmul2d + rescale O_reg
        const float a_r = alpha_s[o_r];
        if (D_BLKS == 1u) {
            auto tV0 = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
                KVs, extents<int32_t, 64, 32>());
            auto acc_PV = pv_op.template get_destination_cooperative_tensor<
                decltype(tP), decltype(tV0), float>();
            pv_op.run(tP, tV0, acc_PV);
            acc_PV.store(tPV);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                O_reg[i] = O_reg[i] * a_r + scratch_f[o_r * 64u + o_c0 + i];
            }
        } else {
            // D = 128: two [32, 64] PV blocks
            auto tV_full = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(
                KVs, extents<int32_t, 128, 32>());

            // Rescale O_reg once before adding both halves
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                O_reg[i] *= a_r;
            }

            // Block 0: cols 0..63
            {
                auto tV0 = tV_full.slice(0, 0);
                auto acc_PV0 = pv_op.template get_destination_cooperative_tensor<
                    decltype(tP), decltype(tV0), float>();
                pv_op.run(tP, tV0, acc_PV0);
                acc_PV0.store(tPV);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (o_c0 < 64u) {
                    #pragma unroll
                    for (uint i = 0u; i < 32u; ++i) {
                        O_reg[i] += scratch_f[o_r * 64u + o_c0 + i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // Block 1: cols 64..127
            {
                auto tV1 = tV_full.slice(64, 0);
                auto acc_PV1 = pv_op.template get_destination_cooperative_tensor<
                    decltype(tP), decltype(tV1), float>();
                pv_op.run(tP, tV1, acc_PV1);
                acc_PV1.store(tPV);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (o_c0 >= 64u) {
                    const uint c_local = o_c0 - 64u;
                    #pragma unroll
                    for (uint i = 0u; i < 32u; ++i) {
                        O_reg[i] += scratch_f[o_r * 64u + c_local + i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Normalize by l_s[o_r] and store Out[q_pos, head, d]
    const uint out_pos = q_start + o_r;
    if (out_pos < L) {
        const float inv_l = (l_s[o_r] > 0.0f) ? (1.0f / l_s[o_r]) : 0.0f;
        const size_t base = size_t(out_pos) * size_t(q_stride) + size_t(q_h_off + o_c0);
        #pragma unroll
        for (uint i = 0u; i < O_COLS_PER_THR; ++i) {
            Out[base + i] = half(O_reg[i] * inv_l);
        }
    }
}

kernel void m4_flash_attn_d64(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint3                     tid3    [[thread_position_in_threadgroup]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]]
) {
    threadgroup half  Qs[32u * 64u];
    threadgroup half  KVs[32u * 64u];
    threadgroup float scratch_f[32u * 64u];
    threadgroup half  Ps[32u * 32u];
    threadgroup float alpha_s[32u];
    threadgroup float l_s[32u];
    flash_attn_m4_impl<64u>(Q, K, V, Out, p, Qs, KVs, scratch_f, Ps, alpha_s, l_s,
                            tid3.x, simd_id, lane_id, tgpig3.xy);
}

kernel void m4_flash_attn_d128(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint3                     tid3    [[thread_position_in_threadgroup]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]]
) {
    threadgroup half  Qs[32u * 128u];
    threadgroup half  KVs[32u * 128u];
    threadgroup float scratch_f[32u * 64u];
    threadgroup half  Ps[32u * 32u];
    threadgroup float alpha_s[32u];
    threadgroup float l_s[32u];
    flash_attn_m4_impl<128u>(Q, K, V, Out, p, Qs, KVs, scratch_f, Ps, alpha_s, l_s,
                             tid3.x, simd_id, lane_id, tgpig3.xy);
}

// -----------------------------------------------------------------------------
// 4. RMSNorm (FP32 accumulation, 256 threads per token row)
// -----------------------------------------------------------------------------
kernel void m4_rmsnorm_f16(
    device const half*      x       [[buffer(0)]],
    device const half*      w       [[buffer(1)]],
    device half*            out     [[buffer(2)]],
    constant RmsNormParams& p       [[buffer(3)]],
    uint                    tid     [[thread_position_in_threadgroup]],
    uint                    simd_id [[simdgroup_index_in_threadgroup]],
    uint                    lane_id [[thread_index_in_simdgroup]],
    uint                    row     [[threadgroup_position_in_grid]]
) {
    if (row >= p.M) return;
    const uint D = p.D;
    const size_t base = size_t(row) * size_t(D);

    float sum_sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        const float v = float(x[base + i]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float tg_sum[8];
    if (lane_id == 0u) tg_sum[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (simd_id == 0u) {
        total = (lane_id < 8u) ? tg_sum[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0u) tg_sum[0] = rsqrt(total / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_sum[0];
    for (uint i = tid; i < D; i += 256u) {
        out[base + i] = half(float(x[base + i]) * inv_rms * float(w[i]));
    }
}

// -----------------------------------------------------------------------------
// 5. Fused In-Place RoPE for Q and K (NeoX split-half, precomputed inv_freq)
//    Grid: (L, n_heads + n_kv_heads, 1), Threads: head_dim / 2
// -----------------------------------------------------------------------------
kernel void m4_rope_qk_inplace_f16(
    device half*          Q        [[buffer(0)]],
    device half*          K        [[buffer(1)]],
    device const float*   inv_freq [[buffer(2)]],
    constant RopeParams&  p        [[buffer(3)]],
    uint3                 tid3     [[thread_position_in_threadgroup]],
    uint3                 tgpig3   [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint pos = tgpig3.x;
    const uint h   = tgpig3.y;
    const uint half_d = p.head_dim >> 1;
    if (pos >= p.L || tid >= half_d) return;

    const float theta = float(pos + p.pos_offset) * inv_freq[tid];
    const float c = metal::cos(theta);
    const float s = metal::sin(theta);

    if (h < p.n_heads) {
        const size_t base = size_t(pos) * size_t(p.n_heads * p.head_dim) + size_t(h * p.head_dim);
        const float x0 = float(Q[base + tid]);
        const float x1 = float(Q[base + tid + half_d]);
        Q[base + tid]          = half(x0 * c - x1 * s);
        Q[base + tid + half_d] = half(x1 * c + x0 * s);
    } else {
        const uint kh = h - p.n_heads;
        if (kh < p.n_kv_heads) {
            const size_t base = size_t(pos) * size_t(p.n_kv_heads * p.head_dim) + size_t(kh * p.head_dim);
            const float x0 = float(K[base + tid]);
            const float x1 = float(K[base + tid + half_d]);
            K[base + tid]          = half(x0 * c - x1 * s);
            K[base + tid + half_d] = half(x1 * c + x0 * s);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. 4-Bit Embedding Gather (group_size = 64)
//    Out[pos, d] = dequant(W_emb[token_id, d])
// -----------------------------------------------------------------------------
kernel void m4_embed_gather_4bit(
    device const int*     token_ids [[buffer(0)]],
    device const uint*    w         [[buffer(1)]],
    device const half*    scales    [[buffer(2)]],
    device const half*    biases    [[buffer(3)]],
    device half*          out       [[buffer(4)]],
    constant EmbedParams& p         [[buffer(5)]],
    uint                  tid       [[thread_position_in_threadgroup]],
    uint                  pos       [[threadgroup_position_in_grid]]
) {
    if (pos >= p.L) return;
    const uint D = p.D;
    const uint K_PACKED = D >> 3;
    const uint K_GROUPS = D >> 6;
    const uint tok = uint(token_ids[pos]);

    const size_t w_row = size_t(tok) * size_t(K_PACKED);
    const size_t s_row = size_t(tok) * size_t(K_GROUPS);
    const size_t o_row = size_t(pos) * size_t(D);

    // Each thread unpacks uint32 words (8 nibbles) strided by 256
    for (uint u = tid; u < K_PACKED; u += 256u) {
        const uint g = u >> 3;
        const float sc = float(scales[s_row + g]);
        const float bi = float(biases[s_row + g]);
        const uint packed = w[w_row + u];
        const uint d0 = u << 3;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            out[o_row + d0 + j] = half(float((packed >> (j << 2)) & 0xFu) * sc + bi);
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Vectorized 4-Bit Single-Row GEMV (uint2 = 16 nibbles/load, 4 rows/TG)
//    Used for both lm_head -> FP32 logits and S=1 zero-MLX decode -> FP16
// -----------------------------------------------------------------------------
struct Qmv4F16Params {
    uint N;
    uint K;
    uint has_bias;
    uint has_residual;
};

struct KvWriteParams {
    uint L;
    uint n_kv_heads;
    uint head_dim;
    uint max_seq;
    uint pos_offset;
};

struct GqaDecodeParams {
    uint seq_len;
    uint max_seq;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
};

struct ArgmaxParams {
    uint V;
    uint out_idx;
};

// Fast helper: 32 nibbles (uint4) dotted with 32 halfs (8x half4) in native FP16 ALU
static inline void q4_dot32_f16(
    uint4 pk,
    half4 v0, half4 v1, half4 v2, half4 v3,
    half4 v4, half4 v5, half4 v6, half4 v7,
    thread float& dot_q
) {
    const uint p0 = pk.x, p1 = pk.y, p2 = pk.z, p3 = pk.w;
    half4 d = half4(0.0h);
    d = fma(v0, half4(half(p0 & 0xFu), half((p0 >> 4) & 0xFu), half((p0 >> 8) & 0xFu), half((p0 >> 12) & 0xFu)), d);
    d = fma(v1, half4(half((p0 >> 16) & 0xFu), half((p0 >> 20) & 0xFu), half((p0 >> 24) & 0xFu), half((p0 >> 28) & 0xFu)), d);
    d = fma(v2, half4(half(p1 & 0xFu), half((p1 >> 4) & 0xFu), half((p1 >> 8) & 0xFu), half((p1 >> 12) & 0xFu)), d);
    d = fma(v3, half4(half((p1 >> 16) & 0xFu), half((p1 >> 20) & 0xFu), half((p1 >> 24) & 0xFu), half((p1 >> 28) & 0xFu)), d);
    d = fma(v4, half4(half(p2 & 0xFu), half((p2 >> 4) & 0xFu), half((p2 >> 8) & 0xFu), half((p2 >> 12) & 0xFu)), d);
    d = fma(v5, half4(half((p2 >> 16) & 0xFu), half((p2 >> 20) & 0xFu), half((p2 >> 24) & 0xFu), half((p2 >> 28) & 0xFu)), d);
    d = fma(v6, half4(half(p3 & 0xFu), half((p3 >> 4) & 0xFu), half((p3 >> 8) & 0xFu), half((p3 >> 12) & 0xFu)), d);
    d = fma(v7, half4(half((p3 >> 16) & 0xFu), half((p3 >> 20) & 0xFu), half((p3 >> 24) & 0xFu), half((p3 >> 28) & 0xFu)), d);
    dot_q = (float(d.x) + float(d.y)) + (float(d.z) + float(d.w));
}

// 2 rows per simdgroup (8 rows/TG), 128-bit uint4 weight loads, half4 inner FMA
kernel void m4_qmv4_1row_f32(
    device const half*   x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const half*   scales [[buffer(2)]],
    device const half*   biases [[buffer(3)]],
    device float*        out    [[buffer(4)]],
    constant Qmv4Params& p      [[buffer(5)]],
    uint                 simd_id [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]],
    uint                 tgpig   [[threadgroup_position_in_grid]]
) {
    const uint row0 = (tgpig * 4u + simd_id) * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;
    const device uint4* w0 = reinterpret_cast<const device uint4*>(w + size_t(row0) * size_t(K_PACKED));
    const device uint4* w1 = has1 ? reinterpret_cast<const device uint4*>(w + size_t(row1) * size_t(K_PACKED)) : w0;
    const device half*  s0 = scales + size_t(row0) * size_t(K_GROUPS);
    const device half*  b0 = biases + size_t(row0) * size_t(K_GROUPS);
    const device half*  s1 = has1 ? (scales + size_t(row1) * size_t(K_GROUPS)) : s0;
    const device half*  b1 = has1 ? (biases + size_t(row1) * size_t(K_GROUPS)) : b0;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g = u4 >> 1;
        const uint xi = u4 << 3;
        const half4 v0 = x4[xi + 0u], v1 = x4[xi + 1u], v2 = x4[xi + 2u], v3 = x4[xi + 3u];
        const half4 v4 = x4[xi + 4u], v5 = x4[xi + 5u], v6 = x4[xi + 6u], v7 = x4[xi + 7u];
        const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));

        float dq0 = 0.0f;
        q4_dot32_f16(w0[u4], v0, v1, v2, v3, v4, v5, v6, v7, dq0);
        acc0 += dq0 * float(s0[g]) + sum_x * float(b0[g]);

        if (has1) {
            float dq1 = 0.0f;
            q4_dot32_f16(w1[u4], v0, v1, v2, v3, v4, v5, v6, v7, dq1);
            acc1 += dq1 * float(s1[g]) + sum_x * float(b1[g]);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane_id == 0u) {
        out[row0] = acc0;
        if (has1) out[row1] = acc1;
    }
}

kernel void m4_qmv4_f16(
    device const half*      x        [[buffer(0)]],
    device const uint*      w        [[buffer(1)]],
    device const half*      scales   [[buffer(2)]],
    device const half*      biases   [[buffer(3)]],
    device const half*      opt_bias [[buffer(4)]],
    device const half*      opt_res  [[buffer(5)]],
    device half*            out      [[buffer(6)]],
    constant Qmv4F16Params& p        [[buffer(7)]],
    uint                    simd_id  [[simdgroup_index_in_threadgroup]],
    uint                    lane_id  [[thread_index_in_simdgroup]],
    uint                    tgpig    [[threadgroup_position_in_grid]]
) {
    const uint row0 = (tgpig * 4u + simd_id) * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;
    const device uint4* w0 = reinterpret_cast<const device uint4*>(w + size_t(row0) * size_t(K_PACKED));
    const device uint4* w1 = has1 ? reinterpret_cast<const device uint4*>(w + size_t(row1) * size_t(K_PACKED)) : w0;
    const device half*  s0 = scales + size_t(row0) * size_t(K_GROUPS);
    const device half*  b0 = biases + size_t(row0) * size_t(K_GROUPS);
    const device half*  s1 = has1 ? (scales + size_t(row1) * size_t(K_GROUPS)) : s0;
    const device half*  b1 = has1 ? (biases + size_t(row1) * size_t(K_GROUPS)) : b0;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g = u4 >> 1;
        const uint xi = u4 << 3;
        const half4 v0 = x4[xi + 0u], v1 = x4[xi + 1u], v2 = x4[xi + 2u], v3 = x4[xi + 3u];
        const half4 v4 = x4[xi + 4u], v5 = x4[xi + 5u], v6 = x4[xi + 6u], v7 = x4[xi + 7u];
        const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));

        float dq0 = 0.0f;
        q4_dot32_f16(w0[u4], v0, v1, v2, v3, v4, v5, v6, v7, dq0);
        acc0 += dq0 * float(s0[g]) + sum_x * float(b0[g]);

        if (has1) {
            float dq1 = 0.0f;
            q4_dot32_f16(w1[u4], v0, v1, v2, v3, v4, v5, v6, v7, dq1);
            acc1 += dq1 * float(s1[g]) + sum_x * float(b1[g]);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane_id == 0u) {
        if (p.has_bias)     acc0 += float(opt_bias[row0]);
        if (p.has_residual) acc0 += float(opt_res[row0]);
        out[row0] = half(acc0);
        if (has1) {
            if (p.has_bias)     acc1 += float(opt_bias[row1]);
            if (p.has_residual) acc1 += float(opt_res[row1]);
            out[row1] = half(acc1);
        }
    }
}

kernel void m4_fused_gate_up_silu_qmv4(
    device const half*   x      [[buffer(0)]],
    device const uint*   gate_w [[buffer(1)]],
    device const half*   gate_s [[buffer(2)]],
    device const half*   gate_b [[buffer(3)]],
    device const uint*   up_w   [[buffer(4)]],
    device const half*   up_s   [[buffer(5)]],
    device const half*   up_b   [[buffer(6)]],
    device half*         out    [[buffer(7)]],
    constant Qmv4Params& p      [[buffer(8)]],
    uint                 simd_id [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]],
    uint                 tgpig   [[threadgroup_position_in_grid]]
) {
    const uint row = tgpig * 4u + simd_id;
    if (row >= p.N) return;

    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;
    const device uint4* gw4 = reinterpret_cast<const device uint4*>(gate_w + size_t(row) * size_t(K_PACKED));
    const device uint4* uw4 = reinterpret_cast<const device uint4*>(up_w   + size_t(row) * size_t(K_PACKED));
    const device half*  gs  = gate_s + size_t(row) * size_t(K_GROUPS);
    const device half*  gb  = gate_b + size_t(row) * size_t(K_GROUPS);
    const device half*  us  = up_s   + size_t(row) * size_t(K_GROUPS);
    const device half*  ub  = up_b   + size_t(row) * size_t(K_GROUPS);
    const device half4* x4  = reinterpret_cast<const device half4*>(x);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g = u4 >> 1;
        const uint xi = u4 << 3;
        const half4 v0 = x4[xi + 0u], v1 = x4[xi + 1u], v2 = x4[xi + 2u], v3 = x4[xi + 3u];
        const half4 v4 = x4[xi + 4u], v5 = x4[xi + 5u], v6 = x4[xi + 6u], v7 = x4[xi + 7u];
        const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));

        float dqg = 0.0f, dqu = 0.0f;
        q4_dot32_f16(gw4[u4], v0, v1, v2, v3, v4, v5, v6, v7, dqg);
        q4_dot32_f16(uw4[u4], v0, v1, v2, v3, v4, v5, v6, v7, dqu);
        acc_g += dqg * float(gs[g]) + sum_x * float(gb[g]);
        acc_u += dqu * float(us[g]) + sum_x * float(ub[g]);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane_id == 0u) {
        out[row] = half((acc_g / (1.0f + metal::exp(-acc_g))) * acc_u);
    }
}

kernel void m4_kv_write(
    device const half*      src_k [[buffer(0)]],
    device const half*      src_v [[buffer(1)]],
    device half*            dst_k [[buffer(2)]],
    device half*            dst_v [[buffer(3)]],
    constant KvWriteParams& p     [[buffer(4)]],
    uint3                   tid3  [[thread_position_in_threadgroup]],
    uint3                   tg3   [[threadgroup_position_in_grid]]
) {
    const uint l   = tg3.x;
    const uint h   = tg3.y;
    const uint d   = tid3.x;
    if (l >= p.L || h >= p.n_kv_heads || d >= p.head_dim) return;
    const size_t src_idx = (size_t(l) * size_t(p.n_kv_heads) + size_t(h)) * size_t(p.head_dim) + size_t(d);
    const size_t dst_idx = (size_t(h) * size_t(p.max_seq) + size_t(p.pos_offset + l)) * size_t(p.head_dim) + size_t(d);
    dst_k[dst_idx] = src_k[src_idx];
    dst_v[dst_idx] = src_v[src_idx];
}

kernel void m4_gqa_decode_attn(
    device const half*        q     [[buffer(0)]],
    device const half*        kv_k  [[buffer(1)]],
    device const half*        kv_v  [[buffer(2)]],
    device half*              out   [[buffer(3)]],
    constant GqaDecodeParams& p     [[buffer(4)]],
    uint                      tid   [[thread_position_in_threadgroup]],
    uint                      sg    [[simdgroup_index_in_threadgroup]],
    uint                      lane  [[thread_index_in_simdgroup]],
    uint                      hq    [[threadgroup_position_in_grid]]
) {
    if (hq >= p.n_heads) return;
    const uint D = p.head_dim; // 64 or 128
    const uint hkv = hq / (p.n_heads / p.n_kv_heads);

    threadgroup float Qs[128];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 128];

    if (tid < D) {
        Qs[tid] = float(q[size_t(hq) * size_t(D) + size_t(tid)]) * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups split t = 0..seq_len-1 in strided chunks; each lane handles D/32 dims (2 or 4)
    const uint elems = D >> 5; // 2 for D=64, 4 for D=128
    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
        const uint d = lane + e * 32u;
        q_reg[e] = (d < D) ? Qs[d] : 0.0f;
    }

    const device half* k_head = kv_k + size_t(hkv) * size_t(p.max_seq) * size_t(D);
    const device half* v_head = kv_v + size_t(hkv) * size_t(p.max_seq) * size_t(D);

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    for (uint t = sg; t < p.seq_len; t += 4u) {
        const device half* kt = k_head + size_t(t) * size_t(D);
        const device half* vt = v_head + size_t(t) * size_t(D);
        float dot_p = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            if (e < elems) {
                dot_p += q_reg[e] * float(kt[lane + e * 32u]);
            }
        }
        const float score = simd_sum(dot_p);
        const float m_new = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_new);
        const float w_t   = metal::exp(score - m_new);
        l_sg = l_sg * alpha + w_t;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            if (e < elems) {
                o_reg[e] = o_reg[e] * alpha + w_t * float(vt[lane + e * 32u]);
            }
        }
        m_sg = m_new;
    }

    if (lane == 0u) {
        tg_m[sg] = m_sg;
        tg_l[sg] = l_sg;
    }
    #pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
        if (e < elems) {
            tg_o[sg * 128u + lane + e * 32u] = o_reg[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float l_all = 0.0f;
        float o_all = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                const float fac = metal::exp(tg_m[s] - m_all);
                l_all += tg_l[s] * fac;
                o_all += tg_o[s * 128u + tid] * fac;
            }
        }
        out[size_t(hq) * size_t(D) + size_t(tid)] = half(o_all / max(l_all, 1e-12f));
    }
}

kernel void m4_argmax_f32(
    device const float*    logits [[buffer(0)]],
    device int*            out_id [[buffer(1)]],
    constant ArgmaxParams& p      [[buffer(2)]],
    uint                   tid    [[thread_position_in_threadgroup]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]]
) {
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    const float sg_max = simd_max(best_v);
    const uint  cand_i = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    const uint  sg_idx = simd_min(cand_i);
    if (lane == 0u) {
        tg_v[sg] = sg_max;
        tg_i[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = tg_v[0];
        uint  fi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) {
                fv = tg_v[s];
                fi = tg_i[s];
            }
        }
        out_id[p.out_idx] = int(fi);
    }
}
)METAL";

// =============================================================================
// C++20 / Objective-C++ Runtime State
// =============================================================================
struct Q4Weight {
    id<MTLBuffer> w = nil;
    id<MTLBuffer> s = nil;
    id<MTLBuffer> b = nil;
    id<MTLBuffer> linear_bias = nil; // optional (Qwen2 q/k/v bias)
    uint32_t N = 0;
    uint32_t K = 0;
};

struct LayerWeights {
    id<MTLBuffer> input_norm = nil;
    id<MTLBuffer> post_attn_norm = nil;
    Q4Weight q_proj;
    Q4Weight k_proj;
    Q4Weight v_proj;
    Q4Weight o_proj;
    Q4Weight gate_proj;
    Q4Weight up_proj;
    Q4Weight down_proj;
};

struct Metal4Context {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLComputePipelineState> pso_qmm4_bm16 = nil;
    id<MTLComputePipelineState> pso_qmm4_bm32 = nil;
    id<MTLComputePipelineState> pso_qmm4_bm64 = nil;
    id<MTLComputePipelineState> pso_qmm4_bm128 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm16 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm32 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm64 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm128 = nil;
    id<MTLComputePipelineState> pso_flash_d64 = nil;
    id<MTLComputePipelineState> pso_flash_d128 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rope_qk = nil;
    id<MTLComputePipelineState> pso_embed4 = nil;
    id<MTLComputePipelineState> pso_qmv4 = nil;
    id<MTLComputePipelineState> pso_qmv4_f16 = nil;
    id<MTLComputePipelineState> pso_gate_up_qmv4 = nil;
    id<MTLComputePipelineState> pso_kv_write = nil;
    id<MTLComputePipelineState> pso_gqa_decode = nil;
    id<MTLComputePipelineState> pso_argmax = nil;

    id<MTLBuffer> dummy_buf = nil;
    std::string device_name;
    std::string last_error;

    id<MTLComputePipelineState> make_pso(NSString* name) {
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) {
            last_error = std::string("Missing Metal function: ") + [name UTF8String];
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            last_error = std::string("PSO failed for ") + [name UTF8String] + ": " +
                         (err ? [[err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        return pso;
    }

    bool init() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                last_error = "MTLCreateSystemDefaultDevice() returned nil";
                return false;
            }
            device_name = [[device name] UTF8String];
            queue = [device newCommandQueue];
            if (!queue) {
                last_error = "newCommandQueue failed";
                return false;
            }

            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 26.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_0;
            }
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }

            NSString* src = [NSString stringWithUTF8String:kMetal4KernelSource];
            NSError* err = nil;
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) {
                last_error = std::string("Metal 4 compile error: ") +
                             (err ? [[err localizedDescription] UTF8String] : "unknown");
                return false;
            }

            pso_qmm4_bm16    = make_pso(@"m4_dense_qmm4_bm16");
            pso_qmm4_bm32    = make_pso(@"m4_dense_qmm4_bm32");
            pso_qmm4_bm64    = make_pso(@"m4_dense_qmm4_bm64");
            pso_qmm4_bm128   = make_pso(@"m4_dense_qmm4_bm128");
            pso_gate_up_bm16 = make_pso(@"m4_fused_gate_up_silu4_bm16");
            pso_gate_up_bm32 = make_pso(@"m4_fused_gate_up_silu4_bm32");
            pso_gate_up_bm64 = make_pso(@"m4_fused_gate_up_silu4_bm64");
            pso_gate_up_bm128= make_pso(@"m4_fused_gate_up_silu4_bm128");
            pso_flash_d64    = make_pso(@"m4_flash_attn_d64");
            pso_flash_d128   = make_pso(@"m4_flash_attn_d128");
            pso_rmsnorm      = make_pso(@"m4_rmsnorm_f16");
            pso_rope_qk      = make_pso(@"m4_rope_qk_inplace_f16");
            pso_embed4       = make_pso(@"m4_embed_gather_4bit");
            pso_qmv4         = make_pso(@"m4_qmv4_1row_f32");
            pso_qmv4_f16     = make_pso(@"m4_qmv4_f16");
            pso_gate_up_qmv4 = make_pso(@"m4_fused_gate_up_silu_qmv4");
            pso_kv_write     = make_pso(@"m4_kv_write");
            pso_gqa_decode   = make_pso(@"m4_gqa_decode_attn");
            pso_argmax       = make_pso(@"m4_argmax_f32");

            if (!pso_qmm4_bm16 || !pso_qmm4_bm32 || !pso_qmm4_bm64 || !pso_qmm4_bm128 ||
                !pso_gate_up_bm16 || !pso_gate_up_bm32 || !pso_gate_up_bm64 || !pso_gate_up_bm128 ||
                !pso_flash_d64 || !pso_flash_d128 || !pso_rmsnorm ||
                !pso_rope_qk || !pso_embed4 || !pso_qmv4 ||
                !pso_qmv4_f16 || !pso_gate_up_qmv4 || !pso_kv_write || !pso_gqa_decode || !pso_argmax) {
                return false;
            }

            dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            return true;
        }
    }

    id<MTLBuffer> alloc_copy(const void* data, size_t nbytes) {
        if (!data || nbytes == 0) return nil;
        return [device newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> alloc_empty(size_t nbytes) {
        return [device newBufferWithLength:std::max<size_t>(nbytes, 64)
                                   options:MTLResourceStorageModeShared];
    }
};

struct Metal4Model {
    Metal4Context* ctx = nullptr;
    uint32_t n_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    float rms_eps = 1e-5f;
    float attn_scale = 0.0f;
    bool tie_word_embeddings = false;

    Q4Weight embed_tokens;
    Q4Weight lm_head;
    id<MTLBuffer> final_norm = nil;
    id<MTLBuffer> rope_inv_freq = nil;
    std::vector<LayerWeights> layers;

    // Pre-allocated scratchpad buffers (resized lazily when L grows)
    uint32_t scratch_max_L = 0;
    id<MTLBuffer> buf_tokens = nil;
    id<MTLBuffer> buf_h      = nil; // [L, D]
    id<MTLBuffer> buf_norm   = nil; // [L, D]
    id<MTLBuffer> buf_q      = nil; // [L, n_heads * head_dim]
    id<MTLBuffer> buf_k      = nil; // [L, n_kv_heads * head_dim]
    id<MTLBuffer> buf_v      = nil; // [L, n_kv_heads * head_dim]
    id<MTLBuffer> buf_attn   = nil; // [L, n_heads * head_dim]
    id<MTLBuffer> buf_mlp    = nil; // [L, intermediate_size]
    id<MTLBuffer> buf_logits = nil; // [vocab_size] float

    // Persistent KV cache for zero-MLX autoregressive generation
    uint32_t kv_max_seq = 0;
    std::vector<id<MTLBuffer>> kv_k;
    std::vector<id<MTLBuffer>> kv_v;
    id<MTLBuffer> buf_gen_tokens = nil;

    void ensure_kv_cache(uint32_t max_seq, uint32_t max_gen) {
        if (max_seq <= kv_max_seq && kv_k.size() == n_layers && buf_gen_tokens != nil) return;
        kv_max_seq = std::max(max_seq, 2048u);
        kv_k.resize(n_layers);
        kv_v.resize(n_layers);
        const size_t bytes_per_layer = size_t(n_kv_heads) * size_t(kv_max_seq) * size_t(head_dim) * 2;
        for (uint32_t i = 0; i < n_layers; ++i) {
            kv_k[i] = ctx->alloc_empty(bytes_per_layer);
            kv_v[i] = ctx->alloc_empty(bytes_per_layer);
        }
        buf_gen_tokens = ctx->alloc_empty(size_t(std::max(max_gen, 512u)) * sizeof(int32_t));
    }

    void ensure_scratch(uint32_t L) {
        if (L <= scratch_max_L && buf_h != nil) return;
        scratch_max_L = std::max(L, 2048u);
        const size_t q_dim  = size_t(n_heads) * size_t(head_dim);
        const size_t kv_dim = size_t(n_kv_heads) * size_t(head_dim);
        buf_tokens = ctx->alloc_empty(size_t(scratch_max_L) * sizeof(int32_t));
        buf_h      = ctx->alloc_empty(size_t(scratch_max_L) * size_t(hidden_size) * 2);
        buf_norm   = ctx->alloc_empty(size_t(scratch_max_L) * size_t(hidden_size) * 2);
        buf_q      = ctx->alloc_empty(size_t(scratch_max_L) * q_dim * 2);
        buf_k      = ctx->alloc_empty(size_t(scratch_max_L) * kv_dim * 2);
        buf_v      = ctx->alloc_empty(size_t(scratch_max_L) * kv_dim * 2);
        buf_attn   = ctx->alloc_empty(size_t(scratch_max_L) * q_dim * 2);
        buf_mlp    = ctx->alloc_empty(size_t(scratch_max_L) * size_t(intermediate_size) * 2);
        buf_logits = ctx->alloc_empty(size_t(vocab_size) * sizeof(float));
    }
};

struct Qmm4ParamsC { uint32_t M, N, K, has_bias, has_residual; };
struct GateUpParamsC { uint32_t M, N, K; };
struct FlashAttnParamsC { uint32_t L, n_heads, n_kv_heads, head_dim; float scale; };
struct RmsNormParamsC { uint32_t M, D; float eps; };
struct RopeParamsC { uint32_t L, n_heads, n_kv_heads, head_dim, pos_offset; };
struct EmbedParamsC { uint32_t L, D; };
struct Qmv4ParamsC { uint32_t N, K; };
struct Qmv4F16ParamsC { uint32_t N, K, has_bias, has_residual; };
struct KvWriteParamsC { uint32_t L, n_kv_heads, head_dim, max_seq, pos_offset; };
struct GqaDecodeParamsC { uint32_t seq_len, max_seq, n_heads, n_kv_heads, head_dim; float scale; };
struct ArgmaxParamsC { uint32_t V, out_idx; };

static inline void encode_qmm4(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x,
    const Q4Weight& w,
    id<MTLBuffer> opt_res,
    id<MTLBuffer> out,
    uint32_t M
) {
    uint32_t bm = (M <= 16u) ? 16u : ((M <= 32u) ? 32u : 64u);
    id<MTLComputePipelineState> pso = (bm == 16u)  ? ctx->pso_qmm4_bm16
                                    : (bm == 32u)  ? ctx->pso_qmm4_bm32
                                                   : ctx->pso_qmm4_bm64;
    Qmm4ParamsC p{M, w.N, w.K, w.linear_bias ? 1u : 0u, opt_res ? 1u : 0u};
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w.w offset:0 atIndex:1];
    [enc setBuffer:w.s offset:0 atIndex:2];
    [enc setBuffer:w.b offset:0 atIndex:3];
    [enc setBuffer:(w.linear_bias ? w.linear_bias : ctx->dummy_buf) offset:0 atIndex:4];
    [enc setBuffer:(opt_res ? opt_res : ctx->dummy_buf) offset:0 atIndex:5];
    [enc setBuffer:out offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];

    MTLSize grid = MTLSizeMake((w.N + 63u) / 64u, (M + bm - 1u) / bm, 1);
    MTLSize tg   = MTLSizeMake(128, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline void encode_gate_up_silu4(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x,
    const Q4Weight& gate,
    const Q4Weight& up,
    id<MTLBuffer> out,
    uint32_t M
) {
    uint32_t bm = (M <= 16u) ? 16u : ((M <= 32u) ? 32u : 64u);
    id<MTLComputePipelineState> pso = (bm == 16u)  ? ctx->pso_gate_up_bm16
                                    : (bm == 32u)  ? ctx->pso_gate_up_bm32
                                                   : ctx->pso_gate_up_bm64;
    GateUpParamsC p{M, gate.N, gate.K};
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:gate.w offset:0 atIndex:1];
    [enc setBuffer:gate.s offset:0 atIndex:2];
    [enc setBuffer:gate.b offset:0 atIndex:3];
    [enc setBuffer:up.w offset:0 atIndex:4];
    [enc setBuffer:up.s offset:0 atIndex:5];
    [enc setBuffer:up.b offset:0 atIndex:6];
    [enc setBuffer:out offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];

    MTLSize grid = MTLSizeMake((gate.N + 63u) / 64u, (M + bm - 1u) / bm, 1);
    MTLSize tg   = MTLSizeMake(128, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline void encode_flash_attn(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> q,
    id<MTLBuffer> k,
    id<MTLBuffer> v,
    id<MTLBuffer> out,
    uint32_t L,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float scale
) {
    id<MTLComputePipelineState> pso = (head_dim == 64u) ? ctx->pso_flash_d64 : ctx->pso_flash_d128;
    FlashAttnParamsC p{L, n_heads, n_kv_heads, head_dim, scale};
    [enc setComputePipelineState:pso];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];

    MTLSize grid = MTLSizeMake((L + 31u) / 32u, n_heads, 1);
    MTLSize tg   = MTLSizeMake(128, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline void encode_rmsnorm(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x,
    id<MTLBuffer> w,
    id<MTLBuffer> out,
    uint32_t M,
    uint32_t D,
    float eps
) {
    RmsNormParamsC p{M, D, eps};
    [enc setComputePipelineState:ctx->pso_rmsnorm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];

    MTLSize grid = MTLSizeMake(M, 1, 1);
    MTLSize tg   = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline void encode_rope_qk(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> q,
    id<MTLBuffer> k,
    id<MTLBuffer> inv_freq,
    uint32_t L,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos_offset
) {
    RopeParamsC p{L, n_heads, n_kv_heads, head_dim, pos_offset};
    [enc setComputePipelineState:ctx->pso_rope_qk];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:inv_freq offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];

    MTLSize grid = MTLSizeMake(L, n_heads + n_kv_heads, 1);
    MTLSize tg   = MTLSizeMake(head_dim / 2u, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

} // anonymous namespace

// =============================================================================
// C ABI Exports
// =============================================================================
extern "C" {

void* metal4_v4_create(void) {
    auto* ctx = new Metal4Context();
    if (!ctx->init()) {
        std::fprintf(stderr, "[metal4_v4] init failed: %s\n", ctx->last_error.c_str());
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void metal4_v4_destroy(void* handle) {
    delete static_cast<Metal4Context*>(handle);
}

const char* metal4_v4_device_name(void* handle) {
    auto* ctx = static_cast<Metal4Context*>(handle);
    return ctx ? ctx->device_name.c_str() : "";
}

// -----------------------------------------------------------------------------
// Standalone Kernel Entry Points (for unit parity tests & microbenchmarks)
// -----------------------------------------------------------------------------
double metal4_v4_run_dense_qmm4(
    void* handle,
    const void* x_f16,
    const void* w_u32,
    const void* s_f16,
    const void* b_f16,
    const void* opt_bias_f16,
    const void* opt_res_f16,
    void* out_f16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int iters,
    int warmup
) {
    auto* ctx = static_cast<Metal4Context*>(handle);
    if (!ctx) return -1.0;
    @autoreleasepool {
        id<MTLBuffer> bx = ctx->alloc_copy(x_f16, size_t(M) * K * 2);
        Q4Weight qw;
        qw.w = ctx->alloc_copy(w_u32, size_t(N) * (K / 8) * 4);
        qw.s = ctx->alloc_copy(s_f16, size_t(N) * (K / 64) * 2);
        qw.b = ctx->alloc_copy(b_f16, size_t(N) * (K / 64) * 2);
        qw.linear_bias = opt_bias_f16 ? ctx->alloc_copy(opt_bias_f16, size_t(N) * 2) : nil;
        qw.N = N;
        qw.K = K;
        id<MTLBuffer> bres = opt_res_f16 ? ctx->alloc_copy(opt_res_f16, size_t(M) * N * 2) : nil;
        id<MTLBuffer> bout = ctx->alloc_empty(size_t(M) * N * 2);

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_qmm4(ctx, enc, bx, qw, bres, bout, M);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();

        if (out_f16) {
            std::memcpy(out_f16, [bout contents], size_t(M) * N * 2);
        }
        return std::chrono::duration<double>(t1 - t0).count() / std::max(iters, 1);
    }
}

double metal4_v4_run_fused_gate_up_silu4(
    void* handle,
    const void* x_f16,
    const void* gw_u32,
    const void* gs_f16,
    const void* gb_f16,
    const void* uw_u32,
    const void* us_f16,
    const void* ub_f16,
    void* out_f16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int iters,
    int warmup
) {
    auto* ctx = static_cast<Metal4Context*>(handle);
    if (!ctx) return -1.0;
    @autoreleasepool {
        id<MTLBuffer> bx = ctx->alloc_copy(x_f16, size_t(M) * K * 2);
        Q4Weight gq, uq;
        gq.w = ctx->alloc_copy(gw_u32, size_t(N) * (K / 8) * 4);
        gq.s = ctx->alloc_copy(gs_f16, size_t(N) * (K / 64) * 2);
        gq.b = ctx->alloc_copy(gb_f16, size_t(N) * (K / 64) * 2);
        gq.N = N; gq.K = K;
        uq.w = ctx->alloc_copy(uw_u32, size_t(N) * (K / 8) * 4);
        uq.s = ctx->alloc_copy(us_f16, size_t(N) * (K / 64) * 2);
        uq.b = ctx->alloc_copy(ub_f16, size_t(N) * (K / 64) * 2);
        uq.N = N; uq.K = K;
        id<MTLBuffer> bout = ctx->alloc_empty(size_t(M) * N * 2);

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gate_up_silu4(ctx, enc, bx, gq, uq, bout, M);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();

        if (out_f16) {
            std::memcpy(out_f16, [bout contents], size_t(M) * N * 2);
        }
        return std::chrono::duration<double>(t1 - t0).count() / std::max(iters, 1);
    }
}

double metal4_v4_run_flash_attn(
    void* handle,
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    void* out_f16,
    uint32_t L,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float scale,
    int iters,
    int warmup
) {
    auto* ctx = static_cast<Metal4Context*>(handle);
    if (!ctx) return -1.0;
    @autoreleasepool {
        const size_t q_bytes  = size_t(L) * n_heads * head_dim * 2;
        const size_t kv_bytes = size_t(L) * n_kv_heads * head_dim * 2;
        id<MTLBuffer> bq = ctx->alloc_copy(q_f16, q_bytes);
        id<MTLBuffer> bk = ctx->alloc_copy(k_f16, kv_bytes);
        id<MTLBuffer> bv = ctx->alloc_copy(v_f16, kv_bytes);
        id<MTLBuffer> bo = ctx->alloc_empty(q_bytes);

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_flash_attn(ctx, enc, bq, bk, bv, bo, L, n_heads, n_kv_heads, head_dim, scale);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();

        if (out_f16) {
            std::memcpy(out_f16, [bo contents], q_bytes);
        }
        return std::chrono::duration<double>(t1 - t0).count() / std::max(iters, 1);
    }
}

double metal4_v4_run_rmsnorm_rope(
    void* handle,
    const void* x_f16,
    const void* norm_w_f16,
    void* norm_out_f16,
    void* q_inout_f16,
    void* k_inout_f16,
    const float* inv_freq_f32,
    uint32_t L,
    uint32_t D,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float eps,
    int iters,
    int warmup
) {
    auto* ctx = static_cast<Metal4Context*>(handle);
    if (!ctx) return -1.0;
    @autoreleasepool {
        const size_t x_bytes  = size_t(L) * D * 2;
        const size_t q_bytes  = size_t(L) * n_heads * head_dim * 2;
        const size_t kv_bytes = size_t(L) * n_kv_heads * head_dim * 2;
        id<MTLBuffer> bx   = ctx->alloc_copy(x_f16, x_bytes);
        id<MTLBuffer> bw   = ctx->alloc_copy(norm_w_f16, size_t(D) * 2);
        id<MTLBuffer> bo   = ctx->alloc_empty(x_bytes);
        id<MTLBuffer> bq   = ctx->alloc_copy(q_inout_f16, q_bytes);
        id<MTLBuffer> bk   = ctx->alloc_copy(k_inout_f16, kv_bytes);
        id<MTLBuffer> binv = ctx->alloc_copy(inv_freq_f32, size_t(head_dim / 2) * sizeof(float));

        // Run once for exact output capture (RoPE is in-place)
        {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_rmsnorm(ctx, enc, bx, bw, bo, L, D, eps);
            encode_rope_qk(ctx, enc, bq, bk, binv, L, n_heads, n_kv_heads, head_dim, 0u);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        if (norm_out_f16) std::memcpy(norm_out_f16, [bo contents], x_bytes);
        if (q_inout_f16)  std::memcpy(q_inout_f16,  [bq contents], q_bytes);
        if (k_inout_f16)  std::memcpy(k_inout_f16,  [bk contents], kv_bytes);

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_rmsnorm(ctx, enc, bx, bw, bo, L, D, eps);
            encode_rope_qk(ctx, enc, bq, bk, binv, L, n_heads, n_kv_heads, head_dim, 0u);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count() / std::max(iters, 1);
    }
}

// -----------------------------------------------------------------------------
// Full End-to-End Transformer Model API (Single MTLCommandBuffer Prefill!)
// -----------------------------------------------------------------------------
void* metal4_v4_model_create(
    void* ctx_handle,
    uint32_t n_layers,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t vocab_size,
    float rms_eps,
    int tie_word_embeddings
) {
    auto* ctx = static_cast<Metal4Context*>(ctx_handle);
    if (!ctx) return nullptr;
    auto* m = new Metal4Model();
    m->ctx = ctx;
    m->n_layers = n_layers;
    m->hidden_size = hidden_size;
    m->intermediate_size = intermediate_size;
    m->n_heads = n_heads;
    m->n_kv_heads = n_kv_heads;
    m->head_dim = head_dim;
    m->vocab_size = vocab_size;
    m->rms_eps = rms_eps;
    m->attn_scale = 1.0f / std::sqrt(float(head_dim));
    m->tie_word_embeddings = (tie_word_embeddings != 0);
    m->layers.resize(n_layers);
    return m;
}

void metal4_v4_model_destroy(void* model_handle) {
    delete static_cast<Metal4Model*>(model_handle);
}

void metal4_v4_model_set_globals(
    void* model_handle,
    const void* emb_w, const void* emb_s, const void* emb_b,
    const void* lm_w,  const void* lm_s,  const void* lm_b,
    const void* final_norm_w,
    const float* rope_inv_freq
) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m) return;
    @autoreleasepool {
        const size_t V = m->vocab_size;
        const size_t D = m->hidden_size;
        m->embed_tokens.w = m->ctx->alloc_copy(emb_w, V * (D / 8) * 4);
        m->embed_tokens.s = m->ctx->alloc_copy(emb_s, V * (D / 64) * 2);
        m->embed_tokens.b = m->ctx->alloc_copy(emb_b, V * (D / 64) * 2);
        m->embed_tokens.N = m->vocab_size;
        m->embed_tokens.K = m->hidden_size;

        if (m->tie_word_embeddings || !lm_w) {
            m->lm_head = m->embed_tokens;
        } else {
            m->lm_head.w = m->ctx->alloc_copy(lm_w, V * (D / 8) * 4);
            m->lm_head.s = m->ctx->alloc_copy(lm_s, V * (D / 64) * 2);
            m->lm_head.b = m->ctx->alloc_copy(lm_b, V * (D / 64) * 2);
            m->lm_head.N = m->vocab_size;
            m->lm_head.K = m->hidden_size;
        }

        m->final_norm    = m->ctx->alloc_copy(final_norm_w, D * 2);
        m->rope_inv_freq = m->ctx->alloc_copy(rope_inv_freq, size_t(m->head_dim / 2) * sizeof(float));
    }
}

void metal4_v4_model_set_layer(
    void* model_handle,
    uint32_t layer_idx,
    const void* in_norm_w,
    const void* post_norm_w,
    const void* qw, const void* qs, const void* qb, const void* q_bias,
    const void* kw, const void* ks, const void* kb, const void* k_bias,
    const void* vw, const void* vs, const void* vb, const void* v_bias,
    const void* ow, const void* os, const void* ob,
    const void* gw, const void* gs, const void* gb,
    const void* uw, const void* us, const void* ub,
    const void* dw, const void* ds, const void* db
) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m || layer_idx >= m->n_layers) return;
    @autoreleasepool {
        auto& ly = m->layers[layer_idx];
        const uint32_t D      = m->hidden_size;
        const uint32_t I      = m->intermediate_size;
        const uint32_t q_dim  = m->n_heads * m->head_dim;
        const uint32_t kv_dim = m->n_kv_heads * m->head_dim;

        auto load_q4 = [&](Q4Weight& dst, const void* w, const void* s, const void* b,
                           const void* lb, uint32_t N, uint32_t K) {
            dst.w = m->ctx->alloc_copy(w, size_t(N) * (K / 8) * 4);
            dst.s = m->ctx->alloc_copy(s, size_t(N) * (K / 64) * 2);
            dst.b = m->ctx->alloc_copy(b, size_t(N) * (K / 64) * 2);
            dst.linear_bias = lb ? m->ctx->alloc_copy(lb, size_t(N) * 2) : nil;
            dst.N = N;
            dst.K = K;
        };

        ly.input_norm     = m->ctx->alloc_copy(in_norm_w, size_t(D) * 2);
        ly.post_attn_norm = m->ctx->alloc_copy(post_norm_w, size_t(D) * 2);

        load_q4(ly.q_proj,    qw, qs, qb, q_bias, q_dim,  D);
        load_q4(ly.k_proj,    kw, ks, kb, k_bias, kv_dim, D);
        load_q4(ly.v_proj,    vw, vs, vb, v_bias, kv_dim, D);
        load_q4(ly.o_proj,    ow, os, ob, nullptr, D,     q_dim);
        load_q4(ly.gate_proj, gw, gs, gb, nullptr, I,     D);
        load_q4(ly.up_proj,   uw, us, ub, nullptr, I,     D);
        load_q4(ly.down_proj, dw, ds, db, nullptr, D,     I);
    }
}

// Executes ALL layers + embed + final norm + last-token lm_head inside ONE
// single MTLCommandBuffer & ONE single MTLComputeCommandEncoder!
// Returns average wall-clock seconds per forward pass over `iters`.
double metal4_v4_forward_model_prefill(
    void* model_handle,
    const int32_t* token_ids,
    uint32_t L,
    float* out_last_logits,
    int iters,
    int warmup
) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m || L == 0) return -1.0;
    @autoreleasepool {
        m->ensure_scratch(L);
        std::memcpy([m->buf_tokens contents], token_ids, size_t(L) * sizeof(int32_t));

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. 4-bit Embedding Gather -> buf_h [L, D]
            {
                EmbedParamsC ep{L, m->hidden_size};
                [enc setComputePipelineState:m->ctx->pso_embed4];
                [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
                [enc setBuffer:m->embed_tokens.w offset:0 atIndex:1];
                [enc setBuffer:m->embed_tokens.s offset:0 atIndex:2];
                [enc setBuffer:m->embed_tokens.b offset:0 atIndex:3];
                [enc setBuffer:m->buf_h offset:0 atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 2. All Transformer Layers back-to-back in ONE encoder
            for (uint32_t i = 0; i < m->n_layers; ++i) {
                const auto& ly = m->layers[i];

                // 2a. Input RMSNorm: buf_h -> buf_norm
                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.input_norm, m->buf_norm,
                               L, m->hidden_size, m->rms_eps);

                // 2b. Q, K, V 4-bit NAX matmul2d
                encode_qmm4(m->ctx, enc, m->buf_norm, ly.q_proj, nil, m->buf_q, L);
                encode_qmm4(m->ctx, enc, m->buf_norm, ly.k_proj, nil, m->buf_k, L);
                encode_qmm4(m->ctx, enc, m->buf_norm, ly.v_proj, nil, m->buf_v, L);

                // 2c. Fused RoPE on Q and K
                encode_rope_qk(m->ctx, enc, m->buf_q, m->buf_k, m->rope_inv_freq,
                               L, m->n_heads, m->n_kv_heads, m->head_dim, 0u);

                // 2d. Metal 4 NAX FlashAttention (QK^T + online softmax + PV)
                encode_flash_attn(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->buf_attn,
                                  L, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale);

                // 2e. O-proj + fused residual add directly into buf_h
                encode_qmm4(m->ctx, enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h, L);

                // 2f. Post-attention RMSNorm: buf_h -> buf_norm
                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.post_attn_norm, m->buf_norm,
                               L, m->hidden_size, m->rms_eps);

                // 2g. BaseRT Fused Single-Dispatch gate_up + SiLU -> buf_mlp
                encode_gate_up_silu4(m->ctx, enc, m->buf_norm, ly.gate_proj, ly.up_proj,
                                     m->buf_mlp, L);

                // 2h. Down-proj + fused residual add directly into buf_h
                encode_qmm4(m->ctx, enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h, L);
            }

            // 3. Final RMSNorm on last token only (offset = (L-1)*D*2 bytes) -> buf_norm[0..D]
            {
                const size_t last_off = size_t(L - 1u) * size_t(m->hidden_size) * 2;
                RmsNormParamsC np{1u, m->hidden_size, m->rms_eps};
                [enc setComputePipelineState:m->ctx->pso_rmsnorm];
                [enc setBuffer:m->buf_h offset:last_off atIndex:0];
                [enc setBuffer:m->final_norm offset:0 atIndex:1];
                [enc setBuffer:m->buf_norm offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 4. Last-token 4-bit lm_head GEMV -> buf_logits [vocab_size] float
            {
                Qmv4ParamsC qp{m->vocab_size, m->hidden_size};
                [enc setComputePipelineState:m->ctx->pso_qmv4];
                [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                [enc setBuffer:m->lm_head.w offset:0 atIndex:1];
                [enc setBuffer:m->lm_head.s offset:0 atIndex:2];
                [enc setBuffer:m->lm_head.b offset:0 atIndex:3];
                [enc setBuffer:m->buf_logits offset:0 atIndex:4];
                [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();

        if (out_last_logits) {
            std::memcpy(out_last_logits, [m->buf_logits contents],
                        size_t(m->vocab_size) * sizeof(float));
        }
        return std::chrono::duration<double>(t1 - t0).count() / std::max(iters, 1);
    }
}

// Zero-MLX Single-CommandBuffer Autoregressive Generation!
// CB #1: Full L-token prefill + KV cache population + first token argmax
// CB #2: ALL (max_new_tokens - 1) consecutive autoregressive tokens inside ONE
//        single MTLCommandBuffer & ONE MTLComputeCommandEncoder (0.0 us gap!)
int metal4_v4_generate_greedy(
    void* model_handle,
    const int32_t* prompt_ids,
    uint32_t L,
    uint32_t max_new_tokens,
    int32_t* out_gen_ids,
    double* out_prefill_sec,
    double* out_decode_sec
) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m || L == 0 || max_new_tokens == 0) return -1;
    @autoreleasepool {
        m->ensure_scratch(L);
        m->ensure_kv_cache(L + max_new_tokens + 16u, max_new_tokens + 16u);
        std::memcpy([m->buf_tokens contents], prompt_ids, size_t(L) * sizeof(int32_t));

        auto encode_qmv_f16 = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const Q4Weight& w, id<MTLBuffer> opt_res, id<MTLBuffer> out) {
            Qmv4F16ParamsC qp{w.N, w.K, w.linear_bias ? 1u : 0u, opt_res ? 1u : 0u};
            [enc setComputePipelineState:m->ctx->pso_qmv4_f16];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w.w offset:0 atIndex:1];
            [enc setBuffer:w.s offset:0 atIndex:2];
            [enc setBuffer:w.b offset:0 atIndex:3];
            [enc setBuffer:(w.linear_bias ? w.linear_bias : m->ctx->dummy_buf) offset:0 atIndex:4];
            [enc setBuffer:(opt_res ? opt_res : m->ctx->dummy_buf) offset:0 atIndex:5];
            [enc setBuffer:out offset:0 atIndex:6];
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_kv_wr = [&](id<MTLComputeCommandEncoder> enc, uint32_t layer_i, uint32_t len, uint32_t pos_off) {
            KvWriteParamsC kp{len, m->n_kv_heads, m->head_dim, m->kv_max_seq, pos_off};
            [enc setComputePipelineState:m->ctx->pso_kv_write];
            [enc setBuffer:m->buf_k offset:0 atIndex:0];
            [enc setBuffer:m->buf_v offset:0 atIndex:1];
            [enc setBuffer:m->kv_k[layer_i] offset:0 atIndex:2];
            [enc setBuffer:m->kv_v[layer_i] offset:0 atIndex:3];
            [enc setBytes:&kp length:sizeof(kp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(len, m->n_kv_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];
        };

        // --- CB #1: Prefill L tokens + populate KV cache + argmax token[0] ---
        auto tp0 = std::chrono::steady_clock::now();
        {
            id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            EmbedParamsC ep{L, m->hidden_size};
            [enc setComputePipelineState:m->ctx->pso_embed4];
            [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
            [enc setBuffer:m->embed_tokens.w offset:0 atIndex:1];
            [enc setBuffer:m->embed_tokens.s offset:0 atIndex:2];
            [enc setBuffer:m->embed_tokens.b offset:0 atIndex:3];
            [enc setBuffer:m->buf_h offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (uint32_t i = 0; i < m->n_layers; ++i) {
                const auto& ly = m->layers[i];
                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.input_norm, m->buf_norm, L, m->hidden_size, m->rms_eps);
                encode_qmm4(m->ctx, enc, m->buf_norm, ly.q_proj, nil, m->buf_q, L);
                encode_qmm4(m->ctx, enc, m->buf_norm, ly.k_proj, nil, m->buf_k, L);
                encode_qmm4(m->ctx, enc, m->buf_norm, ly.v_proj, nil, m->buf_v, L);
                encode_rope_qk(m->ctx, enc, m->buf_q, m->buf_k, m->rope_inv_freq, L, m->n_heads, m->n_kv_heads, m->head_dim, 0u);
                encode_kv_wr(enc, i, L, 0u);
                encode_flash_attn(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->buf_attn, L, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale);
                encode_qmm4(m->ctx, enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h, L);
                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.post_attn_norm, m->buf_norm, L, m->hidden_size, m->rms_eps);
                encode_gate_up_silu4(m->ctx, enc, m->buf_norm, ly.gate_proj, ly.up_proj, m->buf_mlp, L);
                encode_qmm4(m->ctx, enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h, L);
            }

            const size_t last_off = size_t(L - 1u) * size_t(m->hidden_size) * 2;
            RmsNormParamsC np{1u, m->hidden_size, m->rms_eps};
            [enc setComputePipelineState:m->ctx->pso_rmsnorm];
            [enc setBuffer:m->buf_h offset:last_off atIndex:0];
            [enc setBuffer:m->final_norm offset:0 atIndex:1];
            [enc setBuffer:m->buf_norm offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Qmv4ParamsC lmp{m->vocab_size, m->hidden_size};
            [enc setComputePipelineState:m->ctx->pso_qmv4];
            [enc setBuffer:m->buf_norm offset:0 atIndex:0];
            [enc setBuffer:m->lm_head.w offset:0 atIndex:1];
            [enc setBuffer:m->lm_head.s offset:0 atIndex:2];
            [enc setBuffer:m->lm_head.b offset:0 atIndex:3];
            [enc setBuffer:m->buf_logits offset:0 atIndex:4];
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            ArgmaxParamsC ap{m->vocab_size, 0u};
            [enc setComputePipelineState:m->ctx->pso_argmax];
            [enc setBuffer:m->buf_logits offset:0 atIndex:0];
            [enc setBuffer:m->buf_gen_tokens offset:0 atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

        // --- CB #2: ALL remaining autoregressive decode tokens in ONE single MTLCommandBuffer! ---
        double decode_s = 0.0;
        if (max_new_tokens > 1u) {
            auto td0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (uint32_t step = 0; step + 1u < max_new_tokens; ++step) {
                const uint32_t pos = L + step;
                // 1. Embed token[step] directly from GPU buf_gen_tokens
                EmbedParamsC ep{1u, m->hidden_size};
                [enc setComputePipelineState:m->ctx->pso_embed4];
                [enc setBuffer:m->buf_gen_tokens offset:size_t(step) * sizeof(int32_t) atIndex:0];
                [enc setBuffer:m->embed_tokens.w offset:0 atIndex:1];
                [enc setBuffer:m->embed_tokens.s offset:0 atIndex:2];
                [enc setBuffer:m->embed_tokens.b offset:0 atIndex:3];
                [enc setBuffer:m->buf_h offset:0 atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 2. All Transformer layers (S=1 zero-MLX decode)
                for (uint32_t i = 0; i < m->n_layers; ++i) {
                    const auto& ly = m->layers[i];
                    encode_rmsnorm(m->ctx, enc, m->buf_h, ly.input_norm, m->buf_norm, 1u, m->hidden_size, m->rms_eps);
                    encode_qmv_f16(enc, m->buf_norm, ly.q_proj, nil, m->buf_q);
                    encode_qmv_f16(enc, m->buf_norm, ly.k_proj, nil, m->buf_k);
                    encode_qmv_f16(enc, m->buf_norm, ly.v_proj, nil, m->buf_v);
                    encode_rope_qk(m->ctx, enc, m->buf_q, m->buf_k, m->rope_inv_freq, 1u, m->n_heads, m->n_kv_heads, m->head_dim, pos);
                    encode_kv_wr(enc, i, 1u, pos);

                    GqaDecodeParamsC gp{pos + 1u, m->kv_max_seq, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale};
                    [enc setComputePipelineState:m->ctx->pso_gqa_decode];
                    [enc setBuffer:m->buf_q offset:0 atIndex:0];
                    [enc setBuffer:m->kv_k[i] offset:0 atIndex:1];
                    [enc setBuffer:m->kv_v[i] offset:0 atIndex:2];
                    [enc setBuffer:m->buf_attn offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_qmv_f16(enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h);
                    encode_rmsnorm(m->ctx, enc, m->buf_h, ly.post_attn_norm, m->buf_norm, 1u, m->hidden_size, m->rms_eps);

                    Qmv4ParamsC mup{m->intermediate_size, m->hidden_size};
                    [enc setComputePipelineState:m->ctx->pso_gate_up_qmv4];
                    [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                    [enc setBuffer:ly.gate_proj.w offset:0 atIndex:1];
                    [enc setBuffer:ly.gate_proj.s offset:0 atIndex:2];
                    [enc setBuffer:ly.gate_proj.b offset:0 atIndex:3];
                    [enc setBuffer:ly.up_proj.w offset:0 atIndex:4];
                    [enc setBuffer:ly.up_proj.s offset:0 atIndex:5];
                    [enc setBuffer:ly.up_proj.b offset:0 atIndex:6];
                    [enc setBuffer:m->buf_mlp offset:0 atIndex:7];
                    [enc setBytes:&mup length:sizeof(mup) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((m->intermediate_size + 3u) / 4u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_qmv_f16(enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h);
                }

                // 3. Final norm + lm_head + GPU argmax -> buf_gen_tokens[step + 1]
                encode_rmsnorm(m->ctx, enc, m->buf_h, m->final_norm, m->buf_norm, 1u, m->hidden_size, m->rms_eps);
                Qmv4ParamsC lmp{m->vocab_size, m->hidden_size};
                [enc setComputePipelineState:m->ctx->pso_qmv4];
                [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                [enc setBuffer:m->lm_head.w offset:0 atIndex:1];
                [enc setBuffer:m->lm_head.s offset:0 atIndex:2];
                [enc setBuffer:m->lm_head.b offset:0 atIndex:3];
                [enc setBuffer:m->buf_logits offset:0 atIndex:4];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                ArgmaxParamsC ap{m->vocab_size, step + 1u};
                [enc setComputePipelineState:m->ctx->pso_argmax];
                [enc setBuffer:m->buf_logits offset:0 atIndex:0];
                [enc setBuffer:m->buf_gen_tokens offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        }

        if (out_gen_ids) {
            std::memcpy(out_gen_ids, [m->buf_gen_tokens contents], size_t(max_new_tokens) * sizeof(int32_t));
        }
        if (out_prefill_sec) *out_prefill_sec = prefill_s;
        if (out_decode_sec)  *out_decode_sec  = decode_s;
        return 0;
    }
}

} // extern "C"
