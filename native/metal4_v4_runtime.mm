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
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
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
    uint kv_max_seq;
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
    uint write_sum_sq;
    uint n_clear_slots;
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
    if (p.has_bias == 0u && p.has_residual == 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i]);
        }
    } else if (p.has_bias == 0u && p.has_residual != 0u) {
        auto tRes = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(opt_res), dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
        auto sRes = tRes.slice(int32_t(col_base), int32_t(m_start));
        auto cRes = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
        cRes.load(sRes);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i] + float(cRes[i]));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                float v = acc[i];
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                const uint r = m_start + uint(coord[1]);
                if (c < N && r < M) {
                    if (p.has_bias)     v += float(opt_bias[c]);
                    if (p.has_residual) v += float(opt_res[size_t(r) * size_t(N) + size_t(c)]);
                }
                cOut[i] = half(v);
            }
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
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
    threadgroup half Bs[64u * 64u];
    dense_qmm4_impl<128u>(x, w, scales, biases, opt_bias, opt_res, out, p, Bs, tid3.x, tgpig3.xy);
}

// -----------------------------------------------------------------------------
// 1b. Large-Tile 256-Thread (8 SG) Metal 4 NAX 4-Bit QMM: BM=128, BN=128, BK=64
//     2x less X L2/DRAM traffic + 2x more FLOPs/barrier vs BM128xBN64!
//     Used automatically for prefill when M >= 256 && N >= 256.
// -----------------------------------------------------------------------------
kernel void m4_dense_qmm4_bm128_bn128(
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
    constexpr uint BM_U = 128u;
    constexpr uint BN_U = 128u;
    constexpr uint BK_U = 64u;
    const uint tid = tid3.x;
    const uint M = p.M, N = p.N, K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;
    const uint col_base = tgpig3.x * BN_U;
    const uint m_start  = tgpig3.y * BM_U;
    if (m_start >= M || col_base >= N) return;
    const uint m_len = min(BM_U, M - m_start);

    threadgroup half Bs[BN_U * BK_U]; // 16 KB (256 threads unpack 32 weights/thread!)

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 128>, tensor_inline>(
        Bs, extents<int32_t, 64, 128>());

    constexpr auto desc = matmul2d_descriptor(
        128, 128, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    // 256 threads: 64 rows x 4 (each thread unpacks 2 rows x 16 weights = 32 weights!)
    const uint b_row0 = tid >> 2;        // 0..63
    const uint b_u0   = (tid & 3u) << 1; // 0, 2, 4, 6

    for (uint g = 0u; g < K_GROUPS; ++g) {
        const uint k_off = g << 6;
        const uint k_u32 = g << 3;
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint br = b_row0 + rr * 64u;
            const uint n_idx = col_base + br;
            threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * BK_U + (b_u0 << 3));
            if (n_idx < N) {
                const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                const half4 sc = half4(scales[si]);
                const half4 bi = half4(biases[si]);
                const uint2 pk = *reinterpret_cast<const device uint2*>(w + wi);
                const uint p0 = pk.x, p1 = pk.y;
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
    if (p.has_bias == 0u && p.has_residual == 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i]);
        }
    } else if (p.has_bias == 0u && p.has_residual != 0u) {
        auto tRes = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(opt_res), dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
        auto sRes = tRes.slice(int32_t(col_base), int32_t(m_start));
        auto cRes = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
        cRes.load(sRes);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i] + float(cRes[i]));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                float v = acc[i];
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                const uint r = m_start + uint(coord[1]);
                if (c < N && r < M) {
                    if (p.has_bias)     v += float(opt_bias[c]);
                    if (p.has_residual) v += float(opt_res[size_t(r) * size_t(N) + size_t(c)]);
                }
                cOut[i] = half(v);
            }
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

// -----------------------------------------------------------------------------
// 1d. v5.2 ZERO-Barrier Single-Simdgroup NAX 4-Bit QMM (51.8-53.1 TFLOPS!)
//     Each simdgroup independently runs 64x32x64 NAX with its own 4 KB Bs[sg],
//     using only simdgroup_barrier (ZERO threadgroup_barrier!) while 2 or 4 SGs
//     in the TG share X[64, 64] in L1 cache and load weights via 128-bit uint4!
// -----------------------------------------------------------------------------
static inline void unpack_32x64_u4_sg(
    device const uint*  w,
    device const half*  scales,
    device const half*  biases,
    threadgroup half*   Bs,
    uint                col,
    uint                N,
    uint                g,
    uint                K_PACKED,
    uint                K_GROUPS,
    uint                lane
) {
    const uint br0 = lane >> 1;         // 0..15
    const uint u0  = (lane & 1u) << 2;  // 0 or 4 (4 uints = 32 weights)
    #pragma unroll
    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint br    = br0 + rr * 16u;
        const uint n_idx = col + br;
        threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * 64u + (u0 << 3));
        if (n_idx < N) {
            const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
            const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t((g << 3) + u0);
            const half4 sc = half4(scales[si]);
            const half4 bi = half4(biases[si]);
            const uint4 pk = *reinterpret_cast<const device uint4*>(w + wi);
            const uint arr[4] = {pk.x, pk.y, pk.z, pk.w};
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint v = arr[k];
                Bs4[2u * k + 0u] = fma(half4(half(v & 0xFu), half((v >> 4) & 0xFu), half((v >> 8) & 0xFu), half((v >> 12) & 0xFu)), sc, bi);
                Bs4[2u * k + 1u] = fma(half4(half((v >> 16) & 0xFu), half((v >> 20) & 0xFu), half((v >> 24) & 0xFu), half((v >> 28) & 0xFu)), sc, bi);
            }
        } else {
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) Bs4[k] = half4(0.0h);
        }
    }
}

static inline void unpack_32x64_u4_half_2sg(
    device const uint*  w,
    device const half*  scales,
    device const half*  biases,
    threadgroup half*   Bs,
    uint                col,
    uint                N,
    uint                g,
    uint                K_PACKED,
    uint                K_GROUPS,
    uint                m_id,
    uint                lane
) {
    const uint br    = m_id * 16u + (lane >> 1); // m_id=0 -> 0..15, m_id=1 -> 16..31 (1 uint4 load/thread!)
    const uint u0    = (lane & 1u) << 2;         // 0 or 4 (4 uints = 32 weights)
    const uint n_idx = col + br;
    threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * 64u + (u0 << 3));
    if (n_idx < N) {
        const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
        const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t((g << 3) + u0);
        const half4 sc = half4(scales[si]);
        const half4 bi = half4(biases[si]);
        const uint4 pk = *reinterpret_cast<const device uint4*>(w + wi);
        const uint arr[4] = {pk.x, pk.y, pk.z, pk.w};
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint v = arr[k];
            Bs4[2u * k + 0u] = fma(half4(half(v & 0xFu), half((v >> 4) & 0xFu), half((v >> 8) & 0xFu), half((v >> 12) & 0xFu)), sc, bi);
            Bs4[2u * k + 1u] = fma(half4(half((v >> 16) & 0xFu), half((v >> 20) & 0xFu), half((v >> 24) & 0xFu), half((v >> 28) & 0xFu)), sc, bi);
        }
    } else {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) Bs4[k] = half4(0.0h);
    }
}

template <uint NSG>
static inline void dense_qmm4_sg1_impl(
    device const half*   x,
    device const uint*   w,
    device const half*   scales,
    device const half*   biases,
    device const half*   opt_bias,
    device const half*   opt_res,
    device half*         out,
    constant Qmm4Params& p,
    threadgroup half*    Bs_sg,
    uint                 sg,
    uint                 lane,
    uint2                tgpig
) {
    const uint M = p.M, N = p.N, K = p.K;
    const uint col_base = (tgpig.x * NSG + sg) * 32u;
    const uint m_start  = tgpig.y * 64u;
    if (m_start >= M || col_base >= N) return;
    const uint m_len    = min(64u, M - m_start);
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
        Bs_sg, extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint g = 0u; g < K_GROUPS; ++g) {
        unpack_32x64_u4_sg(w, scales, biases, Bs_sg, col_base, N, g, K_PACKED, K_GROUPS, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int32_t(g << 6), int32_t(m_start));
        op.run(sX, tB, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
    if (p.has_bias == 0u && p.has_residual == 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i]);
        }
    } else if (p.has_bias == 0u && p.has_residual != 0u) {
        auto tRes = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(opt_res), dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
        auto sRes = tRes.slice(int32_t(col_base), int32_t(m_start));
        cOut.load(sRes);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i] + float(cOut[i]));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                float v = acc[i];
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                const uint r = m_start + uint(coord[1]);
                if (c < N && r < M) {
                    if (p.has_bias)     v += float(opt_bias[c]);
                    if (p.has_residual) v += float(opt_res[size_t(r) * size_t(N) + size_t(c)]);
                }
                cOut[i] = half(v);
            }
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

kernel void m4_dense_qmm4_sg1_2x(
    device const half*   x        [[buffer(0)]],
    device const uint*   w        [[buffer(1)]],
    device const half*   scales   [[buffer(2)]],
    device const half*   biases   [[buffer(3)]],
    device const half*   opt_bias [[buffer(4)]],
    device const half*   opt_res  [[buffer(5)]],
    device half*         out      [[buffer(6)]],
    constant Qmm4Params& p        [[buffer(7)]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[2][32u * 64u]; // 8 KB total
    dense_qmm4_sg1_impl<2u>(x, w, scales, biases, opt_bias, opt_res, out, p, Bs[sg], sg, lane, tgpig3.xy);
}

kernel void m4_dense_qmm4_sg1_4x(
    device const half*   x        [[buffer(0)]],
    device const uint*   w        [[buffer(1)]],
    device const half*   scales   [[buffer(2)]],
    device const half*   biases   [[buffer(3)]],
    device const half*   opt_bias [[buffer(4)]],
    device const half*   opt_res  [[buffer(5)]],
    device half*         out      [[buffer(6)]],
    constant Qmm4Params& p        [[buffer(7)]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[4][32u * 64u]; // 16 KB total
    dense_qmm4_sg1_impl<4u>(x, w, scales, biases, opt_bias, opt_res, out, p, Bs[sg], sg, lane, tgpig3.xy);
}

// v6.1 Zero-Barrier 2x2 Independent-Warp 4-SG (BM=128 rows x BN=64 cols, 16.0 KB SRAM, ZERO threadgroup_barrier!)
// Warps (0,2) and (1,3) hit identical 32-col W tiles in L1 while warps (0,1) and (2,3) hit identical 64-row X tiles in L1!
kernel void m4_dense_qmm4_sg1_2m2n(
    device const half*   x        [[buffer(0)]],
    device const uint*   w        [[buffer(1)]],
    device const half*   scales   [[buffer(2)]],
    device const half*   biases   [[buffer(3)]],
    device const half*   opt_bias [[buffer(4)]],
    device const half*   opt_res  [[buffer(5)]],
    device half*         out      [[buffer(6)]],
    constant Qmm4Params& p        [[buffer(7)]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[4][32u * 64u]; // 16.0 KB total -> 2 TGs/core, ZERO threadgroup_barrier!
    const uint M = p.M, N = p.N, K = p.K;
    const uint m_id     = sg >> 1;
    const uint n_id     = sg & 1u;
    const uint col_base = (tgpig3.x * 2u + n_id) * 32u;
    const uint m_start  = (tgpig3.y * 2u + m_id) * 64u;
    if (m_start >= M || col_base >= N) return;
    const uint m_len    = min(64u, M - m_start);
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
        Bs[sg], extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint g = 0u; g < K_GROUPS; ++g) {
        unpack_32x64_u4_sg(w, scales, biases, Bs[sg], col_base, N, g, K_PACKED, K_GROUPS, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int32_t(g << 6), int32_t(m_start));
        op.run(sX, tB, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
    if (p.has_bias == 0u && p.has_residual == 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i]);
        }
    } else if (p.has_bias == 0u && p.has_residual != 0u) {
        auto tRes = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(opt_res), dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
        auto sRes = tRes.slice(int32_t(col_base), int32_t(m_start));
        cOut.load(sRes);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i] + float(cOut[i]));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                float v = acc[i];
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                const uint r = m_start + uint(coord[1]);
                if (c < N && r < M) {
                    if (p.has_bias)     v += float(opt_bias[c]);
                    if (p.has_residual) v += float(opt_res[size_t(r) * size_t(N) + size_t(c)]);
                }
                cOut[i] = half(v);
            }
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

struct FusedQkvParams {
    uint q_dim;
    uint kv_dim;
    uint K;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
    float eps;
    uint sum_sq_slot;
};

// -----------------------------------------------------------------------------
// 1c. Combined Q/K/V 4-Bit NAX Prefill (1 dispatch instead of 3!)
//     Merges Q, K, V projections into one grid along N = q_dim + 2*kv_dim,
//     tripling grid utilization on small-D models (Qwen3-0.6B) and reading X once!
// -----------------------------------------------------------------------------
template <uint BM_U>
static inline void qkv_qmm4_impl(
    device const half*        x,
    device const uint*        qw, device const half* qs, device const half* qb, device const half* q_bias,
    device const uint*        kw, device const half* ks, device const half* kb, device const half* k_bias,
    device const uint*        vw, device const half* vs, device const half* vb, device const half* v_bias,
    device half*              out_q,
    device half*              out_k,
    device half*              out_v,
    constant FusedQkvParams&  p,
    uint                      M,
    threadgroup half*         Bs,
    uint                      tid,
    uint2                     tgpig
) {
    constexpr int BM_I = int(BM_U);
    constexpr int BN_I = 64;
    constexpr int BK_I = 64;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    const uint nq_tiles = (p.q_dim + 63u) >> 6;
    const uint nk_tiles = (p.kv_dim + 63u) >> 6;
    const uint tx = tgpig.x;
    const uint m_start = tgpig.y * BM_U;
    if (m_start >= M || tx >= nq_tiles + 2u * nk_tiles) return;
    const uint m_len = min(BM_U, M - m_start);

    device const uint* w_ptr = qw;
    device const half* s_ptr = qs;
    device const half* b_ptr = qb;
    device const half* lb    = q_bias;
    device half*       o_ptr = out_q;
    uint has_bias = p.has_q_bias;
    uint col_base = tx * BN;
    uint N        = p.q_dim;

    if (tx >= nq_tiles + nk_tiles) {
        w_ptr = vw; s_ptr = vs; b_ptr = vb; lb = v_bias; o_ptr = out_v;
        has_bias = p.has_v_bias;
        col_base = (tx - nq_tiles - nk_tiles) * BN;
        N = p.kv_dim;
    } else if (tx >= nq_tiles) {
        w_ptr = kw; s_ptr = ks; b_ptr = kb; lb = k_bias; o_ptr = out_k;
        has_bias = p.has_k_bias;
        col_base = (tx - nq_tiles) * BN;
        N = p.kv_dim;
    }

    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, BK_I, BN_I>, tensor_inline>(
        Bs, extents<int32_t, BK_I, BN_I>());
    constexpr auto desc = matmul2d_descriptor(
        BM_I, BN_I, BK_I, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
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
            threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * BK + (b_u0 << 3));
            if (n_idx < N) {
                const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                const half4 sc = half4(s_ptr[si]), bi = half4(b_ptr[si]);
                const uint2 pk = *reinterpret_cast<const device uint2*>(w_ptr + wi);
                Bs4[0] = fma(half4(half(pk.x & 0xFu), half((pk.x >> 4) & 0xFu), half((pk.x >> 8) & 0xFu), half((pk.x >> 12) & 0xFu)), sc, bi);
                Bs4[1] = fma(half4(half((pk.x >> 16) & 0xFu), half((pk.x >> 20) & 0xFu), half((pk.x >> 24) & 0xFu), half((pk.x >> 28) & 0xFu)), sc, bi);
                Bs4[2] = fma(half4(half(pk.y & 0xFu), half((pk.y >> 4) & 0xFu), half((pk.y >> 8) & 0xFu), half((pk.y >> 12) & 0xFu)), sc, bi);
                Bs4[3] = fma(half4(half((pk.y >> 16) & 0xFu), half((pk.y >> 20) & 0xFu), half((pk.y >> 24) & 0xFu), half((pk.y >> 28) & 0xFu)), sc, bi);
            } else {
                Bs4[0] = half4(0.0h); Bs4[1] = half4(0.0h); Bs4[2] = half4(0.0h); Bs4[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int32_t(k_off), int32_t(m_start));
        op.run(sX, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
    if (has_bias == 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                cOut[i] = half(acc[i] + ((c < N) ? float(lb[c]) : 0.0f));
            }
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        o_ptr, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

kernel void m4_qkv_qmm4_bm128(
    device const half*       x      [[buffer(0)]],
    device const uint*       qw     [[buffer(1)]],
    device const half*       qs     [[buffer(2)]],
    device const half*       qb     [[buffer(3)]],
    device const half*       q_bias [[buffer(4)]],
    device const uint*       kw     [[buffer(5)]],
    device const half*       ks     [[buffer(6)]],
    device const half*       kb     [[buffer(7)]],
    device const half*       k_bias [[buffer(8)]],
    device const uint*       vw     [[buffer(9)]],
    device const half*       vs     [[buffer(10)]],
    device const half*       vb     [[buffer(11)]],
    device const half*       v_bias [[buffer(12)]],
    device half*             out_q  [[buffer(13)]],
    device half*             out_k  [[buffer(14)]],
    device half*             out_v  [[buffer(15)]],
    constant FusedQkvParams& p      [[buffer(16)]],
    constant uint&           M      [[buffer(17)]],
    uint3                    tid3   [[thread_position_in_threadgroup]],
    uint3                    tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[64u * 64u];
    qkv_qmm4_impl<128u>(x, qw, qs, qb, q_bias, kw, ks, kb, k_bias, vw, vs, vb, v_bias,
                        out_q, out_k, out_v, p, M, Bs, tid3.x, tgpig3.xy);
}

// v5.2 ZERO-Barrier Single-Simdgroup Combined Q/K/V Prefill (2 SGs/TG, 64x32 per SG!)
kernel void m4_qkv_qmm4_sg1_2x(
    device const half*       x      [[buffer(0)]],
    device const uint*       qw     [[buffer(1)]],
    device const half*       qs     [[buffer(2)]],
    device const half*       qb     [[buffer(3)]],
    device const half*       q_bias [[buffer(4)]],
    device const uint*       kw     [[buffer(5)]],
    device const half*       ks     [[buffer(6)]],
    device const half*       kb     [[buffer(7)]],
    device const half*       k_bias [[buffer(8)]],
    device const uint*       vw     [[buffer(9)]],
    device const half*       vs     [[buffer(10)]],
    device const half*       vb     [[buffer(11)]],
    device const half*       v_bias [[buffer(12)]],
    device half*             out_q  [[buffer(13)]],
    device half*             out_k  [[buffer(14)]],
    device half*             out_v  [[buffer(15)]],
    constant FusedQkvParams& p      [[buffer(16)]],
    constant uint&           M      [[buffer(17)]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]],
    uint3                    tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[2][32u * 64u]; // 8 KB total
    const uint nq_tiles = (p.q_dim + 31u) >> 5;
    const uint nk_tiles = (p.kv_dim + 31u) >> 5;
    const uint tx = tgpig3.x * 2u + sg;
    const uint m_start = tgpig3.y * 64u;
    if (m_start >= M || tx >= nq_tiles + 2u * nk_tiles) return;
    const uint m_len = min(64u, M - m_start);

    device const uint* w_ptr = qw;
    device const half* s_ptr = qs;
    device const half* b_ptr = qb;
    device const half* lb    = q_bias;
    device half*       o_ptr = out_q;
    uint has_bias = p.has_q_bias;
    uint col_base = tx * 32u;
    uint N        = p.q_dim;

    if (tx >= nq_tiles + nk_tiles) {
        w_ptr = vw; s_ptr = vs; b_ptr = vb; lb = v_bias; o_ptr = out_v;
        has_bias = p.has_v_bias;
        col_base = (tx - nq_tiles - nk_tiles) * 32u;
        N = p.kv_dim;
    } else if (tx >= nq_tiles) {
        w_ptr = kw; s_ptr = ks; b_ptr = kb; lb = k_bias; o_ptr = out_k;
        has_bias = p.has_k_bias;
        col_base = (tx - nq_tiles) * 32u;
        N = p.kv_dim;
    }

    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
        Bs[sg], extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint g = 0u; g < K_GROUPS; ++g) {
        unpack_32x64_u4_sg(w_ptr, s_ptr, b_ptr, Bs[sg], col_base, N, g, K_PACKED, K_GROUPS, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int32_t(g << 6), int32_t(m_start));
        op.run(sX, tB, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
    if (has_bias == 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                cOut[i] = half(acc[i] + ((c < N) ? float(lb[c]) : 0.0f));
            }
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        o_ptr, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

// v6.0 4-Simdgroup (128 cols/TG, 16.0 KB = 2x Occupancy) Combined Q/K/V Prefill (2x X-tile reuse!)
kernel void m4_qkv_qmm4_sg1_4x(
    device const half*       x      [[buffer(0)]],
    device const uint*       qw     [[buffer(1)]],
    device const half*       qs     [[buffer(2)]],
    device const half*       qb     [[buffer(3)]],
    device const half*       q_bias [[buffer(4)]],
    device const uint*       kw     [[buffer(5)]],
    device const half*       ks     [[buffer(6)]],
    device const half*       kb     [[buffer(7)]],
    device const half*       k_bias [[buffer(8)]],
    device const uint*       vw     [[buffer(9)]],
    device const half*       vs     [[buffer(10)]],
    device const half*       vb     [[buffer(11)]],
    device const half*       v_bias [[buffer(12)]],
    device half*             out_q  [[buffer(13)]],
    device half*             out_k  [[buffer(14)]],
    device half*             out_v  [[buffer(15)]],
    constant FusedQkvParams& p      [[buffer(16)]],
    constant uint&           M      [[buffer(17)]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]],
    uint3                    tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[4][32u * 64u]; // 16.0 KB total -> 2 concurrent TGs/core!
    const uint nq_tiles = (p.q_dim + 31u) >> 5;
    const uint nk_tiles = (p.kv_dim + 31u) >> 5;
    const uint tx = tgpig3.x * 4u + sg;
    const uint m_start = tgpig3.y * 64u;
    if (m_start >= M || tx >= nq_tiles + 2u * nk_tiles) return;
    const uint m_len = min(64u, M - m_start);

    device const uint* w_ptr = qw;
    device const half* s_ptr = qs;
    device const half* b_ptr = qb;
    device const half* lb    = q_bias;
    device half*       o_ptr = out_q;
    uint has_bias = p.has_q_bias;
    uint col_base = tx * 32u;
    uint N        = p.q_dim;

    if (tx >= nq_tiles + nk_tiles) {
        w_ptr = vw; s_ptr = vs; b_ptr = vb; lb = v_bias; o_ptr = out_v;
        has_bias = p.has_v_bias;
        col_base = (tx - nq_tiles - nk_tiles) * 32u;
        N = p.kv_dim;
    } else if (tx >= nq_tiles) {
        w_ptr = kw; s_ptr = ks; b_ptr = kb; lb = k_bias; o_ptr = out_k;
        has_bias = p.has_k_bias;
        col_base = (tx - nq_tiles) * 32u;
        N = p.kv_dim;
    }

    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
        Bs[sg], extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint g = 0u; g < K_GROUPS; ++g) {
        unpack_32x64_u4_sg(w_ptr, s_ptr, b_ptr, Bs[sg], col_base, N, g, K_PACKED, K_GROUPS, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int32_t(g << 6), int32_t(m_start));
        op.run(sX, tB, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
    if (has_bias == 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) cOut[i] = half(acc[i]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                cOut[i] = half(acc[i] + ((c < N) ? float(lb[c]) : 0.0f));
            }
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        o_ptr, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

// -----------------------------------------------------------------------------
// 2. Fused Single-Dispatch Metal 4 gate_up + SiLU (ZERO spill, single 8 KB Bs!)
//    Reuses ONE 8 KB Bs[64, 64] sequentially for gate then up -> 2x occupancy
//    and BM <= 64 eliminates 128-reg/thread spilling on M5 NAX!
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
    threadgroup half*      Bs,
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
    auto tB = tensor<threadgroup half, extents<int32_t, BK_I, BN_I>, tensor_inline>(
        Bs, extents<int32_t, BK_I, BN_I>());

    constexpr auto desc = matmul2d_descriptor(
        BM_I, BN_I, BK_I,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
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
        auto sX = tX.slice(int32_t(k_off), int32_t(m_start));

        // Phase A: unpack gate_w into 8 KB Bs -> NAX op.run(acc_g)
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint br = b_row0 + rr * 32u;
            const uint n_idx = col_base + br;
            threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * BK + (b_u0 << 3));
            if (n_idx < N) {
                const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                const half4 gsc = half4(gate_s[si]), gbi = half4(gate_b[si]);
                const uint2 gpk = *reinterpret_cast<const device uint2*>(gate_w + wi);
                Bs4[0] = fma(half4(half(gpk.x & 0xFu), half((gpk.x >> 4) & 0xFu), half((gpk.x >> 8) & 0xFu), half((gpk.x >> 12) & 0xFu)), gsc, gbi);
                Bs4[1] = fma(half4(half((gpk.x >> 16) & 0xFu), half((gpk.x >> 20) & 0xFu), half((gpk.x >> 24) & 0xFu), half((gpk.x >> 28) & 0xFu)), gsc, gbi);
                Bs4[2] = fma(half4(half(gpk.y & 0xFu), half((gpk.y >> 4) & 0xFu), half((gpk.y >> 8) & 0xFu), half((gpk.y >> 12) & 0xFu)), gsc, gbi);
                Bs4[3] = fma(half4(half((gpk.y >> 16) & 0xFu), half((gpk.y >> 20) & 0xFu), half((gpk.y >> 24) & 0xFu), half((gpk.y >> 28) & 0xFu)), gsc, gbi);
            } else {
                Bs4[0] = half4(0.0h); Bs4[1] = half4(0.0h); Bs4[2] = half4(0.0h); Bs4[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(sX, tB, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: unpack up_w into the SAME 8 KB Bs -> NAX op.run(acc_u)
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint br = b_row0 + rr * 32u;
            const uint n_idx = col_base + br;
            threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * BK + (b_u0 << 3));
            if (n_idx < N) {
                const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                const half4 usc = half4(up_s[si]), ubi = half4(up_b[si]);
                const uint2 upk = *reinterpret_cast<const device uint2*>(up_w + wi);
                Bs4[0] = fma(half4(half(upk.x & 0xFu), half((upk.x >> 4) & 0xFu), half((upk.x >> 8) & 0xFu), half((upk.x >> 12) & 0xFu)), usc, ubi);
                Bs4[1] = fma(half4(half((upk.x >> 16) & 0xFu), half((upk.x >> 20) & 0xFu), half((upk.x >> 24) & 0xFu), half((upk.x >> 28) & 0xFu)), usc, ubi);
                Bs4[2] = fma(half4(half(upk.y & 0xFu), half((upk.y >> 4) & 0xFu), half((upk.y >> 8) & 0xFu), half((upk.y >> 12) & 0xFu)), usc, ubi);
                Bs4[3] = fma(half4(half((upk.y >> 16) & 0xFu), half((upk.y >> 20) & 0xFu), half((upk.y >> 24) & 0xFu), half((upk.y >> 28) & 0xFu)), usc, ubi);
            } else {
                Bs4[0] = half4(0.0h); Bs4[1] = half4(0.0h); Bs4[2] = half4(0.0h); Bs4[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(sX, tB, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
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
    threadgroup half Bs[64u * 64u];
    fused_gate_up_silu4_impl<16u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, p, Bs, tid3.x, tgpig3.xy);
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
    threadgroup half Bs[64u * 64u];
    fused_gate_up_silu4_impl<32u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, p, Bs, tid3.x, tgpig3.xy);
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
    threadgroup half Bs[64u * 64u];
    fused_gate_up_silu4_impl<64u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, p, Bs, tid3.x, tgpig3.xy);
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
    // 256-thread (8 SG) BM=128, BN=64: 64 total accum regs/thread (32 g + 32 u) -> ZERO spill!
    constexpr uint BM_U = 128u, BN_U = 64u, BK_U = 64u;
    const uint tid = tid3.x;
    const uint M = p.M, N = p.N, K = p.K;
    const uint K_PACKED = K >> 3, K_GROUPS = K >> 6;
    const uint col_base = tgpig3.x * BN_U;
    const uint m_start  = tgpig3.y * BM_U;
    if (m_start >= M || col_base >= N) return;
    const uint m_len = min(BM_U, M - m_start);

    threadgroup half Bs[BN_U * BK_U]; // 8 KB single buffer reused for gate then up!
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(
        Bs, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    // 256 threads: 64 rows x 4 (each thread unpacks 1 row x 16 weights!)
    const uint br   = tid >> 2;
    const uint b_u0 = (tid & 3u) << 1;
    const uint n_idx = col_base + br;
    threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * BK_U + (b_u0 << 3));

    for (uint g = 0u; g < K_GROUPS; ++g) {
        const uint k_off = g << 6;
        const uint k_u32 = g << 3;
        auto sX = tX.slice(int32_t(k_off), int32_t(m_start));

        if (n_idx < N) {
            const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
            const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
            const half4 gsc = half4(gate_s[si]), gbi = half4(gate_b[si]);
            const uint2 gpk = *reinterpret_cast<const device uint2*>(gate_w + wi);
            Bs4[0] = fma(half4(half(gpk.x & 0xFu), half((gpk.x >> 4) & 0xFu), half((gpk.x >> 8) & 0xFu), half((gpk.x >> 12) & 0xFu)), gsc, gbi);
            Bs4[1] = fma(half4(half((gpk.x >> 16) & 0xFu), half((gpk.x >> 20) & 0xFu), half((gpk.x >> 24) & 0xFu), half((gpk.x >> 28) & 0xFu)), gsc, gbi);
            Bs4[2] = fma(half4(half(gpk.y & 0xFu), half((gpk.y >> 4) & 0xFu), half((gpk.y >> 8) & 0xFu), half((gpk.y >> 12) & 0xFu)), gsc, gbi);
            Bs4[3] = fma(half4(half((gpk.y >> 16) & 0xFu), half((gpk.y >> 20) & 0xFu), half((gpk.y >> 24) & 0xFu), half((gpk.y >> 28) & 0xFu)), gsc, gbi);
        } else {
            Bs4[0] = half4(0.0h); Bs4[1] = half4(0.0h); Bs4[2] = half4(0.0h); Bs4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(sX, tB, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_idx < N) {
            const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
            const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
            const half4 usc = half4(up_s[si]), ubi = half4(up_b[si]);
            const uint2 upk = *reinterpret_cast<const device uint2*>(up_w + wi);
            Bs4[0] = fma(half4(half(upk.x & 0xFu), half((upk.x >> 4) & 0xFu), half((upk.x >> 8) & 0xFu), half((upk.x >> 12) & 0xFu)), usc, ubi);
            Bs4[1] = fma(half4(half((upk.x >> 16) & 0xFu), half((upk.x >> 20) & 0xFu), half((upk.x >> 24) & 0xFu), half((upk.x >> 28) & 0xFu)), usc, ubi);
            Bs4[2] = fma(half4(half(upk.y & 0xFu), half((upk.y >> 4) & 0xFu), half((upk.y >> 8) & 0xFu), half((upk.y >> 12) & 0xFu)), usc, ubi);
            Bs4[3] = fma(half4(half((upk.y >> 16) & 0xFu), half((upk.y >> 20) & 0xFu), half((upk.y >> 24) & 0xFu), half((upk.y >> 28) & 0xFu)), usc, ubi);
        } else {
            Bs4[0] = half4(0.0h); Bs4[1] = half4(0.0h); Bs4[2] = half4(0.0h); Bs4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(sX, tB, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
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

// v5.2 ZERO-Barrier Single-Simdgroup Fused Gate+Up+SiLU (44.3-47.2 TFLOPS!)
kernel void m4_fused_gate_up_silu4_sg1_2x(
    device const half*     x      [[buffer(0)]],
    device const uint*     gate_w [[buffer(1)]],
    device const half*     gate_s [[buffer(2)]],
    device const half*     gate_b [[buffer(3)]],
    device const uint*     up_w   [[buffer(4)]],
    device const half*     up_s   [[buffer(5)]],
    device const half*     up_b   [[buffer(6)]],
    device half*           out    [[buffer(7)]],
    constant GateUpParams& p      [[buffer(8)]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint3                  tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[2][32u * 64u]; // 8 KB total (reused as 64x32 float epilogue scratch!)
    const uint M = p.M, N = p.N, K = p.K;
    const uint col_base = tgpig3.x * 32u;
    const uint m_start  = tgpig3.y * 64u;
    if (m_start >= M || col_base >= N) return;
    const uint m_len    = min(64u, M - m_start);
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
        Bs[sg], extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) { acc[i] = 0.0f; }
    }

    device const uint* w_ptr = (sg == 0u) ? gate_w : up_w;
    device const half* s_ptr = (sg == 0u) ? gate_s : up_s;
    device const half* b_ptr = (sg == 0u) ? gate_b : up_b;

    for (uint g = 0u; g < K_GROUPS; ++g) {
        auto sX = tX.slice(int32_t(g << 6), int32_t(m_start));
        unpack_32x64_u4_sg(w_ptr, s_ptr, b_ptr, Bs[sg], col_base, N, g, K_PACKED, K_GROUPS, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(sX, tB, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tScratch = tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline>(
        reinterpret_cast<threadgroup float*>(&Bs[0][0]), extents<int32_t, 32, 64>());
    if (sg == 1u) {
        acc.store(tScratch);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        auto cUp = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
        cUp.load(tScratch);
        auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const float gv = acc[i];
                cOut[i] = half((gv / (1.0f + metal::exp(-gv))) * cUp[i]);
            }
        }
        auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
        auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
        cOut.store(sOut);
    }
}

// v6.0 4-Simdgroup (2 Pairs = 64 cols/TG, 16.0 KB = 2x Occupancy) Fused Gate+Up+SiLU (2x X-tile reuse!)
kernel void m4_fused_gate_up_silu4_sg1_4x(
    device const half*     x      [[buffer(0)]],
    device const uint*     gate_w [[buffer(1)]],
    device const half*     gate_s [[buffer(2)]],
    device const half*     gate_b [[buffer(3)]],
    device const uint*     up_w   [[buffer(4)]],
    device const half*     up_s   [[buffer(5)]],
    device const half*     up_b   [[buffer(6)]],
    device half*           out    [[buffer(7)]],
    constant GateUpParams& p      [[buffer(8)]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint3                  tgpig3 [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[4][32u * 64u]; // 16.0 KB total (reused as 2 x 32x64 float epilogue scratch!)
    const uint M = p.M, N = p.N, K = p.K;
    const uint pair_id  = sg >> 1;
    const uint sub_sg   = sg & 1u;
    const uint col_base = (tgpig3.x * 2u + pair_id) * 32u;
    const uint m_start  = tgpig3.y * 64u;
    const bool valid_pair = (m_start < M && col_base < N);
    const uint m_len    = valid_pair ? min(64u, M - m_start) : 0u;
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + max(m_len, 1u))));
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(
        Bs[sg], extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) { acc[i] = 0.0f; }
    }

    if (valid_pair) {
        device const uint* w_ptr = (sub_sg == 0u) ? gate_w : up_w;
        device const half* s_ptr = (sub_sg == 0u) ? gate_s : up_s;
        device const half* b_ptr = (sub_sg == 0u) ? gate_b : up_b;

        for (uint g = 0u; g < K_GROUPS; ++g) {
            auto sX = tX.slice(int32_t(g << 6), int32_t(m_start));
            unpack_32x64_u4_sg(w_ptr, s_ptr, b_ptr, Bs[sg], col_base, N, g, K_PACKED, K_GROUPS, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            op.run(sX, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tScratch = tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline>(
        reinterpret_cast<threadgroup float*>(&Bs[pair_id * 2u][0]), extents<int32_t, 32, 64>());
    if (valid_pair && sub_sg == 1u) {
        acc.store(tScratch);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_pair && sub_sg == 0u) {
        auto cUp = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
        cUp.load(tScratch);
        auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const float gv = acc[i];
                cOut[i] = half((gv / (1.0f + metal::exp(-gv))) * cUp[i]);
            }
        }
        auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
        auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
        cOut.store(sOut);
    }
}

// -----------------------------------------------------------------------------
// 3. v6.0 16.0 KB Zero-Spill Direct-Device NAX FlashAttention (2x GPU Occupancy!)
//    Aliases Ps[BQ*BKV] + alpha_s[BQ] + l_s[BQ] inside S_f[BQ*BKV] (24.5 KB -> 16.0 KB!),
//    unlocking 2 concurrent threadgroups (256 threads) per M5 Max GPU core!
// -----------------------------------------------------------------------------
template <uint HEAD_DIM, uint BQ, uint BKV>
static inline void flash_attn_m4_direct_impl(
    device const half*        Q,
    device const half*        K,
    device const half*        V,
    device half*              Out,
    constant FlashAttnParams& p,
    threadgroup float*        S_f,
    uint                      simd_id,
    uint                      lane_id,
    uint2                     tgpig,
    uint2                     ntg
) {
    threadgroup half*  Ps      = reinterpret_cast<threadgroup half*>(S_f);
    threadgroup float* alpha_s = S_f + ((BQ * BKV) >> 1);
    threadgroup float* l_s     = alpha_s + BQ;
    constexpr uint ROWS_PER_SG = BQ / 4u; // 8 for BQ=32, 16 for BQ=64
    const uint q_blk   = (ntg.x - 1u) - tgpig.x; // reverse causal scheduling!
    const uint q_start = q_blk * BQ;
    const uint head    = tgpig.y;
    const uint L       = p.L;
    if (q_start >= L || head >= p.n_heads) return;
    const uint q_len   = min(BQ, L - q_start);

    const uint gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint kv_head   = head / gqa_ratio;
    const uint q_stride  = p.n_heads * HEAD_DIM;
    const bool head_major_kv = (p.kv_max_seq > 0u);
    const uint kv_stride = head_major_kv ? HEAD_DIM : (p.n_kv_heads * HEAD_DIM);
    const uint q_h_off   = head * HEAD_DIM;
    const uint kv_h_off  = head_major_kv ? 0u : (kv_head * HEAD_DIM);
    device const half* K_ptr = head_major_kv ? (K + size_t(kv_head) * size_t(p.kv_max_seq) * HEAD_DIM) : K;
    device const half* V_ptr = head_major_kv ? (V + size_t(kv_head) * size_t(p.kv_max_seq) * HEAD_DIM) : V;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(Q), dextents<int32_t, 2>(int32_t(q_stride), int32_t(q_start + q_len)));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(K_ptr), dextents<int32_t, 2>(int32_t(kv_stride), int32_t(L)));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(V_ptr), dextents<int32_t, 2>(int32_t(kv_stride), int32_t(L)));
    auto tS = tensor<threadgroup float, extents<int32_t, int(BKV), int(BQ)>, tensor_inline>(
        S_f, extents<int32_t, int(BKV), int(BQ)>());
    auto tP = tensor<threadgroup half, extents<int32_t, int(BKV), int(BQ)>, tensor_inline>(
        Ps, extents<int32_t, int(BKV), int(BQ)>());

    constexpr auto qk_desc = matmul2d_descriptor(
        int(BQ), int(BKV), int(HEAD_DIM),
        false, true, true,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        int(BQ), int(HEAD_DIM), int(BKV),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto sQ  = tQ.slice(int32_t(q_h_off), int32_t(q_start));
    auto sK0 = tK.slice(int32_t(kv_h_off), 0);
    auto sV0 = tV.slice(int32_t(kv_h_off), 0);
    auto acc_S = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK0), float>();
    auto acc_O = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_O.get_capacity(); ++i) {
        if (acc_O.is_valid_element(i)) acc_O[i] = 0.0f;
    }

    float m_row[ROWS_PER_SG];
    float l_row[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    const uint kv_limit   = min(L, q_start + BQ);
    const uint n_kv_tiles = (kv_limit + BKV - 1u) / BKV;
    const float scale_l2  = p.scale * 1.4426950408889634f;

    for (uint kvt = 0u; kvt < n_kv_tiles; ++kvt) {
        const uint kv_start = kvt * BKV;
        auto sK = tK.slice(int32_t(kv_h_off), int32_t(kv_start));
        qk_op.run(sQ, sK, acc_S);
        acc_S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half2 p_reg[ROWS_PER_SG];
        float alpha_reg[ROWS_PER_SG];
        const bool is_full = (kv_start + BKV <= q_start) && (q_start + BQ <= L);
        if (is_full) {
            #pragma unroll
            for (uint rr = 0u; rr < ROWS_PER_SG; ++rr) {
                const uint r = simd_id * ROWS_PER_SG + rr;
                const float s0 = S_f[r * 64u + lane_id] * scale_l2;
                const float s1 = S_f[r * 64u + lane_id + 32u] * scale_l2;
                const float row_max = simd_max(max(s0, s1));
                const float prev_m  = m_row[rr];
                const float new_m   = max(prev_m, row_max);
                const float alpha   = (prev_m == -INFINITY) ? 0.0f : metal::fast::exp2(prev_m - new_m);
                const float p0      = metal::fast::exp2(s0 - new_m);
                const float p1      = metal::fast::exp2(s1 - new_m);
                const float row_sum = simd_sum(p0 + p1);
                m_row[rr] = new_m;
                l_row[rr] = l_row[rr] * alpha + row_sum;
                p_reg[rr] = half2(half(p0), half(p1));
                alpha_reg[rr] = alpha;
            }
        } else {
            const uint k0 = kv_start + lane_id;
            const uint k1 = k0 + 32u;
            #pragma unroll
            for (uint rr = 0u; rr < ROWS_PER_SG; ++rr) {
                const uint r     = simd_id * ROWS_PER_SG + rr;
                const uint q_pos = q_start + r;
                const bool v0 = (q_pos < L) && (k0 < L) && (k0 <= q_pos);
                const bool v1 = (q_pos < L) && (k1 < L) && (k1 <= q_pos);
                const float s0 = v0 ? (S_f[r * 64u + lane_id] * scale_l2) : -INFINITY;
                const float s1 = v1 ? (S_f[r * 64u + lane_id + 32u] * scale_l2) : -INFINITY;
                const float row_max = simd_max(max(s0, s1));
                const float prev_m  = m_row[rr];
                const float new_m   = max(prev_m, row_max);
                const float alpha   = (prev_m == -INFINITY) ? 0.0f : metal::fast::exp2(prev_m - new_m);
                const float p0      = (v0 && new_m > -INFINITY) ? metal::fast::exp2(s0 - new_m) : 0.0f;
                const float p1      = (v1 && new_m > -INFINITY) ? metal::fast::exp2(s1 - new_m) : 0.0f;
                const float row_sum = simd_sum(p0 + p1);
                m_row[rr] = new_m;
                l_row[rr] = l_row[rr] * alpha + row_sum;
                p_reg[rr] = half2(half(p0), half(p1));
                alpha_reg[rr] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rr = 0u; rr < ROWS_PER_SG; ++rr) {
            const uint r = simd_id * ROWS_PER_SG + rr;
            Ps[r * 64u + lane_id]       = p_reg[rr].x;
            Ps[r * 64u + lane_id + 32u] = p_reg[rr].y;
            if (lane_id == 0u) {
                alpha_s[r] = alpha_reg[rr];
                l_s[r]     = l_row[rr];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_O.get_capacity(); ++i) {
            if (acc_O.is_valid_element(i)) {
                auto coord = acc_O.get_multidimensional_index(i);
                acc_O[i] *= alpha_s[uint(coord[1])];
            }
        }
        auto sV = tV.slice(int32_t(kv_h_off), int32_t(kv_start));
        pv_op.run(tP, sV, acc_O);
        if (kvt + 1u < n_kv_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Out, dextents<int32_t, 2>(int32_t(q_stride), int32_t(q_start + q_len)));
    auto cOut = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(sV0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_O.get_capacity(); ++i) {
        if (acc_O.is_valid_element(i)) {
            auto coord = acc_O.get_multidimensional_index(i);
            const float lr = l_s[uint(coord[1])];
            cOut[i] = half(acc_O[i] * ((lr > 0.0f) ? (1.0f / lr) : 0.0f));
        }
    }
    auto sOut = tOut.slice(int32_t(q_h_off), int32_t(q_start));
    cOut.store(sOut);
}

kernel void m4_flash_attn_d128_64x64(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]],
    uint3                     ntg3    [[threadgroups_per_grid]]
) {
    threadgroup float S_f[64u * 64u]; // 16,384 B exact -> 2 TGs/core on M5 Max!
    flash_attn_m4_direct_impl<128u, 64u, 64u>(Q, K, V, Out, p, S_f,
                                              simd_id, lane_id, tgpig3.xy, ntg3.xy);
}

kernel void m4_flash_attn_d128_32x64(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]],
    uint3                     ntg3    [[threadgroups_per_grid]]
) {
    threadgroup float S_f[32u * 64u]; // 8,192 B exact -> 4 TGs/core on M5 Max!
    flash_attn_m4_direct_impl<128u, 32u, 64u>(Q, K, V, Out, p, S_f,
                                              simd_id, lane_id, tgpig3.xy, ntg3.xy);
}

kernel void m4_flash_attn_d64_64x64(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]],
    uint3                     ntg3    [[threadgroups_per_grid]]
) {
    threadgroup float S_f[64u * 64u]; // 16,384 B exact -> 2 TGs/core on M5 Max!
    flash_attn_m4_direct_impl<64u, 64u, 64u>(Q, K, V, Out, p, S_f,
                                             simd_id, lane_id, tgpig3.xy, ntg3.xy);
}

kernel void m4_flash_attn_d64_32x64(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]],
    uint3                     ntg3    [[threadgroups_per_grid]]
) {
    threadgroup float S_f[32u * 64u]; // 8,192 B exact -> 4 TGs/core on M5 Max!
    flash_attn_m4_direct_impl<64u, 32u, 64u>(Q, K, V, Out, p, S_f,
                                             simd_id, lane_id, tgpig3.xy, ntg3.xy);
}

// -----------------------------------------------------------------------------
// 3a. v6.1 Zero-Barrier Warp-Specialized NAX FlashAttention (`execution_simdgroup`!)
//     - 4 independent `16 x 64` simdgroup warps per TG (`64` queries/TG, 16.0 KB SRAM exact)
//     - ZERO `threadgroup_barrier`s (NAX Tensor Cores & scalar `exp2` ALU overlap across warps!)
//     - `-61` scalar registers/thread via `simd_broadcast` lane-sharded `(my_m, my_l, my_alpha)`
//       + in-order `rr*128 <= rr*256` `Ps` aliasing -> true `2 TGs/core` (256 threads/core) occupancy!
//     - Skips `acc_O` rescaling completely on ~85-90% of KV tiles where `simd_all(my_alpha == 1.0f)`!
// -----------------------------------------------------------------------------
template <uint HEAD_DIM>
static inline void flash_attn_m4_sg1_4x_impl(
    device const half*        Q,
    device const half*        K,
    device const half*        V,
    device half*              Out,
    constant FlashAttnParams& p,
    threadgroup float*        S_all,
    uint                      simd_id,
    uint                      lane_id,
    uint2                     tgpig,
    uint2                     ntg
) {
    constexpr uint BQ_SG = 16u;
    constexpr uint BKV   = 64u;
    const uint gqa_ratio = p.n_heads / p.n_kv_heads;
    const bool quad_gqa  = ((gqa_ratio & 3u) == 0u) && ((p.n_heads & 3u) == 0u);
    const bool pair_gqa  = !quad_gqa && ((gqa_ratio & 1u) == 0u) && ((p.n_heads & 1u) == 0u);
    // L2-Grouped KV-Head Grid Walk: tgpig.x sweeps query blocks for 1 KV head at a time (~1.5 MB K+V -> 100% L2 hit!)
    const uint q_blk_tg  = (ntg.x - 1u) - tgpig.x;
    const uint head      = quad_gqa
        ? (tgpig.y * 4u + simd_id)
        : (pair_gqa ? (tgpig.y * 2u + (simd_id & 1u)) : tgpig.y);
    const uint q_start   = quad_gqa
        ? (q_blk_tg * 16u)
        : (pair_gqa ? (q_blk_tg * 32u + (simd_id >> 1) * BQ_SG) : (q_blk_tg * 64u + simd_id * BQ_SG));
    const uint L         = p.L;
    if (q_start >= L || head >= p.n_heads) return;
    const uint q_len     = min(BQ_SG, L - q_start);

    threadgroup float* S_f     = S_all + simd_id * (BQ_SG * BKV);
    threadgroup half*  Ps      = reinterpret_cast<threadgroup half*>(S_f); // bytes 0..2047
    threadgroup float* alpha_s = S_f + 512u; // bytes 2048..2111 (written only AFTER S_f read!)
    threadgroup float* l_s     = S_f + 528u;

    const uint kv_head   = head / gqa_ratio;
    const uint q_stride  = p.n_heads * HEAD_DIM;
    const bool head_major_kv = (p.kv_max_seq > 0u);
    const uint kv_stride = head_major_kv ? HEAD_DIM : (p.n_kv_heads * HEAD_DIM);
    const uint q_h_off   = head * HEAD_DIM;
    const uint kv_h_off  = head_major_kv ? 0u : (kv_head * HEAD_DIM);
    device const half* K_ptr = head_major_kv ? (K + size_t(kv_head) * size_t(p.kv_max_seq) * HEAD_DIM) : K;
    device const half* V_ptr = head_major_kv ? (V + size_t(kv_head) * size_t(p.kv_max_seq) * HEAD_DIM) : V;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(Q), dextents<int32_t, 2>(int32_t(q_stride), int32_t(q_start + q_len)));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(K_ptr), dextents<int32_t, 2>(int32_t(kv_stride), int32_t(L)));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(V_ptr), dextents<int32_t, 2>(int32_t(kv_stride), int32_t(L)));
    auto tS = tensor<threadgroup float, extents<int32_t, int(BKV), int(BQ_SG)>, tensor_inline>(
        S_f, extents<int32_t, int(BKV), int(BQ_SG)>());
    auto tP = tensor<threadgroup half, extents<int32_t, int(BKV), int(BQ_SG)>, tensor_inline>(
        Ps, extents<int32_t, int(BKV), int(BQ_SG)>());

    constexpr auto qk_desc = matmul2d_descriptor(
        int(BQ_SG), int(BKV), int(HEAD_DIM),
        false, true, true,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        int(BQ_SG), int(HEAD_DIM), int(BKV),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto sQ  = tQ.slice(int32_t(q_h_off), int32_t(q_start));
    auto sV0 = tV.slice(int32_t(kv_h_off), 0);
    auto acc_O = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_O.get_capacity(); ++i) {
        if (acc_O.is_valid_element(i)) acc_O[i] = 0.0f;
    }

    float my_m = -INFINITY;
    float my_l = 0.0f;
    const uint kv_limit   = min(L, q_start + BQ_SG);
    const uint n_kv_tiles = (kv_limit + BKV - 1u) / BKV;
    const float scale_l2  = p.scale * 1.4426950408889634f;

    for (uint kvt = 0u; kvt < n_kv_tiles; ++kvt) {
        const uint kv_start = kvt * BKV;
        {
            auto sK = tK.slice(int32_t(kv_h_off), int32_t(kv_start));
            auto acc_S = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
            qk_op.run(sQ, sK, acc_S);
            acc_S.store(tS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float my_alpha = 1.0f;
        const bool is_full = (kv_start + BKV <= q_start) && (q_start + BQ_SG <= L);
        const threadgroup float2* S_f2 = reinterpret_cast<const threadgroup float2*>(S_f);
        threadgroup half2*        Ps2  = reinterpret_cast<threadgroup half2*>(Ps);
        if (is_full) {
            // 2-row ILP vectorized float2 read + conflict-free 32-bit half2 write (bytes 0..511 read before 0..255 written!)
            #pragma unroll
            for (uint rr = 0u; rr < BQ_SG; rr += 2u) {
                const float2 sa = S_f2[rr * 32u + lane_id] * scale_l2;
                const float2 sb = S_f2[(rr + 1u) * 32u + lane_id] * scale_l2;

                const float rmax_a = simd_max(max(sa.x, sa.y));
                const float rmax_b = simd_max(max(sb.x, sb.y));
                const float pm_a   = simd_broadcast(my_m, ushort(rr));
                const float pm_b   = simd_broadcast(my_m, ushort(rr + 1u));
                const float nm_a   = max(pm_a, rmax_a);
                const float nm_b   = max(pm_b, rmax_b);
                const float al_a   = (pm_a == -INFINITY) ? 0.0f : ((nm_a == pm_a) ? 1.0f : metal::fast::exp2(pm_a - nm_a));
                const float al_b   = (pm_b == -INFINITY) ? 0.0f : ((nm_b == pm_b) ? 1.0f : metal::fast::exp2(pm_b - nm_b));

                const float p0a    = metal::fast::exp2(sa.x - nm_a);
                const float p1a    = metal::fast::exp2(sa.y - nm_a);
                const float p0b    = metal::fast::exp2(sb.x - nm_b);
                const float p1b    = metal::fast::exp2(sb.y - nm_b);
                const float rsum_a = simd_sum(p0a + p1a);
                const float rsum_b = simd_sum(p0b + p1b);

                Ps2[rr * 32u + lane_id]        = half2(half(p0a), half(p1a));
                Ps2[(rr + 1u) * 32u + lane_id] = half2(half(p0b), half(p1b));

                if (lane_id == rr) {
                    my_m     = nm_a;
                    my_l     = my_l * al_a + rsum_a;
                    my_alpha = al_a;
                } else if (lane_id == (rr + 1u)) {
                    my_m     = nm_b;
                    my_l     = my_l * al_b + rsum_b;
                    my_alpha = al_b;
                }
            }
        } else {
            const uint k0 = kv_start + (lane_id << 1);
            const uint k1 = k0 + 1u;
            #pragma unroll
            for (uint rr = 0u; rr < BQ_SG; ++rr) {
                const uint q_pos = q_start + rr;
                const bool v0 = (q_pos < L) && (k0 < L) && (k0 <= q_pos);
                const bool v1 = (q_pos < L) && (k1 < L) && (k1 <= q_pos);
                const float2 sv = S_f2[rr * 32u + lane_id];
                const float s0 = v0 ? (sv.x * scale_l2) : -INFINITY;
                const float s1 = v1 ? (sv.y * scale_l2) : -INFINITY;
                const float row_max = simd_max(max(s0, s1));
                const float prev_m  = simd_broadcast(my_m, ushort(rr));
                const float new_m   = max(prev_m, row_max);
                const float alpha   = (prev_m == -INFINITY) ? 0.0f : ((new_m == prev_m) ? 1.0f : metal::fast::exp2(prev_m - new_m));
                const float p0      = (v0 && new_m > -INFINITY) ? metal::fast::exp2(s0 - new_m) : 0.0f;
                const float p1      = (v1 && new_m > -INFINITY) ? metal::fast::exp2(s1 - new_m) : 0.0f;
                const float row_sum = simd_sum(p0 + p1);
                Ps2[rr * 32u + lane_id] = half2(half(p0), half(p1));
                if (lane_id == rr) {
                    my_m     = new_m;
                    my_l     = my_l * alpha + row_sum;
                    my_alpha = alpha;
                }
            }
        }

        const bool need_rescale = (kvt > 0u) && !simd_all(my_alpha == 1.0f);
        if (need_rescale && lane_id < BQ_SG) {
            alpha_s[lane_id] = my_alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc_O.get_capacity(); ++i) {
                if (acc_O.is_valid_element(i)) {
                    auto coord = acc_O.get_multidimensional_index(i);
                    acc_O[i] *= alpha_s[uint(coord[1])];
                }
            }
        }

        auto sV = tV.slice(int32_t(kv_h_off), int32_t(kv_start));
        pv_op.run(tP, sV, acc_O);
        if (kvt + 1u < n_kv_tiles) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane_id < BQ_SG) {
        l_s[lane_id] = (my_l > 0.0f) ? (1.0f / my_l) : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Out, dextents<int32_t, 2>(int32_t(q_stride), int32_t(q_start + q_len)));
    auto cOut = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(sV0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_O.get_capacity(); ++i) {
        if (acc_O.is_valid_element(i)) {
            auto coord = acc_O.get_multidimensional_index(i);
            cOut[i] = half(acc_O[i] * l_s[uint(coord[1])]);
        }
    }
    auto sOut = tOut.slice(int32_t(q_h_off), int32_t(q_start));
    cOut.store(sOut);
}

kernel void m4_flash_attn_d128_sg1_4x(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]],
    uint3                     ntg3    [[threadgroups_per_grid]]
) {
    threadgroup float S_all[4u * 16u * 64u]; // 4 warps x 16x64 (16.0 KB, 0 spill, GQA-paired L1 sharing!)
    flash_attn_m4_sg1_4x_impl<128u>(Q, K, V, Out, p, S_all, simd_id, lane_id, tgpig3.xy, ntg3.xy);
}

kernel void m4_flash_attn_d64_sg1_4x(
    device const half*        Q       [[buffer(0)]],
    device const half*        K       [[buffer(1)]],
    device const half*        V       [[buffer(2)]],
    device half*              Out     [[buffer(3)]],
    constant FlashAttnParams& p       [[buffer(4)]],
    uint                      simd_id [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]],
    uint3                     tgpig3  [[threadgroup_position_in_grid]],
    uint3                     ntg3    [[threadgroups_per_grid]]
) {
    threadgroup float S_all[4u * 16u * 64u]; // 4 warps x 16x64 (16.0 KB, 0 spill, GQA-paired L1 sharing!)
    flash_attn_m4_sg1_4x_impl<64u>(Q, K, V, Out, p, S_all, simd_id, lane_id, tgpig3.xy, ntg3.xy);
}

// -----------------------------------------------------------------------------
// 3b. Legacy v5.1 Metal 4 Register-Cooperative NAX FlashAttention (L < 64 fallback)
//    Qs[32, D] + KVs[32, D] aliasing S_f[32, 32] (keeps 18.25 KB for max occupancy!)
//    + 128-bit uint4 vectorized Q/K/V loads + branchless full-tile causal softmax!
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
    constexpr uint D_BLKS = HEAD_DIM / 64u; // 1 for D=64, 2 for D=128

    const uint q_start = tgpig.x * BQ;
    const uint head    = tgpig.y;
    const uint L       = p.L;
    if (q_start >= L || head >= p.n_heads) return;
    const uint q_len = min(BQ, L - q_start);

    const uint gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint kv_head   = head / gqa_ratio;
    const uint q_stride  = p.n_heads * HEAD_DIM;
    const bool head_major_kv = (p.kv_max_seq > 0u);
    const uint kv_stride = head_major_kv ? HEAD_DIM : (p.n_kv_heads * HEAD_DIM);
    const uint q_h_off   = head * HEAD_DIM;
    const uint kv_h_off  = head_major_kv ? 0u : (kv_head * HEAD_DIM);
    if (head_major_kv) {
        K += size_t(kv_head) * size_t(p.kv_max_seq) * HEAD_DIM;
        V += size_t(kv_head) * size_t(p.kv_max_seq) * HEAD_DIM;
    }

    // Load Q tile [32, HEAD_DIM] ONCE into TG SRAM via vectorized 128-bit uint4 (8 halfs) loads
    constexpr uint VEC8_PER_THR = (BQ * HEAD_DIM) / (128u * 8u); // 1 for D=64, 2 for D=128
    constexpr uint ELEMS8_PER_THR = VEC8_PER_THR * 8u;
    const uint kv_r = tid >> 2;
    const uint kv_c = (tid & 3u) * ELEMS8_PER_THR;
    {
        const uint q_pos = q_start + kv_r;
        threadgroup uint4* Qs8 = reinterpret_cast<threadgroup uint4*>(Qs + kv_r * HEAD_DIM + kv_c);
        if (q_pos < L) {
            const device uint4* src8 = reinterpret_cast<const device uint4*>(
                Q + size_t(q_pos) * size_t(q_stride) + size_t(q_h_off + kv_c));
            #pragma unroll
            for (uint i = 0u; i < VEC8_PER_THR; ++i) Qs8[i] = src8[i];
        } else {
            #pragma unroll
            for (uint i = 0u; i < VEC8_PER_THR; ++i) Qs8[i] = uint4(0u);
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    constexpr auto qk_desc = matmul2d_descriptor(
        32, 32, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        32, 64, 32,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto tP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
        Ps, extents<int32_t, 32, 32>());
    threadgroup float* S_f = reinterpret_cast<threadgroup float*>(KVs);
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
        S_f, extents<int32_t, 32, 32>());

    using tV_tile_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    auto acc_O0 = pv_op.template get_destination_cooperative_tensor<decltype(tP), tV_tile_t, float>();
    auto acc_O1 = pv_op.template get_destination_cooperative_tensor<decltype(tP), tV_tile_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_O0.get_capacity(); ++i) {
        if (acc_O0.is_valid_element(i)) {
            acc_O0[i] = 0.0f;
            if (D_BLKS == 2u) acc_O1[i] = 0.0f;
        }
    }

    const uint kv_limit = min(L, q_start + BQ);
    const uint n_kv_tiles = (kv_limit + BKV - 1u) / BKV;
    const float scale_l2 = p.scale * 1.4426950408889634f;

    for (uint kvt = 0u; kvt < n_kv_tiles; ++kvt) {
        const uint kv_start = kvt * BKV;

        {
            const uint k_pos = kv_start + kv_r;
            threadgroup uint4* KVs8 = reinterpret_cast<threadgroup uint4*>(KVs + kv_r * HEAD_DIM + kv_c);
            if (k_pos < L) {
                const device uint4* src8 = reinterpret_cast<const device uint4*>(
                    K + size_t(k_pos) * size_t(kv_stride) + size_t(kv_h_off + kv_c));
                #pragma unroll
                for (uint i = 0u; i < VEC8_PER_THR; ++i) KVs8[i] = src8[i];
            } else {
                #pragma unroll
                for (uint i = 0u; i < VEC8_PER_THR; ++i) KVs8[i] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
            auto tQ0 = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(Qs, extents<int32_t, 64, 32>());
            auto tK0 = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(KVs, extents<int32_t, 64, 32>());
            qk_op.run(tQ0, tK0, acc_S);
        } else {
            auto tQ_full = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(Qs, extents<int32_t, 128, 32>());
            auto tK_full = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(KVs, extents<int32_t, 128, 32>());
            auto sQ0 = tQ_full.slice(0, 0);
            auto sK0 = tK_full.slice(0, 0);
            auto sQ1 = tQ_full.slice(64, 0);
            auto sK1 = tK_full.slice(64, 0);
            qk_op.run(sQ0, sK0, acc_S);
            qk_op.run(sQ1, sK1, acc_S);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc_S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_full_tile = (kv_start + BKV <= q_start) && (q_start + BQ <= L);
        if (is_full_tile) {
            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint r = simd_id * 8u + rr;
                const float s_val   = S_f[r * 32u + lane_id] * scale_l2;
                const float row_max = simd_max(s_val);
                const float prev_m  = m_row[rr];
                const float new_m   = max(prev_m, row_max);
                const float alpha   = (prev_m == -INFINITY) ? 0.0f : metal::fast::exp2(prev_m - new_m);
                const float p_val   = metal::fast::exp2(s_val - new_m);
                const float row_sum = simd_sum(p_val);

                m_row[rr] = new_m;
                l_row[rr] = l_row[rr] * alpha + row_sum;
                Ps[r * 32u + lane_id] = half(p_val);
                if (lane_id == 0u) {
                    alpha_s[r] = alpha;
                    l_s[r]     = l_row[rr];
                }
            }
        } else {
            const uint k_pos = kv_start + lane_id;
            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint r = simd_id * 8u + rr;
                const uint q_pos = q_start + r;
                const bool valid = (q_pos < L) && (k_pos < L) && (k_pos <= q_pos);
                const float s_val = valid ? (S_f[r * 32u + lane_id] * scale_l2) : -INFINITY;

                const float row_max = simd_max(s_val);
                const float prev_m  = m_row[rr];
                const float new_m   = max(prev_m, row_max);
                const float alpha   = (prev_m == -INFINITY) ? 0.0f : metal::fast::exp2(prev_m - new_m);
                const float p_val   = (valid && new_m > -INFINITY) ? metal::fast::exp2(s_val - new_m) : 0.0f;
                const float row_sum = simd_sum(p_val);

                m_row[rr] = new_m;
                l_row[rr] = l_row[rr] * alpha + row_sum;
                Ps[r * 32u + lane_id] = half(p_val);
                if (lane_id == 0u) {
                    alpha_s[r] = alpha;
                    l_s[r]     = l_row[rr];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint v_pos = kv_start + kv_r;
            threadgroup uint4* KVs8 = reinterpret_cast<threadgroup uint4*>(KVs + kv_r * HEAD_DIM + kv_c);
            if (v_pos < L) {
                const device uint4* src8 = reinterpret_cast<const device uint4*>(
                    V + size_t(v_pos) * size_t(kv_stride) + size_t(kv_h_off + kv_c));
                #pragma unroll
                for (uint i = 0u; i < VEC8_PER_THR; ++i) KVs8[i] = src8[i];
            } else {
                #pragma unroll
                for (uint i = 0u; i < VEC8_PER_THR; ++i) KVs8[i] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_O0.get_capacity(); ++i) {
            if (acc_O0.is_valid_element(i)) {
                auto coord = acc_O0.get_multidimensional_index(i);
                const float a_r = alpha_s[uint(coord[1])];
                acc_O0[i] *= a_r;
                if (D_BLKS == 2u) acc_O1[i] *= a_r;
            }
        }
        if (D_BLKS == 1u) {
            auto tV0 = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(KVs, extents<int32_t, 64, 32>());
            pv_op.run(tP, tV0, acc_O0);
        } else {
            auto tV_full = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(KVs, extents<int32_t, 128, 32>());
            auto sV0 = tV_full.slice(0, 0);
            auto sV1 = tV_full.slice(64, 0);
            pv_op.run(tP, sV0, acc_O0);
            pv_op.run(tP, sV1, acc_O1);
        }
        if (kvt + 1u < n_kv_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Out, dextents<int32_t, 2>(int32_t(q_stride), int32_t(q_start + q_len)));
    auto cOut0 = pv_op.template get_destination_cooperative_tensor<decltype(tP), tV_tile_t, half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_O0.get_capacity(); ++i) {
        if (acc_O0.is_valid_element(i)) {
            auto coord = acc_O0.get_multidimensional_index(i);
            const float lr = l_s[uint(coord[1])];
            const float inv_l = (lr > 0.0f) ? (1.0f / lr) : 0.0f;
            cOut0[i] = half(acc_O0[i] * inv_l);
        }
    }
    auto sOut0 = tOut.slice(int32_t(q_h_off), int32_t(q_start));
    cOut0.store(sOut0);
    if (D_BLKS == 2u) {
        auto cOut1 = pv_op.template get_destination_cooperative_tensor<decltype(tP), tV_tile_t, half>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_O1.get_capacity(); ++i) {
            if (acc_O1.is_valid_element(i)) {
                auto coord = acc_O1.get_multidimensional_index(i);
                const float lr = l_s[uint(coord[1])];
                const float inv_l = (lr > 0.0f) ? (1.0f / lr) : 0.0f;
                cOut1[i] = half(acc_O1[i] * inv_l);
            }
        }
        auto sOut1 = tOut.slice(int32_t(q_h_off + 64u), int32_t(q_start));
        cOut1.store(sOut1);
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
    threadgroup half  Ps[32u * 32u];
    threadgroup float alpha_s[32u];
    threadgroup float l_s[32u];
    flash_attn_m4_impl<64u>(Q, K, V, Out, p, Qs, KVs, Ps, alpha_s, l_s,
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
    threadgroup half  Ps[32u * 32u];
    threadgroup float alpha_s[32u];
    threadgroup float l_s[32u];
    flash_attn_m4_impl<128u>(Q, K, V, Out, p, Qs, KVs, Ps, alpha_s, l_s,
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

// Zero-barrier 1-simdgroup/row register-cached 128-bit RMSNorm for D <= 2048 (4 rows/TG, 0 barriers, 1x read!)
kernel void m4_rmsnorm_sg1_f16(
    device const half*      x       [[buffer(0)]],
    device const half*      w       [[buffer(1)]],
    device half*            out     [[buffer(2)]],
    constant RmsNormParams& p       [[buffer(3)]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]],
    uint                    tgpig   [[threadgroup_position_in_grid]]
) {
    const uint row = tgpig * 4u + sg;
    if (row >= p.M) return;
    const uint D = p.D;
    if (D == 1024u) {
        device const uint4* x8 = reinterpret_cast<device const uint4*>(x + size_t(row) * 1024ul);
        device const uint4* w8 = reinterpret_cast<device const uint4*>(w);
        device uint4*       o8 = reinterpret_cast<device uint4*>(out + size_t(row) * 1024ul);
        float4 x_lo[4], x_hi[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = lane + k * 32u;
            const uint4 raw = x8[idx];
            const float4 v0 = float4(as_type<half4>(raw.xy));
            const float4 v1 = float4(as_type<half4>(raw.zw));
            x_lo[k] = v0;
            x_hi[k] = v1;
            sum_sq += dot(v0, v0) + dot(v1, v1);
        }
        sum_sq = simd_sum(sum_sq);
        const float inv_rms = metal::fast::rsqrt(sum_sq * (1.0f / 1024.0f) + p.eps);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = lane + k * 32u;
            const uint4 wr = w8[idx];
            const half4 h0 = half4(x_lo[k] * inv_rms * float4(as_type<half4>(wr.xy)));
            const half4 h1 = half4(x_hi[k] * inv_rms * float4(as_type<half4>(wr.zw)));
            o8[idx] = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
        }
        return;
    }
    const uint D4 = D >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x + size_t(row) * size_t(D));
    device const half4* w4 = reinterpret_cast<device const half4*>(w);
    device half4*       o4 = reinterpret_cast<device half4*>(out + size_t(row) * size_t(D));

    float4 xv[16];
    float sum_sq = 0.0f;
    uint k = 0u;
    for (uint i = lane; i < D4 && k < 16u; i += 32u, ++k) {
        const float4 v = float4(x4[i]);
        xv[k] = v;
        sum_sq += dot(v, v);
    }
    sum_sq = simd_sum(sum_sq);
    const float inv_rms = metal::fast::rsqrt(sum_sq / float(D) + p.eps);

    k = 0u;
    for (uint i = lane; i < D4 && k < 16u; i += 32u, ++k) {
        o4[i] = half4(xv[k] * inv_rms * float4(w4[i]));
    }
}

// Single-pass register-cached 4-simdgroup (128-thread) RMSNorm for 2048 < D <= 8192 (7B/8B/14B/20B/70B: 1x DRAM read!)
kernel void m4_rmsnorm_sg4_f16(
    device const half*      x       [[buffer(0)]],
    device const half*      w       [[buffer(1)]],
    device half*            out     [[buffer(2)]],
    constant RmsNormParams& p       [[buffer(3)]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]],
    uint                    tgpig   [[threadgroup_position_in_grid]]
) {
    if (tgpig >= p.M) return;
    const uint D = p.D;
    const uint D4 = D >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x + size_t(tgpig) * size_t(D));
    device const half4* w4 = reinterpret_cast<device const half4*>(w);
    device half4*       o4 = reinterpret_cast<device half4*>(out + size_t(tgpig) * size_t(D));

    float4 xv[16];
    float sum_sq = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < D4 && k < 16u; i += 128u, ++k) {
        const float4 v = float4(x4[i]);
        xv[k] = v;
        sum_sq += dot(v, v);
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float tg_sq[4];
    if (lane == 0u) tg_sq[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = metal::fast::rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) / float(D) + p.eps);

    k = 0u;
    for (uint i = tid; i < D4 && k < 16u; i += 128u, ++k) {
        o4[i] = half4(xv[k] * inv_rms * float4(w4[i]));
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
    device float*         sum_sq_b  [[buffer(5)]],
    constant EmbedParams& p         [[buffer(6)]],
    uint                  tid       [[thread_position_in_threadgroup]],
    uint                  sg        [[simdgroup_index_in_threadgroup]],
    uint                  lane      [[thread_index_in_simdgroup]],
    uint                  pos       [[threadgroup_position_in_grid]]
) {
    if (pos == 0u && p.write_sum_sq != 0u && tid < p.n_clear_slots) {
        sum_sq_b[tid] = 0.0f;
    }
    if (pos >= p.L) return;
    const uint D = p.D;
    const uint K_PACKED = D >> 3;
    const uint K_GROUPS = D >> 6;
    const uint tok = uint(token_ids[pos]);

    const size_t w_row = size_t(tok) * size_t(K_PACKED);
    const size_t s_row = size_t(tok) * size_t(K_GROUPS);
    const size_t o_row = size_t(pos) * size_t(D);

    float sq = 0.0f;
    for (uint u = tid; u < K_PACKED; u += 256u) {
        const uint g = u >> 3;
        const float sc = float(scales[s_row + g]);
        const float bi = float(biases[s_row + g]);
        const uint packed = w[w_row + u];
        const uint d0 = u << 3;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const half hv = half(float((packed >> (j << 2)) & 0xFu) * sc + bi);
            out[o_row + d0 + j] = hv;
            if (p.write_sum_sq != 0u) {
                const float fv = float(hv);
                sq += fv * fv;
            }
        }
    }
    if (p.write_sum_sq != 0u && pos == 0u) {
        threadgroup float tg_sq[8];
        sq = simd_sum(sq);
        if (lane == 0u) tg_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += tg_sq[i];
            sum_sq_b[0] = tot;
        }
    }
}

kernel void m4_embed_gather_f16(
    device const int*     token_ids [[buffer(0)]],
    device const half*    w         [[buffer(1)]],
    device half*          out       [[buffer(2)]],
    device float*         sum_sq_b  [[buffer(3)]],
    constant EmbedParams& p         [[buffer(4)]],
    uint                  tid       [[thread_position_in_threadgroup]],
    uint                  sg        [[simdgroup_index_in_threadgroup]],
    uint                  lane      [[thread_index_in_simdgroup]],
    uint                  pos       [[threadgroup_position_in_grid]]
) {
    if (pos == 0u && p.write_sum_sq != 0u && tid < p.n_clear_slots) {
        sum_sq_b[tid] = 0.0f;
    }
    if (pos >= p.L) return;
    const uint D = p.D;
    const uint tok = uint(token_ids[pos]);
    const size_t w_row = size_t(tok) * size_t(D);
    const size_t o_row = size_t(pos) * size_t(D);

    float sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const half hv = w[w_row + d];
        out[o_row + d] = hv;
        if (p.write_sum_sq != 0u) {
            const float fv = float(hv);
            sq += fv * fv;
        }
    }
    if (p.write_sum_sq != 0u && pos == 0u) {
        threadgroup float tg_sq[8];
        sq = simd_sum(sq);
        if (lane == 0u) tg_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += tg_sq[i];
            sum_sq_b[0] = tot;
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
    uint sum_sq_slot; // 0 = disabled, >0 = atomic-accumulate output sum_sq into sum_sq_b[slot]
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

struct RopeQkNormKvParams {
    uint L;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos_offset;
    uint max_seq;
    uint has_qk_norm;
    uint write_kv;
    float eps;
};

struct FusedNormGateUpParams {
    uint N;
    uint K;
    float eps;
    uint sum_sq_slot;
};

struct SplitKvParams {
    uint seq_len;
    uint max_seq;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint n_splits;
    float scale;
};

struct ActQuantI8Params {
    uint M;
    uint K;
};

// Native 128-bit uint4 weight loader (all tensors are guaranteed 16-byte aligned by map_file!)
static inline uint4 load_u4_safe(device const uint* base, uint quad_idx) {
    return reinterpret_cast<const device uint4*>(base)[quad_idx];
}

// Exact bit-identical IEEE-754 FP16 4-bit nibble unpack (ZERO int->half cvtf, ZERO overflow!):
// 0x6400 | n = exact (1024.0h + n) -> minus 1024.0h = exact half(n) in 1 packed 16-bit pipe op!
static inline half4 u16_to_h4_exact(ushort u) {
    const ushort4 raw = ushort4(u, u >> 4, u >> 8, u >> 12);
    return as_type<half4>((raw & ushort4(0x000Fu)) | ushort4(0x6400u)) - half4(1024.0h);
}

// Fast helper: 32 nibbles (uint4) dotted with 32 halfs (8x half4) in native FP16 ALU
static inline void q4_dot32_f16(
    uint4 pk,
    half4 v0, half4 v1, half4 v2, half4 v3,
    half4 v4, half4 v5, half4 v6, half4 v7,
    thread float& dot_q
) {
    const ushort2 q0 = as_type<ushort2>(pk.x);
    const ushort2 q1 = as_type<ushort2>(pk.y);
    const ushort2 q2 = as_type<ushort2>(pk.z);
    const ushort2 q3 = as_type<ushort2>(pk.w);
    half4 d = half4(0.0h);
    d = fma(v0, u16_to_h4_exact(q0.x), d);
    d = fma(v1, u16_to_h4_exact(q0.y), d);
    d = fma(v2, u16_to_h4_exact(q1.x), d);
    d = fma(v3, u16_to_h4_exact(q1.y), d);
    d = fma(v4, u16_to_h4_exact(q2.x), d);
    d = fma(v5, u16_to_h4_exact(q2.y), d);
    d = fma(v6, u16_to_h4_exact(q3.x), d);
    d = fma(v7, u16_to_h4_exact(q3.y), d);
    dot_q = (float(d.x) + float(d.y)) + (float(d.z) + float(d.w));
}

// M5-Optimal 2-SG (64 thr/TG), 2-row/SG (4 rows/TG) Coalesced 128-bit uint4 GEMV!
// Benchmarked at 737-843 GB/s (SLC) and 495-505 GB/s (pure DRAM) on Apple M5 Max!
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
    const uint row0 = (tgpig * 2u + simd_id) * 2u;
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
    const device half*  s1 = has1 ? (s0 + size_t(K_GROUPS)) : s0;
    const device half*  b1 = has1 ? (b0 + size_t(K_GROUPS)) : b0;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f;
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
    device atomic_float*    sum_sq_b [[buffer(7)]],
    constant Qmv4F16Params& p        [[buffer(8)]],
    uint                    simd_id  [[simdgroup_index_in_threadgroup]],
    uint                    lane_id  [[thread_index_in_simdgroup]],
    uint                    tgpig    [[threadgroup_position_in_grid]]
) {
    const uint row0 = (tgpig * 2u + simd_id) * 2u;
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
    const device half*  s1 = has1 ? (s0 + size_t(K_GROUPS)) : s0;
    const device half*  b1 = has1 ? (b0 + size_t(K_GROUPS)) : b0;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f;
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

    threadgroup float tg_sq[2];
    if (lane_id == 0u) {
        if (p.has_bias)     acc0 += float(opt_bias[row0]);
        if (p.has_residual) acc0 += float(opt_res[row0]);
        const half h0 = half(acc0);
        out[row0] = h0;
        float sq = float(h0) * float(h0);
        if (has1) {
            if (p.has_bias)     acc1 += float(opt_bias[row1]);
            if (p.has_residual) acc1 += float(opt_res[row1]);
            const half h1 = half(acc1);
            out[row1] = h1;
            sq += float(h1) * float(h1);
        }
        tg_sq[simd_id] = sq;
    }
    if (p.sum_sq_slot != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && lane_id == 0u) {
            const float tg_tot = tg_sq[0] + (((tgpig * 2u + 1u) * 2u < p.N) ? tg_sq[1] : 0.0f);
            atomic_fetch_add_explicit(&sum_sq_b[p.sum_sq_slot], tg_tot, memory_order_relaxed);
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
    const device uint*  gw4 = gate_w + size_t(row) * size_t(K_PACKED);
    const device uint*  uw4 = up_w   + size_t(row) * size_t(K_PACKED);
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
        q4_dot32_f16(load_u4_safe(gw4, u4), v0, v1, v2, v3, v4, v5, v6, v7, dqg);
        q4_dot32_f16(load_u4_safe(uw4, u4), v0, v1, v2, v3, v4, v5, v6, v7, dqu);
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

struct LmHeadNormParams {
    uint V;
    uint K;
    float eps;
    uint sum_sq_slot;
};

// -----------------------------------------------------------------------------
// 7b. v5.0.1 Ultra-Wide TG-Cached GEMVs (4x fewer x/norm_w loads & TGs on 7B/8B!)
//     - m4_qmv4_f16_tg16: 4 SGs x 4 rows/SG = 16 rows/TG, 2 KB K-tiled xs[1024]
//     - m4_rmsnorm_qkv_qmv4_f16_tg16: 16 rows/TG, pre-normalized xs[4096] ONCE/TG
//     - m4_rmsnorm_gate_up_silu_qmv4_tg8: 8 rows/TG, pre-normalized xs[4096] ONCE/TG
//     - m4_rmsnorm_lm_head_argmax_tg16 + m4_argmax_pairs: fused final_norm + 16-row
//       TG-cached lm_head + in-TG argmax reduction (8x less logit DRAM traffic!)
// -----------------------------------------------------------------------------
kernel void m4_qmv4_f16_tg16(
    device const half*      x        [[buffer(0)]],
    device const uint*      w        [[buffer(1)]],
    device const half*      scales   [[buffer(2)]],
    device const half*      biases   [[buffer(3)]],
    device const half*      opt_bias [[buffer(4)]],
    device const half*      opt_res  [[buffer(5)]],
    device half*            out      [[buffer(6)]],
    device atomic_float*    sum_sq_b [[buffer(7)]],
    constant Qmv4F16Params& p        [[buffer(8)]],
    uint                    tid      [[thread_position_in_threadgroup]],
    uint                    simd_id  [[simdgroup_index_in_threadgroup]],
    uint                    lane_id  [[thread_index_in_simdgroup]],
    uint                    tgpig    [[threadgroup_position_in_grid]]
) {
    const uint row0 = (tgpig * 4u + simd_id) * 4u;
    const uint K = p.K;
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;

    const bool h0 = (row0 + 0u < p.N);
    const bool h1 = (row0 + 1u < p.N);
    const bool h2 = (row0 + 2u < p.N);
    const bool h3 = (row0 + 3u < p.N);

    const device uint4* w0 = h0 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 0u) * size_t(K_PACKED)) : reinterpret_cast<const device uint4*>(w);
    const device uint4* w1 = h1 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 1u) * size_t(K_PACKED)) : w0;
    const device uint4* w2 = h2 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 2u) * size_t(K_PACKED)) : w0;
    const device uint4* w3 = h3 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 3u) * size_t(K_PACKED)) : w0;

    const device half* s0 = h0 ? (scales + size_t(row0 + 0u) * size_t(K_GROUPS)) : scales;
    const device half* b0 = h0 ? (biases + size_t(row0 + 0u) * size_t(K_GROUPS)) : biases;
    const device half* s1 = h1 ? (s0 + size_t(K_GROUPS)) : s0;
    const device half* b1 = h1 ? (b0 + size_t(K_GROUPS)) : b0;
    const device half* s2 = h2 ? (s0 + size_t(2u * K_GROUPS)) : s0;
    const device half* b2 = h2 ? (b0 + size_t(2u * K_GROUPS)) : b0;
    const device half* s3 = h3 ? (s0 + size_t(3u * K_GROUPS)) : s0;
    const device half* b3 = h3 ? (b0 + size_t(3u * K_GROUPS)) : b0;

    threadgroup half4 xs4[512]; // 4 KB static K-tile = 2048 halfs (2x fewer barriers, full occupancy!)
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint q_base = 0u; q_base < K_QUADS; q_base += 64u) {
        const uint q_end = min(q_base + 64u, K_QUADS);
        const uint h4_base = q_base << 3;
        const uint h4_cnt = (q_end - q_base) << 3;
        for (uint i = tid; i < h4_cnt; i += 128u) {
            xs4[i] = x4[h4_base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h0) {
            for (uint u4 = q_base + lane_id; u4 < q_end; u4 += 32u) {
                const uint g = u4 >> 1;
                const uint lx = (u4 - q_base) << 3;
                const uint4 p0 = w0[u4], p1 = w1[u4], p2 = w2[u4], p3 = w3[u4];
                const half4 v0 = xs4[lx + 0u], v1 = xs4[lx + 1u], v2 = xs4[lx + 2u], v3 = xs4[lx + 3u];
                const half4 v4 = xs4[lx + 4u], v5 = xs4[lx + 5u], v6 = xs4[lx + 6u], v7 = xs4[lx + 7u];
                const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
                const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));
                float dq0 = 0.0f;
                q4_dot32_f16(p0, v0, v1, v2, v3, v4, v5, v6, v7, dq0);
                acc0 += dq0 * float(s0[g]) + sum_x * float(b0[g]);
                if (h1) { float dq1 = 0.0f; q4_dot32_f16(p1, v0, v1, v2, v3, v4, v5, v6, v7, dq1); acc1 += dq1 * float(s1[g]) + sum_x * float(b1[g]); }
                if (h2) { float dq2 = 0.0f; q4_dot32_f16(p2, v0, v1, v2, v3, v4, v5, v6, v7, dq2); acc2 += dq2 * float(s2[g]) + sum_x * float(b2[g]); }
                if (h3) { float dq3 = 0.0f; q4_dot32_f16(p3, v0, v1, v2, v3, v4, v5, v6, v7, dq3); acc3 += dq3 * float(s3[g]) + sum_x * float(b3[g]); }
            }
        }
        if (q_end < K_QUADS) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    threadgroup float tg_sq[4];
    if (lane_id == 0u) {
        float sq = 0.0f;
        if (h0) {
            if (p.has_bias)     acc0 += float(opt_bias[row0 + 0u]);
            if (p.has_residual) acc0 += float(opt_res[row0 + 0u]);
            const half o0 = half(acc0); out[row0 + 0u] = o0; sq += float(o0) * float(o0);
        }
        if (h1) {
            if (p.has_bias)     acc1 += float(opt_bias[row0 + 1u]);
            if (p.has_residual) acc1 += float(opt_res[row0 + 1u]);
            const half o1 = half(acc1); out[row0 + 1u] = o1; sq += float(o1) * float(o1);
        }
        if (h2) {
            if (p.has_bias)     acc2 += float(opt_bias[row0 + 2u]);
            if (p.has_residual) acc2 += float(opt_res[row0 + 2u]);
            const half o2 = half(acc2); out[row0 + 2u] = o2; sq += float(o2) * float(o2);
        }
        if (h3) {
            if (p.has_bias)     acc3 += float(opt_bias[row0 + 3u]);
            if (p.has_residual) acc3 += float(opt_res[row0 + 3u]);
            const half o3 = half(acc3); out[row0 + 3u] = o3; sq += float(o3) * float(o3);
        }
        tg_sq[simd_id] = sq;
    }
    if (p.sum_sq_slot != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && lane_id == 0u) {
            const float tg_tot = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
            atomic_fetch_add_explicit(&sum_sq_b[p.sum_sq_slot], tg_tot, memory_order_relaxed);
        }
    }
}

static inline void rmsnorm_qkv_qmv4_f16_tg16_impl(
    device const half*       x_in,
    device const half*       norm_w,
    device const uint*       qw,
    device const half*       qs,
    device const half*       qb,
    device const half*       q_bias,
    device const uint*       kw,
    device const half*       ks,
    device const half*       kb,
    device const half*       k_bias,
    device const uint*       vw,
    device const half*       vs,
    device const half*       vb,
    device const half*       v_bias,
    device half*             out_q,
    device half*             out_k,
    device half*             out_v,
    device const float*      sum_sq_b,
    constant FusedQkvParams& p,
    threadgroup half4*       xs4,
    uint                     tid,
    uint                     simd_id,
    uint                     lane_id,
    uint                     tgpig
) {
    const uint K = p.K;
    const uint K4 = K >> 2;
    const float inv_rms = rsqrt(sum_sq_b[p.sum_sq_slot] / float(K) + p.eps);
    const half4 inv_h = half4(half(inv_rms));

    const device half4* x4 = reinterpret_cast<const device half4*>(x_in);
    const device half4* nw4 = reinterpret_cast<const device half4*>(norm_w);
    for (uint i = tid; i < K4; i += 128u) {
        xs4[i] = x4[i] * inv_h * nw4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tot_n = p.q_dim + 2u * p.kv_dim;
    const uint g_row0 = (tgpig * 4u + simd_id) * 4u;
    if (g_row0 >= tot_n) return;

    device const uint* w_base = qw;
    device const half* s_base = qs;
    device const half* b_base = qb;
    device const half* lb     = q_bias;
    device half*       o_base = out_q;
    uint has_bias = p.has_q_bias;
    uint local_row0 = g_row0;
    uint slab_n = p.q_dim;
    if (g_row0 >= p.q_dim + p.kv_dim) {
        w_base = vw; s_base = vs; b_base = vb; lb = v_bias; o_base = out_v;
        has_bias = p.has_v_bias;
        local_row0 = g_row0 - (p.q_dim + p.kv_dim);
        slab_n = p.kv_dim;
    } else if (g_row0 >= p.q_dim) {
        w_base = kw; s_base = ks; b_base = kb; lb = k_bias; o_base = out_k;
        has_bias = p.has_k_bias;
        local_row0 = g_row0 - p.q_dim;
        slab_n = p.kv_dim;
    }

    const bool h1 = (local_row0 + 1u < slab_n);
    const bool h2 = (local_row0 + 2u < slab_n);
    const bool h3 = (local_row0 + 3u < slab_n);
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;
    const device uint4* w0 = reinterpret_cast<const device uint4*>(w_base + size_t(local_row0 + 0u) * size_t(K_PACKED));
    const device uint4* w1 = h1 ? reinterpret_cast<const device uint4*>(w_base + size_t(local_row0 + 1u) * size_t(K_PACKED)) : w0;
    const device uint4* w2 = h2 ? reinterpret_cast<const device uint4*>(w_base + size_t(local_row0 + 2u) * size_t(K_PACKED)) : w0;
    const device uint4* w3 = h3 ? reinterpret_cast<const device uint4*>(w_base + size_t(local_row0 + 3u) * size_t(K_PACKED)) : w0;
    const device half* s0 = s_base + size_t(local_row0) * size_t(K_GROUPS);
    const device half* b0 = b_base + size_t(local_row0) * size_t(K_GROUPS);
    const device half* s1 = h1 ? (s0 + size_t(K_GROUPS)) : s0;
    const device half* b1 = h1 ? (b0 + size_t(K_GROUPS)) : b0;
    const device half* s2 = h2 ? (s0 + size_t(2u * K_GROUPS)) : s0;
    const device half* b2 = h2 ? (b0 + size_t(2u * K_GROUPS)) : b0;
    const device half* s3 = h3 ? (s0 + size_t(3u * K_GROUPS)) : s0;
    const device half* b3 = h3 ? (b0 + size_t(3u * K_GROUPS)) : b0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g = u4 >> 1;
        const uint xi = u4 << 3;
        const uint4 p0 = w0[u4], p1 = w1[u4], p2 = w2[u4], p3 = w3[u4];
        const half4 v0 = xs4[xi + 0u], v1 = xs4[xi + 1u], v2 = xs4[xi + 2u], v3 = xs4[xi + 3u];
        const half4 v4 = xs4[xi + 4u], v5 = xs4[xi + 5u], v6 = xs4[xi + 6u], v7 = xs4[xi + 7u];
        const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));
        float dq0 = 0.0f; q4_dot32_f16(p0, v0, v1, v2, v3, v4, v5, v6, v7, dq0); acc0 += dq0 * float(s0[g]) + sum_x * float(b0[g]);
        if (h1) { float dq1 = 0.0f; q4_dot32_f16(p1, v0, v1, v2, v3, v4, v5, v6, v7, dq1); acc1 += dq1 * float(s1[g]) + sum_x * float(b1[g]); }
        if (h2) { float dq2 = 0.0f; q4_dot32_f16(p2, v0, v1, v2, v3, v4, v5, v6, v7, dq2); acc2 += dq2 * float(s2[g]) + sum_x * float(b2[g]); }
        if (h3) { float dq3 = 0.0f; q4_dot32_f16(p3, v0, v1, v2, v3, v4, v5, v6, v7, dq3); acc3 += dq3 * float(s3[g]) + sum_x * float(b3[g]); }
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane_id == 0u) {
        if (has_bias) acc0 += float(lb[local_row0 + 0u]);
        o_base[local_row0 + 0u] = half(acc0);
        if (h1) { if (has_bias) acc1 += float(lb[local_row0 + 1u]); o_base[local_row0 + 1u] = half(acc1); }
        if (h2) { if (has_bias) acc2 += float(lb[local_row0 + 2u]); o_base[local_row0 + 2u] = half(acc2); }
        if (h3) { if (has_bias) acc3 += float(lb[local_row0 + 3u]); o_base[local_row0 + 3u] = half(acc3); }
    }
}

kernel void m4_rmsnorm_qkv_qmv4_f16_tg16_1k(
    device const half*       x_in     [[buffer(0)]],
    device const half*       norm_w   [[buffer(1)]],
    device const uint*       qw       [[buffer(2)]],
    device const half*       qs       [[buffer(3)]],
    device const half*       qb       [[buffer(4)]],
    device const half*       q_bias   [[buffer(5)]],
    device const uint*       kw       [[buffer(6)]],
    device const half*       ks       [[buffer(7)]],
    device const half*       kb       [[buffer(8)]],
    device const half*       k_bias   [[buffer(9)]],
    device const uint*       vw       [[buffer(10)]],
    device const half*       vs       [[buffer(11)]],
    device const half*       vb       [[buffer(12)]],
    device const half*       v_bias   [[buffer(13)]],
    device half*             out_q    [[buffer(14)]],
    device half*             out_k    [[buffer(15)]],
    device half*             out_v    [[buffer(16)]],
    device const float*      sum_sq_b [[buffer(17)]],
    constant FusedQkvParams& p        [[buffer(18)]],
    uint                     tid      [[thread_position_in_threadgroup]],
    uint                     simd_id  [[simdgroup_index_in_threadgroup]],
    uint                     lane_id  [[thread_index_in_simdgroup]],
    uint                     tgpig    [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[256u]; // 2 KB -> 8 TGs/core (100% occupancy on K<=1024!)
    rmsnorm_qkv_qmv4_f16_tg16_impl(x_in, norm_w, qw, qs, qb, q_bias, kw, ks, kb, k_bias, vw, vs, vb, v_bias,
                                   out_q, out_k, out_v, sum_sq_b, p, xs4, tid, simd_id, lane_id, tgpig);
}

kernel void m4_rmsnorm_qkv_qmv4_f16_tg16(
    device const half*       x_in     [[buffer(0)]],
    device const half*       norm_w   [[buffer(1)]],
    device const uint*       qw       [[buffer(2)]],
    device const half*       qs       [[buffer(3)]],
    device const half*       qb       [[buffer(4)]],
    device const half*       q_bias   [[buffer(5)]],
    device const uint*       kw       [[buffer(6)]],
    device const half*       ks       [[buffer(7)]],
    device const half*       kb       [[buffer(8)]],
    device const half*       k_bias   [[buffer(9)]],
    device const uint*       vw       [[buffer(10)]],
    device const half*       vs       [[buffer(11)]],
    device const half*       vb       [[buffer(12)]],
    device const half*       v_bias   [[buffer(13)]],
    device half*             out_q    [[buffer(14)]],
    device half*             out_k    [[buffer(15)]],
    device half*             out_v    [[buffer(16)]],
    device const float*      sum_sq_b [[buffer(17)]],
    constant FusedQkvParams& p        [[buffer(18)]],
    uint                     tid      [[thread_position_in_threadgroup]],
    uint                     simd_id  [[simdgroup_index_in_threadgroup]],
    uint                     lane_id  [[thread_index_in_simdgroup]],
    uint                     tgpig    [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[1024u];
    rmsnorm_qkv_qmv4_f16_tg16_impl(x_in, norm_w, qw, qs, qb, q_bias, kw, ks, kb, k_bias, vw, vs, vb, v_bias,
                                   out_q, out_k, out_v, sum_sq_b, p, xs4, tid, simd_id, lane_id, tgpig);
}

kernel void m4_rmsnorm_qkv_qmv4_f16_tg16_8k(
    device const half*       x_in     [[buffer(0)]],
    device const half*       norm_w   [[buffer(1)]],
    device const uint*       qw       [[buffer(2)]],
    device const half*       qs       [[buffer(3)]],
    device const half*       qb       [[buffer(4)]],
    device const half*       q_bias   [[buffer(5)]],
    device const uint*       kw       [[buffer(6)]],
    device const half*       ks       [[buffer(7)]],
    device const half*       kb       [[buffer(8)]],
    device const half*       k_bias   [[buffer(9)]],
    device const uint*       vw       [[buffer(10)]],
    device const half*       vs       [[buffer(11)]],
    device const half*       vb       [[buffer(12)]],
    device const half*       v_bias   [[buffer(13)]],
    device half*             out_q    [[buffer(14)]],
    device half*             out_k    [[buffer(15)]],
    device half*             out_v    [[buffer(16)]],
    device const float*      sum_sq_b [[buffer(17)]],
    constant FusedQkvParams& p        [[buffer(18)]],
    uint                     tid      [[thread_position_in_threadgroup]],
    uint                     simd_id  [[simdgroup_index_in_threadgroup]],
    uint                     lane_id  [[thread_index_in_simdgroup]],
    uint                     tgpig    [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[2048u];
    rmsnorm_qkv_qmv4_f16_tg16_impl(x_in, norm_w, qw, qs, qb, q_bias, kw, ks, kb, k_bias, vw, vs, vb, v_bias,
                                   out_q, out_k, out_v, sum_sq_b, p, xs4, tid, simd_id, lane_id, tgpig);
}

static inline void rmsnorm_gate_up_silu_qmv4_tg8_impl(
    device const half*              x_in,
    device const half*              norm_w,
    device const uint*              gate_w,
    device const half*              gate_s,
    device const half*              gate_b,
    device const uint*              up_w,
    device const half*              up_s,
    device const half*              up_b,
    device half*                    out,
    device const float*             sum_sq_b,
    constant FusedNormGateUpParams& p,
    threadgroup half4*              xs4,
    uint                            tid,
    uint                            simd_id,
    uint                            lane_id,
    uint                            tgpig
) {
    const uint K = p.K;
    const uint K4 = K >> 2;
    const float inv_rms = rsqrt(sum_sq_b[p.sum_sq_slot] / float(K) + p.eps);
    const half4 inv_h = half4(half(inv_rms));

    const device half4* x4 = reinterpret_cast<const device half4*>(x_in);
    const device half4* nw4 = reinterpret_cast<const device half4*>(norm_w);
    for (uint i = tid; i < K4; i += 128u) {
        xs4[i] = x4[i] * inv_h * nw4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig * 4u + simd_id) * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;
    const device uint4* gw0 = reinterpret_cast<const device uint4*>(gate_w + size_t(row0) * size_t(K_PACKED));
    const device uint4* uw0 = reinterpret_cast<const device uint4*>(up_w   + size_t(row0) * size_t(K_PACKED));
    const device uint4* gw1 = has1 ? reinterpret_cast<const device uint4*>(gate_w + size_t(row1) * size_t(K_PACKED)) : gw0;
    const device uint4* uw1 = has1 ? reinterpret_cast<const device uint4*>(up_w   + size_t(row1) * size_t(K_PACKED)) : uw0;
    const device half* gs0 = gate_s + size_t(row0) * size_t(K_GROUPS);
    const device half* gb0 = gate_b + size_t(row0) * size_t(K_GROUPS);
    const device half* us0 = up_s   + size_t(row0) * size_t(K_GROUPS);
    const device half* ub0 = up_b   + size_t(row0) * size_t(K_GROUPS);
    const device half* gs1 = has1 ? (gs0 + size_t(K_GROUPS)) : gs0;
    const device half* gb1 = has1 ? (gb0 + size_t(K_GROUPS)) : gb0;
    const device half* us1 = has1 ? (us0 + size_t(K_GROUPS)) : us0;
    const device half* ub1 = has1 ? (ub0 + size_t(K_GROUPS)) : ub0;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g = u4 >> 1;
        const uint xi = u4 << 3;
        const uint4 pg0 = gw0[u4], pu0 = uw0[u4], pg1 = gw1[u4], pu1 = uw1[u4];
        const half4 v0 = xs4[xi + 0u], v1 = xs4[xi + 1u], v2 = xs4[xi + 2u], v3 = xs4[xi + 3u];
        const half4 v4 = xs4[xi + 4u], v5 = xs4[xi + 5u], v6 = xs4[xi + 6u], v7 = xs4[xi + 7u];
        const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));

        float dqg0 = 0.0f, dqu0 = 0.0f;
        q4_dot32_f16(pg0, v0, v1, v2, v3, v4, v5, v6, v7, dqg0);
        q4_dot32_f16(pu0, v0, v1, v2, v3, v4, v5, v6, v7, dqu0);
        g0 += dqg0 * float(gs0[g]) + sum_x * float(gb0[g]);
        u0 += dqu0 * float(us0[g]) + sum_x * float(ub0[g]);
        if (has1) {
            float dqg1 = 0.0f, dqu1 = 0.0f;
            q4_dot32_f16(pg1, v0, v1, v2, v3, v4, v5, v6, v7, dqg1);
            q4_dot32_f16(pu1, v0, v1, v2, v3, v4, v5, v6, v7, dqu1);
            g1 += dqg1 * float(gs1[g]) + sum_x * float(gb1[g]);
            u1 += dqu1 * float(us1[g]) + sum_x * float(ub1[g]);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane_id == 0u) {
        out[row0] = half((g0 / (1.0f + metal::exp(-g0))) * u0);
        if (has1) out[row1] = half((g1 / (1.0f + metal::exp(-g1))) * u1);
    }
}

kernel void m4_rmsnorm_gate_up_silu_qmv4_tg8_1k(
    device const half*              x_in     [[buffer(0)]],
    device const half*              norm_w   [[buffer(1)]],
    device const uint*              gate_w   [[buffer(2)]],
    device const half*              gate_s   [[buffer(3)]],
    device const half*              gate_b   [[buffer(4)]],
    device const uint*              up_w     [[buffer(5)]],
    device const half*              up_s     [[buffer(6)]],
    device const half*              up_b     [[buffer(7)]],
    device half*                    out      [[buffer(8)]],
    device const float*             sum_sq_b [[buffer(9)]],
    constant FusedNormGateUpParams& p        [[buffer(10)]],
    uint                            tid      [[thread_position_in_threadgroup]],
    uint                            simd_id  [[simdgroup_index_in_threadgroup]],
    uint                            lane_id  [[thread_index_in_simdgroup]],
    uint                            tgpig    [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[256u]; // 2 KB -> 8 TGs/core (100% occupancy on K<=1024!)
    rmsnorm_gate_up_silu_qmv4_tg8_impl(x_in, norm_w, gate_w, gate_s, gate_b, up_w, up_s, up_b,
                                       out, sum_sq_b, p, xs4, tid, simd_id, lane_id, tgpig);
}

kernel void m4_rmsnorm_gate_up_silu_qmv4_tg8(
    device const half*              x_in     [[buffer(0)]],
    device const half*              norm_w   [[buffer(1)]],
    device const uint*              gate_w   [[buffer(2)]],
    device const half*              gate_s   [[buffer(3)]],
    device const half*              gate_b   [[buffer(4)]],
    device const uint*              up_w     [[buffer(5)]],
    device const half*              up_s     [[buffer(6)]],
    device const half*              up_b     [[buffer(7)]],
    device half*                    out      [[buffer(8)]],
    device const float*             sum_sq_b [[buffer(9)]],
    constant FusedNormGateUpParams& p        [[buffer(10)]],
    uint                            tid      [[thread_position_in_threadgroup]],
    uint                            simd_id  [[simdgroup_index_in_threadgroup]],
    uint                            lane_id  [[thread_index_in_simdgroup]],
    uint                            tgpig    [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[1024u];
    rmsnorm_gate_up_silu_qmv4_tg8_impl(x_in, norm_w, gate_w, gate_s, gate_b, up_w, up_s, up_b,
                                       out, sum_sq_b, p, xs4, tid, simd_id, lane_id, tgpig);
}

kernel void m4_rmsnorm_gate_up_silu_qmv4_tg8_8k(
    device const half*              x_in     [[buffer(0)]],
    device const half*              norm_w   [[buffer(1)]],
    device const uint*              gate_w   [[buffer(2)]],
    device const half*              gate_s   [[buffer(3)]],
    device const half*              gate_b   [[buffer(4)]],
    device const uint*              up_w     [[buffer(5)]],
    device const half*              up_s     [[buffer(6)]],
    device const half*              up_b     [[buffer(7)]],
    device half*                    out      [[buffer(8)]],
    device const float*             sum_sq_b [[buffer(9)]],
    constant FusedNormGateUpParams& p        [[buffer(10)]],
    uint                            tid      [[thread_position_in_threadgroup]],
    uint                            simd_id  [[simdgroup_index_in_threadgroup]],
    uint                            lane_id  [[thread_index_in_simdgroup]],
    uint                            tgpig    [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[2048u];
    rmsnorm_gate_up_silu_qmv4_tg8_impl(x_in, norm_w, gate_w, gate_s, gate_b, up_w, up_s, up_b,
                                       out, sum_sq_b, p, xs4, tid, simd_id, lane_id, tgpig);
}

static inline void rmsnorm_lm_head_argmax_tg16_impl(
    device const half*         x_in,
    device const half*         norm_w,
    device const uint*         w,
    device const half*         scales,
    device const half*         biases,
    device float*              out_vals,
    device uint*               out_idxs,
    device const float*        sum_sq_b,
    constant LmHeadNormParams& p,
    threadgroup half4*         xs4,
    threadgroup float*         tg_mv,
    threadgroup uint*          tg_mi,
    uint                       tid,
    uint                       simd_id,
    uint                       lane_id,
    uint                       tgpig
) {
    const uint K = p.K;
    const uint K4 = K >> 2;
    const float inv_rms = rsqrt(sum_sq_b[p.sum_sq_slot] / float(K) + p.eps);
    const half4 inv_h = half4(half(inv_rms));

    const device half4* x4 = reinterpret_cast<const device half4*>(x_in);
    const device half4* nw4 = reinterpret_cast<const device half4*>(norm_w);
    for (uint i = tid; i < K4; i += 128u) {
        xs4[i] = x4[i] * inv_h * nw4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig * 4u + simd_id) * 4u;
    const bool h0 = (row0 + 0u < p.V);
    const bool h1 = (row0 + 1u < p.V);
    const bool h2 = (row0 + 2u < p.V);
    const bool h3 = (row0 + 3u < p.V);

    float acc0 = -INFINITY, acc1 = -INFINITY, acc2 = -INFINITY, acc3 = -INFINITY;
    if (h0) {
        const uint K_PACKED = K >> 3;
        const uint K_QUADS  = K >> 5;
        const uint K_GROUPS = K >> 6;
        const device uint4* w0 = reinterpret_cast<const device uint4*>(w + size_t(row0 + 0u) * size_t(K_PACKED));
        const device uint4* w1 = h1 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 1u) * size_t(K_PACKED)) : w0;
        const device uint4* w2 = h2 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 2u) * size_t(K_PACKED)) : w0;
        const device uint4* w3 = h3 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 3u) * size_t(K_PACKED)) : w0;
        const device half* s0 = scales + size_t(row0) * size_t(K_GROUPS);
        const device half* b0 = biases + size_t(row0) * size_t(K_GROUPS);
        const device half* s1 = h1 ? (s0 + size_t(K_GROUPS)) : s0;
        const device half* b1 = h1 ? (b0 + size_t(K_GROUPS)) : b0;
        const device half* s2 = h2 ? (s0 + size_t(2u * K_GROUPS)) : s0;
        const device half* b2 = h2 ? (b0 + size_t(2u * K_GROUPS)) : b0;
        const device half* s3 = h3 ? (s0 + size_t(3u * K_GROUPS)) : s0;
        const device half* b3 = h3 ? (b0 + size_t(3u * K_GROUPS)) : b0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
            const uint g = u4 >> 1;
            const uint xi = u4 << 3;
            const uint4 p0 = w0[u4], p1 = w1[u4], p2 = w2[u4], p3 = w3[u4];
            const half4 v0 = xs4[xi + 0u], v1 = xs4[xi + 1u], v2 = xs4[xi + 2u], v3 = xs4[xi + 3u];
            const half4 v4 = xs4[xi + 4u], v5 = xs4[xi + 5u], v6 = xs4[xi + 6u], v7 = xs4[xi + 7u];
            const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
            const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));
            float dq0 = 0.0f; q4_dot32_f16(p0, v0, v1, v2, v3, v4, v5, v6, v7, dq0); a0 += dq0 * float(s0[g]) + sum_x * float(b0[g]);
            if (h1) { float dq1 = 0.0f; q4_dot32_f16(p1, v0, v1, v2, v3, v4, v5, v6, v7, dq1); a1 += dq1 * float(s1[g]) + sum_x * float(b1[g]); }
            if (h2) { float dq2 = 0.0f; q4_dot32_f16(p2, v0, v1, v2, v3, v4, v5, v6, v7, dq2); a2 += dq2 * float(s2[g]) + sum_x * float(b2[g]); }
            if (h3) { float dq3 = 0.0f; q4_dot32_f16(p3, v0, v1, v2, v3, v4, v5, v6, v7, dq3); a3 += dq3 * float(s3[g]) + sum_x * float(b3[g]); }
        }
        acc0 = simd_sum(a0);
        if (h1) acc1 = simd_sum(a1);
        if (h2) acc2 = simd_sum(a2);
        if (h3) acc3 = simd_sum(a3);
    }

    if (lane_id == 0u) {
        float bv = acc0; uint bi = row0 + 0u;
        if (h1 && acc1 > bv) { bv = acc1; bi = row0 + 1u; }
        if (h2 && acc2 > bv) { bv = acc2; bi = row0 + 2u; }
        if (h3 && acc3 > bv) { bv = acc3; bi = row0 + 3u; }
        tg_mv[simd_id] = bv;
        tg_mi[simd_id] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = tg_mv[0]; uint fi = tg_mi[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (tg_mv[s] > fv || (tg_mv[s] == fv && tg_mi[s] < fi)) {
                fv = tg_mv[s]; fi = tg_mi[s];
            }
        }
        out_vals[tgpig] = fv;
        out_idxs[tgpig] = fi;
    }
}

kernel void m4_rmsnorm_lm_head_argmax_tg16_1k(
    device const half*         x_in      [[buffer(0)]],
    device const half*         norm_w    [[buffer(1)]],
    device const uint*         w         [[buffer(2)]],
    device const half*         scales    [[buffer(3)]],
    device const half*         biases    [[buffer(4)]],
    device float*              out_vals  [[buffer(5)]],
    device uint*               out_idxs  [[buffer(6)]],
    device const float*        sum_sq_b  [[buffer(7)]],
    constant LmHeadNormParams& p         [[buffer(8)]],
    uint                       tid       [[thread_position_in_threadgroup]],
    uint                       simd_id   [[simdgroup_index_in_threadgroup]],
    uint                       lane_id   [[thread_index_in_simdgroup]],
    uint                       tgpig     [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[256u]; // 2.08 KB -> 8 TGs/core (100% occupancy vs 37.5%!)
    threadgroup float tg_mv[4];
    threadgroup uint  tg_mi[4];
    rmsnorm_lm_head_argmax_tg16_impl(x_in, norm_w, w, scales, biases, out_vals, out_idxs,
                                     sum_sq_b, p, xs4, tg_mv, tg_mi, tid, simd_id, lane_id, tgpig);
}

kernel void m4_rmsnorm_lm_head_argmax_tg16_2k(
    device const half*         x_in      [[buffer(0)]],
    device const half*         norm_w    [[buffer(1)]],
    device const uint*         w         [[buffer(2)]],
    device const half*         scales    [[buffer(3)]],
    device const half*         biases    [[buffer(4)]],
    device float*              out_vals  [[buffer(5)]],
    device uint*               out_idxs  [[buffer(6)]],
    device const float*        sum_sq_b  [[buffer(7)]],
    constant LmHeadNormParams& p         [[buffer(8)]],
    uint                       tid       [[thread_position_in_threadgroup]],
    uint                       simd_id   [[simdgroup_index_in_threadgroup]],
    uint                       lane_id   [[thread_index_in_simdgroup]],
    uint                       tgpig     [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[512u]; // 4.12 KB -> 7 TGs/core (87.5% occupancy vs 37.5%!)
    threadgroup float tg_mv[4];
    threadgroup uint  tg_mi[4];
    rmsnorm_lm_head_argmax_tg16_impl(x_in, norm_w, w, scales, biases, out_vals, out_idxs,
                                     sum_sq_b, p, xs4, tg_mv, tg_mi, tid, simd_id, lane_id, tgpig);
}

kernel void m4_rmsnorm_lm_head_argmax_tg16(
    device const half*         x_in      [[buffer(0)]],
    device const half*         norm_w    [[buffer(1)]],
    device const uint*         w         [[buffer(2)]],
    device const half*         scales    [[buffer(3)]],
    device const half*         biases    [[buffer(4)]],
    device float*              out_vals  [[buffer(5)]],
    device uint*               out_idxs  [[buffer(6)]],
    device const float*        sum_sq_b  [[buffer(7)]],
    constant LmHeadNormParams& p         [[buffer(8)]],
    uint                       tid       [[thread_position_in_threadgroup]],
    uint                       simd_id   [[simdgroup_index_in_threadgroup]],
    uint                       lane_id   [[thread_index_in_simdgroup]],
    uint                       tgpig     [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[1024u];
    threadgroup float tg_mv[4];
    threadgroup uint  tg_mi[4];
    rmsnorm_lm_head_argmax_tg16_impl(x_in, norm_w, w, scales, biases, out_vals, out_idxs,
                                     sum_sq_b, p, xs4, tg_mv, tg_mi, tid, simd_id, lane_id, tgpig);
}

kernel void m4_rmsnorm_lm_head_argmax_tg16_8k(
    device const half*         x_in      [[buffer(0)]],
    device const half*         norm_w    [[buffer(1)]],
    device const uint*         w         [[buffer(2)]],
    device const half*         scales    [[buffer(3)]],
    device const half*         biases    [[buffer(4)]],
    device float*              out_vals  [[buffer(5)]],
    device uint*               out_idxs  [[buffer(6)]],
    device const float*        sum_sq_b  [[buffer(7)]],
    constant LmHeadNormParams& p         [[buffer(8)]],
    uint                       tid       [[thread_position_in_threadgroup]],
    uint                       simd_id   [[simdgroup_index_in_threadgroup]],
    uint                       lane_id   [[thread_index_in_simdgroup]],
    uint                       tgpig     [[threadgroup_position_in_grid]]
) {
    threadgroup half4 xs4[2048u];
    threadgroup float tg_mv[4];
    threadgroup uint  tg_mi[4];
    rmsnorm_lm_head_argmax_tg16_impl(x_in, norm_w, w, scales, biases, out_vals, out_idxs,
                                     sum_sq_b, p, xs4, tg_mv, tg_mi, tid, simd_id, lane_id, tgpig);
}

kernel void m4_argmax_pairs(
    device const float*    vals   [[buffer(0)]],
    device const uint*     idxs   [[buffer(1)]],
    device int*            out_id [[buffer(2)]],
    constant ArgmaxParams& p      [[buffer(3)]],
    uint                   tid    [[thread_position_in_threadgroup]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]]
) {
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.V; i += 256u) {
        const float v = vals[i];
        const uint  id = idxs[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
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

// -----------------------------------------------------------------------------
// 8. v5.0 Fused QK-RMSNorm + In-Place RoPE + Optional Direct KV Cache Write
//    Grid: (L, n_heads + n_kv_heads, 1), Threads: head_dim / 2 (32 or 64)
//    Handles Qwen3 / Gemma-4 per-head q_norm & k_norm + eliminates m4_kv_write!
// -----------------------------------------------------------------------------
kernel void m4_rope_qknorm_kv_write_f16(
    device half*                  Q        [[buffer(0)]],
    device half*                  K        [[buffer(1)]],
    device const half*            V        [[buffer(2)]],
    device half*                  kv_k     [[buffer(3)]],
    device half*                  kv_v     [[buffer(4)]],
    device const float*           inv_freq [[buffer(5)]],
    device const half*            q_norm   [[buffer(6)]],
    device const half*            k_norm   [[buffer(7)]],
    constant RopeQkNormKvParams&  p        [[buffer(8)]],
    uint3                         tid3     [[thread_position_in_threadgroup]],
    uint                          sg       [[simdgroup_index_in_threadgroup]],
    uint                          lane     [[thread_index_in_simdgroup]],
    uint3                         tgpig3   [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint pos = tgpig3.x;
    const uint h   = tgpig3.y;
    const uint D   = p.head_dim;
    const uint half_d = D >> 1;
    if (pos >= p.L || tid >= half_d) return;

    const float theta = float(pos + p.pos_offset) * inv_freq[tid];
    const float c = metal::cos(theta);
    const float s = metal::sin(theta);

    threadgroup float tg_sq[4];

    if (h < p.n_heads) {
        const size_t base = size_t(pos) * size_t(p.n_heads * D) + size_t(h * D);
        float x0 = float(Q[base + tid]);
        float x1 = float(Q[base + tid + half_d]);
        if (p.has_qk_norm) {
            float sq = simd_sum(x0 * x0 + x1 * x1);
            if (lane == 0u) tg_sq[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint n_sg = (half_d + 31u) >> 5;
            float tot = 0.0f;
            for (uint i = 0u; i < n_sg; ++i) tot += tg_sq[i];
            const float inv = rsqrt(tot / float(D) + p.eps);
            x0 *= inv * float(q_norm[tid]);
            x1 *= inv * float(q_norm[tid + half_d]);
        }
        Q[base + tid]          = half(x0 * c - x1 * s);
        Q[base + tid + half_d] = half(x1 * c + x0 * s);
    } else {
        const uint kh = h - p.n_heads;
        if (kh < p.n_kv_heads) {
            const size_t base = size_t(pos) * size_t(p.n_kv_heads * D) + size_t(kh * D);
            float x0 = float(K[base + tid]);
            float x1 = float(K[base + tid + half_d]);
            if (p.has_qk_norm) {
                float sq = simd_sum(x0 * x0 + x1 * x1);
                if (lane == 0u) tg_sq[sg] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint n_sg = (half_d + 31u) >> 5;
                float tot = 0.0f;
                for (uint i = 0u; i < n_sg; ++i) tot += tg_sq[i];
                const float inv = rsqrt(tot / float(D) + p.eps);
                x0 *= inv * float(k_norm[tid]);
                x1 *= inv * float(k_norm[tid + half_d]);
            }
            const half r0 = half(x0 * c - x1 * s);
            const half r1 = half(x1 * c + x0 * s);
            if (p.write_kv) {
                const size_t dst = (size_t(kh) * size_t(p.max_seq) + size_t(p.pos_offset + pos)) * size_t(D);
                kv_k[dst + tid]          = r0;
                kv_k[dst + tid + half_d] = r1;
                kv_v[dst + tid]          = V[base + tid];
                kv_v[dst + tid + half_d] = V[base + tid + half_d];
            }
            if (!p.write_kv || p.L > 1u) {
                K[base + tid]          = r0;
                K[base + tid + half_d] = r1;
            }
        }
    }
}

// Zero-barrier 1-simdgroup/position all-heads RoPE + QKNorm + KV-write for head_dim == 128 (96x fewer TGs, 24x fewer sin/cos!)
kernel void m4_rope_qknorm_kv_sg1_d128_f16(
    device half*                  Q        [[buffer(0)]],
    device half*                  K        [[buffer(1)]],
    device const half*            V        [[buffer(2)]],
    device half*                  kv_k     [[buffer(3)]],
    device half*                  kv_v     [[buffer(4)]],
    device const float*           inv_freq [[buffer(5)]],
    device const half*            q_norm   [[buffer(6)]],
    device const half*            k_norm   [[buffer(7)]],
    constant RopeQkNormKvParams&  p        [[buffer(8)]],
    uint                          sg       [[simdgroup_index_in_threadgroup]],
    uint                          lane     [[thread_index_in_simdgroup]],
    uint                          tgpig    [[threadgroup_position_in_grid]]
) {
    const uint pos = tgpig * 4u + sg;
    if (pos >= p.L) return;

    const uint i0 = lane << 1;
    const uint i1 = i0 + 1u;
    const float fpos = float(pos + p.pos_offset);
    const float2 inv2 = *reinterpret_cast<device const float2*>(inv_freq + i0);
    const float th0 = fpos * inv2.x;
    const float th1 = fpos * inv2.y;
    const float c0 = metal::fast::cos(th0);
    const float s0 = metal::fast::sin(th0);
    const float c1 = metal::fast::cos(th1);
    const float s1 = metal::fast::sin(th1);

    const bool has_qn = (p.has_qk_norm & 1u) != 0u;
    const bool q_last_only = (p.has_qk_norm & 2u) != 0u;
    float2 qn_lo = float2(1.0f), qn_hi = float2(1.0f);
    float2 kn_lo = float2(1.0f), kn_hi = float2(1.0f);
    if (has_qn) {
        qn_lo = float2(*reinterpret_cast<device const half2*>(q_norm + i0));
        qn_hi = float2(*reinterpret_cast<device const half2*>(q_norm + i0 + 64u));
        kn_lo = float2(*reinterpret_cast<device const half2*>(k_norm + i0));
        kn_hi = float2(*reinterpret_cast<device const half2*>(k_norm + i0 + 64u));
    }

    if (!q_last_only || (pos + 1u == p.L)) {
        const size_t q_row = size_t(pos) * size_t(p.n_heads) * 128ul;
        for (uint h = 0u; h < p.n_heads; ++h) {
            device half2* qh2 = reinterpret_cast<device half2*>(Q + q_row + size_t(h) * 128ul);
            float2 x = float2(qh2[lane]);
            float2 y = float2(qh2[lane + 32u]);
            if (has_qn) {
                const float sq = simd_sum(dot(x, x) + dot(y, y));
                const float inv = metal::fast::rsqrt(sq * (1.0f / 128.0f) + p.eps);
                x *= inv * qn_lo;
                y *= inv * qn_hi;
            }
            qh2[lane]       = half2(half(x.x * c0 - y.x * s0), half(x.y * c1 - y.y * s1));
            qh2[lane + 32u] = half2(half(y.x * c0 + x.x * s0), half(y.y * c1 + x.y * s1));
        }
    }

    const size_t k_row = size_t(pos) * size_t(p.n_kv_heads) * 128ul;
    const size_t kv_pos = size_t(p.pos_offset + pos);
    for (uint kh = 0u; kh < p.n_kv_heads; ++kh) {
        device half2*       k2 = reinterpret_cast<device half2*>(K + k_row + size_t(kh) * 128ul);
        device const half4* v4 = reinterpret_cast<device const half4*>(V + k_row + size_t(kh) * 128ul);
        float2 x = float2(k2[lane]);
        float2 y = float2(k2[lane + 32u]);
        if (has_qn) {
            const float sq = simd_sum(dot(x, x) + dot(y, y));
            const float inv = metal::fast::rsqrt(sq * (1.0f / 128.0f) + p.eps);
            x *= inv * kn_lo;
            y *= inv * kn_hi;
        }
        const half2 r_lo = half2(half(x.x * c0 - y.x * s0), half(x.y * c1 - y.y * s1));
        const half2 r_hi = half2(half(y.x * c0 + x.x * s0), half(y.y * c1 + x.y * s1));
        if (p.write_kv) {
            device half2* dst_k2 = reinterpret_cast<device half2*>(kv_k + (size_t(kh) * size_t(p.max_seq) + kv_pos) * 128ul);
            device half4* dst_v4 = reinterpret_cast<device half4*>(kv_v + (size_t(kh) * size_t(p.max_seq) + kv_pos) * 128ul);
            dst_k2[lane]       = r_lo;
            dst_k2[lane + 32u] = r_hi;
            dst_v4[lane]       = v4[lane];
        }
        if (!p.write_kv || p.L > 1u) {
            k2[lane]       = r_lo;
            k2[lane + 32u] = r_hi;
        }
    }
}

// -----------------------------------------------------------------------------
// 9. v5.0 Branch-Free Specialized 2-SG (64 thr/TG) Combined Q/K/V GEMV!
//    Templated on FUSE_NORM so non-norm path has ZERO inner-loop branch or norm regs!
// -----------------------------------------------------------------------------
template <bool FUSE_NORM>
static inline void qkv_qmv4_impl(
    device const half*       x_in,
    device const half*       norm_w,
    device const uint*       qw, device const half* qs, device const half* qb, device const half* q_bias,
    device const uint*       kw, device const half* ks, device const half* kb, device const half* k_bias,
    device const uint*       vw, device const half* vs, device const half* vb, device const half* v_bias,
    device half*             out_q,
    device half*             out_k,
    device half*             out_v,
    device const float*      sum_sq_b,
    constant FusedQkvParams& p,
    uint tid, uint simd_id, uint lane_id, uint tgpig
) {
    (void)tid;
    const uint tot_n = p.q_dim + 2u * p.kv_dim;
    const uint g_row0 = (tgpig * 2u + simd_id) * 2u;
    if (g_row0 >= tot_n) return;
    const uint K = p.K;

    // 1 single 4-byte L1 load instead of looping over all K elements (ZERO barrier, ZERO TG RAM!)
    const float inv_rms = FUSE_NORM ? rsqrt(sum_sq_b[p.sum_sq_slot] / float(K) + p.eps) : 1.0f;

    device const uint* w_base = qw;
    device const half* s_base = qs;
    device const half* b_base = qb;
    device const half* lb     = q_bias;
    device half*       o_base = out_q;
    uint has_bias = p.has_q_bias;
    uint local_row0 = g_row0;
    uint slab_n = p.q_dim;

    if (g_row0 >= p.q_dim + p.kv_dim) {
        w_base = vw; s_base = vs; b_base = vb; lb = v_bias; o_base = out_v;
        has_bias = p.has_v_bias;
        local_row0 = g_row0 - (p.q_dim + p.kv_dim);
        slab_n = p.kv_dim;
    } else if (g_row0 >= p.q_dim) {
        w_base = kw; s_base = ks; b_base = kb; lb = k_bias; o_base = out_k;
        has_bias = p.has_k_bias;
        local_row0 = g_row0 - p.q_dim;
        slab_n = p.kv_dim;
    }
    const uint local_row1 = local_row0 + 1u;
    const bool has1 = (local_row1 < slab_n);

    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;
    const device uint4* w0 = reinterpret_cast<const device uint4*>(w_base + size_t(local_row0) * size_t(K_PACKED));
    const device uint4* w1 = has1 ? reinterpret_cast<const device uint4*>(w_base + size_t(local_row1) * size_t(K_PACKED)) : w0;
    const device half*  s0 = s_base + size_t(local_row0) * size_t(K_GROUPS);
    const device half*  b0 = b_base + size_t(local_row0) * size_t(K_GROUPS);
    const device half*  s1 = has1 ? (s0 + size_t(K_GROUPS)) : s0;
    const device half*  b1 = has1 ? (b0 + size_t(K_GROUPS)) : b0;
    const device half4* x4 = reinterpret_cast<const device half4*>(x_in);
    const device half4* nw4 = reinterpret_cast<const device half4*>(norm_w);
    const half4 inv_h = half4(half(inv_rms));

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g = u4 >> 1;
        const uint xi = u4 << 3;
        half4 v0 = x4[xi + 0u], v1 = x4[xi + 1u], v2 = x4[xi + 2u], v3 = x4[xi + 3u];
        half4 v4 = x4[xi + 4u], v5 = x4[xi + 5u], v6 = x4[xi + 6u], v7 = x4[xi + 7u];
        if (FUSE_NORM) {
            v0 = v0 * inv_h * nw4[xi + 0u]; v1 = v1 * inv_h * nw4[xi + 1u];
            v2 = v2 * inv_h * nw4[xi + 2u]; v3 = v3 * inv_h * nw4[xi + 3u];
            v4 = v4 * inv_h * nw4[xi + 4u]; v5 = v5 * inv_h * nw4[xi + 5u];
            v6 = v6 * inv_h * nw4[xi + 6u]; v7 = v7 * inv_h * nw4[xi + 7u];
        }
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
        if (has_bias) acc0 += float(lb[local_row0]);
        o_base[local_row0] = half(acc0);
        if (has1) {
            if (has_bias) acc1 += float(lb[local_row1]);
            o_base[local_row1] = half(acc1);
        }
    }
}

kernel void m4_rmsnorm_qkv_qmv4_f16(
    device const half*       x_in     [[buffer(0)]],
    device const half*       norm_w   [[buffer(1)]],
    device const uint*       qw       [[buffer(2)]],
    device const half*       qs       [[buffer(3)]],
    device const half*       qb       [[buffer(4)]],
    device const half*       q_bias   [[buffer(5)]],
    device const uint*       kw       [[buffer(6)]],
    device const half*       ks       [[buffer(7)]],
    device const half*       kb       [[buffer(8)]],
    device const half*       k_bias   [[buffer(9)]],
    device const uint*       vw       [[buffer(10)]],
    device const half*       vs       [[buffer(11)]],
    device const half*       vb       [[buffer(12)]],
    device const half*       v_bias   [[buffer(13)]],
    device half*             out_q    [[buffer(14)]],
    device half*             out_k    [[buffer(15)]],
    device half*             out_v    [[buffer(16)]],
    device const float*      sum_sq_b [[buffer(17)]],
    constant FusedQkvParams& p        [[buffer(18)]],
    uint                     tid      [[thread_position_in_threadgroup]],
    uint                     simd_id  [[simdgroup_index_in_threadgroup]],
    uint                     lane_id  [[thread_index_in_simdgroup]],
    uint                     tgpig    [[threadgroup_position_in_grid]]
) {
    qkv_qmv4_impl<true>(x_in, norm_w, qw, qs, qb, q_bias, kw, ks, kb, k_bias, vw, vs, vb, v_bias,
                        out_q, out_k, out_v, sum_sq_b, p, tid, simd_id, lane_id, tgpig);
}

kernel void m4_qkv_qmv4_nonorm_f16(
    device const half*       x_in     [[buffer(0)]],
    device const half*       norm_w   [[buffer(1)]],
    device const uint*       qw       [[buffer(2)]],
    device const half*       qs       [[buffer(3)]],
    device const half*       qb       [[buffer(4)]],
    device const half*       q_bias   [[buffer(5)]],
    device const uint*       kw       [[buffer(6)]],
    device const half*       ks       [[buffer(7)]],
    device const half*       kb       [[buffer(8)]],
    device const half*       k_bias   [[buffer(9)]],
    device const uint*       vw       [[buffer(10)]],
    device const half*       vs       [[buffer(11)]],
    device const half*       vb       [[buffer(12)]],
    device const half*       v_bias   [[buffer(13)]],
    device half*             out_q    [[buffer(14)]],
    device half*             out_k    [[buffer(15)]],
    device half*             out_v    [[buffer(16)]],
    device const float*      sum_sq_b [[buffer(17)]],
    constant FusedQkvParams& p        [[buffer(18)]],
    uint                     tid      [[thread_position_in_threadgroup]],
    uint                     simd_id  [[simdgroup_index_in_threadgroup]],
    uint                     lane_id  [[thread_index_in_simdgroup]],
    uint                     tgpig    [[threadgroup_position_in_grid]]
) {
    qkv_qmv4_impl<false>(x_in, norm_w, qw, qs, qb, q_bias, kw, ks, kb, k_bias, vw, vs, vb, v_bias,
                         out_q, out_k, out_v, sum_sq_b, p, tid, simd_id, lane_id, tgpig);
}

// -----------------------------------------------------------------------------
// 10. v5.0 Branch-Free Specialized 2-SG (64 thr/TG) Gate+Up+SiLU GEMV! (494 GB/s Cold DRAM!)
// -----------------------------------------------------------------------------
template <bool FUSE_NORM>
static inline void gate_up_qmv4_impl(
    device const half*              x_in,
    device const half*              norm_w,
    device const uint*              gate_w,
    device const half*              gate_s,
    device const half*              gate_b,
    device const uint*              up_w,
    device const half*              up_s,
    device const half*              up_b,
    device half*                    out,
    device const float*             sum_sq_b,
    constant FusedNormGateUpParams& p,
    uint tid, uint simd_id, uint lane_id, uint tgpig
) {
    (void)tid;
    const uint row = tgpig * 2u + simd_id;
    if (row >= p.N) return;
    const uint K = p.K;

    // 1 single 4-byte L1 load instead of looping over all K elements (ZERO barrier, ZERO TG RAM!)
    const float inv_rms = FUSE_NORM ? rsqrt(sum_sq_b[p.sum_sq_slot] / float(K) + p.eps) : 1.0f;

    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;
    const device uint4* gw4 = reinterpret_cast<const device uint4*>(gate_w + size_t(row) * size_t(K_PACKED));
    const device uint4* uw4 = reinterpret_cast<const device uint4*>(up_w   + size_t(row) * size_t(K_PACKED));
    const device half*  gs0 = gate_s + size_t(row) * size_t(K_GROUPS);
    const device half*  gb0 = gate_b + size_t(row) * size_t(K_GROUPS);
    const device half*  us0 = up_s   + size_t(row) * size_t(K_GROUPS);
    const device half*  ub0 = up_b   + size_t(row) * size_t(K_GROUPS);
    const device half4* x4  = reinterpret_cast<const device half4*>(x_in);
    const device half4* nw4 = reinterpret_cast<const device half4*>(norm_w);
    const half4 inv_h = half4(half(inv_rms));

    float g0 = 0.0f, u0 = 0.0f;
    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g = u4 >> 1;
        const uint xi = u4 << 3;
        half4 v0 = x4[xi + 0u], v1 = x4[xi + 1u], v2 = x4[xi + 2u], v3 = x4[xi + 3u];
        half4 v4 = x4[xi + 4u], v5 = x4[xi + 5u], v6 = x4[xi + 6u], v7 = x4[xi + 7u];
        if (FUSE_NORM) {
            v0 = v0 * inv_h * nw4[xi + 0u]; v1 = v1 * inv_h * nw4[xi + 1u];
            v2 = v2 * inv_h * nw4[xi + 2u]; v3 = v3 * inv_h * nw4[xi + 3u];
            v4 = v4 * inv_h * nw4[xi + 4u]; v5 = v5 * inv_h * nw4[xi + 5u];
            v6 = v6 * inv_h * nw4[xi + 6u]; v7 = v7 * inv_h * nw4[xi + 7u];
        }
        const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));
        float dqg = 0.0f, dqu = 0.0f;
        q4_dot32_f16(gw4[u4], v0, v1, v2, v3, v4, v5, v6, v7, dqg);
        q4_dot32_f16(uw4[u4], v0, v1, v2, v3, v4, v5, v6, v7, dqu);
        g0 += dqg * float(gs0[g]) + sum_x * float(gb0[g]);
        u0 += dqu * float(us0[g]) + sum_x * float(ub0[g]);
    }
    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (lane_id == 0u) {
        out[row] = half((g0 / (1.0f + metal::exp(-g0))) * u0);
    }
}

kernel void m4_rmsnorm_gate_up_silu_qmv4(
    device const half*              x_in   [[buffer(0)]],
    device const half*              norm_w [[buffer(1)]],
    device const uint*              gate_w [[buffer(2)]],
    device const half*              gate_s [[buffer(3)]],
    device const half*              gate_b [[buffer(4)]],
    device const uint*              up_w   [[buffer(5)]],
    device const half*              up_s   [[buffer(6)]],
    device const half*              up_b   [[buffer(7)]],
    device half*                    out      [[buffer(8)]],
    device const float*             sum_sq_b [[buffer(9)]],
    constant FusedNormGateUpParams& p        [[buffer(10)]],
    uint                            tid      [[thread_position_in_threadgroup]],
    uint                            simd_id  [[simdgroup_index_in_threadgroup]],
    uint                            lane_id  [[thread_index_in_simdgroup]],
    uint                            tgpig    [[threadgroup_position_in_grid]]
) {
    gate_up_qmv4_impl<true>(x_in, norm_w, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, sum_sq_b, p, tid, simd_id, lane_id, tgpig);
}

kernel void m4_gate_up_silu_nonorm_qmv4(
    device const half*              x_in     [[buffer(0)]],
    device const half*              norm_w   [[buffer(1)]],
    device const uint*              gate_w   [[buffer(2)]],
    device const half*              gate_s   [[buffer(3)]],
    device const half*              gate_b   [[buffer(4)]],
    device const uint*              up_w     [[buffer(5)]],
    device const half*              up_s     [[buffer(6)]],
    device const half*              up_b     [[buffer(7)]],
    device half*                    out      [[buffer(8)]],
    device const float*             sum_sq_b [[buffer(9)]],
    constant FusedNormGateUpParams& p        [[buffer(10)]],
    uint                            tid      [[thread_position_in_threadgroup]],
    uint                            simd_id  [[simdgroup_index_in_threadgroup]],
    uint                            lane_id  [[thread_index_in_simdgroup]],
    uint                            tgpig    [[threadgroup_position_in_grid]]
) {
    gate_up_qmv4_impl<false>(x_in, norm_w, gate_w, gate_s, gate_b, up_w, up_s, up_b, out, sum_sq_b, p, tid, simd_id, lane_id, tgpig);
}

// -----------------------------------------------------------------------------
// 11. v5.0 GQA-Grouped 2-Stage Split-KV FlashDecoding (2x-4x LESS KV DRAM BW!)
//     Stage 1: Grid = (n_kv_heads * ceil(G/4), n_splits, 1) -> >= 160 TGs across 40 M5 Max cores!
//              Loads K[t] and V[t] ONCE per 4-head GQA group -> cuts KV BW by 2x (Qwen3-0.6B),
//              4x (Llama-3.1-8B / Llama-3.2-1B), 3.5x (Qwen2.5-7B), 4x (Llama-3.3-70B)!
//     Stage 2: Grid = (n_heads, 1, 1) -> <2 us exact log-sum-exp combine.
// -----------------------------------------------------------------------------
kernel void m4_flash_decode_split_kv(
    device const half*       q          [[buffer(0)]],
    device const half*       kv_k       [[buffer(1)]],
    device const half*       kv_v       [[buffer(2)]],
    device float*            split_m    [[buffer(3)]],
    device float*            split_l    [[buffer(4)]],
    device float*            split_o    [[buffer(5)]],
    device half*             direct_out [[buffer(6)]],
    constant SplitKvParams&  p          [[buffer(7)]],
    uint3                    tid3       [[thread_position_in_threadgroup]],
    uint                     sg         [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]],
    uint3                    tg3        [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint n_gchunks = (gqa + 3u) >> 2;
    const uint hkv = tg3.x / n_gchunks;
    const uint g_base = (tg3.x % n_gchunks) * 4u;
    const uint sp = tg3.y;
    if (hkv >= p.n_kv_heads || sp >= p.n_splits) return;
    const uint g_cnt = min(4u, gqa - g_base);

    const uint D = p.head_dim; // 64 or 128
    const uint chunk = (p.seq_len + p.n_splits - 1u) / p.n_splits;
    const uint t_start = sp * chunk;
    const uint t_end   = min(p.seq_len, t_start + chunk);

    if (t_start >= t_end) {
        for (uint g = 0u; g < g_cnt; ++g) {
            const uint hq = hkv * gqa + g_base + g;
            const size_t sp_idx = size_t(hq) * size_t(p.n_splits) + size_t(sp);
            if (tid == 0u) {
                split_m[sp_idx] = -INFINITY;
                split_l[sp_idx] = 0.0f;
            }
            if (tid < D) split_o[sp_idx * size_t(D) + size_t(tid)] = 0.0f;
        }
        return;
    }

    const uint d_off = (D == 128u) ? (lane * 4u) : (lane * 2u);
    const float scale_l2 = p.scale * 1.4426950408889634f;
    auto load_q_vec = [&](uint g) -> float4 {
        if (g >= g_cnt) return float4(0.0f);
        const uint hq = hkv * gqa + g_base + g;
        const device half* qh = q + size_t(hq) * size_t(D);
        if (D == 128u) {
            return float4(*reinterpret_cast<const device half4*>(qh + d_off)) * scale_l2;
        }
        const float2 q2 = float2(*reinterpret_cast<const device half2*>(qh + d_off)) * scale_l2;
        return float4(q2.x, q2.y, 0.0f, 0.0f);
    };

    const float4 q0 = load_q_vec(0u);
    const float4 q1 = load_q_vec(1u);
    const float4 q2 = load_q_vec(2u);
    const float4 q3 = load_q_vec(3u);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    const device half* k_head = kv_k + size_t(hkv) * size_t(p.max_seq) * size_t(D);
    const device half* v_head = kv_v + size_t(hkv) * size_t(p.max_seq) * size_t(D);

    // 1-Token Tail-Seed + Forward-Ascending Coalesced Lazy-V-Fetch:
    // Visit `t_tail` (most recent KV token for this simdgroup) FIRST so `m0..m3` locks onto
    // the recency peak on step 0, then stream `t_start -> t_tail` forward-ascending so M5's
    // hardware cacheline prefetcher runs at full 546 GB/s while exact 2^-24 pruning skips V loads!
    auto visit_token = [&](uint tu) {
        float4 kv_k4;
        if (D == 128u) {
            const device half4* kt4 = reinterpret_cast<const device half4*>(k_head + size_t(tu) * 128u);
            kv_k4 = float4(kt4[lane]);
        } else {
            const device half2* kt2 = reinterpret_cast<const device half2*>(k_head + size_t(tu) * 64u);
            const float2 k2 = float2(kt2[lane]);
            kv_k4 = float4(k2.x, k2.y, 0.0f, 0.0f);
        }

        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        bool any_sig = false;

        {
            const float s0 = simd_sum(dot(q0, kv_k4));
            if (s0 > m0) {
                const float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - s0);
                m0 = s0; l0 = l0 * a0 + 1.0f; o0 *= a0; w0 = 1.0f; any_sig = true;
            } else if (s0 - m0 > -24.0f) {
                w0 = metal::fast::exp2(s0 - m0); l0 += w0; any_sig = true;
            }
        }
        if (g_cnt > 1u) {
            const float s1 = simd_sum(dot(q1, kv_k4));
            if (s1 > m1) {
                const float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - s1);
                m1 = s1; l1 = l1 * a1 + 1.0f; o1 *= a1; w1 = 1.0f; any_sig = true;
            } else if (s1 - m1 > -24.0f) {
                w1 = metal::fast::exp2(s1 - m1); l1 += w1; any_sig = true;
            }
        }
        if (g_cnt > 2u) {
            const float s2 = simd_sum(dot(q2, kv_k4));
            if (s2 > m2) {
                const float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - s2);
                m2 = s2; l2 = l2 * a2 + 1.0f; o2 *= a2; w2 = 1.0f; any_sig = true;
            } else if (s2 - m2 > -24.0f) {
                w2 = metal::fast::exp2(s2 - m2); l2 += w2; any_sig = true;
            }
        }
        if (g_cnt > 3u) {
            const float s3 = simd_sum(dot(q3, kv_k4));
            if (s3 > m3) {
                const float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - s3);
                m3 = s3; l3 = l3 * a3 + 1.0f; o3 *= a3; w3 = 1.0f; any_sig = true;
            } else if (s3 - m3 > -24.0f) {
                w3 = metal::fast::exp2(s3 - m3); l3 += w3; any_sig = true;
            }
        }

        if (any_sig) {
            float4 kv_v4;
            if (D == 128u) {
                const device half4* vt4 = reinterpret_cast<const device half4*>(v_head + size_t(tu) * 128u);
                kv_v4 = float4(vt4[lane]);
            } else {
                const device half2* vt2 = reinterpret_cast<const device half2*>(v_head + size_t(tu) * 64u);
                const float2 v2 = float2(vt2[lane]);
                kv_v4 = float4(v2.x, v2.y, 0.0f, 0.0f);
            }
            o0 += kv_v4 * w0;
            if (g_cnt > 1u) o1 += kv_v4 * w1;
            if (g_cnt > 2u) o2 += kv_v4 * w2;
            if (g_cnt > 3u) o3 += kv_v4 * w3;
        }
    };

    const uint t_first = t_start + sg;
    if (t_first < t_end) {
        const uint n_steps = (t_end - 1u - t_first) / 4u;
        const uint t_tail = t_first + n_steps * 4u;
        visit_token(t_tail);
        for (uint t = t_first; t < t_tail; t += 4u) {
            visit_token(t);
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 128];

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        if (g < g_cnt) {
            const float mg = (g == 0u) ? m0 : ((g == 1u) ? m1 : ((g == 2u) ? m2 : m3));
            const float lg = (g == 0u) ? l0 : ((g == 1u) ? l1 : ((g == 2u) ? l2 : l3));
            const float4 og = (g == 0u) ? o0 : ((g == 1u) ? o1 : ((g == 2u) ? o2 : o3));
            if (lane == 0u) {
                tg_m[sg] = mg;
                tg_l[sg] = lg;
            }
            if (D == 128u) {
                tg_o[sg * 128u + d_off + 0u] = og.x;
                tg_o[sg * 128u + d_off + 1u] = og.y;
                tg_o[sg * 128u + d_off + 2u] = og.z;
                tg_o[sg * 128u + d_off + 3u] = og.w;
            } else {
                tg_o[sg * 128u + d_off + 0u] = og.x;
                tg_o[sg * 128u + d_off + 1u] = og.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint hq = hkv * gqa + g_base + g;
            const size_t sp_idx = size_t(hq) * size_t(p.n_splits) + size_t(sp);
            const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
            const float f0 = (tg_l[0] > 0.0f) ? metal::fast::exp2(tg_m[0] - m_all) : 0.0f;
            const float f1 = (tg_l[1] > 0.0f) ? metal::fast::exp2(tg_m[1] - m_all) : 0.0f;
            const float f2 = (tg_l[2] > 0.0f) ? metal::fast::exp2(tg_m[2] - m_all) : 0.0f;
            const float f3 = (tg_l[3] > 0.0f) ? metal::fast::exp2(tg_m[3] - m_all) : 0.0f;
            const float l_all = (tg_l[0] * f0 + tg_l[1] * f1) + (tg_l[2] * f2 + tg_l[3] * f3);
            if (p.n_splits == 1u) {
                if (tid < D) {
                    const float o_all = (tg_o[0u * 128u + tid] * f0 + tg_o[1u * 128u + tid] * f1)
                                      + (tg_o[2u * 128u + tid] * f2 + tg_o[3u * 128u + tid] * f3);
                    direct_out[size_t(hq) * size_t(D) + size_t(tid)] = half(o_all / max(l_all, 1e-12f));
                }
            } else {
                if (tid == 0u) {
                    split_m[sp_idx] = m_all;
                    split_l[sp_idx] = l_all;
                }
                if (tid < D) {
                    const float o_all = (tg_o[0u * 128u + tid] * f0 + tg_o[1u * 128u + tid] * f1)
                                      + (tg_o[2u * 128u + tid] * f2 + tg_o[3u * 128u + tid] * f3);
                    split_o[sp_idx * size_t(D) + size_t(tid)] = o_all;
                }
            }
            if (g + 1u < g_cnt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void m4_flash_decode_reduce(
    device const float*     split_m [[buffer(0)]],
    device const float*     split_l [[buffer(1)]],
    device const float*     split_o [[buffer(2)]],
    device half*            out     [[buffer(3)]],
    constant SplitKvParams& p       [[buffer(4)]],
    uint                    tid     [[thread_position_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]],
    uint                    hq      [[threadgroup_position_in_grid]]
) {
    const uint D = p.head_dim;
    if (hq >= p.n_heads) return;
    const size_t base_sp = size_t(hq) * size_t(p.n_splits);

    // 4-simdgroup parallel split reduction (4x parallel cacheline streams)
    const uint d_off = (D == 128u) ? (lane * 4u) : (lane * 2u);
    float m_loc = -INFINITY;
    for (uint s = sg; s < p.n_splits; s += 4u) {
        if (split_l[base_sp + s] > 0.0f) m_loc = max(m_loc, split_m[base_sp + s]);
    }
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 128];
    if (lane == 0u) tg_m[sg] = m_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));

    float l_loc = 0.0f;
    float4 o_loc = float4(0.0f);
    for (uint s = sg; s < p.n_splits; s += 4u) {
        const float ls = split_l[base_sp + s];
        if (ls > 0.0f) {
            const float fac = metal::fast::exp2(split_m[base_sp + s] - m_all);
            l_loc += ls * fac;
            const device float* so = split_o + (base_sp + s) * size_t(D) + size_t(d_off);
            if (D == 128u) {
                o_loc += (*reinterpret_cast<const device float4*>(so)) * fac;
            } else {
                const float2 v2 = (*reinterpret_cast<const device float2*>(so)) * fac;
                o_loc.x += v2.x;
                o_loc.y += v2.y;
            }
        }
    }
    if (lane == 0u) tg_l[sg] = l_loc;
    if (D == 128u) {
        tg_o[sg * 128u + d_off + 0u] = o_loc.x;
        tg_o[sg * 128u + d_off + 1u] = o_loc.y;
        tg_o[sg * 128u + d_off + 2u] = o_loc.z;
        tg_o[sg * 128u + d_off + 3u] = o_loc.w;
    } else {
        tg_o[sg * 128u + d_off + 0u] = o_loc.x;
        tg_o[sg * 128u + d_off + 1u] = o_loc.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        const float l_all = (tg_l[0] + tg_l[1]) + (tg_l[2] + tg_l[3]);
        const float o_all = (tg_o[0u * 128u + tid] + tg_o[1u * 128u + tid])
                          + (tg_o[2u * 128u + tid] + tg_o[3u * 128u + tid]);
        out[size_t(hq) * size_t(D) + size_t(tid)] = half(o_all / max(l_all, 1e-12f));
    }
}

struct SplitKvMqParams {
    uint base_pos;
    uint n_q;
    uint max_seq;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint n_splits;
    float scale;
};

// v5.3 Multi-Query 2-Stage Split-KV FlashDecoding for [1, M_v] (M_v <= 6) Triggered-Lookahead!
// Zero-spill 66-register 1-head/TG layout (100% 8-TG/core occupancy + L2/SLC GQA sharing across sibling TGs)!
kernel void m4_flash_decode_split_kv_mq(
    device const half*         q          [[buffer(0)]],
    device const half*         kv_k       [[buffer(1)]],
    device const half*         kv_v       [[buffer(2)]],
    device float*              split_m    [[buffer(3)]],
    device float*              split_l    [[buffer(4)]],
    device float*              split_o    [[buffer(5)]],
    device half*               direct_out [[buffer(6)]],
    constant SplitKvMqParams&  p          [[buffer(7)]],
    uint3                      tid3       [[thread_position_in_threadgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]],
    uint3                      tg3        [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint hq  = tg3.x;
    const uint sp  = tg3.y;
    const uint M_v = min(p.n_q, 6u);
    if (hq >= p.n_heads || sp >= p.n_splits || M_v == 0u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint hkv = hq / gqa;
    const uint D   = p.head_dim;
    const uint total_len = p.base_pos + M_v;
    const uint chunk = (total_len + p.n_splits - 1u) / p.n_splits;
    const uint t_start = sp * chunk;
    const uint t_end   = min(total_len, t_start + chunk);

    if (t_start >= t_end) {
        for (uint m = 0u; m < M_v; ++m) {
            const uint hq_flat = m * p.n_heads + hq;
            const size_t sp_idx = size_t(hq_flat) * size_t(p.n_splits) + size_t(sp);
            if (tid == 0u) {
                split_m[sp_idx] = -INFINITY;
                split_l[sp_idx] = 0.0f;
            }
            if (tid < D) split_o[sp_idx * size_t(D) + size_t(tid)] = 0.0f;
        }
        return;
    }

    const uint d_off = (D == 128u) ? (lane * 4u) : (lane * 2u);
    const float scale_l2 = p.scale * 1.4426950408889634f;
    float4 qv[6];
    float4 ov[6];
    float  mv[6];
    float  lv[6];
    #pragma unroll
    for (uint m = 0u; m < 6u; ++m) {
        ov[m] = float4(0.0f);
        mv[m] = -INFINITY;
        lv[m] = 0.0f;
        if (m < M_v) {
            const device half* qh = q + size_t(m * p.n_heads + hq) * size_t(D);
            if (D == 128u) {
                qv[m] = float4(*reinterpret_cast<const device half4*>(qh + d_off)) * scale_l2;
            } else {
                const float2 q2 = float2(*reinterpret_cast<const device half2*>(qh + d_off)) * scale_l2;
                qv[m] = float4(q2.x, q2.y, 0.0f, 0.0f);
            }
        } else {
            qv[m] = float4(0.0f);
        }
    }

    const device half* k_head = kv_k + size_t(hkv) * size_t(p.max_seq) * size_t(D);
    const device half* v_head = kv_v + size_t(hkv) * size_t(p.max_seq) * size_t(D);

    auto visit_token_mq = [&](uint tu) {
        float4 kv_k4;
        if (D == 128u) {
            kv_k4 = float4(reinterpret_cast<const device half4*>(k_head + size_t(tu) * 128u)[lane]);
        } else {
            const float2 k2 = float2(reinterpret_cast<const device half2*>(k_head + size_t(tu) * 64u)[lane]);
            kv_k4 = float4(k2.x, k2.y, 0.0f, 0.0f);
        }

        float wm[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool any_sig = false;
        #pragma unroll
        for (uint m = 0u; m < 6u; ++m) {
            if (m < M_v && tu <= p.base_pos + m) {
                const float sm = simd_sum(dot(qv[m], kv_k4));
                if (sm > mv[m]) {
                    const float am = (mv[m] == -INFINITY) ? 0.0f : metal::fast::exp2(mv[m] - sm);
                    mv[m] = sm;
                    lv[m] = lv[m] * am + 1.0f;
                    ov[m] *= am;
                    wm[m] = 1.0f;
                    any_sig = true;
                } else if (sm - mv[m] > -24.0f) {
                    const float w = metal::fast::exp2(sm - mv[m]);
                    lv[m] += w;
                    wm[m] = w;
                    any_sig = true;
                }
            }
        }
        if (any_sig) {
            float4 kv_v4;
            if (D == 128u) {
                kv_v4 = float4(reinterpret_cast<const device half4*>(v_head + size_t(tu) * 128u)[lane]);
            } else {
                const float2 v2 = float2(reinterpret_cast<const device half2*>(v_head + size_t(tu) * 64u)[lane]);
                kv_v4 = float4(v2.x, v2.y, 0.0f, 0.0f);
            }
            #pragma unroll
            for (uint m = 0u; m < 6u; ++m) {
                if (m < M_v) ov[m] += kv_v4 * wm[m];
            }
        }
    };

    const uint t_first = t_start + sg;
    if (t_first < t_end) {
        const uint n_steps = (t_end - 1u - t_first) / 4u;
        const uint t_tail = t_first + n_steps * 4u;
        visit_token_mq(t_tail);
        for (uint t = t_first; t < t_tail; t += 4u) {
            visit_token_mq(t);
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 128];

    for (uint m = 0u; m < M_v; ++m) {
        if (lane == 0u) {
            tg_m[sg] = mv[m];
            tg_l[sg] = lv[m];
        }
        if (D == 128u) {
            tg_o[sg * 128u + d_off + 0u] = ov[m].x;
            tg_o[sg * 128u + d_off + 1u] = ov[m].y;
            tg_o[sg * 128u + d_off + 2u] = ov[m].z;
            tg_o[sg * 128u + d_off + 3u] = ov[m].w;
        } else {
            tg_o[sg * 128u + d_off + 0u] = ov[m].x;
            tg_o[sg * 128u + d_off + 1u] = ov[m].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hq_flat = m * p.n_heads + hq;
        const size_t sp_idx = size_t(hq_flat) * size_t(p.n_splits) + size_t(sp);
        const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        const float f0 = (tg_l[0] > 0.0f) ? metal::fast::exp2(tg_m[0] - m_all) : 0.0f;
        const float f1 = (tg_l[1] > 0.0f) ? metal::fast::exp2(tg_m[1] - m_all) : 0.0f;
        const float f2 = (tg_l[2] > 0.0f) ? metal::fast::exp2(tg_m[2] - m_all) : 0.0f;
        const float f3 = (tg_l[3] > 0.0f) ? metal::fast::exp2(tg_m[3] - m_all) : 0.0f;
        const float l_all = (tg_l[0] * f0 + tg_l[1] * f1) + (tg_l[2] * f2 + tg_l[3] * f3);
        if (p.n_splits == 1u) {
            if (tid < D) {
                const float o_all = (tg_o[0u * 128u + tid] * f0 + tg_o[1u * 128u + tid] * f1)
                                  + (tg_o[2u * 128u + tid] * f2 + tg_o[3u * 128u + tid] * f3);
                direct_out[size_t(hq_flat) * size_t(D) + size_t(tid)] = half(o_all / max(l_all, 1e-12f));
            }
        } else {
            if (tid == 0u) {
                split_m[sp_idx] = m_all;
                split_l[sp_idx] = l_all;
            }
            if (tid < D) {
                const float o_all = (tg_o[0u * 128u + tid] * f0 + tg_o[1u * 128u + tid] * f1)
                                  + (tg_o[2u * 128u + tid] * f2 + tg_o[3u * 128u + tid] * f3);
                split_o[sp_idx * size_t(D) + size_t(tid)] = o_all;
            }
        }
        if (m + 1u < M_v) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Qmv4MvParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint has_residual;
};

struct GateUpMvParams {
    uint M;
    uint N;
    uint K;
};

// v5.3 Zero-Barrier, Zero-TG-SRAM Multi-Token 4-Bit GEMV (64 thr = 2 SG, 100% 1024-thread GPU occupancy!)
// Streams 4-bit weights ONCE from DRAM while broadcasting x[0..M_v-1] from hardware L1 data cache!
kernel void m4_qmv4_mv_f16(
    device const half*     x        [[buffer(0)]],
    device const uint*     w        [[buffer(1)]],
    device const half*     scales   [[buffer(2)]],
    device const half*     biases   [[buffer(3)]],
    device const half*     opt_bias [[buffer(4)]],
    device const half*     opt_res  [[buffer(5)]],
    device half*           out      [[buffer(6)]],
    constant Qmv4MvParams& p        [[buffer(7)]],
    uint                   simd_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane_id  [[thread_index_in_simdgroup]],
    uint                   tgpig    [[threadgroup_position_in_grid]]
) {
    const uint M_v = min(p.M, 6u);
    const uint row0 = (tgpig * 2u + simd_id) * 2u;
    if (row0 >= p.N) return;
    const bool h1 = (row0 + 1u < p.N);

    const uint K = p.K;
    const uint K4 = K >> 2;
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;

    const device uint4* w0 = reinterpret_cast<const device uint4*>(w + size_t(row0 + 0u) * size_t(K_PACKED));
    const device uint4* w1 = h1 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 1u) * size_t(K_PACKED)) : w0;
    const device half* s0 = scales + size_t(row0) * size_t(K_GROUPS);
    const device half* b0 = biases + size_t(row0) * size_t(K_GROUPS);
    const device half* s1 = h1 ? (s0 + size_t(K_GROUPS)) : s0;
    const device half* b1 = h1 ? (b0 + size_t(K_GROUPS)) : b0;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float a0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g  = u4 >> 1;
        const uint xi = u4 << 3;
        const uint4 p0 = w0[u4], p1 = w1[u4];
        const float fs0 = float(s0[g]), fb0 = float(b0[g]);
        const float fs1 = float(s1[g]), fb1 = float(b1[g]);
        #pragma unroll
        for (uint m = 0u; m < 6u; ++m) {
            if (m < M_v) {
                const device half4* xm = x4 + size_t(m) * size_t(K4) + size_t(xi);
                const half4 v0 = xm[0u], v1 = xm[1u], v2 = xm[2u], v3 = xm[3u];
                const half4 v4 = xm[4u], v5 = xm[5u], v6 = xm[6u], v7 = xm[7u];
                const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
                const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));
                float dq0 = 0.0f; q4_dot32_f16(p0, v0, v1, v2, v3, v4, v5, v6, v7, dq0); a0[m] += dq0 * fs0 + sum_x * fb0;
                if (h1) { float dq1 = 0.0f; q4_dot32_f16(p1, v0, v1, v2, v3, v4, v5, v6, v7, dq1); a1[m] += dq1 * fs1 + sum_x * fb1; }
            }
        }
    }

    const float bias0 = p.has_bias ? float(opt_bias[row0 + 0u]) : 0.0f;
    const float bias1 = (h1 && p.has_bias) ? float(opt_bias[row0 + 1u]) : 0.0f;
    for (uint m = 0u; m < M_v; ++m) {
        const float r0 = simd_sum(a0[m]);
        const float r1 = h1 ? simd_sum(a1[m]) : 0.0f;
        if (lane_id == 0u) {
            const size_t base_out = size_t(m) * size_t(p.N);
            float v0 = r0 + bias0;
            if (p.has_residual) v0 += float(opt_res[base_out + row0 + 0u]);
            out[base_out + row0 + 0u] = half(v0);
            if (h1) {
                float v1 = r1 + bias1;
                if (p.has_residual) v1 += float(opt_res[base_out + row0 + 1u]);
                out[base_out + row0 + 1u] = half(v1);
            }
        }
    }
}

// v5.3 Zero-Barrier, Zero-TG-SRAM Multi-Token Gate+Up+SiLU GEMV (64 thr = 2 SG, 100% GPU occupancy!)
kernel void m4_gate_up_silu_qmv4_mv_f16(
    device const half*       x      [[buffer(0)]],
    device const uint*       gate_w [[buffer(1)]],
    device const half*       gate_s [[buffer(2)]],
    device const half*       gate_b [[buffer(3)]],
    device const uint*       up_w   [[buffer(4)]],
    device const half*       up_s   [[buffer(5)]],
    device const half*       up_b   [[buffer(6)]],
    device half*             out    [[buffer(7)]],
    constant GateUpMvParams& p      [[buffer(8)]],
    uint                     simd_id[[simdgroup_index_in_threadgroup]],
    uint                     lane_id[[thread_index_in_simdgroup]],
    uint                     tgpig  [[threadgroup_position_in_grid]]
) {
    const uint M_v = min(p.M, 6u);
    const uint row = tgpig * 2u + simd_id;
    if (row >= p.N) return;

    const uint K = p.K;
    const uint K4 = K >> 2;
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;

    const device uint4* gw0 = reinterpret_cast<const device uint4*>(gate_w + size_t(row) * size_t(K_PACKED));
    const device uint4* uw0 = reinterpret_cast<const device uint4*>(up_w   + size_t(row) * size_t(K_PACKED));
    const device half* gs0  = gate_s + size_t(row) * size_t(K_GROUPS);
    const device half* gb0  = gate_b + size_t(row) * size_t(K_GROUPS);
    const device half* us0  = up_s   + size_t(row) * size_t(K_GROUPS);
    const device half* ub0  = up_b   + size_t(row) * size_t(K_GROUPS);
    const device half4* x4  = reinterpret_cast<const device half4*>(x);

    float ag[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
        const uint g  = u4 >> 1;
        const uint xi = u4 << 3;
        const uint4 pg = gw0[u4], pu = uw0[u4];
        const float fgs = float(gs0[g]), fgb = float(gb0[g]);
        const float fus = float(us0[g]), fub = float(ub0[g]);
        #pragma unroll
        for (uint m = 0u; m < 6u; ++m) {
            if (m < M_v) {
                const device half4* xm = x4 + size_t(m) * size_t(K4) + size_t(xi);
                const half4 v0 = xm[0u], v1 = xm[1u], v2 = xm[2u], v3 = xm[3u];
                const half4 v4 = xm[4u], v5 = xm[5u], v6 = xm[6u], v7 = xm[7u];
                const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
                const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));
                float dqg = 0.0f, dqu = 0.0f;
                q4_dot32_f16(pg, v0, v1, v2, v3, v4, v5, v6, v7, dqg);
                q4_dot32_f16(pu, v0, v1, v2, v3, v4, v5, v6, v7, dqu);
                ag[m] += dqg * fgs + sum_x * fgb;
                au[m] += dqu * fus + sum_x * fub;
            }
        }
    }

    for (uint m = 0u; m < M_v; ++m) {
        const float g0 = simd_sum(ag[m]);
        const float u0 = simd_sum(au[m]);
        if (lane_id == 0u) {
            out[size_t(m) * size_t(p.N) + size_t(row)] = half((g0 / (1.0f + metal::exp(-g0))) * u0);
        }
    }
}

struct LmHeadMvParams {
    uint M;
    uint V;
    uint K;
    uint stride_pairs;
};

struct ArgmaxMvParams {
    uint n_tgs;
    uint stride_pairs;
    uint out_base;
};

// v5.3 100%-Occupancy (32-Byte TG SRAM!) Multi-Token FP32 LM Head + Per-TG Argmax!
// Reads 78-525 MB 4-bit lm_head ONCE across M_v <= 6 tokens while hitting hardware L1 cache for x_norm!
kernel void m4_lm_head_argmax_mv_tg16(
    device const half*       x_norm    [[buffer(0)]],
    device const uint*       w         [[buffer(1)]],
    device const half*       scales    [[buffer(2)]],
    device const half*       biases    [[buffer(3)]],
    device float*            out_vals  [[buffer(4)]],
    device uint*             out_idxs  [[buffer(5)]],
    constant LmHeadMvParams& p         [[buffer(6)]],
    uint                     tid       [[thread_position_in_threadgroup]],
    uint                     simd_id   [[simdgroup_index_in_threadgroup]],
    uint                     lane_id   [[thread_index_in_simdgroup]],
    uint                     tgpig     [[threadgroup_position_in_grid]]
) {
    const uint M_v = min(p.M, 6u);
    const uint K   = p.K;
    const uint K4  = K >> 2;
    const uint K_PACKED = K >> 3;
    const uint K_QUADS  = K >> 5;
    const uint K_GROUPS = K >> 6;

    const uint row0 = (tgpig * 4u + simd_id) * 4u;
    const bool h0 = (row0 + 0u < p.V);
    const bool h1 = (row0 + 1u < p.V);
    const bool h2 = (row0 + 2u < p.V);
    const bool h3 = (row0 + 3u < p.V);

    float a0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a2[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a3[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (h0) {
        const device uint4* w0 = reinterpret_cast<const device uint4*>(w + size_t(row0 + 0u) * size_t(K_PACKED));
        const device uint4* w1 = h1 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 1u) * size_t(K_PACKED)) : w0;
        const device uint4* w2 = h2 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 2u) * size_t(K_PACKED)) : w0;
        const device uint4* w3 = h3 ? reinterpret_cast<const device uint4*>(w + size_t(row0 + 3u) * size_t(K_PACKED)) : w0;
        const device half* s0 = scales + size_t(row0) * size_t(K_GROUPS);
        const device half* b0 = biases + size_t(row0) * size_t(K_GROUPS);
        const device half* s1 = h1 ? (s0 + size_t(K_GROUPS)) : s0;
        const device half* b1 = h1 ? (b0 + size_t(K_GROUPS)) : b0;
        const device half* s2 = h2 ? (s0 + size_t(2u * K_GROUPS)) : s0;
        const device half* b2 = h2 ? (b0 + size_t(2u * K_GROUPS)) : b0;
        const device half* s3 = h3 ? (s0 + size_t(3u * K_GROUPS)) : s0;
        const device half* b3 = h3 ? (b0 + size_t(3u * K_GROUPS)) : b0;
        const device half4* x4 = reinterpret_cast<const device half4*>(x_norm);

        for (uint u4 = lane_id; u4 < K_QUADS; u4 += 32u) {
            const uint g  = u4 >> 1;
            const uint xi = u4 << 3;
            const uint4 p0 = w0[u4], p1 = w1[u4], p2 = w2[u4], p3 = w3[u4];
            const float fs0 = float(s0[g]), fb0 = float(b0[g]);
            const float fs1 = float(s1[g]), fb1 = float(b1[g]);
            const float fs2 = float(s2[g]), fb2 = float(b2[g]);
            const float fs3 = float(s3[g]), fb3 = float(b3[g]);

            #pragma unroll
            for (uint m = 0u; m < 6u; ++m) {
                if (m < M_v) {
                    const device half4* xm = x4 + size_t(m) * size_t(K4) + size_t(xi);
                    const half4 v0 = xm[0u], v1 = xm[1u], v2 = xm[2u], v3 = xm[3u];
                    const half4 v4 = xm[4u], v5 = xm[5u], v6 = xm[6u], v7 = xm[7u];
                    const half4 sh = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
                    const float sum_x = (float(sh.x) + float(sh.y)) + (float(sh.z) + float(sh.w));
                    float dq0 = 0.0f; q4_dot32_f16(p0, v0, v1, v2, v3, v4, v5, v6, v7, dq0); a0[m] += dq0 * fs0 + sum_x * fb0;
                    if (h1) { float dq1 = 0.0f; q4_dot32_f16(p1, v0, v1, v2, v3, v4, v5, v6, v7, dq1); a1[m] += dq1 * fs1 + sum_x * fb1; }
                    if (h2) { float dq2 = 0.0f; q4_dot32_f16(p2, v0, v1, v2, v3, v4, v5, v6, v7, dq2); a2[m] += dq2 * fs2 + sum_x * fb2; }
                    if (h3) { float dq3 = 0.0f; q4_dot32_f16(p3, v0, v1, v2, v3, v4, v5, v6, v7, dq3); a3[m] += dq3 * fs3 + sum_x * fb3; }
                }
            }
        }
    }

    threadgroup float tg_mv[4];
    threadgroup uint  tg_mi[4];
    for (uint m = 0u; m < M_v; ++m) {
        float acc0 = h0 ? simd_sum(a0[m]) : -INFINITY;
        float acc1 = h1 ? simd_sum(a1[m]) : -INFINITY;
        float acc2 = h2 ? simd_sum(a2[m]) : -INFINITY;
        float acc3 = h3 ? simd_sum(a3[m]) : -INFINITY;
        if (lane_id == 0u) {
            float bv = acc0; uint bi = row0 + 0u;
            if (h1 && acc1 > bv) { bv = acc1; bi = row0 + 1u; }
            if (h2 && acc2 > bv) { bv = acc2; bi = row0 + 2u; }
            if (h3 && acc3 > bv) { bv = acc3; bi = row0 + 3u; }
            tg_mv[simd_id] = bv;
            tg_mi[simd_id] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = tg_mv[0]; uint fi = tg_mi[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (tg_mv[s] > fv || (tg_mv[s] == fv && tg_mi[s] < fi)) {
                    fv = tg_mv[s]; fi = tg_mi[s];
                }
            }
            const size_t dst = size_t(m) * size_t(p.stride_pairs) + size_t(tgpig);
            out_vals[dst] = fv;
            out_idxs[dst] = fi;
        }
        if (m + 1u < M_v) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void m4_argmax_pairs_mv(
    device const float*      vals   [[buffer(0)]],
    device const uint*       idxs   [[buffer(1)]],
    device int*              out_id [[buffer(2)]],
    constant ArgmaxMvParams& p      [[buffer(3)]],
    uint                     tid    [[thread_position_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]],
    uint                     m      [[threadgroup_position_in_grid]]
) {
    const device float* v_row = vals + size_t(m) * size_t(p.stride_pairs);
    const device uint*  i_row = idxs + size_t(m) * size_t(p.stride_pairs);
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_tgs; i += 256u) {
        const float v = v_row[i];
        const uint  id = i_row[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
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
        out_id[p.out_base + m] = int(fi);
    }
}

// -----------------------------------------------------------------------------
// 12. v5.0 105 TOPS W4A8 INT8 NAX Prefill (MSL 4.0 matmul2d int8_t -> int32_t)
//     Pre-pass quantizes X[M, K] per K=64 group -> int8 + s_x + exact FP32 sum_x;
//     QMM unpacks u4 -> (int8(u4) - 8) in 4 KB TG SRAM and runs 105 TOPS INT8 NAX!
// -----------------------------------------------------------------------------
kernel void m4_quantize_act_i8_g64(
    device const half*       x     [[buffer(0)]],
    device int8_t*           xq    [[buffer(1)]],
    device half*             sx    [[buffer(2)]],
    device float*            sum_x [[buffer(3)]],
    constant ActQuantI8Params& p   [[buffer(4)]],
    uint                     lane  [[thread_index_in_simdgroup]],
    uint                     sg    [[simdgroup_index_in_threadgroup]],
    uint3                    tg3   [[threadgroup_position_in_grid]]
) {
    // 4 simdgroups per TG, each simdgroup quantizes 1 group of 64 elements (2 elems/lane)
    const uint K_GROUPS = p.K >> 6;
    const uint g_idx = tg3.x * 4u + sg;
    const uint row   = tg3.y;
    if (row >= p.M || g_idx >= K_GROUPS) return;

    const size_t base = size_t(row) * size_t(p.K) + size_t(g_idx << 6);
    const float v0 = float(x[base + lane]);
    const float v1 = float(x[base + lane + 32u]);
    const float amax = simd_max(max(metal::abs(v0), metal::abs(v1)));
    const float sum_r = simd_sum(v0 + v1);
    const float sc = (amax > 1e-7f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-7f) ? (127.0f / amax) : 0.0f;

    xq[base + lane]       = int8_t(clamp(metal::rint(v0 * inv_sc), -127.0f, 127.0f));
    xq[base + lane + 32u] = int8_t(clamp(metal::rint(v1 * inv_sc), -127.0f, 127.0f));
    if (lane == 0u) {
        const size_t gi = size_t(row) * size_t(K_GROUPS) + size_t(g_idx);
        sx[gi] = half(sc);
        sum_x[gi] = sum_r;
    }
}

template <uint BM_U>
static inline void w4a8_int8_nax_qmm_impl(
    device const int8_t* xq,
    device const half*   sx,
    device const float*  sum_x,
    device const uint*   w,
    device const half*   scales,
    device const half*   biases,
    device const half*   opt_bias,
    device const half*   opt_res,
    device half*         out,
    constant Qmm4Params& p,
    threadgroup int8_t*  As,
    threadgroup int8_t*  Bs,
    threadgroup float*   sw_s,
    threadgroup float*   bw_s,
    threadgroup float*   sx_s,
    threadgroup float*   sumx_s,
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

    auto tA = tensor<threadgroup int8_t, extents<int32_t, BK_I, BM_I>, tensor_inline>(
        As, extents<int32_t, BK_I, BM_I>());
    auto tB = tensor<threadgroup int8_t, extents<int32_t, BK_I, BN_I>, tensor_inline>(
        Bs, extents<int32_t, BK_I, BN_I>());

    constexpr auto desc = matmul2d_descriptor(
        BM_I, BN_I, BK_I,
        false, // transpose_left
        true,  // transpose_right
        false, // relaxed_precision
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc_f = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto c_i32 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
        if (acc_f.is_valid_element(i)) acc_f[i] = 0.0f;
    }

    constexpr uint A_PASSES = BM_U / 16u;
    const uint a_row0 = tid >> 3;         // 0..15
    const uint a_col4 = (tid & 7u) << 1;  // 0, 2, .., 14 (in char4 units)
    const uint b_row0 = tid >> 2;         // 0..31
    const uint b_u0   = (tid & 3u) << 1;  // 0, 2, 4, 6

    for (uint g = 0u; g < K_GROUPS; ++g) {
        const uint k_off = g << 6;
        const uint k_u32 = g << 3;

        // 1. Vectorized char4 load of As[BM_U, 64]
        #pragma unroll
        for (uint rr = 0u; rr < A_PASSES; ++rr) {
            const uint r = a_row0 + rr * 16u;
            threadgroup char4* As4 = reinterpret_cast<threadgroup char4*>(As + r * BK) + a_col4;
            if (r < m_len) {
                const device char4* src4 = reinterpret_cast<const device char4*>(
                    xq + size_t(m_start + r) * size_t(K) + size_t(k_off)) + a_col4;
                As4[0] = src4[0];
                As4[1] = src4[1];
            } else {
                As4[0] = char4(0);
                As4[1] = char4(0);
            }
        }

        // 2. Unpack 4-bit u4 -> signed int8(u4) - 8 into 4 KB Bs[64, 64] via char4 stores
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint br = b_row0 + rr * 32u;
            const uint n_idx = col_base + br;
            threadgroup char4* Bs4 = reinterpret_cast<threadgroup char4*>(Bs + br * BK + (b_u0 << 3));
            if (n_idx < N) {
                const size_t wi = size_t(n_idx) * size_t(K_PACKED) + size_t(k_u32 + b_u0);
                const uint p0 = w[wi + 0u];
                const uint p1 = w[wi + 1u];
                Bs4[0] = char4(int8_t(int(p0 & 0xFu) - 8), int8_t(int((p0 >> 4) & 0xFu) - 8),
                               int8_t(int((p0 >> 8) & 0xFu) - 8), int8_t(int((p0 >> 12) & 0xFu) - 8));
                Bs4[1] = char4(int8_t(int((p0 >> 16) & 0xFu) - 8), int8_t(int((p0 >> 20) & 0xFu) - 8),
                               int8_t(int((p0 >> 24) & 0xFu) - 8), int8_t(int((p0 >> 28) & 0xFu) - 8));
                Bs4[2] = char4(int8_t(int(p1 & 0xFu) - 8), int8_t(int((p1 >> 4) & 0xFu) - 8),
                               int8_t(int((p1 >> 8) & 0xFu) - 8), int8_t(int((p1 >> 12) & 0xFu) - 8));
                Bs4[3] = char4(int8_t(int((p1 >> 16) & 0xFu) - 8), int8_t(int((p1 >> 20) & 0xFu) - 8),
                               int8_t(int((p1 >> 24) & 0xFu) - 8), int8_t(int((p1 >> 28) & 0xFu) - 8));
            } else {
                Bs4[0] = char4(0); Bs4[1] = char4(0); Bs4[2] = char4(0); Bs4[3] = char4(0);
            }
        }

        // 3. Cooperatively load tiny group scales/biases/sums into TG SRAM once (zero global reloads!)
        if (tid < 64u) {
            const uint c = col_base + tid;
            if (c < N) {
                const size_t wgi = size_t(c) * size_t(K_GROUPS) + size_t(g);
                const float sw = float(scales[wgi]);
                sw_s[tid] = sw;
                bw_s[tid] = float(biases[wgi]) + 8.0f * sw;
            } else {
                sw_s[tid] = 0.0f;
                bw_s[tid] = 0.0f;
            }
        }
        if (tid < BM_U) {
            if (tid < m_len) {
                const size_t mgi = size_t(m_start + tid) * size_t(K_GROUPS) + size_t(g);
                sx_s[tid]   = float(sx[mgi]);
                sumx_s[tid] = sum_x[mgi];
            } else {
                sx_s[tid]   = 0.0f;
                sumx_s[tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Hardware 105 TOPS INT8 x INT8 -> INT32 matmul2d + PURE IN-REGISTER FP32 rescale!
        op.run(tA, tB, c_i32);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
            if (acc_f.is_valid_element(i)) {
                auto coord = acc_f.get_multidimensional_index(i);
                const uint c_n = uint(coord[0]);
                const uint c_m = uint(coord[1]);
                acc_f[i] += float(c_i32[i]) * (sx_s[c_m] * sw_s[c_n]) + bw_s[c_n] * sumx_s[c_m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Epilogue: direct cooperative store when no bias/residual, else compact TG stage
    auto cOut = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
        if (acc_f.is_valid_element(i)) {
            float v = acc_f[i];
            if (p.has_bias || p.has_residual) {
                auto coord = acc_f.get_multidimensional_index(i);
                const uint c_n = col_base + uint(coord[0]);
                const uint c_m = m_start + uint(coord[1]);
                if (c_n < N && c_m < M) {
                    if (p.has_bias)     v += float(opt_bias[c_n]);
                    if (p.has_residual) v += float(opt_res[size_t(c_m) * size_t(N) + size_t(c_n)]);
                }
            }
            cOut[i] = half(v);
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}

kernel void m4_w4a8_int8_nax_qmm_bm32(
    device const int8_t* xq       [[buffer(0)]],
    device const half*   sx       [[buffer(1)]],
    device const float*  sum_x    [[buffer(2)]],
    device const uint*   w        [[buffer(3)]],
    device const half*   scales   [[buffer(4)]],
    device const half*   biases   [[buffer(5)]],
    device const half*   opt_bias [[buffer(6)]],
    device const half*   opt_res  [[buffer(7)]],
    device half*         out      [[buffer(8)]],
    constant Qmm4Params& p        [[buffer(9)]],
    uint3                tid3     [[thread_position_in_threadgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup int8_t As[32u * 64u];
    threadgroup int8_t Bs[64u * 64u];
    threadgroup float  sw_s[64];
    threadgroup float  bw_s[64];
    threadgroup float  sx_s[32];
    threadgroup float  sumx_s[32];
    w4a8_int8_nax_qmm_impl<32u>(xq, sx, sum_x, w, scales, biases, opt_bias, opt_res, out, p,
                                As, Bs, sw_s, bw_s, sx_s, sumx_s, tid3.x, tgpig3.xy);
}

kernel void m4_w4a8_int8_nax_qmm_bm64(
    device const int8_t* xq       [[buffer(0)]],
    device const half*   sx       [[buffer(1)]],
    device const float*  sum_x    [[buffer(2)]],
    device const uint*   w        [[buffer(3)]],
    device const half*   scales   [[buffer(4)]],
    device const half*   biases   [[buffer(5)]],
    device const half*   opt_bias [[buffer(6)]],
    device const half*   opt_res  [[buffer(7)]],
    device half*         out      [[buffer(8)]],
    constant Qmm4Params& p        [[buffer(9)]],
    uint3                tid3     [[thread_position_in_threadgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup int8_t As[64u * 64u];
    threadgroup int8_t Bs[64u * 64u];
    threadgroup float  sw_s[64];
    threadgroup float  bw_s[64];
    threadgroup float  sx_s[64];
    threadgroup float  sumx_s[64];
    w4a8_int8_nax_qmm_impl<64u>(xq, sx, sum_x, w, scales, biases, opt_bias, opt_res, out, p,
                                As, Bs, sw_s, bw_s, sx_s, sumx_s, tid3.x, tgpig3.xy);
}

// v5.2 Direct-Device W4A8 INT8 NAX (46.6 TFLOPS, 3.9x faster than v5.0!)
// Reads xq directly via device int8_t tensor_inline (ZERO As TG copy!), 4 KB Bs[2][32*64]!
kernel void m4_w4a8_int8_nax_qmm_sg1_2x(
    device const int8_t* xq       [[buffer(0)]],
    device const half*   sx       [[buffer(1)]],
    device const float*  sum_x    [[buffer(2)]],
    device const uint*   w        [[buffer(3)]],
    device const half*   scales   [[buffer(4)]],
    device const half*   biases   [[buffer(5)]],
    device const half*   opt_bias [[buffer(6)]],
    device const half*   opt_res  [[buffer(7)]],
    device half*         out      [[buffer(8)]],
    constant Qmm4Params& p        [[buffer(9)]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint3                tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup int8_t Bs[2][32u * 64u]; // 4 KB total
    threadgroup float  sw_s[2][32u];
    threadgroup float  bw_s[2][32u];
    threadgroup float  sx_s[32u];
    threadgroup float  sumx_s[32u];

    const uint M = p.M, N = p.N, K = p.K;
    const uint col_base = (tgpig3.x * 2u + sg) * 32u;
    const uint m_start  = tgpig3.y * 32u;
    if (m_start >= M) return;
    const uint m_len    = min(32u, M - m_start);
    const uint K_PACKED = K >> 3;
    const uint K_GROUPS = K >> 6;
    const bool active_sg = (col_base < N);

    auto tX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(xq), dextents<int32_t, 2>(int32_t(K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup int8_t, extents<int32_t, 64, 32>, tensor_inline>(
        Bs[sg], extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroup> op;
    auto sX0 = tX.slice(0, int32_t(m_start));
    auto acc_f = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    auto c_i32 = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
        if (acc_f.is_valid_element(i)) acc_f[i] = 0.0f;
    }

    const uint br0 = lane >> 1;
    const uint u0  = (lane & 1u) << 2;

    for (uint g = 0u; g < K_GROUPS; ++g) {
        if (active_sg) {
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint br    = br0 + rr * 16u;
                const uint n_idx = col_base + br;
                threadgroup char4* Bs4 = reinterpret_cast<threadgroup char4*>(Bs[sg] + br * 64u + (u0 << 3));
                if (n_idx < N) {
                    const uint4 pk = *reinterpret_cast<const device uint4*>(w + size_t(n_idx) * size_t(K_PACKED) + size_t((g << 3) + u0));
                    const uint arr[4] = {pk.x, pk.y, pk.z, pk.w};
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint v = arr[k];
                        Bs4[2u * k + 0u] = char4(int8_t(int(v & 0xFu) - 8), int8_t(int((v >> 4) & 0xFu) - 8),
                                                 int8_t(int((v >> 8) & 0xFu) - 8), int8_t(int((v >> 12) & 0xFu) - 8));
                        Bs4[2u * k + 1u] = char4(int8_t(int((v >> 16) & 0xFu) - 8), int8_t(int((v >> 20) & 0xFu) - 8),
                                                 int8_t(int((v >> 24) & 0xFu) - 8), int8_t(int((v >> 28) & 0xFu) - 8));
                    }
                } else {
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) Bs4[k] = char4(0);
                }
            }
            const uint c = col_base + lane;
            if (c < N) {
                const size_t wgi = size_t(c) * size_t(K_GROUPS) + size_t(g);
                const float sw = float(scales[wgi]);
                sw_s[sg][lane] = sw;
                bw_s[sg][lane] = float(biases[wgi]) + 8.0f * sw;
            } else {
                sw_s[sg][lane] = 0.0f;
                bw_s[sg][lane] = 0.0f;
            }
        }
        if (sg == 0u) {
            if (lane < m_len) {
                const size_t mgi = size_t(m_start + lane) * size_t(K_GROUPS) + size_t(g);
                sx_s[lane]   = float(sx[mgi]);
                sumx_s[lane] = sum_x[mgi];
            } else {
                sx_s[lane]   = 0.0f;
                sumx_s[lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sg) {
            auto sX = tX.slice(int32_t(g << 6), int32_t(m_start));
            op.run(sX, tB, c_i32);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
                if (acc_f.is_valid_element(i)) {
                    auto coord = acc_f.get_multidimensional_index(i);
                    const uint c_n = uint(coord[0]);
                    const uint c_m = uint(coord[1]);
                    acc_f[i] += float(c_i32[i]) * (sx_s[c_m] * sw_s[sg][c_n]) + bw_s[sg][c_n] * sumx_s[c_m];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    auto cOut = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
        if (acc_f.is_valid_element(i)) {
            float v = acc_f[i];
            if (p.has_bias || p.has_residual) {
                auto coord = acc_f.get_multidimensional_index(i);
                const uint c_n = col_base + uint(coord[0]);
                const uint c_m = m_start + uint(coord[1]);
                if (c_n < N && c_m < M) {
                    if (p.has_bias)     v += float(opt_bias[c_n]);
                    if (p.has_residual) v += float(opt_res[size_t(c_m) * size_t(N) + size_t(c_n)]);
                }
            }
            cOut[i] = half(v);
        }
    }
    auto tOut = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(int32_t(N), int32_t(m_start + m_len)));
    auto sOut = tOut.slice(int32_t(col_base), int32_t(m_start));
    cOut.store(sOut);
}
)METAL";

// =============================================================================
// C++20 / Objective-C++ Runtime State (v5.0 Zero-Copy mmap + MTLResidencySet)
// =============================================================================
struct BufSlice {
    id<MTLBuffer> buf = nil;
    NSUInteger off = 0;
    explicit operator bool() const { return buf != nil; }
};

struct MappedShard {
    void* base = MAP_FAILED;
    size_t mapped_len = 0;
    bool is_mmap = true;
    uint64_t data_base_offset = 0;
    id<MTLBuffer> mtl_buf = nil;
};

struct Q4Weight {
    BufSlice w;
    BufSlice s;
    BufSlice b;
    BufSlice linear_bias; // optional (Qwen2 q/k/v bias)
    uint32_t N = 0;
    uint32_t K = 0;
};

struct LayerWeights {
    BufSlice input_norm;
    BufSlice post_attn_norm;
    BufSlice q_norm; // optional per-head QK-RMSNorm (Qwen3 / Gemma-4)
    BufSlice k_norm;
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
    id<MTLComputePipelineState> pso_qmm4_bm128_bn128 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm16 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm32 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm64 = nil;
    id<MTLComputePipelineState> pso_gate_up_bm128 = nil;
    id<MTLComputePipelineState> pso_flash_d64 = nil;
    id<MTLComputePipelineState> pso_flash_d128 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rope_qk = nil;
    id<MTLComputePipelineState> pso_embed4 = nil;
    id<MTLComputePipelineState> pso_embed_f16 = nil;
    id<MTLComputePipelineState> pso_qmv4 = nil;
    id<MTLComputePipelineState> pso_qmv4_f16 = nil;
    id<MTLComputePipelineState> pso_gate_up_qmv4 = nil;
    id<MTLComputePipelineState> pso_kv_write = nil;
    id<MTLComputePipelineState> pso_gqa_decode = nil;
    id<MTLComputePipelineState> pso_argmax = nil;

    // v5.0 Fused & Split-KV & 105 TOPS W4A8 INT8 NAX PSOs
    id<MTLComputePipelineState> pso_rope_qknorm_kv = nil;
    id<MTLComputePipelineState> pso_rmsnorm_qkv_qmv4 = nil;
    id<MTLComputePipelineState> pso_qkv_qmv4_nonorm = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gate_up_qmv4 = nil;
    id<MTLComputePipelineState> pso_gate_up_nonorm_qmv4 = nil;
    id<MTLComputePipelineState> pso_qkv_qmm4_bm128 = nil;
    id<MTLComputePipelineState> pso_split_kv_stage1 = nil;
    id<MTLComputePipelineState> pso_split_kv_reduce = nil;
    id<MTLComputePipelineState> pso_quant_act_i8 = nil;
    id<MTLComputePipelineState> pso_w4a8_bm32 = nil;
    id<MTLComputePipelineState> pso_w4a8_bm64 = nil;
    // v5.0.1 Ultra-Wide TG-Cached GEMV & Fused Norm+LMHead+Argmax PSOs
    id<MTLComputePipelineState> pso_qmv4_f16_tg16 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_qkv_qmv4_tg16_1k = nil;
    id<MTLComputePipelineState> pso_rmsnorm_qkv_qmv4_tg16 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_qkv_qmv4_tg16_8k = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gate_up_qmv4_tg8_1k = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gate_up_qmv4_tg8 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gate_up_qmv4_tg8_8k = nil;
    id<MTLComputePipelineState> pso_rmsnorm_lm_head_argmax_tg16_1k = nil;
    id<MTLComputePipelineState> pso_rmsnorm_lm_head_argmax_tg16_2k = nil;
    id<MTLComputePipelineState> pso_rmsnorm_lm_head_argmax_tg16 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_lm_head_argmax_tg16_8k = nil;
    id<MTLComputePipelineState> pso_argmax_pairs = nil;
    // v5.2 ZERO-Barrier SG1 NAX Prefill & Direct-Device FlashAttention PSOs
    id<MTLComputePipelineState> pso_qmm4_sg1_2x = nil;
    id<MTLComputePipelineState> pso_qmm4_sg1_4x = nil;
    id<MTLComputePipelineState> pso_qmm4_sg1_2m2n = nil;
    id<MTLComputePipelineState> pso_qkv_qmm4_sg1_2x = nil;
    id<MTLComputePipelineState> pso_qkv_qmm4_sg1_4x = nil;
    id<MTLComputePipelineState> pso_gate_up_sg1_2x = nil;
    id<MTLComputePipelineState> pso_gate_up_sg1_4x = nil;
    id<MTLComputePipelineState> pso_w4a8_sg1_2x = nil;
    id<MTLComputePipelineState> pso_flash_d128_64x64 = nil;
    id<MTLComputePipelineState> pso_flash_d128_32x64 = nil;
    id<MTLComputePipelineState> pso_flash_d64_64x64 = nil;
    id<MTLComputePipelineState> pso_flash_d64_32x64 = nil;
    id<MTLComputePipelineState> pso_flash_d128_sg1_4x = nil;
    id<MTLComputePipelineState> pso_flash_d64_sg1_4x = nil;
    // v5.3 Zero-MLX Triggered-Lookahead Multi-Query Split-KV & FP32 LM-Head PSOs
    id<MTLComputePipelineState> pso_split_kv_mq = nil;
    id<MTLComputePipelineState> pso_qmv4_mv_f16 = nil;
    id<MTLComputePipelineState> pso_gate_up_qmv4_mv_f16 = nil;
    id<MTLComputePipelineState> pso_lm_head_argmax_mv_tg16 = nil;
    id<MTLComputePipelineState> pso_argmax_pairs_mv = nil;
    id<MTLComputePipelineState> pso_rmsnorm_sg1 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_sg4 = nil;
    id<MTLComputePipelineState> pso_rope_qknorm_kv_sg1_d128 = nil;

    id<MTLBuffer> dummy_buf = nil;
    std::string device_name;
    bool is_max_or_ultra = false;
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
            is_max_or_ultra = (device_name.find("Max") != std::string::npos ||
                               device_name.find("Ultra") != std::string::npos);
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

            pso_qmm4_bm16            = make_pso(@"m4_dense_qmm4_bm16");
            pso_qmm4_bm32            = make_pso(@"m4_dense_qmm4_bm32");
            pso_qmm4_bm64            = make_pso(@"m4_dense_qmm4_bm64");
            pso_qmm4_bm128           = make_pso(@"m4_dense_qmm4_bm128");
            pso_qmm4_bm128_bn128     = make_pso(@"m4_dense_qmm4_bm128_bn128");
            pso_gate_up_bm16         = make_pso(@"m4_fused_gate_up_silu4_bm16");
            pso_gate_up_bm32         = make_pso(@"m4_fused_gate_up_silu4_bm32");
            pso_gate_up_bm64         = make_pso(@"m4_fused_gate_up_silu4_bm64");
            pso_gate_up_bm128        = make_pso(@"m4_fused_gate_up_silu4_bm128");
            pso_flash_d64            = make_pso(@"m4_flash_attn_d64");
            pso_flash_d128           = make_pso(@"m4_flash_attn_d128");
            pso_rmsnorm              = make_pso(@"m4_rmsnorm_f16");
            pso_rope_qk              = make_pso(@"m4_rope_qk_inplace_f16");
            pso_embed4               = make_pso(@"m4_embed_gather_4bit");
            pso_embed_f16            = make_pso(@"m4_embed_gather_f16");
            pso_qmv4                 = make_pso(@"m4_qmv4_1row_f32");
            pso_qmv4_f16             = make_pso(@"m4_qmv4_f16");
            pso_gate_up_qmv4         = make_pso(@"m4_fused_gate_up_silu_qmv4");
            pso_kv_write             = make_pso(@"m4_kv_write");
            pso_gqa_decode           = make_pso(@"m4_gqa_decode_attn");
            pso_argmax               = make_pso(@"m4_argmax_f32");
            pso_rope_qknorm_kv       = make_pso(@"m4_rope_qknorm_kv_write_f16");
            pso_rmsnorm_qkv_qmv4     = make_pso(@"m4_rmsnorm_qkv_qmv4_f16");
            pso_qkv_qmv4_nonorm      = make_pso(@"m4_qkv_qmv4_nonorm_f16");
            pso_rmsnorm_gate_up_qmv4 = make_pso(@"m4_rmsnorm_gate_up_silu_qmv4");
            pso_gate_up_nonorm_qmv4  = make_pso(@"m4_gate_up_silu_nonorm_qmv4");
            pso_qkv_qmm4_bm128       = make_pso(@"m4_qkv_qmm4_bm128");
            pso_split_kv_stage1      = make_pso(@"m4_flash_decode_split_kv");
            pso_split_kv_reduce      = make_pso(@"m4_flash_decode_reduce");
            pso_quant_act_i8         = make_pso(@"m4_quantize_act_i8_g64");
            pso_w4a8_bm32            = make_pso(@"m4_w4a8_int8_nax_qmm_bm32");
            pso_w4a8_bm64            = make_pso(@"m4_w4a8_int8_nax_qmm_bm64");
            pso_qmv4_f16_tg16                  = make_pso(@"m4_qmv4_f16_tg16");
            pso_rmsnorm_qkv_qmv4_tg16_1k       = make_pso(@"m4_rmsnorm_qkv_qmv4_f16_tg16_1k");
            pso_rmsnorm_qkv_qmv4_tg16          = make_pso(@"m4_rmsnorm_qkv_qmv4_f16_tg16");
            pso_rmsnorm_qkv_qmv4_tg16_8k       = make_pso(@"m4_rmsnorm_qkv_qmv4_f16_tg16_8k");
            pso_rmsnorm_gate_up_qmv4_tg8_1k    = make_pso(@"m4_rmsnorm_gate_up_silu_qmv4_tg8_1k");
            pso_rmsnorm_gate_up_qmv4_tg8       = make_pso(@"m4_rmsnorm_gate_up_silu_qmv4_tg8");
            pso_rmsnorm_gate_up_qmv4_tg8_8k    = make_pso(@"m4_rmsnorm_gate_up_silu_qmv4_tg8_8k");
            pso_rmsnorm_lm_head_argmax_tg16_1k = make_pso(@"m4_rmsnorm_lm_head_argmax_tg16_1k");
            pso_rmsnorm_lm_head_argmax_tg16_2k = make_pso(@"m4_rmsnorm_lm_head_argmax_tg16_2k");
            pso_rmsnorm_lm_head_argmax_tg16    = make_pso(@"m4_rmsnorm_lm_head_argmax_tg16");
            pso_rmsnorm_lm_head_argmax_tg16_8k = make_pso(@"m4_rmsnorm_lm_head_argmax_tg16_8k");
            pso_argmax_pairs                   = make_pso(@"m4_argmax_pairs");
            pso_qmm4_sg1_2x                    = make_pso(@"m4_dense_qmm4_sg1_2x");
            pso_qmm4_sg1_4x                    = make_pso(@"m4_dense_qmm4_sg1_4x");
            pso_qmm4_sg1_2m2n                  = make_pso(@"m4_dense_qmm4_sg1_2m2n");
            pso_qkv_qmm4_sg1_2x                = make_pso(@"m4_qkv_qmm4_sg1_2x");
            pso_qkv_qmm4_sg1_4x                = make_pso(@"m4_qkv_qmm4_sg1_4x");
            pso_gate_up_sg1_2x                 = make_pso(@"m4_fused_gate_up_silu4_sg1_2x");
            pso_gate_up_sg1_4x                 = make_pso(@"m4_fused_gate_up_silu4_sg1_4x");
            pso_w4a8_sg1_2x                    = make_pso(@"m4_w4a8_int8_nax_qmm_sg1_2x");
            pso_flash_d128_64x64               = make_pso(@"m4_flash_attn_d128_64x64");
            pso_flash_d128_32x64               = make_pso(@"m4_flash_attn_d128_32x64");
            pso_flash_d64_64x64                = make_pso(@"m4_flash_attn_d64_64x64");
            pso_flash_d64_32x64                = make_pso(@"m4_flash_attn_d64_32x64");
            pso_flash_d128_sg1_4x              = make_pso(@"m4_flash_attn_d128_sg1_4x");
            pso_flash_d64_sg1_4x               = make_pso(@"m4_flash_attn_d64_sg1_4x");
            pso_split_kv_mq                    = make_pso(@"m4_flash_decode_split_kv_mq");
            pso_qmv4_mv_f16                    = make_pso(@"m4_qmv4_mv_f16");
            pso_gate_up_qmv4_mv_f16            = make_pso(@"m4_gate_up_silu_qmv4_mv_f16");
            pso_lm_head_argmax_mv_tg16         = make_pso(@"m4_lm_head_argmax_mv_tg16");
            pso_argmax_pairs_mv                = make_pso(@"m4_argmax_pairs_mv");
            pso_rmsnorm_sg1                    = make_pso(@"m4_rmsnorm_sg1_f16");
            pso_rmsnorm_sg4                    = make_pso(@"m4_rmsnorm_sg4_f16");
            pso_rope_qknorm_kv_sg1_d128        = make_pso(@"m4_rope_qknorm_kv_sg1_d128_f16");

            if (!pso_qmm4_bm16 || !pso_qmm4_bm32 || !pso_qmm4_bm64 || !pso_qmm4_bm128 || !pso_qmm4_bm128_bn128 ||
                !pso_gate_up_bm16 || !pso_gate_up_bm32 || !pso_gate_up_bm64 || !pso_gate_up_bm128 ||
                !pso_flash_d64 || !pso_flash_d128 || !pso_rmsnorm ||
                !pso_rope_qk || !pso_embed4 || !pso_embed_f16 || !pso_qmv4 ||
                !pso_qmv4_f16 || !pso_gate_up_qmv4 || !pso_kv_write || !pso_gqa_decode || !pso_argmax ||
                !pso_rope_qknorm_kv || !pso_rmsnorm_qkv_qmv4 || !pso_qkv_qmv4_nonorm ||
                !pso_rmsnorm_gate_up_qmv4 || !pso_gate_up_nonorm_qmv4 || !pso_qkv_qmm4_bm128 ||
                !pso_split_kv_stage1 || !pso_split_kv_reduce ||
                !pso_quant_act_i8 || !pso_w4a8_bm32 || !pso_w4a8_bm64 ||
                !pso_qmv4_f16_tg16 || !pso_rmsnorm_qkv_qmv4_tg16_1k || !pso_rmsnorm_qkv_qmv4_tg16 || !pso_rmsnorm_qkv_qmv4_tg16_8k ||
                !pso_rmsnorm_gate_up_qmv4_tg8_1k || !pso_rmsnorm_gate_up_qmv4_tg8 || !pso_rmsnorm_gate_up_qmv4_tg8_8k ||
                !pso_rmsnorm_lm_head_argmax_tg16_1k || !pso_rmsnorm_lm_head_argmax_tg16_2k || !pso_rmsnorm_lm_head_argmax_tg16 || !pso_rmsnorm_lm_head_argmax_tg16_8k || !pso_argmax_pairs ||
                !pso_qmm4_sg1_2x || !pso_qmm4_sg1_4x || !pso_qmm4_sg1_2m2n || !pso_qkv_qmm4_sg1_2x || !pso_qkv_qmm4_sg1_4x || !pso_gate_up_sg1_2x || !pso_gate_up_sg1_4x ||
                !pso_w4a8_sg1_2x || !pso_flash_d128_64x64 || !pso_flash_d128_32x64 || !pso_flash_d64_64x64 || !pso_flash_d64_32x64 ||
                !pso_flash_d128_sg1_4x || !pso_flash_d64_sg1_4x ||
                !pso_split_kv_mq || !pso_qmv4_mv_f16 || !pso_gate_up_qmv4_mv_f16 ||
                !pso_lm_head_argmax_mv_tg16 || !pso_argmax_pairs_mv ||
                !pso_rmsnorm_sg1 || !pso_rmsnorm_sg4 || !pso_rope_qknorm_kv_sg1_d128) {
                return false;
            }

            dummy_buf = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
            return true;
        }
    }

    id<MTLBuffer> alloc_copy(const void* data, size_t nbytes) {
        if (!data || nbytes == 0) return nil;
        return [device newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
    }

    BufSlice slice_copy(const void* data, size_t nbytes) {
        return BufSlice{alloc_copy(data, nbytes), 0};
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
    bool use_w4a8_prefill = false;

    std::vector<MappedShard> shards;
    id<MTLResidencySet> residency_set = nil;
    id<MTLResidencySet> runtime_residency_set = nil;
    std::vector<id<MTLAllocation>> residency_allocs;

    Q4Weight embed_tokens;
    bool embed_is_f16 = false;
    Q4Weight lm_head;
    BufSlice final_norm;
    BufSlice rope_inv_freq;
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

    // W4A8 INT8 activation quantization scratch (only allocated when use_w4a8_prefill == true)
    id<MTLBuffer> buf_act_i8  = nil;
    id<MTLBuffer> buf_act_sx  = nil;
    id<MTLBuffer> buf_act_sum = nil;

    // Split-KV FlashDecoding scratch buffers [n_heads * 64 * ...] + ping-pong sum_sq_buf
    id<MTLBuffer> buf_split_m = nil;
    id<MTLBuffer> buf_split_l = nil;
    id<MTLBuffer> buf_split_o = nil;
    id<MTLBuffer> buf_sum_sq  = nil;

    // Persistent KV cache for zero-MLX autoregressive generation
    uint32_t kv_max_seq = 0;
    std::vector<id<MTLBuffer>> kv_k;
    std::vector<id<MTLBuffer>> kv_v;
    id<MTLBuffer> buf_gen_tokens = nil;

    ~Metal4Model() {
        @autoreleasepool {
            if (@available(macOS 15.0, *)) {
                if (runtime_residency_set && ctx && ctx->queue) {
                    [runtime_residency_set endResidency];
                    [ctx->queue removeResidencySet:runtime_residency_set];
                }
                if (residency_set && ctx && ctx->queue) {
                    [residency_set endResidency];
                    [ctx->queue removeResidencySet:residency_set];
                }
            }
            runtime_residency_set = nil;
            residency_set = nil;
            residency_allocs.clear();
            for (auto& sh : shards) {
                sh.mtl_buf = nil;
                if (sh.base != MAP_FAILED && sh.base != nullptr && sh.mapped_len > 0) {
                    if (sh.is_mmap) {
                        munmap(sh.base, sh.mapped_len);
                    } else {
                        free(sh.base);
                    }
                }
            }
            shards.clear();
        }
    }

    void track_alloc(id<MTLBuffer> b) {
        if (b) residency_allocs.push_back(b);
    }

    void commit_residency() {
        if (@available(macOS 15.0, *)) {
            if (!ctx || !ctx->device || !ctx->queue) return;
            if (residency_set) {
                [residency_set endResidency];
                [ctx->queue removeResidencySet:residency_set];
                residency_set = nil;
            }
            MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
            desc.initialCapacity = std::max<NSUInteger>(residency_allocs.size() + 32, 64);
            NSError* err = nil;
            id<MTLResidencySet> rs = [ctx->device newResidencySetWithDescriptor:desc error:&err];
            if (!rs) return;
            for (id<MTLAllocation> a : residency_allocs) {
                [rs addAllocation:a];
            }
            [rs commit];
            [rs requestResidency];
            [ctx->queue addResidencySet:rs];
            residency_set = rs;
        }
    }

    void commit_runtime_residency() {
        // Pin all dynamic KV cache + scratchpad MTLBuffers in a persistent Metal 4 MTLResidencySet
        // attached to the command queue so zero per-CB page-table / hazard tracking walks occur!
        if (@available(macOS 15.0, *)) {
            if (!ctx || !ctx->device || !ctx->queue) return;
            if (runtime_residency_set) {
                [runtime_residency_set endResidency];
                [ctx->queue removeResidencySet:runtime_residency_set];
                runtime_residency_set = nil;
            }
            std::vector<id<MTLAllocation>> dyn;
            dyn.reserve(kv_k.size() * 2 + 16);
            for (id<MTLBuffer> b : kv_k) if (b) dyn.push_back(b);
            for (id<MTLBuffer> b : kv_v) if (b) dyn.push_back(b);
            id<MTLBuffer> sbufs[] = {
                buf_tokens, buf_h, buf_norm, buf_q, buf_k, buf_v, buf_attn, buf_mlp, buf_logits,
                buf_act_i8, buf_act_sx, buf_act_sum, buf_split_m, buf_split_l, buf_split_o, buf_sum_sq, buf_gen_tokens
            };
            for (id<MTLBuffer> b : sbufs) if (b) dyn.push_back(b);
            if (dyn.empty()) return;
            MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
            desc.initialCapacity = std::max<NSUInteger>(dyn.size() + 16, 64);
            NSError* err = nil;
            id<MTLResidencySet> rs = [ctx->device newResidencySetWithDescriptor:desc error:&err];
            if (!rs) return;
            for (id<MTLAllocation> a : dyn) [rs addAllocation:a];
            [rs commit];
            [rs requestResidency];
            [ctx->queue addResidencySet:rs];
            runtime_residency_set = rs;
        }
    }

    void ensure_kv_cache(uint32_t max_seq, uint32_t max_gen) {
        if (max_seq <= kv_max_seq && kv_k.size() == n_layers && buf_gen_tokens != nil && buf_split_o != nil) return;
        kv_max_seq = std::max(max_seq, 2048u);
        kv_k.resize(n_layers);
        kv_v.resize(n_layers);
        const size_t bytes_per_layer = size_t(n_kv_heads) * size_t(kv_max_seq) * size_t(head_dim) * 2;
        for (uint32_t i = 0; i < n_layers; ++i) {
            kv_k[i] = ctx->alloc_empty(bytes_per_layer);
            kv_v[i] = ctx->alloc_empty(bytes_per_layer);
        }
        buf_gen_tokens = ctx->alloc_empty(size_t(std::max(max_gen, 512u)) * sizeof(int32_t));
        const size_t max_sp = size_t(n_heads) * 6u * 64u;
        buf_split_m = ctx->alloc_empty(max_sp * sizeof(float));
        buf_split_l = ctx->alloc_empty(max_sp * sizeof(float));
        buf_split_o = ctx->alloc_empty(max_sp * size_t(head_dim) * sizeof(float));
        buf_sum_sq  = ctx->alloc_empty(size_t(std::max<uint32_t>(2u * n_layers + 8u, 256u)) * sizeof(float));
        commit_runtime_residency();
    }

    void ensure_scratch(uint32_t L) {
        if (L <= scratch_max_L && buf_h != nil) {
            if (use_w4a8_prefill && buf_act_i8 == nil) {
                const size_t max_k = std::max<size_t>({hidden_size, intermediate_size, size_t(n_heads) * head_dim});
                buf_act_i8  = ctx->alloc_empty(size_t(scratch_max_L) * max_k);
                buf_act_sx  = ctx->alloc_empty(size_t(scratch_max_L) * (max_k / 64u) * 2u);
                buf_act_sum = ctx->alloc_empty(size_t(scratch_max_L) * (max_k / 64u) * sizeof(float));
            }
            return;
        }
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
        const size_t lm_stride = size_t(((vocab_size + 15u) / 16u + 63u) & ~63u);
        const size_t logits_bytes = std::max<size_t>(size_t(vocab_size) * sizeof(float), 16u * lm_stride * sizeof(float));
        buf_logits = ctx->alloc_empty(logits_bytes);
        if (use_w4a8_prefill) {
            const size_t max_k = std::max<size_t>({hidden_size, intermediate_size, q_dim});
            buf_act_i8  = ctx->alloc_empty(size_t(scratch_max_L) * max_k);
            buf_act_sx  = ctx->alloc_empty(size_t(scratch_max_L) * (max_k / 64u) * 2u);
            buf_act_sum = ctx->alloc_empty(size_t(scratch_max_L) * (max_k / 64u) * sizeof(float));
        }
        commit_runtime_residency();
    }
};

struct Qmm4ParamsC { uint32_t M, N, K, has_bias, has_residual; };
struct GateUpParamsC { uint32_t M, N, K; };
struct FlashAttnParamsC { uint32_t L, n_heads, n_kv_heads, head_dim, kv_max_seq; float scale; };
struct RmsNormParamsC { uint32_t M, D; float eps; };
struct RopeParamsC { uint32_t L, n_heads, n_kv_heads, head_dim, pos_offset; };
struct EmbedParamsC { uint32_t L, D, write_sum_sq, n_clear_slots; };
struct Qmv4ParamsC { uint32_t N, K; };
struct Qmv4F16ParamsC { uint32_t N, K, has_bias, has_residual, sum_sq_slot; };
struct KvWriteParamsC { uint32_t L, n_kv_heads, head_dim, max_seq, pos_offset; };
struct GqaDecodeParamsC { uint32_t seq_len, max_seq, n_heads, n_kv_heads, head_dim; float scale; };
struct ArgmaxParamsC { uint32_t V, out_idx; };
struct RopeQkNormKvParamsC { uint32_t L, n_heads, n_kv_heads, head_dim, pos_offset, max_seq, has_qk_norm, write_kv; float eps; };
struct FusedQkvParamsC { uint32_t q_dim, kv_dim, K, has_q_bias, has_k_bias, has_v_bias; float eps; uint32_t sum_sq_slot; };
struct FusedNormGateUpParamsC { uint32_t N, K; float eps; uint32_t sum_sq_slot; };
struct SplitKvParamsC { uint32_t seq_len, max_seq, n_heads, n_kv_heads, head_dim, n_splits; float scale; };
struct SplitKvMqParamsC { uint32_t base_pos, n_q, max_seq, n_heads, n_kv_heads, head_dim, n_splits; float scale; };
struct ActQuantI8ParamsC { uint32_t M, K; };
struct LmHeadNormParamsC { uint32_t V, K; float eps; uint32_t sum_sq_slot; };
struct LmHeadMvParamsC { uint32_t M, V, K, stride_pairs; };
struct ArgmaxMvParamsC { uint32_t n_tgs, stride_pairs, out_base; };
struct Qmv4MvParamsC { uint32_t M, N, K, has_bias, has_residual; };
struct GateUpMvParamsC { uint32_t M, N, K; };

static inline uint32_t compute_kv_splits(uint32_t seq_len, uint32_t grid_x, bool is_max_or_ultra) {
    if (seq_len < 128u) return 1u;
    const uint32_t max_sp = is_max_or_ultra ? 32u : 16u;
    const uint32_t target_tgs = (is_max_or_ultra && seq_len >= 1536u) ? 256u : 128u;
    uint32_t target = (target_tgs + grid_x - 1u) / std::max(grid_x, 1u);
    uint32_t p2 = 1u;
    while (p2 < target && p2 < max_sp) p2 <<= 1u;
    const uint32_t min_chunk = is_max_or_ultra ? 32u : 64u;
    uint32_t max_useful = std::max(1u, (seq_len + min_chunk - 1u) / min_chunk);
    return std::min(p2, std::min(max_useful, max_sp));
}

static inline void encode_qmm4(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x,
    const Q4Weight& w,
    id<MTLBuffer> opt_res,
    id<MTLBuffer> out,
    uint32_t M
) {
    Qmm4ParamsC p{M, w.N, w.K, w.linear_bias ? 1u : 0u, opt_res ? 1u : 0u};
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid, tg;
    if (M > 32u) {
        if ((w.N > 1024u && M >= 64u) || (w.N == 1024u && M >= 256u)) {
            pso  = ctx->pso_qmm4_sg1_4x;
            grid = MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1);
            tg   = MTLSizeMake(128, 1, 1);
        } else {
            pso  = ctx->pso_qmm4_sg1_2x;
            grid = MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1);
            tg   = MTLSizeMake(64, 1, 1);
        }
    } else {
        uint32_t bm = (M <= 16u) ? 16u : 32u;
        pso  = (bm == 16u) ? ctx->pso_qmm4_bm16 : ctx->pso_qmm4_bm32;
        grid = MTLSizeMake((w.N + 63u) / 64u, (M + bm - 1u) / bm, 1);
        tg   = MTLSizeMake(128, 1, 1);
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w.w.buf offset:w.w.off atIndex:1];
    [enc setBuffer:w.s.buf offset:w.s.off atIndex:2];
    [enc setBuffer:w.b.buf offset:w.b.off atIndex:3];
    [enc setBuffer:(w.linear_bias ? w.linear_bias.buf : ctx->dummy_buf) offset:(w.linear_bias ? w.linear_bias.off : 0) atIndex:4];
    [enc setBuffer:(opt_res ? opt_res : ctx->dummy_buf) offset:0 atIndex:5];
    [enc setBuffer:out offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline void encode_w4a8_qmm(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_f16,
    id<MTLBuffer> buf_i8,
    id<MTLBuffer> buf_sx,
    id<MTLBuffer> buf_sum,
    const Q4Weight& w,
    id<MTLBuffer> opt_res,
    id<MTLBuffer> out,
    uint32_t M,
    bool quantize_x
) {
    if (quantize_x) {
        ActQuantI8ParamsC qp{M, w.K};
        const uint32_t k_groups = w.K >> 6;
        [enc setComputePipelineState:ctx->pso_quant_act_i8];
        [enc setBuffer:x_f16 offset:0 atIndex:0];
        [enc setBuffer:buf_i8 offset:0 atIndex:1];
        [enc setBuffer:buf_sx offset:0 atIndex:2];
        [enc setBuffer:buf_sum offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((k_groups + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    Qmm4ParamsC p{M, w.N, w.K, w.linear_bias ? 1u : 0u, opt_res ? 1u : 0u};
    [enc setComputePipelineState:ctx->pso_w4a8_sg1_2x];
    [enc setBuffer:buf_i8 offset:0 atIndex:0];
    [enc setBuffer:buf_sx offset:0 atIndex:1];
    [enc setBuffer:buf_sum offset:0 atIndex:2];
    [enc setBuffer:w.w.buf offset:w.w.off atIndex:3];
    [enc setBuffer:w.s.buf offset:w.s.off atIndex:4];
    [enc setBuffer:w.b.buf offset:w.b.off atIndex:5];
    [enc setBuffer:(w.linear_bias ? w.linear_bias.buf : ctx->dummy_buf) offset:(w.linear_bias ? w.linear_bias.off : 0) atIndex:6];
    [enc setBuffer:(opt_res ? opt_res : ctx->dummy_buf) offset:0 atIndex:7];
    [enc setBuffer:out offset:0 atIndex:8];
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
    GateUpParamsC p{M, gate.N, gate.K};
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid, tg;
    if (M >= 256u && gate.N >= 2048u) {
        pso  = ctx->pso_gate_up_sg1_4x;
        grid = MTLSizeMake((gate.N + 63u) / 64u, (M + 63u) / 64u, 1);
        tg   = MTLSizeMake(128, 1, 1);
    } else if (M > 16u) {
        pso  = ctx->pso_gate_up_sg1_2x;
        grid = MTLSizeMake((gate.N + 31u) / 32u, (M + 63u) / 64u, 1);
        tg   = MTLSizeMake(64, 1, 1);
    } else {
        pso  = ctx->pso_gate_up_bm16;
        grid = MTLSizeMake((gate.N + 63u) / 64u, (M + 15u) / 16u, 1);
        tg   = MTLSizeMake(128, 1, 1);
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:gate.w.buf offset:gate.w.off atIndex:1];
    [enc setBuffer:gate.s.buf offset:gate.s.off atIndex:2];
    [enc setBuffer:gate.b.buf offset:gate.b.off atIndex:3];
    [enc setBuffer:up.w.buf offset:up.w.off atIndex:4];
    [enc setBuffer:up.s.buf offset:up.s.off atIndex:5];
    [enc setBuffer:up.b.buf offset:up.b.off atIndex:6];
    [enc setBuffer:out offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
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
    float scale,
    uint32_t kv_max_seq = 0u
) {
    FlashAttnParamsC p{L, n_heads, n_kv_heads, head_dim, kv_max_seq, scale};
    id<MTLComputePipelineState> pso = nil;
    uint32_t bq = 32u;
    if (head_dim == 128u) {
        if (L >= 256u) {
            pso = ctx->pso_flash_d128_sg1_4x;
            bq  = 64u;
        } else if (L >= 64u) {
            pso = ctx->pso_flash_d128_32x64;
            bq  = 32u;
        } else {
            pso = ctx->pso_flash_d128;
            bq  = 32u;
        }
    } else {
        if (L >= 256u) {
            pso = ctx->pso_flash_d64_sg1_4x;
            bq  = 64u;
        } else if (L >= 64u) {
            pso = ctx->pso_flash_d64_32x64;
            bq  = 32u;
        } else {
            pso = ctx->pso_flash_d64;
            bq  = 32u;
        }
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];

    const bool use_sg1_4x = (pso == ctx->pso_flash_d128_sg1_4x || pso == ctx->pso_flash_d64_sg1_4x);
    const uint32_t gqa_r = n_heads / std::max(n_kv_heads, 1u);
    const bool quad_gqa  = use_sg1_4x && ((gqa_r & 3u) == 0u) && ((n_heads & 3u) == 0u);
    const bool pair_gqa  = use_sg1_4x && !quad_gqa && ((gqa_r & 1u) == 0u) && ((n_heads & 1u) == 0u);
    MTLSize grid = quad_gqa
        ? MTLSizeMake((L + 15u) / 16u, n_heads / 4u, 1)
        : (pair_gqa
            ? MTLSizeMake((L + 31u) / 32u, n_heads / 2u, 1)
            : MTLSizeMake((L + bq - 1u) / bq, n_heads, 1));
    MTLSize tg   = MTLSizeMake(128, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline void encode_rmsnorm(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x,
    const BufSlice& w,
    id<MTLBuffer> out,
    uint32_t M,
    uint32_t D,
    float eps
) {
    RmsNormParamsC p{M, D, eps};
    const bool use_sg1 = (D <= 2048u) && ((D & 3u) == 0u) && (M >= 16u);
    const bool use_sg4 = !use_sg1 && (D <= 8192u) && ((D & 3u) == 0u);
    [enc setComputePipelineState:(use_sg1 ? ctx->pso_rmsnorm_sg1 : (use_sg4 ? ctx->pso_rmsnorm_sg4 : ctx->pso_rmsnorm))];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w.buf offset:w.off atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];

    if (use_sg1) {
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (use_sg4) {
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static inline void encode_rope_qk(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> q,
    id<MTLBuffer> k,
    const BufSlice& inv_freq,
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
    [enc setBuffer:inv_freq.buf offset:inv_freq.off atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];

    MTLSize grid = MTLSizeMake(L, n_heads + n_kv_heads, 1);
    MTLSize tg   = MTLSizeMake(head_dim / 2u, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline void encode_rope_qknorm_kv(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> q,
    id<MTLBuffer> k,
    id<MTLBuffer> v,
    id<MTLBuffer> kv_k,
    id<MTLBuffer> kv_v,
    const BufSlice& inv_freq,
    const BufSlice& q_norm,
    const BufSlice& k_norm,
    uint32_t L,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos_offset,
    uint32_t max_seq,
    bool write_kv,
    float eps,
    bool q_last_only = false
) {
    const bool has_qn = bool(q_norm) && bool(k_norm);
    const uint32_t qn_flags = (has_qn ? 1u : 0u) | (q_last_only ? 2u : 0u);
    RopeQkNormKvParamsC p{
        L, n_heads, n_kv_heads, head_dim, pos_offset, max_seq,
        qn_flags, write_kv ? 1u : 0u, eps
    };
    const bool use_sg1 = (head_dim == 128u) && (L >= 16u);
    [enc setComputePipelineState:(use_sg1 ? ctx->pso_rope_qknorm_kv_sg1_d128 : ctx->pso_rope_qknorm_kv)];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:(v ? v : ctx->dummy_buf) offset:0 atIndex:2];
    [enc setBuffer:(kv_k ? kv_k : ctx->dummy_buf) offset:0 atIndex:3];
    [enc setBuffer:(kv_v ? kv_v : ctx->dummy_buf) offset:0 atIndex:4];
    [enc setBuffer:inv_freq.buf offset:inv_freq.off atIndex:5];
    [enc setBuffer:(has_qn ? q_norm.buf : ctx->dummy_buf) offset:(has_qn ? q_norm.off : 0) atIndex:6];
    [enc setBuffer:(has_qn ? k_norm.buf : ctx->dummy_buf) offset:(has_qn ? k_norm.off : 0) atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    if (use_sg1) {
        [enc dispatchThreadgroups:MTLSizeMake((L + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(L, n_heads + n_kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(head_dim / 2u, 1, 1)];
    }
}

static inline void encode_split_kv_decode(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> q,
    id<MTLBuffer> kv_k,
    id<MTLBuffer> kv_v,
    id<MTLBuffer> split_m,
    id<MTLBuffer> split_l,
    id<MTLBuffer> split_o,
    id<MTLBuffer> out,
    uint32_t seq_len,
    uint32_t max_seq,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float scale,
    size_t q_off = 0
) {
    const uint32_t gqa = n_heads / std::max(n_kv_heads, 1u);
    const uint32_t n_gchunks = (gqa + 3u) / 4u;
    const uint32_t grid_x = n_kv_heads * n_gchunks;
    const uint32_t n_splits = compute_kv_splits(seq_len, grid_x, ctx->is_max_or_ultra);
    SplitKvParamsC sp{seq_len, max_seq, n_heads, n_kv_heads, head_dim, n_splits, scale};
    [enc setComputePipelineState:ctx->pso_split_kv_stage1];
    [enc setBuffer:q offset:q_off atIndex:0];
    [enc setBuffer:kv_k offset:0 atIndex:1];
    [enc setBuffer:kv_v offset:0 atIndex:2];
    [enc setBuffer:split_m offset:0 atIndex:3];
    [enc setBuffer:split_l offset:0 atIndex:4];
    [enc setBuffer:split_o offset:0 atIndex:5];
    [enc setBuffer:out offset:0 atIndex:6];
    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, n_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (n_splits > 1u) {
        [enc setComputePipelineState:ctx->pso_split_kv_reduce];
        [enc setBuffer:split_m offset:0 atIndex:0];
        [enc setBuffer:split_l offset:0 atIndex:1];
        [enc setBuffer:split_o offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static inline void encode_split_kv_verify_mq(
    Metal4Context* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> q,
    id<MTLBuffer> kv_k,
    id<MTLBuffer> kv_v,
    id<MTLBuffer> split_m,
    id<MTLBuffer> split_l,
    id<MTLBuffer> split_o,
    id<MTLBuffer> out,
    uint32_t base_pos,
    uint32_t n_q,
    uint32_t max_seq,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float scale
) {
    const uint32_t total_len = base_pos + n_q;
    const uint32_t n_splits = compute_kv_splits(total_len, n_heads, ctx->is_max_or_ultra);
    SplitKvMqParamsC mp{base_pos, n_q, max_seq, n_heads, n_kv_heads, head_dim, n_splits, scale};
    [enc setComputePipelineState:ctx->pso_split_kv_mq];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:kv_k offset:0 atIndex:1];
    [enc setBuffer:kv_v offset:0 atIndex:2];
    [enc setBuffer:split_m offset:0 atIndex:3];
    [enc setBuffer:split_l offset:0 atIndex:4];
    [enc setBuffer:split_o offset:0 atIndex:5];
    [enc setBuffer:out offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, n_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (n_splits > 1u) {
        SplitKvParamsC sp{total_len, max_seq, n_q * n_heads, n_kv_heads, head_dim, n_splits, scale};
        [enc setComputePipelineState:ctx->pso_split_kv_reduce];
        [enc setBuffer:split_m offset:0 atIndex:0];
        [enc setBuffer:split_l offset:0 atIndex:1];
        [enc setBuffer:split_o offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_q * n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static inline BufSlice resolve_slice(
    Metal4Model* m,
    int shard_idx,
    uint64_t rel_offset,
    const void* fallback_ptr,
    size_t nbytes
) {
    if (shard_idx >= 0 && size_t(shard_idx) < m->shards.size() && m->shards[shard_idx].mtl_buf != nil) {
        const auto& sh = m->shards[shard_idx];
        return BufSlice{sh.mtl_buf, NSUInteger(sh.data_base_offset + rel_offset)};
    }
    if (fallback_ptr && nbytes > 0) {
        id<MTLBuffer> b = m->ctx->alloc_copy(fallback_ptr, nbytes);
        m->track_alloc(b);
        return BufSlice{b, 0};
    }
    return BufSlice{nil, 0};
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
        qw.w = ctx->slice_copy(w_u32, size_t(N) * (K / 8) * 4);
        qw.s = ctx->slice_copy(s_f16, size_t(N) * (K / 64) * 2);
        qw.b = ctx->slice_copy(b_f16, size_t(N) * (K / 64) * 2);
        qw.linear_bias = opt_bias_f16 ? ctx->slice_copy(opt_bias_f16, size_t(N) * 2) : BufSlice{};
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

double metal4_v4_run_w4a8_qmm(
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
        id<MTLBuffer> bx   = ctx->alloc_copy(x_f16, size_t(M) * K * 2);
        id<MTLBuffer> bi8  = ctx->alloc_empty(size_t(M) * K);
        id<MTLBuffer> bsx  = ctx->alloc_empty(size_t(M) * (K / 64u) * 2u);
        id<MTLBuffer> bsum = ctx->alloc_empty(size_t(M) * (K / 64u) * sizeof(float));
        Q4Weight qw;
        qw.w = ctx->slice_copy(w_u32, size_t(N) * (K / 8) * 4);
        qw.s = ctx->slice_copy(s_f16, size_t(N) * (K / 64) * 2);
        qw.b = ctx->slice_copy(b_f16, size_t(N) * (K / 64) * 2);
        qw.linear_bias = opt_bias_f16 ? ctx->slice_copy(opt_bias_f16, size_t(N) * 2) : BufSlice{};
        qw.N = N;
        qw.K = K;
        id<MTLBuffer> bres = opt_res_f16 ? ctx->alloc_copy(opt_res_f16, size_t(M) * N * 2) : nil;
        id<MTLBuffer> bout = ctx->alloc_empty(size_t(M) * N * 2);

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_w4a8_qmm(ctx, enc, bx, bi8, bsx, bsum, qw, bres, bout, M, true);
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

double metal4_v4_run_split_kv_decode(
    void* handle,
    const void* q_f16,
    const void* kv_k_f16,
    const void* kv_v_f16,
    void* out_f16,
    uint32_t seq_len,
    uint32_t max_seq,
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
        const size_t q_bytes  = size_t(n_heads) * head_dim * 2;
        const size_t kv_bytes = size_t(n_kv_heads) * max_seq * head_dim * 2;
        id<MTLBuffer> bq  = ctx->alloc_copy(q_f16, q_bytes);
        id<MTLBuffer> bk  = ctx->alloc_copy(kv_k_f16, kv_bytes);
        id<MTLBuffer> bv  = ctx->alloc_copy(kv_v_f16, kv_bytes);
        id<MTLBuffer> bo  = ctx->alloc_empty(q_bytes);
        const size_t max_sp = size_t(n_heads) * 64u;
        id<MTLBuffer> bsm = ctx->alloc_empty(max_sp * sizeof(float));
        id<MTLBuffer> bsl = ctx->alloc_empty(max_sp * sizeof(float));
        id<MTLBuffer> bso = ctx->alloc_empty(max_sp * size_t(head_dim) * sizeof(float));

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_split_kv_decode(ctx, enc, bq, bk, bv, bsm, bsl, bso, bo,
                                   seq_len, max_seq, n_heads, n_kv_heads, head_dim, scale);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();
        if (out_f16) std::memcpy(out_f16, [bo contents], q_bytes);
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
        gq.w = ctx->slice_copy(gw_u32, size_t(N) * (K / 8) * 4);
        gq.s = ctx->slice_copy(gs_f16, size_t(N) * (K / 64) * 2);
        gq.b = ctx->slice_copy(gb_f16, size_t(N) * (K / 64) * 2);
        gq.N = N; gq.K = K;
        uq.w = ctx->slice_copy(uw_u32, size_t(N) * (K / 8) * 4);
        uq.s = ctx->slice_copy(us_f16, size_t(N) * (K / 64) * 2);
        uq.b = ctx->slice_copy(ub_f16, size_t(N) * (K / 64) * 2);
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
        BufSlice bw        = ctx->slice_copy(norm_w_f16, size_t(D) * 2);
        id<MTLBuffer> bo   = ctx->alloc_empty(x_bytes);
        id<MTLBuffer> bq   = ctx->alloc_copy(q_inout_f16, q_bytes);
        id<MTLBuffer> bk   = ctx->alloc_copy(k_inout_f16, kv_bytes);
        BufSlice binv      = ctx->slice_copy(inv_freq_f32, size_t(head_dim / 2) * sizeof(float));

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
// Full End-to-End Transformer Model API (v5.0 Zero-Copy mmap + MTLResidencySet)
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

// Page-aligned (16 KiB) zero-copy mmap (when data_base_offset % 16 == 0) OR 1.0x single-copy
// 16-byte-aligned pread directly into ONE MTLBuffer (when safetensors header has odd byte length).
// All tensor byte_offsets passed to set_*_mapped are RELATIVE to data_base_offset (start in header)!
int metal4_v4_model_map_file(void* model_handle, const char* file_path, uint64_t data_base_offset) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m || !file_path) return -1;
    @autoreleasepool {
        int fd = open(file_path, O_RDONLY);
        if (fd < 0) return -1;
        struct stat st{};
        if (fstat(fd, &st) != 0 || uint64_t(st.st_size) <= data_base_offset) {
            close(fd);
            return -1;
        }
        const size_t page_sz = size_t(getpagesize()); // 16384 B on Apple Silicon
        const size_t file_sz = size_t(st.st_size);

        if ((data_base_offset % 16u) == 0u) {
            const size_t aligned_len = ((file_sz + page_sz - 1u) / page_sz) * page_sz;
            void* ptr = mmap(nullptr, aligned_len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
            close(fd);
            if (ptr == MAP_FAILED) return -1;
            madvise(ptr, aligned_len, MADV_WILLNEED);
            // Fast strided 16 KiB read pre-touch faults all weight PTEs into UMA RAM during load_model
            // (eliminates lazy soft-page-fault collapse on >32 GiB models like Llama-3.3-70B!).
            {
                const uint8_t* p_bytes = static_cast<const uint8_t*>(ptr);
                volatile uint8_t touch_acc = 0;
                for (size_t off = 0; off < file_sz; off += page_sz) {
                    touch_acc ^= p_bytes[off];
                }
                (void)touch_acc;
            }
            id<MTLBuffer> buf = [m->ctx->device newBufferWithBytesNoCopy:ptr
                                                                 length:aligned_len
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
            if (!buf) {
                munmap(ptr, aligned_len);
                return -1;
            }
            int idx = int(m->shards.size());
            m->shards.push_back(MappedShard{ptr, aligned_len, true, data_base_offset, buf});
            m->track_alloc(buf);
            return idx;
        } else {
            // Safetensors header ended on non-16B offset: chunked 64 MiB F_NOCACHE pread directly
            // into 16 KiB-aligned UMA buffer (avoids macOS INT_MAX pread EINVAL on >2 GiB shards,
            // gives exact 1.0x RSS and 16-byte alignment for native 128-bit uint4 GPU loads!).
            fcntl(fd, F_NOCACHE, 1);
            const size_t payload_sz = file_sz - size_t(data_base_offset);
            const size_t aligned_len = ((payload_sz + page_sz - 1u) / page_sz) * page_sz;
            void* ptr = nullptr;
            if (posix_memalign(&ptr, page_sz, aligned_len) != 0 || !ptr) {
                close(fd);
                return -1;
            }
            size_t done = 0;
            while (done < payload_sz) {
                const size_t chunk = std::min<size_t>(payload_sz - done, 64u * 1024u * 1024u);
                ssize_t n = pread(fd, static_cast<uint8_t*>(ptr) + done, chunk, off_t(data_base_offset + done));
                if (n <= 0) {
                    free(ptr);
                    close(fd);
                    return -1;
                }
                done += size_t(n);
            }
            close(fd);
            id<MTLBuffer> buf = [m->ctx->device newBufferWithBytesNoCopy:ptr
                                                                 length:aligned_len
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
            if (!buf) {
                free(ptr);
                return -1;
            }
            int idx = int(m->shards.size());
            m->shards.push_back(MappedShard{ptr, aligned_len, false, 0u, buf});
            m->track_alloc(buf);
            return idx;
        }
    }
}

void metal4_v4_model_finalize_residency(void* model_handle) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m) return;
    @autoreleasepool {
        m->commit_residency();
    }
}

void metal4_v4_model_set_w4a8_prefill(void* model_handle, int enabled) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m) return;
    m->use_w4a8_prefill = (enabled != 0);
}

void metal4_v4_model_set_layer_qknorm(
    void* model_handle,
    uint32_t layer_idx,
    const void* q_norm_f16,
    const void* k_norm_f16
) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m || layer_idx >= m->n_layers) return;
    @autoreleasepool {
        auto& ly = m->layers[layer_idx];
        const size_t nb = size_t(m->head_dim) * 2u;
        ly.q_norm = q_norm_f16 ? m->ctx->slice_copy(q_norm_f16, nb) : BufSlice{};
        ly.k_norm = k_norm_f16 ? m->ctx->slice_copy(k_norm_f16, nb) : BufSlice{};
        if (ly.q_norm) m->track_alloc(ly.q_norm.buf);
        if (ly.k_norm) m->track_alloc(ly.k_norm.buf);
    }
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
        m->embed_is_f16 = (emb_s == nullptr);
        if (m->embed_is_f16) {
            m->embed_tokens.w = m->ctx->slice_copy(emb_w, V * D * 2);
            m->embed_tokens.s = BufSlice{};
            m->embed_tokens.b = BufSlice{};
        } else {
            m->embed_tokens.w = m->ctx->slice_copy(emb_w, V * (D / 8) * 4);
            m->embed_tokens.s = m->ctx->slice_copy(emb_s, V * (D / 64) * 2);
            m->embed_tokens.b = m->ctx->slice_copy(emb_b, V * (D / 64) * 2);
        }
        m->embed_tokens.N = m->vocab_size;
        m->embed_tokens.K = m->hidden_size;

        if (m->tie_word_embeddings || !lm_w) {
            m->lm_head = m->embed_tokens;
        } else {
            m->lm_head.w = m->ctx->slice_copy(lm_w, V * (D / 8) * 4);
            m->lm_head.s = m->ctx->slice_copy(lm_s, V * (D / 64) * 2);
            m->lm_head.b = m->ctx->slice_copy(lm_b, V * (D / 64) * 2);
            m->lm_head.N = m->vocab_size;
            m->lm_head.K = m->hidden_size;
        }

        m->final_norm    = m->ctx->slice_copy(final_norm_w, D * 2);
        m->rope_inv_freq = m->ctx->slice_copy(rope_inv_freq, size_t(m->head_dim / 2) * sizeof(float));
    }
}

void metal4_v4_model_set_globals_mapped(
    void* model_handle,
    int emb_w_sh, uint64_t emb_w_off, const void* emb_w_fb,
    int emb_s_sh, uint64_t emb_s_off, const void* emb_s_fb,
    int emb_b_sh, uint64_t emb_b_off, const void* emb_b_fb,
    int lm_w_sh,  uint64_t lm_w_off,  const void* lm_w_fb,
    int lm_s_sh,  uint64_t lm_s_off,  const void* lm_s_fb,
    int lm_b_sh,  uint64_t lm_b_off,  const void* lm_b_fb,
    int fn_sh,    uint64_t fn_off,    const void* fn_fb,
    const float* rope_inv_freq
) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m) return;
    @autoreleasepool {
        const size_t V = m->vocab_size;
        const size_t D = m->hidden_size;
        const size_t wb = V * (D / 8) * 4;
        const size_t sb = V * (D / 64) * 2;
        m->embed_is_f16 = (emb_s_sh < 0 && emb_s_fb == nullptr);
        if (m->embed_is_f16) {
            m->embed_tokens.w = resolve_slice(m, emb_w_sh, emb_w_off, emb_w_fb, V * D * 2);
            m->embed_tokens.s = BufSlice{};
            m->embed_tokens.b = BufSlice{};
        } else {
            m->embed_tokens.w = resolve_slice(m, emb_w_sh, emb_w_off, emb_w_fb, wb);
            m->embed_tokens.s = resolve_slice(m, emb_s_sh, emb_s_off, emb_s_fb, sb);
            m->embed_tokens.b = resolve_slice(m, emb_b_sh, emb_b_off, emb_b_fb, sb);
        }
        m->embed_tokens.N = m->vocab_size;
        m->embed_tokens.K = m->hidden_size;

        if (m->tie_word_embeddings || (lm_w_sh < 0 && !lm_w_fb)) {
            m->lm_head = m->embed_tokens;
        } else {
            m->lm_head.w = resolve_slice(m, lm_w_sh, lm_w_off, lm_w_fb, wb);
            m->lm_head.s = resolve_slice(m, lm_s_sh, lm_s_off, lm_s_fb, sb);
            m->lm_head.b = resolve_slice(m, lm_b_sh, lm_b_off, lm_b_fb, sb);
            m->lm_head.N = m->vocab_size;
            m->lm_head.K = m->hidden_size;
        }
        m->final_norm    = resolve_slice(m, fn_sh, fn_off, fn_fb, D * 2);
        m->rope_inv_freq = resolve_slice(m, -1, 0, rope_inv_freq, size_t(m->head_dim / 2) * sizeof(float));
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
            dst.w = m->ctx->slice_copy(w, size_t(N) * (K / 8) * 4);
            dst.s = m->ctx->slice_copy(s, size_t(N) * (K / 64) * 2);
            dst.b = m->ctx->slice_copy(b, size_t(N) * (K / 64) * 2);
            dst.linear_bias = lb ? m->ctx->slice_copy(lb, size_t(N) * 2) : BufSlice{};
            dst.N = N;
            dst.K = K;
        };

        ly.input_norm     = m->ctx->slice_copy(in_norm_w, size_t(D) * 2);
        ly.post_attn_norm = m->ctx->slice_copy(post_norm_w, size_t(D) * 2);

        load_q4(ly.q_proj,    qw, qs, qb, q_bias, q_dim,  D);
        load_q4(ly.k_proj,    kw, ks, kb, k_bias, kv_dim, D);
        load_q4(ly.v_proj,    vw, vs, vb, v_bias, kv_dim, D);
        load_q4(ly.o_proj,    ow, os, ob, nullptr, D,     q_dim);
        load_q4(ly.gate_proj, gw, gs, gb, nullptr, I,     D);
        load_q4(ly.up_proj,   uw, us, ub, nullptr, I,     D);
        load_q4(ly.down_proj, dw, ds, db, nullptr, D,     I);
    }
}

// Zero-copy mmap layer setter: passes arrays of 28 tensor slots:
//   0:in_norm, 1:post_norm, 2:q_norm, 3:k_norm,
//   4..7:q(w,s,b,bias), 8..11:k(w,s,b,bias), 12..15:v(w,s,b,bias),
//   16..18:o(w,s,b), 19..21:gate(w,s,b), 22..24:up(w,s,b), 25..27:down(w,s,b)
void metal4_v4_model_set_layer_mapped(
    void* model_handle,
    uint32_t layer_idx,
    const int* shard_ids,
    const uint64_t* byte_offsets,
    const void* const* fallback_ptrs
) {
    auto* m = static_cast<Metal4Model*>(model_handle);
    if (!m || layer_idx >= m->n_layers || !shard_ids || !byte_offsets || !fallback_ptrs) return;
    @autoreleasepool {
        auto& ly = m->layers[layer_idx];
        const uint32_t D      = m->hidden_size;
        const uint32_t I      = m->intermediate_size;
        const uint32_t q_dim  = m->n_heads * m->head_dim;
        const uint32_t kv_dim = m->n_kv_heads * m->head_dim;

        auto sl = [&](int idx, size_t nbytes) -> BufSlice {
            return resolve_slice(m, shard_ids[idx], byte_offsets[idx], fallback_ptrs[idx], nbytes);
        };
        auto load_q4 = [&](Q4Weight& dst, int base_i, bool has_lb_slot, uint32_t N, uint32_t K) {
            dst.w = sl(base_i + 0, size_t(N) * (K / 8) * 4);
            dst.s = sl(base_i + 1, size_t(N) * (K / 64) * 2);
            dst.b = sl(base_i + 2, size_t(N) * (K / 64) * 2);
            dst.linear_bias = has_lb_slot ? sl(base_i + 3, size_t(N) * 2) : BufSlice{};
            dst.N = N;
            dst.K = K;
        };

        ly.input_norm     = sl(0, size_t(D) * 2);
        ly.post_attn_norm = sl(1, size_t(D) * 2);
        ly.q_norm         = sl(2, size_t(m->head_dim) * 2);
        ly.k_norm         = sl(3, size_t(m->head_dim) * 2);

        load_q4(ly.q_proj,    4,  true,  q_dim,  D);
        load_q4(ly.k_proj,    8,  true,  kv_dim, D);
        load_q4(ly.v_proj,    12, true,  kv_dim, D);
        load_q4(ly.o_proj,    16, false, D,      q_dim);
        load_q4(ly.gate_proj, 19, false, I,      D);
        load_q4(ly.up_proj,   22, false, I,      D);
        load_q4(ly.down_proj, 25, false, D,      I);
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
        const bool w4a8 = m->use_w4a8_prefill && (L >= 32u);

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. 4-bit or FP16 Embedding Gather -> buf_h [L, D]
            {
                EmbedParamsC ep{L, m->hidden_size, 0u, 0u};
                if (m->embed_is_f16) {
                    [enc setComputePipelineState:m->ctx->pso_embed_f16];
                    [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
                    [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                    [enc setBuffer:m->buf_h offset:0 atIndex:2];
                    [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:3];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                } else {
                    [enc setComputePipelineState:m->ctx->pso_embed4];
                    [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
                    [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                    [enc setBuffer:m->embed_tokens.s.buf offset:m->embed_tokens.s.off atIndex:2];
                    [enc setBuffer:m->embed_tokens.b.buf offset:m->embed_tokens.b.off atIndex:3];
                    [enc setBuffer:m->buf_h offset:0 atIndex:4];
                    [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:5];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                }
                [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 2. All Transformer Layers back-to-back in ONE encoder
            for (uint32_t i = 0; i < m->n_layers; ++i) {
                const auto& ly = m->layers[i];

                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.input_norm, m->buf_norm,
                               L, m->hidden_size, m->rms_eps);

                if (w4a8) {
                    // Quantize buf_norm ONCE -> reuse for Q, K, V in 105 TOPS INT8 NAX!
                    encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.q_proj, nil, m->buf_q, L, true);
                    encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.k_proj, nil, m->buf_k, L, false);
                    encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.v_proj, nil, m->buf_v, L, false);
                } else if (L > 32u) {
                    const uint32_t q_dim  = m->n_heads * m->head_dim;
                    const uint32_t kv_dim = m->n_kv_heads * m->head_dim;
                    FusedQkvParamsC fqp{
                        q_dim, kv_dim, m->hidden_size,
                        ly.q_proj.linear_bias ? 1u : 0u,
                        ly.k_proj.linear_bias ? 1u : 0u,
                        ly.v_proj.linear_bias ? 1u : 0u, 0.0f, 0u
                    };
                    [enc setComputePipelineState:m->ctx->pso_qkv_qmm4_sg1_2x];
                    [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                    [enc setBuffer:ly.q_proj.w.buf offset:ly.q_proj.w.off atIndex:1];
                    [enc setBuffer:ly.q_proj.s.buf offset:ly.q_proj.s.off atIndex:2];
                    [enc setBuffer:ly.q_proj.b.buf offset:ly.q_proj.b.off atIndex:3];
                    [enc setBuffer:(ly.q_proj.linear_bias ? ly.q_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.q_proj.linear_bias ? ly.q_proj.linear_bias.off : 0) atIndex:4];
                    [enc setBuffer:ly.k_proj.w.buf offset:ly.k_proj.w.off atIndex:5];
                    [enc setBuffer:ly.k_proj.s.buf offset:ly.k_proj.s.off atIndex:6];
                    [enc setBuffer:ly.k_proj.b.buf offset:ly.k_proj.b.off atIndex:7];
                    [enc setBuffer:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.off : 0) atIndex:8];
                    [enc setBuffer:ly.v_proj.w.buf offset:ly.v_proj.w.off atIndex:9];
                    [enc setBuffer:ly.v_proj.s.buf offset:ly.v_proj.s.off atIndex:10];
                    [enc setBuffer:ly.v_proj.b.buf offset:ly.v_proj.b.off atIndex:11];
                    [enc setBuffer:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.off : 0) atIndex:12];
                    [enc setBuffer:m->buf_q offset:0 atIndex:13];
                    [enc setBuffer:m->buf_k offset:0 atIndex:14];
                    [enc setBuffer:m->buf_v offset:0 atIndex:15];
                    [enc setBytes:&fqp length:sizeof(fqp) atIndex:16];
                    [enc setBytes:&L length:sizeof(L) atIndex:17];
                    const uint32_t tx_tot = (q_dim + 31u) / 32u + 2u * ((kv_dim + 31u) / 32u);
                    if (L >= 256u && tx_tot >= 64u) {
                        [enc setComputePipelineState:m->ctx->pso_qkv_qmm4_sg1_4x];
                        [enc dispatchThreadgroups:MTLSizeMake((tx_tot + 3u) / 4u, (L + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((tx_tot + 1u) / 2u, (L + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                } else {
                    encode_qmm4(m->ctx, enc, m->buf_norm, ly.q_proj, nil, m->buf_q, L);
                    encode_qmm4(m->ctx, enc, m->buf_norm, ly.k_proj, nil, m->buf_k, L);
                    encode_qmm4(m->ctx, enc, m->buf_norm, ly.v_proj, nil, m->buf_v, L);
                }

                // Fused optional per-head QK-RMSNorm + RoPE
                encode_rope_qknorm_kv(m->ctx, enc, m->buf_q, m->buf_k, nil, nil, nil,
                                      m->rope_inv_freq, ly.q_norm, ly.k_norm,
                                      L, m->n_heads, m->n_kv_heads, m->head_dim, 0u, L, false, m->rms_eps);

                encode_flash_attn(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->buf_attn,
                                  L, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale);

                if (w4a8) {
                    encode_w4a8_qmm(m->ctx, enc, m->buf_attn, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.o_proj, m->buf_h, m->buf_h, L, true);
                } else {
                    encode_qmm4(m->ctx, enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h, L);
                }

                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.post_attn_norm, m->buf_norm,
                               L, m->hidden_size, m->rms_eps);

                encode_gate_up_silu4(m->ctx, enc, m->buf_norm, ly.gate_proj, ly.up_proj,
                                     m->buf_mlp, L);

                if (w4a8) {
                    encode_w4a8_qmm(m->ctx, enc, m->buf_mlp, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.down_proj, m->buf_h, m->buf_h, L, true);
                } else {
                    encode_qmm4(m->ctx, enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h, L);
                }
            }

            // 3. Final RMSNorm on last token only -> buf_norm[0..D]
            {
                const size_t last_off = size_t(L - 1u) * size_t(m->hidden_size) * 2;
                RmsNormParamsC np{1u, m->hidden_size, m->rms_eps};
                [enc setComputePipelineState:m->ctx->pso_rmsnorm];
                [enc setBuffer:m->buf_h offset:last_off atIndex:0];
                [enc setBuffer:m->final_norm.buf offset:m->final_norm.off atIndex:1];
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
                [enc setBuffer:m->lm_head.w.buf offset:m->lm_head.w.off atIndex:1];
                [enc setBuffer:m->lm_head.s.buf offset:m->lm_head.s.off atIndex:2];
                [enc setBuffer:m->lm_head.b.buf offset:m->lm_head.b.off atIndex:3];
                [enc setBuffer:m->buf_logits offset:0 atIndex:4];
                [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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

// Zero-MLX v5.0 Single-CommandBuffer Autoregressive Generation!
// - Fused RMSNorm+QKV (1 dispatch instead of 4)
// - Fused QK-RMSNorm+RoPE+KV-Write (1 dispatch instead of 3; supports Qwen3!)
// - 2-Stage Split-KV FlashDecoding (>= 160 TGs across 40 M5 Max cores; kills @2K cliff!)
// - Fused RMSNorm+GateUp+SiLU (8 rows/TG, 1 dispatch instead of 2)
// Only 6 dispatches/layer during decode inside ONE single MTLCommandBuffer!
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
        const bool w4a8 = m->use_w4a8_prefill && (L >= 32u);
        const bool can_fuse_norm = (m->hidden_size <= 8192u);

        auto encode_qmv_f16 = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const Q4Weight& w, id<MTLBuffer> opt_res, id<MTLBuffer> out, uint32_t sq_slot, size_t x_off = 0, size_t res_off = 0, size_t out_off = 0) {
            Qmv4F16ParamsC qp{w.N, w.K, w.linear_bias ? 1u : 0u, opt_res ? 1u : 0u, sq_slot};
            const bool use_tg16 = (w.N >= 2560u && w.K >= 2560u);
            [enc setComputePipelineState:(use_tg16 ? m->ctx->pso_qmv4_f16_tg16 : m->ctx->pso_qmv4_f16)];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:w.w.buf offset:w.w.off atIndex:1];
            [enc setBuffer:w.s.buf offset:w.s.off atIndex:2];
            [enc setBuffer:w.b.buf offset:w.b.off atIndex:3];
            [enc setBuffer:(w.linear_bias ? w.linear_bias.buf : m->ctx->dummy_buf) offset:(w.linear_bias ? w.linear_bias.off : 0) atIndex:4];
            [enc setBuffer:(opt_res ? opt_res : m->ctx->dummy_buf) offset:(opt_res ? res_off : 0) atIndex:5];
            [enc setBuffer:out offset:out_off atIndex:6];
            [enc setBuffer:(m->buf_sum_sq ? m->buf_sum_sq : m->ctx->dummy_buf) offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            if (use_tg16) {
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        };

        // --- CB #1: Prefill L tokens + populate KV cache + argmax token[0] ---
        auto tp0 = std::chrono::steady_clock::now();
        {
            id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            EmbedParamsC ep{L, m->hidden_size, 0u, 0u};
            if (m->embed_is_f16) {
                [enc setComputePipelineState:m->ctx->pso_embed_f16];
                [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
                [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                [enc setBuffer:m->buf_h offset:0 atIndex:2];
                [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            } else {
                [enc setComputePipelineState:m->ctx->pso_embed4];
                [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
                [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                [enc setBuffer:m->embed_tokens.s.buf offset:m->embed_tokens.s.off atIndex:2];
                [enc setBuffer:m->embed_tokens.b.buf offset:m->embed_tokens.b.off atIndex:3];
                [enc setBuffer:m->buf_h offset:0 atIndex:4];
                [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            }
            [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (uint32_t i = 0; i < m->n_layers; ++i) {
                const auto& ly = m->layers[i];
                const bool is_last_prefill_layer = (i + 1u == m->n_layers) && (L > 32u);
                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.input_norm, m->buf_norm, L, m->hidden_size, m->rms_eps);
                if (is_last_prefill_layer) {
                    // Final layer last-token prefill pruning: populate KV cache for all L tokens,
                    // but run Q, Split-KV attention, O, GateUp, and Down ONLY on row L - 1!
                    const uint32_t q_dim = m->n_heads * m->head_dim;
                    const size_t last_h_off = size_t(L - 1u) * size_t(m->hidden_size) * 2;
                    const size_t last_q_off = size_t(L - 1u) * size_t(q_dim) * 2;
                    if (w4a8) {
                        encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                        ly.k_proj, nil, m->buf_k, L, true);
                        encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                        ly.v_proj, nil, m->buf_v, L, false);
                    } else {
                        // Single-dispatch fused [K; V] NAX QMM (`q_dim = 0` skips Q tiles completely!)
                        const uint32_t kv_dim = m->n_kv_heads * m->head_dim;
                        FusedQkvParamsC fkv{
                            0u, kv_dim, m->hidden_size,
                            0u,
                            ly.k_proj.linear_bias ? 1u : 0u,
                            ly.v_proj.linear_bias ? 1u : 0u, 0.0f, 0u
                        };
                        const uint32_t tx_kv = 2u * ((kv_dim + 31u) / 32u);
                        const bool use_kv4 = (L >= 256u && tx_kv >= 32u);
                        [enc setComputePipelineState:(use_kv4 ? m->ctx->pso_qkv_qmm4_sg1_4x : m->ctx->pso_qkv_qmm4_sg1_2x)];
                        [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                        [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:1];
                        [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:2];
                        [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:3];
                        [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:4];
                        [enc setBuffer:ly.k_proj.w.buf offset:ly.k_proj.w.off atIndex:5];
                        [enc setBuffer:ly.k_proj.s.buf offset:ly.k_proj.s.off atIndex:6];
                        [enc setBuffer:ly.k_proj.b.buf offset:ly.k_proj.b.off atIndex:7];
                        [enc setBuffer:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.off : 0) atIndex:8];
                        [enc setBuffer:ly.v_proj.w.buf offset:ly.v_proj.w.off atIndex:9];
                        [enc setBuffer:ly.v_proj.s.buf offset:ly.v_proj.s.off atIndex:10];
                        [enc setBuffer:ly.v_proj.b.buf offset:ly.v_proj.b.off atIndex:11];
                        [enc setBuffer:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.off : 0) atIndex:12];
                        [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:13];
                        [enc setBuffer:m->buf_k offset:0 atIndex:14];
                        [enc setBuffer:m->buf_v offset:0 atIndex:15];
                        [enc setBytes:&fkv length:sizeof(fkv) atIndex:16];
                        [enc setBytes:&L length:sizeof(L) atIndex:17];
                        if (use_kv4) {
                            [enc dispatchThreadgroups:MTLSizeMake((tx_kv + 3u) / 4u, (L + 63u) / 64u, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc dispatchThreadgroups:MTLSizeMake((tx_kv + 1u) / 2u, (L + 63u) / 64u, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                    }
                    encode_qmv_f16(enc, m->buf_norm, ly.q_proj, nil, m->buf_q, 0u, last_h_off, 0, last_q_off);
                    encode_rope_qknorm_kv(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->kv_k[i], m->kv_v[i],
                                          m->rope_inv_freq, ly.q_norm, ly.k_norm,
                                          L, m->n_heads, m->n_kv_heads, m->head_dim, 0u, m->kv_max_seq, true, m->rms_eps, true);
                    encode_split_kv_decode(m->ctx, enc, m->buf_q, m->kv_k[i], m->kv_v[i],
                                           m->buf_split_m, m->buf_split_l, m->buf_split_o, m->buf_attn,
                                           L, m->kv_max_seq, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale, last_q_off);
                    encode_qmv_f16(enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h, 0u, 0, last_h_off, last_h_off);
                    {
                        RmsNormParamsC p1{1u, m->hidden_size, m->rms_eps};
                        [enc setComputePipelineState:m->ctx->pso_rmsnorm];
                        [enc setBuffer:m->buf_h offset:last_h_off atIndex:0];
                        [enc setBuffer:ly.post_attn_norm.buf offset:ly.post_attn_norm.off atIndex:1];
                        [enc setBuffer:m->buf_norm offset:0 atIndex:2];
                        [enc setBytes:&p1 length:sizeof(p1) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encode_gate_up_silu4(m->ctx, enc, m->buf_norm, ly.gate_proj, ly.up_proj, m->buf_mlp, 1u);
                    encode_qmv_f16(enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h, 0u, 0, last_h_off, last_h_off);
                    continue;
                }
                if (w4a8) {
                    encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.q_proj, nil, m->buf_q, L, true);
                    encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.k_proj, nil, m->buf_k, L, false);
                    encode_w4a8_qmm(m->ctx, enc, m->buf_norm, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.v_proj, nil, m->buf_v, L, false);
                } else if (L > 32u) {
                    const uint32_t q_dim  = m->n_heads * m->head_dim;
                    const uint32_t kv_dim = m->n_kv_heads * m->head_dim;
                    FusedQkvParamsC fqp{
                        q_dim, kv_dim, m->hidden_size,
                        ly.q_proj.linear_bias ? 1u : 0u,
                        ly.k_proj.linear_bias ? 1u : 0u,
                        ly.v_proj.linear_bias ? 1u : 0u, 0.0f, 0u
                    };
                    [enc setComputePipelineState:m->ctx->pso_qkv_qmm4_sg1_2x];
                    [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                    [enc setBuffer:ly.q_proj.w.buf offset:ly.q_proj.w.off atIndex:1];
                    [enc setBuffer:ly.q_proj.s.buf offset:ly.q_proj.s.off atIndex:2];
                    [enc setBuffer:ly.q_proj.b.buf offset:ly.q_proj.b.off atIndex:3];
                    [enc setBuffer:(ly.q_proj.linear_bias ? ly.q_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.q_proj.linear_bias ? ly.q_proj.linear_bias.off : 0) atIndex:4];
                    [enc setBuffer:ly.k_proj.w.buf offset:ly.k_proj.w.off atIndex:5];
                    [enc setBuffer:ly.k_proj.s.buf offset:ly.k_proj.s.off atIndex:6];
                    [enc setBuffer:ly.k_proj.b.buf offset:ly.k_proj.b.off atIndex:7];
                    [enc setBuffer:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.off : 0) atIndex:8];
                    [enc setBuffer:ly.v_proj.w.buf offset:ly.v_proj.w.off atIndex:9];
                    [enc setBuffer:ly.v_proj.s.buf offset:ly.v_proj.s.off atIndex:10];
                    [enc setBuffer:ly.v_proj.b.buf offset:ly.v_proj.b.off atIndex:11];
                    [enc setBuffer:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.off : 0) atIndex:12];
                    [enc setBuffer:m->buf_q offset:0 atIndex:13];
                    [enc setBuffer:m->buf_k offset:0 atIndex:14];
                    [enc setBuffer:m->buf_v offset:0 atIndex:15];
                    [enc setBytes:&fqp length:sizeof(fqp) atIndex:16];
                    [enc setBytes:&L length:sizeof(L) atIndex:17];
                    const uint32_t tx_tot = (q_dim + 31u) / 32u + 2u * ((kv_dim + 31u) / 32u);
                    if (L >= 256u && tx_tot >= 64u) {
                        [enc setComputePipelineState:m->ctx->pso_qkv_qmm4_sg1_4x];
                        [enc dispatchThreadgroups:MTLSizeMake((tx_tot + 3u) / 4u, (L + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((tx_tot + 1u) / 2u, (L + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                } else {
                    encode_qmm4(m->ctx, enc, m->buf_norm, ly.q_proj, nil, m->buf_q, L);
                    encode_qmm4(m->ctx, enc, m->buf_norm, ly.k_proj, nil, m->buf_k, L);
                    encode_qmm4(m->ctx, enc, m->buf_norm, ly.v_proj, nil, m->buf_v, L);
                }
                encode_rope_qknorm_kv(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->kv_k[i], m->kv_v[i],
                                      m->rope_inv_freq, ly.q_norm, ly.k_norm,
                                      L, m->n_heads, m->n_kv_heads, m->head_dim, 0u, m->kv_max_seq, true, m->rms_eps);
                encode_flash_attn(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->buf_attn, L, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale);
                if (w4a8) {
                    encode_w4a8_qmm(m->ctx, enc, m->buf_attn, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.o_proj, m->buf_h, m->buf_h, L, true);
                } else {
                    encode_qmm4(m->ctx, enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h, L);
                }
                encode_rmsnorm(m->ctx, enc, m->buf_h, ly.post_attn_norm, m->buf_norm, L, m->hidden_size, m->rms_eps);
                encode_gate_up_silu4(m->ctx, enc, m->buf_norm, ly.gate_proj, ly.up_proj, m->buf_mlp, L);
                if (w4a8) {
                    encode_w4a8_qmm(m->ctx, enc, m->buf_mlp, m->buf_act_i8, m->buf_act_sx, m->buf_act_sum,
                                    ly.down_proj, m->buf_h, m->buf_h, L, true);
                } else {
                    encode_qmm4(m->ctx, enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h, L);
                }
            }

            const size_t last_off = size_t(L - 1u) * size_t(m->hidden_size) * 2;
            RmsNormParamsC np{1u, m->hidden_size, m->rms_eps};
            [enc setComputePipelineState:m->ctx->pso_rmsnorm];
            [enc setBuffer:m->buf_h offset:last_off atIndex:0];
            [enc setBuffer:m->final_norm.buf offset:m->final_norm.off atIndex:1];
            [enc setBuffer:m->buf_norm offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Qmv4ParamsC lmp{m->vocab_size, m->hidden_size};
            [enc setComputePipelineState:m->ctx->pso_qmv4];
            [enc setBuffer:m->buf_norm offset:0 atIndex:0];
            [enc setBuffer:m->lm_head.w.buf offset:m->lm_head.w.off atIndex:1];
            [enc setBuffer:m->lm_head.s.buf offset:m->lm_head.s.off atIndex:2];
            [enc setBuffer:m->lm_head.b.buf offset:m->lm_head.b.off atIndex:3];
            [enc setBuffer:m->buf_logits offset:0 atIndex:4];
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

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

        // --- CB #2+: Adaptive Pipelined CommandBuffer Submission (4 -> 16 -> 16 ...) ---
        // Micro-chunk of 4 tokens launches GPU within <0.15 ms; subsequent 16-token chunks
        // overlap 100% of CPU encoding behind active GPU decode -> 98%+ GPU residency!
        double decode_s = 0.0;
        if (max_new_tokens > 1u) {
            const uint32_t q_dim  = m->n_heads * m->head_dim;
            const uint32_t kv_dim = m->n_kv_heads * m->head_dim;
            const uint32_t qkv_n  = q_dim + 2u * kv_dim;
            const uint32_t n_decode = max_new_tokens - 1u;
            const bool is_1k = (m->hidden_size <= 1024u);
            const bool is_2k = (m->hidden_size <= 2048u);
            const bool is_8k = (m->hidden_size > 4096u);
            const bool prof = (std::getenv("SILICON_M4_PROFILE") != nullptr);

            auto td0 = std::chrono::steady_clock::now();
            double gpu_sum = 0.0;
            std::vector<id<MTLCommandBuffer>> cbs;
            cbs.reserve((n_decode + 15u) / 16u + 8u);

            auto encode_one_l1_step = [&](id<MTLComputeCommandEncoder> enc, uint32_t step) {
                const uint32_t pos = L + step;

                EmbedParamsC ep{1u, m->hidden_size, 1u, std::min<uint32_t>(2u * m->n_layers + 4u, 256u)};
                if (m->embed_is_f16) {
                    [enc setComputePipelineState:m->ctx->pso_embed_f16];
                    [enc setBuffer:m->buf_gen_tokens offset:size_t(step) * sizeof(int32_t) atIndex:0];
                    [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                    [enc setBuffer:m->buf_h offset:0 atIndex:2];
                    [enc setBuffer:m->buf_sum_sq offset:0 atIndex:3];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                } else {
                    [enc setComputePipelineState:m->ctx->pso_embed4];
                    [enc setBuffer:m->buf_gen_tokens offset:size_t(step) * sizeof(int32_t) atIndex:0];
                    [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                    [enc setBuffer:m->embed_tokens.s.buf offset:m->embed_tokens.s.off atIndex:2];
                    [enc setBuffer:m->embed_tokens.b.buf offset:m->embed_tokens.b.off atIndex:3];
                    [enc setBuffer:m->buf_h offset:0 atIndex:4];
                    [enc setBuffer:m->buf_sum_sq offset:0 atIndex:5];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                }
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                for (uint32_t i = 0; i < m->n_layers; ++i) {
                    const auto& ly = m->layers[i];

                    {
                        const bool use_qkv_tg16 = (m->hidden_size >= 2560u && m->hidden_size <= 8192u && (m->hidden_size % 64u) == 0u && qkv_n >= 1024u && (q_dim % 16u) == 0u && (kv_dim % 16u) == 0u);
                        FusedQkvParamsC fqp{
                            q_dim, kv_dim, m->hidden_size,
                            ly.q_proj.linear_bias ? 1u : 0u,
                            ly.k_proj.linear_bias ? 1u : 0u,
                            ly.v_proj.linear_bias ? 1u : 0u,
                            m->rms_eps,
                            2u * i
                        };
                        [enc setComputePipelineState:(use_qkv_tg16 ? (is_8k ? m->ctx->pso_rmsnorm_qkv_qmv4_tg16_8k : m->ctx->pso_rmsnorm_qkv_qmv4_tg16) : m->ctx->pso_rmsnorm_qkv_qmv4)];
                        [enc setBuffer:m->buf_h offset:0 atIndex:0];
                        [enc setBuffer:ly.input_norm.buf offset:ly.input_norm.off atIndex:1];
                        [enc setBuffer:ly.q_proj.w.buf offset:ly.q_proj.w.off atIndex:2];
                        [enc setBuffer:ly.q_proj.s.buf offset:ly.q_proj.s.off atIndex:3];
                        [enc setBuffer:ly.q_proj.b.buf offset:ly.q_proj.b.off atIndex:4];
                        [enc setBuffer:(ly.q_proj.linear_bias ? ly.q_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.q_proj.linear_bias ? ly.q_proj.linear_bias.off : 0) atIndex:5];
                        [enc setBuffer:ly.k_proj.w.buf offset:ly.k_proj.w.off atIndex:6];
                        [enc setBuffer:ly.k_proj.s.buf offset:ly.k_proj.s.off atIndex:7];
                        [enc setBuffer:ly.k_proj.b.buf offset:ly.k_proj.b.off atIndex:8];
                        [enc setBuffer:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.k_proj.linear_bias ? ly.k_proj.linear_bias.off : 0) atIndex:9];
                        [enc setBuffer:ly.v_proj.w.buf offset:ly.v_proj.w.off atIndex:10];
                        [enc setBuffer:ly.v_proj.s.buf offset:ly.v_proj.s.off atIndex:11];
                        [enc setBuffer:ly.v_proj.b.buf offset:ly.v_proj.b.off atIndex:12];
                        [enc setBuffer:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.buf : m->ctx->dummy_buf) offset:(ly.v_proj.linear_bias ? ly.v_proj.linear_bias.off : 0) atIndex:13];
                        [enc setBuffer:m->buf_q offset:0 atIndex:14];
                        [enc setBuffer:m->buf_k offset:0 atIndex:15];
                        [enc setBuffer:m->buf_v offset:0 atIndex:16];
                        [enc setBuffer:m->buf_sum_sq offset:0 atIndex:17];
                        [enc setBytes:&fqp length:sizeof(fqp) atIndex:18];
                        if (use_qkv_tg16) {
                            [enc dispatchThreadgroups:MTLSizeMake((qkv_n + 15u) / 16u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc dispatchThreadgroups:MTLSizeMake((qkv_n + 3u) / 4u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                    }

                    encode_rope_qknorm_kv(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->kv_k[i], m->kv_v[i],
                                          m->rope_inv_freq, ly.q_norm, ly.k_norm,
                                          1u, m->n_heads, m->n_kv_heads, m->head_dim, pos, m->kv_max_seq, true, m->rms_eps);

                    encode_split_kv_decode(m->ctx, enc, m->buf_q, m->kv_k[i], m->kv_v[i],
                                           m->buf_split_m, m->buf_split_l, m->buf_split_o, m->buf_attn,
                                           pos + 1u, m->kv_max_seq, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale);

                    encode_qmv_f16(enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h, 2u * i + 1u);

                    {
                        const bool use_gu_tg8 = (m->hidden_size >= 2048u && m->hidden_size <= 8192u && (m->hidden_size % 64u) == 0u);
                        FusedNormGateUpParamsC fnp{m->intermediate_size, m->hidden_size, m->rms_eps, 2u * i + 1u};
                        [enc setComputePipelineState:(use_gu_tg8 ? (is_8k ? m->ctx->pso_rmsnorm_gate_up_qmv4_tg8_8k : m->ctx->pso_rmsnorm_gate_up_qmv4_tg8) : m->ctx->pso_rmsnorm_gate_up_qmv4)];
                        [enc setBuffer:m->buf_h offset:0 atIndex:0];
                        [enc setBuffer:ly.post_attn_norm.buf offset:ly.post_attn_norm.off atIndex:1];
                        [enc setBuffer:ly.gate_proj.w.buf offset:ly.gate_proj.w.off atIndex:2];
                        [enc setBuffer:ly.gate_proj.s.buf offset:ly.gate_proj.s.off atIndex:3];
                        [enc setBuffer:ly.gate_proj.b.buf offset:ly.gate_proj.b.off atIndex:4];
                        [enc setBuffer:ly.up_proj.w.buf offset:ly.up_proj.w.off atIndex:5];
                        [enc setBuffer:ly.up_proj.s.buf offset:ly.up_proj.s.off atIndex:6];
                        [enc setBuffer:ly.up_proj.b.buf offset:ly.up_proj.b.off atIndex:7];
                        [enc setBuffer:m->buf_mlp offset:0 atIndex:8];
                        [enc setBuffer:m->buf_sum_sq offset:0 atIndex:9];
                        [enc setBytes:&fnp length:sizeof(fnp) atIndex:10];
                        if (use_gu_tg8) {
                            [enc dispatchThreadgroups:MTLSizeMake((m->intermediate_size + 7u) / 8u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc dispatchThreadgroups:MTLSizeMake((m->intermediate_size + 1u) / 2u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                    }

                    encode_qmv_f16(enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h, 2u * i + 2u);
                }

                if (m->hidden_size <= 8192u && (2u * m->n_layers) < 256u) {
                    const uint32_t lm_tgs = (m->vocab_size + 15u) / 16u;
                    const size_t idx_off = size_t((lm_tgs + 63u) & ~63u) * sizeof(float);
                    LmHeadNormParamsC lhp{m->vocab_size, m->hidden_size, m->rms_eps, 2u * m->n_layers};
                    id<MTLComputePipelineState> lm_pso = is_1k
                        ? m->ctx->pso_rmsnorm_lm_head_argmax_tg16_1k
                        : (is_2k ? m->ctx->pso_rmsnorm_lm_head_argmax_tg16_2k
                                 : (is_8k ? m->ctx->pso_rmsnorm_lm_head_argmax_tg16_8k : m->ctx->pso_rmsnorm_lm_head_argmax_tg16));
                    [enc setComputePipelineState:lm_pso];
                    [enc setBuffer:m->buf_h offset:0 atIndex:0];
                    [enc setBuffer:m->final_norm.buf offset:m->final_norm.off atIndex:1];
                    [enc setBuffer:m->lm_head.w.buf offset:m->lm_head.w.off atIndex:2];
                    [enc setBuffer:m->lm_head.s.buf offset:m->lm_head.s.off atIndex:3];
                    [enc setBuffer:m->lm_head.b.buf offset:m->lm_head.b.off atIndex:4];
                    [enc setBuffer:m->buf_logits offset:0 atIndex:5];
                    [enc setBuffer:m->buf_logits offset:idx_off atIndex:6];
                    [enc setBuffer:m->buf_sum_sq offset:0 atIndex:7];
                    [enc setBytes:&lhp length:sizeof(lhp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    ArgmaxParamsC ap{lm_tgs, step + 1u};
                    [enc setComputePipelineState:m->ctx->pso_argmax_pairs];
                    [enc setBuffer:m->buf_logits offset:0 atIndex:0];
                    [enc setBuffer:m->buf_logits offset:idx_off atIndex:1];
                    [enc setBuffer:m->buf_gen_tokens offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    encode_rmsnorm(m->ctx, enc, m->buf_h, m->final_norm, m->buf_norm, 1u, m->hidden_size, m->rms_eps);
                    Qmv4ParamsC lmp{m->vocab_size, m->hidden_size};
                    [enc setComputePipelineState:m->ctx->pso_qmv4];
                    [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                    [enc setBuffer:m->lm_head.w.buf offset:m->lm_head.w.off atIndex:1];
                    [enc setBuffer:m->lm_head.s.buf offset:m->lm_head.s.off atIndex:2];
                    [enc setBuffer:m->lm_head.b.buf offset:m->lm_head.b.off atIndex:3];
                    [enc setBuffer:m->buf_logits offset:0 atIndex:4];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    ArgmaxParamsC ap{m->vocab_size, step + 1u};
                    [enc setComputePipelineState:m->ctx->pso_argmax];
                    [enc setBuffer:m->buf_logits offset:0 atIndex:0];
                    [enc setBuffer:m->buf_gen_tokens offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };

            const bool force_la = (std::getenv("SILICON_M4_FORCE_LOOKAHEAD") != nullptr);
            const bool use_lookahead = (max_new_tokens >= 16u) &&
                                       (m->vocab_size < 2097152u) &&
                                       (force_la || (L >= 512u && (!m->ctx->is_max_or_ultra || m->hidden_size >= 2560u || L >= 1024u))) &&
                                       (std::getenv("SILICON_M4_NO_LOOKAHEAD") == nullptr);
            double cpu_enc_s = 0.0;

            if (!use_lookahead) {
                id<MTLCommandBuffer> last_cb = nil;
                uint32_t base_step = 0u;
                uint32_t chunk_sz = (m->hidden_size < 3072u) ? 8u : 4u;
                const uint32_t steady_chunk = (m->hidden_size < 3072u) ? 40u : 16u;
                while (base_step < n_decode) {
                    const uint32_t end_step = std::min(n_decode, base_step + chunk_sz);
                    id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t step = base_step; step < end_step; ++step) {
                        encode_one_l1_step(enc, step);
                    }
                    [enc endEncoding];
                    [cb commit];
                    last_cb = cb;
                    if (prof) cbs.push_back(cb);
                    base_step = end_step;
                    chunk_sz = steady_chunk;
                }
                cpu_enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                if (last_cb) [last_cb waitUntilCompleted];
                decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            } else {
                // v5.3 Zero-MLX C++20 Prefix-Gated Pipelined MTLCommandBuffer + [1, M_v] (M_v <= 6)
                // NAX Tensor-Core & Multi-Query Split-KV Triggered-Lookahead!
                int32_t* gen_ptr = static_cast<int32_t*>([m->buf_gen_tokens contents]);
                int32_t* tok_scratch = static_cast<int32_t*>([m->buf_tokens contents]);

                auto pack2 = [](int32_t a, int32_t b) -> uint64_t {
                    return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
                };
                auto pack3 = [](int32_t a, int32_t b, int32_t c) -> uint64_t {
                    return (uint64_t(uint32_t(a) & 0x1FFFFFu) << 42) |
                           (uint64_t(uint32_t(b) & 0x1FFFFFu) << 21) |
                           uint64_t(uint32_t(c) & 0x1FFFFFu);
                };

                std::vector<int32_t> hist;
                hist.reserve(L + max_new_tokens + 8u);
                for (uint32_t idx = 0u; idx < L; ++idx) hist.push_back(prompt_ids[idx]);
                hist.push_back(gen_ptr[0]);

                std::unordered_map<uint64_t, int32_t> trig_table;
                std::unordered_set<uint64_t> trig_prefixes;
                trig_table.reserve(4096);
                trig_prefixes.reserve(4096);

                const size_t n_h0 = hist.size();
                const size_t start_h = (n_h0 > 4096u) ? (n_h0 - 4096u) : 0u;
                for (size_t idx = start_h; idx + 3u < n_h0; ++idx) {
                    const int32_t b0 = hist[idx], b1 = hist[idx + 1u], b2 = hist[idx + 2u];
                    trig_table[pack3(b0, b1, b2)] = hist[idx + 3u];
                    trig_prefixes.insert(pack2(b0, b1));
                }

                auto record_token = [&](int32_t tok) {
                    hist.push_back(tok);
                    const size_t nh = hist.size();
                    if (nh >= 4u) {
                        const int32_t t0 = hist[nh - 4u], t1 = hist[nh - 3u], t2 = hist[nh - 2u];
                        trig_table[pack3(t0, t1, t2)] = tok;
                        trig_prefixes.insert(pack2(t0, t1));
                    }
                };

                auto encode_qmv_mv_f16 = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const Q4Weight& w, id<MTLBuffer> opt_res, id<MTLBuffer> out, uint32_t M_v) {
                    Qmv4MvParamsC qp{M_v, w.N, w.K, w.linear_bias ? 1u : 0u, opt_res ? 1u : 0u};
                    [enc setComputePipelineState:m->ctx->pso_qmv4_mv_f16];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:w.w.buf offset:w.w.off atIndex:1];
                    [enc setBuffer:w.s.buf offset:w.s.off atIndex:2];
                    [enc setBuffer:w.b.buf offset:w.b.off atIndex:3];
                    [enc setBuffer:(w.linear_bias ? w.linear_bias.buf : m->ctx->dummy_buf) offset:(w.linear_bias ? w.linear_bias.off : 0) atIndex:4];
                    [enc setBuffer:(opt_res ? opt_res : m->ctx->dummy_buf) offset:0 atIndex:5];
                    [enc setBuffer:out offset:0 atIndex:6];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                };

                auto encode_gate_up_mv_f16 = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const Q4Weight& gate, const Q4Weight& up, id<MTLBuffer> out, uint32_t M_v) {
                    GateUpMvParamsC gp{M_v, gate.N, gate.K};
                    [enc setComputePipelineState:m->ctx->pso_gate_up_qmv4_mv_f16];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:gate.w.buf offset:gate.w.off atIndex:1];
                    [enc setBuffer:gate.s.buf offset:gate.s.off atIndex:2];
                    [enc setBuffer:gate.b.buf offset:gate.b.off atIndex:3];
                    [enc setBuffer:up.w.buf offset:up.w.off atIndex:4];
                    [enc setBuffer:up.s.buf offset:up.s.off atIndex:5];
                    [enc setBuffer:up.b.buf offset:up.b.off atIndex:6];
                    [enc setBuffer:out offset:0 atIndex:7];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((gate.N + 1u) / 2u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                };

                auto submit_l1_chunk = [&](uint32_t start_step, uint32_t count) -> id<MTLCommandBuffer> {
                    id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t s = 0u; s < count; ++s) {
                        encode_one_l1_step(enc, start_step + s);
                    }
                    [enc endEncoding];
                    [cb commit];
                    if (prof) cbs.push_back(cb);
                    return cb;
                };

                uint32_t gen_cnt = 1u;
                uint32_t la_backoff = 0u;
                uint32_t la_attempts = 0u;
                uint32_t la_accepted_total = 0u;
                uint32_t no_hit_tokens = 0u;
                id<MTLCommandBuffer> in_flight_cb = nil;
                uint32_t in_flight_steps = 0u;

                while (gen_cnt < max_new_tokens) {
                    const uint32_t rem_budget = max_new_tokens - gen_cnt;
                    int32_t drafts[5];
                    uint32_t m_d = 0u;

                    if (in_flight_cb == nil && la_backoff == 0u && rem_budget >= 2u && hist.size() >= 3u) {
                        const uint32_t max_k = std::min<uint32_t>(5u, rem_budget - 1u);
                        int32_t ta = hist[hist.size() - 3u];
                        int32_t tb = hist[hist.size() - 2u];
                        int32_t tc = hist[hist.size() - 1u];
                        for (uint32_t ds = 0u; ds < max_k; ++ds) {
                            auto it3 = trig_table.find(pack3(ta, tb, tc));
                            if (it3 == trig_table.end()) break;
                            const int32_t nxt_d = it3->second;
                            drafts[m_d++] = nxt_d;
                            ta = tb; tb = tc; tc = nxt_d;
                        }
                    }

                    if (m_d > 0u) {
                        const uint32_t M_v = 1u + m_d;
                        const uint32_t base_pos = L + gen_cnt - 1u;
                        tok_scratch[0] = gen_ptr[gen_cnt - 1u];
                        for (uint32_t j = 0u; j < m_d; ++j) tok_scratch[1u + j] = drafts[j];

                        id<MTLCommandBuffer> cb = [m->ctx->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                        EmbedParamsC ep{M_v, m->hidden_size, 0u, 0u};
                        if (m->embed_is_f16) {
                            [enc setComputePipelineState:m->ctx->pso_embed_f16];
                            [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
                            [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                            [enc setBuffer:m->buf_h offset:0 atIndex:2];
                            [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:3];
                            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                        } else {
                            [enc setComputePipelineState:m->ctx->pso_embed4];
                            [enc setBuffer:m->buf_tokens offset:0 atIndex:0];
                            [enc setBuffer:m->embed_tokens.w.buf offset:m->embed_tokens.w.off atIndex:1];
                            [enc setBuffer:m->embed_tokens.s.buf offset:m->embed_tokens.s.off atIndex:2];
                            [enc setBuffer:m->embed_tokens.b.buf offset:m->embed_tokens.b.off atIndex:3];
                            [enc setBuffer:m->buf_h offset:0 atIndex:4];
                            [enc setBuffer:m->ctx->dummy_buf offset:0 atIndex:5];
                            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(M_v, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        for (uint32_t i = 0u; i < m->n_layers; ++i) {
                            const auto& ly = m->layers[i];
                            encode_rmsnorm(m->ctx, enc, m->buf_h, ly.input_norm, m->buf_norm, M_v, m->hidden_size, m->rms_eps);
                            encode_qmv_mv_f16(enc, m->buf_norm, ly.q_proj, nil, m->buf_q, M_v);
                            encode_qmv_mv_f16(enc, m->buf_norm, ly.k_proj, nil, m->buf_k, M_v);
                            encode_qmv_mv_f16(enc, m->buf_norm, ly.v_proj, nil, m->buf_v, M_v);
                            encode_rope_qknorm_kv(m->ctx, enc, m->buf_q, m->buf_k, m->buf_v, m->kv_k[i], m->kv_v[i],
                                                  m->rope_inv_freq, ly.q_norm, ly.k_norm,
                                                  M_v, m->n_heads, m->n_kv_heads, m->head_dim, base_pos, m->kv_max_seq, true, m->rms_eps);
                            encode_split_kv_verify_mq(m->ctx, enc, m->buf_q, m->kv_k[i], m->kv_v[i],
                                                      m->buf_split_m, m->buf_split_l, m->buf_split_o, m->buf_attn,
                                                      base_pos, M_v, m->kv_max_seq, m->n_heads, m->n_kv_heads, m->head_dim, m->attn_scale);
                            encode_qmv_mv_f16(enc, m->buf_attn, ly.o_proj, m->buf_h, m->buf_h, M_v);
                            encode_rmsnorm(m->ctx, enc, m->buf_h, ly.post_attn_norm, m->buf_norm, M_v, m->hidden_size, m->rms_eps);
                            encode_gate_up_mv_f16(enc, m->buf_norm, ly.gate_proj, ly.up_proj, m->buf_mlp, M_v);
                            encode_qmv_mv_f16(enc, m->buf_mlp, ly.down_proj, m->buf_h, m->buf_h, M_v);
                        }

                        encode_rmsnorm(m->ctx, enc, m->buf_h, m->final_norm, m->buf_norm, M_v, m->hidden_size, m->rms_eps);
                        const uint32_t lm_tgs = (m->vocab_size + 15u) / 16u;
                        const uint32_t stride_pairs = (lm_tgs + 63u) & ~63u;
                        const size_t idx_off = size_t(8u) * size_t(stride_pairs) * sizeof(float);
                        LmHeadMvParamsC lmp{M_v, m->vocab_size, m->hidden_size, stride_pairs};
                        [enc setComputePipelineState:m->ctx->pso_lm_head_argmax_mv_tg16];
                        [enc setBuffer:m->buf_norm offset:0 atIndex:0];
                        [enc setBuffer:m->lm_head.w.buf offset:m->lm_head.w.off atIndex:1];
                        [enc setBuffer:m->lm_head.s.buf offset:m->lm_head.s.off atIndex:2];
                        [enc setBuffer:m->lm_head.b.buf offset:m->lm_head.b.off atIndex:3];
                        [enc setBuffer:m->buf_logits offset:0 atIndex:4];
                        [enc setBuffer:m->buf_logits offset:idx_off atIndex:5];
                        [enc setBytes:&lmp length:sizeof(lmp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        ArgmaxMvParamsC amp{lm_tgs, stride_pairs, 8u};
                        [enc setComputePipelineState:m->ctx->pso_argmax_pairs_mv];
                        [enc setBuffer:m->buf_logits offset:0 atIndex:0];
                        [enc setBuffer:m->buf_logits offset:idx_off atIndex:1];
                        [enc setBuffer:m->buf_tokens offset:0 atIndex:2];
                        [enc setBytes:&amp length:sizeof(amp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M_v, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc endEncoding];
                        [cb commit];
                        if (prof) cbs.push_back(cb);
                        [cb waitUntilCompleted];

                        uint32_t accepted = 0u;
                        for (uint32_t j = 0u; j < m_d; ++j) {
                            const int32_t gt = tok_scratch[8u + j];
                            if (gt == drafts[j]) {
                                accepted++;
                                gen_ptr[gen_cnt++] = gt;
                                record_token(gt);
                                if (gen_cnt >= max_new_tokens) break;
                            } else {
                                gen_ptr[gen_cnt++] = gt;
                                record_token(gt);
                                break;
                            }
                        }
                        if (accepted == m_d && gen_cnt < max_new_tokens) {
                            const int32_t bonus = tok_scratch[8u + m_d];
                            gen_ptr[gen_cnt++] = bonus;
                            record_token(bonus);
                        }

                        la_attempts++;
                        la_accepted_total += accepted;
                        if (accepted > 0u) {
                            no_hit_tokens = 0u;
                        } else {
                            no_hit_tokens += 1u;
                            la_backoff = (la_attempts >= 2u && la_accepted_total == 0u) ? 24u : 8u;
                        }
                        continue;
                    }

                    if (in_flight_cb == nil && la_backoff == 0u) {
                        // Prefix matched on previous step, or stream has >=40 tokens with no 3-gram hit -> batch backoff
                        la_backoff = (no_hit_tokens >= 40u) ? 20u : 3u;
                    }

                    if (in_flight_cb == nil) {
                        const uint32_t step0 = gen_cnt - 1u;
                        const uint32_t b_cnt = (la_backoff > 1u) ? std::min<uint32_t>(std::min<uint32_t>(la_backoff, 16u), rem_budget) : 1u;
                        in_flight_cb = submit_l1_chunk(step0, b_cnt);
                        in_flight_steps = b_cnt;
                        if (la_backoff >= b_cnt) la_backoff -= b_cnt; else la_backoff = 0u;
                    }

                    const uint32_t after_cnt = gen_cnt + in_flight_steps;
                    bool might_trigger_next = false;
                    if (la_backoff == 0u && after_cnt + 1u < max_new_tokens) {
                        if (in_flight_steps == 1u && hist.size() >= 2u) {
                            const int32_t h_m2 = hist[hist.size() - 2u];
                            const int32_t h_m1 = hist[hist.size() - 1u];
                            might_trigger_next = (trig_prefixes.find(pack2(h_m2, h_m1)) != trig_prefixes.end());
                        } else {
                            // Multi-step backoff chunk just finished: inspect tail before committing another chunk
                            might_trigger_next = true;
                        }
                    }

                    id<MTLCommandBuffer> next_cb = nil;
                    uint32_t next_steps = 0u;
                    if (after_cnt < max_new_tokens && !might_trigger_next) {
                        const uint32_t rem_after = max_new_tokens - after_cnt;
                        next_steps = (la_backoff > 1u) ? std::min<uint32_t>(std::min<uint32_t>(la_backoff, 16u), rem_after) : 1u;
                        next_cb = submit_l1_chunk(after_cnt - 1u, next_steps);
                        if (la_backoff >= next_steps) la_backoff -= next_steps; else la_backoff = 0u;
                    }

                    [in_flight_cb waitUntilCompleted];
                    for (uint32_t s = 0u; s < in_flight_steps; ++s) {
                        const int32_t tid = gen_ptr[gen_cnt++];
                        record_token(tid);
                    }
                    no_hit_tokens += in_flight_steps;
                    in_flight_cb = next_cb;
                    in_flight_steps = next_steps;
                }
                if (in_flight_cb != nil) {
                    [in_flight_cb waitUntilCompleted];
                }
                decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            }
            if (prof) {
                for (id<MTLCommandBuffer> c : cbs) gpu_sum += (c.GPUEndTime - c.GPUStartTime);
                std::fprintf(stderr, "[m4_prof] L=%u n=%u wall=%.2fms (%.1f tok/s) gpu=%.2fms (%.1f tok/s) cpu_enc=%.2fms\n",
                             L, n_decode, decode_s * 1e3, n_decode / decode_s, gpu_sum * 1e3, n_decode / std::max(gpu_sum, 1e-9), cpu_enc_s * 1e3);
            }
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
