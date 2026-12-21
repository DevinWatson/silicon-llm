// Zero-Extra-RAM 2+2 Bit-Plane Lossless Self-Speculation Metal 4 Kernels (`libbitplane_spec.dylib`)
// Phase 2.1 of SiliconLLM v5.0 ("Project Unified Organism"):
//   1. `m4_bitplane_split_4bit`: Losslessly splits any 4-bit MLX weight matrix W4[N, K/8] (uint32)
//      into two half-sized bit-planes W_msb[N, K/16] (top 2 bits) and W_lsb[N, K/16] (low 2 bits).
//      Exact 0 extra weight bytes: sizeof(W_msb) + sizeof(W_lsb) == sizeof(W4)!
//   2. `m4_qmv2_msb_f16`: Fast 2-bit MSB self-draft GEMV reading ONLY W_msb (50% DRAM bytes!),
//      using unbiased expectation `(4.0 * msb + 1.5) * s_w + b_w` (8 rows/TG, 0 B TG RAM).
//   3. `m4_nax_qmm4_bitplane_bm16` / `bm32`: Exact lossless 4-bit Metal 4 NAX `matmul2d` verify
//      kernel reading both W_msb and W_lsb, reconstructing `(msb << 2) | lsb` bit-identically in
//      threadgroup SRAM for parallel speculative tree verification (`100%` exact parity to W4!).
//
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -shared -Wl,-install_name,@rpath/libbitplane_spec.dylib \
//     -framework Foundation -framework Metal native/bitplane_self_spec.mm -o native/libbitplane_spec.dylib

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

static const char* kBitPlaneKernelSource = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct SplitParams {
    uint N;
    uint K_packed_u32; // K / 8
};

struct Qmv2MsbParams {
    uint N;
    uint K;
    uint has_bias;
    uint has_residual;
};

struct Qmm4BpParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint has_residual;
};

// -----------------------------------------------------------------------------
// 1. Lossless 4-Bit -> 2+2 Bit-Plane Swizzle (0 extra bytes!)
//    Input:  W4[row, 2*u], W4[row, 2*u+1] -> 16 x 4-bit nibbles (64 bits total)
//    Output: W_msb[row, u] (16 x 2-bit MSB, 32 bits)
//            W_lsb[row, u] (16 x 2-bit LSB, 32 bits)
// -----------------------------------------------------------------------------
kernel void m4_bitplane_split_4bit(
    device const uint*    w4    [[buffer(0)]],
    device uint*          w_msb [[buffer(1)]],
    device uint*          w_lsb [[buffer(2)]],
    constant SplitParams& p     [[buffer(3)]],
    uint2                 gid   [[thread_position_in_grid]]
) {
    const uint k_half = p.K_packed_u32 >> 1; // K / 16
    const uint u   = gid.x;
    const uint row = gid.y;
    if (row >= p.N || u >= k_half) return;

    const size_t src = size_t(row) * size_t(p.K_packed_u32) + size_t(u << 1);
    const uint p0 = w4[src + 0u];
    const uint p1 = w4[src + 1u];

    uint msb = 0u;
    uint lsb = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint n0 = (p0 >> (j << 2)) & 0xFu;
        const uint n1 = (p1 >> (j << 2)) & 0xFu;
        msb |= ((n0 >> 2) & 0x3u) << (j << 1);
        lsb |= (n0 & 0x3u)        << (j << 1);
        msb |= ((n1 >> 2) & 0x3u) << ((j + 8u) << 1);
        lsb |= (n1 & 0x3u)        << ((j + 8u) << 1);
    }
    const size_t dst = size_t(row) * size_t(k_half) + size_t(u);
    w_msb[dst] = msb;
    w_lsb[dst] = lsb;
}

// Fast 32-weight (2x uint32 = 64 bits of W_msb!) dot with 32 halfs (8x half4)
static inline void q2_msb_dot32_f16(
    uint2 pk_msb,
    half4 v0, half4 v1, half4 v2, half4 v3,
    half4 v4, half4 v5, half4 v6, half4 v7,
    thread float& dot_q
) {
    const uint m0 = pk_msb.x;
    const uint m1 = pk_msb.y;
    half4 d = half4(0.0h);
    d = fma(v0, half4(half(m0 & 3u), half((m0 >> 2) & 3u), half((m0 >> 4) & 3u), half((m0 >> 6) & 3u)), d);
    d = fma(v1, half4(half((m0 >> 8) & 3u), half((m0 >> 10) & 3u), half((m0 >> 12) & 3u), half((m0 >> 14) & 3u)), d);
    d = fma(v2, half4(half((m0 >> 16) & 3u), half((m0 >> 18) & 3u), half((m0 >> 20) & 3u), half((m0 >> 22) & 3u)), d);
    d = fma(v3, half4(half((m0 >> 24) & 3u), half((m0 >> 26) & 3u), half((m0 >> 28) & 3u), half((m0 >> 30) & 3u)), d);
    d = fma(v4, half4(half(m1 & 3u), half((m1 >> 2) & 3u), half((m1 >> 4) & 3u), half((m1 >> 6) & 3u)), d);
    d = fma(v5, half4(half((m1 >> 8) & 3u), half((m1 >> 10) & 3u), half((m1 >> 12) & 3u), half((m1 >> 14) & 3u)), d);
    d = fma(v6, half4(half((m1 >> 16) & 3u), half((m1 >> 18) & 3u), half((m1 >> 20) & 3u), half((m1 >> 22) & 3u)), d);
    d = fma(v7, half4(half((m1 >> 24) & 3u), half((m1 >> 26) & 3u), half((m1 >> 28) & 3u), half((m1 >> 30) & 3u)), d);
    dot_q = (float(d.x) + float(d.y)) + (float(d.z) + float(d.w));
}

// -----------------------------------------------------------------------------
// 2. Fast 2-Bit MSB Self-Draft GEMV (Reads ONLY 50% of weight bytes!)
//    Unbiased expectation: w_hat = (4 * msb + 1.5) * s_w + b_w
//                                = (4 * s_w) * msb + (b_w + 1.5 * s_w)
//    2 rows/simdgroup (8 rows/TG), 0 B threadgroup RAM -> max occupancy!
// -----------------------------------------------------------------------------
kernel void m4_qmv2_msb_f16(
    device const half*      x        [[buffer(0)]],
    device const uint*      w_msb    [[buffer(1)]],
    device const half*      scales   [[buffer(2)]],
    device const half*      biases   [[buffer(3)]],
    device const half*      opt_bias [[buffer(4)]],
    device const half*      opt_res  [[buffer(5)]],
    device half*            out      [[buffer(6)]],
    constant Qmv2MsbParams& p        [[buffer(7)]],
    uint                    simd_id  [[simdgroup_index_in_threadgroup]],
    uint                    lane_id  [[thread_index_in_simdgroup]],
    uint                    tgpig    [[threadgroup_position_in_grid]]
) {
    const uint row0 = (tgpig * 4u + simd_id) * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint K = p.K;
    const uint K_MSB    = K >> 4; // uint32s per row (16 x 2-bit)
    const uint K_QUADS  = K >> 5; // 32 weights per iter (= 1 uint2 of w_msb!)
    const uint K_GROUPS = K >> 6; // group_size = 64

    const device uint2* m0 = reinterpret_cast<const device uint2*>(w_msb + size_t(row0) * size_t(K_MSB));
    const device uint2* m1 = has1 ? reinterpret_cast<const device uint2*>(w_msb + size_t(row1) * size_t(K_MSB)) : m0;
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

        const float sc0 = float(s0[g]);
        float dq0 = 0.0f;
        q2_msb_dot32_f16(m0[u4], v0, v1, v2, v3, v4, v5, v6, v7, dq0);
        acc0 += dq0 * (4.0f * sc0) + sum_x * (float(b0[g]) + 1.5f * sc0);

        if (has1) {
            const float sc1 = float(s1[g]);
            float dq1 = 0.0f;
            q2_msb_dot32_f16(m1[u4], v0, v1, v2, v3, v4, v5, v6, v7, dq1);
            acc1 += dq1 * (4.0f * sc1) + sum_x * (float(b1[g]) + 1.5f * sc1);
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

// -----------------------------------------------------------------------------
// 3. Exact Lossless 4-Bit NAX Tree Verify QMM from (W_msb, W_lsb) Bit-Planes
//    Reconstructs `(msb << 2) | lsb` bit-identically in registers -> Bs[64, 64]
//    and runs Metal 4 `mpp::tensor_ops::matmul2d` over M=4..32 tree candidates!
// -----------------------------------------------------------------------------
template <uint BM_U>
static inline void nax_qmm4_bitplane_impl(
    device const half*    x,
    device const uint*    w_msb,
    device const uint*    w_lsb,
    device const half*    scales,
    device const half*    biases,
    device const half*    opt_bias,
    device const half*    opt_res,
    device half*          out,
    constant Qmm4BpParams& p,
    threadgroup half*     Bs,
    uint                  tid,
    uint2                 tgpig
) {
    constexpr int BM_I = int(BM_U);
    constexpr int BN_I = 64;
    constexpr int BK_I = 64;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint K_MSB    = K >> 4; // 16 x 2-bit per uint32
    const uint K_GROUPS = K >> 6; // group_size = 64 (= 4 uint32s of w_msb!)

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
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    // 128 threads: 32 rows x 4 u32 words/group (each thread unpacks 16 exact 4-bit nibbles!)
    const uint b_row0 = tid >> 2;  // 0..31
    const uint b_u0   = tid & 3u;  // 0..3 (each word = 16 weights!)

    for (uint g = 0u; g < K_GROUPS; ++g) {
        const uint k_off = g << 6;
        const uint k_m32 = g << 2; // 4 uint32s per 64-weight group
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint br = b_row0 + rr * 32u;
            const uint n_idx = col_base + br;
            threadgroup half4* Bs4 = reinterpret_cast<threadgroup half4*>(Bs + br * BK + (b_u0 << 4));
            if (n_idx < N) {
                const size_t si = size_t(n_idx) * size_t(K_GROUPS) + size_t(g);
                const size_t wi = size_t(n_idx) * size_t(K_MSB) + size_t(k_m32 + b_u0);
                const half4 sc = half4(scales[si]);
                const half4 bi = half4(biases[si]);
                const uint pm = w_msb[wi];
                const uint pl = w_lsb[wi];
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    const uint sh = q << 3;
                    const uint v0 = (((pm >> (sh + 0u)) & 3u) << 2) | ((pl >> (sh + 0u)) & 3u);
                    const uint v1 = (((pm >> (sh + 2u)) & 3u) << 2) | ((pl >> (sh + 2u)) & 3u);
                    const uint v2 = (((pm >> (sh + 4u)) & 3u) << 2) | ((pl >> (sh + 4u)) & 3u);
                    const uint v3 = (((pm >> (sh + 6u)) & 3u) << 2) | ((pl >> (sh + 6u)) & 3u);
                    Bs4[q] = fma(half4(half(v0), half(v1), half(v2), half(v3)), sc, bi);
                }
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
            float v = acc[i];
            if (p.has_bias || p.has_residual) {
                auto coord = acc.get_multidimensional_index(i);
                const uint c = col_base + uint(coord[0]);
                const uint r = m_start + uint(coord[1]);
                if (c < N && r < M) {
                    if (p.has_bias)     v += float(opt_bias[c]);
                    if (p.has_residual) v += float(opt_res[size_t(r) * size_t(N) + size_t(c)]);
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

kernel void m4_nax_qmm4_bitplane_bm16(
    device const half*     x        [[buffer(0)]],
    device const uint*     w_msb    [[buffer(1)]],
    device const uint*     w_lsb    [[buffer(2)]],
    device const half*     scales   [[buffer(3)]],
    device const half*     biases   [[buffer(4)]],
    device const half*     opt_bias [[buffer(5)]],
    device const half*     opt_res  [[buffer(6)]],
    device half*           out      [[buffer(7)]],
    constant Qmm4BpParams& p        [[buffer(8)]],
    uint3                  tid3     [[thread_position_in_threadgroup]],
    uint3                  tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[64u * 64u];
    nax_qmm4_bitplane_impl<16u>(x, w_msb, w_lsb, scales, biases, opt_bias, opt_res, out, p, Bs, tid3.x, tgpig3.xy);
}

kernel void m4_nax_qmm4_bitplane_bm32(
    device const half*     x        [[buffer(0)]],
    device const uint*     w_msb    [[buffer(1)]],
    device const uint*     w_lsb    [[buffer(2)]],
    device const half*     scales   [[buffer(3)]],
    device const half*     biases   [[buffer(4)]],
    device const half*     opt_bias [[buffer(5)]],
    device const half*     opt_res  [[buffer(6)]],
    device half*           out      [[buffer(7)]],
    constant Qmm4BpParams& p        [[buffer(8)]],
    uint3                  tid3     [[thread_position_in_threadgroup]],
    uint3                  tgpig3   [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[64u * 64u];
    nax_qmm4_bitplane_impl<32u>(x, w_msb, w_lsb, scales, biases, opt_bias, opt_res, out, p, Bs, tid3.x, tgpig3.xy);
}
)METAL";

struct BitPlaneCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_split = nil;
    id<MTLComputePipelineState> pso_qmv2_msb = nil;
    id<MTLComputePipelineState> pso_qmm4_bp16 = nil;
    id<MTLComputePipelineState> pso_qmm4_bp32 = nil;
    id<MTLBuffer> dummy = nil;
    std::string last_error;

    id<MTLComputePipelineState> make_pso(NSString* name) {
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) { last_error = std::string("Missing fn: ") + [name UTF8String]; return nil; }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) last_error = err ? [[err localizedDescription] UTF8String] : "pso err";
        return pso;
    }

    bool init() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) return false;
            queue = [device newCommandQueue];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 26.0, *)) opts.languageVersion = MTLLanguageVersion4_0;
            if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
            NSError* err = nil;
            library = [device newLibraryWithSource:[NSString stringWithUTF8String:kBitPlaneKernelSource]
                                           options:opts
                                             error:&err];
            if (!library) {
                last_error = err ? [[err localizedDescription] UTF8String] : "compile failed";
                return false;
            }
            pso_split     = make_pso(@"m4_bitplane_split_4bit");
            pso_qmv2_msb  = make_pso(@"m4_qmv2_msb_f16");
            pso_qmm4_bp16 = make_pso(@"m4_nax_qmm4_bitplane_bm16");
            pso_qmm4_bp32 = make_pso(@"m4_nax_qmm4_bitplane_bm32");
            dummy = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
            return pso_split && pso_qmv2_msb && pso_qmm4_bp16 && pso_qmm4_bp32;
        }
    }
};

struct SplitParamsC { uint32_t N, K_packed_u32; };
struct Qmv2MsbParamsC { uint32_t N, K, has_bias, has_residual; };
struct Qmm4BpParamsC { uint32_t M, N, K, has_bias, has_residual; };

} // anonymous namespace

extern "C" {

void* bitplane_ctx_create(void) {
    auto* c = new BitPlaneCtx();
    if (!c->init()) {
        std::fprintf(stderr, "[bitplane_spec] init failed: %s\n", c->last_error.c_str());
        delete c;
        return nullptr;
    }
    return c;
}

void bitplane_ctx_destroy(void* handle) {
    delete static_cast<BitPlaneCtx*>(handle);
}

int bitplane_split_4bit(
    void* handle,
    const uint32_t* w4_in,
    uint32_t* w_msb_out,
    uint32_t* w_lsb_out,
    uint32_t N,
    uint32_t K
) {
    auto* c = static_cast<BitPlaneCtx*>(handle);
    if (!c || !w4_in || !w_msb_out || !w_lsb_out || (K % 64u) != 0u) return -1;
    @autoreleasepool {
        const uint32_t kp = K >> 3;
        const uint32_t kh = K >> 4;
        const size_t in_bytes = size_t(N) * kp * 4u;
        const size_t half_bytes = size_t(N) * kh * 4u;
        id<MTLBuffer> bin = [c->device newBufferWithBytes:w4_in length:in_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bm  = [c->device newBufferWithLength:half_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bl  = [c->device newBufferWithLength:half_bytes options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        SplitParamsC sp{N, kp};
        [enc setComputePipelineState:c->pso_split];
        [enc setBuffer:bin offset:0 atIndex:0];
        [enc setBuffer:bm offset:0 atIndex:1];
        [enc setBuffer:bl offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(kh, N, 1) threadsPerThreadgroup:MTLSizeMake(std::min(kh, 32u), 4, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::memcpy(w_msb_out, [bm contents], half_bytes);
        std::memcpy(w_lsb_out, [bl contents], half_bytes);
        return 0;
    }
}

double bitplane_run_qmv2_msb(
    void* handle,
    const void* x_f16,
    const void* w_msb_u32,
    const void* s_f16,
    const void* b_f16,
    const void* opt_bias_f16,
    const void* opt_res_f16,
    void* out_f16,
    uint32_t N,
    uint32_t K,
    int iters,
    int warmup
) {
    auto* c = static_cast<BitPlaneCtx*>(handle);
    if (!c) return -1.0;
    @autoreleasepool {
        id<MTLBuffer> bx = [c->device newBufferWithBytes:x_f16 length:size_t(K) * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bm = [c->device newBufferWithBytes:w_msb_u32 length:size_t(N) * (K >> 4) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [c->device newBufferWithBytes:s_f16 length:size_t(N) * (K >> 6) * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [c->device newBufferWithBytes:b_f16 length:size_t(N) * (K >> 6) * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> blb = opt_bias_f16 ? [c->device newBufferWithBytes:opt_bias_f16 length:size_t(N) * 2 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> br  = opt_res_f16  ? [c->device newBufferWithBytes:opt_res_f16  length:size_t(N) * 2 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bo  = [c->device newBufferWithLength:size_t(N) * 2 options:MTLResourceStorageModeShared];

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Qmv2MsbParamsC qp{N, K, blb ? 1u : 0u, br ? 1u : 0u};
            [enc setComputePipelineState:c->pso_qmv2_msb];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bm offset:0 atIndex:1];
            [enc setBuffer:bs offset:0 atIndex:2];
            [enc setBuffer:bb offset:0 atIndex:3];
            [enc setBuffer:(blb ? blb : c->dummy) offset:0 atIndex:4];
            [enc setBuffer:(br  ? br  : c->dummy) offset:0 atIndex:5];
            [enc setBuffer:bo offset:0 atIndex:6];
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();
        if (out_f16) std::memcpy(out_f16, [bo contents], size_t(N) * 2);
        return std::chrono::duration<double>(t1 - t0).count() / std::max(iters, 1);
    }
}

double bitplane_run_nax_verify(
    void* handle,
    const void* x_f16,
    const void* w_msb_u32,
    const void* w_lsb_u32,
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
    auto* c = static_cast<BitPlaneCtx*>(handle);
    if (!c) return -1.0;
    @autoreleasepool {
        id<MTLBuffer> bx = [c->device newBufferWithBytes:x_f16 length:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bm = [c->device newBufferWithBytes:w_msb_u32 length:size_t(N) * (K >> 4) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bl = [c->device newBufferWithBytes:w_lsb_u32 length:size_t(N) * (K >> 4) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [c->device newBufferWithBytes:s_f16 length:size_t(N) * (K >> 6) * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [c->device newBufferWithBytes:b_f16 length:size_t(N) * (K >> 6) * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> blb = opt_bias_f16 ? [c->device newBufferWithBytes:opt_bias_f16 length:size_t(N) * 2 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> br  = opt_res_f16  ? [c->device newBufferWithBytes:opt_res_f16  length:size_t(M) * N * 2 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bo  = [c->device newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];

        const uint32_t bm_sz = (M <= 16u) ? 16u : 32u;
        id<MTLComputePipelineState> pso = (bm_sz == 16u) ? c->pso_qmm4_bp16 : c->pso_qmm4_bp32;
        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Qmm4BpParamsC qp{M, N, K, blb ? 1u : 0u, br ? 1u : 0u};
            [enc setComputePipelineState:pso];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bm offset:0 atIndex:1];
            [enc setBuffer:bl offset:0 atIndex:2];
            [enc setBuffer:bs offset:0 atIndex:3];
            [enc setBuffer:bb offset:0 atIndex:4];
            [enc setBuffer:(blb ? blb : c->dummy) offset:0 atIndex:5];
            [enc setBuffer:(br  ? br  : c->dummy) offset:0 atIndex:6];
            [enc setBuffer:bo offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm_sz - 1u) / bm_sz, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        for (int i = 0; i < warmup; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();
        if (out_f16) std::memcpy(out_f16, [bo contents], size_t(M) * N * 2);
        return std::chrono::duration<double>(t1 - t0).count() / std::max(iters, 1);
    }
}

} // extern "C"
