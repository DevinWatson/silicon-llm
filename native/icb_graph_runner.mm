// Metal 4 Indirect Command Buffer (ICB) Graph Runner & 2027 Post-AR Kernels
// Compiles to `native/libicb_graph_runner.dylib`:
//   clang++ -O3 -std=c++20 -fobjc-arc -shared \
//     -Wl,-install_name,@rpath/libicb_graph_runner.dylib \
//     -framework Foundation -framework Metal \
//     icb_graph_runner.mm -o libicb_graph_runner.dylib
//
// Features:
//   1. Genuine Metal 4 `MTLIndirectCommandBuffer` (`MTLIndirectCommandTypeConcurrentDispatch`)
//      trace-once graph encoder & replayer (`icb_graph_create` / `icb_graph_add_op` /
//      `icb_graph_encode_icb` / `icb_graph_execute` / `icb_graph_destroy`).
//   2. Specialized Metal 4 MSL 4.0 compute kernels:
//      - `m4_fwht_rotate_x` + `m4_ternary_fwht_gemv` (register `simd_shuffle_xor` FWHT +
//        2-bit `{-1, 0, +1}` zero-multiply bitmap GEMV via `simd_sum`)
//      - `m4_ternary_int8_nax_qmm` (MSL 4.0 `mpp::tensor_ops::matmul2d` INT8xINT8->INT32
//        M5 NAX prefill kernel for M >= 16!)
//      - `m4_diffusion_block_unmask` (Block-diffusion M=32..128 confidence-threshold unmasking +
//        block-causal KV attention mask builder + converged-prefix computation for DStreamer)
//      - `m4_loop_core_step` (SLC-pinned R-iteration looped core inside ONE Metal encoder with
//        native `loopres.{A_q, B_q}` low-rank residual injection + r=1 draft capture for LoopFill)
//      - `m4_ssm_deltanet_step` (Fused Mamba-2 SSD / GatedDeltaNet chunked recurrent scan in
//        SIMD registers across arbitrary T tokens in ONE dispatch)
//      - Canonical IR primitives (`m4_residual_add`, `m4_swiglu`, `m4_rmsnorm`) for ICB graphs.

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
// Embedded MSL 4.0 Metal Compute Shader Library
// =============================================================================
static const char* kICBMetal4Source = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// -----------------------------------------------------------------------------
// Parameter Structs
// -----------------------------------------------------------------------------
struct FwhtParams {
    uint M;
    uint K;
    uint block_size;
    uint use_signs;
    float inv_sqrt_b;
};

struct TernaryGemvParams {
    uint M;
    uint N;
    uint K;
    uint group_size; // 128
};

struct TernaryNaxParams {
    uint M;
    uint N;
    uint K;
    uint group_size; // 128
};

struct DiffusionUnmaskParams {
    uint B_blk;
    uint V;
    int  mask_id;
    uint min_unmask;
    float tau;
};

struct DiffusionMaskParams {
    uint prefix_len;
    uint B_blk;
};

struct SsmDeltaNetParams {
    uint B;
    uint T;
    uint H;
    uint D_k;
    uint D_v;
    uint mode; // 0 = GatedDeltaNet, 1 = Mamba-2 SSD
};

struct LoopNormParams {
    uint M;
    uint D;
    float eps;
};

struct LoopMatmulParams {
    uint M;
    uint N;
    uint K;
    uint act_silu;
    uint add_residual;
    float alpha;
};

struct ElemParams {
    uint count;
};

// -----------------------------------------------------------------------------
// 1. Register simd_shuffle_xor Normalized Sylvester Walsh-Hadamard Transform
//    Supports block_size in {32, 64, 128, 256, 512, 1024} with optional signs!
// -----------------------------------------------------------------------------
kernel void m4_fwht_rotate_x(
    device const float*   x_in   [[buffer(0)]],
    device const float*   signs  [[buffer(1)]],
    device float*         x_out  [[buffer(2)]],
    constant FwhtParams&  p      [[buffer(3)]],
    uint                  tid    [[thread_position_in_threadgroup]],
    uint                  tgpig  [[threadgroup_position_in_grid]]
) {
    const uint blocks_per_row = p.K / p.block_size;
    const uint row = tgpig / blocks_per_row;
    const uint blk = tgpig % blocks_per_row;
    if (row >= p.M) return;

    const uint base = row * p.K + blk * p.block_size;
    const uint sbase = blk * p.block_size;
    const uint B = p.block_size;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;

    // Fast pure-register path for B <= 128 (4 elements/lane on 1 simdgroup of 32 threads)
    if (B <= 128u) {
        if (tid >= 32u) return;
        const uint elems = B >> 5; // 1, 2, or 4
        float v[4];
        for (uint e = 0u; e < elems; ++e) {
            uint idx = e * 32u + lane;
            float val = x_in[base + idx];
            if (p.use_signs != 0u) val *= signs[sbase + idx];
            v[e] = val;
        }
        // 5 intra-simdgroup butterfly stages (distances 1, 2, 4, 8, 16)
        #pragma unroll
        for (uint dist = 1u; dist < 32u; dist <<= 1u) {
            bool hi = ((lane & dist) != 0u);
            for (uint e = 0u; e < elems; ++e) {
                float partner = simd_shuffle_xor(v[e], ushort(dist));
                v[e] = hi ? (partner - v[e]) : (v[e] + partner);
            }
        }
        // Remaining local stages for B=64 (1 stage) and B=128 (2 stages)
        if (elems >= 2u) {
            float a0 = v[0], a1 = v[1];
            v[0] = a0 + a1; v[1] = a0 - a1;
            if (elems == 4u) {
                float b0 = v[2], b1 = v[3];
                v[2] = b0 + b1; v[3] = b0 - b1;
                float c0 = v[0], c2 = v[2];
                float c1 = v[1], c3 = v[3];
                v[0] = c0 + c2; v[2] = c0 - c2;
                v[1] = c1 + c3; v[3] = c1 - c3;
            }
        }
        for (uint e = 0u; e < elems; ++e) {
            x_out[base + e * 32u + lane] = v[e] * p.inv_sqrt_b;
        }
        return;
    }

    // General threadgroup path for B in {256, 512, 1024} (uses 128 threads, 4 simdgroups)
    threadgroup float smem[1024];
    for (uint i = tid; i < B; i += 128u) {
        float val = x_in[base + i];
        if (p.use_signs != 0u) val *= signs[sbase + i];
        smem[i] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1..5 inside SIMD registers per 32-element chunk
    for (uint chunk = sg; chunk < (B >> 5); chunk += 4u) {
        uint idx = chunk * 32u + lane;
        float val = smem[idx];
        #pragma unroll
        for (uint dist = 1u; dist < 32u; dist <<= 1u) {
            bool hi = ((lane & dist) != 0u);
            float partner = simd_shuffle_xor(val, ushort(dist));
            val = hi ? (partner - val) : (val + partner);
        }
        smem[idx] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Upper stages (stride 32, 64, 128, 256, 512)
    for (uint stride = 32u; stride < B; stride <<= 1u) {
        const uint half_pairs = B >> 1u;
        for (uint pair = tid; pair < half_pairs; pair += 128u) {
            const uint block_id = pair / stride;
            const uint offset   = pair % stride;
            const uint i0 = block_id * (stride << 1u) + offset;
            const uint i1 = i0 + stride;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < B; i += 128u) {
        x_out[base + i] = smem[i] * p.inv_sqrt_b;
    }
}

// -----------------------------------------------------------------------------
// 2. Zero-Multiply 2-Bit Ternary {-1, 0, +1} Bitmap GEMV (`m4_ternary_fwht_gemv`)
//    Weights: pos_mask[N, K/32], neg_mask[N, K/32], scales[N, K/128] (fp16)
//    Zero float multiplications per weight! Pure bit-mask conditional add/sub + simd_sum!
//    4 simdgroups (128 threads) = 4 output rows per threadgroup.
// -----------------------------------------------------------------------------
kernel void m4_ternary_fwht_gemv(
    device const float*        x_rot    [[buffer(0)]],
    device const uint*         pos_mask [[buffer(1)]],
    device const uint*         neg_mask [[buffer(2)]],
    device const half*         scales   [[buffer(3)]],
    device float*              y_out    [[buffer(4)]],
    constant TernaryGemvParams& p       [[buffer(5)]],
    uint2                      tid2     [[thread_position_in_threadgroup]],
    uint2                      tgpig    [[threadgroup_position_in_grid]]
) {
    const uint tid  = tid2.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;
    const uint row_n = tgpig.x * 4u + sg;
    const uint m_idx = tgpig.y;
    if (row_n >= p.N || m_idx >= p.M) return;

    const uint n_groups = p.K >> 7; // K / 128
    const uint n_words  = p.K >> 5; // K / 32
    const device float* x_row = x_rot + size_t(m_idx) * size_t(p.K);
    const device uint*  pm_row = pos_mask + size_t(row_n) * size_t(n_words);
    const device uint*  nm_row = neg_mask + size_t(row_n) * size_t(n_words);
    const device half*  sc_row = scales   + size_t(row_n) * size_t(n_groups);

    float total = 0.0f;
    const uint bit_mask = 1u << lane;

    for (uint g = 0u; g < n_groups; ++g) {
        const uint w_base = g << 2;
        const uint k_base = g << 7;
        float g_acc = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const uint pm = pm_row[w_base + w];
            const uint nm = nm_row[w_base + w];
            const float xv = x_row[k_base + (w << 5) + lane];
            // Zero multiply! Pure ternary add/subtract selected by pos/neg bitmaps
            if (pm & bit_mask) {
                g_acc += xv;
            } else if (nm & bit_mask) {
                g_acc -= xv;
            }
        }
        float g_sum = simd_sum(g_acc);
        total += g_sum * float(sc_row[g]);
    }

    if (lane == 0u) {
        y_out[size_t(m_idx) * size_t(p.N) + size_t(row_n)] = total;
    }
}

// -----------------------------------------------------------------------------
// 3. Ternary INT8 x INT8 -> INT32 M5 NAX Prefill Kernel (`m4_ternary_int8_nax_qmm`)
//    Uses MSL 4.0 `mpp::tensor_ops::matmul2d` with `int8_t` inputs & `int32_t` accumulator!
//    Quantizes rotated X[M, K] per-128 group to int8, unpacks ternary bitmaps to int8 {-1,0,+1}
//    in threadgroup SRAM, executes M5 NAX INT8 matmul2d, and rescales per 128-elem group.
// -----------------------------------------------------------------------------
kernel void m4_quantize_x_i8_g128(
    device const float* x_in      [[buffer(0)]],
    device int8_t*      x_q       [[buffer(1)]],
    device float*       x_scales  [[buffer(2)]],
    constant TernaryNaxParams& p  [[buffer(3)]],
    uint2               tid2      [[thread_position_in_threadgroup]],
    uint2               tgpig     [[threadgroup_position_in_grid]]
) {
    const uint tid   = tid2.x;
    const uint m_idx = tgpig.y;
    const uint g     = tgpig.x;
    const uint n_groups = p.K >> 7;
    if (m_idx >= p.M || g >= n_groups) return;
    const uint lane = tid & 31u;
    if (tid >= 32u) return;

    const size_t base = size_t(m_idx) * size_t(p.K) + size_t(g << 7);
    float v[4];
    float local_max = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = x_in[base + i * 32u + lane];
        local_max = fmax(local_max, fabs(v[i]));
    }
    float amax = simd_max(local_max);
    float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) {
        x_scales[size_t(m_idx) * size_t(n_groups) + size_t(g)] = scale;
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        int q = int(rint(v[i] * inv_s));
        q = clamp(q, -127, 127);
        x_q[base + i * 32u + lane] = int8_t(q);
    }
}

kernel void m4_ternary_int8_nax_qmm(
    device const int8_t*       x_q      [[buffer(0)]],
    device const float*        x_scales [[buffer(1)]],
    device const uint*         pos_mask [[buffer(2)]],
    device const uint*         neg_mask [[buffer(3)]],
    device const half*         w_scales [[buffer(4)]],
    device float*              y_out    [[buffer(5)]],
    constant TernaryNaxParams& p        [[buffer(6)]],
    uint2                      tid2     [[thread_position_in_threadgroup]],
    uint2                      tgpig    [[threadgroup_position_in_grid]]
) {
    const uint tid = tid2.x;
    constexpr int BM_I = 32;
    constexpr int BN_I = 64;
    constexpr int BK_I = 64;
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    const uint col_base = tgpig.x * BN;
    const uint m_start  = tgpig.y * BM;
    if (m_start >= p.M || col_base >= p.N) return;
    const uint m_len = min(BM, p.M - m_start);

    const uint n_words  = p.K >> 5;
    const uint n_groups = p.K >> 7;

    threadgroup int8_t Bs[BN * BK];      // 4 KB
    threadgroup int32_t TileI32[BM * BN]; // 8 KB
    threadgroup float AccF32[BM * BN];    // 8 KB

    for (uint i = tid; i < BM * BN; i += 128u) {
        AccF32[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_q), dextents<int32_t, 2>(int32_t(p.K), int32_t(m_start + m_len)));
    auto tB = tensor<threadgroup int8_t, extents<int32_t, BK_I, BN_I>, tensor_inline>(
        Bs, extents<int32_t, BK_I, BN_I>());
    auto tTile = tensor<threadgroup int32_t, extents<int32_t, BN_I, BM_I>, tensor_inline>(
        TileI32, extents<int32_t, BN_I, BM_I>());

    constexpr auto desc = matmul2d_descriptor(
        BM_I, BN_I, BK_I,
        false, // transpose_left
        true,  // transpose_right
        false, // relaxed_precision
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sX0 = tX.slice(0, int32_t(m_start));

    for (uint g = 0u; g < n_groups; ++g) {
        auto acc_i32 = op.template get_destination_cooperative_tensor<decltype(sX0), decltype(tB), int32_t>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_i32.get_capacity(); ++i) {
            if (acc_i32.is_valid_element(i)) acc_i32[i] = 0;
        }

        // Two K=64 sub-tiles make up one 128-element scale group!
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k_off = (g << 7) + (sub << 6);
            const uint w0_idx = (g << 2) + (sub << 1);
            // 128 threads unpack 64 rows x 64 ternary weights into Bs[64][64] (each thread unpacks 32 weights)
            const uint br = tid >> 1;          // 0..63
            const uint w_half = tid & 1u;      // 0 or 1 (32 weights each)
            const uint n_idx = col_base + br;
            uint pm = 0u, nm = 0u;
            if (n_idx < p.N) {
                const size_t wi = size_t(n_idx) * size_t(n_words) + size_t(w0_idx + w_half);
                pm = pos_mask[wi];
                nm = neg_mask[wi];
            }
            threadgroup int8_t* dst_b = Bs + br * BK + w_half * 32u;
            #pragma unroll
            for (uint bit = 0u; bit < 32u; ++bit) {
                int8_t tv = ((pm >> bit) & 1u) ? int8_t(1) : (((nm >> bit) & 1u) ? int8_t(-1) : int8_t(0));
                dst_b[bit] = tv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sX = tX.slice(int32_t(k_off), int32_t(m_start));
            op.run(sX, tB, acc_i32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Rescale INT32 group tile into FP32 accumulator
        acc_i32.store(tTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < m_len * BN; idx += 128u) {
            const uint r = idx / BN;
            const uint c = idx % BN;
            const uint n_idx = col_base + c;
            if (n_idx < p.N) {
                const float sx = x_scales[size_t(m_start + r) * size_t(n_groups) + size_t(g)];
                const float sw = float(w_scales[size_t(n_idx) * size_t(n_groups) + size_t(g)]);
                AccF32[idx] += float(TileI32[idx]) * sx * sw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < m_len * BN; idx += 128u) {
        const uint r = idx / BN;
        const uint c = idx % BN;
        const uint n_idx = col_base + c;
        if (n_idx < p.N) {
            y_out[size_t(m_start + r) * size_t(p.N) + size_t(n_idx)] = AccF32[idx];
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Block-Diffusion Parallel Confidence Unmasker (`m4_diffusion_block_unmask`)
//    Stage A: per-token parallel argmax + calibrated softmax confidence over vocab V
//    Stage B: threshold unmasking + guaranteed min_unmask top-confidence fallback +
//             converged prefix length detection (DStreamer arXiv:2612.04814)
// -----------------------------------------------------------------------------
kernel void m4_diffusion_token_conf(
    device const float*           logits    [[buffer(0)]],
    device int*                   pred_ids  [[buffer(1)]],
    device float*                 pred_conf [[buffer(2)]],
    constant DiffusionUnmaskParams& p       [[buffer(3)]],
    uint                          tid       [[thread_position_in_threadgroup]],
    uint                          m_idx     [[threadgroup_position_in_grid]]
) {
    if (m_idx >= p.B_blk) return;
    const device float* row = logits + size_t(m_idx) * size_t(p.V);

    // Pass 1: find max logit & argmax
    float local_max = -INFINITY;
    int   local_arg = 0;
    for (uint v = tid; v < p.V; v += 128u) {
        float val = row[v];
        if (val > local_max) {
            local_max = val;
            local_arg = int(v);
        }
    }

    threadgroup float sh_max[128];
    threadgroup int   sh_arg[128];
    sh_max[tid] = local_max;
    sh_arg[tid] = local_arg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (sh_max[tid + s] > sh_max[tid] ||
                (sh_max[tid + s] == sh_max[tid] && sh_arg[tid + s] < sh_arg[tid])) {
                sh_max[tid] = sh_max[tid + s];
                sh_arg[tid] = sh_arg[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float row_max = sh_max[0];
    const int   row_arg = sh_arg[0];

    // Pass 2: sum exp(x - row_max) for calibrated top-1 probability
    float local_sum = 0.0f;
    for (uint v = tid; v < p.V; v += 128u) {
        local_sum += exp(row[v] - row_max);
    }
    sh_max[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) sh_max[tid] += sh_max[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        pred_ids[m_idx] = row_arg;
        pred_conf[m_idx] = 1.0f / max(sh_max[0], 1e-12f);
    }
}

kernel void m4_diffusion_apply_unmask(
    device int*                     tokens          [[buffer(0)]],
    device const int*               pred_ids        [[buffer(1)]],
    device const float*             pred_conf       [[buffer(2)]],
    device uint*                    out_stats       [[buffer(3)]], // [0]=n_unmasked, [1]=n_remaining_masked, [2]=converged_prefix
    constant DiffusionUnmaskParams& p               [[buffer(4)]],
    uint                            tid             [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint n_unmasked = 0u;
    uint n_masked_before = 0u;
    bool unmasked_now[128];

    for (uint i = 0u; i < p.B_blk && i < 128u; ++i) {
        unmasked_now[i] = false;
        if (tokens[i] == p.mask_id) {
            n_masked_before++;
            if (pred_conf[i] >= p.tau) {
                tokens[i] = pred_ids[i];
                unmasked_now[i] = true;
                n_unmasked++;
            }
        }
    }

    // Guarantee progress: unmask highest-confidence remaining masked tokens up to min_unmask
    while (n_unmasked < p.min_unmask && n_unmasked < n_masked_before) {
        int best_i = -1;
        float best_c = -1.0f;
        for (uint i = 0u; i < p.B_blk && i < 128u; ++i) {
            if (tokens[i] == p.mask_id && pred_conf[i] > best_c) {
                best_c = pred_conf[i];
                best_i = int(i);
            }
        }
        if (best_i < 0) break;
        tokens[best_i] = pred_ids[best_i];
        n_unmasked++;
    }

    uint remaining = 0u;
    uint conv_prefix = 0u;
    bool prefix_open = true;
    for (uint i = 0u; i < p.B_blk && i < 128u; ++i) {
        if (tokens[i] == p.mask_id) {
            remaining++;
            prefix_open = false;
        } else if (prefix_open) {
            conv_prefix++;
        }
    }
    out_stats[0] = n_unmasked;
    out_stats[1] = remaining;
    out_stats[2] = conv_prefix;
}

kernel void m4_diffusion_block_causal_mask(
    device float*                 mask_out [[buffer(0)]],
    constant DiffusionMaskParams& p        [[buffer(1)]],
    uint2                         gid      [[thread_position_in_grid]]
) {
    const uint total_k = p.prefix_len + p.B_blk;
    if (gid.y >= p.B_blk || gid.x >= total_k) return;
    // All prefix tokens [0..prefix_len-1] AND all tokens inside current block [prefix_len..total_k-1]
    // are mutually visible (block-causal attention mask: 0.0f allowed, -1e9f masked).
    mask_out[gid.y * total_k + gid.x] = 0.0f;
}

// -----------------------------------------------------------------------------
// 5. Fused Mamba-2 SSD / GatedDeltaNet Chunked Recurrent Scan (`m4_ssm_deltanet_step`)
//    1 simdgroup (32 lanes) per (b, h, dv) row of recurrent state S[B, H, D_v, D_k].
//    Executes all T steps sequentially with S pinned in SIMD registers in ONE dispatch!
// -----------------------------------------------------------------------------
kernel void m4_ssm_deltanet_step(
    device const float*       q       [[buffer(0)]], // [B, T, H, D_k]
    device const float*       k       [[buffer(1)]], // [B, T, H, D_k]
    device const float*       v       [[buffer(2)]], // [B, T, H, D_v]
    device const float*       alpha   [[buffer(3)]], // [B, T, H]
    device const float*       beta    [[buffer(4)]], // [B, T, H]
    device float*             state   [[buffer(5)]], // [B, H, D_v, D_k] (in-place)
    device float*             out     [[buffer(6)]], // [B, T, H, D_v]
    constant SsmDeltaNetParams& p     [[buffer(7)]],
    uint2                     tid2    [[thread_position_in_threadgroup]],
    uint2                     tgpig   [[threadgroup_position_in_grid]]
) {
    const uint tid  = tid2.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;
    const uint idx_hdv = tgpig.x * 4u + sg;
    const uint b = tgpig.y;
    if (b >= p.B || idx_hdv >= p.H * p.D_v) return;

    const uint h  = idx_hdv / p.D_v;
    const uint dv = idx_hdv % p.D_v;
    const uint vec = p.D_k >> 5; // D_k / 32 (up to 8 -> D_k <= 256)
    const size_t s_base = (size_t(b) * size_t(p.H) * size_t(p.D_v) + size_t(idx_hdv)) * size_t(p.D_k);

    float s_reg[8];
    for (uint c = 0u; c < vec; ++c) {
        s_reg[c] = state[s_base + c * 32u + lane];
    }

    for (uint t = 0u; t < p.T; ++t) {
        const size_t qk_base = ((size_t(b) * size_t(p.T) + size_t(t)) * size_t(p.H) + size_t(h)) * size_t(p.D_k);
        const size_t v_idx   = ((size_t(b) * size_t(p.T) + size_t(t)) * size_t(p.H) + size_t(h)) * size_t(p.D_v) + size_t(dv);
        const size_t g_idx   = (size_t(b) * size_t(p.T) + size_t(t)) * size_t(p.H) + size_t(h);

        const float a_t = alpha[g_idx];
        const float b_t = beta[g_idx];
        const float v_t = v[v_idx];

        float kv[8];
        float dot_sk = 0.0f;
        for (uint c = 0u; c < vec; ++c) {
            kv[c] = k[qk_base + c * 32u + lane];
            dot_sk += s_reg[c] * kv[c];
        }
        float pred_v = simd_sum(dot_sk);
        float delta  = (p.mode == 0u) ? (b_t * (v_t - pred_v)) : (b_t * v_t);

        float dot_sq = 0.0f;
        for (uint c = 0u; c < vec; ++c) {
            s_reg[c] = a_t * s_reg[c] + delta * kv[c];
            float qv = q[qk_base + c * 32u + lane];
            dot_sq += s_reg[c] * qv;
        }
        float y_val = simd_sum(dot_sq);
        if (lane == 0u) {
            out[v_idx] = y_val;
        }
    }

    for (uint c = 0u; c < vec; ++c) {
        state[s_base + c * 32u + lane] = s_reg[c];
    }
}

// -----------------------------------------------------------------------------
// 6. SLC-Pinned Looped Core & Canonical IR Primitives (RMSNorm, Low-Rank LoopRes,
//    Residual Add, SwiGLU) — all ICB-compatible!
// -----------------------------------------------------------------------------
kernel void m4_rmsnorm_f32(
    device const float*    x    [[buffer(0)]],
    device const float*    w    [[buffer(1)]],
    device float*          y    [[buffer(2)]],
    constant LoopNormParams& p  [[buffer(3)]],
    uint                   tid  [[thread_position_in_threadgroup]],
    uint                   row  [[threadgroup_position_in_grid]]
) {
    if (row >= p.M) return;
    const device float* xr = x + size_t(row) * size_t(p.D);
    device float*       yr = y + size_t(row) * size_t(p.D);

    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 128u) {
        float v = xr[i];
        ss += v * v;
    }
    threadgroup float sh[128];
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_rms = rsqrt(sh[0] / float(p.D) + p.eps);
    for (uint i = tid; i < p.D; i += 128u) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

kernel void m4_loop_linear_f32(
    device const float*      x       [[buffer(0)]], // [M, K]
    device const float*      w       [[buffer(1)]], // [N, K]
    device const float*      res_in  [[buffer(2)]], // [M, N] (optional)
    device float*            y       [[buffer(3)]], // [M, N]
    constant LoopMatmulParams& p     [[buffer(4)]],
    uint2                    tid2    [[thread_position_in_threadgroup]],
    uint2                    tgpig   [[threadgroup_position_in_grid]]
) {
    const uint tid   = tid2.x;
    const uint lane  = tid & 31u;
    const uint sg    = tid >> 5;
    const uint n_idx = tgpig.x * 4u + sg;
    const uint m_idx = tgpig.y;
    if (m_idx >= p.M || n_idx >= p.N) return;

    const device float* xr = x + size_t(m_idx) * size_t(p.K);
    const device float* wr = w + size_t(n_idx) * size_t(p.K);

    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc += xr[k] * wr[k];
    }
    float val = simd_sum(acc);
    if (lane == 0u) {
        if (p.act_silu != 0u) {
            val = val / (1.0f + exp(-val));
        }
        val *= p.alpha;
        if (p.add_residual != 0u) {
            val += res_in[size_t(m_idx) * size_t(p.N) + size_t(n_idx)];
        }
        y[size_t(m_idx) * size_t(p.N) + size_t(n_idx)] = val;
    }
}

kernel void m4_residual_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint                gid [[thread_position_in_grid]]
) {
    if (gid < p.count) y[gid] = a[gid] + b[gid];
}

kernel void m4_swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       y    [[buffer(2)]],
    constant ElemParams& p   [[buffer(3)]],
    uint                gid  [[thread_position_in_grid]]
) {
    if (gid < p.count) {
        float g = gate[gid];
        y[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}
)METAL";

// Host-side mirrors of MSL parameter structs (layout-identical)
struct FwhtParams {
    uint32_t M;
    uint32_t K;
    uint32_t block_size;
    uint32_t use_signs;
    float inv_sqrt_b;
};

struct TernaryGemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t group_size;
};

struct TernaryNaxParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t group_size;
};

struct DiffusionUnmaskParams {
    uint32_t B_blk;
    uint32_t V;
    int32_t  mask_id;
    uint32_t min_unmask;
    float tau;
};

struct SsmDeltaNetParams {
    uint32_t B;
    uint32_t T;
    uint32_t H;
    uint32_t D_k;
    uint32_t D_v;
    uint32_t mode;
};

struct LoopNormParams {
    uint32_t M;
    uint32_t D;
    float eps;
};

struct LoopMatmulParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t act_silu;
    uint32_t add_residual;
    float alpha;
};

// Shared Metal 4 context singleton
struct Metal4Context {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
    std::string init_error;

    static Metal4Context& instance() {
        static Metal4Context ctx;
        return ctx;
    }

    Metal4Context() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                init_error = "No Metal device available";
                return;
            }
            queue = [device newCommandQueue];
            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion4_0;
            opts.mathMode = MTLMathModeFast;
            NSString* src = [NSString stringWithUTF8String:kICBMetal4Source];
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) {
                init_error = err ? std::string([[err localizedDescription] UTF8String]) : "MSL 4.0 compile failed";
                NSLog(@"[libicb_graph_runner] MSL 4.0 compile error: %@", err);
                return;
            }
        }
    }

    id<MTLComputePipelineState> get_pso(const std::string& name, bool icb_support = true) {
        std::string key = name + (icb_support ? "#icb" : "#std");
        auto it = psos.find(key);
        if (it != psos.end()) return it->second;
        if (!library) return nil;
        @autoreleasepool {
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
            if (!fn) {
                NSLog(@"[libicb_graph_runner] Missing kernel function: %s", name.c_str());
                return nil;
            }
            MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
            desc.computeFunction = fn;
            desc.supportIndirectCommandBuffers = icb_support ? YES : NO;
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:desc
                                                                                    options:MTLPipelineOptionNone
                                                                                 reflection:nil
                                                                                      error:&err];
            if (!pso || err) {
                if (icb_support) {
                    // Fallback to non-ICB PSO if a specific kernel rejects ICB
                    return get_pso(name, false);
                }
                NSLog(@"[libicb_graph_runner] PSO error for %s: %@", name.c_str(), err);
                return nil;
            }
            psos[key] = pso;
            return pso;
        }
    }
};

inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// Canonical IR opcode mapping for ICB Graph Runner
enum ICBOpcode : int32_t {
    ICB_OP_RESIDUAL_ADD      = 1,
    ICB_OP_SWIGLU            = 2,
    ICB_OP_RMSNORM           = 3,
    ICB_OP_LOOP_LINEAR       = 4,
    ICB_OP_FWHT_ROTATE       = 5,
    ICB_OP_TERNARY_GEMV      = 6,
    ICB_OP_SSM_DELTANET      = 7,
    ICB_OP_DIFFUSION_CONF    = 8,
    ICB_OP_DIFFUSION_UNMASK  = 9,
};

const char* opcode_kernel_name(int32_t op) {
    switch (op) {
        case ICB_OP_RESIDUAL_ADD:     return "m4_residual_add_f32";
        case ICB_OP_SWIGLU:           return "m4_swiglu_f32";
        case ICB_OP_RMSNORM:          return "m4_rmsnorm_f32";
        case ICB_OP_LOOP_LINEAR:      return "m4_loop_linear_f32";
        case ICB_OP_FWHT_ROTATE:      return "m4_fwht_rotate_x";
        case ICB_OP_TERNARY_GEMV:     return "m4_ternary_fwht_gemv";
        case ICB_OP_SSM_DELTANET:     return "m4_ssm_deltanet_step";
        case ICB_OP_DIFFUSION_CONF:   return "m4_diffusion_token_conf";
        case ICB_OP_DIFFUSION_UNMASK: return "m4_diffusion_apply_unmask";
        default: return nullptr;
    }
}

struct ICBRecordedOp {
    int32_t opcode = 0;
    std::string kernel_name;
    std::vector<int32_t> buf_ids;
    id<MTLBuffer> params_buf = nil;
    MTLSize grid_tg = {1, 1, 1};
    MTLSize tg_size = {1, 1, 1};
};

struct ICBGraphHandle {
    std::vector<id<MTLBuffer>> buffers;
    std::vector<ICBRecordedOp> ops;
    id<MTLIndirectCommandBuffer> icb = nil;
    id<MTLResidencySet> residency_set = nil;
    bool icb_encoded = false;
    double last_exec_ms = 0.0;
};

}  // namespace

extern "C" {

int icb_runtime_ready() {
    auto& ctx = Metal4Context::instance();
    return (ctx.device != nil && ctx.library != nil) ? 1 : 0;
}

const char* icb_runtime_device_name() {
    auto& ctx = Metal4Context::instance();
    if (!ctx.device) return "none";
    static std::string dev_name = [[ctx.device name] UTF8String];
    return dev_name.c_str();
}

// =============================================================================
// 1. Real Metal 4 MTLIndirectCommandBuffer Graph Builder & Replayer
// =============================================================================
void* icb_graph_create() {
    if (!icb_runtime_ready()) return nullptr;
    return reinterpret_cast<void*>(new ICBGraphHandle());
}

void icb_graph_destroy(void* handle) {
    @autoreleasepool {
        if (!handle) return;
        auto* g = reinterpret_cast<ICBGraphHandle*>(handle);
        if (@available(macOS 15.0, *)) {
            if (g->residency_set) {
                auto& ctx = Metal4Context::instance();
                [g->residency_set endResidency];
                if (ctx.queue) [ctx.queue removeResidencySet:g->residency_set];
                g->residency_set = nil;
            }
        }
        g->icb = nil;
        g->ops.clear();
        g->buffers.clear();
        delete g;
    }
}

int32_t icb_graph_alloc_buffer(void* handle, uint64_t nbytes) {
    @autoreleasepool {
        if (!handle || nbytes == 0) return -1;
        auto* g = reinterpret_cast<ICBGraphHandle*>(handle);
        auto& ctx = Metal4Context::instance();
        id<MTLBuffer> buf = [ctx.device newBufferWithLength:static_cast<NSUInteger>(nbytes)
                                                    options:MTLResourceStorageModeShared];
        if (!buf) return -2;
        std::memset([buf contents], 0, static_cast<size_t>(nbytes));
        g->buffers.push_back(buf);
        return static_cast<int32_t>(g->buffers.size() - 1);
    }
}

void* icb_graph_buffer_ptr(void* handle, int32_t buf_id) {
    if (!handle || buf_id < 0) return nullptr;
    auto* g = reinterpret_cast<ICBGraphHandle*>(handle);
    if (static_cast<size_t>(buf_id) >= g->buffers.size()) return nullptr;
    return [g->buffers[static_cast<size_t>(buf_id)] contents];
}

int icb_graph_add_op(
    void* handle,
    int32_t opcode,
    const int32_t* buf_ids,
    int32_t n_bufs,
    const void* params_data,
    uint32_t params_bytes,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z
) {
    @autoreleasepool {
        if (!handle || !buf_ids || n_bufs <= 0) return -1;
        const char* kname = opcode_kernel_name(opcode);
        if (!kname) return -2;
        auto* g = reinterpret_cast<ICBGraphHandle*>(handle);
        auto& ctx = Metal4Context::instance();

        ICBRecordedOp op;
        op.opcode = opcode;
        op.kernel_name = kname;
        op.buf_ids.assign(buf_ids, buf_ids + n_bufs);
        for (int32_t bid : op.buf_ids) {
            if (bid < 0 || static_cast<size_t>(bid) >= g->buffers.size()) return -3;
        }
        if (params_data && params_bytes > 0) {
            op.params_buf = [ctx.device newBufferWithBytes:params_data
                                                    length:params_bytes
                                                   options:MTLResourceStorageModeShared];
        }
        op.grid_tg = MTLSizeMake(grid_x, grid_y, grid_z);
        op.tg_size = MTLSizeMake(tg_x, tg_y, tg_z);
        g->ops.push_back(std::move(op));
        g->icb_encoded = false;
        return static_cast<int>(g->ops.size() - 1);
    }
}

int icb_graph_encode_icb(void* handle) {
    @autoreleasepool {
        if (!handle) return -1;
        auto* g = reinterpret_cast<ICBGraphHandle*>(handle);
        if (g->ops.empty()) return -2;
        auto& ctx = Metal4Context::instance();

        MTLIndirectCommandBufferDescriptor* desc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers = NO;
        desc.inheritPipelineState = NO;
        desc.maxKernelBufferBindCount = 12;

        id<MTLIndirectCommandBuffer> icb = [ctx.device newIndirectCommandBufferWithDescriptor:desc
                                                                               maxCommandCount:g->ops.size()
                                                                                       options:MTLResourceStorageModeShared];
        if (!icb) return -3;

        for (size_t i = 0; i < g->ops.size(); ++i) {
            const auto& op = g->ops[i];
            id<MTLComputePipelineState> pso = ctx.get_pso(op.kernel_name, true);
            if (!pso) return -4;
            id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:i];
            [cmd setComputePipelineState:pso];
            for (size_t b = 0; b < op.buf_ids.size(); ++b) {
                [cmd setKernelBuffer:g->buffers[static_cast<size_t>(op.buf_ids[b])] offset:0 atIndex:b];
            }
            if (op.params_buf) {
                [cmd setKernelBuffer:op.params_buf offset:0 atIndex:op.buf_ids.size()];
            }
            [cmd concurrentDispatchThreadgroups:op.grid_tg threadsPerThreadgroup:op.tg_size];
        }
        g->icb = icb;
        if (@available(macOS 15.0, *)) {
            if (g->residency_set) {
                [g->residency_set endResidency];
                if (ctx.queue) [ctx.queue removeResidencySet:g->residency_set];
                g->residency_set = nil;
            }
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = std::max<NSUInteger>(g->buffers.size() + g->ops.size() + 8, 32);
            NSError* rerr = nil;
            id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rs) {
                for (id<MTLBuffer> b : g->buffers) {
                    if (b) [rs addAllocation:b];
                }
                for (const auto& op : g->ops) {
                    if (op.params_buf) [rs addAllocation:op.params_buf];
                }
                [rs addAllocation:icb];
                [rs commit];
                [rs requestResidency];
                [ctx.queue addResidencySet:rs];
                g->residency_set = rs;
            }
        }
        g->icb_encoded = true;
        return 0;
    }
}

int icb_graph_is_encoded(void* handle) {
    if (!handle) return 0;
    auto* g = reinterpret_cast<ICBGraphHandle*>(handle);
    return (g->icb_encoded && g->icb != nil) ? 1 : 0;
}

int icb_graph_execute(void* handle, double* out_ms) {
    @autoreleasepool {
        if (!handle) return -1;
        auto* g = reinterpret_cast<ICBGraphHandle*>(handle);
        if (!g->icb_encoded || !g->icb) {
            int rc = icb_graph_encode_icb(handle);
            if (rc != 0) return rc;
        }
        auto& ctx = Metal4Context::instance();
        auto t0 = std::chrono::steady_clock::now();

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (!g->residency_set) {
            for (id<MTLBuffer> b : g->buffers) {
                [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            }
            for (const auto& op : g->ops) {
                if (op.params_buf) {
                    [enc useResource:op.params_buf usage:MTLResourceUsageRead];
                }
            }
        }
        // Replay each op through MTLIndirectCommandBuffer with strict inter-op buffer barrier
        // so sequential dependencies in the DAG are 100% deterministic inside ONE compute encoder!
        for (size_t i = 0; i < g->ops.size(); ++i) {
            [enc executeCommandsInBuffer:g->icb withRange:NSMakeRange(i, 1)];
            if (i + 1 < g->ops.size()) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        g->last_exec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0
        ).count();
        if (out_ms) *out_ms = g->last_exec_ms;
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -5;
    }
}

// =============================================================================
// 2. Direct Metal 4 Post-AR Kernel Entry Points (Zero-Copy Shared UMA)
// =============================================================================

// Hadamard Ternary PTQ1_0 GEMV (M < 16) + INT8 NAX Prefill (M >= 16 when use_nax=1)
int m4_run_ternary_fwht_gemv(
    const float*    x_in,        // [M, K]
    const float*    signs,       // [K] or nullptr
    const uint32_t* pos_mask,    // [N, K/32]
    const uint32_t* neg_mask,    // [N, K/32]
    const uint16_t* scales_fp16, // [N, K/128]
    float*          y_out,       // [M, N]
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t fwht_block_size,    // 0 = skip FWHT, else 32/64/128/256/512/1024
    int use_nax_int8,
    double* out_ms
) {
    @autoreleasepool {
        if (!icb_runtime_ready() || !x_in || !pos_mask || !neg_mask || !scales_fp16 || !y_out) return -1;
        if (M == 0 || N == 0 || K == 0 || (K % 128u) != 0) return -2;
        auto& ctx = Metal4Context::instance();

        const size_t x_bytes = size_t(M) * size_t(K) * sizeof(float);
        const size_t m_bytes = size_t(N) * size_t(K >> 5) * sizeof(uint32_t);
        const size_t s_bytes = size_t(N) * size_t(K >> 7) * sizeof(uint16_t);
        const size_t y_bytes = size_t(M) * size_t(N) * sizeof(float);

        id<MTLBuffer> bX    = [ctx.device newBufferWithBytes:x_in length:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXRot = (fwht_block_size > 0u)
            ? [ctx.device newBufferWithLength:x_bytes options:MTLResourceStorageModeShared]
            : bX;
        id<MTLBuffer> bSign = (signs && fwht_block_size > 0u)
            ? [ctx.device newBufferWithBytes:signs length:size_t(K) * sizeof(float) options:MTLResourceStorageModeShared]
            : [ctx.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPos  = [ctx.device newBufferWithBytes:pos_mask length:m_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNeg  = [ctx.device newBufferWithBytes:neg_mask length:m_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSc   = [ctx.device newBufferWithBytes:scales_fp16 length:s_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY    = [ctx.device newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (fwht_block_size > 0u) {
            id<MTLComputePipelineState> pso_fwht = ctx.get_pso("m4_fwht_rotate_x", false);
            if (!pso_fwht) return -3;
            FwhtParams fp{M, K, fwht_block_size, signs ? 1u : 0u, 1.0f / std::sqrt(float(fwht_block_size))};
            [enc setComputePipelineState:pso_fwht];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bSign offset:0 atIndex:1];
            [enc setBuffer:bXRot offset:0 atIndex:2];
            [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            uint32_t n_blks = M * (K / fwht_block_size);
            uint32_t tg_thr = (fwht_block_size <= 128u) ? 32u : 128u;
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (use_nax_int8 && M >= 16u) {
            id<MTLComputePipelineState> pso_qx  = ctx.get_pso("m4_quantize_x_i8_g128", false);
            id<MTLComputePipelineState> pso_nax = ctx.get_pso("m4_ternary_int8_nax_qmm", false);
            if (!pso_qx || !pso_nax) return -4;

            id<MTLBuffer> bXq  = [ctx.device newBufferWithLength:size_t(M) * size_t(K) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bXsc = [ctx.device newBufferWithLength:size_t(M) * size_t(K >> 7) * sizeof(float) options:MTLResourceStorageModeShared];
            TernaryNaxParams np{M, N, K, 128u};

            [enc setComputePipelineState:pso_qx];
            [enc setBuffer:bXRot offset:0 atIndex:0];
            [enc setBuffer:bXq offset:0 atIndex:1];
            [enc setBuffer:bXsc offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(K >> 7, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:pso_nax];
            [enc setBuffer:bXq offset:0 atIndex:0];
            [enc setBuffer:bXsc offset:0 atIndex:1];
            [enc setBuffer:bPos offset:0 atIndex:2];
            [enc setBuffer:bNeg offset:0 atIndex:3];
            [enc setBuffer:bSc offset:0 atIndex:4];
            [enc setBuffer:bY offset:0 atIndex:5];
            [enc setBytes:&np length:sizeof(np) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 64u), div_ceil(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso_gemv = ctx.get_pso("m4_ternary_fwht_gemv", false);
            if (!pso_gemv) return -5;
            TernaryGemvParams gp{M, N, K, 128u};
            [enc setComputePipelineState:pso_gemv];
            [enc setBuffer:bXRot offset:0 atIndex:0];
            [enc setBuffer:bPos offset:0 atIndex:1];
            [enc setBuffer:bNeg offset:0 atIndex:2];
            [enc setBuffer:bSc offset:0 atIndex:3];
            [enc setBuffer:bY offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 4u), M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if ([cb status] != MTLCommandBufferStatusCompleted) return -6;
        std::memcpy(y_out, [bY contents], y_bytes);
        return 0;
    }
}

// Block-Diffusion Parallel Confidence Unmasking Step (DStreamer)
int m4_run_diffusion_block_unmask(
    const float* logits,       // [B_blk, V]
    int32_t*     tokens_inout, // [B_blk] (updated in-place)
    float*       out_conf,     // [B_blk]
    uint32_t*    out_stats3,   // [3]: n_unmasked, n_remaining, converged_prefix
    uint32_t B_blk, uint32_t V,
    int32_t mask_id,
    float tau,
    uint32_t min_unmask,
    double* out_ms
) {
    @autoreleasepool {
        if (!icb_runtime_ready() || !logits || !tokens_inout || B_blk == 0 || B_blk > 128u || V == 0) return -1;
        auto& ctx = Metal4Context::instance();
        id<MTLComputePipelineState> pso_conf   = ctx.get_pso("m4_diffusion_token_conf", false);
        id<MTLComputePipelineState> pso_unmask = ctx.get_pso("m4_diffusion_apply_unmask", false);
        if (!pso_conf || !pso_unmask) return -2;

        id<MTLBuffer> bLogits = [ctx.device newBufferWithBytes:logits length:size_t(B_blk) * size_t(V) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTokens = [ctx.device newBufferWithBytes:tokens_inout length:size_t(B_blk) * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPredId = [ctx.device newBufferWithLength:size_t(B_blk) * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bConf   = [ctx.device newBufferWithLength:size_t(B_blk) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStats  = [ctx.device newBufferWithLength:16 options:MTLResourceStorageModeShared];

        DiffusionUnmaskParams dp{B_blk, V, mask_id, min_unmask, tau};

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:pso_conf];
        [enc setBuffer:bLogits offset:0 atIndex:0];
        [enc setBuffer:bPredId offset:0 atIndex:1];
        [enc setBuffer:bConf offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:pso_unmask];
        [enc setBuffer:bTokens offset:0 atIndex:0];
        [enc setBuffer:bPredId offset:0 atIndex:1];
        [enc setBuffer:bConf offset:0 atIndex:2];
        [enc setBuffer:bStats offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if ([cb status] != MTLCommandBufferStatusCompleted) return -3;
        std::memcpy(tokens_inout, [bTokens contents], size_t(B_blk) * sizeof(int32_t));
        if (out_conf) std::memcpy(out_conf, [bConf contents], size_t(B_blk) * sizeof(float));
        if (out_stats3) std::memcpy(out_stats3, [bStats contents], 3 * sizeof(uint32_t));
        return 0;
    }
}

// Fused Mamba-2 SSD / GatedDeltaNet Chunked Recurrent Scan in ONE Metal dispatch
int m4_run_ssm_deltanet_step(
    const float* q,      // [B, T, H, D_k]
    const float* k,      // [B, T, H, D_k]
    const float* v,      // [B, T, H, D_v]
    const float* alpha,  // [B, T, H]
    const float* beta,   // [B, T, H]
    float*       state,  // [B, H, D_v, D_k] (in-place)
    float*       out,    // [B, T, H, D_v]
    uint32_t B, uint32_t T, uint32_t H, uint32_t D_k, uint32_t D_v,
    uint32_t mode,       // 0 = GatedDeltaNet, 1 = Mamba-2 SSD
    double* out_ms
) {
    @autoreleasepool {
        if (!icb_runtime_ready() || !q || !k || !v || !alpha || !beta || !state || !out) return -1;
        if (D_k == 0 || (D_k % 32u) != 0 || D_k > 256u) return -2;
        auto& ctx = Metal4Context::instance();
        id<MTLComputePipelineState> pso = ctx.get_pso("m4_ssm_deltanet_step", false);
        if (!pso) return -3;

        const size_t qk_bytes = size_t(B) * T * H * D_k * sizeof(float);
        const size_t v_bytes  = size_t(B) * T * H * D_v * sizeof(float);
        const size_t g_bytes  = size_t(B) * T * H * sizeof(float);
        const size_t s_bytes  = size_t(B) * H * D_v * D_k * sizeof(float);

        id<MTLBuffer> bQ = [ctx.device newBufferWithBytes:q length:qk_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bK = [ctx.device newBufferWithBytes:k length:qk_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV = [ctx.device newBufferWithBytes:v length:v_bytes  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA = [ctx.device newBufferWithBytes:alpha length:g_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [ctx.device newBufferWithBytes:beta  length:g_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS = [ctx.device newBufferWithBytes:state length:s_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bO = [ctx.device newBufferWithLength:v_bytes options:MTLResourceStorageModeShared];

        SsmDeltaNetParams sp{B, T, H, D_k, D_v, mode};
        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:pso];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bA offset:0 atIndex:3];
        [enc setBuffer:bB offset:0 atIndex:4];
        [enc setBuffer:bS offset:0 atIndex:5];
        [enc setBuffer:bO offset:0 atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_ceil(H * D_v, 4u), B, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if ([cb status] != MTLCommandBufferStatusCompleted) return -4;
        std::memcpy(state, [bS contents], s_bytes);
        std::memcpy(out,   [bO contents], v_bytes);
        return 0;
    }
}

// SLC-Pinned R-Iteration Looped Core in ONE Single Metal 4 Compute Encoder!
// Executes R passes of:
//   1. RMSNorm(h) -> h_norm
//   2. Optional loopres low-rank injection (pass r): delta_res = B_q[r] @ SiLU(A_q[r] @ h_norm)
//   3. Core block: h_next = h + alpha_res * delta_res + W_down @ SiLU(W_up @ RMSNorm(h + alpha_res * delta_res))
// Captures BOTH `out_r1` (pass 1 state for LoopFill K=4 drafting!) and `out_final` (pass R state)!
int m4_run_loop_core_step(
    const float* h_in,         // [M, D]
    const float* norm_w,       // [D]
    const float* w_up,         // [H_ff, D]
    const float* w_down,       // [D, H_ff]
    const float* loopres_aq,   // [R, rank, D] or nullptr
    const float* loopres_bq,   // [R, D, rank] or nullptr
    float*       out_r1,       // [M, D] or nullptr (captures pass r=1 for LoopFill!)
    float*       out_final,    // [M, D]
    uint32_t M, uint32_t D, uint32_t H_ff,
    uint32_t R, uint32_t rank,
    float eps, float loopres_alpha,
    double* out_ms
) {
    @autoreleasepool {
        if (!icb_runtime_ready() || !h_in || !norm_w || !w_up || !w_down || !out_final || R == 0) return -1;
        auto& ctx = Metal4Context::instance();
        id<MTLComputePipelineState> pso_norm = ctx.get_pso("m4_rmsnorm_f32", false);
        id<MTLComputePipelineState> pso_lin  = ctx.get_pso("m4_loop_linear_f32", false);
        if (!pso_norm || !pso_lin) return -2;

        const size_t h_bytes   = size_t(M) * D * sizeof(float);
        const size_t mid_bytes = size_t(M) * H_ff * sizeof(float);
        const size_t r_bytes   = (rank > 0) ? size_t(M) * rank * sizeof(float) : 16;

        id<MTLBuffer> bH0   = [ctx.device newBufferWithBytes:h_in length:h_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH1   = [ctx.device newBufferWithLength:h_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bHR1  = [ctx.device newBufferWithLength:h_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNorm = [ctx.device newBufferWithLength:h_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMid  = [ctx.device newBufferWithLength:mid_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bRk   = [ctx.device newBufferWithLength:r_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNW   = [ctx.device newBufferWithBytes:norm_w length:size_t(D) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWup  = [ctx.device newBufferWithBytes:w_up length:size_t(H_ff) * D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWdn  = [ctx.device newBufferWithBytes:w_down length:size_t(D) * H_ff * sizeof(float) options:MTLResourceStorageModeShared];

        const bool has_loopres = (loopres_aq != nullptr && loopres_bq != nullptr && rank > 0);
        id<MTLBuffer> bAq = has_loopres
            ? [ctx.device newBufferWithBytes:loopres_aq length:size_t(R) * rank * D * sizeof(float) options:MTLResourceStorageModeShared]
            : nil;
        id<MTLBuffer> bBq = has_loopres
            ? [ctx.device newBufferWithBytes:loopres_bq length:size_t(R) * D * rank * sizeof(float) options:MTLResourceStorageModeShared]
            : nil;

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        // ALL R loop iterations execute inside ONE SINGLE Metal 4 compute encoder (SLC-pinned!)
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        id<MTLBuffer> curH = bH0;
        id<MTLBuffer> nxtH = bH1;

        for (uint32_t r = 0u; r < R; ++r) {
            // 1. RMSNorm(curH) -> bNorm
            LoopNormParams np{M, D, eps};
            [enc setComputePipelineState:pso_norm];
            [enc setBuffer:curH offset:0 atIndex:0];
            [enc setBuffer:bNW offset:0 atIndex:1];
            [enc setBuffer:bNorm offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. Optional loopres.{A_q, B_q} low-rank residual injection into curH -> nxtH
            id<MTLBuffer> block_in_h = curH;
            if (has_loopres) {
                const NSUInteger aq_off = static_cast<NSUInteger>(r) * rank * D * sizeof(float);
                const NSUInteger bq_off = static_cast<NSUInteger>(r) * D * rank * sizeof(float);

                // bRk = SiLU(bNorm @ A_q[r]^T)
                LoopMatmulParams lp_a{M, rank, D, 1u, 0u, 1.0f};
                [enc setComputePipelineState:pso_lin];
                [enc setBuffer:bNorm offset:0 atIndex:0];
                [enc setBuffer:bAq offset:aq_off atIndex:1];
                [enc setBuffer:bRk offset:0 atIndex:2];
                [enc setBuffer:bRk offset:0 atIndex:3];
                [enc setBytes:&lp_a length:sizeof(lp_a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(rank, 4u), M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // nxtH = curH + loopres_alpha * (bRk @ B_q[r]^T)
                LoopMatmulParams lp_b{M, D, rank, 0u, 1u, loopres_alpha};
                [enc setComputePipelineState:pso_lin];
                [enc setBuffer:bRk offset:0 atIndex:0];
                [enc setBuffer:bBq offset:bq_off atIndex:1];
                [enc setBuffer:curH offset:0 atIndex:2];
                [enc setBuffer:nxtH offset:0 atIndex:3];
                [enc setBytes:&lp_b length:sizeof(lp_b) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(D, 4u), M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Re-norm updated state for core block
                [enc setComputePipelineState:pso_norm];
                [enc setBuffer:nxtH offset:0 atIndex:0];
                [enc setBuffer:bNW offset:0 atIndex:1];
                [enc setBuffer:bNorm offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                block_in_h = nxtH;
            }

            // 3. SLC-pinned core block: bMid = SiLU(bNorm @ W_up^T)
            LoopMatmulParams lp_up{M, H_ff, D, 1u, 0u, 1.0f};
            [enc setComputePipelineState:pso_lin];
            [enc setBuffer:bNorm offset:0 atIndex:0];
            [enc setBuffer:bWup offset:0 atIndex:1];
            [enc setBuffer:bMid offset:0 atIndex:2];
            [enc setBuffer:bMid offset:0 atIndex:3];
            [enc setBytes:&lp_up length:sizeof(lp_up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(H_ff, 4u), M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 4. Residual output: dst = block_in_h + bMid @ W_down^T
            id<MTLBuffer> out_buf = (r == 0u && out_r1 != nullptr) ? bHR1 : (block_in_h == bH0 ? bH1 : bH0);
            LoopMatmulParams lp_dn{M, D, H_ff, 0u, 1u, 1.0f};
            [enc setComputePipelineState:pso_lin];
            [enc setBuffer:bMid offset:0 atIndex:0];
            [enc setBuffer:bWdn offset:0 atIndex:1];
            [enc setBuffer:block_in_h offset:0 atIndex:2];
            [enc setBuffer:out_buf offset:0 atIndex:3];
            [enc setBytes:&lp_dn length:sizeof(lp_dn) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(D, 4u), M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            curH = out_buf;
            nxtH = (curH == bH0) ? bH1 : bH0;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if ([cb status] != MTLCommandBufferStatusCompleted) return -3;
        if (out_r1) std::memcpy(out_r1, [bHR1 contents], h_bytes);
        std::memcpy(out_final, [curH contents], h_bytes);
        return 0;
    }
}

}  // extern "C"
