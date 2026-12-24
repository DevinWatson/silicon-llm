// Native C++20 + Direct Metal 4 Zero-Python LLM Inference Engine for Apple M5 Max (`applegpu_g17s`)
//
// Links directly against `libmlx.dylib` + `libuma_engram.dylib` so 100% of prefill and autoregressive
// decoding (B=1 Two-Tier Tree Speculative, B=1 async_eval L=1, B=1..32 Multi-User NAX Batched Decode,
// and B=1..32 Multi-User Ragged Batched Speculative Decode) executes in compiled -O3 -mcpu=apple-m5
// C++20 with QOS_CLASS_USER_INTERACTIVE P-core affinity and ZERO Python / GIL / pybind11 overhead.
//
// Fully config.json-parameterized across model families (Qwen2.5, Llama-3.2, Mistral, Gemma, etc.):
//   - Register FWHT-{256, 128, 64} via simd_shuffle_xor
//   - HEAD_DIM in {64, 128, 256}, arbitrary H_Q / H_KV GQA ratios, bias or no-bias QKV/O
//   - Standard RoPE and Llama-3 scaled RoPE (`inv_freq` vector)
//   - Quantization modes: 0 = BF16/FP16 dense, 1 = Stock 4-bit affine NAX, 2 = Hadamard 2/3-bit GPTQ NAX
//   - Hybrid Full-KV + O(1)-State Gated DeltaNet (`S_t^T` + pinned sinks + sliding micro-window)

#include <pthread/qos.h>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mlx/distributed/distributed.h"
#include "mlx/distributed/ops.h"
#include "mlx/fast.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

// External C API from `libuma_engram.dylib`
struct UmaEngramTable;
struct SessionTreeDrafter;
extern "C" {
SessionTreeDrafter* drafter_create(const UmaEngramTable* corpus_prior);
void drafter_destroy(SessionTreeDrafter* d);
void drafter_reset_session(SessionTreeDrafter* d);
void drafter_append_tokens(SessionTreeDrafter* d, const int32_t* toks, int n_toks);
void drafter_probe_root(
    const SessionTreeDrafter* d,
    int32_t root_tok,
    int* out_best_match_len,
    float* out_top_prob
);
int drafter_build_tree(
    const SessionTreeDrafter* d,
    int32_t root_tok,
    int max_nodes,
    int max_depth,
    int max_branch,
    float min_cum_prob,
    float min_branch_prob,
    int32_t* out_tokens,
    int32_t* out_parents,
    int32_t* out_depths
);
void drafter_build_batch_chains(
    SessionTreeDrafter** drafters,
    const int32_t* root_toks,
    int batch_size,
    int chain_len,
    int32_t* out_tokens_bk
);
}

extern "C" {

struct EngineConfig {
    int n_layers;
    int hidden_size;
    int intermediate_size;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int dtype_code;           // 0 = bfloat16, 1 = float16, 2 = float32
    int quant_mode;           // 0 = dense FP, 1 = stock 4-bit affine, 2 = Hadamard 2/3-bit
    int trunk_bits;           // 2, 3, 4, or 16
    int group_size;           // 64
    int emb_quantized;        // 0 or 1
    int emb_bits;
    int emb_gs;
    int lm_quantized;         // 0 or 1
    int lm_bits;
    int lm_gs;
    int tie_word_embeddings;  // 0 or 1
    int eps_nano;
    float rms_eps;
    float attn_scale;
    int window_size;          // 64
    int n_sinks;              // 4
    int tp_rank;              // 0 .. tp_world_size - 1
    int tp_world_size;        // 1 = single-node, 2+ = Tensor Parallel
    int vocab_offset;         // starting vocab index for Vocab-Parallel lm_head
    int vocab_local;          // local vocab rows (== vocab_size if replicated)
    int vocab_parallel_lm;    // 1 = row-sharded lm_head + 64B all_gather argmax
    void* tp_group_ptr;       // optional mlx::core::distributed::Group* (e.g. SiliconRDMAGroup.handle)
};

struct RunStats {
    double prefill_sec;
    double decode_sec;
    double aggregate_tps;
    double per_user_tps;
    double tokens_per_sweep;
    double active_kv_mib;
    int total_generated_tokens;
    int deep_sweeps;
};

struct TreeSpecStats {
    double draft_sec;          // wall time building draft trees (draft LM forwards + top-b selection)
    double verify_sec;         // wall time of target tree-verification sweeps (submit -> greedy walk -> compaction)
    double mean_tree_nodes;    // mean M per sweep
    double mean_tree_depth;    // mean max depth per sweep
    double mean_draft_levels;  // mean draft forward levels per sweep
    double mean_accept_len;    // mean accepted tokens per sweep (tok/sw)
    int sweeps;
    int max_tree_nodes_seen;
    int desync_sweeps;         // TP ranks whose local draft tree differed from rank-0 broadcast (draft KV re-synced)
    int branching_sweeps;      // sweeps whose tree was not a pure chain
};

}  // extern "C"

namespace {

inline mx::Dtype code_to_dtype(int code) {
    if (code == 0) return mx::bfloat16;
    if (code == 1) return mx::float16;
    return mx::float32;
}

inline int pick_block(int dim) {
    if (dim % 256 == 0) return 256;
    if (dim % 128 == 0) return 128;
    return 64;
}

inline mx::array wrap_uma_ptr(void* ptr, mx::Shape shape, mx::Dtype dt) {
    return mx::array(ptr, std::move(shape), dt, [](void*) {});
}

// Singleton Metal 4 custom kernel registry (compiled once per process, cached in libmlx)
struct MetalKernels {
    mx::fast::CustomKernelFunction fwht_multi;
    mx::fast::CustomKernelFunction rmsnorm_fwht_multi;
    mx::fast::CustomKernelFunction swiglu_fwht_multi;
    mx::fast::CustomKernelFunction qkv_rope_split;
    mx::fast::CustomKernelFunction qkv_fullnorm_rope_split;
    mx::fast::CustomKernelFunction deltanet_step;
    mx::fast::CustomKernelFunction deltanet_prefill;
    mx::fast::CustomKernelFunction residual_rmsnorm_fwht_multi;
    mx::fast::CustomKernelFunction moe_router_topk;
    mx::fast::CustomKernelFunction moe_counting_sort;
    mx::fast::CustomKernelFunction moe_combine_residual_rmsnorm_fwht;
    mx::fast::CustomKernelFunction moe_gu_swiglu_qmv4;
    mx::fast::CustomKernelFunction moe_down_combine_qmv4;
    mx::fast::CustomKernelFunction transpose_bhld_fwht_multi;
    mx::fast::CustomKernelFunction tree_causal_sdpa;
    mx::fast::CustomKernelFunction dvfs_pacer;

    MetalKernels()
        : fwht_multi(mx::fast::metal_kernel(
              "cpp_fwht_simd_xor_multi",
              {"inp", "signs"},
              {"out"},
              R"(
                uint tid = thread_position_in_grid.x;
                uint block = tid >> 5;
                uint lane = tid & 31u;
                constexpr uint BLK = uint(BLOCK);
                constexpr uint VEC = BLK >> 5;
                constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);

                uint base = block * BLK + lane * VEC;
                uint s_base = (block % uint(BPR)) * BLK + lane * VEC;

                float v[VEC];
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    v[i] = float(inp[base + i]) * float(signs[s_base + i]);
                }
                if (VEC >= 2u) {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; i += 2u) {
                        float a = v[i], b = v[i + 1u];
                        v[i] = a + b; v[i + 1u] = a - b;
                    }
                }
                if (VEC >= 4u) {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; i += 4u) {
                        float a0 = v[i], b0 = v[i + 2u];
                        float a1 = v[i + 1u], b1 = v[i + 3u];
                        v[i] = a0 + b0; v[i + 2u] = a0 - b0;
                        v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
                    }
                }
                if (VEC == 8u) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        float a = v[i], b = v[i + 4u];
                        v[i] = a + b; v[i + 4u] = a - b;
                    }
                }
                #pragma unroll
                for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                    bool hi = (lane & uint(mask)) != 0u;
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        float p = simd_shuffle_xor(v[i], mask);
                        v[i] = hi ? (p - v[i]) : (v[i] + p);
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    out[base + i] = T(v[i] * SCALE);
                }
              )")),
          rmsnorm_fwht_multi(mx::fast::metal_kernel(
              "cpp_rmsnorm_fwht_multi",
              {"inp", "w_signs"},
              {"out"},
              R"(
                uint local_tid = thread_position_in_threadgroup.x;
                uint sg_id = local_tid >> 5;
                uint lane = local_tid & 31u;
                uint row = threadgroup_position_in_grid.x;
                if (sg_id >= uint(BPR)) return;

                constexpr uint BLK = uint(BLOCK);
                constexpr uint VEC = BLK >> 5;
                constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);
                constexpr uint DIM = uint(BPR) * BLK;
                uint s_base = sg_id * BLK + lane * VEC;
                uint x_base = row * DIM + s_base;

                float x[VEC];
                float sq = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    x[i] = float(inp[x_base + i]);
                    sq += x[i] * x[i];
                }
                float sg_sq = simd_sum(sq);

                threadgroup float tg_sq[32];
                if (lane == 0u) tg_sq[sg_id] = sg_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float total_sq = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < uint(BPR); ++i) total_sq += tg_sq[i];
                float inv_rms = metal::precise::rsqrt(total_sq / float(DIM) + float(EPS_NANO) * 1e-9f);

                float v[VEC];
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    v[i] = x[i] * inv_rms * float(w_signs[s_base + i]);
                }
                if (VEC >= 2u) {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; i += 2u) {
                        float a = v[i], c = v[i + 1u];
                        v[i] = a + c; v[i + 1u] = a - c;
                    }
                }
                if (VEC >= 4u) {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; i += 4u) {
                        float a0 = v[i], c0 = v[i + 2u];
                        float a1 = v[i + 1u], c1 = v[i + 3u];
                        v[i] = a0 + c0; v[i + 2u] = a0 - c0;
                        v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
                    }
                }
                if (VEC == 8u) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        float a = v[i], c = v[i + 4u];
                        v[i] = a + c; v[i + 4u] = a - c;
                    }
                }
                #pragma unroll
                for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                    bool hi = (lane & uint(mask)) != 0u;
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        float p = simd_shuffle_xor(v[i], mask);
                        v[i] = hi ? (p - v[i]) : (v[i] + p);
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    out[x_base + i] = T(v[i] * SCALE);
                }
              )")),
          swiglu_fwht_multi(mx::fast::metal_kernel(
              "cpp_swiglu_fwht_multi",
              {"gate_up", "signs"},
              {"out"},
              R"(
                uint tid = thread_position_in_grid.x;
                uint block = tid >> 5;
                uint lane = tid & 31u;
                constexpr uint BLK = uint(BLOCK);
                constexpr uint VEC = BLK >> 5;
                constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);

                uint row = block / uint(BPR);
                uint b_in_row = block - row * uint(BPR);
                uint s_base = b_in_row * BLK + lane * VEC;
                constexpr uint INTER_DIM = uint(BPR) * BLK;
                uint g_base = row * (INTER_DIM * 2u) + s_base;
                uint u_base = g_base + INTER_DIM;
                uint out_base = block * BLK + lane * VEC;

                float v[VEC];
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    float g = float(gate_up[g_base + i]);
                    float u = float(gate_up[u_base + i]);
                    float s_mul = (int(USE_SIGNS) != 0) ? float(signs[s_base + i]) : 1.0f;
                    v[i] = (g / (1.0f + metal::exp(-g))) * u * s_mul;
                }
                if (int(DO_FWHT) != 0) {
                    if (VEC >= 2u) {
                        #pragma unroll
                        for (uint i = 0u; i < VEC; i += 2u) {
                            float a = v[i], c = v[i + 1u];
                            v[i] = a + c; v[i + 1u] = a - c;
                        }
                    }
                    if (VEC >= 4u) {
                        #pragma unroll
                        for (uint i = 0u; i < VEC; i += 4u) {
                            float a0 = v[i], c0 = v[i + 2u];
                            float a1 = v[i + 1u], c1 = v[i + 3u];
                            v[i] = a0 + c0; v[i + 2u] = a0 - c0;
                            v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
                        }
                    }
                    if (VEC == 8u) {
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            float a = v[i], c = v[i + 4u];
                            v[i] = a + c; v[i + 4u] = a - c;
                        }
                    }
                    #pragma unroll
                    for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                        bool hi = (lane & uint(mask)) != 0u;
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            float p = simd_shuffle_xor(v[i], mask);
                            v[i] = hi ? (p - v[i]) : (v[i] + p);
                        }
                    }
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        out[out_base + i] = T(v[i] * SCALE);
                    }
                } else {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        out[out_base + i] = T(v[i]);
                    }
                }
              )")),
          qkv_rope_split(mx::fast::metal_kernel(
              "cpp_qkv_rope_split",
              {"qkv", "pos_meta", "inv_freq", "q_norm_w", "k_norm_w"},
              {"q_rope_out", "k_rope_out", "v_out", "q_raw_out"},
              R"(
                uint sg_global = thread_position_in_grid.x >> 5;
                uint lane      = thread_position_in_grid.x & 31u;
                uint b         = thread_position_in_grid.y;
                constexpr uint D_U = uint(HEAD_DIM);
                constexpr uint HALF_D = D_U >> 1;
                constexpr uint PAIRS = HALF_D >> 5;
                constexpr uint H_ALL = uint(H_Q) + 2u * uint(H_KV);
                const uint L_U = uint(pos_meta[0]);

                uint h_idx = sg_global % H_ALL;
                uint u     = sg_global / H_ALL;
                if (u >= L_U) return;

                float pos = 0.0f;
                if (int(POS_MODE) == 1) {
                    pos = float(pos_meta[1u + u]);
                } else if (int(POS_MODE) == 2) {
                    pos = float(pos_meta[1u + b] + int(u));
                } else {
                    pos = float(pos_meta[1] + int(u));
                }

                uint in_base = ((b * L_U + u) * H_ALL + h_idx) * D_U;
                float x0[PAIRS];
                float x1[PAIRS];
                float sq = 0.0f;
                #pragma unroll
                for (uint p = 0u; p < PAIRS; ++p) {
                    uint d = lane + (p << 5);
                    float a = float(qkv[in_base + d]);
                    float c = float(qkv[in_base + d + HALF_D]);
                    x0[p] = a;
                    x1[p] = c;
                    if (int(QK_NORM_MODE) == 1) {
                        sq += a * a + c * c;
                    }
                }

                if (int(QK_NORM_MODE) == 1 && h_idx < uint(H_Q) + uint(H_KV)) {
                    float inv_rms = metal::precise::rsqrt(simd_sum(sq) / float(D_U) + float(QK_EPS_NANO) * 1e-9f);
                    const bool is_q = (h_idx < uint(H_Q));
                    #pragma unroll
                    for (uint p = 0u; p < PAIRS; ++p) {
                        uint d = lane + (p << 5);
                        float w0 = is_q ? float(q_norm_w[d]) : float(k_norm_w[d]);
                        float w1 = is_q ? float(q_norm_w[d + HALF_D]) : float(k_norm_w[d + HALF_D]);
                        x0[p] = x0[p] * inv_rms * w0;
                        x1[p] = x1[p] * inv_rms * w1;
                    }
                }

                if (h_idx < uint(H_Q)) {
                    uint out_base = (((b * uint(H_Q) + h_idx) * L_U) + u) * D_U;
                    #pragma unroll
                    for (uint p = 0u; p < PAIRS; ++p) {
                        uint d = lane + (p << 5);
                        if (bool(EMIT_Q_RAW)) {
                            q_raw_out[out_base + d]          = T(x0[p]);
                            q_raw_out[out_base + d + HALF_D] = T(x1[p]);
                        }
                        float theta = pos * inv_freq[d];
                        float c = metal::cos(theta);
                        float s = metal::sin(theta);
                        q_rope_out[out_base + d]          = T(x0[p] * c - x1[p] * s);
                        q_rope_out[out_base + d + HALF_D] = T(x1[p] * c + x0[p] * s);
                    }
                } else if (h_idx < uint(H_Q) + uint(H_KV)) {
                    uint hk = h_idx - uint(H_Q);
                    uint out_base = (((b * uint(H_KV) + hk) * L_U) + u) * D_U;
                    #pragma unroll
                    for (uint p = 0u; p < PAIRS; ++p) {
                        uint d = lane + (p << 5);
                        float theta = pos * inv_freq[d];
                        float c = metal::cos(theta);
                        float s = metal::sin(theta);
                        k_rope_out[out_base + d]          = T(x0[p] * c - x1[p] * s);
                        k_rope_out[out_base + d + HALF_D] = T(x1[p] * c + x0[p] * s);
                    }
                } else {
                    uint hv = h_idx - uint(H_Q) - uint(H_KV);
                    uint out_base = (((b * uint(H_KV) + hv) * L_U) + u) * D_U;
                    #pragma unroll
                    for (uint p = 0u; p < PAIRS; ++p) {
                        uint d = lane + (p << 5);
                        v_out[out_base + d]          = T(x0[p]);
                        v_out[out_base + d + HALF_D] = T(x1[p]);
                    }
                }
              )")),
          qkv_fullnorm_rope_split(mx::fast::metal_kernel(
              "cpp_qkv_fullnorm_rope_split",
              {"qkv", "pos_meta", "inv_freq", "q_norm_w", "k_norm_w"},
              {"q_rope_out", "k_rope_out", "v_out", "q_raw_out"},
              R"(
                uint local_tid = thread_position_in_threadgroup.x;
                uint sg_id     = local_tid >> 5;
                uint lane      = local_tid & 31u;
                uint tok_idx   = threadgroup_position_in_grid.y;
                uint part      = threadgroup_position_in_grid.z;

                constexpr uint D_U    = uint(HEAD_DIM);
                constexpr uint HALF_D = D_U >> 1;
                constexpr uint Q_DIM  = uint(H_Q) * D_U;
                constexpr uint KV_DIM = uint(H_KV) * D_U;
                constexpr uint TOT_D  = Q_DIM + 2u * KV_DIM;
                const uint L_U        = uint(pos_meta[0]);

                uint b = tok_idx / L_U;
                uint u = tok_idx % L_U;

                float pos = 0.0f;
                if (int(POS_MODE) == 1) {
                    pos = float(pos_meta[1u + u]);
                } else if (int(POS_MODE) == 2) {
                    pos = float(pos_meta[1u + b] + int(u));
                } else {
                    pos = float(pos_meta[1] + int(u));
                }

                uint row_off = tok_idx * TOT_D;
                threadgroup float tg_sq[8];

                if (part == 0u) {
                    float sq = 0.0f;
                    for (uint i = local_tid; i < Q_DIM; i += 256u) {
                        float v = float(qkv[row_off + i]);
                        sq += v * v;
                    }
                    float sg_s = simd_sum(sq);
                    if (lane == 0u) tg_sq[sg_id] = sg_s;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float tot = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3] + tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
                    float inv_rms = metal::precise::rsqrt(tot / float(Q_DIM) + float(QK_EPS_NANO) * 1e-9f);

                    for (uint pi = local_tid; pi < uint(H_Q) * HALF_D; pi += 256u) {
                        uint h = pi / HALF_D;
                        uint d = pi % HALF_D;
                        uint in_idx = h * D_U + d;
                        float x0 = float(qkv[row_off + in_idx]) * inv_rms * float(q_norm_w[in_idx]);
                        float x1 = float(qkv[row_off + in_idx + HALF_D]) * inv_rms * float(q_norm_w[in_idx + HALF_D]);
                        uint out_base = (((b * uint(H_Q) + h) * L_U) + u) * D_U;
                        if (bool(EMIT_Q_RAW)) {
                            q_raw_out[out_base + d]          = T(x0);
                            q_raw_out[out_base + d + HALF_D] = T(x1);
                        }
                        float theta = pos * inv_freq[d];
                        float c = metal::cos(theta);
                        float s = metal::sin(theta);
                        q_rope_out[out_base + d]          = T(x0 * c - x1 * s);
                        q_rope_out[out_base + d + HALF_D] = T(x1 * c + x0 * s);
                    }
                } else if (part == 1u) {
                    uint k_off = row_off + Q_DIM;
                    float sq = 0.0f;
                    for (uint i = local_tid; i < KV_DIM; i += 256u) {
                        float v = float(qkv[k_off + i]);
                        sq += v * v;
                    }
                    float sg_s = simd_sum(sq);
                    if (lane == 0u) tg_sq[sg_id] = sg_s;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float tot = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3] + tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
                    float inv_rms = metal::precise::rsqrt(tot / float(KV_DIM) + float(QK_EPS_NANO) * 1e-9f);

                    for (uint pi = local_tid; pi < uint(H_KV) * HALF_D; pi += 256u) {
                        uint h = pi / HALF_D;
                        uint d = pi % HALF_D;
                        uint in_idx = h * D_U + d;
                        float x0 = float(qkv[k_off + in_idx]) * inv_rms * float(k_norm_w[in_idx]);
                        float x1 = float(qkv[k_off + in_idx + HALF_D]) * inv_rms * float(k_norm_w[in_idx + HALF_D]);
                        uint out_base = (((b * uint(H_KV) + h) * L_U) + u) * D_U;
                        float theta = pos * inv_freq[d];
                        float c = metal::cos(theta);
                        float s = metal::sin(theta);
                        k_rope_out[out_base + d]          = T(x0 * c - x1 * s);
                        k_rope_out[out_base + d + HALF_D] = T(x1 * c + x0 * s);
                    }
                } else {
                    uint v_off = row_off + Q_DIM + KV_DIM;
                    for (uint pi = local_tid; pi < uint(H_KV) * HALF_D; pi += 256u) {
                        uint h = pi / HALF_D;
                        uint d = pi % HALF_D;
                        uint in_idx = h * D_U + d;
                        uint out_base = (((b * uint(H_KV) + h) * L_U) + u) * D_U;
                        v_out[out_base + d]          = qkv[v_off + in_idx];
                        v_out[out_base + d + HALF_D] = qkv[v_off + in_idx + HALF_D];
                    }
                }
              )")),
          deltanet_step(mx::fast::metal_kernel(
              "cpp_deltanet_step",
              {"state_in", "q_raw", "full_k", "full_v", "gate_logits", "loc_out", "meta"},
              {"combined_out", "state_steps"},
              R"(
                uint tid = thread_position_in_grid.x;
                uint b   = thread_position_in_grid.y;
                uint idx_hj = tid >> 5;
                uint lane = tid & 31u;
                constexpr uint D_U = uint(HEAD_DIM);
                constexpr uint VEC = D_U >> 5;
                if (idx_hj >= uint(H_KV) * D_U) return;

                uint h_kv = idx_hj / D_U;
                uint j = idx_hj % D_U;
                uint k_off_lane = lane * VEC;

                const uint l_tok   = uint(meta[0]);
                const uint w_cur   = uint(meta[1]);
                const uint w_full  = uint(meta[2]);
                const bool is_tree = (meta[3] != 0);

                const uint s_in_off = (b * uint(H_KV) * D_U + idx_hj) * D_U + k_off_lane;
                float s[VEC];
                #pragma unroll
                for (uint c = 0u; c < VEC; ++c) s[c] = state_in[s_in_off + c];

                constexpr uint G_STRIDE = 2u * uint(H_KV) + uint(H_Q);

                for (uint t = 0u; t < l_tok; ++t) {
                    uint d_t = t;
                    if (is_tree) {
                        int par = meta[4u + t];
                        d_t = uint(meta[4u + l_tok + t]);
                        if (par < 0) {
                            #pragma unroll
                            for (uint c = 0u; c < VEC; ++c) s[c] = state_in[s_in_off + c];
                        } else {
                            uint p_off = (((b * l_tok + uint(par)) * uint(H_KV) + h_kv) * D_U + j) * D_U + k_off_lane;
                            #pragma unroll
                            for (uint c = 0u; c < VEC; ++c) s[c] = state_steps[p_off + c];
                        }
                    }

                    uint g_base = (b * l_tok + t) * G_STRIDE;

                    if (w_cur + d_t >= uint(WIN_SIZE)) {
                        uint ev_idx = uint(N_SINKS) + (w_cur + d_t) - uint(WIN_SIZE);
                        uint kv_row_off = ((b * uint(H_KV) + h_kv) * w_full + ev_idx) * D_U;
                        uint k_off = kv_row_off + k_off_lane;

                        float pk[VEC];
                        float pk_sq = 0.0f;
                        #pragma unroll
                        for (uint c = 0u; c < VEC; ++c) {
                            float rk = float(full_k[k_off + c]);
                            float pkv = (rk >= 0.0f) ? (rk + 1.0f) : metal::exp(rk);
                            pk[c] = pkv;
                            pk_sq += pkv * pkv;
                        }
                        float inv_nk = metal::rsqrt(simd_sum(pk_sq) + 1e-6f);
                        float dot_ps = 0.0f;
                        #pragma unroll
                        for (uint c = 0u; c < VEC; ++c) {
                            pk[c] *= inv_nk;
                            dot_ps += pk[c] * s[c];
                        }

                        float alpha = 1.0f / (1.0f + metal::exp(-float(gate_logits[g_base + h_kv])));
                        float beta  = 1.0f / (1.0f + metal::exp(-float(gate_logits[g_base + uint(H_KV) + h_kv])));

                        float pred_v = simd_sum(dot_ps);
                        float v_ev = float(full_v[kv_row_off + j]);
                        float err = beta * (v_ev - pred_v);
                        #pragma unroll
                        for (uint c = 0u; c < VEC; ++c) {
                            s[c] = alpha * s[c] + err * pk[c];
                        }
                    }

                    uint s_step_off = (((b * l_tok + t) * uint(H_KV) + h_kv) * D_U + j) * D_U + k_off_lane;
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        state_steps[s_step_off + c] = s[c];
                    }

                    #pragma unroll
                    for (uint r = 0u; r < uint(REP); ++r) {
                        uint hq = h_kv * uint(REP) + r;
                        uint q_row_off = ((b * uint(H_Q) + hq) * l_tok + t) * D_U;
                        uint q_off = q_row_off + k_off_lane;

                        float pq[VEC];
                        float pq_sq = 0.0f;
                        #pragma unroll
                        for (uint c = 0u; c < VEC; ++c) {
                            float rq = float(q_raw[q_off + c]);
                            float pqv = (rq >= 0.0f) ? (rq + 1.0f) : metal::exp(rq);
                            pq[c] = pqv;
                            pq_sq += pqv * pqv;
                        }
                        float inv_nq = metal::rsqrt(simd_sum(pq_sq) + 1e-6f);
                        float dot_qs = 0.0f;
                        #pragma unroll
                        for (uint c = 0u; c < VEC; ++c) {
                            dot_qs += (pq[c] * inv_nq) * s[c];
                        }

                        float mem_val = simd_sum(dot_qs);
                        if (lane == 0u) {
                            float mg = 1.0f / (1.0f + metal::exp(-float(gate_logits[g_base + 2u * uint(H_KV) + hq])));
                            float loc_val = float(loc_out[q_row_off + j]);
                            combined_out[((b * l_tok + t) * uint(H_Q) + hq) * D_U + j] = T(loc_val + mg * mem_val);
                        }
                    }
                }
              )")),
          deltanet_prefill(mx::fast::metal_kernel(
              "cpp_deltanet_prefill",
              {"state_in", "ev_k", "ev_v", "ev_gates", "n_ev_arr"},
              {"state_out"},
              R"(
                uint tid = thread_position_in_grid.x;
                uint b   = thread_position_in_grid.y;
                uint idx_hj = tid >> 5;
                uint lane = tid & 31u;
                constexpr uint D_U = uint(HEAD_DIM);
                constexpr uint VEC = D_U >> 5;
                if (idx_hj >= uint(H_KV) * D_U) return;

                uint h_kv = idx_hj / D_U;
                uint j = idx_hj % D_U;
                uint k_off_lane = lane * VEC;

                const uint s_off = (b * uint(H_KV) * D_U + idx_hj) * D_U + k_off_lane;
                float s[VEC];
                #pragma unroll
                for (uint c = 0u; c < VEC; ++c) s[c] = state_in[s_off + c];
                const uint n_ev = uint(n_ev_arr[0]);
                constexpr uint G_STRIDE = 2u * uint(H_KV) + uint(H_Q);

                for (uint t = 0u; t < n_ev; ++t) {
                    uint kv_row_off = ((b * uint(H_KV) + h_kv) * n_ev + t) * D_U;
                    uint k_off = kv_row_off + k_off_lane;
                    float pk[VEC];
                    float pk_sq = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        float rk = float(ev_k[k_off + c]);
                        float pkv = (rk >= 0.0f) ? (rk + 1.0f) : metal::exp(rk);
                        pk[c] = pkv;
                        pk_sq += pkv * pkv;
                    }
                    float inv_nk = metal::rsqrt(simd_sum(pk_sq) + 1e-6f);
                    float dot_ps = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        pk[c] *= inv_nk;
                        dot_ps += pk[c] * s[c];
                    }

                    uint g_base = (b * n_ev + t) * G_STRIDE;
                    float alpha = 1.0f / (1.0f + metal::exp(-float(ev_gates[g_base + h_kv])));
                    float beta  = 1.0f / (1.0f + metal::exp(-float(ev_gates[g_base + uint(H_KV) + h_kv])));

                    float pred_v = simd_sum(dot_ps);
                    float v_val = float(ev_v[kv_row_off + j]);
                    float err = beta * (v_val - pred_v);
                    #pragma unroll
                    for (uint c = 0u; c < VEC; ++c) {
                        s[c] = alpha * s[c] + err * pk[c];
                    }
                }
                #pragma unroll
                for (uint c = 0u; c < VEC; ++c) {
                    state_out[s_off + c] = s[c];
                }
              )")),
          residual_rmsnorm_fwht_multi(mx::fast::metal_kernel(
              "cpp_residual_rmsnorm_fwht_multi",
              {"h_in", "delta", "w_signs"},
              {"h_out", "norm_out"},
              R"(
                uint local_tid = thread_position_in_threadgroup.x;
                uint sg_id = local_tid >> 5;
                uint lane = local_tid & 31u;
                uint row = threadgroup_position_in_grid.x;
                if (sg_id >= uint(BPR)) return;

                constexpr uint BLK = uint(BLOCK);
                constexpr uint VEC = BLK >> 5;
                constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);
                constexpr uint DIM = uint(BPR) * BLK;
                uint s_base = sg_id * BLK + lane * VEC;
                uint x_base = row * DIM + s_base;

                float x[VEC];
                float sq = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    T h_val = T(float(h_in[x_base + i]) + float(delta[x_base + i]));
                    if (int(WRITE_H) != 0) {
                        h_out[x_base + i] = h_val;
                    }
                    x[i] = float(h_val);
                    sq += x[i] * x[i];
                }
                float sg_sq = simd_sum(sq);

                threadgroup float tg_sq[32];
                if (lane == 0u) tg_sq[sg_id] = sg_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float total_sq = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < uint(BPR); ++i) total_sq += tg_sq[i];
                float inv_rms = metal::precise::rsqrt(total_sq / float(DIM) + float(EPS_NANO) * 1e-9f);

                float v[VEC];
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    v[i] = x[i] * inv_rms * float(w_signs[s_base + i]);
                }
                if (int(DO_FWHT) != 0) {
                    if (VEC >= 2u) {
                        #pragma unroll
                        for (uint i = 0u; i < VEC; i += 2u) {
                            float a = v[i], c = v[i + 1u];
                            v[i] = a + c; v[i + 1u] = a - c;
                        }
                    }
                    if (VEC >= 4u) {
                        #pragma unroll
                        for (uint i = 0u; i < VEC; i += 4u) {
                            float a0 = v[i], c0 = v[i + 2u];
                            float a1 = v[i + 1u], c1 = v[i + 3u];
                            v[i] = a0 + c0; v[i + 2u] = a0 - c0;
                            v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
                        }
                    }
                    if (VEC == 8u) {
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            float a = v[i], c = v[i + 4u];
                            v[i] = a + c; v[i + 4u] = a - c;
                        }
                    }
                    #pragma unroll
                    for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                        bool hi = (lane & uint(mask)) != 0u;
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            float p = simd_shuffle_xor(v[i], mask);
                            v[i] = hi ? (p - v[i]) : (v[i] + p);
                        }
                    }
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        norm_out[x_base + i] = T(v[i] * SCALE);
                    }
                } else {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        norm_out[x_base + i] = T(v[i]);
                    }
                }
              )")),
          moe_router_topk(mx::fast::metal_kernel(
              "cpp_moe_router_topk",
              {"logits", "bias", "n_tok_arr"},
              {"inds_out", "scores_out"},
              R"(
                uint sg_id = thread_position_in_grid.x >> 5;
                uint lane  = thread_position_in_grid.x & 31u;
                const uint n_tok = uint(n_tok_arr[0]);
                if (sg_id >= n_tok) return;

                constexpr uint E_U   = uint(N_EXP);
                constexpr uint E_VEC = E_U >> 5;
                constexpr uint K_U   = uint(TOP_K);
                const uint row_off   = sg_id * E_U;

                float val[E_VEC];
                float l_max = -1e38f;
                #pragma unroll
                for (uint i = 0u; i < E_VEC; ++i) {
                    uint e = (i << 5) + lane;
                    float v = float(logits[row_off + e]);
                    if (int(HAS_BIAS) != 0) v += float(bias[e]);
                    val[i] = v;
                    l_max = metal::max(l_max, v);
                }
                float r_max = simd_max(l_max);

                float l_sum = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < E_VEC; ++i) {
                    val[i] = metal::exp(val[i] - r_max);
                    l_sum += val[i];
                }
                float inv_sum = 1.0f / simd_sum(l_sum);
                #pragma unroll
                for (uint i = 0u; i < E_VEC; ++i) {
                    val[i] = float(T(val[i] * inv_sum));
                }

                uint my_ind = 0u;
                float my_sc = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < K_U; ++j) {
                    float cand_p = -1.0f;
                    uint cand_e  = 0xFFFFFFFFu;
                    #pragma unroll
                    for (uint i = 0u; i < E_VEC; ++i) {
                        if (val[i] > cand_p) {
                            cand_p = val[i];
                            cand_e = (i << 5) + lane;
                        }
                    }
                    float win_p = simd_max(cand_p);
                    uint win_e  = simd_min((cand_p == win_p) ? cand_e : 0xFFFFFFFFu);
                    if (lane == j) {
                        my_ind = win_e;
                        my_sc  = win_p;
                    }
                    #pragma unroll
                    for (uint i = 0u; i < E_VEC; ++i) {
                        if (((i << 5) + lane) == win_e) {
                            val[i] = -2.0f;
                        }
                    }
                }

                if (int(NORM_TOPK) != 0) {
                    float active_sc = (lane < K_U) ? my_sc : 0.0f;
                    float tk_sum = simd_sum(active_sc);
                    if (lane < K_U) {
                        my_sc = float(T(my_sc / metal::max(tk_sum, 1e-12f)));
                    }
                }
                if (lane < K_U) {
                    uint out_idx = sg_id * K_U + lane;
                    inds_out[out_idx]   = my_ind;
                    scores_out[out_idx] = T(my_sc);
                }
              )")),
          moe_counting_sort(mx::fast::metal_kernel(
              "cpp_moe_counting_sort",
              {"flat_inds", "n_assign_arr"},
              {"tok_gather", "idx_sorted", "inv_order"},
              R"(
                uint tid = thread_position_in_threadgroup.x;
                uint sg_id = tid >> 5;
                uint lane = tid & 31u;
                const uint total_assign = uint(n_assign_arr[0]);
                constexpr uint K_U = uint(TOP_K);

                threadgroup atomic_uint tg_counts[256];
                threadgroup atomic_uint tg_offsets[256];
                threadgroup uint tg_sg_sums[8];

                atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint a = tid; a < total_assign; a += 256u) {
                    uint e = uint(flat_inds[a]);
                    atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint my_cnt = atomic_load_explicit(&tg_counts[tid], memory_order_relaxed);
                uint sg_pref = simd_prefix_exclusive_sum(my_cnt);
                uint sg_tot = simd_sum(my_cnt);
                if (lane == 0u) {
                    tg_sg_sums[sg_id] = sg_tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint base_off = 0u;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    if (s < sg_id) base_off += tg_sg_sums[s];
                }
                atomic_store_explicit(&tg_offsets[tid], base_off + sg_pref, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint a = tid; a < total_assign; a += 256u) {
                    uint e = uint(flat_inds[a]);
                    uint pos = atomic_fetch_add_explicit(&tg_offsets[e], 1u, memory_order_relaxed);
                    tok_gather[pos] = a / K_U;
                    idx_sorted[pos] = e;
                    inv_order[a] = pos;
                }
              )")),
          moe_combine_residual_rmsnorm_fwht(mx::fast::metal_kernel(
              "cpp_moe_combine_residual_rmsnorm_fwht",
              {"h_in", "dn", "scores", "inv_order", "next_w_signs"},
              {"h_out", "norm_out"},
              R"(
                uint local_tid = thread_position_in_threadgroup.x;
                uint sg_id = local_tid >> 5;
                uint lane = local_tid & 31u;
                uint row = threadgroup_position_in_grid.x;
                if (sg_id >= uint(BPR)) return;

                constexpr uint BLK = uint(BLOCK);
                constexpr uint VEC = BLK >> 5;
                constexpr uint K_U = uint(TOP_K);
                constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);
                constexpr uint DIM = uint(BPR) * BLK;

                uint s_base = sg_id * BLK + lane * VEC;
                uint x_base = row * DIM + s_base;

                float acc[VEC];
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) acc[i] = 0.0f;

                uint sc_base = row * K_U;
                uint dn_row_base = row * K_U * DIM + s_base;
                #pragma unroll
                for (uint j = 0u; j < K_U; ++j) {
                    float sc = float(scores[sc_base + j]);
                    uint dj_off = (int(USE_INV) != 0)
                        ? (uint(inv_order[sc_base + j]) * DIM + s_base)
                        : (dn_row_base + j * DIM);
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        acc[i] += sc * float(dn[dj_off + i]);
                    }
                }

                float x[VEC];
                float sq = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    T moe_v = T(acc[i]);
                    T h_val = (int(DO_RESIDUAL) != 0) ? T(float(h_in[x_base + i]) + float(moe_v)) : moe_v;
                    if (int(WRITE_H) != 0) {
                        h_out[x_base + i] = h_val;
                    }
                    if (int(DO_NORM) != 0) {
                        x[i] = float(h_val);
                        sq += x[i] * x[i];
                    }
                }

                if (int(DO_NORM) != 0) {
                    float sg_sq = simd_sum(sq);
                    threadgroup float tg_sq[32];
                    if (lane == 0u) tg_sq[sg_id] = sg_sq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float total_sq = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < uint(BPR); ++i) total_sq += tg_sq[i];
                    float inv_rms = metal::precise::rsqrt(total_sq / float(DIM) + float(EPS_NANO) * 1e-9f);

                    float v[VEC];
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        v[i] = x[i] * inv_rms * float(next_w_signs[s_base + i]);
                    }
                    if (int(DO_FWHT) != 0) {
                        if (VEC >= 2u) {
                            #pragma unroll
                            for (uint i = 0u; i < VEC; i += 2u) {
                                float a = v[i], c = v[i + 1u];
                                v[i] = a + c; v[i + 1u] = a - c;
                            }
                        }
                        if (VEC >= 4u) {
                            #pragma unroll
                            for (uint i = 0u; i < VEC; i += 4u) {
                                float a0 = v[i], c0 = v[i + 2u];
                                float a1 = v[i + 1u], c1 = v[i + 3u];
                                v[i] = a0 + c0; v[i + 2u] = a0 - c0;
                                v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
                            }
                        }
                        if (VEC == 8u) {
                            #pragma unroll
                            for (uint i = 0u; i < 4u; ++i) {
                                float a = v[i], c = v[i + 4u];
                                v[i] = a + c; v[i + 4u] = a - c;
                            }
                        }
                        #pragma unroll
                        for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                            bool hi = (lane & uint(mask)) != 0u;
                            #pragma unroll
                            for (uint i = 0u; i < VEC; ++i) {
                                float p = simd_shuffle_xor(v[i], mask);
                                v[i] = hi ? (p - v[i]) : (v[i] + p);
                            }
                        }
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            norm_out[x_base + i] = T(v[i] * SCALE);
                        }
                    } else {
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            norm_out[x_base + i] = T(v[i]);
                        }
                    }
                }
              )")),
          moe_gu_swiglu_qmv4(mx::fast::metal_kernel(
              "cpp_moe_gu_swiglu_qmv4",
              {"x_in", "w_q", "scales", "biases", "inds"},
              {"out"},
              R"(
                uint sg_id = thread_position_in_grid.x >> 5;
                uint lane  = thread_position_in_grid.x & 31u;
                uint e     = thread_position_in_grid.y;
                constexpr uint RPT   = uint(ROWS_PER_SG);
                constexpr uint K_DIM = uint(HIDDEN_DIM);
                constexpr uint K_U32 = K_DIM >> 3;
                constexpr uint K_GRP = K_DIM >> 6;
                constexpr uint INTER = uint(INTER_DIM);

                uint row0 = sg_id * RPT;
                if (row0 >= INTER) return;

                uint exp_id = inds[e];
                uint exp_base_g = (exp_id * (2u * INTER)) + row0;
                uint exp_base_u = exp_base_g + INTER;

                float g_acc[RPT];
                float u_acc[RPT];
                #pragma unroll
                for (uint r = 0u; r < RPT; ++r) { g_acc[r] = 0.0f; u_acc[r] = 0.0f; }

                for (uint u = lane; u < K_U32; u += 32u) {
                    uint g = u >> 3;
                    uint k0 = u << 3;
                    float x0 = float(x_in[k0 + 0u]), x1 = float(x_in[k0 + 1u]);
                    float x2 = float(x_in[k0 + 2u]), x3 = float(x_in[k0 + 3u]);
                    float x4 = float(x_in[k0 + 4u]), x5 = float(x_in[k0 + 5u]);
                    float x6 = float(x_in[k0 + 6u]), x7 = float(x_in[k0 + 7u]);
                    float sum_x = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);

                    #pragma unroll
                    for (uint r = 0u; r < RPT; ++r) {
                        uint rg = exp_base_g + r;
                        uint wg = w_q[rg * K_U32 + u];
                        float sg = float(scales[rg * K_GRP + g]);
                        float bg = float(biases[rg * K_GRP + g]);
                        float dotg =
                            fma(x0, float(wg & 15u), fma(x1, float((wg >> 4) & 15u),
                            fma(x2, float((wg >> 8) & 15u), fma(x3, float((wg >> 12) & 15u),
                            fma(x4, float((wg >> 16) & 15u), fma(x5, float((wg >> 20) & 15u),
                            fma(x6, float((wg >> 24) & 15u), x7 * float((wg >> 28) & 15u))))))));
                        g_acc[r] = fma(sg, dotg, fma(bg, sum_x, g_acc[r]));

                        uint ru = exp_base_u + r;
                        uint wu = w_q[ru * K_U32 + u];
                        float su = float(scales[ru * K_GRP + g]);
                        float bu = float(biases[ru * K_GRP + g]);
                        float dotu =
                            fma(x0, float(wu & 15u), fma(x1, float((wu >> 4) & 15u),
                            fma(x2, float((wu >> 8) & 15u), fma(x3, float((wu >> 12) & 15u),
                            fma(x4, float((wu >> 16) & 15u), fma(x5, float((wu >> 20) & 15u),
                            fma(x6, float((wu >> 24) & 15u), x7 * float((wu >> 28) & 15u))))))));
                        u_acc[r] = fma(su, dotu, fma(bu, sum_x, u_acc[r]));
                    }
                }

                #pragma unroll
                for (uint r = 0u; r < RPT; ++r) {
                    float gv = simd_sum(g_acc[r]);
                    float uv = simd_sum(u_acc[r]);
                    if (lane == 0u) {
                        float silu = gv / (1.0f + metal::exp(-gv));
                        out[e * INTER + row0 + r] = T(silu * uv);
                    }
                }
              )")),
          moe_down_combine_qmv4(mx::fast::metal_kernel(
              "cpp_moe_down_combine_qmv4",
              {"x_in", "w_q", "scales", "biases", "inds", "scores"},
              {"out"},
              R"(
                uint sg_id = thread_position_in_grid.x >> 5;
                uint lane  = thread_position_in_grid.x & 31u;
                constexpr uint RPT   = uint(ROWS_PER_SG);
                constexpr uint K_DIM = uint(INTER_DIM);
                constexpr uint K_U32 = K_DIM >> 3;
                constexpr uint K_GRP = K_DIM >> 6;
                constexpr uint D_OUT = uint(HIDDEN_DIM);
                constexpr uint TOPK  = uint(TOP_K);

                uint row0 = sg_id * RPT;
                if (row0 >= D_OUT) return;

                uint  e_idx[TOPK];
                float e_sc[TOPK];
                #pragma unroll
                for (uint e = 0u; e < TOPK; ++e) {
                    e_idx[e] = inds[e];
                    e_sc[e]  = float(scores[e]);
                }

                float total[RPT];
                #pragma unroll
                for (uint r = 0u; r < RPT; ++r) total[r] = 0.0f;

                for (uint e = 0u; e < TOPK; ++e) {
                    uint exp_base = e_idx[e] * D_OUT + row0;
                    float sc_e = e_sc[e];
                    const device T* xe = x_in + e * K_DIM;

                    float acc[RPT];
                    #pragma unroll
                    for (uint r = 0u; r < RPT; ++r) acc[r] = 0.0f;

                    for (uint u = lane; u < K_U32; u += 32u) {
                        uint g = u >> 3;
                        uint k0 = u << 3;
                        float x0 = float(xe[k0 + 0u]), x1 = float(xe[k0 + 1u]);
                        float x2 = float(xe[k0 + 2u]), x3 = float(xe[k0 + 3u]);
                        float x4 = float(xe[k0 + 4u]), x5 = float(xe[k0 + 5u]);
                        float x6 = float(xe[k0 + 6u]), x7 = float(xe[k0 + 7u]);
                        float sum_x = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);

                        #pragma unroll
                        for (uint r = 0u; r < RPT; ++r) {
                            uint row_idx = exp_base + r;
                            uint w = w_q[row_idx * K_U32 + u];
                            float s = float(scales[row_idx * K_GRP + g]);
                            float b = float(biases[row_idx * K_GRP + g]);
                            float dot =
                                fma(x0, float(w & 15u), fma(x1, float((w >> 4) & 15u),
                                fma(x2, float((w >> 8) & 15u), fma(x3, float((w >> 12) & 15u),
                                fma(x4, float((w >> 16) & 15u), fma(x5, float((w >> 20) & 15u),
                                fma(x6, float((w >> 24) & 15u), x7 * float((w >> 28) & 15u))))))));
                            acc[r] = fma(s, dot, fma(b, sum_x, acc[r]));
                        }
                    }
                    #pragma unroll
                    for (uint r = 0u; r < RPT; ++r) total[r] = fma(sc_e, acc[r], total[r]);
                }

                #pragma unroll
                for (uint r = 0u; r < RPT; ++r) {
                    float rs = simd_sum(total[r]);
                    if (lane == 0u) out[row0 + r] = T(rs);
                }
              )")),
          transpose_bhld_fwht_multi(mx::fast::metal_kernel(
              "cpp_transpose_bhld_fwht_multi",
              {"sdpa", "signs", "l_arr"},
              {"out"},
              R"(
                uint tid = thread_position_in_grid.x;
                uint block = tid >> 5;
                uint lane = tid & 31u;
                constexpr uint BLK = uint(BLOCK);
                constexpr uint VEC = BLK >> 5;
                constexpr float SCALE = (BLK == 256u) ? 0.0625f : ((BLK == 128u) ? 0.0883883476f : 0.125f);
                constexpr uint D_U = uint(HEAD_DIM);
                const uint L_U = uint(l_arr[0]);

                uint tok = block / uint(BPR);
                uint b_in_row = block - tok * uint(BPR);
                uint b = tok / L_U;
                uint u = tok - b * L_U;

                uint s_base = b_in_row * BLK + lane * VEC;
                uint hq = s_base / D_U;
                uint hd = s_base - hq * D_U;
                uint in_base = (((b * uint(H_Q) + hq) * L_U) + u) * D_U + hd;
                uint out_base = block * BLK + lane * VEC;

                float v[VEC];
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    v[i] = float(sdpa[in_base + i]) * float(signs[s_base + i]);
                }
                if (VEC >= 2u) {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; i += 2u) {
                        float a = v[i], c = v[i + 1u];
                        v[i] = a + c; v[i + 1u] = a - c;
                    }
                }
                if (VEC >= 4u) {
                    #pragma unroll
                    for (uint i = 0u; i < VEC; i += 4u) {
                        float a0 = v[i], c0 = v[i + 2u];
                        float a1 = v[i + 1u], c1 = v[i + 3u];
                        v[i] = a0 + c0; v[i + 2u] = a0 - c0;
                        v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
                    }
                }
                if (VEC == 8u) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        float a = v[i], c = v[i + 4u];
                        v[i] = a + c; v[i + 4u] = a - c;
                    }
                }
                #pragma unroll
                for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
                    bool hi = (lane & uint(mask)) != 0u;
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        float p = simd_shuffle_xor(v[i], mask);
                        v[i] = hi ? (p - v[i]) : (v[i] + p);
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < VEC; ++i) {
                    out[out_base + i] = T(v[i] * SCALE);
                }
              )")),
          tree_causal_sdpa(mx::fast::metal_kernel(
              "cpp_tree_causal_sdpa",
              {"q", "k", "v", "tree_masks", "meta"},
              {"out"},
              R"(
                // Single-Dispatch In-Threadgroup Split-K + 2x-GQA-Fused Tree-Causal FlashAttention (M <= 64, ZERO float mask!)
                // NSG=4 simdgroups (128 threads) per (h_grp, u) split the KV sequence in parallel and share each
                // K/V load across GBLK (=2) GQA heads -> 2x lower KV traffic, 24 regs/thread, 100% M5 Max occupancy!
                constexpr uint D_U   = uint(HEAD_DIM);
                constexpr uint VEC   = D_U >> 5;
                constexpr uint REP   = uint(H_Q) / uint(H_KV);
                constexpr uint GBLK  = (REP >= 2u) ? 2u : 1u;
                constexpr uint GRPS_PER_KV = REP / GBLK;
                constexpr uint NSG   = 4u;
                constexpr float SCALE_LOG2 = float(SCALE_NANO) * 1e-9f * 1.4426950408889634f;

                const uint tid   = thread_position_in_threadgroup.x;
                const uint sg    = tid >> 5;
                const uint lane  = tid & 31u;
                const uint u     = threadgroup_position_in_grid.x;
                const uint h_grp = threadgroup_position_in_grid.y;

                const uint PAST   = uint(meta[0]);
                const uint M_U    = uint(meta[1]);
                const uint KV_CAP = uint(meta[2]);
                if (u >= M_U) return;

                const uint hkv = h_grp / GRPS_PER_KV;
                const uint hq0 = h_grp * GBLK;
                const uint kv_head_base = hkv * KV_CAP * D_U + lane * VEC;

                float qv[GBLK][VEC];
                float acc[GBLK][VEC];
                float m_val[GBLK];
                float l_val[GBLK];
                #pragma unroll
                for (uint g = 0u; g < GBLK; ++g) {
                    uint qb = ((hq0 + g) * M_U + u) * D_U + lane * VEC;
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        qv[g][i] = float(q[qb + i]) * SCALE_LOG2;
                        acc[g][i] = 0.0f;
                    }
                    m_val[g] = -3.402823466e+38f;
                    l_val[g] = 0.0f;
                }

                // Phase 1: Split-K Past KV prefix [0 .. PAST - 1] — 100% visible, 2x GQA KV reuse, ZERO mask reads!
                for (uint t = sg; t < PAST; t += NSG) {
                    uint kv_off = kv_head_base + t * D_U;
                    float kv[VEC];
                    float vv[VEC];
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        kv[i] = float(k[kv_off + i]);
                        vv[i] = float(v[kv_off + i]);
                    }
                    #pragma unroll
                    for (uint g = 0u; g < GBLK; ++g) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            dot = fma(qv[g][i], kv[i], dot);
                        }
                        float score = simd_sum(dot);
                        float m_new = metal::max(m_val[g], score);
                        float alpha = (l_val[g] > 0.0f) ? metal::fast::exp2(m_val[g] - m_new) : 0.0f;
                        float p     = metal::fast::exp2(score - m_new);
                        l_val[g] = fma(l_val[g], alpha, p);
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            acc[g][i] = fma(acc[g][i], alpha, p * vv[i]);
                        }
                        m_val[g] = m_new;
                    }
                }

                // Phase 2: Split-K Tree region [PAST .. PAST + M_U - 1] — 64-bit register bitmask, SKIP non-ancestors!
                const uint mask_lo = tree_masks[u * 2u + 0u];
                const uint mask_hi = tree_masks[u * 2u + 1u];
                for (uint j = sg; j < M_U; j += NSG) {
                    bool vis = (j < 32u) ? (((mask_lo >> j) & 1u) != 0u) : (((mask_hi >> (j - 32u)) & 1u) != 0u);
                    if (!vis) continue;
                    uint kv_off = kv_head_base + (PAST + j) * D_U;
                    float kv[VEC];
                    float vv[VEC];
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        kv[i] = float(k[kv_off + i]);
                        vv[i] = float(v[kv_off + i]);
                    }
                    #pragma unroll
                    for (uint g = 0u; g < GBLK; ++g) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            dot = fma(qv[g][i], kv[i], dot);
                        }
                        float score = simd_sum(dot);
                        float m_new = metal::max(m_val[g], score);
                        float alpha = (l_val[g] > 0.0f) ? metal::fast::exp2(m_val[g] - m_new) : 0.0f;
                        float p     = metal::fast::exp2(score - m_new);
                        l_val[g] = fma(l_val[g], alpha, p);
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            acc[g][i] = fma(acc[g][i], alpha, p * vv[i]);
                        }
                        m_val[g] = m_new;
                    }
                }

                // Final in-threadgroup log-sum-exp reduction across NSG=4 simdgroups (only 2 KB shared mem!)
                threadgroup float tg_m[NSG];
                threadgroup float tg_l[NSG];
                threadgroup float tg_o[NSG * D_U];

                #pragma unroll
                for (uint g = 0u; g < GBLK; ++g) {
                    if (lane == 0u) {
                        tg_m[sg] = m_val[g];
                        tg_l[sg] = l_val[g];
                    }
                    #pragma unroll
                    for (uint i = 0u; i < VEC; ++i) {
                        tg_o[sg * D_U + lane * VEC + i] = acc[g][i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sg == 0u) {
                        float gm = tg_m[0];
                        #pragma unroll
                        for (uint s = 1u; s < NSG; ++s) gm = metal::max(gm, tg_m[s]);
                        float gl = 0.0f;
                        float out_v[VEC];
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) out_v[i] = 0.0f;
                        #pragma unroll
                        for (uint s = 0u; s < NSG; ++s) {
                            float ls = tg_l[s];
                            if (ls > 0.0f) {
                                float w = metal::fast::exp2(tg_m[s] - gm);
                                gl = fma(ls, w, gl);
                                #pragma unroll
                                for (uint i = 0u; i < VEC; ++i) {
                                    out_v[i] = fma(tg_o[s * D_U + lane * VEC + i], w, out_v[i]);
                                }
                            }
                        }
                        float inv_l = 1.0f / metal::max(gl, 1e-30f);
                        uint qb = ((hq0 + g) * M_U + u) * D_U + lane * VEC;
                        #pragma unroll
                        for (uint i = 0u; i < VEC; ++i) {
                            out[qb + i] = T(out_v[i] * inv_l);
                        }
                    }
                    if (g + 1u < GBLK) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
              )")),
          dvfs_pacer(mx::fast::metal_kernel(
              "cpp_dvfs_pacer",
              {"h_in"},
              {"h_out"},
              R"(
                uint tid = thread_position_in_grid.x;
                // Pure register-only FMA burst across all GPU cores (0 DRAM reads)
                // to keep macOS GPU DVFS pinned near peak P-state on deep B=1 decode.
                float a0 = 1.0f + float(tid & 31u) * 1e-4f;
                float a1 = 1.0f - float((tid >> 5) & 31u) * 1e-4f;
                float a2 = 1.0002f + float(tid & 15u) * 1e-4f;
                float a3 = 0.9998f - float((tid >> 4) & 15u) * 1e-4f;
                constexpr float c0 = 0.9999f;
                constexpr float d0 = 0.0001f;
                constexpr float c1 = 0.9998f;
                constexpr float d1 = 0.0002f;
                #pragma unroll 8
                for (int it = 0; it < PACER_ITERS; ++it) {
                    a0 = metal::fma(a0, c0, d0);
                    a1 = metal::fma(a1, c1, d1);
                    a2 = metal::fma(a2, c0, d0);
                    a3 = metal::fma(a3, c1, d1);
                    a0 = metal::fma(a0, c1, d1);
                    a1 = metal::fma(a1, c0, d0);
                    a2 = metal::fma(a2, c1, d1);
                    a3 = metal::fma(a3, c0, d0);
                }
                if (tid < uint(N_ELEMS)) {
                    T val = h_in[tid];
                    // Bounded in ~[3.9, 4.1], never equals 1.2345678e38f; prevents DCE
                    // while guaranteeing 100% bit-exact pass-through.
                    float s = a0 + a1 + a2 + a3;
                    h_out[tid] = (s == 1.2345678e38f) ? T(s) : val;
                }
              )")) {}
};

MetalKernels& get_kernels() {
    static MetalKernels inst;
    return inst;
}

struct LayerWeights {
    bool is_deltanet = false;
    int qkv_out_dim = 0;
    int o_in_dim = 0;
    bool has_qkv_bias = false;
    bool has_o_bias = false;
    int qk_norm_mode = 0;
    int qk_eps_nano = 1000;

    std::optional<mx::array> in_norm_w;
    std::optional<mx::array> qkv_w;
    std::optional<mx::array> qkv_s;
    std::optional<mx::array> qkv_b;
    std::optional<mx::array> qkv_bias;
    std::optional<mx::array> q_norm_w;
    std::optional<mx::array> k_norm_w;

    std::optional<mx::array> o_w;
    std::optional<mx::array> o_s;
    std::optional<mx::array> o_b;
    std::optional<mx::array> o_signs;
    std::optional<mx::array> o_bias;

    std::optional<mx::array> gates_w_t;  // [in_dim, total_gates] transposed once for fast matmul!
    std::optional<mx::array> gates_b;

    std::optional<mx::array> post_norm_w;
    std::optional<mx::array> gu_w;
    std::optional<mx::array> gu_s;
    std::optional<mx::array> gu_b;
    std::optional<mx::array> s_mid;
    std::optional<mx::array> down_w;
    std::optional<mx::array> down_s;
    std::optional<mx::array> down_b;

    // Sparse MoE (`SwitchGLU`) fields
    bool is_moe = false;
    int num_experts = 0;
    int top_k = 0;
    bool norm_topk_prob = false;
    int moe_inter_dim = 0;
    bool router_quantized = false;
    int router_bits = 16;
    int router_gs = 64;
    std::optional<mx::array> router_w;  // [in_dim, E] if dense or [E, cols] if quantized
    std::optional<mx::array> router_s;
    std::optional<mx::array> router_b;
    std::optional<mx::array> router_bias;
    std::optional<mx::array> gu_exp_w;
    std::optional<mx::array> gu_exp_s;
    std::optional<mx::array> gu_exp_b;
    std::optional<mx::array> down_exp_w;
    std::optional<mx::array> down_exp_s;
    std::optional<mx::array> down_exp_b;
};

struct LayerCache {
    bool is_deltanet = false;
    int batch_size = 1;
    int h_kv = 2;
    int head_dim = 128;
    int window_size = 64;
    int n_sinks = 4;
    mx::Dtype dtype = mx::bfloat16;

    // Full-KV fields (pre-allocated capacity, updated in-place via slice_update donation!)
    int slot_cursor = 0;
    int capacity = 0;
    std::optional<mx::array> keys_buf;
    std::optional<mx::array> vals_buf;
    std::optional<mx::array> staged_k;
    std::optional<mx::array> staged_v;

    // DeltaNet O(1) fields
    std::optional<mx::array> state_s_t;
    std::optional<mx::array> sink_k;
    std::optional<mx::array> sink_v;
    std::optional<mx::array> slide_k;
    std::optional<mx::array> slide_v;
    std::optional<mx::array> staged_steps;

    void init_full_kv(int B, int hkv, int hd, int init_cap, mx::Dtype dt) {
        is_deltanet = false;
        batch_size = B;
        h_kv = hkv;
        head_dim = hd;
        dtype = dt;
        slot_cursor = 0;
        capacity = ((init_cap + 255) / 256) * 256;
        keys_buf = mx::zeros({B, hkv, capacity, hd}, dt);
        vals_buf = mx::zeros({B, hkv, capacity, hd}, dt);
    }

    void ensure_capacity(int needed) {
        if (needed <= capacity) return;
        int new_cap = std::max(capacity + 512, ((needed + 255) / 256) * 256);
        auto nk = mx::zeros({batch_size, h_kv, new_cap, head_dim}, dtype);
        auto nv = mx::zeros({batch_size, h_kv, new_cap, head_dim}, dtype);
        if (slot_cursor > 0) {
            nk = mx::slice_update(nk, mx::slice(*keys_buf, {0, 0, 0, 0}, {batch_size, h_kv, slot_cursor, head_dim}),
                                  {0, 0, 0, 0}, {batch_size, h_kv, slot_cursor, head_dim});
            nv = mx::slice_update(nv, mx::slice(*vals_buf, {0, 0, 0, 0}, {batch_size, h_kv, slot_cursor, head_dim}),
                                  {0, 0, 0, 0}, {batch_size, h_kv, slot_cursor, head_dim});
        }
        keys_buf = std::move(nk);
        vals_buf = std::move(nv);
        capacity = new_cap;
    }

    void init_deltanet(int B, int hkv, int hd, int win, int sinks, mx::Dtype dt) {
        is_deltanet = true;
        batch_size = B;
        h_kv = hkv;
        head_dim = hd;
        window_size = win;
        n_sinks = std::min(sinks, win / 4);
        dtype = dt;
        state_s_t = mx::zeros({B, hkv, hd, hd}, mx::float32);
        sink_k.reset();
        sink_v.reset();
        slide_k.reset();
        slide_v.reset();
    }

    int dn_window_len() const {
        int n = sink_k.has_value() ? sink_k->shape(2) : 0;
        if (slide_k.has_value()) n += slide_k->shape(2);
        return n;
    }

    std::tuple<int, mx::array, mx::array> dn_build_full_kv(const mx::array& kn, const mx::array& vn) const {
        if (!sink_k.has_value()) {
            return {0, kn, vn};
        }
        if (!slide_k.has_value()) {
            return {
                sink_k->shape(2),
                mx::concatenate({*sink_k, kn}, 2),
                mx::concatenate({*sink_v, vn}, 2),
            };
        }
        int wc = sink_k->shape(2) + slide_k->shape(2);
        return {
            wc,
            mx::concatenate({*sink_k, *slide_k, kn}, 2),
            mx::concatenate({*sink_v, *slide_v, vn}, 2),
        };
    }

    void dn_set_from_combined(const mx::array& fk, const mx::array& fv, int end_len) {
        if (end_len <= 0) {
            sink_k.reset(); sink_v.reset(); slide_k.reset(); slide_v.reset();
            return;
        }
        const int B = batch_size;
        if (n_sinks == 0) {
            int st = std::max(0, end_len - window_size);
            sink_k = mx::slice(fk, {0, 0, st, 0}, {B, h_kv, end_len, head_dim});
            sink_v = mx::slice(fv, {0, 0, st, 0}, {B, h_kv, end_len, head_dim});
            slide_k.reset(); slide_v.reset();
            return;
        }
        if (end_len <= n_sinks) {
            sink_k = mx::slice(fk, {0, 0, 0, 0}, {B, h_kv, end_len, head_dim});
            sink_v = mx::slice(fv, {0, 0, 0, 0}, {B, h_kv, end_len, head_dim});
            slide_k.reset(); slide_v.reset();
            return;
        }
        if (!sink_k.has_value() || sink_k->shape(2) < n_sinks) {
            sink_k = mx::slice(fk, {0, 0, 0, 0}, {B, h_kv, n_sinks, head_dim});
            sink_v = mx::slice(fv, {0, 0, 0, 0}, {B, h_kv, n_sinks, head_dim});
        }
        int n_slide = window_size - n_sinks;
        int sl_st = std::max(n_sinks, end_len - n_slide);
        slide_k = mx::slice(fk, {0, 0, sl_st, 0}, {B, h_kv, end_len, head_dim});
        slide_v = mx::slice(fv, {0, 0, sl_st, 0}, {B, h_kv, end_len, head_dim});
    }

    size_t active_bytes(int logical_tokens_per_user) const {
        const size_t elem_b = (dtype == mx::float32) ? 4 : 2;
        if (is_deltanet) {
            size_t b = size_t(batch_size) * h_kv * head_dim * head_dim * elem_b;
            int w = dn_window_len();
            b += 2ULL * batch_size * h_kv * w * head_dim * elem_b;
            return b;
        }
        int used = std::min(logical_tokens_per_user, slot_cursor);
        return 2ULL * batch_size * h_kv * used * head_dim * elem_b;
    }
};

struct CppSiliconEngine {
    EngineConfig cfg{};
    mx::Dtype dtype = mx::bfloat16;
    std::optional<mx::distributed::Group> tp_group;
    std::optional<mx::array> emb_w;
    std::optional<mx::array> emb_s;
    std::optional<mx::array> emb_b;
    std::optional<mx::array> final_norm_w;
    std::optional<mx::array> lm_w;
    std::optional<mx::array> lm_s;
    std::optional<mx::array> lm_b;
    std::optional<mx::array> inv_freq;
    std::optional<mx::array> dummy_signs;
    std::vector<LayerWeights> layers;

    // Cached topology & linear masks
    std::unordered_map<uint64_t, mx::array> anc_mask_cache;
    std::unordered_map<uint64_t, std::pair<mx::array, mx::array>> dn_tree_cache;
    std::unordered_map<uint64_t, mx::array> dn_lin_mask_cache;
    std::unordered_map<uint64_t, mx::array> dn_lin_meta_cache;
    std::unordered_map<uint64_t, mx::array> pos_lin_meta_cache;
    std::unordered_map<int, mx::array> scalar_i32_cache;
    std::optional<mx::array> zero_mask_buf;
    std::optional<mx::array> tree_zero_buf;  // [128, cap] zeros for M<=128 tree masks (past-context columns)

    explicit CppSiliconEngine(const EngineConfig& c) : cfg(c), dtype(code_to_dtype(c.dtype_code)) {
        layers.resize(c.n_layers);
        dummy_signs = mx::ones({64}, dtype);
        mx::eval(*dummy_signs);
        if (cfg.tp_world_size > 1) {
            if (cfg.tp_group_ptr != nullptr) {
                tp_group = *reinterpret_cast<mx::distributed::Group*>(cfg.tp_group_ptr);
            } else {
                tp_group = mx::distributed::init(true);
            }
        }
    }

    inline mx::array tp_all_sum(const mx::array& x) const {
        if (cfg.tp_world_size <= 1 || !tp_group.has_value()) {
            return x;
        }
        return mx::distributed::all_sum(x, *tp_group);
    }

    mx::array embed(const mx::array& ids) const {
        if (cfg.emb_quantized) {
            auto w = mx::take(*emb_w, ids, 0);
            auto s = mx::take(*emb_s, ids, 0);
            auto b = mx::take(*emb_b, ids, 0);
            return mx::dequantize(w, s, b, cfg.emb_gs, cfg.emb_bits);
        }
        return mx::take(*emb_w, ids, 0);
    }

    mx::array readout_logits(const mx::array& normed) const {
        if (lm_w.has_value()) {
            if (cfg.lm_quantized) {
                return mx::quantized_matmul(normed, *lm_w, *lm_s, *lm_b, true, cfg.lm_gs, cfg.lm_bits);
            }
            return mx::matmul(normed, mx::transpose(*lm_w));
        }
        if (cfg.emb_quantized) {
            return mx::quantized_matmul(normed, *emb_w, *emb_s, *emb_b, true, cfg.emb_gs, cfg.emb_bits);
        }
        return mx::matmul(normed, mx::transpose(*emb_w));
    }

    mx::array readout_argmax(const mx::array& normed) const {
        auto logits_val = readout_logits(normed);
        std::optional<mx::array> logits = std::move(logits_val);
        auto local_idx = mx::argmax(*logits, -1);  // [B, L] uint32
        if (cfg.tp_world_size <= 1 || !cfg.vocab_parallel_lm || !tp_group.has_value()) {
            return local_idx;
        }

        // Vocab-Parallel Exact Global Argmax: 1 tiny all_gather of (8 * B * L) bytes (8B for L=1, 64B for L=8)!
        auto local_val = mx::squeeze(
            mx::take_along_axis(*logits, mx::expand_dims(local_idx, -1), -1),
            -1
        );
        auto val_u32 = mx::view(mx::contiguous(mx::astype(local_val, mx::float32)), mx::uint32);
        auto global_idx = mx::add(local_idx, mx::array(static_cast<uint32_t>(cfg.vocab_offset), mx::uint32));
        auto packed = mx::expand_dims(mx::stack({val_u32, global_idx}, 0), 0);  // [1, 2, B, L] uint32
        auto gathered = mx::distributed::all_gather(packed, *tp_group);         // [W, 2, B, L] uint32

        const int W = cfg.tp_world_size;
        const int B = local_idx.shape(0);
        const int L = local_idx.shape(1);
        auto g_vals_u32 = mx::contiguous(mx::reshape(mx::slice(gathered, {0, 0, 0, 0}, {W, 1, B, L}), {W, B, L}));
        auto g_vals = mx::view(g_vals_u32, mx::float32);
        auto g_idxs = mx::reshape(mx::slice(gathered, {0, 1, 0, 0}, {W, 2, B, L}), {W, B, L});

        if (W == 2) {
            auto v0 = mx::reshape(mx::slice(g_vals, {0, 0, 0}, {1, B, L}), {B, L});
            auto v1 = mx::reshape(mx::slice(g_vals, {1, 0, 0}, {2, B, L}), {B, L});
            auto i0 = mx::reshape(mx::slice(g_idxs, {0, 0, 0}, {1, B, L}), {B, L});
            auto i1 = mx::reshape(mx::slice(g_idxs, {1, 0, 0}, {2, B, L}), {B, L});
            return mx::where(mx::greater(v1, v0), i1, i0);
        }
        auto best_r = mx::argmax(g_vals, 0);
        return mx::squeeze(mx::take_along_axis(g_idxs, mx::expand_dims(best_r, 0), 0), 0);
    }

    mx::array run_transpose_bhld_or_fwht(const mx::array& sdpa, const LayerWeights& lw) {
        int B = sdpa.shape(0), L = sdpa.shape(2);
        if (L == 1) {
            auto flat = mx::reshape(sdpa, {B, 1, lw.o_in_dim});
            return (cfg.quant_mode == 2) ? run_fwht(flat, *lw.o_signs) : flat;
        }
        if (cfg.quant_mode == 2 && (cfg.head_dim % 8 == 0)) {
            int D = lw.o_in_dim;
            int blk = pick_block(D);
            int bpr = D / blk;
            int n_blocks = B * L * bpr;
            return get_kernels().transpose_bhld_fwht_multi(
                {sdpa, *lw.o_signs, get_int_scalar(L)},
                {{B, L, D}},
                {dtype},
                {n_blocks * 32, 1, 1},
                {32, 1, 1},
                {
                    {"T", dtype},
                    {"BPR", bpr},
                    {"BLOCK", blk},
                    {"H_Q", cfg.n_heads},
                    {"HEAD_DIM", cfg.head_dim},
                },
                std::nullopt,
                false,
                {}
            )[0];
        }
        return mx::reshape(mx::transpose(sdpa, {0, 2, 1, 3}), {B, L, lw.o_in_dim});
    }

    mx::array run_fwht(const mx::array& x, const mx::array& signs) const {
        int B = x.shape(0), L = x.shape(1), D = x.shape(2);
        int blk = pick_block(D);
        int bpr = D / blk;
        int n_blocks = B * L * bpr;
        return get_kernels().fwht_multi(
            {x, signs},
            {{B, L, D}},
            {dtype},
            {n_blocks * 32, 1, 1},
            {32, 1, 1},
            {{"T", dtype}, {"BPR", bpr}, {"BLOCK", blk}},
            std::nullopt,
            false,
            {}
        )[0];
    }

    const mx::array& get_int_scalar(int v) {
        auto it = scalar_i32_cache.find(v);
        if (it != scalar_i32_cache.end()) return it->second;
        if (scalar_i32_cache.size() > 4096) scalar_i32_cache.clear();
        mx::array arr({v}, {1}, mx::int32);
        mx::eval(arr);
        return scalar_i32_cache.emplace(v, std::move(arr)).first->second;
    }

    std::pair<mx::array, mx::array> run_residual_rmsnorm_or_fwht(
        const mx::array& h,
        const mx::array& delta,
        const mx::array& w,
        bool force_no_fwht = false,
        bool write_h = true
    ) const {
        int B = h.shape(0), L = h.shape(1), D = h.shape(2);
        int blk = pick_block(D);
        int bpr = D / blk;
        int tg = bpr * 32;
        if (tg > 1024) {
            auto h_new = mx::add(h, delta);
            auto normed = force_no_fwht
                ? mx::fast::rms_norm(h_new, w, cfg.rms_eps)
                : run_rmsnorm_or_fwht(h_new, w);
            return {std::move(h_new), std::move(normed)};
        }
        bool do_fwht = (!force_no_fwht && cfg.quant_mode == 2);
        mx::Shape h_sh = write_h ? mx::Shape{B, L, D} : mx::Shape{1};
        auto outs = get_kernels().residual_rmsnorm_fwht_multi(
            {h, delta, w},
            {h_sh, {B, L, D}},
            {dtype, dtype},
            {B * L * tg, 1, 1},
            {tg, 1, 1},
            {
                {"T", dtype},
                {"BPR", bpr},
                {"BLOCK", blk},
                {"EPS_NANO", cfg.eps_nano},
                {"DO_FWHT", do_fwht ? 1 : 0},
                {"WRITE_H", write_h ? 1 : 0},
            },
            std::nullopt,
            false,
            {}
        );
        return {std::move(outs[0]), std::move(outs[1])};
    }

    mx::array run_rmsnorm_or_fwht(const mx::array& x, const mx::array& w) const {
        if (cfg.quant_mode != 2) {
            return mx::fast::rms_norm(x, w, cfg.rms_eps);
        }
        int B = x.shape(0), L = x.shape(1), D = x.shape(2);
        int blk = pick_block(D);
        int bpr = D / blk;
        int tg = bpr * 32;
        if (tg > 1024) {
            return run_fwht(mx::fast::rms_norm(x, std::nullopt, cfg.rms_eps), w);
        }
        return get_kernels().rmsnorm_fwht_multi(
            {x, w},
            {{B, L, D}},
            {dtype},
            {B * L * tg, 1, 1},
            {tg, 1, 1},
            {{"T", dtype}, {"BPR", bpr}, {"BLOCK", blk}, {"EPS_NANO", cfg.eps_nano}},
            std::nullopt,
            false,
            {}
        )[0];
    }

    mx::array run_swiglu_mid(const mx::array& gu, const std::optional<mx::array>& s_mid) const {
        int B = gu.shape(0), L = gu.shape(1), inter = gu.shape(2) / 2;
        int blk = pick_block(inter);
        int bpr = inter / blk;
        int n_blocks = B * L * bpr;
        bool is_had = (cfg.quant_mode == 2);
        return get_kernels().swiglu_fwht_multi(
            {gu, is_had ? *s_mid : *dummy_signs},
            {{B, L, inter}},
            {dtype},
            {n_blocks * 32, 1, 1},
            {32, 1, 1},
            {{"T", dtype}, {"BPR", bpr}, {"BLOCK", blk}, {"USE_SIGNS", is_had ? 1 : 0}, {"DO_FWHT", is_had ? 1 : 0}},
            std::nullopt,
            false,
            {}
        )[0];
    }

    bool dvfs_pacer_enabled() const {
        if (const char* v = std::getenv("SILICON_DVFS_PACER")) {
            return std::atoi(v) != 0;
        }
        return (cfg.n_layers >= 60 && cfg.hidden_size >= 6144);
    }

    static int dvfs_pacer_stride() {
        if (const char* v = std::getenv("SILICON_DVFS_PACER_STRIDE")) {
            int s = std::atoi(v);
            if (s >= 1 && s <= 64) return s;
        }
        return 16;
    }

    static int dvfs_pacer_iters() {
        if (const char* v = std::getenv("SILICON_DVFS_PACER_ITERS")) {
            int it = std::atoi(v);
            if (it >= 8 && it <= 512) return it;
        }
        return 64;
    }

    mx::array run_dvfs_pacer(const mx::array& x) const {
        int B = x.shape(0), L = x.shape(1), D = x.shape(2);
        int n_elems = B * L * D;
        // 40 M5 Max GPU cores * 4 threadgroups/core * 256 threads = 40,960 threads (<12 us pure register FMA)
        int grid_threads = std::max(40960, ((n_elems + 255) / 256) * 256);
        int iters = dvfs_pacer_iters();
        return get_kernels().dvfs_pacer(
            {x},
            {{B, L, D}},
            {dtype},
            {grid_threads, 1, 1},
            {256, 1, 1},
            {{"T", dtype}, {"N_ELEMS", n_elems}, {"PACER_ITERS", iters}},
            std::nullopt,
            false,
            {}
        )[0];
    }

    mx::array run_proj(
        const mx::array& x,
        const mx::array& w,
        const std::optional<mx::array>& s,
        const std::optional<mx::array>& b,
        const std::optional<mx::array>& bias
    ) const {
        mx::array y = (cfg.quant_mode == 0)
            ? mx::matmul(x, w)  // For dense mode, w is pre-transposed [in, out]
            : mx::quantized_matmul(x, w, *s, *b, true, cfg.group_size, cfg.trunk_bits);
        return bias.has_value() ? mx::add(y, *bias) : y;
    }

    std::vector<mx::array> run_qkv_rope_split(
        const mx::array& qkv,
        int pos_mode,
        const mx::array& pos_meta,
        bool emit_q_raw,
        const LayerWeights& lw
    ) const {
        int B = qkv.shape(0), L = qkv.shape(1);
        int h_all = cfg.n_heads + 2 * cfg.n_kv_heads;
        mx::Shape qraw_sh = emit_q_raw ? mx::Shape{B, cfg.n_heads, L, cfg.head_dim} : mx::Shape{1};
        const mx::array& qw = (lw.qk_norm_mode != 0 && lw.q_norm_w.has_value()) ? *lw.q_norm_w : *dummy_signs;
        const mx::array& kw = (lw.qk_norm_mode != 0 && lw.k_norm_w.has_value()) ? *lw.k_norm_w : *dummy_signs;

        if (lw.qk_norm_mode == 2) {
            return get_kernels().qkv_fullnorm_rope_split(
                {qkv, pos_meta, *inv_freq, qw, kw},
                {
                    {B, cfg.n_heads, L, cfg.head_dim},
                    {B, cfg.n_kv_heads, L, cfg.head_dim},
                    {B, cfg.n_kv_heads, L, cfg.head_dim},
                    qraw_sh,
                },
                {dtype, dtype, dtype, dtype},
                {256, B * L, 3},
                {256, 1, 1},
                {
                    {"T", dtype},
                    {"H_Q", cfg.n_heads},
                    {"H_KV", cfg.n_kv_heads},
                    {"HEAD_DIM", cfg.head_dim},
                    {"POS_MODE", pos_mode},
                    {"EMIT_Q_RAW", emit_q_raw},
                    {"QK_EPS_NANO", lw.qk_eps_nano},
                },
                std::nullopt,
                false,
                {}
            );
        }

        int x_threads = ((L * h_all * 32 + 255) / 256) * 256;
        return get_kernels().qkv_rope_split(
            {qkv, pos_meta, *inv_freq, qw, kw},
            {
                {B, cfg.n_heads, L, cfg.head_dim},
                {B, cfg.n_kv_heads, L, cfg.head_dim},
                {B, cfg.n_kv_heads, L, cfg.head_dim},
                qraw_sh,
            },
            {dtype, dtype, dtype, dtype},
            {x_threads, B, 1},
            {256, 1, 1},
            {
                {"T", dtype},
                {"H_Q", cfg.n_heads},
                {"H_KV", cfg.n_kv_heads},
                {"HEAD_DIM", cfg.head_dim},
                {"POS_MODE", pos_mode},
                {"EMIT_Q_RAW", emit_q_raw},
                {"QK_NORM_MODE", lw.qk_norm_mode},
                {"QK_EPS_NANO", lw.qk_eps_nano},
            },
            std::nullopt,
            false,
            {}
        );
    }

    std::pair<mx::array, mx::array> run_moe_mlp_fused(
        const mx::array& h_in,
        const mx::array& px,
        const LayerWeights& lw,
        const mx::array& next_norm_w,
        bool is_final_layer
    ) {
        const int B = px.shape(0);
        const int L = px.shape(1);
        const int D = px.shape(2);
        const int N_tok = B * L;
        const int k = lw.top_k;
        const int inter = lw.moe_inter_dim;

        auto x_flat = mx::reshape(px, {N_tok, D});
        mx::array logits = lw.router_quantized
            ? mx::quantized_matmul(x_flat, *lw.router_w, *lw.router_s, *lw.router_b, true, lw.router_gs, lw.router_bits)
            : mx::matmul(x_flat, *lw.router_w);

        std::optional<mx::array> inds_opt;
        std::optional<mx::array> scores_opt;
        if (lw.num_experts % 32 == 0 && lw.num_experts <= 256 && k <= 32) {
            // Single zero-barrier register simdgroup kernel fusing Bias + FP32 Softmax + Top-K + Renorm!
            int x_thr = ((N_tok * 32 + 255) / 256) * 256;
            const mx::array& rb = lw.router_bias.has_value() ? *lw.router_bias : *dummy_signs;
            auto r_outs = get_kernels().moe_router_topk(
                {logits, rb, get_int_scalar(N_tok)},
                {{N_tok, k}, {N_tok, k}},
                {mx::uint32, dtype},
                {x_thr, 1, 1},
                {256, 1, 1},
                {
                    {"T", dtype},
                    {"N_EXP", lw.num_experts},
                    {"TOP_K", k},
                    {"HAS_BIAS", lw.router_bias.has_value() ? 1 : 0},
                    {"NORM_TOPK", lw.norm_topk_prob ? 1 : 0},
                },
                std::nullopt,
                false,
                {}
            );
            inds_opt = std::move(r_outs[0]);
            scores_opt = std::move(r_outs[1]);
        } else {
            if (lw.router_bias.has_value()) {
                logits = mx::add(logits, *lw.router_bias);
            }
            auto probs = mx::softmax(logits, -1, /*precise=*/true);
            auto part = mx::argpartition(mx::negative(probs), k - 1, -1);
            auto inds_tmp = mx::slice(part, {0, 0}, {N_tok, k});
            auto sc_tmp = mx::take_along_axis(probs, inds_tmp, -1);
            if (lw.norm_topk_prob) {
                sc_tmp = mx::divide(sc_tmp, mx::sum(sc_tmp, -1, /*keepdims=*/true));
            }
            inds_opt = std::move(inds_tmp);
            scores_opt = mx::astype(sc_tmp, dtype);
        }
        const auto& inds = *inds_opt;
        const auto& scores = *scores_opt;

        const int total_assign = N_tok * k;

        // Pure M5 Max Metal 4 Fused 4-Bit MoE Fast Path (B*L == 1):
        // Fuses gate_up+SwiGLU (1.17x) and down+weighted_combine (1.70x), eliminating
        // 2 intermediate DRAM activation tensors and 2 kernel dispatches per layer!
        static const bool fused_moe_qmv4_en = []() {
            if (const char* v = std::getenv("SILICON_FUSED_MOE_QMV4")) {
                return std::atoi(v) != 0;
            }
            return true;
        }();
        if (fused_moe_qmv4_en && N_tok == 1 && cfg.quant_mode == 1 && cfg.trunk_bits == 4 &&
            cfg.group_size == 64 && !lw.s_mid.has_value() && lw.down_exp_b.has_value() &&
            (inter % 64 == 0) && (D % 64 == 0) && k <= 16) {
            constexpr int dn_rps = 4;
            if (D % dn_rps == 0) {
                // Keep MLX's 552 GB/s gather_qmm + SwiGLU for wide K=4096 gate_up,
                // and use our 1.70x faster 128B-coalesced Metal 4 kernel for narrow-K down_proj + combine!
                auto x_exp = mx::reshape(x_flat, {N_tok, 1, 1, D});
                mx::array gu = mx::gather_qmm(
                    x_exp, *lw.gu_exp_w, *lw.gu_exp_s, lw.gu_exp_b,
                    std::nullopt, inds, true, cfg.group_size, cfg.trunk_bits,
                    "affine", std::nullopt, false
                );
                auto gu_3d = mx::reshape(gu, {N_tok, k, 2 * inter});
                auto inter_act = mx::reshape(run_swiglu_mid(gu_3d, lw.s_mid), {k, inter});
                auto flat_inds = mx::reshape(inds, {k});
                auto flat_scores = mx::reshape(scores, {k});
                auto moe_partial = mx::reshape(
                    get_kernels().moe_down_combine_qmv4(
                        {inter_act, *lw.down_exp_w, *lw.down_exp_s, *lw.down_exp_b, flat_inds, flat_scores},
                        {{D}},
                        {dtype},
                        {(D / dn_rps) * 32, 1, 1},
                        {128, 1, 1},
                        {{"T", dtype}, {"INTER_DIM", inter}, {"HIDDEN_DIM", D}, {"TOP_K", k}, {"ROWS_PER_SG", dn_rps}},
                        std::nullopt,
                        false,
                        {}
                    )[0],
                    {B, L, D}
                );
                if (cfg.tp_world_size > 1) {
                    auto moe_full = tp_all_sum(moe_partial);
                    return run_residual_rmsnorm_or_fwht(h_in, moe_full, next_norm_w, is_final_layer, !is_final_layer);
                }
                return run_residual_rmsnorm_or_fwht(h_in, moe_partial, next_norm_w, is_final_layer, !is_final_layer);
            }
        }

        const bool do_sort = (total_assign >= 64);
        std::optional<mx::array> dn_buf_opt;
        std::optional<mx::array> inv_order_opt;

        if (!do_sort) {
            auto x_exp = mx::reshape(x_flat, {N_tok, 1, 1, D});
            mx::array gu = (cfg.quant_mode == 0)
                ? mx::gather_mm(x_exp, *lw.gu_exp_w, std::nullopt, inds, false)
                : mx::gather_qmm(x_exp, *lw.gu_exp_w, *lw.gu_exp_s, lw.gu_exp_b,
                                 std::nullopt, inds, true, cfg.group_size, cfg.trunk_bits,
                                 "affine", std::nullopt, false);
            auto gu_3d = mx::reshape(gu, {N_tok, k, 2 * inter});
            auto inter_act = run_swiglu_mid(gu_3d, lw.s_mid);
            auto inter_exp = mx::reshape(inter_act, {N_tok, k, 1, inter});
            mx::array dn = (cfg.quant_mode == 0)
                ? mx::gather_mm(inter_exp, *lw.down_exp_w, std::nullopt, inds, false)
                : mx::gather_qmm(inter_exp, *lw.down_exp_w, *lw.down_exp_s, lw.down_exp_b,
                                 std::nullopt, inds, true, cfg.group_size, cfg.trunk_bits,
                                 "affine", std::nullopt, false);
            dn_buf_opt = mx::reshape(dn, {N_tok, k, D});
        } else if (lw.num_experts <= 256) {
            auto flat_inds = mx::reshape(inds, {total_assign});
            auto sort_outs = get_kernels().moe_counting_sort(
                {flat_inds, get_int_scalar(total_assign)},
                {{total_assign}, {total_assign}, {total_assign}},
                {mx::uint32, mx::uint32, mx::uint32},
                {256, 1, 1},
                {256, 1, 1},
                {{"TOP_K", k}},
                std::nullopt,
                false,
                {}
            );
            const auto& tok_gather = sort_outs[0];
            const auto& idx_sorted = sort_outs[1];
            inv_order_opt = std::move(sort_outs[2]);

            // Hardware NAX crossover: when avg tokens/expert >= mult, materialize x_sorted to trigger
            // MLX's block-grouped `gather_qmm_rhs` NAX tensor-core kernel; below crossover,
            // zero-copy `lhs_indices = tok_gather` avoids the [N*k, D] activation copy!
            static const int env_rhs_mult = []() {
                if (const char* v = std::getenv("SILICON_MOE_RHS_NAX_MULT")) {
                    int m = std::atoi(v);
                    if (m >= 1 && m <= 16) return m;
                }
                return 3;
            }();
            const bool use_rhs_nax = (total_assign >= env_rhs_mult * lw.num_experts);
            mx::array gu = [&]() {
                if (use_rhs_nax) {
                    auto x_sorted = mx::reshape(mx::take(x_flat, tok_gather, 0), {total_assign, 1, D});
                    return (cfg.quant_mode == 0)
                        ? mx::gather_mm(x_sorted, *lw.gu_exp_w, std::nullopt, idx_sorted, true)
                        : mx::gather_qmm(x_sorted, *lw.gu_exp_w, *lw.gu_exp_s, lw.gu_exp_b,
                                         std::nullopt, idx_sorted, true, cfg.group_size, cfg.trunk_bits,
                                         "affine", std::nullopt, true);
                }
                auto x_3d = mx::reshape(x_flat, {N_tok, 1, D});
                return (cfg.quant_mode == 0)
                    ? mx::gather_mm(x_3d, *lw.gu_exp_w, tok_gather, idx_sorted, true)
                    : mx::gather_qmm(x_3d, *lw.gu_exp_w, *lw.gu_exp_s, lw.gu_exp_b,
                                     tok_gather, idx_sorted, true, cfg.group_size, cfg.trunk_bits,
                                     "affine", std::nullopt, true);
            }();
            auto gu_3d = mx::reshape(gu, {total_assign, 1, 2 * inter});
            auto inter_act = run_swiglu_mid(gu_3d, lw.s_mid);
            mx::array dn = (cfg.quant_mode == 0)
                ? mx::gather_mm(inter_act, *lw.down_exp_w, std::nullopt, idx_sorted, true)
                : mx::gather_qmm(inter_act, *lw.down_exp_w, *lw.down_exp_s, lw.down_exp_b,
                                 std::nullopt, idx_sorted, true, cfg.group_size, cfg.trunk_bits,
                                 "affine", std::nullopt, true);
            dn_buf_opt = std::move(dn);
        } else {
            auto flat_inds = mx::reshape(inds, {total_assign});
            auto order = mx::argsort(flat_inds);
            inv_order_opt = mx::astype(mx::argsort(order), mx::uint32);
            auto tok_gather = mx::astype(mx::floor_divide(order, mx::array(k, order.dtype())), mx::uint32);
            auto idx_sorted = mx::take(flat_inds, order, 0);

            auto x_3d = mx::reshape(x_flat, {N_tok, 1, D});
            mx::array gu = (cfg.quant_mode == 0)
                ? mx::gather_mm(x_3d, *lw.gu_exp_w, tok_gather, idx_sorted, true)
                : mx::gather_qmm(x_3d, *lw.gu_exp_w, *lw.gu_exp_s, lw.gu_exp_b,
                                 tok_gather, idx_sorted, true, cfg.group_size, cfg.trunk_bits,
                                 "affine", std::nullopt, true);
            auto gu_3d = mx::reshape(gu, {total_assign, 1, 2 * inter});
            auto inter_act = run_swiglu_mid(gu_3d, lw.s_mid);
            mx::array dn = (cfg.quant_mode == 0)
                ? mx::gather_mm(inter_act, *lw.down_exp_w, std::nullopt, idx_sorted, true)
                : mx::gather_qmm(inter_act, *lw.down_exp_w, *lw.down_exp_s, lw.down_exp_b,
                                 std::nullopt, idx_sorted, true, cfg.group_size, cfg.trunk_bits,
                                 "affine", std::nullopt, true);
            dn_buf_opt = std::move(dn);
        }

        const int blk = pick_block(D);
        const int bpr = D / blk;
        const int tg = bpr * 32;
        if (cfg.tp_world_size > 1) {
            std::optional<mx::array> moe_partial;
            if (tg <= 1024 && k <= 16) {
                const bool use_inv = inv_order_opt.has_value();
                const mx::array& inv_arr = use_inv ? *inv_order_opt : inds;
                auto c_outs = get_kernels().moe_combine_residual_rmsnorm_fwht(
                    {h_in, *dn_buf_opt, scores, inv_arr, next_norm_w},
                    {{B, L, D}, {1}},
                    {dtype, dtype},
                    {N_tok * tg, 1, 1},
                    {tg, 1, 1},
                    {
                        {"T", dtype},
                        {"BPR", bpr},
                        {"BLOCK", blk},
                        {"TOP_K", k},
                        {"EPS_NANO", cfg.eps_nano},
                        {"DO_RESIDUAL", 0},
                        {"DO_NORM", 0},
                        {"DO_FWHT", 0},
                        {"USE_INV", use_inv ? 1 : 0},
                        {"WRITE_H", 1},
                    },
                    std::nullopt,
                    false,
                    {}
                );
                moe_partial = std::move(c_outs[0]);
            } else {
                mx::array dn_3d = inv_order_opt.has_value()
                    ? mx::reshape(mx::take(mx::reshape(*dn_buf_opt, {total_assign, D}), *inv_order_opt, 0), {N_tok, k, D})
                    : *dn_buf_opt;
                auto weighted = mx::multiply(dn_3d, mx::expand_dims(scores, -1));
                moe_partial = mx::astype(mx::reshape(mx::sum(weighted, 1), {B, L, D}), dtype);
            }
            auto moe_full = tp_all_sum(*moe_partial);
            return run_residual_rmsnorm_or_fwht(h_in, moe_full, next_norm_w, is_final_layer, !is_final_layer);
        }

        if (tg <= 1024 && k <= 16) {
            const bool do_fwht = (!is_final_layer && cfg.quant_mode == 2);
            const bool write_h = !is_final_layer;
            const bool use_inv = inv_order_opt.has_value();
            const mx::array& inv_arr = use_inv ? *inv_order_opt : inds;
            mx::Shape h_sh = write_h ? mx::Shape{B, L, D} : mx::Shape{1};
            auto c_outs = get_kernels().moe_combine_residual_rmsnorm_fwht(
                {h_in, *dn_buf_opt, scores, inv_arr, next_norm_w},
                {h_sh, {B, L, D}},
                {dtype, dtype},
                {N_tok * tg, 1, 1},
                {tg, 1, 1},
                {
                    {"T", dtype},
                    {"BPR", bpr},
                    {"BLOCK", blk},
                    {"TOP_K", k},
                    {"EPS_NANO", cfg.eps_nano},
                    {"DO_RESIDUAL", 1},
                    {"DO_NORM", 1},
                    {"DO_FWHT", do_fwht ? 1 : 0},
                    {"USE_INV", use_inv ? 1 : 0},
                    {"WRITE_H", write_h ? 1 : 0},
                },
                std::nullopt,
                false,
                {}
            );
            return {std::move(c_outs[0]), std::move(c_outs[1])};
        }

        mx::array dn_3d = inv_order_opt.has_value()
            ? mx::reshape(mx::take(mx::reshape(*dn_buf_opt, {total_assign, D}), *inv_order_opt, 0), {N_tok, k, D})
            : *dn_buf_opt;
        auto weighted = mx::multiply(dn_3d, mx::expand_dims(scores, -1));
        auto moe_out = mx::astype(mx::reshape(mx::sum(weighted, 1), {B, L, D}), dtype);
        return run_residual_rmsnorm_or_fwht(h_in, moe_out, next_norm_w, is_final_layer, !is_final_layer);
    }

    const mx::array& get_pos_lin_meta(int L, int offset) {
        uint64_t key = (uint64_t(uint32_t(L)) << 32) | uint32_t(offset);
        auto it = pos_lin_meta_cache.find(key);
        if (it != pos_lin_meta_cache.end()) return it->second;
        if (pos_lin_meta_cache.size() > 8192) pos_lin_meta_cache.clear();
        mx::array arr({L, offset}, {2}, mx::int32);
        mx::eval(arr);
        auto [ins, _] = pos_lin_meta_cache.emplace(key, std::move(arr));
        return ins->second;
    }

    const mx::array& get_dn_lin_meta(int L, int w_cur, int w_full) {
        uint64_t key = (uint64_t(L) << 40) | (uint64_t(w_cur) << 20) | uint64_t(w_full);
        auto it = dn_lin_meta_cache.find(key);
        if (it != dn_lin_meta_cache.end()) return it->second;
        mx::array arr({L, w_cur, w_full, 0}, {4}, mx::int32);
        mx::eval(arr);
        auto [ins, _] = dn_lin_meta_cache.emplace(key, std::move(arr));
        return ins->second;
    }

    const mx::array& get_dn_lin_mask(int w_cur, int L) {
        uint64_t key = (uint64_t(w_cur) << 16) | uint64_t(L);
        auto it = dn_lin_mask_cache.find(key);
        if (it != dn_lin_mask_cache.end()) return it->second;
        int w_full = w_cur + L;
        int n_slide = cfg.window_size - cfg.n_sinks;
        std::vector<float> buf(size_t(L) * w_full, -1e4f);
        for (int q = 0; q < L; ++q) {
            int qi = w_cur + q;
            for (int k = 0; k <= qi; ++k) {
                if (k < cfg.n_sinks || (qi - k) < n_slide) {
                    buf[q * w_full + k] = 0.0f;
                }
            }
        }
        auto m = mx::astype(mx::array(buf.begin(), {1, 1, L, w_full}, mx::float32), dtype);
        mx::eval(m);
        auto [ins, _] = dn_lin_mask_cache.emplace(key, std::move(m));
        return ins->second;
    }

    static uint64_t pack_tree_key(const int32_t* parents, int L) {
        uint64_t k = uint64_t(L);
        for (int i = 1; i < L; ++i) {
            k = (k << 4) | uint64_t(parents[i] & 15);
        }
        return k;
    }

    std::pair<mx::array, std::optional<std::pair<mx::array, mx::array>>> get_tree_masks(
        const int32_t* parents,
        const int32_t* depths,
        int L,
        int dn_w_cur
    ) {
        uint64_t p_key = pack_tree_key(parents, L);
        auto it_a = anc_mask_cache.find(p_key);
        bool anc_mat[16][16] = {};
        for (int u = 0; u < L; ++u) {
            anc_mat[u][u] = true;
            int p = parents[u];
            if (p >= 0) {
                for (int v = 0; v <= p; ++v) anc_mat[u][v] = anc_mat[u][v] || anc_mat[p][v];
            }
        }
        if (it_a == anc_mask_cache.end()) {
            std::vector<float> af(L * L, -1e4f);
            for (int u = 0; u < L; ++u) {
                for (int v = 0; v < L; ++v) {
                    if (anc_mat[u][v]) af[u * L + v] = 0.0f;
                }
            }
            auto am = mx::astype(mx::array(af.begin(), {L, L}, mx::float32), dtype);
            mx::eval(am);
            it_a = anc_mask_cache.emplace(p_key, std::move(am)).first;
        }

        if (dn_w_cur < 0) {
            return {it_a->second, std::nullopt};
        }
        uint64_t dn_key = (p_key << 8) ^ uint64_t(dn_w_cur & 255);
        auto it_d = dn_tree_cache.find(dn_key);
        if (it_d == dn_tree_cache.end()) {
            int w_full = dn_w_cur + L;
            int n_slide = cfg.window_size - cfg.n_sinks;
            std::vector<float> mf(size_t(L) * w_full, -1e4f);
            for (int u = 0; u < L; ++u) {
                for (int k = 0; k < dn_w_cur; ++k) {
                    if (k < cfg.n_sinks || ((dn_w_cur + depths[u]) - k) < n_slide) {
                        mf[u * w_full + k] = 0.0f;
                    }
                }
                for (int v = 0; v < L; ++v) {
                    if (anc_mat[u][v]) mf[u * w_full + dn_w_cur + v] = 0.0f;
                }
            }
            auto wm = mx::astype(mx::array(mf.begin(), {1, 1, L, w_full}, mx::float32), dtype);
            std::vector<int32_t> meta_v;
            meta_v.reserve(4 + 2 * L);
            meta_v.push_back(L);
            meta_v.push_back(dn_w_cur);
            meta_v.push_back(w_full);
            meta_v.push_back(1);
            for (int u = 0; u < L; ++u) meta_v.push_back(parents[u]);
            for (int u = 0; u < L; ++u) meta_v.push_back(depths[u]);
            auto mm = mx::array(meta_v.begin(), {int(meta_v.size())}, mx::int32);
            mx::eval({wm, mm});
            it_d = dn_tree_cache.emplace(dn_key, std::make_pair(std::move(wm), std::move(mm))).first;
        }
        return {it_a->second, it_d->second};
    }

    // Core N-layer forward pass supporting B>=1 prefill, B>=1 linear decode/spec, B==1 tree verify,
    // custom bitmask Tree-Causal FlashAttention (M<=64), EAGLE-3 aux layer capture, and Mirror-SD split!
    mx::array forward_layers(
        mx::array h,
        std::vector<LayerCache>& caches,
        int pos_mode,                          // 0 = B==1 linear, 1 = B==1 tree, 2 = B>=1 batch_offsets
        const mx::array& pos_meta,
        const std::string& full_kv_mask_mode,  // "" or "causal"
        const std::optional<mx::array>& full_kv_mask_arr,
        const std::optional<std::pair<mx::array, mx::array>>& dn_tree_info,
        bool is_prefill_chunk,
        bool stage_speculative,
        const std::optional<mx::array>& tree_bitmask_arr = std::nullopt,
        int start_layer = 0,
        int end_layer = -1,
        const std::vector<int>* capture_layers = nullptr,
        std::vector<std::optional<mx::array>>* captured_h = nullptr,
        std::optional<mx::array>* out_raw_h = nullptr,
        const std::optional<mx::array>& init_nx = std::nullopt
    ) {
        const int B = h.shape(0);
        const int L = h.shape(1);
        const int rep = cfg.n_heads / cfg.n_kv_heads;
        const int n_sgs = cfg.n_kv_heads * cfg.head_dim;
        const int lay_start = std::max(0, start_layer);
        const int lay_end = (end_layer < 0 || end_layer > cfg.n_layers) ? cfg.n_layers : end_layer;
        if (lay_start >= lay_end) {
            if (out_raw_h) *out_raw_h = h;
            return init_nx.has_value() ? *init_nx : h;
        }

        const bool use_tree_flash = (
            tree_bitmask_arr.has_value() && B == 1 && L <= 64 &&
            (cfg.head_dim == 64 || cfg.head_dim == 128 || cfg.head_dim == 256)
        );
        const int scale_nano = static_cast<int>(std::llround(double(cfg.attn_scale) * 1e9));

        const bool use_dvfs_pacer = (B == 1 && L == 1 && !is_prefill_chunk && dvfs_pacer_enabled());
        const int pacer_stride = use_dvfs_pacer ? dvfs_pacer_stride() : 0;

        mx::array nx = init_nx.has_value()
            ? *init_nx
            : run_rmsnorm_or_fwht(h, *layers[lay_start].in_norm_w);
        for (int idx = lay_start; idx < lay_end; ++idx) {
            const auto& lw = layers[idx];
            auto& lc = caches[idx];
            auto qkv = run_proj(nx, *lw.qkv_w, lw.qkv_s, lw.qkv_b, lw.qkv_bias);
            auto parts = run_qkv_rope_split(qkv, pos_mode, pos_meta, lw.is_deltanet, lw);
            const auto& q_rope = parts[0];
            const auto& k_rope = parts[1];
            const auto& v_raw  = parts[2];
            const auto& q_raw  = parts[3];

            std::optional<mx::array> attn_out;

            if (!lw.is_deltanet) {
                lc.ensure_capacity(lc.slot_cursor + L);
                int prev = lc.slot_cursor;
                if (stage_speculative && B == 1) {
                    lc.staged_k = k_rope;
                    lc.staged_v = v_raw;
                }
                lc.keys_buf = mx::slice_update(*lc.keys_buf, k_rope, {0, 0, prev, 0}, {B, cfg.n_kv_heads, prev + L, cfg.head_dim});
                lc.vals_buf = mx::slice_update(*lc.vals_buf, v_raw,  {0, 0, prev, 0}, {B, cfg.n_kv_heads, prev + L, cfg.head_dim});
                lc.slot_cursor = prev + L;

                std::optional<mx::array> sdpa;
                if (use_tree_flash) {
                    const int kv_cap = lc.keys_buf->shape(2);
                    int32_t meta_vals[3] = {prev, L, kv_cap};
                    mx::array meta_arr(meta_vals, {3}, mx::int32);
                    const int gblk = (rep >= 2) ? 2 : 1;
                    sdpa = get_kernels().tree_causal_sdpa(
                        {q_rope, *lc.keys_buf, *lc.vals_buf, *tree_bitmask_arr, meta_arr},
                        {{1, cfg.n_heads, L, cfg.head_dim}},
                        {dtype},
                        {L * 128, cfg.n_heads / gblk, 1},
                        {128, 1, 1},
                        {
                            {"T", dtype},
                            {"H_Q", cfg.n_heads},
                            {"H_KV", cfg.n_kv_heads},
                            {"HEAD_DIM", cfg.head_dim},
                            {"SCALE_NANO", scale_nano},
                        },
                        std::nullopt,
                        false,
                        {}
                    )[0];
                } else {
                    auto k_view = mx::slice(*lc.keys_buf, {0, 0, 0, 0}, {B, cfg.n_kv_heads, lc.slot_cursor, cfg.head_dim});
                    auto v_view = mx::slice(*lc.vals_buf, {0, 0, 0, 0}, {B, cfg.n_kv_heads, lc.slot_cursor, cfg.head_dim});
                    sdpa = mx::fast::scaled_dot_product_attention(
                        q_rope, k_view, v_view, cfg.attn_scale, -1, full_kv_mask_mode, full_kv_mask_arr
                    );
                }
                auto o_in = run_transpose_bhld_or_fwht(*sdpa, lw);
                attn_out = run_proj(o_in, *lw.o_w, lw.o_s, lw.o_b, lw.o_bias);
            } else {
                auto gate_logits = mx::add(mx::matmul(nx, *lw.gates_w_t), *lw.gates_b);
                if (is_prefill_chunk) {
                    int w_prev = lc.dn_window_len();
                    auto [_, cat_k, cat_v] = lc.dn_build_full_kv(k_rope, v_raw);
                    std::optional<mx::array> loc_out;
                    if (w_prev == 0) {
                        loc_out = mx::fast::scaled_dot_product_attention(
                            q_rope, cat_k, cat_v, cfg.attn_scale, -1, (L > 1) ? "causal" : "", std::nullopt
                        );
                    } else {
                        auto q_pos = mx::reshape(mx::arange(w_prev, w_prev + L, mx::int32), {L, 1});
                        auto k_pos = mx::reshape(mx::arange(0, w_prev + L, mx::int32), {1, w_prev + L});
                        auto cm = mx::where(
                            mx::greater_equal(q_pos, k_pos),
                            mx::array(0.0f, dtype),
                            mx::array(-1e4f, dtype)
                        );
                        loc_out = mx::fast::scaled_dot_product_attention(
                            q_rope, cat_k, cat_v, cfg.attn_scale, -1, "", cm
                        );
                        // Readout accumulated S_t memory for subsequent 4K prefill chunks
                        auto qf = mx::astype(q_raw, mx::float32);
                        auto pos_q = mx::where(mx::greater_equal(qf, mx::array(0.0f)), mx::add(qf, mx::array(1.0f)), mx::exp(qf));
                        auto nq = mx::rsqrt(mx::add(mx::sum(mx::multiply(pos_q, pos_q), -1, true), mx::array(1e-6f)));
                        auto pqt = mx::reshape(mx::multiply(pos_q, nq), {B, cfg.n_kv_heads, rep * L, cfg.head_dim});
                        auto mem = mx::reshape(mx::matmul(pqt, mx::transpose(*lc.state_s_t, {0, 1, 3, 2})),
                                               {B, cfg.n_heads, L, cfg.head_dim});
                        auto mg_slice = mx::slice(gate_logits, {0, 0, 2 * cfg.n_kv_heads}, {B, L, 2 * cfg.n_kv_heads + cfg.n_heads});
                        auto mg = mx::expand_dims(mx::transpose(mx::sigmoid(mg_slice), {0, 2, 1}), -1);
                        loc_out = mx::add(*loc_out, mx::multiply(mg, mx::astype(mem, dtype)));
                    }
                    int total_len = w_prev + L;
                    if (total_len > cfg.window_size) {
                        int n_evict = total_len - cfg.window_size;
                        int ev_st = cfg.n_sinks;
                        int ev_en = cfg.n_sinks + n_evict;
                        auto ev_k = mx::slice(cat_k, {0, 0, ev_st, 0}, {B, cfg.n_kv_heads, ev_en, cfg.head_dim});
                        auto ev_v = mx::slice(cat_v, {0, 0, ev_st, 0}, {B, cfg.n_kv_heads, ev_en, cfg.head_dim});
                        std::optional<mx::array> ev_g;
                        if (w_prev > 0) {
                            int g_dim = gate_logits.shape(2);
                            auto g0 = mx::broadcast_to(mx::slice(gate_logits, {0, 0, 0}, {B, 1, g_dim}), {B, w_prev, g_dim});
                            auto gcat = mx::concatenate({g0, gate_logits}, 1);
                            ev_g = mx::slice(gcat, {0, ev_st, 0}, {B, ev_en, g_dim});
                        } else {
                            ev_g = mx::slice(gate_logits, {0, ev_st, 0}, {B, ev_en, gate_logits.shape(2)});
                        }
                        lc.state_s_t = get_kernels().deltanet_prefill(
                            {*lc.state_s_t, ev_k, ev_v, *ev_g, get_int_scalar(n_evict)},
                            {{B, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim}},
                            {mx::float32},
                            {n_sgs * 32, B, 1},
                            {128, 1, 1},
                            {{"T", dtype}, {"H_KV", cfg.n_kv_heads}, {"H_Q", cfg.n_heads}, {"HEAD_DIM", cfg.head_dim}},
                            std::nullopt,
                            false,
                            {}
                        )[0];
                    }
                    lc.dn_set_from_combined(cat_k, cat_v, total_len);
                    auto o_in = run_transpose_bhld_or_fwht(*loc_out, lw);
                    attn_out = run_proj(o_in, *lw.o_w, lw.o_s, lw.o_b, lw.o_bias);
                } else {
                    auto [w_cur, full_k, full_v] = lc.dn_build_full_kv(k_rope, v_raw);
                    int w_full = w_cur + L;
                    std::optional<mx::array> loc_out;
                    const mx::array* meta_ptr = nullptr;

                    if (dn_tree_info.has_value()) {
                        loc_out = mx::fast::scaled_dot_product_attention(
                            q_rope, full_k, full_v, cfg.attn_scale, -1, "", dn_tree_info->first
                        );
                        meta_ptr = &(dn_tree_info->second);
                    } else if (L == 1) {
                        mx::array att_k = full_k;
                        mx::array att_v = full_v;
                        if (w_full > cfg.window_size) {
                            int n_slide = cfg.window_size - cfg.n_sinks;
                            auto sk_tail = mx::slice(full_k, {0, 0, w_full - n_slide, 0}, {B, cfg.n_kv_heads, w_full, cfg.head_dim});
                            auto sv_tail = mx::slice(full_v, {0, 0, w_full - n_slide, 0}, {B, cfg.n_kv_heads, w_full, cfg.head_dim});
                            if (cfg.n_sinks > 0) {
                                att_k = mx::concatenate({*lc.sink_k, sk_tail}, 2);
                                att_v = mx::concatenate({*lc.sink_v, sv_tail}, 2);
                            } else {
                                att_k = sk_tail;
                                att_v = sv_tail;
                            }
                        }
                        loc_out = mx::fast::scaled_dot_product_attention(
                            q_rope, att_k, att_v, cfg.attn_scale, -1, "", std::nullopt
                        );
                        meta_ptr = &get_dn_lin_meta(1, w_cur, w_full);
                    } else {
                        const auto& wm = get_dn_lin_mask(w_cur, L);
                        loc_out = mx::fast::scaled_dot_product_attention(
                            q_rope, full_k, full_v, cfg.attn_scale, -1, "", wm
                        );
                        meta_ptr = &get_dn_lin_meta(L, w_cur, w_full);
                    }

                    mx::Shape step_sh = (B == 1)
                        ? mx::Shape{L, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim}
                        : mx::Shape{B, L, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim};

                    auto dn_outs = get_kernels().deltanet_step(
                        {*lc.state_s_t, q_raw, full_k, full_v, gate_logits, *loc_out, *meta_ptr},
                        {{B, L, lw.o_in_dim}, step_sh},
                        {dtype, mx::float32},
                        {n_sgs * 32, B, 1},
                        {128, 1, 1},
                        {
                            {"T", dtype},
                            {"H_KV", cfg.n_kv_heads},
                            {"H_Q", cfg.n_heads},
                            {"REP", rep},
                            {"HEAD_DIM", cfg.head_dim},
                            {"WIN_SIZE", cfg.window_size},
                            {"N_SINKS", cfg.n_sinks},
                        },
                        std::nullopt,
                        false,
                        {}
                    );
                    if (stage_speculative) {
                        lc.staged_steps = dn_outs[1];
                        lc.staged_k = k_rope;
                        lc.staged_v = v_raw;
                    } else {
                        if (B == 1) {
                            lc.state_s_t = (L == 1)
                                ? mx::reshape(dn_outs[1], {1, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim})
                                : mx::slice(dn_outs[1], {L - 1, 0, 0, 0}, {L, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim});
                        } else {
                            auto sl = mx::slice(dn_outs[1], {0, L - 1, 0, 0, 0}, {B, L, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim});
                            lc.state_s_t = mx::reshape(sl, {B, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim});
                        }
                        lc.dn_set_from_combined(full_k, full_v, w_full);
                    }
                    auto o_in = (cfg.quant_mode == 2) ? run_fwht(dn_outs[0], *lw.o_signs) : dn_outs[0];
                    attn_out = run_proj(o_in, *lw.o_w, lw.o_s, lw.o_b, lw.o_bias);
                }
            }

            // Tensor-Parallel all_sum of partial attention output before residual + post-norm
            if (cfg.tp_world_size > 1) {
                attn_out = tp_all_sum(*attn_out);
            }

            // Fused Post-Attention Residual + Post-Norm (+ optional FWHT)
            auto [h_mid, px] = run_residual_rmsnorm_or_fwht(h, *attn_out, *lw.post_norm_w);
            h = std::move(h_mid);

            const bool is_final = (idx + 1 == cfg.n_layers);
            const mx::array& next_norm_ref = is_final ? *final_norm_w : *layers[idx + 1].in_norm_w;
            if (lw.is_moe) {
                auto [h_next, nx_next] = run_moe_mlp_fused(h, px, lw, next_norm_ref, is_final);
                h = std::move(h_next);
                nx = std::move(nx_next);
            } else {
                auto gu = run_proj(px, *lw.gu_w, lw.gu_s, lw.gu_b, std::nullopt);
                auto inter = run_swiglu_mid(gu, lw.s_mid);
                auto dn = run_proj(inter, *lw.down_w, lw.down_s, lw.down_b, std::nullopt);
                if (cfg.tp_world_size > 1) {
                    dn = tp_all_sum(dn);
                }
                auto [h_next, nx_next] = run_residual_rmsnorm_or_fwht(h, dn, next_norm_ref, is_final, !is_final);
                h = std::move(h_next);
                nx = std::move(nx_next);
            }
            if (capture_layers && captured_h) {
                for (size_t ci = 0; ci < capture_layers->size(); ++ci) {
                    if ((*capture_layers)[ci] == idx) {
                        (*captured_h)[ci] = h;
                    }
                }
            }
            if (use_dvfs_pacer && ((idx + 1) % pacer_stride == 0) && (idx + 1 < lay_end)) {
                nx = run_dvfs_pacer(nx);
            }
        }
        if (out_raw_h) *out_raw_h = h;
        return nx;
    }

    std::vector<LayerCache> create_caches(int B, int init_cap) const {
        std::vector<LayerCache> caches(cfg.n_layers);
        for (int i = 0; i < cfg.n_layers; ++i) {
            if (layers[i].is_deltanet) {
                caches[i].init_deltanet(B, cfg.n_kv_heads, cfg.head_dim, cfg.window_size, cfg.n_sinks, dtype);
            } else {
                caches[i].init_full_kv(B, cfg.n_kv_heads, cfg.head_dim, init_cap, dtype);
            }
        }
        return caches;
    }

    bool has_any_deltanet() const {
        for (const auto& l : layers) {
            if (l.is_deltanet) return true;
        }
        return false;
    }

    bool has_any_moe() const {
        for (const auto& l : layers) {
            if (l.is_moe && l.num_experts >= 16) return true;
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// Large-M (M <= 128) Speculative Tree Verification helpers
//   - exact tree-structured causal attention mask [1, 1, M, past_len + M]
//     (past context fully visible, tree region = ancestor-or-self only)
//   - per-node RoPE positions (past_len + depth[u])
//   - parent-index greedy path walk (exact greedy acceptance)
//   - KV scatter/gather compaction of the winning branch into contiguous slots
// ---------------------------------------------------------------------------
constexpr int kMaxTreeNodes = 128;

struct PendingTreeVerify {
    bool active = false;
    int M = 0;
    std::vector<int32_t> toks, pars, deps;
    std::optional<mx::array> nx;  // [1, M, H] final-normed hidden
    std::optional<mx::array> pr;  // [1, M] uint32 greedy target predictions
    std::vector<std::optional<mx::array>> captured_h;  // optional EAGLE-3 aux layer hidden states [1, M, H]
};

inline bool use_tree_flash_sdpa_env() {
    if (const char* v = std::getenv("SILICON_TREE_FLASH_SDPA")) {
        return std::atoi(v) != 0;
    }
    return true;
}

inline mx::array build_tree_bitmasks(const int32_t* pars, int M) {
    std::vector<uint64_t> bits(M, 0ULL);
    for (int u = 0; u < M; ++u) {
        bits[u] = (1ULL << u);
        const int p = pars[u];
        if (p >= 0) bits[u] |= bits[p];
    }
    std::vector<uint32_t> packed(size_t(M) * 2u, 0u);
    for (int u = 0; u < M; ++u) {
        packed[size_t(u) * 2u + 0u] = static_cast<uint32_t>(bits[u] & 0xFFFFFFFFULL);
        packed[size_t(u) * 2u + 1u] = static_cast<uint32_t>((bits[u] >> 32) & 0xFFFFFFFFULL);
    }
    return mx::array(packed.data(), {M, 2}, mx::uint32);
}

inline mx::array zeros_prefix_cols(CppSiliconEngine* eng, int rows, int past) {
    if (!eng->tree_zero_buf.has_value() || eng->tree_zero_buf->shape(1) < past) {
        int cap = std::max(8192, past + 2048);
        eng->tree_zero_buf = mx::zeros({kMaxTreeNodes, cap}, eng->dtype);
        mx::eval(*eng->tree_zero_buf);
    }
    return mx::slice(*eng->tree_zero_buf, {0, 0}, {rows, past});
}

// rows x cols additive mask block (0 = visible, -1e4 = masked) + fully-visible `past` prefix columns
inline mx::array assemble_tree_mask(CppSiliconEngine* eng, const std::vector<float>& blk, int rows, int cols, int past) {
    auto tm = mx::astype(mx::array(blk.begin(), {rows, cols}, mx::float32), eng->dtype);
    if (past <= 0) return mx::reshape(tm, {1, 1, rows, cols});
    return mx::reshape(mx::concatenate({zeros_prefix_cols(eng, rows, past), tm}, 1), {1, 1, rows, past + cols});
}

inline void copy_vec_f32(const mx::array& v, float* out) {
    auto f = mx::contiguous(mx::astype(v, mx::float32));
    f.eval();
    std::memcpy(out, f.data<float>(), f.size() * sizeof(float));
}

// Launch (async) one target verification sweep over an M-node tree rooted at toks[0] (the pending next token).
// If split_layer > 0 (< n_layers), runs Layers [0..split_layer-1], copies root mid-layer hidden state to
// out_mid_h (float32 [H]) for Apple Mirror-SD early-exit ANE handoff, then launches Layers [split_layer..N-1] async!
int tree_verify_submit(
    CppSiliconEngine* eng,
    std::vector<LayerCache>& caches,
    int offset,
    const int32_t* toks,
    const int32_t* pars,
    int M,
    PendingTreeVerify& pv,
    const std::vector<int>* capture_layers = nullptr,
    int split_layer = 0,
    float* out_mid_h = nullptr
) {
    if (M < 1 || M > kMaxTreeNodes || !toks || !pars || pars[0] != -1) return -1;
    pv.toks.assign(toks, toks + M);
    pv.pars.assign(pars, pars + M);
    pv.deps.assign(M, 0);
    bool chain = true;
    for (int u = 1; u < M; ++u) {
        if (pars[u] < 0 || pars[u] >= u) return -1;  // parents must precede children (topological order)
        pv.deps[u] = pv.deps[pars[u]] + 1;
        if (pars[u] != u - 1) chain = false;
    }
    pv.M = M;
    pv.captured_h.clear();
    if (capture_layers && !capture_layers->empty()) {
        pv.captured_h.resize(capture_layers->size());
    }
    auto* cap_ptr = (capture_layers && !capture_layers->empty()) ? &pv.captured_h : nullptr;

    mx::array x(pv.toks.data(), {1, M}, mx::int32);
    mx::array h_in = eng->embed(x);

    int pos_mode = 0;
    std::optional<mx::array> pm_opt;
    std::string mask_mode;
    std::optional<mx::array> float_mask;
    std::optional<mx::array> bit_mask;
    bool stage_spec = (M > 1);

    if (M == 1) {
        pos_mode = 0;
        pm_opt = eng->get_pos_lin_meta(1, offset);
        mask_mode = "";
    } else if (chain) {
        pos_mode = 0;
        pm_opt = eng->get_pos_lin_meta(M, offset);
        mask_mode = "causal";
    } else {
        pos_mode = 1;
        std::vector<int32_t> pos(1 + M);
        pos[0] = M;
        for (int u = 0; u < M; ++u) pos[1 + u] = offset + pv.deps[u];
        pm_opt = mx::array(pos.begin(), {1 + M}, mx::int32);
        mask_mode = "";
        if (M <= 64 && use_tree_flash_sdpa_env()) {
            bit_mask = build_tree_bitmasks(pars, M);
        } else {
            std::vector<float> blk(size_t(M) * M, -1e4f);
            for (int u = 0; u < M; ++u) {
                blk[size_t(u) * M + u] = 0.0f;
                const int p = pars[u];
                if (p >= 0) {
                    for (int v = 0; v <= p; ++v) {
                        if (blk[size_t(p) * M + v] == 0.0f) blk[size_t(u) * M + v] = 0.0f;
                    }
                }
            }
            float_mask = assemble_tree_mask(eng, blk, M, M, offset);
        }
    }

    if (split_layer > 0 && split_layer < eng->cfg.n_layers) {
        std::optional<mx::array> h_mid_raw;
        auto nx_mid = eng->forward_layers(
            std::move(h_in), caches, pos_mode, *pm_opt, mask_mode, float_mask, std::nullopt,
            false, stage_spec, bit_mask, 0, split_layer, capture_layers, cap_ptr, &h_mid_raw, std::nullopt
        );
        mx::eval({*h_mid_raw, nx_mid});
        if (out_mid_h) {
            const int H = eng->cfg.hidden_size;
            auto root_h = mx::reshape(mx::slice(*h_mid_raw, {0, 0, 0}, {1, 1, H}), {H});
            copy_vec_f32(root_h, out_mid_h);
        }
        pv.nx = eng->forward_layers(
            std::move(*h_mid_raw), caches, pos_mode, *pm_opt, mask_mode, float_mask, std::nullopt,
            false, stage_spec, bit_mask, split_layer, eng->cfg.n_layers, capture_layers, cap_ptr, nullptr, nx_mid
        );
    } else {
        pv.nx = eng->forward_layers(
            std::move(h_in), caches, pos_mode, *pm_opt, mask_mode, float_mask, std::nullopt,
            false, stage_spec, bit_mask, 0, eng->cfg.n_layers, capture_layers, cap_ptr, nullptr, std::nullopt
        );
    }
    pv.pr = eng->readout_argmax(*pv.nx);
    mx::async_eval({*pv.pr});
    pv.active = true;
    return 0;
}

// Wait for the sweep, walk the greedy path, compact KV of the accepted branch. Returns m (= accepted tokens).
int tree_verify_finish(
    CppSiliconEngine* eng,
    std::vector<LayerCache>& caches,
    int& offset,
    PendingTreeVerify& pv,
    int32_t* acc_nodes,
    int32_t* acc_toks,
    std::optional<mx::array>* last_h
) {
    if (!pv.active) return -1;
    pv.pr->eval();
    const uint32_t* preds = pv.pr->data<uint32_t>();
    const int M = pv.M;
    int m = 0;
    acc_nodes[m] = 0;
    int cur = 0;
    while (true) {
        const int32_t tt = static_cast<int32_t>(preds[cur]);
        acc_toks[m] = tt;
        ++m;
        int matched = -1;
        for (int v = cur + 1; v < M; ++v) {
            if (pv.pars[v] == cur && pv.toks[v] == tt) {
                matched = v;
                break;
            }
        }
        if (matched < 0) break;
        acc_nodes[m] = matched;
        cur = matched;
    }
    if (M > 1) {
        bool contiguous = true;
        for (int i = 0; i < m; ++i) {
            if (acc_nodes[i] != i) {
                contiguous = false;
                break;
            }
        }
        std::optional<mx::array> idx;
        if (!contiguous) idx = mx::array(acc_nodes, {m}, mx::int32);
        for (auto& lc : caches) {
            if (lc.is_deltanet) continue;
            const int base = lc.slot_cursor - M;
            if (!contiguous) {
                auto gk = mx::take(*lc.staged_k, *idx, 2);
                auto gv = mx::take(*lc.staged_v, *idx, 2);
                lc.keys_buf = mx::slice_update(*lc.keys_buf, gk, {0, 0, base, 0}, {1, lc.h_kv, base + m, lc.head_dim});
                lc.vals_buf = mx::slice_update(*lc.vals_buf, gv, {0, 0, base, 0}, {1, lc.h_kv, base + m, lc.head_dim});
            }
            lc.slot_cursor = base + m;
            lc.staged_k.reset();
            lc.staged_v.reset();
        }
    }
    if (last_h) {
        const int u = acc_nodes[m - 1];
        const int H = eng->cfg.hidden_size;
        *last_h = mx::reshape(mx::slice(*pv.nx, {0, u, 0}, {1, u + 1, H}), {H});
    }
    offset += m;
    pv.active = false;
    pv.nx.reset();
    pv.pr.reset();
    return m;
}

struct DraftNode {
    int32_t tok;
    int parent;
    int depth;
    float score;  // cumulative draft log-prob of the path root -> node
    int dslot;    // relative draft-KV slot (from root slot R), -1 if never forwarded through the draft
};

struct DraftTreeParams {
    int max_nodes;    // M budget (incl. root)
    int branch;       // top-b children per expanded node
    int width;        // expanded nodes per depth level (beam width)
    float min_logp;   // log(min cumulative path prob) to include / expand
};

// Expand `parents` (forwarded draft rows `h` [1, W, H]) into top-b children (EAGLE-2 style cumulative log-prob).
void draft_expand_rows(
    CppSiliconEngine* draft,
    const mx::array& h,
    const std::vector<int>& parent_ids,
    int branch,
    int depth_cap,
    std::vector<DraftNode>& nodes
) {
    const int W = int(parent_ids.size());
    auto logits = mx::astype(draft->readout_logits(h), mx::float32);  // [1, W, V]
    auto lp = mx::subtract(logits, mx::logsumexp(logits, -1, true));
    auto part = mx::argpartition(mx::negative(lp), branch - 1, -1);
    auto top_i = mx::slice(part, {0, 0, 0}, {1, W, branch});
    auto top_v = mx::take_along_axis(lp, top_i, -1);
    auto ti = mx::contiguous(mx::astype(top_i, mx::int32));
    auto tv = mx::contiguous(top_v);
    mx::eval({ti, tv});
    const int32_t* ip = ti.data<int32_t>();
    const float* vp = tv.data<float>();
    for (int w = 0; w < W; ++w) {
        const int par = parent_ids[w];
        const int dep = nodes[par].depth + 1;
        if (dep > depth_cap) continue;
        for (int j = 0; j < branch; ++j) {
            const float s = nodes[par].score + std::min(0.0f, vp[w * branch + j]);
            nodes.push_back(DraftNode{ip[w * branch + j], par, dep, s, -1});
        }
    }
}

// Build an EAGLE-2-style dynamic draft tree with a replicated GPU draft LM using tree attention per depth level.
// On return the draft KV holds [committed ... pending, root, forwarded tree nodes...] and R = root slot.
int build_draft_tree(
    CppSiliconEngine* draft,
    std::vector<LayerCache>& dc,
    int& d_slot,
    std::vector<int32_t>& pending,
    int32_t root_tok,
    const DraftTreeParams& P,
    int depth_cap,
    std::vector<DraftNode>& nodes,
    int& R,
    int& levels,
    int32_t* v_toks,
    int32_t* v_pars,
    int32_t* v_orig
) {
    nodes.clear();
    levels = 0;
    if (depth_cap <= 0 || P.max_nodes <= 1) {
        nodes.push_back(DraftNode{root_tok, -1, 0, 0.0f, -1});
        R = d_slot + int(pending.size());
        v_toks[0] = root_tok;
        v_pars[0] = -1;
        v_orig[0] = 0;
        return 1;
    }
    const int H = draft->cfg.hidden_size;
    std::vector<int32_t> x0 = pending;
    x0.push_back(root_tok);
    const int n0 = int(x0.size());
    const int base = d_slot;
    mx::array xa(x0.data(), {1, n0}, mx::int32);
    auto h0 = draft->forward_layers(
        draft->embed(xa), dc, 0, draft->get_pos_lin_meta(n0, base),
        (n0 > 1) ? "causal" : "", std::nullopt, std::nullopt, false, false
    );
    d_slot = base + n0;
    pending.clear();
    R = base + n0 - 1;
    const int P0 = R;
    nodes.push_back(DraftNode{root_tok, -1, 0, 0.0f, 0});
    int n_fwd = 1;
    draft_expand_rows(draft, mx::slice(h0, {0, n0 - 1, 0}, {1, n0, H}), {0}, P.branch, depth_cap, nodes);
    levels = 1;

    std::vector<int> cand;
    for (int d = 1; d < depth_cap; ++d) {
        cand.clear();
        for (int i = 1; i < int(nodes.size()); ++i) {
            if (nodes[i].depth == d && nodes[i].score >= P.min_logp) cand.push_back(i);
        }
        if (cand.empty()) break;
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return nodes[a].score > nodes[b].score; });
        // Stop expanding once the best frontier node cannot enter the global top-(M-1) set anymore.
        if (int(cand.size()) > P.width) cand.resize(P.width);
        {
            int better = 0;
            const float best = nodes[cand[0]].score;
            for (int i = 1; i < int(nodes.size()); ++i) {
                if (nodes[i].score > best) ++better;
            }
            if (better >= P.max_nodes - 1) break;
        }
        const int Wd = int(cand.size());
        const int cols = n_fwd + Wd;
        std::vector<float> blk(size_t(Wd) * cols, -1e4f);
        std::vector<int32_t> toks(Wd);
        std::vector<int32_t> pos(1 + Wd);
        pos[0] = Wd;
        for (int i = 0; i < Wd; ++i) {
            const int u = cand[i];
            toks[i] = nodes[u].tok;
            pos[1 + i] = P0 + d;
            blk[size_t(i) * cols + n_fwd + i] = 0.0f;
            for (int a = nodes[u].parent; a >= 0; a = nodes[a].parent) {
                blk[size_t(i) * cols + nodes[a].dslot] = 0.0f;
            }
        }
        auto mask = assemble_tree_mask(draft, blk, Wd, cols, R);
        mx::array xt(toks.data(), {1, Wd}, mx::int32);
        mx::array pm(pos.begin(), {1 + Wd}, mx::int32);
        auto hd = draft->forward_layers(draft->embed(xt), dc, 1, pm, "", mask, std::nullopt, false, false);
        for (int i = 0; i < Wd; ++i) nodes[cand[i]].dslot = n_fwd + i;
        n_fwd += Wd;
        d_slot += Wd;
        draft_expand_rows(draft, hd, cand, P.branch, depth_cap, nodes);
        ++levels;
    }

    // Global top-(M-1) by cumulative log-prob with ancestor closure; then topological (depth-major) order.
    std::vector<int> order;
    order.reserve(nodes.size());
    for (int i = 1; i < int(nodes.size()); ++i) {
        if (nodes[i].score >= P.min_logp) order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (nodes[a].score != nodes[b].score) return nodes[a].score > nodes[b].score;
        return nodes[a].depth < nodes[b].depth;
    });
    std::vector<char> sel(nodes.size(), 0);
    sel[0] = 1;
    int n_sel = 1;
    for (int i : order) {
        if (n_sel >= P.max_nodes) break;
        if (!sel[nodes[i].parent]) continue;
        sel[i] = 1;
        ++n_sel;
    }
    std::vector<int> vorder;
    vorder.reserve(n_sel);
    for (int i = 0; i < int(nodes.size()); ++i) {
        if (sel[i]) vorder.push_back(i);
    }
    std::stable_sort(vorder.begin(), vorder.end(), [&](int a, int b) { return nodes[a].depth < nodes[b].depth; });
    std::vector<int> vmap(nodes.size(), -1);
    for (int v = 0; v < int(vorder.size()); ++v) vmap[vorder[v]] = v;
    for (int v = 0; v < int(vorder.size()); ++v) {
        const int o = vorder[v];
        v_toks[v] = nodes[o].tok;
        v_pars[v] = (nodes[o].parent >= 0) ? vmap[nodes[o].parent] : -1;
        v_orig[v] = o;
    }
    return int(vorder.size());
}

// After verification: keep the accepted path's draft KV (scatter/gather compaction), queue the rest as pending.
void draft_commit_path(
    std::vector<LayerCache>& dc,
    int& d_slot,
    std::vector<int32_t>& pending,
    const std::vector<DraftNode>& nodes,
    int R,
    int n_fwd,
    const int32_t* acc_nodes,
    const int32_t* acc_toks,
    int m,
    const int32_t* v_orig,
    bool desync
) {
    std::vector<int32_t> keep;
    keep.reserve(m);
    int i = 0;
    for (; i < m; ++i) {
        const int o = v_orig[acc_nodes[i]];
        const int ds = nodes[o].dslot;
        if (ds < 0 || (desync && i > 0)) break;
        keep.push_back(ds);
    }
    // Accepted node j (j >= 1) carries exactly the target's greedy token at node j-1 (rank-invariant).
    for (int j = i; j < m; ++j) pending.push_back(j == 0 ? nodes[0].tok : acc_toks[j - 1]);
    const int n_keep = int(keep.size());
    if (n_fwd <= 0) {
        // Drafting was skipped this sweep: the pending prefix is still un-forwarded.
        return;
    }
    bool contiguous = true;
    for (int k = 0; k < n_keep; ++k) {
        if (keep[k] != k) {
            contiguous = false;
            break;
        }
    }
    std::optional<mx::array> idx;
    if (!contiguous) idx = mx::array(keep.data(), {n_keep}, mx::int32);
    for (auto& lc : dc) {
        if (lc.is_deltanet) continue;
        if (!contiguous) {
            auto rk = mx::slice(*lc.keys_buf, {0, 0, R, 0}, {1, lc.h_kv, R + n_fwd, lc.head_dim});
            auto rv = mx::slice(*lc.vals_buf, {0, 0, R, 0}, {1, lc.h_kv, R + n_fwd, lc.head_dim});
            auto gk = mx::take(rk, *idx, 2);
            auto gv = mx::take(rv, *idx, 2);
            lc.keys_buf = mx::slice_update(*lc.keys_buf, gk, {0, 0, R, 0}, {1, lc.h_kv, R + n_keep, lc.head_dim});
            lc.vals_buf = mx::slice_update(*lc.vals_buf, gv, {0, 0, R, 0}, {1, lc.h_kv, R + n_keep, lc.head_dim});
        }
        lc.slot_cursor = R + n_keep;
    }
    d_slot = R + n_keep;
}

struct TreeSession {
    CppSiliconEngine* eng = nullptr;
    std::vector<LayerCache> caches;
    int offset = 0;
    PendingTreeVerify pv;
    std::vector<int> aux_layers;
    int last_aux_len = 0;
    std::vector<float> last_aux_h;  // [last_aux_len, aux_layers.size(), H] float32
};

}  // namespace

extern "C" {

CppSiliconEngine* silicon_engine_create(const EngineConfig* cfg) {
    if (!cfg) return nullptr;
    return new CppSiliconEngine(*cfg);
}

void silicon_engine_destroy(CppSiliconEngine* eng) {
    delete eng;
}

void silicon_engine_set_globals(
    CppSiliconEngine* eng,
    void* emb_w_ptr, int emb_w_rows, int emb_w_cols,
    void* emb_s_ptr, int emb_s_cols,
    void* emb_b_ptr,
    void* final_norm_ptr,
    void* lm_w_ptr, int lm_w_rows, int lm_w_cols,
    void* lm_s_ptr, int lm_s_cols,
    void* lm_b_ptr,
    void* inv_freq_ptr, int half_head_dim
) {
    if (!eng) return;
    const auto dt = eng->dtype;
    if (eng->cfg.emb_quantized) {
        eng->emb_w = wrap_uma_ptr(emb_w_ptr, {emb_w_rows, emb_w_cols}, mx::uint32);
        eng->emb_s = wrap_uma_ptr(emb_s_ptr, {emb_w_rows, emb_s_cols}, dt);
        eng->emb_b = wrap_uma_ptr(emb_b_ptr, {emb_w_rows, emb_s_cols}, dt);
    } else {
        eng->emb_w = wrap_uma_ptr(emb_w_ptr, {emb_w_rows, emb_w_cols}, dt);
    }
    eng->final_norm_w = wrap_uma_ptr(final_norm_ptr, {eng->cfg.hidden_size}, dt);
    if (!eng->cfg.tie_word_embeddings && lm_w_ptr) {
        if (eng->cfg.lm_quantized) {
            eng->lm_w = wrap_uma_ptr(lm_w_ptr, {lm_w_rows, lm_w_cols}, mx::uint32);
            eng->lm_s = wrap_uma_ptr(lm_s_ptr, {lm_w_rows, lm_s_cols}, dt);
            eng->lm_b = wrap_uma_ptr(lm_b_ptr, {lm_w_rows, lm_s_cols}, dt);
        } else {
            eng->lm_w = wrap_uma_ptr(lm_w_ptr, {lm_w_rows, lm_w_cols}, dt);
        }
    } else if (eng->cfg.tie_word_embeddings && eng->cfg.vocab_parallel_lm && eng->cfg.tp_world_size > 1) {
        // Slice tied embedding weights to this rank's [vocab_offset, vocab_offset + vocab_local) for 2x faster readout!
        int v0 = eng->cfg.vocab_offset;
        int v1 = v0 + eng->cfg.vocab_local;
        eng->cfg.lm_quantized = eng->cfg.emb_quantized;
        eng->cfg.lm_bits = eng->cfg.emb_bits;
        eng->cfg.lm_gs = eng->cfg.emb_gs;
        eng->lm_w = mx::contiguous(mx::slice(*eng->emb_w, {v0, 0}, {v1, emb_w_cols}));
        if (eng->cfg.emb_quantized) {
            eng->lm_s = mx::contiguous(mx::slice(*eng->emb_s, {v0, 0}, {v1, emb_s_cols}));
            eng->lm_b = mx::contiguous(mx::slice(*eng->emb_b, {v0, 0}, {v1, emb_s_cols}));
            mx::eval({*eng->lm_w, *eng->lm_s, *eng->lm_b});
        } else {
            mx::eval(*eng->lm_w);
        }
    }
    eng->inv_freq = wrap_uma_ptr(inv_freq_ptr, {half_head_dim}, mx::float32);
}

void silicon_engine_set_layer(
    CppSiliconEngine* eng,
    int layer_idx,
    int is_deltanet,
    void* in_norm_ptr,
    void* qkv_w_ptr, int qkv_rows, int qkv_cols,
    void* qkv_s_ptr, int qkv_s_cols,
    void* qkv_b_ptr,
    void* qkv_bias_ptr,
    void* o_w_ptr, int o_rows, int o_cols,
    void* o_s_ptr, int o_s_cols,
    void* o_b_ptr,
    void* o_signs_ptr, int o_in_dim,
    void* o_bias_ptr,
    void* gates_w_t_ptr, int total_gates,
    void* gates_b_ptr,
    void* post_norm_ptr,
    void* gu_w_ptr, int gu_rows, int gu_cols,
    void* gu_s_ptr, int gu_s_cols,
    void* gu_b_ptr,
    void* s_mid_ptr,
    void* down_w_ptr, int down_rows, int down_cols,
    void* down_s_ptr, int down_s_cols,
    void* down_b_ptr
) {
    if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.n_layers) return;
    const auto dt = eng->dtype;
    const bool q_dense = (eng->cfg.quant_mode == 0);
    auto& lw = eng->layers[layer_idx];
    lw.is_deltanet = (is_deltanet != 0);
    lw.qkv_out_dim = (eng->cfg.n_heads + 2 * eng->cfg.n_kv_heads) * eng->cfg.head_dim;
    lw.o_in_dim = o_in_dim;

    lw.in_norm_w = wrap_uma_ptr(in_norm_ptr, {eng->cfg.hidden_size}, dt);
    lw.qkv_w = wrap_uma_ptr(qkv_w_ptr, {qkv_rows, qkv_cols}, q_dense ? dt : mx::uint32);
    if (!q_dense) {
        lw.qkv_s = wrap_uma_ptr(qkv_s_ptr, {qkv_rows, qkv_s_cols}, dt);
        lw.qkv_b = wrap_uma_ptr(qkv_b_ptr, {qkv_rows, qkv_s_cols}, dt);
    }
    if (qkv_bias_ptr) {
        lw.has_qkv_bias = true;
        lw.qkv_bias = wrap_uma_ptr(qkv_bias_ptr, {lw.qkv_out_dim}, dt);
    }

    lw.o_w = wrap_uma_ptr(o_w_ptr, {o_rows, o_cols}, q_dense ? dt : mx::uint32);
    if (!q_dense) {
        lw.o_s = wrap_uma_ptr(o_s_ptr, {o_rows, o_s_cols}, dt);
        lw.o_b = wrap_uma_ptr(o_b_ptr, {o_rows, o_s_cols}, dt);
    }
    if (o_signs_ptr) {
        lw.o_signs = wrap_uma_ptr(o_signs_ptr, {o_in_dim}, dt);
    }
    if (o_bias_ptr) {
        lw.has_o_bias = true;
        lw.o_bias = wrap_uma_ptr(o_bias_ptr, {eng->cfg.hidden_size}, dt);
    }

    if (lw.is_deltanet && gates_w_t_ptr && gates_b_ptr) {
        lw.gates_w_t = wrap_uma_ptr(gates_w_t_ptr, {eng->cfg.hidden_size, total_gates}, dt);
        lw.gates_b = wrap_uma_ptr(gates_b_ptr, {total_gates}, dt);
    }

    lw.post_norm_w = wrap_uma_ptr(post_norm_ptr, {eng->cfg.hidden_size}, dt);
    if (gu_w_ptr) {
        lw.gu_w = wrap_uma_ptr(gu_w_ptr, {gu_rows, gu_cols}, q_dense ? dt : mx::uint32);
        if (!q_dense) {
            lw.gu_s = wrap_uma_ptr(gu_s_ptr, {gu_rows, gu_s_cols}, dt);
            lw.gu_b = wrap_uma_ptr(gu_b_ptr, {gu_rows, gu_s_cols}, dt);
        }
    }
    if (s_mid_ptr) {
        lw.s_mid = wrap_uma_ptr(s_mid_ptr, {eng->cfg.intermediate_size}, dt);
    }

    if (down_w_ptr) {
        lw.down_w = wrap_uma_ptr(down_w_ptr, {down_rows, down_cols}, q_dense ? dt : mx::uint32);
        if (!q_dense) {
            lw.down_s = wrap_uma_ptr(down_s_ptr, {down_rows, down_s_cols}, dt);
            lw.down_b = wrap_uma_ptr(down_b_ptr, {down_rows, down_s_cols}, dt);
        }
    }
}

void silicon_engine_set_layer_qk_norm(
    CppSiliconEngine* eng,
    int layer_idx,
    int qk_norm_mode,
    int qk_eps_nano,
    void* q_norm_ptr, int q_norm_len,
    void* k_norm_ptr, int k_norm_len
) {
    if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.n_layers) return;
    auto& lw = eng->layers[layer_idx];
    lw.qk_norm_mode = qk_norm_mode;
    lw.qk_eps_nano = qk_eps_nano;
    if (qk_norm_mode != 0 && q_norm_ptr && k_norm_ptr) {
        lw.q_norm_w = wrap_uma_ptr(q_norm_ptr, {q_norm_len}, eng->dtype);
        lw.k_norm_w = wrap_uma_ptr(k_norm_ptr, {k_norm_len}, eng->dtype);
    }
}

void silicon_engine_set_layer_moe(
    CppSiliconEngine* eng,
    int layer_idx,
    int num_experts,
    int top_k,
    int norm_topk_prob,
    int moe_inter_dim,
    int router_quantized,
    int router_bits,
    int router_gs,
    void* router_w_ptr, int router_r, int router_c,
    void* router_s_ptr, int router_sc,
    void* router_b_ptr,
    void* router_bias_ptr,
    void* gu_exp_w_ptr, int gu_d1, int gu_d2,
    void* gu_exp_s_ptr, int gu_sc,
    void* gu_exp_b_ptr,
    void* s_mid_ptr,
    void* down_exp_w_ptr, int dn_d1, int dn_d2,
    void* down_exp_s_ptr, int dn_sc,
    void* down_exp_b_ptr
) {
    if (!eng || layer_idx < 0 || layer_idx >= eng->cfg.n_layers) return;
    const auto dt = eng->dtype;
    const bool q_dense = (eng->cfg.quant_mode == 0);
    auto& lw = eng->layers[layer_idx];
    lw.is_moe = true;
    lw.num_experts = num_experts;
    lw.top_k = top_k;
    lw.norm_topk_prob = (norm_topk_prob != 0);
    lw.moe_inter_dim = moe_inter_dim;
    lw.router_quantized = (router_quantized != 0);
    lw.router_bits = router_bits;
    lw.router_gs = router_gs;

    if (lw.router_quantized) {
        lw.router_w = wrap_uma_ptr(router_w_ptr, {router_r, router_c}, mx::uint32);
        lw.router_s = wrap_uma_ptr(router_s_ptr, {router_r, router_sc}, dt);
        lw.router_b = wrap_uma_ptr(router_b_ptr, {router_r, router_sc}, dt);
    } else {
        lw.router_w = wrap_uma_ptr(router_w_ptr, {router_r, router_c}, dt);
    }
    if (router_bias_ptr) {
        lw.router_bias = wrap_uma_ptr(router_bias_ptr, {num_experts}, dt);
    }

    lw.gu_exp_w = wrap_uma_ptr(gu_exp_w_ptr, {num_experts, gu_d1, gu_d2}, q_dense ? dt : mx::uint32);
    if (!q_dense) {
        lw.gu_exp_s = wrap_uma_ptr(gu_exp_s_ptr, {num_experts, gu_d1, gu_sc}, dt);
        lw.gu_exp_b = wrap_uma_ptr(gu_exp_b_ptr, {num_experts, gu_d1, gu_sc}, dt);
    }
    if (s_mid_ptr) {
        lw.s_mid = wrap_uma_ptr(s_mid_ptr, {moe_inter_dim}, dt);
    }
    lw.down_exp_w = wrap_uma_ptr(down_exp_w_ptr, {num_experts, dn_d1, dn_d2}, q_dense ? dt : mx::uint32);
    if (!q_dense) {
        lw.down_exp_s = wrap_uma_ptr(down_exp_s_ptr, {num_experts, dn_d1, dn_sc}, dt);
        lw.down_exp_b = wrap_uma_ptr(down_exp_b_ptr, {num_experts, dn_d1, dn_sc}, dt);
    }
}

// ---------------------------------------------------------------------------
// 1. Native C++20 Single-User Two-Tier Tree Speculative Decode (ZERO Python!)
// ---------------------------------------------------------------------------
int silicon_engine_generate_speculative_b1(
    CppSiliconEngine* eng,
    const UmaEngramTable* corpus_prior,
    const int32_t* prompt_ids,
    int prompt_len,
    int max_new_tokens,
    int draft_k,
    int max_tree_nodes,
    float min_draft_prob,
    int32_t* out_tokens,
    RunStats* out_stats
) {
    if (!eng || !prompt_ids || prompt_len <= 0 || max_new_tokens <= 0 || !out_tokens) return -1;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    auto caches = eng->create_caches(1, prompt_len + max_new_tokens + 64);
    std::unique_ptr<SessionTreeDrafter, void(*)(SessionTreeDrafter*)> drafter(
        drafter_create(corpus_prior), drafter_destroy
    );
    drafter_append_tokens(drafter.get(), prompt_ids, prompt_len);

    auto t0 = std::chrono::steady_clock::now();
    std::optional<mx::array> h_last;
    int offset = 0;
    const int chunk_sz = eng->has_any_deltanet() ? 512 : 2048;
    for (int st = 0; st < prompt_len; st += chunk_sz) {
        int clen = std::min(chunk_sz, prompt_len - st);
        mx::array xp(prompt_ids + st, {1, clen}, mx::int32);
        h_last = eng->forward_layers(
            eng->embed(xp), caches, 0, eng->get_pos_lin_meta(clen, offset),
            (clen > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false
        );
        mx::eval(*h_last);
        offset += clen;
    }

    auto last_tok_h = mx::slice(*h_last, {0, h_last->shape(1) - 1, 0}, {1, h_last->shape(1), eng->cfg.hidden_size});
    auto first_pred = eng->readout_argmax(last_tok_h);
    first_pred.eval();
    int32_t next_tok = static_cast<int32_t>(first_pred.data<uint32_t>()[0]);
    double t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int n_gen = 0;
    out_tokens[n_gen++] = next_tok;
    drafter_append_tokens(drafter.get(), &next_tok, 1);

    const bool has_dn = eng->has_any_deltanet();
    const bool has_moe = eng->has_any_moe();
    float ema_acc = has_moe ? 1.40f : 1.60f;
    int spec_trials = 0;
    int step_counter = 0;
    int deep_sweeps = 0;
    int32_t tree_toks[32];
    int32_t tree_pars[32];
    int32_t tree_deps[32];

    auto t_dec0 = std::chrono::steady_clock::now();
    while (n_gen < max_new_tokens) {
        ++step_counter;
        const int rem = max_new_tokens - n_gen;
        const int d_max = (rem > 1) ? std::min(draft_k, rem - 1) : 0;
        const bool long_ctx = (offset >= 1024);

        int root_match_len = 0;
        float root_top_prob = 0.0f;
        if (d_max > 0 && max_tree_nodes > 1) {
            drafter_probe_root(drafter.get(), next_tok, &root_match_len, &root_top_prob);
        }

        int eff_nodes = max_tree_nodes;
        int step_branch = 4;
        float step_mprob = min_draft_prob;
        float step_bprob = min_draft_prob;
        if (long_ctx && !has_dn) {
            step_branch = 1;
        } else if (long_ctx && has_dn) {
            step_bprob = std::max(min_draft_prob, 0.135f);
        }

        // Physics-Aware Adaptive Speculative Gate (100% deterministic across TP=2 ranks, 0 extra RDMA syncs):
        // - Sparse MoE (>=16 experts): each draft token fans out Top-K expert DRAM reads, so restrict drafts
        //   to coherent linear chains (step_branch=1) only when live session suffix or prior confidence is high.
        // - Dense / Hybrid-DeltaNet: weight DRAM bytes are invariant to L<=8; keep full L=8 tree unless
        //   rolling acceptance EMA confirms cold high-entropy prose (<1.16 tok/sw) with no >=3-gram session hit,
        //   probing L=4 every 8th step and waking immediately on any >=3-gram session suffix match.
        if (has_moe) {
            step_branch = 1;
            if (root_match_len >= 6 || (root_match_len >= 5 && root_top_prob >= 0.60f)) {
                eff_nodes = std::min(max_tree_nodes, 6);
                step_mprob = std::max(min_draft_prob, 0.30f);
            } else if (root_match_len >= 5 || (root_match_len == 4 && root_top_prob >= 0.72f)) {
                eff_nodes = std::min(max_tree_nodes, 4);
                step_mprob = std::max(min_draft_prob, 0.38f);
            } else {
                eff_nodes = 1;
            }
            if (eff_nodes > 1 && spec_trials >= 2 && ema_acc < 1.55f && root_match_len < 6) {
                eff_nodes = 1;
            }
            step_bprob = step_mprob;
        } else if (spec_trials >= 4 && ema_acc < 1.16f && root_match_len < 3 && root_top_prob < 0.45f) {
            eff_nodes = ((step_counter & 7) == 0) ? std::min(max_tree_nodes, 4) : 1;
        }

        int budget = (d_max > 0) ? std::min(eff_nodes, 1 + (rem - 1) * 2) : 1;
        int L = 1;
        if (budget <= 1) {
            tree_toks[0] = next_tok;
            tree_pars[0] = -1;
            tree_deps[0] = 0;
        } else {
            L = drafter_build_tree(
                drafter.get(), next_tok, budget, d_max, step_branch,
                step_mprob, step_bprob, tree_toks, tree_pars, tree_deps
            );
        }

        if (L == 1) {
            mx::array xt(&next_tok, {1, 1}, mx::int32);
            auto hf = eng->forward_layers(
                eng->embed(xt), caches, 0, eng->get_pos_lin_meta(1, offset),
                "", std::nullopt, std::nullopt, false, false
            );
            auto pr = eng->readout_argmax(hf);
            pr.eval();
            int32_t nxt = static_cast<int32_t>(pr.data<uint32_t>()[0]);
            out_tokens[n_gen++] = nxt;
            drafter_append_tokens(drafter.get(), &nxt, 1);
            next_tok = nxt;
            offset += 1;
            ++deep_sweeps;
            continue;
        }

        bool is_branching = false;
        for (int u = 1; u < L; ++u) {
            if (tree_pars[u] != u - 1) {
                is_branching = true;
                break;
            }
        }

        mx::array x_batch(tree_toks, {1, L}, mx::int32);
        int32_t accepted_toks[32];
        int n_acc_toks = 0;

        if (!is_branching) {
            auto hf = eng->forward_layers(
                eng->embed(x_batch), caches, 0, eng->get_pos_lin_meta(L, offset),
                "causal", std::nullopt, std::nullopt, false, true
            );
            auto pr = eng->readout_argmax(hf);
            pr.eval();
            const uint32_t* preds = pr.data<uint32_t>();
            ++deep_sweeps;

            int mismatch_at = -1;
            for (int j = 0; j < L - 1; ++j) {
                if (tree_toks[j + 1] != static_cast<int32_t>(preds[j])) {
                    mismatch_at = j;
                    break;
                }
            }
            int keep_nodes = (mismatch_at < 0) ? L : (mismatch_at + 1);
            for (int j = 0; j < keep_nodes; ++j) {
                accepted_toks[n_acc_toks++] = static_cast<int32_t>(preds[j]);
            }

            // Commit exact keep_nodes across caches (0 buffer copy!)
            for (auto& lc : caches) {
                if (!lc.is_deltanet) {
                    lc.slot_cursor -= (L - keep_nodes);
                    lc.staged_k.reset();
                    lc.staged_v.reset();
                } else {
                    lc.state_s_t = mx::slice(*lc.staged_steps, {keep_nodes - 1, 0, 0, 0},
                                             {keep_nodes, eng->cfg.n_kv_heads, eng->cfg.head_dim, eng->cfg.head_dim});
                    auto kn = mx::slice(*lc.staged_k, {0, 0, 0, 0}, {1, eng->cfg.n_kv_heads, keep_nodes, eng->cfg.head_dim});
                    auto vn = mx::slice(*lc.staged_v, {0, 0, 0, 0}, {1, eng->cfg.n_kv_heads, keep_nodes, eng->cfg.head_dim});
                    auto [wc, fk, fv] = lc.dn_build_full_kv(kn, vn);
                    lc.dn_set_from_combined(fk, fv, wc + keep_nodes);
                    lc.staged_steps.reset();
                    lc.staged_k.reset();
                    lc.staged_v.reset();
                }
            }
            offset += keep_nodes;
        } else {
            int dn_w_cur = -1;
            for (const auto& lc : caches) {
                if (lc.is_deltanet) {
                    dn_w_cur = lc.dn_window_len();
                    break;
                }
            }
            auto [anc_mx, dn_info] = eng->get_tree_masks(tree_pars, tree_deps, L, dn_w_cur);
            std::optional<mx::array> tree_full_mask;
            if (offset > 0) {
                if (!eng->zero_mask_buf.has_value() || eng->zero_mask_buf->shape(1) < offset) {
                    int cap_z = std::max(8192, offset + 1024);
                    eng->zero_mask_buf = mx::zeros({32, cap_z}, eng->dtype);
                    mx::eval(*eng->zero_mask_buf);
                }
                auto z_sl = mx::slice(*eng->zero_mask_buf, {0, 0}, {L, offset});
                tree_full_mask = mx::reshape(mx::concatenate({z_sl, anc_mx}, 1), {1, 1, L, offset + L});
            } else {
                tree_full_mask = mx::reshape(anc_mx, {1, 1, L, L});
            }

            int32_t pos_buf[33];
            pos_buf[0] = L;
            for (int u = 0; u < L; ++u) pos_buf[1 + u] = offset + tree_deps[u];
            mx::array tree_pos_meta(pos_buf, {1 + L}, mx::int32);

            auto hf = eng->forward_layers(
                eng->embed(x_batch), caches, 1, tree_pos_meta,
                "", tree_full_mask, dn_info, false, true
            );
            auto pr = eng->readout_argmax(hf);
            pr.eval();
            const uint32_t* preds = pr.data<uint32_t>();
            ++deep_sweeps;

            int32_t acc_nodes[32];
            int m = 0;
            acc_nodes[m++] = 0;
            int cur = 0;
            while (true) {
                int32_t target_tok = static_cast<int32_t>(preds[cur]);
                accepted_toks[n_acc_toks++] = target_tok;
                int matched = -1;
                for (int v = cur + 1; v < L; ++v) {
                    if (tree_pars[v] == cur && tree_toks[v] == target_tok) {
                        matched = v;
                        break;
                    }
                }
                if (matched < 0) break;
                acc_nodes[m++] = matched;
                cur = matched;
            }

            bool contiguous_primary = true;
            for (int i = 0; i < m; ++i) {
                if (acc_nodes[i] != i) {
                    contiguous_primary = false;
                    break;
                }
            }
            std::optional<mx::array> idx_mx;
            if (!contiguous_primary) {
                idx_mx = mx::array(acc_nodes, {m}, mx::int32);
            }

            for (auto& lc : caches) {
                if (!lc.is_deltanet) {
                    if (contiguous_primary) {
                        lc.slot_cursor -= (L - m);
                    } else {
                        int base_prev = lc.slot_cursor - L;
                        auto gk = mx::take(*lc.staged_k, *idx_mx, 2);
                        auto gv = mx::take(*lc.staged_v, *idx_mx, 2);
                        lc.keys_buf = mx::slice_update(*lc.keys_buf, gk, {0, 0, base_prev, 0},
                                                       {1, eng->cfg.n_kv_heads, base_prev + m, eng->cfg.head_dim});
                        lc.vals_buf = mx::slice_update(*lc.vals_buf, gv, {0, 0, base_prev, 0},
                                                       {1, eng->cfg.n_kv_heads, base_prev + m, eng->cfg.head_dim});
                        lc.slot_cursor = base_prev + m;
                    }
                    lc.staged_k.reset();
                    lc.staged_v.reset();
                } else {
                    int last_u = acc_nodes[m - 1];
                    lc.state_s_t = mx::slice(*lc.staged_steps, {last_u, 0, 0, 0},
                                             {last_u + 1, eng->cfg.n_kv_heads, eng->cfg.head_dim, eng->cfg.head_dim});
                    mx::array ak = contiguous_primary
                        ? mx::slice(*lc.staged_k, {0, 0, 0, 0}, {1, eng->cfg.n_kv_heads, m, eng->cfg.head_dim})
                        : mx::take(*lc.staged_k, *idx_mx, 2);
                    mx::array av = contiguous_primary
                        ? mx::slice(*lc.staged_v, {0, 0, 0, 0}, {1, eng->cfg.n_kv_heads, m, eng->cfg.head_dim})
                        : mx::take(*lc.staged_v, *idx_mx, 2);
                    auto [wc, fk, fv] = lc.dn_build_full_kv(ak, av);
                    lc.dn_set_from_combined(fk, fv, wc + m);
                    lc.staged_steps.reset();
                    lc.staged_k.reset();
                    lc.staged_v.reset();
                }
            }
            offset += m;
        }

        ema_acc = 0.75f * ema_acc + 0.25f * float(n_acc_toks);
        ++spec_trials;

        int take_n = std::min(n_acc_toks, max_new_tokens - n_gen);
        for (int i = 0; i < take_n; ++i) {
            out_tokens[n_gen++] = accepted_toks[i];
        }
        drafter_append_tokens(drafter.get(), accepted_toks, take_n);
        next_tok = out_tokens[n_gen - 1];
    }

    double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    int dec_toks = std::max(0, n_gen - 1);
    if (out_stats) {
        size_t kv_b = 0;
        for (const auto& lc : caches) kv_b += lc.active_bytes(offset);
        out_stats->prefill_sec = t_prefill;
        out_stats->decode_sec = t_dec;
        out_stats->aggregate_tps = double(dec_toks) / std::max(1e-6, t_dec);
        out_stats->per_user_tps = out_stats->aggregate_tps;
        out_stats->tokens_per_sweep = double(dec_toks) / std::max(1, deep_sweeps);
        out_stats->active_kv_mib = double(kv_b) / (1024.0 * 1024.0);
        out_stats->total_generated_tokens = n_gen;
        out_stats->deep_sweeps = deep_sweeps;
    }
    return n_gen;
}

// ---------------------------------------------------------------------------
// 2. Native C++20 Multi-User (B = 1..32) NAX + Batched Speculative Engine
// ---------------------------------------------------------------------------
int silicon_engine_generate_multi_user(
    CppSiliconEngine* eng,
    const UmaEngramTable* corpus_prior,
    const int32_t* prompts_flat,     // [B, prompt_len] row-major equal-length prompts
    int batch_size,
    int prompt_len,
    int max_new_tokens,
    int draft_k,                     // 1 = pure NAX async_eval batched decode; >=2 = ragged batched speculative
    int32_t* out_tokens_flat,        // [B, max_new_tokens] row-major output
    RunStats* out_stats
) {
    if (!eng || !prompts_flat || batch_size <= 0 || prompt_len <= 0 || max_new_tokens <= 0 || !out_tokens_flat) {
        return -1;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const int B = batch_size;
    const int K = std::max(1, std::min(draft_k, 8));
    const int max_slots = prompt_len + max_new_tokens * K + 64;
    auto caches = eng->create_caches(B, max_slots);

    // Chunked [B, chunk_sz] multi-user prefill (full 2048-tok NAX sweep for B==1 non-DeltaNet!)
    auto t0 = std::chrono::steady_clock::now();
    std::optional<mx::array> h_last;
    int pre_off = 0;
    const int chunk_sz = (B == 1 && !eng->has_any_deltanet()) ? 2048 : 512;
    std::vector<int32_t> chunk_buf(size_t(B) * chunk_sz);
    for (int st = 0; st < prompt_len; st += chunk_sz) {
        int clen = std::min(chunk_sz, prompt_len - st);
        for (int b = 0; b < B; ++b) {
            std::memcpy(chunk_buf.data() + size_t(b) * clen, prompts_flat + size_t(b) * prompt_len + st, clen * sizeof(int32_t));
        }
        mx::array xp(chunk_buf.data(), {B, clen}, mx::int32);
        std::vector<int32_t> b_offs_v(1 + B, pre_off);
        b_offs_v[0] = clen;
        mx::array b_offs(b_offs_v.begin(), {1 + B}, mx::int32);
        h_last = eng->forward_layers(
            eng->embed(xp), caches, 2, b_offs,
            (clen > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false
        );
        mx::eval(*h_last);
        pre_off += clen;
    }

    auto last_h = mx::slice(*h_last, {0, h_last->shape(1) - 1, 0}, {B, h_last->shape(1), eng->cfg.hidden_size});
    auto first_pr = eng->readout_argmax(last_h);  // [B, 1]
    first_pr.eval();
    const uint32_t* fp_ptr = first_pr.data<uint32_t>();
    double t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<int32_t> cur_toks(B);
    for (int b = 0; b < B; ++b) {
        cur_toks[b] = static_cast<int32_t>(fp_ptr[b]);
        out_tokens_flat[b * max_new_tokens + 0] = cur_toks[b];
    }

    // --- Fast Path A: K == 1 Pure NAX Multi-User Batched Decode with async_eval Pipelining ---
    if (K == 1) {
        if (max_new_tokens == 1) {
            if (out_stats) {
                size_t kv_b = 0;
                for (const auto& lc : caches) kv_b += lc.active_bytes(prompt_len);
                *out_stats = {t_prefill, 1e-6, 0.0, 0.0, 1.0, double(kv_b) / (1024.0 * 1024.0), B, 0};
            }
            return B;
        }
        auto t_dec0 = std::chrono::steady_clock::now();
        int cur_off = prompt_len;
        const int total_dec_steps = max_new_tokens - 1;
        int pipe_depth = (eng->cfg.n_layers >= 60) ? 2 : 1;
        if (const char* pv = std::getenv("SILICON_ASYNC_PIPE_DEPTH")) {
            int pd = std::atoi(pv);
            if (pd >= 1 && pd <= 4) pipe_depth = pd;
        }
        const int prefill_depth = std::min(pipe_depth, total_dec_steps);

        mx::array last_tok(cur_toks.begin(), {B, 1}, mx::int32);
        std::vector<int32_t> bo_v(1 + B, cur_off);
        bo_v[0] = 1;
        std::deque<mx::array> pending;

        auto enqueue_step = [&]() {
            std::fill(bo_v.begin() + 1, bo_v.end(), cur_off);
            mx::array step_offs(bo_v.begin(), {1 + B}, mx::int32);
            auto h_s = eng->forward_layers(
                eng->embed(last_tok), caches, 2, step_offs, "", std::nullopt, std::nullopt, false, false
            );
            last_tok = mx::astype(eng->readout_argmax(h_s), mx::int32);  // [B, 1]
            mx::async_eval({last_tok});
            pending.push_back(last_tok);
            cur_off += 1;
        };

        int submitted = 0;
        for (; submitted < prefill_depth; ++submitted) {
            enqueue_step();
        }
        for (int step = 1; step <= total_dec_steps; ++step) {
            if (submitted < total_dec_steps) {
                enqueue_step();
                ++submitted;
            }
            mx::array ready = std::move(pending.front());
            pending.pop_front();
            ready.eval();
            const int32_t* p_ptr = ready.data<int32_t>();
            for (int b = 0; b < B; ++b) {
                out_tokens_flat[b * max_new_tokens + step] = p_ptr[b];
            }
        }
        double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        int dec_steps = max_new_tokens - 1;
        int total_dec_toks = B * dec_steps;
        if (out_stats) {
            size_t kv_b = 0;
            for (const auto& lc : caches) kv_b += lc.active_bytes(cur_off);
            out_stats->prefill_sec = t_prefill;
            out_stats->decode_sec = t_dec;
            out_stats->aggregate_tps = double(total_dec_toks) / std::max(1e-6, t_dec);
            out_stats->per_user_tps = double(dec_steps) / std::max(1e-6, t_dec);
            out_stats->tokens_per_sweep = 1.0;
            out_stats->active_kv_mib = double(kv_b) / (1024.0 * 1024.0);
            out_stats->total_generated_tokens = B * max_new_tokens;
            out_stats->deep_sweeps = dec_steps;
        }
        return B * max_new_tokens;
    }

    // --- Fast Path B: K >= 2 Ragged Multi-User Two-Tier UMA Speculative Decode (Zero KV Copy!) ---
    std::vector<SessionTreeDrafter*> drafters(B, nullptr);
    for (int b = 0; b < B; ++b) {
        drafters[b] = drafter_create(corpus_prior);
        drafter_append_tokens(drafters[b], prompts_flat + size_t(b) * prompt_len, prompt_len);
        drafter_append_tokens(drafters[b], &cur_toks[b], 1);
    }

    std::vector<int> user_gen_count(B, 1);
    std::vector<int32_t> user_offsets(B, prompt_len);
    int slot_cursor = prompt_len;
    // Per-user valid physical KV slot table (1 byte/slot, shared across all Full-KV layers!)
    std::vector<uint8_t> valid_slots(size_t(B) * max_slots, 0);
    for (int b = 0; b < B; ++b) {
        std::memset(valid_slots.data() + size_t(b) * max_slots, 1, prompt_len);
    }

    const int n_slide = eng->cfg.window_size - eng->cfg.n_sinks;
    std::vector<int32_t> b_arange_v(B);
    for (int b = 0; b < B; ++b) b_arange_v[b] = b;
    mx::array b_arange_mx(b_arange_v.begin(), {B}, mx::int32);
    mx::array slide_arange_mx = mx::reshape(mx::arange(0, std::max(1, n_slide), mx::int32), {1, 1, std::max(1, n_slide), 1});

    std::vector<int32_t> batch_draft(size_t(B) * K);
    std::vector<uint8_t> mask_host;
    int deep_sweeps = 0;
    int total_continuous_accepted = 0;

    auto t_dec0 = std::chrono::steady_clock::now();
    while (true) {
        int min_gen = user_gen_count[0];
        for (int b = 1; b < B; ++b) min_gen = std::min(min_gen, user_gen_count[b]);
        if (min_gen >= max_new_tokens) break;

        // If DeltaNet window hasn't reached window_size yet (only for tiny <64-tok prompts), step 1 token uniformly
        int cur_k = (*std::min_element(user_offsets.begin(), user_offsets.end()) < eng->cfg.window_size) ? 1 : K;
        drafter_build_batch_chains(drafters.data(), cur_toks.data(), B, cur_k, batch_draft.data());

        mx::array x_batch(batch_draft.data(), {B, cur_k}, mx::int32);
        std::vector<int32_t> bo_spec(1 + B);
        bo_spec[0] = cur_k;
        for (int b = 0; b < B; ++b) bo_spec[1 + b] = user_offsets[b];
        mx::array b_offs(bo_spec.begin(), {1 + B}, mx::int32);

        // Build shared [B, 1, cur_k, slot_cursor + cur_k] boolean attention mask for Full-KV layers
        int total_cols = slot_cursor + cur_k;
        mask_host.assign(size_t(B) * cur_k * total_cols, 0);
        for (int b = 0; b < B; ++b) {
            const uint8_t* vrow = valid_slots.data() + size_t(b) * max_slots;
            for (int q = 0; q < cur_k; ++q) {
                uint8_t* mrow = mask_host.data() + (size_t(b) * cur_k + q) * total_cols;
                std::memcpy(mrow, vrow, slot_cursor);
                for (int kv = 0; kv <= q; ++kv) {
                    mrow[slot_cursor + kv] = 1;
                }
            }
        }
        mx::array full_mask_bool(reinterpret_cast<const bool*>(mask_host.data()), {B, 1, cur_k, total_cols}, mx::bool_);

        auto hf = eng->forward_layers(
            eng->embed(x_batch), caches, 2, b_offs,
            "", full_mask_bool, std::nullopt, false, true
        );
        auto pr = eng->readout_argmax(hf);  // [B, cur_k]
        pr.eval();
        const uint32_t* preds = pr.data<uint32_t>();
        ++deep_sweeps;

        std::vector<int32_t> m_counts(B, 1);
        std::vector<int32_t> last_idx(B, 0);

        for (int b = 0; b < B; ++b) {
            const int32_t* d_row = batch_draft.data() + size_t(b) * cur_k;
            const uint32_t* p_row = preds + size_t(b) * cur_k;
            int mismatch = -1;
            for (int j = 0; j < cur_k - 1; ++j) {
                if (d_row[j + 1] != static_cast<int32_t>(p_row[j])) {
                    mismatch = j;
                    break;
                }
            }
            int m_b = (mismatch < 0) ? cur_k : (mismatch + 1);
            m_counts[b] = m_b;
            last_idx[b] = m_b - 1;
            total_continuous_accepted += m_b;

            // Mark accepted physical slots valid (`0` bytes of KV buffer moved!)
            uint8_t* vrow = valid_slots.data() + size_t(b) * max_slots;
            for (int j = 0; j < m_b; ++j) {
                vrow[slot_cursor + j] = 1;
            }

            int32_t acc_seq[16];
            for (int j = 0; j < m_b; ++j) {
                int32_t tok = static_cast<int32_t>(p_row[j]);
                acc_seq[j] = tok;
                if (user_gen_count[b] < max_new_tokens) {
                    out_tokens_flat[b * max_new_tokens + user_gen_count[b]] = tok;
                    user_gen_count[b] += 1;
                }
            }
            drafter_append_tokens(drafters[b], acc_seq, m_b);
            cur_toks[b] = acc_seq[m_b - 1];
            user_offsets[b] += m_b;
        }

        // Commit ragged O(1) DeltaNet states & 60-token sliding windows across all B users!
        mx::array m_mx(m_counts.begin(), {B}, mx::int32);
        for (auto& lc : caches) {
            if (!lc.is_deltanet) {
                lc.staged_k.reset();
                lc.staged_v.reset();
            } else {
                if (B == 1) {
                    int u = last_idx[0];
                    lc.state_s_t = mx::slice(*lc.staged_steps, {u, 0, 0, 0},
                                             {u + 1, eng->cfg.n_kv_heads, eng->cfg.head_dim, eng->cfg.head_dim});
                } else {
                    // Gather [B, cur_k, H_KV, D, D] at each user's last accepted index last_idx[b]
                    auto idx_5d = mx::reshape(mx::array(last_idx.begin(), {B}, mx::int32), {B, 1, 1, 1, 1});
                    auto picked = mx::take_along_axis(*lc.staged_steps, idx_5d, 1);
                    lc.state_s_t = mx::reshape(picked, {B, eng->cfg.n_kv_heads, eng->cfg.head_dim, eng->cfg.head_dim});
                }
                if (lc.slide_k.has_value() && lc.slide_k->shape(2) == n_slide && eng->cfg.n_sinks > 0) {
                    auto cand_k = mx::concatenate({*lc.slide_k, *lc.staged_k}, 2);
                    auto cand_v = mx::concatenate({*lc.slide_v, *lc.staged_v}, 2);
                    auto col_idx = mx::add(mx::reshape(m_mx, {B, 1, 1, 1}), slide_arange_mx);
                    lc.slide_k = mx::take_along_axis(cand_k, col_idx, 2);
                    lc.slide_v = mx::take_along_axis(cand_v, col_idx, 2);
                } else {
                    int m0 = m_counts[0];
                    auto kn = mx::slice(*lc.staged_k, {0, 0, 0, 0}, {B, eng->cfg.n_kv_heads, m0, eng->cfg.head_dim});
                    auto vn = mx::slice(*lc.staged_v, {0, 0, 0, 0}, {B, eng->cfg.n_kv_heads, m0, eng->cfg.head_dim});
                    auto [wc, fk, fv] = lc.dn_build_full_kv(kn, vn);
                    lc.dn_set_from_combined(fk, fv, wc + m0);
                }
                lc.staged_steps.reset();
                lc.staged_k.reset();
                lc.staged_v.reset();
            }
        }
        slot_cursor += cur_k;
    }

    double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    for (int b = 0; b < B; ++b) {
        drafter_destroy(drafters[b]);
    }

    if (out_stats) {
        int mean_logical_len = 0;
        for (int off : user_offsets) mean_logical_len += off;
        mean_logical_len /= B;
        size_t kv_b = 0;
        for (const auto& lc : caches) kv_b += lc.active_bytes(mean_logical_len);
        out_stats->prefill_sec = t_prefill;
        out_stats->decode_sec = t_dec;
        out_stats->aggregate_tps = double(total_continuous_accepted) / std::max(1e-6, t_dec);
        out_stats->per_user_tps = out_stats->aggregate_tps / double(B);
        out_stats->tokens_per_sweep = double(total_continuous_accepted) / std::max(1, B * deep_sweeps);
        out_stats->active_kv_mib = double(kv_b) / (1024.0 * 1024.0);
        out_stats->total_generated_tokens = total_continuous_accepted;
        out_stats->deep_sweeps = deep_sweeps;
    }
    return total_continuous_accepted;
}

// ---------------------------------------------------------------------------
// 3. Exact Vocab-Parallel Distributed Teacher-Forced Perplexity (TP=1..W)
// ---------------------------------------------------------------------------
double silicon_engine_eval_perplexity(
    CppSiliconEngine* eng,
    const int32_t* eval_ids,
    int total_len,
    int seq_len,
    int n_chunks
) {
    if (!eng || !eval_ids || seq_len <= 0 || n_chunks <= 0 || total_len < seq_len + 1) return -1.0;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const bool vocab_par = (eng->cfg.tp_world_size > 1 && eng->cfg.vocab_parallel_lm && eng->tp_group.has_value());
    const int v0 = vocab_par ? eng->cfg.vocab_offset : 0;
    const int v_loc = vocab_par ? eng->cfg.vocab_local : eng->cfg.vocab_size;

    double total_nll = 0.0;
    int actual_chunks = 0;
    std::vector<int32_t> loc_y(seq_len);
    std::vector<float> mask_y(seq_len);

    for (int c = 0; c < n_chunks; ++c) {
        int st = c * seq_len;
        if (st + seq_len + 1 > total_len) break;

        auto caches = eng->create_caches(1, seq_len + 16);
        mx::array xp(eval_ids + st, {1, seq_len}, mx::int32);
        auto h = eng->forward_layers(
            eng->embed(xp), caches, 0, eng->get_pos_lin_meta(seq_len, 0),
            (seq_len > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false
        );
        auto logits_f32 = mx::astype(eng->readout_logits(h), mx::float32);
        auto local_lse = mx::squeeze(mx::logsumexp(logits_f32, -1), 0);

        for (int t = 0; t < seq_len; ++t) {
            int32_t yt = eval_ids[st + 1 + t];
            if (yt >= v0 && yt < v0 + v_loc) {
                loc_y[t] = yt - v0;
                mask_y[t] = 1.0f;
            } else {
                loc_y[t] = 0;
                mask_y[t] = 0.0f;
            }
        }
        auto idx_y = mx::reshape(mx::array(loc_y.begin(), {seq_len}, mx::int32), {1, seq_len, 1});
        auto mask_mx = mx::array(mask_y.begin(), {seq_len}, mx::float32);
        auto picked = mx::multiply(mx::reshape(mx::take_along_axis(logits_f32, idx_y, -1), {seq_len}), mask_mx);

        mx::array nll_vec = local_lse;
        if (vocab_par) {
            auto packed = mx::expand_dims(mx::stack({local_lse, picked}, 0), 0);
            auto gathered = mx::distributed::all_gather(packed, *eng->tp_group);
            const int W = eng->cfg.tp_world_size;
            auto g_lse = mx::reshape(mx::slice(gathered, {0, 0, 0}, {W, 1, seq_len}), {W, seq_len});
            auto g_tgt = mx::reshape(mx::slice(gathered, {0, 1, 0}, {W, 2, seq_len}), {W, seq_len});
            auto full_lse = mx::logsumexp(g_lse, 0);
            auto full_tgt = mx::sum(g_tgt, 0);
            nll_vec = mx::subtract(full_lse, full_tgt);
        } else {
            nll_vec = mx::subtract(local_lse, picked);
        }

        auto mean_nll = mx::mean(nll_vec);
        mean_nll.eval();
        total_nll += static_cast<double>(mean_nll.data<float>()[0]);
        ++actual_chunks;
    }
    if (actual_chunks == 0) return -1.0;
    return std::exp(total_nll / static_cast<double>(actual_chunks));
}

// ---------------------------------------------------------------------------
// 4. Zero-Python C++20 Replicated Neural Draft Speculation (TP=1 or TP=2)
//    Both ranks run an identical tiny local draft model (0 RDMA syncs) and
//    verify all K+1 tokens in ONE parallel NAX + 3x TB5 TP=2 causal sweep.
//    Mathematically guaranteed 100% bit-exact greedy equivalence to target L=1.
// ---------------------------------------------------------------------------
int silicon_engine_generate_neural_spec_b1(
    CppSiliconEngine* target,
    CppSiliconEngine* draft,
    const int32_t* prompt_ids,
    int prompt_len,
    int max_new_tokens,
    int draft_k,
    int adaptive_k,
    int32_t* out_tokens,
    RunStats* out_stats
) {
    if (!target || !draft || !prompt_ids || prompt_len <= 0 || max_new_tokens <= 0 || !out_tokens) {
        return 0;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const int max_k = std::max(1, std::min(draft_k, 16));
    const int max_slots = prompt_len + max_new_tokens + max_k + 32;
    auto t_caches = target->create_caches(1, max_slots);
    auto d_caches = draft->create_caches(1, max_slots);
    const bool target_has_moe = std::any_of(
        target->layers.begin(), target->layers.end(),
        [](const LayerWeights& lw) { return lw.is_moe; }
    );

    // 1. Prefill both target (TP=1/2) and local replicated draft (TP=1) with last-token-only lm_head
    auto t_pre0 = std::chrono::steady_clock::now();
    int pre_off = 0;
    std::optional<mx::array> ht;
    const int nspec_chunk = target->has_any_deltanet() ? 512 : 2048;
    for (int st = 0; st < prompt_len; st += nspec_chunk) {
        const int cl = std::min(nspec_chunk, prompt_len - st);
        mx::array xpc(prompt_ids + st, {1, cl}, mx::int32);
        ht = target->forward_layers(
            target->embed(xpc), t_caches, 0, target->get_pos_lin_meta(cl, pre_off),
            (cl > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false
        );
        if (st + cl < prompt_len) {
            mx::eval(*ht);
        }
        pre_off += cl;
    }
    auto ht_last = mx::slice(*ht, {0, ht->shape(1) - 1, 0}, {1, ht->shape(1), target->cfg.hidden_size});
    auto pr_t = target->readout_argmax(ht_last);
    int d_pre_off = 0;
    pr_t.eval();
    double t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();

    int32_t first_tok = static_cast<int32_t>(pr_t.data<uint32_t>()[0]);
    out_tokens[0] = first_tok;
    int n_gen = 1;
    int32_t next_tok = first_tok;
    int offset = prompt_len;
    int draft_offset = prompt_len;
    int deep_sweeps = 0;

    bool draft_has_pending_prev = false;
    int32_t draft_pending_prev = 0;

    const bool sync_draft_rdma = []() {
        if (const char* v = std::getenv("SILICON_NEURAL_SPEC_SYNC_DRAFT")) {
            return std::atoi(v) != 0;
        }
        return false;
    }();
    const bool target_is_tp = (target->cfg.tp_world_size > 1 && target->tp_group.has_value());

    float ema_acc = float(max_k) * 0.65f + 1.0f;
    int eff_k = max_k;
    int sweep_idx = 0;
    int32_t cand[24];

    auto t_dec0 = std::chrono::steady_clock::now();
    // Deferred post-TTFT draft prefill: first_tok is already emitted to caller at t_prefill!
    if (max_new_tokens > 1) {
        const int dspec_chunk = draft->has_any_deltanet() ? 512 : 2048;
        std::optional<mx::array> hd;
        for (int st = 0; st < prompt_len; st += dspec_chunk) {
            const int cl = std::min(dspec_chunk, prompt_len - st);
            mx::array xpc(prompt_ids + st, {1, cl}, mx::int32);
            hd = draft->forward_layers(
                draft->embed(xpc), d_caches, 0, draft->get_pos_lin_meta(cl, d_pre_off),
                (cl > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false
            );
            mx::eval(*hd);
            d_pre_off += cl;
        }
    }
    while (n_gen < max_new_tokens) {
        ++sweep_idx;
        const int rem = max_new_tokens - n_gen;
        int step_k = eff_k;
        if (adaptive_k) {
            if (target_has_moe && sweep_idx >= 3 && ema_acc < 1.85f) {
                // Sparse MoE guard: avoid expert fan-out overhead on cold low-agreement prose
                step_k = ((sweep_idx & 7) == 0) ? std::min(max_k, 2) : 0;
            } else {
                if (ema_acc >= float(eff_k) + 0.35f && eff_k < max_k) {
                    eff_k += 1;
                } else if (ema_acc < 1.35f && eff_k > 1) {
                    eff_k = std::max(1, eff_k - 1);
                }
                step_k = eff_k;
            }
        }
        const int cur_k = (rem > 1) ? std::min(step_k, rem - 1) : 0;

        if (cur_k <= 0) {
            mx::array xt(&next_tok, {1, 1}, mx::int32);
            auto hf = target->forward_layers(
                target->embed(xt), t_caches, 0, target->get_pos_lin_meta(1, offset),
                "", std::nullopt, std::nullopt, false, false
            );
            auto pr = target->readout_argmax(hf);
            pr.eval();
            int32_t nxt = static_cast<int32_t>(pr.data<uint32_t>()[0]);
            out_tokens[n_gen++] = nxt;
            // Keep local draft KV aligned if we wake back up later
            if (draft_has_pending_prev) {
                int32_t pair_toks[2] = {draft_pending_prev, next_tok};
                mx::array xd(pair_toks, {1, 2}, mx::int32);
                auto hd_s = draft->forward_layers(
                    draft->embed(xd), d_caches, 0, draft->get_pos_lin_meta(2, draft_offset),
                    "causal", std::nullopt, std::nullopt, false, false
                );
                hd_s.eval();
                draft_offset += 2;
                draft_has_pending_prev = false;
            } else {
                mx::array xd(&next_tok, {1, 1}, mx::int32);
                auto hd_s = draft->forward_layers(
                    draft->embed(xd), d_caches, 0, draft->get_pos_lin_meta(1, draft_offset),
                    "", std::nullopt, std::nullopt, false, false
                );
                hd_s.eval();
                draft_offset += 1;
            }
            next_tok = nxt;
            offset += 1;
            ++deep_sweeps;
            continue;
        }

        // 2. Local Replicated Neural Draft Phase (0 RDMA syncs!)
        // Zero-sync GPU-chained mode (default): chains all cur_k draft steps + target verification
        // into ONE continuous Metal graph (1 CPU-GPU sync per sweep instead of cur_k + 1!).
        const int L = cur_k + 1;
        std::optional<mx::array> x_batch_opt;
        if (!sync_draft_rdma) {
            std::vector<mx::array> gpu_toks;
            gpu_toks.reserve(L);
            mx::array cur_tok_gpu(&next_tok, {1, 1}, mx::int32);
            gpu_toks.push_back(cur_tok_gpu);
            for (int s = 0; s < cur_k; ++s) {
                if (s == 0 && draft_has_pending_prev) {
                    int32_t pair_toks[2] = {draft_pending_prev, next_tok};
                    mx::array xd(pair_toks, {1, 2}, mx::int32);
                    auto h = draft->forward_layers(
                        draft->embed(xd), d_caches, 0, draft->get_pos_lin_meta(2, draft_offset),
                        "causal", std::nullopt, std::nullopt, false, false
                    );
                    auto p = draft->readout_argmax(h);
                    cur_tok_gpu = mx::astype(mx::slice(p, {0, 1}, {1, 2}), mx::int32);
                    draft_offset += 2;
                    draft_has_pending_prev = false;
                } else {
                    auto h = draft->forward_layers(
                        draft->embed(cur_tok_gpu), d_caches, 0, draft->get_pos_lin_meta(1, draft_offset),
                        "", std::nullopt, std::nullopt, false, false
                    );
                    auto p = draft->readout_argmax(h);
                    cur_tok_gpu = mx::astype(p, mx::int32);
                    draft_offset += 1;
                }
                mx::async_eval({cur_tok_gpu});
                gpu_toks.push_back(cur_tok_gpu);
            }
            mx::array x_gpu = mx::concatenate(gpu_toks, 1);
            if (target_is_tp) {
                // 17 us GPU-graph Rank-0 broadcast (56B) -> 100% deadlock-free across any drafter/quant!
                mx::array z_or_x = (target->cfg.tp_rank == 0) ? x_gpu : mx::zeros({1, L}, mx::int32);
                x_gpu = mx::distributed::all_sum(z_or_x, *target->tp_group);
            }
            x_batch_opt = std::move(x_gpu);
        } else {
            cand[0] = next_tok;
            for (int s = 0; s < cur_k; ++s) {
                if (s == 0 && draft_has_pending_prev) {
                    int32_t pair_toks[2] = {draft_pending_prev, next_tok};
                    mx::array xd(pair_toks, {1, 2}, mx::int32);
                    auto h = draft->forward_layers(
                        draft->embed(xd), d_caches, 0, draft->get_pos_lin_meta(2, draft_offset),
                        "causal", std::nullopt, std::nullopt, false, false
                    );
                    auto p = draft->readout_argmax(h);
                    p.eval();
                    cand[1] = static_cast<int32_t>(p.data<uint32_t>()[1]);
                    draft_offset += 2;
                    draft_has_pending_prev = false;
                } else {
                    mx::array xd(&cand[s], {1, 1}, mx::int32);
                    auto h = draft->forward_layers(
                        draft->embed(xd), d_caches, 0, draft->get_pos_lin_meta(1, draft_offset),
                        "", std::nullopt, std::nullopt, false, false
                    );
                    auto p = draft->readout_argmax(h);
                    p.eval();
                    cand[s + 1] = static_cast<int32_t>(p.data<uint32_t>()[0]);
                    draft_offset += 1;
                }
            }
            if (target_is_tp) {
                int32_t sync_in[24];
                for (int s = 0; s < cur_k; ++s) {
                    sync_in[s] = (target->cfg.tp_rank == 0) ? cand[s + 1] : 0;
                }
                mx::array s_arr(sync_in, {cur_k}, mx::int32);
                auto s_out = mx::distributed::all_sum(s_arr, *target->tp_group);
                s_out.eval();
                const int32_t* sp = s_out.data<int32_t>();
                for (int s = 0; s < cur_k; ++s) {
                    cand[s + 1] = sp[s];
                }
            }
            x_batch_opt = mx::array(cand, {1, L}, mx::int32);
        }

        // 3. Target Parallel Causal Verification Sweep (L = cur_k + 1)
        const mx::array& x_batch = *x_batch_opt;
        auto hf = target->forward_layers(
            target->embed(x_batch), t_caches, 0, target->get_pos_lin_meta(L, offset),
            "causal", std::nullopt, std::nullopt, false, true
        );
        auto pr = target->readout_argmax(hf);
        mx::eval({x_batch, pr});
        if (!sync_draft_rdma) {
            const int32_t* xb_ptr = x_batch.data<int32_t>();
            for (int j = 0; j < L; ++j) cand[j] = xb_ptr[j];
        }
        const uint32_t* preds = pr.data<uint32_t>();
        ++deep_sweeps;

        int mismatch_at = -1;
        for (int j = 0; j < cur_k; ++j) {
            if (cand[j + 1] != static_cast<int32_t>(preds[j])) {
                mismatch_at = j;
                break;
            }
        }
        const int keep_nodes = (mismatch_at < 0) ? L : (mismatch_at + 1);

        // Emit exact greedy target tokens
        for (int j = 0; j < keep_nodes && n_gen < max_new_tokens; ++j) {
            out_tokens[n_gen++] = static_cast<int32_t>(preds[j]);
        }

        // Zero-copy KV cache rewind on target
        for (auto& lc : t_caches) {
            if (!lc.is_deltanet) {
                lc.slot_cursor -= (L - keep_nodes);
                lc.staged_k.reset();
                lc.staged_v.reset();
            } else {
                lc.state_s_t = mx::slice(*lc.staged_steps, {keep_nodes - 1, 0, 0, 0},
                                         {keep_nodes, target->cfg.n_kv_heads, target->cfg.head_dim, target->cfg.head_dim});
                auto kn = mx::slice(*lc.staged_k, {0, 0, 0, 0}, {1, target->cfg.n_kv_heads, keep_nodes, target->cfg.head_dim});
                auto vn = mx::slice(*lc.staged_v, {0, 0, 0, 0}, {1, target->cfg.n_kv_heads, keep_nodes, target->cfg.head_dim});
                auto [wc, fk, fv] = lc.dn_build_full_kv(kn, vn);
                lc.dn_set_from_combined(fk, fv, wc + keep_nodes);
                lc.staged_steps.reset();
                lc.staged_k.reset();
                lc.staged_v.reset();
            }
        }

        // Zero-copy KV cache rewind on local draft
        if (keep_nodes <= cur_k) {
            const int rewind_d = cur_k - keep_nodes;
            for (auto& lc : d_caches) {
                if (!lc.is_deltanet) {
                    lc.slot_cursor -= rewind_d;
                }
            }
            draft_offset -= rewind_d;
            draft_has_pending_prev = false;
        } else {
            // All cur_k drafts accepted + 1 bonus token: draft needs cand[cur_k] on next sweep
            draft_has_pending_prev = true;
            draft_pending_prev = cand[cur_k];
        }

        next_tok = static_cast<int32_t>(preds[keep_nodes - 1]);
        offset += keep_nodes;
        ema_acc = 0.75f * ema_acc + 0.25f * float(keep_nodes);
    }

    double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    if (out_stats) {
        size_t kv_b = 0;
        for (const auto& lc : t_caches) kv_b += lc.active_bytes(offset);
        out_stats->prefill_sec = t_prefill;
        out_stats->decode_sec = t_dec;
        out_stats->aggregate_tps = double(std::max(0, n_gen - 1)) / std::max(1e-6, t_dec);
        out_stats->per_user_tps = out_stats->aggregate_tps;
        out_stats->tokens_per_sweep = double(std::max(0, n_gen - 1)) / std::max(1, deep_sweeps);
        out_stats->active_kv_mib = double(kv_b) / (1024.0 * 1024.0);
        out_stats->total_generated_tokens = n_gen;
        out_stats->deep_sweeps = deep_sweeps;
    }
    return n_gen;
}

// ---------------------------------------------------------------------------
// 5. Speculative TREE Verification (M = 2..128 nodes in ONE target sweep)
//    Replicated GPU draft LM builds an EAGLE-2-style dynamic top-b tree (one tree-attention
//    draft forward per depth level), rank-0 broadcasts the tree (TP), the target verifies all
//    M nodes in one sweep with an exact [1, 1, M, past + M] tree-causal mask, walks the greedy
//    path by parent index and compacts the winning branch's KV. Output == target greedy decode.
// ---------------------------------------------------------------------------
int silicon_engine_generate_tree_spec_b1(
    CppSiliconEngine* target,
    CppSiliconEngine* draft,
    const int32_t* prompt_ids,
    int prompt_len,
    int max_new_tokens,
    int max_nodes,
    int max_depth,
    int branch,
    int width,
    float min_cum_prob,
    int32_t* out_tokens,
    RunStats* out_stats,
    TreeSpecStats* out_tree
) {
    if (!target || !draft || !prompt_ids || prompt_len <= 0 || max_new_tokens <= 0 || !out_tokens) return -1;
    if (target->has_any_deltanet() || draft->has_any_deltanet()) return -2;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    DraftTreeParams P{};
    P.max_nodes = std::max(1, std::min(max_nodes, kMaxTreeNodes));
    P.branch = std::max(1, std::min(branch, 16));
    P.width = std::max(1, std::min(width, 32));
    P.min_logp = (min_cum_prob > 0.0f) ? std::log(min_cum_prob) : -1e30f;
    const int dmax = std::max(0, std::min(max_depth, P.max_nodes - 1));

    const int max_slots = prompt_len + max_new_tokens + kMaxTreeNodes + 64;
    auto t_caches = target->create_caches(1, max_slots);
    auto d_caches = draft->create_caches(1, max_slots + kMaxTreeNodes * 2);
    const bool target_is_tp = (target->cfg.tp_world_size > 1 && target->tp_group.has_value());

    auto t_pre0 = std::chrono::steady_clock::now();
    int offset = 0;
    std::optional<mx::array> ht;
    const int tree_pre_chunk = 2048;
    for (int st = 0; st < prompt_len; st += tree_pre_chunk) {
        const int cl = std::min(tree_pre_chunk, prompt_len - st);
        mx::array xp(prompt_ids + st, {1, cl}, mx::int32);
        ht = target->forward_layers(
            target->embed(xp), t_caches, 0, target->get_pos_lin_meta(cl, offset),
            (cl > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false
        );
        mx::eval(*ht);
        offset += cl;
    }
    auto pr_t = target->readout_argmax(mx::slice(*ht, {0, ht->shape(1) - 1, 0}, {1, ht->shape(1), target->cfg.hidden_size}));
    pr_t.eval();
    double t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();

    int32_t next_tok = static_cast<int32_t>(pr_t.data<uint32_t>()[0]);
    out_tokens[0] = next_tok;
    int n_gen = 1;
    std::vector<int32_t> pending;
    std::vector<DraftNode> nodes;
    nodes.reserve(1024);
    std::vector<int32_t> v_toks(kMaxTreeNodes), v_pars(kMaxTreeNodes), v_orig(kMaxTreeNodes);
    std::vector<int32_t> acc_nodes(kMaxTreeNodes + 1), acc_toks(kMaxTreeNodes + 1);
    std::vector<int32_t> pk(1 + 2 * kMaxTreeNodes);
    PendingTreeVerify pv;

    double draft_sec = 0.0, verify_sec = 0.0;
    double sum_nodes = 0.0, sum_depth = 0.0, sum_levels = 0.0, sum_acc = 0.0;
    int sweeps = 0, max_seen = 0, desyncs = 0, branching = 0;

    auto t_dec0 = std::chrono::steady_clock::now();
    // Deferred post-TTFT draft prefill: first token is already emitted at t_prefill!
    int d_slot = 0;
    if (max_new_tokens > 1) {
        for (int st = 0; st < prompt_len; st += tree_pre_chunk) {
            const int cl = std::min(tree_pre_chunk, prompt_len - st);
            mx::array xp(prompt_ids + st, {1, cl}, mx::int32);
            auto hd = draft->forward_layers(
                draft->embed(xp), d_caches, 0, draft->get_pos_lin_meta(cl, d_slot),
                (cl > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false
            );
            mx::eval(hd);
            d_slot += cl;
        }
    }
    while (n_gen < max_new_tokens) {
        const int rem = max_new_tokens - n_gen;
        const int depth_cap = (rem > 1) ? std::min(dmax, rem - 1) : 0;

        auto td0 = std::chrono::steady_clock::now();
        int R = 0, levels = 0;
        int M = build_draft_tree(
            draft, d_caches, d_slot, pending, next_tok, P, depth_cap, nodes, R, levels,
            v_toks.data(), v_pars.data(), v_orig.data()
        );
        int n_fwd = 0;
        for (const auto& nd : nodes) {
            if (nd.dslot >= 0) ++n_fwd;
        }
        bool desync = false;
        if (target_is_tp) {
            std::fill(pk.begin(), pk.end(), 0);
            if (target->cfg.tp_rank == 0) {
                pk[0] = M;
                for (int u = 0; u < M; ++u) {
                    pk[1 + u] = v_toks[u];
                    pk[1 + kMaxTreeNodes + u] = v_pars[u] + 1;  // +1 so the root's -1 survives all_sum with zeros
                }
            }
            mx::array pa(pk.data(), {1 + 2 * kMaxTreeNodes}, mx::int32);
            auto pb = mx::distributed::all_sum(pa, *target->tp_group);
            pb.eval();
            const int32_t* bp = pb.data<int32_t>();
            const int Mb = bp[0];
            if (Mb != M) desync = true;
            for (int u = 0; u < Mb && !desync; ++u) {
                if (bp[1 + u] != v_toks[u] || bp[1 + kMaxTreeNodes + u] - 1 != v_pars[u]) desync = true;
            }
            if (desync) {
                M = Mb;
                for (int u = 0; u < M; ++u) {
                    v_toks[u] = bp[1 + u];
                    v_pars[u] = bp[1 + kMaxTreeNodes + u] - 1;
                }
                ++desyncs;
            }
        }
        draft_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();

        auto tv0 = std::chrono::steady_clock::now();
        if (tree_verify_submit(target, t_caches, offset, v_toks.data(), v_pars.data(), M, pv) != 0) return -3;
        int dep_max = 0;
        bool is_branch = false;
        for (int u = 1; u < M; ++u) {
            dep_max = std::max(dep_max, pv.deps[u]);
            if (v_pars[u] != u - 1) is_branch = true;
        }
        const int m = tree_verify_finish(target, t_caches, offset, pv, acc_nodes.data(), acc_toks.data(), nullptr);
        verify_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();

        draft_commit_path(d_caches, d_slot, pending, nodes, R, n_fwd, acc_nodes.data(), acc_toks.data(), m, v_orig.data(), desync);

        ++sweeps;
        sum_nodes += M;
        sum_depth += dep_max;
        sum_levels += levels;
        sum_acc += m;
        max_seen = std::max(max_seen, M);
        if (is_branch) ++branching;

        for (int j = 0; j < m && n_gen < max_new_tokens; ++j) out_tokens[n_gen++] = acc_toks[j];
        next_tok = acc_toks[m - 1];
    }
    double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();

    if (out_stats) {
        size_t kv_b = 0;
        for (const auto& lc : t_caches) kv_b += lc.active_bytes(offset);
        out_stats->prefill_sec = t_prefill;
        out_stats->decode_sec = t_dec;
        out_stats->aggregate_tps = double(std::max(0, n_gen - 1)) / std::max(1e-6, t_dec);
        out_stats->per_user_tps = out_stats->aggregate_tps;
        out_stats->tokens_per_sweep = double(std::max(0, n_gen - 1)) / std::max(1, sweeps);
        out_stats->active_kv_mib = double(kv_b) / (1024.0 * 1024.0);
        out_stats->total_generated_tokens = n_gen;
        out_stats->deep_sweeps = sweeps;
    }
    if (out_tree) {
        const double sw = double(std::max(1, sweeps));
        out_tree->draft_sec = draft_sec;
        out_tree->verify_sec = verify_sec;
        out_tree->mean_tree_nodes = sum_nodes / sw;
        out_tree->mean_tree_depth = sum_depth / sw;
        out_tree->mean_draft_levels = sum_levels / sw;
        out_tree->mean_accept_len = sum_acc / sw;
        out_tree->sweeps = sweeps;
        out_tree->max_tree_nodes_seen = max_seen;
        out_tree->desync_sweeps = desyncs;
        out_tree->branching_sweeps = branching;
    }
    return n_gen;
}

// ---------------------------------------------------------------------------
// 6. Stateful Tree-Verification Session API (for external drafters, e.g. the async 16-Core ANE
//    EAGLE head): Python/ObjC drafts a tree on the ANE while the GPU verifies the previous one.
//    verify_submit() only enqueues the Metal graph (mx::async_eval) and returns immediately.
// ---------------------------------------------------------------------------
void* silicon_tree_session_create(CppSiliconEngine* eng, int max_ctx) {
    if (!eng || eng->has_any_deltanet()) return nullptr;
    auto* s = new TreeSession();
    s->eng = eng;
    s->caches = eng->create_caches(1, std::max(256, max_ctx) + kMaxTreeNodes + 64);
    s->offset = 0;
    return s;
}

void silicon_tree_session_destroy(void* sp) {
    delete reinterpret_cast<TreeSession*>(sp);
}

int silicon_tree_session_offset(void* sp) {
    return sp ? reinterpret_cast<TreeSession*>(sp)->offset : -1;
}

// Prefill `n` tokens; writes the final-normed hidden of the last token (float32 [H]) and returns the greedy next token.
int silicon_tree_session_prefill(void* sp, const int32_t* ids, int n, float* out_h) {
    auto* s = reinterpret_cast<TreeSession*>(sp);
    if (!s || !ids || n <= 0 || s->pv.active) return -1;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    CppSiliconEngine* eng = s->eng;
    std::optional<mx::array> h;
    std::vector<std::optional<mx::array>> cap_h(s->aux_layers.size());
    const bool do_cap = !s->aux_layers.empty();
    const int H = eng->cfg.hidden_size;
    const size_t n_aux = s->aux_layers.size();
    if (do_cap) {
        s->last_aux_len = n;
        s->last_aux_h.assign(size_t(n) * n_aux * H, 0.0f);
    }
    for (int st = 0; st < n; st += 512) {
        const int cl = std::min(512, n - st);
        mx::array xp(ids + st, {1, cl}, mx::int32);
        h = eng->forward_layers(
            eng->embed(xp), s->caches, 0, eng->get_pos_lin_meta(cl, s->offset),
            (cl > 1) ? "causal" : "", std::nullopt, std::nullopt, true, false,
            std::nullopt, 0, -1,
            do_cap ? &s->aux_layers : nullptr,
            do_cap ? &cap_h : nullptr
        );
        mx::eval(*h);
        if (do_cap) {
            for (size_t ci = 0; ci < n_aux; ++ci) {
                if (cap_h[ci].has_value()) {
                    auto f = mx::contiguous(mx::astype(mx::reshape(*cap_h[ci], {cl, H}), mx::float32));
                    f.eval();
                    const float* src = f.data<float>();
                    for (int t = 0; t < cl; ++t) {
                        std::memcpy(
                            s->last_aux_h.data() + ((size_t(st + t) * n_aux + ci) * H),
                            src + size_t(t) * H,
                            size_t(H) * sizeof(float)
                        );
                    }
                    cap_h[ci].reset();
                }
            }
        }
        s->offset += cl;
    }
    const int last_pos = h->shape(1) - 1;
    auto last = mx::slice(*h, {0, last_pos, 0}, {1, last_pos + 1, H});
    auto pr = eng->readout_argmax(last);
    pr.eval();
    if (out_h) copy_vec_f32(mx::reshape(last, {H}), out_h);
    return static_cast<int>(pr.data<uint32_t>()[0]);
}

int silicon_tree_session_set_aux_layers(void* sp, const int32_t* layers, int n_layers) {
    auto* s = reinterpret_cast<TreeSession*>(sp);
    if (!s || n_layers < 0 || n_layers > 8) return -1;
    s->aux_layers.clear();
    for (int i = 0; i < n_layers; ++i) {
        if (layers[i] < 0 || layers[i] >= s->eng->cfg.n_layers) return -2;
        s->aux_layers.push_back(layers[i]);
    }
    s->last_aux_len = 0;
    s->last_aux_h.clear();
    return 0;
}

int silicon_tree_session_get_aux_hidden(void* sp, float* out_aux_h) {
    auto* s = reinterpret_cast<TreeSession*>(sp);
    if (!s || !out_aux_h || s->last_aux_h.empty() || s->last_aux_len <= 0) return -1;
    const size_t n_aux = s->aux_layers.size();
    const size_t H = static_cast<size_t>(s->eng->cfg.hidden_size);
    const size_t last_off = size_t(s->last_aux_len - 1) * n_aux * H;
    std::memcpy(out_aux_h, s->last_aux_h.data() + last_off, n_aux * H * sizeof(float));
    return static_cast<int>(n_aux);
}

int silicon_tree_session_get_aux_hidden_seq(void* sp, float* out_aux_h, int max_tokens) {
    auto* s = reinterpret_cast<TreeSession*>(sp);
    if (!s || !out_aux_h || s->last_aux_h.empty() || s->last_aux_len <= 0) return -1;
    const int n_tok = std::min(s->last_aux_len, max_tokens);
    const size_t n_aux = s->aux_layers.size();
    const size_t H = static_cast<size_t>(s->eng->cfg.hidden_size);
    std::memcpy(out_aux_h, s->last_aux_h.data(), size_t(n_tok) * n_aux * H * sizeof(float));
    return n_tok;
}

int silicon_tree_session_verify_submit(void* sp, const int32_t* toks, const int32_t* pars, int M) {
    auto* s = reinterpret_cast<TreeSession*>(sp);
    if (!s || s->pv.active) return -1;
    return tree_verify_submit(
        s->eng, s->caches, s->offset, toks, pars, M, s->pv,
        s->aux_layers.empty() ? nullptr : &s->aux_layers, 0, nullptr
    );
}

// Apple Mirror-SD mid-layer split verify submit:
// Runs Layers [0..split_layer-1], writes root mid-layer hidden state to out_mid_h (float32 [H]),
// then immediately enqueues Layers [split_layer..N-1] asynchronously on GPU so caller can run ANE concurrently!
int silicon_tree_session_verify_submit_split(
    void* sp, const int32_t* toks, const int32_t* pars, int M, int split_layer, float* out_mid_h
) {
    auto* s = reinterpret_cast<TreeSession*>(sp);
    if (!s || s->pv.active) return -1;
    return tree_verify_submit(
        s->eng, s->caches, s->offset, toks, pars, M, s->pv,
        s->aux_layers.empty() ? nullptr : &s->aux_layers, split_layer, out_mid_h
    );
}

// Blocks until the submitted sweep is done. Writes accepted greedy tokens (last = bonus/next root token),
// accepted node indices, and the hidden (float32 [H]) at the last accepted node. Returns m.
int silicon_tree_session_verify_wait(void* sp, int32_t* out_acc_toks, int32_t* out_acc_nodes, float* out_h) {
    auto* s = reinterpret_cast<TreeSession*>(sp);
    if (!s || !s->pv.active || !out_acc_toks) return -1;
    int32_t nodes_buf[kMaxTreeNodes + 1];
    int32_t* nodes_ptr = out_acc_nodes ? out_acc_nodes : nodes_buf;
    std::optional<mx::array> last_h;
    const int m = tree_verify_finish(
        s->eng, s->caches, s->offset, s->pv, nodes_ptr, out_acc_toks,
        out_h ? &last_h : nullptr
    );
    if (m > 0) {
        if (out_h) copy_vec_f32(*last_h, out_h);
        if (!s->aux_layers.empty() && s->pv.captured_h.size() == s->aux_layers.size()) {
            const int H = s->eng->cfg.hidden_size;
            const size_t n_aux = s->aux_layers.size();
            s->last_aux_len = m;
            s->last_aux_h.assign(size_t(m) * n_aux * H, 0.0f);
            mx::array acc_idx(nodes_ptr, {m}, mx::int32);
            for (size_t ci = 0; ci < n_aux; ++ci) {
                if (s->pv.captured_h[ci].has_value()) {
                    auto gathered = mx::take(*s->pv.captured_h[ci], acc_idx, 1);  // [1, m, H]
                    auto f = mx::contiguous(mx::astype(mx::reshape(gathered, {m, H}), mx::float32));
                    f.eval();
                    const float* src = f.data<float>();
                    for (int t = 0; t < m; ++t) {
                        std::memcpy(
                            s->last_aux_h.data() + ((size_t(t) * n_aux + ci) * H),
                            src + size_t(t) * H,
                            size_t(H) * sizeof(float)
                        );
                    }
                }
            }
        }
    }
    s->pv.captured_h.clear();
    return m;
}

// Standalone parity + latency microbenchmark for custom Metal bitmask Tree-Causal FlashAttention
// vs MLX float-mask SDPA (`M <= 64`, arbitrary `past_len`, `H_Q`, `H_KV`, `HEAD_DIM`).
int silicon_tree_causal_sdpa_bench(
    int h_q,
    int h_kv,
    int head_dim,
    int past_len,
    int M,
    int iters,
    float* out_max_err,
    double* out_flash_ms,
    double* out_ref_ms
) {
    if (M < 1 || M > 64 || h_q <= 0 || h_kv <= 0 || (h_q % h_kv) != 0) return -1;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) return -2;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const auto dt = mx::float16;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const int scale_nano = static_cast<int>(std::llround(double(scale) * 1e9));
    const int kv_cap = past_len + M + 64;

    // Build a realistic 4-ary balanced tree of M nodes
    std::vector<int32_t> pars(M, -1);
    for (int u = 1; u < M; ++u) pars[u] = (u - 1) / 4;

    // Compact 64-bit bitmasks [M, 2] uint32
    mx::array bit_mask = build_tree_bitmasks(pars.data(), M);
    int32_t meta_vals[3] = {past_len, M, kv_cap};
    mx::array meta_arr(meta_vals, {3}, mx::int32);

    // Dense [1, 1, M, past_len + M] additive float16 mask for reference MLX SDPA
    std::vector<float> dense_m(size_t(M) * (past_len + M), 0.0f);
    std::vector<uint64_t> bits(M, 0ULL);
    for (int u = 0; u < M; ++u) {
        bits[u] = (1ULL << u);
        if (pars[u] >= 0) bits[u] |= bits[pars[u]];
        for (int j = 0; j < M; ++j) {
            if (((bits[u] >> j) & 1ULL) == 0ULL) {
                dense_m[size_t(u) * (past_len + M) + past_len + j] = -1e4f;
            }
        }
    }
    mx::array ref_mask = mx::astype(mx::array(dense_m.data(), {1, 1, M, past_len + M}, mx::float32), dt);

    mx::random::seed(42);
    auto q = mx::astype(mx::random::normal({1, h_q, M, head_dim}), dt);
    auto k_buf = mx::astype(mx::random::normal({1, h_kv, kv_cap, head_dim}), dt);
    auto v_buf = mx::astype(mx::random::normal({1, h_kv, kv_cap, head_dim}), dt);
    auto k_view = mx::slice(k_buf, {0, 0, 0, 0}, {1, h_kv, past_len + M, head_dim});
    auto v_view = mx::slice(v_buf, {0, 0, 0, 0}, {1, h_kv, past_len + M, head_dim});
    mx::eval({q, k_buf, v_buf, bit_mask, meta_arr, ref_mask});

    const int gblk = ((h_q / h_kv) >= 2) ? 2 : 1;
    auto run_flash = [&]() {
        return get_kernels().tree_causal_sdpa(
            {q, k_buf, v_buf, bit_mask, meta_arr},
            {{1, h_q, M, head_dim}},
            {dt},
            {M * 128, h_q / gblk, 1},
            {128, 1, 1},
            {
                {"T", dt},
                {"H_Q", h_q},
                {"H_KV", h_kv},
                {"HEAD_DIM", head_dim},
                {"SCALE_NANO", scale_nano},
            },
            std::nullopt,
            false,
            {}
        )[0];
    };
    auto run_ref = [&]() {
        return mx::fast::scaled_dot_product_attention(q, k_view, v_view, scale, -1, "", ref_mask);
    };

    // Warmup & exact parity check
    auto o_flash = run_flash();
    auto o_ref = run_ref();
    auto diff = mx::max(mx::abs(mx::subtract(mx::astype(o_flash, mx::float32), mx::astype(o_ref, mx::float32))));
    mx::eval({diff});
    if (out_max_err) *out_max_err = diff.data<float>()[0];

    const int n_it = std::max(1, iters);
    for (int i = 0; i < 3; ++i) { mx::eval(run_flash()); mx::eval(run_ref()); }

    auto tf0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_it; ++i) {
        auto o = run_flash();
        mx::eval(o);
    }
    double flash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count() / n_it;

    auto tr0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_it; ++i) {
        auto o = run_ref();
        mx::eval(o);
    }
    double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count() / n_it;

    if (out_flash_ms) *out_flash_ms = flash_ms;
    if (out_ref_ms) *out_ref_ms = ref_ms;
    return 0;
}

}  // extern "C"
