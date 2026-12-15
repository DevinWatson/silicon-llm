// Fast Multi-Core Apple M5 Max C++20 + Accelerate AMX Block-Cholesky GPTQ & MLX Bit-Packer
// Parallelizes output-row tiles across all M5 Max CPU cores via Grand Central Dispatch (`dispatch_apply`)
// and uses Accelerate `cblas_sgemm` for trailing-block Hessian error compensation.

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

inline float round_to_bf16_f32(float x, uint16_t* out_bf16 = nullptr) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(uint32_t));
    // Round-to-nearest-even / +0x7FFF truncation matching bfloat16
    uint32_t rounded = (u + 0x7FFFu) & 0xFFFF0000u;
    if (out_bf16) {
        *out_bf16 = static_cast<uint16_t>(rounded >> 16);
    }
    float res = 0.0f;
    std::memcpy(&res, &rounded, sizeof(float));
    return res;
}

// Quantize a tile of rows [r_start, r_end) independently in parallel!
void quantize_row_tile(
    float* W_full,               // [N, K] mutable row-major
    const float* U_blocks,       // [n_hb, B, B] upper-triangular Cholesky of H^{-1}
    const float* diag_H,         // [K] diagonal of H
    int N,
    int K,
    int B,
    int bits,
    int r_start,
    int r_end,
    uint8_t* q_out,              // [N, K]
    uint16_t* sc_bf16_out,       // [N, K / 64]
    uint16_t* bi_bf16_out        // [N, K / 64]
) {
    constexpr int GS = 64;
    const int n_hb = K / B;
    const int g_per_hb = B / GS;
    const int total_groups = K / GS;
    const float qmax = float((1 << bits) - 1);

    const float p_min = (bits == 2) ? 0.55f : 0.72f;
    constexpr int N_GRID = 15;
    float shrink_grid[N_GRID];
    for (int gi = 0; gi < N_GRID; ++gi) {
        shrink_grid[gi] = p_min + (1.0f - p_min) * (float(gi) / float(N_GRID - 1));
    }

    const int tile_rows = r_end - r_start;
    std::vector<float> err_block(size_t(tile_rows) * GS, 0.0f);
    std::vector<float> best_sc(tile_rows, 0.0f);
    std::vector<float> best_bi(tile_rows, 0.0f);

    for (int hb = 0; hb < n_hb; ++hb) {
        const float* U = U_blocks + size_t(hb) * B * B;
        const int col0 = hb * B;

        for (int g_loc = 0; g_loc < g_per_hb; ++g_loc) {
            const int g_glob = (col0 / GS) + g_loc;
            const int c_st = g_loc * GS;
            const int c_en = c_st + GS;
            const float* hw = diag_H + col0 + c_st;

            // 1. Optimal activation-weighted 15-point bf16 (scale, bias) search per row
            for (int ri = 0; ri < tile_rows; ++ri) {
                const int r = r_start + ri;
                const float* wg = W_full + size_t(r) * K + col0 + c_st;

                float w_min = wg[0], w_max = wg[0], w_sum = 0.0f;
                for (int k = 0; k < GS; ++k) {
                    float v = wg[k];
                    if (v < w_min) w_min = v;
                    if (v > w_max) w_max = v;
                    w_sum += v;
                }
                const float w_mu = w_sum * (1.0f / float(GS));

                float min_err = 1e30f;
                float opt_sc = 1e-8f, opt_bi = 0.0f;
                uint16_t opt_sc_u16 = 0, opt_bi_u16 = 0;

                for (int gi = 0; gi < N_GRID; ++gi) {
                    const float p = shrink_grid[gi];
                    const float lo = w_mu + p * (w_min - w_mu);
                    const float hi = w_mu + p * (w_max - w_mu);
                    const float sc_raw = std::max((hi - lo) / qmax, 1e-8f);
                    uint16_t sc_u16 = 0, bi_u16 = 0;
                    const float sc_bf = round_to_bf16_f32(sc_raw, &sc_u16);
                    const float bi_bf = round_to_bf16_f32(lo, &bi_u16);
                    const float inv_sc = 1.0f / std::max(sc_bf, 1e-12f);

                    float err = 0.0f;
                    for (int k = 0; k < GS; ++k) {
                        float qf = std::nearbyint((wg[k] - bi_bf) * inv_sc);
                        if (qf < 0.0f) qf = 0.0f;
                        if (qf > qmax) qf = qmax;
                        float diff = wg[k] - (qf * sc_bf + bi_bf);
                        err += (diff * diff) * std::max(hw[k], 1e-8f);
                    }
                    if (err < min_err) {
                        min_err = err;
                        opt_sc = sc_bf;
                        opt_bi = bi_bf;
                        opt_sc_u16 = sc_u16;
                        opt_bi_u16 = bi_u16;
                    }
                }
                best_sc[ri] = opt_sc;
                best_bi[ri] = opt_bi;
                sc_bf16_out[size_t(r) * total_groups + g_glob] = opt_sc_u16;
                bi_bf16_out[size_t(r) * total_groups + g_glob] = opt_bi_u16;
            }

            // 2. 64-step intra-group Cholesky OBQ/GPTQ update across the row tile
            for (int ri = 0; ri < tile_rows; ++ri) {
                const int r = r_start + ri;
                float* wg = W_full + size_t(r) * K + col0 + c_st;
                uint8_t* q_row = q_out + size_t(r) * K + col0 + c_st;
                float* e_row = err_block.data() + size_t(ri) * GS;
                const float sc = best_sc[ri];
                const float bi = best_bi[ri];
                const float inv_sc = 1.0f / std::max(sc, 1e-12f);

                for (int k = 0; k < GS; ++k) {
                    const float wk = wg[k];
                    float qf = std::nearbyint((wk - bi) * inv_sc);
                    if (qf < 0.0f) qf = 0.0f;
                    if (qf > qmax) qf = qmax;
                    q_row[k] = static_cast<uint8_t>(qf);
                    const float deq = qf * sc + bi;
                    const float u_kk = U[size_t(c_st + k) * B + (c_st + k)];
                    const float ek = (wk - deq) / u_kk;
                    e_row[k] = ek;

                    const float* u_row = U + size_t(c_st + k) * B + c_st;
                    for (int j = k + 1; j < GS; ++j) {
                        wg[j] -= ek * u_row[j];
                    }
                }
            }

            // 3. Block BLAS SGEMM update to all remaining columns [c_en .. B) in this Hessian block!
            const int rem_cols = B - c_en;
            if (rem_cols > 0) {
                // W_tile[:, col0 + c_en : col0 + B] -= err_block [tile_rows, 64] @ U[c_st:c_en, c_en:B] [64, rem_cols]
                cblas_sgemm(
                    CblasRowMajor,
                    CblasNoTrans,
                    CblasNoTrans,
                    tile_rows,
                    rem_cols,
                    GS,
                    -1.0f,
                    err_block.data(),
                    GS,
                    U + size_t(c_st) * B + c_en,
                    B,
                    1.0f,
                    W_full + size_t(r_start) * K + col0 + c_en,
                    K
                );
            }
        }
    }
}

void pack_rows_to_mlx_u32(
    const uint8_t* q_all,
    int N,
    int K,
    int bits,
    uint32_t* out_wq
) {
    if (bits == 2) {
        const int words_per_row = K / 16;
        dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const uint8_t* qr = q_all + r * K;
            uint32_t* wr = out_wq + r * words_per_row;
            for (int w = 0; w < words_per_row; ++w) {
                uint32_t acc = 0u;
                const uint8_t* p = qr + (w << 4);
                for (int k = 0; k < 16; ++k) {
                    acc |= (uint32_t(p[k] & 3u) << (2 * k));
                }
                wr[w] = acc;
            }
        });
    } else if (bits == 3) {
        // 32 3-bit weights = 96 bits = 12 bytes = 3 uint32 words
        const int blocks32 = K / 32;
        const int words_per_row = blocks32 * 3;
        dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const uint8_t* qr = q_all + r * K;
            uint8_t* out_bytes = reinterpret_cast<uint8_t*>(out_wq + r * words_per_row);
            for (int b8 = 0; b8 < K / 8; ++b8) {
                const uint8_t* p = qr + (b8 << 3);
                uint32_t b24 = 0u;
                for (int k = 0; k < 8; ++k) {
                    b24 |= (uint32_t(p[k] & 7u) << (3 * k));
                }
                out_bytes[b8 * 3 + 0] = static_cast<uint8_t>(b24 & 0xFFu);
                out_bytes[b8 * 3 + 1] = static_cast<uint8_t>((b24 >> 8) & 0xFFu);
                out_bytes[b8 * 3 + 2] = static_cast<uint8_t>((b24 >> 16) & 0xFFu);
            }
        });
    }
}

}  // namespace

extern "C" {

int fast_gptq_quantize_pack(
    float* W_rot,               // [N, K] mutable float32 buffer
    const float* U_blocks,      // [K/B, B, B] float32 upper Cholesky of H^{-1}
    const float* diag_H,        // [K] float32 diagonal of H
    int N,
    int K,
    int B,
    int bits,
    uint32_t* out_wq,           // [N, K/16] for 2-bit or [N, (K/32)*3] for 3-bit
    uint16_t* out_sc_bf16,      // [N, K/64] raw bfloat16 bits
    uint16_t* out_bi_bf16       // [N, K/64] raw bfloat16 bits
) {
    if (!W_rot || !U_blocks || !diag_H || !out_wq || !out_sc_bf16 || !out_bi_bf16) return -1;
    if (K % 64 != 0 || K % B != 0 || (bits != 2 && bits != 3)) return -2;

    std::vector<uint8_t> q_all(size_t(N) * K, 0);
    uint8_t* q_ptr = q_all.data();
    constexpr int TILE_ROWS = 64;
    const int n_tiles = (N + TILE_ROWS - 1) / TILE_ROWS;

    dispatch_apply(n_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
        const int r_st = int(ti) * TILE_ROWS;
        const int r_en = std::min(N, r_st + TILE_ROWS);
        quantize_row_tile(
            W_rot, U_blocks, diag_H, N, K, B, bits, r_st, r_en,
            q_ptr, out_sc_bf16, out_bi_bf16
        );
    });

    pack_rows_to_mlx_u32(q_all.data(), N, K, bits, out_wq);
    return 0;
}

int fast_gptq_quantize_experts_pack(
    float* W_rot_experts,       // [E, N, K] mutable float32 buffer
    const float* U_experts,     // [E_h, K/B, B, B] float32 upper Cholesky of H_e^{-1} (E_h == E or 1)
    const float* diag_experts,  // [E_h, K] float32 diagonal of H_e (E_h == E or 1)
    int E,
    int per_expert_hess,        // 1 if U_experts has E slices, 0 if shared 1 slice
    int N,
    int K,
    int B,
    int bits,
    uint32_t* out_wq,           // [E, N, w_cols]
    uint16_t* out_sc_bf16,      // [E, N, K/64]
    uint16_t* out_bi_bf16       // [E, N, K/64]
) {
    if (!W_rot_experts || !U_experts || !diag_experts || !out_wq || !out_sc_bf16 || !out_bi_bf16) return -1;
    if (E <= 0 || K % 64 != 0 || K % B != 0 || (bits != 2 && bits != 3)) return -2;

    const size_t total_rows = size_t(E) * N;
    std::vector<uint8_t> q_all(total_rows * K, 0);
    uint8_t* q_ptr = q_all.data();

    constexpr int TILE_ROWS = 64;
    const int tiles_per_exp = (N + TILE_ROWS - 1) / TILE_ROWS;
    const size_t total_tiles = size_t(E) * tiles_per_exp;
    const size_t u_exp_stride = per_expert_hess ? (size_t(K / B) * B * B) : 0;
    const size_t d_exp_stride = per_expert_hess ? size_t(K) : 0;
    const size_t groups_per_exp = size_t(N) * (K / 64);

    dispatch_apply(total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t gti) {
        const int e = int(gti / tiles_per_exp);
        const int ti = int(gti % tiles_per_exp);
        const int r_st = ti * TILE_ROWS;
        const int r_en = std::min(N, r_st + TILE_ROWS);

        quantize_row_tile(
            W_rot_experts + size_t(e) * N * K,
            U_experts + size_t(e) * u_exp_stride,
            diag_experts + size_t(e) * d_exp_stride,
            N,
            K,
            B,
            bits,
            r_st,
            r_en,
            q_ptr + size_t(e) * N * K,
            out_sc_bf16 + size_t(e) * groups_per_exp,
            out_bi_bf16 + size_t(e) * groups_per_exp
        );
    });

    pack_rows_to_mlx_u32(q_all.data(), int(total_rows), K, bits, out_wq);
    return 0;
}

}  // extern "C"
