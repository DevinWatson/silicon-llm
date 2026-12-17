#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Initialize a 3-Rail Lock-Free Thunderbolt 5 RDMA MLX distributed Group.
 *
 * Reads MLX_RANK (or JACCL_RANK), MLX_JACCL_COORDINATOR (or JACCL_COORDINATOR),
 * and SILICON_RDMA_DEVICES / MLX_IBV_DEVICES / JACCL_IBV_DEVICES (defaulting to
 * "rdma_en9,rdma_en3,rdma_en4" if unset).
 *
 * Returns an opaque heap-allocated `mlx::core::distributed::Group*` cast to
 * `void*` so `libsilicon_engine.dylib` (or Python via ctypes) can pass it
 * directly to `mlx::core::distributed::all_sum(x, *group)` with zero
 * compile-time dependency on `libsilicon_rdma.dylib`.
 *
 * Returns NULL if initialization fails and strict == 0.
 */
void* silicon_rdma_init_group(int strict);

/**
 * Explicit initializer accepting rank, coordinator ("ip:port"), and
 * comma-separated RDMA device names (e.g. "rdma_en9,rdma_en3,rdma_en4").
 * Any NULL/empty string falls back to environment variables / defaults.
 */
void* silicon_rdma_init_group_ex(
    int strict,
    int rank,
    const char* coordinator,
    const char* devices_csv);

/** Return rank (0 or 1) of the group, or -1 if group_handle is NULL. */
int silicon_rdma_rank(void* group_handle);

/** Return world size (2) of the group, or 0 if group_handle is NULL. */
int silicon_rdma_size(void* group_handle);

/** Return number of active RDMA rails (e.g. 3), or 0 if group_handle is NULL. */
int silicon_rdma_num_rails(void* group_handle);

/** Free the heap-allocated Group handle returned by silicon_rdma_init_group*. */
void silicon_rdma_free_group(void* group_handle);

/**
 * Runtime tuning knobs for hill-climbing regime thresholds without recompiling:
 *   regime1_max_bytes: <= this uses 1-rail fast path (default 24576)
 *   regime2_max_bytes: <= this uses single-thread 3-rail path (default 1048576)
 *   chunk_bytes:       Regime 3 per-rail chunk size (default 1048576, max 2097152)
 *   zero_copy:         1 to enable cached UMA reg_mr direct send in Regime 3, 0 to disable
 */
void silicon_rdma_configure(
    void* group_handle,
    size_t regime1_max_bytes,
    size_t regime2_max_bytes,
    size_t chunk_bytes,
    int zero_copy);

/**
 * Direct C-callable all_sum for benchmarking / verification from Python ctypes.
 * dtype_code:
 *   0 = float32, 1 = bfloat16, 2 = float16, 3 = int32
 * Returns 0 on success, non-zero on error.
 */
int silicon_rdma_all_sum_raw(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    int dtype_code);

/**
 * Direct C-callable all_gather for benchmarking / verification from Python ctypes.
 * Writes rank 0's n_bytes to out_ptr[0..n_bytes) and rank 1's to out_ptr[n_bytes..2*n_bytes).
 * Returns 0 on success, non-zero on error.
 */
int silicon_rdma_all_gather_raw(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_bytes);

/**
 * End-to-end MLX array all_sum benchmark helper (runs inside MLX CPU stream
 * via mlx::core::distributed::all_sum + eval, measuring median latency in us).
 * dtype_code: 0 = float32, 1 = bfloat16, 2 = float16
 * Returns median latency in microseconds, or -1.0 on error.
 */
double silicon_rdma_bench_mlx_all_sum_us(
    void* group_handle,
    size_t n_elems,
    int dtype_code,
    int warmup_iters,
    int bench_iters);

/**
 * End-to-end MLX array all_sum correctness check against expected values.
 * Initializes local array on rank r with deterministic pattern (r == 0 ? a : b),
 * executes mlx::core::distributed::all_sum(*group), and checks max abs error
 * against reference sum.
 * Returns max absolute error (0.0 for bit-exact), or -1.0 on error.
 */
double silicon_rdma_verify_mlx_all_sum(
    void* group_handle,
    size_t n_elems,
    int dtype_code);

/**
 * End-to-end MLX array all_gather correctness check.
 * Returns 0 on bit-exact match, non-zero on mismatch or error.
 */
int silicon_rdma_verify_mlx_all_gather(
    void* group_handle,
    size_t n_elems,
    int dtype_code);

/** Barrier synchronization across ranks using the RDMA rails. */
void silicon_rdma_barrier(void* group_handle);

#ifdef __cplusplus
}
#endif
