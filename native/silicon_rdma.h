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

/* ==========================================================================
 * v3.1 Bulk BF16 Gradient All-Reduce (DDP) — pipelined 3-rail + async worker
 * ==========================================================================
 *
 * Dedicated bulk path for large (MiB-scale) BF16 gradient buckets:
 *   - Pre-registered per-rail staging rings (no per-call ibv_reg_mr, no heap
 *     allocation, no Python-side temporaries).
 *   - 3-rail rail-parallel chunked bidirectional exchange; the ARMv8.6/9
 *     NEON BF16 sum (+ fused scale, e.g. 1/world for gradient averaging) of
 *     chunk k runs while chunks k+1..k+SEND_SLOTS are on the wire.
 *   - Safe for in_ptr == out_ptr (a chunk is only reduced after it is staged
 *     for sending).
 *   - Result is bit-identical to bf16(float(a) + float(b)) * scale with RNE
 *     rounding, i.e. identical to the synchronous reference all_sum followed
 *     by a power-of-two scale.
 *
 * Async ABI: submit() enqueues a job on a dedicated P-core (QOS user
 * interactive) worker thread and returns immediately with a ticket (> 0).
 * Jobs execute strictly in FIFO order (both ranks must submit identical
 * sequences). in/out buffers must stay alive and untouched until wait().
 * While async jobs are in flight do not issue other collectives on the same
 * group (the raw C ABI collectives and barrier drain the queue automatically;
 * MLX-graph collectives do not).
 */

/** Synchronous pipelined bulk BF16 all-sum (+ fused scale). Returns 0 on success. */
int silicon_rdma_all_sum_bf16(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    float scale);

/** Enqueue async bulk BF16 all-sum. Returns ticket > 0, or < 0 on error. */
long long silicon_rdma_all_sum_bf16_submit(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    float scale);

/** Block until `ticket` has completed. Returns 0 on success, non-zero on error. */
int silicon_rdma_all_sum_bf16_wait(void* group_handle, long long ticket);

/** Non-blocking completion test: 1 = done, 0 = pending, < 0 = error. */
int silicon_rdma_all_sum_bf16_test(void* group_handle, long long ticket);

/** Block until every submitted async job has completed. Returns 0 on success. */
int silicon_rdma_async_drain(void* group_handle);

/**
 * Cumulative async-worker counters since group creation: wall seconds the
 * worker spent inside bulk all-reduces, payload bytes reduced, and job count.
 */
void silicon_rdma_async_stats(
    void* group_handle,
    double* busy_sec,
    unsigned long long* bytes,
    long long* jobs);

/**
 * Tune the bulk BF16 path: chunk_bytes per rail chunk (4 KiB..512 KiB,
 * default 512 KiB). Pass 0 to keep the current value.
 */
void silicon_rdma_configure_bulk(void* group_handle, size_t chunk_bytes);

/**
 * Local (no network) NEON BF16 reduction kernel used by the bulk path:
 * out[i] = bf16_rne((float(a[i]) + float(b[i])) * scale). For unit tests.
 */
void silicon_rdma_reduce_bf16_local(
    const void* a,
    const void* b,
    void* out,
    size_t n_elems,
    float scale);

/** Returns a bitmask of bulk/async features (1=bulk bf16, 2=async worker, 4=neon bf16 kernel, 8=n-node mesh, 16=one-sided rdma_write). */
int silicon_rdma_bulk_features(void);

/* ==========================================================================
 * v5.0 Phase 4.1: Generalized N-Node Mesh RDMA & One-Sided IBV_WR_RDMA_WRITE
 * ========================================================================== */

/**
 * Dynamically probe all local `rdma_*` Thunderbolt 5 RDMA ports via
 * dlopen("/usr/lib/librdma.dylib") + ibv_get_device_list + ibv_query_port +
 * ibv_query_gid with zero hardcoded port names.
 *
 * Writes null-terminated JSON into `out_json` (up to `max_len` bytes).
 * Returns the full JSON byte length (>= 0) on success (if >= max_len, output
 * was truncated; pass out_json=NULL, max_len=0 to query required size), or
 * < 0 on fatal error.
 */
int silicon_rdma_probe_local_ports(char* out_json, size_t max_len);

/**
 * Initialize a generalized N-node multi-peer QP mesh (2N, 3N, 4N, ... up to 16N)
 * returning an opaque heap-allocated `mlx::core::distributed::Group*` cast to
 * `void*` (100% compatible with silicon_rdma_rank/size/num_rails/free_group/
 * barrier/all_sum_raw and mlx::core::distributed::all_sum).
 *
 * `mesh_json` schema:
 *   {
 *     "coordinator": "host:port",
 *     "topology": "hierarchical_4n" | "tree" | "ring" | "full_mesh",
 *     "loopback": false,
 *     "peers": [{"rank": 1, "devices": ["rdma_enX", ...]}, ...],
 *     "tiers": [[0, 1], [2, 3]],
 *     "cross_tier_pairs": [[0, 2], [1, 3]]
 *   }
 * Returns NULL if initialization fails and strict == 0.
 */
void* silicon_rdma_init_mesh(
    int rank,
    int world_size,
    const char* mesh_json,
    int strict);

/**
 * Execute an N-node mesh all_sum (hierarchical 2-step on 4N tiered topologies,
 * automatic tree/ring fallback for arbitrary N, or 2N fast-path on legacy groups).
 * dtype_code: 0 = float32, 1 = bfloat16, 2 = float16, 3 = int32.
 * Returns 0 on success, non-zero on error.
 */
int silicon_rdma_mesh_all_sum_raw(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    int dtype_code);

/**
 * Register a pre-allocated UMA/GPU ring buffer (`addr[0..bytes)`) for one-sided
 * IBV_WR_RDMA_WRITE / RDMA_READ across all active peer protection domains on
 * `group_handle`. Returns 0 on success, < 0 on error.
 */
int silicon_rdma_register_ring_mr(
    void* group_handle,
    void* addr,
    size_t bytes);

/**
 * Return the remote key (`rkey`) of the registered ring buffer MR for `peer_rank`
 * (pass peer_rank = -1 to query the default peer on a 2-node group).
 * Returns 0 if unregistered or invalid.
 */
uint32_t silicon_rdma_get_mr_rkey(
    void* group_handle,
    int peer_rank);

/**
 * Post an asynchronous one-sided IBV_WR_RDMA_WRITE from `ring_base + local_off`
 * directly into `(remote_addr, remote_rkey)` on `peer_rank` (<8 us EP=4 MoE
 * token dispatch & remote PolarQuant KV slab transfer).
 * Returns a positive monotonic ticket (> 0) on success, or < 0 on error.
 */
long long silicon_rdma_put_async(
    void* group_handle,
    int peer_rank,
    size_t local_off,
    uint64_t remote_addr,
    uint32_t remote_rkey,
    size_t bytes);

/**
 * Wait until the one-sided RDMA write associated with `ticket` completes.
 * Returns 0 on success, < 0 on error.
 */
int silicon_rdma_put_wait(
    void* group_handle,
    long long ticket);

/**
 * Local (no network) N-node reduction helper for deterministic numerical parity
 * verification of hierarchical 4-node ((r0+r1)+(r2+r3)) and tree/ring reductions
 * using the exact NEON/native BF16/FP16/FP32/INT32 kernels used on the wire.
 *
 * `inputs`: array of `world_size` non-null pointers, each with `n_elems` items.
 * `dtype_code`: 0 = float32, 1 = bfloat16, 2 = float16, 3 = int32.
 * `hierarchical`: 1 = 2-step 4N / binary-tree reduce, 0 = sequential ring reduce.
 * Returns 0 on success, < 0 on error.
 */
int silicon_rdma_mesh_reduce_local(
    const void* const* inputs,
    void* output,
    int world_size,
    size_t n_elems,
    int dtype_code,
    int hierarchical);

#ifdef __cplusplus
}
#endif
