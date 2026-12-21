#include "silicon_rdma.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <stdlib.h>
#include <sys/sysctl.h>

#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/backend/cpu/encoder.h>
#include <mlx/distributed/distributed.h>
#include <mlx/distributed/distributed_impl.h>
#include <mlx/distributed/ops.h>
#include <mlx/mlx.h>

#include "jaccl/rdma.h"

namespace silicon_rdma {

static inline bool has_native_bf16() {
#if defined(__aarch64__) && defined(__APPLE__)
  static bool supported = []() {
    int val = 0;
    size_t sz = sizeof(val);
    return (sysctlbyname("hw.optional.arm.FEAT_BF16", &val, &sz, nullptr, 0) == 0) && (val != 0);
  }();
  return supported;
#else
  return false;
#endif
}

using mlx::core::array;
using mlx::core::Device;
using mlx::core::Dtype;
using mlx::core::Stream;
using mlx::core::StreamOrDevice;
using mlx::core::distributed::Group;
using mlx::core::distributed::detail::GroupImpl;

// ============================================================================
// Constants & WR ID encoding
// ============================================================================

static constexpr int MAX_RAILS = 4;
static constexpr int RECV_RING_SLOTS = 4;    // 4 * 512 KB = 2 MiB fits Apple RDMA RQ budget
static constexpr int RECV_RING_MASK = RECV_RING_SLOTS - 1;
static constexpr int SEND_SLOTS = 4;         // PIPELINE=4 per rail, fits MAX_SEND_WR=32
static constexpr int SEND_SLOTS_MASK = SEND_SLOTS - 1;
static constexpr size_t MAX_SLOT_BYTES = 512 * 1024; // 512 KiB per slot
static constexpr size_t PAGE_ALIGN = 16384;  // Apple Silicon 16 KB page
static constexpr int CQ_DEPTH = 128;

static constexpr uint64_t WR_RECV_BIT = (1ULL << 63);
static constexpr uint64_t WR_RDMA_WRITE_BIT = (1ULL << 62);
static constexpr int MAX_MESH_NODES = 16;

static inline uint64_t make_send_wr_id(int rail, uint32_t slot) {
  return (static_cast<uint64_t>(rail) << 32) | static_cast<uint64_t>(slot);
}

static inline uint64_t make_recv_wr_id(int rail, uint32_t slot) {
  return WR_RECV_BIT | (static_cast<uint64_t>(rail) << 32) |
      static_cast<uint64_t>(slot);
}

static inline uint64_t make_rdma_write_wr_id(uint64_t ticket) {
  return WR_RDMA_WRITE_BIT | (ticket & ((1ULL << 62) - 1));
}

static inline bool is_recv_wr(uint64_t wr_id) {
  return (wr_id & WR_RECV_BIT) != 0;
}

static inline bool is_rdma_write_wr(uint64_t wr_id) {
  return (wr_id & WR_RDMA_WRITE_BIT) != 0 && (wr_id & WR_RECV_BIT) == 0;
}

static inline uint64_t wr_rdma_ticket(uint64_t wr_id) {
  return wr_id & ((1ULL << 62) - 1);
}

static inline uint32_t wr_slot(uint64_t wr_id) {
  return static_cast<uint32_t>(wr_id & 0xffffffffULL);
}

// ============================================================================
// Reduction Kernels (ARMv8.6-a NEON + Native BF16/FP16/FP32)
// ============================================================================

enum class ReduceKind : int {
  Sum = 0,
  Max = 1,
  Min = 2,
};

#if defined(__aarch64__)

__attribute__((target("arch=armv8.6-a"))) static void
reduce_bf16_sum_oop(const void* a_v, const void* b_v, void* out_v, size_t n) {
  const __bf16* __restrict a = reinterpret_cast<const __bf16*>(a_v);
  const __bf16* __restrict b = reinterpret_cast<const __bf16*>(b_v);
  __bf16* __restrict out = reinterpret_cast<__bf16*>(out_v);
  for (size_t i = 0; i < n; ++i) {
    out[i] = a[i] + b[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) static void
reduce_bf16_sum_ip(const void* in_v, void* out_v, size_t n) {
  const __bf16* __restrict in = reinterpret_cast<const __bf16*>(in_v);
  __bf16* __restrict out = reinterpret_cast<__bf16*>(out_v);
  for (size_t i = 0; i < n; ++i) {
    out[i] = out[i] + in[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) static void
reduce_bf16_max_oop(const void* a_v, const void* b_v, void* out_v, size_t n) {
  const __bf16* __restrict a = reinterpret_cast<const __bf16*>(a_v);
  const __bf16* __restrict b = reinterpret_cast<const __bf16*>(b_v);
  __bf16* __restrict out = reinterpret_cast<__bf16*>(out_v);
  for (size_t i = 0; i < n; ++i) {
    out[i] = (a[i] > b[i]) ? a[i] : b[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) static void
reduce_bf16_max_ip(const void* in_v, void* out_v, size_t n) {
  const __bf16* __restrict in = reinterpret_cast<const __bf16*>(in_v);
  __bf16* __restrict out = reinterpret_cast<__bf16*>(out_v);
  for (size_t i = 0; i < n; ++i) {
    out[i] = (out[i] > in[i]) ? out[i] : in[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) static void
reduce_bf16_min_oop(const void* a_v, const void* b_v, void* out_v, size_t n) {
  const __bf16* __restrict a = reinterpret_cast<const __bf16*>(a_v);
  const __bf16* __restrict b = reinterpret_cast<const __bf16*>(b_v);
  __bf16* __restrict out = reinterpret_cast<__bf16*>(out_v);
  for (size_t i = 0; i < n; ++i) {
    out[i] = (a[i] < b[i]) ? a[i] : b[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) static void
reduce_bf16_min_ip(const void* in_v, void* out_v, size_t n) {
  const __bf16* __restrict in = reinterpret_cast<const __bf16*>(in_v);
  __bf16* __restrict out = reinterpret_cast<__bf16*>(out_v);
  for (size_t i = 0; i < n; ++i) {
    out[i] = (out[i] < in[i]) ? out[i] : in[i];
  }
}

static void reduce_fp32_sum_oop(
    const float* __restrict a,
    const float* __restrict b,
    float* __restrict out,
    size_t n) {
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    float32x4_t a0 = vld1q_f32(a + i);
    float32x4_t b0 = vld1q_f32(b + i);
    float32x4_t a1 = vld1q_f32(a + i + 4);
    float32x4_t b1 = vld1q_f32(b + i + 4);
    float32x4_t a2 = vld1q_f32(a + i + 8);
    float32x4_t b2 = vld1q_f32(b + i + 8);
    float32x4_t a3 = vld1q_f32(a + i + 12);
    float32x4_t b3 = vld1q_f32(b + i + 12);
    vst1q_f32(out + i, vaddq_f32(a0, b0));
    vst1q_f32(out + i + 4, vaddq_f32(a1, b1));
    vst1q_f32(out + i + 8, vaddq_f32(a2, b2));
    vst1q_f32(out + i + 12, vaddq_f32(a3, b3));
  }
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
  }
  for (; i < n; ++i) {
    out[i] = a[i] + b[i];
  }
}

static void reduce_fp32_sum_ip(
    const float* __restrict in,
    float* __restrict out,
    size_t n) {
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_f32(out + i, vaddq_f32(vld1q_f32(out + i), vld1q_f32(in + i)));
    vst1q_f32(out + i + 4, vaddq_f32(vld1q_f32(out + i + 4), vld1q_f32(in + i + 4)));
    vst1q_f32(out + i + 8, vaddq_f32(vld1q_f32(out + i + 8), vld1q_f32(in + i + 8)));
    vst1q_f32(out + i + 12, vaddq_f32(vld1q_f32(out + i + 12), vld1q_f32(in + i + 12)));
  }
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(out + i, vaddq_f32(vld1q_f32(out + i), vld1q_f32(in + i)));
  }
  for (; i < n; ++i) {
    out[i] += in[i];
  }
}

#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
static void reduce_fp16_sum_oop(
    const __fp16* __restrict a,
    const __fp16* __restrict b,
    __fp16* __restrict out,
    size_t n) {
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    vst1q_f16(out + i, vaddq_f16(vld1q_f16(a + i), vld1q_f16(b + i)));
    vst1q_f16(out + i + 8, vaddq_f16(vld1q_f16(a + i + 8), vld1q_f16(b + i + 8)));
    vst1q_f16(out + i + 16, vaddq_f16(vld1q_f16(a + i + 16), vld1q_f16(b + i + 16)));
    vst1q_f16(out + i + 24, vaddq_f16(vld1q_f16(a + i + 24), vld1q_f16(b + i + 24)));
  }
  for (; i + 8 <= n; i += 8) {
    vst1q_f16(out + i, vaddq_f16(vld1q_f16(a + i), vld1q_f16(b + i)));
  }
  for (; i < n; ++i) {
    out[i] = a[i] + b[i];
  }
}

static void reduce_fp16_sum_ip(
    const __fp16* __restrict in,
    __fp16* __restrict out,
    size_t n) {
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    vst1q_f16(out + i, vaddq_f16(vld1q_f16(out + i), vld1q_f16(in + i)));
    vst1q_f16(out + i + 8, vaddq_f16(vld1q_f16(out + i + 8), vld1q_f16(in + i + 8)));
    vst1q_f16(out + i + 16, vaddq_f16(vld1q_f16(out + i + 16), vld1q_f16(in + i + 16)));
    vst1q_f16(out + i + 24, vaddq_f16(vld1q_f16(out + i + 24), vld1q_f16(in + i + 24)));
  }
  for (; i + 8 <= n; i += 8) {
    vst1q_f16(out + i, vaddq_f16(vld1q_f16(out + i), vld1q_f16(in + i)));
  }
  for (; i < n; ++i) {
    out[i] += in[i];
  }
}
#endif

#endif // __aarch64__

template <typename T>
static void reduce_typed_oop(
    const T* __restrict a,
    const T* __restrict b,
    T* __restrict out,
    size_t n,
    ReduceKind kind) {
  if (kind == ReduceKind::Sum) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
  } else if (kind == ReduceKind::Max) {
    for (size_t i = 0; i < n; ++i) out[i] = (a[i] > b[i]) ? a[i] : b[i];
  } else {
    for (size_t i = 0; i < n; ++i) out[i] = (a[i] < b[i]) ? a[i] : b[i];
  }
}

template <typename T>
static void reduce_typed_ip(
    const T* __restrict in,
    T* __restrict out,
    size_t n,
    ReduceKind kind) {
  if (kind == ReduceKind::Sum) {
    for (size_t i = 0; i < n; ++i) out[i] = out[i] + in[i];
  } else if (kind == ReduceKind::Max) {
    for (size_t i = 0; i < n; ++i) out[i] = (out[i] > in[i]) ? out[i] : in[i];
  } else {
    for (size_t i = 0; i < n; ++i) out[i] = (out[i] < in[i]) ? out[i] : in[i];
  }
}

static void reduce_slice(
    const void* local_in,
    const void* remote_in,
    void* out,
    size_t n_elems,
    Dtype dtype,
    ReduceKind kind) {
  if (n_elems == 0) return;
  const bool in_place = (local_in == out);

  switch (dtype.val()) {
    case Dtype::Val::bfloat16: {
#if defined(__aarch64__)
      if (has_native_bf16()) {
        if (kind == ReduceKind::Sum) {
          if (in_place) reduce_bf16_sum_ip(remote_in, out, n_elems);
          else reduce_bf16_sum_oop(local_in, remote_in, out, n_elems);
        } else if (kind == ReduceKind::Max) {
          if (in_place) reduce_bf16_max_ip(remote_in, out, n_elems);
          else reduce_bf16_max_oop(local_in, remote_in, out, n_elems);
        } else {
          if (in_place) reduce_bf16_min_ip(remote_in, out, n_elems);
          else reduce_bf16_min_oop(local_in, remote_in, out, n_elems);
        }
        return;
      }
#endif
      auto a = reinterpret_cast<const mlx::core::bfloat16_t*>(local_in);
      auto b = reinterpret_cast<const mlx::core::bfloat16_t*>(remote_in);
      auto o = reinterpret_cast<mlx::core::bfloat16_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::float32: {
      auto a = reinterpret_cast<const float*>(local_in);
      auto b = reinterpret_cast<const float*>(remote_in);
      auto o = reinterpret_cast<float*>(out);
#if defined(__aarch64__)
      if (kind == ReduceKind::Sum) {
        if (in_place) reduce_fp32_sum_ip(b, o, n_elems);
        else reduce_fp32_sum_oop(a, b, o, n_elems);
        return;
      }
#endif
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::float16: {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
      auto a = reinterpret_cast<const __fp16*>(local_in);
      auto b = reinterpret_cast<const __fp16*>(remote_in);
      auto o = reinterpret_cast<__fp16*>(out);
      if (kind == ReduceKind::Sum) {
        if (in_place) reduce_fp16_sum_ip(b, o, n_elems);
        else reduce_fp16_sum_oop(a, b, o, n_elems);
        return;
      }
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
#else
      auto a = reinterpret_cast<const mlx::core::float16_t*>(local_in);
      auto b = reinterpret_cast<const mlx::core::float16_t*>(remote_in);
      auto o = reinterpret_cast<mlx::core::float16_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
#endif
    }
    case Dtype::Val::float64: {
      auto a = reinterpret_cast<const double*>(local_in);
      auto b = reinterpret_cast<const double*>(remote_in);
      auto o = reinterpret_cast<double*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::int8: {
      auto a = reinterpret_cast<const int8_t*>(local_in);
      auto b = reinterpret_cast<const int8_t*>(remote_in);
      auto o = reinterpret_cast<int8_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::int16: {
      auto a = reinterpret_cast<const int16_t*>(local_in);
      auto b = reinterpret_cast<const int16_t*>(remote_in);
      auto o = reinterpret_cast<int16_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::int32: {
      auto a = reinterpret_cast<const int32_t*>(local_in);
      auto b = reinterpret_cast<const int32_t*>(remote_in);
      auto o = reinterpret_cast<int32_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::int64: {
      auto a = reinterpret_cast<const int64_t*>(local_in);
      auto b = reinterpret_cast<const int64_t*>(remote_in);
      auto o = reinterpret_cast<int64_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::uint8: {
      auto a = reinterpret_cast<const uint8_t*>(local_in);
      auto b = reinterpret_cast<const uint8_t*>(remote_in);
      auto o = reinterpret_cast<uint8_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::uint16: {
      auto a = reinterpret_cast<const uint16_t*>(local_in);
      auto b = reinterpret_cast<const uint16_t*>(remote_in);
      auto o = reinterpret_cast<uint16_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::uint32: {
      auto a = reinterpret_cast<const uint32_t*>(local_in);
      auto b = reinterpret_cast<const uint32_t*>(remote_in);
      auto o = reinterpret_cast<uint32_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::uint64: {
      auto a = reinterpret_cast<const uint64_t*>(local_in);
      auto b = reinterpret_cast<const uint64_t*>(remote_in);
      auto o = reinterpret_cast<uint64_t*>(out);
      if (in_place) reduce_typed_ip(b, o, n_elems, kind);
      else reduce_typed_oop(a, b, o, n_elems, kind);
      return;
    }
    case Dtype::Val::bool_: {
      auto a = reinterpret_cast<const bool*>(local_in);
      auto b = reinterpret_cast<const bool*>(remote_in);
      auto o = reinterpret_cast<bool*>(out);
      if (kind == ReduceKind::Min) {
        if (in_place) {
          for (size_t i = 0; i < n_elems; ++i) o[i] = o[i] && b[i];
        } else {
          for (size_t i = 0; i < n_elems; ++i) o[i] = a[i] && b[i];
        }
      } else {
        if (in_place) {
          for (size_t i = 0; i < n_elems; ++i) o[i] = o[i] || b[i];
        } else {
          for (size_t i = 0; i < n_elems; ++i) o[i] = a[i] || b[i];
        }
      }
      return;
    }
    case Dtype::Val::complex64: {
      auto a = reinterpret_cast<const std::complex<float>*>(local_in);
      auto b = reinterpret_cast<const std::complex<float>*>(remote_in);
      auto o = reinterpret_cast<std::complex<float>*>(out);
      auto c_gt = [](const std::complex<float>& x, const std::complex<float>& y) {
        return x.real() > y.real() || (x.real() == y.real() && x.imag() > y.imag());
      };
      auto c_lt = [](const std::complex<float>& x, const std::complex<float>& y) {
        return x.real() < y.real() || (x.real() == y.real() && x.imag() < y.imag());
      };
      if (kind == ReduceKind::Sum) {
        if (in_place) {
          for (size_t i = 0; i < n_elems; ++i) o[i] = o[i] + b[i];
        } else {
          for (size_t i = 0; i < n_elems; ++i) o[i] = a[i] + b[i];
        }
      } else if (kind == ReduceKind::Max) {
        if (in_place) {
          for (size_t i = 0; i < n_elems; ++i) o[i] = c_gt(o[i], b[i]) ? o[i] : b[i];
        } else {
          for (size_t i = 0; i < n_elems; ++i) o[i] = c_gt(a[i], b[i]) ? a[i] : b[i];
        }
      } else {
        if (in_place) {
          for (size_t i = 0; i < n_elems; ++i) o[i] = c_lt(o[i], b[i]) ? o[i] : b[i];
        } else {
          for (size_t i = 0; i < n_elems; ++i) o[i] = c_lt(a[i], b[i]) ? a[i] : b[i];
        }
      }
      return;
    }
  }
}

// ============================================================================
// v3.1 Bulk BF16 Kernel: out = bf16_rne((float(a) + float(b)) * scale)
// ARMv8.6/9 NEON: SHLL widen (exact) -> FADD -> (FMUL) -> BFCVTN/BFCVTN2 (RNE)
// ============================================================================

#if defined(__aarch64__)
__attribute__((target("arch=armv8.6-a+bf16"))) static void
reduce_bf16_sum_scale_neon(
    const uint16_t* __restrict a,
    const uint16_t* __restrict b,
    uint16_t* out,
    size_t n,
    float scale) {
  const bool unit = (scale == 1.0f);
  const float32x4_t vs = vdupq_n_f32(scale);
  size_t i = 0;
#define SRDMA_BF16_LANE8(OFF)                                                     \
  {                                                                               \
    uint16x8_t va = vld1q_u16(a + i + (OFF));                                     \
    uint16x8_t vb = vld1q_u16(b + i + (OFF));                                     \
    float32x4_t al = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(va), 16));    \
    float32x4_t ah = vreinterpretq_f32_u32(vshll_high_n_u16(va, 16));             \
    float32x4_t bl = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vb), 16));    \
    float32x4_t bh = vreinterpretq_f32_u32(vshll_high_n_u16(vb, 16));             \
    float32x4_t sl = vaddq_f32(al, bl);                                           \
    float32x4_t sh = vaddq_f32(ah, bh);                                           \
    if (!unit) {                                                                  \
      sl = vmulq_f32(sl, vs);                                                     \
      sh = vmulq_f32(sh, vs);                                                     \
    }                                                                             \
    bfloat16x8_t r = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(sl), sh);             \
    vst1q_u16(out + i + (OFF), vreinterpretq_u16_bf16(r));                        \
  }
  for (; i + 32 <= n; i += 32) {
    SRDMA_BF16_LANE8(0)
    SRDMA_BF16_LANE8(8)
    SRDMA_BF16_LANE8(16)
    SRDMA_BF16_LANE8(24)
  }
  for (; i + 8 <= n; i += 8) {
    SRDMA_BF16_LANE8(0)
  }
#undef SRDMA_BF16_LANE8
  for (; i < n; ++i) {
    uint32_t ua = static_cast<uint32_t>(a[i]) << 16;
    uint32_t ub = static_cast<uint32_t>(b[i]) << 16;
    float fa, fb;
    std::memcpy(&fa, &ua, 4);
    std::memcpy(&fb, &ub, 4);
    float s = fa + fb;
    if (!unit) s = s * scale;
    bfloat16_t r = vcvth_bf16_f32(s);
    std::memcpy(out + i, &r, 2);
  }
}
#endif

static inline uint16_t bf16_rne_scalar(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
  }
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

static void reduce_bf16_sum_scale_portable(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* out,
    size_t n,
    float scale) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t ua = static_cast<uint32_t>(a[i]) << 16;
    uint32_t ub = static_cast<uint32_t>(b[i]) << 16;
    float fa, fb;
    std::memcpy(&fa, &ua, 4);
    std::memcpy(&fb, &ub, 4);
    float s = fa + fb;
    if (scale != 1.0f) s = s * scale;
    out[i] = bf16_rne_scalar(s);
  }
}

static inline void reduce_bf16_sum_scale(
    const void* a,
    const void* b,
    void* out,
    size_t n,
    float scale) {
#if defined(__aarch64__)
  if (has_native_bf16()) {
    reduce_bf16_sum_scale_neon(
        static_cast<const uint16_t*>(a),
        static_cast<const uint16_t*>(b),
        static_cast<uint16_t*>(out),
        n,
        scale);
    return;
  }
#endif
  reduce_bf16_sum_scale_portable(
      static_cast<const uint16_t*>(a),
      static_cast<const uint16_t*>(b),
      static_cast<uint16_t*>(out),
      n,
      scale);
}

// ============================================================================
// Device & Environment Parsing Helpers
// ============================================================================

static std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t b = tok.find_first_not_of(" \t\r\n\"");
    if (b == std::string::npos) continue;
    size_t e = tok.find_last_not_of(" \t\r\n\"");
    std::string clean = tok.substr(b, e - b + 1);
    if (!clean.empty()) out.push_back(clean);
  }
  return out;
}

static std::vector<std::string> parse_devices_from_json_file(
    const std::string& path,
    int rank) {
  std::ifstream f(path);
  if (!f.is_open()) return {};
  std::stringstream buf;
  buf << f.rdbuf();
  std::string content = buf.str();

  // Locate the rank-th element inside the outer JSON array `[ [ ... ], [ ... ] ]`.
  int depth = 0;
  int top_idx = -1;
  size_t slice_start = std::string::npos;
  size_t slice_end = std::string::npos;
  bool in_str = false;
  for (size_t i = 0; i < content.size(); ++i) {
    char c = content[i];
    if (c == '"' && (i == 0 || content[i - 1] != '\\')) {
      in_str = !in_str;
      continue;
    }
    if (in_str) continue;
    if (c == '[') {
      depth++;
      if (depth == 2) {
        top_idx++;
        if (top_idx == rank) slice_start = i;
      }
    } else if (c == ']') {
      if (depth == 2 && top_idx == rank) {
        slice_end = i;
        break;
      }
      depth--;
    }
  }

  std::string sub = (slice_start != std::string::npos && slice_end != std::string::npos)
      ? content.substr(slice_start, slice_end - slice_start + 1)
      : content;

  // Extract all quoted tokens starting with "rdma_"
  std::vector<std::string> devs;
  size_t pos = 0;
  while (pos < sub.size()) {
    size_t q1 = sub.find('"', pos);
    if (q1 == std::string::npos) break;
    size_t q2 = sub.find('"', q1 + 1);
    if (q2 == std::string::npos) break;
    std::string tok = sub.substr(q1 + 1, q2 - q1 - 1);
    if (tok.rfind("rdma_", 0) == 0) {
      if (std::find(devs.begin(), devs.end(), tok) == devs.end()) {
        devs.push_back(tok);
      }
    }
    pos = q2 + 1;
  }
  return devs;
}

static std::vector<std::string> discover_active_ibv_devices() {
  std::vector<std::string> active;
  void* lib = dlopen("/usr/lib/librdma.dylib", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) lib = RTLD_DEFAULT;
  using fn_get_list = ibv_device** (*)(int*);
  using fn_free_list = void (*)(ibv_device**);
  using fn_get_name = const char* (*)(ibv_device*);
  using fn_open = ibv_context* (*)(ibv_device*);
  using fn_close = int (*)(ibv_context*);
  using fn_query = int (*)(ibv_context*, uint8_t, ibv_port_attr*);
  auto p_get_list = reinterpret_cast<fn_get_list>(dlsym(lib, "ibv_get_device_list"));
  auto p_free_list = reinterpret_cast<fn_free_list>(dlsym(lib, "ibv_free_device_list"));
  auto p_get_name = reinterpret_cast<fn_get_name>(dlsym(lib, "ibv_get_device_name"));
  auto p_open = reinterpret_cast<fn_open>(dlsym(lib, "ibv_open_device"));
  auto p_close = reinterpret_cast<fn_close>(dlsym(lib, "ibv_close_device"));
  auto p_query = reinterpret_cast<fn_query>(dlsym(lib, "ibv_query_port"));
  if (!p_get_list || !p_free_list || !p_get_name || !p_open || !p_close || !p_query) {
    if (lib != RTLD_DEFAULT) dlclose(lib);
    return active;
  }
  int num_devices = 0;
  ibv_device** dev_list = p_get_list(&num_devices);
  if (!dev_list || num_devices <= 0) {
    if (dev_list) p_free_list(dev_list);
    if (lib != RTLD_DEFAULT) dlclose(lib);
    return active;
  }
  for (int i = 0; i < num_devices; ++i) {
    const char* name = p_get_name(dev_list[i]);
    if (!name || std::strncmp(name, "rdma_", 5) != 0) continue;
    ibv_context* ctx = p_open(dev_list[i]);
    if (!ctx) continue;
    ibv_port_attr pattr{};
    if (p_query(ctx, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE) {
      active.emplace_back(name);
    }
    p_close(ctx);
  }
  p_free_list(dev_list);
  if (lib != RTLD_DEFAULT) dlclose(lib);
  std::sort(active.begin(), active.end());
  return active;
}

static std::vector<std::string> resolve_devices(
    int rank,
    const char* explicit_csv) {
  if (explicit_csv != nullptr && explicit_csv[0] != '\0') {
    auto d = split_csv(explicit_csv);
    if (!d.empty()) return d;
  }
  if (const char* env = std::getenv("SILICON_RDMA_DEVICES");
      env != nullptr && env[0] != '\0') {
    auto d = split_csv(env);
    if (!d.empty()) return d;
  }
  const char* ibv_env = std::getenv("MLX_IBV_DEVICES");
  if (!ibv_env || ibv_env[0] == '\0') {
    ibv_env = std::getenv("JACCL_IBV_DEVICES");
  }
  if (ibv_env && ibv_env[0] != '\0') {
    std::ifstream probe(ibv_env);
    if (probe.good()) {
      probe.close();
      auto d = parse_devices_from_json_file(ibv_env, rank);
      if (!d.empty()) return d;
    } else {
      auto d = split_csv(ibv_env);
      if (!d.empty()) return d;
    }
  }
  auto discovered = discover_active_ibv_devices();
  if (!discovered.empty()) return discovered;
  return {"rdma_en9", "rdma_en3", "rdma_en4"};
}

// ============================================================================
// Per-Rail RDMA State with Pre-Posted Persistent Receive Ring
// ============================================================================

struct Rail {
  int id{0};
  std::string device_name;
  jaccl::Connection* conn{nullptr}; // points into Silicon3RailGroupImpl::conns_

  // Contiguous page-aligned DMA rings
  char* recv_base{nullptr};
  ibv_mr* recv_mr{nullptr};
  uint32_t recv_lkey{0};

  char* send_base{nullptr};
  ibv_mr* send_mr{nullptr};
  uint32_t send_lkey{0};

  // Persistent receive ring state
  uint32_t recv_post_idx{0};
  uint32_t recv_unreplenished{0};
  uint32_t send_cursor{0};
  int pending_sends{0};

  // Pre-initialized recv WRs/SGEs for zero-overhead batched replenishment
  ibv_recv_wr recv_wrs[RECV_RING_SLOTS];
  ibv_sge recv_sges[RECV_RING_SLOTS];

  void init_rings() {
    size_t recv_total = static_cast<size_t>(RECV_RING_SLOTS) * MAX_SLOT_BYTES;
    size_t send_total = static_cast<size_t>(SEND_SLOTS) * MAX_SLOT_BYTES;

    if (posix_memalign(reinterpret_cast<void**>(&recv_base), PAGE_ALIGN, recv_total) != 0) {
      throw std::runtime_error("[silicon_rdma] posix_memalign recv_base failed");
    }
    if (posix_memalign(reinterpret_cast<void**>(&send_base), PAGE_ALIGN, send_total) != 0) {
      free(recv_base);
      recv_base = nullptr;
      throw std::runtime_error("[silicon_rdma] posix_memalign send_base failed");
    }
    std::memset(recv_base, 0, recv_total);
    std::memset(send_base, 0, send_total);

    recv_mr = jaccl::ibv().reg_mr(
        conn->protection_domain, recv_base, recv_total, IBV_ACCESS_LOCAL_WRITE);
    if (!recv_mr) {
      throw std::runtime_error("[silicon_rdma] reg_mr recv_base failed on " + device_name);
    }
    recv_lkey = recv_mr->lkey;

    send_mr = jaccl::ibv().reg_mr(
        conn->protection_domain, send_base, send_total, IBV_ACCESS_LOCAL_WRITE);
    if (!send_mr) {
      throw std::runtime_error("[silicon_rdma] reg_mr send_base failed on " + device_name);
    }
    send_lkey = send_mr->lkey;

    for (int s = 0; s < RECV_RING_SLOTS; ++s) {
      recv_sges[s].addr = reinterpret_cast<uintptr_t>(recv_base + s * MAX_SLOT_BYTES);
      recv_sges[s].length = static_cast<uint32_t>(MAX_SLOT_BYTES);
      recv_sges[s].lkey = recv_lkey;

      recv_wrs[s].wr_id = make_recv_wr_id(id, static_cast<uint32_t>(s));
      recv_wrs[s].sg_list = &recv_sges[s];
      recv_wrs[s].num_sge = 1;
      recv_wrs[s].next = nullptr;
    }

    // Do not pre-post dummy 512KB recvs: Apple librdma requires exact recv/send length match.
    recv_post_idx = 0;
    recv_unreplenished = 0;
  }

  void cleanup() {
    if (recv_mr) {
      jaccl::ibv().dereg_mr(recv_mr);
      recv_mr = nullptr;
    }
    if (send_mr) {
      jaccl::ibv().dereg_mr(send_mr);
      send_mr = nullptr;
    }
    if (recv_base) {
      free(recv_base);
      recv_base = nullptr;
    }
    if (send_base) {
      free(send_base);
      send_base = nullptr;
    }
  }

  inline char* recv_ptr(uint32_t slot) const {
    return recv_base + static_cast<size_t>(slot & RECV_RING_MASK) * MAX_SLOT_BYTES;
  }

  inline char* send_ptr(uint32_t slot) const {
    return send_base + static_cast<size_t>(slot & SEND_SLOTS_MASK) * MAX_SLOT_BYTES;
  }

  inline void post_recv_slot(uint32_t slot, uint32_t length) {
    uint32_t s = slot & RECV_RING_MASK;
    recv_sges[s].length = length;
    recv_wrs[s].wr_id = make_recv_wr_id(id, s);
    recv_wrs[s].next = nullptr;
    ibv_recv_wr* bad_wr = nullptr;
    int status = ibv_post_recv(conn->queue_pair, &recv_wrs[s], &bad_wr);
    if (status != 0) {
      throw std::runtime_error(
          "[silicon_rdma] ibv_post_recv failed on " + device_name +
          " status=" + std::to_string(status) +
          " slot=" + std::to_string(s) +
          " len=" + std::to_string(length));
    }
  }

  inline void post_send_addr(
      const void* addr,
      uint32_t length,
      uint32_t lkey,
      uint32_t slot_tag) {
    ibv_sge sge;
    sge.addr = reinterpret_cast<uintptr_t>(addr);
    sge.length = length;
    sge.lkey = lkey;

    ibv_send_wr wr;
    wr.wr_id = make_send_wr_id(id, slot_tag);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.next = nullptr;

    ibv_send_wr* bad_wr = nullptr;
    int status = ibv_post_send(conn->queue_pair, &wr, &bad_wr);
    if (status != 0) {
      throw std::runtime_error(
          "[silicon_rdma] ibv_post_send failed on " + device_name +
          " status=" + std::to_string(status));
    }
  }

  inline void post_send_slot(uint32_t slot, uint32_t length) {
    post_send_addr(send_ptr(slot), length, send_lkey, slot & SEND_SLOTS_MASK);
  }

  inline void post_rdma_write(
      const void* local_addr,
      uint32_t length,
      uint32_t lkey,
      uint64_t remote_addr,
      uint32_t remote_rkey,
      uint64_t ticket) {
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(local_addr);
    sge.length = length;
    sge.lkey = lkey;

    ibv_send_wr wr{};
    wr.wr_id = make_rdma_write_wr_id(ticket);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = remote_addr;
    wr.wr.rdma.rkey = remote_rkey;
    wr.next = nullptr;

    ibv_send_wr* bad_wr = nullptr;
    int status = ibv_post_send(conn->queue_pair, &wr, &bad_wr);
    if (status != 0) {
      throw std::runtime_error(
          "[silicon_rdma] ibv_post_send(RDMA_WRITE) failed on " + device_name +
          " status=" + std::to_string(status));
    }
  }

  // Completed one-sided RDMA_WRITE tickets observed while polling the shared CQ.
  std::vector<uint64_t> completed_rdma_writes;

  inline int poll_cq(ibv_wc* wcs, int max_wcs) const {
    int n = ibv_poll_cq(conn->completion_queue, max_wcs, wcs);
    if (n < 0) {
      throw std::runtime_error(
          "[silicon_rdma] ibv_poll_cq failed on " + device_name +
          " rc=" + std::to_string(n));
    }
    for (int i = 0; i < n; ++i) {
      if (wcs[i].status != IBV_WC_SUCCESS) {
        std::ostringstream oss;
        oss << "[silicon_rdma] WC error on " << device_name
            << " status=" << static_cast<int>(wcs[i].status)
            << " qp=" << wcs[i].qp_num
            << " wr_id=0x" << std::hex << wcs[i].wr_id << std::dec
            << " opcode=" << static_cast<int>(wcs[i].opcode);
        throw std::runtime_error(oss.str());
      }
    }
    return n;
  }

  // Drain deferred send CQEs when NO recv is posted on this rail.
  inline void drain_sends(int max_allowed) {
    ibv_wc wcs[16];
    while (pending_sends > max_allowed) {
      int n = poll_cq(wcs, 16);
      for (int i = 0; i < n; ++i) {
        if (is_rdma_write_wr(wcs[i].wr_id)) {
          completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
        } else if (!is_recv_wr(wcs[i].wr_id)) {
          pending_sends--;
        }
      }
    }
  }

  inline void wait_rdma_write(uint64_t ticket) {
    // Check if already observed during an earlier poll.
    for (auto it = completed_rdma_writes.begin(); it != completed_rdma_writes.end(); ++it) {
      if (*it == ticket) {
        completed_rdma_writes.erase(it);
        return;
      }
    }
    ibv_wc wcs[16];
    for (;;) {
      int n = poll_cq(wcs, 16);
      for (int i = 0; i < n; ++i) {
        if (is_rdma_write_wr(wcs[i].wr_id)) {
          uint64_t done_t = wr_rdma_ticket(wcs[i].wr_id);
          if (done_t == ticket) {
            return;
          }
          completed_rdma_writes.push_back(done_t);
        } else if (!is_recv_wr(wcs[i].wr_id)) {
          if (pending_sends > 0) pending_sends--;
        }
      }
    }
  }
};

static inline void try_enable_qp_remote_access(ibv_qp* qp) {
  if (!qp || !jaccl::ibv().modify_qp) return;
  ibv_qp_attr attr{};
  attr.qp_access_flags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  if (jaccl::ibv().modify_qp(qp, &attr, IBV_QP_ACCESS_FLAGS) != 0) {
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    (void)jaccl::ibv().modify_qp(qp, &attr, IBV_QP_ACCESS_FLAGS);
  }
}

static inline ibv_mr* register_ring_mr_on_pd(ibv_pd* pd, void* addr, size_t bytes) {
  if (!pd || !addr || bytes == 0) return nullptr;
  ibv_mr* mr = jaccl::ibv().reg_mr(
      pd,
      addr,
      bytes,
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
  if (!mr) {
    mr = jaccl::ibv().reg_mr(
        pd, addr, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  }
  if (!mr) {
    mr = jaccl::ibv().reg_mr(pd, addr, bytes, IBV_ACCESS_LOCAL_WRITE);
  }
  return mr;
}

// ============================================================================
// Common Base Interface for 2-Node (Silicon3RailGroupImpl) & N-Node Mesh
// ============================================================================

class SiliconRDMABaseGroup : public GroupImpl {
 public:
  ~SiliconRDMABaseGroup() override = default;

  virtual int num_rails() const = 0;
  virtual void configure(
      size_t regime1_max_bytes,
      size_t regime2_max_bytes,
      size_t chunk_bytes,
      int zero_copy) = 0;
  virtual void all_reduce_sync(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      Dtype dtype,
      ReduceKind kind,
      void* in_buf_raw = nullptr,
      size_t in_buf_size = 0) = 0;
  virtual void all_gather_sync(const void* in_ptr, void* out_ptr, size_t n_bytes) = 0;
  virtual void barrier_sync() = 0;

  virtual int register_ring_mr(void* addr, size_t bytes) = 0;
  virtual uint32_t get_mr_rkey(int peer_rank) const = 0;
  virtual int64_t put_async(
      int peer_rank,
      size_t local_off,
      uint64_t remote_addr,
      uint32_t remote_rkey,
      size_t bytes) = 0;
  virtual int put_wait(int64_t ticket) = 0;
};

// ============================================================================
// Zero-Copy UMA Memory Region Cache (Optional Regime 3 Accelerator)
// ============================================================================

struct MRCacheKey {
  void* ptr;
  size_t size;
  bool operator==(const MRCacheKey& o) const {
    return ptr == o.ptr && size == o.size;
  }
};

struct MRCacheKeyHash {
  size_t operator()(const MRCacheKey& k) const {
    size_t h1 = std::hash<void*>{}(k.ptr);
    size_t h2 = std::hash<size_t>{}(k.size);
    return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

// ============================================================================
// Silicon3RailGroupImpl : public mlx::core::distributed::detail::GroupImpl
// ============================================================================

class Silicon3RailGroupImpl : public SiliconRDMABaseGroup {
 public:
  Silicon3RailGroupImpl(
      int rank,
      const std::string& coordinator,
      const std::vector<std::string>& device_names)
      : rank_(rank),
        size_(2),
        peer_(1 - rank),
        num_rails_(static_cast<int>(device_names.size())),
        device_names_(device_names) {
    if (rank_ != 0 && rank_ != 1) {
      throw std::runtime_error("[silicon_rdma] Only 2-node cluster (rank 0/1) supported");
    }
    if (num_rails_ < 1 || num_rails_ > MAX_RAILS) {
      throw std::runtime_error("[silicon_rdma] Invalid rail count: " + std::to_string(num_rails_));
    }

    // Read optional env tuning knobs
    if (const char* v = std::getenv("SILICON_RDMA_R1_MAX")) {
      regime1_max_bytes_ = std::strtoull(v, nullptr, 10);
    }
    if (const char* v = std::getenv("SILICON_RDMA_R2_MAX")) {
      regime2_max_bytes_ = std::strtoull(v, nullptr, 10);
    }
    if (const char* v = std::getenv("SILICON_RDMA_CHUNK")) {
      chunk_bytes_ = std::min<size_t>(std::strtoull(v, nullptr, 10), MAX_SLOT_BYTES);
    }
    if (const char* v = std::getenv("SILICON_RDMA_ZEROCOPY")) {
      zero_copy_enabled_ = (std::atoi(v) != 0);
    }
    if (const char* v = std::getenv("SILICON_RDMA_LAZY_SEND")) {
      lazy_send_ = (std::atoi(v) != 0);
    }
    if (const char* v = std::getenv("SILICON_RDMA_BULK_CHUNK")) {
      bulk_chunk_bytes_ = std::clamp<size_t>(std::strtoull(v, nullptr, 10), 4096, MAX_SLOT_BYTES);
    }

    // 1. Open RDMA devices & initialize QPs
    conns_ = jaccl::create_connections(device_names_);
    for (int r = 0; r < num_rails_; ++r) {
      conns_[r].allocate_protection_domain();
      conns_[r].create_completion_queue(CQ_DEPTH);
      conns_[r].create_queue_pair();
      conns_[r].queue_pair_init();
      try_enable_qp_remote_access(conns_[r].queue_pair);
    }

    // 2. TCP SideChannel to exchange RDMA QP Destinations
    auto tcp_ag = std::make_shared<jaccl::TCPAllGather>(rank_, size_, coordinator.c_str());
    jaccl::SideChannel sc(
        rank_,
        size_,
        [tcp_ag](const char* src, char* dst, size_t n) { (*tcp_ag)(src, dst, n); });

    std::vector<jaccl::Destination> local_dests(num_rails_);
    for (int r = 0; r < num_rails_; ++r) {
      local_dests[r] = conns_[r].info();
    }
    auto all_dests = sc.all_gather(local_dests);

    // 3. Transition QPs to RTR -> RTS
    for (int r = 0; r < num_rails_; ++r) {
      conns_[r].queue_pair_rtr(all_dests[peer_][r]);
      conns_[r].queue_pair_rts();
    }

    // 4. Initialize per-rail DMA rings & pre-post 16 recv WRs per QP
    for (int r = 0; r < num_rails_; ++r) {
      rails_[r].id = r;
      rails_[r].device_name = device_names_[r];
      rails_[r].conn = &conns_[r];
      rails_[r].init_rings();
    }

    // 5. Barrier AFTER pre-posting recv rings so both peers are armed!
    sc.barrier();
  }

  ~Silicon3RailGroupImpl() override {
    stop_async_worker();
    drain_all_pending_sends();
    cleanup_ring_mr();
    clear_mr_cache();
    for (int r = 0; r < num_rails_; ++r) {
      rails_[r].cleanup();
    }
  }

  inline void drain_all_pending_sends() {
    for (int r = 0; r < num_rails_; ++r) {
      if (rails_[r].pending_sends > 0) {
        rails_[r].drain_sends(0);
      }
    }
  }

  // GroupImpl interface
  Stream communication_stream(StreamOrDevice s = {}) override {
    if (std::holds_alternative<std::monostate>(s)) {
      return mlx::core::default_stream(Device::cpu);
    }
    auto st = mlx::core::to_stream(s, Device::cpu);
    if (st.device == Device::cpu) {
      return st;
    }
    return mlx::core::default_stream(Device::cpu);
  }

  int rank() override {
    return rank_;
  }

  int size() override {
    return size_;
  }

  int num_rails() const override {
    return num_rails_;
  }

  std::shared_ptr<GroupImpl> split(int /*color*/, int /*key*/) override {
    throw std::runtime_error("[silicon_rdma] split() not supported for 2-node 3-rail group");
  }

  void configure(
      size_t regime1_max_bytes,
      size_t regime2_max_bytes,
      size_t chunk_bytes,
      int zero_copy) override {
    regime1_max_bytes_ = regime1_max_bytes;
    regime2_max_bytes_ = std::max(regime2_max_bytes, regime1_max_bytes);
    chunk_bytes_ = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    zero_copy_enabled_ = (zero_copy != 0);
  }

  int register_ring_mr(void* addr, size_t bytes) override {
    if (!addr || bytes == 0) return -1;
    std::lock_guard<std::mutex> lk(ring_mu_);
    cleanup_ring_mr_locked();
    for (int r = 0; r < num_rails_; ++r) {
      ring_mrs_[r] = register_ring_mr_on_pd(conns_[r].protection_domain, addr, bytes);
      if (!ring_mrs_[r]) {
        cleanup_ring_mr_locked();
        return -2;
      }
    }
    ring_base_ = static_cast<char*>(addr);
    ring_bytes_ = bytes;
    return 0;
  }

  uint32_t get_mr_rkey(int peer_rank) const override {
    std::lock_guard<std::mutex> lk(ring_mu_);
    if (peer_rank >= 0 && peer_rank != peer_) return 0;
    return ring_mrs_[0] ? ring_mrs_[0]->rkey : 0;
  }

  int64_t put_async(
      int peer_rank,
      size_t local_off,
      uint64_t remote_addr,
      uint32_t remote_rkey,
      size_t bytes) override {
    if (peer_rank >= 0 && peer_rank != peer_) return -1;
    if (bytes == 0 || remote_addr == 0 || remote_rkey == 0) return -2;
    std::lock_guard<std::mutex> lk(ring_mu_);
    if (!ring_base_ || !ring_mrs_[0] || local_off + bytes > ring_bytes_) return -3;
    int rail_idx = static_cast<int>(put_rr_++ % static_cast<uint64_t>(num_rails_));
    if (!ring_mrs_[rail_idx]) rail_idx = 0;
    int64_t ticket = next_put_ticket_++;
    rails_[rail_idx].post_rdma_write(
        ring_base_ + local_off,
        static_cast<uint32_t>(bytes),
        ring_mrs_[rail_idx]->lkey,
        remote_addr,
        remote_rkey,
        static_cast<uint64_t>(ticket));
    put_ticket_rail_[ticket] = rail_idx;
    return ticket;
  }

  int put_wait(int64_t ticket) override {
    if (ticket <= 0) return -1;
    int rail_idx = -1;
    {
      std::lock_guard<std::mutex> lk(ring_mu_);
      auto it = put_ticket_rail_.find(ticket);
      if (it == put_ticket_rail_.end()) return -2;
      rail_idx = it->second;
      put_ticket_rail_.erase(it);
    }
    rails_[rail_idx].wait_rdma_write(static_cast<uint64_t>(ticket));
    return 0;
  }

  // ==========================================================================
  // MLX Collectives (dispatched onto MLX CPU CommandEncoder)
  // ==========================================================================

  void all_sum(const array& input, array& output, Stream stream) override {
    dispatch_all_reduce(input, output, stream, ReduceKind::Sum);
  }

  void all_max(const array& input, array& output, Stream stream) override {
    dispatch_all_reduce(input, output, stream, ReduceKind::Max);
  }

  void all_min(const array& input, array& output, Stream stream) override {
    dispatch_all_reduce(input, output, stream, ReduceKind::Min);
  }

  void all_gather(const array& input, array& output, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.set_output_array(output);
    encoder.dispatch([this,
                      in_ptr = input.data<void>(),
                      out_ptr = output.data<void>(),
                      n_bytes = input.nbytes()]() {
      this->all_gather_sync(in_ptr, out_ptr, n_bytes);
    });
  }

  void sum_scatter(const array& input, array& output, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.set_output_array(output);
    encoder.dispatch([this,
                      in_ptr = input.data<void>(),
                      out_ptr = output.data<void>(),
                      half_elems = output.size(),
                      dtype = input.dtype()]() {
      this->sum_scatter_sync(in_ptr, out_ptr, half_elems, dtype);
    });
  }

  void send(const array& input, int dst, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.dispatch([this,
                      in_ptr = input.data<void>(),
                      n_bytes = input.nbytes(),
                      dst]() {
      if (dst == rank_) return;
      this->send_sync(in_ptr, n_bytes);
    });
  }

  void recv(array& out, int src, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_output_array(out);
    encoder.dispatch([this,
                      out_ptr = out.data<void>(),
                      n_bytes = out.nbytes(),
                      src]() {
      if (src == rank_) return;
      this->recv_sync(out_ptr, n_bytes);
    });
  }

  // ==========================================================================
  // Synchronous Core Collectives (Callable from MLX Stream or Raw C ABI)
  // ==========================================================================

  void all_reduce_sync(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      Dtype dtype,
      ReduceKind kind,
      void* in_buf_raw = nullptr,
      size_t in_buf_size = 0) override {
    if (n_elems == 0) return;
    const size_t elem_size = dtype.size();
    const size_t n_bytes = n_elems * elem_size;

    if (n_bytes <= regime1_max_bytes_ || num_rails_ == 1) {
      if (n_bytes <= MAX_SLOT_BYTES) {
        all_reduce_regime1(in_ptr, out_ptr, n_elems, elem_size, dtype, kind);
      } else {
        all_reduce_regime3(
            in_ptr, out_ptr, n_elems, elem_size, dtype, kind, in_buf_raw, in_buf_size);
      }
    } else if (n_bytes <= regime2_max_bytes_ &&
               n_bytes <= static_cast<size_t>(num_rails_) * MAX_SLOT_BYTES) {
      all_reduce_regime2(in_ptr, out_ptr, n_elems, elem_size, dtype, kind);
    } else {
      all_reduce_regime3(
          in_ptr, out_ptr, n_elems, elem_size, dtype, kind, in_buf_raw, in_buf_size);
    }
  }

  void all_gather_sync(const void* in_ptr, void* out_ptr, size_t n_bytes) override {
    if (n_bytes == 0) return;
    const char* src = static_cast<const char*>(in_ptr);
    char* dst_self = static_cast<char*>(out_ptr) + static_cast<size_t>(rank_) * n_bytes;
    char* dst_peer = static_cast<char*>(out_ptr) + static_cast<size_t>(peer_) * n_bytes;

    if (dst_self != src) {
      std::memcpy(dst_self, src, n_bytes);
    }

    if (n_bytes <= regime1_max_bytes_ || num_rails_ == 1) {
      if (n_bytes <= MAX_SLOT_BYTES) {
        exchange_regime1(src, dst_peer, n_bytes);
      } else {
        exchange_regime3(src, dst_peer, n_bytes);
      }
    } else if (n_bytes <= regime2_max_bytes_ &&
               n_bytes <= static_cast<size_t>(num_rails_) * MAX_SLOT_BYTES) {
      exchange_regime2(src, dst_peer, n_bytes);
    } else {
      exchange_regime3(src, dst_peer, n_bytes);
    }
  }

  void sum_scatter_sync(
      const void* in_ptr,
      void* out_ptr,
      size_t half_elems,
      Dtype dtype) {
    if (half_elems == 0) return;
    const size_t elem_size = dtype.size();
    const size_t half_bytes = half_elems * elem_size;
    const char* base = static_cast<const char*>(in_ptr);
    const char* send_slice = base + static_cast<size_t>(peer_) * half_bytes;
    const char* local_slice = base + static_cast<size_t>(rank_) * half_bytes;

    // Exchange send_slice into out_ptr (or reduce directly using Regime 1/2/3).
    // For simplicity and full 3-rail speed, run full-duplex exchange + reduce:
    if (half_bytes <= regime1_max_bytes_ || num_rails_ == 1) {
      if (half_bytes <= MAX_SLOT_BYTES) {
        Rail& rail = rails_[0];
        uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
        rail.post_recv_slot(rslot, static_cast<uint32_t>(half_bytes));
        uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
        std::memcpy(rail.send_ptr(sslot), send_slice, half_bytes);
        rail.post_send_slot(sslot, static_cast<uint32_t>(half_bytes));

        bool send_done = false;
        bool recv_done = false;
        uint32_t recv_slot = 0;
        ibv_wc wcs[8];
        while (!recv_done) {
          int n = rail.poll_cq(wcs, 8);
          for (int i = 0; i < n; ++i) {
            if (is_recv_wr(wcs[i].wr_id)) {
              recv_slot = wr_slot(wcs[i].wr_id);
              recv_done = true;
            } else {
              send_done = true;
            }
          }
        }
        reduce_slice(local_slice, rail.recv_ptr(recv_slot), out_ptr, half_elems, dtype, ReduceKind::Sum);
        while (!send_done) {
          int n = rail.poll_cq(wcs, 8);
          for (int i = 0; i < n; ++i) {
            if (!is_recv_wr(wcs[i].wr_id)) send_done = true;
          }
        }
        return;
      }
    }

    // General path: exchange peer's slice into out_ptr, then reduce local_slice into out_ptr
    if (half_bytes <= regime2_max_bytes_ &&
        half_bytes <= static_cast<size_t>(num_rails_) * MAX_SLOT_BYTES) {
      exchange_regime2(send_slice, static_cast<char*>(out_ptr), half_bytes);
    } else {
      exchange_regime3(send_slice, static_cast<char*>(out_ptr), half_bytes);
    }
    reduce_slice(out_ptr, local_slice, out_ptr, half_elems, dtype, ReduceKind::Sum);
  }

  void send_sync(const void* in_ptr, size_t n_bytes) {
    if (n_bytes == 0) return;
    drain_all_pending_sends();
    const char* src = static_cast<const char*>(in_ptr);
    Rail& rail = rails_[0];
    size_t off = 0;
    int in_flight = 0;
    ibv_wc wcs[8];
    while (off < n_bytes || in_flight > 0) {
      while (off < n_bytes && in_flight < SEND_SLOTS) {
        size_t len = std::min(chunk_bytes_, n_bytes - off);
        uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
        std::memcpy(rail.send_ptr(sslot), src + off, len);
        rail.post_send_slot(sslot, static_cast<uint32_t>(len));
        off += len;
        in_flight++;
      }
      int n = rail.poll_cq(wcs, 8);
      for (int i = 0; i < n; ++i) {
        if (!is_recv_wr(wcs[i].wr_id)) in_flight--;
      }
    }
  }

  void recv_sync(void* out_ptr, size_t n_bytes) {
    if (n_bytes == 0) return;
    drain_all_pending_sends();
    char* dst = static_cast<char*>(out_ptr);
    Rail& rail = rails_[0];
    size_t post_off = 0;
    size_t done_off = 0;
    int in_flight = 0;
    ibv_wc wcs[8];
    while (done_off < n_bytes) {
      while (post_off < n_bytes && in_flight < RECV_RING_SLOTS) {
        size_t len = std::min(chunk_bytes_, n_bytes - post_off);
        uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
        rail.post_recv_slot(rslot, static_cast<uint32_t>(len));
        post_off += len;
        in_flight++;
      }
      int n = rail.poll_cq(wcs, 8);
      for (int i = 0; i < n; ++i) {
        if (is_recv_wr(wcs[i].wr_id)) {
          uint32_t rslot = wr_slot(wcs[i].wr_id);
          size_t len = std::min(chunk_bytes_, n_bytes - done_off);
          std::memcpy(dst + done_off, rail.recv_ptr(rslot), len);
          done_off += len;
          in_flight--;
        }
      }
    }
  }

  void barrier_sync() override {
    uint64_t token = 0x51C011D0ULL;
    uint64_t out = 0;
    exchange_regime1(reinterpret_cast<const char*>(&token), reinterpret_cast<char*>(&out), sizeof(token));
  }

  // ==========================================================================
  // v3.1 Bulk BF16 Gradient All-Reduce (pipelined 3-rail, fused scale)
  // ==========================================================================

  void configure_bulk(size_t chunk_bytes) {
    if (chunk_bytes != 0) {
      bulk_chunk_bytes_ = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    }
  }

  void all_sum_bf16_bulk(const void* in_ptr, void* out_ptr, size_t n_elems, float scale) {
    if (n_elems == 0) return;
    const size_t total_bytes = n_elems * 2;
    if (total_bytes <= regime2_max_bytes_ || num_rails_ == 1) {
      // Small buckets: latency-optimal existing regimes, then (exact) scale pass.
      all_reduce_sync(in_ptr, out_ptr, n_elems, mlx::core::bfloat16, ReduceKind::Sum);
      if (scale != 1.0f) scale_bf16_inplace(out_ptr, n_elems, scale);
      return;
    }
    drain_all_pending_sends();

    const uint16_t* in_e = static_cast<const uint16_t*>(in_ptr);
    uint16_t* out_e = static_cast<uint16_t*>(out_ptr);

    // 64-byte aligned per-rail slices
    const size_t align_elems = 32;
    size_t slice_off[MAX_RAILS] = {0, 0, 0, 0};
    size_t slice_elems[MAX_RAILS] = {0, 0, 0, 0};
    int active_rails = 0;
    size_t cur = 0;
    size_t base_slice = (n_elems + num_rails_ - 1) / num_rails_;
    base_slice = ((base_slice + align_elems - 1) / align_elems) * align_elems;
    for (int r = 0; r < num_rails_; ++r) {
      if (cur >= n_elems) {
        slice_off[r] = cur;
        slice_elems[r] = 0;
      } else {
        size_t cnt = (r == num_rails_ - 1) ? (n_elems - cur) : std::min(base_slice, n_elems - cur);
        slice_off[r] = cur;
        slice_elems[r] = cnt;
        cur += cnt;
        active_rails++;
      }
    }

    const size_t chunk_elems = std::max<size_t>(align_elems, bulk_chunk_bytes_ / 2);
    std::atomic<bool> had_error{false};
    std::string error_msg;
    std::mutex err_mu;

    auto rail_worker = [&](size_t r_idx) {
      const int r = static_cast<int>(r_idx);
      Rail& rail = rails_[r];
      const size_t my_elems = slice_elems[r];
      if (my_elems == 0) return;
      const uint16_t* my_in = in_e + slice_off[r];
      uint16_t* my_out = out_e + slice_off[r];
      const size_t n_chunks = (my_elems + chunk_elems - 1) / chunk_elems;
      auto chunk_len = [&](size_t k) -> size_t {
        return std::min(chunk_elems, my_elems - k * chunk_elems);
      };

      size_t recv_posted = 0;   // chunks with a recv WR posted
      size_t recv_done = 0;     // chunks reduced into out
      size_t recv_arrived = 0;  // chunks whose recv CQE arrived
      size_t sends_posted = 0;  // chunks staged + posted
      int sends_in_flight = 0;
      uint32_t arrived_slots[RECV_RING_SLOTS];
      ibv_wc wcs[16];

      try {
        // Arm the receive ring first so the peer never hits RNR.
        while (recv_posted < n_chunks && recv_posted < static_cast<size_t>(RECV_RING_SLOTS)) {
          uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
          rail.post_recv_slot(rslot, static_cast<uint32_t>(chunk_len(recv_posted) * 2));
          recv_posted++;
        }
        while (recv_done < n_chunks || sends_in_flight > 0) {
          // 1) Stage + post sends while slots are free (memcpy from in BEFORE any
          //    reduce of that chunk -> in-place safe).
          while (sends_posted < n_chunks && sends_in_flight < SEND_SLOTS) {
            size_t len = chunk_len(sends_posted);
            uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
            std::memcpy(rail.send_ptr(sslot), my_in + sends_posted * chunk_elems, len * 2);
            rail.post_send_slot(sslot, static_cast<uint32_t>(len * 2));
            sends_posted++;
            sends_in_flight++;
          }
          // 2) Reduce every arrived chunk whose local copy is already staged;
          //    NEON sum of chunk k overlaps the DMA of chunks k+1..k+4.
          while (recv_done < recv_arrived && recv_done < sends_posted) {
            uint32_t rslot = arrived_slots[recv_done % RECV_RING_SLOTS];
            size_t len = chunk_len(recv_done);
            reduce_bf16_sum_scale(
                my_in + recv_done * chunk_elems,
                rail.recv_ptr(rslot),
                my_out + recv_done * chunk_elems,
                len,
                scale);
            recv_done++;
            if (recv_posted < n_chunks) {
              rail.post_recv_slot(rslot, static_cast<uint32_t>(chunk_len(recv_posted) * 2));
              recv_posted++;
            }
          }
          if (recv_done >= n_chunks && sends_in_flight == 0) break;
          // 3) Poll completions.
          int n = rail.poll_cq(wcs, 16);
          for (int i = 0; i < n; ++i) {
            if (is_recv_wr(wcs[i].wr_id)) {
              arrived_slots[recv_arrived % RECV_RING_SLOTS] = wr_slot(wcs[i].wr_id);
              recv_arrived++;
            } else {
              sends_in_flight--;
            }
          }
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!had_error.exchange(true)) error_msg = e.what();
      }
    };

    if (active_rails == 1) {
      rail_worker(0);
    } else {
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      dispatch_apply(static_cast<size_t>(active_rails), q, ^(size_t r_idx) {
        rail_worker(r_idx);
      });
    }
    if (had_error.load()) {
      throw std::runtime_error(error_msg);
    }
  }

  static void scale_bf16_inplace(void* p, size_t n, float scale) {
    // out = bf16(float(x) * scale) via the fused kernel with a zero addend.
    static const uint16_t zeros[4096] = {0};
    uint16_t* e = static_cast<uint16_t*>(p);
    size_t off = 0;
    while (off < n) {
      size_t len = std::min<size_t>(4096, n - off);
      reduce_bf16_sum_scale(e + off, zeros, e + off, len, scale);
      off += len;
    }
  }

  // --------------------------------------------------------------------------
  // Async FIFO worker (dedicated P-core thread)
  // --------------------------------------------------------------------------
  int64_t async_submit(const void* in_ptr, void* out_ptr, size_t n_elems, float scale) {
    std::unique_lock<std::mutex> lk(amu_);
    if (!worker_started_) {
      worker_stop_ = false;
      worker_ = std::thread([this]() { this->async_loop(); });
      worker_started_ = true;
    }
    int64_t t = next_ticket_++;
    aq_.push_back(AsyncJob{in_ptr, out_ptr, n_elems, scale, t});
    lk.unlock();
    acv_.notify_one();
    return t;
  }

  int async_wait(int64_t ticket) {
    std::unique_lock<std::mutex> lk(amu_);
    if (ticket >= next_ticket_) return -3; // never submitted
    adone_cv_.wait(lk, [&]() { return completed_ticket_ >= ticket; });
    auto it = failed_tickets_.find(ticket);
    if (it != failed_tickets_.end()) {
      std::fprintf(stderr, "[silicon_rdma_async] ticket %lld failed: %s\n",
                   static_cast<long long>(ticket), it->second.c_str());
      failed_tickets_.erase(it);
      return -2;
    }
    return 0;
  }

  int async_test(int64_t ticket) {
    std::lock_guard<std::mutex> lk(amu_);
    if (ticket >= next_ticket_) return -3;
    if (completed_ticket_ < ticket) return 0;
    return failed_tickets_.count(ticket) ? -2 : 1;
  }

  int async_drain() {
    std::unique_lock<std::mutex> lk(amu_);
    int64_t last = next_ticket_ - 1;
    adone_cv_.wait(lk, [&]() { return completed_ticket_ >= last; });
    return failed_tickets_.empty() ? 0 : -2;
  }

  void async_stats(double* busy_sec, unsigned long long* bytes, long long* jobs) {
    std::lock_guard<std::mutex> lk(amu_);
    if (busy_sec) *busy_sec = stat_busy_sec_;
    if (bytes) *bytes = stat_bytes_;
    if (jobs) *jobs = stat_jobs_;
  }

 private:
  struct AsyncJob {
    const void* in;
    void* out;
    size_t n;
    float scale;
    int64_t ticket;
  };

  void async_loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    pthread_setname_np("silicon_rdma_ddp");
    for (;;) {
      AsyncJob job;
      {
        std::unique_lock<std::mutex> lk(amu_);
        acv_.wait(lk, [&]() { return worker_stop_ || !aq_.empty(); });
        if (aq_.empty()) return; // stop requested and queue drained
        job = aq_.front();
        aq_.pop_front();
      }
      std::string err;
      auto t_start = std::chrono::steady_clock::now();
      try {
        all_sum_bf16_bulk(job.in, job.out, job.n, job.scale);
      } catch (const std::exception& e) {
        err = e.what();
      }
      double busy = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      {
        std::lock_guard<std::mutex> lk(amu_);
        if (!err.empty()) failed_tickets_[job.ticket] = err;
        completed_ticket_ = job.ticket;
        stat_busy_sec_ += busy;
        stat_bytes_ += static_cast<unsigned long long>(job.n) * 2ULL;
        stat_jobs_ += 1;
      }
      adone_cv_.notify_all();
    }
  }

  void stop_async_worker() {
    {
      std::lock_guard<std::mutex> lk(amu_);
      if (!worker_started_) return;
      worker_stop_ = true;
    }
    acv_.notify_all();
    if (worker_.joinable()) worker_.join();
    worker_started_ = false;
  }

  std::mutex amu_;
  std::condition_variable acv_;
  std::condition_variable adone_cv_;
  std::deque<AsyncJob> aq_;
  std::thread worker_;
  bool worker_started_{false};
  bool worker_stop_{false};
  int64_t next_ticket_{1};
  int64_t completed_ticket_{0};
  std::unordered_map<int64_t, std::string> failed_tickets_;
  double stat_busy_sec_{0.0};
  unsigned long long stat_bytes_{0};
  long long stat_jobs_{0};
  size_t bulk_chunk_bytes_{512 * 1024};

 public:

 private:
  void dispatch_all_reduce(
      const array& input,
      array& output,
      Stream stream,
      ReduceKind kind) {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.set_output_array(output);
    encoder.dispatch([this,
                      in_ptr = input.data<void>(),
                      out_ptr = output.data<void>(),
                      n_elems = input.size(),
                      dtype = input.dtype(),
                      kind,
                      in_buf_raw = input.buffer().raw_ptr(),
                      in_buf_size = input.buffer_size()]() {
      this->all_reduce_sync(in_ptr, out_ptr, n_elems, dtype, kind, in_buf_raw, in_buf_size);
    });
  }

  // --------------------------------------------------------------------------
  // Regime 1: <= 24 KB — 1-Rail Fast Path (zero mutex, zero local_staging)
  // --------------------------------------------------------------------------
  void all_reduce_regime1(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      size_t elem_size,
      Dtype dtype,
      ReduceKind kind) {
    const size_t n_bytes = n_elems * elem_size;
    Rail& rail = rails_[0];

    // Ensure send ring slot is free before overwriting (only drains when ring nears full)
    if (rail.pending_sends >= SEND_SLOTS - 2) {
      rail.drain_sends(SEND_SLOTS / 2);
    }

    uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
    rail.post_recv_slot(rslot, static_cast<uint32_t>(n_bytes));

    uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
    std::memcpy(rail.send_ptr(sslot), in_ptr, n_bytes);
    rail.post_send_slot(sslot, static_cast<uint32_t>(n_bytes));
    rail.pending_sends++;

    bool recv_done = false;
    uint32_t recv_slot = 0;
    ibv_wc wcs[8];

    // Wait for recv first so we can reduce and hand control back to Metal immediately
    while (!recv_done) {
      int n = rail.poll_cq(wcs, 8);
      for (int i = 0; i < n; ++i) {
        if (is_recv_wr(wcs[i].wr_id)) {
          recv_slot = wr_slot(wcs[i].wr_id);
          recv_done = true;
        } else {
          rail.pending_sends--;
        }
      }
    }

    reduce_slice(in_ptr, rail.recv_ptr(recv_slot), out_ptr, n_elems, dtype, kind);

    if (!lazy_send_ && rail.pending_sends > 0) {
      rail.drain_sends(0);
    }
  }

  // --------------------------------------------------------------------------
  // Regime 2: 24 KB .. 1 MB — Lock-Free Single-Thread 3-Rail 1-Hop Striping
  // --------------------------------------------------------------------------
  void all_reduce_regime2(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      size_t elem_size,
      Dtype dtype,
      ReduceKind kind) {
    const char* in_bytes = static_cast<const char*>(in_ptr);
    char* out_bytes = static_cast<char*>(out_ptr);

    // Split elements into num_rails_ cache-line-aligned slices
    const size_t align_elems = std::max<size_t>(1, 64 / elem_size);
    size_t slice_off[MAX_RAILS];
    size_t slice_elems[MAX_RAILS];
    int active_rails = 0;

    size_t cur = 0;
    size_t base_chunk = ((n_elems + num_rails_ - 1) / num_rails_);
    base_chunk = ((base_chunk + align_elems - 1) / align_elems) * align_elems;

    for (int r = 0; r < num_rails_; ++r) {
      if (cur >= n_elems) {
        slice_off[r] = cur;
        slice_elems[r] = 0;
      } else {
        size_t cnt = (r == num_rails_ - 1) ? (n_elems - cur) : std::min(base_chunk, n_elems - cur);
        slice_off[r] = cur;
        slice_elems[r] = cnt;
        cur += cnt;
        active_rails++;
      }
    }

    // Ensure send ring slots are free before arming recvs
    for (int r = 0; r < active_rails; ++r) {
      if (rails_[r].pending_sends >= SEND_SLOTS - 2) {
        rails_[r].drain_sends(SEND_SLOTS / 2);
      }
    }

    // Arm all 3 recvs FIRST so peer's sends never hit RNR NAK
    for (int r = 0; r < active_rails; ++r) {
      Rail& rail = rails_[r];
      uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
      rail.post_recv_slot(rslot, static_cast<uint32_t>(slice_elems[r] * elem_size));
    }

    // Pipeline copy + doorbell per rail so rail 0 starts DMA while rail 1/2 copy
    for (int r = 0; r < active_rails; ++r) {
      Rail& rail = rails_[r];
      size_t byte_off = slice_off[r] * elem_size;
      size_t byte_len = slice_elems[r] * elem_size;
      uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
      std::memcpy(rail.send_ptr(sslot), in_bytes + byte_off, byte_len);
      rail.post_send_slot(sslot, static_cast<uint32_t>(byte_len));
      rail.pending_sends++;
    }

    bool recv_done[MAX_RAILS] = {false, false, false, false};
    int recvs_remaining = active_rails;
    ibv_wc wcs[8];

    // Single-thread register poll loop across all active CQs:
    // reduce each rail's slice immediately on arrival!
    while (recvs_remaining > 0) {
      for (int r = 0; r < active_rails; ++r) {
        if (recv_done[r]) continue;
        Rail& rail = rails_[r];
        int n = rail.poll_cq(wcs, 8);
        for (int i = 0; i < n; ++i) {
          if (is_recv_wr(wcs[i].wr_id)) {
            uint32_t rslot = wr_slot(wcs[i].wr_id);
            size_t byte_off = slice_off[r] * elem_size;
            reduce_slice(
                in_bytes + byte_off,
                rail.recv_ptr(rslot),
                out_bytes + byte_off,
                slice_elems[r],
                dtype,
                kind);
            recv_done[r] = true;
            recvs_remaining--;
          } else {
            rail.pending_sends--;
          }
        }
      }
    }

    if (!lazy_send_) {
      for (int r = 0; r < active_rails; ++r) {
        if (rails_[r].pending_sends > 0) {
          rails_[r].drain_sends(0);
        }
      }
    }
  }

  // --------------------------------------------------------------------------
  // Regime 3: > 1 MB — GCD Rail-Parallel Pipelined 3-Rail + Optional Zero-Copy
  // --------------------------------------------------------------------------
  std::array<ibv_mr*, MAX_RAILS>* get_or_register_uma_mr(
      void* raw_ptr,
      size_t buf_size) {
    MRCacheKey key{raw_ptr, buf_size};
    auto it = mr_cache_.find(key);
    if (it != mr_cache_.end()) {
      return &it->second;
    }
    // Keep cache bounded to 32 entries to avoid unbounded pinning
    if (mr_cache_.size() >= 32) {
      clear_mr_cache();
    }
    std::array<ibv_mr*, MAX_RAILS> mrs{nullptr, nullptr, nullptr, nullptr};
    for (int r = 0; r < num_rails_; ++r) {
      mrs[r] = jaccl::ibv().reg_mr(
          conns_[r].protection_domain, raw_ptr, buf_size, IBV_ACCESS_LOCAL_WRITE);
      if (!mrs[r]) {
        for (int j = 0; j < r; ++j) {
          jaccl::ibv().dereg_mr(mrs[j]);
        }
        return nullptr;
      }
    }
    auto [ins_it, _] = mr_cache_.emplace(key, mrs);
    return &ins_it->second;
  }

  void clear_mr_cache() {
    for (auto& [k, mrs] : mr_cache_) {
      for (int r = 0; r < num_rails_; ++r) {
        if (mrs[r]) jaccl::ibv().dereg_mr(mrs[r]);
      }
    }
    mr_cache_.clear();
  }

  void all_reduce_regime3(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      size_t elem_size,
      Dtype dtype,
      ReduceKind kind,
      void* in_buf_raw,
      size_t in_buf_size) {
    drain_all_pending_sends();
    const char* in_bytes = static_cast<const char*>(in_ptr);
    char* out_bytes = static_cast<char*>(out_ptr);
    const size_t total_bytes = n_elems * elem_size;

    // Optional Zero-Copy UMA MR lookup (only when out-of-place and buffer spans input)
    std::array<ibv_mr*, MAX_RAILS>* zc_mrs = nullptr;
    if (zero_copy_enabled_ && in_ptr != out_ptr && in_buf_raw != nullptr &&
        in_buf_size >= total_bytes) {
      uintptr_t raw_start = reinterpret_cast<uintptr_t>(in_buf_raw);
      uintptr_t in_start = reinterpret_cast<uintptr_t>(in_ptr);
      if (in_start >= raw_start &&
          (in_start - raw_start) + total_bytes <= in_buf_size) {
        zc_mrs = get_or_register_uma_mr(in_buf_raw, in_buf_size);
      }
    }

    const size_t align_elems = std::max<size_t>(1, 64 / elem_size);
    size_t slice_off[MAX_RAILS];
    size_t slice_elems[MAX_RAILS];
    int active_rails = 0;

    size_t cur = 0;
    size_t base_slice = (n_elems + num_rails_ - 1) / num_rails_;
    base_slice = ((base_slice + align_elems - 1) / align_elems) * align_elems;

    for (int r = 0; r < num_rails_; ++r) {
      if (cur >= n_elems) {
        slice_off[r] = cur;
        slice_elems[r] = 0;
      } else {
        size_t cnt = (r == num_rails_ - 1) ? (n_elems - cur) : std::min(base_slice, n_elems - cur);
        slice_off[r] = cur;
        slice_elems[r] = cnt;
        cur += cnt;
        active_rails++;
      }
    }

    // Adaptive chunk size: 64 KB chunks for 256KB..64MB (fast pipeline fill),
    // 256 KB chunks for >64MB (lower doorbell overhead at 256MB -> 27.75 GB/s).
    const size_t eff_chunk_bytes =
        (total_bytes <= 64 * 1024 * 1024)
            ? std::min<size_t>(chunk_bytes_, 64 * 1024)
            : chunk_bytes_;
    const size_t chunk_elems = std::max<size_t>(align_elems, (eff_chunk_bytes / elem_size));
    std::atomic<bool> had_error{false};
    std::string error_msg;
    std::mutex err_mu;

    auto rail_worker = [&](size_t r_idx) {
      int r = static_cast<int>(r_idx);
      Rail& rail = rails_[r];
      const size_t my_off = slice_off[r];
      const size_t my_elems = slice_elems[r];
      if (my_elems == 0) return;

      const bool use_zc = (zc_mrs != nullptr && (*zc_mrs)[r] != nullptr);
      const uint32_t zc_lkey = use_zc ? (*zc_mrs)[r]->lkey : 0;

      size_t send_elem_off = 0;
      size_t recv_post_off = 0;
      size_t recv_elem_off = 0;
      int sends_in_flight = 0;
      int recvs_in_flight = 0;
      ibv_wc wcs[16];

      try {
        // Pre-post RECV_RING_SLOTS recvs before first send
        while (recv_post_off < my_elems && recvs_in_flight < RECV_RING_SLOTS) {
          size_t elems = std::min(chunk_elems, my_elems - recv_post_off);
          uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
          rail.post_recv_slot(rslot, static_cast<uint32_t>(elems * elem_size));
          recv_post_off += elems;
          recvs_in_flight++;
        }

        // Prefill send pipeline (up to SEND_SLOTS = 4 chunks in flight per rail)
        while (send_elem_off < my_elems && sends_in_flight < SEND_SLOTS) {
          size_t elems = std::min(chunk_elems, my_elems - send_elem_off);
          size_t byte_off = (my_off + send_elem_off) * elem_size;
          size_t byte_len = elems * elem_size;
          uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
          if (use_zc) {
            rail.post_send_addr(
                in_bytes + byte_off, static_cast<uint32_t>(byte_len), zc_lkey, sslot);
          } else {
            std::memcpy(rail.send_ptr(sslot), in_bytes + byte_off, byte_len);
            rail.post_send_slot(sslot, static_cast<uint32_t>(byte_len));
          }
          send_elem_off += elems;
          sends_in_flight++;
        }

        // Streaming loop: overlap DMA, memcpy, recv replenishment, and SIMD reduction
        while (recv_elem_off < my_elems || sends_in_flight > 0) {
          int n = rail.poll_cq(wcs, 16);
          for (int i = 0; i < n; ++i) {
            if (is_recv_wr(wcs[i].wr_id)) {
              uint32_t rslot = wr_slot(wcs[i].wr_id);
              size_t elems = std::min(chunk_elems, my_elems - recv_elem_off);
              size_t byte_off = (my_off + recv_elem_off) * elem_size;
              reduce_slice(
                  in_bytes + byte_off,
                  rail.recv_ptr(rslot),
                  out_bytes + byte_off,
                  elems,
                  dtype,
                  kind);
              recv_elem_off += elems;
              recvs_in_flight--;
              if (recv_post_off < my_elems) {
                size_t next_elems = std::min(chunk_elems, my_elems - recv_post_off);
                rail.post_recv_slot(rslot, static_cast<uint32_t>(next_elems * elem_size));
                recv_post_off += next_elems;
                recvs_in_flight++;
              }
            } else {
              sends_in_flight--;
              if (send_elem_off < my_elems) {
                size_t elems = std::min(chunk_elems, my_elems - send_elem_off);
                size_t byte_off = (my_off + send_elem_off) * elem_size;
                size_t byte_len = elems * elem_size;
                uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
                if (use_zc) {
                  rail.post_send_addr(
                      in_bytes + byte_off, static_cast<uint32_t>(byte_len), zc_lkey, sslot);
                } else {
                  std::memcpy(rail.send_ptr(sslot), in_bytes + byte_off, byte_len);
                  rail.post_send_slot(sslot, static_cast<uint32_t>(byte_len));
                }
                send_elem_off += elems;
                sends_in_flight++;
              }
            }
          }
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!had_error.exchange(true)) {
          error_msg = e.what();
        }
      }
    };

    if (active_rails == 1) {
      rail_worker(0);
    } else {
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      dispatch_apply(static_cast<size_t>(active_rails), q, ^(size_t r_idx) {
        rail_worker(r_idx);
      });
    }

    if (had_error.load()) {
      throw std::runtime_error(error_msg);
    }
  }

  // --------------------------------------------------------------------------
  // Full-Duplex Byte Exchange Helpers (for all_gather / sum_scatter / barrier)
  // --------------------------------------------------------------------------
  void exchange_regime1(const char* src, char* dst, size_t n_bytes) {
    drain_all_pending_sends();
    Rail& rail = rails_[0];
    uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
    rail.post_recv_slot(rslot, static_cast<uint32_t>(n_bytes));

    uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
    std::memcpy(rail.send_ptr(sslot), src, n_bytes);
    rail.post_send_slot(sslot, static_cast<uint32_t>(n_bytes));

    bool send_done = false;
    bool recv_done = false;
    uint32_t recv_slot = 0;
    ibv_wc wcs[8];

    while (!recv_done) {
      int n = rail.poll_cq(wcs, 8);
      for (int i = 0; i < n; ++i) {
        if (is_recv_wr(wcs[i].wr_id)) {
          recv_slot = wr_slot(wcs[i].wr_id);
          recv_done = true;
        } else {
          send_done = true;
        }
      }
    }
    std::memcpy(dst, rail.recv_ptr(recv_slot), n_bytes);

    while (!send_done) {
      int n = rail.poll_cq(wcs, 8);
      for (int i = 0; i < n; ++i) {
        if (!is_recv_wr(wcs[i].wr_id)) send_done = true;
      }
    }
  }

  void exchange_regime2(const char* src, char* dst, size_t n_bytes) {
    drain_all_pending_sends();
    size_t slice_off[MAX_RAILS];
    size_t slice_len[MAX_RAILS];
    int active_rails = 0;
    size_t cur = 0;
    size_t base = ((n_bytes + num_rails_ - 1) / num_rails_ + 63) & ~size_t(63);
    for (int r = 0; r < num_rails_; ++r) {
      if (cur >= n_bytes) {
        slice_off[r] = cur;
        slice_len[r] = 0;
      } else {
        size_t cnt = (r == num_rails_ - 1) ? (n_bytes - cur) : std::min(base, n_bytes - cur);
        slice_off[r] = cur;
        slice_len[r] = cnt;
        cur += cnt;
        active_rails++;
      }
    }

    for (int r = 0; r < active_rails; ++r) {
      Rail& rail = rails_[r];
      uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
      rail.post_recv_slot(rslot, static_cast<uint32_t>(slice_len[r]));
    }

    for (int r = 0; r < active_rails; ++r) {
      Rail& rail = rails_[r];
      uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
      std::memcpy(rail.send_ptr(sslot), src + slice_off[r], slice_len[r]);
      rail.post_send_slot(sslot, static_cast<uint32_t>(slice_len[r]));
    }

    bool send_done[MAX_RAILS] = {false, false, false, false};
    bool recv_done[MAX_RAILS] = {false, false, false, false};
    int recvs_rem = active_rails;
    int sends_rem = active_rails;
    ibv_wc wcs[8];

    while (recvs_rem > 0 || sends_rem > 0) {
      for (int r = 0; r < active_rails; ++r) {
        if (send_done[r] && recv_done[r]) continue;
        Rail& rail = rails_[r];
        int n = rail.poll_cq(wcs, 8);
        for (int i = 0; i < n; ++i) {
          if (is_recv_wr(wcs[i].wr_id)) {
            uint32_t rslot = wr_slot(wcs[i].wr_id);
            std::memcpy(dst + slice_off[r], rail.recv_ptr(rslot), slice_len[r]);
            recv_done[r] = true;
            recvs_rem--;
          } else {
            send_done[r] = true;
            sends_rem--;
          }
        }
      }
    }
  }

  void exchange_regime3(const char* src, char* dst, size_t n_bytes) {
    drain_all_pending_sends();
    size_t slice_off[MAX_RAILS];
    size_t slice_len[MAX_RAILS];
    int active_rails = 0;
    size_t cur = 0;
    size_t base = ((n_bytes + num_rails_ - 1) / num_rails_ + 63) & ~size_t(63);
    for (int r = 0; r < num_rails_; ++r) {
      if (cur >= n_bytes) {
        slice_off[r] = cur;
        slice_len[r] = 0;
      } else {
        size_t cnt = (r == num_rails_ - 1) ? (n_bytes - cur) : std::min(base, n_bytes - cur);
        slice_off[r] = cur;
        slice_len[r] = cnt;
        cur += cnt;
        active_rails++;
      }
    }

    const size_t eff_chunk_bytes =
        (n_bytes <= 64 * 1024 * 1024)
            ? std::min<size_t>(chunk_bytes_, 64 * 1024)
            : chunk_bytes_;

    auto worker = [&](size_t r_idx) {
      int r = static_cast<int>(r_idx);
      Rail& rail = rails_[r];
      size_t off0 = slice_off[r];
      size_t len_total = slice_len[r];
      if (len_total == 0) return;

      size_t s_off = 0;
      size_t r_post_off = 0;
      size_t r_off = 0;
      int sends_in_flight = 0;
      int recvs_in_flight = 0;
      ibv_wc wcs[16];

      while (r_post_off < len_total && recvs_in_flight < RECV_RING_SLOTS) {
        size_t len = std::min(eff_chunk_bytes, len_total - r_post_off);
        uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
        rail.post_recv_slot(rslot, static_cast<uint32_t>(len));
        r_post_off += len;
        recvs_in_flight++;
      }

      while (s_off < len_total && sends_in_flight < SEND_SLOTS) {
        size_t len = std::min(eff_chunk_bytes, len_total - s_off);
        uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
        std::memcpy(rail.send_ptr(sslot), src + off0 + s_off, len);
        rail.post_send_slot(sslot, static_cast<uint32_t>(len));
        s_off += len;
        sends_in_flight++;
      }

      while (r_off < len_total || sends_in_flight > 0) {
        int n = rail.poll_cq(wcs, 16);
        for (int i = 0; i < n; ++i) {
          if (is_recv_wr(wcs[i].wr_id)) {
            uint32_t rslot = wr_slot(wcs[i].wr_id);
            size_t len = std::min(eff_chunk_bytes, len_total - r_off);
            std::memcpy(dst + off0 + r_off, rail.recv_ptr(rslot), len);
            r_off += len;
            recvs_in_flight--;
            if (r_post_off < len_total) {
              size_t next_len = std::min(eff_chunk_bytes, len_total - r_post_off);
              rail.post_recv_slot(rslot, static_cast<uint32_t>(next_len));
              r_post_off += next_len;
              recvs_in_flight++;
            }
          } else {
            sends_in_flight--;
            if (s_off < len_total) {
              size_t len = std::min(eff_chunk_bytes, len_total - s_off);
              uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
              std::memcpy(rail.send_ptr(sslot), src + off0 + s_off, len);
              rail.post_send_slot(sslot, static_cast<uint32_t>(len));
              s_off += len;
              sends_in_flight++;
            }
          }
        }
      }
    };

    if (active_rails == 1) {
      worker(0);
    } else {
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      dispatch_apply(static_cast<size_t>(active_rails), q, ^(size_t r_idx) {
        worker(r_idx);
      });
    }
  }

  int rank_;
  int size_;
  int peer_;
  int num_rails_;
  std::vector<std::string> device_names_;
  std::vector<jaccl::Connection> conns_;
  Rail rails_[MAX_RAILS];

  // Tunable regime thresholds (hill-climbed Pareto-optimal defaults on M5 Max 3x TB5)
  size_t regime1_max_bytes_{16 * 1024};      // <= 16 KB  -> 1-rail fast path
  size_t regime2_max_bytes_{256 * 1024};     // <= 256 KB -> 1-thread 3-rail 1-hop striping
  size_t chunk_bytes_{256 * 1024};           // Regime 3 max chunk (64KB <=64MB, 256KB >64MB)
  bool zero_copy_enabled_{false};            // Optional UMA reg_mr direct send
  bool lazy_send_{true};                     // Defer Regime 1/2 send-CQE drain off Metal critical path

  void cleanup_ring_mr_locked() {
    for (int r = 0; r < MAX_RAILS; ++r) {
      if (ring_mrs_[r]) {
        jaccl::ibv().dereg_mr(ring_mrs_[r]);
        ring_mrs_[r] = nullptr;
      }
    }
    ring_base_ = nullptr;
    ring_bytes_ = 0;
  }

  void cleanup_ring_mr() {
    std::lock_guard<std::mutex> lk(ring_mu_);
    cleanup_ring_mr_locked();
  }

  mutable std::mutex ring_mu_;
  char* ring_base_{nullptr};
  size_t ring_bytes_{0};
  ibv_mr* ring_mrs_[MAX_RAILS]{nullptr, nullptr, nullptr, nullptr};
  int64_t next_put_ticket_{1};
  uint64_t put_rr_{0};
  std::unordered_map<int64_t, int> put_ticket_rail_;

  std::unordered_map<MRCacheKey, std::array<ibv_mr*, MAX_RAILS>, MRCacheKeyHash> mr_cache_;
};

static Dtype dtype_from_code(int code) {
  switch (code) {
    case 0: return mlx::core::float32;
    case 1: return mlx::core::bfloat16;
    case 2: return mlx::core::float16;
    case 3: return mlx::core::int32;
    default: return mlx::core::float32;
  }
}

// ============================================================================
// v5.0 Phase 4.1: Lightweight JSON Parser + Dynamic Local RDMA Port Prober
// ============================================================================

struct JsonVal {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type{Type::Null};
  bool b{false};
  double num{0.0};
  std::string str;
  std::vector<JsonVal> arr;
  std::unordered_map<std::string, JsonVal> obj;

  const JsonVal* get(const std::string& key) const {
    if (type != Type::Object) return nullptr;
    auto it = obj.find(key);
    return (it == obj.end()) ? nullptr : &it->second;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(const char* s) : s_(s ? s : ""), pos_(0) {}

  bool parse(JsonVal& out) {
    skip_ws();
    if (!parse_val(out)) return false;
    skip_ws();
    return pos_ == s_.size();
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      pos_++;
    }
  }

  bool parse_val(JsonVal& out) {
    skip_ws();
    if (pos_ >= s_.size()) return false;
    char c = s_[pos_];
    if (c == '{') return parse_obj(out);
    if (c == '[') return parse_arr(out);
    if (c == '"') {
      out.type = JsonVal::Type::String;
      return parse_str(out.str);
    }
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
      out.type = JsonVal::Type::Bool;
      out.b = true;
      pos_ += 4;
      return true;
    }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
      out.type = JsonVal::Type::Bool;
      out.b = false;
      pos_ += 5;
      return true;
    }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
      out.type = JsonVal::Type::Null;
      pos_ += 4;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      char* endptr = nullptr;
      double v = std::strtod(s_.c_str() + pos_, &endptr);
      if (endptr == s_.c_str() + pos_) return false;
      out.type = JsonVal::Type::Number;
      out.num = v;
      pos_ = static_cast<size_t>(endptr - s_.c_str());
      return true;
    }
    return false;
  }

  bool parse_str(std::string& out) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    pos_++;
    out.clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\' && pos_ < s_.size()) {
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_arr(JsonVal& out) {
    out.type = JsonVal::Type::Array;
    out.arr.clear();
    pos_++; // '['
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      pos_++;
      return true;
    }
    while (pos_ < s_.size()) {
      JsonVal elem;
      if (!parse_val(elem)) return false;
      out.arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ',') {
        pos_++;
        continue;
      }
      if (pos_ < s_.size() && s_[pos_] == ']') {
        pos_++;
        return true;
      }
      return false;
    }
    return false;
  }

  bool parse_obj(JsonVal& out) {
    out.type = JsonVal::Type::Object;
    out.obj.clear();
    pos_++; // '{'
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      pos_++;
      return true;
    }
    while (pos_ < s_.size()) {
      skip_ws();
      std::string key;
      if (!parse_str(key)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return false;
      pos_++;
      JsonVal val;
      if (!parse_val(val)) return false;
      out.obj.emplace(std::move(key), std::move(val));
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ',') {
        pos_++;
        continue;
      }
      if (pos_ < s_.size() && s_[pos_] == '}') {
        pos_++;
        return true;
      }
      return false;
    }
    return false;
  }

  std::string s_;
  size_t pos_;
};

static std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

static const char* port_state_str(enum ibv_port_state st) {
  switch (st) {
    case IBV_PORT_NOP: return "NOP";
    case IBV_PORT_DOWN: return "DOWN";
    case IBV_PORT_INIT: return "INIT";
    case IBV_PORT_ARMED: return "ARMED";
    case IBV_PORT_ACTIVE: return "ACTIVE";
    case IBV_PORT_ACTIVE_DEFER: return "ACTIVE_DEFER";
    default: return "UNKNOWN";
  }
}

static const char* link_layer_str(uint8_t ll) {
  switch (ll) {
    case IBV_LINK_LAYER_INFINIBAND: return "INFINIBAND";
    case IBV_LINK_LAYER_ETHERNET: return "ETHERNET";
    case IBV_LINK_LAYER_THUNDERBOLT: return "THUNDERBOLT";
    default: return "UNSPECIFIED";
  }
}

static int mtu_enum_to_bytes(enum ibv_mtu m) {
  switch (m) {
    case IBV_MTU_256: return 256;
    case IBV_MTU_512: return 512;
    case IBV_MTU_1024: return 1024;
    case IBV_MTU_2048: return 2048;
    case IBV_MTU_4096: return 4096;
    default: return 0;
  }
}

static double estimate_port_gbps(const ibv_port_attr& pattr) {
  if (pattr.state != IBV_PORT_ACTIVE) return 0.0;
  // Apple Thunderbolt 5 RDMA links operate at 80 Gbps nominal per bidirectional cable.
  if (pattr.link_layer == IBV_LINK_LAYER_THUNDERBOLT) {
    return 80.0;
  }
  // Standard IB/RoCE speed encoding fallback.
  double lane_gbps = 10.0;
  switch (pattr.active_speed) {
    case 1: lane_gbps = 2.5; break;
    case 2: lane_gbps = 5.0; break;
    case 4: lane_gbps = 10.0; break;
    case 8: lane_gbps = 10.0; break;
    case 16: lane_gbps = 14.0; break;
    case 32: lane_gbps = 25.0; break;
    case 64: lane_gbps = 50.0; break;
    case 128: lane_gbps = 100.0; break;
    default: lane_gbps = 20.0; break;
  }
  int width = 1;
  switch (pattr.active_width) {
    case 1: width = 1; break;
    case 2: width = 4; break;
    case 4: width = 8; break;
    case 8: width = 12; break;
    case 16: width = 2; break;
    default: width = 4; break;
  }
  double est = lane_gbps * static_cast<double>(width);
  return (est > 0.0) ? est : 80.0;
}

static std::string format_gid_hex(const ibv_gid& gid) {
  char buf[48];
  std::snprintf(
      buf,
      sizeof(buf),
      "%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x",
      gid.raw[0], gid.raw[1], gid.raw[2], gid.raw[3],
      gid.raw[4], gid.raw[5], gid.raw[6], gid.raw[7],
      gid.raw[8], gid.raw[9], gid.raw[10], gid.raw[11],
      gid.raw[12], gid.raw[13], gid.raw[14], gid.raw[15]);
  return std::string(buf);
}

struct ProbedPortInfo {
  std::string name;
  int state_code{0};
  std::string state_name;
  bool active{false};
  uint16_t lid{0};
  int active_mtu{0};
  int max_mtu{0};
  uint8_t active_speed{0};
  uint8_t active_width{0};
  uint8_t link_layer{0};
  std::string link_layer_name;
  uint32_t max_msg_sz{0};
  double est_gbps{0.0};
  std::string gid;
};

static std::string probe_local_rdma_ports_json() {
  void* lib = dlopen("/usr/lib/librdma.dylib", RTLD_LAZY | RTLD_LOCAL);
  bool owned_lib = (lib != nullptr);
  if (!lib) lib = RTLD_DEFAULT;

  using fn_get_list = ibv_device** (*)(int*);
  using fn_free_list = void (*)(ibv_device**);
  using fn_get_name = const char* (*)(ibv_device*);
  using fn_open = ibv_context* (*)(ibv_device*);
  using fn_close = int (*)(ibv_context*);
  using fn_query_port = int (*)(ibv_context*, uint8_t, ibv_port_attr*);
  using fn_query_gid = int (*)(ibv_context*, uint8_t, int, ibv_gid*);

  auto p_get_list = reinterpret_cast<fn_get_list>(dlsym(lib, "ibv_get_device_list"));
  auto p_free_list = reinterpret_cast<fn_free_list>(dlsym(lib, "ibv_free_device_list"));
  auto p_get_name = reinterpret_cast<fn_get_name>(dlsym(lib, "ibv_get_device_name"));
  auto p_open = reinterpret_cast<fn_open>(dlsym(lib, "ibv_open_device"));
  auto p_close = reinterpret_cast<fn_close>(dlsym(lib, "ibv_close_device"));
  auto p_query_port = reinterpret_cast<fn_query_port>(dlsym(lib, "ibv_query_port"));
  auto p_query_gid = reinterpret_cast<fn_query_gid>(dlsym(lib, "ibv_query_gid"));

  bool available = (p_get_list && p_free_list && p_get_name && p_open && p_close && p_query_port);
  std::vector<ProbedPortInfo> ports;

  if (available) {
    int num_devices = 0;
    ibv_device** dev_list = p_get_list(&num_devices);
    if (dev_list && num_devices > 0) {
      for (int i = 0; i < num_devices; ++i) {
        const char* name = p_get_name(dev_list[i]);
        if (!name || std::strncmp(name, "rdma_", 5) != 0) continue;
        ibv_context* ctx = p_open(dev_list[i]);
        if (!ctx) continue;

        ProbedPortInfo info;
        info.name = name;
        ibv_port_attr pattr{};
        if (p_query_port(ctx, 1, &pattr) == 0) {
          info.state_code = static_cast<int>(pattr.state);
          info.state_name = port_state_str(pattr.state);
          info.active = (pattr.state == IBV_PORT_ACTIVE);
          info.lid = pattr.lid;
          info.active_mtu = mtu_enum_to_bytes(pattr.active_mtu);
          info.max_mtu = mtu_enum_to_bytes(pattr.max_mtu);
          info.active_speed = pattr.active_speed;
          info.active_width = pattr.active_width;
          info.link_layer = pattr.link_layer;
          info.link_layer_name = link_layer_str(pattr.link_layer);
          info.max_msg_sz = pattr.max_msg_sz;
          info.est_gbps = estimate_port_gbps(pattr);
        } else {
          info.state_name = "ERROR";
          info.link_layer_name = "UNSPECIFIED";
        }
        ibv_gid gid{};
        if (p_query_gid && p_query_gid(ctx, 1, 0, &gid) == 0) {
          info.gid = format_gid_hex(gid);
        } else {
          info.gid = "0000:0000:0000:0000:0000:0000:0000:0000";
        }
        p_close(ctx);
        ports.push_back(std::move(info));
      }
      p_free_list(dev_list);
    } else if (dev_list) {
      p_free_list(dev_list);
    }
  }
  if (owned_lib) {
    dlclose(lib);
  }

  std::sort(ports.begin(), ports.end(), [](const ProbedPortInfo& a, const ProbedPortInfo& b) {
    return a.name < b.name;
  });

  int active_count = 0;
  double aggregate_gbps = 0.0;
  for (const auto& p : ports) {
    if (p.active) {
      active_count++;
      aggregate_gbps += p.est_gbps;
    }
  }

  std::ostringstream oss;
  oss << "{\"librdma_available\":" << (available ? "true" : "false")
      << ",\"port_count\":" << ports.size()
      << ",\"active_count\":" << active_count
      << ",\"aggregate_gbps\":" << aggregate_gbps
      << ",\"ports\":[";
  for (size_t i = 0; i < ports.size(); ++i) {
    const auto& p = ports[i];
    if (i > 0) oss << ",";
    oss << "{\"name\":\"" << json_escape(p.name) << "\""
        << ",\"state\":\"" << p.state_name << "\""
        << ",\"state_code\":" << p.state_code
        << ",\"active\":" << (p.active ? "true" : "false")
        << ",\"lid\":" << p.lid
        << ",\"active_mtu\":" << p.active_mtu
        << ",\"max_mtu\":" << p.max_mtu
        << ",\"active_speed\":" << static_cast<int>(p.active_speed)
        << ",\"active_width\":" << static_cast<int>(p.active_width)
        << ",\"link_layer\":\"" << p.link_layer_name << "\""
        << ",\"max_msg_sz\":" << p.max_msg_sz
        << ",\"est_gbps\":" << p.est_gbps
        << ",\"gid\":\"" << p.gid << "\"}";
  }
  oss << "]}";
  return oss.str();
}

// ============================================================================
// v5.0 Phase 4.1: Multi-Rail Peer Link & Generalized N-Node SiliconMeshGroupImpl
// ============================================================================

struct PeerLink {
  int peer_rank{-1};
  int num_rails{0};
  std::vector<std::string> device_names;
  std::vector<jaccl::Connection> conns;
  Rail rails[MAX_RAILS];
  ibv_mr* ring_mrs[MAX_RAILS]{nullptr, nullptr, nullptr, nullptr};
  uint64_t put_rr{0};

  ~PeerLink() {
    cleanup();
  }

  void cleanup_ring_mrs() {
    for (int r = 0; r < MAX_RAILS; ++r) {
      if (ring_mrs[r]) {
        jaccl::ibv().dereg_mr(ring_mrs[r]);
        ring_mrs[r] = nullptr;
      }
    }
  }

  void cleanup() {
    for (int r = 0; r < num_rails; ++r) {
      if (rails[r].conn && rails[r].pending_sends > 0) {
        try {
          rails[r].drain_sends(0);
        } catch (...) {
        }
      }
    }
    cleanup_ring_mrs();
    for (int r = 0; r < num_rails; ++r) {
      rails[r].cleanup();
    }
  }

  void drain_sends() {
    for (int r = 0; r < num_rails; ++r) {
      if (rails[r].pending_sends > 0) {
        rails[r].drain_sends(0);
      }
    }
  }

  void send_bytes(const void* in_ptr, size_t n_bytes, size_t chunk_bytes) {
    if (n_bytes == 0) return;
    drain_sends();
    const char* src = static_cast<const char*>(in_ptr);
    Rail& rail = rails[0];
    size_t off = 0;
    int in_flight = 0;
    ibv_wc wcs[16];
    const size_t eff_chunk = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    while (off < n_bytes || in_flight > 0) {
      while (off < n_bytes && in_flight < SEND_SLOTS) {
        size_t len = std::min(eff_chunk, n_bytes - off);
        uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
        std::memcpy(rail.send_ptr(sslot), src + off, len);
        rail.post_send_slot(sslot, static_cast<uint32_t>(len));
        off += len;
        in_flight++;
      }
      int n = rail.poll_cq(wcs, 16);
      for (int i = 0; i < n; ++i) {
        if (is_rdma_write_wr(wcs[i].wr_id)) {
          rail.completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
        } else if (!is_recv_wr(wcs[i].wr_id)) {
          in_flight--;
        }
      }
    }
  }

  void recv_bytes(void* out_ptr, size_t n_bytes, size_t chunk_bytes) {
    if (n_bytes == 0) return;
    drain_sends();
    char* dst = static_cast<char*>(out_ptr);
    Rail& rail = rails[0];
    size_t post_off = 0;
    size_t done_off = 0;
    int in_flight = 0;
    ibv_wc wcs[16];
    const size_t eff_chunk = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    while (done_off < n_bytes) {
      while (post_off < n_bytes && in_flight < RECV_RING_SLOTS) {
        size_t len = std::min(eff_chunk, n_bytes - post_off);
        uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
        rail.post_recv_slot(rslot, static_cast<uint32_t>(len));
        post_off += len;
        in_flight++;
      }
      int n = rail.poll_cq(wcs, 16);
      for (int i = 0; i < n; ++i) {
        if (is_recv_wr(wcs[i].wr_id)) {
          uint32_t rslot = wr_slot(wcs[i].wr_id);
          size_t len = std::min(eff_chunk, n_bytes - done_off);
          std::memcpy(dst + done_off, rail.recv_ptr(rslot), len);
          done_off += len;
          in_flight--;
        } else if (is_rdma_write_wr(wcs[i].wr_id)) {
          rail.completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
        }
      }
    }
  }

  void exchange_bytes(
      const char* src,
      char* dst,
      size_t n_bytes,
      size_t regime1_max,
      size_t chunk_bytes) {
    if (n_bytes == 0) return;
    drain_sends();
    if (n_bytes <= regime1_max || num_rails == 1) {
      if (n_bytes <= MAX_SLOT_BYTES) {
        Rail& rail = rails[0];
        uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
        rail.post_recv_slot(rslot, static_cast<uint32_t>(n_bytes));
        uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
        std::memcpy(rail.send_ptr(sslot), src, n_bytes);
        rail.post_send_slot(sslot, static_cast<uint32_t>(n_bytes));

        bool recv_done = false;
        bool send_done = false;
        uint32_t got_slot = 0;
        ibv_wc wcs[16];
        while (!recv_done || !send_done) {
          int n = rail.poll_cq(wcs, 16);
          for (int i = 0; i < n; ++i) {
            if (is_recv_wr(wcs[i].wr_id)) {
              got_slot = wr_slot(wcs[i].wr_id);
              std::memcpy(dst, rail.recv_ptr(got_slot), n_bytes);
              recv_done = true;
            } else if (is_rdma_write_wr(wcs[i].wr_id)) {
              rail.completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
            } else {
              send_done = true;
            }
          }
        }
        return;
      }
    }

    // Multi-rail pipelined streaming exchange across all bonded rails to this peer.
    size_t slice_off[MAX_RAILS] = {0, 0, 0, 0};
    size_t slice_len[MAX_RAILS] = {0, 0, 0, 0};
    int active_rails = 0;
    size_t cur = 0;
    size_t base = ((n_bytes + num_rails - 1) / num_rails + 63) & ~size_t(63);
    for (int r = 0; r < num_rails; ++r) {
      if (cur >= n_bytes) break;
      size_t cnt = (r == num_rails - 1) ? (n_bytes - cur) : std::min(base, n_bytes - cur);
      slice_off[r] = cur;
      slice_len[r] = cnt;
      cur += cnt;
      active_rails++;
    }
    const size_t eff_chunk = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    auto worker = [&](size_t r_idx) {
      int r = static_cast<int>(r_idx);
      Rail& rail = rails[r];
      size_t off0 = slice_off[r];
      size_t total = slice_len[r];
      if (total == 0) return;
      size_t s_off = 0, r_post = 0, r_done = 0;
      int s_inflight = 0, r_inflight = 0;
      ibv_wc wcs[16];
      while (r_post < total && r_inflight < RECV_RING_SLOTS) {
        size_t len = std::min(eff_chunk, total - r_post);
        uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
        rail.post_recv_slot(rslot, static_cast<uint32_t>(len));
        r_post += len;
        r_inflight++;
      }
      while (s_off < total && s_inflight < SEND_SLOTS) {
        size_t len = std::min(eff_chunk, total - s_off);
        uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
        std::memcpy(rail.send_ptr(sslot), src + off0 + s_off, len);
        rail.post_send_slot(sslot, static_cast<uint32_t>(len));
        s_off += len;
        s_inflight++;
      }
      while (r_done < total || s_inflight > 0) {
        int n = rail.poll_cq(wcs, 16);
        for (int i = 0; i < n; ++i) {
          if (is_recv_wr(wcs[i].wr_id)) {
            uint32_t rslot = wr_slot(wcs[i].wr_id);
            size_t len = std::min(eff_chunk, total - r_done);
            std::memcpy(dst + off0 + r_done, rail.recv_ptr(rslot), len);
            r_done += len;
            r_inflight--;
            if (r_post < total) {
              size_t next_len = std::min(eff_chunk, total - r_post);
              rail.post_recv_slot(rslot, static_cast<uint32_t>(next_len));
              r_post += next_len;
              r_inflight++;
            }
          } else if (is_rdma_write_wr(wcs[i].wr_id)) {
            rail.completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
          } else {
            s_inflight--;
            if (s_off < total) {
              size_t len = std::min(eff_chunk, total - s_off);
              uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
              std::memcpy(rail.send_ptr(sslot), src + off0 + s_off, len);
              rail.post_send_slot(sslot, static_cast<uint32_t>(len));
              s_off += len;
              s_inflight++;
            }
          }
        }
      }
    };
    if (active_rails <= 1) {
      worker(0);
    } else {
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      dispatch_apply(static_cast<size_t>(active_rails), q, ^(size_t r_idx) { worker(r_idx); });
    }
  }

  void all_reduce_pair(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      Dtype dtype,
      ReduceKind kind,
      size_t regime1_max,
      size_t chunk_bytes) {
    if (n_elems == 0) return;
    const size_t elem_size = dtype.size();
    const size_t n_bytes = n_elems * elem_size;
    drain_sends();

    if ((n_bytes <= regime1_max || num_rails == 1) && n_bytes <= MAX_SLOT_BYTES) {
      Rail& rail = rails[0];
      uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
      rail.post_recv_slot(rslot, static_cast<uint32_t>(n_bytes));
      uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
      std::memcpy(rail.send_ptr(sslot), in_ptr, n_bytes);
      rail.post_send_slot(sslot, static_cast<uint32_t>(n_bytes));

      bool recv_done = false;
      bool send_done = false;
      uint32_t got_slot = 0;
      ibv_wc wcs[16];
      while (!recv_done) {
        int n = rail.poll_cq(wcs, 16);
        for (int i = 0; i < n; ++i) {
          if (is_recv_wr(wcs[i].wr_id)) {
            got_slot = wr_slot(wcs[i].wr_id);
            recv_done = true;
          } else if (is_rdma_write_wr(wcs[i].wr_id)) {
            rail.completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
          } else {
            send_done = true;
          }
        }
      }
      reduce_slice(in_ptr, rail.recv_ptr(got_slot), out_ptr, n_elems, dtype, kind);
      while (!send_done) {
        int n = rail.poll_cq(wcs, 16);
        for (int i = 0; i < n; ++i) {
          if (is_rdma_write_wr(wcs[i].wr_id)) {
            rail.completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
          } else if (!is_recv_wr(wcs[i].wr_id)) {
            send_done = true;
          }
        }
      }
      return;
    }

    // Multi-rail pipelined streaming all-reduce across all bonded rails to this peer.
    const char* in_bytes = static_cast<const char*>(in_ptr);
    char* out_bytes = static_cast<char*>(out_ptr);
    const size_t align_elems = std::max<size_t>(1, 64 / elem_size);
    size_t slice_off[MAX_RAILS] = {0, 0, 0, 0};
    size_t slice_elems[MAX_RAILS] = {0, 0, 0, 0};
    int active_rails = 0;
    size_t cur = 0;
    size_t base_slice = (n_elems + num_rails - 1) / num_rails;
    base_slice = ((base_slice + align_elems - 1) / align_elems) * align_elems;
    for (int r = 0; r < num_rails; ++r) {
      if (cur >= n_elems) break;
      size_t cnt = (r == num_rails - 1) ? (n_elems - cur) : std::min(base_slice, n_elems - cur);
      slice_off[r] = cur;
      slice_elems[r] = cnt;
      cur += cnt;
      active_rails++;
    }
    const size_t eff_chunk = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    const size_t chunk_elems = std::max<size_t>(align_elems, eff_chunk / elem_size);

    std::atomic<bool> had_error{false};
    std::string error_msg;
    std::mutex err_mu;

    auto worker = [&](size_t r_idx) {
      int r = static_cast<int>(r_idx);
      Rail& rail = rails[r];
      const size_t my_off = slice_off[r];
      const size_t my_elems = slice_elems[r];
      if (my_elems == 0) return;

      size_t send_elem_off = 0, recv_post_off = 0, recv_done_off = 0;
      int s_inflight = 0, r_inflight = 0;
      ibv_wc wcs[16];
      try {
        while (recv_post_off < my_elems && r_inflight < RECV_RING_SLOTS) {
          size_t elems = std::min(chunk_elems, my_elems - recv_post_off);
          uint32_t rslot = rail.recv_post_idx++ & RECV_RING_MASK;
          rail.post_recv_slot(rslot, static_cast<uint32_t>(elems * elem_size));
          recv_post_off += elems;
          r_inflight++;
        }
        while (send_elem_off < my_elems && s_inflight < SEND_SLOTS) {
          size_t elems = std::min(chunk_elems, my_elems - send_elem_off);
          size_t byte_off = (my_off + send_elem_off) * elem_size;
          uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
          std::memcpy(rail.send_ptr(sslot), in_bytes + byte_off, elems * elem_size);
          rail.post_send_slot(sslot, static_cast<uint32_t>(elems * elem_size));
          send_elem_off += elems;
          s_inflight++;
        }
        while (recv_done_off < my_elems || s_inflight > 0) {
          int n = rail.poll_cq(wcs, 16);
          for (int i = 0; i < n; ++i) {
            if (is_recv_wr(wcs[i].wr_id)) {
              uint32_t rslot = wr_slot(wcs[i].wr_id);
              size_t elems = std::min(chunk_elems, my_elems - recv_done_off);
              size_t byte_off = (my_off + recv_done_off) * elem_size;
              reduce_slice(
                  in_bytes + byte_off,
                  rail.recv_ptr(rslot),
                  out_bytes + byte_off,
                  elems,
                  dtype,
                  kind);
              recv_done_off += elems;
              r_inflight--;
              if (recv_post_off < my_elems) {
                size_t next_elems = std::min(chunk_elems, my_elems - recv_post_off);
                rail.post_recv_slot(rslot, static_cast<uint32_t>(next_elems * elem_size));
                recv_post_off += next_elems;
                r_inflight++;
              }
            } else if (is_rdma_write_wr(wcs[i].wr_id)) {
              rail.completed_rdma_writes.push_back(wr_rdma_ticket(wcs[i].wr_id));
            } else {
              s_inflight--;
              if (send_elem_off < my_elems) {
                size_t elems = std::min(chunk_elems, my_elems - send_elem_off);
                size_t byte_off = (my_off + send_elem_off) * elem_size;
                uint32_t sslot = rail.send_cursor++ & SEND_SLOTS_MASK;
                std::memcpy(rail.send_ptr(sslot), in_bytes + byte_off, elems * elem_size);
                rail.post_send_slot(sslot, static_cast<uint32_t>(elems * elem_size));
                send_elem_off += elems;
                s_inflight++;
              }
            }
          }
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!had_error.exchange(true)) error_msg = e.what();
      }
    };

    if (active_rails <= 1) {
      worker(0);
    } else {
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      dispatch_apply(static_cast<size_t>(active_rails), q, ^(size_t r_idx) { worker(r_idx); });
    }
    if (had_error.load()) {
      throw std::runtime_error(error_msg);
    }
  }
};

class SiliconMeshGroupImpl : public SiliconRDMABaseGroup {
 public:
  SiliconMeshGroupImpl(int rank, int world_size, const std::string& mesh_json_str)
      : rank_(rank), size_(world_size) {
    if (size_ < 1 || size_ > MAX_MESH_NODES) {
      throw std::runtime_error(
          "[silicon_rdma] Invalid mesh world_size=" + std::to_string(size_));
    }
    if (rank_ < 0 || rank_ >= size_) {
      throw std::runtime_error(
          "[silicon_rdma] Invalid mesh rank=" + std::to_string(rank_));
    }

    JsonVal cfg;
    if (!mesh_json_str.empty()) {
      MiniJsonParser parser(mesh_json_str.c_str());
      if (!parser.parse(cfg) || cfg.type != JsonVal::Type::Object) {
        throw std::runtime_error("[silicon_rdma] Failed to parse mesh_json");
      }
    } else {
      cfg.type = JsonVal::Type::Object;
    }

    if (const auto* lb = cfg.get("loopback"); lb && lb->type == JsonVal::Type::Bool) {
      loopback_ = lb->b;
    }
    if (const auto* topo = cfg.get("topology"); topo && topo->type == JsonVal::Type::String) {
      topology_ = topo->str;
    }
    if (const auto* coord = cfg.get("coordinator");
        coord && coord->type == JsonVal::Type::String) {
      coordinator_ = coord->str;
    }
    if (coordinator_.empty()) {
      const char* env = std::getenv("MLX_JACCL_COORDINATOR");
      if (!env || !env[0]) env = std::getenv("JACCL_COORDINATOR");
      if (env && env[0]) coordinator_ = env;
    }

    // Parse per-peer device assignments either from "peers" or "rdma_matrix".
    std::unordered_map<int, std::vector<std::string>> peer_devices;
    if (const auto* peers_v = cfg.get("peers"); peers_v && peers_v->type == JsonVal::Type::Array) {
      for (const auto& entry : peers_v->arr) {
        if (entry.type != JsonVal::Type::Object) continue;
        const auto* r_v = entry.get("rank");
        const auto* d_v = entry.get("devices");
        if (!r_v || r_v->type != JsonVal::Type::Number) continue;
        int pr = static_cast<int>(r_v->num);
        if (pr < 0 || pr >= size_ || pr == rank_) continue;
        std::vector<std::string> devs;
        if (d_v && d_v->type == JsonVal::Type::Array) {
          for (const auto& ds : d_v->arr) {
            if (ds.type == JsonVal::Type::String && !ds.str.empty()) {
              devs.push_back(ds.str);
            }
          }
        }
        if (!devs.empty()) {
          if (devs.size() > static_cast<size_t>(MAX_RAILS)) {
            devs.resize(MAX_RAILS);
          }
          peer_devices[pr] = std::move(devs);
        }
      }
    } else if (const auto* mat = cfg.get("rdma_matrix");
               mat && mat->type == JsonVal::Type::Array &&
               static_cast<int>(mat->arr.size()) > rank_) {
      const auto& row = mat->arr[static_cast<size_t>(rank_)];
      if (row.type == JsonVal::Type::Array) {
        for (int pr = 0; pr < static_cast<int>(row.arr.size()) && pr < size_; ++pr) {
          if (pr == rank_) continue;
          const auto& cell = row.arr[static_cast<size_t>(pr)];
          std::vector<std::string> devs;
          if (cell.type == JsonVal::Type::String && !cell.str.empty()) {
            devs.push_back(cell.str);
          } else if (cell.type == JsonVal::Type::Array) {
            for (const auto& ds : cell.arr) {
              if (ds.type == JsonVal::Type::String && !ds.str.empty()) {
                devs.push_back(ds.str);
              }
            }
          }
          if (!devs.empty()) {
            if (devs.size() > static_cast<size_t>(MAX_RAILS)) devs.resize(MAX_RAILS);
            peer_devices[pr] = std::move(devs);
          }
        }
      }
    }

    // Parse optional explicit tiers [[a,b],[c,d]] and cross_tier_pairs [[a,c],[b,d]].
    if (const auto* tiers_v = cfg.get("tiers"); tiers_v && tiers_v->type == JsonVal::Type::Array) {
      for (const auto& t : tiers_v->arr) {
        if (t.type != JsonVal::Type::Array) continue;
        std::vector<int> group;
        for (const auto& rv : t.arr) {
          if (rv.type == JsonVal::Type::Number) group.push_back(static_cast<int>(rv.num));
        }
        if (!group.empty()) tiers_.push_back(std::move(group));
      }
    }
    if (const auto* ctp = cfg.get("cross_tier_pairs");
        ctp && ctp->type == JsonVal::Type::Array) {
      for (const auto& p : ctp->arr) {
        if (p.type == JsonVal::Type::Array && p.arr.size() == 2 &&
            p.arr[0].type == JsonVal::Type::Number && p.arr[1].type == JsonVal::Type::Number) {
          cross_tier_pairs_.push_back(
              {static_cast<int>(p.arr[0].num), static_cast<int>(p.arr[1].num)});
        }
      }
    }

    // Build global adjacency matrix (size_ x size_).
    adj_.assign(static_cast<size_t>(size_), std::vector<bool>(static_cast<size_t>(size_), false));
    uint32_t local_neighbor_mask = 0;
    for (const auto& [pr, devs] : peer_devices) {
      adj_[static_cast<size_t>(rank_)][static_cast<size_t>(pr)] = true;
      adj_[static_cast<size_t>(pr)][static_cast<size_t>(rank_)] = true;
      local_neighbor_mask |= (1u << pr);
      total_rails_ += static_cast<int>(devs.size());
    }
    if (const auto* adj_v = cfg.get("adjacency");
        adj_v && adj_v->type == JsonVal::Type::Array) {
      for (const auto& e : adj_v->arr) {
        if (e.type == JsonVal::Type::Array && e.arr.size() == 2 &&
            e.arr[0].type == JsonVal::Type::Number && e.arr[1].type == JsonVal::Type::Number) {
          int u = static_cast<int>(e.arr[0].num);
          int v = static_cast<int>(e.arr[1].num);
          if (u >= 0 && u < size_ && v >= 0 && v < size_ && u != v) {
            adj_[static_cast<size_t>(u)][static_cast<size_t>(v)] = true;
            adj_[static_cast<size_t>(v)][static_cast<size_t>(u)] = true;
          }
        }
      }
    }

    if (loopback_ || size_ == 1) {
      // Loopback / single-node mode: synthesize connected adjacency if none given.
      if (total_rails_ == 0 && size_ > 1) {
        for (int u = 0; u < size_; ++u) {
          for (int v = u + 1; v < size_; ++v) {
            adj_[static_cast<size_t>(u)][static_cast<size_t>(v)] = true;
            adj_[static_cast<size_t>(v)][static_cast<size_t>(u)] = true;
          }
        }
        total_rails_ = size_ - 1;
      }
      build_collective_schedule();
      return;
    }

    if (coordinator_.empty()) {
      throw std::runtime_error(
          "[silicon_rdma] mesh_json missing coordinator and MLX_JACCL_COORDINATOR unset");
    }

    // 1. Open all local peer RDMA connections & create QPs.
    std::vector<jaccl::Destination> local_dests(static_cast<size_t>(size_ * MAX_RAILS));
    std::memset(
        local_dests.data(), 0, local_dests.size() * sizeof(jaccl::Destination));

    for (const auto& [pr, devs] : peer_devices) {
      auto link = std::make_unique<PeerLink>();
      link->peer_rank = pr;
      link->num_rails = static_cast<int>(devs.size());
      link->device_names = devs;
      link->conns = jaccl::create_connections(devs);
      for (int r = 0; r < link->num_rails; ++r) {
        link->conns[r].allocate_protection_domain();
        link->conns[r].create_completion_queue(CQ_DEPTH);
        link->conns[r].create_queue_pair();
        link->conns[r].queue_pair_init();
        try_enable_qp_remote_access(link->conns[r].queue_pair);
        local_dests[static_cast<size_t>(pr * MAX_RAILS + r)] = link->conns[r].info();
      }
      peers_[pr] = std::move(link);
    }

    // 2. Exchange global neighbor masks + QP Destinations over TCP side channel.
    auto tcp_ag = std::make_shared<jaccl::TCPAllGather>(rank_, size_, coordinator_.c_str());
    jaccl::SideChannel sc(
        rank_,
        size_,
        [tcp_ag](const char* src, char* dst, size_t n) { (*tcp_ag)(src, dst, n); });

    auto all_masks = sc.all_gather<uint32_t>(local_neighbor_mask);
    for (int u = 0; u < size_; ++u) {
      for (int v = 0; v < size_; ++v) {
        if ((all_masks[static_cast<size_t>(u)] & (1u << v)) != 0) {
          adj_[static_cast<size_t>(u)][static_cast<size_t>(v)] = true;
          adj_[static_cast<size_t>(v)][static_cast<size_t>(u)] = true;
        }
      }
    }

    auto all_dests = sc.all_gather(local_dests);

    // 3. Transition every peer QP to RTR -> RTS and allocate DMA rings.
    for (auto& [pr, link] : peers_) {
      for (int r = 0; r < link->num_rails; ++r) {
        const auto& remote_dst =
            all_dests[static_cast<size_t>(pr)][static_cast<size_t>(rank_ * MAX_RAILS + r)];
        link->conns[r].queue_pair_rtr(remote_dst);
        link->conns[r].queue_pair_rts();
        link->rails[r].id = r;
        link->rails[r].device_name = link->device_names[static_cast<size_t>(r)];
        link->rails[r].conn = &link->conns[r];
        link->rails[r].init_rings();
      }
    }

    // 4. Compute deterministic collective schedule across all ranks & barrier!
    build_collective_schedule();
    sc.barrier();
  }

  ~SiliconMeshGroupImpl() override {
    cleanup_ring_mr();
    peers_.clear();
  }

  Stream communication_stream(StreamOrDevice s = {}) override {
    if (std::holds_alternative<std::monostate>(s)) {
      return mlx::core::default_stream(Device::cpu);
    }
    auto st = mlx::core::to_stream(s, Device::cpu);
    if (st.device == Device::cpu) return st;
    return mlx::core::default_stream(Device::cpu);
  }

  int rank() override { return rank_; }
  int size() override { return size_; }
  int num_rails() const override { return total_rails_; }

  std::shared_ptr<GroupImpl> split(int /*color*/, int /*key*/) override {
    throw std::runtime_error("[silicon_rdma] split() not implemented for mesh group");
  }

  void configure(
      size_t regime1_max_bytes,
      size_t regime2_max_bytes,
      size_t chunk_bytes,
      int zero_copy) override {
    regime1_max_bytes_ = regime1_max_bytes;
    regime2_max_bytes_ = std::max(regime2_max_bytes, regime1_max_bytes);
    chunk_bytes_ = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    zero_copy_enabled_ = (zero_copy != 0);
  }

  // MLX Collectives
  void all_sum(const array& input, array& output, Stream stream) override {
    dispatch_all_reduce(input, output, stream, ReduceKind::Sum);
  }
  void all_max(const array& input, array& output, Stream stream) override {
    dispatch_all_reduce(input, output, stream, ReduceKind::Max);
  }
  void all_min(const array& input, array& output, Stream stream) override {
    dispatch_all_reduce(input, output, stream, ReduceKind::Min);
  }
  void all_gather(const array& input, array& output, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.set_output_array(output);
    encoder.dispatch([this,
                      in_ptr = input.data<void>(),
                      out_ptr = output.data<void>(),
                      n_bytes = input.nbytes()]() {
      this->all_gather_sync(in_ptr, out_ptr, n_bytes);
    });
  }
  void sum_scatter(const array& input, array& output, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.set_output_array(output);
    encoder.dispatch([this,
                      in_ptr = input.data<void>(),
                      out_ptr = output.data<void>(),
                      total_elems = input.size(),
                      part_elems = output.size(),
                      dtype = input.dtype()]() {
      std::vector<char> full(total_elems * dtype.size());
      this->all_reduce_sync(in_ptr, full.data(), total_elems, dtype, ReduceKind::Sum);
      const size_t part_bytes = part_elems * dtype.size();
      std::memcpy(out_ptr, full.data() + static_cast<size_t>(rank_) * part_bytes, part_bytes);
    });
  }
  void send(const array& input, int dst, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.dispatch([this, in_ptr = input.data<void>(), n_bytes = input.nbytes(), dst]() {
      if (dst == rank_ || loopback_) return;
      auto it = peers_.find(dst);
      if (it == peers_.end()) {
        throw std::runtime_error("[silicon_rdma] send: no direct RDMA link to peer " + std::to_string(dst));
      }
      it->second->send_bytes(in_ptr, n_bytes, chunk_bytes_);
    });
  }
  void recv(array& out, int src, Stream stream) override {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_output_array(out);
    encoder.dispatch([this, out_ptr = out.data<void>(), n_bytes = out.nbytes(), src]() {
      if (src == rank_ || loopback_) return;
      auto it = peers_.find(src);
      if (it == peers_.end()) {
        throw std::runtime_error("[silicon_rdma] recv: no direct RDMA link from peer " + std::to_string(src));
      }
      it->second->recv_bytes(out_ptr, n_bytes, chunk_bytes_);
    });
  }

  // Synchronous Mesh Collectives
  void all_reduce_sync(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      Dtype dtype,
      ReduceKind kind,
      void* /*in_buf_raw*/ = nullptr,
      size_t /*in_buf_size*/ = 0) override {
    if (n_elems == 0) return;
    const size_t n_bytes = n_elems * dtype.size();

    if (loopback_ || size_ == 1) {
      if (in_ptr != out_ptr) std::memcpy(out_ptr, in_ptr, n_bytes);
      return;
    }

    if (size_ == 2) {
      int peer = 1 - rank_;
      auto it = peers_.find(peer);
      if (it == peers_.end()) {
        throw std::runtime_error("[silicon_rdma] 2N mesh missing peer link");
      }
      it->second->all_reduce_pair(
          in_ptr, out_ptr, n_elems, dtype, kind, regime1_max_bytes_, chunk_bytes_);
      return;
    }

    // 1. Hierarchical 2-Step 4N All-Sum (concurrent intra-tier + cross-tier!)
    if (use_hierarchical_4n_) {
      ensure_scratch(n_bytes);
      // Step 1: Intra-tier pair reduce (tier 0: a<->b || tier 1: c<->d simultaneously)
      peers_.at(intra_peer_)->all_reduce_pair(
          in_ptr, scratch_.data(), n_elems, dtype, kind, regime1_max_bytes_, chunk_bytes_);
      // Step 2: Cross-tier reduce (+ optional parallel intra-tier broadcast if 1 bridge)
      if (dual_cross_tier_) {
        peers_.at(cross_peer_)->all_reduce_pair(
            scratch_.data(), out_ptr, n_elems, dtype, kind, regime1_max_bytes_, chunk_bytes_);
      } else {
        if (cross_peer_ >= 0) {
          peers_.at(cross_peer_)->all_reduce_pair(
              scratch_.data(), out_ptr, n_elems, dtype, kind, regime1_max_bytes_, chunk_bytes_);
          peers_.at(intra_peer_)->send_bytes(out_ptr, n_bytes, chunk_bytes_);
        } else {
          peers_.at(intra_peer_)->recv_bytes(out_ptr, n_bytes, chunk_bytes_);
        }
      }
      return;
    }

    // 2. Ring Reduce-Scatter + All-Gather for large payloads on ring topologies
    if (has_ring_ && topology_ == "ring" && n_bytes >= 64 * 1024 &&
        n_elems >= static_cast<size_t>(size_)) {
      all_reduce_ring(in_ptr, out_ptr, n_elems, dtype, kind);
      return;
    }

    // 3. Spanning-Tree Fallback (works for ANY connected 2N/3N/4N..16N cable graph)
    all_reduce_tree(in_ptr, out_ptr, n_elems, dtype, kind);
  }

  void all_gather_sync(const void* in_ptr, void* out_ptr, size_t n_bytes) override {
    if (n_bytes == 0) return;
    char* out_c = static_cast<char*>(out_ptr);
    if (loopback_ || size_ == 1) {
      std::memcpy(out_c + static_cast<size_t>(rank_) * n_bytes, in_ptr, n_bytes);
      return;
    }
    // Zero-init all slots, place own slice, then reduce-up + broadcast-down over spanning tree
    // using slot-presence propagation (each subtree gathers its descendants' slices).
    const size_t total_bytes = static_cast<size_t>(size_) * n_bytes;
    std::memset(out_c, 0, total_bytes);
    std::memcpy(out_c + static_cast<size_t>(rank_) * n_bytes, in_ptr, n_bytes);

    // Gather up to root (rank 0) along BFS spanning tree
    std::vector<char> child_buf(total_bytes);
    for (int child : tree_children_) {
      peers_.at(child)->recv_bytes(child_buf.data(), total_bytes, chunk_bytes_);
      for (int r : subtree_ranks_[static_cast<size_t>(child)]) {
        std::memcpy(
            out_c + static_cast<size_t>(r) * n_bytes,
            child_buf.data() + static_cast<size_t>(r) * n_bytes,
            n_bytes);
      }
    }
    if (tree_parent_ >= 0) {
      peers_.at(tree_parent_)->send_bytes(out_c, total_bytes, chunk_bytes_);
      peers_.at(tree_parent_)->recv_bytes(out_c, total_bytes, chunk_bytes_);
    }
    for (int child : tree_children_) {
      peers_.at(child)->send_bytes(out_c, total_bytes, chunk_bytes_);
    }
  }

  void barrier_sync() override {
    if (loopback_ || size_ <= 1) return;
    int32_t tok = 1;
    int32_t out = 0;
    all_reduce_sync(&tok, &out, 1, mlx::core::int32, ReduceKind::Sum);
  }

  // ==========================================================================
  // One-Sided IBV_WR_RDMA_WRITE Ring-Buffer API
  // ==========================================================================

  int register_ring_mr(void* addr, size_t bytes) override {
    if (!addr || bytes == 0) return -1;
    std::lock_guard<std::mutex> lk(ring_mu_);
    cleanup_ring_mr_locked();
    ring_base_ = static_cast<char*>(addr);
    ring_bytes_ = bytes;

    if (loopback_) {
      loopback_rkeys_.clear();
      for (int p = 0; p < size_; ++p) {
        if (p == rank_) continue;
        loopback_rkeys_[p] = 0x51C00000u | (static_cast<uint32_t>(rank_) << 8) |
                             static_cast<uint32_t>(p);
      }
      return 0;
    }

    for (auto& [pr, link] : peers_) {
      for (int r = 0; r < link->num_rails; ++r) {
        link->ring_mrs[r] = register_ring_mr_on_pd(
            link->conns[r].protection_domain, addr, bytes);
        if (!link->ring_mrs[r]) {
          cleanup_ring_mr_locked();
          return -2;
        }
      }
    }
    return 0;
  }

  uint32_t get_mr_rkey(int peer_rank) const override {
    std::lock_guard<std::mutex> lk(ring_mu_);
    if (!ring_base_) return 0;
    if (loopback_) {
      int target = peer_rank;
      if (target < 0) target = (rank_ == 0 && size_ > 1) ? 1 : 0;
      auto it = loopback_rkeys_.find(target);
      return (it != loopback_rkeys_.end()) ? it->second : 0;
    }
    if (peer_rank < 0) {
      if (peers_.empty()) return 0;
      const auto& first = peers_.begin()->second;
      return first->ring_mrs[0] ? first->ring_mrs[0]->rkey : 0;
    }
    auto it = peers_.find(peer_rank);
    if (it == peers_.end() || !it->second->ring_mrs[0]) return 0;
    return it->second->ring_mrs[0]->rkey;
  }

  int64_t put_async(
      int peer_rank,
      size_t local_off,
      uint64_t remote_addr,
      uint32_t remote_rkey,
      size_t bytes) override {
    if (peer_rank < 0 || peer_rank >= size_ || peer_rank == rank_) return -1;
    if (bytes == 0 || remote_addr == 0 || remote_rkey == 0) return -2;
    std::lock_guard<std::mutex> lk(ring_mu_);
    if (!ring_base_ || local_off + bytes > ring_bytes_) return -3;

    if (loopback_) {
      // Local loopback verification: perform direct zero-copy memory write into remote_addr.
      std::memcpy(
          reinterpret_cast<void*>(static_cast<uintptr_t>(remote_addr)),
          ring_base_ + local_off,
          bytes);
      int64_t ticket = next_put_ticket_++;
      loopback_pending_tickets_[ticket] = true;
      return ticket;
    }

    auto it = peers_.find(peer_rank);
    if (it == peers_.end()) return -4;
    PeerLink* link = it->second.get();
    if (link->num_rails <= 0 || !link->ring_mrs[0]) return -5;

    int rail_idx = static_cast<int>(link->put_rr++ % static_cast<uint64_t>(link->num_rails));
    if (!link->ring_mrs[rail_idx]) rail_idx = 0;

    int64_t ticket = next_put_ticket_++;
    link->rails[rail_idx].post_rdma_write(
        ring_base_ + local_off,
        static_cast<uint32_t>(bytes),
        link->ring_mrs[rail_idx]->lkey,
        remote_addr,
        remote_rkey,
        static_cast<uint64_t>(ticket));
    put_ticket_target_[ticket] = {peer_rank, rail_idx};
    return ticket;
  }

  int put_wait(int64_t ticket) override {
    if (ticket <= 0) return -1;
    if (loopback_) {
      std::lock_guard<std::mutex> lk(ring_mu_);
      auto it = loopback_pending_tickets_.find(ticket);
      if (it == loopback_pending_tickets_.end()) return -2;
      loopback_pending_tickets_.erase(it);
      return 0;
    }

    std::pair<int, int> target{-1, -1};
    {
      std::lock_guard<std::mutex> lk(ring_mu_);
      auto it = put_ticket_target_.find(ticket);
      if (it == put_ticket_target_.end()) return -2;
      target = it->second;
      put_ticket_target_.erase(it);
    }
    auto pit = peers_.find(target.first);
    if (pit == peers_.end()) return -3;
    pit->second->rails[target.second].wait_rdma_write(static_cast<uint64_t>(ticket));
    return 0;
  }

 private:
  void dispatch_all_reduce(
      const array& input,
      array& output,
      Stream stream,
      ReduceKind kind) {
    auto& encoder = mlx::core::cpu::get_command_encoder(stream);
    encoder.set_input_array(input);
    encoder.set_output_array(output);
    encoder.dispatch([this,
                      in_ptr = input.data<void>(),
                      out_ptr = output.data<void>(),
                      n_elems = input.size(),
                      dtype = input.dtype(),
                      kind]() {
      this->all_reduce_sync(in_ptr, out_ptr, n_elems, dtype, kind);
    });
  }

  void ensure_scratch(size_t bytes) {
    if (scratch_.size() < bytes) {
      scratch_.resize(bytes);
    }
  }

  void build_collective_schedule() {
    // 1. BFS spanning tree rooted at rank 0 (deterministic across all ranks).
    std::vector<int> parent(static_cast<size_t>(size_), -1);
    std::vector<bool> visited(static_cast<size_t>(size_), false);
    std::vector<std::vector<int>> children(static_cast<size_t>(size_));
    std::deque<int> q;
    visited[0] = true;
    q.push_back(0);
    while (!q.empty()) {
      int u = q.front();
      q.pop_front();
      for (int v = 0; v < size_; ++v) {
        if (adj_[static_cast<size_t>(u)][static_cast<size_t>(v)] && !visited[static_cast<size_t>(v)]) {
          visited[static_cast<size_t>(v)] = true;
          parent[static_cast<size_t>(v)] = u;
          children[static_cast<size_t>(u)].push_back(v);
          q.push_back(v);
        }
      }
    }
    tree_parent_ = parent[static_cast<size_t>(rank_)];
    tree_children_ = children[static_cast<size_t>(rank_)];

    // Precompute subtree rank sets for all_gather.
    subtree_ranks_.assign(static_cast<size_t>(size_), {});
    std::function<void(int)> collect_sub = [&](int u) {
      subtree_ranks_[static_cast<size_t>(u)].push_back(u);
      for (int c : children[static_cast<size_t>(u)]) {
        collect_sub(c);
        for (int r : subtree_ranks_[static_cast<size_t>(c)]) {
          subtree_ranks_[static_cast<size_t>(u)].push_back(r);
        }
      }
    };
    collect_sub(0);

    // 2. Check if canonical ring 0->1->...->(N-1)->0 exists in adj_.
    has_ring_ = (size_ >= 3);
    for (int i = 0; i < size_ && has_ring_; ++i) {
      int nxt = (i + 1) % size_;
      if (!adj_[static_cast<size_t>(i)][static_cast<size_t>(nxt)]) {
        has_ring_ = false;
      }
    }
    if (has_ring_) {
      ring_next_ = (rank_ + 1) % size_;
      ring_prev_ = (rank_ + size_ - 1) % size_;
    }

    // 3. Configure Hierarchical 2-Step 4N Schedule if applicable.
    use_hierarchical_4n_ = false;
    if (size_ == 4 && (topology_ == "hierarchical_4n" || topology_ == "auto" || topology_.empty())) {
      if (tiers_.size() != 2 || tiers_[0].size() != 2 || tiers_[1].size() != 2) {
        tiers_ = {{0, 1}, {2, 3}};
      }
      int t0a = tiers_[0][0], t0b = tiers_[0][1];
      int t1a = tiers_[1][0], t1b = tiers_[1][1];
      bool intra_ok = adj_[static_cast<size_t>(t0a)][static_cast<size_t>(t0b)] &&
                      adj_[static_cast<size_t>(t1a)][static_cast<size_t>(t1b)];
      if (intra_ok) {
        // Identify cross-tier pairs.
        std::vector<std::pair<int, int>> ctp = cross_tier_pairs_;
        if (ctp.empty()) {
          if (adj_[static_cast<size_t>(t0a)][static_cast<size_t>(t1a)]) ctp.push_back({t0a, t1a});
          else if (adj_[static_cast<size_t>(t0a)][static_cast<size_t>(t1b)]) ctp.push_back({t0a, t1b});
          if (adj_[static_cast<size_t>(t0b)][static_cast<size_t>(t1b)] &&
              (ctp.empty() || ctp[0].second != t1b)) {
            ctp.push_back({t0b, t1b});
          } else if (adj_[static_cast<size_t>(t0b)][static_cast<size_t>(t1a)] &&
                     (ctp.empty() || ctp[0].second != t1a)) {
            ctp.push_back({t0b, t1a});
          }
        }
        if (!ctp.empty()) {
          use_hierarchical_4n_ = true;
          if (rank_ == t0a) intra_peer_ = t0b;
          else if (rank_ == t0b) intra_peer_ = t0a;
          else if (rank_ == t1a) intra_peer_ = t1b;
          else intra_peer_ = t1a;

          cross_peer_ = -1;
          for (const auto& [u, v] : ctp) {
            if (rank_ == u) cross_peer_ = v;
            else if (rank_ == v) cross_peer_ = u;
          }
          dual_cross_tier_ = (ctp.size() == 2);
        }
      }
    }
  }

  void all_reduce_tree(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      Dtype dtype,
      ReduceKind kind) {
    const size_t n_bytes = n_elems * dtype.size();
    if (in_ptr != out_ptr) {
      std::memcpy(out_ptr, in_ptr, n_bytes);
    }
    if (!tree_children_.empty()) {
      ensure_scratch(n_bytes);
      for (int child : tree_children_) {
        peers_.at(child)->recv_bytes(scratch_.data(), n_bytes, chunk_bytes_);
        reduce_slice(out_ptr, scratch_.data(), out_ptr, n_elems, dtype, kind);
      }
    }
    if (tree_parent_ >= 0) {
      peers_.at(tree_parent_)->send_bytes(out_ptr, n_bytes, chunk_bytes_);
      peers_.at(tree_parent_)->recv_bytes(out_ptr, n_bytes, chunk_bytes_);
    }
    for (int child : tree_children_) {
      peers_.at(child)->send_bytes(out_ptr, n_bytes, chunk_bytes_);
    }
  }

  void all_reduce_ring(
      const void* in_ptr,
      void* out_ptr,
      size_t n_elems,
      Dtype dtype,
      ReduceKind kind) {
    const size_t elem_size = dtype.size();
    const size_t n_bytes = n_elems * elem_size;
    if (in_ptr != out_ptr) {
      std::memcpy(out_ptr, in_ptr, n_bytes);
    }
    char* out_c = static_cast<char*>(out_ptr);

    std::vector<size_t> seg_off(static_cast<size_t>(size_), 0);
    std::vector<size_t> seg_cnt(static_cast<size_t>(size_), 0);
    size_t base = n_elems / static_cast<size_t>(size_);
    size_t rem = n_elems % static_cast<size_t>(size_);
    size_t cur = 0;
    size_t max_seg_bytes = 0;
    for (int i = 0; i < size_; ++i) {
      seg_off[static_cast<size_t>(i)] = cur;
      seg_cnt[static_cast<size_t>(i)] = base + (static_cast<size_t>(i) < rem ? 1 : 0);
      cur += seg_cnt[static_cast<size_t>(i)];
      max_seg_bytes = std::max(max_seg_bytes, seg_cnt[static_cast<size_t>(i)] * elem_size);
    }
    ensure_scratch(max_seg_bytes);

    // Phase 1: Reduce-Scatter (N-1 steps)
    for (int step = 0; step < size_ - 1; ++step) {
      int send_seg = (rank_ - step + size_) % size_;
      int recv_seg = (rank_ - step - 1 + size_) % size_;
      const char* s_ptr = out_c + seg_off[static_cast<size_t>(send_seg)] * elem_size;
      size_t s_bytes = seg_cnt[static_cast<size_t>(send_seg)] * elem_size;
      char* r_ptr = out_c + seg_off[static_cast<size_t>(recv_seg)] * elem_size;
      size_t r_elems = seg_cnt[static_cast<size_t>(recv_seg)];
      size_t r_bytes = r_elems * elem_size;

      // Avoid deadlock by ordering send/recv by parity or concurrent dispatch.
      std::thread recv_thr([&]() {
        peers_.at(ring_prev_)->recv_bytes(scratch_.data(), r_bytes, chunk_bytes_);
      });
      peers_.at(ring_next_)->send_bytes(s_ptr, s_bytes, chunk_bytes_);
      recv_thr.join();
      reduce_slice(r_ptr, scratch_.data(), r_ptr, r_elems, dtype, kind);
    }

    // Phase 2: All-Gather (N-1 steps)
    for (int step = 0; step < size_ - 1; ++step) {
      int send_seg = (rank_ - step + 1 + size_) % size_;
      int recv_seg = (rank_ - step + size_) % size_;
      const char* s_ptr = out_c + seg_off[static_cast<size_t>(send_seg)] * elem_size;
      size_t s_bytes = seg_cnt[static_cast<size_t>(send_seg)] * elem_size;
      char* r_ptr = out_c + seg_off[static_cast<size_t>(recv_seg)] * elem_size;
      size_t r_bytes = seg_cnt[static_cast<size_t>(recv_seg)] * elem_size;

      std::thread recv_thr([&]() {
        peers_.at(ring_prev_)->recv_bytes(r_ptr, r_bytes, chunk_bytes_);
      });
      peers_.at(ring_next_)->send_bytes(s_ptr, s_bytes, chunk_bytes_);
      recv_thr.join();
    }
  }

  void cleanup_ring_mr_locked() {
    for (auto& [pr, link] : peers_) {
      link->cleanup_ring_mrs();
    }
    ring_base_ = nullptr;
    ring_bytes_ = 0;
    loopback_rkeys_.clear();
    loopback_pending_tickets_.clear();
  }

  void cleanup_ring_mr() {
    std::lock_guard<std::mutex> lk(ring_mu_);
    cleanup_ring_mr_locked();
  }

  int rank_{0};
  int size_{1};
  int total_rails_{0};
  bool loopback_{false};
  std::string topology_{"auto"};
  std::string coordinator_;
  std::vector<std::vector<bool>> adj_;
  std::vector<std::vector<int>> tiers_;
  std::vector<std::pair<int, int>> cross_tier_pairs_;

  // Spanning tree schedule
  int tree_parent_{-1};
  std::vector<int> tree_children_;
  std::vector<std::vector<int>> subtree_ranks_;

  // Ring schedule
  bool has_ring_{false};
  int ring_next_{-1};
  int ring_prev_{-1};

  // Hierarchical 4N schedule
  bool use_hierarchical_4n_{false};
  bool dual_cross_tier_{false};
  int intra_peer_{-1};
  int cross_peer_{-1};

  std::unordered_map<int, std::unique_ptr<PeerLink>> peers_;
  std::vector<char> scratch_;

  size_t regime1_max_bytes_{16 * 1024};
  size_t regime2_max_bytes_{256 * 1024};
  size_t chunk_bytes_{256 * 1024};
  bool zero_copy_enabled_{false};

  mutable std::mutex ring_mu_;
  char* ring_base_{nullptr};
  size_t ring_bytes_{0};
  int64_t next_put_ticket_{1};
  std::unordered_map<int64_t, std::pair<int, int>> put_ticket_target_;
  std::unordered_map<int, uint32_t> loopback_rkeys_;
  std::unordered_map<int64_t, bool> loopback_pending_tickets_;
};

// Local (no network) N-node hierarchical / ring reduction unit-test helper.
static int mesh_reduce_local_impl(
    const void* const* inputs,
    void* output,
    int world_size,
    size_t n_elems,
    int dtype_code,
    int hierarchical) {
  if (!inputs || !output || world_size < 1 || world_size > 64) return -1;
  for (int r = 0; r < world_size; ++r) {
    if (!inputs[r] && n_elems > 0) return -2;
  }
  if (n_elems == 0) return 0;

  Dtype dtype = dtype_from_code(dtype_code);
  const size_t n_bytes = n_elems * dtype.size();

  if (world_size == 1) {
    if (output != inputs[0]) std::memcpy(output, inputs[0], n_bytes);
    return 0;
  }

  auto reduce_pair = [&](const void* a, const void* b, void* dst) {
    if (dtype_code == 1) {
      // Exact 32-wide NEON BF16 RNE sum (bit-exact with wire kernel).
      reduce_bf16_sum_scale(a, b, dst, n_elems, 1.0f);
    } else {
      reduce_slice(a, b, dst, n_elems, dtype, ReduceKind::Sum);
    }
  };

  if (hierarchical != 0 && world_size == 4) {
    // Exact 2-step hierarchical 4-node reduction:
    //   Step 1: t01 = in[0] + in[1]   ||   t23 = in[2] + in[3]
    //   Step 2: out = t01 + t23
    std::vector<char> t01(n_bytes), t23(n_bytes);
    reduce_pair(inputs[0], inputs[1], t01.data());
    reduce_pair(inputs[2], inputs[3], t23.data());
    reduce_pair(t01.data(), t23.data(), output);
    return 0;
  }

  if (hierarchical != 0) {
    // General binary-tree reduction for arbitrary N.
    std::vector<std::vector<char>> cur;
    cur.reserve(static_cast<size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
      std::vector<char> buf(n_bytes);
      std::memcpy(buf.data(), inputs[r], n_bytes);
      cur.push_back(std::move(buf));
    }
    while (cur.size() > 1) {
      std::vector<std::vector<char>> nxt;
      for (size_t i = 0; i < cur.size(); i += 2) {
        if (i + 1 < cur.size()) {
          std::vector<char> sum(n_bytes);
          reduce_pair(cur[i].data(), cur[i + 1].data(), sum.data());
          nxt.push_back(std::move(sum));
        } else {
          nxt.push_back(std::move(cur[i]));
        }
      }
      cur = std::move(nxt);
    }
    std::memcpy(output, cur[0].data(), n_bytes);
    return 0;
  }

  // Sequential ring reduction: (((in[0] + in[1]) + in[2]) + ...).
  std::vector<char> acc(n_bytes);
  std::memcpy(acc.data(), inputs[0], n_bytes);
  for (int r = 1; r < world_size; ++r) {
    reduce_pair(acc.data(), inputs[r], acc.data());
  }
  std::memcpy(output, acc.data(), n_bytes);
  return 0;
}

static Silicon3RailGroupImpl* as_impl(void* handle) {
  if (!handle) return nullptr;
  auto* grp = reinterpret_cast<Group*>(handle);
  return dynamic_cast<Silicon3RailGroupImpl*>(grp->raw_group().get());
}

static SiliconRDMABaseGroup* as_base(void* handle) {
  if (!handle) return nullptr;
  auto* grp = reinterpret_cast<Group*>(handle);
  return dynamic_cast<SiliconRDMABaseGroup*>(grp->raw_group().get());
}

} // namespace silicon_rdma

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

void* silicon_rdma_init_group_ex(
    int strict,
    int rank,
    const char* coordinator,
    const char* devices_csv) {
  try {
    int resolved_rank = rank;
    if (resolved_rank < 0) {
      const char* r_env = std::getenv("MLX_RANK");
      if (!r_env || r_env[0] == '\0') r_env = std::getenv("JACCL_RANK");
      if (!r_env || r_env[0] == '\0') {
        throw std::runtime_error("[silicon_rdma] MLX_RANK / JACCL_RANK not set");
      }
      resolved_rank = std::atoi(r_env);
    }

    std::string resolved_coord;
    if (coordinator && coordinator[0] != '\0') {
      resolved_coord = coordinator;
    } else {
      const char* c_env = std::getenv("MLX_JACCL_COORDINATOR");
      if (!c_env || c_env[0] == '\0') c_env = std::getenv("JACCL_COORDINATOR");
      if (!c_env || c_env[0] == '\0') {
        throw std::runtime_error(
            "[silicon_rdma] MLX_JACCL_COORDINATOR / JACCL_COORDINATOR not set");
      }
      resolved_coord = c_env;
    }

    auto devices = silicon_rdma::resolve_devices(resolved_rank, devices_csv);
    auto impl = std::make_shared<silicon_rdma::Silicon3RailGroupImpl>(
        resolved_rank, resolved_coord, devices);
    auto* grp = new mlx::core::distributed::Group(
        std::static_pointer_cast<mlx::core::distributed::detail::GroupImpl>(impl));
    return reinterpret_cast<void*>(grp);
  } catch (const std::exception& e) {
    if (strict) {
      std::fprintf(stderr, "%s\n", e.what());
      std::fflush(stderr);
    }
    return nullptr;
  }
}

void* silicon_rdma_init_group(int strict) {
  return silicon_rdma_init_group_ex(strict, -1, nullptr, nullptr);
}

int silicon_rdma_rank(void* group_handle) {
  if (!group_handle) return -1;
  auto* grp = reinterpret_cast<mlx::core::distributed::Group*>(group_handle);
  return grp->rank();
}

int silicon_rdma_size(void* group_handle) {
  if (!group_handle) return 0;
  auto* grp = reinterpret_cast<mlx::core::distributed::Group*>(group_handle);
  return grp->size();
}

int silicon_rdma_num_rails(void* group_handle) {
  auto* base = silicon_rdma::as_base(group_handle);
  return base ? base->num_rails() : 0;
}

void silicon_rdma_free_group(void* group_handle) {
  if (!group_handle) return;
  auto* grp = reinterpret_cast<mlx::core::distributed::Group*>(group_handle);
  delete grp;
}

void silicon_rdma_configure(
    void* group_handle,
    size_t regime1_max_bytes,
    size_t regime2_max_bytes,
    size_t chunk_bytes,
    int zero_copy) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (base) {
    base->configure(regime1_max_bytes, regime2_max_bytes, chunk_bytes, zero_copy);
  }
}

int silicon_rdma_all_sum_raw(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    int dtype_code) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (!base) return -1;
  try {
    if (auto* impl = silicon_rdma::as_impl(group_handle)) {
      impl->async_drain();
    }
    base->all_reduce_sync(
        in_ptr,
        out_ptr,
        n_elems,
        silicon_rdma::dtype_from_code(dtype_code),
        silicon_rdma::ReduceKind::Sum);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}

int silicon_rdma_all_gather_raw(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_bytes) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (!base) return -1;
  try {
    if (auto* impl = silicon_rdma::as_impl(group_handle)) {
      impl->async_drain();
    }
    base->all_gather_sync(in_ptr, out_ptr, n_bytes);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}

void silicon_rdma_barrier(void* group_handle) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (base) {
    if (auto* impl = silicon_rdma::as_impl(group_handle)) {
      impl->async_drain();
    }
    base->barrier_sync();
  }
}

int silicon_rdma_all_sum_bf16(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    float scale) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) return -1;
  try {
    impl->async_drain();
    impl->all_sum_bf16_bulk(in_ptr, out_ptr, n_elems, scale);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}

long long silicon_rdma_all_sum_bf16_submit(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    float scale) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) return -1;
  if (n_elems > 0 && (!in_ptr || !out_ptr)) return -4;
  try {
    return static_cast<long long>(impl->async_submit(in_ptr, out_ptr, n_elems, scale));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}

int silicon_rdma_all_sum_bf16_wait(void* group_handle, long long ticket) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) return -1;
  return impl->async_wait(static_cast<int64_t>(ticket));
}

int silicon_rdma_all_sum_bf16_test(void* group_handle, long long ticket) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) return -1;
  return impl->async_test(static_cast<int64_t>(ticket));
}

int silicon_rdma_async_drain(void* group_handle) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) return -1;
  return impl->async_drain();
}

void silicon_rdma_async_stats(
    void* group_handle,
    double* busy_sec,
    unsigned long long* bytes,
    long long* jobs) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) {
    if (busy_sec) *busy_sec = 0.0;
    if (bytes) *bytes = 0;
    if (jobs) *jobs = 0;
    return;
  }
  impl->async_stats(busy_sec, bytes, jobs);
}

void silicon_rdma_configure_bulk(void* group_handle, size_t chunk_bytes) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (impl) {
    impl->async_drain();
    impl->configure_bulk(chunk_bytes);
  }
}

void silicon_rdma_reduce_bf16_local(
    const void* a,
    const void* b,
    void* out,
    size_t n_elems,
    float scale) {
  if (!a || !b || !out || n_elems == 0) return;
  silicon_rdma::reduce_bf16_sum_scale(a, b, out, n_elems, scale);
}

int silicon_rdma_bulk_features(void) {
  int f = 1 | 2 | 8 | 16;
#if defined(__aarch64__)
  if (silicon_rdma::has_native_bf16()) f |= 4;
#endif
  return f;
}

int silicon_rdma_probe_local_ports(char* out_json, size_t max_len) {
  try {
    std::string payload = silicon_rdma::probe_local_rdma_ports_json();
    if (out_json && max_len > 0) {
      size_t copy_len = std::min(payload.size(), max_len - 1);
      std::memcpy(out_json, payload.data(), copy_len);
      out_json[copy_len] = '\0';
    }
    return static_cast<int>(payload.size());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[silicon_rdma_probe] %s\n", e.what());
    return -1;
  }
}

void* silicon_rdma_init_mesh(
    int rank,
    int world_size,
    const char* mesh_json,
    int strict) {
  try {
    auto impl = std::make_shared<silicon_rdma::SiliconMeshGroupImpl>(
        rank, world_size, mesh_json ? std::string(mesh_json) : std::string());
    auto* grp = new mlx::core::distributed::Group(
        std::static_pointer_cast<mlx::core::distributed::detail::GroupImpl>(impl));
    return reinterpret_cast<void*>(grp);
  } catch (const std::exception& e) {
    if (strict) {
      std::fprintf(stderr, "%s\n", e.what());
      std::fflush(stderr);
    }
    return nullptr;
  }
}

int silicon_rdma_mesh_all_sum_raw(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    int dtype_code) {
  return silicon_rdma_all_sum_raw(group_handle, in_ptr, out_ptr, n_elems, dtype_code);
}

int silicon_rdma_register_ring_mr(
    void* group_handle,
    void* addr,
    size_t bytes) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (!base) return -1;
  try {
    return base->register_ring_mr(addr, bytes);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[silicon_rdma_ring_mr] %s\n", e.what());
    return -2;
  }
}

uint32_t silicon_rdma_get_mr_rkey(void* group_handle, int peer_rank) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (!base) return 0;
  return base->get_mr_rkey(peer_rank);
}

long long silicon_rdma_put_async(
    void* group_handle,
    int peer_rank,
    size_t local_off,
    uint64_t remote_addr,
    uint32_t remote_rkey,
    size_t bytes) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (!base) return -1;
  try {
    return static_cast<long long>(
        base->put_async(peer_rank, local_off, remote_addr, remote_rkey, bytes));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[silicon_rdma_put_async] %s\n", e.what());
    return -2;
  }
}

int silicon_rdma_put_wait(void* group_handle, long long ticket) {
  auto* base = silicon_rdma::as_base(group_handle);
  if (!base) return -1;
  try {
    return base->put_wait(static_cast<int64_t>(ticket));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[silicon_rdma_put_wait] %s\n", e.what());
    return -2;
  }
}

int silicon_rdma_mesh_reduce_local(
    const void* const* inputs,
    void* output,
    int world_size,
    size_t n_elems,
    int dtype_code,
    int hierarchical) {
  return silicon_rdma::mesh_reduce_local_impl(
      inputs, output, world_size, n_elems, dtype_code, hierarchical);
}

double silicon_rdma_bench_mlx_all_sum_us(
    void* group_handle,
    size_t n_elems,
    int dtype_code,
    int warmup_iters,
    int bench_iters) {
  if (!group_handle || bench_iters <= 0) return -1.0;
  try {
    auto* grp = reinterpret_cast<mlx::core::distributed::Group*>(group_handle);
    auto dtype = silicon_rdma::dtype_from_code(dtype_code);
    mlx::core::array x = mlx::core::ones({static_cast<int>(n_elems)}, dtype);
    mlx::core::eval(x);
    mlx::core::synchronize();

    silicon_rdma_barrier(group_handle);

    for (int i = 0; i < warmup_iters; ++i) {
      auto y = mlx::core::distributed::all_sum(x, *grp, mlx::core::Device::cpu);
      mlx::core::eval(y);
    }
    mlx::core::synchronize();
    silicon_rdma_barrier(group_handle);

    std::vector<double> times_us;
    times_us.reserve(static_cast<size_t>(bench_iters));
    for (int i = 0; i < bench_iters; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      auto y = mlx::core::distributed::all_sum(x, *grp, mlx::core::Device::cpu);
      mlx::core::eval(y);
      auto t1 = std::chrono::steady_clock::now();
      double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      times_us.push_back(us);
    }
    std::sort(times_us.begin(), times_us.end());
    return times_us[times_us.size() / 2];
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[silicon_rdma_bench] %s\n", e.what());
    return -1.0;
  }
}

double silicon_rdma_verify_mlx_all_sum(
    void* group_handle,
    size_t n_elems,
    int dtype_code) {
  if (!group_handle) return -1.0;
  try {
    auto* grp = reinterpret_cast<mlx::core::distributed::Group*>(group_handle);
    auto dtype = silicon_rdma::dtype_from_code(dtype_code);
    int r = grp->rank();

    // Deterministic per-rank pattern: rank 0 has (i % 17) * 0.25 + 1.0, rank 1 has (i % 13) * 0.5 - 2.0
    std::vector<float> h_r0(n_elems), h_r1(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
      h_r0[i] = static_cast<float>((i % 17) * 0.25f + 1.0f);
      h_r1[i] = static_cast<float>((i % 13) * 0.5f - 2.0f);
    }
    const auto& my_h = (r == 0) ? h_r0 : h_r1;
    mlx::core::array x_f32(my_h.data(), {static_cast<int>(n_elems)}, mlx::core::float32);
    mlx::core::array x = mlx::core::astype(x_f32, dtype);
    mlx::core::eval(x);

    auto y = mlx::core::distributed::all_sum(x, *grp, mlx::core::Device::cpu);
    auto y_f32 = mlx::core::astype(y, mlx::core::float32);
    mlx::core::eval(y_f32);

    // Reference computed in exact target dtype
    mlx::core::array ref0 = mlx::core::astype(
        mlx::core::array(h_r0.data(), {static_cast<int>(n_elems)}, mlx::core::float32), dtype);
    mlx::core::array ref1 = mlx::core::astype(
        mlx::core::array(h_r1.data(), {static_cast<int>(n_elems)}, mlx::core::float32), dtype);
    mlx::core::array ref = mlx::core::astype(mlx::core::add(ref0, ref1), mlx::core::float32);
    mlx::core::eval(ref);

    const float* got = y_f32.data<float>();
    const float* exp = ref.data<float>();
    double max_err = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
      double err = std::fabs(static_cast<double>(got[i]) - static_cast<double>(exp[i]));
      if (err > max_err) max_err = err;
    }
    return max_err;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[silicon_rdma_verify] %s\n", e.what());
    return -1.0;
  }
}

int silicon_rdma_verify_mlx_all_gather(
    void* group_handle,
    size_t n_elems,
    int dtype_code) {
  if (!group_handle) return -1;
  try {
    auto* grp = reinterpret_cast<mlx::core::distributed::Group*>(group_handle);
    auto dtype = silicon_rdma::dtype_from_code(dtype_code);
    int r = grp->rank();

    std::vector<float> h_r0(n_elems), h_r1(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
      h_r0[i] = static_cast<float>((i % 19) * 0.5f + 1.0f);
      h_r1[i] = static_cast<float>((i % 23) * 0.25f - 3.0f);
    }
    const auto& my_h = (r == 0) ? h_r0 : h_r1;
    mlx::core::array x = mlx::core::astype(
        mlx::core::array(my_h.data(), {static_cast<int>(n_elems)}, mlx::core::float32), dtype);
    mlx::core::eval(x);

    auto y = mlx::core::distributed::all_gather(x, *grp, mlx::core::Device::cpu);
    auto y_f32 = mlx::core::astype(y, mlx::core::float32);
    mlx::core::eval(y_f32);

    if (y_f32.size() != 2 * n_elems) return -2;

    mlx::core::array ref0 = mlx::core::astype(
        mlx::core::astype(mlx::core::array(h_r0.data(), {static_cast<int>(n_elems)}, mlx::core::float32), dtype),
        mlx::core::float32);
    mlx::core::array ref1 = mlx::core::astype(
        mlx::core::astype(mlx::core::array(h_r1.data(), {static_cast<int>(n_elems)}, mlx::core::float32), dtype),
        mlx::core::float32);
    mlx::core::eval(ref0);
    mlx::core::eval(ref1);

    const float* got = y_f32.data<float>();
    const float* e0 = ref0.data<float>();
    const float* e1 = ref1.data<float>();
    for (size_t i = 0; i < n_elems; ++i) {
      if (got[i] != e0[i] || got[n_elems + i] != e1[i]) return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[silicon_rdma_verify_ag] %s\n", e.what());
    return -3;
  }
}

} // extern "C"
