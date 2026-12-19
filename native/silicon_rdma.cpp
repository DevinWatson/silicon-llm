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

static inline uint64_t make_send_wr_id(int rail, uint32_t slot) {
  return (static_cast<uint64_t>(rail) << 32) | static_cast<uint64_t>(slot);
}

static inline uint64_t make_recv_wr_id(int rail, uint32_t slot) {
  return WR_RECV_BIT | (static_cast<uint64_t>(rail) << 32) |
      static_cast<uint64_t>(slot);
}

static inline bool is_recv_wr(uint64_t wr_id) {
  return (wr_id & WR_RECV_BIT) != 0;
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
        if (!is_recv_wr(wcs[i].wr_id)) {
          pending_sends--;
        }
      }
    }
  }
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

class Silicon3RailGroupImpl : public GroupImpl {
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

  int num_rails() const {
    return num_rails_;
  }

  std::shared_ptr<GroupImpl> split(int /*color*/, int /*key*/) override {
    throw std::runtime_error("[silicon_rdma] split() not supported for 2-node 3-rail group");
  }

  void configure(
      size_t regime1_max_bytes,
      size_t regime2_max_bytes,
      size_t chunk_bytes,
      int zero_copy) {
    regime1_max_bytes_ = regime1_max_bytes;
    regime2_max_bytes_ = std::max(regime2_max_bytes, regime1_max_bytes);
    chunk_bytes_ = std::clamp<size_t>(chunk_bytes, 4096, MAX_SLOT_BYTES);
    zero_copy_enabled_ = (zero_copy != 0);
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
      size_t in_buf_size = 0) {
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

  void all_gather_sync(const void* in_ptr, void* out_ptr, size_t n_bytes) {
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

  void barrier_sync() {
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

static Silicon3RailGroupImpl* as_impl(void* handle) {
  if (!handle) return nullptr;
  auto* grp = reinterpret_cast<Group*>(handle);
  return dynamic_cast<Silicon3RailGroupImpl*>(grp->raw_group().get());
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
  auto* impl = silicon_rdma::as_impl(group_handle);
  return impl ? impl->num_rails() : 0;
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
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (impl) {
    impl->configure(regime1_max_bytes, regime2_max_bytes, chunk_bytes, zero_copy);
  }
}

int silicon_rdma_all_sum_raw(
    void* group_handle,
    const void* in_ptr,
    void* out_ptr,
    size_t n_elems,
    int dtype_code) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) return -1;
  try {
    impl->async_drain();
    impl->all_reduce_sync(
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
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (!impl) return -1;
  try {
    impl->async_drain();
    impl->all_gather_sync(in_ptr, out_ptr, n_bytes);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}

void silicon_rdma_barrier(void* group_handle) {
  auto* impl = silicon_rdma::as_impl(group_handle);
  if (impl) {
    impl->async_drain();
    impl->barrier_sync();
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
  int f = 1 | 2;
#if defined(__aarch64__)
  if (silicon_rdma::has_native_bf16()) f |= 4;
#endif
  return f;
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
