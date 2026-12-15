#ifndef SILICON_LLM_STATE_CELL_H
#define SILICON_LLM_STATE_CELL_H
// Self-contained 128-byte Apple Silicon cache-line-aligned StateCell128 + SplitMix64 hash mixer.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using uint32_u = uint;
using uint64_u = ulong;
#else
#include <stddef.h>
#include <stdint.h>
using uint32_u = uint32_t;
using uint64_u = uint64_t;
#endif

struct alignas(128) StateCell128 {
    uint64_u header;
    uint32_u edges[6];
    uint32_u bits[24];
};

inline uint64_u codec_mix64(uint64_u z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

#ifndef __METAL_VERSION__
static_assert(sizeof(StateCell128) == 128, "StateCell128 must be exactly 128 bytes");
static_assert(alignof(StateCell128) == 128, "StateCell128 must be 128-byte aligned");
static_assert(offsetof(StateCell128, edges) == 8, "edges at byte 8");
static_assert(offsetof(StateCell128, bits) == 32, "payload at byte 32");
#endif

#endif  // SILICON_LLM_STATE_CELL_H
