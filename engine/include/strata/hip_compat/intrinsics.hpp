// include/strata/hip_compat/intrinsics.hpp — Tuned for gfx1030 (RDNA2 wave32, sdot4, v_perm_b32)
// x3d fork round 3 (author-delivered): native single-instruction builtins, zero fallbacks.
#pragma once

#if defined(__HIPCC__)

#include <hip/hip_fp16.h>
#include <hip/hip_version.h>
#include <cstdint>

namespace strata::hip_compat {

// RDNA2 (gfx103x) / RDNA1.1+ (gfx1011, gfx1012) native signed 4x8-bit dot product (v_dot4_i32_i8),
// RDNA3/4 native sudot4, Navi 10 (gfx1010) SDWA emulation or portable signed-byte fallback.
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1035__) || \
       defined(__gfx1011__) || \
       (defined(__gfx1012__) && !defined(STRATA_GFX1012_PORTABLE_DOT))) && \
    __has_builtin(__builtin_amdgcn_sdot4)
    // RDNA2 (gfx1030/1031/1032) and RDNA1.1/1.2 (gfx1011/gfx1012) lack sudot4 (gfx11+), but all five implement
    // FeatureDot1Insts (v_dot4_i32_i8 / v_dot4c_i32_i8): signed x signed byte products accumulated modulo 2^32, no clamp.
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1010__) && !defined(STRATA_AMD_COMMUNITY_DOT_OFF)
    // Navi 10 (gfx1010) has no dot instructions at all. SDWA selects and sign-extends byte operands directly,
    // avoiding separate shift/mask/sign-extension work.  gfx1010 takes this since #4855 (Keoian; no card here
    // runs it): the community switch, cmake -DSTRATA_AMD_COMMUNITY_TUNING=OFF, defines STRATA_AMD_COMMUNITY_DOT_OFF and
    // gfx1010 gets the portable loop below (strata/core/amd_community.hpp).
    // Adapted from pinned llama.cpp ggml-cuda/common.cuh (MIT; see
    // third_party/ggml/LICENSE), same modulo-2^32 accumulation contract.
    int lo, hi;
    asm("v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        "v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        // c changes before the high-byte reads; it must not alias a or b.
        : "+&v"(c), "=&v"(lo), "=&v"(hi) : "v"(a), "v"(b));
    return c;
#else
    // Portable signed 4x8-bit dot product modulo 2^32 (used by gfx1010 with STRATA_AMD_COMMUNITY_DOT_OFF
    // and by gfx1012 with STRATA_GFX1012_PORTABLE_DOT).
    uint32_t sum = static_cast<uint32_t>(c);
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    for (int i = 0; i < 4; ++i) {
        const int sa = static_cast<int8_t>((ua >> (i * 8)) & 0xffu);
        const int sb = static_cast<int8_t>((ub >> (i * 8)) & 0xffu);
        sum += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int>(sum);
#endif
}

// RDNA1.1/1.2 (gfx1011/gfx1012) and RDNA2+ native v_dot2_f32_f16 (only Navi 10 gfx1010 lacks FeatureDot2Insts)
__device__ __forceinline__ float fdot2(__half2 a, __half2 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1010__)
    using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
    union U { __half2 h2; f16x2 v2; };
    const U ua{a}, ub{b};
    return __builtin_amdgcn_fdot2(ua.v2, ub.v2, c, false);
#else
    const float2 af = __half22float2(a);
    const float2 bf = __half22float2(b);
    return fmaf(af.x, bf.x, fmaf(af.y, bf.y, c));
#endif
}

// Single-instruction v_perm_b32 byte permutation
__device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}

constexpr uint32_t kHigh = 0x80808080u;

__device__ __forceinline__ int vsub4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    return static_cast<int>(((ua | kHigh) - (ub & ~kHigh)) ^ ((ua ^ ~ub) & kHigh));
}

__device__ __forceinline__ int vsubss4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    const uint32_t d = static_cast<uint32_t>(vsub4(a, b));
    const uint32_t overflow = (ua ^ ub) & (ua ^ d) & kHigh;
    const uint32_t mask = (overflow >> 7) * 0xffu;
    const uint32_t bound = 0x7f7f7f7fu + ((ua & kHigh) >> 7);
    return static_cast<int>((d & ~mask) | (bound & mask));
}

__device__ __forceinline__ int vcmpne4(int a, int b) {
    const uint32_t t = static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b);
    const uint32_t nonzero = (((t & ~kHigh) + ~kHigh) | t) & kHigh;
    return static_cast<int>((nonzero >> 7) * 0xffu);
}

// Fast 4-instruction sign application for positive i-quant codebook grids (g_byte in 1..127).
// Since g_byte >= 1, (g_byte ^ 0xFF) + 1 = 256 - g_byte <= 255 never carries across byte lanes!
__device__ __forceinline__ int apply_signs_nib_pos(uint32_t grid, uint32_t nib) {
    const uint32_t b = __umul24(nib & 0xFu, 0x204081u) & 0x01010101u;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    // 1-cycle v_perm_b32 replaces 4-cycle 1/4-rate v_mul_lo_u32(b, 0xFF) on RDNA2+:
    // byte 0 of 0x0000FF00u is 0x00, byte 1 is 0xFF -> exact byte-wise 0x00/0xFF sign mask (0 ULP diff).
    const uint32_t m = __builtin_amdgcn_perm(0u, 0x0000FF00u, b);
#else
    const uint32_t m = b * 0xFFu;
#endif
    return static_cast<int>((grid ^ m) + b);
}

__device__ __forceinline__ void require_full_wave_mask(uint32_t mask) {
    if (mask != 0xffffffffu) __builtin_trap();
}

#if HIP_VERSION_MAJOR < 7
__device__ __forceinline__ void syncwarp(uint32_t mask = 0xffffffffu) {
    require_full_wave_mask(mask);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
#endif

template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t mask, T value, int lane_mask, int width = 32) {
    require_full_wave_mask(mask);
    return __shfl_xor(value, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint32_t mask, T value, unsigned delta, int width = 32) {
    require_full_wave_mask(mask);
    return __shfl_down(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint32_t mask, T value, unsigned delta, int width = 32) {
    require_full_wave_mask(mask);
    return __shfl_up(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_sync(uint32_t mask, T value, int source_lane, int width = 32) {
    require_full_wave_mask(mask);
    return __shfl(value, source_lane, width);
}

__device__ __forceinline__ unsigned ballot_sync(uint32_t mask, int predicate) {
    require_full_wave_mask(mask);
    return static_cast<unsigned>(__ballot(predicate));
}

}  // namespace strata::hip_compat

#define __dp4a(a, b, c) (::strata::hip_compat::dp4a((a), (b), (c)))
#define __byte_perm(x, y, s) (::strata::hip_compat::byte_perm((x), (y), (s)))
#define __vsub4(a, b) (::strata::hip_compat::vsub4((a), (b)))
#define __vsubss4(a, b) (::strata::hip_compat::vsubss4((a), (b)))
#define __vcmpne4(a, b) (::strata::hip_compat::vcmpne4((a), (b)))
#define __shfl_xor_sync(...) (::strata::hip_compat::shfl_xor_sync(__VA_ARGS__))
#define __shfl_down_sync(...) (::strata::hip_compat::shfl_down_sync(__VA_ARGS__))
#define __shfl_up_sync(...) (::strata::hip_compat::shfl_up_sync(__VA_ARGS__))
#define __shfl_sync(...) (::strata::hip_compat::shfl_sync(__VA_ARGS__))
#define __ballot_sync(mask, predicate) (::strata::hip_compat::ballot_sync((mask), (predicate)))
#if HIP_VERSION_MAJOR < 7
#define __syncwarp(...) (::strata::hip_compat::syncwarp(__VA_ARGS__))
#endif
#define __nanosleep(cycles) __builtin_amdgcn_s_sleep(1)

#endif  // defined(__HIPCC__)
