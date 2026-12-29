// engine/src/kernels/cuda/nvfp4_rdna2.cuh
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "../../../../quant/codecs/e2m1_rdna2.cuh"
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strata::kernels::nvfp4 {

#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx906__)  || defined(__gfx908__)  || defined(__gfx90a__)  || defined(__gfx942__))
#define STRATA_NVFP4_HAS_FDOT2 1
#else
#define STRATA_NVFP4_HAS_FDOT2 0
#endif

// Strict-aliasing-safe 2xFP16 vector type consumed by __builtin_amdgcn_fdot2.
#if defined(__clang__) && defined(__HIPCC__)
using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
#else
struct fp16x2_t {
    __half2 raw;
};
#endif

__device__ __forceinline__ fp16x2_t u32_to_fp16x2(uint32_t u) {
    fp16x2_t v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

__device__ __forceinline__ __half2 u32_to_half2(uint32_t u) {
    __half2 h;
    __builtin_memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ fp16x2_t half2_to_fp16x2(__half2 h) {
    fp16x2_t v;
    __builtin_memcpy(&v, &h, sizeof(v));
    return v;
}

// ---------------------------------------------------------------------------
// 1. Branchless E2M1 (FP4) -> FP16x2 via RDNA2 v_perm_b32 (2 SGPRs, 0 LUTs)
// ---------------------------------------------------------------------------
// Exact FP16 bit patterns for positive E2M1 magnitudes (all low bytes == 0x00):
//   0: +0.0 -> 0x0000   1: +0.5 -> 0x3800   2: +1.0 -> 0x3C00   3: +1.5 -> 0x3E00
//   4: +2.0 -> 0x4000   5: +3.0 -> 0x4200   6: +4.0 -> 0x4400   7: +6.0 -> 0x4600
// Negative nibbles (bit 3 set) simply OR bit 15 / bit 31.

__device__ __forceinline__ uint32_t nvfp4_nibbles_to_h2_u32(uint32_t nib0, uint32_t nib1) {
    const uint32_t m0 = nib0 & 7u;
    const uint32_t m1 = nib1 & 7u;
    const uint32_t s0 = nib0 & 8u;
    const uint32_t s1 = nib1 & 8u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // __builtin_amdgcn_perm(src0, src1, sel) indexes {src0[31:0], src1[31:0]}:
    //   bytes 0..3 -> src1 (0x3E3C3800u), bytes 4..7 -> src0 (0x46444240u).
    //   sel bytes 0 and 2 are 0 -> select byte 0 of src1 (0x00) for both FP16 low bytes.
    const uint32_t sel = (m0 << 8) | (m1 << 24);
    uint32_t h2 = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    h2 |= (s0 << 12);
    h2 |= (s1 << 28);
    return h2;
#else
    static constexpr uint32_t kHiByte[8] = {0x00u, 0x38u, 0x3Cu, 0x3Eu, 0x40u, 0x42u, 0x44u, 0x46u};
    return (kHiByte[m0] << 8) | (s0 << 12) | (kHiByte[m1] << 24) | (s1 << 28);
#endif
}

// Standard NVFP4 contiguous-pair byte layout: low nibble = even elem, high nibble = odd elem.
__device__ __forceinline__ fp16x2_t nvfp4_unpack2_fp16x2(uint32_t packed_byte) {
#if defined(STRATA_L3_GFX10) && STRATA_L3_GFX10 && !defined(__gfx1010__)
    return u32_to_fp16x2(strata::quant::e2m1x2_to_half2_bits(packed_byte));
#else
    return u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(packed_byte, packed_byte >> 4));
#endif
}

__device__ __forceinline__ __half2 nvfp4_unpack2_half2(uint32_t packed_byte) {
#if defined(STRATA_L3_GFX10) && STRATA_L3_GFX10 && !defined(__gfx1010__)
    return u32_to_half2(strata::quant::e2m1x2_to_half2_bits(packed_byte));
#else
    return u32_to_half2(nvfp4_nibbles_to_h2_u32(packed_byte, packed_byte >> 4));
#endif
}

// ---------------------------------------------------------------------------
// 2. Branchless E4M3FN / UE4M3 (FP8) Scale -> FP32 (5 VALU ops, 0 LUTs)
// ---------------------------------------------------------------------------
// OCP/NVIDIA FP8 E4M3FN (bias=7, no Inf, valid scales 0x00..0x7E -> 0.0 .. 448.0):
//   - Normal   (u7 >= 8): exp_f32 = exp_fp8 + 120, mant_f32 = mant_fp8 << 20
//   - Subnorm  (u7 <  8): u7 * 2^-9 == fmaf(as_float(0x3C000000u + (u7 << 20)), 2.0f, -2^-6)
// Exact to 0 ULP across all 254 non-NaN E4M3FN encodings.

__device__ __forceinline__ float nvfp4_ue4m3_to_f32(uint32_t u8) {
    const uint32_t u7 = u8 & 0x7Fu;
    const float f_raw = __uint_as_float(0x3C000000u + (u7 << 20));
    const float f_sub = fmaf(f_raw, 2.0f, -0.015625f);  // exact for u7 in 0..7 (-2^-6)
    return (u7 >= 8u) ? f_raw : f_sub;                  // lowers to v_cmp_gt_u32 + v_cndmask_b32
}

__device__ __forceinline__ float nvfp4_e4m3_to_f32(uint32_t u8) {
    const float mag = nvfp4_ue4m3_to_f32(u8);
    return __uint_as_float(__float_as_uint(mag) | ((u8 & 0x80u) << 24));
}

// Optional: scaled half2 directly (use only if feeding an existing FP16-only consumer).
__device__ __forceinline__ __half2 nvfp4_unpack2_scaled_half2(uint32_t packed_byte, float scale_f32) {
    return __hmul2(nvfp4_unpack2_half2(packed_byte), __float2half2_rn(scale_f32));
}

// ---------------------------------------------------------------------------
// 3. Hardware v_dot2c_f32_f16 Wrapper
// ---------------------------------------------------------------------------

__device__ __forceinline__ float nvfp4_fdot2(fp16x2_t a, fp16x2_t b, float acc) {
#if STRATA_NVFP4_HAS_FDOT2
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#elif defined(__clang__) && defined(__HIPCC__)
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
                fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#else
    const float2 fa = __half22float2(a.raw);
    const float2 fb = __half22float2(b.raw);
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
#endif
}

// ---------------------------------------------------------------------------
// 4. Q·K Dot Helpers (Stream 1 half2 at a time -> Zero VGPR Spill)
// ---------------------------------------------------------------------------

// Wave32 Qwen4 QSA lane helper (HD=256 = 32 lanes x 8 elems):
//   - q_h2[0..3]: 8 query FP16 values owned by this lane (4 VGPRs)
//   - k_u32:      8 contiguous NVFP4 key elements (4 bytes = 1 coalesced word/lane)
//   - scale_u8:   shared group-16 UE4M3 scale byte (scales[lane >> 1])
//   - Returns:    acc + scale * dot(q[0..7], k_fp4[0..7])
__device__ __forceinline__ float nvfp4_dot8_fdot2(
    const fp16x2_t (&q_h2)[4],
    uint32_t k_u32,
    uint8_t scale_u8,
    float acc) {
    float sub = 0.0f;
#if defined(STRATA_L3_GFX10) && STRATA_L3_GFX10 && !defined(__gfx1010__)
    const uint4 hw = strata::quant::e2m1x8_to_half2x4_lean(k_u32);
    sub = nvfp4_fdot2(q_h2[0], u32_to_fp16x2(hw.x), sub);
    sub = nvfp4_fdot2(q_h2[1], u32_to_fp16x2(hw.y), sub);
    sub = nvfp4_fdot2(q_h2[2], u32_to_fp16x2(hw.z), sub);
    sub = nvfp4_fdot2(q_h2[3], u32_to_fp16x2(hw.w), sub);
#else
    sub = nvfp4_fdot2(q_h2[0], nvfp4_unpack2_fp16x2(k_u32),       sub);
    sub = nvfp4_fdot2(q_h2[1], nvfp4_unpack2_fp16x2(k_u32 >> 8),  sub);
    sub = nvfp4_fdot2(q_h2[2], nvfp4_unpack2_fp16x2(k_u32 >> 16), sub);
    sub = nvfp4_fdot2(q_h2[3], nvfp4_unpack2_fp16x2(k_u32 >> 24), sub);
#endif
    return fmaf(sub, nvfp4_ue4m3_to_f32(scale_u8), acc);
}

// Full group-16 dot helper (16 contiguous NVFP4 elems = uint2 + 1 UE4M3 scale byte).
// If Strata PR #7983 uses GGML-style split-half nibbles (low=0..7, high=8..15), set SPLIT_HALF=true.
template <bool SPLIT_HALF = false>
__device__ __forceinline__ float nvfp4_dot16_fdot2(
    const fp16x2_t (&q_h2)[8],
    uint2 k_u64,
    uint8_t scale_u8,
    float acc) {
    float sub = 0.0f;
    if constexpr (!SPLIT_HALF) {
#if defined(STRATA_L3_GFX10) && STRATA_L3_GFX10 && !defined(__gfx1010__)
        const uint4 hw0 = strata::quant::e2m1x8_to_half2x4_lean(k_u64.x);
        const uint4 hw1 = strata::quant::e2m1x8_to_half2x4_lean(k_u64.y);
        sub = nvfp4_fdot2(q_h2[0], u32_to_fp16x2(hw0.x), sub);
        sub = nvfp4_fdot2(q_h2[1], u32_to_fp16x2(hw0.y), sub);
        sub = nvfp4_fdot2(q_h2[2], u32_to_fp16x2(hw0.z), sub);
        sub = nvfp4_fdot2(q_h2[3], u32_to_fp16x2(hw0.w), sub);
        sub = nvfp4_fdot2(q_h2[4], u32_to_fp16x2(hw1.x), sub);
        sub = nvfp4_fdot2(q_h2[5], u32_to_fp16x2(hw1.y), sub);
        sub = nvfp4_fdot2(q_h2[6], u32_to_fp16x2(hw1.z), sub);
        sub = nvfp4_fdot2(q_h2[7], u32_to_fp16x2(hw1.w), sub);
#else
        sub = nvfp4_fdot2(q_h2[0], nvfp4_unpack2_fp16x2(k_u64.x),       sub);
        sub = nvfp4_fdot2(q_h2[1], nvfp4_unpack2_fp16x2(k_u64.x >> 8),  sub);
        sub = nvfp4_fdot2(q_h2[2], nvfp4_unpack2_fp16x2(k_u64.x >> 16), sub);
        sub = nvfp4_fdot2(q_h2[3], nvfp4_unpack2_fp16x2(k_u64.x >> 24), sub);
        sub = nvfp4_fdot2(q_h2[4], nvfp4_unpack2_fp16x2(k_u64.y),       sub);
        sub = nvfp4_fdot2(q_h2[5], nvfp4_unpack2_fp16x2(k_u64.y >> 8),  sub);
        sub = nvfp4_fdot2(q_h2[6], nvfp4_unpack2_fp16x2(k_u64.y >> 16), sub);
        sub = nvfp4_fdot2(q_h2[7], nvfp4_unpack2_fp16x2(k_u64.y >> 24), sub);
#endif
    } else {
        // Low nibbles of bytes 0..7 -> q_h2[0..3]; high nibbles of bytes 0..7 -> q_h2[4..7].
        sub = nvfp4_fdot2(q_h2[0], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.x,       k_u64.x >> 8)),  sub);
        sub = nvfp4_fdot2(q_h2[1], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.x >> 16, k_u64.x >> 24)), sub);
        sub = nvfp4_fdot2(q_h2[2], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.y,       k_u64.y >> 8)),  sub);
        sub = nvfp4_fdot2(q_h2[3], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.y >> 16, k_u64.y >> 24)), sub);
        sub = nvfp4_fdot2(q_h2[4], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.x >> 4,  k_u64.x >> 12)), sub);
        sub = nvfp4_fdot2(q_h2[5], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.x >> 20, k_u64.x >> 28)), sub);
        sub = nvfp4_fdot2(q_h2[6], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.y >> 4,  k_u64.y >> 12)), sub);
        sub = nvfp4_fdot2(q_h2[7], u32_to_fp16x2(nvfp4_nibbles_to_h2_u32(k_u64.y >> 20, k_u64.y >> 28)), sub);
    }
    return fmaf(sub, nvfp4_ue4m3_to_f32(scale_u8), acc);
}

// ---------------------------------------------------------------------------
// 5. P·V Accumulation Helper (Wave32 HD=256 lane: 8 FP32 outputs, 1 scale mul)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void nvfp4_v_accum8(
    float (&out)[8],
    uint32_t v_u32,
    uint8_t scale_u8,
    float attn_prob) {
    // Fold E4M3 scale into softmax weight once (1 mul instead of 8).
    const float ps = attn_prob * nvfp4_ue4m3_to_f32(scale_u8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Streams one half2 at a time (avoids holding 4 unpacked VGPRs live and keeps one fmaf loop).
        // On STRATA_L3_GFX10 (!__gfx1010__), nvfp4_unpack2_half2 dispatches to e2m1x2_to_half2_bits.
        const __half2 vh = nvfp4_unpack2_half2(v_u32 >> (i * 8));
        const float2 vf  = __half22float2(vh);
        out[2 * i + 0]   = fmaf(ps, vf.x, out[2 * i + 0]);
        out[2 * i + 1]   = fmaf(ps, vf.y, out[2 * i + 1]);
    }
}

}  // namespace strata::kernels::nvfp4
