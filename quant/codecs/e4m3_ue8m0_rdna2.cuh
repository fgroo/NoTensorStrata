// quant/codecs/e4m3_ue8m0_rdna2.cuh - Zero-LDS E4M3FN + UE8M0 (MXFP8) codec for RDNA 1+2 (Wave32).
// Header-only __host__ __device__ __forceinline__ (zero STL/heap deps, zero -fgpu-rdc).
// Host/device split (HIP builds are untouched: both hipcc passes see the original token stream):
//   STRATA_E4M3_PLAIN_HOST == 0: any HIP/CUDA compilation pass. Includes e2m1_rdna2.cuh, gathers the
//                                bytes with v_perm_b32 (perm_b32_u), qualifiers __host__ __device__.
//   STRATA_E4M3_PLAIN_HOST == 1: a plain host compiler with no HIP headers (the g++ unit test). The
//                                integer formulas are the same; the two fixed v_perm_b32 gathers are
//                                written as shifts. Nothing here is executed on a GPU.
// Provides:
//   1. 4-op branch-free E4M3FN pair -> FP16x2 * 2^-8 via v_perm_b32 (selectors strictly in 0..7).
//      Bit-exact for all 254 finite E4M3FN codes including subnormals (RDNA2 FP16 VALU preserves
//      denormals even under -fgpu-flush-denormals-to-zero).
//   2. Safe UE8M0 * 256 scale fold: e <= 246 folds the 2^8 into the exponent ((e + 8) << 23); e in
//      247..254 (where that fold gives Inf at 247 and sign garbage at 248..254) multiplies in two exact
//      power-of-2 steps; e == 255 is the NaN/sentinel code and yields +0.0f.
//   3. Single-cycle v_fma_mix_f32 lossless FP16-weight x FP32-activation FMA wrapper on gfx1030.
#pragma once

// ---------------------------------------------------------------------------------------------
// Build-mode switch: 1 iff no HIP/CUDA front end is present (plain host compiler).
// ---------------------------------------------------------------------------------------------
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__) || defined(__hip__) || defined(__HIP__) || \
    defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_E4M3_PLAIN_HOST 0
#else
#define STRATA_E4M3_PLAIN_HOST 1
#endif

#if STRATA_E4M3_PLAIN_HOST
#include <cstdint>
// HIP declares its vector types and make_* helpers in the global namespace; mirror the one this codec
// uses so that every signature below is identical in both build modes.
struct uint2 { uint32_t x, y; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
#define STRATA_E4M3_HD inline
#else
#include "e2m1_rdna2.cuh"
#define STRATA_E4M3_HD __host__ __device__ __forceinline__
#endif

namespace strata::quant {

#if STRATA_E4M3_PLAIN_HOST
// Plain-host copies of the two e2m1_rdna2.cuh bit casts (same host formulas: memcpy, no type punning).
inline float bits_to_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}
#endif

// ---------------------------------------------------------------------------
// 1. E4M3FN (s:1, e:4 bias=7, m:3; 0x7F/0xFF = NaN) -> FP16x2 scaled by 2^-8
//
// Derivation:
//   E4M3FN finite value for normal (e in 1..15): (-1)^s * 2^(e - 7) * (1 + m/8)
//   E4M3FN subnormal (e == 0):                   (-1)^s * 2^(-6)    * (m/8)
//   FP16 value for normal (E in 1..30):          (-1)^s * 2^(E - 15) * (1 + M/1024)
//   FP16 subnormal (E == 0):                     (-1)^s * 2^(-14)    * (M/1024)
//
// Mapping E4M3 byte b = [s:7][e3..e0:6..3][m2..m0:2..0] into FP16 word:
//   sign_bit = (b & 0x80) << 8   -> bit 15
//   payload  = (b & 0x7F) << 7   -> bits [13:7] (E = e, M = m << 7)
//   For normal e in 1..15: FP16 = (-1)^s * 2^(e - 15) * (1 + m/8) = E4M3 * 2^-8 (EXACT!)
//   For subnormal e == 0:  FP16 = (-1)^s * 2^(-14) * (m/8)        = E4M3 * 2^-8 (EXACT!)
//
// Packed 2-byte pair extraction via v_perm_b32 (all selectors in 0..7; hi operand = 0), bytes 3..0:
//   lo pair (bytes 0,1 of w4): sel = 0x01040004u -> u = [b1, 0x00, b0, 0x00]
//   hi pair (bytes 2,3 of w4): sel = 0x03040204u -> u = [b3, 0x00, b2, 0x00]
//   h = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u)
// Compiles to 4 single-cycle VALU ops (v_perm_b32 + v_and + v_lshrrev + v_and_or), ZERO LDS!
// The plain-host build forms the same u with two shifts and runs the identical h formula.
//
// NaN codes (0x7F / 0xFF) are NOT propagated as NaN: (b & 0x7F) << 7 = 0x3F80 is the FP16 pattern of
// the would-be finite code e=15,m=7, so 0x7F -> +1.875h (0x3F80, = +480.0 at E4M3 scale) and
// 0xFF -> -1.875h (0xBF80, = -480.0). A block holding a NaN code evaluates as +/-1.875 * 2^(e-127);
// callers that must preserve NaN screen the packed word before decoding.
// ---------------------------------------------------------------------------

STRATA_E4M3_HD uint32_t e4m3x2_lo_to_half2_x2m8_bits(uint32_t w4) {
#if STRATA_E4M3_PLAIN_HOST
    const uint32_t u = ((w4 & 0x000000FFu) << 8) | ((w4 & 0x0000FF00u) << 16);  // [b1, 0x00, b0, 0x00]
#else
    const uint32_t u = perm_b32_u(0u, w4, 0x01040004u);
#endif
    return (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
}

STRATA_E4M3_HD uint32_t e4m3x2_hi_to_half2_x2m8_bits(uint32_t w4) {
#if STRATA_E4M3_PLAIN_HOST
    const uint32_t u = (w4 & 0xFF000000u) | ((w4 >> 8) & 0x0000FF00u);  // [b3, 0x00, b2, 0x00]
#else
    const uint32_t u = perm_b32_u(0u, w4, 0x03040204u);
#endif
    return (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
}

// Unpack 4 packed E4M3FN bytes into 2 packed FP16x2 words (each scaled by 2^-8):
// out.x = [b1|b0], out.y = [b3|b2] (low half = lower byte). NaN codes decode as documented above.
STRATA_E4M3_HD uint2 e4m3x4_to_half2x2_x2m8_bits(uint32_t w4) {
    return make_uint2(
        e4m3x2_lo_to_half2_x2m8_bits(w4),
        e4m3x2_hi_to_half2_x2m8_bits(w4)
    );
}

// ---------------------------------------------------------------------------
// 2. Safe UE8M0 scale conversion & * 256 fold (prevents the e >= 247 FP32 overflow!)
//
// UE8M0 encoding:
//   e == 0      -> 2^(-127) (FP32 subnormal: 0x00400000u)
//   e in 1..254 -> 2^(e - 127) (FP32 normal: e << 23)
//   e == 255    -> NaN / sentinel: yields +0.0f here whatever the sign or value being scaled
//                  (Strata block-32 packs treat it as 0.0f)
//
// When folding the 2^+8 compensation factor for e4m3x2_*_x2m8:
//   Fast range e in 0..246:     2^(e - 127) * 2^8 = 2^(e + 8 - 127) -> sub * bits((e + 8u) << 23), exact.
//   Extreme range e in 247..254: (e + 8) << 23 is Inf at 247 and sign garbage at 248..254, so
//   apply_ue8m0_x256_safe(sub, e) computes (sub * 256.0f) * 2^(e - 127): two exact power-of-2 steps.
// Both paths are exact (no rounding, sign preserved incl. -0.0) whenever the result is a normal FP32
// or an exactly representable subnormal; a result beyond the FP32 range overflows to +/-Inf like any
// FP32 multiply.
// ---------------------------------------------------------------------------

STRATA_E4M3_HD float ue8m0_to_f32_safe(uint32_t e) {
    e &= 0xFFu;
    if (e == 255u) return 0.0f;
    if (e == 0u) return bits_to_f32(0x00400000u);  // 2^-127
    return bits_to_f32(e << 23);
}

STRATA_E4M3_HD float apply_ue8m0_x256_safe(float sub, uint32_t e) {
    e &= 0xFFu;
    if (e == 255u) return 0.0f;
    if (e <= 246u) {
        return sub * bits_to_f32((e + 8u) << 23);
    }
    // Rare extreme exponents e in 247..254: keep both intermediates finite in FP32.
    return (sub * 256.0f) * bits_to_f32(e << 23);
}

#if !STRATA_E4M3_PLAIN_HOST
// ---------------------------------------------------------------------------
// 3. Lossless FP16-weight x FP32-activation FMA via v_fma_mix_f32 on gfx1030 (device only)
//
// Given a packed FP16x2 word `w_f16x2` and two FP32 activations `(x0, x1)`,
// accumulates acc + f32(w.lo) * x0 + f32(w.hi) * x1 with ZERO FP16 activation
// truncation. On gfx1030, v_fma_mix_f32 executes in 1 cycle at full FP32 rate.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fma_mix_f16x2_f32x2(
    uint32_t w_f16x2, float x0, float x1, float acc)
{
#if STRATA_L3_GFX10
    // op_sel:[0,0,0] op_sel_hi:[1,0,0] -> src0 = lo16(w_f16x2) promoted to f32, src1 = f32, src2 = f32
    // op_sel:[1,0,0] op_sel_hi:[1,0,0] -> src0 = hi16(w_f16x2) promoted to f32, src1 = f32, src2 = f32
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]"
        : "+v"(acc)
        : "v"(w_f16x2), "v"(x0));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
        : "+v"(acc)
        : "v"(w_f16x2), "v"(x1));
    return acc;
#else
    __half2 h2;
    __builtin_memcpy(&h2, &w_f16x2, sizeof(h2));
    const float2 wf = __half22float2(h2);
    return fmaf(wf.y, x1, fmaf(wf.x, x0, acc));
#endif
}
#endif  // !STRATA_E4M3_PLAIN_HOST

// Round-to-nearest-even FP32 -> BF16 (uint16_t) conversion (handles normal/subnormal/NaN).
STRATA_E4M3_HD uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = f32_to_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// ---------------------------------------------------------------------------
// 4. Scalar CPU reference for exhaustive FP64/FP32 parity testing
// ---------------------------------------------------------------------------
// Finite codes decode to the E4M3FN value (unscaled). Both NaN codes (0x7F and 0xFF) return +0.0f:
// the "finite pack" convention, NOT the +/-1.875 that the packed x2m8 decoders above produce.
STRATA_E4M3_HD float e4m3_byte_to_f32_ref(uint32_t b) {
    b &= 0xFFu;
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;  // E4M3FN NaN -> +0.0f in finite pack ref
    float mag;
    if (e == 0u) {
        mag = static_cast<float>(m) * (1.0f / 512.0f);  // 2^-6 * (m/8) = m * 2^-9
    } else {
        const float pow2 = bits_to_f32((e + 120u) << 23);  // 2^(e - 7)
        mag = pow2 * (1.0f + static_cast<float>(m) * 0.125f);
    }
    return s ? -mag : mag;
}

}  // namespace strata::quant
