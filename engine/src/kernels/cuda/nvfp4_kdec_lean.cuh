// engine/src/kernels/cuda/nvfp4_kdec_lean.cuh
//
// Lean branch-free NVFP4 (E2M1) decode for RDNA2 (gfx1030, wave32): 8 nibbles of one 32-bit K/V word -> 4 half2 words,
// bit-exact fp16, no scale (the UE4M3 group scale stays outside, in the caller's FP32 FMA).  Standard NVFP4 layout:
// low nibble of byte j = even element 2j, high nibble = odd element 2j+1; out.v[j] = half2(even, odd).
//
// Why it is cheaper than nvfp4_rdna2.cuh's nvfp4_nibbles_to_h2_u32 (9 VALU per 2 values in the kernel, 33 per 8 values
// when four of them are compiled together; 12 per 8 values here):
//   * The engine path builds a perm selector per PAIR (shifts + masks) and then looks 2 values up; here the magnitude
//     word mEven = w & 0x07070707 IS the selector of one v_perm that looks 4 values up at once, and a second v_perm does
//     the same for the odd nibbles.  No selector is ever built: 8 lookups in 2 VALU + 3 VALU of masks/shift.
//   * All fp16 low bytes are 0x00 and the sign lives in bit 7 of the high byte, so each 4-value perm result only needs the
//     sign OR'ed into bit 7 of its bytes - one v_and_or per perm (the even nibbles' sign bit is bit 3 of the byte, so it
//     takes one v_lshlrev first).
//   * One gather v_perm per OUTPUT moves the two value bytes into bytes 1 and 3 of the half2 word; its bytes 0 and 2 use
//     selector value 12, which the hardware defines as "output byte 0x00" ("RDNA 2" ISA, V_PERM_B32 opcode 836:
//     sel 0-7 = byte, 8-11 = sign-replicate of byte 1/3/5/7, 12 = 0x00, 13-15 = 0xFF): the fp16 low bytes for free.
//     Written with `& 0xFF00FF00` instead, clang folds the AND into those same selector bytes (identical code), so
//     the explicit form only states what the compiler does anyway.
//   Static counts, system hipcc (clang 24) -O3 --offload-arch=gfx1030, decode-only loop (H-L1k-decode.md §3):
//     engine nvfp4_unpack2_fp16x2 x4   : 33-34 VALU per word; 9 per pair = 36-39 in the kernel (F-w32 §2.2)
//     kdec8_lean        (this, best)  : 12 VALU per word (1.5 per value; 6 perm + 2 shift + 4 and/or)
//     kdec8_split_sign  (runner-up)   : 20 VALU per word
//     kdec8_swar        (bit arith.)  : 35 VALU per word - evaluated and rejected, kept for the test's ledger.
//   Every LOOKUP index is 0..7; the only selector values above 7 are the 12s that produce zero bytes.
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

namespace strata::kernels::nvfp4::kdec {

// The 8 positive E2M1 magnitudes as fp16 high bytes (the low bytes are 0x00): the 8-byte table in 2 dwords, little-endian,
// the constants the engine's LUT uses.  __builtin_amdgcn_perm(src0, src1, sel): result byte i = byte sel[i] of
// {src1 (bytes 0..3), src0 (bytes 4..7)}; sel[i] = 12 gives 0x00.
constexpr uint32_t kTblLo = 0x3E3C3800u;   // bytes 00 38 3C 3E : +0.0 +0.5 +1.0 +1.5
constexpr uint32_t kTblHi = 0x46444240u;   // bytes 40 42 44 46 : +2.0 +3.0 +4.0 +6.0
constexpr uint32_t kZero2 = 0x000C000Cu;   // gather selectors' bytes 0 and 2: the hardware's zero byte (bytes 1, 3 = 0)

struct Word8 {          // 8 decoded elements: v[j] = half2(even 2j, odd 2j+1), raw fp16x2 bits
    uint32_t v[4];
};

// ---------------------------------------------------------------------------
// (1) kdec8_lean - "split": two 4-value table perms, the sign folded into them, one gather perm per output.  12 VALU.
// ---------------------------------------------------------------------------
//   w        = nibbles n0..n7 (n_j = element j; n_2j is the low nibble of byte j)
//   mEven    = w & 0x07070707            bytes = magnitudes of n0 n2 n4 n6                      1 VALU
//   mOdd     = (w >> 4) & 0x07070707     bytes = magnitudes of n1 n3 n5 n7                      2 VALU
//   pEven    = perm(T, mEven)            bytes = { T[n0] T[n2] T[n4] T[n6] }                    1 VALU
//   pOdd     = perm(T, mOdd)             bytes = { T[n1] T[n3] T[n5] T[n7] }                    1 VALU
//   pEven   |= (w << 4) & 0x80808080     bit 3 of byte j (sign of n_j) -> bit 7 of byte j        2 VALU
//   pOdd    |= w & 0x80808080            bit 7 of byte j (sign of n_j+1) already in place        1 VALU
//   v[j]     = perm(pOdd, pEven, sel_j)  sel_j = bytes {12, j, 12, 4+j}                          1 VALU x 4
//           = { 0, pEven[j], 0, pOdd[j] } = half2(n_2j, n_2j+1), the sign at fp16 bit 15
__device__ __forceinline__ Word8 kdec8_lean(uint32_t w) {
    Word8 r;
#if defined(STRATA_L3_GFX10) && STRATA_L3_GFX10 && !defined(__gfx1010__)
    const uint4 hw = strata::quant::e2m1x8_to_half2x4_lean(w);
    r.v[0] = hw.x;
    r.v[1] = hw.y;
    r.v[2] = hw.z;
    r.v[3] = hw.w;
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const uint32_t mEven = w & 0x07070707u;
    const uint32_t mOdd  = (w >> 4) & 0x07070707u;
    uint32_t pEven = __builtin_amdgcn_perm(kTblHi, kTblLo, mEven);
    uint32_t pOdd  = __builtin_amdgcn_perm(kTblHi, kTblLo, mOdd);
    pEven |= (w << 4) & 0x80808080u;
    pOdd  |= w & 0x80808080u;
    r.v[0] = __builtin_amdgcn_perm(pOdd, pEven, 0x040C000Cu);
    r.v[1] = __builtin_amdgcn_perm(pOdd, pEven, 0x050C010Cu);
    r.v[2] = __builtin_amdgcn_perm(pOdd, pEven, 0x060C020Cu);
    r.v[3] = __builtin_amdgcn_perm(pOdd, pEven, 0x070C030Cu);
#else
    static constexpr uint32_t kHi[8] = {0x00u, 0x38u, 0x3Cu, 0x3Eu, 0x40u, 0x42u, 0x44u, 0x46u};
    for (int j = 0; j < 4; ++j) {
        const uint32_t lo = (w >> (8 * j)) & 15u, hi = (w >> (8 * j + 4)) & 15u;
        r.v[j] = (kHi[lo & 7u] << 8) | ((lo & 8u) << 12) | (kHi[hi & 7u] << 24) | ((hi & 8u) << 28);
    }
#endif
    return r;
}

// ---------------------------------------------------------------------------
// (2) kdec8_split_sign - runner-up, 20 VALU: the same two table perms WITHOUT the sign folded in; a third perm per
//     output gathers the two sign bytes (sEven/sOdd: 0x80 per signed nibble, zero bytes from selector 12) and a v_or
//     joins it to the value gather: 3 VALU per output instead of 1, for 3 VALU less setup.  Listed so the ledger has
//     the "sign by perm" alternative counted.
// ---------------------------------------------------------------------------
__device__ __forceinline__ Word8 kdec8_split_sign(uint32_t w) {
    Word8 r;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const uint32_t mEven = w & 0x07070707u;            // bytes m0 m2 m4 m6
    const uint32_t mOdd  = (w >> 4) & 0x07070707u;     // bytes m1 m3 m5 m7
    const uint32_t pEven = __builtin_amdgcn_perm(kTblHi, kTblLo, mEven);
    const uint32_t pOdd  = __builtin_amdgcn_perm(kTblHi, kTblLo, mOdd);
    const uint32_t sEven = (w << 4) & 0x80808080u;     // bytes: sign of n0 n2 n4 n6
    const uint32_t sOdd  = w & 0x80808080u;            // bytes: sign of n1 n3 n5 n7
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t g = __builtin_amdgcn_perm(pOdd, pEven, kZero2 | (uint32_t) (4 + j) << 24 | (uint32_t) j << 8);
        const uint32_t s = __builtin_amdgcn_perm(sEven, sOdd, kZero2 | (uint32_t) j << 24 | (uint32_t) (4 + j) << 8);
        r.v[j] = g | s;                                // { 0, pEven[j] | sEven[j], 0, pOdd[j] | sOdd[j] }
    }
#else
    r = kdec8_lean(w);
#endif
    return r;
}

// ---------------------------------------------------------------------------
// (3) kdec8_swar - bit arithmetic (SWAR, 4 magnitudes per word), evaluated and REJECTED: 35 VALU per word.  Kept so the
//     test's ledger shows the count.  For a magnitude m = 4a + 2b + c:
//       fp16 = ((14 + (m >> 1)) << 10) | (((m & 1) & (m != 1)) << 9) | sign << 15
//     exponent 14 + (m >> 1): 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 for m = 1..7; mantissa bit = c & (a | b) (1.5, 3.0, 6.0);
//     and the whole magnitude forced to zero for m = 0.  The two per-field predicates [m != 0], [m >= 2] plus the
//     per-byte zero mask are 8 of the 15 VALU per 4-field word; the LUT gets all of them for free.
// ---------------------------------------------------------------------------
__device__ __forceinline__ Word8 kdec8_swar(uint32_t w) {
    Word8 r;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    auto hi4 = [](uint32_t x) {                        // x: 4 magnitudes (<= 7) in the low 3 bits of each byte -> fp16 hi bytes
        const uint32_t mr  = (x >> 1) & 0x03030303u;   // bits 1:0 of a byte = m >> 1
        const uint32_t mr2 = mr >> 1;                  // bit 0 = m >> 2
        const uint32_t nz2 = (mr | mr2) & 0x01010101u;         // [m >= 2] per byte
        const uint32_t nz3 = (x | mr | mr2) & 0x01010101u;     // [m != 0] per byte
        const uint32_t p   = x & nz2;                  // mantissa bit = (m & 1) & [m >= 2]
        const uint32_t e   = mr + 0x0E0E0E0Eu;         // 14 + (m >> 1), no byte carry (<= 17)
        uint32_t hi = (e << 2) | (p << 1);             // (exp << 2) | (mant << 1) = the hi byte, before the m = 0 case
        hi &= (nz3 << 8) - nz3;                        // 0xFF per non-zero byte, 0x00 per zero byte (nz3 * 255)
        return hi;
    };
    const uint32_t pEven = hi4(w & 0x07070707u) | ((w << 4) & 0x80808080u);
    const uint32_t pOdd  = hi4((w >> 4) & 0x07070707u) | (w & 0x80808080u);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        r.v[j] = __builtin_amdgcn_perm(pOdd, pEven, kZero2 | (uint32_t) (4 + j) << 24 | (uint32_t) j << 8);
#else
    r = kdec8_lean(w);
#endif
    return r;
}

}  // namespace strata::kernels::nvfp4::kdec
