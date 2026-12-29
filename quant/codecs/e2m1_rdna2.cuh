// quant/codecs/e2m1_rdna2.cuh - Header-only L3 LLM macro-intrinsics for RDNA 2 (gfx1030 / Wave32).
// Graduated from lab/therock-l3/e2m1_rdna2.cuh (status: WIN; Gate 0/1/2 verified).
// No -fgpu-rdc, zero STL/heap dependencies (header-only __device__ __forceinline__).
// Provides:
//   1. Branch-free E2M1 (FP4) -> half2 unpack via v_perm_b32 + 2-SGPR LUT (0 v_cndmask).
//   2. MUBUF buffer_load_dwordx4 + slc/dlc via LLVM native __builtin_amdgcn_raw_buffer_load_b128
//      + __builtin_amdgcn_make_buffer_rsrc (HW OOB zeroing AND compiler-tracked s_waitcnt vmcnt!).
//   3. 2-op BF16 -> FP32 unpack (uint16_t pair shift/mask).
//   4. Wave32 register reductions via v_permlane16_b32/v_permlanex16_b32, ds_swizzle_b32, __shfl_xor.
//   5. 4x multi-in-flight MUBUF prefetch (L3b WIN on gfx1030: +12.0% cold read, +6.7% cold GEMV;
//      <=64 VGPR / 16w, 0 spills, no warm regression).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
    defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
#define STRATA_L3_GFX10 1
#else
#define STRATA_L3_GFX10 0
#endif
#ifndef STRATA_L3_GFX10
#define STRATA_L3_GFX10 STRATA_L3_GFX10
#endif

namespace strata::quant {

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

#if STRATA_L3_GFX10
using buf_rsrc_t = __amdgpu_buffer_rsrc_t;
#else
struct buf_rsrc_t {
    const void* ptr;
    uint32_t size_bytes;
};
#endif

// ---------------------------------------------------------------------------
// Utility: zero-cost bit-casts (safe on both device and host)
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ float bits_to_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t f32_to_bits(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

// ---------------------------------------------------------------------------
// 1. Branch-free E2M1 (4-bit FP4: [s:3][e1:2][e0:1][m:0], bias=1) -> half2
//
// Exact FP16 bit patterns for all 16 E2M1 codes:
//   mag 0: +0.0 -> 0x0000    mag 4: +2.0 -> 0x4000
//   mag 1: +0.5 -> 0x3800    mag 5: +3.0 -> 0x4200
//   mag 2: +1.0 -> 0x3C00    mag 6: +4.0 -> 0x4400
//   mag 3: +1.5 -> 0x3E00    mag 7: +6.0 -> 0x4600
//   negatives (bit 3 = 1): high byte | 0x80 (preserves -0.0 -> 0x8000).
//
// Every E2M1 FP16 value has low byte == 0x00, which is already byte 0 of kE2M1LutLo.
// So a 2-SGPR LUT + v_perm_b32 builds both half16 magnitudes in a single instruction,
// then ORs the two sign bits with zero branches and zero v_cndmask.
// ---------------------------------------------------------------------------
static constexpr uint32_t kE2M1LutLo = 0x3E3C3800u;  // bytes 0..3: 0x00, 0x38, 0x3C, 0x3E
static constexpr uint32_t kE2M1LutHi = 0x46444240u;  // bytes 4..7: 0x40, 0x42, 0x44, 0x46

__host__ __device__ __forceinline__ uint32_t perm_b32_u(uint32_t hi, uint32_t lo, uint32_t sel) {
#if STRATA_L3_GFX10
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (i * 8)) & 0xFFu;
        uint32_t b = 0u;
        if (s < 4u) {
            b = (lo >> (s * 8u)) & 0xFFu;
        } else if (s < 8u) {
            b = (hi >> ((s - 4u) * 8u)) & 0xFFu;
        }
        out |= (b << (i * 8));
    }
    return out;
#endif
}

// Unpack low byte of `packed_byte` (nibble 0 = bits [3:0], nibble 1 = bits [7:4])
// into packed IEEE FP16 pair bits: lo16 = nibble 0, hi16 = nibble 1.
__host__ __device__ __forceinline__ uint32_t e2m1x2_to_half2_bits(uint32_t packed_byte) {
    const uint32_t sel = ((packed_byte & 0x07u) << 8) | ((packed_byte & 0x70u) << 20);
    const uint32_t mag = perm_b32_u(kE2M1LutHi, kE2M1LutLo, sel);
    const uint32_t sgn = ((packed_byte & 0x08u) << 12) | ((packed_byte & 0x80u) << 24);
    return mag | sgn;
}

__device__ __forceinline__ __half2 e2m1x2_to_half2(uint32_t packed_byte) {
    const uint32_t bits = e2m1x2_to_half2_bits(packed_byte);
    __half2 h2;
    __builtin_memcpy(&h2, &bits, sizeof(h2));
    return h2;
}

// Unpack 8 packed E2M1 nibbles (uint32_t) into 4 packed half2 words (uint4),
// reusing kE2M1LutLo / kE2M1LutHi across all 4 v_perm_b32 ops and eliminating
// redundant shift steps for bytes 1..3.
__host__ __device__ __forceinline__ uint4 e2m1x8_to_half2x4(uint32_t p) {
    const uint32_t sel0 = ((p <<  8) & 0x00000700u) | ((p << 20) & 0x07000000u);
    const uint32_t sgn0 = ((p << 12) & 0x00008000u) | ((p << 24) & 0x80000000u);
    const uint32_t sel1 = ( p        & 0x00000700u) | ((p << 12) & 0x07000000u);
    const uint32_t sgn1 = ((p <<  4) & 0x00008000u) | ((p << 16) & 0x80000000u);
    const uint32_t sel2 = ((p >>  8) & 0x00000700u) | ((p <<  4) & 0x07000000u);
    const uint32_t sgn2 = ((p >>  4) & 0x00008000u) | ((p <<  8) & 0x80000000u);
    const uint32_t sel3 = ((p >> 16) & 0x00000700u) | ((p >>  4) & 0x07000000u);
    const uint32_t sgn3 = ((p >> 12) & 0x00008000u) | ( p        & 0x80000000u);
    return make_uint4(
        perm_b32_u(kE2M1LutHi, kE2M1LutLo, sel0) | sgn0,
        perm_b32_u(kE2M1LutHi, kE2M1LutLo, sel1) | sgn1,
        perm_b32_u(kE2M1LutHi, kE2M1LutLo, sel2) | sgn2,
        perm_b32_u(kE2M1LutHi, kE2M1LutLo, sel3) | sgn3
    );
}

// Opt-in 12-VALU/word E2M1x8 -> half2x4 unpack (2x4-byte v_perm_b32 + gather perms
// with RDNA 2 selector 12 = 0x00 low byte). Prefer on register-tight dot8/dot16/decode
// paths; leave e2m1x8_to_half2x4 untouched for e2m1_t1's 4x prefetch loop (48 VGPR / 16w).
// Bit-identical to e2m1x8_to_half2x4 including -0.0 (0x8000).
__host__ __device__ __forceinline__ uint4 e2m1x8_to_half2x4_lean(uint32_t w) {
#if STRATA_L3_GFX10 && !defined(__gfx1010__)
    const uint32_t m_even = w & 0x07070707u;
    const uint32_t m_odd  = (w >> 4) & 0x07070707u;
    uint32_t p_even = __builtin_amdgcn_perm(kE2M1LutHi, kE2M1LutLo, m_even);
    uint32_t p_odd  = __builtin_amdgcn_perm(kE2M1LutHi, kE2M1LutLo, m_odd);
    p_even |= (w << 4) & 0x80808080u;
    p_odd  |= w & 0x80808080u;
    return make_uint4(
        __builtin_amdgcn_perm(p_odd, p_even, 0x040C000Cu),
        __builtin_amdgcn_perm(p_odd, p_even, 0x050C010Cu),
        __builtin_amdgcn_perm(p_odd, p_even, 0x060C020Cu),
        __builtin_amdgcn_perm(p_odd, p_even, 0x070C030Cu)
    );
#else
    return e2m1x8_to_half2x4(w);
#endif
}

// Unpack 4 packed E2M1 nibbles (low 16 bits of `nb`: nib0=[3:0], nib1=[7:4], nib2=[11:8], nib3=[15:12])
// into 4 packed signed int8 bytes holding (2 * E2M1) in [-12, +12].
// 7-op RDNA2 sequence: v_perm_b32 nibble spread + pos/neg LUT perms + sign mask perm + v_bfi_b32.
// All v_perm_b32 selectors are strictly in 0..7 (safe across gfx101x/gfx103x/gfx11xx/gfx12xx).
static constexpr uint32_t kE2M1I8PosLo = 0x03020100u;  // 2 * {0.0, 0.5, 1.0, 1.5} = {0, 1, 2, 3}
static constexpr uint32_t kE2M1I8PosHi = 0x0C080604u;  // 2 * {2.0, 3.0, 4.0, 6.0} = {4, 6, 8, 12}
static constexpr uint32_t kE2M1I8NegLo = 0xFDFEFF00u;  // {0, -1, -2, -3}
static constexpr uint32_t kE2M1I8NegHi = 0xF4F8FAFCu;  // {-4, -6, -8, -12}

__host__ __device__ __forceinline__ uint32_t e2m1x4_to_i8x4_rdna2(uint32_t nb) {
    const uint32_t p = perm_b32_u(nb >> 4, nb, 0x05010400u);
    const uint32_t mag_sel = p & 0x07070707u;
    const uint32_t pos = perm_b32_u(kE2M1I8PosHi, kE2M1I8PosLo, mag_sel);
    const uint32_t neg = perm_b32_u(kE2M1I8NegHi, kE2M1I8NegLo, mag_sel);
    const uint32_t mask = perm_b32_u(0u, 0x0000FF00u, (p >> 3) & 0x01010101u);
    return (neg & mask) | (pos & ~mask);
}

// Scalar reference helper for CPU parity verification.
__host__ __device__ __forceinline__ float e2m1_nibble_to_f32_ref(uint32_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

// ---------------------------------------------------------------------------
// 2. MUBUF buffer_load_dwordx4 + slc / dlc with 4-SGPR raw buffer descriptor
//
// GFX10/RDNA2 word3 = 0x31014000u:
//   OOB_SELECT     = 3 (bits 29:28) -> raw byte-based bounds check (num_records),
//                                      HW returns 0 on OOB reads.
//   RESOURCE_LEVEL = 1 (bit 24)
//   FORMAT         = UFMT_32_FLOAT (0x14 << 12 = 0x00014000u)
// Verified against amd-llvm SIInstrInfo::getDefaultRsrcDataFormat() and
// composable_kernel CK_BUFFER_RESOURCE_3RD_DWORD for gfx101*/gfx103*.
// (Note: 0x00020000u is GFX9 encoding and leaves OOB_SELECT=0 on gfx1030!)
//
// Uses LLVM's native __builtin_amdgcn_make_buffer_rsrc +
// __builtin_amdgcn_raw_buffer_load_b128 (NOT inline asm!) so SIInsertWaitcnts
// emits exact pipelined s_waitcnt vmcnt(N) waits instead of silently omitting them.
// ---------------------------------------------------------------------------
static constexpr uint32_t kGfx10BufRsrcWord3 = 0x31014000u;

__device__ __forceinline__ buf_rsrc_t make_mubuf_desc(const void* ptr, uint32_t size_bytes) {
#if STRATA_L3_GFX10
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(ptr),
        /*stride=*/0,
        static_cast<uint64_t>(size_bytes),
        static_cast<int>(kGfx10BufRsrcWord3)
    );
#else
    return buf_rsrc_t{ ptr, size_bytes };
#endif
}

// Matches llvm::AMDGPU::CPol in SIDefines.h (pre-GFX12).
enum class MubufCache : int {
    Default = 0,
    Glc     = 1,
    Slc     = 2,
    Dlc     = 4,
    SlcDlc  = 6,
};

template <MubufCache Policy = MubufCache::Slc>
__device__ __forceinline__ uint4 buffer_load_x4(buf_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
#if STRATA_L3_GFX10
    const u32x4_t out = __builtin_amdgcn_raw_buffer_load_b128(
        rsrc,
        static_cast<int>(voff),
        static_cast<int>(soff),
        static_cast<int>(Policy)
    );
    return make_uint4(out[0], out[1], out[2], out[3]);
#else
    const uint8_t* base = static_cast<const uint8_t*>(rsrc.ptr);
    const uint64_t off = static_cast<uint64_t>(voff) + static_cast<uint64_t>(soff);
    uint32_t d[4] = {0u, 0u, 0u, 0u};
    for (int i = 0; i < 4; ++i) {
        if (off + i * 4u + 4u <= rsrc.size_bytes) {
            __builtin_memcpy(&d[i], base + off + i * 4u, 4u);
        }
    }
    return make_uint4(d[0], d[1], d[2], d[3]);
#endif
}

__device__ __forceinline__ uint4 buffer_load_x4_slc(buf_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return buffer_load_x4<MubufCache::Slc>(rsrc, voff, soff);
}

__device__ __forceinline__ uint4 buffer_load_x4_dlc(buf_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return buffer_load_x4<MubufCache::Dlc>(rsrc, voff, soff);
}

__device__ __forceinline__ uint4 buffer_load_x4_slc_dlc(buf_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return buffer_load_x4<MubufCache::SlcDlc>(rsrc, voff, soff);
}

// ---------------------------------------------------------------------------
// 3. 2-op BF16 -> FP32 unpack (uint16_t pair shift / mask)
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

// Unpack packed BF16 pair (lo16 = first element, hi16 = second element) into float2.
// On gfx1030: v_lshlrev_b32 (<< 16) + v_and_b32 (& 0xFFFF0000u) = 2 VALU ops.
__host__ __device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t packed_bf16x2) {
    const uint32_t lo_bits = packed_bf16x2 << 16;
    const uint32_t hi_bits = packed_bf16x2 & 0xFFFF0000u;
    return make_float2(bits_to_f32(lo_bits), bits_to_f32(hi_bits));
}

// ---------------------------------------------------------------------------
// 4. Wave32 register reductions (RDNA 2: two 16-lane halves)
// ---------------------------------------------------------------------------

// Pure VALU butterfly using v_permlane16_b32 (xor 1,2,4,8) + v_permlanex16_b32 (xor 16).
// Zero LDS usage and zero s_waitcnt lgkmcnt.
// bound_ctrl=true, fetch_inactive=false -> inactive lanes contribute 0.0f.
__device__ __forceinline__ float wave32_reduce_sum_permlane(float v) {
#if STRATA_L3_GFX10
    uint32_t b;
    // xor 1:  0..7 <- 1,0,3,2,5,4,7,6 | 8..15 <- 9,8,B,A,D,C,F,E
    b = __builtin_amdgcn_permlane16(0u, f32_to_bits(v), 0x67452301u, 0xEFCDAB89u, false, true);
    v += bits_to_f32(b);
    // xor 2:  0..7 <- 2,3,0,1,6,7,4,5 | 8..15 <- A,B,8,9,E,F,C,D
    b = __builtin_amdgcn_permlane16(0u, f32_to_bits(v), 0x54761032u, 0xDCFE98BAu, false, true);
    v += bits_to_f32(b);
    // xor 4:  0..7 <- 4,5,6,7,0,1,2,3 | 8..15 <- C,D,E,F,8,9,A,B
    b = __builtin_amdgcn_permlane16(0u, f32_to_bits(v), 0x32107654u, 0xBA98FEDCu, false, true);
    v += bits_to_f32(b);
    // xor 8:  0..7 <- 8..F            | 8..15 <- 0..7
    b = __builtin_amdgcn_permlane16(0u, f32_to_bits(v), 0xFEDCBA98u, 0x76543210u, false, true);
    v += bits_to_f32(b);
    // xor 16: exchange lane halves (identity index in opposite 16-lane half)
    b = __builtin_amdgcn_permlanex16(0u, f32_to_bits(v), 0x76543210u, 0xFEDCBA98u, false, true);
    v += bits_to_f32(b);
    return v;
#else
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
#endif
}

// ds_swizzle_b32 XOR butterfly: bitmode offset = (xor_mask << 10) | 0x1Fu.
// Full 32-lane coverage via 5-bit XOR mask without allocating LDS storage.
// Note: emits 5 s_waitcnt lgkmcnt(0) stalls on gfx1030 (DS pipe).
__device__ __forceinline__ float wave32_reduce_sum_swizzle(float v) {
#if STRATA_L3_GFX10
    v += bits_to_f32(static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(f32_to_bits(v)), 0x041F))); // xor 1
    v += bits_to_f32(static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(f32_to_bits(v)), 0x081F))); // xor 2
    v += bits_to_f32(static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(f32_to_bits(v)), 0x101F))); // xor 4
    v += bits_to_f32(static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(f32_to_bits(v)), 0x201F))); // xor 8
    v += bits_to_f32(static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(f32_to_bits(v)), 0x401F))); // xor 16
    return v;
#else
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
#endif
}

// Standard __shfl_xor baseline for Wave32.
// Note: LLVM 24 lowers this to 1x v_permlanex16_b32 + 3x fused v_add_f32_dpp + 1x v_mov_b32_dpp (0 lgkmcnt!).
__device__ __forceinline__ float wave32_reduce_sum_shfl(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// Helper: v_dot2_f32_f16 (FP16 pair dot product with FP32 accumulate).
__device__ __forceinline__ float dot2_f16_acc(uint32_t w_f16x2, uint32_t x_f16x2, float acc) {
    f16x2_t w, x;
    __builtin_memcpy(&w, &w_f16x2, sizeof(w));
    __builtin_memcpy(&x, &x_f16x2, sizeof(x));
#if STRATA_L3_GFX10 && !defined(__gfx1010__)
    return __builtin_amdgcn_fdot2(w, x, acc, false);
#else
    return acc + static_cast<float>(w[0]) * static_cast<float>(x[0])
               + static_cast<float>(w[1]) * static_cast<float>(x[1]);
#endif
}

// ---------------------------------------------------------------------------
// 5. 4x multi-in-flight MUBUF prefetch (L3b WIN on gfx1030; <=64 VGPR / 16w)
//
// Graduated from lab/therock-l3-prefetch/ (status: WIN; RX 6800 gfx1030):
//   Cold 576 MiB pure read: 306.6 -> 343.5 GB/s (+12.0%, slc) / 341.8 (+11.5%, cached)
//   Cold 576 MiB E2M1 GEMV: 303.5 -> 323.8 GB/s (+6.7%, cached) / 323.1 (+6.5%, slc)
//   Warm 64 MiB E2M1 GEMV:  652.6 -> 656.9 GB/s (+0.7%, cached)
// The 2x double-buffered path hit a 67-VGPR (12w) cliff and is intentionally omitted.
// ---------------------------------------------------------------------------

// Uniform SGPR row index for Wave32 kernels mapping 1 wave per row.
// Returns -1 when row >= n_rows.
template <int WavesPerBlock = 2>
__device__ __forceinline__ int wave_row_sgpr(int n_rows) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
#if STRATA_L3_GFX10
    const int row = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x) * WavesPerBlock + wave);
#else
    const int row = static_cast<int>(blockIdx.x) * WavesPerBlock + wave;
#endif
    return (row < n_rows) ? row : -1;
}

// Unpack 32 E2M1 weights (uint4 = 4x uint32_t of 8 nibbles) and accumulate 16x dot2_f16_acc.
__device__ __forceinline__ float dot_e2m1_chunk(
    uint4 w4,
    uint4 x0, uint4 x1, uint4 x2, uint4 x3,
    float acc
) {
    const uint4 hw0 = e2m1x8_to_half2x4(w4.x);
    acc = dot2_f16_acc(hw0.x, x0.x, acc);
    acc = dot2_f16_acc(hw0.y, x0.y, acc);
    acc = dot2_f16_acc(hw0.z, x0.z, acc);
    acc = dot2_f16_acc(hw0.w, x0.w, acc);

    const uint4 hw1 = e2m1x8_to_half2x4(w4.y);
    acc = dot2_f16_acc(hw1.x, x1.x, acc);
    acc = dot2_f16_acc(hw1.y, x1.y, acc);
    acc = dot2_f16_acc(hw1.z, x1.z, acc);
    acc = dot2_f16_acc(hw1.w, x1.w, acc);

    const uint4 hw2 = e2m1x8_to_half2x4(w4.z);
    acc = dot2_f16_acc(hw2.x, x2.x, acc);
    acc = dot2_f16_acc(hw2.y, x2.y, acc);
    acc = dot2_f16_acc(hw2.z, x2.z, acc);
    acc = dot2_f16_acc(hw2.w, x2.w, acc);

    const uint4 hw3 = e2m1x8_to_half2x4(w4.w);
    acc = dot2_f16_acc(hw3.x, x3.x, acc);
    acc = dot2_f16_acc(hw3.y, x3.y, acc);
    acc = dot2_f16_acc(hw3.z, x3.z, acc);
    acc = dot2_f16_acc(hw3.w, x3.w, acc);
    return acc;
}

// Load 4x resident FP16 half2x4 vectors matching one uint4 E2M1 weight chunk and accumulate.
template <MubufCache XPol = MubufCache::Default>
__device__ __forceinline__ float load_x_and_dot_e2m1(
    uint4 w4,
    buf_rsrc_t x_desc,
    uint32_t idx,
    float acc
) {
    const uint4 x0 = buffer_load_x4<XPol>(x_desc, (idx + 0u) * 16u);
    const uint4 x1 = buffer_load_x4<XPol>(x_desc, (idx + 1u) * 16u);
    const uint4 x2 = buffer_load_x4<XPol>(x_desc, (idx + 2u) * 16u);
    const uint4 x3 = buffer_load_x4<XPol>(x_desc, (idx + 3u) * 16u);
    return dot_e2m1_chunk(w4, x0, x1, x2, x3, acc);
}

// 4x quad-buffered Wave32 MUBUF streaming loop (128 uint32_t words / 512 B per stage).
// Keeps 3 loads prefetched ahead and issues the 4th before consuming stage 0,
// matching the L3b winning 4x schedule (48 VGPR / 16w GEMV, 32 VGPR / 16w pure read on gfx1030).
// Precondition: k_words > 0 && (k_words % 512 == 0).
// Consumer signature: void(uint4 w4, uint32_t idx) where idx is word offset in [0, k_words).
template <MubufCache WPol = MubufCache::Default, typename ConsumeFn>
__device__ __forceinline__ void mubuf_prefetch_4x(
    buf_rsrc_t w_desc,
    uint32_t lane,
    int k_words,
    ConsumeFn&& consume
) {
    const uint32_t lane4 = (lane & 31u) * 4u;

    uint4 w0 = buffer_load_x4<WPol>(w_desc, (0u + lane4) * 4u);
    uint4 w1 = buffer_load_x4<WPol>(w_desc, (128u + lane4) * 4u);
    uint4 w2 = buffer_load_x4<WPol>(w_desc, (256u + lane4) * 4u);

    int base = 0;
    for (; base + 512 < k_words; base += 512) {
        const uint32_t b = static_cast<uint32_t>(base);
        uint4 w3 = buffer_load_x4<WPol>(w_desc, (b + 384u + lane4) * 4u);
        consume(w0, b + 0u + lane4);

        w0 = buffer_load_x4<WPol>(w_desc, (b + 512u + lane4) * 4u);
        consume(w1, b + 128u + lane4);

        w1 = buffer_load_x4<WPol>(w_desc, (b + 640u + lane4) * 4u);
        consume(w2, b + 256u + lane4);

        w2 = buffer_load_x4<WPol>(w_desc, (b + 768u + lane4) * 4u);
        consume(w3, b + 384u + lane4);
    }
    const uint32_t b = static_cast<uint32_t>(base);
    uint4 w3 = buffer_load_x4<WPol>(w_desc, (b + 384u + lane4) * 4u);
    consume(w0, b + 0u + lane4);
    consume(w1, b + 128u + lane4);
    consume(w2, b + 256u + lane4);
    consume(w3, b + 384u + lane4);
}

// Pure 4x streaming MUBUF XOR-fold (matches L3b cold-read winner: 343.5 GB/s with Slc).
// Precondition: k_words > 0 && (k_words % 512 == 0).
template <MubufCache WPol = MubufCache::Slc>
__device__ __forceinline__ uint32_t mubuf_read_xor_4x(
    buf_rsrc_t w_desc,
    uint32_t lane,
    int k_words
) {
    uint32_t acc = 0u;
    mubuf_prefetch_4x<WPol>(w_desc, lane, k_words, [&](uint4 v, uint32_t) {
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    });
    return acc;
}

// Fused 4x-prefetched Wave32 E2M1 GEMV row dot product + permlane reduction.
// Matches L3b GEMV winner: 323.8 GB/s cold / 656.9 GB/s warm with Default/Default.
// Precondition: k_words > 0 && (k_words % 512 == 0).
template <MubufCache WPol = MubufCache::Default, MubufCache XPol = MubufCache::Default>
__device__ __forceinline__ float e2m1_gemv_row_4x(
    buf_rsrc_t w_desc,
    buf_rsrc_t x_desc,
    uint32_t lane,
    int k_words
) {
    float acc = 0.0f;
    mubuf_prefetch_4x<WPol>(w_desc, lane, k_words, [&](uint4 w4, uint32_t idx) {
        acc = load_x_and_dot_e2m1<XPol>(w4, x_desc, idx, acc);
    });
    return wave32_reduce_sum_permlane(acc);
}

}  // namespace strata::quant
