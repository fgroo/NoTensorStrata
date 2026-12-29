#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>

// ============================================================================
// 1. Architecture & Wave32 / sdot4 Guards (gfx1030 / RDNA2)
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__)
#  if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
      defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
#    define DF2_RDNA2_SDOT4 1
#  endif
#  if defined(__AMDGCN_WAVEFRONT_SIZE)
     static_assert(__AMDGCN_WAVEFRONT_SIZE == 32,
                   "df2_nvfp4_gfx1030.cuh requires Wave32 (gfx1030)");
#  endif
#endif

constexpr int DF2_WARP_SIZE = 32;

// Standard ggml Q8_1 block (32 int8 activations + half2{d, s}).
// NVFP4 is zero-symmetric, so only ds.x (d) is needed.
struct df2_block_q8_1 {
    __half2 ds;      // low = d (scale), high = s (unused for NVFP4)
    int8_t  qs[32];  // offset 4 -> 4-byte aligned, NOT 16-byte aligned
};
static_assert(sizeof(df2_block_q8_1) == 36, "Unexpected block_q8_1 size");

// Native gfx1030 signed 4x int8 dot product: c + sum_{i=0..3} a[i] * b[i]
__device__ __forceinline__ int32_t sdot4_gfx1030(int32_t a, int32_t b, int32_t c) {
#if defined(DF2_RDNA2_SDOT4)
    return __builtin_amdgcn_sdot4(a, b, c, false); // clamp=false matches __dp4a
#else
    // Portable fallback (verify with llvm-objdump that this path is NOT hit on gfx1030)
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int8_t va = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
        int8_t vb = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
        acc += static_cast<int32_t>(va) * static_cast<int32_t>(vb);
    }
    return acc;
#endif
}

// Wave32 butterfly sum reduction (handles ROCm 6.2+ 64-bit warp masks cleanly)
__device__ __forceinline__ float warp_reduce_sum_w32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#if defined(HIP_ENABLE_WARP_SYNC_BUILTINS)
        v += __shfl_xor_sync(0xFFFFFFFFULL, v, offset, DF2_WARP_SIZE);
#else
        v += __shfl_xor(v, offset, DF2_WARP_SIZE);
#endif
    }
    return v;
}

// ============================================================================
// 2. Branchless FP8 E4M3FN -> FP32 Scale Decoder
//    E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa (finite max 448.0, no Inf)
// ============================================================================

__device__ __forceinline__ float e4m3fn_to_fp32(uint8_t u) {
    const uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24;
    const uint32_t exp  = (u >> 3) & 0x0Fu;
    const uint32_t mant = u       & 0x07u;

    // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
    const uint32_t norm_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    const float    norm_val  = __uint_as_float(norm_bits);

    // Subnormal (exp == 0): (-1)^s * mant * 2^-9  (exact for mant=0..7)
    const float    sub_mag   = static_cast<float>(mant) * 0x1.0p-9f;
    const float    sub_val   = __uint_as_float(sign | __float_as_uint(sub_mag));

    return (exp == 0u) ? sub_val : norm_val; // compiles to v_cndmask_b32
}

// ============================================================================
// 3. E2M1 -> int8x4 (scaled by 2x) via Native v_perm_b32
//    Exact 2x integer table:
//      mag 0..7 -> pos { 0,  1,  2,  3,  4,  6,  8,  12 }
//      mag 0..7 -> neg { 0, -1, -2, -3, -4, -6, -8, -12 }
//    Multiplying the final row sum by 0.5f cancels the exact 2x factor.
// ============================================================================

// Decodes 4 nibbles sitting in the low 4 bits of each byte of `nib4`
// into 4 signed int8 values packed in an int32_t.
__device__ __forceinline__ int32_t decode_e2m1_4x_int8(uint32_t nib4) {
    const uint32_t mag = nib4 & 0x07070707u;

    // v_perm_b32(S0, S1, sel): bytes 0..3 from S1, bytes 4..7 from S0
    // pos: [0..3] = {0, 1, 2, 3},     [4..7] = {4, 6, 8, 12}
    // neg: [0..3] = {0, -1, -2, -3},  [4..7] = {-4, -6, -8, -12}
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);

    // Per-byte sign mask: 0xFF if nibble bit 3 is set, else 0x00 (carry-free mod 2^32)
    const uint32_t s        = (nib4 >> 3) & 0x01010101u;
    const uint32_t neg_mask = (s << 8) - s;

    // Compiles to single v_bfi_b32; -0.0 (0x8) maps cleanly to 0x00 with zero carry
    return static_cast<int32_t>((pos & ~neg_mask) | (neg & neg_mask));
}

// Unpacks 4 packed fp4x2 bytes (8 consecutive weights) into two int8x4 words:
//   v03 = {w0, w1, w2, w3},  v47 = {w4, w5, w6, w7}
// Assumes standard NVFP4 interleaved fp4x2 packing: byte i = (w[2i] | w[2i+1]<<4).
__device__ __forceinline__ void unpack_nvfp4_8x_int8(
        uint32_t packed_fp4x2,
        int32_t &v03,
        int32_t &v47) {
    const uint32_t w_even = static_cast<uint32_t>(
        decode_e2m1_4x_int8(packed_fp4x2 & 0x0F0F0F0Fu));         // {w0, w2, w4, w6}
    const uint32_t w_odd  = static_cast<uint32_t>(
        decode_e2m1_4x_int8((packed_fp4x2 >> 4) & 0x0F0F0F0Fu));  // {w1, w3, w5, w7}

    // Interleave {even, odd} back to canonical element order matching Q8_1
    v03 = static_cast<int32_t>(__builtin_amdgcn_perm(w_odd, w_even, 0x05010400u));
    v47 = static_cast<int32_t>(__builtin_amdgcn_perm(w_odd, w_even, 0x07030602u));
}

// ============================================================================
// 4. Single 32-Element Dot-Product Helper (2 NVFP4 sub-blocks x 1 Q8_1 block)
//    Note: returns 2x scaled dot product; apply (0.5f * tensor_scale) once at end.
// ============================================================================

__device__ __forceinline__ float nvfp4_q8_1_dot32_x2(
        uint4                 w16,     // 16 bytes = 32 packed E2M1 weights
        uint16_t              s01,     // 2x FP8 E4M3 scales (lo=0..15, hi=16..31)
        const df2_block_q8_1 &x_blk) {
    int32_t xq[8];
    __builtin_memcpy(xq, x_blk.qs, sizeof(xq)); // compiles to 8x aligned 32-bit loads

    int32_t w0, w1, w2, w3;

    // Sub-block 0: elements 0..15
    unpack_nvfp4_8x_int8(w16.x, w0, w1);
    unpack_nvfp4_8x_int8(w16.y, w2, w3);
    int32_t dot0 = 0;
    dot0 = sdot4_gfx1030(w0, xq[0], dot0);
    dot0 = sdot4_gfx1030(w1, xq[1], dot0);
    dot0 = sdot4_gfx1030(w2, xq[2], dot0);
    dot0 = sdot4_gfx1030(w3, xq[3], dot0);

    // Sub-block 1: elements 16..31
    unpack_nvfp4_8x_int8(w16.z, w0, w1);
    unpack_nvfp4_8x_int8(w16.w, w2, w3);
    int32_t dot1 = 0;
    dot1 = sdot4_gfx1030(w0, xq[4], dot1);
    dot1 = sdot4_gfx1030(w1, xq[5], dot1);
    dot1 = sdot4_gfx1030(w2, xq[6], dot1);
    dot1 = sdot4_gfx1030(w3, xq[7], dot1);

    const float sc0 = e4m3fn_to_fp32(static_cast<uint8_t>(s01 & 0xFFu));
    const float sc1 = e4m3fn_to_fp32(static_cast<uint8_t>(s01 >> 8));
    const float dx  = __low2float(x_blk.ds);

    return dx * fmaf(sc0, static_cast<float>(dot0), sc1 * static_cast<float>(dot1));
}

// ============================================================================
// 5. Wave32 Multi-Token MMVQ Kernel for Dflash2Drafter
//    Computes Y[m, row] = dot(W_nvfp4[row, :], X_q8[m, :]) for m in [0..BATCH_M)
//    - 1 Wave32 per output row, NWARPS rows per workgroup (128 threads @ NWARPS=4)
//    - Weights + scales are loaded and unpacked ONCE and reused across BATCH_M tokens
//    - Splits sub-block 0 and sub-block 1 to keep live weight VGPRs at 4
// ============================================================================

template <int BATCH_M, int NWARPS = 4>
__global__ __launch_bounds__(DF2_WARP_SIZE * NWARPS, 4)
void df2_nvfp4_q8_1_mmvq_kernel(
        const uint8_t        * __restrict__ W_fp4,        // [N, K / 2], 16B aligned
        const uint8_t        * __restrict__ W_scales,     // [N, K / 16], FP8 E4M3FN, 2B aligned
        const df2_block_q8_1 * __restrict__ X_q8,         // [M, K / 32]
        float                * __restrict__ Y,            // [M, N]
        const int                           N,
        const int                           K,            // must be multiple of 32
        const float                         tensor_scale, // global FP32 multiplier
        const int                           m_valid)      // <= BATCH_M (for tail batches)
{
    const int lane = threadIdx.x; // 0..31
    // threadIdx.y is uniform across each Wave32 (blockDim.x == DF2_WARP_SIZE == 32);
    // hoisting to an SGPR avoids divergent pointer/scale address math (all M=1..8 <= 63 VGPR / 16w).
#if defined(DF2_RDNA2_SDOT4)
    const int row  = __builtin_amdgcn_readfirstlane(blockIdx.x * NWARPS + threadIdx.y);
#else
    const int row  = blockIdx.x * NWARPS + threadIdx.y;
#endif
    if (row >= N) return;

    const int n_blocks_k = K >> 5; // K / 32

    const uint4    *w_row = reinterpret_cast<const uint4 *>(
                                W_fp4 + static_cast<size_t>(row) * (K >> 1));
    const uint16_t *s_row = reinterpret_cast<const uint16_t *>(
                                W_scales + static_cast<size_t>(row) * (K >> 4));

    float acc[BATCH_M];
    #pragma unroll
    for (int m = 0; m < BATCH_M; ++m) {
        acc[m] = 0.0f;
    }

    // Coalesced stride: 32 lanes * 16B = 512B weights, 32 lanes * 2B = 64B scales.
    // Note: quant::mubuf_prefetch_4x unrolls 4x loop + 4x tail and holds 3-4 live uint4 chunks,
    // which pushes even BATCH_M=1 over the 64-VGPR cliff (53 -> 69 VGPR / 16 -> 12w on gfx1030).
    for (int kb = lane; kb < n_blocks_k; kb += DF2_WARP_SIZE) {
        const uint4    w16 = w_row[kb];
        const uint16_t s01 = s_row[kb];

        const float sc0 = e4m3fn_to_fp32(static_cast<uint8_t>(s01 & 0xFFu));
        const float sc1 = e4m3fn_to_fp32(static_cast<uint8_t>(s01 >> 8));

        // Cache Q8_1 block scales across both 16-element halves
        float dx[BATCH_M];
        #pragma unroll
        for (int m = 0; m < BATCH_M; ++m) {
            const int mm = (m < m_valid) ? m : 0;
            dx[m] = __low2float(X_q8[static_cast<size_t>(mm) * n_blocks_k + kb].ds);
        }

        int32_t w0, w1, w2, w3;

        // --- Sub-block 0 (weights 0..15) ---
        unpack_nvfp4_8x_int8(w16.x, w0, w1);
        unpack_nvfp4_8x_int8(w16.y, w2, w3);

        #pragma unroll
        for (int m = 0; m < BATCH_M; ++m) {
            const int mm = (m < m_valid) ? m : 0;
            const df2_block_q8_1 &xb = X_q8[static_cast<size_t>(mm) * n_blocks_k + kb];
            int32_t xq[4];
            __builtin_memcpy(xq, xb.qs, 16);

            int32_t dot0 = 0;
            dot0 = sdot4_gfx1030(w0, xq[0], dot0);
            dot0 = sdot4_gfx1030(w1, xq[1], dot0);
            dot0 = sdot4_gfx1030(w2, xq[2], dot0);
            dot0 = sdot4_gfx1030(w3, xq[3], dot0);

            acc[m] = fmaf(dx[m] * sc0, static_cast<float>(dot0), acc[m]);
        }

        // --- Sub-block 1 (weights 16..31) ---
        unpack_nvfp4_8x_int8(w16.z, w0, w1);
        unpack_nvfp4_8x_int8(w16.w, w2, w3);

        #pragma unroll
        for (int m = 0; m < BATCH_M; ++m) {
            const int mm = (m < m_valid) ? m : 0;
            const df2_block_q8_1 &xb = X_q8[static_cast<size_t>(mm) * n_blocks_k + kb];
            int32_t xq[4];
            __builtin_memcpy(xq, xb.qs + 16, 16);

            int32_t dot1 = 0;
            dot1 = sdot4_gfx1030(w0, xq[0], dot1);
            dot1 = sdot4_gfx1030(w1, xq[1], dot1);
            dot1 = sdot4_gfx1030(w2, xq[2], dot1);
            dot1 = sdot4_gfx1030(w3, xq[3], dot1);

            acc[m] = fmaf(dx[m] * sc1, static_cast<float>(dot1), acc[m]);
        }
    }

    // Apply 0.5f (cancels exact 2x E2M1 integer scaling) * global tensor_scale once
    const float final_scale = 0.5f * tensor_scale;

    #pragma unroll
    for (int m = 0; m < BATCH_M; ++m) {
        const float sum = warp_reduce_sum_w32(acc[m]);
        if (lane == 0 && m < m_valid) {
            Y[static_cast<size_t>(m) * N + row] = sum * final_scale;
        }
    }
}

// Host dispatcher (tiles arbitrary M in chunks of 4 or 8 tokens)
inline void launch_df2_nvfp4_q8_1_mmvq(
        const uint8_t        *W_fp4,
        const uint8_t        *W_scales,
        const df2_block_q8_1 *X_q8,
        float                *Y,
        int                   M,
        int                   N,
        int                   K,
        float                 tensor_scale,
        hipStream_t           stream) {
    constexpr int NWARPS = 4;
    const dim3 block(DF2_WARP_SIZE, NWARPS);
    const dim3 grid((N + NWARPS - 1) / NWARPS);
    const int  n_blocks_k = K >> 5;

    int m_off = 0;
    while (m_off < M) {
        const int rem = M - m_off;
        const df2_block_q8_1 *x_ptr = X_q8 + static_cast<size_t>(m_off) * n_blocks_k;
        float                *y_ptr = Y    + static_cast<size_t>(m_off) * N;

        if (rem == 1) {
            hipLaunchKernelGGL((df2_nvfp4_q8_1_mmvq_kernel<1, NWARPS>),
                               grid, block, 0, stream,
                               W_fp4, W_scales, x_ptr, y_ptr, N, K, tensor_scale, 1);
            m_off += 1;
        } else if (rem == 2) {
            hipLaunchKernelGGL((df2_nvfp4_q8_1_mmvq_kernel<2, NWARPS>),
                               grid, block, 0, stream,
                               W_fp4, W_scales, x_ptr, y_ptr, N, K, tensor_scale, 2);
            m_off += 2;
        } else if (rem <= 4) {
            hipLaunchKernelGGL((df2_nvfp4_q8_1_mmvq_kernel<4, NWARPS>),
                               grid, block, 0, stream,
                               W_fp4, W_scales, x_ptr, y_ptr, N, K, tensor_scale, rem);
            m_off += rem;
        } else {
            const int step = (rem >= 8) ? 8 : rem;
            hipLaunchKernelGGL((df2_nvfp4_q8_1_mmvq_kernel<8, NWARPS>),
                               grid, block, 0, stream,
                               W_fp4, W_scales, x_ptr, y_ptr, N, K, tensor_scale, step);
            m_off += step;
        }
    }
}