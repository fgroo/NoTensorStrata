// quant/codecs/iqr_mad_dispatch.cuh — Zero-LDS fused FWHT-128 -> Q8_block128 quantization and
// dispatch helpers for quant/codecs/iqr_mad_rdna2.cuh.
//
// Key identity: Sylvester Hadamard factors as H_128 = H_32 (x) H_4.
// Each Wave32 lane loads 4 CONSECUTIVE elements [kb*128 + lane*4 .. +3]:
//   - h=1, h=2 butterflies run locally in registers (0 shuffles).
//   - h=4, 8, 16, 32, 64 butterflies run across lanes via __shfl_xor(..., 1, 2, 4, 8, 16).
//   - Each lane ENDS with the exact 4 consecutive rotated elements expected by
//     k_iqr_mad_gemv_q8 / k_iqr_mad_gemm_q8 — ZERO LDS, ZERO transpose, NO 1/128 scaling
//     (the 1/128 factor is already folded into the .rad pack's stored scales).
#pragma once

#include "iqr_mad_rdna2.cuh"

#include <cmath>
#include <cstdint>

namespace strata::quant::iqr_mad {

// Clamp-and-round to int8 in [-127, 127] (round to nearest, matching standard Q8 symmetric quant).
STRATA_IQR_MAD_HD int32_t quant_i8_sym(float v) {
#if !STRATA_IQR_MAD_PLAIN_HOST
    int32_t q = __float2int_rn(v);
#else
    int32_t q = static_cast<int32_t>(std::rintf(v));
#endif
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

// Plain-host exact mirror of k_fwht128_to_q8 (for CPU parity tests vs FP32 W*x).
inline void fwht128_to_q8_host(const float* src, uint32_t n_tokens, uint32_t nkb,
                               uint32_t* act_q8x4, float* act_scale) {
    for (uint32_t tk = 0; tk < n_tokens; ++tk) {
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            float buf[128];
            const float* in = src + ((size_t)tk * nkb + kb) * 128u;
            for (uint32_t j = 0; j < 128u; ++j) buf[j] = in[j];
            fwht128_row_inplace(buf, 128);
            float amax = 0.0f;
            for (uint32_t j = 0; j < 128u; ++j) {
                const float av = std::fabs(buf[j]);
                if (av > amax) amax = av;
            }
            const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            act_scale[(size_t)tk * nkb + kb] = sc;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const int32_t q0 = quant_i8_sym(buf[lane * 4u + 0u] * inv);
                const int32_t q1 = quant_i8_sym(buf[lane * 4u + 1u] * inv);
                const int32_t q2 = quant_i8_sym(buf[lane * 4u + 2u] * inv);
                const int32_t q3 = quant_i8_sym(buf[lane * 4u + 3u] * inv);
                act_q8x4[((size_t)tk * nkb + kb) * 32u + lane] = pack_i8x4(q0, q1, q2, q3);
            }
        }
    }
}

#if !STRATA_IQR_MAD_PLAIN_HOST

// Zero-LDS fused unnormalised FWHT-128 + symmetric Q8_128 quantization.
// Grid: ((n_tokens * nkb + warps_per_blk - 1) / warps_per_blk), Block: (32, warps_per_blk).
__global__ void k_fwht128_to_q8(const float* __restrict__ src,   // [n_tokens, nkb * 128]
                                uint32_t* __restrict__ act_q8x4, // [n_tokens, nkb, 32]
                                float* __restrict__ act_scale,   // [n_tokens, nkb]
                                uint32_t total_blocks) {
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float4 x = *reinterpret_cast<const float4*>(src + (size_t)blk * 128u + lane * 4u);

    // Local H_4 butterfly (h=1, h=2): zero shuffles.
    const float a0 = x.x + x.y, a1 = x.x - x.y;
    const float a2 = x.z + x.w, a3 = x.z - x.w;
    float r0 = a0 + a2, r1 = a1 + a3, r2 = a0 - a2, r3 = a1 - a3;

    // Cross-lane H_32 butterfly (h=4, 8, 16, 32, 64 -> lane XOR 1, 2, 4, 8, 16).
#pragma unroll
    for (uint32_t step = 1u; step < 32u; step <<= 1) {
        const float o0 = __shfl_xor(r0, step, 32);
        const float o1 = __shfl_xor(r1, step, 32);
        const float o2 = __shfl_xor(r2, step, 32);
        const float o3 = __shfl_xor(r3, step, 32);
        const bool lo = (lane & step) == 0u;
        r0 = lo ? (r0 + o0) : (o0 - r0);
        r1 = lo ? (r1 + o1) : (o1 - r1);
        r2 = lo ? (r2 + o2) : (o2 - r2);
        r3 = lo ? (r3 + o3) : (o3 - r3);
    }

    // Symmetric block-128 Q8 scale reduction across Wave32.
    float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) act_scale[blk] = sc;

    act_q8x4[(size_t)blk * 32u + lane] = pack_i8x4(
        quant_i8_sym(r0 * inv),
        quant_i8_sym(r1 * inv),
        quant_i8_sym(r2 * inv),
        quant_i8_sym(r3 * inv));
}

// Launch helper: fused FWHT-128 + Q8_128 quantization.
inline void launch_fwht128_to_q8(const float* src, uint32_t* act_q8x4, float* act_scale,
                                uint32_t n_tokens, uint32_t nkb, hipStream_t stream) {
    const uint32_t total = n_tokens * nkb;
    if (total == 0u) return;
    constexpr uint32_t warps_per_blk = 4u;
    const dim3 grid((total + warps_per_blk - 1u) / warps_per_blk);
    const dim3 block(32u, warps_per_blk);
    hipLaunchKernelGGL(k_fwht128_to_q8, grid, block, 0, stream, src, act_q8x4, act_scale, total);
}

// Launch helper: dispatches decode/verify (T=1 -> zero-LDS streaming GEMV) vs prefill (T>1 ->
// 2 KiB-LDS non-DPP v_dot4c_i32_i8 tile GEMM with 16x decode amortization).
template <uint32_t B, bool HasColScale>
inline void launch_iqr_mad_linear_q8(const uint32_t* units, const uint32_t* act_q8x4,
                                     const float* act_scale, const void* scale_ptr,
                                     const float* col_scale, float* out,
                                     uint32_t n_tokens, uint32_t n_out, uint32_t nkb,
                                     uint32_t run_tiles, uint32_t a, uint32_t b,
                                     hipStream_t stream) {
    const uint32_t nrt = n_out / kIqrTileRows;
    if (n_tokens == 0u || nrt == 0u || nkb == 0u) return;
    if (n_tokens <= 8u) {
        const dim3 block(32u, 4u);
        const dim3 grid4((nrt + 3u) / 4u);
        const dim3 grid2((nrt + 1u) / 2u);
        switch (n_tokens) {
            case 1u: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 1u>), grid4, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 1u, n_out, nkb, run_tiles, a, b); break;
            case 2u: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 2u>), grid4, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 2u, n_out, nkb, run_tiles, a, b); break;
            case 3u: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 3u>), grid4, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 3u, n_out, nkb, run_tiles, a, b); break;
            case 4u: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 4u>), grid4, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 4u, n_out, nkb, run_tiles, a, b); break;
            case 5u: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 5u>), grid2, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 5u, n_out, nkb, run_tiles, a, b); break;
            case 6u: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 6u>), grid2, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 6u, n_out, nkb, run_tiles, a, b); break;
            case 7u: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 7u>), grid2, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 7u, n_out, nkb, run_tiles, a, b); break;
            default: hipLaunchKernelGGL((k_iqr_mad_gemv_q8_multi<B, HasColScale, 8u>), grid2, block, 0, stream, units, act_q8x4, act_scale, scale_ptr, col_scale, out, 8u, n_out, nkb, run_tiles, a, b); break;
        }
    } else if (n_tokens >= 128u && n_out >= 128u) {
        const dim3 grid((n_out + 127u) / 128u, (n_tokens + 127u) / 128u);
        const dim3 block(256u);
        hipLaunchKernelGGL((k_iqr_mad_gemm_q8_128x128<B, HasColScale>), grid, block, 0, stream,
                           units, act_q8x4, act_scale, scale_ptr, col_scale, out,
                           n_tokens, n_out, nkb, run_tiles, a, b);
    } else if (n_tokens >= 32u) {
        const dim3 grid((n_out + 63u) / 64u, (n_tokens + 63u) / 64u);
        const dim3 block(256u);
        hipLaunchKernelGGL((k_iqr_mad_gemm_q8_tiled<B, HasColScale>), grid, block, 0, stream,
                           units, act_q8x4, act_scale, scale_ptr, col_scale, out,
                           n_tokens, n_out, nkb, run_tiles, a, b);
    } else {
        constexpr uint32_t MT_W = 4u;
        const dim3 grid(nrt, (n_tokens + 4u * MT_W - 1u) / (4u * MT_W));
        const dim3 block(32u, 4u);
        hipLaunchKernelGGL((k_iqr_mad_gemm_q8<B, HasColScale, MT_W>), grid, block, 0, stream,
                           units, act_q8x4, act_scale, scale_ptr, col_scale, out,
                           n_tokens, n_out, nkb, run_tiles, a, b);
    }
}

#endif  // !STRATA_IQR_MAD_PLAIN_HOST

}  // namespace strata::quant::iqr_mad

