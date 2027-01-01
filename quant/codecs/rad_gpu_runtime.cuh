// quant/codecs/rad_gpu_runtime.cuh — Unified non-WMMA RDNA2/RDNA1 GPU runtime for .rad weights.
//
// Bridges strata::artifact::RadWeightSource (host container + tile repacker) directly to:
//   - GPU FWHT-128 + per-128-group symmetric Q8 activation quantizer (zero spills, Wave32)
//   - Trellis MAD-IQR non-WMMA SDOT4 GEMV/GEMM (B in 2..6, quant/codecs/iqr_mad_dispatch.cuh)
//   - Affine/LUT/VecGrid non-WMMA SDOT4 GEMV/GEMM (quant/codecs/rad_affine_rdna2.cuh)
//
// Zero WMMA instructions: native gfx1030..gfx1032 + gfx1010 execution.
#pragma once

#include "iqr_mad_dispatch.cuh"
#include "rad_affine_rdna2.cuh"

#if !STRATA_IQR_MAD_PLAIN_HOST
#include <hip/hip_runtime.h>
#include <cstdint>

namespace strata::quant::rad_gpu {

// Non-rotated symmetric Q8_128 activation quantizer for plain/affine .rad tensors without FWHT-128.
__global__ void __launch_bounds__(128, 4)
k_rad_quantize_plain_q8_128(const float* __restrict__ src,
                            uint32_t* __restrict__ act_q8x4,
                            float* __restrict__ act_scale,
                            uint32_t total_blocks) {
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float4 x = *reinterpret_cast<const float4*>(src + (size_t)blk * 128u + lane * 4u);
    float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) act_scale[blk] = sc;
    act_q8x4[(size_t)blk * 32u + lane] = strata::quant::iqr_mad::pack_i8x4(
        strata::quant::iqr_mad::quant_i8_sym(x.x * inv),
        strata::quant::iqr_mad::quant_i8_sym(x.y * inv),
        strata::quant::iqr_mad::quant_i8_sym(x.z * inv),
        strata::quant::iqr_mad::quant_i8_sym(x.w * inv));
}

inline void launch_rad_quantize_act_q8(const float* x_f32, uint32_t* out_q8x4, float* out_scale,
                                       uint32_t n_tokens, uint32_t cols, bool apply_fwht128,
                                       hipStream_t stream) {
    const uint32_t nkb = cols / 128u;
    const uint32_t total = n_tokens * nkb;
    if (total == 0u) return;
    if (apply_fwht128) {
        strata::quant::iqr_mad::launch_fwht128_to_q8(x_f32, out_q8x4, out_scale, n_tokens, nkb, stream);
    } else {
        const dim3 grid((total + 3u) / 4u), block(32u, 4u);
        hipLaunchKernelGGL(k_rad_quantize_plain_q8_128, grid, block, 0, stream,
                           x_f32, out_q8x4, out_scale, total);
    }
}

struct RadGpuTrellisTensor {
    uint32_t bits = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t run_tiles = 1;
    uint32_t mad_a = 0;
    uint32_t mad_b = 0;
    bool has_col_scale = false;
    uint32_t* d_units = nullptr;
    float* d_row_scale = nullptr;
    float* d_col_scale = nullptr;
    uint16_t* d_bf16_scale = nullptr;

    void release() {
        if (d_units) { (void)hipFree(d_units); d_units = nullptr; }
        if (d_row_scale) { (void)hipFree(d_row_scale); d_row_scale = nullptr; }
        if (d_col_scale) { (void)hipFree(d_col_scale); d_col_scale = nullptr; }
        if (d_bf16_scale) { (void)hipFree(d_bf16_scale); d_bf16_scale = nullptr; }
    }

    hipError_t upload(uint32_t b, uint32_t r, uint32_t c, uint32_t rt, uint32_t a, uint32_t mb,
                      bool col_sc, const void* units, size_t units_bytes,
                      const float* row_sc, const float* col_sc_ptr, const uint16_t* bf16_sc) {
        release();
        bits = b; rows = r; cols = c; run_tiles = rt; mad_a = a; mad_b = mb; has_col_scale = col_sc;
        hipError_t e = hipMalloc(&d_units, units_bytes);
        if (e != hipSuccess) return e;
        e = hipMemcpy(d_units, units, units_bytes, hipMemcpyHostToDevice);
        if (e != hipSuccess) { release(); return e; }
        if (col_sc) {
            e = hipMalloc(&d_row_scale, (size_t)rows * sizeof(float));
            if (e != hipSuccess) { release(); return e; }
            e = hipMemcpy(d_row_scale, row_sc, (size_t)rows * sizeof(float), hipMemcpyHostToDevice);
            if (e != hipSuccess) { release(); return e; }
            const size_t nkb = cols / 128u;
            e = hipMalloc(&d_col_scale, nkb * sizeof(float));
            if (e != hipSuccess) { release(); return e; }
            e = hipMemcpy(d_col_scale, col_sc_ptr, nkb * sizeof(float), hipMemcpyHostToDevice);
            if (e != hipSuccess) { release(); return e; }
        } else {
            const size_t n = (size_t)rows * (cols / 128u);
            e = hipMalloc(&d_bf16_scale, n * sizeof(uint16_t));
            if (e != hipSuccess) { release(); return e; }
            e = hipMemcpy(d_bf16_scale, bf16_sc, n * sizeof(uint16_t), hipMemcpyHostToDevice);
            if (e != hipSuccess) { release(); return e; }
        }
        return hipSuccess;
    }

    bool linear_q8(const uint32_t* d_act_q8x4, const float* d_act_scale, float* d_out,
                   uint32_t n_tokens, hipStream_t stream = nullptr) const {
        const uint32_t nkb = cols / 128u;
        const void* sc = has_col_scale ? (const void*)d_row_scale : (const void*)d_bf16_scale;
        auto dispatch_b = [&](auto tag) {
            constexpr uint32_t B = decltype(tag)::value;
            if (has_col_scale) {
                strata::quant::iqr_mad::launch_iqr_mad_linear_q8<B, true>(
                    d_units, d_act_q8x4, d_act_scale, sc, d_col_scale, d_out,
                    n_tokens, rows, nkb, run_tiles, mad_a, mad_b, stream);
            } else {
                strata::quant::iqr_mad::launch_iqr_mad_linear_q8<B, false>(
                    d_units, d_act_q8x4, d_act_scale, sc, nullptr, d_out,
                    n_tokens, rows, nkb, run_tiles, mad_a, mad_b, stream);
            }
        };
        switch (bits) {
            case 2u: dispatch_b(std::integral_constant<uint32_t, 2u>{}); return true;
            case 3u: dispatch_b(std::integral_constant<uint32_t, 3u>{}); return true;
            case 4u: dispatch_b(std::integral_constant<uint32_t, 4u>{}); return true;
            case 5u: dispatch_b(std::integral_constant<uint32_t, 5u>{}); return true;
            case 6u: dispatch_b(std::integral_constant<uint32_t, 6u>{}); return true;
            default: return false;
        }
    }
};

}  // namespace strata::quant::rad_gpu
#endif  // !STRATA_IQR_MAD_PLAIN_HOST
