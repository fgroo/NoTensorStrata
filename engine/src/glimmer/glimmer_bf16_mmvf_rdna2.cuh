#pragma once
// engine/src/glimmer/glimmer_bf16_mmvf_rdna2.cuh
// Single-pass Wave32 RDNA1/2 (gfx1010..1012, gfx1030..1036) BF16 x FP32 -> FP32 MMVF kernel.
//
// Targets Muse-Glimmer 1.5's 12 BF16 (ggml_type == 30) drafter projections per round
// (conv_proj 6656x1664 T=16 x10, sel_hidden 6656x256 T=15, fc taps->6656 T<=16).
// On gfx1030, rocBLAS ships NO tuned BF16 library (fallback-only BB Tensile) and RDNA1/2
// has no hardware v_dot2_f32_bf16. At T<=16, arithmetic intensity <= 16 FLOPs/byte (below
// RX 6800's ~31.4 FLOPs/byte FP32 ridge point), so reading each BF16 row once in FP32 FMA
// is memory-bandwidth bound, eliminates k_f32_to_bf16 + rocBLAS fallback calls, uses 0 B LDS,
// and avoids truncating activations to BF16.
//
// Cross-OS: identical HIP C++ source on Linux and Windows (no rocBLAS dependency).
// Enabled by default (default ON; set STRATA_GLIMMER_BF16_MMVF=0 to disable).

#include "glimmer_hip_compat.cuh"

#if defined(STRATA_GLIMMER_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <cstdint>
#include <cstdlib>

namespace strata::glimmer::bf16_mmvf {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float warp_sum_w32(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Wave32 DPP quad_perm replaces lanes 1 & 2 shuffles on RDNA1+ (STRATA-OPT-001).
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
#else
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
#endif
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

template <int NW, int NT>
__device__ __forceinline__ void bf16_f32_mmvf_body(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int T) {
    const int lane = static_cast<int>(threadIdx.x);
    const int n = static_cast<int>(blockIdx.x) * NW + static_cast<int>(threadIdx.y);
    if (n >= N) return;

    const uint16_t* row = w + static_cast<size_t>(n) * K;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int k4 = K >> 2;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(row) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((K & 3) == 0);

    if (vec_aligned) {
        const uint2* w4 = reinterpret_cast<const uint2*>(row);
#pragma unroll 1
        for (int i = lane; i < k4; i += 32) {
            const uint2 wv = w4[i];
            const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xffffu));
            const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16));
            const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xffffu));
            const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K)[i];
                    acc[t] = __fmaf_rn(w0, xv.x, acc[t]);
                    acc[t] = __fmaf_rn(w1, xv.y, acc[t]);
                    acc[t] = __fmaf_rn(w2, xv.z, acc[t]);
                    acc[t] = __fmaf_rn(w3, xv.w, acc[t]);
                }
            }
        }
    } else {
#pragma unroll 1
        for (int k = lane; k < K; k += 32) {
            const float wf = bf16_bits_to_f32(row[k]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    acc[t] = __fmaf_rn(wf, x[static_cast<size_t>(t) * K + k], acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            const float sum = warp_sum_w32(acc[t]);
            if (lane == 0) {
                y[static_cast<size_t>(t) * N + n] = sum;
            }
        }
    }
}

template <int NW, int NT>
__launch_bounds__(32 * NW, 4)
__global__ void k_glimmer_bf16_f32_mmvf(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int T) {
    bf16_f32_mmvf_body<NW, NT>(w, x, y, K, N, T);
}

// Non-template entry for T=9..16 (also lets `strata-lsp --disasm` inspect the exact hot kernel).
__launch_bounds__(32 * 4, 4)
__global__ void k_glimmer_bf16_f32_mmvf_t16(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int T) {
    bf16_f32_mmvf_body<4, 16>(w, x, y, K, N, T);
}

inline bool enabled() {
    static const bool on = []() {
        const char* env = std::getenv("STRATA_GLIMMER_BF16_MMVF");
        return env == nullptr || env[0] != '0';
    }();
    return on;
}

inline bool launch(
    const uint16_t* w,
    const float* x,
    float* y,
    int K,
    int N,
    int T,
    cudaStream_t stream) {
    if (T < 1 || T > 16 || K <= 0 || N <= 0) return false;
    constexpr int NW = 4;
    const dim3 block(32, NW);
    const dim3 grid((N + NW - 1) / NW);
    if (T == 1) {
        k_glimmer_bf16_f32_mmvf<NW, 1><<<grid, block, 0, stream>>>(w, x, y, K, N, T);
    } else if (T == 2) {
        k_glimmer_bf16_f32_mmvf<NW, 2><<<grid, block, 0, stream>>>(w, x, y, K, N, T);
    } else if (T <= 4) {
        k_glimmer_bf16_f32_mmvf<NW, 4><<<grid, block, 0, stream>>>(w, x, y, K, N, T);
    } else if (T <= 8) {
        k_glimmer_bf16_f32_mmvf<NW, 8><<<grid, block, 0, stream>>>(w, x, y, K, N, T);
    } else {
        k_glimmer_bf16_f32_mmvf_t16<<<grid, block, 0, stream>>>(w, x, y, K, N, T);
    }
    return true;
}

}  // namespace strata::glimmer::bf16_mmvf

#endif  // STRATA_GLIMMER_HIP || __HIP_PLATFORM_AMD__
