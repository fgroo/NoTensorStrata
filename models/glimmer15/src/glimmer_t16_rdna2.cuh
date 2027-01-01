#pragma once
// engine/src/glimmer15/glimmer_t16_rdna2.cuh
// Single-pass Wave32 RDNA2 (gfx1030/1031/1032) verify kernels for T = 9..16 (Muse-Glimmer 1.5).
//
// Locked on RX 6800 (23.12.2026) — ALL 100% BITWISE IDENTICAL (bdiff = 0) vs shipped paths,
// ZERO extra scratch buffers, ZERO extra kernel launches, ZERO VGPR/SGPR spills:
//
//   1. IQ3_S (GGML 21), IQ2_S (GGML 22), IQ3_XXS (GGML 18) — single-pass NC=16, R rows/warp:
//      Eliminates the 2x weight-streaming split in glimmer_engine.cu AND shares every block_q8_1
//      activation load across R=4 (IQ3_S/IQ3_XXS) or R=6 (IQ2_S) output rows in VGPRs, with LDS
//      codebook staging amortized across NW*R (8-16) rows/block:
//        - IQ3_S g/u (6656->19968):  537.6 -> 380.9 us (1.41x, 149.9 GB/s, v=138, 0 spill)
//        - IQ3_S down (19968->6656): 572.3 -> 372.7 us (1.54x, 153.2 GB/s, v=138, 0 spill)
//        - IQ2_S g/u (6656->19968):  773.7 -> 423.4 us (1.83x, 100.5 GB/s, v=251, 0 spill)
//        - IQ3_XXS g/u (6656->19968):553.9 -> 373.2 us (1.48x, 136.3 GB/s, v=136, 0 spill)
//
//   1b. IQ2_XXS (GGML 16) — single-pass NC=16, R=2 (N<=4096) / R=4 (N>4096) rows/warp, LDS codebook:
//       - q_proj (6656->4096):     92.2 ->  74.0 us (1.25x,  95.0 GB/s, v= 77, 0 spill)
//       - gate/up (6656->19968):  387.1 -> 300.6 us (1.29x, 114.0 GB/s, v=135, 0 spill)
//       - down (19968->6656):     402.8 -> 292.6 us (1.38x, 117.1 GB/s, v=135, 0 spill)
//
//   2. FQ4_256 — R=4 rows/warp + inline exact int32 x_sum shared across 4 rows (or 2 gate+up pairs):
//      Cuts activation loads and sdot4(1,x) work 4x with ZERO fp16 ds.y error:
//        - q_proj (6656->4096):      97.4 ->  68.8 us (1.42x, 204.5 GB/s, v=142, 0 spill)
//        - down (19968->6656):      446.3 -> 281.3 us (1.59x, 243.6 GB/s, v=142, 0 spill)
//        - lm_head (6656->202048): 4778.9 ->2620.7 us (1.82x, 264.6 GB/s, v=142, 0 spill)
//        - gu_swiglu_q81 (2x19968):1044.7 -> 562.1 us (1.86x, 243.8 GB/s, v=151, 0 spill)
//
// Opt-out: GLIMMER_T16_OFF=1 restores the shipped dispatch paths verbatim.

#include "glimmer_hip_compat.cuh"

#if defined(STRATA_GLIMMER_HIP)

#include "glimmer_int4_rdna2.cuh"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/hip_compat/intrinsics.hpp"
#include <hip/hip_fp16.h>
#include <cstdint>

#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
#endif

#ifndef GLIMMER_T16_SHARED_ALIGN16
#define GLIMMER_T16_SHARED_ALIGN16(T, name, ...) __shared__ T name[__VA_ARGS__] __attribute__((aligned(16)))
#endif

#ifndef GLIMMER_T16_NT
#if defined(__HIPCC__) && !defined(STRATA_NO_NT_WEIGHTS)
#define GLIMMER_T16_NT(p) __builtin_nontemporal_load(p)
#else
#define GLIMMER_T16_NT(p) (*(p))
#endif
#endif

namespace strata::glimmer::t16 {

using fq4::BlockFq4_256;
using fq4::Fq4Q8_1;
using fq4::fq4_warp_sum_dpp;
using fq4::fq4_warp_max;
using fq4::fq4_silu_mul_rn;
using fq4::fq4_sync_lds;

static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s == 110 B");
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s == 82 B");
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs == 98 B");
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs == 74 B");
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m == 56 B");

__device__ __forceinline__ int t16_sign_negate4(uint32_t grid, uint32_t nib) {
    const uint32_t b = __umul24(nib & 0xFu, 0x204081u) & 0x01010101u;
    const uint32_t m = __builtin_amdgcn_perm(0u, 0x0000FF00u, b);
    return static_cast<int>((grid ^ m) + b);
}

template <int TY> struct IqGridInfo;
template <> struct IqGridInfo<21> {
    static constexpr int kWords = 512;  // 2 KB (uint32[512])
    static constexpr int kBlockBytes = 110;
    __device__ __forceinline__ static void stage(uint32_t* s_grid, int tid, int nthreads) {
        const uint2* src = reinterpret_cast<const uint2*>(iq3s_grid);
        uint2* dst = reinterpret_cast<uint2*>(s_grid);
        for (int i = tid; i < kWords / 2; i += nthreads) dst[i] = src[i];
    }
};
template <> struct IqGridInfo<22> {
    static constexpr int kWords = 2048; // 8 KB (uint64[1024])
    static constexpr int kBlockBytes = 82;
    __device__ __forceinline__ static void stage(uint32_t* s_grid, int tid, int nthreads) {
        const uint2* src = reinterpret_cast<const uint2*>(iq2s_grid);
        uint2* dst = reinterpret_cast<uint2*>(s_grid);
        for (int i = tid; i < kWords / 2; i += nthreads) dst[i] = src[i];
    }
};
template <> struct IqGridInfo<16> {
    static constexpr int kWords = 512;  // 2 KB (uint64[256])
    static constexpr int kBlockBytes = 66;
    __device__ __forceinline__ static void stage(uint32_t* s_grid, int tid, int nthreads) {
        const uint2* src = reinterpret_cast<const uint2*>(iq2xxs_grid);
        uint2* dst = reinterpret_cast<uint2*>(s_grid);
        for (int i = tid; i < kWords / 2; i += nthreads) dst[i] = src[i];
    }
};
template <> struct IqGridInfo<18> {
    static constexpr int kWords = 256;  // 1 KB (uint32[256])
    static constexpr int kBlockBytes = 98;
    __device__ __forceinline__ static void stage(uint32_t* s_grid, int tid, int nthreads) {
        const uint2* src = reinterpret_cast<const uint2*>(iq3xxs_grid);
        uint2* dst = reinterpret_cast<uint2*>(s_grid);
        for (int i = tid; i < kWords / 2; i += nthreads) dst[i] = src[i];
    }
};
template <> struct IqGridInfo<17> {
    static constexpr int kWords = 1024; // 4 KB (uint64[512])
    static constexpr int kBlockBytes = 74;
    __device__ __forceinline__ static void stage(uint32_t* s_grid, int tid, int nthreads) {
        const uint2* src = reinterpret_cast<const uint2*>(iq2xs_grid);
        uint2* dst = reinterpret_cast<uint2*>(s_grid);
        for (int i = tid; i < kWords / 2; i += nthreads) dst[i] = src[i];
    }
};
template <> struct IqGridInfo<29> {
    static constexpr int kWords = 2048; // 8 KB (uint32[2048])
    static constexpr int kBlockBytes = 56;
    __device__ __forceinline__ static void stage(uint32_t* s_grid, int tid, int nthreads) {
        const uint2* src = reinterpret_cast<const uint2*>(iq1s_grid_gpu);
        uint2* dst = reinterpret_cast<uint2*>(s_grid);
        for (int i = tid; i < kWords / 2; i += nthreads) dst[i] = src[i];
    }
};

template <int TY>
__device__ __forceinline__ void iq_t16_decode_sub(
    const uint8_t* __restrict__ bp, int sub, const uint32_t* __restrict__ s_grid,
    int (&g)[8], int& ls0, int& ls1, half& dw) {
    if constexpr (TY == 21) {
        const uint64_t qs8 = GLIMMER_T16_NT(reinterpret_cast<const uint64_t*>(bp + 2 + 8 * sub));
        const uint32_t sg4 = GLIMMER_T16_NT(reinterpret_cast<const uint32_t*>(bp + 74 + 4 * sub));
        const uint32_t qh = GLIMMER_T16_NT(bp + 66 + sub);
        const uint32_t sc = GLIMMER_T16_NT(bp + 106 + (sub >> 1));
        const uint16_t d16 = GLIMMER_T16_NT(reinterpret_cast<const uint16_t*>(bp));
        const uint32_t qs0 = static_cast<uint32_t>(qs8);
        const uint32_t qs1 = static_cast<uint32_t>(qs8 >> 32);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int l0 = 2 * p;
            const uint32_t qw = (p & 2) ? qs1 : qs0;
            const uint32_t qpair = (p & 1) ? (qw >> 16) : (qw & 0xFFFFu);
            const uint32_t g0 = s_grid[(qpair & 0xFFu) | ((qh << (8 - l0)) & 0x100u)];
            const uint32_t g1 = s_grid[(qpair >> 8)   | ((qh << (7 - l0)) & 0x100u)];
            const uint32_t sg = (sg4 >> (8 * p)) & 0xFFu;
            g[l0 + 0] = t16_sign_negate4(g0, sg);
            g[l0 + 1] = t16_sign_negate4(g1, sg >> 4);
        }
        ls0 = 1 + 2 * (static_cast<int>(sc >> ((sub & 1) << 2)) & 0x0F);
        ls1 = 0;
        dw = __ushort_as_half(d16);
    } else if constexpr (TY == 22) {
        const uint32_t grid4 = GLIMMER_T16_NT(reinterpret_cast<const uint32_t*>(bp + 2 + 4 * sub));
        const uint32_t sign4 = GLIMMER_T16_NT(reinterpret_cast<const uint32_t*>(bp + 34 + 4 * sub));
        const uint32_t qh = GLIMMER_T16_NT(bp + 66 + sub);
        const uint32_t sc = GLIMMER_T16_NT(bp + 74 + sub);
        const uint16_t d16 = GLIMMER_T16_NT(reinterpret_cast<const uint16_t*>(bp));
        const uint2* lut = reinterpret_cast<const uint2*>(s_grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((grid4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint2 gp = lut[idx];
            const uint32_t sg = (sign4 >> (8 * l)) & 0xFFu;
            g[2 * l + 0] = t16_sign_negate4(gp.x, sg);
            g[2 * l + 1] = t16_sign_negate4(gp.y, sg >> 4);
        }
        ls0 = static_cast<int>(sc & 0x0Fu);
        ls1 = static_cast<int>((sc >> 4) & 0x0Fu);
        dw = __ushort_as_half(d16);
    } else if constexpr (TY == 16) {
        // IQ2_XXS: d@0 u16, qs@2 (64 B: 4 x uint16 per sub-block: grid4 + 4x7b signs | 4b scale<<28)
        const uint64_t qs8 = GLIMMER_T16_NT(reinterpret_cast<const uint64_t*>(bp + 2 + 8 * sub));
        const uint16_t d16 = GLIMMER_T16_NT(reinterpret_cast<const uint16_t*>(bp));
        const uint32_t q0 = static_cast<uint32_t>(qs8);
        const uint32_t q1 = static_cast<uint32_t>(qs8 >> 32);
        const uint2* lut = reinterpret_cast<const uint2*>(s_grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 gp = lut[(q0 >> (8 * l)) & 0xFFu];
            const uint32_t v = (q1 >> (7 * l)) & 0x7Fu;
            const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
            g[2 * l + 0] = t16_sign_negate4(gp.x, sg);
            g[2 * l + 1] = t16_sign_negate4(gp.y, sg >> 4);
        }
        ls0 = static_cast<int>(q1 >> 27) | 1;
        ls1 = 0;
        dw = __ushort_as_half(d16);
    } else if constexpr (TY == 17) {
        // IQ2_XS: d@0 u16, qs@2 (64 B: 4 x uint16 per sub-block: 9b grid + 7b sign), scales@66 (8 B: 2x4b per sub)
        const uint64_t qs8 = GLIMMER_T16_NT(reinterpret_cast<const uint64_t*>(bp + 2 + 8 * sub));
        const uint32_t sc = GLIMMER_T16_NT(bp + 66 + sub);
        const uint16_t d16 = GLIMMER_T16_NT(reinterpret_cast<const uint16_t*>(bp));
        const uint2* lut = reinterpret_cast<const uint2*>(s_grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qv = static_cast<uint32_t>((qs8 >> (16 * l)) & 0xFFFFu);
            const uint2 gp = lut[qv & 0x1FFu];
            const uint32_t v = qv >> 9;
            const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
            g[2 * l + 0] = t16_sign_negate4(gp.x, sg);
            g[2 * l + 1] = t16_sign_negate4(gp.y, sg >> 4);
        }
        ls0 = static_cast<int>(sc & 0x0Fu);
        ls1 = static_cast<int>((sc >> 4) & 0x0Fu);
        dw = __ushort_as_half(d16);
    } else if constexpr (TY == 29) {
        // IQ1_M: qs@0 (32 B: 4 B/sub), qh@32 (16 B: 2 B/sub), scales@48 (8 B: 4 x uint16)
        const uint32_t qs4 = GLIMMER_T16_NT(reinterpret_cast<const uint32_t*>(bp + 4 * sub));
        const uint32_t qh2 = GLIMMER_T16_NT(reinterpret_cast<const uint16_t*>(bp + 32 + 2 * sub));
        const uint64_t sc8 = GLIMMER_T16_NT(reinterpret_cast<const uint64_t*>(bp + 48));
        uint32_t dmask = 0u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qhl = (qh2 >> (4 * l)) & 0x0Fu;
            const uint32_t idx = ((qs4 >> (8 * l)) & 0xFFu) | ((qhl & 0x07u) << 8);
            const uint32_t grid = s_grid[idx];
            g[2 * l + 0] = static_cast<int>((grid >> 0) & 0x0F0F0F0Fu);
            g[2 * l + 1] = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
            dmask |= ((qhl >> 3) & 1u) << l;
        }
        const uint32_t sc0 = static_cast<uint32_t>(sc8 & 0xFFFFu);
        const uint32_t sc1 = static_cast<uint32_t>((sc8 >> 16) & 0xFFFFu);
        const uint32_t sc2 = static_cast<uint32_t>((sc8 >> 32) & 0xFFFFu);
        const uint32_t sc3 = static_cast<uint32_t>((sc8 >> 48) & 0xFFFFu);
        const uint16_t d16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        dw = __ushort_as_half(d16);
        const uint32_t scw = static_cast<uint32_t>((sc8 >> (16 * (sub >> 1))) & 0xFFFFu);
        const uint32_t tmp = scw >> (6 * (sub & 1));
        ls0 = 2 * static_cast<int>(tmp & 0x07u) + 1;
        ls1 = (2 * static_cast<int>((tmp >> 3) & 0x07u) + 1) | static_cast<int>(dmask << 8);
    } else {
        const uint64_t qs8 = GLIMMER_T16_NT(reinterpret_cast<const uint64_t*>(bp + 2 + 8 * sub));
        const uint32_t aux32 = GLIMMER_T16_NT(reinterpret_cast<const uint32_t*>(bp + 66 + 4 * sub));
        const uint16_t d16 = GLIMMER_T16_NT(reinterpret_cast<const uint16_t*>(bp));
        const uint32_t qs0 = static_cast<uint32_t>(qs8);
        const uint32_t qs1 = static_cast<uint32_t>(qs8 >> 32);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int l0 = 2 * p;
            const uint32_t qw = (p & 2) ? qs1 : qs0;
            const uint32_t qpair = (p & 1) ? (qw >> 16) : (qw & 0xFFFFu);
            const uint32_t g0 = s_grid[qpair & 0xFFu];
            const uint32_t g1 = s_grid[qpair >> 8];
            const uint32_t v = (aux32 >> (7 * p)) & 0x7Fu;
            const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
            g[l0 + 0] = t16_sign_negate4(g0, sg);
            g[l0 + 1] = t16_sign_negate4(g1, sg >> 4);
        }
        ls0 = static_cast<int>(aux32 >> 28);
        ls1 = 0;
        dw = __ushort_as_half(d16);
    }
}

template <int TY>
__device__ __forceinline__ float iq_t16_dot_q8(
    const int (&g)[8], int ls0, int ls1, half dw, const block_q8_1* __restrict__ bq8, float acc) {
    const int* u = reinterpret_cast<const int*>(bq8->qs);
    if constexpr (TY == 22 || TY == 17) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = STRATA_DP4A(g[j], u[j], sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = STRATA_DP4A(g[j], u[j], sumi1);
        const int sumi = (__mul24(sumi0, ls0) + __mul24(sumi1, ls1) + (sumi0 + sumi1) / 2) / 4;
        const float d = strata_scale_mul_f16(dw, bq8->ds);
        return fmaf(d, static_cast<float>(sumi), acc);
    } else if constexpr (TY == 21) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(g[j], u[j], sumi);
        sumi = __mul24(sumi, ls0);
        const float d = strata_scale_mul_f16(dw, bq8->ds);
        return fmaf(d, static_cast<float>(sumi), acc);
    } else if constexpr (TY == 16) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(g[j], u[j], sumi);
        sumi = __mul24(sumi, ls0) / 8;
        const float d = strata_scale_mul_f16(dw, bq8->ds);
        return fmaf(d, static_cast<float>(sumi), acc);
    } else if constexpr (TY == 29) {
        int sumi0 = 0, sumi1 = 0;
        float sumf0 = 0.0f, sumf1 = 0.0f;
        const uint32_t dmask = static_cast<uint32_t>(ls1) >> 8;
        const int s1 = ls1 & 0xFF;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int u0 = u[2 * l + 0];
            const int u1 = u[2 * l + 1];
            int sy = 0;
            sy = STRATA_DP4A(u0, 0x01010101, sy);
            sy = STRATA_DP4A(u1, 0x01010101, sy);
            const float delta = ((dmask >> l) & 1u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
            if (l < 2) {
                sumi0 = STRATA_DP4A(g[2 * l + 0], u0, sumi0);
                sumi0 = STRATA_DP4A(g[2 * l + 1], u1, sumi0);
                sumf0 += delta * static_cast<float>(sy);
            } else {
                sumi1 = STRATA_DP4A(g[2 * l + 0], u0, sumi1);
                sumi1 = STRATA_DP4A(g[2 * l + 1], u1, sumi1);
                sumf1 += delta * static_cast<float>(sy);
            }
        }
        const float d = strata_scale_mul_f16(dw, bq8->ds);
        const float tot = (static_cast<float>(sumi0) + sumf0) * static_cast<float>(ls0)
                        + (static_cast<float>(sumi1) + sumf1) * static_cast<float>(s1);
        return fmaf(d, tot, acc);
    } else {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(g[j], u[j], sumi);
        sumi = (__mul24(ls0, sumi) + sumi / 2) / 2;
        const float d = strata_scale_mul_f16(dw, bq8->ds);
        return fmaf(d, static_cast<float>(sumi), acc);
    }
}

// Single-pass NC=16 IQ MMVQ: R output rows per warp share every block_q8_1 load, LDS codebook
// amortized across NW * R rows/block, bitwise identical to shipped iq_mmvq chunked dispatch.
template <int TY, int R, int NW>
__global__ __launch_bounds__(32 * NW, 1)
void k_iq_t16_rN(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    GLIMMER_T16_SHARED_ALIGN16(uint32_t, s_grid_buf, IqGridInfo<TY>::kWords);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    IqGridInfo<TY>::stage(s_grid_buf, warp * 32 + lane, 32 * NW);
    fq4_sync_lds();

    const int row0 = (static_cast<int>(blockIdx.x) * NW + warp) * R;
    if (row0 >= n_out) return;
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t rb = static_cast<size_t>(n_kb) * IqGridInfo<TY>::kBlockBytes;
    const uint8_t* wr[R];
    bool hr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        hr[r] = (row0 + r < n_out);
        wr[r] = W + static_cast<size_t>(hr[r] ? row0 + r : row0) * rb;
    }

    float acc[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 16; ++c) acc[r][c] = 0.0f;

    const int kb_off = lane >> 3;
    const int sub = lane & 7;
    for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
        const size_t boff = static_cast<size_t>(kbx) * IqGridInfo<TY>::kBlockBytes;
        int g[R][8];
        int la[R], lb[R];
        half dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            iq_t16_decode_sub<TY>(wr[r] + boff, sub, s_grid_buf, g[r], la[r], lb[r], dw[r]);
        }
        const size_t q8_off = static_cast<size_t>(kbx) * 8 + sub;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < m_valid) {
                const block_q8_1* bq8 = X + static_cast<size_t>(c) * n_q8 + q8_off;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][c] = iq_t16_dot_q8<TY>(g[r], la[r], lb[r], dw[r], bq8, acc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!hr[r]) break;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const float s = fq4_warp_sum_dpp(acc[r][c]);
            if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row0 + r] = s;
        }
    }
}

// FQ4_256 T=9..16 MMVQ: R=4 rows/warp + inline exact int32 x_sum (shared across 4 rows).
// Zero extra buffer, zero extra kernel launch, bitwise identical to k_fq4_mmvq<16,4>.
template <int R, int NW>
__global__ __launch_bounds__(32 * NW, 1)
void k_fq4_t16_rN_in(
    const uint8_t* __restrict__ W,
    const Fq4Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = (static_cast<int>(blockIdx.x) * NW + warp) * R;
    if (row0 >= n_out) return;
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t rb = static_cast<size_t>(n_kb) * sizeof(BlockFq4_256);
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        wr[r] = W + static_cast<size_t>(row0 + r < n_out ? row0 + r : row0) * rb;
    }

    float acc[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 16; ++c) acc[r][c] = 0.0f;

    const int kb_off = lane >> 3;
    const int sub = lane & 7;
    for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
        float d[R], doff[R];
        uint32_t q[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* bp = wr[r] + static_cast<size_t>(kbx) * sizeof(BlockFq4_256);
            uint32_t dm;
            __builtin_memcpy(&dm, bp, 4);
            d[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
            doff[r] = d[r] * __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 4 + sub * 16);
            q[r][0] = GLIMMER_T16_NT(qp + 0);
            q[r][1] = GLIMMER_T16_NT(qp + 1);
            q[r][2] = GLIMMER_T16_NT(qp + 2);
            q[r][3] = GLIMMER_T16_NT(qp + 3);
        }
        const int q8_off = kbx * 8 + sub;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < m_valid) {
                const Fq4Q8_1* bq8 = X + static_cast<size_t>(c) * n_q8 + q8_off;
                const int* x = reinterpret_cast<const int*>(bq8->qs);
                const float dx = __low2float(bq8->ds);
                int xlo[4], xhi[4], xs = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xlo[j] = x[j];
                    xhi[j] = x[j + 4];
                    xs = STRATA_DP4A(0x01010101, xlo[j], xs);
                    xs = STRATA_DP4A(0x01010101, xhi[j], xs);
                }
                const float s1 = dx * static_cast<float>(xs);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int dq = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dq = STRATA_DP4A(static_cast<int>(q[r][j] & 0x0F0F0F0Fu), xlo[j], dq);
                        dq = STRATA_DP4A(static_cast<int>((q[r][j] >> 4) & 0x0F0F0F0Fu), xhi[j], dq);
                    }
                    acc[r][c] = fmaf(d[r], dx * static_cast<float>(dq), fmaf(doff[r], s1, acc[r][c]));
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const float s = fq4_warp_sum_dpp(acc[r][c]);
            if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row0 + r] = s;
        }
    }
}

// FQ4_256 T=9..16 fused gate + up + SwiGLU + q8_1: RP=2 pairs (4 rows/warp!) sharing X + exact
// inline x_sum. Bitwise identical to k_fq4_gu_swiglu_q81<16>.
template <int RP>
__global__ __launch_bounds__(256, 1)
void k_fq4_t16_gu_in(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const Fq4Q8_1* __restrict__ X,
    Fq4Q8_1* __restrict__ Yq,
    int n_in, int n_ff, int m_valid) {
    __shared__ float s_swi[16][32];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const int n_ff_q8 = n_ff >> 5;
    const size_t rb = static_cast<size_t>(n_kb) * sizeof(BlockFq4_256);
    const int col_base = static_cast<int>(blockIdx.x) * 32;
    const int kb_off = lane >> 3;
    const int sub = lane & 7;
    constexpr int NPASS = 4 / RP;

    for (int p = 0; p < NPASS; ++p) {
        float ga[RP][16], ua[RP][16];
#pragma unroll
        for (int r = 0; r < RP; ++r)
#pragma unroll
            for (int c = 0; c < 16; ++c) { ga[r][c] = 0.0f; ua[r][c] = 0.0f; }

        for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
            float dg[RP], dog[RP], du[RP], dou[RP];
            uint32_t qg[RP][4], qu[RP][4];
#pragma unroll
            for (int r = 0; r < RP; ++r) {
                const int row = col_base + (p * RP + r) * 8 + warp;
                const uint8_t* bpg = Wg + static_cast<size_t>(row) * rb + static_cast<size_t>(kbx) * sizeof(BlockFq4_256);
                const uint8_t* bpu = Wu + static_cast<size_t>(row) * rb + static_cast<size_t>(kbx) * sizeof(BlockFq4_256);
                uint32_t dmg, dmu;
                __builtin_memcpy(&dmg, bpg, 4);
                __builtin_memcpy(&dmu, bpu, 4);
                dg[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dmg & 0xFFFFu)));
                dog[r] = dg[r] * __half2float(__ushort_as_half(static_cast<uint16_t>(dmg >> 16)));
                du[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dmu & 0xFFFFu)));
                dou[r] = du[r] * __half2float(__ushort_as_half(static_cast<uint16_t>(dmu >> 16)));
                const uint32_t* qpg = reinterpret_cast<const uint32_t*>(bpg + 4 + sub * 16);
                const uint32_t* qpu = reinterpret_cast<const uint32_t*>(bpu + 4 + sub * 16);
                qg[r][0] = GLIMMER_T16_NT(qpg + 0); qg[r][1] = GLIMMER_T16_NT(qpg + 1);
                qg[r][2] = GLIMMER_T16_NT(qpg + 2); qg[r][3] = GLIMMER_T16_NT(qpg + 3);
                qu[r][0] = GLIMMER_T16_NT(qpu + 0); qu[r][1] = GLIMMER_T16_NT(qpu + 1);
                qu[r][2] = GLIMMER_T16_NT(qpu + 2); qu[r][3] = GLIMMER_T16_NT(qpu + 3);
            }
            const int q8_off = kbx * 8 + sub;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < m_valid) {
                    const Fq4Q8_1* bq8 = X + static_cast<size_t>(c) * n_q8 + q8_off;
                    const int* x = reinterpret_cast<const int*>(bq8->qs);
                    const float dx = __low2float(bq8->ds);
                    int xlo[4], xhi[4], xs = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        xlo[j] = x[j];
                        xhi[j] = x[j + 4];
                        xs = STRATA_DP4A(0x01010101, xlo[j], xs);
                        xs = STRATA_DP4A(0x01010101, xhi[j], xs);
                    }
                    const float s1 = dx * static_cast<float>(xs);
#pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        int dqg = 0, dqu = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            dqg = STRATA_DP4A(static_cast<int>(qg[r][j] & 0x0F0F0F0Fu), xlo[j], dqg);
                            dqg = STRATA_DP4A(static_cast<int>((qg[r][j] >> 4) & 0x0F0F0F0Fu), xhi[j], dqg);
                            dqu = STRATA_DP4A(static_cast<int>(qu[r][j] & 0x0F0F0F0Fu), xlo[j], dqu);
                            dqu = STRATA_DP4A(static_cast<int>((qu[r][j] >> 4) & 0x0F0F0F0Fu), xhi[j], dqu);
                        }
                        ga[r][c] = fmaf(dg[r], dx * static_cast<float>(dqg), fmaf(dog[r], s1, ga[r][c]));
                        ua[r][c] = fmaf(du[r], dx * static_cast<float>(dqu), fmaf(dou[r], s1, ua[r][c]));
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int local_r = (p * RP + r) * 8 + warp;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float gs = fq4_warp_sum_dpp(ga[r][c]);
                const float us = fq4_warp_sum_dpp(ua[r][c]);
                if (lane == 0 && c < m_valid) s_swi[c][local_r] = fq4_silu_mul_rn(gs, us);
            }
        }
    }
    fq4_sync_lds();

    for (int c = warp; c < m_valid; c += 8) {
        const float xi = s_swi[c][lane];
        const float amax = fq4_warp_max(fabsf(xi));
        const float sum = fq4_warp_sum_dpp(xi);
        const float d = ::strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = ::strata::kernels::q8_1_quant(xi, d, amax);
        Fq4Q8_1* dst = Yq + static_cast<size_t>(c) * n_ff_q8 + blockIdx.x;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = ::strata::kernels::q8_1_ds(d, sum);
    }
}

// ---------------- Single-pass T=9..16 K-quant kernels: Q4_K (12), Q5_K (13), Q6_K (14) ----------------
// Eliminates the 2x weight-streaming split in glimmer_engine.cu (for t0=0..16 step 8 -> native_mmvq),
// coalesces qs + {dm,scales} into 16B uint4 cached loads (8 lanes/sb for Q4_K/Q5_K -> 4x less FP32
// scaling overhead; 32 lanes/sb for Q6_K), and shares X loads & x_sum across R=4 rows/warp.
// Verified on RX 6800 (gfx1030, 0 spills, relL1 ~1.5e-7 FP32 machine epsilon vs native_mmvq):
//   Q4_K: lm_head T=16 15.63 -> 3.35 ms (4.67x, 226 GB/s), ffn_gu 1.15 -> 0.34 ms (3.41x, 222 GB/s)
//   Q6_K: lm_head T=16 15.72 -> 5.33 ms (2.95x, 207 GB/s), ffn_gu 1.19 -> 0.48 ms (2.46x, 226 GB/s)
__device__ __forceinline__ uint4 t16_ld_u4(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
}

__device__ __forceinline__ uint32_t t16_ld_u32(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ void t16_decode_kq_hdr_pair(
    const uint4& hdr, int g, float& dw0, float& dw1, float& doff0, float& doff1) {
    const uint32_t s0 = (g & 1) ? (hdr.y >> 16) : (hdr.y & 0xFFFFu);
    const uint32_t s2 = (g & 1) ? (hdr.z >> 16) : (hdr.z & 0xFFFFu);
    const uint32_t s4 = (g & 1) ? (hdr.w >> 16) : (hdr.w & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(g >= 2));
    const uint16_t a0 = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint16_t a1 = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
    dw0   = dm.x * static_cast<float>(a0 & 0xFFu);
    dw1   = dm.x * static_cast<float>(a0 >> 8);
    doff0 = -dm.y * static_cast<float>(a1 & 0xFFu);
    doff1 = -dm.y * static_cast<float>(a1 >> 8);
}

template <int FMT, int R, int NW>
__global__ __launch_bounds__(32 * NW, 1)
void k_kq_t16_8l(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    static_assert(FMT == 12 || FMT == 13, "Q4_K or Q5_K only");
    constexpr size_t BB = (FMT == 12) ? sizeof(block_q4_K) : sizeof(block_q5_K);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = (static_cast<int>(blockIdx.x) * NW + warp) * R;
    if (row0 >= n_out) return;

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t rb = static_cast<size_t>(n_kb) * BB;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        wr[r] = W + static_cast<size_t>(row0 + r < n_out ? row0 + r : row0) * rb;
    }

    float acc[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 16; ++c) acc[r][c] = 0.0f;

    const int kb_off = lane >> 3;          // 0..3 (4 superblocks per warp32)
    const int sub    = lane & 7;           // 0..7
    const int g      = sub >> 1;           // 0..3 (64-weight pair)
    const int half_k = sub & 1;            // 0..1 (16-byte half)
    const int bq8_off = 2 * g;

#pragma unroll 1
    for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
        uint4 q4[R];
        uint4 qh[R];
        float dw0[R], dw1[R], doff0[R], doff1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* bp = wr[r] + static_cast<size_t>(kbx) * BB;
            const uint4 hdr = t16_ld_u4(bp);
            t16_decode_kq_hdr_pair(hdr, g, dw0[r], dw1[r], doff0[r], doff1[r]);
            if constexpr (FMT == 12) {
                q4[r] = t16_ld_u4(bp + 16 + 32 * g + 16 * half_k);
                qh[r] = make_uint4(0, 0, 0, 0);
            } else {
                qh[r] = t16_ld_u4(bp + 16 + 16 * half_k);
                q4[r] = t16_ld_u4(bp + 48 + 32 * g + 16 * half_k);
            }
        }

        const int q8_base = kbx * 8 + bq8_off;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < m_valid) {
                const block_q8_1* bx0 = X + static_cast<size_t>(c) * n_q8 + q8_base;
                const block_q8_1* bx1 = bx0 + 1;
                const uint4 x0 = t16_ld_u4(reinterpret_cast<const uint8_t*>(bx0->qs) + 16 * half_k);
                const uint4 x1 = t16_ld_u4(reinterpret_cast<const uint8_t*>(bx1->qs) + 16 * half_k);
                const float d8_0 = __low2float(bx0->ds);
                const float d8_1 = __low2float(bx1->ds);
                const int s0 = STRATA_DP4A(0x01010101, static_cast<int>(x0.w),
                               STRATA_DP4A(0x01010101, static_cast<int>(x0.z),
                               STRATA_DP4A(0x01010101, static_cast<int>(x0.y),
                               STRATA_DP4A(0x01010101, static_cast<int>(x0.x), 0))));
                const int s1 = STRATA_DP4A(0x01010101, static_cast<int>(x1.w),
                               STRATA_DP4A(0x01010101, static_cast<int>(x1.z),
                               STRATA_DP4A(0x01010101, static_cast<int>(x1.y),
                               STRATA_DP4A(0x01010101, static_cast<int>(x1.x), 0))));
                const float s1_0 = d8_0 * static_cast<float>(s0);
                const float s1_1 = d8_1 * static_cast<float>(s1);

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int dq0 = 0, dq1 = 0;
                    if constexpr (FMT == 12) {
                        dq0 = STRATA_DP4A(static_cast<int>(q4[r].x & 0x0F0F0F0Fu), static_cast<int>(x0.x), dq0);
                        dq0 = STRATA_DP4A(static_cast<int>(q4[r].y & 0x0F0F0F0Fu), static_cast<int>(x0.y), dq0);
                        dq0 = STRATA_DP4A(static_cast<int>(q4[r].z & 0x0F0F0F0Fu), static_cast<int>(x0.z), dq0);
                        dq0 = STRATA_DP4A(static_cast<int>(q4[r].w & 0x0F0F0F0Fu), static_cast<int>(x0.w), dq0);
                        dq1 = STRATA_DP4A(static_cast<int>((q4[r].x >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.x), dq1);
                        dq1 = STRATA_DP4A(static_cast<int>((q4[r].y >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.y), dq1);
                        dq1 = STRATA_DP4A(static_cast<int>((q4[r].z >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.z), dq1);
                        dq1 = STRATA_DP4A(static_cast<int>((q4[r].w >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.w), dq1);
                    } else {
                        const int sh0 = bq8_off;
                        const int sh1 = bq8_off + 1;
                        dq0 = STRATA_DP4A(static_cast<int>((q4[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> sh0) << 4) & 0x10101010u)), static_cast<int>(x0.x), dq0);
                        dq0 = STRATA_DP4A(static_cast<int>((q4[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> sh0) << 4) & 0x10101010u)), static_cast<int>(x0.y), dq0);
                        dq0 = STRATA_DP4A(static_cast<int>((q4[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> sh0) << 4) & 0x10101010u)), static_cast<int>(x0.z), dq0);
                        dq0 = STRATA_DP4A(static_cast<int>((q4[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> sh0) << 4) & 0x10101010u)), static_cast<int>(x0.w), dq0);
                        dq1 = STRATA_DP4A(static_cast<int>(((q4[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> sh1) << 4) & 0x10101010u)), static_cast<int>(x1.x), dq1);
                        dq1 = STRATA_DP4A(static_cast<int>(((q4[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> sh1) << 4) & 0x10101010u)), static_cast<int>(x1.y), dq1);
                        dq1 = STRATA_DP4A(static_cast<int>(((q4[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> sh1) << 4) & 0x10101010u)), static_cast<int>(x1.z), dq1);
                        dq1 = STRATA_DP4A(static_cast<int>(((q4[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> sh1) << 4) & 0x10101010u)), static_cast<int>(x1.w), dq1);
                    }
                    acc[r][c] = fmaf(dw0[r] * d8_0, static_cast<float>(dq0),
                                fmaf(doff0[r], s1_0,
                                fmaf(dw1[r] * d8_1, static_cast<float>(dq1),
                                fmaf(doff1[r], s1_1, acc[r][c]))));
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const float s = fq4_warp_sum_dpp(acc[r][c]);
            if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row0 + r] = s;
        }
    }
}

template <int R, int NW>
__global__ __launch_bounds__(32 * NW, 2)
void k_q6k_t16_rN(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    constexpr size_t BB = 210;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = (static_cast<int>(blockIdx.x) * NW + warp) * R;
    if (row0 >= n_out) return;

    const int nsb = n_in >> 8, xs = n_in >> 5;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        wr[r] = W + static_cast<size_t>(row0 + r < n_out ? row0 + r : row0) * nsb * BB;
    }

    float acc[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 16; ++c) acc[r][c] = 0.0f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        int w0[R], w1[R];
        float ds[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = wr[r] + static_cast<size_t>(sb) * BB;
            const uint32_t l0 = t16_ld_u32(b + ql_off), l1 = t16_ld_u32(b + ql_off + 4);
            const uint32_t h0 = t16_ld_u32(b + qh_off), h1 = t16_ld_u32(b + qh_off + 4);
            const int sc = static_cast<int>(static_cast<int8_t>(b[sc_off]));
            uint16_t dh;
            __builtin_memcpy(&dh, b + 208, 2);
            const float d = __half2float(__ushort_as_half(dh));
            const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
            const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
            w0[r] = static_cast<int>((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w1[r] = static_cast<int>((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            ds[r] = d * static_cast<float>(sc);
        }
        const int xb_off = sb * 8 + xb;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < m_valid) {
                const block_q8_1* xb8 = X + static_cast<size_t>(c) * xs + xb_off;
                const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
                const int q0 = q[0], q1 = q[1];
                const float d8 = __low2float(xb8->ds);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int s = STRATA_DP4A(w1[r], q1, STRATA_DP4A(w0[r], q0, 0));
                    acc[r][c] = fmaf(ds[r] * d8, static_cast<float>(s), acc[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const float s = fq4_warp_sum_dpp(acc[r][c]);
            if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row0 + r] = s;
        }
    }
}

// ---------------- Host dispatchers (T = 9..16, N > 512, K % 256 == 0) ----------------
inline bool launch_iq_t16_mmvq(int ggml_type, const void* W, const void* X_q8_1, float* Y,
                               int n_in, int n_out, int T, hipStream_t stream) {
    if (T < 9 || T > 16 || n_out <= 512 || (n_in & 255) != 0) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const block_q8_1*>(X_q8_1);
    if (ggml_type == 21) {
        if (n_out > 8192) {
            hipLaunchKernelGGL((k_iq_t16_rN<21, 4, 4>), dim3((n_out + 15) / 16), dim3(32, 4), 0, stream, w, x, Y, n_in, n_out, T);
        } else {
            hipLaunchKernelGGL((k_iq_t16_rN<21, 4, 2>), dim3((n_out + 7) / 8), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
        }
        return true;
    }
    if (ggml_type == 22) {
        hipLaunchKernelGGL((k_iq_t16_rN<22, 6, 2>), dim3((n_out + 11) / 12), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
        return true;
    }
    if (ggml_type == 16) {
        if (n_out <= 4096) {
            hipLaunchKernelGGL((k_iq_t16_rN<16, 2, 4>), dim3((n_out + 7) / 8), dim3(32, 4), 0, stream, w, x, Y, n_in, n_out, T);
        } else {
            hipLaunchKernelGGL((k_iq_t16_rN<16, 4, 4>), dim3((n_out + 15) / 16), dim3(32, 4), 0, stream, w, x, Y, n_in, n_out, T);
        }
        return true;
    }
    if (ggml_type == 18) {
        hipLaunchKernelGGL((k_iq_t16_rN<18, 4, 2>), dim3((n_out + 7) / 8), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
        return true;
    }
    if (ggml_type == 17) {
        hipLaunchKernelGGL((k_iq_t16_rN<17, 4, 2>), dim3((n_out + 7) / 8), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
        return true;
    }
    if (ggml_type == 29) {
        hipLaunchKernelGGL((k_iq_t16_rN<29, 4, 2>), dim3((n_out + 7) / 8), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
        return true;
    }
    if (ggml_type == 12) {
        hipLaunchKernelGGL((k_kq_t16_8l<12, 4, 2>), dim3((n_out + 7) / 8), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
        return true;
    }
    if (ggml_type == 13) {
        hipLaunchKernelGGL((k_kq_t16_8l<13, 2, 4>), dim3((n_out + 7) / 8), dim3(32, 4), 0, stream, w, x, Y, n_in, n_out, T);
        return true;
    }
    if (ggml_type == 14) {
        hipLaunchKernelGGL((k_q6k_t16_rN<4, 2>), dim3((n_out + 7) / 8), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
        return true;
    }
    return false;
}

inline bool launch_fq4_t16_mmvq(const void* W, const void* X_q8_1, float* Y,
                                int n_in, int n_out, int T, hipStream_t stream) {
    if (T < 9 || T > 16 || n_out <= 512 || (n_in & 255) != 0) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const Fq4Q8_1*>(X_q8_1);
    if (n_out <= 4096) {
        hipLaunchKernelGGL((k_fq4_t16_rN_in<4, 4>), dim3((n_out + 15) / 16), dim3(32, 4), 0, stream, w, x, Y, n_in, n_out, T);
    } else {
        hipLaunchKernelGGL((k_fq4_t16_rN_in<4, 2>), dim3((n_out + 7) / 8), dim3(32, 2), 0, stream, w, x, Y, n_in, n_out, T);
    }
    return true;
}

inline bool launch_fq4_t16_gu_swiglu_q81(const void* Wg, const void* Wu,
                                         const void* X_q8_1, void* Y_q8_1,
                                         int n_in, int n_ff, int T, hipStream_t stream) {
    if (T < 9 || T > 16 || (n_in & 255) != 0 || (n_ff & 31) != 0) return false;
    hipLaunchKernelGGL((k_fq4_t16_gu_in<2>), dim3(n_ff / 32), dim3(32, 8), 0, stream,
                       static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
                       static_cast<const Fq4Q8_1*>(X_q8_1), static_cast<Fq4Q8_1*>(Y_q8_1),
                       n_in, n_ff, T);
    return true;
}

} // namespace strata::glimmer::t16

#endif // STRATA_GLIMMER_HIP
