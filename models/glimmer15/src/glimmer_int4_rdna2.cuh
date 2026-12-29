#pragma once
// engine/src/glimmer15/glimmer_int4_rdna2.cuh
// Native Wave32 RDNA2 (gfx1030/1031/1032) kernels for Meta Muse-Glimmer 1.5 INT4 (fractional_q4):
//
// 1. FQ4_256 (custom lossless split-half layout, 132 B / 256 weights = 4.125 bpw, -8.3% vs Q4_K):
//      bytes [0..1]   : fp16 d (weight_scale)
//      bytes [2..3]   : fp16 off (fractional weight_offset)
//      bytes [4..131] : 8 sub-blocks x 16 B; for sub-block b in 0..7, j in 0..15:
//                       lo nibble -> w[b*32 + j],  hi nibble -> w[b*32 + j + 16]
//    ZERO v_perm_b32, ZERO FP8 decode, ZERO E2M1 LUT! Straight nibble mask into sdot4!
//
// 2. Meta raw fractional_q4 (low_nibble_even_col, uint8[N, K/2] + fp16 scale[N, K/256] + fp16 off[N, K/256]):
//    Uses __builtin_amdgcn_perm to interleave even/odd nibbles back to sequential Q8_1 order on-the-fly.
//
// Exact dot math per 256-weight super-block (8 Q8_1 blocks):
//   sum((q + off) * d * dx * x) = d * (sum_b dx[b]*sdot4(q_b, x_b) + off * sum_b dx[b]*sdot4(1, x_b))
//
// Note: 0-GPU verified (compile + VGPR/spill + objdump + CPU AVX2 bijection tests).

#include "glimmer_hip_compat.cuh"

#if defined(STRATA_GLIMMER_HIP)

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <hip/hip_fp16.h>
#include <cstdint>

namespace strata::glimmer::fq4 {

struct __attribute__((packed)) BlockFq4_256 {
    uint16_t d;        // fp16 weight_scale
    uint16_t off;      // fp16 fractional weight_offset
    uint8_t  qs[128];  // split-half uint4 codes: 8 x 16 B
};
static_assert(sizeof(BlockFq4_256) == 132, "BlockFq4_256 must be 132 bytes per 256 weights");

struct Fq4Q8_1 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Fq4Q8_1) == 36, "Fq4Q8_1 must match ggml block_q8_1 (36 B)");

#if defined(__HIPCC__) && !defined(STRATA_NO_NT_WEIGHTS)
#define GLIMMER_FQ4_NT(p) __builtin_nontemporal_load(p)
#else
#define GLIMMER_FQ4_NT(p) (*(p))
#endif

__device__ __forceinline__ float fq4_warp_sum_dpp(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    v += __shfl_xor(v, 16, 32);
    unsigned b = __float_as_uint(v);
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x168, 0xf, 0xf, false)));
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x164, 0xf, 0xf, false)));
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x162, 0xf, 0xf, false)));
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x161, 0xf, 0xf, false)));
    return __uint_as_float(b);
#else
    for (int d = 16; d > 0; d >>= 1) v += glimmer_shfl_xor(v, d);
    return v;
#endif
}

__device__ __forceinline__ float fq4_warp_max(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    unsigned b = __float_as_uint(v);
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x168, 0xf, 0xf, false))));
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x164, 0xf, 0xf, false))));
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x162, 0xf, 0xf, false))));
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x161, 0xf, 0xf, false))));
    return __uint_as_float(b);
#else
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, glimmer_shfl_xor(v, d));
    return v;
#endif
}

__device__ __forceinline__ void fq4_sync_lds() {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// Compute dot of 1 split-half sub-block (32 unsigned 4-bit weights, 4 uint32_t) x 1 Fq4Q8_1 block.
// Returns (dot(q, x_q), dot(1, x_q)) scaled by dx.
__device__ __forceinline__ void fq4_sub32_dot(
    const uint32_t q4[4], const Fq4Q8_1* bq8,
    float& out_d_q, float& out_d_1) {
    const int* x = reinterpret_cast<const int*>(bq8->qs);
    const float dx = __low2float(bq8->ds);
    int dq = 0, d1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int wlo = static_cast<int>(q4[j] & 0x0F0F0F0Fu);
        const int whi = static_cast<int>((q4[j] >> 4) & 0x0F0F0F0Fu);
        const int xlo = x[j];
        const int xhi = x[j + 4];
        dq = STRATA_DP4A(wlo, xlo, dq);
        dq = STRATA_DP4A(whi, xhi, dq);
        d1 = STRATA_DP4A(0x01010101, xlo, d1);
        d1 = STRATA_DP4A(0x01010101, xhi, d1);
    }
    out_d_q = dx * static_cast<float>(dq);
    out_d_1 = dx * static_cast<float>(d1);
}

// Single-pass FQ4_256 row dot across NC columns (4 super-blocks per Wave32 step).
// Zero v_perm_b32, zero FP8 decode, zero LDS tables!
template <int NC>
__device__ __forceinline__ void fq4_row_dot(
    const uint8_t* __restrict__ w_row,
    const Fq4Q8_1* __restrict__ xq,
    int n_kb, int n_q8, int lane, int m_valid,
    float (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const int kb_off = lane >> 3; // 0..3 (4 super-blocks/wave = 1024 weights/step)
    const int sub = lane & 7;     // 0..7 (32 weights each)

    for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
        const uint8_t* bp = w_row + static_cast<size_t>(kbx) * sizeof(BlockFq4_256);
        uint32_t dm_u32;
        __builtin_memcpy(&dm_u32, bp, 4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u32 & 0xFFFFu)));
        const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u32 >> 16)));
        const float d_off = d * off;

        const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 4 + sub * 16);
        uint32_t q4[4];
        q4[0] = GLIMMER_FQ4_NT(qp + 0);
        q4[1] = GLIMMER_FQ4_NT(qp + 1);
        q4[2] = GLIMMER_FQ4_NT(qp + 2);
        q4[3] = GLIMMER_FQ4_NT(qp + 3);

        const int q8_off = kbx * 8 + sub;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < m_valid) {
                float sq = 0.0f, s1 = 0.0f;
                fq4_sub32_dot(q4, xq + static_cast<size_t>(c) * n_q8 + q8_off, sq, s1);
                acc[c] = fmaf(d, sq, fmaf(d_off, s1, acc[c]));
            }
        }
    }
}

// Meta raw fractional_q4 (low_nibble_even_col) row dot: interleaves via native v_perm_b32.
__device__ __forceinline__ void fq4_raw_unpack8(uint32_t packed, int& w03, int& w47) {
    const uint32_t ev = packed & 0x0F0F0F0Fu;
    const uint32_t od = (packed >> 4) & 0x0F0F0F0Fu;
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    w03 = static_cast<int>(__builtin_amdgcn_perm(od, ev, 0x05010400u));
    w47 = static_cast<int>(__builtin_amdgcn_perm(od, ev, 0x07030602u));
#else
    w03 = static_cast<int>((ev & 0xFFu) | ((od & 0xFFu) << 8) |
                           ((ev & 0xFF00u) << 8) | ((od & 0xFF00u) << 16));
    w47 = static_cast<int>(((ev >> 16) & 0xFFu) | (((od >> 16) & 0xFFu) << 8) |
                           (((ev >> 16) & 0xFF00u) << 8) | (((od >> 16) & 0xFF00u) << 16));
#endif
}

template <int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_fq4_mmvq(
    const uint8_t* __restrict__ W,
    const Fq4Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    if (row >= n_out) return;
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const uint8_t* w_row = W + static_cast<size_t>(row) * static_cast<size_t>(n_kb) * sizeof(BlockFq4_256);
    float acc[NC];
    fq4_row_dot<NC>(w_row, X, n_kb, n_q8, lane, m_valid, acc);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = fq4_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row] = s;
    }
}

template <int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_fq4_raw_mmvq(
    const uint8_t* __restrict__ W_packed,
    const uint16_t* __restrict__ W_scale,
    const uint16_t* __restrict__ W_offset,
    const Fq4Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    if (row >= n_out) return;
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const uint8_t* wp_row = W_packed + static_cast<size_t>(row) * (n_in >> 1);
    const uint16_t* ws_row = W_scale + static_cast<size_t>(row) * n_kb;
    const uint16_t* wo_row = W_offset + static_cast<size_t>(row) * n_kb;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const int kb_off = lane >> 3;
    const int sub = lane & 7;
    for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
        const float d = __half2float(__ushort_as_half(GLIMMER_FQ4_NT(ws_row + kbx)));
        const float off = __half2float(__ushort_as_half(GLIMMER_FQ4_NT(wo_row + kbx)));
        const float d_off = d * off;
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(wp_row + kbx * 128 + sub * 16);
        int w[8];
        fq4_raw_unpack8(GLIMMER_FQ4_NT(qp + 0), w[0], w[1]);
        fq4_raw_unpack8(GLIMMER_FQ4_NT(qp + 1), w[2], w[3]);
        fq4_raw_unpack8(GLIMMER_FQ4_NT(qp + 2), w[4], w[5]);
        fq4_raw_unpack8(GLIMMER_FQ4_NT(qp + 3), w[6], w[7]);
        const int q8_off = kbx * 8 + sub;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < m_valid) {
                const Fq4Q8_1* bx = X + static_cast<size_t>(c) * n_q8 + q8_off;
                const int* x = reinterpret_cast<const int*>(bx->qs);
                const float dx = __low2float(bx->ds);
                int dq = 0, d1 = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dq = STRATA_DP4A(w[j], x[j], dq);
                    d1 = STRATA_DP4A(0x01010101, x[j], d1);
                }
                acc[c] = fmaf(d * dx, static_cast<float>(dq), fmaf(d_off * dx, static_cast<float>(d1), acc[c]));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = fq4_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row] = s;
    }
}

__device__ __forceinline__ float fq4_silu_mul_rn(float g, float u) {
#pragma clang fp contract(off)
    return (g / (1.0f + __expf(-g))) * u;
}

// Fused FQ4_256 gate + up + SwiGLU + q8_1 (sequential gate->up passes for low VGPRs).
template <int NC>
__global__ __launch_bounds__(256, 3)
void k_fq4_gu_swiglu_q81(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const Fq4Q8_1* __restrict__ X,
    Fq4Q8_1* __restrict__ Yq,
    int n_in, int n_ff, int m_valid) {
    __shared__ float s_swi[NC][32];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const int n_ff_q8 = n_ff >> 5;
    const size_t rb = static_cast<size_t>(n_kb) * sizeof(BlockFq4_256);
    const int col_base = static_cast<int>(blockIdx.x) * 32;

    for (int p = 0; p < 4; ++p) {
        const int local_r = p * 8 + warp;
        const int row = col_base + local_r;
        float acc[NC];
        fq4_row_dot<NC>(Wg + static_cast<size_t>(row) * rb, X, n_kb, n_q8, lane, m_valid, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float gs = fq4_warp_sum_dpp(acc[c]);
            if (lane == 0 && c < m_valid) s_swi[c][local_r] = gs;
        }
        fq4_row_dot<NC>(Wu + static_cast<size_t>(row) * rb, X, n_kb, n_q8, lane, m_valid, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float us = fq4_warp_sum_dpp(acc[c]);
            if (lane == 0 && c < m_valid) s_swi[c][local_r] = fq4_silu_mul_rn(s_swi[c][local_r], us);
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

// --------------------------------------------------------------------------------------------------
// LDS-staged verify path for T = 9..16 (23.12.2026, PLAN 4x).  The T<=16 lane mapping and arithmetic of
// k_fq4_mmvq / fq4_row_dot are reproduced EXACTLY (same kbx sequence per lane, same fp32 fma per
// accumulator, same DPP tree) - only the activation blocks are staged into LDS once per k-step by the
// whole workgroup instead of being re-read from L2 as ~9 scalar loads per column per lane (the 93 GB/s
// of the 23.12. profile: 16 columns x 9 loads per 16 B of weights).  Bitwise identical outputs.
// --------------------------------------------------------------------------------------------------
constexpr int FQ4_LDS_SB = 4;  // super-blocks per k-step (the old lane layout's kb_off covers 4)

// Stage the k-step's activation blocks: X[c, (kb0+sb)*8 + sub] -> lds[(sb*NC + c)*8 + sub], c < m_valid.
template <int NC>
__device__ __forceinline__ void fq4_lds_stage(
    const Fq4Q8_1* __restrict__ X, Fq4Q8_1* __restrict__ lds,
    int kb0, int n_kb, int n_q8, int m_valid, int tid, int nthreads) {
    constexpr int TOTAL = FQ4_LDS_SB * NC * 8;
    for (int idx = tid; idx < TOTAL; idx += nthreads) {
        const int sb = idx / (NC * 8);
        const int c = (idx >> 3) % NC;
        const int sub = idx & 7;
        if (c < m_valid && kb0 + sb < n_kb) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(c) * n_q8 + (kb0 + sb) * 8 + sub);
            uint32_t* dst = reinterpret_cast<uint32_t*>(lds + idx);
#pragma unroll
            for (int i = 0; i < 9; ++i) dst[i] = src[i];  // sizeof(Fq4Q8_1) == 36 == 9 x 4 B
        }
    }
}

template <int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_fq4_mmvq_lds(
    const uint8_t* __restrict__ W,
    const Fq4Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    __shared__ Fq4Q8_1 x_step[FQ4_LDS_SB * NC * 8];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const uint8_t* w_row = W + static_cast<size_t>(row) * static_cast<size_t>(n_kb) * sizeof(BlockFq4_256);
    const int kb_off = lane >> 3;  // 0..3: the same super-block-per-lane layout as fq4_row_dot
    const int sub = lane & 7;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const int tid = warp * 32 + lane;
    const int nthreads = 32 * N_WARPS;
    for (int kb0 = 0; kb0 < n_kb; kb0 += FQ4_LDS_SB) {
        fq4_lds_stage<NC>(X, x_step, kb0, n_kb, n_q8, m_valid, tid, nthreads);
        fq4_sync_lds();
        if (kb0 + kb_off < n_kb) {
            const uint8_t* bp = w_row + static_cast<size_t>(kb0 + kb_off) * sizeof(BlockFq4_256);
            uint32_t dm_u32;
            __builtin_memcpy(&dm_u32, bp, 4);
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u32 & 0xFFFFu)));
            const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u32 >> 16)));
            const float d_off = d * off;
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 4 + sub * 16);
            uint32_t q4[4];
            q4[0] = GLIMMER_FQ4_NT(qp + 0);
            q4[1] = GLIMMER_FQ4_NT(qp + 1);
            q4[2] = GLIMMER_FQ4_NT(qp + 2);
            q4[3] = GLIMMER_FQ4_NT(qp + 3);
            const int lds_base = (kb_off * NC) * 8;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < m_valid) {
                    float sq = 0.0f, s1 = 0.0f;
                    fq4_sub32_dot(q4, &x_step[lds_base + c * 8 + sub], sq, s1);
                    acc[c] = fmaf(d, sq, fmaf(d_off, s1, acc[c]));
                }
            }
        }
        fq4_sync_lds();
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = fq4_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row] = s;
    }
}

// The SiLU-gate * up elementwise + q8_1 quantize tail of the split verify FFN: one warp per 32-column
// block, one (token c, column) value = fq4_silu_mul_rn(g, u) - the fused kernel's exact tail math.
__global__ __launch_bounds__(32 * 16, 4)
void k_fq4_silu_quant(const float* __restrict__ G, const float* __restrict__ U,
                      Fq4Q8_1* __restrict__ Yq, int n_ff, int m_valid) {
    const int blk = blockIdx.x;                 // one 32-column block of n_ff
    const int c = threadIdx.y;                  // token
    const int lane = threadIdx.x;               // element in the block
    if (c >= m_valid) return;
    const size_t off = static_cast<size_t>(c) * n_ff + blk * 32 + lane;
    const float xi = fq4_silu_mul_rn(G[off], U[off]);
    const float amax = fq4_warp_max(fabsf(xi));
    const float sum = fq4_warp_sum_dpp(xi);
    const float d = ::strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = ::strata::kernels::q8_1_quant(xi, d, amax);
    Fq4Q8_1* dst = Yq + static_cast<size_t>(c) * (n_ff >> 5) + blk;
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = ::strata::kernels::q8_1_ds(d, sum);
}

inline bool launch_fq4_mmvq_lds(const void* W, const void* X_q8_1, float* Y,
                                int n_in, int n_out, int T, hipStream_t stream) {
    if (T < 9 || T > 16 || (n_in & 255) != 0) return false;
    auto go = [&]<int NC, int NW>() {
        hipLaunchKernelGGL((k_fq4_mmvq_lds<NC, NW>), dim3((n_out + NW - 1) / NW), dim3(32, NW), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const Fq4Q8_1*>(X_q8_1),
                           Y, n_in, n_out, T);
    };
    if (n_out <= 512) go.template operator()<16, 1>();
    else go.template operator()<16, 4>();
    return true;
}

// The split verify FFN for T = 9..16: gate then up through k_fq4_mmvq_lds into fp32 scratch
// (scratch = [2][T * n_ff] floats), then the SiLU+quantize tail into Yq.  Same kernel math as
// k_fq4_gu_swiglu_q81 (fq4_row_dot + warp_sum + fq4_silu_mul_rn + the same q8_1 quant), so bitwise
// identical outputs; the scratch must hold 2 * T * n_ff floats (2.9 MB at T=16, n_ff=22528 max).
inline bool launch_fq4_gu_split_lds(const void* Wg, const void* Wu, const void* X_q8_1,
                                    float* scratch, void* Yq_v, int n_in, int n_ff, int T,
                                    hipStream_t stream) {
    if (T < 9 || T > 16 || (n_in & 255) != 0) return false;
    Fq4Q8_1* const Yq = static_cast<Fq4Q8_1*>(Yq_v);
    if (!launch_fq4_mmvq_lds(Wg, X_q8_1, scratch, n_in, n_ff, T, stream)) return false;
    if (!launch_fq4_mmvq_lds(Wu, X_q8_1, scratch + static_cast<size_t>(T) * n_ff, n_in, n_ff, T, stream)) return false;
    hipLaunchKernelGGL((k_fq4_silu_quant), dim3(n_ff >> 5), dim3(32, 16), 0, stream,
                       scratch, scratch + static_cast<size_t>(T) * n_ff, Yq, n_ff, T);
    return true;
}

// Prefill helper: dequantize FQ4_256 [rows, cols] -> FP16 [rows, cols] for rocBLAS GemmEx.
__global__ void k_fq4_dequant_f16(
    const uint8_t* __restrict__ src, __half* __restrict__ dst,
    int64_t total_blocks) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 2;  // 0..7
    const int g = lane & 3;     // 0..3 (4 bytes = 4 lo + 4 hi = 8 weights)
    const uint8_t* bp = src + blk * sizeof(BlockFq4_256);
    uint32_t dm;
    __builtin_memcpy(&dm, bp, 4);
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
    const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
    uint32_t q4;
    __builtin_memcpy(&q4, bp + 4 + sub * 16 + g * 4, 4);
    __half* out = dst + blk * 256 + sub * 32 + g * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (q4 >> (8 * i)) & 0xFFu;
        const float vlo = (static_cast<float>(byte & 0x0Fu) + off) * d;
        const float vhi = (static_cast<float>(byte >> 4) + off) * d;
        out[i] = __float2half_rn(vlo);
        out[i + 16] = __float2half_rn(vhi);
    }
}

// Host dispatchers
inline bool launch_fq4_mmvq(const void* W, const void* X_q8_1, float* Y,
                            int n_in, int n_out, int T, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0) return false;
    auto go = [&]<int NC, int NW>() {
        hipLaunchKernelGGL((k_fq4_mmvq<NC, NW>), dim3((n_out + NW - 1) / NW), dim3(32, NW), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const Fq4Q8_1*>(X_q8_1),
                           Y, n_in, n_out, T);
    };
    if (n_out <= 512) {
        if (T == 1) go.template operator()<1, 1>();
        else if (T <= 4) go.template operator()<4, 1>();
        else if (T <= 8) go.template operator()<8, 1>();
        else go.template operator()<16, 1>();
    } else {
        if (T == 1) go.template operator()<1, 4>();
        else if (T <= 4) go.template operator()<4, 4>();
        else if (T <= 8) go.template operator()<8, 4>();
        else go.template operator()<16, 4>();
    }
    return true;
}

inline bool launch_fq4_raw_mmvq(const void* W_packed, const void* W_scale, const void* W_offset,
                                const void* X_q8_1, float* Y,
                                int n_in, int n_out, int T, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0) return false;
    constexpr int NW = 4;
    const dim3 grid((n_out + NW - 1) / NW), block(32, NW);
    auto go = [&]<int NC>() {
        hipLaunchKernelGGL((k_fq4_raw_mmvq<NC, NW>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(W_packed),
                           static_cast<const uint16_t*>(W_scale),
                           static_cast<const uint16_t*>(W_offset),
                           static_cast<const Fq4Q8_1*>(X_q8_1), Y, n_in, n_out, T);
    };
    if (T == 1) go.template operator()<1>();
    else if (T <= 4) go.template operator()<4>();
    else if (T <= 8) go.template operator()<8>();
    else go.template operator()<16>();
    return true;
}

inline bool launch_fq4_gu_swiglu_q81(const void* Wg, const void* Wu,
                                     const void* X_q8_1, void* Y_q8_1,
                                     int n_in, int n_ff, int T, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0 || (n_ff & 31) != 0) return false;
    const dim3 grid(n_ff / 32), block(32, 8);
    auto go = [&]<int NC>() {
        hipLaunchKernelGGL((k_fq4_gu_swiglu_q81<NC>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
                           static_cast<const Fq4Q8_1*>(X_q8_1), static_cast<Fq4Q8_1*>(Y_q8_1),
                           n_in, n_ff, T);
    };
    if (T == 1) go.template operator()<1>();
    else if (T <= 4) go.template operator()<4>();
    else if (T <= 8) go.template operator()<8>();
    else go.template operator()<16>();
    return true;
}

inline void launch_fq4_dequant_f16(const void* W, __half* dst, int64_t rows, int64_t cols, hipStream_t stream) {
    const int64_t total_blocks = rows * (cols >> 8);
    const int warps_per_blk = 8; // 256 threads
    const dim3 grid((total_blocks + warps_per_blk - 1) / warps_per_blk);
    hipLaunchKernelGGL(k_fq4_dequant_f16, grid, dim3(warps_per_blk * 32), 0, stream,
                       static_cast<const uint8_t*>(W), dst, total_blocks);
}

} // namespace strata::glimmer::fq4

#endif // STRATA_GLIMMER_HIP

