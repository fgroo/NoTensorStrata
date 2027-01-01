// engine/src/kernels/cuda/rad_native_kernels.cu
// Zero-WMMA RDNA2/HIP kernels bridging Strata's Qwen4 engine (native_mmvq, Gemm::native,
// native_expert_grouped) to quant/codecs/iqr_mad_dispatch.cuh and quant/codecs/rad_affine_rdna2.cuh.
//
// Design invariants:
//   - ZERO WMMA instructions (pure Wave32 SDOT4 / v_dot4_i32_i8 on gfx103x + portable fallback).
//   - ZERO register spills (Scr == 0 verified on gfx1030).
//   - HIP-Graph safe on decode/verify: per-stream preallocated activation scratch slots (no hipMalloc
//     during capture or replay; grouped expert kernels read n_groups/grp_start on device).

#include "strata/kernels/rad_native_kernels.hpp"
#include "strata/kernels/rad_native_perm.hpp"
#include <unordered_map>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "../../../../quant/codecs/iqr_mad_dispatch.cuh"
#include "../../../../quant/codecs/rad_affine_rdna2.cuh"

namespace strata::kernels {
namespace {

struct Q81BlockRad {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRad) == 36, "Q81BlockRad size mismatch");

// Register-only Wave32 unnormalised Sylvester FWHT-128 on 4 consecutive elements per lane.
__device__ __forceinline__ void warp_fwht128_4(float& x0, float& x1, float& x2, float& x3) {
    // Local H_4 butterflies (h=1, h=2)
    float a0 = x0 + x1, a1 = x0 - x1;
    float a2 = x2 + x3, a3 = x2 - x3;
    float r0 = a0 + a2, r1 = a1 + a3;
    float r2 = a0 - a2, r3 = a1 - a3;
    const uint32_t lane = threadIdx.x & 31u;
    // Cross-lane H_32 butterflies (h=4, 8, 16, 32, 64)
#pragma unroll
    for (uint32_t step = 1u; step <= 16u; step <<= 1) {
        const float o0 = __shfl_xor(r0, step, 32);
        const float o1 = __shfl_xor(r1, step, 32);
        const float o2 = __shfl_xor(r2, step, 32);
        const float o3 = __shfl_xor(r3, step, 32);
        const bool hi = (lane & step) != 0u;
        r0 = hi ? (o0 - r0) : (r0 + o0);
        r1 = hi ? (o1 - r1) : (r1 + o1);
        r2 = hi ? (o2 - r2) : (r2 + o2);
        r3 = hi ? (o3 - r3) : (r3 + o3);
    }
    x0 = r0; x1 = r1; x2 = r2; x3 = r3;
}

__device__ __forceinline__ void quantize_wave_q8_128(float r0, float r1, float r2, float r3,
                                                     uint32_t blk, uint32_t lane,
                                                     uint32_t* __restrict__ out_q8x4,
                                                     float* __restrict__ out_scale) {
    float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) out_scale[blk] = sc;
    out_q8x4[(size_t)blk * 32u + lane] = strata::quant::iqr_mad::pack_i8x4(
        strata::quant::iqr_mad::quant_i8_sym(r0 * inv),
        strata::quant::iqr_mad::quant_i8_sym(r1 * inv),
        strata::quant::iqr_mad::quant_i8_sym(r2 * inv),
        strata::quant::iqr_mad::quant_i8_sym(r3 * inv));
}

// Convert Strata Q8_1 activations [ncols, n_in/32] -> (act_q8x4, act_scale) [ncols, n_in/128].
template <bool ApplyFwht>
__global__ void __launch_bounds__(128, 4)
k_q8_1_to_rad_q8(const Q81BlockRad* __restrict__ x_q8_1,
                 uint32_t* __restrict__ act_q8x4,
                 float* __restrict__ act_scale,
                 uint32_t total_blocks) {
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qblk = blk * 4u + (lane >> 3);
    const uint32_t qoff = (lane & 7u) * 4u;
    const Q81BlockRad& b = x_q8_1[qblk];
    const float d = __half2float(__low2half(b.ds));
    float r0 = static_cast<float>(b.qs[qoff + 0u]) * d;
    float r1 = static_cast<float>(b.qs[qoff + 1u]) * d;
    float r2 = static_cast<float>(b.qs[qoff + 2u]) * d;
    float r3 = static_cast<float>(b.qs[qoff + 3u]) * d;
    if constexpr (ApplyFwht) warp_fwht128_4(r0, r1, r2, r3);
    quantize_wave_q8_128(r0, r1, r2, r3, blk, lane, act_q8x4, act_scale);
}

// Convert FP16 activations [n_tokens, K] (stride ldx) -> (act_q8x4, act_scale) [n_tokens, K/128].
template <bool ApplyFwht>
__global__ void __launch_bounds__(128, 4)
k_f16_to_rad_q8(const uint16_t* __restrict__ x_f16,
                uint32_t* __restrict__ act_q8x4,
                float* __restrict__ act_scale,
                uint32_t n_tokens, uint32_t nkb, uint32_t ldx) {
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_tokens * nkb) return;
    const uint32_t tok = blk / nkb;
    const uint32_t kb = blk - tok * nkb;
    const uint32_t lane = threadIdx.x & 31u;
    const uint16_t* row = x_f16 + (size_t)tok * ldx + (size_t)kb * 128u + lane * 4u;
    const __half2 h01 = *reinterpret_cast<const __half2*>(row);
    const __half2 h23 = *reinterpret_cast<const __half2*>(row + 2u);
    float r0 = __half2float(__low2half(h01));
    float r1 = __half2float(__high2half(h01));
    float r2 = __half2float(__low2half(h23));
    float r3 = __half2float(__high2half(h23));
    if constexpr (ApplyFwht) warp_fwht128_4(r0, r1, r2, r3);
    quantize_wave_q8_128(r0, r1, r2, r3, blk, lane, act_q8x4, act_scale);
}

// Scatter/epilogue when Gemm::native has ldy != N or beta != 0.
__global__ void __launch_bounds__(256, 2)
k_rad_gemm_epilogue(const float* __restrict__ src, float* __restrict__ dst,
                    uint32_t n_tokens, uint32_t N, uint32_t ldy, float beta) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_tokens * N;
    if (idx >= total) return;
    const uint32_t tok = idx / N;
    const uint32_t col = idx - tok * N;
    const size_t di = (size_t)tok * ldy + col;
    dst[di] = (beta == 0.0f) ? src[idx] : fmaf(beta, dst[di], src[idx]);
}

// Gather + Q8_1 -> FWHT-128 Q8_128 for grouped experts (reads total_entries = grp_start[*n_groups] on device).
__global__ void __launch_bounds__(128, 4)
k_gather_q8_1_fwht128(const Q81BlockRad* __restrict__ x_q8_1,
                      const int32_t* __restrict__ ent_tok,
                      const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups,
                      uint32_t* __restrict__ act_q8x4,
                      float* __restrict__ act_scale,
                      uint32_t nkb, uint32_t cap_entries) {
    const int32_t ng = *n_groups;
    const uint32_t total_ent = (ng > 0) ? static_cast<uint32_t>(grp_start[ng]) : 0u;
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t lim = (total_ent < cap_entries ? total_ent : cap_entries) * nkb;
    if (blk >= lim) return;
    const uint32_t ent = blk / nkb;
    const uint32_t kb = blk - ent * nkb;
    const uint32_t tok = static_cast<uint32_t>(ent_tok[ent]);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qblk = (tok * nkb + kb) * 4u + (lane >> 3);
    const uint32_t qoff = (lane & 7u) * 4u;
    const Q81BlockRad& b = x_q8_1[qblk];
    const float d = __half2float(__low2half(b.ds));
    float r0 = static_cast<float>(b.qs[qoff + 0u]) * d;
    float r1 = static_cast<float>(b.qs[qoff + 1u]) * d;
    float r2 = static_cast<float>(b.qs[qoff + 2u]) * d;
    float r3 = static_cast<float>(b.qs[qoff + 3u]) * d;
    warp_fwht128_4(r0, r1, r2, r3);
    quantize_wave_q8_128(r0, r1, r2, r3, blk, lane, act_q8x4, act_scale);
}

// Fused SwiGLU + FWHT-128 -> Q8_128 on gate[ent, n_ff] & up[ent, n_ff] (zero intermediate h traffic!).
__global__ void __launch_bounds__(128, 4)
k_swiglu_fwht128_to_q8(const float* __restrict__ gate,
                       const float* __restrict__ up,
                       const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups,
                       uint32_t* __restrict__ h_q8x4,
                       float* __restrict__ h_scale,
                       uint32_t nkb_ff, uint32_t cap_entries) {
    const int32_t ng = *n_groups;
    const uint32_t total_ent = (ng > 0) ? static_cast<uint32_t>(grp_start[ng]) : 0u;
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t lim = (total_ent < cap_entries ? total_ent : cap_entries) * nkb_ff;
    if (blk >= lim) return;
    const uint32_t lane = threadIdx.x & 31u;
    const size_t base = (size_t)blk * 128u + lane * 4u;
    const float4 g = *reinterpret_cast<const float4*>(gate + base);
    const float4 u = *reinterpret_cast<const float4*>(up + base);
    auto swi = [](float gv, float uv) -> float { return (gv / (1.0f + expf(-gv))) * uv; };
    float r0 = swi(g.x, u.x);
    float r1 = swi(g.y, u.y);
    float r2 = swi(g.z, u.z);
    float r3 = swi(g.w, u.w);
    warp_fwht128_4(r0, r1, r2, r3);
    quantize_wave_q8_128(r0, r1, r2, r3, blk, lane, h_q8x4, h_scale);
}

// Grouped MAD-IQR u4 trellis projection for routed MoE experts (zero WMMA, 2 KiB LDS, 0 spills):
//   blockDim = (32, 4) = 128 threads; grid = (n_out / 16, cap_groups).
//   IsGateUp == true:  writes rows [0..n_ff-1] to gate[e, row] and [n_ff..2*n_ff-1] to up[e, row-n_ff].
//   IsGateUp == false: reads hdr at grp_ptr[g] + down_off, writes out[ent_dst[e], row].
//   Processes up to 8 entries per iteration (4 warps x 2 entries/warp) with 4-warp cooperative
//   weight decode into 2 KiB LDS (zero bank conflicts, up to 8x weight decode amortization).
template <uint32_t B, bool IsGateUp>
__global__ void __launch_bounds__(128, 4)
k_rad_trellis_grouped_proj(const unsigned long long* __restrict__ grp_ptr,
                           const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups,
                           const int32_t* __restrict__ ent_dst,
                           const uint32_t* __restrict__ act_q8x4,   // [entries, nkb, 32]
                           const float* __restrict__ act_scale,     // [entries, nkb]
                           float* __restrict__ out0,                // gate (IsGateUp) or out (!IsGateUp)
                           float* __restrict__ out1,                // up   (IsGateUp) or nullptr
                           uint32_t n_ff, uint32_t n_out, uint32_t nkb,
                           uint64_t mat_off) {
    using namespace strata::quant::iqr_mad;
    using G = Geometry<B>;
    const uint32_t g = blockIdx.y;
    if (static_cast<int32_t>(g) >= *n_groups) return;
    const uint32_t e_beg = static_cast<uint32_t>(grp_start[g]);
    const uint32_t e_end = static_cast<uint32_t>(grp_start[g + 1u]);
    if (e_beg >= e_end) return;

    const uint8_t* mbase = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g])) + mat_off;
    const RadExpertMatrixHdr hdr = *reinterpret_cast<const RadExpertMatrixHdr*>(mbase);
    const uint32_t* units = reinterpret_cast<const uint32_t*>(mbase + hdr.units_off);
    const float* row_scale = reinterpret_cast<const float*>(mbase + hdr.scale_off);
    const float* col_scale = reinterpret_cast<const float*>(mbase + hdr.col_scale_off);
    const uint32_t run_tiles = hdr.run_tiles;
    const uint32_t a = hdr.mad_a;
    const uint32_t b = hdr.mad_b;

    __shared__ uint32_t lds_w[kIqrTileRows * kIqrWaveLanes];  // 2 KiB, zero bank conflicts
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wy = threadIdx.y;  // 0..3
    const uint32_t rt = blockIdx.x;
    const uint32_t rp = prev_tile_in_run(rt, run_tiles);
    const uint32_t r0 = rt * kIqrTileRows;

    constexpr uint32_t MT_W = 2u;  // 4 warps x 2 = 8 entries per pass (keeps VGPRs ~64, 0 spills!)
    for (uint32_t eb = e_beg; eb < e_end; eb += 4u * MT_W) {
        const uint32_t e0 = eb + wy * MT_W;
        const bool v0 = (e0 < e_end);
        const bool v1 = (e0 + 1u < e_end);
        float fsum0[kIqrTileRows];
        float fsum1[kIqrTileRows];
#pragma unroll
        for (uint32_t r = 0; r < kIqrTileRows; ++r) { fsum0[r] = 0.0f; fsum1[r] = 0.0f; }

        #pragma unroll 1
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            const uint32_t* u_cur = units + (size_t)(rt * nkb + kb) * G::kUnitDwords;
            const uint32_t* u_prv = units + (size_t)(rp * nkb + kb) * G::kUnitDwords;
            uint32_t d[G::kND], p[kIqrLaneCols], cw[kIqrLaneCols][G::kColStreamDW];
            load_lane<B>(u_cur, u_prv, lane, d, p);
#pragma unroll
            for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);
#pragma unroll
            for (uint32_t lr = 0; lr < 4u; ++lr) {
                const uint32_t r = wy * 4u + lr;
                lds_w[r * kIqrWaveLanes + lane] = decode_row_packed<B>(cw, 15u - r, a, b);
            }
            __syncthreads();

            if (v0) {
                const float cs = col_scale[kb];
                const uint32_t x0 = act_q8x4[((size_t)e0 * nkb + kb) * 32u + lane];
                const float s0 = act_scale[(size_t)e0 * nkb + kb] * cs;
                const uint32_t x1 = v1 ? act_q8x4[((size_t)(e0 + 1u) * nkb + kb) * 32u + lane] : 0u;
                const float s1 = v1 ? (act_scale[(size_t)(e0 + 1u) * nkb + kb] * cs) : 0.0f;
#pragma unroll
                for (uint32_t r = 0; r < kIqrTileRows; ++r) {
                    const uint32_t w = lds_w[r * kIqrWaveLanes + lane];
                    const int32_t d0 = dot4_i8(w, x0, 0);
                    fsum0[r] = fmaf(static_cast<float>(d0), s0, fsum0[r]);
                    if (v1) {
                        const int32_t d1 = dot4_i8(w, x1, 0);
                        fsum1[r] = fmaf(static_cast<float>(d1), s1, fsum1[r]);
                    }
                }
            }
            __syncthreads();
        }

        if (v0) {
            float* dst0 = nullptr;
            float* dst1 = nullptr;
            uint32_t out_r0 = r0;
            if constexpr (IsGateUp) {
                const bool is_up = (r0 >= n_ff);
                out_r0 = is_up ? (r0 - n_ff) : r0;
                float* base_o = is_up ? out1 : out0;
                dst0 = base_o + (size_t)e0 * n_ff + out_r0;
                if (v1) dst1 = base_o + (size_t)(e0 + 1u) * n_ff + out_r0;
            } else {
                dst0 = out0 + (size_t)ent_dst[e0] * n_out + r0;
                if (v1) dst1 = out0 + (size_t)ent_dst[e0 + 1u] * n_out + r0;
            }
#pragma unroll
            for (uint32_t r = 0; r < kIqrTileRows; ++r) {
                float a0 = fsum0[r];
                float a1 = fsum1[r];
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1) {
                    a0 += __shfl_xor(a0, off, 32);
                    if (v1) a1 += __shfl_xor(a1, off, 32);
                }
                if (lane == 0u) {
                    const float rs = row_scale[r0 + r];
                    dst0[r] = a0 * rs;
                    if (v1) dst1[r] = a1 * rs;
                }
            }
        }
    }
}


// High-throughput zero-WMMA RDNA2 grouped MAD-IQR u4 trellis GEMM for MoE prefill:
//   BN = 128 output rows (8 trellis units decoded in parallel by 8 Wave32s, ZERO redundant decode),
//   BM = 64 entries per pass (up to 64x weight decode amortization vs 8x in legacy 16x8),
//   BK = 128 (single FP32 scale FMA per 128-element block; exact int32 dot4 accumulation),
//   LDS = s_W[32][128] (16 KiB) + s_X[32][64] (8 KiB) = 24 KiB, XOR-swizzled (0 bank conflicts),
//   ds_read_b128 (uint4) + v_dot4_i32_i8, 8x4 micro-tile per thread (64 accum VGPRs, 0 spills).
template <uint32_t B, bool IsGateUp>
__global__ void __launch_bounds__(256, 5)
k_rad_trellis_grouped_128x64(const unsigned long long* __restrict__ grp_ptr,
                             const int32_t* __restrict__ grp_start,
                             const int32_t* __restrict__ n_groups,
                             const int32_t* __restrict__ ent_dst,
                             const uint32_t* __restrict__ act_q8x4,   // [entries, nkb, 32]
                             const float* __restrict__ act_scale,     // [entries, nkb]
                             float* __restrict__ out0,                // gate (IsGateUp) or out (!IsGateUp)
                             float* __restrict__ out1,                // up   (IsGateUp) or nullptr
                             uint32_t n_ff, uint32_t n_out, uint32_t nkb,
                             uint64_t mat_off) {
    using namespace strata::quant::iqr_mad;
    using G = Geometry<B>;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BM = 64u;

    const uint32_t g = blockIdx.y;
    if (static_cast<int32_t>(g) >= *n_groups) return;
    const uint32_t e_beg = static_cast<uint32_t>(grp_start[g]);
    const uint32_t e_end = static_cast<uint32_t>(grp_start[g + 1u]);
    if (e_beg >= e_end) return;

    const uint8_t* mbase = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g])) + mat_off;
    const RadExpertMatrixHdr hdr = *reinterpret_cast<const RadExpertMatrixHdr*>(mbase);
    const uint32_t* units = reinterpret_cast<const uint32_t*>(mbase + hdr.units_off);
    const float* row_scale = reinterpret_cast<const float*>(mbase + hdr.scale_off);
    const float* col_scale = reinterpret_cast<const float*>(mbase + hdr.col_scale_off);
    const uint32_t run_tiles = hdr.run_tiles;
    const uint32_t a = hdr.mad_a;
    const uint32_t b = hdr.mad_b;

    __shared__ uint32_t s_W[32][BN];  // 16 KiB, XOR-swizzled
    __shared__ uint32_t s_X[32][BM];  //  8 KiB, XOR-swizzled

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..7
    const uint32_t rt0 = blockIdx.x * 8u;     // 8 trellis units = 128 rows
    const uint32_t r0 = rt0 * kIqrTileRows;
    const uint32_t nrt = n_out / kIqrTileRows;
    const uint32_t lane_sw = (lane & 7u) << 2;

    // 16 row-groups (tr0 in 0..60, tr1 = tr0+64) x 16 entry-groups (tt in 0..60) = 256 threads.
    // Each thread computes an 8x4 tile (32 int32 acc + 32 float fsum = 64 VGPRs -> 0 spills).
    const uint32_t tr0 = (tid & 15u) * 4u;
    const uint32_t tr1 = tr0 + 64u;
    const uint32_t tt = (tid >> 4) * 4u;

    // Preload row scales once per CTA (constant across all BM passes).
    float rs[8];
    {
        const float4 rv0 = *reinterpret_cast<const float4*>(row_scale + r0 + tr0);
        const float4 rv1 = *reinterpret_cast<const float4*>(row_scale + r0 + tr1);
        rs[0] = rv0.x; rs[1] = rv0.y; rs[2] = rv0.z; rs[3] = rv0.w;
        rs[4] = rv1.x; rs[5] = rv1.y; rs[6] = rv1.z; rs[7] = rv1.w;
    }

    const uint32_t rt = rt0 + wave;
    const uint32_t rp = (rt < nrt) ? prev_tile_in_run(rt, run_tiles) : 0u;

    for (uint32_t eb = e_beg; eb < e_end; eb += BM) {
        float fsum[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int t = 0; t < 4; ++t) fsum[r][t] = 0.0f;

        #pragma unroll 1
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            // Stage 1a: All 8 waves cooperatively decode 8 distinct 16x128 trellis units (128 rows).
            if (rt < nrt) {
                const uint32_t* u_cur = units + (size_t)(rt * nkb + kb) * G::kUnitDwords;
                const uint32_t* u_prv = units + (size_t)(rp * nkb + kb) * G::kUnitDwords;
                uint32_t d[G::kND], p[kIqrLaneCols], cw[kIqrLaneCols][G::kColStreamDW];
                load_lane<B>(u_cur, u_prv, lane, d, p);
#pragma unroll
                for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);
#pragma unroll
                for (uint32_t qr = 0; qr < kIqrTileRows; ++qr) {
                    const uint32_t r = 15u - qr;
                    s_W[lane][(wave * kIqrTileRows + r) ^ lane_sw] = decode_row_packed<B>(cw, qr, a, b);
                }
            } else {
#pragma unroll
                for (uint32_t r = 0; r < kIqrTileRows; ++r) {
                    s_W[lane][(wave * kIqrTileRows + r) ^ lane_sw] = 0u;
                }
            }

            // Stage 1b: All 8 waves cooperatively load 64 entries x 128 K into XOR-swizzled s_X.
#pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t t = wave * 8u + i;
                const uint32_t e = eb + t;
                s_X[lane][t ^ lane_sw] = (e < e_end) ? act_q8x4[((size_t)e * nkb + kb) * 32u + lane] : 0u;
            }
            __syncthreads();

            // Stage 2: Pure register int32 SDOT4 outer products (8x4 x 32 k4 steps = 1024 SDOT4/thread).
            int32_t acc[8][4];
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = 0;

            #pragma unroll 1
            for (uint32_t k4 = 0; k4 < 32u; k4 += 2u) {
                const uint32_t sw0 = (k4 & 7u) << 2;
                const uint32_t sw1 = ((k4 + 1u) & 7u) << 2;
                const uint4 wa0 = *reinterpret_cast<const uint4*>(&s_W[k4][tr0 ^ sw0]);
                const uint4 wb0 = *reinterpret_cast<const uint4*>(&s_W[k4][tr1 ^ sw0]);
                const uint4 xa0 = *reinterpret_cast<const uint4*>(&s_X[k4][tt ^ sw0]);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint4 wa1 = *reinterpret_cast<const uint4*>(&s_W[k4 + 1u][tr0 ^ sw1]);
                const uint4 wb1 = *reinterpret_cast<const uint4*>(&s_W[k4 + 1u][tr1 ^ sw1]);
                const uint4 xa1 = *reinterpret_cast<const uint4*>(&s_X[k4 + 1u][tt ^ sw1]);

                const uint32_t w0[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wb0.x, wb0.y, wb0.z, wb0.w};
                const uint32_t x0[4] = {xa0.x, xa0.y, xa0.z, xa0.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int t = 0; t < 4; ++t) acc[r][t] = dot4_i8(w0[r], x0[t], acc[r][t]);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint32_t w1[8] = {wa1.x, wa1.y, wa1.z, wa1.w, wb1.x, wb1.y, wb1.z, wb1.w};
                const uint32_t x1[4] = {xa1.x, xa1.y, xa1.z, xa1.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int t = 0; t < 4; ++t) acc[r][t] = dot4_i8(w1[r], x1[t], acc[r][t]);
            }

            // Single FP32 scale FMA per 128-element block.
            const float cs = col_scale[kb];
            float xs[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t e = eb + tt + static_cast<uint32_t>(t);
                xs[t] = (e < e_end) ? (act_scale[(size_t)e * nkb + kb] * cs) : 0.0f;
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    fsum[r][t] = fmaf(static_cast<float>(acc[r][t]), xs[t], fsum[r][t]);

            __syncthreads();
        }

        // Stage 3: Coalesced float4 stores scaled by row_scale.
        if constexpr (IsGateUp) {
            const bool is_up = (r0 >= n_ff);
            const uint32_t out_r0 = is_up ? (r0 - n_ff) : r0;
            float* base_o = is_up ? out1 : out0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t e = eb + tt + static_cast<uint32_t>(t);
                if (e < e_end) {
                    float* dst = base_o + (size_t)e * n_ff + out_r0;
                    *reinterpret_cast<float4*>(dst + tr0) =
                        make_float4(fsum[0][t] * rs[0], fsum[1][t] * rs[1], fsum[2][t] * rs[2], fsum[3][t] * rs[3]);
                    *reinterpret_cast<float4*>(dst + tr1) =
                        make_float4(fsum[4][t] * rs[4], fsum[5][t] * rs[5], fsum[6][t] * rs[6], fsum[7][t] * rs[7]);
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t e = eb + tt + static_cast<uint32_t>(t);
                if (e < e_end) {
                    float* dst = out0 + (size_t)ent_dst[e] * n_out + r0;
                    *reinterpret_cast<float4*>(dst + tr0) =
                        make_float4(fsum[0][t] * rs[0], fsum[1][t] * rs[1], fsum[2][t] * rs[2], fsum[3][t] * rs[3]);
                    *reinterpret_cast<float4*>(dst + tr1) =
                        make_float4(fsum[4][t] * rs[4], fsum[5][t] * rs[5], fsum[6][t] * rs[6], fsum[7][t] * rs[7]);
                }
            }
        }
    }
}


// Per-stream preallocated activation scratch pool for decode/verify (HIP-Graph safe, 8 streams max).

// In-place GDN 32-V-head reorder (HF [16, 2] -> Strata/GGUF [2, 16]) on 4096 floats per token in 16 KiB LDS.
__global__ void __launch_bounds__(256, 2)
k_gdn_v_perm_inplace(float* __restrict__ y, uint32_t ldy, uint32_t row0) {
    __shared__ float smem[4096];
    float* row = y + (size_t)blockIdx.x * ldy + row0;
    for (uint32_t i = threadIdx.x; i < 4096u; i += 256u) smem[i] = row[i];
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < 4096u; i += 256u) {
        const uint32_t g = i >> 7;
        const uint32_t d = i & 127u;
        const uint32_t r = ((g & 15u) << 1) | (g >> 4);
        row[i] = smem[(r << 7) | d];
    }
}

std::mutex g_perm_mu;
std::unordered_map<const void*, uint32_t> g_gdn_v_perm_map;

inline bool lookup_gdn_v_perm(const void* desc, uint32_t* row0) {
    auto it = g_gdn_v_perm_map.find(desc);
    if (it == g_gdn_v_perm_map.end()) return false;
    *row0 = it->second;
    return true;
}

struct StreamActSlot {
    void* stream = nullptr;
    uint32_t* q8x4 = nullptr;   // max 16 tokens * 4096 cols = 64 KiB
    float* scale = nullptr;     // max 16 tokens * 32 blocks = 2 KiB
    size_t cap_blocks = 0;
};

struct PrefillActScratch {
    uint32_t* q8x4 = nullptr;
    float* scale = nullptr;
    float* ytmp = nullptr;
    size_t cap_blocks = 0;
    size_t cap_ytmp = 0;
};

struct ExpertActScratch {
    uint32_t* x_q8x4 = nullptr;
    float* x_scale = nullptr;
    uint32_t* h_q8x4 = nullptr;
    float* h_scale = nullptr;
    size_t cap_x_blocks = 0;
    size_t cap_h_blocks = 0;
};

std::mutex g_scratch_mu;
StreamActSlot g_mmvq_slots[8];
PrefillActScratch g_pf_scratch;
ExpertActScratch g_exp_scratch;

void ck_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

StreamActSlot& get_mmvq_slot(void* stream, size_t need_blocks) {
    // Fast lock-free scan for an already-assigned slot matching this stream.
    for (int i = 0; i < 8; ++i) {
        if (g_mmvq_slots[i].stream == stream && g_mmvq_slots[i].cap_blocks >= need_blocks) {
            return g_mmvq_slots[i];
        }
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    const size_t alloc_blk = need_blocks > 512u ? need_blocks : 512u;  // 16 tok * 4096/128 = 512 blocks
    int slot_idx = -1;
    for (int i = 0; i < 8; ++i) {
        if (g_mmvq_slots[i].stream == stream) { slot_idx = i; break; }
    }
    // Prefer an already-preallocated unassigned slot (HIP-Graph capture safe: zero hipMalloc!).
    if (slot_idx < 0) {
        for (int i = 0; i < 8; ++i) {
            if (g_mmvq_slots[i].stream == nullptr && g_mmvq_slots[i].cap_blocks >= need_blocks) {
                slot_idx = i; break;
            }
        }
    }
    if (slot_idx < 0) {
        for (int i = 0; i < 8; ++i) {
            if (g_mmvq_slots[i].q8x4 == nullptr) { slot_idx = i; break; }
        }
    }
    if (slot_idx < 0) slot_idx = static_cast<int>((reinterpret_cast<uintptr_t>(stream) >> 4) & 7u);
    StreamActSlot& sl = g_mmvq_slots[slot_idx];
    if (sl.cap_blocks < alloc_blk) {
        if (sl.q8x4) (void)hipFree(sl.q8x4);
        if (sl.scale) (void)hipFree(sl.scale);
        sl.q8x4 = nullptr; sl.scale = nullptr; sl.cap_blocks = 0;
        ck_hip(hipMalloc(&sl.q8x4, alloc_blk * 32u * sizeof(uint32_t)), "rad_mmvq hipMalloc q8x4");
        ck_hip(hipMalloc(&sl.scale, alloc_blk * sizeof(float)), "rad_mmvq hipMalloc scale");
        sl.cap_blocks = alloc_blk;
    }
    sl.stream = stream;
    return sl;
}

void ensure_pf_scratch(size_t need_blocks, size_t need_ytmp) {
    if (g_pf_scratch.cap_blocks >= need_blocks && g_pf_scratch.cap_ytmp >= need_ytmp) return;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    if (g_pf_scratch.cap_blocks < need_blocks) {
        if (g_pf_scratch.q8x4) (void)hipFree(g_pf_scratch.q8x4);
        if (g_pf_scratch.scale) (void)hipFree(g_pf_scratch.scale);
        ck_hip(hipMalloc(&g_pf_scratch.q8x4, need_blocks * 32u * sizeof(uint32_t)), "rad_pf hipMalloc q8x4");
        ck_hip(hipMalloc(&g_pf_scratch.scale, need_blocks * sizeof(float)), "rad_pf hipMalloc scale");
        g_pf_scratch.cap_blocks = need_blocks;
    }
    if (g_pf_scratch.cap_ytmp < need_ytmp) {
        if (g_pf_scratch.ytmp) (void)hipFree(g_pf_scratch.ytmp);
        ck_hip(hipMalloc(&g_pf_scratch.ytmp, need_ytmp * sizeof(float)), "rad_pf hipMalloc ytmp");
        g_pf_scratch.cap_ytmp = need_ytmp;
    }
}

void ensure_exp_scratch(size_t x_blocks, size_t h_blocks) {
    if (g_exp_scratch.cap_x_blocks >= x_blocks && g_exp_scratch.cap_h_blocks >= h_blocks) return;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    if (g_exp_scratch.cap_x_blocks < x_blocks) {
        const size_t n = x_blocks > 4096u ? x_blocks : 4096u;
        if (g_exp_scratch.x_q8x4) (void)hipFree(g_exp_scratch.x_q8x4);
        if (g_exp_scratch.x_scale) (void)hipFree(g_exp_scratch.x_scale);
        ck_hip(hipMalloc(&g_exp_scratch.x_q8x4, n * 32u * sizeof(uint32_t)), "rad_exp hipMalloc x_q8x4");
        ck_hip(hipMalloc(&g_exp_scratch.x_scale, n * sizeof(float)), "rad_exp hipMalloc x_scale");
        g_exp_scratch.cap_x_blocks = n;
    }
    if (g_exp_scratch.cap_h_blocks < h_blocks) {
        const size_t n = h_blocks > 4096u ? h_blocks : 4096u;
        if (g_exp_scratch.h_q8x4) (void)hipFree(g_exp_scratch.h_q8x4);
        if (g_exp_scratch.h_scale) (void)hipFree(g_exp_scratch.h_scale);
        ck_hip(hipMalloc(&g_exp_scratch.h_q8x4, n * 32u * sizeof(uint32_t)), "rad_exp hipMalloc h_q8x4");
        ck_hip(hipMalloc(&g_exp_scratch.h_scale, n * sizeof(float)), "rad_exp hipMalloc h_scale");
        g_exp_scratch.cap_h_blocks = n;
    }
}

void launch_trellis_linear(const RadTrellisLinearDesc& d,
                           const uint32_t* act_q8x4, const float* act_scale,
                           float* out, uint32_t n_tokens, hipStream_t s) {
    const uint32_t nkb = d.cols / 128u;
    const void* sc = d.has_col_scale ? static_cast<const void*>(d.d_row_scale)
                                     : static_cast<const void*>(d.d_bf16_scale);
    auto go = [&](auto tag) {
        constexpr uint32_t B = decltype(tag)::value;
        if (d.has_col_scale) {
            strata::quant::iqr_mad::launch_iqr_mad_linear_q8<B, true>(
                d.d_units, act_q8x4, act_scale, sc, d.d_col_scale, out,
                n_tokens, d.rows, nkb, d.run_tiles, d.mad_a, d.mad_b, s);
        } else {
            strata::quant::iqr_mad::launch_iqr_mad_linear_q8<B, false>(
                d.d_units, act_q8x4, act_scale, sc, nullptr, out,
                n_tokens, d.rows, nkb, d.run_tiles, d.mad_a, d.mad_b, s);
        }
    };
    switch (d.bits) {
        case 3u: go(std::integral_constant<uint32_t, 3u>{}); break;
        case 4u: go(std::integral_constant<uint32_t, 4u>{}); break;
        case 5u: go(std::integral_constant<uint32_t, 5u>{}); break;
        default: throw std::invalid_argument("rad_native: unsupported trellis bit width " + std::to_string(d.bits));
    }
}

void launch_iq8r_linear(const RadIq8rLinearDesc& d,
                        const uint32_t* act_q8x4, const float* act_scale,
                        float* out, uint32_t n_tokens, hipStream_t s) {
    const uint32_t nkb = d.cols / 128u;
    strata::quant::rad_affine::RadAffineDesc ad{};
    ad.codes = d.d_codes;
    ad.bf16_scale = d.d_bf16_scale;
    ad.row_dw = d.cols / 4u;
    strata::quant::rad_affine::launch_rad_affine_linear_q8<
        strata::quant::rad_affine::RadAffineKind::Iq8r128, 8u>(
        ad, act_q8x4, act_scale, out, n_tokens, d.rows, nkb, s);
}

}  // namespace

void rad_native_mmvq(int rad_type, const void* desc, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 0 || n_in <= 0 || n_out <= 0) return;
    if ((n_in % 128) != 0) throw std::invalid_argument("rad_native_mmvq: n_in must be a multiple of 128");
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t nkb = static_cast<uint32_t>(n_in / 128);
    const uint32_t total_blk = static_cast<uint32_t>(ncols) * nkb;
    StreamActSlot& sl = get_mmvq_slot(stream, total_blk);
    const auto* xq = static_cast<const Q81BlockRad*>(x_q8_1);
    const dim3 qgrid((total_blk + 3u) / 4u), qblock(32u, 4u);

    if (rad_type == kNativeTypeRadTrellis) {
        const auto* d = static_cast<const RadTrellisLinearDesc*>(desc);
        if (d->apply_fwht128) {
            hipLaunchKernelGGL((k_q8_1_to_rad_q8<true>), qgrid, qblock, 0, s, xq, sl.q8x4, sl.scale, total_blk);
        } else {
            hipLaunchKernelGGL((k_q8_1_to_rad_q8<false>), qgrid, qblock, 0, s, xq, sl.q8x4, sl.scale, total_blk);
        }
        launch_trellis_linear(*d, sl.q8x4, sl.scale, y, static_cast<uint32_t>(ncols), s);
        uint32_t perm_r0 = 0u;
        if (lookup_gdn_v_perm(desc, &perm_r0)) {
            hipLaunchKernelGGL(k_gdn_v_perm_inplace, dim3(static_cast<uint32_t>(ncols)), dim3(256u), 0, s,
                               y, static_cast<uint32_t>(n_out), perm_r0);
        }
    } else if (rad_type == kNativeTypeRadIq8r) {
        const auto* d = static_cast<const RadIq8rLinearDesc*>(desc);
        if (d->apply_fwht128) {
            hipLaunchKernelGGL((k_q8_1_to_rad_q8<true>), qgrid, qblock, 0, s, xq, sl.q8x4, sl.scale, total_blk);
        } else {
            hipLaunchKernelGGL((k_q8_1_to_rad_q8<false>), qgrid, qblock, 0, s, xq, sl.q8x4, sl.scale, total_blk);
        }
        launch_iq8r_linear(*d, sl.q8x4, sl.scale, y, static_cast<uint32_t>(ncols), s);
    } else {
        throw std::invalid_argument("rad_native_mmvq: unknown rad_type");
    }
}

void rad_native_gemm_f16(int rad_type, const void* desc, const uint16_t* X_f16, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
                         void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t nkb = static_cast<uint32_t>(K / 128);
    const uint32_t ldx_eff = static_cast<uint32_t>(ldx > 0 ? ldx : K);
    const uint32_t ldy_eff = static_cast<uint32_t>(ldy > 0 ? ldy : N);
    const bool need_epi = (ldy_eff != static_cast<uint32_t>(N)) || (beta != 0.0f);
    const bool apply_fwht = (rad_type == kNativeTypeRadTrellis)
        ? static_cast<const RadTrellisLinearDesc*>(desc)->apply_fwht128
        : static_cast<const RadIq8rLinearDesc*>(desc)->apply_fwht128;

    constexpr int64_t kChunkT = 512;
    const int64_t max_ct = (T < kChunkT) ? T : kChunkT;
    ensure_pf_scratch(static_cast<size_t>(max_ct) * nkb,
                      need_epi ? static_cast<size_t>(max_ct) * static_cast<size_t>(N) : 0u);

    for (int64_t t0 = 0; t0 < T; t0 += kChunkT) {
        const uint32_t ct = static_cast<uint32_t>((T - t0 < kChunkT) ? (T - t0) : kChunkT);
        const uint32_t total_blk = ct * nkb;
        const dim3 qgrid((total_blk + 3u) / 4u), qblock(32u, 4u);
        const uint16_t* Xc = X_f16 + (size_t)t0 * ldx_eff;
        if (apply_fwht) {
            hipLaunchKernelGGL((k_f16_to_rad_q8<true>), qgrid, qblock, 0, s,
                               Xc, g_pf_scratch.q8x4, g_pf_scratch.scale, ct, nkb, ldx_eff);
        } else {
            hipLaunchKernelGGL((k_f16_to_rad_q8<false>), qgrid, qblock, 0, s,
                               Xc, g_pf_scratch.q8x4, g_pf_scratch.scale, ct, nkb, ldx_eff);
        }
        float* Ydst = need_epi ? g_pf_scratch.ytmp : (Y + (size_t)t0 * ldy_eff);
        if (rad_type == kNativeTypeRadTrellis) {
            launch_trellis_linear(*static_cast<const RadTrellisLinearDesc*>(desc),
                                  g_pf_scratch.q8x4, g_pf_scratch.scale, Ydst, ct, s);
            uint32_t perm_r0 = 0u;
            if (lookup_gdn_v_perm(desc, &perm_r0)) {
                hipLaunchKernelGGL(k_gdn_v_perm_inplace, dim3(ct), dim3(256u), 0, s,
                                   Ydst, static_cast<uint32_t>(N), perm_r0);
            }
        } else {
            launch_iq8r_linear(*static_cast<const RadIq8rLinearDesc*>(desc),
                               g_pf_scratch.q8x4, g_pf_scratch.scale, Ydst, ct, s);
        }
        if (need_epi) {
            const uint32_t tot = ct * static_cast<uint32_t>(N);
            hipLaunchKernelGGL(k_rad_gemm_epilogue, dim3((tot + 255u) / 256u), dim3(256u), 0, s,
                               g_pf_scratch.ytmp, Y + (size_t)t0 * ldy_eff,
                               ct, static_cast<uint32_t>(N), ldy_eff, beta);
        }
    }
}

void rad_native_expert_grouped(const NativeExpertLayout& L,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int64_t cap_groups,
                               int64_t cap_entries,
                               const void* x_q8_1,
                               void* scratch,
                               float* out,
                               void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t n_embd = static_cast<uint32_t>(L.n_embd);
    const uint32_t n_ff = static_cast<uint32_t>(L.n_ff);
    const uint32_t nkb_in = n_embd / 128u;
    const uint32_t nkb_ff = n_ff / 128u;
    const uint32_t cap_e = static_cast<uint32_t>(cap_entries);

    ensure_exp_scratch((size_t)cap_e * nkb_in, (size_t)cap_e * nkb_ff);

    const size_t f = (size_t)cap_entries * (size_t)L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~static_cast<size_t>(255u);
    float* gate = static_cast<float*>(scratch);
    float* up = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + fa);

    // 1. Gather ent_tok activations from Q8_1 -> FWHT-128 Q8_128 (device-counted)
    {
        const uint32_t max_blk = cap_e * nkb_in;
        hipLaunchKernelGGL(k_gather_q8_1_fwht128, dim3((max_blk + 3u) / 4u), dim3(32u, 4u), 0, s,
                           static_cast<const Q81BlockRad*>(x_q8_1), ent_tok, grp_start, n_groups,
                           g_exp_scratch.x_q8x4, g_exp_scratch.x_scale, nkb_in, cap_e);
    }
    static const bool wide_enabled = []() {
        const char* v = std::getenv("STRATA_RAD_GROUPED_WIDE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool use_wide = wide_enabled && (cap_e > 128u) && ((n_ff & 127u) == 0u) && ((n_embd & 127u) == 0u);

    // 2. Grouped u4 Gate+Up projection -> gate[cap_e, n_ff], up[cap_e, n_ff]
    if (use_wide) {
        const dim3 grid((2u * n_ff) / 128u, static_cast<uint32_t>(cap_groups));
        hipLaunchKernelGGL((k_rad_trellis_grouped_128x64<4u, true>), grid, dim3(256u), 0, s,
                           grp_ptr, grp_start, n_groups, ent_dst,
                           g_exp_scratch.x_q8x4, g_exp_scratch.x_scale,
                           gate, up, n_ff, 2u * n_ff, nkb_in, 0ull);
    } else {
        const dim3 grid((2u * n_ff) / 16u, static_cast<uint32_t>(cap_groups));
        hipLaunchKernelGGL((k_rad_trellis_grouped_proj<4u, true>), grid, dim3(32u, 4u), 0, s,
                           grp_ptr, grp_start, n_groups, ent_dst,
                           g_exp_scratch.x_q8x4, g_exp_scratch.x_scale,
                           gate, up, n_ff, 2u * n_ff, nkb_in, 0ull);
    }
    // 3. Fused SwiGLU + FWHT-128 -> Q8_128 (zero intermediate h traffic!)
    {
        const uint32_t max_blk = cap_e * nkb_ff;
        hipLaunchKernelGGL(k_swiglu_fwht128_to_q8, dim3((max_blk + 3u) / 4u), dim3(32u, 4u), 0, s,
                           gate, up, grp_start, n_groups,
                           g_exp_scratch.h_q8x4, g_exp_scratch.h_scale, nkb_ff, cap_e);
    }
    // 4. Grouped u4 Down projection -> out[ent_dst[e], n_embd]
    if (use_wide) {
        const dim3 grid(n_embd / 128u, static_cast<uint32_t>(cap_groups));
        hipLaunchKernelGGL((k_rad_trellis_grouped_128x64<4u, false>), grid, dim3(256u), 0, s,
                           grp_ptr, grp_start, n_groups, ent_dst,
                           g_exp_scratch.h_q8x4, g_exp_scratch.h_scale,
                           out, nullptr, n_ff, n_embd, nkb_ff, static_cast<uint64_t>(L.down_off));
    } else {
        const dim3 grid(n_embd / 16u, static_cast<uint32_t>(cap_groups));
        hipLaunchKernelGGL((k_rad_trellis_grouped_proj<4u, false>), grid, dim3(32u, 4u), 0, s,
                           grp_ptr, grp_start, n_groups, ent_dst,
                           g_exp_scratch.h_q8x4, g_exp_scratch.h_scale,
                           out, nullptr, n_ff, n_embd, nkb_ff, static_cast<uint64_t>(L.down_off));
    }
}


void rad_native_register_gdn_v_perm(const void* desc, uint32_t row0) {
    std::lock_guard<std::mutex> lk(g_perm_mu);
    g_gdn_v_perm_map[desc] = row0;
}
void rad_native_clear_gdn_v_perms() {
    std::lock_guard<std::mutex> lk(g_perm_mu);
    g_gdn_v_perm_map.clear();
}

void rad_native_prealloc_scratch() {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    constexpr size_t kSlotBlk = 512u;  // 16 tok * 4096/128
    for (int i = 0; i < 8; ++i) {
        if (g_mmvq_slots[i].cap_blocks < kSlotBlk) {
            if (g_mmvq_slots[i].q8x4) (void)hipFree(g_mmvq_slots[i].q8x4);
            if (g_mmvq_slots[i].scale) (void)hipFree(g_mmvq_slots[i].scale);
            ck_hip(hipMalloc(&g_mmvq_slots[i].q8x4, kSlotBlk * 32u * sizeof(uint32_t)), "rad_prealloc mmvq q8x4");
            ck_hip(hipMalloc(&g_mmvq_slots[i].scale, kSlotBlk * sizeof(float)), "rad_prealloc mmvq scale");
            g_mmvq_slots[i].cap_blocks = kSlotBlk;
            g_mmvq_slots[i].stream = nullptr;
        }
    }
    constexpr size_t kExpBlk = 8192u;  // up to 512 entries * 16 blocks (2048/128)
    if (g_exp_scratch.cap_x_blocks < kExpBlk) {
        if (g_exp_scratch.x_q8x4) (void)hipFree(g_exp_scratch.x_q8x4);
        if (g_exp_scratch.x_scale) (void)hipFree(g_exp_scratch.x_scale);
        ck_hip(hipMalloc(&g_exp_scratch.x_q8x4, kExpBlk * 32u * sizeof(uint32_t)), "rad_prealloc exp x_q8x4");
        ck_hip(hipMalloc(&g_exp_scratch.x_scale, kExpBlk * sizeof(float)), "rad_prealloc exp x_scale");
        g_exp_scratch.cap_x_blocks = kExpBlk;
    }
    if (g_exp_scratch.cap_h_blocks < kExpBlk) {
        if (g_exp_scratch.h_q8x4) (void)hipFree(g_exp_scratch.h_q8x4);
        if (g_exp_scratch.h_scale) (void)hipFree(g_exp_scratch.h_scale);
        ck_hip(hipMalloc(&g_exp_scratch.h_q8x4, kExpBlk * 32u * sizeof(uint32_t)), "rad_prealloc exp h_q8x4");
        ck_hip(hipMalloc(&g_exp_scratch.h_scale, kExpBlk * sizeof(float)), "rad_prealloc exp h_scale");
        g_exp_scratch.cap_h_blocks = kExpBlk;
    }
}

void rad_native_release_scratch() {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    for (int i = 0; i < 8; ++i) {
        if (g_mmvq_slots[i].q8x4) (void)hipFree(g_mmvq_slots[i].q8x4);
        if (g_mmvq_slots[i].scale) (void)hipFree(g_mmvq_slots[i].scale);
        g_mmvq_slots[i] = StreamActSlot{};
    }
    if (g_pf_scratch.q8x4) (void)hipFree(g_pf_scratch.q8x4);
    if (g_pf_scratch.scale) (void)hipFree(g_pf_scratch.scale);
    if (g_pf_scratch.ytmp) (void)hipFree(g_pf_scratch.ytmp);
    g_pf_scratch = PrefillActScratch{};
    if (g_exp_scratch.x_q8x4) (void)hipFree(g_exp_scratch.x_q8x4);
    if (g_exp_scratch.x_scale) (void)hipFree(g_exp_scratch.x_scale);
    if (g_exp_scratch.h_q8x4) (void)hipFree(g_exp_scratch.h_q8x4);
    if (g_exp_scratch.h_scale) (void)hipFree(g_exp_scratch.h_scale);
    g_exp_scratch = ExpertActScratch{};
}

}  // namespace strata::kernels
#else
namespace strata::kernels {
void rad_native_mmvq(int, const void*, const void*, float*, int, int, int, void*) {
    throw std::runtime_error("rad_native_mmvq requires HIP build");
}
void rad_native_gemm_f16(int, const void*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t, float, int64_t, void*) {
    throw std::runtime_error("rad_native_gemm_f16 requires HIP build");
}
void rad_native_expert_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*,
                               const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t,
                               const void*, void*, float*, void*) {
    std::fprintf(stderr, "rad_native_expert_grouped requires HIP build\n");
    std::exit(1);
}
void rad_native_register_gdn_v_perm(const void*, uint32_t) {}
void rad_native_clear_gdn_v_perms() {}
void rad_native_prealloc_scratch() {}
void rad_native_release_scratch() {}
}  // namespace strata::kernels
#endif
