#pragma once
// engine/include/strata/kernels/rdna2_fdot2_gemm.cuh
// Shared discrete RDNA2 (gfx1030/1031/1032) strictly 0-ULP bit-exact FP16 x FP16 -> FP32/FP16 GEMM
// using 32-bit VOP2 v_dot2c_f32_f16, [kp][row] XOR-swizzled double-buffered LDS, and L2 super-tiling.
//
// Computes: Y[t, n] = (beta != 0 ? beta * Y[t, n] : 0) + sum_{k=0..K-1} float(X[t, k]) * float(W[n, k])
//   X: [T, K] row-major FP16 (row stride K halves, K % 32 == 0)
//   W: [N, K] row-major FP16 (row stride K halves)
//   Y: [T, ldy] row-major FP32 (HSS) or FP16 (HHS)
//
// Bit-exactness: 128x128/128x64 accumulate in strictly ascending K with hardware v_dot2c_f32_f16 ->
// bit_diffs == 0 (0 ULP) vs reference v_dot2c_f32_f16 and rocBLAS HSS (f16 -> f32) across aligned and
// non-aligned T/N shapes. k_fdot2_skinny_n (1 <= N < 128) reduces across 32 lanes via fdot2_wsum32
// (DPP row_xmask + permlanex16) and is FP32-epsilon (max_abs <= 1.2e-6, relL1 ~5e-7).
// Multi-arch safe: compiles cleanly for gfx1030/gfx1100/gfx1201; runtime dispatch gated to gfx1030/1031/1032.

#if defined(__HIPCC__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels::rdna2_fdot2 {

using Chunk128 = uint4;

__device__ __forceinline__ float dot2c_f16(uint32_t a, uint32_t b, float c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    __asm__("v_dot2c_f32_f16 %0, %1, %2" : "+v"(c) : "v"(a), "v"(b));
    return c;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, a),
                                  __builtin_bit_cast(f16x2_t, b), c, false);
#else
    const __half2 ah = __builtin_bit_cast(half2, a);
    const __half2 bh = __builtin_bit_cast(half2, b);
    const float2 af = __half22float2(ah);
    const float2 bf = __half22float2(bh);
    return fmaf(af.y, bf.y, fmaf(af.x, bf.x, c));
#endif
}

__device__ __forceinline__ uint32_t swiz_blk_r4(uint32_t blk, uint32_t r4) {
    return (r4 ^ ((blk & 3u) << 1)) * 4u;
}

__device__ __forceinline__ void map_super_tile(uint32_t pid, uint32_t tiles_m, uint32_t tiles_n,
                                               uint32_t group_m, uint32_t& tile_m, uint32_t& tile_n) {
    const uint32_t tpg = group_m * tiles_n;
    const uint32_t gid = pid / tpg;
    const uint32_t fm  = gid * group_m;
    const uint32_t cgm = (tiles_m - fm < group_m) ? (tiles_m - fm) : group_m;
    const uint32_t lpid = pid - gid * tpg;
    const uint32_t col  = lpid / cgm;
    tile_m = fm + (lpid - col * cgm);
    tile_n = (gid & 1u) ? (tiles_n - 1u - col) : col;
}

template <typename OutT, bool ADD_BETA>
__device__ __forceinline__ void store_elem(OutT* dst, float val, float beta) {
    if constexpr (std::is_same_v<OutT, float>) {
        *dst = ADD_BETA ? fmaf(beta, *dst, val) : val;
    } else {
        const float out_v = ADD_BETA ? fmaf(beta, __half2float(__ushort_as_half(*dst)), val) : val;
        *dst = __half_as_ushort(__float2half_rn(out_v));
    }
}

template <typename OutT, bool ADD_BETA>
__device__ __forceinline__ void store_vec4(OutT* dst, float v0, float v1, float v2, float v3, float beta) {
    if constexpr (std::is_same_v<OutT, float>) {
        if constexpr (!ADD_BETA) {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        } else {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(
                fmaf(beta, cur.x, v0), fmaf(beta, cur.y, v1),
                fmaf(beta, cur.z, v2), fmaf(beta, cur.w, v3));
        }
    } else {
        if constexpr (!ADD_BETA) {
            const uint32_t h01 = __builtin_bit_cast(uint32_t, __floats2half2_rn(v0, v1));
            const uint32_t h23 = __builtin_bit_cast(uint32_t, __floats2half2_rn(v2, v3));
            *reinterpret_cast<uint2*>(dst) = make_uint2(h01, h23);
        } else {
            store_elem<OutT, true>(dst + 0, v0, beta);
            store_elem<OutT, true>(dst + 1, v1, beta);
            store_elem<OutT, true>(dst + 2, v2, beta);
            store_elem<OutT, true>(dst + 3, v3, beta);
        }
    }
}

// ============================================================================
// Kernel 1: 128x128 8x8/thread, 256t, double-buffered BK=32 (32K) or BK=64 (64K)
//           Full-tile zero-branch fast path + safe masked tail path for arbitrary T, N!
// ============================================================================
template <typename OutT, uint32_t BK_CH, bool ADD_BETA>
__global__ void __launch_bounds__(256, 2)
k_fdot2_128x128_db(const Chunk128* __restrict__ X, const Chunk128* __restrict__ W,
                   OutT* __restrict__ Y, uint32_t T, uint32_t N, uint32_t K_chunks,
                   uint32_t ldy, float beta) {
    constexpr uint32_t BM = 128, BN = 128, BK_PAIR = BK_CH * 4u;
    constexpr uint32_t R_PASS = 256u / BK_CH;
    constexpr uint32_t N_PASS = BM / R_PASS;
    __shared__ alignas(128) uint32_t Xs[2][BK_PAIR][BM];
    __shared__ alignas(128) uint32_t Ws[2][BK_PAIR][BN];

    const uint32_t tiles_m = (T + BM - 1u) / BM;
    const uint32_t tiles_n = (N + BN - 1u) / BN;
    uint32_t tm, tn;
    map_super_tile(blockIdx.x, tiles_m, tiles_n, 8u, tm, tn);
    const uint32_t row0 = tm * BM, col0 = tn * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t tx = tid & 15u, ty = tid >> 4;
    const uint32_t lr = tid / BK_CH, lc = tid % BK_CH, lkp = lc << 2, sw = (lc & 3u) << 1;

    uint32_t w_idx[N_PASS];
    #pragma unroll
    for (uint32_t p = 0; p < N_PASS; ++p) {
        const uint32_t rr = lr + p * R_PASS;
        w_idx[p] = ((rr >> 2) ^ sw) * 4u + (rr & 3u);
    }

    const bool full_tile = (row0 + BM <= T) && (col0 + BN <= N);
    const size_t step_r = (size_t)R_PASS * K_chunks;
    const size_t x_off0 = (size_t)(row0 + lr) * K_chunks + lc;
    const size_t w_off0 = (size_t)(col0 + lr) * K_chunks + lc;

    auto store_stage = [&](uint32_t st, const Chunk128 gX[N_PASS], const Chunk128 gW[N_PASS]) {
        #pragma unroll
        for (uint32_t p = 0; p < N_PASS; ++p) {
            const uint32_t wr = w_idx[p];
            Xs[st][lkp + 0][wr] = gX[p].x; Xs[st][lkp + 1][wr] = gX[p].y;
            Xs[st][lkp + 2][wr] = gX[p].z; Xs[st][lkp + 3][wr] = gX[p].w;
            Ws[st][lkp + 0][wr] = gW[p].x; Ws[st][lkp + 1][wr] = gW[p].y;
            Ws[st][lkp + 2][wr] = gW[p].z; Ws[st][lkp + 3][wr] = gW[p].w;
        }
    };

    float acc[8][8] = {{0.0f}};
    auto mma8x8 = [&](const uint4& av0, const uint4& av1, const uint4& bv0, const uint4& bv1) {
        const uint32_t ap[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
        const uint32_t bp[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = dot2c_f16(ap[i], bp[j], acc[i][j]);
    };

    auto run_k_loop = [&](auto is_full_tag) {
        constexpr bool IS_FULL = decltype(is_full_tag)::value;
        Chunk128 gX[N_PASS], gW[N_PASS];
        #pragma unroll
        for (uint32_t p = 0; p < N_PASS; ++p) {
            if constexpr (IS_FULL) {
                gX[p] = X[x_off0 + p * step_r];
                gW[p] = W[w_off0 + p * step_r];
            } else {
                const uint32_t xr = row0 + lr + p * R_PASS;
                const uint32_t wr = col0 + lr + p * R_PASS;
                gX[p] = (xr < T) ? X[(size_t)xr * K_chunks + lc] : make_uint4(0, 0, 0, 0);
                gW[p] = (wr < N) ? W[(size_t)wr * K_chunks + lc] : make_uint4(0, 0, 0, 0);
            }
        }
        store_stage(0, gX, gW);
        __syncthreads();

        uint32_t stage = 0;
        for (uint32_t k = 0; k < K_chunks; k += BK_CH) {
            const uint32_t nk = k + BK_CH;
            if (nk < K_chunks) {
                #pragma unroll
                for (uint32_t p = 0; p < N_PASS; ++p) {
                    if constexpr (IS_FULL) {
                        gX[p] = X[x_off0 + p * step_r + nk];
                        gW[p] = W[w_off0 + p * step_r + nk];
                    } else {
                        const uint32_t xr = row0 + lr + p * R_PASS;
                        const uint32_t wr = col0 + lr + p * R_PASS;
                        gX[p] = (xr < T) ? X[(size_t)xr * K_chunks + lc + nk] : make_uint4(0, 0, 0, 0);
                        gW[p] = (wr < N) ? W[(size_t)wr * K_chunks + lc + nk] : make_uint4(0, 0, 0, 0);
                    }
                }
            }
            #pragma unroll 1
            for (uint32_t blk = 0; blk < BK_CH; ++blk) {
                const uint32_t kp0 = blk * 4u;
                const uint32_t* pX0 = &Xs[stage][kp0][swiz_blk_r4(blk, ty)];
                const uint32_t* pX1 = &Xs[stage][kp0][swiz_blk_r4(blk, ty + 16u)];
                const uint32_t* pW0 = &Ws[stage][kp0][swiz_blk_r4(blk, tx)];
                const uint32_t* pW1 = &Ws[stage][kp0][swiz_blk_r4(blk, tx + 16u)];
                uint4 a0c = *reinterpret_cast<const uint4*>(pX0);
                uint4 a1c = *reinterpret_cast<const uint4*>(pX1);
                uint4 b0c = *reinterpret_cast<const uint4*>(pW0);
                uint4 b1c = *reinterpret_cast<const uint4*>(pW1);
                __builtin_amdgcn_sched_barrier(0);
                uint4 a0n = *reinterpret_cast<const uint4*>(pX0 + BM);
                uint4 a1n = *reinterpret_cast<const uint4*>(pX1 + BM);
                uint4 b0n = *reinterpret_cast<const uint4*>(pW0 + BN);
                uint4 b1n = *reinterpret_cast<const uint4*>(pW1 + BN);
                mma8x8(a0c, a1c, b0c, b1c);
                __builtin_amdgcn_sched_barrier(0);
                a0c = *reinterpret_cast<const uint4*>(pX0 + 2 * BM);
                a1c = *reinterpret_cast<const uint4*>(pX1 + 2 * BM);
                b0c = *reinterpret_cast<const uint4*>(pW0 + 2 * BN);
                b1c = *reinterpret_cast<const uint4*>(pW1 + 2 * BN);
                mma8x8(a0n, a1n, b0n, b1n);
                __builtin_amdgcn_sched_barrier(0);
                a0n = *reinterpret_cast<const uint4*>(pX0 + 3 * BM);
                a1n = *reinterpret_cast<const uint4*>(pX1 + 3 * BM);
                b0n = *reinterpret_cast<const uint4*>(pW0 + 3 * BN);
                b1n = *reinterpret_cast<const uint4*>(pW1 + 3 * BN);
                mma8x8(a0c, a1c, b0c, b1c);
                __builtin_amdgcn_sched_barrier(0);
                mma8x8(a0n, a1n, b0n, b1n);
            }
            if (nk < K_chunks) {
                const uint32_t nst = stage ^ 1u;
                store_stage(nst, gX, gW);
                __syncthreads();
                stage = nst;
            }
        }
    };

    if (full_tile) run_k_loop(std::true_type{});
    else           run_k_loop(std::false_type{});

    const uint32_t r0 = row0 + ty * 4u, r1 = r0 + 64u;
    const uint32_t c0 = col0 + tx * 4u, c1 = c0 + 64u;
    const bool vec_ok = full_tile && ((ldy & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    if (vec_ok) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c0], acc[i][0], acc[i][1], acc[i][2], acc[i][3], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c1], acc[i][4], acc[i][5], acc[i][6], acc[i][7], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c0], acc[i+4][0], acc[i+4][1], acc[i+4][2], acc[i+4][3], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c1], acc[i+4][4], acc[i+4][5], acc[i+4][6], acc[i+4][7], beta);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (r0 + i < T) {
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    if (c0 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c0 + j], acc[i][j], beta);
                    if (c1 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c1 + j], acc[i][j + 4], beta);
                }
            }
            if (r1 + i < T) {
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    if (c0 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c0 + j], acc[i + 4][j], beta);
                    if (c1 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c1 + j], acc[i + 4][j + 4], beta);
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2: 128x64 Skinny-T Champion (BM=128 tokens x BN=64 weight rows, 128t, 8x8/thread)
//           Doubles grid parallelism for T=128..512 while reading W ONLY ONCE per 128 tokens!
// ============================================================================
template <typename OutT, uint32_t BK_CH, bool ADD_BETA>
__global__ void __launch_bounds__(128, (BK_CH == 4) ? 4 : 2)
k_fdot2_128x64_db(const Chunk128* __restrict__ X, const Chunk128* __restrict__ W,
                  OutT* __restrict__ Y, uint32_t T, uint32_t N, uint32_t K_chunks,
                  uint32_t ldy, float beta) {
    constexpr uint32_t BM = 128, BN = 64, BK_PAIR = BK_CH * 4u;
    constexpr uint32_t R_PASS = 128u / BK_CH;
    constexpr uint32_t NX_PASS = BM / R_PASS;
    constexpr uint32_t NW_PASS = BN / R_PASS;
    __shared__ alignas(128) uint32_t Xs[2][BK_PAIR][BM];
    __shared__ alignas(128) uint32_t Ws[2][BK_PAIR][BN];

    const uint32_t tiles_m = (T + BM - 1u) / BM;
    const uint32_t tiles_n = (N + BN - 1u) / BN;
    uint32_t tm, tn;
    map_super_tile(blockIdx.x, tiles_m, tiles_n, 4u, tm, tn);
    const uint32_t row0 = tm * BM, col0 = tn * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t tx = tid & 7u, ty = tid >> 3; // ty in 0..15, tx in 0..7
    const uint32_t lr = tid / BK_CH, lc = tid % BK_CH, lkp = lc << 2, sw = (lc & 3u) << 1;

    uint32_t wx[NX_PASS], ww[NW_PASS];
    #pragma unroll
    for (uint32_t p = 0; p < NX_PASS; ++p) { const uint32_t rr = lr + p * R_PASS; wx[p] = ((rr >> 2) ^ sw) * 4u + (rr & 3u); }
    #pragma unroll
    for (uint32_t p = 0; p < NW_PASS; ++p) { const uint32_t rr = lr + p * R_PASS; ww[p] = ((rr >> 2) ^ sw) * 4u + (rr & 3u); }

    const bool full_tile = (row0 + BM <= T) && (col0 + BN <= N);
    const size_t step_r = (size_t)R_PASS * K_chunks;
    const size_t x_off0 = (size_t)(row0 + lr) * K_chunks + lc;
    const size_t w_off0 = (size_t)(col0 + lr) * K_chunks + lc;

    auto store_stage = [&](uint32_t st, const Chunk128 gX[NX_PASS], const Chunk128 gW[NW_PASS]) {
        #pragma unroll
        for (uint32_t p = 0; p < NX_PASS; ++p) {
            const uint32_t wr = wx[p];
            Xs[st][lkp + 0][wr] = gX[p].x; Xs[st][lkp + 1][wr] = gX[p].y;
            Xs[st][lkp + 2][wr] = gX[p].z; Xs[st][lkp + 3][wr] = gX[p].w;
        }
        #pragma unroll
        for (uint32_t p = 0; p < NW_PASS; ++p) {
            const uint32_t wr = ww[p];
            Ws[st][lkp + 0][wr] = gW[p].x; Ws[st][lkp + 1][wr] = gW[p].y;
            Ws[st][lkp + 2][wr] = gW[p].z; Ws[st][lkp + 3][wr] = gW[p].w;
        }
    };

    float acc[8][8] = {{0.0f}};
    auto mma8x8 = [&](const uint4& av0, const uint4& av1, const uint4& bv0, const uint4& bv1) {
        const uint32_t ap[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
        const uint32_t bp[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = dot2c_f16(ap[i], bp[j], acc[i][j]);
    };

    auto run_k_loop = [&](auto is_full_tag) {
        constexpr bool IS_FULL = decltype(is_full_tag)::value;
        Chunk128 gX[NX_PASS], gW[NW_PASS];
        #pragma unroll
        for (uint32_t p = 0; p < NX_PASS; ++p) {
            if constexpr (IS_FULL) gX[p] = X[x_off0 + p * step_r];
            else { const uint32_t xr = row0 + lr + p * R_PASS; gX[p] = (xr < T) ? X[(size_t)xr * K_chunks + lc] : make_uint4(0,0,0,0); }
        }
        #pragma unroll
        for (uint32_t p = 0; p < NW_PASS; ++p) {
            if constexpr (IS_FULL) gW[p] = W[w_off0 + p * step_r];
            else { const uint32_t wr = col0 + lr + p * R_PASS; gW[p] = (wr < N) ? W[(size_t)wr * K_chunks + lc] : make_uint4(0,0,0,0); }
        }
        store_stage(0, gX, gW);
        __syncthreads();

        uint32_t stage = 0;
        for (uint32_t k = 0; k < K_chunks; k += BK_CH) {
            const uint32_t nk = k + BK_CH;
            if (nk < K_chunks) {
                #pragma unroll
                for (uint32_t p = 0; p < NX_PASS; ++p) {
                    if constexpr (IS_FULL) gX[p] = X[x_off0 + p * step_r + nk];
                    else { const uint32_t xr = row0 + lr + p * R_PASS; gX[p] = (xr < T) ? X[(size_t)xr * K_chunks + lc + nk] : make_uint4(0,0,0,0); }
                }
                #pragma unroll
                for (uint32_t p = 0; p < NW_PASS; ++p) {
                    if constexpr (IS_FULL) gW[p] = W[w_off0 + p * step_r + nk];
                    else { const uint32_t wr = col0 + lr + p * R_PASS; gW[p] = (wr < N) ? W[(size_t)wr * K_chunks + lc + nk] : make_uint4(0,0,0,0); }
                }
            }
            #pragma unroll 1
            for (uint32_t blk = 0; blk < BK_CH; ++blk) {
                const uint32_t kp0 = blk * 4u;
                const uint32_t* pX0 = &Xs[stage][kp0][swiz_blk_r4(blk, ty)];
                const uint32_t* pX1 = &Xs[stage][kp0][swiz_blk_r4(blk, ty + 16u)];
                const uint32_t* pW0 = &Ws[stage][kp0][swiz_blk_r4(blk, tx)];
                const uint32_t* pW1 = &Ws[stage][kp0][swiz_blk_r4(blk, tx + 8u)];
                uint4 a0c = *reinterpret_cast<const uint4*>(pX0);
                uint4 a1c = *reinterpret_cast<const uint4*>(pX1);
                uint4 b0c = *reinterpret_cast<const uint4*>(pW0);
                uint4 b1c = *reinterpret_cast<const uint4*>(pW1);
                __builtin_amdgcn_sched_barrier(0);
                uint4 a0n = *reinterpret_cast<const uint4*>(pX0 + BM);
                uint4 a1n = *reinterpret_cast<const uint4*>(pX1 + BM);
                uint4 b0n = *reinterpret_cast<const uint4*>(pW0 + BN);
                uint4 b1n = *reinterpret_cast<const uint4*>(pW1 + BN);
                mma8x8(a0c, a1c, b0c, b1c);
                __builtin_amdgcn_sched_barrier(0);
                a0c = *reinterpret_cast<const uint4*>(pX0 + 2 * BM);
                a1c = *reinterpret_cast<const uint4*>(pX1 + 2 * BM);
                b0c = *reinterpret_cast<const uint4*>(pW0 + 2 * BN);
                b1c = *reinterpret_cast<const uint4*>(pW1 + 2 * BN);
                mma8x8(a0n, a1n, b0n, b1n);
                __builtin_amdgcn_sched_barrier(0);
                a0n = *reinterpret_cast<const uint4*>(pX0 + 3 * BM);
                a1n = *reinterpret_cast<const uint4*>(pX1 + 3 * BM);
                b0n = *reinterpret_cast<const uint4*>(pW0 + 3 * BN);
                b1n = *reinterpret_cast<const uint4*>(pW1 + 3 * BN);
                mma8x8(a0c, a1c, b0c, b1c);
                __builtin_amdgcn_sched_barrier(0);
                mma8x8(a0n, a1n, b0n, b1n);
            }
            if (nk < K_chunks) {
                const uint32_t nst = stage ^ 1u;
                store_stage(nst, gX, gW);
                __syncthreads();
                stage = nst;
            }
        }
    };

    if (full_tile) run_k_loop(std::true_type{});
    else           run_k_loop(std::false_type{});

    const uint32_t r0 = row0 + ty * 4u, r1 = r0 + 64u;
    const uint32_t c0 = col0 + tx * 4u, c1 = c0 + 32u;
    const bool vec_ok = full_tile && ((ldy & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    if (vec_ok) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c0], acc[i][0], acc[i][1], acc[i][2], acc[i][3], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c1], acc[i][4], acc[i][5], acc[i][6], acc[i][7], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c0], acc[i+4][0], acc[i+4][1], acc[i+4][2], acc[i+4][3], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c1], acc[i+4][4], acc[i+4][5], acc[i+4][6], acc[i+4][7], beta);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (r0 + i < T) {
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    if (c0 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c0 + j], acc[i][j], beta);
                    if (c1 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c1 + j], acc[i][j + 4], beta);
                }
            }
            if (r1 + i < T) {
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    if (c0 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c0 + j], acc[i + 4][j], beta);
                    if (c1 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c1 + j], acc[i + 4][j + 4], beta);
                }
            }
        }
    }
}

// Kernel 2b: Single-buffered 128x64 BK=64 (24 KiB LDS -> 2 WGs/CU = 120 slots on RX 6800).
// Eliminates the 2nd tail wave when 60 < grid <= 120 (e.g. 2045x256 projections = 64 WGs:
// 1.13x-1.23x faster than double-buffered 48 KiB k_fdot2_128x64_db, bit_diffs == 0).
template <typename OutT, uint32_t BK_CH, bool ADD_BETA>
__global__ void __launch_bounds__(128, 2)
k_fdot2_128x64_sb(const Chunk128* __restrict__ X, const Chunk128* __restrict__ W,
                  OutT* __restrict__ Y, uint32_t T, uint32_t N, uint32_t K_chunks,
                  uint32_t ldy, float beta) {
    constexpr uint32_t BM = 128, BN = 64, BK_PAIR = BK_CH * 4u;
    constexpr uint32_t R_PASS = 128u / BK_CH;
    constexpr uint32_t NX_PASS = BM / R_PASS;
    constexpr uint32_t NW_PASS = BN / R_PASS;
    __shared__ alignas(128) uint32_t Xs[BK_PAIR][BM];
    __shared__ alignas(128) uint32_t Ws[BK_PAIR][BN];

    const uint32_t tiles_m = (T + BM - 1u) / BM;
    const uint32_t tiles_n = (N + BN - 1u) / BN;
    uint32_t tm, tn;
    map_super_tile(blockIdx.x, tiles_m, tiles_n, 4u, tm, tn);
    const uint32_t row0 = tm * BM, col0 = tn * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t tx = tid & 7u, ty = tid >> 3;
    const uint32_t lr = tid / BK_CH, lc = tid % BK_CH, lkp = lc << 2, sw = (lc & 3u) << 1;

    uint32_t wx[NX_PASS], ww[NW_PASS];
    #pragma unroll
    for (uint32_t p = 0; p < NX_PASS; ++p) { const uint32_t rr = lr + p * R_PASS; wx[p] = ((rr >> 2) ^ sw) * 4u + (rr & 3u); }
    #pragma unroll
    for (uint32_t p = 0; p < NW_PASS; ++p) { const uint32_t rr = lr + p * R_PASS; ww[p] = ((rr >> 2) ^ sw) * 4u + (rr & 3u); }

    const bool full_tile = (row0 + BM <= T) && (col0 + BN <= N);
    const size_t step_r = (size_t)R_PASS * K_chunks;
    const size_t x_off0 = (size_t)(row0 + lr) * K_chunks + lc;
    const size_t w_off0 = (size_t)(col0 + lr) * K_chunks + lc;

    auto store_stage = [&](const Chunk128 gX[NX_PASS], const Chunk128 gW[NW_PASS]) {
        #pragma unroll
        for (uint32_t p = 0; p < NX_PASS; ++p) {
            const uint32_t wr = wx[p];
            Xs[lkp + 0][wr] = gX[p].x; Xs[lkp + 1][wr] = gX[p].y;
            Xs[lkp + 2][wr] = gX[p].z; Xs[lkp + 3][wr] = gX[p].w;
        }
        #pragma unroll
        for (uint32_t p = 0; p < NW_PASS; ++p) {
            const uint32_t wr = ww[p];
            Ws[lkp + 0][wr] = gW[p].x; Ws[lkp + 1][wr] = gW[p].y;
            Ws[lkp + 2][wr] = gW[p].z; Ws[lkp + 3][wr] = gW[p].w;
        }
    };

    float acc[8][8] = {{0.0f}};
    auto mma8x8 = [&](const uint4& av0, const uint4& av1, const uint4& bv0, const uint4& bv1) {
        const uint32_t ap[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
        const uint32_t bp[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = dot2c_f16(ap[i], bp[j], acc[i][j]);
    };

    auto run_k_loop = [&](auto is_full_tag) {
        constexpr bool IS_FULL = decltype(is_full_tag)::value;
        Chunk128 gX[NX_PASS], gW[NW_PASS];
        #pragma unroll
        for (uint32_t p = 0; p < NX_PASS; ++p) {
            if constexpr (IS_FULL) gX[p] = X[x_off0 + p * step_r];
            else { const uint32_t xr = row0 + lr + p * R_PASS; gX[p] = (xr < T) ? X[(size_t)xr * K_chunks + lc] : make_uint4(0,0,0,0); }
        }
        #pragma unroll
        for (uint32_t p = 0; p < NW_PASS; ++p) {
            if constexpr (IS_FULL) gW[p] = W[w_off0 + p * step_r];
            else { const uint32_t wr = col0 + lr + p * R_PASS; gW[p] = (wr < N) ? W[(size_t)wr * K_chunks + lc] : make_uint4(0,0,0,0); }
        }
        store_stage(gX, gW);
        __syncthreads();

        for (uint32_t k = 0; k < K_chunks; k += BK_CH) {
            const uint32_t nk = k + BK_CH;
            if (nk < K_chunks) {
                #pragma unroll
                for (uint32_t p = 0; p < NX_PASS; ++p) {
                    if constexpr (IS_FULL) gX[p] = X[x_off0 + p * step_r + nk];
                    else { const uint32_t xr = row0 + lr + p * R_PASS; gX[p] = (xr < T) ? X[(size_t)xr * K_chunks + lc + nk] : make_uint4(0,0,0,0); }
                }
                #pragma unroll
                for (uint32_t p = 0; p < NW_PASS; ++p) {
                    if constexpr (IS_FULL) gW[p] = W[w_off0 + p * step_r + nk];
                    else { const uint32_t wr = col0 + lr + p * R_PASS; gW[p] = (wr < N) ? W[(size_t)wr * K_chunks + lc + nk] : make_uint4(0,0,0,0); }
                }
            }
            #pragma unroll 1
            for (uint32_t blk = 0; blk < BK_CH; ++blk) {
                const uint32_t kp0 = blk * 4u;
                const uint32_t* pX0 = &Xs[kp0][swiz_blk_r4(blk, ty)];
                const uint32_t* pX1 = &Xs[kp0][swiz_blk_r4(blk, ty + 16u)];
                const uint32_t* pW0 = &Ws[kp0][swiz_blk_r4(blk, tx)];
                const uint32_t* pW1 = &Ws[kp0][swiz_blk_r4(blk, tx + 8u)];
                uint4 a0c = *reinterpret_cast<const uint4*>(pX0);
                uint4 a1c = *reinterpret_cast<const uint4*>(pX1);
                uint4 b0c = *reinterpret_cast<const uint4*>(pW0);
                uint4 b1c = *reinterpret_cast<const uint4*>(pW1);
                __builtin_amdgcn_sched_barrier(0);
                uint4 a0n = *reinterpret_cast<const uint4*>(pX0 + BM);
                uint4 a1n = *reinterpret_cast<const uint4*>(pX1 + BM);
                uint4 b0n = *reinterpret_cast<const uint4*>(pW0 + BN);
                uint4 b1n = *reinterpret_cast<const uint4*>(pW1 + BN);
                mma8x8(a0c, a1c, b0c, b1c);
                __builtin_amdgcn_sched_barrier(0);
                a0c = *reinterpret_cast<const uint4*>(pX0 + 2 * BM);
                a1c = *reinterpret_cast<const uint4*>(pX1 + 2 * BM);
                b0c = *reinterpret_cast<const uint4*>(pW0 + 2 * BN);
                b1c = *reinterpret_cast<const uint4*>(pW1 + 2 * BN);
                mma8x8(a0n, a1n, b0n, b1n);
                __builtin_amdgcn_sched_barrier(0);
                a0n = *reinterpret_cast<const uint4*>(pX0 + 3 * BM);
                a1n = *reinterpret_cast<const uint4*>(pX1 + 3 * BM);
                b0n = *reinterpret_cast<const uint4*>(pW0 + 3 * BN);
                b1n = *reinterpret_cast<const uint4*>(pW1 + 3 * BN);
                mma8x8(a0c, a1c, b0c, b1c);
                __builtin_amdgcn_sched_barrier(0);
                mma8x8(a0n, a1n, b0n, b1n);
            }
            if (nk < K_chunks) {
                __syncthreads();
                store_stage(gX, gW);
                __syncthreads();
            }
        }
    };

    if (full_tile) run_k_loop(std::true_type{});
    else           run_k_loop(std::false_type{});

    const uint32_t r0 = row0 + ty * 4u, r1 = r0 + 64u;
    const uint32_t c0 = col0 + tx * 4u, c1 = c0 + 32u;
    const bool vec_ok = full_tile && ((ldy & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    if (vec_ok) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c0], acc[i][0], acc[i][1], acc[i][2], acc[i][3], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c1], acc[i][4], acc[i][5], acc[i][6], acc[i][7], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c0], acc[i+4][0], acc[i+4][1], acc[i+4][2], acc[i+4][3], beta);
            store_vec4<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c1], acc[i+4][4], acc[i+4][5], acc[i+4][6], acc[i+4][7], beta);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (r0 + i < T) {
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    if (c0 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c0 + j], acc[i][j], beta);
                    if (c1 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r0 + i) * ldy + c1 + j], acc[i][j + 4], beta);
                }
            }
            if (r1 + i < T) {
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    if (c0 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c0 + j], acc[i + 4][j], beta);
                    if (c1 + j < N) store_elem<OutT, ADD_BETA>(&Y[(size_t)(r1 + i) * ldy + c1 + j], acc[i + 4][j + 4], beta);
                }
            }
        }
    }
}

inline bool device_is_discrete_rdna2() noexcept {
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {}; // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) {
        (void) hipGetLastError();
        return false;
    }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const bool yes = (prop.integrated == 0) &&
                     (std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0 ||
                      std::strncmp(prop.gcnArchName, "gfx1031", 7) == 0 ||
                      std::strncmp(prop.gcnArchName, "gfx1032", 7) == 0);
    cached[dev].store(yes ? 2 : 1, std::memory_order_relaxed);
    return yes;
}

inline bool enabled() noexcept {
    static const int env_mode = []() -> int {
        const char* v = std::getenv("STRATA_GEMM_RDNA2_FDOT2");
        if (!v || !*v) return -1; // auto
        return (v[0] != '0') ? 1 : 0;
    }();
    if (env_mode == 0) return false;
    if (env_mode == 1) return device_is_discrete_rdna2();
    return device_is_discrete_rdna2();
}

// Launch FP16 x FP16 -> OutT (float or uint16_t FP16) GEMM on discrete RDNA2.
// Returns true if launched, false if shape/alignment/arch should fall back to rocBLAS.
__device__ __forceinline__ float fdot2_wsum32(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
#define STRATA_FDOT2_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_FDOT2_DPP(v, 0x161);
    v += STRATA_FDOT2_DPP(v, 0x162);
    v += STRATA_FDOT2_DPP(v, 0x164);
    v += STRATA_FDOT2_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_FDOT2_DPP
#endif
    return v;
}

// Skinny-N (1 <= N < 128) bit-exact FP16->FP32 v_dot2c_f32_f16 GEMM for discrete RDNA2.
// Avoids rocBLAS HHS launching 4 WGs on 60 CUs (10.1x on 4x8192 hc_inject, 10.5x on 1x2048 shexp_g,
// 1.9x on 32x2048 ssm_a/b; v=39..70, 0 spills, 0 LDS).
template <typename OutT, int MT, int BN, int NW, bool ADD_BETA>
__global__ void __launch_bounds__(32 * NW, 4)
k_fdot2_skinny_n(const Chunk128* __restrict__ X, const Chunk128* __restrict__ W,
                 OutT* __restrict__ Y, uint32_t T, uint32_t N, uint32_t K_ch,
                 uint32_t ldy, float beta) {
    const uint32_t lane = threadIdx.x;
    const uint32_t warp = threadIdx.y;
    const uint32_t t0   = (blockIdx.x * NW + warp) * MT;
    const uint32_t n0   = blockIdx.y * BN;
    if (t0 >= T || n0 >= N) return;

    float acc[MT][BN];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < BN; ++j) acc[m][j] = 0.0f;

    const Chunk128* xp[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const uint32_t tm = (t0 + m < T) ? (t0 + m) : t0;
        xp[m] = X + static_cast<size_t>(tm) * K_ch;
    }
    const Chunk128* wp[BN];
    const uint32_t n_valid = (N - n0 < static_cast<uint32_t>(BN)) ? (N - n0) : static_cast<uint32_t>(BN);
#pragma unroll
    for (int j = 0; j < BN; ++j) {
        const uint32_t nj = (n0 + j < N) ? (n0 + j) : n0;
        wp[j] = W + static_cast<size_t>(nj) * K_ch;
    }

#pragma unroll 1
    for (uint32_t k = lane; k < K_ch; k += 32) {
        Chunk128 xv[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) xv[m] = xp[m][k];
#pragma unroll
        for (int j = 0; j < BN; ++j) {
            if (j < static_cast<int>(n_valid)) {
                const Chunk128 wv = wp[j][k];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    acc[m][j] = dot2c_f16(xv[m].x, wv.x, acc[m][j]);
                    acc[m][j] = dot2c_f16(xv[m].y, wv.y, acc[m][j]);
                    acc[m][j] = dot2c_f16(xv[m].z, wv.z, acc[m][j]);
                    acc[m][j] = dot2c_f16(xv[m].w, wv.w, acc[m][j]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (t0 + m >= T) break;
#pragma unroll
        for (int j = 0; j < BN; ++j) {
            if (j >= static_cast<int>(n_valid)) break;
            const float sum = fdot2_wsum32(acc[m][j]);
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(t0 + m) * ldy + (n0 + j);
                store_elem<OutT, ADD_BETA>(&Y[idx], sum, beta);
            }
        }
    }
}

template <typename OutT>
inline bool launch(const uint16_t* X, const uint16_t* W, OutT* Y,
                   int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, hipStream_t stream, bool force = false) noexcept {
    if (!force && !enabled()) return false;
    if (T <= 0 || N <= 0 || K < 32 || (K & 7) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
    if (ldy <= 0) ldy = N;
    if (T > 0x7FFFFFFFll || N > 0x7FFFFFFFll || K > 0x7FFFFFFFll || ldy > 0x7FFFFFFFll) return false;

    if (N < 128) {
        if (T < 16) return false;
        const uint32_t uT = static_cast<uint32_t>(T);
        const uint32_t uN = static_cast<uint32_t>(N);
        const uint32_t uK_ch = static_cast<uint32_t>(K >> 3);
        const uint32_t uLdy = static_cast<uint32_t>(ldy);
        const auto* x4 = reinterpret_cast<const Chunk128*>(X);
        const auto* w4 = reinterpret_cast<const Chunk128*>(W);
        const bool add_beta = (beta != 0.0f);
        if (uN == 1u) {
            dim3 g((uT + 3u) / 4u, 1u);
            if (add_beta) hipLaunchKernelGGL((k_fdot2_skinny_n<OutT, 1, 1, 4, true>),  g, dim3(32, 4), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            else          hipLaunchKernelGGL((k_fdot2_skinny_n<OutT, 1, 1, 4, false>), g, dim3(32, 4), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
        } else if (uN <= 4u) {
            dim3 g((uT + 7u) / 8u, 1u);
            if (add_beta) hipLaunchKernelGGL((k_fdot2_skinny_n<OutT, 2, 4, 4, true>),  g, dim3(32, 4), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            else          hipLaunchKernelGGL((k_fdot2_skinny_n<OutT, 2, 4, 4, false>), g, dim3(32, 4), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
        } else {
            dim3 g((uT + 15u) / 16u, (uN + 7u) / 8u);
            if (add_beta) hipLaunchKernelGGL((k_fdot2_skinny_n<OutT, 4, 8, 4, true>),  g, dim3(32, 4), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            else          hipLaunchKernelGGL((k_fdot2_skinny_n<OutT, 4, 8, 4, false>), g, dim3(32, 4), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
        }
        return true;
    }
    if (T < 96 || (K & 31) != 0) return false;

    const uint32_t uT = static_cast<uint32_t>(T);
    const uint32_t uN = static_cast<uint32_t>(N);
    const uint32_t uK_ch = static_cast<uint32_t>(K >> 3);
    const uint32_t uLdy = static_cast<uint32_t>(ldy);
    const auto* x4 = reinterpret_cast<const Chunk128*>(X);
    const auto* w4 = reinterpret_cast<const Chunk128*>(W);

    const uint32_t b128 = ((uT + 127u) / 128u) * ((uN + 127u) / 128u);
    const bool use_bk64 = ((uK_ch & 7u) == 0u);
    const bool use_skinny = (b128 < 60u);
    const bool add_beta = (beta != 0.0f);

    if (use_skinny) {
        const uint32_t grid = ((uT + 127u) / 128u) * ((uN + 63u) / 64u);
        const bool sk_bk64 = use_bk64 && (uT >= 192u);
        if (sk_bk64) {
            if (grid > 60u) {
                if (add_beta) hipLaunchKernelGGL((k_fdot2_128x64_sb<OutT, 8, true>),  dim3(grid), dim3(128), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
                else          hipLaunchKernelGGL((k_fdot2_128x64_sb<OutT, 8, false>), dim3(grid), dim3(128), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            } else {
                if (add_beta) hipLaunchKernelGGL((k_fdot2_128x64_db<OutT, 8, true>),  dim3(grid), dim3(128), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
                else          hipLaunchKernelGGL((k_fdot2_128x64_db<OutT, 8, false>), dim3(grid), dim3(128), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            }
        } else {
            if (add_beta) hipLaunchKernelGGL((k_fdot2_128x64_db<OutT, 4, true>),  dim3(grid), dim3(128), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            else          hipLaunchKernelGGL((k_fdot2_128x64_db<OutT, 4, false>), dim3(grid), dim3(128), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
        }
    } else {
        if (use_bk64) {
            if (add_beta) hipLaunchKernelGGL((k_fdot2_128x128_db<OutT, 8, true>),  dim3(b128), dim3(256), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            else          hipLaunchKernelGGL((k_fdot2_128x128_db<OutT, 8, false>), dim3(b128), dim3(256), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
        } else {
            if (add_beta) hipLaunchKernelGGL((k_fdot2_128x128_db<OutT, 4, true>),  dim3(b128), dim3(256), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
            else          hipLaunchKernelGGL((k_fdot2_128x128_db<OutT, 4, false>), dim3(b128), dim3(256), 0, stream, x4, w4, Y, uT, uN, uK_ch, uLdy, beta);
        }
    }
    return true;
}

}  // namespace strata::kernels::rdna2_fdot2

#endif  // __HIPCC__
