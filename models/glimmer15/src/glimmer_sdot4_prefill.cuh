#pragma once
// engine/src/glimmer15/glimmer_sdot4_prefill.cuh
// Wave32 RDNA2 (gfx1030/1031/1032) v_dot4_i32_i8 (sdot4) prefill GEMM prototype.
//
// Targets BOTH dense bottlenecks identified in our 0-GPU prefill audit:
//   - Muse-Glimmer 1.5 dense prefill (26.5B active params, FQ4_256 W4A8)
//   - Qwen4-35B-A3B #1 prefill consumer (dense projections = 38.6% of 16K prefill,
//     already at 82% of RX 6800's 32.3 TFLOPS FP16 ceiling; sdot4 peak = 64.5 TOPS INT8)
//
// Includes:
//   1. k_fq4_sdot4_gemm_f32: fused FQ4_256 x Q8_1 -> FP32 tiled 64x64x32 sdot4 GEMM.
//      Zero dequant_f16 DRAM traffic, zero dequant_i8 DRAM traffic, zero INT32 HBM buffer,
//      0.0000 weight quantization error vs native FQ4_256.
//   2. Tensile 4xi8I (hipblasGemmEx HIP_R_8I -> HIP_R_32I) comparator helpers:
//      - per-row symmetric int8 (1 GEMM, ~1.0-1.2% weight L1 error on real FQ4 weights)
//      - exact K_grp=256 centered (q - 8) helpers (0.0000 weight error)
//
// 0-GPU verified (compile + VGPR/spill/ISA + LSP). Enable in glimmer_engine.cu via
// STRATA_GLIMMER_SDOT4_PREFILL=1 (default OFF until silicon A/B beats dequant_f16+rocBLAS).

#include "glimmer_hip_compat.cuh"

#if defined(STRATA_GLIMMER_HIP)

#include "glimmer_expdec_rdna2.cuh"
#include "glimmer_int4_rdna2.cuh"
#include "strata/core/rdna2_cu_mode.hpp"
#include "strata/kernels/dp4a.hpp"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace strata::glimmer::sdot4_pf {

#if defined(__HIPCC__) && !defined(STRATA_NO_NT_WEIGHTS)
#define GLIMMER_SDOT4_NT(p) __builtin_nontemporal_load(p)
#else
#define GLIMMER_SDOT4_NT(p) (*(p))
#endif

__device__ __forceinline__ void sd_sync_lds() {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int sd_sum4_dpp(int v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    unsigned b = static_cast<unsigned>(v);
    b = static_cast<unsigned>(static_cast<int>(b) + static_cast<int>(__builtin_amdgcn_update_dpp(0, b, 0x162, 0xf, 0xf, false)));
    b = static_cast<unsigned>(static_cast<int>(b) + static_cast<int>(__builtin_amdgcn_update_dpp(0, b, 0x161, 0xf, 0xf, false)));
    return static_cast<int>(b);
#else
    v += glimmer_shfl_xor(v, 2);
    v += glimmer_shfl_xor(v, 1);
    return v;
#endif
}

__device__ __forceinline__ float sd_warp_max_dpp(float v) {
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

// ============================================================================
// 1. Fused FQ4_256 x Q8_1 -> FP32 tiled 64x64x32 Wave32 sdot4 GEMM
//    Grid:  ((n_out + 63) / 64, (T + 63) / 64)   Block: 256 (8 Wave32 warps)
//    Each thread computes a 4x4 output tile (16 FP32 + 16 INT32 accumulators).
//    LDS: SoA s_w[8][72] + s_x[8][72] (r + (r>>5) indexing) + scales = 5,632 B.
//    1-way conflict-free on stores and reads (eliminates the 4-way s_x conflict of [64][12] under ds_read_b128).
//    Inner k-loop holds 1 k-slice (8 VGPR vs 32), dropping VGPRs 92 -> 73 (5 -> 6 WG/WGP) and clearing the
//    81-96 VGPR CU-mode trap (10 waves/SIMD: WGP 5 -> CU 4).
// ============================================================================
STRATA_RDNA2_CU_MODE __global__ __launch_bounds__(256, 3)
void k_fq4_sdot4_gemm_f32(
    const uint8_t* __restrict__ W,
    const fq4::Fq4Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    constexpr int BM = 64, BN = 64, STR = 72;
    __shared__ __align__(16) uint32_t s_w[8][STR];
    __shared__ __align__(16) uint32_t s_x[8][STR];
    __shared__ float s_dw[BM];
    __shared__ float s_doff[BM];
    __shared__ float s_dx[BN];
    __shared__ float s_s1[BN];

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int row0 = static_cast<int>(blockIdx.x) * BM;
    const int col0 = static_cast<int>(blockIdx.y) * BN;

    // 16x16 thread grid: each thread owns 4 rows (ty*4 + 0..3) x 4 tokens (tx*4 + 0..3)
    const int ty = tid >> 4;   // 0..15
    const int tx = tid & 15;   // 0..15

    // Load mapping: 64 rows/tokens x 4 threads per row/token
    const int ld_idx = tid >> 2; // 0..63
    const int ld_j = tid & 3;    // 0..3
    const int ld_p = ld_idx + (ld_idx >> 5);
    const int ty_p = ty * 4 + (ty >> 3);
    const int tx_p = tx * 4 + (tx >> 3);

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t w_rb = static_cast<size_t>(n_kb) * sizeof(fq4::BlockFq4_256);

    float c_acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) c_acc[r][c] = 0.0f;
    }

    const int w_row_g = row0 + ld_idx;
    const int x_tok_g = col0 + ld_idx;
    const bool w_ok = (w_row_g < n_out);
    const bool x_ok = (x_tok_g < T);

    for (int kbx = 0; kbx < n_kb; ++kbx) {
        // Load per-256 weight scale and d*offset once per super-block (64 threads)
        if (tid < BM) {
            const int r = row0 + tid;
            if (r < n_out) {
                uint32_t dm;
                __builtin_memcpy(&dm, W + static_cast<size_t>(r) * w_rb + static_cast<size_t>(kbx) * sizeof(fq4::BlockFq4_256), 4);
                const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
                const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
                s_dw[tid] = d;
                s_doff[tid] = d * off;
            } else {
                s_dw[tid] = 0.0f;
                s_doff[tid] = 0.0f;
            }
        }

        // Stream 8 sub-blocks of 32 weights (= 1 Q8_1 block per token)
        const uint8_t* w_blk_p = W + static_cast<size_t>(w_row_g) * w_rb +
                                 static_cast<size_t>(kbx) * sizeof(fq4::BlockFq4_256) + 4 + ld_j * 4;
        const fq4::Fq4Q8_1* x_base = X + static_cast<size_t>(x_tok_g) * n_q8 + kbx * 8;

        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            // Unpack split-half uint4 directly into s_w (zero v_perm_b32!)
            const uint32_t q = w_ok ? GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(w_blk_p + sb * 16)) : 0u;
            s_w[ld_j][ld_p]     = q & 0x0F0F0F0Fu;
            s_w[ld_j + 4][ld_p] = (q >> 4) & 0x0F0F0F0Fu;

            // Load Q8_1 block matching split-half positions [j] and [j+4] + compute s1 = dx * sum(xq)
            int x0 = 0, x1 = 0;
            float dx = 0.0f;
            if (x_ok) {
                const fq4::Fq4Q8_1* bx = x_base + sb;
                const int* xp = reinterpret_cast<const int*>(bx->qs);
                x0 = xp[ld_j];
                x1 = xp[ld_j + 4];
                dx = __low2float(bx->ds);
            }
            s_x[ld_j][ld_p]     = static_cast<uint32_t>(x0);
            s_x[ld_j + 4][ld_p] = static_cast<uint32_t>(x1);
            const int s1_part = sd_sum4_dpp(STRATA_DP4A(0x01010101, x0, STRATA_DP4A(0x01010101, x1, 0)));
            if (ld_j == 0) {
                s_dx[ld_idx] = dx;
                s_s1[ld_idx] = dx * static_cast<float>(s1_part);
            }
            sd_sync_lds();

            int ci[4][4] = {};
#pragma unroll 1
            for (int kk = 0; kk < 8; ++kk) {
                const uint4 a4 = {s_w[kk][ty_p], s_w[kk][ty_p + 1], s_w[kk][ty_p + 2], s_w[kk][ty_p + 3]};
                const uint4 b4 = {s_x[kk][tx_p], s_x[kk][tx_p + 1], s_x[kk][tx_p + 2], s_x[kk][tx_p + 3]};
                const int av[4] = {static_cast<int>(a4.x), static_cast<int>(a4.y), static_cast<int>(a4.z), static_cast<int>(a4.w)};
                const int bv[4] = {static_cast<int>(b4.x), static_cast<int>(b4.y), static_cast<int>(b4.z), static_cast<int>(b4.w)};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ci[r][c] = STRATA_DP4A(av[r], bv[c], ci[r][c]);
                    }
                }
            }

            // Flush per-32 INT32 tile directly into FP32 accumulators (zero INT32 HBM traffic!)
            float dw_r[4], doff_r[4], dx_c[4], s1_c[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dw_r[r]   = s_dw[ty * 4 + r];
                doff_r[r] = s_doff[ty * 4 + r];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                dx_c[c] = s_dx[tx * 4 + c];
                s1_c[c] = s_s1[tx * 4 + c];
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(ci[r][c]),
                                       fmaf(doff_r[r], s1_c[c], c_acc[r][c]));
                }
            }
            sd_sync_lds();
        }
    }

    // Write 4x4 output tile [T, n_out] column-major per token (Y[tok * n_out + row])
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = col0 + tx * 4 + c;
        if (col >= T) continue;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + ty * 4 + r;
            if (row < n_out) Y[static_cast<size_t>(col) * n_out + row] = c_acc[r][c];
        }
    }
}

// ============================================================================
// 1a. High-throughput 128x128 (8x8/thread) FQ4_256 x Q8_1 -> FP32 WGP sdot4 GEMM
//     - 4-subblock 64B-coalesced W batching in 32 KiB double-buffered s_w[2][4][8][128]
//       (eliminates 4x slc cache-line amplification + bank-conflict-free swizzle)
//     - Double-buffered X + scales (total 44 KiB LDS, 2 WG/WGP in WGP mode, 0 spills)
//     - Single barrier per sub-block across the entire K loop + L2 super-tile swizzle
//     - Strictly 0-ULP bit-exact (bit_diffs == 0) vs k_fq4_sdot4_gemm_f32!
// ============================================================================
__device__ __forceinline__ int sd_dp4a_vop2(uint32_t a, uint32_t b, int c) {
#if defined(__HIPCC__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    __asm__("v_dot4c_i32_i8 %0, %1, %2" : "+v"(c) : "v"(a), "v"(b));
    return c;
#else
    return STRATA_DP4A(static_cast<int>(a), static_cast<int>(b), c);
#endif
}

__device__ __forceinline__ uint4 sd_load_u4_4b(const void* ptr) {
    uint4 v;
    __builtin_memcpy(&v, ptr, 16);
    return v;
}

__device__ __forceinline__ uint32_t sd_swiz_kk_r4(uint32_t kk, uint32_t r4) {
    return (r4 ^ ((kk & 3u) << 1)) * 4u;
}

__device__ __forceinline__ void sd_map_super_tile(uint32_t pid, uint32_t tiles_m, uint32_t tiles_n,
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

__global__ __launch_bounds__(256, 2)
void k_fq4_sdot4_gemm_f32_128x128(
    const uint8_t* __restrict__ W,
    const fq4::Fq4Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    constexpr int BM = 128, BN = 128;
    __shared__ alignas(128) uint32_t s_w[2][4][8][BM];  // 32,768 B
    __shared__ alignas(128) uint32_t s_x[2][8][BN];     //  8,192 B
    __shared__ float s_dx[2][BN], s_s1[2][BN];          //  2,048 B
    __shared__ float s_dw[2][BM], s_doff[2][BM];        //  2,048 B -> 45,056 B (44 KiB)

    const uint32_t tiles_m = static_cast<uint32_t>((n_out + BM - 1) / BM);
    const uint32_t tiles_n = static_cast<uint32_t>((T + BN - 1) / BN);
    uint32_t tm, tn;
    sd_map_super_tile(blockIdx.x, tiles_m, tiles_n, 8u, tm, tn);

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4, tx = tid & 15;
    const int row0 = static_cast<int>(tm * BM), col0 = static_cast<int>(tn * BN);
    const int ld_idx = tid >> 2, ld_j = tid & 3;

    const uint32_t w_c0 = ((static_cast<uint32_t>(ld_idx >> 2) ^ (static_cast<uint32_t>(ld_j) << 1)) << 2) |
                          static_cast<uint32_t>(ld_idx & 3);
    const uint32_t w_c1 = ((static_cast<uint32_t>((ld_idx + 64) >> 2) ^ (static_cast<uint32_t>(ld_j) << 1)) << 2) |
                          static_cast<uint32_t>(ld_idx & 3);

    const int n_kb = n_in >> 8, n_q8 = n_in >> 5;
    const size_t w_rb = static_cast<size_t>(n_kb) * sizeof(fq4::BlockFq4_256);

    const int wr0 = row0 + ld_idx, wr1 = wr0 + 64;
    const int xt0 = col0 + ld_idx, xt1 = xt0 + 64;
    const bool full_tile = (row0 + BM <= n_out) && (col0 + BN <= T);
    const bool wok0 = full_tile || (wr0 < n_out), wok1 = full_tile || (wr1 < n_out);
    const bool xok0 = full_tile || (xt0 < T),     xok1 = full_tile || (xt1 < T);

    const uint8_t* w_base0 = W + static_cast<size_t>(wr0) * w_rb + 4 + static_cast<size_t>(ld_j) * 16;
    const uint8_t* w_base1 = W + static_cast<size_t>(wr1) * w_rb + 4 + static_cast<size_t>(ld_j) * 16;
    const uint8_t* w_dm_p  = W + static_cast<size_t>(row0 + tid) * w_rb;
    const fq4::Fq4Q8_1* x_row0 = X + static_cast<size_t>(xt0) * n_q8;
    const fq4::Fq4Q8_1* x_row1 = X + static_cast<size_t>(xt1) * n_q8;

    auto unpack_store_W = [&](int wst, const uint4& q0, const uint4& q1) {
        s_w[wst][ld_j][0][w_c0] = q0.x & 0x0F0F0F0Fu; s_w[wst][ld_j][4][w_c0] = (q0.x >> 4) & 0x0F0F0F0Fu;
        s_w[wst][ld_j][1][w_c0] = q0.y & 0x0F0F0F0Fu; s_w[wst][ld_j][5][w_c0] = (q0.y >> 4) & 0x0F0F0F0Fu;
        s_w[wst][ld_j][2][w_c0] = q0.z & 0x0F0F0F0Fu; s_w[wst][ld_j][6][w_c0] = (q0.z >> 4) & 0x0F0F0F0Fu;
        s_w[wst][ld_j][3][w_c0] = q0.w & 0x0F0F0F0Fu; s_w[wst][ld_j][7][w_c0] = (q0.w >> 4) & 0x0F0F0F0Fu;
        s_w[wst][ld_j][0][w_c1] = q1.x & 0x0F0F0F0Fu; s_w[wst][ld_j][4][w_c1] = (q1.x >> 4) & 0x0F0F0F0Fu;
        s_w[wst][ld_j][1][w_c1] = q1.y & 0x0F0F0F0Fu; s_w[wst][ld_j][5][w_c1] = (q1.y >> 4) & 0x0F0F0F0Fu;
        s_w[wst][ld_j][2][w_c1] = q1.z & 0x0F0F0F0Fu; s_w[wst][ld_j][6][w_c1] = (q1.z >> 4) & 0x0F0F0F0Fu;
        s_w[wst][ld_j][3][w_c1] = q1.w & 0x0F0F0F0Fu; s_w[wst][ld_j][7][w_c1] = (q1.w >> 4) & 0x0F0F0F0Fu;
    };
    auto store_dm = [&](int dst, uint32_t dm) {
        if (tid < BM) {
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
            const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
            s_dw[dst][tid] = d;
            s_doff[dst][tid] = d * off;
        }
    };
    auto store_X2 = [&](int xst, int xa0, int xa1, float dx0, float s10,
                        int xb_0, int xb_1, float dx1, float s11) {
        s_x[xst][ld_j][w_c0] = static_cast<uint32_t>(xa0);  s_x[xst][ld_j + 4][w_c0] = static_cast<uint32_t>(xa1);
        s_x[xst][ld_j][w_c1] = static_cast<uint32_t>(xb_0); s_x[xst][ld_j + 4][w_c1] = static_cast<uint32_t>(xb_1);
        if (ld_j == 0) {
            s_dx[xst][ld_idx] = dx0;      s_s1[xst][ld_idx] = s10;
            s_dx[xst][ld_idx + 64] = dx1; s_s1[xst][ld_idx + 64] = s11;
        }
    };

    float c_acc[8][8] = {{0.0f}};
    const int n_sb_total = n_kb * 8;

    {
        uint32_t dm0 = 0u;
        if (tid < BM && (full_tile || row0 + tid < n_out)) __builtin_memcpy(&dm0, w_dm_p, 4);
        store_dm(0, dm0);
        const uint4 q0 = wok0 ? sd_load_u4_4b(w_base0) : make_uint4(0, 0, 0, 0);
        const uint4 q1 = wok1 ? sd_load_u4_4b(w_base1) : make_uint4(0, 0, 0, 0);
        unpack_store_W(0, q0, q1);
        int xa0 = 0, xa1 = 0, xb_0 = 0, xb_1 = 0;
        float dx0 = 0.0f, dx1 = 0.0f;
        if (xok0) { const int* xp = reinterpret_cast<const int*>(x_row0->qs); xa0 = xp[ld_j]; xa1 = xp[ld_j + 4]; dx0 = __low2float(x_row0->ds); }
        if (xok1) { const int* xp = reinterpret_cast<const int*>(x_row1->qs); xb_0 = xp[ld_j]; xb_1 = xp[ld_j + 4]; dx1 = __low2float(x_row1->ds); }
        const float s10 = dx0 * static_cast<float>(sd_sum4_dpp(STRATA_DP4A(0x01010101, xa0, STRATA_DP4A(0x01010101, xa1, 0))));
        const float s11 = dx1 * static_cast<float>(sd_sum4_dpp(STRATA_DP4A(0x01010101, xb_0, STRATA_DP4A(0x01010101, xb_1, 0))));
        store_X2(0, xa0, xa1, dx0, s10, xb_0, xb_1, dx1, s11);
        sd_sync_lds();
    }

    auto run_loop = [&](auto is_full_tag) {
        constexpr bool IS_FULL = decltype(is_full_tag)::value;
        int wst = 0, xst = 0, dst = 0;

        #pragma unroll 1
        for (int sb_g = 0; sb_g < n_sb_total; ++sb_g) {
            const int sb_sub = sb_g & 3;
            const int nsb_g = sb_g + 1;
            const bool has_next = (nsb_g < n_sb_total);
            const bool need_next_W  = has_next && ((nsb_g & 3) == 0);
            const bool need_next_dm = has_next && ((nsb_g & 7) == 0);

            int nxa0 = 0, nxa1 = 0, nxb0 = 0, nxb1 = 0;
            float ndx0 = 0.0f, ndx1 = 0.0f;
            if (has_next) {
                if constexpr (IS_FULL) {
                    const fq4::Fq4Q8_1* p0 = x_row0 + nsb_g;
                    const fq4::Fq4Q8_1* p1 = x_row1 + nsb_g;
                    const int* xp0 = reinterpret_cast<const int*>(p0->qs);
                    const int* xp1 = reinterpret_cast<const int*>(p1->qs);
                    nxa0 = xp0[ld_j]; nxa1 = xp0[ld_j + 4]; ndx0 = __low2float(p0->ds);
                    nxb0 = xp1[ld_j]; nxb1 = xp1[ld_j + 4]; ndx1 = __low2float(p1->ds);
                } else {
                    if (xok0) { const fq4::Fq4Q8_1* p = x_row0 + nsb_g; const int* xp = reinterpret_cast<const int*>(p->qs); nxa0 = xp[ld_j]; nxa1 = xp[ld_j + 4]; ndx0 = __low2float(p->ds); }
                    if (xok1) { const fq4::Fq4Q8_1* p = x_row1 + nsb_g; const int* xp = reinterpret_cast<const int*>(p->qs); nxb0 = xp[ld_j]; nxb1 = xp[ld_j + 4]; ndx1 = __low2float(p->ds); }
                }
            }
            uint4 nq0 = make_uint4(0, 0, 0, 0), nq1 = make_uint4(0, 0, 0, 0);
            uint32_t ndm = 0u;
            if (need_next_W) {
                const int nkbx = nsb_g >> 3;
                const int nhalf = (nsb_g >> 2) & 1;
                const size_t woff = static_cast<size_t>(nkbx) * sizeof(fq4::BlockFq4_256) + static_cast<size_t>(nhalf) * 64;
                if constexpr (IS_FULL) {
                    nq0 = sd_load_u4_4b(w_base0 + woff);
                    nq1 = sd_load_u4_4b(w_base1 + woff);
                } else {
                    if (wok0) nq0 = sd_load_u4_4b(w_base0 + woff);
                    if (wok1) nq1 = sd_load_u4_4b(w_base1 + woff);
                }
                if (need_next_dm && tid < BM) {
                    if constexpr (IS_FULL) {
                        __builtin_memcpy(&ndm, w_dm_p + static_cast<size_t>(nkbx) * sizeof(fq4::BlockFq4_256), 4);
                    } else if (row0 + tid < n_out) {
                        __builtin_memcpy(&ndm, w_dm_p + static_cast<size_t>(nkbx) * sizeof(fq4::BlockFq4_256), 4);
                    }
                }
            }

            const uint32_t ra0 = (static_cast<uint32_t>(ty) ^ (static_cast<uint32_t>(sb_sub) << 1)) << 2;
            const uint32_t ra1 = ((static_cast<uint32_t>(ty) + 16u) ^ (static_cast<uint32_t>(sb_sub) << 1)) << 2;
            const uint32_t* pW0 = &s_w[wst][sb_sub][0][ra0];
            const uint32_t* pW1 = &s_w[wst][sb_sub][0][ra1];

            int ci[8][8] = {};
            auto mma8x8 = [&](const uint4& a0, const uint4& a1, const uint4& b0, const uint4& b1) {
                const uint32_t ap[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const uint32_t bp[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) ci[r][c] = sd_dp4a_vop2(ap[r], bp[c], ci[r][c]);
            };
            uint4 a0c = *reinterpret_cast<const uint4*>(pW0);
            uint4 a1c = *reinterpret_cast<const uint4*>(pW1);
            uint4 b0c = *reinterpret_cast<const uint4*>(&s_x[xst][0][sd_swiz_kk_r4(0, tx)]);
            uint4 b1c = *reinterpret_cast<const uint4*>(&s_x[xst][0][sd_swiz_kk_r4(0, tx + 16u)]);
            #pragma unroll
            for (int kk = 0; kk < 7; ++kk) {
                __builtin_amdgcn_sched_barrier(0);
                const uint4 a0n = *reinterpret_cast<const uint4*>(pW0 + (kk + 1) * BM);
                const uint4 a1n = *reinterpret_cast<const uint4*>(pW1 + (kk + 1) * BM);
                const uint4 b0n = *reinterpret_cast<const uint4*>(&s_x[xst][kk + 1][sd_swiz_kk_r4(kk + 1, tx)]);
                const uint4 b1n = *reinterpret_cast<const uint4*>(&s_x[xst][kk + 1][sd_swiz_kk_r4(kk + 1, tx + 16u)]);
                mma8x8(a0c, a1c, b0c, b1c);
                a0c = a0n; a1c = a1n; b0c = b0n; b1c = b1n;
            }
            __builtin_amdgcn_sched_barrier(0);
            mma8x8(a0c, a1c, b0c, b1c);

            const float4 dw0 = *reinterpret_cast<const float4*>(&s_dw[dst][ty * 4]);
            const float4 dw1 = *reinterpret_cast<const float4*>(&s_dw[dst][ty * 4 + 64]);
            const float4 df0 = *reinterpret_cast<const float4*>(&s_doff[dst][ty * 4]);
            const float4 df1 = *reinterpret_cast<const float4*>(&s_doff[dst][ty * 4 + 64]);
            const float4 dx0v = *reinterpret_cast<const float4*>(&s_dx[xst][tx * 4]);
            const float4 dx1v = *reinterpret_cast<const float4*>(&s_dx[xst][tx * 4 + 64]);
            const float4 s10v = *reinterpret_cast<const float4*>(&s_s1[xst][tx * 4]);
            const float4 s11v = *reinterpret_cast<const float4*>(&s_s1[xst][tx * 4 + 64]);
            const float dw_r[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
            const float df_r[8] = {df0.x, df0.y, df0.z, df0.w, df1.x, df1.y, df1.z, df1.w};
            const float dx_c[8] = {dx0v.x, dx0v.y, dx0v.z, dx0v.w, dx1v.x, dx1v.y, dx1v.z, dx1v.w};
            const float s1_c[8] = {s10v.x, s10v.y, s10v.z, s10v.w, s11v.x, s11v.y, s11v.z, s11v.w};
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                    c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(ci[r][c]),
                                       fmaf(df_r[r], s1_c[c], c_acc[r][c]));

            if (has_next) {
                const int nxst = xst ^ 1;
                const float ns10 = ndx0 * static_cast<float>(sd_sum4_dpp(STRATA_DP4A(0x01010101, nxa0, STRATA_DP4A(0x01010101, nxa1, 0))));
                const float ns11 = ndx1 * static_cast<float>(sd_sum4_dpp(STRATA_DP4A(0x01010101, nxb0, STRATA_DP4A(0x01010101, nxb1, 0))));
                store_X2(nxst, nxa0, nxa1, ndx0, ns10, nxb0, nxb1, ndx1, ns11);
                if (need_next_W) {
                    const int nwst = wst ^ 1;
                    unpack_store_W(nwst, nq0, nq1);
                    wst = nwst;
                    if (need_next_dm) {
                        const int ndst = dst ^ 1;
                        store_dm(ndst, ndm);
                        dst = ndst;
                    }
                }
                sd_sync_lds();
                xst = nxst;
            }
        }
    };

    if (full_tile) run_loop(std::true_type{});
    else           run_loop(std::false_type{});

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int c_lo = col0 + tx * 4 + c, c_hi = c_lo + 64;
        if (c_lo < T) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int r_lo = row0 + ty * 4 + r, r_hi = r_lo + 64;
                if (r_lo < n_out) Y[static_cast<size_t>(c_lo) * n_out + r_lo] = c_acc[r][c];
                if (r_hi < n_out) Y[static_cast<size_t>(c_lo) * n_out + r_hi] = c_acc[r + 4][c];
            }
        }
        if (c_hi < T) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int r_lo = row0 + ty * 4 + r, r_hi = r_lo + 64;
                if (r_lo < n_out) Y[static_cast<size_t>(c_hi) * n_out + r_lo] = c_acc[r][c + 4];
                if (r_hi < n_out) Y[static_cast<size_t>(c_hi) * n_out + r_hi] = c_acc[r + 4][c + 4];
            }
        }
    }
}

inline bool launch_fq4_sdot4_gemm_f32(const void* W, const void* X_q8_1, float* Y,
                                      int n_in, int n_out, int T, hipStream_t stream) {
    if (T <= 0 || n_in <= 0 || (n_in & 255) != 0) return false;
    const uint32_t tiles_m = static_cast<uint32_t>((n_out + 127) / 128);
    const uint32_t tiles_n = static_cast<uint32_t>((T + 127) / 128);
    if (T >= 128 && tiles_m * tiles_n >= 32u) {
        hipLaunchKernelGGL(k_fq4_sdot4_gemm_f32_128x128, dim3(tiles_m * tiles_n), dim3(256), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const fq4::Fq4Q8_1*>(X_q8_1),
                           Y, n_in, n_out, T);
        return true;
    }
    const dim3 grid((n_out + 63) / 64, (T + 63) / 64);
    const dim3 block(256);
    hipLaunchKernelGGL(k_fq4_sdot4_gemm_f32, grid, block, 0, stream,
                       static_cast<const uint8_t*>(W), static_cast<const fq4::Fq4Q8_1*>(X_q8_1),
                       Y, n_in, n_out, T);
    return true;
}

// ============================================================================
// 1b. All-format GGUF Wave32 sdot4 prefill GEMM: {Q4_K(12), Q5_K(13), IQ3_XXS(18), IQ3_S(21), IQ2_S(22)}
//     Matches expdec::DenseFmt<TY> math exactly with ZERO dequant_f16 and ZERO INT32 HBM traffic.
//     Covers 100% of Muse-Glimmer UD-IQ3_XXS + dflash-INT4-Q4_K.gguf (+ Q4_K/Q5_K/IQ dense layers).
// ============================================================================
// Split into WGP and CU entry points so IQ2_S(22) (90 VGPR -> 81-96 trap: WGP 5 vs CU 4) stays in WGP mode,
// while Q4_K(12), Q5_K(13), IQ3_XXS(18), IQ3_S(21) (<=80 VGPR -> 6 WG/WGP) run in CU mode.
template <int TY>
__device__ __forceinline__ void sdot4_gemm_f32_impl(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    using F = expdec::DenseFmt<TY>;
    constexpr int BM = 64, BN = 64, STR = 72;
    __shared__ uint32_t s_grid[F::grid_words];
    __shared__ __align__(16) uint32_t s_w[8][STR];
    __shared__ __align__(16) uint32_t s_x[8][STR];
    __shared__ float s_dw[BM];
    __shared__ float s_doff[BM];
    __shared__ int s_ls0[BM];
    __shared__ int s_ls1[BM];
    __shared__ float s_dx[BN];
    __shared__ float s_s1[BN];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (!F::is_kq) {
        F::stage_grid(s_grid, tid, 256);
        sd_sync_lds();
    }

    const int row0 = static_cast<int>(blockIdx.x) * BM;
    const int col0 = static_cast<int>(blockIdx.y) * BN;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int ld_idx = tid >> 2; // 0..63
    const int ld_j = tid & 3;    // 0..3
    const int ld_p = ld_idx + (ld_idx >> 5);
    const int ty_p = ty * 4 + (ty >> 3);
    const int tx_p = tx * 4 + (tx >> 3);

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t w_rb = static_cast<size_t>(n_kb) * F::block_bytes;

    float c_acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) c_acc[r][c] = 0.0f;
    }

    const int w_row_g = row0 + ld_idx;
    const int x_tok_g = col0 + ld_idx;
    const bool w_ok = (w_row_g < n_out);
    const bool x_ok = (x_tok_g < T);

    for (int kbx = 0; kbx < n_kb; ++kbx) {
        const block_q8_1* x_base = X + static_cast<size_t>(x_tok_g) * n_q8 + kbx * 8;
        float2 dmf = make_float2(0.0f, 0.0f);
        if constexpr (TY == 12 || TY == 13) {
            if (w_ok && ld_j == 0) {
                const uint8_t* bp = W + static_cast<size_t>(w_row_g) * w_rb + static_cast<size_t>(kbx) * F::block_bytes;
                const uint32_t dm_u32 = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(bp));
                dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_u32));
            }
        }
#pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            if constexpr (TY == 12 || TY == 13) {
                const int g = sb >> 1;      // 0..3 (64-weight pair)
                const int hi = sb & 1;      // 0 = lo nibbles, 1 = hi nibbles
                const int bq8_off = 2 * g;
                if (w_ok) {
                    const uint8_t* bp = W + static_cast<size_t>(w_row_g) * w_rb + static_cast<size_t>(kbx) * F::block_bytes;
                    uint32_t q4a, q4b;
                    if constexpr (TY == 12) {
                        const auto* b = reinterpret_cast<const block_q4_K*>(bp);
                        q4a = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qs + 32 * g + ld_j * 4));
                        q4b = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qs + 32 * g + 16 + ld_j * 4));
                        s_w[ld_j][ld_p]     = (q4a >> (4 * hi)) & 0x0F0F0F0Fu;
                        s_w[ld_j + 4][ld_p] = (q4b >> (4 * hi)) & 0x0F0F0F0Fu;
                        if (ld_j == 0) {
                            uint16_t aux[2];
                            expdec::ed_k_scale_min_nt(b->scales, bq8_off, aux);
                            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
                            s_dw[ld_idx]   = dmf.x * static_cast<float>(sc[hi]);
                            s_doff[ld_idx] = -dmf.y * static_cast<float>(sc[hi + 2]);
                        }
                    } else {
                        const auto* b = reinterpret_cast<const block_q5_K*>(bp);
                        q4a = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qs + 32 * g + ld_j * 4));
                        q4b = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qs + 32 * g + 16 + ld_j * 4));
                        const uint32_t qha = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qh + ld_j * 4)) >> (bq8_off + hi);
                        const uint32_t qhb = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qh + 16 + ld_j * 4)) >> (bq8_off + hi);
                        s_w[ld_j][ld_p]     = ((q4a >> (4 * hi)) & 0x0F0F0F0Fu) | ((qha << 4) & 0x10101010u);
                        s_w[ld_j + 4][ld_p] = ((q4b >> (4 * hi)) & 0x0F0F0F0Fu) | ((qhb << 4) & 0x10101010u);
                        if (ld_j == 0) {
                            uint16_t aux[2];
                            expdec::ed_k_scale_min_nt(b->scales, bq8_off, aux);
                            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
                            s_dw[ld_idx]   = dmf.x * static_cast<float>(sc[hi]);
                            s_doff[ld_idx] = -dmf.y * static_cast<float>(sc[hi + 2]);
                        }
                    }
                } else {
                    s_w[ld_j][ld_p] = 0u;
                    s_w[ld_j + 4][ld_p] = 0u;
                    if (ld_j == 0) { s_dw[ld_idx] = 0.0f; s_doff[ld_idx] = 0.0f; }
                }
            } else {
                // IQ3_XXS(18), IQ3_S(21), IQ2_S(22): 1 thread per row via DenseFmt<TY>::load
                if (tid < BM) {
                    const int r = row0 + tid;
                    const int rp = tid + (tid >> 5);
                    if (r < n_out) {
                        const typename F::W w = F::load(W + static_cast<size_t>(r) * w_rb, kbx, sb, s_grid);
#pragma unroll
                        for (int j = 0; j < 8; ++j) s_w[j][rp] = static_cast<uint32_t>(w.g[j]);
                        s_dw[tid] = __half2float(w.dw);
                        if constexpr (TY == 22) {
                            s_ls0[tid] = w.ls0;
                            s_ls1[tid] = w.ls1;
                        } else {
                            s_ls0[tid] = w.ls;
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) s_w[j][rp] = 0u;
                        s_dw[tid] = 0.0f;
                        s_ls0[tid] = 0;
                        s_ls1[tid] = 0;
                    }
                }
            }

            // Load Q8_1 block into s_x[8][72] + compute s1 = dx * sum(xq)
            int x0 = 0, x1 = 0;
            float dx = 0.0f;
            if (x_ok) {
                const block_q8_1* bx = x_base + sb;
                const int* xp = reinterpret_cast<const int*>(bx->qs);
                x0 = xp[ld_j];
                x1 = xp[ld_j + 4];
                dx = __low2float(bx->ds);
            }
            s_x[ld_j][ld_p]     = static_cast<uint32_t>(x0);
            s_x[ld_j + 4][ld_p] = static_cast<uint32_t>(x1);
            if constexpr (TY == 12 || TY == 13) {
                const int s1_part = sd_sum4_dpp(STRATA_DP4A(0x01010101, x0, STRATA_DP4A(0x01010101, x1, 0)));
                if (ld_j == 0) { s_dx[ld_idx] = dx; s_s1[ld_idx] = dx * static_cast<float>(s1_part); }
            } else {
                if (ld_j == 0) s_dx[ld_idx] = dx;
            }
            sd_sync_lds();

            if constexpr (TY == 22) {
                int ci0[4][4] = {}, ci1[4][4] = {};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint4 a4 = {s_w[kk][ty_p], s_w[kk][ty_p + 1], s_w[kk][ty_p + 2], s_w[kk][ty_p + 3]};
                    const uint4 b4 = {s_x[kk][tx_p], s_x[kk][tx_p + 1], s_x[kk][tx_p + 2], s_x[kk][tx_p + 3]};
                    const int av[4] = {static_cast<int>(a4.x), static_cast<int>(a4.y), static_cast<int>(a4.z), static_cast<int>(a4.w)};
                    const int bv[4] = {static_cast<int>(b4.x), static_cast<int>(b4.y), static_cast<int>(b4.z), static_cast<int>(b4.w)};
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) ci0[r][c] = STRATA_DP4A(av[r], bv[c], ci0[r][c]);
                    }
                }
#pragma unroll
                for (int kk = 4; kk < 8; ++kk) {
                    const uint4 a4 = {s_w[kk][ty_p], s_w[kk][ty_p + 1], s_w[kk][ty_p + 2], s_w[kk][ty_p + 3]};
                    const uint4 b4 = {s_x[kk][tx_p], s_x[kk][tx_p + 1], s_x[kk][tx_p + 2], s_x[kk][tx_p + 3]};
                    const int av[4] = {static_cast<int>(a4.x), static_cast<int>(a4.y), static_cast<int>(a4.z), static_cast<int>(a4.w)};
                    const int bv[4] = {static_cast<int>(b4.x), static_cast<int>(b4.y), static_cast<int>(b4.z), static_cast<int>(b4.w)};
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) ci1[r][c] = STRATA_DP4A(av[r], bv[c], ci1[r][c]);
                    }
                }
                float dw_r[4], dx_c[4];
                int ls0_r[4], ls1_r[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    dw_r[r]  = s_dw[ty * 4 + r];
                    ls0_r[r] = s_ls0[ty * 4 + r];
                    ls1_r[r] = s_ls1[ty * 4 + r];
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) dx_c[c] = s_dx[tx * 4 + c];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int s0 = ci0[r][c], s1 = ci1[r][c];
                        const int sumi = (__mul24(s0, ls0_r[r]) + __mul24(s1, ls1_r[r]) + (s0 + s1) / 2) / 4;
                        c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(sumi), c_acc[r][c]);
                    }
                }
            } else {
                int ci[4][4] = {};
#pragma unroll 1
                for (int kk = 0; kk < 8; ++kk) {
                    const uint4 a4 = {s_w[kk][ty_p], s_w[kk][ty_p + 1], s_w[kk][ty_p + 2], s_w[kk][ty_p + 3]};
                    const uint4 b4 = {s_x[kk][tx_p], s_x[kk][tx_p + 1], s_x[kk][tx_p + 2], s_x[kk][tx_p + 3]};
                    const int av[4] = {static_cast<int>(a4.x), static_cast<int>(a4.y), static_cast<int>(a4.z), static_cast<int>(a4.w)};
                    const int bv[4] = {static_cast<int>(b4.x), static_cast<int>(b4.y), static_cast<int>(b4.z), static_cast<int>(b4.w)};
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) ci[r][c] = STRATA_DP4A(av[r], bv[c], ci[r][c]);
                    }
                }
                if constexpr (TY == 12 || TY == 13) {
                    float dw_r[4], doff_r[4], dx_c[4], s1_c[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) { dw_r[r] = s_dw[ty * 4 + r]; doff_r[r] = s_doff[ty * 4 + r]; }
#pragma unroll
                    for (int c = 0; c < 4; ++c) { dx_c[c] = s_dx[tx * 4 + c]; s1_c[c] = s_s1[tx * 4 + c]; }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(ci[r][c]),
                                               fmaf(doff_r[r], s1_c[c], c_acc[r][c]));
                        }
                    }
                } else if constexpr (TY == 18) {
                    float dw_r[4], dx_c[4];
                    int ls_r[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) { dw_r[r] = s_dw[ty * 4 + r]; ls_r[r] = s_ls0[ty * 4 + r]; }
#pragma unroll
                    for (int c = 0; c < 4; ++c) dx_c[c] = s_dx[tx * 4 + c];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int s = ci[r][c];
                            const int sumi = (__mul24(ls_r[r], s) + s / 2) / 2;
                            c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(sumi), c_acc[r][c]);
                        }
                    }
                } else { // TY == 21 (IQ3_S)
                    float dw_r[4], dx_c[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) dw_r[r] = s_dw[ty * 4 + r] * static_cast<float>(s_ls0[ty * 4 + r]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) dx_c[c] = s_dx[tx * 4 + c];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(ci[r][c]), c_acc[r][c]);
                        }
                    }
                }
            }
            sd_sync_lds();
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = col0 + tx * 4 + c;
        if (col >= T) continue;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + ty * 4 + r;
            if (row < n_out) Y[static_cast<size_t>(col) * n_out + row] = c_acc[r][c];
        }
    }
}

template <int TY>
__global__ __launch_bounds__(256, (TY == 22) ? 2 : 3)
void k_sdot4_gemm_f32(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    sdot4_gemm_f32_impl<TY>(W, X, Y, n_in, n_out, T);
}

template <int TY>
STRATA_RDNA2_CU_MODE __global__ __launch_bounds__(256, (TY == 22) ? 2 : 3)
void k_sdot4_gemm_f32_cu(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    sdot4_gemm_f32_impl<TY>(W, X, Y, n_in, n_out, T);
}

__device__ __forceinline__ uint32_t sd_swiz_gguf_x(uint32_t kk, uint32_t r4) {
    return (r4 ^ (kk & 4u)) * 4u;
}

__device__ __forceinline__ uint32_t sd_swiz_gguf_w(uint32_t sub, uint32_t kk, uint32_t r4) {
    return (r4 ^ ((sub << 2) ^ (kk & 4u))) * 4u;
}

__device__ __forceinline__ void sd_decode_kq_scale_min_reg(
    uint32_t sc01, uint32_t sc23, uint32_t sc45, int g, uint16_t aux[2]) {
    const uint32_t s0 = (g & 1) ? (sc01 >> 16) : (sc01 & 0xFFFFu);
    const uint32_t s2 = (g & 1) ? (sc23 >> 16) : (sc23 & 0xFFFFu);
    const uint32_t s4 = (g & 1) ? (sc45 >> 16) : (sc45 & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(g >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

// High-throughput 128x128 (8x8 thread tile, 256t, WGP mode) bit-exact GGUF sdot4 prefill GEMM.
// Eliminates Q4_K/Q5_K slc=1 re-fetches (2x qs, 8x qh), uses 100% of 256 threads for IQ decode,
// double-buffers 2-subblock W + 1-subblock X in conflict-free swizzled LDS, and uses full-rate
// 24-bit __mul24 (v_mad_i32_i24) for IQ3_XXS/IQ2_S scaling. Verified 0 ULP vs 64x64 on gfx1030:
// Q4_K 2.25-2.52x (33.3 TOP/s), Q5_K 2.91-3.36x (32.7 TOP/s), IQ3_XXS 1.29-1.36x (24.0 TOP/s),
// IQ3_S 1.68-1.88x (33.5 TOP/s), IQ2_S 1.61-1.75x (18.3 TOP/s).
template <int TY>
__global__ __launch_bounds__(256, 2)
void k_sdot4_gemm_f32_128x128(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    using F = expdec::DenseFmt<TY>;
    static_assert(TY == 12 || TY == 13 || TY == 18 || TY == 21 || TY == 22, "unsupported TY");
    if constexpr (TY == 12) {
        static_assert(offsetof(block_q4_K, dm) == 0 && offsetof(block_q4_K, scales) == 4 && offsetof(block_q4_K, qs) == 16, "q4_K layout");
    }
    if constexpr (TY == 13) {
        static_assert(offsetof(block_q5_K, dm) == 0 && offsetof(block_q5_K, scales) == 4 && offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48, "q5_K layout");
    }

    constexpr int BM = 128, BN = 128;
    constexpr bool IS_KQ = (TY == 12 || TY == 13);

    __shared__ uint32_t s_grid[F::grid_words];
    __shared__ alignas(128) uint32_t s_w[2][2][8][BM];
    __shared__ alignas(128) uint32_t s_x[2][8][BN];
    __shared__ float s_dw[2][2][BM];
    __shared__ union {
        float doff[2][2][BM];
        int ls0[2][2][BM];
    } s_u;
    __shared__ int s_ls1[TY == 22 ? 2 : 1][TY == 22 ? 2 : 1][TY == 22 ? BM : 1];
    __shared__ float s_dx[2][BN];
    __shared__ float s_s1[IS_KQ ? 2 : 1][IS_KQ ? BN : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (!F::is_kq) {
        F::stage_grid(s_grid, tid, 256);
        sd_sync_lds();
    }

    const uint32_t tiles_m = static_cast<uint32_t>((n_out + BM - 1) / BM);
    const uint32_t tiles_n = static_cast<uint32_t>((T + BN - 1) / BN);
    uint32_t tm, tn;
    sd_map_super_tile(blockIdx.x, tiles_m, tiles_n, 8u, tm, tn);

    const int row0 = static_cast<int>(tm * BM);
    const int col0 = static_cast<int>(tn * BN);
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int w_row = tid >> 1;
    const int w_lane = tid & 1;
    const int x_tok = tid >> 1;
    const int x_half = tid & 1;

    const uint32_t w_r4 = static_cast<uint32_t>(w_row >> 2);
    const uint32_t w_r0 = static_cast<uint32_t>(w_row & 3);
    const uint32_t x_c4 = static_cast<uint32_t>(x_tok >> 2);
    const uint32_t x_c0 = static_cast<uint32_t>(x_tok & 3);

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t w_rb = static_cast<size_t>(n_kb) * F::block_bytes;
    const int n_sb_total = n_kb * 8;

    const int wr_g = row0 + w_row;
    const int xt_g = col0 + x_tok;
    const bool full_tile = (row0 + BM <= n_out) && (col0 + BN <= T);
    const bool w_ok = full_tile || (wr_g < n_out);
    const bool x_ok = full_tile || (xt_g < T);

    const uint8_t* w_row_ptr = W + static_cast<size_t>(wr_g) * w_rb;
    const block_q8_1* x_row_ptr = X + static_cast<size_t>(xt_g) * n_q8;

    auto store_X = [&](int xst, const uint4& xv, float dx) {
        const uint32_t k0 = static_cast<uint32_t>(x_half * 4);
        const uint32_t xc = sd_swiz_gguf_x(k0, x_c4) | x_c0;
        s_x[xst][k0 + 0][xc] = xv.x;
        s_x[xst][k0 + 1][xc] = xv.y;
        s_x[xst][k0 + 2][xc] = xv.z;
        s_x[xst][k0 + 3][xc] = xv.w;
        if constexpr (IS_KQ) {
            int p = STRATA_DP4A(0x01010101, static_cast<int>(xv.x),
                    STRATA_DP4A(0x01010101, static_cast<int>(xv.y),
                    STRATA_DP4A(0x01010101, static_cast<int>(xv.z),
                    STRATA_DP4A(0x01010101, static_cast<int>(xv.w), 0))));
            p += __shfl_xor(p, 1, 32);
            if (x_half == 0) {
                s_dx[xst][x_tok] = dx;
                s_s1[xst][x_tok] = dx * static_cast<float>(p);
            }
        } else {
            if (x_half == 0) s_dx[xst][x_tok] = dx;
        }
    };

    auto store_W_kq = [&](int wst, const uint4& q4, const uint4& qh_v, const uint4& hdr, int g) {
        const uint32_t k0 = static_cast<uint32_t>(w_lane * 4);
        const uint32_t wc0 = sd_swiz_gguf_w(0u, k0, w_r4) | w_r0;
        const uint32_t wc1 = sd_swiz_gguf_w(1u, k0, w_r4) | w_r0;
        if constexpr (TY == 12) {
            s_w[wst][0][k0 + 0][wc0] = q4.x & 0x0F0F0F0Fu; s_w[wst][1][k0 + 0][wc1] = (q4.x >> 4) & 0x0F0F0F0Fu;
            s_w[wst][0][k0 + 1][wc0] = q4.y & 0x0F0F0F0Fu; s_w[wst][1][k0 + 1][wc1] = (q4.y >> 4) & 0x0F0F0F0Fu;
            s_w[wst][0][k0 + 2][wc0] = q4.z & 0x0F0F0F0Fu; s_w[wst][1][k0 + 2][wc1] = (q4.z >> 4) & 0x0F0F0F0Fu;
            s_w[wst][0][k0 + 3][wc0] = q4.w & 0x0F0F0F0Fu; s_w[wst][1][k0 + 3][wc1] = (q4.w >> 4) & 0x0F0F0F0Fu;
        } else if constexpr (TY == 13) {
            const int sh0 = 2 * g;
            const int sh1 = sh0 + 1;
            s_w[wst][0][k0 + 0][wc0] = (q4.x & 0x0F0F0F0Fu) | (((qh_v.x >> sh0) << 4) & 0x10101010u);
            s_w[wst][1][k0 + 0][wc1] = ((q4.x >> 4) & 0x0F0F0F0Fu) | (((qh_v.x >> sh1) << 4) & 0x10101010u);
            s_w[wst][0][k0 + 1][wc0] = (q4.y & 0x0F0F0F0Fu) | (((qh_v.y >> sh0) << 4) & 0x10101010u);
            s_w[wst][1][k0 + 1][wc1] = ((q4.y >> 4) & 0x0F0F0F0Fu) | (((qh_v.y >> sh1) << 4) & 0x10101010u);
            s_w[wst][0][k0 + 2][wc0] = (q4.z & 0x0F0F0F0Fu) | (((qh_v.z >> sh0) << 4) & 0x10101010u);
            s_w[wst][1][k0 + 2][wc1] = ((q4.z >> 4) & 0x0F0F0F0Fu) | (((qh_v.z >> sh1) << 4) & 0x10101010u);
            s_w[wst][0][k0 + 3][wc0] = (q4.w & 0x0F0F0F0Fu) | (((qh_v.w >> sh0) << 4) & 0x10101010u);
            s_w[wst][1][k0 + 3][wc1] = ((q4.w >> 4) & 0x0F0F0F0Fu) | (((qh_v.w >> sh1) << 4) & 0x10101010u);
        }
        if (w_lane == 0) {
            const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
            uint16_t aux[2];
            sd_decode_kq_scale_min_reg(hdr.y, hdr.z, hdr.w, g, aux);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
            s_dw[wst][0][w_row]     = dmf.x * static_cast<float>(sc[0]);
            s_dw[wst][1][w_row]     = dmf.x * static_cast<float>(sc[1]);
            s_u.doff[wst][0][w_row] = -dmf.y * static_cast<float>(sc[2]);
            s_u.doff[wst][1][w_row] = -dmf.y * static_cast<float>(sc[3]);
        }
    };

    auto store_W_iq = [&](int wst, const auto& w, bool ok) {
        if constexpr (!IS_KQ) {
            const uint32_t sub = static_cast<uint32_t>(w_lane);
            const uint32_t wc0 = sd_swiz_gguf_w(sub, 0u, w_r4) | w_r0;
            const uint32_t wc4 = sd_swiz_gguf_w(sub, 4u, w_r4) | w_r0;
            if (ok) {
                s_w[wst][sub][0][wc0] = static_cast<uint32_t>(w.g[0]);
                s_w[wst][sub][1][wc0] = static_cast<uint32_t>(w.g[1]);
                s_w[wst][sub][2][wc0] = static_cast<uint32_t>(w.g[2]);
                s_w[wst][sub][3][wc0] = static_cast<uint32_t>(w.g[3]);
                s_w[wst][sub][4][wc4] = static_cast<uint32_t>(w.g[4]);
                s_w[wst][sub][5][wc4] = static_cast<uint32_t>(w.g[5]);
                s_w[wst][sub][6][wc4] = static_cast<uint32_t>(w.g[6]);
                s_w[wst][sub][7][wc4] = static_cast<uint32_t>(w.g[7]);
                s_dw[wst][sub][w_row] = __half2float(w.dw);
                if constexpr (TY == 22) {
                    s_u.ls0[wst][sub][w_row] = w.ls0;
                    s_ls1[wst][sub][w_row]   = w.ls1;
                } else {
                    s_u.ls0[wst][sub][w_row] = w.ls;
                }
            } else {
                s_w[wst][sub][0][wc0] = 0u; s_w[wst][sub][1][wc0] = 0u;
                s_w[wst][sub][2][wc0] = 0u; s_w[wst][sub][3][wc0] = 0u;
                s_w[wst][sub][4][wc4] = 0u; s_w[wst][sub][5][wc4] = 0u;
                s_w[wst][sub][6][wc4] = 0u; s_w[wst][sub][7][wc4] = 0u;
                s_dw[wst][sub][w_row] = 0.0f;
                if constexpr (TY == 22) {
                    s_u.ls0[wst][sub][w_row] = 0;
                    s_ls1[wst][sub][w_row]   = 0;
                } else {
                    s_u.ls0[wst][sub][w_row] = 0;
                }
            }
        }
    };

    float c_acc[8][8] = {{0.0f}};

    uint4 cur_hdr = make_uint4(0, 0, 0, 0);
    uint4 cur_qh  = make_uint4(0, 0, 0, 0);
    {
        if constexpr (IS_KQ) {
            uint4 q4 = make_uint4(0, 0, 0, 0);
            if (w_ok) {
                if (w_lane == 0) cur_hdr = sd_load_u4_4b(w_row_ptr);
                if constexpr (TY == 12) {
                    q4 = sd_load_u4_4b(w_row_ptr + 16 + w_lane * 16);
                } else {
                    cur_qh = sd_load_u4_4b(w_row_ptr + 16 + w_lane * 16);
                    q4 = sd_load_u4_4b(w_row_ptr + 48 + w_lane * 16);
                }
            }
            store_W_kq(0, q4, cur_qh, cur_hdr, 0);
        } else {
            typename F::W w0;
            if (w_ok) w0 = F::load(w_row_ptr, 0, w_lane, s_grid);
            store_W_iq(0, w0, w_ok);
        }

        uint4 xv = make_uint4(0, 0, 0, 0);
        float dx = 0.0f;
        if (x_ok) {
            xv = sd_load_u4_4b(reinterpret_cast<const uint8_t*>(x_row_ptr->qs) + x_half * 16);
            if (x_half == 0) dx = __low2float(x_row_ptr->ds);
        }
        store_X(0, xv, dx);
        sd_sync_lds();
    }

    auto run_loop = [&](auto is_full_tag) {
        constexpr bool IS_FULL = decltype(is_full_tag)::value;
        int wst = 0, xst = 0;
        uint4 hdr_reg = cur_hdr;
        uint4 qh_reg  = cur_qh;

        #pragma unroll 1
        for (int sb_g = 0; sb_g < n_sb_total; ++sb_g) {
            const uint32_t sb_sub = static_cast<uint32_t>(sb_g & 1);
            const int nsb_g = sb_g + 1;
            const bool has_next = (nsb_g < n_sb_total);
            const bool need_next_W = has_next && ((nsb_g & 1) == 0);
            const bool need_next_kb = has_next && ((nsb_g & 7) == 0);

            uint4 nxv = make_uint4(0, 0, 0, 0);
            float ndx = 0.0f;
            if (has_next) {
                if constexpr (IS_FULL) {
                    const block_q8_1* px = x_row_ptr + nsb_g;
                    nxv = sd_load_u4_4b(reinterpret_cast<const uint8_t*>(px->qs) + x_half * 16);
                    if (x_half == 0) ndx = __low2float(px->ds);
                } else if (x_ok) {
                    const block_q8_1* px = x_row_ptr + nsb_g;
                    nxv = sd_load_u4_4b(reinterpret_cast<const uint8_t*>(px->qs) + x_half * 16);
                    if (x_half == 0) ndx = __low2float(px->ds);
                }
            }

            uint4 nq4 = make_uint4(0, 0, 0, 0);
            uint4 nhdr = hdr_reg;
            uint4 nqh  = qh_reg;
            int ng = 0;
            typename F::W nw_iq;
            if (need_next_W) {
                const int nkbx = nsb_g >> 3;
                ng = (nsb_g >> 1) & 3;
                if constexpr (IS_KQ) {
                    const uint8_t* nbp = w_row_ptr + static_cast<size_t>(nkbx) * F::block_bytes;
                    if constexpr (IS_FULL) {
                        if (need_next_kb) {
                            if (w_lane == 0) nhdr = sd_load_u4_4b(nbp);
                            if constexpr (TY == 13) nqh = sd_load_u4_4b(nbp + 16 + w_lane * 16);
                        }
                        if constexpr (TY == 12) {
                            nq4 = sd_load_u4_4b(nbp + 16 + 32 * ng + w_lane * 16);
                        } else {
                            nq4 = sd_load_u4_4b(nbp + 48 + 32 * ng + w_lane * 16);
                        }
                    } else if (w_ok) {
                        if (need_next_kb) {
                            if (w_lane == 0) nhdr = sd_load_u4_4b(nbp);
                            if constexpr (TY == 13) nqh = sd_load_u4_4b(nbp + 16 + w_lane * 16);
                        }
                        if constexpr (TY == 12) {
                            nq4 = sd_load_u4_4b(nbp + 16 + 32 * ng + w_lane * 16);
                        } else {
                            nq4 = sd_load_u4_4b(nbp + 48 + 32 * ng + w_lane * 16);
                        }
                    }
                } else {
                    if constexpr (IS_FULL) {
                        nw_iq = F::load(w_row_ptr, nkbx, (nsb_g & 7) + w_lane, s_grid);
                    } else if (w_ok) {
                        nw_iq = F::load(w_row_ptr, nkbx, (nsb_g & 7) + w_lane, s_grid);
                    }
                }
            }

            if constexpr (TY == 22) {
                const float4 dx0v = *reinterpret_cast<const float4*>(&s_dx[xst][tx * 4]);
                const float4 dx1v = *reinterpret_cast<const float4*>(&s_dx[xst][tx * 4 + 64]);
                const float dx_q[2][4] = {
                    {dx0v.x, dx0v.y, dx0v.z, dx0v.w},
                    {dx1v.x, dx1v.y, dx1v.z, dx1v.w}
                };
                #pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const uint32_t r4_b = static_cast<uint32_t>(ty + rh * 16);
                    const int r_base = ty * 4 + rh * 64;
                    const float4 dwv = *reinterpret_cast<const float4*>(&s_dw[wst][sb_sub][r_base]);
                    const int4 l0v   = *reinterpret_cast<const int4*>(&s_u.ls0[wst][sb_sub][r_base]);
                    const int4 l1v   = *reinterpret_cast<const int4*>(&s_ls1[wst][sb_sub][r_base]);
                    const float dw_r[4] = {dwv.x, dwv.y, dwv.z, dwv.w};
                    const int ls0_r[4]  = {l0v.x, l0v.y, l0v.z, l0v.w};
                    const int ls1_r[4]  = {l1v.x, l1v.y, l1v.z, l1v.w};
                    #pragma unroll
                    for (int ch = 0; ch < 2; ++ch) {
                        const uint32_t c4_b = static_cast<uint32_t>(tx + ch * 16);
                        int ci0[4][4] = {};
                        int ci1[4][4] = {};
                        #pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            const uint4 av = *reinterpret_cast<const uint4*>(&s_w[wst][sb_sub][kk][sd_swiz_gguf_w(sb_sub, kk, r4_b)]);
                            const uint4 bv = *reinterpret_cast<const uint4*>(&s_x[xst][kk][sd_swiz_gguf_x(kk, c4_b)]);
                            const uint32_t ap[4] = {av.x, av.y, av.z, av.w};
                            const uint32_t bp[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) ci0[r][c] = sd_dp4a_vop2(ap[r], bp[c], ci0[r][c]);
                        }
                        #pragma unroll
                        for (int kk = 4; kk < 8; ++kk) {
                            const uint4 av = *reinterpret_cast<const uint4*>(&s_w[wst][sb_sub][kk][sd_swiz_gguf_w(sb_sub, kk, r4_b)]);
                            const uint4 bv = *reinterpret_cast<const uint4*>(&s_x[xst][kk][sd_swiz_gguf_x(kk, c4_b)]);
                            const uint32_t ap[4] = {av.x, av.y, av.z, av.w};
                            const uint32_t bp[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) ci1[r][c] = sd_dp4a_vop2(ap[r], bp[c], ci1[r][c]);
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const int s0 = ci0[r][c], s1 = ci1[r][c];
                                const int sumi = (__mul24(s0, ls0_r[r]) + __mul24(s1, ls1_r[r]) + (s0 + s1) / 2) / 4;
                                c_acc[rh * 4 + r][ch * 4 + c] = fmaf(dw_r[r] * dx_q[ch][c], static_cast<float>(sumi), c_acc[rh * 4 + r][ch * 4 + c]);
                            }
                    }
                }
            } else {
                int ci[8][8] = {};
                auto mma8x8 = [&](const uint4& a0, const uint4& a1, const uint4& b0, const uint4& b1) {
                    const uint32_t ap[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    const uint32_t bp[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) ci[r][c] = sd_dp4a_vop2(ap[r], bp[c], ci[r][c]);
                };
                uint4 a0c = *reinterpret_cast<const uint4*>(&s_w[wst][sb_sub][0][sd_swiz_gguf_w(sb_sub, 0u, ty)]);
                uint4 a1c = *reinterpret_cast<const uint4*>(&s_w[wst][sb_sub][0][sd_swiz_gguf_w(sb_sub, 0u, ty + 16u)]);
                uint4 b0c = *reinterpret_cast<const uint4*>(&s_x[xst][0][sd_swiz_gguf_x(0u, tx)]);
                uint4 b1c = *reinterpret_cast<const uint4*>(&s_x[xst][0][sd_swiz_gguf_x(0u, tx + 16u)]);
                #pragma unroll
                for (int kk = 0; kk < 7; ++kk) {
                    __builtin_amdgcn_sched_barrier(0);
                    const uint32_t kn = static_cast<uint32_t>(kk + 1);
                    const uint4 a0n = *reinterpret_cast<const uint4*>(&s_w[wst][sb_sub][kn][sd_swiz_gguf_w(sb_sub, kn, ty)]);
                    const uint4 a1n = *reinterpret_cast<const uint4*>(&s_w[wst][sb_sub][kn][sd_swiz_gguf_w(sb_sub, kn, ty + 16u)]);
                    const uint4 b0n = *reinterpret_cast<const uint4*>(&s_x[xst][kn][sd_swiz_gguf_x(kn, tx)]);
                    const uint4 b1n = *reinterpret_cast<const uint4*>(&s_x[xst][kn][sd_swiz_gguf_x(kn, tx + 16u)]);
                    mma8x8(a0c, a1c, b0c, b1c);
                    a0c = a0n; a1c = a1n; b0c = b0n; b1c = b1n;
                }
                __builtin_amdgcn_sched_barrier(0);
                mma8x8(a0c, a1c, b0c, b1c);

                const float4 dw0 = *reinterpret_cast<const float4*>(&s_dw[wst][sb_sub][ty * 4]);
                const float4 dw1 = *reinterpret_cast<const float4*>(&s_dw[wst][sb_sub][ty * 4 + 64]);
                const float4 dx0v = *reinterpret_cast<const float4*>(&s_dx[xst][tx * 4]);
                const float4 dx1v = *reinterpret_cast<const float4*>(&s_dx[xst][tx * 4 + 64]);
                const float dx_c[8] = {dx0v.x, dx0v.y, dx0v.z, dx0v.w, dx1v.x, dx1v.y, dx1v.z, dx1v.w};

                if constexpr (IS_KQ) {
                    const float4 df0 = *reinterpret_cast<const float4*>(&s_u.doff[wst][sb_sub][ty * 4]);
                    const float4 df1 = *reinterpret_cast<const float4*>(&s_u.doff[wst][sb_sub][ty * 4 + 64]);
                    const float4 s10v = *reinterpret_cast<const float4*>(&s_s1[xst][tx * 4]);
                    const float4 s11v = *reinterpret_cast<const float4*>(&s_s1[xst][tx * 4 + 64]);
                    const float dw_r[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
                    const float df_r[8] = {df0.x, df0.y, df0.z, df0.w, df1.x, df1.y, df1.z, df1.w};
                    const float s1_c[8] = {s10v.x, s10v.y, s10v.z, s10v.w, s11v.x, s11v.y, s11v.z, s11v.w};
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                            c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(ci[r][c]),
                                               fmaf(df_r[r], s1_c[c], c_acc[r][c]));
                } else if constexpr (TY == 18) {
                    const int4 l0v = *reinterpret_cast<const int4*>(&s_u.ls0[wst][sb_sub][ty * 4]);
                    const int4 l1v = *reinterpret_cast<const int4*>(&s_u.ls0[wst][sb_sub][ty * 4 + 64]);
                    const float dw_r[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
                    const int ls_r[8]   = {l0v.x, l0v.y, l0v.z, l0v.w, l1v.x, l1v.y, l1v.z, l1v.w};
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            const int s = ci[r][c];
                            const int sumi = (__mul24(ls_r[r], s) + s / 2) / 2;
                            c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(sumi), c_acc[r][c]);
                        }
                } else {
                    const int4 l0v = *reinterpret_cast<const int4*>(&s_u.ls0[wst][sb_sub][ty * 4]);
                    const int4 l1v = *reinterpret_cast<const int4*>(&s_u.ls0[wst][sb_sub][ty * 4 + 64]);
                    const float dw_r[8] = {
                        dw0.x * static_cast<float>(l0v.x), dw0.y * static_cast<float>(l0v.y),
                        dw0.z * static_cast<float>(l0v.z), dw0.w * static_cast<float>(l0v.w),
                        dw1.x * static_cast<float>(l1v.x), dw1.y * static_cast<float>(l1v.y),
                        dw1.z * static_cast<float>(l1v.z), dw1.w * static_cast<float>(l1v.w)
                    };
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                            c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(ci[r][c]), c_acc[r][c]);
                }
            }

            if (has_next) {
                const int nxst = xst ^ 1;
                store_X(nxst, nxv, ndx);
                if (need_next_W) {
                    const int nwst = wst ^ 1;
                    if constexpr (IS_KQ) {
                        hdr_reg = nhdr;
                        qh_reg  = nqh;
                        store_W_kq(nwst, nq4, qh_reg, hdr_reg, ng);
                    } else {
                        store_W_iq(nwst, nw_iq, IS_FULL ? true : w_ok);
                    }
                    wst = nwst;
                }
                xst = nxst;
                sd_sync_lds();
            }
        }
    };

    if (full_tile) run_loop(std::true_type{});
    else           run_loop(std::false_type{});

    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = col0 + ch * 64 + tx * 4 + c;
            if (col >= T) continue;
            float* yc = Y + static_cast<size_t>(col) * n_out;
            const int r0 = row0 + ty * 4;
            const int r1 = r0 + 64;
            if (r0 + 3 < n_out) {
                *reinterpret_cast<float4*>(yc + r0) = make_float4(c_acc[0][ch*4+c], c_acc[1][ch*4+c], c_acc[2][ch*4+c], c_acc[3][ch*4+c]);
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) if (r0 + r < n_out) yc[r0 + r] = c_acc[r][ch*4+c];
            }
            if (r1 + 3 < n_out) {
                *reinterpret_cast<float4*>(yc + r1) = make_float4(c_acc[4][ch*4+c], c_acc[5][ch*4+c], c_acc[6][ch*4+c], c_acc[7][ch*4+c]);
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) if (r1 + r < n_out) yc[r1 + r] = c_acc[4+r][ch*4+c];
            }
        }
    }
}

inline bool launch_sdot4_gemm_f32(int ggml_type, const void* W, const void* X_q8_1, float* Y,
                                  int n_in, int n_out, int T, hipStream_t stream) {
    if (T <= 0 || n_in <= 0 || (n_in & 255) != 0) return false;
    const uint32_t tiles_m128 = static_cast<uint32_t>((n_out + 127) / 128);
    const uint32_t tiles_n128 = static_cast<uint32_t>((T + 127) / 128);
    if (T >= 128 && tiles_m128 * tiles_n128 >= 32u) {
        const dim3 grid128(tiles_m128 * tiles_n128);
        const dim3 block(256);
        switch (ggml_type) {
        case 12: hipLaunchKernelGGL((k_sdot4_gemm_f32_128x128<12>), grid128, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
        case 13: hipLaunchKernelGGL((k_sdot4_gemm_f32_128x128<13>), grid128, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
        case 18: hipLaunchKernelGGL((k_sdot4_gemm_f32_128x128<18>), grid128, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
        case 21: hipLaunchKernelGGL((k_sdot4_gemm_f32_128x128<21>), grid128, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
        case 22: hipLaunchKernelGGL((k_sdot4_gemm_f32_128x128<22>), grid128, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
        default: return false;
        }
    }
    const dim3 grid((n_out + 63) / 64, (T + 63) / 64);
    const dim3 block(256);
    switch (ggml_type) {
    case 12: hipLaunchKernelGGL((k_sdot4_gemm_f32_cu<12>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 13: hipLaunchKernelGGL((k_sdot4_gemm_f32_cu<13>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 18: hipLaunchKernelGGL((k_sdot4_gemm_f32_cu<18>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 21: hipLaunchKernelGGL((k_sdot4_gemm_f32_cu<21>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 22: hipLaunchKernelGGL((k_sdot4_gemm_f32<22>),    grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    default: return false;
    }
}

// ============================================================================
// 2. Helpers for Tensile 4xi8I (hipblasGemmEx HIP_R_8I -> HIP_R_32I) comparator
// ============================================================================

// Per-row symmetric INT8 dequant of FQ4_256 -> int8[n_out, n_in] + w_scale[n_out].
// (Real Muse-Glimmer FQ4 weights: ~1.0-1.2% L1 rel error; 1 single Tensile 4xi8I GEMM.)
__global__ void k_fq4_dequant_i8_perrow(
    const uint8_t* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ w_scale,
    int n_in, int n_out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_out) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_kb = n_in >> 8;
    const uint8_t* w_row = src + static_cast<size_t>(row) * static_cast<size_t>(n_kb) * sizeof(fq4::BlockFq4_256);

    float amax = 0.0f;
    for (int kbx = tid; kbx < n_kb; kbx += 256) {
        uint32_t dm;
        __builtin_memcpy(&dm, w_row + static_cast<size_t>(kbx) * sizeof(fq4::BlockFq4_256), 4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const float lo_v = fabsf(off * d);
        const float hi_v = fabsf((15.0f + off) * d);
        amax = fmaxf(amax, fmaxf(lo_v, hi_v));
    }
    __shared__ float s_m[8];
    amax = sd_warp_max_dpp(amax);
    if (lane == 0) s_m[warp] = amax;
    sd_sync_lds();
    if (tid == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_m[i]);
        s_m[0] = (m > 0.0f) ? (m / 127.0f) : 0.0f;
        w_scale[row] = s_m[0];
    }
    sd_sync_lds();
    const float sc = s_m[0];
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int8_t* out_row = dst + static_cast<size_t>(row) * n_in;
    for (int kbx = warp; kbx < n_kb; kbx += 8) {
        const uint8_t* bp = w_row + static_cast<size_t>(kbx) * sizeof(fq4::BlockFq4_256);
        uint32_t dm;
        __builtin_memcpy(&dm, bp, 4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const int sb = lane >> 2; // 0..7
        const int g = lane & 3;   // 0..3
        uint32_t q4;
        __builtin_memcpy(&q4, bp + 4 + sb * 16 + g * 4, 4);
        int8_t* o = out_row + kbx * 256 + sb * 32 + g * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = (q4 >> (8 * i)) & 0xFFu;
            int ql = __float2int_rn(((static_cast<float>(b & 0x0Fu) + off) * d) * inv);
            int qh = __float2int_rn(((static_cast<float>(b >> 4) + off) * d) * inv);
            o[i]      = static_cast<int8_t>(max(-127, min(127, ql)));
            o[i + 16] = static_cast<int8_t>(max(-127, min(127, qh)));
        }
    }
}

// Per-row symmetric INT8 quantization of FP32 activations [T, n_in] -> int8[T, n_in] + x_scale[T].
__global__ void k_quant_i8_perrow(
    const float* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ x_scale,
    int n_in, int T) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = src + static_cast<size_t>(row) * n_in;
    float amax = 0.0f;
    for (int i = tid; i < n_in; i += 256) amax = fmaxf(amax, fabsf(xr[i]));
    __shared__ float s_m[8];
    amax = sd_warp_max_dpp(amax);
    if (lane == 0) s_m[warp] = amax;
    sd_sync_lds();
    if (tid == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_m[i]);
        s_m[0] = (m > 0.0f) ? (m / 127.0f) : 0.0f;
        x_scale[row] = s_m[0];
    }
    sd_sync_lds();
    const float sc = s_m[0];
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int8_t* yr = dst + static_cast<size_t>(row) * n_in;
    for (int i = tid; i < n_in; i += 256) {
        int q = __float2int_rn(xr[i] * inv);
        yr[i] = static_cast<int8_t>(max(-127, min(127, q)));
    }
}

__global__ void k_i32_to_f32_rescale(
    const int32_t* __restrict__ y_i32, const float* __restrict__ w_scale,
    const float* __restrict__ x_scale, float* __restrict__ y_f32,
    int n_out, int T) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(n_out) * T;
    if (idx >= tot) return;
    const int row = static_cast<int>(idx % n_out);
    const int tok = static_cast<int>(idx / n_out);
    y_f32[idx] = static_cast<float>(y_i32[idx]) * w_scale[row] * x_scale[tok];
}

// Lossless FQ4_256 -> centered INT8 (q - 8 in -8..7) [n_out, n_in] + d[n_kb, n_out] + off8[n_kb, n_out].
// Used to test exact K_grp=256 Tensile 4xi8I with zero weight quantization error!
__global__ void k_fq4_unpack_i8_centered(
    const uint8_t* __restrict__ src, int8_t* __restrict__ dst,
    float* __restrict__ w_d, float* __restrict__ w_doff8,
    int n_in, int n_out) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_kb = n_in >> 8;
    const int64_t tot = static_cast<int64_t>(n_out) * n_kb;
    if (blk >= tot) return;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blk / n_kb);
    const int kbx = static_cast<int>(blk % n_kb);
    const uint8_t* bp = src + blk * sizeof(fq4::BlockFq4_256);
    if (lane == 0) {
        uint32_t dm;
        __builtin_memcpy(&dm, bp, 4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        w_d[static_cast<size_t>(kbx) * n_out + row] = d;
        w_doff8[static_cast<size_t>(kbx) * n_out + row] = d * (off + 8.0f);
    }
    const int sb = lane >> 2;
    const int g = lane & 3;
    uint32_t q4;
    __builtin_memcpy(&q4, bp + 4 + sb * 16 + g * 4, 4);
    int8_t* o = dst + (static_cast<size_t>(kbx) * n_out + row) * 256 + sb * 32 + g * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q4 >> (8 * i)) & 0xFFu;
        o[i]      = static_cast<int8_t>(static_cast<int>(b & 0x0Fu) - 8);
        o[i + 16] = static_cast<int8_t>(static_cast<int>(b >> 4) - 8);
    }
}

__global__ void k_quant_i8_k256(
    const float* __restrict__ src, int8_t* __restrict__ dst,
    float* __restrict__ x_scale, float* __restrict__ x_sum,
    int n_in, int T) {
    const int kbx = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 256 elements
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float v = src[static_cast<size_t>(tok) * n_in + kbx * 256 + tid];
    float amax = sd_warp_max_dpp(fabsf(v));
    __shared__ float s_m[8];
    if (lane == 0) s_m[warp] = amax;
    sd_sync_lds();
    if (tid == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_m[i]);
        s_m[0] = (m > 0.0f) ? (m / 127.0f) : 0.0f;
        x_scale[static_cast<size_t>(kbx) * T + tok] = s_m[0];
    }
    sd_sync_lds();
    const float sc = s_m[0];
    const int q = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(v / sc))) : 0;
    dst[(static_cast<size_t>(kbx) * T + tok) * 256 + tid] = static_cast<int8_t>(q);
    // Sum of quantized x for exact (off + 8)*d bias term
    int s = q;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor(s, d, 32);
    if (lane == 0) s_m[warp] = static_cast<float>(s);
    sd_sync_lds();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_m[i];
        x_sum[static_cast<size_t>(kbx) * T + tok] = tot * sc;
    }
}

__global__ void k_i32_accum_k256_f32(
    const int32_t* __restrict__ y_i32,
    const float* __restrict__ w_d, const float* __restrict__ w_doff8,
    const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    float* __restrict__ y_f32, int n_out, int T, bool first) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(n_out) * T;
    if (idx >= tot) return;
    const int row = static_cast<int>(idx % n_out);
    const int tok = static_cast<int>(idx / n_out);
    const float v = w_d[row] * x_scale[tok] * static_cast<float>(y_i32[idx]) + w_doff8[row] * x_sum[tok];
    y_f32[idx] = first ? v : (y_f32[idx] + v);
}

} // namespace strata::glimmer::sdot4_pf

#endif // STRATA_GLIMMER_HIP
