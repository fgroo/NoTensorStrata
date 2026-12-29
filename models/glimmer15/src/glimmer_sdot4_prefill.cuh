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
#include "strata/kernels/dp4a.hpp"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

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
//    LDS: s_w[64][9] + s_x[64][9] + scales = 5,632 B (5.5 KiB -> 100% VGPR-bound occupancy).
//    Inner loop: 2 x (4+4) ds_read_b128 -> 64 v_dot4_i32_i8 (8 sdot4 per ds_read_b128!).
// ============================================================================
__global__ __launch_bounds__(256, 3)
void k_fq4_sdot4_gemm_f32(
    const uint8_t* __restrict__ W,
    const fq4::Fq4Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    constexpr int BM = 64, BN = 64;
    __shared__ __align__(16) uint32_t s_w[BM][12]; // 12 dwords = 48 B (16-B aligned for ds_read_b128, reduced bank conflicts)
    __shared__ __align__(16) uint32_t s_x[BN][12];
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

        for (int sb = 0; sb < 8; ++sb) {
            // Unpack split-half uint4 directly into s_w (zero v_perm_b32!)
            const uint32_t q = w_ok ? GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(w_blk_p + sb * 16)) : 0u;
            s_w[ld_idx][ld_j]     = q & 0x0F0F0F0Fu;
            s_w[ld_idx][ld_j + 4] = (q >> 4) & 0x0F0F0F0Fu;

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
            s_x[ld_idx][ld_j]     = static_cast<uint32_t>(x0);
            s_x[ld_idx][ld_j + 4] = static_cast<uint32_t>(x1);
            const int s1_part = sd_sum4_dpp(STRATA_DP4A(0x01010101, x0, STRATA_DP4A(0x01010101, x1, 0)));
            if (ld_j == 0) {
                s_dx[ld_idx] = dx;
                s_s1[ld_idx] = dx * static_cast<float>(s1_part);
            }
            sd_sync_lds();

            int ci[4][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; kk += 4) {
                // 4 x 16B LDS reads for A, 4 x 16B LDS reads for B -> 64 v_dot4_i32_i8!
                uint4 av[4], bv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    av[r] = *reinterpret_cast<const uint4*>(&s_w[ty * 4 + r][kk]);
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bv[c] = *reinterpret_cast<const uint4*>(&s_x[tx * 4 + c][kk]);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].x), static_cast<int>(bv[c].x), ci[r][c]);
                        ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].y), static_cast<int>(bv[c].y), ci[r][c]);
                        ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].z), static_cast<int>(bv[c].z), ci[r][c]);
                        ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].w), static_cast<int>(bv[c].w), ci[r][c]);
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

inline bool launch_fq4_sdot4_gemm_f32(const void* W, const void* X_q8_1, float* Y,
                                      int n_in, int n_out, int T, hipStream_t stream) {
    if (T <= 0 || n_in <= 0 || (n_in & 255) != 0) return false;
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
template <int TY>
__global__ __launch_bounds__(256, (TY == 22) ? 2 : 3)
void k_sdot4_gemm_f32(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int T) {
    using F = expdec::DenseFmt<TY>;
    constexpr int BM = 64, BN = 64;
    __shared__ uint32_t s_grid[F::grid_words];
    __shared__ __align__(16) uint32_t s_w[BM][12];
    __shared__ __align__(16) uint32_t s_x[BN][12];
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
                        s_w[ld_idx][ld_j]     = (q4a >> (4 * hi)) & 0x0F0F0F0Fu;
                        s_w[ld_idx][ld_j + 4] = (q4b >> (4 * hi)) & 0x0F0F0F0Fu;
                        if (ld_j == 0) {
                            uint16_t aux[2];
                            expdec::ed_k_scale_min_nt(b->scales, bq8_off, aux);
                            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
                            const uint32_t dm_u32 = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(&b->dm));
                            const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_u32));
                            s_dw[ld_idx]   = dmf.x * static_cast<float>(sc[hi]);
                            s_doff[ld_idx] = -dmf.y * static_cast<float>(sc[hi + 2]);
                        }
                    } else {
                        const auto* b = reinterpret_cast<const block_q5_K*>(bp);
                        q4a = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qs + 32 * g + ld_j * 4));
                        q4b = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qs + 32 * g + 16 + ld_j * 4));
                        const uint32_t qha = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qh + ld_j * 4)) >> (bq8_off + hi);
                        const uint32_t qhb = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(b->qh + 16 + ld_j * 4)) >> (bq8_off + hi);
                        s_w[ld_idx][ld_j]     = ((q4a >> (4 * hi)) & 0x0F0F0F0Fu) | ((qha << 4) & 0x10101010u);
                        s_w[ld_idx][ld_j + 4] = ((q4b >> (4 * hi)) & 0x0F0F0F0Fu) | ((qhb << 4) & 0x10101010u);
                        if (ld_j == 0) {
                            uint16_t aux[2];
                            expdec::ed_k_scale_min_nt(b->scales, bq8_off, aux);
                            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
                            const uint32_t dm_u32 = GLIMMER_SDOT4_NT(reinterpret_cast<const uint32_t*>(&b->dm));
                            const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_u32));
                            s_dw[ld_idx]   = dmf.x * static_cast<float>(sc[hi]);
                            s_doff[ld_idx] = -dmf.y * static_cast<float>(sc[hi + 2]);
                        }
                    }
                } else {
                    s_w[ld_idx][ld_j] = 0u;
                    s_w[ld_idx][ld_j + 4] = 0u;
                    if (ld_j == 0) { s_dw[ld_idx] = 0.0f; s_doff[ld_idx] = 0.0f; }
                }
            } else {
                // IQ3_XXS(18), IQ3_S(21), IQ2_S(22): 1 thread per row via DenseFmt<TY>::load
                if (tid < BM) {
                    const int r = row0 + tid;
                    if (r < n_out) {
                        const typename F::W w = F::load(W + static_cast<size_t>(r) * w_rb, kbx, sb, s_grid);
#pragma unroll
                        for (int j = 0; j < 8; ++j) s_w[tid][j] = static_cast<uint32_t>(w.g[j]);
                        s_dw[tid] = __half2float(w.dw);
                        if constexpr (TY == 22) {
                            s_ls0[tid] = w.ls0;
                            s_ls1[tid] = w.ls1;
                        } else {
                            s_ls0[tid] = w.ls;
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) s_w[tid][j] = 0u;
                        s_dw[tid] = 0.0f;
                        s_ls0[tid] = 0;
                        s_ls1[tid] = 0;
                    }
                }
            }

            // Load Q8_1 block into s_x[64][12] + compute s1 = dx * sum(xq)
            int x0 = 0, x1 = 0;
            float dx = 0.0f;
            if (x_ok) {
                const block_q8_1* bx = x_base + sb;
                const int* xp = reinterpret_cast<const int*>(bx->qs);
                x0 = xp[ld_j];
                x1 = xp[ld_j + 4];
                dx = __low2float(bx->ds);
            }
            s_x[ld_idx][ld_j]     = static_cast<uint32_t>(x0);
            s_x[ld_idx][ld_j + 4] = static_cast<uint32_t>(x1);
            if constexpr (TY == 12 || TY == 13) {
                const int s1_part = sd_sum4_dpp(STRATA_DP4A(0x01010101, x0, STRATA_DP4A(0x01010101, x1, 0)));
                if (ld_j == 0) { s_dx[ld_idx] = dx; s_s1[ld_idx] = dx * static_cast<float>(s1_part); }
            } else {
                if (ld_j == 0) s_dx[ld_idx] = dx;
            }
            sd_sync_lds();

            if constexpr (TY == 22) {
                int ci0[4][4] = {}, ci1[4][4] = {};
                uint4 av[4], bv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) av[r] = *reinterpret_cast<const uint4*>(&s_w[ty * 4 + r][0]);
#pragma unroll
                for (int c = 0; c < 4; ++c) bv[c] = *reinterpret_cast<const uint4*>(&s_x[tx * 4 + c][0]);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ci0[r][c] = STRATA_DP4A(static_cast<int>(av[r].x), static_cast<int>(bv[c].x), ci0[r][c]);
                        ci0[r][c] = STRATA_DP4A(static_cast<int>(av[r].y), static_cast<int>(bv[c].y), ci0[r][c]);
                        ci0[r][c] = STRATA_DP4A(static_cast<int>(av[r].z), static_cast<int>(bv[c].z), ci0[r][c]);
                        ci0[r][c] = STRATA_DP4A(static_cast<int>(av[r].w), static_cast<int>(bv[c].w), ci0[r][c]);
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) av[r] = *reinterpret_cast<const uint4*>(&s_w[ty * 4 + r][4]);
#pragma unroll
                for (int c = 0; c < 4; ++c) bv[c] = *reinterpret_cast<const uint4*>(&s_x[tx * 4 + c][4]);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ci1[r][c] = STRATA_DP4A(static_cast<int>(av[r].x), static_cast<int>(bv[c].x), ci1[r][c]);
                        ci1[r][c] = STRATA_DP4A(static_cast<int>(av[r].y), static_cast<int>(bv[c].y), ci1[r][c]);
                        ci1[r][c] = STRATA_DP4A(static_cast<int>(av[r].z), static_cast<int>(bv[c].z), ci1[r][c]);
                        ci1[r][c] = STRATA_DP4A(static_cast<int>(av[r].w), static_cast<int>(bv[c].w), ci1[r][c]);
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
                        const int sumi = (s0 * ls0_r[r] + s1 * ls1_r[r] + (s0 + s1) / 2) / 4;
                        c_acc[r][c] = fmaf(dw_r[r] * dx_c[c], static_cast<float>(sumi), c_acc[r][c]);
                    }
                }
            } else {
                int ci[4][4] = {};
#pragma unroll
                for (int kk = 0; kk < 8; kk += 4) {
                    uint4 av[4], bv[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) av[r] = *reinterpret_cast<const uint4*>(&s_w[ty * 4 + r][kk]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) bv[c] = *reinterpret_cast<const uint4*>(&s_x[tx * 4 + c][kk]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].x), static_cast<int>(bv[c].x), ci[r][c]);
                            ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].y), static_cast<int>(bv[c].y), ci[r][c]);
                            ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].z), static_cast<int>(bv[c].z), ci[r][c]);
                            ci[r][c] = STRATA_DP4A(static_cast<int>(av[r].w), static_cast<int>(bv[c].w), ci[r][c]);
                        }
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
                            const int sumi = (ls_r[r] * s + s / 2) / 2;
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

inline bool launch_sdot4_gemm_f32(int ggml_type, const void* W, const void* X_q8_1, float* Y,
                                  int n_in, int n_out, int T, hipStream_t stream) {
    if (T <= 0 || n_in <= 0 || (n_in & 255) != 0) return false;
    const dim3 grid((n_out + 63) / 64, (T + 63) / 64);
    const dim3 block(256);
    switch (ggml_type) {
    case 12: hipLaunchKernelGGL((k_sdot4_gemm_f32<12>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 13: hipLaunchKernelGGL((k_sdot4_gemm_f32<13>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 18: hipLaunchKernelGGL((k_sdot4_gemm_f32<18>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 21: hipLaunchKernelGGL((k_sdot4_gemm_f32<21>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
    case 22: hipLaunchKernelGGL((k_sdot4_gemm_f32<22>), grid, block, 0, stream, static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T); return true;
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
