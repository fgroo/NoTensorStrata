// engine/src/inkling2mini/hip/ink_hip_rdna2_gemm.hip.h
// Dense BF16 weight x fp32 activation GEMM for the cards without matrix cores (RDNA2, gfx103x): Y[M][N] = X[M][K] * W[N][K]^T (+ bias), fdot2 on fp16 pairs, fp32 accumulation.
// 64 x 64 output tile per 256-thread block, 4 x 4 per thread, BK = 32, 16-byte LDS reads, global loads of the next k tile in flight during the multiply. The old kernel
// (k_bf16_fdot2_tiled<16, 32>, 2 x 2 per thread, element-wise loads) read every weight once per 16 activation rows and spent one LDS read per fdot2: on a RX 6700 XT the
// attention projections of a 256-token prefill chunk ran at 1.3 TFLOPs.
// The sum of every output is accumulated in the same order as in the old kernel (k pairs 0, 1, 2, ... in sequence, fdot2 with fp32 accumulate), so the results are bit-identical.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "ink_hip_common.hip.h"

namespace strata::inkling2::hip {

// requires K % 32 == 0 (the caller checks); any M, N
__global__ void __launch_bounds__(256) k_bf16_fdot2_tiled64(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K) {
    constexpr int BK = 32, LDS_STRIDE = 40;   // halves per LDS row (80 B: 16-byte aligned, and 8 consecutive rows hit 8 different bank groups)
    __shared__ alignas(16) half_t sX[64 * LDS_STRIDE];
    __shared__ alignas(16) half_t sW[64 * LDS_STRIDE];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int m_blk = blockIdx.y * 64, n_blk = blockIdx.x * 64;

    // global -> register staging: X: 2 float4 per thread, W: 1 uint4 (8 bf16) per thread
    const int xr0 = tid >> 3, xc = (tid & 7) * 4;          // rows xr0 and xr0 + 32 of the X tile
    const int wr = tid >> 2, wc = (tid & 3) * 8;
    const bool xv0 = (m_blk + xr0) < M, xv1 = (m_blk + xr0 + 32) < M, wv = (n_blk + wr) < N;
    const float* xp0 = X + static_cast<size_t>(m_blk + xr0) * K + xc;
    const float* xp1 = X + static_cast<size_t>(m_blk + xr0 + 32) * K + xc;
    const uint16_t* wp = W + static_cast<size_t>(n_blk + wr) * K + wc;
    float4 gx0 = make_float4(0, 0, 0, 0), gx1 = gx0;
    uint4 gw = make_uint4(0, 0, 0, 0);
    if (xv0) gx0 = *reinterpret_cast<const float4*>(xp0);
    if (xv1) gx1 = *reinterpret_cast<const float4*>(xp1);
    if (wv) gw = *reinterpret_cast<const uint4*>(wp);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // registers -> LDS (fp32 -> fp16 for X, bf16 -> fp16 for W)
        *reinterpret_cast<uint2*>(&sX[xr0 * LDS_STRIDE + xc]) = make_uint2(h2_pack(gx0.x, gx0.y), h2_pack(gx0.z, gx0.w));
        *reinterpret_cast<uint2*>(&sX[(xr0 + 32) * LDS_STRIDE + xc]) = make_uint2(h2_pack(gx1.x, gx1.y), h2_pack(gx1.z, gx1.w));
        *reinterpret_cast<uint4*>(&sW[wr * LDS_STRIDE + wc]) = make_uint4(
            h2_pack(bf16_to_f32(static_cast<uint16_t>(gw.x & 0xFFFFu)), bf16_to_f32(static_cast<uint16_t>(gw.x >> 16))),
            h2_pack(bf16_to_f32(static_cast<uint16_t>(gw.y & 0xFFFFu)), bf16_to_f32(static_cast<uint16_t>(gw.y >> 16))),
            h2_pack(bf16_to_f32(static_cast<uint16_t>(gw.z & 0xFFFFu)), bf16_to_f32(static_cast<uint16_t>(gw.z >> 16))),
            h2_pack(bf16_to_f32(static_cast<uint16_t>(gw.w & 0xFFFFu)), bf16_to_f32(static_cast<uint16_t>(gw.w >> 16))));
        __syncthreads();
        // the next tile's global loads, in flight while this tile is multiplied
        if (k0 + BK < K) {
            if (xv0) gx0 = *reinterpret_cast<const float4*>(xp0 + k0 + BK);
            if (xv1) gx1 = *reinterpret_cast<const float4*>(xp1 + k0 + BK);
            if (wv) gw = *reinterpret_cast<const uint4*>(wp + k0 + BK);
        }
#pragma unroll
        for (int q = 0; q < BK / 8; ++q) {
            uint4 xa[4], wa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xa[i] = *reinterpret_cast<const uint4*>(&sX[(ty + 16 * i) * LDS_STRIDE + q * 8]);
#pragma unroll
            for (int j = 0; j < 4; ++j) wa[j] = *reinterpret_cast<const uint4*>(&sW[(tx + 16 * j) * LDS_STRIDE + q * 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float d = acc[i][j];
                    d = fdot2_f32(xa[i].x, wa[j].x, d);
                    d = fdot2_f32(xa[i].y, wa[j].y, d);
                    d = fdot2_f32(xa[i].z, wa[j].z, d);
                    d = fdot2_f32(xa[i].w, wa[j].w, d);
                    acc[i][j] = d;
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m_blk + ty + 16 * i;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n_blk + tx + 16 * j;
                if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j] + (bias ? bias[gn] : 0.0f);
            }
        }
    }
}

// 64x64 RDNA2 FP32->FP16 fdot2 tiled GEMM (requires K % 32 == 0 and 16-byte aligned W, X).
__global__ void __launch_bounds__(256) k_f32_fdot2_tiled64(
    const float* __restrict__ W,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K) {
    constexpr int BK = 32, LDS_STRIDE = 40;
    __shared__ alignas(16) half_t sX[64 * LDS_STRIDE];
    __shared__ alignas(16) half_t sW[64 * LDS_STRIDE];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int m_blk = blockIdx.y * 64, n_blk = blockIdx.x * 64;

    const int r0 = tid >> 3, c4 = (tid & 7) * 4;
    const bool xv0 = (m_blk + r0) < M, xv1 = (m_blk + r0 + 32) < M;
    const bool wv0 = (n_blk + r0) < N, wv1 = (n_blk + r0 + 32) < N;
    const float* xp0 = X + static_cast<size_t>(m_blk + r0) * K + c4;
    const float* xp1 = X + static_cast<size_t>(m_blk + r0 + 32) * K + c4;
    const float* wp0 = W + static_cast<size_t>(n_blk + r0) * K + c4;
    const float* wp1 = W + static_cast<size_t>(n_blk + r0 + 32) * K + c4;

    float4 gx0 = xv0 ? *reinterpret_cast<const float4*>(xp0) : make_float4(0, 0, 0, 0);
    float4 gx1 = xv1 ? *reinterpret_cast<const float4*>(xp1) : make_float4(0, 0, 0, 0);
    float4 gw0 = wv0 ? *reinterpret_cast<const float4*>(wp0) : make_float4(0, 0, 0, 0);
    float4 gw1 = wv1 ? *reinterpret_cast<const float4*>(wp1) : make_float4(0, 0, 0, 0);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        *reinterpret_cast<uint2*>(&sX[r0 * LDS_STRIDE + c4]) = make_uint2(h2_pack(gx0.x, gx0.y), h2_pack(gx0.z, gx0.w));
        *reinterpret_cast<uint2*>(&sX[(r0 + 32) * LDS_STRIDE + c4]) = make_uint2(h2_pack(gx1.x, gx1.y), h2_pack(gx1.z, gx1.w));
        *reinterpret_cast<uint2*>(&sW[r0 * LDS_STRIDE + c4]) = make_uint2(h2_pack(gw0.x, gw0.y), h2_pack(gw0.z, gw0.w));
        *reinterpret_cast<uint2*>(&sW[(r0 + 32) * LDS_STRIDE + c4]) = make_uint2(h2_pack(gw1.x, gw1.y), h2_pack(gw1.z, gw1.w));
        __syncthreads();

        if (k0 + BK < K) {
            if (xv0) gx0 = *reinterpret_cast<const float4*>(xp0 + k0 + BK);
            if (xv1) gx1 = *reinterpret_cast<const float4*>(xp1 + k0 + BK);
            if (wv0) gw0 = *reinterpret_cast<const float4*>(wp0 + k0 + BK);
            if (wv1) gw1 = *reinterpret_cast<const float4*>(wp1 + k0 + BK);
        }

#pragma unroll
        for (int q = 0; q < BK / 8; ++q) {
            uint4 xa[4], wa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xa[i] = *reinterpret_cast<const uint4*>(&sX[(ty + 16 * i) * LDS_STRIDE + q * 8]);
#pragma unroll
            for (int j = 0; j < 4; ++j) wa[j] = *reinterpret_cast<const uint4*>(&sW[(tx + 16 * j) * LDS_STRIDE + q * 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float d = acc[i][j];
                    d = fdot2_f32(xa[i].x, wa[j].x, d);
                    d = fdot2_f32(xa[i].y, wa[j].y, d);
                    d = fdot2_f32(xa[i].z, wa[j].z, d);
                    d = fdot2_f32(xa[i].w, wa[j].w, d);
                    acc[i][j] = d;
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m_blk + ty + 16 * i;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n_blk + tx + 16 * j;
                if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j] + (bias ? bias[gn] : 0.0f);
            }
        }
    }
}

// 64x64 RDNA2 Wave32 sdot4 tiled SF4 GEMM (requires K % 32 == 0).
__global__ void __launch_bounds__(256) k_sf4_sdot4_tiled64(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    float outer_scale,
    const half_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    // 2x16-element blocks per K-tile: 128 threads quantize X[64, 32] while 128 threads unpack W[64, 32].
    __shared__ alignas(16) int sXq[64 * 2 * 4];
    __shared__ alignas(16) int sWq[64 * 2 * 4];
    __shared__ float sXd[64 * 2];
    __shared__ float sWs[64 * 2];

    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int m_blk = blockIdx.y * 64, n_blk = blockIdx.x * 64;
    const float half_outer = 0.5f * outer_scale;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int nblk16 = K >> 4;
    const int nblk32 = K >> 5;
    for (int gb32 = 0; gb32 < nblk32; ++gb32) {
        if (tid < 128) {
            const int r = tid & 63;
            const int b2 = tid >> 6;
            const int gb = (gb32 << 1) + b2;
            const int gm = m_blk + r;
            const int slot = r * 2 + b2;
            if (gm < M) {
                const int k0 = gb << 4;
                const uint4 u0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k0);
                const uint4 u1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k0 + 8);
                float xf[16];
                h2_unpack(u0.x, xf[0], xf[1]);   h2_unpack(u0.y, xf[2], xf[3]);
                h2_unpack(u0.z, xf[4], xf[5]);   h2_unpack(u0.w, xf[6], xf[7]);
                h2_unpack(u1.x, xf[8], xf[9]);   h2_unpack(u1.y, xf[10], xf[11]);
                h2_unpack(u1.z, xf[12], xf[13]); h2_unpack(u1.w, xf[14], xf[15]);
                float am = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(xf[i]));
                const float d = am * (1.0f / 127.0f);
                const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
                int4 p4;
                p4.x = pack4_i8(clamp_i8(xf[0] * inv), clamp_i8(xf[1] * inv), clamp_i8(xf[2] * inv), clamp_i8(xf[3] * inv));
                p4.y = pack4_i8(clamp_i8(xf[4] * inv), clamp_i8(xf[5] * inv), clamp_i8(xf[6] * inv), clamp_i8(xf[7] * inv));
                p4.z = pack4_i8(clamp_i8(xf[8] * inv), clamp_i8(xf[9] * inv), clamp_i8(xf[10] * inv), clamp_i8(xf[11] * inv));
                p4.w = pack4_i8(clamp_i8(xf[12] * inv), clamp_i8(xf[13] * inv), clamp_i8(xf[14] * inv), clamp_i8(xf[15] * inv));
                *reinterpret_cast<int4*>(&sXq[slot * 4]) = p4;
                sXd[slot] = d;
            } else {
                *reinterpret_cast<int4*>(&sXq[slot * 4]) = make_int4(0, 0, 0, 0);
                sXd[slot] = 0.0f;
            }
        } else {
            const int t = tid - 128;
            const int r = t & 63;
            const int b2 = t >> 6;
            const int gb = (gb32 << 1) + b2;
            const int gn = n_blk + r;
            const int slot = r * 2 + b2;
            if (gn < N) {
                sWs[slot] = e4m3fn_to_f32(scales[static_cast<size_t>(gn) * nblk16 + gb]) * half_outer;
                const uint2 raw = *reinterpret_cast<const uint2*>(packed + static_cast<size_t>(gn) * (K >> 1) + gb * 8);
                int4 p4;
                p4.x = pack4_i8(sf4_e2m1_i8_x2(raw.x & 15u), sf4_e2m1_i8_x2((raw.x >> 4) & 15u),
                                sf4_e2m1_i8_x2((raw.x >> 8) & 15u), sf4_e2m1_i8_x2((raw.x >> 12) & 15u));
                p4.y = pack4_i8(sf4_e2m1_i8_x2((raw.x >> 16) & 15u), sf4_e2m1_i8_x2((raw.x >> 20) & 15u),
                                sf4_e2m1_i8_x2((raw.x >> 24) & 15u), sf4_e2m1_i8_x2((raw.x >> 28) & 15u));
                p4.z = pack4_i8(sf4_e2m1_i8_x2(raw.y & 15u), sf4_e2m1_i8_x2((raw.y >> 4) & 15u),
                                sf4_e2m1_i8_x2((raw.y >> 8) & 15u), sf4_e2m1_i8_x2((raw.y >> 12) & 15u));
                p4.w = pack4_i8(sf4_e2m1_i8_x2((raw.y >> 16) & 15u), sf4_e2m1_i8_x2((raw.y >> 20) & 15u),
                                sf4_e2m1_i8_x2((raw.y >> 24) & 15u), sf4_e2m1_i8_x2((raw.y >> 28) & 15u));
                *reinterpret_cast<int4*>(&sWq[slot * 4]) = p4;
            } else {
                *reinterpret_cast<int4*>(&sWq[slot * 4]) = make_int4(0, 0, 0, 0);
                sWs[slot] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int b2 = 0; b2 < 2; ++b2) {
            int4 ax[4], bw[4];
            float xd[4], ws[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int slot = (ty + 16 * i) * 2 + b2;
                ax[i] = *reinterpret_cast<const int4*>(&sXq[slot * 4]);
                xd[i] = sXd[slot];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int slot = (tx + 16 * j) * 2 + b2;
                bw[j] = *reinterpret_cast<const int4*>(&sWq[slot * 4]);
                ws[j] = sWs[slot];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int idot = 0;
                    idot = sdot4_i32(ax[i].x, bw[j].x, idot);
                    idot = sdot4_i32(ax[i].y, bw[j].y, idot);
                    idot = sdot4_i32(ax[i].z, bw[j].z, idot);
                    idot = sdot4_i32(ax[i].w, bw[j].w, idot);
                    acc[i][j] = fmaf(static_cast<float>(idot), xd[i] * ws[j], acc[i][j]);
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m_blk + ty + 16 * i;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n_blk + tx + 16 * j;
                if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j];
            }
        }
    }
}

// 64x64 RDNA2 fdot2 tiled MX8 GEMM (requires K % 32 == 0).
__global__ void __launch_bounds__(256) k_mx8_fdot2_tiled64(
    const uint8_t* __restrict__ weights,
    const uint8_t* __restrict__ scales,
    const half_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    constexpr int BK = 32, LDS_STRIDE = 40;
    __shared__ alignas(16) half_t sX[64 * LDS_STRIDE];
    __shared__ alignas(16) half_t sW[64 * LDS_STRIDE];
    __shared__ half_t s_e4m3[256];

    const int tid = threadIdx.x;
    s_e4m3[tid] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(tid)));
    __syncthreads();

    const int tx = tid & 15, ty = tid >> 4;
    const int m_blk = blockIdx.y * 64, n_blk = blockIdx.x * 64;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int row = tid >> 2;
    const int col8 = (tid & 3) * 8;
    const int gm_ld = m_blk + row;
    const int gn_ld = n_blk + row;
    const int nblk32 = K >> 5;
    for (int gb = 0; gb < nblk32; ++gb) {
        const int k0 = gb << 5;
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (gm_ld < M) {
            xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm_ld) * K + k0 + col8);
        }
        *reinterpret_cast<uint4*>(&sX[row * LDS_STRIDE + col8]) = xv;

        if (gn_ld < N) {
            const uint32_t sc2 = h2_splat(ue8m0_to_f32(scales[static_cast<size_t>(gn_ld) * nblk32 + gb]));
            const uint2 wb2 = *reinterpret_cast<const uint2*>(weights + static_cast<size_t>(gn_ld) * K + k0 + col8);
            uint32_t o[4];
            {
                const hv2 h0 = {s_e4m3[wb2.x & 0xFFu], s_e4m3[(wb2.x >> 8) & 0xFFu]};
                const hv2 h1 = {s_e4m3[(wb2.x >> 16) & 0xFFu], s_e4m3[(wb2.x >> 24) & 0xFFu]};
                const hv2 h2 = {s_e4m3[wb2.y & 0xFFu], s_e4m3[(wb2.y >> 8) & 0xFFu]};
                const hv2 h3 = {s_e4m3[(wb2.y >> 16) & 0xFFu], s_e4m3[(wb2.y >> 24) & 0xFFu]};
                o[0] = h2_mul(__builtin_bit_cast(uint32_t, h0), sc2);
                o[1] = h2_mul(__builtin_bit_cast(uint32_t, h1), sc2);
                o[2] = h2_mul(__builtin_bit_cast(uint32_t, h2), sc2);
                o[3] = h2_mul(__builtin_bit_cast(uint32_t, h3), sc2);
            }
            *reinterpret_cast<uint4*>(&sW[row * LDS_STRIDE + col8]) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            *reinterpret_cast<uint4*>(&sW[row * LDS_STRIDE + col8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#pragma unroll
        for (int q = 0; q < BK / 8; ++q) {
            uint4 xa[4], wa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xa[i] = *reinterpret_cast<const uint4*>(&sX[(ty + 16 * i) * LDS_STRIDE + q * 8]);
#pragma unroll
            for (int j = 0; j < 4; ++j) wa[j] = *reinterpret_cast<const uint4*>(&sW[(tx + 16 * j) * LDS_STRIDE + q * 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float d = acc[i][j];
                    d = fdot2_f32(xa[i].x, wa[j].x, d);
                    d = fdot2_f32(xa[i].y, wa[j].y, d);
                    d = fdot2_f32(xa[i].z, wa[j].z, d);
                    d = fdot2_f32(xa[i].w, wa[j].w, d);
                    acc[i][j] = d;
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m_blk + ty + 16 * i;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n_blk + tx + 16 * j;
                if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j];
            }
        }
    }
}

}  // namespace strata::inkling2::hip
