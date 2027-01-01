// ncx_hip_trunk.cuh - AMD (RDNA3 / RDNA3.5 / RDNA4) trunk GEMV and its microbench ("ncx gbench"). Included by nemochonk_kernels.cu after ncx_sm86_trunk.cuh.
//
// The trunk matrices are int8 [N][K] with one float scale per 64 weights and are stored FWHT-rotated, so the activation gets the
// 128-block Walsh-Hadamard transform first (optionally the clamped relu^2 before it). Single-token decode reads every byte once: the
// kernel is a streaming read and must reach the card's memory bandwidth. Design points:
//   * every weight load of the warp's rows is issued before the activation prologue (the loads hide its latency);
//   * RW rows per warp: more bytes in flight per wave and the activation prologue is paid once for 8 * RW rows;
//   * the activation is quantised in the prologue to 16-bit (two int8 planes) or int8 and the dot runs on v_dot4 (sudot4 on gfx11 / gfx12,
//     sdot4 on gfx103x through hip_compat __dp4a): 4 MACs per instruction instead of a convert + FMA per weight.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace hipq {

template <int KT, int RW, bool X16, bool ACT, typename OutT>
__global__ void __launch_bounds__(256, 4) k_gemv_q8h(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N,
                                                     int fwht, float clamp_scale, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
    __shared__ __align__(16) int8_t xh[K];
    __shared__ __align__(16) int8_t xl[X16 ? K : 16];
    __shared__ float xsc[NCH];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if defined(STRATA_USE_HIP) && STRATA_L3_GFX10
    const int row0 = __builtin_amdgcn_readfirstlane((int)(blockIdx.x * 8 + warp) * RW);
    strata::quant::buf_rsrc_t w_desc[RW];
#else
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    const int8_t* qr[RW];
#endif
    const float* sr[RW];
    uint4 qq[2][RW];
    float e[2][RW];
    const uint32_t lane16 = (uint32_t)(lane * 16);
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
#if defined(STRATA_USE_HIP) && STRATA_L3_GFX10
        const int row = __builtin_amdgcn_readfirstlane(min(row0 + r, N - 1));
        w_desc[r] = strata::quant::make_mubuf_desc(q + (size_t)row * K, (uint32_t)K);
        sr[r] = sc + (size_t)row * (K >> 6);
        qq[0][r] = strata::quant::buffer_load_x4<strata::quant::MubufCache::Slc>(w_desc[r], lane16);
#else
        const int row = min(row0 + r, N - 1);
        qr[r] = q + (size_t)row * K;
        sr[r] = sc + (size_t)row * (K >> 6);
        qq[0][r] = nemochonk_ldcs_u4(reinterpret_cast<const uint4*>(qr[r] + lane16));
#endif
        e[0][r] = sr[r][lane16 >> 6];
    }
    for (int ch = warp; ch < NCH; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + ch * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(xl + ch * 128 + lane * 4) = wl;
        if (lane == 0) xsc[ch] = s;
    }
    __syncthreads();
    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.f;
    #pragma unroll 1
    for (int c = 0; c < NC; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        if (c + 1 < NC) {
            const uint32_t nbase = (uint32_t)((c + 1) * 512) + lane16;
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
#if defined(STRATA_USE_HIP) && STRATA_L3_GFX10
                qq[nxt][r] = strata::quant::buffer_load_x4<strata::quant::MubufCache::Slc>(w_desc[r], nbase);
#else
                qq[nxt][r] = nemochonk_ldcs_u4(reinterpret_cast<const uint4*>(qr[r] + nbase));
#endif
                e[nxt][r] = sr[r][nbase >> 6];
            }
        }
        const int base = c * 512 + lane * 16;
        const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
        uint4 l4 = make_uint4(0, 0, 0, 0);
        if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(xl + base);
        const float s = xsc[base >> 7];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            int sh = __dp4a((int)qq[cur][r].x, (int)h4.x, 0x4B400000);
            sh = __dp4a((int)qq[cur][r].y, (int)h4.y, sh);
            sh = __dp4a((int)qq[cur][r].z, (int)h4.z, sh);
            sh = __dp4a((int)qq[cur][r].w, (int)h4.w, sh);
            float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
            if constexpr (X16) {
                int sl = __dp4a((int)qq[cur][r].x, (int)l4.x, 0x4B400000);
                sl = __dp4a((int)qq[cur][r].y, (int)l4.y, sl);
                sl = __dp4a((int)qq[cur][r].z, (int)l4.z, sl);
                sl = __dp4a((int)qq[cur][r].w, (int)l4.w, sl);
                fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
            }
            acc[r] = fmaf(e[cur][r] * s, fv, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && row0 + r < N) y[row0 + r] = cvt_out<OutT>(a);
    }
}

template <int KT, int RW, bool X16, bool ACT, typename OutT>
static void launch_h_inst(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, bool fwht, float cs, OutT* y, cudaStream_t st) {
    if constexpr (!(KT >= 6144 && RW > 2)) {
        k_gemv_q8h<KT, RW, X16, ACT, OutT><<<dim3((N + 8 * RW - 1) / (8 * RW)), 256, 0, st>>>(q, sc, x, N, fwht ? 1 : 0, cs, y);
    }
}
template <int RW, bool X16, bool ACT, typename OutT>
static void launch_h_k(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    switch (K) {
        case 1536: launch_h_inst<1536, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 3072: launch_h_inst<3072, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 4096: launch_h_inst<4096, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 6144: launch_h_inst<6144, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        default: break;
    }
}
// rw: rows per warp (1, 2, 4); x16: 16-bit activation planes
template <bool ACT, typename OutT>
static void launch_h(int rw, bool x16, const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    // On RDNA2, K=6144 RW=4 overflows 256 VGPRs (66/27 spills, 268/112 B scratch); clamp to RW=2 for K>=6144.
    if (K >= 6144 && rw > 2) rw = 2;
    if (x16) {
        if (rw >= 4) launch_h_k<4, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    } else {
        if (rw >= 4) launch_h_k<4, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    }
}


// ------------------------------------------------------------------------------------------------
// Single-launch RDNA2 MXFP4 (DC_MX) M=1 trunk decode GEMV (fused LDS x quantize + 2-stage
// software-pipelined buffer_load_x4<Slc> / ldcs_u2 + RW=2 rows/warp + CU_MODE).
// Eliminates ~150 separate k_dm_prep launches/token and global xh/xl L2 traffic; each lane owns
// a full 32-weight MXFP4 block (16 B uint4 + 1 UE8M0 scale byte, zero duplicate scale reads) for
// K % 1024 == 0 (3072, 4096, 6144, 12288), or 16 weights/lane (uint2) for K == 1536.
// ------------------------------------------------------------------------------------------------
template <int KT, int RW, bool X16, bool ACT, typename OutT>
STRATA_RDNA2_CU_MODE __global__ void __launch_bounds__(256, 4) k_gemv_mxh(
    const uint8_t* __restrict__ raw, const uint8_t* __restrict__ hi,
    const __nv_bfloat16* __restrict__ x, int N, int fwht, float clamp_scale, OutT* __restrict__ y) {
    constexpr int K = KT;
    constexpr int NCH = K / 128;
    constexpr bool WIDE32 = ((K % 1024) == 0);
    constexpr int STEP_W = WIDE32 ? 1024 : 512;
    constexpr int NC = K / STEP_W;
    __shared__ __align__(16) int8_t xh[K];
    __shared__ __align__(16) int8_t xl[X16 ? K : 16];
    __shared__ float xsc[NCH];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if defined(STRATA_USE_HIP) && STRATA_L3_GFX10
    const int row0 = __builtin_amdgcn_readfirstlane((int)(blockIdx.x * 8 + warp) * RW);
    strata::quant::buf_rsrc_t w_desc[RW];
#else
    const int row0 = (blockIdx.x * 8 + warp) * RW;
#endif
    const uint8_t* rr_raw[RW];
    const uint8_t* rr_hi[RW];
    uint4 q4_w[2][WIDE32 ? RW : 1];
    uint2 q2_w[2][WIDE32 ? 1 : RW];
    float e[2][RW];

    const uint32_t lane_b = WIDE32 ? (uint32_t)(lane * 16) : (uint32_t)(lane * 8);
    const uint32_t lane_s = WIDE32 ? (uint32_t)lane : (uint32_t)(lane >> 1);
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
#if defined(STRATA_USE_HIP) && STRATA_L3_GFX10
        const int row = __builtin_amdgcn_readfirstlane(min(row0 + r, N - 1));
        rr_raw[r] = raw + (size_t)row * (K >> 1);
        rr_hi[r] = hi + (size_t)row * (K >> 5);
        w_desc[r] = strata::quant::make_mubuf_desc(rr_raw[r], (uint32_t)(K >> 1));
        if constexpr (WIDE32) {
            q4_w[0][r] = strata::quant::buffer_load_x4<strata::quant::MubufCache::Slc>(w_desc[r], lane_b);
        } else {
            q2_w[0][r] = qsub::ldcs_u2(reinterpret_cast<const uint2*>(rr_raw[r] + lane_b));
        }
#else
        const int row = min(row0 + r, N - 1);
        rr_raw[r] = raw + (size_t)row * (K >> 1);
        rr_hi[r] = hi + (size_t)row * (K >> 5);
        if constexpr (WIDE32) {
            q4_w[0][r] = nemochonk_ldcs_u4(reinterpret_cast<const uint4*>(rr_raw[r] + lane_b));
        } else {
            q2_w[0][r] = qsub::ldcs_u2(reinterpret_cast<const uint2*>(rr_raw[r] + lane_b));
        }
#endif
        e[0][r] = qsub::ue8m0_half_f((int)rr_hi[r][lane_s]);
    }

    for (int ch = warp; ch < NCH; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + ch * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(xl + ch * 128 + lane * 4) = wl;
        if (lane == 0) xsc[ch] = s;
    }
    __syncthreads();

    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.f;

    #pragma unroll 1
    for (int c = 0; c < NC; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        if (c + 1 < NC) {
            const uint32_t nb = (uint32_t)((c + 1) * (STEP_W >> 1)) + lane_b;
            const uint32_t ns = (uint32_t)((c + 1) * (STEP_W >> 5)) + lane_s;
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                if constexpr (WIDE32) {
#if defined(STRATA_USE_HIP) && STRATA_L3_GFX10
                    q4_w[nxt][r] = strata::quant::buffer_load_x4<strata::quant::MubufCache::Slc>(w_desc[r], nb);
#else
                    q4_w[nxt][r] = nemochonk_ldcs_u4(reinterpret_cast<const uint4*>(rr_raw[r] + nb));
#endif
                } else {
                    q2_w[nxt][r] = qsub::ldcs_u2(reinterpret_cast<const uint2*>(rr_raw[r] + nb));
                }
                e[nxt][r] = qsub::ue8m0_half_f((int)rr_hi[r][ns]);
            }
        }
        if constexpr (WIDE32) {
            const int base = c * 1024 + lane * 32;
            const uint4 h0 = *reinterpret_cast<const uint4*>(xh + base);
            const uint4 h1 = *reinterpret_cast<const uint4*>(xh + base + 16);
            uint4 l0 = make_uint4(0, 0, 0, 0), l1 = make_uint4(0, 0, 0, 0);
            if constexpr (X16) {
                l0 = *reinterpret_cast<const uint4*>(xl + base);
                l1 = *reinterpret_cast<const uint4*>(xl + base + 16);
            }
            const float s = xsc[base >> 7];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const uint4 qv = q4_w[cur][r];
                const int w0 = qsub::mx4_i8_half(qv.x, false);
                const int w1 = qsub::mx4_i8_half(qv.x, true);
                const int w2 = qsub::mx4_i8_half(qv.y, false);
                const int w3 = qsub::mx4_i8_half(qv.y, true);
                const int w4 = qsub::mx4_i8_half(qv.z, false);
                const int w5 = qsub::mx4_i8_half(qv.z, true);
                const int w6 = qsub::mx4_i8_half(qv.w, false);
                const int w7 = qsub::mx4_i8_half(qv.w, true);
                int sh = __dp4a(w0, (int)h0.x, 0);
                sh = __dp4a(w1, (int)h0.y, sh);
                sh = __dp4a(w2, (int)h0.z, sh);
                sh = __dp4a(w3, (int)h0.w, sh);
                sh = __dp4a(w4, (int)h1.x, sh);
                sh = __dp4a(w5, (int)h1.y, sh);
                sh = __dp4a(w6, (int)h1.z, sh);
                sh = __dp4a(w7, (int)h1.w, sh);
                if constexpr (X16) {
                    int sl = __dp4a(w0, (int)l0.x, 0);
                    sl = __dp4a(w1, (int)l0.y, sl);
                    sl = __dp4a(w2, (int)l0.z, sl);
                    sl = __dp4a(w3, (int)l0.w, sl);
                    sl = __dp4a(w4, (int)l1.x, sl);
                    sl = __dp4a(w5, (int)l1.y, sl);
                    sl = __dp4a(w6, (int)l1.z, sl);
                    sl = __dp4a(w7, (int)l1.w, sl);
                    acc[r] = fmaf(e[cur][r] * s, fmaf((float)sh, 256.0f, (float)sl), acc[r]);
                } else {
                    acc[r] = fmaf(e[cur][r] * s, (float)sh, acc[r]);
                }
            }
        } else {
            const int base = c * 512 + lane * 16;
            const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
            uint4 l4 = make_uint4(0, 0, 0, 0);
            if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(xl + base);
            const float s = xsc[base >> 7];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const uint2 qv = q2_w[cur][r];
                const int w0 = qsub::mx4_i8_half(qv.x, false);
                const int w1 = qsub::mx4_i8_half(qv.x, true);
                const int w2 = qsub::mx4_i8_half(qv.y, false);
                const int w3 = qsub::mx4_i8_half(qv.y, true);
                int sh = __dp4a(w0, (int)h4.x, 0);
                sh = __dp4a(w1, (int)h4.y, sh);
                sh = __dp4a(w2, (int)h4.z, sh);
                sh = __dp4a(w3, (int)h4.w, sh);
                if constexpr (X16) {
                    int sl = __dp4a(w0, (int)l4.x, 0);
                    sl = __dp4a(w1, (int)l4.y, sl);
                    sl = __dp4a(w2, (int)l4.z, sl);
                    sl = __dp4a(w3, (int)l4.w, sl);
                    acc[r] = fmaf(e[cur][r] * s, fmaf((float)sh, 256.0f, (float)sl), acc[r]);
                } else {
                    acc[r] = fmaf(e[cur][r] * s, (float)sh, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && row0 + r < N) y[row0 + r] = cvt_out<OutT>(a);
    }
}

template <bool ACT, typename OutT>
static bool try_launch_mxh(const uint8_t* raw, const uint8_t* hi, const __nv_bfloat16* x,
                           int M, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    // Skip lm_head (N=262144) where 16K blocks would redundantly quantize x; use single-prep qsub_dg there.
    if (M != 1 || N > 32768) return false;
    static const int mxh_on = []() {
        const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_HIP_MXH", "NCX_HIP_MXH");
        return v ? std::atoi(v) : 1;
    }();
    if (!mxh_on) return false;
    static const int x16_env = []() {
        const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_HIP_LDS_X16", "NCX_HIP_LDS_X16");
        return v ? std::atoi(v) : 1;
    }();
    const bool x16 = (x16_env != 0);
    constexpr int RW = 2;
    const dim3 grid((N + 8 * RW - 1) / (8 * RW));
    if (x16) {
        switch (K) {
            case 1536:  k_gemv_mxh<1536,  RW, true, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 3072:  k_gemv_mxh<3072,  RW, true, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 4096:  k_gemv_mxh<4096,  RW, true, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 6144:  k_gemv_mxh<6144,  RW, true, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 12288: k_gemv_mxh<12288, RW, true, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            default: return false;
        }
    } else {
        switch (K) {
            case 1536:  k_gemv_mxh<1536,  RW, false, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 3072:  k_gemv_mxh<3072,  RW, false, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 4096:  k_gemv_mxh<4096,  RW, false, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 6144:  k_gemv_mxh<6144,  RW, false, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            case 12288: k_gemv_mxh<12288, RW, false, ACT, OutT><<<grid, 256, 0, st>>>(raw, hi, x, N, fwht ? 1 : 0, cs, y); return true;
            default: return false;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// TB=8 LDS-staged multi-token decode trunk GEMV (S8_K and S4_K, M = 1..8, any K % 512 == 0).
// Supports both 2-plane (X16=true, bit-exact to k_gemv_q8dg) and 1-plane INT8 (X16=false, halves
// LDS & dp4a ops), and RW in {1, 2} rows per warp (RW=2 amortizes LDS activation reads 2x).
// ------------------------------------------------------------------------------------------------
template <int CODE, int MT, bool X16, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_lds_tb(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
    alignas(16) __shared__ int8_t s_xh[MT][512];
    alignas(16) __shared__ int8_t s_xl[X16 ? MT : 1][X16 ? 512 : 16];
    __shared__ float s_xsc[MT][4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = ((int)blockIdx.x * 8 + warp) * RW;
    const int NCH = K >> 7;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

    #pragma unroll 1
    for (int c = 0; c < K; c += 512) {
        const int n_u4 = MT * 32;  // 32 uint4 (512 B) per token -> <= 256 uint4 total
        if (tid < n_u4) {
            const int tm = tid >> 5, c16 = tid & 31;
            if (tm < M) {
                const size_t goff = (size_t)tm * K + c + c16 * 16;
                *reinterpret_cast<uint4*>(&s_xh[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xh + goff);
                if constexpr (X16) *reinterpret_cast<uint4*>(&s_xl[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xl + goff);
            }
        }
        if (tid < MT * 4) {
            const int tm = tid >> 2, sub = tid & 3;
            s_xsc[tm][sub] = (tm < M) ? xsc[tm * NCH + (c >> 7) + sub] : 0.f;
        }
        __syncthreads();

        if (row0 < N) {
            const int base = c + lane * 16;
            const int lbase = lane * 16;
            const int lsub = lane >> 3;
            int w0[RW], w1[RW], w2[RW], w3[RW];
            float ec[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                if constexpr (CODE == DC_S8) {
                    const auto* q = static_cast<const int8_t*>(w_raw);
                    const uint4 qv = nemochonk_ldcs_u4(reinterpret_cast<const uint4*>(q + (size_t)row * K + base));
                    ec[r] = w_sc[(size_t)row * (K >> 6) + (base >> 6)];
                    w0[r] = (int)qv.x; w1[r] = (int)qv.y; w2[r] = (int)qv.z; w3[r] = (int)qv.w;
                } else {  // DC_S4
                    const auto* q4 = static_cast<const uint8_t*>(w_raw);
                    const uint2 qv = qsub::ldcs_u2(reinterpret_cast<const uint2*>(q4 + (size_t)row * (K >> 1) + (base >> 1)));
                    const size_t sb = (size_t)row * (K >> 8) + (base >> 8);
                    ec[r] = qsub::sk_half_eff(w_sd[sb], w_su[sb], (base >> 6) & 3);
                    w0[r] = qsub::s4_unpack4_lo(qv.x);
                    w1[r] = qsub::s4_unpack4_hi(qv.x);
                    w2[r] = qsub::s4_unpack4_lo(qv.y);
                    w3[r] = qsub::s4_unpack4_hi(qv.y);
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 h4 = *reinterpret_cast<const uint4*>(&s_xh[m][lbase]);
                    uint4 l4 = make_uint4(0, 0, 0, 0);
                    if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(&s_xl[m][lbase]);
                    const float xs = s_xsc[m][lsub];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        int sh = __dp4a(w0[r], (int)h4.x, 0);
                        sh = __dp4a(w1[r], (int)h4.y, sh);
                        sh = __dp4a(w2[r], (int)h4.z, sh);
                        sh = __dp4a(w3[r], (int)h4.w, sh);
                        if constexpr (X16) {
                            int sl = __dp4a(w0[r], (int)l4.x, 0);
                            sl = __dp4a(w1[r], (int)l4.y, sl);
                            sl = __dp4a(w2[r], (int)l4.z, sl);
                            sl = __dp4a(w3[r], (int)l4.w, sl);
                            acc[r][m] = fmaf(ec[r] * xs, (float)(sh * 256 + sl), acc[r][m]);
                        } else {
                            acc[r][m] = fmaf(ec[r] * xs, (float)sh, acc[r][m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                float a = acc[r][m];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0 && m < M) y[(size_t)m * N + row0 + r] = cvt_out<OutT>(a);
            }
        }
    }
}

static int g_hip_lds_tb = 0;

static int lds_tb_mode() {
    if (const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_HIP_LDS_TOKEN_BATCH", "NCX_HIP_LDS_TB")) return std::atoi(v);
    return g_hip_lds_tb;  // 0 = off, 1 = M >= 2 (gfx12 default via arch_table), 2 = M >= 1
}

template <int CODE, bool X16, int RW, typename OutT>
static void dispatch_lds_tb(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const int8_t* xh, const int8_t* xl, const float* xsc, int M, int N, int K, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 8 * RW - 1) / (8 * RW));
    if (M == 1) k_gemv_lds_tb<CODE, 1, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else if (M == 2) k_gemv_lds_tb<CODE, 2, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else if (M <= 4) k_gemv_lds_tb<CODE, 4, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else k_gemv_lds_tb<CODE, 8, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
}

template <bool ACT>
__global__ void __launch_bounds__(32) k_dm_prep_i8(
    const __nv_bfloat16* __restrict__ x, int K, int fwht, float clamp_scale,
    int8_t* __restrict__ xh, float* __restrict__ xsc) {
    const int ch = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    float s;
    uint32_t wh, wl;
    sm86q::quant128<false>(v, s, wh, wl);
    *reinterpret_cast<uint32_t*>(xh + (size_t)m * K + ch * 128 + lane * 4) = wh;
    if (lane == 0) xsc[(size_t)m * (K >> 7) + ch] = s;
}

template <int CODE, bool ACT, typename OutT>
static bool try_launch_lds_tb(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const int mode = lds_tb_mode();
    if (mode <= 0 || M < 1 || M > 8 || (K % 512) != 0) return false;
    static const int x16_env = []() { const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_HIP_LDS_X16", "NCX_HIP_LDS_X16"); return v ? std::atoi(v) : 1; }();
    static const int rw_env = []() {
        const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_HIP_LDS_ROWS_PER_WARP", "NCX_HIP_LDS_RW");
        return v ? std::atoi(v) : 0;
    }();
    const bool use_x16 = (x16_env != 0);
    // For M == 1 on S8_K with X16=true and fixed trunk K, use single-launch 2-stage streaming k_gemv_q8h
    // (RW=2 default on gfx1030; bit-exact to k_dm_prep + k_gemv_lds_tb<X16=true>, avoids k_dm_prep launch!).
    if constexpr (CODE == DC_S8) {
        if (use_x16 && M == 1 && (K == 1536 || K == 3072 || K == 4096 || K == 6144)) {
            static constexpr int rw_m1_default = 2;   // one value on every target this path is enabled for: no device query
            const int rw_m1 = (rw_env >= 1) ? rw_env : rw_m1_default;
            launch_h<ACT, OutT>(rw_m1, true, static_cast<const int8_t*>(w_raw), w_sc, x, N, K, fwht, cs, y, st);
            return true;
        }
    }
    // When X16=false (1-plane INT8), run for M >= 1 too so T=1 plain and T=2..8 verify stay 100% bit-identical!
    if (use_x16 && mode == 1 && M < 2) return false;
    const bool use_rw2 = (rw_env >= 2) && (N >= 16);
    if (!sm86q::dm_slots_ready()) dm_init_slots(nullptr);
    sm86q::DmSlot& s = sm86q::dm_slot_for(st);
    if (use_x16) {
        if (ACT) sm86q::k_dm_prep<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
        else sm86q::k_dm_prep<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
        if (use_rw2) dispatch_lds_tb<CODE, true, 2, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
        else dispatch_lds_tb<CODE, true, 1, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
    } else {
        if (ACT) k_dm_prep_i8<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xsc);
        else k_dm_prep_i8<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xsc);
        if (use_rw2) dispatch_lds_tb<CODE, false, 2, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
        else dispatch_lds_tb<CODE, false, 1, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
    }
    return true;
}

#if defined(STRATA_USE_HIP)
// ------------------------------------------------------------------------------------------------
// Cleanroom Wave32 Fused GDP T=1 Kernel for AMD HIP (conv1d+SiLU + 3-HH recurrence + gated o-norm).
// Matches nemochonk_gdp_t1_fused bit-for-bit across all 24 heads while eliminating 64 launches/token.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float hip_gdp_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float hip_gdp_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float hip_gdp_softplus(float x) { return (x <= 20.0f) ? log1pf(expf(x)) : x; }
__device__ __forceinline__ float hip_gdp_wsum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ void hip_gdp_reduce8(float (&v)[8]) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
    }
}
__device__ __forceinline__ float2 hip_bf162_f32x2(uint32_t pair_bits) {
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
}
__device__ __forceinline__ uint32_t hip_f32x2_bf162(float a, float b) {
    __nv_bfloat16 ba = __float2bfloat16_rn(a);
    __nv_bfloat16 bb = __float2bfloat16_rn(b);
    uint16_t ra, rb;
    __builtin_memcpy(&ra, &ba, 2);
    __builtin_memcpy(&rb, &bb, 2);
    return (uint32_t)ra | ((uint32_t)rb << 16);
}

// Packed POD argument block for k_hip_gdp_fused (keeps SGPR live-set <= 48 on gfx1030).
struct GdpFusedArgs {
    const __nv_bfloat16* fused_in;
    __nv_bfloat16* q_st;
    const __nv_bfloat16* q_w;
    __nv_bfloat16* k_st;
    const __nv_bfloat16* k_w;
    __nv_bfloat16* v_st;
    const __nv_bfloat16* v_w;
    const float* A_log;
    const float* dt_bias;
    float* ssm_state;
    const __nv_bfloat16* onw;
    __nv_bfloat16* out;
    __nv_bfloat16* q_hist;
    __nv_bfloat16* k_hist;
    __nv_bfloat16* v_hist;
    float* ssm_hist;
    int T;
    int H;
    float decay_lower_bound;
    float eps;
};

// Cleanroom Wave32 Fused GDP Kernel for AMD HIP (T = 1..8, optional history recording for rollback).
// Reads directly from packed d_gdp_fused [T, H*(128+384+192+64+1+3)] (no split6 launch!), stages conv1d
// weights & shift-registers in 9.8 KiB BF16 LDS (bit-exact since states BF16 round-trip, WL=5 WGs/CU),
// loops t=0..T-1 with #pragma unroll 1 on hh=0..2, writes optional rollback histories, and stores final state ONCE.
__global__ void __launch_bounds__(256, 3) k_hip_gdp_fused(GdpFusedArgs a) {
    constexpr int DV = 64, NHH = 3, NW = 8, RPW = DV / NW;
    constexpr int NQ = 128, NK = NHH * 128, NV = NHH * DV, NCH = NQ + NK + NV;
    __shared__ __align__(16) __nv_bfloat16 s_cw[NCH][4];  // 5632 B
    __shared__ __align__(16) __nv_bfloat16 s_cs[NCH][3];  // 4224 B (9856 B total conv LDS)
    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[NHH * 128];
    __shared__ __align__(16) __nv_bfloat16 s_v[NHH * DV];
    __shared__ __align__(16) __nv_bfloat16 s_o[DV];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int H = a.H;
    const int dq = H * NQ, dk = H * NK, dv = H * NV, dg = H * DV, dd = H, db = H * NHH;
    const int fused_stride = dq + dk + dv + dg + dd + db;

    #pragma unroll 1
    for (int ch = tid; ch < NCH; ch += 256) {
        const __nv_bfloat16* w;
        const __nv_bfloat16* st;
        if (ch < NQ) {
            const int c = h * NQ + ch;
            w = a.q_w + (int64_t)c * 4;
            st = a.q_st + (int64_t)c * 3;
        } else if (ch < NQ + NK) {
            const int c = h * NK + (ch - NQ);
            w = a.k_w + (int64_t)c * 4;
            st = a.k_st + (int64_t)c * 3;
        } else {
            const int c = h * NV + (ch - NQ - NK);
            w = a.v_w + (int64_t)c * 4;
            st = a.v_st + (int64_t)c * 3;
        }
        s_cw[ch][0] = w[0]; s_cw[ch][1] = w[1]; s_cw[ch][2] = w[2]; s_cw[ch][3] = w[3];
        s_cs[ch][0] = st[0]; s_cs[ch][1] = st[1]; s_cs[ch][2] = st[2];
    }

    const float neg_exp_a = -expf(a.A_log[h]);
    const float bias_h = a.dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const int dv0 = wid * RPW;
    float4* head_state4 = reinterpret_cast<float4*>(a.ssm_state + (int64_t)h * DV * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];
    const float onw_t = tid < DV ? __bfloat162float(a.onw[(int64_t)h * DV + tid]) : 0.f;

    #pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const __nv_bfloat16* row = a.fused_in + (int64_t)t * fused_stride;
        const __nv_bfloat16* q_in = row;
        const __nv_bfloat16* k_in = row + dq;
        const __nv_bfloat16* v_in = row + dq + dk;
        const __nv_bfloat16* gate = row + dq + dk + dv;
        const __nv_bfloat16* decay_raw = row + dq + dk + dv + dg;
        const __nv_bfloat16* beta_raw = row + dq + dk + dv + dg + dd;

        const float dec_raw = __bfloat162float(decay_raw[h]);
        const float gate_t = tid < DV ? __bfloat162float(gate[(int64_t)h * DV + tid]) : 0.f;

        #pragma unroll 1
        for (int ch = tid; ch < NCH; ch += 256) {
            __nv_bfloat16 raw_x;
            __nv_bfloat16 *dst, *chist = nullptr;
            int c = 0, C = 0;
            if (ch < NQ) { c = h * NQ + ch; C = dq; raw_x = q_in[c]; dst = s_q + ch; chist = a.q_hist; }
            else if (ch < NQ + NK) { c = h * NK + (ch - NQ); C = dk; raw_x = k_in[c]; dst = s_k + (ch - NQ); chist = a.k_hist; }
            else { c = h * NV + (ch - NQ - NK); C = dv; raw_x = v_in[c]; dst = s_v + (ch - NQ - NK); chist = a.v_hist; }
            const float x = __bfloat162float(raw_x);
            const __nv_bfloat16 b0 = s_cs[ch][1];
            const __nv_bfloat16 b1 = s_cs[ch][2];
            const float y = fmaf(__bfloat162float(s_cs[ch][0]), __bfloat162float(s_cw[ch][0]),
                            fmaf(__bfloat162float(b0), __bfloat162float(s_cw[ch][1]),
                            fmaf(__bfloat162float(b1), __bfloat162float(s_cw[ch][2]),
                                 x * __bfloat162float(s_cw[ch][3]))));
            *dst = __float2bfloat16_rn(hip_gdp_silu(y));
            s_cs[ch][0] = b0;
            s_cs[ch][1] = b1;
            s_cs[ch][2] = raw_x;
            if (chist != nullptr) {
                __nv_bfloat16* ht = chist + ((int64_t)t * C + c) * 3;
                ht[0] = b0; ht[1] = b1; ht[2] = raw_x;
            }
        }
        __syncthreads();

        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * hip_gdp_softplus(d_in), a.decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll 1
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = hip_bf162_f32x2(kb.x);
            const float2 k23 = hip_bf162_f32x2(kb.y);
            const float ksq = hip_gdp_wsum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
            hip_gdp_reduce8(kv);
            const float beta_f = hip_gdp_sigmoid(__bfloat162float(beta_raw[h * NHH + hh]));
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                const float2 vf = hip_bf162_f32x2(*reinterpret_cast<const uint32_t*>(s_v + hh * DV + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f;
                const float d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x); s[2 * j].y = fmaf(d0, ky, s[2 * j].y); s[2 * j].z = fmaf(d0, kz, s[2 * j].z); s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x); s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z); s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }
        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = hip_bf162_f32x2(qb.x);
        const float2 q23 = hip_bf162_f32x2(qb.y);
        const float qsq = hip_gdp_wsum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
        hip_gdp_reduce8(o);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = hip_f32x2_bf162(o[2 * j], o[2 * j + 1]);
        }
        if (a.ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(a.ssm_hist + ((int64_t)t * H + h) * DV * 128);
            #pragma unroll
            for (int r = 0; r < RPW; ++r) hist4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
        }
        __syncthreads();
        float g = 0.f;
        if (tid < DV) {
            g = __bfloat162float(s_o[tid]) * hip_gdp_silu(gate_t);
            const float sq = hip_gdp_wsum(g * g);
            if ((tid & 31) == 0) s_w[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < DV) {
            const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)DV + a.eps);
            a.out[(int64_t)t * dg + (int64_t)h * DV + tid] = __float2bfloat16_rn(g * inv_rms * onw_t);
        }
        if (t + 1 < a.T) __syncthreads();
    }

    // Store final SSM + conv1d states ONCE after all T tokens
    #pragma unroll
    for (int r = 0; r < RPW; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
    #pragma unroll 1
    for (int ch = tid; ch < NCH; ch += 256) {
        __nv_bfloat16* st;
        if (ch < NQ) st = a.q_st + (int64_t)(h * NQ + ch) * 3;
        else if (ch < NQ + NK) st = a.k_st + (int64_t)(h * NK + (ch - NQ)) * 3;
        else st = a.v_st + (int64_t)(h * NV + (ch - NQ - NK)) * 3;
        st[0] = s_cs[ch][0];
        st[1] = s_cs[ch][1];
        st[2] = s_cs[ch][2];
    }
}
#endif

}  // namespace hipq

void set_hip_lds_tb(int mode) { hipq::g_hip_lds_tb = mode; }

void launch_gdp_fused(const __nv_bfloat16* fused_in, int T,
                      __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                      __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                      __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                      const float* A_log, const float* dt_bias, float* ssm_state,
                      const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                      int n_heads, float decay_lower_bound, float eps,
                      __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
                      __nv_bfloat16* v_hist, float* ssm_hist, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    const hipq::GdpFusedArgs args{
        fused_in, q_st, q_w, k_st, k_w, v_st, v_w,
        A_log, dt_bias, ssm_state, o_norm_w, out,
        q_hist, k_hist, v_hist, ssm_hist,
        T, n_heads, decay_lower_bound, eps
    };
    hipq::k_hip_gdp_fused<<<dim3(n_heads), dim3(256), 0, st>>>(args);
#else
    (void)fused_in; (void)T; (void)q_st; (void)q_w; (void)k_st; (void)k_w;
    (void)v_st; (void)v_w; (void)A_log; (void)dt_bias; (void)ssm_state;
    (void)o_norm_w; (void)out; (void)n_heads; (void)decay_lower_bound; (void)eps;
    (void)q_hist; (void)k_hist; (void)v_hist; (void)ssm_hist; (void)st;
#endif
}
