// nemochonk_kernels.cu - NemoChonk-on-.strata kernels that the PR-derived library (ncpr/) does not have:
// codec decode to BF16 (+ inverse FWHT128), embedding gather, and the codec-aware routed expert path.
#include "nemochonk_kernels.hpp"
#include "nemochonk_env.hpp"

#include "nemochonk_codec.cuh"
#include "nemochonk_pdl.cuh"
#include "primitives/residual/wide_hc/wide_hc.hpp"
#include "strata/core/rdna2_cu_mode.hpp"

#if defined(STRATA_USE_HIP)
#define GGML_COMMON_IMPL_HIP
#else
#define GGML_COMMON_IMPL_CUDA
#endif
#include "strata/quant/strata-quant-common.h"
#define NCX_GGUF_IQ_DEVICE_ONLY
#include "nemochonk_gguf_iq.hpp"
#if !defined(STRATA_USE_HIP)
#include <cooperative_groups.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(STRATA_USE_HIP)
#include "strata/core/rocblas_lib_hash.hpp"
#include "strata/kernels/rdna2_sdot4_hsacos.hpp"
#include "../../../engine/src/prefill/rocblas_tuning.hpp"
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <filesystem>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#endif

namespace nemochonk {

namespace wide_hc = strata::residual::wide_hc;
#if defined(STRATA_USE_HIP)
#include "nemochonk_sdot8_pad_hsaco.hpp"
#endif

// ------------------------------------------------------------------------------------------------
// FWHT128 helper: all 128 threads of the block call it on s[0..127]
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void fwht128_smem(float* s, int tid) {
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const float a = s[tid];
        const float b = s[tid ^ len];
        __syncthreads();
        s[tid] = (tid & len) ? (b - a) : (a + b);
    }
    __syncthreads();
    s[tid] *= 0.08838834764831845f;  // 1/sqrt(128)
    __syncthreads();
}

// Normalised 128-point Walsh-Hadamard transform of 128 values held by one warp (lane owns elements 4*lane .. 4*lane+3)
__device__ __forceinline__ void warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

// sp-pp-bw: experts whose two matrices are MXFP4 / S3_K / E8P can run on the sm_120 block-scaled MMA kernels (ncx_expert_bw.inc)
__device__ __forceinline__ bool nemochonk_bw_ok(const ExpDesc& d) {
    return (d.c1 == DC_MX || d.c1 == DC_S3 || d.c1 == DC_E8P) && (d.c2 == DC_MX || d.c2 == DC_S3 || d.c2 == DC_E8P);
}

__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);  // nc-fastmtp: never contracted into the transform's first add (fma(r, r, x)), so fused and unfused paths round alike
}

template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// one block (128 threads) per matrix row; W = decode(code) [ -> FWHT128 along the columns ]
template <typename OutT>
__global__ void k_decode_mat(int code, const uint8_t* __restrict__ src, int rows, int cols, int fwht,
                             const uint8_t* __restrict__ e8p, OutT* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    for (int cb = 0; cb < cols; cb += 128) {
        float v = mat_dec(code, src, rows, cols, row, cb + tid, e8p);
        s[tid] = v;
        if (fwht) {
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[(size_t)row * cols + cb + tid] = cvt_out<OutT>(v);
        __syncthreads();
    }
}

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st) {
    if (code == 16 && !fwht) {
        cudaMemcpyAsync(out, src, (size_t)rows * (size_t)cols * 2, cudaMemcpyDeviceToDevice, st);
        return;
    }
    k_decode_mat<__nv_bfloat16><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                       float* out, cudaStream_t st) {
    k_decode_mat<float><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}

// ------------------------------------------------------------------------------------------------
__global__ void k_gather_embed(const __nv_bfloat16* __restrict__ table, const int* __restrict__ ids, int T, int H,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const __nv_bfloat16* row = table + (size_t)ids[t] * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) out[(size_t)t * H + h] = row[h];
}
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st) {
    k_gather_embed<<<T, 256, 0, st>>>(table, d_ids, T, H, out);
}

// ------------------------------------------------------------------------------------------------
// Routed experts. z [T,768] bf16 (the latent), ids [T*10], wts [T*10].
// ------------------------------------------------------------------------------------------------
// zp = plain float copy, zh = FWHT128 of z (per 128 block); block per token, 128 threads
__global__ void k_latent_prep(const __nv_bfloat16* __restrict__ z, int L, float* __restrict__ zp, float* __restrict__ zh) {
    __shared__ float s[128];
    const int t = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < L; cb += 128) {
        const float v = __bfloat162float(z[(size_t)t * L + cb + tid]);
        zp[(size_t)t * L + cb + tid] = v;
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        zh[(size_t)t * L + cb + tid] = s[tid];
        __syncthreads();
    }
}

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x), one warp per row; grid (4096/8, P)
template <int NEMOCHONK_W1R>
__global__ void k_expert_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                            float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) float xs[COLS];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < COLS / 128) {  // latent chunk of 128 -> (optionally H-transformed) float in smem
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + warp * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * NEMOCHONK_W1R;
    float acc[NEMOCHONK_W1R];
    SbRaw rr[NEMOCHONK_W1R][COLS / 256];
    #pragma unroll
    for (int j = 0; j < NEMOCHONK_W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(d.c1, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
    #pragma unroll
    for (int j = 0; j < NEMOCHONK_W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
#if !defined(NEMOCHONK_KDBG_LOADONLY) && !defined(NEMOCHONK_KDBG_NOGATHER)
            sb_load2(d.c1, rr[j][sbi], e8p);
#endif
        }
    float xr[COLS / 256][8];
    #pragma unroll
    for (int sbi = 0; sbi < COLS / 256; ++sbi) load_x8(xs + sbi * 256, lane, xr[sbi]);
    #pragma unroll
    for (int j = 0; j < NEMOCHONK_W1R; ++j) {
        acc[j] = 0.f;
        #pragma unroll
#ifdef NEMOCHONK_KDBG_LOADONLY  // experiment: weight loads + prologue + reduction, no decode / dot
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += (float)(rr[j][sbi].a ^ rr[j][sbi].b ^ rr[j][sbi].c) * xr[sbi][0];
#else
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += sb_dot_x(d.c1, rr[j][sbi], xr[sbi]);
#endif
    }
    #pragma unroll
    for (int j = 0; j < NEMOCHONK_W1R; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) h[(size_t)p * ROWS + r0 + j] = v;
    }
}

// a = clamped relu^2 of h, then (when the w2 matrix wants it) FWHT128 over the 4096; block per pair, 128 threads
__global__ void k_expert_act(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const float* h, float clamp_scale, float* a, int skip_mx = 0) {
    __shared__ float s[128];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int tid = threadIdx.x;

    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    if (skip_mx && nemochonk_bw_ok(d)) return;  // sp-pp-bw: that expert's activation is made by k_bw_act
    const bool fw = (d.flags & 2) != 0;
    {
        const int cb = blockIdx.x * 128;
        const float x = h[(size_t)p * 4096 + cb + tid];
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.f ? c : 0.f;
        float v = r * r;
        if (fw) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
            __syncthreads();
        }
        a[(size_t)p * 4096 + cb + tid] = v;
    }
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a[p]); grid (768/8, P)
template <int NEMOCHONK_W2P>
__global__ void k_expert_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const float* __restrict__ hbuf, float clamp_scale, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    extern __shared__ __align__(16) float xs[];  // 4096 floats
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // a = clamped relu^2 of the w1 output, (optionally) H-transformed per 128 chunk, straight into smem
    for (int ch = warp; ch < COLS / 128; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * COLS + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    __shared__ float part[8][8];
    // warp w owns superblocks w and w+8 of the 16 of a row, for all 8 rows of a pass (16 independent load chains per pass)
    for (int ps = 0; ps < NEMOCHONK_W2P; ++ps) {
        const int r0 = (blockIdx.x * NEMOCHONK_W2P + ps) * 8;
        float acc[8];
        SbRaw rr[8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp, lane, rr[j][0]);
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp + 8, lane, rr[j][1]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load2(d.c2, rr[j][0], e8p);
            sb_load2(d.c2, rr[j][1], e8p);
        }
        float x0[8], x1[8];
        load_x8(xs + warp * 256, lane, x0);
        load_x8(xs + (warp + 8) * 256, lane, x1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = sb_dot_x(d.c2, rr[j][0], x0) + sb_dot_x(d.c2, rr[j][1], x1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[warp][j] = v;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
            y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// ---- int8-activation variants (dp4a): the latent / the activation is quantised to int8 per 64-group in the prologue ----
template <int W1R>
__global__ void k_expert_w1q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) int xq[COLS / 4];
    __shared__ float xsc[COLS / 64];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < COLS / 128) {
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        float sc;
        const uint32_t w = quant4_group(v, lane, &sc);
        xq[warp * 32 + lane] = (int)w;
        if ((lane & 15) == 0) xsc[warp * 2 + (lane >> 4)] = sc;
    }
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * W1R;
    SbRaw rr[W1R][COLS / 256];
    #pragma unroll
    for (int j = 0; j < W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(d.c1, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
    #pragma unroll
    for (int j = 0; j < W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load2(d.c1, rr[j][sbi], e8p);
    int x0[COLS / 256], x1[COLS / 256];
    float xs_[COLS / 256];
    #pragma unroll
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        x0[sbi] = xq[sbi * 64 + 2 * lane];
        x1[sbi] = xq[sbi * 64 + 2 * lane + 1];
        xs_[sbi] = xsc[sbi * 4 + (lane >> 3)];
    }
    float acc[W1R];
    #pragma unroll
    for (int j = 0; j < W1R; ++j) {
        acc[j] = 0.f;
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += sb_dot_q(d.c1, rr[j][sbi], x0[sbi], x1[sbi], xs_[sbi]);
    }
    #pragma unroll
    for (int j = 0; j < W1R; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) h[(size_t)p * ROWS + r0 + j] = v;
    }
}

template <int W2P>
__global__ void k_expert_w2q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const float* __restrict__ hbuf, float clamp_scale, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    __shared__ __align__(16) int xq[COLS / 4];
    __shared__ float xsc[COLS / 64];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int ch = warp; ch < COLS / 128; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * COLS + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        float sc;
        const uint32_t w = quant4_group(v, lane, &sc);
        xq[ch * 32 + lane] = (int)w;
        if ((lane & 15) == 0) xsc[ch * 2 + (lane >> 4)] = sc;
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    __shared__ float part[8][8];
    for (int ps = 0; ps < W2P; ++ps) {
        const int r0 = (blockIdx.x * W2P + ps) * 8;
        SbRaw rr[8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp, lane, rr[j][0]);
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp + 8, lane, rr[j][1]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load2(d.c2, rr[j][0], e8p);
            sb_load2(d.c2, rr[j][1], e8p);
        }
        const int xa0 = xq[warp * 64 + 2 * lane], xa1 = xq[warp * 64 + 2 * lane + 1];
        const int xb0 = xq[(warp + 8) * 64 + 2 * lane], xb1 = xq[(warp + 8) * 64 + 2 * lane + 1];
        const float sa = xsc[warp * 4 + (lane >> 3)], sb = xsc[(warp + 8) * 4 + (lane >> 3)];
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = sb_dot_q(d.c2, rr[j][0], xa0, xa1, sa) + sb_dot_q(d.c2, rr[j][1], xb0, xb1, sb);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[warp][j] = v;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
            y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(192) k_expert_combine(const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                 __nv_bfloat16* __restrict__ out) {
    // 768 floats = 192 float4s -> 1 coalesced vectorized load per thread per expert (zero loop over j!).
    const int t = blockIdx.x;
    const int j4 = threadIdx.x;
    if (j4 >= 192) return;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    const float* wt = wts + (size_t)t * K10;
    const float4* yb = reinterpret_cast<const float4*>(y + (size_t)t * K10 * 768) + j4;
    for (int k = 0; k < K10; ++k) {
        const float w = wt[k];
        if (w != 0.f) {
            const float4 v = yb[(size_t)k * 192];
            acc0 = fmaf(v.x, w, acc0);
            acc1 = fmaf(v.y, w, acc1);
            acc2 = fmaf(v.z, w, acc2);
            acc3 = fmaf(v.w, w, acc3);
        }
    }
    __nv_bfloat16* dst = out + (size_t)t * 768 + j4 * 4;
    dst[0] = __float2bfloat16_rn(acc0);
    dst[1] = __float2bfloat16_rn(acc1);
    dst[2] = __float2bfloat16_rn(acc2);
    dst[3] = __float2bfloat16_rn(acc3);
}

__global__ void k_expert_combine_accum(const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids,
                                       const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                       float* __restrict__ z_acc, int first_group) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = first_group ? 0.f : z_acc[(size_t)t * 768 + j];
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (tab[ids[p]].base != nullptr) acc = fmaf(y[p * 768 + j], wts[p], acc);
        }
        z_acc[(size_t)t * 768 + j] = acc;
    }
}

__global__ void k_expert_combine_accum_f64(const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids,
                                           const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                           double* __restrict__ z_acc, int first_group) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        double acc = first_group ? 0.0 : z_acc[(size_t)t * 768 + j];
        #pragma unroll
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (tab[ids[p]].base != nullptr) acc += (double)y[p * 768 + j] * (double)wts[p];
        }
        z_acc[(size_t)t * 768 + j] = acc;
    }
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void k_f64_to_bf16(const double* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16_rn((float)src[i]);
    }
}

// int8 dp4a expert kernels (Ampere class); on AMD they run on v_dot4 (sudot4) through the hip_compat __dp4a, MXFP4 decode through v_perm
#include "nemochonk_sm86_experts.cuh"
#if defined(STRATA_USE_HIP)
#include "nemochonk_hip_experts_dedup.cuh"
#endif

void (*g_probe)(const char*) = nullptr;
int g_expert_i8 = 0;
int g_trunk_dp = 0;
int g_expert_mode = 0;  // kbench only: 1 = w1 kernel only, 2 = w2 kernel only
static int g_cur_T = 0;  // sp-moe: token rows of the forward call that launches the experts (set by the callers); the grouped TF32 path is a function of this ONLY, never of the pair count of a launch
#define NEMOCHONK_GROUPED_MIN_T 32
static int g_grouped_dp4a = 0;
static int g_grouped_on = 0;  // set from the arch table (set_grouped_prefill)
static int g_bw_on = 0;       // sp-pp-bw: sm_120 block-scaled MXFP4 experts in the grouped prefill path (set_bw_experts; needs the sm_120a image)
static int g_bw_x2 = 0;       // M2: 0 = 1-plane MXFP8 (BT4=96, 2 CTAs/SM); set_bw_experts sets 1 unless NCX_BW_X2=0
static bool g_gguf_iq_mode = false;
// gguf-sdot4 (25.12.): GGUF IQ experts on the grouped RDNA2 sdot4 K-major path (NCX_GGUF_SDOT4, default 1; 0 = the
// gguf-expdec dp4a per-pair path). The grouped path needs T >= NCX_GGUF_SDOT4_MINT rows (default 32 = the native rule);
// below it the pairs fall back to dp4a. NCX_GGUF_SDOT4_DBG bit0 logs every fallback. codes_ok: every expert of the pack
// carries a code the K-major kernels decode (set once by the engine after the load; unset = never engages).
static int g_gguf_sdot4 = 1;
static int g_gguf_sdot4_mint = 32;
static int g_gguf_sdot4_dbg = 0;
static bool g_gguf_sdot4_codes_ok = false;
void set_expert_gguf_iq(bool on) { g_gguf_iq_mode = on; }
void set_gguf_sdot4_codes_ok(bool ok) { g_gguf_sdot4_codes_ok = ok; }
static int gguf_sdot4_mode() { return (g_gguf_iq_mode && g_gguf_sdot4_codes_ok) ? g_gguf_sdot4 : 0; }
#include "nemochonk_expert_grouped.inc"  // NVIDIA: TF32 / INT8 / sm_120 block-scaled mma.sync experts; AMD: INT8/f16 WMMA & RDNA2 fdot2 experts (ncx_expert_grouped_hip.inc)
#if defined(STRATA_USE_HIP)
void set_grouped_f16(bool) {}
static bool launch_expert_pairs_grouped_h(const ExpDesc*, const int*, const int*, int, int, float, const uint8_t*, ExpertScratch&, cudaStream_t) { return false; }
#else
#include "nemochonk_oldtc_experts.cuh"  // sp-pp-old: FP16 wmma variant for sm_70 / sm_75
void set_grouped_f16(bool on) { g_grouped_h_on = on ? 1 : 0; }
#endif
int g_w1r = 4, g_w2p = 4;  // launch shapes from the arch table (nemochonk_arch.hpp)
int g_expert_int8 = 0;      // int8 activations + dp4a expert kernels (arch table / NCX_EXPERT_INT8)

void set_grouped_dp4a(int mode) { g_grouped_dp4a = mode; }
void set_grouped_prefill(bool on) { g_grouped_on = on ? 1 : 0; }
void set_grouped_i8(int mode) { g_grouped_i8 = mode; }
void set_bw_experts(bool on) {
    g_bw_on = 0;
    if (!on) return;
#if !defined(STRATA_USE_HIP)
    int dev = 0, major = 0, minor = 0, flag = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major != 12 || minor != 0) return;  // sm_120 (RTX 50, PRO 6000); GB10 (sm_121) would need its own image
    {   // does the image loaded for this GPU carry the sm_120a instructions? (a tiny kernel reports the feature macro of the pass it was compiled in)
        int* d = nullptr;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); return; }
        cudaMemset(d, 0, sizeof(int));
        k_bw_feat<<<1, 1>>>(d);
        if (cudaMemcpy(&flag, d, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { (void)cudaGetLastError(); flag = 0; }
        cudaFree(d);
    }
    std::fprintf(stderr, "[nemochonk] BW experts (sm_120a block-scaled MXFP4 MMA): %s\n", flag == 1 ? "on" : "off (no sm_120a image)");
    if (flag != 1) return;
    g_bw_on = 1;
    { const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_BW_X2", "NCX_BW_X2"); g_bw_x2 = v ? std::atoi(v) : 1; }
#endif
}
// gguf-sdot4 env: NCX_GGUF_SDOT4 (1 = grouped sdot4 for the prefill rows, default; 2 = also the decode rows, i.e. mint 1;
// 0 = gguf-expdec's dp4a path), NCX_GGUF_SDOT4_MINT (min T; default 32), NCX_GGUF_SDOT4_DBG (bit0: log the fallbacks).
static void gguf_sdot4_read_env() {
    static bool done = false;
    if (done) return;
    done = true;
    const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GGUF_SDOT4", "NCX_GGUF_SDOT4");
    if (v && v[0]) g_gguf_sdot4 = std::atoi(v);
    const char* m = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GGUF_SDOT4_MINT", "NCX_GGUF_SDOT4_MINT");
    g_gguf_sdot4_mint = (m && m[0]) ? std::atoi(m) : (g_gguf_sdot4 >= 2 ? 1 : 32);
    const char* d = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GGUF_SDOT4_DBG", "NCX_GGUF_SDOT4_DBG");
    g_gguf_sdot4_dbg = (d && d[0]) ? std::atoi(d) : 0;
}

// Native Wave32 GGUF IQ/K/Q8_0 routed expert kernels (one warp per output row).
// Zero impact on .strata kernels: dispatched only when g_gguf_iq_mode is true.
__global__ void __launch_bounds__(256) k_expert_w1_gguf(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768, NSB = COLS / 256;
    __shared__ __align__(16) float xs[COLS];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const __nv_bfloat16* zr = zb + (size_t)t * COLS;
    for (int i = threadIdx.x; i < COLS; i += 256) xs[i] = __bfloat162float(zr[i]);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const int sbb = gguf_iq::gguf_sb_bytes(d.c1);
    const uint8_t* rowp = d.base + (size_t)r * (size_t)NSB * (size_t)sbb;
    float sum = 0.0f;
    #pragma unroll
    for (int sbi = 0; sbi < NSB; ++sbi) {
        sum += gguf_iq::lane_dot_gguf_sb(d.c1, rowp + (size_t)sbi * (size_t)sbb, xs + sbi * 256, lane);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) h[(size_t)p * ROWS + r] = sum;
}

__global__ void __launch_bounds__(256) k_expert_w2_gguf(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ hbuf, float clamp_scale, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096, NSB = COLS / 256;
    __shared__ __align__(16) float xs[COLS];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const float* hp = hbuf + (size_t)p * COLS;
    for (int i = threadIdx.x; i < COLS; i += 256) xs[i] = act_relu2(hp[i], clamp_scale);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const int sbb = gguf_iq::gguf_sb_bytes(d.c2);
    const uint8_t* rowp = (d.base + d.w2off) + (size_t)r * (size_t)NSB * (size_t)sbb;
    float sum = 0.0f;
    for (int sbi = 0; sbi < NSB; ++sbi) {
        sum += gguf_iq::lane_dot_gguf_sb(d.c2, rowp + (size_t)sbi * (size_t)sbb, xs + sbi * 256, lane);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) y[(size_t)p * ROWS + r] = sum;
}

// ================================================================================================
// GGUF EXPDEC q8_1 + dp4a expert path (gguf-expdec, 24.12.; env NCX_GGUF_Q8, default 1).
// The Qwen4 EXPDEC decode stack on the GGUF IQ layout: a q8_1 activation quantization pre-step
// (the fork's adopted strata::kernels quantizer), dp4a int8 dots (v_dot4 on gfx1030), the gate/up +
// down split with GSW-style fused act_relu2 q8_1 quantization in gate/up, R=2 rows per lane-group
// pass, MINB=2 launch bounds. Dispatch is per pair INSIDE the kernels: pairs whose expert carries
// the covered codes (gguf_iq::expdec_q8_code_ok) run the q8 path; every other pair runs the naive
// lane-dot code in the same kernel with the k_expert_w*_gguf fp32 order bit for bit, so any code
// mix works with no host readback. NCX_GGUF_Q8=0 launches the untouched naive kernels (A/B).
// ================================================================================================
struct GgufQ8Slab {
    int* zq = nullptr;    // [np][192] packed q8 words of the token latent (one row per pair)
    half2* zd = nullptr;  // [np][24]  its q8_1 block scales
    int* aq = nullptr;    // [np][1024] packed q8 words of act_relu2(h) (gate/up writes it fused)
    half2* ad = nullptr;  // [np][128] its q8_1 block scales
    int cap = 0;
};
static GgufQ8Slab g_gq8;
static bool gguf_q8_slab(int np) {
    if (np <= 0) return false;
    if (np <= g_gq8.cap) return true;
    int nc = g_gq8.cap > 0 ? g_gq8.cap : 64;
    while (nc < np) nc *= 2;
    auto r256 = [](size_t x) { return (x + 255) & ~(size_t)255; };
    const size_t b_zq = r256((size_t)nc * 192 * sizeof(int)), b_zd = r256((size_t)nc * 24 * sizeof(half2));
    const size_t b_aq = r256((size_t)nc * 1024 * sizeof(int)), b_ad = (size_t)nc * 128 * sizeof(half2);
    void* p = nullptr;
    if (cudaMalloc(&p, b_zq + b_zd + b_aq + b_ad) != cudaSuccess) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[nemochonk] gguf expdec: q8 slab alloc failed (%d pairs), naive kernels stay\n", np);
        return false;
    }
    if (g_gq8.cap > 0) std::fprintf(stderr, "[nemochonk] gguf expdec: q8 slab grown %d -> %d pairs (previous slab left allocated)\n",
                                    g_gq8.cap, nc);  // growth is rare; no in-flight free hazard
    char* base = (char*)p;
    g_gq8.zq = (int*)base;
    g_gq8.zd = (half2*)(base + b_zq);
    g_gq8.aq = (int*)(base + b_zq + b_zd);
    g_gq8.ad = (half2*)(base + b_zq + b_zd + b_aq);
    g_gq8.cap = nc;
    return true;
}

// per-pair q8_1 quantization of the token latent: block b handles pair b, warp w its q8 blocks w, w+8, w+16
__global__ void __launch_bounds__(256) k_gguf_z_q8(const __nv_bfloat16* __restrict__ z, const int* __restrict__ pl,
                                                   int K10, int* __restrict__ zq, half2* __restrict__ zd) {
    const int slot = blockIdx.x;         // slab slot: 0..np-1 (pair ids pl[slot] may reach T*K10-1!)
    const int p = pl ? pl[slot] : slot;
    const int t = p / K10;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const __nv_bfloat16* zr = z + (size_t)t * 768;
    int* xw = zq + (size_t)slot * 192;
    half2* xd = zd + (size_t)slot * 24;
    for (int b = warp; b < 24; b += 8) {
        const float xi = __bfloat162float(zr[b * 32 + lane]);
        float amax = fabsf(xi), sum = xi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = strata::kernels::q8_1_finite(amax / 127.0f);
        const int q = (int)strata::kernels::q8_1_quant(xi, d, amax);
        if (lane == 0) xd[b] = strata::kernels::q8_1_ds(d, sum);
        // byte gather with ALL lanes participating (shfl_sync with a full mask from a diverged
        // branch is undefined - the early serve battery caught exactly that)
        const int b0 = __shfl_sync(0xffffffffu, q, lane * 4 + 0);
        const int b1v = __shfl_sync(0xffffffffu, q, lane * 4 + 1);
        const int b2v = __shfl_sync(0xffffffffu, q, lane * 4 + 2);
        const int b3v = __shfl_sync(0xffffffffu, q, lane * 4 + 3);
        if (lane < 8) xw[b * 8 + lane] = (b0 & 0xFF) | ((b1v & 0xFF) << 8) | ((b2v & 0xFF) << 16) | ((b3v & 0xFF) << 24);
    }
}

// gate/up: 256 rows per block (8 waves x 32). q8 branch: 16 passes x 2 rows (16-lane sub-warps, R=2 rows
// per lane-group; the GSW-style fused act_relu2 -> q8_1 write). Naive branch: 32 passes x 1 row, the
// k_expert_w1_gguf order bit for bit.
// Unions q8p LDS (s_lut+s_xq+s_xd = 9152 B) with naive LDS (s_xs[768] = 3072 B) so total LDS <= 10.2 KiB (wl=6).
__global__ void __launch_bounds__(256, 2) k_gguf_expdec_w1(const ExpDesc* __restrict__ tab,
                                                           const int* __restrict__ ids, const int* __restrict__ pl,
                                                           const __nv_bfloat16* __restrict__ zb,
                                                           const int* __restrict__ zq, const half2* __restrict__ zd,
                                                           int K10, float clamp_scale,
                                                           int* __restrict__ aq, half2* __restrict__ ad,
                                                           float* __restrict__ h, int dbg) {
    constexpr int ROWS = 4096, COLS = 768;  // dbg bit0 = force the naive branch, bit1 = also write h (w2 naive)
    union ExpdecW1Smem {
        struct {
            uint32_t lut[2048];  // the pair's codebook (largest: IQ2_S, 2048 words)
            int xq[192 + 24];    // +1 pad word per q8 block (conflict-free lane stride 9)
            half2 xd[24];
        } q8;
        float xs[COLS];
    };
    __shared__ __align__(16) ExpdecW1Smem sm;
    __shared__ float s_act[8][32];
    const int slot = blockIdx.y;         // slab slot: 0..np-1 (pl[slot] = the global pair id p)
    const int p = pl ? pl[slot] : slot;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    bool q8p = gguf_iq::expdec_q8_code_ok(d.c1) && gguf_iq::expdec_q8_code_ok(d.c2) && (d.flags & 3) == 0;
    if (dbg & 1) q8p = false;
    const int sbb = gguf_iq::gguf_sb_bytes(d.c1);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int row_base = blockIdx.x * 256 + w * 32;
    if (q8p) {
        const int nw = gguf_iq::expdec_q8_lut_words(d.c1);
        for (int i = tid; i < nw; i += 256) sm.q8.lut[i] = gguf_iq::codebook_dev(d.c1)[i];
        if (tid < 192) sm.q8.xq[tid + (tid >> 3)] = zq[(size_t)slot * 192 + tid];
        if (tid < 24) sm.q8.xd[tid] = zd[(size_t)slot * 24 + tid];
    } else {
        const __nv_bfloat16* zr = zb + (size_t)t * COLS;
        for (int i = tid; i < COLS; i += 256) sm.xs[i] = __bfloat162float(zr[i]);
    }
    __syncthreads();
    const uint8_t* base = d.base;
    if (q8p) {
        // 8 lanes/row (4 rows/wave x 8 passes): 100% lane utilization across all 3 superblocks
        // (eliminates 50% idle lanes on superblock 2 of the old 16-lane/row layout; 1.35x faster, max_abs=0).
        const int sl = lane & 7;
        auto run_q8_w1 = [&]<int CODE>() {
            #pragma unroll 1
            for (int pss = 0; pss < 8; ++pss) {
                const int r = row_base + 4 * pss + (lane >> 3);
                const uint8_t* rowp = base + (size_t)r * (3 * sbb);
                float acc = gguf_iq::dot_sb_q8_t<CODE>(rowp + (size_t)0 * sbb, sl, sm.q8.xq + 9 * sl,        sm.q8.xd[sl],      sm.q8.lut);
                acc      += gguf_iq::dot_sb_q8_t<CODE>(rowp + (size_t)1 * sbb, sl, sm.q8.xq + 9 * (sl + 8),  sm.q8.xd[sl + 8],  sm.q8.lut);
                acc      += gguf_iq::dot_sb_q8_t<CODE>(rowp + (size_t)2 * sbb, sl, sm.q8.xq + 9 * (sl + 16), sm.q8.xd[sl + 16], sm.q8.lut);
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);  // 8-lane combine
                if (sl == 0) {
                    if (dbg & 2) h[(size_t)p * ROWS + r] = acc;   // bisect: w2 runs naive from h
                    s_act[w][4 * pss + (lane >> 3)] = act_relu2(acc, clamp_scale);
                }
            }
        };
        switch (d.c1) {
            case gguf_iq::CODE_IQ3_XXS: run_q8_w1.template operator()<gguf_iq::CODE_IQ3_XXS>(); break;
            case gguf_iq::CODE_IQ3_S:   run_q8_w1.template operator()<gguf_iq::CODE_IQ3_S>(); break;
            case gguf_iq::CODE_IQ2_XXS: run_q8_w1.template operator()<gguf_iq::CODE_IQ2_XXS>(); break;
            case gguf_iq::CODE_IQ2_XS:  run_q8_w1.template operator()<gguf_iq::CODE_IQ2_XS>(); break;
            case gguf_iq::CODE_IQ2_S:   run_q8_w1.template operator()<gguf_iq::CODE_IQ2_S>(); break;
            default: break;
        }
        __syncwarp();
        const float av = s_act[w][lane];
        float amax = fabsf(av), sum = av;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float dq = strata::kernels::q8_1_finite(amax / 127.0f);
        const int q = (int)strata::kernels::q8_1_quant(av, dq, amax);
        const int qb = row_base >> 5;
        if (lane == 0) ad[(size_t)slot * 128 + qb] = strata::kernels::q8_1_ds(dq, sum);
        // byte gather with ALL lanes participating (diverged-branch shfl_sync is undefined)
        const int b0v = __shfl_sync(0xffffffffu, q, lane * 4 + 0);
        const int b1v = __shfl_sync(0xffffffffu, q, lane * 4 + 1);
        const int b2v = __shfl_sync(0xffffffffu, q, lane * 4 + 2);
        const int b3v = __shfl_sync(0xffffffffu, q, lane * 4 + 3);
        if (lane < 8)
            aq[(size_t)slot * 1024 + qb * 8 + lane] =
                (b0v & 0xFF) | ((b1v & 0xFF) << 8) | ((b2v & 0xFF) << 16) | ((b3v & 0xFF) << 24);
    } else {
        #pragma unroll 1
        for (int pss = 0; pss < 32; ++pss) {
            const int r = row_base + pss;
            const uint8_t* rowp = base + (size_t)r * (3 * sbb);
            float sum = 0.0f;
            #pragma unroll 1
            for (int sbi = 0; sbi < 3; ++sbi)
                sum += gguf_iq::lane_dot_gguf_sb(d.c1, rowp + (size_t)sbi * sbb, sm.xs + sbi * 256, lane);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane == 0) h[(size_t)p * ROWS + r] = sum;
        }
    }
}

// down: 64 rows per block (8 waves x 8). q8 branch: 4 passes x 2 rows (DR=4; 8 sections per lane, 128 q8
// blocks over 16 lanes). Naive branch: 8 passes x 1 row, the k_expert_w2_gguf order bit for bit.
// Verified on gfx1030 (80 VGPR, 16,384 B LDS, 6 WG/WGP in both modes): CU mode -10.5% (0.753 -> 0.674 ms).
STRATA_RDNA2_CU_MODE __global__ void __launch_bounds__(256, 2) k_gguf_expdec_w2(const ExpDesc* __restrict__ tab,
                                                           const int* __restrict__ ids, const int* __restrict__ pl,
                                                           const int* __restrict__ aq, const half2* __restrict__ ad,
                                                           const float* __restrict__ h, float clamp_scale,
                                                           float* __restrict__ y, int dbg) {
    constexpr int ROWS = 768, COLS = 4096;  // dbg bit0 = force the naive branch
    union ExpdecW2Smem {
        struct {
            uint32_t lut[2048];  // the pair's codebook
            int xq[1024 + 128];  // +1 pad word per q8 block
            half2 xd[128];
        } q8;
        float xs[COLS];
    };
    __shared__ __align__(16) ExpdecW2Smem sm;
    const int slot = blockIdx.y;         // slab slot: 0..np-1 (pl[slot] = the global pair id p)
    const int p = pl ? pl[slot] : slot;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    bool q8p = gguf_iq::expdec_q8_code_ok(d.c1) && gguf_iq::expdec_q8_code_ok(d.c2) && (d.flags & 3) == 0;
    if (dbg & 1) q8p = false;
    const int sbb = gguf_iq::gguf_sb_bytes(d.c2);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int row_base = blockIdx.x * 64 + w * 8;
    if (q8p) {
        const int nw = gguf_iq::expdec_q8_lut_words(d.c2);
        for (int i = tid; i < nw; i += 256) sm.q8.lut[i] = gguf_iq::codebook_dev(d.c2)[i];
        for (int i = tid; i < 1024; i += 256) sm.q8.xq[i + (i >> 3)] = aq[(size_t)slot * 1024 + i];
        if (tid < 128) sm.q8.xd[tid] = ad[(size_t)slot * 128 + tid];
    } else {
        const float* hp = h + (size_t)p * COLS;
        for (int i = tid; i < COLS; i += 256) sm.xs[i] = act_relu2(hp[i], clamp_scale);
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    if (q8p) {
        const int sl = lane & 15;
        auto run_q8_w2 = [&]<int CODE>() {
            #pragma unroll 1
            for (int pss = 0; pss < 4; ++pss) {
                const int r = row_base + 2 * pss + (lane >> 4);
                const uint8_t* rowp = base + (size_t)r * (16 * sbb);
                float acc = 0.0f;
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    const int b = sl + 16 * j;
                    const half2 dsb = sm.q8.xd[b];
                    if ((__half_as_ushort(__low2half(dsb)) & 0x7FFFu) == 0u) continue;
                    acc += gguf_iq::dot_sb_q8_t<CODE>(rowp + (size_t)(b >> 3) * sbb, b & 7, sm.q8.xq + 9 * b, dsb, sm.q8.lut);
                }
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (sl == 0) y[(size_t)p * ROWS + r] = acc;
            }
        };
        switch (d.c2) {
            case gguf_iq::CODE_IQ3_XXS: run_q8_w2.template operator()<gguf_iq::CODE_IQ3_XXS>(); break;
            case gguf_iq::CODE_IQ3_S:   run_q8_w2.template operator()<gguf_iq::CODE_IQ3_S>(); break;
            case gguf_iq::CODE_IQ2_XXS: run_q8_w2.template operator()<gguf_iq::CODE_IQ2_XXS>(); break;
            case gguf_iq::CODE_IQ2_XS:  run_q8_w2.template operator()<gguf_iq::CODE_IQ2_XS>(); break;
            case gguf_iq::CODE_IQ2_S:   run_q8_w2.template operator()<gguf_iq::CODE_IQ2_S>(); break;
            default: break;
        }
    } else {
        #pragma unroll 1
        for (int pss = 0; pss < 8; ++pss) {
            const int r = row_base + pss;
            const uint8_t* rowp = base + (size_t)r * (16 * sbb);
            float sum = 0.0f;
            #pragma unroll 1
            for (int sbi = 0; sbi < 16; ++sbi)
                sum += gguf_iq::lane_dot_gguf_sb(d.c2, rowp + (size_t)sbi * sbb, sm.xs + sbi * 256, lane);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane == 0) y[(size_t)p * ROWS + r] = sum;
        }
    }
}

void set_expert_rows(int t) { g_cur_T = t; }
void set_expert_shapes(int w1r, int w2p, int int8) { g_w1r = w1r; g_w2p = w2p; g_expert_int8 = int8; }
void launch_expert_prep(const __nv_bfloat16* z, int T, ExpertScratch& sc, cudaStream_t st) {
    sc.z = z;  // the latent transform now happens inside the w1 kernel (no separate launch)
#if defined(STRATA_USE_HIP)
    int gdev = 0;
    if (cudaGetDevice(&gdev) == cudaSuccess && gdev >= 0 && gdev < 16) g_gs[gdev].r2_z_valid = false;
#endif
}
// run the pairs in d_pairs[0..np) (or all T*K10 pairs when d_pairs == nullptr); tab is indexed by expert id
void launch_expert_pairs(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                         const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st) {
    if (np <= 0) return;
    static const int x_skip = []() { const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_X_SKIP", "NCX_X_SKIP"); return v ? std::atoi(v) : 0; }();  // sp-moe experiment: 1 = skip the expert kernels (garbage output, upper bound of what a faster kernel can give)
    if (x_skip == 1) return;
    if (g_gguf_iq_mode) {
        gguf_sdot4_read_env();
        // gguf-sdot4: the grouped RDNA2 sdot4 K-major path (one weight decode per EXPERT, int8 latents) takes precedence
        // over the per-pair dp4a kernels whenever it accepts the rows (T >= mint, K-major kernel, scratch); the dp4a /
        // naive kernels below are the fallback (decode rows, NCX_GGUF_SDOT4=0).
        if (g_gguf_sdot4 > 0 && g_gguf_sdot4_codes_ok) {
            if (!g_grouped_dp4a && launch_expert_pairs_grouped(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
            if (g_gguf_sdot4_dbg & 1) {
                static int said = 0;
                if (said++ < 8) std::fprintf(stderr, "[nemochonk] gguf sdot4: %d pairs fall back to the per-pair kernels (T=%d, mint=%d)\n", np, g_cur_T,
                                             g_gguf_sdot4_mint);
            }
        }
        // gguf-expdec: EXPDEC q8_1 + dp4a path (default ON; NCX_GGUF_Q8=0 boots the naive kernels, no rebuild).
        static const int gguf_q8 = []() {
        const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GGUF_Q8", "NCX_GGUF_Q8");
        return v ? std::atoi(v) : 1;
    }();
        static const int gguf_q8_cap = []() {
            const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GGUF_Q8_MAXP", "NCX_GGUF_Q8_MAXP");
            return v ? std::atoi(v) : 49152;
        }();  // slab cap, pairs
        static const bool gguf_q8_note = [] {
            std::fprintf(stderr, "[nemochonk] gguf expdec: q8_1+dp4a expert path (NCX_GGUF_Q8 default 1; 0 = naive lane-dot)\n");
            return true;
        }();
        (void)gguf_q8_note;
        static const int gguf_q8_dbg = []() { const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GGUF_Q8_DBG", "NCX_GGUF_Q8_DBG"); return v ? std::atoi(v) : 0; }();
        const int w1n = gguf_q8_dbg & 1, w2n = (gguf_q8_dbg & 2) ? 1 : 0;  // bisect: 1 = w1 naive, 2 = w2 naive
        if (gguf_q8 && np <= gguf_q8_cap && gguf_q8_slab(np)) {
            if (g_probe) g_probe("x_prep");
            if (!w1n || w2n) k_gguf_z_q8<<<np, 256, 0, st>>>(sc.z, d_pairs, K10, g_gq8.zq, g_gq8.zd);
            if (g_expert_mode != 2) {
                const dim3 g1(4096 / 256, np);
                k_gguf_expdec_w1<<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, g_gq8.zq, g_gq8.zd, K10,
                                                     clamp_scale, g_gq8.aq, g_gq8.ad, sc.h, w1n | (w2n ? 2 : 0));
            }
            if (g_probe) g_probe("x_w1");
            if (g_expert_mode != 1) {
                const dim3 g2(768 / 64, np);
                k_gguf_expdec_w2<<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, g_gq8.aq, g_gq8.ad, sc.h, clamp_scale,
                                                     sc.y, w2n);
            }
            if (g_probe) g_probe("x_w2");
            return;
        }
        if (g_probe) g_probe("x_prep");
        if (g_expert_mode != 2) {
            const dim3 g1(4096 / 8, np);
            k_expert_w1_gguf<<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, K10, sc.h);
        }
        if (g_probe) g_probe("x_w1");
        if (g_expert_mode != 1) {
            const dim3 g2(768 / 8, np);
            k_expert_w2_gguf<<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.y);
        }
        if (g_probe) g_probe("x_w2");
        return;
    }
    if (!g_grouped_dp4a && launch_expert_pairs_grouped_h(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
    if (launch_expert_pairs_grouped(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
    if (g_probe) g_probe("x_prep");
    if (g_expert_i8 && sc.aq && sc.as) {
#if defined(STRATA_USE_HIP)
        if (g_cur_T >= 2 && g_cur_T <= 8 &&
            hipdedup::try_launch_dedup(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st, g_expert_mode, g_expert_i8)) {
            if (g_probe) g_probe("x_w2");
            return;
        }
#endif
        sm86q::launch_pairs_q(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st, g_expert_mode, g_expert_i8);
        if (g_probe) g_probe("x_w2");
        return;
    }
    if (g_expert_mode != 2) {
        const dim3 g1(4096 / (8 * g_w1r), np);
        if (g_expert_int8) {
            switch (g_w1r) {
                case 1: k_expert_w1q<1><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
                case 2: k_expert_w1q<2><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
                default: k_expert_w1q<4><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
            }
        } else switch (g_w1r) {
            case 1: k_expert_w1<1><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
            case 2: k_expert_w1<2><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
            default: k_expert_w1<4><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
        }
    }
    if (g_probe) g_probe("x_w1");
    if (g_expert_mode != 1) {
        const dim3 g2(768 / (8 * g_w2p), np);
        if (g_expert_int8) {
            switch (g_w2p) {
                case 1: k_expert_w2q<1><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
                case 2: k_expert_w2q<2><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
                default: k_expert_w2q<4><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
            }
        } else switch (g_w2p) {
            case 1: k_expert_w2<1><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
            case 2: k_expert_w2<2><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
            default: k_expert_w2<4><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
        }
    }
    if (g_probe) g_probe("x_w2");
}
void launch_expert_combine(const float* y, const float* wts, int T, int K10, __nv_bfloat16* z_out, cudaStream_t st) {
    k_expert_combine<<<T, 192, 0, st>>>(y, wts, K10, z_out);
    if (g_probe) g_probe("x_combine");
}
void launch_expert_combine_accum(const ExpDesc* tab, const int32_t* ids, const float* y, const float* wts, int T, int K10,
                                 float* z_acc, bool first_group, cudaStream_t st) {
    k_expert_combine_accum<<<T, 256, 0, st>>>(tab, ids, y, wts, K10, z_acc, first_group ? 1 : 0);
}
void launch_expert_combine_accum_f64(const ExpDesc* tab, const int32_t* ids, const float* y, const float* wts, int T, int K10,
                                     double* z_acc, bool first_group, cudaStream_t st) {
    k_expert_combine_accum_f64<<<T, 256, 0, st>>>(tab, ids, y, wts, K10, z_acc, first_group ? 1 : 0);
}
void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t st) {
    const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 65535);
    k_f32_to_bf16<<<blocks, 256, 0, st>>>(src, dst, n);
}
void launch_f64_to_bf16(const double* src, __nv_bfloat16* dst, size_t n, cudaStream_t st) {
    const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 65535);
    k_f64_to_bf16<<<blocks, 256, 0, st>>>(src, dst, n);
}
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st) {
    g_cur_T = T;
    launch_expert_prep(z, T, sc, st);
    launch_expert_pairs(tab, d_ids, nullptr, T * K10, K10, clamp_scale, e8p, sc, st);
    launch_expert_combine(sc.y, d_wts, T, K10, z_out, st);
}

// ------------------------------------------------------------------------------------------------
// Compressed trunk: S8_K tensors are re-laid out on the GPU as int8 q[N][K] + float eff[N][K/64] and applied with
// an int8 GEMV (M <= 8 tokens) or dequantised to BF16 scratch for cuBLAS (M > 8). The tensor is stored FWHT-rotated:
// W x = W' (H x), so the activation gets the 128-block Walsh-Hadamard transform first.
// ------------------------------------------------------------------------------------------------
__global__ void k_relayout_s8(const uint8_t* __restrict__ raw, int8_t* __restrict__ q, float* __restrict__ sc) {
    const size_t sb = blockIdx.x;
    const int t = threadIdx.x;  // 256
    const uint8_t* p = raw + sb * 262;
    q[sb * 256 + t] = (int8_t)p[6 + t];
    if (t < 4) {
        const float D = ld_half_le(p);
        sc[sb * 4 + t] = D * ((float)p[2 + t] * (1.0f / 255.0f));
    }
}
void launch_relayout_s8(const uint8_t* raw, size_t nsb, int8_t* q, float* sc, cudaStream_t st) {
    k_relayout_s8<<<(unsigned)nsb, 256, 0, st>>>(raw, q, sc);
}

// x bf16 [M,K] -> xh float [M,K] (FWHT128 per block when fwht)
__global__ void k_xprep(const __nv_bfloat16* __restrict__ x, int K, int fwht, float* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = __bfloat162float(x[(size_t)m * K + cb + tid]);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = v;
}
void launch_xprep(const __nv_bfloat16* x, int M, int K, bool fwht, float* xh, cudaStream_t st) {
    k_xprep<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, xh);
}
// nc-fastmtp: the same with the clamped relu^2 applied in float before the transform, exactly as the fused single-row GEMV (k_gemv_q8f<ACT>) does,
// so a row of a window gives the bits it gives alone (the bf16 round trip of nemochonk_clamped_relu2_inplace made them differ).
__global__ void k_xprep_act(const __nv_bfloat16* __restrict__ x, int K, int fwht, float cs, float* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = act_relu2(__bfloat162float(x[(size_t)m * K + cb + tid]), cs);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = v;
}
void launch_xprep_act(const __nv_bfloat16* x, int M, int K, bool fwht, float cs, float* xh, cudaStream_t st) {
    k_xprep_act<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, cs, xh);
}

// nc-fastmtp: RW weight rows per warp. A window's rows share every weight load AND every activation load across the RW rows, so the L1 traffic of
// the activations (the cost of an extra window row: 64 B of x per row per 16 weights) drops RW times. Each (row, m) keeps the exact arithmetic of the
// one-row kernel (same chunk order, same fmaf chain, same shuffle tree): the bits do not change.
template <int MT, int KT, int RW, typename OutT>
__global__ void k_gemv_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, const float* __restrict__ xh, int M, int N,
                          int K_unused, OutT* __restrict__ y) {
    constexpr int K = KT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    if (row0 >= N) return;
    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
    }
    const int8_t* qr[RW];
    const float* sr[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = min(row0 + r, N - 1);  // rows past N read the last row and are not written
        qr[r] = q + (size_t)row * K;
        sr[r] = sc + (size_t)row * (K >> 6);
    }
#if defined(STRATA_USE_HIP)
    #pragma unroll 1
#else
    #pragma unroll
#endif
    for (int c = 0; c < K; c += 512) {
        const int base = c + lane * 16;
        uint4 qq[RW];
        float e[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            qq[r] = nemochonk_ldcs_u4(reinterpret_cast<const uint4*>(qr[r] + base));
            e[r] = sr[r][base >> 6];
        }
#if defined(STRATA_USE_HIP)
        #pragma unroll 1
#else
        #pragma unroll
#endif
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const float4* xp = reinterpret_cast<const float4*>(xh + (size_t)m * K + base);
                float4 xv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) xv[i] = xp[i];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[r]);
                    float s = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s = fmaf((float)qb[4 * i + 0], xv[i].x, s);
                        s = fmaf((float)qb[4 * i + 1], xv[i].y, s);
                        s = fmaf((float)qb[4 * i + 2], xv[i].z, s);
                        s = fmaf((float)qb[4 * i + 3], xv[i].w, s);
                    }
                    acc[r][m] = fmaf(e[r], s, acc[r][m]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float a = acc[r][m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && m < M && row0 + r < N) y[(size_t)m * N + row0 + r] = cvt_out<OutT>(a);
        }
    }
}
template <typename OutT>
static void gemv_dispatch(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, OutT* y, cudaStream_t st) {
    static const int rw_env = []() { const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GEMV_RW", "NCX_GEMV_RW"); return v ? std::atoi(v) : 4; }();
    int RWV = (M >= 2 && rw_env >= 4) ? 4 : ((M >= 2 && rw_env >= 2) ? 2 : 1);
#if defined(STRATA_USE_HIP)
    if (M >= 5 && RWV > 2) RWV = 2;
#endif
    const dim3 grid((N + 8 * RWV - 1) / (8 * RWV));
#if defined(STRATA_USE_HIP)
#define NEMOCHONK_GEMV_MT(MTV, KTV)                                                                                \
    do {                                                                                                     \
        if (RWV == 4) { if constexpr (MTV < 8) k_gemv_q8<MTV, KTV, 4, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y); } \
        else if (RWV == 2) k_gemv_q8<MTV, KTV, 2, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);      \
        else k_gemv_q8<MTV, KTV, 1, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);                    \
    } while (0)
#else
#define NEMOCHONK_GEMV_MT(MTV, KTV)                                                                                \
    do {                                                                                                     \
        if (RWV == 4) k_gemv_q8<MTV, KTV, 4, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);           \
        else if (RWV == 2) k_gemv_q8<MTV, KTV, 2, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);      \
        else k_gemv_q8<MTV, KTV, 1, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);                    \
    } while (0)
#endif
#define NEMOCHONK_GEMV_K(MTV)                                                                   \
    switch (K) {                                                                          \
        case 1536: NEMOCHONK_GEMV_MT(MTV, 1536); break;                                         \
        case 3072: NEMOCHONK_GEMV_MT(MTV, 3072); break;                                         \
        case 4096: NEMOCHONK_GEMV_MT(MTV, 4096); break;                                         \
        case 6144: NEMOCHONK_GEMV_MT(MTV, 6144); break;                                         \
        case 12288: NEMOCHONK_GEMV_MT(MTV, 12288); break;                                       \
        default: std::fprintf(stderr, "gemv: unsupported K=%d\n", K); std::abort();       \
    }
    if (M <= 1) { NEMOCHONK_GEMV_K(1) }
    else if (M <= 2) { NEMOCHONK_GEMV_K(2) }
    else if (M <= 4) { NEMOCHONK_GEMV_K(4) }
    else { NEMOCHONK_GEMV_K(8) }
#undef NEMOCHONK_GEMV_K
#undef NEMOCHONK_GEMV_MT
}
void launch_gemv_q8_bf16(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    gemv_dispatch<__nv_bfloat16>(q, sc, xh, M, N, K, y, st);
}
void launch_gemv_q8_f32(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, float* y, cudaStream_t st) {
    gemv_dispatch<float>(q, sc, xh, M, N, K, y, st);
}

// Fused single-token GEMV: the block first turns x (bf16) into float in smem - optionally through the clamped relu^2 and the
// 128-point Hadamard transform - then every warp does its rows of the int8 matrix. Saves the xprep / relu^2 launches.
template <int KT, bool ACT, typename OutT, bool WR = false>
__global__ void k_gemv_q8f(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N, int fwht,
                           float clamp_scale, OutT* __restrict__ y, WrArgs wr) {
    constexpr int K = KT, NC = K / 512;
    __shared__ __align__(16) float xs[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    // sp-trunk: the weight words of the row are requested first, so the DRAM latency overlaps the activation prologue (same arithmetic as before)
    uint4 qq[NC];
    float ee[NC];
    if (row < N) {
        const int8_t* qr0 = q + (size_t)row * K;
        const float* sr0 = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[c] = nemochonk_ldcs_u4(reinterpret_cast<const uint4*>(qr0 + base));
            ee[c] = sr0[base >> 6];
        }
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: x is the output of the previous kernel; the weights above are not
    for (int ch = warp; ch < K / 128; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (row >= N) return;
    float acc = 0.f;
    #pragma unroll
    for (int cc = 0; cc < NC; ++cc) {
        const int c = cc * 512;
        const int base = c + lane * 16;
        const float e = ee[cc];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[cc]);
        const float4* xp = reinterpret_cast<const float4*>(xs + base);
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 xv = xp[i];
            s = fmaf((float)qb[4 * i + 0], xv.x, s);
            s = fmaf((float)qb[4 * i + 1], xv.y, s);
            s = fmaf((float)qb[4 * i + 2], xv.z, s);
            s = fmaf((float)qb[4 * i + 3], xv.w, s);
        }
        acc = fmaf(e, s, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if constexpr (WR) {
            // sp-trunk: the residual write of the wide streams (nemochonk_wide_write, T = 1) fused into the epilogue via wide_hc primitive
            float u = wide_hc::bf16_round(acc);
            if (wr.extra) u += __bfloat162float(wr.extra[row]);
            wide_hc::WideHcConfig hc_cfg{};
            hc_cfg.num_streams = 3;
            hc_cfg.max_forget = wr.mf;
            hc_cfg.param_mode = wide_hc::ParamMode::Logit;
            const float w0 = wide_hc::resolve_write_factor(wr.wp[0], hc_cfg);
            const float w1 = wide_hc::resolve_write_factor(wr.wp[1], hc_cfg);
            const float w2 = wide_hc::resolve_write_factor(wr.wp[2], hc_cfg);
            const float r0 = wide_hc::resolve_retain_factor(wr.rp[0], hc_cfg);
            const float r1 = wide_hc::resolve_retain_factor(wr.rp[1], hc_cfg);
            const float r2 = wide_hc::resolve_retain_factor(wr.rp[2], hc_cfg);
            wr.streams[row] = wide_hc::update_stream_elem(wr.streams[row], u, r0, w0, true);
            wr.streams[N + row] = wide_hc::update_stream_elem(wr.streams[N + row], u, r1, w1, true);
            wr.streams[2 * N + row] = wide_hc::update_stream_elem(wr.streams[2 * N + row], u, r2, w2, true);
        } else {
            y[row] = cvt_out<OutT>(acc);
        }
    }
}
// sp-trunk: L2 warm-up. A kernel on a side stream reads the weights of the NEXT layer while the current layer's latency-bound chain runs, so that
// the trunk GEMVs find their rows in L2 instead of paying the cold DRAM start (a cold 57 MB read costs 60 us, 20 us of it fixed ramp).
__global__ void __launch_bounds__(256) k_l2_prefetch(const uint4* __restrict__ p, size_t n16, unsigned* __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n16; i += stride) { const uint4 a = p[i]; acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
// variant with the PTX prefetch hint (no registers held, no waiting on the data): one 128 B line per request
__global__ void __launch_bounds__(256) k_l2_prefetch_ptx(const uint8_t* __restrict__ p, size_t nlines) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nlines; i += stride)
#if !defined(STRATA_USE_HIP)  // PTX prefetch hint: NVIDIA only (HIP has no PTX; the hint is a no-op there, NCX_PF_PTX is opt-in anyway)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + i * 128));
#else
        (void)p;
#endif
}
void launch_l2_prefetch(const void* p, size_t bytes, unsigned* sink, int blocks, cudaStream_t st) {
    static const bool use_ptx = []() { const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_PF_PTX", "NCX_PF_PTX"); return v != nullptr && std::atoi(v) != 0; }();
    if (use_ptx) {
        if (bytes >= 128) k_l2_prefetch_ptx<<<blocks, 256, 0, st>>>(reinterpret_cast<const uint8_t*>(p), bytes / 128);
        return;
    }
    const size_t n16 = bytes / 16;
    if (n16 == 0) return;
    k_l2_prefetch<<<blocks, 256, 0, st>>>(reinterpret_cast<const uint4*>(p), n16, sink);
}
bool gemv_fused_supported(int K) { return K == 1536 || K == 3072 || K == 4096 || K == 6144; }
#include "nemochonk_sm86_trunk.cuh"
#if !defined(STRATA_USE_HIP)
#include "nemochonk_oldtc.cuh"  // sp-pp-old: FP16 tensor-core prefill helpers for sm_70 / sm_75
#endif
#include "nemochonk_pp_trunk.cuh"
#include "nemochonk_pp_trunk_dp4a.cuh"
#include "nemochonk_qsub_trunk.cuh"
#include "nemochonk_hip_trunk.cuh"
#if defined(STRATA_USE_HIP)
#include "nemochonk_hip_gemm.cuh"  // AMD: native Wave32 INT8 WMMA (gfx11/12) & fdot2 (gfx103x) prefill GEMM for S8_K and S4_K
#endif
void launch_gemv_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (code == DC_MX) {
        if (act ? hipq::try_launch_mxh<true, __nv_bfloat16>(raw, hi, x, M, N, K, fwht, cs, y, st)
                : hipq::try_launch_mxh<false, __nv_bfloat16>(raw, hi, x, M, N, K, fwht, cs, y, st))
            return;
    }
    if (code == DC_S4) {
        if (act ? hipq::try_launch_lds_tb<DC_S4, true, __nv_bfloat16>(raw, nullptr, sd, su, x, M, N, K, fwht, cs, y, st)
                : hipq::try_launch_lds_tb<DC_S4, false, __nv_bfloat16>(raw, nullptr, sd, su, x, M, N, K, fwht, cs, y, st))
            return;
    }
#endif
    if (code == DC_S4) qsub::launch_dg_code<DC_S4, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_S3) qsub::launch_dg_code<DC_S3, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_MX) qsub::launch_dg_code<DC_MX, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
}
void launch_gemv_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                          const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (code == DC_MX && hipq::try_launch_mxh<false, float>(raw, hi, x, M, N, K, fwht, 0.f, y, st)) return;
    if (code == DC_S4 && hipq::try_launch_lds_tb<DC_S4, false, float>(raw, nullptr, sd, su, x, M, N, K, fwht, 0.f, y, st)) return;
#endif
    if (code == DC_S4) qsub::launch_dg_code<DC_S4, float>(raw, hi, sd, su, x, M, N, K, fwht, false, 0.f, y, st);
    else if (code == DC_S3) qsub::launch_dg_code<DC_S3, float>(raw, hi, sd, su, x, M, N, K, fwht, false, 0.f, y, st);
    else if (code == DC_MX) qsub::launch_dg_code<DC_MX, float>(raw, hi, sd, su, x, M, N, K, fwht, false, 0.f, y, st);
}
template <bool ACT, typename OutT>
static void gemv_fused_dispatch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
    if (g_trunk_dp) { sm86q::launch_dm<ACT, OutT>(q, sc, x, 1, N, K, fwht, cs, y, st); return; }
    switch (K) {
        case 1536: ncpdl::launch(k_gemv_q8f<1536, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 3072: ncpdl::launch(k_gemv_q8f<3072, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 4096: ncpdl::launch(k_gemv_q8f<4096, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 6144: ncpdl::launch(k_gemv_q8f<6144, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        default: std::fprintf(stderr, "fused gemv: unsupported K=%d\n", K); std::abort();
    }
}
void launch_gemv_q8f_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                          cudaStream_t st) {
    if (act) gemv_fused_dispatch<true, __nv_bfloat16>(q, sc, x, N, K, fwht, cs, y, st);
    else gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, N, K, fwht, cs, y, st);
}
void launch_gemv_q8f_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float* y, cudaStream_t st) {
    gemv_fused_dispatch<false, float>(q, sc, x, N, K, fwht, 0.f, y, st);
}
// sp-trunk: fused GEMV + residual write (x -> W x -> bf16 -> update of the wide streams); K = 1536 / 3072 / 4096 / 6144
template <bool ACT>
static void gemv_write_dispatch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, const WrArgs& wr, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
    __nv_bfloat16* yn = nullptr;
    switch (K) {
        case 1536: ncpdl::launch(k_gemv_q8f<1536, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 3072: ncpdl::launch(k_gemv_q8f<3072, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 4096: ncpdl::launch(k_gemv_q8f<4096, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 6144: ncpdl::launch(k_gemv_q8f<6144, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        default: std::fprintf(stderr, "fused gemv+write: unsupported K=%d\n", K); std::abort();
    }
}
void launch_gemv_q8f_write(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, const WrArgs& wr, cudaStream_t st) {
    if (act) gemv_write_dispatch<true>(q, sc, x, N, K, fwht, cs, wr, st);
    else gemv_write_dispatch<false>(q, sc, x, N, K, fwht, cs, wr, st);
}
// Ampere class: 1..8 rows with dp4a (ncx_sm86_trunk.cuh); the same arithmetic for every row count (K = 1536 / 3072 / 4096 / 6144)
// sp-trunk: plane scratch of the dp4a trunk GEMV, one slot for `main_st` and one for `second_st` (the mixer branch); called once at load
void dm_set_global(bool on) { sm86q::g_dm_global = on; }
void dm_init_slots(cudaStream_t second_st) {
    if (sm86q::dm_slots_ready()) return;
    for (int i = 0; i < 2; ++i) {
        sm86q::DmSlot& s = sm86q::g_dm_slot[i];
        cudaMalloc(&s.xh, (size_t)8 * 12288);
        cudaMalloc(&s.xl, (size_t)8 * 12288);
        cudaMalloc(&s.xsc, (size_t)8 * 96 * sizeof(float));
    }
    sm86q::g_dm_stream1 = second_st;
#if defined(STRATA_USE_HIP)
    (void)hipdedup::ensure_scratch();
#endif
    (void)0;
}
bool gemv_dm_supported(int K) { return g_trunk_dp && (K == 1536 || K == 3072 || K == 4096 || K == 6144 || K == 12288); }
void launch_gemv_dm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                         cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (act ? hipq::try_launch_lds_tb<DC_S8, true, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, cs, y, st)
            : hipq::try_launch_lds_tb<DC_S8, false, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, cs, y, st))
        return;
#endif
    if (act) sm86q::launch_dm<true, __nv_bfloat16>(q, sc, x, M, N, K, fwht, cs, y, st);
    else sm86q::launch_dm<false, __nv_bfloat16>(q, sc, x, M, N, K, fwht, cs, y, st);
}
void launch_gemv_dm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (hipq::try_launch_lds_tb<DC_S8, false, float>(q, sc, nullptr, nullptr, x, M, N, K, fwht, 0.f, y, st)) return;
#endif
    sm86q::launch_dm<false, float>(q, sc, x, M, N, K, fwht, 0.f, y, st);
}

// ncx gbench: trunk GEMV variants on the real shapes with rotating weight buffers (the memory-side cache must not serve the repeats)
int gemv_bench_main() {
    struct Shape { int N, K; const char* what; };
    const Shape shapes[] = {{18528, 3072, "gdp in"}, {3072, 1536, "gdp wo"}, {4096, 3072, "dsa wq / shared w1"}, {3072, 4096, "dsa wo / shared w2"},
                            {12288, 3072, "dense w1"}, {3072, 12288, "dense w2"}, {262144, 3072, "lm head"}};
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    {   // host-side cost of one launch of a real kernel (tiny grid, so the GPU is never the limit)
        int8_t* q = nullptr; float* sc = nullptr; __nv_bfloat16 *x = nullptr, *y = nullptr;
        cudaMalloc(&q, 64 * 1536); cudaMalloc(&sc, 64 * 24 * 4); cudaMalloc(&x, 1536 * 2); cudaMalloc(&y, 64 * 2);
        cudaMemset(q, 1, 64 * 1536); cudaMemset(sc, 0, 64 * 24 * 4); cudaMemset(x, 0, 3072);
        for (int w = 0; w < 200; ++w) gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, 64, 1536, true, 0.f, y, 0);
        cudaDeviceSynchronize();
        const int n = 3000;
        auto t0 = std::chrono::steady_clock::now();
        for (int w = 0; w < n; ++w) gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, 64, 1536, true, 0.f, y, 0);
        auto t1 = std::chrono::steady_clock::now();
        cudaDeviceSynchronize();
        auto t2 = std::chrono::steady_clock::now();
        std::printf("host launch cost of k_gemv_q8f (tiny grid): issue %.2f us/launch, with sync %.2f us/launch\n",
                    std::chrono::duration<double, std::micro>(t1 - t0).count() / n, std::chrono::duration<double, std::micro>(t2 - t0).count() / n);
        cudaFree(q); cudaFree(sc); cudaFree(x); cudaFree(y);
    }
    for (const Shape& s : shapes) {
        if (!gemv_fused_supported(s.K)) continue;
        const size_t wb = (size_t)s.N * s.K;
        const char* gb_env = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GB_MB", "NCX_GB_MB");
        const int nb = (int)std::max<size_t>(1, (size_t)(gb_env ? std::atoi(gb_env) : 768) * (1u << 20) / wb);
        std::vector<int8_t*> q((size_t)nb);
        std::vector<float*> sc((size_t)nb);
        for (int i = 0; i < nb; ++i) {
            cudaMalloc(&q[(size_t)i], wb);
            cudaMalloc(&sc[(size_t)i], wb / 64 * 4);
            cudaMemset(q[(size_t)i], 0x11 + i, wb);
            std::vector<float> h(wb / 64, 0.01f);
            cudaMemcpy(sc[(size_t)i], h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        }
        __nv_bfloat16 *x = nullptr, *y = nullptr;
        cudaMalloc(&x, (size_t)s.K * 2);
        cudaMalloc(&y, (size_t)s.N * 2);
        {
            std::vector<uint16_t> hx((size_t)s.K);
            for (size_t i = 0; i < hx.size(); ++i) { const float f = 0.5f * std::sin(0.37f * (float)i); uint32_t u; std::memcpy(&u, &f, 4); hx[i] = (uint16_t)(u >> 16); }
            cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        }
        const double mb = (double)wb * (1.0 + 4.0 / 64.0) / 1e6;
        std::printf("N=%d K=%d (%s) %.1f MB\n", s.N, s.K, s.what, mb);
        auto run = [&](const char* name, auto&& fn) {
            const int it = 60;
            for (int w = 0; w < 6; ++w) fn(w % nb);
            cudaEventRecord(a, 0);
            for (int w = 0; w < it; ++w) fn(w % nb);
            cudaEventRecord(b, 0);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            std::vector<uint16_t> hy(8);
            cudaMemcpy(hy.data(), y, 16, cudaMemcpyDeviceToHost);
            std::printf("   %-28s %8.1f us  %6.0f GB/s\n", name, 1000.0 * ms / it, mb * 1e6 / (1e-3 * ms / it) / 1e9);
        };
        const bool fw = true;
        run("current k_gemv_q8f", [&](int i) { gemv_fused_dispatch<false, __nv_bfloat16>(q[(size_t)i], sc[(size_t)i], x, s.N, s.K, fw, 0.f, y, 0); });
        if (s.K != 12288) {
            run("sm86 dm (x16)", [&](int i) { sm86q::launch_dm<false, __nv_bfloat16>(q[(size_t)i], sc[(size_t)i], x, 1, s.N, s.K, fw, 0.f, y, 0); });
            for (int rw : {1, 2, 4})
                for (int x16 : {1, 0}) {
                    char nm[64];
                    std::snprintf(nm, sizeof nm, "hip q8h rw=%d %s", rw, x16 ? "x16" : "x8");
                    run(nm, [&](int i) { hipq::launch_h<false, __nv_bfloat16>(rw, x16 != 0, q[(size_t)i], sc[(size_t)i], x, s.N, s.K, fw, 0.f, y, 0); });
                }
        }
        for (int i = 0; i < nb; ++i) { cudaFree(q[(size_t)i]); cudaFree(sc[(size_t)i]); }
        cudaFree(x);
        cudaFree(y);
    }
    return 0;
}

// CPU-computed expert outputs go into their pair rows of the y buffer (the combine kernel then sums all ten per token)
__global__ void k_scatter_rows(const float* __restrict__ src, const int* __restrict__ pidx, int n, float* __restrict__ y) {
    const int r = blockIdx.x;
    if (r >= n) return;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) y[(size_t)pidx[r] * 768 + j] = src[(size_t)r * 768 + j];
}
__global__ void __launch_bounds__(256, 2)
k_copy_router_lat_mapped(const int32_t* __restrict__ d_ids, int32_t* __restrict__ d_ids_m, int P,
                         const uint32_t* __restrict__ d_lat2, uint32_t* __restrict__ d_lat2_m, int n_lat2) {
    const int tid = (int)threadIdx.x;
    if (tid < P) d_ids_m[tid] = d_ids[tid];
    for (int i = tid; i < n_lat2; i += 256) d_lat2_m[i] = d_lat2[i];
    __threadfence_system();
}
void launch_copy_router_lat_mapped(const int32_t* d_ids, int32_t* d_ids_m, int P,
                                   const __nv_bfloat16* d_lat, uint16_t* d_lat_m, int n_lat,
                                   cudaStream_t st) {
    k_copy_router_lat_mapped<<<1, 256, 0, st>>>(
        d_ids, d_ids_m, P,
        reinterpret_cast<const uint32_t*>(d_lat), reinterpret_cast<uint32_t*>(d_lat_m),
        d_lat_m ? (n_lat >> 1) : 0);
}
__global__ void __launch_bounds__(256, 2)
k_copy_tab_mapped(const uint4* __restrict__ src, uint4* __restrict__ dst, int n_u4) {
    for (int i = (int)threadIdx.x; i < n_u4; i += 256) dst[i] = src[i];
}
void launch_copy_tab_mapped(const ExpDesc* d_src_m, ExpDesc* d_dst, int count, cudaStream_t st) {
    static_assert((sizeof(ExpDesc) % 16) == 0, "ExpDesc must be 16B aligned");
    const int n_u4 = count * (int)(sizeof(ExpDesc) / 16);
    k_copy_tab_mapped<<<1, 256, 0, st>>>(reinterpret_cast<const uint4*>(d_src_m), reinterpret_cast<uint4*>(d_dst), n_u4);
}
void launch_scatter_rows(const float* src, const int* pidx, int n, float* y, cudaStream_t st) {
    if (n > 0) k_scatter_rows<<<n, 256, 0, st>>>(src, pidx, n, y);
}

// kbench helper: plain 16-byte streaming read of the selected slabs (upper bound of what any expert kernel can reach at this size)
__global__ void k_stream_slabs(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, int np, const uint32_t* __restrict__ nbytes,
                               unsigned long long* __restrict__ sink) {
    const int p = blockIdx.y;
    if (p >= np) return;
    const uint4* b = reinterpret_cast<const uint4*>(tab[ids[p]].base);
    const uint32_t n16 = nbytes[p] / 16;
    unsigned long long acc = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) {
        const uint4 v = nemochonk_ldcs_u4(b + i);
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x123456789ull) sink[0] = acc;
}
void launch_stream_slabs(const ExpDesc* tab, const int* ids, int np, const uint32_t* nbytes, unsigned long long* sink, int blocks_x, cudaStream_t st) {
    k_stream_slabs<<<dim3(blocks_x, np), 256, 0, st>>>(tab, ids, np, nbytes, sink);
}

// Draft head helper: per row of n floats -> top-8 positions + values (descending) and the softmax maximum 1 / sum(exp(x - max)).
// One block of 256 threads per row; 8 block-wide argmax rounds that skip the already chosen positions.
__global__ void k_top8_softmax(const float* __restrict__ lg, int n, int* __restrict__ top_pos, float* __restrict__ top_val, float* __restrict__ pmax) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int chosen[8];
    __shared__ float red[256];
    __shared__ int redi[256];
    const float* row = lg + (size_t)blockIdx.x * n;
    const int tid = threadIdx.x;
    for (int r = 0; r < 8; ++r) {
        float bv = -3.0e38f;
        int bi = -1;
        for (int i = tid; i < n; i += 256) {
            bool skip = false;
            for (int c = 0; c < r; ++c) skip |= (chosen[c] == i);
            const float v = row[i];
            if (!skip && v > bv) { bv = v; bi = i; }
        }
        red[tid] = bv;
        redi[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = red[tid + s];
                const int oi = redi[tid + s];
                if (ov > red[tid] || (ov == red[tid] && oi >= 0 && (redi[tid] < 0 || oi < redi[tid]))) { red[tid] = ov; redi[tid] = oi; }
            }
            __syncthreads();
        }
        if (tid == 0) { chosen[r] = redi[0]; sv[r] = red[0]; si[r] = redi[0]; }
        __syncthreads();
    }
    const float mx = sv[0];
    float se = 0.f;
    for (int i = tid; i < n; i += 256) se += __expf(row[i] - mx);
    red[tid] = se;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) pmax[blockIdx.x] = 1.0f / red[0];
    if (tid < 8) {
        top_pos[blockIdx.x * 8 + tid] = si[tid];
        top_val[blockIdx.x * 8 + tid] = sv[tid];
    }
}
void launch_top8_softmax(const float* lg, int rows, int n, int* top_pos, float* top_val, float* pmax, cudaStream_t st) {
    k_top8_softmax<<<rows, 256, 0, st>>>(lg, n, top_pos, top_val, pmax);
}

// q8 -> BF16 [N,K] (with the inverse FWHT128 over the columns), block per row
__global__ void k_dequant_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __nv_bfloat16* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = __float2bfloat16_rn(v);
        __syncthreads();
    }
}
void launch_dequant_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st) {
    k_dequant_q8<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out);
}

// nc-fastmtp: the indexer's top-k rows come out of k_dsa_radix_topk / k_dsa_emit11 in the order threads won an atomicAdd, so the
// attention summed the chosen keys in a different order from run to run (and from a window to a single row). Sort every row ascending
// (the set is exact; invalid -1 entries go last) so the bits depend only on the data. One block per row, n <= 2048.
__global__ void k_sort_topk_rows(int32_t* __restrict__ rows, int topk) {
    __shared__ int32_t s[2048];
    int32_t* r = rows + (size_t)blockIdx.x * topk;
    const int tid = threadIdx.x;  // 1024 threads, two elements each
    for (int i = tid; i < 2048; i += 1024) {
        int32_t v = i < topk ? r[i] : 0x7fffffff;
        s[i] = v < 0 ? 0x7fffffff : v;
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < 2048; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool up = (i & k) == 0;
                    const int32_t a = s[i], b = s[ixj];
                    if ((a > b) == up) { s[i] = b; s[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += 1024) r[i] = s[i] == 0x7fffffff ? -1 : s[i];
}
void launch_sort_topk_rows(int32_t* rows, int nrows, int topk, cudaStream_t st) {
    if (topk > 2048) { std::fprintf(stderr, "launch_sort_topk_rows: topk %d > 2048\n", topk); std::abort(); }
    k_sort_topk_rows<<<nrows, 1024, 0, st>>>(rows, topk);
}

__device__ __forceinline__ uint32_t nemochonk_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
// nc-fastmtp: deterministic exact top-k of the indexer scores, one block per row, rows up to 8192 keys.
// The indexer score is sum_h w_h relu(dot_h), so many positions score exactly 0 and tie at the k-th place; the library selection
// kept whichever tied positions won an atomicAdd, so a row's keys changed from run to run and between a window and a single row.
// Here: the same 4-pass radix search finds the threshold key and how many keys equal to it are needed, then ONE ordered pass emits
// the keys above the threshold and the FIRST needed tied keys by position, ascending. The output is sorted and tie-stable.
__global__ void k_topk_det(const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;  // 256
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }
    const float* s_row = scores + (int64_t)t * stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_rem, s_out, s_ties;
    __shared__ uint32_t s_wsel[8], s_weq[8];
    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_out = 0; s_ties = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            const uint32_t key = nemochonk_ord_u32(s_row[j]);
            if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem, chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const uint32_t need_ties = s_rem;
    const int lane = tid & 31, warp = tid >> 5;
    for (int base = 0; base < kv_len; base += blockDim.x) {
        const int j = base + tid;
        uint32_t gt = 0, eq = 0;
        if (j < kv_len) {
            const uint32_t key = nemochonk_ord_u32(s_row[j]);
            gt = key > thresh;
            eq = key == thresh;
        }
        const uint32_t bq = __ballot_sync(0xffffffffu, eq);
        const uint32_t bg = __ballot_sync(0xffffffffu, gt);
        const uint32_t below = (1u << lane) - 1u;
        if (lane == 0) { s_weq[warp] = __popc(bq); }
        __syncthreads();
        // ties taken before this thread = the chunk's ties in lower warps and lanes, on top of the earlier chunks'
        uint32_t eq_before = s_ties + __popc(bq & below);
        for (int w = 0; w < warp; ++w) eq_before += s_weq[w];
        const bool take_eq = eq && eq_before < need_ties;
        const uint32_t sel = gt || take_eq;
        const uint32_t bs = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wsel[warp] = __popc(bs);
        __syncthreads();
        uint32_t pos = s_out + __popc(bs & below);
        for (int w = 0; w < warp; ++w) pos += s_wsel[w];
        if (sel && (int)pos < topk) dst[pos] = j;
        (void)bg;
        __syncthreads();
        if (tid == 0) {
            uint32_t ts = 0, so = 0;
            for (int w = 0; w < 8; ++w) { ts += s_weq[w]; so += s_wsel[w]; }
            s_ties += ts;
            s_out += so;
        }
        __syncthreads();
    }
}
void launch_topk_det(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    k_topk_det<<<T, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk);
}

#include "nemochonk_mtp_kernels.cuh"

// Section 5 helper: decode n elements of a [1, n] row into floats (and the fwht'ed x dot) - used by ncx s5check
}  // namespace nemochonk

#include "nemochonk_gdp_prefill.cuh"
#include "nemochonk_dsa_prefill.cuh"

namespace nemochonk {

void launch_gdp_prefill_fused(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                              const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                              float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                              void* wy_ws, size_t wy_ws_bytes,
                              int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    gdppp::launch_gdp_prefill_fused_impl(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias, ssm, o_norm_w, d_o, d_onorm,
                                         wy_ws, wy_ws_bytes, T, H, decay_lower_bound, eps, st);
}

void launch_gdp_verify_ro(const GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                          int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    gdppp::launch_gdp_verify_ro_impl(desc, o_norm_w, d_o, d_onorm, T, H, decay_lower_bound, eps, st);
}

void launch_gdp_commit(const GdpCommitDesc* d_descs, int n_layers, int n_commit, int H, float decay_lower_bound, cudaStream_t st) {
    gdppp::launch_gdp_commit_impl(d_descs, n_layers, n_commit, H, decay_lower_bound, st);
}

// ------------------------------------------------------------------------------------------------
// Fused wide-residual step: write (update [+ extra_update]) into 3 wide streams + 0, 1, or 2
// wide-read + RMSNorm outputs from the updated register values in ONE PDL-overlapped launch.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float ws_bf16_round(float x) {
    return wide_hc::bf16_round(x);
}
__device__ __forceinline__ float2 ws_bf162_to_f32x2(uint32_t bits) {
    float a = 0.0f, b = 0.0f;
    wide_hc::bf16x2_to_f32x2(bits, a, b);
    return make_float2(a, b);
}
__device__ __forceinline__ uint32_t ws_f32x2_to_bf162(float a, float b) {
    return wide_hc::f32x2_to_bf16x2_bits(a, b);
}

template <int K4, int NREADS, bool DO_WRITE>
__global__ void __launch_bounds__(256) k_wide_step_v4(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_param,
    const float* __restrict__ ret_param,
    float max_forget,
    const float* __restrict__ rp0, const __nv_bfloat16* __restrict__ nw0, __nv_bfloat16* __restrict__ out0,
    const float* __restrict__ rp1, const __nv_bfloat16* __restrict__ nw1, __nv_bfloat16* __restrict__ out1,
    int H, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;

    wide_hc::WideHcConfig hc_cfg{};
    hc_cfg.num_streams = 3;
    hc_cfg.max_forget = max_forget;
    hc_cfg.eps = eps;
    hc_cfg.param_mode = wide_hc::ParamMode::Logit;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 1.f, r1 = 1.f, r2 = 1.f;
    if constexpr (DO_WRITE) {
#if defined(STRATA_USE_HIP)
        w0 = wide_hc::resolve_write_factor(write_param[0], hc_cfg);
        w1 = wide_hc::resolve_write_factor(write_param[1], hc_cfg);
        w2 = wide_hc::resolve_write_factor(write_param[2], hc_cfg);
        r0 = wide_hc::resolve_retain_factor(ret_param[0], hc_cfg);
        r1 = wide_hc::resolve_retain_factor(ret_param[1], hc_cfg);
        r2 = wide_hc::resolve_retain_factor(ret_param[2], hc_cfg);
#else
        w0 = 2.0f * gdppp::fm_sigmoid(write_param[0]);
        w1 = 2.0f * gdppp::fm_sigmoid(write_param[1]);
        w2 = 2.0f * gdppp::fm_sigmoid(write_param[2]);
        r0 = 1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[0]);
        r1 = 1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[1]);
        r2 = 1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[2]);
#endif
    }
    float f0a = 0.f, f0b = 0.f, f0c = 0.f;
    float f1a = 0.f, f1b = 0.f, f1c = 0.f;
    uint2 wreg0[K4];
    uint2 wreg1[NREADS >= 2 ? K4 : 1];
    if constexpr (NREADS >= 1) {
#if defined(STRATA_USE_HIP)
        f0a = wide_hc::resolve_read_factor(rp0[0], hc_cfg);
        f0b = wide_hc::resolve_read_factor(rp0[1], hc_cfg);
        f0c = wide_hc::resolve_read_factor(rp0[2], hc_cfg);
#else
        f0a = gdppp::fm_sigmoid(rp0[0]);
        f0b = gdppp::fm_sigmoid(rp0[1]);
        f0c = gdppp::fm_sigmoid(rp0[2]);
#endif
        const uint2* p0 = reinterpret_cast<const uint2*>(nw0);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            wreg0[k] = (i < H4) ? p0[i] : make_uint2(0u, 0u);
        }
    }
    if constexpr (NREADS >= 2) {
#if defined(STRATA_USE_HIP)
        f1a = wide_hc::resolve_read_factor(rp1[0], hc_cfg);
        f1b = wide_hc::resolve_read_factor(rp1[1], hc_cfg);
        f1c = wide_hc::resolve_read_factor(rp1[2], hc_cfg);
#else
        f1a = gdppp::fm_sigmoid(rp1[0]);
        f1b = gdppp::fm_sigmoid(rp1[1]);
        f1c = gdppp::fm_sigmoid(rp1[2]);
#endif
        const uint2* p1 = reinterpret_cast<const uint2*>(nw1);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            wreg1[k] = (i < H4) ? p1[i] : make_uint2(0u, 0u);
        }
    }

    ncpdl::trigger();
    ncpdl::wait();

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    const uint2* u4 = DO_WRITE ? (reinterpret_cast<const uint2*>(update) + (int64_t)t * H4) : nullptr;
    const uint2* e4 = (DO_WRITE && extra_update) ? (reinterpret_cast<const uint2*>(extra_update) + (int64_t)t * H4) : nullptr;

    float4 xr0[NREADS >= 1 ? K4 : 1];
    float4 xr1[NREADS >= 2 ? K4 : 1];
    float ssq0 = 0.0f, ssq1 = 0.0f;

    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            if constexpr (DO_WRITE) {
                const uint2 ub = u4[i];
                float2 u01 = ws_bf162_to_f32x2(ub.x);
                float2 u23 = ws_bf162_to_f32x2(ub.y);
                if (e4 != nullptr) {
                    const uint2 eb = e4[i];
                    const float2 e01 = ws_bf162_to_f32x2(eb.x);
                    const float2 e23 = ws_bf162_to_f32x2(eb.y);
                    u01.x += e01.x; u01.y += e01.y;
                    u23.x += e23.x; u23.y += e23.y;
                }
                a.x = wide_hc::update_stream_elem(a.x, u01.x, r0, w0, true);
                a.y = wide_hc::update_stream_elem(a.y, u01.y, r0, w0, true);
                a.z = wide_hc::update_stream_elem(a.z, u23.x, r0, w0, true);
                a.w = wide_hc::update_stream_elem(a.w, u23.y, r0, w0, true);
                b.x = wide_hc::update_stream_elem(b.x, u01.x, r1, w1, true);
                b.y = wide_hc::update_stream_elem(b.y, u01.y, r1, w1, true);
                b.z = wide_hc::update_stream_elem(b.z, u23.x, r1, w1, true);
                b.w = wide_hc::update_stream_elem(b.w, u23.y, r1, w1, true);
                c.x = wide_hc::update_stream_elem(c.x, u01.x, r2, w2, true);
                c.y = wide_hc::update_stream_elem(c.y, u01.y, r2, w2, true);
                c.z = wide_hc::update_stream_elem(c.z, u23.x, r2, w2, true);
                c.w = wide_hc::update_stream_elem(c.w, u23.y, r2, w2, true);
                st0[i] = a; st1[i] = b; st2[i] = c;
            }
            if constexpr (NREADS >= 1) {
                float4 m;
                wide_hc::wide_step_r3_x1<false, true, true>(a.x, b.x, c.x, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m.x, ssq0);
                wide_hc::wide_step_r3_x1<false, true, true>(a.y, b.y, c.y, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m.y, ssq0);
                wide_hc::wide_step_r3_x1<false, true, true>(a.z, b.z, c.z, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m.z, ssq0);
                wide_hc::wide_step_r3_x1<false, true, true>(a.w, b.w, c.w, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m.w, ssq0);
                xr0[k] = m;
            }
            if constexpr (NREADS >= 2) {
                float4 m;
                wide_hc::wide_step_r3_x1<false, true, true>(a.x, b.x, c.x, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m.x, ssq1);
                wide_hc::wide_step_r3_x1<false, true, true>(a.y, b.y, c.y, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m.y, ssq1);
                wide_hc::wide_step_r3_x1<false, true, true>(a.z, b.z, c.z, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m.z, ssq1);
                wide_hc::wide_step_r3_x1<false, true, true>(a.w, b.w, c.w, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m.w, ssq1);
                xr1[k] = m;
            }
        }
    }

    if constexpr (NREADS == 0) return;

    __shared__ float s_w0[8];
    __shared__ float s_w1[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ssq0 += __shfl_xor_sync(0xffffffffu, ssq0, off);
        if constexpr (NREADS >= 2) ssq1 += __shfl_xor_sync(0xffffffffu, ssq1, off);
    }
    if (lane == 0) {
        s_w0[wid] = ssq0;
        if constexpr (NREADS >= 2) s_w1[wid] = ssq1;
    }
    __syncthreads();
    if (wid == 0) {
        float t0 = (tid < 8) ? s_w0[tid] : 0.0f;
        float t1 = (NREADS >= 2 && tid < 8) ? s_w1[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, off);
            if constexpr (NREADS >= 2) t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        }
        if (tid == 0) {
#if defined(STRATA_USE_HIP)
            s_w0[0] = wide_hc::compute_inv_rms(t0, H, eps);
            if constexpr (NREADS >= 2) s_w1[0] = wide_hc::compute_inv_rms(t1, H, eps);
#else
            s_w0[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(t0, (float)H) + eps);
            if constexpr (NREADS >= 2) s_w1[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(t1, (float)H) + eps);
#endif
        }
    }
    __syncthreads();

    if constexpr (NREADS >= 1) {
        const float inv0 = s_w0[0];
        uint2* o4 = reinterpret_cast<uint2*>(out0 + (int64_t)t * H);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const float2 w01 = ws_bf162_to_f32x2(wreg0[k].x);
                const float2 w23 = ws_bf162_to_f32x2(wreg0[k].y);
                const float4 m = xr0[k];
                uint2 ob;
                ob.x = ws_f32x2_to_bf162(m.x * inv0 * w01.x, m.y * inv0 * w01.y);
                ob.y = ws_f32x2_to_bf162(m.z * inv0 * w23.x, m.w * inv0 * w23.y);
                o4[i] = ob;
            }
        }
    }
    if constexpr (NREADS >= 2) {
        const float inv1 = s_w1[0];
        uint2* o4 = reinterpret_cast<uint2*>(out1 + (int64_t)t * H);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const float2 w01 = ws_bf162_to_f32x2(wreg1[k].x);
                const float2 w23 = ws_bf162_to_f32x2(wreg1[k].y);
                const float4 m = xr1[k];
                uint2 ob;
                ob.x = ws_f32x2_to_bf162(m.x * inv1 * w01.x, m.y * inv1 * w01.y);
                ob.y = ws_f32x2_to_bf162(m.z * inv1 * w23.x, m.w * inv1 * w23.y);
                o4[i] = ob;
            }
        }
    }
}

#if !defined(STRATA_USE_HIP)
// 4-CTA Hopper/Blackwell cluster fused wide_step for H = 3072 (H4 = 768 = 4 * 192 threads -> 1 float4/thread, zero loop, 4x SM parallelism at T=1..8)
template <int NREADS, bool DO_WRITE>
__global__ void __launch_bounds__(192) k_wide_step_c4(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_param,
    const float* __restrict__ ret_param,
    float max_forget,
    const float* __restrict__ rp0, const __nv_bfloat16* __restrict__ nw0, __nv_bfloat16* __restrict__ out0,
    const float* __restrict__ rp1, const __nv_bfloat16* __restrict__ nw1, __nv_bfloat16* __restrict__ out1,
    int H, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    const int cr = (int)cl.block_rank();
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int H4 = 768;
    const int i = cr * 192 + tid;

    float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 1.f, r1 = 1.f, r2 = 1.f;
    if constexpr (DO_WRITE) {
        w0 = 2.0f * gdppp::fm_sigmoid(write_param[0]);
        w1 = 2.0f * gdppp::fm_sigmoid(write_param[1]);
        w2 = 2.0f * gdppp::fm_sigmoid(write_param[2]);
        r0 = 1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[0]);
        r1 = 1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[1]);
        r2 = 1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[2]);
    }
    float f0a = 0.f, f0b = 0.f, f0c = 0.f;
    float f1a = 0.f, f1b = 0.f, f1c = 0.f;
    uint2 wreg0 = make_uint2(0u, 0u), wreg1 = make_uint2(0u, 0u);
    if constexpr (NREADS >= 1) {
        f0a = gdppp::fm_sigmoid(rp0[0]);
        f0b = gdppp::fm_sigmoid(rp0[1]);
        f0c = gdppp::fm_sigmoid(rp0[2]);
        wreg0 = reinterpret_cast<const uint2*>(nw0)[i];
    }
    if constexpr (NREADS >= 2) {
        f1a = gdppp::fm_sigmoid(rp1[0]);
        f1b = gdppp::fm_sigmoid(rp1[1]);
        f1c = gdppp::fm_sigmoid(rp1[2]);
        wreg1 = reinterpret_cast<const uint2*>(nw1)[i];
    }

    ncpdl::trigger();
    ncpdl::wait();

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    float4 a = st0[i];
    float4 b = st1[i];
    float4 c = st2[i];
    if constexpr (DO_WRITE) {
        const uint2 ub = reinterpret_cast<const uint2*>(update)[(int64_t)t * H4 + i];
        float2 u01 = ws_bf162_to_f32x2(ub.x);
        float2 u23 = ws_bf162_to_f32x2(ub.y);
        if (extra_update != nullptr) {
            const uint2 eb = reinterpret_cast<const uint2*>(extra_update)[(int64_t)t * H4 + i];
            const float2 e01 = ws_bf162_to_f32x2(eb.x);
            const float2 e23 = ws_bf162_to_f32x2(eb.y);
            u01.x += e01.x; u01.y += e01.y;
            u23.x += e23.x; u23.y += e23.y;
        }
        a.x = wide_hc::update_stream_elem(a.x, u01.x, r0, w0, true);
        a.y = wide_hc::update_stream_elem(a.y, u01.y, r0, w0, true);
        a.z = wide_hc::update_stream_elem(a.z, u23.x, r0, w0, true);
        a.w = wide_hc::update_stream_elem(a.w, u23.y, r0, w0, true);
        b.x = wide_hc::update_stream_elem(b.x, u01.x, r1, w1, true);
        b.y = wide_hc::update_stream_elem(b.y, u01.y, r1, w1, true);
        b.z = wide_hc::update_stream_elem(b.z, u23.x, r1, w1, true);
        b.w = wide_hc::update_stream_elem(b.w, u23.y, r1, w1, true);
        c.x = wide_hc::update_stream_elem(c.x, u01.x, r2, w2, true);
        c.y = wide_hc::update_stream_elem(c.y, u01.y, r2, w2, true);
        c.z = wide_hc::update_stream_elem(c.z, u23.x, r2, w2, true);
        c.w = wide_hc::update_stream_elem(c.w, u23.y, r2, w2, true);
        st0[i] = a; st1[i] = b; st2[i] = c;
    }
    if constexpr (NREADS == 0) return;

    float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float ssq0 = 0.0f, ssq1 = 0.0f;
    if constexpr (NREADS >= 1) {
        wide_hc::wide_step_r3_x1<false, true, true>(a.x, b.x, c.x, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m0.x, ssq0);
        wide_hc::wide_step_r3_x1<false, true, true>(a.y, b.y, c.y, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m0.y, ssq0);
        wide_hc::wide_step_r3_x1<false, true, true>(a.z, b.z, c.z, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m0.z, ssq0);
        wide_hc::wide_step_r3_x1<false, true, true>(a.w, b.w, c.w, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f0a, f0b, f0c, m0.w, ssq0);
    }
    if constexpr (NREADS >= 2) {
        wide_hc::wide_step_r3_x1<false, true, true>(a.x, b.x, c.x, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m1.x, ssq1);
        wide_hc::wide_step_r3_x1<false, true, true>(a.y, b.y, c.y, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m1.y, ssq1);
        wide_hc::wide_step_r3_x1<false, true, true>(a.z, b.z, c.z, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m1.z, ssq1);
        wide_hc::wide_step_r3_x1<false, true, true>(a.w, b.w, c.w, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, f1a, f1b, f1c, m1.w, ssq1);
    }

    __shared__ float s_w0[6];
    __shared__ float s_w1[6];
    __shared__ float s_part[2];
    __shared__ float s_inv[2];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ssq0 += __shfl_xor_sync(0xffffffffu, ssq0, off);
        if constexpr (NREADS >= 2) ssq1 += __shfl_xor_sync(0xffffffffu, ssq1, off);
    }
    if (lane == 0) {
        s_w0[wid] = ssq0;
        if constexpr (NREADS >= 2) s_w1[wid] = ssq1;
    }
    __syncthreads();
    if (wid == 0) {
        float t0 = (tid < 6) ? s_w0[tid] : 0.0f;
        float t1 = (NREADS >= 2 && tid < 6) ? s_w1[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, off);
            if constexpr (NREADS >= 2) t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        }
        if (tid == 0) {
            s_part[0] = t0;
            if constexpr (NREADS >= 2) s_part[1] = t1;
        }
    }
    cl.sync();
    if (tid == 0) {
        float g0 = 0.0f, g1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* peer = cl.map_shared_rank(s_part, r);
            g0 += peer[0];
            if constexpr (NREADS >= 2) g1 += peer[1];
        }
        s_inv[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(g0, (float)H) + eps);
        if constexpr (NREADS >= 2) s_inv[1] = gdppp::fm_rsqrtf(gdppp::fm_divf(g1, (float)H) + eps);
    }
    __syncthreads();
    if constexpr (NREADS >= 1) {
        const float inv0 = s_inv[0];
        const float2 w01 = ws_bf162_to_f32x2(wreg0.x);
        const float2 w23 = ws_bf162_to_f32x2(wreg0.y);
        uint2 ob;
        ob.x = ws_f32x2_to_bf162(m0.x * inv0 * w01.x, m0.y * inv0 * w01.y);
        ob.y = ws_f32x2_to_bf162(m0.z * inv0 * w23.x, m0.w * inv0 * w23.y);
        reinterpret_cast<uint2*>(out0 + (int64_t)t * H)[i] = ob;
    }
    if constexpr (NREADS >= 2) {
        const float inv1 = s_inv[1];
        const float2 w01 = ws_bf162_to_f32x2(wreg1.x);
        const float2 w23 = ws_bf162_to_f32x2(wreg1.y);
        uint2 ob;
        ob.x = ws_f32x2_to_bf162(m1.x * inv1 * w01.x, m1.y * inv1 * w01.y);
        ob.y = ws_f32x2_to_bf162(m1.z * inv1 * w23.x, m1.w * inv1 * w23.y);
        reinterpret_cast<uint2*>(out1 + (int64_t)t * H)[i] = ob;
    }
    cl.sync();
#endif
}

template <typename... KArgs, typename... Args>
static inline void launch_c4(void (*kern)(KArgs...), int T, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(4, T);
    cfg.blockDim = dim3(192);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 4;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    int na = 1;
    if (ncpdl::g_on) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    cfg.attrs = at;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}
#endif

void launch_wide_step(float* streams,
                      const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                      const float* write_param, const float* ret_param, float max_forget,
                      const float* read_param0, const __nv_bfloat16* norm_w0, __nv_bfloat16* out0,
                      const float* read_param1, const __nv_bfloat16* norm_w1, __nv_bfloat16* out1,
                      int T, int H, float eps, cudaStream_t st) {
    if (T <= 0) return;
    const bool dw = (update != nullptr && write_param != nullptr && ret_param != nullptr);
    const int nr = (out0 != nullptr ? 1 : 0) + (out1 != nullptr ? 1 : 0);
#if !defined(STRATA_USE_HIP)
    static const bool use_c4 = [] {
        if (const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_WIDE_CLUSTER", "NCX_WIDE_CLUSTER"); v && std::atoi(v) == 0) return false;
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 9;
    }();
    if (use_c4 && H == 3072) {
        if (dw) {
            if (nr == 2) launch_c4(k_wide_step_c4<2, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else if (nr == 1) launch_c4(k_wide_step_c4<1, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else launch_c4(k_wide_step_c4<0, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
        } else {
            if (nr == 2) launch_c4(k_wide_step_c4<2, false>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else if (nr == 1) launch_c4(k_wide_step_c4<1, false>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
        }
        return;
    }
#endif
    if (H <= 3072) {
        if (dw) {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<3, 2, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<3, 1, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else ncpdl::launch(k_wide_step_v4<3, 0, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
        } else {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<3, 2, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<3, 1, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
        }
    } else {
        if (dw) {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<6, 2, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<6, 1, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else ncpdl::launch(k_wide_step_v4<6, 0, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
        } else {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<6, 2, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<6, 1, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps);
        }
    }
}

bool launch_dsa_indexer_scores_fast(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                    const __nv_bfloat16* idx_k_cache, float* scores,
                                    int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st) {
    return dsapp::launch_dsa_indexer_scores_fast_impl(q_idx, w_idx, idx_k_cache, scores, pos_start, T, idx_heads, idx_dim, sm_ver, st);
}

void launch_topk_det_fast(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    dsapp::launch_topk_det_fast_impl(scores, stride, topk_out, pos_start, T, topk, st);
}

bool launch_mqa_prefill_whole_row(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                  const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                  int pos_start, int T, int n_heads, int sm_ver, cudaStream_t st) {
    return dsapp::launch_mqa_prefill_whole_row_impl(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, T, n_heads, sm_ver, st);
}

}  // namespace nemochonk
