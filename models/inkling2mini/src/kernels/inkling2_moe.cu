// src/kernels/cuda/inkling2_moe.cu - see include/strata/kernels/inkling2_moe.hpp.
#include "strata/kernels/inkling2_moe.hpp"
#include "../../../../primitives/moe/router_pool/router_pool.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/hip_compat/intrinsics.hpp"
#include "../../../../engine/src/kernels/cuda/s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

#include "../../../../engine/src/kernels/cuda/iq_vecdot.cuh"   // llama.cpp's dot products (the IQ4_NL one among them)

// qk = values per block, ipb = dot calls per block, step = the iqs stride between calls (iq_kernels.cu's Fmt).
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<8> { static constexpr int qk = 32, ipb = 4, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<40> { static constexpr int qk = 64, ipb = 2, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_nvfp4_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;   // Q4_K
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;   // Q5_K
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K;   // Q6_K
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;   // Q5_0 (the IQ4_XS coda's down)
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;   // IQ4_XS (8 calls of 32)
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;   // IQ4_NL: 18-B blocks, 2 calls of 16 values
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<39> { static constexpr int qk = 32, ipb = 1, step = 0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_mxfp4_q8_1(v, y, kbx, iqs); } };

// One weight row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided and
// the partial sums end in the xor tree (iq_kernels.cu's row_dot).
template<int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return s26ts::tplain<16>(s);
}

__device__ __forceinline__ float situ(float g, float u) {
    return strata::primitives::router_pool::situ_act(g, u);
}

// A wavefront per (expert, row pair): gate row r and up row r of the expert against the visit's activation.
template<int TY>
__global__ void __launch_bounds__(128) ink2_gu_kernel(const uint8_t* __restrict__ blobs, size_t blob_bytes, size_t up_off,
                                                      size_t tail_off, size_t row_bytes, const int32_t* __restrict__ ids,
                                                      const block_q8_1* __restrict__ x, float* __restrict__ h,
                                                      int n_in, int n_ff) {
    const int e = blockIdx.y, r = blockIdx.x * 4 + threadIdx.y, lane = threadIdx.x;
    if (r >= n_ff) return;
    const uint8_t* blob = blobs + (size_t)ids[e] * blob_bytes;
    const int nb = n_in / Fmt<TY>::qk;
    const float g = row_dot<TY>(blob + (size_t)r * row_bytes, x, nb, lane);
    const float u = row_dot<TY>(blob + up_off + (size_t)r * row_bytes, x, nb, lane);
    if (lane == 0) {
        const float s_gu = *(const float*)(blob + tail_off);
        h[(size_t)e * n_ff + r] = situ(s_gu * g, s_gu * u);
    }
}

// A wavefront per output row; it visits the k experts in router order and accumulates the weighted, scaled
// products in registers, so the combine is this kernel (no atomics, a fixed summation order).
template<int TY>
__global__ void __launch_bounds__(128) ink2_down_kernel(const uint8_t* __restrict__ blobs, size_t blob_bytes,
                                                        size_t down_off, size_t tail_off, size_t row_bytes,
                                                        const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                                        int k, const block_q8_1* __restrict__ hq, float* __restrict__ out,
                                                        int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.y, lane = threadIdx.x;
    if (row >= n_out) return;
    const int nb = n_in / Fmt<TY>::qk, h_blocks = n_in / 32;
    float acc = 0.0f;
    for (int e = 0; e < k; ++e) {
        const uint8_t* blob = blobs + (size_t)ids[e] * blob_bytes;
        const float y = row_dot<TY>(blob + down_off + (size_t)row * row_bytes, hq + (size_t)e * h_blocks, nb, lane);
        acc += (weights[e] * *(const float*)(blob + tail_off + 8)) * y;
    }
    if (lane == 0) out[row] = acc;
}

// Dense matrices of one input width against their q8_1 activations, one launch: block (row group, matrix),
// a warp a row through row_dot (the dispatch on the matrix's type is uniform per block).
__global__ void __launch_bounds__(256) ink2_gemv_kernel(Ink2Mats mats, int n_in) {
    const Ink2Mat& m = mats.m[blockIdx.y];
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= m.n_out) return;
    const uint8_t* rp = m.w + (size_t)row * m.row_bytes;
    const block_q8_1* x = (const block_q8_1*)m.x_q8_1;
    float v = 0.f;
    switch (m.type) {
        case 8: v = row_dot<8>(rp, x, n_in / Fmt<8>::qk, lane); break;
        case 12: v = row_dot<12>(rp, x, n_in / Fmt<12>::qk, lane); break;
        case 13: v = row_dot<13>(rp, x, n_in / Fmt<13>::qk, lane); break;
        case 14: v = row_dot<14>(rp, x, n_in / Fmt<14>::qk, lane); break;
        default: break;
    }
    if (lane == 0) m.y[row] = v;
}

}  // namespace

bool ink2_gemv_type_ok(int type) noexcept { return type == 8 || type == 12 || type == 13 || type == 14; }

size_t ink2_gemv_push(Ink2Mats* mats, int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out) {
    if (mats->n >= (int)(sizeof(mats->m) / sizeof(mats->m[0])) || !ink2_gemv_type_ok(type)) return 0;
    Ink2Mat& m = mats->m[mats->n++];
    m.type = type; m.w = (const uint8_t*)w; m.x_q8_1 = (const uint8_t*)x_q8_1; m.y = y; m.n_out = n_out;
    m.row_bytes = iq_row_bytes(type, n_in);
    return m.row_bytes ? m.row_bytes * (size_t)n_out : 0;
}

void ink2_gemv_multi(const Ink2Mats& mats, int n_in, void* stream) {
    if (mats.n <= 0) return;
    int rows = 0;
    for (int i = 0; i < mats.n; ++i) rows = std::max(rows, mats.m[i].n_out);
    dim3 grid((unsigned)((rows + 7) / 8), (unsigned)mats.n);
    ink2_gemv_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(mats, n_in);
    check("ink2_gemv_multi");
}

bool ink2_moe_supported(int gu_type, int d_type) noexcept {
    const bool gu = gu_type == 16 || gu_type == 17 || gu_type == 18 || gu_type == 19 || gu_type == 22
        || gu_type == 40 || gu_type == 12 || gu_type == 13 || gu_type == 14 || gu_type == 23;
    const bool d = d_type == 8 || d_type == 40 || d_type == 39 || d_type == 20
        || d_type == 6 || d_type == 12 || d_type == 13 || d_type == 14;
    return gu && d;
}

// The grouped MMQ K tile is 256 values: a K tail (the down product's K = n_ff = 1152 = 4.5 x 256)
// over-reads up to 4 block records past each weight row.  For the LAST down row those records begin
// at the blob tail {s_gu, s_gu, s_down, 0}: its 16 fp32 bytes misread as q8_0 scales carry NaN/inf
// half patterns (e.g. s_gu = 4.5e-5f = 0x383CFE75 -> the low half 0xFE75 IS a NaN), and one NaN
// scale poisons the whole column (docs/dev-log/prefill-port-notes.md, the Q8-down instance).
// The fix: relocate each slot's tail to the slot end and zero the gap, so the over-read lands on
// zeros (d = 0 -> the pad blocks contribute exactly 0).  One launch per layer, load time only.
__global__ void ink2_slot_tail_fixup_kernel(uint8_t* __restrict__ blobs, size_t blob_bytes, size_t down_end,
                                            size_t slot_tail_off, int n_expert) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_expert) return;
    uint8_t* slot = blobs + (size_t) e * blob_bytes;
    // copy the 16-byte tail to the slot end FIRST (the source sits inside the zeroed range)
    for (size_t i = 0; i < 16; ++i)
        slot[slot_tail_off + i] = slot[down_end + i];
    for (size_t i = 0; i < slot_tail_off - down_end; ++i)
        slot[down_end + i] = 0;
}

bool ink2_expert_layer(Ink2ExpertLayer* L, uint8_t* blobs, size_t blob_bytes, int gu_type, int d_type,
                       int n_embd, int n_ff, int n_expert, void* stream) noexcept {
    if (!ink2_moe_supported(gu_type, d_type)) return false;
    const size_t gu_row = iq_row_bytes(gu_type, n_embd), d_row = iq_row_bytes(d_type, n_ff);
    if (gu_row == 0 || d_row == 0) return false;
    const size_t up_off = (size_t)n_ff * gu_row, down_off = up_off + (size_t)n_ff * gu_row;
    const size_t down_end = down_off + (size_t)n_embd * d_row;
    // the tail sits at the blob end; the slot stride may exceed the blob (the grouped MMQ strides
    // whole type-size blocks: the slot is padded past the tail - model.cpp rebuilds experts.bin
    // into such slots).  The guard fixup (above) moves the tail to the slot end and zeros the gap
    // whenever the padding leaves room for the MMQ K-tile over-read to reach the tail bytes.
    if (down_end + 16 > blob_bytes) return false;
    const size_t tail_off = blob_bytes - 16;
    if (n_expert > 0 && tail_off > down_end) {
        // load-time, before any concurrent work: the caller's stream or the legacy stream, synced
        cudaStream_t fixup_stream = (cudaStream_t)(stream ? stream : nullptr);
        const int threads = 128;
        ink2_slot_tail_fixup_kernel<<<(unsigned)((n_expert + threads - 1) / threads), threads, 0,
                                      fixup_stream>>>(blobs, blob_bytes, down_end, tail_off, n_expert);
        if (cudaStreamSynchronize(fixup_stream) != cudaSuccess) return false;
    }
    L->blobs = blobs; L->blob_bytes = blob_bytes; L->gu_row = gu_row; L->up_off = up_off;
    L->down_off = down_off; L->d_row = d_row; L->tail_off = tail_off;
    return true;
}

void ink2_moe_gu(int gu_type, const Ink2ExpertLayer& L, const int32_t* ids, int k, const void* x_q8_1, float* h,
                 int n_embd, int n_ff, void* stream) {
    const dim3 grid((unsigned)((n_ff + 3) / 4), (unsigned)k);
    const auto* x = (const block_q8_1*)x_q8_1;
#define INK2_GU(TY) ink2_gu_kernel<TY><<<grid, dim3(32, 4), 0, (cudaStream_t)stream>>>(L.blobs, L.blob_bytes, L.up_off, L.tail_off, L.gu_row, ids, x, h, n_embd, n_ff)
    switch (gu_type) {
        case 16: INK2_GU(16); break;
        case 17: INK2_GU(17); break;
        case 18: INK2_GU(18); break;
        case 19: INK2_GU(19); break;
        case 22: INK2_GU(22); break;
        case 40: INK2_GU(40); break;   // IQ4_XS's NVFP4 gate/up: the same dot the down path uses
        case 12: INK2_GU(12); break;
        case 13: INK2_GU(13); break;
        case 14: INK2_GU(14); break;
        case 23: INK2_GU(23); break;
        default: std::fprintf(stderr, "ink2_moe_gu: gate/up type %d is not supported\n", gu_type); std::exit(1);
    }
#undef INK2_GU
    check("ink2_moe_gu");
}

// The half-sum guard (the sibling engine's half_sum_guard_): per activation row, the max over
// 16-groups of max(2|sum|, max|v|/64); if that can overflow the FP16 block sums (ds.y, <= 65504),
// pre-scale the row by 2^-k and record 2^k — the linear down product commutes with the pre-scale,
// so the combine rescales by the same factor exactly.
__global__ void __launch_bounds__(256) ink2_guard_half_sums_kernel(float* __restrict__ h, int64_t nff,
                                                                   float* __restrict__ factors) {
    __shared__ float part[8];
    float* row = h + size_t(blockIdx.x) * nff;
    float most = 0.0f;
    for (int g = threadIdx.x; g < nff / 16; g += blockDim.x) {
        float sum = 0.0f, big = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = row[g * 16 + j];
            sum += v;
            big = fmaxf(big, fabsf(v));
        }
        most = fmaxf(most, fmaxf(2.0f * fabsf(sum), big / 64.0f));
    }
    // block max over warps
    __shared__ float warp_max[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    if (lane == 0) warp_max[wid] = most;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, warp_max[w]);
        const int k = (m > 32768.0f) ? strata::primitives::router_pool::half_sum_guard_shift(m) : 0;
        factors[blockIdx.x] = ldexpf(1.0f, -k);
        if (k != 0)
            for (int i = threadIdx.x; i < nff; i += blockDim.x) row[i] = ldexpf(row[i], -k);
    }
}

void ink2_guard_half_sums(float* h, int64_t rows, int64_t nff, float* factors, void* stream) {
    ink2_guard_half_sums_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(h, nff, factors);
}

void ink2_moe_down(int d_type, const Ink2ExpertLayer& L, const int32_t* ids, const float* weights, int k,
                   const void* h_q8_1, float* out, int n_embd, int n_ff, void* stream) {
    const dim3 grid((unsigned)((n_embd + 3) / 4), 1);
    const auto* hq = (const block_q8_1*)h_q8_1;
#define INK2_DOWN(TY) ink2_down_kernel<TY><<<grid, dim3(32, 4), 0, (cudaStream_t)stream>>>(L.blobs, L.blob_bytes, L.down_off, L.tail_off, L.d_row, ids, weights, k, hq, out, n_ff, n_embd)
    switch (d_type) {
        case 8: INK2_DOWN(8); break;
        case 40: INK2_DOWN(40); break;
        case 39: INK2_DOWN(39); break;
        case 20: INK2_DOWN(20); break;
        case 6: INK2_DOWN(6); break;
        case 12: INK2_DOWN(12); break;
        case 13: INK2_DOWN(13); break;
        case 14: INK2_DOWN(14); break;
        default: std::fprintf(stderr, "ink2_moe_down: down type %d is not supported\n", d_type); std::exit(1);
    }
#undef INK2_DOWN
    check("ink2_moe_down");
}

// ---- the verify path's active-expert tiles (T*k <= 64 routes) ----
namespace {

constexpr int INK2_VMOE_MAX_ROUTES = 64, INK2_VMOE_MAX_EXPERTS = 128;

// the native Q8_1 activation block (ggml-common.h's block_q8_1, spelled out for the writers)
struct VQ81Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(VQ81Block) == 36 && sizeof(block_q8_1) == 36, "q8_1 block layout");

// The whole route pack in ONE static 1-block launch: histogram, the two prefix scans, the scatter and
// the tile build, every phase deterministic (no atomics, no memsets, no host sync) - the launch is a
// single graph node. Thread e owns expert e: it scans the routes, appends its own in route order (the
// sorted order the combine sums in), and builds its tiles.
__global__ void ink2_verify_moe_pack_kernel(const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                            int routes, int k, Ink2VerifyMeta meta) {
    __shared__ int cnt[INK2_VMOE_MAX_EXPERTS];
    __shared__ int off[INK2_VMOE_MAX_EXPERTS + 1];
    __shared__ int tile_off[INK2_VMOE_MAX_EXPERTS + 1];
    const int e = threadIdx.x;
    if (e == 0) off[INK2_VMOE_MAX_EXPERTS] = 0;
    if (e < INK2_VMOE_MAX_EXPERTS) cnt[e] = 0;
    __syncthreads();
    if (e < INK2_VMOE_MAX_EXPERTS) {
        int c = 0;
        for (int i = 0; i < routes; ++i) {
            int ei = ids[i];
            if (ei < 0 || ei >= INK2_VMOE_MAX_EXPERTS) ei = 0;
            c += (ei == e);
        }
        cnt[e] = c;
    }
    __syncthreads();
    if (e == 0) {
        int c = 0, tc = 0;
        for (int x = 0; x < INK2_VMOE_MAX_EXPERTS; ++x) {
            off[x] = c;
            c += cnt[x];
            tile_off[x] = tc;
            tc += (cnt[x] + 3) / 4;
        }
        off[INK2_VMOE_MAX_EXPERTS] = c;
        tile_off[INK2_VMOE_MAX_EXPERTS] = tc;
        meta.tile_total[0] = tc;
    }
    __syncthreads();
    if (e < INK2_VMOE_MAX_EXPERTS) {
        const int lo = off[e], n = cnt[e];
        int fill = 0;
        for (int i = 0; i < routes; ++i) {
            int ei = ids[i];
            if (ei < 0 || ei >= INK2_VMOE_MAX_EXPERTS) ei = 0;
            if (ei != e) continue;
            const int p = lo + fill++;
            meta.sorted_tok[p] = i / k;
            meta.sorted_e[p] = e;
            meta.sorted_w[p] = weights[i];
            meta.tok_to_sorted[i] = p;
        }
        const int t0 = tile_off[e], nt = (n + 3) / 4;
        for (int q = 0; q < nt; ++q) {
            meta.tile_e[t0 + q] = e;
            meta.tile_cnt[t0 + q] = n - q * 4 < 4 ? n - q * 4 : 4;
            meta.tile_row0[t0 + q] = lo + q * 4;
        }
    }
}

// A warp per (tile, route row): it = 0..31 walks the tile's 32 SiLU positions, the gate and up dots per
// position run one after the other (two live dot accumulators a lane, the proven VGPR form), and the
// warp ends with the row's fused Q8_1 quantize (native_quantize_q8_1_kernel's trees and block form).
template <int TY>
__global__ void __launch_bounds__(128) ink2_gu_m4_kernel(const uint8_t* __restrict__ blobs, size_t blob_bytes,
                                                          size_t up_off, size_t tail_off, size_t row_bytes,
                                                          Ink2VerifyMeta meta, const uint8_t* __restrict__ x_q8_1,
                                                          size_t x_row_bytes, uint8_t* __restrict__ h_q8_1,
                                                          size_t h_row_bytes, int n_in, int n_ff) {
    __shared__ float sh[4][32];
    const int tile = blockIdx.y;
    if (tile >= meta.tile_total[0]) return;
    const int e = meta.tile_e[tile], m_cnt = meta.tile_cnt[tile];
    const int row0 = meta.tile_row0[tile];
    const int wy = threadIdx.y, lane = threadIdx.x;
    const uint8_t* blob = blobs + (size_t)e * blob_bytes;
    const int nb = n_in / Fmt<TY>::qk;
    // all 4 warps work every (route, position) of the tile: lr = it*4 + wy walks the 32 h values
    // (route rr at lr), each warp 8 positions strided by 4 - a 1-row tile keeps every warp busy.
    // The barrier is UNCONDITIONAL; only the quantize is warp-gated.
    {
        int toks[4];
        for (int rr = 0; rr < 4; ++rr) toks[rr] = rr < m_cnt ? meta.sorted_tok[row0 + rr] : 0;
        const float s_gu = *(const float*)(blob + tail_off);
        const block_q8_1* xs[4];
        for (int rr = 0; rr < 4; ++rr) xs[rr] = (const block_q8_1*)(x_q8_1 + (size_t)toks[rr] * x_row_bytes);
        for (int it = 0; it < 8; ++it) {
            const int lr = it * 4 + wy;
            const int r = blockIdx.x * 32 + lr;
            if (r < n_ff) {
                const uint8_t* g_row = blob + (size_t)r * row_bytes;
                const uint8_t* u_row = blob + up_off + (size_t)r * row_bytes;
                float gs[4];
                for (int rr = 0; rr < m_cnt; ++rr) gs[rr] = row_dot<TY>(g_row, xs[rr], nb, lane);
                for (int rr = 0; rr < m_cnt; ++rr) {
                    const float u = row_dot<TY>(u_row, xs[rr], nb, lane);
                    if (lane == 0) sh[rr][lr] = situ(s_gu * gs[rr], s_gu * u);
                }
            } else if (lane == 0) {
                for (int rr = 0; rr < m_cnt; ++rr) sh[rr][lr] = 0.f;
            }
        }
    }
    __syncthreads();
    if (wy >= m_cnt) return;
    const float xi = sh[wy][lane];
    float am = fabsf(xi), sm = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        sm += __shfl_xor_sync(0xffffffffu, sm, o);
    }
    const float d = q8_1_finite(am / 127.0f);
    VQ81Block* b = (VQ81Block*)(h_q8_1 + (size_t)(row0 + wy) * h_row_bytes + (size_t)blockIdx.x * sizeof(VQ81Block));
    b->qs[lane] = q8_1_quant(xi, d, am);
    if (lane == 0) b->ds = q8_1_ds(d, sm);
}

// A warp per (tile, output row): the tile's valid h rows against the expert's down row (the down rows
// read once per tile), the raw products to dm - the router-ordered weighted sum is the combine's.
template <int TY>
__global__ void __launch_bounds__(128) ink2_down_m4_kernel(const uint8_t* __restrict__ blobs, size_t blob_bytes,
                                                            size_t down_off, size_t row_bytes,
                                                            Ink2VerifyMeta meta, const uint8_t* __restrict__ h_q8_1,
                                                            size_t h_row_bytes, float* __restrict__ dm,
                                                            int n_in, int n_out) {
    const int tile = blockIdx.y;
    if (tile >= meta.tile_total[0]) return;
    const int e = meta.tile_e[tile], m_cnt = meta.tile_cnt[tile];
    const int row0 = meta.tile_row0[tile];
    const int r = blockIdx.x * 4 + threadIdx.y;
    if (r >= n_out) return;
    const int lane = threadIdx.x;
    const uint8_t* blob = blobs + (size_t)e * blob_bytes;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* row = blob + down_off + (size_t)r * row_bytes;
    for (int rr = 0; rr < m_cnt; ++rr) {
        const float y = row_dot<TY>(row, (const block_q8_1*)(h_q8_1 + (size_t)(row0 + rr) * h_row_bytes), nb, lane);
        if (lane == 0) dm[(size_t)(row0 + rr) * n_out + r] = y;
    }
}

// The combine: per token, the routes in router order, acc += (w * s_down) * dm - the decode down kernel's
// statement sequence (the same multiplications, the same order).
__global__ void __launch_bounds__(256) ink2_moe_combine_m4_kernel(Ink2VerifyMeta meta, const float* __restrict__ tails,
                                                                   const float* __restrict__ dm, float* __restrict__ out,
                                                                   int k, int E) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    float acc = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        const int i = t * k + kk;
        const int p = meta.tok_to_sorted[i];
        const int e = meta.sorted_e[p];
        const float wp = meta.sorted_w[p] * tails[(size_t)e * 4 + 2];
        acc += wp * dm[(size_t)p * E + c];
    }
    out[(size_t)t * E + c] = acc;
}

}  // namespace

void ink2_verify_moe_pack(const int32_t* ids, const float* weights, int routes, int k,
                          const Ink2VerifyMeta& meta, void* stream) {
    if (routes > INK2_VMOE_MAX_ROUTES) { std::fprintf(stderr, "ink2_verify_moe_pack: %d routes > %d\n", routes, INK2_VMOE_MAX_ROUTES); std::exit(1); }
    ink2_verify_moe_pack_kernel<<<1, INK2_VMOE_MAX_EXPERTS, 0, (cudaStream_t)stream>>>(ids, weights, routes, k, meta);
    check("ink2_verify_moe_pack");
}

void ink2_verify_moe_gu(int gu_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                        const void* x_q8_1, size_t x_row_bytes, void* h_q8_1, size_t h_row_bytes,
                        int n_embd, int n_ff, void* stream) {
    ink2_verify_moe_gu_tiled(gu_type, L, meta, x_q8_1, x_row_bytes, h_q8_1, h_row_bytes, n_embd, n_ff, 64, stream);
}

void ink2_verify_moe_gu_tiled(int gu_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                              const void* x_q8_1, size_t x_row_bytes, void* h_q8_1, size_t h_row_bytes,
                              int n_embd, int n_ff, int max_tiles, void* stream) {
    const dim3 grid((unsigned)((n_ff + 31) / 32), (unsigned)max_tiles);
#define INK2_GU_M4(TY) ink2_gu_m4_kernel<TY><<<grid, dim3(32, 4), 0, (cudaStream_t)stream>>>(L.blobs, L.blob_bytes, L.up_off, L.tail_off, L.gu_row, meta, (const uint8_t*)x_q8_1, x_row_bytes, (uint8_t*)h_q8_1, h_row_bytes, n_embd, n_ff)
    switch (gu_type) {
        case 16: INK2_GU_M4(16); break;
        case 17: INK2_GU_M4(17); break;
        case 18: INK2_GU_M4(18); break;
        case 19: INK2_GU_M4(19); break;
        case 22: INK2_GU_M4(22); break;
        case 40: INK2_GU_M4(40); break;
        case 12: INK2_GU_M4(12); break;
        case 13: INK2_GU_M4(13); break;
        case 14: INK2_GU_M4(14); break;
        case 23: INK2_GU_M4(23); break;
        default: std::fprintf(stderr, "ink2_verify_moe_gu: gate/up type %d is not supported\n", gu_type); std::exit(1);
    }
#undef INK2_GU_M4
    check("ink2_verify_moe_gu");
}

void ink2_verify_moe_down(int d_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                          const void* h_q8_1, size_t h_row_bytes, float* dm,
                          int n_embd, int n_ff, void* stream) {
    ink2_verify_moe_down_tiled(d_type, L, meta, h_q8_1, h_row_bytes, dm, n_embd, n_ff, 64, stream);
}

void ink2_verify_moe_down_tiled(int d_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                                const void* h_q8_1, size_t h_row_bytes, float* dm,
                                int n_embd, int n_ff, int max_tiles, void* stream) {
    const dim3 grid((unsigned)((n_embd + 3) / 4), (unsigned)max_tiles);
#define INK2_DOWN_M4(TY) ink2_down_m4_kernel<TY><<<grid, dim3(32, 4), 0, (cudaStream_t)stream>>>(L.blobs, L.blob_bytes, L.down_off, L.d_row, meta, (const uint8_t*)h_q8_1, h_row_bytes, dm, n_ff, n_embd)
    switch (d_type) {
        case 8: INK2_DOWN_M4(8); break;
        case 40: INK2_DOWN_M4(40); break;
        case 39: INK2_DOWN_M4(39); break;
        case 20: INK2_DOWN_M4(20); break;
        case 6: INK2_DOWN_M4(6); break;
        case 12: INK2_DOWN_M4(12); break;
        case 13: INK2_DOWN_M4(13); break;
        case 14: INK2_DOWN_M4(14); break;
        default: std::fprintf(stderr, "ink2_verify_moe_down: down type %d is not supported\n", d_type); std::exit(1);
    }
#undef INK2_DOWN_M4
    check("ink2_verify_moe_down");
}

void ink2_verify_moe_combine(const Ink2VerifyMeta& meta, const float* tails, const float* dm,
                             float* out, int T, int k, int n_embd, void* stream) {
    const dim3 grid((unsigned)((n_embd + 255) / 256), (unsigned)T);
    ink2_moe_combine_m4_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(meta, tails, dm, out, k, n_embd);
    check("ink2_verify_moe_combine");
}

}  // namespace strata::kernels
