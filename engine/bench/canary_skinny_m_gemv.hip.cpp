// canary_skinny_m_gemv.hip.cpp - Gate 0/1/2 canary for skinny-M (T=1..8) FP16 decode GEMV on RDNA 2 (gfx1030).
// Gate 0 target: Scr=0, VGPR<=64 (16w), SGPR<=100, dot2>0, buffer_load slc>0, cndmask<=4.
// Single-TU compile check: amdclang++ -x hip --offload-arch=gfx1030 -c engine/bench/canary_skinny_m_gemv.hip.cpp
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
#define STRATA_CANARY_GFX10 1
using buf_rsrc_t = __amdgpu_buffer_rsrc_t;
#else
#define STRATA_CANARY_GFX10 0
using buf_rsrc_t = u32x4_t;
#endif

// GFX10/RDNA2 word3 = 0x31014000u: OOB_SELECT=3, RESOURCE_LEVEL=1, UFMT_32_FLOAT.
static constexpr uint32_t kGfx10BufRsrcWord3 = 0x31014000u;

__device__ __forceinline__ buf_rsrc_t make_mubuf_desc(const void* ptr, uint32_t size_bytes) {
#if STRATA_CANARY_GFX10
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(ptr),
        /*stride=*/0,
        static_cast<uint64_t>(size_bytes),
        static_cast<int>(kGfx10BufRsrcWord3)
    );
#else
    (void)ptr; (void)size_bytes;
    return buf_rsrc_t{0u, 0u, 0u, 0u};
#endif
}

__device__ __forceinline__ uint4 buffer_load_x4_slc(buf_rsrc_t rsrc, uint32_t voff) {
#if STRATA_CANARY_GFX10
    // CPol::SLC = 2 (pre-GFX12); LLVM native builtin lets SIInsertWaitcnts emit real vmcnt waits.
    const u32x4_t out = __builtin_amdgcn_raw_buffer_load_b128(
        rsrc,
        static_cast<int>(voff),
        /*soff=*/0,
        /*cachepolicy=*/2
    );
    return make_uint4(out[0], out[1], out[2], out[3]);
#else
    (void)rsrc; (void)voff;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ float dot2_f16_acc(uint32_t w_packed, uint32_t x_packed, float acc) {
    f16x2_t w = *reinterpret_cast<const f16x2_t*>(&w_packed);
    f16x2_t x = *reinterpret_cast<const f16x2_t*>(&x_packed);
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1011__) || defined(__gfx1012__)
    return __builtin_amdgcn_fdot2(w, x, acc, false);
#else
    return acc + static_cast<float>(w[0]) * static_cast<float>(x[0])
               + static_cast<float>(w[1]) * static_cast<float>(x[1]);
#endif
}

__device__ __forceinline__ float warp_reduce_sum_w32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

}  // namespace

// One Wave32 per output row per Split-K slice; streams W via MUBUF slc=1 to protect Infinity Cache.
extern "C" __global__ __launch_bounds__(64, 4)
void k_canary_skinny_m_gemv_f16(
    const uint32_t* __restrict__ w_f16x2,
    const uint32_t* __restrict__ x_f16x2,
    float* __restrict__ y_partial,
    int n_rows,
    int k_pairs,
    int split_k
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = static_cast<int>(blockIdx.x) * 2 + wave;
    const int sk = static_cast<int>(blockIdx.y);
    if (row >= n_rows) return;

    const int chunk = (k_pairs + split_k - 1) / split_k;
    const int k0 = sk * chunk;
    const int k1 = min(k0 + chunk, k_pairs);

    const uint32_t row_bytes = static_cast<uint32_t>(k_pairs) * 4u;
    const buf_rsrc_t w_desc = make_mubuf_desc(w_f16x2 + static_cast<size_t>(row) * k_pairs, row_bytes);
    const buf_rsrc_t x_desc = make_mubuf_desc(x_f16x2, row_bytes);

    int k = k0 + lane * 4;
    uint4 w_cur = (k < k1) ? buffer_load_x4_slc(w_desc, static_cast<uint32_t>(k * 4)) : make_uint4(0, 0, 0, 0);
    uint4 x_cur = (k < k1) ? buffer_load_x4_slc(x_desc, static_cast<uint32_t>(k * 4)) : make_uint4(0, 0, 0, 0);

    float acc = 0.0f;
    for (; k + 128 < k1; k += 128) {
        const uint32_t next_off = static_cast<uint32_t>((k + 128) * 4);
        uint4 w_nxt = buffer_load_x4_slc(w_desc, next_off);
        uint4 x_nxt = buffer_load_x4_slc(x_desc, next_off);
        acc = dot2_f16_acc(w_cur.x, x_cur.x, acc);
        acc = dot2_f16_acc(w_cur.y, x_cur.y, acc);
        acc = dot2_f16_acc(w_cur.z, x_cur.z, acc);
        acc = dot2_f16_acc(w_cur.w, x_cur.w, acc);
        w_cur = w_nxt;
        x_cur = x_nxt;
    }
    if (k < k1) {
        acc = dot2_f16_acc(w_cur.x, x_cur.x, acc);
        acc = dot2_f16_acc(w_cur.y, x_cur.y, acc);
        acc = dot2_f16_acc(w_cur.z, x_cur.z, acc);
        acc = dot2_f16_acc(w_cur.w, x_cur.w, acc);
    }

    acc = warp_reduce_sum_w32(acc);
    if (lane == 0) {
        y_partial[static_cast<size_t>(sk) * n_rows + row] = acc;
    }
}

#ifndef __HIP_DEVICE_COMPILE__
#include <cstdio>
#include <cstdlib>
#include <vector>

// Host harness stub for Gate 1 (parity) & Gate 2 (cold-ring > 512 MiB roofline).
int main() {
    std::printf("canary_skinny_m_gemv ready (link with HIP runtime for Gate 1/2 GPU runs)\n");
    return 0;
}
#endif
