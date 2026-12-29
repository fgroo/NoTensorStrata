// canary_iq_moe_inner.hip.cpp - Gate 0/1/2 canary for quantized MoE inner loop (sdot4 + v_perm_b32 + LDS LUT) on RDNA 2.
// Gate 0 target: Scr=0, VGPR<=64 (16w), SGPR<=100, dot4>0, perm>0, cndmask<=4.
// Single-TU compile check: amdclang++ -x hip --offload-arch=gfx1030 -c engine/bench/canary_iq_moe_inner.hip.cpp
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t s = (sel >> (i * 8)) & 0xFFu;
        uint32_t byte_val = (s < 4u) ? ((lo >> (s * 8u)) & 0xFFu) : ((hi >> ((s & 3u) * 8u)) & 0xFFu);
        out |= (byte_val << (i * 8));
    }
    return out;
#endif
}

__device__ __forceinline__ int32_t sdot4_i8(int32_t w4, int32_t a4, int32_t acc) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1011__) || defined(__gfx1012__)
    return __builtin_amdgcn_sdot4(w4, a4, acc, false);
#else
    const int8_t* wb = reinterpret_cast<const int8_t*>(&w4);
    const int8_t* ab = reinterpret_cast<const int8_t*>(&a4);
    return acc + wb[0] * ab[0] + wb[1] * ab[1] + wb[2] * ab[2] + wb[3] * ab[3];
#endif
}

__device__ __forceinline__ int32_t warp_reduce_i32_w32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

}  // namespace

// Quantized MoE row dot: stages compact 64-byte grid/sign LUT in LDS, unpacks branch-free via v_perm_b32,
// and accumulates with v_dot4_i32_i8 (sdot4) across a double-buffered inner loop.
extern "C" __global__ __launch_bounds__(64, 4)
void k_canary_iq_moe_sdot4(
    const uint32_t* __restrict__ w_codes,
    const uint32_t* __restrict__ x_q8x4,
    const uint32_t* __restrict__ lut_words,
    int32_t* __restrict__ out_sumi,
    int n_rows,
    int n_words
) {
    __shared__ uint32_t s_lut[16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        s_lut[tid] = lut_words[tid];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = static_cast<int>(blockIdx.x) * 2 + wave;
    if (row >= n_rows) return;

    const uint32_t* w_row = w_codes + static_cast<size_t>(row) * n_words;
    const uint32_t lut0 = s_lut[lane & 7];
    const uint32_t lut1 = s_lut[(lane & 7) + 8];

    int k = lane;
    uint32_t wc_cur = (k < n_words) ? w_row[k] : 0u;
    uint32_t xc_cur = (k < n_words) ? x_q8x4[k] : 0u;

    int32_t acc = 0;
    for (; k + 32 < n_words; k += 32) {
        const uint32_t wc_nxt = w_row[k + 32];
        const uint32_t xc_nxt = x_q8x4[k + 32];
        const uint32_t unpacked = perm_b32(lut1, lut0, wc_cur);
        acc = sdot4_i8(static_cast<int32_t>(unpacked), static_cast<int32_t>(xc_cur), acc);
        wc_cur = wc_nxt;
        xc_cur = xc_nxt;
    }
    if (k < n_words) {
        const uint32_t unpacked = perm_b32(lut1, lut0, wc_cur);
        acc = sdot4_i8(static_cast<int32_t>(unpacked), static_cast<int32_t>(xc_cur), acc);
    }

    acc = warp_reduce_i32_w32(acc);
    if (lane == 0) {
        out_sumi[row] = acc;
    }
}

#ifndef __HIP_DEVICE_COMPILE__
#include <cstdio>

// Host harness stub for Gate 1 (parity) & Gate 2 (cold-ring > 512 MiB roofline).
int main() {
    std::printf("canary_iq_moe_inner ready (link with HIP runtime for Gate 1/2 GPU runs)\n");
    return 0;
}
#endif
