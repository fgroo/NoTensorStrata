// src/kernels/cuda/kv_nvfp4.cu - see include/strata/kernels/kv_nvfp4.hpp.
// Unrotated NVFP4-G16 (E2M1 + group-16 UE4M3FN) KV append and gather kernels: decode / verify steps, the prompt path's
// chunk, and the non-fused reader's gather.  The quantizer is the one verified on the card (engine/tests/hip/nvfp4_rdna2.cpp
// and the 4,096-token chunk against the trainer's pack_nvfp4_kv): v_rndne for the subnormal ranges, an explicit
// round-to-nearest-even on the FP32 bits for the normal ones.
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "nvfp4_rdna2.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_nvfp4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float nvfp4_shfl_xor1(float v) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    return __shfl_xor(v, 1, 32);   // one ds_bpermute on gfx1030 (a DPP quad_perm would take inline asm; one a 256 values)
#else
    return __shfl_xor_sync(0xffffffffu, v, 1, 32);
#endif
}

// Non-negative FP32 scale -> UE4M3FN code in [0x00 .. 0x7E] (max 448.0f, never the NaN 0x7F).
__device__ __forceinline__ uint8_t nvfp4_f32_to_ue4m3_rne(float s) {
    s = (s > 448.0f) ? 448.0f : ((s > 0.0f) ? s : 0.0f);
    const uint32_t sub_code  = static_cast<uint32_t>(rintf(s * 512.0f));            // below 2^-6: steps of 2^-9
    const uint32_t u         = __float_as_uint(s);
    const uint32_t lsb       = (u >> 20) & 1u;
    const uint32_t norm_code = ((u + 0x0007FFFFu + lsb) >> 20) - 960u;             // 3 mantissa bits, bias 127 -> 7
    return static_cast<uint8_t>((s < 0.015625f) ? sub_code : norm_code);
}

// Signed FP32 normalized value -> 4-bit E2M1 code [0..15] (bit 3 = sign, bits 2..0 = magnitude).
__device__ __forceinline__ uint32_t nvfp4_f32_to_e2m1_rne(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    ax = (ax > 6.0f) ? 6.0f : ((ax > 0.0f) ? ax : 0.0f);
    const uint32_t sub_code  = static_cast<uint32_t>(rintf(ax * 2.0f));             // below 1: steps of 0.5
    const uint32_t u         = __float_as_uint(ax);
    const uint32_t lsb       = (u >> 22) & 1u;
    const uint32_t norm_code = ((u + 0x001FFFFFu + lsb) >> 22) - 252u;             // 1 mantissa bit, bias 127 -> 1
    return sign | ((ax < 1.0f) ? sub_code : norm_code);
}

__device__ __forceinline__ void nvfp4_store_chunk256(uint8_t* pool, long long row, int row_bytes, int nibble_bytes,
                                                     int d0, int lane, uint32_t word, uint8_t scale_u8) {
    uint8_t* dst = pool + row * (long long) row_bytes;
    reinterpret_cast<uint32_t*>(dst)[(d0 >> 3) + lane] = word;
    if ((lane & 1) == 0) dst[nibble_bytes + (d0 >> 4) + (lane >> 1)] = scale_u8;
}

__device__ __forceinline__ void nvfp4_quantize_and_store(
    uint8_t* slot_pool, uint8_t* host_pool, uint8_t* stage_pool,
    long long slot_row, long long ident_row, int row_bytes, int nibble_bytes,
    const float* src_row, int head_dim, int lane) {
    for (int d0 = 0; d0 < head_dim; d0 += 256) {
        const float4* src4 = reinterpret_cast<const float4*>(src_row + d0);
        const float4 f0 = src4[lane * 2 + 0];
        const float4 f1 = src4[lane * 2 + 1];
        const float x[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};

        // a group of 16 spans two adjacent lanes: the amax over the pair is one shuffle
        const float local_amax = fmaxf(
            fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
            fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
        const float group_amax = fmaxf(local_amax, nvfp4_shfl_xor1(local_amax));

        const uint8_t scale_u8  = nvfp4_f32_to_ue4m3_rne(__fdiv_rn(group_amax, 6.0f));
        const float   scale_q   = nvfp4::nvfp4_ue4m3_to_f32(scale_u8);
        const float   inv_scale = (scale_q > 0.0f) ? __fdiv_rn(1.0f, scale_q) : 0.0f;

        uint32_t word = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            word |= nvfp4_f32_to_e2m1_rne(x[i] * inv_scale) << (i * 4);
        }

        if (slot_row >= 0) nvfp4_store_chunk256(slot_pool, slot_row, row_bytes, nibble_bytes, d0, lane, word, scale_u8);
        if (host_pool != nullptr) nvfp4_store_chunk256(host_pool, ident_row, row_bytes, nibble_bytes, d0, lane, word, scale_u8);
        if (stage_pool != nullptr) nvfp4_store_chunk256(stage_pool, ident_row, row_bytes, nibble_bytes, d0, lane, word, scale_u8);
    }
}

// Decode / verify steps: grid (kv_heads, 1, n_steps * planes), 32 threads - one Wave32 a (step, kv_head, K or V).
__global__ void __launch_bounds__(32) kv_append_nvfp4_kernel(
    uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
    int step_stride, int planes,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v    = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = (int) blockIdx.x, lane = (int) threadIdx.x;

    const int nibble_bytes = head_dim >> 1;
    const int row_bytes    = nibble_bytes + (head_dim >> 4);
    const long long page      = (long long) table[pos / page_size];
    const long long slot_row  = (page >= 0) ? ((page * kv_heads + h) * page_size + (pos % page_size)) : -1ll;
    const long long ident_row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);

    uint8_t* slot_pool = is_v ? v_nvfp4 : k_nvfp4;
    uint8_t* host_pool = (host.k_nvfp4 != nullptr) ? (is_v ? host.v_nvfp4 : host.k_nvfp4) : nullptr;
    if (slot_row < 0 && host_pool == nullptr) return;

    const float* src_row = (is_v ? vcur : kcur) + ((long long) step_idx * kv_heads + h) * head_dim;
    nvfp4_quantize_and_store(slot_pool, host_pool, nullptr, slot_row, ident_row, row_bytes, nibble_bytes, src_row, head_dim, lane);
}

// The prompt path: grid (T, kv_heads, 2), 32 threads.
__global__ void __launch_bounds__(32) kv_append_nvfp4_batch_kernel(
    uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
    const int32_t* __restrict__ table, int64_t pos0,
    const float* __restrict__ K, const float* __restrict__ V,
    int kv_heads, int head_dim, int page_size, KvHostPools host, KvHostPools stage) {
    const long long t   = (long long) blockIdx.x;
    const long long pos = pos0 + t;
    const int h = (int) blockIdx.y, lane = (int) threadIdx.x;
    const bool is_v = blockIdx.z != 0u;

    const int nibble_bytes = head_dim >> 1;
    const int row_bytes    = nibble_bytes + (head_dim >> 4);
    const long long page      = (long long) table[pos / page_size];
    const long long slot_row  = (page >= 0) ? ((page * kv_heads + h) * page_size + (pos % page_size)) : -1ll;
    const long long ident_row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);

    if (is_v && v_nvfp4 == nullptr && (host.v_nvfp4 == nullptr && stage.v_nvfp4 == nullptr)) return;   // a K-only call
    uint8_t* slot_pool  = is_v ? v_nvfp4 : k_nvfp4;
    uint8_t* host_pool  = (host.k_nvfp4  != nullptr) ? (is_v ? host.v_nvfp4  : host.k_nvfp4)  : nullptr;
    uint8_t* stage_pool = (stage.k_nvfp4 != nullptr) ? (is_v ? stage.v_nvfp4 : stage.k_nvfp4) : nullptr;
    if (slot_row < 0 && host_pool == nullptr && stage_pool == nullptr) return;

    const float* src_row = (is_v ? V : K) + (t * kv_heads + h) * head_dim;
    nvfp4_quantize_and_store(slot_pool, host_pool, stage_pool, slot_row, ident_row, row_bytes, nibble_bytes, src_row, head_dim, lane);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused reader's path).
__global__ void __launch_bounds__(32) kv_gather_nvfp4_kernel(
    const uint8_t* __restrict__ k_nvfp4, const uint8_t* __restrict__ v_nvfp4,
    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const long long id    = (long long) blockIdx.x;
    if (id >= n_ids) return;
    const int h = (int) blockIdx.y, lane = (int) threadIdx.x;

    const int cell = ids[id];
    // a cell the stream could not make resident this call has page -1 (kv_stream.cu, the overflow path): its row reads as zeros,
    // which the attention weights at zero - the fused readers mask it; here a zero scale gives the same (08.12., the review)
    const long long page = (long long) table[cell / page_size];
    const bool missing = page < 0;
    const int nibble_bytes = head_dim >> 1;
    const int row_bytes    = nibble_bytes + (head_dim >> 4);
    const long long row    = ((missing ? 0 : page) * kv_heads + h) * page_size + (cell % page_size);

    if (missing) {   // a cell the stream could not make resident this call: zeros, which no attention weighs
        for (int d0 = 0; d0 < head_dim; d0 += 256) {
            const long long z = (id * kv_heads + h) * head_dim + d0 + lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) { k_scratch[z + j] = 0; v_scratch[z + j] = 0; }
        }
        return;
    }
    const uint8_t* krow = k_nvfp4 + row * row_bytes;
    const uint8_t* vrow = v_nvfp4 + row * row_bytes;
    for (int d0 = 0; d0 < head_dim; d0 += 256) {
        const uint32_t kw = reinterpret_cast<const uint32_t*>(krow)[(d0 >> 3) + lane];
        const uint32_t vw = reinterpret_cast<const uint32_t*>(vrow)[(d0 >> 3) + lane];
        const float ksc = nvfp4::nvfp4_ue4m3_to_f32(krow[nibble_bytes + (d0 >> 4) + (lane >> 1)]);
        const float vsc = nvfp4::nvfp4_ue4m3_to_f32(vrow[nibble_bytes + (d0 >> 4) + (lane >> 1)]);
        const long long dst_base = (id * kv_heads + h) * head_dim + d0 + lane * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 kf = __half22float2(nvfp4::nvfp4_unpack2_half2(kw >> (j * 8)));
            const float2 vf = __half22float2(nvfp4::nvfp4_unpack2_half2(vw >> (j * 8)));
            k_scratch[dst_base + 2 * j + 0] = f16_from_f32(kf.x * ksc);
            k_scratch[dst_base + 2 * j + 1] = f16_from_f32(kf.y * ksc);
            v_scratch[dst_base + 2 * j + 0] = f16_from_f32(vf.x * vsc);
            v_scratch[dst_base + 2 * j + 1] = f16_from_f32(vf.y * vsc);
        }
    }
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim <= 0 || s.head_dim % 256 != 0) {
        std::fprintf(stderr, "%s: head_dim must be a positive multiple of 256\n", what);
        std::exit(1);
    }
}

}  // namespace

void kv_append_nvfp4_steps(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                           int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                           void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_nvfp4");
    if (v_nvfp4 == k_nvfp4 && vcur != kcur) {     // two planes over one pool from two sources would race (a caller's mistake)
        std::fprintf(stderr, "kv_append_nvfp4: K and V name one pool but two sources\n");
        std::exit(1);
    }
    const int planes = (v_nvfp4 == nullptr || v_nvfp4 == k_nvfp4) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) (n_steps * planes));
    kv_append_nvfp4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_nvfp4 launch");
}

void kv_append_nvfp4_step(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host) {
    kv_append_nvfp4_steps(k_nvfp4, v_nvfp4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_nvfp4(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream,
                     const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_nvfp4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2u);
    kv_append_nvfp4_batch_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        host ? *host : KvHostPools{}, stage ? *stage : KvHostPools{});
    check("kv_append_nvfp4 batch launch");
}

void kv_gather_nvfp4_step(const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, const int32_t* page_table,
                          const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                          uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_256(s, "kv_gather_nvfp4");
    kv_gather_nvfp4_kernel<<<dim3((unsigned) max_ids, (unsigned) s.n_head_kv), 32, 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_nvfp4 launch");
}

}  // namespace strata::kernels
