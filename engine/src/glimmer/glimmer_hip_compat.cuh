#pragma once
// HIP / CUDA portability header for Muse-Glimmer 1.5 (strata-glimmer, gfx1030 Wave32).
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#ifndef STRATA_GLIMMER_HIP
#define STRATA_GLIMMER_HIP 1
#endif
#include "strata/hip_compat/cuda_runtime.h"
#include "strata/hip_compat/cublas_v2.h"
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstring>

using __nv_bfloat16 = hip_bfloat16;
using cudaDataType_t = hipDataType;

__device__ __host__ __forceinline__ float glimmer_bf16_to_f32(__nv_bfloat16 x) {
    return float(x);
}
__device__ __host__ __forceinline__ __nv_bfloat16 glimmer_f32_to_bf16_rn(float x) {
    return hip_bfloat16(x);
}
#ifndef __bfloat162float
#define __bfloat162float(x) glimmer_bf16_to_f32(x)
#endif
#ifndef __float2bfloat16_rn
#define __float2bfloat16_rn(x) glimmer_f32_to_bf16_rn(x)
#endif

// Wave32 warp-shuffle helpers (HIP drops the explicit CUDA sync mask).
template <typename T>
__device__ __forceinline__ T glimmer_shfl_xor(T v, int mask) {
    return __shfl_xor(v, mask);
}
template <typename T>
__device__ __forceinline__ T glimmer_shfl_down(T v, int delta) {
    return __shfl_down(v, delta);
}
template <typename T>
__device__ __forceinline__ T glimmer_shfl_up(T v, int delta) {
    return __shfl_up(v, delta);
}
template <typename T>
__device__ __forceinline__ T glimmer_shfl(T v, int src_lane) {
    return __shfl(v, src_lane);
}
__device__ __forceinline__ uint64_t glimmer_ballot(int pred) {
    return static_cast<uint64_t>(__ballot(pred)) & 0xffffffffULL;
}
__device__ __forceinline__ int glimmer_ffs64(uint64_t mask) {
    return __ffsll(static_cast<unsigned long long>(mask));
}
__device__ __forceinline__ void glimmer_syncwarp() {
    __builtin_amdgcn_wave_barrier();
}

#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>

__device__ __host__ __forceinline__ float glimmer_bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}
__device__ __host__ __forceinline__ __nv_bfloat16 glimmer_f32_to_bf16_rn(float x) {
    return __float2bfloat16_rn(x);
}
template <typename T>
__device__ __forceinline__ T glimmer_shfl_xor(T v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
}
template <typename T>
__device__ __forceinline__ T glimmer_shfl_down(T v, int delta) {
    return __shfl_down_sync(0xffffffffu, v, delta);
}
template <typename T>
__device__ __forceinline__ T glimmer_shfl_up(T v, int delta) {
    return __shfl_up_sync(0xffffffffu, v, delta);
}
template <typename T>
__device__ __forceinline__ T glimmer_shfl(T v, int src_lane) {
    return __shfl_sync(0xffffffffu, v, src_lane);
}
__device__ __forceinline__ uint64_t glimmer_ballot(int pred) {
    return static_cast<uint64_t>(__ballot_sync(0xffffffffu, pred));
}
__device__ __forceinline__ int glimmer_ffs64(uint64_t mask) {
    return __ffs(static_cast<unsigned int>(mask));
}
__device__ __forceinline__ void glimmer_syncwarp() {
    __syncwarp();
}
#endif
