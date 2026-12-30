// engine/src/glimmer15/glimmer_fq4_sdot4_q8_256.cuh
// Embedded gfx1030 Wave32 FQ4_256 x Q8_256 sdot4 prefill GEMM:
//   - q8b128   (256t, 128x128 strided-B): 46.0T kernel / 44.6T E2E (71.2% of 64.6T peak)
//   - fq4_128t (128t, 128x64 0-conflict): 44.2T kernel / 43.3T E2E (faster on smaller N/T)
#pragma once

#if defined(STRATA_GLIMMER_HIP)

#include "glimmer_fq4_sdot4_hsaco.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace strata::glimmer::fq4_q8_256 {

struct __attribute__((packed)) BlockQ8_256 {
    float d;
    float s;
    int8_t qs[256];
};
static_assert(sizeof(BlockQ8_256) == 264, "BlockQ8_256 must be 264 bytes");

__global__ void k_quant_f32_to_q8_256(const float* __restrict__ x,
                                      BlockQ8_256* __restrict__ y,
                                      int n_kb) {
    const int kb = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const float* xp = x + (static_cast<size_t>(t) * n_kb + kb) * 256;
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = xp[i * 32 + lane];
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float d_f = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    BlockQ8_256* out = y + static_cast<size_t>(t) * n_kb + kb;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v[i] * inv))) : 0;
        out->qs[i * 32 + lane] = static_cast<int8_t>(q);
        s += q;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor(s, d, 32);
    if (lane == 0) {
        out->d = d_f;
        out->s = static_cast<float>(s) * d_f;
    }
}

inline void launch_quant_f32_to_q8_256(const float* x, void* dst, int K, int T, hipStream_t stream) {
    const int n_kb = K >> 8;
    hipLaunchKernelGGL(k_quant_f32_to_q8_256, dim3(n_kb, T), dim3(32), 0, stream,
                       x, static_cast<BlockQ8_256*>(dst), n_kb);
}

struct DeviceMods {
    bool init = false;
    bool ok = false;
    hipModule_t mod128 = nullptr;
    hipFunction_t fn128 = nullptr;
    hipModule_t mod64t = nullptr;
    hipFunction_t fn64t = nullptr;
};

inline DeviceMods* get_device_mods() {
    static std::mutex mu;
    static DeviceMods mods[16];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    auto& dm = mods[dev];
    if (dm.init) return dm.ok ? &dm : nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (dm.init) return dm.ok ? &dm : nullptr;
    dm.init = true;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    const uint8_t* img128 = nullptr;
    const uint8_t* img64t = nullptr;
    if (strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1030")) {
        img128 = k_fq4_sdot4_q8_256_128x128_hsaco;
        img64t = k_fq4_sdot4_q8_256_128x64_128t_hsaco;
    } else if (strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1031")) {
        img128 = gfx1031::k_fq4_sdot4_q8_256_128x128_hsaco;
        img64t = gfx1031::k_fq4_sdot4_q8_256_128x64_128t_hsaco;
    } else if (strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1032")) {
        img128 = gfx1032::k_fq4_sdot4_q8_256_128x128_hsaco;
        img64t = gfx1032::k_fq4_sdot4_q8_256_128x64_128t_hsaco;
    } else {
        return nullptr;
    }
    if (hipModuleLoadData(&dm.mod128, img128) != hipSuccess ||
        hipModuleGetFunction(&dm.fn128, dm.mod128, "fq4_sdot4_q8_256_128x128_f32") != hipSuccess ||
        hipModuleLoadData(&dm.mod64t, img64t) != hipSuccess ||
        hipModuleGetFunction(&dm.fn64t, dm.mod64t, "fq4_sdot4_q8_256_128x64_128t_f32") != hipSuccess) {
        std::fprintf(stderr, "[glimmer] fq4_q8_256: failed to load embedded HSACOs for %s on dev %d\n",
                     prop.gcnArchName[0] ? prop.gcnArchName : "unknown", dev);
        if (dm.mod128) (void)hipModuleUnload(dm.mod128);
        if (dm.mod64t) (void)hipModuleUnload(dm.mod64t);
        dm.mod128 = dm.mod64t = nullptr;
        (void)hipGetLastError();
        return nullptr;
    }
    dm.ok = true;
    std::fprintf(stderr, "[glimmer] fq4_q8_256 sdot4 prefill enabled (q8b128 46.0T / fq4_128t 44.2T on %s)\n",
                 prop.gcnArchName);
    return &dm;
}

inline bool launch_fq4_sdot4_q8_256_f32(const void* W_fq4, const void* X_q8_256,
                                        float* Y_f32, int K, int N, int T, hipStream_t stream) {
    if (K <= 0 || N <= 0 || T <= 0 || (K & 255) != 0) return false;
    DeviceMods* dm = get_device_mods();
    if (!dm) return false;
    const bool use_128x128 = (T >= 512 && N >= 4096);
    hipFunction_t fn = use_128x128 ? dm->fn128 : dm->fn64t;
    const int bm = 128;
    const int bn = use_128x128 ? 128 : 64;
    const unsigned threads = use_128x128 ? 256u : 128u;
    struct __attribute__((packed)) Args {
        const void* w;
        const void* x;
        float* y;
        int n_in;
        int n_out;
        int T;
    } args{W_fq4, X_q8_256, Y_f32, K, N, T};
    size_t arg_sz = sizeof(args);
    void* cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,    &arg_sz,
        HIP_LAUNCH_PARAM_END
    };
    return hipModuleLaunchKernel(
               fn,
               static_cast<unsigned>((N + bm - 1) / bm),
               static_cast<unsigned>((T + bn - 1) / bn),
               1,
               threads, 1, 1,
               0, stream, nullptr, cfg) == hipSuccess;
}

}  // namespace strata::glimmer::fq4_q8_256

#endif  // STRATA_GLIMMER_HIP
