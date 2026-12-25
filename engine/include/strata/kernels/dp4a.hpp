// include/strata/kernels/dp4a.hpp - the two instructions the kernels use that Pascal (sm_60) does not have.
//
// The engine is written for compute capability 7.5 and newer and refuses older cards at CMake configure time
// (a Pascal build passes -DSTRATA_EXPERIMENTAL_SM60=ON).  A GP100-class card is compute capability 6.0, which is
// missing exactly two things the i-quant kernels rely on:
//
//   * `__dp4a`, a byte-wise dot product, available from 6.1 (Pascal GP10x/GV11x).  The reference for its
//     fallback is llama.cpp's own (`ggml/src/ggml-cuda/common.cuh`), since the kernels in this directory are
//     transcribed from llama.cpp's vecdotq.cuh and that wrapper's operands are the same sites: it reinterprets
//     the operands as SIGNED bytes and accumulates in int32, which is what `__dp4a` does for these calls.  The
//     fallback below computes exactly that with four PTX `vmad` byte-select instructions, so it is bit-exact
//     rather than merely close (tools/sm60_dp4a_check.cu checks it against the byte-wise form).
//   * `__nanosleep`, available from 7.0 (Volta).  It only paces single-thread doorbell waits, so a loop that
//     spins without it is correct, merely busier.
//
// Both are compile-time selections on `__CUDA_ARCH__`, so one source tree builds for Pascal and for RTX
// 20/30/40/50 without a #define at the call sites.  A HIP build never takes either fallback: `__CUDA_ARCH__` is
// undefined there, so `STRATA_DP4A` is `__dp4a` (which `hip_compat/intrinsics.hpp` provides) and the pause is
// HIP's own `__nanosleep`.
#pragma once

#include <cstdint>
#if defined(STRATA_HIP_GFX906) || defined(__HIPCC__)
#include <cuda_runtime.h>   // HIP: __forceinline__, __nanosleep, half/half2
#endif
#include <cuda_fp16.h>

#if defined(__HIPCC__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
                           defined(__gfx1035__) || \
                           defined(__gfx1011__) || \
                           (defined(__gfx1012__) && !defined(STRATA_GFX1012_PORTABLE_DOT)) || \
                           defined(__gfx906__)  || defined(__gfx908__)  || defined(__gfx90a__)  || \
                           defined(__gfx940__)  || defined(__gfx941__)  || defined(__gfx942__))
#define STRATA_HIP_NATIVE_DOT 1
#else
#define STRATA_HIP_NATIVE_DOT 0
#endif

// v_dot2_f32_f16 (fdot2) exists on RDNA1.1/1.2 (gfx1011/gfx1012), RDNA2+, and gfx906+, NOT on Navi 10 (gfx1010).
#if defined(__HIPCC__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
                           defined(__gfx1035__) || \
                           defined(__gfx1011__) || defined(__gfx1012__) || \
                           defined(__gfx906__)  || defined(__gfx908__)  || defined(__gfx90a__)  || \
                           defined(__gfx940__)  || defined(__gfx941__)  || defined(__gfx942__)  || \
                           defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                           defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
                           defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_HIP_NATIVE_FDOT2 1
#else
#define STRATA_HIP_NATIVE_FDOT2 0
#endif

#if STRATA_HIP_NATIVE_DOT
__device__ __forceinline__ int strata_hip_dp4a(const int a, const int b, const int c) {
    // Emits v_dot4_i32_i8 / v_dot4c_i32_i8 on dot1-insts targets (gfx1011/1012/103x, gfx906+).
    return __builtin_amdgcn_sdot4(a, b, c, false);
}
#define STRATA_DP4A(a, b, c) strata_hip_dp4a((a), (b), (c))
#elif defined(__HIPCC__) && \
      (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
       defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
      __has_builtin(__builtin_amdgcn_sudot4)
__device__ __forceinline__ int strata_hip_dp4a(const int a, const int b, const int c) {
    // RDNA3/3.5/4 lack dot1-insts (sdot4); emit v_dot4_i32_iu8 via sudot4 with both inputs signed.
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
#define STRATA_DP4A(a, b, c) strata_hip_dp4a((a), (b), (c))
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    // PTX vmad with byte selectors: compiles to four VMAD.S8.S8 (cuobjdump -sass), no byte extraction.
    // Bit-exact with the byte-wise form it replaces: 1.07e9 cases (edge bytes, every per-lane byte pair, random),
    // 0 mismatches, ~2.2x faster in isolation on a Tesla P100 (tools/sm60_dp4a_check.cu).
    int r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        // The first instruction writes r before the remaining instructions
        // have read a/b. Equal-valued operands must not share its register.
        : "+&r"(r) : "r"(a), "r"(b));
    return r;
}
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))
#else
#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))
#endif

/// Bit-exact FP16 scale product __half2float(dw) * __low2float(ds) via v_dot2_f32_f16 on RDNA2+.
/// Zeroes the high half of both operands so lane 1 computes +0.0h * +0.0h, avoiding v_cvt_f32_f16.
__device__ __forceinline__ float strata_scale_mul_f16(const half dw, const half2 ds) {
#if STRATA_HIP_NATIVE_FDOT2
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t w_u32 = (uint32_t) __half_as_ushort(dw);
    const uint32_t x_u32 = __builtin_bit_cast(uint32_t, ds) & 0x0000FFFFu;
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, w_u32),
                                  __builtin_bit_cast(f16x2_t, x_u32), 0.0f, false);
#else
    return __half2float(dw) * __low2float(ds);
#endif
}

/// Bit-exact 2-way FP16 dot: float(a.x)*float(b.x) + float(a.y)*float(b.y) + c via v_dot2_f32_f16.
__device__ __forceinline__ float strata_dot2_f32_f16(const half2 a, const half2 b, const float c = 0.0f) {
#if STRATA_HIP_NATIVE_FDOT2
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, a),
                                  __builtin_bit_cast(f16x2_t, b), c, false);
#else
    const float2 af = __half22float2(a);
    const float2 bf = __half22float2(b);
    return af.x * bf.x + af.y * bf.y + c;
#endif
}

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract, and only pre-Volta CUDA has no `__nanosleep` at all.
__device__ __forceinline__ void strata_spin_pause() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // sm_6x: the loop spins.  Every call site is a single-thread doorbell wait, so nothing else is delayed.
#else
    __nanosleep(100);
#endif
}
