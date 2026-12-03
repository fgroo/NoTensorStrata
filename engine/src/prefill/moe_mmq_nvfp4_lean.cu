// src/prefill/moe_mmq_nvfp4_lean.cu - STRATA_HIP_NVFP4_LEAN=1: the NVFP4 grouped MMQ units of
// moe_mmq.cu (mul_mat_q_switch_J<GGML_TYPE_NVFP4, true>, the force_fallback path the chunked
// experts always take) built again with every DP4A through the wrapper below. ggml's
// ggml_cuda_dp4a is renamed while common.cuh defines it; a sum that starts at the constant 0
// gets one VOP3 v_dot4_i32_i8 with the inline 0 - the compiler otherwise moves 0 into the
// sum's register for the tied v_dot4c form (222 v_mov in the J64 kernel -> 94, 240 -> 218
// VGPRs). The same integers, so the same products to the bit. The templates are renamed so
// this unit's instantiations cannot fold with moe_mmq.cu's (ODR). Upstream reference:
// polystrata 04bf1783 (their mmq_nvfp4_lean.cu; RX 6700 XT: gu at 128 rows 11.67 -> 10.90 ms,
// down tail 6.62 -> 6.23, bitwise; J8 grows 94 -> 175 VGPRs, hence the >8-row gate).
#define ggml_cuda_dp4a ggml_cuda_dp4a_ggml
#include "common.cuh"
#undef ggml_cuda_dp4a
static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if defined(GGML_USE_HIP) && defined(RDNA2)
    if (__builtin_constant_p(c) && c == 0) {
        int r;
        asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
        return r;
    }
#endif
    return ggml_cuda_dp4a_ggml(a, b, c);
}
#define mul_mat_q_switch_J strata_mmq_lean_mul_mat_q_switch_J
#define mul_mat_q_case strata_mmq_lean_mul_mat_q_case
#include "mmq.cuh"

#include "strata/prefill/moe_mmq.hpp"

namespace strata::prefill::mmq {

void strata_mmq_nvfp4_lean(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s) {
    mul_mat_q_switch_J<GGML_TYPE_NVFP4, true>(ctx, a, s);
}

}  // namespace strata::prefill::mmq
