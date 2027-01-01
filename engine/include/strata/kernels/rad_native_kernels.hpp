// engine/include/strata/kernels/rad_native_kernels.hpp
// Zero-WMMA RDNA2/HIP dispatch for native Radiance (.rad) dense projections and grouped MoE experts.
#pragma once

#include <cstdint>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/rad_native_types.hpp"

namespace strata::kernels {

// Decode/verify dense linear (T=1..16) taking Strata's Q8_1 activation buffer directly.
void rad_native_mmvq(int rad_type, const void* desc, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream);

// Prefill dense linear (arbitrary T, FP16 input X with optional ldx/ldy/beta).
void rad_native_gemm_f16(int rad_type, const void* desc, const uint16_t* X_f16, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
                         void* stream);

// Grouped routed MoE experts for kNativeTypeRadTrellis slabs (HIP-graph safe, zero WMMA).
void rad_native_expert_grouped(const NativeExpertLayout& L,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int64_t cap_groups,
                               int64_t cap_entries,
                               const void* x_q8_1,
                               void* scratch,
                               float* out,
                               void* stream);

// Release process-wide preallocated activation scratch pools (optional cleanup).
void rad_native_prealloc_scratch();
void rad_native_release_scratch();

}  // namespace strata::kernels
