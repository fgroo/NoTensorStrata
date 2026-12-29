// quant/kernels/arch/gfx1030/e2m1_rdna2_t1.cuh - Thin Tier-1 wrapper for RDNA 2 (gfx1030 / Wave32).
// References quant/codecs/e2m1_rdna2.cuh directly (single copy of truth; zero duplication).
// Header-only __device__ __forceinline__, zero STL/heap dependencies, zero -fgpu-rdc.
#pragma once

#include "../../../codecs/e2m1_rdna2.cuh"

namespace strata::quant::arch::gfx1030 {

// Type aliases
using ::strata::quant::buf_rsrc_t;
using ::strata::quant::f16x2_t;
using ::strata::quant::MubufCache;
using ::strata::quant::u32x4_t;

// Constants
using ::strata::quant::kE2M1LutHi;
using ::strata::quant::kE2M1LutLo;
using ::strata::quant::kGfx10BufRsrcWord3;

// Bit-cast helpers
using ::strata::quant::bits_to_f32;
using ::strata::quant::f32_to_bits;

// E2M1 (FP4) -> half2 unpack + reference
using ::strata::quant::e2m1_nibble_to_f32_ref;
using ::strata::quant::e2m1x2_to_half2;
using ::strata::quant::e2m1x2_to_half2_bits;
using ::strata::quant::e2m1x8_to_half2x4;
using ::strata::quant::perm_b32_u;

// MUBUF raw 128-bit loads (compiler-tracked s_waitcnt vmcnt + HW OOB zeroing)
using ::strata::quant::buffer_load_x4;
using ::strata::quant::buffer_load_x4_dlc;
using ::strata::quant::buffer_load_x4_slc;
using ::strata::quant::buffer_load_x4_slc_dlc;
using ::strata::quant::make_mubuf_desc;

// BF16 -> FP32 unpack
using ::strata::quant::bf16_to_f32;
using ::strata::quant::bf16x2_to_f32x2;

// Wave32 reductions & FP16 dot2
using ::strata::quant::dot2_f16_acc;
using ::strata::quant::wave32_reduce_sum_permlane;
using ::strata::quant::wave32_reduce_sum_shfl;
using ::strata::quant::wave32_reduce_sum_swizzle;

// 4x multi-in-flight MUBUF prefetch (L3b WIN: <=64 VGPR / 16w, 0 spills)
using ::strata::quant::dot_e2m1_chunk;
using ::strata::quant::e2m1_gemv_row_4x;
using ::strata::quant::load_x_and_dot_e2m1;
using ::strata::quant::mubuf_prefetch_4x;
using ::strata::quant::mubuf_read_xor_4x;
using ::strata::quant::wave_row_sgpr;

}  // namespace strata::quant::arch::gfx1030
