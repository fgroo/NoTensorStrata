// include/strata/kernels/rdna2_sdot4_dense.hpp
// Discrete RDNA2 (gfx1030/1031/1032) planar symmetric INT8 sdot4 dense prefill GEMM
// using padded-stride 256-thread 128x128 strided-B Wave32 AMDGPU ISA microkernels.
//
// Fused direct single-pass unpackers cover Qwen4-35B-A3B, Qwen3.8 & Muse-Glimmer dense types:
//   Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23)
// plus fallback via dequant_f16 -> quantize_f16_to_w8 for IQ3_XXS (18), IQ3_S (21), IQ2_S (22).
#pragma once

#include "../../../../primitives/gemm/rdna2_w8_sdot4/w8_sdot4_launch.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// True when this architecture has a matching embedded HSACO image set.
/// RDNA1 and architectures without a set return false for the ordinary GEMM fallback.
bool rdna2_sdot4_dense_arch_supported(const char* gcn) noexcept;

/// True when `ggml_type` has an RDNA2 sdot4 dense unpacker path (direct or via dequant_f16).
bool rdna2_sdot4_dense_supported(int ggml_type) noexcept;

/// True when `ggml_type` has a direct fused single-pass GGUF -> planar W8 unpacker.
bool rdna2_sdot4_dense_direct(int ggml_type) noexcept;

/// Recommended padded byte row stride for planar W8 matrices (breaks power-of-2 L2/HBM aliasing).
inline int64_t rdna2_w8_padded_ldk(int64_t K) noexcept {
    return strata::primitives::rdna2_w8_sdot4::padded_ldk(K);
}

/// Unpack GGUF matrix W[N, K] into planar symmetric INT8 (W_i8[N, ldk], W_d[N, K/kblock]).
/// `kblock` must be 32, 64, 128, or 256; K must be a multiple of 256.
bool rdna2_unpack_ggml_to_w8(int ggml_type, const void* W_blocks, int8_t* W_i8, float* W_d,
                             int64_t N, int64_t K, int kblock, void* stream,
                             int64_t ldk = 0, uint16_t* tmp_f16 = nullptr, int64_t tmp_f16_elems = 0);

/// Quantize FP16 activation matrix X[T, K] into planar symmetric INT8 (X_i8[T, ldk], X_d[T, K/kblock]).
bool rdna2_quant_f16_to_w8(const uint16_t* X_f16, int8_t* X_i8, float* X_d,
                           int64_t T, int64_t K, int kblock, void* stream, int64_t ldk = 0);

/// Launch padded-stride planar W8 sdot4 GEMM (256t 128x128 or 128t 128x64 zero-conflict):
///   Y[T, ldy] = X[T, K] @ W[N, K]^T.
/// `kblock` must be 32, 64, 128, or 256; W_i8/X_i8/ldk must be 8-byte aligned (16B for 128x64)
/// and K % kblock == 0. `tile_mode`: -1 = auto (env STRATA_RDNA2_SDOT4_TILE), 0 = 128x128, 1 = 128x64_128t.
bool rdna2_launch_w8_sdot4_gemm(const int8_t* W_i8, const float* W_d,
                                const int8_t* X_i8, const float* X_d,
                                float* Y_f32, int64_t K, int64_t N, int64_t T, int64_t ldy,
                                int kblock, void* stream, int64_t ldk = 0, int tile_mode = -1);

/// Full dense prefill GEMM: unpack W into `w8_scratch`, quantize X into `xq_buf` (auto-grown),
/// and execute the padded planar W8 sdot4 GEMM.
/// Returns false (no launch / safe fallback) if unsupported or scratch is too small.
bool rdna2_sdot4_dense_gemm(int ggml_type, const uint16_t* X_f16, const void* W_blocks,
                            float* Y_f32, int64_t T, int64_t N, int64_t K, int64_t ldy,
                            void* w8_scratch, size_t w8_scratch_bytes,
                            void*& xq_buf, size_t& xq_buf_bytes,
                            int kblock, void* stream, int tile_mode = -1);

}  // namespace strata::kernels
