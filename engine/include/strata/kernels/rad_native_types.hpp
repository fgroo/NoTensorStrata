// engine/include/strata/kernels/rad_native_types.hpp
// Native Radiance (.rad) weight descriptors and expert slab layout for zero-WMMA RDNA2/HIP execution.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Custom native_type IDs (disjoint from all GGML type IDs 0..49).
inline constexpr int kNativeTypeRadTrellis = 200;  // MAD-IQR narrow trellis (u3/u4/u5 + fwht128)
inline constexpr int kNativeTypeRadIq8r    = 201;  // Symmetric int8 * bf16[1x128] (plain or /fwht128)

// Host-side descriptor passed as `weights` to native_mmvq / Gemm::native when type == kNativeTypeRadTrellis.
struct RadTrellisLinearDesc {
    uint32_t bits = 0;          // 2..6 (pack.rad uses 5 for ssm_inz/attn_qg, 4 for experts)
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t run_tiles = 1;
    uint32_t mad_a = 0;
    uint32_t mad_b = 0;
    bool has_col_scale = false;
    bool apply_fwht128 = true;
    const uint32_t* d_units = nullptr;
    const float* d_row_scale = nullptr;
    const float* d_col_scale = nullptr;
    const uint16_t* d_bf16_scale = nullptr;
};

// Host-side descriptor passed as `weights` to native_mmvq / Gemm::native when type == kNativeTypeRadIq8r.
struct RadIq8rLinearDesc {
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool apply_fwht128 = true;
    const uint32_t* d_codes = nullptr;       // [rows, cols / 4] packed int8x4
    const uint16_t* d_bf16_scale = nullptr;  // [rows, cols / 128] bf16
};

// 64-byte header inside each repacked .rad trellis matrix (gate_up or down) in an expert slab.
struct alignas(64) RadExpertMatrixHdr {
    uint32_t bits;           // 4 for Qwen4-IQ4R-V4 routed experts
    uint32_t rows;           // 2*n_ff for gate_up (rows 0..n_ff-1 gate, n_ff..2*n_ff-1 up); n_embd for down
    uint32_t cols;           // n_embd for gate_up; n_ff for down
    uint32_t run_tiles;      // tcq_rows / 16
    uint32_t mad_a;
    uint32_t mad_b;
    uint32_t has_col_scale;  // 1 = f32 row_scale + f32 col_scale; 0 = bf16[rows, cols/128]
    uint32_t units_off;      // byte offset from this header to uint32_t units[] (64)
    uint32_t scale_off;      // byte offset to row_scale[] (or bf16_scale[])
    uint32_t col_scale_off;  // byte offset to col_scale[] (0 when has_col_scale == 0)
    uint32_t total_bytes;    // 64-byte aligned size of this matrix block
    uint32_t pad[5];
};
static_assert(sizeof(RadExpertMatrixHdr) == 64, "RadExpertMatrixHdr must be 64 bytes");

inline size_t rad_expert_matrix_bytes(uint32_t bits, int64_t rows, int64_t cols, bool has_col_scale) noexcept {
    const size_t unit_b = static_cast<size_t>(bits) * 256u;  // 2*B*32*4 = 256*B bytes per 16x128 unit
    const size_t nrt = static_cast<size_t>(rows / 16);
    const size_t nkb = static_cast<size_t>(cols / 128);
    const size_t units_bytes = nrt * nkb * unit_b;
    const size_t scale_bytes = has_col_scale
        ? (static_cast<size_t>(rows) * sizeof(float) + nkb * sizeof(float))
        : (static_cast<size_t>(rows) * nkb * sizeof(uint16_t));
    const size_t raw = sizeof(RadExpertMatrixHdr) + units_bytes + scale_bytes;
    return (raw + 63u) & ~static_cast<size_t>(63u);
}

// Default Qwen4 routed expert slab geometry (u4, has_col_scale=true):
//   gate_up [2*n_ff, n_embd] at offset 0
//   down    [n_embd, n_ff]   at offset rad_expert_gu_bytes(n_embd, n_ff)
inline size_t rad_expert_gu_bytes(int64_t n_embd, int64_t n_ff, uint32_t bits = 4u, bool has_col_scale = true) noexcept {
    return rad_expert_matrix_bytes(bits, 2 * n_ff, n_embd, has_col_scale);
}
inline size_t rad_expert_down_bytes(int64_t n_embd, int64_t n_ff, uint32_t bits = 4u, bool has_col_scale = true) noexcept {
    return rad_expert_matrix_bytes(bits, n_embd, n_ff, has_col_scale);
}
inline size_t rad_expert_slab_bytes(int64_t n_embd, int64_t n_ff, uint32_t bits = 4u, bool has_col_scale = true) noexcept {
    return rad_expert_gu_bytes(n_embd, n_ff, bits, has_col_scale) +
           rad_expert_down_bytes(n_embd, n_ff, bits, has_col_scale);
}

}  // namespace strata::kernels
