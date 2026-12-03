// include/strata/kernels/inkling2_moe.hpp - Inkling-2-Mini's routed experts of one visit, the weights resident.
//
// The blobs are the pack's (tools/convert/inkling2_gguf_to_pack.py, native_experts.txt, gate_up_form raw):
// every expert of a layer the same size, [gate rows 0..n_ff-1 | up rows 0..n_ff-1 | down rows 0..n_embd-1 |
// 16-B tail {s_gu, s_gu, s_down, 0} f32], the rows unmodified GGUF blocks. One launch takes the router's
// k experts of the visit together: the expert ids, the router weights and the tail scales are read on the
// device, nothing comes back to the host between the router and the expert output. The dot products are
// llama.cpp's (iq_vecdot.cuh): the activation is q8_1 (native_quantize_q8_1 / quantize_q8_1_rows), a warp
// takes a row, the lane-strided partial sums end in a xor tree - the same sums, in the same order, on every run.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// ---- dense matrices against q8_1 activations in one launch (the attention projections of a visit, the head)
struct Ink2Mat { int type = 0; const uint8_t* w = nullptr; const uint8_t* x_q8_1 = nullptr; float* y = nullptr; int n_out = 0; size_t row_bytes = 0; };
struct Ink2Mats { Ink2Mat m[8]; int n = 0; };

/// Types ink2_gemv_multi takes: Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14).
bool ink2_gemv_type_ok(int type) noexcept;
/// Appends a matrix to `mats` (its activation in q8_1 form, `n_out` rows of `n_in` values of its GGUF type);
/// 0 when the list is full or the type is not taken, else the matrix's bytes.
size_t ink2_gemv_push(Ink2Mats* mats, int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out);
/// One launch for the list: a warp a row (row_dot: the lane-strided calls of llama.cpp's dot, a xor tree).
void ink2_gemv_multi(const Ink2Mats& mats, int n_in, void* stream);

/// One layer's expert blobs on the device, with the byte geometry of a blob.
struct Ink2ExpertLayer {
    const uint8_t* blobs = nullptr;   // the layer's first expert
    size_t blob_bytes = 0;            // per expert
    size_t gu_row = 0;                // bytes per gate row and per up row (n_embd values of gu_type)
    size_t up_off = 0;                // the up rows' offset inside a blob
    size_t down_off = 0;              // the down rows' offset
    size_t d_row = 0;                 // bytes per down row (n_ff values of d_type)
    size_t tail_off = 0;              // the tail's offset: tail_off + 16 == blob_bytes
};

/// The layout of a layer's blobs; false (and `L` untouched) unless the types are supported and the geometry
/// closes on blob_bytes (the pack's invariant, checked before the first launch rather than read past a blob).
/// With n_expert > 0 and a stream, the slots' 16-byte tails are relocated to the slot end and the gap zeroed
/// (load time, synchronous): the grouped MMQ K-tile over-read past the last down row must land on zeros, not
/// on the tail's fp32 scales (their bytes misread as q8_0 scales carry NaN half patterns - the Q8-down NaN).
bool ink2_expert_layer(Ink2ExpertLayer* L, uint8_t* blobs, size_t blob_bytes, int gu_type, int d_type,
                       int n_embd, int n_ff, int n_expert = 0, void* stream = nullptr) noexcept;

/// gate/up: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19), IQ2_S (22);
/// down: Q8_0 (8), NVFP4 (40), MXFP4 (39), IQ4_NL (20).
bool ink2_moe_supported(int gu_type, int d_type) noexcept;

/// h [k][n_ff] = situ(s_gu_e * (gate_r . x), s_gu_e * (up_r . x)), r = 0..n_ff-1, e over ids[0..k) (device):
/// gate row r and up row r of expert ids[e] against x, the MLP input as n_embd/32 q8_1 blocks.
/// situ(g, u) = (4 tanh(g/4) sigmoid(g)) (25 tanh(u/25)).
void ink2_moe_gu(int gu_type, const Ink2ExpertLayer& L, const int32_t* ids, int k, const void* x_q8_1, float* h,
                 int n_embd, int n_ff, void* stream);

/// out [n_embd] = sum_e weights[e] * s_down_e * (down_i . h_e) in router order (e = 0..k-1), h_e the expert's
/// h row as n_ff/32 q8_1 blocks at h_q8_1 + e * (n_ff / 32) blocks. One launch.
/// the half-sum guard: pre-scale h's rows by 2^-k so the Q8_1 block sums (ds.y, FP16 <= 65504)
/// cannot overflow on Inkling's activation spikes; factors[row] receives 2^-k (the combine
/// rescales by it). The DS4/D2S6/D4 ds-layout types (Q2_K, Q4_K, Q8_0, IQ3_XXS...).
void ink2_guard_half_sums(float* h, int64_t rows, int64_t nff, float* factors, void* stream);
void ink2_moe_down(int d_type, const Ink2ExpertLayer& L, const int32_t* ids, const float* weights, int k,
                   const void* h_q8_1, float* out, int n_embd, int n_ff, void* stream);

// ---- the verify path's active-expert tiles (T*k <= 64 routes, one expert's blob read once per tile) ----
/// The route tables the verify MoE reads: all device buffers, caller-owned (VerifyScratch), filled by
/// ink2_verify_moe_pack in ONE static 1-block launch (no atomics, no memsets, deterministic route order -
/// HIP-graph-safe).
struct Ink2VerifyMeta {
    int32_t* sorted_tok = nullptr;     // [64] per sorted row: its token index
    int32_t* sorted_e = nullptr;       // [64] per sorted row: its expert
    float* sorted_w = nullptr;         // [64] per sorted row: the router weight
    int32_t* tok_to_sorted = nullptr;  // [routes] per route: its sorted row
    int32_t* tile_e = nullptr;         // [64] per tile (<= 4 rows of one expert): its expert
    int32_t* tile_cnt = nullptr;       // [64] per tile: its valid rows 1..4
    int32_t* tile_row0 = nullptr;      // [64] per tile: its first sorted row (rows tile_row0..+cnt-1)
    int32_t* tile_total = nullptr;     // [1] the tile count the kernels' grids early-exit on
};
void ink2_verify_moe_pack(const int32_t* ids, const float* weights, int routes, int k,
                          const Ink2VerifyMeta& meta, void* stream);
/// The tiles' fused gate/up + SiLU + per-row Q8_1 (one launch, the expert's gate/up rows read once per
/// tile): x_q8_1 stacks T rows of n_embd/32 q8_1 blocks (x_row_bytes apart), h_q8_1 receives up to 64
/// rows of n_ff/32 blocks (36 B each, the native_quantize_q8_1 block form).
void ink2_verify_moe_gu(int gu_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                        const void* x_q8_1, size_t x_row_bytes, void* h_q8_1, size_t h_row_bytes,
                        int n_embd, int n_ff, void* stream);
/// The same with the launch grids capped at max_tiles (the caller passes routes = T*k).
void ink2_verify_moe_gu_tiled(int gu_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                              const void* x_q8_1, size_t x_row_bytes, void* h_q8_1, size_t h_row_bytes,
                              int n_embd, int n_ff, int max_tiles, void* stream);
/// The tiles' down products into dm [64][n_embd] (one launch, the expert's down rows read once per tile).
void ink2_verify_moe_down(int d_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                          const void* h_q8_1, size_t h_row_bytes, float* dm,
                          int n_embd, int n_ff, void* stream);
void ink2_verify_moe_down_tiled(int d_type, const Ink2ExpertLayer& L, const Ink2VerifyMeta& meta,
                                const void* h_q8_1, size_t h_row_bytes, float* dm,
                                int n_embd, int n_ff, int max_tiles, void* stream);
/// out [T][n_embd] = per token the router-ordered sum of sorted_w * s_down * dm (the decode combine's
/// order and operations, bit for bit).
void ink2_verify_moe_combine(const Ink2VerifyMeta& meta, const float* tails, const float* dm,
                             float* out, int T, int k, int n_embd, void* stream);

}  // namespace strata::kernels
