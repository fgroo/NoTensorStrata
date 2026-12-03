// include/strata/inkling2/dflash2_kernels.hpp - the DFlash2 drafter's GPU launchers (the device
// code lives in dflash2_kernels.cu, compiled as HIP). All activations f32, weights bf16 verbatim
// from the pack; f32 accumulation. Geometry comes from the pack (dflash2.hpp), the kernels take
// it per call.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::inkling2 {
namespace df2k {

/// y[r][N] = W[N, K](bf16) . x[r][K]  for `rows` f32 rows (x/y contiguous).
void gemv_bf16(const uint16_t* w, const float* x, float* y, int N, int K, int rows, cudaStream_t s);

/// out[r] = rms(x[r]) * w  (E-wide f32 rows, bf16 weight).
void rms_bf16w(const float* x, const uint16_t* w, float* out, int rows, int E, float eps, cudaStream_t s);
/// The same with an f32 weight (the target's token_embd_norm as the model holds it).
void rms_f32w(const float* x, const float* w, float* out, int rows, int E, float eps, cudaStream_t s);

/// Per-head RMS norm in place: x[r][H][D], weight [D] bf16, eps over the D slice.
void rms_heads(float* x, const uint16_t* w, int rows, int H, int D, float eps, cudaStream_t s);

/// The block's 2-tap dynamic conv (build_dflash2_conv, side 0 in / 1 out), out-of-place:
///   out[t][c] = sum_tau (bf16(base[c + E*tau + E*K*side]) + dyn[t][g + G*tau + G*K*side]) * in[t-tau][c]
/// with g = c / group and in[t-tau] = 0 for tau > t (the taps never cross the block).
/// `add` (optional) is added elementwise after the conv (the residual).
void conv_block(const float* in, const float* dyn, const uint16_t* base, float* out,
                int rows, int E, int kernel, int groups, int group, int side, const float* add,
                cudaStream_t s);

/// NeoX rope in place on x[r][H][D] (pairing d, d + D/2), position pos0 + r; `freq` is the
/// host-computed [D/2] frequency table (powf in double - __powf's angle drift costs acceptance).
void rope_rows(float* x, int rows, int H, int D, int pos0, const float* freq, cudaStream_t s);
/// The same at the positions of pos[r] (the encoder's injected rows).
void rope_rows_at(float* x, const int* pos, int rows, int H, int D, const float* freq, cudaStream_t s);

/// Scatter value rows into the position-keyed ring: dst[(pos[r] % cap) * D + c] = src[r][c].
void scatter_rows(const float* src, const int* pos, float* dst, int rows, int D, int cap, cudaStream_t s);

/// Non-causal SWA block attention over the ring: rows r = 0..B-1 at pos0 + r, kv head
/// g = h / (H / KVH), window [p_lo, pos0 + B - 1], keys/values from the ring (the block's own
/// rows were scattered in first). out[r][H*D], scale 1/sqrt(D).
/// `scores` scratch [B][H][cap], `ml` scratch [2][B][H].
void block_attn(const float* q, const float* ring_k, const float* ring_v, float* scores, float* ml,
                float* out, int B, int H, int KVH, int D, int cap, int pos0, int p_lo, cudaStream_t s);
/// The graph-captured form: pos0/p_lo/p_hi read from *pos0_dev (window = the SWA window).
void block_attn_pos(const float* q, const float* ring_k, const float* ring_v, float* scores, float* ml,
                    float* out, int B, int H, int KVH, int D, int cap,
                    const int* pos0_dev, int window, cudaStream_t s);

/// silu(a) * b, elementwise over rows*N.
void silu_mul(const float* a, const float* b, float* out, int rows, int N, cudaStream_t s);

/// Per row: the top_k maxima of x[r][0..n_vocab) (lower id wins ties), the ids in cand[r],
/// their logits in unary[r]; `stride` is the padded row stride of x. Exact 2-stage form:
/// one VRAM pass per row, the stage-1 partials land in part_vals/part_ids
/// ([rows][ceil(n_vocab / (256*8))][top_k] each - 98 blocks at the 200058 vocab).
void topk16(const float* x, float* part_vals, int32_t* part_ids, int* cand, float* unary,
            int rows, int stride, int n_vocab, int top_k, cudaStream_t s);

}  // namespace df2k
}  // namespace strata::inkling2
