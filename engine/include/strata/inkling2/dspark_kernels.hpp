// include/strata/inkling2/dspark_kernels.hpp - M3c-4: the DSpark kernel surface.
//
// The device kernels land here as the GPU phase arrives (verification consumes bitlab's M2
// prefill path at S_q = 4..7 - the agreed route, no inkling2_attn.cu contact; the hook anchors
// to his ForwardHooks struct once it lands). Until then this header carries the launch surface
// and the exact CPU references of the two commit-stage stages (mix and the block's inputs),
// tested against Basalt's kernel semantics - they are the parity gold for the GPU ports.
//
// The GPU launchers are declared and safely stubbed: calling one without the GPU build fails
// with a clear error instead of linking surprises.

#pragma once

#include "strata/inkling2/dspark.hpp"

#include <cstdint>
#include <string>

namespace strata::inkling2 {

/// The mixes' inputs (Basalt's DsMixArgs): alpha [kDsMixes][kDsTargets] (each row softmaxed -
/// DsparkWeights::finish's product), norm[j] mix j's RMS norm weights [kDsWidth], eps the RMS epsilon.
struct DsMixArgs {
    const float* alpha = nullptr;
    const float* norm[kDsMixes] = {};
    float eps = 1e-6f;
};

/// Row r's mixes on the CPU - the exact reference of mix_stage (dspark.cu:76):
/// m = sum_k alpha[j][k] * tap[k][kDsTargets-slice row r], then RMS-normalized and scaled by
/// norm[j]. Mixes 0..2 land at out + j * out_stride + r * kDsWidth; mix 3 (the Markov head's
/// context) at the fr ring row pos[r] % fr_cap. pos3[r * 3..] gets pos[r] once (from mix 0).
void dspark_mix_host(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a,
                     float* out, int64_t out_stride, const int32_t* pos, float* fr, int fr_cap,
                     int32_t* pos3);

/// The block's input rows on the CPU - the exact reference of block_inputs_stage (dspark.cu:148):
/// row 0 x = rms(embed(anchor)) * norm (the target's BF16 embedding row, embed_norm weights),
/// rows 1..7 x = mask. pos3[t * 3..] = pos0 + t. Row 1 is the Markov head's start: prev = anchor,
/// state = 0, w1_row = w1's anchor row (BF16, rank entries). Row 2 copies the Markov context of
/// position pos0 - 1 out of the fr ring. `block` rows >= 3 (the anchor and at least two masks).
void dspark_block_inputs_host(const uint16_t* embedding, int32_t anchor, int64_t pos0, int block,
                              const float* embed_norm, float eps, const float* mask, float* x,
                              int32_t* pos3, int32_t* prev, float* state, const float* fr,
                              int fr_cap, float* fr_out, const uint16_t* w1, uint16_t* w1_row);

// ---- GPU launchers (declared; stubbed until the GPU phase) -------------------------------------------------------------

/// Enqueues row r's mixes (the mix_kernel launch's work). Fails with `err` until the GPU build.
bool dspark_mix(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a,
                float* out, int64_t out_stride, const int32_t* pos, float* fr, int fr_cap,
                int32_t* pos3, void* stream, std::string& err);

/// Enqueues the block's input rows (the block_inputs_kernel launch's work). Fails until the GPU build.
bool dspark_block_inputs(const uint16_t* embedding, const int32_t* meta, const float* embed_norm,
                         float eps, const float* mask, int block, float* x, int32_t* pos3,
                         int32_t* prev, float* state, const float* fr, int fr_cap, float* fr_out,
                         const uint16_t* w1, uint16_t* w1_row, void* stream, std::string& err);

// ---- the head, screened -----------------------------------------------------------------------------------------------

/// One q8_1 activation block (ggml's block_q8_1: an fp16 scale, an fp16 sum slot, 32 int8 codes).
struct DsQ81 {
    uint16_t d = 0;      ///< fp16 scale (the low half of ggml's half2)
    uint16_t sum = 0;    ///< ggml's sum slot (the head's dots compute the sum from the codes)
    int8_t qs[32] = {};
};

/// Quantizes one activation row into q8_1 blocks (ggml quantize_row_q8_1 semantics: d = amax/127
/// in fp16, codes = rint(x/d)). `n` a multiple of 32; `out` holds n/32 blocks.
void dspark_q81_quantize(const float* x, int n, DsQ81* out);

/// Draft row v's exact logit: cap * tanh((head_v . h + fold_v . lat + fold_b[v]) / cap) - the two
/// dots are Q8_0 rows against q8_1 blocks (scale product per block, code dot within).
float dspark_head_logit_host(const uint8_t* head_row_q8, const uint8_t* fold_row_q8, float fold_b_v,
                             const DsQ81* h_row, const DsQ81* lat_row, float cap);

/// The exact head over every vocabulary row: the pick (first argmax, ties to the lower token) and
/// its softmax probability over the exact logits. The parity gold for the screened pick.
void dspark_head_exact_host(const uint8_t* head_q8, const uint8_t* fold_q8, const float* fold_b,
                           int64_t n_rows, const DsQ81* h_row, const DsQ81* lat_row, float cap,
                           int64_t* out_token, float* out_conf);

/// The screened pick (head_pick's functional semantics): approximate scores from the 2-bit copies
/// (head term against the screens' rows, fold term per draft, fold_bp in screen row order), keep
/// every row within kDelta of the best up to kMaxCand, rescore those exactly, pick the best (ties
/// to the lower token) with the softmax probability over the exact logits of the candidates.
/// `approx_scr` must hold tiles*32 floats (the scratch the GPU kernel uses per draft).
void dspark_head_pick_host(const uint8_t* head_q8, const DsparkScreen& head_sc, const uint8_t* fold_q8,
                           const DsparkScreen& fold_sc, const float* fold_bp, int64_t n_rows,
                           const DsQ81* h_row, const DsQ81* lat_row, float cap,
                           float* approx_scr, int64_t* out_token, float* out_conf);

} // namespace strata::inkling2

/// One markov-chain step on the device: the w1 row gather (BF16 -> f32), the w2 dot + the base add
/// + the argmax. All the pointers are device pointers; the layouts match dspark_markov_chain_host.
bool dspark_markov_step_gpu(const uint16_t* w1_bf16, const float* w2, const float* base,
                            float* cols, int64_t* prev, float* w1prev, float* chunk_best_val,
                            int* chunk_best_idx, int64_t rank, int64_t n_vocab, int n_blocks,
                            int block_drafts, int pos_i, void* stream, std::string& err);
