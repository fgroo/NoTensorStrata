// include/strata/inkling2/moe.hpp - the routed experts of one visit.
//
// The performance path: every layer's expert blobs are resident on the device as their GGUF bytes and the
// visit's k experts run in two grouped launches (inkling2_moe.hpp) - the activation q8_1, the products
// integer dots over the exact codes, the SiTU in between, the combine inside the down kernel. It is the
// reference's class of numerics (PolyStrata's lin_raw, llama.cpp's mul_mat_id with q8_1 activations); the
// host reference in double is chain_gold.cpp / walk.cpp's --moe2-test.
#pragma once

#include "strata/inkling2/pack.hpp"
#include "strata/kernels/inkling2_moe.hpp"

#include <string>

#include "strata/prefill/moe_mmq.hpp"

namespace strata::inkling2 {

/// One layer's experts on the device (Inkling2Model::experts): the blobs' byte geometry and their ggml types.
struct ResidentExperts {
    kernels::Ink2ExpertLayer geo;
    int gu_type = 0, d_type = 0;
    int n_expert = 128;
    float* tails_dev = nullptr;    // [n_expert][4] {s_gu, s_gu, s_down, 0} - the chunked path's scales
};

/// Scratch for k experts of n_embd-wide rows: the q8_1 MLP input, the k activation rows and their q8_1 form.
struct MoeScratch {
    void* x_q8 = nullptr;     // the MLP input: E/32 q8_1 blocks
    float* h = nullptr;       // [k][NFF] the experts' activation
    void* h_q8 = nullptr;     // [k][NFF/32] q8_1 blocks
    int n_embd = 0, k = 0;
};
MoeScratch* moe_scratch_create(int n_embd, int k, std::string& err);
void moe_scratch_free(MoeScratch* s);

/// One visit's experts. `x_f32` [E]: the normed MLP input; `ids`/`weights` [k] on the device (the router's
/// output); `out_dev` [E] f32 receives sum_e weights[e] * s_down_e * down_e(h_e) with
/// h_e = situ(s_gu_e * (gate_up_e . x)) [NFF] (beta 4, linear beta 25). Four launches on `stream`, no host
/// round trip; the inputs stay as the router left them.
bool forward_moe(const ResidentExperts& ex, const float* x_f32, const int32_t* ids_dev, const float* weights_dev,
                 int k, float* out_dev, MoeScratch* ms, void* stream, std::string& err);

/// The chunked prompt path: the experts for T tokens at once. `mlp_rows` [T][E] f32, `ids_rows`/`weights_rows`
/// [T][k] on the device (the router's outputs copied per token), `out_rows` [T][E] f32. The routes are grouped
/// on the host (slot/src/bounds, a readback per visit), the gate/up and down products run as one grouped-MMQ
/// launch each (mmq::Product, the same Q8_1 x exact-codes class), SiTU and the down scale ride the chunk's
/// own kernels, and the combine sums each token's k rows in the router's order. Layers whose types the MMQ
/// does not take (NVFP4 down on HIP) fall back to the per-token kernels.
struct MoeChunkScratch;
MoeChunkScratch* moe_chunk_create(int tokens, int k, int E, int n_expert, std::string& err);
void moe_chunk_free(MoeChunkScratch* s);
int moe_chunk_cap(const MoeChunkScratch* m);   // the token capacity it was created with
bool moe_chunk_check_guards(MoeChunkScratch* m, int* which, const char** name, void* stream, std::string& err);
int32_t moe_chunk_route(const MoeChunkScratch* m, int64_t route);
bool forward_moe_chunk(const ResidentExperts& ex, const float* mlp_rows, const int32_t* ids_rows,
                       const float* weights_rows, int T, int k, float* out_rows, MoeChunkScratch* ms,
                       MoeScratch* ms_tok, int E, void* stream, std::string& err,
                       strata::prefill::mmq::Context& mmq_ctx);
/// STRATA_INKLING_TIMING=1: the expert launches' GPU time per token against the token time (after a sync).
void moe_timing_report(double token_ms, int tokens);

}  // namespace strata::inkling2
