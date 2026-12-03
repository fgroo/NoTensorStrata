// include/strata/inkling2/forward.hpp - M2e slice 2: the dense spine of one visit.
//
// Stage A of the forward port (basalt session.cpp run_layer as blueprint): the state mix of the
// first visit (layer 0 passes the hidden state through as it is - basalt: "the last state as it
// is", no embedding norm), the RMS norm(s), and the Q/K/V/rel/gate/sink projections through
// strata's Gemm (weights F32 from the pack, converted to BF16; activations normed then BF16 -
// the engine's own precision path, mirroring what prefill does for every model here).
// Loop-pass controllers (res_query mixes), conv4, clip/tau and the attention itself follow in
// the next slices on top of these outputs.
#pragma once

#include <cuda_runtime.h>

#include "strata/inkling2/hooks.hpp"
#include "strata/inkling2/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::inkling2 {

struct DensePlan;

/// The native kernels take an explicit stream; a null `s` (the walk tests' default) maps to one blocking
/// stream of ours, which the legacy null stream synchronizes with implicitly.
cudaStream_t explicit_stream(void* s);
/// STRATA_INKLING_TIMING=1: the last token's span on its stream (the work back to back, without the
/// host's launch gaps if the host is slower than the GPU).
double forward_stream_ms();
/// True while forward_token captures its graph: no events, no host reads (the expert timing asks).
void forward_set_capturing(bool on);
bool forward_capturing();

class Inkling2Model;
struct ForwardState;
struct ChainScratch;
struct ChunkScratch;
struct VerifyScratch;
void chain_reset(ChainScratch* c, void* stream = nullptr);          /// zero the controller's message bank
void chunk_reset(ChunkScratch* c, int E, void* stream = nullptr, bool skip_banks = false, bool skip_xq8 = false);   /// zero the chunk's state-slot shadows and msg banks
/// Pre-allocate the chunk scratch at the serve chunk size: forward_tokens would otherwise free and
/// re-allocate it mid-serving at the first bigger prompt (that cycle poisoned later requests).
bool chunk_warmup(ForwardState& st, int E, int T, std::string& err);
/// Speculative-verify ring shadow: while armed, forward_tokens snapshots every visit's
/// raw output rows (the a/m ring inputs); restore() rewrites the rings with the CONFIRMED
/// prefix's rows after the rewind - without it the chunk path's last-3-row ring refresh
/// leaves rejected-draft content in slots the confirmed positions map to, and the next
/// round's first rows convolve stale state (the identity/acceptance decay).
void chunk_verify_shadow_arm(ForwardState& st);
void chunk_verify_shadow_restore(ForwardState& st, int pos0, int n_confirmed);

/// The T in [2..8] speculative-verify path (the decode's Q8_1 class, batched): `tokens` [T] run through
/// all 48 visits WITHOUT touching the position, the 48 visits' conv rings or the row buffers - the raw
/// K/V/o-projection/expert rows land in the verify scratch's per-visit shadows, the depth-mix state
/// blocks in the scratch's own [8][T][E] shadows. `logits_out` receives T rows of raw (post-softcap-30)
/// logits [T][n_vocab]. The position is read from device memory when the graph replays (`posp`).
/// Does NOT advance st.pos: the caller confirms a prefix with commit_verify_small.
bool forward_verify_small(const Inkling2Model& m, ForwardState& st, const int* tokens, int T,
                          float* logits_out, void* stream, std::string& err);
/// Free the verify scratch (~ForwardState).
void verify_free(VerifyScratch* c);
/// ONE kernel launch commits the last n_commit = n_accept+1 confirmed rows: the visits' a/m rings and
/// the K/V conv rings take the shadow rows' slots, the row buffers take the last confirmed row, and
/// st.pos advances by n_commit. `taps_dev_out` receives the captured DFlash2 taps [4][8][E]
/// (slots 0..2 = post-residual visits 5/23/41, slot 3 = the final norm; rows 0..n_commit-1 valid).
bool commit_verify_small(ForwardState& st, int n_accept, const float** taps_dev_out, void* stream, std::string& err);

/// One decode token through the model: `state` carries the session and walk buffers
/// (position advances by one), `token` the input id, `logits_out` receives [vocab]
/// softcapped f32 logits. `hooks` (optional) receives the drafter's taps (hooks.hpp).
/// Returns false with `err` set on failure. Sliced so a stdio serve loop and the walk
/// test share it: state outside, function pure.
bool forward_token(const Inkling2Model& m, ForwardState& st, int token, float* logits_out,
                   void* stream, std::string& err, const ForwardHooks* hooks = nullptr);
/// The chunked prompt path (M-P1): `T` tokens visit-major - the attention is the FA2 prefill kernel once a
/// visit, the projections run for the whole chunk, the stages without a batch form keep their per-token
/// kernels inside the stage loop (same numerics). Only the LAST token's logits are computed (a feed's
/// earlier logits are unused). Advances the position by T. `hooks` (optional) receives the drafter's
/// taps (hooks.hpp): per (visit, token) the visit-input rows plus the final-norm state of every token.
bool forward_tokens(const Inkling2Model& m, ForwardState& st, const int* tokens, int T, float* logits_out,
                    void* stream, std::string& err, float* logits_all = nullptr,
                    const ForwardHooks* hooks = nullptr);

struct DensePlan;
/// A dense product's weight as the engine's native path takes it: the pack's GGUF blocks, row-major
/// [n_out][n_in], multiplied by a Q8_1 activation through kernels::native_mmvq (the exact weight
/// codes, as llama.cpp and the PolyStrata engine do); F32/BF16 sources are dequantized exactly to
/// f32 rows and multiplied in fp32 (type 0). The first form rounded every weight to bf16 (2^-9 a
/// weight), which this model's router near ties amplify over 48 visits.
struct QuantW {
    uint8_t* data = nullptr;    // ggml blocks, or f32 rows [n_out][n_in] when type == 0
    int type = 0;               // ggml type id; 0 = f32
    int n_in = 0, n_out = 0;
};
/// Upload a tensor as QuantW (BF16/F16 sources widened to f32 rows).
bool load_quant_w(const Pack& pack, const TensorRef& t, int n_in, int n_out, QuantW* w, void* stream, std::string& err);
void free_quant_w(QuantW* w);
/// y[n_out] = W . x for x f32 [n_in] (one row): `x_q8` a kernels::native_q8_1_bytes(n_in) scratch,
/// used to quantize x when W is a quantized type.
void forward_lin(const QuantW& w, const float* x, float* y, void* x_q8, void* stream);
/// The same for `rows` rows (x [rows][n_in], the Q8_1 blocks back to back).
void forward_lin_rows(const QuantW& w, const float* x, int rows, float* y, void* x_q8, void* stream);
size_t forward_q8_bytes(int n_in, int rows = 1);

/// One layer's dense attention-side weights on the device: the projections as QuantW, the norms f32.
/// Layer 0 carries no res_query; the full layers (5/11/17/23) carry per-input norms instead of
/// attn_norm (pack census; see m2a-verify.md section 8).
struct DenseAttnWeights {
    QuantW proj_q;      // [3072, E]
    QuantW proj_k;      // [1024, E]
    QuantW proj_v;      // [1024, E]
    QuantW proj_rel;    // [384, E]   (24 heads x 16)
    QuantW proj_gate;   // [3072, E]
    QuantW proj_sink;   // [24, E] (BF16 source, f32 rows)
    float* norm_q = nullptr;        // [E] f32 (attn_norm, or q_inp_norm on full layers)
    float* norm_k = nullptr;
    float* norm_v = nullptr;
    // full layers only: the per-token conv taps' projections (BF16 sources, f32 rows), applied to
    // the same normed K/V inputs as proj_k/proj_v (reference: build_lora_mm(conv_proj, inputs[j])):
    // row kv_head*4 + lag.
    QuantW proj_k_conv;   // [32, E]
    QuantW proj_v_conv;   // [32, E]
    float* taps_k = nullptr;         // [1024][4] f32: attn_k_conv, the static per-channel conv taps (oldest first)
    float* taps_v = nullptr;         // [1024][4]
    float* q_clip = nullptr;         // [24][128] f32
    float* rel_clip = nullptr;       // [24][16] f32
    float* res_query = nullptr;     // [n_res_q][E] f32: attn_res_query, the depth mix's queries -
    int n_res_q = 0;                //   one row on SWA layers, three (q, k, v) on full layers, none on layer 0
    float rms_eps = 1e-6f;
    int n_embd = 2304;
};

/// Upload one layer's dense attention weights (layer type detected from the pack).
bool load_dense_attn(const Pack& pack, int layer, DenseAttnWeights* w, void* stream, std::string& err);
void free_dense_attn(DenseAttnWeights* w);

/// Post-attention weights of one layer (M2e 2c): the output projection, the residual
/// convolution's taps, the MLP norm - plus the embedding norm of the model entry.
struct PostAttnWeights {
    QuantW proj_out;                // [2304, 3072] (attn_output.weight, its pack quantization)
    float* taps_post = nullptr;     // [2304][4] f32 (attn_post_conv.weight)
    float* ffn_norm = nullptr;      // [2304] f32
    float* embd_norm = nullptr;
    float* ffn_res_query = nullptr; // [2304] f32: the MLP input's depth-mix query
    float* taps_ffn_post = nullptr; // [2304][4] f32 (ffn_post_conv.weight): the expert output's residual conv     // [2304] f32 (token_embd_norm.weight, model entry)
    float rms_eps = 1e-6f;
    int n_embd = 2304;
};

bool load_post_attn(const Pack& pack, int layer, PostAttnWeights* w, void* stream, std::string& err);
void free_post_attn(PostAttnWeights* w);

/// Router weights of a layer (M2e 2c increment 3): ffn_gate_inp [128, E] and the selection
/// bias exp_probs_b [128]. Selection by sigmoid(logit)+bias, the top-k weights are the
/// unbiased sigmoid scores normalised over the chosen, scaled by expert_scale.
struct RouterWeights {
    float* w = nullptr;         // f32 [n_expert, E] as the pack stores it: the top-8 of 128 has near
                                // ties, and the reference's F32 x F32 router decides them
    float* bias = nullptr;      // f32 [n_expert]
    int n_expert = 128;
    int n_used = 8;
    float expert_scale = 8.0f;
    int n_embd = 2304;
};

bool load_router(const Pack& pack, int layer, RouterWeights* r, void* stream, std::string& err);
void free_router(RouterWeights* r);

/// Router for one row: logits = W . x in fp32, sigmoid, top-k by (logit+bias),
/// weights = sigmoid(logit) normalised over the chosen * expert_scale. ids [k], weights [k].
bool forward_router(const RouterWeights& r, const float* x_dev, int32_t* ids, float* weights,
                    float* logits_scratch, DensePlan* plan, void* stream, std::string& err);

/// Loop-controller weights of one loop layer (M2e 2c increment 2), per stream q/k/v/ffn:
/// down [rank, 2E] (dest half then msg half), gain [E, rank] and forget [E, rank] stacked into
/// gf [2E, rank]; the blend norms are the layer's own attention/ffn norms.
struct CtrlWeights {
    static constexpr int STREAMS = 4;
    float* down[STREAMS] = {};      // f32 [rank, 2E] (the pack's F32, exact)
    float* gain[STREAMS] = {};      // f32 [E, rank]
    float* forget[STREAMS] = {};    // f32 [E, rank]
    int rank = 64;
    int n_embd = 2304;
};

bool load_ctrl(const Pack& pack, int layer, CtrlWeights* w, void* stream, std::string& err);
void free_ctrl(CtrlWeights* w);

/// One stream's controller for a single row (basalt ctrl_down/up/blend): the rank projection of
/// [rms(dest) | rms(msg)] through down, the gain/forget gates through gf (tanh), the blend
/// y = (1-tanh(f))*dest + tanh(g)*msg and its RMS norm with `norm` [E]. Scratch rank+2E floats.
/// The attention input's three streams (q, k, v) of a visit with messages, in one call, on every layer
/// (sliding-window ones included): stream j takes dest row j (E apart on full-attention layers, else the
/// same row), msg row j, norms[j], and writes out row j.
bool forward_controller3(const CtrlWeights& w, const float* dest, const float* msg, const float* const norms[3],
                         float* out, bool full, float* scratch, void* stream, std::string& err, int ostride = 0);
/// Bytes of controller scratch (the batched streams' pair, rank and gain/forget rows).
size_t ctrl_scratch_bytes(int E);
bool forward_controller(const CtrlWeights& w, int stream, const float* dest, const float* msg,
                        const float* norm, float* out, float* scratch, DensePlan* plan,
                        void* stream_, std::string& err);

/// One visit's post-attention for a single decode row: `attn_out` is the gated fp16 attention
/// output [24][128]; the output projection runs through the Gemm, then the residual convolution
/// over the raw-output ring (`a_ring` [3][2304], slot pos%3), the boundary residual
/// (res = boundary ? conv : conv + hid), and the MLP input = RMS(mix(blocks+res), ffn_norm)
/// with the mix softmax degenerating to the single state at n_blocks = 0. Outputs: resid [E],
/// mlp_input [E] f32 and the updated ring.
bool forward_post_attn(const PostAttnWeights& w, const uint16_t* attn_out_fp16,
                        const float* hid, int boundary, int pos, const int* posp,
                        float* resid, float* mlp_input, float* a_ring_dev,
                        void* q8_scratch /* forward_q8_bytes(3072) */, void* attn_f32_scratch /* [3072] f32 */,
                        void* stream, std::string& err);
/// The visit's tail after the experts: out = ffn_inp + (moe + conv(moe over the visit's m ring,
/// ffn_post_conv taps)) * rsqrt(5), the ring slot pos % 3 holding the raw expert output.
/// `posp`: the kernels take the position from device memory (a captured graph) instead of `pos`.
void forward_ffn_post(const PostAttnWeights& w, const float* moe, const float* ffn_inp, int pos, const int* posp,
                      float* m_ring_dev, float* out, void* stream);
/// The chunked path: T rows at once; the conv reads the chunk's own expert rows (the ring only serves
/// the first rows), the ring refresh is the caller's (from the last three rows).
void forward_ffn_post_rows(const float* moe_rows, const float* taps, const float* resid_rows,
                           const float* pre_ring, float* out_rows, float* m_ring_dev, int pos0, int T,
                           int E, void* stream);

/// The model entry: x0 = rms_norm(embedding_row, token_embd_norm, eps) [E] f32 (basalt forward()).
bool forward_embed_norm(const PostAttnWeights& w, const float* emb_row, float* x0_dev, void* stream);

/// One layer's relative-position bias table as the attention kernels read it: fp16 [16][1024],
/// index rel_row * 1024 + distance. The pack keeps the GGUF tensor with n_relative = 16 as the
/// fastest dimension (distance-major: value(rel_row, distance) at distance * 16 + rel_row - the
/// [16, 1024] . [16] product llama.cpp takes per distance), so this transposes on the way in.
/// Empty on a shape mismatch.
std::vector<uint16_t> rel_table_fp16(const Pack& pack, int layer);

/// The first visit's input path for `rows` hidden states (rows=1 decode): RMS-norm row j with
/// norm_{q,k,v} (the same tensor three times on loop layers) and project each into
/// y_q [rows,3072], y_k [rows,1024], y_v [rows,1024] f32 (plus rel/gate/sink rows).
/// `y_dyn_k`/`y_dyn_v` (optional, [rows][32] f32): the full layers' dynamic conv taps, the
/// projection of the normed K/V inputs through proj_{k,v}_conv (row kv_head*4 + lag); left alone
/// when null or when the layer has no such projection (SWA layers).
bool forward_dense_visit0(const DenseAttnWeights& w, const float* hid /*[rows,E]*/, int rows,
                          float* y_q, float* y_k, float* y_v, float* y_rel, float* y_gate, float* y_sink,
                          void* stream, std::string& err,
                          float* y_dyn_k = nullptr, float* y_dyn_v = nullptr,
                          std::vector<float>* normed_out = nullptr /* [3][rows][E]: the GPU's normed rows, for golds */);
/// RMS-norm `rows` device rows [E] f32 with `norm` [E]: out_f32 rows (may be null) and out_bf16 rows
/// (may be null), eps the model's.
void forward_norm_rows(const float* x_dev, int rows, const float* norm, float* out_f32, uint16_t* out_bf16,
                       int E, float eps, void* stream);
/// The projections of already-normed input rows xq/xk/xv [rows][E] f32 (what forward_dense_visit0
/// does after its norms; the layer chain feeds controlled rows this way): Q8_1 activations through
/// native_mmvq for the quantized projections, fp32 for the f32 ones.
bool forward_dense_project(const DenseAttnWeights& w, const float* xq, const float* xk, const float* xv,
                           int rows, float* y_q, float* y_k, float* y_v, float* y_rel, float* y_gate, float* y_sink,
                           void* q8_scratch /* forward_q8_bytes(E, rows) x 3 */, void* stream, std::string& err,
                           float* y_dyn_k = nullptr, float* y_dyn_v = nullptr);
/// The depth mix (the reference's mix()): states = [blocks..., cur] as `n_states` device rows [E]
/// f32, each RMS-normalized without a weight; per query row q_j [E] f32 (n_q of them, [n_q][E])
/// the scores (q_j . s_i_norm) / sqrt(E) go through a softmax and out_j = sum_i p_ij * s_i_norm.
/// out [n_q][E] f32, scratch [n_states][E] f32 (device, caller-owned). n_states <= 8.
/// Bytes of forward_mix's scratch: the scores [4][8] and the states' inverse norms [8].
size_t mix_scratch_bytes(int E);
bool forward_mix(const float* const* states, int n_states, const float* queries, int n_q, float* out,
                 float* scratch, int E, float eps, void* stream);
DensePlan* dense_plan_create(void* stream, std::string& err);
/// The per-token rows the visit chain works in (forward.cpp); allocated once per ForwardState.
struct ChainScratch;
bool chain_alloc(ChainScratch*& c, int E, int vocab, std::string& err);
void chain_free(ChainScratch* c);
/// Y[T, N] = X[T, K] . W[N, K]^T over the plan's Gemm (exposed for tests/glue).
void dense_gemm_bf16(DensePlan* plan, const uint16_t* x, const uint16_t* w, float* y,
                     int64_t T, int64_t N, int64_t K);
void dense_plan_free(DensePlan* plan);

}  // namespace strata::inkling2
