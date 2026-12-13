// include/strata/inkling2/dflash2.hpp - the DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2): a
// separate block-diffusion draft model that shares the target's embedding, token norm and output
// head, consumes the target's visit taps (5/23/41 + the final norm, the same ids as upstream's
// target_visits) and drafts a block of tokens per round through a candidate selector.
//
// Protocol (llama.cpp dflash.cpp / common/speculative.cpp, the committed SPEC.md):
//   prefill/verify: every target forward's taps land in a [T, 4*E] staging buffer (the hook
//     consumer below); draft() first drains it through the drafter's encoder (fc [4E->E] + RMS
//     hidden_norm) and injects K/V per layer (wk/wv + k_norm RMS + NeoX rope) into the drafter's
//     own position-keyed f32 ring (window 2048, the pack's SWA).
//   draft: one decode over the noise block [id_last, MASK x (block-1)] at dp.pos0, non-causal,
//     each row attending the ring window [pos0-2047, pos0+7]; the shared head gives raw logits
//     (after_correction mode skips the target's final softcap), the selector packs per position
//     [top_k ids | top_k^2 pairwise scores] into one E-wide row; the host walks it greedily.
//   verify: the existing walk loop (block argmax match, bonus, st.pos rewind); the ring needs no
//     explicit rollback - every position in [pos0, pos0+7] is rewritten by the next round's
//     inject/noise writes before it is read again.
#pragma once

#include "strata/inkling2/hooks.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::inkling2 {

class Inkling2Model;
struct ForwardState;

struct DFlash2Geometry {
    int n_layers = 5;
    int width = 2304;          // E
    int n_heads = 32;
    int n_kv_heads = 8;
    int head_dim = 128;
    int n_ff = 6912;
    int window = 2048;         // SWA window (the ring's live span)
    int block_size = 8;        // anchor + block_size-1 mask rows
    int top_k = 16;
    int rank = 256;
    int conv_kernel = 2;
    int conv_group = 16;
    float softcap = 30.f;
    bool softcap_after_correction = true;
    float rope_theta = 10000.f;
    float rms_eps = 1e-6f;
    int mask_id = 200056;
    int n_vocab = 200058;      // unpadded (the head view and the selector's range)
    int n_vocab_padded = 201024;
    bool is_causal = false;
    std::vector<int> taps;     // [5, 23, 41, 48]: the visit ids, 48 = the final normed state
    int n_inp() const { return (int)taps.size() * width; }   // the encoder's fused feature width
};

/// The DFlash2 drafter over a loaded target: owns its pack (mapped bf16 blob), its device
/// weights, the K/V ring and the scratch. attach() takes the target model + forward state the
/// taps come from; the walk drives it through the ForwardHooks it hands out and draft().
class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    /// Load the mini-pack (manifest.json + dflash2.bin) and upload the weights.
    bool load(const std::string& dir, std::string& err);
    /// Bind the target (embedding norm, head) and allocate the ring/scratch for `max_ctx`.
    bool attach(const Inkling2Model* target, int max_ctx, std::string& err);

    bool loaded() const { return blob_ != nullptr; }
    bool attached() const { return attached_; }
    const DFlash2Geometry& geo() const { return geo_; }

    /// The forward hooks: `begin` resets the tap collector per forward, `tap` D2D-copies the
    /// visit rows into the staging buffer. Pass &hooks() to forward_token/forward_tokens.
    ForwardHooks& hooks() { return hooks_; }

    /// Drain the pending taps through the encoder into the K/V ring (llama.cpp's process()).
    /// No-op when nothing is pending. Call before draft().
    bool sync(std::string& err);

    /// The verify path's tap ingest (forward_verify_small/commit_verify_small): rows 0..n_rows-1 of
    /// each of the 4 tap slots copy straight into the staging buffer (feats_ row
    /// slot_count_[slot]+i, column slot*E), the positions pos0+i land in pos_host_ at slot 0, and
    /// every slot_count_ advances by n_rows. The next sync() flushes them as usual.
    bool ingest_taps(const float* taps_dev, int n_rows, int pos0, void* stream);

    /// One draft round: the noise block [id_last, MASK x (block-1)] decoded at `pos0`, the
    /// lattice walked greedily; `drafts` receives at most block_size-1 token ids.
    /// Returns the draft count, or -1 with `err` on failure.
    int draft(int id_last, int pos0, int* drafts, std::string& err);
    int32_t cand_host(int row, int k) const { return cand_host_[(size_t) row * geo_.top_k + k]; }

    /// The last round's tightest per-position argmax margin (diagnostics).
    float last_margin = 0.f;

    /// The walk's sampling temperature (0 = the greedy bench gate, bit-identical);
    /// > 0 samples the pick from cand_q_ and feeds the rejection sampler.
    void set_walk_temp(float t, uint64_t seed = 2026);
    void set_survival_thresh(float th) { survival_thresh_ = th; }
    /// The verify rounds' draft count after survival truncation (T = nd + 1 snaps to {3, 5, 8}).
    int last_k_verify() const { return last_k_verify_; }
    /// The deferred profile report (STRATA_DRAFT_EV=2): reads the per-(layer, op) event pairs
    /// once, at the caller's run end - the per-round reads destabilize later rounds on this ROCm.
    void profile_report();
    /// The Part-2.5 rejection sampler over the verify rows (p = the target's softmax over the
    /// v_real real-vocab columns, q = this drafter's per-slot candidate distribution): accepts
    /// each draft with min(1, p/q); on the first rejection the bonus draws from norm(max(0, p-q))
    /// over the 16 candidates; all accepted draws row nd's full softmax. acc/bonus out; the
    /// return is the confirmed count (acc) or -1 when the sampler cannot run.
    int sampled_verify(const float* lall, int ld_vocab, int v_real, int nd,
                       const std::vector<int>& block, int& acc, int& bonus);
    /// The slot's proposal distribution over the 16 candidates (slot 0..6) and the picked draft's q.
    float cand_q_row(int slot, int k) const { return cand_q_[slot][k]; }
    float draft_q(int slot) const { return draft_q_[slot]; }

private:
    struct Row {
        std::string name;
        uint64_t offset = 0, bytes = 0;
        std::vector<int> dims;    // torch shape verbatim, outermost first
        int quant_type = 0;       // 0 = BF16 (gemv_bf16), 12 = Q4_K (native_mmvq)
    };
    bool flush(void* stream);
    bool decode_block(int id_last, int pos0, std::string& err);
    bool decode_block_body(std::string& err);   // the pure stream ops (the captured body)
    static void begin_thunk(void* ctx, int n_tokens, int pos0, void* stream);
    static void tap_thunk(void* ctx, int visit, const float* row_dev, int pos, void* stream);

    DFlash2Geometry geo_;
    void* map_ = nullptr;
#ifdef _WIN32
    void* w32_section_ = nullptr;  // the mapping's section handle (filemap.hpp closes it)
#endif
    const uint8_t* blob_ = nullptr;
    uint64_t blob_bytes_ = 0;
    std::vector<Row> rows_;

    // device weights (bf16 verbatim; norms bf16)
    std::vector<uint16_t*> w_;         // per layer: {q,k,v,o,gate,up,down,attn_conv_proj,ffn_conv_proj} bf16/Q4_K bytes
    std::vector<int> w_type_;          // parallel to w_: 0 = BF16, 12 = Q4_K (ggml's type id)
    int fc_type_ = 0;                  // fc.weight's type (0 = BF16, 12 = Q4_K)
    void* q8_lin_ = nullptr;           // the dispatch helper's activation scratch [8][4E]
    const char* harvest_dir = nullptr; // STRATA_DFLASH_HARVEST: the imatrix calibration capture
    /// The drafter linears' dispatch: BF16 -> gemv_bf16; Q4_K -> quantize+native_mmvq in
    /// ncols <= 8 chunks over the rows. Returns false when the type is not taken.
    bool linear(const void* w, int type, const float* x, float* y, int n_out, int n_in, int rows,
                cudaStream_t s);
    std::vector<uint16_t*> conv_base_; // per layer: {attn, ffn} base_kernel bf16
    std::vector<uint16_t*> norm_;      // per layer: {attn_norm, k_norm, q_norm, ffn_norm} bf16
    uint16_t *fc_ = nullptr, *hidden_norm_ = nullptr, *out_norm_ = nullptr;
    uint16_t *sel_hidden_ = nullptr;   // device: the rank projection (the gate's source)
    // the selector's codebooks stay HOST (mmap pages, 0 B VRAM, -195 MiB device): the CPU walk
    // needs only the 16 dot products along the walked path per slot (7 x 16 x 256 FMAs)
    const uint16_t* sel_prev_host_ = nullptr;   // predecessor codebook [n_vocab][rank] in the blob
    const uint16_t* sel_next_host_ = nullptr;   // successor   codebook [n_vocab][rank] in the blob
    float* freq_ = nullptr;            // [head_dim/2] rope frequencies (host, double precision)
    uint64_t bytes_ = 0;

    // the target's shared pieces
    const Inkling2Model* target_ = nullptr;
    float* tok_norm_dev_ = nullptr;    // the target's token_embd_norm (f32, borrowed)
    const void* head_ = nullptr;       // the target's QuantW::data (borrowed)
    int head_type_ = 0;

    // K/V ring [L][2][cap][n_kv*head_dim] f32, slot = pos % cap
    float* kv_ = nullptr;
    int cap_ = 0;

    // scratch
    float* feats_ = nullptr;     // [feats_cap][n_inp] the tap staging (device): row i is token i's
                                 // four slot features [s0|s1|s2|s3]; the slots arrive grouped by
                                 // visit (all rows of visit 5, then 23, then 41, then the finals)
    int* feat_pos_ = nullptr;    // [feats_cap]
    int feats_cap_ = 0;
    int slot_count_[4] = {0, 0, 0, 0};   // pending rows per slot; they advance in lockstep (each
                                         // visit taps the same T rows), flush assembles min()
    int last_enc_pos_ = -1;              // the highest position the encoder flushed (diagnostics)
    void* feed_stream_ = nullptr;
    std::string err_;            // flush()'s error slot (the thunk has nowhere to put one)
    std::vector<int> pos_host_;  // [feats_cap] the pending rows' positions
    float* enc_g_ = nullptr;     // [feats_cap][E] the encoder output
    float* enc_kv_ = nullptr;    // [feats_cap][n_kv*head_dim] (k, then v, sequentially)
    float* x_ = nullptr;         // the block's rows: [B][E]
    float* n1_ = nullptr;        // [B][E]
    float* dyn_ = nullptr;       // [B][2][projected] (attn, ffn coefficients)
    float* q_ = nullptr;         // [B][n_heads*head_dim]
    float* bk_ = nullptr;        // [B][n_kv*head_dim] block k
    float* bv_ = nullptr;        // [B][n_kv*head_dim] block v
    float* attn_ = nullptr;      // [B][n_heads*head_dim]
    float* ffn_h_ = nullptr;     // [B][n_ff]
    float* up_ = nullptr;        // [B][n_ff]
    float* proj_ = nullptr;      // [B][E] shared projection row
    float* logits_ = nullptr;    // [B][n_vocab_padded]
    int* cand_ = nullptr;        // [B][top_k] candidate ids
    float* unary_ = nullptr;     // [B][top_k]
    float* gate_ = nullptr;      // [B][rank]
    float* topk_part_ = nullptr; // [B][98][16] the 2-stage top-16's stage-1 partials (vals+ids)
    int32_t* topk_part_id_ = nullptr;
    float* gate_pin_ = nullptr;  // pinned [B][rank]: the gate rows for the CPU walk
    float* unary_pin_ = nullptr; // pinned [B][top_k]
    float walk_temp_ = 0.f;      // 0 = the greedy walk (the bench gate); > 0 samples the pick
    uint64_t rng_state_ = 0;     // the sampler's xorshift64 state (set_walk_temp seeds it)
    int last_k_verify_ = 7;      // the survival-truncated draft count the last draft() returned
    float survival_thresh_ = -1.f; // -1 = the STRATA_INKLING_SURVIVAL_THRESH env (default 0)
    int draftev_mode_ = 0;             // STRATA_DRAFT_EV / _NOREAD (0 off, 1 records, 2 records+reads)
    cudaEvent_t dev_ev[5][2][7] = {};  // the per-(layer, op) profile pairs (created once at attach)
    float u01();                 // [0, 1) from rng_state_
    float cand_q_[8][16] = {};   // the walk's normalized per-slot distributions (sampled verify)
    float draft_q_[8] = {};      // cand_q_[j][picked] (the rejection-sampling ratio)
    float* embd_rows_ = nullptr; // [B][E] the noise block's target embeddings
    float* scores_ = nullptr;    // [B][H][cap]
    float* ml_ = nullptr;        // [2][B][H]
    int* pos_blk_ = nullptr;     // [B]
    uint8_t* q8_scratch_ = nullptr;
    float* embd_pin_ = nullptr;  // pinned [B][E]
    int* pos_pin_ = nullptr;     // pinned [feats_cap + B]
    std::vector<int32_t> cand_host_;   // the topk ids on the host (the CPU walk + the unary probe)
    int32_t* cand_pin_ = nullptr;      // pinned [B][top_k]: the cand D2H lands here (a captured
                                       // graph must not touch pageable memory)
    bool mask_embd_ready_ = false;     // embd_pin_ slots 1..B-1 pre-filled with the mask embedding
    void* draft_graph_ = nullptr;      // the captured M=8 draft pass (cudaGraphExec_t)
    ForwardHooks hooks_;
    bool attached_ = false;
};

}  // namespace strata::inkling2
