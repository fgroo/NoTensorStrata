// include/strata/inkling2/model.hpp - M2e slice 5a: the whole-model weight manager.
//
// Loads every layer's dense attention/post-attention/controller/router weights once (their GGUF
// bytes for the Q8_1 dots, f32 for norms/taps/controllers), the Q4_K head as its blocks, and the
// whole experts.bin resident on the device (Q2_K_XL: 10.3 GiB) for the grouped expert kernels.
// See serve-integration-spec.md for the engine entry that will hold this.
#pragma once

#include "strata/inkling2/pack.hpp"
#include "strata/inkling2/forward.hpp"
#include "strata/inkling2/moe.hpp"
#include "strata/inkling2/session.hpp"

namespace strata::inkling2 {

struct LayerWeights {
    DenseAttnWeights attn;      // q/k/v/rel/gate/sink projections + input norms (+ conv_proj on full layers)
    PostAttnWeights post;       // output projection, residual taps, ffn/embd norms
    CtrlWeights ctrl;           // loop layers only
    RouterWeights router;
    int layer = 0;
    bool full = false;
    bool has_ctrl = false;
};

class Inkling2Model {
public:
    ~Inkling2Model();
    Inkling2Model() = default;
    Inkling2Model(const Inkling2Model&) = delete;
    Inkling2Model& operator=(const Inkling2Model&) = delete;

    bool load(const std::string& pack_dir, void* stream, std::string& err);
    const Pack& pack() const { return pack_; }
    const LayerWeights& layer(int l) const { return layers_[(size_t)l]; }
    /// The head: output.weight in its pack quantization (Q4_K blocks [vocab, E]) - a Q8_1 final
    /// state through native_mmvq, the exact codes (the walk's first form rounded them to bf16).
    const QuantW& head() const { return head_; }
    /// The per-(loop layer, stream) message-mix query row [E] f32 on device.
    /// DECODED FORMULA (basalt checkpoint_inkling2.py values(), the "stack" how):
    ///   msg[l=core+i] rows (q, k, v, mlp) = [q2[2i], kv[2i], kv[2i+1], q2[2i+1]]
    /// with q2 = loop_res_query [24, E], kv = loop_kv_res_query [24, E] - the two
    /// inkling2_loop GGUF globals. CROSS-CHECKED by rdna-bench against the upstream
    /// legacy loader (commit ab90e971e, legacy_query()): identical interleave, and the
    /// columns are PASS-INVARIANT (all 3 loop passes of a core layer share them).
    const float* msg_query(int layer, int stream) const { return msg_q_ + (size_t)(layer - loop0_) * 4 * E_ + (size_t)stream * E_; }
    /// The layer's rel-bias table for the attention kernels: fp16 [16][1024] on the device, in the
    /// kernels' (rel_row, distance) layout (rel_table_fp16 transposes the pack's distance-major one).
    const uint16_t* rel_table(int layer) const { return rel_tables_[(size_t)layer]; }
    /// The output mix's query [E] and the output norm [E], f32 on the device.
    const float* output_res_query() const { return out_q_; }
    const float* output_norm() const { return out_norm_; }
    /// The layer's expert blobs on the device and their types (forward_moe).
    const ResidentExperts& experts(int l) const { return experts_[(size_t)l]; }
    /// Bytes of experts.bin on the device.
    size_t experts_vram_bytes() const { return pack_.experts_bytes(); }

private:
    Pack pack_;
    std::vector<LayerWeights> layers_;
    QuantW head_;
    float* msg_q_ = nullptr;    // [core layers][4][E]
    int loop0_ = 0, E_ = 2304;
    std::vector<uint16_t*> rel_tables_;   // [n_layers] fp16 [16][1024]
    float *out_q_ = nullptr, *out_norm_ = nullptr;
    uint8_t* experts_dev_ = nullptr;             // the experts, rebuilt into padded slots (the slot
                                                 // stride is a whole number of blocks of each of the
                                                 // expert's types: the grouped MMQ strides by them)
    std::vector<size_t> padded_expert_slots_, padded_expert_off_;
    std::vector<ResidentExperts> experts_;       // [n_layers]
};

struct MoeScratch;
struct VerifyScratch;

/// One forward's mutable state, OUTSIDE forward_token so a stdio serve loop and the
/// walk test share it: the KV session, the walk-plan row buffers and the position.
struct ChunkScratch;

struct ForwardState {
    Session sess;
    // row buffers (E floats each, device): X0, ping-pong H0/H1, Pre, BankOut, I12a/b, I18
    float* buf[8] = {};
    static constexpr int X0 = 0, H0 = 1, H1 = 2, PRE = 3, BANK = 4, I12A = 5, I12B = 6, I18 = 7;
    // per-slot post-attention (a) and expert (m) raw rings: [48][3][E]
    float* a_rings = nullptr;
    float* m_rings = nullptr;
    int pos = 0;
    int n_embd = 0;
    bool init_ok = false;
    // the chain's working set: the dense Gemm, the per-token rows, the expert scratch
    DensePlan* plan = nullptr;
    std::vector<cudaGraphExec_t>* graphs = nullptr;   // one captured token per split count (forward_token)
    bool graph_replay_broken = false;             // this ROCm's graph replay faults (IMA, context-fatal)
                                                  // on the 2nd replay of the decode exec: after the first
                                                  // fault the decode recaptures per call (still faster
                                                  // than eager: one exec launch vs ~1280 launches)
    ChainScratch* chain = nullptr;
    ChunkScratch* chunk = nullptr;                // the chunked prompt path (forward.cpp)
    MoeScratch* moe = nullptr;
    VerifyScratch* verify = nullptr;              // the T in [2..8] speculative-verify path (forward.cpp)

    ForwardState() = default;
    ~ForwardState();
    ForwardState(const ForwardState&) = delete;
    ForwardState& operator=(const ForwardState&) = delete;
    /// A fresh conversation on the same allocations: zero the KV pools, the conv/depth rings, the
    /// controller's message bank and the position.  The captured decode graphs stay valid (the
    /// buffers do not move); the chunk scratch keeps its capacity.  A 1.3 GiB rebuild per request
    /// cost ~80 s under memory pressure - this is the cheap form.  Pass the engine's stream: the
    /// zeroing must be ordered with the next prompt's kernels (the serve's degenerate-answer bug).
    void reset(void* stream = nullptr);
    /// The geometry sizes the rows (n_embd), the expert scratch (n_used) and the logits row (n_vocab).
    bool init(const SessionConfig& cfg, const Geometry& g, std::string& err);
};

/// The walk plan of one token's 48 visits (basalt walk.cpp semantics, buffer roles
/// instead of raw indices): each step names its input buffer, output buffer, the
/// finished-blocks list and whether loop-pass messages apply.
struct VisitStep {
    int visit = 0, layer = 0, pass_ = 0, slot = 0;
    int hid_buf = 0, out_buf = 0;
    int blocks[8] = {};         // ForwardState buffer ids, -1 terminated
    int n_blocks = 0;
    bool msgs = false;
    int bank[2] = {0, 0};
};
std::vector<VisitStep> walk_plan(const Geometry& g);

}  // namespace strata::inkling2
