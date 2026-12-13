// include/strata/inkling2/dspark.hpp - M3b: the DSpark drafter's weights on the host, loaded from
// the mini-pack tools/convert/inkling2_dspark_extract.py wrote, plus the load-time finish() math.
//
// The checkpoint (arch dflash, 318M) holds 54 tensors: 9 globals and 3 dense Q8_0 layers. The
// target's own head and embedding are NOT in the pack - finish() takes the head at runtime, exactly
// as Basalt's DsparkWeights::finish does. Block products stay Q8_0 (the task-20 rule: finish() stays
// Q8_0, no NVFP4 planes); the GPU upload and the draft kernels are M3c.
//
// finish() on the host (Basalt semantics, dspark.cpp:232 + kernels dspark.cu:525..585):
//   alpha      softmax over the 4 targets of every dspark_fuse row, computed in double, in place
//   w_sp/w_h/w_f  the joint_proj column split: cols [0..511] -> w_sp ([state;w1_prev] input),
//                 [512..2815] -> w_h (the hidden state), [2816..5119] -> w_f (the context row)
//   fold       head_deq (width) x hidden_out.weight (width x rank), Q8_0-quantized per 32-block row
//   fold_b     head_deq . hidden_out.bias (width), fp32
// The 2-bit screening copies (head_sc/fold_sc/fold_bp) are kernel-side and move to M3c with
// dspark_head_pick.
#pragma once

#include "strata/core/elastic_vram_pool.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::inkling2 {

constexpr int kDsLayers = 3;        // dflash.block_count
constexpr int kDsBlock = 8;         // dflash.block_size: one anchor + 7 mask rows
constexpr int kDsRank = 256;        // dflash.dspark.markov_rank
constexpr int kDsWidth = 2304;      // dflash.embedding_length
constexpr int kDsRnn = 3 * kDsRank; // the recurrence's raw output rows (gate/state/latent)
constexpr int kDsMixes = 4;         // fuse rows: 3 draft layers + the Markov head's
constexpr int kDsTargets = 4;       // fuse columns: the tap slots
constexpr int kDsVocab = 201024;    // dflash.vocab_size (padded; unpadded 200058)
constexpr float kDsSoftcap = 30.f;

/// One drafter tensor as it lies in the pack's blob (raw GGUF bytes, Q8_0/BF16/F32).
struct DsparkTensor {
    std::string name;
    std::string type;                 // "Q8_0" | "BF16" | "F32"
    std::vector<uint64_t> dims;       // GGUF order, innermost first
    uint64_t offset = 0;              // relative to the blob start
    uint64_t bytes = 0;
};

/// One 2-bit screening copy of a Q8_0 matrix (rows x n_in), Basalt's head_proxy layout: per
/// (tile, w4, lane) unit 16 bytes of packed levels (2 groups x 2 words) then 4 bytes of the two
/// groups' fp16 scales, tiles = ceil(rows_cap / 32). Copy row r holds source row token_of(r) =
/// (r & 31) * tiles + (r >> 5); rows past the source are zeros and score as masked.
struct DsparkScreen {
    std::vector<uint8_t> bytes;    ///< tiles * (n_in / 64) * 32 * 20
    int64_t rows = 0;             ///< source rows
    int64_t tiles = 0;
    int n_in = 0;
    bool empty() const { return bytes.empty(); }
};

class DsparkWeights {
public:
    ~DsparkWeights();
    DsparkWeights() = default;
    DsparkWeights(const DsparkWeights&) = delete;
    DsparkWeights& operator=(const DsparkWeights&) = delete;

    /// Load the mini-pack directory (manifest.json + dspark.bin); `err` holds the reason on failure.
    bool load(const std::string& dir, std::string& err);

    /// The load-time folds over the target's Q8_0 head (`n_rows` of it; the full vocab in production,
    /// fewer in tests). `head_q8` is n_rows x kDsWidth in Q8_0 blocks (34 B per 32 values). Idempotent.
    /// Also builds the 2-bit screening copies of the head and the folds (head_sc over n_in = width,
    /// fold_sc over n_in = rank) and fold_b in screening row order.
    bool finish(const uint8_t* head_q8, int64_t n_rows, std::string& err);

    bool loaded() const { return blob_ != nullptr; }
    bool finished() const { return finished_; }
    int64_t n_vocab() const { return n_vocab_; }

    /// Raw pack tensor views (host memory, read-only).
    const DsparkTensor* find(const std::string& name) const;
    const uint8_t* data(const DsparkTensor& t) const { return blob_ + t.offset; }
    const std::vector<DsparkTensor>& tensors() const { return tensors_; }

    // finish() products (host memory, owned):
    float alpha[kDsMixes * kDsTargets] = {};      ///< softmax(fuse row) per mix
    std::vector<uint16_t> w_sp, w_h, w_f;          ///< BF16, the joint_proj column split
    std::vector<uint8_t> fold;                     ///< Q8_0 [n_rows][kDsRank] (272 B per row)
    std::vector<float> fold_b;                     ///< [n_rows]
    int64_t fold_rows = 0;                         ///< the n_rows finish() ran over
    DsparkScreen head_sc, fold_sc;                 ///< the 2-bit screening copies
    std::vector<float> fold_bp;                    ///< fold_b in screening row order (padded to tiles*32)

/// Screen row r's source row (Basalt's token_of permutation).
static int64_t screen_token_of(int64_t row, int64_t tiles) { return (row & 31) * tiles + (row >> 5); }

private:
    void* map_ = nullptr;                          ///< mmap'd dspark.bin (released in ~)
#ifdef _WIN32
    void* w32_section_ = nullptr;                  // the mapping's section handle (filemap.hpp closes it)
#endif
    const uint8_t* blob_ = nullptr;
    uint64_t blob_bytes_ = 0;
    std::vector<DsparkTensor> tensors_;
    int64_t n_vocab_ = kDsVocab;
    bool finished_ = false;
    bool new_head_ = false;                        ///< the markov-context head (the master's plain chain)
    int64_t swa_window_ = 1024;
};

/// Builds one 2-bit screening copy of a Q8_0 matrix standalone (the same builder finish() uses).
DsparkScreen dspark_build_screen(const uint8_t* q8, int64_t rows, int n_in);

/// The markov-context head's chain, the master's plain semantics: slot 0 passes the base logits
/// through unbiased; per draft position i >= 1, bias_i = w2 . w1[prev_i], col_i = base_i + bias_i,
/// and prev_{i+1} = argmax(col_i) per block. w1/w2 are [rank, n_vocab] row-major (rank contiguous).
/// cols_out is [n_blocks*block_drafts][n_vocab]; prev_out (optional) records the picked tokens.
bool dspark_markov_chain_host(const float* w1, const float* w2, int64_t rank, int64_t n_vocab,
                              int64_t anchor, int n_blocks, int block_drafts, const float* base,
                              float* cols_out, int64_t* prev_out);

/// The drafter's weights on the device, uploaded from a finished DsparkWeights through the pool's
/// device-ops seam (one device allocation per tensor; markov_w1 stays in mapped host memory like
/// Basalt's - a step reads one row). Freed through the same ops.
struct DsparkDeviceLayer {
    uint8_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    uint8_t *k_ctx = nullptr, *v_ctx = nullptr;      ///< Q8_0 context projections
    float *attn_norm = nullptr, *post_norm = nullptr, *dflare_norm = nullptr;
    float *q_norm = nullptr, *k_norm = nullptr, *k_ctx_norm = nullptr;
};

struct DsparkDeviceWeights {
    std::vector<DsparkDeviceLayer> layer;
    float *norm = nullptr, *mask = nullptr, *markov_norm = nullptr, *rnn_b = nullptr;
    float *out_b = nullptr, *alpha = nullptr;
    float *fold_b = nullptr, *fold_bp = nullptr;     ///< fold_b in token order, fold_bp screen order
    uint16_t *w_sp = nullptr, *w_h = nullptr, *w_f = nullptr, *out_w = nullptr;
    uint8_t *fold = nullptr;                         ///< Q8_0 [n_rows][rank]
    uint8_t *head_sc = nullptr, *fold_sc = nullptr;  ///< the 2-bit screens
    int64_t fold_rows = 0;
    uint64_t bytes = 0;                              ///< device bytes uploaded

    /// Uploads every tensor of a finished host set (synchronous through the ops' stream arg of
    /// nullptr; call device_synchronize afterwards for a real device). False + `err` on failure.
    bool upload(const DsparkWeights& w, strata::core::PoolDeviceOps* ops, std::string& err);
    void free(strata::core::PoolDeviceOps* ops);
    bool up() const { return !layer.empty(); }
};

} // namespace strata::inkling2
