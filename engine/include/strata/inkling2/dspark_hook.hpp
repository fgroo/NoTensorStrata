// include/strata/inkling2/dspark_hook.hpp - M3c-3: the DSpark session hook's host state and the
// CPU reference of the Markov recurrence (the device kernels follow in dspark_kernels.cu).
//
// The hook is what the target's session holds: the tap the target fills (slots 0..2 the inputs of
// its visits 5, 23 and 41, slot 3 the final normed state - kDsTargets = 4 rows of kDsWidth per
// position), the three drafter caches' geometry (the SWA layers ring at the 1024 window, the full
// layer one cell per position), and the host's record of which positions have their context
// committed (Basalt's lo_..hi_ bookkeeping). The GPU work (the context mix, the block forward,
// the screened head) is M3c-4; this header is the CPU-side state every one of those kernels
// drives, so it lands first and tests against Basalt's rules.
#pragma once

#include "strata/core/elastic_vram_pool.hpp"
#include "strata/inkling2/dspark.hpp"
#include "strata/inkling2/hooks.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::inkling2 {

constexpr int kDsDrafts = kDsBlock - 1;   ///< 7: the anchor and seven masks, the block drafts 7 rows

/// One Markov step on the CPU - the exact reference of markov_step_stage (dspark.cu:162):
/// raw[g] = W_sp[g * rank + j] . [state; w1_row] + ctx_h[..] + ctx_f[..] + bias[..], the w_sp row
/// read as BF16 pairs (uint32 k: the high half weights xs[2k], the low half xs[2k + 1]), then
/// gate = sigmoid(raw[0]), state_out = gate * state + (1 - gate) * tanh(raw[1]), latent = tanh(raw[2]).
void dspark_markov_step_host(const float* ctx_h, const float* ctx_f, const float* bias,
                             const uint16_t* w_sp, const uint16_t* w1_row_bf16,
                             const float* state_in, float* state_out, float* latent);

/// The tap slots by visit (Basalt's slot_of_visit): 5 -> 0, 23 -> 1, 41 -> 2; -1 for every other
/// visit (the final-state slot 3 is filled by the target's epilogue, not by a visit).
inline int dspark_slot_of_visit(int visit) {
    if (visit == 5) return 0;
    if (visit == 23) return 1;
    if (visit == 41) return 2;
    return -1;
}

/// One drafter cache's shape (Basalt's Cache): the SWA layers ring at the window, the full layer
/// one cell per position; position p lives in cell p % cap.
struct DsparkCacheShape {
    bool ring = false;
    int64_t cap = 0;                    ///< ring: the 1024 window; full: the context length
    int64_t cell_of(int64_t pos) const { return ring ? pos % cap : pos; }
};

/// The host state of one session's drafter hook.
class DsparkHookState {
public:
    /// `context` the session's positions; `tap_rows` the most rows one forward fills the tap with
    /// (the block writes 8, a single-token decode 1; the tap keeps the maximum).
    bool init(int64_t context, int tap_rows, std::string& err);

    int64_t context() const { return context_; }
    int tap_rows() const { return tap_rows_; }
    int64_t committed_lo() const { return lo_; }
    int64_t committed_hi() const { return hi_; }
    const DsparkCacheShape& cache(int layer) const { return caches_[layer]; }

    /// The tap row buffer: slot k's rows live at tap(slot) + r * kDsWidth, fp32.
    float* tap(int slot) { return tap_.data() + (size_t) slot * tap_rows_ * kDsWidth; }
    const float* tap(int slot) const { return tap_.data() + (size_t) slot * tap_rows_ * kDsWidth; }

    /// The host's record of a commit (outside a captured forward): positions [pos0, pos0 + rows)
    /// now have their context in the caches.
    void note(int64_t pos0, int rows);

    /// True when a block may draft from `pos` (its context rows are committed).
    bool can_draft(int64_t pos) const { return pos >= lo_ && pos < hi_; }

    /// The Markov head's context ring (Basalt's kFrRing = 16 rows of kDsWidth): position p in
    /// row p % cap - the recurrence reads the anchor's previous row, so a short ring suffices.
    static constexpr int64_t kFrRing = 16;
    int64_t fr_cell_of(int64_t pos) const { return pos % kFrRing; }

private:
    int64_t context_ = 0;
    int tap_rows_ = 0;
    int64_t lo_ = 0, hi_ = 0;           // positions with context in the caches
    std::vector<DsparkCacheShape> caches_;  // per layer: {ring, full} from the census pattern
    std::vector<float> tap_;            // kDsTargets * tap_rows * kDsWidth
};

/// The hook's device-side tap: four slots of tap_rows rows on the device, filled by the
/// ForwardHooks callback (D2D on the forward's stream, the row = pos % tap_rows - ring semantics
/// for a block's rows, cycling for single-token decodes). Built through the pool's device-ops
/// seam; the host reads back with the ops' stream sync.
struct DsparkTapCapture {
    float* tap_dev = nullptr;           ///< [kDsTargets][tap_rows][kDsWidth]
    int tap_rows = 0;
    int64_t filled = 0;                 ///< rows the callback has copied (host count, advisory)
    int n_visits_marker = 0;            ///< kFinalStateVisit's value (the walk's visit count)
    strata::core::PoolDeviceOps* ops = nullptr;  ///< the seam the D2D copy rides on

    bool init(int tap_rows_, int n_visits_, strata::core::PoolDeviceOps* ops, std::string& err);
    void free(strata::core::PoolDeviceOps* ops);

    /// The ForwardHooks::tap callback (static, ctx = a DsparkTapCapture*). Enqueues the D2D copy
    /// on the forward's stream; ignores visits without a slot.
    static void hook(void* ctx, int visit, const float* row_dev, int pos, void* stream);

    float* slot(int s) { return tap_dev + (size_t) s * tap_rows * kDsWidth; }
};

} // namespace strata::inkling2
