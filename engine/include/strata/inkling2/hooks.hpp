// include/strata/inkling2/hooks.hpp - slice 5b-1: the forward's tap hooks.
//
// One callback, in walk order, with the device row and the visit index - no timing contract.
// The drafter (dspark.hpp / dspark_hook.hpp) is the consumer: its slot map (dspark_slot_of_visit)
// takes the INPUTS of visits 5, 23 and 41 as slots 0..2 and the final NORMED state (the head's
// mix after output_norm, before the logits product) as slot 3; Basalt marks that one with the
// visit count (48 = n_visits, "no visit"). The hook only hands the row over; which positions are
// committed, when a block drafts (draft_begin/draft_end) and what the host copies is the
// consumer's business (DsparkHookState::note / can_draft).
#pragma once

#include <cstdint>

namespace strata::inkling2 {

/// The visit index the final-state tap carries: the walk has n_visits steps, so this is "no
/// visit" - the same marker as dspark_slot_of_visit's -1 slot.
inline int kFinalStateVisit(int n_visits) { return n_visits; }

struct ForwardHooks {
    /// Called once per forward before the first tap: `n` is the token count and `pos0` the
    /// first token's position (a batch's taps are the positions pos0..pos0+n-1). Optional.
    void (*begin)(void* ctx, int n, int pos0, void* stream) = nullptr;
    /// Called on the host while forward_token enqueues the walk, in visit order:
    ///   - visit 5, 23, 41: `row_dev` is the visit's input row (its hid buffer, [E] f32 on the
    ///     device) right before the visit's projections read it;
    ///   - visit == n_visits: `row_dev` is the head's normed state (the final block mix after
    ///     RMS with output_norm, [E] f32), right before the logits product.
    /// `pos` is the token's position. `stream` is the forward's stream: a consumer that keeps the
    /// row enqueues its own device copy on it (D2D into its tap slot); the walk overwrites the
    /// visit rows as it goes, so the pointer is only valid for the call. The final-state row
    /// lives in the state's scratch until the next forward_token.
    void (*tap)(void* ctx, int visit, const float* row_dev, int pos, void* stream) = nullptr;
    void* ctx = nullptr;

    bool set() const { return tap != nullptr; }
};

}  // namespace strata::inkling2
