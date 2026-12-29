#pragma once
// engine/src/glimmer15/glimmer_draft_policy.hpp - the drafter's policy knobs of strata-glimmer (rung 1 of the payoff order, 22.12.2026).
//
// The defaults ARE today's behaviour: the verify window is the drafter's whole block every round (block_size rows = the anchor
// + 15 mask rows), no confidence rule, nothing else changes.  The CLI sets them through GlimmerEngine::set_draft_policy().
//
//   --spec N       max_window   : the widest verify window in ROWS (the anchor + N-1 draft rows), 1..block_size.  The drafter still
//                                 proposes its block (the captured graph_draft is fixed at block_size rows); the target verifies only
//                                 the first T <= N rows.  Qwen4's `--spec` counts the same way (generate.cpp: win_cap = o.spec, T <= win_cap).
//   --draft-conf X draft_conf   : X > 0 sizes each round's window with strata::spec::choose_window (spec/window_rule.hpp, the Qwen4
//                                 DFlash2 rule used verbatim: T = 1; while T < cap and the chain product of the drafts' probabilities
//                                 >= X: ++T) on the selector's probability for the token it picked at each row (df_cand_q).
//                                 X = 0 (default): the fixed window.
//
// Header only, no device types: glimmer_engine.hpp includes it, the CLI (glimmer_main.cpp) fills it.

namespace strata::glimmer {

struct DraftPolicy {
    int max_window = 16;       ///< --spec N: the widest verify window in rows; the engine clamps it to [1, df_cfg.block_size]
    double draft_conf = 0.0;   ///< --draft-conf X in [0, 1]: 0 = the fixed window; X > 0 = the Qwen4 window rule on the pick's q
    // --draft-adaptive (23.12.2026, the acceptance policy; PLAN 4u): the drafter's memory is its own 2,048-token window while the
    // target has 13 global layers, so on long-context output its acceptance falls below what a verify round costs (4.76 ->
    // 1.3 accepted drafts a round between 1.4K and 15K of context; the drafter then LOSES to the solo step, 11.5 vs 23.5 tok/s).
    // An EMA (alpha 0.1, a 12-round warm-up) of the accepted drafts per round; below min_acc the engine takes SOLO steps on
    // the draft path (the target forward with its taps, the drafter's ring fed as in any round, so drafting resumes with a
    // true history) and tries one probe draft round every 32 solo steps, resuming only on a strong probe (>= min_acc + 2).
    // The acceptance is bursty (troughs of 0-2, jackpots of 15): a fast EMA pauses inside a trough that a jackpot follows.
    // Position prior: the drafter drafts unconditionally while n_past <= its sliding window (2,048) and starts PAUSED beyond it
    // (the teacher-forced probe showed the drafter's machinery is position-clean; its acceptance falls beyond the window because
    // the output then draws on what the drafter cannot see), resuming on a strong probe round.
    // Default ON since 23.12.2026 (the owner's rule: better = default): hybrid 1.4K 32.9 vs 32.8 tok/s, 15K 22.3 vs 11.8, the
    // verified tokens identical (the drafter never changes them); --draft-no-adaptive restores the always-draft behaviour.
    int adaptive = 1;          ///< --draft-no-adaptive: 0 = always draft (today's old behaviour); 1 (default) = the policy above
    double min_acc = 3.0;      ///< --draft-min-acc X: pause when EMA(accepted) < X drafts a round (default 3.0: a 137+22 ms round vs a 40 ms solo step needs ~4)
};

} // namespace strata::glimmer
