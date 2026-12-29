// src/program/generate_batch_slots.hpp - the --serve batch window data model (BSlot / CoReq / PGroup, moved
// from generate.cpp verbatim) and the batch slot copy entry point shared with generate_batch_slots.cpp.
// Included by generate.cpp only.
#pragma once

#include "generate_internal.hpp"        // Clock, ConvCheckpoint, SessionState / ModelGeometry fwd
#include "strata/core/serve_stop_bound.hpp"   // SlotHold (BSlot::hold)
#include "strata/kernels/verify_kernels.hpp"  // kVerifyNarrowT / kVerifyMaxT (the window row arrays)

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {
class Dflash2Drafter;              // strata/core/dflash2.hpp (guarded builds)
}  // namespace strata::core

namespace strata::program::generate_internal {

struct GpuStage;                   // generate_serve_commands.hpp

struct BSlot {
    bool active = false, stop = false;
    int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
    std::array<int32_t, strata::kernels::kVerifyNarrowT> draft{}; ///< the slot's next MTP proposal
    bool draft_ready = false;
    std::array<float, strata::kernels::kVerifyNarrowT> dprob{};   ///< DFlash2 slot drafts: the selector's probability of each draft
    int n_drafts = 1;              ///< STRATA_PIPED_MTP: how many of `draft` its next window checks
    // STRATA_PIPED_LOOKUP: the lookup's proposal at position lk_at (asked once a position: lk_n tokens behind a
    // match of lk_m), and the drafts its window in flight carries (w_n of them; w_lk: the lookup's, else the
    // draft layer's)
    int64_t lk_at = -1;
    int lk_n = 0, lk_m = 0;
    std::array<int32_t, strata::kernels::kVerifyNarrowT> lk_tok{};
    int w_n = 0;
    bool w_lk = false;
    int64_t rounds = 0;            ///< its windows since the admission (the first has no round time)
    Clock::time_point t_round;     ///< its last verdict
    uint64_t caps = 0;             ///< Verifier::graphs_made() then (a round across a capture is not timed)
    int64_t p = 0;                 ///< its position
    int64_t produced = 0, max_new = 0;
    int64_t drafts_off = 0, drafts_acc = 0;   ///< --batch-mtp: the proposals its windows checked / kept since the admission (BDONE's drafts=, #5890)
    strata::core::SlotHold hold;   ///< GEN / BGEN hold=N:ID (the server's thinking budget): the slot ends with BDONE "hold" after N emitted tokens unless ID came first
    Clock::time_point t0;
    // the slot's own conversation cache: the tokens its sessions hold (the prompt, then every token a window
    // fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from it
    // instead of reading its history again (see `slot_source` in the request path).
    std::vector<int32_t> ids;
    int64_t reply0 = 0;            ///< the index in `ids` where its penalty window starts (the last prompt token; 0 with STRATA_PENALTY_PROMPT=1)
    int pen_n = 0;                 ///< its request's penalty window (penalty_last_n) when it has a repeat / frequency / presence penalty, else 0
    bool cached = false;           ///< idle, and its sessions still hold `ids`
    bool cvec = true;              ///< the control vector setting `ids` were read with
    bool img = false;              ///< the conversation has pictures (never reused from the slot)
    // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's
    // header): a client's next turn renders the history again WITHOUT this reply's thinking, so it matches
    // the slot's tokens only up to there - the slot's K/V up to it plus this state continue from it
    std::vector<ConvCheckpoint> checks;
    // a prompt read that gave way to a waiting request (BYIELD): `ids` is the part read so far, and the same
    // request continues from it (the read goes on with the same chunks; `from0`: it had started at token 0)
    bool partial = false, partial_from0 = false;
    // #879: it was running when non-finite logits dropped the cached state; its state may have started from
    // that state (a checkpoint, a parked conversation), so it is not kept as a cache when it ends
    bool tainted = false;
    ConvCheckpoint::PromptPlan partial_plan;   ///< --prefill-pipe: the segment it stopped in, read on in its chunks
    // STRATA_SLOT_READ: the slot reads the next turn of its conversation in its own windows (rd_on, until the
    // reply's first token).  `rd`: the prompt tokens still to feed after `x` (from rd_at); w_rd: how many of them
    // its next window holds behind `x`, and w_rd_x: how many more it takes of the rows the group's other slots
    // leave (STRATA_SLOT_READ_WIDE); fly: the rows of its read that are in flight (STRATA_SLOT_READ_AHEAD: its
    // next window goes on behind them, before their verdict; 0 otherwise); rd_ck: the turn boundary whose
    // checkpoint the read still takes (-1: none); rd_n, rd_w, rd_t0, rd_ms: what it read, in how many windows,
    // since when, and how long it took (BDONE's read=).
    std::vector<int32_t> rd;
    size_t rd_at = 0;
    bool rd_on = false;
    int w_rd = 0, w_rd_x = 0, fly = 0;
    int64_t rd_ck = -1, rd_n = 0, rd_w = 0;
    bool rd_ck_due = false;        ///< its read is at rd_ck: the checkpoint is taken once nothing is in flight
    Clock::time_point rd_t0;
    double rd_ms = 0.0;
};

struct CoReq { int slot = -1; std::vector<int64_t> ids; };

struct PGroup {
    bool inflight = false;
    int stage = 0;                  ///< the stage it runs on or waits for
    int32_t tok[strata::kernels::kVerifyMaxT] = {};
    int64_t pos[strata::kernels::kVerifyMaxT] = {};
    int64_t since = 0;              ///< tick it started waiting (fairness)
    int S = 0;                      ///< slots in its window: up to its last active one (idle ones cost rows)
    int active = 0;                  ///< live slots at launch; S can also include idle padding rows
    Clock::time_point started;       ///< the group window's first stage launch
    // STRATA_PIPED_MTP (pmtp): S counts ROWS - each of the group's slots' token, then that slot's proposals - at
    // hand-off rows [hbase, hbase + S).  forced: prompt rows only (STRATA_SLOT_READ_AHEAD), committed by every
    // stage as it launches them; such a window may carry another group's slot (rows[] says whose rows they are)
    int rows[strata::kernels::kVerifyMaxT] = {};
    int hbase = 0;
    bool forced = false;
};

// the slot copies: into_slot = a request's state goes INTO slot b; else slot b's state comes back to the
// main sessions (`at`: one of the slot's checkpoints - only the K/V up to it is copied).

bool serve_batch_slot_copy(bool into_slot, int b, const std::vector<int32_t>& ids,
                             const ConvCheckpoint* at, std::string& e,
std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss,
                             const std::vector<std::unique_ptr<GpuStage>>& stages,
                             strata::core::SessionState& ss, const strata::core::ModelGeometry& g,
                             strata::core::ConversationCache& conversations, const std::vector<BSlot>& bs,
                             bool batch_df2, bool batch_mtp, strata::core::MtpDrafter& mtp,
                             const std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp,
                             const strata::core::ModelGeometry& draft_geometry
#if defined(STRATA_HAVE_DFLASH2)
                             , strata::core::Dflash2Drafter& df2,
                             const std::vector<std::unique_ptr<strata::core::Dflash2Drafter>>& slot_df2
#endif
                             );

}  // namespace strata::program::generate_internal
