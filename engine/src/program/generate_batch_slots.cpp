// src/program/generate_batch_slots.cpp - the --serve batch slot machinery peeled from generate.cpp: the
// session/K/V copies between the main sessions and the batch slots (direct device-to-device or through the
// checkpoint/KV image), the DFlash2 / MTP drafter state copies that ride along, and the STRATA_SLOT_COPY_*
// switches.  The bodies are the engine_main lambdas verbatim; generate.cpp keeps forwarding lambdas and
// the data model (BSlot / CoReq / PGroup) lives in the pair header.
#include "generate_batch_slots.hpp"

#include "generate_serve_commands.hpp"    // GpuStage (the per-stage sessions and devices)

#include "strata/core/conversation_snapshot.hpp"    // checkpoint / K/V save, restore, copy
#include "strata/core/conversation_memory.hpp"     // ConversationKv
#include "strata/core/dflash2.hpp"                 // Dflash2Drafter (guarded builds)
#include "strata/core/mtp.hpp"                     // MtpDrafter
#include "strata/core/on_device.hpp"               // OnDevice guards
#include <cuda_runtime.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::program::generate_internal {

#if defined(STRATA_GPU_METAL)
namespace strata::metal_engine {
bool window_slot_copy_main(bool into_slot, int b, int64_t upto, bool at_ck, std::string& e);   // metal/src/engine/window.cpp
}  // namespace strata::metal_engine
#endif

namespace {

// its copies on each device's private copy stream and synchronizes every device once at the end, instead of waiting
// for each of its ~116 copies.  A streamed K/V state's residency refresh waits for its copies through an event.  The
// same copies in the same order on one stream, so the slot holds the same bytes
bool slot_copy_batchsync_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SLOT_COPY_BATCHSYNC");
        return v && v[0] != '0';
    }();
    return on;
}

// the session a request just left behind (its prompt) -> slot b's sessions, on every stage
// the main sessions and the slot sessions of a stage live on the same device and are carved alike, so
// a slot copy can go device to device (the same bytes into the same places as the checkpoint/K-V image
// round trip through host memory, which costs ~40-90 ms per admission on a 4-card split); each device is
// synchronized once before and once after.  Opt-in: STRATA_SLOT_COPY_DIRECT=1 (default: the host path).
static const bool slot_copy_direct = [] {
    const char* v = std::getenv("STRATA_SLOT_COPY_DIRECT");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}();
bool batch_direct_slot_copy(bool into_slot, int b, const std::vector<int32_t>& ids, std::string& e,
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
                             ) {
    const int64_t upto = (int64_t) ids.size();
    auto sync_all = [&]() {
        bool ok = true;
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            ok = cudaDeviceSynchronize() == cudaSuccess && ok;
        }
        return ok;
    };
    // a copy that fails part-way leaves earlier residency refreshes queued on the legacy stream: drain them
    // before the caller reuses the sessions (its zeroing runs on non-blocking streams, not ordered against these)
    auto failed = [&]() { (void) sync_all(); return false; };
    if (!sync_all()) { e = "batch slot copy: device sync failed"; return false; }
    // STRATA_SLOT_COPY_BATCHSYNC: every copy is only queued, and the sync_all below is the one wait per device
    const bool queued = slot_copy_batchsync_env();
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        strata::core::SessionState& main_ss = k == 0 ? ss : stages[k - 1]->ss;
        strata::core::SessionState& slot_ss = *bslot_ss[k][(size_t) b];
        strata::core::SessionState& from = into_slot ? main_ss : slot_ss;
        strata::core::SessionState& to = into_slot ? slot_ss : main_ss;
        const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (!strata::core::conversation_checkpoint_copy(from, to, ids, g, e, queued)) return failed();
        for (int64_t j = 0; j < from.qsa_alloc; ++j)
            if (!strata::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                    to.qsa_states[to.qsa_ord0 + j], g, upto, true, e, queued))
                return failed();
    }
    if (!sync_all()) { e = "batch slot copy: device sync failed"; return false; }
    return true;
}

}  // namespace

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
                             ) {
    // the copies' helper, as the moved lambdas call it (the bodies are verbatim)
    auto direct_slot_copy = [&](bool d_into, int d_b, const std::vector<int32_t>& d_ids, std::string& d_e) -> bool {
        return batch_direct_slot_copy(d_into, d_b, d_ids, d_e, bslot_ss, stages, ss, g, conversations, bs,
                                      batch_df2, batch_mtp, mtp, slot_mtp, draft_geometry, df2, slot_df2);
    };
    if (into_slot) {
    const int64_t upto = (int64_t) ids.size();
#if defined(STRATA_GPU_METAL)
    // the running state and the K/V of the Metal window, not the session's device buffers
    return strata::metal_engine::window_slot_copy_main(true, b, upto, false, e);
#endif
    if (slot_copy_direct) {
        if (!direct_slot_copy(true, b, ids, e)) return false;
    } else
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        strata::core::SessionState& from = k == 0 ? ss : stages[k - 1]->ss;
        strata::core::SessionState& to = *bslot_ss[k][(size_t) b];
        const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
        strata::core::ConversationCheckpoint ck;
        ck.ids = ids;
        if (!strata::core::conversation_checkpoint_save(ck, from, g, e) ||
            !strata::core::conversation_checkpoint_restore(ck, to, g, e))
            return false;
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            strata::core::ConversationKv img;
            if (!strata::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                return false;
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
            if (!strata::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
    }
    if (batch_df2) {
        // The solo drafter's ring holds the prompt (its taps came with the prompt read): the slot's drafter starts from an exact copy of it.
#if defined(STRATA_HAVE_DFLASH2)
        if (!slot_df2[(size_t) b]->copy_state_from(df2, e)) return false;
#endif
    } else
    if (batch_mtp) {
        // Admission first builds the solo draft KV; copy it into the slot before drafting.  Both drafters' K/V
        // are on the drafter's device (the last stage's GPU with a layer split): the copy's ring refill is a
        // kernel launch there.
        const strata::core::OnDevice on_mtp(mtp.device());
        strata::core::ConversationKv image;
        if (!mtp.idle(e) || !slot_mtp[(size_t) b]->idle(e) ||
            !strata::core::conversation_kv_save(image, mtp.kv_state(), draft_geometry, upto, false, e) ||
            !strata::core::conversation_kv_restore(image, slot_mtp[(size_t) b]->kv_state(),
                                                   draft_geometry, upto, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return false;
        slot_mtp[(size_t) b]->set_prompt_len(upto);
    }
    return true;
    } else {
// slot b's sessions -> the main ones (the reverse of copy_to_slot): a request that continues the
// conversation an idle slot holds reads on from there.  Every stage, the same calls.
// `at`: one of the slot's checkpoints - only the K/V up to it is copied and its state restored instead
    // the main session's K/V is replaced by the slot's: K/V retained from a restore described the old one
    conversations.take_reuse();
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    if (at != nullptr && at->stage_parts.size() != stages.size()) { e = "a checkpoint without its stage parts"; return false; }
#if defined(STRATA_GPU_METAL)
    if (!strata::metal_engine::window_slot_copy_main(false, b, upto, at != nullptr, e)) return false;
    return at == nullptr || strata::core::conversation_checkpoint_restore(*at, ss, g, e);   // (the checkpoint's running state)
#endif
    // (the turn checkpoint's hand-back - a client's next turn, rendered without the reply's thinking - moved the
    // K/V through a host image, which also empties a streamed state's residency: the turn then read every
    // block it attends to from RAM again.  The K/V up to the checkpoint is the same bytes straight from the
    // slot's pools, residency included; only the running state comes from the checkpoint.
    // Opt-in (#5864, off until the two-card measurement): STRATA_SLOT_CKPT_KV_DIRECT=1, with
    // STRATA_SLOT_COPY_DIRECT=1; unset, the image, as before.)
    static const bool ckpt_kv_direct = [] {
        const char* v = std::getenv("STRATA_SLOT_CKPT_KV_DIRECT");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (slot_copy_direct && at == nullptr) {
        if (!direct_slot_copy(false, b, bs[(size_t) b].ids, e)) return false;
    } else if (slot_copy_direct && ckpt_kv_direct) {
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            strata::core::SessionState& from = *bslot_ss[k][(size_t) b];
            strata::core::SessionState& to = k == 0 ? ss : stages[k - 1]->ss;
            const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
            if (!strata::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, g, e))
                return false;
            for (int64_t j = 0; j < from.qsa_alloc; ++j)
                if (!strata::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                        to.qsa_states[to.qsa_ord0 + j], g, upto, true, e, false))
                    return false;
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
        }
    } else
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        strata::core::SessionState& from = *bslot_ss[k][(size_t) b];
        strata::core::SessionState& to = k == 0 ? ss : stages[k - 1]->ss;
        const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
        if (at != nullptr) {
            if (!strata::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, g, e))
                return false;
        } else {
            strata::core::ConversationCheckpoint ck;
            ck.ids = bs[(size_t) b].ids;
            if (!strata::core::conversation_checkpoint_save(ck, from, g, e) ||
                !strata::core::conversation_checkpoint_restore(ck, to, g, e))
                return false;
        }
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            strata::core::ConversationKv img;
            if (!strata::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                return false;
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
            if (!strata::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
    }
    if (batch_df2) {
#if defined(STRATA_HAVE_DFLASH2)
        if (!df2.copy_state_from(*slot_df2[(size_t) b], e)) return false;   // a returning solo request goes on from the slot's ring
#endif
    } else
    if (batch_mtp) {
        // A returning solo request resumes from its slot's draft KV (on the drafter's device, as above).
        const strata::core::OnDevice on_mtp(mtp.device());
        strata::core::ConversationKv image;
        if (!slot_mtp[(size_t) b]->idle(e) || !mtp.idle(e) ||
            !strata::core::conversation_kv_save(image, slot_mtp[(size_t) b]->kv_state(),
                                                draft_geometry, upto, false, e) ||
            !strata::core::conversation_kv_restore(image, mtp.kv_state(), draft_geometry, upto, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return false;
        mtp.set_prompt_len(upto);
    }
    return true;
    }
}

}  // namespace strata::program::generate_internal
