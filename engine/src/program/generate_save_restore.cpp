// src/program/generate_save_restore.cpp - the --serve disk session commands (SAVE <path> / RESTORE <path>,
// the conversation cache's persistence) peeled from generate.cpp.  The handler body is the engine_main
// block verbatim; its `continue`s and fatal `return 1`s return the SessionCommandResult the one-line
// dispatcher in generate.cpp maps back (Handled -> continue, Fatal -> return 1).
#include "generate_save_restore.hpp"

#include "strata/core/conversation_file.hpp"     // session files: identity, write, read, SERR kinds
#include "strata/core/conversation_memory.hpp"   // checkpoint/park joins
#include "strata/core/conversation_snapshot.hpp"  // the view / capture / validate / restore of a session
#include "strata/core/geometry.hpp"              // ModelGeometry (by ref)
#include "strata/core/mtp.hpp"                   // MtpDrafter (the draft state a session file carries)
#include "strata/core/progress.hpp"              // progress_at / progress_allow (SWAIT lines)
#include "strata/core/session.hpp"               // SessionState (restored in place)
#include "strata/core/session_save_reclaim.hpp"  // the save's RAM reclaim (checks / parked / host bytes)
#include "strata/core/verify.hpp"                // Verifier (wait_commit before any device write)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::generate_internal {

SessionCommandResult serve_save_restore_command(
    const std::string& line, std::string& err, const Options& o, const strata::core::ModelGeometry& g,
    strata::core::SessionState& ss, strata::core::MtpDrafter& mtp, bool use_mtp, strata::core::Verifier& ver,
    const std::vector<std::unique_ptr<GpuStage>>& stages, bool multi_gpu, std::vector<int32_t>& live,
    bool& live_ok, std::vector<ImgKey>& live_imgs, std::vector<ConvCheckpoint>& checks, uint64_t& check_clock,
    int64_t& tail_ckpt_len, bool& cvec_cached, strata::core::ConversationCache& conversations,
    ParkPoolsBudget& pools_budget, bool& nan_flush,
    const std::function<bool(strata::core::SessionFileIdentity&, std::string&, const std::function<void()>&)>& session_identity,
    const std::function<size_t()>& spill_clear,
    const std::function<bool(int64_t, const std::function<void()>&)>& kvg_ensure,
    const std::function<void()>& adapt_quiesce) {
    const bool save = line[0] == 'S';
    const std::string path = line.substr(save ? 5 : 8);
    const auto t0 = Clock::now();
    auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
    auto refuse = [&](const std::string& why, strata::core::SessionError kind = strata::core::SessionError::invalid,
                      bool published = false) {
        std::fprintf(stderr, "strata serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(),
                     why.c_str());
        std::string one = why;   // one protocol line
        for (char& c : one) if (c == '\n' || c == '\r') c = ' ';
        std::printf("SERR %s %d %s\n", strata::core::session_error_name(kind), published ? 1 : 0, one.c_str());
        std::fflush(stdout);
        err.clear();
    };
    auto moving = [&](uint64_t done, uint64_t total) {
        strata::core::progress_at(save ? "writing a session file, MiB" : "reading a session file, MiB",
                                  (int64_t) (done >> 20));
        strata::core::progress_allow(0);   // a block moved: the ordinary watchdog limit again, and a beat
        std::printf("SESSION %llu %llu\n", (unsigned long long) done, (unsigned long long) total);
        std::fflush(stdout);
    };
    // a step that blocks in one call: its explicit allowance, on both sides, announced before it starts
    auto blocking = [&](const char* phase, uint64_t bytes) {
        const int64_t s = strata::core::session_phase_limit_s(bytes);
        strata::core::progress_at(phase);
        strata::core::progress_allow(s);
        std::printf("SWAIT %s %lld\n", phase, (long long) s);
        std::fflush(stdout);
    };
    strata::core::progress_at(save ? "saving a session" : "restoring a session");
    // the background copy of the last turn checkpoint (STRATA_CKPT_ASYNC) lands before anything below copies, frees
    // or writes the checkpoints (a join inside the session file writer would match only the copy of a checkpoint)
    strata::core::conversation_checkpoint_join(nullptr);
    strata::core::conversation_park_join();   // (STRATA_PARK_ASYNC: the last park's K/V)
    if (path.empty()) { refuse("missing path"); return SessionCommandResult::Handled; }
    if (!stages.empty() || multi_gpu) { refuse("session files do not support --layer-split"); return SessionCommandResult::Handled; }
    if (o.peer_device >= 1) { refuse("session files do not support --peer-device"); return SessionCommandResult::Handled; }
    if (o.batch > 0) { refuse("session files do not support --batch (parallel requests)"); return SessionCommandResult::Handled; }
    if (o.prompt_cache <= 0) { refuse("session files need --prompt-cache > 0"); return SessionCommandResult::Handled; }
    const auto* session_draft = use_mtp ? &mtp.kv_state() : nullptr;
    if (!ver.wait_commit(err)) {
        std::printf("ERR %s\n", err.c_str());
        return SessionCommandResult::Fatal;
    }
    strata::core::SessionFileIdentity id;
    try {
        if (!session_identity(id, err, [&] { blocking("fingerprint", 2u << 20); })) {
            refuse(err, strata::core::SessionError::io);
            return SessionCommandResult::Handled;
        }
    } catch (const std::bad_alloc&) {
        refuse("session identity: out of memory", strata::core::SessionError::memory);
        return SessionCommandResult::Handled;
    } catch (const std::exception& e) {
        refuse(std::string("session identity: ") + e.what(), strata::core::SessionError::io);
        return SessionCommandResult::Handled;
    }
    if (save) {
        if (!live_ok || live.empty()) { refuse("no complete session to save"); return SessionCommandResult::Handled; }
        size_t bytes = 0, kept = 0;
        double capture_ms = 0;
        try {
            // RAM PREFLIGHT for the save (not a reservation), BEFORE anything is copied: the deepest
            // checkpoint is chosen by reference, and the copies it will take (the list below and the one
            // in `meta`), the copied live running state with its tokens and images, the K/V source
            // directory and the 16 MiB write buffer are asked for above the parking floor.  Only the
            // deepest checkpoint goes to disk (the next turn's resume point); the K/V is streamed from
            // the authoritative pools straight into the file, without a full host capture.
            strata::core::SessionSaveLive sl;
            {
                strata::core::ConversationStateSizes z;
                std::string why;
                uint64_t state = UINT64_MAX;   // unknown sizes: the preflight refuses rather than guesses
                if (strata::core::conversation_session_sizes(g, ss, z, why)) {
                    const uint64_t q = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0);
                    const uint64_t per = (uint64_t) z.tail + z.dead + z.block_pos;
                    if (q == 0 || per <= (UINT64_MAX - z.gdn - z.ple) / q) state = z.gdn + z.ple + q * per;
                }
                sl.state_bytes = state;
                sl.tokens = live.size();
                sl.images = live_imgs.size();
                sl.kv_layers = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0) + (session_draft ? 1 : 0);
            }
            const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
            pools_budget.shrink((size_t) -1);   // (the park pools' idle memory goes back before the RAM checks of a session save)
            if (o.session_save_reclaim) {
                const auto freed = strata::core::session_save_reclaim(
                    checks, conversations, sl, floor, strata::core::available_host_bytes);
                if (freed.bytes || freed.checkpoints || freed.parked) {
                    // A removed tail must not mark a later checkpoint at this length as a tail.
                    if (tail_ckpt_len >= 0 && std::none_of(checks.begin(), checks.end(), [&](const auto& c) {
                            return int64_t(c.ids.size()) == tail_ckpt_len;
                        })) tail_ckpt_len = -1;
                    std::fprintf(stderr, "strata serve: save reclaimed %zu checkpoints, %zu parked, "
                                         "%zu host bytes; checking RAM again\n",
                                 freed.checkpoints, freed.parked, freed.bytes);
                }
            }
            auto admit = [&](uint64_t need, std::string& why) {
                const auto mem = strata::core::sample_host_memory();
                const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                if (strata::core::conversation_memory_admit(avail, need, floor)) return true;
                why = "not enough RAM to save the session (" +
                      (need == UINT64_MAX ? std::string("unknown") : std::to_string(need >> 20)) +
                      " MiB plus a floor of " + std::to_string((long long) o.conversation_cache_min_free_mib) +
                      " MiB needed, " + ram_note(mem) + ")";
                return false;
            };
            std::vector<ConvCheckpoint> disk_checks;
            std::string why;
            if (!strata::core::session_save_checkpoints(checks, sl, admit, disk_checks, why)) {
                refuse(why, strata::core::SessionError::memory);
                return SessionCommandResult::Handled;
            }
            kept = disk_checks.size();
            const strata::core::ConversationView view{live, live_imgs, disk_checks, cvec_cached};
            strata::core::SavedConversation meta;
            std::vector<strata::core::SessionKvSource> sources;
            // the live running state comes off the device in one synchronous copy
            blocking("capture", sl.state_bytes == UINT64_MAX ? 0 : sl.state_bytes);
            if (!strata::core::conversation_snapshot_sources(meta, sources, view, ss, g, session_draft,
                                                             err)) {
                refuse(err, strata::core::SessionError::io);
                return SessionCommandResult::Handled;
            }
            capture_ms = ms();
            strata::core::SessionWriteOptions wo;
            wo.min_free_bytes = (uint64_t) o.session_min_free_mib << 20;
            wo.progress = moving;
            wo.phase = blocking;
            strata::core::SessionStatus st;
            if (!strata::core::session_file_write(path, meta, sources, id, bytes, err, wo, &st)) {
                refuse(err, st.error, st.published);
                return SessionCommandResult::Handled;
            }
            if (st.dir_flush_unsupported)
                std::fprintf(stderr, "strata serve: session saved to %s; this filesystem cannot flush a "
                                     "folder, so the new name is not flushed\n", path.c_str());
        } catch (const std::bad_alloc&) {
            refuse("not enough RAM to save the session", strata::core::SessionError::memory);
            return SessionCommandResult::Handled;
        }
        std::fprintf(stderr, "strata serve: session saved %zu tokens, %zu of %zu checkpoints, %zu bytes to %s "
                     "in %.1f ms (state %.1f ms)\n", live.size(), kept, checks.size(), bytes,
                     path.c_str(), ms(), capture_ms);
        std::printf("SAVED %zu %zu %.1f\n", live.size(), bytes, ms());
    } else {
        strata::core::SavedConversation image;
        size_t bytes = 0;
        try {
            // bounds this session can ever restore (geometry, layer range, tokens, checkpoints, every
            // state and K/V part), checked as the file is parsed and before each array is allocated; the
            // file size follows from them.  The RAM the parse needs at its peak is asked first.
            strata::core::SessionReadLimits limits;
            limits.progress = moving;
            const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
            pools_budget.shrink((size_t) -1);   // (the park pools' idle memory goes back before the RAM checks of a session load)
            limits.admit = [floor, &o](uint64_t need, std::string& why) {
                const auto mem = strata::core::sample_host_memory();
                const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                if (strata::core::conversation_memory_admit(avail, need, floor)) return true;
                why = "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
                      std::to_string((long long) o.conversation_cache_min_free_mib) + " MiB needed, " +
                      ram_note(mem) + ")";
                return false;
            };
            if (!strata::core::conversation_session_read_limits(
                    limits, ss, g, session_draft, (uint64_t) o.max_context,
                    (uint64_t) std::max(o.prompt_cache, 1), err)) {
                refuse(err, strata::core::SessionError::io);
                return SessionCommandResult::Handled;
            }
            strata::core::SessionStatus st;
            if (!strata::core::session_file_read(path, id, image, bytes, err, limits, &st)) {
                refuse(err, st.error);
                return SessionCommandResult::Handled;
            }
        } catch (const std::bad_alloc&) {
            refuse("not enough RAM to read the session", strata::core::SessionError::memory);
            return SessionCommandResult::Handled;
        }
        const double read_ms = ms();
        // the whole image against this engine, still without any device write
        blocking("validate", bytes);
        if (!strata::core::conversation_snapshot_validate(image, ss, g, session_draft, err)) {
            refuse(err);
            return SessionCommandResult::Handled;
        }
        // the elastic K/V (--kv-grow) maps only the cells it has grown to: make room for the file's cells
        if (!kvg_ensure((int64_t) image.live.ids.size() + 256, adapt_quiesce)) {
            refuse("the K/V cannot grow to the saved conversation: no VRAM is left", strata::core::SessionError::memory);
            return SessionCommandResult::Handled;
        }
        conversations.take_reuse();   // retained K/V described the outgoing session
        live_ok = false;
        // host -> device in synchronous copies of the whole state: one bounded allowance
        blocking("transfer", bytes);
        if (strata::core::conversation_snapshot_restore(image, ss, g, session_draft, err) !=
            strata::core::ConversationRestore::restored) {
            // validated above: a failure here is a transfer failure, after device writes began - never
            // decode from a partial state; the server starts the engine again
            std::fprintf(stderr, "strata serve: session restore %s: transfer failed: %s\n", path.c_str(),
                         err.c_str());
            std::printf("FATAL restoring the session file failed after the device state was changed: %s\n",
                        err.c_str());
            std::fflush(stdout);
            return SessionCommandResult::Fatal;
        }
        live = std::move(image.live.ids);
        live_imgs = std::move(image.live.imgs);
        checks = std::move(image.checkpoints);
        for (const ConvCheckpoint& c : checks) check_clock = std::max(check_clock, c.used);
        cvec_cached = image.cvec;
        live_ok = true;
        if (nan_flush) {   // #879: the file replaced the poisoned session; the parked ones go (no slots here)
            nan_flush = false;
            const size_t n_parked = conversations.clear() + spill_clear();   // (the SSD tier's and the writer's too)
            std::fprintf(stderr, "strata serve: after non-finite logits (#879): the restored session "
                                 "replaces the live one; dropped %zu parked conversation%s\n", n_parked,
                         n_parked == 1 ? "" : "s");
        }
        std::fprintf(stderr, "strata serve: session restored %zu tokens, %zu checkpoints, %zu bytes from %s "
                     "in %.1f ms (read+check %.1f ms)\n", live.size(), checks.size(), bytes, path.c_str(),
                     ms(), read_ms);
        std::printf("RESTORED %zu %zu %.1f\n", live.size(), bytes, ms());
    }
    std::fflush(stdout);
    return SessionCommandResult::Handled;
}

}  // namespace strata::program::generate_internal
