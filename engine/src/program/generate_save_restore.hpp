// src/program/generate_save_restore.hpp - the --serve disk session commands shared between generate.cpp
// and generate_save_restore.cpp.  Included by generate.cpp only.
#pragma once

#include "generate_internal.hpp"   // Options, ConvCheckpoint / ImgKey aliases, ParkPoolsBudget, ram_note

#include "strata/core/conversation_file.hpp"   // SessionFileIdentity (the session_identity callback's type)

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::program::generate_internal {

struct GpuStage;                   // generate_serve_commands.hpp (the dispatcher passes the stages' vector)

// How the SAVE / RESTORE handler ended: Handled = the serve loop goes on with its next line (the block's
// `continue`s), Fatal = the engine exits (the block's fatal `return 1`s).
enum class SessionCommandResult { Handled, Fatal };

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
    const std::function<void()>& adapt_quiesce);

}  // namespace strata::program::generate_internal
