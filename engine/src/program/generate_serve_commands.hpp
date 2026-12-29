// src/program/generate_serve_commands.hpp - the engine's Drive / GpuStage / PfPart records and the
// serve control commands shared between generate.cpp and generate_serve_commands.cpp.  Included by
// generate.cpp only (the other peeled TUs do not need these types).
#pragma once

#include "generate_internal.hpp"   // Options

#include "strata/core/expert_cache.hpp"    // ExpertCache (GpuStage::cache, the VRAM command)
#include "strata/core/expert_source.hpp"   // ExpertDispatch (Drive::d), ExpertSource, FileExpertSource
#include "strata/core/native_dense.hpp"    // NativeDense (GpuStage::dense)
#include "strata/core/native_head.hpp"     // NativeHead (GpuStage::head)
#include "strata/core/peer_experts.hpp"    // PeerExperts (the VRAM command refuses with --peer-device)
#include "strata/core/session.hpp"         // SessionState (GpuStage::ss, PfPart::ses)
#include "strata/core/verify.hpp"          // Verifier (GpuStage::ver, wait_commit)
#include "strata/core/weights.hpp"         // WeightTable (GpuStage::wt)
#include "strata/prefill/prefill.hpp"      // Prefill (GpuStage::sp, PfPart::sp)

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::generate_internal {

// ---- the engine's records (moved out of generate.cpp verbatim; every field and comment is unchanged)

/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
struct Drive {
    strata::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
    int64_t n_embd = 0;   ///< the routing x row width, for STRATA_DUMP_X (the multi signature has no n_embd)
    /// STRATA_L3_PF: every layer's router (BF16) and the RAM copy the pool's prefetch of the next layer reads; empty = off
    std::vector<std::vector<uint16_t>> l3_routers;
    strata::core::FileExpertSource* l3_src = nullptr;
    const strata::core::ArenaExpertSource* l3_arena = nullptr;
    int l3_top = 4;

};

/// Layer split across GPUs: a later stage on its own device, with its own copy of the dense weights, a session, an
/// expert cache for its layers, a verify window and a prompt path; the last one also holds the head (the drafter
/// lives on its device too).
struct GpuStage {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;   ///< this card's probed host->device bandwidth (PcieAuto's per-stage share)
    void* arena = nullptr;                               ///< its dense weights (`wt`)
    uint64_t arena_bytes = 0;
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    strata::core::NativeHead head;
    strata::core::SessionState ss;
    cudaStream_t stream = nullptr;
    strata::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    strata::core::Verifier ver;
    strata::core::Verifier ver_b;                        ///< --pipeline-windows: the odd windows' verifier
    strata::prefill::Prefill sp;
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

/// One prompt-path loan participant: CUDA0's cache first (its part is the whole model without a
/// split), then one per stage borrowing the tail of its own cache.  See the loan rules comment above.
struct PfPart {
    strata::core::ExpertCache* cache = nullptr;
    const strata::core::SessionState* ses = nullptr;
    strata::prefill::Prefill* sp = nullptr;
    int dev = -1;                  // -1: leave the device alone (CUDA0)
    int64_t lb = 0, le = 0;        // the layers whose rows this cache holds - the only rows it may lend
    int32_t first = -1;            // the first slot it may lend, for the chunk that was chosen
    int32_t first_now = -1;        // where its buffers are laid out now
    int64_t lent_chunk = 0;
    std::vector<std::pair<int32_t, int32_t>> lent;
};

// ---- the commands (returns false with `e` set; the dispatcher replies ERR)

bool serve_vram_command(const std::string& cmd, std::string& e, const Options& o,
                        const strata::core::ModelGeometry& g, strata::core::ExpertCache& xcache,
                        strata::core::ExpertSource* srcp, strata::core::FileExpertSource& src,
                        strata::core::PeerExperts& peer, std::vector<PfPart>& pf_parts,
                        strata::core::Verifier& ver, const std::vector<std::unique_ptr<GpuStage>>& stages,
                        std::vector<int32_t>& host_res, const Drive& drive,
                        std::vector<std::pair<int32_t, int32_t>>& vram_evicted,
                        const std::function<int64_t(const PfPart&, int64_t)>& part_slots,
                        const std::function<void()>& relend, const std::function<cudaError_t()>& res_upload,
                        const std::function<void()>& adapt_quiesce, int64_t g_lend_keep);

bool serve_elastic_command(const std::string& cmd, std::string& e, const Options& o,
                           void*& vision_pad, int& vision_pad_mib);

}  // namespace strata::program::generate_internal
