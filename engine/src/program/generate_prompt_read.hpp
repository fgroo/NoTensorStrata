// src/program/generate_prompt_read.hpp - the serve prompt path's chunk auto-scan and expert-cache
// lend/borrow accounting, shared between generate.cpp and generate_prompt_read.cpp.  Included by
// generate.cpp only.
#pragma once

#include "generate_internal.hpp"          // Options, Clock, biggest_chunk
#include "generate_serve_commands.hpp"    // PfPart, GpuStage (the loan participants and the stages)

#include "strata/prefill/fit_out_rule.hpp"  // fit_out::ScanCase (the fit_case callback's result)

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::program::generate_internal {

// `tail` (>= 0): the lent fused layout's MMQ tail in tokens (loan_rules.hpp); -1: today's floor - 1
int64_t prompt_part_slots(const strata::core::ModelGeometry& g, const strata::core::ExpertSource* srcp,
                          const PfPart& p, int64_t c, int64_t tail = -1);
uint64_t prompt_part_bytes(const PfPart& p, int32_t first);

// ---- #2824: THE PROMPT PLAN PRICES THE HOST.  The scans above ask whether a loan fits the GPU cache.  But a lent
// slot's expert is not in VRAM for the length of the prompt: it comes from the RAM copy if the copy kept it, else from
// the model file, and a chunk streams every expert the GPU does not hold once per chunk.  When that file set is bigger
// than the RAM the OS keeps file pages in, it cycles through the page cache and each chunk reads most of it again
// (2x RTX 3060, 32 GB, IQ2_XS, 29K prompt: 8192-token chunks read 28-45 GB, 4096 read ~1 GB).  So the auto pick is
// refined by prefill_plan (include/strata/program/prefill_plan.hpp): the chunk x ring grid at or below the VRAM pick,
// each priced with the expert bytes its loan displaces without a RAM backup, the RAM left for the page cache, the
// measured PCIe rate and a drive-speed class, and the least predicted prompt time wins.  A set that fits the page cache
// keeps today's pick untouched.  Advisory: --prefill N and STRATA_PREFILL_RING are the operator's, and
// STRATA_PREFILL_HOST_PLAN=0 turns this off.  No weights or experts change; only the chunk shape (rounding).
//   fits_vram(c)       whether every participant can lend chunk c at the ring currently set
//   lend_of(c, bytes, slots)   the cache bytes and slots the loan of chunk c takes at the ring currently set
//   ring_full(c)       the largest ring slot count on offer for chunk c
//   restore()          puts the ring state back as the VRAM pick left it
// Returns the chunk to use (== `chunk` when nothing changes); the ring state is set for it.
int64_t serve_host_plan_chunk(const Options& o, const strata::core::ModelGeometry& g,
                               const strata::core::ExpertSource* srcp, strata::core::FileExpertSource& src,
                               double g_last_h2d_gbps, int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                               const std::function<bool(int64_t)>& fits_vram,
                               const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                               const std::function<int64_t(int64_t)>& ring_full,
                               const std::function<void()>& restore, int64_t tokens_hint = 0);

// THE PROMPT PATH'S CHUNK SCAN AND LOAN LAYOUT (the pf_borrow block and the head alias, moved verbatim):
void serve_plan_prompt_chunk(Options& o, const strata::core::ModelGeometry& g, const strata::core::SessionState& ss,
                             strata::prefill::Prefill& sp, strata::core::ExpertCache& xcache,
                             const std::vector<std::unique_ptr<GpuStage>>& stages, strata::core::ExpertSource* srcp,
                             strata::core::FileExpertSource& src, bool multi_gpu, const std::vector<int64_t>& split_at,
                             bool pf_borrow, const int32_t* d_res, int64_t g_lend_keep, int64_t kAutoLendPct,
                             int64_t auto_ceiling, double g_last_h2d_gbps, std::vector<PfPart>& pf_parts,
                             int64_t& pf_plan_chunk, int64_t& pf_fit_tail, int64_t& pf_fit_small, bool& pf_small_taken,
                             int32_t& lend_first, void*& borrow, uint64_t& borrow_bytes,
                             const std::function<void()>& decide_split_ring,
                             const std::function<strata::prefill::fit_out::ScanCase(int64_t, bool)>& fit_case);

}  // namespace strata::program::generate_internal
