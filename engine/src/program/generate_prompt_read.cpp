// src/program/generate_prompt_read.cpp - the serve prompt path's chunk auto-scan and the expert-cache
// lend/borrow accounting, peeled from generate.cpp: part_slots / part_bytes (a loan's size and bytes),
// the #2824 host-aware chunk plan (serve_host_plan_chunk) and serve_plan_prompt_chunk (the pf_borrow
// scan block and the head alias, bodies verbatim; generate.cpp keeps forwarding lambdas for the loan
// helpers the rest of the serve loop still calls).
#include "generate_prompt_read.hpp"

#include "strata/core/geometry.hpp"              // ModelGeometry (bytes_needed)
#include "strata/core/on_device.hpp"             // OnDevice (per-part device guard)
#include "strata/core/session.hpp"               // SessionState (the loan is sized per session)
#include "strata/core/sm120_series.hpp"          // small_card_prompt_path / kSmallCardChunkBelow
#include "strata/kernels/cpu/expert_layout.hpp"  // expert_layout (max_blob)
#include "strata/program/prefill_plan.hpp"       // the host-aware chunk plan (pp::)
#include "strata/program/split_ring.hpp"         // split_lend_slots / split_part_figure
#include "strata/prefill/own_only_switches.hpp"  // own_only_user_named / own_only_build / small_card_kernels_on
#include "strata/prefill/pf_fused_override.hpp"  // pf_fused_override / kPfFusedKernelsOnly
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::generate_internal {

namespace {

// bytes -> slots for one cache: exact when it knows its per-slot offsets (a native pack's blobs differ
// per layer), otherwise max_blob each.
auto on_part_device = [](int dev) { return strata::core::OnDevice(dev); };

int64_t cache_slots_for(const strata::core::ExpertCache& xc, uint64_t need) {
    return strata::program::split_lend_slots(xc.slots(), xc.bytes(), xc.slot_offsets(),
                                             (uint64_t) strata::kernels::cpu::expert_layout().max_blob, need);
}

}  // namespace

        // `tail` (>= 0): the lent fused layout's MMQ tail in tokens (loan_rules.hpp); -1: today's floor - 1
int64_t prompt_part_slots(const strata::core::ModelGeometry& g, const strata::core::ExpertSource* srcp,
                          const PfPart& p, int64_t c, int64_t tail) {
    return cache_slots_for(*p.cache, strata::program::split_part_figure(on_part_device, p.dev, [&] {
        return strata::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr, tail);
    }));
}

uint64_t prompt_part_bytes(const PfPart& p, int32_t first) {
    strata::core::ExpertCache& xc = *p.cache;
    return xc.slot_offsets() ? (uint64_t) (xc.bytes() - (int64_t) xc.slot_offsets()[first])
                             : (uint64_t) (xc.slots() - first) *
                                   (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
}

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
                               const std::function<void()>& restore, int64_t tokens_hint) {
namespace pp = strata::program::prefill_plan;
const char* off = std::getenv("STRATA_PREFILL_HOST_PLAN");
if (!o.prefill_auto || chunk <= 0 || srcp != &src || (off != nullptr && off[0] == '0') ||
    !strata::prefill::Prefill::ring_bytes_enabled())
    return chunk;
const auto& lay = strata::kernels::cpu::expert_layout();
uint64_t total = 0;
for (int64_t l = 0; l < g.n_layers; ++l) total += (uint64_t) lay.blob_bytes(l) * (uint64_t) g.n_expert;
if (total == 0 || gpu_cache_bytes >= total) return chunk;   // the GPU holds every expert: no file tier
const auto hm = strata::core::sample_host_memory();
if (!hm) return chunk;
const uint64_t slack = 1200ull << 20;   // MemAvailable overstates what the cache can hold (~1 GiB on the #2824 box)
pp::Host host;
host.page_cache = src.unbuffered() ? 0 : (hm->available > slack ? hm->available - slack : 0);
host.h2d_gbps = g_last_h2d_gbps > 0.0 ? g_last_h2d_gbps : 12.0;
std::string why;
host.ssd_gbps = drive_read_gbps(o.native_preset.empty() ? o.pack : o.native_preset, why);   // where the experts live
if (const char* e = std::getenv("STRATA_PREFILL_PLAN_TOKS"); e != nullptr && std::atof(e) > 0.0)
    host.compute_tok_s = std::atof(e);
const uint64_t ram_copy = src.complement_ready() ? src.resident_bytes() : 0;
const int64_t kept_slots = src.complement_ready() ? src.resident_lent_slots() : 0;
const uint64_t slot_avg = cache_slots > 0 ? gpu_cache_bytes / (uint64_t) cache_slots : 0;
const uint64_t kept_bytes = (uint64_t) std::max<int64_t>(0, kept_slots) * slot_avg;   // the copy's lend region
pp::Tier tier;
tier.experts_total = total;
tier.gpu_cache = gpu_cache_bytes;
const uint64_t ram_outside_gpu = ram_copy > kept_bytes ? ram_copy - kept_bytes : 0;
tier.file_tier = total > gpu_cache_bytes + ram_outside_gpu ? total - gpu_cache_bytes - ram_outside_gpu : 0;
tier.extra_file = o.ple_gguf.empty() ? 0 : (350ull << 20);   // PLE rows the prompt touches (#2824: ~0.35 GiB)
const int64_t tokens = tokens_hint > 0 ? tokens_hint
                                       : std::max<int64_t>(chunk, std::min<int64_t>(std::max<int64_t>(o.max_context, 4096), 32768));
std::vector<pp::Option> opts;
auto add = [&](int64_t c, int64_t ring_req) {
    strata::prefill::Prefill::set_ring_budget((int) ring_req, 0);
    if (!fits_vram(c)) return;
    pp::Option op;
    op.chunk = c;
    op.ring = strata::prefill::Prefill::ring_slots_for(c);
    op.ring_full = ring_full(c);
    uint64_t lb = 0;
    int64_t ls = 0;
    lend_of(c, lb, ls);
    op.lend_bytes = lb;
    op.lend_kept = std::min<uint64_t>(lb, kept_bytes);
    for (const pp::Option& e : opts) if (e.chunk == op.chunk && e.ring == op.ring) return;
    opts.push_back(op);
};
// today's pick first, priced under the ring state it left
restore();
pp::Option base;
base.chunk = chunk;
base.ring = strata::prefill::Prefill::ring_slots_for(chunk);
base.ring_full = ring_full(chunk);
{
    uint64_t lb = 0;
    int64_t ls = 0;
    lend_of(chunk, lb, ls);
    base.lend_bytes = lb;
    base.lend_kept = std::min<uint64_t>(lb, kept_bytes);
}
opts.push_back(base);
for (int64_t c = chunk; c >= 512; c -= 256) {
    const int64_t full = ring_full(c);
    add(c, (int) full);
    if (full > 32) add(c, (int) (full / 2));
    if (full > 16) add(c, 16);
}
pp::Pick pick = pp::choose(host, tier, tokens, opts, 0);
std::fprintf(stderr, "%s\n", pp::describe(pick, host, tokens).c_str());
std::fprintf(stderr, "strata: prefill plan inputs: %.1f GiB experts, %.1f GiB in the GPU caches, %.1f GiB RAM copy "
                     "(%lld lend slots kept), file tier %.1f GiB; %.1f GiB available for the page cache%s; PCIe %.1f GB/s; "
                     "drive %.2f GB/s (%s); a %lld-token prompt\n",
             (double) total / pp::kGiB, (double) gpu_cache_bytes / pp::kGiB, (double) ram_copy / pp::kGiB,
             (long long) kept_slots, (double) tier.file_tier / pp::kGiB, (double) host.page_cache / pp::kGiB,
             src.unbuffered() ? " (the file tier reads unbuffered: none)" : "", host.h2d_gbps, host.ssd_gbps, why.c_str(),
             (long long) tokens);
if (!pick.changed) {
    restore();
    return chunk;
}
strata::prefill::Prefill::set_ring_budget((int) pick.best.opt.ring, 0);
return pick.best.opt.chunk;
}

void serve_plan_prompt_chunk(Options& o, const strata::core::ModelGeometry& g, const strata::core::SessionState& ss,
                             strata::prefill::Prefill& sp, strata::core::ExpertCache& xcache,
                             const std::vector<std::unique_ptr<GpuStage>>& stages, strata::core::ExpertSource* srcp,
                             strata::core::FileExpertSource& src, bool multi_gpu, const std::vector<int64_t>& split_at,
                             bool pf_borrow, const int32_t* d_res, int64_t g_lend_keep, int64_t kAutoLendPct,
                             int64_t auto_ceiling, double g_last_h2d_gbps, std::vector<PfPart>& pf_parts,
                             int64_t& pf_plan_chunk, int64_t& pf_fit_tail, int64_t& pf_fit_small, bool& pf_small_taken,
                             int32_t& lend_first, void*& borrow, uint64_t& borrow_bytes,
                             const std::function<void()>& decide_split_ring,
                             const std::function<strata::prefill::fit_out::ScanCase(int64_t, bool)>& fit_case) {
    // the loan helpers, as generate.cpp's engine_main lambdas see them (the scan's body is verbatim)
    auto part_slots = [&](const PfPart& p, int64_t c, int64_t tail = -1) -> int64_t {
        return prompt_part_slots(g, srcp, p, c, tail);
    };
    auto part_bytes = [&](const PfPart& p, int32_t first) -> uint64_t { return prompt_part_bytes(p, first); };
    auto on_part_device = [](int dev) { return strata::core::OnDevice(dev); };
    auto host_plan_chunk = [&](int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                               const std::function<bool(int64_t)>& fits_vram,
                               const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                               const std::function<int64_t(int64_t)>& ring_full,
                               const std::function<void()>& restore, int64_t tokens_hint = 0) -> int64_t {
        return serve_host_plan_chunk(o, g, srcp, src, g_last_h2d_gbps, chunk, gpu_cache_bytes, cache_slots,
                                     fits_vram, lend_of, ring_full, restore, tokens_hint);
    };
// a cache too small to lend the prompt path its buffers would make it allocate them on top - on a card
// whose cache already filled its reserve, that is the over-subscription the auto sizing avoids - so the
// chunk is the largest one EVERY participant can lend (a smaller chunk only reads slower)
if (pf_borrow && d_res != nullptr && xcache.slots() > 0) {
    pf_parts.push_back({&xcache, &ss, &sp, -1, 0, multi_gpu ? split_at[0] : g.n_layers, -1, -1, 0, {}});
    for (auto& st : stages)
        pf_parts.push_back({&st->cache, &st->ss, &st->sp, st->dev, st->lb, st->le, -1, -1, 0, {}});
    // The two tests plan_lend makes for CUDA0 alone, one participant at a time: a loan must leave the
    // 128-slot floor.  The percentage cap is an AUTO-chunk rule and only the auto scan applies it - an
    // explicit --prefill is the operator's number, and a loan of it only has to fit.  With one participant
    // (no split) this reduces to plan_lend exactly, so the single-GPU loan is unchanged from main.
    auto fits_one = [&](const PfPart& p, int64_t c, bool cap) -> bool {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
        const int64_t k = part_slots(p, c, cap ? pf_fit_tail : -1);   // tail 0 only in the auto scan after fit_out's case
#else
        const int64_t k = part_slots(p, c);
#endif
        if (k <= 0 || k + g_lend_keep > p.cache->slots()) return false;
        return !(cap && k * 100 > kAutoLendPct * p.cache->slots());
    };
    // `only`: CUDA0's cache alone (#448: what one GPU would choose, for the log below); null: every one
    auto fits = [&](int64_t c, bool cap, const PfPart* only = nullptr) -> bool {
        if (only != nullptr) return fits_one(*only, c, cap);
        for (const PfPart& p : pf_parts)
            if (!fits_one(p, c, cap)) return false;
        return true;
    };
    // The chunk and the ring are one budget.  The ring used to be a fixed 384 slots taken off the top
    // before the chunk was considered: 506 MiB on a Q2_0 pack, where it was tuned, but 1,912 MiB on
    // Q8_0, more than half an 8 GB card's cache - which is what kept that card at a 1024-token chunk.
    // Size the chunk first and hand the ring what the smallest participant leaves over, up to the ring's
    // byte budget - but hand it ALL of it, as in plan_lend: the ring is the better buy per byte (the
    // measurements are there), so the chunk to take is the largest one that still leaves the ring full,
    // not the largest one that leaves it anything at all.  kRingMin is the fallback floor for a rig where
    // no chunk can afford a full ring; ring_slots() returns STAGE at or below it, which turns streaming
    // off.
    constexpr int64_t kRingMin = 16;
    // The room is a BYTE budget, as in plan_lend: a ring slot is max_blob bytes, but a cache slot holds
    // its own layer's blob, which on this rig averages 0.85 of it.  In slots the ring looked 18% cheaper
    // than it is, and a chunk whose ring only fitted after that discount was refused outright - the scan
    // stopped one step short while the chunk it did take had room to spare for the cap-sized ring.
    const int64_t kBlob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
    auto ring_room = [&](int64_t c, const PfPart* only, int64_t cap) -> int64_t {
        int64_t room = cap;
        for (const PfPart& p : pf_parts) {
            if (only != nullptr && &p != only) continue;
            // clamped at 0: a cache under 128 slots has a negative lend budget, and `slots - budget` is
            // then `slots`, which is off_[slots] - the end of the prefix sum, so that cache lends 0 bytes
            // rather than reading one entry past its offsets
            const int64_t budget = std::max<int64_t>(0, std::min(p.cache->slots() - g_lend_keep,
                                                                kAutoLendPct * p.cache->slots() / 100));
            const uint64_t avail = part_bytes(p, (int32_t) (p.cache->slots() - budget));
            const uint64_t nonring = strata::program::split_part_figure(on_part_device, p.dev, [&] {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                // after fit_out's case: the chunk's own buffers at tail 0 (the ring's bytes do not depend on the tail)
                const uint64_t nr = strata::prefill::Prefill::bytes_needed_no_ring(g, *p.ses, c, srcp != nullptr);
                if (pf_fit_tail < 0) return nr;
                const uint64_t full = strata::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr);
                const uint64_t at0 = strata::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr, pf_fit_tail);
                return nr - std::min(nr, full - std::min(full, at0));
#else
                return strata::prefill::Prefill::bytes_needed_no_ring(g, *p.ses, c, srcp != nullptr);
#endif
            });
            room = std::min(room, (int64_t) ((avail - std::min(avail, nonring)) / (uint64_t) kBlob));
        }
        return room;
    };
    // The largest chunk on the 256-token grid that `only` - or, with null, every stage - can lend with the
    // ring still at its full byte budget (ring_room is capped at ring_max, so that is room == ring_max),
    // under the operator's ceiling (auto_ceiling keeps a bare `auto` at 8192, #282).  Failing that, the
    // largest chunk whose ring clears kRingMin.
    // 0.1.39's list with its ring: the chunk it would pick, and the size up to which a prompt keeps that ring
    auto old_pick = [&](const PfPart* only) -> int64_t {
        strata::prefill::Prefill::set_ring_budget(0, 0);
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
        // 0.1.39's chunk is always priced with today's tail: it bounds every layout at or below it, a short tail included
        const int64_t fit_tail_was = pf_fit_tail;
        pf_fit_tail = -1;
        struct Back { int64_t& t; int64_t v; ~Back() { t = v; } } back{pf_fit_tail, fit_tail_was};
#endif
        static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
        for (const int64_t c : kAutoChunks) {
            if (c > 8192 && (c > o.prefill_auto_max || c > o.max_context)) continue;   // #282, as plan_lend
            if (o.prefill_auto_cap > 0 && c > o.prefill_auto_cap) continue;   // #1630
            if (fits(c, true, only)) return c;
        }
        return 0;
    };
    auto scan = [&](const PfPart* only) -> int64_t {
        if (!o.prefill_auto) {   // an explicit --prefill is the operator's number, and a loan of it only has to fit
            for (int64_t c = o.prefill_chunk; c >= 256; c /= 2)
                if (fits(c, false, only)) return c;
            return 0;
        }
        if (!strata::prefill::Prefill::ring_bytes_enabled()) return old_pick(only);   // STRATA_RING_BYTES=0
        const int64_t small = old_pick(only);
        const int64_t cap = strata::prefill::Prefill::ring_cap_for(small);
        auto probe = [&](int64_t floor) -> int64_t {
            return biggest_chunk(auto_ceiling, [&](int64_t t) -> bool {
                const int64_t room = ring_room(t, only, cap);
                if (room < floor) return false;
                strata::prefill::Prefill::set_ring_budget((int) room, 0);
                // ring_slots() now returns `room` - unless STRATA_PREFILL_RING overrides it, in which
                // case the chunk has to fit THAT ring, which is the pre-fix rule and the A/B arm
                return fits(t, true, only);
            });
        };
        int64_t c = probe(cap);
        if (c == 0 && cap < strata::prefill::Prefill::ring_default_slots()) c = probe(kRingMin);
        return std::max(c, small);   // never a smaller chunk than 0.1.39's
    };
    int64_t chunk = scan(nullptr);
    // The small-card prompt path (strata::small_card_prompt_path; owner's yes 2026-11-02): this chunk is what the DEFAULT prompt path got from the cache.
    // Below 8,192 tokens the default streams every expert again for every chunk, and the unfused experts plus (from two chunks) the layer-major walk
    // read the same prompt 9-50% sooner (RESULTS-DF2MEM.md); the chunk is then sized again for that layout.  One CUDA card, a native pack, an auto
    // chunk; STRATA_PF_FUSED / STRATA_PREFILL_LAYER_MAJOR set by the user win; STRATA_PF_SMALL=0 turns the rule off.
    if (chunk > 0 && o.prefill_auto && !multi_gpu && stages.empty() && !(std::getenv("STRATA_PF_SMALL") != nullptr && std::getenv("STRATA_PF_SMALL")[0] == '0')) {
#if defined(STRATA_USE_HIP)
        constexpr bool pf_small_hip = true;
#else
        constexpr bool pf_small_hip = false;
#endif
        const char* fe = std::getenv("STRATA_PF_FUSED");
        const char* le = std::getenv("STRATA_PREFILL_LAYER_MAJOR");
        // STRATA_PF_FUSED "set by the user": a build without MMQ puts STRATA_PF_FUSED=1 into the environment itself before main (prefill.cpp, own_only_switches.hpp),
        // which is not a choice of the user's and must not switch the rule off; a value that was in the environment before that stays theirs
        const strata::SmallCardPromptPath pp = strata::small_card_prompt_path(
            chunk, pf_small_hip, 1, strata::kernels::cpu::expert_layout().native, strata::qwen_defaults_026(),
            strata::prefill::own_only_user_named("STRATA_PF_FUSED", fe), le != nullptr && le[0] != '\0');
        if (pp.any()) {
            const int64_t chunk_default = chunk;
            // MMQ's buffer layout (so the layer-major walk runs); the native fused kernels still run in the walk's groups and the streamed chunks
            // (pf_fused_override.hpp), unless STRATA_PF_SMALL_FUSED=0 keeps MMQ's kernels there as before (a build without MMQ has none: always the fused kernels)
            if (pp.fused_off) strata::prefill::pf_fused_override().store(strata::prefill::own_only_build() || strata::prefill::small_card_kernels_on(std::getenv("STRATA_PF_SMALL_FUSED")) ? strata::prefill::kPfFusedKernelsOnly : 0);
            if (pp.layer_major) {
#if defined(_WIN32)
                _putenv_s("STRATA_PREFILL_LAYER_MAJOR", "1");
#else
                setenv("STRATA_PREFILL_LAYER_MAJOR", "1", 0);
#endif
            }
            chunk = scan(nullptr);
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            pf_small_taken = chunk > 0;
#endif
            if (chunk <= 0) {   // the unfused layout's buffers do not fit anywhere: keep the default path as it was
                strata::prefill::pf_fused_override().store(-1);
                if (pp.layer_major) {
#if defined(_WIN32)
                    _putenv_s("STRATA_PREFILL_LAYER_MAJOR", "");
#else
                    unsetenv("STRATA_PREFILL_LAYER_MAJOR");
#endif
                }
                chunk = scan(nullptr);
                std::fprintf(stderr, "strata serve: small expert cache: the unfused prompt path does not fit here; the default path stays (chunk %lld tokens)\n",
                             (long long) chunk);
            } else
            std::fprintf(stderr, "strata serve: small expert cache: the default prompt path would read in chunks of %lld tokens (under %lld), "
                                 "so prompts are read the way that suits a card with little memory%s (chunk %lld tokens); STRATA_PF_SMALL=0 keeps the default path, "
                                 "STRATA_PF_FUSED / STRATA_PREFILL_LAYER_MAJOR set by hand win\n",
                         (long long) chunk_default, (long long) strata::kSmallCardChunkBelow,
                         pp.layer_major ? " and, from two chunks, the layer-major walk" : "", (long long) chunk);
        }
    }
    // #448: a small card in a layer split caps every stage's chunk (an RTX 3080's 512-slot cache held a
    // 32 GB card's split to 512 tokens: prompts 6.2x slower, decode the same).  Named when it bites, so the
    // regression is one log line: each stage that cannot fund the chunk CUDA0 alone would read in.
    const int64_t alone = pf_parts.size() > 1 ? scan(&pf_parts[0]) : chunk;
    // both scans left the ring override on their own last trial: put it back on the chunk that won, which
    // is what `init` lays out and what the INFO line reports
    if (chunk > 0 && o.prefill_auto && strata::prefill::Prefill::ring_bytes_enabled()) {
        // a prompt that fits 0.1.39's chunk keeps 0.1.39's ring (one chunk: the smaller ring only slowed
        // it); the byte-budget ring is for the chunks past it
        const int64_t small = old_pick(nullptr);
        strata::prefill::Prefill::set_ring_budget(
            small >= chunk ? 0 : (int) ring_room(chunk, nullptr, strata::prefill::Prefill::ring_cap_for(small)),
            small);
    }
    // #2824: the VRAM pick, priced against the host (RAM left for the page cache, the displaced experts with no RAM
    // backup, the drive): a smaller chunk / ring when the file set the prompt re-reads outgrows the page cache.
    // The RAM copy is built by now, so its bytes and the lend slots it kept are known.
    const int64_t chunk_vram = chunk;
    if (chunk > 0 && o.prefill_auto && strata::prefill::Prefill::ring_bytes_enabled()) {
        const int64_t small0 = old_pick(nullptr);
        const int64_t cap0 = strata::prefill::Prefill::ring_cap_for(small0);
        const int64_t ring0 = small0 >= chunk ? 0 : ring_room(chunk, nullptr, cap0);
        auto restore_ring = [&] { strata::prefill::Prefill::set_ring_budget((int) ring0, small0); };
        restore_ring();
        uint64_t gc_bytes = 0;
        int64_t gc_slots = 0;
        for (const PfPart& p : pf_parts) {
            gc_bytes += (uint64_t) std::max<int64_t>(0, (int64_t) p.cache->bytes());
            gc_slots += p.cache->slots();
        }
        chunk = host_plan_chunk(
            chunk, gc_bytes, gc_slots, [&](int64_t c) { return fits(c, true, nullptr); },
            [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                bytes = 0;
                slots = 0;
                for (const PfPart& p : pf_parts) {
                    const int64_t k = part_slots(p, c);
                    if (k <= 0) continue;
                    slots += k;
                    bytes += part_bytes(p, (int32_t) (p.cache->slots() - k));
                }
            },
            [&](int64_t c) { return ring_room(c, nullptr, cap0); }, restore_ring);
    }
    // the buffers stay sized for today's chunk; the plan's smaller chunk applies to prompts longer than it (planned_chunk)
    if (chunk > 0 && chunk != chunk_vram) {
        pf_plan_chunk = chunk;
        chunk = chunk_vram;
    }
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    // fit_out_rule.hpp: with the equal cut on one GPU and the request-sized tail loan, no layout above 0.1.39's chunk
    // carries a short tail, so the scan counts what those layouts carve: tail 0.  Today's chunk stays when the
    // host-aware plan planned a smaller one, when it would plan one for the larger chunk, and when the start-up
    // layout of the larger chunk (today's tail) would not keep the 128-slot floor.
    if (chunk > 0 && pf_plan_chunk == 0) {
        namespace fo = strata::prefill::fit_out;
        const fo::ScanCase sc = fit_case(chunk, pf_small_taken);   // pf_parts holds CUDA0 and every stage: one part iff stages.empty()
        if (fo::scan_tail(sc) == 0) {
            const int64_t small1 = old_pick(nullptr);   // today's tail (old_pick)
            pf_fit_tail = 0;
            int64_t c_new = fo::pick(chunk, scan(nullptr), pf_fit_tail);
            if (c_new != chunk && !fits(c_new, false, nullptr)) c_new = chunk;   // the start-up layout, today's tail
            // the RAM copy (resident modes): the larger chunk only when the copy keeps every slot of its start-up loan,
            // the largest loan any request takes at it; otherwise those experts would be read from the model file on
            // every chunk (#669).  The arena holds every expert: no region, nothing to hold.
            if (c_new != chunk &&
                !fo::region_holds(part_slots(pf_parts[0], c_new), src.complement_ready() ? src.resident_lent_slots() : -1))
                c_new = chunk;
            const int64_t cap1 = strata::prefill::Prefill::ring_cap_for(small1);
            const int64_t ring1 = small1 >= c_new ? 0 : ring_room(c_new, nullptr, cap1);
            auto restore1 = [&] { strata::prefill::Prefill::set_ring_budget((int) ring1, small1); };
            restore1();
            if (c_new != chunk) {
                uint64_t gc_bytes = 0;
                int64_t gc_slots = 0;
                for (const PfPart& p : pf_parts) {
                    gc_bytes += (uint64_t) std::max<int64_t>(0, (int64_t) p.cache->bytes());
                    gc_slots += p.cache->slots();
                }
                const int64_t planned = host_plan_chunk(
                    c_new, gc_bytes, gc_slots, [&](int64_t c) { return fits(c, true, nullptr); },
                    [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                        bytes = 0;
                        slots = 0;
                        for (const PfPart& p : pf_parts) {
                            const int64_t k = part_slots(p, c, pf_fit_tail);
                            if (k <= 0) continue;
                            slots += k;
                            bytes += part_bytes(p, (int32_t) (p.cache->slots() - k));
                        }
                    },
                    [&](int64_t c) { return ring_room(c, nullptr, cap1); }, restore1);
                if (planned != c_new) c_new = chunk;
            }
            if (c_new == chunk) {   // today's count and today's ring
                pf_fit_tail = -1;
                const int64_t small0 = old_pick(nullptr);
                strata::prefill::Prefill::set_ring_budget(
                    small0 >= chunk ? 0 : (int) ring_room(chunk, nullptr, strata::prefill::Prefill::ring_cap_for(small0)),
                    small0);
            } else {
                chunk = c_new;
                pf_fit_small = small1;
            }
        }
    }
#endif
    if (chunk > 0 && alone > chunk_vram) {
        for (size_t i = 1; i < pf_parts.size(); ++i) {
            const PfPart& p = pf_parts[i];
            if (fits_one(p, alone, o.prefill_auto)) continue;
            const int dev = p.dev < 0 ? 0 : p.dev;
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                prop.name[0] = 0;
            }
            const std::string pct =
                o.prefill_auto ? ", and lend at most " + std::to_string(kAutoLendPct) + "%" : "";
            std::fprintf(stderr, "strata serve: WARNING: prompt chunk %lld tokens, not %lld: CUDA%d (%s) "
                                 "has %lld expert-cache slots, and a %lld-token chunk borrows %lld of them "
                                 "(it must keep 128%s) - prompts read slower than on CUDA0 alone (#448)\n",
                         (long long) chunk_vram, (long long) alone, dev, prop.name,
                         (long long) p.cache->slots(), (long long) alone,
                         (long long) part_slots(p, alone), pct.c_str());
            // the helper tiers start at CUDA1 without a split (and are enabled in order)
            std::fprintf(stderr, "strata serve:   a card this small can serve as a helper expert cache "
                                 "instead of a split stage: without --layer-split, with %s "
                                 "(docs/SECOND_GPU.md)\n",
                         dev == 1 ? "--expert-cache-device1 N" : "--expert-cache-device1..3 N, in order");
        }
    }
    if (chunk > 0) {
        if (o.prefill_auto)
            // the RESOLVED ring, not the room offered: ring_slots() clamps to [16, RING_MAX] and a chunk
            // under stream_all_min() gets STAGE, and STRATA_PREFILL_RING overrides both.  This is what
            // `init` lays out, and what the INFO line reports to the Monitor tab.
        {
            std::fprintf(stderr, "strata serve: prompt chunk auto: %lld tokens, a %lld-slot ring\n",
                         (long long) chunk,
                         (long long) strata::prefill::Prefill::ring_slots_for(chunk));
            if (pf_plan_chunk > 0)
                std::fprintf(stderr, "strata serve: prompts longer than %lld tokens read in equal chunks of at most %lld "
                                     "(the host-aware plan); shorter ones in one chunk\n",
                             (long long) chunk, (long long) pf_plan_chunk);
        }
        else if (chunk != o.prefill_chunk)
            std::fprintf(stderr, "strata serve: prompt chunk %lld -> %lld tokens so its buffers fit in "
                                 "every expert cache\n", (long long) o.prefill_chunk, (long long) chunk);
        o.prefill_chunk = chunk;
        for (PfPart& p : pf_parts) {
            p.first = (int32_t) (p.cache->slots() - part_slots(p, chunk));
            p.first_now = p.first;
        }
        // #340: a split stage whose card still has room for the chunk's buffers (its cache already holds
        // every expert of its layers, so auto stopped short of its VRAM) keeps them as its own instead of
        // borrowing cache slots: nothing of it is lent, streamed during the prompt or refilled after it.
        // Room = the buffers + 1.5 GiB (the verify windows, the draft head, hipBLAS/cuBLAS workspaces made
        // after this).  Layer splits only - one GPU keeps its loan exactly as before.
        // STRATA_SPLIT_OWN_BUFFERS=0: every stage borrows (0.1.30/0.1.31).
        static const bool own_ok = [] {
            const char* v = std::getenv("STRATA_SPLIT_OWN_BUFFERS");
            return v == nullptr || v[0] != '0';
        }();
        if (pf_parts.size() > 1 && own_ok) {
            for (PfPart& p : pf_parts) {
                const strata::core::OnDevice on(p.dev);
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                const uint64_t need = strata::prefill::Prefill::bytes_needed(g, *p.ses, chunk, srcp != nullptr);
                if ((uint64_t) fb >= need + (3ull << 29)) {
                    std::fprintf(stderr, "strata serve:   CUDA%d keeps its own prompt buffers (%.2f GiB of "
                                         "%.2f GiB free): no loan\n", p.dev < 0 ? 0 : p.dev,
                                 (double) need / 1073741824.0, (double) fb / 1073741824.0);
                    p.first = -1;
                    p.first_now = -1;
                }
            }
        }
        lend_first = pf_parts[0].first;
        borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
        borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
    } else if (o.prefill_auto) {
        o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
    } else if (pf_parts.size() > 1) {
        // An explicit chunk no stage can lend in full.  main falls back to the prompt path's own buffers
        // here and so do we, rather than refusing to start - but say what every stage has, because a split
        // stage that has to allocate these on top of a cache that already filled its VRAM will not fit,
        // and `init` would otherwise report only that the buffers do not fit.
        std::fprintf(stderr, "strata serve: no stage can lend the prompt path its %lld-token buffers, so "
                             "each stage allocates its own:\n", (long long) o.prefill_chunk);
        for (const PfPart& p : pf_parts)
            std::fprintf(stderr, "strata serve:   CUDA%d has %lld slots, and a %lld-token chunk needs "
                                 "the last %lld of them\n", p.dev < 0 ? 0 : p.dev,
                         (long long) p.cache->slots(), (long long) o.prefill_chunk,
                         (long long) part_slots(p, o.prefill_chunk));
    }
} else if (o.prefill_auto && d_res == nullptr) {
    o.prefill_chunk = 1024;       // #85: no expert cache at all (a full 8 GB card): small buffers of its own
}
// pf_parts is empty when there is no VRAM expert tier (no --expert-profile, or no VRAM left for it): the alias has
// nothing to borrow then, and the verifier below stops the start with its own "--expert-profile" error.  It read
// pf_parts[0] before and ended in a SIGSEGV instead (found on p2003 with #5188's gate).
if (o.prefill_head_alias && !pf_parts.empty()) {
    for (PfPart& p : pf_parts) {
        p.first = p.cache->slots() > 1 ? 1 : -1;
        p.first_now = p.first;
    }
    lend_first = pf_parts[0].first;
    borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
    borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    static constexpr int64_t candidates[] = {2048, 1536, 1024, 512};
    for (const int64_t candidate : candidates)
        if (strata::prefill::Prefill::bytes_needed(g, ss, candidate) + (512ull << 20) <=
            free_b + borrow_bytes) {
            o.prefill_chunk = candidate;
            break;
        }
    std::fprintf(stderr, "strata serve: prompt chunk head alias: %lld tokens with %lld MiB borrowed and "
                         "%lld MiB free\n",
                 (long long) o.prefill_chunk, (long long) (borrow_bytes >> 20), (long long) (free_b >> 20));
}
}

}  // namespace strata::program::generate_internal
