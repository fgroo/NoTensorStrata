// primitives/moe/async_expert_dma/ttm_pin_planner.hpp - Fixed-headroom TTM host-pinning planner & DMA run coalescer.
//
// Pure C++20 host header (zero HIP/CUDA runtime dependencies in core planning math) in
// namespace strata::primitives::async_expert_dma:
//   - Computes pin_budget = min(host_avail - host_keep, ttm_limit - soft_reserve - hard_stage_reserve)
//     avoiding coarse 0.85x TTM haircuts while preserving staging/handshake headroom.
//   - Admits experts by strict tier & priority:
//       Tier 0: non-resident experts (highest priority; prevents pageable H2D bottlenecks)
//       Tier 1: lendable-tail experts (VRAM-resident slots that may be evicted back to host)
//       Tier 2: permanently VRAM-resident experts (SKIPPED by default so hot experts never duplicate RAM)
//   - Sorts all admitted pinned experts by (layer, expert_id) and assigns aligned offsets in h_pin
//     to maximize contiguous physical H2D transfer spans.
//   - Coalesces adjacent (src, dst) transfers of matching pinning class into single large DMA spans.
//   - Reads Linux TTM pages_limit from sysfs without platform-specific external dependencies.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::primitives::async_expert_dma {

inline constexpr uint64_t kDefaultSoftReserveBytes = 2ull << 30;        // 2 GiB TTM soft reserve
inline constexpr uint64_t kDefaultHardStageReserveBytes = 384ull << 20; // 384 MiB hard staging/handshake reserve
inline constexpr uint64_t kDefaultHostKeepBytes = 2ull << 30;           // 2 GiB OS headroom
inline constexpr uint64_t kDefaultLayerAlignBytes = 4096ull;            // 4 KiB page alignment in h_pin

/// Pure POD configuration for host pinned-memory planning.
struct PinPlanConfig {
    uint64_t host_avail_bytes = 0;                                // Available host RAM (0 = ignore host RAM cap)
    uint64_t host_keep_bytes = kDefaultHostKeepBytes;             // RAM reserved for OS & host runtime
    uint64_t ttm_limit_bytes = 0;                                 // TTM/driver pin ceiling (0 = ignore TTM cap)
    uint64_t soft_reserve_bytes = kDefaultSoftReserveBytes;       // Soft headroom released after arena placement
    uint64_t hard_stage_reserve_bytes = kDefaultHardStageReserveBytes; // Hard reserve for staging/doorbell buffers
    uint64_t layer_align_bytes = kDefaultLayerAlignBytes;         // Alignment for offsets inside h_pin
    bool pin_vram_residents = false;                              // False: never duplicate permanent VRAM hot slots
    bool want_direct_mapped = false;                              // True: request direct-mapped host allocation path
};

/// Input descriptor for one MoE expert weight blob.
struct ExpertPinInput {
    int32_t layer = 0;
    int32_t expert_id = 0;
    uint64_t bytes = 0;
    uint32_t priority = 0;          // Higher priority is admitted earlier within its tier
    bool is_vram_resident = false;  // True when the expert resides in VRAM
    bool is_lendable_tail = false;  // True when a VRAM-resident slot may be lent/evicted and needs host backup
};

/// Final host placement chosen by plan_expert_pinning().
enum class ExpertPlacement : uint8_t {
    SkippedVramResident = 0, // Permanently VRAM-resident; no host copy required
    PinnedHost = 1,          // Placed inside page-locked h_pin arena at pinned_offset
    PageableHost = 2,        // Exceeded pin budget; falls back to pageable host RAM + staging ring
};

/// Output placement record for one expert.
struct ExpertPinAssignment {
    int32_t layer = 0;
    int32_t expert_id = 0;
    uint64_t bytes = 0;
    uint64_t pinned_offset = 0; // Byte offset inside h_pin (valid iff placement == PinnedHost)
    uint32_t original_index = 0;
    ExpertPlacement placement = ExpertPlacement::PageableHost;
    bool is_lendable_tail = false;
};

/// Complete plan returned by plan_expert_pinning().
struct PinPlanResult {
    uint64_t pin_budget_bytes = 0;
    uint64_t pinned_bytes = 0;                // Sum of raw expert payload bytes admitted to h_pin
    uint64_t pinned_arena_bytes = 0;          // Total aligned byte span needed for h_pin
    uint64_t pageable_bytes = 0;              // Sum of payload bytes relegated to pageable host memory
    uint64_t skipped_vram_resident_bytes = 0; // Sum of permanent VRAM-resident bytes skipped from host RAM
    uint32_t pinned_count = 0;
    uint32_t pageable_count = 0;
    uint32_t skipped_vram_resident_count = 0;
    uint32_t non_resident_pageable_count = 0; // Non-resident experts forced to pageable (target: 0)
    bool use_mapped_alloc = false;            // Echoes cfg.want_direct_mapped for allocator wiring
    std::vector<ExpertPinAssignment> pinned_order; // Admitted pinned experts sorted by (layer, expert_id)
    std::vector<ExpertPinAssignment> assignments;  // Indexed by original input order [0, count)
};

/// Single expert or slice H2D transfer item for run coalescing.
struct TransferItem {
    uint64_t src_addr = 0;  // Source address or byte offset
    uint64_t dst_addr = 0;  // Destination address or byte offset
    uint64_t bytes = 0;     // Transfer size in bytes
    uint32_t tag = 0;       // Caller-defined tag (e.g. expert or ring slot id)
    bool is_pinned = true;  // True for page-locked source, false for pageable/staged source
};

/// Contiguous merged H2D transfer span produced by coalesce_contiguous_runs().
struct CoalescedDmaRun {
    uint64_t src_addr = 0;
    uint64_t dst_addr = 0;
    uint64_t bytes = 0;
    uint32_t first_item = 0; // Index of first item in the input sequence
    uint32_t item_count = 0; // Number of consecutive items merged into this run
    bool is_pinned = true;
};

namespace detail {

inline uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return a > kMax - b ? kMax : a + b;
}

inline uint64_t saturating_sub_u64(uint64_t a, uint64_t b) noexcept {
    return a > b ? (a - b) : 0ull;
}

inline uint64_t sanitize_alignment(uint64_t align) noexcept {
    return align == 0ull ? 1ull : align;
}

inline uint64_t align_up_u64(uint64_t value, uint64_t align) noexcept {
    const uint64_t a = sanitize_alignment(align);
    if (value == 0ull || a <= 1ull) return value;
    const uint64_t rem = value % a;
    if (rem == 0ull) return value;
    return saturating_add_u64(value, a - rem);
}

inline uint8_t admission_tier(const ExpertPinInput& in) noexcept {
    // Tier 0: non-resident experts MUST be pinned first to prevent pageable H2D stalls.
    // Tier 1: lendable-tail experts (VRAM-resident slots that can be lent out) come next.
    // Tier 2: permanent VRAM-resident experts (only reached when cfg.pin_vram_residents == true).
    if (!in.is_vram_resident) return 0u;
    if (in.is_lendable_tail) return 1u;
    return 2u;
}

}  // namespace detail

/// Compute the usable host pin budget from available host RAM and TTM ceiling with fixed headroom reserves.
/// Returns 0 when neither host_avail_bytes nor ttm_limit_bytes is positive.
inline uint64_t compute_pin_budget_bytes(const PinPlanConfig& cfg) noexcept {
    const bool has_host = cfg.host_avail_bytes > 0ull;
    const bool has_ttm = cfg.ttm_limit_bytes > 0ull;
    if (!has_host && !has_ttm) return 0ull;

    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t host_cap = has_host ? detail::saturating_sub_u64(cfg.host_avail_bytes, cfg.host_keep_bytes) : kMax;
    const uint64_t ttm_reserve = detail::saturating_add_u64(cfg.soft_reserve_bytes, cfg.hard_stage_reserve_bytes);
    const uint64_t ttm_cap = has_ttm ? detail::saturating_sub_u64(cfg.ttm_limit_bytes, ttm_reserve) : kMax;
    return host_cap < ttm_cap ? host_cap : ttm_cap;
}

/// Plan pinned vs. pageable vs. skipped host placement for an array of MoE experts.
///
/// Guarantees:
///   1. Permanently VRAM-resident hot experts (is_vram_resident && !is_lendable_tail) are skipped when
///      cfg.pin_vram_residents == false, avoiding duplicate host RAM allocation.
///   2. Admission strictly prioritizes non-resident experts before lendable-tail experts, then higher priority,
///      breaking ties deterministically by (layer, expert_id, original_index).
///   3. All admitted pinned experts are re-ordered by (layer, expert_id) and given aligned, monotonically
///      increasing offsets inside h_pin with total pinned_arena_bytes <= pin_budget_bytes.
inline PinPlanResult plan_expert_pinning(const PinPlanConfig& cfg,
                                         const ExpertPinInput* experts,
                                         size_t count) {
    PinPlanResult out{};
    out.pin_budget_bytes = compute_pin_budget_bytes(cfg);
    out.use_mapped_alloc = cfg.want_direct_mapped;
    out.assignments.resize(count);

    const uint64_t align = detail::sanitize_alignment(cfg.layer_align_bytes);

    std::vector<uint32_t> candidates;
    candidates.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        const ExpertPinInput& in = experts[i];
        ExpertPinAssignment& dst = out.assignments[i];
        dst.layer = in.layer;
        dst.expert_id = in.expert_id;
        dst.bytes = in.bytes;
        dst.pinned_offset = 0ull;
        dst.original_index = static_cast<uint32_t>(i);
        dst.is_lendable_tail = in.is_lendable_tail;

        const bool is_permanent_vram = in.is_vram_resident && !in.is_lendable_tail;
        if (is_permanent_vram && !cfg.pin_vram_residents) {
            dst.placement = ExpertPlacement::SkippedVramResident;
            out.skipped_vram_resident_bytes += in.bytes;
            ++out.skipped_vram_resident_count;
            continue;
        }
        dst.placement = ExpertPlacement::PageableHost;
        candidates.push_back(static_cast<uint32_t>(i));
    }

    // Order candidates by admission tier ASC, priority DESC, then deterministic (layer, expert_id, index).
    std::sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
        const ExpertPinInput& ea = experts[a];
        const ExpertPinInput& eb = experts[b];
        const uint8_t ta = detail::admission_tier(ea);
        const uint8_t tb = detail::admission_tier(eb);
        if (ta != tb) return ta < tb;
        if (ea.priority != eb.priority) return ea.priority > eb.priority;
        if (ea.layer != eb.layer) return ea.layer < eb.layer;
        if (ea.expert_id != eb.expert_id) return ea.expert_id < eb.expert_id;
        return a < b;
    });

    // Order-invariant admission: reserving align_up(bytes, align) per expert ensures that re-sorting
    // admitted experts by (layer, expert_id) keeps total arena footprint identical and <= pin_budget_bytes.
    std::vector<uint32_t> admitted;
    admitted.reserve(candidates.size());
    uint64_t reserved_arena = 0ull;

    for (uint32_t idx : candidates) {
        const ExpertPinInput& in = experts[idx];
        const uint64_t foot = detail::align_up_u64(in.bytes, align);
        if (foot <= out.pin_budget_bytes && reserved_arena <= out.pin_budget_bytes - foot) {
            reserved_arena += foot;
            out.assignments[idx].placement = ExpertPlacement::PinnedHost;
            out.pinned_bytes += in.bytes;
            ++out.pinned_count;
            admitted.push_back(idx);
        } else {
            out.assignments[idx].placement = ExpertPlacement::PageableHost;
            out.pageable_bytes += in.bytes;
            ++out.pageable_count;
            if (!in.is_vram_resident) ++out.non_resident_pageable_count;
        }
    }

    // Re-sort admitted pinned experts by (layer, expert_id) to maximize contiguous physical H2D runs.
    std::sort(admitted.begin(), admitted.end(), [&](uint32_t a, uint32_t b) {
        const ExpertPinInput& ea = experts[a];
        const ExpertPinInput& eb = experts[b];
        if (ea.layer != eb.layer) return ea.layer < eb.layer;
        if (ea.expert_id != eb.expert_id) return ea.expert_id < eb.expert_id;
        return a < b;
    });

    out.pinned_order.reserve(admitted.size());
    uint64_t cursor = 0ull;
    for (uint32_t idx : admitted) {
        ExpertPinAssignment& a = out.assignments[idx];
        a.pinned_offset = cursor;
        cursor += detail::align_up_u64(a.bytes, align);
        out.pinned_order.push_back(a);
    }
    out.pinned_arena_bytes = cursor;
    return out;
}

/// Convenience overload accepting std::vector<ExpertPinInput>.
inline PinPlanResult plan_expert_pinning(const PinPlanConfig& cfg,
                                         const std::vector<ExpertPinInput>& experts) {
    return plan_expert_pinning(cfg, experts.data(), experts.size());
}

/// Merge adjacent (src_addr, dst_addr) transfers of the same pinning class into contiguous DMA runs.
/// When max_run_bytes > 0, no emitted run exceeds max_run_bytes (unless a single item is larger).
inline std::vector<CoalescedDmaRun> coalesce_contiguous_runs(const TransferItem* items,
                                                             size_t count,
                                                             uint64_t max_run_bytes = 0ull) {
    std::vector<CoalescedDmaRun> runs;
    if (items == nullptr || count == 0u) return runs;
    runs.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        const TransferItem& it = items[i];
        if (it.bytes == 0ull) continue;

        if (!runs.empty()) {
            CoalescedDmaRun& back = runs.back();
            const bool same_pin_class = (back.is_pinned == it.is_pinned);
            const bool contiguous_src = (detail::saturating_add_u64(back.src_addr, back.bytes) == it.src_addr);
            const bool contiguous_dst = (detail::saturating_add_u64(back.dst_addr, back.bytes) == it.dst_addr);
            const bool contiguous_idx = (back.first_item + back.item_count == static_cast<uint32_t>(i));
            const bool fits_cap = (max_run_bytes == 0ull) ||
                                  (it.bytes <= max_run_bytes && back.bytes <= max_run_bytes - it.bytes);
            if (same_pin_class && contiguous_src && contiguous_dst && contiguous_idx && fits_cap) {
                back.bytes += it.bytes;
                ++back.item_count;
                continue;
            }
        }

        CoalescedDmaRun run{};
        run.src_addr = it.src_addr;
        run.dst_addr = it.dst_addr;
        run.bytes = it.bytes;
        run.first_item = static_cast<uint32_t>(i);
        run.item_count = 1u;
        run.is_pinned = it.is_pinned;
        runs.push_back(run);
    }
    return runs;
}

/// Convenience overload accepting std::vector<TransferItem>.
inline std::vector<CoalescedDmaRun> coalesce_contiguous_runs(const std::vector<TransferItem>& items,
                                                             uint64_t max_run_bytes = 0ull) {
    return coalesce_contiguous_runs(items.data(), items.size(), max_run_bytes);
}

/// Read the Linux TTM page-lock ceiling from /sys/module/ttm/parameters/pages_limit (pages * page_size).
/// Returns 0 on non-Linux hosts, when the sysfs node is absent/unreadable, or when the value is <= 0.
inline uint64_t read_linux_ttm_limit_bytes(const char* sysfs_path = "/sys/module/ttm/parameters/pages_limit") noexcept {
#if defined(__linux__)
    if (sysfs_path == nullptr || sysfs_path[0] == '\0') return 0ull;
    std::FILE* fp = std::fopen(sysfs_path, "r");
    if (fp == nullptr) return 0ull;
    unsigned long long pages = 0ull;
    const int parsed = std::fscanf(fp, "%llu", &pages);
    std::fclose(fp);
    if (parsed != 1 || pages == 0ull) return 0ull;

    const long ps = ::sysconf(_SC_PAGESIZE);
    const uint64_t page_size = (ps > 0) ? static_cast<uint64_t>(ps) : 4096ull;
    if (pages > std::numeric_limits<uint64_t>::max() / page_size) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(pages) * page_size;
#else
    (void) sysfs_path;
    return 0ull;
#endif
}

}  // namespace strata::primitives::async_expert_dma
