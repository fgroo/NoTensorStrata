// primitives/moe/async_expert_dma/async_dma_test.cpp - Exhaustive 0-GPU host unit tests.
#include "coherent_doorbell.cuh"
#include "staged_h2d_ring.hpp"
#include "ttm_pin_planner.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

namespace dma = strata::primitives::async_expert_dma;

// Global allocation counter to prove ClassifyScratch hot paths perform zero heap allocations.
static std::atomic<uint64_t> g_heap_allocs{0u};

__attribute__((noinline)) void* operator new(std::size_t sz) {
    g_heap_allocs.fetch_add(1u, std::memory_order_relaxed);
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {

int g_tests_passed = 0;

#define CHECK(cond)                                                                                       \
    do {                                                                                                  \
        if (!(cond)) {                                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                        \
            std::abort();                                                                                 \
        }                                                                                                 \
    } while (0)

// 1. 44 GiB TTM with 14,336 x 3.1875 MiB experts & 2,627 VRAM hot slots.
void test_ttm_44gib_plan_and_ordering(const char* synthetic_sysfs_path) {
    constexpr uint32_t kLayers = 56u, kExpertsPerLayer = 256u;
    constexpr uint32_t kTotalExperts = kLayers * kExpertsPerLayer; // 14,336
    constexpr uint64_t kExpertBytes = 3342336ull;                  // 3.1875 MiB (4 KiB aligned)
    constexpr uint32_t kHotSlots = 2627u;

    std::vector<dma::ExpertPinInput> inputs;
    inputs.reserve(kTotalExperts);
    uint32_t hot_assigned = 0u;
    for (int32_t l = static_cast<int32_t>(kLayers) - 1; l >= 0; --l) {
        for (int32_t e = static_cast<int32_t>(kExpertsPerLayer) - 1; e >= 0; --e) {
            const bool is_hot = (hot_assigned < kHotSlots) && ((e % 5) == 0);
            if (is_hot) ++hot_assigned;
            inputs.push_back({l, e, kExpertBytes, static_cast<uint32_t>((l * 13 + e * 7) % 1024), is_hot, false});
        }
    }
    CHECK(hot_assigned == kHotSlots);

    dma::PinPlanConfig cfg{};
    cfg.host_avail_bytes = 64ull << 30;
    cfg.host_keep_bytes = 2ull << 30;
    cfg.ttm_limit_bytes = 44ull << 30;
    cfg.soft_reserve_bytes = 2ull << 30;
    cfg.hard_stage_reserve_bytes = 384ull << 20;
    cfg.layer_align_bytes = 4096ull;
    cfg.pin_vram_residents = false;
    cfg.want_direct_mapped = true;

    const dma::PinPlanResult plan = dma::plan_expert_pinning(cfg, inputs);

    // Budget: 44 GiB - 2 GiB - 384 MiB = 41.625 GiB (strictly > old 0.85x = 37.4 GiB).
    const uint64_t expected_budget = (44ull << 30) - (2ull << 30) - (384ull << 20);
    const uint64_t legacy_85_pct = static_cast<uint64_t>(static_cast<double>(44ull << 30) * 0.85);
    CHECK(plan.pin_budget_bytes == expected_budget);
    CHECK(plan.pin_budget_bytes > legacy_85_pct + (4ull << 30));
    CHECK(plan.use_mapped_alloc == true);

    // Zero pageable non-resident experts; >= 6 GiB (~8.18 GiB) RSS saved vs duplicating residents.
    CHECK(plan.non_resident_pageable_count == 0u && plan.pageable_count == 0u && plan.pageable_bytes == 0ull);
    CHECK(plan.skipped_vram_resident_count == kHotSlots);
    CHECK(plan.skipped_vram_resident_bytes == static_cast<uint64_t>(kHotSlots) * kExpertBytes);
    CHECK(plan.skipped_vram_resident_bytes >= (6ull << 30));

    // All 11,709 non-resident experts pinned & strictly sorted by (layer, expert_id).
    const uint32_t expected_pinned = kTotalExperts - kHotSlots;
    CHECK(plan.pinned_count == expected_pinned && plan.pinned_order.size() == expected_pinned);
    CHECK(plan.pinned_arena_bytes <= plan.pin_budget_bytes);
    CHECK(plan.pinned_bytes == static_cast<uint64_t>(expected_pinned) * kExpertBytes);

    for (size_t i = 0; i < plan.pinned_order.size(); ++i) {
        const auto& a = plan.pinned_order[i];
        CHECK(a.placement == dma::ExpertPlacement::PinnedHost && (a.pinned_offset % cfg.layer_align_bytes) == 0ull);
        if (i > 0) {
            const auto& p = plan.pinned_order[i - 1];
            CHECK((p.layer < a.layer) || (p.layer == a.layer && p.expert_id < a.expert_id));
            CHECK(a.pinned_offset == p.pinned_offset + p.bytes);
        }
    }

    // Tight budget: non-resident admitted before lendable tail, permanent VRAM resident skipped.
    std::vector<dma::ExpertPinInput> tight = {
        {0, 0, 4096ull, 999u, true, true},
        {0, 1, 4096ull, 1u, false, false},
        {0, 2, 4096ull, 500u, true, false},
    };
    dma::PinPlanConfig tcfg{};
    tcfg.ttm_limit_bytes = 4096ull;
    tcfg.soft_reserve_bytes = 0ull;
    tcfg.hard_stage_reserve_bytes = 0ull;
    const dma::PinPlanResult tplan = dma::plan_expert_pinning(tcfg, tight);
    CHECK(tplan.assignments[0].placement == dma::ExpertPlacement::PageableHost);
    CHECK(tplan.assignments[1].placement == dma::ExpertPlacement::PinnedHost);
    CHECK(tplan.assignments[2].placement == dma::ExpertPlacement::SkippedVramResident);
    CHECK(tplan.non_resident_pageable_count == 0u);

    CHECK(dma::read_linux_ttm_limit_bytes("/nonexistent_strata_ttm_probe_path") == 0ull);
    if (synthetic_sysfs_path != nullptr && synthetic_sysfs_path[0] != '\0') {
        const uint64_t lim = dma::read_linux_ttm_limit_bytes(synthetic_sysfs_path);
        CHECK(lim == (44ull << 30));
    }
    ++g_tests_passed;
}

// 2. coalesce_contiguous_runs: 96 contiguous -> 1 run; mixed pinned + 2 pageable -> exact minimal runs.
void test_coalesce_contiguous_runs() {
    constexpr uint64_t kBlob = 3342336ull, kSrcBase = 0x100000000ull, kDstBase = 0x200000000ull;

    std::vector<dma::TransferItem> all_pinned;
    all_pinned.reserve(96u);
    for (uint32_t i = 0u; i < 96u; ++i) {
        all_pinned.push_back({kSrcBase + i * kBlob, kDstBase + i * kBlob, kBlob, i, true});
    }
    const auto r1 = dma::coalesce_contiguous_runs(all_pinned);
    CHECK(r1.size() == 1u && r1[0].bytes == 96ull * kBlob && r1[0].item_count == 96u && r1[0].is_pinned);

    // 2 pageable experts at indices 17 and 73 -> exactly 5 minimal runs.
    auto mixed = all_pinned;
    mixed[17].is_pinned = false;
    mixed[17].src_addr = 0x500000000ull;
    mixed[73].is_pinned = false;
    mixed[73].src_addr = 0x600000000ull;
    const auto r5 = dma::coalesce_contiguous_runs(mixed);
    CHECK(r5.size() == 5u);
    CHECK(r5[0].item_count == 17u && r5[0].is_pinned);
    CHECK(r5[1].item_count == 1u && !r5[1].is_pinned);
    CHECK(r5[2].item_count == 55u && r5[2].is_pinned);
    CHECK(r5[3].item_count == 1u && !r5[3].is_pinned);
    CHECK(r5[4].item_count == 22u && r5[4].is_pinned);

    // Boundary pageable items (0, 95) -> 3 runs; max_run_bytes splits 96 into 3 x 32.
    auto ends = all_pinned;
    ends[0].is_pinned = false;
    ends[95].is_pinned = false;
    const auto r3 = dma::coalesce_contiguous_runs(ends);
    CHECK(r3.size() == 3u && r3[1].item_count == 94u && r3[1].is_pinned);
    const auto rcap = dma::coalesce_contiguous_runs(all_pinned, 32ull * kBlob);
    CHECK(rcap.size() == 3u && rcap[0].item_count == 32u && rcap[2].item_count == 32u);
    ++g_tests_passed;
}

// 3. StagerQueue & CrossLayerRingScheduler multi-thread stress test.
void test_stager_and_cross_layer_ring_stress() {
    constexpr size_t kBlobBytes = 256u;
    dma::StagerQueue stager;
    CHECK(stager.init({16, 4, 4, kBlobBytes, true}));

    constexpr int32_t kGenJobs = 96;
    std::vector<uint8_t> src_backing(static_cast<size_t>(kGenJobs) * kBlobBytes, 0u);
    for (int32_t g = 0; g < 8; ++g) {
        std::vector<dma::StagerJob> jobs(static_cast<size_t>(kGenJobs));
        for (int32_t j = 0; j < kGenJobs; ++j) {
            uint8_t* p = src_backing.data() + static_cast<size_t>(j) * kBlobBytes;
            std::memset(p, static_cast<uint8_t>((g * 31 + j) & 0xFF), kBlobBytes);
            jobs[static_cast<size_t>(j)] = {p, kBlobBytes, g, j, nullptr};
        }
        stager.start(std::move(jobs));
        for (int32_t j = 0; j < kGenJobs; ++j) {
            if ((j % 11) == 3) {
                stager.skip(j);
                stager.pass(j + 1);
                continue;
            }
            const uint8_t* staged = stager.wait(j);
            const uint8_t expected = static_cast<uint8_t>((g * 31 + j) & 0xFF);
            CHECK(staged[0] == expected && staged[kBlobBytes - 1] == expected);
            stager.issued_one(j);
        }
        stager.finish();
        CHECK(!stager.has_error());
    }

    constexpr int32_t kLayers = 4, kPerLayer = 64, kTotal = kLayers * kPerLayer, kVramSlots = 48, kGroup = 16;
    std::vector<uint8_t> pinned_host(static_cast<size_t>(kTotal) * kBlobBytes, 0u);
    std::vector<uint8_t> pageable_host(static_cast<size_t>(kTotal) * kBlobBytes, 0u);
    std::vector<uint8_t> vram_ring(static_cast<size_t>(kVramSlots) * kBlobBytes, 0u);
    std::vector<dma::RingExpertItem> ring_items;
    std::vector<dma::StagerJob> stage_jobs;
    ring_items.reserve(static_cast<size_t>(kTotal));

    for (int32_t l = 0; l < kLayers; ++l) {
        for (int32_t e = 0; e < kPerLayer; ++e) {
            const size_t flat = static_cast<size_t>(l * kPerLayer + e);
            const uint8_t sig = static_cast<uint8_t>((l * 53 + e * 3 + 7) & 0xFF);
            if (e == 5 || e == 37) {
                uint8_t* pg = pageable_host.data() + flat * kBlobBytes;
                std::memset(pg, sig, kBlobBytes);
                ring_items.push_back({l, e, 0ull, kBlobBytes, static_cast<int32_t>(stage_jobs.size()), false});
                stage_jobs.push_back({pg, kBlobBytes, l, e, nullptr});
            } else {
                uint8_t* pn = pinned_host.data() + flat * kBlobBytes;
                std::memset(pn, sig, kBlobBytes);
                ring_items.push_back({l, e, reinterpret_cast<uint64_t>(pn), kBlobBytes, -1, true});
            }
        }
    }
    stager.start(std::move(stage_jobs));

    struct SimBackend {
        std::vector<std::pair<int32_t, int32_t>> delivered;
        int32_t last_copy_ev = -1, last_rel_ev = -1;
    } sim;

    dma::DmaOps ops{};
    ops.ctx = &sim;
    ops.copy_async = [](void*, uint64_t dst, uint64_t src, uint64_t bytes, bool) -> bool {
        std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), static_cast<size_t>(bytes));
        return true;
    };
    ops.copy_batch_async = [](void*, const dma::CoalescedDmaRun* runs, size_t n) -> bool {
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(reinterpret_cast<void*>(runs[i].dst_addr),
                        reinterpret_cast<const void*>(runs[i].src_addr),
                        static_cast<size_t>(runs[i].bytes));
        }
        return true;
    };
    ops.record_copy_event = [](void* c, int32_t ev) { static_cast<SimBackend*>(c)->last_copy_ev = ev; };
    ops.wait_copy_event = [](void* c, int32_t ev) { CHECK(ev <= static_cast<SimBackend*>(c)->last_copy_ev); };
    ops.record_release_event = [](void* c, int32_t ev) { static_cast<SimBackend*>(c)->last_rel_ev = ev; };
    ops.wait_release_event = [](void* c, int32_t ev) { CHECK(ev <= static_cast<SimBackend*>(c)->last_rel_ev); };
    ops.on_compute_group = [](void* c, const dma::ComputeGroupDesc& g) -> bool {
        auto* s = static_cast<SimBackend*>(c);
        CHECK(g.count > 0u && g.count <= 16u);
        for (uint32_t i = 0u; i < g.count; ++i) {
            const uint8_t expected = static_cast<uint8_t>((g.layer * 53 + g.expert_ids[i] * 3 + 7) & 0xFF);
            const auto* ptr = reinterpret_cast<const uint8_t*>(g.dst_addrs[i]);
            CHECK(ptr[0] == expected && ptr[kBlobBytes - 1] == expected);
            s->delivered.emplace_back(g.layer, g.expert_ids[i]);
        }
        return true;
    };

    dma::RingSchedulerConfig rcfg{kVramSlots, kGroup, 4, kBlobBytes, reinterpret_cast<uint64_t>(vram_ring.data()), 0ull, true};
    dma::CrossLayerRingScheduler sched(rcfg);
    CHECK(sched.run(ring_items.data(), ring_items.size(), ops, &stager));
    stager.finish();
    stager.shutdown();

    CHECK(sim.delivered.size() == static_cast<size_t>(kTotal));
    for (int32_t l = 0; l < kLayers; ++l) {
        for (int32_t e = 0; e < kPerLayer; ++e) {
            const auto got = sim.delivered[static_cast<size_t>(l * kPerLayer + e)];
            CHECK(got.first == l && got.second == e);
        }
    }
    const auto& st = sched.stats();
    CHECK(st.total_experts == static_cast<uint64_t>(kTotal) && st.total_groups == static_cast<uint64_t>(kTotal / kGroup));
    CHECK(st.release_events_recorded == st.total_groups && st.cross_layer_transitions == static_cast<uint64_t>(kLayers - 1));
    CHECK(st.deduped_release_waits > 0u && st.total_coalesced_runs < st.total_experts && st.stager_waits == 8u);
    ++g_tests_passed;
}

// 4. PromoPolicy, ClassifyScratch zero-alloc determinism, and DoorbellWatchdog.
void test_promo_policy_classifier_and_watchdog() {
    CHECK(dma::promo_policy_from_env_str(nullptr) == dma::PromoPolicy::DeterministicWait);
    CHECK(dma::promo_policy_from_env_str("0") == dma::PromoPolicy::DeterministicWait);
    CHECK(dma::promo_policy_from_env_str("1") == dma::PromoPolicy::AsyncPoll);
    CHECK(dma::promo_should_wait_copy(dma::PromoPolicy::DeterministicWait));
    CHECK(!dma::promo_should_wait_copy(dma::PromoPolicy::AsyncPoll));
    CHECK(dma::promo_slot_usable_now(dma::PromoPolicy::DeterministicWait, false));
    CHECK(!dma::promo_slot_usable_now(dma::PromoPolicy::AsyncPoll, false));
    CHECK(dma::promo_slot_usable_now(dma::PromoPolicy::AsyncPoll, true));

    dma::ClassifyScratch scratch;
    scratch.init(128u, 16u, 8u);

    std::vector<int32_t> res_slot(128u, -1);
    std::vector<uint8_t> copy_done(16u, 1u);
    std::vector<uint32_t> hits(128u, 0u);
    res_slot[3] = 0;
    res_slot[7] = 1;
    copy_done[1] = 0u;
    hits[42] = 5u;
    hits[99] = 1u;
    const int32_t routed[5] = {3, 7, 42, 42, 99};
    const uint32_t scores[4] = {10u, 2u, 5u, 20u};
    const uint8_t pinned[4] = {0u, 0u, 0u, 1u};
    const uint8_t done4[4] = {1u, 0u, 1u, 1u};

    // Prove ZERO heap allocations during hot classify() + pick_victim() calls.
    const uint64_t allocs_before = g_heap_allocs.load(std::memory_order_relaxed);
    const auto r_det = scratch.classify(
        routed, 5u, res_slot.data(), copy_done.data(), hits.data(), 4u, dma::PromoPolicy::DeterministicWait);
    const auto r_async = scratch.classify(
        routed, 5u, res_slot.data(), copy_done.data(), hits.data(), 4u, dma::PromoPolicy::AsyncPoll);
    scratch.reset_clock_hand();
    const int32_t v_det = scratch.pick_victim(4u, scores, pinned, done4, dma::PromoPolicy::DeterministicWait, 4u);
    scratch.reset_clock_hand();
    const int32_t v_async = scratch.pick_victim(4u, scores, pinned, done4, dma::PromoPolicy::AsyncPoll, 4u);
    const uint64_t allocs_after = g_heap_allocs.load(std::memory_order_relaxed);

    CHECK(allocs_after == allocs_before);
    CHECK(r_det.hit_count == 2u && r_det.miss_count == 2u && r_det.promote_count == 1u && r_det.touched_count == 4u);
    CHECK(r_async.hit_count == 1u && r_async.miss_count == 3u && r_async.promote_count == 1u);
    CHECK(v_det == 1 && v_async == 2);

    uint32_t f0 = 0u, f1 = 2u, f2 = 0u;
    dma::DoorbellWatchdog::raise_flag_monotonic(&f1, 1u);
    CHECK(f1 == 2u);
    dma::DoorbellWatchdog::raise_flag_monotonic(&f1, 5u);
    CHECK(f1 == 5u);

    dma::DoorbellWatchdog wd;
    CHECK(wd.register_flag(&f0) && wd.register_flag(&f1) && wd.register_flag(&f2));
    bool drain_called = false;
    wd.set_drain_callback([](void* ctx, int32_t ms) -> bool { *static_cast<bool*>(ctx) = (ms == 1234); return true; }, &drain_called);
    {
        dma::WatchdogGuard guard(&wd, 1234);
    }
    CHECK(wd.released() && drain_called);
    CHECK(f0 == dma::kDoorbellReleaseSentinel && f1 == dma::kDoorbellReleaseSentinel && f2 == dma::kDoorbellReleaseSentinel);
    ++g_tests_passed;
}

// 5. StagerQueue guards: start() on an active run (finish-first), 16-bit job-count limit, monotonic watermark.
void test_stager_start_guard_job_limit_and_watermark() {
    constexpr int32_t kJobs = 96;
    constexpr size_t kBlob = 256u;
    const auto make_backing = [&](int32_t gen) {
        std::vector<uint8_t> backing(static_cast<size_t>(kJobs) * kBlob, 0u);
        for (int32_t j = 0; j < kJobs; ++j) {
            std::memset(backing.data() + static_cast<size_t>(j) * kBlob, static_cast<uint8_t>((gen * 41 + j) & 0xFF), kBlob);
        }
        return backing;
    };
    const auto make_jobs = [&](const std::vector<uint8_t>& backing, int32_t gen) {
        std::vector<dma::StagerJob> jobs(static_cast<size_t>(kJobs));
        for (int32_t j = 0; j < kJobs; ++j) {
            jobs[static_cast<size_t>(j)] = {backing.data() + static_cast<size_t>(j) * kBlob, kBlob, gen, j, nullptr};
        }
        return jobs;
    };
    const auto verify = [&](const uint8_t* staged, int32_t gen, int32_t j) {
        const uint8_t expected = static_cast<uint8_t>((gen * 41 + j) & 0xFF);
        for (size_t b = 0; b < kBlob; ++b) CHECK(staged[b] == expected);
    };
    // Per-generation backing buffers, all filled before any worker runs (no reader/writer overlap).
    const auto backing0 = make_backing(0), backing1 = make_backing(1), backing2 = make_backing(2);

    dma::StagerQueue stager;
    CHECK(stager.init({16, 1, 2, kBlob, true}));  // ring 16: workers stall on the issued watermark

    // (i) start() on an active run: the guard quiesces the run with finish() first (documented choice),
    // never throws and never hangs. The gen-0 results the consumer already received were verified intact
    // (every byte, before issuing) above the restart; the restart must not leak gen-0 data into gen 1.
    stager.start(make_jobs(backing0, 0));
    CHECK(stager.run_active() && stager.issued_watermark() == 0);
    for (int32_t j = 0; j < 32; ++j) {
        const uint8_t* staged = stager.wait(j);
        verify(staged, 0, j);
        stager.issued_one(j);
    }
    CHECK(stager.run_active());  // jobs still unclaimed, workers parked on the watermark
    bool threw = false;
    try {
        stager.start(make_jobs(backing1, 1));
    } catch (const std::exception& e) {
        threw = true;
        std::fprintf(stderr, "unexpected start() exception: %s\n", e.what());
    }
    CHECK(!threw && !stager.has_error());
    for (int32_t j = 0; j < kJobs; ++j) {
        const uint8_t* staged = stager.wait(j);
        verify(staged, 1, j);
        stager.issued_one(j);
    }
    stager.finish();
    CHECK(!stager.run_active() && !stager.has_error());

    // (ii) The 16-bit head_ count field: exactly 65,535 jobs is accepted and completes; 65,536 throws
    // std::invalid_argument instead of encoding 0 and parking wait() forever. Smallest job (0 bytes),
    // ring 256 so the workers run ahead without watermark stalls.
    dma::StagerQueue wide;
    CHECK(wide.init({256, 4, 2, kBlob, true}));
    constexpr int32_t kMaxJobs = static_cast<int32_t>(dma::StagerQueue::kMaxJobsPerRun);
    std::vector<dma::StagerJob> max_jobs(static_cast<size_t>(kMaxJobs));
    wide.start(std::move(max_jobs));
    for (int32_t j = 0; j < kMaxJobs; ++j) {
        CHECK(wide.wait(j) != nullptr);
        wide.issued_one(j);
    }
    CHECK(wide.issued_watermark() == kMaxJobs);
    wide.finish();
    CHECK(!wide.run_active() && !wide.has_error());
    std::vector<dma::StagerJob> too_many(static_cast<size_t>(kMaxJobs) + 1u);
    threw = false;
    try {
        wide.start(std::move(too_many));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw && !wide.run_active());  // the throw leaves the quiescent ring untouched

    // (iii) The issued watermark is monotonic: out-of-order issues (reachable through the public
    // issued_one(); run() itself issues in order) never move it backwards.
    stager.start(make_jobs(backing2, 2));
    CHECK(stager.issued_watermark() == 0);
    stager.issued_one(40);
    CHECK(stager.issued_watermark() == 41);
    stager.issued_one(2);  // stale, out-of-order completion
    CHECK(stager.issued_watermark() == 41);
    stager.pass(7);  // pass() keeps its own monotonic guard
    CHECK(stager.issued_watermark() == 41);
    stager.finish();
    CHECK(!stager.run_active() && !stager.has_error());
    stager.shutdown();
    wide.shutdown();
    ++g_tests_passed;
}

}  // namespace

int main(int argc, char** argv) {
    const char* synthetic_sysfs = (argc > 1) ? argv[1] : nullptr;
    test_ttm_44gib_plan_and_ordering(synthetic_sysfs);
    test_coalesce_contiguous_runs();
    test_stager_and_cross_layer_ring_stress();
    test_promo_policy_classifier_and_watchdog();
    test_stager_start_guard_job_limit_and_watermark();
    std::printf("async_dma_test: ALL %d TEST SUITES PASSED\n", g_tests_passed);
    return 0;
}
