// elastic_vram_pool_bridge_test.cpp — M4b CPU-side bridge tests (no GPU): page-table
// indexing (full append-only, SWA ring), batch pre-allocation, host-mapped mixing,
// release_all round-trip, alignment of VRAM pages, defaults sanity.

#include "strata/core/elastic_vram_pool.hpp"
#include "strata/core/elastic_vram_pool_bridge.hpp"
#include "strata/core/inkling2_pool_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::core;
using strata::kernels::KvPageQ8SoA;

namespace {

int checks = 0;
int failures = 0;
void check(bool value, const char * description) {
    ++checks;
    if (!value) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", description);
    }
}

struct SimDeviceOps final : PoolDeviceOps {
    uint8_t * device_alloc(size_t bytes) override {
        ++device_allocs;
        return static_cast<uint8_t *>(std::aligned_alloc(256, (bytes + 255) & ~size_t{255}));
    }
    void device_free(uint8_t * base) override { std::free(base); }
    void host_to_device_async(uint8_t * dst, const void * src, size_t bytes,
                              void *) override {
        std::memcpy(dst, src, bytes);
    }
    uint8_t * host_alloc_mapped(size_t bytes) override {
        ++mapped;
        return static_cast<uint8_t *>(std::malloc(bytes));
    }
    void host_free(uint8_t * page) override { std::free(page); }
    void device_synchronize() override {}
    int device_allocs = 0;
    int mapped = 0;
};

size_t census_bytes[ElasticVramPool::N_PHYS_LAYERS];
void fill_census_bytes() {
    for (int l = 0; l < ElasticVramPool::N_PHYS_LAYERS; ++l) {
        census_bytes[l] = INK2_EXPERT_BYTES_PER_LAYER[l];
    }
}

} // namespace

int main() {
    fill_census_bytes();

    // ---- defaults sanity: classes split 12/12, pages fit, arena math ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        const auto cfg = inkling2_pool_config_13gib();
        check(cfg.pages_per_slab[0] == 24 && cfg.pages_per_slab[1] == 26,
              "two size classes 24/26 pages");
        check(cfg.min_resident_experts == INK2_LOOP_CORE_EXPERTS + 128,
              "floor covers the loop core plus one hot 1x layer");

        // Manual page math on the census table (no GPU needed):
        int c0 = 0, c1 = 0;
        for (int l = 0; l < 24; ++l) {
            const size_t pages =
                (INK2_EXPERT_BYTES_PER_LAYER[l] + ElasticVramPool::KV_PAGE_BYTES - 1) /
                ElasticVramPool::KV_PAGE_BYTES;
            check(pages >= 21 && pages <= 26, "census expert pages in the expected band");
            (pages <= 24) ? ++c0 : ++c1;
        }
        check(c0 == 11 && c1 == 13, "census split is 11 small / 13 large layers");

        // Full init must also succeed and agree (small arena for CPU speed; the real
        // 9.9 GiB arena only works on the GPU).
        ElasticVramPool::Config small = cfg;
        small.arena_budget_bytes = 512ull << 20;
        check(pool.init(small, census_bytes, &sim), "defaults init with 512 MiB arena");
        int pc0 = 0, pc1 = 0;
        for (int l = 0; l < 24; ++l) (pool.expert_class(l) == 0) ? ++pc0 : ++pc1;
        check(pc0 == 11 && pc1 == 13, "init class assignment matches the census 11/13");
        pool.shutdown();
    }

    // ---- full visit: append-only indexing + batch pre-allocation ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        ElasticVramPool::Config cfg;
        cfg.arena_budget_bytes = 256ull << 20;
        cfg.min_resident_experts = 2;
        check(pool.init(cfg, census_bytes, &sim), "init");
        ElasticKvBridge bridge(pool, 42);

        check(bridge.append_full_pages(5, 10) == 10, "batch append of 10 pages");
        check(bridge.page_count(5) == 10, "visit 5 has 10 pages");
        const auto * table = bridge.page_table(5);
        check(table != nullptr && table[0] != nullptr && table[9] != nullptr,
              "table entries populated");

        // page_for_write continues the append-only list at pos>>6.
        auto * p64 = bridge.page_for_write(5, false, 64 * 10); // page index 10 (new)
        check(p64 != nullptr && bridge.page_count(5) == 11, "append-only growth at pos 640");
        auto * same = bridge.page_for_write(5, false, 64 * 10 + 63); // same page
        check(same == p64, "positions within one page map to the same slot");
        check(bridge.page_for_write(5, false, 0) == table[0],
              "old positions keep their page (append-only)");

        // Distinct pages have page-sized, 128-aligned addresses.
        bool aligned = true;
        for (uint32_t i = 0; i < bridge.page_count(5); ++i) {
            const auto addr = reinterpret_cast<uintptr_t>(table[i]);
            if (addr % 128 != 0) aligned = false;
        }
        check(aligned, "VRAM pages are 128-aligned like KvPageQ8SoA requires");
        bridge.release_all();
        check(pool.free_slab_count() == pool.num_slabs_total(),
              "release_all returns every slab");
        check(bridge.page_count(5) == 0, "tables cleared after release");
        pool.shutdown();
    }

    // ---- SWA ring: slot mapping wraps at 16 pages ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        ElasticVramPool::Config cfg;
        cfg.arena_budget_bytes = 256ull << 20;
        cfg.min_resident_experts = 2;
        check(pool.init(cfg, census_bytes, &sim), "init");
        ElasticKvBridge bridge(pool, 7);

        // Write a few tokens spread over > 1024 positions: slots must wrap and reuse.
        auto * p0 = bridge.page_for_write(3, true, 0);        // slot 0
        auto * p15 = bridge.page_for_write(3, true, 15 * 64); // slot 15
        auto * p16 = bridge.page_for_write(3, true, 16 * 64); // wraps to slot 0 again
        check(p0 != nullptr && p15 != nullptr, "ring slots 0 and 15 allocated");
        check(p16 == p0, "slot (pos>>6)&15 wraps back to page 0");
        check(bridge.page_count(3) == 2, "only touched ring slots hold pages");
        // Fill the remaining slots, then the ring must be complete and stable.
        for (int slot = 1; slot < 16; ++slot) {
            if (slot == 15) continue;
            check(bridge.page_for_write(3, true, slot * 64) != nullptr, "ring slot fill");
        }
        check(bridge.page_count(3) == 16, "SWA ring holds exactly 16 pages when full");
        // Ring pages are reused, not re-allocated:
        const uint32_t free_before = pool.free_slab_count();
        check(bridge.page_for_write(3, true, 17 * 64) != nullptr, "slot 1 via wrap");
        check(pool.free_slab_count() == free_before, "ring reuse allocates nothing");
        bridge.release_all();
        pool.shutdown();
    }

    // ---- host-mapped mixing under pressure ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        ElasticVramPool::Config cfg;
        cfg.arena_budget_bytes = 64ull << 20; // tiny: 64 MiB forces the fallback quickly
        cfg.min_resident_experts = 1 << 30;   // floor blocks ALL eviction -> host mapping
        check(pool.init(cfg, census_bytes, &sim), "init");
        ElasticKvBridge bridge(pool, 11);

        // Promote one loop-core expert (rule 0: it can never be evicted).
        std::vector<uint8_t> payload(INK2_EXPERT_BYTES_PER_LAYER[6]);
        check(pool.try_promote_expert(6, 0, payload.data(), payload.size(), nullptr),
              "loop expert promoted");

        // Allocate far beyond the arena: the tail must come back host-mapped.
        const uint32_t got = bridge.append_full_pages(9, 5000);
        check(got == 5000, "batch completes even beyond the arena (host tail)");
        check(bridge.total_host_mapped_pages() > 0, "host-mapped pages in the table");
        check(sim.device_allocs == 1, "the arena never grew");
        const auto * table = bridge.page_table(9);
        bool nulls = false;
        for (uint32_t i = 0; i < 5000; ++i) nulls |= (table[i] == nullptr);
        check(!nulls, "every table entry non-null (device or host-mapped)");
        check(bridge.host_mapped_page_count(9) == bridge.total_host_mapped_pages(),
              "per-visit mapped accounting matches the total");
        bridge.release_all();
        check(sim.mapped > 0, "simulator saw mapped allocations");
        pool.shutdown();
    }

    // ---- two bridges (request affinity): independent tables, clean release ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        ElasticVramPool::Config cfg;
        cfg.arena_budget_bytes = 256ull << 20;
        cfg.min_resident_experts = 2;
        check(pool.init(cfg, census_bytes, &sim), "init");
        ElasticKvBridge a(pool, 100);
        ElasticKvBridge b(pool, 200);
        check(a.append_full_pages(0, 4) == 4, "bridge A appends");
        check(b.append_full_pages(0, 4) == 4, "bridge B appends");
        check(a.page_table(0)[0] != b.page_table(0)[0],
              "different requests never share a page");
        a.release_all();
        check(b.page_count(0) == 4, "releasing A leaves B untouched");
        b.release_all();
        check(pool.free_slab_count() == pool.num_slabs_total(), "all slabs recycled");
        pool.shutdown();
    }

    if (failures == 0) {
        std::printf("elastic_vram_pool_bridge_test: %d checks passed\n", checks);
        return 0;
    }
    std::fprintf(stderr, "elastic_vram_pool_bridge_test: %d/%d checks FAILED\n", failures, checks);
    return 1;
}
