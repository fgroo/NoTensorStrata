// elastic_vram_pool_test.cpp — CPU-side logic tests for the M4a pool (no GPU).
// Covers: init math, two size classes, promotion + hysteresis, KV allocation with request
// affinity, slab flip on free, eviction ordering, rule 0 (loop core never evicted),
// resident floor, in-flight guard, batch pre-allocation, host-mapped fallback.

#include "strata/core/elastic_vram_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::core;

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

// Simulator: host memory instead of VRAM, call counters instead of transfers.
struct SimDeviceOps final : PoolDeviceOps {
    uint8_t * device_alloc(size_t bytes) override {
        ++device_allocs;
        return static_cast<uint8_t *>(std::malloc(bytes));
    }
    void device_free(uint8_t * base) override {
        ++device_frees;
        std::free(base);
    }
    void host_to_device_async(uint8_t * dst, const void * src, size_t bytes,
                              void * /*sdma_stream*/) override {
        ++h2d_copies;
        last_h2d_bytes = bytes;
        std::memcpy(dst, src, bytes); // synchronous stand-in for the SDMA stream
    }
    uint8_t * host_alloc_mapped(size_t bytes) override {
        ++mapped_allocs;
        return static_cast<uint8_t *>(std::malloc(bytes));
    }
    void host_free(uint8_t * page) override {
        ++mapped_frees;
        std::free(page);
    }
    void device_synchronize() override { ++syncs; }

    int device_allocs = 0, device_frees = 0, h2d_copies = 0, mapped_allocs = 0,
        mapped_frees = 0, syncs = 0;
    size_t last_h2d_bytes = 0;
};

constexpr size_t kSmallExpert = 3 * 139264 - 16; // fits class 0 (24 pages)
constexpr size_t kLargeExpert = 25 * 139264;     // needs class 1 (26 pages)

// Fill every free slab and every superpage slot WITHOUT evicting: each iteration only
// allocates while an affine slot or a free slab exists, so eviction paths stay untouched.
// After this returns, the next alloc_kv_page must evict or fall back to host mapping.
std::vector<ElasticVramPool::KvPageHandle> fill_kv_no_evict(ElasticVramPool & pool, int req) {
    std::vector<ElasticVramPool::KvPageHandle> out;
    for (;;) {
        bool affine_room = pool.free_slab_count() > 0;
        if (!affine_room) {
            for (uint32_t i = 0; i < pool.num_slabs_total(); ++i) {
                const auto & s = pool.slab(static_cast<int32_t>(i));
                if (s.state == ElasticVramPool::SlabState::KV_SUPERPAGE &&
                    s.used_pages < pool.slab_bytes(s.cls) / ElasticVramPool::KV_PAGE_BYTES) {
                    affine_room = true;
                    break;
                }
            }
        }
        if (!affine_room) break;
        auto h = pool.alloc_kv_page(req);
        if (h.host_mapped || h.slab_id < 0) break; // defensive: never expected here
        out.push_back(h);
    }
    return out;
}

ElasticVramPool::Config small_cfg(size_t budget_mib = 256) {
    ElasticVramPool::Config cfg;
    cfg.arena_budget_bytes = budget_mib << 20;
    cfg.min_resident_experts = 2; // low floor so eviction tests are about rule 0, not the floor
    cfg.promote_hysteresis_slabs = 3;
    return cfg;
}

} // namespace

int main() {
    const size_t expert_bytes[ElasticVramPool::N_PHYS_LAYERS] = {
        // layers 0..17: 3-page experts (class 0); layers 18..23: 25-page experts (class 1,
        // capacity 26) — above the class-0 capacity of 24, per the census size spread
        3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16,
        3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16,
        3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16,
        3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16, 3 * 139264 - 16,
        3 * 139264 - 16, 3 * 139264 - 16, 25 * 139264, 25 * 139264,
        25 * 139264, 25 * 139264, 25 * 139264, 25 * 139264};

    // ---- init: one device allocation, slab math, classes ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        const size_t budget_mib = 64;
        check(pool.init(small_cfg(budget_mib), expert_bytes, &sim), "init succeeds");
        check(sim.device_allocs == 1, "exactly one device allocation for the arena");
        check(pool.valid() && pool.arena() != nullptr, "arena published");
        check(pool.num_slabs_total() == pool.free_slab_count(), "all slabs free after init");
        uint32_t n0 = 0, n1 = 0;
        for (uint32_t i = 0; i < pool.num_slabs_total(); ++i) {
            (pool.slab(static_cast<int32_t>(i)).cls == 0) ? ++n0 : ++n1;
        }
        check(n0 > 0 && n1 > 0, "both size classes carved");
        check(static_cast<size_t>(n0) * pool.slab_bytes(0) +
                  static_cast<size_t>(n1) * pool.slab_bytes(1) <= (budget_mib << 20),
              "arena fits the budget");
        check(pool.expert_class(0) == 0, "small expert maps to class 0");
        check(pool.expert_class(19) == 1, "large expert maps to class 1");
        check(pool.expert_class(6) == 0 && pool.expert_class(17) == 0, "loop core is class 0 here");
        check(pool.resident_expert_count() == 0, "no experts resident at init");
        pool.shutdown();
        check(sim.device_frees == 1, "shutdown frees the arena once");
    }

    // ---- promotion, hysteresis, O(1) residency lookup ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(), expert_bytes, &sim), "init");
        std::vector<uint8_t> payload(3 * 139264 - 16, 0xAB);
        check(pool.try_promote_expert(0, 0, payload.data(), payload.size(), nullptr),
              "promotion succeeds while free slabs are plentiful");
        check(pool.expert_vram_ptr(0, 0) != nullptr, "promoted expert has a VRAM pointer");
        check(pool.expert_slab(0, 0) >= 0, "promoted expert has a slab id");
        check(pool.free_slab_count() == pool.num_slabs_total() - 1, "one slab consumed");

        // Heat and in-flight bookkeeping.
        pool.touch_expert(0, 0);
        check(pool.slab(pool.expert_slab(0, 0)).ema_heat == 2.0f,
              "promotion seeds heat 1.0, the first touch raises it to 2.0");
        pool.touch_expert(2, 7); // not resident: must be a no-op, not a crash
        check(pool.expert_slab(2, 7) == -1, "touching a non-resident expert stays non-resident");

        // Hysteresis: drain free slabs with KV until only hysteresis remain, then refuse.
        std::vector<ElasticVramPool::KvPageHandle> handles;
        while (pool.free_slab_count() > static_cast<uint32_t>(small_cfg(1).promote_hysteresis_slabs)) {
            handles.push_back(pool.alloc_kv_page(1));
        }
        check(!pool.try_promote_expert(1, 0, payload.data(), payload.size(), nullptr),
              "promotion refused when only hysteresis free slabs would remain");
        check(pool.expert_vram_ptr(1, 0) == nullptr, "refused promotion leaves expert in RAM");

        // Size classes: a large expert never lands in a class-0 slab (capacity check).
        std::vector<uint8_t> big(22 * 139264, 0xCD);
        check(!pool.try_promote_expert(19, 3, big.data(), big.size(), nullptr) ||
                  pool.slab(pool.expert_slab(19, 3)).cls == 1,
              "large expert goes to a class-1 slab or is refused");
        pool.shutdown();
    }

    // ---- KV allocation: page packing, superpage growth, request affinity ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(), expert_bytes, &sim), "init");
        std::vector<ElasticVramPool::KvPageHandle> a;
        for (int i = 0; i < 10; ++i) a.push_back(pool.alloc_kv_page(7));
        // Same request keeps filling the same superpage until it is full (capacity 24 here).
        int same_slab = 0;
        for (const auto & h : a) same_slab += (h.slab_id == a[0].slab_id) ? 1 : 0;
        check(same_slab == 10, "10 pages of one request share one superpage");
        check(pool.slab(a[0].slab_id).used_pages == 10, "superpage accounts 10 sub-pages");
        check(!a[0].host_mapped, "fresh pool serves pages from VRAM");
        // A different request opens its own superpage.
        const auto b = pool.alloc_kv_page(9);
        check(b.slab_id != a[0].slab_id, "request affinity: other request gets another slab");
        pool.free_kv_page(b);
        pool.shutdown();
    }

    // ---- slab flip: freeing a whole superpage returns the slab to the free list ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(), expert_bytes, &sim), "init");
        auto h = pool.alloc_kv_page(1);
        const int32_t sid = h.slab_id;
        const auto free_before = pool.free_slab_count();
        pool.free_kv_page(h);
        check(pool.slab(sid).state == ElasticVramPool::SlabState::FREE,
              "empty superpage flips back to FREE");
        check(pool.free_slab_count() == free_before + 1, "slab returned to free list");
        check(pool.kv_superpage_count() == 0, "no superpages left");
        pool.shutdown();
    }

    // ---- eviction ordering: cold 1x layer goes first, heat protects ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(), expert_bytes, &sim), "init");
        std::vector<uint8_t> payload(3 * 139264 - 16, 1);

        // Promote a cold 1x expert (layer 0), a hot 1x expert (layer 3) and a loop expert.
        check(pool.try_promote_expert(0, 0, payload.data(), payload.size(), nullptr), "promote l0");
        check(pool.try_promote_expert(3, 0, payload.data(), payload.size(), nullptr), "promote l3");
        check(pool.try_promote_expert(6, 0, payload.data(), payload.size(), nullptr), "promote loop l6");
        for (int i = 0; i < 50; ++i) {
            pool.touch_expert(3, 0); // hot
            pool.advance_step();
        }
        pool.touch_expert(0, 0); // touched once, long ago
        pool.advance_step();
        pool.advance_step();

        // Fill all free slabs and superpage slots without evicting, then force one spill.
        const auto kvs = fill_kv_no_evict(pool, 1);
        check(pool.free_slab_count() == 0, "drain consumed every free slab");
        check(pool.resident_expert_count() == 3, "gentle drain evicted nothing");

        const uint32_t resident_before = pool.resident_expert_count();
        const auto page = pool.alloc_kv_page(1); // forces one eviction
        check(!page.host_mapped, "page served after evicting a cold expert");
        check(pool.resident_expert_count() == resident_before - 1, "exactly one expert evicted");
        check(pool.expert_vram_ptr(0, 0) == nullptr, "the cold 1x expert was evicted");
        check(pool.expert_vram_ptr(3, 0) != nullptr, "the hot expert survived");
        check(pool.expert_vram_ptr(6, 0) != nullptr, "the loop expert survived (3x protection)");
        pool.shutdown();
    }

    // ---- rule 0: with only loop-core experts resident, eviction is refused ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(), expert_bytes, &sim), "init");
        std::vector<uint8_t> payload(3 * 139264 - 16, 2);
        // Loop-core experts only (plus free slabs drained by KV).
        for (int l = 6; l <= 9; ++l) {
            check(pool.try_promote_expert(l, 1, payload.data(), payload.size(), nullptr),
                  "promote loop expert");
        }
        // Loop-core experts only; drain gently so the next page must fall back.
        const auto kvs = fill_kv_no_evict(pool, 1);
        check(pool.free_slab_count() == 0, "rule0 drain filled the arena");
        check(pool.evict_coldest_expert() == -1, "no 1x expert -> eviction refuses (rule 0)");
        const auto page = pool.alloc_kv_page(1);
        check(page.host_mapped && page.vram_ptr != nullptr,
              "KV falls back to a host-mapped zero-copy page");
        check(pool.expert_vram_ptr(6, 1) != nullptr && pool.expert_vram_ptr(9, 1) != nullptr,
              "loop experts stay resident under pressure");
        pool.free_kv_page(page);
        pool.shutdown();
    }

    // ---- resident floor: eviction stops at min_resident_experts ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        auto cfg = small_cfg();
        cfg.min_resident_experts = 4; // floor above what is resident (3)
        check(pool.init(cfg, expert_bytes, &sim), "init");
        std::vector<uint8_t> payload(3 * 139264 - 16, 3);
        for (int l = 0; l < 3; ++l) {
            check(pool.try_promote_expert(l, 5, payload.data(), payload.size(), nullptr),
                  "promote 1x expert");
        }
        const auto kvs = fill_kv_no_evict(pool, 1);
        check(pool.free_slab_count() == 0, "floor drain filled the arena");
        const auto page = pool.alloc_kv_page(1);
        check(page.host_mapped, "resident floor blocks eviction -> host-mapped page");
        check(pool.resident_expert_count() == 3, "all three experts kept by the floor");
        pool.free_kv_page(page);
        pool.shutdown();
    }

    // ---- in-flight guard: an expert touched in the current step is not evictable ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(), expert_bytes, &sim), "init");
        std::vector<uint8_t> payload(3 * 139264 - 16, 4);
        check(pool.try_promote_expert(0, 9, payload.data(), payload.size(), nullptr), "promote");
        pool.touch_expert(0, 9); // used this step -> in flight for the guard
        const int32_t evicted = pool.evict_coldest_expert();
        check(evicted >= 0 && sim.syncs == 1,
              "in-flight slab only falls to the emergency sync path, never silently");
        check(evicted >= 0 && pool.expert_vram_ptr(0, 9) == nullptr,
              "after the documented sync the in-flight expert may be evicted");
        pool.shutdown();
    }

    // ---- batch pre-allocation: one sweep for many pages, host tail allowed ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(64), expert_bytes, &sim), "init");
        const auto handles = pool.reserve_kv_pages(1, 4000); // far beyond the arena
        check(handles.size() == 4000, "batch returns exactly n handles");
        uint32_t in_vram = 0, mapped = 0;
        for (const auto & h : handles) (h.host_mapped ? ++mapped : ++in_vram);
        check(in_vram > 0 && in_vram <= static_cast<uint32_t>(pool.num_slabs_total()) * 26,
              "batch fills the arena with superpages within its capacity");
        check(mapped > 0, "the tail beyond the arena streams from host RAM");
        check(sim.device_allocs == 1, "batch never grows the arena");
        for (const auto & h : handles) pool.free_kv_page(h);
        check(pool.free_slab_count() == pool.num_slabs_total(),
              "freeing the whole batch returns every slab");
        pool.shutdown();
    }

    // ---- promotion after release: freed superpage becomes a promotion slot again ----
    {
        SimDeviceOps sim;
        ElasticVramPool pool;
        check(pool.init(small_cfg(), expert_bytes, &sim), "init");
        auto h = pool.alloc_kv_page(1);
        pool.free_kv_page(h);
        std::vector<uint8_t> payload(3 * 139264 - 16, 5);
        check(pool.try_promote_expert(4, 4, payload.data(), payload.size(), nullptr),
              "freed KV slab serves as a promotion slot");
        check(sim.h2d_copies == 1 && sim.last_h2d_bytes == payload.size(),
              "promotion issued exactly one H2D copy of the expert size");
        pool.shutdown();
    }

    if (failures == 0) {
        std::printf("elastic_vram_pool_test: %d checks passed\n", checks);
        return 0;
    }
    std::fprintf(stderr, "elastic_vram_pool_test: %d/%d checks FAILED\n", failures, checks);
    return 1;
}
