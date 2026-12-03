// elastic_vram_pool_gpu_smoke.cpp — M4a GPU smoke test (real HIP, tiny VRAM footprint).
// Exercises: the single hipMalloc arena, an SDMA promotion copy with content check, the
// expert -> KV_SUPERPAGE slab flip on the same memory, and a hipHostMallocMapped
// zero-copy fallback page. No model, no server; a few MiB of VRAM only.
// Build: compiled with STRATA_POOL_HIP and linked against hip::host.

#include "strata/core/elastic_vram_pool.hpp"

#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <vector>

using namespace strata::core;

namespace {
int failures = 0;
void check(bool value, const char * description) {
    if (!value) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", description);
    }
}
} // namespace

int main() {
    int hip_device = 0;
    check(hipGetDevice(&hip_device) == hipSuccess, "HIP device available");

    PoolDeviceOps * ops = make_hip_device_ops();
    check(ops != nullptr, "HIP device ops constructed");

    ElasticVramPool::Config cfg;
    cfg.arena_budget_bytes = 64ull << 20; // small, but enough slabs for the flip test
    cfg.min_resident_experts = 2;
    cfg.promote_hysteresis_slabs = 3;

    size_t expert_bytes[ElasticVramPool::N_PHYS_LAYERS];
    for (int l = 0; l < ElasticVramPool::N_PHYS_LAYERS; ++l) {
        expert_bytes[l] = 21 * ElasticVramPool::KV_PAGE_BYTES; // class 0 everywhere
    }

    ElasticVramPool pool;
    check(pool.init(cfg, expert_bytes, ops), "arena init (one hipMalloc)");
    check(pool.num_slabs_total() >= 10, "arena carved into enough slabs for the smoke test");

    // Promotion: host-pinned source, SDMA stream, content must arrive byte-exact.
    const size_t expert_n = expert_bytes[0];
    std::vector<uint8_t> host_src(expert_n);
    for (size_t i = 0; i < expert_n; ++i) host_src[i] = static_cast<uint8_t>(i * 131 + 7);
    void * pinned = nullptr;
    check(hipHostMalloc(&pinned, expert_n, hipHostMallocDefault) == hipSuccess,
          "pinned host source allocated");

    hipStream_t sdma = nullptr;
    check(hipStreamCreateWithFlags(&sdma, hipStreamNonBlocking) == hipSuccess, "SDMA stream");
    std::memcpy(pinned, host_src.data(), expert_n);
    check(pool.try_promote_expert(0, 0, pinned, expert_n, sdma), "expert promoted");
    check(pool.expert_vram_ptr(0, 0) != nullptr, "pointer published");
    check(hipStreamSynchronize(sdma) == hipSuccess, "promotion copy synchronized");

    std::vector<uint8_t> back(expert_n);
    check(hipMemcpy(back.data(), pool.expert_vram_ptr(0, 0), expert_n,
                    hipMemcpyDeviceToHost) == hipSuccess,
          "expert readback");
    check(std::memcmp(back.data(), host_src.data(), expert_n) == 0,
          "promoted expert content is byte-exact");

    // Slab flip: fill every free slab and superpage slot without evicting, free the
    // expert slab through eviction, then the next KV page must land in that exact slot.
    std::vector<ElasticVramPool::KvPageHandle> drain;
    for (;;) {
        bool room = pool.free_slab_count() > 0;
        if (!room) {
            for (uint32_t i = 0; i < pool.num_slabs_total(); ++i) {
                const auto & s = pool.slab(static_cast<int32_t>(i));
                if (s.state == ElasticVramPool::SlabState::KV_SUPERPAGE &&
                    s.used_pages < pool.slab_bytes(s.cls) / ElasticVramPool::KV_PAGE_BYTES) {
                    room = true;
                    break;
                }
            }
        }
        if (!room) break;
        auto h = pool.alloc_kv_page(1);
        if (h.host_mapped) break;
        drain.push_back(h);
    }
    const int32_t expert_sid = pool.expert_slab(0, 0);
    check(expert_sid >= 0, "expert slab id known");
    pool.advance_step();
    pool.advance_step(); // age out of the in-flight guard
    const int32_t freed = pool.evict_coldest_expert();
    check(freed == expert_sid, "cold expert slab freed by eviction");
    const auto page = pool.alloc_kv_page(1);
    check(!page.host_mapped && page.slab_id == expert_sid,
          "KV superpage reuses the freed slab (flip without moving bytes)");
    check(page.vram_ptr != nullptr, "KV page pointer valid");
    (void)drain;

    // Zero-copy fallback: host-mapped page visible as device memory.
    const auto host_page = pool.alloc_kv_page_host();
    check(host_page.host_mapped && host_page.vram_ptr != nullptr,
          "hipHostMallocMapped fallback page allocated");
    std::memset(host_page.vram_ptr, 0x5A, ElasticVramPool::KV_PAGE_BYTES);
    check(host_page.vram_ptr[0] == 0x5A &&
              host_page.vram_ptr[ElasticVramPool::KV_PAGE_BYTES - 1] == 0x5A,
          "host-mapped page writable from the host side");

    pool.free_kv_page(host_page);
    pool.free_kv_page(page);
    pool.shutdown();
    check(hipStreamDestroy(sdma) == hipSuccess, "SDMA stream destroyed");
    check(hipHostFree(pinned) == hipSuccess, "pinned source freed");
    delete ops;

    if (failures == 0) {
        std::printf("elastic_vram_pool_gpu_smoke: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "elastic_vram_pool_gpu_smoke: %d checks FAILED\n", failures);
    return 1;
}
