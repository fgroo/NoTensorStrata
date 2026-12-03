// elastic_vram_pool.hpp — M4a: unified master-slab pool (RDNA2 execution layer).
//
// Exactly one device allocation for the whole lifetime; slabs flip between EXPERT and
// KV_SUPERPAGE without moving bytes. All expert banks stay resident in pinned host RAM
// (source of truth), so eviction is a pointer flip to nullptr (0 bytes over PCIe) and
// promotion is an async SDMA copy back in.
//
// Verified math (docs/qwen38-rdna2/m4-elastic-vram-pool.md): KV page 139 264 B =
// 34 * 4 KiB (64 tokens, Q8_0 K+V, one full visit); the 40 SWA-1024 rings are constant
// (85 MiB per slot, matches the b12572 measurement), only the 8 full visits grow.
//
// Correctness rule 0 (S2 finding, 2026-11-21): experts of the loop core (phys layers
// 6..17) must never run from CPU — llama.cpp produces garbage/parroting beyond ~4-6K
// context on every build when a loop layer's experts are CPU-computed. This pool makes
// rule 0 structural: evict_coldest_expert() never selects the loop core, and when no
// 1x-layer expert is evictable, KV pages fall back to host-mapped zero-copy memory
// ("correctly slow instead of fast and wrong").
//
// Expert sizes are not uniform (census: 2.73-3.36 MiB per expert, gate_up type mix), so
// the arena carries two slab size classes (defaults 24 / 26 pages). A page_bitmap of
// uint64_t caps pages_per_slab at 64; both defaults are far below that.
//
// Planning (which expert to promote/replace) stays with the spill layer above this pool;
// this unit only executes residency. Device access is behind PoolDeviceOps so the logic
// tests run without a GPU.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace strata::core {

// Seam between pool logic and the device. Production: HipDeviceOps (elastic_vram_pool.cpp,
// STRATA_POOL_HIP). Tests: a simulator that records calls and allocates host memory.
struct PoolDeviceOps {
    virtual ~PoolDeviceOps() = default;

    // One hipMalloc for the arena at init; nullptr on failure.
    virtual uint8_t * device_alloc(size_t bytes) = 0;
    virtual void device_free(uint8_t * base) = 0;

    // Arena-slot promotion copy on the SDMA stream (hipMemcpyHostToDevice).
    virtual void host_to_device_async(uint8_t * dst, const void * src, size_t bytes,
                                      void * sdma_stream) = 0;

    // hipHostMallocMapped page: zero-copy KV fallback when no slab is free and no expert
    // may be evicted. Returns nullptr on failure.
    virtual uint8_t * host_alloc_mapped(size_t bytes) = 0;
    virtual void host_free(uint8_t * page) = 0;

    // Device-to-device copy on a stream (the ForwardHooks tap capture's D2D into its slots).
    // Default: a host memcpy (simulators and CPU builds); the HIP ops override with
    // hipMemcpyAsync(hipMemcpyDeviceToDevice).
    virtual void device_copy_async(uint8_t * dst, const uint8_t * src, size_t bytes, void * stream);

    virtual void device_synchronize() = 0;
};

struct ElasticVramPool {
    static constexpr int    N_PHYS_LAYERS  = 24;
    static constexpr int    N_EXPERTS      = 128;
    static constexpr int    LOOP_PHYS_FIRST = 6;   // loop core: 3 passes per token, never CPU
    static constexpr int    LOOP_PHYS_LAST  = 17;
    static constexpr int    KV_PAGE_TOKENS = 64;
    static constexpr size_t KV_PAGE_BYTES  = 139264; // 34 * 4096, Q8_0 K+V

    enum class SlabState : uint8_t { FREE = 0, EXPERT = 1, KV_SUPERPAGE = 2 };

    struct Slab {
        SlabState state = SlabState::FREE;
        uint8_t  cls = 0;               // index into Config::pages_per_slab

        // state == EXPERT
        int16_t  phys_layer = -1;       // 0..23, never a visit id 0..47
        int16_t  expert_id  = -1;       // 0..127
        float    ema_heat   = 0.0f;
        uint64_t last_used_step = 0;    // in-flight guard against the compute queue

        // state == KV_SUPERPAGE
        int32_t  owner_req_id = -1;     // request affinity, frees whole superpages per chat
        uint64_t page_bitmap  = 0;      // bit i: sub-page i occupied (max 64 sub-pages)
        uint16_t used_pages   = 0;
    };

    struct KvPageHandle {
        int32_t  slab_id = -1;          // -1 for host-mapped zero-copy pages
        uint16_t sub_idx = 0;
        uint8_t * vram_ptr = nullptr;   // 136 KiB Q8_0 K+V page (device or host-mapped)
        bool     host_mapped = false;
    };

    struct Config {
        size_t   arena_budget_bytes = 0;
        // Two expert size classes (census 2.73-3.36 MiB): smaller experts fill class 0
        // slabs, the rest class 1. Never inflate one global slab to the maximum.
        uint16_t pages_per_slab[2] = {24, 26};
        // Below this many resident experts, eviction stops and KV pages stream to pinned
        // host RAM instead (decode slows down, it never breaks).
        uint32_t min_resident_experts = 256;
        // Promote an expert only when this many free slabs remain after taking one;
        // otherwise experts and KV superpages oscillate every 64 tokens.
        uint16_t promote_hysteresis_slabs = 3;
        // Heat decay: half-life ~128 steps (ClassLRU parity).
        float    ema_decay_k = 0.008f;
    };

    // expert_bytes_per_layer[n]: byte size of one expert of physical layer n (uniform
    // within a layer per the census). Drives layer -> size class and the arena split.
    bool init(const Config & cfg, const size_t * expert_bytes_per_layer, PoolDeviceOps * ops);
    void shutdown();

    bool     valid() const { return arena_base != nullptr; }
    uint8_t * arena() const { return arena_base; }
    size_t    slab_bytes(int cls) const;

    // Engine-side residency lookup: nullptr -> the expert lives only in host RAM.
    uint8_t * expert_vram_ptr(int phys_layer, int expert_id) const;
    int32_t   expert_slab(int phys_layer, int expert_id) const;

    // Router callback per expert use; advances nothing, O(1).
    void touch_expert(int phys_layer, int expert_id);
    // Decode-step counter for the in-flight guard and heat decay.
    void advance_step() { ++cur_step; }
    uint64_t step() const { return cur_step; }

    // Rule-0-safe eviction: coldest 1x-layer expert (phys 0..5, 18..23), in-flight slabs
    // skipped. Returns the freed slab id or -1 when nothing may be evicted (then callers
    // take host-mapped KV pages). Emergency path: one device synchronize + retry, still
    // never the loop core.
    int32_t evict_coldest_expert();

    // KV page with request affinity; spills the coldest expert when out of free slabs;
    // falls back to a host-mapped zero-copy page when eviction is blocked (rule 0 or
    // resident floor). Handle with host_mapped == true frees the host page.
    KvPageHandle alloc_kv_page(int32_t req_id);
    // Batch pre-allocation for long prefills: one eviction sweep for up to n pages, so
    // the pool does not flip states 64 tokens at a time. May return host-mapped handles
    // for the tail it could not satisfy in VRAM.
    std::vector<KvPageHandle> reserve_kv_pages(int32_t req_id, uint32_t n_pages);
    void free_kv_page(const KvPageHandle & h);

    // Cold expert back into a free slab of its class, async on the SDMA stream. The
    // pointer publishes immediately; fence the stream before first use. Refuses (false)
    // when already resident, when no slab of the right class is free, or when the
    // hysteresis floor on free slabs would be violated.
    bool try_promote_expert(int phys_layer, int expert_id, const void * host_pinned_src,
                            size_t nbytes, void * sdma_stream);

    // Zero-copy fallback page (hipHostMallocMapped), kernel-visible without changes.
    KvPageHandle alloc_kv_page_host();

    // Introspection for tests and telemetry.
    uint32_t num_slabs_total() const;
    uint32_t free_slab_count() const;
    uint32_t resident_expert_count() const;
    uint32_t kv_superpage_count() const;
    const Slab & slab(int32_t sid) const { return slabs[sid]; }
    uint8_t expert_class(int phys_layer) const { return layer_class[phys_layer]; }

    // internals exposed for tests
    struct {
        uint64_t eviction_scans = 0;   // counts evict_coldest_expert sweeps (batch check)
        uint32_t device_allocs  = 0;   // must stay 1 for the whole lifetime
        uint32_t host_mapped_pages = 0;
    } stats;

private:
    bool take_free_slab_for_kv(int32_t & out_sid);
    int  find_affine_superpage(int32_t req_id) const;
    void publish_expert_removed(Slab & s);
    KvPageHandle carve_page(int32_t sid);

    PoolDeviceOps * ops = nullptr;
    uint8_t * arena_base = nullptr;
    Config cfg{};
    uint32_t slab_count[2] = {0, 0};      // slabs per class
    size_t   zone_base_slab[2] = {0, 0};  // global slab id where each class zone starts
    uint8_t  layer_class[N_PHYS_LAYERS]{};
    uint64_t cur_step = 1;

    std::vector<Slab> slabs;
    std::vector<int32_t> free_slabs[2];
    std::vector<int32_t> kv_slabs;        // active KV superpages, both classes

    std::array<std::array<uint8_t *, N_EXPERTS>, N_PHYS_LAYERS> expert_ptr{};
    std::array<std::array<int32_t, N_EXPERTS>, N_PHYS_LAYERS> expert_sid{};
};

// Real device ops (HIP runtime). Nullptr in builds without STRATA_POOL_HIP; the caller
// owns the returned object.
PoolDeviceOps * make_hip_device_ops();

} // namespace strata::core
