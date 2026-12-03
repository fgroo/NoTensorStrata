// elastic_vram_pool.cpp — M4a pool implementation. Pure logic plus, under STRATA_POOL_HIP,
// the real device ops (one hipMalloc arena, hipMemcpyAsync SDMA promotion, hipHostMallocMapped
// zero-copy pages). Everything else compiles and tests without a GPU.

#include "strata/core/elastic_vram_pool.hpp"

#include <cassert>
#include <cstring>

namespace strata::core {

namespace {
constexpr float kInf = 1e30f;

float decayed_heat(float ema, uint64_t age, float k) {
    return ema / (1.0f + k * static_cast<float>(age));
}
} // namespace

bool ElasticVramPool::init(const Config & config, const size_t * expert_bytes_per_layer,
                           PoolDeviceOps * device_ops) {
    cfg = config;
    ops = device_ops;
    if (!ops || cfg.arena_budget_bytes == 0) return false;

    for (int c = 0; c < 2; ++c) {
        if (cfg.pages_per_slab[c] == 0 || cfg.pages_per_slab[c] > 64) return false;
    }

    // Layer -> size class from the per-layer expert size; class 0 holds the smaller
    // experts, class 1 the rest (census: 2.73-3.36 MiB, gate_up type mix).
    for (int l = 0; l < N_PHYS_LAYERS; ++l) {
        const size_t pages =
            (expert_bytes_per_layer[l] + KV_PAGE_BYTES - 1) / KV_PAGE_BYTES;
        if (pages == 0) return false;
        layer_class[l] = (pages <= cfg.pages_per_slab[0]) ? 0 : 1;
        if (pages > cfg.pages_per_slab[1]) return false; // expert does not fit any class
    }

    // Split the arena between the classes by demand in slab bytes (each expert occupies
    // one whole slab of its class, so the split must count slabs, not raw expert pages).
    // Classes without any layer mapped to them take nothing; a class with demand that the
    // ratio leaves empty gets one slab when the budget allows it.
    const size_t slab_bytes0 = static_cast<size_t>(cfg.pages_per_slab[0]) * KV_PAGE_BYTES;
    const size_t slab_bytes1 = static_cast<size_t>(cfg.pages_per_slab[1]) * KV_PAGE_BYTES;
    size_t demand_slabs[2] = {0, 0};
    for (int l = 0; l < N_PHYS_LAYERS; ++l) demand_slabs[layer_class[l]] += N_EXPERTS;
    if (demand_slabs[0] == 0 && demand_slabs[1] == 0) return false;

    size_t budget0;
    if (demand_slabs[0] == 0) {
        budget0 = 0;
    } else if (demand_slabs[1] == 0) {
        budget0 = cfg.arena_budget_bytes;
    } else {
        const double want0 = static_cast<double>(demand_slabs[0]) * slab_bytes0;
        const double want1 = static_cast<double>(demand_slabs[1]) * slab_bytes1;
        budget0 = static_cast<size_t>(cfg.arena_budget_bytes * want0 / (want0 + want1));
    }
    if (demand_slabs[0] > 0 && budget0 < slab_bytes0) {
        if (cfg.arena_budget_bytes >= slab_bytes0 + slab_bytes1) {
            budget0 = slab_bytes0; // one slab per demanded class beats a perfect ratio
        } else {
            return false;
        }
    }
    if (demand_slabs[1] > 0 && cfg.arena_budget_bytes - budget0 < slab_bytes1) {
        if (cfg.arena_budget_bytes >= slab_bytes0 + slab_bytes1) {
            budget0 = cfg.arena_budget_bytes - slab_bytes1;
        } else {
            return false;
        }
    }

    slab_count[0] = static_cast<uint32_t>(budget0 / slab_bytes0);
    slab_count[1] = static_cast<uint32_t>((cfg.arena_budget_bytes - static_cast<size_t>(slab_count[0]) * slab_bytes0) / slab_bytes1);
    zone_base_slab[0] = 0;
    zone_base_slab[1] = slab_count[0];
    const uint32_t total = slab_count[0] + slab_count[1];

    const size_t arena_bytes = static_cast<size_t>(slab_count[0]) * slab_bytes0 +
                               static_cast<size_t>(slab_count[1]) * slab_bytes1;
    arena_base = ops->device_alloc(arena_bytes);
    if (!arena_base) return false;
    stats.device_allocs = 1;

    slabs.resize(total);
    for (int c = 0; c < 2; ++c) {
        free_slabs[c].clear();
        free_slabs[c].reserve(slab_count[c]);
        for (int32_t i = static_cast<int32_t>(slab_count[c]) - 1; i >= 0; --i) {
            const int32_t gid = static_cast<int32_t>(zone_base_slab[c]) + i;
            slabs[gid].cls = static_cast<uint8_t>(c);
            free_slabs[c].push_back(gid);
        }
    }
    kv_slabs.clear();
    for (int l = 0; l < N_PHYS_LAYERS; ++l) {
        expert_ptr[l].fill(nullptr);
        expert_sid[l].fill(-1);
    }
    return true;
}

void ElasticVramPool::shutdown() {
    if (!ops) return;
    for (auto & row : expert_ptr) row.fill(nullptr);
    for (auto & row : expert_sid) row.fill(-1);
    slabs.clear();
    kv_slabs.clear();
    for (auto & list : free_slabs) list.clear();
    if (arena_base) {
        ops->device_free(arena_base);
        arena_base = nullptr;
    }
    ops = nullptr;
}

size_t ElasticVramPool::slab_bytes(int cls) const {
    return static_cast<size_t>(cfg.pages_per_slab[cls]) * KV_PAGE_BYTES;
}

uint8_t * ElasticVramPool::expert_vram_ptr(int phys_layer, int expert_id) const {
    return expert_ptr[phys_layer][expert_id];
}

int32_t ElasticVramPool::expert_slab(int phys_layer, int expert_id) const {
    return expert_sid[phys_layer][expert_id];
}

void ElasticVramPool::touch_expert(int phys_layer, int expert_id) {
    const int32_t sid = expert_sid[phys_layer][expert_id];
    if (sid < 0) return; // resident only in host RAM: no heat tracking needed
    Slab & s = slabs[sid];
    const uint64_t age = (cur_step > s.last_used_step) ? (cur_step - s.last_used_step) : 0;
    if (age > 0) s.ema_heat *= 1.0f / (1.0f + cfg.ema_decay_k * static_cast<float>(age));
    s.ema_heat += 1.0f;
    s.last_used_step = cur_step;
}

void ElasticVramPool::publish_expert_removed(Slab & s) {
    expert_ptr[s.phys_layer][s.expert_id] = nullptr;
    expert_sid[s.phys_layer][s.expert_id] = -1;
    s.state = SlabState::FREE;
    s.phys_layer = -1;
    s.expert_id = -1;
}

int32_t ElasticVramPool::evict_coldest_expert() {
    ++stats.eviction_scans;
    for (int attempt = 0;; ++attempt) {
        int32_t best_sid = -1;
        float best_score = kInf;
        for (uint32_t i = 0; i < slabs.size(); ++i) {
            const Slab & s = slabs[i];
            if (s.state != SlabState::EXPERT) continue;
            // Rule 0, structural: the loop core is never CPU-computed, hence never evicted.
            if (s.phys_layer >= LOOP_PHYS_FIRST && s.phys_layer <= LOOP_PHYS_LAST) continue;
            // In-flight guard: skip slabs the compute queue may still read.
            if (s.last_used_step + 1 >= cur_step) continue;

            const uint64_t age = cur_step - s.last_used_step;
            const float score = decayed_heat(s.ema_heat, age, cfg.ema_decay_k);
            if (score < best_score) {
                best_score = score;
                best_sid = static_cast<int32_t>(i);
            }
        }
        if (best_sid >= 0) {
            Slab & victim = slabs[best_sid];
            const uint8_t victim_cls = victim.cls; // publish_expert_removed keeps the class
            publish_expert_removed(victim);
            victim.cls = victim_cls;
            free_slabs[victim_cls].push_back(best_sid); // directly reusable (promotion or KV)
            return best_sid;
        }
        if (attempt > 0) return -1; // even after a sync nothing is evictable
        // Emergency: every 1x expert was in flight. Wait once, age the guard, retry.
        // Still never touches the loop core.
        ops->device_synchronize();
        cur_step += 2;
    }
}

int ElasticVramPool::find_affine_superpage(int32_t req_id) const {
    for (int32_t sid : kv_slabs) {
        const Slab & s = slabs[sid];
        if (s.owner_req_id == req_id && s.used_pages < cfg.pages_per_slab[s.cls]) return sid;
    }
    return -1;
}

bool ElasticVramPool::take_free_slab_for_kv(int32_t & out_sid) {
    // KV prefers class 0 so the roomy class-1 slabs stay available for big experts.
    for (int c = 0; c < 2; ++c) {
        if (!free_slabs[c].empty()) {
            out_sid = free_slabs[c].back();
            free_slabs[c].pop_back();
            Slab & s = slabs[out_sid];
            s.state = SlabState::KV_SUPERPAGE;
            s.cls = static_cast<uint8_t>(c);
            return true;
        }
    }
    return false;
}

ElasticVramPool::KvPageHandle ElasticVramPool::carve_page(int32_t sid) {
    Slab & s = slabs[sid];
    const uint16_t sub = static_cast<uint16_t>(__builtin_ctzll(~s.page_bitmap));
    s.page_bitmap |= (1ull << sub);
    s.used_pages++;
    const size_t zone = static_cast<size_t>(sid) - zone_base_slab[s.cls];
    uint8_t * base = arena_base +
                     (s.cls == 0
                          ? zone * slab_bytes(0)
                          : static_cast<size_t>(slab_count[0]) * slab_bytes(0) + zone * slab_bytes(1));
    return KvPageHandle{sid, sub, base + static_cast<size_t>(sub) * KV_PAGE_BYTES, false};
}

ElasticVramPool::KvPageHandle ElasticVramPool::alloc_kv_page(int32_t req_id) {
    int32_t target = find_affine_superpage(req_id);
    if (target < 0) {
        if (!take_free_slab_for_kv(target)) {
            // Spillover: evict, but never below the resident floor and never rule 0.
            // The eviction itself pushes the freed slab onto the free list.
            if (resident_expert_count() > cfg.min_resident_experts) {
                evict_coldest_expert();
            }
            if (!take_free_slab_for_kv(target)) return alloc_kv_page_host();
        }
        Slab & s = slabs[target];
        s.owner_req_id = req_id;
        s.page_bitmap = 0;
        s.used_pages = 0;
        kv_slabs.push_back(target);
    }
    return carve_page(target);
}

std::vector<ElasticVramPool::KvPageHandle>
ElasticVramPool::reserve_kv_pages(int32_t req_id, uint32_t n_pages) {
    // Batch pre-allocation: run eviction/slab flips once for the whole batch instead of
    // once per 64-token page. The tail that does not fit becomes host-mapped pages.
    std::vector<KvPageHandle> out;
    out.reserve(n_pages);

    uint32_t produced = 0;
    while (produced < n_pages) {
        const int32_t affine = find_affine_superpage(req_id);
        if (affine >= 0 && slabs[affine].used_pages < cfg.pages_per_slab[slabs[affine].cls]) {
            out.push_back(carve_page(affine));
            ++produced;
            continue;
        }
        int32_t fresh = -1;
        if (take_free_slab_for_kv(fresh)) {
            Slab & s = slabs[fresh];
            s.owner_req_id = req_id;
            s.page_bitmap = 0;
            s.used_pages = 0;
            kv_slabs.push_back(fresh);
            out.push_back(carve_page(fresh));
            ++produced;
            continue;
        }
        // One eviction sweep per fresh superpage the batch still needs; the freed slab
        // lands on the free list and is taken from there like any other.
        bool evicted_ok = false;
        if (resident_expert_count() > cfg.min_resident_experts) {
            evicted_ok = evict_coldest_expert() >= 0;
        }
        int32_t recycled = -1;
        if (evicted_ok && take_free_slab_for_kv(recycled)) {
            Slab & s = slabs[recycled];
            s.owner_req_id = req_id;
            s.page_bitmap = 0;
            s.used_pages = 0;
            kv_slabs.push_back(recycled);
            out.push_back(carve_page(recycled));
            ++produced;
            continue;
        }
        break; // nothing evictable anymore: the rest of the batch streams from host RAM
    }
    while (produced < n_pages) {
        out.push_back(alloc_kv_page_host());
        ++produced;
    }
    return out;
}

void ElasticVramPool::free_kv_page(const KvPageHandle & h) {
    if (h.host_mapped) {
        ops->host_free(h.vram_ptr);
        if (stats.host_mapped_pages > 0) --stats.host_mapped_pages;
        return;
    }
    Slab & s = slabs[h.slab_id];
    s.page_bitmap &= ~(1ull << h.sub_idx);
    s.used_pages--;
    if (s.used_pages == 0) {
        s.state = SlabState::FREE;
        s.owner_req_id = -1;
        for (size_t i = 0; i < kv_slabs.size(); ++i) {
            if (kv_slabs[i] == h.slab_id) {
                kv_slabs[i] = kv_slabs.back();
                kv_slabs.pop_back();
                break;
            }
        }
        free_slabs[s.cls].push_back(h.slab_id); // immediately available for promotion
    }
}

bool ElasticVramPool::try_promote_expert(int phys_layer, int expert_id,
                                         const void * host_pinned_src, size_t nbytes,
                                         void * sdma_stream) {
    if (expert_ptr[phys_layer][expert_id] != nullptr) return true;

    const uint8_t cls = layer_class[phys_layer];
    const size_t capacity = slab_bytes(cls);
    if (nbytes > capacity) return false;

    // Hysteresis: after taking one slab, this many free slabs of the class must remain,
    // else experts and KV superpages oscillate every 64 tokens.
    if (free_slabs[cls].size() <= cfg.promote_hysteresis_slabs) return false;
    const int32_t sid = free_slabs[cls].back();
    free_slabs[cls].pop_back();

    const size_t zone = static_cast<size_t>(sid) - zone_base_slab[cls];
    uint8_t * dst = arena_base +
                    (cls == 0
                         ? zone * slab_bytes(0)
                         : static_cast<size_t>(slab_count[0]) * slab_bytes(0) + zone * slab_bytes(1));

    ops->host_to_device_async(dst, host_pinned_src, nbytes, sdma_stream);

    Slab & s = slabs[sid];
    s.state = SlabState::EXPERT;
    s.cls = cls;
    s.phys_layer = static_cast<int16_t>(phys_layer);
    s.expert_id = static_cast<int16_t>(expert_id);
    s.ema_heat = 1.0f;
    s.last_used_step = cur_step;
    expert_ptr[phys_layer][expert_id] = dst;
    expert_sid[phys_layer][expert_id] = sid;
    return true;
}

ElasticVramPool::KvPageHandle ElasticVramPool::alloc_kv_page_host() {
    uint8_t * p = ops->host_alloc_mapped(KV_PAGE_BYTES);
    if (!p) return KvPageHandle{-1, 0, nullptr, true}; // caller must handle the failure
    ++stats.host_mapped_pages;
    return KvPageHandle{-1, 0, p, true};
}

uint32_t ElasticVramPool::num_slabs_total() const {
    return static_cast<uint32_t>(slabs.size());
}

uint32_t ElasticVramPool::free_slab_count() const {
    return static_cast<uint32_t>(free_slabs[0].size() + free_slabs[1].size());
}

uint32_t ElasticVramPool::resident_expert_count() const {
    uint32_t n = 0;
    for (const Slab & s : slabs) {
        if (s.state == SlabState::EXPERT) ++n;
    }
    return n;
}

uint32_t ElasticVramPool::kv_superpage_count() const {
    return static_cast<uint32_t>(kv_slabs.size());
}

} // namespace strata::core

// the device-copy default (see the header): a host memcpy
namespace strata::core {
void PoolDeviceOps::device_copy_async(uint8_t * dst, const uint8_t * src, size_t bytes, void *) {
    std::memcpy(dst, src, bytes);
}
} // namespace strata::core

#ifdef STRATA_POOL_HIP
#include <hip/hip_runtime.h>

namespace strata::core {

struct HipDeviceOps final : PoolDeviceOps {
    uint8_t * device_alloc(size_t bytes) override {
        void * p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        return static_cast<uint8_t *>(p);
    }
    void device_free(uint8_t * base) override { (void)hipFree(base); }
    void host_to_device_async(uint8_t * dst, const void * src, size_t bytes,
                              void * sdma_stream) override {
        // Fire-and-forget on the SDMA stream; the caller fences before first use.
        (void)hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice,
                             static_cast<hipStream_t>(sdma_stream));
    }
    uint8_t * host_alloc_mapped(size_t bytes) override {
        void * p = nullptr;
        if (hipHostMalloc(&p, bytes, hipHostMallocMapped) != hipSuccess) return nullptr;
        return static_cast<uint8_t *>(p);
    }
    void host_free(uint8_t * page) override { (void)hipHostFree(page); }
    void device_copy_async(uint8_t * dst, const uint8_t * src, size_t bytes, void * stream) override {
        (void)hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, (hipStream_t) stream);
    }
    void device_synchronize() override { (void)hipDeviceSynchronize(); }
};

PoolDeviceOps * make_hip_device_ops() { return new HipDeviceOps(); }

} // namespace strata::core
#else
namespace strata::core {
PoolDeviceOps * make_hip_device_ops() { return nullptr; } // build without HIP: CPU only
} // namespace strata::core
#endif
