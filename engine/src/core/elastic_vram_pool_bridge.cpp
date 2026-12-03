// elastic_vram_pool_bridge.cpp — M4b implementation. Host-side table management only;
// no device access here (the engine uploads page_table() before kernel launches).

#include "strata/core/elastic_vram_pool_bridge.hpp"

namespace strata::core {

ElasticKvBridge::ElasticKvBridge(ElasticVramPool & pool, int32_t req_id)
    : pool_(pool), req_id_(req_id) {}

kernels::KvPageQ8SoA * ElasticKvBridge::store(int visit,
                                              const ElasticVramPool::KvPageHandle & h) {
    VisitPages & v = visits_[visit];
    v.handles.push_back(h);
    if (h.host_mapped) {
        ++v.mapped;
        ++total_mapped_;
    }
    return reinterpret_cast<kernels::KvPageQ8SoA *>(h.vram_ptr);
}

uint32_t ElasticKvBridge::append_full_pages(int visit, uint32_t n_pages) {
    if (visit < 0 || visit >= N_VISITS || n_pages == 0) return 0;
    VisitPages & v = visits_[visit];
    const uint32_t before = static_cast<uint32_t>(v.pages.size());
    const auto reserved = pool_.reserve_kv_pages(req_id_, n_pages);
    for (const auto & h : reserved) {
        if (h.vram_ptr == nullptr) break; // allocation failed: stop, report the tail
        v.pages.push_back(store(visit, h));
    }
    return static_cast<uint32_t>(v.pages.size()) - before;
}

kernels::KvPageQ8SoA * ElasticKvBridge::page_for_write(int visit, bool is_swa, int pos) {
    if (visit < 0 || visit >= N_VISITS || pos < 0) return nullptr;
    VisitPages & v = visits_[visit];
    const int idx = is_swa ? ((pos >> 6) & (SWA_RING_PAGES - 1)) : (pos >> 6);

    if (is_swa) {
        if (v.pages.empty()) v.pages.assign(SWA_RING_PAGES, nullptr); // fixed 16-slot ring
        if (v.pages[idx] != nullptr) return v.pages[idx];
    } else {
        if (static_cast<int>(v.pages.size()) > idx && v.pages[idx] != nullptr) {
            return v.pages[idx]; // append-only: positions never revisit a page
        }
    }

    const auto h = pool_.alloc_kv_page(req_id_);
    if (h.vram_ptr == nullptr) return nullptr;
    kernels::KvPageQ8SoA * p = store(visit, h);
    if (is_swa) {
        v.pages[idx] = p;
    } else {
        // Positions arrive in order in practice; guard the append against gaps.
        while (static_cast<int>(v.pages.size()) < idx) {
            // Gap (query positions without stored KV): fill with placeholder pages so
            // the append-only indexing stays valid for the kernel.
            const auto gap = pool_.alloc_kv_page(req_id_);
            if (gap.vram_ptr == nullptr) return nullptr;
            v.pages.push_back(store(visit, gap));
        }
        v.pages.push_back(p);
    }
    return p;
}

const kernels::KvPageQ8SoA * const * ElasticKvBridge::page_table(int visit) const {
    if (visit < 0 || visit >= N_VISITS) return nullptr;
    return visits_[visit].pages.data();
}

kernels::KvPageQ8SoA * const * ElasticKvBridge::writable_page_table(int visit) const {
    if (visit < 0 || visit >= N_VISITS) return nullptr;
    return visits_[visit].pages.data();
}

uint32_t ElasticKvBridge::page_count(int visit) const {
    if (visit < 0 || visit >= N_VISITS) return 0;
    const VisitPages & v = visits_[visit];
    uint32_t n = 0;
    for (const auto * p : v.pages) n += (p != nullptr) ? 1 : 0;
    return n;
}

uint32_t ElasticKvBridge::host_mapped_page_count(int visit) const {
    if (visit < 0 || visit >= N_VISITS) return 0;
    return visits_[visit].mapped;
}

void ElasticKvBridge::release_all() {
    for (VisitPages & v : visits_) {
        for (const auto & h : v.handles) pool_.free_kv_page(h);
        v.pages.clear();
        v.handles.clear();
        v.mapped = 0;
    }
    total_mapped_ = 0;
}

} // namespace strata::core
