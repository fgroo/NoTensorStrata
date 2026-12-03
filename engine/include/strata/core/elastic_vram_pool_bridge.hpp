// elastic_vram_pool_bridge.hpp — M4b: connects the elastic VRAM pool to the M2a paged-KV
// kernels (strata/kernels/inkling2_attn.hpp).
//
// Kernel contract per visit:
//   full visits: kv_page_ptrs is an append-only page list, page index = pos >> 6;
//   SWA visits:  a fixed 16-entry ring, slot = (pos >> 6) & 15 (INK2_NEAR_WINDOW 1024).
// The bridge keeps those tables, allocates every page through the pool (batch
// pre-allocation for prefills via reserve_kv_pages) and hands the raw page pointers to
// the writer/attention side. The pool provides storage and handles only — quantization
// stays with the M2a writer/kernel (production feeds pre-quantized codes; the in-kernel
// float path is the documented unit deviation).
//
// Host-mapped fallback pages (pool under pressure) are valid device pointers through
// hipHostMallocMapped, so the same tables serve them without kernel changes.
//
// One bridge per conversation slot; its req_id drives the pool's request affinity, so
// release_all() at conversation end recycles whole superpages.

#pragma once

#include "strata/core/elastic_vram_pool.hpp"
#include "strata/kernels/inkling2_attn.hpp"

#include <array>
#include <vector>

namespace strata::core {

class ElasticKvBridge {
public:
    static constexpr int N_VISITS   = 48;
    static constexpr int SWA_RING_PAGES = kernels::INK2_NEAR_WINDOW / kernels::INK2_PAGE_TOKENS; // 16

    ElasticKvBridge(ElasticVramPool & pool, int32_t req_id);

    // Prefill batch append for a full visit: n_pages pages in one pool sweep.
    // Returns how many pages were appended (== n_pages on success; fewer means the
    // pool refused and the caller must throttle or stream).
    uint32_t append_full_pages(int visit, uint32_t n_pages);

    // Ensure the page covering `pos` exists and return it for the writer. Allocates
    // lazily (full: append; SWA: ring slot on first touch). nullptr on allocation
    // failure — callers treat that as backpressure, never as empty page.
    kernels::KvPageQ8SoA * page_for_write(int visit, bool is_swa, int pos);

    // Host-side page table for the kernel launch; the engine uploads it to the device
    // before calling inkling2_attn_decode / inkling2_prefill_attn.
    const kernels::KvPageQ8SoA * const * page_table(int visit) const;
    // Mutable variant for inkling2_kv_write (the bridge owns the pages; the writer is
    // the only legitimate mutator).
    kernels::KvPageQ8SoA * const * writable_page_table(int visit) const;
    uint32_t page_count(int visit) const;

    // Telemetry: how many pages of this visit live on host-mapped (zero-copy) memory.
    uint32_t host_mapped_page_count(int visit) const;
    uint32_t total_host_mapped_pages() const { return total_mapped_; }

    // Free every page of this bridge (conversation end).
    void release_all();

private:
    kernels::KvPageQ8SoA * store(int visit, const ElasticVramPool::KvPageHandle & h);

    ElasticVramPool & pool_;
    const int32_t req_id_;

    struct VisitPages {
        std::vector<kernels::KvPageQ8SoA *> pages;  // full: append-only; SWA: 16 slots
        std::vector<ElasticVramPool::KvPageHandle> handles;
        uint32_t mapped = 0;
    };
    std::array<VisitPages, N_VISITS> visits_;
    uint32_t total_mapped_ = 0;
};

} // namespace strata::core
