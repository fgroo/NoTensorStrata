// ncx_kvarena.hpp - elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the
// context grows (2 MiB granules, CUDA VMM) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1).
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
//
// --kv-resident N (kv-resident P2): regions added as RegionKind::Window (the K and V of the DSA layers) may shed the rows below
// the window to mapped pinned host memory (migrate_below: one D2H per chunk, then unmap; the VA stays reserved for a later
// remap). Such a region then has a hole at the front: chunks no longer tile [0, mapped). The indexer keys (Resident) are never
// touched. Without a window nothing changes: the prefix behaviour below is byte for byte the old one.
#pragma once
#include "nemochonk_kvwindow.hpp"
#if defined(STRATA_USE_HIP)
// HIP virtual memory management (hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess):
// same elastic KvArena + PoolArena contract as the CUDA path. Verified bit-exact on Linux gfx1030 (TheRock 10.4.0)
// via nemochonk_vmm_probe; KvArena::init() runs ElasticBuf::selftest() so aliasing runtimes (e.g. Windows TheRock 10.2) stay off.
#include <hip/hip_runtime.h>

#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "nemochonk_elastic_hip.hpp"

namespace nemochonk {

inline size_t hip_vmm_granule(int dev) {
    int v = 0;
    if (hipDeviceGetAttribute(&v, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || !v) return 0;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    size_t min_gran = 0;
    if (hipMemGetAllocationGranularity(&min_gran, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || min_gran == 0) return 0;
    const size_t target = 2ull << 20;
    return (target + min_gran - 1) / min_gran * min_gran;
}

class KvArena {
public:
    // Window regions (K/V) can migrate their rows below the --kv-resident window to host memory; Resident regions (indexer keys) never do.
    enum class RegionKind : uint8_t { Resident, Window };
    // One migrated VRAM chunk: the rows [row0, row0 + rows) of its region in the region's mapped pinned host mirror, at their
    // absolute row offset (ptr = host address, dev = device address) - so a host row is addressed exactly like a VRAM row.
    struct HostChunk { void* ptr = nullptr; void* dev = nullptr; size_t row0 = 0, rows = 0; };
    // What one migrate_below() call did (chunks / bytes over all regions of the kind; rows [row_lo, row_hi) over all of them).
    struct Migration { bool ok = true; size_t chunks = 0, row_lo = 0, row_hi = 0, bytes = 0; };

    struct Region {
        uint8_t* va = nullptr;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;  // high-water mark of the mapped VA: the tail grows from here even when the window unmapped chunks below it
        RegionKind kind = RegionKind::Resident;
        struct Chunk { hipMemGenericAllocationHandle_t h; size_t off, size; };
        std::vector<Chunk> chunks;      // mapped VRAM, ascending offsets (the first ones may be missing: migrated below)
        std::vector<HostChunk> host;    // host chunks in chunk order: host[i] is the copy of original chunk i (= the i-th chunk ever mapped)
        void* host_base = nullptr;      // ONE mapped pinned mirror of all max_tokens rows of this region, allocated at its first migration
        void* host_dev = nullptr;       // its device address (zero-copy); every host chunk sits at host_base + row0 * bytes_per_token
    };

    ~KvArena() { release_all(); }

    bool init(int dev, size_t max_tokens) {
        release_all();
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = hip_vmm_granule(dev);
        if (gran_ == 0 || !ElasticBuf::supported(dev)) { gran_ = 0; return false; }
        return true;
    }
    size_t granule() const { return gran_; }

    void* add(size_t bytes_per_token, RegionKind kind = RegionKind::Resident) {
        if (!gran_) return nullptr;
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.kind = kind;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        void* p = nullptr;
        if (hipMemAddressReserve(&p, r.reserved, gran_, nullptr, 0) != hipSuccess) return nullptr;
        r.va = static_cast<uint8_t*>(p);
        regions_.push_back(std::move(r));
        return p;
    }

    // map physical memory so the first `tokens` rows of every tensor are backed (the tail grows from the high-water mark; false when the GPU is out of memory)
    bool ensure(size_t tokens) {
        if (!gran_) return true;
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = dev_;
        hipMemAccessDesc d{};
        d.location = prop.location;
        d.flags = hipMemAccessFlagsProtReadWrite;
        for (auto& r : regions_) {
            const size_t need = std::min(r.reserved, round_up(tokens * r.bytes_per_token));
            if (need <= r.mapped) continue;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, 4ull << 20);
            const size_t target = std::min(r.reserved, round_up(std::max<size_t>(need, r.mapped + step)));
            // kv-resident: map in granule-sized steps (2 MiB first, then at most 4 MiB) - never the whole need in one chunk.
            // The window migrates whole chunks only, so one chunk spanning the whole context would pin all of it in VRAM
            // (a 20K-token prefill mapped one 8.5 MiB chunk and nothing could ever slide). Same bytes, same alignment.
            while (r.mapped < target) {
                const size_t add = std::min(target - r.mapped, r.mapped == 0 ? gran_ : std::max<size_t>(gran_, 4ull << 20));
                hipMemGenericAllocationHandle_t h = nullptr;
                if (hipMemCreate(&h, add, &prop, 0) != hipSuccess) return false;
                if (hipMemMap(r.va + r.mapped, add, 0, h, 0) != hipSuccess) { (void)hipMemRelease(h); return false; }
                if (hipMemSetAccess(r.va + r.mapped, add, &d, 1) != hipSuccess) {
                    (void)hipMemUnmap(r.va + r.mapped, add);
                    (void)hipMemRelease(h);
                    return false;
                }
                r.chunks.push_back({h, r.mapped, add});
                r.mapped += add;
            }
        }
        return true;
    }

    // --kv-resident window (P2): copy the chunks of every `kind` region whose rows all lie below boundary_rows to their host chunk
    // (one contiguous hipMemcpyAsync D2H each, queued on `stream`), wait for the copies on that stream, then unmap the VRAM chunk
    // (the VA stays reserved, so a later remap is possible). Resident regions are never touched. Fail-closed: when an allocation,
    // a copy or the wait fails, nothing is unmapped, this call's host chunks are given back and ok = false (VRAM stays the truth).
    Migration migrate_below(RegionKind kind, size_t boundary_rows, hipStream_t stream) {
        Migration m;
        m.row_lo = ~(size_t)0;
        std::vector<std::array<size_t, 3>> done;  // (region, leading chunks to unmap, host chunks added here)
        for (size_t ri = 0; ri < regions_.size(); ++ri) {
            Region& r = regions_[ri];
            if (r.kind != RegionKind::Window || !r.va) continue;
            const size_t nb = kvwindow::chunks_below(boundary_rows, r.bytes_per_token, r.chunks);
            size_t k = 0, added = 0;
            for (; k < nb; ++k) {
                const size_t ci = r.host.size();  // original chunk index: the host chunks are exactly the first ci chunks ever mapped
                if (!copied_.has(ri, ci)) {
                    HostChunk hc;
                    hc.row0 = kvwindow::tile_first_row(r.chunks[k], r.bytes_per_token);
                    hc.rows = kvwindow::tile_end_row(r.chunks[k], r.bytes_per_token) - hc.row0;
                    const size_t bytes = hc.rows * r.bytes_per_token;
                    // one contiguous mapped pinned mirror per region (the kernel addresses a host row by its absolute row index,
                    // kv-resident P3a): allocated at the region's first migration; each chunk's whole rows land at their own offset
                    if (!r.host_base &&
                        (hipHostMalloc(&r.host_base, max_tokens_ * r.bytes_per_token, hipHostMallocMapped) != hipSuccess ||
                         hipHostGetDevicePointer(&r.host_dev, r.host_base, 0) != hipSuccess)) {
                        if (r.host_base) (void)hipHostFree(r.host_base);
                        r.host_base = r.host_dev = nullptr;
                        m.ok = false;
                        break;
                    }
                    hc.ptr = static_cast<uint8_t*>(r.host_base) + hc.row0 * r.bytes_per_token;
                    hc.dev = static_cast<uint8_t*>(r.host_dev) + hc.row0 * r.bytes_per_token;
                    if (hipMemcpyAsync(hc.ptr, r.va + hc.row0 * r.bytes_per_token, bytes, hipMemcpyDeviceToHost, stream) != hipSuccess) {
                        m.ok = false;  // the mirror stays allocated (empty copies are not trusted: copied_ was not set)
                        break;
                    }
                    copied_.set(ri, ci);
                    r.host.push_back(hc);
                    ++added;
                }
                const HostChunk& hc = r.host.back();
                m.row_lo = std::min(m.row_lo, hc.row0);
                m.row_hi = std::max(m.row_hi, hc.row0 + hc.rows);
                m.bytes += hc.rows * r.bytes_per_token;
                ++m.chunks;
            }
            if (k > 0) done.push_back({ri, k, added});
            if (!m.ok) break;
        }
        if (!done.empty() && hipStreamSynchronize(stream) != hipSuccess) m.ok = false;
        if (!m.ok) {
            for (auto d = done.rbegin(); d != done.rend(); ++d) {
                Region& r = regions_[d->at(0)];
                for (size_t j = 0; j < d->at(2); ++j) {
                    (void)copied_.unset(d->at(0), r.host.size() - 1);
                    r.host.pop_back();  // the region's mirror stays; its bytes for these chunks are not trusted until copied again
                }
            }
            Migration f;  // chunks = 0, ok = false: nothing was unmapped
            f.ok = false;
            return f;
        }
        for (const auto& d : done) {
            Region& r = regions_[d.at(0)];
            for (size_t i = 0; i < d.at(1); ++i) {
                const Region::Chunk c = r.chunks[i];
                (void)hipMemUnmap(r.va + c.off, c.size);
                (void)hipMemRelease(c.h);
            }
            r.chunks.erase(r.chunks.begin(), r.chunks.begin() + (std::ptrdiff_t)d.at(1));
        }
        return m;
    }

    // device address of the host copy of original chunk `chunk` of `region` (nullptr when that chunk never migrated)
    const void* host_device_ptr(size_t region, size_t chunk) const {
        return region < regions_.size() && chunk < regions_[region].host.size() ? regions_[region].host[chunk].dev : nullptr;
    }
    // the host copy of original chunk `chunk`: its device address and the rows [row0, row0 + rows) it holds; false when none
    bool host_chunk(size_t region, size_t chunk, const void** dev, size_t* row0, size_t* rows) const {
        if (region >= regions_.size() || chunk >= regions_[region].host.size()) return false;
        const HostChunk& h = regions_[region].host[chunk];
        if (dev) *dev = h.dev;
        if (row0) *row0 = h.row0;
        if (rows) *rows = h.rows;
        return true;
    }
    // true while the VRAM chunk holding the row's first byte is mapped; false = the row lives in its host chunk only
    bool is_resident(size_t region, size_t row) const {
        if (region >= regions_.size()) return true;  // no VMM arena (fixed allocation): everything is resident
        const Region& r = regions_[region];
        const size_t b = row * r.bytes_per_token;
        for (const auto& c : r.chunks) {
            if (b < c.off) return false;
            if (b < c.off + c.size) return true;
        }
        return false;
    }
    // first row of the resident window of `region` (0 while nothing migrated): rows below it are host-only
    size_t resident_start(size_t region) const {
        if (region >= regions_.size()) return 0;
        const Region& r = regions_[region];
        if (!r.chunks.empty()) return kvwindow::tile_first_row(r.chunks[0], r.bytes_per_token);
        return r.host.empty() ? 0 : r.host.back().row0 + r.host.back().rows;
    }
    // free every host chunk (Engine::reset: the context is empty again, the copies are void)
    void drop_host() {
        for (auto& r : regions_) {
            if (r.host_base) (void)hipHostFree(r.host_base);
            r.host_base = r.host_dev = nullptr;
            r.host.clear();
        }
        copied_.reset();
    }
    // bytes of mapped pinned host memory the mirrors hold (0 until the first migration; one mirror per Window region)
    size_t host_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_)
            if (r.host_base) t += max_tokens_ * r.bytes_per_token;
        return t;
    }
    // the region whose VA is `va` (-1 when none: no VMM arena)
    int region_of(const void* va) const {
        for (size_t i = 0; i < regions_.size(); ++i)
            if (regions_[i].va == va) return (int)i;
        return -1;
    }
    // device address of `region`'s host mirror (nullptr until its first migration): row i lives at host_base_dev + i * bytes_per_token
    const void* host_base_dev(size_t region) const {
        return region < regions_.size() ? regions_[region].host_dev : nullptr;
    }
    // bytes of the VA below the mapped tail that the window unmapped (what a full prefix [0, mapped) would still need)
    size_t hole_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped - mapped_of(r);
        return t;
    }

    void shrink(size_t tokens) {
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                (void)hipMemUnmap(r.va + c.off, c.size);
                (void)hipMemRelease(c.h);
            }
            r.mapped = r.chunks.empty() ? 0 : r.chunks.back().off + r.chunks.back().size;  // the high-water mark follows the tail that is left (0 after a full shrink, window hole or not)
        }
    }

    void release_all() {
        drop_host();
        for (auto& r : regions_) {
            while (!r.chunks.empty()) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                (void)hipMemUnmap(r.va + c.off, c.size);
                (void)hipMemRelease(c.h);
            }
            if (r.va) (void)hipMemAddressFree(r.va, r.reserved);
        }
        regions_.clear();
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += mapped_of(r);
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += std::min(r.reserved, round_up(tokens * r.bytes_per_token));
        return t;
    }
    size_t tokens_max() const { return max_tokens_; }

private:
    static size_t mapped_of(const Region& r) {
        size_t t = 0;
        for (const auto& c : r.chunks) t += c.size;
        return t;
    }
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
    kvwindow::HostStore copied_;  // which (region, original chunk) carry a host copy: a chunk is copied once
};

class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        gran_ = hip_vmm_granule(dev);
        if (gran_ == 0 || bytes == 0 || !ElasticBuf::supported(dev)) { gran_ = 0; return false; }
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        void* p = nullptr;
        if (hipMemAddressReserve(&p, reserved_, gran_, nullptr, 0) != hipSuccess) { va_ = nullptr; reserved_ = 0; return false; }
        va_ = static_cast<uint8_t*>(p);
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    uint8_t* base() const { return va_; }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const size_t keep = round_up(keep_bytes);
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            (void)hipMemUnmap(va_ + c.off, c.size);
            (void)hipMemRelease(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = dev_;
        hipMemAccessDesc d{};
        d.location = prop.location;
        d.flags = hipMemAccessFlagsProtReadWrite;
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const size_t add = std::min(chunk_, target - mapped_);
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, add, &prop, 0) != hipSuccess) break;
            if (hipMemMap(va_ + mapped_, add, 0, h, 0) != hipSuccess) { (void)hipMemRelease(h); break; }
            if (hipMemSetAccess(va_ + mapped_, add, &d, 1) != hipSuccess) {
                (void)hipMemUnmap(va_ + mapped_, add);
                (void)hipMemRelease(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        return mapped_;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        (void)hipMemAddressFree(va_, reserved_);
        va_ = nullptr;
        reserved_ = 0;
        mapped_ = 0;
    }

private:
    struct Chunk { hipMemGenericAllocationHandle_t h; size_t off, size; };
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    uint8_t* va_ = nullptr;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0;
    std::vector<Chunk> chunks_;
};
}  // namespace nemochonk
#else
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nemochonk_elastic.hpp"  // NcVmmApi (driver entry points resolved at run time, no -lcuda)

namespace nemochonk {

class KvArena {
public:
    // The CUDA KvArena has no --kv-resident window (kv-resident P2 lands on the HIP path; the engine refuses 0 < N < max_ctx on both).
    // Same types as the HIP side so the runtime compiles unchanged; every window call is a no-op here.
    enum class RegionKind : uint8_t { Resident, Window };
    struct HostChunk { void* ptr = nullptr; void* dev = nullptr; size_t row0 = 0, rows = 0; };
    struct Migration { bool ok = true; size_t chunks = 0, row_lo = 0, row_hi = 0, bytes = 0; };
    struct Region {
        CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        RegionKind kind = RegionKind::Resident;
        struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
        std::vector<Chunk> chunks;
        std::vector<HostChunk> host;
    };

    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = (size_t)strata::nemochonk::nemochonk_vmm_granularity(dev);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    // reserve VA for one tensor of max_tokens x bytes_per_token; returns the device pointer (nothing mapped yet) or null
    void* add(size_t bytes_per_token, RegionKind kind = RegionKind::Resident) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.kind = kind;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        if (a.reserve(&r.va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) return nullptr;
        regions_.push_back(r);
        return (void*)r.va;
    }
    Migration migrate_below(RegionKind, size_t, cudaStream_t) { return Migration{}; }  // no window on CUDA
    const void* host_device_ptr(size_t, size_t) const { return nullptr; }
    const void* host_base_dev(size_t) const { return nullptr; }
    int region_of(const void*) const { return -1; }
    bool host_chunk(size_t, size_t, const void**, size_t*, size_t*) const { return false; }
    bool is_resident(size_t, size_t) const { return true; }
    size_t resident_start(size_t) const { return 0; }
    void drop_host() {}
    size_t host_bytes() const { return 0; }
    size_t hole_bytes() const { return 0; }

    // map physical memory so that the first `tokens` rows of every tensor are backed; false when the GPU is out of memory
    bool ensure(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            // grow in steps of one granule (2 MiB) initially so 8-12 GB cards do not over-map 192 MiB at 4K context,
            // then 4 MiB steps once mapped to keep driver calls low at long context
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            size_t target = std::min(r.reserved, std::max<size_t>(need, r.mapped + step));
            target = round_up(target);
            const size_t add = target - r.mapped;
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
            if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); return false; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) { a.unmap(r.va + r.mapped, add); a.release(h); return false; }
            r.chunks.push_back({h, r.mapped, add});
            r.mapped = target;
        }
        return true;
    }

    // give back every chunk that lies wholly beyond the first `tokens` rows
    void shrink(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                a.unmap(r.va + c.off, c.size);
                a.release(c.h);
                r.mapped = c.off;
            }
        }
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    // bytes the arena needs for `tokens` tokens (what ensure(tokens) would have mapped)
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    size_t tokens_max() const { return max_tokens_; }

private:
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
};

// Elastic VMM backing for the expert pool: reserves one contiguous VA range and maps physical
// VRAM in chunk_gran (default 16 MiB) steps so tail hot slots can be unmapped to feed elastic KV
// growth at 128K-512K-1M context without OOM, then re-mapped on reset().
class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        gran_ = (size_t)strata::nemochonk::nemochonk_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.reserve(&va_, reserved_, gran_, 0, 0) != CUDA_SUCCESS) { va_ = 0; reserved_ = 0; return false; }
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    uint8_t* base() const { return reinterpret_cast<uint8_t*>(va_); }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t keep = round_up(keep_bytes);
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            a.unmap(va_ + c.off, c.size);
            a.release(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const size_t add = std::min(chunk_, target - mapped_);
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) break;
            if (a.map(va_ + mapped_, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); break; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(va_ + mapped_, add, &d, 1) != CUDA_SUCCESS) {
                a.unmap(va_ + mapped_, add);
                a.release(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        return mapped_;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        a.free_va(va_, reserved_);
        va_ = 0;
        reserved_ = 0;
        mapped_ = 0;
    }

private:
    struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    CUdeviceptr va_ = 0;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace nemochonk
#endif  // STRATA_USE_HIP
