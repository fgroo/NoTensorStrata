// nemochonk_kvwindow.hpp - the --kv-resident N window policy: pure host arithmetic, no HIP / CUDA include, so it is
// unit-tested with g++ alone (tools/tests/test_kvwindow.py -> models/nemochonk/runtime/tests/test_kvwindow.cpp).
//
// VRAM keeps the K/V rows [window_start, pos) of every DSA layer; the rows below the window live in mapped pinned host
// memory (KvArena::migrate_below copies them chunk by chunk and unmaps the VRAM, keeping the VA reserved). The indexer
// keys (ikc) are never windowed: the indexer scores every token of the context at every step. The memory plan counts
// the VRAM the arena can ever hold under the window (kv_plan_bytes) instead of the whole arena.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nemochonk::kvwindow {

constexpr size_t GRANULE_BYTES = 2ull << 20;  // the arena's VMM granule (KvArena::granule())

// Whole rows of one granule at `row_bytes` (q8_0 K/V: 2 MiB / 272 = 7,710 rows, 32 B left over per granule).
inline size_t granule_rows(size_t row_bytes, size_t granule_bytes = GRANULE_BYTES) { return row_bytes ? granule_bytes / row_bytes : 0; }

// First row of the resident window: 0 while pos <= N (nothing has left the window), else the granule-aligned floor of
// pos - N, so the boundary advances only when a whole granule of rows has left the window.
inline size_t window_start(size_t pos, size_t n_resident, size_t gran_rows) {
    if (pos <= n_resident || gran_rows == 0) return 0;
    return (pos - n_resident) / gran_rows * gran_rows;
}

// A VRAM chunk [off, off + size) owns the whole rows [tile_first_row, tile_end_row): from the first row that starts at or
// after its first byte up to the first row that starts at or after its end. 2 MiB is not a multiple of 272, so one row per
// chunk boundary straddles two chunks; it belongs to the LOWER chunk (copied with it, read from the host afterwards), and
// a chunk migrates only once that row is below the boundary too - never a row split between host memory and VRAM.
template <class Chunk>
inline size_t tile_first_row(const Chunk& c, size_t row_bytes) { return (c.off + row_bytes - 1) / row_bytes; }
template <class Chunk>
inline size_t tile_end_row(const Chunk& c, size_t row_bytes) { return (c.off + c.size + row_bytes - 1) / row_bytes; }

// The leading chunks (ascending offsets) whose every row lies below boundary_rows: the ones to migrate + unmap. A chunk
// that holds the boundary row, or whose last row straddles into a chunk reaching above the boundary, stays resident.
template <class Chunk>
inline size_t chunks_below(size_t boundary_rows, size_t row_bytes, const std::vector<Chunk>& chunks) {
    size_t n = 0;
    while (n < chunks.size() && tile_end_row(chunks[n], row_bytes) <= boundary_rows) ++n;
    return n;
}

// KV bytes the memory plan accounts for. N = 0: the full arena - the pre-P1 expression, bit for bit. N > 0: the K/V of
// min(N, max_ctx) rows plus the indexer keys of all max_ctx rows, i.e. the most VRAM the arena can hold under the window
// (the pool is sized with this cap instead of lending the whole arena). N >= max_ctx gives exactly the N = 0 value.
inline double kv_plan_bytes(int ndsa, int max_ctx, int n_resident, size_t kv_rb, size_t idx_bytes) {
    if (n_resident > 0)
        return ndsa * ((double)std::min(n_resident, max_ctx) * (double)(2 * kv_rb) + (double)max_ctx * (double)idx_bytes);
    return ndsa * (double)max_ctx * (double)(2 * kv_rb + idx_bytes);
}

// Which chunks of each region carry a host copy. set() is true only the first time (a chunk is copied once; a repeated
// migration of the same chunk is a no-op), unset() takes a failed copy back, reset() forgets everything (Engine::reset).
class HostStore {
public:
    void reset() { bits_.clear(); count_ = 0; }
    bool has(size_t region, size_t chunk) const {
        return region < bits_.size() && chunk < bits_[region].size() && bits_[region][chunk];
    }
    bool set(size_t region, size_t chunk) {
        if (region >= bits_.size()) bits_.resize(region + 1);
        auto& v = bits_[region];
        if (chunk >= v.size()) v.resize(chunk + 1, false);
        if (v[chunk]) return false;
        v[chunk] = true;
        ++count_;
        return true;
    }
    bool unset(size_t region, size_t chunk) {
        if (!has(region, chunk)) return false;
        bits_[region][chunk] = false;
        --count_;
        return true;
    }
    size_t count() const { return count_; }

private:
    std::vector<std::vector<bool>> bits_;
    size_t count_ = 0;
};
}  // namespace nemochonk::kvwindow
