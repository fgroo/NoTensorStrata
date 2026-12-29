// test_kvwindow.cpp - host unit test of nemochonk_kvwindow.hpp, the --kv-resident N window policy (kv-resident P2).
// Compiled with g++ alone by tools/tests/test_kvwindow.py: no HIP, no GPU. The chunk layouts below mirror KvArena::ensure()
// (2 MiB granule, first chunk one granule or the rounded need, then 4 MiB steps) with 272-B q8_0 K/V rows.
#include "nemochonk_kvwindow.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace nemochonk::kvwindow;

static int g_fail = 0, g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

struct Chunk { size_t off, size; };

static std::vector<Chunk> arena_chunks(const std::vector<size_t>& ensures, size_t rb, size_t gran) {
    // what KvArena::ensure() maps for each token count in turn (reserved = unlimited)
    std::vector<Chunk> ch;
    size_t mapped = 0;
    const auto ru = [gran](size_t n) { return (n + gran - 1) / gran * gran; };
    for (size_t tokens : ensures) {
        const size_t need = ru(tokens * rb);
        if (need <= mapped) continue;
        const size_t step = mapped == 0 ? gran : std::max<size_t>(gran, 4ull << 20);
        const size_t target = ru(std::max<size_t>(need, mapped + step));
        ch.push_back({mapped, target - mapped});
        mapped = target;
    }
    return ch;
}

static void test_window_start() {
    const size_t gr = granule_rows(272);
    CHECK(gr == 7710);                                   // 2 MiB / 272 B
    CHECK(granule_rows(256) == 8192);                    // the indexer rows (never windowed) for scale
    CHECK(window_start(0, 131072, gr) == 0);
    CHECK(window_start(131071, 131072, gr) == 0);
    CHECK(window_start(131072, 131072, gr) == 0);        // pos == N: nothing has left the window
    CHECK(window_start(131073, 131072, gr) == 0);        // pos = N + 1: still inside the first granule
    CHECK(window_start(131072 + 7709, 131072, gr) == 0);
    CHECK(window_start(131072 + 7710, 131072, gr) == 7710);   // one granule out -> boundary at one granule
    CHECK(window_start(131072 + 7710 + 5000, 131072, gr) == 7710);
    CHECK(window_start(131072 + 2 * 7710 - 1, 131072, gr) == 7710);
    CHECK(window_start(131072 + 2 * 7710, 131072, gr) == 15420);
    CHECK(window_start(1000000, 131072, gr) == ((1000000 - 131072) / 7710) * 7710);
    const size_t max_ctx = 1048576;
    for (size_t pos : {size_t(0), size_t(1), size_t(4096), max_ctx / 2, max_ctx - 1, max_ctx}) CHECK(window_start(pos, max_ctx, gr) == 0);  // N >= max_ctx: never a window
    CHECK(window_start(max_ctx, 2 * max_ctx, gr) == 0);
    CHECK(window_start(5000000, 131072, 0) == 0);        // degenerate granule: no boundary (fail-closed, nothing migrates)
    CHECK(window_start(10, 0, gr) == 10 / gr * gr);      // N = 0 would window everything below pos - but the engine never calls with N = 0
}

static void test_chunks_below() {
    const size_t rb = 272, M = 1ull << 20;
    const size_t gr = granule_rows(rb);
    std::vector<Chunk> ch = {{0, 2 * M}, {2 * M, 4 * M}, {6 * M, 4 * M}};
    // tiles: [0, 7711) [7711, 23131) [23131, 38551) - each chunk's last row straddles into the next chunk and belongs to it
    CHECK(tile_end_row(ch[0], rb) == 7711 && tile_first_row(ch[1], rb) == 7711);
    CHECK(tile_end_row(ch[1], rb) == 23131 && tile_first_row(ch[2], rb) == 23131);
    CHECK(tile_end_row(ch[2], rb) == 38551);
    CHECK(chunks_below(0, rb, ch) == 0);                 // none
    CHECK(chunks_below(7710, rb, ch) == 0);              // the boundary row sits in chunk 0's last (straddling) row: stays
    CHECK(chunks_below(7711, rb, ch) == 1);              // one: chunk 0 is wholly below
    CHECK(chunks_below(15000, rb, ch) == 1);             // boundary inside chunk 1 keeps chunk 1 resident
    CHECK(chunks_below(23130, rb, ch) == 1);
    CHECK(chunks_below(23131, rb, ch) == 2);             // several
    CHECK(chunks_below(38550, rb, ch) == 2);
    CHECK(chunks_below(38551, rb, ch) == 3);
    CHECK(chunks_below(1u << 30, rb, ch) == 3);          // never more than the chunks there are
    const std::vector<Chunk> none;
    CHECK(chunks_below(1u << 30, rb, none) == 0);
    // the same with the arena's real chunk layout (ensure 8192 -> 16384 -> ... tokens): tiles partition the rows without gap or overlap
    std::vector<size_t> ens;
    for (size_t t = 8192; t <= 4096 * 12; t += 4096) ens.push_back(t);
    const auto real = arena_chunks(ens, rb, 2 * M);
    CHECK(real.size() >= 4);
    CHECK(real[0].size == 4 * M && real[1].off == 4 * M && real[1].size == 4 * M);  // first chunk the rounded need (8192 rows), then 4 MiB steps
    for (size_t i = 1; i < real.size(); ++i) CHECK(tile_end_row(real[i - 1], rb) == tile_first_row(real[i], rb));
    CHECK(chunks_below(tile_end_row(real.back(), rb), rb, real) == real.size());
    (void)gr;
}

// Engine::ensure_kv_for's sequence with a window: after every growth the chunks below the boundary migrate. Invariants: the
// migrated rows are all below the boundary (written rows), the resident start is at or below the boundary, and host + VRAM
// tiles still cover every mapped row exactly once.
static void test_migration_sequence() {
    const size_t rb = 272, M = 1ull << 20, N = 131072, gr = granule_rows(rb);
    std::vector<Chunk> ch;
    std::vector<Chunk> host;
    size_t mapped = 0;
    const auto ru = [&M](size_t n) { return (n + 2 * M - 1) / (2 * M) * (2 * M); };
    for (size_t pos = 0; pos <= 300000; pos += 512) {
        const size_t upto = ((pos + 512 + 4095) / 4096) * 4096 + 8192;  // ensure_kv_for's target for the step
        const size_t need = ru(upto * rb);
        if (need > mapped) {
            const size_t step = mapped == 0 ? 2 * M : std::max<size_t>(2 * M, 4 * M);
            const size_t target = ru(std::max<size_t>(need, mapped + step));
            ch.push_back({mapped, target - mapped});
            mapped = target;
        }
        const size_t boundary = window_start(pos, N, gr);
        const size_t nb = chunks_below(boundary, rb, ch);
        for (size_t i = 0; i < nb; ++i) {
            CHECK(tile_end_row(ch[i], rb) <= boundary);
            CHECK(boundary <= pos);                       // only rows the step before has written
            host.push_back(ch[i]);
        }
        ch.erase(ch.begin(), ch.begin() + (long)nb);
        CHECK(host.size() + ch.size() >= 1);
        if (!host.empty()) {
            const size_t resident_start = tile_first_row(ch[0], rb);
            CHECK(resident_start <= boundary);
            CHECK(resident_start == tile_end_row(host.back(), rb));   // no gap, no overlap at the host / VRAM seam
            CHECK(host.back().off + host.back().size <= resident_start * rb);
        }
        size_t rows = 0;
        for (const auto& c : host) rows += tile_end_row(c, rb) - tile_first_row(c, rb);
        for (const auto& c : ch) rows += tile_end_row(c, rb) - tile_first_row(c, rb);
        CHECK(rows == tile_end_row(ch.back(), rb));       // [0, mapped rows) covered exactly once
    }
    CHECK(!host.empty() && host.size() >= 8);
    CHECK(tile_end_row(host.back(), rb) <= window_start(300000, N, gr));
}

static void test_host_store() {
    HostStore s;
    CHECK(!s.has(0, 0) && !s.has(7, 3) && s.count() == 0);
    CHECK(s.set(0, 0));                                  // the first copy
    CHECK(!s.set(0, 0));                                 // copy once: a repeated migration is a no-op
    CHECK(s.has(0, 0) && s.count() == 1);
    CHECK(s.set(3, 2) && s.has(3, 2) && s.has(0, 0) && !s.has(3, 0) && s.count() == 2);
    CHECK(!s.has(1, 0));                                 // a region never touched has nothing
    CHECK(s.set(3, 0) && s.set(3, 1) && s.count() == 4);
    CHECK(s.unset(3, 2) && !s.has(3, 2) && s.count() == 3);
    CHECK(!s.unset(3, 2) && !s.unset(9, 9));             // idempotent
    CHECK(s.set(3, 2) && s.count() == 4);                // a taken-back chunk can be copied again
    s.reset();                                           // Engine::reset(): every host chunk is gone
    CHECK(!s.has(0, 0) && !s.has(3, 1) && s.count() == 0);
    CHECK(s.set(0, 0));                                  // and the bookkeeping starts over
}

static void test_plan_bytes() {
    const int ndsa = 8, max_ctx = 1048576;
    const size_t kv_rb = 272, idx = 256;                  // q8_0 K/V rows, bf16 indexer keys
    const double old_n0 = ndsa * (double)max_ctx * (double)(2 * (size_t)272 + (size_t)256);  // the pre-P1 expression
    const double n0 = kv_plan_bytes(ndsa, max_ctx, 0, kv_rb, idx);
    CHECK(n0 == old_n0 && std::memcmp(&n0, &old_n0, sizeof(double)) == 0);  // N = 0: bit for bit the full arena
    CHECK(n0 == 6710886400.0 && n0 / 1073741824.0 == 6.25);
    const double n131k = kv_plan_bytes(ndsa, max_ctx, 131072, kv_rb, idx);
    CHECK(n131k == 8.0 * (131072.0 * 544.0 + 1048576.0 * 256.0) && n131k == 2717908992.0);  // K/V of N rows + all indexer keys
    CHECK((n0 - n131k) / 1073741824.0 > 3.71 && (n0 - n131k) / 1073741824.0 < 3.73);       // the 3.7 GiB the pool gets
    CHECK(kv_plan_bytes(ndsa, max_ctx, max_ctx, kv_rb, idx) == n0);          // N >= max_ctx: cap = full
    CHECK(kv_plan_bytes(ndsa, max_ctx, 2 * max_ctx, kv_rb, idx) == n0);
    CHECK(kv_plan_bytes(ndsa, max_ctx, max_ctx - 1, kv_rb, idx) == n0 - ndsa * 544.0);  // one row short of full per layer
    CHECK(kv_plan_bytes(ndsa, 131072, 131072, kv_rb, idx) == kv_plan_bytes(ndsa, 131072, 0, kv_rb, idx));  // a 128K context: never a window
    CHECK(kv_plan_bytes(0, max_ctx, 131072, kv_rb, idx) == 0.0);
    CHECK(kv_plan_bytes(ndsa, max_ctx, 1, kv_rb, idx) == ndsa * (544.0 + 1048576.0 * 256.0));  // N = 1: the keys + one row per layer
}

int main() {
    test_window_start();
    test_chunks_below();
    test_migration_sequence();
    test_host_store();
    test_plan_bytes();
    if (g_fail) { std::fprintf(stderr, "test_kvwindow: %d of %d checks FAILED\n", g_fail, g_checks); return 1; }
    std::printf("test_kvwindow: %d checks OK\n", g_checks);
    return 0;
}
