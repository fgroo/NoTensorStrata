// src/kernels/inkling2_attn_bench.cpp - M2d: decode-tempo bench for the inkling2 attention units.
// Split sweep (full visit at 16K/64K/256K, SWA at 16K), the 48-visit driver per token, and the
// batched-visit variant vs the sequential one. Timing via hipEvent on the default stream; run only
// on an idle GPU (this binary allocates up to ~700 MiB of pages).
#include "strata/kernels/inkling2_attn.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace k = strata::kernels;
using k::KvPageQ8SoA;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T)), "malloc"); ck(cudaMemset(p, 0, n * sizeof(T)), "memset"); return p;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { ck(cudaEventCreate(&a), "ev"); ck(cudaEventCreate(&b), "ev"); }
    float ms(const std::vector<std::function<void()>>& loop, int iters) {
        for (int i = 0; i < 3; ++i) for (auto& f : loop) f();
        ck(cudaDeviceSynchronize(), "warm");
        ck(cudaEventRecord(a), "rec");
        for (int i = 0; i < iters; ++i) for (auto& f : loop) f();
        ck(cudaEventRecord(b), "rec");
        ck(cudaEventSynchronize(b), "wait");
        float ms = 0; ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        return ms / iters;
    }
};
}  // namespace

#include <functional>

int main(int argc, char** argv) {
    const int MAX_PAGES = 4096, MAX_SPLITS = 16;
    std::printf("inkling2 attention decode bench (gfx1030)\n");
    // page pool + ring, content randomized once
    std::vector<KvPageQ8SoA> host_pool(64);   // fill a slice, broadcast cheaply: randomize 64 pages, repeat
    {
        std::mt19937 rng(5);
        for (auto& p : host_pool)
            for (size_t o = 0; o < sizeof(KvPageQ8SoA); o += 4) {
                uint32_t v = rng();
                memcpy((char*)&p + o, &v, 4);
            }
    }
    auto* pool = dalloc<KvPageQ8SoA>(MAX_PAGES);
    auto* ring = dalloc<KvPageQ8SoA>(16);
    {
        std::vector<KvPageQ8SoA> all(MAX_PAGES);
        for (int i = 0; i < MAX_PAGES; ++i) all[i] = host_pool[i % 64];
        ck(cudaMemcpy(pool, all.data(), (size_t)MAX_PAGES * sizeof(KvPageQ8SoA), cudaMemcpyHostToDevice), "pool");
        std::vector<KvPageQ8SoA> r16(16);
        for (int i = 0; i < 16; ++i) r16[i] = host_pool[i];
        ck(cudaMemcpy(ring, r16.data(), 16 * sizeof(KvPageQ8SoA), cudaMemcpyHostToDevice), "ring");
    }
    auto* tbl_full = dalloc<const KvPageQ8SoA*>(MAX_PAGES);
    auto* tbl_ring = dalloc<const KvPageQ8SoA*>(16);
    {
        std::vector<const KvPageQ8SoA*> tf(MAX_PAGES), tr(16);
        for (int i = 0; i < MAX_PAGES; ++i) tf[i] = pool + i;
        for (int i = 0; i < 16; ++i) tr[i] = ring + i;
        ck(cudaMemcpy(tbl_full, tf.data(), MAX_PAGES * 8, cudaMemcpyHostToDevice), "tf");
        ck(cudaMemcpy(tbl_ring, tr.data(), 16 * 8, cudaMemcpyHostToDevice), "tr");
    }
    // per-visit inputs [48][...]
    auto* vq = dalloc<float>(48 * 24 * 128);
    auto* vrel = dalloc<uint16_t>(48 * 16 * 1024);
    auto* vsr = dalloc<float>(48 * 24 * 16);
    auto* vsink = dalloc<float>(48 * 24);
    auto* vgate = dalloc<uint16_t>(48 * 24 * 128);
    {
        std::mt19937 rng(6);
        std::vector<float> q(48 * 24 * 128), sr(48 * 24 * 16), sink(48 * 24);
        std::vector<uint16_t> rel(48 * 16 * 1024), gate(48 * 24 * 128);
        for (auto& v : q) v = 0.03f;
        for (auto& v : sr) v = 0.1f;
        for (auto& v : sink) v = 0.f;
        for (auto& v : rel) v = 0x3800 + (rng() & 0x3f);
        for (auto& v : gate) v = 0x3800 + (rng() & 0x1f);
        ck(cudaMemcpy(vq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "q");
        ck(cudaMemcpy(vsr, sr.data(), sr.size() * 4, cudaMemcpyHostToDevice), "sr");
        ck(cudaMemcpy(vsink, sink.data(), sink.size() * 4, cudaMemcpyHostToDevice), "sink");
        ck(cudaMemcpy(vrel, rel.data(), rel.size() * 2, cudaMemcpyHostToDevice), "rel");
        ck(cudaMemcpy(vgate, gate.data(), gate.size() * 2, cudaMemcpyHostToDevice), "gate");
    }
    auto* dout = dalloc<uint16_t>(48 * 24 * 128);
    auto* dparts = dalloc<float>((size_t)48 * 24 * MAX_SPLITS * (2 + 128));
    auto* dprof = dalloc<uint16_t>(48 * 24 * 1024);
    auto* dck = dalloc<float>(48 * 3 * 8 * 128);
    auto* dcv = dalloc<float>(48 * 3 * 8 * 128);
    auto* dk_cur = dalloc<float>(8 * 128);
    auto* dv_cur = dalloc<float>(8 * 128);
    Timer t;

    // ---- 1) split sweep: one full visit (head 0..23) ----
    std::printf("\n[split sweep: ONE full visit, 24 heads]\n");
    for (int q_pos : {16384, 65536, 262144}) {
        const int npages = (q_pos >> 6) + 1;
        for (int splits = 1; splits <= 64; splits = splits * 2) {
            auto* pm = dparts;
            auto* pl = dparts + (size_t)24 * splits;
            auto* pa = dparts + (size_t)24 * splits * 2;
            const float ms = t.ms({[&] {
                k::inkling2_attn_decode(vq, vrel, vsr, vsink, vgate, tbl_full, dout, pm, pl, pa,
                                        q_pos, q_pos + 1, false, splits, nullptr);
            }}, 40);
            std::printf("  q_pos=%6d splits=%2d: %9.1f us/visit\n", q_pos, splits, ms * 1000.f);
        }
    }
    std::printf("[split sweep: ONE SWA visit (ring, 16 pages)]\n");
    for (int splits = 1; splits <= 4; splits *= 2) {
        auto* pm = dparts;
        auto* pl = dparts + (size_t)24 * splits;
        auto* pa = dparts + (size_t)24 * splits * 2;
        const float ms = t.ms({[&] {
            k::inkling2_attn_decode(vq, vrel, vsr, vsink, vgate, tbl_ring, dout, pm, pl, pa,
                                    16384, 16385, true, splits, nullptr);
        }}, 100);
        std::printf("  q_pos=16384 swa splits=%d: %9.1f us/visit\n", splits, ms * 1000.f);
    }

    // ---- 2) 48-visit sequential driver per token ----
    k::Inkling2VisitInputs in{};
    in.q_f32 = vq; in.rel_table = vrel; in.s_r = vsr; in.sink = vsink;
    in.gate = vgate; in.page_ptr_tables = nullptr;  // filled per run below
    // per-visit pointer tables: 48 tables; full visits share tbl_full, swa share tbl_ring
    auto* tables = dalloc<const KvPageQ8SoA*>(48);
    {
        std::vector<const KvPageQ8SoA*> tv(48);
        for (int v = 0; v < 48; ++v) tv[v] = k::inkling2_visit_is_full(v) ? (const KvPageQ8SoA*)tbl_full : (const KvPageQ8SoA*)tbl_ring;
        ck(cudaMemcpy(tables, tv.data(), 48 * 8, cudaMemcpyHostToDevice), "tables");
    }
    in.page_ptr_tables = (const k::KvPageQ8SoA* const* const*)tables;
    in.conv4_k = dck; in.conv4_v = dcv;
    std::printf("\n[48-visit sequential driver, per token]\n");
    for (int q_pos : {4096, 16384}) {
        for (int splits : {4, 8, 16, 32}) {
            auto* pm = dparts;
            auto* pl = dparts + (size_t)24 * splits;
            auto* pa = dparts + (size_t)24 * splits * 2;
            // sequential driver uses one shared parts scratch per visit (overwritten per visit) -
            // reuse the same layout: pass a 24*splits*(2+128) slice; the driver overwrites it per visit
            const float ms = t.ms({[&] {
                k::inkling2_decode_visit_step(in, dout, dparts, dprof, dk_cur, dv_cur, q_pos, splits, nullptr);
            }}, 20);
            std::printf("  q_pos=%5d splits=%d: %9.1f us/token (192 launches sequential)\n", q_pos, splits, ms * 1000.f);
            // batched: 5 launches, parts scratch [48*24*splits*(2+128)]
            auto* dparts48 = dalloc<float>((size_t)48 * 24 * splits * (2 + 128));
            auto* dprof48 = dalloc<uint16_t>(48 * 24 * 1024);
            const float ms2 = t.ms({[&] {
                k::inkling2_decode_visit_step_batched(in, dout, dparts48, dprof48, dk_cur, dv_cur, q_pos, splits, nullptr);
            }}, 20);
            std::printf("  q_pos=%5d splits=%d: %9.1f us/token (5 launches batched)\n", q_pos, splits, ms2 * 1000.f);
            cudaFree(dparts48); cudaFree(dprof48);
        }
    }

    std::printf("\nBENCH DONE\n");
    return 0;
}
