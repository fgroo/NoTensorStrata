// src/prefill/prefill_dma.cpp - host/device staging, peer prefill teardown, pinned upload, page warmer, and hand-off worker.
// Peeled verbatim from src/prefill/prefill.cpp (P15-01); zero logic edits.
#include "prefill_internal.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/thread_name.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill {

// ---- HandWorker ----
HandWorker::HandWorker() {
    th = std::thread([this] {
        strata::platform::name_this_thread("strata-hand");
        strata::aux_cpus::pin_current_thread();
        for (;;) {
            std::packaged_task<bool()> job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this] { return stop || !jobs.empty(); });
                if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            job();
        }
    });
}
std::future<bool> HandWorker::submit(std::packaged_task<bool()> job) {
    std::future<bool> f = job.get_future();
    {
        std::lock_guard<std::mutex> lk(mu);
        jobs.push_back(std::move(job));
    }
    cv.notify_one();
    return f;
}
HandWorker::~HandWorker() {
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
    }
    cv.notify_one();
    if (th.joinable()) th.join();
}

// ---- Stager ----
bool Stager::init(size_t blob_bytes, int nthreads) {
    if (const char* v = std::getenv("STRATA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
    buf.assign((size_t) kRing, nullptr);
    pinned.assign((size_t) kRing, 0);
    dma_done.assign((size_t) kRing, nullptr);
    pageable.resize(kRing);
    for (int i = 0; i < kRing; ++i) {
        pinned[i] = !force_pageable() && cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
        if (!pinned[i]) {
            cudaGetLastError();
            pageable[(size_t) i].resize(blob_bytes);
            buf[i] = pageable[(size_t) i].data();
        }
        if (cudaEventCreateWithFlags(&dma_done[i], stager_sleep() ? (cudaEventDisableTiming | cudaEventBlockingSync)
                                                                  : cudaEventDisableTiming) != cudaSuccess) return false;
    }
    cudaGetDevice(&device);
    for (int t = 0; t < nthreads; ++t)
        threads.emplace_back([this] {
            // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
            // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
            strata::platform::name_this_thread("strata-stage");
            static const bool keep = [] { const char* v = std::getenv("STRATA_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
            if (keep) strata::aux_cpus::note_owned_thread();
            else strata::aux_cpus::pin_current_thread();
            work();
        });
    return true;
}
Stager::~Stager() {
    finish();
    { std::lock_guard<std::mutex> lk(mu); quit = true; }
    cv.notify_all();
    for (auto& t : threads) t.join();
    for (int i = 0; i < kRing; ++i) {
        if (dma_done[i]) cudaEventDestroy(dma_done[i]);
        if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
    }
}
void Stager::work() {
    cudaSetDevice(device);
    uint32_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = gen;
        }
        for (;;) {
            active.fetch_add(1, std::memory_order_acq_rel);
            // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
            // never waits for a buffer of its own)
            int k = 1;
            const int j = claim(seen, batch, k);
            if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
            for (int i = j; i < j + k; ++i) {
                // The copies run ahead of the DMAs, so most of these threads spend most of a prompt waiting here: sleep
                // (atomic wait, and a blocking-sync event below), not a yield spin - 32 spinners took every core
                // (Linux; see stager_sleep for Windows).
                if (i >= kRing) {   // job i - kRing's DMA from this buffer is queued
#if defined(STRATA_ATOMIC_WAIT)
                    if (stager_sleep())
                        for (int x; (x = issued.load(std::memory_order_acquire)) <= i - kRing;) issued.wait(x);
                    else
#endif
                        while (issued.load(std::memory_order_acquire) <= i - kRing) std::this_thread::yield();
                    // ...and its own copy into the buffer is done: `issued` is a watermark, so a job nobody waits for
                    // (the layer-major prefetch reads experts the routing may skip) can be passed while its thread still
                    // writes the buffer this job is about to fill
                    while (!ready[(size_t) (i - kRing)].load(std::memory_order_acquire)) std::this_thread::yield();
                }
                // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                // was a ring entry the routing skipped (an event never recorded returns at once)
                cudaEventSynchronize(dma_done[i % kRing]);
            }
            int32_t rl[kMaxBatch], re[kMaxBatch];
            uint8_t* rd[kMaxBatch];
            size_t nr = 0;
            core::ExpertSource* from = nullptr;
            for (int i = j; i < j + k; ++i) {
                if (skipped[(size_t) i].load(std::memory_order_acquire)) continue;   // nothing will read it: no copy
                const Job& jb = jobs[(size_t) i];
                if (jb.from == nullptr) { std::memcpy(buf[i % kRing], jb.src, jb.bytes); continue; }
                from = jb.from;
                rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
            }
            if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
                std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d\n", re[0], rl[0]);
                std::abort();
            }
            for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
            active.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
}
int Stager::claim(uint32_t g, int want, int& k) {
    uint64_t cur = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (cur >> 32) != g) return -1;
        const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
        if (j >= n) return -1;
        k = std::min(want, n - j);
        if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
            return j;
    }
}
void Stager::start(std::vector<Job>&& js) {
    if (js.empty()) return;
    std::lock_guard<std::mutex> lk(mu);
    jobs = std::move(js);
    if (ready_cap < jobs.size()) {
        ready_cap = jobs.size() * 2;
        ready.reset(new std::atomic<int>[ready_cap]);
        skipped.reset(new std::atomic<char>[ready_cap]);
    }
    for (size_t i = 0; i < jobs.size(); ++i) {
        ready[i].store(0, std::memory_order_relaxed);
        skipped[i].store(0, std::memory_order_relaxed);
    }
    issued.store(0);
    ++gen;
    head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
    cv.notify_all();
}
/// Layer-major prefill: job j's bytes are not needed after all (the routing skipped the expert) - a thread that has not
/// started it yet marks it ready without reading.  Never waited for, so its buffer's content does not matter.
void Stager::skip(int j) { skipped[(size_t) j].store(1, std::memory_order_release); }
void Stager::pass(int j) {
    if (issued.load(std::memory_order_relaxed) < j) {
        issued.store(j, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
    }
}
const uint8_t* Stager::wait(int j) {
    while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
    return buf[j % kRing];
}
void Stager::issued_one(int j, cudaStream_t copy) {
    cudaEventRecord(dma_done[j % kRing], copy);
    issued.store(j + 1, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
    issued.notify_all();
#endif
}
void Stager::finish() {
    head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
    issued.store(1 << 30, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
    issued.notify_all();
#endif
    while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
}

// ---- PeerPrefill ----
PeerPrefill::~PeerPrefill() {
    if (dev < 0) return;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev);
    if (s) cudaStreamSynchronize(s);
    ctx.reset();
    up_ring.release();
    for (void* p : owned) cudaFree(p);
    if (ev_done) cudaEventDestroy(ev_done);
    if (s_out) cudaStreamSynchronize(s_out);
    for (cudaEvent_t e : ev_grp) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_dm) if (e) cudaEventDestroy(e);
    if (s_cp) cudaStreamSynchronize(s_cp);
    for (cudaEvent_t e : pcopied) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : pused) if (e) cudaEventDestroy(e);
    if (s_cp) cudaStreamDestroy(s_cp);
    if (s_out) cudaStreamDestroy(s_out);
    if (s) cudaStreamDestroy(s);
    cudaSetDevice(prev);
    if (ev_in) cudaEventDestroy(ev_in);
    if (x_stream) { cudaStreamSynchronize(x_stream); cudaStreamDestroy(x_stream); }
    if (ev_x) cudaEventDestroy(ev_x);
    if (host_x) cudaFreeHost(host_x);
    if (host_rows) cudaFreeHost(host_rows);
    if (host_src) cudaFreeHost(host_src);
    if (host_bounds) cudaFreeHost(host_bounds);
    if (host_w) cudaFreeHost(host_w);
    if (host_sum) cudaFreeHost(host_sum);
    if (host_pair) cudaFreeHost(host_pair);
    if (host_x16) cudaFreeHost(host_x16);
    if (host_sum16) cudaFreeHost(host_sum16);
    if (host_adds) cudaFreeHost(host_adds);
}

// ---- PinnedUpload ----
void PinnedUpload::init(size_t count) {
    if (p || force_pageable()) return;
    if (cudaHostAlloc((void**) &p, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        p = nullptr;
        return;
    }
    n = count;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(p);
        p = nullptr;
        n = 0;
        ev = nullptr;
    }
}
bool PinnedUpload::upload(void* dst, const int32_t* src, size_t count, cudaStream_t s) {
    const size_t bytes = count * sizeof(int32_t);
    if (!p || count > n) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
    if (cudaEventSynchronize(ev) != cudaSuccess) return false;   // the previous upload is out of the buffer
    std::memcpy(p, src, bytes);
    return cudaMemcpyAsync(dst, p, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaEventRecord(ev, s) == cudaSuccess;
}
void PinnedUpload::release() {
    if (ev) cudaEventDestroy(ev);
    if (p) cudaFreeHost(p);
    p = nullptr;
    ev = nullptr;
    n = 0;
}

// ---- PrefillWarmer ----
PrefillWarmer::PrefillWarmer(core::ExpertSource* s) : src(s) {
    thread = std::thread([this] {
        strata::aux_cpus::pin_current_thread();
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !queue.empty(); });
                if (quit) return;
                j = std::move(queue.front());
                queue.erase(queue.begin());
            }
            src->warm(j.layer, j.experts.data(), (int64_t) j.experts.size());
            warmed.fetch_add((int64_t) j.experts.size(), std::memory_order_relaxed);
        }
    });
}
PrefillWarmer::~PrefillWarmer() {
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
    }
    cv.notify_all();
    if (thread.joinable()) thread.join();
}
void PrefillWarmer::submit(int64_t layer, std::vector<int64_t> experts) {
    if (experts.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        while (queue.size() >= 4) {   // behind: the oldest layer is done or nearly so
            dropped.fetch_add((int64_t) queue.front().experts.size(), std::memory_order_relaxed);
            queue.erase(queue.begin());
        }
        queue.push_back({layer, std::move(experts)});
    }
    cv.notify_one();
}

// ---- peer_had_signs ----
// APR: the down projections' sign vectors on the current device (the peer's or the helper's), one per layer,
// resolved once at setup (hadamard_device_signs: a mutex and, the first time on that device, a cudaMalloc) into
// P.had_sh, which a prompt chunk reads directly.  The gate/up signs are not needed there: the primary sends its
// already rotated input (m.Xr).
void peer_had_signs(PeerPrefill& P) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    P.had_sh.assign(lay.native ? lay.fmt.size() : 0, nullptr);
    for (size_t l = 0; l < P.had_sh.size(); ++l)
        if (lay.fmt[l].had_d)
            P.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
}

}  // namespace strata::prefill
