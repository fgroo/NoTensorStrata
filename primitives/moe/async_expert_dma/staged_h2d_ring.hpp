// primitives/moe/async_expert_dma/staged_h2d_ring.hpp - Cross-layer continuous VRAM ring & lock-free StagerQueue.
//
// Pure C++20 host header in namespace strata::primitives::async_expert_dma:
//   - Sparse copy/release event rules (copy_event_every_from, copy_event_due, copy_event_entry,
//     copy_wait_dedupe_ok) matching Strata's prefill copy-event invariants.
//   - Lock-free generation-tagged CAS StagerQueue with std::atomic::wait sleeping waits on Linux,
//     supporting batched claims, sparse job skipping, watermark passing, and ring wraparound sync.
//   - CrossLayerRingScheduler: continuous N-slot VRAM ring with G-expert compute groups (16..32
//     instead of 2-half 96-slot sawtooth bubbles), contiguous (src, dst) DMA run coalescing, sparse
//     release events, and a POD DmaOps callback table for CPU tests and HIP/CUDA async DMA backends.
#pragma once

#include "ttm_pin_planner.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__cpp_lib_atomic_wait)
#define STRATA_ASYNC_DMA_ATOMIC_WAIT 1
#else
#define STRATA_ASYNC_DMA_ATOMIC_WAIT 0
#endif

namespace strata::primitives::async_expert_dma {

// ---- Sparse Copy / Release Event Rules (Pure Functions) ----

inline int32_t copy_event_every_from(int32_t parsed) noexcept {
    return parsed > 1 ? (parsed < 64 ? parsed : 64) : 1;
}

inline bool copy_event_due(size_t idx, size_t total, int32_t every) noexcept {
    return every <= 1 || ((idx + 1u) % static_cast<size_t>(every) == 0u) || (idx + 1u == total);
}

template <class IsRecorded>
inline size_t copy_event_entry(size_t k, size_t recorded, IsRecorded is_recorded) noexcept {
    for (size_t r = k; r < recorded; ++r) {
        if (is_recorded(r)) return r;
    }
    return recorded - 1u;
}

/// True when copy_stream may skip waiting on `rel` because the previous slot waited on the exact same
/// sparse release event (requires `ring > group` and `idx > ring` so both releases are from this walk).
inline bool copy_wait_dedupe_ok(size_t idx, int32_t ring, int32_t group, int32_t rel, int32_t prev_rel) noexcept {
    return ring > group && idx > static_cast<size_t>(ring) && rel >= 0 && rel == prev_rel;
}

inline bool default_stager_sleep_wait() noexcept {
#if defined(_WIN32)
    return false;
#else
    return true;
#endif
}

// ---- Lock-Free CAS StagerQueue ----

struct StagerConfig {
    int32_t ring_depth = 16;                      // Host staging ring slots [2, 256]
    int32_t batch_size = 1;                       // Jobs claimed per CAS [1, min(32, ring_depth)]
    int32_t num_threads = 2;                      // Background copy worker threads (>= 1)
    size_t slot_bytes = 0;                        // Capacity per host staging slot
    bool sleep_wait = default_stager_sleep_wait();// Sleeping atomic::wait on Linux, yield on Windows
};

struct StagerJob {
    const uint8_t* src = nullptr;
    size_t bytes = 0;
    int32_t layer = 0;
    int32_t expert_id = 0;
    void* user_ctx = nullptr;
};

struct StagerOps {
    void* ctx = nullptr;
    uint8_t* (*alloc_pinned)(void* ctx, size_t bytes, bool* out_is_pinned) = nullptr;
    void (*free_pinned)(void* ctx, uint8_t* ptr, bool is_pinned) = nullptr;
    void (*sync_dma_slot)(void* ctx, int32_t ring_slot) = nullptr;
    bool (*copy_job)(void* ctx, const StagerJob& job, uint8_t* dst) = nullptr;
};

/// Generation-tagged lock-free CAS host staging queue running ahead of H2D DMAs.
class StagerQueue {
public:
    static constexpr int32_t kMaxBatch = 32;
    static constexpr int32_t kMaxRing = 256;
    static constexpr size_t kMaxJobsPerRun = 0xffffu;  // head_ carries the job count in a 16-bit field

    StagerQueue() = default;
    ~StagerQueue() { shutdown(); }
    StagerQueue(const StagerQueue&) = delete;
    StagerQueue& operator=(const StagerQueue&) = delete;

    bool init(const StagerConfig& cfg, const StagerOps& ops = StagerOps{}) {
        shutdown();
        ring_depth_ = std::clamp(cfg.ring_depth, 2, kMaxRing);
        batch_size_ = std::clamp(cfg.batch_size, 1, std::min(kMaxBatch, ring_depth_));
        slot_bytes_ = cfg.slot_bytes;
        sleep_wait_ = cfg.sleep_wait;
        ops_ = ops;
        quit_ = false;
        gen_ = 0u;
        head_.store(0ull, std::memory_order_relaxed);
        issued_.store(0, std::memory_order_relaxed);
        active_.store(0, std::memory_order_relaxed);
        failed_.store(false, std::memory_order_relaxed);

        bufs_.assign(static_cast<size_t>(ring_depth_), nullptr);
        pinned_flags_.assign(static_cast<size_t>(ring_depth_), 0u);
        owned_storage_.clear();
        owned_storage_.resize(static_cast<size_t>(ring_depth_));

        for (int32_t i = 0; i < ring_depth_; ++i) {
            bool is_pin = false;
            if (ops_.alloc_pinned != nullptr) bufs_[static_cast<size_t>(i)] = ops_.alloc_pinned(ops_.ctx, slot_bytes_, &is_pin);
            if (bufs_[static_cast<size_t>(i)] == nullptr) {
                owned_storage_[static_cast<size_t>(i)].resize(slot_bytes_);
                bufs_[static_cast<size_t>(i)] = owned_storage_[static_cast<size_t>(i)].data();
                is_pin = false;
            }
            pinned_flags_[static_cast<size_t>(i)] = is_pin ? 1u : 0u;
        }
        const int32_t nthreads = std::max(1, cfg.num_threads);
        threads_.reserve(static_cast<size_t>(nthreads));
        for (int32_t t = 0; t < nthreads; ++t) threads_.emplace_back([this] { worker_loop(); });
        initialized_ = true;
        return true;
    }

    void shutdown() {
        if (!initialized_) return;
        finish();
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
        if (ops_.free_pinned != nullptr) {
            for (int32_t i = 0; i < ring_depth_; ++i) {
                if (bufs_[static_cast<size_t>(i)] != nullptr && owned_storage_[static_cast<size_t>(i)].empty()) {
                    ops_.free_pinned(ops_.ctx, bufs_[static_cast<size_t>(i)], pinned_flags_[static_cast<size_t>(i)] != 0u);
                }
            }
        }
        bufs_.clear();
        pinned_flags_.clear();
        owned_storage_.clear();
        initialized_ = false;
    }

    /// Install `jobs` as the next generation and wake the workers. If the previous run is still active
    /// (unclaimed jobs left or a worker mid-batch), it is first quiesced with finish() - the same idiom
    /// shutdown() uses - so `jobs_` is never reassigned under a lock-free reader. finish() is safe here:
    /// it takes no lock, the workers inside a batch never take mu_, and the caller is the consumer thread
    /// (never a copy_job callback). Throws std::invalid_argument above kMaxJobsPerRun jobs: the count
    /// lives in a 16-bit head_ field, so 65,536 jobs would read as 0 and park wait() forever.
    void start(std::vector<StagerJob> jobs) {
        if (jobs.empty()) return;
        if (jobs.size() > kMaxJobsPerRun) {
            throw std::invalid_argument("StagerQueue::start: at most 65,535 jobs per run (16-bit head_ count field)");
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (run_active()) finish();
        jobs_ = std::move(jobs);
        if (ready_cap_ < jobs_.size()) {
            ready_cap_ = std::max(jobs_.size() * 2u, static_cast<size_t>(64u));
            ready_.reset(new std::atomic<int32_t>[ready_cap_]);
            skipped_.reset(new std::atomic<uint8_t>[ready_cap_]);
        }
        for (size_t i = 0; i < jobs_.size(); ++i) {
            ready_[i].store(0, std::memory_order_relaxed);
            skipped_[i].store(0u, std::memory_order_relaxed);
        }
        failed_.store(false, std::memory_order_relaxed);
        issued_.store(0, std::memory_order_release);
        ++gen_;
        head_.store((static_cast<uint64_t>(gen_) << 32) | (static_cast<uint64_t>(jobs_.size()) << 16),
                    std::memory_order_release);
        cv_.notify_all();
    }

    /// True while workers may still touch the current run: jobs left unclaimed or a worker mid-batch
    /// (reading jobs_ / writing ready_). False once every job is claimed and processed or after
    /// finish(); only then may jobs_ be reassigned.
    bool run_active() const noexcept {
        if (active_.load(std::memory_order_acquire) != 0) return true;
        const uint64_t cur = head_.load(std::memory_order_acquire);
        const int32_t n = static_cast<int32_t>((cur >> 16) & 0xffffu);
        const int32_t j = static_cast<int32_t>(cur & 0xffffu);
        return j < n;
    }

    void skip(int32_t j) noexcept {
        if (j >= 0 && static_cast<size_t>(j) < ready_cap_) skipped_[static_cast<size_t>(j)].store(1u, std::memory_order_release);
    }

    void pass(int32_t j) noexcept {
        if (issued_.load(std::memory_order_relaxed) < j) {
            issued_.store(j, std::memory_order_release);
#if STRATA_ASYNC_DMA_ATOMIC_WAIT
            issued_.notify_all();
#endif
        }
    }

    const uint8_t* wait(int32_t j) noexcept {
        auto& r = ready_[static_cast<size_t>(j)];
#if STRATA_ASYNC_DMA_ATOMIC_WAIT
        if (sleep_wait_) {
            while (r.load(std::memory_order_acquire) == 0) r.wait(0, std::memory_order_relaxed);
            return bufs_[static_cast<size_t>(j % ring_depth_)];
        }
#endif
        while (r.load(std::memory_order_acquire) == 0) std::this_thread::yield();
        return bufs_[static_cast<size_t>(j % ring_depth_)];
    }

    /// Advance the issued watermark past job `j`. Monotonic (CAS-max): issues may complete out of
    /// order and a plain store would move the watermark backwards, parking a worker on an already-passed slot.
    void issued_one(int32_t j) noexcept {
        const int32_t want = j + 1;
        int32_t cur = issued_.load(std::memory_order_relaxed);
        while (cur < want &&
               !issued_.compare_exchange_weak(cur, want, std::memory_order_release, std::memory_order_relaxed)) {
        }
#if STRATA_ASYNC_DMA_ATOMIC_WAIT
        issued_.notify_all();
#endif
    }

    /// Current issued watermark (read-only accessor for tests and diagnostics).
    int32_t issued_watermark() const noexcept { return issued_.load(std::memory_order_acquire); }

    void finish() noexcept {
        head_.store(static_cast<uint64_t>(gen_) << 32, std::memory_order_release);
        issued_.store(1 << 30, std::memory_order_release);
#if STRATA_ASYNC_DMA_ATOMIC_WAIT
        issued_.notify_all();
#endif
        while (active_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }

    int32_t ring_depth() const noexcept { return ring_depth_; }
    bool slot_is_pinned(int32_t j) const noexcept { return pinned_flags_[static_cast<size_t>(j % ring_depth_)] != 0u; }
    bool has_error() const noexcept { return failed_.load(std::memory_order_acquire); }

private:
    int32_t claim(uint32_t g, int32_t want, int32_t& out_k) noexcept {
        uint64_t cur = head_.load(std::memory_order_acquire);
        for (;;) {
            if (static_cast<uint32_t>(cur >> 32) != g) return -1;
            const int32_t n = static_cast<int32_t>((cur >> 16) & 0xffffu);
            const int32_t j = static_cast<int32_t>(cur & 0xffffu);
            if (j >= n) return -1;
            out_k = std::min(want, n - j);
            if (head_.compare_exchange_weak(cur, cur + static_cast<uint64_t>(out_k),
                                            std::memory_order_acq_rel, std::memory_order_acquire)) {
                return j;
            }
        }
    }

    void worker_loop() {
        uint32_t seen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || gen_ != seen; });
                if (quit_) return;
                seen = gen_;
            }
            for (;;) {
                active_.fetch_add(1, std::memory_order_acq_rel);
                int32_t k = 1;
                const int32_t j = claim(seen, batch_size_, k);
                if (j < 0) {
                    active_.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                for (int32_t i = j; i < j + k; ++i) {
                    if (i >= ring_depth_) {
                        const int32_t prev = i - ring_depth_;
#if STRATA_ASYNC_DMA_ATOMIC_WAIT
                        if (sleep_wait_) {
                            for (int32_t x; (x = issued_.load(std::memory_order_acquire)) <= prev;) {
                                issued_.wait(x, std::memory_order_relaxed);
                            }
                        } else
#endif
                        {
                            while (issued_.load(std::memory_order_acquire) <= prev) std::this_thread::yield();
                        }
                        while (ready_[static_cast<size_t>(prev)].load(std::memory_order_acquire) == 0) {
                            std::this_thread::yield();
                        }
                    }
                    if (ops_.sync_dma_slot != nullptr) ops_.sync_dma_slot(ops_.ctx, i % ring_depth_);
                }
                for (int32_t i = j; i < j + k; ++i) {
                    if (skipped_[static_cast<size_t>(i)].load(std::memory_order_acquire) != 0u) continue;
                    const StagerJob& jb = jobs_[static_cast<size_t>(i)];
                    uint8_t* dst = bufs_[static_cast<size_t>(i % ring_depth_)];
                    if (ops_.copy_job != nullptr) {
                        if (!ops_.copy_job(ops_.ctx, jb, dst)) failed_.store(true, std::memory_order_release);
                    } else if (jb.src != nullptr && jb.bytes > 0u) {
                        std::memcpy(dst, jb.src, jb.bytes);
                    }
                }
                for (int32_t i = j; i < j + k; ++i) {
                    auto& r = ready_[static_cast<size_t>(i)];
                    r.store(1, std::memory_order_release);
#if STRATA_ASYNC_DMA_ATOMIC_WAIT
                    if (sleep_wait_) r.notify_all();
#endif
                }
                active_.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }

    int32_t ring_depth_ = 16, batch_size_ = 1;
    size_t slot_bytes_ = 0;
    bool sleep_wait_ = true, initialized_ = false, quit_ = false;
    uint32_t gen_ = 0;
    StagerOps ops_{};
    std::vector<uint8_t*> bufs_;
    std::vector<uint8_t> pinned_flags_;
    std::vector<std::vector<uint8_t>> owned_storage_;
    std::vector<StagerJob> jobs_;
    std::unique_ptr<std::atomic<int32_t>[]> ready_;
    std::unique_ptr<std::atomic<uint8_t>[]> skipped_;
    size_t ready_cap_ = 0;
    std::atomic<uint64_t> head_{0};
    std::atomic<int32_t> issued_{0}, active_{0};
    std::atomic<bool> failed_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> threads_;
};

// ---- Cross-Layer Continuous VRAM Ring Scheduler ----

struct RingSchedulerConfig {
    int32_t ring_slots = 96;          // Continuous VRAM ring depth N
    int32_t group_size = 24;          // Compute group size G (16..32 eliminates 2-half sawtooth bubbles)
    int32_t copy_event_every = 1;     // Sparse copy-complete event cadence (1..64)
    uint64_t slot_stride_bytes = 0;   // Byte stride between adjacent VRAM ring slots
    uint64_t vram_ring_base = 0;      // Base device address (or byte offset) of VRAM ring
    uint64_t max_coalesce_bytes = 0;  // Optional per-run coalescing cap (0 = unlimited)
    bool dedupe_release_waits = true; // Skip redundant waits on the same sparse release event
};

struct RingExpertItem {
    int32_t layer = 0;
    int32_t expert_id = 0;
    uint64_t src_addr = 0;     // Pinned host address (ignored when stage_job_idx >= 0)
    uint64_t bytes = 0;
    int32_t stage_job_idx = -1;// >= 0: source arrives from StagerQueue job index
    bool is_pinned = true;
};

struct ComputeGroupDesc {
    int32_t layer = 0;
    int32_t release_event_id = 0;
    uint32_t count = 0;
    const int32_t* expert_ids = nullptr; // [count]
    const int32_t* ring_slots = nullptr; // [count]
    const uint64_t* dst_addrs = nullptr; // [count]
};

/// Lightweight POD backend ops table decoupling CrossLayerRingScheduler from HIP/CUDA headers.
struct DmaOps {
    void* ctx = nullptr;
    bool (*copy_async)(void* ctx, uint64_t dst_addr, uint64_t src_addr, uint64_t bytes, bool is_pinned) = nullptr;
    bool (*copy_batch_async)(void* ctx, const CoalescedDmaRun* runs, size_t run_count) = nullptr;
    void (*record_copy_event)(void* ctx, int32_t event_id) = nullptr;
    void (*wait_copy_event)(void* ctx, int32_t event_id) = nullptr;
    void (*record_release_event)(void* ctx, int32_t release_event_id) = nullptr;
    void (*wait_release_event)(void* ctx, int32_t release_event_id) = nullptr;
    void (*record_stage_dma_event)(void* ctx, int32_t stage_ring_slot) = nullptr;
    bool (*on_compute_group)(void* ctx, const ComputeGroupDesc& group) = nullptr;
};

struct RingSchedulerStats {
    uint64_t total_experts = 0, total_groups = 0, total_coalesced_runs = 0, batched_dispatches = 0;
    uint64_t copy_events_recorded = 0, release_events_recorded = 0, deduped_release_waits = 0;
    uint64_t cross_layer_transitions = 0, stager_waits = 0;
};

/// Continuous cross-layer VRAM ring scheduler preserving slot cursor and sparse release events across layers.
class CrossLayerRingScheduler {
public:
    explicit CrossLayerRingScheduler(const RingSchedulerConfig& cfg = RingSchedulerConfig{}) { reset(cfg); }

    void reset(const RingSchedulerConfig& cfg) {
        cfg_ = cfg;
        cfg_.ring_slots = std::max(2, cfg_.ring_slots);
        cfg_.group_size = std::clamp(cfg_.group_size, 1, cfg_.ring_slots);
        cfg_.copy_event_every = copy_event_every_from(cfg_.copy_event_every);
        slot_release_event_.assign(static_cast<size_t>(cfg_.ring_slots), -1);
        cursor_ = 0u;
        next_release_event_id_ = 0;
        last_layer_ = std::numeric_limits<int32_t>::min();
        stats_ = RingSchedulerStats{};
    }

    bool run(const RingExpertItem* items, size_t count, const DmaOps& ops, StagerQueue* stager = nullptr) {
        if (count == 0u) return true;
        // Error exits quiesce the stager (finish()) instead of leaving its workers parked until shutdown().
        struct StagerQuiesce {
            StagerQueue* q;
            bool done;
            ~StagerQuiesce() {
                if (!done && q != nullptr) q->finish();
            }
        } quiesce{stager, false};
        if (items == nullptr) return false;

        std::vector<TransferItem> pending_copies;
        std::vector<int32_t> pending_stage_jobs, group_experts, group_slots;
        std::vector<uint64_t> group_dsts;
        std::vector<uint8_t> copy_ev_recorded(count, 0u);
        const size_t gcap = static_cast<size_t>(cfg_.group_size);
        pending_copies.reserve(gcap);
        pending_stage_jobs.reserve(gcap);
        group_experts.reserve(gcap);
        group_slots.reserve(gcap);
        group_dsts.reserve(gcap);

        int32_t prev_waited_release = -1;
        size_t idx = 0u;

        while (idx < count) {
            const int32_t cur_layer = items[idx].layer;
            if (last_layer_ != std::numeric_limits<int32_t>::min() && last_layer_ != cur_layer) {
                ++stats_.cross_layer_transitions;
            }
            last_layer_ = cur_layer;

            const size_t group_start = idx;
            size_t group_end = idx;
            while (group_end < count && (group_end - group_start) < gcap && items[group_end].layer == cur_layer) {
                ++group_end;
            }

            pending_copies.clear();
            pending_stage_jobs.clear();
            group_experts.clear();
            group_slots.clear();
            group_dsts.clear();

            for (size_t i = group_start; i < group_end; ++i) {
                const RingExpertItem& it = items[i];
                const int32_t slot = static_cast<int32_t>(cursor_ % static_cast<uint64_t>(cfg_.ring_slots));
                const uint64_t dst_addr = cfg_.vram_ring_base + static_cast<uint64_t>(slot) * cfg_.slot_stride_bytes;

                const int32_t rel = slot_release_event_[static_cast<size_t>(slot)];
                if (rel >= 0) {
                    const bool dedupe = cfg_.dedupe_release_waits &&
                                        copy_wait_dedupe_ok(static_cast<size_t>(cursor_), cfg_.ring_slots,
                                                            cfg_.group_size, rel, prev_waited_release);
                    if (dedupe) {
                        ++stats_.deduped_release_waits;
                    } else {
                        if (ops.wait_release_event != nullptr) ops.wait_release_event(ops.ctx, rel);
                        prev_waited_release = rel;
                    }
                }

                uint64_t src_addr = it.src_addr;
                bool is_pinned = it.is_pinned;
                if (it.stage_job_idx >= 0 && stager != nullptr) {
                    src_addr = reinterpret_cast<uint64_t>(stager->wait(it.stage_job_idx));
                    is_pinned = stager->slot_is_pinned(it.stage_job_idx);
                    ++stats_.stager_waits;
                }

                pending_copies.push_back({src_addr, dst_addr, it.bytes, static_cast<uint32_t>(slot), is_pinned});
                pending_stage_jobs.push_back(it.stage_job_idx);
                group_experts.push_back(it.expert_id);
                group_slots.push_back(slot);
                group_dsts.push_back(dst_addr);
                ++cursor_;
            }

            const std::vector<CoalescedDmaRun> runs = coalesce_contiguous_runs(pending_copies, cfg_.max_coalesce_bytes);
            stats_.total_coalesced_runs += runs.size();

            if (ops.copy_batch_async != nullptr && runs.size() > 1u) {
                if (!ops.copy_batch_async(ops.ctx, runs.data(), runs.size())) return false;
                ++stats_.batched_dispatches;
            } else if (ops.copy_async != nullptr) {
                for (const CoalescedDmaRun& r : runs) {
                    if (!ops.copy_async(ops.ctx, r.dst_addr, r.src_addr, r.bytes, r.is_pinned)) return false;
                }
            }

            for (size_t k = 0; k < pending_stage_jobs.size(); ++k) {
                const int32_t sj = pending_stage_jobs[k];
                if (sj >= 0 && stager != nullptr) {
                    if (ops.record_stage_dma_event != nullptr) ops.record_stage_dma_event(ops.ctx, sj % stager->ring_depth());
                    stager->issued_one(sj);
                }
                const size_t gi = group_start + k;
                if (copy_event_due(gi, count, cfg_.copy_event_every) || (gi + 1u == group_end)) {
                    copy_ev_recorded[gi] = 1u;
                    if (ops.record_copy_event != nullptr) ops.record_copy_event(ops.ctx, static_cast<int32_t>(gi));
                    ++stats_.copy_events_recorded;
                }
            }

            const size_t wait_entry = copy_event_entry(
                group_end - 1u, group_end, [&](size_t r) noexcept { return copy_ev_recorded[r] != 0u; });
            if (ops.wait_copy_event != nullptr) ops.wait_copy_event(ops.ctx, static_cast<int32_t>(wait_entry));

            const int32_t rel_id = next_release_event_id_++;
            const ComputeGroupDesc desc{cur_layer, rel_id, static_cast<uint32_t>(group_experts.size()),
                                        group_experts.data(), group_slots.data(), group_dsts.data()};
            if (ops.on_compute_group != nullptr && !ops.on_compute_group(ops.ctx, desc)) return false;
            if (ops.record_release_event != nullptr) ops.record_release_event(ops.ctx, rel_id);
            ++stats_.release_events_recorded;

            for (int32_t s : group_slots) slot_release_event_[static_cast<size_t>(s)] = rel_id;
            stats_.total_experts += (group_end - group_start);
            ++stats_.total_groups;
            idx = group_end;
        }
        quiesce.done = true;
        return true;
    }

    const RingSchedulerStats& stats() const noexcept { return stats_; }
    uint64_t ring_cursor() const noexcept { return cursor_; }
    const RingSchedulerConfig& config() const noexcept { return cfg_; }

private:
    RingSchedulerConfig cfg_{};
    std::vector<int32_t> slot_release_event_;
    uint64_t cursor_ = 0u;
    int32_t next_release_event_id_ = 0;
    int32_t last_layer_ = std::numeric_limits<int32_t>::min();
    RingSchedulerStats stats_{};
};

}  // namespace strata::primitives::async_expert_dma
