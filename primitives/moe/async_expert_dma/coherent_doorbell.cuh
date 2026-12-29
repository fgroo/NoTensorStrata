// primitives/moe/async_expert_dma/coherent_doorbell.cuh - Coherent GPU-CPU doorbell, decode classifier & watchdog.
//
// Dual host/device header in namespace strata::primitives::async_expert_dma:
//   - Zero STL/heap dependencies in __device__ helpers; zero -fgpu-rdc requirement.
//   - Compiles cleanly under plain host g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror AND
//     HIP/CUDA device compilation (--offload-arch=gfx1030).
//   - Encodes gfx1030 (RDNA2) & WDDM hardware invariants verbatim:
//       1. Increment-only doorbell (*(volatile uint32_t*)seq = *(volatile uint32_t*)seq + 1u).
//          NEVER value-store (incompatible with T > 1 + residency checks & graph replay).
//       2. Double __threadfence_system() (before increment to order payload writes; after increment
//          to flush volatile L2 stores to PCIe/host-visible memory on RDNA2/RDNA4).
//       3. Fused wait_flag_ge_scatter_rows_device with WDDM TDR spin escape (1,200 ms cap on _WIN32)
//          and post-wait __threadfence_system().
//       4. Deterministic vs. Async promotion policy (PromoPolicy::DeterministicWait default).
//       5. Zero-alloc host decode classifier (ClassifyScratch: O(touched) reset & sampled victim picker).
//       6. Host DoorbellWatchdog (release_gpu_waits raising all registered flags to UINT32_MAX).
#pragma once

#include <atomic>
#include <cstddef>
#include <limits>
#include <stdint.h>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__forceinline__)
#define STRATA_DMA_HD __host__ __device__ __forceinline__
#define STRATA_DMA_D  __device__ __forceinline__
#else
#define STRATA_DMA_HD __host__ __device__ __attribute__((always_inline)) inline
#define STRATA_DMA_D  __device__ __attribute__((always_inline)) inline
#endif
#else
#define STRATA_DMA_HD inline
#define STRATA_DMA_D  inline
#endif

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#endif

namespace strata::primitives::async_expert_dma {

static constexpr uint32_t kDefaultDoorbellRing = 4u;
static constexpr uint64_t kWddmTdrEscapeNs = 1200000000ull; // 1,200 ms (< 2,000 ms Windows WDDM TdrDelay)
static constexpr uint32_t kDoorbellReleaseSentinel = 0xFFFFFFFFu;

/// Policy governing whether an in-flight async promotion copy into VRAM may be probed non-blockingly.
/// DeterministicWait (default) waits for the copy before routing so CPU vs. VRAM placement depends
/// solely on routing history (exact logit reproducibility). AsyncPoll is opt-in for speed experiments.
enum class PromoPolicy : uint8_t {
    DeterministicWait = 0,
    AsyncPoll = 1,
};

STRATA_DMA_HD PromoPolicy promo_policy_from_env_str(const char* env_value) noexcept {
    return (env_value != nullptr && env_value[0] == '1') ? PromoPolicy::AsyncPoll : PromoPolicy::DeterministicWait;
}

STRATA_DMA_HD bool promo_should_wait_copy(PromoPolicy policy) noexcept {
    return policy == PromoPolicy::DeterministicWait;
}

/// True when a slot whose copy status is `copy_complete` is usable from VRAM right now.
/// In DeterministicWait mode the caller waits for the copy, so it is complete by definition.
STRATA_DMA_HD bool promo_slot_usable_now(PromoPolicy policy, bool copy_complete) noexcept {
    return (policy == PromoPolicy::AsyncPoll) ? copy_complete : true;
}

/// Cache-line-aligned (64-byte) mapped header for one slot in the coherent doorbell ring.
struct alignas(64) DoorbellSlotHeader {
    uint32_t seq = 0u;
    uint32_t flag = 0u;
    uint32_t layer = 0u;
    uint32_t token_count = 0u;
    uint32_t k_active = 0u;
    uint32_t any_miss = 0u;
    uint32_t error_code = 0u;
    uint32_t reserved[9] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
};
static_assert(sizeof(DoorbellSlotHeader) == 64u, "DoorbellSlotHeader must occupy exactly one 64-byte cache line");

/// POD configuration for a coherent doorbell ring.
struct DoorbellRingConfig {
    uint32_t n_ring = kDefaultDoorbellRing;   // Ring depth (default 4)
    uint32_t max_tokens = 1u;                 // Maximum tokens per publish step
    uint32_t max_k = 16u;                     // Maximum active top-k experts per token
    uint32_t latent_elems = 0u;               // BF16 hidden elements per token
    uint64_t wddm_tdr_escape_ns = kWddmTdrEscapeNs;
    int32_t watchdog_timeout_ms = 5000;
    PromoPolicy promo_policy = PromoPolicy::DeterministicWait;
};

// ---- Device-Side Coherent Doorbell & Fused Wait/Scatter Helpers (zero STL/heap) ----

STRATA_DMA_D void dma_spin_pause_device() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(100);
#endif
}

STRATA_DMA_D uint64_t dma_device_clock_ns() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) * 10ull;
#elif defined(__CUDA_ARCH__)
    unsigned long long t = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return static_cast<uint64_t>(t);
#else
    return 0ull;
#endif
}

#if defined(__HIPCC__) || defined(__CUDACC__)

/// Publish routed expert IDs and (when any expert missed VRAM residency) the BF16 latent vector
/// into doorbell ring slot `slot_idx % n_ring`, then ring the increment-only doorbell with double
/// `__threadfence_system()`. Must be called cooperatively by all threads of a block.
/// Contract: one publishing block per slot. Only (blockIdx.x == 0, threadIdx.x == 0) increments the
/// doorbell, so the sequence advances by exactly 1 per publish for ANY launch geometry; every other
/// block/thread still writes its payload share and runs both fences + __syncthreads() (the barrier
/// orders only the publishing block's own writes: a multi-block launch must grid-sync before block 0
/// publishes, or keep one block per slot).
STRATA_DMA_D void doorbell_publish_bf16_res_device(
    const uint16_t* __restrict__ latent_bf16,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ d_res,
    int32_t n_expert,
    int32_t latent_elems,
    int32_t k,
    uint32_t slot_idx,
    uint32_t n_ring,
    uint16_t* __restrict__ slot_latent_base,
    int32_t* __restrict__ slot_ids_base,
    uint32_t* __restrict__ seq_word) noexcept {
    const uint32_t ring = (n_ring > 0u) ? n_ring : kDefaultDoorbellRing;
    const uint32_t slot = slot_idx % ring;
    int32_t* dst_ids = slot_ids_base + static_cast<size_t>(slot) * static_cast<size_t>(k);
    uint16_t* dst_latent = slot_latent_base + static_cast<size_t>(slot) * static_cast<size_t>(latent_elems);

    int any_miss = 0;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < k; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t id = ids[i];
        dst_ids[i] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }

    if (__syncthreads_or(any_miss)) {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < latent_elems; i += static_cast<int32_t>(blockDim.x)) {
            dst_latent[i] = latent_bf16[i];
        }
        // Fence 1: order latent + id payload writes to host-visible memory before doorbell increment.
        __threadfence_system();
    } else if (static_cast<int32_t>(threadIdx.x) < k) {
        // Fence 1 (all-hit path): order id payload writes before doorbell increment.
        __threadfence_system();
    }
    __syncthreads();

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        // Increment-only doorbell: NEVER assign a host-captured literal value. Exactly one thread of the
        // single publishing block (block 0) rings it; every other block only fences and barriers.
        volatile uint32_t* vseq = seq_word;
        *vseq = *vseq + 1u;
        // Fence 2: flush volatile doorbell store out of GPU L2 immediately on RDNA2/RDNA4.
        __threadfence_system();
    }
}

/// Fused wait + scatter helper: spins until `*flag_word >= target_value` (with WDDM TDR escape),
/// issues `__threadfence_system()`, and scatters CPU-computed rows from mapped `y_cpu_mapped`
/// into `dst_rows[row_indices[r], :]`. Negative `row_indices[r]` entries are skipped (VRAM hits).
STRATA_DMA_D void wait_flag_ge_scatter_rows_device(
    const volatile uint32_t* flag_word,
    uint32_t target_value,
    const volatile float* __restrict__ y_cpu_mapped,
    float* __restrict__ dst_rows,
    const int32_t* __restrict__ row_indices,
    int32_t n_rows,
    int32_t row_elems,
    uint64_t timeout_ns,
    uint32_t* __restrict__ timeout_err_word) noexcept {
    if (threadIdx.x == 0u && flag_word != nullptr) {
#if defined(__HIPCC__) && defined(_WIN32)
        if (timeout_ns == 0ull || timeout_ns > kWddmTdrEscapeNs) timeout_ns = kWddmTdrEscapeNs;
#endif
        const uint64_t t0 = (timeout_ns != 0ull) ? dma_device_clock_ns() : 0ull;
        uint32_t iter = 0u;
        while (*flag_word < target_value) {
            dma_spin_pause_device();
            ++iter;
            if (timeout_ns != 0ull && (iter & 255u) == 0u && (dma_device_clock_ns() - t0) > timeout_ns) {
                if (timeout_err_word != nullptr) {
                    volatile uint32_t* verr = timeout_err_word;
                    *verr = 1u;
                    __threadfence_system();
                }
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    if (y_cpu_mapped == nullptr || dst_rows == nullptr || n_rows <= 0 || row_elems <= 0) return;

    for (int32_t r = static_cast<int32_t>(blockIdx.x); r < n_rows; r += static_cast<int32_t>(gridDim.x)) {
        const int32_t dst_r = (row_indices != nullptr) ? row_indices[r] : r;
        if (dst_r < 0) continue;
        const volatile float* src = y_cpu_mapped + static_cast<size_t>(r) * static_cast<size_t>(row_elems);
        float* dst = dst_rows + static_cast<size_t>(dst_r) * static_cast<size_t>(row_elems);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < row_elems; i += static_cast<int32_t>(blockDim.x)) {
            dst[i] = src[i];
        }
    }
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

// ---- Host-Side Zero-Alloc Decode Classifier & Doorbell Watchdog ----

namespace host_detail {

inline void host_store_fence() noexcept {
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_sfence();
#elif defined(__aarch64__)
    __asm__ __volatile__("dmb oshst" ::: "memory");
#endif
#endif
}

}  // namespace host_detail

/// Result view populated in-place inside ClassifyScratch (zero heap allocations per decode step).
struct ClassifyResult {
    uint32_t hit_count = 0u;
    uint32_t miss_count = 0u;
    uint32_t promote_count = 0u;
    uint32_t touched_count = 0u;
    const int32_t* hit_experts = nullptr;     // [hit_count]
    const int32_t* hit_slots = nullptr;       // [hit_count]
    const int32_t* miss_experts = nullptr;    // [miss_count]
    const int32_t* promote_experts = nullptr; // [promote_count]
};

/// Pre-allocated flat scratch buffers for O(touched) decode-time residency classification and
/// bounded O(1)/sampled VRAM cache victim selection. Call `init()` once; `classify()` and
/// `pick_victim()` perform ZERO heap allocations.
class ClassifyScratch {
public:
    static constexpr uint32_t kDefaultVictimSample = 8u;

    void init(uint32_t max_experts, uint32_t max_vram_slots, uint32_t max_k) {
        max_experts_ = max_experts;
        max_vram_slots_ = max_vram_slots;
        max_k_ = max_k;
        seen_stamp_.assign(max_experts_, 0u);
        touched_list_.assign(max_k_, 0);
        hit_experts_.assign(max_k_, 0);
        hit_slots_.assign(max_k_, -1);
        miss_experts_.assign(max_k_, 0);
        promote_experts_.assign(max_k_, 0);
        cur_stamp_ = 1u;
        clock_hand_ = 0u;
        last_touched_ = 0u;
    }

    ClassifyResult classify(const int32_t* routed_ids,
                            uint32_t k,
                            const int32_t* res_slot,
                            const uint8_t* slot_copy_complete,
                            const uint32_t* expert_hits,
                            uint32_t promote_threshold,
                            PromoPolicy policy) noexcept {
        for (uint32_t i = 0u; i < last_touched_; ++i) {
            const int32_t e = touched_list_[i];
            if (e >= 0 && static_cast<uint32_t>(e) < max_experts_) seen_stamp_[static_cast<size_t>(e)] = 0u;
        }
        last_touched_ = 0u;
        if (++cur_stamp_ == 0u) cur_stamp_ = 1u;

        const uint32_t n = (k < max_k_) ? k : max_k_;
        uint32_t n_hit = 0u, n_miss = 0u, n_promo = 0u;

        for (uint32_t i = 0u; i < n; ++i) {
            const int32_t e = routed_ids[i];
            if (e < 0 || static_cast<uint32_t>(e) >= max_experts_) continue;
            const size_t ue = static_cast<size_t>(e);
            if (seen_stamp_[ue] == cur_stamp_) continue;
            seen_stamp_[ue] = cur_stamp_;
            touched_list_[last_touched_++] = e;

            const int32_t slot = (res_slot != nullptr) ? res_slot[ue] : -1;
            bool usable = false;
            if (slot >= 0 && static_cast<uint32_t>(slot) < max_vram_slots_) {
                const bool done = (slot_copy_complete == nullptr) || (slot_copy_complete[slot] != 0u);
                usable = promo_slot_usable_now(policy, done);
            }
            if (usable) {
                hit_experts_[n_hit] = e;
                hit_slots_[n_hit] = slot;
                ++n_hit;
            } else {
                miss_experts_[n_miss++] = e;
                const uint32_t hits = (expert_hits != nullptr) ? expert_hits[ue] : 0u;
                if (slot < 0 && hits >= promote_threshold) promote_experts_[n_promo++] = e;
            }
        }

        return ClassifyResult{
            n_hit, n_miss, n_promo, last_touched_,
            hit_experts_.data(), hit_slots_.data(), miss_experts_.data(), promote_experts_.data()};
    }

    /// Bounded O(1)/sampled victim picker across `slot_count` elastic VRAM slots.
    /// DeterministicWait ignores `slot_copy_complete`; AsyncPoll skips slots whose copy is still running.
    int32_t pick_victim(uint32_t slot_count,
                        const uint32_t* slot_scores,
                        const uint8_t* slot_pinned,
                        const uint8_t* slot_copy_complete,
                        PromoPolicy policy,
                        uint32_t sample_k = kDefaultVictimSample) noexcept {
        if (slot_count == 0u) return -1;
        const uint32_t probes = (sample_k == 0u) ? 1u : (sample_k < slot_count ? sample_k : slot_count);
        int32_t best_slot = -1;
        uint32_t best_score = std::numeric_limits<uint32_t>::max();
        const uint32_t start = clock_hand_ % slot_count;

        for (uint32_t p = 0u; p < probes; ++p) {
            const uint32_t s = (start + p) % slot_count;
            if (slot_pinned != nullptr && slot_pinned[s] != 0u) continue;
            if (policy == PromoPolicy::AsyncPoll && slot_copy_complete != nullptr && slot_copy_complete[s] == 0u) {
                continue;
            }
            const uint32_t sc = (slot_scores != nullptr) ? slot_scores[s] : 0u;
            if (best_slot < 0 || sc < best_score) {
                best_score = sc;
                best_slot = static_cast<int32_t>(s);
            }
        }
        clock_hand_ = (start + probes) % slot_count;
        return best_slot;
    }

    uint32_t clock_hand() const noexcept { return clock_hand_; }
    void reset_clock_hand() noexcept { clock_hand_ = 0u; }

private:
    uint32_t max_experts_ = 0u, max_vram_slots_ = 0u, max_k_ = 0u;
    uint32_t cur_stamp_ = 1u, clock_hand_ = 0u, last_touched_ = 0u;
    std::vector<uint32_t> seen_stamp_;
    std::vector<int32_t> touched_list_, hit_experts_, hit_slots_, miss_experts_, promote_experts_;
};

/// Host watchdog ensuring GPU spin-wait kernels always release on timeout or unwind.
class DoorbellWatchdog {
public:
    static constexpr uint32_t kMaxFlags = 8u;
    using DrainFn = bool (*)(void* ctx, int32_t timeout_ms);

    void clear() noexcept {
        flag_count_ = 0u;
        for (uint32_t i = 0u; i < kMaxFlags; ++i) flags_[i] = nullptr;
        drain_fn_ = nullptr;
        drain_ctx_ = nullptr;
        released_.store(false, std::memory_order_release);
    }

    bool register_flag(uint32_t* flag_ptr) noexcept {
        if (flag_ptr == nullptr || flag_count_ >= kMaxFlags) return false;
        flags_[flag_count_++] = flag_ptr;
        return true;
    }

    void set_drain_callback(DrainFn fn, void* ctx) noexcept {
        drain_fn_ = fn;
        drain_ctx_ = ctx;
    }

    static void raise_flag_monotonic(uint32_t* flag_ptr, uint32_t value) noexcept {
        if (flag_ptr == nullptr) return;
        volatile uint32_t* vf = flag_ptr;
        if (*vf < value) {
            host_detail::host_store_fence();
            *vf = value;
            host_detail::host_store_fence();
        }
    }

    /// Raise every registered mapped flag to UINT32_MAX, issue a host store fence, and drain streams.
    bool release_gpu_waits(int32_t timeout_ms = 5000) noexcept {
        released_.store(true, std::memory_order_release);
        for (uint32_t i = 0u; i < flag_count_; ++i) {
            if (flags_[i] != nullptr) {
                volatile uint32_t* vf = flags_[i];
                *vf = kDoorbellReleaseSentinel;
            }
        }
        host_detail::host_store_fence();
        return (drain_fn_ != nullptr) ? drain_fn_(drain_ctx_, timeout_ms) : true;
    }

    bool released() const noexcept { return released_.load(std::memory_order_acquire); }
    uint32_t registered_count() const noexcept { return flag_count_; }

private:
    uint32_t* flags_[kMaxFlags] = {nullptr};
    uint32_t flag_count_ = 0u;
    DrainFn drain_fn_ = nullptr;
    void* drain_ctx_ = nullptr;
    std::atomic<bool> released_{false};
};

/// RAII unwind guard calling DoorbellWatchdog::release_gpu_waits() unless disarmed before scope exit.
class WatchdogGuard {
public:
    explicit WatchdogGuard(DoorbellWatchdog* wd, int32_t timeout_ms = 5000) noexcept
        : wd_(wd), timeout_ms_(timeout_ms), armed_(wd != nullptr) {}
    ~WatchdogGuard() {
        if (armed_ && wd_ != nullptr) (void) wd_->release_gpu_waits(timeout_ms_);
    }
    WatchdogGuard(const WatchdogGuard&) = delete;
    WatchdogGuard& operator=(const WatchdogGuard&) = delete;
    void disarm() noexcept { armed_ = false; }

private:
    DoorbellWatchdog* wd_ = nullptr;
    int32_t timeout_ms_ = 5000;
    bool armed_ = false;
};

}  // namespace strata::primitives::async_expert_dma
