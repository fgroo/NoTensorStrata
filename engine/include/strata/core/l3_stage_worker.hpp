// include/strata/core/l3_stage_worker.hpp
// Step 1 (Idea 1.2): Pre-mixer AVX2 router lookahead + multi-threaded 96 MB 3D V-Cache (L3) staging.
// - Intra-window (layers 0..46): computes h_x * W_router[l+1]^T in ~12 us via AVX2 INT8 dot products,
//   identifies predicted non-resident (h_res < 0) top-k experts for layer l+1 (and l+2 if time remains),
//   and strip-mines 64 KiB chunks into L2/L3 (_MM_HINT_T1 + 4 KiB TLB page touch) across worker threads
//   until the GPU rings *h_seq >= next_want (preempting in < 2.5 us).
// - Window-boundary (layer 47 -> layers 0..4): returns to batch_serve in < 2 us so head + mtp.draft
//   launch immediately, while background workers asynchronously stage up to 48 cold blobs (80 MiB cap)
//   from layers 0..4 into the 96 MB 3D V-Cache during the 9.36 ms head + draft GPU phase.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::core {

class L3LookaheadStager {
public:
    static constexpr int kMaxLayers         = 64;
    static constexpr int kNumExperts        = 512;
    static constexpr int kHiddenDim         = 2560;
    static constexpr int kMaxTokens         = 8;
    static constexpr int kLookaheadTopK     = 12; // Top-12 covers the cos(H_l, H_{l+1}) > 0.92 boundary for top-10
    static constexpr size_t kChunkBytes     = 64ULL * 1024ULL;
    static constexpr size_t kWindowCapBlobs = 48; // 48 * 1.66 MiB = 79.7 MiB <= 96 MiB 5800X3D L3 V-Cache
    static constexpr int kEarlyLayers       = 5;  // Layers 0..4 staged at window boundary

    // Callback returning {blob_ptr, blob_bytes} for (layer, expert_id) in host RAM
    using BlobResolverFn = const uint8_t* (*)(void* ctx, int64_t layer, int64_t expert_id, size_t* out_bytes);

    L3LookaheadStager() {
        const char* env_on = std::getenv("STRATA_L3_LOOKAHEAD");
        enabled_ = (env_on != nullptr && std::atoi(env_on) != 0);  // matches runtime/flags.json default=0 (opt-in; default-ON stalled qwen38fn waitA by ~37 ms/window)
        if (!enabled_) return;

        const char* env_w = std::getenv("STRATA_L3_WORKERS");
        const int nw = (env_w != nullptr && std::atoi(env_w) > 0) ? std::min(std::atoi(env_w), 8) : 4;
        stop_.store(false, std::memory_order_relaxed);
        for (int i = 0; i < nw; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ~L3LookaheadStager() {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    bool enabled() const noexcept { return enabled_; }

    // Register layer l's router weight tensor (512 x 2560) in FP32, BF16 (type_id 30), or FP16 (type_id 1).
    // Quantizes rows once to symmetric INT8 so lookahead dot products take ~12 us.
    void set_router_weights(int layer, const void* raw_weights, int ggml_type_id) {
        if (layer < 0 || layer >= kMaxLayers || raw_weights == nullptr) return;
        if (router_ready_[layer].load(std::memory_order_acquire)) return;

        std::vector<int8_t>& q8 = router_q8_[layer];
        std::vector<float>&  sc = router_scale_[layer];
        q8.resize((size_t) kNumExperts * kHiddenDim);
        sc.resize(kNumExperts);

        for (int e = 0; e < kNumExperts; ++e) {
            float row_f[kHiddenDim];
            const size_t base = (size_t) e * kHiddenDim;
            if (ggml_type_id == 0) { // F32
                std::memcpy(row_f, (const float*) raw_weights + base, sizeof(row_f));
            } else if (ggml_type_id == 30) { // BF16
                const uint16_t* p = (const uint16_t*) raw_weights + base;
                for (int j = 0; j < kHiddenDim; ++j) {
                    const uint32_t bits = (uint32_t) p[j] << 16;
                    std::memcpy(&row_f[j], &bits, sizeof(float));
                }
            } else if (ggml_type_id == 1) { // FP16
                const uint16_t* p = (const uint16_t*) raw_weights + base;
                for (int j = 0; j < kHiddenDim; ++j) {
#if defined(__F16C__)
                    row_f[j] = _cvtsh_ss(p[j]);
#else
                    const uint32_t h = p[j];
                    const uint32_t s = (h & 0x8000u) << 16;
                    const uint32_t exp = (h >> 10) & 0x1Fu;
                    const uint32_t man = h & 0x03FFu;
                    const uint32_t u = (exp == 0) ? s : (s | ((exp + 112u) << 23) | (man << 13));
                    std::memcpy(&row_f[j], &u, sizeof(float));
#endif
                }
            } else {
                return;
            }
            float amax = 0.0f;
            for (int j = 0; j < kHiddenDim; ++j) amax = std::max(amax, std::fabs(row_f[j]));
            const float d = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            sc[e] = d;
            int8_t* dst = q8.data() + base;
            for (int j = 0; j < kHiddenDim; ++j) {
                const int v = (int) std::lrintf(row_f[j] * id);
                dst[j] = (int8_t) std::max(-127, std::min(127, v));
            }
        }
        router_ready_[layer].store(true, std::memory_order_release);
    }

    void set_blob_resolver(BlobResolverFn fn, void* ctx) noexcept {
        resolver_fn_  = fn;
        resolver_ctx_ = ctx;
    }

    // Call right BEFORE pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + k) in Verifier::batch_serve
    // so any background window-boundary prefetch immediately yields all L3 bandwidth to the active pool.
    void on_layer_start(int64_t layer, const int32_t* h_ids, int S, int k, const int32_t* h_res) noexcept {
        pool_busy_.store(true, std::memory_order_release);
        recall_observe(layer, h_ids, S, k, h_res);
        // Record actual cold misses of Layers 0..4 so the window-boundary stager has exact hot-miss history
        if (layer >= 0 && layer < kEarlyLayers && h_ids != nullptr && h_res != nullptr) {
            const int32_t* res_l = h_res + layer * kNumExperts;
            int n = 0;
            uint64_t seen[8] = {};
            const int total = std::min(S, kMaxTokens) * k;
            for (int i = 0; i < total && n < 32; ++i) {
                const int e = h_ids[i];
                if ((unsigned) e < (unsigned) kNumExperts && res_l[e] < 0) {
                    const uint64_t bit = 1ULL << (e & 63);
                    if (!(seen[e >> 6] & bit)) {
                        seen[e >> 6] |= bit;
                        early_misses_[layer][n++] = (int16_t) e;
                    }
                }
            }
            early_miss_cnt_[layer] = n;
        }
    }

    // Call at the g_l3pred site in Verifier::batch_serve (right after *(volatile uint32_t*) h_flag_ = want):
    // - If layer + 1 < le: runs lookahead router on h_x for layer + 1 and prefetches until *h_seq >= next_want.
    // - If layer + 1 == le (end of window, Layer 47): queues Layers 0..4 onto background workers and returns
    //   immediately so head + mtp.draft are never delayed.
    void on_layer_done(
        int64_t layer,
        int64_t le,
        const float* h_x,
        int S,
        const int32_t* h_ids,
        int k,
        const int32_t* h_res,
        volatile uint32_t* h_seq,
        uint32_t next_want) noexcept
    {
        pool_busy_.store(false, std::memory_order_release);
        if (!enabled_ || resolver_fn_ == nullptr || h_res == nullptr) return;

        // Case A: End of verify window (Layer 47 done) -> Async window-boundary staging during head + mtp.draft
        if (layer + 1 >= le) {
            ++windows_seen_;
            int n_blobs = 0;
            for (int l = 0; l < kEarlyLayers && l < le && n_blobs < (int) kWindowCapBlobs; ++l) {
                const int cnt = early_miss_cnt_[l];
                for (int i = 0; i < cnt && n_blobs < (int) kWindowCapBlobs; ++i) {
                    size_t bsz = 0;
                    const uint8_t* ptr = resolver_fn_(resolver_ctx_, l, early_misses_[l][i], &bsz);
                    if (ptr != nullptr && bsz > 0) {
                        queue_blobs_[n_blobs] = ptr;
                        queue_bytes_[n_blobs] = bsz;
                        ++n_blobs;
                    }
                }
            }
            if (n_blobs > 0) {
                dispatch_queue(n_blobs, nullptr, 0, true /* async_only */);
            }
            return;
        }

        // Case B: Intra-window (Layers 0..46) -> Predict Layer (layer + 1) misses from h_x and stage until doorbell
        if (h_seq != nullptr && *h_seq >= next_want) return;

        const int64_t next_l = layer + 1;
        int n_blobs = build_lookahead_blobs(next_l, h_x, S, h_res, 0);

        // If layer + 2 is also valid and we have room under 24 blobs, append layer + 2's predicted misses behind layer + 1
        if (next_l + 1 < le && n_blobs < 16) {
            n_blobs = build_lookahead_blobs(next_l + 1, h_x, S, h_res, n_blobs);
        }

        if (n_blobs > 0) {
            // x3d integration note: async_only=true — the caller must NOT drain synchronously here.
            // Measured: a synchronous caller drain inside batch_serve delays ring_now() (which sits right
            // after this call) and grows GPU-reach wait by ~+4.4 ms/window. The background workers stage
            // the same blobs and yield instantly at the next on_layer_start (pool_busy_).
            dispatch_queue(n_blobs, h_seq, next_want, true /* async: workers only, batch_serve returns now */);
        }
    }

private:
    int build_lookahead_blobs(int64_t target_l, const float* h_x, int S, const int32_t* h_res, int n_blobs) noexcept {
        if (target_l < 0 || target_l >= kMaxLayers || h_x == nullptr || S <= 0) return n_blobs;
        if (!router_ready_[target_l].load(std::memory_order_acquire)) { pred_cnt_[target_l] = 0; return n_blobs; }
        pred_cnt_[target_l] = 0;   // 2.2 study: this build's predictions replace the previous ones

        const int n_tok = std::min(S, kMaxTokens);
        // Quantize h_x [n_tok, 2560] to uint8 + sign offset or signed int8
        alignas(32) int8_t x_q8[kMaxTokens][kHiddenDim];
        for (int t = 0; t < n_tok; ++t) {
            const float* xr = h_x + (size_t) t * kHiddenDim;
            float amax = 0.0f;
            for (int j = 0; j < kHiddenDim; ++j) amax = std::max(amax, std::fabs(xr[j]));
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            for (int j = 0; j < kHiddenDim; ++j) {
                const int v = (int) std::lrintf(xr[j] * id);
                x_q8[t][j] = (int8_t) std::max(-127, std::min(127, v));
            }
        }

        const int8_t* w_q8 = router_q8_[target_l].data();
        const float*  w_sc = router_scale_[target_l].data();
        const int32_t* res_l = h_res + target_l * kNumExperts;

        uint64_t picked_mask[8] = {};
        for (int t = 0; t < n_tok; ++t) {
            // Find top-kLookaheadTopK over all 512 experts, then keep those with res_l[e] < 0
            float top_v[kLookaheadTopK];
            int   top_i[kLookaheadTopK];
            for (int r = 0; r < kLookaheadTopK; ++r) { top_v[r] = -1e30f; top_i[r] = -1; }

            for (int e = 0; e < kNumExperts; ++e) {
                const float logit = dot_i8_2560(x_q8[t], w_q8 + (size_t) e * kHiddenDim) * w_sc[e];
                if (logit > top_v[kLookaheadTopK - 1]) {
                    int pos = kLookaheadTopK - 1;
                    while (pos > 0 && logit > top_v[pos - 1]) {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_v[pos] = logit;
                    top_i[pos] = e;
                }
            }
            for (int r = 0; r < kLookaheadTopK; ++r) {
                const int e = top_i[r];
                if (e >= 0 && res_l[e] < 0) {
                    const uint64_t bit = 1ULL << (e & 63);
                    if (!(picked_mask[e >> 6] & bit) && n_blobs < 32) {
                        picked_mask[e >> 6] |= bit;
                        if (pred_cnt_[target_l] < 32) pred_ids_[target_l][pred_cnt_[target_l]++] = (int16_t) e;
                        size_t bsz = 0;
                        const uint8_t* ptr = resolver_fn_(resolver_ctx_, target_l, e, &bsz);
                        if (ptr != nullptr && bsz > 0) {
                            queue_blobs_[n_blobs] = ptr;
                            queue_bytes_[n_blobs] = bsz;
                            ++n_blobs;
                        }
                    }
                }
            }
        }
        return n_blobs;
    }

    static float dot_i8_2560(const int8_t* a, const int8_t* b) noexcept {
#if defined(__AVX2__)
        __m256i acc = _mm256_setzero_si256();
        const __m256i ones = _mm256_set1_epi16(1);
        for (int j = 0; j < kHiddenDim; j += 32) {
            const __m256i va = _mm256_loadu_si256((const __m256i*) (a + j));
            const __m256i vb = _mm256_loadu_si256((const __m256i*) (b + j));
            // Signed x Signed via abs/sign trick for vpmaddubsw
            const __m256i ua = _mm256_abs_epi8(va);
            const __m256i sb = _mm256_sign_epi8(vb, va);
            const __m256i p16 = _mm256_maddubs_epi16(ua, sb);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
        }
        const __m128i lo = _mm256_castsi256_si128(acc);
        const __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return (float) _mm_cvtsi128_si32(s);
#else
        int32_t sum = 0;
        for (int j = 0; j < kHiddenDim; ++j) sum += (int32_t) a[j] * (int32_t) b[j];
        return (float) sum;
#endif
    }

    void dispatch_queue(int n_blobs, volatile uint32_t* h_seq, uint32_t next_want, bool async_only) noexcept {
        int total_chunks = 0;
        for (int i = 0; i < n_blobs; ++i) {
            const int c = (int) ((queue_bytes_[i] + kChunkBytes - 1) / kChunkBytes);
            blob_chunk_end_[i] = total_chunks + c;
            total_chunks += c;
        }
        active_blobs_.store(n_blobs, std::memory_order_relaxed);
        active_chunks_.store(total_chunks, std::memory_order_relaxed);
        next_chunk_.store(0, std::memory_order_relaxed);
        active_seq_.store(h_seq, std::memory_order_relaxed);
        active_want_.store(next_want, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();

        if (!async_only) {
            drain_chunks(h_seq, next_want);
        }
    }

    void drain_chunks(volatile uint32_t* h_seq, uint32_t next_want) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        const int n_blobs = active_blobs_.load(std::memory_order_acquire);
        const int total_chunks = active_chunks_.load(std::memory_order_acquire);
        if (n_blobs <= 0 || total_chunks <= 0) return;

        int bi = 0;
        while (!pool_busy_.load(std::memory_order_acquire)) {
            if (h_seq != nullptr && *h_seq >= next_want) break;
            const int cid = next_chunk_.fetch_add(1, std::memory_order_relaxed);
            if (cid >= total_chunks) break;

            while (bi + 1 < n_blobs && cid >= blob_chunk_end_[bi]) ++bi;
            const int prev_end = (bi == 0) ? 0 : blob_chunk_end_[bi - 1];
            const size_t off0 = (size_t) (cid - prev_end) * kChunkBytes;
            const size_t bsz  = queue_bytes_[bi];
            const size_t off1 = std::min(off0 + kChunkBytes, bsz);
            const uint8_t* p   = queue_blobs_[bi] + off0;
            const uint8_t* end = queue_blobs_[bi] + off1;

            // Touch 1 byte per 4 KiB page so Zen 3 populates dTLB entries before _mm_prefetch
            for (const uint8_t* tp = p; tp < end; tp += 4096) {
                (void) *(volatile const uint8_t*) tp;
            }
            for (; p + 512 <= end; p += 512) {
                _mm_prefetch(reinterpret_cast<const char*>(p +   0), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(p +  64), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(p + 128), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(p + 192), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(p + 256), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(p + 320), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(p + 384), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(p + 448), _MM_HINT_T1);
            }
            for (; p < end; p += 64) {
                _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T1);
            }
        }
#else
        (void) h_seq; (void) next_want;
#endif
    }

    void worker_loop() {
        uint64_t seen_epoch = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return stop_.load(std::memory_order_relaxed) ||
                           epoch_.load(std::memory_order_acquire) != seen_epoch;
                });
                if (stop_.load(std::memory_order_relaxed)) break;
                seen_epoch = epoch_.load(std::memory_order_acquire);
            }
            drain_chunks(active_seq_.load(std::memory_order_relaxed),
                         active_want_.load(std::memory_order_relaxed));
        }
    }

    bool enabled_ = true;
    std::atomic<bool> stop_{false};
    std::atomic<bool> pool_busy_{false};
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> epoch_{0};

    std::atomic<bool> router_ready_[kMaxLayers]{};
    std::vector<int8_t> router_q8_[kMaxLayers];
    std::vector<float>  router_scale_[kMaxLayers];

    BlobResolverFn resolver_fn_ = nullptr;
    void*          resolver_ctx_ = nullptr;

    int16_t early_misses_[kEarlyLayers][32]{};
    int     early_miss_cnt_[kEarlyLayers]{};

    const uint8_t* queue_blobs_[kWindowCapBlobs]{};
    size_t         queue_bytes_[kWindowCapBlobs]{};
    int            blob_chunk_end_[kWindowCapBlobs]{};

    // batch-14 2.2 study: predicted-vs-true VRAM-miss recall at K_pre in {10,12,14,16}
public:
    static constexpr int kRecallK[4] = {10, 12, 14, 16};
    int16_t pred_ids_[kMaxLayers][32]{};
    int     pred_cnt_[kMaxLayers]{};
    int64_t recall_events_ = 0;
    int64_t recall_true_[4]{};
    int64_t recall_hit_[4]{};
    int64_t windows_seen_ = 0;

    // Called from on_layer_start: the TRUE routed ids for this layer are here; the prediction
    // was stored by the previous on_layer_done (build_lookahead_blobs).  Recall counts only
    // VRAM-MISS experts (h_res < 0), unique across the window's tokens.
    void recall_observe(int64_t layer, const int32_t* h_ids, int S, int k, const int32_t* h_res) noexcept {
        if (layer < 0 || layer >= kMaxLayers || h_ids == nullptr || h_res == nullptr) return;
        const int pc = pred_cnt_[layer];
        if (pc <= 0) return;   // layer 0 (window boundary) or router not ready: no prediction stored
        const int32_t* res_l = h_res + layer * kNumExperts;
        uint64_t true_mask[8] = {};
        int n_true = 0;
        const int total = std::min(S, kMaxTokens) * k;
        for (int i = 0; i < total; ++i) {
            const int e = h_ids[i];
            if ((unsigned) e < (unsigned) kNumExperts && res_l[e] < 0) {
                const uint64_t bit = 1ULL << (e & 63);
                if (!(true_mask[e >> 6] & bit)) {
                    true_mask[e >> 6] |= bit;
                    // count the expert against every K bucket whose top-K contains it
                    for (int b = 0; b < 4; ++b) {
                        const int kk = kRecallK[b];
                        for (int j = 0; j < pc && j < kk; ++j) {
                            if (pred_ids_[layer][j] == e) { ++recall_hit_[b]; break; }
                        }
                    }
                    ++n_true;
                }
            }
        }
        for (int b = 0; b < 4; ++b) recall_true_[b] += n_true;
        ++recall_events_;
        pred_cnt_[layer] = 0;
        if (recall_events_ % 800 == 0) recall_dump();
    }

    void recall_dump() const noexcept {
        std::fprintf(stderr, "strata l3-lookahead recall: %lld layer-events (%lld windows):",
                     (long long) recall_events_, (long long) windows_seen_);
        for (int b = 0; b < 4; ++b) {
            const double r = recall_true_[b] > 0 ? (double) recall_hit_[b] / (double) recall_true_[b] : 0.0;
            std::fprintf(stderr, "  K=%d: %.1f%% (%lld/%lld)", kRecallK[b], 100.0 * r,
                         (long long) recall_hit_[b], (long long) recall_true_[b]);
        }
        std::fprintf(stderr, "\n");
    }


    std::atomic<int> active_blobs_{0};
    std::atomic<int> active_chunks_{0};
    std::atomic<int> next_chunk_{0};
    std::atomic<volatile uint32_t*> active_seq_{nullptr};
    std::atomic<uint32_t> active_want_{0};
};

inline L3LookaheadStager& global_l3_stager() {
    static L3LookaheadStager instance;
    return instance;
}

} // namespace strata::core
