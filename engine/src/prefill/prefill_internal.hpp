// src/prefill/prefill_internal.hpp - private declarations shared between prefill.cpp and peeled prefill_*.cpp TUs.
#pragma once

#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
#ifndef STRATA_PF_OWN_ONLY
#define STRATA_PF_OWN_ONLY 1
#endif
#endif

// Peeled here from prefill.cpp (verbatim, made inline constexpr): every peeled TU agrees with the monolith on
// whether this engine has no MMQ (own_only_line.hpp's peer_keeps_mmq then always declines --peer-device's share).
inline constexpr bool kPfOwnOnlyBuild =
#if defined(STRATA_PF_OWN_ONLY)
    true;
#else
    false;
#endif

#include "strata/core/expert_source.hpp"
#include "strata/ext_hooks.hpp"   // the typed extension seams (S1 in prefill.cpp, S2 in prefill_attn.cpp); OFF = empty inlines
#include "strata/core/geometry.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/moe_ws.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/own_only_line.hpp"
#include "strata/prefill/switch_point_rule.hpp"
#include "strata/prefill/timer_marks.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {
class LayerView;
struct WeightRef;
}  // namespace strata::core

namespace strata::prefill {

inline constexpr int64_t kPeerNE = strata::core::kCompiledGeometry.n_expert;

// #828: STRATA_TEST_PAGEABLE=1 makes every pinned host allocation with a pageable fallback in Prefill::init fail, so the
// fallbacks (what an LXC container's memlock limit forces) run on a PC that can pin - for ASan / MALLOC_CHECK_=3 runs.
inline bool force_pageable() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}

// Peeled here from prefill.cpp (verbatim, made inline): the PLE opt-ins that prefill_warm.cpp's init and the
// monolith's run_impl both read.
// STRATA_PLE_COMPACT=1 (opt-in): the prompt chunk's PLE rows go up raw and are dequantized on the device (IQ4_NL tables
// held in memory); the same floats as the host dequant, 7x fewer bytes over PCIe
inline bool ple_compact_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PLE_COMPACT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PLE_COPY_STREAM=1 (opt-in, with PLE_COMPACT): the raw rows go up on a stream of their own instead of the compute
// stream, which otherwise idles for the DMA (4.7 MB a 3K chunk = 2.9 ms on a Gen2 x4 link); the same bytes and kernels
inline bool ple_copy_stream_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PLE_COPY_STREAM"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// #1057: the Stager threads wait by sleeping (atomic wait, blocking-sync events) instead of a yield spin.  On Linux the
// spinners starved a pinned host thread (DGX Spark IQ3_S 8K prompt 91 -> 1,222 tok/s with sleeping waits); on Windows
// the 5070 read an 8K Q2_0 prompt 1.2% slower with them (1,469.5 -> 1,452 tok/s, 10 pairs), so they stay spinning
// there.  Same output either way.  STRATA_STAGER_SLEEP=1/0 forces either.
inline bool stager_sleep() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_STAGER_SLEEP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(_WIN32)
        return false;
#else
        return true;
#endif
    }();
    return v;
}

struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    HandWorker();
    std::future<bool> submit(std::packaged_task<bool()> job);
    ~HandWorker();
};

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // pp-opt: the jobs a thread claims at once (STRATA_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    // layer-major prefill: a job the routing turned out not to need (`skip`) is not read once nobody has claimed it
    std::unique_ptr<std::atomic<char>[]> skipped;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads);
    ~Stager();
    void work();
    int claim(uint32_t g, int want, int& k);
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js);
    /// Layer-major prefill: job j's bytes are not needed after all (the routing skipped the expert) - a thread that has not
    /// started it yet marks it ready without reading.  Never waited for, so its buffer's content does not matter.
    void skip(int j);
    /// Layer-major prefill, before wait(j): the launching thread stages its jobs in increasing order, so a job below j
    /// it has not issued was skipped and never gets a DMA - the watermark moves to j.  A skipped job is never issued,
    /// so without this a routed job after about a ring's depth of skipped ones waits for `issued` forever.
    void pass(int j);
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j);
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy);
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish();
};

// multi-GPU: the peer GPU's share of a prompt chunk's experts.  Per MoE layer the primary copies its normed
// activations over P2P, the peer quantizes the rows routed to the experts it holds, runs the same MMQ products the
// primary would (gathered from its own slots), and copies the result rows back into the primary's Dm rows - the rows
// are laid out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t ev_in = nullptr;    // on the primary: the activations and the row tables are ready
    cudaEvent_t ev_done = nullptr;  // on the peer: its rows have landed in the primary's Dm
    // multi-GPU: the result rows go back group by group on a second stream while the next group computes
    cudaStream_t s_out = nullptr;
    static constexpr int kGrpEv = kPeerNE / 16 + 2;
    cudaEvent_t ev_grp[kGrpEv] = {};
    bool out_pending = false;       // s_out may still read Dm (the next layer's products wait for it)
    bool out_pipe = true;
    // multi-GPU COMPACT: the peer's per-row buffers hold one GROUP's rows instead of the layer's (a group
    // = up to 16 experts and at most G rows), the result rows double-buffered: ~0.9 GB -> ~0.26 GB on the helper
    // card at 8192-token chunks, and no row cap (every peer-held expert's rows go to the peer).
    // STRATA_PF_PEER_COMPACT=0: the layer-sized buffers (the A/B).
    bool compact = true;
    int64_t G = 0;
    void *Xq_g = nullptr, *Hq_g = nullptr;
    void* fr_xq = nullptr;                // OWN-I8: peer's per-token q8_1 activations (T_max * (N/32) * 36)
    uint8_t* i8_rec = nullptr;            // OWN-I8: device launch record (i8grp::kRecBytes)
    float *GU_g = nullptr, *H_g = nullptr, *Dm_b[2] = {};
    cudaEvent_t ev_dm[2] = {};
    bool dm_live[2] = {};
    std::vector<std::pair<size_t, size_t>> groups;
    // multi-GPU PEER STREAMING: a share of the experts the primary would stream over ITS PCIe link in a
    // big chunk is streamed by the peer over its own link instead (into its own ring) and computed there - it halves
    // the primary's copy load and moves expert work to the card that idles through most of the MoE half.
    // STRATA_PF_PEER_STREAM = the share (0 = off), STRATA_PF_PEER_RING = its ring slots.
    double ps_frac = 0.0;
    int RP = 0;
    std::vector<uint8_t*> pstage;
    std::vector<cudaEvent_t> pcopied, pused;
    std::vector<char> plive;
    cudaStream_t s_cp = nullptr;
    struct PsEntry { int32_t l, e; const uint8_t* blob; };
    std::vector<PsEntry> pseq;            // this chunk's peer-streamed experts, layer by layer in id order
    std::vector<size_t> pseq_start;
    std::vector<char> ps_flag;            // [layer * NE + e]: streamed by the peer in this chunk
    size_t p_issued = 0, pk = 0;
    int64_t ps_experts = 0;
    float *mixed = nullptr, *GU = nullptr, *H = nullptr, *Dm = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    int32_t *src = nullptr, *bounds = nullptr, *ident = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    mmq::Context* run_ctx = nullptr;      // the context its products run in: ctx, or a layer split helper stage's
    // Without P2P (a layer split's helper) the activations and the result rows go through MAPPED pinned host buffers: the device that needs them reads them with a copy kernel.  A copy-engine
    // upload would queue behind the expert blobs that device's streams already hold (up to a ring of them, ~70 us
    // each - the grouping tables' reason for mapped memory too), and cudaMemcpyPeerAsync would be staged by the
    // driver.  `back_at` / `back_rows`: the rows this layer sends back.
    bool p2p = true;
    // The row table and the group bounds go the same way: the primary's are pinned for its own device only (or
    // pageable), and a copy from them on the peer's stream would hold up the host until that stream is idle.
    float* host_x = nullptr;              // T x N activations (mapped, portable)
    float* host_rows = nullptr;           // the peer's result rows (mapped, portable)
    int32_t* host_src = nullptr;          // the peer's rows' tokens (mapped, portable)
    int32_t* host_bounds = nullptr;       // its group bounds (mapped, portable)
    size_t host_x_cap = 0, host_rows_cap = 0, host_src_cap = 0;   // elements
    static constexpr size_t kHostBounds = 2 * (kPeerNE + kPeerNE / 16 + 2) + 64;
    int64_t back_at = 0, back_rows = 0;
    // SUMS (the host route's default, STRATA_PF_PEER_SUMS=0: rows): the peer adds its rows into one weighted sum per
    // token (`sum`, from the routing weights `wk` and each row's routed pair `pair`) and sends that back (`host_sum`,
    // T x N) instead of its rows (rows_peer x N, up to K times more over the primary's link); the primary's combine
    // adds it to its own experts' rows (eddoursul/Strata's second-GPU prompt path, f8de703).
    bool sums = false;
    cudaStream_t x_stream = nullptr;      // primary: the host route's copies beside its compute stream
    cudaEvent_t ev_x = nullptr;
    bool f16 = false;                     // the sums mode's transfers in FP16 (STRATA_PF_PEER_F16=0: FP32)
    // the sums in one launch per group (STRATA_PF_PEER_GATHER=0: per expert): per group [tokens | starts | rows] at
    // adds_at[g], built on the host from the rows' pairs, uploaded once per layer
    bool gather = false;
    int32_t *adds = nullptr, *host_adds = nullptr;
    size_t adds_cap = 0;
    std::vector<size_t> adds_at;
    std::vector<int32_t> ntok, tcur, touched;
    uint16_t *sum16 = nullptr, *host_x16 = nullptr, *host_sum16 = nullptr;
    float *sum = nullptr, *wk = nullptr;
    int32_t* pair = nullptr;
    float *host_w = nullptr, *host_sum = nullptr;
    int32_t* host_pair = nullptr;
    std::vector<int32_t> bounds_host;
    core::PinnedRing up_ring;             // #1996: this device's pageable uploads (bounds, routed rows) go up from pinned slots
    // APR (prism.hadamard): per layer, this device's copy of the down projection's sign vector (nullptr: identity or
    // not folded).  The gate/up input arrives already rotated (the primary sends its rotated copy, m.Xr).
    std::vector<const float*> had_sh;
    std::vector<void*> owned;
    int64_t layers = 0, experts = 0, rows = 0, over_cap = 0;   // stats
    ~PeerPrefill();
};

// #1712: a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned buffer.  A cudaMemcpyAsync
// from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one was seen to read stale
// step records that way.  The event holds the next upload back until the last one has left the buffer.  No pinned RAM:
// the copy is made from the caller's memory, as before.
struct PinnedUpload {
    int32_t* p = nullptr;
    size_t n = 0;
    cudaEvent_t ev = nullptr;
    void init(size_t count);
    bool upload(void* dst, const int32_t* src, size_t count, cudaStream_t s);
    void release();
};

// STRATA_PREFILL_WARM=1: chunks below stream_all_min() take the per-layer walk, where each layer's file-tier
// experts are page faults of the stager's few threads (128 KiB of read-ahead each).  This thread hands the source a
// layer's whole list at once (madvise(WILLNEED) - the drive sees one deep queue), and the next layer's list from
// the previous chunk while this layer computes.  Only warms pages: what the stager copies is unchanged.
struct PrefillWarmer {
    core::ExpertSource* src = nullptr;
    struct Job { int64_t layer; std::vector<int64_t> experts; };
    std::vector<Job> queue;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::thread thread;
    std::atomic<int64_t> warmed{0}, dropped{0};

    explicit PrefillWarmer(core::ExpertSource* s);
    ~PrefillWarmer();
    void submit(int64_t layer, std::vector<int64_t> experts);
};

// APR: the down projections' sign vectors on the current device (the peer's or the helper's), one per layer,
// resolved once at setup into P.had_sh, which a prompt chunk reads directly.
void peer_had_signs(PeerPrefill& P);


// ---- Shared geometry, padding, and scratch constants (peeled for prefill_plan.cpp) ----
constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr, K = strata::core::kCompiledGeometry.n_expert_used, NE = strata::core::kCompiledGeometry.n_expert;
constexpr int64_t C = strata::core::kCompiledGeometry.ssm_conv_channels, ZV = strata::core::kCompiledGeometry.ssm_value_dim, HV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int kEmbd = (int) strata::core::kCompiledGeometry.n_embd, kFF = (int) strata::core::kCompiledGeometry.n_ff, kFF2 = 2 * kFF;
constexpr int kNHead = (int) strata::core::kCompiledGeometry.n_head, kNKv = (int) strata::core::kCompiledGeometry.n_head_kv, kHeadDim = (int) strata::core::kCompiledGeometry.head_dim;
constexpr int kQW = kNHead * kHeadDim, kQFull = 2 * kQW, kKvW = kNKv * kHeadDim;
static_assert(kQW == strata::core::kCompiledGeometry.ssm_value_dim, "prefill: the attention width (heads x head_dim) and the GDN value width share the m.q / m.attn / m.attn_h buffers, so they must be equal");
constexpr int kIdxQHeads = (int) strata::core::kCompiledGeometry.idx_q_heads, kIdxK = (int) strata::core::kCompiledGeometry.idx_key_dim, kIdxQW = kIdxQHeads * kIdxK;

// Peeled here from prefill.cpp (verbatim, made inline): set_peer (prefill_stage.cpp) checks it per layer, and
// prefill.cpp's run_impl layer loop reads it too (the few-rows route).
inline bool peer_layer_i8_ok(int64_t l) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || l < 0 || (size_t) l >= lay.fmt.size()) return false;
    const auto& f = lay.fmt[(size_t) l];
    if (f.tail_off || f.had_gu || f.had_d || f.n_embd != N || f.n_ff != kFF) return false;
    const auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
    if (!(L.up_off == f.up_off && L.down_off == f.down_off && L.bytes == f.bytes)) return false;
    if (strata::kernels::native_expert_i8_prompt(L, (int64_t) 1 << 20)) return true;
    // BRIEF-45: a layer the int8 tile kernel does not cover but the GROUPED kernels do (IQ3_S = 21 as down) still
    // needs these buffers when the few-rows route is on.
    return strata::kernels::native_expert_i8_few_rows_limit() > 0 &&
           strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff);
}

constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
constexpr int STAGE_GRP = 32;
constexpr int64_t XN_PAD = 64;
constexpr int64_t ZV_PAD = 64;
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
constexpr size_t MMQ_TAIL = 4096;

// STRATA_PF_ALLOC_TRACE=1 (diagnostic, no behaviour change; round 0216): the free-memory figure (cudaMemGetInfo) around the prompt path's
// allocations, against what the code asked for, to see what `bytes_needed` does not count (RESULTS-STRIX2.md).
inline bool pf_alloc_trace() {
    static const bool on = [] { const char* e = std::getenv("STRATA_PF_ALLOC_TRACE"); return e != nullptr && e[0] == '1'; }();
    return on;
}
inline int64_t pf_free_mib() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return (int64_t) (f >> 20);
}
// one line: the free figure now, its drop since the last mark, and what the code itself asked for in between (MiB)
inline void pf_mark(const char* what, int64_t& last, uint64_t asked_bytes = 0) {
    if (!pf_alloc_trace()) return;
    const int64_t now = pf_free_mib();
    std::fprintf(stderr, "prefill alloc trace: %-44s free %7lld MiB, dropped %7lld MiB, asked %7lld MiB\n", what, (long long) now,
                 (long long) (last - now), (long long) (asked_bytes >> 20));
    last = now;
}

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint64_t tr_asked = 0, tr_n = 0;   ///< STRATA_PF_ALLOC_TRACE: the cudaMalloc takes' sizes, and how far the free figure fell over them
    int64_t tr_drop = 0;
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    uint64_t granule = 0;               ///< count_only: each take rounds up to this (cudaMalloc's 2 MiB pages: owned buffers)
    bool count_only = false;
    bool spill = false, spilled = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) {
            if (granule > 0) bytes = (bytes + granule - 1) / granule * granule;
            used += bytes;
            return nullptr;
        }
        if (base != nullptr && !spilled && used + bytes <= cap) {
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        if (base != nullptr && !spill) { ok = false; failed_bytes = bytes; return nullptr; }
        void* p = nullptr;
        const int64_t tr0 = pf_alloc_trace() ? pf_free_mib() : 0;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; failed_bytes = bytes; return nullptr; }
        if (pf_alloc_trace()) { tr_drop += tr0 - pf_free_mib(); tr_asked += bytes; ++tr_n; }
        spilled = true;
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

// Peeled here from prefill.cpp (verbatim, made inline): shared by prefill.cpp's carve and prefill_share.cpp's
// bytes_needed now that the share/ring/plan controls live in their own TU.
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
inline bool stage_own() { static const bool v = std::getenv("STRATA_KV_STAGE_OWN") != nullptr; return v; }
inline void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_nvfp4) {
        st.k_nvfp4 = o.take<uint8_t>(rows * strata::kernels::kv_nvfp4_bytes_per_head((int) s.head_dim), ok);
        st.v_nvfp4 = o.take<uint8_t>(rows * strata::kernels::kv_nvfp4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}



// ---- MMQ & buffer planning (defined in prefill_plan.cpp) ----
struct I8Count {
    int64_t layers = 0, layers_i8 = 0, ent = 0, ent_i8 = 0, groups_i8 = 0, min_avg = INT64_MAX, layers_few = 0, ent_few = 0;
};
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> wmma_only;               // per layer: in the MMQ grouping for the WMMA tiles only (pf_wmma: IQ1_M)
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
                                               // (gfx11: UD-Q4_K_XL's Q4_K / Q5_K and Q5_1 / Q8_0 experts, STRATA_PF_FUSED=1)
    size_t gu_max = 0, d_max = 0;
    // STRATA_MMQ_DIRECT=1: per layer, whether resident experts are read in their cache slots (pointer-table MMQ),
    // and the bytes the down product reads past its matrix there (zeroed in the slot's guard before each group)
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    // STRATA_MMQ_GROUP_SORT=1 (without STRATA_MMQ_RESIDENT_SORT_NE): per MMQ layer, whether both products' 16-expert
    // launches run whole tiles on every visible GPU (mmq::whole_tiles), so its full groups may be taken in row-count order
    std::vector<char> group_sort;
};
struct MoeRange { int32_t a, b, rel; };
struct MoeBufs { size_t gu, h, xq, hq; };

uint64_t gdn_set_bytes(size_t T);
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s);
bool i8_count_on();
I8Count& i8_count();
size_t mmq_ids_rows(size_t T);
bool pf_wmma();
bool gp100_fp16_default(const char* env);
const MmqPlan& mmq_plan();
bool fp16_bufs(const MmqPlan& mp);
bool i8_wants_identity();
bool pf_group_scratch();
int64_t group_cap_rows(size_t T, int64_t n_expert);
size_t bounds_ints(int64_t n_expert);
bool pf_hc_region();
uint64_t hc_set_bytes(size_t T, bool f16_io);
bool fused_layout(size_t T, bool src);
bool p1a_pack();
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, int64_t tail = -1);
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, int64_t tail = -1);

// ---- Policy callbacks into prefill.cpp (keeps anonymous-namespace policy state private) ----
bool plan_pf_pad();
bool plan_gr_unfused();
bool plan_hc_pad();
bool plan_bf16x2_hc(bool f16_io);
bool plan_fused_ring();
int plan_ring_slots(size_t T);
int64_t plan_stream_all_min();
bool plan_staged_fo_on();
#if defined(STRATA_PF_OWN_ONLY)
struct OwnOnlySplit;
void plan_own_only_record_and_flush(int64_t layers, const OwnOnlySplit& big, const OwnOnlySplit& small, bool peer_off);
#endif

// ---- Prompt path policy & shared policy state (defined in prefill_policy.cpp) ----
using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
constexpr int kSplitHelpRing = 48;
constexpr int RING_MAX = 1024;
constexpr int64_t kShareRowsMax = 16384;
constexpr int DQ = 2;
constexpr int kHandPiecesMax = 16;

extern int64_t g_stream_min_share;
extern std::atomic<int64_t> g_sp_resident, g_sp_total;
extern double g_sp_blob_mb, g_sp_link_gbps;
extern int g_sp_sm, g_sp_pool_workers, g_sp_cc_major, g_sp_cc_minor;
extern bool g_sp_integrated;
#if defined(STRATA_PF_OWN_ONLY)
extern std::mutex g_own_line_mu;
extern strata::prefill::OwnOnlyLineDeferred g_own_line;
void own_only_line_flush();
#endif
extern bool g_share_default;
extern double g_share_fixed;
extern int g_share_nt_arch;
extern int64_t g_share_limit_arch;
extern std::atomic<bool> g_cpu_pool_busy;
extern std::atomic<bool> g_share_blocked;
extern double g_pinned_share;
extern int g_ring_override;
extern int g_ring_budget;
extern int64_t g_ring_small_max;

int64_t MAXBLOB();
bool staged_group_entry_on();
bool staged_group_gather();
bool stream_ahead_enabled();
bool layers_all_fused_only();
bool stream_floor_class_measured();
bool staged_fo_on();
bool share_keeps_own_kernels(int64_t rows_cpu);
bool switch_point_on();
strata::prefill::switch_point::Card sp_card();
int link_rule_env();
bool link_rule_on();
bool trellis_g1151_all_fused();
bool layers_any_folded();
int64_t stream_all_min();
double cpu_share_explicit();
double cpu_share_env();
bool cpu_share_on();
bool pf_peer_cpu();
int cpu_share_nt();
int64_t cpu_share_max();
bool fused_ring();
int ring_cap();
bool emb_reuse_account();
bool ring_bytes_on();
int ring_budget_slots();
int ring_slots(size_t T);
int stage_slots(size_t T);
bool bf16x2(bool f16_io);
int handoff_pipe_pieces();
void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr);
bool handoff_pipe_worker();
int64_t pf_switch_min_t();
bool pf_dm16();
bool hc_upmix();
int64_t hc_upmix_min_t();
bool bf16x2_hc(bool f16_io);
bool pf_hcdown();
bool hc_pad();
bool qsa_fuse_gate();
bool qsa_fuse_nr();
bool cvec_fuse();
bool pf_pad();
bool gr_unfused();
double ms_since(Clock::time_point t);


// ---- Prefill::Impl (shared between prefill.cpp and peeled prefill_*.cpp TUs) ----
struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float *R_anchor = nullptr, *R_mprev = nullptr, *R_m0 = nullptr;   // Looped adapter residual checkpoints
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    bool f16_io = false;   // HIP, STRATA_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    float* tp_ref_sc = nullptr;           // STRATA_SELECT_TWO_PASS_CHECK=1 when m.attn is too small: today's row and ids
    int32_t* tp_ref_ids = nullptr;
    size_t tp_ref_sc_n = 0, tp_ref_ids_n = 0;
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    float* Xr = nullptr;   // APR: Hadamard-rotated copy of `mixed` for the MMQ path
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    size_t H_bytes = 0;   // H's size (STRATA_PF_P1A: FP16 H rows must fit)
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    // STRATA_MMQ_WS=1 (moe_ws.hpp): a layer whose experts are all resident - their byte offsets from the expert cache's
    // base in MMQ order and the CTAs' chunks, built on the host per layer and uploaded with the bounds (the device
    // buffers exist only where ws::mode() != 0; the host copies are the unmapped path's)
    int64_t* xoff_dev = nullptr;
    std::vector<int64_t> xoff_host;
    ws::Chunk* ws_chunks = nullptr;
    std::vector<ws::Chunk> ws_chunks_host;
    // STRATA_PF_GROUP_SCRATCH: per group, its first entry in sub (-1: the group fits the scratch); a sub-range is
    // experts [a, b) of `order` and the offset of its relative bounds in bounds_host / bounds_dev
    struct SubRange { int32_t a, b, rel; };
    std::vector<int32_t> sub_first;
    std::vector<SubRange> sub;
    int64_t group_cap = 0;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    cudaStream_t cpu_x_stream = nullptr;
    cudaEvent_t cpu_x_ready = nullptr, cpu_x_done = nullptr;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    cudaEvent_t cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    cudaEvent_t cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  STRATA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    // Few-row experts on the FP16 path (fewrows.hpp, STRATA_PF_FEWROWS): fr_xq: the layer's T rows as q8_1 (the grouped
    // kernels' activations); fr_rec: one plan record per expert position of the layer; fr_scr: the grouped kernels' scratch.
    void* fr_xq = nullptr;
    uint8_t* fr_rec = nullptr;
    void* fr_scr = nullptr;
    int64_t fr_xq_rows = 0;
    // OWN-I8 (STRATA_EXPERT_I8=1, native_expert_i8): kI8RecBytes of device memory - the group tables of one launch (blob pointers, row bounds, the
    // group count); the layer's tokens as q8_1 rows live in fr_xq (the same rows the few-row path quantizes), its scratch is the group's GU rows
    uint8_t* i8_rec = nullptr;
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    // THE PROMPT ROOM's resolved counts for this layout (carve): the rule's ring, the room's first slot (past the
    // staging buffers this layout holds), and the lender's slots on top of them.  `ring` is `room_at` + `room` while
    // a roomed prompt runs and `rule` alone otherwise (set_ring_room_active).
    int ring_rule = 0, ring_room = 0, ring_room_at = 0;
    // this layout's GU, H and Xq are the fused path's (moe_bufs' `fused`), so a layer that runs MMQ or the FP16 path may
    // only write stream_all_min() - 1 of its rows into them; fused_layout() keeps the two in step (#583, #954)
    bool fused_bufs = false;
    int64_t tail_req = -1;   // the MMQ tail (tokens) the fused layout was carved for: -1 = stream_all_min() - 1 (start-up, the way back); relayout's `tail`
    std::unique_ptr<Stager> stager;         // the unpinned experts' host copies (step 4)
    std::unique_ptr<PrefillWarmer> warmer;   // STRATA_PREFILL_WARM=1: the per-layer walk's page warming
    std::vector<std::vector<int64_t>> warm_prev;   // per layer: the file-tier experts of the previous chunk
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    bool ple_compact[2] = {false, false};    // STRATA_PLE_COMPACT: the pinned buffer holds raw IQ4_NL rows
    uint8_t* ple_raw_dev = nullptr;          // their device copy (cudaMalloc'd, the chunk's 16 rows a token)
    cudaStream_t ple_copy = nullptr;         // STRATA_PLE_COPY_STREAM: the raw rows' upload stream (null: on cs)
    cudaEvent_t ple_raw_free = nullptr;      // cs has dequantized ple_raw_dev: the next chunk's upload may overwrite it
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_released = nullptr, kv_ready = nullptr;
    // Build B (Prefill::run_fork): persistent per-instance device scratch (freed in release() via owned).
    float* fork_gdn = nullptr;
    size_t fork_gdn_floats = 0;
    float* fork_ple = nullptr;
    size_t fork_ple_bytes = 0;
    uint8_t* fork_idx = nullptr;
    size_t fork_idx_bytes = 0;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    cudaEvent_t hand_done[2] = {};
    cudaEvent_t hand_ev[2][kHandPiecesMax] = {};
    cudaEvent_t p2p_ev = nullptr;         // layer split: async NVLink P2P hand-off completion event
    std::unique_ptr<HandWorker> hand_worker;   // STRATA_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
    // APR (prism.hadamard): per layer, this device's copies of the gate/up (n_embd) and down (n_ff) sign vectors
    // (nullptr: identity signs or not folded), resolved once in init so a prompt chunk reads a pointer
    std::vector<const float*> had_sx, had_sh;
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
    // layer split: the next stage's GPU as a stream-only peer (set_stage_helper); its buffers are that stage's own
    // prompt buffers, bound per prompt, and it takes the place of `pp` for a run it helps
    std::unique_ptr<PeerPrefill> help_pp;
    // layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1): a super-chunk's state between a layer's attention halves
    // and its experts - device buffers per prompt (lm_prepare / lm_release), pinned host buffers kept
    struct LmBufs {
        int64_t S = 0;                       // tokens of a super-chunk (0: not allocated)
        bool r_dev = false;                  // its residual rows in VRAM (else R_host, copied per sub-chunk)
        void* dev = nullptr;                 // the one device allocation the pointers below are carved from
        float *mixed = nullptr, *acc = nullptr, *inj = nullptr, *R = nullptr, *w = nullptr;
        uint16_t* mixed_h = nullptr;         // the FFN half's FP16 rows (the FP16 path's inputs, port 2026-10-24)
        uint8_t* xa = nullptr;               // the FFN half's int8 rows per token (fused::quantize_act_native), when a layer's groups run fused
        int32_t *ids = nullptr, *tab = nullptr;
        size_t tab_n = 0;
        float* R_host = nullptr;
        size_t R_host_n = 0;
        int32_t* tab_host = nullptr;
        size_t tab_host_n = 0;
        int32_t* idsw_host = nullptr;
        size_t idsw_host_n = 0;
        int64_t free_mib = 0;                // VRAM free when the buffers were sized (the log line)
        // host mode: the residual rows of two sub-chunks on the device in turn (the chunk's R and R2), so the copy
        // stream uploads the next one and downloads the last one while the compute stream works on this one
        float* R2 = nullptr;
        cudaEvent_t ev_in[2] = {}, ev_done[2] = {}, ev_out[2] = {};
    } lm;

    // Defined in prefill_attn.cpp (peeled from run_impl / lm_run).
    bool run_gdn_layer(const struct GdnLayerCtx& ctx, std::string& err);
    bool run_qsa_layer(const struct QsaLayerCtx& ctx, std::string& err);
    bool run_gdn_layer_lm(const struct GdnLmCtx& ctx, std::string& err);
    bool run_qsa_layer_lm(const struct QsaLmCtx& ctx, std::string& err);
};

// ---- Layer-major prefill helpers (defined in prefill_lm.cpp) ----
constexpr int64_t kLmDefaultTokens = 8192;
// the super-chunk target when the walk is on by default and STRATA_PREFILL_LM_TOKENS is not set: the size measured (2x RTX A4000, 32K prompts)
constexpr int64_t kLmDefaultOnTokens = 32768;
const char* lm_env_text();
bool lm_env_explicit();
bool lm_force_env();
bool lm_even_env();
int64_t lm_tokens_env();
int lm_r_env();
int64_t lm_margin_bytes(bool by_default);
int64_t lm_entries_max(int64_t rows, int64_t G);
int64_t lm_table_ints(int64_t rows, int64_t G);
bool lm_fused_layer(int64_t l, bool group_scratch);


// ---- Prompt timing & shared helpers (used by prefill.cpp and prefill_attn.cpp) ----
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut, kPfHcWrite,
               kPfHcDown, kPfHcUp, kPfHcInj, kPfHcMix, kPfQsaIdxG, kPfQsaPrep,
               kPfCount };
struct PfTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        if (strata::prefill::timer_mark_repeats(ph.data(), used, phase)) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err);
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0, int64_t ldx = 0);
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr, int64_t ldx = 0,
               void* stream = nullptr, bool x_f16 = false);
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table);

// ---- GDN & QSA attention layer execution (defined in prefill_attn.cpp) ----
struct GdnLayerCtx {
    const core::ModelGeometry& g;
    core::SessionState& ss;
    const core::LayerView& v;
    PfTimer& pt;
    cudaStream_t cs;
    int64_t l;
    int pass;
    int64_t gi;
    uint64_t gdn_floats;
    int64_t conv_stride_C;
    int64_t T;
    bool loop_on;
    bool kva_state_only;
    const std::vector<int64_t>* fork_off;
    const std::vector<int64_t>* fork_len;
    int64_t p0 = 0;   // the chunk's first position (N0): the ext S2 seam's LoRA row-slice gate needs it. Appended with a default so the positional construction below stays valid.
};

struct QsaLayerCtx {
    const core::ModelGeometry& g;
    core::SessionState& ss;
    const strata::kernels::QsaShapes& s;
    const core::LayerView& v;
    PfTimer& pt;
    cudaStream_t cs;
    int64_t l;
    int pass;
    int64_t qi;
    int64_t qsa_index;
    int64_t& kv_pending;
    int64_t p0;
    int64_t pos0;
    int64_t n;
    int64_t T;
    bool loop_on;
    bool kva_state_only;
    bool step_sync;
    const std::vector<int64_t>* fork_off;
    const std::vector<int64_t>* fork_len;
};

struct GdnLmCtx {
    const core::ModelGeometry& g;
    core::SessionState* ssp;
    const core::LayerView& v;
    PfTimer& pt;
    cudaStream_t cs;
    int64_t gdn_index;
    uint64_t gdn_floats;
    int64_t T;
};

struct QsaLmCtx {
    core::SessionState* ssp;
    const strata::kernels::QsaShapes& s;
    const core::LayerView& v;
    PfTimer& pt;
    cudaStream_t cs;
    int64_t qsa_index;
    int64_t p0;
    int64_t T;
};

}  // namespace strata::prefill
