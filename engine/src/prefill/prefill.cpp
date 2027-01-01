// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/kernels/fused_gr.hpp"
#include "strata/prefill/prefill.hpp"
#include "prefill_internal.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/prefill/lm_walk_rule.hpp"
#include "strata/prefill/copy_events.hpp"
#include "strata/prefill/timer_marks.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/prefill/staged_group_rule.hpp"
#include "strata/prefill/staged_fo_rule.hpp"
#include "strata/prefill/plain_floor_rule.hpp"
#include "strata/prefill/share_own_rule.hpp"
#include "strata/prefill/fp16_rows_rule.hpp"
#include "strata/prefill/dense_mmq_notice.hpp"
#include "strata/prefill/own_only_line.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/prefill/stream_floor_rule.hpp"
#include "strata/prefill/switch_point_rule.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/quant/types.hpp"
#include "strata/prefill/fewrows.hpp"
#include "strata/prefill/gp100_prompt_default.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#endif
#include "strata/prefill/warm_policy.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/kfd_quiet.hpp"   // LOAD: the first prompt's buffers at init (integrated gfx11, Linux HIP)
#include <atomic>
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include "mmq_resident_sort.hpp"
#include "wmma_gemm.h"
#include "strata/core/kv_host_dma.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/platform/aux_cpus.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/engram/engram.hpp"
#include "strata/engram/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_ws.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/prefill/i8_group.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/prefill/moe_fp8_mxf_tc.hpp"
#include "strata/prefill/routed_stream.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/sm120_series.hpp"

namespace strata::kernels {   // the P100 class rule's entry point (iq_kernels.cu; Metal: stubs_i8.cpp); declared here so that no kernel object's header changes
bool native_expert_i8_floor_gated() noexcept;   // true: the unset int8 default gives way to the FP16 path from stream_all_min() tokens up (Tesla P100, build without MMQ)
}  // namespace strata::kernels

namespace {
// STRATA_PLE_BATCH for the prompt path: the user's variable wins; unset, it is on except for an engine built with CUDA 12.8 on a compute capability 12.0 card
// (sm120_series.hpp ple_batch_default), which says so once.
bool ple_batch_enabled() {
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    constexpr int kRt = CUDART_VERSION;
    constexpr bool kHip = false;
#else
    constexpr int kRt = 0;
    constexpr bool kHip = true;
#endif
    static const char* env = std::getenv("STRATA_PLE_BATCH");
    int dev = 0, major = 0, minor = 0;
    if (env == nullptr && !kHip) {
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        }
        (void) cudaGetLastError();
    }
    const bool on = strata::ple_batch_resolve(env, kRt, kHip, major, minor);
    static std::atomic<bool> said{false};
    if (!on && env == nullptr && !said.exchange(true))
        std::fprintf(stderr, "strata prefill: the batched PLE post-ops are off by default here: this engine was built with CUDA 12.8, whose build faults in the prompt path on a "
                             "compute capability 12.0 card (issues #220, #224). Use an engine built with CUDA 13.0 or newer; STRATA_PLE_BATCH=1 turns it on anyway.\n");
    return on;
}
}  // namespace
#include "strata/core/defaults_026.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/kva.hpp"   // STRATA_KVA: the optional approximate-prefill plan (research, off by default)

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if !defined(STRATA_PREFILL_MMQ) && !defined(STRATA_PREFILL_FUSED)
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.  (P4-SPLIT: a build with
// Strata's own prompt kernels but no MMQ, -DSTRATA_MMQ=OFF, has the real helpers and src/prefill/mmq_absent.cpp instead.)
#include "strata/core/geometry.hpp"

namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*, float*) {}
bool fp4_activations(int) { return false; }
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*, void*, size_t) {}
void gather_native_roles(const void*, size_t, const void*, size_t, const void*, size_t, void*, void*, void*, void*,
                         const void*, void*, size_t) {}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*, size_t,
                         void*, size_t) { return false; }
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
bool swiglu_quant_ok(int) { return false; }
void swiglu_quant(const float*, void*, int64_t, bool, void*) {}
void swiglu_scaled(const float*, float*, int64_t, int64_t, const int32_t*, int, const float*, int64_t, void*) {}
void down_row_scales(float*, const int32_t*, int, const float*, int64_t, void*) {}
void iota(int32_t*, int64_t, void*) {}
bool tab_built() { return false; }
bool tab_fits(int, int64_t) { return false; }
size_t overread_bytes(int, int64_t) { return 0; }
bool whole_tiles(int, int64_t, int) { return false; }
int direct_mode() { return 0; }
size_t direct_slot_guard() { return 0; }
void prep_group(const GuardTab&, size_t, void*, void*, size_t, void*) {}
}  // namespace strata::prefill::mmq
#endif
#ifndef STRATA_PREFILL_FUSED
// #136: the fused int8 experts are CUDA-only (HIP and builds without MMQ keep the MMQ / FP16 paths)
namespace strata::prefill::fused {
bool built() { return false; }
bool gfx12_iq2s_default() { return false; }   // AMD-Q: a HIP build without the fused kernels (STRATA_PREFILL_MMQ off) still links prefill.cpp's share-limit call
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) {}
void group_bounds(const int32_t*, int, void*, void*) {}
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
bool native_supported(int, int, int) { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
bool native_wide() { return false; }
#if !defined(STRATA_GPU_METAL)   // (the Metal engine has its own want_dm_f16: metal/src/engine/stubs_prompt_f16.cpp)
void want_dm_f16(bool) {}   // STRATA_PF_DM16: prefill.cpp calls these; moe_fused_iq.cu is not built here
#endif
bool dm_f16_used() { return false; }
void experts_native(const WideBatch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
void set_down_rotation(bool, const float*) {}
bool p1a_wanted() { return false; }
void p1a_input(const void*, size_t) {}
bool p1a_used() { return false; }
bool p1a_takes_pair(int, int) { return false; }
bool h11p_wanted() { return false; }
bool h11p_takes_pair(int, int) { return false; }
void hadamard128_rows(float*, int64_t, int64_t, const float*, void*) {}
}  // namespace strata::prefill::fused
namespace strata::prefill::fp4_tc {
bool built() { return false; }
bool available() { return false; }
bool wanted() { return false; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void experts(const strata::prefill::fused::Batch&, const strata::prefill::fused::NativeGeom&, int, int64_t, const void*,
             const void*, const int32_t*, void*, float*, void*) {}
}  // namespace strata::prefill::fp4_tc
#endif
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
// P4-SPLIT: built with Strata's own prompt kernels and without llama.cpp's MMQ (-DSTRATA_MMQ=OFF, or HIP without STRATA_PREFILL_MMQ)
namespace {
// Such an engine takes Strata's fused kernels wherever they exist for the card and the layer's formats, so the opt-in switches of those
// kernels are on by default here (a switch the user set, either value, is kept); every other layer takes the FP16 path.  Set before main(),
// so the first reader of each (the engine's start-up rules, the kernels' own static reads) sees it.  Listed once in the prompt path's line.
// (the list lives in own_only_switches.hpp: the start-up rules of generate.cpp ask it which names the build set and which the user did)
std::vector<std::string>& own_only_switches() { return strata::prefill::own_only_recorded(); }
const bool g_own_only_defaults = [] {
    strata::prefill::own_only_build_flag() = true;      // (the engine's start-up rules ask own_only_build(): a build without MMQ has no MMQ kernels to go back to)
    strata::kernels::native_expert_i8_set_mmq_free();   // the int8 expert kernels are the default prompt-expert kernels here (i8_expert_rule.hpp, i8_switch_effective)
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // (gfx12 only: every one of these is read behind the device's own gfx12 check, moe_fused_iq.cu q8d_hip_requested .. q6k_hip_requested, so a gfx11
    // card keeps the rules it has: its layers of those formats take the FP16 path here as before)
    constexpr bool kHipList = true;   // (include/strata/prefill/own_only_switches.hpp)
#else
    // (STRATA_PF_FUSED_Q2N, the native Q2_0 pack's Q2_0 / Q2_0 layers, is in the list: the kernel reads it behind its own sm_80 check, so a card below sm_80 is unchanged,
    // and =0 takes it back; the reasons and the numbers are in own_only_switches.hpp)
    constexpr bool kHipList = false;
#endif
    // a name that is already in the environment is the user's and is not recorded (the engine's rules read the record: own_only_user_named)
    strata::prefill::own_only_apply_defaults(
        kHipList, [](const char* k) { return std::getenv(k); },
        [](const char* k) {
#if defined(_WIN32)
            _putenv_s(k, "1");
#else
            setenv(k, "1", 0);
#endif
        },
        own_only_switches());
    return true;
}();
}  // namespace
#endif
#ifndef STRATA_PREFILL_WS
// the weight-stationary experts (moe_ws.hpp) are in the CUDA STRATA_EXPERIMENTAL_SM60 build only
namespace strata::prefill::ws {
int mode() { return 0; }
bool supported(int, int) { return false; }
bool faster(int, double) { return false; }
size_t chunks(const int32_t*, size_t, const int32_t*, const int32_t*, Chunk*) { return 0; }
bool gate_up(const Layer&, void*) { return false; }
void down(const Layer&, void*) {}
}  // namespace strata::prefill::ws
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend reads a prompt through its decode window (metal/src/engine/window.cpp): init keeps the chunk, run
// hands over, draft_kv declines (the MTP hook reads the window's rows itself).
namespace strata::metal_engine {
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells, std::string& err);
bool prompt_taps(const std::vector<int>& layers, int64_t first_pos, const std::function<bool(const float*, int64_t, int64_t, std::string&)>& cb, std::string& err);   // dflash2.inc
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::prefill {

// struct Prefill::Impl lives in prefill_internal.hpp (shared with peeled prefill_*.cpp TUs).

struct Prefill::ForkSpec {
    std::vector<int64_t> off;
    std::vector<int64_t> len;
    float* d_branch_R = nullptr;
    int64_t stop_layer = 0;
};

strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.k_nvfp4 = h.k_nvfp4; p.v_nvfp4 = h.v_nvfp4;
    p.page_table = table;
    return p;
}

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    clear_taps();
    release();
}

bool Prefill::reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd, std::string& err, bool block_input) {
#if defined(STRATA_HAVE_DFLASH2)
    tap_layers_ = layers;
    tap_cap_ = cap_rows;
    tap_block_ = block_input;
    if (tap_dev_ != nullptr) return true;
    const auto style = block_input ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    size_t mine = 0;   // a layer split's stage keeps the taps of the layers it runs (the others arrive from the other stages)
    if (impl_ && impl_->g) {
        const int nl = (int) impl_->g->n_layers;
        mine = core::tap_plan::stage_layers(layers, style, (int) stage_lb_, (int) (stage_le_ < 0 ? nl : stage_le_), nl).size();
    } else {
        for (int r : layers) {
            const int l = core::tap_plan::layer_of(r, style);
            if (l >= stage_lb_ && (stage_le_ < 0 || l < stage_le_)) ++mine;
        }
    }
    if (mine == 0) return true;
    if (cudaMalloc((void**) &tap_dev_, (size_t) cap_rows * mine * (size_t) n_embd * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        tap_dev_ = nullptr;
        err = "the prompt staging of the DFlash2 taps does not fit in VRAM";
        return false;
    }
    return true;
#else
    (void) layers; (void) cap_rows; (void) n_embd; (void) block_input;
    err = "no DFlash2 in this build";
    return false;
#endif
}

void Prefill::clear_taps() {
    if (tap_dev_ != nullptr) {
        cudaFree(tap_dev_);
        tap_dev_ = nullptr;
    }
    tap_block_ = false;
    tap_layers_.clear();
    on_taps = nullptr;
}

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
    impl_->hand_worker.reset();   // idle here (run drains the chain before it returns); joins its thread
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    if (impl_->kv_copy) cudaStreamSynchronize(impl_->kv_copy);
    if (impl_->ple_copy) (void) cudaStreamSynchronize(impl_->ple_copy);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) cudaFreeHost(impl_->hand[b]);
        if (impl_->hand_done[b]) cudaEventDestroy(impl_->hand_done[b]);
        for (cudaEvent_t& e : impl_->hand_ev[b])
            if (e) cudaEventDestroy(e);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
        if (b == 0 && impl_->ple_raw_dev) { (void) cudaFree(impl_->ple_raw_dev); impl_->ple_raw_dev = nullptr; }
    }
    if (impl_->p2p_ev) cudaEventDestroy(impl_->p2p_ev);
    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    if (impl_->fr_xq) cudaFree(impl_->fr_xq);
    if (impl_->fr_rec) cudaFree(impl_->fr_rec);
    if (impl_->fr_scr) cudaFree(impl_->fr_scr);
    if (impl_->i8_rec) cudaFree(impl_->i8_rec);
    if (impl_->kv_copy) cudaStreamDestroy(impl_->kv_copy);
    if (impl_->ple_copy) (void) cudaStreamDestroy(impl_->ple_copy);
    if (impl_->ple_raw_free) (void) cudaEventDestroy(impl_->ple_raw_free);
    if (impl_->kv_released) cudaEventDestroy(impl_->kv_released);
    if (impl_->kv_ready) cudaEventDestroy(impl_->kv_ready);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    if (impl_->lm.dev) cudaFree(impl_->lm.dev);
    if (impl_->lm.R_host) cudaFreeHost(impl_->lm.R_host);
    if (impl_->lm.tab_host) cudaFreeHost(impl_->lm.tab_host);
    if (impl_->lm.idsw_host) cudaFreeHost(impl_->lm.idsw_host);
    for (int b = 0; b < 2; ++b)
        for (cudaEvent_t e : {impl_->lm.ev_in[b], impl_->lm.ev_done[b], impl_->lm.ev_out[b]})
            if (e) cudaEventDestroy(e);
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->up_ring.release();
    if (impl_->cpu_x_stream) { (void) cudaStreamSynchronize(impl_->cpu_x_stream); (void) cudaStreamDestroy(impl_->cpu_x_stream); }
    if (impl_->cpu_x_ready) (void) cudaEventDestroy(impl_->cpu_x_ready);
    if (impl_->cpu_x_done) (void) cudaEventDestroy(impl_->cpu_x_done);
    for (float* p : {impl_->cpu_x, impl_->cpu_rows, impl_->cpu_ones})
        if (p) cudaFreeHost(p);
    for (cudaEvent_t e : impl_->cpu_ev)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : impl_->cpu_wall)
        if (e) cudaEventDestroy(e);
    for (void* p : impl_->owned) cudaFree(p);
}

bool plan_pf_pad() { return pf_pad(); }
bool plan_gr_unfused() { return gr_unfused(); }
bool plan_hc_pad() { return hc_pad(); }
bool plan_bf16x2_hc(bool f16_io) { return bf16x2_hc(f16_io); }
bool plan_fused_ring() { return fused_ring(); }
int plan_ring_slots(size_t T) { return ring_slots(T); }
int64_t plan_stream_all_min() { return stream_all_min(); }
bool plan_staged_fo_on() { return staged_fo_on(); }
#if defined(STRATA_PF_OWN_ONLY)
void plan_own_only_record_and_flush(int64_t layers, const OwnOnlySplit& big, const OwnOnlySplit& small, bool peer_off) {
    {
        std::lock_guard<std::mutex> lk(g_own_line_mu);
        g_own_line.plan(layers, big, small, peer_off);
    }
    own_only_line_flush();
}
#endif
namespace {
static bool g_i8_diag_said = false;   // BRIEF-45 diagnostic (one line per process, under STRATA_I8_COUNT)
// STRATA_PF_P1A=1: once, at the last layer of the first fused prompt chunk, which layers' experts took the P1A kernels (by type pair)
template <class F>
void p1a_report(const std::vector<F>& fmt, size_t l, bool took) {
    static std::vector<int> seen;   // per layer: -1 not on the fused path yet, 0 today's kernels, 1 P1A
    static bool said = false;
    if (said || fmt.empty()) return;
    if (seen.empty()) seen.assign(fmt.size(), -1);
    if (l < seen.size() && seen[l] < 0) seen[l] = took ? 1 : 0;
    if (l + 1 != fmt.size()) return;
    said = true;
    const auto name = [](int t) -> std::string {
        switch (t) {
            case 7: return "Q5_1";
            case 8: return "Q8_0";
            case 12: return "Q4_K";
            case 13: return "Q5_K";
            default: return "type " + std::to_string(t);
        }
    };
    std::map<std::string, int> on, off;
    int n_on = 0, n_off = 0, n_unseen = 0;
    for (size_t i = 0; i < fmt.size(); ++i) {
        const std::string pair = name(fmt[i].gu_type) + "/" + name(fmt[i].d_type);
        if (seen[i] == 1) { ++on[pair]; ++n_on; }
        else if (seen[i] == 0) { ++off[pair]; ++n_off; }
        else ++n_unseen;
    }
    const auto list = [](const std::map<std::string, int>& m) {
        std::string s;
        for (const auto& kv : m) s += (s.empty() ? "" : ", ") + kv.first + " " + std::to_string(kv.second);
        return s.empty() ? std::string("none") : s;
    };
    if (n_on == 0) return;   // a pack or chunk with no P1A layer: no line
    std::fprintf(stderr, "strata: prompt experts P1A (STRATA_PF_P1A=1): gate/up + down on the P1A kernels in %d of %zu layers (%s); "
                         "today's kernels in %d (%s); %d not on the fused path in this chunk\n",
                 n_on, fmt.size(), list(on).c_str(), n_off, list(off).c_str(), n_unseen);
}
}  // namespace

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok);
    if (strata::kernels::loop_adapter().loaded()) {
        m.R_anchor = o.take<float>(T * D, ok);
        m.R_mprev = o.take<float>(T * D, ok);
        m.R_m0 = o.take<float>(T * D, ok);
    } else {
        m.R_anchor = m.R_mprev = m.R_m0 = nullptr;
    }
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(T * HC, ok);
    const bool hcr = pf_hc_region();   // STRATA_PF_HC_REGION: xn16 / lo / lo16 / gated (and their _lo) are taken in the region
    if (!hcr) {
        m.xn16 = o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
        m.gated = o.take<float>(T * D, ok);
    }
    m.inj = o.take<float>(T * HC, ok);
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok);
    // Embedding rows are dead after gr_broadcast on m.cs; subsequent half outputs use the same stream.
    m.bo = m.emb;
    if (!hcr && bf16x2_hc(m.f16_io)) { m.xn16_lo = o.take<uint16_t>(T * D, ok); m.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(m.f16_io)) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        m.fused_bufs = fz;
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, m.tail_req);
        const uint64_t region = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch,
                                                                           m.attn_batch, s), moe_set_bytes(T, m.g->n_expert, fz, m.tail_req),
                                           hcr ? hc_set_bytes(T, m.f16_io) : (uint64_t) 0});
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        // No region: the sub-allocators below would each cudaMalloc their share (hundreds of MiB) on a card that has just
        // shown it has no room, and leave those buffers in `owned`. The failure is reported by the caller.
        if (base == nullptr) return false;
        m.region = base;
        m.region_bytes = region;
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * kKvW, ok); m.Vc = b.take<float>(T * kKvW, ok); m.Qf = b.take<float>(T * kQFull, ok);
        m.q = b.take<float>(T * kQW, ok); m.idx_raw = b.take<float>(T * kIdxK, ok); m.q_idx = b.take<float>(T * kIdxQW, ok);
        m.attn = b.take<float>(T * ZV, ok); m.attn_h = b.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        const size_t Tf = (size_t) strata::prefill::fp16_buf_tokens((int64_t) T, fz, stream_all_min());   // (the tail below the floor in a fused layout: fp16_rows_rule.hpp)
        m.Xs = fp16_bufs(mp) ? c.take<uint16_t>(Tf * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = fp16_bufs(mp) ? c.take<uint16_t>(Tf * K * kFF, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        m.sgate = c.take<float>(T * kFF, ok); m.sup = c.take<float>(T * kFF, ok); m.sh_h = c.take<uint16_t>(T * kFF, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.H_bytes = mb.h * sizeof(float);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
            m.Xscale = c.take<float>(T * K, ok); m.Hscale = c.take<float>(T * K, ok);
            m.grp_tail = c.take<float>(MMQ_GROUP * 4, ok);
            m.row_sd = c.take<float>(T * K, ok);
            // APR: the rotated expert input (only for Hadamard-folded packs)
            m.Xr = strata::kernels::cpu::hadamard_spec().any() ? c.take<float>(T * N, ok) : nullptr;
        }
        if (hcr) {   // STRATA_PF_HC_REGION: the hyper-connection read's set, from the region's start like the others
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.xn16 = h.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = h.take<float>(T * LR, ok);
            m.lo16 = h.take<uint16_t>(T * LR, ok); m.gated = h.take<float>(T * D, ok);
            if (bf16x2_hc(m.f16_io)) { m.xn16_lo = h.take<uint16_t>(T * D, ok); m.lo16_lo = h.take<uint16_t>(T * LR, ok); }
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(kFF2 * kEmbd, ok); m.dq_d[i] = o.take<uint16_t>(kEmbd * kFF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        m.ids_identity = o.take<int32_t>(ids_rows, ok);   // (its over-read slack: mmq_ids_rows)
        m.bounds_dev = o.take<int32_t>(bounds_ints(m.g->n_expert), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        if (ws::mode() != 0) {   // STRATA_MMQ_WS: the offsets and chunks (bytes_needed_impl takes the same)
            m.xoff_dev = o.take<int64_t>((size_t) m.g->n_expert, ok);
            m.ws_chunks = (ws::Chunk*) o.take<int32_t>(4 * ws::max_chunks((int64_t) T * K, m.g->n_expert), ok);
        }
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    } else if (i8_wants_identity()) {
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        m.ids_identity = o.take<int32_t>(ids_rows, ok);   // OWN-I8: the identity row table of the int8 groups (no MMQ buffers in this layout)
    }
    m.ring = ring_slots(T);
    const int nstage = stage_slots(T);   // the staged walk may use STAGE_GRP of them
    m.ring_rule = m.ring;    // the rule's ring: inside the region, because the loan was sized for it
    m.ring_room = 0;         // THE PROMPT ROOM's slots on top of it (set_ring_room), the lender's own bytes
    m.ring_room_at = nstage; // the room starts past the layout's staging buffers (stage_slots(T) of them)
    // THE PROMPT ROOM (set_ring_room + set_ring_room_base): another device user's bytes - the MTP drafter's 512
    // routed experts, which only the decode reads - pointed at as so many more ring slots for one prompt.  The slots
    // ARE those bytes: nothing is allocated, nothing is owned, nothing spills, and the last layout of this path
    // keeps them, so a prompt takes them by moving `m.ring` alone (set_ring_room_active) and the lender's own bytes
    // are never left out of VRAM.  Never past ring_cap() (`copied`/`used` exist for i < ring_cap(), and the arrays
    // are RING_MAX) and never past what the lender said it has (one slot is one max_blob).
    if (ring_room_ > 0 && m.ring > STAGE && ring_room_base_ != nullptr) {
        const int64_t cap = std::min<int64_t>((int64_t) ring_cap() - m.ring_room_at,
                                              (int64_t) (ring_room_bytes_ / (uint64_t) MAXBLOB()));
        const int64_t room = std::min<int64_t>((int64_t) ring_room_, cap);
        if (room > 0) {
            m.ring_room = (int) room;
            if (ring_room_active_) m.ring = m.ring_room_at + (int) room;   // the room is this prompt's: the ring counts it
        }
    }
    if (o.base == nullptr && nstage > 0) {
        // OWNED buffers: the ring in ONE allocation.  384 separate 2.7 MiB cudaMallocs each round up to a 2 MiB page
        // (~1.3 MiB a slot, ~0.5 GiB in all) that no count ever saw.  A borrowed region keeps its per-slot layout (and
        // so its price, `bytes_needed`: the loans' slot counts do not move).
        uint8_t* ring_base = o.take<uint8_t>((size_t) nstage * (size_t) MAXBLOB(), ok);
        for (int i = 0; ok && i < nstage; ++i) {
            m.stage_dev[i] = ring_base + (size_t) i * (size_t) MAXBLOB();
            m.stage_live[i] = false;
            m.used_of[i] = i;
        }
    } else {
        for (int i = 0; i < nstage; ++i) {
            m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
            m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    }
    if (m.ring_room > 0) {   // THE PROMPT ROOM's slots: the lender's bytes, at the lender's address, taken from nobody
        for (int i = m.ring_room_at; i < m.ring_room_at + m.ring_room; ++i) {
            m.stage_dev[i] = (uint8_t*) ring_room_base_ + (size_t) (i - m.ring_room_at) * (size_t) MAXBLOB();
            m.stage_live[i] = false;                        // the lender's bytes are live experts, not a staged blob
            m.used_of[i] = i;
        }
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) strata::kernels::NG_HC_DIM, ok);
    take_stage(o, ss, s, m.stage, ok);
    m.T = (int64_t) T;
    m.group_cap = pf_group_scratch() && !m.fused_bufs ? group_cap_rows(T, m.g->n_expert) : 0;
    if (m.group_cap > 0 || hcr) {   // activation evidence: once per layout (a chunk size), what the switches took
        std::fprintf(stderr, "strata prefill: chunk %zu tokens:%s%s\n", T,
                     m.group_cap > 0 ? (" STRATA_PF_GROUP_SCRATCH on (GU/H/Hq hold " + std::to_string(m.group_cap) + " rows, not " +
                                        std::to_string((long long) (T * K)) + ");").c_str() : "",
                     hcr ? " STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);" : "");
    }
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, int64_t tail) {
    Impl& m = *impl_;
    m.tail_req = tail;   // read by carve (a failure leaves the layout unusable as before; the caller ends the request)
    if (m.borrow_spill) {
        err = "prefill: a hybrid borrowed/owned layout cannot be changed between requests";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
        (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    uint16_t* gs2 = gemm_dequant_side() ? o.take<uint16_t>((size_t) GEMM_SCRATCH, ok) : nullptr;   // STRATA_DEQUANT_SIDE
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (ok) { std::string side_err; if (!m.gemm.set_dequant_side(gs2, side_err)) std::fprintf(stderr, "prefill: STRATA_DEQUANT_SIDE=1 not taken (%s): the dense weights are dequantized in front of their GEMMs\n", side_err.c_str()); }
    if (!ok || !carve((size_t) chunk, &o)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }
int64_t Prefill::layout_tail() const { return impl_->tail_req; }
int64_t Prefill::tail_room() const {
    const Impl& m = *impl_;
    if (!m.fused_bufs) return std::numeric_limits<int64_t>::max();   // MMQ-sized buffers: any chunk the layout has
    const int64_t d = std::max<int64_t>(stream_all_min() - 1, 0);
    return m.tail_req >= 0 ? std::min(m.tail_req, d) : d;
}
bool Prefill::tail_matters(int64_t chunk, bool src) { return chunk > 0 && fused_layout((size_t) chunk, src); }

void Prefill::set_ring_room_active(bool on) {
    ring_room_active_ = on;
    Impl& m = *impl_;
    // the slots' own pointers do not move: the room is taken and given back by the ring's count alone
    if (m.ring_room > 0) m.ring = on ? m.ring_room_at + m.ring_room : m.ring_rule;
}

namespace {


// STRATA_COLD_TRACE=1 (diagnostic): the wall time of the first 80 dense projections of the process, each synchronized, to show
// which first calls pay a one-time cost (library / code object loads).
struct ColdTrace {
    bool on; int n = 0; std::chrono::steady_clock::time_point t0;
    ColdTrace() { const char* e = std::getenv("STRATA_COLD_TRACE"); on = e != nullptr && e[0] == '1'; }
    bool begin() {
        if (!on || n >= 80) return false;
        cudaDeviceSynchronize();
        t0 = std::chrono::steady_clock::now();
        return true;
    }
    void end(const char* what, const std::string& name, int64_t T, int64_t N, int64_t K) {
        cudaDeviceSynchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++n;
        std::fprintf(stderr, "strata cold-trace: #%d %s %s T=%lld N=%lld K=%lld %.2f ms\n", n, what, name.c_str(), (long long) T,
                     (long long) N, (long long) K, ms);
    }
};
ColdTrace g_cold;
}  // namespace
const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy, int64_t ldx) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    const bool ct = g_cold.begin();
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx);
    if (ct) g_cold.end("native", name, T, w->ne1, w->ne0);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy, const uint16_t* X_lo, int64_t ldx,
               void* stream, bool x_f16) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    const uint16_t* wb = (const uint16_t*) w->data;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into one reused scratch on this stream
        static uint16_t* scratch = nullptr;
        static int64_t cap = 0;
        if (w->elements > cap) {
            if (scratch) cudaFree(scratch);
            if (cudaMalloc((void**) &scratch, (size_t) w->elements * 2) != cudaSuccess) {
                scratch = nullptr; cap = 0; err = "prefill: the STRATA_HC_REQ8 scratch"; return false;
            }
            cap = w->elements;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, scratch, (long long) w->elements, stream);
        wb = scratch;
    }
    const bool ct = g_cold.begin();
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (ct) g_cold.end("bf16", name, T, w->ne1, w->ne0);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    return true;
}

namespace {
// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
// enum PfPhase and struct PfTimer live in prefill_internal.hpp (shared with prefill_attn.cpp).
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "hc read: down+silu", "hc read: up", "hc read: inject", "hc read: mix", "qsa: indexer gemms", "qsa: norm/rope/kv append/q prep"};
// multi-GPU: the peer's own timeline (STRATA_PREFILL_TIMING): marks on the peer stream, folded with the primary's
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};
struct PeTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    int dev = -1;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPeCount] = {};
    void mark(int phase, cudaStream_t s) {   // the peer device is current
        if (!on) return;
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
    void fold() {   // every mark has completed
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PeTimer() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
        cudaSetDevice(prev);
    }
};

// ---- KVA (STRATA_KVA, research): the capture and oracle taps of the late layers' block inputs ---------------
//
// A capture run writes, for every layer at or after the split and every chunk, the chunk's multi-stream residual
// R [T, hc*n_embd] as it ENTERS the layer - exactly the vector a projector would have to produce.  One file per
// layer (`L<layer>.bin`), rows in position order, bf16 (fp32 with STRATA_KVA_CAPTURE_FP32, for parity runs): a
// reader seeks straight to a position.  The oracle mode replays such a file in place of a projector, which is how
// the state-only path is checked against the full one before any weights are fitted.
struct KvaTap {
    std::string dir;
    bool fp32 = false;
    std::vector<std::FILE*> f;      // one per layer, opened on first use
    std::vector<int64_t> next_pos;  // where the next record must start (0: nothing written yet)
    std::vector<float> host;        // one chunk's rows, fp32
    std::vector<uint16_t> bf;       // their bf16 image
    std::string err;

    bool open(const std::string& d, bool is_fp32) {
        dir = d;
        fp32 = is_fp32;
        f.assign(128, nullptr);
        next_pos.assign(128, 0);
        return true;
    }
    void close() {
        for (std::FILE*& p : f) { if (p != nullptr) std::fclose(p); p = nullptr; }
    }
    /// A new cold read starts: a capture file holds one prompt's rows, so every layer starts over.
    void begin_prompt() {
        close();
        if (next_pos.empty()) next_pos.assign(f.size(), 0);
        for (int64_t& p : next_pos) p = 0;
    }
    std::string path(int64_t layer) const { return dir + "/L" + std::to_string((long long) layer) + ".bin"; }

    /// The chunk's rows of `layer` from the device residual `R` - a capture.
    bool write(int64_t layer, const float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva capture: layer out of range"; return false; }
        if (next_pos[(size_t) layer] != p0) {
            err = "kva capture: layer " + std::to_string((long long) layer) + " expects position " +
                  std::to_string((long long) next_pos[(size_t) layer]) + ", got " + std::to_string((long long) p0) +
                  " (a capture needs one cold, in-order read)";
            return false;
        }
        host.resize((size_t) T * D);
        if (cudaMemcpyAsync(host.data(), R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "kva capture: the residual copy failed";
            return false;
        }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "wb");
            if (p == nullptr) { err = "kva capture: cannot write " + path(layer); return false; }
        }
        if (fp32) {
            std::fwrite(host.data(), 4, (size_t) T * D, p);
        } else {
            bf.resize((size_t) T * D);
            for (size_t i = 0; i < bf.size(); ++i) {   // round to nearest even, as STRATA_PREFILL_DUMP_R_ALL does
                uint32_t u;
                std::memcpy(&u, &host[i], 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                bf[i] = (uint16_t) (u >> 16);
            }
            std::fwrite(bf.data(), 2, bf.size(), p);
        }
        std::fflush(p);
        next_pos[(size_t) layer] = p0 + T;
        return true;
    }

    /// The chunk's rows of `layer` into the device residual `R` - an oracle replay.
    bool read(int64_t layer, float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva oracle: layer out of range"; return false; }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "rb");
            if (p == nullptr) { err = "kva oracle: cannot read " + path(layer); return false; }
        }
        const int64_t n = T * D;
        const int64_t esz = fp32 ? 4 : 2;
        const long long off = (long long) ((int64_t) p0 * D * esz);
#if defined(_WIN32)
        const bool seek_ok = _fseeki64(p, off, SEEK_SET) == 0;
#else
        const bool seek_ok = fseeko(p, (off_t) off, SEEK_SET) == 0;
#endif
        if (!seek_ok) { err = "kva oracle: cannot seek " + path(layer); return false; }
        host.resize((size_t) n);
        if (fp32) {
            const size_t got = std::fread(host.data(), 4, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
        } else {
            bf.resize((size_t) n);
            const size_t got = std::fread(bf.data(), 2, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
            for (size_t i = 0; i < bf.size(); ++i) {   // bf16 -> fp32: the top half, exactly
                const uint32_t u = (uint32_t) bf[i] << 16;
                std::memcpy(&host[i], &u, 4);
            }
        }
        if (cudaMemcpyAsync(R, host.data(), (size_t) n * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "kva oracle: the upload failed";
            return false;
        }
        return true;
    }
};
}  // namespace

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    // Out-of-band run (UDS fork server; prefill.hpp run_out_of_band): the serve loop's request-scoped
    // hooks and image rows are not this run's. Shadowed for this whole body — the members are not
    // written. on_router_layer stays live when !fork_ (the fork binding's StagedRouterTap reads the
    // tick's routing); a fork walk never sees it.
    const bool oob_ = out_of_band_;
    const std::function<bool(const float*, int64_t, int64_t, std::string&)> no_chunk_taps_;
    const std::function<bool(int64_t, std::string&)> no_stage_;
    const std::function<void(int64_t, const int32_t*, int64_t)> no_routes_;
    const std::function<bool()> no_stop_;
    const decltype(on_router_layer) no_router_;
    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk = oob_ ? no_chunk_taps_ : this->on_chunk;
    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_taps  = oob_ ? no_chunk_taps_ : this->on_taps;
    const std::function<bool(int64_t, std::string&)>& on_stage_chunk                 = oob_ ? no_stage_      : this->on_stage_chunk;
    const std::function<void(int64_t, const int32_t*, int64_t)>& on_routes           = oob_ ? no_routes_     : this->on_routes;
    const std::function<bool()>& should_stop                                         = oob_ ? no_stop_       : this->should_stop;
    const std::function<bool()>& stop_at_chunk                                       = oob_ ? no_stop_       : this->stop_at_chunk;
    const decltype(on_router_layer)& on_router_layer = fork_ != nullptr ? no_router_ : this->on_router_layer;
    const float* const* embd_rows = oob_ ? oob_embd_rows_ : this->embd_rows;
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_single = force_single_, forced_planned = force_planned_;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    // the stall report asks this stream (the one the waits below block on) whether its work is done (#5718 follow-up)
    const core::WatchedStream watched("the prompt's GPU work", (void*) m.cs, m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_;
    const int64_t LE = fork_ != nullptr && fork_->stop_layer > 0 ? std::min(stage_le_, fork_->stop_layer) : stage_le_;
    // STRATA_KVA: the approximate-prefix plan of this run, if it qualifies (a cold read of one long prompt, one
    // stage, no capture).  Positions [0, kva_frontier) are approximated in the layers at and after the split.
    const KvaConfig& kva = kva_config();
    const KvaEngine& kva_eng = kva_engine();
    const int64_t kva_suffix = kva.effective_suffix();
    bool kva_routine = false;
    const char* kva_why_not = fork_ != nullptr ? "parallel fork"
                                             : kva.decline(kva_eng, pos0, n, LB, LE < 0 ? -1 : LE, (int64_t) g.n_layers,
                                                           embd_rows != nullptr, !tap_layers_.empty(), &kva_routine,
                                                           g.n_layers != 48 || g.n_expert != 512);
    if (kva_why_not == nullptr && (g.n_layers != 48 || g.n_expert != 512)) {
        // STRATA_KVA_ANY_MODEL=1 (research): allowed on a shape KVA was not measured on, with a warning once
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "strata prefill: WARNING: STRATA_KVA_ANY_MODEL=1: KVA was only measured on Qwen3.8-Flash-Next "
                                 "(48 layers, 512 experts); this model has %lld layers and %lld experts\n",
                         (long long) g.n_layers, (long long) g.n_expert);
    }
    const bool kva_run = kva_why_not == nullptr;
    const int64_t kva_split = std::min<int64_t>(std::max<int64_t>(kva.split, 1), g.n_layers);
    const int64_t kva_frontier = std::max<int64_t>(0, n - kva_suffix);
    static KvaTap kva_capture;   // process-wide: one cold read at a time, so the per-layer position is enough
    static KvaTap kva_oracle;
    int64_t kva_positions = 0, kva_chunks = 0;   // what actually took the approximate path (diagnostics)
    kva_floor_ = 0;   // this run's: raised below as chunks are approximated
    if (kva.capture && kva_capture.f.empty()) kva_capture.open(kva.capture_dir, kva.capture_fp32);
    if (kva.capture && pos0 == 0 && hand_in_ == nullptr) kva_capture.begin_prompt();   // one prompt per capture
    if (kva_run && kva.mode == KvaConfig::Mode::Oracle && kva_oracle.f.empty())
        kva_oracle.open(kva.oracle_dir, kva.oracle_fp32);
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    // read once (STRATA_KV_PREFETCH=1/0: the next streamed layer's KV prefix is staged on its own stream)
    static const bool kv_prefetch_on = [] {
        const char* e = std::getenv("STRATA_KV_PREFETCH");
        return e ? std::atoi(e) != 0 : false;
    }();
    const bool kv_prefetch = fork_ == nullptr && kv_prefetch_on;
    if (kv_prefetch) {
        if ((!m.kv_copy && cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (!m.kv_released && cudaEventCreateWithFlags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (!m.kv_ready && cudaEventCreateWithFlags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill: KV prefetch stream/events";
            return false;
        }
    }
    // An early return must drain DMA before the caller refills the borrowed expert slots.
    struct KvDrain {
        cudaStream_t stream;
        ~KvDrain() { if (stream) cudaStreamSynchronize(stream); }
    } kv_drain{kv_prefetch ? m.kv_copy : nullptr};
    KvDrain ple_drain{m.ple_copy};   // STRATA_PLE_COPY_STREAM: no upload left in flight from a buffer the next run refills
    int64_t kv_prefetches = 0;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // layer split: a prompt of one chunk runs the stages one after the other, so the next stage's GPU idles while
    // this one reads; it streams and computes a share of this stage's experts then (set_stage_helper), in the
    // place of a --peer-device peer, and gives the stage back its own buffers when the run ends
    // the chunk this prompt is read in: the buffers' size, or with --prefill-pipe on a layer split the one that keeps
    // every stage busy (pipeline_chunk: 1 evens today's chunk count out, a number > 1 is the rig's b/a). Only the first
    // stage chooses: a later one is handed one chunk at a time. A run the engine forced (force_chunk: one part of a
    // segment it planned on its whole length) reads in that chunk and keeps the segment's single/planned flags.
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 ? 0 : plan_chunk(n);
    // #879 fix (15.12.): this local C (chunk token count) shadows the file-scope geometry C
    // (ssm_conv_channels, the conv/GDN row stride). The FORK branch loop must stride by the
    // GLOBAL width, so it is captured here before the shadow takes effect.
    const int64_t conv_stride_C = C;
    const int64_t C = forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
    const bool single_chunk = hand_in_ == nullptr ? (forced > 0 ? forced_single : n <= C) : single_chunk_;
    // a read the pipe chunked takes no CPU share: its chunks overlap on the stages by design, and which stage won the
    // pool would decide which experts the CPU computed (other bits) - timing, where the chunks are a function of n
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    const bool helped = single_chunk && bind_stage_helper(n);
    if (helped) std::swap(m.pp, m.help_pp);
    struct HelpScope {
        Impl& m;
        bool on;
        ~HelpScope() {
            if (!on) return;
            const core::OnDevice d(m.pp->dev);   // its work is done before the stage hands over; settle its streams
            cudaStreamSynchronize(m.pp->s_cp);
            cudaStreamSynchronize(m.pp->s_out);
            cudaStreamSynchronize(m.pp->s);
            std::swap(m.pp, m.help_pp);
        }
    } help_scope{m, helped};
    PfTimer pt;
    PeTimer pe;
    if (m.pp) pe.dev = m.pp->dev; else pe.on = false;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T), m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    const ForkSpec* active_fork = fork_;
    auto ple_gather = [&m, &ss, tokens, n, prev0, C, active_fork](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = std::min(C, n - c0);
        if (active_fork != nullptr) {
            for (size_t bi = 0; bi < active_fork->off.size(); ++bi) {
                const int64_t off = active_fork->off[bi], len = active_fork->len[bi];
                int32_t pv[2] = {prev0[0], prev0[1]};
                for (int64_t t = 0; t < len; ++t) {
                    const int32_t tok = (int32_t) tokens[off + t];
                    strata::kernels::engram_rows(&tok, pv, 1, ss.ple.consts,
                                                m.ple_rows[buf].data() + (off + t) * strata::kernels::PLE_N_HEADS);
                    pv[0] = pv[1];
                    pv[1] = tok;
                }
            }
        } else {
            auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
            int32_t pv[2] = {at(c0), at(c0 + 1)};
            for (int64_t t = 0; t < T; ++t) {
                const int32_t tok = (int32_t) tokens[c0 + t];
                strata::kernels::engram_rows(&tok, pv, 1, ss.ple.consts,
                                            m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
                pv[0] = pv[1];
                pv[1] = tok;
            }
        }
        // STRATA_PLE_COMPACT=1: the raw rows (1,440 bytes a token instead of 10,240 floats' bytes) into the same pinned
        // buffer; ple_land uploads them and dequantizes on the device
        if (ple_compact_on() && m.ple_pageable[buf].empty() && m.ple_raw_dev != nullptr &&
            ss.ple.table->gather_raw_iq4nl(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf])) {
            m.ple_compact[buf] = true;
            return true;
        }
        m.ple_compact[buf] = false;
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    if (hand_in_ == nullptr) stopped_at_ = -1;
#if defined(STRATA_HAVE_DFLASH2)
    std::vector<int> tap_slot;
    // the taps of the layers THIS stage runs (the whole model without a split), at [row][its taps][n_embd]; on a split the callback of each stage
    // gets its own share and the engine lands them on the drafter's card
    const auto tap_style = tap_block_ ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    tap_local_ = core::tap_plan::stage_layers(tap_layers_, tap_style, (int) stage_lb_,
                                              (int) (stage_le_ < 0 ? g.n_layers : stage_le_), (int) g.n_layers);
    if (!tap_local_.empty()) {
        if (tap_dev_ == nullptr &&
            cudaMalloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_local_.size() * (size_t) g.n_embd * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_local_.size(); ++i) tap_slot[(size_t) tap_local_[i]] = (int) i;
    }
#endif
    for (int64_t c0 = 0; c0 < n; c0 += C) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
        // waits for the later stages to read them)
        if (c0 > 0 && hand_in_ == nullptr && stop_at_chunk && stop_at_chunk()) {
            stopped_at_ = c0;
            break;
        }
        if (std::getenv("STRATA_TRACE")) {
            static Clock::time_point t0;   // process-wide: the stages run on different threads
            static bool set = false;
            if (!set) { t0 = Clock::now(); set = true; }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld stage [%lld,%lld) %.1f ms\n", (long long) c0,
                         (long long) n, (long long) stage_lb_, (long long) stage_le_, ms);
            std::fflush(stderr);
        }
        const int64_t T = std::min(C, n - c0), p0 = pos0 + c0;
        // A fused layout carved with a tail (relayout's `tail`, loan_rules.hpp) holds MMQ's rows for that many tokens of a
        // chunk below the stream floor: a longer one would overrun GU / H / Xq / Hq (an illegal access, or a hang).  The
        // lend sizes the tail from the segment, so this is the clean error for anything that drifts from it.
        if (m.fused_bufs && T < stream_all_min() && T > tail_room()) {
            err = "prefill: a chunk of " + std::to_string((long long) T) + " tokens below the stream floor does not fit the fused layout's tail of " +
                  std::to_string((long long) tail_room()) + " tokens";
            return false;
        }
        // STRATA_KVA: this chunk is approximated in the layers at and after the split when its last position is
        // before the request's full-computation suffix; a chunk in the suffix runs the ordinary path everywhere.
        const bool kva_approx = kva_run && (p0 + T <= kva_frontier);
        if (kva_approx) {
            kva_positions += T;
            ++kva_chunks;
            kva_floor_ = p0 + T;   // the chunks are a prefix of the run: this is the first position with real rows
        }
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
#if defined(STRATA_HAVE_DFLASH2)
        // DFlash2 prompt taps: the rows of this chunk at positions >= tap_first_ (the drafter looks back one window)
        const int64_t tap_t0 = (fork_ == nullptr && !oob_ && tap_dev_ != nullptr && !tap_local_.empty()) ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : T;   // out-of-band: the DFlash2 taps are the serve's request business
        const int64_t tap_rows = T - tap_t0;
        if (tap_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the chunk's tapped rows"; return false; }
#else
        const int64_t tap_t0 = 0, tap_rows = 0;
#endif
        ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr && hand_ev_ != nullptr && hand_pieces_ > 0) {
            // STRATA_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
            // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
            // chunk here) every piece is waited for before the one copy.
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = cudaStreamWaitEvent(m.cs, ev[i], 0) == cudaSuccess;
                if (ok && whole && nr > 0)
                    ok = cudaMemcpyAsync(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                         cudaMemcpyHostToDevice, m.cs) == cudaSuccess;
            }
            if (ok && !whole)
                ok = cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice,
                                     m.cs) == cudaSuccess;
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (STRATA_HANDOFF_PIPE): ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr && hand_in_ == m.R && hand_ev_ != nullptr) {
            // Async NVLink P2P stage hand-off: wait on the previous stage's copy event on the GPU stream
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            if (cudaStreamWaitEvent(m.cs, *ev, 0) != cudaSuccess) {
                err = std::string("prefill: the layer split's P2P hand-off wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr && hand_in_ != m.R) {
            if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T;) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                const int64_t row_bytes = N * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);
                int64_t t1 = t + 1;
                while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                cudaError_t e = cudaSuccess;
                if (stage != nullptr) {
                    for (int64_t r = t; r < t1; ++r)
                        std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                    e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                    for (int64_t r = t; r < t1 && e == cudaSuccess; ++r)
                        e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                }
                if (e != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
                t = t1;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
        if (hand_in_ == nullptr) gr_broadcast(m.emb, m.R, T, m.cs);
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (~0.4 s of a 32K prompt)
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
            const size_t raw_bytes = (size_t) T * strata::kernels::PLE_N_HEADS * strata::kernels::PLE_ROW_BYTES;
            // STRATA_PLE_COPY_STREAM: the raw rows go up on their own stream once the previous chunk's dequant has read
            // the buffer (ple_raw_free), and the compute stream waits for them (ple_copied) only at the dequant - the
            // DMA overlaps layer 0 instead of idling the compute queue.  ple_copied still marks that buffer's upload
            // done, on whichever stream ran it, for the host-side reuse guard below.
            const bool ple_side = m.ple_compact[ple_buf] && m.ple_copy != nullptr;
            const cudaStream_t ple_up = ple_side ? m.ple_copy : m.cs;
            if ((ple_side && cudaStreamWaitEvent(m.ple_copy, m.ple_raw_free, 0) != cudaSuccess) ||
                (m.ple_compact[ple_buf]
                     ? cudaMemcpyAsync(m.ple_raw_dev, m.ple_emb_host[ple_buf], raw_bytes, cudaMemcpyHostToDevice, ple_up)
                     : m.ple_pageable[ple_buf].empty()
                     ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, m.cs)
                     : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, m.cs)) !=
                    cudaSuccess ||
                cudaEventRecord(m.ple_copied[ple_buf], ple_up) != cudaSuccess ||
                (ple_side && cudaStreamWaitEvent(m.cs, m.ple_copied[ple_buf], 0) != cudaSuccess)) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (m.ple_compact[ple_buf]) {
                strata::kernels::ple_iq4nl_dequant(m.ple_raw_dev, T * strata::kernels::PLE_N_HEADS, m.ple_emb, m.cs);
                if (ple_side && cudaEventRecord(m.ple_raw_free, m.cs) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            if (c0 + C < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + C, b = ple_buf ^ 1] {
                    strata::aux_cpus::pin_current_thread();
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        if (fork_ != nullptr) {
            for (size_t bi = 0; bi < fork_->off.size(); ++bi)
                for (int64_t t = 0; t < fork_->len[bi]; ++t)
                    strata::kernels::qsa_step_fill(
                        m.steps_host.data() + (fork_->off[bi] + t) * strata::kernels::kStepCount, p0 + t, s);
        } else {
            for (int64_t t = 0; t < T; ++t)
                strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        }
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
            err = "prefill: the QSA step records' upload failed";
            return false;
        }

        const auto loop_plan = strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, LB, LE);
        const bool loop_on = strata::kernels::loop_adapter().loaded();
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        int64_t kv_pending = -1;
        auto kv_prefetch_after = [&](int64_t layer, int64_t ordinal) -> bool {
            if (!kv_prefetch || p0 <= 0 || loop_on) return true;
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (int64_t l = layer; l < LE; ++l) {
                if (!core::is_qsa_layer(g, l)) continue;
                const core::QsaState& state = ss.qsa_states[ordinal];
                if (state.kv_mode != 1) { ++ordinal; continue; }
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (cudaEventRecord(m.kv_released, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (cudaPeekAtLastError() != cudaSuccess ||
                    cudaEventRecord(m.kv_ready, m.kv_copy) != cudaSuccess) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (!kv_prefetch_after(LB, qsa_index)) return false;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (cpu_pool_ != nullptr && cpu_share_on() && !stream_all && !pipe_chunked &&
            !g_share_blocked.load(std::memory_order_acquire)) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        const bool ps_on = stream_all && m.pp && m.pp->ps_frac > 0.0;
        if (m.pp && !ps_on) m.pp->ps_flag.clear();
        // multi-GPU: the peer's ring - issue its copies up to `limit` / give entries back (the peer device is current)
        auto p_issue_until = [&](size_t limit) {
            PeerPrefill& P = *m.pp;
            limit = std::min(limit, P.pseq.size());
            while (P.p_issued < limit) {
                const PeerPrefill::PsEntry& en = P.pseq[P.p_issued];
                const size_t sl = P.p_issued % (size_t) P.RP;
                if (P.plive[sl]) cudaStreamWaitEvent(P.s_cp, P.pused[sl], 0);
                cudaMemcpyAsync(P.pstage[sl], en.blob, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(en.l),
                                cudaMemcpyHostToDevice, P.s_cp);
                cudaEventRecord(P.pcopied[sl], P.s_cp);
                P.plive[sl] = 1;
                ++P.p_issued;
            }
        };
        auto p_release_to = [&](size_t sidx_arg, int32_t e_stop, cudaStream_t ps) {
            PeerPrefill& P = *m.pp;
            while (P.pk < P.pseq_start[sidx_arg + 1] && P.pseq[P.pk].e < e_stop) {
                cudaEventRecord(P.pused[P.pk % (size_t) P.RP], ps);
                ++P.pk;
                p_issue_until(P.pk + (size_t) P.RP);
            }
        };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            seq_start.assign(loop_plan.size() + 1, 0);
            std::vector<Stager::Job> js;
            if (ps_on) {
                m.pp->pseq.clear();
                m.pp->pseq_start.assign(loop_plan.size() + 1, 0);
                m.pp->ps_flag.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.pp->p_issued = m.pp->pk = 0;
            }
            double ps_acc = 0.0;
            // STRATA_KVA: a layer that will not run its MoE half must not queue expert transfers either - the
            // transfer plan is where the avoidable cost lives (the research handoff's "expert transfers must be
            // skipped too").  `kva_skips_layer` is the one place the two conditions meet.
            auto kva_skips_layer = [&](int64_t l) {
                return kva_approx && !loop_on && l >= kva_split &&
                       (kva.only == KvaConfig::Only::All ||
                        (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            };
            for (size_t si = 0; si < loop_plan.size(); ++si) {
                const int64_t l = loop_plan[si].layer;
                seq_start[si] = seq.size();
                if (ps_on) m.pp->pseq_start[si] = m.pp->pseq.size();
                if (kva_skips_layer(l)) continue;   // no transfer for a layer whose MoE half is skipped
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.pp && m.pp->peer && m.pp->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->transient(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                    } else {
                        b = m.src->blob_stable(l, e);
                        if (!b) { err = "prefill: expert source has no blob"; return false; }
                        if (ps_on && m.src->pinned(l, e)) {   // multi-GPU: every ps_frac-th one goes to the peer's ring
                            ps_acc += m.pp->ps_frac;
                            if (ps_acc >= 1.0) {
                                ps_acc -= 1.0;
                                m.pp->pseq.push_back({(int32_t) l, e, b});
                                m.pp->ps_flag[(size_t) l * m.g->n_expert + e] = 1;
                                continue;
                            }
                        }
                        if (!m.src->pinned(l, e)) {
                            job = (int) js.size();
                            js.push_back({b, (size_t) lay0.blob_bytes(l)});
                        }
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            seq_start[loop_plan.size()] = seq.size();
            if (ps_on) m.pp->pseq_start[loop_plan.size()] = m.pp->pseq.size();
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                if (en.job < 0) {
                    cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                cudaEventRecord(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const int copy_event_every = [] {
            const char* v = std::getenv("STRATA_PREFILL_COPY_EVENT_EVERY");
            return strata::prefill::copy_event_every_from(v ? std::atoi(v) : 1);
        }();
        static const bool copy_wait_dedupe = [] {
            const char* v = std::getenv("STRATA_PREFILL_COPY_WAIT_DEDUPE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        // STRATA_PREFILL_ROUTED_STREAM=1 (opt-in, routed_stream.hpp): the issuer keeps at most a few copies queued
        // ahead of the link (STRATA_PREFILL_ROUTED_STREAM_DEPTH, default 16), each layer's routing is published once
        // its router has run (host grouping below), and an entry not yet issued that no token of the chunk routes to
        // is dropped.  Routed entries are copied as below, into the same slots: the same bits.  The threaded issuer
        // on one GPU only (no peer prompt ring), and not with STRATA_PREFILL_COPY_EVENT_EVERY > 1 or
        // STRATA_PREFILL_COPY_WAIT_DEDUPE=1, whose copy records the routed walk does not write (routed_stream::eligible);
        // unset, nothing here runs and the loop below is the walk.  Declared
        // before the issuer thread, so they outlive it on every return (IssuerJoin joins it first).
        static const bool rs_env = routed_stream::enabled_from(std::getenv("STRATA_PREFILL_ROUTED_STREAM"));
        static const int rs_depth = routed_stream::depth_from(std::getenv("STRATA_PREFILL_ROUTED_STREAM_DEPTH"));
        const bool rs_on = !loop_on && rs_env && routed_stream::eligible(
            stream_all, issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe);
        routed_stream::RouteGate rs_gate;
        size_t rs_dropped = 0;
        if (rs_on) {
            rs_gate.reset(g.n_layers, (int32_t) m.g->n_expert);
            if (static bool said = false; !said) {
                said = true;
                std::fprintf(stderr, "strata: STRATA_PREFILL_ROUTED_STREAM=1: a streamed prompt chunk drops the experts no token "
                                     "routes to before they are copied (at most %d copies queued ahead of the link)\n", rs_depth);
            }
        } else if (rs_env && stream_all) {
            if (static bool said_off = false; !said_off) {
                said_off = true;
                std::fprintf(stderr, "strata: STRATA_PREFILL_ROUTED_STREAM=1 is not used: %s\n",
                             routed_stream::held_off(issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe));
            }
        }
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        // Opt-in, the threaded issuer only: under WDDM every cudaEventRecord and cross-stream wait is a
        // submission of its own (~80 / ~45 us each on a 6900 XT under Windows 11, ~3 / ~0 us on Linux), and the
        // streamed walk paid one record and one wait per expert although a group gathers after ONE wait on its last
        // copy and is released by ONE event.  STRATA_PREFILL_COPY_EVENT_EVERY=N records the copied event every N-th
        // entry (and before the issuer waits, and on the last), and the consumer waits on the first recorded entry at or
        // after the one it needs (the copy stream is in order).  STRATA_PREFILL_COPY_WAIT_DEDUPE=1 skips the copy
        // stream's wait on a slot's release event when the previous slot was released by the same event (one flush).
        // The same copies into the same slots: the same bytes.
        const bool sparse_copied = threaded_issue && copy_event_every > 1;
        if (threaded_issue && (sparse_copied || copy_wait_dedupe)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata: prompt copies: a copied event every %d streamed experts "
                                     "(STRATA_PREFILL_COPY_EVENT_EVERY), %s (STRATA_PREFILL_COPY_WAIT_DEDUPE)\n",
                             copy_event_every, copy_wait_dedupe ? "one wait per release event" : "a wait per slot");
            }
        }
        std::vector<std::atomic<int64_t>> rec_of(sparse_copied ? (size_t) m.ring : 0);   // the entry a slot's event marks
        for (auto& r : rec_of) r.store(-1, std::memory_order_relaxed);
        std::atomic<size_t> a_rec{0};   // 1 + the last entry whose copied event is recorded
        int64_t iss_waits = 0, iss_dedup = 0;
        if (threaded_issue) {
            issuer = std::thread([&] {
                strata::platform::name_this_thread("strata-issue");
                strata::aux_cpus::pin_current_thread();
                const core::OnDevice od(m.device);
                if (rs_on) {
                    auto ops = routed_stream::make_ops(
                        [&] { return a_consumed.load(std::memory_order_acquire); },
                        [&] { return a_stop.load(std::memory_order_acquire); },
                        [&](int sl) { return cudaEventQuery(m.copied[sl]) != cudaErrorNotReady; },
                        [](const StreamEntry& en) { return en.job < 0; },
                        [&](size_t idx, int sl) {   // the copy of the loop below, unchanged
                            const StreamEntry& en = seq[idx];
                            const auto th = Clock::now();
                            const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                            if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                            if (en.job < 0) {
                                cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                                ++iss_dma;
                            } else {
                                const uint8_t* hb = m.stager->wait(en.job);
                                cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                                m.stager->issued_one(en.job, m.copy);
                            }
                            cudaEventRecord(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            iss_ms += ms_since(th);
                            ++iss_streamed;
                        },
                        [] { std::this_thread::yield(); });
                    rs_dropped = routed_stream::issue_walk(seq, (size_t) m.ring, rs_depth, rs_gate, a_issued, ops).dropped;
                    return;
                }
                int64_t last_rec = -1;   // sparse_copied: the last entry whose copied event is recorded
                int prev_rel = -1;       // dedupe: the release event the copy stream waited on for the previous entry
                auto record = [&](size_t i) {
                    cudaEventRecord(m.copied[i % (size_t) m.ring], m.copy);
                    rec_of[i % (size_t) m.ring].store((int64_t) i, std::memory_order_release);
                    a_rec.store(i + 1, std::memory_order_release);
                    last_rec = (int64_t) i;
                };
                // before the issuer waits: what it issued is covered, so no consumer waits on an entry with no event
                auto cover = [&](size_t idx) { if (sparse_copied && idx > 0 && last_rec < (int64_t) idx - 1) record(idx - 1); };
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        cover(idx);
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    if (m.stage_live[sl]) {
                        // Both this slot and the previous one must have been released in THIS walk (idx - 1 >= ring: the
                        // previous slot's event of an earlier walk could be re-recorded by this walk's first flush), and
                        // the ring must be longer than one MMQ group (a flush of a whole ring would re-record the event
                        // after the previous slot's wait).  Then the same event means the same flush, and the wait for
                        // the previous slot already covers this one.
                        const int rel = m.used_of[sl];
                        if (copy_wait_dedupe && strata::prefill::copy_wait_dedupe_ok(idx, m.ring, MMQ_GROUP, rel, prev_rel)) {
                            ++iss_dedup;
                        } else {
                            cudaStreamWaitEvent(m.copy, m.used[rel], 0);
                            ++iss_waits;
                        }
                        prev_rel = rel;
                    } else {
                        prev_rel = -1;
                    }
                    if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        cover(idx);   // the stager may make the issuer wait
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                    if (!sparse_copied) cudaEventRecord(m.copied[sl], m.copy);
                    else if (strata::prefill::copy_event_due(idx, seq.size(), copy_event_every)) record(idx);
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        // the compute stream waits for entry k's copy: on its slot's event (`slot`, as before this switch existed), or
        // (sparse_copied) on the first recorded entry at or after it.  That event's slot cannot be re-recorded before k
        // is given back (the issuer stays a ring ahead).
        auto wait_copied = [&](size_t k, size_t slot) {
            if (!sparse_copied) {
                cudaStreamWaitEvent(m.cs, m.copied[slot], 0);
                return;
            }
            while (a_rec.load(std::memory_order_acquire) <= k) std::this_thread::yield();
            const size_t hi = a_rec.load(std::memory_order_acquire);
            // (hi - 1 is always recorded, so the last entry is only the fallback that covers k all the same)
            const size_t r = strata::prefill::copy_event_entry(k, hi, [&](size_t e) {
                return rec_of[e % (size_t) m.ring].load(std::memory_order_acquire) == (int64_t) e;
            });
            cudaStreamWaitEvent(m.cs, m.copied[r % (size_t) m.ring], 0);
        };
        size_t given_upto = 0;   // STRATA_I8_DEFER: the last count handed back to the stager
        auto give_back = [&](size_t upto) {
            given_upto = upto;
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        if (ps_on) {
            int pd = 0;
            cudaGetDevice(&pd);
            cudaSetDevice(m.pp->dev);
            p_issue_until((size_t) m.pp->RP);
            cudaSetDevice(pd);
        }
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        // #579 #613 (opt-in diagnosis, STRATA_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
        static const bool step_sync = [] { const char* e = std::getenv("STRATA_PF_STEP_SYNC"); return e && e[0] == '1'; }();
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const cudaError_t a = cudaStreamSynchronize(m.cs), b = cudaStreamSynchronize(m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
                std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
        };
        // STOP between two layers (STRATA_STOP_LAYERS=0: only between chunks, as before).  A cancelled batched read keeps none
        // of its session, only the checkpoints saved before it (generate.cpp: pp_exact), so the chunk is given up where it is:
        // the expert copies end, then this card finishes what was queued, so the next request starts on a quiet card.
        static const bool stop_in_chunk = [] {
            const char* v = std::getenv("STRATA_STOP_LAYERS");
            return v == nullptr || std::atoi(v) != 0;
        }();
        for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx) {
            const strata::kernels::LoopStep& stp = loop_plan[sidx];
            const int64_t l = stp.layer;
            const int pass = stp.pass;
            if (sidx > 0 && stop_in_chunk && should_stop && should_stop()) {
                a_stop.store(true, std::memory_order_release);
                if (issuer.joinable()) issuer.join();
                if (stream_all) m.stager->finish();
                if (m.pp != nullptr && m.pp->s != nullptr) {
                    const core::OnDevice od(m.pp->dev);
                    (void) cudaStreamSynchronize(m.pp->s);
                    if (m.pp->s_out != nullptr) (void) cudaStreamSynchronize(m.pp->s_out);
                }
                (void) cudaDeviceSynchronize();
                std::fprintf(stderr, "strata prefill: stopped in the chunk from token %lld before layer %lld (STOP)\n",
                             (long long) p0, (long long) l);
                err = "cancelled";
                return false;
            }
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            if (sidx > 0) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", loop_plan[sidx - 1].layer);
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            const core::LayerView v(*m.wt, l);
            // STRATA_KVA: `kva_layer` means this layer's output has no consumer left for this chunk, so only its
            // state advances; `kva_subst` means the block input itself is replayed from a capture (oracle mode).
            const bool kva_layer = kva_approx && !loop_on && l >= kva_split &&
                                   (kva.only == KvaConfig::Only::All ||
                                    (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            // STRATA_KVA_SKIP=moe: the layer's attention half (GDN or QSA, outputs included) runs in full and only the MoE
            // half is skipped; `kva_state_only` is the default form, where only the state advances
            const bool kva_moe_only = kva_layer && kva.skip == KvaConfig::Skip::Moe;
            const bool kva_state_only = kva_layer && !kva_moe_only;
            const bool kva_subst = kva_layer && kva.mode == KvaConfig::Mode::Oracle;
            const bool kva_cap_layer = !loop_on && kva.capture && LB == 0 && (LE < 0 || LE == g.n_layers) && l >= kva_split;
            if (pass == 0 && l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on (a wait for the SSD read of the first chunk lands on "ple")
                pt.mark(kPfPle, cs);
                if (!ple_land()) return false;
            }
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && pass == 0 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const size_t ple_hb = (size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
                if (fork_ != nullptr && m.fork_ple_bytes < ple_hb) {
                    float* buf = nullptr;
                    if (cudaMalloc((void**) &buf, ple_hb) != cudaSuccess) {
                        err = "prefill (fork): no VRAM for PLE history save";
                        return false;
                    }
                    m.owned.push_back(buf);
                    m.fork_ple = buf;
                    m.fork_ple_bytes = ple_hb;
                }
                if (fork_ != nullptr && cudaMemcpyAsync(m.fork_ple, ss.ple.hist, ple_hb, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                    err = "prefill (fork): PLE save failed";
                    return false;
                }
                auto run_ple_slice = [&](int64_t p_off, int64_t p_len) -> bool {
                    if (ple_batch) {
                        const strata::kernels::PleWeights& pw = ss.ple.w;
                        constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                        const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                        const int64_t SB = std::min<int64_t>(p_len, (int64_t) (m.region_bytes / per_token));
                        for (int64_t s0 = 0; s0 < p_len; s0 += SB) {
                            const int64_t nb = std::min(SB, p_len - s0);
                            uint8_t* q = m.region;
                            auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                            float* key = carve_f((size_t) nb * HD);
                            float* qn = carve_f((size_t) nb * HD);
                            float* gated = carve_f((size_t) nb * HD);
                            float* val = carve_f((size_t) nb * N);
                            float* gate = carve_f((size_t) nb * 4);
                            uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                            uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                            const float* emb = m.ple_emb + (p_off + s0) * N;
                            if (pw.key_bf16 != nullptr) {
                                to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                                m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                                if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                            } else {
                                to_f16(emb, e16, nb * N, m.cs);
                                m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                                to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                            }
                            m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                            if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                            try {
                                strata::kernels::native_ple_postops_batch(key, m.R + (p_off + s0) * D, val, ss.ple.hist, pw, qn, gated,
                                                                          gate, (int) nb, m.cs);
                            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                        }
                    } else {
                        for (int64_t t = 0; t < p_len; ++t) {
                            strata::kernels::PleOut po;
                            po.normalized = m.ple_norm;
                            po.result = m.R + (p_off + t) * D;
                            try {
                                strata::kernels::ple_block(m.ple_emb + (p_off + t) * N, m.R + (p_off + t) * D, ss.ple.hist, ss.ple.w, po,
                                                           ss.ple.scratch, m.cs);
                            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                            strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
                        }
                    }
                    return true;
                };
                if (fork_ != nullptr) {
                    for (size_t bi = 0; bi < fork_->off.size(); ++bi) {
                        if (bi > 0) cudaMemcpyAsync(ss.ple.hist, m.fork_ple, ple_hb, cudaMemcpyDeviceToDevice, m.cs);
                        if (!run_ple_slice(fork_->off[bi], fork_->len[bi])) return false;
                    }
                    cudaMemcpyAsync(ss.ple.hist, m.fork_ple, ple_hb, cudaMemcpyDeviceToDevice, m.cs);
                } else {
                    if (!run_ple_slice(0, T)) return false;
                }
                stats_.ms_ple += ms_since(tp);
            }
            // ext seam S1 (prefill_layer_input): the residual ENTERING the layer, handed to whatever extension is
            // attached (ext/system-one today: its Layer-input LoRA + the Stage-A P3B1 capture tap, which the plugin
            // packs itself). One line in core; with no extension built it folds to nothing. Skipped inside a fork
            // walk (branch scoring is not a tick), exactly as the fork's own two taps were.
            if (!strata::ext::on_layer_input(l, m.R, T, g.hc, g.n_embd, m.cs, fork_ != nullptr, err)) return false;
            // STRATA_KVA: the capture and the oracle hook the residual ENTERING the layer - the vector a projector
            // has to produce for it.  A capture run is an ordinary full read; the oracle replaces the input.
            if (kva_cap_layer && !kva_capture.write(l, m.R, T, p0, D, cs)) { err = kva_capture.err; return false; }
            if (kva_subst) {
                if (!kva_oracle.read(l, m.R, T, p0, D, cs)) { err = kva_oracle.err; return false; }
                normed = false;   // the previous half's norm of R is stale once the input is replaced
            }
            if (stp.save_anchor_before) {
                cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
            }
            if (stp.run_workspace_entry) {
                strata::kernels::loop_workspace_entry(m.R_anchor, m.R_mprev, m.R, pass - 1, (int) T, m.cs);
                normed = false;
            }
            if (stp.run_cross_pass_mixer) {
                strata::kernels::loop_cross_pass_mixer(m.R, m.R_mprev, m.R, pass - 1, stp.core_step, (int) T, m.cs);
                normed = false;
            }
            for (int half = 0; half < 2; ++half) {
                if (kva_moe_only && half == 1) {
                    // KVA moe-skip: the attention half wrote its output into R; this layer's MoE half has no consumer
                    // left for an approximated chunk, so it (and its expert transfers) is skipped.  R is not normed for
                    // it (the write after the attention half normed it with this layer's FFN weights).
                    normed = false;
                    consumed = std::max(consumed, seq_start[sidx + 1]);
                    give_back(consumed);
                    break;
                }
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                // STRATA_HC_Q8 without a bf16 copy: this path's GEMMs read bf16, so the matrices are dequantized per half
                core::WeightRef wd_q8, wu_q8;
                if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                    wd_q8 = *wd; wu_q8 = *wu;
                    wd_q8.data = core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0);
                    wu_q8.data = core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0);
                    if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wd = &wd_q8; wu = &wu_q8;
                }
                pt.mark(kPfHc, cs);
                // the xn16 token stride of this chunk (the writers of both halves and of the fused write-backs use it)
                const int64_t ldx = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() &&
                                            !m.xn16_lo ? D + XN_PAD : D;
                const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;   // xn16 holds FP16 (its writers and readers below)
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16);
                else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                normed = false;
                pt.mark(kPfHcDown, cs);   // STRATA_PREFILL_TIMING: the hyper-connection read's parts on their own lines (norm stays on "hc read")
                bool hcd = false;
                bool hdown = false;
                if (wd->q8_scale == nullptr && ldx != D && !pf_hcdown()) {   // not with STRATA_HC_REQ8's int8 rows   // STRATA_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
                } else if (wd->q8_scale == nullptr && ldx != D) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !strata_pf_hcdown_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo, m.inj, T, D, m.cs)) {
                        err = "prefill: STRATA_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                if (!hcd && !hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                pt.mark(kPfHcUp, cs);
                bool upmixed = false;
                // on the FP16 prompt path (m.f16_io) lo16 holds FP16 bits (act16) and gr_upmix reads it on the FP16 matrix-core builtin (g_act_f16)
                if (wu->q8_scale == nullptr && hc_upmix() && T >= std::max(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() && !m.lo16_lo && !m.mixed_bf_lo &&
                    wu->kind == core::WeightKind::Bf16InF32 && wu->data && wu->ne0 == LR && wu->ne1 == D) {
                    static int checks = [] { const char* e = std::getenv("STRATA_HC_UPMIX_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {   // the default pair first, kept for the comparison
                        --checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        cudaMemcpyAsync(ref.data(), m.mixed, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                        cudaMemcpyAsync(got.data(), m.mixed, got.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                    }
                }
                bool gated_f16 = false;
                if (!upmixed) {
                    m.gemm.arm_raw_f16(!m.lo16_lo);
                    if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                    gated_f16 = m.gemm.take_raw_f16();
                }
                pt.mark(kPfHcInj, cs);
                if (!hcd && !bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                pt.mark(kPfHcMix, cs);
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo, gated_f16);
                } else {
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo, gated_f16);
                }

                if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                    core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                    core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                }
#if defined(STRATA_HAVE_DFLASH2)
#ifdef STRATA_WITH_LOOP
                if (half == 0 && tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0 &&
                    strata::kernels::loop_tap_pass(stp, la_pf, loop_bypass_))
#else
                if (half == 0 && tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0)
#endif
                    strata::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, tap_dev_ + (size_t) tap_slot[(size_t) l] * N,
                                                  (int64_t) tap_local_.size() * N, N, 1, (int) tap_rows, m.cs);
#endif
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN (defined in prefill_attn.cpp) =======================
                    if (!m.run_gdn_layer({g, ss, v, pt, cs, l, pass, stp.gdn_slot, gdn_floats, conv_stride_C, T,
                                        loop_on, kva_state_only,
                                        fork_ != nullptr ? &fork_->off : nullptr,
                                        fork_ != nullptr ? &fork_->len : nullptr, p0}, err)) return false;
                    ++gdn_index;
                    if (kva_state_only) {
                        // the layer consumed no expert: its stream entries must still be released, or the issuer
                        // thread fills the ring and the next fully computed layer waits for a copy that never comes
                        consumed = std::max(consumed, seq_start[sidx + 1]);
                        give_back(consumed);
                        break;   // state advanced: no gated residual write, no MoE half of this layer
                    }
                } else if (half == 0) {
                    // ======================= QSA (defined in prefill_attn.cpp) =======================
                    if (!m.run_qsa_layer({g, ss, s, v, pt, cs, l, pass, stp.qsa_slot, qsa_index, kv_pending, p0, pos0, n, T,
                                        loop_on, kva_state_only, step_sync,
                                        fork_ != nullptr ? &fork_->off : nullptr,
                                        fork_ != nullptr ? &fork_->len : nullptr}, err)) return false;
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                    if (kva_state_only) {
                        consumed = std::max(consumed, seq_start[sidx + 1]);
                        give_back(consumed);
                        break;
                    }
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.logits, (int) m.g->n_expert, pass, l, strata::kernels::LoopTarget::kMoeGate, (int) T, m.cs);
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    // (No !fork_ guard needed: run_impl shadows on_router_layer whenever fork_ is set —
                    // the binding clears it around run_fork, and generate.cpp's own fork path never
                    // sets it — so branch suffixes never pollute tick telemetry.)
                    if (on_router_layer) {
                        if (!on_router_layer(l, m.mixed, m.logits, m.ids, T, m.g->n_embd, m.g->n_expert, m.g->n_expert_used, m.cs, err))
                            return false;
                    }
                    // RESEARCH HOOK (141-research, opt-in, never on by default): STRATA_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in STRATA_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // STRATA_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        static const char* feat_path = std::getenv("STRATA_DBG_FEAT");
                        static const char* ovr_path = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = std::getenv("STRATA_DBG_FEAT_LAYERS");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); int v = std::atoi(s.substr(i, j - i).c_str()); if (v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [] {
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    Ovr o; o.ids.resize((size_t) h[2] * K); o.w.resize((size_t) h[2] * K);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                cudaMemcpy(hid.data(), m.ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                                cudaMemcpy(hw.data(), m.w, hw.size() * 4, cudaMemcpyDeviceToHost);
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) { ids16[i] = (uint16_t) hid[i]; const uint32_t b = *(const uint32_t*) &hw[i]; w16[i] = (b & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((b >> 16) | 64u) : (uint16_t) ((b + 0x8000u) >> 16); }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                std::fwrite(hd, 4, 4, ff);
                                std::fwrite(ids16.data(), 2, ids16.size(), ff);
                                std::fwrite(w16.data(), 2, w16.size(), ff);   // bf16 weights
                                if (hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    cudaMemcpy(hx.data(), m.mixed_bf, hx.size() * 2, cudaMemcpyDeviceToHost);
                                    std::fwrite(hx.data(), 2, hx.size(), ff);
                                }
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                cudaMemcpy(m.ids, it->second.ids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                                cudaMemcpy(m.w, it->second.w.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                            }
                        }
                    }
                    // the shared expert and its scalar gate
                    bool shared_f16 = false;
                    auto shared_expert = [&]() -> bool {
                        m.gemm.arm_raw_f16(!loop_on);
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                        const bool sg_f16 = m.gemm.take_raw_f16();
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.sgate, kFF, pass, l, strata::kernels::LoopTarget::kShGate, (int) T, m.cs);
                        m.gemm.arm_raw_f16(!loop_on);
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                        const bool su_f16 = m.gemm.take_raw_f16();
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.sup, kFF, pass, l, strata::kernels::LoopTarget::kShUp, (int) T, m.cs);
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs, sg_f16, su_f16);
                        m.gemm.arm_raw_f16(!loop_on && !m.pp);
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        shared_f16 = m.gemm.take_raw_f16();
                        if (loop_on) strata::kernels::loop_lora_add_f16(m.sh_h, kFF, m.shared, (int) N, pass, l, strata::kernels::LoopTarget::kShDown, (int) T, m.cs);
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        return true;
                    };
                    // Only the router needs to finish before readback. Queue the shared expert afterwards
                    // so it can overlap CPU grouping and the routed-only path's initial expert uploads.
                    const bool defer_shared = !stream_all && stream_ahead_enabled();
                    if (!defer_shared && !shared_expert()) return false;
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 and MMQ
                    // paths and on the multi-GPU prompt paths (the peer, the layer split's helper: MMQ); the fused
                    // kernels do not rotate (and have no trellis types), so a folded layer takes MMQ instead
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    // STRATA_EXPERT_NIBBLE=1: a layer whose gate/up experts are 4-bit codes in their slots is gathered
                    // for MMQ as the GGUF blocks rebuilt from them (core::nibble::gather_gguf); every other expert path
                    // reads GGUF blocks in the slot, so it stops there instead (never a wrong answer)
#if STRATA_EXPERT_NIBBLE_BUILT   // every guard of this switch is compiled out of the other builds
                    const core::nibble::LayerVram& nib_l = core::nibble::layer(l);
#endif
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? m.had_sx[(size_t) l] : nullptr;   // resolved in init
                    const float* had_sh = had_d ? m.had_sh[(size_t) l] : nullptr;
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_ut = lay.native ? (int) lay.fmt[(size_t) l].role_type(1) : mmq_gt;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device with MMQ: MMQ only, whether or not the peer took the prompt path (set_peer can decline), as
                    // fused_ring() sized the ring and the buffers for it.  Without MMQ the share is always declined: the
                    // kernels the walk picks without the flag, in MMQ's buffer layout (own_only_line.hpp peer_keeps_mmq)
                    const bool no_peer = !m.pp && !strata::prefill::peer_keeps_mmq(core::peer_portable(), kPfOwnOnlyBuild);
                    const bool fused_only = mmq_plan().any && mmq_plan().fo[(size_t) l];
                    const bool fold_ok = had_block == 128 && ((mmq_gt == 145 && mmq_dt == 146) || (mmq_gt == 144 && mmq_dt == 144)) &&
                                         (!had_gu || m.Xr != nullptr);
                    const bool fused_nat = (use_mmq || fused_only) && stream_all && no_peer && lay.native && ((!had_gu && !had_d) || fold_ok) &&
                                           fused::native_supported(mmq_gt, mmq_dt, mmq_ut);
#if defined(STRATA_PF_OWN_ONLY)
                    const bool fused_l = ((use_mmq || fused_only) && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
#else
                    const bool fused_l = (use_mmq && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
#endif
                    bool dm16_used = false;   // STRATA_PF_DM16: this layer's down rows are FP16 (fused::dm_f16_used() after the experts)
                    bool fz_staged_l = false;   // P4-SMALL: this staged chunk's groups ran on the fused kernels (GU / H hold their tables and int8 rows)
                    if (m.group_cap > 0 && (fused_l || !use_mmq)) {   // GU / H / Hq are one group's size
                        err = "prefill: STRATA_PF_GROUP_SCRATCH needs MMQ on every layer (a layer took the fused or FP16 path)";
                        return false;
                    }
                    // #583 / #954: the fused layout's GU/H/Xq hold the grouping tables and the int8 rows, sized for
                    // stream_all_min() - 1 tokens of MMQ's rows, so a layer that takes MMQ or the FP16 path at the FULL
                    // chunk would write T*K rows into a (stream_all_min() - 1)*K-row buffer: an illegal access, or a kernel
                    // that never returns (the first ck() to see it is `prefill mmq: iota`, one prompt later).  fused_layout()
                    // and fused_ring() keep the shrink and this decision in step; this is the backstop for anything that
                    // drifts: a clear error, never a hang.
                    // STRATA_DBG_FORCE_SLOW_LAYER=1 (a test of the backstop): layer 0 counts as one the fused path does not take
                    static const bool force_slow = [] { const char* e = std::getenv("STRATA_DBG_FORCE_SLOW_LAYER"); return e && e[0] == '1'; }();
                    if ((!fused_l || (force_slow && l == 0)) && m.fused_bufs && T >= stream_all_min()) {
                        err = "prefill: the fused layout's MoE buffers are too small for layer " + std::to_string(l) +
                              "'s expert path at a chunk of " + std::to_string(T) + " tokens";
                        return false;
                    }
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    bool peer_now = false;                // multi-GPU: the peer computed rows of this layer (MMQ path only)
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    std::vector<char> on_cpu;
                    std::vector<const uint8_t*> cpu_blob;   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    std::future<bool> cpu_fut;
                    bool cpu_x_async = false;
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0, cpu_at = 0;   // cpu_at: the CPU's first row of Dm
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
#if STRATA_EXPERT_NIBBLE_BUILT
                    if (fused_l && nib_l.on) core::nibble::fatal(l, "the prompt path's fused experts", "they read GGUF blocks");
#endif
                    if (fused_l) {
                        constexpr int kTypeNvfp4 = (int) strata::quant::Type::NVFP4;
                        const bool fp4_nat = fused_nat && !had_gu && !had_d && mmq_gt == kTypeNvfp4 &&
                                             mmq_dt == kTypeNvfp4 && fp4_tc::wanted();
                        const bool fp8_nat = !fp4_nat && fused_nat && !had_gu && !had_d &&
                                             fp8_mxf_tc::wanted(mmq_gt, mmq_dt);
                        if (fp4_nat) {
                            if (static bool said_fp4 = false; !said_fp4) {
                                said_fp4 = true;
                                std::fprintf(stderr, "strata: prompt NVFP4 experts on the Blackwell mxf4nvf4 tensor-core "
                                                     "kernels (STRATA_PREFILL_NVFP4=w4a4)\n");
                            }
                        } else if (fp8_nat) {
                            if (static bool said_fp8 = false; !said_fp8) {
                                said_fp8 = true;
                                std::fprintf(stderr, "strata: prompt experts on the Blackwell mxf8f6f4 tensor-core "
                                                     "kernels (STRATA_PF_MXFP8_MOE=0 disables)\n");
                            }
                        } else if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to NVFP4 (Blackwell w4a4), MXFP8 (Blackwell mxf8f6f4), or int8 once per token
                        if (fp4_nat) fp4_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        else if (fp8_nat) fp8_mxf_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        else if (fused_nat && had_gu) {   // (a folded trellis gate/up: its input rotated, as the MMQ path's xsrc = m.Xr)
                            strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                            fused::quantize_act_native(m.Xr, T, N, m.Xq, m.cs);
                        } else if (fused_nat) fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        // (a folded trellis down: H rotated inside experts_native; off again after the layer's launches)
                        if (fused_nat && had_d) fused::set_down_rotation(true, had_sh);
                        // STRATA_PF_P1A=1 (gfx1151): the layer input's FP16 rows for the P1A kernels (p1a_input keeps nullptr otherwise)
                        if (fused_nat && !fp4_nat && !fp8_nat) fused::p1a_input(had_gu ? nullptr : m.mixed_h, m.H_bytes);
                        bool p1a_layer = false;
                        fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        // launches over the experts in id order, each at most kMaxBatch experts (STRATA_PF_BATCH: below)
                        // of which at most a third of the ring streamed: the next batch's blobs arrive while one computes.
                        // An expert the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[sidx];
                        const size_t kend = seq_start[sidx + 1];
                        // STRATA_PF_BATCH=N (opt-in): experts per launch (the same rows, so the same bits; a launch is one
                        // persistent grid, so fewer launches leave fewer grid tails) - at most kMaxBatch, or up to
                        // kBatchRoom in a WideBatch on the native NT = 256 kernels (STRATA_PF_FUSED_NT=256 or _F16=1) or
                        // the warp-specialized kernel (STRATA_PF_FUSED_WS=1)
                        static const int pf_batch = [] {
                            const char* v = std::getenv("STRATA_PF_BATCH");
                            const int n = v ? std::atoi(v) : 0;
                            return n > 0 ? std::min(n, fused::kBatchRoom) : fused::kMaxBatch;
                        }();
                        const bool wide = fused_nat && !fp4_nat && !fp8_nat && pf_batch > fused::kMaxBatch && fused::native_wide();
                        const int per_launch = wide ? pf_batch : std::min(pf_batch, fused::kMaxBatch);
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch b;
                            std::optional<fused::WideBatch> wb;   // wide: the launch's pointers (b keeps e0 / e1)
                            if (wide) wb.emplace();
                            const uint8_t** blob = wb ? wb->blob : b.blob;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < per_launch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                wait_copied(k - 1, (k - 1) % (size_t) m.ring);
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (fp4_nat) {
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.role_type(1), f.gu_row, f.d_row, f.up_row, f.up_off, f.down_off};
                                fp4_tc::experts(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            } else if (fp8_nat) {
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.role_type(1), f.gu_row, f.d_row, f.up_row, f.up_off, f.down_off};
                                fp8_mxf_tc::experts(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            } else if (fused_nat) {
                                fused::want_dm_f16(pf_dm16() && rows_cpu == 0 && !peer_now && ((reinterpret_cast<uintptr_t>(m.shared) | reinterpret_cast<uintptr_t>(m.bo)) & 15) == 0);
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.role_type(1), f.gu_row, f.d_row,
                                                           f.up_row, f.up_off, f.down_off};
                                if (wb) {
                                    wb->e0 = b.e0;
                                    wb->e1 = b.e1;
                                    fused::experts_native(*wb, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                          m.H, m.Dm, m.cs);
                                } else {
                                    fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                          m.Dm, m.cs);
                                }
                                dm16_used = fused::dm_f16_used();
                                p1a_layer = p1a_layer || fused::p1a_used();
                            } else {
                                fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            for (size_t kk = k0; kk < k; ++kk) {
                                cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs);
                                m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                            }
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                        if (fused_nat && had_d) fused::set_down_rotation(false, nullptr);
                        if (fused_nat && fused::p1a_wanted()) {
                            fused::p1a_input(nullptr, 0);
                            p1a_report(lay.fmt, (size_t) l, p1a_layer);
                        }
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != cudaSuccess) {
                            err = "prefill: the routed ids' download failed";   // #1996
                            return false;
                        }
                        bool cpu_maybe = pool_hold.held && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                         lay.native && (!m.pp || pf_peer_cpu()) && !lay.fmt.empty();
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && cpu_share_env() < 0.0) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr)
                                for (cudaEvent_t& e : m.cpu_wall) cudaEventCreate(&e);
                            cpu_set = (int) (i & 1);
                            cudaEventRecord(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && cpu_arm) {
                            const size_t want = (size_t) T * N;
                            if (m.cpu_x_n < want) {
                                cpu_cold = true;
                                if (m.cpu_x) cudaFreeHost(m.cpu_x);
                                m.cpu_x = nullptr;
                                m.cpu_x_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_x = nullptr;
                                    cpu_share_off("the activation buffer");
                                } else {
                                    m.cpu_x_n = want;
                                }
                            }
                            if (cpu_maybe) {
                                if (m.cpu_x_stream != nullptr && m.cpu_x_ready != nullptr && m.cpu_x_done != nullptr) {
                                    cudaEventRecord(m.cpu_x_ready, m.cs);
                                    cudaStreamWaitEvent(m.cpu_x_stream, m.cpu_x_ready, 0);
                                    cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_x_stream);
                                    cudaEventRecord(m.cpu_x_done, m.cpu_x_stream);
                                    cpu_x_async = true;
                                } else {
                                    cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                                }
                            }
                        }
                        // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                        // work), not the host: the watchdog's report says so (only its text changes)
                        core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                          l, p0);
                        cudaStreamSynchronize(m.cs);
                        core::progress_at("reading the prompt (batched): layer", l, p0);
                        if (on_routes) on_routes(l, ids_h, T * K);   // 149-prefetch: the RAM policy's prompt seed
                        if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most MAXT tokens' rows)
                            const size_t cap = (size_t) std::min<int64_t>(T * K, (int64_t) strata::kernels::cpu::MAXT * m.g->n_expert) * N;
                            if (m.cpu_rows_n < cap) {
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_rows = nullptr;
                                    cpu_share_off("the rows buffer");
                                } else {
                                    m.cpu_rows_n = cap;
                                }
                            }
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (cudaEventElapsedTime(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == cudaSuccess) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                m.cpu_share_now = std::clamp(m.cpu_g_ms / (m.cpu_c_ms + m.cpu_g_ms), 0.05, 0.9);
                                stats_.cpu_share_balanced = m.cpu_share_now;
                                ++stats_.cpu_share_readings;
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (cudaEventElapsedTime(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == cudaSuccess) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: STRATA_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (static const bool dbg = std::getenv("STRATA_DBG_CPU_GATE") != nullptr; dbg)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        pt.fold();
                        if (pe.on) {   // the peer's marks so far are done: the primary waited for its last rows
                            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
                        }
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            if (!shared_expert()) return false;
                            pt.mark(kPfHostGroup, cs);
                        }
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        // STRATA_PREFILL_ROUTED_STREAM: this layer's routing to the issuer (it drops the unrouted entries
                        // it has not issued yet; the walk below gives every unrouted entry back without reading it)
                        if (rs_on) rs_gate.publish(l, m.cnt.data());
                        const bool pre_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                        const bool pre_peer_i8 = m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr &&
                                                 !fused_l && peer_layer_i8_ok(l);
                        const bool pre_peer = pre_mmq || pre_peer_i8;
                        // STRATA_PF_PEER_CPU: an expert the peer computes below (streamed to it, or held by it) is not
                        // the CPU's to take, nor one the primary would stream
                        auto peer_takes = [&](int32_t e) -> bool {
                            if (!m.pp || !pre_peer) return false;
                            const size_t i = (size_t) l * m.g->n_expert + e;
                            if (!m.pp->ps_flag.empty() && m.pp->ps_flag[i]) return true;
                            return m.pp->peer != nullptr && m.pp->peer->has(l, e);
                        };
                        if (cpu_maybe) {
                            std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
                            int64_t nstream = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0))
                                    continue;
                                if (peer_takes(e)) continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= cpu_share_nt() && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            std::sort(cand.begin(), cand.end());
                            const double share = cpu_share_env() >= 0.0 ? cpu_share_env() : cpu_arm ? m.cpu_share_now : 0.0;
                            const size_t take = std::min(cand.size(), (size_t) std::llround(share * (double) nstream));
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                const int32_t e = cand[i].second;
                                if (rows_cpu + cand[i].first > kShareRowsMax) break;   // (only a wide group, STRATA_PREFILL_CPU_SHARE_NT, gets near it)
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // multi-GPU: the rows of the experts the peer computes go last, as one block [peer_at, T*K)
                        std::vector<char> on_peer;
                        int64_t rows_local = T * K, rows_peer = 0;
                        if (m.pp && pre_peer) {
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && !m.pp->ps_flag.empty() && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) {   // peer-streamed
                                    on_peer[(size_t) e] = 2;
                                    rows_peer += c;
                                    continue;
                                }
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !m.pp->peer || !m.pp->peer->has(l, e))
                                    continue;
                                if (rows_peer + c > m.pp->cap_rows) { ++m.pp->over_cap; continue; }
                                on_peer[(size_t) e] = 1;
                                rows_peer += c;
                            }
                            rows_local = T * K - rows_peer;
                        }
                        // STRATA_PF_PEER_CPU: beside the peer the CPU's block goes before the peer's, which stays the tail
                        // (its combine takes every row from back_at on); alone, last as before
                        const bool tier_sort = detail::mmq_tier_sort_requested();
                        const bool cpu_mid = !on_peer.empty() && !on_cpu.empty();
                        std::vector<int32_t> order_peer_res;
                        if (tier_sort && pre_peer && !on_peer.empty()) {
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if (m.cnt[(size_t) e] > 0 && on_peer[(size_t) e] == 1) order_peer_res.push_back(e);
                            std::sort(order_peer_res.begin(), order_peer_res.end(), [&](int32_t a, int32_t b) {
                                if (m.cnt[(size_t) a] != m.cnt[(size_t) b]) return m.cnt[(size_t) a] < m.cnt[(size_t) b];
                                return a < b;
                            });
                        }
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                    m.off[(size_t) e] = r;
                                    r += m.cnt[(size_t) e];
                                }
                            for (int32_t e = 0; e < m.g->n_expert && cpu_mid; ++e)   // the CPU's block, before the peer's
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            // the peer's rows in order_peer's order (peer-held, then peer-streamed): its groups need them contiguous
                            if (!order_peer_res.empty()) {
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == 1 && m.cnt[(size_t) e] == 0) m.off[(size_t) e] = r;
                                for (int32_t e : order_peer_res) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == 2) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            } else {
                                for (int kind = 1; kind <= 2 && !on_peer.empty(); ++kind)
                                    for (int32_t e = 0; e < m.g->n_expert; ++e)
                                        if (on_peer[(size_t) e] == kind) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty() && !cpu_mid; ++e)   // the CPU's block, last
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                            rows_local -= rows_cpu;
                        }
                        cpu_at = cpu_mid ? rows_local : T * K - rows_cpu;              // the CPU's first row
                        const int64_t peer_at = cpu_mid ? rows_local + rows_cpu : rows_local;       // the peer's first row
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order, order_peer;
                        if (!order_peer_res.empty()) order_peer = order_peer_res;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_peer.empty() || on_peer[(size_t) e] != 2) &&
                                (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                if (!on_peer.empty() && on_peer[(size_t) e]) {
                                    if (order_peer_res.empty()) order_peer.push_back(e);
                                } else {
                                    order.push_back(e);
                                }
                            }
                        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)   // the peer-streamed ones last:
                            if (on_peer[(size_t) e] == 2) order_peer.push_back(e);        // their copies get the most time
                        // Aurora (STRATA_MMQ_RESIDENT_SORT_NE=1, opt-in) and GPUOS tiered sort (STRATA_MMQ_TIER_SORT=1,
                        // opt-in): MMQ groups take experts partitioned by readiness tier (VRAM resident -> pinned RAM ->
                        // unpinned/file stager) and sorted by row count within each tier, so each 16-expert group's
                        // max_rows (its padded tile rows) is close to its experts' own while ready tiers launch before
                        // host-staged ones; slot/src/off are rebuilt coherently before the upload, and the routed ids,
                        // weights and within-expert row order stay as they are.
                        // STRATA_MMQ_GROUP_SORT=1 (opt-in, exact): the same order for the full groups only, where each
                        // tile is one block's whole K (MmqPlan::group_sort); the partial group keeps its ID order and bits.
                        // STRATA_MMQ_RESIDENT_SORT_NE=1 / STRATA_MMQ_TIER_SORT=1 take precedence (sorting the partial group too).
                        const bool sort_all = detail::mmq_resident_sort_requested() || tier_sort;
                        const bool sort_full = !sort_all && use_mmq && mmq_plan().group_sort[(size_t) l] &&
                                               order.size() >= (size_t) MMQ_GROUP;
                        const int32_t* layer_res = m.host_res && m.cache ? m.host_res + (size_t) l * m.g->n_expert : nullptr;
                        if (detail::mmq_resident_sort_eligible(tier_sort || ((sort_all || sort_full) && on_peer.empty()), use_mmq, lay.native,
                                m.cache != nullptr, layer_res, m.g->n_expert, stream_all,
                                !stream_all || seq_start[sidx] == seq_start[sidx + 1], tier_sort)) {
                            std::vector<char> layer_pin;
                            if (tier_sort && !stream_all && m.src != nullptr) {
                                layer_pin.assign((size_t) m.g->n_expert, 0);
                                for (int32_t e : order)
                                    if (!layer_res || layer_res[(size_t) e] < 0)
                                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
                            }
                            detail::mmq_resident_sort_rows(ids_h, T * K, (int32_t) K, m.cnt, m.off, order, slot_h, src_h,
                                                           detail::mmq_resident_sort_span(order.size(), MMQ_GROUP, sort_full),
                                                           tier_sort ? layer_res : nullptr,
                                                           layer_pin.empty() ? nullptr : layer_pin.data());
                        }
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess ||   // #1996
                                m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routing tables' upload failed";
                                return false;
                            }
                        }
                        // Diagnostics: STRATA_DUMP_MOE_INPUT=path, STRATA_DUMP_MOE_LAYER=l - the first chunk's MoE input
                        // of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on real rows
                        static const char* dump_moe = std::getenv("STRATA_DUMP_MOE_INPUT");
                        static bool dumped_moe = false;
                        // STRATA_DUMP_MOE_LAYER=all (research): every layer of the process's first chunk, layer l into <path>.L<l> (the layers come in order; the second chunk and later
                        // requests are not dumped)
                        static const bool dump_all = [] { const char* e = std::getenv("STRATA_DUMP_MOE_LAYER"); return e != nullptr && std::strcmp(e, "all") == 0; }();
                        static int dump_next = 0;
                        const bool dump_this = dump_moe != nullptr && (dump_all ? l == dump_next
                                                                               : (!dumped_moe && l == std::atoi(std::getenv("STRATA_DUMP_MOE_LAYER") ? std::getenv("STRATA_DUMP_MOE_LAYER") : "0")));
                        if (dump_this) {
                            dumped_moe = true;
                            if (dump_all) ++dump_next;
                            std::vector<float> x((size_t) (T * N));
                            cudaMemcpyAsync(x.data(), m.mixed, x.size() * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            const std::string dump_path = dump_all ? std::string(dump_moe) + ".L" + std::to_string(l) : std::string(dump_moe);
                            if (std::FILE* f = std::fopen(dump_path.c_str(), "wb")) {
                                const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                std::fwrite(hdr, sizeof hdr, 1, f);
                                std::fwrite(x.data(), sizeof(float), x.size(), f);
                                std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f);
                                std::fclose(f);
                            }
                        }
                        n_order = order.size();
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            if (m.cpu_rows_n < want) {
                                cpu_cold = true;
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                const size_t cap_rows = (size_t) rows_cpu * 2;   // headroom: few reallocations
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap_rows * N * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' rows";
                                    return false;
                                }
                                m.cpu_rows_n = cap_rows * N;
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already - sized on its
                            // own, as the rows buffer is now taken once at its largest above (0.1.42)
                            if (m.cpu_ones_n < (size_t) rows_cpu) {
                                if (m.cpu_ones) cudaFreeHost(m.cpu_ones);
                                m.cpu_ones = nullptr;
                                m.cpu_ones_n = 0;
                                const size_t n1 = std::max<size_t>((size_t) rows_cpu * 2, m.cpu_rows_n / N);
                                if (cudaHostAlloc((void**) &m.cpu_ones, n1 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' row scales";
                                    return false;
                                }
                                std::fill(m.cpu_ones, m.cpu_ones + n1, 1.0f);
                                m.cpu_ones_n = n1;
                            }
                            const int64_t r0c = cpu_at;
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr) { cudaEventCreate(&m.cpu_ev[0]); cudaEventCreate(&m.cpu_ev[1]); }
                                cudaEventRecord(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, src_h, l, T, r0c, cpu_x_async, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                                std::vector<char> need((size_t) T, 0);
                                std::vector<int32_t> need_toks;
                                need_toks.reserve((size_t) T);
                                for (int32_t e = 0; e < m.g->n_expert; ++e)   // the tokens the CPU's experts read
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r) {
                                            const int32_t tok = src_h[(size_t) m.off[(size_t) e] + (size_t) r];
                                            if (!need[(size_t) tok]) { need[(size_t) tok] = 1; need_toks.push_back(tok); }
                                        }
                                if (cpu_x_async) {
                                    if (m.device >= 0) cudaSetDevice(m.device);
                                    cudaEventSynchronize(m.cpu_x_done);
                                }
                                const int n_need = (int) need_toks.size();
                                if (n_need >= 64 && cpu_pool_->workers() > 1) {
                                    constexpr int kTokChunk = 32;
                                    const int n_tasks = (n_need + kTokChunk - 1) / kTokChunk;
                                    struct QuantCtx {
                                        const int32_t* toks;
                                        int n_need;
                                        bool q2;
                                        const strata::kernels::cpu::NativeFmt* cf;
                                        const float* cpu_x;
                                        strata::kernels::cpu::ActQ* actq;
                                        uint8_t* nact;
                                    } qctx{need_toks.data(), n_need, q2, &cf, m.cpu_x,
                                           q2 ? m.cpu_actq.data() : nullptr,
                                           q2 ? nullptr : m.cpu_nact.data()};
                                    cpu_pool_->run_range(n_tasks, [](void* vp, int tidx) {
                                        const auto* c = static_cast<const QuantCtx*>(vp);
                                        const int i0 = tidx * kTokChunk;
                                        const int i1 = std::min(c->n_need, i0 + kTokChunk);
                                        for (int i = i0; i < i1; ++i) {
                                            const int64_t t = c->toks[i];
                                            if (c->q2)
                                                strata::kernels::cpu::act_quant_any(c->cpu_x + (size_t) t * N, (int) N, c->actq[(size_t) t]);
                                            else
                                                strata::kernels::cpu::native_quant_act(*c->cf, c->cpu_x + (size_t) t * N,
                                                                                       c->nact + (size_t) t * AB);
                                        }
                                    }, &qctx);
                                } else {
                                    for (int i = 0; i < n_need; ++i) {
                                        const int64_t t = need_toks[i];
                                        if (q2)
                                            strata::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                                        else
                                            strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N,
                                                                                   m.cpu_nact.data() + (size_t) t * AB);
                                    }
                                }
                                m.cpu_jobs.clear();
                                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                    if (!on_cpu[(size_t) e]) continue;
                                    // an expert of more than MAXT tokens (STRATA_PREFILL_CPU_SHARE_NT): jobs of MAXT tokens that share its blob; each token's row is the same bits whatever its job
                                    for (int r0j = 0; r0j < m.cnt[(size_t) e]; r0j += strata::kernels::cpu::MAXT) {
                                        strata::kernels::cpu::ExpertJobMulti j;
                                        j.blob = cpu_blob[(size_t) e];
                                        j.nt = std::min<int>(strata::kernels::cpu::MAXT, m.cnt[(size_t) e] - r0j);
                                        for (int r = 0; r < j.nt; ++r) {
                                            const int64_t p = (int64_t) m.off[(size_t) e] + r0j + r;
                                            if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                            else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * AB;
                                            j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                        }
                                        m.cpu_jobs.push_back(j);
                                    }
                                }
                                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        }
                        // pf_wmma: this layer's groups on the FP16 tensor-core tiles (single GPU or P2P peer with compact buffers, native pack, Q2_0 / IQ4_NL down);
                        // a v5 mixed gate/up layer keeps MMQ (the wmma tiles assume the homogeneous 1280 slot)
                        const bool wmma_l = use_mmq && pf_wmma() && !fused_l &&
                                            (on_peer.empty() || (m.pp && m.pp->p2p && m.pp->compact && !had_gu && !had_d)) &&
                                            lay.native && mmq_ut == mmq_gt &&
                                            (mmq_dt == 42 || mmq_dt == 20) && !lay.fmt[(size_t) l].tail_off &&
                                            strata::kernels::iq_row_bytes(mmq_gt, N) > 0;
                        if (use_mmq && mmq_plan().wmma_only[(size_t) l] && !wmma_l) {
                            err = "prefill: an IQ1_M layer in the MMQ grouping needs the WMMA tiles, which this chunk cannot take";
                            return false;
                        }
                        // a mixed gate/up layer's slot: the gate matrix then the up matrix, each its own size
                        // (the homogeneous sizes are unchanged: mmq_gh == mmq_gub / 2 and mmq_ubh == mmq_gh)
                        const size_t mmq_gub = use_mmq ? (mmq_ut != mmq_gt
                                                              ? mmq::matrix_bytes(mmq_gt, kFF, N) +
                                                                    mmq::matrix_bytes(mmq_ut, kFF, N)
                                                              : mmq::matrix_bytes(mmq_gt, kFF2, N))
                                                       : 0;
                        const size_t mmq_gh = use_mmq ? mmq::matrix_bytes(mmq_gt, kFF, N) : 0;
                        const size_t mmq_ubh = mmq_gub - mmq_gh;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, kFF) : 0;
                        bool ws_layer = false;   // STRATA_MMQ_WS: this layer's products weight-stationary (below)
                        ws::Layer wl;
                        pt.mark(kPfGather, cs);
                        // P4-SMALL: a staged chunk's (below stream_all_min()) MMQ groups of a native layer the fused kernels cover on this device
                        // run as the gathered-group entry (fused::group_bounds + experts_native on each expert where it is: its cache slot or its
                        // staging slot), in place of MMQ's per-row quantize, gather, gate/up, SwiGLU, quantize and down.  The activations go to int8
                        // ONCE PER TOKEN (quantize_act_native into Xq, where MMQ wrote a q8_1 copy for each of a token's K rows); the rows' tokens are
                        // src_dev, the groups' relative bounds MMQ's own, H into H, the down rows into Dm at the group's rows (the combine is MMQ's).
                        // The staging is the resident groups' (STAGE_GRP slots held until the group's launch).  Not (in a build with MMQ) with a layer the CPU share took experts of (share_own_rule.hpp), nor with a peer,
                        // STRATA_MMQ_DIRECT / _WS, the WMMA tiles, STRATA_PF_GROUP_SCRATCH, NVFP4 tails, Hadamard-folded or nibble layers.
                        const bool fz_staged = !stream_all && strata::prefill::staged_entry_layer(use_mmq, fused_only, staged_fo_on()) && lay.native && !fused_l && !wmma_l && !had_gu && !had_d && share_keeps_own_kernels(rows_cpu) &&
                                               on_peer.empty() && !m.pp && m.group_cap == 0 && (!lay.fmt[(size_t) l].tail_off || fused::native_supported(mmq_gt, mmq_dt)) && ws::mode() == 0 &&   // (an NVFP4 tail: only where the fused kernels take the pair - they apply s_gate / s_up / s_down inside, so the entry needs no row_sd)
                                               !(m.cache && mmq_plan().direct[(size_t) l]) && staged_group_gather() && staged_group_entry_on() &&
                                               MMQ_GROUP <= mmq::kGatherGroupMax && MMQ_GROUP <= fused::kMaxBatch &&
#if STRATA_EXPERT_NIBBLE_BUILT
                                               !nib_l.on &&
#endif
                                               fused::native_supported(mmq_gt, mmq_dt);
                        // OWN-I8 (STRATA_EXPERT_I8=1 on any card; unset: the default of the HIP cards gfx1030 / 1031 / 1032, i8_expert_rule.hpp; =0 off): the MMQ groups of a native layer on our own
                        // int8 dot-product kernels (native_expert_i8, src/kernels/cuda/i8_expert.cuh), where MMQ's gather, per-row quantize,
                        // gate/up, SwiGLU, quantize and down run.  The group's experts are read where they are (the cache slot or the ring slot:
                        // the gather's wait and slot release are kept, the copy is not made); the layer's tokens go to q8_1 ONCE per token (fr_xq,
                        // the few-row path's rows) in place of MMQ's per-row copy; SwiGLU and the q8_1 of H are inside the gate/up launch, down
                        // writes the rows of Dm the combine reads.  Not with a layer the fused kernels take (they are the faster path on the
                        // cards that have them), (in a build with MMQ) a layer the CPU share took experts of, a peer, STRATA_MMQ_DIRECT / _WS, the WMMA tiles, STRATA_PF_GROUP_SCRATCH, NVFP4
                        // tails, Hadamard-folded or nibble layers; and only for groups of 256 entries or more (native_expert_i8_prompt).
                        static const bool i8_group_env = [] {   // the group walk's own switch: the I8 launches ride on it
                            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        strata::kernels::NativeExpertLayout i8_L{};
                        bool i8_l = false;
                        bool i8_few = false;   // the few-rows route: the layer's groups run on native_expert_grouped, the activations as quantize_q8_1_rows makes them
                        // (a build without MMQ has no use_mmq layer: the layers the fused kernels do not take come here too, as long as the buffers below exist)
                        const bool i8_peer_ok = on_peer.empty()
                                                    ? (!m.pp || (m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr))
                                                    : (m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr);
                        if (i8_count_on() && T <= 64 && l == 0 && !g_i8_diag_said) {   // BRIEF-45 diagnostic: which gate keeps a small chunk off the int8/few-rows route
                            g_i8_diag_said = true;
                            std::fprintf(stderr, "strata i8-count: T=%lld gates: lay.native=%d order_allows=%d wmma_l=%d had_gu=%d had_d=%d share_keeps=%d peer_ok=%d(pp=%d compact=%d fr_xq=%d rec=%d) group_cap=%lld fused_bufs=%d stream_all=%d tail_off=%d ws=%d cache_direct=%d group_env=%d order=%zu peer=%zu floor_gated=%d GU=%d Dm=%d src=%d ids=%d gu=%d d=%d same=%d fr=%d\n",
                                (long long) T, (int) lay.native, (int) strata::kernels::i8_order_allows(fused_l, fz_staged), (int) wmma_l, (int) had_gu, (int) had_d, (int) share_keeps_own_kernels(rows_cpu), (int) i8_peer_ok,
                                (int) (m.pp != nullptr), (int) (m.pp && m.pp->compact), (int) (m.pp && m.pp->fr_xq != nullptr), (int) (m.pp && m.pp->i8_rec != nullptr), (long long) m.group_cap,
                                (int) (m.fused_bufs != 0), (int) stream_all, (int) lay.fmt[(size_t) l].tail_off, (int) ws::mode(), (int) (m.cache && mmq_plan().direct[(size_t) l]), (int) i8_group_env, order.size(), order_peer.size(),
                                (int) strata::kernels::native_expert_i8_floor_gated(), (int) (m.GU != nullptr), (int) (m.Dm != nullptr), (int) (m.src_dev != nullptr), (int) (m.ids_identity != nullptr), (int) lay.fmt[(size_t) l].gu_type, (int) lay.fmt[(size_t) l].d_type,
                                (int) [&]{ const auto& f = lay.fmt[(size_t) l]; const auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff); return L.up_off == f.up_off && L.down_off == f.down_off && L.bytes == f.bytes; }(),
                                strata::kernels::native_expert_i8_few_rows_limit());
                        }
                        if (lay.native && strata::kernels::i8_order_allows(fused_l, fz_staged) && !wmma_l && !had_gu && !had_d && share_keeps_own_kernels(rows_cpu) && i8_peer_ok &&
                            m.group_cap == 0 && (!m.fused_bufs || !stream_all) && !lay.fmt[(size_t) l].tail_off && ws::mode() == 0 &&
                            !(m.cache && mmq_plan().direct[(size_t) l]) && i8_group_env && (!order.empty() || !order_peer.empty()) &&
                            (!strata::kernels::native_expert_i8_floor_gated() || strata::kernels::i8_chunk_default_allows(-1, true, true, (int64_t) T, stream_all_min())) &&   // the P100 class rule: from the stream floor up the unset default is the FP16 path (i8_expert_rule.hpp)
                            m.GU != nullptr && m.Dm != nullptr && m.src_dev != nullptr && m.ids_identity != nullptr &&
#if STRATA_EXPERT_NIBBLE_BUILT
                            !nib_l.on &&
#endif
                            true) {
                            const auto& f = lay.fmt[(size_t) l];
                            i8_L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                            const int64_t i8_experts = (int64_t) order.size() + (int64_t) order_peer.size();
                            const int64_t i8_rows = rows_local + rows_peer;
                            const int64_t i8_groups = (i8_experts + MMQ_GROUP - 1) / MMQ_GROUP;
                            const bool i8_same = i8_L.up_off == f.up_off && i8_L.down_off == f.down_off && i8_L.bytes == f.bytes && f.n_embd == N && f.n_ff == kFF;
                            // The few-rows route (i8_expert_rule.hpp): with it, the size floor of the int8 kernel (256 entries a group) gives way to the crossing; a layer
                            // under it (average rows per expert, over the experts that have rows) runs on the grouped kernels in the same groups, from it up on the int8
                            // kernel.  A pair the grouped kernels do not have, or a group whose scratch would not fit the layer's GU rows, keeps the floor.
                            const int i8_fr = i8_same ? strata::kernels::native_expert_i8_few_rows_limit() : 0;
                            i8_l = i8_same && strata::kernels::native_expert_i8_prompt(i8_L, i8_fr > 0 ? strata::kernels::kI8MinGroupEntries : i8_rows / i8_groups);
                            // BRIEF-45: the few-rows route runs on native_expert_grouped, whose type coverage is wider than
                            // the int8 tile kernel's (e.g. IQ3_S = 21 down). Under the crossing, grouped support opens the gate.
                            const bool rad_trellis = i8_same && f.gu_type == 200 && f.d_type == 200;
                            if (rad_trellis) { i8_l = true; i8_few = true; }
                            if (!i8_l && i8_same && i8_fr > 0 &&
                                strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff) &&
                                strata::kernels::i8_fewrows_takes(i8_fr, i8_rows, i8_experts))
                                i8_l = true;
                            if (!rad_trellis && i8_l && i8_fr > 0 && strata::kernels::i8_fewrows_takes(i8_fr, i8_rows, i8_experts)) {
                                int64_t max_rows = 0;   // the most rows one group of the walk launches with
                                for (size_t j = 0; j < order.size(); j += (size_t) MMQ_GROUP) {
                                    const size_t je = std::min(order.size(), j + (size_t) MMQ_GROUP) - 1;
                                    max_rows = std::max<int64_t>(max_rows, (int64_t) m.off[(size_t) order[je]] + m.cnt[(size_t) order[je]] - m.off[(size_t) order[j]]);
                                }
                                int64_t peer_max_rows = 0;
                                for (size_t j = 0; j < order_peer.size(); j += (size_t) MMQ_GROUP) {
                                    const size_t je = std::min(order_peer.size(), j + (size_t) MMQ_GROUP) - 1;
                                    peer_max_rows = std::max<int64_t>(peer_max_rows, (int64_t) m.off[(size_t) order_peer[je]] + m.cnt[(size_t) order_peer[je]] - m.off[(size_t) order_peer[j]]);
                                }
                                const bool peer_fit = order_peer.empty() ||
                                                      (m.pp && strata::kernels::native_expert_scratch_bytes(peer_max_rows, kFF) <= (size_t) m.pp->G * (size_t) kFF2 * sizeof(float));
                                if (strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff) &&
                                    (order.empty() || strata::kernels::native_expert_scratch_bytes(max_rows, kFF) <= (size_t) rows_local * (size_t) kFF2 * sizeof(float)) &&
                                    peer_fit)
                                    i8_few = true;
                                else
                                    i8_l = strata::kernels::native_expert_i8_prompt(i8_L, i8_rows / i8_groups);
                            }
                            if (i8_count_on() && i8_groups > 0) {
                                I8Count& c = i8_count();
                                c.min_avg = std::min<int64_t>(c.min_avg, i8_rows / i8_groups);
                                if (i8_l) c.groups_i8 += i8_groups;
                            }
                        }
                        if (i8_count_on()) {   // every layer that reaches here: its routed entries and where they ran
                            I8Count& c = i8_count();
                            ++c.layers;
                            c.ent += rows_local;
                            if (i8_l) { ++c.layers_i8; c.ent_i8 += rows_local; }
                            if (i8_few) { ++c.layers_few; c.ent_few += rows_local; }   // (the few-rows route's layers are counted in the int8 ones too)
                        }
                        // the routed experts' input: `mixed`, or (APR) its rotated copy, which the peer / the layer
                        // split's helper also take (one rotation for both cards; `mixed` itself feeds the shared expert)
                        const float* xsrc = m.mixed;
                        constexpr int kTypeNvfp4Staged = (int) strata::quant::Type::NVFP4;
                        const bool fz_fp4 = fz_staged && mmq_gt == kTypeNvfp4Staged && mmq_dt == kTypeNvfp4Staged && fp4_tc::wanted();
                        if (fz_staged) {
                            fz_staged_l = true;
                            if (!use_mmq) {   // a fused-only layer (the class default, or STRATA_PF_STAGED_FO=1): said once
#if !defined(STRATA_PF_OWN_ONLY)   // a build without MMQ says it in its start-up line (own_only_line.hpp)
                                static bool said_fo = false;
                                if (!said_fo) {
                                    said_fo = true;
                                    std::fprintf(stderr, "strata prefill: a layer with no MMQ tile reads prompt pieces below %lld tokens on the fused kernels' staged group "
                                                         "entry, routed experts only. STRATA_PF_STAGED_FO=0 keeps the old rule.\n", (long long) stream_all_min());
                                }
#endif
                            }
                            if (fz_fp4) fp4_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                            else fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        }
                        if (i8_l) {   // the layer's T tokens as q8_1 rows, once (the grouped kernels' activations)
                            if (static bool said = false; !said) {
                                said = true;
                                if (strata::kernels::native_expert_i8_by_default()) {
#if !defined(STRATA_PF_OWN_ONLY)   // a build without MMQ says what runs in its start-up line (own_only_line.hpp), per chunk size: this one would be wrong above the P100's stream floor
                                    std::fprintf(stderr, "strata: prompt experts on our own int8 kernels (the default of this build or graphics card; STRATA_EXPERT_I8=0 goes back to the old kernels)\n");
#endif
                                } else
                                    std::fprintf(stderr, "strata: prompt experts on our own int8 dot-product kernels (STRATA_EXPERT_I8=1)\n");
                            }
                            if (m.fr_xq == nullptr || m.fr_xq_rows < T) {
                                if (m.fr_xq) cudaFree(m.fr_xq);
                                m.fr_xq = nullptr;
                                m.fr_xq_rows = 0;
                                if (cudaMalloc(&m.fr_xq, (size_t) T * (size_t) (N / 32) * 36) != cudaSuccess) {
                                    m.fr_xq = nullptr;
                                    err = "prefill: int8 experts: no memory for the activations";
                                    return false;
                                }
                                m.fr_xq_rows = T;
                            }
                            if (m.i8_rec == nullptr && cudaMalloc((void**) &m.i8_rec, strata::prefill::i8grp::kRecBytes) != cudaSuccess) {
                                m.i8_rec = nullptr;
                                err = "prefill: int8 experts: no memory for the group record";
                                return false;
                            }
                            if (i8_few)   // the few-rows route: the grouped kernels read q8_1 with FP16 scales (the same 36 bytes a block)
                                strata::kernels::quantize_q8_1_rows(m.mixed, T, N, m.fr_xq, m.cs);
                            else
                                strata::kernels::native_expert_i8_quantize(m.mixed, T, N, m.fr_xq, m.cs);   // the kernels' own image (FP32 scales), 36 bytes per block as q8_1
                        }
                        if (use_mmq || fz_staged) {   // (fz_staged without use_mmq: a fused-only layer with the entry on (staged_fo_on(), staged_fo_rule.hpp); the block builds the group bounds)
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed` (APR:
                            // from its rotated copy `Xr`): each token quantized once and written to its K rows
                            // (slot_dev, the inverse of src_dev).
                            // NVFP4 w4a4 activations carry a per-row scale (Xscale): that mode keeps the gather.
                            if (wmma_l) {   // FP16 rows (pf_wmma); APR: Hadamard-folded gate/up take H, rotated in fp16 storage as the FP16 path does
                                gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                                if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                            } else {
                                if (had_gu) {
                                    strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                                    xsrc = m.Xr;
                                }
                                if (fz_staged) {
                                    // (P4-SMALL: Xq already holds the per-token int8 rows, above)
                                } else if (i8_l) {
                                    // (OWN-I8: the tokens' q8_1 rows are in fr_xq, above; MMQ's per-row copy is not made)
                                } else if (mmq::fp4_activations(mmq_gt))
                                    mmq::quantize(xsrc, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs, m.Xscale);
                                else
                                    mmq::quantize_scatter(xsrc, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs);
                            }
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            // STRATA_PF_GROUP_SCRATCH: a group whose rows pass the scratch's cap runs as sub-ranges of
                            // its experts, each with its own relative bounds (appended); every expert fits alone
                            m.sub_first.assign(ng, -1);
                            m.sub.clear();
                            if (m.group_cap > 0) {
                                for (size_t g = 0; g < ng; ++g) {
                                    const size_t j0 = g * MMQ_GROUP, j1 = std::min(n, j0 + MMQ_GROUP);
                                    if (m.bounds_host[j1] - m.bounds_host[j0] <= m.group_cap) continue;
                                    m.sub_first[g] = (int32_t) m.sub.size();
                                    for (size_t a = j0; a < j1;) {
                                        size_t b = a + 1;
                                        while (b < j1 && m.bounds_host[b + 1] - m.bounds_host[a] <= m.group_cap) ++b;
                                        const int32_t rel = (int32_t) m.bounds_host.size();
                                        for (size_t i = a; i <= b; ++i) m.bounds_host.push_back(m.bounds_host[i] - m.bounds_host[a]);
                                        m.sub.push_back({(int32_t) a, (int32_t) b, rel});
                                        a = b;
                                    }
                                }
                                if (m.bounds_host.size() > bounds_ints(m.g->n_expert)) {
                                    err = "prefill: STRATA_PF_GROUP_SCRATCH's bounds table overflowed";
                                    return false;
                                }
                            }
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != cudaSuccess) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                            // STRATA_MMQ_WS=1 (moe_ws.hpp, GP100): a layer whose routed experts are ALL resident, on this
                            // GPU alone (no peer, CPU or streamed share), runs gate/up and down as one weight-stationary
                            // launch each, with ONE swiglu_quant over all its rows in between, instead of a gate/up,
                            // swiglu and down MMQ launch per 16-expert group - the same GU, H and Dm bits.  The experts
                            // are read where they lie in the expert cache (offsets from its base).  Only where both
                            // products beat the per-group MMQ at this layer's rows per expert, H can be q8_1 in one pass
                            // (no Hadamard, NVFP4 or FP4 rows; not STRATA_DBG_NAN, which reads H in floats), and not the
                            // fused layout (its Hq holds stream_all_min() - 1 tokens' rows).
                            static const bool ws_dbg = std::getenv("STRATA_DBG_NAN") != nullptr;
                            const double ws_u = n > 0 ? (double) rows_local / (double) n : 0.0;
                            if (ws::mode() != 0 && m.xoff_dev != nullptr && m.ws_chunks != nullptr && n > 0 && !ws_dbg &&
                                lay.native && m.cache != nullptr && m.host_res != nullptr && !wmma_l &&
                                !mmq_plan().direct[(size_t) l] && lay.fmt[(size_t) l].up_off == mmq_gub / 2 &&
                                order_peer.empty() && rows_cpu == 0 && rows_local == T * K && !m.fused_bufs && m.group_cap == 0 &&
                                (!stream_all || seq_start[sidx] == seq_start[sidx + 1]) && !had_gu && !had_d &&
                                !lay.fmt[(size_t) l].tail_off && !mmq::fp4_activations(mmq_gt) &&
                                !mmq::fp4_activations(mmq_dt) && mmq::swiglu_quant_ok(mmq_dt) &&
                                ws::supported(mmq_gt, mmq_dt) && ws::faster(mmq_gt, ws_u) && ws::faster(mmq_dt, ws_u)) {
                                const uint8_t* ip_base = m.cache->device_slot(0);
                                m.xoff_host.assign(n, -1);
                                bool all = true;   // every expert resident
                                uint64_t at = 0;   // their offsets' low bits
                                for (size_t j = 0; j < n && all; ++j) {
                                    const int32_t s = m.host_res[(size_t) l * m.g->n_expert + order[j]];
                                    if (s < 0) { all = false; break; }
                                    m.xoff_host[j] = (int64_t) (m.cache->device_slot(s) - ip_base);
                                    at |= (uint64_t) m.xoff_host[j];
                                }
                                ws_layer = all && ((uint64_t) (uintptr_t) ip_base | at | lay.fmt[(size_t) l].down_off) % ws::kAlign == 0;
                                if (ws_layer) {
                                    if (static bool said_ws = false; !said_ws) {
                                        said_ws = true;
                                        std::fprintf(stderr, "strata prefill: a resident layer's experts weight-stationary, one "
                                                             "launch per product (STRATA_MMQ_WS=1)\n");
                                    }
                                    // the offsets after the bounds in the mapped table, the chunks after them (16-byte
                                    // aligned); or the host copies through pinned slots
                                    const size_t xo = 3 * m.grp_tk + bounds_ints(m.g->n_expert);
                                    ws::Chunk* ch = nullptr;
                                    if (grp_mapped) {
                                        int32_t* xh = m.grp_host + xo;
                                        std::memcpy(xh, m.xoff_host.data(), n * sizeof(int64_t));
                                        copy_i32((int32_t*) m.xoff_dev, m.grp_dev + xo, (int64_t) (2 * n), m.cs);
                                        ch = (ws::Chunk*) (m.grp_host + (xo + 2 * m.g->n_expert + 3) / 4 * 4);
                                    } else {
                                        m.ws_chunks_host.resize(ws::max_chunks(T * K, m.g->n_expert));
                                        ch = m.ws_chunks_host.data();
                                    }
                                    wl.nchunks = (int64_t) ws::chunks(order.data(), n, m.cnt.data(), m.bounds_host.data(), ch);
                                    if (grp_mapped) {
                                        copy_i32((int32_t*) m.ws_chunks, m.grp_dev + ((int32_t*) ch - m.grp_host), 4 * wl.nchunks, m.cs);
                                    } else if (m.up_ring.h2d(m.xoff_dev, m.xoff_host.data(), n * sizeof(int64_t), m.cs) != cudaSuccess ||
                                               m.up_ring.h2d(m.ws_chunks, ch, (size_t) wl.nchunks * sizeof(ws::Chunk), m.cs) != cudaSuccess) {
                                        err = "prefill: the weight-stationary tables' upload failed";
                                        return false;
                                    }
                                    wl.gu_type = mmq_gt; wl.d_type = mmq_dt; wl.w = ip_base; wl.xoff = m.xoff_dev;
                                    wl.down_off = (int64_t) lay.fmt[(size_t) l].down_off; wl.chunks = m.ws_chunks;
                                    wl.rows = T * K; wl.n = (int) n; wl.xq = m.Xq; wl.gu = m.GU; wl.hq = m.Hq; wl.dm = m.Dm;
                                }
                            }
                        } else if (i8_l) {
                            // (the int8 kernels read the tokens' q8_1 rows through src_dev: no per-row copy at all)
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's private gathered copy
                            // (rotated in fp16 storage, fp32 arithmetic: see the down projection's note below)
                            if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                        }
                        // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
                        const bool peer_i8 = i8_l && !wmma_l && m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr;
                        peer_now = (use_mmq || peer_i8) && !order_peer.empty();
                        if (peer_now) {
                            PeerPrefill& P = *m.pp;
                            // the host route's copies beside the compute stream: the primary's own experts start at once
                            // (mixed_h and w are rewritten only after this layer's combine, which waits for the peer)
                            cudaStream_t xs = m.cs;
                            if (P.x_stream != nullptr) {
                                cudaEventRecord(P.ev_x, m.cs);
                                cudaStreamWaitEvent(P.x_stream, P.ev_x, 0);
                                xs = P.x_stream;
                            }
                            if (!P.p2p && P.f16) cudaMemcpyAsync(P.host_x16, m.mixed_h, (size_t) T * N * 2, cudaMemcpyDeviceToHost, xs);
                            else if (!P.p2p) cudaMemcpyAsync(P.host_x, m.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost, xs);
                            if (P.sums) {   // the routing weights, and each peer row's routed pair (t * K + k)
                                cudaMemcpyAsync(P.host_w, m.w, (size_t) T * K * 4, cudaMemcpyDeviceToHost, xs);
                                for (int64_t i = 0; i < T * K; ++i)
                                    if (const int32_t r = slot_h[(size_t) i]; r >= peer_at) P.host_pair[r - peer_at] = (int32_t) i;
                            }
                            cudaEventRecord(P.ev_in, xs);
                            int prevd = 0;
                            cudaGetDevice(&prevd);
                            cudaSetDevice(P.dev);
                            const cudaStream_t ps = P.s;
                            cudaStreamWaitEvent(ps, P.ev_in, 0);
                            if (P.out_pending) { cudaStreamWaitEvent(ps, P.ev_done, 0); P.out_pending = false; }
                            pe.mark(kPeMoeIn, ps);
                            if (peer_i8) {
                                if (P.p2p) {
                                    cudaMemcpyPeerAsync(P.fr_xq, P.dev, m.fr_xq, prevd, (size_t) T * (size_t) (N / 32) * 36, ps);
                                } else {
                                    if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                                    else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                                    if (i8_few) strata::kernels::quantize_q8_1_rows(P.mixed, T, N, P.fr_xq, ps);
                                    else strata::kernels::native_expert_i8_quantize(P.mixed, T, N, P.fr_xq, ps);
                                }
                            } else if (P.p2p) cudaMemcpyPeerAsync(P.mixed, P.dev, wmma_l ? (const void*) m.mixed_h : (const void*) m.mixed, prevd, (size_t) T * N * (wmma_l ? 2 : 4), ps);
                            else if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                            else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                            P.back_at = peer_at;
                            P.back_rows = rows_peer;
                            if (P.p2p) {
                                // multi-GPU: the mapped table when on; src_host (a pageable vector) goes up from a pinned slot (#1996)
                                if ((grp_mapped ? cudaMemcpyAsync(P.src, src_h + peer_at, (size_t) rows_peer * 4,
                                                                  cudaMemcpyHostToDevice, ps)
                                                : P.up_ring.h2d(P.src, src_h + peer_at, (size_t) rows_peer * 4, ps)) !=
                                    cudaSuccess) {
                                    cudaSetDevice(prevd);
                                    err = "prefill: the peer's routing table upload failed";
                                    return false;
                                }
                            } else {
                                std::memcpy(P.host_src, src_h + peer_at, (size_t) rows_peer * 4);
                                copy_i32(P.src, P.host_src, rows_peer, ps);
                            }
                            const size_t n = order_peer.size();
                            if (P.sums) {
                                copy_f32_wide(P.wk, P.host_w, T * K, ps);
                                copy_i32(P.pair, P.host_pair, rows_peer, ps);
                                cudaMemsetAsync(P.sum, 0, (size_t) T * N * 4, ps);
                            }
                            if (P.compact) {
                                // groups of up to MMQ_GROUP experts and at most G rows, each computed from its own rows
                                P.groups.clear();
                                {
                                    size_t g0 = 0;
                                    int64_t gr = 0;
                                    for (size_t j = 0; j < n; ++j) {
                                        const int64_t c = m.cnt[(size_t) order_peer[j]];
                                        if (j > g0 && (j - g0 == (size_t) MMQ_GROUP || gr + c > P.G)) { P.groups.push_back({g0, j}); g0 = j; gr = 0; }
                                        gr += c;
                                    }
                                    if (n > g0) P.groups.push_back({g0, n});
                                }
                                const size_t ng = P.groups.size();
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) peer_at;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(P.groups[g2].second, P.groups[g2].first + i)] -
                                            P.bounds_host[P.groups[g2].first];
                                if (!peer_i8) {
                                    if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                        if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                            cudaSetDevice(prevd);
                                            err = "prefill: the peer's group bounds upload failed";
                                            return false;
                                        }
                                    } else {
                                        std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                        copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                    }
                                }
                                if (P.sums && P.gather) {   // each group's tokens, their row lists in the experts' order
                                    P.adds_at.resize(ng);
                                    P.ntok.resize(ng);
                                    size_t at = 0;
                                    for (size_t g2 = 0; g2 < ng; ++g2) {
                                        const int32_t r0 = P.bounds_host[P.groups[g2].first], r1 = P.bounds_host[P.groups[g2].second];
                                        P.touched.clear();
                                        for (int32_t r = r0; r < r1; ++r) {
                                            const int32_t t = P.host_pair[r] / (int32_t) K;
                                            if (P.tcur[(size_t) t]++ == 0) P.touched.push_back(t);
                                        }
                                        const size_t nt = P.touched.size();
                                        int32_t* a = P.host_adds + at;   // [tokens nt | starts nt + 1 | rows]
                                        a[nt] = 0;
                                        for (size_t i = 0; i < nt; ++i) {
                                            const int32_t t = P.touched[i];
                                            a[i] = t;
                                            a[nt + 1 + i] = a[nt + i] + P.tcur[(size_t) t];
                                            P.tcur[(size_t) t] = a[nt + i];   // the fill cursor
                                        }
                                        int32_t* list = a + 2 * nt + 1;
                                        for (int32_t r = r0; r < r1; ++r)
                                            list[P.tcur[(size_t) (P.host_pair[r] / (int32_t) K)]++] = r;
                                        for (int32_t t : P.touched) P.tcur[(size_t) t] = 0;
                                        P.adds_at[g2] = at;
                                        P.ntok[g2] = (int32_t) nt;
                                        at += 2 * nt + 1 + (size_t) (r1 - r0);
                                    }
                                    if (at > P.adds_cap) {
                                        err = "prefill: the peer's group tables overflow";
                                        cudaSetDevice(prevd);
                                        return false;
                                    }
                                    copy_i32(P.adds, P.host_adds, (int64_t) at, ps);
                                }
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t g2 = 0; g2 < ng; ++g2) {
                                    const size_t j0 = P.groups[g2].first, j1 = P.groups[g2].second;
                                    const int ngx = (int) (j1 - j0);
                                    int64_t maxr = 0;
                                    mmq::GatherGroup pgg{};
                                    const uint8_t* pblob[MMQ_GROUP] = {};
                                    int pgg_slots[mmq::kGatherGroupMax] = {};
                                    int pgg_nslots = 0;
                                    const bool pgg_now = !peer_i8 && tier_sort && lay.native && ngx <= mmq::kGatherGroupMax;
                                    for (size_t j = j0; j < j1; ++j) {
                                        const int32_t e = order_peer[j];
                                        maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                        const uint8_t* bd = nullptr;
                                        int psl = -1;
                                        if (on_peer[(size_t) e] == 2) {   // from the peer's ring
                                            p_release_to(sidx, e, ps);
                                            if (P.pk >= P.pseq_start[sidx + 1] || P.pseq[P.pk].e != e) {
                                                err = "prefill: a peer-streamed expert is not next in the peer's ring";
                                                cudaSetDevice(prevd);
                                                return false;
                                            }
                                            psl = (int) (P.pk % (size_t) P.RP);
                                            cudaStreamWaitEvent(ps, P.pcopied[(size_t) psl], 0);
                                            bd = P.pstage[(size_t) psl];
                                            ++P.pk;
                                            ++P.ps_experts;
                                        } else {
                                            bd = P.peer->slot_ptr(l, e);
                                        }
                                        const size_t q = j - j0;
                                        if (peer_i8) {
                                            pblob[q] = bd;
                                            if (psl >= 0) pgg_slots[pgg_nslots++] = psl;
                                        } else if (pgg_now) {
                                            pgg.blob[q] = bd;
                                            pgg.n = (int) q + 1;
                                            if (psl >= 0) pgg_slots[pgg_nslots++] = psl;
                                        } else if (lay.native && mmq_ut != mmq_gt) {
                                            mmq::gather_native_roles(bd, mmq_gh, bd + f.up_off, mmq_ubh,
                                                                     bd + f.down_off, mmq_db,
                                                                     P.grp_gu + q * mmq_gh, P.grp_gu + (size_t) MMQ_GROUP * mmq_gh + q * mmq_ubh, P.grp_d + q * mmq_db, ps);
                                        } else if (lay.native) {
                                            mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                               P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        } else {
                                            mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        }
                                        if (psl >= 0 && !pgg_now && !peer_i8) {   // the slot is free once gathered
                                            cudaEventRecord(P.pused[(size_t) psl], ps);
                                            p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                    }
                                    if (pgg_now && pgg.n > 0) {
                                        if (!mmq::gather_native_group(pgg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, P.grp_gu,
                                                                      mmq_gub, P.grp_d, mmq_db, ps, f.tail_off, nullptr, MMQ_TAIL)) {
                                            for (int i = 0; i < pgg.n; ++i) {
                                                const uint8_t* b = pgg.blob[i];
                                                mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                                   P.grp_gu + (size_t) i * mmq_gub, P.grp_d + (size_t) i * mmq_db,
                                                                   ps, nullptr, nullptr, i + 1 == pgg.n ? MMQ_TAIL : 0);
                                            }
                                        }
                                        for (int i = 0; i < pgg_nslots; ++i)
                                            cudaEventRecord(P.pused[(size_t) pgg_slots[i]], ps);
                                        if (pgg_nslots > 0) p_issue_until(P.pk + (size_t) P.RP);
                                    }
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j1] - r0;
                                    if (nr <= 0) {
                                        if (peer_i8) {
                                            for (int i = 0; i < pgg_nslots; ++i)
                                                cudaEventRecord(P.pused[(size_t) pgg_slots[i]], ps);
                                            if (pgg_nslots > 0) p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                        continue;
                                    }
                                    const int32_t* rel = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    if (!pgg_now && !peer_i8) {
                                        if (mmq_ut != mmq_gt) {   // v5's mixed gate/up: the gate area and the up area each end in a tail
                                            cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gh, 0, MMQ_TAIL, ps);
                                            cudaMemsetAsync(P.grp_gu + (size_t) MMQ_GROUP * mmq_gh + (size_t) ngx * mmq_ubh, 0, MMQ_TAIL, ps);
                                        } else {
                                            cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                        }
                                        cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    }
                                    const int b = (int) (g2 & 1);
                                    if (P.dm_live[b]) cudaStreamWaitEvent(ps, P.ev_dm[b], 0);   // its last rows have left
                                    if (peer_i8) {
                                        uint8_t rec_h[strata::prefill::i8grp::kRecBytes] = {};
                                        for (int i = 0; i < ngx; ++i) {
                                            const unsigned long long ptr = (unsigned long long) (uintptr_t) pblob[i];
                                            std::memcpy(rec_h + 8 * (size_t) i, &ptr, 8);
                                            const int32_t s_off = (int32_t) (P.bounds_host[j0 + (size_t) i] - r0);
                                            std::memcpy(rec_h + strata::prefill::i8grp::kRecStart + 4 * (size_t) i, &s_off, 4);
                                        }
                                        const int32_t s_end = (int32_t) nr;
                                        std::memcpy(rec_h + strata::prefill::i8grp::kRecStart + 4 * (size_t) ngx, &s_end, 4);
                                        std::memcpy(rec_h + strata::prefill::i8grp::kRecN, &ngx, 4);
                                        if (!strata::kernels::native_expert_i8_put_record(P.i8_rec, rec_h, strata::prefill::i8grp::kRecBytes, ps)) {
                                            err = "prefill: the peer int8 expert record upload failed";
                                            cudaSetDevice(prevd);
                                            return false;
                                        }
                                        if (i8_few) {
                                            strata::kernels::native_expert_grouped(
                                                i8_L, (const unsigned long long*) P.i8_rec,
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecStart),
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecN),
                                                P.ident, P.src + r0, ngx, nr, P.fr_xq, (void*) P.GU_g, P.Dm_b[b], ps);
                                        } else {
                                            strata::kernels::native_expert_i8(
                                                i8_L, (const unsigned long long*) P.i8_rec,
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecStart),
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecN),
                                                P.ident, P.src + r0, ngx, nr, P.fr_xq, (void*) P.GU_g, P.Dm_b[b], ps);
                                        }
                                        for (int i = 0; i < pgg_nslots; ++i)
                                            cudaEventRecord(P.pused[(size_t) pgg_slots[i]], ps);
                                        if (pgg_nslots > 0) p_issue_until(P.pk + (size_t) P.RP);
                                    } else if (wmma_l) {
                                        gather_rows16((const uint16_t*) P.mixed, P.src + r0, (uint16_t*) P.Xq_g, nr, N, ps);
                                        const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                            mmq_gt, P.grp_gu, mmq_gub, kFF2, (int) N, (const uint16_t*) P.Xq_g, (int) N, rel,
                                            ngx, (int) maxr, P.GU_g, kFF2, ps);
                                        swiglu_split_f16(P.GU_g, (uint16_t*) P.H_g, nr, kFF, !lay.native, ps);
                                        const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                            mmq_dt, P.grp_d, mmq_db, (int) N, kFF, (const uint16_t*) P.H_g, kFF, rel, ngx,
                                            (int) maxr, P.Dm_b[b], (int) N, ps);
                                        if (!ok1 || !ok2) {
                                            err = "prefill: the peer WMMA expert tiles could not launch";
                                            cudaSetDevice(prevd);
                                            return false;
                                        }
                                    } else {
                                        mmq::quantize(P.mixed, P.src + r0, P.Xq_g, mmq_gt, N, N, nr, ps);
                                        if (mmq_ut != mmq_gt) {   // v5's mixed gate/up: one per-role product each (the fork)
                                            mmq::Product gu;
                                            gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF; gu.w_cols = N; gu.expert_bytes = mmq_gh;
                                            gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                            gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = kFF2;
                                            P.run_ctx->run(gu, ps);
                                            mmq::Product uu;
                                            uu.w = P.grp_gu + (size_t) MMQ_GROUP * mmq_gh; uu.type = mmq_ut; uu.w_rows = kFF; uu.w_cols = N;
                                            uu.expert_bytes = mmq_ubh;
                                            uu.n = ngx; uu.xq = P.Xq_g; uu.bounds = rel; uu.ids = P.ident;
                                            uu.total_rows = nr; uu.max_rows = maxr; uu.dst = P.GU_g + kFF; uu.ld_dst = kFF2;
                                            P.run_ctx->run(uu, ps);
                                        } else {
                                        mmq::Product gu;
                                        gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                        gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = kFF2;
                                        P.run_ctx->run(gu, ps);
                                        }
                                        mmq::swiglu(P.GU_g, P.H_g, nr, kFF, !lay.native, ps);   // both branches, as in the primary's copy
                                        if (had_d)   // APR: folded down weights take H (s * h), on this card as on the primary
                                            strata::kernels::hadamard_rows(P.H_g, P.H_g, nr, kFF, had_block, P.had_sh[(size_t) l], ps);
                                        mmq::quantize(P.H_g, nullptr, P.Hq_g, mmq_dt, kFF, kFF, nr, ps);
                                        mmq::Product dn;
                                        dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                        dn.n = ngx; dn.xq = P.Hq_g; dn.bounds = rel;
                                        dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm_b[b];
                                        dn.ld_dst = N;
                                        P.run_ctx->run(dn, ps);
                                    }
                                    if (P.sums && P.gather) {   // into the per-token sums, one launch for the group
                                        const int32_t* a = P.adds + P.adds_at[g2];
                                        const int64_t nt = P.ntok[g2];
                                        peer_gather_add(P.sum, P.Dm_b[b], r0, P.wk, P.pair, a, a + nt, a + 2 * nt + 1, nt, ps);
                                        continue;
                                    }
                                    if (P.sums) {   // into the per-token sums on this stream: Dm_b[b] is free after it
                                        for (size_t j = j0; j < j1; ++j)
                                            peer_scatter_add(P.sum, P.Dm_b[b] + (size_t) (P.bounds_host[j] - r0) * N, P.wk,
                                                             P.pair + P.bounds_host[j], P.bounds_host[j + 1] - P.bounds_host[j], ps);
                                        continue;
                                    }
                                    cudaEventRecord(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps);
                                    cudaStreamWaitEvent(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0);
                                    if (P.p2p)
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (peer_at + r0) * N, prevd, P.Dm_b[b], P.dev,
                                                            (size_t) nr * N * 4, P.s_out);
                                    else   // the primary reads them when it combines (below)
                                        cudaMemcpyAsync(P.host_rows + (size_t) r0 * N, P.Dm_b[b], (size_t) nr * N * 4,
                                                        cudaMemcpyDeviceToHost, P.s_out);
                                    cudaEventRecord(P.ev_dm[b], P.s_out);
                                    P.dm_live[b] = true;
                                }
                            } else {
                                const size_t ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) peer_at;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(n, g2 * MMQ_GROUP + i)] - P.bounds_host[g2 * MMQ_GROUP];
                                if (!peer_i8) {
                                    if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                        if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                            cudaSetDevice(prevd);
                                            err = "prefill: the peer's group bounds upload failed";
                                            return false;
                                        }
                                    } else {
                                        std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                        copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                    }
                                }
                                mmq::quantize(P.mixed, P.src, P.Xq, mmq_gt, N, N, rows_peer, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order_peer[j];
                                    const uint8_t* bd = P.peer->slot_ptr(l, e);
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native && mmq_ut != mmq_gt)
                                        mmq::gather_native_roles(bd, mmq_gh, bd + f.up_off, mmq_ubh, bd + f.down_off,
                                                                 mmq_db, P.grp_gu + q * mmq_gh, P.grp_gu + (size_t) MMQ_GROUP * mmq_gh + q * mmq_ubh, P.grp_d + q * mmq_db, ps);
                                    else if (lay.native)
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    else
                                        mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    if (q + 1 < MMQ_GROUP && j + 1 < n) continue;
                                    const size_t j0 = j - q, g2 = j0 / MMQ_GROUP;
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order_peer[i]]);
                                    if (mmq_ut != mmq_gt) {
                                        cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gh, 0, MMQ_TAIL, ps);
                                        cudaMemsetAsync(P.grp_gu + (size_t) MMQ_GROUP * mmq_gh + (size_t) ngx * mmq_ubh, 0, MMQ_TAIL, ps);
                                    } else {
                                        cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    }
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    if (mmq_ut != mmq_gt) {   // v5's mixed gate/up: one per-role product each
                                        mmq::Product gu;
                                        gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = 640; gu.w_cols = N; gu.expert_bytes = mmq_gh;
                                        gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                        gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = 1280;
                                        P.run_ctx->run(gu, ps);
                                        mmq::Product uu;
                                        uu.w = P.grp_gu + (size_t) MMQ_GROUP * mmq_gh; uu.type = mmq_ut; uu.w_rows = 640; uu.w_cols = N;
                                        uu.expert_bytes = mmq_ubh;
                                        uu.n = ngx; uu.xq = P.Xq; uu.bounds = P.bounds + j0; uu.ids = P.ident;
                                        uu.total_rows = rows_peer; uu.max_rows = maxr; uu.dst = P.GU + 640; uu.ld_dst = 1280;
                                        P.run_ctx->run(uu, ps);
                                    } else {
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                    gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = kFF2;
                                    P.run_ctx->run(gu, ps);
                                    }
                                    mmq::swiglu(P.GU + r0 * kFF2, P.H + r0 * kFF, nr, kFF, !lay.native, ps);   // both branches, as in the primary's copy above
                                    if (had_d)   // APR: as above
                                        strata::kernels::hadamard_rows(P.H + r0 * kFF, P.H + r0 * kFF, nr, kFF, had_block,
                                                                       P.had_sh[(size_t) l], ps);
                                    mmq::quantize(P.H + r0 * kFF, nullptr, P.Hq, mmq_dt, kFF, kFF, nr, ps);
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq; dn.bounds = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.out_pipe && nr > 0) {   // this group's rows go back while the next group computes
                                        cudaEventRecord(P.ev_grp[g2], ps);
                                        cudaStreamWaitEvent(P.s_out, P.ev_grp[g2], 0);
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (peer_at + r0) * N, prevd, P.Dm + (size_t) r0 * N,
                                                            P.dev, (size_t) nr * N * 4, P.s_out);
                                    }
                                }
                            }
                            pe.mark(kPeMoeOut, ps);
                            if (P.sums) {   // the sums go back: T x N
                                if (P.f16) {
                                    sums_to_f16(P.sum, P.sum16, T * N, ps);
                                    cudaMemcpyAsync(P.host_sum16, P.sum16, (size_t) T * N * 2, cudaMemcpyDeviceToHost, ps);
                                } else {
                                    cudaMemcpyAsync(P.host_sum, P.sum, (size_t) T * N * 4, cudaMemcpyDeviceToHost, ps);
                                }
                                cudaEventRecord(P.ev_done, ps);
                                P.out_pending = true;
                            } else if (P.out_pipe) {
                                cudaEventRecord(P.ev_done, P.s_out);
                                P.out_pending = true;
                            } else {
                                cudaMemcpyPeerAsync(m.Dm + (size_t) peer_at * N, prevd, P.Dm, P.dev, (size_t) rows_peer * N * 4, ps);
                                cudaEventRecord(P.ev_done, ps);
                            }
                            pe.mark(kPeIdle, ps);
                            cudaSetDevice(prevd);
                            ++P.layers;
                            P.experts += (int64_t) n;
                            P.rows += rows_peer;
                        }
                        if (ps_on) {   // multi-GPU: this layer's peer-ring entries the routing did not pick give their slots back
                            int pd = 0;
                            cudaGetDevice(&pd);
                            cudaSetDevice(m.pp->dev);
                            p_release_to(sidx, (int32_t) m.g->n_expert, m.pp->s);
                            cudaSetDevice(pd);
                        }
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        static const bool group_env = [] {
                            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        const bool group_gather = group_env && stream_all && lay.native && ((use_mmq && MMQ_GROUP <= mmq::kGatherGroupMax) || i8_l);
                        // The staged walk (a short prompt) groups too, resident and staged experts alike: its ring is
                        // then STAGE_GRP slots, two groups, and it stages no further ahead than the open group allows,
                        // so a group's staged slots stay unread-over until its flush (one wait on the last copy, one
                        // event releasing them all, as in the streamed walk).
                        const bool group_resident = group_env && !stream_all && lay.native && (((use_mmq || fz_staged) && MMQ_GROUP <= mmq::kGatherGroupMax) || i8_l);
                        const bool gg_now = group_gather || group_resident;
                        const int stage_n = group_resident ? STAGE_GRP : STAGE;
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->transient(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                                    continue;
                                }
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (!b) { err = "prefill: expert source has no blob"; return false; }
                                js.push_back({b, (size_t) lay.blob_bytes(l)});
                            }
                            if (m.warmer) {
                                std::vector<int64_t> cur;
                                for (size_t j = 0; j < order.size(); ++j)
                                    if (job_of[j] >= 0) cur.push_back(order[j]);
                                m.warm_prev[(size_t) l] = cur;
                                m.warmer->submit(l, std::move(cur));
                                if (l + 1 < m.g->n_layers) {
                                    std::vector<int64_t> nxt;
                                    for (int64_t e : m.warm_prev[(size_t) (l + 1)]) {
                                        if (m.host_res && m.cache && m.host_res[(size_t) (l + 1) * m.g->n_expert + e] >= 0)
                                            continue;
                                        if (m.src->pinned(l + 1, (int32_t) e)) continue;
                                        nxt.push_back(e);
                                    }
                                    m.warmer->submit(l + 1, std::move(nxt));
                                }
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % stage_n;
                            const auto th = Clock::now();
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            cudaEventRecord(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        size_t gg_ents[MMQ_GROUP];   // the streamed walk: their entries (wait_copied)
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        size_t cur_entry = 0;   // the streamed walk: the entry compute() is given
                        strata::prefill::i8grp::Group g8;   // OWN-I8: the open group of the int8 kernels (i8_group.hpp), for a layer with i8_l
                        // P4-SMALL (fz_staged): the open group's expert pointers and the layer's native geometry
                        // The layer's tables are built once (fused::group_bounds over every routed expert's rows, below); the experts then
                        // launch in batches: the open batch (fz_b, local experts [fz_j0, ..)) closes at kMaxBatch experts, at MMQ_GROUP experts
                        // from the staging ring (their slots stay held until the launch; the ring has STAGE_GRP), or at the layer's last expert.
                        // Resident experts take no slot, so a layer whose experts all sit in the cache launches ceil(n / kMaxBatch) pairs.
                        fused::Batch fz_b;
                        size_t fz_j0 = 0;
                        fused::NativeGeom fz_geom{};
                        if (fz_staged) {
                            const auto& f = lay.fmt[(size_t) l];
                            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.role_type(1), f.gu_row, f.d_row, f.up_row, f.up_off, f.down_off};
                        }
                        // STRATA_MMQ_DIRECT=1: a resident expert with guard room in its slot is not gathered - the
                        // group's pointer tables give MMQ each expert's own address (group position q), the others are
                        // gathered at compact positions c = 0..ns-1 of the group buffers, as before (same bytes)
                        const bool direct = use_mmq && lay.native && m.cache && mmq_plan().direct[(size_t) l] && !wmma_l;
                        mmq::WeightTab tgu, tuu, td;   // v5 mixed gate/up: tuu is the up half's own tab
                        mmq::GuardTab gd;
                        int ns = 0;
                        // `zero`: the MMQ tail zeroed after the gathered experts (the group's last flush); a direct
                        // group's tail is zeroed by prep_group
                        auto flush = [&](size_t zero) {
                            if (i8_l ? !g8.open() : gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                pt.mark(kPfDequant, cs);
                            }
                            if (i8_l) {
                                // OWN-I8 (i8_group.hpp): the open group's experts [g8.first, g8.n) run here as one launch pair on native_expert_i8, each read
                                // where it is (a flush in the middle of a group, for a skipped ring entry, runs the experts it holds so far as a group of
                                // their own).  Their rows are contiguous: bounds relative to the first row go up with the blob pointers; the rows' tokens are
                                // src_dev from there, the rows' places in Dm are the identity from there; H as q8_1 lives in the group's own rows of GU
                                // (the rows of an MMQ gate/up output, unused here: 5,120 bytes a row against the 720 + a few bytes of H that this needs)
                                int64_t i8_nr = 0;
                                int i8_ne = 0;
                                pt.mark(kPfGemmGU, cs);
                                if (!strata::prefill::i8grp::run(i8_L, g8, order.data(), m.off.data(), m.cnt.data(),
                                                                 // TUNE-0216: the record is written by a one-block kernel that takes it as its argument (native_expert_i8_put_record),
                                                                 // not copied up: a host-to-device copy on the compute stream queued behind the streamed experts' copies in the
                                                                 // copy engine, so every group's launch waited for the experts in flight and copies and products ran one after the
                                                                 // other (Tesla V100, experts streamed: 2,048 / 8,192-token prompts 1.6 / 1.4 times 0.1.58's time, STRATA_PREFILL_TIMING
                                                                 // "gemm gate/up" 2,753 ms at 2,047 tokens against MMQ's 1,201 ms; MMQ uploads nothing per group).  Same bytes.
                                                                 [&](const void* h, size_t bytes) { return strata::kernels::native_expert_i8_put_record(m.i8_rec, h, bytes, m.cs); },
                                                                 m.i8_rec, m.ids_identity, m.src_dev, m.fr_xq, m.GU, kFF2, m.Dm, N, m.cs, &i8_nr, &i8_ne,
                                                                 i8_few, (size_t) rows_local * (size_t) kFF2 * sizeof(float))) {
                                    std::fprintf(stderr, "prefill: int8 experts: the group's record could not be made (%lld rows, %d experts)\n", (long long) i8_nr, i8_ne);
                                    std::exit(1);   // (flush cannot return an error: as the gather's own failure path, the engine stops)
                                }
                                if (gg_nslots > 0) {   // the group's staged blobs are read: one event releases their slots
                                    const int rel = gg_slots[gg_nslots - 1];
                                    cudaEventRecord(m.used[rel], m.cs);
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                }
                                gg_nslots = 0;
                                g8.launched();
                                return;
                            }
#if STRATA_EXPERT_NIBBLE_BUILT
                            if (nib_l.on) {   // the GGUF blocks rebuilt from the 4-bit slots: the bytes the copy gives
                                if (const int rc = core::nibble::gather_gguf(nib_l, gg.blob, gg.first, gg.n, m.grp_gu, mmq_gub,
                                                                             m.grp_d, mmq_db, zero, m.cs); rc != 0)
                                    core::nibble::fatal(l, "the prompt path's group gather", cudaGetErrorString((cudaError_t) rc));
                            } else
#endif
                            // NVFP4: each expert's scales go next to its group slot in the same launch
                            if (mmq_ut != mmq_gt) {   // v5's mixed gate/up: the group kernel copies equal halves
                                for (int i = gg.first; i < gg.n; ++i) {
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native_roles(b, mmq_gh, b + f.up_off, mmq_ubh, b + f.down_off, mmq_db,
                                                             m.grp_gu + i * mmq_gh,
                                                             m.grp_gu + (size_t) MMQ_GROUP * mmq_gh + i * mmq_ubh,
                                                             m.grp_d + i * mmq_db, m.cs,
                                                             f.tail_off ? b + f.tail_off : nullptr,
                                                             f.tail_off ? m.grp_tail + i * 4 : nullptr,
                                                             i + 1 == gg.n ? zero : 0);
                                }
                            } else if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs, f.tail_off,
                                                          f.tail_off ? m.grp_tail : nullptr, zero)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                                                       f.tail_off ? b + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + i * 4 : nullptr, i + 1 == gg.n ? zero : 0);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                cudaEventRecord(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read; `cslot`: the expert-cache slot the blob is in (-1:
                        // a ring slot or the peer's), which STRATA_MMQ_DIRECT reads in place
                        // Few-row experts (fewrows.hpp): research switch STRATA_PF_FEWROWS, off unless set
                        static const bool fr_env = fewrows_switch(std::getenv("STRATA_PF_FEWROWS"), gp100_fp16_default(std::getenv("STRATA_PREFILL_MMQ")));
                        bool fr_q_done = false;   // the layer's rows quantized to q8_1 (once per layer)
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot, int32_t cslot) -> bool {
                            const int32_t e = order[j];
#if STRATA_EXPERT_NIBBLE_BUILT
                            if (nib_l.on && (!use_mmq || direct || wmma_l || cslot < 0 || !lay.native ||
                                             mmq_gub != (size_t) core::nibble::kRows * nib_l.raw_gu_row ||
                                             mmq_db != nib_l.down_bytes))
                                core::nibble::fatal(l, "the prompt path",
                                                    !use_mmq ? "no MMQ for the layer (the FP16 path dequantizes GGUF blocks)"
                                                    : direct ? "STRATA_MMQ_DIRECT reads the slots in place"
                                                    : wmma_l ? "the WMMA tiles read GGUF blocks"
                                                    : cslot < 0 ? "an expert not in this GPU's slots (streamed or the peer's)"
                                                                : "the MMQ group buffers are not the blob's [gate | up] and down");
#endif
                            pt.mark(kPfDequant, cs);
                            if (fz_staged) {   // P4-SMALL: the batch's experts where they are; its two products and SwiGLU at its last expert
                                fz_b.blob[j - fz_j0] = blob_dev;
                                if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                if (j + 1 - fz_j0 < (size_t) fused::kMaxBatch && gg_nslots < MMQ_GROUP && j + 1 < order.size()) return true;
                                if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                    pt.mark(kPfWaitCopy, cs);
                                    wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                }
                                fz_b.e0 = (int) fz_j0;
                                fz_b.e1 = (int) (j + 1);
                                pt.mark(kPfGemmGU, cs);
                                fused::want_dm_f16(false);
                                // Expose FP16 layer inputs (m.mixed_h) to native_h11p_kernel (STRATA_PF_F16=2) on staged partial-cache discrete gfx11
                                fused::p1a_input(had_gu ? nullptr : m.mixed_h, m.H_bytes);
                                // the layer's tables (group_bounds, before the walk) and rows: the batch's experts are local indices of them
                                if (fz_fp4) fp4_tc::experts(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                else fused::experts_native(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                fused::p1a_input(nullptr, 0);
                                if (gg_nslots > 0) {   // the batch's staged blobs are read: one event releases their slots
                                    const int rel = gg_slots[gg_nslots - 1];
                                    cudaEventRecord(m.used[rel], m.cs);
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                }
                                gg_nslots = 0;
                                fz_j0 = j + 1;
                                return true;
                            }
                            if (i8_l) {   // OWN-I8: the expert joins the int8 kernels' open group; the group's products run in the flush
                                g8.add(j, blob_dev);
                                if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                if (!strata::prefill::i8grp::Group::last(j, order.size())) return true;
                                flush(0);
                                g8.reset();
                                return true;
                            }
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                // the group's last expert also zeroes the MMQ tail after its slot (see MMQ_TAIL)
                                const bool last_of_group = q + 1 == MMQ_GROUP || j + 1 == order.size();
                                if (direct) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    uint8_t* gp = cslot >= 0 && ((uintptr_t) blob_dev | (uintptr_t) f.down_off) % 16 == 0
                                                      ? m.cache->slot_tail(cslot, f.bytes, mmq_plan().d_over[(size_t) l])
                                                      : nullptr;
                                    const bool mixed_gu = mmq_ut != mmq_gt;
                                    if (gp) {   // read in its slot: the guard after the blob is zeroed at the group end
                                        tgu.p[q] = blob_dev;
                                        if (mixed_gu) tuu.p[q] = blob_dev + f.up_off;   // v5: the up half's own matrix
                                        td.p[q] = blob_dev + f.down_off;
                                        gd.p[gd.n++] = gp;
                                        ++stats_.experts_direct;
                                    } else {
                                        const int c = ns++;
                                        tgu.p[q] = m.grp_gu + (size_t) c * mmq_gh;
                                        if (mixed_gu) tuu.p[q] = m.grp_gu + (size_t) MMQ_GROUP * mmq_gh + (size_t) c * mmq_ubh;
                                        td.p[q] = m.grp_d + (size_t) c * mmq_db;
                                        if (gg_now) {
                                            gg.blob[c] = blob_dev;
                                            gg.n = c + 1;
                                            if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }

                                        } else if (mixed_gu) {
                                            mmq::gather_native_roles(blob_dev, mmq_gh, blob_dev + f.up_off, mmq_ubh,
                                                                     blob_dev + f.down_off, mmq_db,
                                                                     m.grp_gu + (size_t) c * mmq_gh,
                                                                     m.grp_gu + (size_t) MMQ_GROUP * mmq_gh + (size_t) c * mmq_ubh,
                                                                     m.grp_d + (size_t) c * mmq_db, m.cs);                                        } else {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, m.grp_gu + (size_t) c * mmq_gub,
                                                               m.grp_d + (size_t) c * mmq_db, m.cs);
                                        }
                                    }
                                    if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    if (gg_now) {   // also when the last entry was direct (a no-op without gathers)
                                        flush(0);
                                        gg = mmq::GatherGroup{};
                                    }
                                } else {
                                if (gg_now) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                    if (!last_of_group) return true;
                                    flush(MMQ_TAIL);
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
#if STRATA_EXPERT_NIBBLE_BUILT
                                    if (nib_l.on) {   // as the group gather (flush), one expert at its group position q
                                        const uint8_t* one[mmq::kGatherGroupMax] = {};
                                        one[q] = blob_dev;
                                        if (const int rc = core::nibble::gather_gguf(nib_l, one, (int) q, (int) q + 1, m.grp_gu,
                                                                                     mmq_gub, m.grp_d, mmq_db,
                                                                                     last_of_group ? MMQ_TAIL : 0, m.cs); rc != 0)
                                            core::nibble::fatal(l, "the prompt path's gather", cudaGetErrorString((cudaError_t) rc));
                                    } else
#endif
                                    // NVFP4: this expert's scales go next to its group slot in the same launch
                                    if (mmq_ut != mmq_gt)   // v5's mixed gate/up: the halves' own sizes
                                        mmq::gather_native_roles(blob_dev, mmq_gh, blob_dev + f.up_off, mmq_ubh,
                                                                 blob_dev + f.down_off, mmq_db, m.grp_gu + q * mmq_gh,
                                                                 m.grp_gu + (size_t) MMQ_GROUP * mmq_gh + q * mmq_ubh,
                                                                 m.grp_d + q * mmq_db, m.cs,
                                                                 f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                                 f.tail_off ? m.grp_tail + q * 4 : nullptr,
                                                                 last_of_group ? MMQ_TAIL : 0);
                                    else
                                        mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                           mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                                                           f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                           f.tail_off ? m.grp_tail + q * 4 : nullptr, last_of_group ? MMQ_TAIL : 0);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                    if (last_of_group) {
                                        if (mmq_ut != mmq_gt) {
                                        cudaMemsetAsync(m.grp_gu + (size_t) (q + 1) * mmq_gh, 0, MMQ_TAIL, m.cs);
                                        cudaMemsetAsync(m.grp_gu + (size_t) MMQ_GROUP * mmq_gh + (size_t) (q + 1) * mmq_ubh, 0, MMQ_TAIL, m.cs);
                                    } else {
                                        cudaMemsetAsync(m.grp_gu + (size_t) (q + 1) * mmq_gub, 0, MMQ_TAIL, m.cs);
                                    }
                                        cudaMemsetAsync(m.grp_d + (size_t) (q + 1) * mmq_db, 0, MMQ_TAIL, m.cs);
                                    }
                                }
                                if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                }
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                if (m.group_cap > 0) {
                                    // STRATA_PF_GROUP_SCRATCH: GU / H / Hq hold this range's rows only (the same
                                    // products: gate/up writes its absolute rows at GU - ra; SwiGLU, the q8_1 copy and
                                    // down read them from 0)
                                    const MoeRange whole{(int32_t) j0, (int32_t) (j + 1), (int32_t) (n + 1 + g * (MMQ_GROUP + 1))};
                                    const int32_t s0 = m.sub_first[g];
                                    const size_t ns = s0 < 0 ? 1 : (size_t) [&] { size_t c = 0; while (s0 + c < m.sub.size() && (size_t) m.sub[s0 + c].a < j + 1) ++c; return c; }();
                                    for (size_t si = 0; si < ns; ++si) {
                                        const MoeRange rg = s0 < 0 ? whole : MoeRange{m.sub[s0 + si].a, m.sub[s0 + si].b, m.sub[s0 + si].rel};
                                        const int64_t ra = m.bounds_host[rg.a], nra = m.bounds_host[rg.b] - ra;
                                        if (nra <= 0) continue;
                                        if (nra > m.group_cap) {
                                            err = "prefill: STRATA_PF_GROUP_SCRATCH: a range of " + std::to_string(nra) +
                                                  " rows passes the scratch's " + std::to_string(m.group_cap);
                                            return false;
                                        }
                                        const int nx = rg.b - rg.a;
                                        const size_t eo = (size_t) (rg.a - (int32_t) j0);   // the range's first slot in the group
                                        int64_t maxr = 0;
                                        for (int32_t i = rg.a; i < rg.b; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[(size_t) i]]);
                                        pt.mark(kPfGemmGU, cs);
                                        mmq::Product gu;
                                        gu.w = m.grp_gu + eo * mmq_gub; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = nx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + rg.a; gu.ids = m.ids_identity;
                                        gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU - ra * kFF2; gu.ld_dst = kFF2;
                                        gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                        m.mmq_ctx->run(gu, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::swiglu_scaled(m.GU, m.H, nra, kFF, m.bounds_dev + rg.a, nx, m.grp_tail + eo * 4, ra, m.cs);
                                        else
                                            mmq::swiglu(m.GU, m.H, nra, kFF, !lay.native, m.cs);
                                        if (had_d)   // per row, as the whole group's path
                                            strata::kernels::hadamard_rows(m.H, m.H, nra, kFF, had_block, had_sh, m.cs);
                                        pt.mark(kPfGemmD, cs);
                                        mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, kFF, kFF, nra, m.cs, m.Hscale);
                                        mmq::Product dn;
                                        dn.w = m.grp_d + eo * mmq_db; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                        dn.n = nx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + rg.rel;
                                        dn.ids = m.ids_identity; dn.total_rows = nra; dn.max_rows = maxr; dn.dst = m.Dm + ra * N;
                                        dn.ld_dst = N;
                                        dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                        m.mmq_ctx->run(dn, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::down_row_scales(m.row_sd + ra, dn.bounds, nx, m.grp_tail + eo * 4, nra, m.cs);
                                    }
                                    return true;
                                }
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                if (wmma_l) {   // pf_wmma: gate/up, SwiGLU to FP16, down - the group in 2 tile launches
                                    const int32_t* dnb = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                    const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_gt, m.grp_gu, mmq_gub, kFF2, (int) N, m.Xs, (int) N, m.bounds_dev + j0, ngx,
                                        (int) maxr, m.GU, kFF2, m.cs);
                                    swiglu_split_f16(m.GU + r0 * kFF2, m.Hh + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                    if (had_d)   // APR: folded down weights take H (s * h), rotated in fp16 storage as the FP16 path does
                                        strata::kernels::hadamard_rows_f16(m.Hh + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_dt, m.grp_d, mmq_db, (int) N, kFF, m.Hh + r0 * kFF, kFF, dnb, ngx, (int) maxr,
                                        m.Dm + r0 * N, (int) N, m.cs);
                                    if (!ok1 || !ok2) { err = "prefill: the WMMA expert tiles could not launch"; return false; }
                                    return true;
                                }
                                if (direct) {
                                    // one launch: the direct experts' guards (their down over-read) and the zeroed tail
                                    // after the last gathered expert (see MMQ_TAIL)
                                    mmq::prep_group(gd, mmq_plan().d_over[(size_t) l],
                                                    ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                    ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                }
                                if (mmq_ut != mmq_gt) {   // v5's mixed gate/up: one per-role product each
                                    mmq::Product gu;
                                    gu.w = m.grp_gu; gu.type = mmq_gt; /* DEBUG both products up type */ gu.w_rows = 640; gu.w_cols = N; gu.expert_bytes = mmq_gh;
                                    gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                    gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = 1280;
                                    gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                    m.mmq_ctx->run(gu, m.cs);
                                    mmq::Product uu;
                                    uu.w = m.grp_gu + (size_t) MMQ_GROUP * mmq_gh; uu.type = mmq_ut; uu.w_rows = 640; uu.w_cols = N;
                                    uu.expert_bytes = mmq_ubh;
                                    uu.n = ngx; uu.xq = m.Xq; uu.bounds = m.bounds_dev + j0; uu.ids = m.ids_identity;
                                    uu.total_rows = T * K; uu.max_rows = maxr; uu.dst = m.GU + 640; uu.ld_dst = 1280;
                                    uu.y_scale = mmq::fp4_activations(mmq_ut) ? m.Xscale : nullptr;
                                    if (direct) uu.tab = &tuu;   // v5: the up half runs the pointer-table path too
                                    m.mmq_ctx->run(uu, m.cs);
                                } else {
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
                                gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                if (direct) gu.tab = &tgu;
                                m.mmq_ctx->run(gu, m.cs);
                                }
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // gate/up scales applied as read
                                    mmq::swiglu_scaled(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, m.bounds_dev + j0, ngx,
                                                       m.grp_tail, r0, m.cs);
                                else
                                    mmq::swiglu(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                if (had_d)
                                    strata::kernels::hadamard_rows(m.H + r0 * kFF, m.H + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                pt.mark(kPfGemmD, cs);
                                mmq::quantize(m.H + r0 * kFF, nullptr, m.Hq, mmq_dt, kFF, kFF, nr, m.cs, m.Hscale);
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                                dn.ld_dst = N;
                                dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                if (direct) dn.tab = &td;
                                m.mmq_ctx->run(dn, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // s_down: applied by the combine
                                    mmq::down_row_scales(m.row_sd + r0, dn.bounds, ngx, m.grp_tail, nr, m.cs);
                                if (direct) {
                                    tgu = mmq::WeightTab{};
                                    td = mmq::WeightTab{};
                                    gd = mmq::GuardTab{};
                                    ns = 0;
                                }
                                return true;
                            }
                            // few rows: the quantized grouped kernels on the GGUF blob, no dequantize (fewrows.hpp)
                            if (fr_env) {
                                const int64_t fo0 = m.off[(size_t) e], fne = m.cnt[(size_t) e];
                                if (fewrows_takes(fr_env, !use_mmq, lay.native, had_gu || had_d, fne)) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    if (m.fr_rec == nullptr || m.fr_xq_rows < T) {
                                        if (m.fr_xq) cudaFree(m.fr_xq);
                                        m.fr_xq = nullptr;
                                        const size_t xb = (size_t) T * (size_t) (N / 32) * 36;
                                        if (cudaMalloc(&m.fr_xq, xb) != cudaSuccess ||
                                            (m.fr_rec == nullptr && cudaMalloc((void**) &m.fr_rec, (size_t) m.g->n_expert * kFewRowsRecBytes) != cudaSuccess) ||
                                            (m.fr_scr == nullptr && cudaMalloc(&m.fr_scr, strata::kernels::native_expert_scratch_bytes(kFewRows, f.n_ff)) != cudaSuccess)) {
                                            err = "prefill: few-row experts: no memory";
                                            return false;
                                        }
                                        m.fr_xq_rows = T;
                                        fr_q_done = false;
                                    }
                                    if (!fr_q_done) {   // the layer's T rows as q8_1, once
                                        strata::kernels::quantize_q8_1_rows(m.mixed, T, N, m.fr_xq, m.cs);
                                        fr_q_done = true;
                                    }
                                    uint8_t* rec = m.fr_rec + j * kFewRowsRecBytes;
                                    fewrows_record(rec, blob_dev, (int) fne, (int) fo0, m.cs);
                                    const strata::kernels::NativeExpertLayout FL =
                                        strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                                    pt.mark(kPfGemmGU, cs);
                                    strata::kernels::native_expert_grouped(FL, (const unsigned long long*) rec, (const int32_t*) (rec + 8),
                                                                           (const int32_t*) (rec + 16), (const int32_t*) (rec + 24),
                                                                           m.src_dev + fo0, 1, fne, m.fr_xq, m.fr_scr, m.Dm, m.cs, 1);
                                    if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                    return true;
                                }
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                if (lay.fmt[(size_t) l].gu_mixed()) {
                                    // iq_dequant_gu_f16 takes one type for both halves: an unserved mix refuses here
                                    err = "prefill: layer " + std::to_string(l) + "'s mixed gate/up types " +
                                          std::to_string(lay.fmt[(size_t) l].gu_type) + "/" +
                                          std::to_string(lay.fmt[(size_t) l].up_type) + " have no tile on this GPU and "
                                          "the FP16 path takes one type for both - not served";
                                    return false;
                                }
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                constexpr int kNvfp4 = (int) strata::quant::Type::NVFP4;
                                strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs,
                                                                   (f.gu_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) : nullptr);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                                (f.d_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * kFF2, ne, kFF2, N);
                            swiglu_interleaved(m.GU + o0 * kFF2, m.Hh + o0 * kFF, ne, m.cs);
                            // APR, deliberately in place on the fp16 H: hadamard_rows_f16 reads fp16, runs the
                            // butterflies in fp32 and rounds once on the store, so against an fp32 rotation the only
                            // extra error is the one fp16 rounding of the SwiGLU output before it (~2^-11 relative per
                            // value; the GEMM reads fp16 either way).  An fp32 rotation would need a T*K*640 float
                            // buffer (~200 MiB at an 8k chunk) or a fused SwiGLU + rotation kernel, for the fallback
                            // of types and builds without MMQ (the MMQ path rotates fp32 H).  native_expert_parity
                            // bounds the fp16 rotation against the float one at relative L1 error < 2e-3.  The
                            // gate/up input (Xs above) is handled the same way.
                            if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + o0 * kFF, ne, kFF, had_block, had_sh, m.cs);
                            pt.mark(kPfGemmD, cs);
                            m.gemm.f16(m.Hh + o0 * kFF, m.dq_d[q], m.Dm + o0 * N, ne, N, kFF);
                            return true;
                        };
                        if (ws_layer) {
                            // STRATA_MMQ_WS: the layer's gate/up in one launch, H of all its rows in one pass, its down
                            // in one launch (no expert of the layer is staged or streamed: nothing to wait for or give
                            // back beyond what the walk would)
                            stats_.experts_resident += (int64_t) order.size();
                            pt.mark(kPfGemmGU, cs);
                            if (!ws::gate_up(wl, m.cs)) {   // the layer was taken because ws::faster said so
                                err = "prefill: the weight-stationary gate/up declined a layer it was picked for";
                                return false;
                            }
                            mmq::swiglu_quant(m.GU, m.Hq, T * K, !lay.native, m.cs);
                            pt.mark(kPfGemmD, cs);
                            ws::down(wl, m.cs);
                            if (stream_all && group_gather) give_back(consumed);
                        } else if (!stream_all) {
                            size_t staged = 0;
                            size_t pending = 0;
                            // P4-SMALL: the layer's tables from the routed experts' row bounds (absolute, uploaded above), once; every
                            // batch of experts below reads its own experts' tiles out of them (the streamed path's fused::group, from bounds)
                            if (fz_staged && !order.empty()) fused::group_bounds(m.bounds_dev, (int) order.size(), m.GU, m.cs);
                            const bool stream_ahead = stream_ahead_enabled();
                            const size_t lookahead = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : STAGE - 1;
                            const size_t max_pending = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP) : (size_t) STAGE;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep max_pending actual transfers ahead,
                                // rather than positions in the mixed resident/streamed order; when grouped, do not
                                // block on a next-group Stager job (`staged >= j1 && job_of[staged] >= 0`) before the
                                // open group `[j0, j1)` is flushed and launched on `m.cs`.
                                const size_t j1 = group_resident
                                                      ? std::min(order.size(), (j / MMQ_GROUP + 1) * (size_t) MMQ_GROUP)
                                                      : order.size();
                                while (staged < order.size() &&
                                       (stream_ahead ? pending < max_pending : staged <= j + lookahead) &&
                                       (staged < j1 || job_of[staged] < 0)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1,
                                                 m.host_res[(size_t) l * m.g->n_expert + e])) return false;
                                } else {
                                    if (!group_resident) {   // grouped: the flush waits once, on the group's last copy
                                        pt.mark(kPfWaitCopy, cs);
                                        cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                    }
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j], -1)) return false;
                                    --pending;   // compute recorded the slot's release event before any reuse
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[sidx];
                            const size_t kend = seq_start[sidx + 1];
                            // STRATA_I8_DEFER=1 (opt-in, the int8 expert groups only): a streamed entry the routing did not pick no longer
                            // launches the open int8 group early.  Without it, every such entry while an int8 group holds ring slots runs the
                            // experts gathered so far as a launch of their own (MMQ's flush only gathers, its GEMM still waits for the full
                            // group; the int8 flush IS the launch), so a group of 16 experts is cut into fragments of one or a few experts and
                            // tens of rows - the int8 kernels' least efficient shape.  With it, the entry's own slot gets its event at once and
                            // the hand-back to the stager waits until the group has launched (the flush records the group's slot events; the
                            // walk's `gg_nslots == 0 -> give_back(consumed)` then hands back everything up to here), so no slot of the open group
                            // can be refilled before it is read.  The stager is held back by those entries meanwhile: when the entries not yet
                            // handed back plus a full group would come near the ring, the early launch is kept.
                            static const bool i8_defer = [] { const char* v = std::getenv("STRATA_I8_DEFER"); return v != nullptr && v[0] == '1'; }();
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && seq[k].e < e_stop) {
                                    const bool defer = i8_defer && i8_l && gg_nslots > 0 &&
                                                       (k + 1 - given_upto) + (size_t) strata::prefill::i8grp::kGroupMax + 2 < (size_t) m.ring;
                                    if (gg_nslots > 0 && !defer) flush(0);   // the open group's slots get their event first
                                    const int sl = (int) (k % (size_t) m.ring);
                                    cudaEventRecord(m.used[sl], m.cs);
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    if (!defer) give_back(consumed);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    wait_issued(k);
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        wait_copied(k, (size_t) sl);
                                    }
                                    cur_entry = k;
                                    if (!compute(j, m.stage_dev[sl], sl, -1)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                    const uint8_t* bp = r0 ? m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e])
                                                           : (m.pp && m.pp->peer ? m.pp->peer->slot_ptr(l, e) : nullptr);   // over the cap: P2P
                                    if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1, r0 ? m.host_res[(size_t) l * m.g->n_expert + e] : -1)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            release_to(m.g->n_expert);
                        }
                    }
                    pt.mark(kPfCombine, cs);
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail, row_sd 1 (s_down is in them)
                        if (cpu_share_env() < 0.0) cudaEventRecord(m.cpu_ev[1], m.cs);   // after the GPU's expert work
                        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
                        if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                        }
                        stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_share_now;
                        const int64_t r0c = cpu_at;
                        cudaMemcpyAsync(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                        cudaMemcpyHostToDevice, m.cs);
                        if (use_mmq && !fused_l && !fz_staged_l && lay.native && lay.fmt[(size_t) l].tail_off)
                            cudaMemcpyAsync(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                            cudaMemcpyHostToDevice, m.cs);
                        stats_.experts_cpu += n_cpu;
                    } else if (cpu_x_async) {
                        cudaStreamWaitEvent(m.cs, m.cpu_x_done, 0);
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        cudaEventRecord(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    if (peer_now) {   // multi-GPU: the peer's rows are in Dm (or, without P2P, in host memory)
                        cudaStreamWaitEvent(m.cs, m.pp->ev_done, 0);
                        if (!m.pp->p2p && !m.pp->sums)
                            copy_f32_wide(m.Dm + (size_t) m.pp->back_at * N, m.pp->host_rows, m.pp->back_rows * N, m.cs);
                    }
                    if (peer_now && m.pp->sums && m.pp->f16)
                        moe_combine_peer16(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum16, m.pp->back_at, m.bo, T, m.cs);
                    else if (peer_now && m.pp->sums)
                        moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum, m.pp->back_at, m.bo, T, m.cs);
                    else if (dm16_used && rows_cpu == 0)
                        moe_combine16(reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, shared_f16);
                    else
                        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs,
                                    use_mmq && !fused_l && !fz_staged_l && lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr, shared_f16);   // (fz_staged_l: the fused kernels applied s_down already)
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        // (the CPU's rows, the last rows_cpu of GU and H, are never written by the GPU: not checked)
                        const int64_t gpu_rows = T * K - rows_cpu;
                        const int64_t bgu = fused_l || fz_staged_l || m.group_cap > 0 ? 0 : bad(m.GU, gpu_rows * kFF2), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N), bsh = bad(m.shared, T * N), bsg = bad(m.sg, T), bw = bad(m.w, T * K);
                        const int64_t bh = m.H && !fused_l && !fz_staged_l && m.group_cap == 0 ? bad(m.H, gpu_rows * kFF) : -1;   // (group scratch: the last range's rows)
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bsh || bsg || bw || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                            std::fprintf(stderr, "strata dbg: layer %lld: non-finite shared %lld sg %lld w %lld\n", (long long) l, (long long) bsh, (long long) bsg, (long long) bw);
                        }
                    }
                }
                pt.mark(kPfHcWrite, cs);   // the write-back (and the next half's norm) on its own line; it used to be charged to the phase before
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const bool next_exists = (half == 0) || (sidx + 1 < loop_plan.size());
                const int64_t nl = half == 0 ? l : (next_exists ? loop_plan[sidx + 1].layer : LE);
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const bool loop_mat = half == 1 && loop_on && stp.materialize_after;
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && !loop_mat && cvec_fuse() && !gr_unfused() && next_exists &&
                                      !(nl == 1 && ple_on) &&
                                      strata::kernels::cvec().n_embd == N && strata::kernels::cvec().hc == HC &&
                                      strata::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !gr_unfused() && !loop_mat && next_exists && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn && cv_fused) {
                    // STRATA_CVEC_FUSE_CHECK=N: on the first N fused writes, also run the three-kernel path on a copy
                    // of R and report whether R, the row scales and the BF16 image are bit-identical
                    static int checks = [] { const char* e = std::getenv("STRATA_CVEC_FUSE_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {
                        --checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        cudaMalloc(&Rc, (size_t) T * D * 4); cudaMalloc(&rc, (size_t) T * HC * 4);
                        cudaMalloc(&xc, (size_t) T * D * 2);
                        cudaMemcpyAsync(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs);
                        gr_write(Rc, m.bo, m.inj, HC, T, m.cs);
                        strata::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                        gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16);
                        gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                              strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                              m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                        cudaMemcpyAsync(a.data(), m.R, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), Rc, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(ra.data(), m.grs, ra.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(rb.data(), rc, rb.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xa.data(), m.xn16, xa.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xb.data(), xc, xb.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        cudaFree(Rc); cudaFree(rc); cudaFree(xc);
                        std::fprintf(stderr, "strata: STRATA_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16);
                    normed = true;
                } else if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                     m.xn16_lo, ldx, xf16);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
                if (steered && !cv_fused)   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                if (loop_mat) {
                    if (stp.save_anchor_after) {
                        cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                    }
                    if (stp.save_mprev_after) {
                        if (pass == 0 && strata::kernels::loop_adapter().cd_omega != 0.0f) {
                            cudaMemcpyAsync(m.R_m0, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                        }
                        if (pass == strata::kernels::loop_adapter().num_passes - 1 &&
                            strata::kernels::loop_adapter().cd_omega != 0.0f) {
                            strata::kernels::loop_cd_hidden(m.R, m.R_m0, m.R, strata::kernels::loop_adapter().cd_omega,
                                                            (int) T, m.cs);
                        }
                        cudaMemcpyAsync(m.R_mprev, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                    }
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (half == 1 && !tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0)   // DFlash2: this layer's completed output, mean of the streams
                    strata::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D, tap_dev_ + (size_t) tap_slot[(size_t) l] * N, (int64_t) tap_local_.size() * N, N,
                                                  (int) HC, (int) tap_rows, m.cs);
#endif
            }
        }
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
            if (rs_on && std::getenv("STRATA_TRACE")) {
                std::fprintf(stderr, "strata trace: routed stream: chunk from token %lld (%lld tokens): %lld of %zu ring entries "
                                     "copied, %zu dropped (no token routes to them), depth %d\n", (long long) p0, (long long) T,
                             (long long) iss_streamed, seq.size(), rs_dropped, rs_depth);
                std::fflush(stderr);
            }
            if (copy_wait_dedupe && pt.on)
                std::fprintf(stderr, "strata prefill copies: %lld slot waits, %lld skipped as the same release event\n",
                             (long long) iss_waits, (long long) iss_dedup);
        }
        stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (next_ != nullptr) {
            // The current hand-off slot was used two chunks ago.
            float* h = m.hand[hand_buf_];
            const int hp = m.hand_pieces;
            bool p2p_stage = false;
            if (hp == 0 && detail::mmq_tier_sort_requested() && next_->impl_ != nullptr && next_->impl_->device != m.device &&
                next_->impl_->R != nullptr && T <= next_->impl_->T) {
                int can01 = 0, can10 = 0;
                if (cudaDeviceCanAccessPeer(&can01, m.device, next_->impl_->device) == cudaSuccess &&
                    cudaDeviceCanAccessPeer(&can10, next_->impl_->device, m.device) == cudaSuccess && can01 && can10) {
                    int prevd = 0;
                    cudaGetDevice(&prevd);
                    cudaSetDevice(m.device);
                    cudaError_t pe0 = cudaDeviceEnablePeerAccess(next_->impl_->device, 0);
                    if (pe0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                    cudaSetDevice(next_->impl_->device);
                    cudaError_t pe1 = cudaDeviceEnablePeerAccess(m.device, 0);
                    if (pe1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                    cudaSetDevice(prevd);
                    p2p_stage = (pe0 == cudaSuccess || pe0 == cudaErrorPeerAccessAlreadyEnabled) &&
                                (pe1 == cudaSuccess || pe1 == cudaErrorPeerAccessAlreadyEnabled);
                }
            }
            if (hp > 0) {
                // STRATA_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = cudaEventRecord(m.hand_done[hand_buf_], m.cs) == cudaSuccess;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = cudaMemcpyAsync(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
                    ok = ok && cudaEventRecord(m.hand_ev[hand_buf_][i], m.cs) == cudaSuccess;
                }
                if (!ok || cudaEventSynchronize(m.hand_done[hand_buf_]) != cudaSuccess) {
                    err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (p2p_stage) {
                if (on_stage_chunk && cudaStreamSynchronize(m.cs) != cudaSuccess) {
                    err = std::string("prefill: the layer split's P2P hand-off sync: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                       cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
#if defined(STRATA_HAVE_DFLASH2)
            // Deliver this stage's prompt taps before handing off the chunk.
            // The drafter's landing waits for every stage that supplies taps.
            if (tap_rows > 0 && on_taps) {
                if (const cudaError_t status = cudaStreamSynchronize(m.cs); status != cudaSuccess) {
                    err = std::string("prefill: DFlash2 prompt taps: ") + cudaGetErrorString(status);
                    return false;
                }
                if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
            }
#endif
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            if (p2p_stage) {
                if (!m.p2p_ev && cudaEventCreateWithFlags(&m.p2p_ev, cudaEventDisableTiming) != cudaSuccess) {
                    err = std::string("prefill: the layer split's P2P hand-off event: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (cudaMemcpyPeerAsync(next_->impl_->R, next_->impl_->device, m.R, m.device, (size_t) T * D * 4, m.cs) != cudaSuccess ||
                    cudaEventRecord(m.p2p_ev, m.cs) != cudaSuccess) {
                    err = std::string("prefill: the layer split's P2P hand-off copy: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                next_->hand_in_ = next_->impl_->R;
            } else {
                next_->hand_in_ = h;
            }
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_])
                                     : (p2p_stage ? static_cast<const void*>(&m.p2p_ev) : nullptr);
            next_->hand_pieces_ = hp;
            next_->single_chunk_ = single_chunk;
            next_->pipe_chunked_ = pipe_chunked;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                strata::aux_cpus::pin_current_thread();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            });
            hand_buf_ ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (i8_count_on()) {   // STRATA_I8_COUNT=1: this chunk's entries by path (the counters restart for the next chunk)
            I8Count& c = i8_count();
            std::fprintf(stderr, "strata i8-count: chunk of %lld tokens: %lld layers reached the group walk, %lld on native_expert_i8; routed entries %lld, on native_expert_i8 %lld (%.2f %%), "
                                 "elsewhere in the walk %lld; i8 groups %lld; smallest group average seen %lld entries; few-rows route (grouped kernels, counted in the int8 ones): %lld layers, %lld entries\n",
                         (long long) T, (long long) c.layers, (long long) c.layers_i8, (long long) c.ent, (long long) c.ent_i8, c.ent > 0 ? 100.0 * (double) c.ent_i8 / (double) c.ent : 0.0,
                         (long long) (c.ent - c.ent_i8), (long long) c.groups_i8, (long long) (c.min_avg == INT64_MAX ? -1 : c.min_avg), (long long) c.layers_few,
                         (long long) c.ent_few);
            c = I8Count{};
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            cudaStreamSynchronize(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R_ALL")) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            cudaStreamSynchronize(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    cudaMemcpy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4, cudaMemcpyDeviceToHost);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        if ((u & 0x7fffffffu) > 0x7f800000u) {      // a NaN stays a quiet NaN (bf16_bits.hpp)
                            out[(size_t) i] = (uint16_t) ((u >> 16) | 64u);
                            continue;
                        }
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (fork_ == nullptr && tap_rows > 0 && on_taps) {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
            if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
        }
#endif
        if (fork_ == nullptr && oob_ && oob_last_R_ != nullptr) {
            // m4 capture: the tick's final residual row -> the caller's landing buffer (the
            // binding's idle d_branch_R_), never ss.block.R (its hand-off is the serve's).
            if (cudaMemcpyAsync(oob_last_R_, m.R + (T - 1) * D, (size_t) D * sizeof(float),
                                cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                err = std::string("prefill (oob): last-R copy failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (fork_ != nullptr && fork_->d_branch_R != nullptr) {
            for (size_t bi = 0; bi < fork_->off.size(); ++bi) {
                const int64_t end_row = fork_->off[bi] + fork_->len[bi] - 1;
                if (cudaMemcpyAsync(fork_->d_branch_R + bi * D, m.R + end_row * D, (size_t) D * sizeof(float),
                                    cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                    err = std::string("prefill (fork): branch output copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        }
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    if (fork_ == nullptr) {
        ss.ple_prev[0] = prev[0];
        ss.ple_prev[1] = prev[1];
    }
    if (std::getenv("STRATA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % C;
        std::fprintf(stderr, "strata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (kv_prefetch) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill: KV prefetch stream: ") + cudaGetErrorString(cst);
            return false;
        }
        std::fprintf(stderr, "strata KV prefetch: %lld layer prefixes, single existing staging pool\n",
                     (long long) kv_prefetches);
    }
    stats_.ms_total += ms_since(t_start);
#if !defined(STRATA_GPU_METAL)
    if (strata::kernels::qsa_two_pass_on()) {   // STRATA_SELECT_TWO_PASS: what the two-pass scorer did in this prompt
        namespace tp = strata::kernels::two_pass;
        unsigned long long c[tp::kStatCount] = {};
        if (strata::kernels::qsa_two_pass_stats(c, true, m.cs) && c[tp::kStCalls] > 0) {
            const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
            std::fprintf(stderr, "strata prefill: two-pass QSA select: %llu calls, %llu queries (%llu blocks) in single-pass TF32, "
                                 "%llu blocks again in 3xTF32 (%.1f per query, max %llu), %llu queries flagged (%llu "
                                 "16-query tiles in full), %llu selecting every cell; candidates %.0f per query (max %llu)\n",
                         c[tp::kStCalls], sparse, c[tp::kStBlocks], c[tp::kStBand], kept ? (double) c[tp::kStBand] / kept : 0.0,
                         c[tp::kStBandMax], c[tp::kStFull], c[tp::kStFullTiles], c[tp::kStIdentity],
                         kept ? (double) c[tp::kStCand] / kept : 0.0, c[tp::kStCandMax]);
            if (c[tp::kChkQueries] > 0) {
                const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
                float ratio = 0.0f;
                std::memcpy(&ratio, &rb, 4);
                std::fprintf(stderr, "strata prefill: two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                                     "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                                     "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g\n",
                             c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                             c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
            }
        }
    }
#endif
    {
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "strata f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (pe.on) {
            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
            std::string pl;
            for (int i = 0; i < kPeCount; ++i) {
                std::snprintf(b, sizeof b, " %s %.0f", kPeNames[i], pe.ms[i]);
                pl += b;
            }
            std::fprintf(stderr, "strata prefill timing (peer GPU, ms):%s; MoE layers %lld, rows/layer %.0f of %lld cap, experts/layer %.0f, "
                                 "over the cap %lld\n", pl.c_str(), (long long) m.pp->layers,
                         m.pp->layers ? (double) m.pp->rows / m.pp->layers : 0.0, (long long) m.pp->cap_rows,
                         m.pp->layers ? (double) m.pp->experts / m.pp->layers : 0.0, (long long) m.pp->over_cap);
            if (m.pp->ps_frac > 0.0)
                std::fprintf(stderr, "strata prefill timing: peer-streamed experts %lld (%.0f per MoE layer)\n",
                             (long long) m.pp->ps_experts, m.pp->layers ? (double) m.pp->ps_experts / m.pp->layers : 0.0);
        }
    }
    if (kva_run || kva.capture) {
        const char* mode = kva.skip == KvaConfig::Skip::Moe ? "moe-skip"
                         : kva.mode == KvaConfig::Mode::Oracle ? "oracle"
                         : kva.mode == KvaConfig::Mode::Linear ? "linear" : "identity";
        const char* only = kva.only == KvaConfig::Only::Gdn ? ", gdn layers only"
                         : kva.only == KvaConfig::Only::Qsa ? ", qsa layers only" : "";
        std::fprintf(stderr, "strata prefill: KVA %s: split %lld, suffix %lld, approximated %lld of %lld positions "
                             "in %lld of %lld chunks, mode %s%s%s\n",
                     kva_run ? "on" : "off (capture)", (long long) kva_split, (long long) kva_suffix,
                     (long long) kva_positions, (long long) n, (long long) kva_chunks,
                     (long long) (n > 0 && m.T > 0 ? (n + m.T - 1) / m.T : 0), mode, only,
                     kva.capture ? ", capturing the late layers' inputs" : "");
        if (kva_positions > 0) {
            // What a later turn does with this state (serve): it continues from the live session or a checkpoint of
            // it and reads only the new tokens, exactly, over the cells this read left; nothing is approximated twice.
            // The answer quality of those turns is that of this read.  STRATA_KVA=0 reads exactly.
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "strata prefill: KVA: the late layers (%lld and up) hold approximated cells for "
                                     "the first %lld positions of this prompt; a follow-up turn that continues from "
                                     "this state reads its new tokens exactly on top of them (nothing is approximated "
                                     "twice); STRATA_KVA=0 reads every prompt exactly\n",
                             (long long) kva_split, (long long) kva_positions);
        }
    } else if (kva.on && (kva.explicit_on || (n >= kva.min_prompt && !kva_routine && kva_eng.blocked.empty()))) {
        // KVA-8 (observability): a run that was configured for KVA but fell back completely must say so and why,
        // or an operator cannot tell it apart from a run where the feature was never asked for.  (KVA only runs
        // when STRATA_KVA=1 asked for it, so every reason is worth a line.)
        if (kva_why_not == kKvaShapeReason)
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: this model's shape (%lld layers, %lld experts) "
                                 "is not one KVA was measured on (STRATA_KVA_ANY_MODEL=1 allows it)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        else
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: %s (prompt %lld positions, "
                                 "min_prompt %lld, suffix %lld, split %lld)\n",
                         kva_why_not != nullptr ? kva_why_not : "not applicable", (long long) n, (long long) kva.min_prompt,
                         (long long) kva_suffix, (long long) kva_split);
    }
    if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}

// Layer-major prefill helpers, lm_release, lm_prepare, lm_prepare_chain, lm_release_chain, and run_layer_major live in prefill_lm.cpp.

// Several prompts in ONE layer-major pass (PAR-H, 2026-10-30): the super-chunk is a list of sub-chunks, each from one
// prompt ("segment") with its own sessions; a layer's attention halves run per sub-chunk against that segment's
// session (GDN / QSA / PLE state), and the layer's experts are staged ONCE for every sub-chunk of the super-chunk -
// the streamed experts cost is shared by the prompts.  A single segment with no sessions given is exactly the usual run.
bool Prefill::run_fork(const std::vector<ForkBranch>& branches, int64_t prefix_pos0, float* d_branch_R,
                       int64_t stop_layer, std::string& err) {
    err.clear();
    if (branches.empty()) { err = "prefill (fork): no branches"; return false; }
    if (!impl_ || !impl_->g || !impl_->ss) { err = "prefill (fork): prefill not initialized"; return false; }
    if (d_branch_R == nullptr) { err = "prefill (fork): null output buffer"; return false; }
    if (prefix_pos0 < 0) { err = "prefill (fork): negative prefix length"; return false; }
    Impl& m = *impl_;
    const core::ModelGeometry& g = *m.g;
    if (hand_in_ != nullptr || m.pp != nullptr || helper_ != nullptr || stage_lb_ != 0 || stage_le_ != g.n_layers || next_ != nullptr) {
        err = "prefill (fork): single-GPU full-model prefill only";
        return false;
    }
    if (strata::kernels::loop_adapter().loaded()) {
        err = "prefill (fork): looped adapter not supported";
        return false;
    }
    int64_t max_len = 0;
    for (size_t i = 0; i < branches.size(); ++i) {
        if (branches[i].tokens == nullptr || branches[i].n <= 0) {
            err = "prefill (fork): empty branch " + std::to_string(i);
            return false;
        }
        if (branches[i].n > m.T) {
            err = "prefill (fork): branch " + std::to_string(i) + " exceeds chunk capacity";
            return false;
        }
        max_len = std::max(max_len, branches[i].n);
    }
    for (int64_t qi = 0; qi < g.n_qsa_layers(); ++qi) {
        const core::QsaState& st = m.ss->qsa_states[qi];
        if (st.kv_mode == 2) { err = "prefill (fork): ring KV mode not supported"; return false; }
        if (prefix_pos0 + max_len > st.max_cells) {
            err = "prefill (fork): branch exceeds context max_cells";
            return false;
        }
    }
    const int64_t D = (int64_t) g.hc * g.n_embd;
    size_t k0 = 0;
    while (k0 < branches.size()) {
        int64_t sum = 0;
        size_t k1 = k0;
        while (k1 < branches.size() && sum + branches[k1].n <= m.T) {
            sum += branches[k1].n;
            ++k1;
        }
        ForkSpec spec;
        spec.d_branch_R = d_branch_R + k0 * D;
        spec.stop_layer = stop_layer;
        std::vector<int64_t> cat;
        cat.reserve((size_t) sum);
        int64_t off = 0;
        for (size_t k = k0; k < k1; ++k) {
            spec.off.push_back(off);
            spec.len.push_back(branches[k].n);
            cat.insert(cat.end(), branches[k].tokens, branches[k].tokens + branches[k].n);
            off += branches[k].n;
        }
        struct ForkGuard {
            Prefill* pf;
            ~ForkGuard() { pf->fork_ = nullptr; pf->force_chunk_ = 0; }
        } guard{this};
        fork_ = &spec;
        force_chunk_ = sum;
        force_single_ = true;
        force_planned_ = false;
        if (!run_impl(cat.data(), sum, prefix_pos0, err)) return false;
        k0 = k1;
    }
    return true;
}

bool Prefill::run_out_of_band(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err,
                              const float* const* oob_embd_rows, float* oob_last_R) {
    OutOfBandScope oob(*this, oob_embd_rows, oob_last_R);
    return run(tokens, n, pos0, err);
}

bool Prefill::run_fork_out_of_band(const std::vector<ForkBranch>& branches, int64_t prefix_pos0, float* d_branch_R,
                                   int64_t stop_layer, std::string& err) {
    OutOfBandScope oob(*this);
    // run_fork leaves force_single_ / force_planned_ as it set them and its guard zeroes force_chunk_
    // (the serve's own callers keep that behaviour); a run between the serve's requests leaves the
    // Prefill's planning state exactly as found.
    const int64_t saved_chunk = force_chunk_;
    const bool saved_single = force_single_, saved_planned = force_planned_;
    const bool ok = run_fork(branches, prefix_pos0, d_branch_R, stop_layer, err);
    force_chunk_ = saved_chunk;
    force_single_ = saved_single;
    force_planned_ = saved_planned;
    return ok;
}

bool Prefill::run_multi(const std::vector<Seg>& segs, std::string& err) {
    err.clear();
    if (segs.empty()) { err = "prefill: no prompt"; return false; }
    int64_t total = 0;
    for (const Seg& sg : segs) total += sg.n;
    std::string why;
    if (hand_in_ != nullptr || !impl_) { err = "prefill: multi-prompt read declined (chunk hand-off in use)"; return false; }
    if (!tap_layers_.empty()) { err = "prefill: multi-prompt read declined (the DFlash2 prompt taps are for one prompt)"; return false; }
    for (Prefill* q = this; q != nullptr; q = q->next_) q->lm_force_ = true;
    struct ForceOff { Prefill* h; ~ForceOff() { for (Prefill* q = h; q != nullptr; q = q->next_) q->lm_force_ = false; } } force_off{this};
    if (lm_prepare_chain(total, why) <= 0) { err = "prefill: multi-prompt read declined: " + why; return false; }
    bool ok = lm_run(segs, 0, nullptr, err);
    std::string drain_err;
    if (!drain_pipeline(drain_err) && ok) {
        ok = false;
        err = drain_err;
    }
    for (Prefill* q = this; q != nullptr; q = q->next_) q->lm_mid_ = false;
    lm_release_chain();
    return ok;
}

bool Prefill::lm_run(const std::vector<Seg>& segs, int depth, const std::vector<LmSub>* given_super, std::string& err) {
    err.clear();
    // Out-of-band run: the same shadowing as run_impl's (the hooks this body reads).
    const bool oob_ = out_of_band_;
    const std::function<bool(const float*, int64_t, int64_t, std::string&)> no_chunk_taps_;
    const std::function<bool(int64_t, std::string&)> no_stage_;
    const std::function<bool()> no_stop_;
    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk = oob_ ? no_chunk_taps_ : this->on_chunk;
    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_taps  = oob_ ? no_chunk_taps_ : this->on_taps;
    const std::function<bool(int64_t, std::string&)>& on_stage_chunk                 = oob_ ? no_stage_      : this->on_stage_chunk;
    const std::function<bool()>& should_stop                                         = oob_ ? no_stop_       : this->should_stop;
    const std::function<bool()>& stop_at_chunk                                       = oob_ ? no_stop_       : this->stop_at_chunk;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    // the session of segment i on THIS stage: the segment's own (stage depth `depth`), else this stage's main session
    auto ss_of = [&](size_t i) -> core::SessionState* {
        const Seg& sg = segs[i];
        return (size_t) depth < sg.stage_ss.size() && sg.stage_ss[(size_t) depth] != nullptr ? sg.stage_ss[(size_t) depth] : m.ss;
    };
    core::SessionState* ssp = ss_of(0);
    const bool multi = segs.size() > 1;
    int64_t n = 0;                       // all the prompts' tokens
    for (const Seg& sg : segs) n += sg.n;
    const int64_t pos0 = segs[0].pos0;   // (only the progress line's)
    const auto t_start = Clock::now();
    const cudaStream_t cs = (cudaStream_t) m.cs;
    Impl::LmBufs& lb = m.lm;
    const int64_t L = g.n_layers;
    // a layer split's stage (2026-10-24): its layers [LB, LE); a later stage's rows arrive in R_host, written by the
    // stage before it, and a stage before the last writes its final rows into the next stage's R_host, then runs
    // the next stage on that super-chunk on a thread while it reads its own next super-chunk (one hand-off buffer:
    // its final pass waits until the next stage has finished the previous one)
    const int64_t LB = stage_lb_, LE = stage_le_;
    if (hand_in_ == nullptr) stopped_at_ = -1;   // (stop_at_chunk is declined: this run reads every token)
    strata::kernels::QsaShapes s = core::qsa_shapes(g);   // as 0.2.2's run_impl
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    std::vector<std::array<int32_t, 2>> prevs(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) prevs[i] = {ss_of(i)->ple_prev[0], ss_of(i)->ple_prev[1]};
    PfTimer pt;
    // the MMQ row table lives in the borrowed cache slots when the prompt path borrows: written for every prompt
    // (none without an MMQ layer: the FP16 path has no such table)
    if (m.ids_identity) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T), m.cs);
    // ---- the PLE rows, read per chunk on a thread as run_impl does (the same state machine, in chunk order)
    const bool ple_on = m.ss->ple.ready();
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (m.ss->ple.w.key_bf16 != nullptr || m.ss->ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    // ---- the plan.  A segment is cut into pieces of at most S tokens (the usual super-chunks), each piece into
    // sub-chunks of m.T tokens from the piece's start; pieces of several segments are packed into one super-chunk while
    // their rows fit S.  One segment: exactly the usual super-chunks.
    const int64_t S = m.lm.S;
    // the sub-chunk size of a multi-prompt read: what every stage of the chain can take (the stages' chunks may differ)
    int64_t tsub = m.T;
    if (lm_force_)
        for (const Prefill* q = this; q != nullptr; q = q->next_) tsub = std::min(tsub, q->impl_->T);
    std::vector<std::vector<LmSub>> supers_own;
    const std::vector<std::vector<LmSub>>* supers_p = &supers_own;
    std::vector<std::vector<LmSub>> one_given;
    if (given_super != nullptr) {
        one_given.push_back(*given_super);
        supers_p = &one_given;
    } else {
        std::vector<LmSub> cur;
        int64_t cur_rows = 0;
        for (size_t si = 0; si < segs.size(); ++si)
            for (int64_t p0s = 0; p0s < segs[si].n; p0s += S) {
                const int64_t piece = std::min(S, segs[si].n - p0s);
                if (!cur.empty() && cur_rows + piece > S) {
                    supers_own.push_back(std::move(cur));
                    cur.clear();
                    cur_rows = 0;
                }
                for (int64_t c0s = 0; c0s < piece; c0s += tsub) {
                    LmSub sb;
                    sb.seg = (int) si;
                    sb.c0 = p0s + c0s;
                    sb.T = std::min(tsub, piece - c0s);
                    sb.t0 = cur_rows + c0s;
                    cur.push_back(sb);
                }
                cur_rows += piece;
            }
        if (!cur.empty()) supers_own.push_back(std::move(cur));
    }
    const std::vector<std::vector<LmSub>>& supers = *supers_p;
    std::vector<std::pair<int, int>> flat;   // every sub-chunk in order: (super-chunk, sub-chunk)
    for (size_t si = 0; si < supers.size(); ++si)
        for (size_t c = 0; c < supers[si].size(); ++c) flat.push_back({(int) si, (int) c});
    std::vector<int64_t> flat_base(supers.size(), 0);
    for (size_t si = 1; si < supers.size(); ++si) flat_base[si] = flat_base[si - 1] + (int64_t) supers[si - 1].size();
    auto sub_at = [&](int64_t gi) -> const LmSub& { return supers[(size_t) flat[(size_t) gi].first][(size_t) flat[(size_t) gi].second]; };
    const std::array<int32_t, 2> prev_none{-1, -1};
    (void) prev_none;
    std::vector<std::array<int32_t, 2>> prev0s = prevs;
    auto ple_gather = [&m, &segs, &ss_of, &prev0s, &sub_at](int64_t gi, int buf, std::string& e) -> bool {
        const LmSub& sb = sub_at(gi);
        const int64_t* tokens = segs[(size_t) sb.seg].tokens;
        core::SessionState* ssq = ss_of((size_t) sb.seg);
        const int64_t c0 = sb.c0, T = sb.T;
        const std::array<int32_t, 2>& prev0 = prev0s[(size_t) sb.seg];
        auto at = [&](int64_t i) { return i < 2 ? prev0[(size_t) i] : (int32_t) tokens[i - 2]; };
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::engram_rows(&tok, pv, 1, m.ss->ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return m.ss->ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;
    int ple_buf = 0;
    auto ple_land = [&](int64_t gi, int64_t T) -> bool {
        const auto tp = Clock::now();
        if (!ple_next.get()) { err = ple_next_err; return false; }
        // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
        if ((m.ple_pageable[ple_buf].empty()
                 ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, cs)
                 : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cs)) != cudaSuccess ||
            cudaEventRecord(m.ple_copied[ple_buf], cs) != cudaSuccess) {
            err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (gi + 1 < (int64_t) flat.size()) {
            if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = gi + 1, b = ple_buf ^ 1] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c1, b, ple_next_err);
            });
        }
        ple_buf ^= 1;
        stats_.ms_ple += ms_since(tp);
        return true;
    };
    // the chunk buffers this path points into the super-chunk (restored on every return)
    struct Restore {
        Impl& m;
        float *R, *mixed, *inj;
        uint16_t* mixed_h;
        ~Restore() { m.R = R; m.mixed = mixed; m.inj = inj; m.mixed_h = mixed_h; }
    } restore{m, m.R, m.mixed, m.inj, m.mixed_h};
    float* const R_chunk = m.R;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    double ms_attn = 0, ms_experts = 0, ms_host_tables = 0, ms_wait_a = 0;
    // the layer-major walk counts the MODEL's experts (g.n_expert, 256 in a GSQ-RCO Coder pack), not the compiled shape's NE: a phantom expert 256.. asked the stager for a blob the pack does not have (#5104, #6018)
    const int32_t NEr = strata::prefill::lm_expert_count(g.n_expert, NE);
    std::vector<int> pf_job((size_t) NEr, -1);   // the layer's prefetch: expert -> stager job (-1: not streamed)
    // every streamed expert of layer l, in id order, to the stager - started with the layer's attention halves, so
    // the NVMe / page-cache reads overlap them (at a super-chunk's size nearly every expert is routed)
    static const bool pf_on = [] { const char* e = std::getenv("STRATA_LM_PREFETCH"); return e == nullptr || e[0] != '0'; }();
    auto lm_prefetch = [&](int64_t l) -> bool {
        std::fill(pf_job.begin(), pf_job.end(), -1);
        if (m.src == nullptr || !pf_on) return true;
        std::vector<Stager::Job> js;
        const bool pdirect = false;   // (STRATA_PREFILL_DIRECT, #1670's other commit, is not ported)
        for (const int32_t e : strata::prefill::lm_streamed_experts(l, NEr, m.cache ? m.host_res : nullptr, [&](int64_t ll, int32_t ee) { return m.src->pinned(ll, ee); })) {
            pf_job[(size_t) e] = (int) js.size();
            if (pdirect || m.src->transient(l, e)) {
                js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                continue;
            }
            const uint8_t* b = m.src->blob_stable(l, e);
            if (!b) {   // #4695: no contiguous mapped blob (Windows, the mapping dropped for unbuffered reads): the source copies it itself
                js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                continue;
            }
            js.push_back({b, (size_t) lay.blob_bytes(l)});
        }
        m.stager->start(std::move(js));
        return true;
    };
    struct StagerStop {
        Stager* st;
        ~StagerStop() { if (st) st->finish(); }   // an early return in a layer's attention halves
    } stager_stop{m.stager.get()};
    int64_t lm_streamed = 0, lm_resident = 0, lm_groups = 0, lm_supers = 0, lm_groups_f16 = 0, lm_groups_fz = 0;
    uint64_t lm_bytes = 0;
    // the MoE buffers' rows (Xq, GU, H, Hq, Dm): a group's most (STRATA_PF_GROUP_SCRATCH: the scratch's cap)
    const int64_t G = m.group_cap > 0 ? std::min(m.T * K, m.group_cap) : m.T * K;

    // ---- one layer's experts over the super-chunk's Sn tokens
    auto lm_experts = [&](int64_t l, int64_t Sn) -> bool {
        const auto th0 = Clock::now();
        const int64_t rows = Sn * K;
        int32_t* idsw = lb.idsw_host;
        cudaMemcpyAsync(idsw, lb.ids, (size_t) rows * 4, cudaMemcpyDeviceToHost, cs);
        cudaMemcpyAsync(idsw + rows, lb.w, (size_t) rows * 4, cudaMemcpyDeviceToHost, cs);
        core::progress_at("reading the prompt (layer-major): waiting for the GPU (attention, router) at layer", l, pos0);
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = std::string("prefill (layer-major): ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        core::progress_at("reading the prompt (layer-major): the experts of layer", l, pos0);
        pt.fold();
        ms_wait_a += ms_since(th0);
        const auto th1 = Clock::now();
        const int32_t* ids_h = idsw;
        const float* w_h = (const float*) (idsw + rows);
        std::vector<int32_t> cnt((size_t) NEr, 0), off((size_t) NEr + 1, 0);
        for (int64_t i = 0; i < rows; ++i) {
            const int32_t e = ids_h[(size_t) i];
            if (e < 0 || e >= NEr) { err = "prefill (layer-major): routed id out of range"; return false; }
            ++cnt[(size_t) e];
        }
        const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
        const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
        const bool fz_l = lb.xa != nullptr && lm_fused_layer(l, m.group_cap > 0);
        // a layer MMQ does not take runs run_impl's FP16 path (port, 2026-10-24): each expert dequantized to FP16 once
        // per super-chunk, then per entry its rows' FP16 inputs (lb.mixed_h, the bits run_impl's gather reads) through
        // two FP16 GEMMs into the group's Dm rows; the group's rows are added per token as on the MMQ path
        const bool fp16_l = !mmq_plan().layer[(size_t) l] && !fz_l;   // (fz_l without an MMQ layer: a build without MMQ, a layer of the plan's `fo` set)
        for (int32_t e = 0; e < NEr; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        // ---- the routed experts in id order (or GPUOS readiness-tier + row-count order when STRATA_MMQ_TIER_SORT=1 /
        // STRATA_MMQ_RESIDENT_SORT_NE=1): resident ones from the cache, the others staged once (run_impl's walk)
        // (started before the tables are built: the stager's threads read while the host builds them)
        std::vector<int32_t> uniq;
        for (int32_t e = 0; e < NEr; ++e)
            if (cnt[(size_t) e] > 0) uniq.push_back(e);
        auto resident = [&](int32_t e) { return m.host_res && m.cache && m.host_res[(size_t) l * NEr + e] >= 0; };
        if (!fp16_l && !fz_l && detail::mmq_tier_sort_requested()) {
            const int32_t* layer_res = m.host_res && m.cache ? m.host_res + (size_t) l * NEr : nullptr;
            std::vector<char> layer_pin;
            if (m.src != nullptr) {
                layer_pin.assign((size_t) NEr, 0);
                for (int32_t e : uniq)
                    if (!layer_res || layer_res[(size_t) e] < 0)
                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
            }
            detail::mmq_lm_sort_uniq(cnt, off, uniq, layer_res, layer_pin.empty() ? nullptr : layer_pin.data(), pf_on);
        }
        // the stager was started with every streamed expert of the layer when its attention halves began (the
        // prefetch); an expert the routing skipped is never waited for (a later job's issue covers its buffer)
        std::vector<int> job_of(uniq.size(), -1), stage_of(uniq.size(), -1);
        for (size_t u = 0; u < uniq.size(); ++u) job_of[u] = pf_job[(size_t) uniq[u]];
        for (int32_t e = 0; e < NEr; ++e)   // prefetched but not routed: not read, if not started yet
            if (cnt[(size_t) e] == 0 && pf_job[(size_t) e] >= 0) m.stager->skip(pf_job[(size_t) e]);
        if (!pf_on && m.src != nullptr) {   // STRATA_LM_PREFETCH=0: the routed experts only, started now
            std::vector<Stager::Job> js;
            const bool pdirect = false;   // (STRATA_PREFILL_DIRECT, #1670's other commit, is not ported)
            for (size_t u = 0; u < uniq.size(); ++u) {
                const int32_t e = uniq[u];
                if (resident(e) || m.src->pinned(l, e)) continue;
                job_of[u] = (int) js.size();
                if (pdirect || m.src->transient(l, e)) {
                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                    continue;
                }
                const uint8_t* b = m.src->blob_stable(l, e);
                if (!b) {   // #4695: as in lm_prefetch
                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                    continue;
                }
                js.push_back({b, (size_t) lay.blob_bytes(l)});
            }
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } stager_done{m.stager.get()};
        // the tables: rows sorted by expert (token order within one), then per group its bounds and per-token CSR
        int32_t* th = lb.tab_host;
        int32_t* row_tok = th;
        std::vector<float> row_w((size_t) rows);
        {
            std::vector<int32_t> fill(off.begin(), off.end() - 1);
            for (int64_t i = 0; i < rows; ++i) {
                const int32_t e = ids_h[(size_t) i];
                const int32_t p = fill[(size_t) e]++;
                row_tok[p] = (int32_t) (i / K);
                row_w[(size_t) p] = w_h[(size_t) i];
            }
        }
        struct Entry { int32_t e, r0, nr; };
        std::vector<Entry> ents;
        for (int32_t e : uniq)
            for (int32_t r = off[(size_t) e]; r < off[(size_t) e] + cnt[(size_t) e]; r += (int32_t) G)
                ents.push_back({e, r, (int32_t) std::min<int64_t>(G, off[(size_t) e] + cnt[(size_t) e] - r)});
        struct Grp { size_t j0, j1; int32_t r0, nr, maxr; int64_t b_at, u_at, uo_at, nu; };
        std::vector<Grp> grps;
        for (size_t j = 0; j < ents.size();) {
            Grp gp{};
            gp.j0 = j;
            gp.r0 = ents[j].r0;
            int32_t nr = 0, maxr = 0;
            while (j < ents.size() && j - gp.j0 < (size_t) MMQ_GROUP && nr + ents[j].nr <= G) {
                nr += ents[j].nr;
                maxr = std::max(maxr, ents[j].nr);
                ++j;
            }
            gp.j1 = j;
            gp.nr = nr;
            gp.maxr = maxr;
            grps.push_back(gp);
        }
        const int64_t E = (int64_t) ents.size();
        if (E > lm_entries_max(rows, G)) { err = "prefill (layer-major): more expert entries than the tables hold"; return false; }
        int64_t at = rows;
        int32_t* bounds = th + at;
        int64_t b_used = 0;
        at += 2 * lm_entries_max(rows, G);
        int32_t* u_tok = th + at;
        at += rows;
        int32_t* u_off = th + at;
        at += rows + lm_entries_max(rows, G);
        int32_t* u_rows = th + at;
        at += rows;
        float* u_w = (float*) (th + at);
        at += rows;
        if (at > (int64_t) lb.tab_n || at > (int64_t) lb.tab_host_n) { err = "prefill (layer-major): the tables overflow"; return false; }
        int64_t u_used = 0, uo_used = 0;
        // per group, the tokens in order of first appearance and each token's rows in row order (counting, O(rows));
        // `slot` maps a token to its place in the group (-1: not in it), reset through the group's own token list
        std::vector<int32_t> slot((size_t) Sn, -1), fillp;
        for (Grp& gp : grps) {
            gp.b_at = b_used;
            for (size_t j = gp.j0; j < gp.j1; ++j) bounds[b_used++] = ents[j].r0 - gp.r0;
            bounds[b_used++] = gp.nr;
            gp.u_at = u_used;
            gp.uo_at = uo_used;
            int32_t* ut = u_tok + u_used;
            int32_t* uo = u_off + uo_used;
            int64_t nu = 0;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t t = row_tok[gp.r0 + r];
                if (slot[(size_t) t] < 0) { slot[(size_t) t] = (int32_t) nu; ut[nu] = t; uo[nu] = 0; ++nu; }
                ++uo[slot[(size_t) t]];
            }
            fillp.assign((size_t) nu, 0);
            for (int64_t i = 0, acc_n = 0; i < nu; ++i) { const int32_t c = uo[i]; uo[i] = (int32_t) acc_n; fillp[(size_t) i] = (int32_t) acc_n; acc_n += c; }
            uo[nu] = gp.nr;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t p = fillp[(size_t) slot[(size_t) row_tok[gp.r0 + r]]]++;
                u_rows[gp.r0 + p] = r;
                u_w[gp.r0 + p] = row_w[(size_t) (gp.r0 + r)];
            }
            for (int64_t i = 0; i < nu; ++i) slot[(size_t) ut[i]] = -1;
            gp.nu = nu;
            u_used += nu;
            uo_used += nu + 1;
        }
        // (u_rows / u_w are indexed by the group's own row range [r0, r0 + nr) of the layer)
        cudaMemcpyAsync(lb.tab, th, (size_t) at * 4, cudaMemcpyHostToDevice, cs);
        const int32_t* d_row_tok = lb.tab;
        const int32_t* d_bounds = lb.tab + rows;
        const int32_t* d_u_tok = lb.tab + rows + 2 * lm_entries_max(rows, G);
        const int32_t* d_u_off = d_u_tok + rows;
        const int32_t* d_u_rows = d_u_off + rows + lm_entries_max(rows, G);
        const float* d_u_w = (const float*) (d_u_rows + rows);
        ms_host_tables += ms_since(th1);
        // (the entries' last index per expert, for releasing a staged blob's ring slot)
        std::vector<size_t> last_ent, ent_u(ents.size());
        for (size_t j = 0; j < ents.size(); ++j) {
            if (j == 0 || ents[j - 1].e != ents[j].e) last_ent.push_back(j);
            else last_ent.back() = j;
            ent_u[j] = last_ent.size() - 1;
        }
        // P4-SMALL / MMQ group gather: a fused layer or grouped-MMQ layer holds its open group's staged slots until
        // the group's launch (`STAGE_GRP` slots).
        static const bool lm_group_env = [] {
            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool group_lm = lm_group_env && !fz_l && !fp16_l && lay.native && MMQ_GROUP <= mmq::kGatherGroupMax;
        const bool need_grp = fz_l || group_lm;
        const int stage_n = need_grp ? STAGE_GRP : STAGE;
        const size_t ahead = fz_l ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : (size_t) STAGE - 1;
        int stage_next = 0;
        auto stage_one = [&](size_t u) -> bool {
            const int32_t e = uniq[u];
            if (resident(e)) return true;
            if (m.src == nullptr) { err = "prefill (layer-major): an expert is neither resident nor in a source"; return false; }
            const int sl = stage_next;
            stage_next = (stage_next + 1) % stage_n;
            const auto tq = Clock::now();
            const bool pinned = m.src->pinned(l, e);
            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
            if (pinned && !b) { err = "prefill (layer-major): expert source has no blob"; return false; }
            if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
            if (pinned) {
                cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                ++stats_.experts_dma;
            } else {
                m.stager->pass(job_of[u]);   // the prefetched jobs below it the routing skipped get no DMA
                const uint8_t* hb = m.stager->wait(job_of[u]);
                cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                m.stager->issued_one(job_of[u], m.copy);
            }
            cudaEventRecord(m.copied[sl], m.copy);
            m.stage_live[sl] = true;
            stage_of[u] = sl;
            stats_.ms_experts_host += ms_since(tq);
            ++stats_.experts_streamed;
            ++lm_streamed;
            lm_bytes += (uint64_t) lay.blob_bytes(l);
            return true;
        };
        const size_t mmq_gub = fp16_l ? 0 : mmq::matrix_bytes(mmq_gt, kFF2, N), mmq_db = fp16_l ? 0 : mmq::matrix_bytes(mmq_dt, N, kFF);
        const bool stream_ahead = stream_ahead_enabled();
        const size_t lookahead = group_lm ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : (fz_l ? ahead : (size_t) STAGE - 1);
        const size_t max_pending = group_lm ? (size_t) (STAGE_GRP - 4) : (size_t) STAGE;
        size_t staged = 0, pending = 0, u = 0;
        const uint8_t* blob_dev = nullptr;
        size_t gi = 0;
        int dq = -1;   // FP16 path: the dequant slot of the current expert
        // fused: the open group's expert pointers and the staged slots its launch gives back; the super-chunk's rows to int8 once per layer
        const uint8_t* fz_blob[MMQ_GROUP] = {};
        int fz_rel[MMQ_GROUP] = {};
        int fz_nrel = 0;
        fused::NativeGeom fz_geom{};
        bool lm_fp4 = false;
        if (fz_l) {
            const auto& f = lay.fmt[(size_t) l];
            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.role_type(1), f.gu_row, f.d_row, f.up_row, f.up_off, f.down_off};
            constexpr int kTypeNvfp4Lm = (int) strata::quant::Type::NVFP4;
            lm_fp4 = !f.had_gu && !f.had_d && f.gu_type == kTypeNvfp4Lm && f.d_type == kTypeNvfp4Lm && fp4_tc::wanted();
            if (lm_fp4) fp4_tc::quantize_act(lb.mixed, Sn, N, lb.xa, cs);
            else fused::quantize_act_native(lb.mixed, Sn, N, lb.xa, cs);
        }
        mmq::GatherGroup gg;
        int gg_slots[MMQ_GROUP];
        int gg_nslots = 0, gg_wait = -1;
        for (size_t j = 0; j < ents.size(); ++j) {
            const int32_t e = ents[j].e;
            const Grp& gp = grps[gi];
            if (j == 0 || ents[j - 1].e != e) {   // the next expert: staged ahead, waited for, its blob located
                if (j > 0) ++u;
                const size_t u1 = group_lm ? ent_u[gp.j1 - 1] + 1 : uniq.size();
                while (staged < uniq.size() &&
                       (fz_l ? (staged <= u + ahead)
                             : ((stream_ahead ? pending < max_pending : staged <= u + lookahead) &&
                                (staged < u1 || job_of[staged] < 0)))) {
                    if (!stage_one(staged)) return false;
                    if (stage_of[staged] >= 0) ++pending;
                    ++staged;
                }
                if (stage_of[u] < 0) {
                    blob_dev = m.cache->device_slot(m.host_res[(size_t) l * NEr + e]);
                    ++stats_.experts_resident;
                    ++lm_resident;
                } else {
                    if (!group_lm) {
                        pt.mark(kPfWaitCopy, cs);
                        cudaStreamWaitEvent(cs, m.copied[stage_of[u]], 0);
                    }
                    blob_dev = m.stage_dev[stage_of[u]];
                }
            }
            const size_t q = j - gp.j0;
            if (fp16_l) {
                pt.mark(kPfDequant, cs);
                if (j == 0 || ents[j - 1].e != e) {   // the expert's FP16 matrices, once (run_impl's dequant)
                    dq = (dq + 1) % DQ;
                    if (lay.native) {
                        const auto& f = lay.fmt[(size_t) l];
                        constexpr int kNvfp4 = (int) strata::quant::Type::NVFP4;
                        strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                           m.dq_gu[dq], cs,
                                                           (f.gu_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) : nullptr);
                        strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[dq], cs,
                                                        (f.d_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                    } else {
                        blob_dequant_f16(blob_dev, m.dq_gu[dq], m.dq_d[dq], cs);
                    }
                    if (stage_of[u] >= 0) {   // the blob is read by the dequant: its ring slot is free
                        cudaEventRecord(m.used[stage_of[u]], cs);
                        m.used_of[stage_of[u]] = stage_of[u];
                        --pending;
                    }
                }
                // this entry's rows (group-relative offset o): FP16 inputs, gate/up, SwiGLU, down
                const int64_t o = ents[j].r0 - gp.r0, nr = ents[j].nr;
                gather_rows16(lb.mixed_h, d_row_tok + ents[j].r0, m.Xs + o * N, nr, N, cs);
                pt.mark(kPfGemmGU, cs);
                m.gemm.f16(m.Xs + o * N, m.dq_gu[dq], m.GU + o * kFF2, nr, kFF2, N);
                swiglu_interleaved(m.GU + o * kFF2, m.Hh + o * kFF, nr, cs);
                pt.mark(kPfGemmD, cs);
                m.gemm.f16(m.Hh + o * kFF, m.dq_d[dq], m.Dm + o * N, nr, N, kFF);
                if (j + 1 < gp.j1) continue;
                pt.mark(kPfCombine, cs);
                moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                                d_u_w + gp.r0, gp.nu, lb.acc, cs);
                ++lm_groups;
                ++lm_groups_f16;
                ++gi;
                core::progress_beat();
                continue;
            }
            if (fz_l) {   // P4-SMALL: the group's experts where they are; its two products and SwiGLU in one launch pair at its last entry
                fz_blob[q] = blob_dev;
                if (j == last_ent[u] && stage_of[u] >= 0) fz_rel[fz_nrel++] = stage_of[u];
                if (j + 1 < gp.j1) continue;
                const int ngx = (int) (gp.j1 - gp.j0);
                pt.mark(kPfGemmGU, cs);
                fused::group_bounds(d_bounds + gp.b_at, ngx, m.GU, cs);
                fused::Batch fb;
                fb.e0 = 0;
                fb.e1 = ngx;
                for (int i = 0; i < ngx; ++i) fb.blob[i] = fz_blob[i];
                fused::want_dm_f16(false);
                fused::p1a_input(lb.mixed_h, m.H_bytes);
                if (lm_fp4) fp4_tc::experts(fb, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                else fused::experts_native(fb, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                fused::p1a_input(nullptr, 0);
                for (int i = 0; i < fz_nrel; ++i) {   // the group's staged blobs are read: their slots are free
                    cudaEventRecord(m.used[fz_rel[i]], cs);
                    m.used_of[fz_rel[i]] = fz_rel[i];
                }
                fz_nrel = 0;
                pt.mark(kPfCombine, cs);
                moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0, d_u_w + gp.r0, gp.nu, lb.acc, cs);
                ++lm_groups;
                ++lm_groups_fz;
                ++gi;
                core::progress_beat();
                continue;
            }
            if (group_lm) {
                gg.blob[q] = blob_dev;
                gg.n = (int) q + 1;
                if (stage_of[u] >= 0) {
                    gg_wait = stage_of[u];
                    if (j == last_ent[u]) {
                        gg_slots[gg_nslots++] = stage_of[u];
                    }
                }
                if (j + 1 < gp.j1) continue;
                const auto& f = lay.fmt[(size_t) l];
                if (gg_wait >= 0) {
                    pt.mark(kPfWaitCopy, cs);
                    cudaStreamWaitEvent(cs, m.copied[gg_wait], 0);
                }
                pt.mark(kPfDequant, cs);
                if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                              m.grp_d, mmq_db, cs, 0, nullptr, MMQ_TAIL)) {
                    for (int i = gg.first; i < gg.n; ++i) {
                        const uint8_t* b = gg.blob[i];
                        mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                           m.grp_gu + (size_t) i * mmq_gub, m.grp_d + (size_t) i * mmq_db, cs,
                                           nullptr, nullptr, i + 1 == gg.n ? MMQ_TAIL : 0);
                    }
                }
                if (gg_nslots > 0) {
                    const int rel = gg_slots[gg_nslots - 1];
                    cudaEventRecord(m.used[rel], cs);
                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                    pending -= (size_t) gg_nslots;
                }
                gg = mmq::GatherGroup{};
                gg_nslots = 0;
                gg_wait = -1;
            } else {
                pt.mark(kPfDequant, cs);
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off, mmq_db,
                                       m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
                } else {
                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
                }
                if (j == last_ent[u] && stage_of[u] >= 0) {   // the blob is read: its ring slot is free
                    cudaEventRecord(m.used[stage_of[u]], cs);
                    m.used_of[stage_of[u]] = stage_of[u];
                    --pending;
                }
                if (j + 1 < gp.j1) continue;
                cudaMemsetAsync(m.grp_gu + (size_t) (gp.j1 - gp.j0) * mmq_gub, 0, MMQ_TAIL, cs);
                cudaMemsetAsync(m.grp_d + (size_t) (gp.j1 - gp.j0) * mmq_db, 0, MMQ_TAIL, cs);
            }
            // ---- the group's products over all of its rows of the super-chunk, then the rows added per token
            const int ngx = (int) (gp.j1 - gp.j0);
            pt.mark(kPfGemmGU, cs);
            mmq::quantize(lb.mixed, d_row_tok + gp.r0, m.Xq, mmq_gt, N, N, gp.nr, cs);
            mmq::Product gu;
            gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
            gu.n = ngx; gu.xq = m.Xq; gu.bounds = d_bounds + gp.b_at; gu.ids = m.ids_identity;
            gu.total_rows = gp.nr; gu.max_rows = gp.maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
            m.mmq_ctx->run(gu, cs);
            mmq::swiglu(m.GU, m.H, gp.nr, kFF, !lay.native, cs);
            pt.mark(kPfGemmD, cs);
            mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, kFF, kFF, gp.nr, cs);
            mmq::Product dn;
            dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
            dn.n = ngx; dn.xq = m.Hq; dn.bounds = d_bounds + gp.b_at; dn.ids = m.ids_identity;
            dn.total_rows = gp.nr; dn.max_rows = gp.maxr; dn.dst = m.Dm; dn.ld_dst = N;
            m.mmq_ctx->run(dn, cs);
            pt.mark(kPfCombine, cs);
            moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                                             d_u_w + gp.r0, gp.nu, lb.acc, cs);
            ++lm_groups;
            ++gi;
            core::progress_beat();
        }
        ms_experts += ms_since(th0);
        return true;
    };

#if defined(STRATA_HAVE_DFLASH2)
    // DFlash2 prompt taps (DF-08): one prompt, one stage (lm_prepare declined the rest).  A layer's completed output is the rows after the
    // hyper-connection write of its FFN half, which this walk does when the NEXT layer starts (or in the final pass for the last one);
    // each sub-chunk's tapped rows (positions >= tap_first_) go to their place in the staging, and the super-chunk's rows are handed to
    // on_taps, in position order, once all its layers are done
    std::vector<int> tap_slot;
    const auto tap_style = tap_block_ ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    const std::vector<int> tap_lm = core::tap_plan::stage_layers(tap_layers_, tap_style, (int) LB, (int) LE, (int) L);
    const bool tap_on = !tap_lm.empty() && on_taps && segs.size() == 1 && LB == 0 && LE == L && tap_cap_ > 0;
    if (tap_on) {
        if (tap_dev_ == nullptr &&
            cudaMalloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_lm.size() * (size_t) g.n_embd * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_lm.size(); ++i) tap_slot[(size_t) tap_lm[i]] = (int) i;
    } else if (!tap_layers_.empty()) {
        err = "prefill (layer-major): the DFlash2 taps are not supported for this read";
        return false;
    }
#endif
    for (size_t sci = 0; sci < supers.size(); ++sci) {
        const std::vector<LmSub>& subs = supers[sci];
        int64_t Sn = 0;
        for (const LmSub& sb : subs) Sn = std::max(Sn, sb.t0 + sb.T);
#if defined(STRATA_HAVE_DFLASH2)
        // the super-chunk's tapped rows: those at positions >= tap_first_ (the super-chunk's row r is position segs[0].pos0 + subs[0].c0 + r)
        const int64_t super_pos = segs[0].pos0 + subs[0].c0;
        const int64_t tap_s0 = tap_on ? std::min<int64_t>(Sn, std::max<int64_t>(0, tap_first_ - super_pos)) : Sn;   // first tapped row
        const int64_t tap_super_rows = Sn - tap_s0;
        if (tap_on && tap_super_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the super-chunk's tapped rows"; return false; }
#endif
        const int64_t nc = (int64_t) subs.size();
        int64_t last_seg0 = -1;
        for (int64_t c = 0; c < nc; ++c) if (subs[(size_t) c].seg == 0) last_seg0 = c;
        ++lm_supers;
        lm_mid_ = true;
        for (int64_t l = LB; l <= LE; ++l) {
            const auto ta = Clock::now();
            if (l < LE && !lm_prefetch(l)) return false;
            // host mode: sub-chunk c's rows go up on the copy stream into buffer c % 2 (issued one sub-chunk ahead)
            auto r_buf = [&](int64_t c) { return (c & 1) ? lb.R2 : R_chunk; };
            auto issue_up = [&](int64_t c) {
                const int64_t TT = subs[(size_t) c].T;
                cudaMemcpyAsync(r_buf(c), lb.R_host + (size_t) subs[(size_t) c].t0 * D, (size_t) TT * D * 4, cudaMemcpyHostToDevice,
                                m.copy);
                cudaEventRecord(lb.ev_in[c & 1], m.copy);
            };
            if (!lb.r_dev && l > 0) issue_up(0);
            int64_t qsa_index = 0, gdn_index = 0;
            for (int64_t i = 0; i < std::min(l, L); ++i) (core::is_qsa_layer(g, i) ? qsa_index : gdn_index) += 1;
            const int64_t qsa_index0 = qsa_index, gdn_index0 = gdn_index;
            for (int64_t c = 0; c < nc; ++c) {
                if (should_stop && should_stop()) { err = "cancelled"; return false; }
                core::progress_beat();
                const LmSub& sub = subs[(size_t) c];
                const Seg& sgm = segs[(size_t) sub.seg];
                const int64_t* const tokens = sgm.tokens;
                ssp = ss_of((size_t) sub.seg);
                core::progress_at("reading the prompt (layer-major): layer", l, sgm.pos0 + sub.c0);
                qsa_index = qsa_index0;
                gdn_index = gdn_index0;
                const int64_t c0 = sub.c0;                 // in this prompt's tokens
                const int64_t T = sub.T, p0 = sgm.pos0 + c0;
                const int64_t t0 = sub.t0;                 // in the super-chunk
                const int64_t gi = flat_base[sci] + c;     // in the whole run
                m.R = lb.r_dev ? lb.R + t0 * D : r_buf(c);
                if (!lb.r_dev) {
                    if (l > 0) {
                        if (c + 1 < nc) issue_up(c + 1);
                        cudaStreamWaitEvent(cs, lb.ev_in[c & 1], 0);
                    } else {
                        cudaStreamWaitEvent(cs, lb.ev_out[c & 1], 0);   // its last download (sub-chunk c - 2) is done
                    }
                }
                m.mixed = lb.mixed + t0 * N;
                m.mixed_h = lb.mixed_h + t0 * N;   // the FFN half's FP16 rows stay for the layer's FP16 expert pass
                m.inj = lb.inj + t0 * HC;
                float* const acc = lb.acc + t0 * N;
                if (l == 0) {
                    // ---- embeddings, broadcast to the four streams (run_impl's C-4 batched gather, else per token)
                    pt.mark(kPfStart, cs);
                    bool batched = m.tok_dev != nullptr;
                    const core::NativeEmbed* nemb = core::native_embed();
                    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
                    if (batched && nemb == nullptr &&
                        (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                         (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
                        batched = false;
                    for (int64_t t = 0; batched && t < T; ++t) {
                        const int64_t tok = tokens[c0 + t];
                        if (tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
                        else m.tok_host[(size_t) t] = (int32_t) tok;
                    }
                    if (batched) {
                        if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {
                            err = "prefill: the token id upload failed";
                            return false;
                        }
                        if (nemb) {
                            nemb->gather_dev(m.tok_dev, T, m.emb, cs);
                        } else {
                            const auto* codes = (const uint8_t*) wemb->data;
                            const auto* scales = (const float*) (codes + wemb->codes_bytes);
                            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                                   : nullptr;
                            strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                                  wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, cs);
                        }
                    }
                    for (int64_t t = 0; !batched && t < T; ++t)
                        if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, cs, err)) return false;
                    gr_broadcast(m.emb, m.R, T, cs);
                    if (ple_on && !ple_next.valid())
                        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, gi, b = ple_buf] {
                            strata::aux_cpus::pin_current_thread();
                            return ple_gather(gi, b, ple_next_err);
                        });
                    {
                        std::array<int32_t, 2>& pvv = prevs[(size_t) sub.seg];
                        for (int64_t t = 0; t < T; ++t) { pvv[0] = pvv[1]; pvv[1] = (int32_t) tokens[c0 + t]; }
                    }
                } else if (l > LB) {   // (a later stage's first layer: the stage before wrote layer LB - 1)
                    // the previous layer's experts: the hyper-connection write of its FFN half
                    gr_write(m.R, acc, m.inj, HC, T, cs);
                    if (strata::kernels::cvec().covers(l - 1))
                        strata::kernels::cvec_apply(m.R, l - 1, T, D, nullptr, 0, nullptr, 0, false, cs);
#if defined(STRATA_HAVE_DFLASH2)
                    if (tap_on && !tap_block_ && tap_slot[(size_t) (l - 1)] >= 0) {   // layer l - 1 is complete: its tapped rows of this sub-chunk, mean of the streams
                        const int64_t lo = std::min<int64_t>(T, std::max<int64_t>(0, tap_s0 - t0));
                        if (lo < T)
                            strata::kernels::df2_tap_rows(m.R + lo * D,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * tap_lm.size() * (size_t) N + (size_t) tap_slot[(size_t) (l - 1)] * (size_t) N,
                                                          (int64_t) tap_lm.size() * N, N, (int) HC, (int) (T - lo), cs);
                    }
#endif
                }
                if (l == LE && next_ != nullptr) {
                    // ---- a layer split: this sub-chunk's rows into the next stage's R_host (on the copy stream, as
                    // the per-layer download) once the next stage has finished the previous super-chunk
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (c == 0 && next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
                    cudaEventRecord(lb.ev_done[c & 1], cs);
                    cudaStreamWaitEvent(m.copy, lb.ev_done[c & 1], 0);
                    if (cudaMemcpyAsync(next_->impl_->lm.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4,
                                        cudaMemcpyDeviceToHost, m.copy) != cudaSuccess) {
                        err = "prefill (layer-major): the layer split's hand-off failed";
                        return false;
                    }
                    cudaEventRecord(lb.ev_out[c & 1], m.copy);
                    continue;
                }
                if (l == LE) {
                    // ---- the final rows of this sub-chunk: reported in order, as run_impl's chunks are
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R")) {   // debug: run_impl's dump format
                        cudaStreamSynchronize(cs);
                        if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                            std::vector<float> row((size_t) D);
                            for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                                cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                                const int64_t pos = p0 + t;
                                std::fwrite(&pos, sizeof pos, 1, f);
                                std::fwrite(row.data(), 4, row.size(), f);
                            }
                            std::fclose(f);
                        }
                    }
                    if (on_chunk || on_stage_chunk) {
                        if (cudaStreamSynchronize(cs) != cudaSuccess) {
                            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                        lm_mid_ = c != last_seg0 && last_seg0 >= 0;
                        if (sub.seg == 0) {   // (the reports are the first prompt's; the others only fill their sessions)
                            if (on_stage_chunk && !lm_mid_ && !on_stage_chunk(p0 + T, err)) return false;
                            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
                        }
                    }
                    continue;
                }
                const core::LayerView v(*m.wt, l);
                if (l == 1 && ple_on && !ple_land(gi, T)) return false;
                // ---- the PLE block at layer 1 (run_impl's, batched or token by token)
                if (l == 1 && ple_on && ple_batch) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    const strata::kernels::PleWeights& pw = m.ss->ple.w;
                    constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                    const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                    const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                    for (int64_t s0 = 0; s0 < T; s0 += SB) {
                        const int64_t nb = std::min(SB, T - s0);
                        uint8_t* q = m.region;
                        auto carve_f = [&](size_t nn) { float* p = (float*) q; q += (nn * 4 + 255) & ~(size_t) 255; return p; };
                        float* key = carve_f((size_t) nb * HD);
                        float* qn = carve_f((size_t) nb * HD);
                        float* gated = carve_f((size_t) nb * HD);
                        float* val = carve_f((size_t) nb * N);
                        float* gate = carve_f((size_t) nb * 4);
                        uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                        uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                        const float* emb = m.ple_emb + s0 * N;
                        if (pw.key_bf16 != nullptr) {
                            to_bf16(emb, e16, nb * N, cs, e16_lo);
                            m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                            if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                        } else {
                            to_f16(emb, e16, nb * N, cs);
                            m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                            to_bf16(emb, e16, nb * N, cs, e16_lo);
                        }
                        m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                        try {
                            strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ssp->ple_hist, pw, qn, gated,
                                                                      gate, (int) nb, cs);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    }
                    stats_.ms_ple += ms_since(tp);
                } else if (l == 1 && ple_on) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    for (int64_t t = 0; t < T; ++t) {
                        strata::kernels::PleOut po;
                        po.normalized = m.ple_norm;
                        po.result = m.R + t * D;
                        try {
                            strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ssp->ple_hist, m.ss->ple.w, po,
                                                       m.ss->ple.scratch, cs);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                        strata::kernels::ple_history_advance(ssp->ple_hist, m.ple_norm, cs);
                    }
                    stats_.ms_ple += ms_since(tp);
                }
                if (core::is_qsa_layer(g, l)) {   // the QSA step records of this sub-chunk's positions
                    for (int64_t t = 0; t < T; ++t)
                        strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
                    // the host table is rewritten by the next QSA sub-chunk: its upload has read it by then (#1996: from a
                    // pinned slot)
                    if (m.up_ring.h2d(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount * 4, cs) !=
                        cudaSuccess) {
                        err = "prefill: the QSA step records' upload failed";
                        return false;
                    }
                }
                bool normed = false;
                for (int half = 0; half < 2; ++half) {
                    // ---- the hyper-connection read of this half (run_impl's)
                    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                    const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                      su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                    const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                          *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                    if (!wn || !wd || !wu || !wi) return false;
                    // STRATA_HC_Q8 without a bf16 copy (0.2.2's run_impl): this path's GEMMs read bf16, so the matrices
                    // are dequantized per half
                    core::WeightRef wd_q8, wu_q8;
                    if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                        wd_q8 = *wd; wu_q8 = *wu;
                        wd_q8.data = core::NativeDense::hc_bf16_view(*wd, cs, 0, 0);
                        wu_q8.data = core::NativeDense::hc_bf16_view(*wu, cs, 1, 0);
                        if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                        wd = &wd_q8; wu = &wu_q8;
                    }
                    // the stream is not optional: under STRATA_HC_REQ8 bf16_proj expands the int8 codes into one static
                    // scratch per call site, on the stream it is given.  Omitted, the GEMMs below read it out of order.
                    pt.mark(kPfHc, cs);
                    if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, cs, m.xn16_lo);
                    else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, cs, m.xn16_lo);
                    normed = false;
                    if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, 0, cs)) return false;
                    gr_silu(m.lo, m.lo16, T, cs, m.lo16_lo);
                    m.gemm.arm_raw_f16(!m.lo16_lo);
                    if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, cs)) return false;
                    const bool gated_f16 = m.gemm.take_raw_f16();
                    if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, 0, cs)) return false;
                    if (gr_unfused()) gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo, gated_f16);
                    else gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, cs, m.mixed_h,
                                  m.mixed_bf_lo, gated_f16);
                    if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                        core::NativeDense::hc_bf16_release(cs, 0, 0);
                        core::NativeDense::hc_bf16_release(cs, 1, 0);
                    }
#if defined(STRATA_HAVE_DFLASH2)
                    if (tap_on && tap_block_ && half == 0 && tap_slot[(size_t) l] >= 0) {
                        const int64_t lo = std::min<int64_t>(T, std::max<int64_t>(0, tap_s0 - t0));
                        if (lo < T)
                            strata::kernels::df2_tap_rows(m.mixed + lo * N,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * tap_lm.size() * (size_t) N + (size_t) tap_slot[(size_t) l] * (size_t) N,
                                                          (int64_t) tap_lm.size() * N, N, 1, (int) (T - lo), cs);
                    }
#endif
                    if (half == 0 && !core::is_qsa_layer(g, l)) {
                        // ======================= GDN (run_impl's, defined in prefill_attn.cpp) =======================
                        if (!m.run_gdn_layer_lm({g, ssp, v, pt, cs, gdn_index, gdn_floats, T}, err)) return false;
                        ++gdn_index;
                    } else if (half == 0) {
                        // ======================= QSA (run_impl's, defined in prefill_attn.cpp) =======================
                        if (!m.run_qsa_layer_lm({ssp, s, v, pt, cs, qsa_index, p0, T}, err)) return false;
                        ++qsa_index;
                    } else {
                        // ======================= the FFN half: router + shared expert now, the experts later =========
                        const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                              *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                              *wsg = need(v, "ffn_gate_shexp.weight", err),
                                              *wsu = need(v, "ffn_up_shexp.weight", err),
                                              *wsd = need(v, "ffn_down_shexp.weight", err);
                        if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                        pt.mark(kPfRouter, cs);
                        if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                        route(m.logits, lb.ids + t0 * K, lb.w + t0 * K, T, m.g->n_expert, cs);
                        // m4 capture (#4): lm_run has its OWN route() - the layer-major path
                        // would otherwise write zero capture chunks. Same contract as run_impl's
                        // hook; shadowed when out-of-band (fork_ never enters lm_run anyway).
                        if (on_router_layer) {
                            if (!on_router_layer(l, m.mixed, m.logits, m.ids, T, m.g->n_embd, m.g->n_expert, m.g->n_expert_used, cs, err))
                                return false;
                        }
                        m.gemm.arm_raw_f16();
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                        const bool sg_f16 = m.gemm.take_raw_f16();
                        m.gemm.arm_raw_f16();
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                        const bool su_f16 = m.gemm.take_raw_f16();
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, cs, sg_f16, su_f16);
                        m.gemm.arm_raw_f16();
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        const bool shared_f16 = m.gemm.take_raw_f16();
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        moe_shared_init(m.shared, m.sg, acc, T, cs, shared_f16);
                        break;   // the FFN half's write waits for the experts (the next layer, or the final pass)
                    }
                    // ---- the attention half's write, fused with the FFN half's norm (run_impl's F-2)
                    const core::WeightRef* wnn = nullptr;
                    if (!gr_unfused()) {
                        wnn = need(v, "hc_ffn_norm.weight", err);
                        if (!wnn) return false;
                    }
                    if (wnn) {
                        gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, cs,
                                         m.xn16_lo);
                        normed = true;
                    } else {
                        gr_write(m.R, m.bo, m.inj, HC, T, cs);
                    }
                }
                if (!lb.r_dev) {   // down on the copy stream once this sub-chunk's work is done
                    cudaEventRecord(lb.ev_done[c & 1], cs);
                    cudaStreamWaitEvent(m.copy, lb.ev_done[c & 1], 0);
                    if (cudaMemcpyAsync(lb.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost,
                                        m.copy) != cudaSuccess) {
                        err = "prefill (layer-major): the residual rows' download failed";
                        return false;
                    }
                    cudaEventRecord(lb.ev_out[c & 1], m.copy);
                }
            }
            ms_attn += ms_since(ta);
            if (l == LE) break;
            if (!lm_experts(l, Sn)) return false;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (tap_on && tap_super_rows > 0) {   // every layer of the super-chunk is done: its tapped rows, in position order (DF-08)
            if (cudaStreamSynchronize(cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
            if (!on_taps(tap_dev_, tap_super_rows, super_pos + tap_s0, err)) return false;
        }
#endif
        if (next_ != nullptr) {   // the super-chunk's rows are in the next stage's R_host: it reads them on a thread
            if (cudaStreamSynchronize(cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
                err = std::string("prefill (layer-major): the layer split's hand-off: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (on_stage_chunk && last_seg0 >= 0 &&
                !on_stage_chunk(segs[0].pos0 + subs[(size_t) last_seg0].c0 + subs[(size_t) last_seg0].T, err))
                return false;
            next_err_.clear();
            next_run_ = std::async(std::launch::async, [this, segs_c = std::make_shared<std::vector<Seg>>(segs), depth,
                                                        sp_super = std::make_shared<std::vector<LmSub>>(supers[sci])] {
                strata::aux_cpus::pin_current_thread();
                return next_->lm_run(*segs_c, depth + 1, sp_super.get(), next_err_);
            });
        }
    }
    lm_mid_ = false;
    for (size_t i = 0; i < segs.size(); ++i) {
        ss_of(i)->ple_prev[0] = prevs[i][0];
        ss_of(i)->ple_prev[1] = prevs[i][1];
    }
    if (ple_next.valid()) ple_next.wait();
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    stats_.ms_total += ms_since(t_start);
    std::fprintf(stderr, "strata prefill: layer-major (layers %lld..%lld): %lld tokens in %lld super-chunk(s) of up to %lld (R in %s, %lld MiB VRAM free before), "
                         "%lld expert blobs streamed (%.1f MB), %lld resident, %lld expert groups (%lld on the FP16 path, %lld fused); %.0f ms (host: "
                         "enqueueing the attention halves %.0f, the experts %.0f: waiting for the attention halves "
                         "%.0f, the routing tables %.0f)\n",
                 (long long) LB, (long long) LE, (long long) n, (long long) lm_supers, (long long) S,
                 lb.r_dev ? "VRAM" : "pinned RAM", (long long) lb.free_mib,
                 (long long) lm_streamed, (double) lm_bytes / 1e6, (long long) lm_resident, (long long) lm_groups,
                 (long long) lm_groups_f16, (long long) lm_groups_fz, ms_since(t_start), ms_attn, ms_experts, ms_wait_a, ms_host_tables);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double x : pt.ms) total += x;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing (layer-major): %lld tokens, GPU timeline %.0f ms:%s\n",
                     (long long) n, total, line.c_str());
    }
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::reserve_uploads(int64_t T) {
    bool ok = true;
    if (impl_ != nullptr && T > 0) {
        Impl& m = *impl_;
        const core::OnDevice on_device(m.device);   // (the ring is the device's that is current at its first use)
        // a text chunk's largest pageable uploads through the ring: the routing tables (and their ids down, T x K
        // each); the PLE rows when they could not be pinned (T x N).  A picture's rows are not covered.
        size_t bytes = (size_t) (T * K) * sizeof(int32_t);
        if (!m.ple_pageable[0].empty() || !m.ple_pageable[1].empty())
            bytes = std::max(bytes, (size_t) (T * N) * sizeof(float));
        ok = m.up_ring.reserve(bytes);
    }
    if (next_ != nullptr) ok = next_->reserve_uploads(T) && ok;
    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void) strata::kernels::qsa_two_pass_on();   // HIP: a set STRATA_SELECT_TWO_PASS says once it is not used
#endif
#if defined(STRATA_GPU_METAL)
    static strata::kernels::two_pass::RequestStatus tp_status(std::getenv("STRATA_SELECT_TWO_PASS"));
    (void) tp_status.on("Metal");
    {
        const auto t0 = std::chrono::steady_clock::now();
        // DFlash2: the window writes the taps of the prompt rows at positions >= tap_first_ and hands them to on_taps after each chunk
        const bool taps = !tap_layers_.empty() && on_taps;
        if (taps && !strata::metal_engine::prompt_taps(tap_layers_, tap_first_, on_taps, err)) return false;
        const bool ok = strata::metal_engine::prompt_run(tokens, n, pos0, embd_rows, on_chunk, err);
        if (taps) {
            std::string off_err;
            strata::metal_engine::prompt_taps(tap_layers_, 0, {}, off_err);   // no callback after the prompt
        }
        stats_.tokens += n;
        stats_.chunks += 1;
        stats_.ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
#endif
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    constexpr bool lm_hip = true;
#else
    constexpr bool lm_hip = false;
#endif
    // layer-major prefill: STRATA_PREFILL_LAYER_MAJOR=1 / 0 win; unset, it is off everywhere (sm120_series.hpp prefill_layer_major_default: a layer split
    // reads 32K prompts 37-55% sooner chunk-major, owner's yes 2026-11-02; the single-card small-cache rule sets the variable itself)
    if (hand_in_ == nullptr && impl_ && !strata::kernels::loop_adapter().loaded() &&
        strata::prefill_layer_major_resolve(lm_env_text(), lm_hip, stage_count(), strata::qwen_defaults_026())) {
        const bool by_default = !lm_env_explicit();
        for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_by_default_ = by_default;
        std::string why;
        if (by_default) {
            static bool noted = false;
            if (!noted) {
                noted = true;
                std::fprintf(stderr, "strata prefill: layer-major prefill is on for this layer split (each layer's experts are read once per "
                                     "super-chunk of up to %lld tokens, not once per chunk; STRATA_PREFILL_LAYER_MAJOR=0 or STRATA_DEFAULTS=026 "
                                     "turns it off)\n", (long long) kLmDefaultOnTokens);
            }
        }
        // prompts the walk turned down in a row, whatever the reason (the free MiB, and on a layer split the stage, change
        // from prompt to prompt): every 16th says so, so a log read later shows the walk stayed off for every long prompt,
        // not only the first; a short prompt is not counted, and a prompt the walk reads starts the count over
        static int64_t off_in_row = 0;
        if (lm_prepare_chain(n, why) > 0) {
            off_in_row = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            // STRATA_SELECT_TWO_PASS is in run_impl's selection only, not in this walk: say so once
            static strata::kernels::two_pass::RequestStatus tp_status(std::getenv("STRATA_SELECT_TWO_PASS"));
            (void) tp_status.on("the layer-major prompt path");
#endif
            bool ok = run_layer_major(tokens, n, pos0, err);
            std::string drain_err;   // a layer split: the later stages' last super-chunk
            if (!drain_pipeline(drain_err) && ok) {
                ok = false;
                err = drain_err;
            }
            for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_mid_ = false;
            lm_release_chain();
            return ok;
        }
        static std::string said;   // once per reason (a short prompt is the common one; not worth a line when nobody asked for the walk)
        const bool is_short = why == "a short prompt";
        if (why != said && !(by_default && is_short)) {
            said = why;
            std::fprintf(stderr, "strata prefill: layer-major off for this prompt: %s\n", why.c_str());
        }
        if (!is_short && ++off_in_row % 16 == 0) {
            std::fprintf(stderr, "strata prefill: layer-major still off, %lld long prompts in a row (now: %s)\n",
                         (long long) off_in_row, why.c_str());
        }
    }
    const bool body_ok = run_impl(tokens, n, pos0, err);

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    // STRATA_MMQ_DIRECT=1 with STRATA_MMQ_DIRECT_LOG=1 (a check, not a default): each stage's totals so far - how many
    // resident experts its prompt MMQ read in their slots, of all its resident and streamed ones
    if (mmq::direct_mode() == 1) {
        static const bool log = [] { const char* v = std::getenv("STRATA_MMQ_DIRECT_LOG"); return v && std::atoi(v) != 0; }();
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "strata prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (STRATA_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}

}  // namespace strata::prefill
