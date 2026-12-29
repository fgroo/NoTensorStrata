// src/prefill/prefill_lm.cpp - layer-major prefill preparation, chain sizing, and env/table helpers.
// Peeled verbatim from src/prefill/prefill.cpp (P15-04); zero logic edits.
#include "prefill_internal.hpp"

#include "strata/core/expert_nibble.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/kva.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::prefill {

// ============================================================================================================
// Layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1).
//
// The default prompt path reads a chunk (here 512 tokens) through all 48 layers, so every chunk streams every routed
// expert of every layer to the GPU again - ~25-34 GB of expert blobs per chunk on Q2_0, which is what bounds a prompt
// on a small card (PCIe / NVMe).  This path reads a SUPER-CHUNK of S tokens layer by layer instead: for layer l it
// runs each sub-chunk's attention half, the FFN half's hyper-connection read, the router and the shared expert
// (in order, so the GDN / QSA / PLE state advance exactly as in the default path), parks what the experts need
// (the FFN input rows, the routing, the shared expert's part of the output) and then runs the layer's experts ONCE
// for all S tokens: each routed expert is staged once, its rows of every sub-chunk computed in one MMQ group, and
// the results added per token into the super-chunk's accumulator.  The FFN half's hyper-connection write of layer l
// runs at the start of the sub-chunk's layer l + 1 (or in the final pass).  Expert traffic drops by ~S / 512.
//
// The residual rows of the super-chunk live in VRAM when they fit (STRATA_PREFILL_LM_R=vram) or in pinned host
// memory, copied in and out per sub-chunk and layer (host).  Only the experts' sum differs from the default path:
// it is added per expert group in id order, not in the router's k order (FP32 rounding), and the MMQ products run on
// other row groupings.  on_chunk reports every sub-chunk in order from the final pass; while it reports one before
// the super-chunk's end, layer_major_mid() is true (the session state is the super-chunk's end: no checkpoint).
const char* lm_env_text() {   // STRATA_PREFILL_LAYER_MAJOR as set (nullptr: unset); the rule for unset is strata::prefill_layer_major_default
    static const char* const e = std::getenv("STRATA_PREFILL_LAYER_MAJOR");
    return e;
}
bool lm_env_explicit() { const char* e = lm_env_text(); return e != nullptr && e[0] != '\0'; }

bool lm_force_env() {   // STRATA_PREFILL_LM_FORCE=1 (research): the layer-major walk even for a prompt under two chunks (the identity reference of a multi-prompt read)
    static const bool v = [] { const char* e = std::getenv("STRATA_PREFILL_LM_FORCE"); return e != nullptr && e[0] == '1'; }();
    return v;
}

bool lm_even_env() {   // even super-chunks (STRATA_PREFILL_LM_EVEN=0: the largest that fits, then the rest)
    static const bool v = [] { const char* e = std::getenv("STRATA_PREFILL_LM_EVEN"); return !(e && e[0] == '0'); }();
    return v;
}

int64_t lm_tokens_env() {   // the super-chunk's target size (0: the default)
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PREFILL_LM_TOKENS"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
int lm_r_env() {            // 0 auto, 1 vram, 2 host
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_LM_R");
        if (!e) return 0;
        const std::string s(e);
        return s == "vram" ? 1 : s == "host" ? 2 : 0;
    }();
    return v;
}
// VRAM left free while a prompt runs (the verify windows, the driver): 96 MiB when STRATA_PREFILL_LAYER_MAJOR=1 asked for the walk, 512 MiB when
// it is on by default (a user who set nothing gets the wider margin)
int64_t lm_margin_bytes(bool by_default) {
    static const int64_t explicit_v = [] {
        const char* e = std::getenv("STRATA_PREFILL_LM_MARGIN_MIB");
        return e ? (int64_t) std::atoll(e) << 20 : (int64_t) -1;
    }();
    return explicit_v >= 0 ? explicit_v : (int64_t) (by_default ? 512 : 96) << 20;
}
// the device tables of one layer, in int32s: row_tok (rows) | bounds (2 E) | u_tok (rows) | u_off (rows + E) |
// u_rows (rows) | u_w (rows), E = the most entries a layer can split into
int64_t lm_entries_max(int64_t rows, int64_t G) { return NE + rows / std::max<int64_t>(G, 1) + 2; }
int64_t lm_table_ints(int64_t rows, int64_t G) { return 5 * rows + 3 * lm_entries_max(rows, G); }
// The walk's groups of layer l on the fused int8 kernels (P4-SMALL): one launch pair per gathered group (fused::group_bounds from the group's
// bounds, experts_native on the experts where they are, the rows' tokens from row_tok) in place of MMQ's quantize, gate/up, SwiGLU,
// quantize and down.  A native layer MMQ takes in the walk, whose formats the kernels cover on this device (native_supported: the card
// rule and the formats), not a Hadamard-folded or NVFP4 one (lm_prepare declines those anyway).  The walk's MMQ buffers hold what it
// needs: the tables in GU, the int8 H in H, the down rows in Dm; the per-token int8 rows are the super-chunk's own (LmBufs::xa).  CUDA
// (the HIP walk is opt-in and not measured with it); not with STRATA_PF_GROUP_SCRATCH's one-group GU / H.
bool lm_fused_layer(int64_t l, bool group_scratch) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void) l; (void) group_scratch;
    return false;
#else
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    const MmqPlan& mp = mmq_plan();
    // (a build without MMQ has no layer on MMQ: the layers the fused kernels cover are the plan's `fo` ones, which this walk takes the same way; a build with MMQ keeps
    // its `fo` layers on the FP16 path in the walk as before)
    if (group_scratch || !lay.native || l < 0 || l >= (int64_t) mp.layer.size() || l >= (int64_t) lay.fmt.size()) return false;
    if (!mp.layer[(size_t) l] && !(!mmq::built() && mp.any && mp.fo[(size_t) l])) return false;
    const auto& f = lay.fmt[(size_t) l];
    if (f.had_gu || f.had_d || f.tail_off) return false;
    return fused::native_supported(f.gu_type, f.d_type);
#endif
}

void Prefill::lm_release() {
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    if (m.lm.dev) {
        cudaStreamSynchronize(m.cs);
        cudaFree(m.lm.dev);
    }
    m.lm.dev = nullptr;
    m.lm.mixed = m.lm.acc = m.lm.inj = m.lm.R = m.lm.w = m.lm.R2 = nullptr;
    m.lm.mixed_h = nullptr;
    m.lm.xa = nullptr;
    m.lm.ids = m.lm.tab = nullptr;
    m.lm.S = 0;
}

int64_t Prefill::lm_prepare(int64_t n, std::string& why, int64_t cap) {
    Impl& m = *impl_;
    if (m.g == nullptr) { why = "not initialized"; return 0; }
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    // only NVIDIA CUDA has run this path by default; on an AMD build the prompt stays on the chunk-major path unless
    // STRATA_LM_HIP=1 (opt-in, PAR-A 2026-10-30: gfx1201 is being qualified)
    {
        static const bool lm_hip = [] { const char* v = std::getenv("STRATA_LM_HIP"); return v != nullptr && v[0] == '1'; }();
        if (!lm_hip) {
            why = "layer-major prefill has only been run on NVIDIA CUDA";
            return 0;
        }
    }
#endif
    const core::ModelGeometry& g = *m.g;
    const core::OnDevice on_device(m.device);   // a layer split's later stage is sized on its own GPU
    // layer split (2026-10-24): each stage runs its own layers layer-major over the same super-chunk and hands the
    // super-chunk's rows to the next one (lm_prepare_chain); the peer GPU's expert share and the stage helper have
    // no layer-major form
    const bool split = stage_lb_ != 0 || stage_le_ != g.n_layers || next_ != nullptr;
    if (hand_in_ != nullptr) { why = "a layer split's chunk hand-off is in use"; return 0; }
    if (m.pp || helper_ != nullptr || core::peer_portable()) { why = "a peer GPU"; return 0; }
    // the PLE block (layer 1) reads the token history: on a split it runs in a first stage that holds layers 0 and 1
    // (a later stage never reaches it)
    if (split && m.ss->ple.ready() && stage_lb_ <= 1 && !(stage_lb_ == 0 && stage_le_ >= 2)) {
        why = "a layer split whose PLE layer is not in the first stage";
        return 0;
    }
    // the EFFECTIVE rows (m4a: an out-of-band tick may carry excursion image rows while the
    // serve's request rows are shadowed — the raw member would miss them, BRIEF-23 HIGH-1b)
    if (effective_embd_rows() != nullptr) { why = "an image prompt"; return 0; }
    // features of run_impl this walk does not carry: KVA's approximate late layers (a prompt that wants them takes the chunk-major path, which has it).
    // The DFlash2 drafter's prompt taps it carries for one stage and one prompt (DF-08: lm_run taps a layer's completed output when the next layer starts)
    if (!tap_layers_.empty() && (split || !on_taps || tap_cap_ <= 0)) { why = "the DFlash2 drafter's prompt taps on a layer split"; return 0; }
    if (kva_config().on) { why = "STRATA_KVA is on"; return 0; }
    if (stop_at_chunk) { why = "a batch read that yields at chunk boundaries"; return 0; }
    if (force_chunk_ > 0) { why = "a --prefill-pipe plan sets the chunks of this read"; return 0; }   // (left set for run_impl)
#if STRATA_EXPERT_NIBBLE_BUILT   // the 4-bit expert slots (STRATA_EXPERT_NIBBLE) are gathered for MMQ only by run_impl
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (core::nibble::layer(l).on) { why = "STRATA_EXPERT_NIBBLE (the experts are 4-bit slots)"; return 0; }
#endif
    // run_impl's debug hooks on the routing and the rows have no layer-major form
    if (std::getenv("STRATA_DBG_FEAT") || std::getenv("STRATA_DBG_ROUTE_OVERRIDE") || std::getenv("STRATA_PREFILL_DUMP_R_ALL")) {
        why = "a routing or row debug dump";
        return 0;
    }
    const MmqPlan& mp = mmq_plan();
    if ((int64_t) mp.layer.size() < g.n_layers) { why = "the expert plan has fewer layers than the model"; return 0; }
    // each layer's experts on MMQ, or (port, 2026-10-24) on run_impl's FP16 path; the buffers each one needs
    int64_t n_mmq = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) n_mmq += mp.layer[(size_t) l] ? 1 : 0;
    if (n_mmq > 0 && (!m.grp_gu || !m.grp_d || !m.Xq || !m.H || !m.Hq)) { why = "the MMQ buffers are missing"; return 0; }
    if (n_mmq < g.n_layers) {
        bool dq_ok = true;
        for (int i = 0; i < DQ; ++i) dq_ok = dq_ok && m.dq_gu[i] && m.dq_d[i];
        if (!m.Xs || !m.Hh || !dq_ok) { why = "the FP16 expert path's buffers are missing"; return 0; }
    }
    // 0.2.2's expert formats this path's MMQ pass does not carry (port, 2026-10-24): APR's Hadamard-folded layers,
    // NVFP4's tails and w4a4 activations, and IQ1_M layers that only the WMMA tiles run
    {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (l < (int64_t) mp.wmma_only.size() && mp.wmma_only[(size_t) l]) { why = "a layer needs the WMMA tiles"; return 0; }
            if (!lay.native) continue;
            const auto& f = lay.fmt[(size_t) l];
            if (f.had_gu || f.had_d) { why = "an APR (Hadamard-folded) layer"; return 0; }
            if (f.tail_off || mmq::fp4_activations(f.gu_type)) { why = "an NVFP4 layer"; return 0; }
        }
    }
    if (m.fused_bufs) { why = "the fused expert layout"; return 0; }
    if (!m.GU || !m.Dm || (n_mmq > 0 && !m.ids_identity)) { why = "the MoE buffers are missing"; return 0; }
    // (an explicit STRATA_PREFILL_LM_TOKENS may be one chunk: the A/B against the default path, experts aside)
    const int64_t min_s = (lm_force_ || lm_force_env()) ? 1 : (lm_tokens_env() > 0 ? m.T : 2 * m.T);   // (lm_force_: run_multi - several prompts, however short)
    if (n < min_s) { why = "a short prompt"; return 0; }
    const int64_t want = lm_tokens_env() > 0 ? lm_tokens_env() : (lm_by_default_ ? kLmDefaultOnTokens : kLmDefaultTokens);
    int64_t S = std::max<int64_t>(min_s, want / m.T * m.T);
    S = std::min<int64_t>(S, (n + m.T - 1) / m.T * m.T);
    if (cap > 0) {
        if ((!lm_force_ && cap % m.T != 0) || cap < min_s) { why = "the layer split's stages read different chunks"; return 0; }
        S = std::min(S, cap);
    }
    // the MoE scratch caps a group's rows (STRATA_PF_GROUP_SCRATCH: GU/H/Hq hold group_cap rows, not T*K)
    const int64_t G = m.group_cap > 0 ? std::min(m.T * K, m.group_cap) : m.T * K;
    bool fz = false;   // a layer's groups run on the fused kernels: the super-chunk's int8 rows (LmBufs::xa)
    for (int64_t l = 0; l < g.n_layers && !fz; ++l) fz = lm_fused_layer(l, m.group_cap > 0);
    const auto dev_bytes = [&](int64_t s, bool r_dev) {
        const uint64_t per = (uint64_t) (2 * N + HC + 2 * K) * 4 + (uint64_t) N * 2 + (r_dev ? (uint64_t) D * 4 : 0);
        return (uint64_t) s * per + (uint64_t) lm_table_ints(s * K, G) * 4 + 4096 +
               (r_dev ? 0 : (uint64_t) m.T * D * 4 + 256) + (fz ? (uint64_t) fused::act_bytes(s, N) + 256 : 0);
    };
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const int64_t room = (int64_t) free_b - lm_margin_bytes(lm_by_default_);
    m.lm.free_mib = (int64_t) (free_b >> 20);
    auto fit = [&](bool r_dev) {   // the largest super-chunk (a multiple of the chunk) that fits `room`
        int64_t s = S;
        while (s >= min_s && (int64_t) dev_bytes(s, r_dev) > room) s -= m.T;
        return s >= min_s ? s : (int64_t) 0;
    };
    // a stage after the first: its rows arrive in R_host (the previous stage writes them there), so they stay there
    const int mode = stage_lb_ > 0 ? 2 : lm_r_env();
    bool r_dev = false;
    int64_t s_use = 0;
    if (mode == 1) { s_use = fit(true); r_dev = true; }
    else if (mode == 2) { s_use = fit(false); }
    else {   // auto: VRAM when the whole target fits there, else pinned host (the bigger super-chunk wins)
        const int64_t sv = fit(true);
        if (sv == S) { s_use = sv; r_dev = true; } else s_use = fit(false);
    }
    if (s_use <= 0) {
        // the need side too, so a user can see how far off it is and free that much (--vram-reserve-mib,
        // --vram-reserve-later-mib, a smaller --max-context): the smallest super-chunk fit() tried, in the cheaper of
        // the row placements this mode allows, plus the margin kept free
        const int64_t s_min = S - (S - min_s) / m.T * m.T;
        const int64_t margin = lm_margin_bytes(lm_by_default_);
        const int64_t need_mib = ((int64_t) dev_bytes(s_min, mode == 1) + margin + (1 << 20) - 1) >> 20;
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = -1; }
        why = "no VRAM for a super-chunk on CUDA" + std::to_string(dev) + " (" + std::to_string(free_b >> 20) +
              " MiB free; the smallest, " + std::to_string(s_min) + " tokens, needs " + std::to_string(need_mib) +
              " MiB with the " + std::to_string(margin >> 20) + " MiB margin)";
        return 0;
    }
    Impl::LmBufs& lb = m.lm;
    // pinned host: the routing's copy, the tables, and (host mode) the residual rows
    const size_t idsw = (size_t) (2 * s_use * K), tab = (size_t) lm_table_ints(s_use * K, G);
    auto host_grow = [](int32_t*& p, size_t& have, size_t want_n) -> bool {
        if (have >= want_n) return true;
        if (p) cudaFreeHost(p);
        p = nullptr;
        have = 0;
        if (cudaHostAlloc((void**) &p, want_n * 4, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); p = nullptr; return false; }
        have = want_n;
        return true;
    };
    if (!host_grow(lb.idsw_host, lb.idsw_host_n, idsw) || !host_grow(lb.tab_host, lb.tab_host_n, tab)) {
        why = "no pinned RAM for the routing tables"; return 0;
    }
    if (!r_dev) {
        int32_t* rh = (int32_t*) lb.R_host;
        if (!host_grow(rh, lb.R_host_n, (size_t) s_use * D)) { why = "no pinned RAM for the residual rows"; lb.R_host = nullptr; return 0; }
        lb.R_host = (float*) rh;
    }
    const uint64_t bytes = dev_bytes(s_use, r_dev);
    void* d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) {
        cudaGetLastError();
        why = "the super-chunk's buffers (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return 0;
    }
    lb.dev = d;
    uint8_t* q = (uint8_t*) d;
    auto carve_b = [&](size_t b) { uint8_t* p = q; q += (b + 255) & ~(size_t) 255; return p; };
    lb.mixed = (float*) carve_b((size_t) s_use * N * 4);
    lb.acc = (float*) carve_b((size_t) s_use * N * 4);
    lb.mixed_h = (uint16_t*) carve_b((size_t) s_use * N * 2);
    lb.inj = (float*) carve_b((size_t) s_use * HC * 4);
    lb.ids = (int32_t*) carve_b((size_t) s_use * K * 4);
    lb.w = (float*) carve_b((size_t) s_use * K * 4);
    lb.R = r_dev ? (float*) carve_b((size_t) s_use * D * 4) : nullptr;
    lb.tab = (int32_t*) carve_b(tab * 4);
    lb.tab_n = tab;
    lb.R2 = r_dev ? nullptr : (float*) carve_b((size_t) m.T * D * 4);
    lb.xa = fz ? carve_b(fused::act_bytes(s_use, N)) : nullptr;
    for (int b = 0; b < 2; ++b)
        for (cudaEvent_t* e : {&lb.ev_in[b], &lb.ev_done[b], &lb.ev_out[b]})
            if (*e == nullptr && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                *e = nullptr;
                why = "the copy events";
                lm_release();
                return 0;
            }
    lb.r_dev = r_dev;
    lb.S = s_use;
    return s_use;
}

// A layer split: every stage gets the same super-chunk (the smallest any of them fits), re-sized until they agree.
int64_t Prefill::lm_prepare_chain(int64_t n, std::string& why) {
    // a later stage's hand_in_ still points at the last chunk a chunk-major prompt handed it (run_impl never clears it):
    // with no hand-off in flight that is stale, not in use (a short prompt first would otherwise turn layer-major off
    // for every later prompt)
    for (Prefill* p = this; p->next_ != nullptr; p = p->next_)
        if (p->next_run_.valid()) { why = "a layer split's chunk hand-off is in flight"; return 0; }
    for (Prefill* p = next_; p != nullptr; p = p->next_) {
        p->hand_in_ = nullptr;
        p->hand_ev_ = nullptr;
        p->hand_pieces_ = 0;
    }
    int64_t cap = 0;
    for (int round = 0; round < 4; ++round) {
        bool same = true;
        for (Prefill* p = this; p != nullptr; p = p->next_) {
            Impl::LmBufs& lb = p->impl_->lm;
            if (lb.S > 0 && lb.S == cap) continue;
            if (lb.S > 0) p->lm_release();
            const int64_t s = p->lm_prepare(n, why, cap);
            if (s <= 0) {
                if (p != this)
                    why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                lm_release_chain();
                return 0;
            }
            if (cap > 0 && s != cap) same = false;
            cap = s;
        }
        if (same) {
            // even super-chunks (STRATA_PREFILL_LM_EVEN, default on): n split into the same number of super-chunks
            // of near-equal size (32K at a 28K fit: 2 x 16K, not 28K + 4K), so a stage's residual rows fit VRAM
            // and a layer split's stages overlap on every super-chunk
            const int64_t T = impl_->T;
            const int64_t k = (n + cap - 1) / cap;
            const int64_t even = ((n + k - 1) / k + T - 1) / T * T;
            if (k < 2 || even >= cap || !lm_even_env()) return cap;
            for (Prefill* p = this; p != nullptr; p = p->next_) {
                p->lm_release();
                if (p->lm_prepare(n, why, even) != even) {
                    if (p != this)
                        why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                    lm_release_chain();
                    return 0;
                }
            }
            return even;
        }
    }
    why = "the layer split's stages found no common super-chunk";
    lm_release_chain();
    return 0;
}

void Prefill::lm_release_chain() {
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_) p->lm_release();
}

bool Prefill::run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Seg one;
    one.tokens = tokens;
    one.n = n;
    one.pos0 = pos0;
    return lm_run(std::vector<Seg>{one}, 0, nullptr, err);
}

}  // namespace strata::prefill
