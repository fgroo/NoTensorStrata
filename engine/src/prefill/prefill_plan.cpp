// src/prefill/prefill_plan.cpp - MMQ plan, buffer sizing, and group scratch policy.
// Peeled verbatim from src/prefill/prefill.cpp (P15-02); zero logic edits.
#include "prefill_internal.hpp"

#include "mmq_resident_sort.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/prefill/dense_mmq_notice.hpp"
#include "strata/prefill/fp16_rows_rule.hpp"
#include "strata/prefill/gp100_prompt_default.hpp"
#include "strata/prefill/i8_group.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/moe_ws.hpp"
#include "strata/prefill/own_only_line.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace strata::kernels {
bool native_expert_i8_floor_gated() noexcept;
}  // namespace strata::kernels

namespace strata::prefill {


// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok);
    a.take<uint16_t>(T * (ZV + (plan_pf_pad() ? ZV_PAD : 0)), ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * kKvW, ok); a.take<float>(T * kKvW, ok); a.take<float>(T * kQFull, ok); a.take<float>(T * kQW, ok);
    a.take<float>(T * kIdxK, ok); a.take<float>(T * kIdxQW, ok); a.take<float>(T * kQW, ok);
    a.take<uint16_t>(T * (ZV + (plan_pf_pad() ? ZV_PAD : 0)), ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
// OWN-I8: the int8 kernels' groups are collected by i8_group.hpp (its own group size, no MMQ); both sizes are the same number here
static_assert(MMQ_GROUP == strata::prefill::i8grp::kGroupMax, "the int8 expert group and the MMQ group have the same size");
#if defined(STRATA_PREFILL_MMQ)
static_assert(strata::prefill::i8grp::kGroupMax == strata::prefill::mmq::kGatherGroupMax, "the int8 expert group and MMQ's gather group have the same size");
#endif
// STRATA_I8_COUNT=1 (diagnostic, off by default, no effect on any result): one stderr line per prompt chunk saying how many of the routed (token, expert)
// entries of the layers that reached the MMQ group walk ran on native_expert_i8 and how many stayed on the walk's own kernels (MMQ, or the FP16 path).
bool i8_count_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_I8_COUNT"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
I8Count& i8_count() {
    static I8Count c;
    return c;
}
// The MMQ row table (`ids_identity`, T*K rows) is read past its end by llama.cpp's stream-k fixup, which loads a whole
// J-column tile of ids before it compares the tile with the expert's rows (see mmq_ids_margin.hpp: the margin follows the
// backend's tile bound).  An expert takes at most one row per token, so max_rows <= T.  Without the slack the table is an
// exact-sized cudaMalloc that can end a 2 MiB page, and the over-read faults at the next one (Xid 31 FAULT_PDE, "prefill
// copy_i32: an illegal memory access" on a long prompt).  The one size used by carve, bytes_needed_impl and the three
// places that write the identity (bind_stage_helper, run_impl, lm_run).  0: the size overflows (carve fails).
size_t mmq_ids_rows(size_t T) {
    if (T > (size_t) INT64_MAX / (size_t) K) return 0;
    return (size_t) mmq::mmq_ids_table_rows((uint64_t) (T * (size_t) K), (uint64_t) T);
}
// Volta (sm_70): MMQ runs on dp4a there (no int8 tensor cores).  pf_wmma(): the layers MMQ would take, and the IQ1_M
// ones the FP16 path would, run as one launch per expert group on FP16 tensor-core tiles instead
// (strata::kernels::gemm_iq_f16_grouped: each weight superblock dequantized once into shared memory by the FP16 path's
// own formulas, FP16 activations, FP32 sums).  OPT-IN: STRATA_PF_WMMA=1 (the activations are FP16 rather than MMQ's
// q8_1, so the answers differ from the default).  Only when EVERY visible CUDA card is compute capability 7.0 or
// newer: the tiles need tensor cores, and a Volta + Pascal rig (one process, one decision) keeps MMQ.
bool pf_wmma() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PF_WMMA");
        if (e == nullptr || e[0] != '1') return false;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return false;
        for (int d = 0; d < n; ++d) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess || major < 7) return false;
        }
        return true;
    }();
    return on;
#endif
}
// Tesla P100 (GP100, compute capability 6.0; the STRATA_EXPERIMENTAL_SM60 build): the prompt experts take the FP16 path
// by default instead of MMQ, with the few-row experts (fewrows.hpp) on the quantized grouped kernels.  GP100 has no
// __dp4a (MMQ runs on the bit-exact emulation in dp4a.hpp), and with the few-row route the FP16 path is at 0.95 / 0.91 /
// 0.93 / 1.00 of MMQ's prompt speed at 300 / 1,000 / 2K / 4K and above it from 8K (lane P4-FALLBACK, 11-11:
// phaseA-tests/par/RESULTS-P4-FALLBACK.md).  Only when EVERY visible CUDA card is cc 6.0 (one process, one decision),
// and not with what needs MMQ: STRATA_MMQ_WS=1 (its weight-stationary kernels are MMQ's products), STRATA_EXPERT_NIBBLE=1
// (the FP16 path reads GGUF blocks) and --peer-device (the prompt peer computes on MMQ only).  An explicit
// STRATA_PREFILL_MMQ keeps its old meaning.  The rule: gp100_prompt_default.hpp (gp100_prompt_default_test);
// kGp100Default there is the one line that turns it on.
bool gp100_fp16_default(const char* env) {
#if defined(__HIPCC__) || !defined(STRATA_EXPERIMENTAL_SM60)
    (void) env;
    return false;
#else
    if (!kGp100Default || env != nullptr) return false;
    static const bool on = [] {
        Gp100PromptInputs in;
        in.mmq_ws = ws::mode() != 0;
        in.nibble = strata::core::nibble::config().on;
        in.peer_device = peer_device_requested().load();
        in.all_cc60 = true;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { cudaGetLastError(); in.all_cc60 = false; }
        for (int d = 0; in.all_cc60 && d < n; ++d) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
                cudaGetLastError();
                in.all_cc60 = false;
            } else if (major != 6 || minor != 0) {
                in.all_cc60 = false;
            }
        }
        return gp100_fp16_rule(in);
    }();
    return on;
#endif
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("STRATA_PREFILL_MMQ");
#if defined(STRATA_PF_OWN_ONLY)
        const bool gp100 = false;   // no MMQ in this build: the FP16 path is not a default of the P100 rule here
        const bool on = fused::built() && (env == nullptr || std::atoi(env) != 0);   // P4-SPLIT: no MMQ tile anywhere, the fused-only layers below
#else
        const bool gp100 = mmq::built() && gp100_fp16_default(env);
        const bool on = mmq::built() && !gp100 && (env == nullptr || std::atoi(env) != 0);
#endif
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fo.assign(p.layer.size(), 0);
        p.wmma_only.assign(p.layer.size(), 0);
        p.fallback = !on || layers <= 0;
        std::map<std::string, int64_t> mf_layers;   // STRATA_MANIFEST: "path|reason|formats" -> layers (filled only when it is on)
        const bool mf = strata::core::manifest::enabled();
        auto mf_note = [&](const char* path, const std::string& why, int gt, int dt) {
            if (mf) ++mf_layers[std::string(path) + "|" + why + "|gate_up " + strata::ggml_type_name((uint32_t) gt) + ", down " + strata::ggml_type_name((uint32_t) dt)];
        };
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            const int ut = lay.native ? (int) lay.fmt[(size_t) l].role_type(1) : gt;
            // v5's mixed gate/up route: the pointer-table MMQ, two per-role 640-row products.  The tab points
            // each product at its own half's matrix (in place for a resident expert, its compact slot when
            // streamed), so the per-expert stride does not need to divide by either type's size - the grouped
            // IQ2_XXS tile path does, and it writes nothing on gfx1030 (stride-exact layouts included).  The
            // FP16 path dequantizes one type for both halves, which is not served.
            if (ut != gt) {
                if (!(mmq::tab_fits(gt, 640) && mmq::tab_fits(ut, 640) && mmq::tab_fits(dt, N))) {
                    std::fprintf(stderr, "strata: layer %lld mixes gate/up types %d/%d and the pointer-table MMQ "
                                         "has no kernel for one of them - serving refuses the pack rather than "
                                         "misread it\n", (long long) l, gt, ut);
                    std::exit(1);
                }
                if (mmq::overread_bytes(dt, N) > mmq::kSlotGuard) {
                    std::fprintf(stderr, "strata: layer %lld's down over-read %zu exceeds the slot guard - serving "
                                         "refuses the pack\n", (long long) l, mmq::overread_bytes(dt, N));
                    std::exit(1);
                }
                p.layer[(size_t) l] = 1;
                p.any = true;
                p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, 640, N) + mmq::matrix_bytes(ut, 640, N));
                p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, 640));
                continue;
            }
            // #420: a tile on every GPU for these shapes (gate+up: 1280 rows, down: N rows), else the FP16 path
            if (!mmq::fits(gt, kFF2) || !mmq::fits(dt, N)) {
                // pf_wmma: a format dq_dispatch takes (IQ1_M, an IQ4_NL down) rides the MMQ grouping, computed by the WMMA tiles only
                if (pf_wmma() && lay.native && (dt == 42 || dt == 20) && strata::kernels::iq_row_bytes(gt, N) > 0) {
                    p.layer[(size_t) l] = 1;
                    p.wmma_only[(size_t) l] = 1;
                    p.any = true;
                    p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
                    p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
                    mf_note("mmq-grouping, FP16 WMMA tiles", "MMQ has no tile for these formats; STRATA_PF_WMMA=1 computes them on FP16 tensor cores", gt, dt);
                    continue;
                }
                p.fallback = true;
                // the fused path's buffers (Xq, H) exist for it; a chunk it does not take (a small one) keeps the FP16 path
                if (on && lay.native && fused::native_supported(gt, dt, ut)) { p.fo[(size_t) l] = 1; p.any = true; }
#if defined(STRATA_PF_OWN_ONLY)
                if (on && !lay.native && fused::enabled()) { p.fo[(size_t) l] = 1; p.any = true; }   // the Strata Q2_0 pack (moe_fused.cu)
#endif
                if (mf) {
                    const bool fo = p.fo[(size_t) l] != 0;
                    const std::string why = std::string(!mmq::fits(gt, kFF2) ? "no MMQ tile for the gate/up format on every visible GPU" : "no MMQ tile for the down format on every visible GPU") +
                                            (fo ? "; the native fused kernels take it" : "; the dequantize + FP16 GEMM path takes it");
                    mf_note(fo ? "fused-native" : "fp16-gemm", why, gt, dt);
                }

                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            // a mixed gate/up layer's two kFF-row matrices (their sum is the homogeneous kFF2-row one)
            p.gu_max = std::max(p.gu_max, ut != gt ? mmq::matrix_bytes(gt, kFF, N) + mmq::matrix_bytes(ut, kFF, N)
                                                   : mmq::matrix_bytes(gt, kFF2, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
            mf_note("mmq", "an MMQ tile exists for both products on every visible GPU", gt, dt);
        }
        if (mf) {
            if (!on) {
                strata::core::manifest::instance().path("prefill", "experts", false,
                    !mmq::built() ? "this build has no MMQ (ggml sources were not available)"
                    : gp100 ? "Tesla P100 (compute capability 6.0): the FP16 path is the default there"
                            : "STRATA_PREFILL_MMQ=0",
                    "the expert products take the FP16 path");
            } else if (layers <= 0) {
                strata::core::manifest::instance().path("prefill", "experts", false, "no expert layout loaded", "");
            }
            for (const auto& [k, n] : mf_layers) {
                const size_t a = k.find('|'), b = k.find('|', a + 1);
                const std::string kind = k.substr(0, a);
                strata::core::manifest::instance().path("prefill", "experts: " + k.substr(b + 1), kind == "mmq" || kind[0] == 'm',
                                                        k.substr(a + 1, b - a - 1), kind + ", " + std::to_string(n) + " layers");
            }
        }
#if defined(STRATA_PF_OWN_ONLY)
        if (layers > 0) {   // The owner approved this wording (11-13).  One line per process (the plan is made once): the layer counts per path, from the rule functions that pick the path.
            const bool peer_off = strata::prefill::peer_keeps_mmq(strata::core::peer_portable(), kPfOwnOnlyBuild);   // the walk's own condition (no_peer): false in this build
            const bool entry_on = plan_staged_fo_on();                           // the staged group entry for a fused-only layer below the floor (staged_fo_rule.hpp)
            strata::prefill::OwnOnlySplit big, small;                       // at or above the long-prompt floor, below it
            const bool i8_gated = strata::kernels::native_expert_i8_floor_gated();   // P100 class: the int8 default is for chunks under stream_all_min() only, the FP16 path from it up
            for (int64_t l = 0; l < layers; ++l) {
                const bool fo = p.fo[(size_t) l] != 0 && !peer_off;
                bool i8 = false;                                            // the int8 expert kernels take this layer's formats (the class rule or STRATA_EXPERT_I8, i8_wants_identity's test)
                bool unfolded = true;                                       // no Hadamard fold and no tail: the int8 kernels read neither (i8_l: !had_gu && !had_d && !tail_off)
                bool staged_ok = true;                                      // the staged entry: no fold; a tail only where the fused kernels take the pair (fz_staged: they apply the tail's scales inside)
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    unfolded = !f.tail_off && !f.had_gu && !f.had_d;
                    staged_ok = !f.had_gu && !f.had_d && (!f.tail_off || fo);
                    if (unfolded)
                        i8 = strata::kernels::native_expert_i8_prompt(strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), (int64_t) 1 << 20);
                }
                strata::prefill::own_only_count_layer(big, small, fo, i8, i8_gated, entry_on, staged_ok);
            }
            plan_own_only_record_and_flush(layers, big, small, peer_off);
            {   // #6269: a STRATA_DENSE_MMQ left on in a config does nothing here (no MMQ kernels): said once, not left to be tuned
                static const bool dense_mmq_said = [] {
                    const std::string t = strata::prefill::dense_mmq_notice(std::getenv("STRATA_DENSE_MMQ"));
                    if (!t.empty()) std::fprintf(stderr, "%s\n", t.c_str());
                    return true;
                }();
                (void) dense_mmq_said;
            }
            std::string sw;
            for (const std::string& k : own_only_recorded()) sw += (sw.empty() ? "" : " ") + k;
            if (mf) strata::core::manifest::instance().path("prefill", "own-only-build", true,
                "this engine was built without llama.cpp's MMQ prompt kernels",
                "switches on by default here (a switch you set is kept): " + (sw.empty() ? std::string("none") : sw));
        }
#endif
        // STRATA_MMQ_DIRECT=1: a native layer's resident experts are read in place when the pointer-table MMQ covers
        // both products, gate/up reads nothing past its matrix, the down over-read fits the slot guard, and the blob
        // is exactly [gate | up | down] in MMQ's matrix sizes (the bytes a gather would copy)
        p.direct.assign(p.layer.size(), 0);
        p.d_over.assign(p.layer.size(), 0);
        if (on && lay.native && mmq::direct_mode() == 1) {
            int64_t nd = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const auto& f = lay.fmt[(size_t) l];
                const int gt = f.gu_type, dt = f.d_type;
                if (!mmq::tab_fits(gt, kFF2) || !mmq::tab_fits(dt, N)) continue;
                if (mmq::overread_bytes(gt, N) != 0 || mmq::overread_bytes(dt, kFF) > mmq::kSlotGuard) continue;
                if (f.up_off != mmq::matrix_bytes(gt, kFF2, N) / 2 || f.down_off != 2 * f.up_off) continue;
                if (mmq::matrix_bytes(dt, N, kFF) != f.bytes - f.down_off) continue;
                p.direct[(size_t) l] = 1;
                p.d_over[(size_t) l] = (uint32_t) mmq::overread_bytes(dt, kFF);
                ++nd;
            }
            std::fprintf(stderr, "strata: prompt MMQ reads resident experts in place (STRATA_MMQ_DIRECT=1): %lld of %lld "
                                 "layers\n", (long long) nd, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-direct", nd > 0, nd > 0 ? "STRATA_MMQ_DIRECT=1" : "STRATA_MMQ_DIRECT=1, but no layer is eligible",
                                                    std::to_string(nd) + " of " + std::to_string(layers) + " layers read resident experts in place");
        }
        // v5's mixed gate/up layers: their products always take the pointer-table path (per-role tabs into the
        // resident slot or the compact gather slot - the grouped IQ2_XXS tile path writes nothing on gfx1030),
        // independent of STRATA_MMQ_DIRECT; the slot guard covers the down over-read (checked in the plan loop).
        for (int64_t l = 0; on && lay.native && l < layers; ++l) {
            const auto& f = lay.fmt[(size_t) l];
            if (f.gu_mixed() && p.layer[(size_t) l]) p.direct[(size_t) l] = 1;
        }
        // the verdict depends only on the layer's formats and the visible GPUs: taken once here, not per chunk
        p.group_sort.assign(p.layer.size(), 0);
        if (on && detail::mmq_group_sort_requested() && !detail::mmq_resident_sort_requested() &&
            !detail::mmq_tier_sort_requested()) {
            int64_t ns = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42,
                          ut = lay.native ? (int) lay.fmt[(size_t) l].role_type(1) : gt,
                          dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                p.group_sort[(size_t) l] = ut == gt && mmq::whole_tiles(gt, kFF2, MMQ_GROUP) &&
                                           mmq::whole_tiles(dt, N, MMQ_GROUP);
                ns += p.group_sort[(size_t) l];
            }
            std::fprintf(stderr, "strata: prompt MMQ sorts the full expert groups (STRATA_MMQ_GROUP_SORT=1): %lld of %lld "
                                 "layers\n", (long long) ns, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-group-sort", ns > 0, ns > 0 ? "STRATA_MMQ_GROUP_SORT=1" : "STRATA_MMQ_GROUP_SORT=1, but whole tiles are not guaranteed on every GPU",
                                                    std::to_string(ns) + " of " + std::to_string(layers) + " layers");
        }
        if (on && detail::mmq_tier_sort_requested()) {
            int64_t nt = 0;
            for (int64_t l = 0; l < layers; ++l) nt += p.layer[(size_t) l] ? 1 : 0;
            std::fprintf(stderr, "strata: prompt MMQ sorts experts by readiness tier and row count (STRATA_MMQ_TIER_SORT=1): "
                                 "%lld of %lld layers\n", (long long) nt, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-tier-sort", nt > 0, "STRATA_MMQ_TIER_SORT=1",
                                                    std::to_string(nt) + " of " + std::to_string(layers) + " layers");
        }
        return p;
    }();
    return plan;
}
// the FP16 buffers (Xs, Hh): the FP16 path's, or pf_wmma's activations and down input
bool fp16_bufs(const MmqPlan& mp) { return mp.fallback || pf_wmma(); }
// OWN-I8: does a layer of this layout take the int8 expert groups on this device (the class rule or STRATA_EXPERT_I8=1, and the formats)?  A build without MMQ
// has no MMQ buffers when no layer takes the fused kernels (mmq_plan().any is false); the int8 groups need one row table of theirs (the identity ids_identity),
// which carve and bytes_needed then take on their own.
bool i8_wants_identity() {
    static const bool on = [] {
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!lay.native) return false;
        for (const auto& f : lay.fmt) {
            if (f.tail_off || f.had_gu || f.had_d) continue;
            const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            if (strata::kernels::native_expert_i8_prompt(L, (int64_t) 1 << 20)) return true;
            // BRIEF-45: the few-rows route runs the int8 groups on the GROUPED kernels, whose formats are not the tile
            // kernel's (IQ3_S = 21 as down); the route needs this row table as much as the tile kernel does.
            if (f.gu_type == 200 && f.d_type == 200) return true;
            if (strata::kernels::native_expert_i8_few_rows_limit() > 0 &&
                strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) return true;
        }
        return false;
    }();
    return on;
}

bool Prefill::few_rows_route_available() noexcept {
    return i8_wants_identity() && strata::kernels::native_expert_i8_few_rows_limit() > 0;
}
// STRATA_PF_GROUP_SCRATCH=1 (opt-in): on a layout whose every layer takes MMQ (no fused experts, no FP16 fallback or pf_wmma), the
// gate/up output, its SwiGLU and its q8_1 copy (GU, H, Hq) hold one expert group's rows instead of the whole chunk's:
// a group's products read them and are done with them before the next group starts, so the products and the bits are
// the ones of the chunk-sized buffers.  ~84 KB a token less, which lets a bigger chunk fit in the slots the prompt
// path borrows (fewer chunks: every streamed expert crosses PCIe fewer times per token).  A group whose rows pass the
// cap runs as sub-ranges of its experts (one expert holds at most T rows: a token routes to an expert once).
bool pf_group_scratch() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_GROUP_SCRATCH"); return v != nullptr && std::atoi(v) != 0; }();
    if (!on) return false;
    // decided once, with a line saying why when it stays off (recommend, never force: the switch is ignored, the prompt path is as before)
    static const bool ok = [] {
        const MmqPlan& mp = mmq_plan();
        const char* why = nullptr;
        if (!mp.any || fp16_bufs(mp)) why = "the prompt path runs the FP16 path or pf_wmma here, not MMQ";   // the FP16 path's or pf_wmma's buffers
        else for (char c : mp.layer) if (!c) { why = "a layer does not take MMQ"; break; }
        if (why == nullptr) for (char c : mp.direct) if (c) { why = "STRATA_MMQ_DIRECT is on for a layer (its guard tables are per whole group)"; break; }   // per whole group
        if (why != nullptr)
            std::fprintf(stderr, "strata prefill: STRATA_PF_GROUP_SCRATCH=1 is ignored: %s%s", why, "\n");
        return why == nullptr;
    }();
    return ok;
}
// one MMQ product range: experts [a, b) of the layer's order, and its relative bounds' offset in the bounds table
// the rows one group's scratch holds: T (a single expert's most) plus three times a group's average
int64_t group_cap_rows(size_t T, int64_t n_expert) {
    // STRATA_PF_GROUP_CAP=<rows> (a test knob, at least T): a smaller cap, so that most groups run as sub-ranges
    static const int64_t forced = [] { const char* v = std::getenv("STRATA_PF_GROUP_CAP"); return v ? (int64_t) std::atoll(v) : 0; }();
    if (forced > 0) return std::max<int64_t>(forced, (int64_t) T);
    const int64_t avg = (int64_t) T * K * MMQ_GROUP / std::max<int64_t>(n_expert, 1);
    return ((int64_t) T + 3 * avg + 63) / 64 * 64;
}
// the bounds table's int32s: the absolute bounds, one relative table per group and, with STRATA_PF_GROUP_SCRATCH, the
// relative tables of the sub-ranges of the groups that pass the cap (at most one per expert, each with an end entry)
size_t bounds_ints(int64_t n_expert) {
    return (size_t) (2 * (n_expert + n_expert / MMQ_GROUP + 2)) + (pf_group_scratch() ? (size_t) (3 * n_expert + 64) : 0);
}
// STRATA_PF_HC_REGION=1 (opt-in): the hyper-connection read's scratch (xn16, lo, lo16, gated and the BF16x2 low halves) in the
// region the attention half and the MoE half share, as a fourth set: a half's read is done with it before that half's
// set is written, and the fused write at a half's end (gr_write_norm_rs: the next half's xn16) runs after the half's last
// region reader on the same stream.  The same kernels on the same values: the same bits.  ~63 KB a token outside the
// region less (the region already holds more than this set).
bool pf_hc_region() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_HC_REGION"); return v != nullptr && std::atoi(v) != 0; }();
    return on && !plan_gr_unfused();
}
uint64_t hc_set_bytes(size_t T, bool f16_io) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint16_t>(T * (D + (plan_hc_pad() ? XN_PAD : 0)), ok); a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok);
    a.take<float>(T * D, ok);
    if (plan_bf16x2_hc(f16_io)) { a.take<uint16_t>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    return a.used;
}
// #136 P3: a layout whose chunks run the fused experts (STRATA_PF_FUSED=1, the Q2_0 pack, a streamed chunk of
// stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: ~100 KB a token less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src) {
    return src && plan_fused_ring() && mmq_plan().any && plan_ring_slots(T) > STAGE && (int64_t) T >= plan_stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
// STRATA_PF_P1A (gfx1151): some layer of the loaded native pack takes the P1A kernels; only then does H grow to FP16 rows, so a
// pack with no such layer sizes exactly what it did before.  The expert layout is loaded before the first plan (generate.cpp's
// main: expert_layout_load ahead of every bytes_needed and Prefill::init); debug builds check that every sizing sees one answer.
// A smaller H than the P1A kernels need is never written past: experts_native takes them only when the FP16 rows fit in the
// H that Prefill::init carved (H_bytes), and runs today's kernels for that call otherwise.
bool p1a_pack() {
    bool any = false;
    if (fused::p1a_wanted() || fused::h11p_wanted()) {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size() && !any; ++l)
            any = fused::p1a_takes_pair(lay.fmt[l].gu_type, lay.fmt[l].d_type) ||
                  fused::h11p_takes_pair(lay.fmt[l].gu_type, lay.fmt[l].d_type);
    }
#ifndef NDEBUG
    static std::atomic<int> first{-1};   // the first sizing's answer; a later different one = a plan made before the layout was loaded
    int want = -1;
    if (!first.compare_exchange_strong(want, (int) any)) assert(want == (int) any);
#endif
    return any;
}
// `tail` (>= 0, fused only): the MMQ rows a chunk below the floor may bring, in tokens (a lent layout sized for its
// segment's own last chunk, loan_rules.hpp); -1: stream_all_min() - 1, as the start-up layout.
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, int64_t tail) {
    if (!fused && pf_group_scratch()) {   // GU, H, Hq: one group's rows (Xq keeps every row: gate/up reads the layer's)
        const size_t gc = (size_t) group_cap_rows(T, n_expert);
        return {gc * kFF2, gc * kFF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) gc, kFF)};
    }
    if (!fused) return {T * K * kFF2, T * K * kFF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), kFF)};
    const int64_t tail_tokens = tail >= 0 ? std::min<int64_t>(tail, std::max<int64_t>(plan_stream_all_min() - 1, 0)) : plan_stream_all_min() - 1;
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, tail_tokens);   // MMQ's last small chunk
    // STRATA_PF_P1A=1 (gfx1151 only; on by default on Windows gfx1151) and a pack with P1A layers: H holds FP16 rows (n_ff halves a routed row)
    const size_t h_p1a = p1a_pack() ? (T * K * kFF * 2 + 3) / 4 : 0;
    return {std::max<size_t>(ts * K * kFF2, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max<size_t>(std::max<size_t>(ts * K * kFF, (fused::act_bytes((int64_t) (T * K), kFF) + 3) / 4), h_p1a),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), kFF)};
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, int64_t tail) {
    const MmqPlan& mp = mmq_plan();
    const MoeBufs mb = moe_bufs(T, n_expert, fused, tail);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    // the FP16 path's Xs / Hh: in a fused layout the tail below the stream floor only (fp16_rows_rule.hpp), like GU / H / Hq above
    const size_t Tf = (size_t) strata::prefill::fp16_buf_tokens((int64_t) T, fused, plan_stream_all_min());
    if (fp16_bufs(mp)) a.take<uint16_t>(Tf * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (fp16_bufs(mp)) a.take<uint16_t>(Tf * K * kFF, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * kFF, ok);
    a.take<float>(T * kFF, ok); a.take<uint16_t>(T * kFF, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
        a.take<float>(T * K, ok); a.take<float>(T * K, ok); a.take<float>(MMQ_GROUP * 4, ok);
        a.take<float>(T * K, ok);
        // APR: the rotated copy of `mixed` for the MMQ path (carve's m.Xr) - it must be counted here too, or the MoE
        // set outgrows the region `carve` sizes from this, and `init` fails with "do not fit" at any chunk
        if (strata::kernels::cpu::hadamard_spec().any()) a.take<float>(T * N, ok);
    }
    return a.used;
}

}  // namespace strata::prefill
