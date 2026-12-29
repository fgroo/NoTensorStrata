// src/program/generate_vram_cache.cpp - the load phase's expert-cache sizing, the vision pad's total-cap
// split, the post-write shrink loop and the post-load VRAM report, peeled from generate.cpp verbatim behind
// the VramCachePlan (generate_internal.hpp): the peeled functions bind the plan's fields to the same local
// names their bodies always used, so the moved lines are unchanged.
#include "generate_internal.hpp"
#include "generate_serve_commands.hpp"   // GpuStage (the layer-split stage record)

#include "strata/core/auto_cache.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/device.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/kfd_quiet.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/reader_room.hpp"
#include "strata/core/session.hpp"
#include "strata/core/uma_cache.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/memory.hpp"
#include "strata/program/gpu_report.hpp"
#include "strata/program/stage_reserve.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace strata::program::generate_internal {

namespace nib = strata::core::nibble;   // STRATA_EXPERT_NIBBLE (expert_nibble.hpp), as in generate.cpp


void vram_cache_vision_pad(VramCachePlan& p) {
    auto& o = p.o;
    auto& vision_pad = p.vision_pad;
    auto& vision_pad_mib = p.vision_pad_mib;
    auto& g_warm_thr = p.g_warm_thr;

    // THE VISION PAD (secure elastic, --vision-elastic-mib): the picture reader's room held as ONE plain allocation
    // beside the reserve, BEFORE the expert cache is sized - every free-VRAM read below (the auto sizing, the pack
    // caps) already excludes it, so the cache pays for the pad in slots, never out of the reserve (the owner's rule
    // after the live 512K serve: the floor fell to 332 MiB of the 2,048 promised).  Plain cudaMalloc/cudaFree only:
    // this driver never credits a segmented release and mis-translates a remap (08.12., measured), none of which is
    // on this path.  The serve releases the pad while the reader's process spawns and arms it again on idle.
    if (o.vision_elastic_mib > 0) {
        if (g_warm_thr.joinable()) g_warm_thr.join();   // the GEMM warm-up allocates VRAM: it lands before the pad
        const cudaError_t pe = cudaMalloc(&vision_pad, (size_t) o.vision_elastic_mib << 20);
        if (pe == cudaSuccess) {
            vision_pad_mib = o.vision_elastic_mib;
            std::fprintf(stderr, "strata generate: the picture reader's pad held: %d MiB of VRAM (the expert cache is "
                                 "sized without it; ELASTIC_RELEASE hands it to the reader's spawn, ELASTIC_ARM takes "
                                 "it back)\n", vision_pad_mib);
            const int free_res = strata::core::effective_reserve_after_vision_pad_mib(o.vram_reserve_mib, vision_pad_mib);
            if (free_res != o.vram_reserve_mib) {
                std::fprintf(stderr, "strata generate: --vram-reserve-mib %d is the total cap: %d MiB held by the "
                                     "picture reader's pad + %d MiB kept free (%d MiB total%s)\n",
                             o.vram_reserve_mib, vision_pad_mib, free_res, vision_pad_mib + free_res,
                             vision_pad_mib + free_res > o.vram_reserve_mib ? ", desktop safety floor 512 MiB" : "");
                o.vram_reserve_mib = free_res;
            }
        } else {
            std::fprintf(stderr, "strata generate: the picture reader's pad (%d MiB) failed: %s - no pad this start\n",
                         o.vision_elastic_mib, cudaGetErrorString(pe));
        }
    }
}

void vram_cache_sizing(VramCachePlan& p) {
    auto& o = p.o;
    auto& g = p.g;
    auto& ss = p.ss;
    auto& profile = p.profile;
    auto& stages = p.stages;
    auto& slot_mtp = p.slot_mtp;
    auto& mtp = p.mtp;
    auto& native_head = p.native_head;
    auto& srcp = p.srcp;
    auto& last_st = p.last_st;
    auto& mtp_first = p.mtp_first;
    auto& multi_gpu = p.multi_gpu;
    auto& native_pack = p.native_pack;
    auto& n_vocab = p.n_vocab;
    auto& slot_guard = p.slot_guard;
    auto& K = p.K;
    auto& pf_borrow = p.pf_borrow;
    auto& g_lend_keep = p.g_lend_keep;
    auto& g_warm_thr = p.g_warm_thr;
    auto& kPipeWindowMib = p.kPipeWindowMib;
    auto& gdn_snapshot_bytes = p.gdn_snapshot_bytes;
    auto& df2_head_bytes = p.df2_head_bytes;
    auto& spill_discrete_gpu = p.spill_discrete_gpu;
    auto& nibble_max_slot_bytes = p.nibble_max_slot_bytes;
    auto& use_df2 = p.use_df2;
    auto& auto_cache = p.auto_cache;
    auto& reserve_adapted = p.reserve_adapted;
    auto& pipe_first = p.pipe_first;
    auto& wddm_discrete = p.wddm_discrete;
    auto& post_cache_extra_b = p.post_cache_extra_b;
    auto& post_cache_late_b = p.post_cache_late_b;
    auto& sized_slots = p.sized_slots;
    auto& per_layer_bytes = p.per_layer_bytes;

    // THE HEAD BEFORE THE CACHE: the native head and the logits are allocated above, before the expert arena (#620)
    auto_cache = o.expert_cache < 0;
    // --pipeline-windows: what it allocates on CUDA0 after the cache (see kPipeWindowMib)
    pipe_first = o.pipeline_windows <= 0 ? 0
        : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) gdn_snapshot_bytes(ss) : 0);
    if (pipe_first > 0)
        std::fprintf(stderr, "strata generate: --pipeline-windows %d: %lld MiB of CUDA0 kept out of the expert cache "
                             "(the second verifier%s)\n", o.pipeline_windows, (long long) (pipe_first >> 20),
                     o.pipeline_windows >= 2 ? ", the GDN snapshots" : "");
    // The MiB the prompt path's OWN buffers (no loan) take, which the cache sizing leaves out.  0.1.39's rule is
    // 160 + chunk * 680 / 1024 (~16 GiB at 24576 against ~2.4 GiB really allocated); STRATA_OWNED_PRICE=exact prices the
    // real allocation instead (Prefill::bytes_needed_owned: 2 MiB pages, the ring in one piece, as PR #796 measured)
    // and gives that cache the difference.  A recommendation to try, so it is not the default.
    auto owned_prefill_mib = [&]() -> int64_t {
        if (!(o.prefill_chunk > 0 && !pf_borrow)) return 0;
        static const bool exact = [] { const char* v = std::getenv("STRATA_OWNED_PRICE"); return v != nullptr && std::string(v) == "exact"; }();
        if (!exact) return 160 + (o.prefill_chunk * 680) / 1024;
        const int64_t mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) + (1 << 20) - 1) >> 20;
        std::fprintf(stderr, "strata generate: STRATA_OWNED_PRICE=exact: the prompt path's own buffers for a %lld-token chunk: %lld MiB (the 0.1.39 rule: %lld MiB)\n",
                     (long long) o.prefill_chunk, (long long) mib, (long long) (160 + (o.prefill_chunk * 680) / 1024));
        return mib + 64;   // a margin for the allocator
    };
    // Track 6A + #6128/#5915: remember post-cache unpriced + priced VRAM needs so sized_slots and the post-alloc
    // shrink loop (after cudaMemset(xcache)) never leave Windows WDDM below the free-VRAM safety floor.
    if (o.expert_cache < 0) {
        // Ensure background GEMM library warm-up finished before measuring free VRAM (avoids racing cuBLAS/hipBLAS init).
        if (g_warm_thr.joinable()) g_warm_thr.join();
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        if (free_b == 0 && o.prefill_head_alias) {
            (void) cudaGetLastError();
            free_b = strata::core::device_free_bytes();
        }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
        {
            cudaDeviceProp wp{};
            int wd = 0;
            size_t fb_w = 0, tb_w = 0;
            if (cudaGetDevice(&wd) == cudaSuccess && cudaGetDeviceProperties(&wp, wd) == cudaSuccess &&
                cudaMemGetInfo(&fb_w, &tb_w) == cudaSuccess) {
#if !defined(STRATA_USE_HIP)
                const bool tcc = wp.tccDriver != 0;
#else
                const bool tcc = false;
#endif
                wddm_discrete = strata::core::is_wddm_discrete(true, wp.integrated != 0, tcc);
                if (wddm_discrete && tb_w > 0) {
                    const int w_res = strata::core::wddm_effective_reserve_mib(
                        true, o.vram_reserve_given, o.vision, o.vram_reserve_mib, (uint64_t) tb_w,
                        std::getenv("STRATA_WDDM_VRAM_FLOOR"));
                    if (w_res > o.vram_reserve_mib) {
                        std::fprintf(stderr, "strata generate: Windows WDDM (%.1f GiB): keeping %d MiB VRAM reserve (was %d MiB) "
                                             "so the driver does not page GPU memory to host RAM (#6128/#5915; "
                                             "STRATA_WDDM_VRAM_FLOOR=0 or explicit --vram-reserve-mib N overrides)\n",
                                     (double) tb_w / 1073741824.0, w_res, o.vram_reserve_mib);
                        o.vram_reserve_mib = w_res;
                    }
                }
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        {   // An integrated GPU's "free VRAM" is system RAM (the BIOS carve-out plus the GTT pool, nearly all of the RAM when the kernel was told
            // ttm.pages_limit), and the cache copies experts into that same RAM on top of the arena: sized from the pool alone it can ask for
            // more than the OS has left, and the OOM killer takes the engine or the desktop.  So the AUTO size counts that RAM once: the
            // cache gets at most what the OS reports available less a reserve for the desktop (include/strata/core/uma_cache.hpp).
            // A recommendation: --expert-cache N is kept as asked, STRATA_UMA_RESERVE_GIB=0 gives the old sizing.
            cudaDeviceProp up{};
            int ud = 0;
            strata::core::detail::HostMemory uh{};
            if (cudaGetDevice(&ud) == cudaSuccess && cudaGetDeviceProperties(&up, ud) == cudaSuccess && up.integrated &&
                strata::core::detail::host_available_memory(uh)) {
                const uint64_t reserve = strata::core::uma_desktop_reserve_bytes(strata::platform::total_physical_memory());
                const uint64_t room = strata::core::uma_cache_room_bytes((uint64_t) uh.available, reserve);
                if (reserve > 0 && room < (uint64_t) free_b) {
                    std::fprintf(stderr, "strata generate: expert cache auto: this GPU shares system RAM: %.2f GiB free on the GPU, but the OS has "
                                         "%.2f GiB available; %.2f GiB stay for the desktop, so the cache is sized from %.2f GiB "
                                         "(STRATA_UMA_RESERVE_GIB changes the reserve, --expert-cache N sets the cache)\n",
                                 (double) free_b / 1073741824.0, (double) uh.available / 1073741824.0,
                                 (double) reserve / 1073741824.0, (double) room / 1073741824.0);
                    free_b = (size_t) room;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
        // Plan v0.3 P5: the batched prompt path's chunk buffers are allocated later, so they are reserved here -
        // under WDDM an over-subscribed allocation does not fail, it pages to system memory and crawls.
        // (with borrowing - the default with a profile - the prompt path lends cache slots instead; `pf_borrow` is
        // the predicate a local `borrow` was here, hoisted above so both cache-size branches read the same one)
        // #1376: under WDDM the free figure read here runs high, and what is allocated after the cache (the verify
        // windows, the prompt path) comes out of the reserve.  0.1.40 ended a 20 GB RX 7900 XT with 2,170 MiB free
        // (its write-back check cut the cache); 0.1.40.2 passed that check with the default 700 MiB and ended with
        // 323 MiB, where Windows paged and decode fell from 52 to 21-25 tok/s.  --vram-reserve-mib 2600 fixed it.  So on
        // Windows HIP an auto cache on a card of 16 GB (15 GiB and up, #1709) keeps a floor of kWddmAutoReserveMib.  CUDA on Windows is
        // left as it was: the same 0.1.40 / 0.1.40.2 pair on an RTX 5070 ended with the same slots and free VRAM, and a
        // floor there would only cost 16 GB+ NVIDIA cards ~1.8 GiB of cache.  A reserve given on the command line is
        // kept as it is; a smaller card keeps its own sizing (#496 lowers the reserve further when the cache would not
        // fit); and this is said, never silent.  The cache size changes no output bit.
        constexpr int kWddmAutoReserveMib = 2560;
        if (!o.vram_reserve_given && o.vram_reserve_mib < kWddmAutoReserveMib) {
#if defined(_WIN32) && defined(STRATA_USE_HIP)
            size_t fb_now = 0, tb_now = 0;
            // #1709: a 16 GB card (RX 9070 XT, 7800 XT) reports 15.9 GiB, just under 16: the floor is for 15 GiB and up
            // G16: and for a DISCRETE card only.  An integrated GPU (the device property, as the UMA sizing above reads it) shares the RAM with the budget's
            // page-locked complement, which takes the freed room straight back: on a Strix Halo the floor left UD-Q4_K_XL no room for the prompt path (wddm_auto_reserve_mib)
            cudaDeviceProp fl_prop{};
            int fl_dev = 0;
            const bool fl_integrated = cudaGetDevice(&fl_dev) == cudaSuccess && cudaGetDeviceProperties(&fl_prop, fl_dev) == cudaSuccess && fl_prop.integrated != 0;
            if (cudaMemGetInfo(&fb_now, &tb_now) == cudaSuccess &&
                strata::core::wddm_auto_reserve_mib(fl_integrated, (uint64_t) tb_now, o.vram_reserve_mib, kWddmAutoReserveMib) == kWddmAutoReserveMib) {
                std::fprintf(stderr, "strata generate: expert cache auto: Windows keeps %d MiB free after the cache on a card "
                                     "this size (the default %d MiB left 323 MiB on a 20 GB card and Windows paged, #1376); "
                                     "--vram-reserve-mib N sets it\n", kWddmAutoReserveMib, o.vram_reserve_mib);
                o.vram_reserve_mib = kWddmAutoReserveMib;
            }
#endif
        }
        // Track 6A (v0.2.20): lower automatic non-vision reserve on Linux/TCC discrete <= 12.5 GiB GPUs to recover
        // ExpertCache slots. On Windows WDDM discrete GPUs, keep the WDDM free-VRAM safety floor (#6128/#5915).
        if (!wddm_discrete && !o.vram_reserve_given && !o.vision && spill_discrete_gpu()) {
            size_t fb_lv = 0, tb_lv = 0;
            if (cudaMemGetInfo(&fb_lv, &tb_lv) == cudaSuccess) {
                const int lv_res = strata::core::low_vram_auto_reserve_mib(true, o.vram_reserve_given, o.vram_reserve_mib, (uint64_t) tb_lv);
                if (lv_res < o.vram_reserve_mib) {
                    std::fprintf(stderr, "strata generate: low-VRAM card (%.1f GiB): automatic reserve %d MiB (was %d MiB) to expand the expert cache (--vram-reserve-mib N sets it)\n",
                                 (double) tb_lv / 1073741824.0, lv_res, o.vram_reserve_mib);
                    o.vram_reserve_mib = lv_res;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        const int64_t prefill_mib = owned_prefill_mib();
        // the draft layer's head and logits are allocated when it binds, after this: 0.1.27's CJK subset made them
        // ~110-180 MiB larger, and out of the reserve they left 16 GB cards below the stall line (#199)
        int64_t mtp_bind = (!o.mtp.empty() && native_head.loaded())
                               ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab)
                               : (mtp_first && last_st->head.loaded()) ? (int64_t) mtp.bind_bytes(last_st->head.row_bytes(), n_vocab) : 0;
        // (with a layer split the slot drafters bind on the last stage, whose cache is sized from what is free there)
        if (stages.empty())
            for (const auto& d : slot_mtp)
                mtp_bind += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2 && native_head.loaded()) mtp_bind += df2_head_bytes() + (48 << 20) + (o.serve ? (112 << 20) : 0);   // DFlash2's own draft head and logits (serve: and the prompt staging), bound after this
#endif
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
        const int64_t max_blob = (int64_t) nibble_max_slot_bytes();   // max_blob (STRATA_EXPERT_NIBBLE: or a larger 4-bit slot)
        // Heterogeneous Unsloth packs (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS, etc.) mix ~5 MiB Q8_0 outlier layers with
        // smaller K/IQ layers (1.3-3.1 MiB). Sizing auto slots from max_blob under-counts capacity by 40-150% and can
        // push 6-12 GB cards below min_slots. Use the mean 256B-aligned layer blob when the pack is heterogeneous.
        int64_t blob = max_blob;
        if (native_pack && !profile.empty() && !o.expert_cache_per_layer && g.n_layers > 0) {
            uint64_t sum_b = 0;
            for (int64_t l = 0; l < g.n_layers; ++l)
                sum_b += (((uint64_t) nib::slot_bytes(l) + 255ull) / 256ull) * 256ull;
            const int64_t avg_blob = (int64_t) (sum_b / (uint64_t) g.n_layers);
            if (avg_blob > 0 && avg_blob < max_blob) blob = avg_blob;
        }
        // #496: the least a working cache needs (the verify window cannot start without one, #174): a cache too small to lend the prompt path a
        // 256-token chunk's buffers (plus the 128 slots a loan leaves; one slot without --prefill) makes it allocate its own on top
        int64_t min_slots = (o.prefill_chunk > 0 && pf_borrow)
            ? ((int64_t) strata::prefill::Prefill::bytes_needed(g, ss, 256) + blob - 1) / blob + g_lend_keep : 1;
        // #4474 / #6128: what the load allocates after the cache that no setting prices (cuBLAS, DEQUANT_SIDE, 12-tok
        // verify buffers, CUDA graph captures) came out of the reserve, so a card ended under the reserve it was asked
        // to keep. On Windows WDDM discrete GPUs, price kWddmLateAllocMib (384 MiB) so post-load free VRAM stays above
        // the WDDM floor after all late allocations and graph captures.
        const int64_t late_mib = strata::core::wddm_late_alloc_mib(wddm_discrete, strata::qwen_defaults_026(), strata::core::kLateAllocMib);
        strata::core::AutoCacheSlots auto_slots = strata::core::auto_cache_slots(
            (int64_t) free_b, reserve, blob, min_slots, late_mib);
        post_cache_late_b = auto_slots.late_priced ? (late_mib << 20) : 0;
        post_cache_extra_b = (prefill_mib << 20) + mtp_bind + post_cache_late_b;
        int64_t slots = auto_slots.slots;
        if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
#if defined(STRATA_GPU_METAL)
        // Metal: the decode window reads its experts from its own arena (metal/src/engine/window.cpp), and the device copies the shared host
        // code makes - this cache included - are given back before the arena is sized.  An auto cache of everything that is "free" (14.56 GiB on
        // a 32 GB Mac) only held the memory the arena and the prompt buffers need, left 85 MiB free at the first request, and was touched
        // again after it was given back.  1500 slots is the cache the identity gates run with; --expert-cache N sets another.
        constexpr int64_t kMetalAutoCacheSlots = 1500;
        if (slots > kMetalAutoCacheSlots) {
            std::fprintf(stderr, "strata generate: expert cache auto: %d slots, not %lld: on a Mac the engine reads its experts from its own arena and "
                                 "this cache would only hold memory the arena and the prompt buffers need (--expert-cache N sets it)\n",
                         (int) kMetalAutoCacheSlots, (long long) slots);
            slots = kMetalAutoCacheSlots;
        }
#endif
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        std::string late_note = auto_slots.late_priced
            ? (", +" + std::to_string(late_mib) + " MiB for what is allocated after the cache") : std::string();
        std::fprintf(stderr, "strata generate: expert cache auto: %.2f GiB free, %d MiB reserved (+%lld MiB for the "
                             "draft head%s) -> %d slots\n",
                     (double) free_b / 1073741824.0, o.vram_reserve_mib, (long long) (mtp_bind >> 20),
                     late_note.c_str(), o.expert_cache);
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        // An APU's "VRAM" is system RAM: the device-free figure above counts the whole GPU-addressable pool and does not
        // subtract ordinary CPU allocations (the host expert arena), so a cache sized from it alone can ask the OOM killer
        // for nearly all RAM (PR #895). A warning, not a cap: the cache stays as asked, and --expert-cache N chooses.
        {
            cudaDeviceProp apu_prop{};
            int apu_dev = 0;
            strata::core::detail::HostMemory hm{};
            if (cudaGetDevice(&apu_dev) == cudaSuccess && cudaGetDeviceProperties(&apu_prop, apu_dev) == cudaSuccess &&
                apu_prop.integrated && strata::core::detail::host_available_memory(hm)) {
                const int64_t host_headroom = (int64_t) strata::core::uma_desktop_reserve_bytes(strata::platform::total_physical_memory());   // the OS, the desktop and request-time CPU work
                const int64_t cache_b = (int64_t) o.expert_cache * blob;
                if (cache_b > (int64_t) hm.available - host_headroom)
                    std::fprintf(stderr, "strata generate: WARNING: this GPU shares system RAM, and the cache above (%.2f GiB) is "
                                         "more than the host memory available now (%.2f GiB) less 4 GiB for the OS: the system may "
                                         "run out of memory; --expert-cache N sets the cache by hand\n",
                                 (double) cache_b / 1073741824.0, (double) hm.available / 1073741824.0);
            }
        }
#endif
        // SHORT OF VRAM: A LOAN THAT LEAVES LESS.  The prompt path borrows cache slots for its buffers and the cache keeps 128 behind; a card whose cache stays smaller
        // than that (8 GB NVIDIA, 128K: 112-212 slots) used to be squeezed by lowering the reserve to give the cache its 326 working slots, which left 100 MiB
        // free and stopped the first long prompt ("mmq: out of memory"), or gave the prompt path its own 600 MiB of buffers on top and stopped with "do not
        // fit".  The loan may leave 16 slots instead: the cache is smaller, prompts are read in smaller chunks and slower, the reserve stays, and the start works.
        if (o.prefill_chunk > 0 && pf_borrow && o.prefill_auto && o.expert_cache < min_slots && !o.vram_reserve_given &&
            std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            constexpr int64_t kTightKeep = 16;
            const int64_t tight_min = ((int64_t) strata::prefill::Prefill::bytes_needed(g, ss, 256) + blob - 1) / blob + kTightKeep;
            if (tight_min < min_slots) {
                std::fprintf(stderr, "strata generate: short of GPU memory: the cache (%d slots) is too small to lend the prompt path 256-token buffers and keep %lld more: "
                                     "the loan keeps %lld, prompts are read in smaller chunks, expect them to be slower\n",
                             o.expert_cache, (long long) min_slots, (long long) kTightKeep);
                min_slots = tight_min;
                g_lend_keep = kTightKeep;
                auto_slots = strata::core::auto_cache_slots((int64_t) free_b, reserve, blob, min_slots, strata::qwen_defaults_026() ? 0 : strata::core::kLateAllocMib);
                int64_t s3 = auto_slots.slots;
                if (!profile.empty()) s3 = std::min<int64_t>(s3, (int64_t) profile.size());
                o.expert_cache = (int) std::max<int64_t>(s3, 0);
            }
        }
        // #496: the verify window cannot start without a cache (#174), and a cache too small to lend the prompt path
        // a 256-token chunk's buffers (plus the 128 slots a loan leaves; one slot without --prefill) makes it
        // allocate its own on top - more than the reserve.  When the default reserve leaves less than that (a 6 GB
        // card), the reserve shrinks to what leaves exactly that cache, down to kSmallReserveMib: what is allocated
        // after the cache - the prompt path's own part, the verify buffers, the draft head - comes out of the reserve,
        // and below ~550 MiB a card ends with less than the 256 MiB the serve check calls LOW (IQ3_XXS, 32K, a 300 MiB
        // reserve: 5 MiB left), so the cache gets no more than it needs, and the serve check says so plainly when it
        // ends LOW (`reserve_adapted`).  A reserve given on the command line is kept.  No slot at all: the start
        // stops, saying what is short and what makes room.  A card the default reserve leaves that much is sized as
        // before.
        constexpr int kSmallReserveMib = 300;
        if (o.expert_cache < min_slots && !o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib) {
            // the largest reserve (in MiB) that still leaves min_slots
            const int64_t fit_mib = ((int64_t) free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
            if (fit_mib >= kSmallReserveMib) {
                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                int64_t s2 = ((int64_t) free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                std::fprintf(stderr, "strata generate: expert cache auto: the %d MiB reserve leaves too few slots on "
                                     "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots\n",
                             o.vram_reserve_mib, (long long) min_slots, r, (long long) s2);
                o.vram_reserve_mib = r;
                o.expert_cache = (int) s2;
                reserve_adapted = true;
            }
        }
        // SHORT OF VRAM: THE PROMPT PATH GETS ITS OWN SMALL BUFFERS, NOT A LOAN.  A cache below min_slots cannot lend the prompt path its chunk, so the
        // path allocates its own buffers after the cache, and nothing above priced them: the cache took what was left, and the first prompt (or the
        // verify arena, or DFlash2's staging) stopped with "do not fit" (8 GB NVIDIA, 128K, 2 requests: a 74-slot cache and 35 MiB left).  Price them
        // here instead, at the largest chunk that still leaves a cache (1024, 512, 256 tokens), and give the cache the rest: slower (a smaller
        // cache, smaller prompt chunks), never a refused start.  Not with a split, a cache or chunk given on the command line, or STRATA_SPILL_OFF=1.
        if (auto_cache && pf_borrow && o.prefill_auto && !o.vram_reserve_given && o.expert_cache < min_slots && !profile.empty() &&
            std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            constexpr int64_t kSpillFloorMib = 100;   // the verify arena, the head check and the cuBLAS workspace beside the late allocations
            int64_t pick_chunk = 0, pick_slots = 0, pick_own = 0, pick_late = 0;
            for (const int64_t c : {(int64_t) 1024, (int64_t) 512, (int64_t) 256}) {
                const int64_t own = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, c, srcp != nullptr) >> 20) + 64;
                const int64_t late = strata::qwen_defaults_026() ? 0 : (int64_t) strata::core::kLateAllocMib;
                const int64_t room = (int64_t) free_b - mtp_bind - pipe_first - ((own + late + kSpillFloorMib) << 20);
                const int64_t s = room > 0 ? std::min<int64_t>(room / blob, (int64_t) profile.size()) : 0;
                if (s >= 64 || (s >= 1 && pick_slots < 64)) { pick_chunk = c; pick_slots = s; pick_own = own; pick_late = late; }
                if (s >= 64) break;
            }
            if (pick_slots >= 1) {
                std::fprintf(stderr, "strata generate: short of GPU memory: the cache cannot lend the prompt path its buffers, so the prompt path keeps its own "
                                     "(%lld MiB for %lld-token chunks) and the cache is %lld slots (%lld MiB): more is read from RAM and the SSD, expect it to be slower\n",
                             (long long) pick_own, (long long) pick_chunk, (long long) pick_slots, (long long) ((pick_slots * blob) >> 20));
                o.expert_cache = (int) pick_slots;
                o.vram_reserve_mib = (int) (pick_own + pick_late + kSpillFloorMib);
                o.no_prefill_borrow = true;
                pf_borrow = false;
                o.prefill_auto = false;
                o.prefill_chunk = pick_chunk;
                reserve_adapted = true;
            }
        }
        // SHORT OF VRAM: THE OUTPUT HEAD ON THE HOST, LAST.  When every step above left the cache no slot (4 requests at 128K on an 8 GB card: the sessions and the weights
        // leave 0.63 GiB after the head, and the cache needs 543 MiB beside a reserve), the head (0.41 GiB) moves to mapped pinned host memory and every logits row reads it
        // over PCIe: decode is about 3x slower (12.7 against 36.1 tok/s per user, 2 requests on a 12 GB mimic), but the start works.  Only a card that would otherwise
        // refuse; STRATA_HEAD_HOST_OFF=1 keeps the refusal.
        if (o.expert_cache == 0 && native_head.loaded() && !native_head.on_host() && !o.vram_reserve_given && !multi_gpu && stages.empty() &&
            std::getenv("STRATA_HEAD_HOST_OFF") == nullptr && std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            std::string herr;
            if (native_head.to_host(herr)) {
                free_b = strata::core::device_free_bytes();
                strata::core::AutoCacheSlots a2 = strata::core::auto_cache_slots((int64_t) free_b, reserve, blob, min_slots, strata::qwen_defaults_026() ? 0 : strata::core::kLateAllocMib);
                int64_t s4 = a2.slots;
                if (!profile.empty()) s4 = std::min<int64_t>(s4, (int64_t) profile.size());
                if (s4 < min_slots && o.vram_reserve_mib > kSmallReserveMib) {   // the reserve lowered for the smaller cache, as above
                    const int64_t fit_mib = ((int64_t) free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
                    if (fit_mib >= kSmallReserveMib) {
                        const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                        s4 = ((int64_t) free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
                        if (!profile.empty()) s4 = std::min<int64_t>(s4, (int64_t) profile.size());
                        o.vram_reserve_mib = r;
                        reserve_adapted = true;
                    }
                }
                o.expert_cache = (int) std::max<int64_t>(s4, 0);
                std::fprintf(stderr, "strata generate: short of GPU memory: the cache had no room, so the output head (%llu MiB) moves to pinned host memory and is read over PCIe for "
                                     "every logits row: decode is slower; the cache is now %d slots\n", (unsigned long long) (native_head.weight_bytes() >> 20), o.expert_cache);
            } else {
                std::fprintf(stderr, "strata generate: short of GPU memory: the output head stays in VRAM (%s)\n", herr.empty() ? "type or build not movable" : herr.c_str());
            }
        }
        if (o.expert_cache == 0 && native_pack && !profile.empty() && !o.no_pool && !multi_gpu && stages.empty() &&
            std::getenv("STRATA_SPILL_OFF") == nullptr) {
            // Track 6A (#525): 4 GB VRAM cap (k_floor = 0). If dense trunk + KV fit and small owned prefill buffers
            // fit in the remaining VRAM, run cleanly with 0 VRAM expert slots (100% experts from host RAM + PCIe share).
            const size_t fb0 = strata::core::device_free_bytes();
            int64_t pick_c0 = 0, pick_own0 = 0;
            for (const int64_t c : {(int64_t) 512, (int64_t) 256, (int64_t) 128}) {
                const int64_t own = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, c, srcp != nullptr) >> 20) + 64;
                if (((own + 96) << 20) <= (int64_t) fb0) { pick_c0 = c; pick_own0 = own; break; }
            }
            if (pick_c0 > 0) {
                o.no_prefill_borrow = true;
                pf_borrow = false;
                o.prefill_auto = false;
                o.prefill_chunk = pick_c0;
                o.adapt_swaps = 0;
                reserve_adapted = true;
                std::fprintf(stderr, "strata generate: 0-slot expert cache mode (k_floor = 0): %.2f GiB free after trunk and KV; "
                                     "prompt path keeps its own buffers (%lld MiB for %lld-token chunks) and all routed experts "
                                     "run from host RAM + PCIe share\n",
                             (double) fb0 / 1073741824.0, (long long) pick_own0, (long long) pick_c0);
            }
        }
        if (o.expert_cache == 0 && !(native_pack && !profile.empty() && !o.no_pool && !multi_gpu && stages.empty() && !pf_borrow && o.prefill_chunk > 0)) {
            // what is short, and what makes room: the numbers a small card picks from
            const int64_t at_reserve = o.vram_reserve_given ? o.vram_reserve_mib
                                                            : std::min(o.vram_reserve_mib, kSmallReserveMib);
            const int64_t need_b = (((int64_t) at_reserve + prefill_mib) << 20) + mtp_bind + pipe_first + min_slots * blob;
            const int64_t short_mib = std::max<int64_t>(1, (need_b - (int64_t) free_b + (1 << 20) - 1) >> 20);
            const int64_t session_mib =
                (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers) >> 20);
            const std::string reserve_tip =
                o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib
                    ? ", a smaller --vram-reserve-mib (" + std::to_string(o.vram_reserve_mib) + " now; " +
                          std::to_string(kSmallReserveMib) + " is enough on a small card)"
                    : std::string();
            std::fprintf(stderr, "strata generate: no VRAM is left for the expert cache: it needs at least %lld slots "
                                 "(%lld MiB), about %lld MiB more than this card has free. To make room: a smaller "
                                 "--max-context (the session, mostly its KV cache, takes %lld MiB at %lld tokens), "
                                 "--kv q4_0, the English draft subset (setup --draft-vocab en; the draft head takes "
                                 "%lld MiB now)%s, images on the CPU, or close other programs that use the GPU\n",
                         (long long) min_slots, (long long) ((min_slots * blob) >> 20), (long long) short_mib,
                         (long long) session_mib, (long long) o.max_context, (long long) (mtp_bind >> 20),
                         reserve_tip.c_str());
        }
    } else if (multi_gpu && o.expert_cache > 0) {
        // an explicit cache size leaves room for the prompt path's buffers and the reserve, or the first prompt
        // fails with "device buffers ... do not fit" (with borrowing - the default with a profile - the path lends
        // slots instead and `prefill_mib` is 0, so only the reserve is checked)
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        const int64_t prefill_mib = owned_prefill_mib();
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + pipe_first;
        const int64_t fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) nibble_max_slot_bytes(), 0);
        if (o.expert_cache > fit) {
            // a WARNING that names the knob: the user asked for this size, and gets fewer slots
            std::fprintf(stderr, "strata generate: WARNING: layer split: --expert-cache %d leaves no room for the "
                                 "prompt path's buffers (%lld MiB) and the %d MiB reserve on CUDA0: %lld slots instead "
                                 "(a smaller --vram-reserve-mib leaves more of them)\n", o.expert_cache,
                         (long long) prefill_mib, o.vram_reserve_mib, (long long) fit);
            o.expert_cache = (int) fit;
        }
    }
    // plan v0.3 P6: a native pack's blobs differ per layer, so the same VRAM holds more experts than slots of
    // the largest blob would. The shared cache below sizes slots in profile order.
    // #369: that list does not match --expert-cache-per-layer. A range is layer * quota + n, so a size cut for
    // one layer can land in another layer's slot. Every expert in a layer is one size, so the per-layer list is
    // `quota` copies of that layer's own blob, in layer order. `--expert-cache N` stays the budget of N largest
    // blobs, and the quota is however many copies of every layer fit in it.
    if (native_pack && o.expert_cache > 0 && o.expert_cache_per_layer) {
        const size_t free_b = strata::core::device_free_bytes();   // the same reading the shared-cache sizing uses
        const auto& lay = strata::kernels::cpu::expert_layout();
        const int asked = o.expert_cache;
        const uint64_t budget = (uint64_t) asked * nibble_max_slot_bytes();
        size_t free_room = free_b > ((size_t) o.vram_reserve_mib << 20) ? free_b - ((size_t) o.vram_reserve_mib << 20) : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        uint64_t sum = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            sum += (uint64_t) strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(l), slot_guard);
        int64_t q = sum > 0 ? (int64_t) (cap / sum) : 0;
        if (q > g.n_expert) q = g.n_expert;
        if (q > 0) {
            per_layer_bytes = sum;
            sized_slots.reserve((size_t) q * (size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const int64_t b = (int64_t) nib::slot_bytes(l);
                for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
            }
            o.expert_cache = (int) sized_slots.size();
            std::fprintf(stderr, "strata generate: per-layer slots use each layer's blob: %d uniform slots "
                                 "(%.2f GiB) -> %d slots, %lld per layer (%.2f GiB)\n",
                         asked, (double) budget / 1073741824.0, o.expert_cache, (long long) q,
                         (double) ((uint64_t) q * per_layer_bytes) / 1073741824.0);
        }
    } else if (native_pack && o.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // what the uniform sizing granted, in the 256-byte slots the loop below counts: the blob formats of 1280 / 2560
        // rows are whole multiples of 256 already; an NVFP4 blob's 16-byte scale tail is not, and the unrounded budget
        // held one slot fewer than asked (--expert-cache 1: none)
        const uint64_t budget = (uint64_t) o.expert_cache * ((nibble_max_slot_bytes() + 255) / 256 * 256);
        uint64_t used = 0;
        const size_t keep_free = ((size_t) o.vram_reserve_mib << 20) + (size_t) pipe_first +
                                 (auto_cache && post_cache_extra_b > 0 ? (size_t) post_cache_extra_b : 0);
        size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
        const uint64_t cap = auto_cache ? (uint64_t) free_room : std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (uint64_t) strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard);
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) nib::slot_bytes(pr.first));
        }
        // #831: the sized-slots loop walks the profile's pairs, so the profile's length is the ceiling; an explicit
        // --expert-cache above it used to be cut with no word.  A warning only (what is allocated does not change).
        if (!auto_cache && o.expert_cache > 0 && sized_slots.size() == profile.size() && (size_t) o.expert_cache > profile.size())
            std::fprintf(stderr, "strata generate: WARNING: --expert-cache %d is more than the %zu pairs of the profile %s: "
                                 "%zu slots (the profile is the ceiling on a native pack; a profile that ranks every "
                                 "(layer, expert) pair lifts it - tools/make_profile.py)\n", o.expert_cache,
                         profile.size(), o.expert_profile.c_str(), profile.size());
        o.expert_cache = (int) sized_slots.size();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(_WIN32)
        // ---- AUTO NO-BORROW (0.2.10).  With batch slots on one NVIDIA card the prompt path lent cache slots to its own
        // buffers, and every lent slot's expert was read again from the host during each chunk.  When the card holds EVERY
        // expert of the profile and still has room for the path's own buffers (the chunk the loan would have used, 8192)
        // plus kNoBorrowKeepMib, the loan only costs time: the buffers are allocated instead, the chunk stays what it was, and
        // the arithmetic is the same (QUAL-PAR2: 12/12 identical, KL 0).  A card that cannot hold all experts keeps the loan -
        // its cache is worth more than the buffers (a 16 GB A4000 lost 2.5x on a long prompt and ran out of memory with them).
        // Not with an explicit --prefill N, a split, helper caches, STRATA_PREFILL_BORROW=1 or STRATA_AUTO_NOBORROW=0.
        if (auto_cache && pf_borrow && o.prefill_auto && o.batch >= 2 && !multi_gpu && stages.empty() && !profile.empty() &&
            sized_slots.size() == profile.size() && std::none_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(), [](int n) { return n > 0; })) {
            const char* e1 = std::getenv("STRATA_AUTO_NOBORROW");
            const char* e2 = std::getenv("STRATA_PREFILL_BORROW");
            if (!(e1 != nullptr && e1[0] == '0') && !(e2 != nullptr && e2[0] == '1')) {
                constexpr int64_t kNoBorrowChunk = 8192, kNoBorrowKeepMib = 3072;
                uint64_t used_b = 0;
                for (const int64_t sb : sized_slots) used_b += (uint64_t) strata::core::ExpertCache::slot_stride(sb, slot_guard);
                const int64_t chunk = std::min<int64_t>(kNoBorrowChunk, std::max<int64_t>(256, o.prefill_auto_max));
                const int64_t own_mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, chunk, srcp != nullptr) >> 20) + 64;
                const size_t fb = strata::core::device_free_bytes();
                const int64_t room_mib = fb > used_b ? (int64_t) ((fb - used_b) >> 20) - o.vram_reserve_mib - (int64_t) (pipe_first >> 20) : 0;
                const bool fits = room_mib >= own_mib + kNoBorrowKeepMib;
                std::fprintf(stderr, "strata generate: every expert fits the cache; the prompt path's own buffers (%lld MiB for a %lld-token chunk) %s "
                                     "(%lld MiB left beside the %d MiB reserve, %lld MiB kept free)%s\n",
                             (long long) own_mib, (long long) chunk, fits ? "fit" : "do not fit", (long long) room_mib, o.vram_reserve_mib,
                             (long long) kNoBorrowKeepMib, fits ? ": no loan of cache slots" : ": the loan stays");
                if (fits) {
                    o.no_prefill_borrow = true;
                    pf_borrow = false;
                    o.prefill_auto = false;
                    o.prefill_chunk = chunk;
                }
            }
        }
#endif
    }
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // LEND (kfd_quiet.hpp), integrated gfx11 under Linux: the prompt path keeps its own buffers instead of lending cache slots, the
    // rule of the Strix Halo on Windows (0.2.8, above) for this class.  Every lent slot is copied back from the host arena after each
    // prompt: 1,967 slots (2.53 GiB) on p2006, +1.1-1.4 s on every short prompt with the arena unregistered (11-15).  Decided HERE,
    // after the cache was sized as with a loan, so the cache keeps the slots it gets today (--expert-cache N or the auto size); the
    // own buffers then must fit in what the driver reports free beside it (AUTO NO-BORROW's arithmetic), else the loan stays.  The
    // chunk is the one the loan would have used (no drop to 2,048).  Off by default (kNoLendDefaultOn); STRATA_KFD_QUIET_LEND=1 turns
    // it on, =0 or STRATA_PREFILL_BORROW=1 keeps the loan.
    if (pf_borrow && o.prefill_chunk > 0 &&
        strata::core::kfd_quiet::lend_rule_on(strata::core::kfd_quiet::class_flag().load(std::memory_order_relaxed), std::getenv("STRATA_KFD_QUIET"),
                                              std::getenv("STRATA_KFD_QUIET_LEND"), std::getenv("STRATA_PREFILL_BORROW"))) {
        const bool one_gpu = !multi_gpu && stages.empty() && o.peer_device < 1 &&
                             std::none_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(), [](int n) { return n > 0; });
        uint64_t cache_b = 0;
        if (!sized_slots.empty())
            for (const int64_t sb : sized_slots) cache_b += (uint64_t) strata::core::ExpertCache::slot_stride(sb, slot_guard);
        else
            cache_b = (uint64_t) std::max(o.expert_cache, 0) * (uint64_t) nibble_max_slot_bytes();
        const int64_t own_mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) >> 20) + 64;
        const size_t fb = strata::core::device_free_bytes();
        const int64_t room_mib = fb > cache_b ? (int64_t) ((fb - cache_b) >> 20) - o.vram_reserve_mib - (int64_t) (pipe_first >> 20) : 0;
        const strata::core::kfd_quiet::NoLend nl = strata::core::kfd_quiet::no_lend_pick(true, pf_borrow, one_gpu, o.prefill_chunk, room_mib, own_mib);
        if (std::getenv("STRATA_TRACE") != nullptr)
            std::fprintf(stderr, "strata trace: kfd quiet: prompt path without a loan: %s (own buffers %lld MiB for a %lld-token chunk, %lld MiB free "
                                 "beside the %d-slot cache and the %d MiB reserve, %lld kept)\n",
                         nl.no_lend ? "yes" : !one_gpu ? "no, not one GPU" : !nl.fits ? "no, they do not fit" : "no",
                         (long long) own_mib, (long long) o.prefill_chunk, (long long) room_mib, o.expert_cache, o.vram_reserve_mib,
                         (long long) strata::core::kfd_quiet::kNoLendKeepMib);
        if (nl.no_lend) {
            o.no_prefill_borrow = true;
            pf_borrow = false;
            o.prefill_auto = false;
            o.prefill_chunk = nl.chunk;
        }
    }
#endif
}

int vram_cache_open_shrink(VramCachePlan& p) {
    auto& o = p.o;
    auto& g = p.g;
    auto& xcache = p.xcache;
    auto& err = p.err;
    auto& auto_cache = p.auto_cache;
    auto& sized_slots = p.sized_slots;
    auto& per_layer_bytes = p.per_layer_bytes;
    auto& slot_guard = p.slot_guard;
    auto& wddm_discrete = p.wddm_discrete;
    auto& post_cache_extra_b = p.post_cache_extra_b;
    auto& post_cache_late_b = p.post_cache_late_b;
    auto& pipe_first = p.pipe_first;

    if (o.expert_cache > 0) {
        // keep the first `keep_bytes` of the cache (the profile's hottest experts first); false when nothing is left
        auto shrink_to = [&](int64_t keep_bytes) -> bool {
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            if (per_layer_bytes > 0) {
                // Cutting the list short would put one layer's blob in the next layer's range.
                const auto& lay = strata::kernels::cpu::expert_layout();
                int64_t q = keep_bytes / (int64_t) per_layer_bytes;
                if (q > g.n_expert) q = g.n_expert;
                sized_slots.clear();
                if (q <= 0) { o.expert_cache = 0; return false; }
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    const int64_t b = (int64_t) nib::slot_bytes(l);
                    for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
                }
                o.expert_cache = (int) sized_slots.size();
                return true;
            }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() &&
                       used + strata::core::ExpertCache::slot_stride(sized_slots[keep], slot_guard) <= keep_bytes)
                    used += strata::core::ExpertCache::slot_stride(sized_slots[keep++], slot_guard);
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) strata::kernels::cpu::expert_layout().max_blob);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            return true;
        };
        auto cache_bytes = [&]() -> int64_t {
            if (sized_slots.empty()) return (int64_t) o.expert_cache * (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            int64_t b = 0;
            for (const int64_t s : sized_slots) b += strata::core::ExpertCache::slot_stride(s, slot_guard);
            return b;
        };
        // With `--expert-cache auto` the reserve must still be free once the slots are WRITTEN: under WDDM an
        // allocation is not resident until it is touched, and the free figure read before it can be ~1 GB too
        // high.  A cache sized from it filled the card to 0 MiB, the driver then paged, and a request that needed a
        // page back while the verify graph spun on a host flag never finished.  So the slots are zeroed and the
        // free figure read again; while it is short of the reserve the cache is reopened smaller.
        // STRATA_TEST_CACHE_FAIL=N: the first N opens fail as an out-of-commit cudaMalloc does (tests the retry)
        int fake_fails = std::getenv("STRATA_TEST_CACHE_FAIL") ? std::atoi(std::getenv("STRATA_TEST_CACHE_FAIL")) : 0;
        int failed = 0;
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            bool ok = false;
            if (fake_fails > 0) {
                --fake_fails;
                err = "ExpertCache: cudaMalloc failed: out of memory (STRATA_TEST_CACHE_FAIL)";
            } else {
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) strata::kernels::cpu::expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            }
            if (!ok) {
                const bool is_launch_fault = err.find("launch failure") != std::string::npos ||
                                             err.find("error 719") != std::string::npos;
                if (is_launch_fault) {
                    std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                    std::fprintf(stderr, "strata generate: aborting instead of shrinking (poisoned GPU context, not out of memory). "
                                         "Check earlier log lines for the first fault; on Windows try GPU_ENABLE_PAL_SDMA=0, "
                                         "STRATA_VERIFY_ASYNC_LAUNCH=0, removing STRATA_WDDM_BUDGET=0, and `where.exe amdhip64_7.dll`.\n");
                    return 1;
                }
                const bool is_oom = err.find("out of memory") != std::string::npos ||
                                    err.find("OUT_OF_MEMORY") != std::string::npos;
                // Issue #60: on Windows a device allocation is also charged to the system commit (RAM + page file),
                // so with a small page file the cache's one big cudaMalloc fails while the VRAM is free.  An auto
                // cache then tries three quarters of the size, a few times, instead of stopping the engine.
                char commit[96] = "";
#if defined(_WIN32)
                MEMORYSTATUSEX ms{};
                ms.dwLength = sizeof ms;
                if (GlobalMemoryStatusEx(&ms))
                    std::snprintf(commit, sizeof commit, " (Windows has %.1f GiB of commit left: RAM + page file)",
                                  (double) ms.ullAvailPageFile / 1073741824.0);
#endif
                if (is_oom && auto_cache && failed < 8 && shrink_to(cache_bytes() / 4 * 3)) {
                    ++failed;
                    std::fprintf(stderr, "strata generate: %s%s; trying a smaller expert cache: %d slots\n", err.c_str(),
                                 commit, o.expert_cache);
                    continue;
                }
                std::fprintf(stderr, "strata generate: %s%s\n", err.c_str(), commit);
#if defined(_WIN32)
                if (is_oom)
                    std::fprintf(stderr, "strata generate: on Windows the graphics card's memory also needs room in the page "
                                         "file: set it to \"System managed\" (System > About > Advanced system settings > "
                                         "Performance > Advanced > Virtual memory), or lower --expert-cache\n");
#endif
                return 1;
            }
            if (!auto_cache || attempt - failed >= 6) break;
            {
                const size_t total_fill = (size_t) xcache.bytes();
                const size_t chunk_fill = (size_t) 256 << 20;  // 256 MiB slices avoid multi-second WDDM TDR bursts
                uint8_t* dst = static_cast<uint8_t*>(xcache.device_slot(0));
                cudaError_t ms_rc = cudaSuccess, sy_rc = cudaSuccess;
                for (size_t off = 0; off < total_fill; off += chunk_fill) {
                    const size_t n = std::min(chunk_fill, total_fill - off);
                    ms_rc = cudaMemset(dst + off, 0, n);
                    if (ms_rc != cudaSuccess) break;
                }
                if (ms_rc == cudaSuccess) sy_rc = cudaDeviceSynchronize();
                if (ms_rc != cudaSuccess || sy_rc != cudaSuccess) {
                    const cudaError_t fail_rc = ms_rc != cudaSuccess ? ms_rc : sy_rc;
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "strata generate: ExpertCache zero-fill failed (%s, error %d) after %.2f GiB alloc; "
                                         "on Windows try GPU_ENABLE_PAL_SDMA=0, STRATA_VERIFY_ASYNC_LAUNCH=0, removing "
                                         "STRATA_WDDM_BUDGET=0, or checking for conflicting driver amdhip64 DLLs\n",
                                 cudaGetErrorString(fail_rc), (int) fail_rc, (double) total_fill / 1073741824.0);
                    return 1;
                }
            }
            size_t free_b = 0, total_b = 0;
            free_b = strata::core::device_free_bytes(); (void) total_b;
            // #6128: include mtp_bind, owned prefill buffers, and unpriced late allocations (cuBLAS, verify, graph
            // capture) in `want` so shrinking stops ONLY when post-load free VRAM stays >= vram_reserve_mib!
            const int64_t want = ((int64_t) o.vram_reserve_mib << 20) + pipe_first + post_cache_extra_b;
            // 32 MiB under WDDM (0 before 0.2.21): the slot count rounds down, so the free figure after the write is a few MiB under `want` by
            // construction (902 against 904 MiB on the RTX 5070), and a shortage of 2 MiB then took a 64 MiB margin plus a re-write of the cache
            const int64_t slack = wddm_discrete ? (32ll << 20) : (64ll << 20);
            g_cache_free_after_write_mib.store((int64_t) (free_b >> 20));
            g_cache_priced_bound_mib.store((pipe_first + post_cache_extra_b - post_cache_late_b) >> 20);
            g_cache_priced_late_mib.store(post_cache_late_b >> 20);
            if ((int64_t) free_b >= want - slack) break;
            // short by (want - free); a figure of 0 only says "at least": the first two such reads give back 1 GiB
            // each (under WDDM the free figure read before the allocation runs ~0.7 GiB high), later ones a quarter
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20))
                give = std::max<int64_t>(give, ++zero_reads <= 2 ? 1ll << 30 : xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr, "strata generate: only %lld MiB free once the slots are written (need %lld MiB: reserve %d MiB + %lld MiB post-cache); "
                                 "shrinking the expert cache\n", (long long) (free_b >> 20), (long long) (want >> 20),
                         o.vram_reserve_mib, (long long) ((pipe_first + post_cache_extra_b) >> 20));
            xcache.close();
            if (!shrink_to(keep_bytes)) break;
        }
        if (failed > 0 && o.expert_cache > 0)
            std::fprintf(stderr, "strata generate: expert cache: %d slots (%.2f GiB) after %d smaller tries - a bigger "
                                 "page file lets it use more of the free VRAM\n",
                         o.expert_cache, (double) xcache.bytes() / 1073741824.0, failed);
    }
    return 0;
}

void vram_cache_load_report(VramCachePlan& p) {
    auto& o = p.o;
    auto& stages = p.stages;
    auto& xcache = p.xcache;
    auto& kPipeWindowMib = p.kPipeWindowMib;
    auto& split_pf_mib = p.split_pf_mib;
    auto& rss_probe = p.rss_probe;
    auto& reserve_adapted = p.reserve_adapted;
    auto& auto_cache = p.auto_cache;

        {
            // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
            // and a page-in while the verify graph spins on a host flag stalls the request for good
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            // STRATA_VRAM_FREE=device: the whole card's figure when it is the smaller one (the same value otherwise)
            free_b = std::min(free_b, strata::core::device_free_bytes());
            // below ~256 MiB a later allocation (a first-used window's buffers, the desktop, another program) can make
            // the driver page GPU memory, and a verify graph spinning on a host flag then never finishes
            const int64_t free_mib = (int64_t) (free_b >> 20);
            g_startup_vram_free_mib.store(free_mib);   // the first request's note compares with this
            if (free_mib >= 256) {
                std::fprintf(stderr, "strata serve: %lld MiB of VRAM free with everything loaded\n", (long long) free_mib);
                if (g_cache_free_after_write_mib.load() >= 0)   // QPERF: what the load took after the expert cache, against what the cache sizing priced
                    std::fprintf(stderr, "strata serve: after the expert cache was written %lld MiB were free; %lld MiB were taken since (priced: %lld MiB of draft "
                                         "head and buffers + %lld MiB for the rest), %lld MiB of it for the rest\n",
                                 (long long) g_cache_free_after_write_mib.load(),
                                 (long long) (g_cache_free_after_write_mib.load() - free_mib), (long long) g_cache_priced_bound_mib.load(),
                                 (long long) g_cache_priced_late_mib.load(),
                                 (long long) (g_cache_free_after_write_mib.load() - free_mib - g_cache_priced_bound_mib.load()));
#ifdef _WIN32
                if (free_mib < 512 && o.prefill_auto)   // #1275: said, never changed (the chunk is the operator's to cap)
                    std::fprintf(stderr, "strata serve: that is little room for the verify windows' buffers under WDDM; if the "
                                         "engine exits right after this line, --prefill auto:8192 (a smaller prompt chunk "
                                         "borrows fewer cache slots) or a larger --vram-reserve-mib leaves more\n");
#endif
                rss_probe("serving");
            } else if (reserve_adapted) {
                // #496: the reserve was already lowered to make the cache fit - a bigger one would leave it no room
                std::fprintf(stderr, "strata serve: WARNING: %lld MiB of VRAM free with everything loaded - this card "
                                     "only just fits the model (the VRAM reserve was lowered to %d MiB so the expert "
                                     "cache fits): requests may stall. Close other programs that use the GPU, or lower "
                                     "--max-context\n", (long long) free_mib, o.vram_reserve_mib);
            } else if (g_uma_pinned_complement.load()) {
                // Round 0216: said plainly, no reserve advice (a larger --vram-reserve-mib does not raise this figure here)
                std::fprintf(stderr, "strata serve: %lld MiB of graphics memory reported free. On this PC the graphics chip shares the system "
                                     "memory, so this figure reads low, and a larger --vram-reserve-mib won't raise it. If decode drops to a "
                                     "few tok/s, lower --max-context.\n", (long long) free_mib);
            } else {
                std::fprintf(stderr, "strata serve: %lld MiB of VRAM free with everything loaded - LOW: requests may stall;"
                                     " add --vram-reserve-mib %lld to the config's args (or lower --max-context)\n",
                             (long long) free_mib, (long long) (o.vram_reserve_mib + 512 - free_mib));
                // #781 / #831: an explicit --expert-cache N is a byte budget that is not checked against the VRAM once
                // the slots are written (auto is), so on a card it fills a smaller N is the cure: a few hundred slots
                // can be the difference between 14 and 100 tok/s under WDDM.  Said, never changed.
                if (!auto_cache)
                    std::fprintf(stderr, "strata serve: the expert cache was set with --expert-cache (%lld slots): a "
                                         "smaller one - or --expert-cache auto, which checks the free VRAM once the "
                                         "slots are written - leaves room; decode can be several times slower with the "
                                         "card this full\n", (long long) xcache.slots());
            }
            // #2192: the same check on a layer split's later cards.  The line above reads CUDA0 alone: on 2x RTX 2080 Ti
            // (WDDM, --batch 4) CUDA0 had 740 MiB free while CUDA1 started its window captures at 153 MiB and fell to
            // 52, and the first batch window on it never finished (the host stuck in cudaGraphLaunch: a page-in while the
            // other card's graph spins on a host flag).  Said, never changed.
            for (const auto& stp : stages) {
                const strata::core::OnDevice on(stp->dev);
                size_t sf = 0, stot = 0;
                if (cudaMemGetInfo(&sf, &stot) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                const int64_t sf_mib = (int64_t) (sf >> 20);
                const int later_reserve = o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
                if (sf_mib >= 512)
                    std::fprintf(stderr, "strata serve: CUDA%d: %lld MiB of VRAM free with everything loaded\n", stp->dev,
                                 (long long) sf_mib);
                else
                    std::fprintf(stderr, "strata serve: CUDA%d: %lld MiB of VRAM free with everything loaded - LOW: its window "
                                         "graphs are captured on first use and need room too, and %s; add "
                                         "--vram-reserve-later-mib %lld to the config's args (or lower --max-context)\n",
                                 stp->dev, (long long) sf_mib,
#ifdef _WIN32
                                 "under WDDM a full card pages instead of failing, which can stall a request for good (#2192)",
#else
                                 "a full card can stall a request",
#endif
                                 (long long) (later_reserve + 768 - sf_mib));
                if (sf_mib < 512) {   // #3702: how far the plan was off, so the reserve to ask for is not a guess
                    strata::program::stage_reserve::Inputs rin;
                    rin.base_reserve_mib = later_reserve;
                    rin.prompt_buffers_mib = split_pf_mib;
                    rin.later = true;
                    rin.pipe_window_mib = kPipeWindowMib;
                    const std::string why = strata::program::gpu_report::planned_vs_free_text(
                        strata::program::stage_reserve::reserve_mib(rin), sf_mib);
                    if (!why.empty()) std::fprintf(stderr, "strata serve: CUDA%d: %s\n", stp->dev, why.c_str());
                }
            }
        }
}

}  // namespace strata::program::generate_internal