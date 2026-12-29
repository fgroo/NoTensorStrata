// src/program/generate_serve_commands.cpp - the --serve control commands (VRAM, ELASTIC_RELEASE /
// ELASTIC_ARM) peeled from generate.cpp.  Each body is the engine_main lambda verbatim, outlined with
// its by-reference captures as explicit parameters; generate.cpp keeps one-line forwarding lambdas
// so every call site is unchanged.
#include "generate_serve_commands.hpp"

#include "strata/core/on_device.hpp"       // OnDevice (per-card guard in the VRAM command)
#include "strata/core/residency_trim.hpp"  // evict_slots_past (the shrink's residency walk)
#include "strata/kernels/cpu/expert_layout.hpp"   // expert_layout (blob_bytes for the refill)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::generate_internal {

bool serve_vram_command(const std::string& cmd, std::string& e, const Options& o,
                        const strata::core::ModelGeometry& g, strata::core::ExpertCache& xcache,
                        strata::core::ExpertSource* srcp, strata::core::FileExpertSource& src,
                        strata::core::PeerExperts& peer, std::vector<PfPart>& pf_parts,
                        strata::core::Verifier& ver, const std::vector<std::unique_ptr<GpuStage>>& stages,
                        std::vector<int32_t>& host_res, const Drive& drive,
                        std::vector<std::pair<int32_t, int32_t>>& vram_evicted,
                        const std::function<int64_t(const PfPart&, int64_t)>& part_slots,
                        const std::function<void()>& relend, const std::function<cudaError_t()>& res_upload,
                        const std::function<void()>& adapt_quiesce, int64_t g_lend_keep) {
    // Grammar (back-compat kept): `VRAM` = every card to start reserve; `VRAM <reserve_mib>` = every card;
    // `VRAM <reserve_mib> <dev>` = ONE card only (CUDA device id).
    std::vector<std::string> tk;
    { std::string t; for (char ch : (cmd.size() > 4 ? cmd.substr(4) : std::string()))
          if (ch == ' ' || ch == '\t') { if (!t.empty()) { tk.push_back(t); t.clear(); } } else t += ch;
      if (!t.empty()) tk.push_back(t); }
    const auto is_nonneg_int = [](const std::string& x) {
        if (x.empty()) return false;
        for (char ch : x) if (ch < '0' || ch > '9') return false;
        return true;
    };
    long long reserve = o.vram_reserve_mib;
    int dev_sel = -1;
    if (tk.empty()) { /* bare: start reserve, every card */ }
    else if (tk.size() == 1 && is_nonneg_int(tk[0])) { reserve = std::strtoll(tk[0].c_str(), nullptr, 10); }
    else if (tk.size() == 2 && is_nonneg_int(tk[0]) && is_nonneg_int(tk[1])) {
        reserve = std::strtoll(tk[0].c_str(), nullptr, 10);
        dev_sel = (int) std::strtoll(tk[1].c_str(), nullptr, 10);
    } else { e = "expected: VRAM [reserve_mib] [dev]"; return false; }
    if (!xcache.segmented()) {
        e = "VRAM needs an engine started with --vram-elastic (--serve)";
        return false;
    }
    if (src.complement_ready()) {
        e = "VRAM: not with the resident low-RAM mode (the cache holds experts RAM does not)";
        return false;
    }
    if (peer.valid()) { e = "VRAM: not with --peer-device"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    adapt_quiesce();                         // the adaptive tier's swaps in flight land first (async too)
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto t0 = Clock::now();
    struct VCard { strata::core::ExpertCache* c; int dev; int64_t lo, hi; PfPart* part; };
    std::vector<VCard> cards;
    cards.push_back({&xcache, 0, 0, stages.empty() ? (int64_t) g.n_layers : stages.front()->lb,
                     pf_parts.empty() ? nullptr : &pf_parts[0]});
    for (size_t i = 0; i < stages.size(); ++i)
        cards.push_back({&stages[i]->cache, stages[i]->dev, stages[i]->lb, stages[i]->le,
                         i + 1 < pf_parts.size() ? &pf_parts[i + 1] : nullptr});
    const int64_t want_free = (int64_t) reserve << 20;
    size_t free_b = 0, total_b = 0;
    std::string note;
    std::vector<int> sel;
    if (dev_sel == -1) {
        for (size_t i = 0; i < cards.size(); ++i) sel.push_back((int) i);
    } else {
        bool found = false;
        for (size_t i = 0; i < cards.size(); ++i)
            if (cards[i].dev == dev_sel) { sel.push_back((int) i); found = true; }
        if (!found) { e = "VRAM: no such device"; return false; }
    }
    for (int ci : sel) {
        VCard& cd = cards[(size_t) ci];
        const strata::core::OnDevice on(cd.dev);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const int64_t mapped = cd.c->mapped_bytes();
        if ((int64_t) fb < want_free) {
            const int64_t floor_slots = std::min<int64_t>(cd.c->full_slots(),
                g_lend_keep + (cd.part != nullptr && cd.part->first >= 0 ? part_slots(*cd.part, 256) : 0));
            const int64_t floor_b = cd.c->bytes_of(floor_slots);
            int64_t keep = mapped - (want_free - (int64_t) fb);
            if (keep < floor_b) {
                keep = floor_b;
                note = " (a cache keeps its smallest size: the prompt path's buffers)";
            }
            const bool shrunk = cd.c->shrink(keep, e);
            strata::core::evict_slots_past(host_res, cd.c->slots(), cd.lo, cd.hi, g.n_expert, vram_evicted);
            if (!shrunk) { relend(); res_upload(); return false; }
        } else if (mapped < cd.c->full_bytes()) {
            std::string gerr;
            if (!cd.c->grow(mapped + ((int64_t) fb - want_free), gerr)) note = " (" + gerr + ")";
            const int64_t live = cd.c->slots();
            std::vector<std::pair<int32_t, int32_t>> keep_out;
            for (const auto& [i, slot] : vram_evicted) {
                const int64_t layer = i / g.n_expert;
                if (layer < cd.lo || layer >= cd.hi) { keep_out.emplace_back(i, slot); continue; }
                if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
                int64_t pick = i;
                if (host_res[(size_t) i] >= 0) {
                    pick = -1;
                    float best = -1.0f;
                    for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                        const size_t j = (size_t) (layer * g.n_expert + ex);
                        if (host_res[j] >= 0) continue;
                        const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                        if (u > best) { best = u; pick = (int64_t) j; }
                    }
                }
                if (pick < 0) continue;
                const uint8_t* b = srcp->blob_stable(layer, pick % g.n_expert);
                if (b == nullptr || !cd.c->fill_slot_queued(slot, b, e,
                        (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(layer))) {
                    e = "VRAM: refilling a cache failed: " + e;
                    vram_evicted.swap(keep_out);
                    relend();
                    res_upload();
                    return false;
                }
                srcp->note_async_read(b, nullptr);
                host_res[(size_t) pick] = slot;
            }
            vram_evicted.swap(keep_out);
            if (!cd.c->sync_queued(e)) { e = "VRAM: " + e; relend(); res_upload(); return false; }
        }
    }
    relend();
    res_upload();
    cudaMemGetInfo(&free_b, &total_b);
    long long sum_slots = 0, sum_full = 0;
    int64_t sum_mapped = 0, sum_bytes = 0;
    std::string card_detail;
    long long dev_free = -1;
    for (const VCard& cd : cards) {
        const strata::core::OnDevice on(cd.dev);
        size_t f2 = 0, t2 = 0;
        cudaMemGetInfo(&f2, &t2);
        sum_slots += cd.c->slots();
        sum_full += cd.c->full_slots();
        sum_mapped += cd.c->mapped_bytes();
        sum_bytes += cd.c->full_bytes();
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s%d:%lld:%lld", card_detail.empty() ? "" : "|", cd.dev,
                      (long long) (cd.c->mapped_bytes() >> 20), (long long) (f2 >> 20));
        card_detail += buf;
        if (dev_sel >= 0 && cd.dev == dev_sel) dev_free = (long long) (f2 >> 20);
    }
    std::fprintf(stderr, "strata serve: VRAM %lld MiB kept free on each card: the expert caches hold %lld of %lld slots "
                         "(%.2f of %.2f GiB over %zu cache(s)), CUDA0 %lld MiB free now, prompt chunk %lld, in %.0f ms%s\n",
                 reserve, sum_slots, sum_full, (double) sum_mapped / 1073741824.0, (double) sum_bytes / 1073741824.0,
                 cards.size(), (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    std::string extra = " cards=" + card_detail;
    if (dev_sel >= 0) {
        char d[80];
        std::snprintf(d, sizeof d, " device=%d vram_free_on_device_mib=%lld", dev_sel, dev_free);
        extra += d;
    }
    std::printf("VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld expert_cache_mib=%lld "
                "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld%s\n", reserve,
                sum_slots, sum_full, (long long) (sum_mapped >> 20), (long long) (sum_bytes >> 20),
                (long long) (free_b >> 20), (long long) o.prefill_chunk, extra.c_str());
    return true;
}

bool serve_elastic_command(const std::string& cmd, std::string& e, const Options& o,
                           void*& vision_pad, int& vision_pad_mib) {
    const bool release = cmd.rfind("ELASTIC_RELEASE", 0) == 0;
    long long arm_mib = o.vision_elastic_mib;
    if (!release) {
        const std::string rest = cmd.size() > 11 ? cmd.substr(11) : "";
        for (char ch : rest)
            if (ch != ' ' && (ch < '0' || ch > '9')) { e = "expected: ELASTIC_ARM [mib]"; return false; }
        if (!rest.empty()) arm_mib = std::strtoll(rest.c_str(), nullptr, 10);
        if (arm_mib <= 0) { e = "expected: ELASTIC_ARM [mib]"; return false; }
    }
    if (o.vision_elastic_mib <= 0 && vision_pad_mib <= 0) {
        e = "ELASTIC: the engine has no pad (start with --vision-elastic-mib)";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("ELASTIC: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    if (release) {
        if (vision_pad != nullptr) {
            const cudaError_t fe = cudaFree(vision_pad);
            if (fe != cudaSuccess) {
                (void) cudaGetLastError();   // clear the sticky error: the serve goes on either way
                e = std::string("ELASTIC: the release failed: ") + cudaGetErrorString(fe);
                return false;
            }
            vision_pad = nullptr;
        }
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "strata serve: ELASTIC_RELEASE: the pad is out, CUDA0 %lld MiB free, in %.0f ms\n",
                     (long long) (free_b >> 20),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        std::printf("ELASTIC released vram_free_mib=%lld\n", (long long) (free_b >> 20));
    } else {
        if (vision_pad != nullptr && vision_pad_mib != (int) arm_mib) {   // a re-arm at another size
            if (cudaFree(vision_pad) != cudaSuccess) (void) cudaGetLastError();
            vision_pad = nullptr;
        }
        if (vision_pad == nullptr) {
            const cudaError_t pe = cudaMalloc(&vision_pad, (size_t) arm_mib << 20);
            if (pe != cudaSuccess) {
                (void) cudaGetLastError();   // the failed call leaves a sticky error: clear it before the reads
                vision_pad = nullptr;
                cudaMemGetInfo(&free_b, &total_b);
                e = "ELASTIC: the arm failed (" + std::string(cudaGetErrorString(pe)) + ", " +
                    std::to_string((long long) (free_b >> 20)) + " MiB free)";
                return false;
            }
            vision_pad_mib = (int) arm_mib;
        }
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "strata serve: ELASTIC_ARM: the pad held (%d MiB), CUDA0 %lld MiB free, in %.0f ms\n",
                     vision_pad_mib, (long long) (free_b >> 20),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        std::printf("ELASTIC armed mib=%d vram_free_mib=%lld\n", vision_pad_mib, (long long) (free_b >> 20));
    }
    std::fflush(stdout);
    return true;
}

}  // namespace strata::program::generate_internal
