// src/program/generate_sampling_draft.cpp - sampling logprobs, draft/lookup setup, gated proposal, and draft-cost helpers peeled from generate.cpp.
#include "generate_internal.hpp"

#include "strata/core/gated_proposal.hpp"
#include "strata/core/lookup_default.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <system_error>
#include <vector>

namespace strata::program::generate_internal {

// STRATA_DF2_TAP_DUMP=FILE (research, off by default): every prompt tap batch the DFlash2 context takes is appended to FILE as
// int64 pos0, int64 rows, then rows x floats_per_row float32 (the tap rows [rows][taps][n_embd]), for the layer-major / chunk-major
// equivalence test (DF-08).  Nothing runs without the variable.
void df2_tap_dump(const float* dev, int64_t rows, int64_t pos0, int64_t floats_per_row) {
    static const char* path = std::getenv("STRATA_DF2_TAP_DUMP");
    if (path == nullptr || path[0] == '\0' || rows <= 0) return;
    std::vector<float> h((size_t) (rows * floats_per_row));
    if (cudaMemcpy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (std::FILE* f = std::fopen(path, "ab")) {
        std::fwrite(&pos0, 8, 1, f);
        std::fwrite(&rows, 8, 1, f);
        std::fwrite(h.data(), sizeof(float), h.size(), f);
        std::fclose(f);
    }
}

// logprobs=K / allowed=...: one `LP` line for the token just emitted, from `ver`'s head
// logits for the window row it came from (before sampling, penalties and temperature).
// Format matches the SYCL port's LP line so one server-side reader serves both.
// Called only when the request asked (`req_logprobs >= 0`): a request without logprobs never reaches it, so the
// default path does no work for this and prints exactly what it printed before.
void emit_lp_line(const strata::core::Verifier& ver, int t, int32_t token, int k,
                  const std::vector<int32_t>& allowed) {
    if (k < 0) return;
    static std::vector<float> row;
    row.resize((size_t) ver.vocab());
    if (!ver.copy_logits(t, row.data()) || token < 0 || (size_t) token >= row.size()) {
        std::printf("LP nan\n");
        return;
    }
    float mx = -INFINITY;
    for (const float v : row) mx = std::max(mx, v);
    double se = 0.0;
    for (const float v : row) se += std::exp((double) v - (double) mx);
    const double lse = (double) mx + std::log(se);
    std::printf("LP %.6f", (double) row[(size_t) token] - lse);
    if (!allowed.empty()) {
        // Only the ids the caller named; the server renormalises over them, which is what allowed_token_ids means.
        // The server refuses an id past the vocabulary with a 400 only when it can read the vocabulary size from the
        // tokenizer.  The engine's own vocab() is the authority: an id past it is left off the line, so the logits
        // are never read out of bounds.
        for (const int32_t id : allowed) {
            if (id == token || id < 0 || (int64_t) id >= ver.vocab()) continue;
            std::printf(" %d:%.6f", (int) id, (double) row[(size_t) id] - lse);
        }
        std::printf("\n");
        return;
    }
    if (k > 0) {
        static std::vector<int32_t> ord;
        ord.resize(row.size());
        for (size_t v = 0; v < row.size(); ++v) ord[v] = (int32_t) v;
        const int kk = std::min<int>(k, (int) row.size());
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int32_t a, int32_t b) { return row[(size_t) a] > row[(size_t) b]; });
        for (int j = 0; j < kk; ++j)
            std::printf(" %d:%.6f", ord[(size_t) j], (double) row[(size_t) ord[(size_t) j]] - lse);
    }
    std::printf("\n");
}

// --lookup-chain: the context's last tokens for the draft sources (at most 64), the MTP's pending drafts last
// The window sizes the draft policy may give a lookup or chained window: every size up to --spec, unless
// --lookup-max-t is on - then the MTP's own sizes and --lookup-sizes (default MTP+1, MTP+2 and --spec).
unsigned lookup_size_mask(const Options& o) {
    if (o.lookup_max_t <= 0) return ~0u;
    const int s_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
    unsigned m = 0;
    for (int t = 1; t <= s_mtp; ++t) m |= 1u << t;
    if (o.lookup_sizes.empty()) {
        for (int t : {s_mtp + 1, s_mtp + 2, o.spec})
            if (t <= o.spec) m |= 1u << t;
    } else {
        size_t at = 0;
        while (at < o.lookup_sizes.size()) {
            const int t = std::atoi(o.lookup_sizes.c_str() + at);
            if (t >= 2 && t <= o.spec) m |= 1u << t;
            const size_t c = o.lookup_sizes.find(',', at);
            if (c == std::string::npos) break;
            at = c + 1;
        }
    }
    return m;
}

std::string size_list(unsigned m, int max_t) {
    std::string r;
    for (int t = 1; t <= max_t; ++t)
        if ((m >> t) & 1u) r += (r.empty() ? "" : ",") + std::to_string(t);
    return r;
}

int chain_tail(const strata::spec::SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min((int) h.size(), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return (int) tail.size();
}

// --lookup-chain: the registered extra draft sources (strata/spec/draft_source.hpp) see the committed context too
void extra_sources_reset() {
    for (auto& src : strata::spec::extra_draft_sources()) src->reset();
}

void extra_sources_append(const int32_t* t, size_t n) {
    for (auto& src : strata::spec::extra_draft_sources()) src->append(t, n);
}

/// --draft-costs: what a learned draft cost table is valid for.  The engine version and backend, every visible card (name, compute
/// capability, memory), the driver and runtime versions, the adaptive tier's timing switches and the cost-aware window, and the
/// engine's own command line (a file argument by its name and size, so a moved install keeps its table and another model file does
/// not), without the table's own flags.  Any change re-learns the table once; nothing in it changes from start to start.
std::string draft_costs_key(int argc, char** argv, const std::string& extra, bool spec_cost, bool nowait, int lag) {
    std::string k = "engine " STRATA_VERSION;
#if defined(STRATA_GPU_METAL)
    k += "|metal";
#elif defined(STRATA_USE_HIP)
    k += "|hip";
#else
    k += "|cuda";
#endif
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { n = 0; (void) cudaGetLastError(); }
    k += "|cards " + std::to_string(n);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        k += std::string("|") + prop.name + " cc " + std::to_string(prop.major) + "." + std::to_string(prop.minor) + " " +
             std::to_string((unsigned long long) (prop.totalGlobalMem >> 20)) + " MiB";
    }
#if !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int drv = 0, rt = 0;
    if (cudaDriverGetVersion(&drv) != cudaSuccess) { drv = 0; (void) cudaGetLastError(); }
    if (cudaRuntimeGetVersion(&rt) != cudaSuccess) { rt = 0; (void) cudaGetLastError(); }
    k += "|driver " + std::to_string(drv) + " runtime " + std::to_string(rt);
#endif
    k += std::string("|nowait ") + (nowait ? "1" : "0") + " lag " + std::to_string(lag) + " spec_cost " + (spec_cost ? "1" : "0");
    k += "|args";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--draft-costs" || a == "--draft-costs-key") { ++i; continue; }
        std::error_code ec;
        const std::filesystem::path p(std::u8string(a.begin(), a.end()));
        const size_t cut = a.find_last_of("/\\");
        std::string base = cut == std::string::npos ? a : a.substr(cut + 1);
        if (base.empty() && cut != std::string::npos) base = a;   // a path ending in a separator: keep it whole
        if (a.size() > 1 && a[0] != '-' && std::filesystem::is_regular_file(p, ec)) {
            const auto sz = std::filesystem::file_size(p, ec);
            k += " " + base + ":" + std::to_string(ec ? 0ull : (unsigned long long) sz);
        } else if (a.size() > 1 && a[0] != '-' && std::filesystem::is_directory(p, ec)) {
            k += " " + base + "/";
        } else {
            k += " " + a;
        }
    }
    if (!extra.empty()) k += "|server " + extra;
    return k;
}

// STRATA_SPEC_PROB=1 with the default (pick) gate: a draft that fails the confidence gate is still a proposal attempt, and the
// verifier gets the gated measure (core/gated_proposal.hpp).  That is exact only where the window choice cannot see a draw or a
// timing that the next rounds draw again.  Where it cannot be kept, say why and return false: the caller keeps the older rule
// (a warning, not a refusal).
bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                           int window, double min_p) {
    const char* why = nullptr;
#if defined(STRATA_GPU_METAL)
    why = "the Metal engine has no gated verifier";
#endif
    if (why == nullptr && !serial_single_device) why = "it needs serial decode on one device";
    if (why == nullptr && (lookup_chain != 0 || adapt_swaps != 0 || pcie_share))
        why = "it needs --lookup-chain 0, --adapt-swaps 0 and --pcie-frac 0";
    if (why == nullptr && own_window_rule) why = "STRATA_SPEC_COST, STRATA_SPEC_T_CYCLE, DFlash2 and --spec-corrupt change the window by their own rule";
    if (why == nullptr && window > strata::core::gated::kRows) why = "the window is wider than 8 rows";
    if (why == nullptr && (!std::isfinite(min_p) || min_p < 0.0)) why = "--spec-min-p must be a finite number >= 0";
    if (why == nullptr) return true;
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "strata: STRATA_SPEC_PROB=1 keeps the older acceptance rule in this run (%s). That rule's output "
                             "distribution is off when the confidence gate fails; STRATA_SPEC_PROB_GATE=top is exact here.\n", why);
    }
    return false;
}

// A draft at MTP cell c is sampled at counter c+1. The next target starts
// there and needs one final cell for its bonus. Cap BEFORE any proposal draw;
// a zero budget therefore means no attempt, never a discarded failed NULL.
GatedDraftLimit::GatedDraftLimit(strata::core::MtpDrafter& mtp, bool active, int configured_mtp,
                                 int64_t next_target_pos, int64_t context_end)
    : mtp_(mtp), active_(active), configured_(configured_mtp - 1) {
    if (active_) {
        const int64_t room = std::max<int64_t>(0, context_end - next_target_pos);
        mtp_.set_max_drafts((int) std::min<int64_t>(configured_, std::max<int64_t>(0, room - 1)));
    }
}

GatedDraftLimit::~GatedDraftLimit() {
    if (active_) mtp_.set_max_drafts(configured_);
}

// Prepare one gated window from the last successful producer result. Context room
// is fixed before consulting D; the producer was already capped before drawing.
// No max_new/output-cap shortening: the ordinary emission loop owns that limit.
bool prepare_gated_window(strata::core::gated::Packet& packet,
                          int gen_generated, int gen_budget,
                          strata::spec::SuffixDrafter& suffix, const strata::spec::DraftPolicy& policy,
                          bool suffix_enabled, bool initial, int room, int configured_mtp,
                          int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                          const float* scores, int32_t* suffix_tokens, int& match, std::string& err) {
    if (room < 1 || gen_budget < 0 || gen_generated < 0 ||
        gen_generated > gen_budget || gen_budget >= room) {
        err = "gated proposal: invalid context room or producer result";
        return false;
    }
    strata::core::gated::RootChoice root;
    match = 0;
    if (suffix_enabled && !initial && room > 1) {
        const int k = suffix.propose(room - 1, suffix_tokens);
        match = suffix.last_match();
        if (k > 0) {
            // Prefix/configuration only: never inspect a draw or its gated width.
            const auto pick = policy.choose(std::min(configured_mtp, room), k, match);
            root.eligible = pick.lookup;
            root.rescue_id = suffix_tokens[0];
            root.window = pick.t;
        }
    }
    if (!strata::core::gated::make_packet(packet, q, drafts, scores, gen_generated, gen_budget,
                                         room, vocab, threshold, initial, root)) {
        err = std::string("gated proposal: ") + packet.error;
        return false;
    }
    return true;
}

bool resolve_spec_lookup_config(Options& o, bool multi_gpu) {
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer; the draft policy (strata/spec/draft_policy.hpp) takes one only where it pays. Code
    // edits +6-11%, ordinary text unchanged (bench/results/2026-09-27-spec). --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // kVerifyMaxT
    }
    // --lookup-max-t N: lookup windows up to N tokens, the MTP's stay at --spec.  Not given: 12 where the pr-nv2 runs measured it (serve, one GPU, the 8-row
    // build: rewrites and agent edit turns +11..14%, prose and code within noise); --lookup-max-t 0 or STRATA_LOOKUP_MAX_T=0 turns it off.  The wide
    // builds (HIP, 16 rows), a layer split, --batch, DFlash2 and --lookup-chain keep the old windows.
    if (o.lookup_max_t < 0) {
        const char* lme = std::getenv("STRATA_LOOKUP_MAX_T");
        const bool env_off = lme != nullptr && lme[0] == '0';
        const bool narrow = strata::kernels::kVerifyMaxT == strata::kernels::kVerifyNarrowT;
        strata::core::LookupDefaultIn ld;
        ld.env_off = env_off, ld.narrow_window = narrow, ld.serve = o.serve, ld.multi_gpu = multi_gpu;
        ld.layer_split = !o.layer_split.empty(), ld.batch = o.batch > 1, ld.dflash2 = o.draft == "dflash2";
        ld.lookup_chain = o.lookup_chain > 0, ld.suffix_draft = o.suffix_draft > 0, ld.spec_at_least_2 = o.spec >= 2;
#if defined(STRATA_GPU_METAL)
        ld.metal_build = true;   // (Metal's windows hold 8 rows and it has no 12-row window: "metal window: window size out of range")
#endif
        o.lookup_max_t = strata::core::default_lookup_max_t(ld);
    }
    // #6747: STRATA_GDN_SPLIT=1 (the sm_70 table's) holds kVerifyMaxT rows and has no batched commit, so it cannot run a lookup window past
    // kVerifyMaxT: the 12-token default of the 8-row build ended the engine on the first request.  Drop the table's switch, or (a user's own
    // STRATA_GDN_SPLIT=1) clamp the lookup window; never exit.
    if (o.lookup_max_t > (int) strata::kernels::kVerifyMaxT) {
        const char* gs = std::getenv("STRATA_GDN_SPLIT");
        const auto fix = strata::core::gdn_split_window_fix(gs != nullptr && gs[0] == '1', strata::core::gdn_split_is_default(),
                                                           o.lookup_max_t, (int) strata::kernels::kVerifyMaxT);
        if (fix.drop_default_split) {
#if defined(_WIN32)
            _putenv_s("STRATA_GDN_SPLIT", "");
#else
            unsetenv("STRATA_GDN_SPLIT");
#endif
            strata::core::gdn_split_default_flag() = false;
            std::fprintf(stderr, "strata generate: STRATA_GDN_SPLIT=1 (the sm_70 default) is dropped: a --lookup-max-t %d window is wider than this build's %d rows "
                                 "and needs the batched GDN commit (STRATA_GDN_SPLIT=1 with --lookup-max-t %d, or a -DSTRATA_WINDOW_MAX_T=16 build, keeps the switch)\n",
                         o.lookup_max_t, (int) strata::kernels::kVerifyMaxT, (int) strata::kernels::kVerifyMaxT);
        } else if (fix.lookup_max_t != o.lookup_max_t) {
            std::fprintf(stderr, "strata generate: STRATA_GDN_SPLIT=1 holds %d rows per window: --lookup-max-t %d is clamped to %d (unset STRATA_GDN_SPLIT for the wide window)\n",
                         (int) strata::kernels::kVerifyMaxT, o.lookup_max_t, fix.lookup_max_t);
            o.lookup_max_t = fix.lookup_max_t;
        }
    }
    if (o.lookup_max_t > 0 && o.suffix_draft > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        o.spec = std::max(o.spec, std::min(o.lookup_max_t, strata::kernels::kVerifyLongT));
    }
    // --lookup-chain (opt-in): the MTP keeps its windows; a lookup chained after its drafts may lengthen one by up to K.
    // Sized from the cap actually in force: the suffix block above may already have raised --spec to --spec+2, so sizing
    // from mtp_max_t left K=1 and K=2 with a window identical to not passing the flag at all.
    if (o.lookup_chain > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        const int chain_base = o.spec;
        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));  // kVerifyNarrowT
    }
    // A speculative (solo) window holds at most kVerifyNarrowT rows: the hand-offs, the penalty history and the drafters'
    // buffers are sized for that.  Only a plain --batch forms the wider windows of a build with kVerifyMaxT > 8.
    // (--lookup-max-t: a prompt-lookup window may be longer, up to kVerifyLongT; the MTP drafts stay at mtp_max_t)
    const int spec_cap = o.lookup_max_t > 0 && o.suffix_draft > 0 ? (int) strata::kernels::kVerifyLongT
                                                                  : (int) strata::kernels::kVerifyNarrowT;
    if (o.spec > spec_cap) {
        std::fprintf(stderr, "strata generate: --spec %d: a speculative window holds 2..%d tokens\n", o.spec, spec_cap);
        return false;
    }
    // dflash2-kern: right after the start the resident experts are the profile's, not this text's; a speculative round carries
    // 2-5 tokens, so the adaptive tier (one swap round per adapt_every VERIFY rounds) learned the text 2-5 times slower per
    // token.  For the first STRATA_SPEC_ADAPT_WARM rounds it swaps every STRATA_SPEC_ADAPT_EVERY rounds (set per card by
    // nv_defaults, where measured); later the normal interval.  An explicit --adapt-every is kept as it is.
    if (!o.adapt_every_given && o.spec >= 2 && o.adapt_every > 0) {
        const char* e = std::getenv("STRATA_SPEC_ADAPT_EVERY");
        const char* w = std::getenv("STRATA_SPEC_ADAPT_WARM");
        const int n = e ? std::atoi(e) : 0;
        const long long wr = w ? std::atoll(w) : 0;
        if (n > 0 && n < o.adapt_every && wr > 0) { o.adapt_warm_every = n; o.adapt_warm_rounds = wr; }
    }
    return true;
}

void init_draft_costs(const Options& o, int argc, char** argv, bool spec_cost, bool nowait, int lag,
                      bool dc_pcie_ok, int64_t draft_cost_rounds,
                      strata::spec::DraftPolicy& policy, strata::spec::CostFile& dc_file,
                      DraftCostInit& out,
                      const std::function<void(const strata::spec::CostFile&)>& apply_shares) {
    if (o.draft_costs.empty() || policy.fixed()) return;
    out.key = draft_costs_key(argc, argv, o.draft_costs_key, spec_cost, nowait, lag);
    strata::spec::CostFile cf;
    std::string why;
    // a machine with no table (a new engine, driver, model or setting discards the file) builds one from the rounds of its normal requests, with live
    // costs deciding meanwhile: no learning stretch.  The old one-start stretch (forced filler windows, a burst of requests) runs only for the test
    // harnesses that set STRATA_DRAFT_COSTS_LEARN=1; the server and the launcher never do.
    const char* dc_lv = std::getenv("STRATA_DRAFT_COSTS_LEARN");
    const bool dc_force_learn = dc_lv != nullptr && dc_lv[0] == '1';
    const bool dc_read_ok = strata::spec::read_cost_file(o.draft_costs, out.key, cf, why);
    if (dc_read_ok && cf.fresh) {   // a file of the passive stretch: the real rounds collected so far
        dc_file = cf;
        policy.start_passive(cf, policy.top_size());
        out.calib = true;
        std::fprintf(stderr, "strata serve: draft costs: this machine's table is being built from real requests (%s; %d requests so far): live costs "
                             "decide until every window size has %d own rounds or %d requests have run\n",
                     o.draft_costs.c_str(), cf.reqs, strata::spec::DraftPolicy::kCalibN, strata::spec::DraftPolicy::kCalibReqs);
    } else if (!dc_read_ok && !dc_force_learn) {   // no table yet
        cf.key = out.key;
        cf.fresh = true;
        dc_file = cf;
        policy.start_passive(cf, policy.top_size());
        out.calib = true;
        std::fprintf(stderr, "strata serve: draft costs: no table for this machine yet (%s: %s): it is built from real requests, live costs decide "
                             "until every window size has %d own rounds or %d requests have run\n",
                     o.draft_costs.c_str(), why.c_str(), strata::spec::DraftPolicy::kCalibN, strata::spec::DraftPolicy::kCalibReqs);
    } else if (dc_read_ok) {
        std::string sizes;
        for (int k = 0; k < strata::spec::CostLearner::kCtxBuckets; ++k)
            if (!cf.tables[(size_t) k].empty()) {
                policy.set_fixed_costs(cf.tables[(size_t) k].data(), (int) cf.tables[(size_t) k].size(), k);
                sizes += (sizes.empty() ? "" : ", ") + std::to_string(cf.tables[(size_t) k].size());
            }
        dc_file = cf;
        policy.start_calibration(cf.state_effect, cf.real, cf.cal, cf.real_cost, cf.reqs);
        out.calib = policy.calibrating();
        if (policy.table_held()) out.shares_due = true;   // a held table leaves the shares live too: they are fixed when the table takes over
        else apply_shares(cf);
        std::string extra = cf.cpu_share >= 0.0 ? "; CPU prompt share " + std::to_string(cf.cpu_share).substr(0, 4) : "";
        if (dc_pcie_ok && cf.pcie_frac >= 0.0) {   // PcieAuto's settled share: fixed, no refinement in this run
            extra += "; PCIe share " + std::to_string(cf.pcie_frac).substr(0, 4);
        } else if (dc_pcie_ok) {   // a file from before the stored PCIe share: refined as before, then written into the file
            out.pcie_pending = true;
            extra += "; PCIe share: refined in this run, then stored";
        }
        if (out.calib && policy.table_held())
            std::fprintf(stderr, "strata serve: draft costs: this machine's table is loaded (%s; window sizes %s%s), not used yet: the "
                                 "windows follow live costs until every size is calibrated against real requests (or 100 requests have run)\n",
                         o.draft_costs.c_str(), sizes.c_str(), extra.c_str());
        else if (out.calib)
            std::fprintf(stderr, "strata serve: draft costs: this machine's table is used (%s; window sizes %s%s); sizes real requests have not "
                                 "reached yet keep collecting rounds and change the table once when they have their own\n",
                         o.draft_costs.c_str(), sizes.c_str(), extra.c_str());
        else
            std::fprintf(stderr, "strata serve: draft costs: this machine's table is used (%s; window sizes %s%s): the same request "
                                 "gives the same tokens on every start\n", o.draft_costs.c_str(), sizes.c_str(), extra.c_str());
    } else {
        policy.set_learning(true);
        out.learning = true;
        std::fprintf(stderr, "strata serve: draft costs: learning this machine's table (%s: %s); it is written after about "
                             "%lld timed rounds and used from then on\n", o.draft_costs.c_str(), why.c_str(), (long long) draft_cost_rounds);
    }
}

void seed_spec_cost_table(strata::spec::DraftPolicy& policy, bool spec_cost) {
    if (const char* tab = std::getenv("STRATA_SPEC_COST_TABLE"); spec_cost && tab != nullptr && tab[0] != '\0') {
        // "T1,T2,..;T1,T2,..;T1,..": the row costs of the 3 context buckets (< 6K, < 24K, longer); one list seeds the first
        double ms[strata::spec::DraftPolicy::kMaxT] = {};
        int n = 0, bucket = 0;
        for (const char* q = tab; *q != '\0' && bucket < strata::spec::DraftPolicy::kCtxBuckets;) {
            if (n < strata::spec::DraftPolicy::kMaxT) ms[n++] = std::atof(q);
            while (*q != '\0' && *q != ',' && *q != ';') ++q;
            const bool end_list = *q == ';' || *q == '\0';
            if (*q != '\0') ++q;
            if (end_list) {
                policy.seed_costs(ms, n, 6.0, bucket++);
                n = 0;
            }
        }
    }
}

}  // namespace strata::program::generate_internal
