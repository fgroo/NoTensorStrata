// src/inkling2mini/main.cpp - the Inkling-2-Mini serve entry: serve/server.py's engine protocol
// (READY / GEN <max_new> key=value ... <ids> / PP / T / DONE / STOP), the chunked prompt path
// (forward_tokens, the carry-fixed one) and the per-token decode path (forward_token, the graph).
#include "strata/inkling2/main.hpp"
#include "inkling2mini_env.hpp"

#include "strata/inkling2/model.hpp"
#include "strata/inkling2/forward.hpp"
#include "strata/inkling2/dflash2.hpp"

namespace { cudaStream_t eng_stream() { return strata::inkling2::explicit_stream(nullptr); } }

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace strata::inkling2 {
namespace {

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

constexpr int EOS_ID = 200006;

// temp/top_p/top_k/min_p/seed; greedy when temperature <= 0 (the server does not forward temperature=0)
struct Sampler {
    double temp = 0.0, top_p = 1.0, min_p = 0.0;
    int top_k = 0;
    uint64_t seed = 0;
    bool has_seed = false;
    std::mt19937_64 rng{1030u};

    int sample(const float* logits, int V) {
        if (temp <= 0.0) {
            int am = 0;
            for (int i = 1; i < V; ++i) if (logits[i] > logits[am]) am = i;
            return am;
        }
        if (has_seed) rng.seed(seed);
        static thread_local std::vector<double> p;
        p.resize((size_t)V);
        double mx = -1e30;
        for (int i = 0; i < V; ++i) mx = std::max(mx, (double)logits[i]);
        double sum = 0;
        for (int i = 0; i < V; ++i) { p[(size_t)i] = std::exp(((double)logits[i] - mx) / temp); sum += p[(size_t)i]; }
        for (int i = 0; i < V; ++i) p[(size_t)i] /= sum;
        std::vector<int> keep;
        keep.reserve(64);
        if (top_k > 0) {   // the top-k candidates, largest first
            std::vector<int> idx((size_t)V);
            for (int i = 0; i < V; ++i) idx[(size_t)i] = i;
            std::partial_sort(idx.begin(), idx.begin() + std::min(top_k, V), idx.end(),
                              [&](int a, int b) { return p[(size_t)a] > p[(size_t)b]; });
            keep.assign(idx.begin(), idx.begin() + std::min(top_k, V));
        } else {
            for (int i = 0; i < V; ++i) keep.push_back(i);
        }
        double pmax = 0;
        for (int id : keep) pmax = std::max(pmax, p[(size_t)id]);
        if (min_p > 0.0) {
            std::vector<int> f;
            for (int id : keep) if (p[(size_t)id] >= min_p * pmax) f.push_back(id);
            keep.swap(f);
        }
        if (top_p < 1.0) {
            std::sort(keep.begin(), keep.end(), [&](int a, int b) { return p[(size_t)a] > p[(size_t)b]; });
            double acc = 0;
            std::vector<int> f;
            for (int id : keep) { f.push_back(id); acc += p[(size_t)id]; if (acc >= top_p) break; }
            keep.swap(f);
        }
        double rest = 0;
        for (int id : keep) rest += p[(size_t)id];
        if (rest <= 0 || keep.empty()) {
            int am = 0;
            for (int i = 1; i < V; ++i) if (logits[i] > logits[am]) am = i;
            return am;
        }
        std::uniform_real_distribution<double> u(0.0, rest);
        const double r = u(rng);
        double acc = 0;
        for (int id : keep) { acc += p[(size_t)id]; if (r <= acc) return id; }
        return keep.back();
    }
};

struct Request {
    int max_new = 64;
    double temp = 0.0, top_p = 1.0, min_p = 0.0;
    int top_k = 0;
    uint64_t seed = 0;
    bool has_seed = false;
    std::vector<int> ids;
};

// ---- the Part-2.5 spec-loop config (the ink config's "dflash2" block, passed as engine args) ----
struct DFlash2Cfg {
    std::string dir;          // empty: the spec loop is off (today's serve exactly)
    float temp = 0.0f;        // 0 = greedy verify; > 0 the lossless rejection sampler
    float survival = 0.0f;    // 0 = off; else T snaps to {3, 5, 8}
    bool auto_solo = false;   // the EMA guard's cooldown rounds
};

// the EMA guard: N consecutive rounds under solo*1.02 -> a solo cooldown (the walk's form)
struct AutoSolo {
    float solo_rate = 0.f, ema = 0.f;
    int below = 0, cooldown = 0;
    bool solo_round() const { return cooldown > 0; }
    void end_round(double tok_per_ms) {
        if (cooldown > 0) { if (--cooldown == 0) below = 0; return; }
        ema = 0.2f * (float) tok_per_ms + 0.8f * ema;
        if (ema < solo_rate * 1.02f) { if (++below >= 4) { cooldown = 16; below = 0; } }
        else below = 0;
    }
};

// parse `GEN <max_new> key=value ... id,id,...`; unknown keys are skipped (their value is a single token
// unless it contains '=' or starts with a digit/dash - the server only sends key=float/int pairs)
bool parse_gen(const std::string& line, Request& rq) {
    size_t i = 3;
    while (i < line.size() && line[i] == ' ') ++i;
    if (i >= line.size() || !std::isdigit((unsigned char)line[i])) return false;
    rq = Request{};
    rq.max_new = std::atoi(line.c_str() + i);
    while (i < line.size() && std::isdigit((unsigned char)line[i])) ++i;
    std::string ids_tok;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        if (i >= line.size()) break;
        const size_t j = line.find(' ', i);
        const std::string tok = line.substr(i, j == std::string::npos ? std::string::npos : j - i);
        i = j == std::string::npos ? line.size() : j + 1;
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) {
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature") rq.temp = std::atof(v.c_str());
            else if (k == "top_p") rq.top_p = std::atof(v.c_str());
            else if (k == "top_k") rq.top_k = std::atoi(v.c_str());
            else if (k == "min_p") rq.min_p = std::atof(v.c_str());
            else if (k == "seed") { rq.seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10); rq.has_seed = true; }
            continue;   // unknown keys (ckpt, pin, img_keys, ...) are ignored
        }
        if (ids_tok.empty()) ids_tok = tok;
        else ids_tok += "," + tok;
    }
    if (ids_tok.empty()) return false;
    size_t b = 0;
    while (b <= ids_tok.size()) {
        size_t c = ids_tok.find(',', b);
        if (c == std::string::npos) c = ids_tok.size();
        if (c > b) rq.ids.push_back(std::atoi(ids_tok.substr(b, c - b).c_str()));
        b = c + 1;
    }
    return !rq.ids.empty();
}

int serve_loop(Inkling2Model& model, int ctx, int chunk, const DFlash2Cfg& df, bool images_cap) {
    ForwardState st;
    const int V = model.pack().geo().n_vocab;
    // Envelope shared with ink_serve.h / terminal/serve/server.py: pack backend is single-session with hold=0.
    std::printf("INFO engine=inkling2 kv=q8-pages ctx=%d chunk=%d vocab=%d sessions=1 batch_slots=1 parallel=1 shared_prefix=0 hold=0 images=%d\n",
                ctx, chunk, V, images_cap ? 1 : 0);
    std::printf("READY %d stop\n", ctx);
    std::fflush(stdout);
    std::atomic<bool> stop{false};
    {   // the state lives for the engine's whole life: a fresh conversation is a reset (the cheap
        // form - the per-request rebuild's 1.3 GiB of alloc/free cost ~80 s under memory pressure)
        SessionConfig cfg;
        cfg.max_ctx = ctx;
        std::string perr;
        if (!st.init(cfg, model.pack().geo(), perr)) {
            std::fprintf(stderr, "inkling2 serve: state: %s\n", perr.c_str());
            return 1;
        }
    }
    // the serve decodes EAGER: this ROCm's graph-exec replay faults (a context-fatal IMA on the
    // 2nd replay of the decode exec - see forward_token's replay-fault note). The eager decode is
    // the only safe mode; the dflash2 verify graphs are separate execs and unaffected.
#ifdef _WIN32
    _putenv_s("STRATA_INKLING2MINI_LOOP_NO_GRAPH", "1");
#else
    setenv("STRATA_INKLING2MINI_LOOP_NO_GRAPH", "1", 1);
#endif
    std::mutex mu;
    std::deque<std::string> lines;
    std::condition_variable cv;
    bool eof = false;
    std::thread reader([&] {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") { stop.store(true); continue; }
            std::lock_guard<std::mutex> lk(mu);
            lines.push_back(l);
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    });
    int rc = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return eof || !lines.empty(); });
            if (lines.empty()) { rc = 0; break; }
            line = lines.front();
            lines.pop_front();
        }
        std::fprintf(stderr, "inkling2 serve: got line: %.140s\n", line.c_str());
        if (line.rfind("GEN", 0) != 0) {   // VRAM (no elastic), INFO queries etc.: nothing to answer
            std::printf("ERR expected GEN\n");
            std::fflush(stdout);
            continue;
        }
        Request rq;
        if (!parse_gen(line, rq) || (int)rq.ids.size() + 1 > ctx) {
            std::printf("DONE 0 0 0.0 0.0 length 0 0 0 0 0 0 0 0.0 0 0\n");
            std::fflush(stdout);
            continue;
        }
        stop.store(false);
        std::vector<float> logits((size_t)V);
        std::string err;
        cudaStream_t s = eng_stream();
        st.reset(s);   // ordered with the engine's stream: the next prompt's kernels wait for the zeroing
        cudaGetLastError();   // any pending error (the previous request's tail, the reset's enqueues)
                              // must not poison this request's first launch check
        const auto t0 = std::chrono::steady_clock::now();
        double prompt_ms = 0;
        bool dead = false;
        Sampler smp;
        smp.temp = rq.temp; smp.top_p = rq.top_p; smp.top_k = rq.top_k; smp.min_p = rq.min_p;
        smp.seed = rq.seed; smp.has_seed = rq.has_seed;
        int produced = 0;
        std::string finish = "length";
        static const bool dbg5 = INKLING2MINI_GETENV("STRATA_INKLING2MINI_SERVE_TOP5", "STRATA_INKLING_SERVE_TOP5") != nullptr;
        auto top5s = [&](const float* lg) {
            std::vector<int> idx((size_t)V);
            for (int i = 0; i < V; ++i) idx[(size_t)i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            std::string s5;
            for (int k = 0; k < 5; ++k) s5 += " " + std::to_string(idx[(size_t)k]) + "(" + std::to_string(lg[idx[(size_t)k]]) + ")";
            return s5;
        };
        std::string gen_ids;
        int spec_rounds = 0;
        bool spec = !df.dir.empty();
        DFlash2Drafter dft;
        auto emit = [&](int tok) {
            std::printf("T %d\n", tok);
            gen_ids += " " + std::to_string(tok);
            std::fflush(stdout);
            ++produced;
        };
        // the spec rounds emit as ONE burst: the round's confirmed tokens (the accepted drafts +
        // the bonus) in a single 'R n id,id,...' line - the per-token T-lines' pipe + read + HTTP
        // chunk overhead was the measured ~10 ms/token between the bench and the serve. The solo
        // posture keeps single T-lines (a solo round commits one token).
        static const bool burst_on = INKLING2MINI_GETENV("STRATA_INKLING2MINI_SERVE_BURST", "STRATA_SERVE_BURST") == nullptr
                                     || INKLING2MINI_GETENV("STRATA_INKLING2MINI_SERVE_BURST", "STRATA_SERVE_BURST")[0] != '0';
        auto emit_burst = [&](const int* toks, int n) {
            if (n <= 0) return;
            if (!burst_on) { for (int k = 0; k < n; ++k) emit(toks[k]); return; }
            std::string line = "R " + std::to_string(n);
            for (int k = 0; k < n; ++k) {
                line += " " + std::to_string(toks[k]);
                gen_ids += " " + std::to_string(toks[k]);
            }
            std::printf("%s\n", line.c_str());
            std::fflush(stdout);
            produced += n;
        };
        // ---- the Part-2.5 spec loop (the ink config's dflash2 block): the drafter lives PER
        // REQUEST - it attaches on the prompt (its hooks feed the encoder the prompt's rows) and
        // its destructor returns the VRAM at the request's end.  Any failure drops to the solo
        // loop for the rest of the request: the engine never 500s over the drafter.
        std::string derr;
        size_t vram_free0 = 0, vram_free1 = 0, vram_total = 0;
        if (spec) {
            cudaMemGetInfo(&vram_free0, &vram_total);
            spec = dft.load(df.dir, derr) && dft.attach(&model, ctx, derr);
            cudaMemGetInfo(&vram_free1, &vram_total);
            std::fprintf(stderr, "inkling2 serve: dflash2 attached: free %zu -> %zu MiB (the drafter holds %.0f MiB)\n",
                         vram_free0 >> 20, vram_free1 >> 20, (double)(vram_free0 - vram_free1) / 1048576.0);
            if (!spec) { std::fprintf(stderr, "inkling2 serve: dflash2 unavailable (%s): solo\n", derr.c_str()); cudaMemGetInfo(&vram_free0, &vram_total); }
        }
        // the prompt prefill (the chunked path; the drafter's hooks ride it when attached - the
        // encoder's taps are the prompt's rows, the same wiring the walk's feed uses).
        // Single pass only: previously a duplicate prefill loop ran before dft attach without
        // resetting st, doubling prompt time and appending the prompt to the KV cache twice.
        for (size_t i = 0; i < rq.ids.size() && !dead; i += (size_t)chunk) {
            const int n = (int)std::min<size_t>((size_t)chunk, rq.ids.size() - i);
            const auto c0 = std::chrono::steady_clock::now();
            // logits_out takes the LAST row's logits - the final chunk's call leaves them in place
            if (!forward_tokens(model, st, rq.ids.data() + i, n, logits.data(), s, err,
                                nullptr, spec ? &dft.hooks() : nullptr)) {
                std::fprintf(stderr, "inkling2 serve: prompt: %s\n", err.c_str());
                dead = true;
                break;
            }
            const double cms = ms_since(c0);
            prompt_ms += cms;
            std::printf("PP %zu %zu %.0f %.1f\n", std::min(i + (size_t)n, rq.ids.size()), rq.ids.size(),
                        ms_since(t0), cms > 0 ? 1000.0 * n / cms : 0.0);
            std::fflush(stdout);
        }
        const double prompt_all = ms_since(t0);   // the prompt read + (the spec path) the drafter attach
        const auto d0 = std::chrono::steady_clock::now();
        if (dead) { std::printf("DONE 0 %zu %.1f %.1f error 0 0 0 0 0 0 0 0.0 %zu 0\n", rq.ids.size(),
                                prompt_all, ms_since(d0), rq.ids.size()); std::fflush(stdout); continue; }
        int nx = smp.sample(logits.data(), V);   // the prompt's last-row logits
        if (dbg5) std::fprintf(stderr, "  [serve] prompt-end top-5:%s\n", top5s(logits.data()).c_str());
        if (spec) {
            dft.set_walk_temp(df.temp, rq.has_seed ? (uint64_t) rq.seed : (uint64_t) time(nullptr));
            dft.set_survival_thresh(df.survival);
        }
        // the anchor: the first generated token (sampled from the prompt's last row), emitted here
        if (nx == EOS_ID) { emit(nx); finish = "stop"; }
        else if (stop.load()) { emit(nx); finish = "cancel"; }
        else if (nx >= 0) emit(nx);
        if (spec) {
            AutoSolo guard;
            guard.solo_rate = 0.05f;   // refined by the rounds' own EMA (the walk's form)
            while (!dead && produced < rq.max_new && finish == "length") {
                if (nx == EOS_ID) { finish = "stop"; break; }
                if (stop.load()) { finish = "cancel"; break; }
                // the context tail: a full block no longer fits - solo rounds to the end
                if (st.pos + 9 > ctx) {
                    if (!forward_token(model, st, nx, logits.data(), s, err, &dft.hooks())) { dead = true; break; }
                    if (!dft.sync(derr)) std::fprintf(stderr, "inkling2 serve: dflash2 solo sync: %s\n", derr.c_str());
                    nx = smp.sample(logits.data(), V);
                    if (nx == EOS_ID) { emit(nx); finish = "stop"; break; }
                    emit(nx);
                    continue;
                }
                if (guard.solo_round()) {   // the auto-solo cooldown: eager rounds, the ring lock-stepped
                    if (!forward_token(model, st, nx, logits.data(), s, err, &dft.hooks())) { dead = true; break; }
                    if (!dft.sync(derr)) std::fprintf(stderr, "inkling2 serve: dflash2 solo sync: %s\n", derr.c_str());
                    nx = smp.sample(logits.data(), V);
                    if (nx == EOS_ID) { emit(nx); finish = "stop"; break; }
                    emit(nx);
                    guard.end_round(1.0 / std::max(0.001, ms_since(d0) / std::max(1, produced + 1)));
                    continue;
                }
                int drafts[8];
                static const bool rsub = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_ROUND_SUB", "STRATA_DFLASH_ROUND_SUB") != nullptr;
                double t_draft = 0, t_verify = 0, t_tail = 0;
                const auto tr0 = std::chrono::steady_clock::now();
                const int nd_full = dft.draft(nx, st.pos, drafts, derr);
                if (nd_full <= 0) { std::fprintf(stderr, "inkling2 serve: dflash2 draft (%s): solo\n", derr.c_str()); break; }
                const auto tr1 = std::chrono::steady_clock::now();
                if (rsub) { t_draft = ms_since(tr0); }
                const int nd = std::min(nd_full, dft.last_k_verify());
                std::vector<int> block((size_t) nd + 1);
                block[0] = nx;
                for (int k = 0; k < nd; ++k) block[(size_t) k + 1] = drafts[k];
                std::vector<float> lall((size_t)(nd + 1) * V);
                if (!forward_verify_small(model, st, block.data(), nd + 1, lall.data(), s, err)) {
                    std::fprintf(stderr, "inkling2 serve: spec verify (%s): solo\n", err.c_str());
                    break;   // st.pos un-advanced (nx already emitted): the solo loop continues
                }
                const auto tr2 = std::chrono::steady_clock::now();
                if (rsub) { t_verify = ms_since(tr1) - t_draft; }
                int acc = 0;
                int burst[9], nburst = 0;   // the round's confirmed tokens (accepted + bonus), max 8+1
                bool stop_after = false;    // EOS inside the burst
                {
                    int cap = std::min(rq.max_new - produced, 9);
                    if (df.temp > 0.f) {   // the lossless posture: the rejection sampler
                        int bonus = -1;
                        if (dft.sampled_verify(lall.data(), V, V, nd, block, acc, bonus) < 0 || bonus < 0 || bonus >= V) {
                            std::fprintf(stderr, "inkling2 serve: dflash2 sampler (%s): solo\n", derr.c_str());
                            break;
                        }
                        for (int k = 1; k <= acc && nburst < cap; ++k) burst[nburst++] = block[(size_t) k];
                        if (nburst < cap) burst[nburst++] = bonus;
                        nx = bonus;
                    } else {               // greedy: the prefix match, the rejection row's argmax wins
                        int k = 0;
                        for (; k < nd && nburst < cap; ++k) {
                            int best = 0;
                            const float* row = lall.data() + (size_t) k * V;
                            for (int v2 = 1; v2 < V; ++v2) if (row[v2] > row[best]) best = v2;
                            if (best != block[(size_t) k + 1]) { burst[nburst++] = best; nx = best; break; }
                            ++acc;
                            burst[nburst++] = block[(size_t) k + 1];
                        }
                        if (k == nd && nburst < cap) {   // full acceptance: the bonus from the last row
                            int best = 0;
                            const float* row = lall.data() + (size_t) nd * V;
                            for (int v2 = 1; v2 < V; ++v2) if (row[v2] > row[best]) best = v2;
                            burst[nburst++] = best;
                            nx = best;
                        }
                        // rejection at k < nd: handled in the loop above (the rejection row's
                        // argmax goes out and becomes the anchor). The old post-loop anchor
                        // re-emission doubled every rejected-round boundary in the greedy chain
                        // - the anchor had already gone out as the previous round's bonus.
                    }
                    for (int k2 = 0; k2 < nburst; ++k2)
                        if (burst[k2] == EOS_ID) { nburst = k2 + 1; stop_after = true; break; }
                    if (produced + nburst >= rq.max_new) { /* the cap handled by nburst */ }
                }
                emit_burst(burst, nburst);
                for (int k2 = 0; k2 < nburst; ++k2)
                    if (burst[k2] == EOS_ID) { finish = "stop"; break; }
                if (stop_after && produced >= rq.max_new) finish = "length";
                if (finish != "length") break;
                if (stop.load()) { finish = "cancel"; break; }
                const float* taps = nullptr;
                if (!commit_verify_small(st, acc, &taps, s, err)) {
                    std::fprintf(stderr, "inkling2 serve: spec commit (%s): solo\n", err.c_str());
                    dead = true; break;
                }
                if (taps && !dft.ingest_taps(taps, acc + 1, (int)(st.pos - acc - 1), s))
                    std::fprintf(stderr, "inkling2 serve: dflash2 ingest failed\n");
                guard.end_round((double)(acc + 1) / std::max(0.001, ms_since(tr0)));
                if (rsub) {
                    t_tail = ms_since(tr2);
                    std::fprintf(stderr, "  [roundsub] draft %.2f verify %.2f tail(sampler+commit) %.2f ms, acc %d\n",
                                 t_draft, t_verify, t_tail, acc);
                }
                ++spec_rounds;
            }
            std::fprintf(stderr, "inkling2 serve: spec rounds %d\n", spec_rounds);
            dft.profile_report();   // STRATA_DRAFT_EV=1 (eager): the per-stage draft-block split
            size_t vram_free2 = 0;
            cudaMemGetInfo(&vram_free2, &vram_total);   // the drafter's destructor has run
            std::fprintf(stderr, "inkling2 serve: dflash2 freed: free %zu -> %zu MiB (%s%.0f MiB returned; the resident verify scratch keeps the rest)\n",
                         vram_free1 >> 20, vram_free2 >> 20, vram_free2 >= vram_free1 ? "+" : "-",
                         (double) std::llabs((long long) vram_free2 - (long long) vram_free1) / 1048576.0);
        }
        if (!dead && produced < rq.max_new && finish == "length") {
            // the solo continuation: the drafter failed, the auto-solo cooldown exhausted its
            // rounds, or the context tail - nx is already emitted, commit it and carry on
            while (!dead && produced < rq.max_new) {
                if (stop.load()) { finish = "cancel"; break; }
                if (st.pos + 1 > ctx) break;
                if (!forward_token(model, st, nx, logits.data(), s, err)) {
                    std::fprintf(stderr, "inkling2 serve: decode: %s\n", err.c_str());
                    dead = true;
                    break;
                }
                nx = smp.sample(logits.data(), V);
                if (nx == EOS_ID) { emit(nx); finish = "stop"; break; }
                emit(nx);
                if (dbg5) std::fprintf(stderr, "  [serve] pos %d top-5:%s\n", st.pos, top5s(logits.data()).c_str());
            }
        }
        const double decode_ms = ms_since(d0);
        std::fprintf(stderr, "inkling2 serve: emitted %d:%s\n", produced, gen_ids.c_str());
        std::printf("DONE %d %zu %.1f %.1f %s 0 0 0 0 0 0 0 0.0 %zu 0\n", produced, rq.ids.size(),
                    prompt_all, decode_ms, finish.c_str(), rq.ids.size());
        std::fflush(stdout);
        (void)prompt_ms;
    }
    reader.detach();
    return rc;
}

}  // namespace

int run_pack(int argc, char** argv) {
    std::string pack_dir;
    int ctx = 65536, chunk = 1024;
    bool serve_mode = false, vision_flag = false;
    bool has_native = false, vision_bare = false, has_chunk = false, raw_chunk_ok = true;
    long raw_chunk = 1024;
    DFlash2Cfg df;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-inkling2mini: %s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--pack") pack_dir = next(a.c_str());
        else if (a == "--model" || a == "--native") {
            (void)next(a.c_str());   // legacy GGUF next to --pack: family switch reads its header; pack backend uses --pack
            has_native = true;
        } else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next(a.c_str()).c_str());
        else if (a == "--prefill" || a == "--chunk") {
            const std::string v = next(a.c_str());
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(v.c_str(), &end, 10);
            has_chunk = true;
            raw_chunk = parsed;
            raw_chunk_ok = (errno != ERANGE && end != v.c_str() && *end == '\0');
            if (raw_chunk_ok && raw_chunk >= kPackChunkMin && raw_chunk <= kPackChunkMax) {
                chunk = static_cast<int>(parsed);
            }
        } else if (a == "--serve") serve_mode = true;
        else if (a == "--vision") {
            vision_flag = true;   // the images capability (advertised in serve mode)
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                (void)argv[++i];  // path argument accepted (pack backend advertises images capability only)
            } else {
                vision_bare = true;
            }
        } else if (a == "--dflash2-dir") df.dir = next(a.c_str());
        else if (a == "--dflash2-temp") df.temp = (float) std::atof(next(a.c_str()).c_str());
        else if (a == "--dflash2-survival") df.survival = (float) std::atof(next(a.c_str()).c_str());
        else if (a == "--dflash2-auto-solo") df.auto_solo = true;
        else if (a == "--n" || a == "--max-new") (void)next(a.c_str());
        else if (a == "--tokens" || a == "--force") (void)next(a.c_str());
        else if (a.rfind("--", 0) == 0) {
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-inkling2mini: ignoring %s%s%s\n", a.c_str(), val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else if (pack_dir.empty()) pack_dir = a;
    }
    if (pack_dir.empty()) {
        std::fprintf(stderr, "usage: strata-inkling2mini --pack DIR [--max-context N] [--chunk N] --serve\n");
        return 2;
    }
    if (has_native) {
        std::fprintf(stderr, "strata-inkling2mini: note: --native/--model is deprecated with --pack (auto-routing to pack backend; --native/--model value ignored)\n");
    }
    if (vision_bare) {
        std::fprintf(stderr, "strata-inkling2mini: note: bare boolean --vision is deprecated; pass --vision <PATH> in native mode\n");
    }
    if (has_chunk && (!raw_chunk_ok || raw_chunk < kPackChunkMin || raw_chunk > kPackChunkMax)) {
        std::fprintf(stderr, "strata-inkling2mini: error: --chunk/--prefill must be in %d..%d for --pack mode\n",
                     kPackChunkMin, kPackChunkMax);
        return 2;
    }
    if (chunk < kPackChunkMin || chunk > kPackChunkMax || ctx < kPackCtxMin) {
        std::fprintf(stderr, "strata-inkling2mini: bad --chunk/--max-context (chunk %d..%d, ctx >= %d)\n",
                     kPackChunkMin, kPackChunkMax, kPackCtxMin);
        return 2;
    }
    Inkling2Model model;
    std::string err;
    if (!model.load(pack_dir, nullptr, err)) { std::fprintf(stderr, "strata-inkling2mini: %s\n", err.c_str()); return 1; }
    if (!serve_mode) { std::fprintf(stderr, "strata-inkling2mini: only --serve is implemented in v1\n"); return 2; }
    const bool images_cap = serve_mode && vision_flag;
    return serve_loop(model, ctx, chunk, df, images_cap);
}

int run(int argc, char** argv) {
    return run_pack(argc, argv);
}

}  // namespace strata::inkling2
