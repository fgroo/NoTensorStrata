// src/inkling2mini/dspark_hook_test.cpp - M3c-3: the hook's host state + the CPU Markov reference
// (slot mapping, tap layout, cache geometry, the committed-range record, recurrence properties
// and a hand-computed single-index case with the BF16 pair packing).

#include "strata/inkling2/dspark_hook.hpp"
#include "strata/inkling2/dspark_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

using namespace strata::inkling2;

namespace {

int checks = 0;
int failures = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", description);
    }
}

uint16_t to_bf16(float v) {
    uint32_t f;
    std::memcpy(&f, &v, 4);
    return (uint16_t) ((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t h) {
    uint32_t f = (uint32_t) h << 16;
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}

} // namespace

int main() {
    // ---- slot mapping ----
    check(dspark_slot_of_visit(5) == 0 && dspark_slot_of_visit(23) == 1 && dspark_slot_of_visit(41) == 2,
          "taps map visits 5/23/41 to slots 0/1/2");
    check(dspark_slot_of_visit(0) == -1 && dspark_slot_of_visit(47) == -1 && dspark_slot_of_visit(48) == -1,
          "every other visit (incl. the 48 marker) has no tap slot");
    check(kDsDrafts == 7, "the block drafts seven rows");

    // ---- hook state: geometry, tap layout, committed record ----
    DsparkHookState hook;
    std::string err;
    check(hook.init(8192, 8, err), "hook init");
    check(!DsparkHookState().init(0, 8, err) && !DsparkHookState().init(8192, 0, err),
          "non-positive context/tap rejected");
    check(hook.cache(0).ring && hook.cache(2).ring && !hook.cache(1).ring,
          "layers 0 and 2 ring, layer 1 is full (census [T,F,T])");
    check(hook.cache(0).cap == 1024 && hook.cache(1).cap == 8192, "ring caps at the window, full at the context");
    check(hook.cache(0).cell_of(5) == 5 && hook.cache(0).cell_of(1029) == 5, "ring cell p % cap");
    check(hook.cache(1).cell_of(5000) == 5000, "full layer keeps the position");
    // the tap: four slots of tap_rows rows, disjoint
    float* t0 = hook.tap(0);
    float* t3 = hook.tap(3);
    check(t3 == t0 + 2 * 8 * kDsWidth + 8 * kDsWidth, "slot 3 follows slots 0..2 (4 * rows * width)");
    t0[0] = 1.f;
    t3[kDsWidth - 1] = 2.f;
    check(hook.tap(1)[0] == 0.f && t3[kDsWidth - 1] == 2.f, "slots are disjoint buffers");
    // the committed record (Basalt's note)
    hook.note(0, 100);
    check(hook.committed_lo() == 0 && hook.committed_hi() == 100, "first note sets the range");
    check(hook.can_draft(99) && !hook.can_draft(100), "can_draft within the committed range");
    hook.note(100, 8);
    check(hook.committed_hi() == 108 && hook.committed_lo() == 0, "contiguous note extends");
    hook.note(200, 8);
    check(hook.committed_lo() == 200 && hook.committed_hi() == 208,
          "a gap restarts the record at the new run");
    check(!hook.can_draft(150), "positions in the gap are not committed");
    // the Markov context ring
    check(DsparkHookState::kFrRing == 16 && hook.fr_cell_of(35) == 3, "fr ring of 16, cell p % 16");

    // ---- the Markov reference ----
    {
        // hand-computed single index: with w_sp zero except index j = 0 of gate/cand/latent rows
        // and known ctx/bias, the update must match the closed form.
        std::vector<float> ctx_h(kDsRnn, 0.f), ctx_f(kDsRnn, 0.f), bias(kDsRnn, 0.f);
        std::vector<uint16_t> w_sp((size_t) kDsRnn * 2 * kDsRank, 0);
        std::vector<uint16_t> w1(kDsRank, 0);
        std::vector<float> state(kDsRank, 0.f), state_out(kDsRank, -7.f), latent(kDsRank, -7.f);

        // w_sp row o, pair k: the uint32's high half (memory's second uint16) weights xs[2k],
        // its low half (first uint16) xs[2k + 1]. xs = [state (256); w1 (256)].
        // gate row (o = 0), pair 0 high: 1.0 -> raw[0] gains state[0].
        w_sp[1] = to_bf16(1.0f);
        // candidate row (o = 256, base 256 * 512), pair 128 high: 2.0 -> raw[1] gains 2 * xs[256] = 2 * w1[0].
        w_sp[(size_t) kDsRank * 2 * kDsRank + 2 * 128 + 1] = to_bf16(2.0f);
        // latent row (o = 512, base 512 * 512), pair 0 high: 0.5 -> raw[2] gains 0.5 * state[0].
        w_sp[(size_t) 2 * kDsRank * 2 * kDsRank + 1] = to_bf16(0.5f);
        state[0] = 0.25f;
        w1[0] = to_bf16(-0.75f);
        ctx_h[0] = 0.5f; ctx_f[0] = -0.25f; bias[0] = 0.125f;       // gate extras
        ctx_h[kDsRank] = 1.0f; bias[kDsRank] = -0.5f;               // candidate extras
        ctx_h[2 * kDsRank] = 0.75f; ctx_f[2 * kDsRank] = 0.25f;     // latent extras

        dspark_markov_step_host(ctx_h.data(), ctx_f.data(), bias.data(), w_sp.data(), w1.data(),
                                state.data(), state_out.data(), latent.data());
        const float raw0 = 1.0f * 0.25f + 0.5f - 0.25f + 0.125f;    // w_sp*state + ctx_h + ctx_f + bias
        const float raw1 = 2.0f * (-0.75f) + 1.0f + 0.f - 0.5f;
        const float raw2 = 0.5f * 0.25f + 0.75f + 0.25f + 0.f;
        const float gate = 1.f / (1.f + std::exp(-raw0));
        const float want_state = gate * 0.25f + (1.f - gate) * std::tanh(raw1);
        check(std::fabs(state_out[0] - want_state) < 1e-6f, "index 0 state matches the closed form");
        check(std::fabs(latent[0] - std::tanh(raw2)) < 1e-6f, "index 0 latent matches the closed form");
        check(std::fabs(state_out[1]) < 1e-6f && std::fabs(latent[1]) < 1e-6f,
              "untouched indices see only their (zero) bias rows");

        // properties over random data: latent in (-1, 1), a big negative gate row freezes state
        std::mt19937 rng(9);
        std::uniform_real_distribution<float> u(-1.5f, 1.5f);
        for (auto& v : ctx_h) v = u(rng);
        for (auto& v : ctx_f) v = u(rng);
        for (auto& v : bias) v = u(rng);
        for (auto& v : w_sp) v = to_bf16(u(rng) * 0.25f);
        for (auto& v : w1) v = to_bf16(u(rng));
        for (auto& v : state) v = u(rng);
        std::vector<float> s2(kDsRank), l2(kDsRank);
        dspark_markov_step_host(ctx_h.data(), ctx_f.data(), bias.data(), w_sp.data(), w1.data(),
                                state.data(), s2.data(), l2.data());
        bool bounded = true;
        for (int i = 0; i < kDsRank; ++i) bounded &= std::fabs(l2[i]) <= 1.f + 1e-6f && std::fabs(s2[i]) < 6.f;
        check(bounded, "random recurrence stays bounded (|latent| <= 1, tanh saturates at exactly 1.0f)");
    }

    // ---- the mix reference ----
    {
        // two rows, one-hot and half/half alpha rows, norm weights 1, tap values exact
        constexpr int kRows = 2;
        std::vector<float> tap((size_t) kDsTargets * kRows * kDsWidth, 0.f);
        for (int k = 0; k < kDsTargets; ++k)
            for (int r = 0; r < kRows; ++r)
                for (int c = 0; c < kDsWidth; ++c)
                    tap[(size_t) k * kRows * kDsWidth + (size_t) r * kDsWidth + c] =
                        (float) ((k + 1) * 100 + r * 10 + c % 7 - 3) * 0.25f;
        DsMixArgs a;
        float alpha[kDsMixes * kDsTargets] = {};
        alpha[0 * 4 + 1] = 1.f;                       // mix 0: slot 1 only
        alpha[1 * 4 + 0] = alpha[1 * 4 + 2] = 0.5f;   // mix 1: half slots 0 and 2
        alpha[2 * 4 + 3] = 1.f;                       // mix 2: the final state
        alpha[3 * 4 + 0] = alpha[3 * 4 + 1] = alpha[3 * 4 + 2] = alpha[3 * 4 + 3] = 0.25f;
        a.alpha = alpha;
        std::vector<float> norms((size_t) kDsMixes * kDsWidth, 1.f);
        for (int j = 0; j < kDsMixes; ++j) a.norm[j] = norms.data() + (size_t) j * kDsWidth;
        a.eps = 1e-6f;

        std::vector<float> out((size_t) (kDsMixes - 1) * kRows * kDsWidth, -7.f);
        std::vector<float> fr((size_t) 16 * kDsWidth, -7.f);
        std::vector<int32_t> pos3((size_t) kRows * 3, -1);
        const int32_t pos[kRows] = {5, 40};
        dspark_mix_host(tap.data(), (int64_t) kRows * kDsWidth, kRows, a, out.data(),
                        (int64_t) kRows * kDsWidth, pos, fr.data(), 16, pos3.data());

        // closed form for mix 0 row 0: values from slot 1, RMS-normalized
        double ss = 0;
        for (int c = 0; c < kDsWidth; ++c) {
            const double v = tap[(size_t) 1 * kRows * kDsWidth + c];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / kDsWidth + 1e-6);
        bool mix0_ok = true;
        for (int c = 0; c < kDsWidth; ++c)
            mix0_ok &= std::fabs(out[c] - tap[(size_t) 1 * kRows * kDsWidth + c] * inv) < 1e-4;
        check(mix0_ok, "mix 0 is the one-hot slot, RMS-normalized");

        // mix 1 row 1: 0.5*(slot0 row1) + 0.5*(slot2 row1)
        ss = 0;
        std::vector<double> want(kDsWidth);
        for (int c = 0; c < kDsWidth; ++c) {
            want[c] = 0.5 * tap[(size_t) 1 * kDsWidth + c] + 0.5 * tap[(size_t) (2 * kRows + 1) * kDsWidth + c];
            ss += want[c] * want[c];
        }
        const double inv1 = 1.0 / std::sqrt(ss / kDsWidth + 1e-6);
        bool mix1_ok = true;
        for (int c = 0; c < kDsWidth; ++c)
            mix1_ok &= std::fabs(out[(size_t) (kRows + 1) * kDsWidth + c] - want[c] * inv1) < 1e-4;
        check(mix1_ok, "mix 1 blends two slots, RMS-normalized");

        // mix 3 lands in the fr ring at pos % 16 (rows 5 and 8); pos3 written once per row
        bool fr_ok = fr[(size_t) 5 * kDsWidth] != -7.f && fr[(size_t) 8 * kDsWidth] != -7.f &&
                     fr[0] == -7.f && fr[(size_t) 7 * kDsWidth] == -7.f;
        check(fr_ok, "mix 3 writes only the ring rows pos % 16");
        bool pos3_ok = pos3[0] == 5 && pos3[2] == 5 && pos3[3] == 40 && pos3[5] == 40;
        check(pos3_ok, "pos3 carries each row's position");
    }

    // ---- the block-inputs reference ----
    {
        constexpr int kBlk = 8;
        std::vector<uint16_t> embed((size_t) 8 * kDsWidth);
        for (int v = 0; v < 8; ++v)
            for (int c = 0; c < kDsWidth; ++c)
                embed[(size_t) v * kDsWidth + c] = to_bf16(((v * 7 + c) % 5 - 2) * 0.5f);
        std::vector<float> enorm(kDsWidth, 1.f), mask(kDsWidth);
        for (int c = 0; c < kDsWidth; ++c) mask[c] = (float) (c % 3) * 0.5f;
        std::vector<float> x((size_t) kBlk * kDsWidth, -7.f), fr((size_t) 16 * kDsWidth, -7.f), fr_out(kDsWidth, -7.f), state(kDsRank, -7.f);
        std::vector<int32_t> pos3((size_t) kBlk * 3, -1);
        int32_t prev = -1;
        std::vector<uint16_t> w1((size_t) 8 * kDsRank), w1_row(kDsRank, 0xAAAA);
        for (int v = 0; v < 8; ++v)
            for (int i = 0; i < kDsRank; ++i) w1[(size_t) v * kDsRank + i] = to_bf16((float) ((v + i) % 9));
        for (int c = 0; c < kDsWidth; ++c) fr[(size_t) 9 * kDsWidth + c] = (float) c * 0.125f; // pos0-1 = 9

        dspark_block_inputs_host(embed.data(), 3, 10, kBlk, enorm.data(), 1e-6f, mask.data(), x.data(),
                                 pos3.data(), &prev, state.data(), fr.data(), 16, fr_out.data(),
                                 w1.data(), w1_row.data());

        // row 0: rms(embed(anchor 3)) * 1
        double ss = 0;
        for (int c = 0; c < kDsWidth; ++c) ss += (double) from_bf16(embed[(size_t) 3 * kDsWidth + c]) * from_bf16(embed[(size_t) 3 * kDsWidth + c]);
        const double inv = 1.0 / std::sqrt(ss / kDsWidth + 1e-6);
        bool row0_ok = true;
        for (int c = 0; c < kDsWidth; ++c)
            row0_ok &= std::fabs(x[c] - from_bf16(embed[(size_t) 3 * kDsWidth + c]) * inv) < 1e-4;
        check(row0_ok, "row 0 is the anchor's normed embedding");
        bool rows_ok = true;
        for (int t = 1; t < kBlk; ++t)
            for (int c = 0; c < kDsWidth; ++c)
                rows_ok &= x[(size_t) t * kDsWidth + c] == mask[c];
        check(rows_ok, "rows 1..7 are the mask row");
        bool pos_ok = true;
        for (int t = 0; t < kBlk; ++t) pos_ok &= pos3[(size_t) t * 3] == 10 + t;
        check(pos_ok, "pos3 counts pos0 + t");
        check(prev == 3, "prev starts at the anchor");
        bool state_ok = true;
        for (int i = 0; i < kDsRank; ++i) state_ok &= state[i] == 0.f;
        check(state_ok, "the Markov state starts at zero");
        bool w1_ok = true;
        for (int i = 0; i < kDsRank; ++i) w1_ok &= w1_row[i] == w1[(size_t) 3 * kDsRank + i];
        check(w1_ok, "w1_row is the anchor's row of the Markov head");
        bool fr_ok = true;
        for (int c = 0; c < kDsWidth; ++c) fr_ok &= fr_out[c] == (float) c * 0.125f;
        check(fr_ok, "fr_out copies the ring row of pos0 - 1");
    }

    // ---- the GPU launcher stubs fail loudly until the GPU phase ----
    {
        std::string err;
        DsMixArgs a;
        check(!dspark_mix(nullptr, 0, 0, a, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, err) &&
                  err.find("GPU phase") != std::string::npos,
              "the mix launcher stub fails with the phase note");
        check(!dspark_block_inputs(nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, err) &&
                  err.find("GPU phase") != std::string::npos,
              "the block-inputs launcher stub fails with the phase note");
    }

    // ---- the head: exact vs screened pick ----
    {
        constexpr int64_t kV = 96;   // three tiles of 32
        std::mt19937 hrng(31);
        // head/fold rows as exact int8 codes with fp16 scale 1.0 (deterministic dots)
        auto q8_row = [&](std::vector<uint8_t>& blob, int width_div_32, int seed_off) {
            for (int b = 0; b < width_div_32; ++b) {
                blob.push_back(0x00); blob.push_back(0x3C); // fp16 1.0
                for (int l = 0; l < 32; ++l)
                    blob.push_back((uint8_t) (int8_t) ((int) (hrng() % 201) - 100 + seed_off));
            }
        };
        std::vector<uint8_t> head, fold;
        for (int64_t v = 0; v < kV; ++v) { q8_row(head, kDsWidth / 32, 0); q8_row(fold, kDsRank / 32, (int) (v % 7)); }
        std::vector<float> fb(kV);
        for (int64_t v = 0; v < kV; ++v) fb[v] = ((v * 37) % 11 - 5) * 0.5f;
        // the activation rows
        std::vector<float> hf(kDsWidth), lf(kDsRank);
        for (int c = 0; c < kDsWidth; ++c) hf[c] = ((c * 13) % 17 - 8) * 0.5f;
        for (int c = 0; c < kDsRank; ++c) lf[c] = ((c * 7) % 13 - 6) * 0.5f;
        std::vector<DsQ81> hq((size_t) (kDsWidth / 32)), lq((size_t) (kDsRank / 32));
        dspark_q81_quantize(hf.data(), kDsWidth, hq.data());
        dspark_q81_quantize(lf.data(), kDsRank, lq.data());
        // one dominant row (token 41): its head codes align with h's quantized codes, so its dot
        // dwarfs the random rows and both picks must agree on it.
        {
            std::vector<uint8_t> dom;
            for (int b = 0; b < kDsWidth / 32; ++b) {
                dom.push_back(0x00); dom.push_back(0x3C);
                for (int l = 0; l < 32; ++l)
                    dom.push_back((uint8_t) hq[b].qs[l]);
            }
            std::memcpy(head.data() + (size_t) 41 * (kDsWidth / 32) * 34, dom.data(), dom.size());
        }

        int64_t tok_e = -1, tok_s = -1;
        float conf_e = 0.f, conf_s = 0.f;
        dspark_head_exact_host(head.data(), fold.data(), fb.data(), kV, hq.data(), lq.data(),
                               1e9f, &tok_e, &conf_e);
        check(tok_e >= 0 && tok_e < kV, "the exact pick is a vocabulary row");
        check(conf_e > 1.f / (float) kV && conf_e <= 1.f + 1e-5f, "the exact confidence is a probability");

        // the screened pick over screens built from the same rows (the weights builder of M3c-1)
        // - reuse DsparkWeights through a minimal synthetic pack? The screens are standalone:
        // build them through a tiny DsparkWeights finish is heavy; instead verify the pick path
        // against screens produced by the same layout the scorer reads (self-consistent parity:
        // screen argmax within the rescored set must equal the exact argmax).
        DsparkScreen head_sc, fold_sc;
        head_sc = dspark_build_screen(head.data(), kV, kDsWidth);
        fold_sc = dspark_build_screen(fold.data(), kV, kDsRank);
        std::vector<float> fold_bp((size_t) fold_sc.tiles * 32, 0.f);
        for (int64_t r = 0; r < (int64_t) fold_sc.tiles * 32; ++r) {
            const int64_t tok = DsparkWeights::screen_token_of(r, fold_sc.tiles);
            fold_bp[r] = tok < kV ? fb[tok] : 0.f;
        }
        std::vector<float> approx((size_t) head_sc.tiles * 32);
        dspark_head_pick_host(head.data(), head_sc, fold.data(), fold_sc, fold_bp.data(), kV,
                              hq.data(), lq.data(), 1e9f, approx.data(), &tok_s, &conf_s);
        check(tok_s == tok_e, "the screened pick equals the exact argmax");
        check(conf_s > 0.f && conf_s <= 1.f + 1e-5f, "the screened confidence is a probability");
        // the exact confidence is an upper bound sanity: both near each other on separable data
        check(std::fabs(conf_s - conf_e) < 0.5f, "screened and exact confidence are near");
    }

    if (failures == 0) {
        std::printf("dspark_hook_test: %d checks passed\n", checks);
        return 0;
    }
    std::fprintf(stderr, "dspark_hook_test: %d/%d checks FAILED\n", failures, checks);
    return 1;
}
