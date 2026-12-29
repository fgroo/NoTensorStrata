// src/spec/controller.cpp - see include/strata/spec/controller.hpp.
#include "strata/spec/controller.hpp"
#include "../../../primitives/draft/mtp/mtp.hpp"

#include <algorithm>

namespace strata::spec {

double CostModel::step_ms(int k, bool mtp) const {
    const int n = strata::primitives::mtp::clamp_i32(k + 1, 1, K_MAX + 1);
    strata::primitives::mtp::SpecCostConfig cfg{};
    cfg.dense_ms = dense_ms;
    cfg.cpu_all_miss_ms = cpu_all_miss_ms;
    cfg.hit_rate = hit_rate;
    cfg.sync_ms = sync_ms;
    cfg.mtp_draft_ms = mtp_draft_ms;
    cfg.lookup_draft_ms = lookup_draft_ms;
    cfg.extra_use_cost = extra_use_cost;
    return strata::primitives::mtp::analytical_step_ms(cfg, dense_ratio[n - 1], distinct_ratio[n - 1], k, mtp);
}

Controller::Controller(CostModel cost, double min_gain, double ema) : cost_(cost), min_gain_(min_gain), ema_(ema) {
    // Priors: MTP per-position acceptance from flyweight's measurement on this model (0.86 per draft); lookup by
    // match length from the offline replay (2026-09-23-suffix-lookup). Both are then learned per session.
    mtp_p_.fill(0.86);
    lookup_q_ = {0.35, 0.6, 0.8, 0.92};
}

double Controller::expected(const double* p, int k, bool same) {
    return strata::primitives::mtp::expected_tokens_chain(p, k, same);
}

Choice Controller::choose(int lookup_available, int lookup_match, bool mtp_ready) const {
    Choice best;
    best.tokens_per_ms = strata::primitives::mtp::spec_cost_ratio(1.0, cost_.step_ms(0, false), 0.0);
    const double baseline = best.tokens_per_ms;
    auto consider = [&](Source s, int k, double e) {
        const double rate = strata::primitives::mtp::spec_cost_ratio(e, cost_.step_ms(k, s == Source::Mtp), 0.0);
        if (rate > best.tokens_per_ms) best = Choice{s, k, e, rate};
    };
    const int lk = std::min(lookup_available, K_MAX);
    const double q = lookup_q_[bucket(lookup_match)];
    for (int k = 1; k <= lk; ++k) consider(Source::Lookup, k, expected(&q, k, true));
    if (mtp_ready)
        for (int k = 1; k <= K_MAX; ++k) consider(Source::Mtp, k, expected(mtp_p_.data(), k, false));
    if (best.source != Source::None && best.tokens_per_ms < baseline * (1.0 + min_gain_)) {
        Choice none;
        none.tokens_per_ms = baseline;
        return none;
    }
    return best;
}

void Controller::observe(const Choice& c, int accepted, int lookup_match) {
    if (c.source == Source::None || c.k <= 0) return;
    accepted = strata::primitives::mtp::clamp_i32(accepted, 0, c.k);
    // Positions 0..accepted-1 were accepted given their prefix; position `accepted` (if drafted) was rejected.
    const int seen = std::min(c.k, accepted + 1);
    for (int i = 0; i < seen; ++i) {
        const double hit = i < accepted ? 1.0 : 0.0;
        if (c.source == Source::Mtp) mtp_p_[i] += ema_ * (hit - mtp_p_[i]);
        else lookup_q_[bucket(lookup_match)] += ema_ * (hit - lookup_q_[bucket(lookup_match)]);
    }
    // Everything drafted was accepted: the positions beyond the window were never tested, so without this they
    // keep their prior forever and the window can never grow. Pull them toward the deepest observed rate.
    if (c.source == Source::Mtp && accepted == c.k && c.k < K_MAX)
        for (int i = c.k; i < K_MAX; ++i) mtp_p_[i] += ema_ * (mtp_p_[c.k - 1] - mtp_p_[i]);
}

}  // namespace strata::spec
