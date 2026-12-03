// include/strata/spec/adaptive_spec_controller.hpp
// Round 15 (ASK C): Closed-loop feedback controller for dynamic window length T_cap and calibrated spec_min_p.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

class AdaptiveSpecController {
public:
    static constexpr int kNumBins = 8;

    explicit AdaptiveSpecController(int base_spec_t = 5, int max_hw_t = 7, float base_min_p = 0.40f)
        : base_t_(std::clamp(base_spec_t, 2, max_hw_t)),
          max_t_(std::clamp(max_hw_t, base_t_, 8)),
          cur_t_cap_(base_t_),
          base_min_p_(base_min_p),
          cur_min_p_(std::min(base_min_p, 0.25f))
    {
        const char* env_on = std::getenv("STRATA_ADAPTIVE_SPEC");
        enabled_ = (env_on == nullptr || std::atoi(env_on) != 0);
        // Initialize empirical bin priors conservatively
        constexpr float init_p[kNumBins] = {0.12f, 0.22f, 0.34f, 0.45f, 0.56f, 0.68f, 0.78f, 0.90f};
        for (int b = 0; b < kNumBins; ++b) {
            bin_acc_ema_[b] = init_p[b];
        }
    }

    int current_t_cap() const noexcept { return enabled_ ? cur_t_cap_ : base_t_; }
    float current_min_p() const noexcept { return enabled_ ? cur_min_p_ : base_min_p_; }
    float fast_accept_ema() const noexcept { return ema_fast_; }
    float slow_accept_ema() const noexcept { return ema_slow_; }

    // Decide how many MTP draft tokens (out of n_avail, up to cur_t_cap_ - 1) pass the calibrated profitability gate.
    // Breakeven marginal acceptance: p_breakeven = marginal_token_ms / (window_ms / tok_per_win) ~= 3.6 / 11.5 ~= 0.31.
    int select_mtp_prefix(const float* dprob, int n_avail) const noexcept {
        const int max_drafts = std::min(n_avail, current_t_cap() - 1);
        if (max_drafts <= 0) return 0;
        if (!enabled_) {
            int k = 0;
            while (k < max_drafts && dprob[k] >= base_min_p_) ++k;
            return (k == 0 && dprob[0] >= 0.15f) ? 1 : k;
        }

        int k = 0;
        float cum_survival = 1.0f;
        for (; k < max_drafts; ++k) {
            const float raw_p = dprob[k];
            const float cal_p = calibrated_prob(raw_p);
            const float eff_p = std::max(raw_p, cal_p);
            // Step 0 was already computed by round_exec_; keep it whenever eff_p >= 0.15
            const float gate = (k == 0) ? 0.15f : cur_min_p_;
            if (eff_p < gate && cum_survival * eff_p < 0.22f) break;
            cum_survival *= eff_p;
        }
        return k;
    }

    // Call after each verify window completes:
    //   n_proposed = T - 1 (number of draft tokens verified)
    //   n_accepted = a     (number of draft tokens accepted, 0 <= a <= n_proposed)
    //   dprob      = raw MTP probabilities for the proposed slots
    void update(int n_proposed, int n_accepted, const float* dprob = nullptr) noexcept {
        if (!enabled_ || n_proposed <= 0) return;

        const float rate = (float) n_accepted / (float) n_proposed;
        ema_fast_ = 0.80f * ema_fast_ + 0.20f * rate;
        ema_slow_ = 0.95f * ema_slow_ + 0.05f * rate;

        // Update per-bin empirical calibration for every tested slot (0 .. min(n_proposed - 1, n_accepted))
        if (dprob != nullptr) {
            const int n_tested = std::min(n_proposed, n_accepted + 1);
            for (int i = 0; i < n_tested; ++i) {
                const int b = bin_of(dprob[i]);
                const float hit = (i < n_accepted) ? 1.0f : 0.0f;
                bin_acc_ema_[b] = 0.96f * bin_acc_ema_[b] + 0.04f * hit;
            }
        }

        // Adapt cur_min_p_ smoothly between [0.14, 0.36] inversely with rolling acceptance rate
        if (ema_fast_ >= 0.68f) {
            cur_min_p_ = std::max(0.14f, cur_min_p_ - 0.02f);
        } else if (ema_fast_ < 0.45f) {
            cur_min_p_ = std::min(0.36f, cur_min_p_ + 0.03f);
        }

        // Hysteresis controller for cur_t_cap_ (between 4 and max_t_)
        if (ema_fast_ >= 0.70f && n_accepted >= cur_t_cap_ - 2) {
            up_streak_++;
            down_streak_ = 0;
            if (up_streak_ >= 2 && cur_t_cap_ < max_t_) {
                cur_t_cap_++;
                up_streak_ = 0;
            }
        } else if (ema_fast_ < 0.42f && n_accepted <= 1) {
            down_streak_++;
            up_streak_ = 0;
            if (down_streak_ >= 3 && cur_t_cap_ > 4) {
                cur_t_cap_--;
                down_streak_ = 0;
            }
        } else {
            up_streak_ = 0;
            down_streak_ = 0;
        }
    }

private:
    static int bin_of(float p) noexcept {
        if (p < 0.10f) return 0;
        if (p < 0.15f) return 1;
        if (p < 0.20f) return 2;
        if (p < 0.25f) return 3;
        if (p < 0.32f) return 4;
        if (p < 0.42f) return 5;
        if (p < 0.60f) return 6;
        return 7;
    }

    float calibrated_prob(float raw_p) const noexcept {
        return bin_acc_ema_[bin_of(raw_p)];
    }

    bool  enabled_    = true;
    int   base_t_     = 5;
    int   max_t_      = 7;
    int   cur_t_cap_  = 5;
    float base_min_p_ = 0.40f;
    float cur_min_p_  = 0.22f;
    float ema_fast_   = 0.66f;
    float ema_slow_   = 0.66f;
    int   up_streak_   = 0;
    int   down_streak_ = 0;
    float bin_acc_ema_[kNumBins]{};
};

} // namespace strata::spec
